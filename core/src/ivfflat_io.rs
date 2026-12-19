// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use crate::collect::{Collector, RangeCollector};
use crate::distance::{
    fvec_l2sqr_four, fvec_l2sqr_unless_exceeds, fvec_norm_l2sqr, fvec_normalize, MetricType,
    QueryDistance,
};
use crate::index::{validate_queries, VectorIndexReaderOptions};
use crate::index_io_util::{
    bounded_ivf_payload_batch_end, bounded_ivf_stream_chunk_rows, bytes_to_f32_vec,
    ivf_payload_is_oversized, pread_batched_slices, read_delta_varint_ids_at, read_metadata,
    try_vec_filled, validate_reader_metadata_bytes, validate_reserved_zero,
};
use crate::io::{ReadRequest, SeekRead, SeekWrite};
use crate::ivfflat::{FlatTopKHeap as ReaderTopKHeap, IVFFlatIndex};
use crate::ivfpq::RowIdFilter;
use crate::kmeans;
use crate::range::{
    checked_cosine_norm, prepare_range_queries, range_probe_lists, RangeResultBuilder,
    RangeSearchResult, VectorRangeSearchParams,
};
use rayon::prelude::*;
use roaring::RoaringTreemap;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::io;
use std::mem::{align_of, size_of};
use std::sync::{Arc, Mutex};

pub const IVFFLAT_MAGIC: u32 = 0x4956464C; // "IVFL"
pub const IVFFLAT_VERSION: u32 = 1;
pub const IVFFLAT_HEADER_SIZE: usize = 64;

const FLAG_DELTA_IDS: u32 = 1 << 0;
const REQUIRED_FLAGS: u32 = FLAG_DELTA_IDS;
const SUPPORTED_FLAGS: u32 = REQUIRED_FLAGS;
const IVFFLAT_WRITE_BUFFER_SIZE: usize = 64 * 1024 * 1024;
// Raw-vector scan cost scales with both rows and dimension. Below this amount,
// Rayon scheduling and list-local heap merging outweigh the saved CPU time.
const PARALLEL_FLAT_SCAN_MIN_COMPONENTS: usize = 1024 * 1024;

pub fn write_ivfflat_index(index: &IVFFlatIndex, out: &mut dyn SeekWrite) -> io::Result<()> {
    write_ivfflat_index_with_buffer_limit(index, out, IVFFLAT_WRITE_BUFFER_SIZE)
}

fn write_ivfflat_index_with_buffer_limit(
    index: &IVFFlatIndex,
    out: &mut dyn SeekWrite,
    buffer_limit: usize,
) -> io::Result<()> {
    let d = index.d;
    let nlist = index.nlist;
    validate_index_shape(index)?;
    let bytes_per_vector = d.checked_mul(size_of::<f32>()).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "IVF-FLAT bytes per vector overflow",
        )
    })?;
    let mut write_buffer = Vec::new();
    let d_i32 = usize_to_i32(d, "dimension")?;
    let nlist_i32 = usize_to_i32(nlist, "nlist")?;
    let total_vectors = index.ids.iter().try_fold(0i64, |sum, ids| {
        let count = usize_to_i64(ids.len(), "total vector count")?;
        sum.checked_add(count).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "total vector count exceeds i64 length limit",
            )
        })
    })?;

    // Keep only sort permutations and encoded IDs resident. Materializing every
    // sorted raw-vector list at once duplicates the largest part of IVF-FLAT.
    let mut sorted_lists: Vec<(Vec<usize>, Vec<u8>)> = Vec::with_capacity(nlist);
    for list_id in 0..nlist {
        let count = index.ids[list_id].len();
        if count == 0 {
            sorted_lists.push((Vec::new(), Vec::new()));
            continue;
        }

        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by_key(|&idx| index.ids[list_id][idx]);

        let sorted_ids: Vec<i64> = order.iter().map(|&idx| index.ids[list_id][idx]).collect();
        let (_, id_bytes) = encode_delta_varint_ids(&sorted_ids);
        sorted_lists.push((order, id_bytes));
    }

    write_u32_le(out, IVFFLAT_MAGIC)?;
    write_u32_le(out, IVFFLAT_VERSION)?;
    write_i32_le(out, d_i32)?;
    write_i32_le(out, nlist_i32)?;
    write_u32_le(out, index.metric as u32)?;
    write_i64_le(out, total_vectors)?;
    write_u32_le(out, FLAG_DELTA_IDS)?;
    out.write_all(&[0u8; 32])?;

    write_f32_slice(
        out,
        index.quantizer_centroids(),
        &mut write_buffer,
        buffer_limit,
    )?;

    let offset_table_size = nlist.checked_mul(16).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "IVF-FLAT offset table size overflow",
        )
    })?;
    let data_start = out
        .pos()
        .checked_add(offset_table_size as u64)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "IVF-FLAT data start offset overflow",
            )
        })?;
    let mut list_offsets = vec![0i64; nlist];
    let mut list_counts = vec![0i32; nlist];
    let mut list_id_bytes_lens = vec![0i32; nlist];
    let mut current_offset = data_start;

    for list_id in 0..nlist {
        list_offsets[list_id] = u64_to_i64(current_offset, "list offset")?;
        let count = sorted_lists[list_id].0.len();
        list_counts[list_id] = usize_to_i32(count, "list count")?;
        if count > 0 {
            let id_bytes_len = sorted_lists[list_id].1.len();
            list_id_bytes_lens[list_id] = usize_to_i32(id_bytes_len, "delta ID section")?;
            let vector_bytes = checked_list_bytes(count, bytes_per_vector)?;
            let list_bytes = 12usize
                .checked_add(id_bytes_len)
                .and_then(|len| len.checked_add(vector_bytes))
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "IVF-FLAT list size overflow")
                })?;
            current_offset = current_offset
                .checked_add(list_bytes as u64)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "IVF-FLAT offset overflow")
                })?;
        }
    }

    for list_id in 0..nlist {
        write_i64_le(out, list_offsets[list_id])?;
        write_i32_le(out, list_counts[list_id])?;
        write_i32_le(out, list_id_bytes_lens[list_id])?;
    }

    for (list_id, (order, id_bytes)) in sorted_lists.into_iter().enumerate() {
        if order.is_empty() {
            continue;
        }
        write_i64_le(out, index.ids[list_id][order[0]])?;
        write_i32_le(out, id_bytes.len() as i32)?;
        out.write_all(&id_bytes)?;
        let vectors = &index.vectors[list_id];
        write_f32_iter(
            out,
            order
                .into_iter()
                .flat_map(|idx| vectors[idx * d..(idx + 1) * d].iter()),
            &mut write_buffer,
            buffer_limit,
        )?;
    }

    Ok(())
}

pub struct IVFFlatIndexReader<R: SeekRead> {
    pub(crate) reader: crate::search_stats::ObservedReader<R>,
    pub d: usize,
    pub nlist: usize,
    pub metric: MetricType,
    pub total_vectors: i64,
    metadata: std::sync::Arc<IVFFlatMetadata>,
    delta_ids: bool,
    loaded: bool,
    memory_budget_bytes: usize,
    list_cache: Option<Arc<std::sync::Mutex<FlatListCache>>>,
}

/// Metadata shared by search handles. Use [`IVFFlatIndexReader::metadata_mut`]
/// to borrow multiple fields together or take ownership of one field.
#[derive(Clone)]
pub struct IVFFlatMetadata {
    pub quantizer_centroids: Vec<f32>,
    pub list_offsets: Vec<i64>,
    pub list_counts: Vec<i32>,
    pub list_id_bytes_lens: Vec<i32>,
}

impl<R: SeekRead> std::ops::Deref for IVFFlatIndexReader<R> {
    type Target = IVFFlatMetadata;
    fn deref(&self) -> &Self::Target {
        &self.metadata
    }
}

impl<R: SeekRead> std::ops::DerefMut for IVFFlatIndexReader<R> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.metadata_mut()
    }
}

impl<R: SeekRead> IVFFlatIndexReader<R> {
    /// Borrow the metadata once to access disjoint fields together, e.g.
    /// `let m = reader.metadata_mut(); let pair = (&mut m.list_offsets, &mut m.list_counts);`
    /// The first mutation while searchers share this metadata clones it.
    pub fn metadata_mut(&mut self) -> &mut IVFFlatMetadata {
        if std::sync::Arc::strong_count(&self.metadata) > 1 {
            self.reader.preload.detach_unloaded();
        }
        std::sync::Arc::make_mut(&mut self.metadata)
    }

    pub(crate) fn fork_for_search(&self) -> io::Result<Option<Self>> {
        let Some(reader) = self.reader.try_clone_reader()? else {
            return Ok(None);
        };
        Ok(Some(Self {
            reader,
            d: self.d,
            nlist: self.nlist,
            metric: self.metric,
            total_vectors: self.total_vectors,
            metadata: self.metadata.clone(),
            delta_ids: self.delta_ids,
            loaded: self.loaded,
            memory_budget_bytes: self.memory_budget_bytes,
            list_cache: self.list_cache.clone(),
        }))
    }
}

struct FlatListData {
    list_id: usize,
    key: FlatListKey,
    ids: Vec<i64>,
    payload: AlignedFlatPayload,
}

// Keep the metadata snapshot with the decoded list. Empty cache slots only
// need space for the list handle and its optional norms.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FlatListKey {
    offset: i64,
    count: i32,
    id_bytes_len: i32,
    d: usize,
}

impl FlatListData {
    fn vectors(&self) -> &[f32] {
        self.payload.vectors()
    }
}

/// Owns one v1 list payload while exposing its raw-vector suffix as aligned
/// native `f32` values on little-endian hosts.
///
/// Delta-varint IDs make the vector suffix arbitrarily aligned in the file.
/// Prefixing the read target by at most three bytes lets search scan the
/// original I/O allocation directly instead of parsing and copying every raw
/// vector into a second allocation.
struct AlignedFlatPayload {
    storage: crate::memory::SharedBuffer<f32>,
    read_start: usize,
    payload_len: usize,
    vector_start: usize,
    vector_len: usize,
    #[cfg(target_endian = "big")]
    decoded_vectors: Option<Vec<f32>>,
}

impl AlignedFlatPayload {
    fn new(payload_len: usize, vector_start: usize, vector_len: usize) -> io::Result<Self> {
        let vector_end = vector_start.checked_add(vector_len).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "IVF-FLAT vector suffix overflow",
            )
        })?;
        if vector_end != payload_len || !vector_len.is_multiple_of(size_of::<f32>()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "IVF-FLAT vector suffix has an invalid shape",
            ));
        }
        let alignment = align_of::<f32>();
        let read_start = (alignment - vector_start % alignment) % alignment;
        let storage_bytes = read_start.checked_add(payload_len).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "IVF-FLAT aligned payload overflow",
            )
        })?;
        let storage_len = storage_bytes.div_ceil(size_of::<f32>());
        Ok(Self {
            storage: vec![0.0; storage_len].into(),
            read_start,
            payload_len,
            vector_start,
            vector_len,
            #[cfg(target_endian = "big")]
            decoded_vectors: None,
        })
    }

    fn empty() -> Self {
        Self {
            storage: Default::default(),
            read_start: 0,
            payload_len: 0,
            vector_start: 0,
            vector_len: 0,
            #[cfg(target_endian = "big")]
            decoded_vectors: None,
        }
    }

    fn read_buf_mut(&mut self) -> &mut [u8] {
        let storage_bytes = self.storage.len() * size_of::<f32>();
        // SAFETY: `storage` is initialized and exclusively borrowed. Viewing
        // its allocation as bytes is valid for the exact initialized extent.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(self.storage.as_mut_ptr().cast::<u8>(), storage_bytes)
        };
        &mut bytes[self.read_start..self.read_start + self.payload_len]
    }

    fn read_bytes(&self) -> &[u8] {
        let storage_bytes = self.storage.len() * size_of::<f32>();
        // SAFETY: `storage` remains alive and immutably borrowed for the
        // returned byte slice's lifetime.
        let bytes = unsafe {
            std::slice::from_raw_parts(self.storage.as_ptr().cast::<u8>(), storage_bytes)
        };
        &bytes[self.read_start..self.read_start + self.payload_len]
    }

    fn prepare_vectors(&mut self) -> io::Result<()> {
        #[cfg(target_endian = "big")]
        {
            self.decoded_vectors = Some(bytes_to_f32_vec(&self.read_bytes()[self.vector_start..])?);
        }
        Ok(())
    }

    fn vectors(&self) -> &[f32] {
        #[cfg(target_endian = "big")]
        if let Some(decoded) = &self.decoded_vectors {
            return decoded;
        }
        let vector_bytes = &self.read_bytes()[self.vector_start..];
        debug_assert_eq!(
            vector_bytes.as_ptr().align_offset(align_of::<f32>()),
            0,
            "aligned IVF-FLAT payload must expose an aligned vector suffix"
        );
        // SAFETY: `new` verifies a whole number of f32 values and chooses
        // `read_start` so this suffix is f32-aligned. On little-endian hosts
        // the file representation is the native f32 representation. Big-endian
        // hosts populate `decoded_vectors` before this method is used.
        unsafe {
            std::slice::from_raw_parts(
                vector_bytes.as_ptr().cast::<f32>(),
                self.vector_len / size_of::<f32>(),
            )
        }
    }
}

struct FlatListRead {
    input_index: usize,
    list_id: usize,
    key: FlatListKey,
}

pub(crate) fn flat_metadata_bytes(d: usize, nlist: usize) -> io::Result<usize> {
    let bytes = (|| {
        let wire = nlist
            .checked_mul(d)?
            .checked_mul(4)?
            .checked_add(nlist.checked_mul(16)?)?;
        wire.checked_mul(2)
    })();
    validate_reader_metadata_bytes(bytes)
}

impl<R: SeekRead> IVFFlatIndexReader<R> {
    pub fn open(reader: R) -> io::Result<Self> {
        Self::open_with_options(reader, VectorIndexReaderOptions::new(0))
    }

    /// Retain unfiltered, aligned partitions within the Reader memory budget.
    /// Direct `open` remains uncached for callers managing their own cache.
    pub fn open_with_options(mut reader: R, options: VectorIndexReaderOptions) -> io::Result<Self> {
        let mut header = [0u8; IVFFLAT_HEADER_SIZE];
        reader.pread(&mut [ReadRequest::new(0, &mut header)])?;
        Self::open_with_header_and_options(reader, header, options)
    }

    pub(crate) fn open_with_header_and_options(
        reader: R,
        header: [u8; IVFFLAT_HEADER_SIZE],
        options: VectorIndexReaderOptions,
    ) -> io::Result<Self> {
        let magic = u32::from_le_bytes(header[0..4].try_into().unwrap());
        if magic != IVFFLAT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid IVFFLAT magic: 0x{:08X}", magic),
            ));
        }
        let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
        if version != IVFFLAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported IVFFLAT version: {}", version),
            ));
        }

        let d = validate_positive_i32(i32::from_le_bytes(header[8..12].try_into().unwrap()), "d")?
            as usize;
        let nlist = validate_positive_i32(
            i32::from_le_bytes(header[12..16].try_into().unwrap()),
            "nlist",
        )? as usize;
        let metric_code = u32::from_le_bytes(header[16..20].try_into().unwrap());
        let metric = MetricType::from_code(metric_code).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unknown metric type: {}", metric_code),
            )
        })?;
        let total_vectors = i64::from_le_bytes(header[20..28].try_into().unwrap());
        let flags = u32::from_le_bytes(header[28..32].try_into().unwrap());
        validate_reserved_zero(&header[32..64], "IVFFLAT")?;
        let unknown_flags = flags & !SUPPORTED_FLAGS;
        if unknown_flags != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported IVFFLAT flags: 0x{:08X}", unknown_flags),
            ));
        }
        if flags & REQUIRED_FLAGS != REQUIRED_FLAGS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "IVFFLAT v1 requires delta IDs",
            ));
        }

        flat_metadata_bytes(d, nlist)?;
        Ok(Self {
            reader: crate::search_stats::ObservedReader::new(reader),
            d,
            nlist,
            metric,
            total_vectors,
            metadata: std::sync::Arc::new(IVFFlatMetadata {
                quantizer_centroids: Vec::new(),
                list_offsets: Vec::new(),
                list_counts: Vec::new(),
                list_id_bytes_lens: Vec::new(),
            }),
            delta_ids: true,
            loaded: false,
            memory_budget_bytes: options.memory_budget_bytes,
            list_cache: None,
        })
    }

    pub(crate) fn preload_lists(&mut self) -> io::Result<bool> {
        self.ensure_loaded()?;
        if self.reader.preload.is_loaded() {
            return Ok(true);
        }
        let span =
            crate::preload::ListSpan::new(&self.list_offsets, |id| self.list_payload_len(id))?;
        let nlist = self.nlist;
        let cache = self.list_cache.as_ref();
        self.reader.preload_lists(span, 0, |budget| {
            if let Some(cache) = cache {
                let mut resized = FlatListCache::new(nlist, budget).unwrap_or_default();
                let old = {
                    let mut cache = cache.lock().unwrap();
                    // In-flight norm builds will refund their reservations to
                    // this cache after we remove the lists they used.
                    resized.pending_norm_bytes = cache.pending_norm_bytes;
                    std::mem::replace(&mut *cache, resized)
                };
                drop(old);
            }
        })
    }

    pub fn ensure_loaded(&mut self) -> io::Result<()> {
        if self.loaded {
            return Ok(());
        }

        flat_metadata_bytes(self.d, self.nlist)?;
        let centroid_count = checked_section_size(self.nlist, self.d)?;
        let centroid_bytes = centroid_count.checked_mul(4).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "IVF-FLAT centroid bytes overflow",
            )
        })?;
        let table_bytes = self.nlist.checked_mul(16).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "IVF-FLAT offset table overflow")
        })?;
        let metadata_bytes = centroid_bytes.checked_add(table_bytes).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "IVF-FLAT metadata size overflow",
            )
        })?;
        let metadata = read_metadata(&mut self.reader, IVFFLAT_HEADER_SIZE as u64, metadata_bytes)?;
        let quantizer_centroids = bytes_to_f32_vec(&metadata[..centroid_bytes])?;
        let mut list_offsets = try_vec_filled(self.nlist, 0)?;
        let mut list_counts = try_vec_filled(self.nlist, 0)?;
        let mut list_id_bytes_lens = try_vec_filled(self.nlist, 0)?;
        let mut actual_total = 0i64;
        for list_id in 0..self.nlist {
            let base = centroid_bytes + list_id * 16;
            list_offsets[list_id] =
                i64::from_le_bytes(metadata[base..base + 8].try_into().unwrap());
            let count = i32::from_le_bytes(metadata[base + 8..base + 12].try_into().unwrap());
            if count < 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("negative list count {} at list {}", count, list_id),
                ));
            }
            list_counts[list_id] = count;
            actual_total = actual_total.checked_add(count as i64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "IVF-FLAT vector count overflow")
            })?;
            let id_bytes_len =
                i32::from_le_bytes(metadata[base + 12..base + 16].try_into().unwrap());
            if id_bytes_len < 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("negative id_bytes_len {} at list {}", id_bytes_len, list_id),
                ));
            }
            if count > 0 && id_bytes_len == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("missing delta ID bytes for non-empty IVF-FLAT list {list_id}"),
                ));
            }
            list_id_bytes_lens[list_id] = id_bytes_len;
        }
        if actual_total != self.total_vectors {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "IVF-FLAT header vector count {} does not match list total {actual_total}",
                    self.total_vectors
                ),
            ));
        }

        self.quantizer_centroids = quantizer_centroids;
        self.list_offsets = list_offsets;
        self.list_counts = list_counts;
        self.list_id_bytes_lens = list_id_bytes_lens;
        let resident = size_of::<Self>()
            + size_of::<IVFFlatMetadata>()
            + 2 * size_of::<usize>()
            + crate::search_stats::SearchObservation::backing_bytes()
            + self.quantizer_centroids.capacity() * size_of::<f32>()
            + self.list_offsets.capacity() * size_of::<i64>()
            + self.list_counts.capacity() * size_of::<i32>()
            + self.list_id_bytes_lens.capacity() * size_of::<i32>();
        let available = self.memory_budget_bytes.saturating_sub(resident);
        let cache_budget =
            available.saturating_sub(crate::memory::shared_mutex_bytes::<FlatListCache>());
        self.list_cache =
            FlatListCache::new(self.nlist, cache_budget).map(|cache| Arc::new(Mutex::new(cache)));
        self.reader.preload.budget = if self.list_cache.is_some() {
            cache_budget
        } else {
            available
        };
        self.loaded = true;
        Ok(())
    }

    pub fn read_inverted_list(&mut self, list_id: usize) -> io::Result<(Vec<i64>, Vec<f32>)> {
        let mut lists = self.read_inverted_lists(&[list_id])?;
        let list = lists.pop().expect("one requested list has one result");
        let vectors = list.vectors().to_vec();
        Ok((list.ids, vectors))
    }

    fn list_key(&self, list_id: usize) -> FlatListKey {
        FlatListKey {
            offset: self.list_offsets[list_id],
            count: self.list_counts[list_id],
            id_bytes_len: self.list_id_bytes_lens[list_id],
            d: self.d,
        }
    }

    fn read_inverted_lists(&mut self, list_ids: &[usize]) -> io::Result<Vec<FlatListData>> {
        self.ensure_loaded()?;
        if !self.delta_ids {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "IVF-FLAT reader only supports delta IDs",
            ));
        }
        let mut results = (0..list_ids.len()).map(|_| None).collect::<Vec<_>>();
        let mut metas = Vec::new();
        let mut offsets = Vec::new();
        let mut payloads = Vec::new();
        for (input_index, &list_id) in list_ids.iter().enumerate() {
            if list_id >= self.nlist {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("list_id {} out of range (nlist={})", list_id, self.nlist),
                ));
            }
            let key = self.list_key(list_id);
            let count = key.count as usize;
            if count == 0 {
                results[input_index] = Some(FlatListData {
                    list_id,
                    key,
                    ids: Vec::new(),
                    payload: AlignedFlatPayload::empty(),
                });
                continue;
            }
            offsets.push(checked_list_offset(key.offset, list_id)?);
            let vector_bytes = checked_list_bytes(count, key.d * 4)?;
            let id_bytes_len = key.id_bytes_len as usize;
            let payload_len = 12usize
                .checked_add(id_bytes_len)
                .and_then(|len| len.checked_add(vector_bytes))
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "IVF-FLAT list payload overflow")
                })?;
            metas.push(FlatListRead {
                input_index,
                list_id,
                key,
            });
            payloads.push(AlignedFlatPayload::new(
                payload_len,
                12 + id_bytes_len,
                vector_bytes,
            )?);
        }
        if !metas.is_empty() {
            let mut buffers = payloads
                .iter_mut()
                .map(AlignedFlatPayload::read_buf_mut)
                .collect::<Vec<_>>();
            pread_batched_slices(&mut self.reader, &offsets, &mut buffers)?;
            drop(buffers);
            for (meta, mut payload) in metas.into_iter().zip(payloads) {
                let bytes = payload.read_bytes();
                let base_id = i64::from_le_bytes(bytes[0..8].try_into().unwrap());
                let encoded_len = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
                if encoded_len < 0 || encoded_len != meta.key.id_bytes_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "IVF-FLAT id_bytes_len mismatch",
                    ));
                }
                let ids = decode_delta_varint_ids(
                    base_id,
                    &bytes[12..12 + encoded_len as usize],
                    meta.key.count as usize,
                )?;
                payload.prepare_vectors()?;
                results[meta.input_index] = Some(FlatListData {
                    list_id: meta.list_id,
                    key: meta.key,
                    ids,
                    payload,
                });
            }
        }
        results
            .into_iter()
            .map(|result| {
                result.ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "missing batched IVF-FLAT list read result",
                    )
                })
            })
            .collect()
    }

    fn read_scan_lists(
        &mut self,
        list_ids: &[usize],
    ) -> io::Result<(Vec<Arc<FlatListData>>, usize)> {
        self.ensure_loaded()?;
        if self.list_cache.is_none() {
            let lists = self.read_inverted_lists(list_ids)?;
            let reads = lists.iter().filter(|list| !list.ids.is_empty()).count();
            return Ok((lists.into_iter().map(Arc::new).collect(), reads));
        }
        let mut results = vec![None; list_ids.len()];
        let mut misses = Vec::new();
        for (position, &list_id) in list_ids.iter().enumerate() {
            if list_id >= self.nlist {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "IVF-FLAT list ID out of range",
                ));
            }
            let key = self.list_key(list_id);
            let _evicted;
            let mut cache = self.list_cache.as_ref().unwrap().lock().unwrap();
            if let Some(entry) = cache.entries.get(list_id).and_then(Option::as_ref) {
                if entry.list.key == key {
                    self.reader
                        .observation
                        .update(|stats| stats.cache_hits = stats.cache_hits.saturating_add(1));
                    results[position] = Some(Arc::clone(&entry.list));
                    continue;
                }
                // Low-level callers can edit public range/shape metadata.
                _evicted = cache.remove(list_id);
                cache.order.retain(|&id| id != list_id);
            }
            self.reader
                .observation
                .update(|stats| stats.cache_misses = stats.cache_misses.saturating_add(1));
            misses.push((position, list_id));
        }
        let mut reads = 0;
        if !misses.is_empty() {
            let missing_ids = misses.iter().map(|&(_, id)| id).collect::<Vec<_>>();
            let loaded = self.read_inverted_lists(&missing_ids)?;
            reads = loaded.iter().filter(|list| !list.ids.is_empty()).count();
            for ((position, _), mut list) in misses.into_iter().zip(loaded) {
                // Rejected admissions can still be scanned by this query.
                let cache = self.list_cache.as_ref().unwrap();
                let capacity = cache.lock().unwrap().capacity_bytes;
                let cacheable = list.retained_bytes() <= capacity
                    && list
                        .payload
                        .storage
                        .retain_with(&self.reader.allocator)
                        .is_ok();
                let list = Arc::new(list);
                if cacheable {
                    let evicted = cache.lock().unwrap().insert(&list);
                    drop(evicted);
                }
                results[position] = Some(list);
            }
        }
        Ok((results.into_iter().map(Option::unwrap).collect(), reads))
    }

    fn batch_read_end(&self, list_ids: &[usize]) -> io::Result<usize> {
        let payload_lengths = list_ids
            .iter()
            .map(|&list_id| self.list_payload_len(list_id))
            .collect::<io::Result<Vec<_>>>()?;
        bounded_ivf_payload_batch_end(
            &payload_lengths,
            self.reader.read_capabilities().max_ranges_per_pread,
        )
    }

    fn list_payload_len(&self, list_id: usize) -> io::Result<usize> {
        if list_id >= self.nlist {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("list_id {} out of range (nlist={})", list_id, self.nlist),
            ));
        }
        let count = self.list_counts[list_id] as usize;
        if count == 0 {
            return Ok(0);
        }
        12usize
            .checked_add(self.list_id_bytes_lens[list_id] as usize)
            .and_then(|len| {
                self.d
                    .checked_mul(size_of::<f32>())
                    .and_then(|row_bytes| count.checked_mul(row_bytes))
                    .and_then(|vector_bytes| len.checked_add(vector_bytes))
            })
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "IVF-FLAT list payload overflow")
            })
    }

    fn for_each_streamed_list_chunk(
        &mut self,
        list_id: usize,
        mut consume: impl FnMut(&[i64], &[f32]) -> io::Result<()>,
    ) -> io::Result<()> {
        self.ensure_loaded()?;
        let count = self.list_counts[list_id] as usize;
        let list_offset = checked_list_offset(self.list_offsets[list_id], list_id)?;
        let id_bytes_len = self.list_id_bytes_lens[list_id] as usize;
        let ids = read_delta_varint_ids_at(
            &mut self.reader,
            list_offset,
            count,
            id_bytes_len,
            "IVF-FLAT",
        )?;
        let row_bytes = self.d.checked_mul(size_of::<f32>()).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "IVF-FLAT row size overflow")
        })?;
        let vector_offset = list_offset
            .checked_add((12usize + id_bytes_len) as u64)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "IVF-FLAT vector offset overflow",
                )
            })?;
        let retained_id_bytes = ids.len().checked_mul(size_of::<i64>()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "IVF-FLAT decoded ID size overflow",
            )
        })?;
        let mut row_start = 0usize;
        while row_start < count {
            let chunk_rows =
                bounded_ivf_stream_chunk_rows(count - row_start, row_bytes, retained_id_bytes, 1)?;
            let vector_bytes = chunk_rows.checked_mul(row_bytes).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "IVF-FLAT chunk size overflow")
            })?;
            let mut payload = AlignedFlatPayload::new(vector_bytes, 0, vector_bytes)?;
            let chunk_offset = vector_offset
                .checked_add(row_start.checked_mul(row_bytes).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "IVF-FLAT chunk offset overflow")
                })? as u64)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "IVF-FLAT chunk offset overflow")
                })?;
            self.reader
                .pread(&mut [ReadRequest::new(chunk_offset, payload.read_buf_mut())])?;
            payload.prepare_vectors()?;
            let row_end = row_start + chunk_rows;
            consume(&ids[row_start..row_end], payload.vectors())?;
            row_start = row_end;
        }
        Ok(())
    }

    pub fn search(
        &mut self,
        query: &[f32],
        k: usize,
        nprobe: usize,
    ) -> io::Result<(Vec<i64>, Vec<f32>)> {
        self.search_with_filter(query, k, nprobe, None)
    }

    pub fn search_with_filter(
        &mut self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        filter: Option<&dyn RowIdFilter>,
    ) -> io::Result<(Vec<i64>, Vec<f32>)> {
        self.ensure_loaded()?;
        if query.len() != self.d {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "query length {} does not match index dimension {}",
                    query.len(),
                    self.d
                ),
            ));
        }
        if k == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "k must be greater than 0",
            ));
        }
        if nprobe == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "nprobe must be greater than 0",
            ));
        }

        let mut q = query.to_vec();
        if self.metric == MetricType::Cosine {
            fvec_normalize(&mut q);
        }

        let (probe_indices, _) =
            kmeans::find_topk(&q, &self.quantizer_centroids, self.nlist, self.d, nprobe);
        self.reader
            .observation
            .record_ivf(&probe_indices, 0, &self.list_counts);
        let mut heap = ReaderTopKHeap::new(k);
        let mut batch_start = 0usize;
        while batch_start < probe_indices.len() {
            let first_list = probe_indices[batch_start];
            if ivf_payload_is_oversized(self.list_payload_len(first_list)?) {
                let metric = self.metric;
                let d = self.d;
                self.for_each_streamed_list_chunk(first_list, |ids, vectors| {
                    scan_flat_rows(&q, ids, vectors, d, metric, filter, &mut heap)
                })?;
                batch_start += 1;
                continue;
            }
            let count = self.batch_read_end(&probe_indices[batch_start..])?.max(1);
            let batch_end = (batch_start + count).min(probe_indices.len());
            let (lists, _) = self.read_scan_lists(&probe_indices[batch_start..batch_end])?;
            // Pin only the selected norms. Never hold the cache lock during a scan.
            let norms = self
                .list_cache
                .as_ref()
                .filter(|_| self.metric == MetricType::Cosine)
                .map(|cache| {
                    lists
                        .iter()
                        .map(|list| {
                            FlatListCache::cosine_norms(cache, list, filter.is_none(), || {
                                list.vectors()
                                    .chunks_exact(list.key.d)
                                    .map(|vector| fvec_norm_l2sqr(vector).sqrt())
                                    .collect()
                            })
                        })
                        .collect::<Vec<_>>()
                });
            let norms = |i: usize| norms.as_ref()?.get(i)?.as_deref();
            let scan_components = lists
                .iter()
                .map(|list| list.ids.len())
                .sum::<usize>()
                .saturating_mul(self.d);
            if lists.len() > 1 && scan_components >= PARALLEL_FLAT_SCAN_MIN_COMPONENTS {
                let per_list_results = lists
                    .par_iter()
                    .enumerate()
                    .map(|(i, list)| {
                        let mut local_heap = ReaderTopKHeap::new(k);
                        scan_flat_list(
                            &q,
                            list,
                            self.d,
                            self.metric,
                            filter,
                            &mut local_heap,
                            norms(i),
                        )?;
                        Ok(local_heap.into_sorted())
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                for results in per_list_results {
                    merge_flat_results(&mut heap, results);
                }
            } else {
                for (i, list) in lists.iter().enumerate() {
                    scan_flat_list(&q, list, self.d, self.metric, filter, &mut heap, norms(i))?;
                }
            }
            batch_start = batch_end;
        }

        Ok(padded_flat_results(heap, k))
    }

    pub fn search_with_roaring_filter(
        &mut self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        roaring_filter_bytes: &[u8],
    ) -> io::Result<(Vec<i64>, Vec<f32>)> {
        let filter = decode_roaring_filter(roaring_filter_bytes)?;
        self.search_with_filter(query, k, nprobe, Some(&filter))
    }

    /// Distance range search: returns every member of the **probed lists** whose
    /// distance falls in `[lower, upper)`.
    ///
    /// "No cap" is a promise about **not truncating**, not about
    /// **completeness**: how many in-band rows come back depends on how much the
    /// IVF probe covered, and a smaller `nprobe` returns fewer.
    ///
    /// How the contract differs from [`search`]: there is **no limit and no
    /// cap**, aligned with Faiss's `range_search`. Ordering is the caller's
    /// business
    /// (it is SQL's job), so results are neither padded nor sorted.
    ///
    /// [`search`]: IVFFlatIndexReader::search
    pub fn range_search(
        &mut self,
        query: &[f32],
        params: VectorRangeSearchParams,
    ) -> io::Result<RangeSearchResult> {
        self.range_search_with_filter(query, params, None)
    }

    pub fn range_search_with_filter(
        &mut self,
        query: &[f32],
        params: VectorRangeSearchParams,
        filter: Option<&dyn RowIdFilter>,
    ) -> io::Result<RangeSearchResult> {
        self.range_search_batch_with_filter(query, 1, params, filter)
    }

    /// Range search restricted to the ids in a serialized Roaring allow-list.
    ///
    /// The filter is decoded **before** the empty-band shortcut, so a malformed
    /// filter is still rejected. Unlike the top-K Roaring path there is no
    /// filter-cardinality probe: the only consumer of that count is the automatic
    /// width mode, which range search does not support yet.
    pub fn range_search_with_roaring_filter(
        &mut self,
        query: &[f32],
        params: VectorRangeSearchParams,
        roaring_filter_bytes: &[u8],
    ) -> io::Result<RangeSearchResult> {
        let filter = decode_roaring_filter(roaring_filter_bytes)?;
        self.range_search_with_filter(query, params, Some(&filter))
    }

    /// Batched range search. A unique probed list is still read once and fanned
    /// out to every query that selected it.
    pub fn range_search_batch(
        &mut self,
        queries: &[f32],
        nq: usize,
        params: VectorRangeSearchParams,
    ) -> io::Result<RangeSearchResult> {
        self.range_search_batch_with_filter(queries, nq, params, None)
    }

    pub fn range_search_batch_with_roaring_filter(
        &mut self,
        queries: &[f32],
        nq: usize,
        params: VectorRangeSearchParams,
        roaring_filter_bytes: &[u8],
    ) -> io::Result<RangeSearchResult> {
        // As in the single-query case: decode first, so a malformed filter is
        // rejected even under an empty band.
        let filter = decode_roaring_filter(roaring_filter_bytes)?;
        self.range_search_batch_with_filter(queries, nq, params, Some(&filter))
    }

    /// The batch range engine. The single-query entry point is its `nq = 1`
    /// wrapper, so both share one scheduling and accounting path.
    ///
    /// Going per-list with `read_inverted_lists(&[one])` would degenerate into
    /// one I/O per list, whereas the top-K single-query path already batches
    /// reads and then chooses a parallel or serial arm; sharing the batch engine
    /// keeps that behaviour and means the statistics are wired up in exactly one
    /// place.
    pub fn range_search_batch_with_filter(
        &mut self,
        queries: &[f32],
        nq: usize,
        params: VectorRangeSearchParams,
        filter: Option<&dyn RowIdFilter>,
    ) -> io::Result<RangeSearchResult> {
        let output = crate::range::RangeOutput::new(nq, params)?;
        let result =
            self.range_search_batch_with_output(queries, nq, params, filter, output.clone());
        output.complete(result)
    }

    pub(crate) fn range_search_batch_with_output(
        &mut self,
        queries: &[f32],
        nq: usize,
        params: VectorRangeSearchParams,
        filter: Option<&dyn RowIdFilter>,
        output: crate::range::RangeOutput<'_>,
    ) -> io::Result<RangeSearchResult> {
        // This reader method is public and can be called directly, so the
        // enum layer's validation cannot be relied upon here.
        validate_queries(queries, nq, self.d)?;
        // The band's metric must match the index's, otherwise the scan would
        // compute values under the index's metric while deciding membership with
        // another metric's band, silently returning wrong rows.
        if params.band().metric() != self.metric {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "band metric {:?} does not match index metric {:?}",
                    params.band().metric(),
                    self.metric
                ),
            ));
        }
        let nprobe = params.validate(self.nlist)?;
        let mut builder = RangeResultBuilder::with_output(nq, output.clone());
        // Only once all of the above has passed may an empty band short-circuit;
        // doing it earlier would let an empty band mask a wrong dimension, a
        // non-finite query or a metric mismatch. The index is not touched here,
        // so no list is read.
        if params.band().is_empty() {
            return builder.build();
        }
        // Cold start: a freshly opened reader has an empty centroid table and
        // `loaded == false`. The top-K path calls ensure_loaded() first thing;
        // omitting it here would panic when the coarse quantizer reads the empty
        // centroid array.
        self.ensure_loaded()?;

        let processed = prepare_range_queries(queries, self.d, self.metric)?;
        let queries = processed.as_ref();
        // Ranked probe selection, one group per query.
        //
        // This relies on `find_topk_batch` selecting the same centroids for a
        // query whether it runs alone or in a batch: range search promises a
        // query returns the same rows either way, and the probed lists decide
        // which rows are reachable at all. The helper takes an SGEMM path for
        // `nq > 1` and the direct kernel for `nq == 1`, but recomputes the
        // distance of every selected centroid with the direct kernel wherever
        // its error bound leaves the ranking ambiguous, which is what makes the
        // two agree. `kmeans` pins that property with a test; if it is ever
        // relaxed, this caller needs an exact helper of its own again.
        let probe_lists = range_probe_lists(
            queries,
            &self.quantizer_centroids,
            self.d,
            self.nlist,
            nprobe,
            self.metric,
        )?;
        for (qi, lists) in probe_lists.iter().enumerate() {
            builder.record_lists_probed(qi, lists.len());
        }
        // The list-to-query fan-out table, which preserves "a unique list is
        // read once". The inner vectors hold *query* indices in ascending query
        // order, not probe ranks -- a query's own rank is its position within
        // `probe_lists[qi]`. Scheduling that has to act on rank order is the
        // later caps work's concern, and it will need to replace this loop.
        let mut list_to_queries: Vec<Vec<usize>> = vec![Vec::new(); self.nlist];
        let mut unique_lists: Vec<usize> = Vec::new();
        for (qi, lists) in probe_lists.iter().enumerate() {
            for &list_id in lists {
                if list_to_queries[list_id].is_empty() {
                    unique_lists.push(list_id);
                }
                list_to_queries[list_id].push(qi);
            }
        }

        // Merge only scan counters; hits go straight to the bounded output.
        #[derive(Default)]
        struct QueryMerge {
            scanned: usize,
            early_abandoned: usize,
        }
        let query_merges: Vec<Mutex<QueryMerge>> =
            (0..nq).map(|_| Mutex::new(QueryMerge::default())).collect();
        let merge_collector = |qi: usize, mut collector: RangeCollector| -> io::Result<()> {
            collector.finish()?;
            let scanned = collector.scanned();
            let early_abandoned = collector.early_abandoned();
            let mut output = query_merges[qi].lock().expect("output lock");
            output.scanned += scanned;
            output.early_abandoned += early_abandoned;
            Ok(())
        };

        let mut batch_start = 0usize;
        while batch_start < unique_lists.len() {
            let first_list = unique_lists[batch_start];
            // An oversized list must go through streaming; bypassing it would
            // load the whole list at once and break the existing input-memory
            // bound.
            if ivf_payload_is_oversized(self.list_payload_len(first_list)?) {
                let query_indices = &list_to_queries[first_list];
                let (metric, d) = (self.metric, self.d);
                let band = params.band();
                self.record_list_read_for(&mut builder, first_list);
                self.for_each_streamed_list_chunk(first_list, |ids, vectors| {
                    for &qi in query_indices {
                        let q = &queries[qi * d..(qi + 1) * d];
                        let mut collector = RangeCollector::with_output(band, qi, output.clone());
                        scan_flat_rows(q, ids, vectors, d, metric, filter, &mut collector)?;
                        merge_collector(qi, collector)?;
                    }
                    Ok(())
                })?;
                batch_start += 1;
                continue;
            }
            let count = self.batch_read_end(&unique_lists[batch_start..])?.max(1);
            let batch_end = (batch_start + count).min(unique_lists.len());
            let (loaded_lists, reads) =
                self.read_scan_lists(&unique_lists[batch_start..batch_end])?;
            for _ in 0..reads {
                if !self.reader.preload.is_loaded() {
                    builder.record_list_read();
                }
            }
            let scan_components = loaded_lists
                .iter()
                .map(|list| {
                    list.ids
                        .len()
                        .saturating_mul(list_to_queries[list.list_id].len())
                })
                .sum::<usize>()
                .saturating_mul(self.d);
            let (metric, d) = (self.metric, self.d);
            let band = params.band();
            let scan_one = |list: &FlatListData, qi: usize| -> io::Result<()> {
                let q = &queries[qi * d..(qi + 1) * d];
                let mut collector = RangeCollector::with_output(band, qi, output.clone());
                scan_flat_list(q, list, d, metric, filter, &mut collector, None)?;
                merge_collector(qi, collector)?;
                Ok(())
            };
            // The parallel threshold is identical to the top-K path's.
            if loaded_lists.len() > 1 && scan_components >= PARALLEL_FLAT_SCAN_MIN_COMPONENTS {
                loaded_lists.par_iter().try_for_each(|list| {
                    for &qi in &list_to_queries[list.list_id] {
                        scan_one(list, qi)?;
                    }
                    Ok::<(), io::Error>(())
                })?;
            } else {
                for list in &loaded_lists {
                    for &qi in &list_to_queries[list.list_id] {
                        scan_one(list, qi)?;
                    }
                }
            }
            batch_start = batch_end;
        }

        for qi in 0..nq {
            let output = query_merges[qi].lock().expect("output lock");
            builder.record_scanned(qi, output.scanned);
            builder.record_early_abandoned(qi, output.early_abandoned);
        }
        builder.build()
    }

    /// Counts a read only when the list is actually non-empty, i.e. when it will
    /// issue payload I/O.
    ///
    /// The existing reader issues no payload read for an empty list, so counting
    /// one would make `list_reads` unable to explain the real I/O cost.
    /// `unique_lists` is already de-duplicated, and an oversized list's several
    /// chunks are counted once on entering that branch, so any given list is
    /// counted exactly once.
    fn record_list_read_for(&self, builder: &mut RangeResultBuilder, list_id: usize) {
        if self.list_counts[list_id] > 0 && !self.reader.preload.is_loaded() {
            builder.record_list_read();
        }
    }
}

/// Batch search for IVF-FLAT readers. Each uncached unique probed list is read once and
/// scanned for all queries that selected it.
pub fn search_batch_ivfflat_reader<R: SeekRead>(
    reader: &mut IVFFlatIndexReader<R>,
    queries: &[f32],
    nq: usize,
    k: usize,
    nprobe: usize,
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    search_batch_ivfflat_reader_filter(reader, queries, nq, k, nprobe, None)
}

pub fn search_batch_ivfflat_reader_filter<R: SeekRead>(
    reader: &mut IVFFlatIndexReader<R>,
    queries: &[f32],
    nq: usize,
    k: usize,
    nprobe: usize,
    filter: Option<&dyn RowIdFilter>,
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    search_batch_ivfflat_reader_filter_range(reader, queries, nq, k, 0, nprobe, &[], &[], filter)
}

pub(crate) fn search_batch_ivfflat_reader_filter_range<R: SeekRead>(
    reader: &mut IVFFlatIndexReader<R>,
    queries: &[f32],
    nq: usize,
    k: usize,
    probe_start: usize,
    probe_end: usize,
    seed_ids: &[i64],
    seed_distances: &[f32],
    filter: Option<&dyn RowIdFilter>,
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    reader.ensure_loaded()?;
    let d = reader.d;
    let metric = reader.metric;
    if nq == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "nq must be greater than 0",
        ));
    }
    let expected_query_len = nq.checked_mul(d).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "nq * dimension overflows usize",
        )
    })?;
    if queries.len() != expected_query_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "queries length {} does not match nq * dimension {}",
                queries.len(),
                expected_query_len
            ),
        ));
    }
    if k == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "k must be greater than 0",
        ));
    }
    if probe_start >= probe_end {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "probe range must be non-empty",
        ));
    }
    validate_batch_seed(seed_ids, seed_distances, nq, k)?;

    let mut processed = queries[..expected_query_len].to_vec();
    if reader.metric == MetricType::Cosine {
        for qi in 0..nq {
            fvec_normalize(&mut processed[qi * d..(qi + 1) * d]);
        }
    }

    let (all_probe_indices, _) = kmeans::find_topk_batch(
        &processed,
        nq,
        &reader.quantizer_centroids,
        reader.nlist,
        d,
        probe_end,
    );
    for probes in &all_probe_indices {
        reader
            .reader
            .observation
            .record_ivf(probes, probe_start, &reader.list_counts);
    }

    let mut list_to_queries = vec![Vec::new(); reader.nlist];
    let mut unique_lists = Vec::new();
    for (qi, probe_indices) in all_probe_indices.iter().enumerate() {
        for &list_id in probe_indices.iter().skip(probe_start) {
            if list_to_queries[list_id].is_empty() {
                unique_lists.push(list_id);
            }
            list_to_queries[list_id].push(qi);
        }
    }

    let mut heaps: Vec<ReaderTopKHeap> = (0..nq).map(|_| ReaderTopKHeap::new(k)).collect();
    seed_flat_heaps(&mut heaps, seed_ids, seed_distances, k);
    let mut batch_start = 0usize;
    while batch_start < unique_lists.len() {
        let first_list = unique_lists[batch_start];
        if ivf_payload_is_oversized(reader.list_payload_len(first_list)?) {
            let query_indices = &list_to_queries[first_list];
            reader.for_each_streamed_list_chunk(first_list, |ids, vectors| {
                let rows = FlatBatchRows::new(ids, vectors, d, filter, query_indices.len());
                for &qi in query_indices {
                    let query = &processed[qi * d..(qi + 1) * d];
                    rows.scan(query, d, metric, &mut heaps[qi])?;
                }
                Ok(())
            })?;
            batch_start += 1;
            continue;
        }
        let count = reader.batch_read_end(&unique_lists[batch_start..])?.max(1);
        let batch_end = (batch_start + count).min(unique_lists.len());
        let (loaded_lists, _) = reader.read_scan_lists(&unique_lists[batch_start..batch_end])?;
        let scan_components = loaded_lists
            .iter()
            .map(|list| {
                list.ids
                    .len()
                    .saturating_mul(list_to_queries[list.list_id].len())
            })
            .sum::<usize>()
            .saturating_mul(d);
        if loaded_lists.len() > 1 && scan_components >= PARALLEL_FLAT_SCAN_MIN_COMPONENTS {
            let per_list_results = loaded_lists
                .par_iter()
                .map(|list| {
                    let list_id = list.list_id;
                    let rows = FlatBatchRows::new(
                        &list.ids,
                        list.vectors(),
                        d,
                        filter,
                        list_to_queries[list_id].len(),
                    );
                    list_to_queries[list_id]
                        .iter()
                        .map(|&qi| {
                            let query = &processed[qi * d..(qi + 1) * d];
                            let mut local_heap = ReaderTopKHeap::new(k);
                            rows.scan(query, d, metric, &mut local_heap)?;
                            Ok((qi, local_heap.into_sorted()))
                        })
                        .collect::<io::Result<Vec<_>>>()
                })
                .collect::<io::Result<Vec<_>>>()?;
            for list_results in per_list_results {
                for (qi, results) in list_results {
                    merge_flat_results(&mut heaps[qi], results);
                }
            }
        } else {
            for list in &loaded_lists {
                let list_id = list.list_id;
                let rows = FlatBatchRows::new(
                    &list.ids,
                    list.vectors(),
                    d,
                    filter,
                    list_to_queries[list_id].len(),
                );
                for &qi in &list_to_queries[list_id] {
                    let query = &processed[qi * d..(qi + 1) * d];
                    rows.scan(query, d, metric, &mut heaps[qi])?;
                }
            }
        }
        batch_start = batch_end;
    }

    let mut result_ids = vec![-1i64; nq * k];
    let mut result_dists = vec![f32::MAX; nq * k];
    for (qi, heap) in heaps.into_iter().enumerate() {
        let sorted = heap.into_sorted();
        let base = qi * k;
        for (i, &(dist, id)) in sorted.iter().enumerate() {
            result_ids[base + i] = id;
            result_dists[base + i] = dist;
        }
    }

    Ok((result_ids, result_dists))
}

pub fn search_batch_ivfflat_reader_roaring_filter<R: SeekRead>(
    reader: &mut IVFFlatIndexReader<R>,
    queries: &[f32],
    nq: usize,
    k: usize,
    nprobe: usize,
    roaring_filter_bytes: &[u8],
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    search_batch_ivfflat_reader_roaring_filter_range(
        reader,
        queries,
        nq,
        k,
        0,
        nprobe,
        &[],
        &[],
        roaring_filter_bytes,
    )
}

pub(crate) fn search_batch_ivfflat_reader_roaring_filter_range<R: SeekRead>(
    reader: &mut IVFFlatIndexReader<R>,
    queries: &[f32],
    nq: usize,
    k: usize,
    probe_start: usize,
    probe_end: usize,
    seed_ids: &[i64],
    seed_distances: &[f32],
    roaring_filter_bytes: &[u8],
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    let filter = decode_roaring_filter(roaring_filter_bytes)?;
    search_batch_ivfflat_reader_filter_range(
        reader,
        queries,
        nq,
        k,
        probe_start,
        probe_end,
        seed_ids,
        seed_distances,
        Some(&filter),
    )
}

fn validate_batch_seed(
    seed_ids: &[i64],
    seed_distances: &[f32],
    nq: usize,
    k: usize,
) -> io::Result<()> {
    let expected = nq
        .checked_mul(k)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "nq * k overflows usize"))?;
    if (seed_ids.is_empty() && seed_distances.is_empty())
        || (seed_ids.len() == expected && seed_distances.len() == expected)
    {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "seed result lengths must both equal nq * k",
        ))
    }
}

fn seed_flat_heaps(
    heaps: &mut [ReaderTopKHeap],
    seed_ids: &[i64],
    seed_distances: &[f32],
    k: usize,
) {
    for (query_index, heap) in heaps.iter_mut().enumerate() {
        let start = query_index * k;
        for (&id, &distance) in seed_ids
            .get(start..start + k)
            .unwrap_or_default()
            .iter()
            .zip(seed_distances.get(start..start + k).unwrap_or_default())
        {
            if distance != f32::MAX {
                heap.push(distance, id);
            }
        }
    }
}

// Arc<[f32]> stores both reference counts and the slice in one allocation.
// Use the padded layout for every charge and refund, including short lists.
fn cosine_norm_bytes(rows: usize) -> usize {
    use std::alloc::Layout;
    Layout::array::<f32>(rows)
        .and_then(|data| Layout::new::<[usize; 2]>().extend(data))
        .map_or(usize::MAX, |(layout, _)| layout.pad_to_align().size())
}

struct CachedFlatList {
    list: Arc<FlatListData>,
    cosine_norms: Option<Arc<[f32]>>,
    building_norms: bool,
}

impl FlatListData {
    fn retained_bytes(&self) -> usize {
        #[cfg(target_endian = "little")]
        let decoded_bytes = 0;
        #[cfg(target_endian = "big")]
        let decoded_bytes = self
            .payload
            .decoded_vectors
            .as_ref()
            .map_or(0, |values| values.capacity() * size_of::<f32>());
        size_of::<FlatListData>()
            + 2 * size_of::<usize>()
            + self.ids.capacity() * size_of::<i64>()
            + self.payload.storage.retained_bytes()
            + decoded_bytes
    }
}

/// FIFO avoids per-hit mutation/allocation. Slot and queue capacities, Arc
/// headers, decoded IDs and aligned payload allocations all count toward the
/// retained budget. Transient I/O and query-local selections are not retained.
#[derive(Default)]
struct FlatListCache {
    entries: Vec<Option<CachedFlatList>>,
    order: VecDeque<usize>,
    capacity_bytes: usize,
    retained_bytes: usize,
    norm_bytes: usize,
    pending_norm_bytes: usize,
}

impl FlatListCache {
    fn new(nlist: usize, budget: usize) -> Option<Self> {
        let fixed = nlist.checked_mul(size_of::<Option<CachedFlatList>>() + size_of::<usize>())?;
        if budget <= fixed {
            return None;
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(nlist).ok()?;
        entries.resize_with(nlist, || None);
        let mut order = VecDeque::<usize>::new();
        order.try_reserve_exact(nlist).ok()?;
        let fixed = entries.capacity() * size_of::<Option<CachedFlatList>>()
            + order.capacity() * size_of::<usize>();
        if budget <= fixed {
            return None;
        }
        Some(Self {
            entries,
            order,
            capacity_bytes: budget - fixed,
            retained_bytes: 0,
            norm_bytes: 0,
            pending_norm_bytes: 0,
        })
    }

    fn remove(&mut self, list_id: usize) -> Option<CachedFlatList> {
        let entry = self.entries[list_id].take()?;
        let norms = entry
            .cosine_norms
            .as_ref()
            .map_or(0, |norms| cosine_norm_bytes(norms.len()));
        self.norm_bytes -= norms;
        self.retained_bytes -= entry.list.retained_bytes() + norms;
        Some(entry)
    }

    fn cosine_norms(
        cache: &Mutex<Self>,
        list: &Arc<FlatListData>,
        populate: bool,
        compute: impl FnOnce() -> Arc<[f32]>,
    ) -> Option<Arc<[f32]>> {
        let bytes = cosine_norm_bytes(list.ids.len());
        {
            let mut guard = cache.lock().unwrap();
            let available = guard.capacity_bytes - guard.retained_bytes;
            let available = available.saturating_sub(guard.pending_norm_bytes);
            let entry = guard.entries.get_mut(list.list_id)?.as_mut()?;
            if !Arc::ptr_eq(&entry.list, list) {
                return None;
            }
            if entry.cosine_norms.is_some()
                || !populate
                || entry.building_norms
                || list.ids.is_empty()
                || bytes > available
            {
                return entry.cosine_norms.clone();
            }
            entry.building_norms = true;
            guard.pending_norm_bytes += bytes;
        }

        // An unrelated hit can proceed while we allocate and scan this list.
        // Posting lists have priority and may reclaim the space meanwhile.
        let norms = compute();
        let mut guard = cache.lock().unwrap();
        guard.pending_norm_bytes -= bytes;
        let available = guard.capacity_bytes - guard.retained_bytes;
        let entry = guard.entries.get_mut(list.list_id)?.as_mut()?;
        if !Arc::ptr_eq(&entry.list, list) || !entry.building_norms {
            return None;
        }
        entry.building_norms = false;
        if bytes > available {
            return None;
        }
        entry.cosine_norms = Some(Arc::clone(&norms));
        guard.retained_bytes += bytes;
        guard.norm_bytes += bytes;
        Some(norms)
    }

    fn insert(&mut self, list: &Arc<FlatListData>) -> Vec<CachedFlatList> {
        let bytes = list.retained_bytes();
        let list_id = list.list_id;
        if bytes > self.capacity_bytes || self.entries.get(list_id).is_none_or(Option::is_some) {
            return Vec::new();
        }
        // Drop optional norms before evicting decoded posting lists.
        if bytes > self.capacity_bytes - self.retained_bytes && self.norm_bytes > 0 {
            for &id in &self.order {
                if let Some(norms) = self.entries[id]
                    .as_mut()
                    .and_then(|e| e.cosine_norms.take())
                {
                    let freed = cosine_norm_bytes(norms.len());
                    self.norm_bytes -= freed;
                    self.retained_bytes -= freed;
                    if bytes <= self.capacity_bytes - self.retained_bytes || self.norm_bytes == 0 {
                        break;
                    }
                }
            }
        }
        let mut evicted = Vec::new();
        while bytes > self.capacity_bytes - self.retained_bytes {
            let oldest = self.order.pop_front().expect("nonempty cache over budget");
            evicted.extend(self.remove(oldest));
        }
        self.retained_bytes += bytes;
        self.order.push_back(list_id);
        self.entries[list_id] = Some(CachedFlatList {
            list: Arc::clone(list),
            cosine_norms: None,
            building_norms: false,
        });
        evicted
    }
}

/// Batch-local selection. Compact eligible rows once when several queries
/// share a partition, retaining row order and the exact stored vector bits.
/// The unfiltered and all-allowed paths borrow the original payload.
struct FlatBatchRows<'a> {
    ids: Cow<'a, [i64]>,
    vectors: Cow<'a, [f32]>,
    filter: Option<&'a dyn RowIdFilter>,
}

impl<'a> FlatBatchRows<'a> {
    fn new(
        ids: &'a [i64],
        vectors: &'a [f32],
        d: usize,
        filter: Option<&'a dyn RowIdFilter>,
        query_count: usize,
    ) -> Self {
        let mut rows = Self {
            ids: Cow::Borrowed(ids),
            vectors: Cow::Borrowed(vectors),
            filter,
        };
        // Copying long vectors needs more reuse to amortize its bandwidth.
        // Four-query 960D scans with a 99% allow-list regressed by 6% when
        // compacted, so small high-dimensional batches retain direct filtering.
        if query_count < 4 || (d > 128 && query_count < 8) {
            return rows;
        }
        if let Some(filter) = filter {
            let selected = ids
                .iter()
                .enumerate()
                .filter_map(|(row, &id)| filter.contains(id).then_some(row))
                .collect::<Vec<_>>();
            rows.filter = None;
            if selected.len() != ids.len() {
                let mut selected_vectors = Vec::with_capacity(selected.len() * d);
                let mut selected_ids = Vec::with_capacity(selected.len());
                for row in selected {
                    selected_ids.push(ids[row]);
                    selected_vectors.extend_from_slice(&vectors[row * d..(row + 1) * d]);
                }
                rows.ids = Cow::Owned(selected_ids);
                rows.vectors = Cow::Owned(selected_vectors);
            }
        }
        rows
    }

    fn scan<C: Collector>(
        &self,
        query: &[f32],
        d: usize,
        metric: MetricType,
        collector: &mut C,
    ) -> io::Result<()> {
        scan_flat_rows(
            query,
            &self.ids,
            &self.vectors,
            d,
            metric,
            self.filter,
            collector,
        )
    }
}

fn scan_flat_list<C: Collector>(
    query: &[f32],
    list: &FlatListData,
    d: usize,
    metric: MetricType,
    filter: Option<&dyn RowIdFilter>,
    collector: &mut C,
    norms: Option<&[f32]>,
) -> io::Result<()> {
    scan_flat_rows_with_norms(
        query,
        &list.ids,
        list.vectors(),
        d,
        metric,
        filter,
        collector,
        norms,
    )
}

fn scan_flat_rows<C: Collector>(
    query: &[f32],
    ids: &[i64],
    vectors: &[f32],
    d: usize,
    metric: MetricType,
    filter: Option<&dyn RowIdFilter>,
    collector: &mut C,
) -> io::Result<()> {
    scan_flat_rows_with_norms(query, ids, vectors, d, metric, filter, collector, None)
}

#[allow(clippy::too_many_arguments)]
fn scan_flat_rows_with_norms<C: Collector>(
    query: &[f32],
    ids: &[i64],
    vectors: &[f32],
    d: usize,
    metric: MetricType,
    filter: Option<&dyn RowIdFilter>,
    collector: &mut C,
    vector_norms: Option<&[f32]>,
) -> io::Result<()> {
    debug_assert!(vector_norms.is_none_or(|norms| norms.len() == ids.len()));
    // In cosine mode this caches the query norm once per list instead of
    // recomputing it for every candidate vector.
    let distance_context = QueryDistance::new(query, metric);
    // Cached cosine lists can share query loads across four candidates. Keep
    // heap insertion in row order, including ties, and retain the filtered and
    // streaming paths so sparse predicates do not compute rejected vectors.
    if !C::VALIDATE_COSINE_INPUTS && metric == MetricType::Cosine && filter.is_none() {
        if let Some(norms) = vector_norms {
            let mut row = 0;
            while row + 4 <= ids.len() {
                let batch = std::array::from_fn(|i| &vectors[(row + i) * d..(row + i + 1) * d]);
                let distances = distance_context
                    .cosine_distances_to_four(batch, std::array::from_fn(|i| norms[row + i]));
                for (i, distance) in distances.into_iter().enumerate() {
                    collector.push(ids[row + i], distance)?;
                }
                row += 4;
            }
            for local_idx in row..ids.len() {
                let vector = &vectors[local_idx * d..(local_idx + 1) * d];
                collector.push(
                    ids[local_idx],
                    distance_context.distance_to(vector, Some(norms[local_idx])),
                )?;
            }
            return Ok(());
        }
    }
    // A short vector cannot stop before the first 128-component L2 probe.
    // Score four rows together to share query loads and independent SIMD
    // accumulators; preserve the scalar kernel's bits and row admission order.
    let mut start = 0;
    if C::BATCH_SHORT_L2 && metric == MetricType::L2 && d <= 128 && filter.is_none() {
        while start + 4 <= ids.len() {
            let distances = fvec_l2sqr_four(
                query,
                &vectors[start * d..(start + 1) * d],
                &vectors[(start + 1) * d..(start + 2) * d],
                &vectors[(start + 2) * d..(start + 3) * d],
                &vectors[(start + 3) * d..(start + 4) * d],
            );
            for (offset, distance) in distances.into_iter().enumerate() {
                if distance > collector.cutoff() {
                    collector.note_abandoned();
                } else {
                    collector.push(ids[start + offset], distance)?;
                }
            }
            start += 4;
        }
    }
    for (local_idx, &id) in ids.iter().enumerate().skip(start) {
        if filter.is_some_and(|value| !value.contains(id)) {
            continue;
        }
        let vector = &vectors[local_idx * d..(local_idx + 1) * d];
        let vector_norm = if C::VALIDATE_COSINE_INPUTS && metric == MetricType::Cosine {
            Some(checked_cosine_norm(vector)?)
        } else {
            None
        };
        let distance = if metric == MetricType::L2 {
            // One traversal, whatever the outcome: the kernel abandons against
            // the collector's cutoff and otherwise hands back the value
            // `fvec_l2sqr` would have computed, so an admitted candidate is not
            // walked a second time to obtain its distance. An infinite cutoff
            // needs no special case -- nothing compares above it, so the row is
            // simply computed.
            match fvec_l2sqr_unless_exceeds(query, vector, collector.cutoff()) {
                Some(distance) => distance,
                None => {
                    collector.note_abandoned();
                    continue;
                }
            }
        } else {
            distance_context.distance_to(
                vector,
                vector_norm.or_else(|| vector_norms.map(|norms| norms[local_idx])),
            )
        };
        collector.push(id, distance)?;
    }
    Ok(())
}

fn merge_flat_results(heap: &mut ReaderTopKHeap, results: Vec<(f32, i64)>) {
    for (distance, id) in results {
        heap.push(distance, id);
    }
}

fn padded_flat_results(heap: ReaderTopKHeap, k: usize) -> (Vec<i64>, Vec<f32>) {
    let sorted = heap.into_sorted();
    let mut labels = sorted.iter().map(|&(_, id)| id).collect::<Vec<_>>();
    let mut distances = sorted
        .iter()
        .map(|&(distance, _)| distance)
        .collect::<Vec<_>>();
    labels.resize(k, -1);
    distances.resize(k, f32::MAX);
    (labels, distances)
}

fn write_u32_le(out: &mut dyn SeekWrite, v: u32) -> io::Result<()> {
    out.write_all(&v.to_le_bytes())
}

fn write_i32_le(out: &mut dyn SeekWrite, v: i32) -> io::Result<()> {
    out.write_all(&v.to_le_bytes())
}

fn write_i64_le(out: &mut dyn SeekWrite, v: i64) -> io::Result<()> {
    out.write_all(&v.to_le_bytes())
}

fn write_f32_slice(
    out: &mut dyn SeekWrite,
    data: &[f32],
    buffer: &mut Vec<u8>,
    buffer_limit: usize,
) -> io::Result<()> {
    write_f32_iter(out, data.iter(), buffer, buffer_limit)
}

fn write_f32_iter<'a>(
    out: &mut dyn SeekWrite,
    data: impl Iterator<Item = &'a f32>,
    buffer: &mut Vec<u8>,
    buffer_limit: usize,
) -> io::Result<()> {
    let buffer_limit = buffer_limit.max(1);
    buffer.clear();
    for value in data {
        let bytes = value.to_le_bytes();
        let mut offset = 0;
        while offset < bytes.len() {
            let len = (buffer_limit - buffer.len()).min(bytes.len() - offset);
            buffer.extend_from_slice(&bytes[offset..offset + len]);
            offset += len;
            if buffer.len() == buffer_limit {
                out.write_all(buffer)?;
                buffer.clear();
            }
        }
    }
    if !buffer.is_empty() {
        out.write_all(buffer)?;
        buffer.clear();
    }
    Ok(())
}

fn validate_positive_i32(val: i32, field: &str) -> io::Result<i32> {
    if val <= 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid header field {}: {} (must be positive)", field, val),
        ));
    }
    Ok(val)
}

fn validate_index_shape(index: &IVFFlatIndex) -> io::Result<()> {
    if index.d == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "dimension must be greater than 0",
        ));
    }
    if index.nlist == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "nlist must be greater than 0",
        ));
    }
    if index.ids.len() != index.nlist || index.vectors.len() != index.nlist {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "IVF-FLAT list storage does not match nlist",
        ));
    }
    let centroid_len = checked_section_size(index.nlist, index.d)?;
    if index.quantizer_centroids().len() != centroid_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "centroid length {} does not match nlist*d {}",
                index.quantizer_centroids().len(),
                centroid_len
            ),
        ));
    }
    for list_id in 0..index.nlist {
        let expected_vector_len =
            index.ids[list_id]
                .len()
                .checked_mul(index.d)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "IVF-FLAT vector length overflow",
                    )
                })?;
        if index.vectors[list_id].len() != expected_vector_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "list {} vector length {} does not match ids*d {}",
                    list_id,
                    index.vectors[list_id].len(),
                    expected_vector_len
                ),
            ));
        }
    }
    Ok(())
}

fn usize_to_i32(value: usize, field: &str) -> io::Result<i32> {
    if value > i32::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} exceeds i32 length limit: {}", field, value),
        ));
    }
    Ok(value as i32)
}

fn usize_to_i64(value: usize, field: &str) -> io::Result<i64> {
    if value > i64::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} exceeds i64 length limit: {}", field, value),
        ));
    }
    Ok(value as i64)
}

fn u64_to_i64(value: u64, field: &str) -> io::Result<i64> {
    if value > i64::MAX as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} exceeds i64 offset limit: {}", field, value),
        ));
    }
    Ok(value as i64)
}

const MAX_SECTION_ELEMENTS: usize = 1 << 30;

fn checked_section_size(a: usize, b: usize) -> io::Result<usize> {
    let result = a.checked_mul(b).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "section size overflow in IVF-FLAT header",
        )
    })?;
    if result > MAX_SECTION_ELEMENTS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "section size {} exceeds maximum {}",
                result, MAX_SECTION_ELEMENTS
            ),
        ));
    }
    Ok(result)
}

fn checked_list_offset(offset: i64, list_id: usize) -> io::Result<u64> {
    if offset < 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("negative list offset {} at list {}", offset, list_id),
        ));
    }
    Ok(offset as u64)
}

fn checked_list_bytes(count: usize, bytes_per_entry: usize) -> io::Result<usize> {
    count.checked_mul(bytes_per_entry).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "IVF-FLAT list byte size overflow",
        )
    })
}

fn encode_varint(mut val: u64, buf: &mut Vec<u8>) {
    while val >= 0x80 {
        buf.push((val as u8) | 0x80);
        val >>= 7;
    }
    buf.push(val as u8);
}

fn decode_varint(buf: &[u8], pos: &mut usize) -> io::Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated varint",
            ));
        }
        let b = buf[*pos] as u64;
        *pos += 1;
        let payload = b & 0x7F;
        if shift == 63 && payload > 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "varint exceeds u64 range",
            ));
        }
        val |= payload << shift;
        if b & 0x80 == 0 {
            break;
        }
        shift += 7;
        if shift > 63 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "varint exceeds 64 bits",
            ));
        }
    }
    Ok(val)
}

fn encode_delta_varint_ids(ids: &[i64]) -> (i64, Vec<u8>) {
    if ids.is_empty() {
        return (0, Vec::new());
    }
    let base = ids[0];
    let mut buf = Vec::with_capacity(ids.len() * 2);
    let mut prev = base;
    for &id in ids {
        let delta = (id as u64).wrapping_sub(prev as u64);
        encode_varint(delta, &mut buf);
        prev = id;
    }
    (base, buf)
}

fn decode_delta_varint_ids(base: i64, buf: &[u8], count: usize) -> io::Result<Vec<i64>> {
    let mut ids = Vec::with_capacity(count);
    let mut pos = 0;
    let mut current = base as u64;
    let mut prev_signed = base;
    for _ in 0..count {
        let delta = decode_varint(buf, &mut pos)?;
        current = current.wrapping_add(delta);
        let id = current as i64;
        if id < prev_signed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "decoded ID sequence is not monotonically non-decreasing",
            ));
        }
        prev_signed = id;
        ids.push(id);
    }
    Ok(ids)
}

fn decode_roaring_filter(bytes: &[u8]) -> io::Result<RoaringTreemap> {
    RoaringTreemap::deserialize_from(bytes).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid RoaringTreemap filter: {}", e),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::MetricType;
    use crate::io::{PosWriter, ReadRequest};
    use crate::ivfflat::IVFFlatIndex;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;

    fn balanced_flat_index(d: usize, nlist: usize, rows_per_list: usize) -> IVFFlatIndex {
        let mut index = IVFFlatIndex::new(d, nlist, MetricType::L2);
        index.set_quantizer_centroids(
            (0..nlist)
                .flat_map(|list_id| {
                    (0..d).map(move |dimension| list_id as f32 * 10.0 + dimension as f32 * 0.01)
                })
                .collect(),
        );
        for list_id in 0..nlist {
            index.ids[list_id] = (0..rows_per_list)
                .map(|row| (list_id * rows_per_list + row) as i64)
                .collect();
            index.vectors[list_id] = (0..rows_per_list)
                .flat_map(|row| {
                    (0..d).map(move |dimension| {
                        list_id as f32 * 10.0 + row as f32 * 0.001 + dimension as f32 * 0.01
                    })
                })
                .collect();
        }
        index
    }

    fn serialized_flat_index(index: &IVFFlatIndex) -> Vec<u8> {
        let mut bytes = Vec::new();
        write_ivfflat_index(index, &mut PosWriter::new(&mut bytes)).unwrap();
        bytes
    }

    struct MaxWriteWriter {
        bytes: Vec<u8>,
        max_write: usize,
    }

    impl SeekWrite for MaxWriteWriter {
        fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
            self.max_write = self.max_write.max(buf.len());
            self.bytes.extend_from_slice(buf);
            Ok(())
        }

        fn pos(&self) -> u64 {
            self.bytes.len() as u64
        }
    }

    #[test]
    fn cached_cosine_preserves_parallel_cutoff_ties() {
        let d = 16;
        let mut index = balanced_flat_index(d, 2, 32768);
        index.metric = MetricType::Cosine;
        for list in &mut index.vectors {
            for vector in list.chunks_exact_mut(d) {
                vector.fill(0.0);
                vector[1] = 1.0;
            }
        }
        index.vectors[1][d] = 1.0;
        index.vectors[1][d + 1] = 0.0;
        let bytes = serialized_flat_index(&index);
        let mut baseline = IVFFlatIndexReader::open(Cursor::new(bytes.clone())).unwrap();
        let mut cached = IVFFlatIndexReader::open_with_options(
            Cursor::new(bytes),
            VectorIndexReaderOptions::new(16 << 20),
        )
        .unwrap();
        let mut query = [0.0; 16];
        query[0] = 1.0;
        let expected = baseline.search(&query, 2, 2).unwrap();
        assert_eq!(expected.1, [0.0, 1.0]);
        for _ in 0..2 {
            assert_eq!(cached.search(&query, 2, 2).unwrap(), expected);
        }
        let (lists, reads) = cached.read_scan_lists(&[0, 1]).unwrap();
        assert_eq!(reads, 0);
        assert!(lists.iter().all(|list| cached
            .list_cache
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .entries[list.list_id]
            .as_ref()
            .unwrap()
            .cosine_norms
            .as_ref()
            .unwrap()
            .len()
            == list.ids.len()));
    }

    #[test]
    fn ivfflat_chunked_writer_preserves_format_and_bounds() {
        const TEST_BUDGET: usize = 64;

        let mut index = IVFFlatIndex::new(3, 1, MetricType::L2);
        index.set_quantizer_centroids(vec![1.0, 2.0, 3.0]);
        index.ids[0] = vec![50, 10, 40, 20, 30, 60, 0];
        index.vectors[0] = index.ids[0]
            .iter()
            .flat_map(|&id| [id as f32, id as f32 + 0.25, id as f32 + 0.5])
            .collect();

        let expected_bytes = serialized_flat_index(&index);
        let mut chunked = MaxWriteWriter {
            bytes: Vec::new(),
            max_write: 0,
        };
        write_ivfflat_index_with_buffer_limit(&index, &mut chunked, TEST_BUDGET).unwrap();

        assert_eq!(chunked.bytes, expected_bytes);
        assert!(chunked.max_write <= TEST_BUDGET);

        let mut reader = IVFFlatIndexReader::open(Cursor::new(chunked.bytes)).unwrap();
        let (ids, vectors) = reader.read_inverted_list(0).unwrap();
        assert_eq!(ids, vec![0, 10, 20, 30, 40, 50, 60]);
        assert_eq!(
            vectors,
            ids.iter()
                .flat_map(|&id| [id as f32, id as f32 + 0.25, id as f32 + 0.5])
                .collect::<Vec<_>>()
        );

        let wide_dimension = TEST_BUDGET / size_of::<f32>() + 1;
        let mut wide_index = IVFFlatIndex::new(wide_dimension, 1, MetricType::L2);
        wide_index.set_quantizer_centroids(vec![0.0; wide_dimension]);
        wide_index.ids[0] = vec![1];
        wide_index.vectors[0] = vec![1.0; wide_dimension];
        let mut wide = MaxWriteWriter {
            bytes: Vec::new(),
            max_write: 0,
        };
        write_ivfflat_index_with_buffer_limit(&wide_index, &mut wide, TEST_BUDGET).unwrap();
        assert!(wide.max_write <= TEST_BUDGET);
    }

    #[test]
    fn ivfflat_streamed_list_reader_matches_full_payload() {
        let index = balanced_flat_index(8, 1, 257);
        let bytes = serialized_flat_index(&index);
        let mut full_reader = IVFFlatIndexReader::open(Cursor::new(bytes.clone())).unwrap();
        let expected = full_reader.read_inverted_list(0).unwrap();
        let mut streamed_reader = IVFFlatIndexReader::open(Cursor::new(bytes)).unwrap();
        let mut actual_ids = Vec::new();
        let mut actual_vectors = Vec::new();
        streamed_reader
            .for_each_streamed_list_chunk(0, |ids, vectors| {
                actual_ids.extend_from_slice(ids);
                actual_vectors.extend_from_slice(vectors);
                Ok(())
            })
            .unwrap();
        assert_eq!(actual_ids, expected.0);
        assert_eq!(actual_vectors, expected.1);
    }

    struct ThreadTrackingFilter {
        workers: AtomicU64,
    }

    impl RowIdFilter for ThreadTrackingFilter {
        fn contains(&self, _id: i64) -> bool {
            if let Some(worker) = rayon::current_thread_index() {
                self.workers.fetch_or(1u64 << worker, Ordering::Relaxed);
            }
            true
        }
    }

    struct CountingReader {
        inner: Cursor<Vec<u8>>,
        calls: Arc<AtomicUsize>,
    }

    impl SeekRead for CountingReader {
        fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.pread(ranges)
        }
    }

    #[test]
    fn test_ivfflat_write_read_search_roundtrip() {
        let d = 4;
        let nlist = 4;
        let n = 128;
        let data: Vec<f32> = (0..n)
            .flat_map(|i| {
                let cluster = (i % nlist) as f32 * 100.0;
                [cluster + i as f32 * 0.01, 1.0, 2.0, 3.0]
            })
            .collect();
        let ids: Vec<i64> = (1000..1000 + n as i64).collect();

        let mut index = IVFFlatIndex::new(d, nlist, MetricType::L2);
        index.train(&data, n);
        index.add(&data, &ids, n);

        let mut expected_distances = vec![0.0; 5];
        let mut expected_labels = vec![0; 5];
        index.search(
            &data[7 * d..8 * d],
            1,
            5,
            nlist,
            &mut expected_distances,
            &mut expected_labels,
        );

        let mut buf = Vec::new();
        let mut writer = PosWriter::new(&mut buf);
        write_ivfflat_index(&index, &mut writer).unwrap();

        let mut reader = IVFFlatIndexReader::open(Cursor::new(buf)).unwrap();
        let (labels, distances) = reader.search(&data[7 * d..8 * d], 5, nlist).unwrap();

        assert_eq!(labels, expected_labels);
        assert_eq!(distances, expected_distances);
    }

    #[test]
    fn test_ivfflat_reader_handles_unaligned_vector_suffix_without_copy_contract_change() {
        let mut index = IVFFlatIndex::new(3, 1, MetricType::L2);
        index.set_quantizer_centroids(vec![0.0; 3]);
        // These deltas occupy 1, 2, and 3 bytes, so the raw-vector suffix
        // starts at byte 18 inside the list payload instead of a f32 boundary.
        index.ids[0] = vec![1, 130, 16_515];
        index.vectors[0] = vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let (_, encoded_ids) = encode_delta_varint_ids(&index.ids[0]);
        assert_eq!((12 + encoded_ids.len()) % align_of::<f32>(), 2);

        let mut reader =
            IVFFlatIndexReader::open(Cursor::new(serialized_flat_index(&index))).unwrap();
        let mut direct_lists = reader.read_inverted_lists(&[0]).unwrap();
        let direct = direct_lists.pop().unwrap();
        assert_eq!(
            direct.vectors().as_ptr().align_offset(align_of::<f32>()),
            0,
            "the direct scan buffer must repair the unaligned on-disk suffix"
        );
        assert_eq!(direct.vectors(), index.vectors[0]);

        let (ids, vectors) = reader.read_inverted_list(0).unwrap();
        assert_eq!(ids, index.ids[0]);
        assert_eq!(vectors, index.vectors[0]);

        let (result_ids, distances) = reader.search(&[1.0, 2.0, 3.0], 1, 1).unwrap();
        assert_eq!(result_ids, vec![130]);
        assert_eq!(distances, vec![0.0]);
    }

    #[test]
    fn test_ivfflat_reader_cosine_matches_in_memory_with_zero_vector() {
        let d = 2;
        let data = vec![3.0, 4.0, 0.0, 0.0, -3.0, -4.0, 4.0, 3.0];
        let ids = vec![10, 11, 12, 13];
        let query = [3.0, 4.0];
        let mut index = IVFFlatIndex::new(d, 1, MetricType::Cosine);
        index.train(&data, ids.len());
        index.add(&data, &ids, ids.len());

        let mut expected_distances = vec![0.0; ids.len()];
        let mut expected_labels = vec![0; ids.len()];
        index.search(
            &query,
            1,
            ids.len(),
            1,
            &mut expected_distances,
            &mut expected_labels,
        );

        let mut reader =
            IVFFlatIndexReader::open(Cursor::new(serialized_flat_index(&index))).unwrap();
        let actual = reader.search(&query, ids.len(), 1).unwrap();
        assert_eq!(actual.0, expected_labels);
        assert_eq!(actual.1, expected_distances);
    }

    #[test]
    fn test_ivfflat_reader_search_with_filter() {
        use std::collections::HashSet;

        let d = 2;
        let nlist = 1;
        let data = vec![0.0, 0.0, 0.1, 0.0, 10.0, 10.0];
        let ids = vec![10, 11, 12];

        let mut index = IVFFlatIndex::new(d, nlist, MetricType::L2);
        index.train(&data, 3);
        index.add(&data, &ids, 3);

        let mut buf = Vec::new();
        let mut writer = PosWriter::new(&mut buf);
        write_ivfflat_index(&index, &mut writer).unwrap();

        let filter: HashSet<i64> = [12].into_iter().collect();
        let mut reader = IVFFlatIndexReader::open(Cursor::new(buf)).unwrap();
        let (labels, distances) = reader
            .search_with_filter(&[0.0, 0.0], 2, 1, Some(&filter))
            .unwrap();

        assert_eq!(labels, vec![12, -1]);
        assert_eq!(distances[0], 200.0);
        assert_eq!(distances[1], f32::MAX);
    }

    #[test]
    fn test_ivfflat_reader_search_with_roaring_filter_bytes() {
        let d = 2;
        let nlist = 1;
        let data = vec![0.0, 0.0, 0.1, 0.0, 10.0, 10.0];
        let ids = vec![10, 11, 12];

        let mut index = IVFFlatIndex::new(d, nlist, MetricType::L2);
        index.train(&data, 3);
        index.add(&data, &ids, 3);

        let mut buf = Vec::new();
        let mut writer = PosWriter::new(&mut buf);
        write_ivfflat_index(&index, &mut writer).unwrap();

        let mut allowed = RoaringTreemap::new();
        allowed.insert(12);
        let mut filter_bytes = Vec::new();
        allowed.serialize_into(&mut filter_bytes).unwrap();

        let mut reader = IVFFlatIndexReader::open(Cursor::new(buf)).unwrap();
        let (labels, distances) = reader
            .search_with_roaring_filter(&[0.0, 0.0], 2, 1, &filter_bytes)
            .unwrap();

        assert_eq!(labels, vec![12, -1]);
        assert_eq!(distances[0], 200.0);
        assert_eq!(distances[1], f32::MAX);
    }

    #[test]
    fn test_ivfflat_batch_reader_matches_single_reader_search() {
        let d = 4;
        let nlist = 4;
        let n = 128;
        let data: Vec<f32> = (0..n)
            .flat_map(|i| {
                let cluster = (i % nlist) as f32 * 100.0;
                [cluster + i as f32 * 0.01, 1.0, 2.0, 3.0]
            })
            .collect();
        let ids: Vec<i64> = (1000..1000 + n as i64).collect();

        let mut index = IVFFlatIndex::new(d, nlist, MetricType::L2);
        index.train(&data, n);
        index.add(&data, &ids, n);

        let mut buf = Vec::new();
        let mut writer = PosWriter::new(&mut buf);
        write_ivfflat_index(&index, &mut writer).unwrap();

        let queries = [&data[7 * d..8 * d], &data[63 * d..64 * d]].concat();
        let k = 5;
        let nprobe = 3;
        let mut batch_reader = IVFFlatIndexReader::open(Cursor::new(buf.clone())).unwrap();
        let (batch_labels, batch_distances) =
            search_batch_ivfflat_reader(&mut batch_reader, &queries, 2, k, nprobe).unwrap();

        for qi in 0..2 {
            let mut single_reader = IVFFlatIndexReader::open(Cursor::new(buf.clone())).unwrap();
            let query = &queries[qi * d..(qi + 1) * d];
            let (single_labels, single_distances) = single_reader.search(query, k, nprobe).unwrap();
            assert_eq!(&batch_labels[qi * k..(qi + 1) * k], single_labels);
            assert_eq!(&batch_distances[qi * k..(qi + 1) * k], single_distances);
        }
    }

    #[test]
    fn test_ivfflat_large_single_query_scans_lists_in_parallel() {
        let d = 16;
        let nlist = 8;
        let index = balanced_flat_index(d, nlist, 8192);
        let query = index.vectors[3][17 * d..18 * d].to_vec();
        let k = 10;
        let mut expected_distances = vec![0.0; k];
        let mut expected_labels = vec![0; k];
        index.search(
            &query,
            1,
            k,
            nlist,
            &mut expected_distances,
            &mut expected_labels,
        );

        let filter = ThreadTrackingFilter {
            workers: AtomicU64::new(0),
        };
        let mut reader =
            IVFFlatIndexReader::open(Cursor::new(serialized_flat_index(&index))).unwrap();
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                reader
                    .search_with_filter(&query, k, nlist, Some(&filter))
                    .unwrap()
            });

        let mut actual_pairs = actual.0.into_iter().zip(actual.1).collect::<Vec<_>>();
        let mut expected_pairs = expected_labels
            .into_iter()
            .zip(expected_distances)
            .collect::<Vec<_>>();
        actual_pairs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        expected_pairs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        assert_eq!(actual_pairs, expected_pairs);
        assert!(
            filter.workers.load(Ordering::Relaxed).count_ones() > 1,
            "a large single query should scan probed lists on multiple Rayon workers"
        );
    }

    #[test]
    fn test_ivfflat_batch_scans_lists_in_parallel_without_duplicate_reads() {
        let d = 16;
        let nlist = 8;
        let nq = 8;
        let k = 10;
        let index = balanced_flat_index(d, nlist, 1024);
        let queries = (0..nq)
            .flat_map(|query_index| {
                let row = query_index * 7;
                index.vectors[query_index][row * d..(row + 1) * d].iter()
            })
            .copied()
            .collect::<Vec<_>>();
        let bytes = serialized_flat_index(&index);
        let mut expected_ids = Vec::with_capacity(nq * k);
        let mut expected_distances = Vec::with_capacity(nq * k);
        for query in queries.chunks_exact(d) {
            let mut reader = IVFFlatIndexReader::open(Cursor::new(bytes.clone())).unwrap();
            let (ids, distances) = reader.search(query, k, nlist).unwrap();
            expected_ids.extend(ids);
            expected_distances.extend(distances);
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let source = CountingReader {
            inner: Cursor::new(bytes),
            calls: Arc::clone(&calls),
        };
        let mut reader = IVFFlatIndexReader::open(source).unwrap();
        reader.ensure_loaded().unwrap();
        calls.store(0, Ordering::Relaxed);
        let filter = ThreadTrackingFilter {
            workers: AtomicU64::new(0),
        };
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                search_batch_ivfflat_reader_filter(
                    &mut reader,
                    &queries,
                    nq,
                    k,
                    nlist,
                    Some(&filter),
                )
                .unwrap()
            });

        for query_index in 0..nq {
            let range = query_index * k..(query_index + 1) * k;
            assert!(
                actual.1[range.clone()]
                    .windows(2)
                    .all(|pair| pair[0] <= pair[1]),
                "parallel batch results must remain distance-sorted"
            );
            let mut actual_pairs = actual.0[range.clone()]
                .iter()
                .copied()
                .zip(actual.1[range.clone()].iter().copied())
                .collect::<Vec<_>>();
            let mut expected_pairs = expected_ids[range.clone()]
                .iter()
                .copied()
                .zip(expected_distances[range].iter().copied())
                .collect::<Vec<_>>();
            actual_pairs.sort_by_key(|&(id, _)| id);
            expected_pairs.sort_by_key(|&(id, _)| id);
            assert_eq!(actual_pairs, expected_pairs);
        }
        assert!(
            filter.workers.load(Ordering::Relaxed).count_ones() > 1,
            "a large batch should scan lists on multiple Rayon workers"
        );
        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "parallel scan must not duplicate the multi-range list read"
        );
    }

    #[test]
    fn ivfflat_batch_evaluates_a_shared_filter_once_per_list_row() {
        struct CountingFilter {
            calls: AtomicUsize,
            divisor: i64,
        }
        impl RowIdFilter for CountingFilter {
            fn contains(&self, id: i64) -> bool {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.divisor > 0 && id % self.divisor == 0
            }
        }
        for metric in [MetricType::L2, MetricType::InnerProduct, MetricType::Cosine] {
            let mut index = balanced_flat_index(16, 8, 37);
            index.metric = metric;
            let bytes = serialized_flat_index(&index);
            let queries = index.vectors[0][..8 * 16].to_vec();
            for divisor in [0, 1, 3] {
                let filter = CountingFilter {
                    calls: AtomicUsize::new(0),
                    divisor,
                };
                let mut reader = IVFFlatIndexReader::open(Cursor::new(bytes.clone())).unwrap();
                let actual = search_batch_ivfflat_reader_filter(
                    &mut reader,
                    &queries,
                    8,
                    10,
                    8,
                    Some(&filter),
                )
                .unwrap();
                assert_eq!(filter.calls.load(Ordering::Relaxed), 8 * 37);
                for (qi, query) in queries.chunks_exact(16).enumerate() {
                    let mut single = IVFFlatIndexReader::open(Cursor::new(bytes.clone())).unwrap();
                    let expected = single
                        .search_with_filter(query, 10, 8, Some(&filter))
                        .unwrap();
                    assert_eq!(actual.0[qi * 10..(qi + 1) * 10], expected.0);
                    assert_eq!(actual.1[qi * 10..(qi + 1) * 10], expected.1);
                }
            }
        }
    }

    #[test]
    fn ivfflat_reader_cache_entry_points_preserve_results_and_header_reads() {
        use crate::index::VectorIndexReader;

        let index = balanced_flat_index(16, 8, 37);
        let bytes = serialized_flat_index(&index);
        let query = &index.vectors[0][..16];
        let expected = IVFFlatIndexReader::open(Cursor::new(bytes.clone()))
            .unwrap()
            .search(query, 10, 8)
            .unwrap();
        for (unified, budget, cached) in [
            (false, None, false),
            (false, Some(0), false),
            (false, Some(1), false),
            (false, Some(1024 * 1024), true),
            (true, None, true),
            (true, Some(0), false),
            (true, Some(1), false),
            (true, Some(1024 * 1024), true),
        ] {
            let calls = Arc::new(AtomicUsize::new(0));
            let source = CountingReader {
                inner: Cursor::new(bytes.clone()),
                calls: Arc::clone(&calls),
            };
            let options = budget.map(VectorIndexReaderOptions::new);
            let mut reader = if unified {
                let reader = match options {
                    Some(options) => VectorIndexReader::open_with_options(source, options),
                    None => VectorIndexReader::open(source),
                }
                .unwrap();
                let VectorIndexReader::IvfFlat(reader) = reader else {
                    panic!("FLAT dispatch");
                };
                reader
            } else {
                match options {
                    Some(options) => IVFFlatIndexReader::open_with_options(source, options),
                    None => IVFFlatIndexReader::open(source),
                }
                .unwrap()
            };
            reader.ensure_loaded().unwrap();
            assert_eq!(calls.swap(0, Ordering::Relaxed), 2);
            assert_eq!(reader.search(query, 10, 8).unwrap(), expected);
            assert_eq!(calls.swap(0, Ordering::Relaxed), 1);
            assert_eq!(reader.search(query, 10, 8).unwrap(), expected);
            assert_eq!(calls.load(Ordering::Relaxed), usize::from(!cached));
        }
    }

    #[test]
    fn ivfflat_partition_cache_is_bounded_and_keeps_filters_query_local() {
        let index = balanced_flat_index(16, 4, 37);
        let bytes = serialized_flat_index(&index);
        let calls = Arc::new(AtomicUsize::new(0));
        let mut reader = IVFFlatIndexReader::open_with_options(
            CountingReader {
                inner: Cursor::new(bytes.clone()),
                calls: Arc::clone(&calls),
            },
            VectorIndexReaderOptions::new(1024 * 1024),
        )
        .unwrap();
        let (first, reads) = reader.read_scan_lists(&[0, 1]).unwrap();
        assert_eq!(reads, 2);
        let (again, reads) = reader.read_scan_lists(&[1, 0]).unwrap();
        assert_eq!(reads, 0);
        assert!(Arc::ptr_eq(&first[0], &again[1]));
        let mut cache = reader.list_cache.as_mut().unwrap().lock().unwrap();
        let bytes_per_list = cache.entries[0].as_ref().unwrap().list.retained_bytes();
        cache.capacity_bytes = bytes_per_list * 2;
        drop(cache);
        reader.read_scan_lists(&[2]).unwrap();
        let cache = reader.list_cache.as_ref().unwrap().lock().unwrap();
        assert!(cache.entries[0].is_none());
        assert!(cache.entries[1].is_some());
        assert!(cache.entries[2].is_some());
        assert!(cache.retained_bytes <= cache.capacity_bytes);
        drop(cache);
        reader.read_scan_lists(&[2, 2]).unwrap();
        assert_eq!(
            reader
                .list_cache
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .order
                .iter()
                .filter(|&&id| id == 2)
                .count(),
            1
        );
        let fixed = 4 * (size_of::<Option<CachedFlatList>>() + size_of::<usize>());
        reader.list_cache = FlatListCache::new(4, fixed + bytes_per_list - 1)
            .map(|cache| Arc::new(std::sync::Mutex::new(cache)));
        // A list larger than the cache is returned without being retained.
        reader.read_scan_lists(&[3]).unwrap();
        assert!(reader.list_cache.as_ref().unwrap().lock().unwrap().entries[3].is_none());

        let query = &index.vectors[0][..16];
        let filter: RoaringTreemap = (0..148u64).filter(|id| id % 3 == 0).collect();
        let mut uncached = IVFFlatIndexReader::open(Cursor::new(bytes)).unwrap();
        assert_eq!(
            reader
                .search_with_filter(query, 10, 4, Some(&filter))
                .unwrap(),
            uncached
                .search_with_filter(query, 10, 4, Some(&filter))
                .unwrap()
        );
        assert_eq!(
            reader.search(query, 10, 4).unwrap(),
            uncached.search(query, 10, 4).unwrap()
        );
    }

    #[test]
    fn flat_cache_preserves_hot_probes_with_a_small_reader_budget() {
        use crate::index::{VectorIndexReader, VectorSearchParams};

        // Leave room for eight decoded lists after the centroids, offset table
        // and FIFO slots. Most of the 1024 slots will never be probed.
        let mut index = balanced_flat_index(32, 1024, 64);
        let query = &index.vectors[0][..32];
        let params = VectorSearchParams::new(10, 8);
        let budget = if cfg!(target_endian = "big") {
            (256 << 10) + 8 * 64 * 32 * size_of::<f32>()
        } else {
            256 << 10
        };
        for metric in [MetricType::L2, MetricType::InnerProduct, MetricType::Cosine] {
            index.metric = metric;
            let bytes = serialized_flat_index(&index);
            for batch in [false, true] {
                let mut reader = VectorIndexReader::open_with_options(
                    Cursor::new(bytes.as_slice()),
                    VectorIndexReaderOptions::new(budget),
                )
                .unwrap();
                let mut search = || {
                    let result = if batch {
                        reader.search_batch(query, 1, params)
                    } else {
                        reader.search(query, params)
                    };
                    (result.unwrap(), reader.search_stats())
                };
                let (expected, cold) = search();
                assert_eq!(cold.cache_misses, 8);
                for _ in 0..2 {
                    let (actual, warm) = search();
                    assert_eq!(actual, expected);
                    assert_eq!(warm.read_bytes, 0, "{metric:?} batch={batch}");
                    assert_eq!(warm.cache_hits, 8);
                }
            }
        }
    }

    #[test]
    fn norm_builds_unlock_the_cache_and_refund_stale_reservations() {
        let mut index = balanced_flat_index(16, 2, 37);
        index.metric = MetricType::Cosine;
        let mut reader = IVFFlatIndexReader::open_with_options(
            Cursor::new(serialized_flat_index(&index)),
            VectorIndexReaderOptions::new(1 << 20),
        )
        .unwrap();
        let (lists, _) = reader.read_scan_lists(&[0, 1]).unwrap();
        let cache = reader.list_cache.as_ref().unwrap();
        let first = &lists[0];
        let other = &lists[1];
        let hit =
            FlatListCache::cosine_norms(cache, other, true, || vec![1.0; other.ids.len()].into())
                .unwrap();
        let original = cache.lock().unwrap().capacity_bytes;
        for evict in [false, true] {
            let stale = FlatListCache::cosine_norms(cache, first, true, || {
                assert!(cache.try_lock().is_ok());
                let pinned =
                    FlatListCache::cosine_norms(cache, other, false, || unreachable!()).unwrap();
                assert!(Arc::ptr_eq(&hit, &pinned));
                assert!(
                    FlatListCache::cosine_norms(cache, first, true, || unreachable!()).is_none()
                );
                let mut guard = cache.lock().unwrap();
                assert_eq!(guard.pending_norm_bytes, cosine_norm_bytes(first.ids.len()));
                if evict {
                    guard.remove(first.list_id);
                } else {
                    guard.capacity_bytes = guard.retained_bytes;
                }
                vec![1.0; first.ids.len()].into()
            });
            assert!(stale.is_none());
            let mut guard = cache.lock().unwrap();
            assert_eq!(guard.pending_norm_bytes, 0);
            assert_eq!(guard.norm_bytes, cosine_norm_bytes(other.ids.len()));
            guard.capacity_bytes = original;
        }
    }

    #[test]
    fn filtered_cosine_only_reuses_existing_norms() {
        let mut index = balanced_flat_index(16, 2, 37);
        index.metric = MetricType::Cosine;
        let bytes = serialized_flat_index(&index);
        let mut reader = IVFFlatIndexReader::open_with_options(
            Cursor::new(bytes.as_slice()),
            VectorIndexReaderOptions::new(1 << 20),
        )
        .unwrap();
        let q = &index.vectors[0][..16];
        let mut uncached = IVFFlatIndexReader::open(Cursor::new(bytes.as_slice())).unwrap();
        let filter: RoaringTreemap = [45].into_iter().collect();
        let expected = uncached.search_with_filter(q, 2, 2, Some(&filter)).unwrap();
        assert_eq!(expected.0, [45, -1]);

        search_batch_ivfflat_reader(&mut reader, q, 1, 2, 2).unwrap();
        assert_eq!(
            reader.search_with_filter(q, 2, 2, Some(&filter)).unwrap(),
            expected
        );
        assert_eq!(
            reader
                .list_cache
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .norm_bytes,
            0
        );

        reader.search(q, 2, 1).unwrap();
        let warm_bytes = reader
            .list_cache
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .norm_bytes;
        assert_eq!(warm_bytes, cosine_norm_bytes(37));
        // Mix a cached norm with an eligible row from the other list.
        let filter: RoaringTreemap = [3, 45].into_iter().collect();
        let expected = uncached.search_with_filter(q, 2, 2, Some(&filter)).unwrap();
        assert_eq!(
            reader.search_with_filter(q, 2, 2, Some(&filter)).unwrap(),
            expected
        );
        assert_eq!(
            reader
                .list_cache
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .norm_bytes,
            warm_bytes
        );
    }

    #[test]
    fn short_cosine_lists_charge_the_full_arc_allocation() {
        let mut index = balanced_flat_index(16, 64, 1);
        index.metric = MetricType::Cosine;
        let mut reader = IVFFlatIndexReader::open_with_options(
            Cursor::new(serialized_flat_index(&index)),
            VectorIndexReaderOptions::new(1 << 20),
        )
        .unwrap();
        let query = &index.vectors[0][..16];
        let filter = RoaringTreemap::from_iter([0_u64]);
        reader
            .search_with_filter(query, 1, 64, Some(&filter))
            .unwrap();
        let cache = reader.list_cache.as_ref().unwrap().clone();
        let extra = 64 * size_of::<f32>();
        let payload = {
            let mut cache = cache.lock().unwrap();
            assert_eq!(cache.order.len(), 64);
            assert_eq!(cache.norm_bytes, 0);
            cache.capacity_bytes = cache.retained_bytes + extra;
            cache.retained_bytes
        };
        reader.search(query, 1, 64).unwrap();
        let mut cache = cache.lock().unwrap();
        let per_list =
            (2 * size_of::<usize>() + size_of::<f32>()).next_multiple_of(align_of::<usize>());
        let admitted = cache
            .entries
            .iter()
            .flatten()
            .filter(|e| e.cosine_norms.is_some())
            .count();
        assert_eq!(admitted, extra / per_list);
        assert_eq!(cache.norm_bytes, admitted * per_list);
        assert_eq!(cache.retained_bytes, payload + cache.norm_bytes);
        for id in 0..64 {
            cache.remove(id);
        }
        assert_eq!(cache.norm_bytes, 0);
        assert_eq!(cache.retained_bytes, 0);
    }

    #[test]
    fn cosine_norms_follow_metadata_changes_and_failed_reloads() {
        let mut index = balanced_flat_index(16, 2, 37);
        index.metric = MetricType::Cosine;
        let bytes = serialized_flat_index(&index);
        let mut cached = IVFFlatIndexReader::open_with_options(
            Cursor::new(bytes.as_slice()),
            VectorIndexReaderOptions::new(1 << 20),
        )
        .unwrap();
        let mut uncached = IVFFlatIndexReader::open(Cursor::new(bytes.as_slice())).unwrap();
        let query = &index.vectors[0][..16];
        let original = cached.search(query, 5, 1).unwrap();
        uncached.ensure_loaded().unwrap();
        let offset = cached.list_offsets[0];
        cached.list_offsets[0] = cached.list_offsets[1];
        uncached.list_offsets[0] = uncached.list_offsets[1];
        let expected = uncached.search(query, 5, 1).unwrap();
        assert_ne!(expected.0, original.0);
        assert_eq!(cached.search(query, 5, 1).unwrap(), expected);
        assert_eq!(
            cached
                .list_cache
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .norm_bytes,
            cosine_norm_bytes(37)
        );

        cached.list_id_bytes_lens[0] += 1;
        assert!(cached.search(query, 5, 1).is_err());
        let cache = cached.list_cache.as_ref().unwrap().lock().unwrap();
        assert_eq!(cache.norm_bytes, 0);
        assert_eq!(cache.retained_bytes, 0);
        assert!(cache.order.is_empty());
        drop(cache);

        cached.list_id_bytes_lens[0] -= 1;
        cached.list_offsets[0] = offset;
        assert_eq!(cached.search(query, 5, 1).unwrap(), original);
    }

    #[test]
    fn cosine_norms_yield_to_posting_lists_for_batch_and_range() {
        use crate::range::{Bound, DistanceBand};

        let mut index = balanced_flat_index(16, 4, 37);
        index.metric = MetricType::Cosine;
        let mut reader = IVFFlatIndexReader::open_with_options(
            Cursor::new(serialized_flat_index(&index)),
            VectorIndexReaderOptions::new(1 << 20),
        )
        .unwrap();
        let list_ids = [0, 1, 2, 3];
        let payload_bytes = reader
            .read_inverted_lists(&list_ids)
            .unwrap()
            .iter()
            .map(FlatListData::retained_bytes)
            .sum();
        reader
            .list_cache
            .as_mut()
            .unwrap()
            .lock()
            .unwrap()
            .capacity_bytes = payload_bytes;
        let q = &index.vectors[0][..16];
        let params = VectorRangeSearchParams::new(
            DistanceBand::from_raw(Bound::Unbounded, Bound::Unbounded, MetricType::Cosine).unwrap(),
            4,
        );
        reader.search(q, 2, 1).unwrap();
        assert!(
            reader
                .list_cache
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .norm_bytes
                > 0
        );
        search_batch_ivfflat_reader(&mut reader, q, 1, 2, 4).unwrap();
        assert_eq!(
            reader
                .list_cache
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .norm_bytes,
            0
        );
        assert_eq!(
            reader
                .range_search(q, params)
                .unwrap()
                .call_stats()
                .list_reads(),
            0
        );

        // Even with spare capacity, batch and range scans never request cached norms.
        reader.list_cache =
            FlatListCache::new(4, 1 << 20).map(|cache| Arc::new(std::sync::Mutex::new(cache)));
        reader.range_search(q, params).unwrap();
        search_batch_ivfflat_reader(&mut reader, q, 1, 2, 4).unwrap();
        assert_eq!(
            reader
                .list_cache
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .norm_bytes,
            0
        );
        assert_eq!(reader.read_scan_lists(&list_ids).unwrap().1, 0);
    }

    #[test]
    fn ivfflat_cache_retries_io_failures_and_invalidates_edited_metadata() {
        let index = balanced_flat_index(16, 4, 37);
        let bytes = serialized_flat_index(&index);
        let mut reader = IVFFlatIndexReader::open_with_options(
            Cursor::new(bytes.clone()),
            VectorIndexReaderOptions::new(1024 * 1024),
        )
        .unwrap();
        reader.read_scan_lists(&[0]).unwrap();
        let offset = reader.list_offsets[1];
        reader.list_offsets[1] = bytes.len() as i64 + 1;
        assert!(reader.read_scan_lists(&[1]).is_err());
        assert!(reader.list_cache.as_ref().unwrap().lock().unwrap().entries[1].is_none());
        reader.list_offsets[1] = offset;
        let expected = reader.read_scan_lists(&[1]).unwrap().0;
        reader.list_offsets[1] = bytes.len() as i64 + 1;
        assert!(reader.read_scan_lists(&[1]).is_err());
        reader.list_offsets[1] = offset;
        assert_eq!(
            reader.read_scan_lists(&[1]).unwrap().0[0].ids,
            expected[0].ids
        );
    }

    #[test]
    fn ivfflat_range_cache_counts_only_payload_reads_and_preserves_rows() {
        use crate::range::{Bound, DistanceBand};

        let index = balanced_flat_index(16, 4, 37);
        let bytes = serialized_flat_index(&index);
        let query = &index.vectors[0][..16];
        let params = VectorRangeSearchParams::new(
            DistanceBand::from_raw(Bound::Unbounded, Bound::Unbounded, MetricType::L2).unwrap(),
            4,
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let mut reader = IVFFlatIndexReader::open_with_options(
            CountingReader {
                inner: Cursor::new(bytes.clone()),
                calls: Arc::clone(&calls),
            },
            VectorIndexReaderOptions::new(1024 * 1024),
        )
        .unwrap();
        let first = reader.range_search(query, params).unwrap();
        assert_eq!(first.call_stats().list_reads(), 4);
        calls.store(0, Ordering::Relaxed);
        let second = reader.range_search(query, params).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(second.call_stats().list_reads(), 0);
        assert_eq!(first.query(0).labels, second.query(0).labels);
        assert_eq!(first.query(0).raw_distances, second.query(0).raw_distances);
        let filter: RoaringTreemap = [0, 7, 41, 147].into_iter().collect();
        let actual = reader
            .range_search_with_filter(query, params, Some(&filter))
            .unwrap();
        let expected = IVFFlatIndexReader::open(Cursor::new(bytes))
            .unwrap()
            .range_search_with_filter(query, params, Some(&filter))
            .unwrap();
        assert_eq!(actual.query(0).labels, expected.query(0).labels);
        assert_eq!(
            actual.query(0).raw_distances,
            expected.query(0).raw_distances
        );
        assert_eq!(actual.call_stats().list_reads(), 0);
    }

    #[test]
    fn flat_range_preserves_kernel_consumption_of_an_invalid_tail() {
        use crate::range::{Bound, DistanceBand};

        // Short scalar rows consume their NaN tail before testing the cutoff,
        // while SIMD kernels can abandon before their scalar tail. Range scans
        // must retain the selected kernel's behavior on every architecture.
        for d in [7, 15, 129] {
            let query = vec![0.0; d];
            let mut vectors = vec![0.0; 4 * d];
            for vector in vectors.chunks_exact_mut(d) {
                vector[0] = 100.0;
                vector[d - 1] = f32::NAN;
            }
            let band = DistanceBand::from_raw(Bound::Unbounded, Bound::Finite(1.0), MetricType::L2)
                .unwrap();
            let mut collector = RangeCollector::new(band);
            let expected = fvec_l2sqr_unless_exceeds(&query, &vectors[..d], collector.cutoff());
            let actual = scan_flat_rows(
                &query,
                &[1, 2, 3, 4],
                &vectors,
                d,
                MetricType::L2,
                None,
                &mut collector,
            );
            if let Some(distance) = expected {
                assert!(distance.is_nan(), "d={d}");
                assert_eq!(
                    actual.unwrap_err().kind(),
                    io::ErrorKind::InvalidData,
                    "d={d}"
                );
                assert_eq!(collector.scanned(), 1, "d={d}");
                assert_eq!(collector.early_abandoned(), 0, "d={d}");
            } else {
                actual.unwrap();
                assert_eq!(collector.scanned(), 4, "d={d}");
                assert_eq!(collector.early_abandoned(), 4, "d={d}");
            }
            assert!(collector.into_rows().is_empty(), "d={d}");
        }
    }

    #[test]
    fn ivfflat_metadata_limit_covers_decode_peak_and_rechecks_public_shape() {
        use crate::index_io_util::MAX_READER_METADATA_BYTES;
        assert_eq!(
            flat_metadata_bytes(4, 1 << 24).unwrap(),
            MAX_READER_METADATA_BYTES
        );
        assert!(flat_metadata_bytes(4, (1 << 24) + 1).is_err());

        let mut header = [0u8; IVFFLAT_HEADER_SIZE];
        for (offset, value) in [
            (0, IVFFLAT_MAGIC),
            (4, IVFFLAT_VERSION),
            (8, 1),
            (12, 1),
            (16, MetricType::L2 as u32),
            (28, REQUIRED_FLAGS),
        ] {
            header[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (d, nlist) in [(i32::MAX, 1), (1, i32::MAX), (1 << 27, 1)] {
            let mut oversized = header;
            oversized[8..12].copy_from_slice(&d.to_le_bytes());
            oversized[12..16].copy_from_slice(&nlist.to_le_bytes());
            let error = IVFFlatIndexReader::open(Cursor::new(oversized))
                .err()
                .unwrap();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("metadata"));

            let mut reader = IVFFlatIndexReader::open(Cursor::new(header)).unwrap();
            reader.d = d as usize;
            reader.nlist = nlist as usize;
            let error = reader.ensure_loaded().unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("metadata"));
        }
    }

    #[test]
    fn test_ivfflat_open_and_metadata_load_use_two_reads() {
        let index = balanced_flat_index(16, 32, 4);
        let calls = Arc::new(AtomicUsize::new(0));
        let source = CountingReader {
            inner: Cursor::new(serialized_flat_index(&index)),
            calls: Arc::clone(&calls),
        };

        let mut reader = IVFFlatIndexReader::open(source).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1, "header is one range read");
        reader.ensure_loaded().unwrap();
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "centroids and the offset table are one contiguous range read"
        );
        reader.ensure_loaded().unwrap();
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "resident metadata is not read twice"
        );
    }

    #[test]
    fn test_ivfflat_metadata_rejects_header_vector_count_mismatch() {
        let index = balanced_flat_index(8, 4, 16);
        let mut bytes = serialized_flat_index(&index);
        bytes[20..28].copy_from_slice(&(index.total_vectors() as i64 + 1).to_le_bytes());

        let mut reader = IVFFlatIndexReader::open(Cursor::new(bytes)).unwrap();
        for _ in 0..2 {
            let error = reader.ensure_loaded().unwrap_err();
            assert!(error
                .to_string()
                .contains("header vector count 65 does not match list total 64"));
            assert!(reader.quantizer_centroids.is_empty());
            assert!(reader.list_offsets.is_empty());
            assert!(reader.list_counts.is_empty());
            assert!(reader.list_id_bytes_lens.is_empty());
        }
    }

    #[test]
    fn test_ivfflat_batch_reader_search_with_roaring_filter_bytes() {
        let d = 2;
        let nlist = 1;
        let data = vec![0.0, 0.0, 0.1, 0.0, 10.0, 10.0];
        let ids = vec![10, 11, 12];

        let mut index = IVFFlatIndex::new(d, nlist, MetricType::L2);
        index.train(&data, 3);
        index.add(&data, &ids, 3);

        let mut buf = Vec::new();
        let mut writer = PosWriter::new(&mut buf);
        write_ivfflat_index(&index, &mut writer).unwrap();

        let mut allowed = RoaringTreemap::new();
        allowed.insert(12);
        let mut filter_bytes = Vec::new();
        allowed.serialize_into(&mut filter_bytes).unwrap();

        let mut reader = IVFFlatIndexReader::open(Cursor::new(buf)).unwrap();
        let queries = vec![0.0, 0.0, 10.0, 10.0];
        let (labels, distances) = search_batch_ivfflat_reader_roaring_filter(
            &mut reader,
            &queries,
            2,
            2,
            1,
            &filter_bytes,
        )
        .unwrap();

        assert_eq!(labels, vec![12, -1, 12, -1]);
        assert_eq!(distances, vec![200.0, f32::MAX, 0.0, f32::MAX]);
    }

    #[test]
    fn test_ivfflat_reader_validates_inputs() {
        let d = 2;
        let nlist = 1;
        let data = vec![0.0, 0.0, 1.0, 1.0];
        let ids = vec![1, 2];

        let mut index = IVFFlatIndex::new(d, nlist, MetricType::L2);
        index.train(&data, 2);
        index.add(&data, &ids, 2);

        let mut buf = Vec::new();
        let mut writer = PosWriter::new(&mut buf);
        write_ivfflat_index(&index, &mut writer).unwrap();

        let mut reader = IVFFlatIndexReader::open(Cursor::new(buf.clone())).unwrap();
        assert!(reader.search(&[0.0], 1, 1).is_err());

        let mut reader = IVFFlatIndexReader::open(Cursor::new(buf.clone())).unwrap();
        assert!(reader.search(&[0.0, 0.0], 0, 1).is_err());

        let mut reader = IVFFlatIndexReader::open(Cursor::new(buf)).unwrap();
        assert!(reader.search(&[0.0, 0.0], 1, 0).is_err());
    }

    #[test]
    fn test_ivfflat_writer_validates_shape_before_writing() {
        let mut index = IVFFlatIndex::new(2, 1, MetricType::L2);
        index.set_quantizer_centroids(vec![0.0, 0.0]);
        index.ids[0] = vec![1, 2];
        index.vectors[0] = vec![0.0, 0.0];

        let mut buf = Vec::new();
        let mut writer = PosWriter::new(&mut buf);
        let err = write_ivfflat_index(&index, &mut writer).unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("vector length"));
    }

    #[test]
    fn test_ivfflat_reader_rejects_bad_magic() {
        let mut buf = vec![0u8; IVFFLAT_HEADER_SIZE];
        buf[0..4].copy_from_slice(&0x12345678u32.to_le_bytes());

        let err = match IVFFlatIndexReader::open(Cursor::new(buf)) {
            Ok(_) => panic!("bad magic should be rejected"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn test_ivfflat_reader_rejects_missing_required_flags() {
        let mut buf = vec![0u8; IVFFLAT_HEADER_SIZE];
        buf[0..4].copy_from_slice(&IVFFLAT_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&IVFFLAT_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&2i32.to_le_bytes());
        buf[12..16].copy_from_slice(&1i32.to_le_bytes());
        buf[16..20].copy_from_slice(&(MetricType::L2 as u32).to_le_bytes());
        buf[20..28].copy_from_slice(&0i64.to_le_bytes());
        buf[28..32].copy_from_slice(&0u32.to_le_bytes());

        let err = match IVFFlatIndexReader::open(Cursor::new(buf)) {
            Ok(_) => panic!("missing required flags should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("requires delta IDs"));
    }

    #[test]
    fn test_ivfflat_reader_rejects_unknown_flags() {
        let mut buf = vec![0u8; IVFFLAT_HEADER_SIZE];
        buf[0..4].copy_from_slice(&IVFFLAT_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&IVFFLAT_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&2i32.to_le_bytes());
        buf[12..16].copy_from_slice(&1i32.to_le_bytes());
        buf[16..20].copy_from_slice(&(MetricType::L2 as u32).to_le_bytes());
        buf[20..28].copy_from_slice(&0i64.to_le_bytes());
        buf[28..32].copy_from_slice(&(REQUIRED_FLAGS | (1 << 31)).to_le_bytes());

        let err = match IVFFlatIndexReader::open(Cursor::new(buf)) {
            Ok(_) => panic!("unknown flags should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("Unsupported IVFFLAT flags"));
    }

    #[test]
    fn test_ivfflat_reader_rejects_nonzero_reserved_bytes() {
        let mut buf = vec![0u8; IVFFLAT_HEADER_SIZE];
        buf[0..4].copy_from_slice(&IVFFLAT_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&IVFFLAT_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&2i32.to_le_bytes());
        buf[12..16].copy_from_slice(&1i32.to_le_bytes());
        buf[16..20].copy_from_slice(&(MetricType::L2 as u32).to_le_bytes());
        buf[20..28].copy_from_slice(&0i64.to_le_bytes());
        buf[28..32].copy_from_slice(&REQUIRED_FLAGS.to_le_bytes());
        buf[32] = 1;

        let err = match IVFFlatIndexReader::open(Cursor::new(buf)) {
            Ok(_) => panic!("non-zero reserved bytes should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("reserved bytes must be zero"));
    }

    #[test]
    fn test_reader_topk_heap_skips_both_nan_signs() {
        let expected = [(0.25, 5), (0.5, 3), (1.0, 1), (2.0, 4)];
        for k in [0, 1, 3, 5] {
            let mut heap = ReaderTopKHeap::new(k);
            for (distance, id) in [
                (f32::NAN, 10),
                (-f32::NAN, 11),
                (1.0, 1),
                (f32::NAN, 12),
                (0.5, 3),
                (-f32::NAN, 13),
                (2.0, 4),
                (f32::NAN, 14),
                (-f32::NAN, 15),
                (0.25, 5),
            ] {
                heap.push(distance, id);
            }
            assert_eq!(
                heap.into_sorted(),
                expected[..k.min(expected.len())],
                "k={k}"
            );
        }
    }

    #[test]
    fn test_ivfflat_reader_inner_product_search_skips_both_nan_signs() {
        for nan in [f32::NAN, -f32::NAN] {
            let mut index = IVFFlatIndex::new(1, 1, MetricType::InnerProduct);
            index.set_quantizer_centroids(vec![0.0]);
            index.add(&[1.0, nan, 2.0], &[1, 2, 3], 3);
            let mut reader =
                IVFFlatIndexReader::open(Cursor::new(serialized_flat_index(&index))).unwrap();
            for k in 1..=3 {
                let (labels, distances) = reader.search(&[1.0], k, 1).unwrap();
                assert_eq!(labels, [3, 1, -1][..k]);
                assert_eq!(distances, [-2.0, -1.0, f32::MAX][..k]);
            }
        }
    }

    #[test]
    fn flat_short_l2_scan_matches_individual_distances_and_cutoff_counts() {
        use crate::distance::fvec_l2sqr;

        struct CountingTopK {
            heap: ReaderTopKHeap,
            abandoned: usize,
        }
        impl Collector for CountingTopK {
            const BATCH_SHORT_L2: bool = true;

            fn cutoff(&self) -> f32 {
                self.heap.cutoff()
            }
            fn push(&mut self, id: i64, distance: f32) -> io::Result<()> {
                self.heap.push(distance, id);
                Ok(())
            }
            fn note_abandoned(&mut self) {
                self.abandoned += 1;
            }
        }
        for d in [1, 7, 8, 31, 64, 100, 127, 128, 129, 256] {
            for count in [0, 1, 3, 4, 7, 37] {
                let query = (0..d).map(|i| (i % 7) as f32 * 0.13).collect::<Vec<_>>();
                let vectors = (0..count * d)
                    .map(|i| ((i * 31 + 7) % 101) as f32 * 0.07)
                    .collect::<Vec<_>>();
                let ids = (0..count as i64).collect::<Vec<_>>();
                for k in [1, 3, 10, 64] {
                    let mut expected = ReaderTopKHeap::new(k);
                    let mut abandoned = 0;
                    for (row, &id) in ids.iter().enumerate() {
                        let distance = fvec_l2sqr(&query, &vectors[row * d..(row + 1) * d]);
                        if distance > expected.cutoff() {
                            abandoned += 1;
                        } else {
                            expected.push(distance, id);
                        }
                    }
                    let mut actual = CountingTopK {
                        heap: ReaderTopKHeap::new(k),
                        abandoned: 0,
                    };
                    scan_flat_rows(&query, &ids, &vectors, d, MetricType::L2, None, &mut actual)
                        .unwrap();
                    assert_eq!(
                        actual.heap.into_sorted(),
                        expected.into_sorted(),
                        "d={d} count={count} k={k}"
                    );
                    assert_eq!(actual.abandoned, abandoned);
                }
            }
        }
    }
}
