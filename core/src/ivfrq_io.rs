// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use crate::collect::{Collector, RangeCollector};
use crate::distance::{fvec_norm_l2sqr, preprocess_vectors, MetricType};
use crate::index::validate_queries;
use crate::index_io_util::{
    bytes_to_f32_vec, decode_delta_varint_ids, encode_delta_varint_ids, pread_batched_payloads,
    read_metadata, try_vec_filled, validate_reader_metadata_bytes, validate_search_inputs,
};
use crate::io::{PreadCursor, ReadRequest, SeekRead, SeekWrite};
use crate::ivfpq::RowIdFilter;
use crate::ivfrq::{build_timing_enabled, log_build_elapsed, log_build_timing, IVFRQIndex};
use crate::kmeans;
use crate::range::{
    prepare_range_queries, RangeResultBuilder, RangeSearchResult, VectorRangeSearchParams,
};
use crate::rq::{
    is_supported_rq_bits, padded_dimension, RQCodeFactors, RQQueryContext, RQQueryTerms,
    RQRotation, RQVectorFactors, RaBitQuantizer, DEFAULT_RQ_ROTATION_ROUNDS, RQ_SCAN_BLOCK_SIZE,
};
use crate::topk::TopKHeap;
use rayon::prelude::*;
use roaring::RoaringTreemap;
use std::io;
use std::sync::Mutex;

pub const IVF_RQ_MAGIC: u32 = 0x49565251; // "IVRQ"
pub const IVF_RQ_VERSION: u32 = 1;
pub const IVF_RQ_HEADER_SIZE: usize = 64;

pub const IVF_RQ_ROTATION_TYPE_BLOCK_FHT: u32 = 2;
pub const IVF_RQ_FACTOR_LAYOUT_COMPACT_V1: u32 = 3;

const FLAG_DELTA_IDS: u32 = 1 << 0;
const FLAG_BLOCK_TRANSPOSED_CODES: u32 = 1 << 1;
const FLAG_BLOCK_SOA_FACTORS: u32 = 1 << 2;
const REQUIRED_FLAGS: u32 = FLAG_DELTA_IDS | FLAG_BLOCK_TRANSPOSED_CODES | FLAG_BLOCK_SOA_FACTORS;
const SUPPORTED_FLAGS: u32 = REQUIRED_FLAGS;
const FACTOR_BYTES: usize = 4;
const MAX_RQ_BATCH_READ_BYTES: usize = 64 * 1024 * 1024;
const MAX_RQ_STREAM_BYTES: usize = 1024 * 1024;
const RQ_ID_READ_BYTES: usize = 64 * 1024;
const PARALLEL_RQ_SCAN_MIN_CANDIDATES: usize = 8 * 1024;
const PARALLEL_RQ_SEED_LISTS: usize = 1;
const PARALLEL_RQ_SEED_VECTORS: usize = RQ_SCAN_BLOCK_SIZE;
const FASTSCAN_MIN_PADDED_DIMENSION: usize = 256;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct IVFRQSearchStats {
    pub query_count: usize,
    pub scanned_vectors: usize,
    pub eligible_vectors: usize,
    pub coarse_distance_evaluations: usize,
    pub refined_vectors: usize,
    pub refined_coarse_byte_lookups: usize,
    pub extra_plane_byte_lookups: usize,
    pub final_distance_evaluations: usize,
    pub heap_admissions: usize,
    pub fastscan_blocks: usize,
    pub scalar_blocks: usize,
    pub seeded_lists: usize,
    pub parallel_list_tasks: usize,
}

impl IVFRQSearchStats {
    pub fn merge(&mut self, other: Self) {
        self.query_count = self.query_count.saturating_add(other.query_count);
        self.scanned_vectors = self.scanned_vectors.saturating_add(other.scanned_vectors);
        self.eligible_vectors = self.eligible_vectors.saturating_add(other.eligible_vectors);
        self.coarse_distance_evaluations = self
            .coarse_distance_evaluations
            .saturating_add(other.coarse_distance_evaluations);
        self.refined_vectors = self.refined_vectors.saturating_add(other.refined_vectors);
        self.refined_coarse_byte_lookups = self
            .refined_coarse_byte_lookups
            .saturating_add(other.refined_coarse_byte_lookups);
        self.extra_plane_byte_lookups = self
            .extra_plane_byte_lookups
            .saturating_add(other.extra_plane_byte_lookups);
        self.final_distance_evaluations = self
            .final_distance_evaluations
            .saturating_add(other.final_distance_evaluations);
        self.heap_admissions = self.heap_admissions.saturating_add(other.heap_admissions);
        self.fastscan_blocks = self.fastscan_blocks.saturating_add(other.fastscan_blocks);
        self.scalar_blocks = self.scalar_blocks.saturating_add(other.scalar_blocks);
        self.seeded_lists = self.seeded_lists.saturating_add(other.seeded_lists);
        self.parallel_list_tasks = self
            .parallel_list_tasks
            .saturating_add(other.parallel_list_tasks);
    }
}

struct RQListWritePlan {
    order: Vec<usize>,
    base_id: i64,
    id_bytes: Vec<u8>,
}

pub fn write_ivfrq_index(index: &IVFRQIndex, out: &mut dyn SeekWrite) -> io::Result<()> {
    let timing = build_timing_enabled();
    let total_started = std::time::Instant::now();
    validate_index_shape(index)?;
    let total_vectors = index.ids.iter().try_fold(0i64, |sum, ids| {
        sum.checked_add(usize_to_i64(ids.len(), "total vector count")?)
            .ok_or_else(|| invalid_input("total vector count exceeds i64"))
    })?;
    let phase_started = std::time::Instant::now();
    let write_plans = plan_sorted_lists(index);
    log_build_timing(timing, "write.plan_lists", phase_started);

    let phase_started = std::time::Instant::now();
    write_u32_le(out, IVF_RQ_MAGIC)?;
    write_u32_le(out, IVF_RQ_VERSION)?;
    write_i32_le(out, usize_to_i32(index.d, "dimension")?)?;
    write_i32_le(out, usize_to_i32(index.padded_d, "padded dimension")?)?;
    write_i32_le(out, usize_to_i32(index.nlist, "nlist")?)?;
    write_u32_le(out, index.metric as u32)?;
    write_u32_le(out, REQUIRED_FLAGS)?;
    write_u32_le(out, usize_to_u32(index.bits, "RQ bits")?)?;
    write_i64_le(out, total_vectors)?;
    write_u64_le(out, index.rotation_seed)?;
    write_u32_le(out, index.rotation_rounds)?;
    write_i32_le(out, usize_to_i32(index.plane_size(), "plane size")?)?;
    write_u32_le(out, IVF_RQ_ROTATION_TYPE_BLOCK_FHT)?;
    write_u32_le(out, IVF_RQ_FACTOR_LAYOUT_COMPACT_V1)?;

    write_f32_slice(out, index.quantizer_centroids())?;

    let offset_table_bytes = index
        .nlist
        .checked_mul(16)
        .ok_or_else(|| invalid_input("IVF-RQ offset table size overflow"))?;
    let mut current_offset = out
        .pos()
        .checked_add(offset_table_bytes as u64)
        .ok_or_else(|| invalid_input("IVF-RQ data offset overflow"))?;
    let mut offsets = Vec::with_capacity(index.nlist);

    for plan in &write_plans {
        offsets.push((
            u64_to_i64(current_offset, "list offset")?,
            usize_to_i32(plan.order.len(), "list count")?,
            usize_to_i32(plan.id_bytes.len(), "delta ID bytes")?,
        ));
        if !plan.order.is_empty() {
            let code_bytes = checked_list_bytes(plan.order.len(), index.code_size())?;
            let factor_values =
                checked_list_bytes(plan.order.len(), index_factors_fields(index.bits))?;
            let factor_bytes = checked_list_bytes(factor_values, FACTOR_BYTES)?;
            let list_bytes = 16usize
                .checked_add(plan.id_bytes.len())
                .and_then(|size| size.checked_add(code_bytes))
                .and_then(|size| size.checked_add(factor_bytes))
                .ok_or_else(|| invalid_input("IVF-RQ list size overflow"))?;
            current_offset = current_offset
                .checked_add(list_bytes as u64)
                .ok_or_else(|| invalid_input("IVF-RQ list offset overflow"))?;
        }
    }

    for (offset, count, id_bytes) in offsets {
        write_i64_le(out, offset)?;
        write_i32_le(out, count)?;
        write_i32_le(out, id_bytes)?;
    }
    log_build_timing(timing, "write.metadata", phase_started);

    let phase_started = std::time::Instant::now();
    let mut block_lists_elapsed = std::time::Duration::ZERO;
    let mut output_elapsed = std::time::Duration::ZERO;
    for (list_id, plan) in write_plans.into_iter().enumerate() {
        if plan.order.is_empty() {
            continue;
        }
        let list_started = std::time::Instant::now();
        let (blocked_codes, blocked_factors) = block_list(index, list_id, &plan.order);
        block_lists_elapsed += list_started.elapsed();

        let output_started = std::time::Instant::now();
        write_i64_le(out, plan.base_id)?;
        write_i32_le(out, usize_to_i32(plan.id_bytes.len(), "delta ID bytes")?)?;
        write_i32_le(
            out,
            usize_to_i32(blocked_codes.len(), "blocked code bytes")?,
        )?;
        out.write_all(&plan.id_bytes)?;
        out.write_all(&blocked_codes)?;
        write_f32_slice(out, &blocked_factors)?;
        output_elapsed += output_started.elapsed();
    }
    log_build_elapsed(timing, "write.block_lists", block_lists_elapsed);
    log_build_elapsed(timing, "write.output", output_elapsed);
    log_build_timing(timing, "write.lists", phase_started);
    log_build_timing(timing, "write.total", total_started);
    Ok(())
}

fn plan_sorted_lists(index: &IVFRQIndex) -> Vec<RQListWritePlan> {
    (0..index.nlist)
        .map(|list_id| {
            let count = index.ids[list_id].len();
            let mut order: Vec<usize> = (0..count).collect();
            order.sort_by_key(|&position| index.ids[list_id][position]);
            let sorted_ids = order
                .iter()
                .map(|&position| index.ids[list_id][position])
                .collect::<Vec<_>>();
            let (base_id, id_bytes) = encode_delta_varint_ids(&sorted_ids);
            RQListWritePlan {
                order,
                base_id,
                id_bytes,
            }
        })
        .collect()
}

fn block_list(index: &IVFRQIndex, list_id: usize, order: &[usize]) -> (Vec<u8>, Vec<f32>) {
    let code_size = index.code_size();
    let plane_size = index.plane_size();
    let factor_fields = index_factors_fields(index.bits);
    let mut blocked_codes = Vec::with_capacity(order.len() * code_size);
    let mut blocked_factors = Vec::with_capacity(order.len() * factor_fields);

    for block in order.chunks(RQ_SCAN_BLOCK_SIZE) {
        for plane in 0..index.bits {
            for byte_idx in 0..plane_size {
                for &position in block {
                    blocked_codes.push(
                        index.codes[list_id][position * code_size + plane * plane_size + byte_idx],
                    );
                }
            }
        }
        for field in 0..factor_fields {
            for &position in block {
                blocked_factors.push(factor_value(
                    index.factors[list_id][position],
                    field,
                    index.bits,
                ));
            }
        }
    }
    (blocked_codes, blocked_factors)
}

pub struct IVFRQIndexReader<R: SeekRead> {
    pub(crate) reader: crate::search_stats::ObservedReader<R>,
    pub d: usize,
    pub padded_d: usize,
    pub nlist: usize,
    pub metric: MetricType,
    pub total_vectors: i64,
    pub rotation_seed: u64,
    pub rotation_rounds: u32,
    pub plane_size: usize,
    pub num_bits: usize,
    pub rotation_type: u32,
    pub factor_layout: u32,
    metadata: std::sync::Arc<IVFRQMetadata>,
    batch_read_limit: usize,
    stream_chunk_bytes: usize,
    last_search_stats: IVFRQSearchStats,
    loaded: bool,
}

/// Metadata shared by search handles. Use [`IVFRQIndexReader::metadata_mut`]
/// to borrow multiple fields together or take ownership of one field.
#[derive(Clone)]
pub struct IVFRQMetadata {
    pub quantizer_centroids: Vec<f32>,
    pub quantizer_centroid_norms: Vec<f32>,
    pub list_offsets: Vec<i64>,
    pub list_counts: Vec<i32>,
    pub list_id_bytes_lens: Vec<i32>,
    quantizer: RaBitQuantizer,
    rotation: Option<RQRotation>,
}

impl<R: SeekRead> std::ops::Deref for IVFRQIndexReader<R> {
    type Target = IVFRQMetadata;
    fn deref(&self) -> &Self::Target {
        &self.metadata
    }
}

impl<R: SeekRead> std::ops::DerefMut for IVFRQIndexReader<R> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.metadata_mut()
    }
}

impl<R: SeekRead> IVFRQIndexReader<R> {
    /// Borrow the metadata once to access disjoint fields together, e.g.
    /// `let m = reader.metadata_mut(); let pair = (&mut m.list_offsets, &mut m.list_counts);`
    /// The first mutation while searchers share this metadata clones it.
    pub fn metadata_mut(&mut self) -> &mut IVFRQMetadata {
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
            padded_d: self.padded_d,
            nlist: self.nlist,
            metric: self.metric,
            total_vectors: self.total_vectors,
            rotation_seed: self.rotation_seed,
            rotation_rounds: self.rotation_rounds,
            plane_size: self.plane_size,
            num_bits: self.num_bits,
            rotation_type: self.rotation_type,
            factor_layout: self.factor_layout,
            metadata: self.metadata.clone(),
            batch_read_limit: self.batch_read_limit,
            stream_chunk_bytes: self.stream_chunk_bytes,
            last_search_stats: Default::default(),
            loaded: self.loaded,
        }))
    }
}

#[derive(Clone, Copy)]
struct RQListPayloadMeta {
    list_id: usize,
    count: usize,
    offset: u64,
    id_bytes_len: usize,
    code_bytes_len: usize,
    factor_values_len: usize,
    payload_len: usize,
}

fn rq_metadata_bytes(d: usize, nlist: usize, rounds: u32) -> io::Result<usize> {
    let bytes = (|| {
        let wire = nlist
            .checked_mul(d)?
            .checked_mul(4)?
            .checked_add(nlist.checked_mul(16)?)?;
        let retained = wire
            .checked_add(nlist.checked_mul(4)?)?
            .checked_add(RQRotation::allocation_bytes(d, rounds)?)?;
        Some((retained.checked_add(wire)?, retained))
    })();
    // Preloading starts after the temporary wire buffer has been dropped.
    validate_reader_metadata_bytes(bytes.map(|(peak, _)| peak))?;
    validate_reader_metadata_bytes(bytes.map(|(_, retained)| retained))
}

fn rq_stream_chunk_rows(
    code_size: usize,
    fields: usize,
    target_bytes: usize,
    id_window_bytes: usize,
) -> io::Result<usize> {
    let available = MAX_RQ_BATCH_READ_BYTES
        .checked_sub(id_window_bytes)
        .ok_or_else(|| invalid_data("IVF-RQ ID window exceeds the streaming allocation limit"))?;
    let block_bytes = fields
        .checked_mul(8)
        .and_then(|bytes| bytes.checked_add(8))
        .and_then(|bytes| bytes.checked_add(code_size))
        .and_then(|bytes| bytes.checked_mul(RQ_SCAN_BLOCK_SIZE))
        .filter(|&bytes| bytes != 0 && bytes <= available)
        .ok_or_else(|| invalid_data("one IVF-RQ block exceeds the streaming allocation limit"))?;
    // Prefer 1 MiB chunks, but support high-dimensional indexes whose single
    // block is larger. Even those blocks must fit the 64 MiB allocation bound.
    // The ID decoder keeps its window allocation across every scan chunk,
    // including after the last refill truncates its length.
    let budget = target_bytes
        .max(block_bytes + id_window_bytes)
        .min(MAX_RQ_BATCH_READ_BYTES);
    Ok(((budget - id_window_bytes) / block_bytes) * RQ_SCAN_BLOCK_SIZE)
}

// IDs precede all codes and factors on disk. Retain only a bounded encoded
// window and carry the delta across both I/O windows and scan chunks.
struct RQIdStream {
    next_offset: u64,
    unread: usize,
    buffer: Vec<u8>,
    position: usize,
    current: i64,
}

impl RQIdStream {
    fn new(offset: u64, bytes: usize, base: i64) -> Self {
        Self {
            next_offset: offset,
            unread: bytes,
            buffer: Vec::new(),
            position: 0,
            current: base,
        }
    }

    fn next(&mut self, reader: &mut impl SeekRead) -> io::Result<i64> {
        let mut delta = 0u64;
        for part in 0..10 {
            if self.position == self.buffer.len() {
                if self.unread == 0 {
                    return Err(invalid_data("truncated delta-varint value"));
                }
                let len = self.unread.min(RQ_ID_READ_BYTES);
                if self.buffer.is_empty() {
                    self.buffer = try_vec_filled(len, 0)?;
                } else {
                    self.buffer.truncate(len);
                }
                reader.pread(&mut [ReadRequest::new(self.next_offset, &mut self.buffer)])?;
                self.next_offset = self
                    .next_offset
                    .checked_add(self.buffer.len() as u64)
                    .ok_or_else(|| invalid_data("IVF-RQ ID offset overflow"))?;
                self.unread -= self.buffer.len();
                self.position = 0;
            }
            let byte = self.buffer[self.position];
            self.position += 1;
            if part == 9 && byte & 0xfe != 0 {
                return Err(invalid_data("delta-varint value exceeds u64 limit"));
            }
            delta |= ((byte & 0x7f) as u64) << (part * 7);
            if byte & 0x80 == 0 {
                let next = (self.current as u64).wrapping_add(delta) as i64;
                if next < self.current {
                    return Err(invalid_data(
                        "decoded ID sequence is not monotonically non-decreasing",
                    ));
                }
                self.current = next;
                return Ok(next);
            }
        }
        Err(invalid_data("delta-varint value exceeds u64 limit"))
    }

    fn finish(&self) -> io::Result<()> {
        if self.unread != 0 || self.position != self.buffer.len() {
            return Err(invalid_data("trailing bytes in delta-varint ID section"));
        }
        Ok(())
    }
}

impl<R: SeekRead> IVFRQIndexReader<R> {
    pub fn open(mut reader: R) -> io::Result<Self> {
        let mut header = [0u8; IVF_RQ_HEADER_SIZE];
        reader.pread(&mut [ReadRequest::new(0, &mut header)])?;
        Self::open_with_header(reader, header)
    }

    pub(crate) fn open_with_header(
        reader: R,
        header: [u8; IVF_RQ_HEADER_SIZE],
    ) -> io::Result<Self> {
        let mut header_reader = std::io::Cursor::new(header);
        let mut cursor = PreadCursor::new(&mut header_reader, 0);
        let magic = read_u32_le(&mut cursor)?;
        if magic != IVF_RQ_MAGIC {
            return Err(invalid_data(format!("invalid IVF-RQ magic: 0x{magic:08X}")));
        }
        let version = read_u32_le(&mut cursor)?;
        if version != IVF_RQ_VERSION {
            return Err(invalid_data(format!(
                "unsupported IVF-RQ version: {version}"
            )));
        }
        let d = validate_positive_i32(read_i32_le(&mut cursor)?, "dimension")? as usize;
        let padded_d =
            validate_positive_i32(read_i32_le(&mut cursor)?, "padded_dimension")? as usize;
        if padded_d != padded_dimension(d) {
            return Err(invalid_data(format!(
                "IVF-RQ padded_dimension {padded_d} does not match dimension-derived {}",
                padded_dimension(d)
            )));
        }
        let nlist = validate_positive_i32(read_i32_le(&mut cursor)?, "nlist")? as usize;
        let metric_code = read_u32_le(&mut cursor)?;
        let metric = MetricType::from_code(metric_code)
            .ok_or_else(|| invalid_data(format!("unknown metric type: {metric_code}")))?;
        let flags = read_u32_le(&mut cursor)?;
        let num_bits = read_u32_le(&mut cursor)? as usize;
        let total_vectors = read_i64_le(&mut cursor)?;
        let rotation_seed = read_u64_le(&mut cursor)?;
        let rotation_rounds = read_u32_le(&mut cursor)?;
        let plane_size = validate_positive_i32(read_i32_le(&mut cursor)?, "plane_size")? as usize;
        let rotation_type = read_u32_le(&mut cursor)?;
        let factor_layout = read_u32_le(&mut cursor)?;

        if total_vectors < 0 {
            return Err(invalid_data("negative IVF-RQ vector count"));
        }
        if plane_size != padded_d / 8 {
            return Err(invalid_data(format!(
                "IVF-RQ plane size {plane_size} does not match padded dimension {padded_d}"
            )));
        }
        if !is_supported_rq_bits(num_bits) {
            return Err(invalid_data(format!(
                "unsupported IVF-RQ bits {num_bits}; expected 1..=8"
            )));
        }
        if rotation_rounds != DEFAULT_RQ_ROTATION_ROUNDS {
            return Err(invalid_data(format!(
                "unsupported IVF-RQ rotation rounds {rotation_rounds}; expected {DEFAULT_RQ_ROTATION_ROUNDS}"
            )));
        }
        if rotation_type != IVF_RQ_ROTATION_TYPE_BLOCK_FHT {
            return Err(invalid_data(format!(
                "unsupported IVF-RQ rotation type {rotation_type}"
            )));
        }
        if factor_layout != IVF_RQ_FACTOR_LAYOUT_COMPACT_V1 {
            return Err(invalid_data(format!(
                "unsupported IVF-RQ factor layout {factor_layout}"
            )));
        }
        if flags & !SUPPORTED_FLAGS != 0 || flags & REQUIRED_FLAGS != REQUIRED_FLAGS {
            return Err(invalid_data(format!(
                "unsupported IVF-RQ flags 0x{flags:08X}"
            )));
        }

        rq_metadata_bytes(d, nlist, rotation_rounds)?;
        Ok(Self {
            reader: crate::search_stats::ObservedReader::new(reader),
            d,
            padded_d,
            nlist,
            metric,
            total_vectors,
            rotation_seed,
            rotation_rounds,
            plane_size,
            num_bits,
            rotation_type,
            factor_layout,
            metadata: std::sync::Arc::new(IVFRQMetadata {
                quantizer_centroids: Vec::new(),
                quantizer_centroid_norms: Vec::new(),
                list_offsets: Vec::new(),
                list_counts: Vec::new(),
                list_id_bytes_lens: Vec::new(),
                quantizer: RaBitQuantizer::new(d, num_bits),
                rotation: None,
            }),
            batch_read_limit: MAX_RQ_BATCH_READ_BYTES,
            stream_chunk_bytes: MAX_RQ_STREAM_BYTES,
            last_search_stats: IVFRQSearchStats::default(),
            loaded: false,
        })
    }

    pub fn last_search_stats(&self) -> IVFRQSearchStats {
        self.last_search_stats
    }

    pub(crate) fn set_last_search_stats(&mut self, stats: IVFRQSearchStats) {
        self.last_search_stats = stats;
    }

    pub(crate) fn preload_lists(&mut self) -> io::Result<bool> {
        self.ensure_loaded()?;
        if self.reader.preload.is_loaded() {
            return Ok(true);
        }
        let metadata = rq_metadata_bytes(self.d, self.nlist, self.rotation_rounds)?
            .saturating_add(size_of::<Self>())
            .saturating_add(size_of::<IVFRQMetadata>() + 2 * size_of::<usize>())
            .saturating_add(crate::search_stats::SearchObservation::backing_bytes());
        let span = crate::preload::ListSpan::new(&self.list_offsets, |id| {
            Ok(self.list_payload_meta(id)?.map_or(0, |m| m.payload_len))
        })?;
        let input = &mut self.reader;
        input.preload_lists(span, metadata, |_| {})
    }

    pub fn ensure_loaded(&mut self) -> io::Result<()> {
        if self.loaded {
            return Ok(());
        }
        rq_metadata_bytes(self.d, self.nlist, self.rotation_rounds)?;
        let centroid_values = checked_section_size(self.nlist, self.d)?;
        let centroid_bytes = checked_list_bytes(centroid_values, FACTOR_BYTES)?;
        let offset_table_bytes = checked_list_bytes(self.nlist, 16)?;
        let metadata_bytes = centroid_bytes
            .checked_add(offset_table_bytes)
            .ok_or_else(|| invalid_data("IVF-RQ resident metadata size overflow"))?;
        let metadata = read_metadata(&mut self.reader, IVF_RQ_HEADER_SIZE as u64, metadata_bytes)?;

        // Keep failed loads empty so a retry cannot retain the previous
        // decoded arrays alongside a new metadata read and decode.
        let quantizer_centroids = bytes_to_f32_vec(&metadata[..centroid_bytes])?;
        let mut list_offsets = try_vec_filled(self.nlist, 0)?;
        let mut list_counts = try_vec_filled(self.nlist, 0)?;
        let mut list_id_bytes_lens = try_vec_filled(self.nlist, 0)?;
        for (list_id, entry) in metadata[centroid_bytes..].chunks_exact(16).enumerate() {
            list_offsets[list_id] = i64::from_le_bytes(entry[0..8].try_into().unwrap());
            list_counts[list_id] = validate_non_negative_i32(
                i32::from_le_bytes(entry[8..12].try_into().unwrap()),
                "list count",
            )?;
            list_id_bytes_lens[list_id] = validate_non_negative_i32(
                i32::from_le_bytes(entry[12..16].try_into().unwrap()),
                "delta ID bytes",
            )?;
        }
        let actual_total: i64 = list_counts.iter().map(|&count| count as i64).sum();
        if actual_total != self.total_vectors {
            return Err(invalid_data(format!(
                "IVF-RQ list counts total {actual_total} does not match header {}",
                self.total_vectors
            )));
        }

        let mut quantizer_centroid_norms = try_vec_filled(self.nlist, 0.0)?;
        for (norm, centroid) in quantizer_centroid_norms
            .iter_mut()
            .zip(quantizer_centroids.chunks_exact(self.d))
        {
            *norm = fvec_norm_l2sqr(centroid);
        }
        let mut rotation = RQRotation::try_new(self.d, self.rotation_seed, self.rotation_rounds)?;
        rotation.retain_permutations(&self.reader.allocator)?;
        self.quantizer_centroids = quantizer_centroids;
        self.quantizer_centroid_norms = quantizer_centroid_norms;
        self.list_offsets = list_offsets;
        self.list_counts = list_counts;
        self.list_id_bytes_lens = list_id_bytes_lens;
        self.rotation = Some(rotation);
        self.loaded = true;
        Ok(())
    }

    pub fn read_inverted_list(&mut self, list_id: usize) -> io::Result<RQReadList> {
        self.ensure_loaded()?;
        let Some(meta) = self.list_payload_meta(list_id)? else {
            return Ok(RQReadList::empty(list_id));
        };
        let mut payload = vec![0u8; meta.payload_len];
        self.reader
            .pread(&mut [ReadRequest::new(meta.offset, &mut payload)])?;
        self.decode_inverted_list_payload(meta, payload)
    }

    fn read_inverted_lists(&mut self, list_ids: &[usize]) -> io::Result<Vec<RQReadList>> {
        self.ensure_loaded()?;
        let mut results: Vec<Option<RQReadList>> = (0..list_ids.len()).map(|_| None).collect();
        let mut metas = Vec::new();
        let mut payloads = Vec::new();
        for (input_index, &list_id) in list_ids.iter().enumerate() {
            if let Some(meta) = self.list_payload_meta(list_id)? {
                metas.push((input_index, meta));
                payloads.push(vec![0; meta.payload_len]);
            } else {
                results[input_index] = Some(RQReadList::empty(list_id));
            }
        }
        if !metas.is_empty() {
            let offsets = metas
                .iter()
                .map(|(_, meta)| meta.offset)
                .collect::<Vec<_>>();
            pread_batched_payloads(&mut self.reader, &offsets, &mut payloads)?;
            for ((input_index, meta), payload) in metas.into_iter().zip(payloads) {
                results[input_index] = Some(self.decode_inverted_list_payload(meta, payload)?);
            }
        }
        results
            .into_iter()
            .map(|result| result.ok_or_else(|| invalid_data("missing IVF-RQ list result")))
            .collect()
    }

    fn batch_read_end(&self, list_ids: &[usize]) -> io::Result<usize> {
        let mut payload_bytes = 0usize;
        let mut request_count = 0usize;
        let max_ranges = match self.reader.read_capabilities().max_ranges_per_pread {
            0 => usize::MAX,
            value => value,
        };
        for (index, &list_id) in list_ids.iter().enumerate() {
            let Some(meta) = self.list_payload_meta(list_id)? else {
                continue;
            };
            if request_count >= max_ranges {
                return Ok(index);
            }
            let next = payload_bytes
                .checked_add(meta.payload_len)
                .ok_or_else(|| invalid_data("IVF-RQ batch payload overflow"))?;
            if index > 0 && next > self.batch_read_limit {
                return Ok(index);
            }
            payload_bytes = next;
            request_count += 1;
        }
        Ok(list_ids.len())
    }

    fn list_is_oversized(&self, list_id: usize) -> io::Result<bool> {
        Ok(self
            .list_payload_meta(list_id)?
            .is_some_and(|meta| meta.payload_len > self.batch_read_limit))
    }

    fn for_each_streamed_list_chunk(
        &mut self,
        list_id: usize,
        mut consume: impl FnMut(&RaBitQuantizer, &RQReadList) -> io::Result<()>,
    ) -> io::Result<()> {
        self.ensure_loaded()?;
        let Some(meta) = self.list_payload_meta(list_id)? else {
            return Ok(());
        };
        let mut header = [0u8; 16];
        self.reader
            .pread(&mut [ReadRequest::new(meta.offset, &mut header)])?;
        let base = i64::from_le_bytes(header[..8].try_into().unwrap());
        if i32::from_le_bytes(header[8..12].try_into().unwrap()) as usize != meta.id_bytes_len {
            return Err(invalid_data("IVF-RQ delta ID length mismatch"));
        }
        if i32::from_le_bytes(header[12..16].try_into().unwrap()) as usize != meta.code_bytes_len {
            return Err(invalid_data("IVF-RQ code length mismatch"));
        }
        let id_offset = meta
            .offset
            .checked_add(16)
            .ok_or_else(|| invalid_data("IVF-RQ ID offset overflow"))?;
        let code_offset = id_offset
            .checked_add(meta.id_bytes_len as u64)
            .ok_or_else(|| invalid_data("IVF-RQ code offset overflow"))?;
        let factor_offset = code_offset
            .checked_add(meta.code_bytes_len as u64)
            .ok_or_else(|| invalid_data("IVF-RQ factor offset overflow"))?;
        let code_size = self.quantizer.code_size();
        let fields = self.quantizer.factor_fields();
        // Account for codes, decoded IDs, raw/decoded factors, and the retained
        // ID window, which is separate from the current chunk's decoded IDs.
        let rows = rq_stream_chunk_rows(
            code_size,
            fields,
            self.stream_chunk_bytes,
            meta.id_bytes_len.min(RQ_ID_READ_BYTES),
        )?;
        let mut ids = RQIdStream::new(id_offset, meta.id_bytes_len, base);
        for start in (0..meta.count).step_by(rows) {
            let count = (meta.count - start).min(rows);
            let mut list = RQReadList::empty(list_id);
            list.ids = try_vec_filled(count, 0)?;
            for id in &mut list.ids {
                *id = ids.next(&mut self.reader)?;
            }
            list.payload = try_vec_filled(count * code_size, 0)?;
            list.blocked_code_end = list.payload.len();
            let mut factor_bytes = try_vec_filled(count * fields * FACTOR_BYTES, 0)?;
            // Each section stores consecutive 32-row blocks; chunk boundaries
            // must coincide with block boundaries to preserve the SoA layout.
            self.reader.pread(&mut [ReadRequest::new(
                code_offset + (start * code_size) as u64,
                &mut list.payload,
            )])?;
            self.reader.pread(&mut [ReadRequest::new(
                factor_offset + (start * fields * FACTOR_BYTES) as u64,
                &mut factor_bytes,
            )])?;
            list.blocked_factors = bytes_to_f32_vec(&factor_bytes)?;
            drop(factor_bytes);
            consume(&self.quantizer, &list)?;
        }
        ids.finish()
    }

    fn list_payload_meta(&self, list_id: usize) -> io::Result<Option<RQListPayloadMeta>> {
        if list_id >= self.nlist {
            return Err(invalid_input(format!(
                "list ID {list_id} out of range for nlist={}",
                self.nlist
            )));
        }
        let count = self.list_counts[list_id] as usize;
        if count == 0 {
            return Ok(None);
        }
        let id_bytes_len = self.list_id_bytes_lens[list_id] as usize;
        let code_bytes_len = checked_list_bytes(count, self.quantizer.code_size())?;
        let factor_values_len = checked_list_bytes(count, self.quantizer.factor_fields())?;
        let payload_len = 16usize
            .checked_add(id_bytes_len)
            .and_then(|size| size.checked_add(code_bytes_len))
            .and_then(|size| size.checked_add(factor_values_len.checked_mul(FACTOR_BYTES)?))
            .ok_or_else(|| invalid_data("IVF-RQ list payload overflow"))?;
        let offset = checked_list_offset(self.list_offsets[list_id], list_id)?;
        offset
            .checked_add(payload_len as u64)
            .ok_or_else(|| invalid_data("IVF-RQ list end overflow"))?;
        Ok(Some(RQListPayloadMeta {
            list_id,
            count,
            offset,
            id_bytes_len,
            code_bytes_len,
            factor_values_len,
            payload_len,
        }))
    }

    fn decode_inverted_list_payload(
        &self,
        meta: RQListPayloadMeta,
        mut payload: Vec<u8>,
    ) -> io::Result<RQReadList> {
        if payload.len() != meta.payload_len {
            return Err(invalid_data(format!(
                "IVF-RQ list {} payload length mismatch",
                meta.list_id
            )));
        }
        let base_id = i64::from_le_bytes(payload[0..8].try_into().unwrap());
        let id_bytes_len = i32::from_le_bytes(payload[8..12].try_into().unwrap());
        let code_bytes_len = i32::from_le_bytes(payload[12..16].try_into().unwrap());
        if id_bytes_len < 0 || id_bytes_len as usize != meta.id_bytes_len {
            return Err(invalid_data("IVF-RQ delta ID length mismatch"));
        }
        if code_bytes_len < 0 || code_bytes_len as usize != meta.code_bytes_len {
            return Err(invalid_data("IVF-RQ code length mismatch"));
        }
        let ids =
            decode_delta_varint_ids(base_id, &payload[16..16 + meta.id_bytes_len], meta.count)?;
        let code_start = 16 + meta.id_bytes_len;
        let factor_start = code_start + meta.code_bytes_len;
        let factors = bytes_to_f32_vec(&payload[factor_start..])?;
        if factors.len() != meta.factor_values_len {
            return Err(invalid_data("IVF-RQ factor count mismatch"));
        }
        payload.truncate(factor_start);
        Ok(RQReadList {
            list_id: meta.list_id,
            ids,
            blocked_code_start: code_start,
            blocked_code_end: factor_start,
            payload,
            blocked_factors: factors,
        })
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
        search_batch_ivfrq_reader_filter(self, query, 1, k, nprobe, filter)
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

    /// Returns every eligible row in the probed lists whose IVF-RQ estimated
    /// distance is in the requested band, for L2, cosine or inner product.
    ///
    /// Membership uses the one-bit estimate or, for multi-bit codes, the full
    /// estimate. It does not use top-K's coarse lower-bound or FastScan pruning:
    /// those bounds do not certify membership in a band of estimated distances.
    /// Estimates are not clamped to zero. Even probing all lists does not make
    /// membership exact with respect to the original vectors.
    ///
    /// Results are uncapped and unordered. Non-finite centroids, consumed
    /// factors or computed distances return `InvalidData`. Filtered-out rows
    /// are not evaluated. Range statistics live in the result; the last top-K
    /// statistics are left unchanged.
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

    /// Range search restricted to a serialized Roaring allow-list.
    pub fn range_search_with_roaring_filter(
        &mut self,
        query: &[f32],
        params: VectorRangeSearchParams,
        roaring_filter_bytes: &[u8],
    ) -> io::Result<RangeSearchResult> {
        let filter = decode_roaring_filter(roaring_filter_bytes)?;
        self.range_search_with_filter(query, params, Some(&filter))
    }

    /// Batched range search with the same estimates and membership as single
    /// queries. Each unique non-empty probed list is read once per call.
    pub fn range_search_batch(
        &mut self,
        queries: &[f32],
        nq: usize,
        params: VectorRangeSearchParams,
    ) -> io::Result<RangeSearchResult> {
        self.range_search_batch_with_filter(queries, nq, params, None)
    }

    /// Batched range search restricted to a serialized Roaring allow-list.
    pub fn range_search_batch_with_roaring_filter(
        &mut self,
        queries: &[f32],
        nq: usize,
        params: VectorRangeSearchParams,
        roaring_filter_bytes: &[u8],
    ) -> io::Result<RangeSearchResult> {
        let filter = decode_roaring_filter(roaring_filter_bytes)?;
        self.range_search_batch_with_filter(queries, nq, params, Some(&filter))
    }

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
        validate_queries(queries, nq, self.d)?;
        if params.band().metric() != self.metric {
            return Err(invalid_input(format!(
                "band metric {:?} does not match index metric {:?}",
                params.band().metric(),
                self.metric
            )));
        }
        let nprobe = params.validate(self.nlist)?;
        let mut builder = RangeResultBuilder::with_output(nq, output.clone());
        if params.band().is_empty() {
            return builder.build();
        }
        self.ensure_loaded()?;
        if self
            .quantizer_centroids
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(invalid_data("non-finite IVF-RQ centroid"));
        }
        let processed = prepare_range_queries(queries, self.d, self.metric)?;
        let queries = processed.as_ref();
        let query_norms = if self.metric == MetricType::InnerProduct {
            queries
                .chunks_exact(self.d)
                .map(fvec_norm_l2sqr)
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let probe_lists = queries
            .par_chunks_exact(self.d)
            .map(|query| {
                kmeans::find_topk_checked(
                    query,
                    &self.metadata.quantizer_centroids,
                    self.nlist,
                    self.d,
                    nprobe,
                )
                .map_err(|list_id| {
                    invalid_data(format!(
                        "non-finite IVF-RQ query-centroid distance for list {list_id}"
                    ))
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut query_contexts = Vec::with_capacity(nq);
        let mut scratch = vec![0.0; self.padded_d];
        for query in queries.chunks_exact(self.d) {
            let mut rotated = vec![0.0; self.padded_d];
            self.rotation.as_ref().expect("loaded rotation").rotate(
                query,
                &mut rotated,
                &mut scratch,
            );
            if rotated.iter().any(|value| !value.is_finite()) {
                return Err(invalid_data("non-finite IVF-RQ rotated query"));
            }
            query_contexts.push(self.quantizer.prepare_query(rotated));
        }
        let mut list_to_queries = vec![Vec::new(); self.nlist];
        let mut unique_lists = Vec::new();
        for (query_index, lists) in probe_lists.iter().enumerate() {
            builder.record_lists_probed(query_index, lists.len());
            for &(distance, list_id) in lists {
                if list_to_queries[list_id].is_empty() {
                    unique_lists.push(list_id);
                }
                list_to_queries[list_id].push((query_index, distance));
            }
        }

        #[derive(Default)]
        struct QueryMerge {
            scanned: usize,
        }
        let query_merges = (0..nq)
            .map(|_| Mutex::new(QueryMerge::default()))
            .collect::<Vec<_>>();
        let mut batch_start = 0;
        while batch_start < unique_lists.len() {
            let first_list = unique_lists[batch_start];
            if self.list_is_oversized(first_list)? {
                let metric = self.metric;
                let centroid_norm = self.quantizer_centroid_norms[first_list];
                self.for_each_streamed_list_chunk(first_list, |quantizer, list| {
                    list_to_queries[first_list].par_iter().try_for_each(
                        |&(query_index, distance)| {
                            let terms = range_query_terms(
                                quantizer,
                                distance,
                                query_norms.get(query_index).copied().unwrap_or(0.0),
                                centroid_norm,
                                metric,
                            )?;
                            let mut collector = RangeCollector::with_output(
                                params.band(),
                                query_index,
                                output.clone(),
                            );
                            scan_range_blocked_list(
                                list,
                                quantizer,
                                &query_contexts[query_index],
                                terms,
                                filter,
                                &mut collector,
                            )?;
                            collector.finish()?;
                            let mut output = query_merges[query_index].lock().expect("output lock");
                            output.scanned += collector.scanned();
                            Ok(())
                        },
                    )
                })?;
                if !self.reader.preload.is_loaded() {
                    builder.record_list_read();
                }
                batch_start += 1;
                continue;
            }
            let batch_end = batch_start + self.batch_read_end(&unique_lists[batch_start..])?;
            let loaded_lists = self.read_inverted_lists(&unique_lists[batch_start..batch_end])?;
            for list in &loaded_lists {
                if !list.ids.is_empty() && !self.reader.preload.is_loaded() {
                    builder.record_list_read();
                }
            }
            let scan_one =
                |list: &RQReadList, query_index: usize, distance: f32| -> io::Result<()> {
                    let terms = range_query_terms(
                        &self.metadata.quantizer,
                        distance,
                        query_norms.get(query_index).copied().unwrap_or(0.0),
                        self.metadata.quantizer_centroid_norms[list.list_id],
                        self.metric,
                    )?;
                    let mut collector =
                        RangeCollector::with_output(params.band(), query_index, output.clone());
                    scan_range_blocked_list(
                        list,
                        &self.metadata.quantizer,
                        &query_contexts[query_index],
                        terms,
                        filter,
                        &mut collector,
                    )?;
                    collector.finish()?;
                    let mut output = query_merges[query_index].lock().expect("output lock");
                    output.scanned += collector.scanned();
                    Ok(())
                };
            let candidate_count = loaded_lists
                .iter()
                .map(|list| {
                    list.ids
                        .len()
                        .saturating_mul(list_to_queries[list.list_id].len())
                })
                .fold(0usize, usize::saturating_add);
            if candidate_count >= PARALLEL_RQ_SCAN_MIN_CANDIDATES {
                loaded_lists.par_iter().try_for_each(|list| {
                    list_to_queries[list.list_id].par_iter().try_for_each(
                        |&(query_index, distance)| scan_one(list, query_index, distance),
                    )
                })?;
            } else {
                for list in &loaded_lists {
                    for &(query_index, distance) in &list_to_queries[list.list_id] {
                        scan_one(list, query_index, distance)?;
                    }
                }
            }
            batch_start = batch_end;
        }
        for (query_index, output) in query_merges.into_iter().enumerate() {
            let output = output.into_inner().expect("output lock");
            builder.record_scanned(query_index, output.scanned);
        }
        builder.build()
    }
}

pub struct RQReadList {
    pub list_id: usize,
    pub ids: Vec<i64>,
    payload: Vec<u8>,
    blocked_code_start: usize,
    blocked_code_end: usize,
    pub blocked_factors: Vec<f32>,
}

impl RQReadList {
    fn blocked_codes(&self) -> &[u8] {
        &self.payload[self.blocked_code_start..self.blocked_code_end]
    }

    fn empty(list_id: usize) -> Self {
        Self {
            list_id,
            ids: Vec::new(),
            payload: Vec::new(),
            blocked_code_start: 0,
            blocked_code_end: 0,
            blocked_factors: Vec::new(),
        }
    }
}

pub fn search_batch_ivfrq_reader<R: SeekRead>(
    reader: &mut IVFRQIndexReader<R>,
    queries: &[f32],
    nq: usize,
    k: usize,
    nprobe: usize,
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    search_batch_ivfrq_reader_filter(reader, queries, nq, k, nprobe, None)
}

pub fn search_batch_ivfrq_reader_filter<R: SeekRead>(
    reader: &mut IVFRQIndexReader<R>,
    queries: &[f32],
    nq: usize,
    k: usize,
    nprobe: usize,
    filter: Option<&dyn RowIdFilter>,
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    search_batch_ivfrq_reader_filter_range(reader, queries, nq, k, 0, nprobe, &[], &[], filter)
}

pub(crate) fn search_batch_ivfrq_reader_filter_range<R: SeekRead>(
    reader: &mut IVFRQIndexReader<R>,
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
    validate_search_inputs(queries, nq, reader.d, k, probe_end)?;
    if probe_start >= probe_end {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "probe range must be non-empty",
        ));
    }
    validate_batch_seed(seed_ids, seed_distances, nq, k)?;
    let processed = preprocess_vectors(queries, nq, reader.d, reader.metric);
    let (all_probe_indices, all_probe_distances) = kmeans::find_topk_batch_with_centroid_norms(
        &processed,
        nq,
        &reader.quantizer_centroids,
        &reader.quantizer_centroid_norms,
        reader.nlist,
        reader.d,
        probe_end,
    );
    for probes in &all_probe_indices {
        reader
            .reader
            .observation
            .record_ivf(probes, probe_start, &reader.list_counts);
    }
    let query_norms = processed
        .chunks_exact(reader.d)
        .map(fvec_norm_l2sqr)
        .collect::<Vec<_>>();
    let all_query_terms = all_probe_indices
        .iter()
        .zip(&all_probe_distances)
        .enumerate()
        .map(|(query_index, (indices, distances))| {
            indices
                .iter()
                .zip(distances)
                .map(|(&list_id, &distance)| {
                    reader.quantizer.query_terms_from_coarse_distance(
                        distance,
                        query_norms[query_index],
                        reader.quantizer_centroid_norms[list_id],
                        reader.metric,
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let mut query_contexts = Vec::with_capacity(nq);
    let mut rotated = vec![0.0; reader.padded_d];
    let mut scratch = vec![0.0; reader.padded_d];
    for query in processed.chunks_exact(reader.d) {
        reader.rotation.as_ref().expect("loaded rotation").rotate(
            query,
            &mut rotated,
            &mut scratch,
        );
        query_contexts.push(reader.quantizer.prepare_query(rotated.clone()));
    }

    let mut seen_lists = vec![false; reader.nlist];
    let mut unique_lists = Vec::new();
    for probes in &all_probe_indices {
        for &list_id in probes.iter().skip(probe_start) {
            if !seen_lists[list_id] {
                seen_lists[list_id] = true;
                unique_lists.push(list_id);
            }
        }
    }

    let mut heaps: Vec<TopKHeap> = (0..nq).map(|_| TopKHeap::new(k)).collect();
    seed_heaps(&mut heaps, seed_ids, seed_distances, k);
    let mut query_stats = vec![IVFRQSearchStats::default(); nq];
    let mut aggregate_stats = IVFRQSearchStats {
        query_count: nq,
        ..IVFRQSearchStats::default()
    };
    let mut batch_start = 0;
    while batch_start < unique_lists.len() {
        let first_list = unique_lists[batch_start];
        if reader.list_is_oversized(first_list)? {
            let mut active = heaps
                .iter_mut()
                .zip(query_stats.iter_mut())
                .enumerate()
                .filter_map(|(query_index, (heap, stats))| {
                    all_probe_indices[query_index]
                        .iter()
                        .enumerate()
                        .skip(probe_start)
                        .find(|(_, &id)| id == first_list)
                        .map(|(position, _)| {
                            (
                                query_index,
                                all_query_terms[query_index][position],
                                heap,
                                stats,
                            )
                        })
                })
                .collect::<Vec<_>>();
            reader.for_each_streamed_list_chunk(first_list, |quantizer, list| {
                active
                    .par_iter_mut()
                    .for_each(|(query_index, terms, heap, stats)| {
                        scan_blocked_list(
                            list,
                            quantizer,
                            &query_contexts[*query_index],
                            *terms,
                            filter,
                            heap,
                            stats,
                            usize::MAX,
                        );
                    });
                Ok(())
            })?;
            batch_start += 1;
            continue;
        }
        let count = reader.batch_read_end(&unique_lists[batch_start..])?;
        let batch_end = batch_start + count;
        let loaded_lists = reader.read_inverted_lists(&unique_lists[batch_start..batch_end])?;
        let mut list_positions = vec![usize::MAX; reader.nlist];
        for (position, list) in loaded_lists.iter().enumerate() {
            list_positions[list.list_id] = position;
        }
        let quantizer = &reader.quantizer;
        let candidate_count = loaded_lists
            .iter()
            .map(|list| list.ids.len())
            .sum::<usize>();
        if nq == 1 && candidate_count >= PARALLEL_RQ_SCAN_MIN_CANDIDATES {
            let mut seeded_lists = 0usize;
            if PARALLEL_RQ_SEED_LISTS > 0 {
                for list in loaded_lists
                    .iter()
                    .filter(|list| !list.ids.is_empty())
                    .take(PARALLEL_RQ_SEED_LISTS)
                {
                    let probe_position = all_probe_indices[0]
                        .iter()
                        .position(|&probe| probe == list.list_id)
                        .expect("loaded list must belong to the query probe set");
                    scan_blocked_list(
                        list,
                        quantizer,
                        &query_contexts[0],
                        all_query_terms[0][probe_position],
                        filter,
                        &mut heaps[0],
                        &mut aggregate_stats,
                        PARALLEL_RQ_SEED_VECTORS,
                    );
                    seeded_lists += 1;
                }
            }
            aggregate_stats.seeded_lists =
                aggregate_stats.seeded_lists.saturating_add(seeded_lists);
            let seeded_threshold = heaps[0].worst_distance().unwrap_or(f32::INFINITY);
            let per_list_results = loaded_lists
                .par_iter()
                .map(|list| {
                    let mut heap = TopKHeap::with_max_distance(k, seeded_threshold);
                    let mut stats = IVFRQSearchStats::default();
                    let list_id = list.list_id;
                    let probe_position = all_probe_indices[0]
                        .iter()
                        .position(|&probe| probe == list_id)
                        .expect("loaded list must belong to the query probe set");
                    scan_blocked_list(
                        list,
                        quantizer,
                        &query_contexts[0],
                        all_query_terms[0][probe_position],
                        filter,
                        &mut heap,
                        &mut stats,
                        usize::MAX,
                    );
                    (heap.into_sorted(), stats)
                })
                .collect::<Vec<_>>();
            aggregate_stats.parallel_list_tasks = aggregate_stats
                .parallel_list_tasks
                .saturating_add(per_list_results.len());
            for (results, stats) in per_list_results {
                aggregate_stats.merge(stats);
                for (distance, row_id) in results {
                    heaps[0].push(distance, row_id);
                }
            }
        } else {
            heaps
                .par_iter_mut()
                .zip(query_stats.par_iter_mut())
                .enumerate()
                .for_each(|(query_index, (heap, stats))| {
                    for (probe_position, &list_id) in all_probe_indices[query_index]
                        .iter()
                        .enumerate()
                        .skip(probe_start)
                    {
                        let position = list_positions[list_id];
                        if position == usize::MAX {
                            continue;
                        }
                        scan_blocked_list(
                            &loaded_lists[position],
                            quantizer,
                            &query_contexts[query_index],
                            all_query_terms[query_index][probe_position],
                            filter,
                            heap,
                            stats,
                            usize::MAX,
                        );
                    }
                });
        }
        batch_start = batch_end;
    }
    for stats in query_stats {
        aggregate_stats.merge(stats);
    }
    reader.last_search_stats = aggregate_stats;

    let mut result_ids = vec![-1; nq * k];
    let mut result_distances = vec![f32::MAX; nq * k];
    for query_index in 0..nq {
        let sorted = std::mem::replace(&mut heaps[query_index], TopKHeap::new(0)).into_sorted();
        for (rank, &(distance, id)) in sorted.iter().enumerate() {
            result_ids[query_index * k + rank] = id;
            result_distances[query_index * k + rank] = distance;
        }
    }
    Ok((result_ids, result_distances))
}

pub fn search_batch_ivfrq_reader_roaring_filter<R: SeekRead>(
    reader: &mut IVFRQIndexReader<R>,
    queries: &[f32],
    nq: usize,
    k: usize,
    nprobe: usize,
    roaring_filter_bytes: &[u8],
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    search_batch_ivfrq_reader_roaring_filter_range(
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

pub(crate) fn search_batch_ivfrq_reader_roaring_filter_range<R: SeekRead>(
    reader: &mut IVFRQIndexReader<R>,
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
    search_batch_ivfrq_reader_filter_range(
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

fn seed_heaps(heaps: &mut [TopKHeap], seed_ids: &[i64], seed_distances: &[f32], k: usize) {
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

fn scan_blocked_list(
    list: &RQReadList,
    quantizer: &RaBitQuantizer,
    query: &RQQueryContext,
    query_terms: RQQueryTerms,
    filter: Option<&dyn RowIdFilter>,
    heap: &mut TopKHeap,
    stats: &mut IVFRQSearchStats,
    vector_limit: usize,
) {
    let blocked_codes = list.blocked_codes();
    let plane_size = quantizer.plane_size();
    let bits = quantizer.bits();
    let code_size = quantizer.code_size();
    let factor_fields = quantizer.factor_fields();
    let query_sum = quantizer.query_sum(query);
    let center = ((1usize << bits) - 1) as f32 * 0.5;

    let scan_end = list.ids.len().min(vector_limit);
    let mut block_start = 0usize;
    while block_start < scan_end {
        let lanes = (scan_end - block_start).min(RQ_SCAN_BLOCK_SIZE);
        stats.scanned_vectors = stats.scanned_vectors.saturating_add(lanes);
        let code_block_start = block_start * code_size;
        let factor_block_start = block_start * factor_fields;
        let mut allowed = [true; RQ_SCAN_BLOCK_SIZE];
        if let Some(filter) = filter {
            for lane in 0..lanes {
                allowed[lane] = filter.contains(list.ids[block_start + lane]);
            }
        }
        let eligible = allowed[..lanes].iter().filter(|&&value| value).count();
        stats.eligible_vectors = stats.eligible_vectors.saturating_add(eligible);
        stats.coarse_distance_evaluations =
            stats.coarse_distance_evaluations.saturating_add(eligible);
        if eligible == 0 {
            block_start += lanes;
            continue;
        }
        let mut coarse_unsigned = [0.0f32; RQ_SCAN_BLOCK_SIZE];
        let used_fastscan = bits > 1
            && quantizer.padded_dimension() >= FASTSCAN_MIN_PADDED_DIMENSION
            && eligible >= 8
            && lanes == RQ_SCAN_BLOCK_SIZE;
        if used_fastscan {
            quantizer.fastscan_coarse_block(
                query,
                &blocked_codes
                    [code_block_start..code_block_start + plane_size * RQ_SCAN_BLOCK_SIZE],
                &mut coarse_unsigned,
            );
            stats.fastscan_blocks = stats.fastscan_blocks.saturating_add(1);
        } else if filter.is_some() {
            stats.scalar_blocks = stats.scalar_blocks.saturating_add(1);
            for byte_idx in 0..plane_size {
                let byte_start = code_block_start + byte_idx * lanes;
                for lane in 0..lanes {
                    if allowed[lane] {
                        coarse_unsigned[lane] += quantizer.byte_subset_sum(
                            query,
                            byte_idx,
                            blocked_codes[byte_start + lane],
                        );
                    }
                }
            }
        } else {
            stats.scalar_blocks = stats.scalar_blocks.saturating_add(1);
            for byte_idx in 0..plane_size {
                let byte_start = code_block_start + byte_idx * lanes;
                for lane in 0..lanes {
                    coarse_unsigned[lane] += quantizer.byte_subset_sum(
                        query,
                        byte_idx,
                        blocked_codes[byte_start + lane],
                    );
                }
            }
        }
        let mut refine = [false; RQ_SCAN_BLOCK_SIZE];
        if bits == 1 {
            for lane in 0..lanes {
                if !allowed[lane] {
                    continue;
                }
                let factors = read_block_factor(list, factor_block_start, lanes, 0, lane, false);
                let distance = quantizer.estimate(
                    coarse_unsigned[lane] - 0.5 * query_sum,
                    factors,
                    query_terms,
                );
                if heap.should_consider(distance) {
                    stats.heap_admissions = stats.heap_admissions.saturating_add(1);
                    heap.push(distance, list.ids[block_start + lane]);
                }
            }
            block_start += lanes;
            continue;
        }

        for lane in 0..lanes {
            if !allowed[lane] {
                continue;
            }
            let factors = read_block_factor(list, factor_block_start, lanes, 0, lane, true);
            let estimate = quantizer.estimate(
                coarse_unsigned[lane] - 0.5 * query_sum,
                factors,
                query_terms,
            );
            let mut lower = quantizer.lower_bound(estimate, factors, query_terms);
            if used_fastscan {
                lower = quantizer.fastscan_distance_lower_bound(
                    query,
                    coarse_unsigned[lane],
                    factors,
                    query_terms,
                    false,
                );
            }
            refine[lane] = (used_fastscan && lower.is_nan()) || heap.should_consider(lower);
        }
        let refined = refine[..lanes].iter().filter(|&&value| value).count();
        stats.refined_vectors = stats.refined_vectors.saturating_add(refined);
        if refined == 0 {
            block_start += lanes;
            continue;
        }
        let mut survivors = [0usize; RQ_SCAN_BLOCK_SIZE];
        let mut survivor_count = 0;
        for (lane, &keep) in refine[..lanes].iter().enumerate() {
            if keep {
                survivors[survivor_count] = lane;
                survivor_count += 1;
            }
        }

        let mut full_unsigned = [0.0f32; RQ_SCAN_BLOCK_SIZE];
        let sign_weight = (1usize << (bits - 1)) as f32;
        for lane in 0..lanes {
            full_unsigned[lane] = coarse_unsigned[lane] * sign_weight;
        }
        let full_fastscan = used_fastscan && refined >= 4;
        if full_fastscan {
            let mut plane_sums = [0.0; RQ_SCAN_BLOCK_SIZE];
            for plane in 1..bits {
                let weight = (1usize << (bits - 1 - plane)) as f32;
                let plane_start = code_block_start + plane * plane_size * lanes;
                quantizer.fastscan_coarse_block(
                    query,
                    &blocked_codes[plane_start..plane_start + plane_size * lanes],
                    &mut plane_sums,
                );
                for &lane in &survivors[..survivor_count] {
                    full_unsigned[lane] += weight * plane_sums[lane];
                }
            }
        } else {
            stats.extra_plane_byte_lookups = stats
                .extra_plane_byte_lookups
                .saturating_add(refined.saturating_mul(bits - 1).saturating_mul(plane_size));
            for plane in 1..bits {
                let weight = (1usize << (bits - 1 - plane)) as f32;
                let plane_start = code_block_start + plane * plane_size * lanes;
                for byte_idx in 0..plane_size {
                    let byte_start = plane_start + byte_idx * lanes;
                    for &lane in &survivors[..survivor_count] {
                        full_unsigned[lane] += weight
                            * quantizer.byte_subset_sum(
                                query,
                                byte_idx,
                                blocked_codes[byte_start + lane],
                            );
                    }
                }
            }
        }
        for &lane in &survivors[..survivor_count] {
            let factors = read_block_factor(list, factor_block_start, lanes, 3, lane, false);
            let mut distance = quantizer.estimate(
                full_unsigned[lane] - center * query_sum,
                factors,
                query_terms,
            );
            if used_fastscan {
                let lower = quantizer.fastscan_distance_lower_bound(
                    query,
                    full_unsigned[lane],
                    factors,
                    query_terms,
                    true,
                );
                if !lower.is_nan() && !heap.should_consider(lower) {
                    continue;
                }
                let mut exact_coarse = 0.0f32;
                stats.refined_coarse_byte_lookups =
                    stats.refined_coarse_byte_lookups.saturating_add(plane_size);
                for byte_idx in 0..plane_size {
                    exact_coarse += quantizer.byte_subset_sum(
                        query,
                        byte_idx,
                        blocked_codes[code_block_start + byte_idx * lanes + lane],
                    );
                }
                let mut exact_unsigned = sign_weight * exact_coarse;
                stats.extra_plane_byte_lookups = stats
                    .extra_plane_byte_lookups
                    .saturating_add((bits - 1).saturating_mul(plane_size));
                for plane in 1..bits {
                    let weight = (1usize << (bits - 1 - plane)) as f32;
                    let plane_start = code_block_start + plane * plane_size * lanes;
                    for byte_idx in 0..plane_size {
                        exact_unsigned += weight
                            * quantizer.byte_subset_sum(
                                query,
                                byte_idx,
                                blocked_codes[plane_start + byte_idx * lanes + lane],
                            );
                    }
                }
                distance =
                    quantizer.estimate(exact_unsigned - center * query_sum, factors, query_terms);
            }
            stats.final_distance_evaluations = stats.final_distance_evaluations.saturating_add(1);
            if heap.should_consider(distance) {
                stats.heap_admissions = stats.heap_admissions.saturating_add(1);
                heap.push(distance, list.ids[block_start + lane]);
            }
        }
        block_start += lanes;
    }
}

fn range_query_terms(
    quantizer: &RaBitQuantizer,
    distance: f32,
    query_norm: f32,
    centroid_norm: f32,
    metric: MetricType,
) -> io::Result<RQQueryTerms> {
    let terms = if metric == MetricType::L2 {
        RQQueryTerms {
            g_add: distance,
            g_error: distance.sqrt(),
        }
    } else {
        quantizer.query_terms_from_coarse_distance(distance, query_norm, centroid_norm, metric)
    };
    if !terms.g_add.is_finite() || !terms.g_error.is_finite() {
        return Err(invalid_data("non-finite IVF-RQ query terms"));
    }
    Ok(terms)
}

fn scan_range_blocked_list<C: Collector>(
    list: &RQReadList,
    quantizer: &RaBitQuantizer,
    query: &RQQueryContext,
    query_terms: RQQueryTerms,
    filter: Option<&dyn RowIdFilter>,
    collector: &mut C,
) -> io::Result<()> {
    let bits = quantizer.bits();
    let plane_size = quantizer.plane_size();
    let center = ((1usize << bits) - 1) as f32 * 0.5;
    let query_sum = quantizer.query_sum(query);
    let codes = list.blocked_codes();
    for block_start in (0..list.ids.len()).step_by(RQ_SCAN_BLOCK_SIZE) {
        let lanes = (list.ids.len() - block_start).min(RQ_SCAN_BLOCK_SIZE);
        let code_start = block_start * quantizer.code_size();
        let factor_start = block_start * quantizer.factor_fields();
        let mut allowed = [true; RQ_SCAN_BLOCK_SIZE];
        if let Some(filter) = filter {
            for (lane, allowed) in allowed[..lanes].iter_mut().enumerate() {
                *allowed = filter.contains(list.ids[block_start + lane]);
            }
        }
        let mut unsigned = [0.0; RQ_SCAN_BLOCK_SIZE];
        for byte in 0..plane_size {
            for lane in 0..lanes {
                if allowed[lane] {
                    unsigned[lane] += quantizer.byte_subset_sum(
                        query,
                        byte,
                        codes[code_start + byte * lanes + lane],
                    );
                }
            }
        }
        for value in &mut unsigned[..lanes] {
            *value *= (1usize << (bits - 1)) as f32;
        }
        for plane in 1..bits {
            let weight = (1usize << (bits - 1 - plane)) as f32;
            let plane_start = code_start + plane * plane_size * lanes;
            for byte in 0..plane_size {
                for lane in 0..lanes {
                    if allowed[lane] {
                        unsigned[lane] += weight
                            * quantizer.byte_subset_sum(
                                query,
                                byte,
                                codes[plane_start + byte * lanes + lane],
                            );
                    }
                }
            }
        }
        for lane in 0..lanes {
            if !allowed[lane] {
                continue;
            }
            let id = list.ids[block_start + lane];
            let field = if bits == 1 { 0 } else { 3 };
            let factors = read_block_factor(list, factor_start, lanes, field, lane, false);
            if !factors.f_add.is_finite() || !factors.f_rescale.is_finite() {
                return Err(invalid_data(format!(
                    "non-finite IVF-RQ factors for row {id}"
                )));
            }
            let estimate =
                quantizer.estimate(unsigned[lane] - center * query_sum, factors, query_terms);
            collector.push(id, estimate)?;
        }
    }
    Ok(())
}

fn read_block_factor(
    list: &RQReadList,
    block_start: usize,
    lanes: usize,
    first_field: usize,
    lane: usize,
    has_error: bool,
) -> RQCodeFactors {
    RQCodeFactors {
        f_add: list.blocked_factors[block_start + first_field * lanes + lane],
        f_rescale: list.blocked_factors[block_start + (first_field + 1) * lanes + lane],
        f_error: if has_error {
            list.blocked_factors[block_start + (first_field + 2) * lanes + lane]
        } else {
            0.0
        },
    }
}

fn factor_value(factors: RQVectorFactors, field: usize, bits: usize) -> f32 {
    match (bits, field) {
        (_, 0) => factors.coarse.f_add,
        (_, 1) => factors.coarse.f_rescale,
        (2.., 2) => factors.coarse.f_error,
        (2.., 3) => factors.full.f_add,
        (2.., 4) => factors.full.f_rescale,
        _ => unreachable!("factor field is validated by the caller"),
    }
}

fn index_factors_fields(bits: usize) -> usize {
    if bits == 1 {
        2
    } else {
        5
    }
}

fn validate_index_shape(index: &IVFRQIndex) -> io::Result<()> {
    if index.d == 0 || index.nlist == 0 {
        return Err(invalid_input("IVF-RQ dimension and nlist must be positive"));
    }
    if !is_supported_rq_bits(index.bits) {
        return Err(invalid_input("IVF-RQ bits must be in 1..=8"));
    }
    if index.padded_d != padded_dimension(index.d) {
        return Err(invalid_input("IVF-RQ padded dimension mismatch"));
    }
    if index.rotation_rounds != DEFAULT_RQ_ROTATION_ROUNDS {
        return Err(invalid_input(format!(
            "IVF-RQ rotation rounds must be {DEFAULT_RQ_ROTATION_ROUNDS}"
        )));
    }
    if index.quantizer_centroids().len() != checked_section_size(index.nlist, index.d)?
        || index.rotated_centroids.len() != checked_section_size(index.nlist, index.padded_d)?
    {
        return Err(invalid_input("IVF-RQ centroid storage shape mismatch"));
    }
    if index.ids.len() != index.nlist
        || index.codes.len() != index.nlist
        || index.factors.len() != index.nlist
    {
        return Err(invalid_input("IVF-RQ list storage does not match nlist"));
    }
    for list_id in 0..index.nlist {
        let count = index.ids[list_id].len();
        if index.codes[list_id].len() != checked_list_bytes(count, index.code_size())? {
            return Err(invalid_input(format!(
                "IVF-RQ list {list_id} code length mismatch"
            )));
        }
        if index.factors[list_id].len() != count {
            return Err(invalid_input(format!(
                "IVF-RQ list {list_id} factor count mismatch"
            )));
        }
    }
    Ok(())
}

fn write_u32_le(out: &mut dyn SeekWrite, value: u32) -> io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

fn write_i32_le(out: &mut dyn SeekWrite, value: i32) -> io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

fn write_i64_le(out: &mut dyn SeekWrite, value: i64) -> io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

fn write_u64_le(out: &mut dyn SeekWrite, value: u64) -> io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

fn write_f32_slice(out: &mut dyn SeekWrite, values: &[f32]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    out.write_all(&bytes)
}

fn read_u32_le<R: SeekRead + ?Sized>(reader: &mut PreadCursor<'_, R>) -> io::Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_i32_le<R: SeekRead + ?Sized>(reader: &mut PreadCursor<'_, R>) -> io::Result<i32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(i32::from_le_bytes(bytes))
}

fn read_i64_le<R: SeekRead + ?Sized>(reader: &mut PreadCursor<'_, R>) -> io::Result<i64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(i64::from_le_bytes(bytes))
}

fn read_u64_le<R: SeekRead + ?Sized>(reader: &mut PreadCursor<'_, R>) -> io::Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn validate_positive_i32(value: i32, field: &str) -> io::Result<i32> {
    if value <= 0 {
        Err(invalid_data(format!(
            "invalid IVF-RQ {field}: {value}; expected positive"
        )))
    } else {
        Ok(value)
    }
}

fn validate_non_negative_i32(value: i32, field: &str) -> io::Result<i32> {
    if value < 0 {
        Err(invalid_data(format!(
            "invalid IVF-RQ {field}: {value}; expected non-negative"
        )))
    } else {
        Ok(value)
    }
}

fn usize_to_i32(value: usize, field: &str) -> io::Result<i32> {
    i32::try_from(value).map_err(|_| invalid_input(format!("{field} exceeds i32")))
}

fn usize_to_u32(value: usize, field: &str) -> io::Result<u32> {
    u32::try_from(value).map_err(|_| invalid_input(format!("{field} exceeds u32")))
}

fn usize_to_i64(value: usize, field: &str) -> io::Result<i64> {
    i64::try_from(value).map_err(|_| invalid_input(format!("{field} exceeds i64")))
}

fn u64_to_i64(value: u64, field: &str) -> io::Result<i64> {
    i64::try_from(value).map_err(|_| invalid_input(format!("{field} exceeds i64")))
}

fn checked_section_size(left: usize, right: usize) -> io::Result<usize> {
    left.checked_mul(right)
        .filter(|&size| size <= 1 << 30)
        .ok_or_else(|| invalid_data("IVF-RQ section size overflow"))
}

fn checked_list_bytes(count: usize, bytes_per_entry: usize) -> io::Result<usize> {
    count
        .checked_mul(bytes_per_entry)
        .ok_or_else(|| invalid_data("IVF-RQ list byte size overflow"))
}

fn checked_list_offset(offset: i64, list_id: usize) -> io::Result<u64> {
    u64::try_from(offset).map_err(|_| {
        invalid_data(format!(
            "negative IVF-RQ list offset {offset} for list {list_id}"
        ))
    })
}

fn decode_roaring_filter(bytes: &[u8]) -> io::Result<RoaringTreemap> {
    RoaringTreemap::deserialize_from(bytes)
        .map_err(|error| invalid_input(format!("invalid RoaringTreemap filter: {error}")))
}

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{PosWriter, ReadRequest, SeekRead};
    use crate::ivfpq::RowIdFilter;
    use std::collections::HashSet;
    use std::io::{Cursor, Read, Seek, SeekFrom};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    #[test]
    fn rq_preload_budgets_decoded_metadata_and_rotation_only() {
        let retained = rq_metadata_bytes(128, 4096, 4).unwrap();
        let wire = 4096 * (128 * 4 + 16);
        assert_eq!(
            retained,
            wire + 4096 * 4 + RQRotation::allocation_bytes(128, 4).unwrap()
        );
        let lists = 3 << 20;
        let budget = 6 << 20;
        assert!(retained + wire <= budget);
        assert!(retained + lists <= budget);
        assert!(retained + wire + lists > budget);
    }

    #[derive(Default)]
    struct ReaderStats {
        calls: usize,
        max_ranges_per_batch: usize,
        max_request_bytes: usize,
        max_call_bytes: usize,
    }

    struct CountingReader {
        inner: Cursor<Vec<u8>>,
        stats: Arc<Mutex<ReaderStats>>,
        max_ranges_per_pread: usize,
    }

    impl SeekRead for CountingReader {
        fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()> {
            let mut stats = self.stats.lock().unwrap();
            stats.calls += 1;
            stats.max_ranges_per_batch = stats.max_ranges_per_batch.max(ranges.len());
            stats.max_request_bytes = stats.max_request_bytes.max(
                ranges
                    .iter()
                    .map(|range| range.buf.len())
                    .max()
                    .unwrap_or(0),
            );
            stats.max_call_bytes = stats
                .max_call_bytes
                .max(ranges.iter().map(|range| range.buf.len()).sum());
            drop(stats);
            for range in ranges {
                self.inner.seek(SeekFrom::Start(range.pos))?;
                self.inner.read_exact(range.buf)?;
            }
            Ok(())
        }

        fn read_capabilities(&self) -> crate::io::SeekReadCapabilities {
            crate::io::SeekReadCapabilities {
                max_ranges_per_pread: self.max_ranges_per_pread,
                ..crate::io::SeekReadCapabilities::default()
            }
        }
    }

    fn stream_fixture(bits: usize, metric: MetricType) -> (IVFRQIndex, Vec<u8>) {
        let d = 256;
        let n = 99;
        let mut index = IVFRQIndex::with_bits(d, 1, bits, metric);
        index.set_quantizer_centroids(vec![0.0; d]);
        let vectors = (0..n * d)
            .map(|i| ((i * 17 + i / d * 31) % 503) as f32 * 0.001 - 0.25)
            .collect::<Vec<_>>();
        let ids = (0..n)
            .map(|row| -50_000 + row as i64 * 10_000)
            .collect::<Vec<_>>();
        index.add(&vectors, &ids, n);
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        (index, bytes)
    }

    #[test]
    fn ivfrq_streamed_chunks_match_full_layout_and_bound_reads() {
        for bits in [1, 4, 8] {
            let (_, bytes) = stream_fixture(bits, MetricType::L2);
            let mut full = IVFRQIndexReader::open(Cursor::new(bytes.clone())).unwrap();
            let list = full.read_inverted_list(0).unwrap();
            let stats = Arc::new(Mutex::new(ReaderStats::default()));
            let mut streamed = IVFRQIndexReader::open(CountingReader {
                inner: Cursor::new(bytes),
                stats: stats.clone(),
                max_ranges_per_pread: 1,
            })
            .unwrap();
            streamed.ensure_loaded().unwrap();
            *stats.lock().unwrap() = ReaderStats::default();
            let id_window_bytes = streamed.list_id_bytes_lens[0] as usize;
            let block_bytes = (full.quantizer.code_size() + 8 + full.quantizer.factor_fields() * 8)
                * RQ_SCAN_BLOCK_SIZE;
            let chunk_limit = 2 * block_bytes;
            streamed.stream_chunk_bytes = chunk_limit;
            let mut start = 0;
            let mut chunks = 0;
            streamed
                .for_each_streamed_list_chunk(0, |quantizer, chunk| {
                    let end = start + chunk.ids.len();
                    assert_eq!(chunk.ids, list.ids[start..end]);
                    assert_eq!(
                        chunk.blocked_codes(),
                        &list.blocked_codes()
                            [start * quantizer.code_size()..end * quantizer.code_size()]
                    );
                    assert_eq!(
                        chunk.blocked_factors,
                        list.blocked_factors
                            [start * quantizer.factor_fields()..end * quantizer.factor_fields()]
                    );
                    // Includes all retained payloads and the temporary factor decode.
                    let peak = chunk.ids.capacity() * 8
                        + chunk.payload.capacity()
                        + chunk.blocked_factors.capacity() * 4
                        + chunk.ids.len() * quantizer.factor_fields() * 4
                        + id_window_bytes;
                    assert!(peak <= chunk_limit);
                    if end != list.ids.len() {
                        assert_eq!(chunk.ids.len() % RQ_SCAN_BLOCK_SIZE, 0);
                    }
                    start = end;
                    chunks += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(start, list.ids.len());
            assert!(chunks > 1);
            let stats = stats.lock().unwrap();
            assert!(stats.max_request_bytes <= chunk_limit);
            assert!(stats.max_call_bytes <= chunk_limit);
        }
    }

    #[test]
    fn ivfrq_streamed_search_matches_full_for_metrics_filters_and_batches() {
        for bits in [1, 4, 8] {
            for metric in [MetricType::L2, MetricType::Cosine, MetricType::InnerProduct] {
                let (index, bytes) = stream_fixture(bits, metric);
                let queries = (0..index.d * 2)
                    .map(|i| ((i * 7) % 29) as f32 * 0.01)
                    .collect::<Vec<_>>();
                let filter = index.ids[0]
                    .iter()
                    .copied()
                    .filter(|id| id % 30_000 == 0)
                    .collect::<HashSet<_>>();
                for filter in [None, Some(&filter as &dyn RowIdFilter)] {
                    let mut full = IVFRQIndexReader::open(Cursor::new(bytes.clone())).unwrap();
                    let mut streamed = IVFRQIndexReader::open(Cursor::new(bytes.clone())).unwrap();
                    streamed.batch_read_limit = 1;
                    streamed.stream_chunk_bytes =
                        (index.code_size() + 8 + index_factors_fields(bits) * 8)
                            * RQ_SCAN_BLOCK_SIZE;
                    for nq in [1, 2] {
                        let queries = &queries[..index.d * nq];
                        let expected =
                            search_batch_ivfrq_reader_filter(&mut full, queries, nq, 15, 1, filter)
                                .unwrap();
                        let actual = search_batch_ivfrq_reader_filter(
                            &mut streamed,
                            queries,
                            nq,
                            15,
                            1,
                            filter,
                        )
                        .unwrap();
                        assert_eq!(actual, expected, "bits={bits}, metric={metric:?}");
                        let params = VectorRangeSearchParams::new(
                            crate::range::DistanceBand::from_raw(
                                crate::range::Bound::Unbounded,
                                crate::range::Bound::Unbounded,
                                metric,
                            )
                            .unwrap(),
                            1,
                        );
                        let expected = full
                            .range_search_batch_with_filter(queries, nq, params, filter)
                            .unwrap();
                        let actual = streamed
                            .range_search_batch_with_filter(queries, nq, params, filter)
                            .unwrap();
                        for query in 0..nq {
                            assert_eq!(range_pairs(&actual, query), range_pairs(&expected, query));
                        }
                        assert_eq!(
                            actual.call_stats().list_reads(),
                            expected.call_stats().list_reads()
                        );
                        for query in 0..nq {
                            assert_eq!(
                                actual.query(query).stats.rows_scanned(),
                                expected.query(query).stats.rows_scanned()
                            );
                            assert_eq!(
                                actual.query(query).stats.lists_probed(),
                                expected.query(query).stats.lists_probed()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ivfrq_stream_propagates_consumer_and_io_errors() {
        let (_, bytes) = stream_fixture(4, MetricType::L2);
        let mut reader = IVFRQIndexReader::open(Cursor::new(bytes.clone())).unwrap();
        reader.stream_chunk_bytes = 12 * 1024;
        let mut calls = 0;
        let error = reader
            .for_each_streamed_list_chunk(0, |_, _| {
                calls += 1;
                Err(io::Error::other("consumer failed"))
            })
            .unwrap_err();
        assert_eq!(calls, 1);
        assert_eq!(error.to_string(), "consumer failed");
        let mut truncated = bytes;
        truncated.pop();
        let mut reader = IVFRQIndexReader::open(Cursor::new(truncated)).unwrap();
        assert_eq!(
            reader
                .for_each_streamed_list_chunk(0, |_, _| Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[test]
    fn ivfrq_id_stream_carries_deltas_across_windows_and_rejects_corruption() {
        let mut bytes = vec![0; RQ_ID_READ_BYTES - 1];
        bytes.extend_from_slice(&[0x80, 1, 3]);
        let mut stream = RQIdStream::new(0, bytes.len(), -1000);
        let mut reader = Cursor::new(bytes);
        for _ in 0..RQ_ID_READ_BYTES - 1 {
            assert_eq!(stream.next(&mut reader).unwrap(), -1000);
        }
        assert_eq!(stream.next(&mut reader).unwrap(), -872);
        assert_eq!(stream.next(&mut reader).unwrap(), -869);
        stream.finish().unwrap();
        assert_eq!(stream.buffer.capacity(), RQ_ID_READ_BYTES);
        assert!(stream.buffer.len() < stream.buffer.capacity());
        for bytes in [vec![0x80], vec![0xff; 10], vec![1]] {
            let mut stream = RQIdStream::new(0, bytes.len(), i64::MAX);
            assert_eq!(
                stream.next(&mut Cursor::new(bytes)).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
        let mut stream = RQIdStream::new(0, 2, 0);
        stream.next(&mut Cursor::new(vec![0, 0])).unwrap();
        assert!(stream.finish().is_err());
    }

    #[test]
    fn ivfrq_extreme_header_fails_before_rotation_allocation() {
        let (_, bytes) = stream_fixture(4, MetricType::L2);
        let mut header = bytes[..IVF_RQ_HEADER_SIZE].to_vec();
        let d: i32 = 1 << 30;
        header[8..12].copy_from_slice(&d.to_le_bytes());
        header[12..16].copy_from_slice(&d.to_le_bytes());
        header[52..56].copy_from_slice(&(d / 8).to_le_bytes());
        let error = IVFRQIndexReader::open(Cursor::new(header)).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("metadata"));
        let reader =
            IVFRQIndexReader::open(Cursor::new(bytes[..IVF_RQ_HEADER_SIZE].to_vec())).unwrap();
        assert!(
            reader.rotation.is_none(),
            "header open must defer rotation construction"
        );
    }

    #[test]
    fn ivfrq_header_only_large_metadata_probes_end_before_allocation() {
        let (_, bytes) = stream_fixture(4, MetricType::L2);
        let mut header = bytes[..IVF_RQ_HEADER_SIZE].to_vec();
        header[16..20].copy_from_slice(&65536i32.to_le_bytes());
        let stats = Arc::new(Mutex::new(ReaderStats::default()));
        let mut reader = IVFRQIndexReader::open(CountingReader {
            inner: Cursor::new(header),
            stats: stats.clone(),
            max_ranges_per_pread: 1,
        })
        .unwrap();
        assert_eq!(
            reader.ensure_loaded().unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert_eq!(stats.lock().unwrap().calls, 2);
        assert_eq!(stats.lock().unwrap().max_request_bytes, IVF_RQ_HEADER_SIZE);
        assert!(reader.rotation.is_none());
    }

    #[test]
    fn ivfrq_failed_metadata_load_does_not_retain_decoded_arrays_on_retry() {
        let (_, mut bytes) = stream_fixture(4, MetricType::L2);
        bytes[32..40].copy_from_slice(&100i64.to_le_bytes());
        let mut reader = IVFRQIndexReader::open(Cursor::new(bytes)).unwrap();
        for _ in 0..2 {
            let error = reader.ensure_loaded().unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("counts total"));
            assert!(reader.quantizer_centroids.is_empty());
            assert!(reader.quantizer_centroid_norms.is_empty());
            assert!(reader.list_offsets.is_empty());
            assert!(reader.list_counts.is_empty());
            assert!(reader.list_id_bytes_lens.is_empty());
            assert!(reader.rotation.is_none());
        }
    }

    #[test]
    fn ivfrq_high_dimension_streaming_retains_one_complete_block() {
        assert_eq!(
            rq_stream_chunk_rows(32768, 5, MAX_RQ_STREAM_BYTES, 1024).unwrap(),
            RQ_SCAN_BLOCK_SIZE
        );
        assert!(rq_stream_chunk_rows(
            MAX_RQ_BATCH_READ_BYTES / RQ_SCAN_BLOCK_SIZE,
            5,
            MAX_RQ_STREAM_BYTES,
            1024
        )
        .is_err());
        assert!(rq_stream_chunk_rows(usize::MAX, 5, MAX_RQ_STREAM_BYTES, 1024).is_err());
        // This encodable 8-bit shape fits before adding its retained ID window.
        assert!(rq_stream_chunk_rows(2_097_088, 5, MAX_RQ_STREAM_BYTES, 1024).is_err());
        let rows = rq_stream_chunk_rows(64, 5, MAX_RQ_STREAM_BYTES, RQ_ID_READ_BYTES).unwrap();
        assert!(rows * (64 + 8 + 5 * 8) + RQ_ID_READ_BYTES <= MAX_RQ_STREAM_BYTES);
        assert!(
            (rows + RQ_SCAN_BLOCK_SIZE) * (64 + 8 + 5 * 8) + RQ_ID_READ_BYTES > MAX_RQ_STREAM_BYTES
        );
    }

    #[test]
    fn ivfrq_streamed_mixed_lists_and_probe_continuation_match_full_search() {
        let (mut index, _) = range_fixture(3, 67);
        let code_size = index.code_size();
        for (list_id, rows) in [(0, 3), (2, 2)] {
            index.ids[list_id].truncate(rows);
            index.codes[list_id].truncate(rows * code_size);
            index.factors[list_id].truncate(rows);
        }
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        let queries = [vec![0.2; index.d], vec![32.1; index.d]].concat();
        let mut full = IVFRQIndexReader::open(Cursor::new(bytes.clone())).unwrap();
        let mut streamed = IVFRQIndexReader::open(Cursor::new(bytes)).unwrap();
        streamed.batch_read_limit = 512;
        streamed.stream_chunk_bytes = 2560;
        let expected = search_batch_ivfrq_reader(&mut full, &queries, 2, 15, 3).unwrap();
        let actual = search_batch_ivfrq_reader(&mut streamed, &queries, 2, 15, 3).unwrap();
        // Equal-distance rows have no ordering guarantee when list/chunk
        // visitation changes. Compare the selected IDs and exact distances.
        let canonical = |result: &(Vec<i64>, Vec<f32>)| {
            (0..2)
                .map(|query| {
                    let mut pairs = result.0[query * 15..(query + 1) * 15]
                        .iter()
                        .copied()
                        .zip(
                            result.1[query * 15..(query + 1) * 15]
                                .iter()
                                .map(|distance| distance.to_bits()),
                        )
                        .collect::<Vec<_>>();
                    pairs.sort_unstable();
                    pairs
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(canonical(&actual), canonical(&expected));
        let (seed_ids, seed_distances) =
            search_batch_ivfrq_reader(&mut streamed, &queries, 2, 15, 1).unwrap();
        let resumed = search_batch_ivfrq_reader_filter_range(
            &mut streamed,
            &queries,
            2,
            15,
            1,
            3,
            &seed_ids,
            &seed_distances,
            None,
        )
        .unwrap();
        assert_eq!(canonical(&resumed), canonical(&expected));
        let params = all_range_params(3);
        let expected = full.range_search_batch(&queries, 2, params).unwrap();
        let actual = streamed.range_search_batch(&queries, 2, params).unwrap();
        for query in 0..2 {
            assert_eq!(range_pairs(&actual, query), range_pairs(&expected, query));
        }
        assert_eq!(actual.call_stats().list_reads(), 3);
    }

    fn range_fixture(nlist: usize, per_list: usize) -> (IVFRQIndex, Vec<u8>) {
        let dimension = 16;
        let mut index = IVFRQIndex::with_bits(dimension, nlist, 4, MetricType::L2);
        index.set_quantizer_centroids(
            (0..nlist)
                .flat_map(|list| vec![list as f32 * 16.0; dimension])
                .collect(),
        );
        let vectors = (0..nlist * per_list)
            .flat_map(|row| {
                (0..dimension).map(move |dim| {
                    (row / per_list) as f32 * 16.0 + ((row * 13 + dim * 7) % 31) as f32 * 0.01
                })
            })
            .collect::<Vec<_>>();
        let ids = (0..nlist * per_list)
            .map(|row| row as i64)
            .collect::<Vec<_>>();
        index.add(&vectors, &ids, ids.len());
        assert!(index.ids.iter().all(|list| list.len() == per_list));
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        (index, bytes)
    }

    fn all_range_params(nprobe: usize) -> VectorRangeSearchParams {
        use crate::range::{Bound, DistanceBand};
        VectorRangeSearchParams::new(
            DistanceBand::from_raw(Bound::Unbounded, Bound::Unbounded, MetricType::L2).unwrap(),
            nprobe,
        )
    }

    fn range_pairs(result: &RangeSearchResult, query: usize) -> Vec<(i64, u32)> {
        let query = result.query(query);
        let mut pairs = query
            .labels
            .iter()
            .zip(query.raw_distances)
            .map(|(&id, &distance)| (id, distance.to_bits()))
            .collect::<Vec<_>>();
        pairs.sort_unstable();
        pairs
    }

    #[test]
    fn ivfrq_range_batch_preserves_metric_query_terms() {
        use crate::distance::fvec_l2sqr;
        use crate::range::{Bound, DistanceBand};

        for metric in [MetricType::L2, MetricType::Cosine, MetricType::InnerProduct] {
            for bits in [1, 4] {
                let mut index = IVFRQIndex::with_bits(13, 1, bits, metric);
                index.set_quantizer_centroids(vec![0.5; index.d]);
                index.add(&[1.0; 13], &[7], 1);
                index.factors[0][0].coarse = RQCodeFactors {
                    f_add: 0.25,
                    f_rescale: 0.0,
                    f_error: 0.0,
                };
                index.factors[0][0].full = index.factors[0][0].coarse;
                let mut bytes = Vec::new();
                write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
                let mut reader = IVFRQIndexReader::open(Cursor::new(bytes)).unwrap();
                let queries =
                    [vec![0.0; index.d], vec![0.25; index.d], vec![-2.0; index.d]].concat();
                let params = VectorRangeSearchParams::new(
                    DistanceBand::from_raw(Bound::Unbounded, Bound::Unbounded, metric).unwrap(),
                    1,
                );
                let result = reader.range_search_batch(&queries, 3, params).unwrap();
                let processed = prepare_range_queries(&queries, index.d, metric).unwrap();
                for (query_index, query) in processed.chunks_exact(index.d).enumerate() {
                    let distance = fvec_l2sqr(query, index.quantizer_centroids());
                    let g_add = match metric {
                        MetricType::L2 => distance,
                        MetricType::Cosine => 0.5 * distance,
                        MetricType::InnerProduct => {
                            -0.5 * (fvec_norm_l2sqr(query)
                                + fvec_norm_l2sqr(index.quantizer_centroids())
                                - distance)
                        }
                    };
                    assert_eq!(
                        range_pairs(&result, query_index),
                        vec![(7, (0.25 + g_add).to_bits())],
                        "metric={metric:?}, bits={bits}, query={query_index}"
                    );
                    assert_eq!(result.query(query_index).stats.rows_scanned(), 1);
                    assert_eq!(result.query(query_index).stats.rows_committed(), 1);
                }
                assert_eq!(result.call_stats().list_reads(), 1);
            }
        }
    }

    #[test]
    fn ivfrq_range_direct_entry_points_and_empty_band_validation() {
        use crate::range::{Bound, DistanceBand};
        let (index, bytes) = range_fixture(3, 37);
        let stats = Arc::new(Mutex::new(ReaderStats::default()));
        let mut reader = IVFRQIndexReader::open(CountingReader {
            inner: Cursor::new(bytes),
            stats: Arc::clone(&stats),
            max_ranges_per_pread: 0,
        })
        .unwrap();
        let query = vec![0.2; index.d];
        let queries = query.repeat(2);
        let mut filter = RoaringTreemap::new();
        filter.insert(1);
        filter.insert(50);
        let mut filter_bytes = Vec::new();
        filter.serialize_into(&mut filter_bytes).unwrap();
        let empty = VectorRangeSearchParams::new(
            DistanceBand::from_raw(Bound::Finite(1.0), Bound::Finite(1.0), MetricType::L2).unwrap(),
            3,
        );
        let calls = stats.lock().unwrap().calls;
        for result in [
            reader.range_search(&query, empty).unwrap(),
            reader
                .range_search_with_roaring_filter(&query, empty, &filter_bytes)
                .unwrap(),
            reader.range_search_batch(&queries, 2, empty).unwrap(),
            reader
                .range_search_batch_with_roaring_filter(&queries, 2, empty, &filter_bytes)
                .unwrap(),
        ] {
            assert!(result.labels().is_empty());
            assert_eq!(result.lims().len(), result.query_count() + 1);
            assert_eq!(result.call_stats().list_reads(), 0);
            assert_eq!(result.query(0).stats.lists_probed(), 0);
        }
        for params in [empty, all_range_params(3)] {
            for query in [
                vec![0.0; index.d - 1],
                vec![f32::NAN; index.d],
                vec![f32::INFINITY; index.d],
                vec![f32::NEG_INFINITY; index.d],
            ] {
                assert_eq!(
                    reader.range_search(&query, params).unwrap_err().kind(),
                    io::ErrorKind::InvalidInput
                );
                assert_eq!(
                    reader
                        .range_search_batch(&query, 1, params)
                        .unwrap_err()
                        .kind(),
                    io::ErrorKind::InvalidInput
                );
            }
            assert_eq!(
                reader
                    .range_search_with_roaring_filter(&query, params, &[255])
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(
                reader
                    .range_search_batch_with_roaring_filter(&queries, 2, params, &[255])
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(
                reader
                    .range_search_batch(&[], 0, params)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(
                reader
                    .range_search_batch(&[], usize::MAX, params)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(
                reader
                    .range_search_batch(&query, 2, params)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            reader
                .range_search(&query, all_range_params(0))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        let wrong_metric = VectorRangeSearchParams::new(
            DistanceBand::from_raw(Bound::Unbounded, Bound::Unbounded, MetricType::Cosine).unwrap(),
            3,
        );
        assert_eq!(
            reader
                .range_search(&query, wrong_metric)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(stats.lock().unwrap().calls, calls);
        let params = all_range_params(99);
        let single = reader.range_search(&query, params).unwrap();
        let batch = reader.range_search_batch(&queries, 2, params).unwrap();
        let filtered = reader
            .range_search_with_roaring_filter(&query, params, &filter_bytes)
            .unwrap();
        let filtered_batch = reader
            .range_search_batch_with_roaring_filter(&queries, 2, params, &filter_bytes)
            .unwrap();
        assert_eq!(single.labels().len(), 111);
        assert_eq!(filtered.labels().len(), 2);
        for query_index in 0..2 {
            assert_eq!(range_pairs(&single, 0), range_pairs(&batch, query_index));
            assert_eq!(
                range_pairs(&filtered, 0),
                range_pairs(&filtered_batch, query_index)
            );
        }
    }

    #[test]
    fn ivfrq_range_counts_empty_lists_and_honors_read_capabilities() {
        let (mut index, _) = range_fixture(5, 37);
        index.ids[2].clear();
        index.codes[2].clear();
        index.factors[2].clear();
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        for (max_ranges, expected_calls) in [(0, 1), (1, 4), (2, 2)] {
            let stats = Arc::new(Mutex::new(ReaderStats::default()));
            let mut reader = IVFRQIndexReader::open(CountingReader {
                inner: Cursor::new(bytes.clone()),
                stats: Arc::clone(&stats),
                max_ranges_per_pread: max_ranges,
            })
            .unwrap();
            reader.ensure_loaded().unwrap();
            *stats.lock().unwrap() = ReaderStats::default();
            let result = reader
                .range_search_batch(&vec![0.2; index.d * 3], 3, all_range_params(5))
                .unwrap();
            assert_eq!(stats.lock().unwrap().calls, expected_calls);
            assert_eq!(
                stats.lock().unwrap().max_ranges_per_batch,
                if max_ranges == 0 { 4 } else { max_ranges }
            );
            assert_eq!(result.call_stats().list_reads(), 4);
            for query in 0..3 {
                assert_eq!(result.query(query).stats.lists_probed(), 5);
                assert_eq!(result.query(query).stats.rows_scanned(), 4 * 37);
                assert_eq!(result.query(query).stats.rows_committed(), 4 * 37);
            }
        }
    }

    struct RendezvousFilter {
        workers: AtomicU64,
        parallel: bool,
        gate: Mutex<()>,
        ready: std::sync::Condvar,
    }

    impl RowIdFilter for RendezvousFilter {
        fn contains(&self, _id: i64) -> bool {
            let worker = rayon::current_thread_index().expect("scan runs inside the pool");
            let mask = 1u64 << worker;
            let previous = self.workers.fetch_or(mask, Ordering::Relaxed);
            if self.parallel && previous & mask == 0 {
                let guard = self.gate.lock().unwrap();
                self.ready.notify_all();
                let (_guard, timeout) = self
                    .ready
                    .wait_timeout_while(guard, std::time::Duration::from_secs(10), |_| {
                        self.workers.load(Ordering::Relaxed).count_ones() < 2
                    })
                    .unwrap();
                assert!(
                    !timeout.timed_out(),
                    "a second scan worker must reach the filter"
                );
            }
            true
        }
    }

    #[test]
    fn ivfrq_range_parallel_single_and_batch_match_one_worker() {
        for (nlist, nq) in [(8, 1), (8, 3), (1, 8)] {
            let (index, bytes) = range_fixture(nlist, 1057);
            let queries = (0..nq)
                .flat_map(|query| vec![query as f32 * 0.1; index.d])
                .collect::<Vec<_>>();
            let mut expected = None;
            for workers in [1, 4] {
                let stats = Arc::new(Mutex::new(ReaderStats::default()));
                let mut reader = IVFRQIndexReader::open(CountingReader {
                    inner: Cursor::new(bytes.clone()),
                    stats: Arc::clone(&stats),
                    max_ranges_per_pread: 0,
                })
                .unwrap();
                reader.ensure_loaded().unwrap();
                *stats.lock().unwrap() = ReaderStats::default();
                let filter = RendezvousFilter {
                    workers: AtomicU64::new(0),
                    parallel: workers > 1,
                    gate: Mutex::new(()),
                    ready: std::sync::Condvar::new(),
                };
                let result = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| {
                        reader
                            .range_search_batch_with_filter(
                                &queries,
                                nq,
                                all_range_params(nlist),
                                Some(&filter),
                            )
                            .unwrap()
                    });
                let pairs = (0..nq)
                    .map(|query| range_pairs(&result, query))
                    .collect::<Vec<_>>();
                if let Some(expected) = &expected {
                    assert_eq!(&pairs, expected);
                    assert!(filter.workers.load(Ordering::Relaxed).count_ones() > 1);
                } else {
                    expected = Some(pairs);
                }
                assert_eq!(stats.lock().unwrap().calls, 1);
                assert_eq!(result.call_stats().list_reads(), nlist);
                for query in 0..nq {
                    assert_eq!(result.query(query).stats.rows_scanned(), nlist * 1057);
                    assert_eq!(result.query(query).stats.rows_committed(), nlist * 1057);
                    assert_eq!(result.query(query).stats.early_abandoned(), 0);
                }
                assert_eq!(reader.last_search_stats(), IVFRQSearchStats::default());
            }
        }
    }

    #[test]
    fn ivfrq_four_bit_roundtrip_uses_blocked_layout() {
        let d = 13;
        let nlist = 4;
        let n = 128;
        let data: Vec<f32> = (0..n)
            .flat_map(|i| {
                let cluster = (i % nlist) as f32 * 50.0;
                (0..d).map(move |dim| cluster + i as f32 * 0.01 + dim as f32)
            })
            .collect();
        let ids: Vec<i64> = (1000..1000 + n as i64).collect();
        let mut index = IVFRQIndex::with_bits(d, nlist, 4, MetricType::L2);
        index.train(&data, n);
        index.add(&data, &ids, n);

        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        let mut reader = IVFRQIndexReader::open(Cursor::new(bytes)).unwrap();
        let (labels, distances) = reader.search(&data[37 * d..38 * d], 5, nlist).unwrap();

        assert_eq!(reader.num_bits, 4);
        assert_eq!(reader.padded_d, 64);
        assert_eq!(labels[0], ids[37]);
        assert!(distances[0].abs() <= 1e-3);
    }

    #[test]
    fn ivfrq_batch_reader_submits_multiple_lists_together() {
        let d = 64;
        let nlist = 3;
        let data: Vec<f32> = (0..96)
            .flat_map(|i| {
                let cluster = (i % nlist) as f32 * 100.0;
                (0..d).map(move |dim| cluster + dim as f32 * 0.01)
            })
            .collect();
        let ids: Vec<i64> = (0..96).collect();
        let mut index = IVFRQIndex::with_bits(d, nlist, 4, MetricType::L2);
        index.train(&data, 96);
        index.add(&data, &ids, 96);
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();

        let stats = Arc::new(Mutex::new(ReaderStats::default()));
        let stream = CountingReader {
            inner: Cursor::new(bytes),
            stats: Arc::clone(&stats),
            max_ranges_per_pread: 0,
        };
        let mut reader = IVFRQIndexReader::open(stream).unwrap();
        search_batch_ivfrq_reader(&mut reader, &data[..d], 1, 1, nlist).unwrap();

        assert_eq!(stats.lock().unwrap().max_ranges_per_batch, nlist);
    }

    #[test]
    fn ivfrq_unfiltered_scan_matches_all_rows_filter() {
        let d = FASTSCAN_MIN_PADDED_DIMENSION;
        let nlist = 4;
        let n = 256;
        let nq = 8;
        let data = (0..n)
            .flat_map(|row| {
                let cluster = (row % nlist) as f32 * 40.0;
                (0..d).map(move |dimension| cluster + row as f32 * 0.003 + dimension as f32 * 0.01)
            })
            .collect::<Vec<_>>();
        let ids = (0..n as i64).collect::<Vec<_>>();
        let mut index = IVFRQIndex::with_bits(d, nlist, 4, MetricType::L2);
        index.train(&data, n);
        index.add(&data, &ids, n);
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();

        let mut unfiltered_reader = IVFRQIndexReader::open(Cursor::new(bytes.clone())).unwrap();
        let unfiltered =
            search_batch_ivfrq_reader(&mut unfiltered_reader, &data[..nq * d], nq, 10, nlist)
                .unwrap();
        let all_rows = ids.iter().copied().collect::<HashSet<_>>();
        let mut filtered_reader = IVFRQIndexReader::open(Cursor::new(bytes)).unwrap();
        let filtered = search_batch_ivfrq_reader_filter(
            &mut filtered_reader,
            &data[..nq * d],
            nq,
            10,
            nlist,
            Some(&all_rows),
        )
        .unwrap();

        assert_eq!(unfiltered, filtered);
        assert!(unfiltered_reader.last_search_stats().fastscan_blocks > 0);
        assert!(filtered_reader.last_search_stats().fastscan_blocks > 0);
    }

    #[test]
    fn ivfrq_search_stats_report_two_stage_filtering_work() {
        let d = FASTSCAN_MIN_PADDED_DIMENSION;
        let nlist = 4;
        let n = 256;
        let nq = 8;
        let data = (0..n)
            .flat_map(|row| {
                let cluster = (row % nlist) as f32 * 40.0;
                (0..d).map(move |dimension| cluster + row as f32 * 0.003 + dimension as f32 * 0.01)
            })
            .collect::<Vec<_>>();
        let ids = (0..n as i64).collect::<Vec<_>>();
        let mut index = IVFRQIndex::with_bits(d, nlist, 4, MetricType::L2);
        index.train(&data, n);
        index.add(&data, &ids, n);
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();

        let mut reader = IVFRQIndexReader::open(Cursor::new(bytes)).unwrap();
        search_batch_ivfrq_reader(&mut reader, &data[..nq * d], nq, 10, nlist).unwrap();

        let stats = reader.last_search_stats();
        assert_eq!(stats.query_count, nq);
        assert_eq!(stats.scanned_vectors, nq * n);
        assert_eq!(stats.eligible_vectors, nq * n);
        assert_eq!(stats.coarse_distance_evaluations, nq * n);
        assert!(stats.refined_vectors > 0);
        assert!(stats.refined_vectors <= stats.eligible_vectors);
        assert!(stats.final_distance_evaluations > 0);
        assert!(stats.final_distance_evaluations <= stats.refined_vectors);
        assert!(
            stats.extra_plane_byte_lookups
                >= stats.final_distance_evaluations * (index.bits - 1) * index.plane_size()
        );
        assert!(
            stats.extra_plane_byte_lookups
                < (stats.refined_vectors + stats.refined_coarse_byte_lookups / index.plane_size())
                    * (index.bits - 1)
                    * index.plane_size()
        );
        assert!(stats.heap_admissions > 0);
        assert!(stats.fastscan_blocks > 0);
        assert!(stats.refined_coarse_byte_lookups > 0);
        assert_eq!(
            stats.refined_coarse_byte_lookups,
            stats.final_distance_evaluations * index.plane_size()
        );
    }

    #[test]
    fn ivfrq_full_plane_fastscan_matches_scalar_scoring_for_metrics_and_widths() {
        let d = 960;
        let n = 259; // Include a partial final block.
        let nq = 4;
        let mut state = 42u64;
        let mut value = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let data = (0..n * d).map(|_| value()).collect::<Vec<_>>();
        let queries = (0..nq * d).map(|_| value()).collect::<Vec<_>>();
        let ids = (0..n as i64).collect::<Vec<_>>();
        let all_rows = ids.iter().copied().collect::<HashSet<_>>();
        for metric in [MetricType::L2, MetricType::Cosine, MetricType::InnerProduct] {
            for bits in [2, 4, 8] {
                let mut index = IVFRQIndex::with_bits(d, 1, bits, metric);
                index.set_quantizer_centroids(vec![0.0; d]);
                index.add(&data, &ids, n);
                let mut bytes = Vec::new();
                write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
                let mut fast = IVFRQIndexReader::open(Cursor::new(bytes.clone())).unwrap();
                let mut scalar = IVFRQIndexReader::open(Cursor::new(bytes)).unwrap();
                let list = fast.read_inverted_list(0).unwrap();
                let processed = preprocess_vectors(&queries, nq, d, metric);
                for query in processed.chunks_exact(d) {
                    let mut rotated = vec![0.0; d];
                    fast.rotation
                        .as_ref()
                        .unwrap()
                        .rotate(query, &mut rotated, &mut vec![0.0; d]);
                    let context = fast.quantizer.prepare_query(rotated);
                    let terms = fast.quantizer.query_terms(&context, &vec![0.0; d], metric);
                    for stride in [1, 2, 16] {
                        let filter = ids
                            .iter()
                            .copied()
                            .filter(|id| id % stride == 0)
                            .collect::<HashSet<_>>();
                        let mut oracle = TopKHeap::new(10);
                        // The range scan evaluates every allowed full estimate
                        // without either FastScan or coarse-bound pruning.
                        scan_range_blocked_list(
                            &list,
                            &fast.quantizer,
                            &context,
                            terms,
                            Some(&filter),
                            &mut oracle,
                        )
                        .unwrap();
                        let mut actual = TopKHeap::new(10);
                        scan_blocked_list(
                            &list,
                            &fast.quantizer,
                            &context,
                            terms,
                            Some(&filter),
                            &mut actual,
                            &mut IVFRQSearchStats::default(),
                            usize::MAX,
                        );
                        assert_eq!(
                            actual.into_sorted(),
                            oracle.into_sorted(),
                            "exhaustive oracle: metric={metric:?}, bits={bits}, stride={stride}"
                        );
                    }
                }
                for k in [1, 10, 64] {
                    let expected = search_batch_ivfrq_reader_filter(
                        &mut scalar,
                        &queries,
                        nq,
                        k,
                        1,
                        Some(&all_rows),
                    )
                    .unwrap();
                    let actual = search_batch_ivfrq_reader(&mut fast, &queries, nq, k, 1).unwrap();
                    assert_eq!(actual, expected, "metric={metric:?}, bits={bits}, k={k}");
                }
            }
        }
    }

    #[test]
    fn ivfrq_resident_metadata_load_uses_one_read_round() {
        let d = 64;
        let nlist = 8;
        let data = (0..256)
            .flat_map(|i| {
                let cluster = (i % nlist) as f32 * 100.0;
                (0..d).map(move |dim| cluster + dim as f32 * 0.01)
            })
            .collect::<Vec<_>>();
        let ids = (0..256).collect::<Vec<i64>>();
        let mut index = IVFRQIndex::with_bits(d, nlist, 4, MetricType::L2);
        index.train(&data, 256);
        index.add(&data, &ids, 256);
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();

        let stats = Arc::new(Mutex::new(ReaderStats::default()));
        let stream = CountingReader {
            inner: Cursor::new(bytes),
            stats: Arc::clone(&stats),
            max_ranges_per_pread: 0,
        };
        let mut reader = IVFRQIndexReader::open(stream).unwrap();
        *stats.lock().unwrap() = ReaderStats::default();
        reader.ensure_loaded().unwrap();

        assert_eq!(stats.lock().unwrap().calls, 1);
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

    #[test]
    fn ivfrq_streamed_batches_scan_shared_chunks_on_multiple_workers() {
        let (index, bytes) = stream_fixture(4, MetricType::L2);
        let nq = 16;
        let queries = vec![0.2; index.d * nq];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut full = IVFRQIndexReader::open(Cursor::new(bytes.clone())).unwrap();
        let mut streamed = IVFRQIndexReader::open(Cursor::new(bytes)).unwrap();
        streamed.batch_read_limit = 1;
        streamed.stream_chunk_bytes =
            (index.code_size() + 8 + index_factors_fields(4) * 8) * RQ_SCAN_BLOCK_SIZE;
        let filter = RendezvousFilter {
            workers: AtomicU64::new(0),
            parallel: true,
            gate: Mutex::new(()),
            ready: std::sync::Condvar::new(),
        };
        let expected = pool
            .install(|| search_batch_ivfrq_reader(&mut full, &queries, nq, 15, 1))
            .unwrap();
        let actual = pool
            .install(|| {
                search_batch_ivfrq_reader_filter(&mut streamed, &queries, nq, 15, 1, Some(&filter))
            })
            .unwrap();
        assert_eq!(actual, expected);
        assert!(
            filter.workers.load(Ordering::Relaxed).count_ones() > 1,
            "streamed top-K queries should share a chunk across Rayon workers"
        );

        filter.workers.store(0, Ordering::Relaxed);
        let params = all_range_params(1);
        let expected = pool
            .install(|| full.range_search_batch(&queries, nq, params))
            .unwrap();
        let actual = pool
            .install(|| {
                streamed.range_search_batch_with_filter(&queries, nq, params, Some(&filter))
            })
            .unwrap();
        for query in 0..nq {
            assert_eq!(range_pairs(&actual, query), range_pairs(&expected, query));
        }
        assert_eq!(actual.call_stats().list_reads(), 1);
        assert!(
            filter.workers.load(Ordering::Relaxed).count_ones() > 1,
            "streamed range queries should share a chunk across Rayon workers"
        );
    }

    #[test]
    fn ivfrq_batch_scans_queries_in_parallel_without_duplicate_reads() {
        let d = 64;
        let nlist = 8;
        let nq = 64;
        let n = 4096;
        let data: Vec<f32> = (0..n)
            .flat_map(|i| {
                let cluster = (i % nlist) as f32 * 50.0;
                (0..d).map(move |dim| cluster + i as f32 * 0.001 + dim as f32 * 0.01)
            })
            .collect();
        let ids = (0..n as i64).collect::<Vec<_>>();
        let mut index = IVFRQIndex::with_bits(d, nlist, 4, MetricType::L2);
        index.train(&data, n);
        index.add(&data, &ids, n);
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();

        let stats = Arc::new(Mutex::new(ReaderStats::default()));
        let stream = CountingReader {
            inner: Cursor::new(bytes),
            stats: Arc::clone(&stats),
            max_ranges_per_pread: 0,
        };
        let mut reader = IVFRQIndexReader::open(stream).unwrap();
        let queries = data[..nq * d].to_vec();
        let filter = ThreadTrackingFilter {
            workers: AtomicU64::new(0),
        };
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                search_batch_ivfrq_reader_filter(
                    &mut reader,
                    &queries,
                    nq,
                    10,
                    nlist,
                    Some(&filter),
                )
                .unwrap();
            });

        assert!(
            filter.workers.load(Ordering::Relaxed).count_ones() > 1,
            "batch scan should use more than one Rayon worker"
        );
        assert_eq!(stats.lock().unwrap().max_ranges_per_batch, nlist);
    }

    #[test]
    fn ivfrq_seeded_parallel_single_query_matches_sequential_index() {
        let d = 16;
        let nlist = 8;
        let n = 9_216;
        let k = 10;
        let data = (0..n)
            .flat_map(|row| {
                let cluster = (row % nlist) as f32 * 50.0;
                (0..d).map(move |dimension| cluster + row as f32 * 0.0007 + dimension as f32 * 0.01)
            })
            .collect::<Vec<_>>();
        let ids = (0..n as i64).collect::<Vec<_>>();
        let mut index = IVFRQIndex::with_bits(d, nlist, 4, MetricType::L2);
        index.train(&data, n);
        index.add(&data, &ids, n);

        let query = &data[137 * d..138 * d];
        let mut expected_ids = vec![-1; k];
        let mut expected_distances = vec![f32::MAX; k];
        index.search(
            query,
            1,
            k,
            nlist,
            &mut expected_distances,
            &mut expected_ids,
        );

        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        let mut reader = IVFRQIndexReader::open(Cursor::new(bytes)).unwrap();
        let (actual_ids, actual_distances) = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| reader.search(query, k, nlist).unwrap());

        assert_eq!(actual_ids, expected_ids);
        for (actual, expected) in actual_distances.iter().zip(expected_distances) {
            assert!((actual - expected).abs() <= 1e-3);
        }
        let stats = reader.last_search_stats();
        assert_eq!(stats.seeded_lists, 1);
        assert_eq!(stats.parallel_list_tasks, nlist);
        assert_eq!(
            stats.scanned_vectors,
            n + PARALLEL_RQ_SEED_VECTORS,
            "the seed prefix is intentionally rescanned by its parallel list task"
        );
    }

    #[test]
    fn ivfrq_batch_respects_reader_range_capability() {
        let d = 64;
        let nlist = 5;
        let data = (0..160)
            .flat_map(|i| {
                let cluster = (i % nlist) as f32 * 100.0;
                (0..d).map(move |dim| cluster + dim as f32 * 0.01)
            })
            .collect::<Vec<_>>();
        let ids = (0..160).collect::<Vec<i64>>();
        let mut index = IVFRQIndex::with_bits(d, nlist, 4, MetricType::L2);
        index.train(&data, 160);
        index.add(&data, &ids, 160);
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();

        let stats = Arc::new(Mutex::new(ReaderStats::default()));
        let stream = CountingReader {
            inner: Cursor::new(bytes),
            stats: Arc::clone(&stats),
            max_ranges_per_pread: 2,
        };
        let mut reader = IVFRQIndexReader::open(stream).unwrap();
        reader.search(&data[..d], 1, nlist).unwrap();

        assert_eq!(stats.lock().unwrap().max_ranges_per_batch, 2);
    }

    #[test]
    fn ivfrq_header_rejects_the_unreleased_one_bit_layout() {
        let mut old_header = vec![0u8; IVF_RQ_HEADER_SIZE];
        old_header[0..4].copy_from_slice(&IVF_RQ_MAGIC.to_le_bytes());
        old_header[4..8].copy_from_slice(&IVF_RQ_VERSION.to_le_bytes());
        old_header[8..12].copy_from_slice(&8i32.to_le_bytes());
        old_header[12..16].copy_from_slice(&1i32.to_le_bytes());

        let error = match IVFRQIndexReader::open(Cursor::new(old_header)) {
            Ok(_) => panic!("old IVF-RQ layout must be rejected"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("padded_dimension"));
    }

    #[test]
    fn ivfrq_header_records_data_bits_and_new_layout() {
        let d = 64;
        let data = vec![0.0; d * 2];
        let mut index = IVFRQIndex::with_bits(d, 1, 5, MetricType::L2);
        index.train(&data, 2);
        index.add(&data, &[7, 9], 2);
        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();

        assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 5);
        assert_eq!(
            u32::from_le_bytes(bytes[56..60].try_into().unwrap()),
            IVF_RQ_ROTATION_TYPE_BLOCK_FHT
        );
        assert_eq!(
            u32::from_le_bytes(bytes[60..64].try_into().unwrap()),
            IVF_RQ_FACTOR_LAYOUT_COMPACT_V1
        );
    }

    #[test]
    fn ivfrq_four_bit_storage_omits_the_unused_full_error_factor() {
        let d = 64;
        let count = 32;
        let data = (0..count * d)
            .map(|offset| ((offset * 17) % 101) as f32)
            .collect::<Vec<_>>();
        let ids = (0..count as i64).collect::<Vec<_>>();
        let mut index = IVFRQIndex::with_bits(d, 1, 4, MetricType::L2);
        index.train(&data, count);
        index.add(&data, &ids, count);

        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();

        let offset_entry = IVF_RQ_HEADER_SIZE + d * size_of::<f32>();
        let list_offset =
            i64::from_le_bytes(bytes[offset_entry..offset_entry + 8].try_into().unwrap()) as usize;
        let id_bytes = i32::from_le_bytes(
            bytes[offset_entry + 12..offset_entry + 16]
                .try_into()
                .unwrap(),
        ) as usize;
        let expected_factor_bytes = count * 5 * size_of::<f32>();
        let expected_list_bytes = 16 + id_bytes + count * index.code_size() + expected_factor_bytes;

        assert_eq!(bytes.len() - list_offset, expected_list_bytes);
    }

    #[test]
    fn ivfrq_one_bit_storage_omits_the_unused_coarse_error_factor() {
        let d = 64;
        let count = 32;
        let data = (0..count * d)
            .map(|offset| ((offset * 19) % 103) as f32)
            .collect::<Vec<_>>();
        let ids = (0..count as i64).collect::<Vec<_>>();
        let mut index = IVFRQIndex::with_bits(d, 1, 1, MetricType::L2);
        index.train(&data, count);
        index.add(&data, &ids, count);

        let mut bytes = Vec::new();
        write_ivfrq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();

        let offset_entry = IVF_RQ_HEADER_SIZE + d * size_of::<f32>();
        let list_offset =
            i64::from_le_bytes(bytes[offset_entry..offset_entry + 8].try_into().unwrap()) as usize;
        let id_bytes = i32::from_le_bytes(
            bytes[offset_entry + 12..offset_entry + 16]
                .try_into()
                .unwrap(),
        ) as usize;
        let expected_factor_bytes = count * 2 * size_of::<f32>();
        let expected_list_bytes = 16 + id_bytes + count * index.code_size() + expected_factor_bytes;

        assert_eq!(bytes.len() - list_offset, expected_list_bytes);
    }
}
