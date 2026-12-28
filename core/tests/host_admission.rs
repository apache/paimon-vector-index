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

//! Measure resident allocations after searches and check optional PQ admission.
//! Keep this in a separate test binary so global allocation observations are isolated.

use paimon_vindex_core::diskann::{DiskAnnBuildParams, DiskAnnIndex};
use paimon_vindex_core::diskann_io::write_diskann_index;
use paimon_vindex_core::distance::MetricType;
use paimon_vindex_core::index::{VectorIndexReader, VectorIndexReaderOptions, VectorSearchParams};
use paimon_vindex_core::io::{write_index, PosWriter, ReadRequest, SeekRead, SeekReadCapabilities};
use paimon_vindex_core::ivfpq::IVFPQIndex;
use paimon_vindex_core::memory::MemoryAllocator;
use std::alloc::{GlobalAlloc, Layout, System};
use std::io;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

static LIVE_RUST_BYTES: AtomicUsize = AtomicUsize::new(0);
static MAX_RUST_ALLOCATION: AtomicUsize = AtomicUsize::new(0);
struct ObservedAllocator;
unsafe impl GlobalAlloc for ObservedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MAX_RUST_ALLOCATION.fetch_max(layout.size(), Ordering::SeqCst);
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            LIVE_RUST_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        MAX_RUST_ALLOCATION.fetch_max(layout.size(), Ordering::SeqCst);
        let ptr = System.alloc_zeroed(layout);
        if !ptr.is_null() {
            LIVE_RUST_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        MAX_RUST_ALLOCATION.fetch_max(size, Ordering::SeqCst);
        let new_ptr = System.realloc(ptr, layout, size);
        if !new_ptr.is_null() {
            LIVE_RUST_BYTES.fetch_add(size, Ordering::Relaxed);
            LIVE_RUST_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        }
        new_ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_RUST_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        System.dealloc(ptr, layout)
    }
}
#[global_allocator]
static GLOBAL: ObservedAllocator = ObservedAllocator;

const TABLE_BYTES: usize = 4096 * 256 * 4;
#[derive(Default)]
struct HostAllocator {
    reject_ids: bool,
    reject_table: bool,
    table_requests: AtomicUsize,
    table_pointer: AtomicUsize,
    live: AtomicUsize,
}
unsafe impl MemoryAllocator for HostAllocator {
    fn allocate(&self, size: usize, alignment: usize) -> Option<NonNull<u8>> {
        if self.reject_ids && size == (1024 + 2) * 8 {
            return None;
        }
        if size == TABLE_BYTES {
            self.table_requests.fetch_add(1, Ordering::SeqCst);
            if self.reject_table {
                return None;
            }
        }
        // Host allocations are intentionally outside the observed Rust allocator.
        let ptr = NonNull::new(unsafe {
            System.alloc(Layout::from_size_align(size, alignment).unwrap())
        })?;
        if size == TABLE_BYTES {
            self.table_pointer
                .store(ptr.as_ptr() as usize, Ordering::SeqCst);
        }
        self.live.fetch_add(size, Ordering::SeqCst);
        Some(ptr)
    }
    unsafe fn deallocate(&self, ptr: NonNull<u8>, size: usize, alignment: usize) {
        self.live.fetch_sub(size, Ordering::SeqCst);
        System.dealloc(
            ptr.as_ptr(),
            Layout::from_size_align(size, alignment).unwrap(),
        );
    }
}

#[derive(Clone)]
struct Input(Arc<Vec<u8>>);
impl SeekRead for Input {
    fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()> {
        for range in ranges {
            let start = range.pos as usize;
            let bytes = self
                .0
                .get(start..start + range.buf.len())
                .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
            range.buf.copy_from_slice(bytes);
        }
        Ok(())
    }
    fn try_clone_reader(&self) -> io::Result<Option<Self>> {
        Ok(Some(self.clone()))
    }

    fn read_capabilities(&self) -> SeekReadCapabilities {
        SeekReadCapabilities {
            estimated_random_read_latency_nanos: 100,
            ..Default::default()
        }
    }
}

// Keep allocation measurements serial in this isolated test binary.
#[test]
fn retained_reader_allocations() {
    pq_table_is_built_only_in_admitted_host_storage();
    pq_transpose_uses_the_host();
    pq_ids_follow_the_last_searcher();
    small_list_budgets_include_backing_arcs();
    diskann_evicts_host_pages_after_row_id_lookup();
}

fn diskann_evicts_host_pages_after_row_id_lookup() {
    const DIMENSION: usize = 128;
    const ROWS: usize = 8192;
    const BUDGET: usize = 704_512;
    let mut seed = 1_u64;
    let vectors = (0..ROWS * DIMENSION)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 40) as f32 / 16777216.0
        })
        .collect::<Vec<_>>();
    let mut index = DiskAnnIndex::new(
        DIMENSION,
        MetricType::L2,
        16,
        DiskAnnBuildParams {
            max_degree: 8,
            build_search_list_size: 16,
            ..Default::default()
        },
    );
    index.train(&vectors, ROWS).unwrap();
    index.add(&vectors, &(0..ROWS as i64).collect::<Vec<_>>());
    let mut bytes = Vec::new();
    write_diskann_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
    let input = Input(Arc::new(bytes));
    let params = VectorSearchParams::with_l_search(1, 8);

    for query_count in [1, 2] {
        let allocator = Arc::new(HostAllocator::default());
        let mut reader = VectorIndexReader::open_with_options(
            input.clone(),
            VectorIndexReaderOptions::new(BUDGET),
        )
        .unwrap();
        reader.set_memory_allocator(allocator.clone()).unwrap();
        reader.optimize_for_search().unwrap();
        let raw_before_lookup = reader.read_plan().unwrap().raw_vector_cache_bytes;
        let mut search = |row: usize| {
            let mut filter = Vec::new();
            roaring::RoaringTreemap::from_iter([row as u64])
                .serialize_into(&mut filter)
                .unwrap();
            let start = row * DIMENSION;
            let query = &vectors[start..start + DIMENSION];
            let (ids, _) = if query_count == 1 {
                reader.search_with_roaring_filter(query, params, &filter)
            } else {
                reader.search_batch_with_roaring_filter(
                    &query.repeat(query_count),
                    query_count,
                    params,
                    &filter,
                )
            }
            .unwrap();
            assert_eq!(ids, vec![row as i64; query_count]);
            let live = allocator.live.load(Ordering::SeqCst);
            assert!(live <= BUDGET, "retained {live} host bytes after rerank");
            reader.search_stats().read_calls
        };
        for i in 0..31 {
            search(i * 97);
        }
        assert_eq!(search(30 * 97), 0, "reuse the most recent cached window");
        assert!(
            search(0) > 0,
            "reload the window evicted from the shared cache"
        );
        assert!(reader.read_plan().unwrap().raw_vector_cache_bytes < raw_before_lookup);
        drop(reader);
        assert_eq!(allocator.live.load(Ordering::SeqCst), 0);
    }
}

fn pq_table_is_built_only_in_admitted_host_storage() {
    let mut index = IVFPQIndex::new(4, 4096, 1, MetricType::L2, false);
    index.set_quantizer_centroids(vec![2.0; 4096 * 4]);
    index.pq.set_centroids(vec![1.0; 256 * 4]);
    index.ids[0] = vec![1];
    index.codes[0] = vec![0];
    let mut bytes = Vec::new();
    write_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
    let input = Input(Arc::new(bytes));
    let params = VectorSearchParams::new(1, 4096);
    let query = [3.0; 4];
    let expected = VectorIndexReader::open(input.clone())
        .unwrap()
        .search(&query, params)
        .unwrap();
    for reject_table in [true, false] {
        let allocator = Arc::new(HostAllocator {
            reject_ids: false,
            reject_table,
            table_requests: AtomicUsize::new(0),
            table_pointer: AtomicUsize::new(0),
            live: AtomicUsize::new(0),
        });
        let mut reader = VectorIndexReader::open(input.clone()).unwrap();
        reader.set_memory_allocator(allocator.clone()).unwrap();
        MAX_RUST_ALLOCATION.store(0, Ordering::SeqCst);
        let prepared = reader.optimize_for_search();
        if reject_table {
            assert_eq!(prepared.unwrap_err().kind(), io::ErrorKind::OutOfMemory);
        } else {
            prepared.unwrap();
        }
        assert!(
            MAX_RUST_ALLOCATION.load(Ordering::SeqCst) < TABLE_BYTES,
            "a complete PQ table was allocated outside the host allocator"
        );
        assert_eq!(allocator.table_requests.load(Ordering::SeqCst), 1);
        let VectorIndexReader::IvfPq(pq) = &reader else {
            unreachable!()
        };
        if reject_table {
            assert!(pq.precomputed_table().is_empty());
        } else {
            assert_eq!(
                pq.precomputed_table().as_ptr() as usize,
                allocator.table_pointer.load(Ordering::SeqCst)
            );
            assert!(pq.precomputed_table().iter().all(|&value| value == 20.0));
        }
        assert_eq!(reader.search(&query, params).unwrap(), expected);
        assert!(allocator.live.load(Ordering::SeqCst) > 0);
        drop(reader);
        assert_eq!(allocator.live.load(Ordering::SeqCst), 0);
    }
}

fn pq_transpose_uses_the_host() {
    let mut index = IVFPQIndex::new(8, 1, 2, MetricType::L2, false);
    index.by_residual = false;
    index.set_quantizer_centroids(vec![0.0; 8]);
    index.pq.set_centroids(vec![1.0; 8 * 256]);
    index.ids[0] = vec![42];
    index.codes[0] = vec![0, 0];
    let mut bytes = Vec::new();
    write_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
    let allocator = Arc::new(HostAllocator {
        reject_ids: false,
        reject_table: false,
        table_requests: AtomicUsize::new(0),
        table_pointer: AtomicUsize::new(0),
        live: AtomicUsize::new(0),
    });
    let mut reader = VectorIndexReader::open(Input(Arc::new(bytes))).unwrap();
    reader.set_memory_allocator(allocator.clone()).unwrap();
    reader.optimize_for_search().unwrap();
    let codebook = 8 * 256 * size_of::<f32>();
    let before_image = allocator.live.load(Ordering::SeqCst);
    assert!(before_image >= codebook);
    assert!(reader.preload().unwrap());
    let prepared = allocator.live.load(Ordering::SeqCst);
    assert!(prepared > before_image);
    assert!(reader.preload().unwrap());
    assert_eq!(allocator.live.load(Ordering::SeqCst), prepared);
    let baseline = LIVE_RUST_BYTES.load(Ordering::Relaxed);
    for _ in 0..3 {
        let (ids, _) = reader
            .search(&[1.0; 8], VectorSearchParams::new(1, 1))
            .unwrap();
        assert_eq!(ids, [42]);
    }
    assert_eq!(allocator.live.load(Ordering::SeqCst), prepared + codebook);
    assert!(LIVE_RUST_BYTES.load(Ordering::Relaxed) < baseline + codebook);
    drop(reader);
    assert_eq!(allocator.live.load(Ordering::SeqCst), 0);
}

fn small_list_budgets_include_backing_arcs() {
    use paimon_vindex_core::ivfflat::IVFFlatIndex;
    use paimon_vindex_core::ivfflat_io::write_ivfflat_index;
    use paimon_vindex_core::ivfsq::IVFSQIndex;
    use paimon_vindex_core::ivfsq_io::write_ivfsq_index;
    use paimon_vindex_core::sq::ScalarQuantizer;
    let mut flat = IVFFlatIndex::new(4, 256, MetricType::L2);
    let mut sq = IVFSQIndex::new(4, 256, MetricType::L2);
    let centers = (0..256).flat_map(|i| [i as f32; 4]).collect::<Vec<_>>();
    flat.set_quantizer_centroids(centers.clone());
    sq.set_quantizer_centroids(centers);
    sq.sq = ScalarQuantizer::with_bounds(4, 0.0, 255.0);
    sq.list_sqs = vec![sq.sq.clone(); 256];
    for i in 0..256 {
        flat.ids[i] = vec![i as i64];
        flat.vectors[i] = vec![i as f32; 4];
        sq.ids[i] = vec![i as i64];
        sq.codes[i] = vec![i as u8; 4];
    }
    let mut flat_bytes = Vec::new();
    let mut sq_bytes = Vec::new();
    write_ivfflat_index(&flat, &mut PosWriter::new(&mut flat_bytes)).unwrap();
    write_ivfsq_index(&sq, &mut PosWriter::new(&mut sq_bytes)).unwrap();
    for (bytes, budget) in [(flat_bytes, 32_768), (sq_bytes, 49_152)] {
        let input = Input(Arc::new(bytes));
        let open = || {
            VectorIndexReader::open_with_options(
                input.clone(),
                VectorIndexReaderOptions::new(budget),
            )
            .unwrap()
        };
        let params = VectorSearchParams::new(1, 256);
        // Initialize any process-wide kernels before taking the baseline.
        open().search(&[0.0; 4], params).unwrap();
        let baseline = LIVE_RUST_BYTES.load(Ordering::Relaxed);
        let mut reader = open();
        for _ in 0..2 {
            reader.search(&[0.0; 4], params).unwrap();
        }
        let retained = LIVE_RUST_BYTES
            .load(Ordering::Relaxed)
            .saturating_sub(baseline);
        assert!(
            retained <= budget,
            "retained {retained} bytes, budget {budget}"
        );
    }
}

fn pq_ids_follow_the_last_searcher() {
    let mut index = IVFPQIndex::new(8, 2, 2, MetricType::L2, false);
    index.set_quantizer_centroids(vec![0.0; 16]);
    index.pq.set_centroids(vec![1.0; 8 * 256]);
    index.ids[0] = (0..1024).rev().collect();
    index.codes[0] = vec![0; 2048];
    let mut bytes = Vec::new();
    write_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
    let input = Input(Arc::new(bytes));
    let params = VectorSearchParams::new(20, 2);
    for reject_ids in [false, true] {
        let host = Arc::new(HostAllocator {
            reject_ids,
            ..Default::default()
        });
        let mut reader = VectorIndexReader::open(input.clone()).unwrap();
        reader.set_memory_allocator(host.clone()).unwrap();
        reader.optimize_for_search().unwrap();
        let expected = reader.search(&[1.; 8], params).unwrap();
        let before = host.live.load(Ordering::SeqCst);
        let VectorIndexReader::IvfPq(pq) = &mut reader else {
            unreachable!()
        };
        for _ in 0..2 {
            assert_eq!(pq.predecode_row_ids().unwrap(), !reject_ids);
            assert_eq!(
                host.live.load(Ordering::SeqCst),
                before + if reject_ids { 0 } else { 1026 * 8 }
            );
        }
        let searcher = reader.concurrent_searcher().unwrap().unwrap();
        drop(reader);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let actual = searcher.search(&[1.; 8], params, None).unwrap();
                    assert_eq!(actual.0, expected.0);
                    assert!(actual
                        .1
                        .iter()
                        .zip(&expected.1)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                });
            }
        });
        drop(searcher);
        assert_eq!(host.live.load(Ordering::SeqCst), 0);
    }
}
