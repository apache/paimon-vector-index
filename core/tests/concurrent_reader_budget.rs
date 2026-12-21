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

use paimon_vindex_core::diskann::{DiskAnnBuildParams, DiskAnnIndex};
use paimon_vindex_core::diskann_io::write_diskann_index;
use paimon_vindex_core::distance::MetricType;
use paimon_vindex_core::index::{VectorIndexReader, VectorIndexReaderOptions, VectorSearchParams};
use paimon_vindex_core::io::{write_index, PosWriter, ReadRequest, SeekRead, SeekReadCapabilities};
use paimon_vindex_core::ivfflat::IVFFlatIndex;
use paimon_vindex_core::ivfflat_io::write_ivfflat_index;
use paimon_vindex_core::ivfpq::IVFPQIndex;
use paimon_vindex_core::ivfsq::IVFSQIndex;
use paimon_vindex_core::ivfsq_io::write_ivfsq_index;
use paimon_vindex_core::sq::ScalarQuantizer;
use std::alloc::{GlobalAlloc, Layout, System};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

// Keep this binary single-test. Count the live payloads of at least one page,
// excluding the input, training data and Rayon initialization from the baseline.
static LIVE: AtomicUsize = AtomicUsize::new(0);
struct CountPages;
#[global_allocator]
static ALLOCATOR: CountPages = CountPages;

unsafe impl GlobalAlloc for CountPages {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && layout.size() >= 4096 {
            LIVE.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() >= 4096 {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[derive(Clone)]
struct Input {
    bytes: Arc<[u8]>,
    fail_reads: Arc<AtomicBool>,
}

impl Input {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes: bytes.into(),
            fail_reads: Arc::default(),
        }
    }

    fn open(&self, budget: usize) -> VectorIndexReader<Self> {
        VectorIndexReader::open_with_options(self.clone(), VectorIndexReaderOptions::new(budget))
            .unwrap()
    }
}

impl SeekRead for Input {
    fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()> {
        if self.fail_reads.load(Ordering::Relaxed) {
            return Err(io::Error::other("injected storage read failure"));
        }
        for range in ranges {
            let start = range.pos as usize;
            range
                .buf
                .copy_from_slice(&self.bytes[start..start + range.buf.len()]);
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

#[test]
fn concurrent_searchers_stay_within_the_reader_budget() {
    diskann_graph_transpose_and_cached_windows();
    decoded_ivf_cache_and_preloaded_image();
    pq_metadata_and_optional_table();
}

fn assert_budget(baseline: usize, budget: usize) {
    let live = LIVE.load(Ordering::Relaxed) - baseline;
    assert!(
        live <= budget,
        "retained {live} bytes above budget {budget}"
    );
}

fn diskann_graph_transpose_and_cached_windows() {
    fn row_filter(row: usize) -> Vec<u8> {
        let mut filter = Vec::new();
        roaring::RoaringTreemap::from_iter([row as u64])
            .serialize_into(&mut filter)
            .unwrap();
        filter
    }

    const ROWS: usize = 8192;
    const D: usize = 128;
    let mut seed = 1u64;
    let data = (0..ROWS * D)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 40) as f32 / 16777216.0
        })
        .collect::<Vec<_>>();
    let mut index = DiskAnnIndex::new(
        D,
        MetricType::L2,
        16,
        DiskAnnBuildParams {
            max_degree: 8,
            build_search_list_size: 16,
            ..Default::default()
        },
    );
    index.train(&data, ROWS).unwrap();
    index.add(&data, &(0..ROWS as i64).collect::<Vec<_>>());
    let mut bytes = Vec::new();
    write_diskann_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
    let input = Input::new(bytes);
    let baseline = LIVE.load(Ordering::Relaxed);
    let params = VectorSearchParams::with_l_search(1, 8);
    for (budget, filtered_queries) in [(512 << 10, 0), (1280 << 10, 2048)] {
        let mut reader = input.open(budget);
        let searcher = reader.concurrent_searcher().unwrap().unwrap();
        let search = || searcher.search(&data[..D], params, None).unwrap();
        drop(search());
        for i in 0..filtered_queries {
            let row = (i * 97) % ROWS;
            let result = searcher
                .search(
                    &data[row * D..(row + 1) * D],
                    params,
                    Some(&row_filter(row)),
                )
                .unwrap();
            assert_eq!(result.0, [row as i64]);
        }
        drop(reader);
        assert_budget(baseline, budget);
        drop(search());
        drop(
            searcher
                .search_batch(&data[..2 * D], 2, params, None)
                .unwrap(),
        );
        assert_budget(baseline, budget);
        drop(searcher);
        assert_eq!(LIVE.load(Ordering::Relaxed), baseline);
    }

    // The 2 MiB F16 section spans 16 shards. Warm every 4 KiB window,
    // including the ones that only fit in the standalone query scratch.
    let mut reader = VectorIndexReader::open(input.clone()).unwrap();
    reader.optimize_for_search().unwrap();
    let rows_per_window = reader.read_plan().unwrap().window_bytes / (D * size_of::<u16>());
    let probes = (0..ROWS).step_by(rows_per_window);
    for row in probes.clone() {
        let query = &data[row * D..(row + 1) * D];
        reader
            .search_with_roaring_filter(query, params, &row_filter(row))
            .unwrap();
    }
    input.fail_reads.store(true, Ordering::Relaxed);
    let searcher = reader.concurrent_searcher().unwrap().unwrap();
    drop(reader);
    for row in probes {
        let query = &data[row * D..(row + 1) * D];
        let result = searcher
            .search(query, params, Some(&row_filter(row)))
            .unwrap();
        assert_eq!(result.0, [row as i64]);
    }
    drop(searcher);
    assert_eq!(LIVE.load(Ordering::Relaxed), baseline);
}

fn decoded_ivf_cache_and_preloaded_image() {
    const ROWS: usize = 8192;
    const D: usize = 128;
    let query = [0.0; D];
    let params = VectorSearchParams::new(1, 1);
    for sq in [false, true] {
        let mut bytes = Vec::new();
        let ids = (0..ROWS as i64).collect();
        let budget = if sq { 1536 << 10 } else { 5 << 20 };
        if sq {
            let mut index = IVFSQIndex::new(D, 1, MetricType::L2);
            index.set_quantizer_centroids(vec![0.0; D]);
            index.sq = ScalarQuantizer::with_bounds(D, 0.0, 255.0);
            index.list_sqs = vec![index.sq.clone()];
            index.ids[0] = ids;
            index.codes[0] = vec![0; ROWS * D];
            write_ivfsq_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        } else {
            let mut index = IVFFlatIndex::new(D, 1, MetricType::L2);
            index.set_quantizer_centroids(vec![0.0; D]);
            index.ids[0] = ids;
            index.vectors[0] = vec![0.0; ROWS * D];
            write_ivfflat_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        }
        let input = Input::new(bytes);
        let expected = input.open(budget).search(&query, params).unwrap();
        let baseline = LIVE.load(Ordering::Relaxed);
        for warm in [false, true] {
            let mut reader = input.open(budget);
            let searcher = reader.concurrent_searcher().unwrap().unwrap();
            if warm {
                assert_eq!(searcher.search(&query, params, None).unwrap(), expected);
            }
            input.fail_reads.store(true, Ordering::Relaxed);
            assert!(reader.preload().is_err());
            input.fail_reads.store(false, Ordering::Relaxed);
            assert!(reader.preload().unwrap());
            assert_budget(baseline, budget);
            input.fail_reads.store(true, Ordering::Relaxed);
            assert!(reader.preload().unwrap());
            assert_eq!(reader.search(&query, params).unwrap(), expected);
            drop(reader);
            assert_eq!(searcher.search(&query, params, None).unwrap(), expected);
            assert_budget(baseline, budget);
            drop(searcher);
            assert_eq!(LIVE.load(Ordering::Relaxed), baseline);
            input.fail_reads.store(false, Ordering::Relaxed);
        }
    }
}

fn pq_metadata_and_optional_table() {
    const D: usize = 128;
    const LISTS: usize = 4096;
    const BUDGET: usize = 4608 << 10;
    let mut index = IVFPQIndex::with_nbits(D, LISTS, 4, 4, MetricType::L2, false);
    index.set_quantizer_centroids(vec![0.0; D * LISTS]);
    index.pq.set_centroids(vec![1.0; D * 16]);
    index.ids[0] = vec![42];
    index.codes[0] = vec![0, 0];
    let mut bytes = Vec::new();
    write_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
    let input = Input::new(bytes);
    let params = VectorSearchParams::new(1, LISTS);
    let query = [1.0; D];
    let expected = (vec![42], vec![0.0]);
    let baseline = LIVE.load(Ordering::Relaxed);
    for optimize_first in [false, true] {
        let mut reader = input.open(BUDGET);
        assert!(reader.preload().unwrap());
        if optimize_first {
            reader.optimize_for_search().unwrap();
        }
        let searcher = reader.concurrent_searcher().unwrap().unwrap();
        reader.optimize_for_search().unwrap();
        assert_eq!(reader.search(&query, params).unwrap(), expected);
        assert_eq!(searcher.search(&query, params, None).unwrap(), expected);
        assert_budget(baseline, BUDGET);
        drop(reader);
        assert_eq!(searcher.search(&query, params, None).unwrap(), expected);
        drop(searcher);
        assert_eq!(LIVE.load(Ordering::Relaxed), baseline);
    }
}
