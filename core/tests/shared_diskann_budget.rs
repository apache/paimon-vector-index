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
use paimon_vindex_core::io::{PosWriter, ReadRequest, SeekRead, SeekReadCapabilities};
use std::alloc::{GlobalAlloc, Layout, System};
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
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
struct Input(Arc<[u8]>);
impl SeekRead for Input {
    fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()> {
        for range in ranges {
            let start = range.pos as usize;
            range
                .buf
                .copy_from_slice(&self.0[start..start + range.buf.len()]);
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
fn shared_searcher_keeps_graph_and_transpose_within_one_budget() {
    const ROWS: usize = 8192;
    const D: usize = 128;
    const BUDGET: usize = 512 * 1024;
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
    let input = Input(bytes.into());
    let baseline = LIVE.load(Ordering::Relaxed);
    let mut reader =
        VectorIndexReader::open_with_options(input.clone(), VectorIndexReaderOptions::new(BUDGET))
            .unwrap();
    let searcher = reader.shared_searcher().unwrap().unwrap();
    let search = || {
        searcher
            .search(&data[..D], VectorSearchParams::with_l_search(1, 8), None)
            .unwrap()
    };
    drop(search());
    drop(reader);
    for _ in 0..2 {
        let live = LIVE.load(Ordering::Relaxed) - baseline;
        assert!(live <= BUDGET, "shared searcher retained {live} bytes");
        drop(search());
    }
    drop(searcher);
    assert_eq!(LIVE.load(Ordering::Relaxed), baseline);
}
