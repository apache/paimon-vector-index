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

//! RAYON_NUM_THREADS=1 cargo run --release -p paimon-vindex-core --example ivfpq_shared_reads
use paimon_vindex_core::{
    distance::MetricType,
    index::{VectorIndexReader, VectorSearchParams},
    io::{write_index, PosWriter, ReadRequest, SeekRead, SharedImage},
    ivfpq::IVFPQIndex,
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::{io, sync::Arc, time::Instant};

struct Input {
    data: Arc<Vec<u8>>,
    share: bool,
}

impl SeekRead for Input {
    fn shared_image(&self) -> Option<SharedImage> {
        self.share.then(|| self.data.clone() as SharedImage)
    }

    fn pread(&mut self, requests: &mut [ReadRequest<'_>]) -> io::Result<()> {
        io::Cursor::new(&self.data[..]).pread(requests)
    }
}

fn main() -> io::Result<()> {
    const D: usize = 256;
    const M: usize = 64;
    const LISTS: usize = 32;
    // A 12-byte header plus one byte per ID gives naturally aligned v1 codes.
    const ROWS: usize = 8196;
    let mut rng = StdRng::seed_from_u64(42);
    let mut index = IVFPQIndex::new(D, LISTS, M, MetricType::L2, false);
    index.set_quantizer_centroids((0..D * LISTS).map(|_| rng.gen()).collect());
    index
        .pq
        .set_centroids((0..D * 256).map(|_| rng.gen()).collect());
    for i in 0..LISTS {
        let first = (i * ROWS) as i64;
        index.ids[i] = (first..first + ROWS as i64).collect();
        index.codes[i] = (0..ROWS * M).map(|_| rng.gen()).collect();
    }
    let mut bytes = Vec::new();
    write_index(&index, &mut PosWriter::new(&mut bytes))?;
    assert_eq!(
        bytes.as_ptr().align_offset(16),
        0,
        "use a 16-byte aligned input"
    );
    let data = Arc::new(bytes);
    let queries: Vec<[f32; D]> = (0..64)
        .map(|_| std::array::from_fn(|_| rng.gen()))
        .collect();
    let params = VectorSearchParams::new(10, 16);
    let open = |share| {
        let mut r = VectorIndexReader::open(Input {
            data: data.clone(),
            share,
        })?;
        r.optimize_for_search()?;
        Ok::<_, io::Error>(r)
    };
    let mut readers = [open(false)?, open(true)?];
    for q in &queries {
        assert_eq!(readers[0].search(q, params)?, readers[1].search(q, params)?);
    }
    for r in &readers {
        println!("pread bytes/query: {}", r.search_stats().read_bytes);
    }
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..10 {
        for i in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            for q in &queries {
                std::hint::black_box(readers[i].search(q, params)?);
            }
            samples[i].push(start.elapsed().as_secs_f64() * 1e6 / queries.len() as f64);
        }
    }
    for (name, mut times) in ["pread", "shared"].into_iter().zip(samples) {
        times.sort_by(f64::total_cmp);
        println!(
            "{name} median {:.1} us/query, sorted rounds {times:.1?}",
            (times[4] + times[5]) / 2.
        );
    }
    Ok(())
}
