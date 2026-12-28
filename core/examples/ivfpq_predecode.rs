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

//! RAYON_NUM_THREADS=4 cargo run --release -p paimon-vindex-core --example ivfpq_predecode
use paimon_vindex_core::{
    distance::MetricType,
    index::{VectorIndexReader, VectorSearchParams},
    io::{write_index, PosWriter},
    ivfpq::IVFPQIndex,
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::{
    io::{self, Cursor},
    time::Instant,
};

const D: usize = 256;
const M: usize = 32;
const LISTS: usize = 32;
const ROWS: usize = 8192;
const N: usize = LISTS * ROWS;

fn main() -> io::Result<()> {
    let mut rng = StdRng::seed_from_u64(42);
    let mut index = IVFPQIndex::new(D, LISTS, M, MetricType::L2, false);
    index.set_quantizer_centroids((0..D * LISTS).map(|_| rng.gen()).collect());
    index
        .pq
        .set_centroids((0..D * 256).map(|_| rng.gen()).collect());
    for i in 0..LISTS {
        index.ids[i] = (i..N).step_by(LISTS).map(|id| id as i64).collect();
        index.codes[i] = (0..ROWS * M).map(|_| rng.gen()).collect();
    }
    let mut bytes = Vec::new();
    write_index(&index, &mut PosWriter::new(&mut bytes))?;
    drop(index);
    let queries: Vec<[f32; D]> = (0..12)
        .map(|_| std::array::from_fn(|_| rng.gen()))
        .collect();
    let params = VectorSearchParams::new(100, 24);
    let mut readers =
        [false, true].map(|_| VectorIndexReader::open(Cursor::new(&bytes[..])).unwrap());
    for r in &mut readers {
        r.optimize_for_search()?;
    }
    let VectorIndexReader::IvfPq(pq) = &mut readers[1] else {
        unreachable!()
    };
    let start = Instant::now();
    assert!(pq.predecode_row_ids()?);
    println!(
        "predecode {:?}, {} bytes plus ownership overhead",
        start.elapsed(),
        (LISTS + N) * 8
    );
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..9 {
        for q in &queries {
            let mut reference = None;
            for i in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                let (ids, scores) = readers[i].search(q, params)?;
                if round != 0 {
                    samples[i].push(start.elapsed());
                }
                let result = (
                    ids,
                    scores.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                );
                if let Some(expected) = reference.replace(result.clone()) {
                    assert_eq!(expected, result);
                }
            }
        }
    }
    for (name, mut times) in ["on demand", "prepared"].into_iter().zip(samples) {
        times.sort_unstable();
        println!("{name} median {:?}", times[times.len() / 2]);
    }
    Ok(())
}
