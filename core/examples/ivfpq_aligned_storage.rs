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

//! cargo run --release -p paimon-vindex-core --example ivfpq_aligned_storage
use paimon_vindex_core::{
    distance::MetricType,
    io::{write_index, write_index_with_aligned_codes, IVFPQIndexReader, PosWriter},
    ivfpq::IVFPQIndex,
};
use std::{
    io::{self, Cursor},
    time::Instant,
};

fn main() -> io::Result<()> {
    const LISTS: usize = 256;
    const D: usize = 256;
    const M: usize = 64;
    let mut index = IVFPQIndex::new(D, LISTS, M, MetricType::L2, false);
    index.set_quantizer_centroids(vec![0.; D * LISTS]);
    index.pq.set_centroids(vec![0.; D * 256]);
    for i in 0..LISTS {
        let count = 1024 + i % 31;
        index.ids[i] = (0..count).map(|j| (i + j * LISTS) as i64).collect();
        index.codes[i] = (0..count * M).map(|j| j as u8).collect();
    }

    let writers = [write_index, write_index_with_aligned_codes];
    let mut outputs = [Vec::new(), Vec::new()];
    let mut rounds = [Vec::new(), Vec::new()];
    for round in 0..22 {
        for i in [round % 2, 1 - round % 2] {
            outputs[i].clear();
            let start = Instant::now();
            writers[i](&index, &mut PosWriter::new(&mut outputs[i]))?;
            let elapsed = start.elapsed();
            if round >= 2 {
                rounds[i].push(elapsed.as_secs_f64() * 1e3);
            }
        }
    }
    for (i, name) in ["packed", "aligned"].iter().enumerate() {
        let mut reader = IVFPQIndexReader::open(Cursor::new(&outputs[i]))?;
        reader.ensure_loaded()?;
        let aligned = (0..LISTS)
            .filter(|&id| {
                let start = reader.list_offsets[id] + 12 + i64::from(reader.list_id_bytes_lens[id]);
                start % 16 == 0
            })
            .count();
        let times = &mut rounds[i];
        times.sort_by(f64::total_cmp);
        println!("{name}: {} bytes, {aligned}/{LISTS} aligned, median {:.3} ms, sorted rounds {times:.3?}", outputs[i].len(), (times[9]+times[10])/2.);
    }
    Ok(())
}
