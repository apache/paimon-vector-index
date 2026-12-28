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

//! RAYON_NUM_THREADS=4 cargo run --release -p paimon-vindex-core --example ivfpq_filter_ranges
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

const D: usize = 384;
const M: usize = 192;
const LISTS: usize = 32;
const ROWS: usize = 8192;
const N: usize = LISTS * ROWS;

struct Selection<'a>(&'a roaring::RoaringBitmap, &'a [std::ops::Range<i64>]);
impl paimon_vindex_core::ivfpq::RowIdFilter for Selection<'_> {
    fn contains(&self, id: i64) -> bool {
        u32::try_from(id).is_ok_and(|id| self.0.contains(id))
    }
    fn row_id_ranges(&self) -> &[std::ops::Range<i64>] {
        self.1
    }
}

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
    let mut reader = VectorIndexReader::open(Cursor::new(&bytes[..]))?;
    reader.optimize_for_search()?;
    for (name, ranges, step) in [
        ("broad", Vec::from_iter(std::iter::once(0..N as i64)), 1),
        ("one", Vec::from_iter(std::iter::once(20000..48000)), 1),
        ("three", vec![2000..10000, 80000..90000, 200000..210000], 1),
        (
            "fragmented",
            (0..128).map(|i| i * 2048..i * 2048 + 1024).collect(),
            3,
        ),
        ("sparse", Vec::from_iter(std::iter::once(0..N as i64)), 101),
    ] {
        let allowed: roaring::RoaringBitmap = ranges
            .iter()
            .cloned()
            .flatten()
            .filter(|id| id % 17 != 0 && id % step == 0)
            .map(|id| id as u32)
            .collect();
        let mut serialized = Vec::new();
        roaring::RoaringTreemap::from_bitmaps([(0, allowed.clone())])
            .serialize_into(&mut serialized)?;
        let mut samples = [Vec::new(), Vec::new(), Vec::new()];
        for round in 0..7 {
            for q in &queries {
                let mut reference = None;
                for i in [round % 3, (round + 1) % 3, (round + 2) % 3] {
                    let start = Instant::now();
                    let (ids, scores) = if i == 0 {
                        reader.search_with_roaring_filter(q, params, &serialized)?
                    } else {
                        let filter = Selection(&allowed, if i == 1 { &[] } else { &ranges });
                        reader.search_ivf_pq_with_filter(
                            q,
                            params,
                            &filter,
                            allowed.len() as usize,
                        )?
                    };
                    if round != 0 {
                        samples[i].push(start.elapsed());
                    }
                    let result = (
                        ids,
                        scores.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                    );
                    if let Some(expected) = &reference {
                        assert_eq!(expected, &result);
                    } else {
                        reference = Some(result);
                    }
                }
            }
        }
        let times = samples.map(|mut v| {
            v.sort_unstable();
            v[v.len() / 2]
        });
        println!("{name} median (serialized, borrowed, borrowed + bounds) {times:?}");
    }
    Ok(())
}
