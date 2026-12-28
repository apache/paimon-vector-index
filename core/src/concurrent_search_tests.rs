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

use crate::index::*;
use crate::io::{PosWriter, ReadRequest, SeekRead};
use std::io::{self, Cursor};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[derive(Clone)]
struct Input {
    bytes: Arc<Vec<u8>>,
    reads: Arc<AtomicUsize>,
}
impl SeekRead for Input {
    fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        for range in ranges {
            let start = usize::try_from(range.pos).unwrap();
            let source = self
                .bytes
                .get(start..start + range.buf.len())
                .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
            range.buf.copy_from_slice(source);
        }
        Ok(())
    }
    fn try_clone_reader(&self) -> io::Result<Option<Self>> {
        Ok(Some(self.clone()))
    }
}
fn fixture(kind: &str, metric: &str) -> (Vec<u8>, Vec<f32>) {
    let n = 256;
    let d = 16;
    let vectors: Vec<f32> = (0..n * d)
        .map(|i| ((i * 31 + i / 7) % 257) as f32 / 257.0 - 0.4)
        .collect();
    let ids: Vec<i64> = (0..n as i64).map(|id| id * 3 + 100).collect();
    let mut options = std::collections::HashMap::from([
        ("index.type".to_string(), kind.to_string()),
        ("dimension".to_string(), d.to_string()),
        ("metric".to_string(), metric.to_string()),
    ]);
    if kind != "diskann" {
        options.insert("nlist".into(), "4".into());
    }
    if kind == "ivf_pq" || kind == "diskann" {
        options.insert("pq.m".into(), "4".into());
        if kind == "diskann" {
            options.insert("pq.bits".into(), "4".into());
        }
    }
    let training = VectorIndexTrainer::train(
        VectorIndexConfig::from_options(&options).unwrap(),
        &vectors,
        n,
    )
    .unwrap();
    let mut writer = VectorIndexWriter::new(training);
    writer.add_vectors(&ids, &vectors, n).unwrap();
    let mut bytes = Vec::new();
    writer.write(&mut PosWriter::new(&mut bytes)).unwrap();
    (bytes, vectors[16..32].to_vec())
}

fn assert_scores_equal(actual: &(Vec<i64>, Vec<f32>), expected: &(Vec<i64>, Vec<f32>)) {
    assert_eq!(actual.0, expected.0);
    assert_eq!(actual.1.len(), expected.1.len());
    for (&a, &b) in actual.1.iter().zip(&expected.1) {
        assert!(
            (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
            "score {a} differs from {b}"
        );
    }
}

#[test]
fn shared_all_algorithms_metrics_filters_and_reader_lifetime() {
    for kind in ["ivf_flat", "ivf_pq", "ivf_sq", "ivf_rq", "diskann"] {
        for metric in ["l2", "cosine", "inner_product"] {
            let (bytes, query) = fixture(kind, metric);
            let mut reference = VectorIndexReader::open(Cursor::new(bytes.clone())).unwrap();
            let reads = Arc::new(AtomicUsize::new(0));
            let input = Input {
                bytes: Arc::new(bytes),
                reads: reads.clone(),
            };
            let mut reader = VectorIndexReader::open_with_options(
                input,
                VectorIndexReaderOptions::new(8 * 1024 * 1024),
            )
            .unwrap();
            let params = if kind == "diskann" {
                VectorSearchParams::with_l_search(9, 128)
            } else {
                VectorSearchParams::new(9, 4)
            };
            let expected = reference.search(&query, params).unwrap();
            let mut bitmap = roaring::RoaringTreemap::new();
            for i in (0..256).step_by(2) {
                bitmap.insert(i * 3 + 100);
            }
            let mut filter = Vec::new();
            bitmap.serialize_into(&mut filter).unwrap();
            let filtered = reference
                .search_with_roaring_filter(&query, params, &filter)
                .unwrap();
            let searcher = reader.concurrent_searcher().unwrap().expect(kind);
            assert_scores_equal(&searcher.search(&query, params, None).unwrap(), &expected);
            assert_scores_equal(
                &searcher.search(&query, params, Some(&filter)).unwrap(),
                &filtered,
            );
            drop(reader);
            std::thread::scope(|scope| {
                for worker in 0..4 {
                    let (searcher, query, expected, filter, filtered) =
                        (&searcher, &query, &expected, &filter, &filtered);
                    scope.spawn(move || {
                        for _ in 0..5 {
                            let (mask, result) = if worker % 2 == 0 {
                                (None, expected)
                            } else {
                                (Some(filter.as_slice()), filtered)
                            };
                            assert_scores_equal(
                                &searcher.search(query, params, mask).unwrap(),
                                result,
                            );
                        }
                    });
                }
            });
        }
    }
}

#[test]
fn shared_ivf_small_budget_streams_and_validates_parameters() {
    for kind in ["ivf_flat", "ivf_pq", "ivf_sq", "ivf_rq"] {
        let (bytes, query) = fixture(kind, "l2");
        let reads = Arc::new(AtomicUsize::new(0));
        let mut reader = VectorIndexReader::open_with_options(
            Input {
                bytes: Arc::new(bytes),
                reads: reads.clone(),
            },
            VectorIndexReaderOptions::new(1),
        )
        .unwrap();
        let searcher = reader.concurrent_searcher().unwrap().unwrap();
        let params = VectorSearchParams::new(300, 4);
        let result = searcher.search(&query, params, None).unwrap();
        let count = reads.load(Ordering::Relaxed);
        assert_eq!(searcher.search(&query, params, None).unwrap(), result);
        assert!(reads.load(Ordering::Relaxed) > count);
        assert!(searcher.search(&query[..2], params, None).is_err());
        assert!(searcher
            .search(&query, VectorSearchParams::with_l_search(5, 32), None)
            .is_err());
        assert!(searcher.search(&query, params, Some(&[1, 2, 3])).is_err());
    }
}

#[test]
fn batch_options_do_not_change_single_query_scoring() {
    let (bytes, query) = fixture("ivf_pq", "l2");
    let mut reference = VectorIndexReader::open(Cursor::new(bytes.clone())).unwrap();
    let mut reader = VectorIndexReader::open_with_options(
        Input {
            bytes: Arc::new(bytes),
            reads: Arc::default(),
        },
        VectorIndexReaderOptions::new(8 * 1024 * 1024),
    )
    .unwrap();
    let searcher = reader.concurrent_searcher().unwrap().unwrap();
    let bitmap: roaring::RoaringTreemap = (100..868).collect();
    let mut filter = Vec::new();
    bitmap.serialize_into(&mut filter).unwrap();
    for mode in [
        IvfPqBatchTableReuseMode::Off,
        IvfPqBatchTableReuseMode::On,
        IvfPqBatchTableReuseMode::Auto,
    ] {
        for budget in [1, 1024 * 1024] {
            let params = VectorSearchParams::new(9, 4)
                .with_ivfpq_batch_table_reuse(mode)
                .with_ivfpq_batch_table_reuse_max_bytes(budget);
            let expected = reference.search(&query, params).unwrap();
            assert_scores_equal(&searcher.search(&query, params, None).unwrap(), &expected);
            let expected = reference
                .search_with_roaring_filter(&query, params, &filter)
                .unwrap();
            assert_scores_equal(
                &searcher.search(&query, params, Some(&filter)).unwrap(),
                &expected,
            );
        }
    }
}

#[test]
fn sharing_pq_preserves_residual_l2_top_one_and_ties() {
    use crate::distance::MetricType;
    use crate::io::write_index;
    use crate::ivfpq::IVFPQIndex;

    let query = [1.0_f32, 0.0, 0.0, 0.0];
    let params = VectorSearchParams::new(1, 1);
    for first in [0.099999994_f32, 0.1] {
        let mut index = IVFPQIndex::new(4, 1, 1, MetricType::L2, false);
        index.set_quantizer_centroids(query.to_vec());
        let mut codebook = vec![0.0; 256 * 4];
        codebook[0] = first;
        codebook[5] = 0.1;
        index.pq.set_centroids(codebook);
        index.ids[0] = vec![1, 2];
        index.codes[0] = vec![0, 1];
        let mut bytes = Vec::new();
        write_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        let input = Input {
            bytes: Arc::new(bytes),
            reads: Arc::new(AtomicUsize::new(0)),
        };
        for precompute in [false, true] {
            let mut reader = VectorIndexReader::open(input.clone()).unwrap();
            if precompute {
                reader.optimize_for_search().unwrap();
            }
            let expected = reader.search(&query, params).unwrap();
            let shared = reader.concurrent_searcher().unwrap().unwrap();
            let mut mask = Vec::new();
            roaring::RoaringTreemap::from_iter([1u64, 2])
                .serialize_into(&mut mask)
                .unwrap();
            for mode in [
                IvfPqBatchTableReuseMode::Off,
                IvfPqBatchTableReuseMode::Auto,
            ] {
                let tuned = params
                    .with_ivfpq_batch_table_reuse(mode)
                    .with_ivfpq_batch_table_reuse_max_bytes(1);
                assert_eq!(reader.search(&query, tuned).unwrap(), expected);
                assert_eq!(
                    reader
                        .search_with_roaring_filter(&query, tuned, &mask)
                        .unwrap(),
                    expected
                );
                assert_eq!(shared.search(&query, tuned, Some(&mask)).unwrap(), expected);
            }
            assert_eq!(reader.search(&query, params).unwrap(), expected);
            assert_eq!(shared.search(&query, params, None).unwrap(), expected);
        }
    }
}

#[test]
fn shared_calls_do_not_reset_reader_observations() {
    for kind in ["ivf_flat", "ivf_pq", "ivf_sq", "ivf_rq", "diskann"] {
        let (bytes, query) = fixture(kind, "l2");
        let mut reader = VectorIndexReader::open(Input {
            bytes: Arc::new(bytes),
            reads: Arc::default(),
        })
        .unwrap();
        let params = if kind == "diskann" {
            VectorSearchParams::with_l_search(3, 32)
        } else {
            VectorSearchParams::new(3, 1)
        };
        let shared = reader.concurrent_searcher().unwrap().unwrap();
        reader.search_batch(&query.repeat(2), 2, params).unwrap();
        let stats = reader.search_stats();
        assert_eq!(stats.query_count, 2);
        shared.search(&query, params, None).unwrap();
        assert_eq!(reader.search_stats(), stats);
        assert!(shared.search(&query, params, Some(&[1, 2, 3])).is_err());
        assert_eq!(reader.search_stats(), stats);
    }
}

#[test]
fn sharing_reuses_probed_lists_without_loading_the_rest() {
    for kind in ["ivf_flat", "ivf_sq"] {
        let (bytes, query) = fixture(kind, "l2");
        let reads = Arc::new(AtomicUsize::new(0));
        let mut reader = VectorIndexReader::open_with_options(
            Input {
                bytes: Arc::new(bytes),
                reads: reads.clone(),
            },
            VectorIndexReaderOptions::new(1 << 20),
        )
        .unwrap();
        let params = VectorSearchParams::new(1, 1);
        let expected = reader.search(&query, params).unwrap();
        let before = reads.load(Ordering::Relaxed);
        let shared = reader.concurrent_searcher().unwrap().unwrap();
        assert_eq!(reads.load(Ordering::Relaxed), before);
        assert_eq!(shared.search(&query, params, None).unwrap(), expected);
        assert_eq!(reads.load(Ordering::Relaxed), before);
        drop(shared);
        reader.search_batch(&query.repeat(2), 2, params).unwrap();
        assert_eq!(reads.load(Ordering::Relaxed), before);
    }
}

#[test]
fn input_with_non_cloneable_children_falls_back_at_creation() {
    struct Factory {
        bytes: Cursor<Vec<u8>>,
        is_root: bool,
    }
    impl SeekRead for Factory {
        fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()> {
            self.bytes.pread(ranges)
        }
        fn try_clone_reader(&self) -> io::Result<Option<Self>> {
            Ok(self.is_root.then(|| Self {
                bytes: self.bytes.clone(),
                is_root: false,
            }))
        }
    }
    let (bytes, query) = fixture("ivf_flat", "l2");
    let mut reader = VectorIndexReader::open(Factory {
        bytes: Cursor::new(bytes),
        is_root: true,
    })
    .unwrap();
    let params = VectorSearchParams::new(3, 1);
    let expected = reader.search(&query, params).unwrap();
    assert!(reader.concurrent_searcher().unwrap().is_none());
    assert_eq!(reader.search(&query, params).unwrap(), expected);
}

#[test]
fn clone_callback_can_reenter_the_concurrent_searcher() {
    type Hook = Arc<std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>>;
    #[derive(Clone)]
    struct Reentrant {
        input: Input,
        hook: Hook,
    }
    impl SeekRead for Reentrant {
        fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()> {
            self.input.pread(ranges)
        }
        fn try_clone_reader(&self) -> io::Result<Option<Self>> {
            let hook = self.hook.lock().unwrap().take();
            if let Some(run) = hook {
                run();
            }
            Ok(Some(self.clone()))
        }
    }
    let (bytes, query) = fixture("diskann", "l2");
    let hook: Hook = Arc::default();
    let mut reader = VectorIndexReader::open(Reentrant {
        input: Input {
            bytes: Arc::new(bytes),
            reads: Arc::default(),
        },
        hook: hook.clone(),
    })
    .unwrap();
    let shared = Arc::new(reader.concurrent_searcher().unwrap().unwrap());
    let params = VectorSearchParams::with_l_search(3, 32);
    let expected = reader.search(&query, params).unwrap();
    let nested = shared.clone();
    let nested_query = query.clone();
    let nested_expected = expected.clone();
    *hook.lock().unwrap() = Some(Box::new(move || {
        assert_eq!(
            nested.search(&nested_query, params, None).unwrap(),
            nested_expected
        );
    }));
    assert_eq!(shared.search(&query, params, None).unwrap(), expected);
    assert!(hook.lock().unwrap().is_none());
}

#[test]
fn low_level_ivf_readers_borrow_disjoint_metadata_fields_together() {
    fn parts<R: SeekRead>(
        r: &mut crate::io::IVFPQIndexReader<R>,
    ) -> (&mut Vec<i64>, &mut Vec<i32>) {
        let m = r.metadata_mut();
        (&mut m.list_offsets, &mut m.list_counts)
    }

    let input = |kind| Cursor::new(fixture(kind, "l2").0);
    let mut pq = crate::io::IVFPQIndexReader::open(input("ivf_pq")).unwrap();
    pq.ensure_loaded().unwrap();
    let (offsets, counts) = parts(&mut pq);
    assert_eq!(offsets.len(), counts.len());

    let mut flat = crate::ivfflat_io::IVFFlatIndexReader::open(input("ivf_flat")).unwrap();
    flat.ensure_loaded().unwrap();
    let m = flat.metadata_mut();
    assert!(m
        .list_offsets
        .iter_mut()
        .zip(&m.list_counts)
        .next()
        .is_some());

    let mut sq = crate::ivfsq_io::IVFSQIndexReader::open(input("ivf_sq")).unwrap();
    let m = sq.metadata_mut();
    if let Some(first) = m.list_sqs.first_mut() {
        std::mem::swap(&mut m.sq, first);
    }

    let mut rq = crate::ivfrq_io::IVFRQIndexReader::open(input("ivf_rq")).unwrap();
    rq.ensure_loaded().unwrap();
    let m = rq.metadata_mut();
    let offsets = std::mem::take(&mut m.list_offsets);
    assert_eq!(offsets.len(), m.list_counts.len());
}

#[test]
fn mutable_reader_keeps_owned_quantizer_and_list_apis() {
    let (bytes, query) = fixture("ivf_pq", "l2");
    let input = Input {
        bytes: Arc::new(bytes),
        reads: Arc::default(),
    };
    let mut reader = VectorIndexReader::open(input).unwrap();
    let VectorIndexReader::IvfPq(pq) = &mut reader else {
        unreachable!()
    };
    let snapshot = pq.pq.clone();
    pq.ensure_loaded().unwrap();
    assert_eq!(snapshot.d(), pq.pq.d());
    let shared = reader.concurrent_searcher().unwrap().unwrap();
    let params = VectorSearchParams::new(3, 1);
    let before = shared.search(&query, params, None).unwrap();
    let VectorIndexReader::IvfPq(pq) = &mut reader else {
        unreachable!()
    };
    let codebook = vec![0.0; pq.pq.centroids().len()];
    pq.pq.set_centroids(codebook);
    assert_eq!(shared.search(&query, params, None).unwrap(), before);

    let (bytes, _) = fixture("ivf_sq", "l2");
    let mut reader = crate::ivfsq_io::IVFSQIndexReader::open(Cursor::new(bytes)).unwrap();
    let list = reader.read_inverted_lists(&[0]).unwrap().pop().unwrap();
    let ids: Vec<i64> = list.ids;
    assert_eq!(ids.len(), reader.list_counts[0] as usize);
}

#[test]
fn borrowed_pq_ranges_match_serialized_top_k_including_ties() {
    use crate::ivfpq::{IVFPQIndex, RowIdFilter};
    use std::ops::Range;
    struct Filter<'a>(&'a roaring::RoaringBitmap, &'a [Range<i64>]);
    impl RowIdFilter for Filter<'_> {
        fn contains(&self, id: i64) -> bool {
            u32::try_from(id).is_ok_and(|id| self.0.contains(id))
        }
        fn row_id_ranges(&self) -> &[Range<i64>] {
            self.1
        }
    }
    for bits in [4, 8] {
        let mut index =
            IVFPQIndex::with_nbits(16, 4, 8, bits, crate::distance::MetricType::L2, false);
        index.set_quantizer_centroids(vec![0.125; 64]);
        index.pq.set_centroids(
            (0..16 * (1 << bits))
                .map(|i| (i % 31) as f32 * 0.037)
                .collect(),
        );
        for list in 0..4 {
            index.ids[list] = (list..8192).step_by(4).rev().map(|id| id as i64).collect();
            index.codes[list] = (0..2048 * bits).map(|i| ((i % 53) * 3) as u8).collect();
        }
        let mut bytes = Vec::new();
        crate::io::write_index(&index, &mut PosWriter::new(&mut bytes)).unwrap();
        let mut reader = VectorIndexReader::open(Input {
            bytes: Arc::new(bytes),
            reads: Default::default(),
        })
        .unwrap();
        reader.optimize_for_search().unwrap();
        let searcher = reader.concurrent_searcher().unwrap().unwrap();
        let query = [0.41; 16];
        for (ranges, step) in [
            (vec![], 1),
            (vec![3..3, 800..800], 1),
            (vec![0..64, 64..511, 7000..8192], 1),
            (vec![12..16, 340..371, 1120..1121], 1),
            (vec![100..701, 1600..3500, 5001..6100], 19),
            ((0..64).map(|i| i * 128..i * 128 + 77).collect(), 2),
            (vec![5..800, 10..500, 0..4], 1),
        ] {
            let allowed: roaring::RoaringBitmap = (0..8192u32)
                .filter(|&i| {
                    (ranges.is_empty() || ranges.iter().any(|r| r.contains(&i64::from(i))))
                        && i % 7 != 0
                        && i % step == 0
                })
                .collect();
            let mut serialized = Vec::new();
            roaring::RoaringTreemap::from_bitmaps([(0, allowed.clone())])
                .serialize_into(&mut serialized)
                .unwrap();
            for params in [
                VectorSearchParams::new(70, 4),
                VectorSearchParams::automatic(70),
            ] {
                let expected = searcher.search(&query, params, Some(&serialized)).unwrap();
                let actual = searcher
                    .search_ivf_pq_with_filter(
                        &query,
                        params,
                        &Filter(&allowed, &ranges),
                        allowed.len() as usize,
                    )
                    .unwrap();
                assert_eq!(actual.0, expected.0);
                assert_eq!(actual.1.len(), expected.1.len());
                assert!(actual
                    .1
                    .iter()
                    .zip(&expected.1)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
}
