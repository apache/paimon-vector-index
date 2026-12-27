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

use paimon_vindex_core::distance::MetricType;
use paimon_vindex_core::io::{write_index, IvfPqSpillWriter, PosWriter, ReadRequest, SeekRead};
use paimon_vindex_core::ivfpq::IVFPQIndex;
use std::cell::Cell;
use std::io::{self, Cursor, Write};
use std::sync::atomic::{AtomicBool, Ordering};

fn model(bits: usize) -> IVFPQIndex {
    let mut index = IVFPQIndex::with_nbits(2, 3, 2, bits, MetricType::L2, false);
    index.set_quantizer_centroids(vec![0., 0., 100., 100., 200., 200.]);
    let book: Vec<_> = (0..1 << bits).map(|i| i as f32).collect();
    index.pq.set_centroids(book.repeat(2));
    index
}

#[test]
fn identical_bytes_with_empty_skewed_and_out_of_order_lists() -> io::Result<()> {
    for bits in [4, 8] {
        for budget in [0, 64, usize::MAX] {
            let mut expected = model(bits);
            let created = Cell::new(false);
            let mut writer = IvfPqSpillWriter::new(model(bits), budget, || {
                created.set(true);
                Ok(Cursor::new(Vec::new()))
            });
            // The middle list stays empty. Repeated IDs span spill boundaries
            // and carry different codes, so stable ordering matters.
            for batch in 0..9 {
                let n = if batch == 8 { 1 } else { 37 };
                let ids: Vec<_> = (0..n as i64).rev().map(|i| i * 1000).collect();
                let mut data = [batch as f32, 7.].repeat(n);
                if batch % 2 == 0 {
                    data[..2].copy_from_slice(&[201., 200. + batch as f32]);
                }
                expected.add(&data, &ids, n);
                writer.add_vectors(&ids, &data)?;
            }
            let mut direct = Vec::new();
            write_index(&expected, &mut PosWriter::new(&mut direct))?;
            let mut actual = Vec::new();
            writer.write(&mut PosWriter::new(&mut actual))?;
            assert_eq!(created.get(), budget != usize::MAX);
            assert_eq!(actual, direct);
        }
    }
    Ok(())
}

#[test]
fn validates_before_adding_and_stops_after_scratch_creation_fails() {
    let mut writer = IvfPqSpillWriter::new(model(8), 0, || {
        Err::<Cursor<Vec<u8>>, _>(io::Error::other("create"))
    });
    for data in [&[1.][..], &[1., f32::NAN]] {
        let err = writer.add_vectors(&[1], data).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(
        writer.add_vectors(&[1], &[1., 2.]).unwrap_err().to_string(),
        "create"
    );
    assert!(writer.add_vectors(&[2], &[1., 2.]).is_err());
    assert!(writer.write(&mut PosWriter::new(io::sink())).is_err());
}

struct Fault<'a> {
    stage: &'static str,
    dropped: &'a AtomicBool,
}

impl Drop for Fault<'_> {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Relaxed);
    }
}

impl Write for Fault<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.stage == "write" {
            return Err(io::Error::other("write"));
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.stage == "flush" {
            return Err(io::Error::other("flush"));
        }
        Ok(())
    }
}

impl SeekRead for Fault<'_> {
    fn pread(&mut self, _: &mut [ReadRequest<'_>]) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::UnexpectedEof, "read"))
    }
}

#[test]
fn scratch_errors_propagate_and_release_storage() {
    for stage in ["write", "flush", "read"] {
        let dropped = AtomicBool::new(false);
        let mut writer = IvfPqSpillWriter::new(model(8), 0, || {
            Ok(Fault {
                stage,
                dropped: &dropped,
            })
        });
        let result = writer
            .add_vectors(&[1], &[1., 2.])
            .and_then(|_| writer.write(&mut PosWriter::new(io::sink())));
        assert_eq!(result.unwrap_err().to_string(), stage);
        assert!(dropped.load(Ordering::Relaxed));
    }
}
