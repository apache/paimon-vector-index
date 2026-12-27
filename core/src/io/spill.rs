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

use super::{write_index_impl, ReadRequest, SeekRead, SeekWrite};
use crate::index::validate_vectors;
use crate::ivfpq::IVFPQIndex;
use std::io::{self, BufWriter, Write};

/// Write a trained IVF-PQ index, spilling accumulated PQ codes as needed.
///
/// The budget covers the sum of code vector capacities and is checked after
/// each encoding batch (at most 32,768 rows). A batch can overshoot. Row IDs,
/// range metadata, sorting, encoding scratch and the largest list in both
/// row-major and transposed form are outside the budget.
///
/// The factory is called at most once and only on overflow. Return fresh,
/// private scratch storage positioned at zero, e.g. an anonymous read/write
/// temporary file. It is dropped on completion or cancellation. If using
/// named storage, the caller is responsible for unlinking it.
///
/// After a spill error discard the writer. Only a successful [Self::write]
/// produces a complete index.
pub struct IvfPqSpillWriter<S: Write, F> {
    index: IVFPQIndex,
    budget: usize,
    storage: Storage<S, F>,
}

enum Storage<S: Write, F> {
    Pending(F),
    Active {
        out: BufWriter<S>,
        ranges: Vec<Vec<CodeRange>>,
        offset: u64,
    },
    Failed,
}

#[derive(Clone)]
struct CodeRange {
    offset: u64,
    len: usize,
}

impl<S: Write + SeekRead, F: FnOnce() -> io::Result<S>> IvfPqSpillWriter<S, F> {
    /// Take ownership of a trained index and its existing lists.
    pub fn new(index: IVFPQIndex, code_budget_bytes: usize, create: F) -> Self {
        Self {
            index,
            budget: code_budget_bytes,
            storage: Storage::Pending(create),
        }
    }

    /// Append one vector per ID in the same order as [IVFPQIndex::add].
    pub fn add_vectors(&mut self, ids: &[i64], data: &[f32]) -> io::Result<()> {
        self.check_storage()?;
        let d = self.index.d;
        validate_vectors(data, ids.len(), d, "vector data")?;
        let mut start = 0;
        for batch in ids.chunks(IVFPQIndex::ADD_BATCH_SIZE) {
            let end = start + batch.len() * d;
            self.index.add(&data[start..end], batch, batch.len());
            start = end;
            if self.index.codes.iter().map(Vec::capacity).sum::<usize>() > self.budget {
                self.spill()?;
            }
        }
        Ok(())
    }

    fn check_storage(&self) -> io::Result<()> {
        if matches!(self.storage, Storage::Failed) {
            return Err(io::Error::other("previous IVF-PQ spill failed"));
        }
        Ok(())
    }

    fn spill(&mut self) -> io::Result<()> {
        // Leave the writer poisoned on any partial write.
        let mut storage = std::mem::replace(&mut self.storage, Storage::Failed);
        if let Storage::Pending(create) = storage {
            storage = Storage::Active {
                out: BufWriter::new(create()?),
                ranges: vec![Vec::new(); self.index.nlist],
                offset: 0,
            };
        }
        let Storage::Active {
            out,
            ranges,
            offset,
        } = &mut storage
        else {
            return Err(io::Error::other("previous IVF-PQ spill failed"));
        };
        for (codes, list) in self.index.codes.iter_mut().zip(ranges) {
            if codes.is_empty() {
                continue;
            }
            let len = codes.len();
            out.write_all(codes)?;
            list.push(CodeRange {
                offset: *offset,
                len,
            });
            *offset = offset
                .checked_add(len as u64)
                .ok_or_else(|| io::Error::other("IVF-PQ spill offset overflow"))?;
            *codes = Vec::new();
        }
        self.storage = storage;
        Ok(())
    }

    /// Finish the index using the same layout as [super::write_index].
    pub fn write(mut self, out: &mut dyn SeekWrite) -> io::Result<()> {
        self.check_storage()?;
        if matches!(self.storage, Storage::Pending(_)) {
            return super::write_index(&self.index, out);
        }
        // Release the last partial batch before sorting and transposing.
        self.spill()?;
        let Storage::Active {
            out: mut scratch,
            ranges,
            ..
        } = self.storage
        else {
            unreachable!()
        };
        scratch.flush()?;
        let reader = SpillReader {
            source: scratch.get_mut(),
            ranges,
        };
        write_index_impl(&self.index, out, Some(reader))
    }
}

pub(super) struct SpillReader<'a> {
    source: &'a mut dyn SeekRead,
    ranges: Vec<Vec<CodeRange>>,
}

impl SpillReader<'_> {
    pub(super) fn len(&self, list: usize) -> io::Result<usize> {
        self.ranges[list].iter().try_fold(0usize, |sum, range| {
            sum.checked_add(range.len)
                .ok_or_else(|| io::Error::other("IVF-PQ spill length overflow"))
        })
    }

    pub(super) fn read(&mut self, list: usize, buffer: &mut Vec<u8>) -> io::Result<()> {
        buffer.clear();
        let len = self.len(list)?;
        buffer.try_reserve_exact(len).map_err(io::Error::other)?;
        buffer.resize(len, 0);
        let mut remaining = buffer.as_mut_slice();
        let mut requests = Vec::with_capacity(self.ranges[list].len());
        for range in &self.ranges[list] {
            let (dest, tail) = remaining.split_at_mut(range.len);
            requests.push(ReadRequest::new(range.offset, dest));
            remaining = tail;
        }
        self.source.pread(&mut requests)
    }
}
