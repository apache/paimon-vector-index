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

//! Explicit residency for immutable IVF posting lists.
//!
//! Keep the wire bytes so streamed lists, filtered searches and batch/range
//! scans use the same decoder and scoring path as the original input.
use crate::index::VectorIndexReader;
use crate::io::{ReadRequest, SeekRead};
use std::io;
use std::sync::{Arc, OnceLock};

const CHUNK_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Default)]
pub(crate) struct Preload {
    pub(crate) budget: usize,
    image: Option<Arc<OnceLock<Image>>>,
}

struct Image {
    start: u64,
    bytes: crate::memory::SharedBuffer<u8>,
}

#[derive(Default)]
pub(crate) struct ListSpan {
    start: Option<u64>,
    end: u64,
}

fn invalid_span() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid IVF posting-list extent",
    )
}

impl ListSpan {
    pub(crate) fn new(
        offsets: &[i64],
        mut payload_len: impl FnMut(usize) -> io::Result<usize>,
    ) -> io::Result<Self> {
        let mut span = Self::default();
        for (list, &offset) in offsets.iter().enumerate() {
            let len = payload_len(list)?;
            if len == 0 {
                continue;
            }
            let offset = u64::try_from(offset).map_err(|_| invalid_span())?;
            span.start = Some(span.start.map_or(offset, |start| start.min(offset)));
            span.end = span
                .end
                .max(offset.checked_add(len as u64).ok_or_else(invalid_span)?);
        }
        Ok(span)
    }
}

impl Preload {
    fn image(&self) -> Option<&Image> {
        self.image.as_ref()?.get()
    }

    pub(crate) fn is_loaded(&self) -> bool {
        self.image().is_some()
    }

    pub(crate) fn share_with(&mut self, other: &mut Self) {
        other.image = Some(self.image.get_or_insert_with(Arc::default).clone());
    }

    pub(crate) fn detach_unloaded(&mut self) {
        // A future image must describe the same list metadata as its readers.
        if !self.is_loaded() {
            self.image = None;
        }
    }

    pub(crate) fn load<R: SeekRead>(
        &mut self,
        input: &mut R,
        span: ListSpan,
        metadata: usize,
        allocator: &Option<Arc<dyn crate::memory::MemoryAllocator>>,
        resize_cache: impl FnOnce(usize),
    ) -> io::Result<bool> {
        if self.is_loaded() {
            return Ok(true);
        }
        let start = span.start.unwrap_or(0);
        let len = usize::try_from(span.end - start).map_err(|_| invalid_span())?;
        let overhead = size_of::<OnceLock<Image>>()
            + 2 * size_of::<usize>()
            + crate::memory::SharedBuffer::<u8>::backing_overhead(allocator.is_some() && len != 0);
        let Some(available) = self.budget.saturating_sub(metadata).checked_sub(overhead) else {
            return Ok(false);
        };
        if len > available {
            return Ok(false);
        }
        let mut read = |bytes: &mut [u8]| -> io::Result<()> {
            let mut pos = start;
            for chunk in bytes.chunks_mut(CHUNK_BYTES) {
                input.pread(&mut [ReadRequest::new(pos, chunk)])?;
                pos += chunk.len() as u64;
            }
            Ok(())
        };
        let bytes = if allocator.is_some() {
            let mut admitted = false;
            let image = crate::memory::SharedBuffer::try_init_with(len, 0, allocator, |bytes| {
                admitted = true;
                read(bytes)
            });
            // Only allocation refusal is optional. Propagate I/O failures,
            // including OutOfMemory returned by an input callback.
            if !admitted {
                return Ok(false);
            }
            image?
        } else {
            let mut bytes = Vec::new();
            if bytes.try_reserve_exact(len).is_err() || bytes.capacity() > available {
                return Ok(false);
            }
            bytes.resize(len, 0);
            read(&mut bytes)?;
            bytes.into()
        };
        // Charge the image and shrink the decoded cache before concurrent
        // readers can use the image. Failed reads leave both unchanged.
        self.budget = available - bytes.capacity();
        resize_cache(self.budget);
        self.image
            .get_or_insert_with(Arc::default)
            .get_or_init(|| Image { start, bytes });
        Ok(true)
    }

    pub(crate) fn read(&self, ranges: &mut [ReadRequest<'_>]) -> io::Result<bool> {
        let Some(image) = self.image() else {
            return Ok(false);
        };
        for range in ranges {
            if range.buf.is_empty() {
                continue;
            }
            let offset = range
                .pos
                .checked_sub(image.start)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(invalid_span)?;
            let end = offset
                .checked_add(range.buf.len())
                .ok_or_else(invalid_span)?;
            range
                .buf
                .copy_from_slice(image.bytes.get(offset..end).ok_or_else(invalid_span)?);
        }
        Ok(true)
    }
}

impl<R: SeekRead> VectorIndexReader<R> {
    /// Load all IVF posting lists within the reader's memory budget.
    ///
    /// Success is idempotent. Returns false for DiskANN, which has a separate
    /// warm-up policy, or when the image cannot be admitted. In either case
    /// the reader remains usable. Input errors are returned and can be retried.
    /// This does not enable IVF-PQ precomputed scoring.
    pub fn preload(&mut self) -> io::Result<bool> {
        match self {
            Self::IvfFlat(r) => r.preload_lists(),
            Self::IvfPq(r) => r.preload_lists(),
            Self::IvfSq(r) => r.preload_lists(),
            Self::IvfRq(r) => r.preload_lists(),
            Self::DiskAnn(_) => Ok(false),
        }
    }
}
