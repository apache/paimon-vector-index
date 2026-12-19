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

use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

pub(crate) const fn shared_mutex_bytes<T>() -> usize {
    // The standard mutex on Apple platforms allocates its pthread mutex
    // on first use, separately from the Arc and inline state.
    let backing = if cfg!(target_vendor = "apple") { 64 } else { 0 };
    size_of::<Mutex<T>>() + 2 * size_of::<usize>() + backing
}

/// Host allocator for retained index data. Implementations must be thread-safe.
/// On rejection return None. Optional caches fall back to streaming.
/// A required allocation returns an error.
///
/// # Safety
/// Each successful allocation must provide exclusive, writable storage of at least
/// the requested size and alignment, valid until the matching deallocation.
/// Deallocation may run on a different thread, after the reader has been dropped.
/// The allocator must not unwind or reenter the reader from a callback.
pub unsafe trait MemoryAllocator: Send + Sync {
    fn allocate(&self, size: usize, alignment: usize) -> Option<NonNull<u8>>;
    /// # Safety
    /// `ptr`, size and alignment must describe one outstanding allocation from self.
    unsafe fn deallocate(&self, ptr: NonNull<u8>, size: usize, alignment: usize);
}

/// Owns the allocator as well as its allocation. Moving an Arc to another query
/// does not reserve or release bytes. The final owner performs deallocation.
struct Allocation {
    ptr: NonNull<u8>,
    size: usize,
    alignment: usize,
    allocator: Arc<dyn MemoryAllocator>,
}

// The allocator contract permits cross-thread free. The buffer is only mutated
// through exclusive access while being built, and published after initialization.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Allocation {
    pub(crate) fn new(
        allocator: Arc<dyn MemoryAllocator>,
        size: usize,
        alignment: usize,
    ) -> Option<Self> {
        if size == 0 || size > isize::MAX as usize || !alignment.is_power_of_two() {
            return None;
        }
        let ptr = allocator.allocate(size, alignment)?;
        if ptr.as_ptr().align_offset(alignment) != 0 {
            // A broken host allocator must not cause unaligned typed accesses.
            unsafe { allocator.deallocate(ptr, size, alignment) };
            return None;
        }
        Some(Self {
            ptr,
            size,
            alignment,
            allocator,
        })
    }

    fn copy<T: Copy>(&mut self, offset: usize, values: &[T]) {
        let bytes = std::mem::size_of_val(values);
        assert!(offset <= self.size && bytes <= self.size - offset);
        assert_eq!(offset % std::mem::align_of::<T>(), 0);
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                self.ptr.as_ptr().add(offset).cast(),
                values.len(),
            )
        };
    }

    /// # Safety
    /// This region must previously have been initialized with values of T.
    unsafe fn slice<T>(&self, offset: usize, count: usize) -> &[T] {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("checked arena layout");
        assert!(offset <= self.size && bytes <= self.size - offset);
        assert_eq!(offset % std::mem::align_of::<T>(), 0);
        std::slice::from_raw_parts(self.ptr.as_ptr().add(offset).cast(), count)
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        unsafe {
            self.allocator
                .deallocate(self.ptr, self.size, self.alignment)
        };
    }
}

/// Immutable shared storage for retained arrays. Host-backed storage owns the
/// allocator and is released only when the last query/cache reference is dropped.
/// Mutation uses copy-on-write and is reserved for the reader construction phase.
#[derive(Clone)]
pub(crate) struct SharedBuffer<T: Copy> {
    storage: BufferStorage<T>,
}

#[derive(Clone)]
enum BufferStorage<T: Copy> {
    Heap(Arc<Vec<T>>),
    Host {
        allocation: Arc<Allocation>,
        len: usize,
        marker: std::marker::PhantomData<T>,
    },
}

impl<T: Copy> Default for SharedBuffer<T> {
    fn default() -> Self {
        Vec::new().into()
    }
}

impl<T: Copy> From<Vec<T>> for SharedBuffer<T> {
    fn from(values: Vec<T>) -> Self {
        Self {
            storage: BufferStorage::Heap(Arc::new(values)),
        }
    }
}

impl<T: Copy> std::ops::Deref for SharedBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match &self.storage {
            BufferStorage::Heap(values) => values,
            BufferStorage::Host {
                allocation, len, ..
            } => unsafe { allocation.slice(0, *len) },
        }
    }
}

impl<T: Copy> std::ops::DerefMut for SharedBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        if matches!(self.storage, BufferStorage::Host { .. }) {
            self.storage = BufferStorage::Heap(Arc::new(self.to_vec()));
        }
        match &mut self.storage {
            BufferStorage::Heap(values) => Arc::make_mut(values).as_mut_slice(),
            BufferStorage::Host { .. } => unreachable!(),
        }
    }
}

impl<T: Copy> SharedBuffer<T> {
    /// Admit host storage before initializing retained data. The exclusive buffer
    /// is published only after initialization succeeds; errors release it immediately.
    pub(crate) fn try_init_with(
        len: usize,
        value: T,
        allocator: &Option<Arc<dyn MemoryAllocator>>,
        initialize: impl FnOnce(&mut [T]) -> std::io::Result<()>,
    ) -> std::io::Result<Self> {
        let Some(allocator) = allocator
            .as_ref()
            .filter(|_| len != 0 && std::mem::size_of::<T>() != 0)
        else {
            let mut values = vec![value; len];
            initialize(&mut values)?;
            return Ok(values.into());
        };
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                "retained buffer size overflow",
            )
        })?;
        let allocation =
            Allocation::new(allocator.clone(), bytes, std::mem::align_of::<T>().max(16))
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::OutOfMemory,
                        "host rejected retained index allocation",
                    )
                })?;
        // SAFETY: this allocation is aligned, exclusively owned and large enough
        // for len elements. Initialize every element before creating a typed slice.
        // Copy types cannot panic or require destruction during initialization.
        let values = unsafe {
            let ptr = allocation.ptr.as_ptr().cast::<T>();
            for i in 0..len {
                ptr.add(i).write(value);
            }
            std::slice::from_raw_parts_mut(ptr, len)
        };
        initialize(values)?;
        Ok(Self {
            storage: BufferStorage::Host {
                allocation: Arc::new(allocation),
                len,
                marker: std::marker::PhantomData,
            },
        })
    }

    pub(crate) fn is_host_allocated(&self) -> bool {
        matches!(self.storage, BufferStorage::Host { .. })
    }

    pub(crate) fn allocator(&self) -> Option<Arc<dyn MemoryAllocator>> {
        match &self.storage {
            BufferStorage::Heap(_) => None,
            BufferStorage::Host { allocation, .. } => Some(allocation.allocator.clone()),
        }
    }

    // The owner charges the inline buffer. Its backing Arc also holds two
    // counters and the allocation descriptor or Vec header.
    pub(crate) fn backing_overhead(host: bool) -> usize {
        2 * size_of::<usize>()
            + if host {
                size_of::<Allocation>()
            } else {
                size_of::<Vec<T>>()
            }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        Self::backing_overhead(self.is_host_allocated()) + self.capacity() * size_of::<T>()
    }

    pub(crate) fn capacity(&self) -> usize {
        match &self.storage {
            BufferStorage::Heap(values) => values.capacity(),
            BufferStorage::Host { len, .. } => *len,
        }
    }

    pub(crate) fn retain_with(
        &mut self,
        allocator: &Option<Arc<dyn MemoryAllocator>>,
    ) -> std::io::Result<()> {
        let Some(allocator) = allocator else {
            return Ok(());
        };
        if self.is_empty() || matches!(self.storage, BufferStorage::Host { .. }) {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(&**self);
        let mut allocation =
            Allocation::new(allocator.clone(), bytes, std::mem::align_of::<T>().max(16))
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::OutOfMemory,
                        "host rejected retained index allocation",
                    )
                })?;
        allocation.copy(0, self);
        self.storage = BufferStorage::Host {
            allocation: Arc::new(allocation),
            len: self.len(),
            marker: std::marker::PhantomData,
        };
        Ok(())
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for SharedBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}
impl<T: Copy + PartialEq> PartialEq for SharedBuffer<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl<T: Copy + PartialEq> PartialEq<Vec<T>> for SharedBuffer<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        &**self == other.as_slice()
    }
}
impl<T: Copy + Eq> Eq for SharedBuffer<T> {}
impl<T: Copy> FromIterator<T> for SharedBuffer<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        iter.into_iter().collect::<Vec<_>>().into()
    }
}
impl<'a, T: Copy> IntoIterator for &'a SharedBuffer<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
