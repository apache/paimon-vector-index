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

use super::*;
use jni::sys::{jboolean, JNI_FALSE, JNI_TRUE};
use paimon_vindex_core::index::VectorIndexConcurrentSearcher;
use paimon_vindex_core::memory::MemoryAllocator;
use std::alloc::Layout;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub(crate) struct NativeMemoryPool {
    max_bytes: usize,
    allocated_bytes: AtomicUsize,
}

impl NativeMemoryPool {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            allocated_bytes: AtomicUsize::new(0),
        }
    }

    fn allocated_bytes(&self) -> usize {
        self.allocated_bytes.load(Ordering::Acquire)
    }

    fn try_reserve(&self, size: usize) -> bool {
        let mut current = self.allocated_bytes.load(Ordering::Relaxed);
        loop {
            let Some(next) = current.checked_add(size) else {
                return false;
            };
            if next > self.max_bytes {
                return false;
            }
            match self.allocated_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    fn release(&self, size: usize) {
        self.allocated_bytes.fetch_sub(size, Ordering::AcqRel);
    }
}

struct ScopedMemoryAllocator {
    pool: Arc<NativeMemoryPool>,
    retained_bytes: Arc<AtomicUsize>,
}

unsafe impl MemoryAllocator for ScopedMemoryAllocator {
    fn allocate(&self, size: usize, alignment: usize) -> Option<NonNull<u8>> {
        if size == 0 || !alignment.is_power_of_two() {
            return None;
        }
        let layout = Layout::from_size_align(size, alignment).ok()?;
        if !self.pool.try_reserve(size) {
            return None;
        }
        // SAFETY: `size > 0` and `layout` was validated by `Layout::from_size_align`.
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            self.pool.release(size);
            return None;
        };
        self.retained_bytes.fetch_add(size, Ordering::AcqRel);
        Some(ptr)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, size: usize, alignment: usize) {
        let layout = Layout::from_size_align_unchecked(size, alignment);
        std::alloc::dealloc(ptr.as_ptr(), layout);
        self.retained_bytes.fetch_sub(size, Ordering::AcqRel);
        self.pool.release(size);
    }
}

struct JniConcurrentSearcher {
    searcher: VectorIndexConcurrentSearcher<JniSeekableStream>,
    retained_bytes: Arc<AtomicUsize>,
}

fn deref_memory_pool(ptr: jlong) -> Option<&'static Arc<NativeMemoryPool>> {
    if ptr == 0 {
        None
    } else {
        Some(unsafe { &*(ptr as *const Arc<NativeMemoryPool>) })
    }
}

fn deref_concurrent_searcher(ptr: jlong) -> Option<&'static JniConcurrentSearcher> {
    if ptr == 0 {
        None
    } else {
        Some(unsafe { &*(ptr as *const JniConcurrentSearcher) })
    }
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_createMemoryPool(
    env: JNIEnv,
    _class: JClass,
    max_bytes: jlong,
) -> jlong {
    jni_call(env, |env| {
        if max_bytes < 0 {
            return throw_and_return(env, "memory pool max bytes must be non-negative");
        }
        let Ok(max_bytes) = usize::try_from(max_bytes) else {
            return throw_and_return(env, "memory pool max bytes exceed usize");
        };
        let pool = Arc::new(NativeMemoryPool::new(max_bytes));
        Box::into_raw(Box::new(pool)) as jlong
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_memoryPoolAllocatedBytes(
    env: JNIEnv,
    _class: JClass,
    ptr: jlong,
) -> jlong {
    jni_call(env, |env| {
        let Some(pool) = deref_memory_pool(ptr) else {
            return throw_and_return(env, "null native pointer (memory pool already freed?)");
        };
        i64::try_from(pool.allocated_bytes()).unwrap_or(i64::MAX)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_freeMemoryPool(
    env: JNIEnv,
    _class: JClass,
    ptr: jlong,
) {
    jni_call_void(env, |_env| {
        if ptr != 0 {
            unsafe {
                drop(Box::from_raw(ptr as *mut Arc<NativeMemoryPool>));
            }
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_readerSetMemoryPool(
    env: JNIEnv,
    _class: JClass,
    reader_ptr: jlong,
    pool_ptr: jlong,
) {
    jni_call_void(env, |env| {
        let Some(handle) = deref_reader_handle(reader_ptr) else {
            return throw_and_return(env, "null native pointer (reader already freed?)");
        };
        let Some(pool) = deref_memory_pool(pool_ptr) else {
            return throw_and_return(env, "null native pointer (memory pool already freed?)");
        };
        let allocator = Arc::new(ScopedMemoryAllocator {
            pool: pool.clone(),
            retained_bytes: handle.retained_bytes.clone(),
        });
        if let Err(e) = handle.reader.set_memory_allocator(allocator) {
            throw_and_return::<()>(env, &format!("set_memory_allocator: {e}"));
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_readerAllocatedBytes(
    env: JNIEnv,
    _class: JClass,
    reader_ptr: jlong,
) -> jlong {
    jni_call(env, |env| {
        let Some(handle) = deref_reader_handle(reader_ptr) else {
            return throw_and_return(env, "null native pointer (reader already freed?)");
        };
        i64::try_from(handle.retained_bytes.load(Ordering::Acquire)).unwrap_or(i64::MAX)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_readerPreload(
    env: JNIEnv,
    _class: JClass,
    reader_ptr: jlong,
) -> jboolean {
    jni_call(env, |env| {
        let Some(reader) = deref_reader(reader_ptr) else {
            return throw_and_return(env, "null native pointer (reader already freed?)");
        };
        match reader.preload() {
            Ok(true) => JNI_TRUE,
            Ok(false) => JNI_FALSE,
            Err(e) => throw_and_return(env, &format!("preload: {e}")),
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_createConcurrentSearcher(
    env: JNIEnv,
    _class: JClass,
    reader_ptr: jlong,
) -> jlong {
    jni_call(env, |env| {
        let Some(handle) = deref_reader_handle(reader_ptr) else {
            return throw_and_return(env, "null native pointer (reader already freed?)");
        };
        match handle.reader.concurrent_searcher() {
            Ok(Some(searcher)) => Box::into_raw(Box::new(JniConcurrentSearcher {
                searcher,
                retained_bytes: handle.retained_bytes.clone(),
            })) as jlong,
            Ok(None) => 0,
            Err(e) => throw_and_return(env, &format!("concurrent_searcher: {e}")),
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_concurrentSearcherMetadata(
    env: JNIEnv,
    _class: JClass,
    ptr: jlong,
) -> jobject {
    jni_call(env, |env| {
        let Some(handle) = deref_concurrent_searcher(ptr) else {
            return throw_and_return(
                env,
                "null native pointer (concurrent searcher already freed?)",
            );
        };
        build_metadata(env, handle.searcher.metadata())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_concurrentSearcherAllocatedBytes(
    env: JNIEnv,
    _class: JClass,
    ptr: jlong,
) -> jlong {
    jni_call(env, |env| {
        let Some(handle) = deref_concurrent_searcher(ptr) else {
            return throw_and_return(
                env,
                "null native pointer (concurrent searcher already freed?)",
            );
        };
        i64::try_from(handle.retained_bytes.load(Ordering::Acquire)).unwrap_or(i64::MAX)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_concurrentSearcherSearch(
    env: JNIEnv,
    _class: JClass,
    ptr: jlong,
    query: JFloatArray,
    params: JObject,
) -> jobject {
    jni_call(env, |env| {
        let Some(handle) = deref_concurrent_searcher(ptr) else {
            return throw_and_return(
                env,
                "null native pointer (concurrent searcher already freed?)",
            );
        };
        let params = match search_params(env, params) {
            Ok(params) => params,
            Err(e) => return throw_and_return(env, &e),
        };
        let query_buf = match read_float_array(env, &query, "query") {
            Ok(buf) => buf,
            Err(e) => return throw_and_return(env, &e),
        };
        let (ids, dists) = match handle.searcher.search(&query_buf, params, None) {
            Ok(result) => result,
            Err(e) => return throw_and_return(env, &format!("concurrent search: {e}")),
        };
        build_result(env, ids, dists)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_concurrentSearcherSearchWithRoaringFilter(
    env: JNIEnv,
    _class: JClass,
    ptr: jlong,
    query: JFloatArray,
    params: JObject,
    roaring_filter: JByteArray,
) -> jobject {
    jni_call(env, |env| {
        let Some(handle) = deref_concurrent_searcher(ptr) else {
            return throw_and_return(
                env,
                "null native pointer (concurrent searcher already freed?)",
            );
        };
        let params = match search_params(env, params) {
            Ok(params) => params,
            Err(e) => return throw_and_return(env, &e),
        };
        let query_buf = match read_float_array(env, &query, "query") {
            Ok(buf) => buf,
            Err(e) => return throw_and_return(env, &e),
        };
        let filter_bytes = match read_byte_array(env, roaring_filter) {
            Ok(bytes) => bytes,
            Err(e) => return throw_and_return(env, &e),
        };
        let (ids, dists) = match handle
            .searcher
            .search(&query_buf, params, Some(&filter_bytes))
        {
            Ok(result) => result,
            Err(e) => return throw_and_return(env, &format!("concurrent search_with_filter: {e}")),
        };
        build_result(env, ids, dists)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_concurrentSearcherSearchBatch(
    env: JNIEnv,
    _class: JClass,
    ptr: jlong,
    queries: JFloatArray,
    query_count: jint,
    params: JObject,
) -> jobject {
    jni_call(env, |env| {
        let Some(handle) = deref_concurrent_searcher(ptr) else {
            return throw_and_return(
                env,
                "null native pointer (concurrent searcher already freed?)",
            );
        };
        if query_count < 0 {
            return throw_and_return(env, &format!("invalid query count: {query_count}"));
        }
        let params = match search_params(env, params) {
            Ok(params) => params,
            Err(e) => return throw_and_return(env, &e),
        };
        let nq = query_count as usize;
        let query_buf = match read_float_array(env, &queries, "queries") {
            Ok(buf) => buf,
            Err(e) => return throw_and_return(env, &e),
        };
        let (ids, dists) = match handle.searcher.search_batch(&query_buf, nq, params, None) {
            Ok(result) => result,
            Err(e) => return throw_and_return(env, &format!("concurrent search_batch: {e}")),
        };
        build_batch_result(env, ids, dists, nq, params.top_k)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_concurrentSearcherSearchBatchWithRoaringFilter(
    env: JNIEnv,
    _class: JClass,
    ptr: jlong,
    queries: JFloatArray,
    query_count: jint,
    params: JObject,
    roaring_filter: JByteArray,
) -> jobject {
    jni_call(env, |env| {
        let Some(handle) = deref_concurrent_searcher(ptr) else {
            return throw_and_return(
                env,
                "null native pointer (concurrent searcher already freed?)",
            );
        };
        if query_count < 0 {
            return throw_and_return(env, &format!("invalid query count: {query_count}"));
        }
        let params = match search_params(env, params) {
            Ok(params) => params,
            Err(e) => return throw_and_return(env, &e),
        };
        let nq = query_count as usize;
        let query_buf = match read_float_array(env, &queries, "queries") {
            Ok(buf) => buf,
            Err(e) => return throw_and_return(env, &e),
        };
        let filter_bytes = match read_byte_array(env, roaring_filter) {
            Ok(bytes) => bytes,
            Err(e) => return throw_and_return(env, &e),
        };
        let (ids, dists) =
            match handle
                .searcher
                .search_batch(&query_buf, nq, params, Some(&filter_bytes))
            {
                Ok(result) => result,
                Err(e) => {
                    return throw_and_return(
                        env,
                        &format!("concurrent search_batch_with_filter: {e}"),
                    )
                }
            };
        build_batch_result(env, ids, dists, nq, params.top_k)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_apache_paimon_index_vector_VectorIndexNative_freeConcurrentSearcher(
    env: JNIEnv,
    _class: JClass,
    ptr: jlong,
) {
    jni_call_void(env, |_env| {
        if ptr != 0 {
            unsafe {
                drop(Box::from_raw(ptr as *mut JniConcurrentSearcher));
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_pool_enforces_limit_and_releases_on_dealloc() {
        let pool = Arc::new(NativeMemoryPool::new(1024));
        let retained = Arc::new(AtomicUsize::new(0));
        let allocator = ScopedMemoryAllocator {
            pool: pool.clone(),
            retained_bytes: retained.clone(),
        };
        let p1 = allocator.allocate(512, 16).expect("first 512B");
        assert_eq!(pool.allocated_bytes(), 512);
        assert_eq!(retained.load(Ordering::Acquire), 512);
        assert!(allocator.allocate(513, 16).is_none());
        let p2 = allocator.allocate(512, 64).expect("second 512B");
        assert_eq!(pool.allocated_bytes(), 1024);
        assert!(allocator.allocate(1, 16).is_none());
        unsafe {
            allocator.deallocate(p1, 512, 16);
            allocator.deallocate(p2, 512, 64);
        }
        assert_eq!(pool.allocated_bytes(), 0);
        assert_eq!(retained.load(Ordering::Acquire), 0);
    }
}
