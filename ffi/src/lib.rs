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

#![allow(clippy::missing_safety_doc)]

mod range;
pub use range::*;

#[cfg(test)]
mod range_tests;

use paimon_vindex_core::distance::MetricType;
use paimon_vindex_core::index::{
    IvfPqBatchTableReuseMode, SearchWidth, VectorIndexConcurrentSearcher, VectorIndexConfig,
    VectorIndexMetadata, VectorIndexReadPlan, VectorIndexReader, VectorIndexReaderOptions,
    VectorIndexTrainer, VectorIndexTraining, VectorIndexWriter, VectorSearchParams,
    DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES,
};
use paimon_vindex_core::io::{ReadRequest, SeekRead, SeekReadCapabilities, SeekWrite};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::io;
use std::mem::{offset_of, size_of};
use std::os::raw::{c_char, c_int, c_void};
use std::panic::{self, AssertUnwindSafe};
use std::{ptr, slice};

pub const PAIMON_VINDEX_INDEX_TYPE_IVF_FLAT: u32 = 0;
pub const PAIMON_VINDEX_INDEX_TYPE_IVF_PQ: u32 = 1;
pub const PAIMON_VINDEX_INDEX_TYPE_IVF_RQ: u32 = 4;
pub const PAIMON_VINDEX_INDEX_TYPE_DISKANN: u32 = 5;
pub const PAIMON_VINDEX_INDEX_TYPE_IVF_SQ: u32 = 6;

pub const PAIMON_VINDEX_METRIC_L2: u32 = 0;
pub const PAIMON_VINDEX_METRIC_INNER_PRODUCT: u32 = 1;
pub const PAIMON_VINDEX_METRIC_COSINE: u32 = 2;

pub const PAIMON_VINDEX_SEARCH_WIDTH_AUTO: u32 = 0;
pub const PAIMON_VINDEX_SEARCH_WIDTH_IVF_NPROBE: u32 = 1;
pub const PAIMON_VINDEX_SEARCH_WIDTH_DISKANN_L_SEARCH: u32 = 2;

pub const PAIMON_VINDEX_SEARCH_STRATEGY_NOT_EXECUTED: u64 = 0;
pub const PAIMON_VINDEX_SEARCH_STRATEGY_IVF: u64 = 1;
pub const PAIMON_VINDEX_SEARCH_STRATEGY_DISKANN_GRAPH: u64 = 2;
pub const PAIMON_VINDEX_SEARCH_STRATEGY_FILTERED_EXHAUSTIVE: u64 = 3;
pub const PAIMON_VINDEX_SEARCH_STRATEGY_GRAPH_THEN_EXHAUSTIVE: u64 = 4;
pub const PAIMON_VINDEX_SEARCH_STRATEGY_MIXED: u64 = 5;
pub const PAIMON_VINDEX_SEARCH_FALLBACK_NONE: u64 = 0;
pub const PAIMON_VINDEX_SEARCH_FALLBACK_INSUFFICIENT_RESULTS: u64 = 1;

pub const PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_OFF: u32 = 0;
pub const PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_ON: u32 = 1;
pub const PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_AUTO: u32 = 2;
pub const PAIMON_VINDEX_DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES: usize = 512 * 1024 * 1024;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_error(msg: impl Into<String>) {
    let msg = msg.into().replace('\0', "\\0");
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = CString::new(msg).ok();
    });
}

fn panic_message(e: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = e.downcast_ref::<String>() {
        format!("native panic: {}", s)
    } else if let Some(s) = e.downcast_ref::<&str>() {
        format!("native panic: {}", s)
    } else {
        "native panic: unknown".to_string()
    }
}

fn ffi_status<F>(f: F) -> c_int
where
    F: FnOnce() -> Result<(), String>,
{
    match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_error(e);
            -1
        }
        Err(e) => {
            set_error(panic_message(&e));
            -1
        }
    }
}

fn ffi_ptr<T, F>(f: F) -> *mut T
where
    F: FnOnce() -> Result<*mut T, String>,
{
    match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => value,
        Ok(Err(e)) => {
            set_error(e);
            ptr::null_mut()
        }
        Err(e) => {
            set_error(panic_message(&e));
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn paimon_vindex_last_error() -> *const c_char {
    LAST_ERROR.with(|e| match &*e.borrow() {
        Some(msg) => msg.as_ptr(),
        None => ptr::null(),
    })
}

// ======================== IO callbacks ========================

#[repr(C)]
pub struct PaimonVindexOutputFile {
    pub ctx: *mut c_void,
    pub write_fn: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize) -> c_int>,
    pub flush_fn: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    pub get_pos_fn: Option<unsafe extern "C" fn(*mut c_void) -> i64>,
}

struct FfiOutputFile {
    raw: PaimonVindexOutputFile,
    pos: u64,
}

unsafe impl Send for FfiOutputFile {}

impl FfiOutputFile {
    fn flush(&mut self) -> io::Result<()> {
        if let Some(flush_fn) = self.raw.flush_fn {
            let result = unsafe { flush_fn(self.raw.ctx) };
            if result != 0 {
                return Err(io::Error::other("flush callback failed"));
            }
        }
        Ok(())
    }
}

impl SeekWrite for FfiOutputFile {
    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        if let Some(write_fn) = self.raw.write_fn {
            let result = unsafe { write_fn(self.raw.ctx, buf.as_ptr(), buf.len()) };
            if result != 0 {
                return Err(io::Error::other("write callback failed"));
            }
            self.pos = self
                .pos
                .checked_add(buf.len() as u64)
                .ok_or_else(|| io::Error::other("output position overflow"))?;
            Ok(())
        } else {
            Err(io::Error::other("write_fn is null"))
        }
    }

    fn pos(&self) -> u64 {
        if let Some(get_pos_fn) = self.raw.get_pos_fn {
            let pos = unsafe { get_pos_fn(self.raw.ctx) };
            if pos >= 0 {
                return pos as u64;
            }
        }
        self.pos
    }
}

#[repr(C)]
pub struct PaimonVindexReadRequest {
    /// Absolute byte offset in the input file.
    pub offset: u64,
    /// Destination buffer that the callback must fill before returning.
    pub buf: *mut u8,
    /// Destination buffer length in bytes.
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PaimonVindexInputFile {
    pub ctx: *mut c_void,
    /// Reads every request in the batch, preferably concurrently.
    ///
    /// DiskANN batch search may invoke this callback concurrently from multiple
    /// threads. The callback and `ctx` must therefore be thread-safe.
    ///
    /// Request descriptors and their buffers are valid only for the duration of
    /// the callback and must not be retained by the implementation.
    pub read_ranges_fn:
        Option<unsafe extern "C" fn(*mut c_void, *mut PaimonVindexReadRequest, usize) -> c_int>,
    /// Estimated latency of one random read in nanoseconds, or zero to let
    /// DiskANN use the mandatory header read as its measurement.
    pub estimated_random_read_latency_nanos: u64,
    /// Zero means unspecified for the remaining capability fields.
    pub preferred_window_bytes: usize,
    pub max_ranges_per_read: usize,
}

struct FfiInputFile {
    raw: PaimonVindexInputFile,
}

unsafe impl Send for FfiInputFile {}
// Shared access only copies immutable callback descriptors. The shared
// searcher requires the caller to support concurrent positional reads.
unsafe impl Sync for FfiInputFile {}

impl SeekRead for FfiInputFile {
    fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        if let Some(read_ranges_fn) = self.raw.read_ranges_fn {
            let mut requests = ranges
                .iter_mut()
                .map(|range| PaimonVindexReadRequest {
                    offset: range.pos,
                    buf: range.buf.as_mut_ptr(),
                    len: range.buf.len(),
                })
                .collect::<Vec<_>>();
            let result =
                unsafe { read_ranges_fn(self.raw.ctx, requests.as_mut_ptr(), requests.len()) };
            if result != 0 {
                return Err(io::Error::other("read_ranges callback failed"));
            }
            Ok(())
        } else {
            Err(io::Error::other("read_ranges_fn is null"))
        }
    }

    fn try_clone_reader(&self) -> io::Result<Option<Self>> {
        Ok(Some(Self { raw: self.raw }))
    }

    fn read_capabilities(&self) -> SeekReadCapabilities {
        SeekReadCapabilities {
            estimated_random_read_latency_nanos: self.raw.estimated_random_read_latency_nanos,
            preferred_window_bytes: self.raw.preferred_window_bytes,
            max_ranges_per_pread: self.raw.max_ranges_per_read,
        }
    }
}

// ======================== Common structs ========================

#[repr(C)]
pub struct PaimonVindexMetadata {
    pub index_type: u32,
    pub dimension: usize,
    pub nlist: usize,
    pub metric: u32,
    pub total_vectors: i64,
    pub pq_m: usize,
    pub pq_bits: usize,
    pub rq_bits: usize,
    pub diskann_max_degree: usize,
    pub diskann_build_search_list_size: usize,
    pub diskann_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PaimonVindexSearchParams {
    pub top_k: usize,
    pub search_width: u32,
    pub width: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PaimonVindexSearchParamsV2 {
    pub top_k: usize,
    pub search_width: u32,
    pub width: usize,
    pub ivfpq_batch_table_reuse: u32,
    pub ivfpq_batch_table_reuse_max_bytes: usize,
}

/// Per-call top-K statistics. Widths are batch maxima; counters sum all work.
/// Strategy: 0 not executed, 1 IVF, 2 DiskANN graph, 3 filtered exhaustive,
/// 4 graph then exhaustive, 5 mixed. Fallback: 0 none, 1 insufficient results.
/// search_width: 0 not executed, 1 IVF nprobe, 2 DiskANN search-list size.
/// Read bytes/ranges are requests to the adapter, including lazy initialization.
/// Candidates: IVF rows before filtering; DiskANN PQ evaluations.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PaimonVindexSearchStats {
    pub query_count: u64,
    pub search_width: u64,
    pub initial_width: u64,
    pub effective_width: u64,
    pub candidate_count: u64,
    pub strategy: u64,
    pub fallback_reason: u64,
    pub read_calls: u64,
    pub read_ranges: u64,
    pub read_bytes: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

/// Extensible search parameters passed by pointer.
///
/// Callers must set `struct_size` to the exact end of the last initialized
/// field, not `size_of` the allocation. Future versions may append fields;
/// readers use `struct_size` to default fields that are not present and ignore
/// unknown trailing fields.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PaimonVindexSearchParamsEx {
    pub struct_size: usize,
    pub top_k: usize,
    pub search_width: u32,
    pub width: usize,
    /// Zero leaves the automatic IVF filter expansion uncapped.
    pub max_initial_filter_expansion_factor: usize,
    pub ivfpq_batch_table_reuse: u32,
    pub ivfpq_batch_table_reuse_max_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PaimonVindexReaderOptions {
    pub memory_budget_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PaimonVindexReadPlan {
    pub random_read_latency_nanos: u64,
    pub window_bytes: usize,
    pub max_ranges_per_read: usize,
    pub graph_beam_width: usize,
    pub filtered_graph_beam_width: usize,
    pub adjacency_preload_bytes: usize,
    pub adjacency_cache_bytes: usize,
    pub raw_vector_cache_bytes: usize,
    pub memory_budget_bytes: usize,
}

/// Thread-safe host allocator. Rust retains ctx once on successful validation,
/// releases it when the last reader/allocation owner disappears, and
/// invokes free with the exact allocation size/alignment, possibly on another thread.
/// No callback may throw or unwind across the C ABI. Null allocate means admission denied.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PaimonVindexMemoryAllocator {
    pub ctx: *mut c_void,
    pub allocate: Option<unsafe extern "C" fn(*mut c_void, usize, usize) -> *mut u8>,
    pub free: Option<unsafe extern "C" fn(*mut c_void, *mut u8, usize, usize)>,
    pub retain: Option<unsafe extern "C" fn(*mut c_void)>,
    pub release: Option<unsafe extern "C" fn(*mut c_void)>,
}

struct ForeignAllocator(PaimonVindexMemoryAllocator);
// Safety is part of the documented C callback contract; context lifetime is
// retained once, then shared through Rust Arc until all owners are gone.
unsafe impl Send for ForeignAllocator {}
unsafe impl Sync for ForeignAllocator {}
unsafe impl paimon_vindex_core::memory::MemoryAllocator for ForeignAllocator {
    fn allocate(&self, size: usize, alignment: usize) -> Option<ptr::NonNull<u8>> {
        ptr::NonNull::new(unsafe { self.0.allocate.unwrap()(self.0.ctx, size, alignment) })
    }
    unsafe fn deallocate(&self, p: ptr::NonNull<u8>, size: usize, alignment: usize) {
        self.0.free.unwrap()(self.0.ctx, p.as_ptr(), size, alignment);
    }
}
impl Drop for ForeignAllocator {
    fn drop(&mut self) {
        unsafe { self.0.release.unwrap()(self.0.ctx) };
    }
}

pub struct PaimonVindexTrainerHandle {
    inner: Option<VectorIndexTrainer>,
}

pub struct PaimonVindexTrainingHandle {
    inner: Option<VectorIndexTraining>,
}

pub struct PaimonVindexWriterHandle {
    inner: VectorIndexWriter,
}

pub struct PaimonVindexReaderHandle {
    inner: VectorIndexReader<FfiInputFile>,
}

fn metadata_to_ffi(metadata: VectorIndexMetadata) -> PaimonVindexMetadata {
    let (diskann_max_degree, diskann_build_search_list_size, diskann_alpha) = metadata
        .diskann
        .map(|d| (d.max_degree, d.build_search_list_size, d.alpha))
        .unwrap_or((0, 0, 0.0));
    PaimonVindexMetadata {
        index_type: metadata.index_type as u32,
        dimension: metadata.dimension,
        nlist: metadata.nlist,
        metric: metric_code(metadata.metric),
        total_vectors: metadata.total_vectors,
        pq_m: metadata.pq_m.unwrap_or(0),
        pq_bits: metadata.pq_bits.unwrap_or(0),
        rq_bits: metadata.rq_bits.unwrap_or(0),
        diskann_max_degree,
        diskann_build_search_list_size,
        diskann_alpha,
    }
}

fn read_plan_to_ffi(plan: VectorIndexReadPlan) -> PaimonVindexReadPlan {
    PaimonVindexReadPlan {
        random_read_latency_nanos: plan.random_read_latency_nanos,
        window_bytes: plan.window_bytes,
        max_ranges_per_read: plan.max_ranges_per_read,
        graph_beam_width: plan.graph_beam_width,
        filtered_graph_beam_width: plan.filtered_graph_beam_width,
        adjacency_preload_bytes: plan.adjacency_preload_bytes,
        adjacency_cache_bytes: plan.adjacency_cache_bytes,
        raw_vector_cache_bytes: plan.raw_vector_cache_bytes,
        memory_budget_bytes: plan.memory_budget_bytes,
    }
}

fn metric_code(metric: MetricType) -> u32 {
    match metric {
        MetricType::L2 => PAIMON_VINDEX_METRIC_L2,
        MetricType::InnerProduct => PAIMON_VINDEX_METRIC_INNER_PRODUCT,
        MetricType::Cosine => PAIMON_VINDEX_METRIC_COSINE,
    }
}

unsafe fn options_from_raw(
    keys: *const *const c_char,
    values: *const *const c_char,
    len: usize,
) -> Result<HashMap<String, String>, String> {
    if len > 0 && (keys.is_null() || values.is_null()) {
        return Err("option keys or values pointer is null".to_string());
    }
    let key_ptrs = if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(keys, len) }
    };
    let value_ptrs = if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(values, len) }
    };
    let mut options = HashMap::with_capacity(len);
    for idx in 0..len {
        let key_ptr = key_ptrs[idx];
        let value_ptr = value_ptrs[idx];
        if key_ptr.is_null() {
            return Err(format!("option key {} is null", idx));
        }
        if value_ptr.is_null() {
            return Err(format!("option value {} is null", idx));
        }
        let key = unsafe { CStr::from_ptr(key_ptr) }
            .to_str()
            .map_err(|_| format!("option key {} contains invalid UTF-8", idx))?
            .to_string();
        let value = unsafe { CStr::from_ptr(value_ptr) }
            .to_str()
            .map_err(|_| format!("option value {} contains invalid UTF-8", idx))?
            .to_string();
        if options.insert(key.clone(), value).is_some() {
            return Err(format!("duplicate option key '{}'", key));
        }
    }
    Ok(options)
}

unsafe fn writer_mut<'a>(
    handle: *mut PaimonVindexWriterHandle,
) -> Result<&'a mut PaimonVindexWriterHandle, String> {
    if handle.is_null() {
        Err("null writer handle".to_string())
    } else {
        Ok(unsafe { &mut *handle })
    }
}

unsafe fn trainer_mut<'a>(
    handle: *mut PaimonVindexTrainerHandle,
) -> Result<&'a mut PaimonVindexTrainerHandle, String> {
    if handle.is_null() {
        Err("null trainer handle".to_string())
    } else {
        Ok(unsafe { &mut *handle })
    }
}

unsafe fn trainer_ref<'a>(
    handle: *const PaimonVindexTrainerHandle,
) -> Result<&'a PaimonVindexTrainerHandle, String> {
    if handle.is_null() {
        Err("null trainer handle".to_string())
    } else {
        Ok(unsafe { &*handle })
    }
}

unsafe fn training_mut<'a>(
    handle: *mut PaimonVindexTrainingHandle,
) -> Result<&'a mut PaimonVindexTrainingHandle, String> {
    if handle.is_null() {
        Err("null training handle".to_string())
    } else {
        Ok(unsafe { &mut *handle })
    }
}

unsafe fn reader_mut<'a>(
    handle: *mut PaimonVindexReaderHandle,
) -> Result<&'a mut PaimonVindexReaderHandle, String> {
    if handle.is_null() {
        Err("null reader handle".to_string())
    } else {
        Ok(unsafe { &mut *handle })
    }
}

unsafe fn reader_ref<'a>(
    handle: *const PaimonVindexReaderHandle,
) -> Result<&'a PaimonVindexReaderHandle, String> {
    if handle.is_null() {
        Err("null reader handle".to_string())
    } else {
        Ok(unsafe { &*handle })
    }
}

unsafe fn writer_ref<'a>(
    handle: *const PaimonVindexWriterHandle,
) -> Result<&'a PaimonVindexWriterHandle, String> {
    if handle.is_null() {
        Err("null writer handle".to_string())
    } else {
        Ok(unsafe { &*handle })
    }
}

fn checked_len(a: usize, b: usize, name: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{} length overflow", name))
}

fn validate_slice_layout<T>(ptr: *const T, len: usize, name: &str) -> Result<(), String> {
    if len
        .checked_mul(size_of::<T>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(format!("{name} byte length overflow"));
    }
    if !ptr.is_aligned() {
        return Err(format!("{name} pointer is not aligned"));
    }
    Ok(())
}

unsafe fn const_slice<'a, T>(ptr: *const T, len: usize, name: &str) -> Result<&'a [T], String> {
    if len == 0 {
        Ok(&[])
    } else if ptr.is_null() {
        Err(format!("{} pointer is null", name))
    } else {
        validate_slice_layout(ptr, len, name)?;
        Ok(unsafe { slice::from_raw_parts(ptr, len) })
    }
}

unsafe fn mut_slice<'a, T>(ptr: *mut T, len: usize, name: &str) -> Result<&'a mut [T], String> {
    if len == 0 {
        Ok(&mut [])
    } else if ptr.is_null() {
        Err(format!("{} pointer is null", name))
    } else {
        validate_slice_layout(ptr, len, name)?;
        Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
    }
}

fn copy_search_result(
    ids: &[i64],
    distances: &[f32],
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
    expected_len: usize,
) -> Result<(), String> {
    if ids.len() != expected_len || distances.len() != expected_len {
        return Err(format!(
            "native result length mismatch: ids={}, distances={}, expected={}",
            ids.len(),
            distances.len(),
            expected_len
        ));
    }
    if result_len < expected_len {
        return Err(format!(
            "result buffers length {} is smaller than required {}",
            result_len, expected_len
        ));
    }
    let out_ids = unsafe { mut_slice(out_ids, expected_len, "out_ids") }?;
    let out_distances = unsafe { mut_slice(out_distances, expected_len, "out_distances") }?;
    out_ids.copy_from_slice(ids);
    out_distances.copy_from_slice(distances);
    Ok(())
}

fn search_params_from_ffi(params: PaimonVindexSearchParams) -> Result<VectorSearchParams, String> {
    let search_width = match params.search_width {
        PAIMON_VINDEX_SEARCH_WIDTH_AUTO => SearchWidth::Auto,
        PAIMON_VINDEX_SEARCH_WIDTH_IVF_NPROBE => SearchWidth::IvfNProbe,
        PAIMON_VINDEX_SEARCH_WIDTH_DISKANN_L_SEARCH => SearchWidth::DiskAnnLSearch,
        value => return Err(format!("invalid search width type: {value}")),
    };
    if search_width == SearchWidth::Auto && params.width != 0 {
        return Err("automatic search width must have width=0".to_string());
    }
    Ok(VectorSearchParams {
        top_k: params.top_k,
        search_width,
        width: params.width,
        max_initial_filter_expansion_factor: None,
        ivfpq_batch_table_reuse: IvfPqBatchTableReuseMode::Auto,
        ivfpq_batch_table_reuse_max_bytes: DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES,
    })
}

fn search_params_v2_from_ffi(
    params: PaimonVindexSearchParamsV2,
) -> Result<VectorSearchParams, String> {
    let mut result = search_params_from_ffi(PaimonVindexSearchParams {
        top_k: params.top_k,
        search_width: params.search_width,
        width: params.width,
    })?;
    result.ivfpq_batch_table_reuse = match params.ivfpq_batch_table_reuse {
        PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_OFF => IvfPqBatchTableReuseMode::Off,
        PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_ON => IvfPqBatchTableReuseMode::On,
        PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_AUTO => IvfPqBatchTableReuseMode::Auto,
        value => return Err(format!("invalid IVF-PQ batch table reuse mode: {value}")),
    };
    if params.ivfpq_batch_table_reuse_max_bytes == 0 {
        return Err("IVF-PQ batch table reuse max bytes must be positive".to_string());
    }
    result.ivfpq_batch_table_reuse_max_bytes = params.ivfpq_batch_table_reuse_max_bytes;
    Ok(result)
}

/// Reads an optional field from an append-only FFI structure.
///
/// # Safety
///
/// `params` must point to at least `struct_size` readable bytes. `offset` must
/// identify a field with C layout and type `T` in that allocation.
unsafe fn search_params_ex_field<T: Copy>(
    params: *const PaimonVindexSearchParamsEx,
    struct_size: usize,
    offset: usize,
    default: T,
) -> T {
    let Some(field_end) = offset.checked_add(size_of::<T>()) else {
        return default;
    };
    if field_end > struct_size {
        return default;
    }
    // SAFETY: The caller guarantees that `params` covers `struct_size`
    // readable bytes, and the bounds check above proves that this field lies
    // within that region. Unaligned reads support C layouts with padding.
    unsafe { ptr::read_unaligned(params.cast::<u8>().add(offset).cast::<T>()) }
}

/// Converts an append-only C search-parameter structure.
///
/// # Safety
///
/// `params` must be null or point to a readable allocation whose first
/// `usize` contains its actual byte size.
unsafe fn search_params_ex_from_ffi(
    params: *const PaimonVindexSearchParamsEx,
) -> Result<VectorSearchParams, String> {
    if params.is_null() {
        return Err("search params pointer is null".to_string());
    }
    // SAFETY: The function contract requires the first `usize` to be readable.
    let struct_size = unsafe { ptr::read_unaligned(params.cast::<usize>()) };
    let required_size = offset_of!(PaimonVindexSearchParamsEx, width) + size_of::<usize>();
    if struct_size < required_size {
        return Err(format!(
            "search params struct size {} is smaller than required {}",
            struct_size, required_size
        ));
    }

    let top_k = unsafe {
        search_params_ex_field(
            params,
            struct_size,
            offset_of!(PaimonVindexSearchParamsEx, top_k),
            0,
        )
    };
    let search_width = unsafe {
        search_params_ex_field(
            params,
            struct_size,
            offset_of!(PaimonVindexSearchParamsEx, search_width),
            PAIMON_VINDEX_SEARCH_WIDTH_AUTO,
        )
    };
    let width = unsafe {
        search_params_ex_field(
            params,
            struct_size,
            offset_of!(PaimonVindexSearchParamsEx, width),
            0,
        )
    };
    let mut result = search_params_from_ffi(PaimonVindexSearchParams {
        top_k,
        search_width,
        width,
    })?;

    let max_initial_filter_expansion_factor = unsafe {
        search_params_ex_field(
            params,
            struct_size,
            offset_of!(
                PaimonVindexSearchParamsEx,
                max_initial_filter_expansion_factor
            ),
            0,
        )
    };
    result.max_initial_filter_expansion_factor =
        (max_initial_filter_expansion_factor != 0).then_some(max_initial_filter_expansion_factor);

    let reuse_mode = unsafe {
        search_params_ex_field(
            params,
            struct_size,
            offset_of!(PaimonVindexSearchParamsEx, ivfpq_batch_table_reuse),
            PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_AUTO,
        )
    };
    result.ivfpq_batch_table_reuse = match reuse_mode {
        PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_OFF => IvfPqBatchTableReuseMode::Off,
        PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_ON => IvfPqBatchTableReuseMode::On,
        PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_AUTO => IvfPqBatchTableReuseMode::Auto,
        value => return Err(format!("invalid IVF-PQ batch table reuse mode: {value}")),
    };
    result.ivfpq_batch_table_reuse_max_bytes = unsafe {
        search_params_ex_field(
            params,
            struct_size,
            offset_of!(
                PaimonVindexSearchParamsEx,
                ivfpq_batch_table_reuse_max_bytes
            ),
            DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES,
        )
    };
    if result.ivfpq_batch_table_reuse_max_bytes == 0 {
        return Err("IVF-PQ batch table reuse max bytes must be positive".to_string());
    }
    Ok(result)
}

// ======================== Trainer / Writer ========================

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_trainer_open(
    keys: *const *const c_char,
    values: *const *const c_char,
    num_options: usize,
) -> *mut PaimonVindexTrainerHandle {
    ffi_ptr(|| {
        let options = unsafe { options_from_raw(keys, values, num_options) }?;
        let config = VectorIndexConfig::from_options(&options)
            .map_err(|e| format!("invalid vector index options: {}", e))?;
        let trainer =
            VectorIndexTrainer::new(config).map_err(|e| format!("create trainer: {}", e))?;
        Ok(Box::into_raw(Box::new(PaimonVindexTrainerHandle {
            inner: Some(trainer),
        })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_trainer_free(handle: *mut PaimonVindexTrainerHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_trainer_dimension(
    handle: *const PaimonVindexTrainerHandle,
    out: *mut usize,
) -> c_int {
    ffi_status(|| {
        if out.is_null() {
            return Err("out pointer is null".to_string());
        }
        let handle = unsafe { trainer_ref(handle) }?;
        let trainer = handle
            .inner
            .as_ref()
            .ok_or_else(|| "trainer has already finished".to_string())?;
        unsafe {
            *out = trainer.dimension();
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_trainer_add_training_vectors(
    handle: *mut PaimonVindexTrainerHandle,
    data: *const f32,
    vector_count: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { trainer_mut(handle) }?;
        let trainer = handle
            .inner
            .as_mut()
            .ok_or_else(|| "trainer has already finished".to_string())?;
        let len = checked_len(vector_count, trainer.dimension(), "training data")?;
        let data = unsafe { const_slice(data, len, "data") }?;
        trainer
            .add_training_vectors_mut(data, vector_count)
            .map(|_| ())
            .map_err(|e| format!("add training vectors: {}", e))
    })
}

/// Finishes training and consumes the trainer's internal state, but does not free `handle`.
/// Callers must still call `paimon_vindex_trainer_free(handle)` after this returns.
#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_trainer_finish(
    handle: *mut PaimonVindexTrainerHandle,
) -> *mut PaimonVindexTrainingHandle {
    ffi_ptr(|| {
        let handle = unsafe { trainer_mut(handle) }?;
        let trainer = handle
            .inner
            .take()
            .ok_or_else(|| "trainer has already finished".to_string())?;
        let training = trainer
            .finish()
            .map_err(|e| format!("finish training: {}", e))?;
        Ok(Box::into_raw(Box::new(PaimonVindexTrainingHandle {
            inner: Some(training),
        })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_training_free(handle: *mut PaimonVindexTrainingHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Opens a writer by consuming the training state inside `training`, but does not free the handle.
/// Callers must still call `paimon_vindex_training_free(training)` after this returns.
#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_writer_open(
    training: *mut PaimonVindexTrainingHandle,
) -> *mut PaimonVindexWriterHandle {
    ffi_ptr(|| {
        let training = unsafe { training_mut(training) }?;
        let training = training
            .inner
            .take()
            .ok_or_else(|| "training has already been consumed".to_string())?;
        Ok(Box::into_raw(Box::new(PaimonVindexWriterHandle {
            inner: VectorIndexWriter::new(training),
        })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_writer_free(handle: *mut PaimonVindexWriterHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_writer_dimension(
    handle: *const PaimonVindexWriterHandle,
    out: *mut usize,
) -> c_int {
    ffi_status(|| {
        if out.is_null() {
            return Err("out pointer is null".to_string());
        }
        let handle = unsafe { writer_ref(handle) }?;
        unsafe {
            *out = handle.inner.dimension();
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_writer_add_vectors(
    handle: *mut PaimonVindexWriterHandle,
    ids: *const i64,
    data: *const f32,
    vector_count: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { writer_mut(handle) }?;
        let len = checked_len(vector_count, handle.inner.dimension(), "vector data")?;
        let ids = unsafe { const_slice(ids, vector_count, "ids") }?;
        let data = unsafe { const_slice(data, len, "data") }?;
        handle
            .inner
            .add_vectors(ids, data, vector_count)
            .map_err(|e| format!("add_vectors: {}", e))
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_writer_write_index(
    handle: *mut PaimonVindexWriterHandle,
    output_file: PaimonVindexOutputFile,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { writer_mut(handle) }?;
        let mut output = FfiOutputFile {
            raw: output_file,
            pos: 0,
        };
        handle
            .inner
            .write(&mut output)
            .map_err(|e| format!("write index: {}", e))?;
        output.flush().map_err(|e| format!("flush index: {}", e))
    })
}

// ======================== Reader ========================

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_open(
    input_file: PaimonVindexInputFile,
) -> *mut PaimonVindexReaderHandle {
    unsafe {
        paimon_vindex_reader_open_with_options(
            input_file,
            PaimonVindexReaderOptions {
                memory_budget_bytes: 4 * 1024 * 1024 * 1024,
            },
        )
    }
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_open_with_options(
    input_file: PaimonVindexInputFile,
    options: PaimonVindexReaderOptions,
) -> *mut PaimonVindexReaderHandle {
    ffi_ptr(|| {
        let input = FfiInputFile { raw: input_file };
        let reader = VectorIndexReader::open_with_options(
            input,
            VectorIndexReaderOptions::new(options.memory_budget_bytes),
        )
        .map_err(|e| format!("open reader: {}", e))?;
        Ok(Box::into_raw(Box::new(PaimonVindexReaderHandle {
            inner: reader,
        })))
    })
}

/// Configure the allocator before the first search. Existing reader-options ABI
/// is unchanged. On failure any retained callback reference is released again.
#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_set_memory_allocator(
    handle: *mut PaimonVindexReaderHandle,
    allocator: PaimonVindexMemoryAllocator,
) -> c_int {
    ffi_status(|| {
        if allocator.allocate.is_none()
            || allocator.free.is_none()
            || allocator.retain.is_none()
            || allocator.release.is_none()
        {
            return Err("all memory allocator callbacks are required".into());
        }
        let reader = reader_mut(handle)?;
        allocator.retain.unwrap()(allocator.ctx);
        let allocator = std::sync::Arc::new(ForeignAllocator(allocator));
        reader
            .inner
            .set_memory_allocator(allocator)
            .map_err(|e| e.to_string())
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_free(handle: *mut PaimonVindexReaderHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_metadata(
    handle: *const PaimonVindexReaderHandle,
    out: *mut PaimonVindexMetadata,
) -> c_int {
    ffi_status(|| {
        if out.is_null() {
            return Err("out pointer is null".to_string());
        }
        let handle = unsafe { reader_ref(handle) }?;
        unsafe {
            *out = metadata_to_ffi(handle.inner.metadata());
        }
        Ok(())
    })
}

/// Copies the last top-K snapshot. Before any search, or after a failed core
/// top-K call, all fields are zero. Other operations preserve the snapshot.
/// `out_size` bounds the writable buffer. Only complete u64 fields in the known
/// prefix are written; unknown trailing bytes are untouched. This allows future
/// appended fields without changing the ABI. At least one u64 must fit.
#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_stats(
    handle: *const PaimonVindexReaderHandle,
    out: *mut PaimonVindexSearchStats,
    out_size: usize,
) -> c_int {
    ffi_status(|| {
        if out.is_null() || out_size < size_of::<u64>() {
            return Err("statistics buffer is null or too small".to_string());
        }
        let handle = unsafe { reader_ref(handle) }?;
        let stats = handle.inner.search_stats();
        let raw = PaimonVindexSearchStats {
            query_count: stats.query_count,
            search_width: stats.search_width,
            initial_width: stats.initial_width,
            effective_width: stats.effective_width,
            candidate_count: stats.candidate_count,
            strategy: stats.strategy as u64,
            fallback_reason: stats.fallback_reason as u64,
            read_calls: stats.read_calls,
            read_ranges: stats.read_ranges,
            read_bytes: stats.read_bytes,
            cache_hits: stats.cache_hits,
            cache_misses: stats.cache_misses,
        };
        let bytes = out_size.min(size_of::<PaimonVindexSearchStats>()) / size_of::<u64>()
            * size_of::<u64>();
        unsafe {
            ptr::copy_nonoverlapping(
                (&raw as *const PaimonVindexSearchStats).cast::<u8>(),
                out.cast::<u8>(),
                bytes,
            )
        };
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_read_plan(
    handle: *const PaimonVindexReaderHandle,
    out: *mut PaimonVindexReadPlan,
) -> c_int {
    ffi_status(|| {
        if out.is_null() {
            return Err("out pointer is null".to_string());
        }
        let handle = unsafe { reader_ref(handle) }?;
        let plan = handle
            .inner
            .read_plan()
            .ok_or_else(|| "read plan is only available for DiskANN".to_string())?;
        unsafe {
            *out = read_plan_to_ffi(plan);
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_optimize_for_search(
    handle: *mut PaimonVindexReaderHandle,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        handle
            .inner
            .optimize_for_search()
            .map_err(|e| format!("optimize_for_search: {}", e))
    })
}

/// Try to retain all IVF posting lists. Requires exclusive access to the reader.
/// On success, out_loaded is 1 for a resident image and 0 for a streaming reader.
/// A storage error leaves the reader usable and the operation can be retried.
#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_preload(
    handle: *mut PaimonVindexReaderHandle,
    out_loaded: *mut c_int,
) -> c_int {
    ffi_status(|| {
        if out_loaded.is_null() {
            return Err("out_loaded pointer is null".to_string());
        }
        unsafe {
            *out_loaded = 0;
        }
        let reader = unsafe { reader_mut(handle) }?;
        let loaded = reader
            .inner
            .preload()
            .map_err(|e| format!("preload: {e}"))?;
        unsafe {
            *out_loaded = c_int::from(loaded);
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_warmup_queries(
    handle: *mut PaimonVindexReaderHandle,
    queries: *const f32,
    query_count: usize,
    l_search: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query_len = checked_len(query_count, handle.inner.dimension(), "warmup queries")?;
        let queries = unsafe { const_slice(queries, query_len, "warmup queries") }?;
        handle
            .inner
            .warmup_queries(queries, query_count, l_search)
            .map_err(|e| format!("warmup_queries: {}", e))
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_calibrate_search_width(
    handle: *mut PaimonVindexReaderHandle,
    queries: *const f32,
    query_count: usize,
    top_k: usize,
    out_l_search: *mut usize,
) -> c_int {
    ffi_status(|| {
        if out_l_search.is_null() {
            return Err("out_l_search pointer is null".to_string());
        }
        let handle = unsafe { reader_mut(handle) }?;
        let query_len = checked_len(query_count, handle.inner.dimension(), "calibration queries")?;
        let queries = unsafe { const_slice(queries, query_len, "calibration queries") }?;
        let resolved = handle
            .inner
            .calibrate_search_width(queries, query_count, top_k)
            .map_err(|e| format!("calibrate_search_width: {e}"))?;
        unsafe {
            *out_l_search = resolved;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search(
    handle: *mut PaimonVindexReaderHandle,
    query: *const f32,
    params: PaimonVindexSearchParams,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query = unsafe { const_slice(query, handle.inner.dimension(), "query") }?;
        let params = search_params_from_ffi(params)?;
        let (ids, distances) = handle
            .inner
            .search(query, params)
            .map_err(|e| format!("search: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            params.top_k,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_ex(
    handle: *mut PaimonVindexReaderHandle,
    query: *const f32,
    params: *const PaimonVindexSearchParamsEx,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query = unsafe { const_slice(query, handle.inner.dimension(), "query") }?;
        let params = unsafe { search_params_ex_from_ffi(params) }?;
        let (ids, distances) = handle
            .inner
            .search(query, params)
            .map_err(|e| format!("search: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            params.top_k,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_with_roaring_filter(
    handle: *mut PaimonVindexReaderHandle,
    query: *const f32,
    params: PaimonVindexSearchParams,
    roaring_filter: *const u8,
    roaring_filter_len: usize,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query = unsafe { const_slice(query, handle.inner.dimension(), "query") }?;
        let filter = unsafe { const_slice(roaring_filter, roaring_filter_len, "roaring_filter") }?;
        let params = search_params_from_ffi(params)?;
        let (ids, distances) = handle
            .inner
            .search_with_roaring_filter(query, params, filter)
            .map_err(|e| format!("search_with_roaring_filter: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            params.top_k,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_with_roaring_filter_ex(
    handle: *mut PaimonVindexReaderHandle,
    query: *const f32,
    params: *const PaimonVindexSearchParamsEx,
    roaring_filter: *const u8,
    roaring_filter_len: usize,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query = unsafe { const_slice(query, handle.inner.dimension(), "query") }?;
        let filter = unsafe { const_slice(roaring_filter, roaring_filter_len, "roaring_filter") }?;
        let params = unsafe { search_params_ex_from_ffi(params) }?;
        let (ids, distances) = handle
            .inner
            .search_with_roaring_filter(query, params, filter)
            .map_err(|e| format!("search_with_roaring_filter: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            params.top_k,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_batch(
    handle: *mut PaimonVindexReaderHandle,
    queries: *const f32,
    query_count: usize,
    params: PaimonVindexSearchParams,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query_len = checked_len(query_count, handle.inner.dimension(), "queries")?;
        let queries = unsafe { const_slice(queries, query_len, "queries") }?;
        let params = search_params_from_ffi(params)?;
        let expected_len = checked_len(query_count, params.top_k, "batch result")?;
        let (ids, distances) = handle
            .inner
            .search_batch(queries, query_count, params)
            .map_err(|e| format!("search_batch: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            expected_len,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_batch_ex(
    handle: *mut PaimonVindexReaderHandle,
    queries: *const f32,
    query_count: usize,
    params: *const PaimonVindexSearchParamsEx,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query_len = checked_len(query_count, handle.inner.dimension(), "queries")?;
        let queries = unsafe { const_slice(queries, query_len, "queries") }?;
        let params = unsafe { search_params_ex_from_ffi(params) }?;
        let expected_len = checked_len(query_count, params.top_k, "batch result")?;
        let (ids, distances) = handle
            .inner
            .search_batch(queries, query_count, params)
            .map_err(|e| format!("search_batch: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            expected_len,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_batch_v2(
    handle: *mut PaimonVindexReaderHandle,
    queries: *const f32,
    query_count: usize,
    params: PaimonVindexSearchParamsV2,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query_len = checked_len(query_count, handle.inner.dimension(), "queries")?;
        let queries = unsafe { const_slice(queries, query_len, "queries") }?;
        let params = search_params_v2_from_ffi(params)?;
        let expected_len = checked_len(query_count, params.top_k, "batch result")?;
        let (ids, distances) = handle
            .inner
            .search_batch(queries, query_count, params)
            .map_err(|e| format!("search_batch: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            expected_len,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_batch_with_roaring_filter(
    handle: *mut PaimonVindexReaderHandle,
    queries: *const f32,
    query_count: usize,
    params: PaimonVindexSearchParams,
    roaring_filter: *const u8,
    roaring_filter_len: usize,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query_len = checked_len(query_count, handle.inner.dimension(), "queries")?;
        let queries = unsafe { const_slice(queries, query_len, "queries") }?;
        let filter = unsafe { const_slice(roaring_filter, roaring_filter_len, "roaring_filter") }?;
        let params = search_params_from_ffi(params)?;
        let expected_len = checked_len(query_count, params.top_k, "batch result")?;
        let (ids, distances) = handle
            .inner
            .search_batch_with_roaring_filter(queries, query_count, params, filter)
            .map_err(|e| format!("search_batch_with_roaring_filter: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            expected_len,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_batch_with_roaring_filter_ex(
    handle: *mut PaimonVindexReaderHandle,
    queries: *const f32,
    query_count: usize,
    params: *const PaimonVindexSearchParamsEx,
    roaring_filter: *const u8,
    roaring_filter_len: usize,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query_len = checked_len(query_count, handle.inner.dimension(), "queries")?;
        let queries = unsafe { const_slice(queries, query_len, "queries") }?;
        let filter = unsafe { const_slice(roaring_filter, roaring_filter_len, "roaring_filter") }?;
        let params = unsafe { search_params_ex_from_ffi(params) }?;
        let expected_len = checked_len(query_count, params.top_k, "batch result")?;
        let (ids, distances) = handle
            .inner
            .search_batch_with_roaring_filter(queries, query_count, params, filter)
            .map_err(|e| format!("search_batch_with_roaring_filter: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            expected_len,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_search_batch_with_roaring_filter_v2(
    handle: *mut PaimonVindexReaderHandle,
    queries: *const f32,
    query_count: usize,
    params: PaimonVindexSearchParamsV2,
    roaring_filter: *const u8,
    roaring_filter_len: usize,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { reader_mut(handle) }?;
        let query_len = checked_len(query_count, handle.inner.dimension(), "queries")?;
        let queries = unsafe { const_slice(queries, query_len, "queries") }?;
        let filter = unsafe { const_slice(roaring_filter, roaring_filter_len, "roaring_filter") }?;
        let params = search_params_v2_from_ffi(params)?;
        let expected_len = checked_len(query_count, params.top_k, "batch result")?;
        let (ids, distances) = handle
            .inner
            .search_batch_with_roaring_filter(queries, query_count, params, filter)
            .map_err(|e| format!("search_batch_with_roaring_filter: {}", e))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            expected_len,
        )
    })
}

/// Shared searcher with independent per-query scratch. The input callback/context
/// must remain valid until this handle and all in-flight calls have been released.
pub struct PaimonVindexConcurrentSearcherHandle {
    inner: VectorIndexConcurrentSearcher<FfiInputFile>,
}

/// Exclusive access to the reader is required during initialization. Null output
/// means the input cannot provide a concurrent searcher. The callbacks must
/// support concurrent reads and outlive the searcher and all active calls.
#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_reader_concurrent_searcher(
    handle: *mut PaimonVindexReaderHandle,
    out_searcher: *mut *mut PaimonVindexConcurrentSearcherHandle,
) -> c_int {
    ffi_status(|| {
        if out_searcher.is_null() {
            return Err("out_searcher pointer is null".to_string());
        }
        unsafe {
            *out_searcher = ptr::null_mut();
        }
        let reader = unsafe { reader_mut(handle) }?;
        if let Some(inner) = reader
            .inner
            .concurrent_searcher()
            .map_err(|e| format!("concurrent_searcher: {e}"))?
        {
            unsafe {
                *out_searcher =
                    Box::into_raw(Box::new(PaimonVindexConcurrentSearcherHandle { inner }));
            }
        }
        Ok(())
    })
}

/// Concurrent calls are allowed with separate output buffers. A null filter with
/// length zero means unfiltered search. Otherwise supply a serialized RoaringTreemap.
#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_concurrent_searcher_search_ex(
    handle: *const PaimonVindexConcurrentSearcherHandle,
    query: *const f32,
    params: *const PaimonVindexSearchParamsEx,
    filter: *const u8,
    filter_len: usize,
    out_ids: *mut i64,
    out_distances: *mut f32,
    result_len: usize,
) -> c_int {
    ffi_status(|| {
        let handle = unsafe { handle.as_ref() }
            .ok_or_else(|| "concurrent searcher pointer is null".to_string())?;
        let query = unsafe { const_slice(query, handle.inner.dimension(), "query") }?;
        let params = unsafe { search_params_ex_from_ffi(params) }?;
        let filter = if filter.is_null() && filter_len == 0 {
            None
        } else {
            Some(unsafe { const_slice(filter, filter_len, "filter") }?)
        };
        let (ids, distances) = handle
            .inner
            .search(query, params, filter)
            .map_err(|e| format!("concurrent_search: {e}"))?;
        copy_search_result(
            &ids,
            &distances,
            out_ids,
            out_distances,
            result_len,
            params.top_k,
        )
    })
}

/// Free only after all concurrent calls have finished. Null is accepted.
#[no_mangle]
pub unsafe extern "C" fn paimon_vindex_concurrent_searcher_free(
    handle: *mut PaimonVindexConcurrentSearcherHandle,
) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_slices_reject_unaligned_and_oversized_buffers() {
        let mut storage = [0u32; 2];
        let unaligned = unsafe { storage.as_mut_ptr().cast::<u8>().add(1).cast::<f32>() };
        assert!(unsafe { const_slice(unaligned, 1, "query") }
            .unwrap_err()
            .contains("not aligned"));
        assert!(unsafe { mut_slice(unaligned, 1, "output") }
            .unwrap_err()
            .contains("not aligned"));
        let oversized = isize::MAX as usize / size_of::<f32>() + 1;
        assert!(unsafe { const_slice(storage.as_ptr(), oversized, "query") }
            .unwrap_err()
            .contains("overflow"));
        assert!(
            unsafe { mut_slice(storage.as_mut_ptr(), oversized, "output") }
                .unwrap_err()
                .contains("overflow")
        );
        assert!(unsafe { const_slice::<f32>(ptr::null(), 0, "query") }
            .unwrap()
            .is_empty());
        assert!(unsafe { mut_slice::<f32>(ptr::null_mut(), 0, "output") }
            .unwrap()
            .is_empty());
    }

    struct BatchReadState {
        data: Vec<u8>,
        calls: usize,
        range_count: usize,
    }

    unsafe extern "C" fn read_ranges(
        ctx: *mut c_void,
        requests: *mut PaimonVindexReadRequest,
        request_count: usize,
    ) -> c_int {
        let state = unsafe { &mut *(ctx as *mut BatchReadState) };
        state.calls += 1;
        state.range_count = request_count;
        let requests = unsafe { std::slice::from_raw_parts_mut(requests, request_count) };
        for request in requests {
            let start = request.offset as usize;
            let end = start + request.len;
            let destination = unsafe { std::slice::from_raw_parts_mut(request.buf, request.len) };
            destination.copy_from_slice(&state.data[start..end]);
        }
        0
    }

    fn shared_search_fixture() -> Box<BatchReadState> {
        let mut index = paimon_vindex_core::ivfflat::IVFFlatIndex::new(2, 1, MetricType::Cosine);
        index.set_quantizer_centroids(vec![1.0, 0.0]);
        index.ids = vec![vec![10, 20, 30]];
        index.vectors = vec![vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]];
        let mut data = Vec::new();
        paimon_vindex_core::ivfflat_io::write_ivfflat_index(
            &index,
            &mut paimon_vindex_core::io::PosWriter::new(&mut data),
        )
        .unwrap();
        Box::new(BatchReadState {
            data,
            calls: 0,
            range_count: 0,
        })
    }

    fn shared_search_params() -> PaimonVindexSearchParamsEx {
        PaimonVindexSearchParamsEx {
            struct_size: size_of::<PaimonVindexSearchParamsEx>(),
            top_k: 3,
            search_width: PAIMON_VINDEX_SEARCH_WIDTH_IVF_NPROBE,
            width: 1,
            max_initial_filter_expansion_factor: 0,
            ivfpq_batch_table_reuse: PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_AUTO,
            ivfpq_batch_table_reuse_max_bytes: DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES,
        }
    }

    unsafe extern "C" fn shared_read_ranges(
        ctx: *mut c_void,
        requests: *mut PaimonVindexReadRequest,
        request_count: usize,
    ) -> c_int {
        let state = unsafe { &*(ctx as *const BatchReadState) };
        for request in unsafe { std::slice::from_raw_parts_mut(requests, request_count) } {
            let start = request.offset as usize;
            let dst = unsafe { std::slice::from_raw_parts_mut(request.buf, request.len) };
            dst.copy_from_slice(&state.data[start..start + request.len]);
        }
        0
    }

    unsafe fn open_shared_search_fixture(
        state: &mut BatchReadState,
        budget: usize,
    ) -> *mut PaimonVindexReaderHandle {
        unsafe {
            paimon_vindex_reader_open_with_options(
                PaimonVindexInputFile {
                    ctx: (state as *mut BatchReadState).cast(),
                    read_ranges_fn: Some(shared_read_ranges),
                    estimated_random_read_latency_nanos: 0,
                    preferred_window_bytes: 0,
                    max_ranges_per_read: 1,
                },
                PaimonVindexReaderOptions {
                    memory_budget_bytes: budget,
                },
            )
        }
    }

    #[test]
    fn ffi_concurrent_searcher_concurrent_search_outlives_reader() {
        let mut state = shared_search_fixture();
        let mut searcher = ptr::null_mut();
        let reader = unsafe { open_shared_search_fixture(&mut state, 1024 * 1024) };
        assert!(!reader.is_null());
        assert_eq!(
            unsafe { paimon_vindex_reader_concurrent_searcher(reader, &mut searcher) },
            0
        );
        assert!(!searcher.is_null());
        unsafe {
            paimon_vindex_reader_free(reader);
        }
        // C callers retain the input callback context until the searcher is freed.
        let shared = unsafe { &*searcher };
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(move || {
                    for _ in 0..100 {
                        let mut ids = [0; 3];
                        let mut distances = [0.0; 3];
                        let params = shared_search_params();
                        assert_eq!(
                            unsafe {
                                paimon_vindex_concurrent_searcher_search_ex(
                                    shared,
                                    [1.0, 0.0].as_ptr(),
                                    &params,
                                    ptr::null(),
                                    0,
                                    ids.as_mut_ptr(),
                                    distances.as_mut_ptr(),
                                    3,
                                )
                            },
                            0
                        );
                        assert_eq!(ids, [10, 30, 20]);
                        assert_eq!(distances[0].to_bits(), 0.0f32.to_bits());
                        assert_eq!(distances[2].to_bits(), 1.0f32.to_bits());
                    }
                });
            }
        });
        unsafe {
            paimon_vindex_concurrent_searcher_free(searcher);
        }
        drop(state);
    }

    #[test]
    fn ffi_concurrent_searcher_validates_buffers_and_filters() {
        let mut state = shared_search_fixture();
        let reader = unsafe { open_shared_search_fixture(&mut state, 1024 * 1024) };
        let mut shared = ptr::null_mut();
        assert_ne!(
            unsafe { paimon_vindex_reader_concurrent_searcher(reader, ptr::null_mut()) },
            0
        );
        assert_ne!(
            unsafe { paimon_vindex_reader_concurrent_searcher(ptr::null_mut(), &mut shared) },
            0
        );
        assert_eq!(
            unsafe { paimon_vindex_reader_concurrent_searcher(reader, &mut shared) },
            0
        );
        assert!(!shared.is_null());
        unsafe { paimon_vindex_reader_free(reader) };
        let mut params = shared_search_params();
        params.top_k = 4;
        let query = [1.0, 0.0];
        let mut ids = [-1; 4];
        let mut distances = [0.0; 4];
        assert_eq!(
            unsafe {
                paimon_vindex_concurrent_searcher_search_ex(
                    shared,
                    query.as_ptr(),
                    &params,
                    ptr::null(),
                    0,
                    ids.as_mut_ptr(),
                    distances.as_mut_ptr(),
                    4,
                )
            },
            0
        );
        assert_eq!(ids[3], -1);
        assert_ne!(
            unsafe {
                paimon_vindex_concurrent_searcher_search_ex(
                    shared,
                    query.as_ptr(),
                    &params,
                    ptr::null(),
                    1,
                    ids.as_mut_ptr(),
                    distances.as_mut_ptr(),
                    4,
                )
            },
            0
        );
        assert_ne!(
            unsafe {
                paimon_vindex_concurrent_searcher_search_ex(
                    shared,
                    query.as_ptr(),
                    &params,
                    ptr::null(),
                    0,
                    ids.as_mut_ptr(),
                    distances.as_mut_ptr(),
                    3,
                )
            },
            0
        );
        assert_ne!(
            unsafe {
                paimon_vindex_concurrent_searcher_search_ex(
                    shared,
                    query.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    ids.as_mut_ptr(),
                    distances.as_mut_ptr(),
                    4,
                )
            },
            0
        );
        unsafe {
            paimon_vindex_concurrent_searcher_free(shared);
            paimon_vindex_concurrent_searcher_free(ptr::null_mut());
        }
    }

    #[test]
    fn ffi_concurrent_searcher_small_budget_and_pointer_validation() {
        let mut state = shared_search_fixture();
        let reader = unsafe { open_shared_search_fixture(&mut state, 1) };
        assert!(!reader.is_null());
        let mut searcher = ptr::null_mut();
        assert_eq!(
            unsafe { paimon_vindex_reader_concurrent_searcher(reader, &mut searcher) },
            0
        );
        assert!(!searcher.is_null());
        unsafe { paimon_vindex_concurrent_searcher_free(searcher) };
        assert_eq!(
            unsafe { paimon_vindex_reader_concurrent_searcher(reader, ptr::null_mut()) },
            -1
        );
        assert_eq!(
            unsafe { paimon_vindex_reader_concurrent_searcher(ptr::null_mut(), &mut searcher) },
            -1
        );
        unsafe {
            paimon_vindex_reader_free(reader);
        }
        let reader = unsafe { open_shared_search_fixture(&mut state, 1024 * 1024) };
        assert_eq!(
            unsafe { paimon_vindex_reader_concurrent_searcher(reader, &mut searcher) },
            0
        );
        let mut ids = [0; 3];
        let mut distances = [0.0; 3];
        let params = shared_search_params();
        let valid_query = [1.0f32, 0.0];
        for (query, capacity) in [(ptr::null(), 3), (valid_query.as_ptr(), 2)] {
            assert_eq!(
                unsafe {
                    paimon_vindex_concurrent_searcher_search_ex(
                        searcher,
                        query,
                        &params,
                        ptr::null(),
                        0,
                        ids.as_mut_ptr(),
                        distances.as_mut_ptr(),
                        capacity,
                    )
                },
                -1
            );
        }
        assert_eq!(
            unsafe {
                paimon_vindex_concurrent_searcher_search_ex(
                    searcher,
                    [f32::NAN, 0.0].as_ptr(),
                    &params,
                    ptr::null(),
                    0,
                    ids.as_mut_ptr(),
                    distances.as_mut_ptr(),
                    3,
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                paimon_vindex_concurrent_searcher_search_ex(
                    searcher,
                    [1.0, 0.0].as_ptr(),
                    &params,
                    ptr::null(),
                    0,
                    ids.as_mut_ptr(),
                    distances.as_mut_ptr(),
                    3,
                )
            },
            0
        );
        unsafe {
            paimon_vindex_reader_free(reader);
            paimon_vindex_concurrent_searcher_free(searcher);
            paimon_vindex_concurrent_searcher_free(ptr::null_mut());
        }
    }

    #[test]
    fn ffi_memory_allocator_validation_and_failed_install_balance_context() {
        use std::sync::atomic::{AtomicI64, Ordering};
        unsafe extern "C" fn retain(ctx: *mut c_void) {
            (*(ctx as *const AtomicI64)).fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "C" fn release(ctx: *mut c_void) {
            (*(ctx as *const AtomicI64)).fetch_sub(1, Ordering::SeqCst);
        }
        unsafe extern "C" fn allocate(_: *mut c_void, _: usize, _: usize) -> *mut u8 {
            ptr::null_mut()
        }
        unsafe extern "C" fn free(_: *mut c_void, _: *mut u8, _: usize, _: usize) {
            panic!("no successful allocation");
        }
        let refs = AtomicI64::new(0);
        let mut allocator = PaimonVindexMemoryAllocator {
            ctx: (&refs as *const AtomicI64).cast_mut().cast(),
            allocate: Some(allocate),
            free: Some(free),
            retain: Some(retain),
            release: Some(release),
        };
        let mut index = paimon_vindex_core::ivfflat::IVFFlatIndex::new(2, 1, MetricType::Cosine);
        index.set_quantizer_centroids(vec![1.0, 0.0]);
        index.ids = vec![vec![10, 20, 30]];
        index.vectors = vec![vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]];
        let mut data = Vec::new();
        paimon_vindex_core::ivfflat_io::write_ivfflat_index(
            &index,
            &mut paimon_vindex_core::io::PosWriter::new(&mut data),
        )
        .unwrap();
        let mut state = BatchReadState {
            data,
            calls: 0,
            range_count: 0,
        };
        let reader = unsafe {
            paimon_vindex_reader_open(PaimonVindexInputFile {
                ctx: (&mut state as *mut BatchReadState).cast(),
                read_ranges_fn: Some(read_ranges),
                estimated_random_read_latency_nanos: 0,
                preferred_window_bytes: 0,
                max_ranges_per_read: 1,
            })
        };
        assert!(!reader.is_null());
        assert_ne!(
            unsafe { paimon_vindex_reader_set_memory_allocator(ptr::null_mut(), allocator) },
            0
        );
        assert_eq!(refs.load(Ordering::SeqCst), 0);
        allocator.free = None;
        assert_ne!(
            unsafe { paimon_vindex_reader_set_memory_allocator(reader, allocator) },
            0
        );
        assert_eq!(refs.load(Ordering::SeqCst), 0);
        allocator.free = Some(free);
        assert_eq!(
            unsafe { paimon_vindex_reader_set_memory_allocator(reader, allocator) },
            0
        );
        assert_eq!(refs.load(Ordering::SeqCst), 1);
        assert_ne!(
            unsafe { paimon_vindex_reader_set_memory_allocator(reader, allocator) },
            0
        );
        assert_eq!(refs.load(Ordering::SeqCst), 1);
        unsafe { paimon_vindex_reader_free(reader) };
        assert_eq!(refs.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn ffi_pread_forwards_all_ranges_in_one_callback() {
        let mut state = BatchReadState {
            data: (0u8..32).collect(),
            calls: 0,
            range_count: 0,
        };
        let raw = PaimonVindexInputFile {
            ctx: (&mut state as *mut BatchReadState).cast(),
            read_ranges_fn: Some(read_ranges),
            estimated_random_read_latency_nanos: 0,
            preferred_window_bytes: 0,
            max_ranges_per_read: 0,
        };
        let mut input = FfiInputFile { raw };
        let mut first = [0u8; 3];
        let mut second = [0u8; 4];

        input
            .pread(&mut [
                ReadRequest::new(2, &mut first),
                ReadRequest::new(11, &mut second),
            ])
            .unwrap();

        assert_eq!(state.calls, 1);
        assert_eq!(state.range_count, 2);
        assert_eq!(first, [2, 3, 4]);
        assert_eq!(second, [11, 12, 13, 14]);
    }

    #[test]
    fn ffi_pread_skips_callback_for_empty_ranges() {
        let mut state = BatchReadState {
            data: Vec::new(),
            calls: 0,
            range_count: 0,
        };
        let raw = PaimonVindexInputFile {
            ctx: (&mut state as *mut BatchReadState).cast(),
            read_ranges_fn: Some(read_ranges),
            estimated_random_read_latency_nanos: 0,
            preferred_window_bytes: 0,
            max_ranges_per_read: 0,
        };
        let mut input = FfiInputFile { raw };

        input.pread(&mut []).unwrap();

        assert_eq!(state.calls, 0);
    }

    #[test]
    fn ffi_input_file_clones_reuse_the_callback_context() {
        let mut state = BatchReadState {
            data: Vec::new(),
            calls: 0,
            range_count: 0,
        };
        let input = FfiInputFile {
            raw: PaimonVindexInputFile {
                ctx: (&mut state as *mut BatchReadState).cast(),
                read_ranges_fn: Some(read_ranges),
                estimated_random_read_latency_nanos: 0,
                preferred_window_bytes: 0,
                max_ranges_per_read: 0,
            },
        };

        let clone = input
            .try_clone_reader()
            .unwrap()
            .expect("FFI positional callbacks should support concurrent reader clones");

        assert_eq!(clone.raw.ctx, input.raw.ctx);
        assert_eq!(
            clone.raw.read_ranges_fn.map(|callback| callback as usize),
            input.raw.read_ranges_fn.map(|callback| callback as usize)
        );
    }

    #[test]
    fn ffi_search_parameters_preserve_diskann_width() {
        assert_eq!(
            PAIMON_VINDEX_DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES,
            DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES
        );
        let params = search_params_from_ffi(PaimonVindexSearchParams {
            top_k: 10,
            search_width: PAIMON_VINDEX_SEARCH_WIDTH_DISKANN_L_SEARCH,
            width: 200,
        })
        .unwrap();

        assert_eq!(params.search_width, SearchWidth::DiskAnnLSearch);
        assert_eq!(params.width, 200);
        assert_eq!(
            params.ivfpq_batch_table_reuse,
            IvfPqBatchTableReuseMode::Auto
        );
        assert_eq!(
            params.ivfpq_batch_table_reuse_max_bytes,
            DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES
        );
    }

    #[test]
    fn ffi_v2_search_parameters_preserve_batch_reuse_options() {
        let params = search_params_v2_from_ffi(PaimonVindexSearchParamsV2 {
            top_k: 10,
            search_width: PAIMON_VINDEX_SEARCH_WIDTH_IVF_NPROBE,
            width: 16,
            ivfpq_batch_table_reuse: PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_ON,
            ivfpq_batch_table_reuse_max_bytes: 32 * 1024 * 1024,
        })
        .unwrap();

        assert_eq!(params.ivfpq_batch_table_reuse, IvfPqBatchTableReuseMode::On);
        assert_eq!(params.ivfpq_batch_table_reuse_max_bytes, 32 * 1024 * 1024);

        for (mode, max_bytes) in [(3, 1), (PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_AUTO, 0)] {
            assert!(search_params_v2_from_ffi(PaimonVindexSearchParamsV2 {
                top_k: 10,
                search_width: PAIMON_VINDEX_SEARCH_WIDTH_IVF_NPROBE,
                width: 16,
                ivfpq_batch_table_reuse: mode,
                ivfpq_batch_table_reuse_max_bytes: max_bytes,
            })
            .is_err());
        }
    }

    #[test]
    fn ffi_extended_search_parameters_preserve_all_query_tuning_options() {
        let raw = PaimonVindexSearchParamsEx {
            struct_size: size_of::<PaimonVindexSearchParamsEx>(),
            top_k: 10,
            search_width: PAIMON_VINDEX_SEARCH_WIDTH_AUTO,
            width: 0,
            max_initial_filter_expansion_factor: 4,
            ivfpq_batch_table_reuse: PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_ON,
            ivfpq_batch_table_reuse_max_bytes: 32 * 1024 * 1024,
        };

        let params = unsafe { search_params_ex_from_ffi(&raw) }.unwrap();

        assert_eq!(params.max_initial_filter_expansion_factor, Some(4));
        assert_eq!(params.ivfpq_batch_table_reuse, IvfPqBatchTableReuseMode::On);
        assert_eq!(params.ivfpq_batch_table_reuse_max_bytes, 32 * 1024 * 1024);
    }

    #[repr(C)]
    struct SearchParamsExPrefix {
        struct_size: usize,
        top_k: usize,
        search_width: u32,
        width: usize,
    }

    #[test]
    fn ffi_extended_search_parameters_default_fields_missing_from_shorter_structs() {
        let raw = SearchParamsExPrefix {
            struct_size: size_of::<SearchParamsExPrefix>(),
            top_k: 10,
            search_width: PAIMON_VINDEX_SEARCH_WIDTH_IVF_NPROBE,
            width: 16,
        };

        let params = unsafe {
            search_params_ex_from_ffi(
                (&raw as *const SearchParamsExPrefix).cast::<PaimonVindexSearchParamsEx>(),
            )
        }
        .unwrap();

        assert_eq!(params.max_initial_filter_expansion_factor, None);
        assert_eq!(
            params.ivfpq_batch_table_reuse,
            IvfPqBatchTableReuseMode::Auto
        );
        assert_eq!(
            params.ivfpq_batch_table_reuse_max_bytes,
            DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES
        );
    }

    #[test]
    fn ffi_extended_search_parameters_reject_undersized_structs() {
        let raw_size = size_of::<usize>();
        let error = unsafe {
            search_params_ex_from_ffi(
                (&raw_size as *const usize).cast::<PaimonVindexSearchParamsEx>(),
            )
        }
        .unwrap_err();

        assert!(error.contains("smaller than required"));
    }

    #[repr(C)]
    struct FutureSearchParamsEx {
        current: PaimonVindexSearchParamsEx,
        future_field: u64,
    }

    #[test]
    fn ffi_extended_search_parameters_ignore_unknown_trailing_fields() {
        let raw = FutureSearchParamsEx {
            current: PaimonVindexSearchParamsEx {
                struct_size: size_of::<FutureSearchParamsEx>(),
                top_k: 10,
                search_width: PAIMON_VINDEX_SEARCH_WIDTH_AUTO,
                width: 0,
                max_initial_filter_expansion_factor: 2,
                ivfpq_batch_table_reuse: PAIMON_VINDEX_IVFPQ_BATCH_TABLE_REUSE_AUTO,
                ivfpq_batch_table_reuse_max_bytes: DEFAULT_IVFPQ_BATCH_TABLE_REUSE_MAX_BYTES,
            },
            future_field: u64::MAX,
        };

        let params = unsafe { search_params_ex_from_ffi(&raw.current) }.unwrap();

        assert_eq!(params.top_k, 10);
        assert_eq!(params.max_initial_filter_expansion_factor, Some(2));
    }
    #[test]
    fn ffi_concurrent_searcher_preserves_underfull_single_query_padding() {
        let mut state = shared_search_fixture();
        let reader = unsafe { open_shared_search_fixture(&mut state, 1024 * 1024) };
        let mut searcher = ptr::null_mut();
        assert_eq!(
            unsafe { paimon_vindex_reader_concurrent_searcher(reader, &mut searcher) },
            0
        );
        assert!(!searcher.is_null());
        let mut params = shared_search_params();
        params.top_k = 5;
        let mut ids = [0; 5];
        let mut distances = [0.0; 5];
        assert_eq!(
            unsafe {
                paimon_vindex_concurrent_searcher_search_ex(
                    searcher,
                    [1.0, 0.0].as_ptr(),
                    &params,
                    ptr::null(),
                    0,
                    ids.as_mut_ptr(),
                    distances.as_mut_ptr(),
                    ids.len(),
                )
            },
            0
        );
        assert_eq!(ids, [10, 30, 20, -1, -1]);
        assert_eq!(distances[3..], [f32::MAX, f32::MAX]);
        unsafe {
            paimon_vindex_concurrent_searcher_free(searcher);
            paimon_vindex_reader_free(reader);
        }
    }
}
