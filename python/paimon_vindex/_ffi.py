# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

import ctypes
import os
import platform
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int64,
    c_size_t,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)


def _lib_name():
    system = platform.system()
    if system == "Darwin":
        return "libpaimon_vindex_ffi.dylib"
    if system == "Windows":
        return "paimon_vindex_ffi.dll"
    return "libpaimon_vindex_ffi.so"


def _load_library():
    lib_name = _lib_name()
    search_paths = []

    env_path = os.environ.get("PAIMON_VINDEX_LIB_PATH")
    if env_path:
        if os.path.isfile(env_path):
            return ctypes.CDLL(env_path)
        search_paths.append(env_path)

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    search_paths.append(pkg_dir)
    search_paths.append(os.path.join(pkg_dir, "..", ".."))

    for rel in [
        os.path.join("..", "..", "target", "release"),
        os.path.join("..", "..", "target", "debug"),
        os.path.join("..", "..", "..", "target", "release"),
        os.path.join("..", "..", "..", "target", "debug"),
    ]:
        search_paths.append(os.path.join(pkg_dir, rel))

    for directory in search_paths:
        candidate = os.path.abspath(os.path.join(directory, lib_name))
        if os.path.isfile(candidate):
            return ctypes.CDLL(candidate)

    try:
        return ctypes.CDLL(lib_name)
    except OSError as exc:
        raise OSError(
            f"Cannot find {lib_name}. Build the native library first with "
            "'cargo build --release -p paimon-vindex-ffi', or set "
            "PAIMON_VINDEX_LIB_PATH to the directory containing it."
        ) from exc


lib = _load_library()

WRITE_FN = CFUNCTYPE(c_int, c_void_p, POINTER(c_uint8), c_size_t)
FLUSH_FN = CFUNCTYPE(c_int, c_void_p)
GET_POS_FN = CFUNCTYPE(c_int64, c_void_p)


class PaimonVindexReadRequest(Structure):
    _fields_ = [
        ("offset", c_uint64),
        ("buf", POINTER(c_uint8)),
        ("len", c_size_t),
    ]


READ_RANGES_FN = CFUNCTYPE(
    c_int,
    c_void_p,
    POINTER(PaimonVindexReadRequest),
    c_size_t,
)


class PaimonVindexOutputFile(Structure):
    _fields_ = [
        ("ctx", c_void_p),
        ("write_fn", WRITE_FN),
        ("flush_fn", FLUSH_FN),
        ("get_pos_fn", GET_POS_FN),
    ]


class PaimonVindexInputFile(Structure):
    _fields_ = [
        ("ctx", c_void_p),
        ("read_ranges_fn", READ_RANGES_FN),
        ("estimated_random_read_latency_nanos", c_uint64),
        ("preferred_window_bytes", c_size_t),
        ("max_ranges_per_read", c_size_t),
    ]


class PaimonVindexMetadata(Structure):
    _fields_ = [
        ("index_type", c_uint32),
        ("dimension", c_size_t),
        ("nlist", c_size_t),
        ("metric", c_uint32),
        ("total_vectors", c_int64),
        ("pq_m", c_size_t),
        ("pq_bits", c_size_t),
        ("rq_bits", c_size_t),
        ("diskann_max_degree", c_size_t),
        ("diskann_build_search_list_size", c_size_t),
        ("diskann_alpha", c_float),
    ]


class PaimonVindexSearchParams(Structure):
    _fields_ = [
        ("top_k", c_size_t),
        ("search_width", c_uint32),
        ("width", c_size_t),
    ]


class PaimonVindexSearchParamsV2(Structure):
    _fields_ = [
        ("top_k", c_size_t),
        ("search_width", c_uint32),
        ("width", c_size_t),
        ("ivfpq_batch_table_reuse", c_uint32),
        ("ivfpq_batch_table_reuse_max_bytes", c_size_t),
    ]


class PaimonVindexSearchParamsEx(Structure):
    _fields_ = [
        ("struct_size", c_size_t),
        ("top_k", c_size_t),
        ("search_width", c_uint32),
        ("width", c_size_t),
        ("max_initial_filter_expansion_factor", c_size_t),
        ("ivfpq_batch_table_reuse", c_uint32),
        ("ivfpq_batch_table_reuse_max_bytes", c_size_t),
    ]


class PaimonVindexSearchStats(Structure):
    _fields_ = [
        ("query_count", c_uint64),
        ("search_width", c_uint64),
        ("initial_width", c_uint64),
        ("effective_width", c_uint64),
        ("candidate_count", c_uint64),
        ("strategy", c_uint64),
        ("fallback_reason", c_uint64),
        ("read_calls", c_uint64),
        ("read_ranges", c_uint64),
        ("read_bytes", c_uint64),
        ("cache_hits", c_uint64),
        ("cache_misses", c_uint64),
    ]


class PaimonVindexRawDistanceBand(Structure):
    _fields_ = [
        ("metric", c_uint32),
        ("raw_lower_kind", c_uint32),
        ("raw_lower", c_float),
        ("raw_upper_kind", c_uint32),
        ("raw_upper", c_float),
    ]


class PaimonVindexDiskAnnRangeSearchStats(Structure):
    _fields_ = [
        ("nodes_expanded", c_size_t),
        ("pq_evaluations", c_size_t),
        ("vector_evaluations", c_size_t),
        ("read_calls", c_size_t),
        ("read_bytes", c_size_t),
        ("second_phase", c_uint32),
        ("exhaustive", c_uint32),
    ]


class PaimonVindexDistanceEndpoint(Structure):
    _fields_ = [
        ("value", c_double),
        ("op", c_uint32),
    ]


class PaimonVindexRangeSearchParams(Structure):
    _fields_ = [
        ("struct_size", c_size_t),
        ("band", PaimonVindexRawDistanceBand),
        ("search_width", c_uint32),
        ("width", c_size_t),
        ("initial_slack", c_float),
        ("range_slack", c_float),
        ("max_working_bytes", c_size_t),
        ("exhaustive", c_uint32),
        ("max_result_bytes", c_size_t),
    ]


class PaimonVindexRangeSearchStats(Structure):
    _fields_ = [
        ("lists_probed", c_size_t),
        ("rows_scanned", c_size_t),
        ("rows_committed", c_size_t),
        ("early_abandoned", c_size_t),
    ]


class PaimonVindexRangeSearchResultView(Structure):
    _fields_ = [
        ("query_count", c_size_t),
        ("hit_count", c_size_t),
        ("lims", POINTER(c_size_t)),
        ("labels", POINTER(c_int64)),
        ("raw_distances", POINTER(c_float)),
        ("stats", POINTER(PaimonVindexRangeSearchStats)),
        ("list_reads", c_size_t),
    ]


class PaimonVindexReaderOptions(Structure):
    _fields_ = [
        ("memory_budget_bytes", c_size_t),
    ]


class PaimonVindexReadPlan(Structure):
    _fields_ = [
        ("random_read_latency_nanos", c_uint64),
        ("window_bytes", c_size_t),
        ("max_ranges_per_read", c_size_t),
        ("graph_beam_width", c_size_t),
        ("filtered_graph_beam_width", c_size_t),
        ("adjacency_preload_bytes", c_size_t),
        ("adjacency_cache_bytes", c_size_t),
        ("raw_vector_cache_bytes", c_size_t),
        ("memory_budget_bytes", c_size_t),
    ]


lib.paimon_vindex_last_error.argtypes = []
lib.paimon_vindex_last_error.restype = c_char_p

lib.paimon_vindex_trainer_open.argtypes = [
    POINTER(c_char_p),
    POINTER(c_char_p),
    c_size_t,
]
lib.paimon_vindex_trainer_open.restype = c_void_p

lib.paimon_vindex_trainer_free.argtypes = [c_void_p]
lib.paimon_vindex_trainer_free.restype = None

lib.paimon_vindex_trainer_dimension.argtypes = [c_void_p, POINTER(c_size_t)]
lib.paimon_vindex_trainer_dimension.restype = c_int

lib.paimon_vindex_trainer_add_training_vectors.argtypes = [
    c_void_p,
    POINTER(c_float),
    c_size_t,
]
lib.paimon_vindex_trainer_add_training_vectors.restype = c_int

lib.paimon_vindex_trainer_finish.argtypes = [c_void_p]
lib.paimon_vindex_trainer_finish.restype = c_void_p

lib.paimon_vindex_training_free.argtypes = [c_void_p]
lib.paimon_vindex_training_free.restype = None

lib.paimon_vindex_writer_open.argtypes = [c_void_p]
lib.paimon_vindex_writer_open.restype = c_void_p

lib.paimon_vindex_writer_free.argtypes = [c_void_p]
lib.paimon_vindex_writer_free.restype = None

lib.paimon_vindex_writer_dimension.argtypes = [c_void_p, POINTER(c_size_t)]
lib.paimon_vindex_writer_dimension.restype = c_int

lib.paimon_vindex_writer_add_vectors.argtypes = [
    c_void_p,
    POINTER(c_int64),
    POINTER(c_float),
    c_size_t,
]
lib.paimon_vindex_writer_add_vectors.restype = c_int

lib.paimon_vindex_writer_write_index.argtypes = [
    c_void_p,
    PaimonVindexOutputFile,
]
lib.paimon_vindex_writer_write_index.restype = c_int

lib.paimon_vindex_reader_open.argtypes = [PaimonVindexInputFile]
lib.paimon_vindex_reader_open.restype = c_void_p

lib.paimon_vindex_reader_open_with_options.argtypes = [
    PaimonVindexInputFile,
    PaimonVindexReaderOptions,
]
lib.paimon_vindex_reader_open_with_options.restype = c_void_p

lib.paimon_vindex_reader_free.argtypes = [c_void_p]
lib.paimon_vindex_reader_free.restype = None

lib.paimon_vindex_reader_metadata.argtypes = [
    c_void_p,
    POINTER(PaimonVindexMetadata),
]
lib.paimon_vindex_reader_metadata.restype = c_int

lib.paimon_vindex_reader_optimize_for_search.argtypes = [c_void_p]
lib.paimon_vindex_reader_optimize_for_search.restype = c_int
lib.paimon_vindex_reader_warmup_queries.argtypes = [
    c_void_p,
    POINTER(c_float),
    c_size_t,
    c_size_t,
]
lib.paimon_vindex_reader_warmup_queries.restype = c_int
lib.paimon_vindex_reader_calibrate_search_width.argtypes = [
    c_void_p,
    POINTER(c_float),
    c_size_t,
    c_size_t,
    POINTER(c_size_t),
]
lib.paimon_vindex_reader_calibrate_search_width.restype = c_int
lib.paimon_vindex_reader_read_plan.argtypes = [
    c_void_p,
    POINTER(PaimonVindexReadPlan),
]
lib.paimon_vindex_reader_read_plan.restype = c_int

try:
    _search_stats_fn = lib.paimon_vindex_reader_search_stats
except AttributeError:
    HAS_SEARCH_STATS = False
else:
    HAS_SEARCH_STATS = True
    _search_stats_fn.argtypes = [c_void_p, POINTER(PaimonVindexSearchStats), c_size_t]
    _search_stats_fn.restype = c_int

HAS_SEARCH_PARAMS_EX = all(hasattr(lib, name) for name in (
    "paimon_vindex_reader_search_ex",
    "paimon_vindex_reader_search_with_roaring_filter_ex",
    "paimon_vindex_reader_search_batch_ex",
    "paimon_vindex_reader_search_batch_with_roaring_filter_ex",
))
if HAS_SEARCH_PARAMS_EX:
    lib.paimon_vindex_reader_search_ex.argtypes = [
        c_void_p, POINTER(c_float), POINTER(PaimonVindexSearchParamsEx), POINTER(c_int64), POINTER(c_float), c_size_t,
    ]
    lib.paimon_vindex_reader_search_ex.restype = c_int

    lib.paimon_vindex_reader_search_with_roaring_filter_ex.argtypes = [
        c_void_p, POINTER(c_float), POINTER(PaimonVindexSearchParamsEx), POINTER(c_uint8), c_size_t, POINTER(c_int64), POINTER(c_float), c_size_t,
    ]
    lib.paimon_vindex_reader_search_with_roaring_filter_ex.restype = c_int

    lib.paimon_vindex_reader_search_batch_ex.argtypes = [
        c_void_p, POINTER(c_float), c_size_t, POINTER(PaimonVindexSearchParamsEx), POINTER(c_int64), POINTER(c_float), c_size_t,
    ]
    lib.paimon_vindex_reader_search_batch_ex.restype = c_int

    lib.paimon_vindex_reader_search_batch_with_roaring_filter_ex.argtypes = [
        c_void_p, POINTER(c_float), c_size_t, POINTER(PaimonVindexSearchParamsEx), POINTER(c_uint8), c_size_t, POINTER(c_int64), POINTER(c_float), c_size_t,
    ]
    lib.paimon_vindex_reader_search_batch_with_roaring_filter_ex.restype = c_int

lib.paimon_vindex_reader_search.argtypes = [
    c_void_p,
    POINTER(c_float),
    PaimonVindexSearchParams,
    POINTER(c_int64),
    POINTER(c_float),
    c_size_t,
]
lib.paimon_vindex_reader_search.restype = c_int

lib.paimon_vindex_reader_search_with_roaring_filter.argtypes = [
    c_void_p,
    POINTER(c_float),
    PaimonVindexSearchParams,
    POINTER(c_uint8),
    c_size_t,
    POINTER(c_int64),
    POINTER(c_float),
    c_size_t,
]
lib.paimon_vindex_reader_search_with_roaring_filter.restype = c_int

lib.paimon_vindex_reader_search_batch.argtypes = [
    c_void_p,
    POINTER(c_float),
    c_size_t,
    PaimonVindexSearchParams,
    POINTER(c_int64),
    POINTER(c_float),
    c_size_t,
]
lib.paimon_vindex_reader_search_batch.restype = c_int

lib.paimon_vindex_reader_search_batch_v2.argtypes = [
    c_void_p,
    POINTER(c_float),
    c_size_t,
    PaimonVindexSearchParamsV2,
    POINTER(c_int64),
    POINTER(c_float),
    c_size_t,
]
lib.paimon_vindex_reader_search_batch_v2.restype = c_int

lib.paimon_vindex_reader_search_batch_with_roaring_filter.argtypes = [
    c_void_p,
    POINTER(c_float),
    c_size_t,
    PaimonVindexSearchParams,
    POINTER(c_uint8),
    c_size_t,
    POINTER(c_int64),
    POINTER(c_float),
    c_size_t,
]
lib.paimon_vindex_reader_search_batch_with_roaring_filter.restype = c_int

lib.paimon_vindex_reader_search_batch_with_roaring_filter_v2.argtypes = [
    c_void_p,
    POINTER(c_float),
    c_size_t,
    PaimonVindexSearchParamsV2,
    POINTER(c_uint8),
    c_size_t,
    POINTER(c_int64),
    POINTER(c_float),
    c_size_t,
]
lib.paimon_vindex_reader_search_batch_with_roaring_filter_v2.restype = c_int

def _configure_range_api():
    try:
        version = lib.paimon_vindex_range_search_api_version
        version.argtypes = []
        version.restype = c_uint32
        if version() != 2:
            return False
        result_version = lib.paimon_vindex_range_result_api_version
        result_version.argtypes = []
        result_version.restype = c_uint32
        if result_version() != 1:
            return False
    except AttributeError:
        return False
    signatures = (
        ("paimon_vindex_distance_band_from_endpoints", [
            c_uint32,
            POINTER(PaimonVindexDistanceEndpoint),
            POINTER(PaimonVindexDistanceEndpoint),
            POINTER(PaimonVindexRawDistanceBand),
        ], c_int),
        ("paimon_vindex_reader_supports_range_search", [
            c_void_p, POINTER(c_int),
        ], c_int),
        ("paimon_vindex_reader_range_search", [
            c_void_p, POINTER(c_float), c_size_t,
            POINTER(PaimonVindexRangeSearchParams), POINTER(c_void_p),
        ], c_int),
        ("paimon_vindex_reader_range_search_with_roaring_filter", [
            c_void_p, POINTER(c_float), c_size_t, POINTER(PaimonVindexRangeSearchParams),
            POINTER(c_uint8), c_size_t, POINTER(c_void_p),
        ], c_int),
        ("paimon_vindex_reader_range_search_batch", [
            c_void_p, POINTER(c_float), c_size_t, c_size_t,
            POINTER(PaimonVindexRangeSearchParams), POINTER(c_void_p),
        ], c_int),
        ("paimon_vindex_reader_range_search_batch_with_roaring_filter", [
            c_void_p, POINTER(c_float), c_size_t, c_size_t,
            POINTER(PaimonVindexRangeSearchParams), POINTER(c_uint8), c_size_t,
            POINTER(c_void_p),
        ], c_int),
        ("paimon_vindex_range_search_result_view", [
            c_void_p, POINTER(PaimonVindexRangeSearchResultView),
        ], c_int),
        ("paimon_vindex_range_search_result_destroy", [c_void_p], None),
    )
    try:
        functions = [(getattr(lib, name), args, result) for name, args, result in signatures]
    except AttributeError:
        return False
    for function, args, result in functions:
        function.argtypes = args
        function.restype = result
    return True


RANGE_SEARCH_AVAILABLE = _configure_range_api()

distance_band_from_min_score = getattr(lib, "paimon_vindex_distance_band_from_min_score", None)
if distance_band_from_min_score is not None:
    distance_band_from_min_score.argtypes = [
        c_uint32, c_double, POINTER(PaimonVindexRawDistanceBand),
    ]
    distance_band_from_min_score.restype = c_int

RangeConsumer = ctypes.CFUNCTYPE(c_int, c_void_p, c_size_t,
                                POINTER(c_int64), POINTER(c_float), c_size_t)
if RANGE_SEARCH_AVAILABLE:
    lib.paimon_vindex_reader_range_search_batch_consume.argtypes = [
        c_void_p, POINTER(c_float), c_size_t, c_size_t,
        POINTER(PaimonVindexRangeSearchParams), c_size_t,
        POINTER(c_uint8), c_size_t, RangeConsumer, c_void_p,
    ]
    lib.paimon_vindex_reader_range_search_batch_consume.restype = c_int


def _configure_diskann_range_api():
    if not RANGE_SEARCH_AVAILABLE:
        return False
    try:
        function = lib.paimon_vindex_range_search_result_diskann_stats
    except AttributeError:
        return False
    function.argtypes = [c_void_p, POINTER(POINTER(PaimonVindexDiskAnnRangeSearchStats)), POINTER(c_size_t)]
    function.restype = c_int
    return True


DISKANN_RANGE_SEARCH_AVAILABLE = _configure_diskann_range_api()
