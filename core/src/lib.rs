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

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

pub mod autotune;
pub mod blas;
pub(crate) mod coarse;
pub(crate) mod collect;
pub mod diskann;
pub mod diskann_io;
pub(crate) mod diskann_search;
pub mod distance;
pub mod fastscan;
pub mod index;
pub(crate) mod index_io_util;
pub mod io;
pub mod ivfflat;
pub mod ivfflat_io;
pub mod ivfpq;
pub mod ivfrq;
pub mod ivfrq_io;
pub mod ivfsq;
pub mod ivfsq_io;
pub mod kmeans;
pub mod logging;
pub mod memory;
pub mod opq;
pub mod pq;
mod preload;
pub mod range;
pub mod read_options;
pub mod rq;
pub mod search_stats;
pub mod shuffler;
pub(crate) mod sparse_table;
pub mod sq;
pub mod topk;
pub mod vamana;

#[cfg(test)]
mod concurrent_search_tests;
