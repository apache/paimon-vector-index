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

package org.apache.paimon.index.vector;

import java.util.function.LongConsumer;

/**
 * Thread-safe Top-K and batch Top-K searcher sharing immutable index metadata and bounded native
 * caches across concurrent queries.
 *
 * <p>Created from {@link VectorIndexReader#concurrentSearcher()}. The searcher may outlive the
 * originating {@link VectorIndexReader}, while the underlying {@link VectorIndexInput} must remain
 * valid and thread-safe until this searcher and all active {@link Lease} instances have closed.
 */
public final class VectorIndexConcurrentSearcher implements AutoCloseable {

    private static final LongConsumer RELEASER =
            new LongConsumer() {
                @Override
                public void accept(long ptr) {
                    VectorIndexNative.freeConcurrentSearcher(ptr);
                }
            };

    private final NativeLeaseState state;
    private final NativeCallbackContext nativeCallbackContext;
    private volatile VectorIndexMetadata metadata;

    VectorIndexConcurrentSearcher(
            long nativePtr,
            VectorIndexMetadata metadata,
            NativeCallbackContext nativeCallbackContext) {
        this(nativePtr, metadata, nativeCallbackContext, RELEASER);
    }

    VectorIndexConcurrentSearcher(
            long nativePtr,
            VectorIndexMetadata metadata,
            NativeCallbackContext nativeCallbackContext,
            LongConsumer releaser) {
        this.state = new NativeLeaseState(nativePtr, releaser);
        this.metadata = metadata;
        this.nativeCallbackContext = nativeCallbackContext;
    }

    static VectorIndexConcurrentSearcher fromNativePointerForTesting(long nativePtr) {
        return new VectorIndexConcurrentSearcher(
                nativePtr, null, new NativeCallbackContext(), RELEASER);
    }

    static VectorIndexConcurrentSearcher fromNativePointerForTesting(
            long nativePtr,
            NativeCallbackContext nativeCallbackContext,
            LongConsumer releaser) {
        return new VectorIndexConcurrentSearcher(
                nativePtr, null, nativeCallbackContext, releaser);
    }

    public VectorIndexMetadata metadata() {
        long ptr = retainOpen();
        try {
            return ensureMetadata(ptr);
        } finally {
            state.releaseLease();
        }
    }

    public String indexType() {
        return metadata().indexType();
    }

    public int dimension() {
        return metadata().dimension();
    }

    public long totalVectors() {
        return metadata().totalVectors();
    }

    /**
     * Live bytes currently retained by this searcher's index state in the configured {@link
     * VectorIndexMemoryPool}, or zero if no pool was installed on the originating reader.
     */
    public long allocatedBytes() {
        long ptr = retainOpen();
        try {
            return VectorIndexNative.concurrentSearcherAllocatedBytes(ptr);
        } finally {
            state.releaseLease();
        }
    }

    public boolean isClosed() {
        return state.isClosed();
    }

    /**
     * Pins this searcher for one or more queries, returning {@code null} if {@link #close()} has
     * already been called. Once acquired, the returned {@link Lease} remains valid even if another
     * thread concurrently closes (evicts) this searcher.
     */
    public Lease tryAcquireLease() {
        rejectCallbackReentry();
        if (!state.tryRetain()) {
            return null;
        }
        return new Lease(this);
    }

    public VectorSearchResult search(float[] query, VectorSearchParams params) {
        validateQuery(query);
        validateParams(params);
        long ptr = retainOpen();
        try {
            return VectorIndexNative.concurrentSearcherSearch(ptr, query, params);
        } finally {
            state.releaseLease();
        }
    }

    public VectorSearchResult search(
            float[] query, VectorSearchParams params, byte[] roaringFilter) {
        validateQuery(query);
        validateParams(params);
        validateFilter(roaringFilter);
        long ptr = retainOpen();
        try {
            return VectorIndexNative.concurrentSearcherSearchWithRoaringFilter(
                    ptr, query, params, roaringFilter);
        } finally {
            state.releaseLease();
        }
    }

    public VectorSearchBatchResult searchBatch(
            float[] queries, int queryCount, VectorSearchParams params) {
        validateQueries(queries);
        validateParams(params);
        long ptr = retainOpen();
        try {
            return VectorIndexNative.concurrentSearcherSearchBatch(
                    ptr, queries, queryCount, params);
        } finally {
            state.releaseLease();
        }
    }

    public VectorSearchBatchResult searchBatch(
            float[] queries, int queryCount, VectorSearchParams params, byte[] roaringFilter) {
        validateQueries(queries);
        validateParams(params);
        validateFilter(roaringFilter);
        long ptr = retainOpen();
        try {
            return VectorIndexNative.concurrentSearcherSearchBatchWithRoaringFilter(
                    ptr, queries, queryCount, params, roaringFilter);
        } finally {
            state.releaseLease();
        }
    }

    @Override
    public void close() {
        rejectCallbackReentry();
        state.close();
    }

    private long retainOpen() {
        rejectCallbackReentry();
        if (!state.tryRetain()) {
            throw new IllegalStateException("VectorIndexConcurrentSearcher is closed");
        }
        return state.nativePtr();
    }

    private VectorIndexMetadata ensureMetadata(long ptr) {
        VectorIndexMetadata current = metadata;
        if (current == null) {
            current = VectorIndexNative.concurrentSearcherMetadata(ptr);
            metadata = current;
        }
        return current;
    }

    private void rejectCallbackReentry() {
        if (nativeCallbackContext.isActiveOnCurrentThread()) {
            throw new IllegalStateException(
                    "VectorIndexConcurrentSearcher native handle is already in use by its input callback");
        }
    }

    private static void validateQuery(float[] query) {
        if (query == null) {
            throw new NullPointerException("query");
        }
    }

    private static void validateQueries(float[] queries) {
        if (queries == null) {
            throw new NullPointerException("queries");
        }
    }

    private static void validateParams(VectorSearchParams params) {
        if (params == null) {
            throw new NullPointerException("params");
        }
    }

    private static void validateFilter(byte[] roaringFilter) {
        if (roaringFilter == null) {
            throw new NullPointerException("roaringFilter");
        }
    }

    /**
     * Pinned reference to an open {@link VectorIndexConcurrentSearcher} that keeps the native
     * handle alive across concurrent cache eviction until {@link #close()} and all in-flight calls
     * on this lease have completed.
     */
    public static final class Lease implements AutoCloseable {
        private final VectorIndexConcurrentSearcher owner;
        private final NativeLeaseState leaseState;

        private Lease(final VectorIndexConcurrentSearcher owner) {
            this.owner = owner;
            this.leaseState =
                    new NativeLeaseState(
                            owner.state.nativePtr(),
                            new LongConsumer() {
                                @Override
                                public void accept(long ignoredPtr) {
                                    owner.state.releaseLease();
                                }
                            });
        }

        public boolean isClosed() {
            return leaseState.isClosed();
        }

        public VectorIndexMetadata metadata() {
            long ptr = retainOpenLease();
            try {
                return owner.ensureMetadata(ptr);
            } finally {
                releaseInFlightCall();
            }
        }

        public int dimension() {
            return metadata().dimension();
        }

        public long allocatedBytes() {
            long ptr = retainOpenLease();
            try {
                return VectorIndexNative.concurrentSearcherAllocatedBytes(ptr);
            } finally {
                releaseInFlightCall();
            }
        }

        public VectorSearchResult search(float[] query, VectorSearchParams params) {
            validateQuery(query);
            validateParams(params);
            long ptr = retainOpenLease();
            try {
                return VectorIndexNative.concurrentSearcherSearch(ptr, query, params);
            } finally {
                releaseInFlightCall();
            }
        }

        public VectorSearchResult search(
                float[] query, VectorSearchParams params, byte[] roaringFilter) {
            validateQuery(query);
            validateParams(params);
            validateFilter(roaringFilter);
            long ptr = retainOpenLease();
            try {
                return VectorIndexNative.concurrentSearcherSearchWithRoaringFilter(
                        ptr, query, params, roaringFilter);
            } finally {
                releaseInFlightCall();
            }
        }

        public VectorSearchBatchResult searchBatch(
                float[] queries, int queryCount, VectorSearchParams params) {
            validateQueries(queries);
            validateParams(params);
            long ptr = retainOpenLease();
            try {
                return VectorIndexNative.concurrentSearcherSearchBatch(
                        ptr, queries, queryCount, params);
            } finally {
                releaseInFlightCall();
            }
        }

        public VectorSearchBatchResult searchBatch(
                float[] queries, int queryCount, VectorSearchParams params, byte[] roaringFilter) {
            validateQueries(queries);
            validateParams(params);
            validateFilter(roaringFilter);
            long ptr = retainOpenLease();
            try {
                return VectorIndexNative.concurrentSearcherSearchBatchWithRoaringFilter(
                        ptr, queries, queryCount, params, roaringFilter);
            } finally {
                releaseInFlightCall();
            }
        }

        long retainOpenLease() {
            owner.rejectCallbackReentry();
            if (!leaseState.tryRetain()) {
                throw new IllegalStateException("VectorIndexConcurrentSearcher.Lease is closed");
            }
            return leaseState.nativePtr();
        }

        void releaseInFlightCall() {
            leaseState.releaseLease();
        }

        @Override
        public void close() {
            owner.rejectCallbackReentry();
            leaseState.close();
        }
    }
}
