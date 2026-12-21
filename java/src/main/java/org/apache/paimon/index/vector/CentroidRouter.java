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
 * Portable, read-only coarse centers shared by local IVF and DiskANN indexes.
 *
 * <p>All routing operations are lock-free and safe for concurrent threads. Cache integrations can
 * pin an instance across concurrent eviction via {@link #tryAcquireLease()}.
 */
public final class CentroidRouter implements AutoCloseable {

    private static final LongConsumer RELEASER =
            new LongConsumer() {
                @Override
                public void accept(long ptr) {
                    VectorIndexNative.freeRouter(ptr);
                }
            };

    /** Consumes ordinary IVF-FLAT training and takes ownership of its coarse centers. */
    public static CentroidRouter fromTraining(VectorIndexTraining coarse) {
        return new CentroidRouter(VectorIndexNative.routerFromTraining(coarse.takeNativePointer()));
    }

    private final NativeLeaseState state;
    private volatile int cachedDimension = -1;
    private volatile int cachedNlist = -1;

    CentroidRouter(long nativePtr) {
        this(nativePtr, RELEASER);
    }

    CentroidRouter(long nativePtr, LongConsumer releaser) {
        this.state = new NativeLeaseState(nativePtr, releaser);
    }

    static CentroidRouter fromNativePointerForTesting(long nativePtr) {
        return new CentroidRouter(nativePtr, RELEASER);
    }

    static CentroidRouter fromNativePointerForTesting(long nativePtr, LongConsumer releaser) {
        return new CentroidRouter(nativePtr, releaser);
    }

    public byte[] serialize() {
        long ptr = retainOpen();
        try {
            return VectorIndexNative.serializeRouter(ptr);
        } finally {
            state.releaseLease();
        }
    }

    /** Upper bound for validating stored payload lengths before reading into memory. */
    public static int maxSerializedBytes() {
        return VectorIndexNative.maxRouterBytes();
    }

    public static CentroidRouter deserialize(byte[] payload) {
        if (payload == null) {
            throw new NullPointerException("payload");
        }
        return new CentroidRouter(VectorIndexNative.deserializeRouter(payload));
    }

    public int dimension() {
        long ptr = retainOpen();
        try {
            return ensureDimension(ptr);
        } finally {
            state.releaseLease();
        }
    }

    public int nlist() {
        long ptr = retainOpen();
        try {
            return ensureNlist(ptr);
        } finally {
            state.releaseLease();
        }
    }

    /** Approximate native memory retained by the coarse centroid matrix in bytes. */
    public long retainedBytes() {
        long ptr = retainOpen();
        try {
            return (long) ensureDimension(ptr) * ensureNlist(ptr) * Float.BYTES;
        } finally {
            state.releaseLease();
        }
    }

    public int assignCentroid(float[] vector) {
        if (vector == null) {
            throw new NullPointerException("vector");
        }
        long ptr = retainOpen();
        try {
            return VectorIndexNative.assignCentroid(ptr, vector);
        } finally {
            state.releaseLease();
        }
    }

    public int[] findNearestCentroids(float[] query, int nprobe) {
        if (query == null) {
            throw new NullPointerException("query");
        }
        if (nprobe <= 0) {
            throw new IllegalArgumentException("nprobe must be positive");
        }
        long ptr = retainOpen();
        try {
            return VectorIndexNative.findNearestCentroids(ptr, query, nprobe);
        } finally {
            state.releaseLease();
        }
    }

    public boolean isClosed() {
        return state.isClosed();
    }

    public Lease tryAcquireLease() {
        if (!state.tryRetain()) {
            return null;
        }
        return new Lease(this);
    }

    @Override
    public void close() {
        state.close();
    }

    private long retainOpen() {
        if (!state.tryRetain()) {
            throw new IllegalStateException("CentroidRouter is closed");
        }
        return state.nativePtr();
    }

    private int ensureDimension(long ptr) {
        int dim = cachedDimension;
        if (dim < 0) {
            dim = VectorIndexNative.routerDimension(ptr);
            cachedDimension = dim;
        }
        return dim;
    }

    private int ensureNlist(long ptr) {
        int count = cachedNlist;
        if (count < 0) {
            count = VectorIndexNative.routerNlist(ptr);
            cachedNlist = count;
        }
        return count;
    }

    /**
     * Pinned reference keeping a {@link CentroidRouter} alive across concurrent eviction until
     * {@link #close()} and all in-flight calls on this lease have completed.
     */
    public static final class Lease implements AutoCloseable {
        private final CentroidRouter owner;
        private final NativeLeaseState leaseState;

        private Lease(final CentroidRouter owner) {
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

        public byte[] serialize() {
            long ptr = retainOpenLease();
            try {
                return VectorIndexNative.serializeRouter(ptr);
            } finally {
                releaseInFlightCall();
            }
        }

        public int dimension() {
            long ptr = retainOpenLease();
            try {
                return owner.ensureDimension(ptr);
            } finally {
                releaseInFlightCall();
            }
        }

        public int nlist() {
            long ptr = retainOpenLease();
            try {
                return owner.ensureNlist(ptr);
            } finally {
                releaseInFlightCall();
            }
        }

        public long retainedBytes() {
            long ptr = retainOpenLease();
            try {
                return (long) owner.ensureDimension(ptr) * owner.ensureNlist(ptr) * Float.BYTES;
            } finally {
                releaseInFlightCall();
            }
        }

        public int assignCentroid(float[] vector) {
            if (vector == null) {
                throw new NullPointerException("vector");
            }
            long ptr = retainOpenLease();
            try {
                return VectorIndexNative.assignCentroid(ptr, vector);
            } finally {
                releaseInFlightCall();
            }
        }

        public int[] findNearestCentroids(float[] query, int nprobe) {
            if (query == null) {
                throw new NullPointerException("query");
            }
            if (nprobe <= 0) {
                throw new IllegalArgumentException("nprobe must be positive");
            }
            long ptr = retainOpenLease();
            try {
                return VectorIndexNative.findNearestCentroids(ptr, query, nprobe);
            } finally {
                releaseInFlightCall();
            }
        }

        long retainOpenLease() {
            if (!leaseState.tryRetain()) {
                throw new IllegalStateException("CentroidRouter.Lease is closed");
            }
            return leaseState.nativePtr();
        }

        void releaseInFlightCall() {
            leaseState.releaseLease();
        }

        @Override
        public void close() {
            leaseState.close();
        }
    }
}
