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

import java.util.concurrent.atomic.AtomicBoolean;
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
        this.state = new NativeLeaseState(nativePtr, RELEASER);
    }

    static CentroidRouter fromNativePointerForTesting(long nativePtr) {
        return new CentroidRouter(nativePtr);
    }

    public byte[] serialize() {
        Lease lease = acquireLease();
        try {
            return lease.serialize();
        } finally {
            lease.close();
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
        Lease lease = acquireLease();
        try {
            return lease.dimension();
        } finally {
            lease.close();
        }
    }

    public int nlist() {
        Lease lease = acquireLease();
        try {
            return lease.nlist();
        } finally {
            lease.close();
        }
    }

    /** Approximate native memory retained by the coarse centroid matrix in bytes. */
    public long retainedBytes() {
        Lease lease = acquireLease();
        try {
            return lease.retainedBytes();
        } finally {
            lease.close();
        }
    }

    public int assignCentroid(float[] vector) {
        if (vector == null) {
            throw new NullPointerException("vector");
        }
        Lease lease = acquireLease();
        try {
            return lease.assignCentroidValidated(vector);
        } finally {
            lease.close();
        }
    }

    public int[] findNearestCentroids(float[] query, int nprobe) {
        if (query == null) {
            throw new NullPointerException("query");
        }
        if (nprobe <= 0) {
            throw new IllegalArgumentException("nprobe must be positive");
        }
        Lease lease = acquireLease();
        try {
            return lease.findNearestCentroidsValidated(query, nprobe);
        } finally {
            lease.close();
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

    private Lease acquireLease() {
        Lease lease = tryAcquireLease();
        if (lease == null) {
            throw new IllegalStateException("CentroidRouter is closed");
        }
        return lease;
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

    /** Pinned reference keeping a {@link CentroidRouter} alive across concurrent eviction. */
    public static final class Lease implements AutoCloseable {
        private final CentroidRouter owner;
        private final AtomicBoolean closed = new AtomicBoolean(false);

        private Lease(CentroidRouter owner) {
            this.owner = owner;
        }

        public byte[] serialize() {
            return VectorIndexNative.serializeRouter(requireOpenLease());
        }

        public int dimension() {
            return owner.ensureDimension(requireOpenLease());
        }

        public int nlist() {
            return owner.ensureNlist(requireOpenLease());
        }

        public long retainedBytes() {
            long ptr = requireOpenLease();
            return (long) owner.ensureDimension(ptr) * owner.ensureNlist(ptr) * Float.BYTES;
        }

        public int assignCentroid(float[] vector) {
            if (vector == null) {
                throw new NullPointerException("vector");
            }
            return assignCentroidValidated(vector);
        }

        public int[] findNearestCentroids(float[] query, int nprobe) {
            if (query == null) {
                throw new NullPointerException("query");
            }
            if (nprobe <= 0) {
                throw new IllegalArgumentException("nprobe must be positive");
            }
            return findNearestCentroidsValidated(query, nprobe);
        }

        private int assignCentroidValidated(float[] vector) {
            return VectorIndexNative.assignCentroid(requireOpenLease(), vector);
        }

        private int[] findNearestCentroidsValidated(float[] query, int nprobe) {
            return VectorIndexNative.findNearestCentroids(requireOpenLease(), query, nprobe);
        }

        private long requireOpenLease() {
            if (closed.get()) {
                throw new IllegalStateException("CentroidRouter.Lease is closed");
            }
            return owner.state.nativePtr();
        }

        @Override
        public void close() {
            if (closed.compareAndSet(false, true)) {
                owner.state.releaseLease();
            }
        }
    }
}
