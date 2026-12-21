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
 * Thread-safe off-heap memory pool shared across {@link VectorIndexReader} and {@link
 * VectorIndexConcurrentSearcher} instances.
 *
 * <p>Retained reader buffers (such as IVF payloads, PQ codebooks and precomputed tables, and
 * DiskANN resident or cached windows) allocate from this pool up to {@link #maxBytes()}. When the
 * pool reaches its limit, optional caches gracefully fall back to streaming while required buffers
 * fail admission. Outstanding native allocations keep the underlying native pool alive even after
 * {@link #close()} is called.
 */
public final class VectorIndexMemoryPool implements AutoCloseable {

    private static final LongConsumer RELEASER =
            new LongConsumer() {
                @Override
                public void accept(long ptr) {
                    VectorIndexNative.freeMemoryPool(ptr);
                }
            };

    private final long maxBytes;
    private final NativeLeaseState state;

    public VectorIndexMemoryPool(long maxBytes) {
        if (maxBytes < 0L) {
            throw new IllegalArgumentException("maxBytes must be non-negative");
        }
        this.maxBytes = maxBytes;
        this.state = new NativeLeaseState(VectorIndexNative.createMemoryPool(maxBytes), RELEASER);
    }

    private VectorIndexMemoryPool(long nativePtr, long maxBytes) {
        this.maxBytes = maxBytes;
        this.state = new NativeLeaseState(nativePtr, RELEASER);
    }

    static VectorIndexMemoryPool fromNativePointerForTesting(long nativePtr, long maxBytes) {
        return new VectorIndexMemoryPool(nativePtr, maxBytes);
    }

    public long maxBytes() {
        requireRetained();
        try {
            return maxBytes;
        } finally {
            state.releaseLease();
        }
    }

    public long allocatedBytes() {
        long ptr = requireRetained();
        try {
            return VectorIndexNative.memoryPoolAllocatedBytes(ptr);
        } finally {
            state.releaseLease();
        }
    }

    public boolean isClosed() {
        return state.isClosed();
    }

    long retainNativePointer() {
        return requireRetained();
    }

    void releaseLease() {
        state.releaseLease();
    }

    private long requireRetained() {
        if (!state.tryRetain()) {
            throw new IllegalStateException("VectorIndexMemoryPool is closed");
        }
        return state.nativePtr();
    }

    @Override
    public void close() {
        state.close();
    }
}
