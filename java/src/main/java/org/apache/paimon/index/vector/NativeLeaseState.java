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

import java.util.concurrent.atomic.AtomicLong;
import java.util.function.LongConsumer;

/**
 * Lock-free reference counter for thread-safe native handles and pinned leases.
 *
 * <p>Holds one base reference until {@link #close()} is called. Active leases or in-flight calls
 * retained before {@link #close()} keep the underlying handle valid and defer release until the
 * final retained reference exits.
 */
final class NativeLeaseState {
    private static final long CLOSED_BIT = 1L << 62;
    private static final long COUNT_MASK = CLOSED_BIT - 1L;

    private final long nativePtr;
    private final LongConsumer releaser;
    private final AtomicLong state;

    NativeLeaseState(long nativePtr, LongConsumer releaser) {
        this.nativePtr = nativePtr;
        this.releaser = releaser;
        this.state = new AtomicLong(nativePtr == 0L ? CLOSED_BIT : 1L);
    }

    long nativePtr() {
        return nativePtr;
    }

    boolean isClosed() {
        return (state.get() & CLOSED_BIT) != 0L;
    }

    boolean tryRetain() {
        while (true) {
            long current = state.get();
            if ((current & CLOSED_BIT) != 0L) {
                return false;
            }
            long count = current & COUNT_MASK;
            if (count == COUNT_MASK) {
                throw new IllegalStateException("Native handle lease count overflow");
            }
            if (state.compareAndSet(current, current + 1L)) {
                return true;
            }
        }
    }

    void releaseLease() {
        while (true) {
            long current = state.get();
            long count = current & COUNT_MASK;
            if (count == 0L) {
                throw new IllegalStateException("Native handle lease count underflow");
            }
            long next = current - 1L;
            if (state.compareAndSet(current, next)) {
                if (count == 1L && (current & CLOSED_BIT) != 0L) {
                    freeNative();
                }
                return;
            }
        }
    }

    void close() {
        while (true) {
            long current = state.get();
            if ((current & CLOSED_BIT) != 0L) {
                return;
            }
            long next = (current - 1L) | CLOSED_BIT;
            if (state.compareAndSet(current, next)) {
                if ((next & COUNT_MASK) == 0L) {
                    freeNative();
                }
                return;
            }
        }
    }

    private void freeNative() {
        if (nativePtr != 0L) {
            releaser.accept(nativePtr);
        }
    }
}
