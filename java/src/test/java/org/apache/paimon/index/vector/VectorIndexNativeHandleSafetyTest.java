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

import java.io.ByteArrayOutputStream;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

public class VectorIndexNativeHandleSafetyTest {

    public static void main(String[] args) {
        VectorIndexNativeLoaderSmokeTest.configureExternalLibrary(args);

        testWriterRejectsReentrantCloseDuringNativeCall();
        testReaderRejectsReentrantCloseDuringNativeCall();
        testReaderRejectsWorkerCallbackReentryDuringBatchSearch();
        testConcurrentSearcherRejectsCallbackReentryAndDefersClose();
        testSharedLeaseRejectsCallbackReentryAndDefersCloseDuringInFlightSearch();
    }

    private static void testWriterRejectsReentrantCloseDuringNativeCall() {
        VectorIndexWriter writer = newPopulatedWriter();
        SelfClosingOutputStream output = new SelfClosingOutputStream(writer);
        try {
            writer.writeIndex(output);
            assertTrue(output.closeAttempted());
            assertTrue(output.closeRejected());
            assertTrue(output.toByteArray().length > 0);
        } finally {
            writer.close();
        }
    }

    private static void testReaderRejectsReentrantCloseDuringNativeCall() {
        SelfClosingSeekableInputStream input =
                new SelfClosingSeekableInputStream(buildIndexBytes());
        VectorIndexReader reader = new VectorIndexReader(input);
        input.setReader(reader);
        try {
            VectorSearchResult result = reader.search(new float[] {0.0f}, new VectorSearchParams(1, 1));
            assertEquals(1, result.ids().length);
            assertTrue(input.closeAttempted());
            assertTrue(input.closeRejected());
            assertEquals(2L, reader.totalVectors());
        } finally {
            reader.close();
        }
    }

    private static void testReaderRejectsWorkerCallbackReentryDuringBatchSearch() {
        WorkerReentrantInput input = new WorkerReentrantInput(buildDiskAnnIndexBytes());
        VectorIndexReader reader = new VectorIndexReader(input, 83446L);
        input.setReader(reader);
        input.setOperationThread(Thread.currentThread());
        try {
            float[] queries = new float[64 * 16];
            Random random = new Random(11L);
            for (int offset = 0; offset < queries.length; offset++) {
                queries[offset] = (float) random.nextGaussian();
            }
            VectorSearchBatchResult result =
                    reader.searchBatch(queries, 64, VectorSearchParams.diskAnn(1, 100));
            assertEquals(64, result.ids().length);
            assertTrue(input.workerReentryAttempted());
            assertTrue(input.workerReentryRejected());
        } finally {
            reader.close();
        }
    }

    private static void testConcurrentSearcherRejectsCallbackReentryAndDefersClose() {
        byte[] diskAnnBytes = buildDiskAnnIndexBytes();

        // 1. Reject same-thread and worker-thread callback reentry into ConcurrentSearcher.
        SearcherReentrantInput reentrantInput = new SearcherReentrantInput(diskAnnBytes);
        try (VectorIndexReader reader = new VectorIndexReader(reentrantInput, 83446L);
                VectorIndexConcurrentSearcher searcher = reader.concurrentSearcher()) {
            reentrantInput.setSearcher(searcher);
            float[] queries = new float[64 * 16];
            Random random = new Random(13L);
            for (int offset = 0; offset < queries.length; offset++) {
                queries[offset] = (float) random.nextGaussian();
            }
            VectorSearchBatchResult result =
                    searcher.searchBatch(queries, 64, VectorSearchParams.diskAnn(1, 100));
            assertEquals(64, result.ids().length);
            assertTrue(reentrantInput.closeReentryRejected());
            assertTrue(reentrantInput.searchReentryRejected());
        }

        // 2. Concurrent close() from another thread while pread() is in flight must succeed
        // immediately without blocking, keep native allocations alive until the active lease
        // finishes, and release all native pool bytes once the query returns.
        final CountDownLatch enteredPread = new CountDownLatch(1);
        final CountDownLatch releasePread = new CountDownLatch(1);
        final AtomicBoolean blockReads = new AtomicBoolean(false);
        VectorIndexInput latchingInput =
                new VectorIndexInput() {
                    @Override
                    public void pread(long[] positions, byte[][] buffers) {
                        if (blockReads.compareAndSet(true, false)) {
                            enteredPread.countDown();
                            try {
                                if (!releasePread.await(10L, TimeUnit.SECONDS)) {
                                    throw new RuntimeException("timed out waiting for close()");
                                }
                            } catch (InterruptedException e) {
                                Thread.currentThread().interrupt();
                                throw new RuntimeException(e);
                            }
                        }
                        for (int i = 0; i < positions.length; i++) {
                            System.arraycopy(
                                    diskAnnBytes,
                                    (int) positions[i],
                                    buffers[i],
                                    0,
                                    buffers[i].length);
                        }
                    }
                };

        final VectorIndexMemoryPool pool = new VectorIndexMemoryPool(16L * 1024 * 1024);
        try {
            final VectorIndexConcurrentSearcher searcher;
            try (VectorIndexReader reader = new VectorIndexReader(latchingInput, 65536L, pool)) {
                searcher = reader.concurrentSearcher();
            }
            assertTrue(pool.allocatedBytes() > 0L);

            blockReads.set(true);
            final AtomicReference<Throwable> workerFailure = new AtomicReference<Throwable>();
            final AtomicReference<VectorSearchResult> workerResult =
                    new AtomicReference<VectorSearchResult>();
            Thread queryThread =
                    new Thread(
                            new Runnable() {
                                @Override
                                public void run() {
                                    try {
                                        float[] q = new float[16];
                                        workerResult.set(
                                                searcher.search(
                                                        q, VectorSearchParams.diskAnn(2, 64)));
                                    } catch (Throwable t) {
                                        workerFailure.set(t);
                                    }
                                }
                            });
            queryThread.start();
            try {
                assertTrue(enteredPread.await(10L, TimeUnit.SECONDS));
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException(e);
            }

            // Close while queryThread is suspended inside native search -> Java pread callback.
            searcher.close();
            assertTrue(searcher.isClosed());
            assertTrue(searcher.tryAcquireLease() == null);
            assertTrue(pool.allocatedBytes() > 0L);

            releasePread.countDown();
            try {
                queryThread.join(10000L);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException(e);
            }
            if (workerFailure.get() != null) {
                throw new AssertionError("in-flight query failed during concurrent close",
                        workerFailure.get());
            }
            assertEquals(2, workerResult.get().ids().length);
            assertEquals(0L, pool.allocatedBytes());
        } finally {
            pool.close();
        }
    }

    private static void testSharedLeaseRejectsCallbackReentryAndDefersCloseDuringInFlightSearch() {
        final byte[] diskAnnBytes = buildDiskAnnIndexBytes();

        // 1. Reject pread() callback reentry into Lease.close() and Lease.search().
        LeaseReentrantInput reentrantInput = new LeaseReentrantInput(diskAnnBytes);
        try (VectorIndexReader reader = new VectorIndexReader(reentrantInput, 83446L);
                VectorIndexConcurrentSearcher searcher = reader.concurrentSearcher();
                VectorIndexConcurrentSearcher.Lease lease = searcher.tryAcquireLease()) {
            assertTrue(lease != null);
            searcher.close();
            reentrantInput.setLease(lease);

            float[] queries = new float[64 * 16];
            Random random = new Random(17L);
            for (int offset = 0; offset < queries.length; offset++) {
                queries[offset] = (float) random.nextGaussian();
            }
            VectorSearchBatchResult result =
                    lease.searchBatch(queries, 64, VectorSearchParams.diskAnn(1, 100));
            assertEquals(64, result.ids().length);
            assertTrue(reentrantInput.closeReentryRejected());
            assertTrue(reentrantInput.searchReentryRejected());
            assertTrue(!lease.isClosed());
        }

        // 2. Acquire Lease, evict searcher (only Lease holds ref), enter JNI lease.search() on
        // Thread A, then call lease.close() on the SAME Lease from Thread B while pread() is in
        // flight. Native memory must stay alive until Thread A exits JNI.
        final CountDownLatch enteredPread = new CountDownLatch(1);
        final CountDownLatch releasePread = new CountDownLatch(1);
        final AtomicBoolean blockReads = new AtomicBoolean(false);
        VectorIndexInput latchingInput =
                new VectorIndexInput() {
                    @Override
                    public void pread(long[] positions, byte[][] buffers) {
                        if (blockReads.compareAndSet(true, false)) {
                            enteredPread.countDown();
                            try {
                                if (!releasePread.await(10L, TimeUnit.SECONDS)) {
                                    throw new RuntimeException("timed out waiting for lease.close()");
                                }
                            } catch (InterruptedException e) {
                                Thread.currentThread().interrupt();
                                throw new RuntimeException(e);
                            }
                        }
                        for (int i = 0; i < positions.length; i++) {
                            System.arraycopy(
                                    diskAnnBytes,
                                    (int) positions[i],
                                    buffers[i],
                                    0,
                                    buffers[i].length);
                        }
                    }
                };

        final VectorIndexMemoryPool pool = new VectorIndexMemoryPool(16L * 1024 * 1024);
        try {
            final VectorIndexConcurrentSearcher searcher;
            try (VectorIndexReader reader = new VectorIndexReader(latchingInput, 65536L, pool)) {
                searcher = reader.concurrentSearcher();
            }
            final VectorIndexConcurrentSearcher.Lease sharedLease = searcher.tryAcquireLease();
            assertTrue(sharedLease != null);
            searcher.close();
            assertTrue(searcher.isClosed());
            assertTrue(pool.allocatedBytes() > 0L);

            blockReads.set(true);
            final AtomicReference<Throwable> workerFailure = new AtomicReference<Throwable>();
            final AtomicReference<VectorSearchResult> workerResult =
                    new AtomicReference<VectorSearchResult>();
            Thread queryThread =
                    new Thread(
                            new Runnable() {
                                @Override
                                public void run() {
                                    try {
                                        float[] q = new float[16];
                                        workerResult.set(
                                                sharedLease.search(
                                                        q, VectorSearchParams.diskAnn(2, 64)));
                                    } catch (Throwable t) {
                                        workerFailure.set(t);
                                    }
                                }
                            });
            queryThread.start();
            try {
                assertTrue(enteredPread.await(10L, TimeUnit.SECONDS));
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException(e);
            }

            // Close the SAME lease while queryThread is suspended inside native search.
            sharedLease.close();
            assertTrue(sharedLease.isClosed());
            boolean closedRejected = false;
            try {
                sharedLease.search(new float[16], VectorSearchParams.diskAnn(1, 16));
            } catch (IllegalStateException expected) {
                closedRejected = true;
            }
            assertTrue(closedRejected);
            assertTrue(pool.allocatedBytes() > 0L);

            releasePread.countDown();
            try {
                queryThread.join(10000L);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException(e);
            }
            if (workerFailure.get() != null) {
                throw new AssertionError(
                        "in-flight lease query failed during concurrent lease.close()",
                        workerFailure.get());
            }
            assertEquals(2, workerResult.get().ids().length);
            assertEquals(0L, pool.allocatedBytes());
        } finally {
            pool.close();
        }
    }

    private static byte[] buildIndexBytes() {
        VectorIndexWriter writer = newPopulatedWriter();
        ByteArrayPositionOutputStream output = new ByteArrayPositionOutputStream();
        try {
            writer.writeIndex(output);
            return output.toByteArray();
        } finally {
            writer.close();
        }
    }

    private static byte[] buildDiskAnnIndexBytes() {
        int dimension = 16;
        int vectorCount = 5000;
        float[] data = new float[vectorCount * dimension];
        long[] ids = new long[vectorCount];
        Random random = new Random(7L);
        for (int row = 0; row < vectorCount; row++) {
            ids[row] = row;
            for (int column = 0; column < dimension; column++) {
                data[row * dimension + column] = (float) random.nextGaussian();
            }
        }

        Map<String, String> options = new HashMap<String, String>();
        options.put("index.type", "diskann");
        options.put("dimension", Integer.toString(dimension));
        options.put("metric", "l2");
        options.put("pq.m", "4");
        options.put("pq.bits", "4");
        options.put("diskann.max-degree", "8");
        options.put("diskann.build-search-list-size", "16");

        VectorIndexWriter writer =
                new VectorIndexWriter(
                        VectorIndexTrainer.train(options, data, vectorCount));
        ByteArrayPositionOutputStream output = new ByteArrayPositionOutputStream();
        try {
            writer.addVectors(ids, data, vectorCount);
            writer.writeIndex(output);
            return output.toByteArray();
        } finally {
            writer.close();
        }
    }

    private static VectorIndexWriter newPopulatedWriter() {
        VectorIndexWriter writer =
                new VectorIndexWriter(
                        VectorIndexTrainer.train(ivfFlatOptions(), new float[] {0.0f, 1.0f}, 2));
        writer.addVectors(new long[] {1L, 2L}, new float[] {0.0f, 1.0f}, 2);
        return writer;
    }

    private static Map<String, String> ivfFlatOptions() {
        Map<String, String> options = new HashMap<String, String>();
        options.put("index.type", "ivf_flat");
        options.put("dimension", "1");
        options.put("nlist", "1");
        options.put("metric", "l2");
        return options;
    }

    private static void assertEquals(int expected, int actual) {
        if (expected != actual) {
            throw new AssertionError("expected " + expected + " but got " + actual);
        }
    }

    private static void assertEquals(long expected, long actual) {
        if (expected != actual) {
            throw new AssertionError("expected " + expected + " but got " + actual);
        }
    }

    private static void assertTrue(boolean value) {
        if (!value) {
            throw new AssertionError("expected true");
        }
    }

    public static final class ByteArrayPositionOutputStream {
        private final ByteArrayOutputStream out = new ByteArrayOutputStream();

        public void write(byte[] bytes) {
            out.write(bytes, 0, bytes.length);
        }

        public byte[] toByteArray() {
            return out.toByteArray();
        }
    }

    public static final class SelfClosingOutputStream {
        private final VectorIndexWriter writer;
        private final ByteArrayOutputStream out = new ByteArrayOutputStream();
        private boolean closeAttempted;
        private boolean closeRejected;

        SelfClosingOutputStream(VectorIndexWriter writer) {
            this.writer = writer;
        }

        public void write(byte[] bytes) {
            if (!closeAttempted) {
                closeAttempted = true;
                try {
                    writer.close();
                } catch (IllegalStateException expected) {
                    closeRejected = true;
                }
            }
            out.write(bytes, 0, bytes.length);
        }

        boolean closeAttempted() {
            return closeAttempted;
        }

        boolean closeRejected() {
            return closeRejected;
        }

        byte[] toByteArray() {
            return out.toByteArray();
        }
    }

    public static final class SelfClosingSeekableInputStream implements VectorIndexInput {
        private final byte[] data;
        private VectorIndexReader reader;
        private boolean closeAttempted;
        private boolean closeRejected;

        SelfClosingSeekableInputStream(byte[] data) {
            this.data = data.clone();
        }

        void setReader(VectorIndexReader reader) {
            this.reader = reader;
        }

        @Override
        public void pread(long[] positions, byte[][] buffers) {
            tryCloseReaderOnce();
            if (positions.length != buffers.length) {
                throw new IllegalArgumentException("positions and buffers length mismatch");
            }
            for (int i = 0; i < positions.length; i++) {
                long readPosition = positions[i];
                byte[] buffer = buffers[i];
                if (readPosition < 0 || readPosition + buffer.length > data.length) {
                    throw new IllegalArgumentException("read out of range: " + readPosition);
                }
                System.arraycopy(data, (int) readPosition, buffer, 0, buffer.length);
            }
        }

        boolean closeAttempted() {
            return closeAttempted;
        }

        boolean closeRejected() {
            return closeRejected;
        }

        private void tryCloseReaderOnce() {
            if (reader == null || closeAttempted) {
                return;
            }
            closeAttempted = true;
            try {
                reader.close();
            } catch (IllegalStateException expected) {
                closeRejected = true;
            }
        }
    }

    public static final class WorkerReentrantInput implements VectorIndexInput {
        private final byte[] data;
        private final AtomicBoolean reentryAttempted = new AtomicBoolean();
        private final AtomicBoolean reentryRejected = new AtomicBoolean();
        private volatile VectorIndexReader reader;
        private volatile Thread operationThread;

        WorkerReentrantInput(byte[] data) {
            this.data = data.clone();
        }

        void setReader(VectorIndexReader reader) {
            this.reader = reader;
        }

        void setOperationThread(Thread operationThread) {
            this.operationThread = operationThread;
        }

        @Override
        public void pread(long[] positions, byte[][] buffers) {
            VectorIndexReader currentReader = reader;
            if (currentReader != null
                    && Thread.currentThread() != operationThread
                    && reentryAttempted.compareAndSet(false, true)) {
                try {
                    currentReader.metadata();
                } catch (IllegalStateException expected) {
                    reentryRejected.set(
                            expected.getMessage() != null
                                    && expected.getMessage().contains("input callback"));
                }
            }

            if (positions.length != buffers.length) {
                throw new IllegalArgumentException("positions and buffers length mismatch");
            }
            for (int i = 0; i < positions.length; i++) {
                long readPosition = positions[i];
                byte[] buffer = buffers[i];
                if (readPosition < 0 || readPosition + buffer.length > data.length) {
                    throw new IllegalArgumentException("read out of range: " + readPosition);
                }
                System.arraycopy(data, (int) readPosition, buffer, 0, buffer.length);
            }
        }

        boolean workerReentryAttempted() {
            return reentryAttempted.get();
        }

        boolean workerReentryRejected() {
            return reentryRejected.get();
        }
    }

    public static final class SearcherReentrantInput implements VectorIndexInput {
        private final byte[] data;
        private final AtomicBoolean attempted = new AtomicBoolean();
        private final AtomicBoolean closeRejected = new AtomicBoolean();
        private final AtomicBoolean searchRejected = new AtomicBoolean();
        private volatile VectorIndexConcurrentSearcher searcher;

        SearcherReentrantInput(byte[] data) {
            this.data = data.clone();
        }

        void setSearcher(VectorIndexConcurrentSearcher searcher) {
            this.searcher = searcher;
        }

        @Override
        public void pread(long[] positions, byte[][] buffers) {
            VectorIndexConcurrentSearcher current = searcher;
            if (current != null && attempted.compareAndSet(false, true)) {
                try {
                    current.close();
                } catch (IllegalStateException expected) {
                    closeRejected.set(
                            expected.getMessage() != null
                                    && expected.getMessage().contains("input callback"));
                }
                try {
                    current.search(new float[16], VectorSearchParams.diskAnn(1, 16));
                } catch (IllegalStateException expected) {
                    searchRejected.set(
                            expected.getMessage() != null
                                    && expected.getMessage().contains("input callback"));
                }
            }
            for (int i = 0; i < positions.length; i++) {
                System.arraycopy(data, (int) positions[i], buffers[i], 0, buffers[i].length);
            }
        }

        boolean closeReentryRejected() {
            return closeRejected.get();
        }

        boolean searchReentryRejected() {
            return searchRejected.get();
        }
    }

    public static final class LeaseReentrantInput implements VectorIndexInput {
        private final byte[] data;
        private final AtomicBoolean attempted = new AtomicBoolean();
        private final AtomicBoolean closeRejected = new AtomicBoolean();
        private final AtomicBoolean searchRejected = new AtomicBoolean();
        private volatile VectorIndexConcurrentSearcher.Lease lease;

        LeaseReentrantInput(byte[] data) {
            this.data = data.clone();
        }

        void setLease(VectorIndexConcurrentSearcher.Lease lease) {
            this.lease = lease;
        }

        @Override
        public void pread(long[] positions, byte[][] buffers) {
            VectorIndexConcurrentSearcher.Lease current = lease;
            if (current != null && attempted.compareAndSet(false, true)) {
                try {
                    current.close();
                } catch (IllegalStateException expected) {
                    closeRejected.set(
                            expected.getMessage() != null
                                    && expected.getMessage().contains("input callback"));
                }
                try {
                    current.search(new float[16], VectorSearchParams.diskAnn(1, 16));
                } catch (IllegalStateException expected) {
                    searchRejected.set(
                            expected.getMessage() != null
                                    && expected.getMessage().contains("input callback"));
                }
            }
            for (int i = 0; i < positions.length; i++) {
                System.arraycopy(data, (int) positions[i], buffers[i], 0, buffers[i].length);
            }
        }

        boolean closeReentryRejected() {
            return closeRejected.get();
        }

        boolean searchReentryRejected() {
            return searchRejected.get();
        }
    }
}
