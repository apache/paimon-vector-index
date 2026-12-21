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

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

import org.apache.paimon.index.vector.VectorIndexNativeValidationTest.ByteArrayPositionOutputStream;
import org.apache.paimon.index.vector.VectorIndexNativeValidationTest.ByteArraySeekableInputStream;

/** End-to-end JNI tests for {@link VectorIndexConcurrentSearcher}, {@link VectorIndexMemoryPool},
 * {@link VectorIndexReader#preload()}, and lock-free {@link CentroidRouter}.
 */
public final class VectorIndexConcurrentSearcherTest {

    private static final String[] ALGORITHMS =
            new String[] {"ivf_flat", "ivf_sq", "ivf_pq", "ivf_rq", "diskann"};
    private static final String[] METRICS = new String[] {"l2", "cosine", "inner_product"};

    private VectorIndexConcurrentSearcherTest() {}

    public static void main(String[] args) {
        VectorIndexNativeLoaderSmokeTest.configureExternalLibrary(args);
        run();
    }

    static void run() {
        testAllAlgorithmsSingleAndBatchConcurrentSearch();
        testPreloadAndSharedMemoryPoolAdmissionAndRelease();
        testConcurrentLeaseEvictionSafety();
        testConcurrentCloseOnSharedLease();
    }

    private static void testAllAlgorithmsSingleAndBatchConcurrentSearch() {
        final int n = 256;
        final int d = 16;
        final float[] vectors = new float[n * d];
        for (int i = 0; i < vectors.length; i++) {
            vectors[i] = ((i * 31 + i / 7) % 257) / 257.0f - 0.4f;
        }
        final long[] ids = new long[n];
        final int[] evenLow16 = new int[n / 2];
        for (int i = 0; i < n; i++) {
            ids[i] = i * 3L + 100L;
            if ((i & 1) == 0) {
                evenLow16[i / 2] = (int) ids[i];
            }
        }
        final byte[] filter = roaringTreemapLow16(0, evenLow16);
        final float[] query = Arrays.copyOfRange(vectors, d, 2 * d);
        final float[] batchQueries = new float[3 * d];
        System.arraycopy(query, 0, batchQueries, 0, d);
        for (int j = 0; j < d; j++) {
            batchQueries[d + j] = query[j] * 0.5f + 0.1f;
            batchQueries[2 * d + j] = -query[j] * 0.25f + 0.2f;
        }

        ExecutorService executor = Executors.newFixedThreadPool(4);
        try {
            for (String kind : ALGORITHMS) {
                for (String metric : METRICS) {
                    byte[] indexBytes = buildFixture(kind, metric, vectors, ids, n, d);
                    final VectorSearchParams params =
                            "diskann".equals(kind)
                                    ? VectorSearchParams.diskAnn(9, 128)
                                    : VectorSearchParams.ivf(9, 4);

                    final VectorSearchResult expectedSingle;
                    final VectorSearchResult expectedFiltered;
                    final VectorSearchBatchResult expectedBatch;
                    final VectorSearchBatchResult expectedFilteredBatch;
                    try (VectorIndexReader reference =
                            new VectorIndexReader(new ByteArraySeekableInputStream(indexBytes))) {
                        expectedSingle = reference.search(query, params);
                        expectedFiltered = reference.search(query, params, filter);
                        expectedBatch = reference.searchBatch(batchQueries, 3, params);
                        expectedFilteredBatch =
                                reference.searchBatch(batchQueries, 3, params, filter);
                    }

                    final VectorIndexConcurrentSearcher searcher;
                    try (VectorIndexReader reader =
                            new VectorIndexReader(
                                    new ByteArraySeekableInputStream(indexBytes),
                                    8L * 1024 * 1024)) {
                        reader.optimizeForSearch();
                        searcher = reader.concurrentSearcher();
                        check(searcher != null, "concurrentSearcher non-null for " + kind);
                        check(
                                kind.equals(searcher.indexType()),
                                "indexType matches for " + kind);
                        check(searcher.dimension() == d, "dimension matches");
                        check(searcher.totalVectors() == n, "totalVectors matches");
                    }

                    // Reader is closed; searcher must remain usable across concurrent threads.
                    try {
                        assertSingleEquals(
                                expectedSingle, searcher.search(query, params), kind, metric);
                        assertSingleEquals(
                                expectedFiltered,
                                searcher.search(query, params, filter),
                                kind,
                                metric);
                        assertBatchEquals(
                                expectedBatch,
                                searcher.searchBatch(batchQueries, 3, params),
                                kind,
                                metric);
                        assertBatchEquals(
                                expectedFilteredBatch,
                                searcher.searchBatch(batchQueries, 3, params, filter),
                                kind,
                                metric);

                        List<Future<Void>> futures = new ArrayList<Future<Void>>();
                        for (int t = 0; t < 4; t++) {
                            final int worker = t;
                            futures.add(
                                    executor.submit(
                                            new Callable<Void>() {
                                                @Override
                                                public Void call() {
                                                    for (int iter = 0; iter < 6; iter++) {
                                                        boolean filtered = (worker & 1) == 1;
                                                        if ((iter & 1) == 0) {
                                                            VectorSearchResult actual =
                                                                    filtered
                                                                            ? searcher.search(
                                                                                    query,
                                                                                    params,
                                                                                    filter)
                                                                            : searcher.search(
                                                                                    query, params);
                                                            assertSingleEquals(
                                                                    filtered
                                                                            ? expectedFiltered
                                                                            : expectedSingle,
                                                                    actual,
                                                                    kind,
                                                                    metric);
                                                        } else {
                                                            VectorSearchBatchResult actual =
                                                                    filtered
                                                                            ? searcher.searchBatch(
                                                                                    batchQueries,
                                                                                    3,
                                                                                    params,
                                                                                    filter)
                                                                            : searcher.searchBatch(
                                                                                    batchQueries,
                                                                                    3,
                                                                                    params);
                                                            assertBatchEquals(
                                                                    filtered
                                                                            ? expectedFilteredBatch
                                                                            : expectedBatch,
                                                                    actual,
                                                                    kind,
                                                                    metric);
                                                        }
                                                    }
                                                    return null;
                                                }
                                            }));
                        }
                        for (Future<Void> future : futures) {
                            future.get();
                        }
                    } finally {
                        searcher.close();
                    }
                    check(searcher.isClosed(), "searcher reports closed");
                    check(searcher.tryAcquireLease() == null, "closed searcher returns null lease");
                }
            }
        } catch (Exception e) {
            throw new RuntimeException("Concurrent searcher test failed", e);
        } finally {
            executor.shutdownNow();
        }
    }

    private static void testPreloadAndSharedMemoryPoolAdmissionAndRelease() {
        final int n = 256;
        final int d = 16;
        final float[] vectors = new float[n * d];
        final long[] ids = new long[n];
        for (int i = 0; i < n; i++) {
            ids[i] = i + 1L;
            for (int j = 0; j < d; j++) {
                vectors[i * d + j] = ((i * 19 + j * 7) % 101) * 0.05f;
            }
        }
        final float[] query = Arrays.copyOf(vectors, d);
        byte[] ivfFlatBytes = buildFixture("ivf_flat", "l2", vectors, ids, n, d);
        byte[] diskAnnBytes = buildFixture("diskann", "l2", vectors, ids, n, d);

        try (VectorIndexMemoryPool pool = new VectorIndexMemoryPool(16L * 1024 * 1024)) {
            check(pool.maxBytes() == 16L * 1024 * 1024, "pool maxBytes");
            check(pool.allocatedBytes() == 0L, "initial pool allocatedBytes == 0");

            VectorIndexConcurrentSearcher flatSearcher;
            long flatRetained;
            try (VectorIndexReader flatReader =
                    new VectorIndexReader(
                            new ByteArraySeekableInputStream(ivfFlatBytes),
                            8L * 1024 * 1024,
                            pool)) {
                check(flatReader.preload(), "IVF-FLAT preload succeeds within pool budget");
                flatRetained = flatReader.allocatedBytes();
                check(flatRetained > 0L, "IVF-FLAT preload allocated host bytes");
                check(pool.allocatedBytes() == flatRetained, "pool tracks IVF-FLAT preload bytes");
                flatSearcher = flatReader.concurrentSearcher();
            }
            check(
                    flatSearcher.allocatedBytes() == flatRetained,
                    "searcher retains preloaded bytes after reader closes");

            VectorIndexConcurrentSearcher diskAnnSearcher;
            try (VectorIndexReader diskAnnReader =
                    new VectorIndexReader(
                            new ByteArraySeekableInputStream(diskAnnBytes),
                            8L * 1024 * 1024,
                            pool)) {
                check(!diskAnnReader.preload(), "DiskANN preload returns false");
                diskAnnReader.optimizeForSearch();
                check(diskAnnReader.allocatedBytes() > 0L, "DiskANN allocates resident buffers");
                check(
                        pool.allocatedBytes() == flatRetained + diskAnnReader.allocatedBytes(),
                        "shared pool sums retained bytes across multiple indexes");
                diskAnnSearcher = diskAnnReader.concurrentSearcher();
            }

            VectorSearchResult r1 = flatSearcher.search(query, VectorSearchParams.ivf(5, 4));
            VectorSearchResult r2 = diskAnnSearcher.search(query, VectorSearchParams.diskAnn(5, 64));
            check(r1.ids()[0] == 1L, "preloaded IVF-FLAT top-1 match");
            check(r2.ids()[0] == 1L, "pooled DiskANN top-1 match");

            flatSearcher.close();
            check(
                    pool.allocatedBytes() == diskAnnSearcher.allocatedBytes(),
                    "closing first searcher releases its share in pool");
            diskAnnSearcher.close();
            check(pool.allocatedBytes() == 0L, "closing all searchers returns pool bytes to 0");
        }

        // Tiny pool denies optional IVF preload while keeping streaming search functional.
        try (VectorIndexMemoryPool tinyPool = new VectorIndexMemoryPool(512L);
                VectorIndexReader reader =
                        new VectorIndexReader(
                                new ByteArraySeekableInputStream(ivfFlatBytes),
                                8L * 1024 * 1024,
                                tinyPool)) {
            check(!reader.preload(), "tiny pool rejects optional IVF preload image");
            try (VectorIndexConcurrentSearcher searcher = reader.concurrentSearcher()) {
                VectorSearchResult result = searcher.search(query, VectorSearchParams.ivf(3, 4));
                check(result.ids()[0] == 1L, "streaming fallback still produces exact result");
            }
            check(tinyPool.allocatedBytes() == 0L, "denied preload leaves 0 leaked pool bytes");
        }
    }

    private static void testConcurrentLeaseEvictionSafety() {
        final int n = 128;
        final int d = 8;
        final float[] vectors = new float[n * d];
        final long[] ids = new long[n];
        for (int i = 0; i < n; i++) {
            ids[i] = i + 10L;
            for (int j = 0; j < d; j++) {
                vectors[i * d + j] = (i / 16) * 20.0f + j * 0.1f + (i % 16) * 0.01f;
            }
        }
        final float[] query = Arrays.copyOf(vectors, d);
        final float[] batchQueries = Arrays.copyOf(vectors, 2 * d);

        Map<String, String> routerOpts = new HashMap<String, String>();
        routerOpts.put("index.type", "ivf_flat");
        routerOpts.put("dimension", Integer.toString(d));
        routerOpts.put("nlist", "8");
        routerOpts.put("metric", "l2");
        final byte[] routerPayload;
        try (VectorIndexTraining coarse = VectorIndexTrainer.train(routerOpts, vectors, n);
                CentroidRouter initialRouter = CentroidRouter.fromTraining(coarse)) {
            check(initialRouter.dimension() == d, "router dimension");
            check(initialRouter.nlist() == 8, "router nlist");
            check(
                    initialRouter.retainedBytes() == (long) d * 8 * Float.BYTES,
                    "router retainedBytes");
            routerPayload = initialRouter.serialize();
        }

        final byte[] shardBytes = buildFixture("diskann", "l2", vectors, ids, n, d);
        final VectorIndexMemoryPool pool = new VectorIndexMemoryPool(64L * 1024 * 1024);
        final AtomicReference<VectorIndexConcurrentSearcher> activeSearcher =
                new AtomicReference<VectorIndexConcurrentSearcher>(
                        openPooledSearcher(shardBytes, pool));
        final AtomicReference<CentroidRouter> activeRouter =
                new AtomicReference<CentroidRouter>(CentroidRouter.deserialize(routerPayload));
        final AtomicBoolean stop = new AtomicBoolean(false);

        ExecutorService workers = Executors.newFixedThreadPool(9);
        try {
            List<Future<Void>> tasks = new ArrayList<Future<Void>>();
            // Eviction simulator thread continuously rotating and closing active handles.
            tasks.add(
                    workers.submit(
                            new Callable<Void>() {
                                @Override
                                public Void call() throws Exception {
                                    for (int round = 0; round < 30; round++) {
                                        VectorIndexConcurrentSearcher nextSearcher =
                                                openPooledSearcher(shardBytes, pool);
                                        VectorIndexConcurrentSearcher evictedSearcher =
                                                activeSearcher.getAndSet(nextSearcher);
                                        evictedSearcher.close();

                                        CentroidRouter nextRouter =
                                                CentroidRouter.deserialize(routerPayload);
                                        CentroidRouter evictedRouter =
                                                activeRouter.getAndSet(nextRouter);
                                        evictedRouter.close();
                                        Thread.sleep(2L);
                                    }
                                    stop.set(true);
                                    return null;
                                }
                            }));

            final VectorSearchParams params = VectorSearchParams.diskAnn(4, 64);
            for (int t = 0; t < 8; t++) {
                tasks.add(
                        workers.submit(
                                new Callable<Void>() {
                                    @Override
                                    public Void call() {
                                        int completed = 0;
                                        while (!stop.get() || completed < 20) {
                                            CentroidRouter routerCandidate = activeRouter.get();
                                            try (CentroidRouter.Lease routerLease =
                                                    routerCandidate.tryAcquireLease()) {
                                                if (routerLease != null) {
                                                    int[] probes =
                                                            routerLease.findNearestCentroids(
                                                                    query, 3);
                                                    check(
                                                            probes.length == 3,
                                                            "router lease nearest centroids");
                                                    int assigned =
                                                            routerLease.assignCentroid(query);
                                                    check(
                                                            probes[0] == assigned,
                                                            "router lease consistency");
                                                }
                                            }

                                            VectorIndexConcurrentSearcher candidate =
                                                    activeSearcher.get();
                                            try (VectorIndexConcurrentSearcher.Lease lease =
                                                    candidate.tryAcquireLease()) {
                                                if (lease != null) {
                                                    VectorSearchResult res =
                                                            lease.search(query, params);
                                                    check(
                                                            res.ids()[0] == 10L,
                                                            "eviction-safe single search");
                                                    VectorSearchBatchResult batchRes =
                                                            lease.searchBatch(
                                                                    batchQueries, 2, params);
                                                    check(
                                                            batchRes.idsForQuery(0)[0] == 10L,
                                                            "eviction-safe batch search");
                                                    completed++;
                                                }
                                            }
                                        }
                                        return null;
                                    }
                                }));
            }

            for (Future<Void> task : tasks) {
                task.get();
            }
        } catch (Exception e) {
            throw new RuntimeException("Concurrent lease eviction stress test failed", e);
        } finally {
            workers.shutdownNow();
            VectorIndexConcurrentSearcher tailSearcher = activeSearcher.getAndSet(null);
            if (tailSearcher != null) {
                tailSearcher.close();
            }
            CentroidRouter tailRouter = activeRouter.getAndSet(null);
            if (tailRouter != null) {
                tailRouter.close();
            }
        }

        try {
            check(
                    pool.allocatedBytes() == 0L,
                    "all native allocations released after concurrent eviction stress: got "
                            + pool.allocatedBytes());
        } finally {
            pool.close();
        }
    }

    private static void testConcurrentCloseOnSharedLease() {
        final int n = 128;
        final int d = 8;
        final float[] vectors = new float[n * d];
        final long[] ids = new long[n];
        for (int i = 0; i < n; i++) {
            ids[i] = i + 10L;
            for (int j = 0; j < d; j++) {
                vectors[i * d + j] = (i / 16) * 20.0f + j * 0.1f + (i % 16) * 0.01f;
            }
        }
        final float[] query = Arrays.copyOf(vectors, d);
        final float[] batchQueries = Arrays.copyOf(vectors, 2 * d);

        Map<String, String> routerOpts = new HashMap<String, String>();
        routerOpts.put("index.type", "ivf_flat");
        routerOpts.put("dimension", Integer.toString(d));
        routerOpts.put("nlist", "8");
        routerOpts.put("metric", "l2");
        final byte[] routerPayload;
        try (VectorIndexTraining coarse = VectorIndexTrainer.train(routerOpts, vectors, n);
                CentroidRouter initialRouter = CentroidRouter.fromTraining(coarse)) {
            routerPayload = initialRouter.serialize();
        }

        final byte[] shardBytes = buildFixture("diskann", "l2", vectors, ids, n, d);
        final VectorIndexMemoryPool pool = new VectorIndexMemoryPool(64L * 1024 * 1024);
        final VectorSearchParams params = VectorSearchParams.diskAnn(4, 64);
        ExecutorService workers = Executors.newFixedThreadPool(7);
        try {
            for (int round = 0; round < 20; round++) {
                VectorIndexConcurrentSearcher searcher = openPooledSearcher(shardBytes, pool);
                final VectorIndexConcurrentSearcher.Lease sharedSearcherLease =
                        searcher.tryAcquireLease();
                check(sharedSearcherLease != null, "shared searcher lease acquired");
                searcher.close();

                CentroidRouter router = CentroidRouter.deserialize(routerPayload);
                final CentroidRouter.Lease sharedRouterLease = router.tryAcquireLease();
                check(sharedRouterLease != null, "shared router lease acquired");
                router.close();

                final java.util.concurrent.CountDownLatch startGate =
                        new java.util.concurrent.CountDownLatch(1);
                List<Future<Void>> futures = new ArrayList<Future<Void>>();
                for (int t = 0; t < 6; t++) {
                    final int workerId = t;
                    futures.add(
                            workers.submit(
                                    new Callable<Void>() {
                                        @Override
                                        public Void call() throws Exception {
                                            startGate.await();
                                            for (int i = 0; i < 32; i++) {
                                                try {
                                                    if ((i & 1) == 0) {
                                                        int[] probes =
                                                                sharedRouterLease
                                                                        .findNearestCentroids(
                                                                                query, 3);
                                                        check(
                                                                probes.length == 3,
                                                                "shared router lease probes");
                                                    } else {
                                                        int assigned =
                                                                sharedRouterLease.assignCentroid(
                                                                        query);
                                                        check(
                                                                assigned >= 0 && assigned < 8,
                                                                "shared router lease assign");
                                                    }
                                                } catch (IllegalStateException closedExpected) {
                                                    check(
                                                            sharedRouterLease.isClosed(),
                                                            "router lease reported closed");
                                                }

                                                try {
                                                    if (((workerId + i) & 1) == 0) {
                                                        VectorSearchResult res =
                                                                sharedSearcherLease.search(
                                                                        query, params);
                                                        check(
                                                                res.ids()[0] == 10L,
                                                                "shared searcher lease search");
                                                    } else {
                                                        VectorSearchBatchResult batch =
                                                                sharedSearcherLease.searchBatch(
                                                                        batchQueries, 2, params);
                                                        check(
                                                                batch.idsForQuery(0)[0] == 10L,
                                                                "shared searcher lease batch");
                                                    }
                                                } catch (IllegalStateException closedExpected) {
                                                    check(
                                                            sharedSearcherLease.isClosed(),
                                                            "searcher lease reported closed");
                                                }
                                            }
                                            return null;
                                        }
                                    }));
                }

                futures.add(
                        workers.submit(
                                new Callable<Void>() {
                                    @Override
                                    public Void call() throws Exception {
                                        startGate.await();
                                        Thread.yield();
                                        sharedRouterLease.close();
                                        sharedSearcherLease.close();
                                        return null;
                                    }
                                }));

                startGate.countDown();
                for (Future<Void> future : futures) {
                    future.get();
                }
                check(sharedRouterLease.isClosed(), "shared router lease closed after round");
                check(sharedSearcherLease.isClosed(), "shared searcher lease closed after round");
                check(
                        pool.allocatedBytes() == 0L,
                        "pool bytes returned to 0 after shared lease round " + round);
            }
        } catch (Exception e) {
            throw new RuntimeException("Concurrent close on shared lease test failed", e);
        } finally {
            workers.shutdownNow();
            pool.close();
        }
    }

    private static VectorIndexConcurrentSearcher openPooledSearcher(
            byte[] indexBytes, VectorIndexMemoryPool pool) {
        try (VectorIndexReader reader =
                new VectorIndexReader(
                        new ByteArraySeekableInputStream(indexBytes), 2L * 1024 * 1024, pool)) {
            reader.optimizeForSearch();
            return reader.concurrentSearcher();
        }
    }

    private static byte[] buildFixture(
            String kind, String metric, float[] vectors, long[] ids, int n, int d) {
        Map<String, String> options = new HashMap<String, String>();
        options.put("index.type", kind);
        options.put("dimension", Integer.toString(d));
        options.put("metric", metric);
        if (!"diskann".equals(kind)) {
            options.put("nlist", "4");
        }
        if ("ivf_pq".equals(kind) || "diskann".equals(kind)) {
            options.put("pq.m", "4");
            if ("diskann".equals(kind)) {
                options.put("pq.bits", "4");
            }
        }
        ByteArrayPositionOutputStream output = new ByteArrayPositionOutputStream();
        try (VectorIndexTraining training = VectorIndexTrainer.train(options, vectors, n);
                VectorIndexWriter writer = new VectorIndexWriter(training)) {
            writer.addVectors(ids, vectors, n);
            writer.writeIndex(output);
        }
        return output.toByteArray();
    }

    private static byte[] roaringTreemapLow16(int high32, int[] sortedLow16) {
        int count = sortedLow16.length;
        ByteBuffer buf = ByteBuffer.allocate(8 + 4 + 16 + 2 * count).order(ByteOrder.LITTLE_ENDIAN);
        buf.putLong(1L);
        buf.putInt(high32);
        buf.putInt(12346); // SERIAL_COOKIE_NO_RUNCONTAINER
        buf.putInt(1); // 1 container
        buf.putShort((short) 0); // container key 0
        buf.putShort((short) (count - 1));
        buf.putInt(16); // offset to container values
        for (int v : sortedLow16) {
            buf.putShort((short) v);
        }
        return buf.array();
    }

    private static void assertSingleEquals(
            VectorSearchResult expected, VectorSearchResult actual, String kind, String metric) {
        if (!Arrays.equals(expected.ids(), actual.ids())) {
            throw new AssertionError(
                    kind
                            + "/"
                            + metric
                            + " single IDs mismatch: expected "
                            + Arrays.toString(expected.ids())
                            + " got "
                            + Arrays.toString(actual.ids()));
        }
        assertDistancesClose(expected.distances(), actual.distances(), kind, metric);
    }

    private static void assertBatchEquals(
            VectorSearchBatchResult expected,
            VectorSearchBatchResult actual,
            String kind,
            String metric) {
        check(
                expected.queryCount() == actual.queryCount() && expected.topK() == actual.topK(),
                "batch shape matches");
        if (!Arrays.equals(expected.ids(), actual.ids())) {
            throw new AssertionError(
                    kind
                            + "/"
                            + metric
                            + " batch IDs mismatch: expected "
                            + Arrays.toString(expected.ids())
                            + " got "
                            + Arrays.toString(actual.ids()));
        }
        assertDistancesClose(expected.distances(), actual.distances(), kind, metric);
    }

    private static void assertDistancesClose(
            float[] expected, float[] actual, String kind, String metric) {
        check(expected.length == actual.length, "distance length matches");
        for (int i = 0; i < expected.length; i++) {
            float a = actual[i];
            float b = expected[i];
            if (Math.abs(a - b) > 1e-5f * (1.0f + Math.abs(b))) {
                throw new AssertionError(
                        kind + "/" + metric + " score " + a + " differs from " + b);
            }
        }
    }

    private static void check(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
