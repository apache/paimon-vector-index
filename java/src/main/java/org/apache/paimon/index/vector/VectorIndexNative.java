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

final class VectorIndexNative {

    static {
        NativeLibraryLoader.load();
    }

    private VectorIndexNative() {}

    static native int rangeResultApiVersion();

    static void requireRangeResultApi() {
        final int version;
        try {
            version = rangeResultApiVersion();
        } catch (UnsatisfiedLinkError error) {
            throw new UnsupportedOperationException(
                    "Range search requires native result API 1; rebuild or upgrade the JNI library",
                    error);
        }
        if (version != 1) {
            throw new UnsupportedOperationException(
                    "Range search requires native result API 1, got " + version
                            + "; rebuild or upgrade the JNI library");
        }
    }

    static native long createTrainer(String[] optionKeys, String[] optionValues);

    static native long[] trainerPlanTrainingSample(long ptr, long vectorCount);

    static native int trainerDimension(long ptr);

    static native void trainerAddTrainingVectors(long ptr, float[] data, int n);

    static native long trainerFinishTraining(long ptr);

    static native void freeTrainer(long ptr);

    static native long createWriter(long trainingPtr);

    static native byte[] serializeRouter(long ptr);

    static native int maxRouterBytes();

    static native long deserializeRouter(byte[] payload);

    static native int routerDimension(long ptr);

    static native int routerNlist(long ptr);

    static native long routerFromTraining(long ptr);

    static native void freeRouter(long ptr);

    static native int assignCentroid(long ptr, float[] vector);

    static native int[] findNearestCentroids(long ptr, float[] query, int nprobe);

    static native int writerDimension(long ptr);

    static native void addVectors(long ptr, long[] ids, float[] data, int n);

    static native void writeIndex(long ptr, Object streamOutput);

    static native void freeWriter(long ptr);

    static native void freeTraining(long ptr);

    static native long openReader(Object streamInput);

    static native long openReaderWithOptions(Object streamInput, long memoryBudgetBytes);

    static native VectorIndexMetadata metadata(long ptr);

    static native void optimizeForSearch(long ptr);

    static native void warmupQueries(long ptr, float[] queries, int queryCount, int lSearch);

    static native int calibrateSearchWidth(long ptr, float[] queries, int queryCount, int topK);

    static native VectorIndexReadPlan readPlan(long ptr);

    static native long[] searchStats(long ptr);

    static native VectorSearchResult search(long ptr, float[] query, VectorSearchParams params);

    static native VectorSearchResult searchWithRoaringFilter(
            long ptr, float[] query, VectorSearchParams params, byte[] roaringFilter);

    static native VectorSearchBatchResult searchBatch(
            long ptr, float[] queries, int queryCount, VectorSearchParams params);

    static native VectorSearchBatchResult searchBatchWithRoaringFilter(
            long ptr,
            float[] queries,
            int queryCount,
            VectorSearchParams params,
            byte[] roaringFilter);

    static native void freeReader(long ptr);

    static native long createMemoryPool(long maxBytes);

    static native long memoryPoolAllocatedBytes(long ptr);

    static native void freeMemoryPool(long ptr);

    static native void readerSetMemoryPool(long readerPtr, long poolPtr);

    static native long readerAllocatedBytes(long readerPtr);

    static native boolean readerPreload(long readerPtr);

    static native long createConcurrentSearcher(long readerPtr);

    static native VectorIndexMetadata concurrentSearcherMetadata(long ptr);

    static native long concurrentSearcherAllocatedBytes(long ptr);

    static native VectorSearchResult concurrentSearcherSearch(
            long ptr, float[] query, VectorSearchParams params);

    static native VectorSearchResult concurrentSearcherSearchWithRoaringFilter(
            long ptr, float[] query, VectorSearchParams params, byte[] roaringFilter);

    static native VectorSearchBatchResult concurrentSearcherSearchBatch(
            long ptr, float[] queries, int queryCount, VectorSearchParams params);

    static native VectorSearchBatchResult concurrentSearcherSearchBatchWithRoaringFilter(
            long ptr,
            float[] queries,
            int queryCount,
            VectorSearchParams params,
            byte[] roaringFilter);

    static native void freeConcurrentSearcher(long ptr);

    static native VectorDistanceBand distanceBandFromEndpoints(
            String metric, Double lower, int lowerOperator, Double upper, int upperOperator);

    static VectorDistanceBand minScoreBand(String metric, double minScore) {
        try {
            return distanceBandFromMinScore(metric, minScore);
        } catch (UnsatisfiedLinkError error) {
            throw new UnsupportedOperationException(
                    "Minimum-score range search requires an upgraded JNI library", error);
        }
    }

    private static native VectorDistanceBand distanceBandFromMinScore(String metric, double minScore);

    static native boolean supportsDiskAnnRangeSearch(long ptr);

    static native void rangeSearchBatchConsume(long ptr, float[] queries, int queryCount,
            VectorRangeSearchParams params, int batchSize, byte[] filter, VectorIndexReader.RangeConsumer consumer);

    static native VectorRangeSearchResult diskAnnRangeSearch(long ptr, float[] queries, DiskAnnRangeSearchParams params);

    static native VectorRangeSearchResult diskAnnRangeSearchWithRoaringFilter(long ptr, float[] queries, DiskAnnRangeSearchParams params, byte[] roaringFilter);

    static native VectorRangeSearchResult diskAnnRangeSearchBatch(long ptr, float[] queries, int queryCount, DiskAnnRangeSearchParams params);

    static native VectorRangeSearchResult diskAnnRangeSearchBatchWithRoaringFilter(long ptr, float[] queries, int queryCount, DiskAnnRangeSearchParams params, byte[] roaringFilter);
    static native boolean supportsRangeSearch(long ptr);

    static native VectorRangeSearchResult rangeSearch(
            long ptr, float[] query, VectorRangeSearchParams params);

    static native VectorRangeSearchResult rangeSearchWithRoaringFilter(
            long ptr, float[] query, VectorRangeSearchParams params, byte[] roaringFilter);

    static native VectorRangeSearchResult rangeSearchBatch(
            long ptr, float[] queries, int queryCount, VectorRangeSearchParams params);

    static native VectorRangeSearchResult rangeSearchBatchWithRoaringFilter(
            long ptr,
            float[] queries,
            int queryCount,
            VectorRangeSearchParams params,
            byte[] roaringFilter);
}
