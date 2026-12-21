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

final class NativeCallbackContext {
    private final ThreadLocal<Integer> depth = new ThreadLocal<Integer>();

    void enter() {
        Integer currentDepth = depth.get();
        depth.set(currentDepth == null ? 1 : currentDepth + 1);
    }

    void exit() {
        Integer currentDepth = depth.get();
        if (currentDepth == null) {
            throw new IllegalStateException("input callback scope is not active");
        }
        if (currentDepth == 1) {
            depth.remove();
        } else {
            depth.set(currentDepth - 1);
        }
    }

    boolean isActiveOnCurrentThread() {
        Integer currentDepth = depth.get();
        return currentDepth != null && currentDepth > 0;
    }
}
