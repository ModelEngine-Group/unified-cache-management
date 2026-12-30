/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include "key_resolver.h"
#include "kv_types.h"
#include "model_layout.h"

namespace kv {

struct OffsetMapEntry {
    std::uint32_t asuOffset{0};
    std::uint32_t expectedLength{0};
};

// Maps each unpadded slice offset to its ASU byte offset and expected length.
struct NamespaceOffsetMap {
    std::string namespaceName;
    std::size_t valueSizeBytes{0};    // ASU object size including alignment padding.
    std::size_t logicalSizeBytes{0};  // Sum of the original slice lengths.
    // Identity maps still need entries to validate slice boundaries and lengths.
    std::unordered_map<std::uint32_t, OffsetMapEntry> offsetMap;
};

// Builds one offset map per namespace, keyed by GNSID.
Status ComputeKvOffsetMaps(
    InferenceEngine engine, const KvModelConfig& modelConfig, const ModelGeometrySpec& spec,
    std::unordered_map<std::uint32_t, NamespaceOffsetMap>& offsetMapsByGnsid);

Status InitModelLayout(const KvClientConfig& config,
                       std::unordered_map<std::uint32_t, std::size_t>& valueSizesByGnsid,
                       std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outOffsetMaps,
                       NamespaceRemapper& remapper);

// Caches the last namespace lookup for consecutive entries in the same batch.
struct OffsetMapAligner {
    const std::unordered_map<std::uint32_t, NamespaceOffsetMap>& offsetMaps;
    std::int64_t lastGnsid{-1};
    const NamespaceOffsetMap* activeMap{nullptr};

    Status AlignEntry(std::uint32_t gnsid, std::uint32_t& offset, std::uint64_t length);
};

}  // namespace kv
