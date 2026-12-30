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
#include "kv_offset_map.h"
#include <utility>
#include "key_resolver.h"
#include "parser_common.h"

namespace kv {

namespace {

Status BuildOffsetMaps(const std::vector<NamespaceSlicePlan>& plans,
                       std::unordered_map<std::uint32_t, NamespaceOffsetMap>& offsetMapsByGnsid)
{
    if (plans.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "slice plan list cannot be empty");
    }

    std::unordered_map<std::uint32_t, NamespaceOffsetMap> built;
    built.reserve(plans.size());

    std::vector<std::uint32_t> offsets;
    for (const auto& plan : plans) {
        NamespaceOffsetMap entryMap;
        entryMap.namespaceName = plan.namespaceName;
        const auto gnsid = HashNamespace(plan.namespaceName);

        if (const auto dup = built.find(gnsid); dup != built.end()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "gnsid collision or duplicate namespace: '" + plan.namespaceName +
                                     "' vs '" + dup->second.namespaceName + "'");
        }

        auto status = ComputeNamespaceSize(plan, entryMap.valueSizeBytes, &offsets);
        if (!status.ok()) { return status; }
        entryMap.offsetMap.reserve(offsets.size());
        std::uint32_t rawOffset = 0;
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            const auto length = static_cast<std::uint32_t>(plan.sliceLengths[i]);
            entryMap.offsetMap.emplace(rawOffset, OffsetMapEntry{offsets[i], length});
            rawOffset += length;
        }

        entryMap.logicalSizeBytes = rawOffset;
        built.emplace(gnsid, std::move(entryMap));
    }

    offsetMapsByGnsid = std::move(built);
    return Status::OK();
}

}  // namespace

Status ComputeKvOffsetMaps(InferenceEngine engine, const KvModelConfig& modelConfig,
                           const ModelGeometrySpec& spec,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& offsetMapsByGnsid)
{
    std::vector<NamespaceSlicePlan> plans;
    auto status = ComputeModelLayout(engine, modelConfig, spec, plans);
    if (!status.ok()) { return status; }
    return BuildOffsetMaps(plans, offsetMapsByGnsid);
}

Status InitModelLayout(const KvClientConfig& config,
                       std::unordered_map<std::uint32_t, std::size_t>& valueSizesByGnsid,
                       std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outOffsetMaps,
                       NamespaceRemapper& remapper)
{
    valueSizesByGnsid.clear();
    outOffsetMaps.clear();
    if (!config.enableOffsetMapping) {
        remapper.remapBySourceGnsid.clear();
        for (const auto& [namespaceName, bytes] : config.namespaceValueSizes) {
            auto [it, inserted] = valueSizesByGnsid.emplace(HashNamespace(namespaceName), bytes);
            if (!inserted && it->second != bytes) {
                return Status::Error(
                    StatusCode::INVALID_ARGUMENT,
                    "namespace hash collision with conflicting sizes: " + namespaceName);
            }
        }
        return Status::OK();
    }

    KvModelConfig model;
    const auto engine = config.keyResolution.engine;
    auto status = BuildModelConfigFromAttrs(config.attrs, engine, model);
    if (!status.ok()) { return status; }
    const ModelGeometrySpec* spec = nullptr;
    status = ResolveModelSpec(engine, model, spec);
    if (!status.ok()) { return status; }

    status = BuildSwaNamespaceRemaps(engine, model, *spec, remapper);
    if (!status.ok()) { return status; }
    status = ComputeKvOffsetMaps(engine, model, *spec, outOffsetMaps);
    if (!status.ok()) { return status; }
    for (const auto& [gnsid, nsMap] : outOffsetMaps) {
        valueSizesByGnsid.emplace(gnsid, nsMap.logicalSizeBytes);
    }
    // Query reports the source group size before remapping to the shared object.
    for (const auto& [gnsid, source] : remapper.remapBySourceGnsid) {
        if (!valueSizesByGnsid.emplace(gnsid, source.sourceValueSize).second) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "source namespace collides with target gnsid=" + std::to_string(gnsid));
        }
    }
    return Status::OK();
}

Status OffsetMapAligner::AlignEntry(std::uint32_t gnsid, std::uint32_t& offset,
                                    std::uint64_t length)
{
    if (offsetMaps.empty()) { return Status::OK(); }
    if (gnsid != lastGnsid) {
        const auto nsIt = offsetMaps.find(gnsid);
        if (nsIt == offsetMaps.end()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "offset map not configured for gnsid=" + std::to_string(gnsid));
        }
        lastGnsid = gnsid;
        activeMap = &nsIt->second;
    }

    const auto offIt = activeMap->offsetMap.find(offset);
    if (offIt == activeMap->offsetMap.end()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "raw offset not found in offset map: offset=" +
                                 std::to_string(offset) + " gnsid=" + std::to_string(gnsid));
    }
    if (length != offIt->second.expectedLength) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "slice length mismatch with offset map: length=" + std::to_string(length) +
                " expected=" + std::to_string(offIt->second.expectedLength));
    }
    offset = offIt->second.asuOffset;
    return Status::OK();
}

}  // namespace kv
