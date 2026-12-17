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
#include "model_layout.h"
#include <algorithm>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include "key_resolver.h"
#include "model_spec.h"
namespace kv {
namespace {

constexpr std::size_t kSglangWarmupObjectBytes = 4096U;
constexpr std::uint64_t kMaxProtocolOffset = std::numeric_limits<std::uint32_t>::max();

std::uint64_t AlignUp(std::uint64_t value, std::uint32_t alignment)
{
    if (alignment <= 1) { return value; }
    const std::uint64_t rem = value % alignment;
    return rem == 0 ? value : value + (static_cast<std::uint64_t>(alignment) - rem);
}

struct LayerRange {
    std::uint32_t start{0};
    std::uint32_t end{0};  // exclusive
};

std::vector<LayerRange> SplitLayersByPp(std::uint32_t totalLayers,
                                        const std::vector<std::uint32_t>& ppLayerCounts)
{
    if (ppLayerCounts.empty()) {
        return {
            {0, totalLayers}
        };
    }
    std::vector<LayerRange> ranges;
    ranges.reserve(ppLayerCounts.size());
    std::uint32_t cursor = 0;
    for (const auto count : ppLayerCounts) {
        ranges.push_back({cursor, cursor + count});
        cursor += count;
    }
    return ranges;
}

void AppendTransferSlices(std::uint64_t bytes, std::uint64_t limit,
                          std::vector<std::uint64_t>& outSlices)
{
    while (limit != 0 && bytes > limit) {
        outSlices.push_back(limit);
        bytes -= limit;
    }
    outSlices.push_back(bytes);
}

// BF16/FP16 store NoPE and RoPE separately. Quantized formats use one fused tensor.
void ComputeVllmDsaMainKvBytesPerToken(const DsaGeometrySpec& geom, CacheDtype dtype,
                                       std::vector<std::uint64_t>& sliceBytesPerToken)
{
    if (dtype == CacheDtype::C8 || dtype == CacheDtype::INT8 || dtype == CacheDtype::FP8) {
        const std::uint64_t scaleGroups = geom.kvLoraRank / 128;
        // Single fused tensor: NoPE (1 B) + RoPE (BF16, 2 B) + per-128-dim FP32 scale (4 B).
        sliceBytesPerToken = {static_cast<std::uint64_t>(geom.kvLoraRank) +
                              static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL +
                              scaleGroups * 4ULL};
        return;
    }
    if (dtype == CacheDtype::TURBOQUANT_4BIT_NC) {
        // Single fused tensor (attention/utils.py::get_tq_fused_slot_bytes):
        // kv_lora_rank / 2 + qk_rope_head_dim * 2 + 2 = 386 B/token for 512/64.
        sliceBytesPerToken = {static_cast<std::uint64_t>(geom.kvLoraRank / 2U) +
                              static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL + 2ULL};
        return;
    }
    sliceBytesPerToken = {static_cast<std::uint64_t>(geom.kvLoraRank) * 2ULL,
                          static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL};
}

void ComputeVllmDsaIndexerBytesPerToken(const DsaGeometrySpec& geom, CacheDtype dtype,
                                        std::uint64_t& outKBytes, std::uint64_t& outScaleBytes)
{
    if (dtype == CacheDtype::INT8 || dtype == CacheDtype::FP8) {
        outKBytes = geom.indexHeadDim;
        // INT8 uses an FP16 scale and FP8 uses an FP32 scale.
        outScaleBytes = dtype == CacheDtype::INT8 ? 2ULL : 4ULL;
    } else if (dtype == CacheDtype::MXFP4) {
        outKBytes = geom.indexHeadDim / 2U;
        outScaleBytes = geom.indexHeadDim / 32U;
    } else {
        // An unspecified indexer inherits the 16-bit main cache format.
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim) * 2ULL;
        outScaleBytes = 0;
    }
}

std::uint64_t ComputeSglangDsaMainKvBytesPerToken(const DsaGeometrySpec& geom, CacheDtype dtype,
                                                  SglangAttentionBackend backend)
{
    const auto rank = static_cast<std::uint64_t>(geom.kvLoraRank);
    if (dtype == CacheDtype::BF16 || dtype == CacheDtype::FP16) {
        return (rank + geom.qkRopeHeadDim) * 2ULL;
    }
    // TRTLLM and TileLang use raw FP8. Other backends store BF16 RoPE and FP32 scales.
    if (backend == SglangAttentionBackend::TRTLLM || backend == SglangAttentionBackend::TILELANG) {
        return rank + geom.qkRopeHeadDim;
    }
    return rank + geom.qkRopeHeadDim * 2ULL + (rank / 128U) * 4ULL;
}

std::unordered_set<std::uint32_t> BuildActiveIndexerLayerSet(std::uint32_t numHiddenLayers,
                                                             const VllmEngineSpec& vllmSpec)
{
    std::unordered_set<std::uint32_t> active;
    if (!vllmSpec.indexerLayerIndices.empty()) {
        active.reserve(vllmSpec.indexerLayerIndices.size());
        for (const std::uint32_t layer : vllmSpec.indexerLayerIndices) { active.insert(layer); }
        return active;
    }
    active.reserve(numHiddenLayers);
    for (std::uint32_t layer = 0; layer < numHiddenLayers; ++layer) { active.insert(layer); }
    return active;
}

std::string GetVllmDsaNamespace(const KvModelConfig& cfg, std::uint32_t ppRank)
{
    if (!cfg.useLayerwise) { return FormatNamespaceName(cfg.baseKvns, "group0", ppRank); }
    if (cfg.ppSize == 1) { return cfg.baseKvns; }
    return FormatNamespaceName(cfg.baseKvns, "", ppRank);
}

void ExpandVllmDsa(const ModelGeometrySpec& spec, const DsaGeometrySpec& geom,
                   const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    std::vector<std::uint64_t> mainKvBytesPerToken;
    ComputeVllmDsaMainKvBytesPerToken(geom, cfg.kvCacheDtype, mainKvBytesPerToken);
    std::uint64_t idxKPerTok = 0;
    std::uint64_t idxScalePerTok = 0;
    ComputeVllmDsaIndexerBytesPerToken(geom, cfg.indexerKvDtype, idxKPerTok, idxScalePerTok);

    const auto ranges = SplitLayersByPp(spec.numHiddenLayers, cfg.ppLayerCounts);

    const auto activeIndexerLayers = BuildActiveIndexerLayerSet(spec.numHiddenLayers, spec.vllm);
    const std::uint64_t idxKSliceBytes = idxKPerTok * cfg.blockSize;
    const std::uint64_t idxScaleSliceBytes = idxScalePerTok * cfg.blockSize;
    const std::uint64_t maxBytes = cfg.vllm.layerwiseMaxTransferBytes;

    // Ascend SFA allocates each component separately, including for multi-page blocks.
    auto appendLayerSlices = [&](bool hasIndexer, std::vector<std::uint64_t>& outSlices) {
        for (const auto bytesPerToken : mainKvBytesPerToken) {
            AppendTransferSlices(bytesPerToken * cfg.blockSize, maxBytes, outSlices);
        }
        if (hasIndexer) {
            AppendTransferSlices(idxKSliceBytes, maxBytes, outSlices);
            if (idxScaleSliceBytes > 0) {
                AppendTransferSlices(idxScaleSliceBytes, maxBytes, outSlices);
            }
        }
    };

    outPlans.reserve(cfg.ppSize);
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        NamespaceSlicePlan plan;
        plan.namespaceName = GetVllmDsaNamespace(cfg, ppRank);

        const LayerRange range = ranges[ppRank];
        for (std::uint32_t layer = range.start; layer < range.end; ++layer) {
            const bool hasIndexer = activeIndexerLayers.find(layer) != activeIndexerLayers.end();
            appendLayerSlices(hasIndexer, plan.sliceLengths);
        }
        // MTP/draft layers reside on the last PP stage and always include an active indexer
        // (patch_deepseek_v2.py::_should_skip_indexer_init returns False for MTP layers).
        if (ppRank + 1 == cfg.ppSize) {
            for (std::uint32_t mtp = 0; mtp < cfg.mtpLayers; ++mtp) {
                appendLayerSlices(/*hasIndexer=*/true, plan.sliceLengths);
            }
        }
        outPlans.emplace_back(std::move(plan));
    }
}

void ExpandSglangDsa(const ModelGeometrySpec& spec, const DsaGeometrySpec& geom,
                     const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    const auto backend = cfg.sglang.attentionBackend;
    const auto mainPerTok = ComputeSglangDsaMainKvBytesPerToken(geom, cfg.kvCacheDtype, backend);
    const auto draft = cfg.sglang.draftKvDtype;
    const auto draftMainPerTok = draft == CacheDtype::UNSPECIFIED
                                     ? mainPerTok
                                     : ComputeSglangDsaMainKvBytesPerToken(geom, draft, backend);
    // IndexKeyCache stores one FP32 scale per 128 FP8 values.
    const auto idxPerTok = geom.indexHeadDim + (geom.indexHeadDim / 128U) * 4ULL;

    const auto ranges = SplitLayersByPp(spec.numHiddenLayers, cfg.ppLayerCounts);

    const std::uint64_t mainSliceBytes = mainPerTok * cfg.blockSize;
    const std::uint64_t draftMainSliceBytes = draftMainPerTok * cfg.blockSize;
    const std::uint64_t idxSliceBytes = idxPerTok * cfg.blockSize;

    outPlans.reserve(static_cast<std::size_t>(cfg.ppSize) * 2U);
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        const std::uint32_t stageLayers = ranges[ppRank].end - ranges[ppRank].start;
        const std::uint32_t stageDraftLayers = (ppRank + 1 == cfg.ppSize) ? cfg.mtpLayers : 0U;

        NamespaceSlicePlan kPlan;
        kPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, "k", ppRank);
        kPlan.sliceLengths.assign(stageLayers, mainSliceBytes);
        for (std::uint32_t d = 0; d < stageDraftLayers; ++d) {
            kPlan.sliceLengths.push_back(draftMainSliceBytes);
        }
        outPlans.emplace_back(std::move(kPlan));

        // Direct Linker retains Indexer pages across all layers (including shared top-k layers).
        NamespaceSlicePlan idxPlan;
        idxPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, "indexer", ppRank);
        idxPlan.sliceLengths.assign(stageLayers + stageDraftLayers, idxSliceBytes);
        outPlans.emplace_back(std::move(idxPlan));
    }
}

Status ExpandVllmLayout(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                        std::vector<NamespaceSlicePlan>& plans)
{
    const auto* dsa = std::get_if<DsaGeometrySpec>(&spec.geometry);
    if (!dsa) {
        return Status::Error(StatusCode::UNSUPPORTED, "Unsupported layout for model " + cfg.name);
    }
    ExpandVllmDsa(spec, *dsa, cfg, plans);
    return Status::OK();
}

Status ExpandSglangLayout(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                          std::vector<NamespaceSlicePlan>& plans)
{
    const auto* dsa = std::get_if<DsaGeometrySpec>(&spec.geometry);
    if (!dsa) {
        return Status::Error(StatusCode::UNSUPPORTED, "Unsupported layout for model " + cfg.name);
    }
    ExpandSglangDsa(spec, *dsa, cfg, plans);
    // One warmup object in the base namespace is shared across PP ranks.
    plans.push_back({cfg.baseKvns, {kSglangWarmupObjectBytes}});
    return Status::OK();
}

}  // namespace

Status ComputeModelLayout(InferenceEngine engine, const KvModelConfig& modelConfig,
                          std::vector<NamespaceSlicePlan>& plans)
{
    plans.clear();
    const ModelGeometrySpec* spec = nullptr;
    auto status = ResolveModelSpec(engine, modelConfig, spec);
    if (!status.ok()) { return status; }
    return engine == InferenceEngine::VLLM_ASCEND ? ExpandVllmLayout(*spec, modelConfig, plans)
                                                  : ExpandSglangLayout(*spec, modelConfig, plans);
}

Status ComputeNamespaceSize(const NamespaceSlicePlan& plan, std::uint32_t alignment,
                            std::size_t& valueSize, std::vector<std::uint32_t>* sliceOffsets)
{
    if (plan.namespaceName.empty() || plan.sliceLengths.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "namespace name and slice list must be non-empty");
    }
    if (sliceOffsets != nullptr) {
        sliceOffsets->clear();
        sliceOffsets->reserve(plan.sliceLengths.size());
    }
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < plan.sliceLengths.size(); ++i) {
        const auto length = plan.sliceLengths[i];
        if (length == 0 || length > kMaxProtocolSliceLength) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "slice length out of 24-bit protocol limit (1..0xFFFFFF) in '" +
                                     plan.namespaceName + "'");
        }
        if (sliceOffsets != nullptr) {
            sliceOffsets->push_back(static_cast<std::uint32_t>(offset));
        }
        offset += i + 1 == plan.sliceLengths.size() ? length : AlignUp(length, alignment);
        if (offset > kMaxProtocolOffset) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "total value_size exceeds protocol uint32 limit in '" + plan.namespaceName + "'");
        }
    }
    valueSize = static_cast<std::size_t>(offset);
    return Status::OK();
}

}  // namespace kv
