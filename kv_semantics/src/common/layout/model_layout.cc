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
#include "kv_types.h"
#include "model_spec.h"
#include "parser_common.h"
namespace kv {
namespace {

constexpr std::size_t kSglangWarmupObjectBytes = 4096U;
constexpr std::uint64_t kDsv4A5IndexFoldRowBytes = 544;  // 8 * (64 + 4) packed uint8
constexpr std::uint64_t kMaxProtocolOffset = std::numeric_limits<std::uint32_t>::max();

std::uint64_t AlignUp(std::uint64_t value, std::uint32_t alignment)
{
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
    const auto ranges = SplitLayersByPp(spec.numHiddenLayers, cfg.ppLayerCounts);

    const auto activeIndexerLayers = BuildActiveIndexerLayerSet(spec.numHiddenLayers, spec.vllm);
    const auto& int8Layers = spec.vllm.int8IndexerLayerIndices;
    const std::uint64_t maxBytes = cfg.vllm.layerwiseMaxTransferBytes;

    // Ascend SFA allocates each component separately, including for multi-page blocks.
    auto appendLayerSlices = [&](std::uint32_t layer, std::vector<std::uint64_t>& outSlices) {
        for (const auto bytesPerToken : mainKvBytesPerToken) {
            AppendTransferSlices(bytesPerToken * cfg.blockSize, maxBytes, outSlices);
        }
        if (layer < spec.numHiddenLayers && activeIndexerLayers.count(layer) == 0) { return; }

        // vLLM-Ascend keeps unquantized indexers (including MTP) in the model dtype.
        auto dtype = cfg.indexerKvDtype;
        if (dtype == CacheDtype::INT8 &&
            !std::binary_search(int8Layers.begin(), int8Layers.end(), layer)) {
            dtype = CacheDtype::BF16;
        }
        std::uint64_t kBytes = 0;
        std::uint64_t scaleBytes = 0;
        ComputeVllmDsaIndexerBytesPerToken(geom, dtype, kBytes, scaleBytes);
        AppendTransferSlices(kBytes * cfg.blockSize, maxBytes, outSlices);
        if (scaleBytes > 0) {
            AppendTransferSlices(scaleBytes * cfg.blockSize, maxBytes, outSlices);
        }
    };

    outPlans.reserve(cfg.ppSize);
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        NamespaceSlicePlan plan;
        plan.namespaceName = GetVllmDsaNamespace(cfg, ppRank);

        const LayerRange range = ranges[ppRank];
        for (std::uint32_t layer = range.start; layer < range.end; ++layer) {
            appendLayerSlices(layer, plan.sliceLengths);
        }
        // MTP/draft layers reside on the last PP stage and always include an active indexer
        // (patch_deepseek_v2.py::_should_skip_indexer_init returns False for MTP layers).
        if (ppRank + 1 == cfg.ppSize) {
            for (std::uint32_t mtp = 0; mtp < cfg.mtpLayers; ++mtp) {
                appendLayerSlices(spec.numHiddenLayers + mtp, plan.sliceLengths);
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

std::uint64_t VllmSwaSliceBytes(const Dsv4GeometrySpec& geom, const KvModelConfig& cfg)
{
    const std::uint64_t dim = geom.headDim;
    const auto bytesPerToken =
        cfg.vllm.deviceType == AscendDeviceType::A5 ? dim + (dim / 32) * 2 : dim * 2;
    return bytesPerToken * cfg.blockSize;
}

// DeepSeek-V4.1-Flash vLLM-Ascend v0.30.0 multi-group bulk layout (PP=1).
// Mirrors vllm_ascend@v0.30.0 models/deepseek_v41/cache_config.py and pool_worker.py.
void ExpandVllmDsv4(const ModelGeometrySpec& spec, const Dsv4GeometrySpec& geom,
                    const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    const std::uint32_t headDim = geom.headDim;
    const bool isA5 = cfg.vllm.deviceType == AscendDeviceType::A5;
    // Per-row / per-token byte sizes matching vllm_ascend/models/deepseek_v41/cache_config.py.
    const std::uint64_t mlaPerRowBytes = isA5 ? (static_cast<std::uint64_t>(headDim / 2U) +
                                                 static_cast<std::uint64_t>(headDim / 16U) * 2ULL)
                                              : (static_cast<std::uint64_t>(headDim) * 2ULL);
    const std::uint64_t idxKPerRowBytes = isA5 ? static_cast<std::uint64_t>(geom.indexHeadDim / 2U)
                                               : static_cast<std::uint64_t>(geom.indexHeadDim);
    const std::uint64_t idxScalePerRowBytes =
        isA5 ? static_cast<std::uint64_t>(geom.indexHeadDim / 32U) : 2ULL;
    const std::uint64_t idxFoldedSliceBytes =
        static_cast<std::uint64_t>(cfg.blockSize / Dsv4GeometrySpec::kA5IndexFoldRows) *
        kDsv4A5IndexFoldRowBytes;

    std::vector<Dsv4KvSourceSpec> sortedSources = geom.kvSources;
    std::sort(
        sortedSources.begin(), sortedSources.end(),
        [](const Dsv4KvSourceSpec& a, const Dsv4KvSourceSpec& b) { return a.layerId < b.layerId; });

    // group0: Full-context MLA + Indexer owned ONLY by kvSources.
    // pool_worker.py:613 sorts layer names lexicographically inside each physical layer:
    //   ".indexer.k_cache" < ".indexer.k_cache_folded" (A5 L20) < ".long_kv_cache".
    NamespaceSlicePlan mlaGroup;
    mlaGroup.namespaceName = FormatNamespaceName(cfg.baseKvns, "group0", 0);
    for (const auto& src : sortedSources) {
        const std::uint64_t compressedRows =
            static_cast<std::uint64_t>(cfg.blockSize / src.compressRatio);
        mlaGroup.sliceLengths.push_back(idxKPerRowBytes * compressedRows);
        mlaGroup.sliceLengths.push_back(idxScalePerRowBytes * compressedRows);
        if (isA5 && src.hasFoldedCandidate) {
            mlaGroup.sliceLengths.push_back(idxFoldedSliceBytes);
        }
        mlaGroup.sliceLengths.push_back(mlaPerRowBytes * compressedRows);
    }
    outPlans.emplace_back(std::move(mlaGroup));

    NamespaceSlicePlan swa;
    swa.namespaceName = FormatNamespaceName(cfg.baseKvns, "swa", 0);
    swa.sliceLengths.assign(spec.numHiddenLayers + cfg.mtpLayers, VllmSwaSliceBytes(geom, cfg));
    outPlans.emplace_back(std::move(swa));
}

std::uint64_t ComputeSglangDsv4PageBytes(const SglangModelOptions& options, std::uint64_t slots,
                                         bool isCompressed)
{
    const auto layout = options.kvLayout;
    const auto backend = options.attentionBackend;
    // Matches sglang@v0.5.23 kernels/ops/attention/dsv4/kv_layout.py::KVLayout.page_bytes
    // and deepseek_v4_memory_pool.py (L174-235, L993-998, L1030-1037, L1229-1232, L2030):
    // - trtllm backend uses DeepSeekV4UniformFP8KVPool (512 B/tok) exclusively and rejects all
    //   packed V4 / V4.1 layouts.
    // - flashmla / flashmla_mega use packed V4 / V4.1 layouts and reject
    //   uniform_fp8; main SWA cache (isCompressed=false) is NEVER FP4 (always 528 B/tok for V4.1).
    if (backend == SglangAttentionBackend::TRTLLM) { return AlignUp(slots * 512ULL, 512U); }
    if (layout == SglangKvLayout::V4) { return AlignUp(slots * 584ULL, 576U); }
    const bool interleaved = layout == SglangKvLayout::V41_NEW ||
                             layout == SglangKvLayout::V41_FP4_NEW ||
                             layout == SglangKvLayout::V41_FP8_NEW;
    if (isCompressed && layout != SglangKvLayout::V41_FP8 &&
        layout != SglangKvLayout::V41_FP8_NEW) {
        return AlignUp(slots * 288ULL, interleaved ? 288U : 256U);
    }
    return AlignUp(slots * 528ULL, interleaved ? 528U : 512U);
}

// DeepSeek-V4.1-Flash SGLang Direct Linker multi-pool layout.
// Mirrors sglang/srt/mem_cache/deepseek_v4_memory_pool.py, linker_pool_assembler.py, and
// hybrid_pool_assembler.py (_dsv4_low_ratio_regions).
void ExpandSglangDsv4(const ModelGeometrySpec& spec, const Dsv4GeometrySpec& geom,
                      const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    // Group kvSources by distinct compressRatio in ascending order
    // (collect_sources_by_ratio: ratio 1 -> [20] (1 layer), ratio 2 -> [2, 8, 14] (3 layers)).
    std::vector<std::uint32_t> uniqueRatios;
    for (const auto& src : geom.kvSources) {
        if (std::find(uniqueRatios.begin(), uniqueRatios.end(), src.compressRatio) ==
            uniqueRatios.end()) {
            uniqueRatios.push_back(src.compressRatio);
        }
    }
    std::sort(uniqueRatios.begin(), uniqueRatios.end());

    // SGLang forces FP4 (68 B/compressed_slot for dim=128) for ratio 1/2 indexers.
    const std::uint64_t fp4IdxPerSlot = static_cast<std::uint64_t>(geom.indexHeadDim / 2U) +
                                        static_cast<std::uint64_t>(geom.indexHeadDim / 32U);

    constexpr std::uint32_t kPpRank = 0U;
    for (const std::uint32_t ratio : uniqueRatios) {
        std::uint32_t sourceCount = 0;
        for (const auto& src : geom.kvSources) {
            if (src.compressRatio == ratio) { ++sourceCount; }
        }

        const std::uint64_t compressedSlots = static_cast<std::uint64_t>(cfg.blockSize / ratio);
        const auto kvSliceBytes =
            ComputeSglangDsv4PageBytes(cfg.sglang, compressedSlots, /*isCompressed=*/true);

        const std::string poolPrefix = "deepseek_v4_c" + std::to_string(ratio);
        NamespaceSlicePlan kvPlan;
        kvPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, poolPrefix, kPpRank);
        kvPlan.sliceLengths.assign(sourceCount, kvSliceBytes);
        outPlans.emplace_back(std::move(kvPlan));

        NamespaceSlicePlan idxPlan;
        idxPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, poolPrefix + "_indexer", kPpRank);
        idxPlan.sliceLengths.assign(sourceCount, compressedSlots * fp4IdxPerSlot);
        outPlans.emplace_back(std::move(idxPlan));
    }

    // SWA pool: ALL num_hidden_layers target layers (40) + optional packed DSpark draft layers (3).
    // Omitted completely when --enable-encoder-swa-bounded-replay
    // (model.sglang.enable_encoder_swa_bounded_replay=true).
    if (!cfg.sglang.enableEncoderSwaBoundedReplay) {
        const auto swaSliceBytes =
            ComputeSglangDsv4PageBytes(cfg.sglang, cfg.blockSize, /*isCompressed=*/false);

        NamespaceSlicePlan swaPlan;
        swaPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, "swa", kPpRank);
        swaPlan.sliceLengths.assign(spec.numHiddenLayers + cfg.mtpLayers, swaSliceBytes);
        outPlans.emplace_back(std::move(swaPlan));
    }
}

// GLM-5.3-Flash (glm5_next) vLLM-Ascend v0.30.0 hybrid KDA (Mamba) + NoPE DSA KPool bulk layout.
// Mirrors vllm_ascend@v0.30.0 models/glm5next/{cache_config.py,attention.py,kda.py,kv_cache.py},
// patch/platform/patch_mamba_config.py, worker/model_runner_v1.py, and pool_worker.py.
Status ExpandVllmHybridKdaDsa(const ModelGeometrySpec& spec, const HybridKdaDsaGeometrySpec& geom,
                              const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    // The main tensor has no RoPE component. Packed formats add an FP32 scale per 128 values.
    const auto rank = static_cast<std::uint64_t>(geom.dsa.kvLoraRank);
    const bool isC8Packed =
        cfg.kvCacheDtype != CacheDtype::BF16 && cfg.kvCacheDtype != CacheDtype::FP16;
    const auto mainPerTok = isC8Packed ? rank + (rank / 128U) * 4ULL : rank * 2ULL;

    // KDA Mamba conv_state dtype (kda.py:117,148 + model.py:879):
    //   auto/bf16/bfloat16 -> 2 B (BF16); float32/fp32 -> 4 B (FP32).
    const std::uint64_t convElemBytes =
        cfg.vllm.mambaCacheDtype == MambaCacheDtype::FP32 ? 4ULL : 2ULL;

    // KDA Mamba state per layer per TP rank (kda.py:112-165):
    //   conv_state:      (3 * linear_num_heads * linear_head_dim / tp_size) * (K-1+num_spec) *
    //   elemB recurrent_state: (linear_num_heads / tp_size) * linear_head_dim^2 * 4B (FP32)
    const std::uint64_t localLinearHeads =
        static_cast<std::uint64_t>(geom.linearNumHeads / cfg.tpSize);
    const std::uint64_t localConvDim =
        3ULL * localLinearHeads * static_cast<std::uint64_t>(geom.linearHeadDim);
    const std::uint64_t convWidth =
        static_cast<std::uint64_t>(geom.linearConvKernelDim - 1U + cfg.vllm.numSpeculativeTokens);
    const std::uint64_t convSliceBytes = localConvDim * convWidth * convElemBytes;
    const std::uint64_t recurrentSliceBytes = localLinearHeads *
                                              static_cast<std::uint64_t>(geom.linearHeadDim) *
                                              static_cast<std::uint64_t>(geom.linearHeadDim) * 4ULL;
    const std::uint64_t mambaRawPageBytes = convSliceBytes + recurrentSliceBytes;

    // patch_mamba_config.py:121-137 aligns block_size to lcm(128, index_kpool * 16) and ensures
    // main MLA page covers mamba_raw_page_size; C8 further caps block_size to that exact cover.
    const std::uint32_t alignmentTokens = geom.VllmBlockAlignment();
    const std::uint64_t minTokens = (mambaRawPageBytes + mainPerTok - 1ULL) / mainPerTok;
    const std::uint64_t minAlignedBlockSize =
        ((minTokens + alignmentTokens - 1ULL) / alignmentTokens) * alignmentTokens;

    if (isC8Packed && static_cast<std::uint64_t>(cfg.blockSize) != minAlignedBlockSize) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "vllm_ascend v0.30.0 hybrid_kda_dsa C8 sets effective model.block_size=" +
                std::to_string(minAlignedBlockSize) + " for tp_size=" + std::to_string(cfg.tpSize) +
                ", got " + std::to_string(cfg.blockSize));
    }
    if (!isC8Packed && cfg.blockSize < minAlignedBlockSize) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "vllm_ascend v0.30.0 hybrid_kda_dsa requires model.block_size >= " +
                                 std::to_string(minAlignedBlockSize) +
                                 " for tp_size=" + std::to_string(cfg.tpSize) + ", got " +
                                 std::to_string(cfg.blockSize));
    }

    const std::uint64_t mainSliceBytes = mainPerTok * static_cast<std::uint64_t>(cfg.blockSize);
    const std::uint64_t idxSliceBytes =
        static_cast<std::uint64_t>(cfg.blockSize / geom.indexKpool) *
        static_cast<std::uint64_t>(geom.dsa.indexHeadDim) * 2ULL;

    constexpr std::uint32_t kPpRank = 0U;
    auto formatGroupNs = [&](std::uint32_t groupId) {
        return FormatNamespaceName(cfg.baseKvns, "group" + std::to_string(groupId), kPpRank);
    };

    // group0: Full-history NoPE MLA + BF16 compressed KPool Indexer across all DSA layers + MTP.
    // Verified lexicographical order inside each layer (pool_worker.py:1123):
    //   ".self_attn.attn" < ".self_attn.indexer.k_cache".
    const std::size_t totalDsaLayers = geom.fullAttnLayerIds.size() + cfg.mtpLayers;
    NamespaceSlicePlan dsaGroup;
    dsaGroup.namespaceName = formatGroupNs(0U);
    for (std::size_t i = 0; i < totalDsaLayers; ++i) {
        dsaGroup.sliceLengths.push_back(mainSliceBytes);
        dsaGroup.sliceLengths.push_back(idxSliceBytes);
    }
    outPlans.emplace_back(std::move(dsaGroup));

    // group1 (AscendIndexerKPoolTailSpec) has prefix_cacheable=False in vLLM-Ascend and is never
    // stored/loaded in Mooncake, while still occupying group_id=1.

    // Mamba KDA groups (group2..): linear layers are the complement of fullAttnLayerIds.
    // Recover max consecutive linear run length and round-robin partition across groups.
    // For GLM-5.3-Flash (34 KDA layers, max_run_length=3): group2=12L, group3=11L, group4=11L.
    const std::unordered_set<std::uint32_t> fullAttnSet(geom.fullAttnLayerIds.begin(),
                                                        geom.fullAttnLayerIds.end());
    std::vector<std::uint32_t> sortedLinear;
    sortedLinear.reserve(spec.numHiddenLayers);
    for (std::uint32_t layer = 0; layer < spec.numHiddenLayers; ++layer) {
        if (fullAttnSet.find(layer) == fullAttnSet.end()) { sortedLinear.push_back(layer); }
    }
    std::uint32_t maxRunLength = 1U;
    std::uint32_t currentRun = 1U;
    for (std::size_t i = 1; i < sortedLinear.size(); ++i) {
        if (sortedLinear[i] == sortedLinear[i - 1] + 1U) {
            ++currentRun;
            if (currentRun > maxRunLength) { maxRunLength = currentRun; }
        } else {
            currentRun = 1U;
        }
    }

    for (std::uint32_t offset = 0; offset < maxRunLength; ++offset) {
        const std::size_t groupLayers = (sortedLinear.size() - 1U - offset) / maxRunLength + 1U;
        NamespaceSlicePlan mambaGroup;
        mambaGroup.namespaceName = formatGroupNs(2U + offset);
        mambaGroup.sliceLengths.reserve(groupLayers * 2U);
        for (std::size_t i = 0; i < groupLayers; ++i) {
            mambaGroup.sliceLengths.push_back(convSliceBytes);
            mambaGroup.sliceLengths.push_back(recurrentSliceBytes);
        }
        outPlans.emplace_back(std::move(mambaGroup));
    }

    return Status::OK();
}

Status ExpandVllmLayout(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                        std::vector<NamespaceSlicePlan>& plans)
{
    if (const auto* dsa = std::get_if<DsaGeometrySpec>(&spec.geometry)) {
        ExpandVllmDsa(spec, *dsa, cfg, plans);
        return Status::OK();
    }
    if (const auto* dsv4 = std::get_if<Dsv4GeometrySpec>(&spec.geometry)) {
        ExpandVllmDsv4(spec, *dsv4, cfg, plans);
        return Status::OK();
    }
    if (const auto* hybrid = std::get_if<HybridKdaDsaGeometrySpec>(&spec.geometry)) {
        return ExpandVllmHybridKdaDsa(spec, *hybrid, cfg, plans);
    }
    return Status::Error(StatusCode::UNSUPPORTED, "Unsupported vLLM layout for model " + cfg.name);
}

Status ExpandSglangLayout(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                          std::vector<NamespaceSlicePlan>& plans)
{
    if (const auto* dsa = std::get_if<DsaGeometrySpec>(&spec.geometry)) {
        ExpandSglangDsa(spec, *dsa, cfg, plans);
    } else if (const auto* dsv4 = std::get_if<Dsv4GeometrySpec>(&spec.geometry)) {
        ExpandSglangDsv4(spec, *dsv4, cfg, plans);
    } else {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "Unsupported SGLang layout for model " + cfg.name);
    }
    // One warmup object in the base namespace is shared across PP ranks.
    plans.push_back({cfg.baseKvns, {kSglangWarmupObjectBytes}});
    return Status::OK();
}

}  // namespace

Status ComputeModelLayout(InferenceEngine engine, const KvModelConfig& modelConfig,
                          const ModelGeometrySpec& spec, std::vector<NamespaceSlicePlan>& plans)
{
    plans.clear();
    return engine == InferenceEngine::VLLM_ASCEND ? ExpandVllmLayout(spec, modelConfig, plans)
                                                  : ExpandSglangLayout(spec, modelConfig, plans);
}

Status BuildSwaNamespaceRemaps(InferenceEngine engine, const KvModelConfig& cfg,
                               const ModelGeometrySpec& spec, NamespaceRemapper& remapper)
{
    remapper.remapBySourceGnsid.clear();
    const auto* geom = std::get_if<Dsv4GeometrySpec>(&spec.geometry);
    if (engine != InferenceEngine::VLLM_ASCEND || !geom) { return Status::OK(); }

    const auto sliceBytes = VllmSwaSliceBytes(*geom, cfg);
    const auto layers = spec.numHiddenLayers + cfg.mtpLayers;
    if (sliceBytes * layers > kMaxProtocolOffset) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "SWA group range exceeds protocol limit");
    }
    // DeepSeek-V4.1-Flash reserves group 1 for non-cacheable compressor state.
    auto group = 2U;
    const auto target = HashNamespace(FormatNamespaceName(cfg.baseKvns, "swa", 0));
    const auto slots = geom->kvSources.size();
    for (std::size_t first = 0; first < layers; first += slots) {
        const auto count = std::min(slots, layers - first);
        const auto name = FormatNamespaceName(cfg.baseKvns, "group" + std::to_string(group++), 0);
        const NamespaceRemapper::NamespaceRemapEntry remap{
            target, static_cast<std::uint32_t>(first * sliceBytes),
            static_cast<std::uint32_t>(count * sliceBytes)};
        if (!remapper.remapBySourceGnsid.emplace(HashNamespace(name), remap).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "conflicting source namespace: " + name);
        }
    }
    return Status::OK();
}

Status ComputeNamespaceSize(const NamespaceSlicePlan& plan, std::size_t& valueSize,
                            std::vector<std::uint32_t>* sliceOffsets)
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
        offset += i + 1 == plan.sliceLengths.size() ? length : AlignUp(length, kAlignmentBytes);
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
