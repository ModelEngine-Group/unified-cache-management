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
#include "model_spec.h"
#include <numeric>
#include <string_view>
#include <utility>
#include "parser_common.h"

namespace kv {
namespace {

constexpr std::uint32_t kVllmKernelBlockSize = 128;

ModelGeometrySpec BuildGlmDsaSpec()
{
    ModelGeometrySpec spec;
    spec.numHiddenLayers = 78;
    spec.numNextnPredictLayers = 1;

    DsaGeometrySpec geom;
    geom.kvLoraRank = 512;
    geom.qkRopeHeadDim = 64;
    geom.indexHeadDim = 128;
    spec.geometry = geom;

    spec.vllm.supportsLayerwise = true;
    spec.vllm.indexerLayerIndices = {0,  1,  2,  6,  10, 14, 18, 22, 26, 30, 34,
                                     38, 42, 46, 50, 54, 58, 62, 66, 70, 74};
    spec.vllm.int8IndexerLayerIndices = {6,  10, 14, 18, 22, 26, 30, 34,
                                         38, 42, 46, 50, 54, 58, 62, 66};

    spec.sglang.supportsDirectLinker = true;
    return spec;
}

ModelGeometrySpec BuildGlmFlashSpec()
{
    ModelGeometrySpec spec;
    spec.numHiddenLayers = 45;
    spec.numNextnPredictLayers = 1;

    HybridKdaDsaGeometrySpec geom;
    geom.dsa.kvLoraRank = 512;
    geom.dsa.qkRopeHeadDim = 0;
    geom.dsa.indexHeadDim = 128;
    geom.indexKpool = 4;
    geom.linearNumHeads = 64;
    geom.linearHeadDim = 128;
    geom.linearConvKernelDim = 4;
    geom.fullAttnLayerIds = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43};
    spec.geometry = std::move(geom);
    return spec;
}

ModelGeometrySpec BuildDeepseekV41FlashSpec()
{
    ModelGeometrySpec spec;
    spec.numHiddenLayers = 40;
    spec.numNextnPredictLayers = 3;

    Dsv4GeometrySpec geom;
    geom.headDim = 512;
    geom.indexHeadDim = 128;
    geom.kvSources = {
        {2,  2, false},
        {8,  2, false},
        {14, 2, false},
        {20, 1, true },
    };
    spec.geometry = std::move(geom);

    spec.sglang.supportsDirectLinker = true;
    return spec;
}

const ModelGeometrySpec* GetModelSpec(std::string_view name)
{
    if (name == "glm-5.2" || name == "glm-5.3") {
        static const ModelGeometrySpec spec = BuildGlmDsaSpec();
        return &spec;
    }
    if (name == "glm-5.3-flash") {
        static const ModelGeometrySpec spec = BuildGlmFlashSpec();
        return &spec;
    }
    if (name == "deepseek-v4.1-flash") {
        static const ModelGeometrySpec spec = BuildDeepseekV41FlashSpec();
        return &spec;
    }
    return nullptr;
}

bool Is16BitCache(CacheDtype dtype)
{
    return dtype == CacheDtype::BF16 || dtype == CacheDtype::FP16;
}

bool IsSglangFp8(CacheDtype dtype)
{
    return dtype == CacheDtype::FP8 || dtype == CacheDtype::FP8_E4M3;
}

Status ValidateVllmDsa(const KvModelConfig& cfg)
{
    const auto main = cfg.kvCacheDtype;
    const auto indexer = cfg.indexerKvDtype;
    if (main == CacheDtype::TURBOQUANT_4BIT_NC && cfg.vllm.deviceType == AscendDeviceType::A5) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "model.kv_cache_dtype=turboquant_4bit_nc requires Ascend A2 or A3");
    }
    if (indexer == CacheDtype::UNSPECIFIED && !Is16BitCache(main)) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "Set model.indexer_kv_dtype to the effective indexer dtype for quantized GLM KV");
    }
    if (indexer != CacheDtype::UNSPECIFIED && !Is16BitCache(indexer) &&
        indexer != CacheDtype::INT8 && indexer != CacheDtype::FP8 && indexer != CacheDtype::MXFP4) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "vllm_ascend DSA requires model.indexer_kv_dtype=bf16, fp16, int8, fp8 or mxfp4/c4");
    }
    return Status::OK();
}

Status ValidateVllmHybrid(const KvModelConfig& cfg, const HybridKdaDsaGeometrySpec& geom)
{
    // vLLM-Ascend glm5next/kda.py reserves one of eight recurrent slots for verification.
    constexpr std::uint32_t kMaxSpeculativeTokens = 7;
    const auto tokens = cfg.vllm.numSpeculativeTokens;
    const bool mtpEnabled = cfg.mtpLayers > 0;
    const bool speculativeEnabled = tokens > 0;
    if (mtpEnabled != speculativeEnabled || tokens > kMaxSpeculativeTokens) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "GLM-5.3-Flash MTP requires model.mtp_layers=1 and "
                             "model.vllm.num_speculative_tokens in [1, 7], or both zero");
    }
    if (geom.linearNumHeads % cfg.tpSize != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.tp_size must divide linear_num_heads (" +
                                 std::to_string(geom.linearNumHeads) + "), got " +
                                 std::to_string(cfg.tpSize));
    }
    if (cfg.indexerKvDtype != CacheDtype::UNSPECIFIED && cfg.indexerKvDtype != CacheDtype::BF16) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "vllm_ascend hybrid_kda_dsa requires model.indexer_kv_dtype=bf16/bfloat16");
    }
    return Status::OK();
}

Status ValidateVllmDsv4(const KvModelConfig& cfg, const Dsv4GeometrySpec& geom,
                        std::uint32_t numLayers)
{
    const auto slots = geom.kvSources.size();
    if (slots == 0 || numLayers % slots != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid SWA group size");
    }
    // Every block must contain whole compressed rows and, on A5, whole folded index pages.
    auto alignment =
        cfg.vllm.deviceType == AscendDeviceType::A5 ? Dsv4GeometrySpec::kA5IndexFoldRows : 1U;
    for (const auto& source : geom.kvSources) {
        alignment = std::lcm(alignment, source.compressRatio);
    }
    if (cfg.blockSize % alignment != 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "vllm_ascend deepseek-v4.1-flash requires model.block_size to be a multiple of " +
                std::to_string(alignment));
    }
    return Status::OK();
}

Status ValidateVllmOptions(const KvModelConfig& cfg, const ModelGeometrySpec& spec)
{
    if (const auto* dsv4 = std::get_if<Dsv4GeometrySpec>(&spec.geometry)) {
        return ValidateVllmDsv4(cfg, *dsv4, spec.numHiddenLayers);
    }
    const auto* hybrid = std::get_if<HybridKdaDsaGeometrySpec>(&spec.geometry);
    const auto alignment = hybrid ? hybrid->VllmBlockAlignment() : kVllmKernelBlockSize;
    if (cfg.blockSize % alignment != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "vllm_ascend requires model.block_size to be a multiple of " +
                                 std::to_string(alignment) + " for " + cfg.name);
    }
    const auto main = cfg.kvCacheDtype;
    const bool packed =
        main == CacheDtype::INT8 || main == CacheDtype::C8 || main == CacheDtype::FP8;
    const bool turboQuant = !hybrid && main == CacheDtype::TURBOQUANT_4BIT_NC;
    if (!Is16BitCache(main) && !packed && !turboQuant) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "unsupported vllm_ascend model.kv_cache_dtype for " + cfg.name +
                (hybrid ? " (expected bf16, fp16, int8, c8 or fp8)"
                        : " (expected bf16, fp16, int8, c8, fp8 or turboquant_4bit_nc)"));
    }
    if ((main == CacheDtype::FP8 || (!hybrid && cfg.indexerKvDtype == CacheDtype::FP8)) &&
        cfg.vllm.deviceType != AscendDeviceType::A5) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "vLLM-Ascend FP8 attention requires model.vllm.device_type=a5");
    }
    return hybrid ? ValidateVllmHybrid(cfg, *hybrid) : ValidateVllmDsa(cfg);
}

Status ValidateSglangDsa(const KvModelConfig& cfg)
{
    if (cfg.blockSize != 64) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "sglang CUDA DSA direct_linker requires model.block_size=64");
    }
    const auto draft = cfg.sglang.draftKvDtype;
    if (!Is16BitCache(cfg.kvCacheDtype) && !IsSglangFp8(cfg.kvCacheDtype)) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "sglang DSA requires model.kv_cache_dtype=bf16, fp16, fp8 or fp8_e4m3");
    }
    if (draft != CacheDtype::UNSPECIFIED && !Is16BitCache(draft) && !IsSglangFp8(draft)) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "sglang DSA requires model.sglang.draft_kv_dtype=bf16, fp16, fp8 or fp8_e4m3");
    }
    if (cfg.indexerKvDtype != CacheDtype::UNSPECIFIED && !IsSglangFp8(cfg.indexerKvDtype)) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "sglang DSA requires model.indexer_kv_dtype=fp8_e4m3 or fp8");
    }
    return Status::OK();
}

Status ValidateSglangDsv4Backend(SglangAttentionBackend backend, SglangKvLayout layout)
{
    if (backend == SglangAttentionBackend::TRTLLM) {
        if (layout != SglangKvLayout::UNSPECIFIED && layout != SglangKvLayout::UNIFORM_FP8) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "trtllm only supports model.sglang.kv_layout=uniform_fp8");
        }
        return Status::OK();
    }
    if (backend != SglangAttentionBackend::FLASHMLA &&
        backend != SglangAttentionBackend::FLASHMLA_MEGA) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "DeepSeek-V4.1-Flash requires "
                             "model.sglang.attention_backend=flashmla, flashmla_mega or trtllm");
    }
    if (layout == SglangKvLayout::UNSPECIFIED) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "FP8 alone does not determine the packed layout. Set model.sglang.kv_layout");
    }
    if (layout == SglangKvLayout::UNIFORM_FP8) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "model.sglang.kv_layout=uniform_fp8 requires model.sglang.attention_backend=trtllm");
    }
    if (backend == SglangAttentionBackend::FLASHMLA_MEGA && layout == SglangKvLayout::V4) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "flashmla_mega does not support model.sglang.kv_layout=v4");
    }
    return Status::OK();
}

Status ValidateSglangOptions(const KvModelConfig& cfg, const ModelGeometrySpec& spec)
{
    if (cfg.sglang.draftKvDtype != CacheDtype::UNSPECIFIED && cfg.mtpLayers == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.sglang.draft_kv_dtype requires model.mtp_layers > 0");
    }
    const auto backend = cfg.sglang.attentionBackend;
    const auto layout = cfg.sglang.kvLayout;
    if (!std::holds_alternative<Dsv4GeometrySpec>(spec.geometry)) {
        if (layout != SglangKvLayout::UNSPECIFIED) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.sglang.kv_layout is only supported for DeepSeek-V4.1-Flash");
        }
        if (backend == SglangAttentionBackend::FLASHMLA_MEGA) {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "model.sglang.attention_backend=flashmla_mega is unsupported for DSA");
        }
        return ValidateSglangDsa(cfg);
    }
    if (!IsSglangFp8(cfg.kvCacheDtype)) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "SGLang DeepSeek-V4.1-Flash requires model.kv_cache_dtype=fp8 or fp8_e4m3");
    }
    // CUDA paged SWA uses 256 tokens, divisible by both DeepSeek compression ratios (1 and 2).
    if (cfg.blockSize != 256) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "sglang CUDA deepseek-v4.1-flash paged SWA requires model.block_size=256");
    }
    if (cfg.indexerKvDtype != CacheDtype::UNSPECIFIED && cfg.indexerKvDtype != CacheDtype::FP4) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "SGLang DeepSeek-V4.1-Flash requires model.indexer_kv_dtype=fp4");
    }
    return ValidateSglangDsv4Backend(backend, layout);
}

Status ValidateEngineSupport(InferenceEngine engine, const KvModelConfig& modelConfig,
                             const ModelGeometrySpec& spec)
{
    if (engine == InferenceEngine::VLLM_ASCEND) {
        if (modelConfig.useLayerwise && !spec.vllm.supportsLayerwise) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "model '" + modelConfig.name +
                                     "' does not support vllm_ascend layerwise "
                                     "(set model.use_layerwise=false for bulk mode)");
        }
        if (!modelConfig.useLayerwise && modelConfig.vllm.layerwiseMaxTransferBytes > 0) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.vllm.layerwise_max_transfer_bytes requires model.use_layerwise=true");
        }
    } else if (!spec.sglang.supportsDirectLinker) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "SGLang Direct Linker is not supported for model '" + modelConfig.name + "'");
    }
    const bool hardwareLayout = engine == InferenceEngine::VLLM_ASCEND &&
                                std::holds_alternative<Dsv4GeometrySpec>(spec.geometry);
    if (!hardwareLayout && modelConfig.kvCacheDtype == CacheDtype::UNSPECIFIED) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_cache_dtype is required");
    }
    return Status::OK();
}

Status ValidatePipeline(const KvModelConfig& cfg, const ModelGeometrySpec& spec)
{
    if (cfg.ppSize > spec.numHiddenLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.pp_size must be in [1, num_hidden_layers]");
    }
    if (cfg.ppSize > 1 && !std::holds_alternative<DsaGeometrySpec>(spec.geometry)) {
        return Status::Error(StatusCode::UNSUPPORTED, cfg.name + " only supports model.pp_size=1");
    }
    if (cfg.ppLayerCounts.empty()) { return Status::OK(); }
    const auto total =
        std::accumulate(cfg.ppLayerCounts.begin(), cfg.ppLayerCounts.end(), std::uint64_t{0});
    if (total != spec.numHiddenLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "sum(model.pp_layer_counts) must equal num_hidden_layers");
    }
    return Status::OK();
}

Status ValidateModelOptions(InferenceEngine engine, const KvModelConfig& modelConfig,
                            const ModelGeometrySpec& spec)
{
    if (modelConfig.mtpLayers > spec.numNextnPredictLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.mtp_layers exceeds model num_nextn_predict_layers");
    }
    return engine == InferenceEngine::VLLM_ASCEND ? ValidateVllmOptions(modelConfig, spec)
                                                  : ValidateSglangOptions(modelConfig, spec);
}

}  // namespace

std::uint32_t HybridKdaDsaGeometrySpec::VllmBlockAlignment() const
{
    return std::lcm(kVllmKernelBlockSize, indexKpool * 16U);
}

Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        const ModelGeometrySpec*& outSpec)
{
    outSpec = nullptr;
    if (engine != InferenceEngine::VLLM_ASCEND && engine != InferenceEngine::SGLANG) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model offset mapping requires inference.engine=vllm_ascend or sglang");
    }

    const auto* spec = GetModelSpec(ToLower(modelConfig.name));
    if (spec == nullptr) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "model '" + modelConfig.name + "' has no built-in KV layout");
    }

    auto status = ValidateEngineSupport(engine, modelConfig, *spec);
    if (!status.ok()) { return status; }
    status = ValidatePipeline(modelConfig, *spec);
    if (!status.ok()) { return status; }
    status = ValidateModelOptions(engine, modelConfig, *spec);
    if (!status.ok()) { return status; }

    outSpec = spec;
    return Status::OK();
}

}  // namespace kv
