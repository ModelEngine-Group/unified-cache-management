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

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>
#include "kv_types.h"

namespace kv {

enum class AscendDeviceType { A2, A3, A5 };

enum class CacheDtype {
    UNSPECIFIED,
    BF16,
    FP16,
    INT8,
    C8,
    FP8,
    FP8_E4M3,
    FP4,
    MXFP4,
    TURBOQUANT_4BIT_NC
};

enum class MambaCacheDtype { AUTO, BF16, FP32 };

enum class SglangKvLayout {
    UNSPECIFIED,
    V4,
    V41,
    V41_NEW,
    V41_FP4,
    V41_FP4_NEW,
    V41_FP8,
    V41_FP8_NEW,
    UNIFORM_FP8
};

enum class SglangAttentionBackend {
    FLASHMLA,
    FLASHMLA_KV,
    FLASHMLA_AUTO,
    FLASHMLA_SPARSE,
    FLASHMLA_SPARSE_Q8,
    FLASHMLA_MEGA,
    FLASHINFER_SPARSE_MLA,
    TRITON_SPARSE_MLA,
    FA3,
    TILELANG,
    TRTLLM
};

struct VllmModelOptions {
    AscendDeviceType deviceType{AscendDeviceType::A5};
    // GLM-5.3-Flash KDA lookahead width, independent of the physical MTP layer count.
    std::uint32_t numSpeculativeTokens{0};
    // Mamba/KDA conv_state cache dtype ("auto"/"bf16"/"bfloat16" -> 2B, "float32"/"fp32" -> 4B).
    MambaCacheDtype mambaCacheDtype{MambaCacheDtype::AUTO};
    std::uint64_t layerwiseMaxTransferBytes{0};
};

struct SglangModelOptions {
    SglangAttentionBackend attentionBackend{SglangAttentionBackend::FLASHMLA};
    SglangKvLayout kvLayout{SglangKvLayout::UNSPECIFIED};
    CacheDtype draftKvDtype{CacheDtype::UNSPECIFIED};
    bool enableEncoderSwaBoundedReplay{false};
};

struct KvModelConfig {
    std::string name;
    std::string baseKvns;
    std::uint32_t blockSize{0};
    CacheDtype kvCacheDtype{CacheDtype::UNSPECIFIED};
    CacheDtype indexerKvDtype{CacheDtype::UNSPECIFIED};
    std::uint32_t ppSize{1};
    std::vector<std::uint32_t> ppLayerCounts;
    std::uint32_t tpSize{1};
    bool useLayerwise{false};

    // Physical MTP layers included in storage, independent of speculative token count.
    std::uint32_t mtpLayers{0};

    VllmModelOptions vllm;
    SglangModelOptions sglang;
};

// vLLM-Ascend capability and layout metadata for a built-in model.
struct VllmEngineSpec {
    bool supportsLayerwise{false};
    // Explicit physical layer indices owning an active indexer (empty means all layers active).
    std::vector<std::uint32_t> indexerLayerIndices;
    // ModelSlim layers with INT8_DYNAMIC indexer caches, in physical layer order.
    std::vector<std::uint32_t> int8IndexerLayerIndices;
};

struct SglangEngineSpec {
    bool supportsDirectLinker{false};
};

// Geometry for pure DSA / MLA models (e.g. GLM-5.2, GLM-5.3).
struct DsaGeometrySpec {
    std::uint32_t kvLoraRank{0};
    std::uint32_t qkRopeHeadDim{0};
    std::uint32_t indexHeadDim{0};
};

// Geometry for hybrid KDA linear + NoPE DSA models (e.g. GLM-5.3-Flash).
// All hidden layers not listed in fullAttnLayerIds are linear KDA layers.
struct HybridKdaDsaGeometrySpec {
    DsaGeometrySpec dsa;
    std::uint32_t indexKpool{1};
    std::uint32_t linearNumHeads{0};
    std::uint32_t linearHeadDim{0};
    std::uint32_t linearConvKernelDim{0};
    std::vector<std::uint32_t> fullAttnLayerIds;

    std::uint32_t VllmBlockAlignment() const;
};

// Compressed KV source layer descriptor for DeepSeek-V4 models.
struct Dsv4KvSourceSpec {
    std::uint32_t layerId{0};
    std::uint32_t compressRatio{1};
    bool hasFoldedCandidate{false};
};

// Geometry for DeepSeek-V4 multi-ratio compressed + SWA models (e.g. DeepSeek-V4.1-Flash).
struct Dsv4GeometrySpec {
    static constexpr std::uint32_t kA5IndexFoldRows = 8;

    std::uint32_t headDim{0};
    std::uint32_t indexHeadDim{0};
    std::vector<Dsv4KvSourceSpec> kvSources;
};

using ArchGeometrySpec = std::variant<DsaGeometrySpec, HybridKdaDsaGeometrySpec, Dsv4GeometrySpec>;

// Built-in model dimensions and engine capabilities shared across deployments.
struct ModelGeometrySpec {
    std::uint32_t numHiddenLayers{0};
    std::uint32_t numNextnPredictLayers{0};
    ArchGeometrySpec geometry;
    VllmEngineSpec vllm;
    SglangEngineSpec sglang;
};

// Parse and validate the model configuration for offset mapping.
Status BuildModelConfigFromAttrs(const std::unordered_map<std::string, std::string>& attrs,
                                 InferenceEngine engine, KvModelConfig& modelConfig);

// Resolves a built-in model spec and validates requested engine capabilities.
// Returns StatusCode::UNSUPPORTED when the model, engine, or requested capability is unsupported.
Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        const ModelGeometrySpec*& outSpec);

}  // namespace kv
