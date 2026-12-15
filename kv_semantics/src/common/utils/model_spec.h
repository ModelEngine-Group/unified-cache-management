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
#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>
#include "kv_types.h"

namespace kv {

// vLLM-Ascend capability and layout metadata for a built-in model.
struct VllmEngineSpec {
    bool supportsLayerwise{false};
    // Explicit physical layer indices owning an active indexer (empty means all layers active).
    std::vector<std::uint32_t> indexerLayerIndices;
};

// SGLang capability metadata for a built-in model.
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
};

// Compressed KV source layer descriptor for DeepSeek-V4 models.
struct Dsv4KvSourceSpec {
    std::uint32_t layerId{0};
    std::uint32_t compressRatio{1};
    bool hasFoldedCandidate{false};
};

// Geometry for DeepSeek-V4 multi-ratio compressed + SWA models (e.g. DeepSeek-V4.1-Flash).
struct Dsv4GeometrySpec {
    std::uint32_t headDim{0};
    std::uint32_t indexHeadDim{0};
    std::vector<Dsv4KvSourceSpec> kvSources;
};

using ArchGeometrySpec = std::variant<DsaGeometrySpec, HybridKdaDsaGeometrySpec, Dsv4GeometrySpec>;

// Pure declarative model geometry and supported inference engines (Layer 1).
struct ModelGeometrySpec {
    std::uint32_t numHiddenLayers{0};
    std::uint32_t numNextnPredictLayers{0};
    ArchGeometrySpec geometry;
    VllmEngineSpec vllm;
    std::optional<SglangEngineSpec> sglang;
};

using KvClientConfigFieldHandler =
    std::function<void(const std::string& key, const std::string& value)>;

// Reads layout fields and forwards other fields to the runtime's config parser, if supplied.
// Unrecognized inference.engine values also reach the handler so the runtime can log its fallback.
Status ReadKvClientConfigFile(const std::string& configPath, KvClientConfig& outConfig,
                              const KvClientConfigFieldHandler& handleField = {},
                              std::vector<std::string>* outManualOrder = nullptr);

// Resolves a built-in model spec and validates requested engine capabilities.
// Returns StatusCode::UNSUPPORTED when the model, engine, or requested capability is unsupported.
Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        const ModelGeometrySpec*& outSpec);

}  // namespace kv
