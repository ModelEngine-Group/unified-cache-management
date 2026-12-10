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
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>
#include "kv_types.h"

namespace kv {

// Per-engine orthogonal capability flags and layout metadata declared in model-configs.json.
// Presence of an engine entry implies baseline (bulk) support for vllm_ascend; orthogonal
// capabilities such as layerwise or direct_linker are gated explicitly by boolean flags.
struct EngineCapabilitySpec {
    bool supportsLayerwise{false};
    bool supportsDirectLinker{false};
    // Explicit physical layer indices owning an active indexer (empty means all layers active).
    std::vector<std::uint32_t> indexerLayerIndices;
};

// Geometry for pure DSA / MLA models (e.g. GLM-5.2, GLM-5.3).
struct DsaGeometrySpec {
    std::uint32_t kvLoraRank{0};
    std::uint32_t qkRopeHeadDim{0};
    std::uint32_t indexHeadDim{0};
};

// Geometry for hybrid KDA linear + NoPE DSA models (e.g. GLM-5.3-Flash).
struct HybridKdaDsaGeometrySpec {
    DsaGeometrySpec dsa;
    std::uint32_t indexKpool{1};
    std::uint32_t linearNumHeads{0};
    std::uint32_t linearHeadDim{0};
    std::uint32_t linearConvKernelDim{0};
    std::vector<std::uint32_t> fullAttnLayerIds;
    std::vector<std::uint32_t> linearLayerIds;
};

// Geometry for DeepSeek-V4 multi-ratio compressed + SWA models (e.g. DeepSeek-V4.1-Flash).
struct Dsv4GeometrySpec {
    std::uint32_t headDim{0};
    std::uint32_t indexHeadDim{0};
    std::vector<std::uint32_t> compressRatios;
    std::vector<std::uint32_t> kvSourceLayerIds;
    std::optional<std::uint32_t> candidateSourceLayerId;
};

using ArchGeometrySpec =
    std::variant<DsaGeometrySpec, HybridKdaDsaGeometrySpec, Dsv4GeometrySpec>;

// Pure declarative model architecture, geometry, and supported engines (Layer 1).
struct ModelGeometrySpec {
    std::string name;
    std::string arch;  // Explicit KV architecture family: "dsa" / "hybrid_kda_dsa" / "dsv4"
    std::uint32_t numHiddenLayers{0};
    std::uint32_t numNextnPredictLayers{0};
    ArchGeometrySpec geometry;
    std::unordered_map<std::string, EngineCapabilitySpec> engines;
};

using ModelSpecRegistry = std::unordered_map<std::string, ModelGeometrySpec>;

// Resolves the packaged config/model-configs.json path relative to the hosting binary or library.
Status ResolveDefaultModelConfigsPath(std::string& outPath);

// Parses a model-configs.json file into an in-memory registry.
Status LoadModelSpecsFromFile(const std::string& filePath, ModelSpecRegistry& registry);

// Resolves a whitelisted model and validates orthogonal engine capabilities.
// Returns StatusCode::UNSUPPORTED when the model, engine, or requested capability is unsupported.
Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        ModelGeometrySpec& outSpec, EngineCapabilitySpec& outEngineSpec,
                        const std::string& specsFileOverride = "");

}  // namespace kv
