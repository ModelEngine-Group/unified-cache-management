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
#include "model_spec_loader.h"
#include <algorithm>
#include <cctype>
#include <dlfcn.h>
#include <filesystem>
#include <unordered_set>
#include <utility>
#include "json_utils.h"

namespace kv {
namespace {

std::string ToLower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

Status ValidateAllowedKeys(const JsonObject& obj, const std::string& context,
                           const std::unordered_set<std::string>& allowedKeys)
{
    for (const auto& [key, value] : obj) {
        (void)value;
        if (allowedKeys.find(key) == allowedKeys.end()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "unsupported field '" + key + "' in " + context);
        }
    }
    return Status::OK();
}

Status ParseEngineCapability(const std::string& modelName, const std::string& engineName,
                             std::uint32_t numHiddenLayers, const JsonValue& node,
                             EngineCapabilitySpec& outSpec)
{
    if (node.type != JsonValue::Type::OBJECT) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "engine entry '" + engineName + "' for model '" + modelName + "' must be an object");
    }
    static const std::unordered_set<std::string> kEngineKeys = {
        "supports_layerwise", "supports_direct_linker", "indexer_layer_indices"};
    auto status = ValidateAllowedKeys(
        node.objectValue, "engine '" + engineName + "' of model '" + modelName + "'", kEngineKeys);
    if (!status.ok()) { return status; }

    outSpec = EngineCapabilitySpec{};
    status = TryGetField(node.objectValue, "supports_layerwise", outSpec.supportsLayerwise);
    if (!status.ok()) { return status; }
    status = TryGetField(node.objectValue, "supports_direct_linker", outSpec.supportsDirectLinker);
    if (!status.ok()) { return status; }
    status = TryGetField(node.objectValue, "indexer_layer_indices", outSpec.indexerLayerIndices);
    if (!status.ok()) { return status; }
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(outSpec.indexerLayerIndices.size());
    for (const std::uint32_t layer : outSpec.indexerLayerIndices) {
        if (layer >= numHiddenLayers) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "indexer_layer_indices contains out-of-range layer " +
                                     std::to_string(layer) + " for model '" + modelName + "'");
        }
        if (!seen.insert(layer).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "indexer_layer_indices contains duplicate layer " +
                                     std::to_string(layer) + " for model '" + modelName + "'");
        }
    }
    return Status::OK();
}

Status ParseDsaFields(const JsonObject& obj, DsaGeometrySpec& outGeom)
{
    outGeom = DsaGeometrySpec{};
    auto status = TryGetField(obj, "kv_lora_rank", outGeom.kvLoraRank);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "qk_rope_head_dim", outGeom.qkRopeHeadDim);
    if (!status.ok()) { return status; }
    return TryGetField(obj, "index_head_dim", outGeom.indexHeadDim);
}

Status ParseDsaGeometry(const std::string& rawName, const JsonObject& obj,
                        ArchGeometrySpec& outGeometry)
{
    static const std::unordered_set<std::string> kAllowedKeys = {
        "arch",          "num_hidden_layers", "num_nextn_predict_layers",
        "engines",       "kv_lora_rank",      "qk_rope_head_dim",
        "index_head_dim"};
    auto status = ValidateAllowedKeys(obj, "dsa model '" + rawName + "'", kAllowedKeys);
    if (!status.ok()) { return status; }

    DsaGeometrySpec geom;
    status = ParseDsaFields(obj, geom);
    if (!status.ok()) { return status; }
    outGeometry = std::move(geom);
    return Status::OK();
}

Status ParseHybridKdaDsaGeometry(const std::string& rawName, std::uint32_t numHiddenLayers,
                                 const JsonObject& obj, ArchGeometrySpec& outGeometry)
{
    static const std::unordered_set<std::string> kAllowedKeys = {"arch",
                                                                 "num_hidden_layers",
                                                                 "num_nextn_predict_layers",
                                                                 "engines",
                                                                 "kv_lora_rank",
                                                                 "qk_rope_head_dim",
                                                                 "index_head_dim",
                                                                 "index_kpool",
                                                                 "linear_num_heads",
                                                                 "linear_head_dim",
                                                                 "linear_conv_kernel_dim",
                                                                 "full_attn_layer_ids",
                                                                 "linear_layer_ids"};
    auto status = ValidateAllowedKeys(obj, "hybrid_kda_dsa model '" + rawName + "'", kAllowedKeys);
    if (!status.ok()) { return status; }

    HybridKdaDsaGeometrySpec geom;
    status = ParseDsaFields(obj, geom.dsa);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "index_kpool", geom.indexKpool);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "linear_num_heads", geom.linearNumHeads);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "linear_head_dim", geom.linearHeadDim);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "linear_conv_kernel_dim", geom.linearConvKernelDim);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "full_attn_layer_ids", geom.fullAttnLayerIds);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "linear_layer_ids", geom.linearLayerIds);
    if (!status.ok()) { return status; }

    std::unordered_set<std::uint32_t> seenLayers;
    seenLayers.reserve(geom.fullAttnLayerIds.size() + geom.linearLayerIds.size());
    auto validateLayerList = [&](const std::vector<std::uint32_t>& layers,
                                 const char* fieldName) -> Status {
        for (const std::uint32_t layer : layers) {
            if (layer >= numHiddenLayers) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     std::string(fieldName) + " contains out-of-range layer " +
                                         std::to_string(layer) + " for model '" + rawName + "'");
            }
            if (!seenLayers.insert(layer).second) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     std::string(fieldName) +
                                         " contains duplicate or overlapping layer " +
                                         std::to_string(layer) + " for model '" + rawName + "'");
            }
        }
        return Status::OK();
    };
    status = validateLayerList(geom.fullAttnLayerIds, "full_attn_layer_ids");
    if (!status.ok()) { return status; }
    status = validateLayerList(geom.linearLayerIds, "linear_layer_ids");
    if (!status.ok()) { return status; }
    if (seenLayers.size() != numHiddenLayers) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "full_attn_layer_ids and linear_layer_ids must partition all num_hidden_layers "
            "for model '" +
                rawName + "'");
    }

    outGeometry = std::move(geom);
    return Status::OK();
}

Status ParseDsv4Geometry(const std::string& rawName, std::uint32_t numHiddenLayers,
                         const JsonObject& obj, ArchGeometrySpec& outGeometry)
{
    static const std::unordered_set<std::string> kAllowedKeys = {"arch",
                                                                 "num_hidden_layers",
                                                                 "num_nextn_predict_layers",
                                                                 "engines",
                                                                 "head_dim",
                                                                 "index_head_dim",
                                                                 "compress_ratios",
                                                                 "kv_source_layer_ids",
                                                                 "candidate_source_layer_id"};
    auto status = ValidateAllowedKeys(obj, "dsv4 model '" + rawName + "'", kAllowedKeys);
    if (!status.ok()) { return status; }

    Dsv4GeometrySpec geom;
    status = TryGetField(obj, "head_dim", geom.headDim);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "index_head_dim", geom.indexHeadDim);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "compress_ratios", geom.compressRatios);
    if (!status.ok()) { return status; }
    status = TryGetField(obj, "kv_source_layer_ids", geom.kvSourceLayerIds);
    if (!status.ok()) { return status; }
    if (geom.compressRatios.size() != numHiddenLayers || geom.kvSourceLayerIds.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "dsv4 model '" + rawName +
                                 "' requires one compress_ratio per hidden layer and "
                                 "kv_source_layer_ids");
    }

    std::unordered_set<std::uint32_t> kvSourceSet;
    kvSourceSet.reserve(geom.kvSourceLayerIds.size());
    for (const std::uint32_t layer : geom.kvSourceLayerIds) {
        if (layer >= numHiddenLayers) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_source_layer_ids contains out-of-range layer " +
                                     std::to_string(layer) + " for model '" + rawName + "'");
        }
        if (!kvSourceSet.insert(layer).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_source_layer_ids contains duplicate layer " +
                                     std::to_string(layer) + " for model '" + rawName + "'");
        }
        if (geom.compressRatios[layer] == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_source_layer_id " + std::to_string(layer) +
                                     " must have compress_ratio > 0 for model '" + rawName + "'");
        }
    }

    if (obj.find("candidate_source_layer_id") != obj.end()) {
        std::uint32_t candidateLayer = 0;
        status = TryGetField(obj, "candidate_source_layer_id", candidateLayer);
        if (!status.ok()) { return status; }
        if (candidateLayer >= numHiddenLayers) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "candidate_source_layer_id out of range for model '" + rawName + "'");
        }
        if (kvSourceSet.find(candidateLayer) == kvSourceSet.end()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "candidate_source_layer_id " + std::to_string(candidateLayer) +
                                     " must be listed in kv_source_layer_ids for model '" +
                                     rawName + "'");
        }
        geom.candidateSourceLayerId = candidateLayer;
    }

    outGeometry = std::move(geom);
    return Status::OK();
}

Status ParseModelEntry(const std::string& rawName, const JsonValue& node,
                       ModelGeometrySpec& outSpec)
{
    if (node.type != JsonValue::Type::OBJECT) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model entry '" + rawName + "' must be a JSON object");
    }
    outSpec = ModelGeometrySpec{};
    outSpec.name = ToLower(rawName);

    std::string rawArch;
    auto status = GetField(node.objectValue, "arch", rawArch);
    if (!status.ok()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model '" + rawName + "' requires a non-empty string 'arch'");
    }
    outSpec.arch = ToLower(std::move(rawArch));

    status = TryGetField(node.objectValue, "num_hidden_layers", outSpec.numHiddenLayers);
    if (!status.ok()) { return status; }
    if (outSpec.numHiddenLayers == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model '" + rawName + "' requires num_hidden_layers > 0");
    }
    status =
        TryGetField(node.objectValue, "num_nextn_predict_layers", outSpec.numNextnPredictLayers);
    if (!status.ok()) { return status; }

    if (outSpec.arch == "dsa") {
        status = ParseDsaGeometry(rawName, node.objectValue, outSpec.geometry);
    } else if (outSpec.arch == "hybrid_kda_dsa") {
        status = ParseHybridKdaDsaGeometry(rawName, outSpec.numHiddenLayers, node.objectValue,
                                           outSpec.geometry);
    } else if (outSpec.arch == "dsv4") {
        status =
            ParseDsv4Geometry(rawName, outSpec.numHiddenLayers, node.objectValue, outSpec.geometry);
    } else {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "unsupported model arch '" + outSpec.arch + "' for model '" + rawName + "'");
    }
    if (!status.ok()) { return status; }

    const auto enginesIt = node.objectValue.find("engines");
    if (enginesIt == node.objectValue.end() || enginesIt->second.type != JsonValue::Type::OBJECT ||
        enginesIt->second.objectValue.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model '" + rawName + "' must declare a non-empty 'engines' object");
    }
    for (const auto& [engineKey, engineNode] : enginesIt->second.objectValue) {
        EngineCapabilitySpec engineSpec;
        status = ParseEngineCapability(rawName, engineKey, outSpec.numHiddenLayers, engineNode,
                                       engineSpec);
        if (!status.ok()) { return status; }
        const std::string normalizedKey = ToLower(engineKey);
        if (!outSpec.engines.emplace(normalizedKey, std::move(engineSpec)).second) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "duplicate engine key '" + engineKey + "' for model '" + rawName + "'");
        }
    }
    return Status::OK();
}

Status EngineToKey(InferenceEngine engine, std::string& outEngineKey)
{
    switch (engine) {
        case InferenceEngine::VLLM_ASCEND: outEngineKey = "vllm_ascend"; return Status::OK();
        case InferenceEngine::SGLANG: outEngineKey = "sglang"; return Status::OK();
        default:
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model offset mapping requires inference.engine=vllm_ascend or sglang");
    }
}

Status ValidateEngineCapabilities(InferenceEngine engine, const KvModelConfig& modelConfig,
                                  const EngineCapabilitySpec& engineSpec)
{
    if (engine == InferenceEngine::VLLM_ASCEND) {
        if (modelConfig.vllm.useLayerwise && !engineSpec.supportsLayerwise) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "model '" + modelConfig.name +
                                     "' does not support vllm_ascend layerwise "
                                     "(set model.vllm.use_layerwise=false for bulk mode)");
        }
        return Status::OK();
    }
    if (engine == InferenceEngine::SGLANG) {
        if (!modelConfig.sglang.useDirectLinker) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "sglang model offset mapping currently requires "
                                 "model.sglang.use_direct_linker=true");
        }
        if (!engineSpec.supportsDirectLinker) {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "model '" + modelConfig.name + "' does not support sglang direct_linker");
        }
        return Status::OK();
    }
    return Status::Error(StatusCode::INVALID_ARGUMENT, "unsupported inference engine");
}

}  // namespace

Status ResolveDefaultModelConfigsPath(std::string& outPath)
{
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    auto appendBaseDir = [&candidates](const fs::path& baseDir) {
        if (baseDir.empty()) { return; }
        candidates.push_back(baseDir / "config" / "model-configs.json");
        candidates.push_back(baseDir / ".." / "config" / "model-configs.json");
        candidates.push_back(baseDir / ".." / ".." / "kv_semantics" / "config" /
                             "model-configs.json");
    };

    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&ResolveDefaultModelConfigsPath), &info) != 0 &&
        info.dli_fname != nullptr && info.dli_fname[0] != '\0') {
        const fs::path modulePath(info.dli_fname);
        appendBaseDir(modulePath.parent_path());
        if (!modulePath.is_absolute()) {
            std::error_code ec;
            const fs::path exePath = fs::read_symlink("/proc/self/exe", ec);
            if (!ec && !exePath.empty()) { appendBaseDir(exePath.parent_path()); }
        }
    }

    for (const auto& candidate : candidates) {
        std::error_code ec;
        if (fs::is_regular_file(candidate, ec) && !ec) {
            const fs::path canonical = fs::weakly_canonical(candidate, ec);
            outPath = ec ? candidate.string() : canonical.string();
            return Status::OK();
        }
    }

    return Status::Error(
        StatusCode::NOT_FOUND,
        "packaged config/model-configs.json not found relative to the hosting binary");
}

Status LoadModelSpecsFromFile(const std::string& filePath, ModelSpecRegistry& registry)
{
    JsonValue root;
    auto status = ParseJsonFile(filePath, root);
    if (!status.ok()) { return status; }
    if (root.type != JsonValue::Type::OBJECT) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model-configs.json root must be a JSON object");
    }

    ModelSpecRegistry parsed;
    for (const auto& [modelName, modelNode] : root.objectValue) {
        ModelGeometrySpec spec;
        status = ParseModelEntry(modelName, modelNode, spec);
        if (!status.ok()) { return status; }
        if (!parsed.emplace(spec.name, std::move(spec)).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "duplicate model name in model-configs.json: " + modelName);
        }
    }
    registry = std::move(parsed);
    return Status::OK();
}

Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        ModelGeometrySpec& outSpec, EngineCapabilitySpec& outEngineSpec,
                        const std::string& specsFileOverride)
{
    if (!modelConfig.Enabled()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.name is required");
    }

    std::string engineKey;
    auto status = EngineToKey(engine, engineKey);
    if (!status.ok()) { return status; }

    std::string specsPath = specsFileOverride;
    if (specsPath.empty()) {
        status = ResolveDefaultModelConfigsPath(specsPath);
        if (!status.ok()) { return status; }
    }

    ModelSpecRegistry registry;
    status = LoadModelSpecsFromFile(specsPath, registry);
    if (!status.ok()) { return status; }

    const std::string normalizedName = ToLower(modelConfig.name);
    const auto specIt = registry.find(normalizedName);
    if (specIt == registry.end()) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "model '" + modelConfig.name + "' is not in the whitelisted config/model-configs.json");
    }

    const auto engineIt = specIt->second.engines.find(engineKey);
    if (engineIt == specIt->second.engines.end()) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "engine '" + engineKey + "' is not supported for model '" + modelConfig.name + "'");
    }

    status = ValidateEngineCapabilities(engine, modelConfig, engineIt->second);
    if (!status.ok()) { return status; }

    outSpec = specIt->second;
    outEngineSpec = engineIt->second;
    return Status::OK();
}

}  // namespace kv
