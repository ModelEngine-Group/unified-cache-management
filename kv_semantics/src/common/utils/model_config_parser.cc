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
#include <fstream>
#include <string_view>
#include "model_spec.h"
#include "parser_common.h"

namespace kv {
namespace {

Status ParseModelConfigKey(std::string_view key, const std::string& val, KvModelConfig& modelConfig)
{
    // Common model.* keys.
    if (key == "model.name") {
        modelConfig.name = val;
        return Status::OK();
    }
    if (key == "model.base_kvns") {
        modelConfig.baseKvns = val;
        return Status::OK();
    }
    if (key == "model.block_size") {
        if (!TryParseConfigInteger(val, modelConfig.blockSize) || modelConfig.blockSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.block_size: " + val);
        }
        return Status::OK();
    }
    if (key == "model.kv_cache_dtype") {
        modelConfig.kvCacheDtype = val;
        return Status::OK();
    }
    if (key == "model.indexer_kv_dtype") {
        modelConfig.indexerKvDtype = val;
        return Status::OK();
    }
    if (key == "model.pp_size") {
        if (!TryParseConfigInteger(val, modelConfig.ppSize) || modelConfig.ppSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.pp_size: " + val);
        }
        return Status::OK();
    }
    if (key == "model.pp_layer_counts") {
        modelConfig.ppLayerCounts.clear();
        if (val.empty()) { return Status::OK(); }
        std::size_t start = 0;
        while (start <= val.size()) {
            const std::size_t comma = val.find(',', start);
            const std::string token = TrimConfigValue(
                comma == std::string::npos ? val.substr(start) : val.substr(start, comma - start));
            std::uint32_t layers = 0;
            if (!TryParseConfigInteger(token, layers) || layers == 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid model.pp_layer_counts entry: " + token);
            }
            modelConfig.ppLayerCounts.push_back(layers);
            if (comma == std::string::npos) { break; }
            start = comma + 1;
        }
        return Status::OK();
    }
    if (key == "model.tp_size") {
        if (!TryParseConfigInteger(val, modelConfig.tpSize) || modelConfig.tpSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.tp_size: " + val);
        }
        return Status::OK();
    }

    if (key == "model.mtp_layers") {
        if (!TryParseConfigInteger(val, modelConfig.mtpLayers)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.mtp_layers: " + val);
        }
        return Status::OK();
    }
    if (key == "model.use_layerwise") {
        if (!TryParseConfigBool(val, modelConfig.useLayerwise)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.use_layerwise: " + val);
        }
        return Status::OK();
    }

    // vLLM-Ascend exclusive model.vllm.* keys.
    if (key == "model.vllm.device_type") {
        modelConfig.vllm.deviceType = val;
        return Status::OK();
    }
    if (key == "model.vllm.num_speculative_tokens") {
        if (!TryParseConfigInteger(val, modelConfig.vllm.numSpeculativeTokens)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.num_speculative_tokens: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.mamba_cache_dtype") {
        modelConfig.vllm.mambaCacheDtype = val;
        return Status::OK();
    }
    if (key == "model.vllm.layerwise_max_transfer_bytes") {
        if (!TryParseConfigInteger(val, modelConfig.vllm.layerwiseMaxTransferBytes)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.layerwise_max_transfer_bytes: " + val);
        }
        return Status::OK();
    }
    // SGLang exclusive model.sglang.* keys.
    if (key == "model.sglang.attention_backend") {
        modelConfig.sglang.attentionBackend = val;
        return Status::OK();
    }
    if (key == "model.sglang.kv_layout") {
        modelConfig.sglang.kvLayout = val;
        return Status::OK();
    }
    if (key == "model.sglang.draft_kv_dtype") {
        modelConfig.sglang.draftKvDtype = val;
        return Status::OK();
    }
    if (key == "model.sglang.enable_encoder_swa_bounded_replay") {
        if (!TryParseConfigBool(val, modelConfig.sglang.enableEncoderSwaBoundedReplay)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.sglang.enable_encoder_swa_bounded_replay: " + val);
        }
        return Status::OK();
    }

    return Status::Error(StatusCode::INVALID_ARGUMENT,
                         "unrecognized model configuration key: " + std::string(key));
}

Status ParseNamespaceValueSizes(const std::string& value,
                                std::unordered_map<std::string, std::size_t>& outSizes,
                                std::vector<std::string>* outOrder)
{
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::string entry = TrimConfigValue(
            comma == std::string::npos ? value.substr(start) : value.substr(start, comma - start));
        if (!entry.empty()) {
            const std::size_t colon = entry.rfind(':');
            const std::string namespaceName = colon == std::string::npos
                                                  ? std::string{}
                                                  : TrimConfigValue(entry.substr(0, colon));
            const std::string sizeStr = colon == std::string::npos
                                            ? std::string{}
                                            : TrimConfigValue(entry.substr(colon + 1));
            std::size_t bytes = 0;
            if (namespaceName.empty() || !TryParseConfigInteger(sizeStr, bytes) || bytes == 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid namespace size: " + entry);
            }
            if (!outSizes.emplace(namespaceName, bytes).second) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "duplicate namespace: " + namespaceName);
            }
            if (outOrder != nullptr) { outOrder->push_back(namespaceName); }
        }
        if (comma == std::string::npos) { break; }
        start = comma + 1;
    }
    return Status::OK();
}

}  // namespace

Status ReadKvClientConfigFile(const std::string& configPath, KvClientConfig& outConfig,
                              const KvClientConfigFieldHandler& handleField,
                              std::vector<std::string>* outManualOrder)
{
    std::ifstream file(configPath);
    if (!file.is_open()) {
        return Status::Error(StatusCode::NOT_FOUND, "failed to open config file: " + configPath);
    }

    outConfig = KvClientConfig{};
    if (outManualOrder != nullptr) { outManualOrder->clear(); }
    bool hasModelConfig = false;
    bool hasVllmConfig = false;
    bool hasSglangConfig = false;

    std::string line;
    while (std::getline(file, line)) {
        const std::string trimmed = TrimConfigValue(line);
        if (trimmed.empty() || trimmed[0] == '#') { continue; }
        const std::size_t eq = trimmed.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string key = TrimConfigValue(trimmed.substr(0, eq));
        const std::string val = TrimConfigValue(trimmed.substr(eq + 1));

        if (key == "inference.engine") {
            if (val == "vllm_ascend") {
                outConfig.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
            } else if (val == "sglang") {
                outConfig.keyResolution.engine = InferenceEngine::SGLANG;
            } else {
                outConfig.keyResolution.engine = InferenceEngine::GENERIC;
                if (val != "generic" && handleField) { handleField(key, val); }
            }
            continue;
        }
        if (key == "client.namespace_value_sizes") {
            auto status =
                ParseNamespaceValueSizes(val, outConfig.namespaceValueSizes, outManualOrder);
            if (!status.ok()) { return status; }
            continue;
        }

        if (key.rfind("model.", 0) == 0) {
            hasModelConfig = true;
            if (key.rfind("model.vllm.", 0) == 0) {
                hasVllmConfig = true;
            } else if (key.rfind("model.sglang.", 0) == 0) {
                hasSglangConfig = true;
            }
            auto status = ParseModelConfigKey(key, val, outConfig.modelConfig);
            if (!status.ok()) { return status; }
            continue;
        }
        if (handleField) { handleField(key, val); }
    }

    if (!hasModelConfig) { return Status::OK(); }
    const auto& model = outConfig.modelConfig;
    if (model.ppSize > 1 && model.ppLayerCounts.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.pp_layer_counts is required when model.pp_size > 1");
    }
    if (!model.ppLayerCounts.empty() && model.ppLayerCounts.size() != model.ppSize) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.pp_layer_counts length must match model.pp_size");
    }
    const auto engine = outConfig.keyResolution.engine;
    if (!model.Enabled()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.name is required when model.* configuration keys are set");
    }
    if (engine == InferenceEngine::VLLM_ASCEND && hasSglangConfig) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.sglang.* keys cannot be set when inference.engine=vllm_ascend");
    }
    if (engine == InferenceEngine::SGLANG && hasVllmConfig) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.vllm.* keys cannot be set when inference.engine=sglang");
    }
    if (engine != InferenceEngine::VLLM_ASCEND && engine != InferenceEngine::SGLANG) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.* layout configuration requires inference.engine=vllm_ascend "
                             "or sglang");
    }
    return Status::OK();
}

}  // namespace kv
