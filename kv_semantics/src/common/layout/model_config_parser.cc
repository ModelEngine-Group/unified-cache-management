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
#include <string_view>
#include <utility>
#include "model_spec.h"
#include "parser_common.h"

namespace kv {

namespace {

constexpr std::pair<std::string_view, AscendDeviceType> kAscendDeviceTypes[] = {
    {"a2", AscendDeviceType::A2},
    {"a3", AscendDeviceType::A3},
    {"a5", AscendDeviceType::A5},
};

constexpr std::pair<std::string_view, CacheDtype> kCacheDtypes[] = {
    {"",                   CacheDtype::UNSPECIFIED       },
    {"bf16",               CacheDtype::BF16              },
    {"bfloat16",           CacheDtype::BF16              },
    {"fp16",               CacheDtype::FP16              },
    {"float16",            CacheDtype::FP16              },
    {"int8",               CacheDtype::INT8              },
    {"c8",                 CacheDtype::C8                },
    {"fp8",                CacheDtype::FP8               },
    {"fp8_e4m3",           CacheDtype::FP8_E4M3          },
    {"fp4",                CacheDtype::FP4               },
    {"mxfp4",              CacheDtype::MXFP4             },
    {"c4",                 CacheDtype::MXFP4             },
    {"turboquant_4bit_nc", CacheDtype::TURBOQUANT_4BIT_NC},
};

constexpr std::pair<std::string_view, MambaCacheDtype> kMambaCacheDtypes[] = {
    {"",         MambaCacheDtype::AUTO},
    {"auto",     MambaCacheDtype::AUTO},
    {"bf16",     MambaCacheDtype::BF16},
    {"bfloat16", MambaCacheDtype::BF16},
    {"fp32",     MambaCacheDtype::FP32},
    {"float32",  MambaCacheDtype::FP32},
};

constexpr std::pair<std::string_view, SglangKvLayout> kSglangKvLayouts[] = {
    {"",            SglangKvLayout::UNSPECIFIED},
    {"v4",          SglangKvLayout::V4         },
    {"v41",         SglangKvLayout::V41        },
    {"v41_new",     SglangKvLayout::V41_NEW    },
    {"v41_fp4",     SglangKvLayout::V41_FP4    },
    {"v41_fp4_new", SglangKvLayout::V41_FP4_NEW},
    {"v41_fp8",     SglangKvLayout::V41_FP8    },
    {"v41_fp8_new", SglangKvLayout::V41_FP8_NEW},
    {"uniform_fp8", SglangKvLayout::UNIFORM_FP8},
};

constexpr std::pair<std::string_view, SglangAttentionBackend> kSglangAttentionBackends[] = {
    {"",                      SglangAttentionBackend::FLASHMLA             },
    {"flashmla",              SglangAttentionBackend::FLASHMLA             },
    {"flashmla_kv",           SglangAttentionBackend::FLASHMLA_KV          },
    {"flashmla_auto",         SglangAttentionBackend::FLASHMLA_AUTO        },
    {"flashmla_sparse",       SglangAttentionBackend::FLASHMLA_SPARSE      },
    {"flashmla_sparse_q8",    SglangAttentionBackend::FLASHMLA_SPARSE_Q8   },
    {"flashmla_mega",         SglangAttentionBackend::FLASHMLA_MEGA        },
    {"flashinfer_sparse_mla", SglangAttentionBackend::FLASHINFER_SPARSE_MLA},
    {"triton_sparse_mla",     SglangAttentionBackend::TRITON_SPARSE_MLA    },
    {"fa3",                   SglangAttentionBackend::FA3                  },
    {"tilelang",              SglangAttentionBackend::TILELANG             },
    {"trtllm",                SglangAttentionBackend::TRTLLM               },
};

template <typename T, std::size_t N>
Status ParseEnum(const std::string& key, const std::string& value,
                 const std::pair<std::string_view, T> (&options)[N], T& result)
{
    const auto normalized = ToLower(value);
    for (const auto& [name, option] : options) {
        if (name == normalized) {
            result = option;
            return Status::OK();
        }
    }
    return Status::Error(StatusCode::UNSUPPORTED, "unsupported " + key + ": " + value);
}

Status ParseModelConfigField(const std::string& key, const std::string& val,
                             KvModelConfig& modelConfig)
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
        if (!TryParseConfigInteger(val, modelConfig.blockSize)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.block_size: " + val);
        }
        return Status::OK();
    }
    if (key == "model.kv_cache_dtype") {
        return ParseEnum(key, val, kCacheDtypes, modelConfig.kvCacheDtype);
    }
    if (key == "model.indexer_kv_dtype") {
        return ParseEnum(key, val, kCacheDtypes, modelConfig.indexerKvDtype);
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
        return ParseEnum(key, val, kAscendDeviceTypes, modelConfig.vllm.deviceType);
    }
    if (key == "model.vllm.num_speculative_tokens") {
        if (!TryParseConfigInteger(val, modelConfig.vllm.numSpeculativeTokens)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.num_speculative_tokens: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.mamba_cache_dtype") {
        return ParseEnum(key, val, kMambaCacheDtypes, modelConfig.vllm.mambaCacheDtype);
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
        return ParseEnum(key, val, kSglangAttentionBackends, modelConfig.sglang.attentionBackend);
    }
    if (key == "model.sglang.kv_layout") {
        return ParseEnum(key, val, kSglangKvLayouts, modelConfig.sglang.kvLayout);
    }
    if (key == "model.sglang.draft_kv_dtype") {
        return ParseEnum(key, val, kCacheDtypes, modelConfig.sglang.draftKvDtype);
    }
    if (key == "model.sglang.enable_encoder_swa_bounded_replay") {
        if (!TryParseConfigBool(val, modelConfig.sglang.enableEncoderSwaBoundedReplay)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.sglang.enable_encoder_swa_bounded_replay: " + val);
        }
        return Status::OK();
    }

    return Status::Error(StatusCode::INVALID_ARGUMENT,
                         "unrecognized model configuration key: " + key);
}

Status ValidateModelConfig(const KvModelConfig& model)
{
    if (!model.Enabled()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.name is required when model.* configuration keys are set");
    }
    if (model.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    if (model.blockSize == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.block_size must be positive");
    }
    if (model.ppSize > 1 && model.ppLayerCounts.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.pp_layer_counts is required when model.pp_size > 1");
    }
    if (!model.ppLayerCounts.empty() && model.ppLayerCounts.size() != model.ppSize) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.pp_layer_counts length must match model.pp_size");
    }
    return Status::OK();
}

}  // namespace

Status BuildModelConfigFromAttrs(const std::unordered_map<std::string, std::string>& attrs,
                                 InferenceEngine engine, KvModelConfig& modelConfig)
{
    KvModelConfig model;
    bool hasModelFields = false;
    for (const auto& [key, value] : attrs) {
        if (key.rfind("model.", 0) != 0) { continue; }
        hasModelFields = true;
        if (engine == InferenceEngine::VLLM_ASCEND && key.rfind("model.sglang.", 0) == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 key + " cannot be set when inference.engine=vllm_ascend");
        }
        if (engine == InferenceEngine::SGLANG && key.rfind("model.vllm.", 0) == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 key + " cannot be set when inference.engine=sglang");
        }
        auto status = ParseModelConfigField(key, value, model);
        if (!status.ok()) { return status; }
    }
    if (hasModelFields) {
        auto status = ValidateModelConfig(model);
        if (!status.ok()) { return status; }
    }
    modelConfig = std::move(model);
    return Status::OK();
}

}  // namespace kv
