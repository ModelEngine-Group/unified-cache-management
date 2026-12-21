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
#include <cstdio>
#include <fstream>
#include <gtest/gtest.h>
#include <utility>

namespace kv {
namespace {

TEST(ModelSpecTest, ResolvesBuiltInGeometryAndEngineCapabilities)
{
    KvModelConfig cfg;
    const ModelGeometrySpec* spec = nullptr;

    cfg.name = "GLM-5.2";
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).ok());
    ASSERT_NE(spec, nullptr);
    EXPECT_EQ(spec->numHiddenLayers, 78U);
    ASSERT_TRUE(std::holds_alternative<DsaGeometrySpec>(spec->geometry));
    EXPECT_EQ(std::get<DsaGeometrySpec>(spec->geometry).kvLoraRank, 512U);
    EXPECT_TRUE(spec->vllm.supportsLayerwise);
    EXPECT_EQ(spec->numNextnPredictLayers, 1U);
    ASSERT_EQ(spec->vllm.indexerLayerIndices.size(), 21U);
    EXPECT_EQ(spec->vllm.indexerLayerIndices[0], 0U);
    EXPECT_EQ(spec->vllm.indexerLayerIndices[3], 6U);
    EXPECT_EQ(spec->vllm.indexerLayerIndices[20], 74U);

    cfg.name = "glm-5.3";
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::SGLANG, cfg, spec).ok());
    ASSERT_NE(spec, nullptr);
    ASSERT_TRUE(spec->sglang.has_value());
    EXPECT_TRUE(spec->sglang->supportsDirectLinker);

    cfg.name = "glm-5.3-flash";
    cfg.useLayerwise = false;
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).ok());
    ASSERT_NE(spec, nullptr);
    ASSERT_TRUE(std::holds_alternative<HybridKdaDsaGeometrySpec>(spec->geometry));
    EXPECT_EQ(std::get<HybridKdaDsaGeometrySpec>(spec->geometry).fullAttnLayerIds.size(), 11U);
    EXPECT_FALSE(spec->sglang.has_value());
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::SGLANG, cfg, spec).code, StatusCode::UNSUPPORTED);
    EXPECT_EQ(spec, nullptr);

    cfg.mtpLayers = 1;
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).code,
              StatusCode::INVALID_ARGUMENT);
    cfg.vllm.numSpeculativeTokens = 7;
    EXPECT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).ok());
    cfg.mtpLayers = 0;
    cfg.vllm.numSpeculativeTokens = 0;
    cfg.name = "deepseek-v4.1-flash";
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).ok());
    ASSERT_NE(spec, nullptr);
    ASSERT_TRUE(std::holds_alternative<Dsv4GeometrySpec>(spec->geometry));
    EXPECT_EQ(spec->numHiddenLayers, 40U);
    EXPECT_EQ(spec->numNextnPredictLayers, 3U);
    EXPECT_FALSE(spec->vllm.supportsLayerwise);
    const auto& geometry = std::get<Dsv4GeometrySpec>(spec->geometry);
    ASSERT_EQ(geometry.kvSources.size(), 4U);
    EXPECT_EQ(geometry.kvSources[0].layerId, 2U);
    EXPECT_EQ(geometry.kvSources[0].compressRatio, 2U);
    EXPECT_FALSE(geometry.kvSources[0].hasFoldedCandidate);
    EXPECT_EQ(geometry.kvSources[3].layerId, 20U);
    EXPECT_EQ(geometry.kvSources[3].compressRatio, 1U);
    EXPECT_TRUE(geometry.kvSources[3].hasFoldedCandidate);
    cfg.useLayerwise = true;
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).code,
              StatusCode::UNSUPPORTED);
}

TEST(ModelSpecTest, RejectsUnknownModelAndInvalidOptions)
{
    KvModelConfig cfg;
    const ModelGeometrySpec* spec = nullptr;
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).code,
              StatusCode::INVALID_ARGUMENT);
    cfg.name = "unknown";
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).code,
              StatusCode::UNSUPPORTED);
    cfg.name = "glm-5.2";
    cfg.mtpLayers = 2;
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::SGLANG, cfg, spec).code,
              StatusCode::INVALID_ARGUMENT);
    cfg.mtpLayers = 0;
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::GENERIC, cfg, spec).code,
              StatusCode::INVALID_ARGUMENT);
}

TEST(ModelConfigTest, IgnoresUnrelatedAttrsAndResetsPreviousModel)
{
    KvModelConfig model;
    model.name = "glm-5.2";
    ASSERT_TRUE(BuildModelConfigFromAttrs(
                    {
                        {"view.config_path", "file"}
    },
                    InferenceEngine::GENERIC, model)
                    .ok());
    EXPECT_FALSE(model.Enabled());
}

TEST(ModelConfigTest, LoadFromFileKeepsLastModelValueForLayout)
{
    const std::string path = "kv-model-attrs.conf";
    std::ofstream(path) << "model.name=glm-5.2\nmodel.block_size=bad\nmodel.block_size=128\n"
                        << "model.block_size=256\ninference.engine=vllm_ascend\n";
    KvClientConfig cfg;
    auto status = KvClientConfig::LoadFromFile(path, cfg);
    std::remove(path.c_str());
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(cfg.attrs.at("model.block_size"), "256");
    KvModelConfig model;
    ASSERT_TRUE(BuildModelConfigFromAttrs(cfg.attrs, cfg.keyResolution.engine, model).ok());
    EXPECT_EQ(model.blockSize, 256U);
}

TEST(ModelConfigTest, ReadsVllmOptionsAndResolvesModel)
{
    KvModelConfig model;
    EXPECT_EQ(model.vllm.deviceType, "a5");
    const std::unordered_map<std::string, std::string> attrs = {
        {"model.name",                        "GLM-5.3-Flash"},
        {"model.base_kvns",                   "tenant-a"     },
        {"model.block_size",                  "128"          },
        {"model.kv_cache_dtype",              "bf16"         },
        {"model.indexer_kv_dtype",            "bf16"         },
        {"model.tp_size",                     "8"            },
        {"model.use_layerwise",               "false"        },
        {"model.vllm.device_type",            "a2"           },
        {"model.mtp_layers",                  "1"            },
        {"model.vllm.num_speculative_tokens", "2"            },
        {"model.vllm.mamba_cache_dtype",      "float32"      }
    };
    ASSERT_TRUE(BuildModelConfigFromAttrs(attrs, InferenceEngine::VLLM_ASCEND, model).ok());
    EXPECT_EQ(model.baseKvns, "tenant-a");
    EXPECT_EQ(model.blockSize, 128U);
    EXPECT_EQ(model.kvCacheDtype, "bf16");
    EXPECT_EQ(model.indexerKvDtype, "bf16");
    EXPECT_EQ(model.tpSize, 8U);
    EXPECT_FALSE(model.useLayerwise);
    EXPECT_EQ(model.vllm.deviceType, "a2");
    EXPECT_EQ(model.mtpLayers, 1U);
    EXPECT_EQ(model.vllm.numSpeculativeTokens, 2U);
    EXPECT_EQ(model.vllm.mambaCacheDtype, "float32");
    const ModelGeometrySpec* spec = nullptr;
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, model, spec).ok());
    EXPECT_TRUE(std::holds_alternative<HybridKdaDsaGeometrySpec>(spec->geometry));
}

TEST(ModelConfigTest, ReadsSglangDraftAndPipelineOptions)
{
    KvModelConfig model;
    const std::unordered_map<std::string, std::string> attrs = {
        {"model.name",                     "glm-5.2"},
        {"model.pp_layer_counts",          "40, 38" },
        {"model.pp_size",                  "2"      },
        {"model.sglang.attention_backend", "trtllm" },
        {"model.mtp_layers",               "1"      },
        {"model.sglang.draft_kv_dtype",    "bf16"   }
    };
    ASSERT_TRUE(BuildModelConfigFromAttrs(attrs, InferenceEngine::SGLANG, model).ok());
    EXPECT_EQ(model.ppSize, 2U);
    EXPECT_EQ(model.ppLayerCounts, (std::vector<std::uint32_t>{40, 38}));
    EXPECT_EQ(model.sglang.attentionBackend, "trtllm");
    EXPECT_EQ(model.sglang.draftKvDtype, "bf16");
}

TEST(ModelConfigTest, ReadsDeepSeekLayoutSeparatelyFromDtype)
{
    KvModelConfig model;
    const std::unordered_map<std::string, std::string> attrs = {
        {"model.name",                                     "deepseek-v4.1-flash"},
        {"model.kv_cache_dtype",                           "fp8_e4m3"           },
        {"model.sglang.kv_layout",                         "v41_fp8_new"        },
        {"model.sglang.enable_encoder_swa_bounded_replay", "true"               }
    };
    ASSERT_TRUE(BuildModelConfigFromAttrs(attrs, InferenceEngine::SGLANG, model).ok());
    EXPECT_EQ(model.kvCacheDtype, "fp8_e4m3");
    EXPECT_EQ(model.sglang.kvLayout, "v41_fp8_new");
    EXPECT_TRUE(model.sglang.enableEncoderSwaBoundedReplay);
}

TEST(ModelConfigTest, RejectsMissingNameAndExplicitOptionsForAnotherEngine)
{
    KvModelConfig model;
    std::unordered_map<std::string, std::string> attrs = {
        {"model.block_size", "64"}
    };
    EXPECT_EQ(BuildModelConfigFromAttrs(attrs, InferenceEngine::SGLANG, model).code,
              StatusCode::INVALID_ARGUMENT);
    attrs["model.name"] = "glm-5.2";
    EXPECT_EQ(BuildModelConfigFromAttrs(attrs, InferenceEngine::GENERIC, model).code,
              StatusCode::INVALID_ARGUMENT);
    attrs["model.vllm.device_type"] = "a5";
    EXPECT_EQ(BuildModelConfigFromAttrs(attrs, InferenceEngine::SGLANG, model).code,
              StatusCode::INVALID_ARGUMENT);
    attrs.erase("model.vllm.device_type");
    attrs["model.sglang.attention_backend"] = "flashmla";
    EXPECT_EQ(BuildModelConfigFromAttrs(attrs, InferenceEngine::VLLM_ASCEND, model).code,
              StatusCode::INVALID_ARGUMENT);
}

TEST(ModelConfigTest, RequiresConsistentPipelinePartition)
{
    KvModelConfig model;
    std::unordered_map<std::string, std::string> attrs = {
        {"model.name",    "glm-5.2"},
        {"model.pp_size", "2"      }
    };
    const auto build = [&] {
        return BuildModelConfigFromAttrs(attrs, InferenceEngine::VLLM_ASCEND, model);
    };
    EXPECT_EQ(build().code, StatusCode::INVALID_ARGUMENT);
    attrs["model.pp_layer_counts"] = "78";
    EXPECT_EQ(build().code, StatusCode::INVALID_ARGUMENT);
    attrs.erase("model.pp_size");
    attrs["model.pp_layer_counts"] = "40,38";
    EXPECT_EQ(build().code, StatusCode::INVALID_ARGUMENT);
}

TEST(ModelConfigTest, RejectsInvalidValuesAndUnknownKeys)
{
    KvModelConfig model;
    for (const auto& [key, value] : std::vector<std::pair<std::string, std::string>>{
             {"model.block_size",                  "0"         },
             {"model.pp_size",                     "-1"        },
             {"model.tp_size",                     "4294967296"},
             {"model.pp_layer_counts",             "40,,38"    },
             {"model.pp_layer_counts",             "40,0"      },
             {"model.mtp_layers",                  "1x"        },
             {"model.use_layerwise",               "yes"       },
             {"model.vllm.unknown",                "true"      },
             {"model.vllm.main_kv_stride_split",   "true"      },
             {"model.vllm.indexer_stride_split",   "true"      },
             {"model.vllm.bulk_coalesced_main_kv", "true"      },
             {"model.unknown",                     "1"         }
    }) {
        const std::unordered_map<std::string, std::string> attrs = {
            {"model.name", "glm-5.2"},
            {key,          value    }
        };
        EXPECT_EQ(BuildModelConfigFromAttrs(attrs, InferenceEngine::VLLM_ASCEND, model).code,
                  StatusCode::INVALID_ARGUMENT)
            << key;
    }
}

}  // namespace
}  // namespace kv
