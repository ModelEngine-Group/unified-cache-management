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

TEST(ModelConfigTest, SharedConfigReaderParsesLayoutAndForwardsRuntimeFields)
{
    const std::string path = "kv-shared-config-test.conf";
    {
        std::ofstream file(path);
        file << "  # comment\n"
             << "client.client_id = 42\n"
             << "inference.engine = sglang\n"
             << "model.name = glm-5.2\n"
             << "model.block_size = 64\n"
             << "client.namespace_value_sizes = first:512, second:256\n"
             << "waitTimeoutMs = 1000\n";
    }
    KvClientConfig cfg;
    std::vector<std::string> order;
    std::vector<std::pair<std::string, std::string>> fields;
    const auto status = ReadKvClientConfigFile(
        path, cfg, [&](const auto& key, const auto& value) { fields.emplace_back(key, value); },
        &order);
    std::remove(path.c_str());
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(cfg.keyResolution.engine, InferenceEngine::SGLANG);
    EXPECT_EQ(cfg.modelConfig.blockSize, 64U);
    EXPECT_EQ(order, (std::vector<std::string>{"first", "second"}));
    ASSERT_EQ(fields.size(), 2U);
    EXPECT_EQ(fields[0], std::make_pair(std::string("client.client_id"), std::string("42")));
    EXPECT_EQ(fields[1], std::make_pair(std::string("waitTimeoutMs"), std::string("1000")));
}

TEST(ModelConfigTest, ReadsVllmOptionsBeforeEngineAndResolvesModel)
{
    EXPECT_EQ(KvModelConfig{}.vllm.deviceType, "a5");
    const std::string path = "kv-model-vllm.conf";
    {
        std::ofstream file(path);
        file << "model.name = GLM-5.3-Flash\n"
             << "model.base_kvns = tenant-a\n"
             << "model.block_size = 128\n"
             << "model.kv_cache_dtype = bf16\n"
             << "model.indexer_kv_dtype = bf16\n"
             << "model.tp_size = 8\n"
             << "model.use_layerwise = false\n"
             << "model.vllm.device_type = a2\n"
             << "model.mtp_layers = 1\n"
             << "model.vllm.num_speculative_tokens = 2\n"
             << "model.vllm.mamba_cache_dtype = float32\n"
             << "inference.engine = vllm_ascend\n";
    }
    KvClientConfig cfg;
    const auto status = ReadKvClientConfigFile(path, cfg);
    std::remove(path.c_str());
    ASSERT_TRUE(status.ok()) << status.message;
    const auto& model = cfg.modelConfig;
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
    ASSERT_TRUE(ResolveModelSpec(cfg.keyResolution.engine, model, spec).ok());
    EXPECT_TRUE(std::holds_alternative<HybridKdaDsaGeometrySpec>(spec->geometry));
}

TEST(ModelConfigTest, ReadsSglangDraftAndPipelineOptions)
{
    const std::string path = "kv-model-sglang.conf";
    {
        std::ofstream file(path);
        file << "inference.engine=sglang\n"
             << "model.name=glm-5.2\n"
             << "model.use_layerwise=false\n"
             << "model.pp_layer_counts=40, 38\n"
             << "model.pp_size=2\n"
             << "model.sglang.attention_backend=trtllm\n"
             << "model.mtp_layers=1\n"
             << "model.sglang.draft_kv_dtype=bf16\n";
    }
    KvClientConfig cfg;
    const auto status = ReadKvClientConfigFile(path, cfg);
    std::remove(path.c_str());
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_FALSE(cfg.modelConfig.useLayerwise);
    EXPECT_EQ(cfg.modelConfig.ppSize, 2U);
    EXPECT_EQ(cfg.modelConfig.ppLayerCounts, (std::vector<std::uint32_t>{40, 38}));
    const auto& options = cfg.modelConfig.sglang;
    EXPECT_EQ(options.attentionBackend, "trtllm");
    EXPECT_EQ(cfg.modelConfig.mtpLayers, 1U);
    EXPECT_EQ(options.draftKvDtype, "bf16");
}

TEST(ModelConfigTest, ReadsDeepSeekLayoutSeparatelyFromDtype)
{
    const std::string path = "kv-model-layout.conf";
    std::ofstream(path) << "inference.engine=sglang\nmodel.name=deepseek-v4.1-flash\n"
                        << "model.kv_cache_dtype=fp8_e4m3\nmodel.sglang.kv_layout=v41_fp8_new\n"
                        << "model.sglang.enable_encoder_swa_bounded_replay=true\n";
    KvClientConfig cfg;
    const auto status = ReadKvClientConfigFile(path, cfg);
    std::remove(path.c_str());
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(cfg.modelConfig.kvCacheDtype, "fp8_e4m3");
    EXPECT_EQ(cfg.modelConfig.sglang.kvLayout, "v41_fp8_new");
    EXPECT_TRUE(cfg.modelConfig.sglang.enableEncoderSwaBoundedReplay);
}

TEST(ModelConfigTest, RejectsMissingNameAndIncompatibleEngines)
{
    const std::string path = "kv-model-engine.conf";
    for (const auto* config :
         {"inference.engine=sglang\nmodel.block_size=64\n", "model.name=glm-5.2\n",
          "model.name=glm-5.2\ninference.engine=generic\n",
          "model.name=glm-5.2\nmodel.sglang.attention_backend=flashmla\n"
          "inference.engine=vllm_ascend\n",
          "inference.engine=sglang\nmodel.name=glm-5.2\n"
          "model.vllm.device_type=a5\n"}) {
        std::ofstream(path) << config;
        KvClientConfig cfg;
        EXPECT_EQ(ReadKvClientConfigFile(path, cfg).code, StatusCode::INVALID_ARGUMENT) << config;
    }
    std::remove(path.c_str());
}

TEST(ModelConfigTest, RejectsInvalidValuesAndUnknownKeys)
{
    const std::string path = "kv-model-invalid.conf";
    for (const auto* field :
         {"model.block_size=0", "model.pp_size=-1", "model.pp_size=2",
          "model.pp_layer_counts=40,38", "model.pp_size=2\nmodel.pp_layer_counts=78",
          "model.pp_layer_counts=40,38\nmodel.pp_size=1", "model.tp_size=4294967296",
          "model.pp_layer_counts=40,,38", "model.pp_layer_counts=40,0", "model.mtp_layers=1x",
          "model.use_layerwise=yes", "model.vllm.unknown=true",
          "model.vllm.main_kv_stride_split=true", "model.vllm.indexer_stride_split=true",
          "model.vllm.bulk_coalesced_main_kv=true", "model.unknown=1",
          "client.namespace_value_sizes=a:512,a:1024", "client.namespace_value_sizes=a:0"}) {
        std::ofstream(path) << "inference.engine=vllm_ascend\nmodel.name=glm-5.2\n" << field;
        KvClientConfig cfg;
        EXPECT_EQ(ReadKvClientConfigFile(path, cfg).code, StatusCode::INVALID_ARGUMENT) << field;
    }
    std::remove(path.c_str());
}

}  // namespace
}  // namespace kv
