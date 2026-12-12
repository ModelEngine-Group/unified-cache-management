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
#include <cstdio>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include "json_utils.h"

namespace kv {
namespace {

struct ScopedTempFile {
    std::string path;
    ScopedTempFile(std::string p, const std::string& content) : path(std::move(p))
    {
        std::ofstream file(path);
        file << content;
    }
    ~ScopedTempFile() { std::remove(path.c_str()); }
};

TEST(ModelSpecLoaderTest, ResolvesArchGeometryAndOrthogonalEngineCapabilities)
{
    const ScopedTempFile specFile("kv-model-spec-valid-test.json", R"({
  "demo-dsa": {"arch":"dsa","num_hidden_layers":6,"num_nextn_predict_layers":1,
    "kv_lora_rank":512,"qk_rope_head_dim":64,"index_head_dim":128,
    "engines":{"vllm_ascend":{"supports_layerwise":true,"indexer_layer_indices":[0,2,5]},
               "sglang":{"supports_layerwise":false,"supports_direct_linker":true}}},
  "demo-dsv4": {"arch":"dsv4","num_hidden_layers":4,"head_dim":512,"index_head_dim":128,
    "compress_ratios":[0,2,2,1],"kv_source_layer_ids":[1,3],"candidate_source_layer_id":3,
    "engines":{"vllm_ascend":{"supports_layerwise":false}}}
})");

    KvModelConfig cfg;
    cfg.name = "DEMO-DSA";
    ModelGeometrySpec spec;
    EngineCapabilitySpec engineSpec;
    ASSERT_TRUE(
        ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec, engineSpec, specFile.path).ok());
    EXPECT_EQ(spec.arch, "dsa");
    EXPECT_EQ(spec.numHiddenLayers, 6U);
    ASSERT_TRUE(std::holds_alternative<DsaGeometrySpec>(spec.geometry));
    EXPECT_EQ(std::get<DsaGeometrySpec>(spec.geometry).kvLoraRank, 512U);
    EXPECT_TRUE(engineSpec.supportsLayerwise);
    EXPECT_EQ(engineSpec.indexerLayerIndices, (std::vector<std::uint32_t>{0U, 2U, 5U}));

    ASSERT_TRUE(
        ResolveModelSpec(InferenceEngine::SGLANG, cfg, spec, engineSpec, specFile.path).ok());
    EXPECT_TRUE(engineSpec.supportsDirectLinker);
    EXPECT_FALSE(engineSpec.supportsLayerwise);

    cfg.sglang.useDirectLinker = false;
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::SGLANG, cfg, spec, engineSpec, specFile.path).code,
              StatusCode::UNSUPPORTED);

    KvModelConfig dsv4Cfg;
    dsv4Cfg.name = "demo-dsv4";
    dsv4Cfg.vllm.useLayerwise = true;
    EXPECT_EQ(
        ResolveModelSpec(InferenceEngine::VLLM_ASCEND, dsv4Cfg, spec, engineSpec, specFile.path)
            .code,
        StatusCode::UNSUPPORTED);
    dsv4Cfg.vllm.useLayerwise = false;
    ASSERT_TRUE(
        ResolveModelSpec(InferenceEngine::VLLM_ASCEND, dsv4Cfg, spec, engineSpec, specFile.path)
            .ok());
    ASSERT_TRUE(std::holds_alternative<Dsv4GeometrySpec>(spec.geometry));
    const auto& dsv4Geom = std::get<Dsv4GeometrySpec>(spec.geometry);
    ASSERT_TRUE(dsv4Geom.candidateSourceLayerId.has_value());
    EXPECT_EQ(*dsv4Geom.candidateSourceLayerId, 3U);
    EXPECT_EQ(
        ResolveModelSpec(InferenceEngine::SGLANG, dsv4Cfg, spec, engineSpec, specFile.path).code,
        StatusCode::UNSUPPORTED);
    EXPECT_EQ(
        ResolveModelSpec(InferenceEngine::GENERIC, dsv4Cfg, spec, engineSpec, specFile.path).code,
        StatusCode::INVALID_ARGUMENT);
}

TEST(ModelSpecLoaderTest, RejectsInvalidSchemaAndLayerInvariants)
{
    ModelSpecRegistry registry;
    const char* badSpecs[] = {
        R"({"missing-ratios":{"arch":"dsv4","num_hidden_layers":4,"kv_source_layer_ids":[1,3],
            "engines":{"vllm_ascend":{"supports_layerwise":false}}}})",
        R"({"short-ratios":{"arch":"dsv4","num_hidden_layers":4,"compress_ratios":[0,2,2],
            "kv_source_layer_ids":[1],"engines":{"sglang":{"supports_direct_linker":true}}}})",
        R"({"missing-sources":{"arch":"dsv4","num_hidden_layers":4,"compress_ratios":[0,2,2,1],
            "candidate_source_layer_id":3,"engines":{"sglang":{"supports_direct_linker":true}}}})",
        R"({"a":{"arch":"dsv4","num_hidden_layers":4,"compress_ratios":[0,2,2,1],
            "kv_source_layer_ids":[1,2],"candidate_source_layer_id":3,
            "engines":{"vllm_ascend":{"supports_layerwise":false}}}})",
        R"({"b":{"arch":"dsv4","num_hidden_layers":4,"compress_ratios":[0,2,2,1],
            "kv_source_layer_ids":[0,2],"engines":{"sglang":{"supports_direct_linker":true}}}})",
        R"({"c":{"arch":"dsa","num_hidden_layers":4,
            "engines":{"vllm_ascend":{"indexer_layer_indices":[0,4]}}}})",
        R"({"d":{"arch":"hybrid_kda_dsa","num_hidden_layers":4,
            "full_attn_layer_ids":[1,2],"linear_layer_ids":[2,3],
            "engines":{"vllm_ascend":{"supports_layerwise":false}}}})",
        R"({"e":{"arch":"dsa","num_hidden_layers":4,"compress_ratios":[0,1,1,1],
            "engines":{"vllm_ascend":{"supports_layerwise":false}}}})",
        R"({"f":{"arch":"dsv4","num_hidden_layers":4,"sliding_window":128,
            "compress_ratios":[0,2,2,1],"kv_source_layer_ids":[1,3],
            "engines":{"vllm_ascend":{"supports_layerwise":false}}}})",
        R"({"g":{"arch":"unknown_arch","num_hidden_layers":4,
            "engines":{"vllm_ascend":{"supports_layerwise":false}}}})",
    };
    for (const char* json : badSpecs) {
        const ScopedTempFile f("kv-model-spec-invalid-test.json", json);
        EXPECT_EQ(LoadModelSpecsFromFile(f.path, registry).code, StatusCode::INVALID_ARGUMENT);
    }
}

TEST(ModelSpecLoaderTest, ResolvesPackagedDefaultModelConfigs)
{
    std::string defaultPath;
    ASSERT_TRUE(ResolveDefaultModelConfigsPath(defaultPath).ok());
    EXPECT_FALSE(defaultPath.empty());

    KvModelConfig cfg;
    ModelGeometrySpec spec;
    EngineCapabilitySpec engineSpec;

    cfg.name = "glm-5.2";
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec, engineSpec).ok());
    EXPECT_EQ(spec.arch, "dsa");
    EXPECT_EQ(spec.numHiddenLayers, 78U);
    ASSERT_TRUE(std::holds_alternative<DsaGeometrySpec>(spec.geometry));
    EXPECT_EQ(std::get<DsaGeometrySpec>(spec.geometry).kvLoraRank, 512U);
    EXPECT_TRUE(engineSpec.supportsLayerwise);

    cfg.name = "glm-5.3-flash";
    cfg.vllm.useLayerwise = false;
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec, engineSpec).ok());
    EXPECT_EQ(spec.arch, "hybrid_kda_dsa");
    EXPECT_EQ(spec.numHiddenLayers, 45U);
    ASSERT_TRUE(std::holds_alternative<HybridKdaDsaGeometrySpec>(spec.geometry));
    const auto& hybridGeom = std::get<HybridKdaDsaGeometrySpec>(spec.geometry);
    EXPECT_EQ(hybridGeom.fullAttnLayerIds.size(), 11U);
    EXPECT_EQ(hybridGeom.linearLayerIds.size(), 34U);
    EXPECT_EQ(hybridGeom.indexKpool, 4U);

    cfg.name = "deepseek-v4.1-flash";
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::SGLANG, cfg, spec, engineSpec).ok());
    EXPECT_EQ(spec.arch, "dsv4");
    EXPECT_EQ(spec.numHiddenLayers, 40U);
    ASSERT_TRUE(std::holds_alternative<Dsv4GeometrySpec>(spec.geometry));
    EXPECT_EQ(std::get<Dsv4GeometrySpec>(spec.geometry).headDim, 512U);
    EXPECT_TRUE(engineSpec.supportsDirectLinker);
}

TEST(JsonUtilsTest, ParsesValuesExtractsFieldsAndRejectsMalformedJson)
{
    JsonValue root;
    ASSERT_TRUE(
        ParseJson(
            R"({"name":"glm\t5","flag":true,"u32":42,"u64":5000000000,"arr":[1,2],"nil":null})",
            root)
            .ok());
    ASSERT_EQ(root.type, JsonValue::Type::OBJECT);
    std::string name;
    bool flag = false;
    std::uint32_t u32 = 0;
    std::uint64_t u64 = 0;
    std::vector<std::uint32_t> arr;
    ASSERT_TRUE(GetField(root.objectValue, "name", name).ok());
    ASSERT_TRUE(TryGetField(root.objectValue, "flag", flag).ok());
    ASSERT_TRUE(TryGetField(root.objectValue, "u32", u32).ok());
    ASSERT_TRUE(TryGetField(root.objectValue, "u64", u64).ok());
    ASSERT_TRUE(TryGetField(root.objectValue, "arr", arr).ok());
    EXPECT_EQ(name, "glm\t5");
    EXPECT_TRUE(flag);
    EXPECT_EQ(u32, 42U);
    EXPECT_EQ(u64, 5000000000ULL);
    EXPECT_EQ(arr, (std::vector<std::uint32_t>{1U, 2U}));
    EXPECT_EQ(TryGetField(root.objectValue, "u64", u32).code, StatusCode::INVALID_ARGUMENT);

    const char* badJson[] = {R"({"a":01})", R"({"a":1.5})", R"({"a":1,"a":2})",
                             "{\"a\":\"bad\x01ctrl\"}", R"({"a":1} trailing)"};
    for (const char* bad : badJson) {
        EXPECT_EQ(ParseJson(bad, root).code, StatusCode::INVALID_ARGUMENT);
    }
    const std::string deep = std::string(70, '[') + std::string(70, ']');
    EXPECT_EQ(ParseJson(deep, root).code, StatusCode::INVALID_ARGUMENT);
}

}  // namespace
}  // namespace kv
