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
#include "kv_offset_map.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "key_resolver.h"
#include "kv_types.h"
#include "model_spec.h"
#include "parser_common.h"

namespace kv::test {
namespace {

// These tests supply parsed configs directly, so resolve them as the client does at init.
Status ComputeKvOffsetMaps(InferenceEngine engine, const KvModelConfig& model,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& maps)
{
    const ModelGeometrySpec* spec = nullptr;
    auto status = ResolveModelSpec(engine, model, spec);
    if (!status.ok()) { return status; }
    return kv::ComputeKvOffsetMaps(engine, model, *spec, maps);
}

Status ComputeModelLayout(InferenceEngine engine, const KvModelConfig& model,
                          std::vector<NamespaceSlicePlan>& plans)
{
    const ModelGeometrySpec* spec = nullptr;
    auto status = ResolveModelSpec(engine, model, spec);
    if (!status.ok()) { return status; }
    return kv::ComputeModelLayout(engine, model, *spec, plans);
}

KvModelConfig MakeGlm52VllmConfig(bool useLayerwise)
{
    KvModelConfig cfg;
    cfg.name = "glm-5.2";
    cfg.baseKvns = "tenant-a";
    cfg.blockSize = 128;
    cfg.kvCacheDtype = CacheDtype::C8;
    cfg.indexerKvDtype = CacheDtype::INT8;
    cfg.ppSize = 1;
    cfg.useLayerwise = useLayerwise;
    return cfg;
}

KvModelConfig MakeGlm52SglangConfig()
{
    KvModelConfig cfg;
    cfg.name = "glm-5.2";
    cfg.baseKvns = "tenant-a";
    cfg.blockSize = 64;
    cfg.kvCacheDtype = CacheDtype::FP8_E4M3;
    cfg.indexerKvDtype = CacheDtype::FP8_E4M3;
    cfg.ppSize = 1;
    cfg.sglang.attentionBackend = SglangAttentionBackend::FLASHMLA;
    return cfg;
}

void ExpectSlices(const std::unordered_map<std::uint32_t, NamespaceOffsetMap>& maps,
                  const std::string& name, const std::vector<std::uint32_t>& lengths)
{
    SCOPED_TRACE(name);
    const auto& map = maps.at(HashNamespace(name));
    EXPECT_EQ(map.namespaceName, name);
    ASSERT_EQ(map.offsetMap.size(), lengths.size());
    std::uint32_t raw = 0;
    std::uint32_t end = 0;
    for (const auto length : lengths) {
        SCOPED_TRACE(raw);
        const std::uint32_t asu = ((end + 511U) / 512U) * 512U;
        const auto entry = map.offsetMap.find(raw);
        ASSERT_NE(entry, map.offsetMap.end());
        EXPECT_EQ(entry->second.expectedLength, length);
        EXPECT_EQ(entry->second.asuOffset, asu);
        raw += length;
        end = asu + length;
    }
    EXPECT_EQ(map.valueSizeBytes, end);
}

std::vector<std::uint32_t> GlmVllmSlices(std::uint32_t first, std::uint32_t last,
                                         const std::vector<std::uint32_t>& main,
                                         const std::vector<std::uint32_t>& indexer,
                                         std::uint32_t unquantizedBytes = 0)
{
    // Official GLM-5.2/5.3 config.json indexer_types, in physical-layer order.
    const std::vector<std::uint32_t> active{0,  1,  2,  6,  10, 14, 18, 22, 26, 30, 34,
                                            38, 42, 46, 50, 54, 58, 62, 66, 70, 74};
    std::vector<std::uint32_t> lengths;
    for (auto layer = first; layer < last; ++layer) {
        lengths.insert(lengths.end(), main.begin(), main.end());
        if (std::find(active.begin(), active.end(), layer) != active.end()) {
            if (unquantizedBytes && (layer <= 2 || layer >= 70)) {
                lengths.push_back(unquantizedBytes);
                continue;
            }
            lengths.insert(lengths.end(), indexer.begin(), indexer.end());
        }
    }
    return lengths;
}

TEST(KvOffsetMapTest, SizeOnlyCalculationMatchesPaddedSliceOffsets)
{
    const NamespaceSlicePlan plan{
        "ns", {256, 1024, 17}
    };
    std::size_t bytes = 0;
    ASSERT_TRUE(ComputeNamespaceSize(plan, bytes).ok());
    std::vector<std::uint32_t> offsets;
    std::size_t withOffsets = 0;
    ASSERT_TRUE(ComputeNamespaceSize(plan, withOffsets, &offsets).ok());
    EXPECT_EQ(bytes, withOffsets);
    ASSERT_EQ(offsets.size(), 3U);
    EXPECT_EQ(offsets[1], 512U);
    EXPECT_EQ(bytes, 512U + 1024U + 17U);
}

TEST(KvOffsetMapTest, ParsesDeviceAndRejectsInvalidCommonOptionsBeforeLayout)
{
    const auto engine = InferenceEngine::VLLM_ASCEND;
    KvModelConfig cfg;
    std::unordered_map<std::string, std::string> attrs = {
        {"model.name",             "glm-5.2" },
        {"model.base_kvns",        "tenant-a"},
        {"model.block_size",       "128"     },
        {"model.kv_cache_dtype",   "bf16"    },
        {"model.vllm.device_type", "A5"      }
    };
    ASSERT_TRUE(BuildModelConfigFromAttrs(attrs, engine, cfg).ok());
    EXPECT_EQ(cfg.vllm.deviceType, AscendDeviceType::A5);
    attrs["model.vllm.device_type"] = "a3";
    ASSERT_TRUE(BuildModelConfigFromAttrs(attrs, engine, cfg).ok());
    EXPECT_EQ(cfg.vllm.deviceType, AscendDeviceType::A3);
    attrs["model.vllm.device_type"] = "unknown";
    EXPECT_EQ(BuildModelConfigFromAttrs(attrs, engine, cfg).code, StatusCode::UNSUPPORTED);
    attrs.erase("model.vllm.device_type");
    for (const auto* key : {"model.base_kvns", "model.block_size"}) {
        auto missing = attrs;
        missing.erase(key);
        const auto status = BuildModelConfigFromAttrs(missing, engine, cfg);
        EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
        EXPECT_NE(status.message.find(key), std::string::npos) << status.message;
    }
    for (const auto* key :
         {"model.block_size", "model.tp_size", "model.pp_size", "model.pp_layer_counts"}) {
        auto invalid = attrs;
        invalid[key] = "0";
        const auto status = BuildModelConfigFromAttrs(invalid, engine, cfg);
        EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
        EXPECT_NE(status.message.find(key), std::string::npos) << status.message;
    }
}

TEST(KvOffsetMapTest, ValidatesModelOptionsBeforeExpansion)
{
    const auto engine = InferenceEngine::VLLM_ASCEND;
    std::vector<NamespaceSlicePlan> plans;
    auto cfg = MakeGlm52VllmConfig(false);
    cfg.vllm.layerwiseMaxTransferBytes = 512;
    EXPECT_EQ(ComputeModelLayout(engine, cfg, plans).code, StatusCode::INVALID_ARGUMENT);
    cfg.vllm.layerwiseMaxTransferBytes = 0;
    cfg.kvCacheDtype = CacheDtype::UNSPECIFIED;
    EXPECT_EQ(ComputeModelLayout(engine, cfg, plans).code, StatusCode::INVALID_ARGUMENT);
    EXPECT_TRUE(plans.empty());
}

TEST(KvOffsetMapTest, VllmDefaultsToBulkUnlessLayerwiseIsEnabled)
{
    const auto engine = InferenceEngine::VLLM_ASCEND;
    std::unordered_map<std::string, std::string> attrs = {
        {"model.name",           "glm-5.2" },
        {"model.base_kvns",      "tenant-a"},
        {"model.block_size",     "128"     },
        {"model.kv_cache_dtype", "bf16"    }
    };
    KvModelConfig model;
    std::vector<NamespaceSlicePlan> plans;
    ASSERT_TRUE(BuildModelConfigFromAttrs(attrs, engine, model).ok());
    ASSERT_TRUE(ComputeModelLayout(engine, model, plans).ok());
    ASSERT_EQ(plans.size(), 1U);
    EXPECT_EQ(plans.front().namespaceName, "tenant-a_group0_pp0");

    attrs["model.use_layerwise"] = "true";
    ASSERT_TRUE(BuildModelConfigFromAttrs(attrs, engine, model).ok());
    ASSERT_TRUE(ComputeModelLayout(engine, model, plans).ok());
    ASSERT_EQ(plans.size(), 1U);
    EXPECT_EQ(plans.front().namespaceName, "tenant-a");
}

TEST(KvOffsetMapTest, Glm52VllmAscendLayerwiseMatchesExactLayout)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    const auto status =
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, MakeGlm52VllmConfig(true), mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 1U);

    const auto& nsMap = mapsByGnsid.at(HashNamespace("tenant-a"));
    EXPECT_EQ(nsMap.namespaceName, "tenant-a");
    EXPECT_EQ(nsMap.valueSizeBytes, 6983680U);
    EXPECT_EQ(nsMap.logicalSizeBytes, 6979584U);
    EXPECT_EQ(nsMap.offsetMap.size(), 115U);

    ExpectSlices(mapsByGnsid, "tenant-a", GlmVllmSlices(0, 78, {83968}, {16384, 256}, 32768));
    // Layer 0 has a 16-bit indexer. Layer 6 introduces the first padded INT8 scale.
    EXPECT_EQ(nsMap.offsetMap.at(83968U).expectedLength, 32768U);
    EXPECT_EQ(nsMap.offsetMap.at(686080U).expectedLength, 16384U);
    EXPECT_EQ(nsMap.offsetMap.at(702464U).expectedLength, 256U);
    EXPECT_EQ(nsMap.offsetMap.at(702720U).asuOffset, 702976U);
    EXPECT_EQ(nsMap.offsetMap.at(6895616U).asuOffset, 6899712U);

    // PP=2 with explicit 42/36 split: stage 0 has 12 active indexers, stage 1 has 9 active
    // indexers.
    auto ppCfg = MakeGlm52VllmConfig(true);
    ppCfg.ppSize = 2;
    ppCfg.ppLayerCounts = {42, 36};
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, ppCfg, mapsByGnsid).ok());
    ASSERT_EQ(mapsByGnsid.size(), 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).namespaceName, "tenant-a_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).valueSizeBytes, 3777024U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).namespaceName, "tenant-a_pp1");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).valueSizeBytes, 3206656U);

    // Explicit vLLM PP=4 partition: [19, 20, 20, 19].
    // Active indexers per stage: pp0=[0,1,2,6,10,14,18] (7, ends with active L18 scale unpadded),
    // pp1=[22,26,30,34,38] (5, ends with active L38 scale unpadded),
    // pp2=[42,46,50,54,58] (5, ends with active L58 scale unpadded),
    // pp3=[62,66,70,74] (4, ends with shared L77).
    auto pp4Cfg = MakeGlm52VllmConfig(true);
    pp4Cfg.ppSize = 4;
    pp4Cfg.ppLayerCounts = {19, 20, 20, 19};
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, pp4Cfg, mapsByGnsid).ok());
    ASSERT_EQ(mapsByGnsid.size(), 4U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).namespaceName, "tenant-a_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).offsetMap.size(), 19U + 3U + 4U * 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).valueSizeBytes,
              19U * 83968U + 3U * 32768U + 3U * (16384U + 512U) + 16384U + 256U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).namespaceName, "tenant-a_pp1");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).offsetMap.size(), 20U + 5U * 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).valueSizeBytes,
              20U * 83968U + 4U * (16384U + 512U) + 16384U + 256U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp2")).namespaceName, "tenant-a_pp2");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp2")).offsetMap.size(), 20U + 5U * 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp2")).valueSizeBytes,
              20U * 83968U + 4U * (16384U + 512U) + 16384U + 256U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp3")).namespaceName, "tenant-a_pp3");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp3")).offsetMap.size(), 19U + 2U + 2U * 2U);
    const std::uint32_t stageBounds[] = {0, 19, 39, 59, 78};
    for (std::uint32_t stage = 0; stage < 4; ++stage) {
        ExpectSlices(mapsByGnsid, "tenant-a_pp" + std::to_string(stage),
                     GlmVllmSlices(stageBounds[stage], stageBounds[stage + 1], {83968},
                                   {16384, 256}, 32768));
    }
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp3")).valueSizeBytes,
              19U * 83968U + 2U * 32768U + 2U * (16384U + 512U));
}

TEST(KvOffsetMapTest, Glm52VllmAscendBf16DtypesAndMtp)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;

    // BF16 main KV with explicit int8 indexer: two main slices (131,072 + 16,384) + int8 indexer.
    auto bf16Cfg = MakeGlm52VllmConfig(true);
    bf16Cfg.kvCacheDtype = CacheDtype::BF16;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, bf16Cfg, mapsByGnsid).ok());
    ASSERT_EQ(mapsByGnsid.size(), 1U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.size(), 193U);  // 78*2 + 5 + 16*2
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(0U).expectedLength, 131072U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(131072U).expectedLength,
              16384U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(147456U).expectedLength,
              32768U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(180224U).expectedLength,
              131072U);

    // BF16 main KV with omitted indexer_kv_dtype defaults to BF16 indexer (32,768 B, no scale),
    // matching vllm-ascend v0.30.0 unquantized GLM-5.2/5.3 default.
    auto bf16DefaultIdx = bf16Cfg;
    bf16DefaultIdx.indexerKvDtype = CacheDtype::UNSPECIFIED;
    ASSERT_TRUE(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, bf16DefaultIdx, mapsByGnsid).ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.size(), 177U);  // 78*2 + 21*1
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(147456U).expectedLength,
              32768U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).valueSizeBytes, 12189696U);

    // Production int8 alias + fp8 indexer (4 B/tok FP32 scale -> 512 B/slice, all 512B-aligned).
    auto int8Fp8Cfg = MakeGlm52VllmConfig(true);
    int8Fp8Cfg.kvCacheDtype = CacheDtype::INT8;
    int8Fp8Cfg.indexerKvDtype = CacheDtype::FP8;
    int8Fp8Cfg.vllm.deviceType = AscendDeviceType::A5;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, int8Fp8Cfg, mapsByGnsid).ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(100352U).expectedLength, 512U);

    // MTP layer (1 extra layer with active indexer) at PP=1 -> tenant-a (vllm-ascend v0.30.0).
    auto mtpCfg = MakeGlm52VllmConfig(true);
    mtpCfg.mtpLayers = 1;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, mtpCfg, mapsByGnsid).ok());
    ASSERT_EQ(mapsByGnsid.size(), 1U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).namespaceName, "tenant-a");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.size(), 117U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).valueSizeBytes, 7100416U);
}

TEST(KvOffsetMapTest, QuantizedGlmSeparatesMainAndIndexerFormats)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    auto cfg = MakeGlm52VllmConfig(true);
    cfg.indexerKvDtype = CacheDtype::UNSPECIFIED;
    auto compute = [&] { return ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, cfg, maps); };
    EXPECT_EQ(compute().code, StatusCode::INVALID_ARGUMENT);
    cfg.name = "glm-5.3";
    cfg.kvCacheDtype = CacheDtype::FP8;
    cfg.indexerKvDtype = CacheDtype::FP8;
    cfg.vllm.deviceType = AscendDeviceType::A2;
    EXPECT_EQ(compute().code, StatusCode::UNSUPPORTED);
    cfg.vllm.deviceType = AscendDeviceType::A5;
    ASSERT_TRUE(compute().ok());
    ExpectSlices(maps, "tenant-a", GlmVllmSlices(0, 78, {83968}, {16384, 512}));
    cfg.indexerKvDtype = CacheDtype::MXFP4;
    ASSERT_TRUE(compute().ok());
    ExpectSlices(maps, "tenant-a", GlmVllmSlices(0, 78, {83968}, {8192, 512}));
    cfg.kvCacheDtype = CacheDtype::TURBOQUANT_4BIT_NC;
    cfg.indexerKvDtype = CacheDtype::INT8;
    EXPECT_EQ(compute().code, StatusCode::UNSUPPORTED);
    cfg.vllm.deviceType = AscendDeviceType::A3;
    ASSERT_TRUE(compute().ok());
    ExpectSlices(maps, "tenant-a", GlmVllmSlices(0, 78, {49408}, {16384, 256}, 32768));
}

TEST(KvOffsetMapTest, VllmDsaConnectorKeysResolveToPlannedNamespaces)
{
    constexpr auto engine = InferenceEngine::VLLM_ASCEND;
    auto resolver = CreateDefaultKeyResolver({engine});
    auto check = [&](bool layerwise, const std::vector<std::string>& keys) {
        auto cfg = MakeGlm52VllmConfig(layerwise);
        if (keys.size() == 2) {
            cfg.ppSize = 2;
            cfg.ppLayerCounts = {38, 40};
        }
        std::vector<NamespaceSlicePlan> plans;
        ASSERT_TRUE(ComputeModelLayout(engine, cfg, plans).ok());
        ASSERT_EQ(plans.size(), keys.size());
        for (std::size_t rank = 0; rank < keys.size(); ++rank) {
            SCOPED_TRACE(keys[rank]);
            ResolvedCacheKey resolved;
            ASSERT_TRUE(
                resolver->Resolve(CacheKey::FromString(keys[rank]), cfg.baseKvns, resolved).ok());
            EXPECT_EQ(resolved.gnsid, HashNamespace(plans[rank].namespaceName));
        }
    };

    // Keep these vLLM-Ascend v0.30.0 keys independent of the layout formatter.
    // Bulk keys carry both group and PP rank, even for a single stage.
    const std::string bulk0 =
        "glm-5.2@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@cache_family:default@abcd";
    const std::string bulk1 =
        "glm-5.2@dcp:0@head_or_tp_rank:0@pp_rank:1@group:0@cache_role:kv@cache_family:default@abcd";
    check(false, {bulk0});
    check(false, {bulk0, bulk1});

    // Single-group layerwise keys omit the group and only include PP rank for multiple stages.
    check(true, {"glm-5.2@abcd@0"});
    check(true, {"glm-5.2@mooncake_pp_v3:1234@pp_rank:0@abcd@0",
                 "glm-5.2@mooncake_pp_v3:1234@pp_rank:1@abcd@0"});
}

TEST(KvOffsetMapTest, Glm52VllmAscendBulkUsesGroupAndPpNamespace)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    const auto status =
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, MakeGlm52VllmConfig(false), mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 1U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).namespaceName,
              "tenant-a_group0_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes, 6983680U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.size(), 115U);

    // layerwise_max_transfer_bytes is invalid on bulk mode.
    auto badBulk = MakeGlm52VllmConfig(false);
    badBulk.vllm.layerwiseMaxTransferBytes = 65536U;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badBulk, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, GlmSfaMultiPageBlocksKeepSeparateTensors)
{
    for (const auto* model : {"glm-5.2", "glm-5.3"}) {
        for (bool layerwise : {false, true}) {
            auto cfg = MakeGlm52VllmConfig(layerwise);
            cfg.name = model;
            cfg.blockSize = 256;
            cfg.kvCacheDtype = CacheDtype::BF16;
            std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
            const auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, cfg, maps);
            ASSERT_TRUE(status.ok()) << status.message;
            ASSERT_EQ(maps.size(), 1U);
            ExpectSlices(maps, layerwise ? "tenant-a" : "tenant-a_group0_pp0",
                         GlmVllmSlices(0, 78, {262144, 32768}, {32768, 512}, 65536));
        }
    }
}

TEST(KvOffsetMapTest, Glm52SglangDirectLinkerFlashMlaTrtllmAndStrictValidation)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    auto cfg = MakeGlm52SglangConfig();
    auto status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 3U);
    ExpectSlices(mapsByGnsid, "tenant-a", {4096});

    // Main KV: 78 * 41,984 = 3,274,752 B (all 512B-aligned, retains map for uniform validation).
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).namespaceName, "tenant-a_k_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).valueSizeBytes, 3274752U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).offsetMap.size(), 78U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).offsetMap.at(41984U).asuOffset,
              41984U);

    // Indexer: 77 * 8,704 + 8,448 = 678,656 B (last slice unpadded).
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_indexer_pp0")).namespaceName,
              "tenant-a_indexer_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_indexer_pp0")).valueSizeBytes, 678656U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_indexer_pp0")).offsetMap.size(), 78U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_indexer_pp0")).offsetMap.at(8448U).asuOffset,
              8704U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_indexer_pp0")).offsetMap.at(650496U).asuOffset,
              670208U);

    // The pinned tag's actual CLI backend spellings and buffer geometry.
    for (const auto backend : {SglangAttentionBackend::FLASHMLA_KV, SglangAttentionBackend::TRTLLM,
                               SglangAttentionBackend::TILELANG}) {
        cfg.sglang.attentionBackend = backend;
        status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, mapsByGnsid);
        ASSERT_TRUE(status.ok()) << status.message;
        ASSERT_EQ(mapsByGnsid.size(), 3U);
        const std::uint32_t mainBytes =
            cfg.sglang.attentionBackend == SglangAttentionBackend::FLASHMLA_KV ? 41984U : 36864U;
        ExpectSlices(mapsByGnsid, "tenant-a_k_pp0", std::vector<std::uint32_t>(78, mainBytes));
        ExpectSlices(mapsByGnsid, "tenant-a_indexer_pp0", std::vector<std::uint32_t>(78, 8448));
    }
    cfg.sglang.attentionBackend = SglangAttentionBackend::FLASHMLA_MEGA;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);
    cfg.sglang.attentionBackend = SglangAttentionBackend::TRTLLM;

    // sglang v0.5.23 IndexKeyCache for GLM DSA does not support FP4 indexer (132 B/tok only).
    auto badFp4Idx = cfg;
    badFp4Idx.indexerKvDtype = CacheDtype::FP4;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, badFp4Idx, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    // sglang v0.5.23 CUDA DSA physical page size must be 64 (rejects vLLM's 128).
    auto badBlockSize = MakeGlm52SglangConfig();
    badBlockSize.blockSize = 128;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, badBlockSize, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);

    // Explicit SGLang PP=4 partition: [19, 19, 20, 20] layers across pp0..pp3.
    auto ppCfg = MakeGlm52SglangConfig();
    ppCfg.ppSize = 4;
    ppCfg.ppLayerCounts = {19, 19, 20, 20};
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, ppCfg, mapsByGnsid).ok());
    ASSERT_EQ(mapsByGnsid.size(), 9U);
    ExpectSlices(mapsByGnsid, "tenant-a", {4096});
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).namespaceName, "tenant-a_k_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).offsetMap.size(), 19U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp1")).namespaceName, "tenant-a_k_pp1");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp1")).offsetMap.size(), 19U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp2")).namespaceName, "tenant-a_k_pp2");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp2")).offsetMap.size(), 20U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp3")).namespaceName, "tenant-a_k_pp3");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp3")).offsetMap.size(), 20U);
}

TEST(KvOffsetMapTest, Glm52SglangPackedMtpHeterogeneousDraft)
{
    auto cfg = MakeGlm52SglangConfig();
    cfg.mtpLayers = 1;
    cfg.sglang.draftKvDtype = CacheDtype::BF16;  // 1,152 B/tok * 64 = 73,728 B appended to _k_pp0.

    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    const auto status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 3U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).offsetMap.size(), 79U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).valueSizeBytes,
              78U * 41984U + 73728U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).offsetMap.at(78U * 41984U).expectedLength,
        73728U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_indexer_pp0")).offsetMap.size(), 79U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_indexer_pp0")).valueSizeBytes,
              78U * 8704U + 8448U);

    std::vector<std::uint32_t> main(78, 41984);
    main.push_back(73728);
    ExpectSlices(mapsByGnsid, "tenant-a_k_pp0", main);
    ExpectSlices(mapsByGnsid, "tenant-a_indexer_pp0", std::vector<std::uint32_t>(79, 8448));

    cfg.mtpLayers = 2;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, Glm53ReusesDsaExpandersViaDataOnly)
{
    auto vllmCfg = MakeGlm52VllmConfig(true);
    vllmCfg.name = "glm-5.3";
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmCfg, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).valueSizeBytes, 6983680U);

    ExpectSlices(mapsByGnsid, "tenant-a", GlmVllmSlices(0, 78, {83968}, {16384, 256}, 32768));

    auto sglangCfg = MakeGlm52SglangConfig();
    sglangCfg.name = "glm-5.3";
    status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).valueSizeBytes, 3274752U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_indexer_pp0")).valueSizeBytes, 678656U);
    ExpectSlices(mapsByGnsid, "tenant-a_k_pp0", std::vector<std::uint32_t>(78, 41984));
    ExpectSlices(mapsByGnsid, "tenant-a_indexer_pp0", std::vector<std::uint32_t>(78, 8448));
}

TEST(KvOffsetMapTest, SwaNamespaceMappingDoesNotRequireAlignmentMaps)
{
    KvModelConfig model;
    model.baseKvns = "tenant-a";
    model.blockSize = 128;
    model.kvCacheDtype = CacheDtype::BF16;
    model.useLayerwise = false;
    model.vllm.deviceType = AscendDeviceType::A2;
    model.name = "deepseek-v4.1-flash";
    model.mtpLayers = 3;
    const auto engine = InferenceEngine::VLLM_ASCEND;
    const ModelGeometrySpec* spec = nullptr;
    ASSERT_TRUE(ResolveModelSpec(engine, model, spec).ok());
    NamespaceRemapper remapper;
    ASSERT_TRUE(BuildSwaNamespaceRemaps(engine, model, *spec, remapper).ok());

    const auto main = HashNamespace("tenant-a_group0_pp0");
    const auto swa = HashNamespace("tenant-a_swa_pp0");
    const auto draft = HashNamespace("tenant-a_group12_pp0");
    constexpr std::uint32_t sliceBytes = 131072;
    ResolvedKVBuffer entry;
    entry.key.gnsid = draft;
    entry.buffer.region.size = sliceBytes;
    ASSERT_TRUE(remapper.RemapGnsidAndOffset(entry).ok());
    EXPECT_EQ(entry.key.gnsid, swa);
    EXPECT_EQ(entry.offset, 40U * sliceBytes);
    EXPECT_EQ(remapper.remapBySourceGnsid.at(draft).sourceValueSize, 3U * sliceBytes);

    entry.key.gnsid = main;
    entry.offset = sliceBytes;
    ASSERT_TRUE(remapper.RemapGnsidAndOffset(entry).ok());
    EXPECT_EQ(entry.key.gnsid, main);
    EXPECT_EQ(entry.offset, sliceBytes);
}

TEST(KvOffsetMapTest, SwaNamespaceRemapsFollowDraftCountAndEngine)
{
    KvModelConfig model;
    model.name = "deepseek-v4.1-flash";
    model.baseKvns = "tenant-a";
    model.blockSize = 128;
    model.kvCacheDtype = CacheDtype::BF16;
    model.vllm.deviceType = AscendDeviceType::A2;
    model.useLayerwise = false;
    const ModelGeometrySpec* spec = nullptr;
    NamespaceRemapper remapper;
    constexpr auto vllm = InferenceEngine::VLLM_ASCEND;
    for (const auto draftLayers : {0U, 1U, 2U, 3U}) {
        model.mtpLayers = draftLayers;
        ASSERT_TRUE(ResolveModelSpec(vllm, model, spec).ok());
        ASSERT_TRUE(BuildSwaNamespaceRemaps(vllm, model, *spec, remapper).ok());
        ASSERT_EQ(remapper.remapBySourceGnsid.size(), draftLayers == 0 ? 10U : 11U);
        if (draftLayers > 0) {
            const auto& draft =
                remapper.remapBySourceGnsid.at(HashNamespace("tenant-a_group12_pp0"));
            EXPECT_EQ(draft.targetBaseOffset, 40U * 131072U);
            EXPECT_EQ(draft.sourceValueSize, draftLayers * 131072U);
        }
    }

    KvModelConfig sglang;
    sglang.name = model.name;
    sglang.baseKvns = model.baseKvns;
    sglang.blockSize = 256;
    sglang.kvCacheDtype = CacheDtype::FP8_E4M3;
    sglang.sglang.kvLayout = SglangKvLayout::V4;
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::SGLANG, sglang, spec).ok());
    ASSERT_TRUE(BuildSwaNamespaceRemaps(InferenceEngine::SGLANG, sglang, *spec, remapper).ok());
    EXPECT_TRUE(remapper.remapBySourceGnsid.empty());
}

TEST(KvOffsetMapTest, DisablingMappingClearsSwaSourcesAndRestoresManualSizes)
{
    KvClientConfig cfg;
    cfg.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
    cfg.enableOffsetMapping = true;
    cfg.attrs = {
        {"model.name",             "deepseek-v4.1-flash"},
        {"model.base_kvns",        "tenant-a"           },
        {"model.block_size",       "128"                },
        {"model.kv_cache_dtype",   "bf16"               },
        {"model.vllm.device_type", "a2"                 }
    };
    NamespaceRemapper remapper;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    ASSERT_TRUE(InitModelLayout(cfg, sizes, maps, remapper).ok());
    const auto group = HashNamespace("tenant-a_group2_pp0");
    ASSERT_EQ(remapper.remapBySourceGnsid.count(group), 1U);
    ASSERT_EQ(sizes.at(group), 4U * 131072U);

    cfg.enableOffsetMapping = false;
    cfg.namespaceValueSizes.emplace("tenant-a_group2_pp0", 8192U);
    ASSERT_TRUE(InitModelLayout(cfg, sizes, maps, remapper).ok());
    EXPECT_TRUE(remapper.remapBySourceGnsid.empty());
    EXPECT_TRUE(maps.empty());
    ASSERT_EQ(sizes.size(), 1U);
    EXPECT_EQ(sizes.at(group), 8192U);
}

TEST(KvOffsetMapTest, VllmSwaGroupsShareOneKeyAndKeepRawOffsetsUntilAlignment)
{
    KvClientConfig cfg;
    cfg.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
    cfg.enableOffsetMapping = true;
    cfg.attrs = {
        {"model.name",             "deepseek-v4.1-flash"},
        {"model.base_kvns",        "tenant-a"           },
        {"model.block_size",       "128"                },
        {"model.kv_cache_dtype",   "bf16"               },
        {"model.vllm.device_type", "a5"                 },
        {"model.mtp_layers",       "3"                  }
    };
    auto resolver = CreateDefaultKeyResolver(cfg.keyResolution);
    constexpr std::uint32_t sliceBytes = 69632;
    const auto target = HashNamespace("tenant-a_swa_pp0");
    NamespaceRemapper remapper;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    ASSERT_TRUE(InitModelLayout(cfg, sizes, maps, remapper).ok());
    ASSERT_EQ(remapper.remapBySourceGnsid.size(), 11U);
    ASSERT_EQ(sizes.size(), 13U);
    EXPECT_EQ(sizes.at(target), 43U * sliceBytes);
    EXPECT_EQ(maps.at(target).valueSizeBytes, 43U * sliceBytes);
    OffsetMapAligner aligner{maps};
    BinaryKey identity{};
    for (std::uint32_t group = 2; group <= 12; ++group) {
        const auto key = CacheKey::FromString(
            "model@dcp:0@head_or_tp_rank:0@pp_rank:0@group:" + std::to_string(group) +
            "@cache_role:kv@cache_family:c1@abc123");
        ResolvedKVBuffer entry;
        ASSERT_TRUE(resolver->Resolve(key, "tenant-a", entry.key).ok());
        if (group == 2) { identity = entry.key.keyBytes; }
        EXPECT_EQ(entry.key.keyBytes, identity);
        const auto count = group == 12 ? 3U : 4U;
        EXPECT_EQ(sizes.at(entry.key.gnsid), count * sliceBytes);
        std::vector<ResolvedCacheKey> keys{entry.key, entry.key};
        const auto mainGnsid = HashNamespace("tenant-a_group0_pp0");
        keys[1].gnsid = mainGnsid;
        remapper.RemapGnsids(keys);
        EXPECT_EQ(keys[0].gnsid, target);
        EXPECT_EQ(keys[0].keyBytes, identity);
        EXPECT_EQ(keys[1].gnsid, mainGnsid);
        entry.buffer.region.size = sliceBytes;
        for (std::uint32_t i = 0; i < count; ++i) {
            auto part = entry;
            part.offset = i * sliceBytes;
            ASSERT_TRUE(remapper.RemapGnsidAndOffset(part).ok());
            EXPECT_EQ(part.key.gnsid, target);
            const auto index = (group - 2) * 4 + i;
            EXPECT_EQ(part.offset, index * sliceBytes);
            ASSERT_TRUE(aligner.AlignEntry(target, part.offset, sliceBytes).ok());
            EXPECT_EQ(part.offset, index * sliceBytes);
        }
        entry.offset = count * sliceBytes;
        EXPECT_EQ(remapper.RemapGnsidAndOffset(entry).code, StatusCode::INVALID_ARGUMENT);
        entry.offset -= 1;
        EXPECT_EQ(remapper.RemapGnsidAndOffset(entry).code, StatusCode::INVALID_ARGUMENT);
    }
}

TEST(KvOffsetMapTest, DeepSeekV41FlashVllmAscendAndSglangExactLayouts)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;

    // 1) vLLM-Ascend layerwise is explicitly unsupported for DeepSeek-V4.1-Flash (v0.30.0 CED
    //    hybrid attention requires use_layerwise=false).
    KvModelConfig vllmLayerwise;
    vllmLayerwise.name = "deepseek-v4.1-flash";
    vllmLayerwise.baseKvns = "tenant-a";
    vllmLayerwise.blockSize = 128;
    vllmLayerwise.kvCacheDtype = CacheDtype::BF16;
    vllmLayerwise.useLayerwise = true;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmLayerwise, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    // 2) vLLM-Ascend A2/A3 bulk (use_layerwise=false, block_size=128):
    //    group0 (4 source layers [2,8,14,20], lexicographical order [idxK, idxScale, longKv]) +
    //    One SWA key for all ten groups. Compressor state in group1 is not cacheable.
    KvModelConfig vllmBulk = vllmLayerwise;
    vllmBulk.useLayerwise = false;
    vllmBulk.vllm.deviceType = AscendDeviceType::A2;
    auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmBulk, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).namespaceName,
              "tenant-a_group0_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.size(), 12U);
    ExpectSlices(mapsByGnsid, "tenant-a_group0_pp0",
                 {8192, 128, 65536, 8192, 128, 65536, 8192, 128, 65536, 16384, 256, 131072});
    // L2 (ratio=2 -> 64 rows): idxK=8192, idxScale=128 (+384 pad), longKv=65536.
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(0U).expectedLength,
              8192U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(8192U).expectedLength,
        128U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(8320U).asuOffset,
              8704U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(8320U).expectedLength,
        65536U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes, 370688U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).namespaceName, "tenant-a_swa_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).offsetMap.size(), 40U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).valueSizeBytes, 40U * 131072U);

    // 3) vLLM-Ascend A5 bulk + 3 DSpark draft SWA layers (group12):
    //    group0 has 13 slices including L20 k_cache_folded (8,704 B) before L20 long_kv (40,960 B).
    KvModelConfig vllmA5 = vllmBulk;
    vllmA5.vllm.deviceType = AscendDeviceType::A5;
    vllmA5.mtpLayers = 3;
    status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmA5, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).namespaceName,
              "tenant-a_group0_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.size(), 13U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes, 133632U);
    ExpectSlices(mapsByGnsid, "tenant-a_group0_pp0",
                 {4096, 256, 20480, 4096, 256, 20480, 4096, 256, 20480, 8192, 512, 8704, 40960});
    // L20 starts after 3 * (4096 + 256 + 20480) = 74,496 raw bytes:
    // idxK=8192, idxScale=512, k_cache_folded=8704, longKv=40960.
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(74496U).expectedLength,
        8192U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(82688U).expectedLength,
        512U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(83200U).expectedLength,
        8704U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(91904U).expectedLength,
        40960U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).namespaceName, "tenant-a_swa_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).offsetMap.size(), 43U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).valueSizeBytes, 43U * 69632U);

    // 4) vLLM-Ascend v0.30.0 deepseek-v4.1-flash only supports PP=1; PP>1 is rejected.
    KvModelConfig vllmPp2 = vllmBulk;
    vllmPp2.ppSize = 2;
    vllmPp2.ppLayerCounts = {20, 20};
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmPp2, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    // 5) SGLang Direct Linker (GPU page_size=256): bare fp8/fp8_e4m3 + flashmla is rejected
    //    because runtime GPU/env selects between V4 (149,760 B) and V41/V41_FP4 (73,728 B).
    KvModelConfig sglangCfg;
    sglangCfg.name = "deepseek-v4.1-flash";
    sglangCfg.baseKvns = "tenant-a";
    sglangCfg.blockSize = 256;
    sglangCfg.kvCacheDtype = CacheDtype::FP8_E4M3;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);

    // Explicit KVLayout.V4: C1=1 layer ([20]), C2=3 layers ([2,8,14], 128 slots), SWA=40 layers,
    // FP4 forced indexer.
    sglangCfg.sglang.kvLayout = SglangKvLayout::V4;
    status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 6U);
    ExpectSlices(mapsByGnsid, "tenant-a", {4096});
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_pp0")).namespaceName,
              "tenant-a_deepseek_v4_c1_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_pp0")).offsetMap.size(), 1U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_pp0")).valueSizeBytes, 149760U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_indexer_pp0")).namespaceName,
              "tenant-a_deepseek_v4_c1_indexer_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_indexer_pp0")).offsetMap.size(),
              1U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_indexer_pp0")).valueSizeBytes,
              17408U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_pp0")).namespaceName,
              "tenant-a_deepseek_v4_c2_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_pp0")).offsetMap.size(), 3U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_pp0")).valueSizeBytes, 225408U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_indexer_pp0")).namespaceName,
              "tenant-a_deepseek_v4_c2_indexer_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_indexer_pp0")).offsetMap.size(),
              3U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_indexer_pp0")).valueSizeBytes,
              26112U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).namespaceName, "tenant-a_swa_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).offsetMap.size(), 40U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).valueSizeBytes, 6000384U);

    ExpectSlices(mapsByGnsid, "tenant-a_deepseek_v4_c1_pp0", {149760});
    ExpectSlices(mapsByGnsid, "tenant-a_deepseek_v4_c1_indexer_pp0", {17408});
    ExpectSlices(mapsByGnsid, "tenant-a_deepseek_v4_c2_pp0", {74880, 74880, 74880});
    ExpectSlices(mapsByGnsid, "tenant-a_deepseek_v4_c2_indexer_pp0", {8704, 8704, 8704});
    ExpectSlices(mapsByGnsid, "tenant-a_swa_pp0", std::vector<std::uint32_t>(40, 149760));

    // 6) SGLang V41 / V41_FP4 / V41_FP4_NEW / V41_FP8:
    //    Main SWA pool is ALWAYS V41/V41_NEW (528 B/tok -> 40 * 135,168 = 5,406,720 B);
    //    never shrunk to FP4 (288 B/tok) even when kv_layout=v41_fp4/v41_fp4_new.
    for (const auto fp4Layout : {SglangKvLayout::V41, SglangKvLayout::V41_NEW,
                                 SglangKvLayout::V41_FP4, SglangKvLayout::V41_FP4_NEW}) {
        sglangCfg.sglang.kvLayout = fp4Layout;
        sglangCfg.sglang.enableEncoderSwaBoundedReplay = false;
        ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, mapsByGnsid).ok())
            << static_cast<int>(fp4Layout);
        ASSERT_EQ(mapsByGnsid.size(), 6U) << static_cast<int>(fp4Layout);
        ExpectSlices(mapsByGnsid, "tenant-a_deepseek_v4_c1_pp0", {73728});
        ExpectSlices(mapsByGnsid, "tenant-a_deepseek_v4_c1_indexer_pp0", {17408});
        ExpectSlices(mapsByGnsid, "tenant-a_deepseek_v4_c2_pp0", {36864, 36864, 36864});
        ExpectSlices(mapsByGnsid, "tenant-a_deepseek_v4_c2_indexer_pp0", {8704, 8704, 8704});
        ExpectSlices(mapsByGnsid, "tenant-a_swa_pp0", std::vector<std::uint32_t>(40, 135168));
        EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_pp0")).valueSizeBytes,
                  73728U)
            << static_cast<int>(fp4Layout);  // C1 (256 * 288)
        EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_pp0")).valueSizeBytes,
                  3U * 36864U)
            << static_cast<int>(fp4Layout);  // C2 (128 * 288)
        EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).namespaceName,
                  "tenant-a_swa_pp0")
            << static_cast<int>(fp4Layout);
        EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).valueSizeBytes, 40U * 135168U)
            << static_cast<int>(fp4Layout);  // 5,406,720 B
    }

    sglangCfg.sglang.kvLayout = SglangKvLayout::V41;
    sglangCfg.sglang.enableEncoderSwaBoundedReplay = true;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, mapsByGnsid).ok());
    ASSERT_EQ(mapsByGnsid.size(), 5U);
    ExpectSlices(mapsByGnsid, "tenant-a", {4096});
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_pp0")).valueSizeBytes,
              73728U);  // V41_FP4 C1 (256 slots)
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_pp0")).valueSizeBytes,
              3U * 36864U);  // V41_FP4 C2 (128 slots)

    sglangCfg.sglang.kvLayout = SglangKvLayout::V41_FP8;
    sglangCfg.sglang.enableEncoderSwaBoundedReplay = false;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, mapsByGnsid).ok());
    ASSERT_EQ(mapsByGnsid.size(), 6U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_pp0")).valueSizeBytes,
              135168U);  // V41 FP8 C1 (256 * 528 = 135,168)
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_pp0")).valueSizeBytes,
              3U * 67584U);  // V41 FP8 C2 (128 * 528 = 67,584)
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).valueSizeBytes,
              40U * 135168U);  // V41 FP8 SWA (5,406,720 B)

    // 7) SGLang DSV4.1 attention_backend x kv_layout cross-validation (sglang v0.5.23 L206-210):
    //    - trtllm accepts ONLY uniform_fp8 / fp8 / fp8_e4m3 (512 B/tok) and rejects v4 / v41*.
    //    - flashmla rejects uniform_fp8; flashmla_mega rejects v4; unknown backend is rejected.
    for (const auto trtllmOkDtype : {CacheDtype::FP8, CacheDtype::FP8_E4M3}) {
        auto trtCfg = sglangCfg;
        trtCfg.sglang.attentionBackend = SglangAttentionBackend::TRTLLM;
        trtCfg.kvCacheDtype = trtllmOkDtype;
        trtCfg.sglang.kvLayout = trtllmOkDtype == CacheDtype::FP8 ? SglangKvLayout::UNIFORM_FP8
                                                                  : SglangKvLayout::UNSPECIFIED;
        ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, trtCfg, mapsByGnsid).ok())
            << static_cast<int>(trtllmOkDtype);
        ASSERT_EQ(mapsByGnsid.size(), 6U) << static_cast<int>(trtllmOkDtype);
        EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c1_pp0")).valueSizeBytes,
                  256U * 512U)
            << static_cast<int>(trtllmOkDtype);  // 131,072 B
        EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_deepseek_v4_c2_pp0")).valueSizeBytes,
                  3U * 128U * 512U)
            << static_cast<int>(trtllmOkDtype);  // 196,608 B
        EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_swa_pp0")).valueSizeBytes,
                  40U * 256U * 512U)
            << static_cast<int>(trtllmOkDtype);  // 5,242,880 B
    }
    for (const auto trtllmBadLayout :
         {SglangKvLayout::V4, SglangKvLayout::V41, SglangKvLayout::V41_NEW, SglangKvLayout::V41_FP8,
          SglangKvLayout::V41_FP8_NEW, SglangKvLayout::V41_FP4, SglangKvLayout::V41_FP4_NEW}) {
        auto trtBad = sglangCfg;
        trtBad.sglang.attentionBackend = SglangAttentionBackend::TRTLLM;
        trtBad.sglang.kvLayout = trtllmBadLayout;
        EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, trtBad, mapsByGnsid).code,
                  StatusCode::UNSUPPORTED)
            << static_cast<int>(trtllmBadLayout);
    }

    auto flashmlaUniform = sglangCfg;
    flashmlaUniform.sglang.attentionBackend = SglangAttentionBackend::FLASHMLA;
    flashmlaUniform.sglang.kvLayout = SglangKvLayout::UNIFORM_FP8;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, flashmlaUniform, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    auto megaV4 = sglangCfg;
    megaV4.sglang.attentionBackend = SglangAttentionBackend::FLASHMLA_MEGA;
    megaV4.sglang.kvLayout = SglangKvLayout::V4;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, megaV4, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    auto unknownBackend = sglangCfg;
    unknownBackend.sglang.attentionBackend = SglangAttentionBackend::TILELANG;
    unknownBackend.sglang.kvLayout = SglangKvLayout::V41;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, unknownBackend, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    // 8) SGLang CUDA DSV4.1 enforces page_size=256, fp4-only low-ratio indexers, and rejects
    //    unsupported NPU/BF16 dtypes & PP>1.
    auto badCudaPage = sglangCfg;
    badCudaPage.blockSize = 128;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, badCudaPage, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);

    auto badIdxDtype = sglangCfg;
    badIdxDtype.indexerKvDtype = CacheDtype::FP8;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, badIdxDtype, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    auto badNpuDtype = sglangCfg;
    badNpuDtype.kvCacheDtype = CacheDtype::BF16;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, badNpuDtype, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    sglangCfg.ppSize = 2;
    sglangCfg.ppLayerCounts = {20, 20};
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);
}

TEST(KvOffsetMapTest, NamespaceSizeChecksProtocolLimits)
{
    std::size_t bytes = 0;
    EXPECT_EQ(ComputeNamespaceSize(
                  {
                      "ns", {1024, 0, 1024}
    },
                  bytes)
                  .code,
              StatusCode::INVALID_ARGUMENT);
    EXPECT_TRUE(ComputeNamespaceSize({"ns", {0xFFFFFFULL}}, bytes).ok());
    EXPECT_EQ(ComputeNamespaceSize({"ns", {0x1000000ULL}}, bytes).code,
              StatusCode::INVALID_ARGUMENT);
    const std::vector<std::uint64_t> slices(257U, 0xFFF000ULL);
    EXPECT_EQ(ComputeNamespaceSize({"ns", slices}, bytes).code, StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, SglangRejectsConflictingStageNamespaces)
{
    auto cfg = MakeGlm52SglangConfig();
    cfg.baseKvns = "tenant-725058";
    cfg.ppSize = 78;
    cfg.ppLayerCounts.assign(cfg.ppSize, 1);
    ASSERT_EQ(HashNamespace("tenant-725058_k_pp67"), HashNamespace("tenant-725058_indexer_pp6"));
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    const auto status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, maps);
    EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.message.find("gnsid collision"), std::string::npos);
}

TEST(KvOffsetMapTest, SglangPreservesPlanOrderAndAlignsSliceStarts)
{
    const auto cfg = MakeGlm52SglangConfig();
    std::vector<NamespaceSlicePlan> plans;
    ASSERT_TRUE(ComputeModelLayout(InferenceEngine::SGLANG, cfg, plans).ok());
    ASSERT_EQ(plans.size(), 3U);
    EXPECT_EQ(plans[0].namespaceName, "tenant-a_k_pp0");
    EXPECT_EQ(plans[1].namespaceName, "tenant-a_indexer_pp0");
    EXPECT_EQ(plans[2].namespaceName, "tenant-a");
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    const auto id = HashNamespace("tenant-a_indexer_pp0");
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, maps).ok());
    const auto& indexer = maps.at(id);
    const auto stride = 8704U;
    EXPECT_EQ(indexer.offsetMap.at(8448U).asuOffset, stride);
    EXPECT_EQ(indexer.valueSizeBytes, 77U * stride + 8448U);
}

TEST(KvOffsetMapTest, ParseInferenceEngineReportsInvalidValues)
{
    InferenceEngine engine = InferenceEngine::GENERIC;
    ASSERT_TRUE(ParseInferenceEngine("vllm_ascend", engine).ok());
    EXPECT_EQ(engine, InferenceEngine::VLLM_ASCEND);
    ASSERT_TRUE(ParseInferenceEngine("sglang", engine).ok());
    EXPECT_EQ(engine, InferenceEngine::SGLANG);
    EXPECT_EQ(ParseInferenceEngine("unknown", engine).code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(engine, InferenceEngine::SGLANG);
    ASSERT_TRUE(ParseInferenceEngine("generic", engine).ok());
    EXPECT_EQ(engine, InferenceEngine::GENERIC);
}

TEST(KvOffsetMapTest, ClientFileReaderKeepsRuntimeFieldsAndRejectsUnknownEngine)
{
    const std::string path = "kv-offset-map-runtime.conf";
    KvClientConfig config;
    std::ofstream(path) << "  # comment\nclient.client_id = 42\nkvns=tenant:first,second\n"
                        << "client.namespace_value_sizes = tenant:first : 512, second:256\n"
                        << "waitTimeoutMs=1000\n";
    ASSERT_TRUE(KvClientConfig::LoadFromFile(path, config).ok());
    EXPECT_EQ(config.clientId, "42");
    EXPECT_EQ(config.keyResolution.engine, InferenceEngine::GENERIC);
    EXPECT_EQ(config.namespaceValueSizes.at("tenant:first"), 512U);
    EXPECT_EQ(config.namespaceValueSizes.at("second"), 256U);
    EXPECT_EQ(config.timeoutMs, 1000U);
    EXPECT_EQ(config.attrs.count("model.name"), 0U);

    for (const auto* field :
         {"client.enable_offset_mapping=invalid", "client.namespace_value_sizes=a:0",
          "client.namespace_value_sizes=a:512,a:1024", "inference.engine=unknown",
          "client.namespace_value_sizes=tenant:first:512, , second:256,"}) {
        std::ofstream(path) << "kvns=tenant:first,second\n" << field << "\n";
        EXPECT_EQ(KvClientConfig::LoadFromFile(path, config).code, StatusCode::INVALID_ARGUMENT)
            << field;
    }
    std::remove(path.c_str());
}

TEST(KvOffsetMapTest, RejectsInvalidFinalAttributesDuringLayoutInitialization)
{
    NamespaceRemapper remapper;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    const std::string path = "kv-offset-map-config-test.conf";
    KvClientConfig cfg;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    for (const auto* fields :
         {"", "model.block_size=128\n",
          "model.name=glm-5.2\nmodel.block_size=128\nmodel.block_size=bad\n",
          "model.name=glm-5.2\nmodel.sglang.attention_backend=flashmla\n",
          "model.name=glm-5.2\nmodel.pp_size=2\n", "model.name=glm-5.2\nmodel.unknown=1\n"}) {
        std::ofstream(path)
            << "kvns=cache\ninference.engine=vllm_ascend\nclient.enable_offset_mapping=true\n"
            << fields;
        ASSERT_TRUE(KvClientConfig::LoadFromFile(path, cfg).ok());
        EXPECT_EQ(InitModelLayout(cfg, sizes, maps, remapper).code, StatusCode::INVALID_ARGUMENT)
            << fields;
        EXPECT_TRUE(maps.empty());
    }
    std::remove(path.c_str());
}

TEST(KvOffsetMapTest, InitializesMapsFromFinalAttributesRegardlessOfFieldOrder)
{
    NamespaceRemapper remapper;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    const std::string path = "kv-offset-map-attrs.conf";
    std::ofstream(path)
        << "kvns=tenant-a\nmodel.name=glm-5.2\nmodel.block_size=bad\nmodel.block_size=128\n"
        << "model.base_kvns=tenant-a\nmodel.kv_cache_dtype=c8\n"
        << "model.indexer_kv_dtype=int8\nmodel.use_layerwise=true\n"
        << "model.pp_layer_counts=40,38\nmodel.pp_size=2\nmodel.mtp_layers=1\n"
        << "inference.engine=vllm_ascend\nclient.enable_offset_mapping=true\n";
    KvClientConfig cfg;
    auto status = KvClientConfig::LoadFromFile(path, cfg);
    std::remove(path.c_str());
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(cfg.attrs.at("model.block_size"), "128");
    EXPECT_EQ(cfg.attrs.at("model.pp_layer_counts"), "40,38");
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    status = InitModelLayout(cfg, sizes, maps, remapper);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_FALSE(maps.empty());
}

TEST(KvOffsetMapTest, ModelLayoutAloneDeterminesNamespaceSizes)
{
    NamespaceRemapper remapper;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    const std::string path = "kv-offset-map-warmup.conf";
    KvClientConfig cfg;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    {
        std::ofstream file(path);
        file << "kvns=tenant-a\nclient.enable_offset_mapping=true\n"
             << "inference.engine=sglang\nclient.namespace_value_sizes=tenant-a:8192,extra:512\n"
             << "model.name=glm-5.2\nmodel.base_kvns=tenant-a\nmodel.block_size=64\n"
             << "model.kv_cache_dtype=fp8_e4m3\nmodel.indexer_kv_dtype=fp8_e4m3\n";
    }
    ASSERT_TRUE(KvClientConfig::LoadFromFile(path, cfg).ok());
    ASSERT_TRUE(InitModelLayout(cfg, sizes, maps, remapper).ok());
    EXPECT_EQ(sizes.count(HashNamespace("extra")), 0U);
    EXPECT_EQ(sizes.at(HashNamespace("tenant-a")), 4096U);
    EXPECT_EQ(sizes.at(HashNamespace("tenant-a_k_pp0")), 3274752U);
    const auto indexer = HashNamespace("tenant-a_indexer_pp0");
    EXPECT_EQ(sizes.at(indexer), 78U * 8448U);
    EXPECT_EQ(maps.at(indexer).valueSizeBytes, 678656U);

    std::remove(path.c_str());
}

TEST(KvOffsetMapTest, HotPathValidatesWarmupAndOutOfOrderModelSlices)
{
    NamespaceRemapper remapper;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    KvClientConfig clientCfg;
    clientCfg.keyResolution.engine = InferenceEngine::SGLANG;
    clientCfg.enableOffsetMapping = true;
    clientCfg.attrs = {
        {"model.name",                     "glm-5.2" },
        {"model.base_kvns",                "tenant-a"},
        {"model.block_size",               "64"      },
        {"model.kv_cache_dtype",           "fp8_e4m3"},
        {"model.indexer_kv_dtype",         "fp8_e4m3"},
        {"model.sglang.attention_backend", "flashmla"}
    };

    std::unordered_map<std::uint32_t, NamespaceOffsetMap> offsetMaps;
    ASSERT_TRUE(InitModelLayout(clientCfg, sizes, offsetMaps, remapper).ok());
    const std::uint32_t warmupGnsid = HashNamespace("tenant-a");
    ASSERT_EQ(sizes.count(warmupGnsid), 1U);
    EXPECT_EQ(sizes.at(warmupGnsid), 4096U);

    const auto main = HashNamespace("tenant-a_k_pp0");
    const auto indexer = HashNamespace("tenant-a_indexer_pp0");
    OffsetMapAligner aligner{offsetMaps};
    std::uint32_t offset = 650496U;
    ASSERT_TRUE(aligner.AlignEntry(indexer, offset, 8448U).ok());
    EXPECT_EQ(offset, 670208U);
    offset = 8448U;
    ASSERT_TRUE(aligner.AlignEntry(indexer, offset, 8448U).ok());
    EXPECT_EQ(offset, 8704U);
    offset = 41984U;
    ASSERT_TRUE(aligner.AlignEntry(main, offset, 41984U).ok());
    EXPECT_EQ(offset, 41984U);
    offset = 0;
    ASSERT_TRUE(aligner.AlignEntry(warmupGnsid, offset, 4096U).ok());
    EXPECT_EQ(offset, 0U);
    EXPECT_EQ(aligner.AlignEntry(main, offset, 40960U).code, StatusCode::INVALID_ARGUMENT);
    offset = 512U;
    EXPECT_EQ(aligner.AlignEntry(warmupGnsid, offset, 4096U).code, StatusCode::INVALID_ARGUMENT);
    offset = 0;
    for (auto length : {2048U, 8192U}) {
        EXPECT_EQ(aligner.AlignEntry(warmupGnsid, offset, length).code,
                  StatusCode::INVALID_ARGUMENT);
    }
    EXPECT_EQ(aligner.AlignEntry(HashNamespace("unknown-ns"), offset, 512U).code,
              StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, ConnectorKeysSelectTheComputedNamespaces)
{
    KeyResolutionConfig cfg;
    cfg.engine = InferenceEngine::SGLANG;
    auto resolver = CreateDefaultKeyResolver(cfg);
    ResolvedCacheKey resolved;
    const std::vector<std::string> pools{"k",
                                         "indexer",
                                         "deepseek_v4_c1",
                                         "deepseek_v4_c1_indexer",
                                         "deepseek_v4_c2",
                                         "deepseek_v4_c2_indexer",
                                         "swa"};
    // SGLang v0.5.23 _storage_suffix omits the TP rank for replicated MLA pools.
    for (const auto& pool : pools) {
        const auto key = "deadcafe0000_cp0_pp0_" + pool;
        ASSERT_TRUE(resolver->Resolve(CacheKey::FromString(key), "tenant-a", resolved).ok());
        EXPECT_EQ(resolved.gnsid, HashNamespace("tenant-a_" + pool + "_pp0"));
    }
    ASSERT_TRUE(resolver
                    ->Resolve(CacheKey::FromString("sglang_mooncake_store_warmup_key_deadbeef"),
                              "tenant-a", resolved)
                    .ok());
    EXPECT_EQ(resolved.gnsid, HashNamespace("tenant-a"));

    cfg.engine = InferenceEngine::VLLM_ASCEND;
    resolver = CreateDefaultKeyResolver(cfg);
    // vLLM-Ascend v0.30.0 _get_key_prefix keeps group and PP in each bulk key.
    for (const auto group : {0, 2, 11}) {
        const auto key =
            "deepseek-v4.1-flash@dcp:0@head_or_tp_rank:0@pp_rank:0@group:" + std::to_string(group) +
            "@cache_role:kv@cache_family:default@deadcafe";
        ASSERT_TRUE(resolver->Resolve(CacheKey::FromString(key), "tenant-a", resolved).ok());
        EXPECT_EQ(resolved.gnsid, HashNamespace("tenant-a_group" + std::to_string(group) + "_pp0"));
    }
}

TEST(KvOffsetMapTest, DisabledMappingSkipsModelValidationAndKeepsManualSizes)
{
    const std::string path = "kv-offset-map-disabled.conf";
    for (const auto* setting : {"", "client.enable_offset_mapping=false\n"}) {
        std::ofstream(path)
            << "kvns=default\nmodel.name=glm-5.2\nclient.namespace_value_sizes=default:4096\n"
            << setting;
        KvClientConfig cfg;
        auto status = KvClientConfig::LoadFromFile(path, cfg);
        std::remove(path.c_str());
        ASSERT_TRUE(status.ok()) << status.message;
        EXPECT_FALSE(cfg.enableOffsetMapping);
        std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
        NamespaceRemapper remapper;
        std::unordered_map<std::uint32_t, std::size_t> sizes;
        ASSERT_TRUE(InitModelLayout(cfg, sizes, maps, remapper).ok());
        EXPECT_TRUE(remapper.remapBySourceGnsid.empty());
        EXPECT_TRUE(maps.empty());
        EXPECT_EQ(sizes.at(HashNamespace("default")), 4096U);
    }
}

TEST(KvOffsetMapTest, InitWithoutModelKeepsManualNamespaceSizes)
{
    NamespaceRemapper remapper;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    KvClientConfig cfg;
    cfg.keyResolution.engine = InferenceEngine::SGLANG;
    const auto gnsid = HashNamespace("legacy");
    cfg.namespaceValueSizes.emplace("legacy", 8192);
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    ASSERT_TRUE(InitModelLayout(cfg, sizes, maps, remapper).ok());
    EXPECT_TRUE(maps.empty());
    ASSERT_EQ(sizes.size(), 1U);
    EXPECT_EQ(sizes.at(gnsid), 8192U);

    OffsetMapAligner aligner{maps};
    std::uint32_t offset = 512;
    ASSERT_TRUE(aligner.AlignEntry(gnsid, offset, 4096).ok());
    EXPECT_EQ(offset, 512U);
}

TEST(KvOffsetMapTest, FirstLookupAcceptsBothGnsidExtremes)
{
    for (const auto gnsid : {std::uint32_t{0}, std::numeric_limits<std::uint32_t>::max()}) {
        std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
        maps[gnsid].offsetMap.emplace(0, OffsetMapEntry{0, 512});
        OffsetMapAligner aligner{maps};
        std::uint32_t offset = 0;
        EXPECT_TRUE(aligner.AlignEntry(gnsid, offset, 512).ok()) << gnsid;
    }
}

TEST(KvOffsetMapTest, IdentityLayoutStillValidatesSliceBoundaries)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, MakeGlm52SglangConfig(), maps).ok());
    const auto gnsid = HashNamespace("tenant-a_k_pp0");
    OffsetMapAligner aligner{maps};
    std::uint32_t offset = 41984U;
    EXPECT_TRUE(aligner.AlignEntry(gnsid, offset, 41984U).ok());
    EXPECT_EQ(offset, 41984U);
    EXPECT_EQ(aligner.AlignEntry(gnsid, offset, 256).code, StatusCode::INVALID_ARGUMENT);
    offset = 512;
    EXPECT_EQ(aligner.AlignEntry(gnsid, offset, 512).code, StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, Glm53FlashVllmAscendHybridKdaDsaExactLayoutsAndGuards)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;

    // 1) vLLM-Ascend layerwise is unsupported (group1 KPool tail has prefix_cacheable=False).
    KvModelConfig vllmLayerwise;
    vllmLayerwise.name = "glm-5.3-flash";
    vllmLayerwise.baseKvns = "tenant-a";
    vllmLayerwise.blockSize = 4352;
    vllmLayerwise.kvCacheDtype = CacheDtype::BF16;
    vllmLayerwise.tpSize = 1;
    vllmLayerwise.useLayerwise = true;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmLayerwise, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    // 2) SGLang v0.5.23 Direct Linker is unsupported (HybridLinearKVPool + DSATokenToKVPool).
    KvModelConfig sglangCfg;
    sglangCfg.name = "glm-5.3-flash";
    sglangCfg.baseKvns = "tenant-a";
    sglangCfg.blockSize = 256;
    sglangCfg.kvCacheDtype = CacheDtype::BF16;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    // 3) vLLM-Ascend BF16 bulk TP=1 (block_size=4352, verified live on vllm-ascend v0.30.0):
    //    - group0: 11 DSA layers * [4,456,448 B MLA, 278,528 B BF16 KPool indexer] = 52,084,736 B
    //    - group1 skipped (KPool tail, prefix_cacheable=False)
    //    - group2: 12 KDA layers * [147,456 B conv, 4,194,304 B recurrent] = 52,101,120 B
    //    - group3: 11 KDA layers * [147,456 B conv, 4,194,304 B recurrent] = 47,759,360 B
    //    - group4: 11 KDA layers * [147,456 B conv, 4,194,304 B recurrent] = 47,759,360 B
    KvModelConfig vllmBf16 = vllmLayerwise;
    vllmBf16.useLayerwise = false;
    auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmBf16, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 4U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).namespaceName,
              "tenant-a_group0_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.size(), 22U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(0U).expectedLength,
              4456448U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(4456448U).expectedLength,
        278528U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes, 52084736U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).namespaceName,
              "tenant-a_group2_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.size(), 24U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(0U).expectedLength,
              147456U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(147456U).expectedLength,
        4194304U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).valueSizeBytes, 52101120U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group3_pp0")).namespaceName,
              "tenant-a_group3_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group3_pp0")).offsetMap.size(), 22U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group3_pp0")).valueSizeBytes, 47759360U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group4_pp0")).namespaceName,
              "tenant-a_group4_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group4_pp0")).offsetMap.size(), 22U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group4_pp0")).valueSizeBytes, 47759360U);

    // 4) vLLM-Ascend C8/INT8 bulk TP=1 (block_size=8320, verified live on vllm-ascend v0.30.0):
    //    - group0: 11 * [8320 * 528 = 4,392,960 B, (8320/4) * 256 = 532,480 B] = 54,179,840 B
    KvModelConfig vllmC8 = vllmBf16;
    vllmC8.kvCacheDtype = CacheDtype::C8;
    vllmC8.blockSize = 8320;
    status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmC8, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 4U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(0U).expectedLength,
              4392960U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.at(4392960U).expectedLength,
        532480U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes, 54179840U);

    // 5) TP=8 scaling (linear_num_heads=64 -> 8 local heads; C8 block_size=1152) & TP=64 512B pad:
    //    At TP=64, conv_state = 2,304 B (non-512B aligned -> +256 B padding per KDA layer!).
    KvModelConfig vllmC8Tp8 = vllmC8;
    vllmC8Tp8.tpSize = 8;
    vllmC8Tp8.blockSize = 1152;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmC8Tp8, mapsByGnsid).ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes,
              11U * (1152U * 528U + (1152U / 4U) * 256U));
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(0U).expectedLength,
              18432U);
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(18432U).expectedLength,
        524288U);

    KvModelConfig vllmBf16Tp64 = vllmBf16;
    vllmBf16Tp64.tpSize = 64;
    vllmBf16Tp64.blockSize = 128;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmBf16Tp64, mapsByGnsid).ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(0U).expectedLength,
              2304U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(2304U).asuOffset,
              2560U);  // padded +256B
    EXPECT_EQ(
        mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(2304U).expectedLength,
        65536U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).valueSizeBytes,
              12U * (2560U + 65536U));

    // 6) MTP=1 (num_spec=1 -> conv width 4) and MTP with num_speculative_tokens=2
    //    (engine reuses the 1 physical MTP DSA layer in group0, while KDA conv_state widens to
    //    width 5 = 245,760 B).
    KvModelConfig vllmMtp = vllmBf16;
    vllmMtp.mtpLayers = 1;
    vllmMtp.vllm.numSpeculativeTokens = 1;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmMtp, mapsByGnsid).ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.size(), 24U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(0U).expectedLength,
              196608U);  // 24576 * 4 * 2

    KvModelConfig vllmMtp2 = vllmMtp;
    vllmMtp2.vllm.numSpeculativeTokens = 2;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmMtp2, mapsByGnsid).ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.size(),
              24U);  // still 11 + 1 reused MTP layer
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes,
              12U * (4456448U + 278528U));
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(0U).expectedLength,
              245760U);  // 24576 * 5 * 2
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).valueSizeBytes,
              12U * (245760U + 4194304U));
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group3_pp0")).valueSizeBytes,
              11U * (245760U + 4194304U));
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group4_pp0")).valueSizeBytes,
              11U * (245760U + 4194304U));

    // 7) mamba_cache_dtype=float32 widens conv_state to FP32 (294,912 B) and shifts effective
    //    block_size (TP=1 BF16: 4480, TP=1 C8: 8576).
    KvModelConfig vllmFp32Mamba = vllmBf16;
    vllmFp32Mamba.vllm.mambaCacheDtype = MambaCacheDtype::FP32;
    vllmFp32Mamba.blockSize = 4480;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmFp32Mamba, mapsByGnsid).ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes,
              11U * (4480U * 1024U + (4480U / 4U) * 256U));
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(0U).expectedLength,
              294912U);  // 24576 * 3 * 4
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).valueSizeBytes,
              12U * (294912U + 4194304U));
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group3_pp0")).valueSizeBytes,
              11U * (294912U + 4194304U));

    KvModelConfig vllmC8Fp32Mamba = vllmC8;
    vllmC8Fp32Mamba.vllm.mambaCacheDtype = MambaCacheDtype::FP32;
    vllmC8Fp32Mamba.blockSize = 8576;
    ASSERT_TRUE(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmC8Fp32Mamba, mapsByGnsid).ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes,
              11U * (8576U * 528U + (8576U / 4U) * 256U));
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group2_pp0")).offsetMap.at(0U).expectedLength,
              294912U);

    // 8) FP8 requires A5 (FP8_ATTENTION); fp8_e4m3 and turboquant_4bit_nc are unsupported on
    //    vllm-ascend v0.30.0 glm5_next.
    KvModelConfig vllmFp8A5 = vllmC8;
    vllmFp8A5.kvCacheDtype = CacheDtype::FP8;
    vllmFp8A5.vllm.deviceType = AscendDeviceType::A5;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmFp8A5, mapsByGnsid).ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes, 54179840U);

    KvModelConfig vllmFp8A2 = vllmFp8A5;
    vllmFp8A2.vllm.deviceType = AscendDeviceType::A2;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmFp8A2, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    KvModelConfig vllmFp8E4m3 = vllmC8;
    vllmFp8E4m3.kvCacheDtype = CacheDtype::FP8_E4M3;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmFp8E4m3, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    KvModelConfig vllmTq4 = vllmBf16;
    vllmTq4.kvCacheDtype = CacheDtype::TURBOQUANT_4BIT_NC;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmTq4, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    // 9) Strict validation guards: too-small block_size, mismatched C8 block_size, non-BF16
    //    indexer_dtype, invalid tp_size, PP>1, num_spec>7, num_spec without mtp_layers.
    auto badBlock = vllmBf16;
    badBlock.blockSize = 128;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badBlock, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);

    auto badFp32Block = vllmFp32Mamba;
    badFp32Block.blockSize = 4352;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badFp32Block, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);

    auto badC8Block = vllmC8;
    badC8Block.blockSize = 8448;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badC8Block, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);

    auto badSpecNoMtp = vllmBf16;
    badSpecNoMtp.vllm.numSpeculativeTokens = 2;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badSpecNoMtp, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);

    auto badSpecTooBig = vllmMtp;
    badSpecTooBig.vllm.numSpeculativeTokens = 8;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badSpecTooBig, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);

    auto badIdxDtype = vllmBf16;
    badIdxDtype.indexerKvDtype = CacheDtype::INT8;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badIdxDtype, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);

    auto badTp = vllmBf16;
    badTp.tpSize = 3;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badTp, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);

    auto badPp = vllmBf16;
    badPp.ppSize = 2;
    badPp.ppLayerCounts = {23, 22};
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badPp, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);
}

}  // namespace
}  // namespace kv::test
