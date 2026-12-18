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

namespace kv::test {
namespace {

constexpr std::uint32_t kTestOffsetAlignment = 512;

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
                                         const std::vector<std::uint32_t>& indexer)
{
    // Official GLM-5.2/5.3 config.json indexer_types, in physical-layer order.
    const std::vector<std::uint32_t> active{0,  1,  2,  6,  10, 14, 18, 22, 26, 30, 34,
                                            38, 42, 46, 50, 54, 58, 62, 66, 70, 74};
    std::vector<std::uint32_t> lengths;
    for (auto layer = first; layer < last; ++layer) {
        lengths.insert(lengths.end(), main.begin(), main.end());
        if (std::find(active.begin(), active.end(), layer) != active.end()) {
            lengths.insert(lengths.end(), indexer.begin(), indexer.end());
        }
    }
    return lengths;
}

TEST(KvOffsetMapTest, SizeOnlyCalculationMatchesSliceOffsetsWithAndWithoutPadding)
{
    const NamespaceSlicePlan plan{
        "ns", {256, 1024, 17}
    };
    for (const auto alignment : {0U, 512U, 1024U}) {
        std::size_t bytes = 0;
        ASSERT_TRUE(ComputeNamespaceSize(plan, alignment, bytes).ok());
        std::vector<std::uint32_t> offsets;
        std::size_t withOffsets = 0;
        ASSERT_TRUE(ComputeNamespaceSize(plan, alignment, withOffsets, &offsets).ok());
        EXPECT_EQ(bytes, withOffsets);
        ASSERT_EQ(offsets.size(), 3U);
        EXPECT_EQ(offsets[1], alignment == 0 ? 256U : alignment);
        EXPECT_EQ(bytes, (alignment == 0 ? 256U : alignment) + 1024U + 17U);
    }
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
    const auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, MakeGlm52VllmConfig(true),
                                            kTestOffsetAlignment, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 1U);

    const auto& nsMap = mapsByGnsid.at(HashNamespace("tenant-a"));
    EXPECT_EQ(nsMap.namespaceName, "tenant-a");
    EXPECT_EQ(nsMap.valueSizeBytes, 6904320U);
    EXPECT_EQ(nsMap.logicalSizeBytes, 6898944U);
    EXPECT_EQ(nsMap.offsetMap.size(), 120U);

    ExpectSlices(mapsByGnsid, "tenant-a", GlmVllmSlices(0, 78, {83968}, {16384, 256}));

    // Layer 0: main KV (83,968), indexer K (16,384), indexer scale (256 -> +256 pad).
    EXPECT_EQ(nsMap.offsetMap.at(0U).asuOffset, 0U);
    EXPECT_EQ(nsMap.offsetMap.at(0U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(83968U).asuOffset, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(83968U).expectedLength, 16384U);
    EXPECT_EQ(nsMap.offsetMap.at(100352U).asuOffset, 100352U);
    EXPECT_EQ(nsMap.offsetMap.at(100352U).expectedLength, 256U);

    // Layer 1 starts shifted by +256 B; Layer 2 starts shifted by +512 B.
    EXPECT_EQ(nsMap.offsetMap.at(100608U).asuOffset, 100864U);
    EXPECT_EQ(nsMap.offsetMap.at(100608U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(201216U).asuOffset, 201728U);
    EXPECT_EQ(nsMap.offsetMap.at(201216U).expectedLength, 83968U);

    // Layer 3 is the first 'shared' layer (no indexer). Layer 4 main KV begins at raw=385,792.
    EXPECT_EQ(nsMap.offsetMap.at(301824U).asuOffset, 302592U);
    EXPECT_EQ(nsMap.offsetMap.at(301824U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(385792U).asuOffset, 386560U);
    EXPECT_EQ(nsMap.offsetMap.at(385792U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(469760U).asuOffset, 470528U);
    EXPECT_EQ(nsMap.offsetMap.at(469760U).expectedLength, 83968U);

    // Layer 6 is the next 'full' active indexer layer.
    EXPECT_EQ(nsMap.offsetMap.at(553728U).asuOffset, 554496U);
    EXPECT_EQ(nsMap.offsetMap.at(553728U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(637696U).asuOffset, 638464U);
    EXPECT_EQ(nsMap.offsetMap.at(637696U).expectedLength, 16384U);
    EXPECT_EQ(nsMap.offsetMap.at(654080U).asuOffset, 654848U);
    EXPECT_EQ(nsMap.offsetMap.at(654080U).expectedLength, 256U);

    // Last slice (Layer 77 main KV): raw=6,814,976 -> asu=6,820,352 (21 * 256 = +5,376 B).
    EXPECT_EQ(nsMap.offsetMap.at(6814976U).asuOffset, 6820352U);
    EXPECT_EQ(nsMap.offsetMap.at(6814976U).expectedLength, 83968U);

    // PP=2 with explicit 42/36 split: stage 0 has 12 active indexers, stage 1 has 9 active
    // indexers.
    auto ppCfg = MakeGlm52VllmConfig(true);
    ppCfg.ppSize = 2;
    ppCfg.ppLayerCounts = {42, 36};
    ASSERT_TRUE(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, ppCfg, kTestOffsetAlignment, mapsByGnsid)
            .ok());
    ASSERT_EQ(mapsByGnsid.size(), 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).namespaceName, "tenant-a_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).valueSizeBytes, 3729408U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).namespaceName, "tenant-a_pp1");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).valueSizeBytes, 3174912U);

    // Explicit vLLM PP=4 partition: [19, 20, 20, 19].
    // Active indexers per stage: pp0=[0,1,2,6,10,14,18] (7, ends with active L18 scale unpadded),
    // pp1=[22,26,30,34,38] (5, ends with active L38 scale unpadded),
    // pp2=[42,46,50,54,58] (5, ends with active L58 scale unpadded),
    // pp3=[62,66,70,74] (4, ends with shared L77).
    auto pp4Cfg = MakeGlm52VllmConfig(true);
    pp4Cfg.ppSize = 4;
    pp4Cfg.ppLayerCounts = {19, 20, 20, 19};
    ASSERT_TRUE(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, pp4Cfg, kTestOffsetAlignment, mapsByGnsid)
            .ok());
    ASSERT_EQ(mapsByGnsid.size(), 4U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).namespaceName, "tenant-a_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).offsetMap.size(), 19U + 7U * 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp0")).valueSizeBytes,
              19U * 83968U + 6U * (16384U + 512U) + 16384U + 256U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).namespaceName, "tenant-a_pp1");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).offsetMap.size(), 20U + 5U * 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp1")).valueSizeBytes,
              20U * 83968U + 4U * (16384U + 512U) + 16384U + 256U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp2")).namespaceName, "tenant-a_pp2");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp2")).offsetMap.size(), 20U + 5U * 2U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp2")).valueSizeBytes,
              20U * 83968U + 4U * (16384U + 512U) + 16384U + 256U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp3")).namespaceName, "tenant-a_pp3");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp3")).offsetMap.size(), 19U + 4U * 2U);
    const std::uint32_t stageBounds[] = {0, 19, 39, 59, 78};
    for (std::uint32_t stage = 0; stage < 4; ++stage) {
        ExpectSlices(
            mapsByGnsid, "tenant-a_pp" + std::to_string(stage),
            GlmVllmSlices(stageBounds[stage], stageBounds[stage + 1], {83968}, {16384, 256}));
    }
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_pp3")).valueSizeBytes,
              19U * 83968U + 4U * (16384U + 512U));
}

TEST(KvOffsetMapTest, Glm52VllmAscendBf16DtypesAndMtp)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;

    // BF16 main KV with explicit int8 indexer: two main slices (131,072 + 16,384) + int8 indexer.
    auto bf16Cfg = MakeGlm52VllmConfig(true);
    bf16Cfg.kvCacheDtype = CacheDtype::BF16;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, bf16Cfg, kTestOffsetAlignment,
                                    mapsByGnsid)
                    .ok());
    ASSERT_EQ(mapsByGnsid.size(), 1U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.size(), 198U);  // 78*2 + 21*2
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(0U).expectedLength, 131072U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(131072U).expectedLength,
              16384U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(147456U).expectedLength,
              16384U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(163840U).expectedLength, 256U);

    // BF16 main KV with omitted indexer_kv_dtype defaults to BF16 indexer (32,768 B, no scale),
    // matching vllm-ascend v0.30.0 unquantized GLM-5.2/5.3 default.
    auto bf16DefaultIdx = bf16Cfg;
    bf16DefaultIdx.indexerKvDtype = CacheDtype::UNSPECIFIED;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, bf16DefaultIdx,
                                    kTestOffsetAlignment, mapsByGnsid)
                    .ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.size(), 177U);  // 78*2 + 21*1
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(147456U).expectedLength,
              32768U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).valueSizeBytes, 12189696U);

    // Production int8 alias + fp8 indexer (4 B/tok FP32 scale -> 512 B/slice, all 512B-aligned).
    auto int8Fp8Cfg = MakeGlm52VllmConfig(true);
    int8Fp8Cfg.kvCacheDtype = CacheDtype::INT8;
    int8Fp8Cfg.indexerKvDtype = CacheDtype::FP8;
    int8Fp8Cfg.vllm.deviceType = AscendDeviceType::A5;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, int8Fp8Cfg, kTestOffsetAlignment,
                                    mapsByGnsid)
                    .ok());
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.at(100352U).expectedLength, 512U);

    // MTP layer (1 extra layer with active indexer) at PP=1 -> tenant-a (vllm-ascend v0.30.0).
    auto mtpCfg = MakeGlm52VllmConfig(true);
    mtpCfg.mtpLayers = 1;
    ASSERT_TRUE(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, mtpCfg, kTestOffsetAlignment, mapsByGnsid)
            .ok());
    ASSERT_EQ(mapsByGnsid.size(), 1U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).namespaceName, "tenant-a");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).offsetMap.size(), 123U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).valueSizeBytes, 7004928U);
}

TEST(KvOffsetMapTest, QuantizedGlmSeparatesMainAndIndexerFormats)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    auto cfg = MakeGlm52VllmConfig(true);
    cfg.indexerKvDtype = CacheDtype::UNSPECIFIED;
    auto compute = [&] {
        return ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, cfg, 512, maps);
    };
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
    ExpectSlices(maps, "tenant-a", GlmVllmSlices(0, 78, {49408}, {16384, 256}));
}

TEST(KvOffsetMapTest, VllmDsaConnectorKeysResolveToPlannedNamespaces)
{
    constexpr auto engine = InferenceEngine::VLLM_ASCEND;
    auto resolver = CreateDefaultKeyResolver({engine}, 0U);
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
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, MakeGlm52VllmConfig(false),
                            kTestOffsetAlignment, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(mapsByGnsid.size(), 1U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).namespaceName,
              "tenant-a_group0_pp0");
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).valueSizeBytes, 6904320U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_group0_pp0")).offsetMap.size(), 120U);

    // layerwise_max_transfer_bytes is invalid on bulk mode.
    auto badBulk = MakeGlm52VllmConfig(false);
    badBulk.vllm.layerwiseMaxTransferBytes = 65536U;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badBulk, kTestOffsetAlignment,
                                  mapsByGnsid)
                  .code,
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
            const auto status =
                ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, cfg, kTestOffsetAlignment, maps);
            ASSERT_TRUE(status.ok()) << status.message;
            ASSERT_EQ(maps.size(), 1U);
            ExpectSlices(maps, layerwise ? "tenant-a" : "tenant-a_group0_pp0",
                         GlmVllmSlices(0, 78, {262144, 32768}, {32768, 512}));
        }
    }
}

TEST(KvOffsetMapTest, Glm52SglangDirectLinkerFlashMlaTrtllmAndStrictValidation)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    auto cfg = MakeGlm52SglangConfig();
    auto status =
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kTestOffsetAlignment, mapsByGnsid);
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
        status =
            ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kTestOffsetAlignment, mapsByGnsid);
        ASSERT_TRUE(status.ok()) << status.message;
        ASSERT_EQ(mapsByGnsid.size(), 3U);
        const std::uint32_t mainBytes =
            cfg.sglang.attentionBackend == SglangAttentionBackend::FLASHMLA_KV ? 41984U : 36864U;
        ExpectSlices(mapsByGnsid, "tenant-a_k_pp0", std::vector<std::uint32_t>(78, mainBytes));
        ExpectSlices(mapsByGnsid, "tenant-a_indexer_pp0", std::vector<std::uint32_t>(78, 8448));
    }
    cfg.sglang.attentionBackend = SglangAttentionBackend::FLASHMLA_MEGA;
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kTestOffsetAlignment, mapsByGnsid).code,
        StatusCode::UNSUPPORTED);
    cfg.sglang.attentionBackend = SglangAttentionBackend::TRTLLM;

    // sglang v0.5.23 IndexKeyCache for GLM DSA does not support FP4 indexer (132 B/tok only).
    auto badFp4Idx = cfg;
    badFp4Idx.indexerKvDtype = CacheDtype::FP4;
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, badFp4Idx, kTestOffsetAlignment, mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    // sglang v0.5.23 CUDA DSA physical page size must be 64 (rejects vLLM's 128).
    auto badBlockSize = MakeGlm52SglangConfig();
    badBlockSize.blockSize = 128;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, badBlockSize, kTestOffsetAlignment,
                                  mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    // Explicit SGLang PP=4 partition: [19, 19, 20, 20] layers across pp0..pp3.
    auto ppCfg = MakeGlm52SglangConfig();
    ppCfg.ppSize = 4;
    ppCfg.ppLayerCounts = {19, 19, 20, 20};
    ASSERT_TRUE(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, ppCfg, kTestOffsetAlignment, mapsByGnsid)
            .ok());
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
    const auto status =
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kTestOffsetAlignment, mapsByGnsid);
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
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kTestOffsetAlignment, mapsByGnsid).code,
        StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, Glm53ReusesDsaExpandersViaDataOnly)
{
    auto vllmCfg = MakeGlm52VllmConfig(true);
    vllmCfg.name = "glm-5.3";
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmCfg, kTestOffsetAlignment,
                                      mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a")).valueSizeBytes, 6904320U);

    ExpectSlices(mapsByGnsid, "tenant-a", GlmVllmSlices(0, 78, {83968}, {16384, 256}));

    auto sglangCfg = MakeGlm52SglangConfig();
    sglangCfg.name = "glm-5.3";
    status =
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kTestOffsetAlignment, mapsByGnsid);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_k_pp0")).valueSizeBytes, 3274752U);
    EXPECT_EQ(mapsByGnsid.at(HashNamespace("tenant-a_indexer_pp0")).valueSizeBytes, 678656U);
    ExpectSlices(mapsByGnsid, "tenant-a_k_pp0", std::vector<std::uint32_t>(78, 41984));
    ExpectSlices(mapsByGnsid, "tenant-a_indexer_pp0", std::vector<std::uint32_t>(78, 8448));
}

TEST(KvOffsetMapTest, NamespaceSizeChecksProtocolLimits)
{
    std::size_t bytes = 0;
    EXPECT_EQ(ComputeNamespaceSize(
                  {
                      "ns", {1024, 0, 1024}
    },
                  512, bytes)
                  .code,
              StatusCode::INVALID_ARGUMENT);
    EXPECT_TRUE(ComputeNamespaceSize({"ns", {0xFFFFFFULL}}, 512, bytes).ok());
    EXPECT_EQ(ComputeNamespaceSize({"ns", {0x1000000ULL}}, 512, bytes).code,
              StatusCode::INVALID_ARGUMENT);
    const std::vector<std::uint64_t> slices(257U, 0xFFF000ULL);
    EXPECT_EQ(ComputeNamespaceSize({"ns", slices}, 512, bytes).code, StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, SglangRejectsConflictingStageNamespaces)
{
    auto cfg = MakeGlm52SglangConfig();
    cfg.baseKvns = "tenant-725058";
    cfg.ppSize = 78;
    cfg.ppLayerCounts.assign(cfg.ppSize, 1);
    ASSERT_EQ(HashNamespace("tenant-725058_k_pp67"), HashNamespace("tenant-725058_indexer_pp6"));
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    const auto status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, 512, maps);
    EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.message.find("gnsid collision"), std::string::npos);
}

TEST(KvOffsetMapTest, SglangPreservesPlanOrderAndUsesConfiguredAlignment)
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
    for (const auto alignment : {0U, 1024U}) {
        ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, alignment, maps).ok());
        const auto& indexer = maps.at(id);
        const auto stride = alignment == 0 ? 8448U : 9216U;
        EXPECT_EQ(indexer.offsetMap.at(8448U).asuOffset, stride);
        EXPECT_EQ(indexer.valueSizeBytes, 77U * stride + 8448U);
    }
}

TEST(KvOffsetMapTest, ClientFileReaderKeepsRuntimeFieldsAndEngineFallback)
{
    const std::string path = "kv-offset-map-runtime.conf";
    KvClientConfig config;
    std::ofstream(path) << "  # comment\nclient.client_id = 42\ninference.engine = unknown\n"
                        << "client.namespace_value_sizes = tenant:first : 512, , second:256,\n"
                        << "client.offset_alignment=0\nwaitTimeoutMs=1000\n";
    ASSERT_TRUE(KvClientConfig::LoadFromFile(path, config).ok());
    EXPECT_EQ(config.clientId, "42");
    EXPECT_EQ(config.keyResolution.engine, InferenceEngine::GENERIC);
    EXPECT_EQ(config.namespaceValueSizes.at("tenant:first"), 512U);
    EXPECT_EQ(config.namespaceValueSizes.at("second"), 256U);
    EXPECT_EQ(config.offsetAlignmentBytes, 0);
    EXPECT_EQ(config.timeoutMs, 1000U);
    EXPECT_EQ(config.attrs.count("model.name"), 0U);

    for (const auto* field :
         {"client.enable_offset_mapping=invalid", "client.offset_alignment=-1",
          "client.offset_alignment=512x", "client.offset_alignment=4294967296",
          "client.namespace_value_sizes=a:0", "client.namespace_value_sizes=a:512,a:1024"}) {
        std::ofstream(path) << field << "\n";
        EXPECT_EQ(KvClientConfig::LoadFromFile(path, config).code, StatusCode::INVALID_ARGUMENT)
            << field;
    }
    std::remove(path.c_str());
}

TEST(KvOffsetMapTest, RejectsInvalidFinalAttributesDuringLayoutInitialization)
{
    const std::string path = "kv-offset-map-config-test.conf";
    KvClientConfig cfg;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    for (const auto* fields :
         {"", "model.block_size=128\n",
          "model.name=glm-5.2\nmodel.block_size=128\nmodel.block_size=bad\n",
          "model.name=glm-5.2\nmodel.sglang.attention_backend=flashmla\n",
          "model.name=glm-5.2\nmodel.pp_size=2\n", "model.name=glm-5.2\nmodel.unknown=1\n"}) {
        std::ofstream(path) << "inference.engine=vllm_ascend\nclient.enable_offset_mapping=true\n"
                            << fields;
        ASSERT_TRUE(KvClientConfig::LoadFromFile(path, cfg).ok());
        EXPECT_EQ(InitModelOffsetMaps(cfg, sizes, maps).code, StatusCode::INVALID_ARGUMENT)
            << fields;
        EXPECT_TRUE(maps.empty());
    }
    std::remove(path.c_str());
}

TEST(KvOffsetMapTest, InitializesMapsFromFinalAttributesRegardlessOfFieldOrder)
{
    const std::string path = "kv-offset-map-attrs.conf";
    std::ofstream(path) << "model.name=glm-5.2\nmodel.block_size=bad\nmodel.block_size=128\n"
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
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    status = InitModelOffsetMaps(cfg, sizes, maps);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_FALSE(maps.empty());
}

TEST(KvOffsetMapTest, ModelLayoutAloneDeterminesNamespaceSizes)
{
    const std::string path = "kv-offset-map-warmup.conf";
    KvClientConfig cfg;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    {
        std::ofstream file(path);
        file << "client.enable_offset_mapping=true\ninference.engine=sglang\n"
             << "client.namespace_value_sizes=tenant-a:8192,extra:512\n"
             << "model.name=glm-5.2\nmodel.base_kvns=tenant-a\nmodel.block_size=64\n"
             << "model.kv_cache_dtype=fp8_e4m3\nmodel.indexer_kv_dtype=fp8_e4m3\n";
    }
    ASSERT_TRUE(KvClientConfig::LoadFromFile(path, cfg).ok());
    ASSERT_TRUE(InitModelOffsetMaps(cfg, sizes, maps).ok());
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
    KvClientConfig clientCfg;
    clientCfg.keyResolution.engine = InferenceEngine::SGLANG;
    clientCfg.enableOffsetMapping = true;
    clientCfg.offsetAlignmentBytes = kTestOffsetAlignment;
    clientCfg.attrs = {
        {"model.name",                     "glm-5.2" },
        {"model.base_kvns",                "tenant-a"},
        {"model.block_size",               "64"      },
        {"model.kv_cache_dtype",           "fp8_e4m3"},
        {"model.indexer_kv_dtype",         "fp8_e4m3"},
        {"model.sglang.attention_backend", "flashmla"}
    };

    std::unordered_map<std::uint32_t, std::size_t> valueSizes;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> offsetMaps;
    ASSERT_TRUE(InitModelOffsetMaps(clientCfg, valueSizes, offsetMaps).ok());
    const std::uint32_t warmupGnsid = HashNamespace("tenant-a");
    ASSERT_EQ(valueSizes.count(warmupGnsid), 1U);
    EXPECT_EQ(valueSizes.at(warmupGnsid), 4096U);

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

TEST(KvOffsetMapTest, AcceptsZeroAlignmentWithModel)
{
    KvClientConfig cfg;
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    cfg.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
    cfg.attrs = {
        {"model.name",           "glm-5.2" },
        {"model.base_kvns",      "tenant-a"},
        {"model.block_size",     "128"     },
        {"model.kv_cache_dtype", "bf16"    }
    };
    cfg.enableOffsetMapping = true;
    cfg.offsetAlignmentBytes = 0;
    ASSERT_TRUE(InitModelOffsetMaps(cfg, sizes, maps).ok());
    EXPECT_FALSE(maps.empty());
}

TEST(KvOffsetMapTest, DisabledMappingSkipsModelValidationAndKeepsManualSizes)
{
    const std::string path = "kv-offset-map-disabled.conf";
    for (const auto* setting : {"", "client.enable_offset_mapping=false\n"}) {
        std::ofstream(path) << "model.name=glm-5.2\nclient.namespace_value_sizes=default:4096\n"
                            << setting;
        KvClientConfig cfg;
        auto status = KvClientConfig::LoadFromFile(path, cfg);
        std::remove(path.c_str());
        ASSERT_TRUE(status.ok()) << status.message;
        EXPECT_FALSE(cfg.enableOffsetMapping);
        std::unordered_map<std::uint32_t, std::size_t> sizes;
        std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
        ASSERT_TRUE(InitModelOffsetMaps(cfg, sizes, maps).ok());
        EXPECT_TRUE(maps.empty());
        EXPECT_EQ(sizes.at(HashNamespace("default")), 4096U);
    }
}

TEST(KvOffsetMapTest, InitWithoutModelKeepsManualNamespaceSizes)
{
    KvClientConfig cfg;
    cfg.keyResolution.engine = InferenceEngine::SGLANG;
    const auto gnsid = HashNamespace("legacy");
    cfg.namespaceValueSizes.emplace("legacy", 8192);
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    ASSERT_TRUE(InitModelOffsetMaps(cfg, sizes, maps).ok());
    EXPECT_TRUE(maps.empty());
    ASSERT_EQ(sizes.size(), 1U);
    EXPECT_EQ(sizes.at(gnsid), 8192U);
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
    ASSERT_TRUE(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, MakeGlm52SglangConfig(), 0, maps).ok());
    const auto gnsid = HashNamespace("tenant-a_indexer_pp0");
    OffsetMapAligner aligner{maps};
    std::uint32_t offset = 8448U;
    EXPECT_TRUE(aligner.AlignEntry(gnsid, offset, 8448U).ok());
    EXPECT_EQ(offset, 8448U);
    EXPECT_EQ(aligner.AlignEntry(gnsid, offset, 256).code, StatusCode::INVALID_ARGUMENT);
    offset = 512;
    EXPECT_EQ(aligner.AlignEntry(gnsid, offset, 512).code, StatusCode::INVALID_ARGUMENT);
}

}  // namespace
}  // namespace kv::test
