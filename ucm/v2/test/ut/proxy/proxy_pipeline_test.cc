/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
#include "proxy_pipeline.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "offloadable.h"
#include "prefetchable.h"
#include "status/status.h"
#include "store.h"
#include "type/block.h"
#include "type/dict.h"

namespace UC::Proxy {
namespace {

/*== A recording Store ==*/

class MockStore final : public Store, public Prefetchable, public Offloadable {
public:
    MockStore(std::string name, std::shared_ptr<std::vector<std::string>> journal)
        : name_{std::move(name)}, journal_{std::move(journal)}
    {
    }

    ~MockStore() override { journal_->push_back("destroy:" + name_); }

    /* The knobs the tests set before assembly. */
    Status setupStatus{Status::Ok()};

    /* Off unless a test turns them on. */
    bool prefetchable{false};
    bool offloadable{false};

    /* What Setup observed: the injected lower store and the config keys. */
    Store* setupLower{nullptr};
    std::string setupMarker;
    std::size_t setupBlockSize{0};
    bool setupHasBlockSize{false};
    int setupCalls{0};

    /* What the plane calls observed. */
    std::vector<std::string> calls;
    Status planeStatus{Status::Ok()};
    Status prepareOffloadStatus{Status::Ok()};
    std::vector<std::pair<std::size_t, bool>> finished{
        {7, true}
    };

    Status Setup(const Dict& config) override
    {
        ++setupCalls;
        config.Get("__ucm_lower_store__", setupLower, Dict::Optional);
        config.Get("marker", setupMarker, Dict::Optional);
        setupHasBlockSize = config.Contains("block_size");
        config.Get("block_size", setupBlockSize, Dict::Optional);
        journal_->push_back("setup:" + name_);
        return setupStatus;
    }

    std::pair<std::vector<std::uint8_t>, bool> Lookup(const std::vector<BlockId>& blockIds) override
    {
        calls.push_back("lookup:" + std::to_string(blockIds.size()));
        return {std::vector<std::uint8_t>(blockIds.size(), 1), true};
    }

    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& blockIds) override
    {
        calls.push_back("lookup_on_prefix:" + std::to_string(blockIds.size()));
        return {static_cast<std::int64_t>(blockIds.size()) - 1, false};
    }

    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& blockIds) override
    {
        calls.push_back("lookup_on_reverse:" + std::to_string(blockIds.size()));
        return {static_cast<std::int64_t>(blockIds.size()) - 1, false};
    }

    void Touch(const std::vector<BlockId>& blockIds) override
    {
        calls.push_back("touch:" + std::to_string(blockIds.size()));
    }

    Status PrepareLoad(const std::vector<BlockId>& blockIds) override
    {
        calls.push_back("prepare_load:" + std::to_string(blockIds.size()));
        return planeStatus;
    }

    void FinishLoad(const std::vector<BlockId>& blockIds, bool success) override
    {
        calls.push_back("finish_load:" + std::to_string(blockIds.size()) + ":" +
                        (success ? "ok" : "fail"));
    }

    Expected<std::vector<std::uint8_t>> PrepareDump(const std::vector<BlockId>& blockIds) override
    {
        calls.push_back("prepare_dump:" + std::to_string(blockIds.size()));
        if (planeStatus.Failure()) { return planeStatus; }
        return std::vector<std::uint8_t>(blockIds.size(), 1);
    }

    void FinishDump(const std::vector<BlockId>& blockIds, bool success) override
    {
        calls.push_back("finish_dump:" + std::to_string(blockIds.size()) + ":" +
                        (success ? "ok" : "fail"));
    }

    Status Load(std::size_t jobId, JobDescriptor /*job*/) override
    {
        calls.push_back("load:" + std::to_string(jobId));
        return planeStatus;
    }

    Status Dump(std::size_t jobId, JobDescriptor /*job*/) override
    {
        calls.push_back("dump:" + std::to_string(jobId));
        return planeStatus;
    }

    std::vector<std::pair<std::size_t, bool>> GetFinished() override
    {
        calls.push_back("get_finished");
        return finished;
    }

    Status Wait(std::size_t jobId) override
    {
        calls.push_back("wait:" + std::to_string(jobId));
        return planeStatus;
    }

    Prefetchable* AsPrefetchable() override { return prefetchable ? this : nullptr; }

    Offloadable* AsOffloadable() override { return offloadable ? this : nullptr; }

    Expected<std::vector<BlockId>> PreparePrefetch(const std::vector<BlockId>& blockIds) override
    {
        calls.push_back("prepare_prefetch:" + std::to_string(blockIds.size()));
        return blockIds;
    }

    void FinishPrefetch(const std::vector<BlockId>& blockIds, bool success) override
    {
        calls.push_back("finish_prefetch:" + std::to_string(blockIds.size()) + ":" +
                        (success ? "ok" : "fail"));
    }

    Status Prefetch(std::size_t jobId, std::vector<BlockId> /*blockIds*/) override
    {
        calls.push_back("prefetch:" + std::to_string(jobId));
        return planeStatus;
    }

    Expected<std::vector<BlockId>> PrepareOffload(const std::vector<BlockId>& blockIds) override
    {
        calls.push_back("prepare_offload:" + std::to_string(blockIds.size()));
        if (prepareOffloadStatus.Failure()) { return prepareOffloadStatus; }
        return blockIds;
    }

    void FinishOffload(const std::vector<BlockId>& blockIds, bool success) override
    {
        calls.push_back("finish_offload:" + std::to_string(blockIds.size()) + ":" +
                        (success ? "ok" : "fail"));
    }

    Status Offload(std::size_t jobId, std::vector<BlockId> /*blockIds*/) override
    {
        calls.push_back("offload:" + std::to_string(jobId));
        return planeStatus;
    }

private:
    std::string name_;
    std::shared_ptr<std::vector<std::string>> journal_;
};

/*== The matching StoreHandle and factory ==*/

class OwnedStoreHandle final : public StoreHandle {
public:
    explicit OwnedStoreHandle(std::unique_ptr<Store> store) : store_{std::move(store)} {}

    Store* Get() const override { return store_.get(); }

private:
    std::unique_ptr<Store> store_;
};

struct MockFactory {
    std::shared_ptr<std::vector<std::string>> journal =
        std::make_shared<std::vector<std::string>>();
    std::map<std::string, Status> setupStatus; /* canned per-name Setup outcome */
    std::vector<MockStore*> instances;         /* raw observers, in creation order */
    std::vector<std::string> names;            /* names the factory was asked for */

    Pipeline::StoreFactory Bind()
    {
        return [this](const std::string& name) -> Expected<std::unique_ptr<StoreHandle>> {
            names.push_back(name);
            auto store = std::make_unique<MockStore>(name, journal);
            if (auto setup = setupStatus.find(name); setup != setupStatus.end()) {
                store->setupStatus = setup->second;
            }
            instances.push_back(store.get());
            return std::make_unique<OwnedStoreHandle>(std::move(store));
        };
    }
};

Dict MergedConfig()
{
    Dict merged;
    merged.Set("marker", std::string("shared"));
    return merged;
}

Dict MergedConfig(std::int64_t blockSize)
{
    Dict merged = MergedConfig();
    merged.Set("block_size", blockSize);
    return merged;
}

/*== Pipeline spec parsing ==*/

TEST(PipelineTest, ParsesAndNormalizesSpec)
{
    MockFactory factory;
    auto pipeline = Pipeline::Create(" Cache |\tPosix  ", MergedConfig(), factory.Bind());
    ASSERT_TRUE(pipeline.HasValue());
    EXPECT_EQ(factory.names, (std::vector<std::string>{"cache", "posix"}));
    EXPECT_EQ(factory.instances.size(), std::size_t{2});
    EXPECT_EQ(pipeline.Value()->Head(), factory.instances.front());
}

TEST(PipelineTest, RejectsDuplicateLayer)
{
    MockFactory factory;
    auto pipeline = Pipeline::Create("cache|Cache", MergedConfig(), factory.Bind());
    ASSERT_FALSE(pipeline.HasValue());
    EXPECT_EQ(pipeline.Error(), Status::InvalidParam());
    EXPECT_TRUE(factory.names.empty());
    EXPECT_TRUE(factory.instances.empty());
}

TEST(PipelineTest, RejectsEmptyLayerName)
{
    for (const auto* spec : {"", "|cache", "cache|", "cache||posix", "  "}) {
        MockFactory factory;
        auto pipeline = Pipeline::Create(spec, MergedConfig(), factory.Bind());
        EXPECT_FALSE(pipeline.HasValue()) << "spec: '" << spec << "'";
        EXPECT_EQ(pipeline.Error(), Status::InvalidParam()) << "spec: '" << spec << "'";
        EXPECT_TRUE(factory.instances.empty()) << "spec: '" << spec << "'";
    }
}

TEST(PipelineTest, RejectsUnknownLayerViaFactoryError)
{
    Pipeline::StoreFactory failing = [](const std::string& name) {
        return Status::NotFound("store '{}': not a built-in store", name);
    };
    auto pipeline = Pipeline::Create("cache|nope", MergedConfig(), failing);
    ASSERT_FALSE(pipeline.HasValue());
    EXPECT_EQ(pipeline.Error(), Status::NotFound());
}

/*== Assembly order and wiring ==*/

TEST(PipelineTest, CreatesHeadFirstSetupsBottomUpAndInjectsLower)
{
    MockFactory factory;
    auto pipeline = Pipeline::Create("cache|posix", MergedConfig(), factory.Bind());
    ASSERT_TRUE(pipeline.HasValue());

    /* Creation head first, setup bottom up. */
    EXPECT_EQ(*factory.journal, (std::vector<std::string>{"setup:posix", "setup:cache"}));

    /* The head is wired to the layer below; the tail has none. */
    ASSERT_EQ(factory.instances.size(), std::size_t{2});
    EXPECT_EQ(factory.instances[0]->setupLower, factory.instances[1]);
    EXPECT_EQ(factory.instances[1]->setupLower, nullptr);

    /* One and the same merged config reaches every layer. */
    EXPECT_EQ(factory.instances[0]->setupMarker, "shared");
    EXPECT_EQ(factory.instances[1]->setupMarker, "shared");
    EXPECT_EQ(factory.instances[0]->setupCalls, 1);
    EXPECT_EQ(factory.instances[1]->setupCalls, 1);

    /* The pipeline head is the first layer. */
    EXPECT_EQ(pipeline.Value()->Head(), factory.instances[0]);
}

TEST(PipelineTest, SingleLayerPipelineHasNoInjection)
{
    MockFactory factory;
    auto pipeline = Pipeline::Create("posix", MergedConfig(), factory.Bind());
    ASSERT_TRUE(pipeline.HasValue());
    ASSERT_EQ(factory.instances.size(), std::size_t{1});
    EXPECT_EQ(factory.instances[0]->setupLower, nullptr);
    EXPECT_EQ(factory.instances[0]->setupMarker, "shared");
}

TEST(PipelineTest, FailureNamesLayerAndUnwindsHeadFirst)
{
    MockFactory factory;
    factory.setupStatus.emplace("mid", Status::InvalidParam("mid refuses"));
    auto pipeline = Pipeline::Create("head|mid|tail", MergedConfig(), factory.Bind());

    ASSERT_FALSE(pipeline.HasValue());
    EXPECT_EQ(pipeline.Error(), Status::InvalidParam());
    const std::string message = pipeline.Error().ToString();
    EXPECT_NE(message.find("layer 'mid' setup failed"), std::string::npos);
    EXPECT_NE(message.find("mid refuses"), std::string::npos);

    /* The tail was set up, the head never; every layer was destroyed,
     * head first. "setup:mid" is the failed attempt itself. */
    EXPECT_EQ(*factory.journal, (std::vector<std::string>{"setup:tail", "setup:mid", "destroy:head",
                                                          "destroy:mid", "destroy:tail"}));
    EXPECT_EQ(factory.instances.size(), std::size_t{3});
}

TEST(PipelineTest, TeardownDestroysHeadFirst)
{
    MockFactory factory;
    {
        auto pipeline = Pipeline::Create("head|mid|tail", MergedConfig(), factory.Bind());
        ASSERT_TRUE(pipeline.HasValue());
    }
    EXPECT_EQ(*factory.journal,
              (std::vector<std::string>{"setup:tail", "setup:mid", "setup:head", "destroy:head",
                                        "destroy:mid", "destroy:tail"}));
}

/*== Block-size normalization on the way down ==*/

TEST(PipelineTest, RoundsACarriedBlockSizeUpToTheDirectIoAlignment)
{
    MockFactory factory;
    const std::int64_t unaligned = (std::int64_t{1} << 20) + 512;
    auto pipeline = Pipeline::Create("cache|posix", MergedConfig(unaligned), factory.Bind());
    ASSERT_TRUE(pipeline.HasValue());
    ASSERT_EQ(factory.instances.size(), std::size_t{2});

    /* Every layer -- the tail included -- is configured from the aligned copy. */
    EXPECT_TRUE(factory.instances[0]->setupHasBlockSize);
    EXPECT_EQ(factory.instances[0]->setupBlockSize, (std::size_t{1} << 20) + 4096);
    EXPECT_TRUE(factory.instances[1]->setupHasBlockSize);
    EXPECT_EQ(factory.instances[1]->setupBlockSize, (std::size_t{1} << 20) + 4096);
}

TEST(PipelineTest, KeepsAnAlignedBlockSizeAsIs)
{
    MockFactory factory;
    const std::int64_t aligned = std::int64_t{3} << 20;
    auto pipeline = Pipeline::Create("cache|posix", MergedConfig(aligned), factory.Bind());
    ASSERT_TRUE(pipeline.HasValue());
    ASSERT_EQ(factory.instances.size(), std::size_t{2});
    EXPECT_EQ(factory.instances[0]->setupBlockSize, std::size_t{3} << 20);
    EXPECT_EQ(factory.instances[1]->setupBlockSize, std::size_t{3} << 20);
}

TEST(PipelineTest, HandsAMissingBlockSizeThroughUnchanged)
{
    MockFactory factory;
    auto pipeline = Pipeline::Create("cache|posix", MergedConfig(), factory.Bind());
    ASSERT_TRUE(pipeline.HasValue());
    ASSERT_EQ(factory.instances.size(), std::size_t{2});

    /* Nothing is injected: a stack that carries no block_size is not one. */
    EXPECT_FALSE(factory.instances[0]->setupHasBlockSize);
    EXPECT_FALSE(factory.instances[1]->setupHasBlockSize);
    EXPECT_EQ(factory.instances[0]->setupMarker, "shared");
    EXPECT_EQ(factory.instances[1]->setupMarker, "shared");
}

TEST(PipelineTest, RejectsAnUnalignableBlockSize)
{
    MockFactory factory;
    auto pipeline = Pipeline::Create("cache|posix", MergedConfig(INT64_MAX), factory.Bind());
    ASSERT_FALSE(pipeline.HasValue());
    EXPECT_EQ(pipeline.Error(), Status::InvalidParam());

    /* The refusal lands before any layer exists. */
    EXPECT_TRUE(factory.names.empty());
    EXPECT_TRUE(factory.instances.empty());
}

TEST(PipelineTest, RejectsAnInvalidBlockSize)
{
    for (const std::int64_t blockSize : {std::int64_t{0}, std::int64_t{-4096}}) {
        MockFactory factory;
        auto pipeline = Pipeline::Create("cache|posix", MergedConfig(blockSize), factory.Bind());
        EXPECT_FALSE(pipeline.HasValue()) << "block_size: " << blockSize;
        EXPECT_EQ(pipeline.Error(), Status::InvalidParam()) << "block_size: " << blockSize;
        EXPECT_TRUE(factory.instances.empty()) << "block_size: " << blockSize;
    }
}

/*== ProxyScheduler: the metadata plane of the head ==*/

TEST(ProxySchedulerTest, ForwardsEveryMethodToHead)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    ProxyScheduler scheduler{&store};

    const std::vector<BlockId> ids(3);

    auto lookup = scheduler.Lookup(ids);
    EXPECT_EQ(lookup.first, (std::vector<std::uint8_t>{1, 1, 1}));
    EXPECT_TRUE(lookup.second);

    auto prefix = scheduler.LookupOnPrefix(ids);
    EXPECT_EQ(prefix.first, 2);

    auto reverse = scheduler.LookupOnReverse(ids);
    EXPECT_EQ(reverse.first, 2);

    scheduler.Touch(ids);
    EXPECT_EQ(scheduler.PrepareLoad(ids), Status::Ok());
    scheduler.FinishLoad(ids, true);
    auto mask = scheduler.PrepareDump(ids);
    ASSERT_TRUE(mask.HasValue());
    EXPECT_EQ(mask.Value(), (std::vector<std::uint8_t>{1, 1, 1}));
    scheduler.FinishDump(ids, false);

    EXPECT_EQ(store.calls,
              (std::vector<std::string>{"lookup:3", "lookup_on_prefix:3", "lookup_on_reverse:3",
                                        "touch:3", "prepare_load:3", "finish_load:3:ok",
                                        "prepare_dump:3", "finish_dump:3:fail"}));
}

TEST(ProxySchedulerTest, PropagatesFailureOfTheGatedMethods)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    store.planeStatus = Status::Unsupported("mock refuses");
    ProxyScheduler scheduler{&store};

    // The presence queries have no error channel.
    auto lookup = scheduler.Lookup({BlockId{}});
    EXPECT_EQ(lookup.first, (std::vector<std::uint8_t>{1}));
    EXPECT_EQ(scheduler.PrepareLoad({}), Status::Unsupported());
    auto refused = scheduler.PrepareDump({BlockId{}});
    ASSERT_FALSE(refused.HasValue());
    EXPECT_EQ(refused.Error(), Status::Unsupported());
}

TEST(ProxySchedulerTest, ForwardsThePrefetchPairToHeadCapability)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    store.prefetchable = true;
    ProxyScheduler scheduler{&store};

    const std::vector<BlockId> ids(3);
    auto keys = scheduler.PreparePrefetch(ids);
    ASSERT_TRUE(keys.HasValue());
    EXPECT_EQ(keys.Value(), ids);
    scheduler.FinishPrefetch(keys.Value(), true);

    EXPECT_EQ(store.calls,
              (std::vector<std::string>{"prepare_prefetch:3", "finish_prefetch:3:ok"}));
}

TEST(ProxySchedulerTest, OffloadPumpFollowsTheDumpConclusions)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    store.offloadable = true;
    ProxyScheduler scheduler{&store};

    std::vector<BlockId> ids(3);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i].bytes[0] = static_cast<std::byte>(i + 1);  // distinct content-addressed keys
    }

    scheduler.FinishDump(ids, true);
    auto first = scheduler.PrepareOffload();
    ASSERT_TRUE(first.HasValue());
    EXPECT_TRUE(std::is_permutation(first.Value().begin(), first.Value().end(), ids.begin()));
    EXPECT_EQ(store.calls, (std::vector<std::string>{"finish_dump:3:ok", "prepare_offload:3"}));

    auto second = scheduler.PrepareOffload();
    ASSERT_TRUE(second.HasValue());
    EXPECT_TRUE(second.Value().empty());

    scheduler.FinishOffload(first.Value(), false);
    auto retry = scheduler.PrepareOffload();
    ASSERT_TRUE(retry.HasValue());
    EXPECT_TRUE(std::is_permutation(retry.Value().begin(), retry.Value().end(), ids.begin()));

    scheduler.FinishOffload(retry.Value(), true);
    auto drained = scheduler.PrepareOffload();
    ASSERT_TRUE(drained.HasValue());
    EXPECT_TRUE(drained.Value().empty());
}

TEST(ProxySchedulerTest, FailedDumpIsNotADemotionCandidate)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    store.offloadable = true;
    ProxyScheduler scheduler{&store};

    scheduler.FinishDump({BlockId{}}, false);
    auto keys = scheduler.PrepareOffload();
    ASSERT_TRUE(keys.HasValue());
    EXPECT_TRUE(keys.Value().empty());
}

TEST(ProxySchedulerTest, ARefusedOffloadBatchStaysPending)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    store.offloadable = true;
    ProxyScheduler scheduler{&store};

    std::vector<BlockId> ids(3);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i].bytes[0] = static_cast<std::byte>(i + 1);  // distinct content-addressed keys
    }

    scheduler.FinishDump(ids, true);
    store.prepareOffloadStatus = Status::General("refused");
    auto refused = scheduler.PrepareOffload();
    ASSERT_FALSE(refused.HasValue());
    EXPECT_EQ(refused.Error(), Status::General());

    // The refused batch opened nothing anywhere: the keys stay pending
    // and a later attempt offers them again.
    store.prepareOffloadStatus = Status::Ok();
    auto retried = scheduler.PrepareOffload();
    ASSERT_TRUE(retried.HasValue());
    EXPECT_TRUE(std::is_permutation(retried.Value().begin(), retried.Value().end(), ids.begin()));
    EXPECT_EQ(store.calls, (std::vector<std::string>{"finish_dump:3:ok", "prepare_offload:3",
                                                     "prepare_offload:3"}));
}

TEST(ProxySchedulerTest, CapabilityAbsentAnswersTheNullObject)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    ProxyScheduler scheduler{&store};

    const std::vector<BlockId> ids(2);
    auto prefetch = scheduler.PreparePrefetch(ids);
    ASSERT_TRUE(prefetch.HasValue());
    EXPECT_TRUE(prefetch.Value().empty());

    scheduler.FinishDump(ids, true);
    auto offload = scheduler.PrepareOffload();
    ASSERT_TRUE(offload.HasValue());
    EXPECT_TRUE(offload.Value().empty());

    scheduler.FinishPrefetch(ids, true);
    scheduler.FinishOffload(ids, true);
    EXPECT_EQ(store.calls, (std::vector<std::string>{"finish_dump:2:ok"}));
}

/*== ProxyWorker: the data plane of the head ==*/

TEST(ProxyWorkerTest, ForwardsEveryMethodToHead)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    ProxyWorker worker{&store};

    EXPECT_EQ(worker.Load(11, JobDescriptor{}), Status::Ok());
    EXPECT_EQ(worker.Dump(12, JobDescriptor{}), Status::Ok());
    EXPECT_EQ(worker.GetFinished(), (std::vector<std::pair<std::size_t, bool>>{
                                        {7, true}
    }));
    EXPECT_EQ(worker.Wait(7), Status::Ok());

    EXPECT_EQ(store.calls,
              (std::vector<std::string>{"load:11", "dump:12", "get_finished", "wait:7"}));
}

TEST(ProxyWorkerTest, PropagatesFailure)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    store.planeStatus = Status::Unhealthy("mock broke");
    ProxyWorker worker{&store};

    EXPECT_EQ(worker.Load(1, JobDescriptor{}), Status::Unhealthy());
    EXPECT_EQ(worker.Wait(1), Status::Unhealthy());
}

TEST(ProxyWorkerTest, ForwardsTheCapabilityJobsToHead)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    store.prefetchable = true;
    store.offloadable = true;
    ProxyWorker worker{&store};

    const std::vector<BlockId> ids(3);
    EXPECT_EQ(worker.Prefetch(21, ids), Status::Ok());
    EXPECT_EQ(worker.Offload(22, ids), Status::Ok());

    EXPECT_EQ(store.calls, (std::vector<std::string>{"prefetch:21", "offload:22"}));
}

TEST(ProxyWorkerTest, CapabilityAbsentJobCompletesImmediately)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    ProxyWorker worker{&store};

    const std::vector<BlockId> ids(2);
    EXPECT_EQ(worker.Prefetch(30, ids), Status::Ok());
    EXPECT_EQ(worker.Offload(31, ids), Status::Ok());

    EXPECT_EQ(worker.GetFinished(), (std::vector<std::pair<std::size_t, bool>>{
                                        {7,  true},
                                        {30, true},
                                        {31, true}
    }));

    EXPECT_EQ(worker.GetFinished(), (std::vector<std::pair<std::size_t, bool>>{
                                        {7, true}
    }));
}

TEST(ProxyWorkerTest, NullJobWaitsLikeAnyOther)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    ProxyWorker worker{&store};

    EXPECT_EQ(worker.Prefetch(40, {BlockId{}}), Status::Ok());
    EXPECT_EQ(worker.Wait(40), Status::Ok());
}

TEST(ProxyWorkerTest, NullJobRejectsADuplicateId)
{
    MockStore store{"head", std::make_shared<std::vector<std::string>>()};
    ProxyWorker worker{&store};

    const std::vector<BlockId> ids(1);
    EXPECT_EQ(worker.Offload(50, ids), Status::Ok());
    EXPECT_EQ(worker.Offload(50, ids), Status::DuplicateKey());
}

}  // namespace
}  // namespace UC::Proxy
