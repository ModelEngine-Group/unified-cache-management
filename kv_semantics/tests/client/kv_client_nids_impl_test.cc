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
#include <chrono>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>
#include "key_resolver.h"
#include "kv_client.h"
#include "kv_metrics/metrics.h"
#include "kv_types.h"
#include "nids_stub.h"

#ifndef NIDS_STUB_PATH
#error "NIDS_STUB_PATH must point at the built nids_abi_stub shared library"
#endif

namespace kv {
namespace {

constexpr std::uint64_t kBaseAddr = 0x10000000ULL;
constexpr std::uint64_t kRegionBytes = 4096;
constexpr std::uint64_t kBlockBytes = 512;
constexpr const char* kMainConfig = "/tmp/nids-main.conf";

BinaryKey MakeBinaryKey(std::uint64_t value)
{
    BinaryKey key{};
    for (std::size_t index = 0; index < key.size(); ++index) {
        key[index] = static_cast<std::byte>(value >> (8 * index));
    }
    return key;
}

KvClientConfig MakeConfig()
{
    KvClientConfig config;
    config.backend = KvClientBackend::NIDS;
    config.clientId = "nids-test-client";
    config.maxInflightTasks = 16;
    config.defaultWaitTimeoutMs = 50;
    config.attrs["nids.main_config_path"] = kMainConfig;
    config.attrs["nids.library_path"] = NIDS_STUB_PATH;
    return config;
}

// New-API config for the strong-consistency/query-mode tests. KvClientConfig no
// longer carries a backend selector (the upper layer removes it), so these tests
// build their config directly instead of referring to KvClientBackend.
KvClientConfig MakeStrongReadConfig(const char* libraryPath = NIDS_STUB_PATH)
{
    KvClientConfig config;
    config.clientId = "nids-strong-read-test";
    config.maxInflightTasks = 16;
    config.defaultWaitTimeoutMs = 50;
    config.attrs["nids.main_config_path"] = kMainConfig;
    config.attrs["nids.library_path"] = libraryPath;
    return config;
}

// Counts recorded stub calls of a given op (1 = get, 5 = get_integrity) so tests can
// assert which ABI the worker selected.
std::uint32_t CountCallsWithOp(int32_t op)
{
    std::uint32_t count = 0;
    for (std::uint32_t index = 0; index < nids_stub_call_count(); ++index) {
        const auto* call = nids_stub_call(index);
        if (call != nullptr && call->op == op) { ++count; }
    }
    return count;
}

// Clients own a process-wide NIDS context, so every test must reach Shutdown:
// unique_ptr already guarantees that because ~KvClientNidsImpl calls Shutdown.
using ClientPtr = std::unique_ptr<KvClient>;

// Must stay ahead of every other NIDS test: the process-wide context keeps the first
// successfully loaded library for its lifetime, so a "missing nids_kv_check" library
// can only be observed before anything else loads the normal stub.
TEST(KvClientNidsStandaloneTest, RequiresCheckSymbol)
{
    nids_stub_reset();
    nids_stub_reset_regions();
    auto client = CreateKvClientNids();
    ASSERT_NE(client, nullptr);
    auto config = MakeConfig();
    // A library without the completion probe would make Check() lie forever, so the
    // client refuses to initialize instead of degrading silently.
    config.attrs["nids.library_path"] = NIDS_STUB_WITHOUT_CHECK_PATH;

    const auto status = client->Init(config);
    EXPECT_EQ(status.code, StatusCode::UNSUPPORTED);
    EXPECT_NE(status.message.find("nids_kv_check"), std::string::npos);
}

KVBuffer MakeBuffer(MRHandle handle, std::uint64_t addr, std::uint64_t size,
                    std::uint32_t storageOffset, std::uint64_t keyValue)
{
    KVBuffer buffer;
    buffer.key = CacheKey::FromBytes(MakeBinaryKey(keyValue));
    buffer.buffer.handle = handle;
    buffer.buffer.region.memoryType = MemoryType::DEVICE;
    buffer.buffer.region.addr = addr;
    buffer.buffer.region.size = size;
    buffer.offset = storageOffset;
    return buffer;
}

MemoryRegion MakeRegion(std::uint64_t addr, std::uint64_t size)
{
    MemoryRegion region;
    region.memoryType = MemoryType::DEVICE;
    region.addr = addr;
    region.size = size;
    region.deviceId = 0;
    return region;
}

// Runs the "missing optional integrity symbol" scenario and reports pass/fail as a
// bool, so a forked child can turn it into an exit status without touching gtest.
//
// The process-wide NidsContext keeps the first successfully loaded library for the
// lifetime of the process: Release() drops the reference count and calls nids_kv_destroy,
// but it does not dlclose() handle_ nor reset api_/loadedPath_. If this scenario ran
// in-process, it would poison every later strong-read test, whose LoadAsyncWithConsistence
// would then observe api_.getBatchIntegrity == nullptr and return UNSUPPORTED. Forking a
// child gives it a private address space where the without-integrity stub is loaded and
// used, and the parent learns the result purely through the child's exit status.
bool RunWithoutIntegrityScenario()
{
    nids_stub_reset();
    nids_stub_reset_regions();
    auto client = CreateKvClientNids();
    if (client == nullptr) { return false; }

    auto config = MakeStrongReadConfig(NIDS_STUB_WITHOUT_INTEGRITY_PATH);
    if (!client->Init(config).ok()) { return false; }

    // The unsupported check short-circuits before region validation or enqueue, so an
    // unregistered handle is enough to prove no IO is attempted.
    const std::vector<KVBuffer> entries{MakeBuffer(kInvalidMRHandle, kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId + 17;
    const auto status = client->LoadAsyncWithConsistence("", entries, taskId, IoContext{});
    if (status.code != StatusCode::UNSUPPORTED) { return false; }
    if (taskId != kInvalidTaskId) { return false; }
    if (nids_stub_call_count() != 0U) { return false; }
    if (nids_stub_pending_tasks() != 0U) { return false; }
    return true;
}

// Unlike the "without check" stub, the without-integrity stub still initializes (the
// integrity symbol is optional), so only LoadAsyncWithConsistence must refuse, not Init
// itself. The scenario runs in a forked child so the parent's process-wide context is
// left untouched for the strong-read tests that follow.
TEST(KvClientNidsStandaloneTest, StrongConsistencyReadUnsupportedWithoutIntegritySymbol)
{
    const auto pid = ::fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        // Child: never call into gtest or exit(); _exit avoids flushing shared IO
        // buffers and running global teardown in the process copy.
        ::_exit(RunWithoutIntegrityScenario() ? 0 : 1);
    }

    int status = 0;
    ASSERT_EQ(::waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status)) << "without-integrity scenario child died abnormally";
    EXPECT_EQ(WEXITSTATUS(status), 0) << "without-integrity scenario failed in child";
}

// Records every observation so tests can assert the NIDS backend keeps publishing the
// same metric surface as the ASU one.
class RecordingMetricsBackend final : public kv::metrics::KvMetricsBackend {
public:
    void UpdateStats(kv::metrics::CachedMetric& metric, double value) noexcept override
    {
        std::lock_guard<std::mutex> lock{mutex_};
        values_[metric.Name()] += value;
        ++observations_[metric.Name()];
    }

    void UpdateStats(const kv::metrics::MetricUpdate* updates, std::size_t count) noexcept override
    {
        for (std::size_t index = 0; index < count; ++index) {
            if (updates[index].metric != nullptr) {
                UpdateStats(*updates[index].metric, updates[index].value);
            }
        }
    }

    double Value(const std::string& name) const
    {
        std::lock_guard<std::mutex> lock{mutex_};
        const auto iter = values_.find(name);
        return iter == values_.end() ? 0.0 : iter->second;
    }

    std::size_t Observations(const std::string& name) const
    {
        std::lock_guard<std::mutex> lock{mutex_};
        const auto iter = observations_.find(name);
        return iter == observations_.end() ? 0U : iter->second;
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, double> values_;
    std::unordered_map<std::string, std::size_t> observations_;
};

// Restores the disabled metric state when the test leaves.
struct MetricsCleanup {
    ~MetricsCleanup() { kv::metrics::Shutdown(); }
};

class KvClientNidsTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        nids_stub_reset();
        nids_stub_reset_regions();
        client_ = CreateKvClientNids();
        ASSERT_NE(client_, nullptr);
        const auto status = client_->Init(MakeConfig());
        ASSERT_TRUE(status.ok()) << status.message;
        registered_ = RegisterDefaultRegion();
    }

    void TearDown() override { client_.reset(); }

    // Registers the default 4 KiB device region used by the IO tests.
    RegisteredMemory RegisterDefaultRegion()
    {
        std::vector<MemoryRegion> regions{MakeRegion(kBaseAddr, kRegionBytes)};
        std::vector<RegisteredMemory> registered;
        const auto status = client_->RegisterRegions(regions, registered);
        EXPECT_TRUE(status.ok()) << status.message;
        EXPECT_EQ(registered.size(), 1U);
        return registered.empty() ? RegisteredMemory{} : registered.front();
    }

    MRHandle handle() const { return registered_.handle; }

    // Polls a predicate until it holds or the deadline expires; the client worker
    // runs asynchronously, so tests synchronize on observable state this way.
    template <typename Predicate>
    bool WaitUntil(Predicate predicate)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) { return true; }
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        return predicate();
    }

    // Submits one store and returns the wait result.
    Status StoreAndWait(const std::vector<KVBuffer>& entries, const IoContext& options = {})
    {
        TaskId taskId = kInvalidTaskId;
        auto status = client_->StoreAsync("", entries, taskId, options);
        if (!status.ok()) { return status; }
        TaskResult result;
        return client_->Wait(taskId, 1000, result);
    }

    ClientPtr client_;
    RegisteredMemory registered_;
};

TEST_F(KvClientNidsTest, InitForwardsConfigurationToLibrary)
{
    EXPECT_EQ(nids_stub_init_calls(), 1U);
    EXPECT_STREQ(nids_stub_last_main_config(), kMainConfig);
    EXPECT_EQ(nids_stub_last_init_device_id(), -1);
}

TEST_F(KvClientNidsTest, InitTwiceIsRejected)
{
    const auto status = client_->Init(MakeConfig());
    EXPECT_EQ(status.code, StatusCode::RESOURCE_BUSY);
}

TEST_F(KvClientNidsTest, RegisterReturnsHandleAndToken)
{
    EXPECT_EQ(nids_stub_region_count(), 1U);
    EXPECT_EQ(nids_stub_region_addr(0), kBaseAddr);
    EXPECT_EQ(nids_stub_region_size(0), kRegionBytes);
    EXPECT_EQ(nids_stub_region_type(0), NID_KV_MEM_DEVICE);
    EXPECT_NE(handle(), kInvalidMRHandle);
    EXPECT_EQ(registered_.tokenId, 0U);
    EXPECT_EQ(registered_.region.addr, kBaseAddr);
}

TEST_F(KvClientNidsTest, RegisterRejectsHostRegion)
{
    std::vector<MemoryRegion> regions{MakeRegion(kBaseAddr, kRegionBytes)};
    regions[0].memoryType = MemoryType::HOST;
    std::vector<RegisteredMemory> registered;
    const auto status = client_->RegisterRegions(regions, registered);
    EXPECT_EQ(status.code, StatusCode::BUFFER_NOT_SUPPORTED);
    EXPECT_TRUE(registered.empty());
}

TEST_F(KvClientNidsTest, RegisterPreservesUnalignedRegionSize)
{
    constexpr auto base = kBaseAddr + kRegionBytes;
    constexpr auto size = kBlockBytes + 1;
    const auto index = nids_stub_region_count();
    std::vector<RegisteredMemory> registered;
    const auto status = client_->RegisterRegions({MakeRegion(base, size)}, registered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(registered.size(), 1U);
    EXPECT_EQ(registered.front().region.size, size);
    ASSERT_EQ(nids_stub_region_count(), index + 1);
    EXPECT_EQ(nids_stub_region_size(index), size);

    // The final byte belongs to the region. Padding to the next boundary does not.
    const auto handle = registered.front().handle;
    ASSERT_TRUE(StoreAndWait({MakeBuffer(handle, base + 1, kBlockBytes, 0, 1)}).ok());
    TaskId taskId = kInvalidTaskId;
    const auto overrun = MakeBuffer(handle, base + 2, kBlockBytes, 0, 1);
    EXPECT_EQ(client_->StoreAsync("", {overrun}, taskId).code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(nids_stub_call_count(), 1U);
}

TEST_F(KvClientNidsTest, RegisterRejectsZeroAddressOrSize)
{
    const auto calls = nids_stub_register_calls();
    for (const auto& region : {MakeRegion(0, kBlockBytes), MakeRegion(kBaseAddr, 0)}) {
        std::vector<RegisteredMemory> registered;
        const auto status = client_->RegisterRegions({region}, registered);
        EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
        EXPECT_TRUE(registered.empty());
    }
    EXPECT_EQ(nids_stub_register_calls(), calls);
}

TEST_F(KvClientNidsTest, RegisterRejectsAddressBackfill)
{
    nids_stub_set_register_backfill(8);
    std::vector<MemoryRegion> regions{MakeRegion(kBaseAddr + kRegionBytes, kBlockBytes)};
    std::vector<RegisteredMemory> registered;
    const auto status = client_->RegisterRegions(regions, registered);
    EXPECT_EQ(status.code, StatusCode::INTERNAL_ERROR);
    EXPECT_TRUE(registered.empty());
}

TEST_F(KvClientNidsTest, StoreMapsBufferArguments)
{
    const auto entries = std::vector<KVBuffer>{
        MakeBuffer(handle(), kBaseAddr + kBlockBytes, kBlockBytes, 7, 0x1122334455667788ULL)};
    const auto status = StoreAndWait(entries);
    ASSERT_TRUE(status.ok()) << status.message;

    ASSERT_EQ(nids_stub_call_count(), 1U);
    const auto* call = nids_stub_call(0);
    ASSERT_NE(call, nullptr);
    EXPECT_EQ(call->op, 0);
    EXPECT_EQ(call->count, 1U);
    EXPECT_EQ(call->handles[0], handle());
    EXPECT_EQ(call->keys_low[0], 0x1122334455667788ULL);
    EXPECT_EQ(call->keys_high[0], 0U);
    EXPECT_EQ(call->mr_offsets[0], kBlockBytes);
    EXPECT_EQ(call->storage_offsets[0], 7U);
    EXPECT_EQ(call->block_lengths[0], kBlockBytes);
    EXPECT_EQ(nids_stub_pending_tasks(), 0U);
}

TEST_F(KvClientNidsTest, LoadUsesGetBatch)
{
    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 3, 42)};
    TaskId taskId = kInvalidTaskId;
    auto status = client_->LoadAsync("", entries, taskId);
    ASSERT_TRUE(status.ok()) << status.message;
    TaskResult result;
    status = client_->Wait(taskId, 1000, result);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(nids_stub_call_count(), 1U);
    EXPECT_EQ(nids_stub_call(0)->op, 1);
    EXPECT_EQ(result.entryStatus.size(), 1U);
    EXPECT_TRUE(result.entryStatus[0].ok());
}

TEST_F(KvClientNidsTest, EntryStatusIsMappedAndPartialFailureReported)
{
    nids_stub_set_entry_status(3);  // key not found
    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());
    TaskResult result;
    const auto status = client_->Wait(taskId, 1000, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_EQ(result.entryStatus.size(), 1U);
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::ENTRY_KEY_NOT_FOUND);
}

TEST_F(KvClientNidsTest, WaitTimeoutSurfacesAsTimeout)
{
    nids_stub_set_wait_error(NIDS_KV_ERR_WAIT_TIMEOUT);
    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());
    TaskResult result;
    const auto status = client_->Wait(taskId, 1000, result);
    EXPECT_EQ(status.code, StatusCode::TIMEOUT);
}

TEST_F(KvClientNidsTest, WaitRetriesAfterBufferTooSmall)
{
    nids_stub_set_buffer_too_small_once(1);
    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());
    TaskResult result;
    const auto status = client_->Wait(taskId, 1000, result);
    EXPECT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(result.entryStatus.size(), 1U);
    EXPECT_TRUE(result.entryStatus[0].ok());
}

TEST_F(KvClientNidsTest, SubmitFailureMarksPendingEntriesCanceled)
{
    nids_stub_set_submit_error(NIDS_KV_ERR_FLOW_CONTROL_LIMIT_EXCEEDED);
    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());
    TaskResult result;
    const auto status = client_->Wait(taskId, 1000, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_EQ(result.entryStatus.size(), 1U);
    EXPECT_FALSE(result.entryStatus[0].ok());
}

TEST_F(KvClientNidsTest, PrerequisiteFailureCompletesWithoutIo)
{
    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    IoContext options{};
    options.prerequisite = [] { return Status::Error(StatusCode::INVALID_ARGUMENT, "no event"); };
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId, options).ok());
    TaskResult result;
    const auto status = client_->Wait(taskId, 1000, result);
    EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(nids_stub_call_count(), 0U);
}

TEST_F(KvClientNidsTest, QueryReportsHitsPrefixAndValueSizes)
{
    // The fixture config has no namespace value sizes; re-create a client with them.
    client_.reset();
    nids_stub_reset();
    nids_stub_reset_regions();

    auto config = MakeConfig();
    config.namespaceValueSizes["tenantA"] = 4096;
    auto owned = CreateKvClientNids();
    ASSERT_NE(owned, nullptr);
    const auto initStatus = owned->Init(config);
    ASSERT_TRUE(initStatus.ok()) << initStatus.message;

    const std::uint8_t bitmap[] = {1, 1, 0, 1};
    nids_stub_set_exists_bitmap(bitmap, 4);

    std::vector<CacheKey> keys;
    for (std::uint64_t index = 0; index < 4; ++index) {
        keys.emplace_back(CacheKey::FromBytes(MakeBinaryKey(index)));
    }
    IoContext options{};
    TaskId taskId = kInvalidTaskId;
    const auto submitStatus = owned->QueryAsync("tenantA", keys, taskId, options, QueryMode::EXACT);
    ASSERT_TRUE(submitStatus.ok()) << submitStatus.message;
    TaskResult result;
    const auto status = owned->Wait(taskId, 1000, result);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_TRUE(result.queryResult.has_value());
    EXPECT_EQ(result.queryResult->exists, (std::vector<std::uint8_t>{1, 1, 0, 1}));
    EXPECT_EQ(result.queryResult->matchedKeyCount, 2U);
    ASSERT_EQ(result.queryResult->valueSizes.size(), 4U);
    EXPECT_EQ(result.queryResult->valueSizes[0], 4096U);
    ASSERT_EQ(result.entryStatus.size(), 4U);
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::ENTRY_KEY_EXIST);
    EXPECT_EQ(result.entryStatus[2].code, StatusCode::ENTRY_KEY_NOT_EXIST);

    ASSERT_EQ(nids_stub_call_count(), 1U);
    const auto* call = nids_stub_call(0);
    ASSERT_NE(call, nullptr);
    EXPECT_EQ(call->op, 2);
    EXPECT_EQ(call->kvnsid, HashNamespace("tenantA"));
}

TEST_F(KvClientNidsTest, QueryPrefixMatchModeRoutesToExistPrefix)
{
    const std::uint8_t bitmap[] = {1, 1, 0, 1};
    nids_stub_set_exists_bitmap(bitmap, 4);

    std::vector<CacheKey> keys;
    for (std::uint64_t index = 0; index < 4; ++index) {
        keys.emplace_back(CacheKey::FromBytes(MakeBinaryKey(index)));
    }
    // QueryMode::PREFIX routes to nids_kv_exist_prefix, which reports only the longest
    // existing prefix length; no per-key bitmap is expanded and entry statuses keep their
    // construction placeholders without EXIST/NOT_EXIST information.
    IoContext options{};
    TaskId taskId = kInvalidTaskId;
    const auto submitStatus =
        client_->QueryAsync("tenantA", keys, taskId, options, QueryMode::PREFIX);
    ASSERT_TRUE(submitStatus.ok()) << submitStatus.message;
    TaskResult result;
    const auto status = client_->Wait(taskId, 1000, result);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_TRUE(result.queryResult.has_value());
    EXPECT_TRUE(result.queryResult->exists.empty());
    EXPECT_EQ(result.queryResult->matchedKeyCount, 2U);
    ASSERT_EQ(result.entryStatus.size(), 4U);
    for (const auto& entry : result.entryStatus) { EXPECT_TRUE(entry.ok()); }

    ASSERT_EQ(nids_stub_call_count(), 1U);
    const auto* prefixCall = nids_stub_call(0);
    ASSERT_NE(prefixCall, nullptr);
    EXPECT_EQ(prefixCall->op, 4);
    EXPECT_EQ(prefixCall->kvnsid, HashNamespace("tenantA"));
}

TEST_F(KvClientNidsTest, DeleteMapsBitmapToEntryStatuses)
{
    const std::uint8_t bitmap[] = {1, 0};
    nids_stub_set_deleted_bitmap(bitmap, 2);
    std::vector<CacheKey> keys{CacheKey::FromBytes(MakeBinaryKey(1)),
                               CacheKey::FromBytes(MakeBinaryKey(2))};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->DeleteAsync("", keys, taskId).ok());
    TaskResult result;
    const auto status = client_->Wait(taskId, 1000, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_EQ(result.entryStatus.size(), 2U);
    EXPECT_TRUE(result.entryStatus[0].ok());
    EXPECT_EQ(result.entryStatus[1].code, StatusCode::ENTRY_DELETE_FAILED);
}

TEST_F(KvClientNidsTest, UnregisterRetiresHandle)
{
    ASSERT_TRUE(client_->UnregisterRegions({registered_}).ok());
    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    const auto status = client_->StoreAsync("", entries, taskId);
    EXPECT_EQ(status.code, StatusCode::BUFFER_NOT_REGISTERED);
    EXPECT_EQ(taskId, kInvalidTaskId);
    EXPECT_EQ(nids_stub_call_count(), 0U);
}

TEST_F(KvClientNidsTest, UnknownTaskIdsAreReported)
{
    EXPECT_TRUE(client_->Check(999999));
    TaskResult result;
    const auto status = client_->Wait(999999, 10, result);
    EXPECT_EQ(status.code, StatusCode::TASK_NOT_FOUND);
}

TEST_F(KvClientNidsTest, CheckProbesTheLibraryCompletionFlag)
{
    nids_stub_set_check_completed(0);
    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());

    // Wait until the worker submitted the task and the probe actually reports the
    // task as still in flight.
    // Check first: it is the only caller of nids_kv_check, so the call count only
    // grows if the predicate actually probes; testing it first would short-circuit
    // the probe away and the predicate could never become true.
    ASSERT_TRUE(WaitUntil(
        [this, taskId] { return !client_->Check(taskId) && nids_stub_check_calls() >= 1; }));

    nids_stub_set_check_completed(1);
    ASSERT_TRUE(WaitUntil([this, taskId] { return client_->Check(taskId); }));

    // The probe never consumes the task: Wait still delivers the entry statuses.
    TaskResult result;
    ASSERT_TRUE(client_->Wait(taskId, 1000, result).ok());
    ASSERT_EQ(result.entryStatus.size(), 1U);
    EXPECT_TRUE(result.entryStatus[0].ok());
    // Wait consumed the task, so the id now reports completed like an unknown one.
    EXPECT_TRUE(client_->Check(taskId));
}

TEST_F(KvClientNidsTest, CheckProbeFailureFallsBackToWait)
{
    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());
    ASSERT_TRUE(WaitUntil([] { return nids_stub_call_count() >= 1; }))
        << "the client worker never submitted the IO";

    nids_stub_set_check_error(NIDS_KV_ERR_INTERNAL);
    // A failed probe must not look like "still running", otherwise a poll-then-wait
    // caller would spin forever; it reports complete so the caller reaches Wait.
    ASSERT_TRUE(WaitUntil([this, taskId] { return client_->Check(taskId); }));

    TaskResult result;
    EXPECT_TRUE(client_->Wait(taskId, 1000, result).ok());
}

TEST_F(KvClientNidsTest, EntryOutsideRegisteredRegionIsRejected)
{
    const auto entries =
        std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kRegionBytes + kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    const auto status = client_->StoreAsync("", entries, taskId);
    EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
}

TEST_F(KvClientNidsTest, UnalignedBlockLengthPassesThrough)
{
    // The 512 multiple is the library's contract, not the client's: an unaligned
    // block length must reach nids_kv_put as-is, so no client change is needed
    // once the library accepts them.
    const auto entries =
        std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes - 1, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());
    ASSERT_TRUE(WaitUntil([] { return nids_stub_call_count() >= 1; }))
        << "the client worker never submitted the IO";

    const auto* call = nids_stub_call(0);
    ASSERT_NE(call, nullptr);
    EXPECT_EQ(call->block_lengths[0], kBlockBytes - 1);

    TaskResult result;
    EXPECT_TRUE(client_->Wait(taskId, 1000, result).ok());
}

TEST_F(KvClientNidsTest, ControlCallsDoNotBlockSubmissions)
{
    // Hold a query inside nids_kv_exist, then prove a store is still submitted.
    nids_stub_set_exist_gate(1);
    const std::vector<CacheKey> keys{CacheKey::FromBytes(MakeBinaryKey(1))};
    TaskId queryTask = kInvalidTaskId;
    ASSERT_TRUE(client_->QueryAsync("", keys, queryTask).ok());
    ASSERT_TRUE(WaitUntil([] { return nids_stub_exist_entered() >= 1; }))
        << "the control thread never entered nids_kv_exist";

    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 9)};
    TaskId storeTask = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, storeTask).ok());
    ASSERT_TRUE(WaitUntil([] { return nids_stub_call_count() >= 1; }))
        << "the store submission was blocked behind the query";

    // The query is still blocked, so the only recorded call is the store submission.
    const auto* call = nids_stub_call(0);
    ASSERT_NE(call, nullptr);
    EXPECT_EQ(call->op, 0);
    EXPECT_FALSE(client_->Check(queryTask));

    nids_stub_set_exist_gate(0);
    TaskResult result;
    ASSERT_TRUE(client_->Wait(queryTask, 1000, result).ok());
    ASSERT_TRUE(client_->Wait(storeTask, 1000, result).ok());
}

TEST_F(KvClientNidsTest, WaitTimesOutWhenSubmissionStalls)
{
    // Occupy the control thread so the next control task cannot be submitted at all.
    nids_stub_set_exist_gate(1);
    const std::vector<CacheKey> firstKeys{CacheKey::FromBytes(MakeBinaryKey(1))};
    TaskId firstTask = kInvalidTaskId;
    ASSERT_TRUE(client_->QueryAsync("", firstKeys, firstTask).ok());
    ASSERT_TRUE(WaitUntil([] { return nids_stub_exist_entered() >= 1; }));

    const std::vector<CacheKey> queuedKeys{CacheKey::FromBytes(MakeBinaryKey(2))};
    TaskId queuedTask = kInvalidTaskId;
    ASSERT_TRUE(client_->QueryAsync("", queuedKeys, queuedTask).ok());

    // It never reaches the library, so Wait must time out instead of blocking forever.
    TaskResult result;
    const auto status = client_->Wait(queuedTask, 20, result);
    EXPECT_EQ(status.code, StatusCode::TIMEOUT);
    ASSERT_FALSE(result.entryStatus.empty());
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::TIMEOUT);
    EXPECT_TRUE(client_->Check(queuedTask));  // consumed even on timeout

    nids_stub_set_exist_gate(0);
    ASSERT_TRUE(client_->Wait(firstTask, 1000, result).ok());
    // Only the first query reached nids_kv_exist: the abandoned one was dropped.
    EXPECT_EQ(nids_stub_exist_entered(), 1U);
    EXPECT_EQ(nids_stub_call_count(), 1U);
}

TEST_F(KvClientNidsTest, ShutdownJoinsBothWorkers)
{
    // Exercise both consumers, then shut down: both threads must join and the
    // process-wide context must be destroyed exactly once.
    const std::vector<CacheKey> keys{CacheKey::FromBytes(MakeBinaryKey(2))};
    TaskId queryTask = kInvalidTaskId;
    ASSERT_TRUE(client_->QueryAsync("", keys, queryTask).ok());
    TaskResult result;
    ASSERT_TRUE(client_->Wait(queryTask, 1000, result).ok());

    const auto entries = std::vector<KVBuffer>{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 3)};
    TaskId storeTask = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, storeTask).ok());
    ASSERT_TRUE(client_->Wait(storeTask, 1000, result).ok());

    ASSERT_TRUE(client_->Shutdown().ok());
    EXPECT_EQ(nids_stub_destroy_calls(), 1U);
    client_.reset();  // TearDown must not shut the client down twice
}

TEST_F(KvClientNidsTest, PublishesKvClientMetrics)
{
    auto backend = std::make_shared<RecordingMetricsBackend>();
    ASSERT_TRUE(kv::metrics::InstallBackend(backend));
    MetricsCleanup cleanup;

    const std::vector<KVBuffer> entries{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 11)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());
    TaskResult result;
    ASSERT_TRUE(client_->Wait(taskId, 1000, result).ok());

    // Counters mirror the ASU backend so existing dashboards keep working.
    EXPECT_DOUBLE_EQ(backend->Value("kv_client_store_requests_total"), 1.0);
    EXPECT_DOUBLE_EQ(backend->Value("kv_client_store_entries_total"), 1.0);
    EXPECT_DOUBLE_EQ(backend->Value("kv_client_store_errors_total"), 0.0);
    EXPECT_DOUBLE_EQ(backend->Value("kv_client_wait_requests_total"), 1.0);
    EXPECT_DOUBLE_EQ(backend->Value("kv_client_wait_errors_total"), 0.0);
    // One observation per stage: enqueue, queue, process, send and end to end.
    EXPECT_EQ(backend->Observations("kv_client_task_enqueue_duration_seconds"), 1U);
    EXPECT_EQ(backend->Observations("kv_client_task_queue_duration_seconds"), 1U);
    EXPECT_EQ(backend->Observations("kv_client_task_process_duration_seconds"), 1U);
    EXPECT_EQ(backend->Observations("kv_client_task_send_duration_seconds"), 1U);
    EXPECT_EQ(backend->Observations("kv_client_task_e2e_duration_seconds"), 1U);
}

TEST_F(KvClientNidsTest, CountsAbandonedSubmissions)
{
    auto backend = std::make_shared<RecordingMetricsBackend>();
    ASSERT_TRUE(kv::metrics::InstallBackend(backend));
    MetricsCleanup cleanup;

    // Occupy the control thread so the second query can never be submitted.
    nids_stub_set_exist_gate(1);
    const std::vector<CacheKey> firstKeys{CacheKey::FromBytes(MakeBinaryKey(1))};
    TaskId firstTask = kInvalidTaskId;
    ASSERT_TRUE(client_->QueryAsync("", firstKeys, firstTask).ok());
    ASSERT_TRUE(WaitUntil([] { return nids_stub_exist_entered() >= 1; }));

    const std::vector<CacheKey> queuedKeys{CacheKey::FromBytes(MakeBinaryKey(2))};
    TaskId queuedTask = kInvalidTaskId;
    ASSERT_TRUE(client_->QueryAsync("", queuedKeys, queuedTask).ok());
    TaskResult result;
    ASSERT_EQ(client_->Wait(queuedTask, 20, result).code, StatusCode::TIMEOUT);

    EXPECT_DOUBLE_EQ(backend->Value("kv_client_submission_timeout_total"), 1.0);
    // The IO never ran, so it must not pollute the end-to-end histogram.
    EXPECT_EQ(backend->Observations("kv_client_task_e2e_duration_seconds"), 0U);

    nids_stub_set_exist_gate(0);
    ASSERT_TRUE(client_->Wait(firstTask, 1000, result).ok());
}

TEST_F(KvClientNidsTest, ReapsAbandonedSubmittedTask)
{
    // Block put_batch inside the library, then let Wait time out while the submission
    // call is in flight: that is the window where the ABI task belongs to nobody.
    nids_stub_set_submit_gate(1);
    const std::vector<KVBuffer> entries{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 13)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());
    ASSERT_TRUE(WaitUntil([] { return nids_stub_submit_entered() >= 1; }));

    TaskResult result;
    ASSERT_EQ(client_->Wait(taskId, 20, result).code, StatusCode::TIMEOUT);

    const auto waitsBefore = nids_stub_wait_calls();
    nids_stub_set_submit_gate(0);
    // The reaper consumes it right away instead of leaving it until nids_kv_destroy.
    ASSERT_TRUE(WaitUntil([waitsBefore] { return nids_stub_wait_calls() > waitsBefore; }))
        << "the abandoned ABI task was never reaped";
    EXPECT_TRUE(WaitUntil([] { return nids_stub_pending_tasks() == 0; }));
}

TEST_F(KvClientNidsTest, SecondClientJoinsTheProcessContext)
{
    auto second = CreateKvClientNids();
    ASSERT_NE(second, nullptr);
    const auto status = second->Init(MakeConfig());
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(nids_stub_init_calls(), 1U);

    client_.reset();  // releases the fixture client
    EXPECT_EQ(nids_stub_destroy_calls(), 0U);
    second.reset();
    EXPECT_EQ(nids_stub_destroy_calls(), 1U);
}

TEST(KvClientNidsStandaloneTest, ConflictingConfigurationIsRejected)
{
    nids_stub_reset();
    nids_stub_reset_regions();
    auto first = CreateKvClientNids();
    ASSERT_NE(first, nullptr);
    ASSERT_TRUE(first->Init(MakeConfig()).ok());

    auto other = MakeConfig();
    other.attrs["nids.main_config_path"] = "/tmp/nids-other.conf";
    auto second = CreateKvClientNids();
    ASSERT_NE(second, nullptr);
    const auto status = second->Init(other);
    EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(nids_stub_init_calls(), 1U);
}

TEST(KvClientNidsStandaloneTest, MissingMainConfigIsRejected)
{
    nids_stub_reset();
    auto config = MakeConfig();
    config.attrs.erase("nids.main_config_path");
    auto client = CreateKvClientNids();
    const auto status = client->Init(config);
    EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(nids_stub_init_calls(), 0U);
}

TEST(KvClientNidsStandaloneTest, InitFailurePropagatesLibraryError)
{
    nids_stub_reset();
    nids_stub_set_init_error(NIDS_KV_ERR_INTERNAL);
    auto client = CreateKvClientNids();
    const auto status = client->Init(MakeConfig());
    EXPECT_EQ(status.code, StatusCode::INTERNAL_ERROR);
    EXPECT_EQ(nids_stub_init_calls(), 0U);
}

TEST(KvClientNidsStandaloneTest, AbiVersionMismatchIsRejected)
{
    nids_stub_reset();
    nids_stub_set_abi_version(NID_KV_ABI_VERSION + 1);
    auto client = CreateKvClientNids();
    const auto status = client->Init(MakeConfig());
    EXPECT_EQ(status.code, StatusCode::UNSUPPORTED);
    nids_stub_set_abi_version(NID_KV_ABI_VERSION);
}

TEST(KvClientNidsStandaloneTest, DeviceIdOverrideReachesLibrary)
{
    nids_stub_reset();
    auto config = MakeConfig();
    config.attrs["nids.device_id"] = "3";
    auto client = CreateKvClientNids();
    ASSERT_TRUE(client->Init(config).ok());
    EXPECT_EQ(nids_stub_last_init_device_id(), 3);
}

TEST(KvClientNidsStandaloneTest, SendsWholeRequestAsOneCall)
{
    nids_stub_reset();
    nids_stub_reset_regions();
    auto client = CreateKvClientNids();
    ASSERT_TRUE(client->Init(MakeConfig()).ok());

    std::vector<MemoryRegion> regions{MakeRegion(kBaseAddr, kRegionBytes)};
    std::vector<RegisteredMemory> registered;
    ASSERT_TRUE(client->RegisterRegions(regions, registered).ok());
    ASSERT_EQ(registered.size(), 1U);

    std::vector<KVBuffer> entries;
    for (std::uint64_t index = 0; index < 5; ++index) {
        entries.emplace_back(MakeBuffer(registered[0].handle, kBaseAddr + index * kBlockBytes,
                                        kBlockBytes, static_cast<std::uint32_t>(index), index));
    }
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client->StoreAsync("", entries, taskId).ok());
    TaskResult result;
    ASSERT_TRUE(client->Wait(taskId, 1000, result).ok());
    ASSERT_EQ(result.entryStatus.size(), 5U);
    for (const auto& entryStatus : result.entryStatus) { EXPECT_TRUE(entryStatus.ok()); }

    // The client never splits: one request maps to exactly one ABI call.
    ASSERT_EQ(nids_stub_call_count(), 1U);
    const auto* call = nids_stub_call(0);
    ASSERT_NE(call, nullptr);
    EXPECT_EQ(call->count, 5U);
    EXPECT_EQ(call->handles[0], registered[0].handle);
    EXPECT_EQ(call->mr_offsets[4], 4 * kBlockBytes);
    EXPECT_EQ(call->storage_offsets[4], 4U);
}

TEST(KvClientNidsStandaloneTest, RejectsRequestsAboveMaxIoCount)
{
    nids_stub_reset();
    nids_stub_reset_regions();
    auto config = MakeConfig();
    config.attrs["nids.max_io_count"] = "2";
    auto client = CreateKvClientNids();
    ASSERT_TRUE(client->Init(config).ok());

    std::vector<MemoryRegion> regions{MakeRegion(kBaseAddr, kRegionBytes)};
    std::vector<RegisteredMemory> registered;
    ASSERT_TRUE(client->RegisterRegions(regions, registered).ok());
    ASSERT_EQ(registered.size(), 1U);

    std::vector<KVBuffer> entries;
    for (std::uint64_t index = 0; index < 3; ++index) {
        entries.emplace_back(MakeBuffer(registered[0].handle, kBaseAddr + index * kBlockBytes,
                                        kBlockBytes, static_cast<std::uint32_t>(index), index));
    }
    TaskId taskId = kInvalidTaskId;
    const auto entriesStatus = client->StoreAsync("", entries, taskId);
    EXPECT_EQ(entriesStatus.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(taskId, kInvalidTaskId);

    // The same cap applies to key-based requests, and nothing reaches the library.
    std::vector<CacheKey> keys{CacheKey::FromBytes(MakeBinaryKey(1)),
                               CacheKey::FromBytes(MakeBinaryKey(2)),
                               CacheKey::FromBytes(MakeBinaryKey(3))};
    const auto keysStatus = client->QueryAsync("", keys, taskId);
    EXPECT_EQ(keysStatus.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(taskId, kInvalidTaskId);
    EXPECT_EQ(nids_stub_call_count(), 0U);
}

TEST(KvClientNidsStandaloneTest, AcceptsRequestAtMaxIoCount)
{
    nids_stub_reset();
    nids_stub_reset_regions();
    auto config = MakeConfig();
    config.attrs["nids.max_io_count"] = "2";
    auto client = CreateKvClientNids();
    ASSERT_TRUE(client->Init(config).ok());

    std::vector<MemoryRegion> regions{MakeRegion(kBaseAddr, kRegionBytes)};
    std::vector<RegisteredMemory> registered;
    ASSERT_TRUE(client->RegisterRegions(regions, registered).ok());

    std::vector<KVBuffer> entries;
    for (std::uint64_t index = 0; index < 2; ++index) {
        entries.emplace_back(MakeBuffer(registered[0].handle, kBaseAddr + index * kBlockBytes,
                                        kBlockBytes, static_cast<std::uint32_t>(index), index));
    }
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client->StoreAsync("", entries, taskId).ok());
    TaskResult result;
    EXPECT_TRUE(client->Wait(taskId, 1000, result).ok());
    ASSERT_EQ(nids_stub_call_count(), 1U);
    EXPECT_EQ(nids_stub_call(0)->count, 2U);
}

TEST(KvClientNidsStandaloneTest, ConfigSelectsNidsBackend)
{
    nids_stub_reset();
    nids_stub_reset_regions();
    auto client = CreateKvClient(MakeConfig());
    ASSERT_NE(client.get(), nullptr);
    const auto status = client->Init(MakeConfig());
    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(nids_stub_init_calls(), 1U);
}

TEST(KvClientNidsStandaloneTest, UnalignedRegionAddressIsRejected)
{
    nids_stub_reset();
    nids_stub_reset_regions();
    auto client = CreateKvClientNids();
    ASSERT_TRUE(client->Init(MakeConfig()).ok());
    std::vector<MemoryRegion> regions{MakeRegion(kBaseAddr + 8, kBlockBytes)};
    std::vector<RegisteredMemory> registered;
    const auto status = client->RegisterRegions(regions, registered);
    EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(nids_stub_register_calls(), 0U);
}

TEST(KvClientNidsStandaloneTest, RejectsInvalidShutdownWaiterTimeout)
{
    nids_stub_reset();
    nids_stub_reset_regions();
    auto client = CreateKvClientNids();
    ASSERT_NE(client, nullptr);
    auto zeroConfig = MakeConfig();
    zeroConfig.attrs["nids.shutdown_waiter_timeout_ms"] = "0";
    EXPECT_EQ(client->Init(zeroConfig).code, StatusCode::INVALID_ARGUMENT);

    auto validConfig = MakeConfig();
    validConfig.attrs["nids.shutdown_waiter_timeout_ms"] = "250";
    ASSERT_TRUE(client->Init(validConfig).ok());
    EXPECT_TRUE(client->Shutdown().ok());
}

// Exercises the strong-consistency read path and the query-mode routing against the
// new public API (explicit kvns argument, QueryMode, IoContext without kvns).
class KvClientNidsStrongReadTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        nids_stub_reset();
        nids_stub_reset_regions();
        client_ = CreateKvClientNids();
        ASSERT_NE(client_, nullptr);
        const auto status = client_->Init(MakeStrongReadConfig());
        ASSERT_TRUE(status.ok()) << status.message;
        registered_ = RegisterDefaultRegion();
    }

    void TearDown() override { client_.reset(); }

    RegisteredMemory RegisterDefaultRegion()
    {
        std::vector<MemoryRegion> regions{MakeRegion(kBaseAddr, kRegionBytes)};
        std::vector<RegisteredMemory> registered;
        const auto status = client_->RegisterRegions(regions, registered);
        EXPECT_TRUE(status.ok()) << status.message;
        EXPECT_EQ(registered.size(), 1U);
        return registered.empty() ? RegisteredMemory{} : registered.front();
    }

    MRHandle handle() const { return registered_.handle; }

    ClientPtr client_;
    RegisteredMemory registered_;
};

TEST_F(KvClientNidsStrongReadTest, StrongConsistencyReadCallsIntegrityAbiOnly)
{
    const std::vector<KVBuffer> entries{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->LoadAsyncWithConsistence("", entries, taskId).ok());
    TaskResult result;
    ASSERT_TRUE(client_->Wait(taskId, 1000, result).ok());
    EXPECT_EQ(CountCallsWithOp(5), 1U);  // nids_kv_get_batch_integrity
    EXPECT_EQ(CountCallsWithOp(1), 0U);  // ordinary nids_kv_get_batch never called
}

TEST_F(KvClientNidsStrongReadTest, LoadCallsOrdinaryGetOnly)
{
    const std::vector<KVBuffer> entries{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->LoadAsync("", entries, taskId).ok());
    TaskResult result;
    ASSERT_TRUE(client_->Wait(taskId, 1000, result).ok());
    EXPECT_EQ(CountCallsWithOp(1), 1U);
    EXPECT_EQ(CountCallsWithOp(5), 0U);
}

TEST_F(KvClientNidsStrongReadTest, StoreStillCallsPutBatch)
{
    const std::vector<KVBuffer> entries{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->StoreAsync("", entries, taskId).ok());
    TaskResult result;
    ASSERT_TRUE(client_->Wait(taskId, 1000, result).ok());
    ASSERT_EQ(nids_stub_call_count(), 1U);
    EXPECT_EQ(nids_stub_call(0)->op, 0);  // nids_kv_put_batch
    EXPECT_EQ(CountCallsWithOp(5), 0U);   // the integrity flag never reaches the write path
}

TEST_F(KvClientNidsStrongReadTest, IntegrityFailureStatusIsTerminalIoError)
{
    // status 5 ("value block not integrity") is terminal: it must surface as a
    // per-entry IO_ERROR and an overall PARTIAL_FAILED, never as NOT_FOUND/miss.
    nids_stub_set_entry_status(5);
    const std::vector<KVBuffer> entries{MakeBuffer(handle(), kBaseAddr, kBlockBytes, 0, 1)};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->LoadAsyncWithConsistence("", entries, taskId).ok());
    TaskResult result;
    const auto status = client_->Wait(taskId, 1000, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    EXPECT_NE(status.code, StatusCode::NOT_FOUND);
    ASSERT_EQ(result.entryStatus.size(), 1U);
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::IO_ERROR);
    EXPECT_NE(result.entryStatus[0].message.find("value block not integrity"), std::string::npos);
    EXPECT_EQ(CountCallsWithOp(5), 1U);
}

TEST_F(KvClientNidsStrongReadTest, QueryExactModeRoutesToPerKeyExist)
{
    const std::uint8_t bitmap[] = {1, 0};
    nids_stub_set_exists_bitmap(bitmap, 2);
    const std::vector<CacheKey> keys{CacheKey::FromBytes(MakeBinaryKey(1)),
                                     CacheKey::FromBytes(MakeBinaryKey(2))};
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->QueryAsync("", keys, taskId, IoContext{}, QueryMode::EXACT).ok());
    TaskResult result;
    ASSERT_TRUE(client_->Wait(taskId, 1000, result).ok());
    ASSERT_EQ(nids_stub_call_count(), 1U);
    EXPECT_EQ(nids_stub_call(0)->op, 2);  // nids_kv_exist
}

TEST_F(KvClientNidsStrongReadTest, QueryPrefixModeRoutesToExistPrefix)
{
    const std::uint8_t bitmap[] = {1, 1, 0, 1};
    nids_stub_set_exists_bitmap(bitmap, 4);
    std::vector<CacheKey> keys;
    for (std::uint64_t index = 0; index < 4; ++index) {
        keys.emplace_back(CacheKey::FromBytes(MakeBinaryKey(index)));
    }
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client_->QueryAsync("", keys, taskId, IoContext{}, QueryMode::PREFIX).ok());
    TaskResult result;
    ASSERT_TRUE(client_->Wait(taskId, 1000, result).ok());
    ASSERT_EQ(nids_stub_call_count(), 1U);
    EXPECT_EQ(nids_stub_call(0)->op, 4);  // nids_kv_exist_prefix
}

TEST_F(KvClientNidsStrongReadTest, QueryReversedModeIsUnsupported)
{
    const std::vector<CacheKey> keys{CacheKey::FromBytes(MakeBinaryKey(1))};
    TaskId taskId = kInvalidTaskId + 17;
    const auto status = client_->QueryAsync("", keys, taskId, IoContext{}, QueryMode::REVERSED);
    EXPECT_EQ(status.code, StatusCode::UNSUPPORTED);
    EXPECT_EQ(taskId, kInvalidTaskId);
    EXPECT_EQ(nids_stub_call_count(), 0U);
}

}  // namespace
}  // namespace kv
