#define private public
#include "fake/fake_trans_provider.h"
#undef private
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <sstream>
#include <thread>
#include <unordered_set>
#include "parser_common.h"
#include "proto/kv_protocol.h"

namespace kv::test {
namespace {

constexpr std::uint16_t kCqeSuccess = 0x000;
constexpr std::uint16_t kCqeCheckResultBuffer = 0x732;

std::string FakeBackendKeyFileName(const BinaryKey& key)
{
    std::uint64_t hash = 1469598103934665603ULL;
    for (auto byte : CacheKeyView(key)) {
        hash ^= static_cast<unsigned char>(byte);
        hash *= 1099511628211ULL;
    }

    std::ostringstream stream;
    stream << std::hex << std::setw(16) << std::setfill('0') << hash << ".bin";
    return stream.str();
}

std::vector<std::uint32_t> BuildExistRequest(const std::vector<BinaryKey>& keys, bool sc)
{
    std::vector<std::uint32_t> request(kSqeDwordCount + keys.size() * kKeyEntryDwordCount, 0);
    request[0] = static_cast<std::uint32_t>(KvOpcode::Exist);
    request[1] = 1;
    request[10] = static_cast<std::uint32_t>(keys.size());
    if (sc) { request[10] |= 1U << 16; }
    for (std::size_t index = 0; index < keys.size(); ++index) {
        std::memcpy(request.data() + kSqeDwordCount + index * kKeyEntryDwordCount,
                    CacheKeyView(keys[index]).data(), kCacheKeySizeBytes);
    }
    return request;
}

std::array<std::uint32_t, kSqeDwordCount> BuildKeepAliveRequest(std::uint16_t cid)
{
    std::array<std::uint32_t, kSqeDwordCount> request{};
    request[0] =
        static_cast<std::uint32_t>(KvOpcode::KeepAlive) | (static_cast<std::uint32_t>(cid) << 16);
    return request;
}

TEST(FakeTransProviderTest, RegisterMemoryReturnsUniqueHandlesAcrossCalls)
{
    FakeTransProvider provider(FakeTransProviderConfig{});
    const std::vector<TransProvider::RegisterMemoryDesc> descs{
        {TransProvider::MemType::MEM_DEVICE, 0x1000, 4096},
        {TransProvider::MemType::MEM_DEVICE, 0x2000, 4096}
    };

    std::vector<MRHandle> firstHandles;
    ASSERT_TRUE(provider.RegisterMemory(descs, firstHandles).ok());
    std::vector<MRHandle> secondHandles;
    ASSERT_TRUE(provider.RegisterMemory(descs, secondHandles).ok());

    std::unordered_set<MRHandle> uniqueHandles;
    uniqueHandles.insert(firstHandles.begin(), firstHandles.end());
    uniqueHandles.insert(secondHandles.begin(), secondHandles.end());
    EXPECT_EQ(uniqueHandles.size(), firstHandles.size() + secondHandles.size());
    EXPECT_EQ(uniqueHandles.count(kInvalidMRHandle), 0);
}

TEST(FakeTransProviderTest, BindMemoryCreatesProviderLocalHandles)
{
    FakeTransProvider provider(FakeTransProviderConfig{});
    const std::vector<TransProvider::BindMemoryDesc> descs{
        {TransProvider::MemType::MEM_DEVICE, 0x1000, 4096, 1},
        {TransProvider::MemType::MEM_DEVICE, 0x2000, 4096, 1}
    };

    std::vector<MRHandle> handles;
    ASSERT_TRUE(provider.BindMemory(descs, handles).ok());

    ASSERT_EQ(handles.size(), descs.size());
    EXPECT_NE(handles[0], kInvalidMRHandle);
    EXPECT_NE(handles[1], kInvalidMRHandle);
    EXPECT_NE(handles[0], handles[1]);
}

TEST(FakeTransProviderTest, SendQueuesCompletionForWorker)
{
    FakeTransProviderConfig config;
    config.latencyUs = 20000;
    config.workerThreads = 2;
    FakeTransProvider provider(config);

    constexpr std::uint16_t cid = 7;
    auto request = BuildKeepAliveRequest(cid);
    std::array<std::uint32_t, kCqeDwordCount> completion{};
    std::vector<MRHandle> handles;
    ASSERT_TRUE(
        provider
            .RegisterMemory(
                {
                    {TransProvider::MemType::MEM_HOST,
                     reinterpret_cast<std::uintptr_t>(request.data()),    sizeof(request),
                     reinterpret_cast<std::uintptr_t>(request.data())   },
                    {TransProvider::MemType::MEM_HOST,
                     reinterpret_cast<std::uintptr_t>(completion.data()), sizeof(completion),
                     reinterpret_cast<std::uintptr_t>(completion.data())}
    },
                handles)
            .ok());

    const auto statuses = provider.Send(
        {
            {nullptr, request.data(), completion.data(), sizeof(request), 2}
    },
        0, 0);
    ASSERT_EQ(statuses.size(), 1U);
    ASSERT_TRUE(statuses[0].ok()) << statuses[0].message;
    EXPECT_EQ(__atomic_load_n(completion.data() + 3, __ATOMIC_ACQUIRE), 0U);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((__atomic_load_n(completion.data() + 3, __ATOMIC_ACQUIRE) & 0xFFFF) == 0 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(__atomic_load_n(completion.data() + 3, __ATOMIC_ACQUIRE) & 0xFFFF, cid);
}

TEST(FakeTransProviderTest, ParsesFileBackendNamespaceSizes)
{
    TransportConfig config;
    config.attrs["fake_backend.namespace_value_sizes"] = "tenant-a:4096, tenant-b:8192";
    const auto parsed = MakeFakeTransProviderConfig(config);
    EXPECT_EQ(parsed.valueSizesByGnsid.at(HashNamespace("tenant-a")), 4096U);
    EXPECT_EQ(parsed.valueSizesByGnsid.at(HashNamespace("tenant-b")), 8192U);
}

TEST(FakeTransProviderTest, FileBackendRequiresValidNamespaceSizes)
{
    TransportConfig config;
    EXPECT_THROW(MakeFakeTransProviderConfig(config), std::invalid_argument);
    for (const auto* value :
         {"", "cache", ":512", "cache:0", "cache:512B", "cache:512,cache:1024"}) {
        config.attrs["fake_backend.namespace_value_sizes"] = value;
        EXPECT_THROW(MakeFakeTransProviderConfig(config), std::invalid_argument);
    }
}

TEST(FakeTransProviderTest, ParsesWorkerThreadCount)
{
    TransportConfig config;
    config.attrs["fake_backend.namespace_value_sizes"] = "cache:512";
    config.attrs["fake_backend.worker_threads"] = "6";
    EXPECT_EQ(MakeFakeTransProviderConfig(config).workerThreads, 6U);
}

TEST(FakeTransProviderTest, ParsesImmediateCompletionMode)
{
    TransportConfig config;
    config.attrs["fake_backend.complete_immediately"] = "true";
    EXPECT_TRUE(MakeFakeTransProviderConfig(config).completeImmediately);
}

TEST(FakeTransProviderTest, ParsesLatencyInMicroseconds)
{
    TransportConfig config;
    config.attrs["fake_backend.namespace_value_sizes"] = "cache:512";
    config.attrs["fake_backend.latency_us"] = "250";
    EXPECT_EQ(MakeFakeTransProviderConfig(config).latencyUs, 250U);
}

TEST(FakeTransProviderTest, ImmediateCompletionBypassesBackendExecution)
{
    FakeTransProviderConfig config;
    config.completeImmediately = true;
    config.latencyUs = 1000000;
    FakeTransProvider provider(config);

    constexpr std::uint16_t cid = 11;
    std::array<std::uint32_t, kSqeDwordCount> request{};
    request[0] = 0xFFU | (static_cast<std::uint32_t>(cid) << 16);
    std::vector<std::uint32_t> completion;

    const auto status = provider.CompleteFakeBackendRequest(
        2, request.data(), request.size() * sizeof(std::uint32_t), completion);

    EXPECT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(completion.size(), kCqeDwordCount);
    EXPECT_EQ(completion[3] & 0xFFFF, cid);
    EXPECT_EQ(completion[3] >> 17, kCqeSuccess);
}

TEST(FakeTransProviderTest, ImmediateCompletionReportsAllQueriedKeysMissing)
{
    FakeTransProviderConfig config;
    config.completeImmediately = true;
    FakeTransProvider provider(config);

    BinaryKey first{};
    first[0] = std::byte{1};
    BinaryKey second{};
    second[0] = std::byte{2};
    for (const bool useSeekControl : {false, true}) {
        const auto request = BuildExistRequest({first, second}, useSeekControl);
        std::vector<std::uint32_t> completion;

        const auto status = provider.CompleteFakeBackendRequest(
            2, request.data(), request.size() * sizeof(std::uint32_t), completion);

        EXPECT_TRUE(status.ok()) << status.message;
        ASSERT_EQ(completion.size(), kCqeDwordCount + 1);
        EXPECT_EQ(completion[0] & 0xFFFF, 0U);
        EXPECT_EQ(completion[3] >> 17, kCqeCheckResultBuffer);
        EXPECT_EQ(completion[kCqeDwordCount], 0U);
    }
}

TEST(FakeTransProviderTest, NamespaceIsolatesStoreLoadQueryAndDeleteForTheSameKey)
{
    const auto path = std::filesystem::temp_directory_path() /
                      ("asu-fake-namespace-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    FakeTransProviderConfig config;
    config.storePath = path.string();
    config.valueSizesByGnsid.emplace(7, 512);
    config.valueSizesByGnsid.emplace(9, 512);
    config.latencyUs = 0;
    FakeTransProvider provider(config);
    BinaryKey bytes{};
    bytes[0] = std::byte{1};
    const BinaryKey key = bytes;
    alignas(512) std::array<char, 512> first;
    alignas(512) std::array<char, 512> second;
    alignas(512) std::array<char, 512> target{};
    first.fill('a');
    second.fill('b');
    alignas(64) std::array<std::uint32_t, 8> flag{};
    auto execute = [&](auto&& protocol, const auto& request) {
        std::vector<std::uint32_t> buffer(64, 0);
        const auto packed = protocol.PackSqe(request, buffer.data());
        ASSERT_TRUE(packed.ok()) << packed.message;
        std::vector<std::uint32_t> completion;
        ASSERT_TRUE(provider
                        .CompleteFakeBackendRequest(
                            2, buffer.data(), buffer.size() * sizeof(std::uint32_t), completion)
                        .ok());
        ASSERT_GE(completion.size(), kCqeDwordCount);
        EXPECT_EQ((completion[3] >> 17) & 0x7ff, kCqeSuccess);
    };
    KvStoreRequest store;
    store.key = key;
    store.buffer_length = store.length = 512;
    store.mr_key = 1;
    store.kv_ns_id = 7;
    store.buffer_addr = reinterpret_cast<std::uint64_t>(first.data());
    execute(KvStoreProtocol{}, store);
    store.kv_ns_id = 9;
    store.buffer_addr = reinterpret_cast<std::uint64_t>(second.data());
    execute(KvStoreProtocol{}, store);
    KvRetrieveRequest load;
    load.key = key;
    load.buffer_addr = reinterpret_cast<std::uint64_t>(target.data());
    load.buffer_length = load.length = 512;
    load.mr_key = 1;
    load.kv_ns_id = 7;
    execute(KvRetrieveProtocol{}, load);
    EXPECT_EQ(target, first);
    load.kv_ns_id = 9;
    execute(KvRetrieveProtocol{}, load);
    EXPECT_EQ(target, second);
    KvDeleteRequest remove;
    remove.kv_ns_id = 7;
    remove.keys = {key};
    remove.batch_number = 1;
    remove.response_buffer_addr = reinterpret_cast<std::uint64_t>(flag.data());
    remove.response_mr_key = 1;
    remove.rflag = true;
    execute(KvDeleteProtocol{}, remove);
    for (auto id : {7U, 9U}) {
        auto query = BuildExistRequest({key}, true);
        query[1] = id;
        std::vector<std::uint32_t> completion;
        ASSERT_TRUE(provider
                        .CompleteFakeBackendRequest(
                            2, query.data(), query.size() * sizeof(std::uint32_t), completion)
                        .ok());
        EXPECT_EQ(completion[0] & 0xffff, id == 7 ? 0U : 1U);
    }
    target.fill(0);
    execute(KvRetrieveProtocol{}, load);
    EXPECT_EQ(target, second);
    std::error_code errorCode;
    std::filesystem::remove_all(path, errorCode);
}

TEST(FakeTransProviderTest, PublishesOnlyAfterAllDisjointPayloadBytesAcrossProviders)
{
    const auto root = std::filesystem::temp_directory_path() /
                      ("asu-fake-fragments-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    FakeTransProviderConfig config;
    config.storePath = root.string();
    config.valueSizesByGnsid.emplace(7, 1024);
    config.valueSizesByGnsid.emplace(9, 512);
    FakeTransProvider first(config);
    FakeTransProvider second(config);
    BinaryKey key{std::byte{1}};
    const auto path = root / "asu-2" / "ns-7" / FakeBackendKeyFileName(key);
    alignas(512) std::array<char, 513> source{};
    alignas(512) std::array<char, 512> target{};
    const auto src = reinterpret_cast<std::uint64_t>(source.data());
    const auto dst = reinterpret_cast<std::uint64_t>(target.data());

    EXPECT_FALSE(first.StoreBytes(2, 8, key, 0, src, 512));

    // The tail succeeds. The next fragment would exceed the logical size.
    KvBatchStoreRequest batch;
    batch.kv_ns_id = 7;
    batch.entries = {
        {1024, key, src, 1, 512},
        {2048, key, src, 1, 513}
    };
    batch.batch_number = batch.entries.size();
    std::vector<std::uint32_t> request(kSqeDwordCount +
                                       batch.entries.size() * kBatchEntryDwordCount);
    ASSERT_TRUE(KvBatchStoreProtocol{}.PackSqe(batch, request.data()).ok());
    std::vector<std::uint32_t> completion;
    ASSERT_TRUE(first
                    .CompleteFakeBackendRequest(2, request.data(),
                                                request.size() * sizeof(std::uint32_t), completion)
                    .ok());
    ASSERT_GT(completion.size(), kCqeDwordCount);
    EXPECT_EQ((completion[3] >> 17) & 0x7ff, kCqeCheckResultBuffer);
    EXPECT_EQ(completion[kCqeDwordCount] & 0xff, 0x30U);
    EXPECT_EQ(std::filesystem::file_size(path), 4 + 1024 + 512);
    EXPECT_FALSE(second.ExistsKey(2, 7, key));
    EXPECT_FALSE(second.LoadBytes(2, 7, key, 1024, dst, 512));
    ASSERT_TRUE(second.StoreBytes(2, 9, key, 0, src, 512));
    EXPECT_FALSE(first.ExistsKey(2, 7, key));

    source.fill('a');
    ASSERT_TRUE(second.StoreBytes(2, 7, key, 0, src, 512));
    EXPECT_TRUE(first.ExistsKey(2, 7, key));
    ASSERT_TRUE(first.LoadBytes(2, 7, key, 0, dst, 512));
    EXPECT_TRUE(std::equal(target.begin(), target.end(), source.begin()));
    ASSERT_TRUE(first.LoadBytes(2, 7, key, 1024, dst, 512));
    EXPECT_EQ(target, (std::array<char, 512>{}));
    source.fill('b');
    ASSERT_TRUE(first.StoreBytes(2, 7, key, 0, src, 512));
    EXPECT_TRUE(second.ExistsKey(2, 7, key));
    ASSERT_TRUE(second.LoadBytes(2, 7, key, 0, dst, 512));
    EXPECT_TRUE(std::equal(target.begin(), target.end(), source.begin()));
    ASSERT_TRUE(second.LoadBytes(2, 7, key, 1024, dst, 512));
    EXPECT_EQ(target, (std::array<char, 512>{}));
    std::filesystem::resize_file(path, 4 + 511);
    ASSERT_TRUE(first.LoadBytes(2, 7, key, 0, dst, 512));
    EXPECT_EQ(target[510], 'b');
    EXPECT_EQ(target[511], 0);
    std::filesystem::remove_all(root);
}

TEST(FakeTransProviderTest, CountsAlignedSlicesWithoutWritingPadding)
{
    const auto root = std::filesystem::temp_directory_path() /
                      ("asu-fake-alignment-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    FakeTransProviderConfig config;
    config.storePath = root.string();
    config.valueSizesByGnsid.emplace(7, 512 + 128);
    FakeTransProvider provider(config);
    BinaryKey key{std::byte{1}};
    alignas(512) std::array<char, 256> source{};
    const auto src = reinterpret_cast<std::uint64_t>(source.data());

    ASSERT_TRUE(provider.StoreBytes(2, 7, key, 0, src, 256));
    EXPECT_FALSE(provider.ExistsKey(2, 7, key));
    ASSERT_TRUE(provider.StoreBytes(2, 7, key, 512, src, 128));
    EXPECT_TRUE(provider.ExistsKey(2, 7, key));
    const auto path = root / "asu-2" / "ns-7" / FakeBackendKeyFileName(key);
    EXPECT_EQ(std::filesystem::file_size(path), 4 + 512 + 128);
    std::filesystem::remove_all(root);
}

TEST(FakeTransProviderTest, SharedProviderIsolatesTheSameKeyAcrossNodes)
{
    const auto root = std::filesystem::temp_directory_path() /
                      ("fake-nodes-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    FakeTransProviderConfig config;
    config.storePath = root.string();
    config.valueSizesByGnsid.emplace(7, 1024);
    FakeTransProvider provider(config);
    BinaryKey key{std::byte{1}};
    alignas(512) std::array<char, 512> source{};
    const auto addr = reinterpret_cast<std::uint64_t>(source.data());

    ASSERT_TRUE(provider.StoreBytes(1, 7, key, 0, addr, 512));
    ASSERT_TRUE(provider.StoreBytes(2, 7, key, 512, addr, 512));
    EXPECT_FALSE(provider.ExistsKey(1, 7, key));
    EXPECT_FALSE(provider.ExistsKey(2, 7, key));
    ASSERT_TRUE(provider.StoreBytes(1, 7, key, 512, addr, 512));
    EXPECT_TRUE(provider.ExistsKey(1, 7, key));
    EXPECT_FALSE(provider.ExistsKey(2, 7, key));
    ASSERT_TRUE(provider.DeleteKey(1, 7, key));
    ASSERT_TRUE(provider.StoreBytes(2, 7, key, 0, addr, 512));
    EXPECT_TRUE(provider.ExistsKey(2, 7, key));
    EXPECT_FALSE(provider.ExistsKey(1, 7, key));
    std::filesystem::remove_all(root);
}

TEST(FakeTransProviderTest, DeleteAndRestartDiscardPartialProgress)
{
    const auto root = std::filesystem::temp_directory_path() /
                      ("asu-fake-restart-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    FakeTransProviderConfig config;
    config.storePath = root.string();
    config.valueSizesByGnsid.emplace(1, 1024);
    FakeTransProvider provider(config);
    BinaryKey key{std::byte{1}};
    const auto path = root / "asu-2" / "ns-1" / FakeBackendKeyFileName(key);
    std::filesystem::create_directories(path.parent_path());
    // Simulate a partial file from another process lifetime.
    std::ofstream(path, std::ios::binary).write(std::string(1028, 0).data(), 1028);
    EXPECT_FALSE(provider.ExistsKey(2, 1, key));
    alignas(512) std::array<char, 512> source{};
    const auto addr = reinterpret_cast<std::uint64_t>(source.data());
    ASSERT_TRUE(provider.StoreBytes(2, 1, key, 0, addr, 512));
    EXPECT_EQ(std::filesystem::file_size(path), 4 + 1024);
    EXPECT_FALSE(provider.ExistsKey(2, 1, key));
    ASSERT_TRUE(provider.DeleteKey(2, 1, key));
    ASSERT_TRUE(provider.StoreBytes(2, 1, key, 512, addr, 512));
    EXPECT_FALSE(provider.ExistsKey(2, 1, key));
    ASSERT_TRUE(provider.StoreBytes(2, 1, key, 0, addr, 512));
    EXPECT_TRUE(provider.ExistsKey(2, 1, key));
    std::filesystem::remove_all(root);
}

TEST(FakeTransProviderTest, ExistHonorsSeekControl)
{
    const auto storePath =
        std::filesystem::temp_directory_path() /
        ("asu-fake-sc-test-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto asuPath = storePath / "asu-2" / "ns-1";
    std::filesystem::create_directories(asuPath);

    BinaryKey first{};
    first[0] = std::byte{1};
    BinaryKey missing{};
    missing[0] = std::byte{2};
    BinaryKey third{};
    third[0] = std::byte{3};
    const std::uint32_t complete = 1;
    for (const auto& key : {first, third}) {
        std::ofstream output(asuPath / FakeBackendKeyFileName(key), std::ios::binary);
        output.write(reinterpret_cast<const char*>(&complete), sizeof(complete));
    }

    FakeTransProviderConfig config;
    config.storePath = storePath.string();
    config.latencyUs = 0;
    const std::vector<BinaryKey> keys{first, missing, third};
    FakeTransProvider provider{config};

    auto request = BuildExistRequest(keys, false);
    std::vector<std::uint32_t> completion;
    auto status = provider.CompleteFakeBackendRequest(
        2, request.data(), request.size() * sizeof(std::uint32_t), completion);
    EXPECT_TRUE(status.ok()) << status.message;
    ASSERT_GT(completion.size(), kCqeDwordCount);
    EXPECT_EQ(completion[0] & 0xFFFF, 1U);

    request = BuildExistRequest(keys, true);
    status = provider.CompleteFakeBackendRequest(
        2, request.data(), request.size() * sizeof(std::uint32_t), completion);
    EXPECT_TRUE(status.ok()) << status.message;
    ASSERT_GT(completion.size(), kCqeDwordCount);
    EXPECT_EQ(completion[0] & 0xFFFF, 2U);
    EXPECT_EQ(completion[kCqeDwordCount] & 0x7, 0x5U);

    std::error_code errorCode;
    std::filesystem::remove_all(storePath, errorCode);
}

}  // namespace
}  // namespace kv::test
