#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include <string>
#include <unistd.h>
#include <vector>
#include "device/accelerator_registry.h"
#include "storage/external/external_store_backend.h"

namespace mooncake {
namespace {
class SimulatedDevice final : public device::AcceleratorDevice {
public:
    device::AcceleratorVendor Vendor() const override { return device::AcceleratorVendor::kAscend; }
    bool Available(bool) const override { return true; }
    device::PointerInfo QueryPointer(const void* ptr) const override
    {
        return ptr == buffer.data() ? device::PointerInfo{device::MemoryKind::kDevice, 0}
                                    : device::PointerInfo{};
    }
    int32_t CurrentDeviceId() const override { return 0; }
    void SetContext(int32_t) const override {}
    bool Copy(void*, const void*, size_t, device::CopyDirection) const override { return false; }
    PinnedHostBuffer AllocatePinnedHost(size_t) const override { return {}; }
    alignas(512) std::array<char, 2048> buffer{};
};

TEST(MooncakePluginTest, ProviderRoundTrip)
{
    static SimulatedDevice device;
    static device::AcceleratorDeviceRegistrar registered(device);
    auto& bytes = device.buffer;
    alignas(512) std::array<char, 1024> host{};
    ExternalStoreBackend::Options options;
    options["plugin_path"] = KVCLIENT_MOONCAKE_PLUGIN;
    options["config_path"] = KVCLIENT_TEST_CONFIG;
    auto opened = CreateExternalStoreBackend("plugin", options, TenantId("tenant"));
    ASSERT_TRUE(opened);
    auto& backend = *opened;
    const auto caps = backend->Capabilities();
    EXPECT_TRUE(caps.supports_host_memory);
    EXPECT_TRUE(caps.supports_device_memory);
    EXPECT_TRUE(caps.requires_memory_registration);
    EXPECT_TRUE(caps.supports_range_read);
    EXPECT_TRUE(caps.supports_range_write);
    ASSERT_TRUE(backend->RegisterMemory(bytes.data(), bytes.size(), "*"));
    ASSERT_TRUE(backend->RegisterMemory(host.data(), host.size(), "*"));
    std::memset(bytes.data(), 'a', 512);
    std::memset(bytes.data() + 512, 'b', 512);

    ExternalStoreBackend::TaskOutput output;
    const auto key = std::string("round\0trip", 10) + std::to_string(getpid());
    const std::vector<std::vector<Slice>> sources{
        {{bytes.data(), 512}, {nullptr, 0}, {bytes.data() + 512, 512}},
        {{nullptr, 512}},
        {{nullptr, 0}},
    };
    auto put = backend->BatchPutAsync({key, "invalid", "empty"}, sources);
    ASSERT_TRUE(put);
    auto writes = backend->Wait(*put, output);
    ASSERT_EQ(writes.size(), 3);
    ASSERT_TRUE(writes[0]);
    EXPECT_FALSE(writes[1]);
    EXPECT_FALSE(writes[2]);

    auto exists = backend->BatchExistsAsync({key, "missing"});
    ASSERT_TRUE(exists);
    auto queried = backend->Wait(*exists, output);
    ASSERT_EQ(queried.size(), 2);
    EXPECT_TRUE(queried[0]);
    EXPECT_TRUE(queried[1]);
    EXPECT_EQ(output.exists, (std::vector<uint8_t>{1, 0}));
    EXPECT_EQ(output.object_sizes, (std::vector<size_t>{1024, 0}));

    auto mixed = backend->BatchExistsAsync({"missing", key, key});
    ASSERT_TRUE(mixed);
    auto hits = backend->Wait(*mixed, output);
    ASSERT_EQ(hits.size(), 3);
    ASSERT_TRUE(hits[0] && hits[1] && hits[2]);
    EXPECT_EQ(output.exists, (std::vector<uint8_t>{0, 1, 1}));
    EXPECT_EQ(output.object_sizes, (std::vector<size_t>{0, 1024, 1024}));

    auto get = backend->BatchGetAsync({key}, {{{host.data(), host.size()}}});
    ASSERT_TRUE(get);
    ASSERT_TRUE(backend->Wait(*get, output).at(0));
    EXPECT_EQ(output.actual_sizes, (std::vector<size_t>{1024}));
    EXPECT_EQ(std::memcmp(bytes.data(), host.data(), host.size()), 0);

    auto ranged = backend->BatchPutRangesAsync({key}, {{{bytes.data(), 512}}}, {{512}});
    ASSERT_TRUE(ranged);
    ASSERT_TRUE(backend->Wait(*ranged, output).at(0));
    auto read = backend->BatchGetRangesAsync(
        {key, key}, {{{bytes.data() + 1536, 512}}, {{bytes.data() + 1024, 512}}}, {{512}, {0}});
    ASSERT_TRUE(read);
    auto ranges = backend->Wait(*read, output);
    ASSERT_EQ(ranges.size(), 2);
    ASSERT_TRUE(ranges[0]);
    ASSERT_TRUE(ranges[1]);
    EXPECT_EQ(output.actual_sizes, (std::vector<size_t>{512, 512}));
    EXPECT_EQ(std::memcmp(bytes.data(), bytes.data() + 1536, 512), 0);
    EXPECT_EQ(std::memcmp(bytes.data(), bytes.data() + 1024, 512), 0);

    auto remove = backend->BatchRemoveAsync({key});
    ASSERT_TRUE(remove);
    ASSERT_TRUE(backend->Wait(*remove, output).at(0));
    exists = backend->BatchExistsAsync({key});
    ASSERT_TRUE(exists);
    ASSERT_TRUE(backend->Wait(*exists, output).at(0));
    EXPECT_EQ(output.exists, (std::vector<uint8_t>{0}));
    EXPECT_TRUE(backend->UnregisterMemory(bytes.data()));
    EXPECT_TRUE(backend->UnregisterMemory(host.data()));
}
}  // namespace
}  // namespace mooncake
