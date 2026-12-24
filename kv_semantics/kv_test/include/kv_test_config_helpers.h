#pragma once

#include "kv_test_types.h"

namespace kv::bench {

constexpr auto kFakeNamespace = "kv_test";

bool HasFakeProvider(const KvTestConfig& config);
bool IsAivProviderMode(const KvTestConfig& config);
bool IsAicpuProviderMode(const KvTestConfig& config);
DeviceAllocationPolicy AllocationPolicyForConfig(const KvTestConfig& config);
void MaybePrepareFakeBackend(KvTestConfig& config, std::uint64_t valueSize,
                             std::uint32_t namespaceId);

}  // namespace kv::bench
