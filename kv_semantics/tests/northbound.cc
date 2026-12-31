// Compile the same calls against the isolated SDK and its concrete client.
#include <type_traits>
#include <utility>
#include "kv_client_instance.h"

namespace kvclient {
using kv::KvClient;
using Keys = const std::vector<CacheKey>&;
using BuffersIn = const std::vector<KVBuffer>&;
using Context = const IoContext&;
using KeyCall = Status (KvClient::*)(std::string, Keys, TaskId&, Context);
using DataCall = Status (KvClient::*)(std::string, BuffersIn, TaskId&, Context);
using QueryCall = Status (KvClient::*)(std::string, Keys, TaskId&, Context, QueryMode);

static_assert(sizeof(BinaryKey) == kv::kCacheKeySizeBytes);
static_assert(std::is_same_v<decltype(CacheKey::FromBytes(BinaryKey{})), CacheKey>);
static_assert(std::is_same_v<decltype(KVBuffer::key), CacheKey>);
static_assert(std::is_same_v<decltype(&KvClient::QueryAsync), QueryCall>);
static_assert(std::is_same_v<decltype(&KvClient::DeleteAsync), KeyCall>);
static_assert(std::is_same_v<decltype(&KvClient::LoadAsync), DataCall>);
static_assert(std::is_same_v<decltype(&KvClient::StoreAsync), DataCall>);
static_assert(std::is_same_v<decltype(&KvClient::LoadAsyncWithConsistence), DataCall>);
static_assert(std::is_same_v<decltype(IoContext::epoch), std::uint64_t>);
static_assert(std::is_same_v<decltype(kv::TaskResult::epoch), decltype(IoContext::epoch)>);

// Default arguments belong to the static client type. Check both without emitting calls.
template <class Client>
constexpr bool acceptsDefaultInputs =
    std::is_same_v<decltype(std::declval<Client&>().QueryAsync({}, std::declval<Keys>(),
                                                               std::declval<TaskId&>())),
                   Status> &&
    std::is_same_v<decltype(std::declval<Client&>().DeleteAsync({}, std::declval<Keys>(),
                                                                std::declval<TaskId&>())),
                   Status> &&
    std::is_same_v<decltype(std::declval<Client&>().LoadAsync({}, std::declval<BuffersIn>(),
                                                              std::declval<TaskId&>())),
                   Status> &&
    std::is_same_v<decltype(std::declval<Client&>().StoreAsync({}, std::declval<BuffersIn>(),
                                                               std::declval<TaskId&>())),
                   Status> &&
    std::is_same_v<decltype(std::declval<Client&>().LoadAsyncWithConsistence(
                       {}, std::declval<BuffersIn>(), std::declval<TaskId&>())),
                   Status>;

static_assert(acceptsDefaultInputs<KvClient>);
static_assert(acceptsDefaultInputs<KvClientInstance>);
static_assert(
    std::is_convertible_v<std::unique_ptr<KvClientInstance>, decltype(kv::CreateKvClient())>);
}  // namespace kvclient
