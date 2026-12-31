#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include "external_store_plugin.h"
#include "kv_client.h"

namespace {

int32_t Code(const kv::Status& status)
{
    using Code = kv::StatusCode;
    switch (status.code) {
        case Code::OK:
        case Code::ENTRY_KEY_EXIST: return MC_STORE_OK;
        case Code::ENTRY_KEY_NOT_FOUND:
        case Code::ENTRY_KEY_NOT_EXIST:
        case Code::ENTRY_DATA_NOT_EXIST:
        case Code::CQE_KEY_NOT_EXIST: return MC_STORE_MISSING;
        case Code::INVALID_ARGUMENT:
        case Code::BUFFER_NOT_REGISTERED:
        case Code::TASK_NOT_FOUND:
        case Code::CQE_INVALID_FIELD_IN_COMMAND: return MC_STORE_INVALID;
        case Code::UNSUPPORTED:
        case Code::BUFFER_NOT_SUPPORTED:
        case Code::CQE_INVALID_COMMAND_OPCODE: return MC_STORE_UNSUPPORTED;
        case Code::NOT_INITIALIZED:
        case Code::RESOURCE_BUSY:
        case Code::CQE_RESOURCE_BUSY: return MC_STORE_UNAVAILABLE;
        case Code::INTERNAL_ERROR:
        case Code::CQE_INTERNAL_ERROR: return MC_STORE_INTERNAL;
        default: return MC_STORE_IO_ERROR;
    }
}

struct Backend {
    std::unique_ptr<kv::KvClient> client;
    std::string kvns;
    std::shared_mutex mutex;
    std::map<uintptr_t, kv::RegisteredMemory> regions;
};
struct Task {
    kv::TaskId id = kv::kInvalidTaskId;
    // Input object index for each entry submitted to the SDK.
    std::vector<size_t> objectIndices;
    std::vector<mc_store_result> results;
};

template <class F>
int32_t Call(F&& fn) noexcept
{
    try {
        return fn();
    } catch (...) {
        return MC_STORE_INTERNAL;
    }
}

int32_t Create(mc_store_string tenant, const char* configPath, void** instance, char* error,
               size_t capacity) noexcept
{
    if (!instance) return MC_STORE_INVALID;
    *instance = nullptr;
    try {
        if (!tenant.data) return MC_STORE_INVALID;
        if (!configPath || !*configPath) {
            if (error && capacity) std::snprintf(error, capacity, "KVClient requires config_path");
            return MC_STORE_INVALID;
        }
        kv::KvClientConfig config;
        auto status = kv::KvClientConfig::LoadFromFile(configPath, config);
        if (status.ok()) {
            auto client = kv::CreateKvClient();
            status = client->Init(config);
            if (status.ok()) {
                auto backend = std::make_unique<Backend>();
                backend->client = std::move(client);
                backend->kvns.assign(tenant.data, tenant.size);
                *instance = backend.release();
                return MC_STORE_OK;
            }
        }
        if (error && capacity) std::snprintf(error, capacity, "%s", status.message.c_str());
        return Code(status);
    } catch (const std::exception& e) {
        if (error && capacity) std::snprintf(error, capacity, "%s", e.what());
        return MC_STORE_INTERNAL;
    } catch (...) {
        return MC_STORE_INTERNAL;
    }
}

int32_t Destroy(void* instance) noexcept
{
    return Call([&] {
        std::unique_ptr<Backend> owner(static_cast<Backend*>(instance));
        return owner ? Code(owner->client->Shutdown()) : int32_t(MC_STORE_OK);
    });
}

int32_t Register(void* instance, void* addr, size_t size, uint32_t kind, int32_t device) noexcept
{
    return Call([&]() -> int32_t {
        if ((kind != MC_STORE_DEVICE && kind != MC_STORE_HOST) || !addr || !size)
            return MC_STORE_INVALID;
        auto& backend = *static_cast<Backend*>(instance);
        const auto base = reinterpret_cast<uintptr_t>(addr);
        std::lock_guard lock(backend.mutex);
        auto [it, inserted] = backend.regions.try_emplace(base);
        if (!inserted) return MC_STORE_INVALID;
        std::vector<kv::RegisteredMemory> registered;
        const bool isDevice = kind == MC_STORE_DEVICE;
        const kv::MemoryRegion region{isDevice ? kv::MemoryType::DEVICE : kv::MemoryType::HOST,
                                      base, size, isDevice ? device : -1};
        kv::Status status;
        try {
            status = backend.client->RegisterRegions({region}, registered);
        } catch (...) {
            backend.regions.erase(it);
            throw;
        }
        if (!status.ok() || registered.empty()) {
            backend.regions.erase(it);
            return status.ok() ? MC_STORE_UNAVAILABLE : Code(status);
        }
        it->second = registered.front();
        return MC_STORE_OK;
    });
}

int32_t Unregister(void* instance, void* addr) noexcept
{
    return Call([&]() -> int32_t {
        auto& backend = *static_cast<Backend*>(instance);
        std::lock_guard lock(backend.mutex);
        const auto it = backend.regions.find(reinterpret_cast<uintptr_t>(addr));
        if (it == backend.regions.end()) return MC_STORE_OK;
        auto status = backend.client->UnregisterRegions({it->second});
        if (status.ok()) backend.regions.erase(it);
        return Code(status);
    });
}

std::optional<kv::CacheKey> CopyKey(mc_store_string key)
{
    if (!key.data && key.size) return std::nullopt;
    return kv::CacheKey::FromString(std::string(key.data ? key.data : "", key.size));
}

int32_t AppendObject(Backend& backend, const mc_store_object& object, bool ranges,
                     std::vector<kv::KVBuffer>& buffers, uint64_t& bytes)
{
    if (!object.slice_count || !object.slices) return MC_STORE_INVALID;
    auto key = CopyKey(object.key);
    if (!key) return MC_STORE_INVALID;
    for (size_t j = 0; j < object.slice_count; ++j) {
        const auto& slice = object.slices[j];
        if (!slice.size) continue;
        const uint64_t offset = ranges ? slice.object_offset : bytes;
        if (slice.size > UINT32_MAX || offset > UINT32_MAX) return MC_STORE_UNSUPPORTED;
        const auto addr = reinterpret_cast<uintptr_t>(slice.data);
        auto it = backend.regions.upper_bound(addr);
        if (it == backend.regions.begin()) return MC_STORE_INVALID;
        --it;
        const auto& registered = it->second;
        auto delta = addr - it->first;
        if (delta > registered.region.size || slice.size > registered.region.size - delta)
            return MC_STORE_INVALID;
        auto& buffer = buffers.emplace_back();
        buffer.key = *key;
        buffer.buffer = {registered.region, registered.handle};
        buffer.buffer.region.addr = addr;
        buffer.buffer.region.size = slice.size;
        buffer.offset = static_cast<uint32_t>(offset);
        bytes += slice.size;
    }
    return MC_STORE_OK;
}

template <class Enqueue>
int32_t SubmitBatch(void* instance, const mc_store_object* objects, size_t count, void** handle,
                    Enqueue enqueue) noexcept
{
    return Call([&]() -> int32_t {
        if (!handle) return MC_STORE_INVALID;
        *handle = nullptr;
        if (!instance || (count && !objects)) return MC_STORE_INVALID;
        auto task = std::make_unique<Task>();
        task->results.resize(count);
        const auto status = enqueue(*static_cast<Backend*>(instance), *task);
        if (!status.ok()) return Code(status);
        *handle = task.release();
        return MC_STORE_OK;
    });
}

template <auto submit, class... Args>
int32_t SubmitKeys(void* instance, const mc_store_object* objects, size_t count, void** handle,
                   Args... args) noexcept
{
    return SubmitBatch(instance, objects, count, handle, [&](Backend& backend, Task& task) {
        std::vector<kv::CacheKey> keys;
        keys.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto key = CopyKey(objects[i].key);
            if (!key) {
                task.results[i].status = MC_STORE_INVALID;
                continue;
            }
            keys.push_back(std::move(*key));
            task.objectIndices.push_back(i);
        }
        if (keys.empty()) return kv::Status::OK();
        return (backend.client.get()->*submit)(backend.kvns, keys, task.id, {}, args...);
    });
}

template <auto submit, class ResultForSize>
int32_t SubmitIo(void* instance, const mc_store_object* objects, size_t count, void** handle,
                 bool ranges, ResultForSize resultForSize) noexcept
{
    return SubmitBatch(instance, objects, count, handle, [&](Backend& backend, Task& task) {
        std::vector<kv::KVBuffer> buffers;
        std::shared_lock lock(backend.mutex);
        for (size_t i = 0; i < count; ++i) {
            const size_t start = buffers.size();
            auto& result = task.results[i];
            uint64_t bytes = 0;
            result.status = AppendObject(backend, objects[i], ranges, buffers, bytes);
            if (result.status != MC_STORE_OK) {
                buffers.resize(start);
                continue;
            }
            result = resultForSize(bytes);
            task.objectIndices.insert(task.objectIndices.end(), buffers.size() - start, i);
        }
        if (buffers.empty()) return kv::Status::OK();
        return (backend.client.get()->*submit)(backend.kvns, buffers, task.id, {});
    });
}

mc_store_result ReadResult(uint64_t bytes)
{
    // A successful KVClient read fills each submitted buffer.
    return {MC_STORE_OK, bytes};
}

mc_store_result WriteResult(uint64_t bytes) { return {bytes ? MC_STORE_OK : MC_STORE_INVALID, 0}; }

int32_t Get(void* instance, const mc_store_object* objects, size_t count, void** handle) noexcept
{
    return SubmitIo<&kv::KvClient::LoadAsync>(instance, objects, count, handle, /*ranges=*/false,
                                              ReadResult);
}

int32_t GetRanges(void* instance, const mc_store_object* objects, size_t count,
                  void** handle) noexcept
{
    return SubmitIo<&kv::KvClient::LoadAsync>(instance, objects, count, handle, /*ranges=*/true,
                                              ReadResult);
}

int32_t Put(void* instance, const mc_store_object* objects, size_t count, void** handle) noexcept
{
    return SubmitIo<&kv::KvClient::StoreAsync>(instance, objects, count, handle, /*ranges=*/false,
                                               WriteResult);
}

int32_t PutRanges(void* instance, const mc_store_object* objects, size_t count,
                  void** handle) noexcept
{
    return SubmitIo<&kv::KvClient::StoreAsync>(instance, objects, count, handle, /*ranges=*/true,
                                               WriteResult);
}

int32_t Remove(void* instance, const mc_store_object* objects, size_t count, void** handle) noexcept
{
    return SubmitKeys<&kv::KvClient::DeleteAsync>(instance, objects, count, handle);
}

int32_t Exists(void* instance, const mc_store_object* objects, size_t count, void** handle) noexcept
{
    return SubmitKeys<&kv::KvClient::QueryAsync>(instance, objects, count, handle,
                                                 kv::QueryMode::EXACT);
}

int32_t Wait(void* instance, void* handle, mc_store_result* results, size_t count) noexcept
{
    return Call([&]() -> int32_t {
        std::unique_ptr<Task> task(static_cast<Task*>(handle));
        auto& backend = *static_cast<Backend*>(instance);
        kv::TaskResult completed;
        kv::Status status;
        if (task->id) {
            // Mooncake can release the buffers as soon as wait returns. A caller-side SDK
            // timeout consumes the task before IO drains, so wait for terminal completion.
            status =
                backend.client->Wait(task->id, std::numeric_limits<uint64_t>::max(), completed);
        }
        if (count != task->results.size() || (count && !results)) return MC_STORE_INVALID;
        std::copy(task->results.begin(), task->results.end(), results);
        const bool perEntry = status.ok() || status.code == kv::StatusCode::PARTIAL_FAILED;
        if (perEntry && completed.entryStatus.size() != task->objectIndices.size()) {
            // Only submitted objects depend on the SDK results.
            for (size_t index : task->objectIndices) results[index] = {MC_STORE_IO_ERROR, 0};
            return MC_STORE_OK;
        }
        for (size_t i = 0; i < task->objectIndices.size(); ++i) {
            const auto& raw = perEntry ? completed.entryStatus[i] : status;
            auto& result = results[task->objectIndices[i]];
            if (result.status != MC_STORE_OK) continue;
            result.status = Code(raw);
            if (completed.queryResult && raw.ok()) {
                // The bitmap follows the submitted keys, excluding invalid input objects.
                const auto& exists = completed.queryResult->exists;
                if (i >= exists.size()) {
                    result.status = MC_STORE_IO_ERROR;
                } else if (!exists[i]) {
                    result.status = MC_STORE_MISSING;
                }
            }
            if (result.status != MC_STORE_OK) {
                result.actual_size = 0;
            } else if (completed.queryResult && i < completed.queryResult->valueSizes.size()) {
                result.actual_size = completed.queryResult->valueSizes[i];
            }
        }
        return MC_STORE_OK;
    });
}
constexpr mc_store_plugin api = [] {
    mc_store_plugin plugin{};
    plugin.create = Create;
    plugin.destroy = Destroy;
    plugin.register_memory = Register;
    plugin.unregister_memory = Unregister;
    plugin.put_async = Put;
    plugin.put_ranges_async = PutRanges;
    plugin.remove_async = Remove;
    plugin.exists_async = Exists;
    plugin.get_async = Get;
    plugin.get_ranges_async = GetRanges;
    plugin.wait = Wait;
    return plugin;
}();
}  // namespace

extern "C" const mc_store_plugin* mooncake_external_store_get_api(void) { return &api; }
