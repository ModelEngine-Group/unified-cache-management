/**
 * MIT License
 *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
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
#include <array>
#include <list>
#include <mutex>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include "config_parser.h"
#include "detail/asu_shared_context.h"
#include "detail/store_health_config.h"
#include "health_breaker_store.h"
#include "library_loader.h"
#include "ucmstore_v1.h"

namespace py = pybind11;

namespace UC::PipelineStore {

constexpr Detail::TaskHandle UNHEALTHY_DUMP_TASK = 0;

class StoreNotFoundError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class StoreUnhealthyError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class AsuSharedHandle : public std::enable_shared_from_this<AsuSharedHandle> {
public:
    ~AsuSharedHandle()
    {
        // Connector shutdown and construction rollback close explicitly. The last reference
        // also closes a handle discarded directly through the native binding.
        if (context_) {
            std::array<char, 2048> error{};
            if (!stopped_ && !close_(context_, error.data(), error.size())) {
                UC_ERROR("FAWA resource cleanup unconfirmed: {}", error.data());
                return;  // Keep context and plugin loaded on unconfirmed cleanup.
            }
            destroy_(context_);
        }
        if (library_) { dlclose(library_); }
    }

    Status Setup(const std::string& path, StoreV1& store, Detail::Dictionary& config)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_ || (library_ && (!context_ || path != path_))) {
            throw std::runtime_error("shared ASU handle is stopped or bound to a different plugin");
        }
        if (!context_) {
            path_ = path;
            library_ = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!library_) { throw std::runtime_error("cannot load shared ASU plugin: " + std::string(dlerror())); }
            const auto create = reinterpret_cast<decltype(&UcmAsuSharedCreateContext)>(
                dlsym(library_, "UcmAsuSharedCreateContext"));
            close_ = reinterpret_cast<decltype(close_)>(dlsym(library_, "UcmAsuSharedCloseContext"));
            destroy_ = reinterpret_cast<decltype(destroy_)>(dlsym(library_, "UcmAsuSharedDestroyContext"));
            if (!create || !close_ || !destroy_ || !(context_ = create())) {
                throw std::runtime_error("cannot create shared ASU plugin context");
            }
        }
        config.Set("asu_shared_context", context_);
        return store.Setup(config);
    }

    std::string Close()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!stopped_) {
            stopped_ = true;
            if (context_) {
                retainOnFailure_ = shared_from_this();
                std::array<char, 2048> error{};
                if (close_(context_, error.data(), error.size())) { retainOnFailure_.reset(); }
                else { error_ = error[0] ? error.data() : "ASU Shutdown failed"; }
            }
        }
        return error_;
    }

private:
    std::mutex mutex_;
    bool stopped_{false};
    std::string path_, error_;
    void* library_{nullptr};
    void* context_{nullptr};
    decltype(&UcmAsuSharedCloseContext) close_{nullptr};
    decltype(&UcmAsuSharedDestroyContext) destroy_{nullptr};
    std::shared_ptr<AsuSharedHandle> retainOnFailure_;
};

class PipelineStore {
    using StoreLoader = LibraryLoader<StoreV1>;
    template <typename T>
    struct BufferArrayView {
        const T* data;
        size_t num;
        BufferArrayView(const pybind11::buffer& buffer)
        {
            const auto info = buffer.request(false);
            data = static_cast<const T*>(info.ptr);
            const auto scale = sizeof(T) / info.itemsize;
            num = static_cast<size_t>(info.shape[0]) / scale;
        }
        const T* operator[](size_t i) const noexcept { return data + i; }
    };
    template <typename T>
    struct Buffer2DArrayView {
        const T* data;
        size_t rows, cols;
        Buffer2DArrayView(const pybind11::buffer& buffer)
        {
            const auto info = buffer.request(false);
            data = static_cast<const T*>(info.ptr);
            const auto scale = sizeof(T) / info.itemsize;
            rows = static_cast<size_t>(info.shape[0]) / scale;
            cols = static_cast<size_t>(info.shape[1]) / scale;
        }
        const T* operator[](size_t r) const noexcept { return data + r * cols; }
    };

    // Destroy Stores and their loaders before releasing the host's plugin reference.
    std::shared_ptr<AsuSharedHandle> sharedAsu_;
    std::list<StoreLoader> loaders_;
    std::list<std::shared_ptr<StoreV1>> stores_;
    std::list<std::shared_ptr<HealthBreakerStore>> healthBreakerStores_;
    StoreV1* entry_{nullptr};

    StoreV1* StoreBack() const { return entry_; }
    [[noreturn]] static void ThrowError(const Status& s)
    {
        if (s == Status::NotFound()) { throw StoreNotFoundError{s.ToString()}; }
        if (s == Status::StoreUnhealthy()) { throw StoreUnhealthyError{s.ToString()}; }
        throw std::runtime_error{s.ToString()};
    }
    static void ThrowIfFailed(const Status& s)
    {
        if (s.Success()) { return; }
        ThrowError(s);
    }
    static Detail::StoreHealthConfig ParseHealthConfig(const py::dict& config)
    {
        Detail::StoreHealthConfig result;
        auto readSeconds = [&config](const char* name, auto defaultValue) {
            if (!config.contains(name)) { return defaultValue; }
            auto seconds = py::cast<double>(config[name]);
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::duration<double>(seconds));
        };
        if (config.contains("enabled")) { result.enabled = py::cast<bool>(config["enabled"]); }
        result.healthCheckInterval =
            readSeconds("health_check_interval_s", result.healthCheckInterval);
        result.healthCheckTimeout =
            readSeconds("health_check_timeout_s", result.healthCheckTimeout);
        if (config.contains("health_window_size")) {
            result.healthWindowSize = py::cast<size_t>(config["health_window_size"]);
        }
        if (config.contains("failure_threshold")) {
            result.failureThreshold = py::cast<size_t>(config["failure_threshold"]);
        }
        if (config.contains("passive_enabled")) {
            result.passiveEnabled = py::cast<bool>(config["passive_enabled"]);
        }
        if (config.contains("passive_window_s")) {
            result.passiveWindow =
                std::chrono::seconds{py::cast<int64_t>(config["passive_window_s"])};
        }
        if (config.contains("passive_failure_threshold")) {
            result.passiveFailureThreshold = py::cast<size_t>(config["passive_failure_threshold"]);
        }
        result.initialCooldown = readSeconds("initial_cooldown_s", result.initialCooldown);
        result.maxCooldown = readSeconds("max_cooldown_s", result.maxCooldown);
        result.stableResetAfter = readSeconds("stable_reset_after_s", result.stableResetAfter);
        if (config.contains("backoff_factor")) {
            result.backoffFactor = py::cast<double>(config["backoff_factor"]);
        }
        ThrowIfFailed(result.Validate());
        return result;
    }
    static Detail::TaskDesc MakeTaskDesc(const pybind11::buffer& ids,
                                         const pybind11::buffer& indexes,
                                         const pybind11::buffer& addrs)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        BufferArrayView<size_t> idxArr{indexes};
        Buffer2DArrayView<void*> addrArr{addrs};
        if (idArr.num != idxArr.num || idArr.num != addrArr.rows) {
            ThrowIfFailed(
                Status::InvalidParam("invalid dim: {},{},{}", idArr.num, idxArr.num, addrArr.rows));
        }
        Detail::TaskDesc desc;
        desc.reserve(idArr.num);
        for (size_t i = 0; i < idArr.num; i++) {
            Detail::Shard shard;
            shard.owner = *idArr[i];
            shard.index = *idxArr[i];
            shard.addrs.assign(addrArr[i], addrArr[i] + addrArr.cols);
            desc.push_back(std::move(shard));
        }
        return desc;
    }

public:
    PipelineStore() = default;
    ~PipelineStore()
    {
        for (auto& healthBreakerStore : healthBreakerStores_) { healthBreakerStore->Stop(); }
        healthBreakerStores_.clear();
        while (!stores_.empty()) { stores_.pop_back(); }
    }
    void Stack(const std::string& name, const std::string& path, const py::dict& dict)
    {
        // dict.copy() is needed: both caller-owned configs keep the original handle.
        auto storeDict = dict.attr("copy")().cast<py::dict>();
        std::shared_ptr<AsuSharedHandle> handle;
        std::shared_ptr<void> owner;
        if (storeDict.contains("asu_shared_client_handle")) {
            if (name != "Asu" || entry_ ||
                !storeDict.contains("asu_shared_client") ||
                storeDict["asu_shared_client"].ptr() != Py_True) {
                throw std::invalid_argument("shared ASU handle requires an empty ASU pipeline");
            }
            auto object = storeDict.attr("pop")("asu_shared_client_handle");
            if (!py::isinstance<AsuSharedHandle>(object)) {
                throw std::invalid_argument("expected a native AsuSharedClientHandle");
            }
            handle = object.cast<std::shared_ptr<AsuSharedHandle>>();
            if (storeDict.contains("asu_shared_memory_owner")) {
                auto allocation = storeDict.attr("pop")("asu_shared_memory_owner");
                if (allocation.is_none()) { throw std::invalid_argument("ASU allocation owner is null"); }
                owner = std::shared_ptr<void>(allocation.release().ptr(), [](void* ptr) {
                    py::gil_scoped_acquire acquire;
                    Py_DECREF(static_cast<PyObject*>(ptr));
                });
            }
        } else if (storeDict.contains("asu_shared_memory_owner")) {
            throw std::invalid_argument("shared ASU parameters require a native handle");
        }
        if (sharedAsu_) { throw std::invalid_argument("shared ASU must be the only pipeline Store"); }
        if (storeDict.contains("asu_shared_context")) {
            throw std::invalid_argument("shared ASU context is a private native parameter");
        }
        py::dict healthDict;
        if (storeDict.contains("store_health")) {
            healthDict = py::cast<py::dict>(storeDict["store_health"]);
        }
        auto healthConfig = ParseHealthConfig(healthDict);
        if (name != "Posix" && name != "Mooncake") { healthConfig.passiveEnabled = false; }
        Detail::Dictionary config;
        ThrowIfFailed(ConfigParser::Parse(config, storeDict));
        config.Set("store_health", healthConfig);
        config.Set<StoreV1*>("store_backend", StoreBack());
        if (handle) { config.Set("asu_shared_memory_owner", std::move(owner)); }
        StoreLoader loader{path, "Make" + name + "Store"};
        ThrowIfFailed(loader.LoadLibrary());
        auto store = loader.CreateObject();
        if (!store) { throw std::runtime_error{"failed to create store(" + name + ")"}; }
        const auto status = [&] {
            if (!handle) { return store->Setup(config); }
            sharedAsu_ = handle;
            py::gil_scoped_release release;
            return handle->Setup(path, *store, config);
        }();
        ThrowIfFailed(status);
        loaders_.push_back(std::move(loader));
        stores_.push_back(std::move(store));
        entry_ = stores_.back().get();
        // Posix tracks the health of each backend itself and fails fast when none is healthy,
        // so it does not need a store breaker.
        if (healthConfig.enabled && name != "Posix") {
            const auto storeId =
                "pipeline/" + std::to_string(stores_.size() - 1) + ":" + stores_.back()->Readme();
            auto healthBreakerStore = std::make_shared<HealthBreakerStore>();
            ThrowIfFailed(healthBreakerStore->Setup(stores_.back().get(), storeId, healthConfig));
            ThrowIfFailed(healthBreakerStore->Start());
            healthBreakerStores_.push_back(std::move(healthBreakerStore));
            entry_ = healthBreakerStores_.back().get();
        }
    }
    uintptr_t Self() const { return (uintptr_t)(void*)StoreBack(); }
    pybind11::bytes Lookup(const pybind11::buffer& ids)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        // Read Python buffers and build Python results with the GIL held;
        // native storage waits must not block other Python threads.
        auto res = [&] {
            pybind11::gil_scoped_release release;
            return StoreBack()->Lookup(idArr.data, idArr.num);
        }();
        if (res) {
            auto& v = res.Value();
            return pybind11::bytes(reinterpret_cast<const char*>(v.data()), v.size());
        }
        ThrowError(res.Error());
    }
    ssize_t LookupOnPrefix(const pybind11::buffer& ids)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        auto res = [&] {
            pybind11::gil_scoped_release release;
            return StoreBack()->LookupOnPrefix(idArr.data, idArr.num);
        }();
        if (res) { return res.Value(); }
        ThrowError(res.Error());
    }
    ssize_t LookupOnReverse(const pybind11::buffer& ids)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        auto res = [&] {
            pybind11::gil_scoped_release release;
            return StoreBack()->LookupOnReverse(idArr.data, idArr.num);
        }();
        if (res) { return res.Value(); }
        ThrowError(res.Error());
    }
    void Prefetch(const pybind11::buffer& ids)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        StoreBack()->Prefetch(idArr.data, idArr.num);
    }
    Detail::TaskHandle Load(const pybind11::buffer& ids, const pybind11::buffer& indexes,
                            const pybind11::buffer& addrs, uintptr_t prerequisite_handle = 0,
                            bool distribute_backend_load = false)
    {
        auto desc = MakeTaskDesc(ids, indexes, addrs);
        desc.brief = "Load";
        desc.prerequisiteHandle = prerequisite_handle;
        desc.distributeBackendLoad = distribute_backend_load;
        auto res = StoreBack()->Load(std::move(desc));
        if (res) { return res.Value(); }
        ThrowError(res.Error());
    }
    Detail::TaskHandle Dump(const pybind11::buffer& ids, const pybind11::buffer& indexes,
                            const pybind11::buffer& addrs, uintptr_t prerequisite_handle = 0)
    {
        auto desc = MakeTaskDesc(ids, indexes, addrs);
        desc.brief = "Dump";
        desc.prerequisiteHandle = prerequisite_handle;
        auto res = StoreBack()->Dump(desc);
        if (res) { return res.Value(); }
        if (res.Error() == Status::StoreUnhealthy()) { return UNHEALTHY_DUMP_TASK; }
        ThrowError(res.Error());
    }
    bool Check(Detail::TaskHandle taskId)
    {
        if (taskId == UNHEALTHY_DUMP_TASK) { return true; }
        auto res = StoreBack()->Check(taskId);
        if (res) { return res.Value(); }
        ThrowError(res.Error());
    }
    void Wait(Detail::TaskHandle taskId)
    {
        if (taskId == UNHEALTHY_DUMP_TASK) { ThrowError(Status::StoreUnhealthy()); }
        auto status = Status::OK();
        {
            pybind11::gil_scoped_release release;
            status = StoreBack()->Wait(taskId);
        }
        ThrowIfFailed(status);
    }
};

}  // namespace UC::PipelineStore

PYBIND11_MODULE(ucmpipelinestore, m)
{
    using namespace UC::PipelineStore;
    m.attr("project") = UCM_PROJECT_NAME;
    m.attr("version") = UCM_PROJECT_VERSION;
    m.attr("commit_id") = UCM_COMMIT_ID;
    m.attr("build_type") = UCM_BUILD_TYPE;
    auto errors = py::module_::import("ucm.store.pipeline.errors");
    py::register_exception<StoreNotFoundError>(m, "StoreNotFoundError",
                                               errors.attr("StoreNotFoundError").ptr());
    py::register_exception<StoreUnhealthyError>(m, "StoreUnhealthyError",
                                                errors.attr("StoreUnhealthyError").ptr());
    auto s = py::class_<PipelineStore, std::unique_ptr<PipelineStore>>(m, "PipelineStore");
    s.def(py::init<>());
    s.def("Stack", &PipelineStore::Stack);
    s.def("Self", &PipelineStore::Self);
    s.def("Lookup", &PipelineStore::Lookup, py::arg("ids").noconvert());
    s.def("LookupOnPrefix", &PipelineStore::LookupOnPrefix, py::arg("ids").noconvert());
    s.def("LookupOnReverse", &PipelineStore::LookupOnReverse, py::arg("ids").noconvert());
    s.def("Prefetch", &PipelineStore::Prefetch, py::arg("ids").noconvert());
    s.def("Load", &PipelineStore::Load, py::arg("ids").noconvert(), py::arg("indexes").noconvert(),
          py::arg("addrs").noconvert(), py::arg("prerequisite_handle") = 0,
          py::arg("distribute_backend_load") = false);
    s.def("Dump", &PipelineStore::Dump, py::arg("ids").noconvert(), py::arg("indexes").noconvert(),
          py::arg("addrs").noconvert(), py::arg("prerequisite_handle") = 0);
    s.def("Check", &PipelineStore::Check);
    s.def("Wait", &PipelineStore::Wait);
    py::class_<AsuSharedHandle, std::shared_ptr<AsuSharedHandle>>(m, "AsuSharedClientHandle")
        .def("close", [](AsuSharedHandle& handle) {
            py::gil_scoped_release release;
            return handle.Close();
        });
    m.def("create_asu_shared_client_handle", [] { return std::make_shared<AsuSharedHandle>(); });

}
