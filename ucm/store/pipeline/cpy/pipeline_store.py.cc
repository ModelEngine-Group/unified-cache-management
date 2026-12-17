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
#include <iterator>
#include <list>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include "config_parser.h"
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

    struct StoreLayer {
        std::string id;
        StoreV1* store{nullptr};
    };

    std::list<StoreLoader> loaders_;
    std::list<std::shared_ptr<StoreV1>> stores_;
    std::list<std::shared_ptr<HealthBreakerStore>> healthBreakerStores_;
    std::vector<StoreLayer> layers_;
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
        layers_.clear();
        for (auto& healthBreakerStore : healthBreakerStores_) { healthBreakerStore->Stop(); }
        healthBreakerStores_.clear();
        while (!stores_.empty()) { stores_.pop_back(); }
    }
    void Stack(const std::string& name, const std::string& path, const py::dict& dict)
    {
        py::dict storeDict(dict);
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
        StoreLoader loader{path, "Make" + name + "Store"};
        ThrowIfFailed(loader.LoadLibrary());
        auto store = loader.CreateObject();
        if (!store) { throw std::runtime_error{"failed to create store(" + name + ")"}; }
        ThrowIfFailed(store->Setup(config));
        loaders_.push_back(std::move(loader));
        stores_.push_back(std::move(store));
        entry_ = stores_.back().get();
        const auto storeId =
            "pipeline/" + std::to_string(stores_.size() - 1) + ":" + stores_.back()->Readme();
        // Posix tracks the health of each backend itself and fails fast when none is healthy,
        // so it does not need a store breaker.
        if (healthConfig.enabled && name != "Posix") {
            auto healthBreakerStore = std::make_shared<HealthBreakerStore>();
            ThrowIfFailed(healthBreakerStore->Setup(stores_.back().get(), storeId, healthConfig));
            ThrowIfFailed(healthBreakerStore->Start());
            healthBreakerStores_.push_back(std::move(healthBreakerStore));
            entry_ = healthBreakerStores_.back().get();
        }
        layers_.push_back({storeId, entry_});
    }
    std::vector<std::string> GetUnhealthyLayers() const
    {
        std::vector<std::string> unhealthy;
        for (const auto& layer : layers_) {
            if (!layer.store->IsHealthy()) { unhealthy.push_back(layer.id); }
        }
        return unhealthy;
    }
    void SetBypassedLayers(const std::vector<std::string>& layerIds)
    {
        std::unordered_set<std::string> bypassed(layerIds.begin(), layerIds.end());
        for (const auto& layer : layers_) {
            layer.store->SetLookupEnabled(bypassed.count(layer.id) == 0);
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
    bool SupportsStagedDump() const
    {
        if (IsCacheOnly()) { return true; }
        if (stores_.empty() || stores_.size() > 3 ||
            stores_.front()->Readme() != "PosixStore" ||
            !stores_.front()->SupportsStagedDump()) {
            return false;
        }
        if (stores_.size() == 1) { return true; }
        return stores_.back()->Readme() == "CacheStore" &&
               (stores_.size() == 2 || std::next(stores_.begin())->get()->Readme() == "Compressor");
    }
    py::tuple DumpStaged(const pybind11::buffer& ids, const pybind11::buffer& indexes,
                         const pybind11::buffer& addrs, uintptr_t prerequisite, uint64_t generation)
    {
        if (!SupportsStagedDump() || generation == 0) { ThrowError(Status::Unsupported()); }
        auto desc = MakeTaskDesc(ids, indexes, addrs);
        desc.brief = "Staged dump";
        desc.prerequisiteHandle = prerequisite;
        for (auto& shard : desc) { shard.generation = generation; }
        std::shared_ptr<Detail::DumpTicket> ticket;
        if (stores_.back()->Readme() == "CacheStore") {
            ticket = std::make_shared<Detail::DumpTicket>();
            desc.dumpTicket = ticket;
        }
        auto res = StoreBack()->Dump(std::move(desc));
        if (!res) { ThrowError(res.Error()); }
        return py::make_tuple(res.Value(), ticket);
    }
    bool FinishStagedFiles(const pybind11::buffer& ids, uint64_t generation, bool commit)
    {
        if (!SupportsStagedDump()) { ThrowError(Status::Unsupported()); }
        if (IsCacheOnly()) { return true; }
        BufferArrayView<Detail::BlockId> keys{ids};
        pybind11::gil_scoped_release release;
        bool success = true;
        for (size_t i = 0; i < keys.num; ++i) {
            const auto status = stores_.front()->FinishStagedDump(*keys[i], generation, commit);
            if (status.Failure()) { success = false; }
        }
        return success;
    }
    void QuarantineBlocks(const pybind11::buffer& ids, uint64_t epoch)
    {
        if (stores_.empty() || stores_.front()->Readme() != "PosixStore") {
            ThrowError(Status::Unsupported());
        }
        BufferArrayView<Detail::BlockId> keys{ids};
        pybind11::gil_scoped_release release;
        for (size_t i = 0; i < keys.num; ++i) {
            ThrowIfFailed(stores_.front()->QuarantineBlock(*keys[i], epoch));
        }
    }

private:
    bool IsCacheOnly() const
    {
        return stores_.size() == 1 && stores_.front()->Readme() == "CacheStore";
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
    py::class_<UC::Detail::DumpTicket, std::shared_ptr<UC::Detail::DumpTicket>>(m, "DumpTicket")
        .def("result", &UC::Detail::DumpTicket::Result)
        .def("wait", &UC::Detail::DumpTicket::Wait, py::call_guard<py::gil_scoped_release>())
        .def("finish", [](UC::Detail::DumpTicket& ticket, bool commit) {
            if (ticket.Result() == 1 && ticket.release) {
                ticket.release(commit);
                ticket.release = {};
            }
        });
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
    s.def("SupportsStagedDump", &PipelineStore::SupportsStagedDump);
    s.def("DumpStaged", &PipelineStore::DumpStaged);
    s.def("FinishStagedFiles", &PipelineStore::FinishStagedFiles);
    s.def("QuarantineBlocks", &PipelineStore::QuarantineBlocks);
    s.def("GetUnhealthyLayers", &PipelineStore::GetUnhealthyLayers);
    s.def("SetBypassedLayers", &PipelineStore::SetBypassedLayers);
}
