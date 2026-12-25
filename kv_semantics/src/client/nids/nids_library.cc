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
#include "nids_library.h"
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <utility>
#include <vector>
#include "logger.h"

namespace kv {
namespace nids {

namespace {

constexpr const char* kDefaultLibraryName = "librdma.so";
constexpr const char* kLibraryEnvVar = "UCM_NIDS_LIBRARY_PATH";

// Server CQE errors keep their raw values inside [-0x107FF, -0x10000].
constexpr std::int32_t kServerCqeLow = -0x107FF;
constexpr std::int32_t kServerCqeHigh = -0x10000;

template <typename T>
bool ResolveSymbol(void* handle, const char* name, T& target)
{
    ::dlerror();
    void* symbol = ::dlsym(handle, name);
    if (symbol == nullptr) { return false; }
    if (::dlerror() != nullptr) { return false; }
    target = reinterpret_cast<T>(symbol);
    return true;
}

void AppendCandidate(std::vector<std::string>& candidates, const std::string& candidate)
{
    if (candidate.empty()) { return; }
    for (const auto& existing : candidates) {
        if (existing == candidate) { return; }
    }
    candidates.emplace_back(candidate);
}

std::string JoinCandidates(const std::vector<std::string>& candidates)
{
    std::string joined;
    for (const auto& candidate : candidates) {
        if (!joined.empty()) { joined += ", "; }
        joined += candidate;
    }
    return joined;
}

const char* EntryStatusName(std::uint8_t status)
{
    switch (status) {
        case 0: return "success";
        case 1: return "retry advised";
        case 2: return "no retry advised";
        case 3: return "key not found";
        case 4: return "data not exist";
        case 5: return "value block not integrity";
        default: return "unknown";
    }
}

}  // namespace

StatusCode MapNidsError(std::int32_t code)
{
    switch (code) {
        case NIDS_KV_SUCCESS: return StatusCode::OK;
        case NIDS_KV_ERR_INVALID_PARAM: return StatusCode::INVALID_ARGUMENT;
        case NIDS_KV_ERR_NOT_INITIALIZED: return StatusCode::NOT_INITIALIZED;
        case NIDS_KV_ERR_STRIPE_FULL: return StatusCode::RESOURCE_BUSY;
        case NIDS_KV_ERR_MEMCPY_FAILED: return StatusCode::IO_ERROR;
        case NIDS_KV_ERR_INTERNAL: return StatusCode::INTERNAL_ERROR;
        case NIDS_KV_ERR_TASK_NOT_FOUND: return StatusCode::TASK_NOT_FOUND;
        case NIDS_KV_ERR_WAIT_TIMEOUT: return StatusCode::TIMEOUT;
        case NIDS_KV_ERR_FLOW_CONTROL_TIMEOUT: return StatusCode::TIMEOUT;
        case NIDS_KV_ERR_PARTIAL_FAILURE: return StatusCode::PARTIAL_FAILED;
        case NIDS_KV_ERR_RETRY_EXHAUSTED: return StatusCode::IO_ERROR;
        case NIDS_KV_ERR_TASK_IN_USE: return StatusCode::RESOURCE_BUSY;
        case NIDS_KV_ERR_FLOW_CONTROL_LIMIT_EXCEEDED: return StatusCode::RESOURCE_BUSY;
        case NIDS_KV_ERR_BUFFER_TOO_SMALL: return StatusCode::INTERNAL_ERROR;
        default:
            if (code <= kServerCqeHigh && code >= kServerCqeLow) { return StatusCode::IO_ERROR; }
            return StatusCode::INTERNAL_ERROR;
    }
}

StatusCode MapEntryStatus(std::uint8_t status)
{
    switch (status) {
        case 0: return StatusCode::OK;
        case 1: return StatusCode::ENTRY_RETRY_ADVISED;
        case 2: return StatusCode::ENTRY_NO_RETRY_ADVISED;
        case 3: return StatusCode::ENTRY_KEY_NOT_FOUND;
        case 4: return StatusCode::ENTRY_DATA_NOT_EXIST;
        default: return StatusCode::IO_ERROR;
    }
}

Status MakeEntryStatus(const NidsApi& api, std::uint8_t status)
{
    (void)api;
    auto code = MapEntryStatus(status);
    if (code == StatusCode::OK) { return Status::OK(); }
    return Status::Error(code, std::string("nids entry status=") + std::to_string(status) + " (" +
                                   EntryStatusName(status) + ")");
}

NidsContext& NidsContext::Instance()
{
    static NidsContext context;
    return context;
}

std::string NidsContext::loadedPath() const
{
    std::lock_guard<std::mutex> lock{mutex_};
    return loadedPath_;
}

bool NidsContext::active() const
{
    std::lock_guard<std::mutex> lock{mutex_};
    return refCount_ > 0;
}

std::uint64_t NidsContext::NextTaskId()
{
    // Task ids are caller owned in the ABI; 0 stays reserved as an invalid id.
    auto taskId = nextTaskId_.fetch_add(1, std::memory_order_relaxed);
    while (taskId == 0) { taskId = nextTaskId_.fetch_add(1, std::memory_order_relaxed); }
    return taskId;
}

std::string NidsContext::ErrorString(std::int32_t code) const
{
    const auto fallback = "nids error code=" + std::to_string(code);
    if (api_.errorString == nullptr) { return fallback; }
    const char* text = api_.errorString(code);
    if (text == nullptr) { return fallback; }
    return std::string{text};
}

Status NidsContext::EnsureLoaded(const std::string& libraryPath, std::string& error)
{
    if (handle_ != nullptr) { return Status::OK(); }

    std::vector<std::string> candidates;
    AppendCandidate(candidates, libraryPath);
    const char* envPath = std::getenv(kLibraryEnvVar);
    if (envPath != nullptr) { AppendCandidate(candidates, std::string{envPath}); }
    AppendCandidate(candidates, kDefaultLibraryName);

    for (const auto& candidate : candidates) {
        handle_ = ::dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle_ != nullptr) {
            loadedPath_ = candidate;
            break;
        }
        const char* reason = ::dlerror();
        error = candidate + ": " + (reason == nullptr ? "unknown dlopen failure" : reason);
    }
    if (handle_ == nullptr) {
        return Status::Error(StatusCode::NOT_FOUND, "failed to load NIDS library, tried [" +
                                                        JoinCandidates(candidates) +
                                                        "], last error: " + error);
    }

    std::string missing;
    const auto track = [&missing](bool resolved, const char* name) {
        if (resolved) { return; }
        if (!missing.empty()) { missing += ", "; }
        missing += name;
    };
    track(ResolveSymbol(handle_, "nids_kv_abi_version", api_.abiVersion), "nids_kv_abi_version");
    track(ResolveSymbol(handle_, "nids_kv_error_string", api_.errorString), "nids_kv_error_string");
    track(ResolveSymbol(handle_, "nids_kv_init", api_.init), "nids_kv_init");
    track(ResolveSymbol(handle_, "nids_kv_register_regions", api_.registerRegions),
          "nids_kv_register_regions");
    track(ResolveSymbol(handle_, "nids_kv_put_batch", api_.putBatch), "nids_kv_put_batch");
    track(ResolveSymbol(handle_, "nids_kv_get_batch", api_.getBatch), "nids_kv_get_batch");
    track(ResolveSymbol(handle_, "nids_kv_wait", api_.wait), "nids_kv_wait");
    track(ResolveSymbol(handle_, "nids_kv_exist", api_.exist), "nids_kv_exist");
    track(ResolveSymbol(handle_, "nids_kv_delete", api_.remove), "nids_kv_delete");
    track(ResolveSymbol(handle_, "nids_kv_destroy", api_.destroy), "nids_kv_destroy");
    // Required: without the non-blocking completion probe, Check() can never report
    // completion and callers that poll it (vLLM dumps) would stall silently.
    track(ResolveSymbol(handle_, "nids_kv_check", api_.check), "nids_kv_check");
    // Optional helpers: present in the reference ABI, not required to operate.
    (void)ResolveSymbol(handle_, "nids_kv_get_batch_integrity", api_.getBatchIntegrity);
    (void)ResolveSymbol(handle_, "nids_kv_exist_prefix", api_.existPrefix);
    (void)ResolveSymbol(handle_, "nids_kv_get_cache_addrs", api_.getCacheAddrs);
    (void)ResolveSymbol(handle_, "nids_kv_qp_count", api_.qpCount);

    if (!missing.empty()) {
        const auto detail = loadedPath_ + " is missing required symbol(s): " + missing;
        ::dlclose(handle_);
        handle_ = nullptr;
        api_ = NidsApi{};
        loadedPath_.clear();
        return Status::Error(StatusCode::UNSUPPORTED, detail);
    }

    const std::uint32_t version = api_.abiVersion();
    if (version != NID_KV_ABI_VERSION) {
        const auto detail = loadedPath_ + " reports ABI version " + std::to_string(version) +
                            ", expected " + std::to_string(NID_KV_ABI_VERSION);
        ::dlclose(handle_);
        handle_ = nullptr;
        api_ = NidsApi{};
        loadedPath_.clear();
        return Status::Error(StatusCode::UNSUPPORTED, detail);
    }

    KV_INFO("Loaded NIDS library {} (ABI version {})", loadedPath_, version);
    return Status::OK();
}

Status NidsContext::Acquire(const std::string& libraryPath, const NidsKvInitConfig& initConfig,
                            const std::string& configKey)
{
    std::lock_guard<std::mutex> lock{mutex_};
    std::string loadError;
    if (handle_ != nullptr && !libraryPath.empty() && libraryPath != loadedPath_) {
        KV_WARN("NIDS library already loaded from {}; ignoring requested path {}", loadedPath_,
                libraryPath);
    }
    auto status = EnsureLoaded(libraryPath, loadError);
    if (!status.ok()) { return status; }

    // Re-read the version on every acquire: the library on disk may be swapped
    // between runs of a long-lived process.
    const auto version = api_.abiVersion();
    if (version != NID_KV_ABI_VERSION) {
        return Status::Error(StatusCode::UNSUPPORTED, loadedPath_ + " reports ABI version " +
                                                          std::to_string(version) + ", expected " +
                                                          std::to_string(NID_KV_ABI_VERSION));
    }

    if (refCount_ > 0) {
        if (configKey != configKey_) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "NIDS context is already initialized with a different configuration (active: " +
                    configKey_ + "); librdma exposes a single process-wide context, so give each " +
                    "role its own process or share one configuration");
        }
        ++refCount_;
        return Status::OK();
    }

    const auto code = api_.init(&initConfig);
    if (code != NIDS_KV_SUCCESS) {
        return Status::Error(MapNidsError(code),
                             "nids_kv_init failed: " + ErrorString(code) +
                                 ", main_config_path=" + std::string{initConfig.main_config_path});
    }
    configKey_ = configKey;
    refCount_ = 1;
    return Status::OK();
}

Status NidsContext::Release()
{
    std::lock_guard<std::mutex> lock{mutex_};
    if (refCount_ == 0) { return Status::OK(); }
    --refCount_;
    if (refCount_ > 0) { return Status::OK(); }

    configKey_.clear();
    const auto code = api_.destroy();
    if (code != NIDS_KV_SUCCESS) {
        return Status::Error(MapNidsError(code), "nids_kv_destroy failed: " + ErrorString(code));
    }
    return Status::OK();
}

}  // namespace nids
}  // namespace kv
