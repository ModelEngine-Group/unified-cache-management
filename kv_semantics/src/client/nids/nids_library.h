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
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include "kv_types.h"
#include "nids_kv_abi.h"

namespace kv {
namespace nids {

// Function table resolved from librdma.so. Optional entries stay null when the
// library does not export them; the NIDS client only requires the core set.
struct NidsApi {
    decltype(&::nids_kv_abi_version) abiVersion{nullptr};
    decltype(&::nids_kv_error_string) errorString{nullptr};
    decltype(&::nids_kv_init) init{nullptr};
    decltype(&::nids_kv_register_regions) registerRegions{nullptr};
    decltype(&::nids_kv_put_batch) putBatch{nullptr};
    decltype(&::nids_kv_get_batch) getBatch{nullptr};
    // Optional strong-consistency get; null when the library does not export it.
    decltype(&::nids_kv_get_batch) getBatchIntegrity{nullptr};
    // Optional completion probe; absent libraries only report completion via wait.
    decltype(&::nids_kv_check) check{nullptr};
    decltype(&::nids_kv_wait) wait{nullptr};
    decltype(&::nids_kv_exist) exist{nullptr};
    decltype(&::nids_kv_exist_prefix) existPrefix{nullptr};
    decltype(&::nids_kv_delete) remove{nullptr};
    decltype(&::nids_kv_get_cache_addrs) getCacheAddrs{nullptr};
    decltype(&::nids_kv_destroy) destroy{nullptr};
    decltype(&::nids_kv_qp_count) qpCount{nullptr};
};

// Owns the process-wide librdma handle and its single global context. The ABI
// exposes no context handle, so every KvClientNidsImpl in a process shares one
// initialized context; the last released client destroys it.
class NidsContext {
public:
    static NidsContext& Instance();

    // Loads librdma.so on first use and initializes the global context for the
    // first active client. Later clients join when configKey matches.
    Status Acquire(const std::string& libraryPath, const NidsKvInitConfig& initConfig,
                   const std::string& configKey);
    // Drops one client reference; the last one destroys the global context.
    Status Release();

    // Returns whether a context is currently initialized.
    bool active() const;
    // Returns the resolved function table; only valid after a successful Acquire.
    const NidsApi& api() const { return api_; }
    // Allocates a process-wide task id. The ABI uses caller supplied ids.
    std::uint64_t NextTaskId();
    // Decodes a NIDS_KV_ERR_* or server error code into text.
    std::string ErrorString(std::int32_t code) const;
    // Returns the path used to load the library, or an empty string.
    std::string loadedPath() const;

private:
    NidsContext() = default;
    ~NidsContext() = default;
    NidsContext(const NidsContext&) = delete;
    NidsContext& operator=(const NidsContext&) = delete;

    Status EnsureLoaded(const std::string& libraryPath, std::string& error);

    mutable std::mutex mutex_;
    void* handle_{nullptr};
    NidsApi api_{};
    std::string loadedPath_;
    std::string configKey_;
    std::uint32_t refCount_{0};
    std::atomic<std::uint64_t> nextTaskId_{1};
};

// Maps a NIDS_KV_ERR_* code onto the client status space.
StatusCode MapNidsError(std::int32_t code);
// Maps one 4 bit entry protocol status onto the client status space.
StatusCode MapEntryStatus(std::uint8_t status);
// Maps one entry protocol status and keeps the raw value in the message.
Status MakeEntryStatus(const NidsApi& api, std::uint8_t status);

}  // namespace nids
}  // namespace kv
