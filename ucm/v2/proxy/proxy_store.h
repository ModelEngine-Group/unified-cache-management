/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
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

#include <dlfcn.h>
#include <memory>
#include <string>
#include <unistd.h>
#include "status/status.h"
#include "store.h"

namespace UC::Proxy {

using UC::Store::Store;

/**
 * @brief Owning handle of one Store instance, layer-agnostic.
 *
 * The pipeline holds its layers as handles so the assembly logic stays
 * independent of where an instance came from.
 */
class StoreHandle {
public:
    virtual ~StoreHandle() = default;

    /** The held instance; never null once the handle was created. */
    virtual Store* Get() const = 0;
};

/**
 * @brief StoreHandle over one plugin instance: dlopen of the built-in
 *        plugin, the UCCreateStore/UCDestroyStore C ABI on top, and
 *        dlclose on death.
 *
 * @note The instance is created but not set up: Setup belongs to the
 *       pipeline assembler. An instance that was never set up may
 *       still be destroyed.
 */
class PluginStoreHandle final : public StoreHandle {
public:
    /**
     * @brief Opens the built-in plugin registered under `name`: the file
     *        `libucm_store_<name>.so` next to the ucm_proxy module.
     *
     * @param name Layer name; looked up exactly -- the pipeline spec
     *             normalizes its names before they reach here.
     * @return The handle; NotFound for an unknown store or a plugin
     *         without the factory, OsApiError for module or dlopen
     *         failures, OutOfMemory when creation yields null.
     */
    static Expected<std::unique_ptr<PluginStoreHandle>> Open(const std::string& name)
    {
        const std::string& dir = ModuleDir();
        if (dir.empty()) {
            const char* reason = ::dlerror();
            return Status::OsApiError("store '{}': cannot locate the ucm_proxy module: {}", name,
                                      reason == nullptr ? "unknown error" : reason);
        }
        /* The glued prefix keeps even a '/'-containing name inside the module's directory. */
        const std::string path = dir + "/libucm_store_" + name + ".so";
        if (::access(path.c_str(), F_OK) != 0) {
            return Status::NotFound("store '{}': not a built-in store: no plugin at '{}'", name,
                                    path);
        }

        void* dl = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (dl == nullptr) {
            const char* reason = ::dlerror();
            return Status::OsApiError("store '{}': dlopen('{}') failed: {}", name, path,
                                      reason == nullptr ? "unknown error" : reason);
        }
        auto* create = reinterpret_cast<CreateFn*>(::dlsym(dl, "UCCreateStore"));
        auto* destroy = reinterpret_cast<DestroyFn*>(::dlsym(dl, "UCDestroyStore"));
        if (create == nullptr || destroy == nullptr) {
            const char* reason = ::dlerror();
            ::dlclose(dl);
            return Status::NotFound("store '{}': plugin '{}' lacks the store factory: {}", name,
                                    path, reason == nullptr ? "symbol not found" : reason);
        }
        Store* store = create();
        if (store == nullptr) {
            ::dlclose(dl);
            return Status::OutOfMemory("store '{}': UCCreateStore returned null", name);
        }

        std::unique_ptr<PluginStoreHandle> handle{new PluginStoreHandle()};
        handle->dl_ = dl;
        handle->store_ = store;
        handle->destroy_ = destroy;
        return handle;
    }

    ~PluginStoreHandle() override
    {
        if (destroy_ != nullptr && store_ != nullptr) { destroy_(store_); }
        if (dl_ != nullptr) { ::dlclose(dl_); }
    }

    PluginStoreHandle(const PluginStoreHandle&) = delete;
    PluginStoreHandle& operator=(const PluginStoreHandle&) = delete;

    Store* Get() const override { return store_; }

private:
    PluginStoreHandle() = default;

    using CreateFn = Store*();
    using DestroyFn = void(Store*);

    /** Directory of the object containing this code; "" on lookup
     *  failure. Cached -- the object cannot move while loaded. */
    static const std::string& ModuleDir()
    {
        static const std::string dir = []() -> std::string {
            Dl_info info{};
            if (::dladdr(reinterpret_cast<void*>(&Open), &info) == 0 || info.dli_fname == nullptr) {
                return std::string();
            }
            std::string path = info.dli_fname;
            const std::string::size_type slash = path.find_last_of('/');
            if (slash == std::string::npos) { return "."; }
            if (slash == 0) { return "/"; }
            path.resize(slash);
            return path;
        }();
        return dir;
    }

    void* dl_{nullptr};
    Store* store_{nullptr};
    DestroyFn* destroy_{nullptr};
};

}  // namespace UC::Proxy
