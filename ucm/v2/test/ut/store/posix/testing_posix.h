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

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "posix_config.h"
#include "posix_layout.h"
#include "posix_router.h"

namespace UC::Store {

/* Alignment and size of the O_DIRECT write used to probe a directory. */
constexpr std::size_t kProbeAlignment = 4096;
constexpr std::size_t kProbeBlock = 4096;

/* The capability is measured, not assumed: tmpfs gained O_DIRECT only in
 * recent kernels, overlayfs depends on its upper layer, CI containers
 * differ. */
enum class DirectSupport {
    kSupported,    ///< writable and O_DIRECT writes succeed
    kUnsupported,  ///< writable, but O_DIRECT fails: usable as a negative case
    kUnusable,     ///< not writable: no verdict
};

inline DirectSupport ProbeDirectSupport(const std::string& directory)
{
    if (directory.empty()) { return DirectSupport::kUnusable; }
    std::string pattern = directory + "/ucm_dio_probe_XXXXXX";
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    char* const created = ::mkdtemp(buffer.data());
    if (created == nullptr) { return DirectSupport::kUnusable; }
    const std::string probe = std::string(created) + "/probe";
    DirectSupport support = DirectSupport::kUnusable;
    void* block = nullptr;
    do {
        if (::posix_memalign(&block, kProbeAlignment, kProbeBlock) != 0) { break; }
        const std::int32_t plain = ::open(probe.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (plain < 0) { break; }  // not even buffered-writable: no verdict on DIO
        ::close(plain);
        support = DirectSupport::kUnsupported;
        const std::int32_t direct = ::open(probe.c_str(), O_WRONLY | O_DIRECT);
        if (direct < 0) { break; }
        support = (::write(direct, block, kProbeBlock) == static_cast<ssize_t>(kProbeBlock))
                      ? DirectSupport::kSupported
                      : DirectSupport::kUnsupported;
        ::close(direct);
    } while (false);
    ::free(block);
    ::unlink(probe.c_str());
    ::rmdir(created);
    return support;
}

/**
 * @brief Returns a directory on a filesystem that supports O_DIRECT, or an
 *        empty string when none of the candidates qualifies.
 */
inline const std::string& OdirectBase()
{
    static const std::string base = [] {
        const std::string candidates[] = {::testing::TempDir(), "/var/tmp", "/dev/shm", "."};
        for (const std::string& candidate : candidates) {
            if (ProbeDirectSupport(candidate) == DirectSupport::kSupported) { return candidate; }
        }
        return std::string();
    }();
    return base;
}

/**
 * @brief Returns a writable directory whose filesystem rejects O_DIRECT, or
 *        an empty string when none of the candidates qualifies.
 */
inline const std::string& NonDirectBase()
{
    static const std::string base = [] {
        const std::string candidates[] = {"/dev/shm", ::testing::TempDir(), "/var/tmp"};
        for (const std::string& candidate : candidates) {
            if (ProbeDirectSupport(candidate) == DirectSupport::kUnsupported) { return candidate; }
        }
        return std::string();
    }();
    return base;
}

/**
 * @brief Skips the calling test (from a fixture's SetUp()) when no
 *        O_DIRECT-capable directory exists.
 */
inline void RequireDirectRoot()
{
    if (OdirectBase().empty()) {
        GTEST_SKIP() << "no O_DIRECT-capable directory found for the posix store tests";
    }
}

/**
 * @brief Temporary directory on an O_DIRECT-capable filesystem.
 *
 * @note Falls back to the plain test tempdir when no capable directory
 *       exists; the suite is expected to skip through RequireDirectRoot().
 */
class OdirectTempRoot {
public:
    OdirectTempRoot()
    {
        const std::string& base = OdirectBase();
        const std::string& parent = base.empty() ? ::testing::TempDir() : base;
        std::string pattern = parent + "/ucm_posix_test_XXXXXX";
        std::vector<char> buffer(pattern.begin(), pattern.end());
        buffer.push_back('\0');
        char* const created = ::mkdtemp(buffer.data());
        path_ = (created != nullptr) ? created : ::testing::TempDir();
    }
    ~OdirectTempRoot() { RemoveTree(path_); }
    OdirectTempRoot(const OdirectTempRoot&) = delete;
    OdirectTempRoot& operator=(const OdirectTempRoot&) = delete;
    const std::string& Path() const { return path_; }

private:
    static void RemoveTree(const std::string& path)
    {
        ::DIR* dir = ::opendir(path.c_str());
        if (dir == nullptr) { return; }
        while (const ::dirent* entry = ::readdir(dir)) {
            const std::string name = entry->d_name;
            if (name == "." || name == "..") { continue; }
            const std::string child = path + "/" + name;
            if (entry->d_type == DT_DIR) {
                RemoveTree(child);
            } else {
                ::unlink(child.c_str());
            }
        }
        ::closedir(dir);
        ::rmdir(path.c_str());
    }

    std::string path_;
};

/**
 * @brief Assembly configuration for a router in tests: a one-hex-character
 *        shard geometry with split suffix mode off.
 *
 * @param roots    Router roots: the first is the storage, the rest alias it.
 * @param ioDirect false opens every block's file buffered, without
 *                 O_DIRECT.
 */
inline PosixConfig RouterConfigOf(const std::vector<std::string>& roots, bool ioDirect = true)
{
    PosixConfig cfg;
    cfg.rootPaths = roots;
    cfg.shardBytes = 1;
    cfg.suffixMode = false;
    cfg.ioDirect = ioDirect;
    return cfg;
}

/* The layout geometry every test router picks (see RouterConfigOf): a
 * one-hex-character shard split with suffix mode off. */
inline const PosixLayout& LayoutOf()
{
    static const PosixLayout layout = [] {
        PosixLayout composed;
        composed.Setup(1, false);
        return composed;
    }();
    return layout;
}

/* The path of a block's file under the given root, laid out the way the
 * test pools lay blocks out -- the tests' own window into the storage. */
inline std::string LayoutPathOf(const std::string& root, const BlockId& key, bool active)
{
    return LayoutOf().PathOf(key, active, root);
}

/* The path of a shard directory under the given root, the same way. */
inline std::string LayoutShardPathOf(const std::string& root, std::size_t shard, bool active)
{
    return LayoutOf().ShardPathOf(shard, active, root);
}

/**
 * @brief An ops seam whose every op parks until opened: the stand-in for
 *        a root whose metadata calls stopped returning.
 *
 * @note A machine bound to this gate joins its lanes in teardown, so a
 *       test releases them with Open before destroying the machine --
 *       otherwise the join waits on a root that never returns.
 */
class OpsGate {
public:
    PosixRouter::Ops Ops()
    {
        PosixRouter::Ops ops;
        ops.exists = [this](const BlockId&) { return Park(); };
        ops.touch = [this](const BlockId&) {
            Park();
            return;
        };
        ops.stabilize = [this](const BlockId&) {
            Park();
            return;
        };
        ops.remove = [this](const BlockId&, bool) {
            Park();
            return;
        };
        return ops;
    }

    /* Opens the gate: everything passes from here on. */
    void Open()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            open_ = true;
        }
        cv_.notify_all();
    }

    /* A no-show fails the test instead of hanging it. */
    void AwaitHeld(std::size_t count, std::size_t capMillis = 2000)
    {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(capMillis);
        while (ReadHeld() < count) {
            if (std::chrono::steady_clock::now() > limit) {
                ADD_FAILURE() << count << " ops never reached the gate";
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    /* A no-show fails the test instead of hanging it. */
    void AwaitPassed(std::size_t count, std::size_t capMillis = 2000)
    {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(capMillis);
        while (ReadPassed() < count) {
            if (std::chrono::steady_clock::now() > limit) {
                ADD_FAILURE() << count << " ops never ran out of the gate";
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

private:
    bool Park()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        ++held_;
        cv_.wait(lock, [&] { return open_; });
        ++passed_;
        return true;
    }

    std::size_t ReadHeld()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return held_;
    }

    std::size_t ReadPassed()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return passed_;
    }

    std::mutex mutex_;
    std::condition_variable cv_;  // parks the ops until open_
    std::size_t held_{0};         // under mutex_: the ops that entered
    std::size_t passed_{0};       // under mutex_: the ops that returned
    bool open_{false};            // under mutex_
};

}  // namespace UC::Store
