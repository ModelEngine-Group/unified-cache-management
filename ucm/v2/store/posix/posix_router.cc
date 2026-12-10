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
#include "posix_router.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/stat.h>
#include <random>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include "fmt/format.h"
#include "posix_metrics.h"

namespace UC::Store {

namespace {

std::int64_t SteadyNanos()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::int64_t SystemNanos()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

/* 128 bits of mixed entropy: concurrent setups of distinct processes must
 * not collide. */
std::string ProbeName()
{
    std::random_device device;
    const std::uint64_t low = ((static_cast<std::uint64_t>(device()) << 32) | device()) ^
                              static_cast<std::uint64_t>(::getpid()) ^
                              static_cast<std::uint64_t>(SteadyNanos());
    const std::uint64_t high = ((static_cast<std::uint64_t>(device()) << 32) | device()) ^
                               static_cast<std::uint64_t>(SystemNanos());
    return fmt::format(".ucm-probe-{:016x}{:016x}", high, low);
}

/* O_DIRECT demands alignment of buffer, offset and length: chunked writes
 * keep the alignment across short writes. */
constexpr std::size_t kProbeAlignment = 4096;
constexpr std::size_t kProbeChunk = 4096;
constexpr std::size_t kProbeBytes = 16384;
constexpr std::int64_t kGonePollMillis = 100;
#if defined(SYS_statx)
constexpr std::int64_t kGoneDeadlineMillis = 2000;
#else
/* plain stat may serve the client's cached attributes for up to acregmin
 * (3s by default): the deadline must outlive the cache */
constexpr std::int64_t kGoneDeadlineMillis = 5000;
#endif
constexpr int32_t kNameAttempts = 3;

struct FreeDeleter {
    void operator()(void* block) const noexcept { ::free(block); }
};
using AlignedPayload = std::unique_ptr<char[], FreeDeleter>;

std::uint64_t MixBits(std::uint64_t value)
{
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

/* Unpredictable content: with the random name, a foreign storage cannot pass
 * the read-back by coincidence. */
AlignedPayload MakePayload()
{
    void* block = nullptr;
    if (::posix_memalign(&block, kProbeAlignment, kProbeBytes) != 0) { return nullptr; }
    AlignedPayload payload(static_cast<char*>(block));
    std::random_device device;
    std::uint64_t state = MixBits(static_cast<std::uint64_t>(device())) ^
                          static_cast<std::uint64_t>(::getpid()) ^
                          static_cast<std::uint64_t>(SteadyNanos());
    for (std::size_t offset = 0; offset + sizeof(std::uint64_t) <= kProbeBytes;
         offset += sizeof(std::uint64_t)) {
        state = MixBits(state);
        std::memcpy(payload.get() + offset, &state, sizeof(state));
    }
    return payload;
}

Status WriteProbe(const std::string& root, const std::string& name, const char* data,
                  std::size_t bytes, off_t offset, bool create)
{
    const std::string path = fmt::format("{}/{}", root, name);
    const std::int32_t flags = O_WRONLY | O_CLOEXEC | O_DIRECT | (create ? O_CREAT | O_EXCL : 0);
    const std::int32_t fd = ::open(path.c_str(), flags, 0600);
    if (fd < 0) {
        const auto reason = errno;
        if (reason == EEXIST) { return Status::DuplicateKey("probe '{}' already exists", name); }
        return Status::OsApiError("opening '{}' failed: {}", path, std::strerror(reason));
    }
    std::size_t done = 0;
    while (done < bytes) {
        const std::size_t chunk = std::min(kProbeChunk, bytes - done);
        const ssize_t written = ::pwrite(fd, data + done, chunk, offset + static_cast<off_t>(done));
        if (written < 0) {
            const auto reason = errno;
            if (reason == EINTR) { continue; }
            ::close(fd);
            return Status::OsApiError("writing '{}' failed: {}", path, std::strerror(reason));
        }
        done += static_cast<std::size_t>(written);
    }
    if (::close(fd) != 0) {
        return Status::OsApiError("closing '{}' failed: {}", path, std::strerror(errno));
    }
    return Status::Ok();
}

Status ReadProbe(const std::string& root, const std::string& name, const char* expected,
                 std::size_t bytes)
{
    const std::string path = fmt::format("{}/{}", root, name);
    const std::int32_t fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd < 0) {
        return Status::OsApiError("opening '{}' failed: {}", path, std::strerror(errno));
    }
    void* scratchBlock = nullptr;
    if (::posix_memalign(&scratchBlock, kProbeAlignment, kProbeChunk) != 0) {
        ::close(fd);
        return Status::OutOfMemory("allocating the probe read buffer failed");
    }
    const AlignedPayload scratch(static_cast<char*>(scratchBlock));
    std::size_t done = 0;
    while (done < bytes) {
        const std::size_t chunk = std::min(kProbeChunk, bytes - done);
        const ssize_t got = ::pread(fd, scratch.get(), chunk, static_cast<off_t>(done));
        if (got < 0) {
            if (errno == EINTR) { continue; }
            const Status failure =
                Status::OsApiError("reading '{}' failed: {}", path, std::strerror(errno));
            ::close(fd);
            return failure;
        }
        if (got != static_cast<ssize_t>(chunk) ||
            std::memcmp(scratch.get(), expected + done, chunk) != 0) {
            ::close(fd);
            return Status::InvalidParam(
                "probe '{}' read through root '{}' diverges from the written payload: "
                "all roots must address the same storage",
                path, root);
        }
        done += chunk;
    }
    ::close(fd);
    return Status::Ok();
}

Status UnlinkProbe(const std::string& root, const std::string& name)
{
    const std::string path = fmt::format("{}/{}", root, name);
    if (::unlink(path.c_str()) == 0) { return Status::Ok(); }
    return Status::OsApiError("removing '{}' failed: {}", path, std::strerror(errno));
}

#if defined(SYS_statx)
/* uapi linux/fcntl.h: AT_STATX_FORCE_SYNC, kept local to dodge glibc feature
 * guards. Forces a server round-trip instead of a cached answer. */
constexpr uint32_t kStatxForceSync = 0x2000;

Status StatPath(const std::string& path, bool& exists)
{
    struct ::statx stx{};
    const long verdict =
        ::syscall(SYS_statx, AT_FDCWD, path.c_str(), kStatxForceSync, STATX_BASIC_STATS, &stx);
    if (verdict == 0) {
        exists = true;
        return Status::Ok();
    }
    if (errno == ENOENT) {
        exists = false;
        return Status::Ok();
    }
    return Status::OsApiError("stating '{}' failed: {}", path, std::strerror(errno));
}
#else
Status StatPath(const std::string& path, bool& exists)
{
    struct ::stat st{};
    if (::stat(path.c_str(), &st) == 0) {
        exists = true;
        return Status::Ok();
    }
    if (errno == ENOENT) {
        exists = false;
        return Status::Ok();
    }
    return Status::OsApiError("stating '{}' failed: {}", path, std::strerror(errno));
}
#endif

/* Polls until the file has vanished through this root: deletions performed
 * through another root may propagate late. */
Status AwaitGone(const std::string& root, const std::string& name)
{
    const std::string path = fmt::format("{}/{}", root, name);
    const std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(kGoneDeadlineMillis);
    for (;;) {
        bool exists = true;
        const Status stated = StatPath(path, exists);
        if (!stated.Success()) { return stated; }
        if (!exists) { return Status::Ok(); }
        if (std::chrono::steady_clock::now() >= deadline) {
            return Status::Timeout("probe '{}' stayed visible through root '{}' beyond {}ms", path,
                                   root, kGoneDeadlineMillis);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kGonePollMillis));
    }
}

/* Best-effort removal of the probe on every exit path. */
class ProbeGuard {
public:
    ProbeGuard(std::vector<std::string> roots, std::string name)
        : roots_{std::move(roots)}, name_{std::move(name)}
    {
    }
    ~ProbeGuard()
    {
        for (const std::string& root : roots_) {
            (void)::unlink(fmt::format("{}/{}", root, name_).c_str());
        }
    }
    ProbeGuard(const ProbeGuard&) = delete;
    ProbeGuard& operator=(const ProbeGuard&) = delete;

private:
    std::vector<std::string> roots_;
    std::string name_;
};

/* Direct-I/O round trip through one root: writability and a live data path. */
Status ProbeSelf(const std::string& root)
{
    for (int32_t attempt = 0; attempt < kNameAttempts; attempt++) {
        const std::string name = ProbeName();
        const AlignedPayload payload = MakePayload();
        if (!payload) { return Status::OutOfMemory("allocating the probe payload failed"); }
        ProbeGuard guard({root}, name);
        const Status written = WriteProbe(root, name, payload.get(), kProbeBytes, 0, true);
        if (written == Status::DuplicateKey()) { continue; }  // the guard removed the leftover
        if (!written.Success()) { return written; }
        const Status read = ReadProbe(root, name, payload.get(), kProbeBytes);
        if (!read.Success()) { return read; }
        const Status removed = UnlinkProbe(root, name);
        if (!removed.Success()) { return removed; }
        return Status::Ok();
    }
    return Status::OsApiError("probe name collisions persist in root '{}'", root);
}

/* Verifies that the peer aliases the origin's storage: a randomly named
 * payload, written through both roots one half each, is read back through
 * both and deleted through the peer while the origin watches it vanish --
 * random name and content defeat a foreign storage that happens to carry
 * the structure, the delete leg an asynchronous replica. */
Status VerifyAliasing(const std::string& origin, const std::string& peer)
{
    for (int32_t attempt = 0; attempt < kNameAttempts; attempt++) {
        const std::string name = ProbeName();
        const AlignedPayload payload = MakePayload();
        if (!payload) { return Status::OutOfMemory("allocating the probe payload failed"); }
        ProbeGuard guard({origin, peer}, name);
        const Status head = WriteProbe(origin, name, payload.get(), kProbeBytes / 2, 0, true);
        if (head == Status::DuplicateKey()) { continue; }
        if (!head.Success()) { return head; }
        Status tail = WriteProbe(peer, name, payload.get() + kProbeBytes / 2, kProbeBytes / 2,
                                 static_cast<off_t>(kProbeBytes / 2), false);
        if (!tail.Success()) { return tail; }
        for (const std::string& root : {origin, peer}) {
            const Status read = ReadProbe(root, name, payload.get(), kProbeBytes);
            if (!read.Success()) { return read; }
        }
        const Status removed = UnlinkProbe(peer, name);
        if (!removed.Success()) { return removed; }
        const Status gone = AwaitGone(origin, name);
        if (gone == Status::Timeout()) {
            return Status::InvalidParam(
                "deleting probe '{}' through root '{}' stayed visible through root '{}': "
                "asynchronous replicas are not supported",
                name, peer, origin);
        }
        if (!gone.Success()) { return gone; }
        return Status::Ok();
    }
    return Status::OsApiError("probe name collisions persist in root '{}'", origin);
}

/* An existing directory is a success. */
Status MakeDir(const std::string& path)
{
    if (::mkdir(path.c_str(), 0755) == 0 || errno == EEXIST) { return Status::Ok(); }
    return Status::OsApiError("creating directory '{}' failed: {}", path, std::strerror(errno));
}

}  // namespace

Status PosixRouter::Setup(const PosixConfig& config)
{
    if (config.rootPaths.empty()) { return Status::InvalidParam("roots must not be empty"); }
    roots_.assign(config.rootPaths.size(), std::string());
    for (std::size_t i = 0; i < config.rootPaths.size(); i++) {
        std::string normalized = config.rootPaths[i];
        while (normalized.size() > 1 && normalized.back() == '/') { normalized.pop_back(); }
        if (normalized.empty()) { return Status::InvalidParam("roots must not be empty strings"); }
        roots_[i] = std::move(normalized);
    }
    odirect_ = config.ioDirect;
    auto geometry = layout_.Setup(static_cast<std::uint32_t>(config.shardBytes), config.suffixMode);
    if (geometry.Failure()) { return geometry; }
    return BootstrapRoots();
}

PosixRouter::Ops PosixRouter::MakeOps() const
{
    Ops ops;
    auto self = this;
    ops.exists = [self](const BlockId& blockId) { return self->Exists(blockId); };
    ops.touch = [self](const BlockId& blockId) { self->Touch(blockId); };
    ops.stabilize = [self](const BlockId& blockId) { self->Stabilize(blockId); };
    ops.remove = [self](const BlockId& blockId, bool active) { self->Remove(blockId, active); };
    ops.open = [self](const BlockId& blockId, bool active) { return self->Open(blockId, active); };
    return ops;
}

Status PosixRouter::BootstrapRoots()
{
    auto premise = ProbeSelf(roots_[0]);
    if (premise.Failure()) { return premise; }
    for (std::size_t i = 1; i < roots_.size(); i++) {
        premise = VerifyAliasing(roots_[0], roots_[i]);
        if (premise.Failure()) { return premise; }
    }
    for (std::size_t shard = 0; shard < layout_.ShardCount(); shard++) {
        auto stable = MakeDir(layout_.ShardPathOf(shard, false, roots_[0]));
        if (stable.Failure()) { return stable; }
    }
    return MakeDir(layout_.ShardPathOf(0, true, roots_[0]));
}

const std::string& PosixRouter::RootOf(const BlockId& blockId) const
{
    const auto index = static_cast<std::size_t>(blockId.bytes[0]) % roots_.size();
    return roots_[index];
}

bool PosixRouter::Exists(const BlockId& blockId) const
{
    return layout_.Exists(blockId, RootOf(blockId)).ValueOr(false);
}

void PosixRouter::Touch(const BlockId& blockId) const
{
    auto s = layout_.Touch(blockId, RootOf(blockId));
    if (s == Status::OsApiError()) { PosixMetrics::ReportTouchFailed(1); }
}

void PosixRouter::Stabilize(const BlockId& blockId) const
{
    auto s = layout_.Stabilize(blockId, RootOf(blockId));
    if (s == Status::OsApiError()) { PosixMetrics::ReportStabilizeFailed(1); }
}

void PosixRouter::Remove(const BlockId& blockId, bool active) const
{
    auto s = layout_.Remove(blockId, RootOf(blockId), active);
    if (s == Status::OsApiError()) { PosixMetrics::ReportRemoveFailed(1); }
}

Expected<int32_t> PosixRouter::Open(const BlockId& blockId, bool active) const
{
    return layout_.Open(blockId, active, RootOf(blockId), odirect_);
}

}  // namespace UC::Store
