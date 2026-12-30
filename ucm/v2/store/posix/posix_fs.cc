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
#include "posix_fs.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>
#include "posix_metrics.h"

namespace UC::Store {

namespace {

/* rw-------, 600 */
constexpr auto kNewFilePermissions = S_IRUSR | S_IWUSR;
/* rwxr-xr-x, 755 */
constexpr auto kNewDirectoryPermissions = S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH;

constexpr auto kProbeAlignment = 4096;
constexpr auto kProbeSize = kProbeAlignment;

struct FreeDeleter {
    void operator()(void* ptr) const noexcept { ::free(ptr); }
};
using AlignedPayload = std::unique_ptr<char[], FreeDeleter>;

struct FdGuard {
    explicit FdGuard(int32_t fd) noexcept : fd(fd) {}
    ~FdGuard() { ::close(fd); }
    int32_t fd;
};

AlignedPayload MakeAlignedPayload(std::size_t size, std::size_t alignment, bool fill)
{
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, alignment, size) != 0) { return nullptr; }
    AlignedPayload payload{reinterpret_cast<char*>(ptr)};
    if (fill) {
        auto mix = [](std::uint64_t value) {
            value += 0x9e3779b97f4a7c15;
            value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9;
            value = (value ^ (value >> 27)) * 0x94d049bb133111eb;
            return value ^ (value >> 31);
        };
        auto state = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
        for (std::size_t offset = 0; offset + sizeof(state) <= size; offset += sizeof(state)) {
            state = mix(state);
            ::memcpy(payload.get() + offset, &state, sizeof(state));
        }
    }
    return payload;
}

Status WriteProbe(const std::string& path, bool ioDirect, std::size_t size,
                  const AlignedPayload& payload)
{
    auto flags = O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC;
    if (ioDirect) { flags |= O_DIRECT; }
    const auto fd = ::open(path.c_str(), flags, kNewFilePermissions);
    if (fd < 0) {
        const auto eno = errno;
        return Status::OsApiError("create probe file({}) failed: {}(errno={})", path, strerror(eno),
                                  eno);
    }
    FdGuard guard{fd};
    if (::write(guard.fd, payload.get(), size) != static_cast<ssize_t>(size)) {
        const auto eno = errno;
        ::unlink(path.c_str());
        return Status::OsApiError("write probe file({}) failed: {}(errno={})", path, strerror(eno),
                                  eno);
    }
    return Status::Ok();
}

Status VerifyProbe(const std::string& path, bool ioDirect, std::size_t size,
                   const AlignedPayload& buffer, const AlignedPayload& expected)
{
    auto flags = O_RDONLY | O_CLOEXEC;
    if (ioDirect) { flags |= O_DIRECT; }
    const auto fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        const auto eno = errno;
        return Status::OsApiError("open probe file({}) failed: {}(errno={})", path, strerror(eno),
                                  eno);
    }
    FdGuard guard{fd};
    ::memset(buffer.get(), 0, size);
    if (::read(guard.fd, buffer.get(), size) != static_cast<ssize_t>(size)) {
        const auto eno = errno;
        return Status::OsApiError("read probe file({}) failed: {}(errno={})", path, strerror(eno),
                                  eno);
    }
    if (::memcmp(buffer.get(), expected.get(), size) != 0) {
        return Status::General("probe file({}) content mismatch", path);
    }
    return Status::Ok();
}

Status ProbeSameRoots(const std::vector<std::string>& paths, bool ioDirect)
{
    const auto payload = MakeAlignedPayload(kProbeSize, kProbeAlignment, true);
    if (!payload) { return Status::General("allocate probe payload failed"); }
    const auto buffer = MakeAlignedPayload(kProbeSize, kProbeAlignment, false);
    if (!buffer) { return Status::General("allocate probe buffer failed"); }
    auto firstPath = paths.front();
    auto s = WriteProbe(firstPath, ioDirect, kProbeSize, payload);
    if (s.Failure()) { return s; }
    for (const auto& path : paths) {
        s = VerifyProbe(path, ioDirect, kProbeSize, buffer, payload);
        if (s.Failure()) { break; }
    }
    ::unlink(firstPath.c_str());
    return s;
}

Status EnsureShardsReady(const std::vector<std::string>& shards)
{
    for (const auto& shard : shards) {
        if (::mkdir(shard.c_str(), kNewDirectoryPermissions) == 0) { continue; }
        const auto reason = errno;
        if (reason == EEXIST) { continue; }
        return Status::OsApiError("create shard({}) failed: {}(errno={})", shard, strerror(reason),
                                  reason);
    }
    return Status::Ok();
}

}  // namespace

PosixFs::PosixFs(std::string uniqueId, std::vector<std::string> roots, std::size_t shardBytes,
                 bool suffixMode, bool ioDirect)
    : layout_(std::move(uniqueId), std::move(roots), shardBytes, suffixMode), ioDirect_(ioDirect)
{
}

Status PosixFs::Bootstrap() const
{
    auto s = ProbeSameRoots(layout_.GetProbeFilePaths(), ioDirect_);
    if (s.Failure()) { return s; }
    return EnsureShardsReady(layout_.GetAllShardPaths());
}

bool PosixFs::Exists(const BlockId& blockId) const
{
    const auto& path = layout_.GetBlockPath(blockId, false);
    const auto fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { return false; }
    ::close(fd);
    return true;
}

void PosixFs::Touch(const BlockId& blockId) const
{
    const auto& path = layout_.GetBlockPath(blockId, false);
    if (::utimensat(AT_FDCWD, path.c_str(), nullptr, 0) == 0) { return; }
    const auto reason = errno;
    if (reason != ENOENT) { PosixMetrics::ReportTouchFailed(1); }
}

void PosixFs::Remove(const BlockId& blockId, bool active) const
{
    const auto& path = layout_.GetBlockPath(blockId, active);
    if (::unlink(path.c_str()) == 0) { return; }
    const auto reason = errno;
    if (reason != ENOENT) { PosixMetrics::ReportRemoveFailed(1); }
}

void PosixFs::Stabilize(const BlockId& blockId) const
{
    const auto& source = layout_.GetBlockPath(blockId, true);
    const auto& target = layout_.GetBlockPath(blockId, false);
    if (::rename(source.c_str(), target.c_str()) == 0) { return; }
    const auto reason = errno;
    if (reason != ENOENT) { PosixMetrics::ReportStabilizeFailed(1); }
}

Expected<int32_t> PosixFs::Open(const BlockId& blockId, bool active) const
{
    const auto& path = layout_.GetBlockPath(blockId, active);
    auto flags = active ? O_WRONLY | O_CREAT : O_RDONLY;
    flags |= O_CLOEXEC;
    if (ioDirect_) { flags |= O_DIRECT; }
    const auto fd = ::open(path.c_str(), flags, kNewFilePermissions);
    if (fd >= 0) { return fd; }
    const auto eno = errno;
    if (active) {
        return Status::OsApiError("create file({}) failed: {}(errno={})", path, strerror(eno), eno);
    }
    if (eno == ENOENT) { return Status::NotFound("file({}) not found", path); }
    return Status::OsApiError("open file({}) failed: {}(errno={})", path, strerror(eno), eno);
}

}  // namespace UC::Store
