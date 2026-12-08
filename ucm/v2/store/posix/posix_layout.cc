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
#include "posix_layout.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <functional>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>
#include "fmt/format.h"

namespace UC::Store {
namespace {

constexpr std::uint32_t kMaxShardBytes = 4;
constexpr std::int64_t kNanosecondsPerSecond = 1000000000LL;
constexpr char kActiveDir[] = ".active";

std::int8_t HexDigitValue(char c) noexcept
{
    if (c >= '0' && c <= '9') { return static_cast<std::int8_t>(c - '0'); }
    if (c >= 'a' && c <= 'f') { return static_cast<std::int8_t>(c - 'a' + 10); }
    return -1;
}

bool DecodeBlockId(std::string_view name, BlockId& blockId)
{
    if (name.size() != blockId.bytes.size() * 2) { return false; }
    for (std::size_t i = 0; i < blockId.bytes.size(); i++) {
        const std::int8_t high = HexDigitValue(name[2 * i]);
        const std::int8_t low = HexDigitValue(name[2 * i + 1]);
        if (high < 0 || low < 0) { return false; }
        blockId.bytes[i] = static_cast<std::byte>((high << 4) | low);
    }
    return true;
}

std::string JoinPath(std::string root, std::string_view relative)
{
    while (root.size() > 1 && root.back() == '/') { root.pop_back(); }
    if (root == "/") { return root + std::string(relative); }
    return root + "/" + std::string(relative);
}

std::int64_t ToNanoseconds(const struct ::timespec& time)
{
    return static_cast<std::int64_t>(time.tv_sec) * kNanosecondsPerSecond + time.tv_nsec;
}

bool IsOlder(const BlockMtime& a, const BlockMtime& b)
{
    if (a.mtimeNanos != b.mtimeNanos) { return a.mtimeNanos < b.mtimeNanos; }
    return a.id.bytes < b.id.bytes;
}

/**
 * @brief Walks one shard directory and reports every non-directory entry
 *        whose name decodes as a block id.
 *
 * @param directory Directory to walk.
 * @param visit     Callback invoked as visit(id, name, dType); returning false
 *                  stops the walk. Unknown d_type values are passed through,
 *                  the callback is responsible for the fallback stat.
 *
 * @return Status::Ok() on success (including a visit-requested stop);
 *         Status::NotFound() when the directory does not exist;
 *         Status::OsApiError() when it cannot be opened or read.
 */
template <typename Visit>
Status ScanStableFiles(const std::string& directory, Visit&& visit)
{
    ::DIR* dir = ::opendir(directory.c_str());
    if (dir == nullptr) {
        const auto err = (errno == ENOENT) ? Status::Error::NotFound : Status::Error::OsApiError;
        return Status::Make(err, "opening shard directory '{}' failed: {}", directory,
                            std::strerror(errno));
    }
    Status result = Status::Ok();
    while (true) {
        errno = 0;
        const ::dirent* entry = ::readdir(dir);
        if (entry == nullptr) {
            if (errno != 0) {
                result = Status::OsApiError("reading shard directory '{}' failed: {}", directory,
                                            std::strerror(errno));
            }
            break;
        }
        const std::string_view name = entry->d_name;
        if (name == "." || name == "..") { continue; }
        BlockId blockId;
        if (!DecodeBlockId(name, blockId)) { continue; }
        if (entry->d_type == DT_DIR) { continue; }
        if (!visit(blockId, name, entry->d_type)) { break; }
    }
    ::closedir(dir);
    return result;
}

}  // namespace

Status PosixLayout::Setup(std::uint32_t shardBytes, bool suffixMode)
{
    if (shardBytes < 1 || shardBytes > kMaxShardBytes) {
        return Status::InvalidParam("shard bytes must be within [1, {}], got {}", kMaxShardBytes,
                                    shardBytes);
    }
    shardBytes_ = shardBytes;
    shardCount_ = std::size_t{1} << (shardBytes * 4);  // 16^shardBytes
    nameWidth_ = shardBytes;
    suffixMode_ = suffixMode;
    return Status::Ok();
}

std::string PosixLayout::PathOf(const BlockId& blockId, bool active, const std::string& root) const
{
    const std::string file = blockId.ToString() + ((suffixMode_ && active) ? ".tmp" : "");
    return JoinPath(ShardPathOf(ShardOf(blockId), active, root), file);
}

Expected<bool> PosixLayout::Exists(const BlockId& blockId, const std::string& root) const
{
    const std::string path = PathOf(blockId, false, root);
    struct ::stat st{};
    if (::stat(path.c_str(), &st) == 0) { return true; }
    if (errno == ENOENT) { return false; }
    return Status::OsApiError("stating '{}' failed: {}", path, std::strerror(errno));
}

Expected<std::vector<std::size_t>> PosixLayout::SampleShards(double ratio) const
{
    if (!(ratio > 0.0) || ratio > 1.0) {
        return Status::InvalidParam("sampling ratio must be within (0, 1], got {}", ratio);
    }
    const std::size_t wanted =
        static_cast<std::size_t>(std::ceil(ratio * static_cast<double>(shardCount_)));
    const std::size_t count = std::min(shardCount_, wanted);
    std::vector<std::size_t> sampled;
    sampled.reserve(count);
    if (count == shardCount_) {
        sampled.resize(shardCount_);
        std::iota(sampled.begin(), sampled.end(), std::size_t{0});
        return sampled;
    }
    std::vector<std::size_t> indices(shardCount_);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    std::random_device device;
    std::mt19937_64 rng(device());
    for (std::size_t i = 0; i < count; i++) {
        std::uniform_int_distribution<std::size_t> pick(i, shardCount_ - 1);
        std::swap(indices[i], indices[pick(rng)]);
        sampled.push_back(indices[i]);
    }
    return sampled;
}

Expected<std::size_t> PosixLayout::CountBlocks(std::size_t shardIndex,
                                               const std::string& root) const
{
    if (shardIndex >= shardCount_) {
        return Status::InvalidParam("shard index {} is out of range (shard count: {})", shardIndex,
                                    shardCount_);
    }
    const std::string shardDirectory = ShardPathOf(shardIndex, false, root);
    std::size_t count = 0;
    const Status scanned = ScanStableFiles(
        shardDirectory, [this, shardIndex, &shardDirectory, &count](
                            const BlockId& id, std::string_view name, unsigned char dType) {
            if (ShardOf(id) != shardIndex) { return true; }  // misfiled: unreachable via PathOf
            if (dType == DT_REG) {
                count++;
            } else if (dType == DT_UNKNOWN) {
                const std::string path = fmt::format("{}/{}", shardDirectory, name);
                struct ::stat st{};
                if (::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) { count++; }
            }
            return true;
        });
    if (!scanned.Success()) { return scanned; }
    return count;
}

Expected<std::vector<BlockMtime>> PosixLayout::FindOldestBlocks(std::size_t shardIndex,
                                                                double ratio, std::size_t maxCount,
                                                                const std::string& root) const
{
    if (shardIndex >= shardCount_) {
        return Status::InvalidParam("shard index {} is out of range (shard count: {})", shardIndex,
                                    shardCount_);
    }
    if (!(ratio > 0.0) || ratio > 1.0) {
        return Status::InvalidParam("sampling ratio must be within (0, 1], got {}", ratio);
    }
    if (maxCount == 0) { return Status::InvalidParam("max count must be greater than 0"); }
    const std::string shardDirectory = ShardPathOf(shardIndex, false, root);
    std::priority_queue<BlockMtime, std::vector<BlockMtime>,
                        bool (*)(const BlockMtime&, const BlockMtime&)>
        newestFirst(IsOlder);
    std::size_t total = 0;
    std::optional<Status> failure;
    const Status scanned = ScanStableFiles(
        shardDirectory, [this, shardIndex, &shardDirectory, &newestFirst, &total, &failure,
                         maxCount](const BlockId& id, std::string_view name, unsigned char) {
            if (ShardOf(id) != shardIndex) { return true; }  // misfiled: unreachable via PathOf
            const std::string path = fmt::format("{}/{}", shardDirectory, name);
            struct ::stat st{};
            if (::stat(path.c_str(), &st) != 0) {
                if (errno == ENOENT) { return true; }
                failure = Status::OsApiError("stating block file '{}' failed: {}", path,
                                             std::strerror(errno));
                return false;
            }
            if (!S_ISREG(st.st_mode)) { return true; }
            total++;
            const BlockMtime candidate{id, ToNanoseconds(st.st_mtim)};
            if (newestFirst.size() < maxCount) {
                newestFirst.push(candidate);
            } else if (IsOlder(candidate, newestFirst.top())) {
                newestFirst.pop();
                newestFirst.push(candidate);
            }
            return true;
        });
    if (!scanned.Success()) { return scanned; }
    if (failure) { return *failure; }
    const std::size_t wanted =
        static_cast<std::size_t>(std::ceil(ratio * static_cast<double>(total)));
    const std::size_t kept = std::min(total, std::min(maxCount, wanted));
    std::vector<BlockMtime> oldest;
    oldest.reserve(newestFirst.size());
    while (!newestFirst.empty()) {
        oldest.push_back(newestFirst.top());
        newestFirst.pop();
    }
    std::sort(oldest.begin(), oldest.end(), IsOlder);
    oldest.resize(kept);
    return oldest;
}

Status PosixLayout::Stabilize(const BlockId& blockId, const std::string& root) const
{
    const std::string source = PathOf(blockId, true, root);
    const std::string target = PathOf(blockId, false, root);
    if (::rename(source.c_str(), target.c_str()) == 0) { return Status::Ok(); }
    const std::int32_t reason = errno;
    if (reason == ENOENT && ::access(target.c_str(), F_OK) == 0) { return Status::Ok(); }
    if (reason == ENOENT) {
        return Status::NotFound("block {} is neither active nor stable", blockId.ToString());
    }
    return Status::OsApiError("stabilizing block {} failed: {}", blockId.ToString(),
                              std::strerror(reason));
}

Status PosixLayout::Touch(const BlockId& blockId, const std::string& root) const
{
    const std::string path = PathOf(blockId, false, root);
    if (::utimensat(AT_FDCWD, path.c_str(), nullptr, 0) == 0) { return Status::Ok(); }
    const std::int32_t reason = errno;
    if (reason == ENOENT) { return Status::NotFound("block {} is not stable", blockId.ToString()); }
    return Status::OsApiError("touching block {} failed: {}", blockId.ToString(),
                              std::strerror(reason));
}

Status PosixLayout::Remove(const BlockId& blockId, const std::string& root, bool active) const
{
    const std::string path = PathOf(blockId, active, root);
    if (::unlink(path.c_str()) == 0) { return Status::Ok(); }
    const std::int32_t reason = errno;
    if (reason == ENOENT) { return Status::Ok(); }
    return Status::OsApiError("removing block {} failed: {}", blockId.ToString(),
                              std::strerror(reason));
}

std::size_t PosixLayout::ShardCount() const { return shardCount_; }

std::string PosixLayout::ShardPathOf(std::size_t shardIndex, bool active,
                                     const std::string& root) const
{
    if (!suffixMode_ && active) { return JoinPath(root, kActiveDir); }
    return JoinPath(root, ShardName(shardIndex));
}

Expected<int32_t> PosixLayout::Open(const BlockId& blockId, bool active, const std::string& root,
                                    bool odirect) const
{
    const std::string path = PathOf(blockId, active, root);
    int32_t flags = active ? O_WRONLY | O_CREAT | O_CLOEXEC : O_RDONLY | O_CLOEXEC;
    if (odirect) { flags |= O_DIRECT; }
    const int32_t fd = ::open(path.c_str(), flags, 0600);
    if (fd < 0) {
        const std::int32_t reason = errno;
        if (active) {
            return Status::OsApiError("creating file({}) failed: {}", path, std::strerror(reason));
        }
        if (reason == ENOENT) { return Status::NotFound("file({}) is not found", path); }
        return Status::OsApiError("opening file({}) failed: {}", path, std::strerror(reason));
    }
    return fd;
}

std::size_t PosixLayout::ShardOf(const BlockId& blockId) const
{
    // The shard is the value of the file name's leading shardBytes_ hex
    // characters: the id's first 4 * shardBytes_ bits, big-endian.
    // kMaxShardBytes == 4 keeps the shift within the two bytes read.
    const std::size_t prefix = (std::size_t{static_cast<std::uint8_t>(blockId.bytes[0])} << 8) |
                               static_cast<std::uint8_t>(blockId.bytes[1]);
    return prefix >> (16 - shardBytes_ * 4);
}

std::string PosixLayout::ShardName(std::size_t shard) const
{
    return fmt::format("{:0{}x}", shard, nameWidth_);
}

}  // namespace UC::Store
