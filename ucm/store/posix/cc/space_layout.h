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
#ifndef UNIFIEDCACHE_POSIX_STORE_CC_SPACE_LAYOUT_H
#define UNIFIEDCACHE_POSIX_STORE_CC_SPACE_LAYOUT_H

#include <array>
#include <ctime>
#include <mutex>
#include "global_config.h"
#include "status/status.h"
#include "type/types.h"

namespace UC::PosixStore {

// A failed shared-filesystem check leaves this probe behind, so it is not a cache block.
constexpr const char* SHARED_FS_PROBE_EXTENSION = ".same_fs_probe";

struct FileInfo {
    Detail::BlockId blockId;
    time_t mtime;
};

class SpaceLayout {
private:
    std::vector<std::string> shards_;
    bool dataDirShard_;
    size_t dataDirShardBytes_;

public:
    Status Setup(const Config& config);
    Status InitBackend(const std::string& backend, bool create) const;
    std::string ArchivedFilePath(const std::string& backend, const Detail::BlockId& blockId) const;
    std::string ActivatedFilePath(const std::string& backend, const Detail::BlockId& blockId) const;
    Status CommitFile(const std::string& backend, const Detail::BlockId& blockId,
                      bool success) const;
    Status RemoveFile(const std::string& backend, const Detail::BlockId& blockId) const;
    template <typename Fn>
    void WithFileLock(const Detail::BlockId& blockId, Fn&& fn) const
    {
        std::lock_guard<std::recursive_mutex> lock(FileLock(blockId));
        fn();
    }
    std::vector<std::string> SampleShards(double sampleRatio) const;
    size_t CountFilesInShard(const std::string& backend, const std::string& shard) const;
    std::vector<Detail::BlockId> GetOldestFiles(const std::string& backend,
                                                const std::string& shard, double recyclePercent,
                                                size_t maxRecycleCount) const;
    std::vector<FileInfo> GetColdestCandidates(const std::string& backend, const std::string& shard,
                                               double candidatePercent,
                                               size_t maxCandidateCount) const;
    std::string ShardOf(const Detail::BlockId& blockId) const;

private:
    mutable std::array<std::recursive_mutex, 64> fileOps_{};
    std::recursive_mutex& FileLock(const Detail::BlockId& blockId) const;
    std::vector<std::string> RelativeRoots() const;
    std::string FileShardName(const std::string& fileName) const
    {
        return fileName.substr(0, dataDirShardBytes_);
    }
};

}  // namespace UC::PosixStore

#endif
