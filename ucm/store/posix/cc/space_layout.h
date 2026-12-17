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

#include <cstdint>
#include "global_config.h"
#include "status/status.h"
#include "type/types.h"

namespace UC::PosixStore {

// A failed shared-filesystem check leaves this probe behind, so it is not a cache block.
constexpr const char* SHARED_FS_PROBE_EXTENSION = ".same_fs_probe";

struct FileInfo {
    Detail::BlockId blockId;
    // Modification time in nanoseconds since the epoch. Nanoseconds, not seconds, so a hotness
    // touch in the same second as the scan still shows up as a change.
    int64_t mtimeNs;
};

class SpaceLayout {
private:
    struct Quarantine {
        uint64_t epoch{0};
        uint64_t readable{1};
    };
    bool sharedQuarantine_{false};
    std::string QuarantinePath(const std::string& backend, const Detail::BlockId& key) const;
    Quarantine ReadQuarantine(const std::string& backend, const Detail::BlockId& key) const;
    std::vector<std::string> shards_;
    bool dataDirShard_;
    size_t dataDirShardBytes_;

public:
    Status Setup(const Config& config);
    Status InitBackend(const std::string& backend, bool create) const;
    std::string ArchivedFilePath(const std::string& backend, const Detail::BlockId& blockId) const;
    std::string ActivatedFilePath(const std::string& backend, const Detail::BlockId& blockId) const;
    std::string StagedFilePath(const std::string& backend, const Detail::BlockId& blockId,
                               uint64_t generation) const;
    Status FinishStagedFile(const std::string& backend, const Detail::BlockId& blockId,
                            uint64_t generation, bool commit, uint64_t quarantineEpoch = 0) const;
    uint64_t QuarantineEpoch(const std::string& backend, const Detail::BlockId& key) const;
    Detail::ReadView GetReadView(const std::string& backend, const Detail::BlockId& key) const;
    Status QuarantineBlock(const std::string& backend, const Detail::BlockId& key,
                           uint64_t epoch) const;
    Status CommitFile(const std::string& backend, const Detail::BlockId& blockId,
                      bool success) const;
    Status RemoveFile(const std::string& backend, const Detail::BlockId& blockId) const;
    // Removed: the file was deleted. Changed: kept because its mtime changed after GC picked it.
    // Skipped: kept because it could not be opened, fstat'ed or deleted.
    enum class RemoveResult { Removed, Changed, Skipped };
    // Opens the file, reads its mtime with fstat(), closes it, and removes it only if that mtime
    // still equals file.mtimeNs. A different mtime means the block was touched (read or rewritten)
    // after GC picked it, so it is no longer cold. A file that cannot be opened or fstat'ed is
    // kept.
    RemoveResult RemoveFileIfUnchanged(const std::string& backend, const FileInfo& file) const;
    std::vector<std::string> SampleShards(double sampleRatio) const;
    size_t CountFilesInShard(const std::string& backend, const std::string& shard) const;
    std::vector<FileInfo> GetOldestFiles(const std::string& backend, const std::string& shard,
                                         double recyclePercent, size_t maxRecycleCount) const;
    std::vector<FileInfo> GetColdestCandidates(const std::string& backend, const std::string& shard,
                                               double candidatePercent,
                                               size_t maxCandidateCount) const;
    std::string ShardOf(const Detail::BlockId& blockId) const;

private:
    std::vector<std::string> RelativeRoots() const;
    std::string FileShardName(const std::string& fileName) const
    {
        return fileName.substr(0, dataDirShardBytes_);
    }
};

}  // namespace UC::PosixStore

#endif
