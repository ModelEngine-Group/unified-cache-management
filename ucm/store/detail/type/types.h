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
#ifndef UNIFIEDCACHE_STORE_DETAIL_TYPE_TYPES_H
#define UNIFIEDCACHE_STORE_DETAIL_TYPE_TYPES_H

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace UC::Detail {

using BlockId = std::array<std::byte, 16>; /* 16-byte block hash */
using TaskHandle = std::size_t;            /* Opaque task token (0 = invalid) */

struct ReadView {
    BlockId cacheKey;
    bool available{true};
};

/**
 * @brief Hasher of BlockId
 */
struct BlockIdHasher {
    size_t operator()(const BlockId& blockId) const noexcept
    {
        std::string_view sv(reinterpret_cast<const char*>(blockId.data()), blockId.size());
        return std::hash<std::string_view>{}(sv);
    }
};

/**
 * @brief Describes one shard (slice) of a block.
 */
struct Shard {
    BlockId owner;            /* Parent block identifier */
    std::size_t index;        /* Shard index inside the block */
    std::vector<void*> addrs; /* Device-side buffer addresses */
    uint64_t generation{0};   /* Nonzero dumps use an unpublished Posix file. */
};

// One transfer ticket is completed by Cache after its backend I/O is terminal.
// The callbacks own the staged slots until the connector decides publication.
struct DumpTicket {
    std::function<void(bool)> release;

    int Result() const { return result_.load(std::memory_order_acquire); }

    void Complete(bool success)
    {
        {
            std::lock_guard lock{mutex_};
            result_.store(success ? 1 : -1, std::memory_order_release);
        }
        ready_.notify_all();
    }

    void Wait()
    {
        std::unique_lock lock{mutex_};
        ready_.wait(lock, [this] { return Result() != 0; });
    }

private:
    std::atomic<int> result_{0};
    std::mutex mutex_;
    std::condition_variable ready_;
};

/**
 * @brief Byte range inside one tensor buffer for LoadOnToken.
 */
struct TokenRange {
    std::size_t offset;    /* Range start inside the tensor's buffer */
    std::size_t length;    /* Range length in bytes */
    std::size_t dstOffset; /* Offset inside the source buffer (for concatenation) */
};

/**
 * @brief Per-shard token selection: ranges[t] selects sub-ranges of tensor t.
 */
struct TokenFilter {
    std::vector<std::vector<TokenRange>> ranges; /* ranges[t]: selected ranges of tensor t */
};

/**
 * @brief Batch descriptor for load or dump operations.
 *
 * Inherits from std::vector<Shard> to store the shard list and reserves
 * room for future extensions (priority, deadline, etc.).
 */
struct TaskDesc : std::vector<Shard> {
    using vector::vector; /* Inherit all ctors */
    /** Memory type of the shard addresses (Shard::addrs). */
    enum class MemoryType : std::uint8_t { HBM = 0, DDR = 1 };
    std::string brief; /* Description of Task */
    /** Optional: prerequisite handle for dump. Cache stream waits before D2H. */
    uintptr_t prerequisiteHandle{0};
    /** Optional: memory type of the shard addresses, defaults to HBM. */
    MemoryType memoryType{MemoryType::HBM};
    /** Shared keys requested by every rank may distribute backend fills. */
    bool distributeBackendLoad{false};
    std::shared_ptr<DumpTicket> dumpTicket;
};

}  // namespace UC::Detail

#endif
