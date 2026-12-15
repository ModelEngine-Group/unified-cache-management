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

#include <cstdint>
#include <string>
#include <vector>
#include "status/status.h"
#include "type/dict.h"

namespace UC::Store {

struct PosixConfig {
    /** Common configuration */
    std::string uniqueId;       /* Unique identifier of the current shared domain. */
    std::string llmRole;        /* Role of the LLM inference process. */
    std::size_t nWorker;        /* Number of worker processes in the current shared domain. */
    std::size_t workerIndex{0}; /* Index of this process among the domain's workers. */
    int32_t deviceId;           /* ID of the device this process is affined to. */
    std::size_t blockSize;      /* Size of a fixed-length block, in bytes. */

    /** Posix-specific configuration */
    std::vector<std::string> rootPaths; /* Root paths for the POSIX store. */
    std::size_t capacity{0};     /* Total capacity of the store, in bytes. 0 means unlimited. */
    std::size_t shardBytes{3};   /* Number of leading hex characters used as the shard directory */
    bool suffixMode{true};       /* false parks active files in one flat ".active" directory */
    std::string ioEngine{};      /* I/O engine kind name; empty selects the build's default. */
    std::size_t ioDepth{16};     /* Number of concurrent I/O operations. */
    bool ioDirect{true};         /* Whether to use O_DIRECT for I/O operations. */
    std::size_t ioChunkBytes{0}; /* Payload cut budget in bytes; 0 keeps payloads whole */
    std::uint64_t ioTimeoutMs{30000}; /* IO timeout in ms; 0 disables it. */
    std::uint64_t opTimeoutMs{30000}; /* Metadata op timeout in ms; 0 disables it. */
    std::size_t openThreads{16};      /* Lane count of the open workforce. */
    bool hotnessRefresh{true}; /* Whether to refresh the hotness of used blocks (asynchronous). */
    std::size_t lookupThreads{16};   /* Lane count of the probe workforce. */
    std::size_t refreshThreads{16};  /* Lane count of the refresh workforce. */
    std::size_t finalizeThreads{16}; /* Lane count of the conclusion workforce. */

    static Expected<PosixConfig> From(const Dict& dict)
    {
        auto mb2b = [](std::size_t mb) { return mb * 1024 * 1024; };
        auto b2mb = [](std::size_t b) { return b / (1024 * 1024); };
        auto gb2b = [](std::size_t gb) { return gb * 1024 * 1024 * 1024; };
        auto b2gb = [](std::size_t b) { return b / (1024 * 1024 * 1024); };

        PosixConfig cfg;

        dict.Get("unique_id", cfg.uniqueId, Dict::NonEmpty);
        dict.Get("llm_role", cfg.llmRole, Dict::In({"scheduler", "worker"}));
        dict.Get("worker_number", cfg.nWorker, Dict::Positive);

        std::int64_t deviceId{};
        dict.Get("device_id", deviceId, Dict::Range(INT32_MIN, INT32_MAX));
        cfg.deviceId = static_cast<std::int32_t>(deviceId);

        dict.Get("worker_index", cfg.workerIndex, Dict::NonNegative);
        dict.Get("block_size", cfg.blockSize, Dict::Positive);

        dict.Get("storage_backends", cfg.rootPaths, Dict::NonEmpty, Dict::NonAnyEmpty);

        auto capacityGb = static_cast<std::int64_t>(b2gb(cfg.capacity));
        dict.Get("posix_capacity_gb", capacityGb, Dict::Optional, Dict::Range(0, 16 * 1024 * 1024));
        cfg.capacity = static_cast<std::size_t>(gb2b(capacityGb));

        dict.Get("data_dir_shard_bytes", cfg.shardBytes, Dict::Optional, Dict::Range(1, 4));
        dict.Get("posix_suffix_mode", cfg.suffixMode, Dict::Optional);
        dict.Get("posix_io_engine", cfg.ioEngine, Dict::Optional, Dict::NonEmpty);
        dict.Get("posix_io_depth", cfg.ioDepth, Dict::Optional, Dict::Positive);
        dict.Get("io_direct", cfg.ioDirect, Dict::Optional);

        auto ioChunkMb = static_cast<std::int64_t>(b2mb(cfg.ioChunkBytes));
        dict.Get("posix_io_chunk_mb", ioChunkMb, Dict::Optional, Dict::Range(0, 64));
        cfg.ioChunkBytes = static_cast<std::size_t>(mb2b(ioChunkMb));

        auto ioTimeoutMsVal = static_cast<std::int64_t>(cfg.ioTimeoutMs);
        dict.Get("timeout_ms", ioTimeoutMsVal, Dict::Optional, Dict::Range(0, 86400000));
        cfg.ioTimeoutMs = static_cast<std::uint64_t>(ioTimeoutMsVal);

        auto opTimeoutMsVal = static_cast<std::int64_t>(cfg.opTimeoutMs);
        dict.Get("posix_op_timeout_ms", opTimeoutMsVal, Dict::Optional, Dict::Range(0, 86400000));
        cfg.opTimeoutMs = static_cast<std::uint64_t>(opTimeoutMsVal);

        dict.Get("posix_open_concurrency", cfg.openThreads, Dict::Optional, Dict::Range(1, 64));
        dict.Get("posix_hotness_enable", cfg.hotnessRefresh, Dict::Optional);
        dict.Get("posix_lookup_concurrency", cfg.lookupThreads, Dict::Optional, Dict::Range(1, 64));
        dict.Get("posix_refresh_concurrency", cfg.refreshThreads, Dict::Optional,
                 Dict::Range(1, 64));
        dict.Get("posix_commit_concurrency", cfg.finalizeThreads, Dict::Optional,
                 Dict::Range(1, 64));

        if (auto st = dict.Result(); st.Failure()) { return st; }
        return cfg;
    }
};

}  // namespace UC::Store
