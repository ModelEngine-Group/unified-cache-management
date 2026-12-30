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

#include "status/status.h"
#include "store.h"
#include "type/block.h"

namespace UC::Proxy {

using UC::Store::JobDescriptor;

/**
 * @brief Metadata-plane view over the head of a Store pipeline.
 *
 * Mirrors the metadata plane of UC::Store::Store -- the methods the
 * scheduler process calls. Implementations forward every method to the
 * pipeline head unchanged; each carries the same contract as its Store
 * counterpart, with the hit scope covering the whole pipeline below the
 * head.
 */
class Scheduler {
public:
    virtual ~Scheduler() = default;

    virtual std::pair<std::vector<std::uint8_t>, bool> Lookup(
        const std::vector<BlockId>& blockIds) = 0;
    virtual std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& blockIds) = 0;
    virtual std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& blockIds) = 0;

    virtual void Touch(const std::vector<BlockId>& blockIds) = 0;

    virtual Status PrepareLoad(const std::vector<BlockId>& blockIds) = 0;
    virtual void FinishLoad(const std::vector<BlockId>& blockIds, bool success) = 0;
    virtual Expected<std::vector<std::uint8_t>> PrepareDump(
        const std::vector<BlockId>& blockIds) = 0;
    virtual void FinishDump(const std::vector<BlockId>& blockIds, bool success) = 0;
    virtual Expected<std::vector<BlockId>> PreparePrefetch(
        const std::vector<BlockId>& blockIds) = 0;
    virtual void FinishPrefetch(const std::vector<BlockId>& blockIds, bool success) = 0;
    virtual Expected<std::vector<BlockId>> PrepareOffload() = 0;
    virtual void FinishOffload(const std::vector<BlockId>& blockIds, bool success) = 0;
};

/**
 * @brief Data-plane view over the head of a Store pipeline.
 *
 * Mirrors the data plane of UC::Store::Store -- the methods a worker
 * process calls. Implementations forward every method to the pipeline
 * head unchanged; each carries the same contract as its Store
 * counterpart.
 */
class Worker {
public:
    virtual ~Worker() = default;

    virtual Status Load(std::size_t jobId, JobDescriptor job) = 0;
    virtual Status Dump(std::size_t jobId, JobDescriptor job) = 0;
    virtual Status Prefetch(std::size_t jobId, std::vector<BlockId> blockIds) = 0;
    virtual Status Offload(std::size_t jobId, std::vector<BlockId> blockIds) = 0;

    virtual std::vector<std::pair<std::size_t, bool>> GetFinished() = 0;
    virtual Status Wait(std::size_t jobId) = 0;
};

}  // namespace UC::Proxy
