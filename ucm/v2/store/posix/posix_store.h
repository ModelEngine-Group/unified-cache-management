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

#include <memory>
#include "posix_config.h"
#include "posix_finalizer.h"
#include "posix_fs.h"
#include "posix_prober.h"
#include "posix_reactor.h"
#include "posix_toucher.h"
#include "store.h"

namespace UC::Store {

/**
 * @brief KV cache block store over one shared POSIX storage (NFS or the
 *        like): every instance of the domain addresses the same files, so
 *        the two planes cooperate through the storage itself and share no
 *        process-local state.
 *
 * The roles split the planes: a scheduler-role instance serves the
 * metadata plane -- Lookup, Touch and FinishDump, whose visibility
 * moves land asynchronously, not at the call's return -- and a
 * worker-role instance serves the data plane, Load and Dump, with the
 * payloads of every job read and written in place as host memory that
 * must remain valid until the job's completion is reported. The methods
 * of the plane an instance does not serve yield Unsupported when their
 * return carries a status -- the prepare gates excepted, open in both
 * roles on purpose -- and stay inert otherwise: a wrong-role presence
 * query answers miss, as Touch always has.
 *
 * Visibility: a block is visible to Lookup exactly when its stable file
 * exists. A dump writes the block's active form and FinishDump concludes
 * it: on success the content is renamed into its stable name, on failure
 * both forms are erased, so failed content never surfaces. A Lookup
 * racing a pending conclusion misses blocks that are physically there --
 * a wasteful refetch at worst, never wrong data.
 *
 * @note Every read of a block keeps its own file descriptor: deleting the
 *       files underneath does not disturb an already started read.
 * @note Threading contract: the Store base's -- Setup and destruction
 *       externally serialized; the plane methods safe from any number of
 *       threads, the data-plane calls serialized among themselves.
 */
class PosixStore : public Store {
public:
    /**
     * @brief Parses the configuration and assembles the machines the
     *        instance's role serves.
     *
     * @param config The store configuration.
     * @return Status of the assembly.
     * @note A configured capacity is not enforced yet -- capacity
     *       governance is not implemented -- and only draws a warning.
     * @note A failed Setup leaves the instance as it was and may be
     *       retried; a successful Setup is never repeated.
     */
    Status Setup(const Dict& config) override;

    std::pair<std::vector<std::uint8_t>, bool> Lookup(
        const std::vector<BlockId>& blockIds) override;

    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& blockIds) override;

    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& blockIds) override;

    void Touch(const std::vector<BlockId>& blockIds) override;

    Status PrepareLoad(const std::vector<BlockId>& blockIds) override;

    void FinishLoad(const std::vector<BlockId>& blockIds, bool success) override;

    Expected<std::vector<std::uint8_t>> PrepareDump(const std::vector<BlockId>& blockIds) override;

    void FinishDump(const std::vector<BlockId>& blockIds, bool success) override;

    Status Load(std::size_t jobId, JobDescriptor job) override;

    Status Dump(std::size_t jobId, JobDescriptor job) override;

    std::vector<std::pair<std::size_t, bool>> GetFinished() override;

    Status Wait(std::size_t jobId) override;

private:
    Status MakeProber();
    Status MakeToucher();
    Status MakeFinalizer();
    Status MakeReactor();

    PosixConfig cfg_;
    std::unique_ptr<PosixFs> fs_;  // declared before the machines: outlives them
    std::unique_ptr<PosixProber> prober_;
    std::unique_ptr<PosixToucher> toucher_;
    std::unique_ptr<PosixFinalizer> finalizer_;
    std::unique_ptr<PosixReactor> reactor_;
};

}  // namespace UC::Store
