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

#include <cstddef>
#include <cstdint>
#include <vector>
#include "posix_executor.h"
#include "posix_router.h"
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {

/**
 * @brief Probe machine: carries the callers' existence queries to the
 *        storage, scattered across a resident workforce of its own.
 *
 * @note Threading contract: the walks are safe from any number of
 *       threads; Setup and destruction are externally serialized, and no
 *       walk may be in flight when destruction begins. A probe hung on an
 *       unresponsive root delays the join until it returns.
 * @note A walk that outruns its deadline is abandoned mid-flight and
 *       reports the conservative verdict: every miss, nothing verified.
 */
class PosixProber {
public:
    /**
     * @brief Adopts the router's operations seam it serves.
     * @note The router must outlive this machine; never throws.
     */
    explicit PosixProber(PosixRouter::Ops ops) noexcept;
    /**
     * @brief Joins the workforce: the executor member's own destructor
     *        does the joining.
     */
    ~PosixProber() = default;

    /**
     * @brief Assembles the probe workforce.
     *
     * @param threads Lane count of the workforce; every walk lands on the
     *                lanes and the caller only waits.
     * @param opTimeoutMs Deadline of every walk in ms; 0 walks undeadlined.
     *
     * @return Status of the assembly; a failed Setup leaves the machine
     *         without a workforce and retryable.
     */
    Status Setup(std::size_t threads, std::uint64_t opTimeoutMs);
    /**
     * @brief Reports the existence verdict of every block, front to back.
     *
     * @return The per-index verdicts (1 hit, 0 miss).
     */
    std::vector<std::uint8_t> ProbeAll(const std::vector<BlockId>& blockIds);
    /**
     * @brief Reports the end of the leading run of consecutive hits,
     *        front to back, stopping at the first miss.
     *
     * @return The largest index of the run, -1 when nothing hits.
     */
    std::int64_t ProbeOnPrefix(const std::vector<BlockId>& blockIds);
    /**
     * @brief Reports the deepest hit, walking back to front and stopping
     *        at the first one.
     *
     * @return The largest index among all hit blocks, -1 when nothing
     *         hits.
     */
    std::int64_t ProbeOnReverse(const std::vector<BlockId>& blockIds);

private:
    PosixRouter::Ops ops_;    // declared first: the bound router outlives this machine
    PosixExecutor executor_;  // this machine's own probe workforce
};

}  // namespace UC::Store
