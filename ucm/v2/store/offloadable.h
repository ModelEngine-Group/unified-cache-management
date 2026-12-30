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
#include "type/block.h"

namespace UC::Store {

/**
 * @brief Optional capability: this Store writes complete, visible blocks
 *        from its pool down into the store below, fire-and-forget -- the
 *        demoted blocks stay servable here until eviction.
 *        Store::AsOffloadable returns this on both instances; the
 *        Prepare/Finish pair rides the scheduler process, the job method
 *        the worker process. Prepare returns the keys it windowed -- the
 *        job and the Finish operate on exactly that set.
 */
class Offloadable {
public:
    virtual ~Offloadable() = default;

    virtual Expected<std::vector<BlockId>> PrepareOffload(const std::vector<BlockId>& blockIds) = 0;
    virtual void FinishOffload(const std::vector<BlockId>& blockIds, bool success) = 0;
    virtual Status Offload(std::size_t jobId, std::vector<BlockId> blockIds) = 0;
};

}  // namespace UC::Store
