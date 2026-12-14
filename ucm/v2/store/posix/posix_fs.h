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

#include "posix_block_ops.h"
#include "posix_layout.h"
#include "status/status.h"

namespace UC::Store {

class PosixFs : public PosixBlockOps {
public:
    PosixFs(std::string uniqueId, std::vector<std::string> roots, std::size_t shardBytes,
            bool suffixMode, bool ioDirect);
    Status Bootstrap() const;
    bool Exists(const BlockId& blockId) const override;
    void Touch(const BlockId& blockId) const override;
    void Remove(const BlockId& blockId, bool active) const override;
    void Stabilize(const BlockId& blockId) const override;
    Expected<int32_t> Open(const BlockId& blockId, bool active) const override;

private:
    PosixLayout layout_;
    bool ioDirect_;
};

}  // namespace UC::Store
