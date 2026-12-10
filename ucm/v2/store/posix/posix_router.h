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

#include <functional>
#include "posix_config.h"
#include "posix_layout.h"
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {

class PosixRouter {
public:
    Status Setup(const PosixConfig& config);
    /* The machine-facing seam: the router's calls as injectable functions.
     * The bound router must outlive every machine holding its ops. */
    struct Ops {
        std::function<bool(const BlockId&)> exists;
        std::function<void(const BlockId&)> touch;
        std::function<void(const BlockId&)> stabilize;
        std::function<void(const BlockId&, bool)> remove;
        std::function<Expected<std::int32_t>(const BlockId&, bool)> open;
    };

    /* Binds the seam onto this router. */
    Ops MakeOps() const;

private:
    Status BootstrapRoots();
    const std::string& RootOf(const BlockId& blockId) const;
    bool Exists(const BlockId& blockId) const;
    void Touch(const BlockId& blockId) const;
    void Stabilize(const BlockId& blockId) const;
    void Remove(const BlockId& blockId, bool active) const;
    Expected<int32_t> Open(const BlockId& blockId, bool active) const;

    std::vector<std::string> roots_;
    bool odirect_;
    PosixLayout layout_;
};

}  // namespace UC::Store
