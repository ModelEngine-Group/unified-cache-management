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

#include "type/types.h"

namespace UC::Cache2 {

/* Dump start/finish signals so a queued block delete can wait out the write
 * that was already in flight, and skip a write that started later.
 *
 * Reserve before the task is visible to the consumer. Publish only after the
 * queue accepts it; that is what may cancel a delete. Withdraw a reservation
 * when the queue rejects the task, without cancelling a delete. */
class DumpLifecycle {
public:
    virtual ~DumpLifecycle() = default;
    virtual void OnDumpReserved(const Detail::BlockId& blockId) = 0;
    virtual void OnDumpPublished(const Detail::BlockId& blockId) = 0;
    virtual void OnDumpWithdrawn(const Detail::BlockId& blockId) = 0;
    virtual void OnDumpSettled(const Detail::BlockId& blockId) = 0;
};

}  // namespace UC::Cache2
