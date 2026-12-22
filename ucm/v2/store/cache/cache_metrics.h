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

#include "metrics_api.h"

namespace UC::Store::CacheMetrics {

#define UC_REPORT(metric, value) Metrics::UpdateStats(NAME_TO_METRIC_ID(metric), value)

inline void ReportLoadBlocksOwner(double value) { UC_REPORT("cache.load.blocks.owner", value); }

inline void ReportLoadBlocksWaiter(double value) { UC_REPORT("cache.load.blocks.waiter", value); }

inline void ReportLoadBlocksReader(double value) { UC_REPORT("cache.load.blocks.reader", value); }

inline void ReportPrefetchBlocksOwner(double value)
{
    UC_REPORT("cache.prefetch.blocks.owner", value);
}

inline void ReportPrefetchBlocksWaiter(double value)
{
    UC_REPORT("cache.prefetch.blocks.waiter", value);
}

inline void ReportPrefetchBlocksReader(double value)
{
    UC_REPORT("cache.prefetch.blocks.reader", value);
}

inline void ReportPrefetchWindows(double value) { UC_REPORT("cache.prefetch.windows", value); }

inline void ReportOffloadBlocks(double value) { UC_REPORT("cache.offload.blocks", value); }

inline void ReportQuarantineSlots(double value) { UC_REPORT("cache.quarantine.slots", value); }

}  // namespace UC::Store::CacheMetrics
