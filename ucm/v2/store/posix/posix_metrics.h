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

namespace UC::Store::PosixMetrics {

#define UC_REPORT(metric, value) Metrics::UpdateStats(NAME_TO_METRIC_ID(metric), value)

inline void ReportFinalizePending(double value) { UC_REPORT("posix.finalize.pending", value); }

inline void ReportFinalizeBatch(double value) { UC_REPORT("posix.finalize.batch", value); }

inline void ReportOpenPending(double value) { UC_REPORT("posix.open.pending", value); }

inline void ReportOpenBatch(double value) { UC_REPORT("posix.open.batch", value); }

inline void ReportOpenTimeouts(double value) { UC_REPORT("posix.open.timeouts", value); }

inline void ReportJobOk(double value) { UC_REPORT("posix.job.ok", value); }

inline void ReportTouchPending(double value) { UC_REPORT("posix.touch.pending", value); }

inline void ReportTouchBatch(double value) { UC_REPORT("posix.touch.batch", value); }

inline void ReportTouchFailed(double value) { UC_REPORT("posix.touch.failed", value); }

inline void ReportLookupTimeouts(double value) { UC_REPORT("posix.lookup.timeouts", value); }

inline void ReportLookupStalled(double value) { UC_REPORT("posix.lookup.stalled", value); }

inline void ReportTouchTimeouts(double value) { UC_REPORT("posix.touch.timeouts", value); }

inline void ReportTouchStalled(double value) { UC_REPORT("posix.touch.stalled", value); }

inline void ReportFinalizeTimeouts(double value) { UC_REPORT("posix.finalize.timeouts", value); }

inline void ReportFinalizeStalled(double value) { UC_REPORT("posix.finalize.stalled", value); }

inline void ReportStabilizeFailed(double value) { UC_REPORT("posix.stabilize.failed", value); }

inline void ReportRemoveFailed(double value) { UC_REPORT("posix.remove.failed", value); }

}  // namespace UC::Store::PosixMetrics
