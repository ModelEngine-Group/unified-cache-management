// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include "transport/completion_looper.h"

namespace kvclient {

// Leave all results untouched. The Transport fixture does not submit device IO.
void CompletionLooper::Run() {}
void CompletionLooper::Backfill(const SubTaskRef&, const BatchSliceRef&) {}
void CompletionLooper::Complete(const SubTaskRef&) {}

}  // namespace kvclient
