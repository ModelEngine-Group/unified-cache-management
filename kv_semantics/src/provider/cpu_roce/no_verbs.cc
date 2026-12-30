// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "device.h"

namespace kvclient::cpu_roce {
Status OpenDevice(const SourceEndpoint&, const ConnectionOptions&, std::shared_ptr<Device>&)
{
    return Status::Error(StatusCode::UNSUPPORTED, "CPU-RoCE requires a build with libibverbs");
}
}  // namespace kvclient::cpu_roce
