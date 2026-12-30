// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/aiv_roce_provider.h"
#include "provider/aiv_roce/device.h"
#include "stubs/check_provider.h"

int main()
{
    std::unique_ptr<kvclient::TransportProvider> backend =
        std::make_unique<kvclient::AivRoceProvider>();
    kvclient::test::CheckProvider(*backend);
    kvclient::AivSender sender;
    sender.Run(nullptr, 0, {});
}
