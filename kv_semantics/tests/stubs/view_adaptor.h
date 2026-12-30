// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <stdexcept>
#include "view/view_manager_impl.h"

namespace test {

// Keep protocol simulation behind the same per-source interface as the real adaptors.
struct FakeViewAdaptor final : kvclient::ViewAdaptor {
    kvclient::SourceView next{};
    std::optional<std::uint64_t> previousEpoch;
    std::string lastIp;
    std::size_t calls{};
    bool throwOnRead{};

    kvclient::Status GetAllView(const kvclient::NodeEndpoint& endpoint,
                                std::optional<std::uint64_t> previous,
                                kvclient::SourceView& out) override
    {
        ++calls;
        lastIp = endpoint.ip;
        previousEpoch = previous;
        if (throwOnRead) { throw std::runtime_error("source unavailable"); }
        out = next;
        return kvclient::Status::OK();
    }
};

}  // namespace test
