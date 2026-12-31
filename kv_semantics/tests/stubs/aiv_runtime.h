// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <functional>

namespace kvclient::aiv_roce::test {

// Queue a simulated device operation behind previous work on this stream.
void Enqueue(void* stream, std::function<void()> fn);

// Fail the nth call after arming, once. Zero disables the fault.
void FailCopyAsyncOn(std::size_t nth) noexcept;
void FailAllocateOn(std::size_t nth) noexcept;

}  // namespace kvclient::aiv_roce::test
