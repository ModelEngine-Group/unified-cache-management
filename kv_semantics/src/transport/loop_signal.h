// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>

namespace kvclient {

// A coalesced notification survives the interval between an empty scan and
// entering the wait. Each signal has a single consumer.
class LoopSignal {
public:
    void Notify()
    {
        std::lock_guard<std::mutex> guard(lock_);
        if (!changed_) {
            changed_ = true;
            wake_.notify_one();
        }
    }

    void Wait()
    {
        std::unique_lock<std::mutex> guard(lock_);
        // A bounded fallback also covers integration with a producer that
        // publishes a Task to the registry after issuing its first command.
        wake_.wait_for(guard, std::chrono::milliseconds(10), [&] { return changed_; });
        changed_ = false;
    }

private:
    std::mutex lock_;
    std::condition_variable wake_;
    bool changed_{};
};

}  // namespace kvclient
