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
#include <cstdint>
#include <vector>
#include "replacement_policy.h"
#include "replacement_policy_registry.h"

namespace UC::Store {

class ClockReplacementPolicy : public ReplacementPolicy {
protected:
    Status OnSetup(std::uint32_t capacity) override
    {
        referenced_.assign(capacity, 0);
        committed_.assign(capacity, 0);
        capacity_ = capacity;
        hand_ = 0;
        return Status::Ok();
    }
    void OnAdmitted(std::uint32_t slot) override
    {
        committed_[slot] = 1;
        referenced_[slot] = 1;
    }
    void OnTouched(std::uint32_t slot) override { referenced_[slot] = 1; }
    void OnReleased(std::uint32_t slot) override { committed_[slot] = 0; }
    Expected<std::uint32_t> SelectVictim(PinnedView pinned) override
    {
        for (std::uint32_t scanned = 0; scanned < 2 * capacity_; ++scanned) {
            const std::uint32_t slot = hand_;
            hand_ = (hand_ + 1 == capacity_) ? 0 : hand_ + 1;
            if (!committed_[slot]) { continue; }
            if (pinned.Contains(slot)) { continue; }
            if (referenced_[slot]) {
                referenced_[slot] = 0;
                continue;
            }
            return slot;
        }
        return Status::NoSpace();
    }

private:
    std::uint32_t capacity_{0};
    std::uint32_t hand_{0};
    std::vector<std::uint8_t> committed_;
    std::vector<std::uint8_t> referenced_;
};

UC_STORE_REGISTER_REPLACEMENT_POLICY(ClockReplacementPolicy, "clock")

}  // namespace UC::Store
