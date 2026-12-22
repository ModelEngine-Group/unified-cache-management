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

#include "status/status.h"

namespace UC::Store {

class PinnedView {
public:
    PinnedView() : storage_(nullptr), contains_(NothingPinned) {}
    template <typename Container>
    PinnedView(const Container& container)
        : storage_(&container), contains_([](const void* storage, std::uint32_t slot) {
              const auto* pins = static_cast<const Container*>(storage);
              return pins->find(slot) != pins->end();
          })
    {
    }
    bool Contains(std::uint32_t slot) const { return contains_(storage_, slot); }

private:
    static bool NothingPinned(const void* /*storage*/, std::uint32_t /*slot*/) { return false; }

    const void* storage_;
    bool (*contains_)(const void*, std::uint32_t);
};

class ReplacementPolicy {
public:
    virtual ~ReplacementPolicy() = default;
    virtual Status OnSetup(std::uint32_t /*capacity*/) { return Status::Ok(); }
    virtual void OnAdmitted(std::uint32_t /*slot*/) {}
    virtual void OnTouched(std::uint32_t /*slot*/) {}
    virtual void OnReleased(std::uint32_t /*slot*/) {}
    virtual Expected<std::uint32_t> SelectVictim(PinnedView /*pinned*/) = 0;
};

}  // namespace UC::Store
