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
#ifndef KV_SEMANTICS_RUNTIME_ASCEND_BUFFER_H
#define KV_SEMANTICS_RUNTIME_ASCEND_BUFFER_H

#include "common/runtime/buffer.h"

namespace kv::runtime {

Status RegisterHostBuffer(void* host, size_t size, void** pDevice);
void UnregisterHostBuffer(void* host);

class AscendBuffer : public Buffer {
public:
    std::shared_ptr<void> MakeDeviceBuffer(size_t size) override;
    std::shared_ptr<void> MakeHostBuffer(size_t size) override;

    bool SupportsDeviceMappedHostBuffer() const override { return true; }
    std::shared_ptr<void> MakeDeviceMappedHostBuffer(size_t size) override;

    bool SupportsHostMappedDeviceBuffer() const override { return true; }
    std::shared_ptr<void> MakeHostMappedDeviceBuffer(size_t size,
                                                     void** pDevice = nullptr) override;
};

}  // namespace kv::runtime

#endif  // KV_SEMANTICS_RUNTIME_ASCEND_BUFFER_H
