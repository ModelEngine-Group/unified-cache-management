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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

/**
 * 设备内存分配器抽象（可移植性约束：设备能力一律接口抽象）。cpu 为普通进程内存
 * （MemoryType::HOST）；gpu/npu 为 CUDA/ACL 设备内存（MemoryType::DEVICE，读写为
 * H2D/D2H 拷贝，地址对齐 kv::kAlignmentBytes=512）
 */
class DeviceAllocator {
public:
    virtual ~DeviceAllocator() = default;

    virtual bool Allocate(std::size_t size, std::uint64_t &addr,
                          std::string &err) = 0;      // addr 512 对齐
    virtual void Deallocate(std::uint64_t addr) = 0;  // addr 为 0 时安全跳过
    virtual bool Write(std::uint64_t addr, const void *hostData, std::size_t size,
                       std::string &err) = 0;  // device 语义为 H2D
    virtual bool Read(void *hostData, std::uint64_t addr, std::size_t size, std::string &err) = 0;
    virtual bool IsDeviceMemory() const = 0;  // 决定注册 MemoryRegion 的 memoryType

    /**
     * 调用线程绑定到分配器设备（CUDA/ACL 上下文均为线程级；NIDS 后端在同一
     * 线程执行的 nids_kv_* 调用同样依赖该绑定）。绑定粘住线程，内部按需校验，
     * 重复调用开销为一次 getDevice。cpu 实现为 no-op
     */
    virtual bool EnsureThreadDevice(std::string &err)
    {
        (void)err;
        return true;
    }
};

/** 主机内存分配器（buffertype=cpu）。gpu/npu 未编入设备 SDK 时不做主机内存模拟，直接
 *  报错退出——模拟会产生"以为测通了实际没测通"的假阳性 */
class HostAllocator : public DeviceAllocator {
public:
    HostAllocator() = default;

    bool Allocate(std::size_t size, std::uint64_t &addr, std::string &err) override;
    void Deallocate(std::uint64_t addr) override;
    bool Write(std::uint64_t addr, const void *hostData, std::size_t size,
               std::string &err) override;
    bool Read(void *hostData, std::uint64_t addr, std::size_t size, std::string &err) override;
    bool IsDeviceMemory() const override;
};

/**
 * 按值缓冲类型创建分配器（真实现类在 .cc 内宏 KVC_TT_ENABLE_CUDA / KVC_TT_ENABLE_ASCEND
 * 隔离，头文件零 SDK 依赖）。未编入对应 SDK 时报错返回 nullptr，不做主机模拟（防假阳性）；
 * bufferType 取 conf 的 cpu / gpu / npu，deviceId 为设备编号（gpu/npu 须非负）
 */
std::unique_ptr<DeviceAllocator> CreateDeviceAllocator(const std::string &bufferType,
                                                       std::int32_t deviceId, std::string &err);
