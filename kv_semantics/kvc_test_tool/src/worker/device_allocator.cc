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

#include "worker/device_allocator.h"
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include "kv_client.h"

// ---- 设备 SDK 头：仅宏编入时引入（可移植性约束——架构相关特性预处理宏隔离）----
#ifdef KVC_TT_ENABLE_CUDA
#include <cuda_runtime.h>
#endif
#ifdef KVC_TT_ENABLE_ASCEND
#include <acl/acl_base.h>
#include <acl/acl_rt.h>
#endif

namespace {

#if defined(KVC_TT_ENABLE_CUDA) || defined(KVC_TT_ENABLE_ASCEND)
/** 值向上对齐到 alignment 的整数倍（alignment 须为正的 2 的幂） */
std::size_t AlignUp(std::size_t value, std::size_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}
#endif

#ifdef KVC_TT_ENABLE_CUDA

// ---- CUDA 显存分配器（宏隔离）：cudaMalloc 只保证 256B 对齐，协议要求 512——超额分配一截手动
// 对齐，Deallocate 按记录的原始指针 cudaFree ----
class CudaAllocator final : public DeviceAllocator {
public:
    explicit CudaAllocator(std::int32_t deviceId) : deviceId_(deviceId) {}

    ~CudaAllocator() override
    {
        // 兜底释放（正常路径 Scheduler 已逐块 Deallocate）；释放前同样校验线程绑定
        std::string bindErr;
        (void)EnsureThreadDevice(bindErr);
        for (const auto &item : rawPtrs_) { ::cudaFree(item.second); }
    }

    bool Allocate(std::size_t size, std::uint64_t &addr, std::string &err) override
    {
        if (size == 0) {
            err = "cuda memory allocate size must be positive";
            return false;
        }
        if (!EnsureThreadDevice(err)) { return false; }
        const std::size_t allocSize = AlignUp(size, kv::kAlignmentBytes) + kv::kAlignmentBytes;
        void *raw = nullptr;
        const cudaError_t malloc = ::cudaMalloc(&raw, allocSize);
        if (malloc != cudaSuccess) {
            err = std::string("cudaMalloc failed for ") + std::to_string(size) +
                  " bytes: " + ::cudaGetErrorString(malloc);
            return false;
        }
        const std::uint64_t aligned =
            AlignUp(reinterpret_cast<std::uint64_t>(raw), kv::kAlignmentBytes);
        rawPtrs_.emplace(aligned, raw);
        addr = aligned;
        return true;
    }

    void Deallocate(std::uint64_t addr) override
    {
        const auto it = rawPtrs_.find(addr);
        if (it == rawPtrs_.end()) { return; }
        std::string bindErr;  // 释放路径尽力绑定，失败交由 cudaFree 自行报错
        (void)EnsureThreadDevice(bindErr);
        ::cudaFree(it->second);
        rawPtrs_.erase(it);
    }

    bool Write(std::uint64_t addr, const void *hostData, std::size_t size,
               std::string &err) override
    {
        if (addr == 0) {
            err = "cuda memory write address is null";
            return false;
        }
        if (size == 0) { return true; }
        if (!EnsureThreadDevice(err)) { return false; }
        const cudaError_t copy =
            ::cudaMemcpy(reinterpret_cast<void *>(static_cast<std::uintptr_t>(addr)), hostData,
                         size, cudaMemcpyHostToDevice);
        if (copy != cudaSuccess) {
            err = std::string("cudaMemcpy H2D failed: ") + ::cudaGetErrorString(copy);
            return false;
        }
        return true;
    }

    bool Read(void *hostData, std::uint64_t addr, std::size_t size, std::string &err) override
    {
        if (addr == 0) {
            err = "cuda memory read address is null";
            return false;
        }
        if (size == 0) { return true; }
        if (!EnsureThreadDevice(err)) { return false; }
        const cudaError_t copy = ::cudaMemcpy(
            hostData, reinterpret_cast<const void *>(static_cast<std::uintptr_t>(addr)), size,
            cudaMemcpyDeviceToHost);
        if (copy != cudaSuccess) {
            err = std::string("cudaMemcpy D2H failed: ") + ::cudaGetErrorString(copy);
            return false;
        }
        return true;
    }

    bool IsDeviceMemory() const override { return true; }

    bool EnsureThreadDevice(std::string &err) override
    {
        // cudaSetDevice 为线程级绑定：worker 线程 H2D/D2H 前须自行绑定（未绑线程默认 device 0，
        // deviceId 非 0 时会静默拷错卡）；同进程其他组件可能切换过 current device，故每次调用前校验
        int current = -1;
        if (::cudaGetDevice(&current) == cudaSuccess && current == deviceId_) { return true; }
        const cudaError_t set = ::cudaSetDevice(deviceId_);
        if (set != cudaSuccess) {
            err = std::string("cudaSetDevice(") + std::to_string(deviceId_) +
                  ") failed: " + ::cudaGetErrorString(set);
            return false;
        }
        return true;
    }

private:
    const std::int32_t deviceId_;
    std::unordered_map<std::uint64_t, void *> rawPtrs_;  // 对齐地址 → cudaMalloc 原始指针
};

#endif  // KVC_TT_ENABLE_CUDA

#ifdef KVC_TT_ENABLE_ASCEND

// ---- ACL NPU 内存分配器（宏隔离）：aclrtMalloc 对齐保证（大页 2MB / 普通页 64B）不保证 512，
// 与 CUDA 同款超额分配 + 手动对齐 + 原始指针记录 ----
class AclAllocator final : public DeviceAllocator {
public:
    explicit AclAllocator(std::int32_t deviceId) : deviceId_(deviceId) {}

    ~AclAllocator() override
    {
        // 兜底释放（正常路径 Scheduler 已逐块 Deallocate）；释放前同样校验线程绑定
        std::string bindErr;
        (void)EnsureThreadDevice(bindErr);
        for (const auto &item : rawPtrs_) { (void)::aclrtFree(item.second); }
    }

    bool Allocate(std::size_t size, std::uint64_t &addr, std::string &err) override
    {
        if (size == 0) {
            err = "acl npu memory allocate size must be positive";
            return false;
        }
        if (!EnsureThreadDevice(err)) { return false; }
        const std::size_t allocSize = AlignUp(size, kv::kAlignmentBytes) + kv::kAlignmentBytes;
        void *raw = nullptr;
        const aclError malloc = ::aclrtMalloc(&raw, allocSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (malloc != ACL_SUCCESS) {
            err = "aclrtMalloc failed for " + std::to_string(size) +
                  " bytes: " + std::to_string(malloc);
            return false;
        }
        const std::uint64_t aligned =
            AlignUp(reinterpret_cast<std::uint64_t>(raw), kv::kAlignmentBytes);
        rawPtrs_.emplace(aligned, raw);
        addr = aligned;
        return true;
    }

    void Deallocate(std::uint64_t addr) override
    {
        const auto it = rawPtrs_.find(addr);
        if (it == rawPtrs_.end()) { return; }
        std::string bindErr;  // 释放路径尽力绑定，失败交由 aclrtFree 自行报错
        (void)EnsureThreadDevice(bindErr);
        (void)::aclrtFree(it->second);
        rawPtrs_.erase(it);
    }

    bool Write(std::uint64_t addr, const void *hostData, std::size_t size,
               std::string &err) override
    {
        if (addr == 0) {
            err = "acl npu memory write address is null";
            return false;
        }
        if (size == 0) { return true; }
        if (!EnsureThreadDevice(err)) { return false; }
        const aclError copy =
            ::aclrtMemcpy(reinterpret_cast<void *>(static_cast<std::uintptr_t>(addr)), size,
                          hostData, size, ACL_MEMCPY_HOST_TO_DEVICE);
        if (copy != ACL_SUCCESS) {
            err = "aclrtMemcpy H2D failed: " + std::to_string(copy);
            return false;
        }
        return true;
    }

    bool Read(void *hostData, std::uint64_t addr, std::size_t size, std::string &err) override
    {
        if (addr == 0) {
            err = "acl npu memory read address is null";
            return false;
        }
        if (size == 0) { return true; }
        if (!EnsureThreadDevice(err)) { return false; }
        const aclError copy = ::aclrtMemcpy(
            hostData, size, reinterpret_cast<const void *>(static_cast<std::uintptr_t>(addr)), size,
            ACL_MEMCPY_DEVICE_TO_HOST);
        if (copy != ACL_SUCCESS) {
            err = "aclrtMemcpy D2H failed: " + std::to_string(copy);
            return false;
        }
        return true;
    }

    bool IsDeviceMemory() const override { return true; }

    bool EnsureThreadDevice(std::string &err) override
    {
        // ACL 设备上下文为线程级绑定：worker 线程 H2D/D2H 前须自行绑定，否则报 107002
        // (CONTEXT_NULL)；同进程 kv client 可能切换过 current device，故每次调用前校验
        std::int32_t current = -1;
        if (::aclrtGetDevice(&current) == ACL_SUCCESS && current == deviceId_) { return true; }
        const aclError set = ::aclrtSetDevice(deviceId_);
        if (set != ACL_SUCCESS) {
            err =
                "aclrtSetDevice(" + std::to_string(deviceId_) + ") failed: " + std::to_string(set);
            return false;
        }
        return true;
    }

private:
    const std::int32_t deviceId_;
    std::unordered_map<std::uint64_t, void *> rawPtrs_;  // 对齐地址 → aclrtMalloc 原始指针
};

#endif  // KVC_TT_ENABLE_ASCEND

}  // namespace

bool HostAllocator::Allocate(std::size_t size, std::uint64_t &addr, std::string &err)
{
    if (size == 0) {
        err = "host memory allocate size must be positive";
        return false;
    }
    void *ptr = std::malloc(size);
    if (ptr == nullptr) {
        err = "host memory allocate failed for " + std::to_string(size) + " bytes";
        return false;
    }
    addr = reinterpret_cast<std::uint64_t>(ptr);
    return true;
}

void HostAllocator::Deallocate(std::uint64_t addr)
{
    if (addr == 0) { return; }
    std::free(reinterpret_cast<void *>(static_cast<std::uintptr_t>(addr)));
}

bool HostAllocator::Write(std::uint64_t addr, const void *hostData, std::size_t size,
                          std::string &err)
{
    if (addr == 0) {
        err = "host memory write address is null";
        return false;
    }
    if (size != 0) {
        std::memcpy(reinterpret_cast<void *>(static_cast<std::uintptr_t>(addr)), hostData, size);
    }
    return true;
}

bool HostAllocator::Read(void *hostData, std::uint64_t addr, std::size_t size, std::string &err)
{
    if (addr == 0) {
        err = "host memory read address is null";
        return false;
    }
    if (size != 0) {
        std::memcpy(hostData, reinterpret_cast<const void *>(static_cast<std::uintptr_t>(addr)),
                    size);
    }
    return true;
}

bool HostAllocator::IsDeviceMemory() const { return false; }

std::unique_ptr<DeviceAllocator> CreateDeviceAllocator(const std::string &bufferType,
                                                       std::int32_t deviceId, std::string &err)
{
    if (bufferType == "cpu") { return std::make_unique<HostAllocator>(); }
    if (bufferType == "gpu") {
        if (deviceId < 0) {
            err = "deviceid must be >= 0 when buffertype=gpu";
            return nullptr;
        }
#ifdef KVC_TT_ENABLE_CUDA
        return std::make_unique<CudaAllocator>(deviceId);
#else
        // 不做主机内存模拟（防假阳性，策略见 device_allocator.h）
        err =
            "buffertype=gpu requires KVC_TT_ENABLE_CUDA build "
            "(rebuild with -DKVC_TT_ENABLE_CUDA=ON); host-memory simulation is removed, "
            "use buffertype=cpu for host-memory testing";
        return nullptr;
#endif
    }
    if (bufferType == "npu") {
        if (deviceId < 0) {
            err = "deviceid must be >= 0 when buffertype=npu";
            return nullptr;
        }
#ifdef KVC_TT_ENABLE_ASCEND
        return std::make_unique<AclAllocator>(deviceId);
#else
        // 不做主机内存模拟（防假阳性，策略见 device_allocator.h）
        err =
            "buffertype=npu requires KVC_TT_ENABLE_ASCEND build "
            "(rebuild with -DKVC_TT_ENABLE_ASCEND=ON -DKVC_TT_ASCEND_ROOT=<CANN dir>, "
            "or bash scripts/build-kv-link.sh --mode npu); host-memory simulation is removed, "
            "use buffertype=cpu for host-memory testing";
        return nullptr;
#endif
    }
    err = "invalid buffertype '" + bufferType + "', expect cpu, gpu or npu";
    return nullptr;
}
