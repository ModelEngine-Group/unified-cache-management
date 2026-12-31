#pragma once

#include <cstdint>

namespace kvclient {

// 对共享内存（SendBuffer / ShareMem）中的普通 POD 字段做原子访问。
// CPU-RoCE 场景下 hostAddr 与 deviceAddr 指向同一块 DRAM，使用 GCC/Clang 内建原子操作保证可见性。
template <typename T>
inline T atomicLoadAcquire(const T* p)
{
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

template <typename T>
inline T atomicLoadRelaxed(const T* p)
{
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}

template <typename T>
inline void atomicStoreRelease(T* p, T v)
{
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

template <typename T>
inline void atomicStoreRelaxed(T* p, T v)
{
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
}

template <typename T>
inline T atomicFetchAdd(T* p, T v)
{
    return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL);
}

}  // namespace kvclient
