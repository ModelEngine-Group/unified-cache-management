// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#ifndef UCM_SPARSE_KVSTAR_RETRIEVE_MEMORY_H
#define UCM_SPARSE_KVSTAR_RETRIEVE_MEMORY_H

#include <cstddef>
#include <memory>

namespace KVStar {

class Memory {
public:
    static bool Aligned(const size_t size) { return size % _alignment == 0;}
    static size_t Align(const size_t size) { return (size + _alignment - 1) / _alignment * _alignment; }
    static std::shared_ptr<void> Alloc(const size_t size);
    static std::shared_ptr<void> AllocAlign(const size_t size);

private:
    static constexpr size_t _alignment{4096};
};
}


#endif //UCM_SPARSE_KVSTAR_RETRIEVE_MEMORY_H