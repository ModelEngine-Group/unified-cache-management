// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#ifndef KVSTAR_RETRIEVE_CLIB_COMPUTATION_TASK_H
#define KVSTAR_RETRIEVE_CLIB_COMPUTATION_TASK_H

#include <cstdint>
#include <optional>
#include <vector>

namespace KVStar {

struct PlainTensor {
    void* data = nullptr;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
};


}



#endif