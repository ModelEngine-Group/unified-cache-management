// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include <torch/extension.h>
#include "operator.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("hamming_score", &(kvlib::HammingScoreContiCUDA), "some comments");
}