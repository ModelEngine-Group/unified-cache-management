# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

include(dep-fmt.cmake)
include(dep-pybind11.cmake)
if(BUILD_UNIT_TESTS)
    include(dep-googletest.cmake)
endif()
