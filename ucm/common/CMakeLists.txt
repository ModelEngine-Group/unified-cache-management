# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

add_library(ucm_common INTERFACE)
target_include_directories(ucm_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ucm_common INTERFACE ucm_build_options fmt::fmt)
