# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

add_library(ucm_transfer_memory OBJECT)
target_link_libraries(ucm_transfer_memory PUBLIC ucm_build_options ucm_v2_include ucm_common)

add_subdirectory(dma)
