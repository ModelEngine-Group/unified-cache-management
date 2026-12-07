# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

add_library(trans STATIC
    simu_device.cc
    simu_buffer.cc
    simu_event.cc
    simu_stream.cc
)
target_link_libraries(trans PUBLIC
    fmt
)
