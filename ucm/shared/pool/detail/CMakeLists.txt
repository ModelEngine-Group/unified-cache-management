# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

add_library(offset_allocator STATIC
    offset_allocator.cc
)

target_include_directories(offset_allocator PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../..)
target_link_libraries(offset_allocator PRIVATE infra_logger)
