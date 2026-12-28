# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

add_executable(bench_posix_store bench_posix_store.cc)
target_link_libraries(bench_posix_store
    PRIVATE
    ucm_build_options
    ucm_v2_include
    ucm_common
    ucm_transfer_file
    ucm_store_posix_core
)
