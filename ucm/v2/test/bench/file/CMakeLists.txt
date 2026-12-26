# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

add_executable(bench_file_io bench_file_io.cc)
target_link_libraries(bench_file_io
    PRIVATE
    ucm_build_options
    ucm_v2_include
    ucm_common
    ucm_transfer_file
)

add_executable(bench_env_io bench_env_io.cc)
target_link_libraries(bench_env_io
    PRIVATE
    ucm_build_options
    ucm_v2_include
    ucm_common
)
