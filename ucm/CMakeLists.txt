# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

if(UCM_MAJOR_VERSION STREQUAL "")
add_subdirectory(shared)
add_subdirectory(transport)
add_subdirectory(integration)
if(BUILD_UCM_STORE)
    add_subdirectory(store)
endif()
if(BUILD_UCM_SPARSE)
    add_subdirectory(sparse)
    add_subdirectory(sandbox)
endif()
return()
endif()

add_library(ucm_build_options INTERFACE)
target_compile_options(ucm_build_options INTERFACE
    -Wall -Werror
    $<$<CONFIG:Debug>:-O0;-g>
    $<$<CONFIG:Release>:-O2;-fstack-protector-strong;-D_FORTIFY_SOURCE=2>)
target_link_options(ucm_build_options INTERFACE
    -Wl,-z,relro,-z,now
    $<$<CONFIG:Release>:-s>)

add_subdirectory(shared/vendor)
add_subdirectory(common)
add_subdirectory(shared/infra/logger)
add_subdirectory(shared/metrics)

if(UCM_MAJOR_VERSION STREQUAL "2")
    add_subdirectory(v2)
endif()
