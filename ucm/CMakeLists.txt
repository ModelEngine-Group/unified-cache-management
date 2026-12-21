# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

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