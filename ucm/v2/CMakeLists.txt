# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

add_library(ucm_v2_include INTERFACE)
target_include_directories(ucm_v2_include INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/transfer
    ${CMAKE_CURRENT_SOURCE_DIR}/store
    ${CMAKE_CURRENT_SOURCE_DIR}/proxy
)

set(CMAKE_INSTALL_RPATH "$ORIGIN;$ORIGIN/../shared/metrics")

add_subdirectory(transfer)
add_subdirectory(store)
add_subdirectory(proxy)
if(BUILD_UNIT_TESTS)
    add_subdirectory(test)
endif()

install(
    TARGETS
    metrics
    ucm_proxy
    ucm_store_cache
    ucm_store_posix
    LIBRARY DESTINATION "ucm/_libs"
    COMPONENT ucm
)

file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/__init__.py "")
install(
    FILES
    ${CMAKE_CURRENT_BINARY_DIR}/__init__.py
    DESTINATION "ucm/_libs"
    COMPONENT ucm
)
