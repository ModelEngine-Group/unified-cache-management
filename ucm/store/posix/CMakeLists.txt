# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

file(GLOB_RECURSE UCM_POSIX_STORE_CC_SOURCE_FILES "./cc/*.cc")
add_library(posixstore SHARED ${UCM_POSIX_STORE_CC_SOURCE_FILES})
target_include_directories(posixstore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cc)
target_link_libraries(posixstore PUBLIC storeintf infra_logger metrics)
set_target_properties(posixstore PROPERTIES
    INSTALL_RPATH "$ORIGIN/../../shared/metrics"
)
if(BUILD_UNIT_TESTS)
    target_compile_definitions(posixstore PUBLIC UCM_ENABLE_TEST_HOOKS)
endif()

file(RELATIVE_PATH INSTALL_REL_PATH ${UCM_ROOT_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
install(TARGETS posixstore LIBRARY DESTINATION ${INSTALL_REL_PATH} COMPONENT ucm)
