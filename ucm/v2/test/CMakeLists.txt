# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

file(GLOB_RECURSE UCM_TEST_UT_CC_SOURCES CONFIGURE_DEPENDS "./ut/*.cc")
add_executable(ucm_v2_test ${UCM_TEST_UT_CC_SOURCES})
target_include_directories(ucm_v2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ut)
target_link_libraries(ucm_v2_test
    PRIVATE
    ucm_build_options
    ucm_v2_include
    ucm_common
    ucm_transfer_file
    ucm_transfer_memory
    ucm_store_cache_core
    ucm_store_posix_core
    ucm_proxy_core
    GTest::gtest_main
)
include(GoogleTest)
gtest_discover_tests(ucm_v2_test)

add_subdirectory(bench)
