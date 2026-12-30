# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# SPDX-License-Identifier: MIT

add_executable(kvclient_components_gtest
    client/parser_common_test.cc
    common/kv_offset_map_test.cc
    common/model_spec_test.cc
    common/spsc_ring_queue_test.cc
    transport/kv_protocol_test.cc)
target_include_directories(kvclient_components_gtest PRIVATE
    ../src ../src/common ../src/common/ds ../src/common/layout ../src/common/utils)
target_link_libraries(kvclient_components_gtest PRIVATE kv_client GTest::gtest_main)
add_test(NAME kvclient_components_gtest COMMAND kvclient_components_gtest)
set_tests_properties(kvclient_components_gtest PROPERTIES LABELS "common;ut" TIMEOUT 90)

add_executable(kvclient_metrics_gtest metrics/standalone_metrics_test.cc)
target_compile_features(kvclient_metrics_gtest PRIVATE cxx_std_17)
target_link_libraries(kvclient_metrics_gtest PRIVATE
    kv_metrics_standalone kv_metrics GTest::gtest_main)
add_test(NAME kvclient_metrics_gtest COMMAND kvclient_metrics_gtest)
set_tests_properties(kvclient_metrics_gtest PROPERTIES LABELS "metrics;ut" TIMEOUT 90)

if(TARGET kvclient_mooncake_plugin AND BUILD_KV_CLIENT_PROVIDER_FAKE AND RUNTIME_ENVIRONMENT STREQUAL "simu")
    set(MOONCAKE_BUILD_DIR "" CACHE PATH "Matching Mooncake Store build for the plugin integration test")
    if(MOONCAKE_BUILD_DIR)
        add_subdirectory(mooncake)
    endif()
endif()
