# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

if(BUILD_UNIT_TESTS)
    include(GoogleTest)
    file(GLOB_RECURSE UCMSTORE_TEST_SOURCE_FILES "./case/*.cc")
    list(FILTER UCMSTORE_TEST_SOURCE_FILES EXCLUDE REGEX "/fawa_fault_asu_plugin\\.cc$")
    # The adapter fixture owns the process-wide KV backend; keep it separate from
    # AsuStore tests, whose shared backend persists across store destruction.
    list(FILTER UCMSTORE_TEST_SOURCE_FILES EXCLUDE REGEX "/ucm_metrics_backend_test\\.cc$")
    if(NOT BUILD_UCM_ASU)
        list(FILTER UCMSTORE_TEST_SOURCE_FILES EXCLUDE REGEX ".*[/\\\\]asu[/\\\\].*")
    endif()
    if(NOT TARGET dramstore)
        list(FILTER UCMSTORE_TEST_SOURCE_FILES EXCLUDE REGEX ".*[/\\\\]dram[/\\\\].*")
    endif()
    if(NOT TARGET yuanrongstore)
        list(FILTER UCMSTORE_TEST_SOURCE_FILES EXCLUDE REGEX ".*/yuanrong/.*\\.cc$")
    endif()
    add_executable(ucmstore.test ${UCMSTORE_TEST_SOURCE_FILES})
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "12" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "13")
        set_source_files_properties(case/dram/kv_protocol_test.cc
            PROPERTIES COMPILE_OPTIONS "-Wno-nonnull")
    endif()
    target_include_directories(ucmstore.test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/case)
    target_link_libraries(ucmstore.test PRIVATE
        posixstore cachestore fakestore healthbreakerstore
        gtest_main gtest gmock
    )
    if(TARGET dramstore AND TARGET drampool_core)
        target_link_libraries(ucmstore.test PRIVATE
            dramstore
            drampool_core
        )
    endif()
    if(TARGET yuanrongstore)
        target_compile_definitions(ucmstore.test PRIVATE UCM_YUANRONG_TESTING)
        target_link_libraries(ucmstore.test PRIVATE yuanrongstore)
    endif()
    if(BUILD_UCM_ASU)
        add_executable(ucm_metrics_adapter.test case/asu/ucm_metrics_backend_test.cc)
        target_link_libraries(ucm_metrics_adapter.test PRIVATE
            kv_metrics_ucm_adapter metrics infra_logger gtest_main gtest)
        gtest_discover_tests(ucm_metrics_adapter.test)
        target_link_libraries(ucmstore.test PRIVATE
            kv_metrics_ucm_adapter
            metrics
            kv_client
            buffer_pool
            trans
        )
        target_compile_definitions(ucmstore.test PRIVATE ASU_BUILD_TESTS)
        if(RUNTIME_ENVIRONMENT STREQUAL "simu")
            target_compile_definitions(ucmstore.test PRIVATE UCM_ASU_TEST_SIMU)
        endif()
        add_library(fawa_fault_asu_plugin MODULE case/asu/fawa_fault_asu_plugin.cc)
        target_compile_definitions(fawa_fault_asu_plugin PRIVATE ASU_BUILD_TESTS)
        target_include_directories(fawa_fault_asu_plugin PRIVATE ../asu/cc)
        target_link_libraries(fawa_fault_asu_plugin PRIVATE
            kv_client storeintf kv_metrics_ucm_adapter infra_logger metrics trans)
    endif()
    target_link_libraries(ucmstore.test PRIVATE delegator delegator_store)
    gtest_discover_tests(ucmstore.test)
endif()
