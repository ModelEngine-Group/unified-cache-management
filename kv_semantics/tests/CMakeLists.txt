include(GoogleTest)

file(GLOB KV_TEST_SOURCE_FILES CONFIGURE_DEPENDS
    *.cc
    client/*.cc
    common/*.cc
    metrics/*.cc
    transport/*.cc
)
add_executable(kv.test ${KV_TEST_SOURCE_FILES})
target_include_directories(kv.test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/layout
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/ds
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/common
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/client
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/trans
    ${CMAKE_CURRENT_SOURCE_DIR}/../agent/include
)
target_link_libraries(kv.test PRIVATE
    kv_client
    kv_buffer_runtime
    kv_metrics_standalone
    gtest
)
gtest_discover_tests(kv.test)

if(TARGET kvclient_mooncake_plugin AND BUILD_KV_CLIENT_PROVIDER_FAKE AND RUNTIME_ENVIRONMENT STREQUAL "simu")
    set(MOONCAKE_BUILD_DIR "" CACHE PATH "Matching Mooncake Store build for the plugin integration test")
    if(MOONCAKE_BUILD_DIR)
        add_subdirectory(mooncake)
    endif()
endif()
