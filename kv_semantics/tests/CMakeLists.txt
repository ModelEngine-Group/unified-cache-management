include(GoogleTest)

file(GLOB KV_TEST_SOURCE_FILES CONFIGURE_DEPENDS
    *.cc
    client/*.cc
    common/*.cc
    metrics/*.cc
    transport/*.cc
)

if(BUILD_KV_CLIENT_NIDS)
    # In-memory double for librdma.so, loaded by the client through dlopen and
    # linked by the tests so they can drive its failure injection surface.
    add_library(nids_abi_stub SHARED client/nids_stub/nids_stub.c)
    target_include_directories(nids_abi_stub PRIVATE
        ${KV_NIDS_ABI_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/client/nids_stub
    )
    # Variant without nids_kv_check: the client requires that symbol, so Init must fail.
    add_library(nids_abi_stub_without_check SHARED client/nids_stub/nids_stub.c)
    target_include_directories(nids_abi_stub_without_check PRIVATE
        ${KV_NIDS_ABI_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/client/nids_stub
    )
    target_compile_definitions(nids_abi_stub_without_check PRIVATE NIDS_STUB_WITHOUT_CHECK)
    # Variant without nids_kv_get_batch_integrity: the symbol is optional, so Init still
    # succeeds, but LoadAsyncWithConsistence must report UNSUPPORTED.
    add_library(nids_abi_stub_without_integrity SHARED client/nids_stub/nids_stub.c)
    target_include_directories(nids_abi_stub_without_integrity PRIVATE
        ${KV_NIDS_ABI_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/client/nids_stub
    )
    target_compile_definitions(nids_abi_stub_without_integrity PRIVATE NIDS_STUB_WITHOUT_INTEGRITY)
else()
    list(FILTER KV_TEST_SOURCE_FILES EXCLUDE REGEX "kv_client_nids_impl_test\\.cc$")
endif()

add_executable(kv.test ${KV_TEST_SOURCE_FILES})
target_include_directories(kv.test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/ds
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/common
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/client
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/trans
)
target_link_libraries(kv.test PRIVATE
    kv_client
    kv_buffer_runtime
    kv_metrics_standalone
    gtest
)

if(BUILD_KV_CLIENT_NIDS)
    target_include_directories(kv.test PRIVATE
        ${KV_NIDS_ABI_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/client/nids_stub
    )
    target_link_libraries(kv.test PRIVATE nids_abi_stub ${CMAKE_DL_LIBS})
    target_compile_definitions(kv.test PRIVATE
        NIDS_STUB_PATH="$<TARGET_FILE:nids_abi_stub>"
        NIDS_STUB_WITHOUT_CHECK_PATH="$<TARGET_FILE:nids_abi_stub_without_check>"
        NIDS_STUB_WITHOUT_INTEGRITY_PATH="$<TARGET_FILE:nids_abi_stub_without_integrity>"
    )
endif()

gtest_discover_tests(kv.test)
