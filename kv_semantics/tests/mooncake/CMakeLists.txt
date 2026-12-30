# The host-side ExternalStoreBackend headers are available in the Mooncake source tree.
load_cache("${MOONCAKE_BUILD_DIR}" READ_WITH_PREFIX host_ CMAKE_HOME_DIRECTORY yaLanTingLibs_SOURCE_DIR)
set(store_include "${host_CMAKE_HOME_DIRECTORY}/mooncake-store/include")
if(NOT EXISTS "${store_include}/storage/external/external_store_backend.h")
    message(FATAL_ERROR "MOONCAKE_BUILD_DIR must refer to a configured Mooncake build with ExternalStoreBackend")
endif()
# Re-resolve both paths when an SDK build switches to a different Mooncake build.
unset(mooncake_test_store CACHE)
unset(mooncake_test_ylt CACHE)
find_library(mooncake_test_store NAMES mooncake_store
    PATHS "${MOONCAKE_BUILD_DIR}/mooncake-store/src" NO_DEFAULT_PATH REQUIRED)
find_path(mooncake_test_ylt NAMES ylt/util/tl/expected.hpp HINTS "${host_yaLanTingLibs_SOURCE_DIR}/include" REQUIRED)
find_package(glog REQUIRED)

set(KVCLIENT_CONFIG_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
configure_file(provider.conf.in provider.conf @ONLY)
add_executable(kvclient_mooncake_plugin_test plugin_round_trip_test.cc)
target_compile_features(kvclient_mooncake_plugin_test PRIVATE cxx_std_20)
target_include_directories(kvclient_mooncake_plugin_test SYSTEM PRIVATE
    "${store_include}"
    "${store_include}/cachelib_memory_allocator"
    "${store_include}/cachelib_memory_allocator/include"
    "${store_include}/cachelib_memory_allocator/fake_include"
    "${mooncake_test_ylt}"
    "${mooncake_test_ylt}/ylt/thirdparty"
    "${mooncake_test_ylt}/ylt/standalone")
target_link_libraries(kvclient_mooncake_plugin_test PRIVATE "${mooncake_test_store}" GTest::gtest_main glog::glog ${CMAKE_DL_LIBS})
target_compile_definitions(kvclient_mooncake_plugin_test PRIVATE
    KVCLIENT_MOONCAKE_PLUGIN="$<TARGET_FILE:kvclient_mooncake_plugin>"
    KVCLIENT_TEST_CONFIG="${CMAKE_CURRENT_BINARY_DIR}/provider.conf")
add_dependencies(kvclient_mooncake_plugin_test kvclient_mooncake_plugin)
gtest_discover_tests(kvclient_mooncake_plugin_test)
