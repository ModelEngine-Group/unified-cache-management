if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # 独立编译模式：作为顶层 project 处理
    cmake_minimum_required(VERSION 3.18)
    project(kv_semantics LANGUAGES C CXX VERSION 1.0.0)

    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

    set(RUNTIME_ENVIRONMENT "ascend" CACHE STRING "runtime: simu, ascend, or cuda.")
    option(BUILD_UNIT_TESTS "build kv_semantics unit tests." OFF)
    option(DOWNLOAD_DEPENDENCE "download deps via FetchContent." ON)

    set(FLAGS_PUBLIC "-Wall -Werror -fPIC -Wl,-z,relro,-z,now")
    set(FLAGS_DEBUG "-O0 -g")
    set(FLAGS_RELEASE "-s -O2 -fstack-protector-strong -D_FORTIFY_SOURCE=2")
    string(TOLOWER "${CMAKE_BUILD_TYPE}" CMAKE_BUILD_TYPE_LOWER)
    if(CMAKE_BUILD_TYPE_LOWER STREQUAL "debug")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FLAGS_PUBLIC} ${FLAGS_DEBUG}")
    else()
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FLAGS_PUBLIC} ${FLAGS_RELEASE}")
    endif()

    list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake/vendor)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/vendor/dep-fmt.cmake)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/vendor/dep-spdlog.cmake)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/vendor/dep-zlib.cmake)
    if(BUILD_UNIT_TESTS)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/vendor/dep-googletest.cmake)
        enable_testing()
    endif()
endif()

option(BUILD_KV_CLIENT_PROVIDER_AICPU "Build KV AICPU trans provider" OFF)
option(BUILD_KV_CLIENT_PROVIDER_FAKE "Build KV fake trans provider" ON)
option(BUILD_KV_CLIENT_PROVIDER_AIV "Build KV AIV trans provider (requires external libumc.a)" OFF)

# NIDS backend: resolves the librdma.so C ABI at runtime, so it needs no link
# dependency beyond libdl and is enabled by default.
option(BUILD_KV_CLIENT_NIDS "Build the KV NIDS (librdma.so) client backend" ON)
set(KV_NIDS_ABI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nids_abi" CACHE PATH
    "Directory holding the vendored NIDS KV C ABI headers (nids_kv_abi.h).")
if(BUILD_KV_CLIENT_NIDS AND NOT EXISTS "${KV_NIDS_ABI_DIR}/nids_kv_abi.h")
    message(FATAL_ERROR
        "BUILD_KV_CLIENT_NIDS requires nids_kv_abi.h under KV_NIDS_ABI_DIR=${KV_NIDS_ABI_DIR} "
        "(vendored copy: kv_semantics/third_party/nids_abi); pass -DBUILD_KV_CLIENT_NIDS=OFF "
        "to build without the NIDS backend")
endif()

if(RUNTIME_ENVIRONMENT STREQUAL "cuda" AND
   (NOT BUILD_KV_CLIENT_PROVIDER_FAKE OR BUILD_KV_CLIENT_PROVIDER_AICPU OR
    BUILD_KV_CLIENT_PROVIDER_AIV))
    message(FATAL_ERROR
        "KvClient CUDA runtime requires the fake provider with AICPU and AIV disabled.")
endif()

add_subdirectory(metrics)
add_subdirectory(src)

if(BUILD_UNIT_TESTS)
    add_subdirectory(tests)
endif()

add_subdirectory(kv_test)
