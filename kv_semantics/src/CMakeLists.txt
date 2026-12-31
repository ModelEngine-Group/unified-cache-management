find_package(Threads REQUIRED)

add_subdirectory(common/runtime)

set(KV_LAYOUT_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/common/layout/model_config_parser.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/common/layout/model_spec.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/common/layout/model_layout.cc
)
set(KV_PARSER_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/trans
    ${CMAKE_CURRENT_SOURCE_DIR}/trans_provider
    ${CMAKE_CURRENT_SOURCE_DIR}/client
)
add_library(kv_layout OBJECT ${KV_LAYOUT_SOURCES})
target_include_directories(kv_layout
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/common/layout
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/common/utils
        ${KV_PARSER_INCLUDE_DIRS}
)
set_target_properties(kv_layout PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(kv_ns_size_tool
    ../tools/kv_ns_size_cli.cc
    client/key_resolver.cc
    common/utils/parser_common.cc
)
target_include_directories(kv_ns_size_tool PRIVATE
    ${KV_PARSER_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/common/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/common/third_party/xxhash
)
target_link_libraries(kv_ns_size_tool PRIVATE kv_layout)

file(GLOB KV_COMMON_SOURCES CONFIGURE_DEPENDS common/utils/*.cc)
file(GLOB KV_TRANSPORT_SOURCES CONFIGURE_DEPENDS
    trans/*.cc
    trans/buffer/*.cc
    trans/conn/*.cc
    trans/proto/*.cc
    trans/task/*.cc
    trans/utils/*.cc
    trans_provider/*.cc
    trans_provider/aicpu/*.cc
    trans_provider/aiv/*.cc
    trans_provider/fake/*.cc
    common/logger/*.cc
)
list(APPEND KV_TRANSPORT_SOURCES ${KV_COMMON_SOURCES})
add_library(kv_transport SHARED ${KV_TRANSPORT_SOURCES})
target_include_directories(kv_transport
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/trans
        ${CMAKE_CURRENT_SOURCE_DIR}/trans_provider
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/client
        ${CMAKE_CURRENT_SOURCE_DIR}/common/utils
        ${CMAKE_CURRENT_SOURCE_DIR}/common/ds
        ${CMAKE_CURRENT_SOURCE_DIR}/common/runtime
        ${CMAKE_CURRENT_SOURCE_DIR}/common/logger
        ${CMAKE_CURRENT_SOURCE_DIR}/trans
        ${CMAKE_CURRENT_SOURCE_DIR}/trans_provider
)
target_compile_definitions(kv_transport PRIVATE SPDLOG_FMT_EXTERNAL)
target_link_libraries(kv_transport
    PUBLIC
        pthread fmt spdlog zlibstatic kv_metrics
    PRIVATE
        kv_buffer_runtime
)

if(BUILD_KV_CLIENT_PROVIDER_AICPU)
    if(NOT DEFINED ASU_HCOMM_ROOT)
        if(DEFINED ENV{ASU_HCOMM_ROOT})
            set(ASU_HCOMM_ROOT "$ENV{ASU_HCOMM_ROOT}" CACHE PATH "Install prefix of hcomm")
        elseif(DEFINED ENV{HCOMM_ROOT})
            set(ASU_HCOMM_ROOT "$ENV{HCOMM_ROOT}" CACHE PATH "Install prefix of hcomm")
        else()
            set(ASU_HCOMM_ROOT "${ASCEND_ROOT}" CACHE PATH "Install prefix of hcomm")
        endif()
    endif()

    find_path(ASU_HCOMM_INCLUDE_DIR
        NAMES hcomm/hcomm_res.h hcomm_res.h
        HINTS
            ${ASU_HCOMM_ROOT}/include
            ${ASU_HCOMM_ROOT}/include/hcomm
            ${ASU_HCOMM_ROOT}/aarch64-linux/include
            ${ASU_HCOMM_ROOT}/aarch64-linux/include/hcomm
            ${ASU_HCOMM_ROOT}/arm64-linux/include
            ${ASU_HCOMM_ROOT}/arm64-linux/include/hcomm
        NO_DEFAULT_PATH
    )
    if(NOT ASU_HCOMM_INCLUDE_DIR)
        message(FATAL_ERROR "Cannot find hcomm_res.h under ASU_HCOMM_ROOT=${ASU_HCOMM_ROOT}")
    endif()

    find_library(ASU_HCOMM_LIB
        NAMES hcomm
        HINTS
            ${ASU_HCOMM_ROOT}/lib
            ${ASU_HCOMM_ROOT}/lib64
            ${ASU_HCOMM_ROOT}/aarch64-linux/lib
            ${ASU_HCOMM_ROOT}/aarch64-linux/lib64
            ${ASU_HCOMM_ROOT}/arm64-linux/lib
            ${ASU_HCOMM_ROOT}/arm64-linux/lib64
        NO_DEFAULT_PATH
    )
    if(NOT ASU_HCOMM_LIB)
        message(FATAL_ERROR "Cannot find libhcomm under ASU_HCOMM_ROOT=${ASU_HCOMM_ROOT}")
    endif()

    message(STATUS "ASU HCOMM include: ${ASU_HCOMM_INCLUDE_DIR}")
    message(STATUS "ASU HCOMM lib: ${ASU_HCOMM_LIB}")
    target_include_directories(kv_transport PRIVATE ${ASU_HCOMM_INCLUDE_DIR})
    target_link_libraries(kv_transport PRIVATE ${ASU_HCOMM_LIB} ${CMAKE_DL_LIBS})
    target_compile_definitions(kv_transport PRIVATE UCM_ASU_ENABLE_AICPU_PROVIDER=1)
endif()

if(BUILD_KV_CLIENT_PROVIDER_FAKE)
    target_compile_definitions(kv_transport PRIVATE UCM_ASU_ENABLE_FAKE_PROVIDER=1)
endif()

if(BUILD_KV_CLIENT_PROVIDER_AIV)
    if(NOT DEFINED KV_CLIENT_AIV_PROVIDER_ROOT)
        if(DEFINED ENV{KV_CLIENT_AIV_PROVIDER_ROOT})
            set(KV_CLIENT_AIV_PROVIDER_ROOT "$ENV{KV_CLIENT_AIV_PROVIDER_ROOT}" CACHE PATH "Install prefix of libumc.a")
        else()
            set(KV_CLIENT_AIV_PROVIDER_ROOT "" CACHE PATH "Install prefix of libumc.a")
        endif()
    endif()

    find_library(ASU_AIV_PROVIDER_LIB
        NAMES libumc.a umc
        HINTS
            ${KV_CLIENT_AIV_PROVIDER_ROOT}/lib
            ${KV_CLIENT_AIV_PROVIDER_ROOT}/lib64
        NO_DEFAULT_PATH
    )
    if(NOT ASU_AIV_PROVIDER_LIB)
        message(FATAL_ERROR "Cannot find libumc.a under KV_CLIENT_AIV_PROVIDER_ROOT=${KV_CLIENT_AIV_PROVIDER_ROOT}")
    endif()

    message(STATUS "KV AIV provider lib: ${ASU_AIV_PROVIDER_LIB}")
    target_link_libraries(kv_transport PRIVATE ${ASU_AIV_PROVIDER_LIB} ${CMAKE_DL_LIBS})
    target_compile_definitions(kv_transport PRIVATE UCM_ASU_ENABLE_AIV_PROVIDER=1)
endif()

file(GLOB_RECURSE KV_CLIENT_SOURCES CONFIGURE_DEPENDS client/*.cc)
list(APPEND KV_CLIENT_SOURCES common/layout/kv_offset_map.cc)
add_library(kv_client SHARED ${KV_CLIENT_SOURCES})
target_include_directories(kv_client
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_include_directories(kv_client
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/common/utils
        ${CMAKE_CURRENT_SOURCE_DIR}/common/ds
        ${CMAKE_CURRENT_SOURCE_DIR}/common/logger
        ${CMAKE_CURRENT_SOURCE_DIR}/common/runtime
        ${CMAKE_CURRENT_SOURCE_DIR}/client
        ${CMAKE_CURRENT_SOURCE_DIR}/common/third_party/xxhash
)
target_link_libraries(kv_client PUBLIC kv_transport pthread)
target_link_libraries(kv_client PRIVATE kv_layout kv_metrics)
target_compile_definitions(kv_client PRIVATE SPDLOG_FMT_EXTERNAL)

set_target_properties(kv_client kv_transport PROPERTIES INSTALL_RPATH "$ORIGIN")
install(TARGETS kv_client kv_transport
        LIBRARY DESTINATION "${KV_CLIENT_INSTALL_LIBDIR}" COMPONENT ucm)

install(TARGETS kv_ns_size_tool RUNTIME DESTINATION "${KV_CLIENT_INSTALL_BINDIR}" COMPONENT ucm)

if(BUILD_MOONCAKE_PLUGIN)
    # find_path skips the prefix search when its cache entry is empty.
    if(MOONCAKE_PLUGIN_INCLUDE_DIR STREQUAL "")
        unset(MOONCAKE_PLUGIN_INCLUDE_DIR CACHE)
    endif()
    find_path(MOONCAKE_PLUGIN_INCLUDE_DIR
        NAMES external_store_plugin.h
        PATH_SUFFIXES mooncake_store
        DOC "Directory containing Mooncake's external_store_plugin.h")
    if(NOT EXISTS "${MOONCAKE_PLUGIN_INCLUDE_DIR}/external_store_plugin.h")
        message(FATAL_ERROR
            "The Mooncake plugin requires external_store_plugin.h. "
            "Set MOONCAKE_PLUGIN_INCLUDE_DIR to its directory or set BUILD_MOONCAKE_PLUGIN=OFF.")
    endif()

    add_library(kvclient_mooncake_plugin SHARED mooncake/kvclient_plugin.cc)
    target_include_directories(kvclient_mooncake_plugin PRIVATE "${MOONCAKE_PLUGIN_INCLUDE_DIR}")
    target_link_libraries(kvclient_mooncake_plugin PRIVATE kv_client)
    set_target_properties(kvclient_mooncake_plugin PROPERTIES
        INSTALL_RPATH "$ORIGIN"
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN YES)
    install(TARGETS kvclient_mooncake_plugin
            LIBRARY DESTINATION "${KV_CLIENT_INSTALL_LIBDIR}" COMPONENT ucm)
    install(FILES ../kv_test/mooncake.env.example
            DESTINATION "${KV_CLIENT_INSTALL_LIBDIR}" COMPONENT ucm)
endif()
