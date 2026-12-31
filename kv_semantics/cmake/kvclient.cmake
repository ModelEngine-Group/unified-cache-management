# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# SPDX-License-Identifier: MIT

set(KVCLIENT_MODULE "all" CACHE STRING "Module to check or all")
set(modules common view router scheduler transport worker connection buffer cpu_roce aiv_roce
            cuda_roce aiv_ub aicpu_ub fake completion pipeline instance)
if(NOT KVCLIENT_MODULE STREQUAL "all" AND NOT KVCLIENT_MODULE IN_LIST modules)
    message(FATAL_ERROR "Unknown KVCLIENT_MODULE: ${KVCLIENT_MODULE}")
endif()
if(KVCLIENT_MODULE STREQUAL "all")
    set(selected_modules ${modules})
elseif(KVCLIENT_MODULE STREQUAL "transport")
    set(selected_modules transport worker pipeline completion)
else()
    set(selected_modules ${KVCLIENT_MODULE})
endif()

add_library(kvclient_common INTERFACE)
target_compile_features(kvclient_common INTERFACE cxx_std_17)
target_include_directories(kvclient_common INTERFACE include)
if(CMAKE_DL_LIBS)
    target_link_libraries(kvclient_common INTERFACE ${CMAKE_DL_LIBS})
endif()

# Each translation unit includes just one header, without a PCH or unity build.
function(kvclient_probe target)
    set(probes)
    foreach(header IN LISTS ARGN)
        string(MAKE_C_IDENTIFIER "${target}_${header}" stem)
        set(path "${CMAKE_CURRENT_BINARY_DIR}/${stem}.cc")
        file(GENERATE OUTPUT "${path}" CONTENT "#include <${header}>\n")
        list(APPEND probes "${path}")
    endforeach()
    add_library(${target} OBJECT ${probes})
    target_link_libraries(${target} PRIVATE kvclient_common)
    set_target_properties(${target} PROPERTIES UNITY_BUILD OFF DISABLE_PRECOMPILE_HEADERS ON)
endfunction()

# The common selection builds only the SDK and shared header probes.
kvclient_probe(kvclient_headers kv_client.h kv_types.h kvclient/base.h kvclient/view.h
               kvclient/transport_provider.h kvclient/fake_provider.h kvclient/unsupported_provider.h
               kvclient/memory_backend.h kvclient/cuda_roce_provider.h kvclient/aiv_ub_provider.h
               kvclient/aicpu_ub_provider.h kvclient/tasks.h kvclient/dispatch.h kvclient/wire.h)

# Check public and private headers separately for each selected module.
function(kvclient_module name public_header)
    if(NOT name IN_LIST selected_modules)
        return()
    endif()
    set(target kvclient_${name})
    kvclient_probe(${target} ${ARGN})
    target_include_directories(${target} PRIVATE src src/common)
    if(public_header)
        kvclient_probe(${target}_public kvclient/${public_header})
        add_dependencies(${target} ${target}_public)
    endif()
endfunction()

kvclient_module(view view_manager.h view/view_manager_impl.h)
kvclient_module(router router.h router/router_impl.h)
kvclient_module(scheduler scheduler.h scheduler/scheduler_impl.h)
kvclient_module(connection connection_manager.h connection/connection_manager_impl.h)
kvclient_module(buffer buffer_manager.h buffer/buffer_manager_impl.h)
kvclient_module(cpu_roce cpu_roce_provider.h provider/cpu_roce/cpu_roce_provider_impl.h
                 provider/cpu_roce/host_memory_backend.h)
kvclient_module(aiv_roce aiv_roce_provider.h provider/aiv_roce/aiv_roce_provider_impl.h
                provider/aiv_roce/device.h provider/aiv_roce/ascend_memory_backend.h)
kvclient_module(cuda_roce cuda_roce_provider.h kvclient/unsupported_provider.h)
kvclient_module(aiv_ub aiv_ub_provider.h kvclient/unsupported_provider.h)
kvclient_module(aicpu_ub aicpu_ub_provider.h kvclient/unsupported_provider.h)
if("fake" IN_LIST selected_modules)
    kvclient_probe(kvclient_fake kvclient/fake_provider.h)
endif()
kvclient_module(pipeline send_pipeline.h transport/send_pipeline_impl.h)
kvclient_module(transport transport.h transport/transport_impl.h transport/inflight_nodes.h)
# Worker and completion are private to Transport. Keep their standalone checks.
kvclient_module(worker "" transport/worker.h transport/worker_impl.h)
kvclient_module(completion "" transport/completion_looper.h transport/write_rsp_looper.h
                transport/write_rsp_looper_impl.h)
if(TARGET kvclient_transport)
    add_dependencies(kvclient_transport kvclient_worker kvclient_pipeline kvclient_completion)
endif()

kvclient_module(instance "" kv_client_instance.h)

# Keep compile-time ownership and northbound API checks independent of the library.
if(KVCLIENT_MODULE STREQUAL "all")
    add_library(kvclient_contracts OBJECT tests/contracts.cc tests/northbound.cc)
    target_include_directories(kvclient_contracts PRIVATE src src/common)
    target_link_libraries(kvclient_contracts PRIVATE kvclient_common)
    set_target_properties(kvclient_contracts PROPERTIES UNITY_BUILD OFF DISABLE_PRECOMPILE_HEADERS ON)
endif()

set(buffer_codec_sources src/buffer/kv_codec.cc src/buffer/kv_protocol.cc)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10)
    set_property(SOURCE src/buffer/kv_protocol.cc APPEND PROPERTY
                 COMPILE_OPTIONS -Wno-error=attributes)
endif()
set(cpu_roce_sources
    src/provider/cpu_roce/cpu_roce_provider.cc
    src/provider/cpu_roce/host_memory_backend.cc
    src/provider/cpu_roce/connection.cc
    src/provider/cpu_roce/send.cc
    src/provider/cpu_roce/roce_wire.cc
    src/provider/cpu_roce/roce_tcp_channel.cc)
if(KVCLIENT_ENABLE_CPU_ROCE)
    find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h REQUIRED)
    find_library(IBVERBS_LIBRARY NAMES ibverbs REQUIRED)
    set(cpu_roce_device src/provider/cpu_roce/verbs_device.cc)
else()
    set(cpu_roce_device src/provider/cpu_roce/no_verbs.cc)
endif()

set(kv_layout_sources src/common/layout/kv_offset_map.cc src/common/layout/model_layout.cc
    src/common/layout/model_config_parser.cc src/common/layout/model_spec.cc)
set(kv_common_dirs src src/common src/common/layout src/common/utils src/common/logger
    src/common/third_party/xxhash)
add_library(kv_logging STATIC src/common/logger/logger.cc src/common/logger/spdlog_logger.cc)
target_include_directories(kv_logging PUBLIC src/common/logger)
target_compile_definitions(kv_logging PUBLIC SPDLOG_FMT_EXTERNAL)
target_link_libraries(kv_logging PUBLIC ${kv_logging_deps})

if(BUILD_UNIT_TESTS OR KVCLIENT_ENABLE_AIV_ROCE OR KVCLIENT_MODULE STREQUAL "all")
    find_package(Threads REQUIRED)
endif()
if("aiv_roce" IN_LIST selected_modules AND (BUILD_UNIT_TESTS OR KVCLIENT_ENABLE_AIV_ROCE))
    add_library(kvclient_aiv_host OBJECT
        src/provider/aiv_roce/aiv_roce_provider.cc
        src/provider/aiv_roce/ascend_memory_backend.cc
        src/provider/aiv_roce/connection.cc
        src/provider/aiv_roce/send.cc)
    target_include_directories(kvclient_aiv_host PRIVATE src src/common)
    target_link_libraries(kvclient_aiv_host PRIVATE kvclient_common Threads::Threads)
    if(KVCLIENT_ENABLE_AIV_ROCE)
        include(cmake/aiv_roce.cmake)
    endif()
endif()
if(BUILD_UNIT_TESTS)
    include(tests/modules.cmake)
endif()

if(NOT KVCLIENT_MODULE STREQUAL "all")
    return()
endif()

add_library(kvclient_core OBJECT
    ${cpu_roce_sources}
    src/common/key_resolver.cc
    src/common/utils/parser_common.cc
    ${kv_layout_sources}
    src/config.cc
    src/kv_client_instance.cc
    src/router/router.cc
    src/view/view_manager.cc
    src/view/view_io.cc
    src/connection/connection.cc
    src/connection/connection_manager.cc
    src/scheduler/scheduler.cc
    src/buffer/buffer_manager.cc
    ${buffer_codec_sources}
    src/provider/fake/fake_provider.cc
    src/transport/transport.cc
    src/transport/inflight_nodes.cc
    src/transport/send_pipeline.cc
    src/transport/worker.cc
    src/transport/completion_looper.cc
    src/transport/write_rsp_looper.cc)
target_include_directories(kvclient_core PRIVATE ${kv_common_dirs})
target_link_libraries(kvclient_core PRIVATE kvclient_common Threads::Threads kv_metrics kv_logging)
set_target_properties(kvclient_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(kv_client SHARED $<TARGET_OBJECTS:kvclient_core> ${cpu_roce_device})
add_library(kvclient::kvclient ALIAS kv_client)
if(KVCLIENT_ENABLE_AIV_ROCE)
    target_compile_definitions(kvclient_core PRIVATE KVCLIENT_ENABLE_AIV_ROCE)
    target_link_libraries(kv_client PRIVATE kvclient_aiv_host kvclient_aiv_device)
    add_executable(kvclient_aiv_roundtrip examples/aiv_roundtrip.cc)
    target_include_directories(kvclient_aiv_roundtrip SYSTEM PRIVATE "${ACL_INCLUDE_DIR}")
    target_link_libraries(kvclient_aiv_roundtrip PRIVATE kv_client "${ASCENDCL_LIBRARY}")
endif()
target_include_directories(kv_client PRIVATE src src/common)
if(KVCLIENT_ENABLE_CPU_ROCE)
    target_include_directories(kv_client SYSTEM PRIVATE "${IBVERBS_INCLUDE_DIR}")
    target_link_libraries(kv_client PRIVATE "${IBVERBS_LIBRARY}")
endif()
target_link_libraries(kv_client PUBLIC kvclient_common Threads::Threads PRIVATE kv_metrics kv_logging)
set_target_properties(kv_client PROPERTIES INSTALL_RPATH "$ORIGIN")
install(TARGETS kv_client LIBRARY DESTINATION "${KV_CLIENT_INSTALL_LIBDIR}" COMPONENT ucm)
install(FILES include/kv_client.h include/kv_types.h DESTINATION include COMPONENT ucm)

if(BUILD_UNIT_TESTS OR CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # Exercise the same public headers and library that an external consumer uses.
    add_executable(kvclient_roundtrip examples/roundtrip.cc)
    target_link_libraries(kvclient_roundtrip PRIVATE kvclient::kvclient)
endif()

if(BUILD_UNIT_TESTS)
    function(kvclient_test name)
        add_executable(kvclient_${name} tests/${name}.cc)
        target_include_directories(kvclient_${name} PRIVATE ${kv_common_dirs})
        target_link_libraries(kvclient_${name} PRIVATE kv_client)
        add_test(NAME kvclient_${name} COMMAND kvclient_${name})
        set_tests_properties(kvclient_${name} PROPERTIES TIMEOUT 90)
    endfunction()
    # The disk fixture replaces only the device boundary. The SDK and provider are production objects.
    foreach(name runtime_cpu_roce qualification_faults)
        add_executable(kvclient_${name} tests/${name}.cc tests/stubs/cpu_roce_appliance.cc
                       $<TARGET_OBJECTS:kvclient_core>)
        target_link_libraries(kvclient_${name} PRIVATE kvclient_test_headers)
        add_test(NAME kvclient_${name} COMMAND kvclient_${name})
        if(KVCLIENT_ENABLE_AIV_ROCE)
            target_link_libraries(kvclient_${name} PRIVATE kvclient_aiv_host kvclient_aiv_device)
        endif()
        set_tests_properties(kvclient_${name} PROPERTIES TIMEOUT 90 LABELS cpu_roce)
    endforeach()

    # Explicitly invoked only on an isolated RDMA test network. Both processes
    # use libibverbs. The appliance never links the client or its device stub.
    if(KVCLIENT_ENABLE_CPU_ROCE)
        add_executable(kvclient_rxe_client tests/rxe_client.cc)
        target_link_libraries(kvclient_rxe_client PRIVATE kvclient::kvclient)
        add_executable(kvclient_rxe_appliance tests/rxe_appliance.cc
                       src/provider/cpu_roce/roce_wire.cc src/provider/cpu_roce/roce_tcp_channel.cc)
        target_include_directories(kvclient_rxe_appliance PRIVATE src src/common)
        target_include_directories(kvclient_rxe_appliance SYSTEM PRIVATE "${IBVERBS_INCLUDE_DIR}")
        target_link_libraries(kvclient_rxe_appliance PRIVATE kvclient_common Threads::Threads kv_metrics kv_logging
                              "${IBVERBS_LIBRARY}")
    endif()

    # Keep the actual SDK, provider, HBM ring consumer and WQE codec. Only
    # the ACL streams, hardware queue memory and storage endpoint are local.
    add_library(kvclient_aiv_fixture OBJECT tests/stubs/aiv_runtime.cc tests/stubs/aiv_kernel.cc
        tests/stubs/aiv_appliance.cc tests/stubs/cpu_roce_appliance.cc)
    target_link_libraries(kvclient_aiv_fixture PRIVATE kvclient_test_headers)
    foreach(name runtime_aiv_roce aiv_idle_flush aiv_payload_reuse)
        add_executable(kvclient_${name} tests/${name}.cc $<TARGET_OBJECTS:kvclient_core>)
        target_link_libraries(kvclient_${name} PRIVATE kvclient_test_headers
                              kvclient_aiv_host kvclient_aiv_fixture)
        if(KVCLIENT_ENABLE_AIV_ROCE)
            target_compile_definitions(kvclient_${name} PRIVATE KVCLIENT_ENABLE_AIV_ROCE)
        endif()
    endforeach()
    add_test(NAME kvclient_runtime_aiv_roce COMMAND kvclient_runtime_aiv_roce)
    set_tests_properties(kvclient_runtime_aiv_roce PROPERTIES LABELS aiv_roce TIMEOUT 90)

    kvclient_test(runtime_control)
    kvclient_test(runtime_storage)
    kvclient_test(runtime_transport)
    kvclient_test(runtime_sdk)
    kvclient_test(runtime_stress)
    kvclient_test(qualification_control)
    kvclient_test(qualification_sdk)
    kvclient_test(qualification_scale)
    set_tests_properties(kvclient_qualification_scale PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
    set_property(TEST kvclient_qualification_control kvclient_qualification_sdk
                 kvclient_qualification_scale
                 kvclient_qualification_faults APPEND PROPERTY LABELS qualification)

    add_test(NAME kvclient_roundtrip COMMAND kvclient_roundtrip "${CMAKE_CURRENT_SOURCE_DIR}/examples/host.cfg")
    set_tests_properties(kvclient_roundtrip PROPERTIES TIMEOUT 30)

    kvclient_test(runtime_observability)
    target_link_libraries(kvclient_runtime_observability PRIVATE kv_metrics)
    kvclient_test(runtime_layout)
    kvclient_test(runtime_config)
    if(KVCLIENT_ENABLE_AIV_ROCE)
        target_compile_definitions(kvclient_runtime_config PRIVATE KVCLIENT_ENABLE_AIV_ROCE)
    endif()
    set_tests_properties(kvclient_runtime_config PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                         ENVIRONMENT "KV_LOG_TO_FILE=0")
    kvclient_test(legacy_key)
endif()
