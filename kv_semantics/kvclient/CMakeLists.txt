cmake_minimum_required(VERSION 3.18)
project(kvclient_contracts LANGUAGES CXX)

# Standalone only. Does not configure any production/provider dependencies.
set(KVCLIENT_MODULE "all" CACHE STRING "Module to check or all")
set(modules common view router scheduler transport worker connection buffer cpu npu completion pipeline instance)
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

# Keep both SDK headers together and separate from the production 8-byte SDK.
set(sdk_input "${CMAKE_CURRENT_SOURCE_DIR}/../include")
set(sdk16 "${CMAKE_CURRENT_BINARY_DIR}/sdk16")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${sdk_input}/kv_types.h")
file(READ "${sdk_input}/kv_types.h" types)
set(key_decl "constexpr std::size_t kCacheKeySizeBytes = ")
string(REPLACE "${key_decl}8;" "${key_decl}16;" types16 "${types}")
if(NOT types16 MATCHES "kCacheKeySizeBytes = 16;")
    message(FATAL_ERROR "Unknown SDK key declaration. Review the northbound contract.")
endif()

configure_file("${sdk_input}/kv_client.h" "${sdk16}/kv_client.h" COPYONLY)
file(GENERATE OUTPUT "${sdk16}/kv_types.h" CONTENT "${types16}")

add_library(kvclient_common INTERFACE)
target_compile_features(kvclient_common INTERFACE cxx_std_17)
target_include_directories(kvclient_common INTERFACE include "${sdk16}")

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
               kvclient/transport_provider.h kvclient/tasks.h kvclient/dispatch.h kvclient/wire.h)

# Check public and private headers separately for each selected module.
function(kvclient_module name public_header)
    if(NOT name IN_LIST selected_modules)
        return()
    endif()
    set(target kvclient_${name})
    kvclient_probe(${target} ${ARGN})
    target_include_directories(${target} PRIVATE src)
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
kvclient_module(cpu cpu_provider.h provider/cpu/cpu_provider_impl.h)
kvclient_module(npu npu_provider.h provider/npu/npu_provider_impl.h provider/npu/device.h)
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

# All checks compile to objects. No module definitions or runtime dependencies are required.
if(KVCLIENT_MODULE STREQUAL "all")
    add_library(kvclient_contracts OBJECT tests/contracts.cc tests/northbound.cc)
    target_include_directories(kvclient_contracts PRIVATE src)
    target_link_libraries(kvclient_contracts PRIVATE kvclient_common)
    set_target_properties(kvclient_contracts PROPERTIES UNITY_BUILD OFF DISABLE_PRECOMPILE_HEADERS ON)
endif()
