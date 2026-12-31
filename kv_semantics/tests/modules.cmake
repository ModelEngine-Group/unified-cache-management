# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# SPDX-License-Identifier: MIT

# Strong definitions only. A missing dependency must fail the link instead of
# silently picking up its implementation from the production archive.
add_library(kvclient_test_headers INTERFACE)
target_link_libraries(kvclient_test_headers INTERFACE kvclient_common Threads::Threads kv_logging kv_metrics)
target_include_directories(kvclient_test_headers INTERFACE
    tests ${kv_common_dirs})

function(kvclient_module_tests module)
    if(NOT module IN_LIST selected_modules)
        return()
    endif()
    cmake_parse_arguments(test "" "" "REAL;STUBS;CASES" ${ARGN})
    set(objects)
    if(test_REAL)
        add_library(kvclient_test_${module} OBJECT ${test_REAL})
        target_link_libraries(kvclient_test_${module} PRIVATE kvclient_test_headers)
        list(APPEND objects kvclient_test_${module})
    endif()
    foreach(name IN LISTS test_STUBS)
        set(target kvclient_stub_${name})
        if(NOT TARGET ${target})
            add_library(${target} OBJECT tests/stubs/${name}.cc)
            target_link_libraries(${target} PRIVATE kvclient_test_headers)
        endif()
        list(APPEND objects ${target})
    endforeach()
    if(NOT test_CASES)
        set(test_CASES link_test ut)
    endif()
    foreach(case IN LISTS test_CASES)
        set(target kvclient_${module}_${case})
        add_executable(${target} tests/${module}_${case}.cc)
        target_link_libraries(${target} PRIVATE kvclient_test_headers ${objects})
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES TIMEOUT 30 LABELS "${module};${case}")
    endforeach()
endfunction()

# Shared SDK key conversion is used by config, view and scheduler.
set(keys src/common/key_resolver.cc)
set(transport_stubs transport inflight_nodes worker write_rsp_looper)
set(instance_stubs scheduler view_manager local_view_exchange router connection_manager
                   buffer_manager ${transport_stubs})
kvclient_module_tests(common REAL src/config.cc src/common/utils/parser_common.cc ${keys})
kvclient_module_tests(router REAL src/router/router.cc)
kvclient_module_tests(view REAL src/view/view_manager.cc src/view/view_io.cc ${keys}
                      STUBS router)
kvclient_module_tests(connection REAL src/connection/connection.cc src/connection/connection_manager.cc
                      STUBS view_manager local_view_exchange router ${transport_stubs})
kvclient_module_tests(scheduler REAL src/scheduler/scheduler.cc ${kv_layout_sources} src/common/utils/parser_common.cc ${keys}
                      STUBS connection_manager view_manager local_view_exchange
                            router ${transport_stubs})
kvclient_module_tests(buffer REAL src/buffer/buffer_manager.cc ${buffer_codec_sources}
                      CASES link_test ut codec_ut protocol_ut)
kvclient_module_tests(pipeline REAL src/transport/send_pipeline.cc
                      STUBS connection_manager buffer_manager ${transport_stubs})
kvclient_module_tests(transport REAL src/transport/transport.cc src/transport/inflight_nodes.cc
                      STUBS connection_manager buffer_manager scheduler worker send_pipeline
                            write_rsp_looper completion_looper router)
kvclient_module_tests(worker REAL src/transport/worker.cc
                      STUBS transport inflight_nodes scheduler connection_manager buffer_manager
                            send_pipeline write_rsp_looper)
kvclient_module_tests(completion REAL src/transport/completion_looper.cc src/transport/write_rsp_looper.cc
                      STUBS transport inflight_nodes scheduler connection_manager buffer_manager worker)
kvclient_module_tests(instance REAL src/kv_client_instance.cc
                      STUBS config fake_provider cpu_roce_provider ${instance_stubs})
kvclient_module_tests(fake REAL src/provider/fake/fake_provider.cc ${buffer_codec_sources})

# Keep the isolated provider stub contracts separate from the real implementation.
kvclient_module_tests(cpu_roce STUBS cpu_roce_provider CASES contract_test)
kvclient_module_tests(aiv_roce STUBS aiv_roce_provider CASES contract_test)
if("aiv_roce" IN_LIST selected_modules)
    foreach(name aiv_in_die_ut)
        add_executable(kvclient_${name} tests/${name}.cc)
        target_link_libraries(kvclient_${name} PRIVATE kvclient_test_headers)
        add_test(NAME kvclient_${name} COMMAND kvclient_${name})
        set_tests_properties(kvclient_${name} PROPERTIES LABELS "aiv_roce;ut" TIMEOUT 30)
    endforeach()
endif()

if(KVCLIENT_MODULE STREQUAL "all")
    list(APPEND selected_modules sdk_stub)
    kvclient_module_tests(sdk_stub STUBS kv_client_instance config fake_provider ${instance_stubs}
                          send_pipeline completion_looper CASES link_test)
endif()

if("cpu_roce" IN_LIST selected_modules)
    function(kvclient_cpu_roce_test name)
        add_executable(kvclient_${name} tests/${name}.cc ${ARGN})
        target_link_libraries(kvclient_${name} PRIVATE kvclient_test_headers)
        add_test(NAME kvclient_${name} COMMAND kvclient_${name})
        set_tests_properties(kvclient_${name} PROPERTIES TIMEOUT 30 LABELS "cpu_roce;ut")
    endfunction()
    kvclient_cpu_roce_test(cpu_roce_ut tests/stubs/cpu_roce_appliance.cc src/buffer/buffer_manager.cc ${buffer_codec_sources} ${cpu_roce_sources})

    if(KVCLIENT_ENABLE_CPU_ROCE)
        foreach(name verbs_device_ut verbs_device_driver_ut)
            kvclient_cpu_roce_test(${name} ${cpu_roce_device})
            target_include_directories(kvclient_${name} SYSTEM PRIVATE "${IBVERBS_INCLUDE_DIR}")
        endforeach()
        # Only the driver test supplies its own verbs ABI.
        target_link_libraries(kvclient_verbs_device_ut PRIVATE "${IBVERBS_LIBRARY}")
    endif()
endif()
