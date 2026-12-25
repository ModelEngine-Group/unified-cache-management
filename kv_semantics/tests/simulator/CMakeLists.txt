# MIT License
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

cmake_minimum_required(VERSION 3.16)
project(KVClusterSimulator LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
find_package(Threads REQUIRED)
find_package(nlohmann_json REQUIRED)

add_library(kv_process STATIC src/Process.cc)
target_include_directories(kv_process PUBLIC include)
target_link_libraries(kv_process PUBLIC nlohmann_json::nlohmann_json Threads::Threads)

function(add_agent_process target source)
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE ../../agent/include include)
    target_link_libraries(${target} PRIVATE kv_process ${CMAKE_DL_LIBS})
endfunction()

add_agent_process(kv-osd-agent-worker src/OSDAgentWorker.cc)
add_library(kv_cluster_simulator STATIC src/KVCluster.cc src/KVNode.cc src/KVNetworkFault.cc src/CephAdminAdapter.cc)
target_include_directories(kv_cluster_simulator PUBLIC include)
target_link_libraries(kv_cluster_simulator PRIVATE kv_process)
add_dependencies(kv_cluster_simulator kv-osd-agent-worker)

include(CTest)
if(BUILD_TESTING)
    find_package(GTest REQUIRED)
    add_agent_process(kv-client-agent-worker src/ClientAgentWorker.cc)
    function(add_agent_test target)
        add_executable(${target} ${ARGN})
        target_include_directories(${target} PRIVATE include ../agent)
        target_link_libraries(${target} PRIVATE GTest::Main kv_cluster_simulator kv_process)
        add_dependencies(${target} kv-client-agent-worker)
    endfunction()

    add_library(simulator_fake_agent SHARED ../fake_agent/simulator_fake_agent.cc)
    target_include_directories(simulator_fake_agent PRIVATE ../../agent/include)
    add_agent_test(kv_cluster_simulator_test tests/kv_cluster_simulator_test.cc)
    target_compile_definitions(kv_cluster_simulator_test PRIVATE SIMULATOR_FAKE_AGENT_LIB="$<TARGET_FILE:simulator_fake_agent>")
    add_dependencies(kv_cluster_simulator_test simulator_fake_agent)
    add_test(NAME kv_cluster_simulator_test COMMAND kv_cluster_simulator_test)

    set_tests_properties(kv_cluster_simulator_test PROPERTIES LABELS unit TIMEOUT 60)

    set(KV_AGENT_LIBRARY "" CACHE FILEPATH "Agent library for real MON tests")
    if(KV_AGENT_LIBRARY)
        include(GoogleTest)
        set(sources
            ../agent/agent_control_plane_test.cc
            ../agent/agent_concurrency_test.cc)
        set(launcher "${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/ceph/run-kv-agent-cases.sh")
        add_agent_test(agent_control_plane_test ${sources})

        # CTest invokes the launcher with one exact GTest filter and one fresh MON.
        gtest_add_tests(TARGET "${launcher}" SOURCES ${sources}
            EXTRA_ARGS "$<TARGET_FILE:agent_control_plane_test>" TEST_LIST cases)
        foreach(case IN LISTS cases)
            if(case MATCHES "^AgentControlPlaneTest[.]")
                set(labels functional)
            elseif(case MATCHES "^AgentRecoveryTest[.]")
                set(labels "recovery;slow")
            elseif(case MATCHES "^AgentNetworkTest[.]")
                set(labels "network;slow")
            elseif(case MATCHES "^AgentConcurrencyTest[.]")
                set(labels "concurrency;slow")
            else()
                message(FATAL_ERROR "Unclassified Agent test: ${case}")
            endif()
            set_tests_properties("${case}" PROPERTIES
                ENVIRONMENT "KV_AGENT_LIBRARY=${KV_AGENT_LIBRARY}"
                LABELS "agent;${labels}" RESOURCE_LOCK kv_mon TIMEOUT 300
                FAIL_REGULAR_EXPRESSION "Running 0 tests")
            if(case STREQUAL "AgentRecoveryTest.AutoOutAndRejoin")
                set_tests_properties("${case}" PROPERTIES TIMEOUT 1220)
            endif()
            if(case MATCHES "^AgentConcurrencyTest[.]")
                # KV_CASE_REPEATS reruns the case on a fresh MON per iteration.
                # The launcher bounds each iteration, so keep this limit above it.
                set_tests_properties("${case}" PROPERTIES TIMEOUT 3600)
            endif()
        endforeach()
    endif()
endif()
