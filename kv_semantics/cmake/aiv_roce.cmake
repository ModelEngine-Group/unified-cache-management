# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# SPDX-License-Identifier: MIT

set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
set(SOC_VERSION Ascend910B1 CACHE STRING "Ascend A2 or A3 product")
if(EXISTS "${CANN_ROOT}/x86_64-linux/include/acl/acl_rt.h")
    set(CANN_PLATFORM_ROOT "${CANN_ROOT}/x86_64-linux")
else()
    set(CANN_PLATFORM_ROOT "${CANN_ROOT}")
endif()
if(NOT SOC_VERSION MATCHES "^Ascend910(B|_93)")
    message(FATAL_ERROR "AIV RoCE requires an IN_DIE Ascend A2 or A3 device")
endif()
find_path(ACL_INCLUDE_DIR acl/acl_rt.h HINTS "${CANN_PLATFORM_ROOT}/include" REQUIRED)
find_path(HCCP_INCLUDE_DIR hccp.h
    HINTS "${CANN_PLATFORM_ROOT}/include" "${CANN_PLATFORM_ROOT}"
    PATH_SUFFIXES hccp/network network
        asc/impl/adv_api/detail/hccl/cc/src/aicpu_kfc/platform/hccp/inc/network REQUIRED)
if(NOT EXISTS "${HCCP_INCLUDE_DIR}/hccp_common.h")
    message(FATAL_ERROR "Missing hccp_common.h in HCCP_INCLUDE_DIR")
endif()
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h REQUIRED)
find_library(ASCENDCL_LIBRARY NAMES ascendcl HINTS "${CANN_PLATFORM_ROOT}/lib64" REQUIRED)
find_library(RA_LIBRARY NAMES ra HINTS "${CANN_PLATFORM_ROOT}/lib64" REQUIRED)

set(CMAKE_ASC_ARCHITECTURES dav-2201)
set(CMAKE_ASC_STANDARD 17)
find_package(ASC CONFIG REQUIRED
    HINTS "${CANN_ROOT}/compiler/tikcpp/ascendc_kernel_cmake"
          "${CANN_ROOT}/tikcpp/ascendc_kernel_cmake"
          "${CANN_PLATFORM_ROOT}/lib64/cmake")
enable_language(ASC)
ascendc_library(kvclient_aiv_kernel STATIC src/provider/aiv_roce/device/kernel.cpp)
target_include_directories(kvclient_aiv_kernel PRIVATE include src "${ACL_INCLUDE_DIR}")

add_library(kvclient_aiv_device STATIC src/provider/aiv_roce/acl_runtime.cc
                                      src/provider/aiv_roce/ra_path.cc)
target_include_directories(kvclient_aiv_device PRIVATE src src/common)
target_include_directories(kvclient_aiv_device SYSTEM PRIVATE "${ACL_INCLUDE_DIR}"
                           "${HCCP_INCLUDE_DIR}" "${IBVERBS_INCLUDE_DIR}")
target_link_libraries(kvclient_aiv_device PRIVATE kvclient_common kvclient_aiv_kernel
                      "${ASCENDCL_LIBRARY}" "${RA_LIBRARY}" Threads::Threads ${CMAKE_DL_LIBS})
