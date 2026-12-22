# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

file(GLOB_RECURSE UCM_PROXY_CORE_SOURCE_FILES CONFIGURE_DEPENDS "*.h" "*.cc")
list(FILTER UCM_PROXY_CORE_SOURCE_FILES EXCLUDE REGEX "proxy\\.py\\.cc$")

add_library(ucm_proxy_core OBJECT ${UCM_PROXY_CORE_SOURCE_FILES})
target_link_libraries(ucm_proxy_core PUBLIC ucm_build_options ucm_v2_include ucm_common)

pybind11_add_module(ucm_proxy proxy.py.cc)
target_link_libraries(ucm_proxy PRIVATE ucm_build_options ucm_v2_include ucm_common ucm_proxy_core)
