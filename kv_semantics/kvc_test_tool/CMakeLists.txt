# ============================================================================
# kvcTestTool — kv_semantics 测试工具
# 构建（在 kvc_test_tool/ 目录下执行；缺省 Release——产物随时可用于性能测试，
# 调试构建需显式 -DCMAKE_BUILD_TYPE=Debug）：
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#   ./build/kvcTestTool
# ============================================================================

# ---------- 工程基础信息：声明 CMake 最低版本与工程名称、语言、版本号 ----------
cmake_minimum_required(VERSION 3.18)
project(kvcTestTool LANGUAGES CXX VERSION 0.1.0)

# ---------- 全局编译标准：C++17，禁用编译器方言扩展，保证跨编译器行为一致 ----------
# CMAKE_EXPORT_COMPILE_COMMANDS：导出 compile_commands.json，供 clangd / IDE 代码分析使用
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------- 构建选项：第三方依赖缺失时是否允许联网获取 ----------
option(DOWNLOAD_DEPENDENCE "Download missing dependencies via FetchContent." ON)

# ---------- 编译选项：与主工程 kv_semantics 保持一致 ----------
# FLAGS_PUBLIC：告警与安全加固（-Wall -Werror 视告警为错误、-fPIC、链接期 relro/now）
# FLAGS_DEBUG：调试构建（-O0 不优化 + -g 带调试符号）
# FLAGS_RELEASE：发布构建（-O2 优化、-s 去符号、栈保护与 _FORTIFY_SOURCE）
set(FLAGS_PUBLIC "-Wall -Werror -fPIC -Wl,-z,relro,-z,now")
set(FLAGS_DEBUG "-O0 -g")
set(FLAGS_RELEASE "-s -O2 -fstack-protector-strong -D_FORTIFY_SOURCE=2")
string(TOLOWER "${CMAKE_BUILD_TYPE}" CMAKE_BUILD_TYPE_LOWER)
if(CMAKE_BUILD_TYPE_LOWER STREQUAL "debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FLAGS_PUBLIC} ${FLAGS_DEBUG}")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FLAGS_PUBLIC} ${FLAGS_RELEASE}")
endif()

# ---------- 第三方依赖：复用父工程 cmake/vendor 依赖脚本，版本与主工程 kv_semantics 锁定一致 ----------
# dep-fmt.cmake    ：fmt 格式化库（spdlog 的外部格式化后端）
# dep-spdlog.cmake ：spdlog 日志库（对应 src/log 模块）
# 可移植性约束：代码需适配 CPU/GPU/NPU 与 ARM/x86，只允许引入纯 C++、
# 跨架构可移植的库（fmt/spdlog 均满足）；新增依赖前必须确认 arm64/x86_64 均可编译。
set(KVC_TT_VENDOR_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/vendor)
list(APPEND CMAKE_MODULE_PATH ${KVC_TT_VENDOR_DIR})
include(FetchContent)

set(FMT_INSTALL OFF CACHE INTERNAL "" FORCE)
set(FMT_BUILD_TESTS OFF CACHE INTERNAL "" FORCE)
set(FMT_BUILD_EXAMPLES OFF CACHE INTERNAL "" FORCE)
set(SPDLOG_INSTALL OFF CACHE INTERNAL "" FORCE)
set(SPDLOG_BUILD_TESTS OFF CACHE INTERNAL "" FORCE)
set(SPDLOG_BUILD_EXAMPLES OFF CACHE INTERNAL "" FORCE)
set(SPDLOG_FMT_EXTERNAL ON CACHE INTERNAL "" FORCE)

function(kvc_tt_add_dependency name header)
    string(TOUPPER "${name}" upper_name)
    set(configured_source "${FETCHCONTENT_SOURCE_DIR_${upper_name}}")
    set(source "")
    if(configured_source)
        get_filename_component(source "${configured_source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        if(NOT EXISTS "${source}/CMakeLists.txt" OR NOT EXISTS "${source}/${header}")
            message(FATAL_ERROR "Invalid FETCHCONTENT_SOURCE_DIR_${upper_name}: ${source}")
        endif()
    else()
        foreach(candidate IN ITEMS
            "${CMAKE_CURRENT_SOURCE_DIR}/${name}"
            "${FETCHCONTENT_BASE_DIR}/${name}-src"
            "${CMAKE_CURRENT_SOURCE_DIR}/build/_deps/${name}-src"
            "${CMAKE_CURRENT_SOURCE_DIR}/../${name}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../build-kv/_deps/${name}-src"
        )
            if(EXISTS "${candidate}/CMakeLists.txt" AND EXISTS "${candidate}/${header}")
                get_filename_component(source "${candidate}" ABSOLUTE)
                break()
            endif()
        endforeach()
    endif()

    if(source)
        message(STATUS "Using local ${name} source: ${source}")
        add_subdirectory("${source}" "${FETCHCONTENT_BASE_DIR}/${name}-build")
    elseif(DOWNLOAD_DEPENDENCE AND NOT FETCHCONTENT_FULLY_DISCONNECTED)
        include("${KVC_TT_VENDOR_DIR}/dep-${name}.cmake")
    else()
        message(FATAL_ERROR "Local ${name} source not found; provide ${name}/ or FETCHCONTENT_SOURCE_DIR_${upper_name}")
    endif()
endfunction()

kvc_tt_add_dependency(fmt include/fmt/format.h)
kvc_tt_add_dependency(spdlog include/spdlog/async.h)

# ---------- 系统库：线程支持（src/worker 并发模块需要 pthread） ----------
find_package(Threads REQUIRED)

# ---------- 源码收集：递归 GLOB src/ 下所有 .cc/.cpp 源文件 ----------
# CONFIGURE_DEPENDS：新增/删除源文件后，下次构建自动重新配置，无需手改本文件
file(GLOB_RECURSE KVC_TT_SOURCES CONFIGURE_DEPENDS
    src/*.cc
    src/*.cpp
)

# ---------- 可执行目标：kvcTestTool 主程序（源码来自上一步收集结果） ----------
add_executable(kvcTestTool ${KVC_TT_SOURCES})

# ---------- 头文件搜索路径：src/ 为模块根目录 ----------
# 支持以 "log/xxx.h"、"utils/xxx.h" 模块前缀形式进行跨模块引用，保持 include 语义清晰
target_include_directories(kvcTestTool
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# ---------- 编译宏：SPDLOG_FMT_EXTERNAL 指定 spdlog 使用外部 fmt（与主工程用法一致） ----------
target_compile_definitions(kvcTestTool PRIVATE SPDLOG_FMT_EXTERNAL)

# ---------- 链接库：fmt（格式化）、spdlog（日志）、Threads（线程） ----------
target_link_libraries(kvcTestTool
    PRIVATE
        fmt
        spdlog
        Threads::Threads
)

# ---------- 链接库：std::filesystem 的独立链接库（GCC 8 及以下需要） ----------
# std::filesystem 的符号在 GCC 8 及以下位于独立静态库 libstdc++fs.a，链接期需显式指定；
# GCC 9 起并入 libstdc++ 主库自动可用。缺失时链接报 undefined reference to
# std::filesystem::__cxx11::path::...（utils/file_util、log/logger_manager 使用 std::filesystem）
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
    target_link_libraries(kvcTestTool PRIVATE stdc++fs)
endif()

# ---------- kv client 依赖：头文件取自 ../include，库取自 kv client 顶层预构建产物 ----------
# 前提：先独立构建 kv client 库（FAKE provider 默认编入，产物为 libkv_client.so / libkv_transport.so）：
#   cmake -S .. -B ../build-kv -DRUNTIME_ENVIRONMENT=simu -DCMAKE_BUILD_TYPE=Release
#   cmake --build ../build-kv --target kv_client -j
# KV_CLIENT_LIB_DIR 可在配置时 -D 覆盖，指向其他预构建目录——例如低版本编译器（GCC 8）
# 验证环境中链接与本机 libstdc++/glibc ABI 一致的 kv client 库；缺省取 ../build-kv/src
set(KV_CLIENT_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../build-kv/src" CACHE PATH
    "kv client 预构建库目录（libkv_client.so / libkv_transport.so 所在）")
target_include_directories(kvcTestTool
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_directories(kvcTestTool
    PRIVATE
        ${KV_CLIENT_LIB_DIR}
)
target_link_libraries(kvcTestTool
    PRIVATE
        kv_client
)

# ---------- NPU 支持开关：KVC_TT_ENABLE_ASCEND（缺省 OFF——CPU 构建零感知，设备能力经接口抽象隔离） ----------
# ON 时三联动：编译宏 KVC_TT_ENABLE_ASCEND + CANN 头文件路径 + libascendcl 显式链接。
# 链接必须显式给出：device_allocator.cc 直接引用 aclrt* 符号，仅靠 libkv_transport.so 的
# 间接依赖无法解析（现代 ld 对直接引用要求命令行显式带库，报 DSO missing from command line）。
option(KVC_TT_ENABLE_ASCEND "真 NPU 内存分配（ACL 设备内存路径，需 CANN 环境）；OFF 时 npu 类型回退主机内存模拟" OFF)
if(KVC_TT_ENABLE_ASCEND)
    # ---- CANN 根目录：-DKVC_TT_ASCEND_ROOT 显式传参优先，其次环境变量
    # ASCEND_HOME_PATH → ASCEND_ROOT（与 kv client 顶层 CMake 的探测顺序一致）----
    if(NOT DEFINED KVC_TT_ASCEND_ROOT)
        if(DEFINED ENV{ASCEND_HOME_PATH})
            set(KVC_TT_ASCEND_ROOT "$ENV{ASCEND_HOME_PATH}")
        elseif(DEFINED ENV{ASCEND_ROOT})
            set(KVC_TT_ASCEND_ROOT "$ENV{ASCEND_ROOT}")
        else()
            message(FATAL_ERROR
                "KVC_TT_ENABLE_ASCEND=ON 需要 CANN 根目录：配置时 -DKVC_TT_ASCEND_ROOT=<CANN 目录>，"
                "或设置环境变量 ASCEND_HOME_PATH / ASCEND_ROOT（CANN 官方 set_env.sh 会设置前者）")
        endif()
    endif()
    # ---- 头文件目录：include / aarch64-linux/include 两种布局取实际命中者（与 build-kv-link.sh 预检查同逻辑）----
    set(KVC_TT_CANN_INC_DIR "${KVC_TT_ASCEND_ROOT}/include")
    if(NOT EXISTS "${KVC_TT_CANN_INC_DIR}/acl/acl.h")
        if(EXISTS "${KVC_TT_ASCEND_ROOT}/aarch64-linux/include/acl/acl.h")
            set(KVC_TT_CANN_INC_DIR "${KVC_TT_ASCEND_ROOT}/aarch64-linux/include")
        else()
            message(FATAL_ERROR
                "CANN 根目录下未找到 acl/acl.h（include 与 aarch64-linux/include 两种布局均未命中）：${KVC_TT_ASCEND_ROOT}")
        endif()
    endif()
    # ---- libascendcl 探测：候选布局对齐 kv client 顶层 CMake 的六种库布局，不做系统默认路径搜索 ----
    find_library(KVC_TT_ASCENDCL_LIB
        NAMES ascendcl
        HINTS
            ${KVC_TT_ASCEND_ROOT}/lib64
            ${KVC_TT_ASCEND_ROOT}/lib
            ${KVC_TT_ASCEND_ROOT}/runtime/lib64
            ${KVC_TT_ASCEND_ROOT}/runtime/lib
            ${KVC_TT_ASCEND_ROOT}/aarch64-linux/lib64
            ${KVC_TT_ASCEND_ROOT}/aarch64-linux/lib
        NO_DEFAULT_PATH
    )
    if(NOT KVC_TT_ASCENDCL_LIB)
        message(FATAL_ERROR
            "CANN 根目录下未找到 libascendcl（lib64 / lib / runtime / aarch64-linux 布局均未命中）：${KVC_TT_ASCEND_ROOT}")
    endif()
    target_compile_definitions(kvcTestTool PRIVATE KVC_TT_ENABLE_ASCEND)
    target_include_directories(kvcTestTool PRIVATE ${KVC_TT_CANN_INC_DIR})
    target_link_libraries(kvcTestTool PRIVATE ${KVC_TT_ASCENDCL_LIB})
endif()
