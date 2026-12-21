#!/usr/bin/env bash
# ============================================================================
# build-kv-link.sh — 建链断链测试统一编译脚本（CPU / NPU 双模式，1230 代码树专用）
#
# 用途：按 --mode 编译对应链路的全部组件（kv client + kvcTestTool），两模式共用
# 本脚本，差异只在编译参数处（运行时环境 / CANN 路径）：
#   cpu（缺省）FAKE 本地模拟链路（client.backend 缺省 asu + provider_type=FAKE）：
#     1) kv client：RUNTIME_ENVIRONMENT=simu——FAKE provider 与 NIDS 后端均默认编入
#        （AICPU / AIV 显式关闭：分别需 hcomm / libumc.a，本工具 demo 不涉及），
#        无需真实设备即可跑 FAKE 功能测试
#     2) kvcTestTool：链接上一步 build-kv 目录下的预构建 kv client 库（无 ASCEND）
#   npu：NIDS / librdma 链路（NPU 数据面，conf 的 client.backend=nids 选择）：
#     1) kv client：RUNTIME_ENVIRONMENT=ascend + ASCEND_ROOT=<CANN 目录>（设备缓冲
#        运行时链接 libascendcl）；FAKE provider 与 NIDS 后端同样编入——conf 改
#        client.backend 即在 FAKE / NIDS 间切换，无需重编
#     2) kvcTestTool：KVC_TT_ENABLE_ASCEND=ON + KVC_TT_ASCEND_ROOT——真 NPU 内存分配
#        via ACL（NIDS 后端仅接受 DEVICE 内存注册，此为 NPU 链路验证必备条件）
#
# 构建类型：--build-type release（缺省）/ debug，两模式均按该值传 CMAKE_BUILD_TYPE
#（kvcTestTool 侧不传 BUILD_TYPE 时 CMakeLists 同样走 Release 选项，两种入口行为一致）。
#
# 适用代码：1230 代码树（脚本前置检测：kv client 含 NIDS 后端构建开关、头文件含
# config 重载工厂 CreateKvClient(KvClientConfig)——kvcTestTool 源码按 1230 新 API
# 调用该工厂按 conf 的 client.backend 分派，330 代码树不含会直接编译失败，前置
# 检测给出明确提示防误跑）。
#
# 用法（在 kvc_test_tool 目录下执行；从任意目录发起亦可，路径以脚本自身位置推算）：
#   bash scripts/build-kv-link.sh                                # FAKE 链路 + Release（缺省）
#   bash scripts/build-kv-link.sh --mode npu                     # NIDS / librdma 链路 + Release
#   bash scripts/build-kv-link.sh --mode cpu --build-type debug  # FAKE 链路 + Debug（调试构建）
#
# 前置依赖（缺失时脚本前置检测报错退出，按提示安装/准备后重跑）：
#   共同：cmake(>=3.18) / g++(C++17) / python3（metrics 代码生成）
#   npu 额外：CANN toolkit 已安装并 source set_env.sh（$ASCEND_HOME_PATH 有值，
#             其下能定位到 acl 头文件与同根的 lib64/libascendcl.so）
#
# 两模式共用 build-kv 与 kvcTestTool build 目录，且各自显式声明全部构建开关（provider
# / NIDS 与 KVC_TT_ENABLE_ASCEND 均含关闭项）——CMake 缓存变量"不传即沿用旧值"，
# 显式声明使两模式来回切换幂等无残留，无需清理；若因 FetchContent 依赖源损坏等其他
# 缓存问题报错，执行 bash scripts/clean-build.sh 清理后重跑即可。
# ============================================================================

# ---- 解释器检测（须在 set 之前：Ubuntu 的 sh 是 dash，不支持 -o pipefail 与
# BASH_SOURCE；用 sh 执行时在此给出明确提示，而不是晦涩的 "Illegal option" 报错）----
if [ -z "${BASH_VERSION:-}" ]; then
    echo "[FAIL] 本脚本需用 bash 执行（当前解释器不支持所需特性，如 Ubuntu 的 sh）"
    echo "       请改用：bash $0"
    exit 1
fi

set -euo pipefail

# ---- 路径推算：以脚本自身位置为基准（scripts 位于 kv_semantics/kvc_test_tool/scripts，
# 从任意目录发起执行均可，不依赖当前工作目录）----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KVC_TT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"             # kv_semantics/kvc_test_tool
KV_SEMANTICS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"      # kv_semantics

# ---- 参数解析：--mode cpu（缺省）/ --mode npu；--build-type release（缺省）/ debug。
# 两个参数均支持 "--opt xxx" 与 "--opt=xxx" 两种写法；非法取值即报错退出 ----
MODE="cpu"
BUILD_TYPE="release"
while [ $# -gt 0 ]; do
    case "$1" in
        --mode)
            if [ $# -lt 2 ]; then
                echo "[FAIL] --mode 缺少取值（cpu / npu）"
                exit 1
            fi
            MODE="$2"
            shift 2
            ;;
        --mode=*)
            MODE="${1#--mode=}"
            shift
            ;;
        --build-type)
            if [ $# -lt 2 ]; then
                echo "[FAIL] --build-type 缺少取值（release / debug）"
                exit 1
            fi
            BUILD_TYPE="$2"
            shift 2
            ;;
        --build-type=*)
            BUILD_TYPE="${1#--build-type=}"
            shift
            ;;
        *)
            echo "[FAIL] 无法识别的参数：$1（仅支持 --mode cpu|npu 与 --build-type release|debug）"
            exit 1
            ;;
    esac
done
# 取值归一化小写后校验（大小写混传同样接受，如 RELEASE / Debug）
MODE="$(printf '%s' "${MODE}" | tr '[:upper:]' '[:lower:]')"
BUILD_TYPE="$(printf '%s' "${BUILD_TYPE}" | tr '[:upper:]' '[:lower:]')"
case "${MODE}" in
    cpu|npu) ;;
    *)
        echo "[FAIL] 无效模式：${MODE}（仅支持 cpu / npu）"
        exit 1
        ;;
esac
case "${BUILD_TYPE}" in
    release|debug) ;;
    *)
        echo "[FAIL] 无效构建类型：${BUILD_TYPE}（仅支持 release / debug）"
        exit 1
        ;;
esac

# ---- 依赖检测：缺失即报错退出（不代装，避免 root/sudo 假设），按提示安装后重跑 ----
MISSING=""
for cmd in cmake g++ python3; do
    command -v "${cmd}" > /dev/null 2>&1 || MISSING="${MISSING} ${cmd}"
done
if [ -n "${MISSING}" ]; then
    echo "[FAIL] 缺少依赖：${MISSING}"
    echo "       Ubuntu/Debian 安装示例：sudo apt-get install -y cmake g++ python3"
    exit 1
fi

# ---- 分支能力检测：当前 checkout 的 kv_semantics 必须为 1230 代码树 ----
# kvcTestTool 源码调用 config 重载工厂 CreateKvClient(config) 按 conf 的 client.backend
# 分派实现；330 代码树无 NIDS 后端与该重载，编译会直接失败，前置给出明确提示防误跑
if ! grep -q "BUILD_KV_CLIENT_NIDS" "${KV_SEMANTICS_ROOT}/CMakeLists.txt"; then
    echo "[FAIL] 当前代码不含 NIDS 后端构建开关（${KV_SEMANTICS_ROOT}/CMakeLists.txt）"
    echo "       请切换到 1230 代码树后重跑"
    exit 1
fi
if ! grep -q "CreateKvClient(const KvClientConfig" "${KV_SEMANTICS_ROOT}/include/kv_client.h"; then
    echo "[FAIL] 当前代码不含 config 重载工厂 CreateKvClient(KvClientConfig)（${KV_SEMANTICS_ROOT}/include/kv_client.h）"
    echo "       kvcTestTool 源码按 1230 新 API 调用该工厂，请切换到 1230 代码树后重跑"
    exit 1
fi

# ---- NPU 专属前置检测（编译前预检查）：CANN 环境就绪（$ASCEND_HOME_PATH 有值，且
# 头文件与 libascendcl 均可定位）。检测结果 echo 到控制台供确认，缺失时报错提示给出
# 可直接复制的设置步骤——source CANN 官方脚本优先，手动 export 为应急方式。
# 同时确定 kv client 构建用的 ASCEND_ROOT_KV：kv client 的 ascend 运行时 CMake 硬性
# 要求 $ROOT/include（acl 头文件）与 $ROOT/lib64/libascendcl.so 同根，取实际命中布局
#（root 直下 / aarch64-linux 子目录两种布局取命中者）；kvcTestTool 侧 CMake 自带
# 多布局探测，直接传 $ASCEND_HOME_PATH 即可 ----
if [ "${MODE}" = "npu" ]; then
    if [ -z "${ASCEND_HOME_PATH:-}" ]; then
        echo "[FAIL] 未检测到 CANN 环境（\$ASCEND_HOME_PATH 为空）"
        echo "       请先安装 CANN toolkit，再在当前终端会话中设置环境变量后重跑（二选一）："
        echo "         1) source CANN 官方脚本（推荐——同时设置 LD_LIBRARY_PATH 等全套变量；"
        echo "            路径随 CANN 版本布局不同，两代均列出，取实际存在者）："
        echo "              CANN 8.x 及更早：source /usr/local/Ascend/ascend-toolkit/set_env.sh"
        echo "              CANN 9.0 及更新：source /usr/local/Ascend/cann/set_env.sh"
        echo "         2) 手动 export（应急方式，仅设置本变量——运行期会因缺 LD_LIBRARY_PATH"
        echo "            找不到 libascendcl.so，优先用方式 1）："
        echo "              export ASCEND_HOME_PATH=<CANN 安装目录>"
        echo "              （如 CANN 9.0.0：/usr/local/Ascend/cann-9.0.0；8.x：/usr/local/Ascend/ascend-toolkit/latest）"
        exit 1
    fi
    CANN_INC_DIR="${ASCEND_HOME_PATH}/include"
    if [ ! -f "${CANN_INC_DIR}/acl/acl.h" ]; then
        if [ -f "${ASCEND_HOME_PATH}/aarch64-linux/include/acl/acl.h" ]; then
            CANN_INC_DIR="${ASCEND_HOME_PATH}/aarch64-linux/include"
        else
            echo "[FAIL] \${ASCEND_HOME_PATH} 下未找到 acl/acl.h：${ASCEND_HOME_PATH}"
            echo "       请确认 CANN 安装完整（include 与 aarch64-linux/include 两种布局均未命中）"
            exit 1
        fi
    fi
    ASCEND_ROOT_KV=""
    if [ -f "${ASCEND_HOME_PATH}/lib64/libascendcl.so" ]; then
        ASCEND_ROOT_KV="${ASCEND_HOME_PATH}"
    elif [ -f "${ASCEND_HOME_PATH}/aarch64-linux/lib64/libascendcl.so" ]; then
        ASCEND_ROOT_KV="${ASCEND_HOME_PATH}/aarch64-linux"
    fi
    if [ -z "${ASCEND_ROOT_KV}" ] || [ ! -f "${ASCEND_ROOT_KV}/include/acl/acl.h" ]; then
        echo "[FAIL] CANN 下未定位到同根的 include 与 lib64/libascendcl.so（kv client 的 ascend 运行时要求）：${ASCEND_HOME_PATH}"
        echo "       请确认 CANN 安装完整（root 直下与 aarch64-linux 子目录两种布局均未命中）"
        exit 1
    fi
    echo "[预检查] CANN 环境就绪：ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
    echo "         kv client ASCEND_ROOT=${ASCEND_ROOT_KV}；kvcTestTool 头文件目录：${CANN_INC_DIR}"
fi

# ---- 步骤 1/2：构建 kv client（build-kv 目录名为 kvcTestTool CMakeLists 的既定引用
# 路径 ../build-kv/src，不可改名；--target kv_client 只构建所需目标——libkv_transport.so
# 为其依赖随目标一并构建；构建类型取 --build-type 解析值，缺省 release；
# 开关全部显式声明（含关闭项）——CMake 缓存变量"不传即沿用旧值"，显式开关使两模式
# 切换幂等无残留（此前手动开启过 AICPU/AIV 的残留也被本次显式值覆盖）----
if [ "${MODE}" = "cpu" ]; then
    echo "===== [1/2] 构建 kv client（FAKE provider + NIDS 后端：RUNTIME_ENVIRONMENT=simu，build-type=${BUILD_TYPE}）====="
    cmake -S "${KV_SEMANTICS_ROOT}" -B "${KV_SEMANTICS_ROOT}/build-kv" \
        -DRUNTIME_ENVIRONMENT=simu -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
        -DBUILD_KV_CLIENT_PROVIDER_FAKE=ON -DBUILD_KV_CLIENT_NIDS=ON \
        -DBUILD_KV_CLIENT_PROVIDER_AICPU=OFF -DBUILD_KV_CLIENT_PROVIDER_AIV=OFF
    cmake --build "${KV_SEMANTICS_ROOT}/build-kv" --target kv_client -j6
else
    echo "===== [1/2] 构建 kv client（FAKE provider + NIDS 后端：RUNTIME_ENVIRONMENT=ascend + ASCEND_ROOT，build-type=${BUILD_TYPE}）====="
    cmake -S "${KV_SEMANTICS_ROOT}" -B "${KV_SEMANTICS_ROOT}/build-kv" \
        -DRUNTIME_ENVIRONMENT=ascend -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
        -DASCEND_ROOT="${ASCEND_ROOT_KV}" \
        -DBUILD_KV_CLIENT_PROVIDER_FAKE=ON -DBUILD_KV_CLIENT_NIDS=ON \
        -DBUILD_KV_CLIENT_PROVIDER_AICPU=OFF -DBUILD_KV_CLIENT_PROVIDER_AIV=OFF
    cmake --build "${KV_SEMANTICS_ROOT}/build-kv" --target kv_client -j6
fi

# ---- 步骤 2/2：构建 kvcTestTool（链接 build-kv 预构建产物；fmt/spdlog 优先复用本地源码，
# 缺失时联网获取）。npu 模式走 CMakeLists 正式开关 KVC_TT_ENABLE_ASCEND=ON（编译宏、
# CANN 头文件路径、libascendcl 显式链接三联动，根目录经 KVC_TT_ASCEND_ROOT 显式
# 传入——不依赖环境变量穿透 CMake 缓存，配置显式可追溯）；真 NPU 内存分配为 NIDS
# 链路验证的必备条件（RegisterRegions 仅接受 DEVICE 内存）----
if [ "${MODE}" = "cpu" ]; then
    echo "===== [2/2] 构建 kvcTestTool（build-type=${BUILD_TYPE}）====="
    cmake -S "${KVC_TT_ROOT}" -B "${KVC_TT_ROOT}/build" -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
        -DKVC_TT_ENABLE_ASCEND=OFF
    cmake --build "${KVC_TT_ROOT}/build" -j6
else
    echo "===== [2/2] 构建 kvcTestTool（KVC_TT_ENABLE_ASCEND：真 NPU 内存分配，build-type=${BUILD_TYPE}）====="
    cmake -S "${KVC_TT_ROOT}" -B "${KVC_TT_ROOT}/build" -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
        -DKVC_TT_ENABLE_ASCEND=ON -DKVC_TT_ASCEND_ROOT="${ASCEND_HOME_PATH}"
    cmake --build "${KVC_TT_ROOT}/build" -j6
fi

# ---- 结果提示：产物路径与下一步运行引导 ----
echo "===== 构建完成（mode=${MODE}，build-type=${BUILD_TYPE}）====="
echo "kv client 库：${KV_SEMANTICS_ROOT}/build-kv/src/libkv_client.so（及 libkv_transport.so）"
echo "kvcTestTool    ：${KVC_TT_ROOT}/build/kvcTestTool"
echo
if [ "${MODE}" = "cpu" ]; then
    echo "下一步（FAKE 本地模拟链路开箱即跑，无需对端；NIDS 后端也已编入，conf 换 demo_npuio 两件套即测 NIDS——需 NPU 机器重以 npu 模式编译）："
    echo "  1. FAKE：kv client conf 参考 conf/demo_cpuio_kv_client.conf（provider_type=FAKE 已预置，无必改项）；"
    echo "     调模拟行为改 transport.fake_backend.*（键说明见 conf/CONFIG_README.md）"
    echo "  2. test conf 参考 conf/demo_cpuio_test_config.conf（onlyconnect=on 只建链 / off 下 IO），在 ${KVC_TT_ROOT} 目录下执行："
    echo "     ./build/kvcTestTool <test conf> <kv client conf>"
    echo "     建链 + region 注册完成后 Ctrl+C 断链退出（日志确认 Ctrl+C received, exiting）"
else
    echo "下一步（NIDS / librdma 真实链路，详见 sop/1.connect-disconnect-sop.md；FAKE 模拟链路也已编入，conf 换 demo_cpuio 两件套即可切换）："
    echo "  1. kv client conf 参考 conf/demo_npuio_kv_client.conf：client.backend=nids 已预置，"
    echo "     nids.main_config_path 改目标环境 librdma 主配置实际路径（必改）；"
    echo "     librdma.so 不在动态链接搜索路径时显式配 nids.library_path"
    echo "  2. librdma.so 与其配置由 NIDS 运行时加载 / 读取（查找顺序：nids.library_path →"
    echo "     环境变量 UCM_NIDS_LIBRARY_PATH → librdma.so；部署要点见 sop/1 第 2 节）"
    echo "  3. 建链验证（在 ${KVC_TT_ROOT} 目录下执行）：test conf 的 onlyconnect=on（参考 conf/demo_npuio_test_config.conf，"
    echo "     buffertype=npu 已预置），然后执行"
    echo "     ./build/kvcTestTool <test conf> <kv client conf>"
fi
