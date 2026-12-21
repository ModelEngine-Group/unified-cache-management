# kvcTestTool

> **临时分支背景**（feature/nputest/20261207）：该分支是专门针对 1230 的 NPU 场景的测试工具。相对于 330，其中注入流量方式（input.txt 方式）、测试工具的配置文件（xxx_test_config.conf）方式大体不变，仅 kvclient 的配置文件（xxx_kv_client.conf）参数内容会发生变化。
> 
> 工具按 1230 新 API 选择 kv client 实现（conf 的 `client.backend`，NPU 数据面为 NIDS / librdma），故仅可对 1230 代码树编译。
> 
> SOP重点关注：sop目录下的0、1、2、3、4号文件，含编译、IO、性能、指标可视化功能。

kv_semantics（kvclient）测试工具（C++17），开发中。

## 定位

从 kv client 起始注入流量到盘框的**端到端测试工具**：kvcTestTool 调用 kv client 的初始化、MR（内存注册）、读写删等接口，IO 真实发送至对端 KV store。

启动共涉及 3 类文件（conf 由使用方自定，全部参数含义见 `conf/CONFIG_README.md`）：

| 文件 | 含义 | 仓库模板 / 样例 |
| --- | --- | --- |
| test config | 测试工具参数（执行模式、并发、值缓冲、日志等） | `conf/demo_cpuio_test_config.conf` / `conf/demo_npuio_test_config.conf` |
| kv client config | kv client 运行参数（backend 选择、链路 provider、NIDS 配置等） | `conf/demo_cpuio_kv_client.conf` / `conf/demo_npuio_kv_client.conf` |
| input | 自定义测试流量（缺省名 `input.txt`、兼全语法 demo，格式见 `input/README.md`） | `input/input.txt` / `input/longrun_input.txt` |

## 支持的功能

1. **只建链 / 断链测试**：建链 + region 注册后挂起观察（`onlyconnect`），支持定时自动断链（`autodisconnect`）与优雅断链退出——操作见 `sop/1`
2. **IO 功能测试**：自定义流量下的 put / get / exist / delete 四操作验证；支持多圈数执行（`loop`）、value 自定义（`testmode=2`）或按固定规则生成（`testmode=1`）——操作见 `sop/2`
3. **IO 性能测试**：支持按固定时长执行（`runtime`）、`sleep` 模拟脉冲、多线程向单个 kv client 打流并绑核（`numjobs` / `startcoreid`）；大流量长稳建模见 `sop/3`
4. **可观测**：请求明细日志（put / get / exist / delete 明细与汇总）+ P99 时延分位行；Prometheus 端点 + Grafana 看板观测 kv client 入口的流量与延迟指标——见 `sop/4` 与 `metrics/`
5. **单机多实例**：多配置文件批量修改同一参数（`scripts/change_conf.sh`）与批量启停（`scripts/start-instances.sh` / `scripts/stop-instances.sh`）；单机可部署实例数依据 kv client 能力而定

## 目录结构

- `src/` 源码（根目录为顶层编排 `main` / `scheduler`；模块目录 `log` / `request` / `metrics` / `utils` / `worker`）
- `conf/` 运行时配置（demo 两件套：`demo_cpuio_test_config.conf` + `demo_cpuio_kv_client.conf`（FAKE 本地模拟）、`demo_npuio_test_config.conf` + `demo_npuio_kv_client.conf`（NIDS / librdma），均为真实链路模板；全部参数含义见 `conf/CONFIG_README.md`）
- `sop/` 操作 SOP（`0.build-and-run-sop.md` 构建与执行引导 / `1.connect-disconnect-sop.md` 建链断链（CPU/NPU）/ `2.io-sop.md` IO 功能测试（CPU/NPU）/ `3.longrun-sop.md` 大流量长稳 / `4.metrics-prometheus-sop.md` 指标对接 / `6.perf-flamegraph-sop.md` 火焰图）
- `input/` 流量模型输入文件（`input.txt` 为驱动源，格式见 `input/README.md`）
- `scripts/` 辅助脚本（`build-kv-link.sh` 一键编译 kv client + kvcTestTool，CPU/NPU 双模式；`clean-build.sh` 清理构建目录与编译缓存；`change_conf.sh` 多实例配置批量修改；`start-instances.sh` / `stop-instances.sh` 多实例批量启停）
- `metrics/` Prometheus / Grafana 对接物（指标口径说明与抓取配置样例见 `metrics/README.md`，Grafana 面板 `metrics/grafana/kvc_tt_dashboard.json`）

## 构建

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # 缺省 Release：产物随时可用于性能测试；调试构建显式改 -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
./build/kvcTestTool <test config path> <kv client config path> [input file path, default input.txt]
# 执行模式（onlyconnect=off）：input 可缺省，缺省取启动目录下 input.txt（相对当前工作目录查找）；例：./build/kvcTestTool conf/demo_cpuio_test_config.conf conf/demo_cpuio_kv_client.conf input/input.txt
# 只建链模式（onlyconnect=on）：input 不使用（传入也会被忽略）
```

## 说明

- `src/` 下源文件由 GLOB 自动收集（CONFIGURE_DEPENDS），新增/删除 `.cc`、`.cpp` 文件无需修改 CMakeLists。
- 第三方依赖（fmt / spdlog）优先使用 `FETCHCONTENT_SOURCE_DIR_FMT` / `FETCHCONTENT_SOURCE_DIR_SPDLOG` 指定的源码、本目录预置的 `fmt/`、`spdlog/` 或本地 FetchContent 源码缓存（含 `../build-kv/_deps/`）。各依赖缺失时分别通过父工程 `cmake/vendor/dep-*.cmake` 在线拉取锁定版本。离线时可设置 `-DDOWNLOAD_DEPENDENCE=OFF`，并准备两份依赖源码。
- 编译选项与主工程一致：`-Wall -Werror`，Debug 为 `-O0 -g`，Release 为 `-O2` + 栈保护。
- 构建产物在 `build/`（已 gitignore）。

## 编码规范

> 本节与 `AGENTS.md`（agent 指令版）内容对应，修改任一处须保持同步。

- 遵循 C++ 工程原则，模块化设计：`src/` 根放置顶层编排（`main`、`scheduler`），功能按 `src/` 下模块目录（`log` / `request` / `metrics` / `utils` / `worker`）划分，职责单一。
- **版权标记**：`src/` 下所有 C/C++ 源码文件（`.h` / `.cc` / `.cpp`）顶部必须包含与仓库统一的完整 MIT License 声明（与 `kv_semantics` 现有源文件同形态，见本目录 `AGENTS.md` 中的完整模板）；CMakeLists.txt、conf 等非 C/C++ 文件不加。
- **clang-format 风格（硬性）**：全部 C/C++ 源码必须与 git 仓库一级根目录（`unified-cache-management/`）下的 `.clang-format`（Google base、4 空格缩进、100 列行宽）保持一致；改动文件交付前执行 `clang-format -i`（CI 对 PR 改动行做 clang-format 检查，任何 diff 均导致 PR 失败）。宿主机先安装 clang-format（如 `apt-get install clang-format`），再以 `clang-format --style=file:<仓库根>/.clang-format -i <文件>` 执行。
- 头文件统一使用 `#pragma once` 防止重复包含，不使用传统 include 守卫。
- 方法（函数）注释按需写：签名与命名已能自明（如一行 getter / setter）时不写；仅职责无法从签名直观理解时写一句话；参数较多或含义不直观时补充参数与返回值说明；方法体内只在关键逻辑处注释，不逐行注释。
- **注释保持精简（防膨胀）**：注释只写"看代码看不出来的东西"（坑、顺序约束、异常契约等关键语义）；工作笔记——历史沿革、决策过程、方案对比、"不再 / 沿用某做法"等过程性叙述一律不写；单条注释超过两行即视为膨胀，应精简注释而不是扩写。
- 默认不使用 namespace，类名直接全局命名；确需 namespace 时另行约定。
- 类名与文件名保持一致：CamelCase 类名对应 snake_case 文件名（如 `LoggerManager` → `logger_manager.h`），仅允许大小写与下划线差异。
- 新增源文件放入 `src/` 对应模块目录（扩展名优先 `.cc`，兼容 `.cpp`）；GLOB 自动收集（CONFIGURE_DEPENDS），无需修改 CMakeLists。
- 头文件引用以 `src/` 为根，形如 `#include "log/xxx.h"`，保持模块前缀语义清晰。
- CMake 文件分段编写，每段以注释标明该段内容的作用。

## 可移植性约束（重要）

代码后续可能在 **CPU / GPU / NPU** 上执行，架构覆盖 **ARM / x86**，现阶段遵循：

- **不引入难以适配的第三方库**；新增依赖前必须确认同时支持 arm64 与 x86_64（首选纯 C++ 实现的库）。
- 优先使用 C++17 标准库等可移植能力，不直接调用平台相关接口。
- 不写死架构假设：不使用无编译开关保护的 SIMD / 内联汇编等架构相关特性；确需优化时通过预处理宏隔离并提供通用回退实现。
- GPU / NPU 设备相关能力一律通过接口抽象隔离，实现可替换，业务代码不感知具体设备。
- 构建选项（编译器、FLAGS）保持架构无关，由目标平台原生工具链编译，不做交叉编译特殊处理。
