# UCM 热插拔（Runtime Mode Control）设计文档

> 对应 PR #1970；代码已合入最新 `upstream/develop`（`f9b8c151`）。

## 1. 目标与范围

- 已部署 UCM 的 vLLM 引擎可通过 HTTP 接口在线开启/关闭调度侧 UCM 外部缓存逻辑，无需重启。
- 开关状态仅保存在每个 EngineCore 调度进程的内存中，通过 vLLM 已有的 EngineCore utility RPC 控制；**不使用控制文件、状态文件或后台轮询**。
- **唯一配置项**：`runtime_mode: enabled | disabled`（默认 `enabled`），位于 UCM 启动配置根级，仅表示启动时初始状态；运行状态不持久化，重启后恢复为该配置。
- 已删除：`runtime_control_enabled`、`runtime_control_file`、`runtime_control_poll_interval_s`、`UCM_RUNTIME_CONTROL_FILE`、`connector_runtime_mode_control_read_errors_total`。
- 前置条件：vLLM v1、`UCMConnector`、`ENABLE_UCM_PATCH=1`。

**disabled 的准确语义**：只让**之后进入外部缓存 lookup 的调度决策**按完全未命中处理（返回 `(0, False)`）。已规划/已下发的在途 load/dump 继续执行；切换前已进入调度流程的请求仍可能继续 dump；**Store health、GC 继续按原配置运行**；不清空缓存、不关闭 Store、不改并行拓扑。

## 2. 接口与参数

### 2.1 北向接口

| 接口/配置 | 关键输入 | 关键输出 / 约束 |
| --- | --- | --- |
| `GET /v1/ucm/runtime_mode` | 无业务参数；复用 vLLM API Key 鉴权 | `200`：`mode`、`supported`、`engines`；`503`：engine client/RPC 不可用或超时（多 core 部分失败时带成功 `engines` 与 `failed_engines`）；`404`：路由未安装 |
| `POST /v1/ucm/runtime_mode` | `{"enabled": bool}` 或 `{"mode": "enabled\|disabled"}`（`mode` 另接受 `enable/on/true/1/full/disable/off/false/0/bypass` 别名） | `200`：状态 + `applied`、`changed`、`previous_mode`；`400`：非法/冲突；`409`：不支持；`415`：`Content-Type` 非 `application/json`；`503`：RPC 失败/超时（10 秒；多 core 部分失败时带 `partial_applied`、成功 `engines`、`failed_engines`） |
| UCM 配置 `runtime_mode` | `enabled`（默认）或 `disabled` | 仅初始化调度侧状态；不是持久状态 |
| Prometheus | — | gauge `connector_runtime_mode`（0=enabled，1=disabled）；counter `connector_runtime_mode_bypassed_requests_total`、`connector_runtime_mode_transitions_total` |

`GET` 返回：

```json
{
  "mode": "enabled",
  "supported": true,
  "engines": [
    {
      "engine_id": "engine-0",
      "dp_rank": 0,
      "mode": "enabled",
      "supported": true,
      "connector": "UCMDirectConnector"
    }
  ]
}
```

- `engines`：本 API Server 的 engine client 所管理的每个 EngineCore 调度器一项（`engine_client.engine_core.core_engines`），不是每 GPU/worker 一项。
- `mode`：所有 `engines[].mode` 一致时为该值，否则为 `null`。
- `supported`：所有 `engines[].supported` 的逻辑与。
- `engine_id` 是 UCM 归一化后的引擎 id（已去掉 vLLM 追加的 `_dp<N>`）；DP 副本可能相同，用 `dp_rank` 区分。
- POST 是同步 RPC；每个 EngineCore 返回 `applied/changed/previous_mode`，服务聚合后返回。

### 2.2 南向接口

| 南向接口 | 作用 |
| --- | --- |
| `engine_client.engine_core.call_utility_async(method, *args)` | 单 EngineCore 的 utility RPC；多 core 时对每个 `core_engines` 调用 `_call_utility_async(method, *args, engine=...)` |
| `EngineCore.ucm_get_runtime_mode()` / `ucm_set_runtime_mode(enabled: bool)` | 由 UCM 补丁注入的两个 utility 方法 |
| `scheduler.connector.get_runtime_mode_state()` / `set_runtime_mode(enabled)` | 调度侧 `UCMConnector` 外层门面的状态操作 |
| `UCMConnector.get_num_new_matched_tokens(request, num_computed_tokens)` | 调度侧门控入口；disabled 时返回 `(0, False)` |
| `inner._runtime_mode_bypass_request(request)` | 可选；清理该请求的 `requests_meta`、`_pending_async_load_dispatches`、`_async_load_req_ids`、`_load_failed_req_ids` |
| `inner.supports_runtime_mode_control` | 能力标志；direct/layer-wise/CP/mock/FAWA/HLA 继承为 True；`use_lite`、monitor、`UCMPDConnector` 为 False |
| `when_imported(...)` + `build_app` | 挂载 FastAPI 路由；兼容 vLLM ≤0.27 与 ≥0.30，安装幂等，失败不阻止启动 |
| `app.state.engine_client`、`launch_config["runtime_mode"]`、`ucmmetrics.update_stats()` | 只读/复用已有接口 |

### 2.3 参数/状态变更

| 位置 | 变更 |
| --- | --- |
| `UCMConnector._runtime_mode` | scheduler 初始化时由 `runtime_mode` 解析（默认 enabled）；仅 `ucm_set_runtime_mode` 可改；非法配置告警并保持 enabled；重启恢复配置值 |
| `UCMConnector._runtime_mode_supported` | 初始化时取内部 connector 的 `supports_runtime_mode_control`，之后只读 |
| 调度指标 | 初始化/切换时报告 `connector_runtime_mode`；仅真实切换时 `transitions += 1`；每个请求首次被 disabled 门控时 `bypassed_requests += 1`（同一请求重复 lookup 不重复计数，请求结束后清理） |
| 周边 vLLM | API Server 新增路由；`EngineCore` 新增两个 utility 方法；Scheduler 仍调用原 connector 接口；**Worker、并行配置、KV 布局、Store 配置均不变** |
| 周边 UCM | 内部 connector 新增/继承 `supports_runtime_mode_control` 与 bypass 清理方法；Store 的生命周期与健康/GC 行为不变 |

### 2.4 模式状态转换

![模式状态转换图](svg/01-mode-state-transitions.svg)

## 3. 交互时序

### 3.1 控制面：GET / POST

![控制面 GET/POST 在线切换时序图](svg/02-control-plane-sequence.svg)

### 3.2 数据面：切换后的新调度决策

![调度侧门控数据面时序图](svg/03-data-plane-sequence.svg)

### 3.3 多 DP 的 `core_engines` 扇出

![多 DP EngineCore 扇出时序图](svg/04-multi-dp-sequence.svg)

- **内部 LB 的 DP**：一个 API Server 的 engine client 管理全部 DP EngineCore；`GET` 列出全部、`POST` 扇出到全部。
- **hybrid / 外部 LB 的 DP**：client 只管理本机/本组子集；`GET`/`POST` 仅影响响应中 `engines` 列出的 EngineCore，需对每个 API Server 调用。

## 4. 流程图

### 4.1 控制面请求处理

![控制面请求处理流程图](svg/05-control-request-flow.svg)

### 4.2 调度面请求门控

![调度面请求门控流程图](svg/06-scheduler-gate-flow.svg)

### 4.3 启动与配置初始化

![启动与配置初始化流程图](svg/07-startup-init-flow.svg)

## 5. 组织边界

![组织边界图](svg/08-organization-boundary.svg)

- **UCM 负责**：`runtime_mode` 解析、HTTP 服务、路由/EngineCore 适配补丁、`UCMConnector` 内存状态与门控、指标。
- **vLLM 负责**：API Server 路由/鉴权、EngineCoreClient RPC 通道、Scheduler 主循环、Worker 执行。
- **Store / GC / health**：属于 Store 自身生命周期，不受开关控制；disabled 不会停止它们。
- **状态边界**：每 EngineCore 进程内一份 `_runtime_mode`；不跨 API Server 共享、不写盘；API Server 只处理其 engine client 的 `core_engines`。
- **并行拓扑**：DP 才增加 `engines` 条目；PP、PCP、DCP 是同一 EngineCore 内部的并行轴，不增加条目。门控在外层 `UCMConnector`，位于 PCP/DCP 的 block/key scoping 与 hash 之上。

## 6. 关键用例

| 用例 | 期望行为 |
| --- | --- |
| 查询状态 | `200`，`mode/supported/engines` 反映各 EngineCore 当前状态，不改变状态 |
| 在线关闭 | `200 applied=true changed=true previous_mode="enabled"`；之后新 lookup 返回 `(0, False)` 并清理该请求调度侧残留计划；`bypassed` 计数按请求首次递增 |
| 关闭期间新请求 | 不查外存、不规划 UCM load/dump；vLLM 本地重算；已有 `requests_meta` 的活跃请求不受此门控影响 |
| 重新开启 / 幂等 | 新请求恢复原 lookup/load/dump；幂等 POST 返回 `applied=true changed=false`，不增加 transitions |
| 在途请求 | 已下发 metadata 的 load/dump 继续；Store health、GC 继续；不删除缓存、不修改拓扑 |
| 不支持的 connector | GET `supported=false`；POST `409 applied=false`，模式不变 |
| 多 EngineCore 部分失败 | 某个 RPC 失败/超时返回 `503`，不自动回滚；响应体带 `failed_engines`、成功回复的 `engines`、`applied=false` 与 `partial_applied/changed/previous_mode`（至少一个 core 回复时）；先 GET 核对或用同一请求体重试；随后 GET 可看各 `engines[].mode`，不一致时顶层 `mode=null` |
| 非法请求 / 不可达 | 非法 body `400`（不调用 RPC）；非 `application/json` 的 `Content-Type` `415`；engine client 缺失或超时 `503` |
| 以 disabled 启动 | 引擎启动即返回未命中；POST 仍可在线开启；无文件读写 |

![关键用例交互时序图](svg/09-key-use-case-sequence.svg)

> 注：真实多 GPU/NPU 的 PP/PCP/DCP 端到端回归尚未执行；当前结论基于 vLLM 源码路径分析与 CPU 单测。

## 7. 约束

| 类别 | 约束 |
| --- | --- |
| 运行前提 | vLLM v1 + `UCMConnector` + `ENABLE_UCM_PATCH=1`；依赖 `engine_client.engine_core` 与其 utility RPC，其他引擎或非标准 engine client 不适用 |
| 配置 | 只有 `runtime_mode: enabled \| disabled`（默认 enabled）；仅启动时读取一次，POST 不写回；无 `runtime_control_*`、无环境变量、无控制/状态文件、无持久化 |
| 状态范围 | 每 EngineCore 调度进程一份内存状态；作用域仅是当前 API Server 的 `core_engines`，不是集群全局；重启恢复为 `runtime_mode` |
| 多 DP | 内部 LB 的一次 POST 扇出到该 client 的全部 DP EngineCore；hybrid/external LB 只影响本 API Server 的局部子集，需逐 API Server 调用；多 core fan-out 非事务，可能部分生效、不自动回滚 |
| 支持范围 | direct、layer-wise、CP（含 PCP/DCP）、mock、FAWA、HLA 支持；`use_lite`、inference duration monitor、`UCMPDConnector` 返回 `supported=false`，POST 409 |
| disabled 语义 | 只绕过之后新进入 `get_num_new_matched_tokens()` 的外部 lookup；已经进入调度流程的活跃请求仍可能继续 dump，已规划/已下发的在途 load/dump 继续执行；Store health 探针/health breaker 和 GC 继续按原配置运行；不清空缓存、不关闭 Store、不改并行拓扑/KV 布局 |
| 接口 | 路由在 `/v1` 下，复用 vLLM API Key 鉴权；HTTP 处理同步调用 EngineCore RPC，超时 10 秒；非法 body 400、不支持 409、`Content-Type` 非 `application/json` 415、engine client/RPC 不可用或超时 503；无 `wait`/`engine_id` 查询参数 |
| 性能 | 调度热路径只增加每个新请求一次布尔判断；无后台轮询/心跳/文件 IO；一次 GET/POST 对每个被管理的 EngineCore 发起一次 utility RPC；切换后新请求才按新模式决策 |
| 兼容性与验证 | API-Server hook 依赖 vLLM `build_app` 模块路径（≤0.27 / ≥0.30）；EngineCore 方法由 `when_imported` 注入；依赖 `core_engines`、`_call_utility_async` 等 vLLM 内部属性（带兼容判断）；已完成 CPU 单测与 vLLM 0.11/0.30 源码路径分析，**未做真实多卡/多机端到端验证** |
| 不支持项 | 不提供 lite/shadow 模式、不清缓存、不停止 GC/health、不中断已开始请求、不保证多 EngineCore 原子切换、不跨 API Server/集群发现 |

## 8. 对 UCM 的影响面分析

| 影响面 | 变化 | 说明 / 风险 |
| --- | --- | --- |
| 新增模块 | `ucm/runtime_mode.py`、`ucm/runtime_mode_http.py`、`ucm/integration/vllm/patch/runtime_mode_http_patch.py` | 模式解析、HTTP 服务与聚合、EngineCore/route 适配；均为标准库依赖，无新增第三方包 |
| 调度侧 `UCMConnector` | 新增 `_runtime_mode`、`_runtime_mode_supported`、状态 get/set；初始化取 `runtime_mode`；`get_num_new_matched_tokens()` 增加 disabled 门控 | enabled 时透传原 inner 结果，行为不变；disabled 时返回 `(0, False)` 并清理该请求调度状态；每次启动/切换报告指标 |
| 内部 connector | `UCMDirectConnector` 增加 `supports_runtime_mode_control=True` 与 `_runtime_mode_bypass_request()`；`UCMPDConnector=False`；lite/monitor 无此能力 | 正常路径继承 True（含 CP/PCP/DCP、FAWA、HLA）；不改内部 lookup/load/dump、block 布局、hash 与分片算法 |
| vLLM EngineCore / API Server | `EngineCore` 注入两个 utility 方法；`build_app` 挂载 HTTP 路由 | 不修改 vLLM 调度主循环、并行配置、KV cache 配置、Worker 接口；monkey-patch 依赖 vLLM 内部模块与属性，是主要兼容性风险 |
| Worker / metadata | 无新增开关与参数 | Worker 继续按已下发 metadata 执行；disabled 后的新请求不产生 UCM metadata；在途工作不受影响 |
| Store / 后台任务 | **无变化** | Store 生命周期、health 探针/breaker、Posix GC（及各自配置）继续运行；disabled 仅减少新 lookup，lookup 侧 hotness/被动健康信号可能不再刷新，GC 仍可按原策略回收缓存 |
| 指标/可观测 | 新增 `connector_runtime_mode` gauge、`connector_runtime_mode_bypassed_requests_total`、`connector_runtime_mode_transitions_total`；删除 read-errors 指标 | 默认配置与示例 YAML 均同步；指标注册失败不影响调度 |
| 配置与 API 面 | 仅新增可选 UCM 配置项 `runtime_mode`；新增 `/v1/ucm/runtime_mode`；新增 `engines[].dp_rank` | 默认 `enabled` 时行为与未启用前一致；不新增环境变量，不改变既有 vLLM 参数/API 响应格式 |
| 其他引擎与共享代码 | 无 | SGLang/MindIE 等其他集成不加载该补丁；通用 `ucm` 指标配置仅新增 3 个 runtime 指标 |
| 测试/文档 | 重写 `test/test_ucm_runtime_mode.py`；更新/新增中英文用户文档、配置参考、示例 YAML 与设计文档 | 单测覆盖 40 项（3 项因本地缺 FastAPI/httpx 跳过）；真实 GPU/NPU 端到端尚未验证 |
