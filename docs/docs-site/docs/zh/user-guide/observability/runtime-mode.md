# 运行时开关（Runtime Mode Control）

在 vLLM 引擎中部署 UCM 之后，可以通过引擎的 HTTP 接口在线开启或关闭 UCM 的外部缓存逻辑，无需重启服务。开关状态是调度侧进程内的内存状态：HTTP 处理函数通过 vLLM 已有的 EngineCore utility RPC 把请求转发给 EngineCore 调度进程，**不读取也不写入任何控制文件或状态文件**。

它适合在故障时快速把 UCM 移出请求路径、对比开启/关闭 UCM 时的延迟，或者在不改部署配置的情况下做维护。关闭 UCM 不会删除外部缓存中的数据。

## 前置条件

- 引擎使用 vLLM v1 引擎，并通过 `--kv-transfer-config` 选择 UCM 的 `UCMConnector`。
- 启动引擎前设置了 `ENABLE_UCM_PATCH=1`（见 [vLLM 快速开始](../quick_start/index.md)），使 UCM 补丁钩子在 API Server 和 EngineCore 进程中生效。
- API Server 持有连接到 EngineCore 的 vLLM engine client（标准 `vllm serve` 部署即满足）。

不需要共享文件路径、额外端口或后台轮询进程。

接口挂载在 vLLM 现有的 OpenAI API Server 上：

```text
GET  /v1/ucm/runtime_mode
POST /v1/ucm/runtime_mode
```

路径以 `/v1` 开头，因此 vLLM 的 `--api-key` / `VLLM_API_KEY` 鉴权对它会照常生效。配置了 API Key 时，请在下面命令中加上 `-H "Authorization: Bearer $VLLM_API_KEY"`。

`POST` 是全局特权操作，不是按客户端生效的设置：一次成功调用会改变本 API Server 所管理的全部 EngineCore 的外部缓存行为，从而影响共享该服务的所有请求。该接口没有独立的管理员角色或作用域；持有 API Key 的任何调用方，以及在未配置 API Key 时能访问端口的任何来源，都可以关闭或开启 UCM。生产环境应启用 API Key、限制 API Server 端口的网络暴露，并且不要把密钥下发给普通推理客户端。

## 查询当前状态

```bash
curl -s http://127.0.0.1:8000/v1/ucm/runtime_mode
```

返回示例：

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

`GET` 会实时询问该 engine client 管理的每个 EngineCore 调度进程并返回结果，不经过任何中间缓存或确认文件。

| 字段 | 含义 |
| --- | --- |
| `mode` | 调度侧聚合后的当前模式；各 EngineCore 调度进程报告不一致时为 `null`。 |
| `supported` | 所有 EngineCore 调度进程的 UCM 连接器都支持该开关时为 `true`。 |
| `engines` | 每个调度进程的状态：`engine_id`、`dp_rank`、`mode`、`supported`、`connector`；数组长度即本次调用触达的 EngineCore 调度进程数量。仅当 `runtime_mode` 存在但非法、连接器回退为 `enabled` 时，条目会额外带有 `config_error`，其内容指明被拒绝的取值。 |

## 关闭或开启 UCM

```bash
# 关闭 UCM：之后的新调度决策按外部缓存未命中处理。
curl -s -X POST http://127.0.0.1:8000/v1/ucm/runtime_mode \
  -H 'Content-Type: application/json' \
  -d '{"enabled": false}'

# 重新开启 UCM。
curl -s -X POST http://127.0.0.1:8000/v1/ucm/runtime_mode \
  -H 'Content-Type: application/json' \
  -d '{"enabled": true}'
```

`{"mode": "enabled"}` / `{"mode": "disabled"}` 与 `{"enabled": true}` / `{"enabled": false}` 等价。`mode` 去除首尾空白后不区分大小写，并接受以下别名：启用方向 `enable`、`on`、`true`、`1`、`full`；禁用方向 `disable`、`off`、`false`、`0`、`bypass`。`enabled` 字段接受 JSON 布尔值或字符串 `"true"` / `"false"`。同时提供两个字段时，只有取值一致才会被接受。`runtime_mode` 配置项同样接受上述规范值与别名。

`POST` 通过 EngineCore utility RPC 同步执行，收到响应时所有调度侧连接器的内存状态都已经更新：

- **200** 且 `"applied": true`：切换已生效；响应还包含 `changed`、`previous_mode`，以及切换后的完整 `GET` 状态字段。
- **400**：请求体非法或字段冲突。
- **409** 且 `"applied": false`：结构合法的"未应用"回复，内置连接器在所选连接器不支持该开关时返回；响应包含当前状态和 `supported: false`。
- **415**：`Content-Type` 不是 `application/json`（允许 `; charset=utf-8` 等参数）。
- **503**：vLLM engine client 不可用、EngineCore RPC 失败或超时（10 秒）。多 EngineCore 的 client 会在响应体中区分全部失败与部分成功：`failed_engines` 列出 `{"index", "error"}`（`index` 为 `core_engines` 中的序号），`engines` 包含成功回复的 core，`applied` 为 `false`；至少有一个 core 回复时还会包含 `partial_applied`、`changed`、`previous_mode`。部分成功不会自动回滚。收到 503 不代表没有任何 core 已生效：重试前请先调用 `GET` 核对各 core，或用相同请求体重试（POST 幂等，会收敛所有可达 core）。超时的 core 在 `GET` 成功前状态未知。
- **500**：某个 EngineCore 已回复，但其状态无法聚合，例如 `enabled` / `mode` 缺失或相互矛盾。这表示该 core 上的连接器返回了协议之外的内容（自定义或版本不匹配的连接器），而不是"连接器不支持"。

## 配置项

该功能只有以下一个配置项：

```yaml
runtime_mode: "enabled"   # enabled | disabled；默认 enabled
```

它位于 UCM 启动配置的根级（`kv_connector_extra_config.UCM_CONFIG_FILE` 指向的 YAML，或内联 `kv_connector_extra_config`）。

- `runtime_mode` 是引擎启动时调度侧开关的初始状态，也是唯一配置项。
- 运行状态只保存在内存中。通过 `POST` 修改的状态不会持久化，引擎重启后恢复为 `runtime_mode`。
- 不存在 `runtime_control_enabled`、`runtime_control_file`、`runtime_control_poll_interval_s` 参数，也不存在 `UCM_RUNTIME_CONTROL_FILE` 环境变量。
- 不使用控制文件、状态文件或发现目录。

## 行为与切换语义

开关在调度侧 `UCMConnector.get_num_new_matched_tokens()` 决策点被读取：

- **`disabled`**：跳过 UCM 外部查询，直接返回 `(0, False)`；vLLM 走正常本地计算路径，不规划 UCM 加载或卸载。该请求此前残留的调度侧计划（例如抢占重试留下的计划）会在返回未命中前被清理。门控只在 `get_num_new_matched_tokens()` 中判断，作用于切换后进入（或重新进入）该 lookup 的请求。
- **`enabled`**：恢复正常 UCM 行为，新的调度决策重新执行外部查询、加载与卸载规划。
- **在途请求与已进入调度的请求**：已经规划并下发到 connector metadata 的加载/卸载继续由 worker 按 metadata 正常执行。切换前已进入调度流程的请求仍在 `requests_meta` 中，而 `build_connector_meta()` 没有被模式门控，因此这些请求仍可能继续规划 dump；只有切换后进入 `get_num_new_matched_tokens()` 的 lookup 会被绕过。例如，切换前已经在生成 token 的请求，切换后仍可能继续把新完成的 block dump 到外部缓存，直到请求结束。这是有意保留的 best-effort 语义。
- **Store 后台工作继续**：按配置启用的 Store health 探针 / health breaker 和 GC 会继续运行。被绕过的请求不再产生 lookup 侧的热度或被动健康信号；GC 仍会按原策略回收缓存条目。
- **不会清理缓存**：关闭不会清空外部存储，也不会关闭 Store，更不会改变 vLLM 自身的 HBM 前缀缓存。
- 同步 RPC 返回后，下一次调度决策即使用新模式。

## 实现方式

```text
vLLM API Server 进程
  curl -> GET/POST /v1/ucm/runtime_mode
        -> RuntimeModeHttpService
        -> engine_client.engine_core.call_utility_async(
               "ucm_get_runtime_mode" / "ucm_set_runtime_mode", ...)
                           |
                   vLLM 已有的 EngineCore utility RPC 通道
                           v
EngineCore / Scheduler 进程
  EngineCore.ucm_get_runtime_mode() / ucm_set_runtime_mode()
        -> scheduler.connector.get_runtime_mode_state() / set_runtime_mode()
        -> UCMConnector 进程内开关状态
```

- 补丁在 `vllm.v1.engine.core.EngineCore` 上增加 `ucm_get_runtime_mode` 与 `ucm_set_runtime_mode` 两个 utility 方法。
- API Server 侧继续通过 `when_imported` 包装 vLLM 的 `build_app`：vLLM ≤ 0.27 使用 `vllm.entrypoints.openai.api_server.build_app`，vLLM ≥ 0.30 使用 `vllm.entrypoints.launchers.app.build_app`（同时覆盖 `api_server.entry` 的 import 绑定）。路由安装幂等，安装失败不会阻止引擎启动。

## 数据并行与其他并行拓扑

`engines` 的每个条目对应本 API Server 的 engine client（`engine_client.engine_core.core_engines`）所管理的一个调度侧 EngineCore，而不是每张 GPU 或每个 worker。条目的 `dp_rank` 是该 EngineCore 的全局数据并行 rank；`engine_id` 是 UCM 归一化后的引擎 id（已移除 vLLM 追加的 `_dp<N>` 后缀），因此两个 DP 副本可能具有相同 `engine_id`，请用 `dp_rank` 区分。顶层 `mode` 是所有条目的共同模式（不一致时为 `null`），`supported` 是所有条目 `supported` 的逻辑与。

一次请求的作用范围是该 API Server 的 engine client，而不是整个集群：

- **内部负载均衡（pure internal LB）的 DP**：API Server 的 client 管理全部 DP EngineCore（`core_engines` 包含全部 DP rank，包括远端连接的 EngineCore）。`GET` 会列出全部条目，`POST` 会扇出到全部 EngineCore，因此调用一个 API Server 的接口即可切换整个 DP 组。
- **hybrid 或外部负载均衡的 DP**：vLLM 让每个 client 只管理本机/本组 EngineCore（`local_engines_only`）。此时某个 API Server 的 `GET`/`POST` 只影响该次响应中 `engines` 列出的 EngineCore；需要对每个 API Server 调用同一接口才能切换全部副本。`mode` 与 `supported` 也只描述这次响应 `engines` 子集的状态。

服务不会发现其他 API Server，也不会新开控制通道；它只向处理该 HTTP 请求的 engine client 的每个 `core_engines` 条目发送 RPC。

**PP / PCP / DCP** 是同一个 EngineCore 调度器内部的并行维度（同一 DP 副本的 worker），不会增加 `engines` 条目，也不需要单独的开关：

- 门控位于外层 `UCMConnector` 门面的 `get_num_new_matched_tokens()`，在任何内部连接器 lookup 之前执行。PCP/DCP 使用 `UCMCPConnector`（`UCMLayerWiseConnector` → `UCMDirectConnector` 的子类），继承 `supports_runtime_mode_control = True`；direct、layer-wise、mock、FAWA、HLA 路径同样如此。`use_lite`、inference duration monitor 与 `UCMPDConnector` 占位连接器仍为 `supported: false`。
- **PP**：调度器仍只有一个外层 UCMConnector；各 stage 的 worker 工作已经体现在 connector metadata 中。切换为 `disabled` 后，新的调度 lookup 返回 `(0, False)`，不再规划新的 UCM 加载/卸载；在途的 metadata 驱动任务继续执行，不需要 worker 侧开关。
- **PCP / DCP**：模式门控位于 PCP/DCP 的 key scoping、block 布局和分片代码之上。切换模式不会改动拓扑、hash 或 cache 布局，只是让调度器在进入这些内部路径之前跳过外部查询。
- 上述结论来自代码路径分析以及 CPU 单元测试（包括多 EngineCore 扇出与连接器支持标志）；在投入生产前仍建议做一次真实多 GPU/NPU 的 PP/PCP/DCP 端到端验证。

## 可观测性

默认指标配置（`ucm/default_metrics_config.py`、`examples/metrics/metrics_configs.yaml`）已注册：

| 指标 | 类型 | 含义 |
| --- | --- | --- |
| `connector_runtime_mode` | gauge | 当前模式：`0` = enabled，`1` = disabled |
| `connector_runtime_mode_bypassed_requests_total` | counter | 因关闭而至少有一次外部 lookup 被绕过的请求数；同一请求 id 在结束前只计一次 |
| `connector_runtime_mode_transitions_total` | counter | 本调度侧连接器进程观察到的真实模式切换次数。该计数按 EngineCore 独立累计，一次切换扇出到 N 个 DP rank 后，跨 rank 求和会得到 N；统计逻辑操作次数请以 API 返回的 `changed` 为准，不要直接对各 rank 求和。 |

调度侧还会记录每次切换的日志（`UCM runtime mode switched ENABLED -> DISABLED`）；启动时若连接器不支持该开关会打印 warning。

## 范围与限制

- 开关只作用于新 lookup 的调度侧 UCM 外部缓存决策，不会停用模型、vLLM、Worker 执行、Store 健康检查或 GC，也不会删除数据。
- 支持设置 `supports_runtime_mode_control = True` 的 `UCMConnector` 门面路径：direct、layer-wise、CP、mock、FAWA、HLA。`use_lite`、`use_inference_duration_monitor` 以及 `UCMPDConnector` 占位连接器报告 `supported: false`，`POST` 返回 409。
- 仅提供 `enabled` / `disabled` 二元开关，不提供 `lite` 或 shadow 评估模式。
- 开关状态是进程内内存状态，不是分布式共识，也不跨重启持久化；重启后按配置的 `runtime_mode` 重新初始化。
- 需要 API Server 的 engine client 所管理的 vLLM v1 EngineCore；engine client 或 EngineCore RPC 不可用时接口返回 503。
- `engine_id` 是当前引擎进程的标识，不是跨重启稳定的主键：vllm-ascend 启动时会追加随机 UUID 后缀，重启后可能变化。监控或关联请使用 `dp_rank` 加 API Server/部署实例等稳定维度，不要将 `engine_id` 作为持久化键。

## 故障排查

| 现象 | 检查项 |
| --- | --- |
| GET 返回 503 | 确认 vLLM API Server 使用标准 engine client，且其 `engine_client.engine_core` 可达、EngineCore 正在运行。 |
| GET 返回 404 | 路由未挂载；确认 `ENABLE_UCM_PATCH=1`，且 vLLM API Server 布局属于上述支持的模块路径。 |
| `supported: false` / POST 返回 409 | 所选内部连接器未实现调度侧门控（见“范围与限制”）；请使用标准 `UCMConnector` direct/layer-wise 部署。 |
| POST 返回 500 | 某个 EngineCore 返回了无法聚合的状态（`enabled` / `mode` 缺失或矛盾）。请检查该 core 上的连接器及其版本；这与"不支持"不同，后者以 409 报告。 |
| `engines[].config_error` 出现 | `runtime_mode` 配置了非法取值，连接器已回退为 `enabled`。请修正启动配置中的取值并重启；该字段内容指明被拒绝的值。 |
| POST 返回 415 | 使用 `Content-Type: application/json` 发送 JSON 对象请求体。 |
| POST 返回 503 | EngineCore RPC 失败或超时；检查 `failed_engines`、API Server 日志及 EngineCore 是否仍在运行。若 `engines` 中列出了 core，说明切换已部分生效：先 `GET` 核对状态，或用相同请求体重试，再考虑切换为其他目标值。 |
| 重启后模式恢复旧值 | 符合预期：开关只在内存中，启动值来自 `runtime_mode`。 |
