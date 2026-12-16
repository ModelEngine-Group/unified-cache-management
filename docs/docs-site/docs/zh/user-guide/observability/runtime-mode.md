# 运行时开关（Runtime Mode Control）

在 vLLM 引擎中部署 UCM 之后，可以通过引擎的 HTTP 接口在线开启或关闭 UCM 的缓存逻辑，无需重启服务；同一个接口也可以查询调度侧**当前**是否已经开启 UCM。

它适合在故障时快速把 UCM 移出请求路径、对比开启/关闭 UCM 时的延迟，或者在不改部署配置的情况下做维护。关闭 UCM 不会删除外部缓存中的数据。

## 前置条件

- 引擎使用 vLLM，并通过 `--kv-transfer-config` 选择 UCM 的 `UCMConnector`。
- 启动引擎前设置了 `ENABLE_UCM_PATCH=1`（见 [vLLM 快速开始](../quick_start/index.md)），使 UCM 补丁钩子在 API Server 进程中生效。
- 跨主机部署时，API Server 进程与 EngineCore 调度进程必须能看到同一个控制文件路径。单机部署默认使用系统临时目录下按 `engine_id` 区分的路径，天然共享。

接口挂载在 vLLM 现有的 OpenAI API Server 上：

```text
GET  /v1/ucm/runtime_mode
POST /v1/ucm/runtime_mode
```

路径以 `/v1` 开头，因此 vLLM 的 `--api-key` / `VLLM_API_KEY` 鉴权对它会照常生效。配置了 API Key 时，请在下面命令中加上 `-H "Authorization: Bearer $VLLM_API_KEY"`。

## 查询当前状态

```bash
curl -s http://127.0.0.1:8000/v1/ucm/runtime_mode
```

返回示例：

```json
{
  "engine_id": "engine-0",
  "mode": "enabled",
  "enabled": true,
  "desired_mode": "enabled",
  "desired_enabled": true,
  "pending": false,
  "supported": true,
  "controllable": true,
  "engine_running": true,
  "stale": false,
  "connector": "UCMDirectConnector",
  "connectors": ["UCMDirectConnector"],
  "scheduler_pids": [12345],
  "scheduler_statuses": [
    {
      "pid": 12345,
      "mode": "enabled",
      "enabled": true,
      "supports_runtime_mode_control": true,
      "connector": "UCMDirectConnector",
      "engine_id": "engine-0",
      "updated_at": 1760000000.0,
      "age_s": 0.4,
      "stale": false
    }
  ],
  "updated_at": 1760000000.0,
  "poll_interval_s": 1.0,
  "control_file": "/tmp/ucm_runtime_control_engine-0.json",
  "source": "vllm_config"
}
```

判断“现在是否开启”请使用调度侧实际观察到的 `enabled`（或 `mode`），而不是配置文件里的初始值。还没有存活的调度进程回报时，`enabled` 为 `null`；此时请结合 `engine_running`、`stale`、`supported`、`desired_mode` 判断。

| 字段 | 含义 |
| --- | --- |
| `mode`、`enabled` | 所有存活调度进程观察到的生效模式；只有 `enabled` 时为 `true`。`null` 表示尚未确认、正在切换或连接器不支持。 |
| `desired_mode`、`desired_enabled` | 控制文件中当前写入的目标模式；控制文件尚不存在时为 `null`。 |
| `pending` | 目标模式与生效模式不一致，或多个调度进程尚未收敛时为 `true`。 |
| `supported` | 当前 UCM 连接器是否实现了运行时门控；为 `false` 时 POST 不会生效。 |
| `controllable` | 被 `runtime_control_enabled: false`、`runtime_control_file: ""` 固定，或连接器不支持时为 `false`。 |
| `engine_running` | 至少存在一条存活的调度进程状态记录。 |
| `stale`、`scheduler_statuses` | 有状态记录但没有活跃记录时 `stale` 为 `true`；已退出进程的记录会被忽略。 |
| `connector`、`connectors`、`scheduler_pids` | 回报状态的内部连接器类名与调度进程 PID。 |
| `control_file`、`source`、`poll_interval_s` | 解析出的控制文件路径、选择来源（`vllm_config`、`environment`、`discovered`）及调度轮询间隔。 |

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

`{"mode": "enabled"}` / `{"mode": "disabled"}`（以及 `on` / `off` 等别名）与 `{"enabled": true}` / `{"enabled": false}` 等价。同时提供两个字段时，只有取值一致才会被接受。

`POST` 会原子写入控制文件，并等待调度侧确认：

- 查询参数 `wait` 以秒为单位，默认 `5`；`?wait=0` 表示写入后立即返回。
- **200** 且 `"applied": true`：所有存活调度进程均已报告目标模式；响应同时给出 `previous_mode` 与 `changed`。
- **202** 且 `"applied": false`、`"pending": true`：文件已写入，但等待窗口内尚未收到确认。通常再等一个轮询周期（默认 1 秒）即可；调度步较长时可能更久。请用 GET 接口确认。
- **400** 请求体不合法；**404** 未找到 UCM 运行时目标；**409** 模式被配置固定、连接器不支持，或同机存在多个引擎需要显式指定 `engine_id`；**500** 控制文件写入失败。

同机运行多个 UCM 引擎，或者 API Server 无法从 `kv_transfer_config` 推出发动机 id 时，可以显式指定：

```bash
curl -s 'http://127.0.0.1:8000/v1/ucm/runtime_mode?engine_id=engine-0'
curl -s -X POST 'http://127.0.0.1:8000/v1/ucm/runtime_mode?engine_id=engine-0' \
  -H 'Content-Type: application/json' -d '{"enabled": false}'
```

数据并行（DP）副本的 `engine_id` 可能带有 `_dpN` 后缀；同一 engine 的各 DP 副本共享同一个控制文件，查询结果会列出所有存活调度进程的 PID。

## 行为与切换语义

开关在调度侧的 UCM 查询决策点（`get_num_new_matched_tokens`）被读取：

- **`disabled`**：跳过 UCM 外部查询，直接按外部缓存完全未命中返回；vLLM 回到本地重算路径，不规划 UCM 加载或卸载。该请求此前残留的调度侧计划（例如抢占前的计划）会被清理。
- **`enabled`**：恢复正常 UCM 行为，新决策重新执行外部查询、加载与卸载规划。
- **在途工作不受影响**：切换前已经规划并下发到 metadata 的加载/卸载仍由 worker 正常执行；只有调度侧观察到切换之后的新决策使用新模式。
- **关闭期间的请求不会回补**：重新开启后，仅对之后的新调度决策生效。
- **不会清空缓存**：开关不会清理外部存储或断开 Store；如需清空请使用已有的存储运维方式。
- **收敛时间**：调度进程按 `runtime_control_poll_interval_s`（默认 1 秒）轮询控制文件。多个 DP 调度进程尚未收敛时，`enabled` 可能短暂为 `null` 且 `pending` 为 `true`。

## 配置项

以下字段是可选的，位于 UCM 启动配置（`kv_connector_extra_config.UCM_CONFIG_FILE` 指向的 YAML，或内联的 `kv_connector_extra_config`）根级。不需要修改默认值时，整段可以省略：

```yaml
runtime_mode: "enabled"              # enabled | disabled；启动时没有有效控制文件时的兜底模式
runtime_control_enabled: true        # false 会固定 runtime_mode，并禁用 HTTP 开关
runtime_control_poll_interval_s: 1.0
# runtime_control_file: /shared/ucm_runtime.json
#   不写本项：使用按 engine_id 的默认临时文件。
#   显式写空字符串 ""：关闭轮询。
```

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `runtime_mode` | `enabled` | **启动兜底模式，不是当前模式**。仅在引擎启动时控制文件不存在或内容无效时使用；启动时已有有效控制文件则以文件内容为准。 |
| `runtime_control_enabled` | `true` | 设为 `false` 时模式固定为 `runtime_mode`；GET 返回 `controllable: false`，POST 返回 409。 |
| `runtime_control_file` | 按 engine 的临时文件 | 显式控制文件路径；空字符串关闭轮询（等同 `runtime_control_enabled: false`）。优先级：本项 > `UCM_RUNTIME_CONTROL_FILE` 环境变量 > `<系统临时目录>/ucm_runtime_control_<engine_id>.json`。 |
| `runtime_control_poll_interval_s` | `1.0` | 调度侧轮询间隔（秒）。负数或非法（非有限）值回退为 `1.0`；`0` 会在每次调度回调时检查，仅用于测试/紧密轮询，不建议生产使用。 |

`UCM_RUNTIME_CONTROL_FILE` 仅当启动配置未设置 `runtime_control_file` 时作为进程级兜底。若在共享环境中设置，它会让该主机上的所有引擎共用同一个控制文件。

### 启动兜底、删除文件与轮询的语义

- `runtime_mode` **不是当前模式**。引擎启动时，调度侧控制器会优先应用已存在且合法的控制文件；只有该文件不存在或无效时，才使用 `runtime_mode`（默认 `enabled`）。
- 运行中**删除控制文件**时，控制器保持最后一次观察到的模式，**不会**回退到 `runtime_mode`，也不会清空缓存。重新创建内容合法的控制文件后，会在下一次轮询时生效；如果删除后重启引擎且文件仍不存在，才会重新使用 `runtime_mode`。
- `runtime_control_poll_interval_s` 存在的原因是 API Server 与 EngineCore 调度器是不同进程：通过轮询共享文件传播开关可移植，不需要新增 RPC 通道或端口。调大：文件检查更少，但切换生效更慢（若 `POST` 的 `wait` 小于轮询间隔，可能返回 `202 pending`）。调小：切换收敛更快，但文件检查更频繁。**`0` 表示每次调度回调都检查**，适合测试，不建议生产使用。
- 默认 `1.0 s` 的开销可以忽略：每次相关调度回调只做一次单调时钟判断，未到间隔直接返回；最多每个间隔对本地文件做一次 `stat()`，只有 `(mtime, size)` 签名变化才读取解析 JSON 并写一次状态文件。worker 进程完全不轮询。推理路径上只增加调度热路径的一次很小的检查；HTTP 的 `wait` 参数只控制请求等待确认的时间，与轮询频率无关。

### 控制文件与状态文件

HTTP 接口本身是一个文件协议的便捷封装，也可以直接查看：

```bash
CTRL="${TMPDIR:-/tmp}/ucm_runtime_control_engine-0.json"
cat "$CTRL"                         # 例如 {"mode": "disabled"}

# 原子手工写入（优于直接用 echo > 覆盖）
printf '{"mode": "disabled"}' > "$CTRL.tmp" && mv "$CTRL.tmp" "$CTRL"
```

- 控制文件支持 JSON `{"mode": "enabled"|"disabled"}`、`{"enabled": true|false}` 或裸字符串。
- 非法或只写了一半的内容会被忽略：保持上一次观测到的模式，并在下一次轮询重试；失败会计入 `connector_runtime_mode_control_read_errors_total`。
- 控制文件运行时消失会保持最后一次观测到的模式；若启动时控制文件已存在，会在第一次轮询间隔之前立即生效，因此重启前设置的模式会保留，直到控制文件被修改，或文件被删除后引擎重启。
- 每个调度进程会写 `<control_file>.status.d/<host>_<pid>.json`，记录观察到的模式、连接器名称、engine id 与存活心跳；同一主机上已退出进程的状态文件会被立即忽略，来自其它主机的记录则按心跳过期判断。这些是内部文件，建议通过 GET 接口查询。

## 可观测性

默认指标配置（`ucm/default_metrics_config.py`、`examples/metrics/metrics_configs.yaml`）已注册：

| 指标 | 类型 | 含义 |
| --- | --- | --- |
| `connector_runtime_mode` | gauge | 当前模式：`0`=enabled，`1`=disabled（跨进程取最新值）。 |
| `connector_runtime_mode_bypassed_requests_total` | counter | 因关闭模式按外部缓存完全未命中处理的请求数。 |
| `connector_runtime_mode_transitions_total` | counter | 调度侧观察到的模式切换次数。 |
| `connector_runtime_mode_control_read_errors_total` | counter | 控制文件读取或解析失败次数。 |

调度侧还会记录每次切换的日志（`UCM runtime mode switched ENABLED -> DISABLED ...`），并在每个进程首次进入旁路时打印一次提示。

## 范围与限制

- 开关作用于 UCM 的**调度侧外部缓存决策**，不会改变模型计算、vLLM 自身的 HBM 前缀缓存、Store 健康检查或已经在外部存储中的数据。
- 支持 `UCMConnector` 调度门控覆盖的内部连接器：direct、layer-wise、CP、mock、FAWA 与混合线性注意力（HLA）。绕过该门控的连接器（例如 `use_lite`、推理耗时监控连接器、PD 占位连接器）会报告 `supported: false`，控制文件对它们不生效。
- 仅提供二元 `enabled` / `disabled`；用于评估命中率的 `use_lite` trace 连接器不是在线模式。
- 同机多引擎：当发现多个存活引擎，或 vLLM 内部生成了 engine id 时，请通过 `?engine_id=` 指定；在启动配置中显式设置 `runtime_control_file` 最可靠。
- 该机制依赖 API Server 与调度进程共享文件路径。若两者不在同一容器/主机，必须把同一路径挂载给双方。

## 故障排查

| 现象 | 检查项 |
| --- | --- |
| GET 返回 404 | 确认启动前设置了 `ENABLE_UCM_PATCH=1`、引擎使用 `UCMConnector`，并且启动配置没有关闭运行时控制。 |
| `supported: false` | 所选内部连接器未实现调度门控（见“范围与限制”）；尝试标准的 `UCMConnector` direct/layer-wise 部署。 |
| `enabled: null` 且 `engine_running: false` | 没有存活调度状态匹配解析出的控制路径；检查是否多引擎/多容器或 `engine_id` 不匹配，尝试 `?engine_id=`。 |
| POST 返回 202 且 GET 一直 `pending: true` | 调度侧还未轮询：等待至少一个 `runtime_control_poll_interval_s`，检查是否有长调度步或控制文件路径不一致。 |
| POST 返回 409 | 查看 `controllable` / `supported`；配置固定或同机多引擎需要处理。 |
| 手工修改文件后模式未变 | 确认路径与 GET 的 `control_file` 一致、内容合法；查看 UCM 日志中的 `runtime mode` 告警。 |
