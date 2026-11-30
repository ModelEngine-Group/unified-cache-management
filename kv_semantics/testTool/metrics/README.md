# testTool 指标对接（Prometheus / Grafana）

testTool 内置 Prometheus 抓取端点（纯 POSIX socket 手写 exposition format，无第三方依赖）：conf 开启
`metrics_exporter = on`（缺省端口 `metrics_exporter_port = 9450`）后，`GET /metrics` 返回下列指标文本。
指标由 `src/metrics/` 模块产出：执行器埋点（`MetricsCollector`）→ 聚合编排（`MetricsManager`）→ 文本渲染
（`MetricsExporter`）。

## 指标清单（7 个 family）

| 指标名 | 类型 | 标签 | 口径 |
|---|---|---|---|
| `testtool_io_duration_seconds` | summary | `op`、`quantile`(0.5/0.9/0.99) | 任务级时延（提交→完成，秒）；分位为滚动最近样本的近似（每接口 8192 个） |
| `testtool_io_duration_seconds_sum` | summary | `op` | 分接口任务时延累计（秒） |
| `testtool_io_duration_seconds_count` | summary | `op` | 分接口完成任务数 |
| `testtool_ops_total` | counter | `op` | key 级操作数（全量口径：含未命中与失败 entry） |
| `testtool_io_bytes_total` | counter | `op` | value 载荷字节（成功 entry 口径；exist/delete 无载荷恒 0） |
| `testtool_errors_total` | counter | - | 失败操作数（提交/等待失败与 entry 级错误，不含 NOT_FOUND 观察） |
| `testtool_notfound_total` | counter | - | NOT_FOUND 观察计数（get/delete 打不存在 key 的正常观察，非失败） |
| `testtool_uptime_seconds` | gauge | - | 运行时长（调度器启动起，秒） |

`op` 标签取值：`exist` / `put` / `get` / `delete`。

## Prometheus 抓取配置

```yaml
scrape_configs:
  - job_name: testtool
    scrape_interval: 15s   # 分位为滚动样本近似，建议 15s 粒度
    static_configs:
      - targets: ['<testTool 主机>:9450']
    metrics_path: /metrics
```

## Grafana 接入

1. 添加 Prometheus 数据源（指向上方 server）；
2. Dashboards → Import，上传本目录 `grafana/testtool-overview.json`，选择数据源即可。

面板覆盖：分接口 IOPS / 分接口吞吐 / P99 时延（分接口）/ 任务完成速率 / 错误率 / 未命中观察速率 / 运行时长。
