# 指标可视化（Prometheus / Grafana）

测试工具内置 Prometheus 抓取端点（纯 POSIX socket 手写 exposition format，无第三方依赖）：conf 开启
`metrics_exporter = on`（缺省端口 `metrics_exporter_port = 9450`）后，`/metrics/snapshot` 返回最近发布的 1 秒快照，`/metrics` 返回累计指标和滚动分位。
指标由 `src/metrics/` 模块产出：执行器埋点（`MetricsCollector`）→ 聚合编排（`MetricsManager`）→ 文本渲染
（`MetricsExporter`）。

kv client conf 配置了 `client.client_id` 时，全部指标行统一追加 `client_id` 标签（多实例不同端口、同一
Prometheus job 抓取时据此区分实例，Grafana 大盘实例变量即取此值；未配置时输出不带该标签）。

## 1 秒快照（`/metrics/snapshot`）

`p99_interval_s` 决定发布周期，默认 10 秒。每个周期取最后一个完整秒，默认第一个窗口为测试开始后的
`[9s, 10s)`，第二个为 `[19s, 20s)`。Submit、Wait 按各自的 API 返回时刻归窗，E2E 和请求完成量按 Wait 返回时刻归窗。
提交失败按 Submit 返回时刻记入 IOPS 和错误数。每个窗口包含该秒内的全部相关返回。

worker 累加本线程的计数、直方图和最大值。指标线程在窗口结束后汇总一次，HTTP 线程读取已生成的文本。
每个指标都带窗口结束的 Prometheus 样本时间戳。同一窗口反复抓取时返回相同的样本时间和数值。
空窗口的吞吐和样本数为 0，延迟分位留空。分位按直方图估计，最大值来自实际样本。

| 指标（均为 gauge） | 标签 | 口径 |
|---|---|---|
| `kvc_tt_snapshot_end_seconds` | | 窗口结束的 Unix 时间，单位秒 |
| `kvc_tt_snapshot_iops` | `op` | 该秒已记账的 key 数 |
| `kvc_tt_snapshot_bytes_per_second` | `op` | 该秒完成的成功载荷字节数 |
| `kvc_tt_snapshot_errors_per_second` / `kvc_tt_snapshot_notfound_per_second` | | 该秒错误/未命中 key 数 |
| `kvc_tt_snapshot_latency_samples` | `op`、`stage`、`basis` | 该秒延迟样本数，`basis=io` 按 key 数，`basis=batch` 按 batch 数 |
| `kvc_tt_snapshot_latency_seconds` | `op`、`stage`、`basis`、`stat` | 该秒延迟分位、均值（`avg`）及真实最大值（`1`），单位秒 |

延迟指标的 `op="all"` 表示由全部接口的直方图汇总后计算的结果。

## 累计指标清单（`/metrics`）

| 指标名 | 类型 | 标签 | 口径 |
|---|---|---|---|
| `kvc_tt_io_duration_seconds` | summary | `op`、`quantile`（0.5/0.9/0.95/0.99/0.999/0.9999/0.99999/1） | 端到端 batch 实际时延按 key 数加权（秒）；每 worker 每接口最近 8192 个 batch 样本，quantile=1 为滚动最大值 |
| `kvc_tt_io_duration_seconds_sum` / `_count` | summary | `op` | sum(batch 时延 × key 数，秒) / 已取得结果的 key 数；`rate(_sum)/rate(_count)` 得窗口 IO 加权 avg |
| `kvc_tt_io_duration_full_seconds` | histogram | `op`、`le` | 全程累计 IO 加权端到端直方图（纳秒分桶，含 `_bucket/_sum/_count`）；每桶累计 key 数，`histogram_quantile` 估计分位 |
| `kvc_tt_batch_duration_seconds` | summary | `op`、`quantile` | E2E batch 粒度滚动分位及 `_sum/_count`（batch 原始延迟之和、batch 数） |
| `kvc_tt_batch_duration_full_seconds` | histogram | `op`、`le` | 全程累计 batch 粒度 E2E 直方图，每桶累计 batch 数 |
| `kvc_tt_io_duration_max_seconds` | gauge | `op` | E2E 全程实际最大任务延迟，两种统计口径共用 |
| `kvc_tt_api_duration_seconds` | summary | `op`、`stage`、`quantile` | Submit、Wait 调用往返的 IO 加权滚动分位及 `_sum/_count`（按 key 数），含失败返回 |
| `kvc_tt_api_duration_full_seconds` | histogram | `op`、`stage`、`le` | Submit、Wait 全程累计 IO 加权直方图 |
| `kvc_tt_api_batch_duration_seconds` | summary | `op`、`stage`、`quantile` | Submit、Wait batch 粒度滚动分位及 `_sum/_count`（调用原始延迟之和、调用次数） |
| `kvc_tt_api_batch_duration_full_seconds` | histogram | `op`、`stage`、`le` | Submit、Wait 全程累计 batch 粒度直方图，每桶累计调用次数 |
| `kvc_tt_api_duration_max_seconds` | gauge | `op`、`stage` | Submit、Wait 全程实际最大调用延迟，两种统计口径共用 |
| `kvc_tt_batches_total` | counter | `op` | 已取得任务结果的 batch 数，与 E2E 延迟样本一一对应 |
| `kvc_tt_api_calls_total` | counter | `op`、`stage` | Submit、Wait 实际返回的调用次数（含失败） |
| `kvc_tt_ops_total` | counter | `op` | key 级操作数（全量口径：含未命中与失败 entry） |
| `kvc_tt_io_bytes_total` | counter | `op` | value 载荷字节（成功 entry 口径；exist/delete 无载荷恒 0） |
| `kvc_tt_errors_total` | counter | - | 失败操作数（提交/等待失败与 entry 级错误，不含 NOT_FOUND 观察） |
| `kvc_tt_notfound_total` | counter | - | NOT_FOUND 观察计数（get/delete 打不存在 key 的正常观察，非失败） |
| `kvc_tt_uptime_seconds` | gauge | - | 运行时长（调度器启动起，秒） |

`op` 标签取值：`exist` / `put` / `get` / `delete`。

## 分段延迟

工具固定采集 E2E、Submit 和 Wait 延迟。每次实际调用只采集一个 batch 样本，保存其原始延迟和 key 数。
每个 key 赋予所属 batch 的完整延迟。
滚动分位按 batch 延迟排序，同时计算两种口径：

- IO 加权：累计 key 数至 `ceil(分位 × 总 key 数)` 取对应 batch 的延迟；AVG = sum(batch 延迟 × key 数) / 总 key 数。
- Batch 粒度：每个 batch 权重为 1，取第 `ceil(分位 × batch 数)` 个 batch 的延迟；AVG = sum(batch 延迟) / batch 数。

例如 99 个 key 的 batch 延迟 1ms，1 个 key 的 batch 延迟 10ms，IO 加权 P99 为 1ms，batch 粒度 P99 为 10ms。
两种口径的 Max 均为真实 batch 最大延迟。两套统计共用计时、样本环形缓冲区及分桶索引。

| 阶段 | 计时范围 |
|---|---|
| Submit（`stage="submit"`） | QueryAsync / StoreAsync / LoadAsync / DeleteAsync 的入口至返回 |
| Wait（`stage="wait"`） | Wait 的入口至返回，含超时等错误返回 |
| E2E（已有 IO duration 指标） | 异步接口入口至 Wait 返回任务结果，含 Submit 后在飞等待及 Wait；NOT_FOUND 等数据结果计入，未取得任务结果的提交/等待失败不计入 |

四个时间点均使用单调时钟，纳秒存储，Prometheus 按秒导出。每个 worker 独立预分配样本和直方图，
运行中滚动快照跳过已被覆盖的槽位，确保延迟与 key 数成对读取。最终汇总在 worker 退出后读取累计数据。
抓取 `/metrics` 时每组滚动样本排序一次。每个样本同时更新两组直方图和累计延迟总和。
直方图分位为按相应权重的桶内插值估计，滚动分位取 nearest-rank 对应的真实 batch 纳秒样本。
summary 的 quantile=1（Prometheus 新版本可能显示为 1.0）为滚动样本最大值。Run summary 和累计 max gauge 为全程实际最大值。全程直方图分位估计受实际最大值约束。

## Prometheus 抓取配置

```yaml
scrape_configs:
  - job_name: kvc-tt-snapshot
    scrape_interval: 5s
    static_configs:
      - targets: ['<kvc-tt 主机>:9450', '<kvc-tt 主机>:9451', '<kvc-tt 主机>:9452', '<kvc-tt 主机>:9453', '<kvc-tt 主机>:9454', '<kvc-tt 主机>:9455', '<kvc-tt 主机>:9456', '<kvc-tt 主机>:9457']
    metrics_path: /metrics/snapshot
    honor_timestamps: true
```

多实例建议使用 9450–9457 端口，实例 i 配置 9450+i，并为各实例配置不同 client_id。各实例 conf 配不同 `metrics_exporter_port`，同一 job 多 target 抓取即可（client_id 标签区分）。
采集周期建议短于快照发布周期。缩短 `p99_interval_s` 时，相应缩短 `scrape_interval`，以便读到下一次发布前的快照。

## Grafana 接入

1. 添加 Prometheus 数据源（指向上方 server）；
2. 数据源的 Scrape interval 设置为与 Prometheus 实际抓取周期一致（示例 5s）；
3. Dashboards → Import，上传本目录 `grafana/kvc_tt_dashboard.json`，选择数据源即可。

面板覆盖 key IOPS、Batch QPS / API QPS、延迟样本 IOPS、value 吞吐、错误与未命中速率以及延迟分位。
key IOPS 统计每个 key 的全部结果（含未命中和失败）。Batch QPS 的 E2E 系列使用完成等待、取得任务结果的任务数；
Submit/Wait 系列使用对应 API 返回次数（含失败）。
延迟样本 IOPS 使用各阶段的 key 加权样本数。
例如每秒完成 100 个、每批 32 key 的成功请求，key IOPS 为 3200，E2E Batch QPS 为 100。

看板用点显示各个 1 秒快照，默认每 5 秒刷新。查询按图表步长提取该步内发布的最后一份快照，未发布快照的时间段留空。
缩小时间范围可以减少图表步长，观察单个采样秒。

延迟组先显示独立 E2E P99 和 P50 面板，随后显示 E2E 窗口分位、平均值、最大值以及各接口三阶段延迟面板。
`延迟统计口径` 可多选 IO 加权、批请求，默认 IO 加权，选择 All 同时显示两种口径。图例标注对应口径。
全部图例带 Last/Max/Min/Avg 统计列，按 Last 非空值降序排列，实例经 `client_id` 变量筛选。

顶部 `延迟统计项` 支持多选 P50、P90、P95、P99、P99.9、P99.99、P99.999、平均值、
窗口实际最大值。默认显示 P99、平均值、窗口最大值。选择同时应用于延迟总览和各接口面板，独立 E2E P99/P50 面板保持固定分位。
`延迟阶段` 多选 E2E、Submit、Wait，控制 Batch QPS、延迟样本 IOPS 和四个分接口延迟面板。
`接口类型` 筛选 key IOPS、Batch QPS、带宽和分接口延迟面板。E2E 总览、错误与未命中速率按全局所有接口统计。

从 v12 开始原有 IO duration summary/histogram 的 `_count` 统计 key 数（旧版为 batch 数），`_sum` 为批延迟乘 key 数的累加值，TTFT 平均值按 IO 加权。v13 新增 batch duration 指标，其 `_count` 统计 batch 数。升级时同步替换工具与看板，旧版 batch 粒度查询可切换至 batch duration 指标。
