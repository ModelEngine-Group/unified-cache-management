# 指标可视化（Prometheus / Grafana）

测试工具内置 Prometheus 抓取端点（纯 POSIX socket 手写 exposition format，无第三方依赖）：conf 开启
`metrics_exporter = on`（缺省端口 `metrics_exporter_port = 9450`）后，`GET /metrics` 返回下列指标文本。
指标由 `src/metrics/` 模块产出：执行器埋点（`MetricsCollector`）→ 聚合编排（`MetricsManager`）→ 文本渲染
（`MetricsExporter`）。

kv client conf 配置了 `client.clientId` 时，全部指标行统一追加 `client_id` 标签（多实例不同端口、同一
Prometheus job 抓取时据此区分实例，Grafana 大盘实例变量即取此值；未配置时输出不带该标签）。

## 指标清单（9 个 family）

| 指标名 | 类型 | 标签 | 口径 |
|---|---|---|---|
| `kvc_tt_io_duration_seconds` | summary | `op`、`quantile`（0.5/0.9/0.95/0.99/0.999/0.9999/0.99999） | 任务级时延（提交→完成，秒）；分位为滚动最近样本的近似（每接口 8192 个） |
| `kvc_tt_io_duration_seconds_sum` / `_count` | summary | `op` | 分接口时延累计（秒）/ 任务数；`rate(_sum)/rate(_count)` 得窗口 avg |
| `kvc_tt_io_duration_full_seconds` | histogram | `op`、`le` | 全程累计精确直方图（任务级，含 `_bucket/_sum/_count`）；`histogram_quantile` 查任意分位，`_sum/_count` 相除得全程 avg（与日志 Run summary 同口径） |
| `kvc_tt_ops_total` | counter | `op` | key 级操作数（全量口径：含未命中与失败 entry） |
| `kvc_tt_io_bytes_total` | counter | `op` | value 载荷字节（成功 entry 口径；exist/delete 无载荷恒 0） |
| `kvc_tt_errors_total` | counter | - | 失败操作数（提交/等待失败与 entry 级错误，不含 NOT_FOUND 观察） |
| `kvc_tt_notfound_total` | counter | - | NOT_FOUND 观察计数（get/delete 打不存在 key 的正常观察，非失败） |
| `kvc_tt_rdma_xmit_bytes_total` / `kvc_tt_rdma_rcv_bytes_total` | counter | `device` | RDMA 网卡收发字节（机器级整卡口径，conf `metrics_rdma_device` 指定或自动探测；RDMA 不可用时整个 family 不输出） |
| `kvc_tt_uptime_seconds` | gauge | - | 运行时长（调度器启动起，秒） |

`op` 标签取值：`exist` / `put` / `get` / `delete`。

## Prometheus 抓取配置

```yaml
scrape_configs:
  - job_name: kvc-tt
    scrape_interval: 15s   # 分位为滚动样本近似，建议 ≤15s 粒度
    static_configs:
      - targets: ['<kvc-tt 主机>:9450']
    metrics_path: /metrics
```

多实例：各实例 conf 配不同 `metrics_exporter_port`，同一 job 多 target 抓取即可（client_id 标签区分）。

## Grafana 接入

1. 添加 Prometheus 数据源（指向上方 server）；
2. Dashboards → Import，上传本目录 `grafana/kvc_tt_dashboard.json`，选择数据源即可。

面板覆盖（v5）：分接口 IOPS / 每实例总 IOPS / 分接口时延（put/get/delete/exist 各一块，7 分位 + 窗口
avg）/ 全程精确分位 + avg / value 吞吐 / RDMA 网卡带宽 / 错误与未命中速率；全部图例带 Last/Max/Min/Avg
统计列，实例经 `client_id` 变量筛选。

同目录另有早期极简概览盘 `kvc-tt-overview.json`（7 面板，查询仍有效但无实例区分与上述新增口径），功能
已被 `kvc_tt_dashboard.json` 覆盖。
