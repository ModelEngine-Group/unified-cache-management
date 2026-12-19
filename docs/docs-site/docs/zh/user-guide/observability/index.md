# 运行与排障

先确认请求能够完成，再检查外部缓存是否复用，最后分析性能与故障。不同信号回答的问题不同：服务健康反映引擎状态，缓存命中反映匹配结果，传输与错误指标反映存储操作。

| 当前问题 | 操作入口 |
| --- | --- |
| 配置是否真正启用了外部复用？ | [验证外部缓存](verify-cache.md) |
| 服务运行期间怎样在线开关 UCM？ | [运行时开关（Runtime Mode Control）](runtime-mode.md) |
| 怎样采集和查看运行指标？ | [接入指标监控](metrics.md) |
| 后端为何停止接收缓存操作？ | [存储健康检查](health-metrics.md) |
| 上线前怎样分析前缀复用机会？ | [Trace 模式](../diagnostics/trace-mode.md) |
| 出现错误日志或初始化失败？ | [故障排查](../../reference/troubleshooting.md) |
| 指标的单位、标签和分母是什么？ | [指标与统计口径](metrics-reference.md) |

比较延迟或吞吐时，保持输入与负载一致。临时查看指标或网卡流量，可以使用[工具集](../../toolkit/index.md)。
