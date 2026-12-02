# testTool Release Note

面向使用者的功能与缺陷修复说明，按日期倒序（最新在前）。仅收录影响使用的变化：新增能力、行为变更、配置与 input 语法调整、缺陷修复；纯内部重构与文档维护不记录，当日无使用者可感知变化时不强行追加。

更新约定：每个工作日中午 / 晚 24 点汇总当日变化更新本文件。语法与配置的完整说明以 `input/readme.md`、`conf/test_config.conf` 行内注释与 `sop/` 目录为准。

## 2026-12-02

- 变更：适配 kv client 日志配置化（log.* 键族为日志配置唯一入口）——kv_client.conf 与两个 demo kv client conf 尾部新增 log.* 模板段（目录/级别/控制台/轮转，含缺省与取值注释），显式 `log.console=on`（SDK 缺省 off，测试场景默认开便于测试人员直接看日志）；SOP 0-4 与一键构建脚本清除已失效的 `KV_LOG_TO_FILE` / `KV_LOG_LEVEL` 环境变量前缀。
- 变更：适配 kv client 日志配置 v1.2——按调用点限流旋钮迁入 conf 键（`log.rate_limit_enabled` / `log.rate_limit_window_ms` / `log.rate_limit_max_logs`，后两者值域 [1,+∞) / [1,3]、超界启动显式拒绝），`KV_LOG_RATE_LIMIT_ENABLE` 环境变量删除，SOP/README/脚本启动命令同步清除；模板段显式 `log.rate_limit_enabled=off`（SDK 缺省 on：同一调用点 60s 窗口内最多 3 条、超出静默丢弃，testTool 多节点建链场景要完整 Init 日志故显式关闭）。
- 新增：RoCE 模板段注明对端 KV store 配套要求（PR #1829 后语义）——backend 取 cpu / cpu_roce（别名）自动携带 send_response（store 侧无需配）；cpu backend 必须显式配 `asu_roce_gid_index`（本端可自动解析、对端必配，两侧不对称）；收侧 `roce_rq_depth` 封顶每 QP 在飞请求数（高并发 IO 间歇 RESOURCE_BUSY 的排障入口），对端 `asu_max_inflight_kv_per_qp` 与其广播的 ioq_depth 进一步封顶；client 侧键别名一并注明（`gid_index` / `roce_port` / `ioq_depth`）。另补漏列的 `transport.sc` 键行（exist 查询 seek 控制：true 逐 key 结果为缺省、false 聚合模式；对端键 `asu_sc`）。
- 新增：kv_client.conf 系统梳理补齐既有但漏列的配置键——FAKE 后端五键模板段（`transport.fake_backend.path / latency_us / complete_immediately / worker_threads / device_id`，**缺省 1ms 注入延迟**是 FAKE 时延指标底噪，纯净链路开销配 0；键须带 transport. 前缀，裸写会被解析层静默丢弃）；client 提交队列容量 `client.max_inflight_tasks` 与共享 provider 开关 `client.asu_shared_provider`；路由类型 MAGLEV 选项（`client.maglev.table_size`）；SQE 字段键族（`kv_ns_id` / `dtype` / `dspec` / `lr` / `kernel_count` / `quiet_count` / 遗留 `timeout` 警示勿配）；视图入口顶层键 `view_service_addrs`；AICPU 专属 13 键以指引形式注明（见 kv-test.md 表）。附带甄别：kv-test.md 示例中的 `asu.client_library_path / asu.transport_library_path` 为 kv-test 工具运行时代理的专属键（testTool 无此消费链，配置无效）。
- 重构：kv_client.conf 与两个 demo kv client conf（demo_cpuio / demo_npuio）注释体例规范化——统一编号段头（客户端 / 日志 / 键解析与路由 / 传输 / 端点 / 传输专属 / M800 视图），单键单行注释，机制性叙述删除（细节由 guide 文档承载）、坑点保留最短形式，demo 的 M800 模板段压缩为指引 + 键行（语义引至主文件段 9.1）；键与值零变更（主文件活跃键 17 行逐字一致、模板键行仅新增 `kv_ns_id`，两 demo 活跃键与模板键行集合零变更），主文件 226→172 行、demo_cpuio 111→95 行、demo_npuio 93→77 行；test 侧三个 conf 维持原体例不动（行内注释为 testTool 自有 parser 合法形态）。
- 变更：跟随 debug 仓 feature/kvc_log/20261202 终版（18698223 / 33d1ef8a）修正文档——非法 log.* 值（值域外 / 非法枚举）由 WARN+回退缺省改为启动即报错退出（LoadFromFile 返回 INVALID_ARGUMENT，消息含键名与期望域）；日志初始化提前至配置解析完成后（解析期日志直接落配置文件，不再产生 `kvc_p{pid}_info.log` 兜底文件双文件现象）；Init 侧再 ApplyConfig 幂等（同配置无感）。sop/1 / sop/3 / sop/4 排障说明同步修正；conf 模板段值域与"超界启动显式拒绝"表述与终版一致无需改。

## 2026-12-01

- 变更：input 的 get/put length 取消 512 字节对齐启动期校验（key / offset / 24 位上限等其余校验保留）。注意：当前版本协议层编码校验仍按 512 对齐拒绝非对齐 length，真实链路以运行期错误码暴露，协议侧放开后全链路生效。
- 修复：指标采集器注册与 Prometheus 抓取 / 汇总线程的并发读写窗口（注册移至执行器准备阶段，先于线程启动）。
- 变更：运行中 Ctrl+C / SIGTERM 中断不打完成标记，改打独立中断标记 `======Test Interrupted (signal)=======`（退出码仍 0，中断非失败）——自动化按完成标记判定时半程跑不再被误判为通过。
- 修复：SIGTERM（kill 默认信号）接入优雅中断路径（此前走默认动作立即终止、异步日志丢盘），`stop-instances.sh` 的"SIGTERM 优雅退出"自此成立。

## 2026-11-30

- 变更：生成式批量 num 取消 65536 上限（仍要求正整数）；批条数超过 buffercount 的任务按 build failed 跳过，进程失败码退出。
- 新增：多进程同名配置批量修改脚本 `scripts/change_conf.sh`——按描述文件 `scripts/change_conf.txt` 一次改完 test_config_0/1/2... 类多进程 conf，每实例同一配置项可取不同值（绑核 / deviceid / 端口错开），支持 dry-run 与备份，用法见脚本头。
- 新增：全部 kv client 类 conf 尾部内嵌 M800 view service 配置模板（纯注释段，副本中取消注释启用；master 7 键 / worker 3 键，键义与参数见模板段注释）。
- 变更：RoCE 文案同步 upstream 新语义——`transport.roce_hca_name` / `transport.roce_gid_index` 缺省从到对端地址的路由自动解析（不再必填、不再取第一个设备；显式指定时 hca_name 按值使用、gid_index 作过滤条件，无匹配建链失败并列出候选）；demo_cpuio 必改项收敛为对端 IP / port 一处；新增 `transport.qp_num` 键（每链 QP 数，缺省 1、上限 32、握手取双方较小者）。

## 2026-11-29

- 新增：SIGINT 优雅中断——压测运行中 Ctrl+C 在任务边界快速退出并完整输出总计指标（实测大流量约 0.2 秒退出，最坏 6 秒兜底），修复执行模式 Ctrl+C 无响应。
- 变更：perf=on 时主日志每 batch 汇总行同款只记失败批次，成功批次不再逐条刷屏。
- 新增：input 生成式批量语法——put/get 批头支持 `num=N [offset=o length=l] key_random_id=seed` 按 seed 批量生成可复现的随机 key；exist/delete 仅需 `num=N key_random_id=seed`。
- 新增：性能火焰图采集 SOP（sop/8，perf + FlameGraph，从帧指针编译到出图全流程）。
- 修复：一键构建脚本编译并行度固定为 -j6（此前动态取核数在部分环境不生效）。

## 2026-11-28

- 新增：带宽限速 ratelimit_mb（秒级时间窗注入速率控制）与长稳测试用法（runtime 大秒值限时运行、任务流跑满时间自动循环）。
- 新增：sglang 下发场景长稳 demo input（`input/sglang_longrun_input.txt`）与 SOP 5。
- 新增：接口时延 P99 指标（`p99_interval_s`，总 P99 与 exist/put/get/delete 分列）与 Prometheus 抓取端点（`metrics_exporter=on` 启动 HTTP /metrics，端口 `metrics_exporter_port`），配套 Grafana 看板模板与 SOP 6。
- 新增：网络延迟/丢包/抖动/带宽限制注入脚本 `scripts/netem-inject.sh`（tc netem）与 SOP 7。
- 修复：NPU HCCP 场景 IO 报 aclrtMemcpy 107002——值缓冲分配器补线程级设备绑定。
- 变更：exist/delete 输入简化为仅需 key（不带 offset/length/value）；get 回读不再自动比对（value 正确性由明细日志人工核对）、明细 value 按接口返回内容完整显示且截断可配（`detail_value_bytes`）；get/exist 未命中时任务汇总行升级 ERROR 级。

## 2026-11-27

- 新增：请求级 namespace（ns）——input 的 ns 传至 kv client，对端按 namespace 隔离数据（同 key 不同 ns 互不可见）；ns 改必填非空（原可缺省 0）。
- 修复：testmode=2 跨 ns 同 key 的读回比对误判（基准表改 ns+key 复合定位）。
- 变更：适配 CPU IO send/response 数据路径——CPU 链路 kv client 配置须显式 `transport.send_response=true`（conf 模板与 SOP 已注明）。
- 变更：SOP 启动命令统一补 KV_LOG_RATE_LIMIT_ENABLE=false（关闭 kv 日志按调用点限流，多节点建链日志不缺条）。

## 2026-11-26

- 新增：CPU/NPU IO 功能测试 demo 配置四件套（conf/demo_*）与 SOP 3/4；批量启停脚本 `scripts/start-instances.sh` / `stop-instances.sh`（一条命令按 conf 前缀启停多实例）。
- 变更：testTool 与 kv client 日志格式统一（彩色缩写级别、TT_/KV_ 前缀、时间戳 + pid,tid + 调用点元数据前置）。
- 变更：perf=on 日志压制语义统一为"仅记失败请求"；请求明细格式多项精化（value 字段移行末、聚合行逗号收紧）。

## 2026-11-25

- 变更：绑核失败改为 fail-fast 整测退出（不再告警后裸跑）；配置单文件化（删除 kv_client_view.conf，view 配置并入 kv_client.conf）。

## 2026-11-24

- 变更：日志文件名改为 tt_日期_编号 形式；退出路径加 _Exit 兜底，修复 kv client 库线程不终止导致的进程挂死；值缓冲内存类型未编入对应设备 SDK 时启动直接报错（不再主机内存模拟）。
- 修复：NPU 构建链接缺 libascendcl（TESTTOOL_ENABLE_ASCEND 正式开关）与 ACL 头文件路径错误。

## 2026-11-23

- 变更：一键构建脚本统一为 `scripts/build-kv-link.sh`（CPU/NPU 双模式，双/三 provider 共存编入）；构建类型缺省 Release；日志目录统一为 log/（废弃 log_demo/）；conf 由六件合并为三件。

## 2026-11-21

- 初始可用版本：input 指令语法（put/get/exist/delete/batch/sleep，testmode 1/2 值规则）、loop/runtime 控参、numjobs 多 worker 绑核并发、异步日志系统、窗口与总计指标、构建引导与 CPU/NPU 建链断链 SOP（sop/0~2）。
