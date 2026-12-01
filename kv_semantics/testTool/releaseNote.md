# testTool Release Note

面向使用者的功能与缺陷修复说明，按日期倒序（最新在前）。仅收录影响使用的变化：新增能力、行为变更、配置与 input 语法调整、缺陷修复；纯内部重构与文档维护不记录，当日无使用者可感知变化时不强行追加。

更新约定：每个工作日中午 / 晚 24 点汇总当日变化更新本文件。语法与配置的完整说明以 `input/readme.md`、`conf/test_config.conf` 行内注释与 `sop/` 目录为准。

## 2026-12-01

- 变更：input 的 get/put length 取消 512 字节对齐启动期校验，支持非 512 整数倍数据下发；key 低 64 位非全 0、offset 512 对齐、length 非 0 且不超 0xFFFFFF（24 位）的启动期校验保留。注意：当前版本协议层编码校验（BatchStore/BatchRetrieve）仍按 512 对齐拒绝非对齐 length，真实链路下非对齐值以运行期错误码暴露，协议侧放开后即可全链路生效。

## 2026-11-30

- 变更：生成式批量 num 取消 65536 上限，批规模由使用者自定（仍要求正整数）；put/get 批条数超过 buffercount 时该任务按 build failed 跳过，进程以失败码退出。
- 新增：多进程同名配置批量修改脚本 `scripts/change_conf.sh`——按固定描述文件 `scripts/change_conf.txt`（`file:<含 x 占位符的文件名> <编号范围>` + `item:<配置项>` + 顺序值行）一次改完 test_config_0/1/2/3... 这类多进程 conf，每个实例同一配置项可取不同值（绑核 / deviceid / 端口错开）；支持一个 file 块多 item、多 file 块、`-n` dry-run 预览、`-b` 修改前备份。
- 新增：全部 kv client 类 conf（kv_client.conf、demo_cpuio/demo_npuio_kv_client.conf）尾部内嵌 M800 view service 配置模板（纯注释段，副本中取消注释启用）——master 角色 7 个必填 key（view.provider / view.role / view.listen_addr / view.ceph.mon_host / client_name / keyring / agent_lib）、worker 角色 3 个 key（view.provider / view.role / view.master_addrs）、通用可选参数（刷新间隔 / HTTP 超时 / 端点协议与端口）与 asu_ids 覆盖语义说明。
- 变更：同步 upstream RoCE 链路新语义后的文案修正——`transport.roce_gid_index` 不再必填（缺省从到对端 KV store 地址的路由自动解析出适配器与 GID，显式指定时作为过滤条件，无匹配建链失败并列出候选），`transport.roce_hca_name` 缺省同样自动解析（不再取设备列表第一个）；`conf/demo_cpuio_kv_client.conf` 使用前必改项由两处收敛为对端 IP / port 一处（hca_name / gid_index 两行默认注释掉走自动解析）。RoCE 模板段与 SOP 补充新键 `transport.qp_num` 说明（每链 QP 数量，缺省 1、上限 32，握手取双方较小者，对端收窄打 WARN 且建链仍成功）与自动解析新报错读法（`no RoCEv2 GID carries the local address` / `no route to the store address` / 多候选 ambiguous）。

## 2026-11-29

- 新增：SIGINT 优雅中断——压测运行中 Ctrl+C 在任务边界快速退出并完整输出总计指标（实测大流量约 0.2 秒退出，最坏 6 秒兜底），修复执行模式 Ctrl+C 无响应。
- 变更：perf=on 时主日志每 batch 汇总行同款只记失败批次，成功批次不再逐条刷屏。
- 新增：input 生成式批量语法——put/get 批头支持 `num=N offset=o length=l key_random_id=seed` 按 seed 批量生成可复现的随机 key（同 seed 两次运行 key 序列一致），免去手工编写批量行；exist/delete 仅需 `num=N key_random_id=seed`。
- 新增：性能火焰图采集 SOP（sop/8，perf + FlameGraph，从帧指针编译到出图全流程）。
- 修复：一键构建脚本编译并行度固定为 -j6（此前动态取核数在部分环境不生效）。

## 2026-11-28

- 新增：带宽限速 ratelimit_mb（秒级时间窗注入速率控制）与长稳测试用法（runtime 大秒值限时运行、任务流跑满时间自动循环）。
- 新增：sglang 下发场景长稳 demo input（`input/sglang_longrun_input.txt`）与 SOP 5。
- 新增：接口时延 P99 指标（p99_interval_s：总 P99 与 exist/put/get/delete 分列打印）与 Prometheus 抓取端点（metrics_exporter=on 启动 HTTP /metrics，端口 metrics_exporter_port），配套 Grafana 看板模板与 SOP 6。
- 新增：网络延迟/丢包/抖动/带宽限制注入脚本 `scripts/netem-inject.sh`（tc netem）与 SOP 7。
- 修复：NPU HCCP 场景 IO 报 aclrtMemcpy 107002——值缓冲分配器补线程级设备绑定。
- 变更：exist/delete 输入简化为仅需 key（不带 offset/length/value）；get 回读不再自动比对（明细 value 人工核对）；明细 value 按接口返回内容完整显示、截断可配（detail_value_bytes，缺省 1KB）；get/exist 未命中时任务汇总行升级 ERROR 级日志。

## 2026-11-27

- 新增：请求级 namespace（ns）——input 的 ns 传至 kv client，对端按 namespace 隔离数据（同 key 不同 ns 互不可见）；ns 改必填非空（原可缺省 0）。
- 修复：testmode=2 跨 ns 同 key 的读回比对误判（基准表改 ns+key 复合定位）。
- 变更：适配 CPU IO send/response 数据路径——CPU 链路 kv client 配置须显式 `transport.send_response=true`（conf 模板与 SOP 已注明）。
- 变更：SOP 启动命令统一补 KV_LOG_RATE_LIMIT_ENABLE=false（关闭 kv 日志按调用点限流——缺省同一调用点 60 秒最多 3 条，多节点建链日志会缺条）。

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

- 变更：一键构建脚本统一为 `scripts/build-kv-link.sh`（CPU/NPU 双模式，双/三 provider 共存编入）；构建类型缺省 Release（性能测试即取即用，调试需显式声明）；日志目录统一为 log/（废弃 log_demo/）；conf 由六件合并为三件。

## 2026-11-21

- 初始可用版本：input 指令语法（put/get/exist/delete/batch/sleep，testmode 1/2 值规则）、loop/runtime 控参、numjobs 多 worker 绑核并发、异步日志系统（级别过滤、按大小滚动、warn/error 独立落盘）、窗口与总计指标、构建引导与 CPU/NPU 建链断链 SOP（sop/0~2）。
