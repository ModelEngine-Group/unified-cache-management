# conf 目录配置说明

全部参数含义集中在本文件说明。

## 通用体例

- kv client 侧两个文件（`xxx_kv_client.conf`）由 `KvClientConfig::LoadFromFile` 解析：**仅支持整行注释，不支持行内注释**；相对路径相对进程工作目录（建议在 kvc_test_tool 目录下运行）
- demo 文件为链路参考模板（cpuio 为 FAKE 本地模拟、npuio 为 NIDS 真实链路），conf 由使用方自备或自行调整

## 文件清单

| 文件 | 角色 |
|---|---|
| `demo_cpuio_test_config.conf` + `demo_cpuio_kv_client.conf` | CPU IO 功能测试 demo 两件套（FAKE 本地模拟链路，开箱即跑，配套 `sop/2`） |
| `demo_npuio_test_config.conf` + `demo_npuio_kv_client.conf` | NPU IO 功能测试 demo 两件套（NIDS / librdma 真实链路，配套 `sop/2`） |

---

## test 侧配置参数（xxx_test_config.conf）

执行模式缺省为建链 + 下 IO；只建链验证改 `onlyconnect = on`（建链 + region 注册后挂起等 Ctrl+C，不解析 input、不下 IO）。

### execution module

| 键 | demo 值 / 缺省 | 含义 |
|---|---|---|
| `testmode` | 2 | 输入文件类型。1：input 不带 value；2：input 带 value |
| `runtime` | 0 | 运行时长（秒）。0：循环模式，以 loop 为准，跑完 loop 圈即停；>0：限时模式，到达时间后退出（长稳测试用大秒值：86400=24h、604800=7d；任务流跑完一圈而时间未到则从头循环再跑，跑满即停） |
| `loop` | 1 | 请求循环执行次数。runtime = 0 时生效，此时 loop 需大于 0 |
| `ratelimit_mb` | 0（可配键） | 带宽限速（MB/s）。0：不限速；>0：秒级时间窗控制——窗口内提交字节（任务 entry length 总和）达上限后阻塞等到下一秒再发；适配长稳测试的注入速率控制 |
| `p99_interval_s` | 10（可配键） | 时延分位行打印间隔（秒）。0：禁用；>0：每 n 秒打印 total 与分接口（exist/put/get/delete）的 avg 与 P50/P90/P95/P99/P99.9/P99.99/P99.999（口径为滚动最近样本，每执行器每接口保留最近 8192 个任务级样本；测试结束的 Run summary 另发全程精确分位） |
| `metrics_exporter` | off（可配键） | Prometheus 抓取端点开关。on：启动 HTTP /metrics 端点（Prometheus 文本协议，端口 metrics_exporter_port）供 pull 抓取，Grafana 可接数据源；指标含分位 summary、全程精确 histogram（配套大盘模板见 metrics/grafana/kvc_tt_dashboard.json，导入 Grafana 即用） |
| `metrics_exporter_port` | 9450（可配键） | Prometheus 抓取端点监听端口（metrics_exporter = on 时生效）。同机多实例须各配不同端口，Prometheus 同 job 多 target 抓取后即可在同一 Grafana 大盘按实例过滤或聚合 |
| `perf` | off | on：压测模式，仅记失败请求（明细与主日志每 batch 汇总行，成功批次不记，未命中属失败）；off：输出全量日志与请求明细（get 读回内容靠明细 value 字段人工核对，需全量明细；长稳大流量压测改 on 减刷盘量） |
| `detail_value_bytes` | 1024（可配键） | 请求明细日志 value 字段显示上限（字节）。0：不截断（全量显示，大块日志量大）；>0：首段最多显示该字节数，截断时尾部标记 ...+未显示字节数 |
| `onlyconnect` | off | on：只建链不下 IO（建链 + region 注册后挂起等 Ctrl+C，不解析 input——真机建链链路单独验证用）；off：建链、下 IO |
| `autodisconnect` | 0 | 建链后自动断开时长（秒）。0：禁用；>0：建链成功 n 秒后自动断开连接——断开后进程不退出，继续挂起等 Ctrl+C 供观察断链后状态（仅 onlyconnect = on 时生效；断开走优雅断链——先注销 region 再发送断链协议帧并销毁 QP，对端可感知） |

### worker module

| 键 | demo 值 | 含义 |
|---|---|---|
| `startcoreid` | 0 | 工具绑的起始核；worker i 绑 startcoreid+i（绑核失败整测退出——startcoreid+numjobs 不得超过环境核数） |
| `numjobs` | 4 | 并发 worker 线程数；共享任务流（每任务仅执行一次），段内并发执行，sleep 段末全员同步停顿 |
| `inflightcount` | 1 | 单 worker 同时在飞（已提交未收割）任务数；1 即逐任务同步形态，N>1 时提交后不等待、队头 FIFO 收割腾槽再补位，任务时延口径含在飞排队。配 N>1 时建议 inflightcount × numjobs 不超过 kv client conf 的 `client.maxInflightTasks`（超限提交会因客户端队列满而失败），且 `buffercount` 需容纳多任务并行占块 |

### buffer module

| 键 | demo 值 | 含义 |
|---|---|---|
| `buffersize` | 1048576 | 值缓冲单块容量（字节）。建链时分配注册一次；须不小于 input 单条指令最大 length |
| `buffercount` | 256 | 值缓冲块数。建链时分配注册一次；须不小于单任务最大 entry 数（batch 条数）；多 worker 在飞任务共享本池，空闲块不足时阻塞等待 |
| `buffertype` | cpu / npu | 值缓冲内存类型（决定注册 MemoryType 与分配来源）。cpu：主机内存（HOST）；gpu：CUDA 显存（DEVICE，须编入 KVC_TT_ENABLE_CUDA，否则启动直接报错——不做主机内存模拟，避免误判已测通）；npu：ACL NPU 内存（DEVICE，须编入 KVC_TT_ENABLE_ASCEND，否则启动直接报错——同前不做主机内存模拟） |
| `deviceid` | 0 | 设备 ID（buffertype = gpu / npu 时使用：CUDA device / ACL device 编号） |

### log module

| 键 | demo 值 | 含义 |
|---|---|---|
| `log.dir` | log/demo_cpu/ 或 log/demo_npu/ | 主日志目录 |
| `log.file_name` | tt_%Y%m%d_%H.log | 主日志文件名（时间标记按启动时刻展开） |
| `log.get_dir` | log/demo_*/request/ | get 明细日志目录 |
| `log.get_file_name` | get_%Y%m%d_%H.log | get 明细日志文件名 |
| `log.other_dir` | log/demo_*/request/ | put/exist/delete 明细日志目录 |
| `log.other_file_name` | other_%Y%m%d_%H.log | put/exist/delete 明细日志文件名 |
| `log.level` | info | 日志最低级别：trace\|debug\|info\|warn\|error\|critical\|off（off 全关） |
| `log.console` | on | 是否打印到控制台（主日志与 get/other 明细同款生效）：on 打印 / off 仅落盘 |
| `log.pattern` | （见文件） | 日志格式（值不能以空白接 `#`；TT_ 为 kvcTestTool 标识前缀，%n 为 logger 名 main/get/other，%L 缩写级别、%^ %$ 包裹彩色范围——仅终端生效，%P 进程号 %t 线程号 %s:%#,%! 调用点文件名:行号,函数名；语法同 spdlog pattern） |
| `log.max_file_size` | 10485760 | 单文件大小上限（字节），写满滚动 |
| `log.max_files` | 4 | 滚动保留个数（不含活跃文件；0 不清理） |
| `log.async_queue_size` | 8192 | 异步队列长度（满则阻塞） |
| `log.async_flush_interval_ms` | 100 | 周期刷盘间隔（毫秒） |

---

## kv client 侧配置参数（xxx_kv_client.conf）

kvclient内置参数

### backend module

| 键 | demo 值 / 缺省 | 含义 |
|---|---|---|
| `client.backend` | nids（npuio demo）/ 缺省 asu | kv client 实现选择：`asu` ASU 传输实现（FAKE / AICPU / AIV provider，链路再由 `transport.provider_type` 选）；`nids` NIDS 实现（NPU 数据面，dlopen librdma.so，键见 nids module 节） |

注意两点：① `KvClientConfig::LoadFromFile` 整体替换配置对象，backend 必须写在 conf 文件里才生效（程序内预设会被冲掉）；② 本工具 conf 的键域与 AsuStore `asu_config_path`（key=value 文件形态）完全一致——验证通过的 conf 可直接作为 AsuStore 部署配置交付（官方样例 `examples/ucm_config_asu_nids.yaml`）。

### client module

| 键 | demo 值 / 缺省 | 含义 |
|---|---|---|
| `client.client_id` | kvctt-demo-cpuio / kvctt-demo-npuio | 客户端标识（日志文件名缺省取此值；metrics_exporter = on 时同时作为全部 Prometheus 指标的 client_id 标签，Grafana 大盘实例区分即靠此值） |
| `wait_timeout_ms` | 5000 | 任务等待超时（毫秒）。NIDS 后端为两段超时：本值只约束提交段（Wait 计时），IO 等待由 librdma 算子自行计时——顺利提交时实际阻塞上界约为"提交预算 + 算子超时" |
| `client.use_batch_io_for_single_key` | true | 单 key 请求走批量 IO 通路 |
| `client.max_inflight_tasks` | 缺省 1024（可配键） | 提交队列容量（在飞提交上限）；高并发压测提交阻塞时调大 |
| `client.asu_shared_provider` | 缺省 0（可配键） | 多 transport 共享 provider 实例：0 独立（缺省）/ 1 共享 |

### log module（kv client 日志：环境变量驱动，conf 键无效）

1230 的 kv client 日志配置不走本文件：`log.*` 键会被读入但无任何代码消费（330 从这些键取值，1230 已改为环境变量驱动）。实际控制方式为启动前设置环境变量：

| 环境变量 | 缺省 | 含义 |
|---|---|---|
| `KV_LOG_LEVEL`（或 `KV_LOGGER_LEVEL`） | info | kv client 日志最低级别（debug 可见库内部细节，排障必开） |
| `KV_LOG_TO_FILE` | true | 文件输出开关（实测当前文件不落盘，见下） |
| `KV_LOG_RATE_LIMIT_ENABLE` | true | 按调用点限流开关 |
| `KV_LOG_RATE_LIMIT_WINDOW_MS` | 60000 | 限流窗口（毫秒） |
| `KV_LOG_RATE_LIMIT_MAX_LOGS` | 3 | 同一调用点窗口内最多条数，超出静默丢弃 |

行为说明（容器实测）：

- 控制台输出无开关：kv client 日志（`[KV]` 前缀行）无条件进进程 stdout，与工具自身日志混排；想减少输出只能用 `KV_LOG_LEVEL` 收紧级别
- 文件落盘实测不发生：`kv_log/kv-{pid}.log` 从未生成（目录预建与否相同），文件日志当前不可用——需要留档时重定向 stdout
- demo conf 保留的 log 段（330 形态，值恰等于代码内定值）在 1230 下为无效占位，删除不影响行为

### routing module

| 键 | demo 值 / 缺省 | 含义 |
|---|---|---|
| `inference.engine` | generic（可配键） | string key 的 ns 字段解析方式：generic（缺省）/ vllm_ascend / sglang；8 字节二进制 key 直通 |
| `client.hash_table.type` | RING_HASH | 哈希表类型（大小写不敏感）：RING_HASH（环哈希，缺省）/ MAGLEV（别名 MAGLEV_FULL_SPREAD，槽数 client.maglev.table_size）/ CONTIGUOUS_BLOCK_AFFINITY / BATCH_TOPK_AFFINITY；未知值静默回退 RING_HASH（无告警无报错） |
| `client.ring_hash.virtual_node_count` | 128 | 环哈希虚拟节点数 |

以上哈希 / 路由键为 ASU 传输路径消费；NIDS 的路由在 librdma 配置中解析，不消费本组键。

### transport module

| 键 | demo 值 | 含义 |
|---|---|---|
| `transport.asu_ids` | 1 | ASU 节点编号列表，与 asu_info.N 一致 |
| `transport.provider_type` | FAKE（demo_cpuio） | ASU 传输路径的链路选择：FAKE 本地模拟（缺省编入，切换链路改此键）；AICPU / AIV 真机传输（kv client 构建须显式开启对应 provider——AICPU 需 hcomm、AIV 需 libumc.a，本工具 demo 不覆盖，字段表见 kv_semantics/docs/guide/kv-test.md）。NPU 数据面不走本键：改用 `client.backend=nids` |
| `transport.device_id` | 0 | 设备编号（真机按实际设备；FAKE 后端设备随此值） |
| `transport.sc` | true（可配键） | exist 查询逐 key 结果码，缺省 true 即所需（false 聚合模式；对端键 asu_sc） |
| `transport.kv_ns_id` | 0（可配键） | 协议 namespace ID（缺省 0；与 input 任务级 ns 是两层） |
| `transport.dtype` / `transport.dspec` | 0（可配键） | SQE 数据类型（3 位）/ 数据规格（5 位），须与对端协议匹配 |

ASU 传输路径的 SQE 字段键族（sc / kv_ns_id / dtype / dspec）缺省即协议缺省，对端有非 0 要求时才显式配；NIDS 不消费（namespace 经 input ns / nids.kv_ns_id 透传）。另：`lr`（SQE LR 标志直传，缺省 off）与 `kernel_count` / `quiet_count` 仅透传、provider 不消费；`timeout` 为遗留 AICPU 兜底键勿配（任务超时一律用 wait_timeout_ms）。

### asu endpoint module（ASU 传输路径专用；NIDS 路由在 librdma 配置中解析）

| 键 | 值 | 含义 |
|---|---|---|
| `asu_info.N` | （N 须在 asu_ids 内） | ASU 端点，形如 `protocol=TCP,local.comm_id=<IP>,port=<端口>`；多节点时按环境追加（N 逐个递增）。FAKE 链路下为结构占位（无需真实对端） |

### fake backend module（可配键，文件内未列模板行）

键须带 `transport.` 前缀：裸写 `fake_backend.*` 不带前缀会被解析层静默丢弃。provider_type=FAKE 时生效。

| 键 | 缺省 | 含义 |
|---|---|---|
| `transport.fake_backend.path` | ./asu-fake-backend-store | 模拟 store 磁盘目录，put/get 落真实文件（目录状态即数据状态，全新目录 get 从 notfound 起步） |
| `transport.fake_backend.latency_us` | 1000 | 每请求注入延迟，缺省 1000（1ms——FAKE 时延底噪，测纯净链路开销配 0） |
| `transport.fake_backend.complete_immediately` | false | 跳过落盘立即完成、exist 一律报不存在（仅验链路连通，数据语义不真实） |
| `transport.fake_backend.worker_threads` | 4 | 后端线程数（模拟吞吐上限） |
| `transport.fake_backend.device_id` | 随 transport.device_id | 后端设备编号 |

### nids module（NPU 数据面：client.backend=nids）

NIDS 实现不走 transport 传输层：运行时 dlopen `librdma.so` 经 KV C ABI 完成 IO，路由与端点由 librdma 自身配置解析，本文件无需 transport.asu_ids / asu_info 键。完整语义与约束见 `kv_semantics/docs/zh/guide/nids.md`。

| 键 | 必填 | demo 值 / 缺省 | 含义 |
|---|---|---|---|
| `nids.main_config_path` | 是 | /etc/nids/kv_main.conf | 传给 nids_kv_init 的主配置（librdma 路由所在），缺失时 Init 报 INVALID_ARGUMENT |
| `nids.library_path` | 否 | 环境变量 `UCM_NIDS_LIBRARY_PATH` → `librdma.so` | librdma.so 的 dlopen 候选路径（按顺序尝试） |
| `nids.endpoint_config_path` | 否 | 库内推导 | endpoint / 路由配置（缺省从主配置推导） |
| `nids.agent_config_path` | 否 | 不启用 agent | NIDS agent 配置 |
| `nids.device_id` | 否 | -1（当前 ACL 设备） | 设备编号；与 test 侧 `deviceid` 保持一致 |
| `nids.kv_ns_id` | 否 | 0 | 请求未带 ns 时使用的 namespace ID。input 带 ns 时逐请求以 XXH32 派生 kvnsid 透传（AsuStore 真实使用不传 ns，即本键全局生效） |
| `nids.max_io_count` | 否 | 4096 | 单请求最大 IO 数，超出提交段直接 INVALID_ARGUMENT 且客户端不分批——input 单任务 entry 数须在此限内 |
| `nids.shutdown_waiter_timeout_ms` | 否 | 5000 | Shutdown 等待仍在 nids_kv_wait 中的调用方退出的时长（须为正数） |

与 AsuStore（真实消费方）YAML 键对照：`asu_backend: nids`、`asu_nids_main_config_path`、`asu_nids_endpoint_config_path`、`asu_nids_agent_config_path`、`asu_nids_library_path`（namespace 沿用 `kv_ns_ids`，仅透传）。工具 conf 与 AsuStore `asu_config_path` 键域一致（同一 LoadFromFile），验证通过的 conf 可直接交付部署。

NIDS 语义要点（详见 nids.md）：

- RegisterRegions 仅接受 DEVICE 内存（HBM）且地址与长度均 512 字节对齐——test 侧须 `buffertype=npu`（工具 ACL 分配器已保证 512 对齐；cpuio 不能跑 NIDS）；input entry 的 length 亦须 512 整数倍（demo input 均满足）
- UnregisterRegions 只做 retire：旧 handle 再 IO 立即 BUFFER_NOT_REGISTERED，MR 真正释放在 Shutdown 统一发生
- 进程级单上下文：首个客户端初始化，其余客户端以相同配置加入（引用计数）；配置不一致 Init 返回 INVALID_ARGUMENT
- 指标与 ASU 后端同名 `kv_client_*`（切后端看板无需改），另有专属 `kv_client_submission_timeout_total`（提交段超时被放弃的请求数）

### view module（可配键，文件内未列模板行；ASU 传输路径专用——NIDS 不消费 view 键）

缺省单文件模式：不配任何视图键，建链端点即本文件 asu_ids + asu_info.N，只维护一份配置。

| 键 | 缺省 | 含义 |
|---|---|---|
| `view_service_addrs` | 未配 | 运行期 view service 地址列表（逗号分隔，**顶层键无 view. 前缀**） |
| `view.config_path` | 未配 | 静态视图文件（键 viewEpoch / viewId / asuIds / asu_info.N，写法同本文件；文件没列的节点静默不建链，启用后两文件须保持一致） |

---

## demo_cpuio_test_config.conf

CPU IO 功能测试 demo 的 kvcTestTool 配置（FAKE 本地模拟数据面，开箱即跑、无对端依赖；单实例）。配套：kv client 侧 `demo_cpuio_kv_client.conf`；SOP：sop/2.io-sop.md；输入：input/input.txt。

log 目录独立用 log/demo_cpu/（不与其他交付配置混用）；`log.console = on` 为功能测试现场同步看控制台。模块划分与参数含义见上方「test 侧配置参数」各模块，本文件差异键：

| 键 | 值 | 含义 |
|---|---|---|
| `testmode` | 2 | 输入带 value（put 种子串写前缀，get 读回完整块） |
| `runtime` / `loop` | 0 / 1 | 循环模式跑一遍退出 |
| `perf` | off | 功能测试输出全量明细 |
| `onlyconnect` | off | 建链 + 下 IO |
| `startcoreid` / `numjobs` | 0 / 4 | 绑核起始（按环境核数调整；startcoreid+numjobs 不得超过核数） |
| `buffertype` | cpu | 主机内存 |

## demo_cpuio_kv_client.conf

CPU IO 功能测试 demo 的 kv client 配置（FAKE 本地模拟链路）。模块与参数含义见上方「kv client 侧配置参数」各模块。

**开箱即跑，无需必改项**：FAKE 为本地模拟，`asu_info.1` 仅作结构占位（无需真实对端）；调模拟行为改 `transport.fake_backend.*`（时延 / 线程数 / 立即完成，见 fake backend module 节——缺省 1ms 模拟时延，测纯净链路开销改 0）。

## demo_npuio_test_config.conf

NPU IO 功能测试 demo 的 kvcTestTool 配置（NIDS / librdma 真实数据面，IO 真实发送至对端 KV store；单实例）。配套：kv client 侧 `demo_npuio_kv_client.conf`；SOP：sop/2.io-sop.md；输入：input/input.txt。

前提：以 scripts/build-kv-link.sh --mode npu 构建（kvcTestTool 侧 KVC_TT_ENABLE_ASCEND=ON，否则启动直接报错——不做主机内存模拟，避免误判已测通）。log 目录独立用 log/demo_npu/。模块划分与参数含义见上方「test 侧配置参数」各模块，本文件差异键：

| 键 | 值 | 含义 |
|---|---|---|
| `testmode` | 2 | 输入带 value（put 种子串写前缀，get 读回完整块） |
| `buffertype` | npu | ACL NPU 内存（DEVICE；须 KVC_TT_ENABLE_ASCEND 编入） |
| `deviceid` | 0 | ACL device 编号（多卡环境按实际设备改，与 kv client 配置 nids.device_id 一致） |

## demo_npuio_kv_client.conf

NPU IO 功能测试 demo 的 kv client 配置（NIDS 真实链路；kv client 与 kvcTestTool 须以 --mode npu 构建，见 sop/2 第 1 节）。模块与参数含义见上方「kv client 侧配置参数」各模块（backend / nids 模块键已显式预置）。

**使用前必改一处**（其余键缺省可用）：`nids.main_config_path` 为目标环境 librdma 主配置实际路径（当前为官方样例值）。可选调整：`nids.library_path`（librdma.so 不在动态链接搜索路径时显式给出）、`nids.device_id`（与 test 侧 `deviceid` 一致）。

值形参考 `examples/ucm_config_asu_nids.yaml`（AsuStore 官方 NIDS 部署样例）；本文件验证通过后可直接作为 AsuStore 的 `asu_config_path` 交付。
