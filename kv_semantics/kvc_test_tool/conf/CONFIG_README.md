# conf 目录配置说明

全部参数含义集中在本文件说明。

## 通用体例

- kv client 侧两个文件（`xxx_kv_client.conf`）由 `KvClientConfig::LoadFromFile` 解析：**仅支持整行注释，不支持行内注释**；相对路径相对进程工作目录（建议在 kvc_test_tool 目录下运行）
- demo 文件为真实链路参考模板，conf 由使用方自备或自行调整

## 文件清单

| 文件 | 角色 |
|---|---|
| `demo_cpuio_test_config.conf` + `demo_cpuio_kv_client.conf` | CPU IO 功能测试 demo 两件套（CPU-over-RoCE 真实链路，配套 `sop/2`） |
| `demo_npuio_test_config.conf` + `demo_npuio_kv_client.conf` | NPU IO 功能测试 demo 两件套（HCCP KV-over-RoCE 真实链路，配套 `sop/2`） |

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
| `metrics_exporter` | off（可配键） | Prometheus 抓取端点开关。on：启动 HTTP /metrics 端点（Prometheus 文本协议，端口 metrics_exporter_port）供 pull 抓取，Grafana 可接数据源；指标含分位 summary、全程精确 histogram、RDMA 网卡流量 counter（配套大盘模板见 metrics/grafana/kvc_tt_dashboard.json，导入 Grafana 即用） |
| `metrics_exporter_port` | 9450（可配键） | Prometheus 抓取端点监听端口（metrics_exporter = on 时生效）。同机多实例须各配不同端口，Prometheus 同 job 多 target 抓取后即可在同一 Grafana 大盘按实例过滤或聚合 |
| `metrics_rdma_device` | 空=自动探测（可配键） | RDMA 流量统计的网卡设备名（如 mlx5_0；取 /sys/class/infiniband 下设备）。空：自动取首个设备；无 RDMA 环境自动降级（跳过全部 RDMA 输出，不影响测试）。多实例共用同机时各实例报各自配置设备的整卡流量，由人工判断口径 |
| `metrics_rdma_device_port` | 1（可配键） | RDMA 设备端口号（从 1 起） |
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

### client module

| 键 | demo 值 / 缺省 | 含义 |
|---|---|---|
| `client.client_id` | kvctt-demo-cpuio / kvctt-demo-npuio | 客户端标识（日志文件名缺省取此值；metrics_exporter = on 时同时作为全部 Prometheus 指标的 client_id 标签，Grafana 大盘实例区分即靠此值） |
| `wait_timeout_ms` | 5000 | 任务等待超时（毫秒） |
| `client.use_batch_io_for_single_key` | true | 单 key 请求走批量 IO 通路 |
| `client.max_inflight_tasks` | 缺省 1024（可配键） | 提交队列容量（在飞提交上限）；高并发压测提交阻塞时调大 |
| `client.asu_shared_provider` | 缺省 0（可配键） | 多 transport 共享 provider 实例：0 独立（缺省）/ 1 共享 |

### log module


| 键 | demo 值 | 含义 |
|---|---|---|
| `log.dir` | kv_log | 日志目录（不存在自动创建） |
| `log.file_name` | （模板行，空） | 日志文件名（缺省 kvc_{client_id}_info.log，多实例同目录靠文件名隔离；显式指定时隔离自行保证） |
| `log.level` | info | 最低输出级别：debug\|info\|warn\|error\|critical\|off（文件与控制台同款；非法值启动即报错退出，消息含键名与期望域） |
| `log.console` | on | 控制台输出：on 打印 / off 仅落盘 |
| `log.max_files` | 3 | 轮转保留文件数（含压缩件 .gz，超出删最旧；值域 [1,200000]） |
| `log.max_file_size_mb` | 5 | 单文件大小上限（MB），写满轮转；值域 [1,1000000]，超界启动显式拒绝 |
| `log.rate_limit_enabled` | off | 按调用点限流开关；缺省 on（每调用点每窗口限 max_logs 条），demo 显式关闭 |
| `log.rate_limit_window_ms` | 60000 | 限流窗口（毫秒），值域 [1,+∞)，超界启动显式拒绝 |
| `log.rate_limit_max_logs` | 3 | 同一调用点窗口内最多条数，值域 [1,3]，超界启动显式拒绝；超出条目静默丢弃 |

### routing module

| 键 | demo 值 / 缺省 | 含义 |
|---|---|---|
| `inference.engine` | generic（可配键） | string key 的 ns 字段解析方式：generic（缺省）/ vllm_ascend / sglang；8 字节二进制 key 直通 |
| `client.hash_table.type` | RING_HASH | 哈希表类型（大小写不敏感）：RING_HASH（环哈希，缺省）/ MAGLEV（别名 MAGLEV_FULL_SPREAD，槽数 client.maglev.table_size）/ CONTIGUOUS_BLOCK_AFFINITY / BATCH_TOPK_AFFINITY；未知值静默回退 RING_HASH（无告警无报错） |
| `client.ring_hash.virtual_node_count` | 128 | 环哈希虚拟节点数 |

### transport module

| 键 | demo 值 | 含义 |
|---|---|---|
| `transport.asu_ids` | 1 | ASU 节点编号列表，与 asu_info.N 一致 |
| `transport.provider_type` | CPU / HCCP_KV_OVER_ROCE | FAKE：本地模拟（simu 用，切换链路改此键）；CPU：CPU-over-RoCE 真机建链（别名 CPU_ROCE）；HCCP_KV_OVER_ROCE：NPU 数据面；AICPU / AIV：真机（AICPU 专属 13 键见 kv_semantics/docs/guide/kv-test.md「AICPU fields」表） |
| `transport.device_id` | 0 | 设备编号（真机按实际设备） |
| `transport.send_response` | true（demo_cpuio） | CPU 数据路径必配 true：缺省回写模式被 provider 拒绝——建链正常、IO 全失败 |
| `transport.sc` | true（可配键） | exist 查询逐 key 结果码，缺省 true 即所需（false 聚合模式；对端键 asu_sc） |
| `transport.kv_ns_id` | 0（可配键） | 协议 namespace ID（缺省 0；与 input 任务级 ns 是两层） |
| `transport.dtype` / `transport.dspec` | 0（可配键） | SQE 数据类型（3 位）/ 数据规格（5 位），须与对端协议匹配 |

SQE 字段键族（sc / kv_ns_id / dtype / dspec）缺省即协议缺省，对端有非 0 要求时才显式配。另：`lr`（SQE LR 标志直传，缺省 off）与 `kernel_count` / `quiet_count` 仅透传、provider 不消费；`timeout` 为遗留 AICPU 兜底键勿配（任务超时一律用 wait_timeout_ms）。

### asu endpoint module

| 键 | 值 | 含义 |
|---|---|---|
| `asu_info.N` | （N 须在 asu_ids 内） | ASU 端点，形如 `protocol=TCP,local.comm_id=<IP>,port=<端口>`；多节点时按环境追加（N 逐个递增） |

### fake backend module（可配键，文件内未列模板行）

键须带 `transport.` 前缀：裸写 `fake_backend.*` 不带前缀会被解析层静默丢弃。provider_type=FAKE 时生效。

| 键 | 缺省 | 含义 |
|---|---|---|
| `transport.fake_backend.path` | ./asu-fake-backend-store | 模拟 store 磁盘目录，put/get 落真实文件（目录状态即数据状态，全新目录 get 从 notfound 起步） |
| `transport.fake_backend.latency_us` | 1000 | 每请求注入延迟，缺省 1000（1ms——FAKE 时延底噪，测纯净链路开销配 0） |
| `transport.fake_backend.complete_immediately` | false | 跳过落盘立即完成、exist 一律报不存在（仅验链路连通，数据语义不真实） |
| `transport.fake_backend.worker_threads` | 4 | 后端线程数（模拟吞吐上限） |
| `transport.fake_backend.device_id` | 随 transport.device_id | 后端设备编号 |

### cpu-over-roce module

启用三步（参考 demo_cpuio_kv_client.conf）：① provider_type 已预置 CPU；② asu_info.N 的 IP / port 改对端 KV store 实际值；③ send_response 已预置 true。

键前缀两侧不对称：本端 `transport.roce_*`，对端 store 同义键 `asu_roce_*`（详见 docs/guide/roce-provider.md）。对端 backend 取 cpu / cpu_roce（别名）自动携带 send_response；cpu backend 必须显式配 `asu_roce_gid_index`（本端可自动解析、对端必配）。`roce_hca_name` / `roce_gid_index` 缺省从到对端地址的路由自动解析，仅多网卡等特殊组网显式指定。

| 键 | demo 值 / 模板值 | 含义 |
|---|---|---|
| `transport.roce_qp_backend` | verbs | verbs 真实 HCA / simulated 协议测试（其余值拒绝） |
| `transport.roce_oob_role` | client | client 主动连（缺省）/ server 监听 |
| `transport.roce_oob_bind_ip` | （可配键，空） | server 监听地址（本端无需配） |
| `transport.roce_oob_connect_timeout_ms` | 3000 | TCP 建连超时 |
| `transport.roce_handshake_timeout_ms` | 5000 | 消息交互超时 |
| `transport.roce_hca_name` | （模板行，mlx5_0） | HCA 设备名（本机设备经 ibv_devices 查询；显式指定不存在则报错） |
| `transport.roce_hca_port` | 1 | HCA 端口 1~255（自动解析时取首个承载本地地址的 ACTIVE 端口；别名 roce_port） |
| `transport.roce_gid_index` | （模板行，3） | GID 表索引（显式时为过滤条件，无匹配建链失败并列候选；别名 gid_index） |
| `transport.roce_sq_depth` | 256 | 发送队列深度 |
| `transport.roce_cq_depth` | 512 | 完成队列深度 |
| `transport.roce_rq_depth` | 64 | 收侧 receive 环深度（别名 ioq_depth），封顶每 QP 在飞请求数——高并发间歇 RESOURCE_BUSY 时调大对应收侧深度（本端此键 / 对端 asu_roce_rq_depth）或降本端并发 |
| `transport.roce_inline_threshold` | 0 | 发送内联字节 |
| `transport.roce_sl` | 3 | 服务等级 |
| `transport.roce_traffic_class` | 104 | 流量类别 |
| `transport.roce_qp_timeout` | 17 | QP 重传超时 |
| `transport.roce_retry_cnt` | 7 | QP 重传次数 |
| `transport.roce_rnr_retry` | 7 | RNR 重传次数 |
| `transport.roce_min_rnr_timer` | 12 | 最小 RNR 定时器 |
| `transport.roce_qp_rd_atom` | 16 | 在飞 read / atomic 请求上限 |
| `transport.qp_num` | 1（可配键） | 每链 QP 数 1~32（两侧均无 roce_ 前缀：本端 transport.qp_num / 对端 asu_qp_num；握手取双方较小者，对端收窄仅 WARN 建链仍成功） |

### hccp module

启用三步（参考 demo_npuio_kv_client.conf）：① provider_type 已预置 HCCP_KV_OVER_ROCE（kv client 需 RUNTIME_ENVIRONMENT=ascend + BUILD_KV_CLIENT_PROVIDER_HCCP_KV_OVER_ROCE=ON 构建，scripts/build-kv-link.sh --mode npu 已内置）；② asu_info.N 的 local.comm_id 填对端 IP（provider 取该字段作 remote IP，留空被拒）、port 指对端监听端口；③ 填算子库路径。ABI 契约见 docs/guide/hccp-kv-over-roce-provider.md。

| 键 | demo 值 | 含义 |
|---|---|---|
| `transport.hccp_kv_roce_lib_path` | /opt/hccp/libhccp_kv_over_roce.so（占位） | 算子库主体绝对路径；两个内核 so 须与主体同目录（算子库内部约定，分目录放置无法找到） |
| `transport.hccp_kv_roce_max_connections` | 3072 | QPC HBM 槽数（512B/槽，缺省 3072 ≈ 1.5MiB） |

进阶：`transport.hccp_kv_roce_<field>` 可覆盖算子 InitConfig（mem_size / timeout_ms / sdk_ioq_depth 等，字段表见 guide），缺省即可跑通建链。

### view module（可配键，文件内未列模板行）

缺省单文件模式：不配任何视图键，建链端点即本文件 asu_ids + asu_info.N，只维护一份配置。

| 键 | 缺省 | 含义 |
|---|---|---|
| `view_service_addrs` | 未配 | 运行期 view service 地址列表（逗号分隔，**顶层键无 view. 前缀**） |
| `view.config_path` | 未配 | 静态视图文件（键 viewEpoch / viewId / asuIds / asu_info.N，写法同本文件；文件没列的节点静默不建链，启用后两文件须保持一致） |

### m800 view module

独立 view master 部署时启用。启用后 ASU 成员与建链端点以 master 发布的视图为准：本文件不写 asu_info.N（写了被覆盖，启动期每节点一条 no endpoints WARN 属预期）；`transport.asu_ids` 仍必填且须覆盖视图将出现的全部节点（缺则建链报 transport config not found）。

master 角色（从 Ceph 拉取数据并发布视图；以下 7 键须全部显式配置，缺一启动报错）：`view.provider=m800` / `view.role=master` / `view.listen_addr` / `view.ceph.mon_host` / `view.ceph.client_name` / `view.ceph.keyring` / `view.ceph.agent_lib`。

worker 角色（HTTP 从 master 拉取视图；kvcTestTool 作为 client 时的常用形态，与 master 二选一）：`view.provider=m800` / `view.role=worker` / `view.master_addrs`。

| 键 | 模板值 | 含义 |
|---|---|---|
| `view.refresh_interval_ms` | 30000 | 视图周期刷新间隔（IO 错误另触发即时刷新） |
| `view.http_timeout_ms` | 2000 | 单次 HTTP 拉取超时 |
| `view.ceph.agent_fetch_timeout_ms` | 10000 | master 从 Ceph 拉取超时 |
| `view.endpoint_protocol` | tcp | master 编码进视图的数据面协议：ub / uboe / ubg / roce / tcp；**CPU 链路必须显式 tcp，缺省 ub 建链失败** |
| `view.endpoint_port` | 6000 | 数据面端口（对端 KV store 监听端口） |

注意：input 的 ns 字符串经 XXH32 映射为 nsId，master 视图的 ns 块须包含该值才能路由（master 侧从 Ceph pool 名经同一哈希生成，两侧需对齐）。

---

## demo_cpuio_test_config.conf

CPU IO 功能测试 demo 的 kvcTestTool 配置（CPU-over-RoCE 真实数据面，IO 真实发送至对端 KV store；单实例）。配套：kv client 侧 `demo_cpuio_kv_client.conf`；SOP：sop/2.io-sop.md；输入：input/input.txt。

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

CPU IO 功能测试 demo 的 kv client 配置（CPU-over-RoCE 真实链路）。模块与参数含义见上方「kv client 侧配置参数」各模块（cpu-over-roce 模块键已显式预置缺省值；m800 view 模块为模板行）。

**使用前必改一处**（其余键缺省可用）：`asu_info.1` 的 `local.comm_id` / `port` 为对端 KV store 实际 IP 与监听端口（当前为占位值）。

对端 KV store 要求：backend 配 cpu / cpu_roce（别名，自动携带 send_response）；cpu backend 必须显式配 `asu_roce_gid_index`（本端自动解析不适用于对端）；对端收侧深度过小时本端高并发 IO 收 RESOURCE_BUSY。

`roce_hca_name` / `roce_gid_index` 缺省从到对端地址的路由自动解析（文件中已注释走自动）；多网卡 / 需指定组网时取消注释改本机实际值（可用设备与 GID 经 ibv_devices / ibv_show_gids 查询；gid_index 显式时为过滤条件，无匹配建链失败并列出候选）。

## demo_npuio_test_config.conf

NPU IO 功能测试 demo 的 kvcTestTool 配置（HCCP KV-over-RoCE 真实数据面，IO 真实发送至对端 KV store；单实例）。配套：kv client 侧 `demo_npuio_kv_client.conf`；SOP：sop/2.io-sop.md；输入：input/input.txt。

前提：以 scripts/build-kv-link.sh --mode npu 构建（kvcTestTool 侧 KVC_TT_ENABLE_ASCEND=ON，否则启动直接报错——不做主机内存模拟，避免误判已测通）。log 目录独立用 log/demo_npu/。模块划分与参数含义见上方「test 侧配置参数」各模块，本文件差异键：

| 键 | 值 | 含义 |
|---|---|---|
| `testmode` | 2 | 输入带 value（put 种子串写前缀，get 读回完整块） |
| `buffertype` | npu | ACL NPU 内存（DEVICE；须 KVC_TT_ENABLE_ASCEND 编入） |
| `deviceid` | 0 | ACL device 编号（多卡环境按实际设备改，与 kv client 配置 transport.device_id 一致） |

## demo_npuio_kv_client.conf

NPU IO 功能测试 demo 的 kv client 配置（HCCP KV-over-RoCE 真实链路；kv client 须以 --mode npu 构建，见 sop/2 第 1 节）。模块与参数含义见上方「kv client 侧配置参数」各模块（hccp 模块键已显式预置；m800 view 模块为模板行）。

**使用前必改三处**（其余键缺省可用）：

1. `transport.hccp_kv_roce_lib_path`：算子库主体绝对路径（当前为占位值；两个内核 so——librdma_kv_send_kernel.so / librdma_kv_wait_kernel.so——必须与主体同目录，分目录放置找不到）
2. `asu_info.1` 的 `local.comm_id` / `port`：对端 KV store 的 IP 与监听端口（IP 填 local.comm_id——provider 取该字段作 remote IP，留空被拒；当前为占位值）
3. `transport.device_id`：本机 NPU 卡号（多卡环境按实际设备改）
