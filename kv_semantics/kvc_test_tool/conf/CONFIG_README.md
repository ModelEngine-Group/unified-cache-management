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
| `ns_id_to_name` | 未预置（可配键） | 数字 nsid → ns 名置换表，值形 `[{1542551,ns_1},{18544135,ns_2}]`（多对，对间逗号可省略；`[]` 显式空表；id 纯数字，name 非空且不含 `{}[],`，重复 id 启动报错）。input 的 ns 字段为纯数字时视为 nsid：必须在表内命中，input 加载后立即置换为对应 ns 名（对齐按 ns 名派生 kvnsid 的后端）；未配置该键或命中失败时 input 解析直接报错并指出出错行；非数字 ns 名直通不变。详见 `input/README.md` |
| `runtime` | 0 | 注入时长（秒）。0：循环模式，以 loop 为准，跑完 loop 圈即停；>0：从 worker 启动开始计时，期限前循环执行任务流，到时停止提交新请求和 sleep 停顿，等待已提交任务返回后退出。实际进程退出时间还取决于在飞任务回收和断链耗时（长稳测试用大秒值：86400=24h、604800=7d） |
| `loop` | 1 | 请求循环执行次数。runtime = 0 时生效，此时 loop 需大于 0 |
| `ratelimit_mb` | 0（可配键） | 注入流量限速（MB/s）。0：不限速；>0：秒级时间窗控制——窗口内提交字节（任务 entry length 总和）达上限后阻塞等到下一秒再发；适配长稳测试的注入速率控制 |
| `p99_interval_s` | 10（可配键） | 时延分位行打印间隔（秒）。0 禁用周期输出；>0 每 n 秒打印 total 与分接口的 IO 加权和 batch 粒度 avg、P50/P90/P95/P99/P99.9/P99.99/P99.999、max（每执行器、每接口、每阶段共用最近 8192 个 batch 的实际纳秒延迟和 key 数；Run summary 输出两套全程直方图估计的分位及实际最大值） |
| `metrics_latency_breakdown` | on（可配键） | on 采集各接口 Submit、Wait 的调用往返延迟（含失败返回），在周期日志、Run summary 和 Prometheus 中区分。E2E 始终计量，起点为 kvclient 异步接口调用入口，终点为 Wait 返回任务结果，含在飞排队时间。off 可减少额外两次计时和两组样本采集 |
| `metrics_exporter` | off（可配键） | Prometheus 抓取端点开关。on 启动 HTTP /metrics 端点（Prometheus 文本协议，端口 metrics_exporter_port），导出滚动分位 summary、全程累计 histogram（配套大盘模板见 metrics/grafana/kvc_tt_dashboard.json） |
| `metrics_exporter_port` | 9450（可配键） | Prometheus 抓取端点监听端口（metrics_exporter = on 时生效）。8 实例建议使用 9450–9457，实例 i 配置 9450+i。同机多实例须各配不同端口，Prometheus 同 job 多 target 抓取后即可在同一 Grafana 大盘按实例过滤或聚合 |
| `perf` | off | off：功能测试，输出全量明细，PUT 按 testmode 写入 value，GET 预填哨兵并读回缓冲。on：普通性能测试，保持数据拼接与失败明细的读回逻辑，仅记失败请求。on_high：极限性能测试，仅记失败请求，跳过 PUT value 生成/写前缀、GET 哨兵预填以及 PUT/GET 数据读回，复用已注册缓冲按请求长度实际下发 IO，失败明细的 value/tail 为 `-`。on_high 的数据内容用于流量压测，人工一致性核对使用 off。 |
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
| `log.max_file_size` | 10485760 | 单文件大小上限（字节），写入将超出上限时按 `log.max_files` 处理 |
| `log.max_files` | 4 | 滚动保留个数（不含活跃文件）；0 不生成滚动备份文件，写入将超出 `log.max_file_size` 时清空原文件并从头覆盖写，原有日志被清理，需搭配 `log.max_file_size` 使用 |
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
| `client.max_inflight_tasks` | 缺省 1024（可配键） | 提交队列容量（在飞提交上限）；高并发压测提交阻塞时调大 |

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
- demo conf 的 log 段已注释化标注（原 330 形态键值恰等于代码内定值，注释化行为不变）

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

- RegisterRegions 仅接受 DEVICE 内存（HBM）且地址与长度均 512 字节对齐——test 侧须 `buffertype=npu`（工具 ACL 分配器已保证 512 对齐；cpuio 不能跑 NIDS）；entry length 的 512 倍数不再由 kv client 预检（原样下发、由 NIDS 库裁决）——当前库版本仍按 512 整数倍拒绝（后端未完全适配），故 NIDS 场景 input 仍须 512 对齐（demo input 均满足），后端适配完成后 input 亦无需改动
- UnregisterRegions 只做 retire：旧 handle 再 IO 立即 BUFFER_NOT_REGISTERED，MR 真正释放在 Shutdown 统一发生
- 进程级单上下文：首个客户端初始化，其余客户端以相同配置加入（引用计数）；配置不一致 Init 返回 INVALID_ARGUMENT
- 指标与 ASU 后端同名 `kv_client_*`（切后端看板无需改），另有专属 `kv_client_submission_timeout_total`（提交段超时被放弃的请求数）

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

**开箱即跑，无需必改项**：FAKE 为本地模拟，无需真实对端。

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
