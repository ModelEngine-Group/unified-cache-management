# 配置参数

本页按读取配置的组件说明字段归属、类型、默认值和取值约束。后端选择与配置方法见开发者指南的[缓存配置](../developer-guide/cache-configuration/index.md)。

下面的结构用于 vLLM UCM YAML；SGLang 的入口格式见 [SGLang 快速开始](../user-guide/quick_start/index.md#sglang)。

```yaml
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/data/ucm/cache"
      posix_capacity_gb: 10240
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 32
```

根级字段控制引擎 Connector，`ucm_connector_config` 内字段由所选 Store 读取。只为实际使用的阶段设置参数，未列出的后端选项参见各后端指南。

## 引擎 Connector

以下字段写在 YAML 根级，模型或引擎特定限制在说明中标出。

UCM 整存整取 connector 与 HLA direct 默认使用请求级异步加载外部 KV（CP 需 `use_layerwise: false`）；HMA（FAWA）需设置 `use_prefetch: true` 开启。Worker 轮询 Store 任务，达到 `ucm_connector_config.timeout_ms` 后仍未完成时，会阻塞等待该任务的 I/O 排空。轮询阈值默认为 30 秒，设为 `0` 可关闭超时触发的等待。

| 配置项 | 是否必填 | 取值类型 | 取值范围 | 配置说明 |
| --- | --- | --- | --- | --- |
| `use_layerwise` | 选填 | bool | 默认 `true` | 是否启用分层（逐层）加载和保存模式。推荐设置为 `true`，DeepSeek v4 系列模型推荐设置为 `false`。固定模式 connector（FAWA、hit_ratio Mock）及 Lite/monitor 路径会忽略该选项并告警。 |
| `use_prefetch` | 选填 | bool | 默认 `false`；Direct/Mock/HLA direct 默认 `true`，CP 需 `use_layerwise: false` | 请求级预取（请求异步加载）：HBM 块分配后立即下发 KV 加载，请求在加载完成后恢复。仅 direct 模式 connector（Direct、HLA direct、FAWA、Mock）生效；layerwise 模式与 Lite/monitor 路径忽略并告警。`kv_load_failure_policy='recompute'` 要求异步加载。 |
| `use_decode_offload` | 选填 | bool | 默认 `false` | 是否启用 decode 阶段新生成完整块的增量 KV cache 落盘。PD 混布场景支持 UCM 支持的全部模型；PD 分离场景当前仅支持 DP8/EP8 拉起的 DeepSeek-V4.1-Flash。详见[Decode 阶段 KV 落盘](../user-guide/features/decode-offload.md)。 |
| `enable_event_sync` | 选填 | bool | 默认 `true` | 性能优化开关，推荐开启。 |
| `persist_token_threshold` | 选填 | int | `0` | 当请求长度小于 `persist_token_threshold` 时，UCM 软件不对该请求进行处理。 |
| `wa_dump_block_wise` | 选填 | bool | `true` | 仅在 FAWA connector 中使用。`true`: 每个 block 的 WA cache 都会被 dump（高频 dump）；`false`: 只 dump 每个 chunk prefill 最后 block 的 WA cache（低频 dump）。 |
| `load_tokens_threshold` | 选填 | int | `2048` | 设置触发 KV cache 加载的最小 token 阈值，仅在 DeepSeek V4 系列模型生效。当外部命中 tokens 数 > `load_tokens_threshold` 时触发 KV Cache 加载。 |
| `enable_kv_cache_metadata` | 选填 | bool | 默认 `true` | vLLM 的 FAWA、UCMDirect 和 HLA 在 `Cache\|Posix` 或 `Posix` Store 初始化后导出 KV 布局 JSON。设为 `false` 可关闭导出，已有文件保留，KV 读写不受影响。 |
| `enable_record_traces` | 选填 | bool | `false` | 用来记录请求信息（时间戳，输入长度，输出长度等信息）。 |
| `enable_metrics` | 选填 | bool | 默认 `true` | 是否开启 metrics 收集。 |
| `use_lite` | 选填 | bool | `false` | 是否启用 UCM Lite 功能。不对 KV Cache 数据进行保存和加载，仅对元数据进行保存和查询。仅可用于评估 KV Cache 命中率情况，无加速效果。 |
| `metrics_config_path` | 选填 | string | 自行配置 | 指定监控指标配置文件路径，启用后可通过 toolkit 进行 UCM 在线监控。参考配置文件：`examples/metrics/metrics_configs.yaml`。 |
| `runtime_mode` | 选填 | string | 默认 `enabled`；取值 `enabled`、`disabled` | 内存中在线 UCM 运行时开关的初始状态（该功能唯一的配置项）。运行中通过 HTTP 接口切换，状态不持久化，不使用控制文件或状态文件。详见[运行时开关](../user-guide/observability/runtime-mode.md)。 |

## Store 选择与任务设置

在 `ucm_connectors[]` 中用 `ucm_connector_name` 选择 Store，以下字段放在其 `ucm_connector_config` 内。`store_pipeline` 仅适用于 `UcmPipelineStore`。

| 配置项 | 是否必填 | 取值类型 | 取值范围 | 配置说明 |
| --- | --- | --- | --- | --- |
| `store_pipeline` | **Pipeline Store 必填** | string | 见下方可选值 | 已注册的管线名称；在 vLLM YAML 中显式设置。SGLang 适配器会选择 `Posix`。 |
| `timeout_ms` | 选填 | int | 默认 `30000` | 缓存传输与 Posix I/O 任务的超时时间（毫秒）。配置在 `ucm_connector_config` 内，不能放在 YAML 根节点。 |

## ASU 客户端与命名空间

每个进程使用一个 Connector 和一套客户端配置。所有存活的 ASU Store 跨线程共享首次初始化成功的 `KvClient`。每个 Store 独立注册缓冲区并选择命名空间。最后一个引用释放时，客户端关闭。

使用 `store_pipeline: ASU` 时，在 `ucm_connector_config` 下配置 `kv_ns_ids`。

- 省略该字段时，使用 transport 配置文件中的 `kv_ns_id`，未设置时使用 `0`。
- 非空字符串（如 `"100"`）让所有 Store 使用同一个命名空间。
- FAWA 应使用键和值均为字符串的字典，为 FA 和 WA 指定不同的名称。使用单值或重复名称会使两者共用同一个命名空间，无法隔离数据。

```yaml
kv_ns_ids:
  fa: "100"
  wa: "101"
```

Full Attention 对应后缀 `fa`，Sliding Window Attention（SWA）对应后缀 `wa`。

不再接受整数列表。数字名称在 YAML 中要加引号。ASU 对名称进行哈希得到物理 ID，因此从 `[100]` 迁移到 `"100"` 后，物理 ID 从 `100` 变为 `3487791290`。请预留冷缓存预热时间，并在部署前检查哈希冲突。

## Posix 文件系统阶段

以下为 Pipeline 中 Posix 阶段的参数；包含 Posix 时需提供 `storage_backends`。

| 配置项 | 是否必填 | 取值类型 | 取值范围 | 配置说明 |
| --- | --- | --- | --- | --- |
| `storage_backends` | **必填** | string | 自行配置，多个挂载点用冒号隔开 | 填写本地目录或者挂载点，如果有多个挂载点需要用冒号隔开。**启用流水线并行（PP>1）时必填**：各 stage 需共用同一个 Posix 后端，connector 会按 `<路径>/pp_<pp_rank>_l<起始层>-<层数>` 为每个 stage 建立独立目录，避免重新分层后读到其他 stage 的层。 |
| `io_direct` | 选填 | bool | 默认 `true` | 是否启用直接 IO 模式（绕过操作系统页缓存）。`false`: 使用 PageCache；`true`: 跳过 PageCache，直接 IO。 |
| `posix_io_engine` | 选填 | string | 默认 `psync` | 文件 IO 模式。`psync`：同步 io；`aio`：异步 io，要求 `io_direct` 配置为 `true`。 |
| `posix_data_trans_concurrency` | 选填 | int | 默认 `128` | `psync` 模式下单卡对存储的读写线程数。NFS over RDMA 下推荐单卡 128 线程。`aio` 下不读取该值。 |
| `posix_open_concurrency` | 选填 | int | 默认 `32` | `aio` 下对文件进行 open 操作的线程数。`psync` 下不感知。 |
| `posix_commit_concurrency` | 选填 | int | 默认 `4` | `aio` 下对文件进行 rename 操作的线程数。`psync` 下不感知。 |
| `posix_hotness_concurrency` | 选填 | int | 默认 `16`，>0。小于后端数时取后端数 | 后台更新文件 mtime（热度）的线程数。`posix_hotness_pending_blocks` 持续偏高或 `posix_hotness_dropped_blocks_total` 持续增长时调大。 |
| `posix_lookup_concurrency` | 选填 | int | 默认 `16` | 在挂载点中查找文件是否存在的线程数。 |

## Cache 主机缓冲阶段

仅适用于包含 Cache 的流水线。Cache2 按 Cache 域规划容量，并在域内本机 worker 间分摊。

Cache2 优先选择 worker 可用的设备亲和 NUMA 节点。如果设备亲和节点未知或不可用，Cache2 按设备编号对 worker 可用的 NUMA 节点做轮询（round-robin）打散分配。


| 配置项 | 是否必填 | 取值类型 | 取值范围 | 配置说明 |
| --- | --- | --- | --- | --- |
| `cache_rank_capacity_gb` | 选填 | int | 正整数（vLLM HMA 最低为 `2`）；省略或 `null` 时使用设备默认值（A2 `20`、CUDA `30`、A3 `10`、A5 `40`，vLLM EC 统一 `3`） | 单个 worker（单卡）所有 Cache Store 的主机内存总预算，单位为 GiB。共享域总容量按单卡预算乘以本域本机 worker 数计算，多 Store 时先按规则在各 Store 间分配；详见下方说明。 |
| `cache_sdma_direct` | 选填 | bool | 依据编译环境变量决定，`PLATFORM=ascend-a3` 时默认 `true`，其他默认 `false` | 启用 SDMA H2D/D2H 传输路径，仅在 A3 设备生效，推荐关闭。 |
| `cache_io_aggregation` | 选填 | bool | 默认 `false`，仅在 `PLATFORM=ascend` 且模型为 V4 时自动开启 | 启用 IO 聚合 h2d 传输，仅在 A2 设备生效。 |
| `cache_numa_binding_enable` | 选填 | bool | 默认 `true` | 启用 Cache2 主机缓冲区的 NUMA 内存放置。设为 `false` 后，普通页和 HugeTLB 页均由操作系统按现有内存策略分配。 |
| `share_buffer_enable` | 选填 | bool | 兼容旧配置 | Cache2 在每个 Cache 域内统一使用共享控制面和每个 worker 独立的 memfd 数据段。 |

### vLLM 与 SGLang Direct Linker 的 Cache2 主机内存容量

在 YAML 的 `ucm_connector_config` 中可选填 `cache_rank_capacity_gb`，单位为 GiB，表示单卡所有 Cache Store 的总预算。
省略或填 `null` 时，KV 与 SGLang Direct Linker（包含 `Cache` 的内置 `UcmPipelineStore`）使用下表中的设备默认值，vLLM EC 在所有设备上默认每卡 3 GiB。同时启用 KV 和 EC 时，两者的预算相加。显式值须为正整数（vLLM HMA 最低为 2）。
vLLM 与 SGLang Direct Linker 检测到旧键 `cache_buffer_capacity_gb` 时，会打印迁移告警并忽略旧值，继续按 `cache_rank_capacity_gb` 或设备默认值计算容量。老用户升级时请把旧配置的域总量换算成每 rank 容量，再改填 `cache_rank_capacity_gb`。

| 设备 | 每 rank 默认容量 | 示例单机总量 |
| --- | ---: | ---: |
| Ascend A2 | 20 GiB | 8 卡 × 20 GiB = 160 GiB |
| Ascend A3 | 10 GiB | 16 卡（如 DP8 × TP2）× 10 GiB = 160 GiB |
| Ascend A5 | 40 GiB | 8 卡 × 40 GiB = 320 GiB |
| CUDA | 30 GiB | 8 卡 × 30 GiB = 240 GiB |
| 其他或未识别设备 | 20 GiB | 按本机实际 worker 数计算 |

- **vLLM**：每个 store 的本机预算等于它的每 rank 容量乘以该域的本机 worker 数。内置和外部 DP、Dense 和 MoE 都使用这个公式。普通 Cache 仍按 DP 副本与主机组成共享域；PP 每个 stage 按自身的本机 worker 数计算；FA/WA 在同一批卡上各建一个 store，容量为奇数时 FA 多分 1 GiB（例如每 rank 15 GiB 时，FA 分到 8 GiB，WA 分到 7 GiB）。
- **SGLang Direct Linker**：共享域本机总预算 `B = 单卡预算 × N`（`rank_replicated=true` 时 `N` 为本域 `local_rank_size`，否则 `N = 1`）。当 worker 创建多个 `store_group` 时，先按单层字节数与 Cache2 槽位校验为每组保留最低容量（总和 `M`），若 `B < M` 在建任何 Store 前直接报错并提示至少需要 `ceil(M / N)` GiB/rank；剩余 `B - M` 按各组 `capacity_pages × page_block_bytes` 权重分配并按最大余数补齐。SGLang HiCache 与纯 `Posix` / 自定义后端不受此配置影响。

## Posix 容量回收

回收配置不预留磁盘空间。共享存储命名空间必须协调 GC 归属，不能由多个独立实例同时按自身预算回收。

远端文件系统建议专供 UCM KV cache 使用，并按其可用总容量填写 `posix_capacity_gb`。

| 配置项 | 是否必填 | 取值类型 | 取值范围 | 配置说明 |
| --- | --- | --- | --- | --- |
| `posix_capacity_gb` | vLLM `UCMConnector` 的 `Cache\|Posix` 和 `Posix` 必填 | int | `0` 关闭基于容量的 GC。 | UCM 可使用的最大文件系统容量，单位为 GiB。KV cache 估算用量达到 `posix_capacity_gb * posix_gc_trigger_threshold_ratio` 时开始回收，默认阈值为配置容量的 70%。多个 UCM 实例共享文件系统时，只由一个实例开启 GC。启用流水线并行时，该值按 `pipeline_parallel_size` 均分，每个 stage 独占一个目录。正数均分后为 `0` 时，启动会报错。 |
| `posix_gc_trigger_threshold_ratio` | 条件选填 | float | 默认 `0.7`，范围：0~1。`posix_capacity_gb` 未配置时不填写 | GC 阈值比例，配合 `posix_capacity_gb` 使用。 |
| `posix_gc_recycle_percent` | 选填 | float | 默认 `0.1`，范围：0~1。`posix_capacity_gb` 未配置时不填写 | 每轮 GC 删除当前容量的比值。 |
| `posix_gc_max_recycle_count_per_shard` | 选填 | int | 默认 `50000`，>0。不建议修改。`posix_capacity_gb` 未配置时不填写 | 每轮 GC 单目录允许删除的文件数上限。 |
| `posix_gc_shard_sample_ratio` | 选填 | float | 默认 `0.1`，范围：0~1。`posix_capacity_gb` 未配置时不填写 | 采样 10% 目录估算总容量。 |
| `posix_gc_check_interval_sec` | 选填 | int | 默认 `30`，>0。`posix_capacity_gb` 未配置时不填写 | GC 采样及触发间隔。 |
| `posix_gc_concurrency` | 选填 | int | 默认 `16`，>0。`posix_capacity_gb` 未配置时不填写 | GC 线程池 worker 数。 |
| `posix_gc_task_timeout_ms` | 选填 | int | 默认 `300000`，>0。`posix_capacity_gb` 未配置时不填写 | 单目录任务超时 watchdog。`0`=禁用。 |
| `posix_gc_precise_mode` | 选填 | bool | 默认 `true`。`posix_capacity_gb` 未配置时不填写 | `true`: 精准模式（全局最冷）；`false`: 性能模式（每目录最冷）。 |

## Pipeline 健康检查

字段放在 `ucm_connector_config.store_health` 内。探测和恢复行为见[存储健康检查](../user-guide/observability/health-metrics.md)。

| 配置项 | 是否必填 | 取值类型 | 取值范围 | 配置说明 |
| --- | --- | --- | --- | --- |
| `enabled` | 选填 | bool | 默认 `true` | 存储隔离机制总开关。开启后给磁盘 KV 缓存增加故障熔断器，磁盘读写频繁超时/报错时自动切断存储。 |
| `health_check_interval_s` | 选填 | number | 默认 `10` | 缓存磁盘健康巡检周期（秒）。必须 >0 且 > `health_check_timeout_s`。 |
| `health_check_timeout_s` | 选填 | number | 默认 `3` | 单次探测超时时间（秒）。必须 >0 且 < `health_check_interval_s`。 |
| `health_window_size` | 选填 | int | 默认 `8` | 故障统计窗口长度。必须为正整数且 >= `failure_threshold`。 |
| `failure_threshold` | 选填 | int | 默认 `2` | 故障触发阈值。必须为正整数且 <= `health_window_size`。 |

## 已注册管线

选择名称前确认构建包含所需阶段。`Empty`、`Fake` 和包含这些阶段的组合用于测试，不作为持久化配置。

| 管线 | 用途 |
| --- | --- |
| `Cache|Posix` | 正常使用场景 |
| `Cache|Empty` | MLA 纯 Cache 测试 |
| `Cache|Fake` | MLA/GQA 纯 Cache 测试（有精度问题） |
| `Empty` | Store 全部接口空实现，引擎侧永远不命中 |
| `Fake` | 不实际存取，仅存元数据 lookup，测试极限性能 |
| `Mooncake` | 对接 Mooncake 内存池，仅支持 vllm-ascend |
| `Mooncake|Posix` | 对接 Mooncake 内存池并支持落盘 |
| `YuanRong` | 对接 YuanRong 内存池 |
| `YuanRong|Posix` | 对接 YuanRong 内存池并支持落盘 |
| `Cache|Ds3fs` | 3FS 客户端读写 |
| `Cache|Compress|Posix` | 压缩后写入文件系统 |

其他后端设置见 [3FS](../developer-guide/cache-configuration/ds3fs.md)、[Mooncake](../developer-guide/cache-configuration/mooncake.md)和[压缩](../developer-guide/cache-configuration/compress.md)。

默认值分别来自引擎 Connector、各阶段 `global_config.h` 和 `store_health_config.h`。容量覆盖与配置归属见[缓存工作原理](../developer-guide/capability-principles.md)；最小配置与操作步骤见[文件系统流水线](../developer-guide/cache-configuration/pipeline.md)。
