# UCM EC Connector 设计

**定位**：UCM EC Connector（`UCMECConnector`）将 vLLM 多模态 Encoder Cache（EC）中变长的二维 `[N, D]` 编码器输出张量，按**固定字节块（Fixed-Byte Chunk）**切分并存入 UCM 分层存储（热层共享内存 + 冷层本地/共享文件系统）。同一实例内或 EPD 分离式集群间，相同媒体内容可直接命中外部 EC 缓存并跳过视觉/音频编码器重算。

使用与部署步骤见[多模态 Encoder Cache 复用](../features/ec-connector.md)。

---

## 1. 概述与设计目标

1. **角色彻底解耦**：入口 `UCMECConnector` 仅作为薄 Facade 按 `ECConnectorRole` 路由，控制面（`ECScheduler` / `EPDPolicy`）、数据面（`ECWorker`）、存储适配（`UCMStoreV1Adapter`）和可观测性（`ECMetricsRecorder`）各自独立演进。
2. **Store 与张量列宽 `D` 解耦（Fixed-Byte Chunk）**：底层 Store 只感知固定字节块大小 `chunk_bytes`（默认 `512 KiB`），不绑定单一列宽 `D`。同一 Store 实例原生支持：
   - **多模态异构宽度**（同请求内 `image`、`video`、`audio` 拥有不同列宽）；
   - **多模态视频剪枝**（如 EVS、VidCom2，包括在末维拼接 M-RoPE 位置通道的变宽输出）；
   - **Load 零常驻 HBM Padding**：按精确 `[N, D]` 分配目标张量，整块直写目标显存，仅尾块借用临时 `uint8` 缓冲中转。
3. **无清单确定性寻址**：Chunk Key 由模型/剪枝语义命名空间与 `(width, dtype, ("bytes", chunk_bytes), identifier, num_embeds, chunk_index)` 确定性计算，Scheduler 与 Worker 独立推导一致 key，不需要外部 manifest 服务。
4. **请求级故障隔离优先**：Scheduler 侧行数/宽度冲突、feature 缩短、剪枝缺宽度以及 EPD 可见性超时/查错均通过 `take_unavailable_requests()` 以请求级优雅失败隔离，不拖垮健康请求和引擎进程。
5. **面向 StoreV2 平滑演进**：全部底层 Store I/O 收口在 `store_adapter.py` 内，不引入冗余的 V1/V2 运行时多态抽象层；待 V1 日落切换 StoreV2 时，可直接原地替换为 StoreV2 实现并启用精确子块 DMA 与窗口生命周期闭环（见第 8 节）。

---

## 2. 模块架构与角色边界

### 2.1 目录与模块职责

```mermaid
flowchart LR
    VLLM_S["vLLM Scheduler"] --> Facade_S["UCMECConnector (SCHEDULER)"]
    Facade_S --> Sched["ECScheduler + EPDPolicy"]
    Sched --> Store_S["UCMStoreV1Adapter (Scheduler)"]
    Sched --> Met_S["ECMetricsRecorder"]

    VLLM_W["vLLM Worker / ModelRunner"] --> Facade_W["UCMECConnector (WORKER)"]
    Facade_W --> Work["ECWorker"]
    Work --> Store_W["UCMStoreV1Adapter (Worker)"]
    Work --> Met_W["ECMetricsRecorder"]

    Facade_S -. "UCMECConnectorMetadata (loads / save_identifiers)" .-> Facade_W
    Facade_W -. "UCMECWorkerMetadata (failed_load_ids / failed_save_ids)" .-> Facade_S
    Store_S --> UCM["UCM StoreV1 (Cache | Posix)"]
    Store_W --> UCM
```

| 文件 | 职责 |
| --- | --- |
| `ucm/integration/vllm/ucm_ec_connector.py` | 继承 `ECConnectorBase` 的薄 Facade：负责配置加载、指标初始化、构建 `UCMStoreV1Adapter`，并按 `role` 委托给 `ECScheduler` 或 `ECWorker` |
| `ucm/integration/vllm/ec/common.py` | 配置解析 `UCMECConfig`、Store 布局 `EncoderCacheLayout`、数据结构（`ECTensorInfo`、`ECLoadSpec`、`UCMECConnectorMetadata`、`UCMECWorkerMetadata`、`PendingSaveHandle`）、剪枝与 hash 命名空间构造、异常定义 |
| `ucm/integration/vllm/ec/store_adapter.py` | `create_ucm_ec_store` 工厂与 `UCMStoreV1Adapter`：封装 Fixed-Byte 切块几何、chunk key 生成、单/批量 lookup、prefetch、Load/Save DMA 与事件栅栏 |
| `ucm/integration/vllm/ec/scheduler.py` | `ECScheduler` 与 `EPDPolicy`：4 级宽度解析、流式增量登记与引用计数、KV/HBM/UCM 命中追踪、EPD 可见性轮询与本地回退、`request_finished()` 宽度透传与四分类汇总日志 |
| `ucm/integration/vllm/ec/worker.py` | `ECWorker`：执行批量 load、全模式单步去重 save、step 末异步排空、失败回执构造 |
| `ucm/integration/vllm/ec/metrics.py` | `ECMetricsRecorder`、`UCMECConnectorStats`、`UCMECPromMetrics` 及与 KV Connector 共存时的 Store 指标归属判定 |
| `ucm/integration/vllm/ec/__init__.py` | 内部组件聚合导出 |

### 2.2 角色与门控矩阵

| 维度 | 取值与来源 | 作用 |
| --- | --- | --- |
| `role` | `SCHEDULER` / `WORKER`（vLLM 传入） | Scheduler 不创建设备与传输句柄（`device_id=-1`）；Worker 解析当前设备与传输设备（CUDA / NPU） |
| `is_producer` / `is_consumer` | 来自 `ec_transfer_config.ec_role`（`ec_producer` / `ec_consumer` / `ec_both`） | Producer 执行 save 路径及 EPD `request_finished()` 元数据/宽度发布；Consumer 执行 lookup、EPD 准入与 load 路径 |
| `is_save_rank` | 仅 Worker 判定：`pp_first && tp_rank==0 && pcp_rank==0` | 同一 DP 域内唯一执行 `dump_data` 的写 rank，避免 TP/PCP 多 rank 重复落盘；所有参与 rank 各自执行 `load_data` |
| `gc_owner` | `role == SCHEDULER && dp_rank == 0` | 唯一持有 `posix_gc_enable=True` 的进程，保证 Posix GC 容量统计与清理不发生多进程竞争 |

---

## 3. 配置与核心数据结构

### 3.1 配置模型（`UCMECConfig` 与 `EncoderCacheLayout`）

配置通过 vLLM `--ec-transfer-config` 中的 `ec_connector_extra_config.UCM_CONFIG_FILE` 加载，由 `Config.load_ec_config()` 读取顶层 `ucm_ec_connector` 段，再经 `UCMECConfig.from_vllm_config()` 解析为不可变对象。

```yaml
ucm_ec_connector:
  ucm_connector_name: "UcmPipelineStore"
  ucm_connector_config:
    store_pipeline: "Cache|Posix"
    storage_backends: "/mnt/test"
    posix_capacity_gb: 10240
    posix_io_engine: "psync"
    posix_data_trans_concurrency: 128
    cache_buffer_capacity_gb: 32
  encoder_cache_config:
    chunk_bytes_kb: 512
    enable_epd_disaggregate: false
    epd_timeout_ms: 30000
    enable_event_sync: true
    # 可选：
    # cache_namespace: "qwen3-vl-prod"
    # encoder_cache_hidden_dim: 3588            # 或按模态映射: {image: 3584, video: 3589}
  # 可选（也可放在 encoder_cache_config 下）：
  # enable_metrics: true
  # metrics_config_path: "/path/to/metrics_configs.yaml"
```

| 配置项 | 必填 | 默认值 | 说明与校验 |
| --- | --- | --- | --- |
| `ucm_connector_name` | 是 | — | 经 `UcmConnectorFactoryV1` 创建底层 Store，常用 `UcmPipelineStore` |
| `ucm_connector_config.store_pipeline` | 否 | `""` | 常用 `Cache\|Posix`；决定 GC block size 推导分支（`YuanRong\|Posix` 取原始持久化对象大小） |
| `ucm_connector_config.storage_backends` | 否 | — | 冒号分隔目录字符串，注入 Store 前切分为列表 |
| `ucm_connector_config.use_gdr` | 否 | 强制 `False` | EC 不预注册 GPU buffer，用户配置该项仅输出 warning 并忽略 |
| `encoder_cache_config.chunk_bytes_kb` | 否 | `512` | Store 级固定字节块大小（单位 KiB，正整数，拒绝 bool）。`chunk_bytes = chunk_bytes_kb × 1024`；非 4 KiB 倍数时输出 warning（Posix `O_DIRECT` 仍会在底层按 4096B 对齐） |
| `encoder_cache_config.encoder_cache_hidden_dim` | 否 | `None` | Scheduler Level 3 兜底列宽，支持单个正整数或非空 `{modality: int}` 字典；解析到 `UCMECConfig.configured_hidden_dim` / `configured_hidden_dims`，与 Store 布局解耦 |
| `encoder_cache_config.cache_namespace` | 否 | 自动构造 | 显式覆盖模型身份 hash 源（用于跨路径共享或共享后端隔离）；仍会叠加 `deepstack_visual_indexes` 与剪枝盐 |
| `encoder_cache_config.enable_epd_disaggregate` | 否 | `False` | 布尔类型；开启 EPD 模式（E=`ec_producer`，PD=`ec_consumer`） |
| `encoder_cache_config.epd_timeout_ms` | 否 | `30000` | 正整数；EPD Consumer 从首次 Store miss 起算的可见性等待超时 |
| `encoder_cache_config.enable_event_sync` | 否 | `True` | 布尔类型；Load 路径是否通过设备事件句柄做前置同步（设为 `False` 或获取事件失败时退化为 `synchronize()`） |
| `enable_metrics` / `metrics_config_path` / `metrics_config` | 否 | `enable_metrics: true` | 指标开关与自定义配置，支持放在 `ucm_ec_connector` 或 `encoder_cache_config` 下 |

> `unique_id` 不再对外暴露用户覆盖项，始终通过跨进程握手（`_worker_generate_unique_id` / `_scheduler_read_unique_id`，前缀 `ucm_ec`）自动生成 `{uid}.ec.dp{dp_rank}`，天然与 KV Connector（前缀 `ucm_`）及不同 DP 域、EPD 不同引擎隔离。

### 3.2 核心数据对象与状态容器

| 数据结构 | 定义 | 作用域 | 说明 |
| --- | --- | --- | --- |
| `EncoderCacheLayout` | `frozen dataclass: dtype: torch.dtype, chunk_bytes: int` | 双侧 | 纯 Store 级固定字节块几何，不承载任何列宽信息 |
| `ECTensorInfo` | `frozen dataclass: num_embeds, width, payload_bytes, num_chunks, num_full_chunks, tail_bytes` | 双侧 | 单个 `[N, D]` 张量的字节与分块计划，由 `UCMStoreV1Adapter._build_tensor_info()` 统一计算一次 |
| `ECLoadSpec` | `frozen dataclass: tensor_info: ECTensorInfo, chunk_ids: tuple[bytes, ...]` | Scheduler → Worker | 单个 EC item 的统一描述符：Scheduler 复用同一对象做一致性校验、lookup、metrics 与 `pending_loads`；Worker `load_items()` 直接读 `spec.tensor_info` 无需重算 |
| `UCMECConnectorMetadata` | `loads: dict[str, ECLoadSpec], save_identifiers: tuple[str, ...]` | Scheduler → Worker | 每 step 随 `SchedulerOutput` 下发；`save_identifiers` 仅在 EPD Producer 下携带 |
| `UCMECWorkerMetadata` | `failed_load_ids: set[str], failed_save_ids: set[str]` | Worker → Scheduler | 覆写 `aggregate()` 按 `set` 并集聚合多 TP/PCP rank 失败回执；成功 step 返回 `None` 避免多余跨进程传输 |
| `PendingSaveHandle` | `identifier, task, pinned_tensors, event_handle, num_chunks, payload_bytes, submitted_at` | Worker | 在异步保存排空前保活源张量与尾块缓冲，防止 GC 或 HBM 驱逐导致 UAF / IMA |

**进程内状态容器**：

- **Scheduler（`ECScheduler` / `EPDPolicy`）**：
  - `_req_records: dict[str, _RequestRecord]`：记录每个活跃请求的 `processed_feature_count`、`feature_identifiers`、`item_specs` 及四分类命中记账（`kv_prefix_covered_ids`、`hbm_hit_ids`、`hit_identifiers`、`computed_identifiers`）；
  - `_active_items: dict[str, _SharedItemEntry]`：跨请求共享 `ECLoadSpec` 与 `ref_count`，引用归零即释放；
  - `_step_verified_hits` / `_pending_loads`：单 step 有效，`build_connector_meta()` 末尾必然清空；
  - `_pending_unavailable` / `_failed_reqs`：记录布局冲突或 EPD 失败的请求 ID，供 vLLM 调度器经 `take_unavailable_requests()` 回收；
  - `_encoder_cache_query`：通过 `bind_encoder_cache_query()` 绑定 vLLM `EncoderCacheManager.get_cached_num_encoder_embeds`，实时判断本地 HBM 驻留，不再手维护镜像集合；
  - `EPDPolicy._req_states`：维护每个请求的 `local_fallback_inputs`、`wait_started_at`、`next_lookup_at`。
- **Worker（`ECWorker`）**：
  - `_pending_saves: list[PendingSaveHandle]`：当前 step 在途异步保存队列，由 `get_finished()` / `reset()` / `shutdown()` 排空；
  - `_step_saved_ids: set[str]`：当前 step 已成功提交保存的 identifier 集合，覆盖**全部 Producer 模式**的单步去重；
  - `_worker_meta: UCMECWorkerMetadata`：当前 step 累积的 load/save 失败集合，在 `build_connector_worker_meta()` 中取出并重置。

---

## 4. 核心算法设计

### 4.1 Scheduler 4 级宽度解析（`_resolve_item_width`）

随着多模态异构宽度与视频剪枝的引入，同一模型实例不再对应单一全局宽度 `D`。`ECScheduler` 在请求增量登记（`_register_request()`）时，对每个新增 `feature` 做纯内存查表解析其真实列宽 `D`（无设备计算，且每个新 feature 仅解析一次）：

| 优先级 | 生效条件 | 来源 | 典型场景 |
| --- | --- | --- | --- |
| **Level 1** | 仅 `self._epd is not None and self._is_consumer` | `request.ec_transfer_params[identifier]["encoder_output_width"]` | EPD 模式下 E 节点在 `request_finished()` 中自动透传，PD 零配置支持剪枝与异构模态 |
| **Level 2** | 存在 `ec_transfer_config.mm_encoder_output_widths[modality]` | vLLM 启动期在 Producer 上自动实测的各模态输出宽度 | 单机 `ec_both` 或 EPD Producer，零配置 |
| **Level 3** | 配置了 `encoder_cache_hidden_dim` | `config.configured_hidden_dims.get(modality, config.configured_hidden_dim)` | 独立 `ec_consumer` 开启剪枝或特殊模型时的显式兜底 |
| **Level 4** | 仅 `config.pruning_spec is None`（未开剪枝） | 静态模型规则：`out_hidden_size × (1 + len(deepstack_visual_indexes))`（仅 `deepstack_visual_indexes` 非空时），否则 `model_config.get_inputs_embeds_size()`，结果缓存于 `_fallback_model_width` | 非剪枝场景下的零配置兼容 |

**剪枝开启且 Level 1–3 均无宽度时的处理**：
- 若当前为 **EPD Consumer 且该 feature 携带原始编码器输入**（如绕过 E 节点的原始重试请求）：返回 `None`，跳过注册 `item_specs`，随后在 `EPDPolicy.ensure_available()` 中触发本地编码回退；
- 否则抛出 `EncoderCacheLayoutError`，由 `on_new_request()` / `ensure_cache_available()` 捕获并标记该单条请求为 `unavailable`，不影响其他健康请求。

### 4.2 Hash 命名空间与 Fixed-Byte Chunk Key 编码

```text
# 1. Connector 级 hash meta（构建 RequestHasher 的 seed）
namespace_source = str(cache_namespace)                               # 显式配置时
                 | (model, revision, code_revision, tokenizer_revision,
                    hf_config._commit_hash, tuple(architectures),
                    _hash_multimodal_config(multimodal_config))       # 缺省自动构造

parts = ("ucm:ec:v2", namespace_source, deepstack_indexes)
if pruning_spec is not None:                                          # (method, rate)
    parts = (*parts, pruning_spec)
meta  = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))

# 2. Item 级 Fixed-Byte Chunk IDs
payload_bytes = num_embeds * width * dtype.itemsize
num_chunks    = ceil(payload_bytes / chunk_bytes)
chunk_id[i]   = hasher((width, str(dtype), ("bytes", chunk_bytes),
                        identifier, num_embeds, i))                   # i in [0, num_chunks)
```

关键隔离设计：
- **E / PD `MultiModalConfig` 兼容**：`_hash_multimodal_config()` 优先调用 vLLM 的 `hash_config(mm_config)`（基于 `compile_factors()` 忽略 `mm_encoder_only`、`allow_missing_mm_embeddings`、`mm_shm_cache_buffer_name` 等角色差异字段），确保 E 与 PD 生成完全一致的 seed；
- **剪枝语义盐**：由于 vLLM `MultiModalConfig.compile_factors()` 不包含 `video_pruning_method` / `video_pruning_rate`，连接器通过 `get_video_pruning_spec()` 在开启剪枝时向 `parts` 追加 `(method, rate)`；未开启剪枝时严格维持原有 3 元组 `ucm:ec:v2` 格式；
- **布局与形态隔离**：`width`、`dtype`、`("bytes", chunk_bytes)`、`num_embeds` 均进入 chunk key，不同宽度、不同精度、不同切块大小或旧版固定行缓存均天然隔离、不会误读；且完全不含 TP/DP/PCP rank、投机解码、KV 稀疏等 KV 侧拓扑字段。

### 4.3 Fixed-Byte 切块、地址计算与零常驻 HBM Padding

对于任意连续的二维张量 `[N, D]`（dtype 占 `itemsize` 字节），`_build_tensor_info()` 一次计算出 `ECTensorInfo`：

```text
payload_bytes              = N * D * itemsize
num_full_chunks, tail_bytes = divmod(payload_bytes, chunk_bytes)
num_chunks                 = num_full_chunks + (1 if tail_bytes else 0)
```

- **设备地址表 `_chunk_addresses(base_ptr, num_chunks, tail_ptr)`**：
  构造 C 连续 `(num_chunks, 1)` 的 `np.uint64` 数组（使用无符号 64 位避免超过 `2^63` 的高地址指针溢出）：
  - 前 `num_full_chunks` 项为 `base_ptr + i * chunk_bytes`（直接指向原张量，**零拷贝**）；
  - 若 `tail_ptr is not None`，将最后一行 `addrs[-1, 0]` 替换为 `tail_ptr`（当整个张量小于单个 `chunk_bytes` 时 `num_chunks == 1`，唯一一项直接指向 `tail_ptr`，绝不越界访问原张量）。
- **Save 路径（`submit_save`）**：
  1. 校验张量为非空连续 2-D 且 `dtype == layout.dtype`；
  2. 若 `tail_bytes > 0`，在源张量同设备上分配 `chunk_bytes` 大小的全零 `uint8` 临时缓冲 `tail`，将 `tensor.reshape(-1).view(torch.uint8)[num_full_chunks * chunk_bytes :]` 拷入 `tail[:tail_bytes]`，末尾保持 0 填充；
  3. 在拷贝之后调用 `get_event_handle()` 记录当前计算流事件，携带 `prerequisite_handle` 异步提交 `store.dump_data()`；
  4. 将 `(tensor,)` 或 `(tensor, tail)` 挂在 `PendingSaveHandle.pinned_tensors` 中保活至 `wait()` 完成。
- **Load 路径（`load_items`）**：
  1. 跳过 `encoder_cache` 中已驻留的项，直接复用 `spec.tensor_info` 并校验 `num_embeds > 0`、`width > 0` 及 `len(spec.chunk_ids) == num_chunks`；
  2. 分配**精确尺寸**目标张量 `out = torch.empty((N, D), dtype=layout.dtype, device=device)`；若 `tail_bytes > 0`，另分配临时 `tail = torch.empty(chunk_bytes, dtype=torch.uint8, device=device)`；
  3. 经 `_get_load_event_handle()`（默认事件同步，退化为 `synchronize()`）批量提交所有 `store.load_data()`；
  4. 在 `finally` 中逐个 `store.wait(task)`：若有尾块则将 `tail[:tail_bytes]` 拷回 `out.reshape(-1).view(torch.uint8)[num_full_chunks * chunk_bytes :]`，随后发布 `encoder_cache[identifier] = out` 并释放临时 `tail` 与事件句柄。
  - **显存收益**：驻留在 `encoder_cache` 里的 `out` 底层存储大小严格等于 `N * D * itemsize`，**彻底消除常驻 HBM padding 浪费**（尤其在大 `chunk_bytes` 或大量小图缓存场景下收益显著）。

### 4.4 全命中谓词、去重策略与 StoreV1 组装

- **两种查询入口**：
  - `has_item(spec)`：用于非 EPD 单项查询及 EPD 同 step 驱逐补查；调用 `store.lookup_on_prefix(list(spec.chunk_ids))`，仅当返回 `len(chunk_ids) - 1` 时判全命中（缺任意字节即 miss，不做部分前缀复用）。
  - `batched_has_items(specs)`：仅用于 `EPDPolicy.ensure_available()` 批量准入探测；将请求内所有待查 `spec.chunk_ids` 展开并通过 `dict.fromkeys(...)` **保序去重**，一次 `store.lookup(unique_ids)` 查完后再映射回每个 item 的全命中布尔值。`prefetch_items()` 同样做保序去重。
- **Worker 单步保存去重**：`ECWorker.save_caches()` 与 `start_save_caches()` 在**全部 Producer 模式**（非 EPD 与 EPD）下共享 `_step_saved_ids`，同一 step 内重复触发同一 `mm_hash` 时跳过并递增 `ec_save_dedup_skipped_total`；提交失败不写入集合以允许同 step 重试；step 末 `get_finished()` 排空后清空，跨 step 允许再次提交。
- **StoreV1 组装（`create_ucm_ec_store`）**：
  - `tensor_size_list = [layout.chunk_bytes]`，经 `_get_store_io_sizes(chunk_bytes, chunk_bytes)` 做 4096 字节对齐得到 `shard_size` / `block_size`；
  - `gc_block_size` 经 `_get_store_gc_block_size()` 推导（`YuanRong|Posix` 使用原始 `chunk_bytes`，其余使用对齐后的 `block_size`），仅 `gc_owner`（DP0 Scheduler）开启 `posix_gc_enable=True`；
  - 注入 `share_buffer_enable=True`、`use_gdr=False`、`local_rank_size = cache_rank_count(parallel_config)`、NUMA 亲和性及分摊后的 `cache_buffer_capacity_gb`（默认 160GB 按本机 DP/Store 分摊），浅拷贝不修改用户 YAML。

---

## 5. 端到端控制流与数据流

### 5.1 单机 EC（`ec_both`）端到端时序

```mermaid
sequenceDiagram
    autonumber
    participant S as ECScheduler
    participant ST as UCMStoreV1Adapter
    participant W as ECWorker

    Note over S: on_new_request / ensure_cache_available: 4级解析宽度 + 增量登记 ECLoadSpec
    S->>ST: has_item(spec) -> lookup_on_prefix(chunk_ids)
    ST-->>S: last_idx == len - 1 (全命中)
    Note over S: has_cache_item: 写入 _step_verified_hits
    Note over S: update_state_after_alloc: 写入 _pending_loads[id] = entry.spec
    Note over S: build_connector_meta: 按 num_scheduled_tokens > 0 且非 freed 过滤 loads
    S->>W: UCMECConnectorMetadata(loads, save_identifiers)
    W->>ST: load_items: 精确分配 [N,D] (+ 临时 tail) -> 批量 load_data(event) -> 逐个 wait + 尾拷贝
    ST-->>W: 发布 encoder_cache[id] (零常驻 HBM padding)
    Note over W: encoder forward (外部命中项跳过计算)
    W->>ST: save_caches (单步去重): 尾块补零 -> record event -> dump_data(event)
    Note over W: PendingSaveHandle 入 _pending_saves
    Note over W: get_finished: wait_saves 排空并销毁事件、清空 _step_saved_ids
    W-->>S: build_connector_worker_meta (仅失败时非 None) -> update_connector_output
    Note over S: request_finished: 打印四分类 EC request summary + 递减 ref_count
```

### 5.2 EPD 分离式交接设计

1. **E 节点（`ec_producer`）**：
   - `build_connector_meta()` 从 `num_scheduled_tokens > 0` 的请求收集非淘汰 item，排序去重生成 `save_identifiers`；
   - Worker 侧原生 runner 在前向之前调用 `start_save_caches()`，将 `encoder_cache` 中已命中的 HBM 输出再次提交保存；新编码输出经 `save_caches()` 提交；两条路径共享 `_step_saved_ids` 去重；
   - `request_finished()` 调用 vLLM 原生 `collect_ec_item_metadata()` 收集 placeholder 元数据，并自动往每个 `transfer_params[identifier]` 注入 `"encoder_output_width": width`（优先取 `record.item_specs`，缺失时兜底调 `_resolve_item_width()`）；原生 `disagg_epd_proxy.py` 无损转发整个条目字典给 PD。
2. **PD 节点（`ec_consumer`）**：
   - **增量登记**：从 `request.ec_transfer_params[identifier]["encoder_output_width"]`（Level 1）零配置拿到准确宽度并生成与 E 一致的 `ECLoadSpec`；
   - **可见性准入（`EPDPolicy.ensure_available`）**：
     1. 按 `offset + length <= num_computed_tokens` 跳过 KV 已完整覆盖的 occurrence；
     2. 通过绑定的 `EncoderCacheManager.get_cached_num_encoder_embeds` 实时判断本地 HBM 驻留，跳过已缓存项（记录 `EC local cache reuse`）；
     3. 跳过此前已判定走本地回退且仍持有原始输入的项；若某项因剪枝缺宽度未生成 `ECLoadSpec`，有原始输入立即回退本地编码，否则标记请求 `unavailable`；
     4. 对剩余全部待查项调用一次 `batched_has_items()` 做实时批量探测（**不保留跨轮陈旧正向缓存**，避免等待 B 期间 A 被 Store 驱逐导致误放行）；全部可见则放行并记录 `_active_verified_ids`；存在 miss 则以 10ms 退避等待直至达到 `epd_timeout_ms`；
     5. 超时或 lookup 异常时，逐项检查是否携带实际媒体/embeddings（排除 placeholder 元数据字段）：有则写入 `local_fallback_inputs` 放行本地重算；纯 metadata 项通过 `take_unavailable_requests()` 以请求级错误失败。
   - **同 step 本地驱逐补查**：若某 item 在准入时命中本地 HBM（记在 `_active_local_ids`），但在同一 step 给前置 item 分配空间时被 `EncoderCacheManager` 驱逐，`requires_encoder_cache_readmission()` / `has_cache_item()` 会经 `_probe_evicted_local()` 单点补查 Store——Store 存在则无缝转为外部加载，否则要求下一 step 重新准入。

---

## 6. 错误处理与故障隔离

| 阶段 | 错误场景 | 处理策略 | 影响范围 |
| --- | --- | --- | --- |
| 启动期 | YAML 非法、`chunk_bytes_kb` / `encoder_cache_hidden_dim` / `enable_epd_disaggregate` / `epd_timeout_ms` / `enable_event_sync` 类型非法 | 抛出 `ValueError` 或 `EncoderCacheLayoutError`，不打开 Store | 启动失败（fail-fast） |
| Scheduler | `mm_features` 缩短、同请求/跨请求 `(num_embeds, width)` 冲突、剪枝缺宽度（纯 metadata） | 捕获 `EncoderCacheLayoutError`，递增 `ec_layout_error_requests_total`，不提交部分批次，经 `take_unavailable_requests()` 上报 | **单请求失败**（健康请求不受影响） |
| Scheduler（EPD） | 可见性等待超时或 `batched_has_items` 抛异常 | 携带原始输入 → 本地编码回退；纯 metadata → 经 `take_unavailable_requests()` 上报 | **单请求失败** |
| Worker Load | 元数据非法（`num_embeds <= 0` / `width <= 0` / `chunk_ids` 数量不符）、`load_data` 提交失败、`wait` 失败 | `finally` 先排空全部已提交任务并销毁事件，仅发布成功项；失败 ID 记入 `UCMECWorkerMetadata.failed_load_ids` 并抛出 `UCMEncoderCacheError`（fail-closed） | 当前引擎级（待第 8.2 节重算协议演进） |
| Worker Save | 张量非法（非 2-D / 空维 / dtype 不符 / 非连续） | `_validate_encoder_tensor()` 抛出 `EncoderCacheLayoutError` | 沿 runner 传播 |
| Worker Save | 事件获取失败、`dump_data` 提交失败或 `wait` 失败 | 销毁已建事件、限频记错、记入 `failed_save_ids`，继续排空其余保存任务（best-effort） | 仅该 item 未落盘 |
| 生命周期 | `reset()` / `shutdown()` | 先排空全部 `_pending_saves`，清理状态容器并关闭 Store（置 `_store = None`） | 优雅清理 |

> **Cache2 热删除注意**：Cache2 对 DRAM READY 命中会跳过冷层写入。若共享磁盘文件被人工删除而 E 侧 DRAM 仍为 READY，E 再次提交普通 dump 可能不会重写冷层文件；热 PD 可继续复用本地 HBM，冷 PD 则会在可见性等待后按请求级超时失败。

---

## 7. 可观测性与测试策略

### 7.1 Prometheus 指标体系（共 29 项 `ec_*`）

| 归属与类型 | 指标名称 |
| --- | --- |
| **Scheduler Counter（11）** | `ec_lookup_items_total`、`ec_kv_prefix_hit_items_total`、`ec_hbm_hit_items_total`、`ec_ucm_hit_items_total`、`ec_miss_items_total`、`ec_lookup_errors_total`、`ec_local_evict_relookups_total`、`ec_epd_poll_rounds_total`、`ec_epd_fallback_items_total`、`ec_epd_timeout_requests_total`、`ec_layout_error_requests_total` |
| **Worker Counter（11）** | `ec_load_items_total`、`ec_load_chunks_total`、`ec_load_bytes_total`、`ec_load_submit_errors_total`、`ec_load_wait_errors_total`、`ec_save_items_total`、`ec_save_chunks_total`、`ec_save_bytes_total`、`ec_save_submit_errors_total`、`ec_save_wait_errors_total`、`ec_save_dedup_skipped_total` |
| **Worker Gauge（1）** | `ec_inflight_saves`（记录每 step 峰值在途保存数，空闲 step 归零） |
| **Histogram（6）** | `ec_lookup_duration_ms`、`ec_epd_wait_duration_ms`、`ec_item_bytes`、`ec_item_chunks`、`ec_load_duration_ms`、`ec_save_duration_ms` |

- **双通道消费**：支持 `vllm_connector`（经 `ECConnectorStats` / `UCMECPromMetrics` 在 vLLM `/metrics` 以 `ucm:ec_*` 暴露，可在 `examples/metrics/grafana_connector.json` 底部默认折叠的 `Encoder Cache Connector (EC)` 分组中可视化）和 `multiproc`（镜像写入 `ucmmetrics` + `PrometheusStatsLogger`）；
- **与 UCM KV Connector 共存**：通过 `has_ucm_kv_connector(vllm_config)` 检测同进程是否启用 `UCMConnector`（含 `MultiConnector` 嵌套）。共存时由 KV Connector 独占 Store 层指标注册与 `PrometheusStatsLogger` 生命周期，EC 仅注册 `ec_*` 指标；单独启用 EC 时由 EC 一并接管 Store 层指标。

### 7.2 分层日志

- **启动 `INFO`**：`Initialized UCMECConnector`（含 `role`、`producer`/`consumer`、`epd`、`dtype`、`chunk_bytes`、`pruning`、`configured_hidden_dim(s)`、`save_rank`、`metrics`、`store_metrics_owner`）与 `Initialized UCM StoreV1 for encoder cache`（含 `hash_seed`、`chunk_bytes`）；
- **请求收尾 `INFO`**：每条含多模态输入的 Consumer 请求结束时输出一条四分类汇总：
  `EC request summary: req=..., total_items=..., kv_prefix_hits=..., hbm_hits=..., ucm_hits=..., computed=...`
  当 `kv_prefix_hits == total_items` 且 `ucm_hits == 0, computed == 0` 时自动走 `logger.info_limit` 限频；
- **异常 `WARNING` / `ERROR`**：失败日志统一走 `warning_limit` / `error_limit` 限频，并在 `DEBUG` 级别附带完整堆栈；
- **数据面 `DEBUG`**：`EC load item`、`EC loads`、`EC dump item`（含 `tail_bytes`）、`EC cached saves`、`EC local cache reuse`。

### 7.3 测试策略

- **单元测试（`test/test_ucm_ec_config.py` 与 `test/test_cache2_integration.py`）**：
  - 使用 CPU 张量、字节级 `cpu_chunk` 指针回读与 Mock Store，完整覆盖：配置解析与 4 KiB 告警、剪枝 hash 隔离与 `ucm:ec:v2` 非剪枝兼容、Fixed-Byte 奇宽/整除/亚块端到端往返与零 HBM padding 校验、4 级宽度解析与非 EPD 门控、EPD 宽度透传零配置闭环、同 step 驱逐补查、raw-input 本地回退、请求级隔离、全模式单步保存去重、批量查找去重、29 项指标与双连接器共存归属。
- **端到端验证**：通过环境变量 `UCM_EPD_PROXY_URL` / `UCM_EPD_MODEL` / `UCM_EPD_LOG_DIR` 启用真实 EPD 交接与热复用验收用例。

---

## 8. 演进路线

### 8.1 向 StoreV2 原地迁移（核心演进）

UCM 存储底座正在向 StoreV2 演进，后续将整体切换至 StoreV2 并日落 StoreV1（不做 V1/V2 运行时多态共存）。由于当前所有底层 Store 交互已完全收口在 `store_adapter.py` 内，切换时可直接原地替换 `UCMStoreV1Adapter` 为 StoreV2 适配器，具体改造点如下：

```mermaid
flowchart LR
    subgraph V1["当前 StoreV1 (UCMStoreV1Adapter)"]
        V1_DMA["整块直写 + 尾块 uint8 临时缓冲与拷入/拷出"]
        V1_WIN["无控制面窗口 (lookup -> load / dump)"]
    end
    subgraph V2["目标 StoreV2 (原地替换 store_adapter.py)"]
        V2_DMA["BlockPayload(pointers, sizes, offsets)\n按精确尾字节 DMA, 零尾块缓冲/零拷贝"]
        V2_WIN["对称窗口 PrepareLoad/FinishLoad\n& PrepareDump/FinishDump + Worker 完成回执"]
    end
    V1 -->|"V1 日落, 原地升级"| V2
```

1. **数据面：基于 `BlockPayload(pointers, sizes, offsets)` 消除临时尾块缓冲**
   - StoreV2 仍采用定长 `block_size` 槽位池与 Posix `ioDirect=true`（因此用户配置的 `chunk_bytes_kb` 及其 4 KiB 对齐建议完全平滑延续，零配置迁移成本）；
   - 不同之处在于 StoreV2 支持在 `BlockPayload` 中为每个 block 显式传入有效字节长度 `sizes`（最后一个 chunk 传入 `tail_bytes`，其余传入 `chunk_bytes`）；
   - 切到 StoreV2 后，EC 的 `load_items()` 与 `submit_save()` 可**彻底删掉临时 `uint8` `tail` 张量分配及 `tail.copy_()`**，整张 `[N, D]` 张量全路径零拷贝直达 Store DMA。
2. **控制面：接入对称窗口闭环（消除 lookup-to-load 驱逐竞态）**
   - StoreV2 采用对称窗口契约 `PrepareLoad` / `FinishLoad` 与 `PrepareDump` / `FinishDump`（无需额外 token 透传）；
   - 切换时在 `UCMECWorkerMetadata` 中恢复 `completed_load_ids` / `completed_save_ids` 完成回执，由 `ECScheduler` 在 `build_connector_meta()` 开启窗口、在 `update_connector_output()` 与 `reset()` 按 Worker 回执闭环，彻底消除 lookup 后到 load 前被 GC 驱逐的竞态及并发脏写可见性问题。
3. **契约约束对齐**
   - **作业内 `BlockId` 唯一性（`CacheWorker::ValidateKeys`）**：当前已在 `batched_has_items()`、`prefetch_items()` 和 Worker 单步去重中提前实现块级/item 级去重；切 V2 时在 Scheduler 侧补齐 `scheduled_encoder_inputs` 与 EPD `save_identifiers` 合并去重即可无缝满足校验；
   - **`unique_id` 约束**：StoreV2 要求 `unique_id` 长度不超过 96 字节且字符集满足 `[A-Za-z0-9._-]`，当前自动生成的 `{uid}.ec.dp{dp_rank}` 已天然满足该约束。

### 8.2 调度与传输能力演进

1. **Load 失败请求级恢复与自动重算**：基于现有的 `UCMECWorkerMetadata.failed_load_ids` 上报链路，扩展 vLLM Scheduler 释放失败的 encoder cache 槽位并在下一 step 将该 item 回退到局部 encoder 计算（纯 metadata 无法重算时按请求级错误结束），取代当前的引擎级 fail-closed。
2. **异步 Load（Phase 2B）**：为 `ECLoadSpec` 引入单调 `transfer_id`，建立 Store load 流到计算流的设备 event 依赖，并在多 TP/PCP rank 间聚合完成/失败状态，进一步隐藏外部加载延迟。
3. **跨 step 的 E 侧写入去重**：在接入 StoreV2 持久状态契约后，结合显式存在性保障减少热请求重复写回开销。
