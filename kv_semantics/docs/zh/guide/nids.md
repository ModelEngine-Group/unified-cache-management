# NIDS 客户端后端（KvClientNidsImpl）

`KvClientNidsImpl` 是 `kv::KvClient` 的第二种实现：它不经过 `src/trans` 传输层，而是在运行时
`dlopen` `librdma.so`，通过 [NIDS KV C ABI](../../../third_party/nids_abi/NIDS_KV_ABI.md) 完成 KV
读写。
两条实现共享同一套公开接口、key 规范化与状态码，调用方（`libasustore.so`、`kv-test`）无需区分。

## 构建

```bash
cmake -S kv_semantics -B build-kv -DBUILD_KV_CLIENT_NIDS=ON   # 默认 ON
```

- 关闭时（`-DBUILD_KV_CLIENT_NIDS=OFF`）仍可编译：NIDS 相关源文件被排除，`client.backend=nids`
  会在 `Init` 返回 `UNSUPPORTED` 并说明原因，ASU 传输路径完全不受影响。
- ABI 头以 vendored 方式放在 [`kv_semantics/third_party/nids_abi/`](../../../third_party/nids_abi/README.md)，
  通过 CMake 变量 `KV_NIDS_ABI_DIR` 指定，默认即该目录（也可指向外部 checkout 做对比）。该头只作为
  私有依赖，不会出现在公开的 `include/` 中。

## 选择后端

```cpp
auto client = kv::CreateKvClientNids();      // 直接构造 NIDS 实现
auto client = kv::CreateKvClient(config);    // 按 config.backend 分派
std::unique_ptr<kv::KvClient> UcmAsuCreateKvClientNids();  // dlopen 消费方（kv-test）用
```

`config.backend` 由配置键 `client.backend=asu|nids` 设置，默认 `asu`，因此现有配置行为不变。
注意 `KvClientConfig::LoadFromFile` 会整体替换传入的配置对象（既有语义），所以用配置文件的场景
必须在文件里显式写 `client.backend=nids`；`AsuStore` 的 `asu_backend=nids` 会在加载文件后重新应用。

## 配置项

`KvClientConfig::attrs` 中的键（`key=value` 文件直接用同名键）：

| 键 | 必填 | 默认 | 说明 |
| --- | --- | --- | --- |
| `nids.library_path` | 否 | 环境变量 `UCM_NIDS_LIBRARY_PATH` → `librdma.so` | `dlopen` 候选路径，按顺序尝试 |
| `nids.main_config_path` | 是 | — | 传给 `nids_kv_init` 的主配置 |
| `nids.endpoint_config_path` | 否 | 库内推导 | endpoint/路由配置 |
| `nids.agent_config_path` | 否 | 不启用 agent | |
| `nids.device_id` | 否 | `transportConfigs[0].deviceId`，再退 `-1` | `-1` 表示使用当前 ACL device |
| `nids.kv_ns_id` | 否 | `0` | 请求未提供 `IoOptions::kvns` 时使用的命名空间 |
| `nids.max_io_count` | 否 | `4096` | 单次请求允许的最大 IO 数；超过直接返回 `INVALID_ARGUMENT`，客户端不做分批 |
| `nids.shutdown_waiter_timeout_ms` | 否 | `5000` | `Shutdown` 等待仍在 `nids_kv_wait` 中的调用方退出的时长，必须为正数 |
| `client.backend` | 否 | `asu` | `nids` 选择本实现 |

UCM `AsuStore` 侧的对应键：`asu_backend: nids`、`asu_nids_main_config_path`、
`asu_nids_endpoint_config_path`、`asu_nids_agent_config_path`、`asu_nids_library_path`。
命名空间沿用 `kv_ns_ids`（`_fawa_wa` 取第二个），但 NIDS 后端不依赖它：路由由 librdma 的配置文件
决定，`kvnsid` 只是随每次请求透传。

> `kv-test` 目前通过 `UcmAsuCreateKvClient` 固定构造 ASU 传输实现，其配置文件里的
> `client.backend` 不生效；要用 `kv-test` 验证 NIDS，需要用本仓库的测试替身（见文末）或等后续接入。

## 语义与约束

1. **进程级单上下文**：ABI 的 `nids_kv_init` / `nids_kv_destroy` 没有句柄，因此一个进程只有一份
   NIDS 上下文。首个客户端负责初始化，其余客户端以**相同配置**加入（引用计数）；配置不一致时
   `Init` 返回 `INVALID_ARGUMENT`。scheduler 与 worker 若要使用不同配置，应分进程部署。
2. **只能注册 HBM**：`RegisterRegions` 仅接受 `MemoryType::DEVICE`，且地址与长度均需 512 字节对齐；
   其它类型返回 `BUFFER_NOT_SUPPORTED`。
3. **没有单 MR 反注册**：`UnregisterRegions` 只做 retire——旧 handle 再做 IO 立即返回
   `BUFFER_NOT_REGISTERED`，真正的 MR 释放在 `Shutdown`（`nids_kv_destroy`）时统一发生。
4. **两段超时**：`Wait` 分成"提交阶段"和"IO 等待"两段，计时方不同。
   - **提交阶段由客户端计时**：`Wait` 的 `timeoutMs`（0 用 `defaultWaitTimeoutMs`）到点仍未提交时，
     返回 `StatusCode::TIMEOUT`，同时把任务标记为放弃；worker 在碰库之前检查该标记并丢弃任务，
     因此正常情况下不会产生 ABI 任务（极小窗口内已提交的，其 ABI 任务落到 `nids_kv_destroy` 回收）。
   - **IO 等待由算子计时**：算子在内部保证快速返回并自行判定超时，失败时返回
     `NIDS_KV_ERR_WAIT_TIMEOUT`，映射为 `TIMEOUT`。因此 AsuStore 的 `asu_wait_timeout_ms` /
     `asu_query_timeout_ms` **只作用于提交阶段**，不约束 IO 完成时刻——这一点与 ASU 传输后端不同，
     后者这两个值是端到端超时。所以 worker 顺利提交时，`Wait` 的实际阻塞时长仍可能超过配置值
     （上界约为"提交预算 + 算子超时"）。库超时后，其查询降级（转 miss 并记
     `asu_lookup_timeout_fallback_total`）与 `asu_wait_timeouts_total` 仍然生效。
5. **提交是异步的，且客户端不分批**：`Query/Load/Store/DeleteAsync` 只做校验与入队，由客户端 worker
   线程调用 ABI；一个请求对应**一个** ABI 任务/一次 ABI 调用，库内部怎么分批是库的事。请求的 IO
   数超过 `nids.max_io_count`（默认 4096）时，提交阶段直接返回 `INVALID_ARGUMENT`，由调用方拆分。
   IO 类请求（Load/Store）与控制类请求（Query/Delete）各有一个消费线程：`nids_kv_exist` /
   `nids_kv_delete` 是同步调用，放在独立线程上，因此慢查询不会阻塞 `put_batch` / `get_batch` 的
   提交。代价是**跨任务的完成顺序不再与提交顺序绑定**（单个任务内部仍有序）；两个队列各自受
   `maxInflightTasks` 限制，最坏情况下在飞任务数约为该值的两倍。`Check` 不消费任务，`Wait` 无论
   成功、失败还是超时都会消费任务。
6. **`Check` 走 `nids_kv_check` 探测**：任务提交后用它的 `nids_task_id` 探测完成标志
   （非阻塞、不消费任务，库保证探测与 `nids_kv_wait` 并发安全）。未知任务 id 视为已完成——与 ABI
   约定一致。探测本身失败时返回"已完成"，把错误留给随后的 `Wait` 上报，避免调用方在轮询里死等。
   **`nids_kv_check` 是必需符号**：缺失时 `Init` 直接返回 `UNSUPPORTED` 并指出缺哪个符号——否则
   轮询完成状态的调用方（如 vLLM 的 dump）会永远等不到完成。
7. **`IoOptions::prerequisite`** 在消费该任务的线程（IO 线程或控制线程）上执行一次，失败则不产生
   IO，任务以该错误完成。
8. **被放弃的 ABI 任务会被尽快回收**：`Wait` 超时放弃任务后，若该任务已提交进库，由一个专用的回收
   线程立即 `nids_kv_wait` 掉它，把 stripe/流控预算还给库，而不是留到 `nids_kv_destroy`。
9. **强一致读（`LoadAsyncWithConsistence`）**：走可选的 `nids_kv_get_batch_integrity` 符号，该校验
   返回的 value block（ABI 置 `IntegrityCheck=1`，DW11[30]）。若已加载的 `librdma.so` 未导出该符号，
   调用直接返回 `UNSUPPORTED` 且不提交任务（`taskId == kInvalidTaskId`），**绝不降级**为普通
   `nids_kv_get_batch`。未通过校验的 entry 上报协议状态 `5`（"value block not integrity"），为终止态、
   不可重试，映射为 `IO_ERROR`，整批上报为 `PARTIAL_FAILED`（而非 `NOT_FOUND`）。

## IO 参数映射

| NIDS 参数 | 取值 |
| --- | --- |
| `handle` | `KVBuffer::buffer.handle`（即 `nids_kv_register_regions` 返回的 `mr_id+1`） |
| `key_low` | `CacheKey` 的 8 字节按小端解释 |
| `key_high` | `0` |
| `mr_offset` | `buffer.region.addr - 注册时的基址` |
| `block_length` | `buffer.region.size`（必须 512 对齐） |
| `storage_offset` | `KVBuffer::offset` |
| `kvnsid` | `IoOptions::kvns` 的 `XXH32(seed=5381)`；为空时用 `nids.kv_ns_id` |

## 状态映射

整体错误：`INVALID_PARAM→INVALID_ARGUMENT`、`NOT_INITIALIZED`、`STRIPE_FULL` /
`FLOW_CONTROL_LIMIT_EXCEEDED` / `TASK_IN_USE→RESOURCE_BUSY`、`WAIT_TIMEOUT` /
`FLOW_CONTROL_TIMEOUT→TIMEOUT`、`MEMCPY_FAILED` / `RETRY_EXHAUSTED→IO_ERROR`、
`PARTIAL_FAILURE→PARTIAL_FAILED`、`TASK_NOT_FOUND`、其余 → `INTERNAL_ERROR`；
服务端 CQE 错误（`[-0x107FF,-0x10000]`）保留在消息中。

每个 entry 的 4bit 协议状态：`0→OK`、`1→ENTRY_RETRY_ADVISED`、`2→ENTRY_NO_RETRY_ADVISED`、
`3→ENTRY_KEY_NOT_FOUND`、`4→ENTRY_DATA_NOT_EXIST`、`5→IO_ERROR`（value block 未通过完整性校验，来自
`nids_kv_get_batch_integrity`）。存在性查询的 entry 状态与 ASU 路径一致：
命中 `ENTRY_KEY_EXIST`、未命中 `ENTRY_KEY_NOT_EXIST`；删除操作 `out_deleted=0` 的条目返回
`ENTRY_DELETE_FAILED`。

## 指标

NIDS 后端发布与 ASU 后端**同名**的 `kv_client_*` 指标，因此把 `asu_backend` 切到 `nids` 时看板无需
改动：四种操作的 requests/entries/errors、wait 的 requests/errors，以及 enqueue/queue/process/send/
e2e 五个时延直方图。差异只有一处语义：NIDS 不分批，`task_send_duration_seconds` 衡量的是一次 ABI
调用（`put_batch`/`get_batch`/`exist`/`delete`）的耗时，`task_process_duration_seconds` 只覆盖
prerequisite 与参数装配。

此外有一个 NIDS 专属计数器 `kv_client_submission_timeout_total`：提交阶段超过 `Wait` 预算而被放弃的
请求数——这类请求**从未进入库**，因此也不会出现在 e2e 直方图里。

## 测试

`tests/client/nids_stub/` 提供了 `librdma.so` 的内存替身（同一个 ABI 头），支持注入初始化失败、
地址回填、提交失败、等待超时、`BUFFER_TOO_SMALL`、每 entry 状态、存在/删除位图，并记录每次调用的
全部参数。`tests/client/kv_client_nids_impl_test.cc` 通过 `nids.library_path` 指向该替身，覆盖
加载/版本校验、注册约束、参数换算、单请求单调用、上限校验、状态映射、retire、多实例共享上下文、
提交阶段超时与放弃，以及"控制调用不阻塞 IO 提交"与"双 worker 关停"两个并发场景，无需真实硬件。
