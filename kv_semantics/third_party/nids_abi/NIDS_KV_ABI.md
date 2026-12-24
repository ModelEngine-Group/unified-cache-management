# NIDS KV C ABI

`include/kv/nids_kv_abi.h` 定义了`librdma.so` 对外导出的 POD-only C ABI，
供外部项目（如unified-cache-management的`KvClientNidsImpl`）通过
`dlopen`/`dlsym`调用。

## 生命周期

```text
nids_kv_init(config)                # 初始化：device/flag buffer、建链、路由
nids_kv_register_regions(regions)   # 只注册 cache MR，即业务HBM （可多次追加）
nids_kv_put_batch / get_batch       # 只提交IO，返回taskId
nids_kv_get_batch_integrity         # get_batch 的强一致读变体（校验 value block，可选符号）
nids_kv_check(task_id)              # 非阻塞完成探测（不消费任务）
nids_kv_wait(task_id)               # 阻塞等待
nids_kv_exist / delete              # 同步控制操作
nids_kv_destory()                   # 释放全部资源
```

调用顺序：`nids_kv_init` -> `nids_kv_register_regions` -> IO -> `nids_kv_destory`
`nids_kv_init` 不注册任何业务 HBM；`nids_kv_register_regions` 只注册 cache MR。
这样调用方的 `KvClient::Init` 对应 `nids_kv_init`, `RegisterRegions` 对应
`nids_kv_regsiter_regions`。

## 配置

`NidsKvInitConfig` 显式携带：

- `main_config_path`：主配置（必填）；
- `endpoint_config_path`：endpoint配置，NULL时由著配置同根目录推导；
- `agent_config_path`：agent配置，NULL时不启用agent；
- `device_id`：-1 使用当前 ACL device； >=0 时 ABI 会调用 `aclrtSetDevice`。

ABI 不读取 `RDMA_KV_*` 环境变量。

## 内存注册

`NidsKvRegion.memory_type` 只接受 NIDS_KV_MEM_DEVICE`（HBM）。 注册成功后：

```text
handle          = mr_id + 1         # 传给get/put
registered_addr = 实际注册地址       # 必须等于输入的 addr
size            = 输入size          
token_id        = 0                 # 预留
```

契约：

- 库只使用调用方传入的`addr`注册，不会替换地址，也不会注册时重新分配HBM。
- `registered_addr` 必须等于输入 `addr`；若库无法在该地址上完成注册，调用失败。
- 失败时本次调用不产生任何可用的新handle，调用方可更换HBM地址后重试。
- 可多次调用，新handle追加在已注册handle之后。

## IO映射

`kv::KVBuffer` 到nids参数的映射：

```text
mr_id               = handle - 1
mr_offset           = entry.buffer.region.addr - original_base
block_length        = entry.buffer.region.size
storage_offset      = entry.offset
key_low             = CacheKey的8字节
key_high            = 0
kvnsid              = 由 IoOptions.kvns解析
```

- `original_base`是注册时传入的`addr`，即KVBuffer所在的MRregion的首地址
- `block_length`是单词IO长度，不是整个MR大小，必须512对其且不超过nids单IO上限
- `mr_offset + block_length` 不能超过该handle的`size`

## 强一致读

`nids_kv_get_batch_integrity` 是 `nids_kv_get_batch` 的强一致变体，签名完全一致；
区别仅在于读请求置 `IntegrityCheck=1`（DW11[30]），并在返回时校验 value block。

- 旧版 `librdma.so` 可能不导出该符号，调用方须按**可选符号**处理：`dlsym` 失败时直接返回
  UNSUPPORTED（不提交任务、`taskId` 保持无效值），**不得降级**为普通 `nids_kv_get_batch`。
- value block 未通过完整性校验时，对应 entry 的 `out_entry_status` 为 5，是终止态、不可重试；
  调用方将该 entry 映射为 IO_ERROR（而非 Key/Data 不存在），整批按 PARTIAL_FAILED 上报。

## 完成检查

`nids_kv_check(task_id, &completed)` 是非阻塞完成探测：

- 只读取一次完成标志，不等待；
- **不消费任务**：不释放 stripe/流控、不擦除任务状态；
- 返回 `NIDS_KV_SUCCESS` 时， `completed` 为1表示已完成，0表示未完成
- 位置 `task_id` 视为已完成（`completed = 1`）
- 即使 check 报告已完成，调用方仍须调用 `nids_kv_wait` 获取逐entry状态
  并释放任务
- 与 `nids_kv_wait` 并发时，库内部保证 check 读取期间该任务的stripe不会被释放或复用

## 等待与状态

`nids_kv_wait` 是阻塞调用，`wait_mode`：

- `NIDS_KV_WAIT_BLOCK`：设备侧轮询；
- `NIDS_KV_WAIT_NO_BLOCK`： host侧轮询。

`out_entry_status`按提交顺序返回每个entry的4bit协议状态：

| 值 | 含义 |
| --- | --- |
| 0 | 成功 |
| 1 | 建议重试 |
| 2 | 不建议重试 |
| 3 | Key 不存在 |
| 4 | data 不存在 |
| 5 | value block 未通过完整性校验（终止，不可重试） |

容量不足时返回`NIDS_KV_ERR_BUFFER_TOO_SMALL`，并通过`out_entry_count`
给出所需大小。

## 错误码

`NIDS_KV_ERR_*` 与 C++ `AIV_ERR_*` 一致；server CQE错误仍位于
`[-0x107FF, -0x10000]`。`nids_kv_error_string`可直接解码两者。

## 线程与生命周期

- 不同`task_id`可并发提交；同一`task_id`完成前不可重复提交。
- `nids_kv_wait`每个task只允许一个等待者。
- `nids_kv_register_regions`与IO并发时由库内部串行化；建议在开始IO前完成。
- nids不支持单MR反注册；调用方应在所有引用该MR的任务完成后，在`nids_kv_destory`时统一释放。

