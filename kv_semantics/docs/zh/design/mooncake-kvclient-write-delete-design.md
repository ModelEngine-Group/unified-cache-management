<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->
# Mooncake 接入 KVClient 写入与删除路径设计

[English](../../en/design/mooncake-kvclient-write-delete-design.md)

Mooncake Store 在启用外部存储后，由每个 Mooncake Client 在进程内加载 KVClient 插件，将 KV Cache 的写入与删除协同下发到原生存储和 KVClient 外部存储。部署配置参见 [Mooncake 部署指南](../guide/mooncake-deployment.md)，插件源码参见 [KVClient 插件实现](../../../src/mooncake/kvclient_plugin.cc)。

写入路径同时覆盖整对象双写与分层 Range Session 写入，原生与外存互为兜底，任一目标完整写入成功即返回成功；删除路径独立向两边提交删除，并保持原生 Master 的返回语义。Mooncake Client 负责原生与外存的并发调度、会话容错和结果合并，并通过 `ExternalStoreBackend` 的写删接口将整对象与分片请求下发到底层 KVClient 插件。

## 1. 写入路径

Mooncake Client 按写入粒度提供全量双写和分层 Range Session 写入两条路径。两条路径都在原生操作之前异步提交外存写入，以重叠 I/O 延迟；只要原生或外存任一目标完整写入成功，该 key 即返回成功。

### 1.1 全量双写

`Client::Put` 和 `Client::BatchPut` 处理整对象写入，上层入口包括 `put`、`put_parts`、`put_batch`、`put_from`、`batch_put_from` 和 `batch_put_from_multi_buffers`。

1. **前置校验。** 先检查参数与校验和；校验失败直接返回错误，不提交外存写入。
2. **并发提交。** 异步调用 `BatchPutExternalAsync`（支持已注册的 Device 显存与 Host 内存缓冲区，经 `put_async` 提交 `KvClient::StoreAsync`），同时执行原生 `PutStart -> Transfer -> PutEnd / PutRevoke`。
3. **结果收敛。** 原生流程结束后，`CompleteExternalPut` 等待外存任务完成并按 key 合并结果。任一路径成功即返回 `OK`（原生 `OBJECT_ALREADY_EXISTS` 视作原生成功）；外存失败记录 `WARNING` 日志；双路均失败时返回原生 `ErrorCode`。异步外存句柄由 `ExternalStoreTaskGuard` 托管，确保正常返回、早退和异常路径在退出前均完成 `Wait`。

![Mooncake 与 KVClient 全量双写时序](../../assets/images/mooncake-kvclient-whole-put-sequence-zh.svg)

### 1.2 分层 Range Session 写入

推理引擎逐层卸载 KV Cache 时，通过 `RealClient` 的 Range Put Session 接口（`batch_put_session_start`、`batch_put_from_multi_buffer_ranges`、`batch_put_session_end` 和 `batch_put_session_revoke`）分多次拼装同一对象。`PutSessionEntry` 使用三个状态字段独立追踪原生与外存两个目标的完整性：

```cpp
struct PutSessionEntry {
    bool external_only{false};                 // 原生分配失败或无内存副本时置 true，仅写外存
    std::optional<ErrorCode> native_error{};   // 原生首个分片错误码；非空后停止该 key 后续原生写入
    std::optional<ErrorCode> external_error{}; // 外存首个分片错误码；非空后停止该 key 后续外存写入
};
```

由于同一对象由多次分片拼装而成，任一目标只要某次分片失败，该目标上的副本就不再完整。会话锁存该目标的首个错误码后，后续分片不再写入该目标，直至会话结束统一收口，防止向 Master 发布残缺内存副本。

| 阶段 | 双写会话（`external_only = false`） | 仅写外存会话（`external_only = true`） |
| --- | --- | --- |
| `batch_put_session_start` | `StartBatchPutForSizes` 成功且包含内存副本，建立双写会话 | 启用外存且参数校验通过时，若原生分配失败或无内存副本，建立仅写外存会话（无内存副本时清 HotCache 并 `BatchPutRevoke` 非内存副本） |
| `batch_put_from_multi_buffer_ranges` | 并发提交未失效目标（无 `external_error` 调 `BatchPutExternalRangesAsync`，无 `native_error` 调 `BatchTransferWriteRanges`），由 `complete_session_range_put` 独立更新两路错误状态 | 仅在无 `external_error` 时提交外存；成功返回本次写入字节数，失败锁存首个 `external_error` |
| `batch_put_session_end` | 置 `writable = false` 并经 `wait_session_put_idle` 等待在途传输归零；原生无错的 key 走 `BatchPutEnd`，存在 `native_error` 的 key 由 `collect_failed_native_puts` 从 `BatchPutEnd` 列表中移出并转调 `revoke_put_replicas` | 置 `writable = false`、等待在途传输归零并删除本地会话 |
| `batch_put_session_revoke` | 置 `writable = false`、经 `wait_session_put_idle` 等待在途传输归零后调用 `revoke_put_replicas`（清 HotCache、`BatchPutRevoke`、删除会话） | 置 `writable = false`、等待在途传输归零后直接删除本地会话，不调 Master，也不删外存 |

![分层 Range Session 状态机与收口分流](../../assets/images/mooncake-kvclient-session-state-machine-zh.svg)

## 2. 删除路径

`Client::Remove` 和 `Client::BatchRemove`（上层入口为 `remove` 和 `batchRemove`）在原生删除之外独立发起外存删除，不依赖原生副本租约，也不受 `force` 取值影响。`removeByRegex` 和 `removeAll` 仅删除原生 Master 副本，不调用外存删除。

1. **前置提交外存删除。** 在调用 `master_client_.Remove` 或 `BatchRemove` 之前异步提交 `BatchRemoveExternalAsync`（经 `remove_async` 调用 `KvClient::DeleteAsync`）。
2. **等待外存删除完成并记录日志。** 原生删除返回后，`CompleteExternalRemove` 等待已提交的外存删除任务结束，对失败条目打印 `WARNING` 日志。
3. **保持原生返回语义。** 接口最终返回原生 Master 的删除结果，不因外存成功或失败改变原有契约。

![Mooncake 与 KVClient 独立删除时序](../../assets/images/mooncake-kvclient-delete-sequence-zh.svg)

## 3. 各 API 降级策略与返回结果

写入路径以双目标互为兜底，删除路径保持原生 Master 语义。当原生或外存任一路失败、双路均失败或触发边界条件时，各 API 的行为与返回结果如下。

| API（含上层入口） | 原生失败 · 外存成功 | 原生成功 · 外存失败 | 双路均失败 / 边界条件 |
| --- | --- | --- | --- |
| `Client::Put` / `BatchPut`（`put` / `put_parts` / `put_batch` / `put_from` / `batch_put_from` / `batch_put_from_multi_buffers`） | 外存兜底覆写结果，返回 `OK`（覆盖原生 `PutStart`、`Transfer`、`PutEnd`、`PutRevoke` 任一阶段失败） | 记录外存 `WARNING`，返回 `OK`（原生 `OBJECT_ALREADY_EXISTS` 视作成功） | 双路失败返回原生 `ErrorCode` 并记外存 `WARNING`；前置参数或校验和失败直接返回校验错误，不写外存 |
| `RealClient::batch_put_session_start` | 启用外存且参数校验通过时建立 `external_only = true` 会话并返回 `0`（无内存副本时清 HotCache 并 `BatchPutRevoke` 非内存副本） | N/A（本阶段仅做原生分配，不发起外存 I/O） | 未启用外存返回原生错误（或 `INVALID_REPLICA`）；参数校验失败返回 `INVALID_PARAMS` |
| `RealClient::batch_put_from_multi_buffer_ranges` | 锁存首个 `native_error` 并停止该 key 后续原生写入，本次返回外存写入字节数 | 锁存首个 `external_error`、记 `WARNING` 并停止该 key 后续外存写入，本次返回原生写入字节数 | 双目标均失效（`external_only` 且存在 `external_error`，或同时存在 `native_error` 与 `external_error`）返回错误码，优先 `native_error`，否则 `external_error`；参数或越界校验失败返回 `INVALID_PARAMS` |
| `RealClient::batch_put_session_end` | 双写会话曾有 `native_error`：从 `BatchPutEnd` 移出并调用 `revoke_put_replicas`，撤销成功返回 `OK`；`external_only` 会话：等待在途传输完成后删除会话，返回 `OK` | 双写会话曾有 `external_error`：正常走 `BatchPutEnd` 发布原生副本并返回其结果 | 双写会话双路均失败：从 `BatchPutEnd` 移出并调用 `revoke_put_replicas`，返回 `native_error`（若 revoke 自身失败则覆写为 revoke 错误码）；`external_only` 存在 `external_error` 返回 `*external_error`；原生 `BatchPutEnd` 失败直接返回该错误码 |
| `RealClient::batch_put_session_revoke` | `external_only` 会话：等待在途传输完成后删除本地会话，返回 `OK`（不调 Master，不删外存） | 双写会话：等待在途传输完成后执行 `revoke_put_replicas`，返回原生 revoke 结果（`OBJECT_NOT_FOUND` 视作 `OK`） | 原生 `BatchPutRevoke` 失败返回原生错误码（响应数不匹配返回 `RPC_FAIL`） |
| `Client::Remove` / `BatchRemove`（`remove` / `batchRemove`） | 等待已提交的外存删除完成，仍返回原生 `ErrorCode` | 等待已提交的外存删除完成并记 `WARNING`，返回 `OK` | 等待已提交的外存删除完成并记 `WARNING`，返回原生 `ErrorCode`（`removeByRegex` / `removeAll` 不触发外存删除） |
