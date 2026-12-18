<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->
# Mooncake KVClient Write and Delete Path Design

[简体中文](../../zh/design/mooncake-kvclient-write-delete-design.md)

When external storage is enabled in Mooncake Store, each Mooncake Client loads the KVClient plugin in-process to coordinate KV cache writes and deletes across native storage and KVClient external storage. See the [Mooncake deployment guide](../guide/mooncake-deployment.md) for deployment setup and the [KVClient plugin implementation](../../../src/mooncake/kvclient_plugin.cc).

The write path covers both whole-object dual writes and layered range sessions, using native and external storage as mutual fallbacks so a key succeeds once either target completes the full object. The delete path submits deletions to both targets independently while preserving native Master return semantics. Mooncake Client owns concurrent scheduling, session error isolation, and result merging, dispatching whole-object and range write/delete requests to the underlying KVClient plugin through `ExternalStoreBackend`.

## 1. Write paths

Mooncake Client provides two write paths based on granularity: whole-object dual writes and layered range sessions. Both paths submit asynchronous external writes ahead of native work to overlap I/O latency, and a key succeeds once either storage target writes the complete object.

### 1.1 Whole-object dual writes

`Client::Put` and `Client::BatchPut` handle whole-object writes for `put`, `put_parts`, `put_batch`, `put_from`, `batch_put_from`, and `batch_put_from_multi_buffers`.

1. **Validate inputs.** Parameter and checksum checks run first. Validation failures return immediately without submitting external writes.
2. **Dispatch concurrently.** `BatchPutExternalAsync` submits `KvClient::StoreAsync` through `put_async` (supporting both registered device and host buffers) while the native path runs `PutStart -> Transfer -> PutEnd / PutRevoke`.
3. **Merge results.** After native execution finishes, `CompleteExternalPut` waits for the external task and merges per-key statuses. Either path succeeding returns `OK` (native `OBJECT_ALREADY_EXISTS` counts as native success); external failures log a `WARNING`; dual failures return the native `ErrorCode`. `ExternalStoreTaskGuard` owns the async handle and guarantees `Wait` completes on normal return, early exit, or exception unwinding.

![Mooncake and KVClient whole-object dual-write sequence](../../assets/images/mooncake-kvclient-whole-put-sequence-en.svg)

### 1.2 Layered range sessions

When an inference engine offloads KV cache layer by layer, `RealClient` populates each object across repeated range writes through its range put session APIs (`batch_put_session_start`, `batch_put_from_multi_buffer_ranges`, `batch_put_session_end`, and `batch_put_session_revoke`). `PutSessionEntry` tracks native and external completeness independently with three state fields:

```cpp
struct PutSessionEntry {
    bool external_only{false};                 // Set when native allocation fails or yields no memory replica
    std::optional<ErrorCode> native_error{};   // First native range error; stops subsequent native ranges for this key
    std::optional<ErrorCode> external_error{}; // First external range error; stops subsequent external ranges for this key
};
```

Because one object is assembled across multiple range writes, any failed range leaves that destination's copy incomplete. Once a destination latches its first error, later ranges skip that destination until session teardown, preventing Master from publishing a partial memory replica.

| Stage | Dual-write session (`external_only = false`) | External-only session (`external_only = true`) |
| --- | --- | --- |
| `batch_put_session_start` | `StartBatchPutForSizes` succeeds with memory replicas and opens a dual-write session | With external storage enabled and valid input parameters, native allocation failure or absence of memory replicas opens an external-only session (clearing HotCache and calling `BatchPutRevoke` on non-memory replicas when applicable) |
| `batch_put_from_multi_buffer_ranges` | Concurrently submits active destinations (`BatchPutExternalRangesAsync` when `external_error` is unset; `BatchTransferWriteRanges` when `native_error` is unset); `complete_session_range_put` updates both error states independently | Submits external ranges only while `external_error` is unset; returns written bytes on success or latches the first `external_error` on failure |
| `batch_put_session_end` | Marks `writable = false` and waits via `wait_session_put_idle` for inflight transfers to finish; keys without `native_error` proceed to `BatchPutEnd`; keys with `native_error` are removed from `BatchPutEnd` by `collect_failed_native_puts` and revoked via `revoke_put_replicas` | Marks `writable = false`, waits for inflight transfers to finish, and erases the local session |
| `batch_put_session_revoke` | Marks `writable = false`, waits via `wait_session_put_idle` for inflight transfers to finish, and calls `revoke_put_replicas` (HotCache eviction, `BatchPutRevoke`, and session removal) | Marks `writable = false`, waits for inflight transfers to finish, and erases the local session without calling Master or deleting external objects |

![Layered range put session state machine and teardown routing](../../assets/images/mooncake-kvclient-session-state-machine-en.svg)

## 2. Delete path

`Client::Remove` and `Client::BatchRemove` (exposed as `remove` and `batchRemove`) delete external objects independently of native replica leases and the `force` flag. `removeByRegex` and `removeAll` operate only on native Master replicas and do not invoke external store deletion.

1. **Submit external delete first.** `BatchRemoveExternalAsync` invokes `KvClient::DeleteAsync` through `remove_async` before calling `master_client_.Remove` or `BatchRemove`.
2. **Wait for external delete and log diagnostics.** After native deletion returns, `CompleteExternalRemove` waits for the submitted external delete task to finish and logs a `WARNING` for failed entries.
3. **Preserve native return semantics.** The API returns the native Master result regardless of whether external deletion succeeds or fails.

![Mooncake and KVClient independent delete sequence](../../assets/images/mooncake-kvclient-delete-sequence-en.svg)

## 3. Per-API fallback and return results

Write APIs use native and external storage as mutual fallbacks, while delete APIs preserve native Master semantics. Each API behaves as follows when either storage path fails, both fail, or edge conditions occur.

| API (and upper-layer entries) | Native fails, external succeeds | Native succeeds, external fails | Dual failure / edge cases |
| --- | --- | --- | --- |
| `Client::Put` / `BatchPut` (`put` / `put_parts` / `put_batch` / `put_from` / `batch_put_from` / `batch_put_from_multi_buffers`) | External write overrides failure and returns `OK` (covers native `PutStart`, `Transfer`, `PutEnd`, or `PutRevoke` failure) | Logs external `WARNING` and returns `OK` (native `OBJECT_ALREADY_EXISTS` counts as success) | Dual failure returns the native `ErrorCode` and logs external `WARNING`; parameter or checksum failures return immediately without writing externally |
| `RealClient::batch_put_session_start` | With external storage enabled and valid input parameters, opens an `external_only = true` session and returns `0` (clearing HotCache and calling `BatchPutRevoke` on non-memory replicas when no memory replica exists) | N/A (allocation only; no external I/O in this stage) | Returns native error (or `INVALID_REPLICA`) when external storage is disabled; invalid parameters return `INVALID_PARAMS` |
| `RealClient::batch_put_from_multi_buffer_ranges` | Latches first `native_error` (halting further native ranges for this key) and returns external bytes written | Latches first `external_error`, logs `WARNING` (halting further external ranges for this key), and returns native bytes written | When both destinations have failed (`external_only` with `external_error`, or both `native_error` and `external_error` set), returns `native_error` if present, else `external_error`; invalid arguments or bounds return `INVALID_PARAMS` |
| `RealClient::batch_put_session_end` | Dual-write session with `native_error`: removes key from `BatchPutEnd` and runs `revoke_put_replicas`, returning `OK` if revoke succeeds; `external_only` session: waits for inflight transfers and erases session, returning `OK` | Dual-write session with `external_error`: commits native replicas through `BatchPutEnd` and returns its result | Dual-write session with both errors: removes key from `BatchPutEnd` and runs `revoke_put_replicas`, returning `native_error` (or the revoke error if revoke fails); `external_only` with `external_error` returns `*external_error`; native `BatchPutEnd` failure returns that error |
| `RealClient::batch_put_session_revoke` | `external_only` session: waits for inflight transfers, erases local session, and returns `OK` (no Master call, no external delete) | Dual-write session: waits for inflight transfers and calls `revoke_put_replicas`, returning the native revoke result (`OBJECT_NOT_FOUND` treated as `OK`) | Native `BatchPutRevoke` failure returns the native error (`RPC_FAIL` on response count mismatch) |
| `Client::Remove` / `BatchRemove` (`remove` / `batchRemove`) | Waits for the submitted external delete task to finish and returns the native `ErrorCode` | Waits for the submitted external delete task to finish, logs `WARNING`, and returns `OK` | Waits for the submitted external delete task to finish, logs external `WARNING`, and returns the native `ErrorCode` (`removeByRegex` / `removeAll` do not invoke external delete) |
