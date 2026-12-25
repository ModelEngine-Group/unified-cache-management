# NIDS client backend (KvClientNidsImpl)

`KvClientNidsImpl` is the second implementation of `kv::KvClient`. It bypasses the `src/trans`
transport layer entirely: it loads `librdma.so` with `dlopen` at runtime and performs KV IO through
the [NIDS KV C ABI](../../../third_party/nids_abi/NIDS_KV_ABI.md). Both implementations share the
public interface, key normalization and status codes, so callers (`libasustore.so`, `kv-test`) do not
need to distinguish them.

## Build

```bash
cmake -S kv_semantics -B build-kv -DBUILD_KV_CLIENT_NIDS=ON   # ON by default
```

- With `-DBUILD_KV_CLIENT_NIDS=OFF` the tree still compiles: the NIDS sources are excluded and
  `client.backend=nids` fails `Init` with an explicit `UNSUPPORTED` status, leaving the ASU
  transport path untouched.
- The ABI headers are vendored under
  [`kv_semantics/third_party/nids_abi/`](../../../third_party/nids_abi/README.md) and located through
  the CMake variable `KV_NIDS_ABI_DIR`, which defaults to that directory (point it at an external
  checkout to compare against a delivery). They stay a private dependency and never appear in the
  public `include/` surface.

## Selecting the backend

```cpp
auto client = kv::CreateKvClientNids();      // construct the NIDS implementation directly
auto client = kv::CreateKvClient(config);    // dispatch on config.backend
std::unique_ptr<kv::KvClient> UcmAsuCreateKvClientNids();  // for dlopen consumers such as kv-test
```

`config.backend` is set by the `client.backend=asu|nids` key and defaults to `asu`, so existing
configurations keep their behavior. Note that `KvClientConfig::LoadFromFile` replaces the whole
configuration object (existing semantics), so file-based deployments must state
`client.backend=nids` in the file; `AsuStore`'s `asu_backend=nids` is re-applied after loading.

## Configuration

Keys in `KvClientConfig::attrs` (a `key=value` file uses the same names):

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `nids.library_path` | no | `UCM_NIDS_LIBRARY_PATH`, then `librdma.so` | `dlopen` candidates, tried in order |
| `nids.main_config_path` | yes | — | main config passed to `nids_kv_init` |
| `nids.endpoint_config_path` | no | derived by the library | endpoint/routing config |
| `nids.agent_config_path` | no | agent disabled | |
| `nids.device_id` | no | `transportConfigs[0].deviceId`, then `-1` | `-1` keeps the current ACL device |
| `nids.kv_ns_id` | no | `0` | namespace used when the request omits the explicit `kvns` argument |
| `nids.max_io_count` | no | `4096` | IOs allowed in one request; above it the submit fails with `INVALID_ARGUMENT`, never split |
| `nids.shutdown_waiter_timeout_ms` | no | `5000` | how long `Shutdown` waits for callers still inside `nids_kv_wait`; must be positive |
| `client.backend` | no | `asu` | `nids` selects this implementation |

The UCM `AsuStore` equivalents are `asu_backend: nids`, `asu_nids_main_config_path`,
`asu_nids_endpoint_config_path`, `asu_nids_agent_config_path` and `asu_nids_library_path`. The
namespace keeps coming from `kv_ns_ids` (the second entry for `_fawa_wa` deployments), but the NIDS
backend does not depend on it: routing comes from the librdma config files and `kvnsid` is only passed
through with each request.

> `kv-test` still constructs the ASU transport implementation through `UcmAsuCreateKvClient`, so
> `client.backend` in its config file has no effect. Use the test double described at the end of this
> page to exercise NIDS, or wait for the follow-up wiring.

## Semantics and constraints

1. **One context per process**: `nids_kv_init` / `nids_kv_destroy` take no handle, so a process owns
   a single NIDS context. The first client initializes it and later clients join with a matching
   configuration (reference counted); a mismatch fails `Init` with `INVALID_ARGUMENT`. Run roles with
   different configurations in separate processes.
2. **HBM only**: `RegisterRegions` accepts `MemoryType::DEVICE` only, with 512-byte aligned address
   and length; other types return `BUFFER_NOT_SUPPORTED`.
3. **No per-MR release**: `UnregisterRegions` only retires the handle. Later IO fails fast with
   `BUFFER_NOT_REGISTERED`, while the MR itself is released by `nids_kv_destroy` at `Shutdown`.
4. **Two stages, two clocks**: `Wait` first waits for the client thread to submit the task, then for
   the IO itself.
   - The **submission stage is timed by the client**: if `timeoutMs` (or `defaultWaitTimeoutMs` when
     zero) expires before submission, `Wait` returns `StatusCode::TIMEOUT` and marks the task
     abandoned; the worker drops it before touching the library, so no ABI task is created (a task
     submitted inside that small window is reclaimed by `nids_kv_destroy`).
   - The **IO stage is timed by the operator**: `nids_kv_wait` returns promptly and enforces its own
     timeout, reporting `NIDS_KV_ERR_WAIT_TIMEOUT`, which maps to `TIMEOUT`. AsuStore's
     `asu_wait_timeout_ms` / `asu_query_timeout_ms` therefore gate the **submission stage only** and do
     not bound IO completion - unlike the ASU transport backend, where they are end-to-end timeouts.
     When submission is prompt, a `Wait` can still block longer than configured (roughly the
     submission budget plus the operator timeout). The store's timeout fallback (query becomes a miss,
     counted in `asu_lookup_timeout_fallback_total`) and `asu_wait_timeouts_total` still fire.
5. **Asynchronous submission, no client-side batching**: the `*Async` calls only validate and
   enqueue; a client worker thread invokes the ABI. One request maps to exactly one ABI task and one
   ABI call - how the library batches internally is its business. A request above
   `nids.max_io_count` (default 4096) fails at submit time with `INVALID_ARGUMENT`, and the caller
   splits. IO requests (Load/Store) and control requests (Query/Delete) each have their own consumer
   thread: `nids_kv_exist` / `nids_kv_delete` are synchronous, so they run on a separate thread and a
   slow query can no longer block `put_batch` / `get_batch` submissions. The cost is that completion
   order across tasks no longer follows submission order (it still does within one task), and each
   queue is bounded by `maxInflightTasks`, so the worst-case in-flight count is about twice that
   value. `Check` never consumes a task, `Wait` always consumes it, including on timeout.
6. **`Check` probes `nids_kv_check`**: once a task is submitted, its `nids_task_id` is
   probed for its completion flag (non-blocking and non-consuming; the library guarantees the probe is
   safe against a concurrent `nids_kv_wait`). An unknown task id counts as completed, matching the ABI
   contract. A failed probe reports "completed" so the caller proceeds to `Wait`, which surfaces the
   real error instead of leaving a poll loop spinning. **`nids_kv_check` is required**: when the symbol
   is missing `Init` fails with `UNSUPPORTED` and names it, because a caller that polls for completion
   (a vLLM dump, for example) would otherwise wait forever.
7. **`IoContext::prerequisite`** runs once on the thread that consumes the task (the IO or the control
   consumer) before dispatch; a failure completes the task without IO.
8. **Abandoned ABI tasks are reclaimed promptly**: when `Wait` gives up on a task that already reached
   the library, a dedicated reaper thread calls `nids_kv_wait` for it immediately, returning its
   stripe/flow-control budget instead of leaving it until `nids_kv_destroy`.
9. **Strong-consistency read (`LoadAsyncWithConsistence`)**: routes to the optional
   `nids_kv_get_batch_integrity` symbol, which validates the returned value block (the ABI sets
   `IntegrityCheck=1`, DW11[30]). If the loaded `librdma.so` does not export it, the call returns
   `UNSUPPORTED` with no task submitted (`taskId == kInvalidTaskId`) and **never** downgrades to a
   plain `nids_kv_get_batch`. An entry that fails validation reports protocol status `5` ("value
   block not integrity"), a terminal, non-retryable error mapped to `IO_ERROR`, with the batch
   surfacing as `PARTIAL_FAILED` (not `NOT_FOUND`).

## IO argument mapping

| NIDS argument | Source |
| --- | --- |
| `handle` | `KVBuffer::buffer.handle` (the `mr_id+1` from `nids_kv_register_regions`) |
| `key_low` | the 8-byte `CacheKey` read little endian |
| `key_high` | `0` |
| `mr_offset` | `buffer.region.addr - registered base address` |
| `block_length` | `buffer.region.size` (must be 512-byte aligned) |
| `storage_offset` | `KVBuffer::offset` |
| `kvnsid` | `XXH32(seed=5381)` of the request `kvns`, else `nids.kv_ns_id` |

## Status mapping

Call level: `INVALID_PARAM→INVALID_ARGUMENT`, `NOT_INITIALIZED`, `STRIPE_FULL` /
`FLOW_CONTROL_LIMIT_EXCEEDED` / `TASK_IN_USE→RESOURCE_BUSY`, `WAIT_TIMEOUT` /
`FLOW_CONTROL_TIMEOUT→TIMEOUT`, `MEMCPY_FAILED` / `RETRY_EXHAUSTED→IO_ERROR`,
`PARTIAL_FAILURE→PARTIAL_FAILED`, `TASK_NOT_FOUND`, everything else `INTERNAL_ERROR`. Server CQE
codes (`[-0x107FF,-0x10000]`) are preserved in the message.

Per-entry 4-bit protocol status: `0→OK`, `1→ENTRY_RETRY_ADVISED`, `2→ENTRY_NO_RETRY_ADVISED`,
`3→ENTRY_KEY_NOT_FOUND`, `4→ENTRY_DATA_NOT_EXIST`, `5→IO_ERROR` (value block not integrity, from
`nids_kv_get_batch_integrity`). Existence queries mirror the ASU path
(`ENTRY_KEY_EXIST` for hits, `ENTRY_KEY_NOT_EXIST` for misses) and a delete entry with
`out_deleted=0` reports `ENTRY_DELETE_FAILED`.

## Metrics

The NIDS backend publishes the **same** `kv_client_*` metrics as the ASU backend, so switching
`asu_backend` to `nids` needs no dashboard change: requests/entries/errors for the four operations,
wait requests/errors, and the enqueue/queue/process/send/e2e latency histograms. Only two stage
semantics differ: NIDS does not batch, so `task_send_duration_seconds` measures a single ABI call
(`put_batch`/`get_batch`/`exist`/`delete`) and `task_process_duration_seconds` only covers the
prerequisite plus argument assembly.

One counter is NIDS-specific: `kv_client_submission_timeout_total`, the number of requests abandoned
because the submission phase exceeded the `Wait` budget. Those requests never reached the library and
therefore do not appear in the end-to-end histogram.

## Tests

`tests/client/nids_stub/` implements the same ABI header in memory and can inject initialization
failures, address backfill, submission failures, wait timeouts, `BUFFER_TOO_SMALL`, per-entry
statuses and existence/delete bitmaps, while recording every argument of every call.
`tests/client/kv_client_nids_impl_test.cc` points `nids.library_path` at that double and covers
loading/version checks, registration constraints, argument translation, the one-call-per-request rule
and its limit, status mapping, retirement, shared-context behavior, the submission-stage timeout, and
the two concurrency cases (control calls must not block submissions, shutdown must join both
consumers) without any hardware.
