# Runtime Mode Control (UCM Hot Switch)

After UCM is deployed with a vLLM engine, you can switch UCM's external cache logic on or off through the engine's HTTP API without restarting the service. The switch is scheduler-side, in-memory state: the HTTP handler forwards requests to the EngineCore scheduler through vLLM's existing utility RPC, and **no control or status files are read or written**.

Use it to quickly remove UCM from the request path during an incident, compare latency with and without UCM, or perform maintenance without changing the deployment configuration. Cache contents are not deleted when UCM is disabled.

## Prerequisites

- The engine uses vLLM's v1 engine and `--kv-transfer-config` selects UCM's `UCMConnector`.
- `ENABLE_UCM_PATCH=1` is set, as described in the [vLLM quickstart](../quick_start/index.md), so that the UCM patch hook is active in both the API-server and EngineCore processes.
- The API server has a vLLM engine client connected to EngineCore (the standard `vllm serve` setup).

No shared filesystem path, extra port, or background poller is required.

The API is mounted on the existing vLLM OpenAI API server:

```text
GET  /v1/ucm/runtime_mode
POST /v1/ucm/runtime_mode
```

Because the path starts with `/v1`, vLLM's normal `--api-key` / `VLLM_API_KEY` authentication applies. When an API key is configured, add `-H "Authorization: Bearer $VLLM_API_KEY"` to the commands below.

`POST` is a global privileged operation, not a per-client setting: one successful call changes the external-cache behavior of every EngineCore managed by this API server and therefore affects all requests that share it. The endpoint has no separate admin role or scope; anyone holding the API key, or anyone who can reach the port when no key is configured, can switch UCM off. In production, enable the API key, restrict network exposure of the API-server port, and keep the key away from ordinary inference clients.

## Query the current mode

```bash
curl -s http://127.0.0.1:8000/v1/ucm/runtime_mode
```

Example response:

```json
{
  "mode": "enabled",
  "supported": true,
  "engines": [
    {
      "engine_id": "engine-0",
      "dp_rank": 0,
      "mode": "enabled",
      "supported": true,
      "connector": "UCMDirectConnector"
    }
  ]
}
```

`GET` asks every EngineCore scheduler managed by this engine client and returns what it reports now; there is no cached request or acknowledgement file.

| Field | Meaning |
| --- | --- |
| `mode` | Aggregated scheduler-side mode. `null` while EngineCore schedulers report different modes. |
| `supported` | `true` only when every EngineCore scheduler's UCM connector implements the switch. |
| `engines` | Per-scheduler state: `engine_id`, `dp_rank`, `mode`, `supported`, `connector`. Its length is the number of EngineCore schedulers reached by this call. An entry also carries `config_error` only when `runtime_mode` was present but invalid and the connector fell back to `enabled`; the message names the rejected value. |

## Turn UCM off or on

```bash
# Turn UCM off: subsequent scheduling decisions are treated as external cache misses.
curl -s -X POST http://127.0.0.1:8000/v1/ucm/runtime_mode \
  -H 'Content-Type: application/json' \
  -d '{"enabled": false}'

# Turn UCM back on.
curl -s -X POST http://127.0.0.1:8000/v1/ucm/runtime_mode \
  -H 'Content-Type: application/json' \
  -d '{"enabled": true}'
```

`{"mode": "enabled"}` / `{"mode": "disabled"}` are equivalent to `{"enabled": true}` / `{"enabled": false}`. `mode` is matched case-insensitively after trimming whitespace and also accepts these aliases: enabled direction `enable`, `on`, `true`, `1`, `full`; disabled direction `disable`, `off`, `false`, `0`, `bypass`. The `enabled` field accepts a JSON boolean or the strings `"true"` / `"false"`. If both fields are provided they must agree. The same canonical values and aliases are accepted by the `runtime_mode` configuration option.

`POST` calls the EngineCore utility RPC synchronously and returns after every scheduler-side connector has updated its in-memory state:

- **200** with `"applied": true`: the mode was applied. The response also includes `changed` and `previous_mode`, plus all fields of a `GET` response for the resulting state.
- **400**: invalid or conflicting request body.
- **409** with `"applied": false`: a well-formed reply saying the switch was not applied, which the built-in connector produces when the selected connector does not support the switch. The error body includes the current state and `supported: false`.
- **415**: `Content-Type` is not `application/json` (parameters such as `; charset=utf-8` are allowed).
- **503**: the vLLM engine client is unavailable, the EngineCore RPC failed, or it timed out (10 s). For a multi-EngineCore client, the body distinguishes full and partial failure: `failed_engines` lists `{"index", "error"}` entries (index in `core_engines` order), `engines` contains the cores that replied successfully, and `applied` is `false`; `partial_applied`, `changed`, and `previous_mode` are included when at least one core replied. A partial fan-out is not rolled back. A 503 does not mean that no core changed: before retrying, call `GET` to check each core, or retry the same payload (POST is idempotent and converges all reachable cores). A timed-out core's state is unknown until `GET` succeeds.
- **500**: an EngineCore replied, but its state could not be aggregated, for example a missing or conflicting `enabled` / `mode` pair. This means the connector on that core returned something outside the protocol, such as a custom or version-mismatched connector; it does not mean the connector is merely unsupported.

## Configuration

There is exactly one configuration option for this feature:

```yaml
runtime_mode: "enabled"   # enabled | disabled; default: enabled
```

It belongs at the root of the UCM launch config (`kv_connector_extra_config.UCM_CONFIG_FILE` YAML or inline `kv_connector_extra_config`).

- `runtime_mode` is the initial state of the scheduler-side switch when the engine starts. It is the only configuration item.
- The runtime state is in memory only. Changes made through `POST` are not persisted and reset to `runtime_mode` when the engine restarts.
- There are no `runtime_control_enabled`, `runtime_control_file`, or `runtime_control_poll_interval_s` options and no `UCM_RUNTIME_CONTROL_FILE` environment variable.
- No control file, status file, or discovery directory is used.

## Behavior and switching semantics

The switch is read in the scheduler-side `UCMConnector.get_num_new_matched_tokens()` decision point:

- **`disabled`**: skip the UCM external lookup and return `(0, False)`, so vLLM takes the normal local-compute path without planning UCM loads or dumps. Scheduler-side plans left for that request (for example by a preempted attempt) are cleared before returning the miss. The check exists only in `get_num_new_matched_tokens()`: it applies to requests entering (or re-entering) that lookup after the switch.
- **`enabled`**: normal UCM behavior; new decisions perform external lookup, load, and dump planning again.
- **In-flight and already-admitted requests**: loads/dumps already planned and sent in connector metadata continue normally in the workers. Requests admitted before the switch remain in `requests_meta`, and `build_connector_meta()` is not mode-gated, so they may still schedule dumps; only lookups entering `get_num_new_matched_tokens()` after the switch are bypassed. For example, a request that was already generating tokens before the switch may keep dumping its newly completed blocks until it finishes. This is intentional best-effort semantics.
- **Store background work continues**: configured Store health probes / health breaker and GC keep running under their existing settings. Bypassed requests no longer contribute lookup-side hotness or passive-health signals, and GC may still reclaim cached entries under its normal policy.
- **No cache cleanup**: disabling does not clear external storage or close stores. It also does not change vLLM's own HBM prefix cache.
- **Takes effect on the next scheduling decision** after the synchronous RPC returns.

## How it works

```text
vLLM API Server process
  curl -> GET/POST /v1/ucm/runtime_mode
        -> RuntimeModeHttpService
        -> engine_client.engine_core.call_utility_async(
               "ucm_get_runtime_mode" / "ucm_set_runtime_mode", ...)
                           |
                  EngineCore utility RPC (existing vLLM channel)
                           v
EngineCore / Scheduler process
  EngineCore.ucm_get_runtime_mode() / ucm_set_runtime_mode()
        -> scheduler.connector.get_runtime_mode_state() / set_runtime_mode()
        -> in-process UCMConnector switch state
```

- The patch adds `ucm_get_runtime_mode` and `ucm_set_runtime_mode` methods to `vllm.v1.engine.core.EngineCore`.
- The API-server hook wraps vLLM's `build_app`: vLLM <= 0.27 uses `vllm.entrypoints.openai.api_server.build_app`, and vLLM >= 0.30 uses `vllm.entrypoints.launchers.app.build_app` (also covering the `api_server.entry` import binding). Route installation is idempotent and an installation failure never blocks engine startup.

## Data parallelism and other parallel topologies

`engines` has one entry per scheduler-side EngineCore managed by this API server's engine client (`engine_client.engine_core.core_engines`), not per GPU/worker. Each entry's `dp_rank` is that EngineCore's global data-parallel rank. `engine_id` is UCM's normalized engine id (the `_dp<N>` suffix appended by vLLM is removed), so two DP replicas can share the same `engine_id`; use `dp_rank` to identify them. The top-level `mode` is the common mode of all entries (`null` if they disagree), and `supported` is the AND of all entries' `supported` flags.

The scope of a request is this API server's engine client, not the whole cluster:

- **DP with internal load balancing (pure internal LB)**: the API server's client manages every DP EngineCore (`core_engines` contains all DP ranks, including remotely connected cores). `GET` lists all of them and `POST` fans the switch out to all of them, so one API-server endpoint controls the whole DP group.
- **DP with hybrid or external load balancing**: vLLM makes each client manage only its local/subset EngineCores (`local_engines_only`). `GET`/`POST` on one API server then affects only the EngineCores listed in that response; send the same request to every API server to switch all replicas. `mode` and `supported` describe only that response's `engines` subset.

The service does not discover other API servers or open new control paths; it sends the RPC to each `core_engines` entry of the engine client handling the HTTP request.

**PP / PCP / DCP** are parallel axes inside one EngineCore scheduler (workers of the same DP replica), so they do not add `engines` entries and need no separate switch:

- The gate is on the outer `UCMConnector` facade's `get_num_new_matched_tokens()`, before any inner connector lookup. PCP/DCP use `UCMCPConnector` (a subclass of `UCMLayerWiseConnector` → `UCMDirectConnector`) and inherit `supports_runtime_mode_control = True`; the same is true for the direct, layer-wise, mock, FAWA, and HLA paths. `use_lite`, inference-duration monitor, and the `UCMPDConnector` placeholder remain `supported: false`.
- **PP**: the scheduler still holds the single outer UCMConnector; per-stage worker work is already expressed in connector metadata. After a switch to `disabled`, new scheduler lookups return `(0, False)` and plan no new UCM loads/dumps; in-flight metadata-driven work continues. No worker-side switch is needed.
- **PCP / DCP**: the mode gate sits above the PCP/DCP key scoping, block layout, and sharding code. Switching modes does not change the topology, hashing, or cache layout; it only lets the scheduler skip the external lookup before those inner paths are entered.
- This analysis is code-path based plus CPU unit tests (including multi-EngineCore fan-out and the connector support flags). A real multi-GPU/NPU PP/PCP/DCP end-to-end run is still recommended before production.

## Observability

The following metrics are registered by default (`ucm/default_metrics_config.py`, `examples/metrics/metrics_configs.yaml`):

| Metric | Type | Meaning |
| --- | --- | --- |
| `connector_runtime_mode` | gauge | Current runtime mode: `0` = enabled, `1` = disabled |
| `connector_runtime_mode_bypassed_requests_total` | counter | Requests whose external lookup was bypassed at least once while disabled; counted once per request id until it finishes |
| `connector_runtime_mode_transitions_total` | counter | Real mode transitions observed by this scheduler-side connector process. The counter is per EngineCore, so one switch fanned out to N DP ranks adds N to the sum across ranks; count logical operations from the API's `changed` field instead of summing ranks. |

The scheduler also logs each transition (`UCM runtime mode switched ENABLED -> DISABLED`). Uses of `supported=false` connectors log a warning at startup.

## Scope and limitations

- The switch only controls the scheduler-side UCM external-cache decision for new lookups. It does not disable the model, vLLM, Worker execution, Store health probes, or GC, and does not delete any data.
- Supported inner connectors are the `UCMConnector` facade paths that set `supports_runtime_mode_control = True`: direct, layer-wise, CP, mock, FAWA, and hybrid linear attention (HLA). `use_lite`, `use_inference_duration_monitor`, and the `UCMPDConnector` placeholder report `supported: false`; `POST` returns 409 for them.
- Only `enabled` / `disabled` are provided. There is no `lite` or shadow evaluation mode.
- The switch state is process-local and in memory. It is not a distributed consensus protocol and is not persisted across restarts; after a restart the configured `runtime_mode` applies again.
- Requires a vLLM v1 EngineCore managed by the API server's engine client. If the engine client or EngineCore RPC is unavailable, the endpoint returns 503.
- `engine_id` is an identifier for the current engine process, not a stable cross-restart key: vllm-ascend appends a random UUID suffix to it on startup. Use `dp_rank` together with the API-server/deployment instance for monitoring or correlation; do not use `engine_id` as a persistent key.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| GET returns 503 | Confirm the vLLM API server is using the standard engine client with a live EngineCore (`engine_client.engine_core`). |
| GET returns 404 | The route was not mounted; confirm `ENABLE_UCM_PATCH=1` and that the engine uses a supported vLLM API-server layout. |
| `supported: false` / POST returns 409 | The selected inner connector does not implement the scheduler gate (see "Scope and limitations"). Use a standard `UCMConnector` direct/layer-wise deployment. |
| POST returns 500 | An EngineCore returned a state that could not be aggregated (missing or conflicting `enabled` / `mode`). Check the connector and its version on that core; this is different from "unsupported", which is reported as 409. |
| `engines[].config_error` is present | `runtime_mode` was set to an invalid value and the connector fell back to `enabled`. Fix the value in the launch config and restart; the message names the rejected value. |
| POST returns 415 | Send `Content-Type: application/json` with a JSON object body. |
| POST returns 503 | The EngineCore RPC failed or timed out; check `failed_engines`, the API-server log, and whether EngineCore is still running. If any core is listed in `engines`, the switch partially applied: `GET` the state or retry the same payload before issuing a different one. |
| Mode returns to the old value after restart | Expected: the switch is in memory only; the startup value comes from `runtime_mode`. |
