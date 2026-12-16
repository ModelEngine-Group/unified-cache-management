# Runtime Mode Control

After UCM is deployed with a vLLM engine, you can switch UCM's cache logic on or off through the engine's HTTP API without restarting the service. The same API tells you whether UCM is **currently** enabled on the scheduler.

Use it to quickly remove UCM from the request path during an incident, compare latency with and without UCM, or perform maintenance without changing the deployment configuration. Cache contents are not deleted when UCM is disabled.

## Prerequisites

- The engine uses vLLM with `--kv-transfer-config` selecting UCM's `UCMConnector`.
- `ENABLE_UCM_PATCH=1` is set, as described in the [vLLM quickstart](../quick_start/index.md), so that UCM's patch hook is active in the API-server process.
- For an engine deployed on multiple hosts, the API-server process and the engine-core scheduler process must see the same control-file path. On a single host the default per-engine path in the system temp directory is shared automatically.

The API is mounted on the existing vLLM OpenAI API server:

```text
GET  /v1/ucm/runtime_mode
POST /v1/ucm/runtime_mode
```

Because the path starts with `/v1`, vLLM's normal `--api-key` / `VLLM_API_KEY` authentication applies. When an API key is configured, add `-H "Authorization: Bearer $VLLM_API_KEY"` to the commands below.

## Query the current mode

```bash
curl -s http://127.0.0.1:8000/v1/ucm/runtime_mode
```

Example response:

```json
{
  "engine_id": "engine-0",
  "mode": "enabled",
  "enabled": true,
  "desired_mode": "enabled",
  "desired_enabled": true,
  "pending": false,
  "supported": true,
  "controllable": true,
  "engine_running": true,
  "stale": false,
  "connector": "UCMDirectConnector",
  "connectors": ["UCMDirectConnector"],
  "scheduler_pids": [12345],
  "scheduler_statuses": [
    {
      "pid": 12345,
      "mode": "enabled",
      "enabled": true,
      "supports_runtime_mode_control": true,
      "connector": "UCMDirectConnector",
      "engine_id": "engine-0",
      "updated_at": 1760000000.0,
      "age_s": 0.4,
      "stale": false
    }
  ],
  "updated_at": 1760000000.0,
  "poll_interval_s": 1.0,
  "control_file": "/tmp/ucm_runtime_control_engine-0.json",
  "source": "vllm_config"
}
```

Use `enabled` for the effective state reported by the live scheduler process(es). It is `null` when no live scheduler has acknowledged the control target yet; inspect `engine_running`, `stale`, `supported`, and `desired_mode` in that case.

| Field | Meaning |
| --- | --- |
| `mode`, `enabled` | Effective mode observed by all live schedulers. `enabled` is `true` only for `enabled`. `null` means not acknowledged, transitioning, or unsupported. |
| `desired_mode`, `desired_enabled` | Mode currently written in the control file. `null` when no control file exists yet. |
| `pending` | `true` when the desired mode differs from the effective mode, or schedulers are still converging. |
| `supported` | Whether the selected UCM connector implements the runtime gate. `false` means a POST cannot take effect. |
| `controllable` | `false` when polling is pinned by `runtime_control_enabled: false`, `runtime_control_file: ""`, or the connector is unsupported. |
| `engine_running` | At least one live scheduler status record exists. |
| `stale`, `scheduler_statuses` | `stale` is true when records exist but none are active. Records from dead processes are ignored. |
| `connector`, `connectors`, `scheduler_pids` | Inner connector class name(s) and scheduler process ids that acknowledged the state. |
| `control_file`, `source`, `poll_interval_s` | Resolved control-file path, how it was selected (`vllm_config`, `environment`, `discovered`), and the scheduler poll interval. |

## Disable or enable UCM

```bash
# Disable UCM: new scheduling decisions become external cache misses.
curl -s -X POST http://127.0.0.1:8000/v1/ucm/runtime_mode \
  -H 'Content-Type: application/json' \
  -d '{"enabled": false}'

# Enable UCM again.
curl -s -X POST http://127.0.0.1:8000/v1/ucm/runtime_mode \
  -H 'Content-Type: application/json' \
  -d '{"enabled": true}'
```

`{"mode": "enabled"}` / `{"mode": "disabled"}` (and aliases such as `on`/`off`) are equivalent to `{"enabled": true}` / `{"enabled": false}`. Supplying both is allowed only when they agree.

`POST` writes the control file atomically and waits for the scheduler to acknowledge the requested mode:

- `wait` is an optional query parameter in seconds; the default is `5`. Use `?wait=0` to return immediately after writing.
- **200** with `"applied": true` means every live scheduler now reports the requested mode. The response also includes `previous_mode` and `changed`.
- **202** with `"applied": false` and `"pending": true` means the file was written but no acknowledgement arrived within the wait window. The mode usually applies within the next poll interval (default 1 s). Query the GET endpoint to confirm; a long scheduler step can take longer.
- **400** means the JSON body is invalid. **404** means no UCM runtime target was found. **409** means the mode is pinned, the connector is unsupported, or multiple engines need an explicit `engine_id`.
- **500** means the control file could not be written.

When several UCM engines run on one host, or the API server cannot derive the engine id from `kv_transfer_config`, select one explicitly:

```bash
curl -s 'http://127.0.0.1:8000/v1/ucm/runtime_mode?engine_id=engine-0'
curl -s -X POST 'http://127.0.0.1:8000/v1/ucm/runtime_mode?engine_id=engine-0' \
  -H 'Content-Type: application/json' -d '{"enabled": false}'
```

Data-parallel replicas that share an `engine_id` with an `_dpN` suffix use one control file; the query reports each live scheduler pid.

## Behavior and switching semantics

The switch is read at the scheduler's UCM lookup decision point (`get_num_new_matched_tokens`):

- **`disabled`**: UCM's external lookup is skipped and the request is answered as a full external miss. vLLM recomputes locally; no UCM load or dump is planned. Stale scheduler-side plans for that request (for example from an earlier preemption) are discarded.
- **`enabled`**: Normal UCM behavior — external lookup, load and dump planning resume for new decisions.
- **In-flight work is preserved**: a load/dump already planned before the switch is still executed from connector metadata by the workers. Only decisions made after the scheduler observes the switch use the new mode.
- **Requests served while disabled are not backfilled**: enabling UCM again only affects subsequent scheduling decisions.
- **No cache-clear**: the switch does not flush external storage or disconnect stores. Use the existing storage operations separately if you need to purge data.
- **Convergence**: schedulers poll the control file at `runtime_control_poll_interval_s` (default 1 s). With multiple DP schedulers, the effective `enabled` value can be `null` briefly while they converge; `pending` is `true` during that window.

## Configuration

Runtime control settings are optional and live at the root of the UCM launch config (the YAML file referenced by `kv_connector_extra_config.UCM_CONFIG_FILE`, or inline `kv_connector_extra_config`). If you do not need to change the defaults, omit the whole section:

```yaml
runtime_mode: "enabled"              # enabled | disabled; startup fallback when no valid control file exists
runtime_control_enabled: true        # false pins runtime_mode and disables the HTTP switch
runtime_control_poll_interval_s: 1.0
# runtime_control_file: /shared/ucm_runtime.json
#   Omit this option to use the default per-engine temp file.
#   An explicit empty string ("") disables polling.
```

| Option | Default | Meaning |
| --- | --- | --- |
| `runtime_mode` | `enabled` | Startup fallback mode (not the current mode). Used only when the control file is missing or invalid at engine start. An existing valid control file takes precedence. |
| `runtime_control_enabled` | `true` | Set to `false` to pin the mode to `runtime_mode`; GET reports `controllable: false`, POST returns 409. |
| `runtime_control_file` | per-engine temp file | Explicit control-file path. An empty string disables polling (same effect as `runtime_control_enabled: false`). Precedence: this option > `UCM_RUNTIME_CONTROL_FILE` environment variable > `<system temp>/ucm_runtime_control_<engine_id>.json`. |
| `runtime_control_poll_interval_s` | `1.0` | Scheduler-side polling interval in seconds. Negative or invalid (non-finite) values fall back to `1.0`. `0` is accepted and polls on every scheduler callback; use it only for tests/tight polling, not production. |

`UCM_RUNTIME_CONTROL_FILE` is a process-wide fallback used only when the launch config does not set `runtime_control_file`. Setting it in a shared environment makes all engines on that host use the same file.

### How startup fallback, deletion and polling work

- `runtime_mode` is **not** the current state. At engine start, the scheduler controller first applies an existing, valid control file. Only when that file is absent (or invalid) does it start in `runtime_mode` (default `enabled`).
- If the control file is **deleted while the engine is running**, the controller keeps the last observed mode; it does **not** revert to `runtime_mode` and does not clear caches. Recreating the file with a valid mode is picked up on the next poll tick. After a restart with no control file, the engine starts in `runtime_mode` again.
- `runtime_control_poll_interval_s` exists because the API server and engine-core scheduler are separate processes; polling a shared file is the portable way to propagate the switch without adding an RPC channel or port. A larger value lowers the frequency of file checks but delays switch convergence (a `POST` with `wait` shorter than the interval may return `202 pending`). A smaller value makes switches converge faster at the cost of more frequent filesystem checks. **`0` means poll on every scheduler callback** — useful for tests, not recommended in production.
- Overhead at the default `1.0 s` is negligible: each relevant scheduler callback performs one monotonic-clock check and returns when not due; at most once per interval the controller calls `stat()` on a local file, and only a changed (mtime, size) signature triggers a JSON read and a status write. Worker processes do not poll at all. One small check on the scheduler hot path is the only inference-path cost; the `wait` query parameter controls how long the HTTP request waits and is independent of polling frequency.

### Control file and status files

The API is a convenience front-end over a small file-based protocol, so you can also inspect it directly:

```bash
CTRL="${TMPDIR:-/tmp}/ucm_runtime_control_engine-0.json"
cat "$CTRL"                         # {"mode": "disabled"}

# Atomic manual write (preferred over echo >)
printf '{"mode": "disabled"}' > "$CTRL.tmp" && mv "$CTRL.tmp" "$CTRL"
```

- The control file accepts JSON `{"mode": "enabled"|"disabled"}`, JSON `{"enabled": true|false}`, or a bare string.
- Invalid or half-written content is ignored; the previous mode is kept and the file is retried on the next poll tick. The bounded `connector_runtime_mode_control_read_errors_total` counter records failures.
- If the file disappears while running, the last observed mode is kept. If the file exists at startup it is applied immediately (before the first poll interval), so a mode set before a restart persists until the file is changed or removed and the engine restarts.
- Each scheduler process writes `<control_file>.status.d/<host>_<pid>.json` with the observed mode, connector name, engine id and liveness heartbeat. Same-host status files from dead processes are ignored immediately; records from another host fall back to heartbeat expiry. These files are internal; use the GET endpoint instead of parsing them.

## Observability

The default UCM metrics config (`ucm/default_metrics_config.py`, `examples/metrics/metrics_configs.yaml`) registers:

| Metric | Type | Meaning |
| --- | --- | --- |
| `connector_runtime_mode` | gauge | Current mode: `0` = enabled, `1` = disabled (latest value across processes). |
| `connector_runtime_mode_bypassed_requests_total` | counter | Requests answered as full external misses because mode was disabled. |
| `connector_runtime_mode_transitions_total` | counter | Observed mode transitions on scheduler controllers. |
| `connector_runtime_mode_control_read_errors_total` | counter | Failed or unparsable control-file reads. |

The scheduler also logs each transition (`UCM runtime mode switched ENABLED -> DISABLED ...`) and warns once per process when a bypass is first used.

## Scope and limitations

- The switch controls UCM's **scheduler-side external cache decision**. It does not alter model compute, vLLM's own HBM prefix cache, Store health checks, or data already in external storage.
- Supported: the `UCMConnector` scheduler gate for its direct, layer-wise, CP, mock, FAWA and hybrid-linear-attention inner connectors. Connectors that bypass this gate (for example `use_lite`, the inference-duration monitor connector, or the PD placeholder) report `supported: false`; the control file is not applied to them.
- Only the binary `enabled` / `disabled` pair is exposed. The evaluation-only `use_lite` trace connector is not an online mode.
- Multiple engines on a host: pass `?engine_id=` when discovery finds more than one live engine or when vLLM generated the engine id internally. An explicit `runtime_control_file` in the launch config is the most deterministic option.
- The control mechanism relies on a shared filesystem path between the API server and the scheduler process. Do not assume it crosses containers or hosts unless that path is mounted in both.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| GET returns 404 | Confirm `ENABLE_UCM_PATCH=1` was set before starting the engine, the engine uses `UCMConnector`, and the control target was not disabled in the launch config. |
| `supported: false` | The selected inner connector does not implement the scheduler gate (see Scope). Try the standard `UCMConnector` direct/layer-wise setup. |
| `enabled: null`, `engine_running: false` | No live scheduler status matches the resolved control path. Check for multiple engines/containers or a mismatched `engine_id`; try `?engine_id=`. |
| POST returns 202 and GET stays `pending: true` | The scheduler has not polled yet: wait at least one `runtime_control_poll_interval_s`, check for a long scheduler step or a wrong/mismatched control-file path. |
| POST returns 409 | Check `controllable` / `supported`; pinned config or multiple engines need a fix. |
| Mode did not change after manual file edit | The control file path must match (use the GET `control_file` field), and the file content must be valid. Check the UCM log for `runtime mode` warnings. |
