# Troubleshooting

Start with the stage that failed. Read its logs, then check the relevant configuration and dependencies.

| Symptom | Start here |
| --- | --- |
| Installation or initialization fails | Installation and configuration issues below |
| Service works but cache is not reused | [External-cache verification](../user-guide/observability/verify-cache.md) |
| Storage operations are blocked | [Storage health](../user-guide/observability/health-metrics.md) |
| Only an error code is available | [Error code reference](error-codes.md) |

## Common Issues

### Installation & Build Issues

#### `PLATFORM` environment variable not set

**Log message**:
```
WARNING: PLATFORM environment variable is not set!
Please set PLATFORM to one of: cuda, ascend, ascend-a3, musa, maca
```

**Cause**: The `PLATFORM` env var is required for building UCM. Without it, the build defaults to `simu` (simulation mode) which is only for CI testing.

**Solution**:
```bash
export PLATFORM=cuda       # For CUDA
export PLATFORM=ascend     # For Ascend A2
export PLATFORM=ascend-a3  # For Ascend A3
pip install -v -e . --no-build-isolation
```

#### Build fails with CMake errors

**Cause**: Missing build dependencies (`cmake`, `gcc`, or CUDA toolkit not in path).

**Solution**:
1. Ensure `cmake >= 3.18` is installed: `cmake --version`
2. Ensure the CUDA toolkit is installed and `nvcc` is accessible: `nvcc --version`
3. For Ascend, ensure the CANN toolkit is properly installed

#### `pip install` fails with wheel build errors

**Cause**: Building C++ extensions requires a proper compiler environment. On some systems, `--no-build-isolation` may fail if the build toolchain is not set up.

**Solution**: Select a published runtime image or a Wheel with its backend extra from [Installation](../user-guide/quick_start/index.md).

---

### Configuration Issues

#### Error Code -50000 (InvalidParam)

**Typical log**:
```
invalid param ... InvalidParam(...)
```

**Common causes**:
- YAML configuration file has syntax errors
- Required parameter is missing
- Parameter value type is wrong (e.g. string where integer is expected)

**Solution**:
1. Check YAML syntax: validate with `python -c "import yaml; yaml.safe_load(open('your_config.yaml'))"`
2. Verify parameter names match the [Pipeline Store](../developer-guide/cache-configuration/pipeline.md) documentation
3. Ensure `storage_backends` path is a valid string, not empty

#### `UCM_CONFIG_FILE` not found

**Log message**:
```
UCM config file not found: <path>
```

**Cause**: The config file path in `kv_connector_extra_config` is incorrect or the file does not exist.

**Solution**: Verify the file path exists and is accessible from the container or process. In Docker, ensure the file is mounted or copied into the container.

#### Unsupported connector type

**Log message**:
```
Unsupported connector type: <name>
```

**Cause**: The `ucm_connector_name` in the config is not a registered connector.

**Solution**: Use the supported connector name: `UcmPipelineStore`.

#### Unknown store pipeline

**Log message**:
```
unknown store pipeline: <name>
```

**Cause**: The `store_pipeline` value is not registered in the PipelineStore registry.

**Solution**: Use a registered pipeline such as `"Cache|Posix"`, `"Cache|Ds3fs"`, `"Cache|Compress|Posix"`, etc. See `ucm/store/pipeline/connector.py` for all registered pipelines.

---

### Runtime Issues

#### Error Code -50001 (OutOfMemory)

**Common causes**:
- The computed Cache2 capacity exceeds available host memory.
- Multiple DP instances on the same node each allocate their own CacheStore buffer
- MLA models require more shared memory

**Solution**:
1. Check system memory: `free -h`
2. Check shared memory: `df -h /dev/shm`
3. Adjust `cache_rank_capacity_gb` based on the local worker count and available host memory.
4. Count each local worker once per connector. KV and EC have separate budgets.

#### Cache2 host memory registration failed

For `memfd host register failed`, check the device, segment rank, size and runtime status code.
A worker registers both its own segment (`local`) and other workers' segments (`peer`) in the same domain.
Try lowering `cache_rank_capacity_gb` for the affected connector and restart.
If registration still fails, check the device runtime logs for the reported status code.

#### Error Code -50002 (OsApiError)

**Common causes**:
- The `storage_backends` directory does not exist
- Permission denied on the storage directory
- Disk I/O error or filesystem issue

**Solution**:
1. Verify the path exists: `ls <storage_backends_path>`
2. Check write permissions: `touch <storage_backends_path>/test_file && rm <storage_backends_path>/test_file`
3. For NFS mounts, verify the mount is healthy: `mount | grep <path>`
4. Check system logs: `dmesg | tail` or `journalctl -xe`

#### Error Code -50009 (NoSpace)

**Common causes**:
- Disk space is full at the `storage_backends` path
- `posix_capacity_gb` is set larger than actual disk capacity
- GC is not enabled or not aggressive enough

**Solution**:
1. Check disk space: `df -h <storage_backends_path>`
2. Set `posix_capacity_gb` to the maximum filesystem capacity available to UCM, in GiB. For remote storage, use a filesystem dedicated to UCM KV cache and enter its full usable capacity.
3. Check the GC threshold. With a positive capacity and default settings, GC starts when estimated KV cache usage reaches 70% of the configured capacity.

#### Error Code -50010 (Timeout)

**Common causes**:
- Network or storage bandwidth is abnormal (e.g. NFS mount degraded)
- System load is too high (CPU, I/O saturation)
- `timeout_ms` is set too low for the workload

**Solution**:
1. Inspect storage latency, I/O errors, and UCM task timings. If a benchmark is needed, use a dedicated test directory and an approved storage workload.
2. Check system load: `top` or `htop`
3. Check network: `ping` and `iperf` for NFS over network
4. Set `timeout_ms` inside `ucm_connector_config` if a measured operation needs a larger timeout (default 30000 ms); a YAML-root key does not configure Store I/O.
5. For NFS, check the client/server logs and mount options against the storage deployment requirements before changing cache or consistency settings.

---

### vLLM Integration Issues

#### Prefix Caching not working (no cache hits)

**Log message**:
```
request_id: xxx, total_blocks_num: N, hit hbm: 0, hit external: 0
```

**Cause**: A first request has no reusable external blocks. Later requests require successful writes, matching token prefixes/model identity, enough full blocks, and the same cache geometry.

**Solution**:
1. Verify the `UCM_CONFIG_FILE` path and effective Store configuration in the startup log.
2. Check completed writes and replay an identical multi-block prompt after restarting the engine while preserving storage. See the [external-cache check](../user-guide/quick_start/index.md#vllm-verify-the-service-and-external-cache).
3. Inspect UCM hit tokens and load activity separately from native HBM cache hits; native prefix caching and external UCM reuse are distinct paths.

#### `Unsupported device platform for UCMDirectConnector`

**Cause**: The current platform is neither CUDA nor Ascend NPU.

**Solution**: This error describes the selected vLLM direct-connector path. Match the connector and engine to the actual device; it is not a statement that every UCM component supports only these two platforms. Check the [Support Matrix](../user-guide/support-matrix/index.md) and the selected build.

#### KV dump/load errors

**Typical logs**:
```
dump kv cache failed. <error>
wait for dump kv cache failed. <error>
submit dump task failed. <error>
```

**Cause**: Store backend (Posix/NFS) encountered I/O errors during KV cache transfer.

**Solution**:
1. Check storage backend health (disk space, permissions, network)
2. Set `UC_LOGGER_LEVEL=debug` for detailed transfer logs:
   ```
   [UC][D] Cache task(...) dispatching.
   [UC][D] Posix task(...) dispatching.
   ```
3. Check if the error code matches one from the [error code reference](error-codes.md)

#### Runtime mode switch returns 404, 409 or 503, or disabling has no effect

1. **404** — `/v1/ucm/runtime_mode` was not mounted. Confirm `ENABLE_UCM_PATCH=1` and a supported vLLM API-server layout (vLLM <= 0.27 or >= 0.30); check the API-server log for `Failed to install UCM runtime mode HTTP API`.
2. **409 / `supported: false`** — the selected inner connector does not support the switch (`use_lite`, inference duration monitor, or the `UCMPDConnector` placeholder). Use a supported `UCMConnector` path (direct, layer-wise, CP/PCP/DCP, mock, FAWA, HLA). See [Runtime mode control](../user-guide/observability/runtime-mode.md).
3. **503** — the engine client or EngineCore utility RPC is unavailable, failed, or timed out after 10 s. Confirm EngineCore is alive and check the API-server log.
4. **`mode: "disabled"` but UCM work is still visible** — disabling only bypasses new `get_num_new_matched_tokens()` lookups. In-flight load/dump, dumps of requests admitted before the switch, and configured Store health probes and GC continue. Verify with new requests; for hybrid/external-LB DP, call the same endpoint on every API server and check each `engines[].dp_rank`. The top-level `mode` is `null` when EngineCores disagree.
5. **Mode returns to `enabled` after restart** — expected: the state is in memory only; `runtime_mode` supplies the startup state. Send `POST {"enabled": false}` again after restart.

#### File descriptor exhaustion {#open-file-limit}

If the Posix Store logs `Failed(24) to do open on block(...)` or `Too many open files`, Linux error `24` (`EMFILE`) indicates that the failing process reached its soft limit for open file descriptors.

For Docker deployments, add `--ulimit nofile=1048576:1048576` to `docker run` on each node. On the Linux host running Docker, use either method below to check that `fs.nr_open` is at least `1048576`. See [Quickstart for vLLM (CUDA)](../user-guide/quick_start/index.md#vllm).

```bash
# Read the ceiling into a variable and print it
nofile_max=$(cat /proc/sys/fs/nr_open)
printf '%s\n' "$nofile_max"

# Or query the value directly
sysctl -n fs.nr_open
```

If the current value is below `1048576`, an administrator can run the following command on the host to raise it temporarily.

```bash
sudo sysctl -w fs.nr_open=1048576
```

On a host that uses systemd, save `fs.nr_open = 1048576` in `/etc/sysctl.d/99-ucm-nofile.conf` to keep the setting after a reboot.

Recreate the container with the updated `docker run` command. Inside the container, check the soft and hard limits in the `Max open files` row of `/proc/<PID>/limits` for the service process. If the workload needs more file descriptors, you can set a higher `--ulimit` value up to the host’s `fs.nr_open` ceiling.

---

### Log Debugging

To view detailed UCM transfer logs, set the environment variable:

```bash
export UC_LOGGER_LEVEL=debug
```

This produces per-task logs with task IDs, operation types, data sizes, and timing:

```
[UC][D] Cache task({task_id},{operation},{subtask_number},{size}) dispatching. [PID,TID]
[UC][D] Cache task({task_id},{operation},{subtask_number},{size}) finished, cost {time}ms. [PID,TID]
[UC][D] Posix task({task_id},{operation},{subtask_number},{size}) dispatching. [PID,TID]
[UC][D] Posix task({task_id},{operation},{subtask_number},{size}) finished, cost {time}ms. [PID,TID]
```

| Field | Meaning |
|-------|---------|
| `task_id` | Unique identifier for the store task |
| `operation` | Cache Store: `DUMP` (Device→Host) or `LOAD` (Host→Device); Posix Store: `Cache2Backend` (dump to storage) or `Backend2Cache` (load from storage) |
| `subtask_number` | Number of subtasks in this operation |
| `size` | Total data size transferred in bytes |
| `cost` | Execution time in ms |

To customize the log directory:

```bash
export UCM_LOG_PATH=my_log_dir
```

By default, logs are placed under the `log` directory relative to where the vLLM service was started.
