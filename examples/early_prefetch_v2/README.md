# Early KV prefetch on Connector V2

Use `early_adapter.UCMConnector` with the default vLLM scheduler for early
prefetch. Select `EarlyScheduler` only to reorder ready requests by estimated
time to first token (TTFT). Both modes use `EarlyConnectorScheduler` on the
scheduler process and `EarlyConnectorWorker` on each worker.

## Launch

Choose a fresh cache namespace and set the storage directory and capacities
in [ucm.yaml](ucm.yaml). All workers must be able to access the directory.
Both modes require layerwise full attention, a positive prefetch window
on Cache and Posix, and the `fail` load failure policy.
V2 disables layerwise loading on CUDA and block-first layouts.

### Default vLLM scheduling

```sh
KV_CONFIG='{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.v2.early_adapter","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"UCM_CONFIG_FILE":"examples/early_prefetch_v2/ucm.yaml"}}'
vllm serve "$MODEL" --kv-transfer-config "$KV_CONFIG"
```

vLLM keeps its own waiting queue. A prefix probe resolves misses and usable
resident hits immediately and saves SSD candidates for the current round.
Only `build_connector_meta()` ranks and requests prefetches. It reuses those
candidates and looks up requests vLLM did not probe when the batch was full.
An HBM prefix change invalidates the saved match. Pinning can still require
separate residency checks for individual blocks.

### Optional TTFT scheduling

Use the same `KV_CONFIG` and YAML with the following command. This mode
requires synchronous FCFS, fixed decoder prompts and full prefix hits.
Speculative decoding and pipeline parallelism are unsupported in this mode.

```sh
vllm serve "$MODEL" \
  --scheduler-cls ucm.integration.vllm.v2.early_scheduler.EarlyScheduler \
  --no-async-scheduling \
  --kv-transfer-config "$KV_CONFIG"
```

For stock V2 use the original module `ucm.integration.vllm.v2.ucm_connector`
with the default vLLM scheduler.

## Request lifecycle

1. The connector prepares reusable blocks for waiting requests. It orders new
   IO requests by highest response ratio next (HRRN) and preserves their turns
   across capacity retries. With TTFT scheduling, `EarlyScheduler` drives this
   work before admission and can probe local HBM while waiting.
2. Each prefetch grant retains its own job ID. The worker submits each grant
   separately and reports completion. The connector publishes a usable prefix
   when all required ranks have completed and its blocks are protected.
3. Native vLLM checks readiness through its existing prefix probe. Only
   `EarlyScheduler` chooses an insertion position using running work and token
   and sequence budgets. In that mode, `early_ready_max_bypasses` caps overtakes
   per waiting request. The default is 8.
4. At allocation the connector rechecks the HBM prefix. A gap sends the request
   back for preparation. For an admitted request the worker overlaps the next
   layer's loads with computation and drains outstanding loads before completion.

### Optional HRRN work observation

The default `Cache|Posix` works without an extra library. To use observed lower-tier keys for HRRN scoring, build the optional [Store plugin](#optional-lookup-observer) and set `store_pipeline: "Cache|LookupObserver|Posix"`. The observer forwards the same lower-tier lookup and exposes its result to the calling thread. It does not issue an additional read. Install the plugin on all processes before selecting this pipeline.

## Validation

### Build a matching native runtime

Use a clean work directory outside the repository. The offline build assumes compatible fmt, spdlog, zlib and pybind11 sources in the four corresponding vendor directories of the temporary source copy. The standard CMake dependency resolution can populate those directories instead where network access is available. The source archive contains tracked files at HEAD.

```bash
set -eo pipefail
work=$(mktemp -d)
mkdir -p "$work/source" "$work/tmp"
git archive HEAD | tar -x -C "$work/source"
cd "$work/source"
export TMPDIR="$work/tmp"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
if [ -n "${VENDOR_SOURCES:-}" ]; then
    for name in fmt spdlog zlib pybind11; do
        cp -a "$VENDOR_SOURCES/$name" ucm/shared/vendor/
    done
    download=OFF
else
    download=ON
fi
cmake -S . -B "$work/build" \
  -DUCM_MAJOR_VERSION=2 -DRUNTIME_ENVIRONMENT=simu \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_UNIT_TESTS=OFF \
  -DDOWNLOAD_DEPENDENCE="$download" -DCMAKE_INSTALL_PREFIX="$work/runtime" \
  -DPYTHON_EXECUTABLE="$(command -v python3)" \
  -DPython_EXECUTABLE="$(command -v python3)" \
  -DPython_INCLUDE_DIR="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
  -DPython_ROOT_DIR="$(python3 -c 'import sys; print(sys.prefix)')"
cmake --build "$work/build" --parallel 4
cmake --install "$work/build" --config Release --component ucm
ln -s "$work/runtime/ucm/_libs" ucm/_libs
for f in "$work"/runtime/ucm/shared/{infra,metrics}/*.so; do
    ln -s "$f" "ucm/shared/$(basename "$(dirname "$f")")/"
done
export PYTHONPATH="$work/source:$work/runtime:${PYTHONPATH:-}"
python3 -c 'from ucm._libs import ucm_proxy; print(ucm_proxy.__file__)'
```

The proxy must resolve inside the temporary tree. The links only expose the native build to the matching Python source. No installed vLLM or UCM files are replaced.

### Optional lookup observer

From the temporary source directory above, compile the extension against the same V2 headers and fmt version used by the proxy. The plugin is separate from the upstream CMake targets. For deployment, install the matching shared library next to the proxy on every process. Never copy a simulator runtime into a hardware deployment.

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -fPIC -fvisibility=hidden -shared \
  -fstack-protector-strong -D_FORTIFY_SOURCE=2 -DFMT_HEADER_ONLY \
  -Iucm/common -Iucm/v2/store -Iucm/shared/vendor/fmt/include \
  ucm/integration/vllm/v2/early_observer.cc -Wl,-z,defs,-z,relro,-z,now \
  -o "$work/runtime/ucm/_libs/libucm_store_lookupobserver.so"
export UCM_V2_OBSERVER_TEST=1
```

### Validate

```bash
unset UCM_V2_CUDA_TEST
export UCM_V2_SIMU_TEST=1
python3 -B -m pytest -q --confcutdir=test/suites/Unit/connector/v2 \
  -p no:cacheprovider --override-ini="addopts=" --tb=short \
  --junitxml="$work/v2.xml" test/suites/Unit/connector/v2
```

- `test_early_prefetch.py` covers HRRN, window lifetimes, multi-rank receipts, worker callbacks and connector selection.
- `test_early_ready.py` covers queue insertion, bounded bypass, shared capacity and completion order.
- `test_early_native.py` exercises the real scheduler and Store, including the optional observer and byte-level verification.
