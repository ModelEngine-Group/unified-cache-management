# Early prefetch on Connector V2

This extension targets upstream `develop` at `74475e58`. It adds early prefetch, HRRN ordering and layerwise consumption through a separate connector entry point. The V2 constructor selects its scheduler and worker classes once. The stock module always selects the original implementations. Only the early adapter overrides that selection. Use a fresh V2 cache namespace.

## Configuration

Use `ucm.integration.vllm.v2.early_adapter` with connector class `UCMConnector` on all scheduler and worker processes. The upstream `ucm.integration.vllm.v2.ucm_connector` entry point runs stock V2. Keep the default vLLM scheduler for ordinary early prefetch.

Start with [ucm.yaml](ucm.yaml). Its small capacities are for local checks. Choose a new storage directory accessible to all workers, and size the tiers for the model. Use YAML booleans. The following settings apply to the early adapter.

| `use_prefetch` | `enable_early_prefetch` | Behavior |
| --- | --- | --- |
| False | Either | Upstream demand reads, no speculative prefetch |
| True (default) | False (default) | Upstream V2 prefetch on a demand probe |
| True | True | Early HRRN rounds and protected resident windows |

`use_layerwise` controls HBM load granularity independently. For full-attention layerwise loads, early submits the first layer for the batch and advances after each layer completes. Missing callbacks are drained before acknowledging the parent job. Bulk loads use the upstream load path and wait before forward. The early worker submits each prefetch grant separately to preserve its original completion ID. Other restore policies retain upstream worker order. In every mode HBM demand loads are issued only for scheduled work. A speculative SSD fill can still span steps. Native asynchronous offload and dump completion are unchanged.

### Launch

```sh
vllm serve "$MODEL" \
  --kv-transfer-config '{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.v2.early_adapter","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"UCM_CONFIG_FILE":"examples/early_prefetch_v2/ucm.yaml"}}'
```

To return to stock V2, select the stock module, remove `enable_early_prefetch` and set the Store pipeline to `Cache|Posix`. Choose `use_prefetch` explicitly. For a complete rollback, stop the service and select the previous checkout and its matching runtime, configuration and cache namespace.

Use V2's `cache_prefetch_window_ratio` and `cache_load_exclusive_buffer_number` to control headroom. V1 broker and layout settings have no mapping here. Prefetch requires a lower tier and a positive native prefetch budget.

### Optional READY scheduling

For a synchronous FCFS engine, add the following flags to the launch command
above. Enable early prefetch, prefetch and layerwise loading in the YAML.
Use full attention, complete block hits and the `fail` policy. This mode
requires fixed decoder prompts and does not support speculative decoding or
pipeline parallelism.

V2 forces bulk loads on CUDA and on block-first layouts. These configurations
support ordinary early prefetch with the default scheduler. Selecting
`EarlyScheduler` on them raises a configuration error because READY requires
layerwise loading.

```sh
--scheduler-cls ucm.integration.vllm.v2.early_scheduler.EarlyScheduler --no-async-scheduling
```

The preparation queue retains the frozen HRRN order when capacity reopens.
The connector bounds reuse to a contiguous prefix and checks whether
protected requests can complete before granting more space. It rechecks
local hits at allocation. An outstanding transfer keeps its own completion
and release obligations even if HBM now covers the request.

New READY requests are inserted using estimated prefill completion steps,
the current token and sequence budgets, and running work. Existing READY
requests retain their relative order. Set `early_ready_max_bypasses` to a
positive integer in the top-level YAML to limit overtakes per request
(default 8). The engine still decides the actual batch. Remove the scheduler
flag to return to ordinary early prefetch.

### Optional HRRN work observation

The default `Cache|Posix` works without an extra library. To use observed lower-tier keys for HRRN scoring, build the optional [Store plugin](#optional-lookup-observer) and set `store_pipeline: "Cache|LookupObserver|Posix"`. The observer forwards the same lower-tier lookup and exposes its result to the calling thread. It does not issue an additional read. Install the plugin on all processes before selecting this pipeline.

### Scope of protection

The adapter protects published L1 hits with V2 load windows. It uses the observer to identify resident keys within a partially resident prefix, or checks individual keys before pinning when the observer is absent.

Use an isolated Posix directory without an external cleaner. This backend exposes no cooperative lease between lookup and prefetch admission. The adapter creates no file locks. Any future backend lease must pair reader acquisition with removal and release on that backend. Readability after PrepareLoad and coordination with eviction belong to the Store. An L1 pin does not prevent L2 deletion.

## Preparation and HRRN

1. The scheduler records arrivals. At the first demand probe or at metadata construction, it prepares waiting requests, including those outside the current compute budget. All Store negotiation stays on the scheduler thread.
2. Highest response ratio next orders each new round by descending `1 + waiting_time / max(1, work)`. Earlier arrival and request ID break ties. With a valid observer result, work counts matched lower-tier shards still unpublished in L1. Outstanding windows alone earn no credit. Otherwise the estimate uses all offered shards. The admission pass considers the full matched prefix in first-seen order, independently of the work estimate.
3. For full-attention Cache and Posix, each offer is bounded by the remaining joint credit. A slot held by an unpublished demand fill may be visible only to the Store. After an empty or partial grant, early tries the unseen suffix with the credit left after actual grants. Each unique candidate is considered at most once per pass. The Store can still refuse a grant to preserve demand headroom. Previously admitted rounds keep their order while pending jobs allow backfill. Completion triggers a fresh lookup before attempting the remaining prefix. Zero acceptance leaves V2 demand loading available. A possible release reopens the opportunity for up to eight waiting attempts per step, after demand allocation. Refusal alone never starts another model step. Retries retain the original age and recheck the prefix. The demand probe uses the engine's actual HBM hit count.
4. Dispatch follows the frozen order even when the engine supplied an unordered set of scheduled request IDs. Several grants for one request travel together in metadata. Each keeps its own native job, accepted keys and Finish call until all expected ranks report completion. Failed prefetch follows V2 recomputation behavior. Cancellation before dispatch closes the unsubmitted window. After dispatch, completion receipts still own the release.

### Resident prefixes

A waiting request may lose an L1 hit before the engine grants HBM. For a full-attention Cache and Posix pipeline, with or without the observer, early pins published hits independently of pending reads. A partially resident offer revalidates its L1 subset before admission. Newly prefetched slots can be pinned after all expected receipts and publication. A pending shared fill must remain unpinned by this mechanism so its last producer can publish it. Each unique key with an early pin, an active prefetch or an early credit transferred to a demand LOAD consumes one joint credit. The joint budget uses the configured native prefetch ratio and aligned L1 slot count. Direct pins also respect demand headroom. The last holder returns the credit when its window closes. Every request still owns a separate native reference. This is an upper bound on additional holds, not a guarantee that V2 will accept every request.

At demand, a matching dispatch takes over the window. A shorter HBM-adjusted plan opens its own window first. Cancellation before dispatch, preemption and a full local hit return unused holds. If the prefix now requires lower-tier data, early retries through V2 prefetch and defers only on acceptance. Rejection leaves demand loading available. A worker receipt for a prefetch never closes a demand load. A later full HBM hit can bypass an outstanding fill without discarding the remaining rank receipts.

## Validation

Re-run the connector tests before adopting a different engine revision. No vLLM source changes or external runtime patches are required.

Run from this checkout on Linux with a C++17 compiler, Python development headers and CMake. The integration tests use Python 3.12, vLLM 0.34.0, PyTorch 2.14.0, Transformers 5.19.0, NumPy 2.3.5 and pytest 9.2.0. The CPU procedure uses an isolated environment with no accelerator devices. Use the matching UCM runtime for each backend. The simulator receives host pointers and the CUDA build receives device pointers.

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
- `test_early_native.py` exercises the real scheduler and Store, including the optional observer and byte-level verification. With both CPU opt-ins set, the full suite should have no skips.

### CUDA checks

Use a separate source tree, build directory and runtime. Install CUDA builds of
vLLM and PyTorch. Follow the build steps above with `-DRUNTIME_ENVIRONMENT=cuda`
and `CMAKE_CUDA_ARCHITECTURES` set to the device architecture. Build the
optional observer against that same tree. Select one available GPU using
`CUDA_VISIBLE_DEVICES` and run the same pytest command after setting

```bash
unset VLLM_TARGET_DEVICE UCM_V2_SIMU_TEST
export UCM_V2_CUDA_TEST=1
```

CUDA uses bulk loads for both layer-first and block-first layouts. The six
layerwise READY integration cases run in the CPU suite and are skipped on
CUDA. Both backends verify the transferred bytes using the backing tensor.

The functional test does not run model inference or measure performance. Before deployment, verify the target platform's attention callbacks, rank topology, cancellation during real DMA, outputs, TTFT and throughput under a controlled workload.
