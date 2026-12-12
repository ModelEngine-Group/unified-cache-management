# vLLM MRV2 Parallel Model-Check

Run vLLM 0.34.0 EngineCore with the UCM connector and local model metadata.
The same fixed deployments support two ways to check KV transfers.

| KV device | Platform | Connector | Transfer path |
| --- | --- | --- | --- |
| CPU (default) | Ascend or CUDA simulation | v1 or v2 | File-backed mock Store with pointer checks and write audits |
| NPU | Ascend hardware | v1 | Real NPU tensors, device events and UcmPipelineStore |

`--connector v2` requires UCM's v2 Connector module in the Python environment.

Use `ucm-toolkit run vllm-model-check --help` after installing the toolkit.
For the source commands below, run from the repository root and set:

```bash
export PYTHONPATH="$PWD/toolkit:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## How it works

1. `run.py` submits requests to EngineCore. Its Scheduler owns block allocation,
   prefix lookup, transfer plans and completion. The scheduler-side observer
   saves the native block tables and State boundaries before vLLM clears them.
   These values travel with the step for independent byte checks.
2. `executor.py` supplies a KV budget for the synthetic workload. vLLM's
   MultiprocExecutor starts one Worker per rank, sends steps over its message
   queues, and aggregates Worker replies. EngineCore handles the PP batch queue.
   `parallel.py` uses Gloo for TP, PP, PCP and DCP groups in both modes.
   There is no HCCL collective or model activation transfer.
3. `worker.py` builds each PP stage on meta and allocates MRV2 KV views via
   `native_cache.py`. It simulates the layer writes and calls the real KV
   connector hooks. Only CPU runs install the Store adapters in `mock_store.py`.
4. `verifier.py` snapshots the cold prefix, including the State checkpoint
   handed off by the Scheduler. Changing token 0 must produce zero external
   hits. For the hot request the harness clears local prefix reuse, fills KV
   with `0xA5`, checks the exact external hit length, and compares the restored
   native slices byte for byte against the snapshot.

## Deployment cases

Each entry in [test_parallel_model_check.py](../../../tests/test_parallel_model_check.py)
represents one selected deployment command. Read its parallel sizes, EP flag,
PP partition, layout, KV options and optional `speculative_config` together.
An omitted `speculative_config` runs only the target. The `speculative` marker
filters existing entries. It never generates a second run.

Each fixed case models **one DP replica with at most eight local ranks**
(`TP × PP × PCP`). For larger deployments the case keeps PP and the stage
partitions, and reduces TP or PCP to a minimum of 2. Dimensions already at 1
stay at 1. DCP shares TP ranks. The tables show the sizes used by the tests.

The runner enables EP within the replica where requested. It uses local
processes, short aligned prompts, simulated layer writes and prefix
caching. A disaggregated Prefill case uses the producer role and a mock P/D
handshake alongside UCM. Colocated cases use UCM alone. These checks exclude
cross-replica EP, multi-host transport and device inference.

The last PP stage loads the draft model on meta. In vLLM 0.34 it runs the
target hooks, checks restored target KV, calls `finish_forward()` and collects
the worker output through `post_forward(defer_finalize=True)`. It then runs
the simulated draft hooks, checks restored draft KV and calls `finalize_step()`.
Other stages and ordinary runs finalize in `post_forward()`. A step with no
scheduled tokens uses `no_forward()`. The checks cover Prefill layout, hook
order and KV bytes. Token sampling, proposal acceptance and State rollback
remain outside this simulation.

### Ascend

The table maps the fixed cases to the corresponding tutorials in
`vllm-ascend/docs/source/tutorials/models/` for v0.34.0. Each cell shows
**TP × PP × PCP** followed by the draft method and token count. DCP defaults
to 1. The 1M cases use the same short workload as
the other cases. The A2 tutorial set has no MiniMax-M3 deployment.

| Tutorial and section | A2 | A3 | 950DT |
| --- | --- | --- | --- |
| GLM5.2.md §5.1.4 (GLM-5.3) | 2×4×1 MTP1 | 1×2×4 MTP1 | 1×2×4 MTP1 |
| GLM5.2.md §5.2 (GLM-5.3 1M) | — | 4×2×1 DCP4 MTP1 | 1×2×4 MTP1 |
| GLM5.3-Flash.md §5.4 | 1×1×8 MTP3 | 1×1×8 MTP3 | 1×1×8 MTP5 |
| MiniMax-M3.md §5.3.2 | — | 2×4×1 EAGLE3/3 | 4×1×1 EAGLE3/3 |
| MiniMax-M3.1-Flash.md §5.2 (A2), §5.4 | 4×1×1 DSpark7 | 2×4×1 DSpark7 | 4×2×1 DSpark7 |
| DeepSeek-V4-Flash.md §5.3 | 1×1×8 DSpark5 | 1×1×8 DSpark5 | 1×1×4 DSpark5 |
| DeepSeek-V4.1-Flash.md §5.3 | 1×1×4 DSpark5 | 1×1×4 DSpark5 | 1×1×1 DSpark5 |
| Kimi-K3.md §5.1 (A2), §5.4 | 8×1×1 target only | 2×4×1 DSpark7 | 2×4×1 DSpark7 |
| Qwen3.8-27B.md §5.1–5.3 | 2×1×1 MTP3 | 2×1×1 MTP3 | 1×1×1 MTP3 |
| Qwen3.8-Flash-Next.md §5.5 | 4×2×1 MTP3 | 2×2×1 MTP3 | 2×1×1 MTP3 |

Kimi-K3 uses TP2 for both the target and draft on A3 and 950DT. The A3
GLM-5.3 1M case reduces TP and DCP together from 16 to 4.

The runner applies Ascend platform and worker patches, plus the default UCM
patches. Worker 0 logs the alignment hook and resolved KV and Mamba block
sizes before spec collection. For aligned splitting, EngineCore logs the
actual scheduler method's file, KV role and UCM patch marker. The cold oracle
accepts scheduler-inserted Mamba/KDA stops and still requires the shared-prefix
checkpoint used for the byte-for-byte reload. The input block size follows
the recipe when explicit.

### CUDA

Select the CUDA capability matching the chosen v0.34.0 recipe in
`vllm/recipes/models/`. The IDs use the local checkpoint aliases in
`CUDA_CASES`. The DeepSeek entries use `single_node_tp` and Kimi-K3 uses
`multi_node_tp_pp`. Optional speculative examples outside the selected
command stay disabled.

| Capability | Selected examples |
| --- | --- |
| 9.0 (H200) | GLM-5.3 TP8 MTP5, GLM-5.3-Flash PD Prefill TP4 MTP5, MiniMax-M3 TP8 and TP8+EP, MiniMax-M3.1-Flash TP8, DeepSeek-V4-Flash TP8 DSpark7, DeepSeek-V4.1-Flash TP4, Qwen3.8-Flash-Next TP8+EP MTP3 |
| 10.0 (B200 / GB200) | GLM-5.3 TP8 MTP5, GLM-5.3-Flash TP4 MTP5, MiniMax-M3-NVFP4 TP8 EAGLE3/3, MiniMax-M3.1-Flash TP4 DSpark7, Kimi-K3 TP4 PP2 |
| 10.3 (GB300) | Qwen3.8-27B-FP8 TP4, Qwen3.8-Flash-Next TP4+EP MTP3 |

## Provision metadata (no weights)

```bash
export UCM_V2_MODEL_ROOT=/home/qyh/ucm-a2-quant-models
python -m ucm_toolkit.tools.vllm_model_check.fetch_models \
  --out "$UCM_V2_MODEL_ROOT"
```

This fetches A2/A3 target metadata and writes `<out>/manifest.json`.
Use `--models` with the following extra aliases for each Prefill profile. Reuse
the same output directory to add them to the existing manifest.

```bash
# A3 external drafts
python -m ucm_toolkit.tools.vllm_model_check.fetch_models --out "$UCM_V2_MODEL_ROOT" \
  --models minimax-m3-eagle3-gqa kimi-k3-dspark-mla

# Aliases for 950DT
python -m ucm_toolkit.tools.vllm_model_check.fetch_models --out "$UCM_V2_MODEL_ROOT" \
  --models glm-5.3-950dt glm-5.3-flash-950dt minimax-m3-950dt minimax-m3-eagle3-gqa \
  deepseek-v4-flash-950dt deepseek-v4.1-flash-950dt kimi-k3-950dt kimi-k3-dspark-950dt \
  minimax-m3.1-flash-950dt qwen3.8-27b-950dt qwen3.8-flash-next-950dt
```

For CUDA, provision metadata separately under
`$UCM_V2_MODEL_ROOT/cuda/<model_id>/`. Each `manifest.json` entry uses
`<platform>/<model_id>` as its key and stores a `files_sha256` mapping,
including `config.json`. External draft aliases use the same lookup.
A missing alias skips the affected case. Missing files and checksum
mismatches fail it.

## Run checks

Set `TRITON_ASCEND_ARCH` for the installed vLLM-Ascend build. Ascend profiles
`a2`, `a3` (default) and `950dt` select A2, A3 and A5 respectively.
The legacy `smoke` name selects A2. If set, `UCM_MODEL_CHECK_ASCEND_SOC`
must agree with the profile. CUDA defaults to capability `9.0`.

```bash
export UCM_MODEL_CHECK_CONNECTOR=v1
export UCM_MODEL_CHECK_PLATFORM=ascend
export UCM_MODEL_CHECK_ASCEND_PROFILE=a2
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -k a2-kimi-k3
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -m speculative

# On a CUDA stack
export UCM_MODEL_CHECK_PLATFORM=cuda
export UCM_MODEL_CHECK_CUDA_CAPABILITY=10.0
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -k minimax
```

The defaults are 4096 tokens, a 2048-token batch budget and four aligned
chunks. Override them with `UCM_MODEL_CHECK_TOKENS`,
`UCM_MODEL_CHECK_BATCH_TOKENS` and `UCM_MODEL_CHECK_AUTO_ALIGN_CHUNKS`.

### Real NPU copies

Use an Ascend build of vLLM, torch-npu and UCM with the native Cache and
Posix stores installed. Make one NPU visible per local rank (`TP × PP × PCP`).
For example, the A2 Qwen3.8-27B case uses two NPUs and MTP3.

```bash
UCM_MODEL_CHECK_CONNECTOR=v1 UCM_MODEL_CHECK_PLATFORM=ascend \
UCM_MODEL_CHECK_ASCEND_PROFILE=a2 UCM_MODEL_CHECK_KV_DEVICE=npu \
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -k a2-qwen3.8-27b
```

The runner selects `--platform ascend --kv-device npu`. The default pipeline
is `Cache` for PP1 and `Cache|Posix` for PP>1, where the Scheduler queries
other stages through shared Posix storage. Set
`UCM_MODEL_CHECK_STORE_PIPELINE='Cache|Posix'` or pass
`--store-pipeline 'Cache|Posix'` to include Posix on PP1. The generated config
sets `cache_buffer_capacity_gb=16` and uses a per-run temporary directory.
Set `TMPDIR` to choose a filesystem with enough space. A custom
`--ucm-config` must use the same supported pipelines and enable event sync.
Use isolated storage for a cold start.

Check each rank's device and pipeline log and the final `verified_bytes`.
The NPU run checks restored bytes. Pointer bounds, duplicate-write audits,
missing-key injection and artificial IO delays require the CPU mock Store.

### Custom diagnostics

Pass runner arguments through `UCM_MODEL_CHECK_ARGS` and select
`-k test_custom_parallel_model_check`, or invoke
`python -m ucm_toolkit.tools.vllm_model_check.run` directly. Startup rejection
(`--expect-reject`), missing keys (`--partial-miss`) and load guards
(`--verify-load-guards`) remain available for targeted v1 diagnostics.

For an asynchronous v1 Dump path, add `--dump-delay-polls 64` to a GLM-5.3
runner command. The harness requires a pending Dump when it schedules a
second prefill request and checks that the source bytes remain intact until the
Store consumes them. It also resolves the pending source addresses back to
native block IDs and checks that aborting the first request leaves those blocks
referenced and that the second request allocates none of them.

For request-async v1 Load verification, pass `--no-use-layerwise` (or run a
FAWA model, which always loads asynchronously) with `--load-delay-polls 4`. The
harness asserts the hot request stays in `WAITING_FOR_REMOTE_KVS` across steps,
verifies its destination blocks stay referenced and untouched while an
overlapping prefill request executes, and simulates MRV2's align-mode Mamba
state pre-copy (`checkpoint -> running`) on the promotion step before running
the byte-for-byte oracle.

For a run with UCM runtime patches disabled, pass `--no-enable-ucm-patch` to
the runner or set `ENABLE_UCM_PATCH=0` in the environment. The command-line
option takes precedence over the environment variable.
