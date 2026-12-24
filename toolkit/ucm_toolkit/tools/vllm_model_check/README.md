# vLLM MRV2 Parallel Model-Check

Run vLLM 0.34.0 EngineCore with the UCM connector and local model metadata.
The fixed deployment matrix uses the native v1 UcmPipelineStore with CPU,
NPU or CUDA KV tensors. Select one KV device per run. All three paths use
the same parallel and speculative settings for the chosen model.

| Run | KV device | UCM build | Store |
| --- | --- | --- | --- |
| Ascend hardware | `npu` | Matching Ascend runtime | Cache or Cache\|Posix |
| CUDA hardware | `cuda` | `cuda` | Cache or Cache\|Posix |
| Card-less Ascend or CUDA layout | `cpu` | `simu` | Cache or Cache\|Posix |
| CPU fault injection and lifetime checks | `cpu` | Matching software stack | File-backed mock Store |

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
   `parallel.py` uses Gloo for TP, PP, PCP and DCP groups on all platforms.
   The harness sends no model activations and uses neither HCCL nor NCCL.
3. `worker.py` builds each PP stage on meta and allocates MRV2 KV views via
   `native_cache.py`. It simulates the layer writes and calls the real KV
   connector hooks. Every native run checks the Store class, pipeline and
   device index on each rank. NPU and CUDA runs also check event synchronization.
4. `verifier.py` snapshots the cold prefix, including the State checkpoint
   handed off by the Scheduler. Changing token 0 must produce zero external
   hits. For the hot request the harness clears local prefix reuse, fills KV
   with `0xA5` and checks the exact external hit length.
5. Before a hot forward, the worker plans the required slices from the native
   block tables. It keeps each layer's original window even when vLLM merges
   full and sliding-window layers into one group. Full attention checks the
   entire hit. Sliding attention permits evicted blocks outside its live tail.
   Missing, repeated or invalid required attention blocks fail the run.
6. Each `wait_for_layer_load()` must return with that layer's KV ready for
   attention. The worker compares the bytes immediately, then checks coverage
   and reads the slices again at the end of the target or draft forward to
   catch later overwrites. The reported slice and byte counts include each
   planned slice once.

Run the CPU verifier regressions with PyTorch, NumPy and pytest. They use
small synthetic block tables and require no vLLM installation or model files.

```bash
python -m pytest -q toolkit/tests/test_vllm_model_check_verifier.py
```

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
caching. All cases use a single UCMConnector with `kv_role=kv_both` to save
and reload KV. The platform recipes supply the model and parallel settings.
These checks exclude cross-replica EP, multi-host transport and device inference.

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
| GLM5.3-Flash.md §5.4 | 2×2×2 MTP3 | 1×1×8 MTP3 | 1×1×8 MTP5 |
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
| 9.0 (H200) | GLM-5.3 TP8 MTP5, GLM-5.3-Flash TP4 MTP5, MiniMax-M3 TP8 and TP8+EP, MiniMax-M3.1-Flash TP8, DeepSeek-V4-Flash TP8 DSpark7, DeepSeek-V4.1-Flash TP4, Qwen3.8-Flash-Next TP8+EP MTP3 |
| 10.0 (B200 / GB200) | GLM-5.3 TP8 MTP5, GLM-5.3-Flash TP4 MTP5, MiniMax-M3-NVFP4 TP8 EAGLE3/3, MiniMax-M3.1-Flash TP4 DSpark7, Kimi-K3 TP4 PP2 |
| 10.3 (GB300) | Qwen3.8-27B-FP8 TP4, Qwen3.8-Flash-Next TP4+EP MTP3 |

## Provision metadata (no weights)

```bash
export UCM_V2_MODEL_ROOT=/home/qyh/ucm-a2-quant-models
python -m ucm_toolkit.tools.vllm_model_check.fetch_models \
  --out "$UCM_V2_MODEL_ROOT"
```

This fetches A2/A3 target metadata and writes `<out>/manifest.json`.
Use `--models` with the following extra aliases for each Ascend profile. Reuse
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

## Run the deployment matrix

Install UCM with native Cache and Posix support for the target platform.
For hardware runs make one accelerator visible per local rank (`TP × PP × PCP`).
On Ascend, set `TRITON_ASCEND_ARCH` for the installed vLLM-Ascend build. Ascend profiles
`a2`, `a3` (default) and `950dt` select A2, A3 and A5 respectively.
The legacy `smoke` name selects A2. If set, `UCM_MODEL_CHECK_ASCEND_SOC`
must agree with the profile. CUDA defaults to capability `9.0`.
For CUDA hardware the selected capability must match every participating GPU.
`UCM_MODEL_CHECK_KV_DEVICE` defaults to `npu` on Ascend and `cuda` on CUDA.
Set it to `cpu` to keep the same platform profile without accelerator cards.
The matrix always passes `--store native` and requires Connector v1:
`UCM_MODEL_CHECK_CONNECTOR` must stay `v1`, and any other value fails the
matrix.

```bash
# A2 Qwen3.8-27B uses two NPUs and MTP3.
export UCM_MODEL_CHECK_PLATFORM=ascend
export UCM_MODEL_CHECK_ASCEND_PROFILE=a2
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -k a2-qwen3.8-27b
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -m speculative

# On a CUDA stack
export UCM_MODEL_CHECK_PLATFORM=cuda
export UCM_MODEL_CHECK_CUDA_CAPABILITY=10.0
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -k minimax
```

The defaults are 32783 tokens (`32K + 15`, capped to `max_position_embeddings - 16`)
and an 8192-token batch budget. Override them with `UCM_MODEL_CHECK_TOKENS` and
`UCM_MODEL_CHECK_BATCH_TOKENS`.

### CPU KV with the native Store

Use a UCM build compiled with `RUNTIME_ENVIRONMENT=simu` (for example,
`PLATFORM=simu` when building this checkout with setup.py). Changing an
environment variable at launch cannot switch the installed native runtime.
The runner checks the build metadata before starting EngineCore. Older wheels
without this metadata emit a warning. Check the installed build in that case.

For the A2 profile, provision the same model metadata and Ascend software
stack used for layout discovery, including torch-npu and vLLM-Ascend. For a
CUDA profile use a CUDA build of PyTorch and vLLM. No accelerator is required
for this run.

```bash
UCM_MODEL_CHECK_PLATFORM=ascend UCM_MODEL_CHECK_ASCEND_PROFILE=a2 \
UCM_MODEL_CHECK_KV_DEVICE=cpu \
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -k a2-qwen3.8-27b
```

For the CLI, use `--platform ascend --ascend-soc A2 --kv-device cpu --store native`
or `--platform cuda --cuda-capability 9.0 --kv-device cpu --store native`.
The runner simulates the target platform for model discovery, allocates KV
on the host and uses a CPU device adapter. The native Cache queues transfer
bytes using `SimuStream` and host memcpy. This covers Store IO and restored
bytes. Hardware streams, device events and DMA require a separate device run.

### Card-less limits

A card-less run keeps the host's real SoC: an A2 host cannot simulate the A3 or
950DT profiles, and the runner refuses the mismatch. MoE models with expert
parallelism still run without cards: while the model is built on meta, the
token dispatcher asks its process group for an NPU backend and an HCCL comm
name, and the runner answers those lookups from the host Gloo group with
feature-detected stubs (`_HostGroupProxy`, `_HostBackendStub`). No MoE forward
ever runs, so the placeholder comm names are never used. When a vllm-ascend
layout exposes neither the dispatcher's `ep_group` property nor
`get_mc2_group`, the stub is skipped and rank 0 prints
`[rank 0] Note: MoE host stub skipped: ...`, which can fail the case.

### Native Store settings

The default pipeline is `Cache` for PP1 and `Cache|Posix` for PP>1, where the Scheduler queries
other stages through shared Posix storage. Set
`UCM_MODEL_CHECK_STORE_PIPELINE='Cache|Posix'` or pass
`--store-pipeline 'Cache|Posix'` to include Posix on PP1. The generated config
uses a per-run temporary directory and a Cache budget raised automatically to the minimum Cache2 accepts for the model's shard size (2048 slots; override with `UCM_MODEL_CHECK_CACHE_MIN_SLOTS`)
(160 GiB per node in this checkout). Set `TMPDIR` to choose a filesystem with
enough space. To change the budget, set `cache_rank_capacity_gb` in a custom
`--ucm-config` with the same supported pipelines (`cache_buffer_capacity_gb` is deprecated and ignored). Each store must still fit
its minimum shard count after the budget is split across stages. Enable event
sync for hardware KV. Use isolated storage for a cold start.

For CPU KV with a native Store, the runner allows 60 seconds for worker
shutdown so large Cache mappings can be released. Set
`VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` to override this default.

Check each rank's device and pipeline log and the final `verified_bytes`.

### Phase timeouts

A phase fails only when the request stops making progress for
`UCM_MODEL_CHECK_PHASE_STALL_SECONDS` (default 300 seconds), so a slow real
card is not mistaken for a hang. `UCM_MODEL_CHECK_PHASE_TIMEOUT` (default 0)
adds an optional total budget per phase; 0 disables it. The drain loop after a
phase uses the same stall window.

### CPU lifetime and fault diagnostics

The fixed cases never load the mock Store. To run one diagnostic, use
`--platform ascend-sim --ascend-soc A2` or
`--platform cuda-sim --cuda-capability 9.0` with a matching software stack.
Use `--store mock` with at least one diagnostic flag below. For compatibility,
CPU commands with a diagnostic flag and no explicit Store still select the
mock Store. Use `--store native` for native load guards or startup checks.
The mock Store and injected faults live in [diagnostics/](diagnostics/).

| Flag | What it checks |
| --- | --- |
| `--dump-delay-polls 64` | Source blocks survive abort until Dump completes |
| `--load-delay-polls 4` | Pending Load destinations stay reserved during another prefill |
| `--partial-miss pp-stage` | A missing stage truncates the hit (PP>1, DCP1) |
| `--partial-miss dcp-shard` | A missing shard truncates the hit (DCP>1, PP1) |
| `--verify-load-guards` | Pages outside the Load remain poisoned |
| `--audit-writes` | Pointer ranges, missing shards, conflicting or duplicate writes |
| `--expect-reject REGEX` | Startup fails for the expected reason |

For example, run an async Load diagnostic with local A2 metadata.

```bash
python -m ucm_toolkit.tools.vllm_model_check.run \
  --platform ascend-sim --ascend-soc A2 --connector v1 --store mock \
  --model "$UCM_V2_MODEL_ROOT/ascend/qwen3.8-27b" --trust-remote-code \
  --tp 2 --quantization ascend --dtype bfloat16 \
  --no-use-layerwise --load-delay-polls 4
```

Alternatively, pass these runner arguments through `UCM_MODEL_CHECK_ARGS`
and select `-k test_custom_parallel_model_check`. Mock runs audit writes
automatically after cold prefill. The v2 adapter requires an external v2
Connector installation and supports write audits and startup rejection.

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
