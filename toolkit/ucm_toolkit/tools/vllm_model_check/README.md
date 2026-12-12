# vLLM MRV2 Parallel Model-Check

Card-less MRV2 verification harness for testing UCM connector parallel topologies
(`TP`, `PP`, `PCP`, `DCP`, and their combinations) across **both v1 and v2**
connectors without circularly depending on UCM's internal layout logic.
`--connector v2` requires UCM's v2 Connector module in the Python environment.

Use `ucm-toolkit run vllm-model-check --help` after installing the toolkit.
For the source commands below, run from the repository root and set:

```bash
export PYTHONPATH="$PWD/toolkit:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## How it works

1. **MRV2 Meta Build + Native CPU KV Allocation** (`host_runtime.py`, `native_cache.py`, `parallel.py`):
   Launches `TP × PCP × PP` local Gloo processes via `torchrun`, initializes real
   vLLM `TP`/`PP`/`PCP`/`DCP` process groups, builds each PP stage on `meta`,
   and allocates real MRV2 KV tensor views on CPU.
2. **Unified Mock Byte Store** (`mock_store.py`):
   Shared cross-process file-backed byte store with two thin adapters:
   - `--connector v1`: intercepts `UcmConnectorFactoryV1.create_connector` (preserves
     `storage_backends` directory isolation, layerwise shard commit, and ghost slots).
   - `--connector v2`: intercepts `StoreSchedulerClient` / `StoreWorkerClient`.
   Every pointer copy is bounds-checked against registered native KV buffers, and
   cross-rank writes are audited for conflicting or duplicate writes.
3. **Engine-Native Poison + Roundtrip Oracle** (`verifier.py`, `run.py`):
   - **Cold Write**: v1 starts the KV pool poisoned, writes replica-consistent
     bytes to the current Scheduler step's native block-table locations, and
     snapshots the prefix before later steps can reclaim its blocks. Retained
     State checkpoints use the Scheduler's native boundary hand-offs, with
     distinct bytes for running and checkpoint pages when the slots differ.
     The harness drives layer callbacks in model layer order around a simulated
     forward.
   - **Negative Isolation**: mutates token 0 and verifies zero false external hits.
   - **Poison + Hot Reload**: resets local HBM prefix cache, poisons all KV buffers
     with `0xA5`, reloads a shared-prefix request from the mock store, and checks
     every engine-native expected slice (`prefix_cacheable_group_ids`, `block_tables`,
     and native `kv_caches` views) byte-for-byte.
4. **v1 parallel fault checks**: The GLM-5.3 PP2 and DCP2 matrix cases hide a
   committed key after a successful reload and verify that the hit stops before
   it. They also check native guard pages outside the hot request's allocation.
   Direct MLA DCP cases check each Store key's writer against its Scheduler
   shard position and the writer's native DCP rank.

## Parallel and speculative checks

`test_parallel_roundtrip_matrix` runs each of 44 smoke configurations twice,
with and without the model's speculative configuration. Both runs use the
same TP/PP/PCP/DCP, IO mode, P/D handshake and selected fault checks. Ascend
smoke uses DCP1, leaving 38 pairs. CUDA also exercises the six DCP2 pairs.
The smoke configurations scale down the deployment recipes for local checks.
Use the profiles below to exercise the Ascend Prefill recipes.

The last PP stage loads the draft model on meta. In vLLM 0.34 it runs the
target hooks, checks restored target KV, calls `finish_forward()` and collects
the worker output through `post_forward(defer_finalize=True)`. It then runs
the simulated draft hooks, checks restored draft KV and calls `finalize_step()`.
Other stages and ordinary runs finalize in `post_forward()`. A step with no
scheduled tokens uses `no_forward()`. The checks cover Prefill layout, hook
order and KV bytes. Token sampling, proposal acceptance and State rollback
remain outside this simulation.

## Ascend Prefill profiles

Set `UCM_MODEL_CHECK_PLATFORM=ascend` and select an
`UCM_MODEL_CHECK_ASCEND_PROFILE`. The `a3` (default) and `950dt` profiles
take one Prefill DP replica from the basic model tutorials in
`vllm-ascend/docs/source/tutorials/models/`. They use the KV Cache Pool recipes,
with ordinary PD Prefill for Qwen3.8-27B. All cases use DCP1. The GLM-5.3 A3
1M-context deployment with DCP16 is a separate recipe.

| Model | A3 TP × PP × PCP | 950DT TP × PP × PCP | Draft method | Draft tokens A3 / 950DT |
| --- | --- | --- | --- | --- |
| GLM-5.3 | 1 × 2 × 4 | 1 × 2 × 8 | MTP | 1 / 1 |
| GLM-5.3-Flash | 1 × 1 × 16 | 1 × 1 × 8 | MTP | 3 / 5 |
| MiniMax-M3 | 4 × 4 × 1 | 4 × 1 × 1 | EAGLE3 | 3 / 3 |
| MiniMax-M3.1-Flash | 4 × 4 × 1 | 4 × 2 × 1 | DSpark | 7 / 7 |
| DeepSeek-V4-Flash | 1 × 1 × 8 | 1 × 1 × 4 | DSpark | 5 / 5 |
| DeepSeek-V4.1-Flash | 1 × 1 × 4 | 1 × 1 × 1 | DSpark | 5 / 5 |
| Kimi-K3 | 4 × 4 × 1 | 4 × 4 × 1 | DSpark | 7 / 7 |
| Qwen3.8-27B | 2 × 1 × 1 | 1 × 1 × 1 | MTP | 3 / 3 |
| Qwen3.8-Flash-Next | 2 × 2 × 1 | 2 × 1 × 1 | MTP | 3 / 3 |

The profiles preserve Prefill `kv_producer`, stage partitions, KV dtype and
speculative model configuration where specified, including ReplaySSM on 950DT
GLM-5.3-Flash. To keep every case within 16 local processes, A3 GLM-5.3 scales
PCP from 16 to 4 and Kimi-K3 (A3 and 950DT) scales TP and
`draft_tensor_parallel_size` to 4. Both MiniMax models exercise whole-block IO. On 950DT
MiniMax-M3.1-Flash uses FP8 target KV and BF16 draft KV. The runner uses local Gloo
ranks, CPU tensors, a mock P/D handshake connector and UCM's mock byte store.
It checks one Prefill replica's native layout and external-cache roundtrip.
It leaves Decode, multi-host communication, NPU forward execution, and
AscendStoreConnector-specific behavior outside this run.

The runner applies Ascend platform and worker patches, plus the default UCM
patches. Rank 0 logs the alignment hook and its resolved KV and Mamba block
sizes before spec collection. When aligned splitting is active, it logs the
actual scheduler method's file, KV role and UCM patch marker. The cold oracle
accepts scheduler-inserted Mamba/KDA stops and still requires the shared-prefix
checkpoint used for the byte-for-byte reload. The input block size follows
the recipe when explicit.

The `smoke` profile defaults to the A2 runtime. Speculative settings come
from the vLLM-Ascend 0.34 model tutorials on Ascend and `vllm/recipes/models/`
on CUDA. A missing external draft in `manifest.json` skips only cases that
need it. The `a3` and `950dt` profiles default to
A3 and A5 respectively. `UCM_MODEL_CHECK_ASCEND_SOC` selects the simulated
runtime SoC and must match the installed Ascend software stack and
`TRITON_ASCEND_ARCH`. Check the rank count before launch. All cases stay within
16 local processes.

### 1. Provision metadata (no weights)

```bash
export UCM_V2_MODEL_ROOT=/home/qyh/ucm-a2-quant-models
python -m ucm_toolkit.tools.vllm_model_check.fetch_models \
  --out "$UCM_V2_MODEL_ROOT"
```

This fetches the existing A2/A3 metadata set and writes `<out>/manifest.json`.
Use `--models` with the following extra aliases for each Prefill profile. Reuse
the same output directory to add them to the existing manifest.

```bash
# External drafts for smoke and A3, plus the A3 V4.1 model
python -m ucm_toolkit.tools.vllm_model_check.fetch_models --out "$UCM_V2_MODEL_ROOT" \
  --models deepseek-v4.1-flash-w4a8 minimax-m3-eagle3-gqa kimi-k3-dspark-mla

# Aliases for 950DT
python -m ucm_toolkit.tools.vllm_model_check.fetch_models --out "$UCM_V2_MODEL_ROOT" \
  --models glm-5.3-950dt glm-5.3-flash-950dt minimax-m3-950dt minimax-m3-eagle3-gqa \
  deepseek-v4-flash-950dt deepseek-v4.1-flash-950dt kimi-k3-950dt kimi-k3-dspark-950dt \
  minimax-m3.1-flash-950dt qwen3.8-27b-950dt qwen3.8-flash-next-950dt
```

### 2. Run checks

```bash
export TRITON_ASCEND_ARCH=Ascend910B3

# Single custom parallel check (v1, PP2 x TP2 x PCP2)
python -m ucm_toolkit.tools.vllm_model_check.run \
  --connector v1 \
  --platform ascend-sim --ascend-soc A2 \
  --quantization ascend --kv-cache-dtype int8 --indexer-kv-dtype int8 \
  --trust-remote-code \
  --model /home/qyh/ucm-a2-quant-models/ascend/glm-5.3 \
  --tp 2 --pp 2 --pcp 2 \
  --block-size 128 \
  --tokens 4096 --max-num-batched-tokens 2048

# Run the Connector v1 reduced matrix on an A2 stack.
export UCM_V2_MODEL_ROOT=/home/qyh/ucm-a2-quant-models
export UCM_MODEL_CHECK_PLATFORM=ascend
export UCM_MODEL_CHECK_CONNECTOR=v1
export UCM_MODEL_CHECK_ASCEND_PROFILE=smoke
python -m pytest -vs toolkit/tests/test_parallel_model_check.py

# Run both modes of the GLM PP2 case, or only speculative PCP2 variants.
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -k glm53-pp2-tp2
python -m pytest -vs toolkit/tests/test_parallel_model_check.py -m speculative -k pcp2
```

On the corresponding A3 or 950DT stack, select `a3` or `950dt`, set
`TRITON_ASCEND_ARCH` for that stack, and add `-k test_ascend_prefill_model_check`
to the pytest command. Each profile sizes its prompt and chunk budget from
the runtime's cache alignment (`--auto-align-chunks 4`).

The Ascend Connector v1 Kimi-K3 PCP2 smoke cases share the last replay
boundary (`--prefix-at-replay-boundary`). A 3072-token prompt with a native
384-token block shares 2688 tokens, which is the checkpoint retained by the
scheduler's default sparse policy. These cases keep the same cold-prefill
budget and verify the loaded KV and state byte-for-byte.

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
