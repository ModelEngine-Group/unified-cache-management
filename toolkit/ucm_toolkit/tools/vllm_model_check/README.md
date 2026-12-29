# vLLM MRV2 Parallel Model-Check

Run vLLM 0.34.0 EngineCore with the UCM connector and local model metadata.
The fixed deployment matrix uses the native v1 UcmPipelineStore with CPU,
NPU or CUDA KV tensors. Select one KV device per run. All three paths use
the same parallel and speculative settings for the chosen model.

| Run | KV device | UCM build | Store |
| --- | --- | --- | --- |
| Ascend hardware | `npu` | Matching Ascend runtime | Cache or Cache\|Posix |
| CUDA hardware | `cuda` | `cuda` | Cache or Cache\|Posix |
| CPU KV with an Ascend or CUDA layout | `cpu` | `simu` | Cache or Cache\|Posix |

Use `ucm-toolkit run vllm-model-check --help` after installing the toolkit.
For the source commands below, run from the repository root and set:

```bash
export PYTHONPATH="$PWD/toolkit:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## Architecture

The runner separates stable validation behavior from version-specific engine
integration:

- `core/` owns the neutral request/report contracts, three-phase orchestration,
  workload planning and byte verifier. It does not import vLLM, vLLM-Ascend or
  UCM implementations.
- `ports/engine.py`, `ports/connector.py` and `ports/platform.py` define the
  session, Connector runtime and platform lifecycle contracts used by the
  versioned implementation.
- `adapters/vllm/v034/` owns the vLLM 0.34 EngineCore driver, MRV2 Worker,
  executor and native KV allocation. Its `models/` directory owns metadata-only
  model construction, model-specific build hooks and KV specification geometry.
- `connectors/` and `platforms/` select concrete implementations behind those
  contracts without importing them eagerly.
- `registry.py` lazily selects an explicitly supported engine adapter and
  rejects unknown adapter names. The v0.34 adapter also checks the installed
  vLLM and vLLM-Ascend versions before creating EngineCore.

The serialized `ModelCheckConfig` carries `schema_version`; Workers reject an
incompatible launch payload before building the engine.

The top-level `case.py` is the engine-neutral CLI entry. Engine
implementations live only in the versioned paths above; the package root does
not keep duplicate compatibility modules.

## How it works

1. `adapters/vllm/v034/driver.py` submits requests to EngineCore. Its Scheduler
   owns block allocation, prefix lookup, transfer plans and completion. The
   scheduler-side observer saves native block tables and State boundaries as
   neutral request spans before vLLM clears them. These values travel with the
   step for independent byte checks.
2. `adapters/vllm/v034/executor.py` supplies a KV budget for the synthetic
   workload. vLLM's MultiprocExecutor starts one Worker per rank, sends steps
   over its message queues, and aggregates Worker replies. EngineCore handles
   the PP batch queue. `adapters/vllm/common/groups.py` uses Gloo for TP, PP, PCP
   and DCP groups on all platforms. The harness sends no model activations and
   uses neither HCCL nor NCCL.
3. `adapters/vllm/v034/worker.py` builds each PP stage on meta and allocates
   MRV2 KV views via `native_cache.py`. It simulates the layer writes and calls
   the real KV connector hooks. `connectors/ucm_v1.py` checks the Store class,
   pipeline and device index on each rank. NPU and CUDA runs also check event
   synchronization.
4. `core/oracle.py` snapshots the cold prefix, including the State checkpoint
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

## Deployment cases

Every deployment is one case of an `example/*.yaml` spec, one spec per
platform profile. Read its parallel sizes, EP flag, PP partition, layout, KV
options and optional `speculative_config` together. An omitted
`speculative_config` runs only the target.

| Spec | Status |
| --- | --- |
| `ascend-a2.yaml` | Verified gate baseline; the PR gate runs it. |
| `ascend-a3.yaml`, `ascend-950dt.yaml`, `cuda-9.0.yaml`, `cuda-10.0.yaml`, `cuda-10.3.yaml` | Template: every `repo` is `TODO`, and none of them was re-verified on the current code. |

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
`vllm/recipes/models/`. The case ids use the model names declared in the spec. The DeepSeek entries use `single_node_tp` and Kimi-K3 uses
`multi_node_tp_pp`. Optional speculative examples outside the selected
command stay disabled.

| Capability | Selected examples |
| --- | --- |
| 9.0 (H200) | GLM-5.3 TP8 MTP5, GLM-5.3-Flash TP4 MTP5, MiniMax-M3 TP8 and TP8+EP, MiniMax-M3.1-Flash TP8, DeepSeek-V4-Flash TP8 DSpark7, DeepSeek-V4.1-Flash TP4, Qwen3.8-Flash-Next TP8+EP MTP3 |
| 10.0 (B200 / GB200) | GLM-5.3 TP8 MTP5, GLM-5.3-Flash TP4 MTP5, MiniMax-M3-NVFP4 TP8 EAGLE3/3, MiniMax-M3.1-Flash TP4 DSpark7, Kimi-K3 TP4 PP2 |
| 10.3 (GB300) | Qwen3.8-27B-FP8 TP4, Qwen3.8-Flash-Next TP4+EP MTP3 |

## Provision metadata (no weights)

```bash
export MODEL_ROOT=/home/qyh/ucm-a2-quant-models
python -m ucm_toolkit.tools.vllm_model_check.fetch_models \
  --cases toolkit/ucm_toolkit/tools/vllm_model_check/example/ascend-a2.yaml \
  --out "$MODEL_ROOT"
```

`fetch_models` reads the spec: every case's `model` (and its `draft`) names the
ModelScope repository to download, so adding a model is a YAML edit and never a
code change. It writes `<out>/<platform>/<name>/` and merges
`<out>/manifest.json`; reuse the same output directory to add another spec's
models. A model whose `repo` is `TODO` fails the fetch with a clear error.

Each `manifest.json` entry uses `<platform>/<model_id>` as its key and stores a
`files_sha256` mapping, including `config.json`. A model or draft missing from the
manifest skips the affected case. Missing files and checksum mismatches fail it.

## Run the deployment matrix

Install UCM with native Cache and Posix support for the target platform.
For hardware runs make one accelerator visible per local rank (`TP × PP × PCP`).
On Ascend, set `TRITON_ASCEND_ARCH` for the installed vLLM-Ascend build.

The tool reads its cases from a YAML spec. `toolkit/ucm_toolkit/tools/vllm_model_check/example/` ships one
spec per platform profile: `ascend-a2.yaml`, `ascend-a3.yaml`,
`ascend-950dt.yaml`, `cuda-9.0.yaml`, `cuda-10.0.yaml` and `cuda-10.3.yaml`.
It always uses the native Store and Connector v1.
`--kv-device cpu` keeps the same cases with KV on the host.

```bash
python -m ucm_toolkit.tools.vllm_model_check \
  --cases toolkit/ucm_toolkit/tools/vllm_model_check/example/ascend-a2.yaml \
  --model-root /path/to/models
```

Add `-k <substring>` to run a subset and `--junitxml <path>` to write a
JUnit report. The same entry is available as
`ucm-toolkit run vllm-model-check --cases ...`.

A spec sets `tokens` and `max_num_batched_tokens` itself; the defaults are
32783 (`32K + 15`, capped to `max_position_embeddings - 16`) and 8192.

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
python -m ucm_toolkit.tools.vllm_model_check \
  --cases toolkit/ucm_toolkit/tools/vllm_model_check/example/ascend-a2.yaml \
  --model-root /path/to/models --kv-device cpu -k a2-qwen3.8-27b
```

For the CLI, add `--kv-device cpu` to the `--cases` / `--model-root` invocation above.
The runner simulates the target platform for model discovery, allocates KV
on the host and uses a CPU device adapter. The native Cache queues transfer
bytes using `SimuStream` and host memcpy. This covers Store IO and restored
bytes. Hardware streams, device events and DMA require a separate device run.

### CPU KV limits

A CPU KV run keeps the host's real SoC: an A2 host cannot simulate the A3 or
950DT profiles, and the runner refuses the mismatch. MoE models with expert
parallelism still run on CPU KV: while the model is built on meta, the
token dispatcher asks its process group for an NPU backend and an HCCL comm
name, and the runner answers those lookups from the host Gloo group with
feature-detected stubs (`_HostGroupProxy`, `_HostBackendStub`). No MoE forward
ever runs, so the placeholder comm names are never used. When a vllm-ascend
layout exposes neither the dispatcher's `ep_group` property nor
`get_mc2_group`, the stub is skipped and rank 0 prints
`[rank 0] Note: MoE host stub skipped: ...`, which can fail the case.

### Native Store settings

The default pipeline is `Cache` for PP1 and `Cache|Posix` for PP>1, where the Scheduler queries
other stages through shared Posix storage. Set `store_pipeline: Cache|Posix` in the
case spec to include Posix on PP1. `storage_backends` in
`ucm_connectors[].ucm_connector_config` picks the storage root: the shipped
specs use `/var/tmp/ucm-model-check`, and a case that leaves it out gets a
per-run temporary directory (set `TMPDIR` to choose a filesystem with
enough space). A configured root is shared by every run on the host, so each
run gets its own subdirectory under it.
`cache_rank_capacity_gb` in the same block sets the Cache budget per rank: a
case that leaves it out gets UCM's own per-device default
(`cache_buffer_capacity_gb` is deprecated and ignored). Cache2 rejects a budget
that cannot hold its minimum shard count, and the run then fails with that
message: raise `cache_rank_capacity_gb` in the case. When the spec leaves
`posix_capacity_gb` out, the Posix stage is sized at least 10240 GiB so Cache2's
GC check passes; a run only dumps a few GiB. Enable event
sync for hardware KV. Each run's subdirectory keeps a cold start cold; a
reused path would serve one run's blocks to the next.

For CPU KV with a native Store, the runner allows 60 seconds for worker
shutdown so large Cache mappings can be released. Set
`VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` to override this default.

Check each rank's device and pipeline log and the final `verified_bytes`.

### Phase timeouts

A phase fails only when the request stops making progress for
`--phase-stall-seconds` (default 300), so a slow real card is not mistaken for
a hang. `--phase-timeout` (default 0) adds an optional total budget per phase;
0 disables it. The drain loop after a phase uses the same stall window.

For a run with UCM runtime patches disabled, set `ENABLE_UCM_PATCH=0` in the
environment. The tool defaults it to `1` and hands it to every case process
and its workers.


## CLI flags

`python -m ucm_toolkit.tools.vllm_model_check`, also reachable as
`ucm-toolkit run vllm-model-check`:

| Flag | Purpose |
| --- | --- |
| `--cases <yaml>` | Run every case of a YAML spec, one process per case |
| `--model-root <dir>` | Required: provisioned model metadata root |
| `--kv-device <cpu/npu/cuda>` | KV device for the run; defaults to the platform device |
| `--concurrency <n>` | Run at most this many cases at once (default 4) |
| `--only <id>` | Run exactly this case id |
| `--phase-stall-seconds <s>` | Fail a phase after this long without progress (default 300) |
| `--phase-timeout <s>` | Optional total budget per phase; 0 disables it (default 0) |
| `--junitxml <path>` | Write a JUnit report |
| `--log-dir <dir>` | Directory for the per-case logs (default `model-check-logs`) |

There are no per-case flags: every case attribute lives in the spec.

Cases run concurrently, at most `--concurrency` at a time; `--concurrency 1`
runs them one after another. Every case writes its own log to
`<log-dir>/<case-id>.log` and mirrors it to stdout with a `[case-id]` prefix,
and a failed case prints the tail of its log. Cards are shared rather than
partitioned, so on a host whose cards are already busy lower
`--concurrency` to stay inside the free HBM.

## Environment variables

The tool itself reads none: everything it needs comes from the flags above
and the spec. These two belong to the stack it runs on.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TRITON_ASCEND_ARCH` / `SOC_VERSION` | - | The installed vLLM-Ascend arch; the runner declares it for the simulated platform |
| `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` | `60` | vLLM worker shutdown grace for large Cache mappings |

## YAML case spec

Pass `--cases <yaml>` to run a spec. Unknown keys and wrong types are
rejected, so a typo cannot silently fall back to a default. The top level
declares the platform; every case names its `model` and every other parameter
belongs to the subsystem that owns it: `vllm`, `ucm` or `model_check`.

```yaml
platform: ascend
profile: a2
ascend_soc: A2
cases:
  - model:
      name: glm-5.3
      repo: Eco-Tech/GLM-5.3-w8a8c8
    vllm:
      tp: 2
      pp: 4
      quantization: ascend
      kv_cache_dtype: int8
      indexer_kv_dtype: int8
      speculative_config:
        method: deepseek_mtp
        num_speculative_tokens: 1
        enforce_eager: true
      enable_expert_parallel: true
      pp_partition: "20,20,20,18"
    ucm:
      ucm_connectors:
        - ucm_connector_name: UcmPipelineStore
          ucm_connector_config:
            store_pipeline: "Cache|Posix"
            storage_backends: "/var/tmp/ucm-model-check"
            cache_rank_capacity_gb: 16
            posix_capacity_gb: 40960
            posix_io_engine: psync
            posix_data_trans_concurrency: 128
      use_layerwise: false
```

- `model`: `name`, `repo`, optional `revision` (default `master`) and optional
  `draft` (`name` + `repo`). `name` is the alias used for
  `<model-root>/<platform>/<name>` and the case id; `repo` is the ModelScope
  repository (`org/name` or a full model page URL) that `fetch_models` downloads.
  `draft` declares the external draft model a case's `speculative_config` needs: the
  run resolves it and fills `speculative_config.model`, so a spec must not set
  that key itself
- `vllm`: `tp`, `pp`, `pcp`, `dcp`, `cp_kv_cache_interleave_size`, `block_size`,
  `kv_mib`, `max_num_batched_tokens`, `dtype`, `quantization`, `kv_cache_dtype`,
  `indexer_kv_dtype`, `use_prefill_query_quantization`, `language_model_only`,
  `disable_hybrid_kv_cache_manager`, `mamba_ssm_cache_dtype`, `mamba_cache_mode`,
  `use_replayssm`, `speculative_config`, `trust_remote_code`,
  `enable_expert_parallel`, `pp_partition`, `kv_layout`, `ssm_layout`
- `ucm`: UCM's own `kv_connector_extra_config`, hierarchy included. `connector`
  and `ucm_config` pick what the run builds;
  everything else (`ucm_connectors`, `use_layerwise`, `enable_event_sync`,
  `load_tokens_threshold`, ...) is passed through untouched. The run fills in
  only what the spec leaves out: `store_pipeline` and `posix_capacity_gb`; a
  configured `storage_backends` gets a per-run subdirectory
- `model_check`: `tokens` and `prefix_percent` shape the synthetic workload.
  `tokens` is the hot request's prompt length (default 32783, `32K + 15`, capped
  to `max_position_embeddings - 16`; it also sets `max_model_len = tokens + 16`).
  `prefix_percent` is the share of that prompt the cold request covers (default
  75): the cold request stops at `tokens * prefix_percent / 100` and the hot request
  appends its own suffix, so the expected hit is the cold request's reusable
  boundary. Set them per case when a model needs another length or ratio; the
  KV device comes from `--kv-device`, not from the spec.

A case also takes `variant`, appended to its id. `--kv-device` and
`--model-root` apply on top of the spec.
