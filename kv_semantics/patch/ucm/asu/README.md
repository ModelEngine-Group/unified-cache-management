<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# UCM ASU HLA Patches

These patches use the raw Git diff format used in `kv_semantics/patch` and are
applied with `git apply`. They adapt the two commits from `br_HlaForAsu` to the
baseline below and exclude the PP extension in `br_HlaPP`.

## Baseline and Application Order

UCM baseline commit: `3d99dbda991a969b5cced92dc2d02b54e27b63b7`.
The source commits identify the original implementation before adaptation.

| Patch | Source commit | Contents |
| --- | --- | --- |
| `ucm-asu-compact.patch` | `e30683b8a2f7287a51bf7af9a2cea720eec4bd6d` | Non-layerwise dual Stores, per-layer KDA entries, worker format handshake, and fixes |
| `ucm-asu-layerwise.patch` | `37d6f66fb311575a85450e8c4df12fa27715b65b` | Layerwise support on top of the first patch |

The patches contain implementation code only. Files under `test/` and `docs/`
remain on the development branch; patch usage is documented here.
Required error diagnostics are retained, while routine diagnostic logs are removed.
Apply only the first patch for non-layerwise operation. Layerwise operation
requires applying the first patch followed by the second.
Do not apply these patches over the original implementation.

## Application

Run the following commands from the target UCM repository root. The paths assume
the patches are stored in the same directory within that repository. Adjust them
if the patch files are stored elsewhere.

```bash
git apply --check kv_semantics/patch/ucm/asu/ucm-asu-compact.patch
git apply kv_semantics/patch/ucm/asu/ucm-asu-compact.patch

# Optional: enable layerwise support after applying the first patch.
git apply --check kv_semantics/patch/ucm/asu/ucm-asu-layerwise.patch
git apply kv_semantics/patch/ucm/asu/ucm-asu-layerwise.patch
```

For other baselines, run `--check` and resolve version differences before applying.
Do not continue after a failed check.
Use `git apply -R` to remove a patch. To remove both, reverse the application order:

```bash
git apply -R kv_semantics/patch/ucm/asu/ucm-asu-layerwise.patch
git apply -R kv_semantics/patch/ucm/asu/ucm-asu-compact.patch
```

## Configuration

Enable the first patch with:

```yaml
hla_asu_compact: true
use_layerwise: false
```

After applying both patches, enable layerwise operation with:

```yaml
hla_asu_compact: true
use_layerwise: true
hybrid_linear_attention_layerwise: true
```

Set the following inside `ucm_connector_config` for the single `UcmPipelineStore`:

```yaml
store_pipeline: ASU
kv_ns_ids:
  attention: "101"
  state: "102"
```

Use exactly the case-sensitive keys `attention` and `state` with distinct,
nonempty string values. Both Stores receive the same dictionary. ASU selects
the namespace by the final `_attention` or `_state` suffix of each Store's
`unique_id`. The Stores register their buffers separately and share one live
KvClient per process (#1939). The first successful initialization determines
client settings, including `asu_client_id` and `asu_fake_backend_path`.

Replace the legacy integer list `[101, 102]` on all readers and writers together.
KvClient hashes namespace strings with XXH32, seed 5381. The example above
selects physical ID `1384650386` for Attention and `2006585211` for KDA.
Check for physical ID collisions, provision the resulting IDs and plan for a
cold cache after migration. The upstream hash metadata also includes KV cache
dtype information (#1883), which changes the keys used by older deployments.

Create each real ASU namespace with the fixed value size required by the selected
mode. Do not reuse a namespace sized for the old unified page layout.
Layerwise Attention entries are also smaller than non-layerwise entries;
use a namespace with the matching value size when switching modes.

## Layout and Supported Configurations

| Mode | Attention entry | KDA entry |
| --- | --- | --- |
| Non-layerwise | All actual pages in one Attention group, including MLA/indexer; value size is the sum of each layer's `page_size_bytes` | State components for one layer; value size is their actual byte count, excluding trailing unified-page padding |
| Layerwise | MLA and indexer for the same model layer form one entry; value size is the sum of the two page sizes | Still one entry per layer, with the same value size |

Attention pages retain their internal scales and padding. HBM addressing uses
actual strides. KDA layers must have identical shapes and dtypes, and layerwise
Attention entries must have identical segment formats.
The previously tested TP8 configuration used layerwise value sizes of 681984 bytes
for Attention and 573440 bytes for KDA. These are reference values only; recheck
them after changing TP, dtype, MTP, or model configuration.

These patches support GLM-5.3-Flash with one Attention group and homogeneous KDA
layers in align mode. Configuration must use inline parameters;
`asu_config_path` is unsupported. PP/PCP/DCP, independent draft cache groups,
lite/monitor modes, and transfer segments not aligned to 512 bytes are unsupported.
Embedded MTP is supported only when it satisfies the same layout constraints
and requires separate device validation.
The default HLA behavior and StoreV1 interface remain unchanged; enable this
implementation explicitly with `hla_asu_compact: true`.

## Lookup, Restore, and Error Diagnostics

The scheduler creates its Stores after the worker handshake and uses the actual
worker format. This prevents differences between Ascend scheduler and worker
Attention specs from producing different lookup and save keys.
Lookup checks the contiguous Attention prefix first, then all KDA layer entries
at the same LCM boundary. If an entry is missing, it searches earlier boundaries
for a complete checkpoint. When native HLA enables partial prefix hits (#1916),
both modes also probe sub-block boundaries after the full hit. A boundary is
usable only when every Attention and KDA entry at that boundary is present
and passes rank consistency checks.
Rank consistency retains the parent connector's failed-entry handling. Keys
include group, format fingerprint, and layer information, with TP rank isolation.
When loading the same checkpoint into multiple physical slots, destinations are
matched by key and address row rather than request order.

Layerwise mapping uses the worker's actual `layer_name_to_id`. Loads reuse the
native HLA depth-2 prefetch/wait hooks, with MLA/indexer sharing one task.
The checkpoint hook after MLA completion submits entries for its window; an
earlier indexer hook does not submit the combined entry.
`wait_for_save` submits remaining tail entries, waits for all tasks, reports save
results, and releases events. It sends neither null padding columns nor Posix
shard commits.

Both Stores use the configured `asu_fake_backend_path` unchanged. Namespace IDs
separate the Stores and the following key domains separate the two modes.

| Mode | Key domain |
| --- | --- |
| Non-layerwise | `UCM_ASU_COMPACT_V1` |
| Layerwise | `UCM_ASU_LAYERWISE_V1` |

Both pipelines participate in worker health reporting and scheduler lookup
bypass (#1926). For multi-group Direct loads, `kv_load_failure_policy: recompute`
requires vLLM request-level `failed_recving` support (#1943). Layerwise loads
require `kv_load_failure_policy: fail`.

Normal operation emits no additional per-entry diagnostic logs. Error logs
include rank/device, operation, Store type, task ID, first wire key, group/block
or request/layer details, and a stack trace.
If submission partially fails, already submitted child tasks are drained.
Timeouts follow the underlying IO result without additional polling of timed-out tasks.

## Validation

Use the same prompt and fixed `temperature=0`, `top_p=1`, `seed`, and `max_tokens`.
Run a cold request, an HBM cache hit, and an external restore after resetting HBM,
serially. Check the hit count for the individual request and compare generated outputs.
Short requests or requests without a persistable boundary may not issue IO.
The two modes save checkpoints at different times, so their block hit counts
need not be identical. File existence or successful IO alone does not establish
data correctness. Integrity under concurrent processes or interrupted writes
still depends on the real ASU backend's per-entry atomicity contract.
CPU tests from the original development branch require the namespace migration
above. They are not packaged in these patches and do not replace NPU/ASU
device validation.
