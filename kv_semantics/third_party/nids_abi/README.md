# Vendored NIDS KV C ABI

This directory is a vendored copy of the C ABI exported by `librdma.so`. Only the NIDS client
backend consumes it (`BUILD_KV_CLIENT_NIDS`, default ON); it is a private dependency of
`libkv_client` and is never installed or re-exported through `kv_semantics/include/`.

## Contents

| File | Purpose |
| --- | --- |
| `nids_kv_abi.h` | POD-only C ABI, resolved by `KvClientNidsImpl` through `dlopen`/`dlsym` |
| `rdma_export.h` | `RDMA_API` visibility macro pulled in by the ABI header |
| `NIDS_KV_ABI.md` | Contract document for the ABI (lifecycle, IO mapping, statuses) |

## Provenance

- **Owner**: the NIDS / `librdma` delivery, not this repository. ABI changes must come from there;
  do not invent new symbols or rename fields here.
- **Contract version**: `NID_KV_ABI_VERSION` in `nids_kv_abi.h` (currently `1`). The client checks it
  at load time and rejects a mismatch.
- **Upstream layout**: the ABI is published as `include/kv/nids_kv_abi.h`; this copy is flattened
  next to its contract document.
- **Delivered with**: 1205 version of op.

## Local modifications

Anything not listed below must match the delivery byte for byte.

1. `rdma_export.h`: `#if defined(RDMA_SHARED BUILD)` is not valid preprocessor syntax (a two-token
   macro name) and fails to compile with GCC. It is corrected to
   `#if defined(RDMA_SHARED_BUILD)`. Report it upstream and drop this change once the delivery is
   fixed; until then prefer keeping it as `patches/*.patch` if the team wants `diff -r` against
   upstream to stay empty.

## Updating

1. Replace the three files with the new delivery.
2. Re-apply the modification above (or apply the recorded patch).
3. Do not bump versions by hand: `NID_KV_ABI_VERSION` is owned upstream. If the delivery adds a
   symbol without bumping it, treat that symbol as optional in
   `kv_semantics/src/client/nids/nids_library.cc` and log the capability gap at `Init`, exactly like
   `nids_kv_check` today.
4. Re-run the local checks: `.tools/check-compile.ps1` and the `kv.test` NIDS suite on Linux, then
   build the `UCM` tree with `BUILD_UCM_ASU=ON`.

## Known issues to report upstream

- `nids_kv_check` was added without bumping `NID_KV_ABI_VERSION`, so a client cannot tell an old
  library from a new one and has to treat the probe as optional. Any client that relies on
  non-blocking completion polling then stalls silently against an older library.
- `nids_kv_get_batch_integrity` (the strong-consistency read) is exported by the library but absent
  from the shipped header and added without bumping `NID_KV_ABI_VERSION`. The client resolves it as
  optional through `decltype(&::nids_kv_get_batch)` (never declaring it in `nids_kv_abi.h`), and
  `LoadAsyncWithConsistence` returns UNSUPPORTED — never downgrading to a plain `nids_kv_get_batch`
  — when it is missing. Its new entry status `5` ("value block not integrity") is also absent from
  the header's `nids_kv_wait` comment.
- `NIDS_KV_ABI.md` says "位置 `task_id` 视为已完成" in the completion-check section; the intended
  contract (and the header comment) is that an **unknown** task id is reported as completed.
- The ABI has no way to query the maximum number of IOs per call, so the client can only guard with
  its own limit (`nids.max_io_count`, default 4096). A field in `NidsKvInitConfig::reserved` or a
  query function would let the two sides agree.

## Formatting

`.clang-format` in this directory sets `DisableFormat: true`: the files must stay readable against
the upstream copy, so the CI linter and local tooling leave them untouched.
