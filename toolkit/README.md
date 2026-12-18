# UCM Toolkit

Command-line utilities for environment checks, metrics, network monitoring,
storage benchmarks, KV cache inspection and device transfer benchmarks.

```sh
pip install ucm-toolkit
ucm-toolkit list
ucm-toolkit run precheck --help
```

The same-version UCM meta package also supports `uc-manager[toolkit]` and
combined backend extras such as `uc-manager[cu130,toolkit]`.

The package includes dev-sandbox sources. Compile them for your local SDK with
`ucm-toolkit build dev-sandbox`; compilation does not run during pip installation.
Network monitoring requires Linux and ethtool. Storage bandwidth benchmarks
require an installed UCM native backend and numpy. The basic CLI does not install
a CUDA or Ascend backend automatically.

`sglang-model-check` checks SGLang model structure and UCM host-cache storage
compatibility without starting a service or loading checkpoint weights.
Use `--mode inspect` for structure checks or `--mode roundtrip` for storage IO.
See the [sglang-model-check README](ucm_toolkit/tools/sglang_model_check/README.md)
for usage and validation scope.

`vllm-model-check` checks MRV2 parallel KV layout and UCM cache roundtrips
through vLLM 0.34.0 EngineCore using local model metadata. Fixed Ascend
and CUDA deployments use the native v1 UcmPipelineStore. Set
`UCM_MODEL_CHECK_KV_DEVICE=cpu` with a `simu` build for card-less native
transfers. The mock Store is reserved for lifetime and fault checks. See the
[vllm-model-check README](ucm_toolkit/tools/vllm_model_check/README.md)
for setup and matrix commands.

## KV cache inspection

`kv-cache-check` uses the versioned JSON exported by a serving Connector to
scan completed Posix KV blocks. It runs with Toolkit and NumPy alone.

In an environment that already has NumPy, run this from the repository root:

```sh
pip install ./toolkit
ucm-toolkit doctor kv-cache-check
ucm-toolkit run kv-cache-check --help
ucm-toolkit run kv-cache-check --metadata "$KV_META_JSON" --jobs 4 "$KV_BACKEND"
```

In a clean environment, run `python -m pip install ./toolkit numpy` from the
repository root. Toolkit leaves NumPy installation to the user.

Set `KV_BACKEND` to the backend directory and `KV_META_JSON` to the matching
file in its `.ucm_kv_metadata/` directory. For Connector setup, single-block
examples and exit codes, see the [KV cache check guide](ucm_toolkit/tools/kv_cache_check/README.md).
