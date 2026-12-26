# TEST.md

Verification recipes for UCM changes. The decision table — which verification a given kind of
change needs — is in [AGENTS.md](../AGENTS.md). The pytest framework itself (fixtures, configuration,
data collection) is documented in [test/README.md](../test/README.md).

## What tests should cover

- A new behavior comes with a matching test; a changed behavior updates the relevant test.
- A bug fix adds a regression test. Where the environment allows, show the result before the fix
  failing and after the fix passing.
- Formatting-only, comment-only and documentation-only changes need no functional test.
- Cover the change itself. Do not add tests unrelated to the change in order to raise coverage;
  the repository currently has no unified coverage gate.

## Native (C++) build and CTest

The C++ unit tests mainly cover `ucm/shared` and `ucm/store`, and can be built against the
simulated runtime:

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_UNIT_TESTS=ON \
  -DRUNTIME_ENVIRONMENT=simu

cmake --build build -j
cd build && ctest -C Debug --output-on-failure
```

To run a single case: `ctest -R <CaseName> -V`. `simu` does not need an accelerator. The full CI
matrix also enables `BUILD_UCM_ASU`. Verification that involves real devices, device copies or
communication belongs in the matching E2E environment.

C++ test layout:

- `ucm/store` tests go in `ucm/store/test/case/<area>/<unit>_test.cc`; `ucm/shared` tests go in
  the corresponding directory under `ucm/shared/test/case/`.
- Fixtures use `class UC<Feature>Test : public ::testing::Test`. Shared resources are initialized
  and released in `SetUpTestSuite` / `TearDownTestSuite`.
- `gtest_discover_tests` registers every `TEST` as its own CTest item, so a single test runs with
  `ctest -R <Fixture>.<Test> -V`.
- `ucm/store` collects test files with a glob, so a new `.cc` requires running the CMake configure
  step again.

## Python tests

### Placement and naming

- Logic that does not depend on an inference engine, a model, a device or a network service goes
  in `test/suites/Unit/`; tests that depend on one go in `test/suites/E2E/`.
- A unit test must not import an inference engine or require a device; if it does, it belongs in
  E2E.
- File names use `test_*.py`, test classes use `Test*`, test functions use `test_*`.

### pytest markers

| Marker | Argument | Purpose |
| --- | --- | --- |
| `stage` | `0`, `1`, `2`, `3` | unit, smoke, regression and release respectively |
| `feature` | feature name, for example `online_inference` | filters by feature |
| `platform` | `gpu`, `npu` | filters by device platform |
| `gpu_mem` | MB | free GPU memory requested by a CUDA test; the framework adds a 30% margin |
| `gpu_count` | count | number of GPUs requested by a CUDA test; sets `CUDA_VISIBLE_DEVICES` |

`conftest.py` currently uses only `stage`, `feature` and `platform` for filtering. `gpu_mem` and
`gpu_count` are resource request markers, not filter conditions.

- `--stage=2+` selects stage 2 and above; `--feature=a,b` accepts several features.
- A test that lacks the marker being filtered on is deselected by pytest directly, with no error
  and no skip entry.
- The cases under `test/suites/Unit/` mostly carry no `stage`/`feature`/`platform` markers yet,
  so `--stage=0` selects almost none of them. Run unit tests by passing the directory or file
  directly.
- If a filtered run reports `0 collected` or exits with code 5, no test actually ran, and the run
  is not evidence of anything passing.
- `gpu_mem` and `gpu_count` apply to CUDA tests only. The CUDA fixture locks an available GPU with
  `flock`, and the test fails when no GPU satisfies the request. On NPU these two markers do no
  resource locking; `--platform=npu` is what selects NPU cases.

### Test quality

- Assertions verify actual behavior, such as return values, persisted data, error codes or
  resource statistics. Verifying only that a mock was called, or that no exception was raised, is
  usually not enough.
- Prefer one behavior per test. Use `pytest.mark.parametrize` for similar scenarios.
- Avoid depending on fixed execution time, test order, or shared state that is not reset.
- Do not work around a failure by adding `skip` / `xfail`, retrying, widening a tolerance or
  deleting an assertion.

### Test result capture

`test/conftest.py` writes test results into `test_case_info` through `@export_vars`. A new result
capture decorator must be the innermost decorator and return the following structure:

- `_name`: the test item name;
- `_data`: a mapping of scalar fields; or
- `_proj`: a list of rows.

## Connector and KV layout verification

### SGLang: `sglang-model-check`

`ucm-toolkit run sglang-model-check` checks model structure and UCM host-cache storage contracts
without starting a service or loading checkpoint weights. See
`toolkit/ucm_toolkit/tools/sglang_model_check/README.md` for options and scope.

```bash
# Structure and overridden storage methods (default mode is inspect)
ucm-toolkit run sglang-model-check --model /models/Qwen2.5-14B-Instruct --mode inspect

# UCM dump/load roundtrip through the SGLang host-pool layout; use a dedicated test directory
ucm-toolkit run sglang-model-check --model /models/Qwen2.5-14B-Instruct \
  --mode roundtrip --storage-backends /mnt/test --output result.json

# External-linker compatibility check; needs matching UCM native binaries and SGLang support
ucm-toolkit run sglang-model-check --model /models/GLM-5.2 \
  --integration linker --mode inspect
```

The checker does not establish that a model can serve requests on the selected hardware. It does
not cover device transfers, inference kernels, TP/PP rank consensus or cache-controller
scheduling; `inspect` mode validates structure only, while `roundtrip` validates the tested
host-storage IO contract.

### vLLM: `vllm-model-check`

`ucm-toolkit run vllm-model-check` runs vLLM EngineCore with the UCM connector and local model
metadata for a fixed deployment matrix, without loading weights or running a forward pass. It
simulates layer writes and checks the real connector hooks and restored KV bytes. See
`toolkit/ucm_toolkit/tools/vllm_model_check/README.md` for the deployment matrix, YAML case
spec and flags.

```bash
# 1. Provision model metadata only (config, tokenizer, custom modeling; no weights)
python -m ucm_toolkit.tools.vllm_model_check.fetch_models \
  --cases toolkit/ucm_toolkit/tools/vllm_model_check/example/ascend-a2.yaml \
  --out "$MODEL_ROOT"

# 2. Run the matrix (default: platform KV device)
ucm-toolkit run vllm-model-check \
  --cases toolkit/ucm_toolkit/tools/vllm_model_check/example/ascend-a2.yaml \
  --model-root "$MODEL_ROOT"

# CPU KV with the native Store requires a UCM build with RUNTIME_ENVIRONMENT=simu
ucm-toolkit run vllm-model-check \
  --cases toolkit/ucm_toolkit/tools/vllm_model_check/example/ascend-a2.yaml \
  --model-root "$MODEL_ROOT" --kv-device cpu -k a2-qwen3.8-27b
```

Shipped specs cover `ascend-a2`, `ascend-a3`, `ascend-950dt`, `cuda-9.0`, `cuda-10.0` and
`cuda-10.3`. `--junitxml` writes a JUnit report; `--only <id>` selects one case and `-k` filters
by substring. For source runs, set `PYTHONPATH="$PWD/toolkit:$PWD"`. CPU KV keeps the host's
real SoC (an A2 host cannot simulate A3/950DT) and does not cover hardware streams, device
events or DMA; token sampling, proposal acceptance and State rollback are also outside the
simulation.

E2E tests currently run on upstream self-hosted NPU runners. A fork PR does not run them. Without
hardware, state which checks actually ran and which behaviors remain unverified, and do not
describe an unrun test as passing.

## Documentation tests

The documentation site is under `docs/docs-site/`. English is the source language, so update the
matching Chinese file when changing a document: paths under `docs/docs-site/docs/en/**` and
`docs/docs-site/docs/zh/**` must correspond one to one, otherwise the `Docs · Bilingual files`
check fails.

After changing a document, run:

```bash
python -m pytest -q docs/docs-site/tests
```
