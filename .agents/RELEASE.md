# RELEASE.md

Release automation for UCM is registry-driven: the pipeline builds UCM Wheels and the Helm Chart
from actual published runtime images and never reads vLLM, vLLM-Ascend or SGLang source branches
to decide versions. The full reference is
[.github/release/README.md](../.github/release/README.md).

## Where release logic lives

- `.github/release/`: the `ucm_release` package — `version_config` (version parsing, tag
  classification, materialization), `policy` (profiles and publication channels),
  `registry`/`runtime`/`upstream` (OCI facts and runtime selection), `builders` (builder
  resolution), `plan` (build tasks), `wheel`/`meta` (artifacts), `release` (release notes),
  `manifest` (public Schema 10 contract), `cleanup` (retention and deletion) — plus its test
  suite under `.github/release/tests`.
- `.github/release-operations/` and the `release-*.yml` workflows: scheduling, dispatch and
  delivery-status plumbing.

## Authority files (human-maintained)

- `version.ini`: the UCM base version plus the exact supported vLLM, vLLM-Ascend and SGLang
  Runtime selectors for this source version.
- `release.yaml`: runtime repositories, runners, fixed publication addresses, the four Release
  Profiles (Stable, Prerelease, Draft, Nightly), retention, and Chart smoke inputs.
- `platforms.yaml`: raw Builder registries, excluded variants, Builder checks, and supported or
  blocked UCM backends.
- Root `pyproject.toml` and `requirements-build.txt`, plus `.github/release/requirements.txt`.

Setting `UCM_SUPPORTED_VLLM_VERSIONS`, `UCM_SUPPORTED_VLLM_ASCEND_VERSIONS` or
`UCM_SUPPORTED_SGLANG_VERSIONS` to empty disables that product's automatic selection; at least
one product must remain enabled.

## Tag modes

| Git tag | Selected Profile |
| --- | --- |
| `vX.Y.Z` | Stable |
| `vX.Y.ZrcN` | Prerelease |
| `draft/v0.9.0[-n|-name]` | Draft |
| `nightly/develop-YYYYMMDD[-N]`, `nightly/0.A.B-release-YYYYMMDD[-N]` | Nightly |

The complete Wheel/Chart/image version mapping is in
[.github/release/README.md](../.github/release/README.md#tag-and-release-modes).

## Verifying a change to release code

```bash
python -m pytest -q .github/release/tests
ruff check .github/release scripts/materialize_version.py ucm/__init__.py
black --check .github/release scripts/materialize_version.py ucm/__init__.py
pre-commit run actionlint --all-files --hook-stage manual
git diff --check
```

Local checks are preflight only: forward-compatible matrix and staged-release acceptance must be
demonstrated by GitHub Actions, with run URL/SHA/job/artifact evidence and Registry/Release
readback.
