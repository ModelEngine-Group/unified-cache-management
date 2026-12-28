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
- `.github/release-operations/` and the `release-*.yml` workflows: Release Checklist commands
  (`/release_init`, `/update`, `/release_check`), GitHub Milestone and Development-link
  synchronization, requirement/Bug Archive tracking, and delivery-status plumbing.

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

## Version and release management

Versions are tracked with GitHub Issues and Milestones; a `v*` Tag is gated by the matching
initialized version.

- A Release Checklist ([template](../.github/ISSUE_TEMPLATE/900-release-checklist.yml), label
  `release`) defines a version. On the checklist issue, maintainers comment `/release_init` to
  create the version Milestone and Bug Archive, `/update` to apply pending requirements, and
  `/release_check` to report scope, open Issues/Bugs, unmerged PRs and version conflicts; add
  `--dry-run` to preview. Commands require repository write, maintain or admin permission.
- Every Issue assigned to the version Milestone is in scope. Requirements are Issues (label
  `requirement`, initially `req:new`); pending checklist entries create or reuse them.
- Version test Bugs use the [Bug report template](../.github/ISSUE_TEMPLATE/400-bug-report.yml)
  under that version's Bug Archive (label `release-bug-archive`); its parent relationship
  identifies the source version.
- PRs link requirement or bug Issues only through GitHub's native Development relationships:
  sidebar links or closing keywords (`Fixes`, `Closes`). Ordinary mentions do not count. The bot
  fills an empty PR Milestone on the first unambiguous link; PRs linked to Issues in different
  Milestones need a manual Milestone.
- Close in-scope Issues, the Release Checklist and the Bug Archive before publishing. The bot
  closes the Milestone after successful delivery.

## Tag modes

| Git tag | Selected Profile |
| --- | --- |
| `vX.Y.Z` | Stable |
| `vX.Y.ZrcN` | Prerelease |
| `draft/v0.9.0[-n|-name]` | Draft |
| `nightly/develop-YYYYMMDD[-N]`, `nightly/0.A.B-release-YYYYMMDD[-N]` | Nightly |
| `nightly/vX.Y.Z-YYYYMMDD-N` | Historical Nightly |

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
