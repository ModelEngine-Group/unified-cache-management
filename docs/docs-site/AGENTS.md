# UCM Documentation Guidelines for AI Agents

This file governs documentation edits under `docs/docs-site/`, especially **Model Tour** (`docs/{en,zh}/user-guide/model-tour/`).

## Model Tour Authoring Workflow (Mandatory)

Whenever a user asks to **add, update, split, or refactor** any Model Tour guide, follow this workflow:

1. **Read the canonical template first** (stored outside `docs_dir`, not rendered to the web site):
   - English: `docs/docs-site/templates/model-tour-template.en.md`
   - Chinese: `docs/docs-site/templates/model-tour-template.zh.md`
   - Gold-standard reference page: `docs/docs-site/docs/en/user-guide/model-tour/vllm/kimi/kimi-k3.md`
2. **Audit the developer's input BEFORE writing files and proactively remind them** if key items are missing or diverge from the template:
   - Missing **UCM Version**: ask the developer which UCM version the guide was verified on instead of guessing from `version.ini`.
   - Missing **Hardware** (`a2` / `a3` / `a5` / `950dt` / `h100`) or **Engine Image Version** (e.g., `vLLM-Ascend 0.34.0rc1`, `vLLM 0.35.0`, `SGLang 1.0.0`).
   - Missing **Supported Features & Restrictions** for the target hardware/version: remind the developer to supply them or confirm leaving a `TBD` placeholder.
   - Duplicated container startup (Section 2) or UCM configuration (Section 3) across Mixed/Single-node and PD Disaggregation: if the commands/configs are actually identical, remind the developer to unify Sections 2–3 and distinguish deployment modes under Section 4 (`### 4.1` / `### 4.2`). If genuine differences exist, keeping them separated is allowed—ask to confirm the difference.
   - New quantization variant of an existing model: default to merging into the existing model page rather than creating a new page.
3. **Follow the standard Model Tour layout**:
   - **File path**: `docs/{en,zh}/user-guide/model-tour/<engine>/<family>/<model>.md`, where `<engine>` is `vllm` or `sglang`, `<family>` is lowercase (`glm`, `qwen`, `deepseek`, `minimax`, `kimi`), and `<model>` is lowercase without quantization/date suffixes (e.g. `glm-5.3-flash.md`).
   - **Top shared area** (common across all hardware and engine versions):
     1. `!!! info "Document Baseline"` / `!!! info "文档基线"` containing `UCM Version` and `<span class="ucm-baseline-engines" data-ucm-baseline-engines>...</span>` listing all adapted upstream engine versions.
     2. `## Overview` / `## 概览` with a **3-column table**: `Hardware | Engine Image Version | Checkpoint / Quantization` (checkpoints on both Ascend and H100 may include ModelScope / Hugging Face links).
     3. Sticky selector: `<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[...]'></div>` (add `data-engine="sglang"` on SGLang pages, `data-engine="vllm-ascend"` on Ascend-only pages).
   - **Selector-scoped sections** (`## 1.` ~ `## 5.` as the ONLY H2 headings below the selector):
     - `## 1. Supported Features & Restrictions` / `## 1. 支持特性与限制`
     - `## 2. Start the Docker Container` / `## 2. 启动 Docker 容器`
     - `## 3. Configure UCM` / `## 3. 配置 UCM`
     - `## 4. Launch the Service` / `## 4. 启动推理服务` (distinguish deployment modes via `### 4.1 ...`, `### 4.2 ...`)
     - `## 5. Call the API` / `## 5. 调用 API`
   - **Variant deduplication**: Write content shared across all combinations directly as plain Markdown. Wrap only hardware/version-specific blocks in `<div class="ucm-variant" data-device="..." data-version="..." markdown>` (omit `data-version` when all versions of a device share the block; use comma-separated lists like `data-version="0.30.0,0.32.0rc1,0.34.0rc1"` to avoid duplication; leave a blank line after the opening `<div ... markdown>` and before `</div>`).
4. **Keep coupled site files in sync**:
   - Both `docs/en/...` and `docs/zh/...` (exact same relative path).
   - `docs/docs-site/mkdocs.yml` (`nav` under `Model Tour` -> engine -> model family collapsible group).
   - Engine overview page (`vllm/index.md` or `sglang/index.md` in both `en/` and `zh/`).
   - `docs/docs-site/docs/assets/support-matrix.json` links (`../model-tour/<engine>/<family>/<model>/?device=<dev>&version=<ver>`, plus `&integration=hicache|linker` for SGLang when applicable).
5. **Verify locally before finishing**:
   - `python docs/docs-site/tools/check_bilingual_docs.py --docs-root docs/docs-site/docs`
   - `cd docs/docs-site && python -m mkdocs build --strict`

## Explicit Prohibitions (Red Lines)

- **DO NOT** create separate model pages per quantization variant or date snapshot; consolidate all quantization variants of a model into one model page.
- **DO NOT** create family-level `index.md` stub pages inside `<engine>/<family>/`; keep model families as collapsible nav groups in `mkdocs.yml`.
- **DO NOT** unnecessarily duplicate Section 2 (Docker Container) or Section 3 (Configure UCM) between Mixed/Single-node and PD Disaggregation when they are identical; unify them by default, and split them only when genuine container or configuration differences require it.
- **DO NOT** add a Performance Test Data section inside Model Tour pages (keep benchmarks under `benchmark/`).
- **DO NOT** replace the top Hardware × Engine Version selector (`.ucm-model-selector` + `.ucm-variant`) with nested hardware/version `===` tabs. Local `===` tabs inside Sections 2–5 are allowed when needed (such as `Connector v1 / Connector v2`, `HiCache / Linker`, or other justified local option switches), as long as the main `## 1.` ~ `## 5.` framework stays consistent.
- **DO NOT** use mismatched sub-heading numbers (e.g. `3.1` under `## 4`), bold pseudo-headings (`**4.1 ...**`), raw `<h2>`/`<h3>` tags, or stale multi-tab wording (`Pick the tab...`, `This chapter`, `above`).
- **DO NOT** include patch suffixes such as `.post2` in Baseline/Overview/selector versions (use canonical versions like `0.30.0`; actual `docker pull` image tags inside code blocks may retain the published tag).
- **DO NOT** silently bump `UCM Version` during formatting-only edits or repository version bumps; update it only when the model guide has been verified on that UCM version.
- **DO NOT** leave `en/` and `zh/` out of sync or leave broken links in `mkdocs.yml` / `support-matrix.json`.
