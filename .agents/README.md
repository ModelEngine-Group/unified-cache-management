# .agents

Agent-facing repository guides. The agent entry point is the root
[AGENTS.md](../AGENTS.md) — start there. Claude Code reads the root `AGENTS.md`
directly (no `CLAUDE.md` is required) and does not auto-load files under `.agents/`;
the guides here are referenced from `AGENTS.md` and read on demand.

| Path | Content |
| --- | --- |
| [CONTRIBUTING.md](CONTRIBUTING.md) | coding conventions, commits and PRs, issues, code review, attribution |
| [TEST.md](TEST.md) | verification recipes: native build, pytest markers, SGLang/vLLM model-check, docs tests |
| [RELEASE.md](RELEASE.md) | release checklist/milestones, tag modes, verification commands |
| [skills/README.md](skills/README.md) | task-oriented skill conventions and the [example skill](skills/example-skill/SKILL.md) |

Task-oriented skills live under `skills/<name>/SKILL.md`; the
[skills README](skills/README.md) documents the standard layout and includes an
example skill. Per-area skills and ownership are tracked in
[issue #1902](https://github.com/ModelEngine-Group/unified-cache-management/issues/1902).
