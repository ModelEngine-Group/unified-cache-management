# .agents

Agent-facing repository guides. The agent entry point is the root
[AGENTS.md](../AGENTS.md) — start there.

| File | Content |
| --- | --- |
| [CONTRIBUTING.md](CONTRIBUTING.md) | coding conventions, commits and PRs, issues, code review, attribution |
| [TEST.md](TEST.md) | verification recipes: native build, pytest markers, model-check, docs tests |
| [RELEASE.md](RELEASE.md) | release automation ownership, tag modes, verification commands |

Task-oriented skills will live under `skills/<name>/SKILL.md` (with a `.claude/skills`
symlink for Claude Code compatibility). They are intentionally not part of the
architecture PR; the roadmap and per-area ownership are tracked in
[issue #1902](https://github.com/ModelEngine-Group/unified-cache-management/issues/1902).
