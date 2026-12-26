# .agents

Agent-facing repository guides. The agent entry point is the root
[AGENTS.md](../AGENTS.md) — start there. Claude Code reads the root `AGENTS.md`
directly (no `CLAUDE.md` is required) and does not auto-load files under `.agents/`;
the guides here are referenced from `AGENTS.md` and read on demand. Guides describe
behavior that exists on the target branch; commands or flags from an unmerged PR
carry an availability note or stay in that PR's description.

| Path | Content |
| --- | --- |
| [CONTRIBUTING.md](CONTRIBUTING.md) | coding conventions, commits and PRs, issues, code review, attribution |
| [TEST.md](TEST.md) | verification recipes: native build, pytest markers, SGLang/vLLM model-check, docs tests |
| [RELEASE.md](RELEASE.md) | release checklist/milestones, tag modes, verification commands |
| [skills/README.md](skills/README.md) | task-oriented skill conventions and the [pr-review skill](skills/pr-review/SKILL.md) and [example skill](skills/example-skill/SKILL.md) |

Task-oriented skills use `skills/<name>/SKILL.md` as the repository source layout;
agents do not auto-discover skills under `.agents/` (no `.claude/skills` symlink is
tracked). Skills are indexed from [AGENTS.md](../AGENTS.md) and the
[skills README](skills/README.md) and read on demand. Per-area skills and ownership
are tracked in
[issue #1902](https://github.com/ModelEngine-Group/unified-cache-management/issues/1902).
