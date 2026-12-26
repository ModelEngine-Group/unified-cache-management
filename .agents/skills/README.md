# .agents/skills

Task-oriented skills for coding agents. Each skill is a short, repeatable
workflow that links back to the root guides instead of duplicating them.
`.agents/skills/` is the repository source layout; agents do not auto-discover
skills under `.agents/`. Skills are indexed from [AGENTS.md](../../AGENTS.md)
and this directory and read on demand (no `.claude/skills` symlink is tracked).

## Layout

Skills follow the [Agent Skills specification](https://agentskills.io/specification)
and the [Claude Code skills format](https://code.claude.com/docs/en/skills):

```text
.agents/skills/
├── README.md
└── <name>/
    ├── SKILL.md          # required: metadata + instructions
    ├── scripts/          # optional: executable code
    ├── references/       # optional: documentation loaded on demand
    └── assets/           # optional: templates and static resources
```

`SKILL.md` is required; supporting directories are optional and are loaded only
when referenced. Keep references one level deep from `SKILL.md`.

## SKILL.md format

`SKILL.md` starts with YAML frontmatter between `---` markers:

```markdown
---
name: skill-name
description: What the skill does and when to use it.
---

# Skill title

## When to use

State the trigger condition and scope.

## Steps

1. Give ordered steps with exact commands or file references.
2. Link to the relevant guide instead of copying it.

## Checks

- [ ] State the checks that prove the task is complete.
```

Frontmatter rules:

- `name` (required): 1–64 lowercase letters, digits, and hyphens; no leading,
  trailing, or consecutive hyphens; must match the directory name.
- `description` (required): 1–1024 characters; state what the skill does and when
  to use it.
- Optional fields: `license`, `compatibility`, `metadata`, `allowed-tools`.

Keep the body concise and operational (repository target ≤150 lines; the standard
guideline is under 500 lines):

1. State when to use the skill.
2. Give ordered steps with the exact commands to run.
3. End with the checks that prove the task is complete.
4. Link to the relevant guide — [AGENTS.md](../../AGENTS.md),
   [.agents/CONTRIBUTING.md](../CONTRIBUTING.md), [.agents/TEST.md](../TEST.md),
   [.agents/RELEASE.md](../RELEASE.md) — rather than copying their content.

Relative links resolve from the skill's own directory, so files under
`.agents/skills/<name>/` need `../../../` to reach the repository root and `../../`
to reach `.agents/`.

## Adding a skill

Skills are tracked as sub-issues of
[#1902](https://github.com/ModelEngine-Group/unified-cache-management/issues/1902).
Self-assign the sub-issue, comment the planned scope, and deliver the skill in a
small PR referencing that sub-issue. Skills whose scope is still TBD should be
defined in the sub-issue before implementation starts. Each skill has an owner
(its sub-issue), a clear trigger condition, and cannot grant permissions beyond
[AGENTS.md](../../AGENTS.md).

## Skills

| Skill | Owner | Purpose |
| --- | --- | --- |
| [pr-review](pr-review/SKILL.md) | #1902 framework | architecture-level PR and local-diff review workflow, including the GitHub PR batch protocol |
