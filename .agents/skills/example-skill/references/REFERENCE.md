# Example skill reference

Detailed reference for [SKILL.md](../SKILL.md). Load it when authoring or
reviewing a skill; it is not needed for normal task execution.

## Standard layout

A skill directory follows the
[Agent Skills specification](https://agentskills.io/specification):

```text
<name>/
├── SKILL.md          # required: metadata + instructions
├── scripts/          # optional: executable code
├── references/       # optional: documentation loaded on demand
└── assets/           # optional: templates and static resources
```

## Frontmatter

- `name` (required): 1–64 lowercase letters, digits, and hyphens; no leading,
  trailing, or consecutive hyphens; must match the directory name.
- `description` (required): 1–1024 characters; say what the skill does and when
  to use it so agents can decide when to load it.
- Optional fields: `license`, `compatibility`, `metadata`, `allowed-tools`.

## Authoring rules

- Keep `SKILL.md` under 500 lines (repository target ≤150) and move detailed
  material into `references/`.
- Reference supporting files with relative paths from the skill directory, one
  level deep — for example [scripts/README.md](../scripts/README.md) and
  [checklist-template.md](../assets/checklist-template.md).
- Link to the root guides instead of duplicating them:
  [AGENTS.md](../../../../AGENTS.md),
  [CONTRIBUTING.md](../../../CONTRIBUTING.md), [TEST.md](../../../TEST.md),
  [RELEASE.md](../../../RELEASE.md).

## Validation

Before opening a PR, run codespell with the repository ignore list and verify
that every relative link resolves from its source directory. Optionally validate
the skill with the reference library from the specification:

```bash
skills-ref validate .agents/skills/example-skill
```
