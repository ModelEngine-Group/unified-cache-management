---
name: example-skill
description: Template for a UCM task skill. Use when creating a new skill under .agents/skills/.
---

# Example skill

This is a template, not a real task skill. Copy this directory to
`.agents/skills/<name>/`, rename the directory, and replace this body with a
concise workflow for the task. Keep the frontmatter `name` equal to the directory
name and the body under 150 lines.

## When to use

Use this example as a starting point when authoring a new skill for
[issue #1902](https://github.com/ModelEngine-Group/unified-cache-management/issues/1902).
Delete this section in a real skill and state the trigger condition instead.

## Steps

1. Identify the change type and read the matching row in the verification table in
   [AGENTS.md](../../../AGENTS.md).
2. Read the relevant topic guide before acting:
   [CONTRIBUTING.md](../../CONTRIBUTING.md), [TEST.md](../../TEST.md), or
   [RELEASE.md](../../RELEASE.md).
3. Run only the verification that the change type requires — do not default to a
   full build or the full E2E suite.
4. Link to the root guides for mechanics instead of repeating their content.

## Checks

- [ ] YAML frontmatter has `name` and `description`.
- [ ] Body is concise (target ≤150 lines) and lists exact commands.
- [ ] Every relative link resolves from this directory.
- [ ] codespell passes with the repository ignore list.

## Additional resources

- [references/REFERENCE.md](references/REFERENCE.md) — skill layout, frontmatter constraints, and authoring rules
- [scripts/README.md](scripts/README.md) — how to bundle executable helpers
- [assets/checklist-template.md](assets/checklist-template.md) — checklist to copy when authoring a new skill
- [.agents/skills/README.md](../README.md) — repository skill conventions
