# Web / read-only provider reference

Use when the only available access is the GitHub web UI or another read-only view without complete
API pagination and discussion endpoints. Read-only by definition; Publish is forbidden.

## Limitations

- Web views may hide full timeline or paginated review history, and cannot reliably prove complete
  discussion history, account identity, exact merge-base/head SHA, mergeability/checks or diff line
  mapping. When page loads fail or truncate, try the public `.diff`/`.patch` URL or read-only local
  git objects, and record which source was used.
- No atomic pre-post re-check or API readback is possible, so the Publish gate cannot be satisfied.

## Allowed behavior

- Treat access as Read, Analyze and Draft only; never publish comments or reviews from this mode.
- Draft-only analysis is allowed when identity, complete discussion history or current head diff
  cannot be verified, provided every such gap is listed in the coverage note and the draft never
  claims dedup or Publish readiness.
- Use visible PR files, commits and discussions; mark unverified checks as
  `Unverified: <web view> (static only)` and record assumptions in the coverage note.

## Mapping to the main contract

Follow [SKILL.md](../SKILL.md) semantics; when dedup or the pre-post check cannot be completed,
degrade to draft-only and report the gap rather than forcing Publish.
