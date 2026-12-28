# GitHub CLI provider reference

Execution details for [SKILL.md](../SKILL.md) when using the GitHub CLI (`gh`). Read-only unless
Publish is explicitly authorized.

## Repository and account

- In multi-remote or fork workspaces, `-R <owner>/<repo>` applies to `gh pr`/`gh issue` etc.;
  `gh api` has no `-R` option. For `gh api`, pass the full endpoint
  `repos/ModelEngine-Group/unified-cache-management/...` or set
  `GH_REPO=ModelEngine-Group/unified-cache-management`. Bare `gh pr diff <n>` can resolve to a fork
  remote and return 404; prefer explicit `-R` or full API paths.
- Identify the reviewing account with `gh api user` and record its login and numeric id.

## Reading PR state and discussions

- PR details: `gh api repos/{owner}/{repo}/pulls/{n}` (state, `base.ref`, `base.sha`, `head.sha`,
  author, timestamps). `merge_commit_sha` is not the merge base: use
  `gh api repos/{owner}/{repo}/compare/{base}...{head}` and read `merge_base_commit.sha`, or fetch
  and run `git merge-base`. Current PR commits: `gh api repos/{owner}/{repo}/pulls/{n}/commits`.
- Paginate fully with `gh api --paginate --slurp` for all three discussion endpoints:
  - reviews: `repos/{owner}/{repo}/pulls/{n}/reviews`
  - inline comments: `repos/{owner}/{repo}/pulls/{n}/comments`
  - conversation: `repos/{owner}/{repo}/issues/{n}/comments`
- `--slurp` returns an array of pages and cannot be combined with `--jq`/`--template`; parse with an
  external tool. In Windows Git Bash redirect large responses to a temp file before parsing to
  avoid pipe truncation.
- Link inline comments and replies by `pull_request_review_id` and `in_reply_to_id`; an empty
  `COMMENTED` review may carry inline comments.
- Batch enumeration: open PRs whose `created_at` normalized to UTC falls in the closed window
  `[T - 14 days, T]`, newest first. A PR with `created_at > T` (for example T+1s) is outside the
  window and excluded without stopping the scan. Stop when `created_at < T - 14 days` or there is
  no next page, with no count limit; if the last item equals the cutoff timestamp, continue to the
  next page when the same timestamp may span pages and verify the ordering key is exhausted.
  Apply explicit author skips before reading discussions/diffs, case-insensitively, counted
  separately, for the specified repo. Include draft PRs and record their `draft` flag.
- Old review commit check: compare `commit_id` / `original_commit_id` with the current head. If a
  review is bound to an old commit not in the current PR commit list (amend/force-push), verify that
  the same trigger and root cause still apply to current head lines before treating it as duplicate.

## Dedup rules

- Skip the whole PR if the reviewing account already approved, requested changes or left a
  substantive comment anywhere, even if the head changed, unless explicitly asked to re-review.
- An empty `COMMENTED` review may carry inline comments (match by review ID); check the timeline
  for a `DISMISSED` review's original state. Progress notes (non-conclusive status acknowledgements
  or heartbeat text), unsubmitted `PENDING` reviews and drafts do not count; a comment containing a
  review conclusion, blocker or code-level suggestion is substantive history.
- Same trigger and same fix point is a duplicate. A cross-component/cross-contract issue that needs
  independent verification may be a new candidate, still subject to the PR one-finding limit.
- If account identity, author filtering or discussion history cannot be verified, list affected PRs
  and do not comment; if listing fails, report the coverage gap rather than zero.

## Pre-post and posting protocol

1. Re-read current account, PR state/head and all three discussion types immediately before posting.
2. Submit one `COMMENT` review bound to the verified head SHA:
   `gh api --method POST repos/{owner}/{repo}/pulls/{n}/reviews --input payload.json`.
   Inline review: `comments` array with an empty overall `body`, all comments within the single
   selected finding. Overall review: `body` only, no inline comments. Inline position uses current
   diff `path`, `line`, `side`.
3. Read back with `gh api repos/{owner}/{repo}/pulls/{n}/reviews --paginate --slurp` and
   `.../pulls/{n}/comments --paginate --slurp`; verify account, `commit_id`, body, path/line/side
   and relationship IDs.
4. GitHub review creation has no idempotency key. On timeout or unclear result, read back first and
   stop if already posted; retry only after confirming it was not posted and conditions still hold;
   if unconfirmed, stop and list separately.

## Output hints

- Unverified static checks use `Unverified: <command/env> (static only)`.
- Evidence levels: `measured` (command/test/reproduction output), `derived` (traced from source
  and contract), `assumed` (unverified premise).
- Batch summary funnel: `window_open_total` → `author_skips` → `already_reviewed_skips` → `eligible`
  (after skips) → `confirmed_posts`; mark draft PRs `draft: true/false`. Table rows only for
  confirmed posts; escape newlines as `<br>` and pipes as `\|`.
