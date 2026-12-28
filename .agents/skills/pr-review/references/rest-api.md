# REST and GraphQL API provider reference

Execution details for [SKILL.md](../SKILL.md) when using GitHub REST or GraphQL directly (curl,
SDK, MCP wrapper or similar). Read-only unless Publish is explicitly authorized.

## Authentication, identity and endpoints

- Authenticate with a token from the environment or credential helper; send
  `Authorization: Bearer <token>`, `Accept: application/vnd.github+json` and
  `X-GitHub-Api-Version: 2022-11-28`.
- Identify the reviewing account with `GET /user`; record login and numeric id.
- PR details: `GET /repos/{owner}/{repo}/pulls/{n}` (state, `base.ref`, `base.sha`, `head.sha`,
  author, `created_at`, `updated_at`).
- Merge base and commits: `GET /repos/{owner}/{repo}/compare/{base}...{head}` returns
  `merge_base_commit.sha`; `GET /repos/{owner}/{repo}/pulls/{n}/commits` lists current PR commits;
  `GET /repos/{owner}/{repo}/pulls/{n}/files` or `Accept: application/vnd.github.diff` returns the
  actual diff. `merge_commit_sha` is not the merge base.
- Discussion endpoints:
  - reviews: `GET /repos/{owner}/{repo}/pulls/{n}/reviews`
  - inline comments: `GET /repos/{owner}/{repo}/pulls/{n}/comments`
  - conversation: `GET /repos/{owner}/{repo}/issues/{n}/comments`

## Pagination and field mapping

- REST: send `per_page=100` and follow `Link: rel="next"` until absent (an empty or single-page
  response simply has no next link). GraphQL: follow `pageInfo.hasNextPage` / `endCursor`. Never
  treat the first page as complete history.
- GraphQL query shape:
  `repository(owner:$owner,name:$name){pullRequest(number:$number){headRefOid baseRefOid closingIssuesReferences(first:100,after:$after){pageInfo{hasNextPage endCursor} nodes{number state}}}}`.
- Batch listing: `GET /repos/{owner}/{repo}/pulls?state=open&sort=created&direction=desc&per_page=100`;
  keep open PRs whose `created_at` normalized to UTC falls in the closed window `[T - 14 days, T]`,
  newest first. Exclude `created_at > T` without stopping; stop when `created_at < T - 14 days` or
  no next page (continue across a page boundary when the last item equals the cutoff timestamp and
  the same timestamp may span pages). Apply explicit author skips before reading discussions/diffs.
  Include draft PRs and record their `draft` flag.
- Map reviews (`state`, `commit_id`, `submitted_at`, `body`, `user.id`), inline comments
  (`path`, `line`, `original_line`, `side`, `commit_id`, `original_commit_id`,
  `pull_request_review_id`, `in_reply_to_id`, `user.id`) and conversation comments.
- Old review commit check: compare `commit_id` / `original_commit_id` with the current head. If a
  review is bound to an old commit not in the current PR commit list, verify the same trigger and
  root cause still apply to current head lines before treating it as duplicate.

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
   `POST /repos/{owner}/{repo}/pulls/{n}/reviews` with `event: "COMMENT"`, `commit_id`, and either
   `comments: [...]` with an empty overall `body` (all comments within the single selected finding)
   or `body` only with no inline comments. Inline position uses current diff `path`, `line`, `side`.
3. Read back reviews and inline comments and verify account, `commit_id`, body, path/line/side and
   relationship IDs.
4. GitHub REST/GraphQL review creation has no idempotency key. On timeout or unclear result, read
   back first and stop if already posted; retry only after confirming it was not posted and
   conditions still hold; if unconfirmed, stop and list separately.

## Output hints

- Unverified static checks use `Unverified: <command/env> (static only)`.
- Evidence levels: `measured` (command/test/reproduction output), `derived` (traced from source
  and contract), `assumed` (unverified premise).
- Batch summary funnel: `window_open_total` → `author_skips` → `already_reviewed_skips` → `eligible`
  (after skips) → `confirmed_posts`; mark draft PRs `draft: true/false`. Table rows only for
  confirmed posts; escape newlines as `<br>` and pipes as `\|`.
