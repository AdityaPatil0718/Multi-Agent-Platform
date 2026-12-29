# ADR-0005: Human approval pauses a tool call and resumes it after the decision

## Status

Accepted.

## Context

Write and destructive tools raise `ApprovalRequired`. The coordinator streamed
an `approval_required` event and stopped, but nothing remembered the paused
call and `POST /api/approvals/{id}` was a stub. Approving did nothing:

- the paused call lived only in the SSE event, so there was nothing to resume;
- the approval id was the plan step id (`step-1`), identical in every session;
- the endpoint had no authentication and `approved` defaulted to `true`;
- `mail.send` returned `blocked` unless `ALLOW_REAL_ACTIONS=1`, even after approval.

## Decision

1. Persist every paused call in an `approvals` table (unique id, session, user,
   agent, tool, arguments, goal, status). Status moves
   `pending -> approved | rejected -> executed | failed`.
2. `POST /api/approvals/{id}` is authenticated, requires an explicit `approved`
   field, and optionally accepts edited `arguments`. The decision is claimed
   with a single atomic `UPDATE ... WHERE status = 'pending'`, so a double click
   or retry gets HTTP 409 and can never run the tool twice. Unknown ids and ids
   owned by another user both return 404.
3. After the claim, `Coordinator.resume` streams the same events as chat:
   - rejected: nothing runs, no LLM call, a short assistant message is saved;
   - approved: the agent runs the tool through its own MCP client
     (`BaseAgent.run_approved_tool`, which skips only the approval gate and
     still enforces the allow-list), then streams its final answer.
4. The side effect is recorded as `executed` before the LLM summary is
   generated, so a failed summary or a dropped client cannot hide that the tool ran.
5. Every step (requested, approved or rejected, executed or failed) is appended
   to `audit_log`.
6. `GET /api/sessions/{id}/approvals` lets the UI restore the approval card
   after a page reload or API restart.
7. `mail.send` no longer blocks itself. There is no SMTP transport yet, so an
   approved send is recorded as `sent` in the local outbox and the result says
   `real_delivery: false`.

## Consequences

- Approval state survives restarts because it is in SQLite, not in memory.
- The chat input is disabled while an approval is pending, so a second
  request cannot overtake the first.
- When the Postgres checkpointer replaces SQLite (Phase 3), the `approvals`
  and `audit_log` tables move with it unchanged.

## Addendum: what needs approval, and follow-ups

First real use showed three more problems:

1. **Too many prompts.** Every `write` tool asked for approval, including
   `mail.draft` and `code.generate`. Approval is now required only for tools
   tagged `destructive` (`mail.send`, `git.push`, `git.pr`) and the names in
   `APPROVAL_REQUIRED_TOOLS` (default `git.clone,git.branch,git.commit`, whose
   target path is chosen by the model anywhere on the machine). Tighten it with
   `APPROVAL_REQUIRED_TAGS=write,destructive`. Unknown tools stay gated.
2. **Unprompted writers are confined.** `code.generate`, `blog.write` and
   `blog.edit` now accept only relative paths inside `CODING_WORKSPACE_DIR`
   (`data/workspace/code`) and `BLOG_WORKSPACE_DIR` (`data/workspace/blog`);
   `rag.ingest` rejects ids containing path characters.
3. **"yes send" fell into plain chat,** where the model claimed it had sent the
   email. The coordinator now remembers the previous specialist (`last_agent`)
   and routes short follow-ups (`yes`, `go ahead`, `send it`, `make it shorter`)
   back to it, together with the compact result of its last tool call (draft id,
   recipient, subject, body). The stored "Waiting for your approval" chat line was
   removed because the model imitated it. Plain chat can no longer be mistaken
   for an action: its prompt says it has no tools.

Also: if the model returns nothing after a tool ran (for example Gemini
`MALFORMED_FUNCTION_CALL`), the raw tool result is shown instead of an error.

## Addendum 2: tool calls the model only describes, and what the user sees

- The model sometimes wrote "I will use the `mail.send` tool" instead of the
  required `TOOL_CALL:` line, so no approval was ever requested. A short reply
  that names an allowed tool without calling it now triggers one corrective
  call; if it returns a valid call, the normal path (approval, execution) runs.
- The follow-up prompt after a tool now includes the arguments the tool was
  called with and asks for plain text or markdown, never JSON. If the model
  still returns nothing, the fallback shows readable `key: value` text, not JSON.
- Blog and mail agents write the text in their reply (the user sees the post or
  email) and use tools only to save, draft or send.
- Chat bubbles render markdown (fenced code with a copy button, bold, lists).
  The "Agent Activity" list is replaced by a one-line floating bar:
  `Planning › Mail agent › Approval needed: mail.send`.
