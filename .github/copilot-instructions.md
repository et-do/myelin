# Copilot Instructions

These are the instructions for working in this repository. If you are setting
up Myelin in your own project, use the files in `examples/` instead.

The working rules for this repository are in `.claude/CLAUDE.md`. Read and
follow them.

In this repository, use `project="myelin"` for every memory.

<!-- The section below is the block from the README ("Teaching Your Agent").
     tests/test_agent_instructions.py fails if the two differ. -->

## Memory

You have a long-term memory (Myelin) through MCP tools. It persists across
sessions and is shared by every AI tool connected to it.

### Recall
- At the start of a task, `recall` what is known about the project and the
  problem. Ask in plain words ("how do we handle auth tokens") and pass
  `project`.
- Recall again before an architectural decision, and whenever the user refers
  to earlier work ("like last time", "what did we decide").
- Time phrases work in the query: "yesterday", "last week", "3 days ago".
- A result marked `pinned` is standing context the user chose to always
  include.

### Store
- Store decisions with their reason, the root cause of non-trivial bugs,
  conventions and gotchas you discover, and preferences the user states.
- One fact or decision per memory, written so it makes sense on its own:
  "We sign JWTs with RS256 so the gateway can verify without the signing
  secret", not "We use JWT".
- Always pass `project`. Add `scope` for the area ("auth", "database") and
  `tags` for cross-cutting topics. Leave `memory_type` unset unless you are
  sure; it is inferred.
- A `rejected` result means the content was too short or is already known.
  Carry on.
- When a fact changes, store the new version with `overwrite=true`. If the
  old version still comes back in a recall, `forget` it by id.

### Do not
- Store secrets, credentials or personal data.
- Store code, or anything the repository and its git history already record.
  Store the reasoning.
- Store trivia: typo fixes, one-off commands, a summary of the conversation.
- Call `forget`, `decay_sweep`, `pin_memory` or `unpin_memory` unless the
  user asks. The server maintains itself.
