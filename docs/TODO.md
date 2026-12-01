# Myelin — Production Roadmap

> Items without a checkbox are resolved. Open items are `[ ]`. Deferred items note the reason.

---

## Work plan — in order, one branch per item

From the November 2026 repo review. Each branch is squash-merged to `main` via PR.
Every bug fix lands with a regression test that fails before the fix.

### Where things stand (2 Dec 2026)
Released: 0.5.0. On `main`, unreleased: graph colour fix (#89) — a release PR for 0.5.1 should be open; merge it when convenient.

- `test/production-eval` — committed, PR against `main`: production-shaped scenario wired into the regression gate. One end-to-end gate run with the new wiring is in progress; wait for its result before merging.

Next: the recall misses the scenario exposed (see section 6), then `refactor/memory-engine`.

Working rules agreed along the way:
- Local testing: lint + mypy + the test files a change touches while working; the full suite at most once per branch. CI runs the full suite on every PR.
- Branch from local `main` (or a local branch), never from `origin/...`; check `git branch -vv` shows no upstream before the first push.
- Data-layout changes ship as their own small migration PR, merged before the feature that needs them.

### 0. Environment (no branch)
- [ ] Push all branches, then move the working copy from the Windows drive to the WSL filesystem (fresh clone, copy `.env` and benchmark data across)
- [ ] Merge the open release PR (now 0.4.0) once `fix/deps-cap-mcp` is in
- [ ] Delete local leftovers: `.claude-backup/`, `dist/`, merged branches `feat/graph-ui` and `docs/release-please-config`, stash on `feat/core-unit-tests`

### 0b. `fix/deps-cap-mcp` — hotfix, release before anything else
Fresh `uv tool install myelin-mcp` / `pip install myelin-mcp` is broken: `mcp>=1.27` had no upper bound, mcp 2.0 removed `mcp.server.fastmcp`, and CI never saw it because every job installs from `uv.lock` (mcp 1.27.0).
- [x] Cap `mcp<2` and every other runtime dependency at its next major (`chromadb<2`, `sentence-transformers<6`, `sqlite-utils<4`, `pydantic<3`, `pydantic-settings<3`); `uv.lock` refreshed (pins unchanged)
- [x] README "Upgrading": upgrades pull new dependencies; workaround for 0.3.0
- [x] Merged (#71)
- [ ] Merge the release PR (ships as 0.4.0 together with #69 and #70)
- Why cap first and upgrade later: the cap is a two-line fix for a break users hit today; mcp 2.x changes threading for every tool call and needs its own tested PR (see `deps/upgrade`)

### 1. `chore/repo-housekeeping`
- [x] Persist `~/.claude` across devcontainer rebuilds (named volume + `CLAUDE_CONFIG_DIR`)
- [x] Commit `devcontainer-lock.json`
- [x] Single TODO: root `TODO.md` folded into this file
- [x] Drop the `.gitignore` rule for the tracked `benchmarks/longmemeval/cache.py`; ignore `.benchmarks/`

### 2. `fix/recall-correctness` — affects every user
- [x] Recall returns at most one result per `scope` (lateral inhibition keyed on scope; 6 stored with `scope="auth"`, asked for 5, got 1) — key on `parent_id`
- [x] "N days ago" query raises `TypeError` (naive vs aware datetime) when a result carries a date tag
- [x] Pinned memories are pruned by the decay sweep (MCP `decay_sweep` and `myelin decay`)

### 3. `fix/forget-and-chunking`
- [x] `forget` reports "forgotten" for an ID that does not exist
- [x] `forget`, decay and cap eviction leave gists behind in the summary index
- [x] `forget` on a chunked memory removes only the one chunk ID it is given
- [x] A long single paragraph is never chunked (6,692 chars → 1 segment); add a sentence/size fallback split

### 3b. `fix/startup-warmup` — found by running a live MCP session
- [x] MCP `initialize` took ~26 s on an idle machine (19 s importing torch/sentence-transformers/chromadb, 7 s model warm-up). Heavy imports are now deferred and warm-up runs on a background thread: handshake is 2 s; the first tool call waits for the models
- [ ] Follow-up: `myelin/store/__init__.py` eagerly imports `Hippocampus`, so importing any `myelin.store.*` or `myelin.integrations.*` module loads the ML stack (hits every CLI command). Fix in `refactor/memory-engine`

### 4a. `feat/schema-migrations` — merged before the work that depends on it
- [x] Schema version recorded in the collection metadata; `myelin/store/migrations.py` runs missing steps when a data directory is opened (idempotent, additive)
- [x] v2: memories stored without an `agent_id` are marked `agent_id=""` so the shared namespace can be filtered on
- [x] Data from a newer schema (newer release, or a branch that already migrated) logs a warning instead of being modified; `myelin status` shows `schema_version` and `schema_version_supported`
- [x] Checks in the unit suite (so CI enforces them): stored metadata layout must match the layout frozen for `SCHEMA_VERSION`; every version has a step and a README row
- [x] Rule (CONTRIBUTING): one migration per small PR, merged to `main` first; feature branches build on it — one linear schema history
- Decision: no Alembic. It migrates SQL schemas through SQLAlchemy; the memories live in ChromaDB, which it cannot touch, and the three SQLite files are opened with `sqlite3`/`sqlite-utils`, not SQLAlchemy. It would add two dependencies and still leave the main store on a hand-written runner. Same pattern (ordered, versioned, idempotent steps run on open), sized to what is stored
- [ ] Only the memory collection is versioned. The SQLite stores (Hebbian, thalamus, entity graph) and the gist collection are not; when one first needs a change, version it with SQLite's built-in `PRAGMA user_version` and run it from the same `migrate()` entry point

### 4c. `fix/sqlite-persistence` — found while reading the `sqlite-utils` 4 changelog
- [x] Hebbian co-access weights were never committed: the "Hebbian boost" only ever worked within one server session (0 rows on disk even after a clean shutdown)
- [x] Pins and the entity graph were committed only on clean shutdown; a killed server lost them
- [x] A running server held a write lock on each SQLite file, so a second server sharing the data directory (a documented setup) got "database is locked"
- [x] Pins store raised `sqlite3.ProgrammingError` when used from another thread (the decay timer does this)
- [x] Fix: plain `sqlite3` connections (`myelin/sqlite.py`), every write in `with conn:`; `sqlite-utils` dependency removed — only `execute` was ever used
- [ ] Each write now commits (~1 ms). Consolidation of a very large store writes one edge at a time; batch it in one transaction if replay time becomes noticeable

### 4. `fix/agent-isolation` — stacked on `feat/schema-migrations`
- [x] Namespace semantics decided: recall with an `agent_id` returns that agent's memories plus shared ones; recall without one returns shared only. `Hippocampus.recall(agent_id=None)` still searches everything (benchmarks, maintenance)
- [x] Duplicate check was global: agent B's store was rejected against agent A's memory, and `overwrite=True` deleted A's memory — now scoped to the caller's namespace
- [x] Recall with no `agent_id` returned every agent's memories
- [x] Temporal search path ignored agent/project/scope filters
- [x] Pinned memories were injected into every recall regardless of agent/project
- [x] `MYELIN_AGENT_ID`: per-client default namespace, so identity comes from MCP config instead of the model remembering a parameter
- [x] `myelin import` dropped `agent_id`, turning private memories into shared ones on restore
- [x] README "Upgrade notes" entry for the behaviour change; commit marked breaking
- [ ] Not re-run: benchmark regression gate. Benchmarks call `Hippocampus.recall` with no `agent_id`, which builds the same filter as before; run it once before the 0.4.0 release

### 4b. `feat/memory-provenance` — follow-up to agent isolation
- [ ] Fill `source` from the MCP handshake's client name when the caller passes none, so shared memories carry where they came from
- [ ] `myelin reassign --source <client> | --from-agent <id> --to-agent <id>`: metadata-only move between namespaces (the route for "these shared memories turned out to belong to one agent")
- [ ] Hebbian links, the entity graph and gist search are still global across agents (ranking signals only; results are filtered). Decide whether they need namespacing — see "User/tenant isolation" under P2

### 4d. `fix/graph-entity-colours` — reported from the graph UI: every node looked like one entity type
- [x] Display bug, not storage: the page coloured `concept / person / project / tech / org / event`, but consolidation stores `concept / technology / person / organization / location / event / auto`. Every unmatched type fell back to the "concept" colour. Colour keys now match what is stored, the legend lists only types present, and a test fails if the two vocabularies drift
- [ ] Entity typing quality without the `ner` extra (the default install): people and organisations are never recognised — capitalised names are stored as `auto`, and anything in CAPS or CamelCase becomes `technology` (so `README`, `TODO` and `VS` are "technologies"). Options: a small stop-list for common all-caps words; resolve `auto` when the `ner` extra is present; document the `ner` extra as the way to get person/org typing
- [ ] `myelin/ui/graph.html` has no browser test; the page's JavaScript is only checked by a string-level test

### 5. `fix/temporal-production`
- [x] `session_date` was only set from a `YYYY/MM/DD` tag (benchmark format), so "3 days ago" recall and the recency boost never applied to ordinary memories. Done in `feat/schema-v3-session-date` (its own migration PR, per the rule): memories are dated by the day they were stored unless a date tag says otherwise; schema v3 backfills existing memories; the temporal boost uses the same date
- Consequence to watch: every production recall now gets the recency gradient (up to +10% for same-day memories, half-life `recency_half_life_days`=180). It was designed that way but had never been active outside benchmarks
- [x] Parse "yesterday" (±1 day, like "1 day ago"), "last week" (previous Monday–Sunday) and "last month" (previous calendar month). "today" is deliberately not parsed: it is too common a word to hang a +0.6 score boost on

### 6. `test/production-eval`
- [x] Production-shaped eval (`benchmarks/production/`): 34 memories and 37 queries through `do_store`/`do_recall` — broad shared scopes, two projects, two agents plus shared, no date tags, a long runbook, a corrected fact, a forgotten fact, a pin. Deterministic (two runs identical), ~3 min, no downloads; runs first in the regression gate with its own baseline. Baseline: R@1 89.2%, R@5 94.6%; every behaviour category is 100% except paraphrased questions
- [ ] Recall misses the scenario exposed (paraphrase category: R@1 60%, R@5 80%). Investigate before changing anything — each may be the scenario asking too much or a real ranking weakness:
  - "what happens when someone hammers the sign-in form" does not return the login rate-limit memory in the top 5 (no shared words with "five attempts per minute … 429")
  - "how do I undo a bad production release" ranks the rollback memory outside the top 5, behind the deploy overview and the long runbook
  - a long document's chunks crowd the top results for unrelated questions (the incident runbook ranks first for "rules for writing log lines")
- [ ] "yesterday" uses a ±1 day window, so everything stored today also gets the temporal boost; consider making it exactly the previous day
- [ ] Not validated against old releases: the scenario was not run on pre-0.4 code to confirm it fails there (old code no longer installs against current dependencies). Its categories mirror the regression tests that did fail before each fix
- [ ] A single conversation turn longer than `chunk_max_chars` is still stored as one chunk (tail not embedded); splitting it changes benchmark inputs, so measure before and after
- [ ] Larger smoke sample (currently 2 LongMemEval questions per category, so one flip moves a category 50 points)
- [ ] Benchmarks store through a public API instead of `hc._collection.add()` (see "Benchmark parity" below)

### 7. `refactor/memory-engine`
- [ ] Extract one engine class owning hippocampus, Hebbian tracker, thalamus and semantic network; MCP, CLI, UI and benchmarks become thin clients (today the engine is module globals in `mcp.py` and the CLI builds a bare `Hippocampus()`)
- [ ] Split the ~530-line recall into named stages that record each score contribution (delivers the "Recall audit trail" item below and a real `debug-recall`)
- [ ] Name the inline constants (`n * 3`, `min_weight=0.3`, `alpha * 0.5`, …) as settings

### 8. `ci/hardening`
- [ ] Test matrix for Python 3.11 / 3.12 / 3.13
- [ ] Coverage floor (`--cov-fail-under`, currently 84%)
- [ ] mypy in pre-commit; type-check `benchmarks/`
- [x] Dependabot (`uv` ecosystem + actions), so lockfile updates arrive as PRs and go through CI (done in `ci/test-latest-deps`)
- [x] `test-latest-deps` job, weekly and manual: `uv sync --upgrade --extra dev` then the unit suite, so CI tests what users actually install rather than the lockfile (done in `ci/test-latest-deps`). Not run per PR: Dependabot PRs already test each lockfile bump through the normal test job
- [ ] Scheduled-run caveats: GitHub disables schedules after 60 days without repo activity, and failure emails go only to the workflow's last editor — check the Actions tab when cutting a release
- [ ] Optional: a `--resolution lowest-direct` job to check the declared minimum versions still work
- [ ] ChromaDB has four open advisories with no patched release (GHSA-f4j7-r4q5-qw2c, GHSA-36p7-vc44-83pf, GHSA-2wm9-hf6c-p5cr, GHSA-xph7-9rjv-w5fr; all versions ≤ 1.5.9). All four are in the ChromaDB HTTP server (REST endpoint, auth/RBAC); Myelin uses only the embedded client, so they are allow-listed in the dependency review with that reasoning. Check for a fixed ChromaDB release and drop the allow-list entries then. Never add a code path that runs a ChromaDB server or `HttpClient` without revisiting this
- [ ] Local lint must match CI: run `ruff format --diff .` and `ruff check .` (whole repo — ruff 0.17 also formats Python code blocks in Markdown), not just the source directories
- [ ] After the first Dependabot PRs arrive: confirm the grouping is not too noisy and that `uv` lockfile PRs pass "Check lockfile is current"
- [ ] Fix the unclosed-SQLite `ResourceWarning`s in the test run
- [ ] Speed up the unit suite (~7–9 min for 650 tests): most tests load the embedding model again; share one per session
- [x] Flaky `tests/ui/test_graph.py::test_graph_html_served`: now waits for the port instead of a fixed 0.5 s (fixed in `fix/graph-entity-colours`)
- [ ] Stop tests reaching the Hugging Face Hub on model load (intermittent `client has been closed` errors under xdist); share one embedder per session or run offline
- [x] Add `CLAUDE.md` (project rules: commands, test scope, git/PR workflow, changelog, migrations, dependencies)
- [ ] PR-title check in CI (conventional-commit lint) so a mistyped or hidden-type title is caught before merge
- [ ] `tests/test_server.py` is a near-copy of `tests/test_mcp.py` (left over from the `server.py` → `mcp.py` rename); merge the handful of unique tests and delete it

### 9. `deps/upgrade`
- [x] `deps/refresh-lock`: `uv lock --upgrade` (125 packages; CI and the benchmark gate were testing torch 2.11 / transformers 5.5 / huggingface-hub 1.x while fresh installs get torch 2.15 / transformers 5.24 / huggingface-hub 2.5). Lint and mypy clean on ruff 0.17 and mypy 2.4; pre-commit ruff pin aligned. Full suite 666 passed; smoke benchmark gate identical to baseline (LME R@1/3/5 91.7%, LoCoMo R@5 86.1%, R@10 95.5%)
- [x] Optional extras capped like the runtime dependencies (`numpy<3`, `spacy<4`). `numpy` is only imported by `benchmarks/longmemeval/cache.py`; the `experimental` extra may be misnamed — revisit
- Policy on undeclared ML packages: `torch`, `transformers` and `huggingface-hub` stay undeclared. `sentence-transformers` owns their ranges and Myelin never imports them; the weekly newest-dependencies run covers them
- [x] `mcp` 1.27 → 2.x (`deps/mcp-2`, `mcp>=2.3,<3`): `FastMCP` → `MCPServer`, server now reports its version in the handshake
- [x] mcp 2.x runs sync tool handlers on worker threads, so tool calls can overlap: the `store` tool is serialised with a lock (count-before/after, cap eviction and the consolidation trigger assume one store at a time); every store class already has its own lock. Integration test fires overlapping store/recall/pin/decay calls
- [ ] mcp 2.x pulls in `opentelemetry-api`, `httpx2` and `truststore`. Tracing is a no-op unless the user configures an OpenTelemetry SDK; nothing to do unless install size becomes a complaint
- [ ] Recall still holds one lock for the whole pipeline, so overlapping recalls queue. Fine for one editor; revisit with `refactor/memory-engine` if concurrent agents become common
- [x] `sqlite-utils` 4: not upgraded — dependency removed in `fix/sqlite-persistence`
- [x] All runtime dependencies are on their newest major (1 Dec 2026). `chromadb` 1.5.9, `pydantic` 2.14.4 and `pydantic-settings` 2.16.3 are current within their caps. One PR per major: read its changelog/migration guide, raise the cap, run the suite; `sentence-transformers` 6 also needs the benchmark regression gate (embeddings must not shift)
- [x] `deps/sentence-transformers-6`: range widened to `>=5.0,<7`, lockfile on 6.3.0. Embeddings and reranker scores bit-identical to 5.7.0 on fixed inputs; full suite 666 passed; smoke gate identical to baseline. No code changes, no re-embedding needed
- [x] `myelin --version` (`feat/cli-version`)

After this, resume the roadmap below.

---

## P1 — Active work

### Background worker (async hot path)
Worker infrastructure exists; these operations still block store/recall:
- [ ] Move gist embedding to background worker (fire after store returns)
- [ ] Move Hebbian weight updates to background worker
- [ ] Move periodic dedup sweep to background worker
- [ ] Add idle detection — run consolidation/dedup only when no active requests

### Unbounded growth
- [ ] Periodic dedup sweep — find and merge near-duplicates that slipped past the gate
- [ ] ChromaDB HNSW compaction after large-scale deletes

### Embedding model migration
- [ ] Build migration tooling — lazy re-encode on access, bulk script, or dual-index — defer until model actually changes (detection + upgrade path already documented)

### Data integrity
- [ ] Soft-delete (tombstone) before hard delete in decay/forget — low risk, deferred from P0

---

## P2 — Queued

### MCP protocol completeness
- [ ] Add `list_memories(project, scope, memory_type, limit)` MCP tool — lets agents browse without a semantic query ("what do you know about me?")
- [ ] Tool annotations (MCP 0.9+): `readOnlyHint` on `recall`/`status`/`stats`/`health`; `destructiveHint` on `forget`/`decay_sweep`; `idempotentHint` on `pin_memory`/`unpin_memory`
- [ ] Structured error responses — `store` rejections should return `isError: true` in the MCP tool result, not `{"status": "rejected"}` with 200
- [ ] User/tenant isolation — `agent_id` is a soft filter today, not enforced at the collection boundary; a missing filter can leak across agents
- [ ] Streaming recall — defer until MCP SDK streaming is mainstream

### Recall quality (neuroscience-grounded)
- [ ] Fast familiarity reject gate — if all gist scores are below threshold, skip cross-encoder entirely (mirrors perirhinal "nothing here" signal)
- [ ] Salience scoring at store time — information density/specificity as a retrieval boost and decay resistance signal
- [ ] Encoding context (Tulving specificity) — store a lightweight situation embedding at encode time, boost matching context on recall
- [ ] Sleep replay — idle background thread replays recent episodes, strengthens cross-references, promotes recurring facts to semantic memory

### Recall latency (deferred optimizations)
- [ ] Query embedding cache (LRU ~1000) — low ROI since MCP queries are rarely identical, defer
- [ ] Cross-encoder gating — skip CE when top bi-encoder score > high-confidence threshold; defer until profiling confirms CE is bottleneck
- [ ] Cross-encoder opt-in per call (`thorough=true`) — changes API surface, defer
- [ ] Parallel bi-encoder + gist search, async CE refinement

### Observability
- [ ] Latency histograms per operation (store, recall, rerank, gist, embed)
- [ ] Silent rejection logging — amygdala gate rejects with reason code
- [ ] Recall audit trail — which signals (semantic, gist, Hebbian, temporal) contributed to final ranking
- [ ] Memory metrics as MCP resource (subscribable, not just tool-polled)

### Data management
- [ ] Export/import round-trip fidelity — verify numeric/timestamp fields (access_count, created_at, tags, parent_id) survive exact serialization
- [ ] Point-in-time backup (ChromaDB snapshot + SQLite `.backup()`)
- [ ] Memory versioning — keep history when a preference is overwritten

### Benchmark parity (benchmark ↔ production code paths)
- [ ] `store_precomputed()` public API on Hippocampus — benchmark currently bypasses `passes_gate()` and uses private `_collection.add()` directly
- [ ] Once `store_precomputed()` exists: gate check and classification granularity gaps close automatically
- [ ] Multi-agent isolation benchmark — store memories across N agent_ids, measure cross-contamination rate on recall
- [ ] p50/p95/p99 latency under concurrent load (simultaneous store + recall)
- [ ] LoCoMo temporal score wired into regression baseline

### Test coverage
- [ ] `test_amygdala.py` — test rejection *reasons* explicitly (too short, near-duplicate), not just pass/fail outcome
- [ ] Chunking boundary integration — store long doc, recall by mid-section content
- [ ] Pin immortality invariant — pinned memory meeting decay criteria must never be pruned
- [ ] Export/import field fidelity — numeric/timestamp fields survive round-trip
- [ ] `test_mcp_integration.py` tool list assertion — extend to cover `pin_memory`, `unpin_memory`, `decay_sweep`, `consolidate`, `stats`, `ingest`

---

## P3 — Research / future

### Vector index tuning
- [ ] Tune HNSW ef_construction (default 100) and M (default 16) against real data
- [ ] Evaluate IVF-PQ for 1M+ vector scale

### Model optimization
- [ ] ONNX runtime for bi-encoder (2-3× faster on CPU)
- [ ] INT8 quantized cross-encoder
- [ ] Shared memory model weights across server restarts (mmap)

### Integrations
- [ ] Obsidian import: end-to-end CLI test with a real vault; deduplication when re-importing an exported vault; map `[[wikilink]]` backlinks to `parent_id` or `scope`
- [ ] Logseq integration (same markdown format, slightly different graph conventions)
- [ ] GraphML / DOT export from neocortex for Gephi / yEd
- [ ] `get_graph` MCP tool — return entity graph as JSON for agent-side visualisation
- [ ] Obsidian plugin — live sync instead of periodic export
