# Myelin — Production Roadmap

> Items without a checkbox are resolved. Open items are `[ ]`. Deferred items note the reason.

---

## Work plan — in order, one branch per item

From the November 2026 repo review. Each branch is squash-merged to `main` via PR.
Every bug fix lands with a regression test that fails before the fix.

### 0. Environment (no branch)
- [ ] Push all branches, then move the working copy from the Windows drive to the WSL filesystem (fresh clone, copy `.env` and benchmark data across)
- [ ] Merge the open 0.3.1 release PR (ships the stale reranker import fix)
- [ ] Delete local leftovers: `.claude-backup/`, `dist/`, merged branches `feat/graph-ui` and `docs/release-please-config`, stash on `feat/core-unit-tests`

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

### 4. `fix/agent-isolation`
- [ ] **Decision needed:** what an empty `agent_id` means on recall (proposed: shared namespace only)
- [ ] Duplicate check is global: agent B's store is rejected against agent A's memory, and `overwrite=True` deletes A's memory — scope the check to the same `agent_id`
- [ ] Recall with no `agent_id` returns every agent's memories, contradicting the tool docstring
- [ ] Temporal search path ignores agent/project/scope filters
- [ ] Pinned memories are injected into every recall regardless of agent/project filter

### 5. `fix/temporal-production`
- [ ] `session_date` is only set from a `YYYY/MM/DD` tag (benchmark format); derive it from `created_at` so temporal boost and recency work for ordinary memories
- [ ] Parse "yesterday", "last week", "last month"

### 6. `test/production-eval`
- [ ] Production-shaped eval: memories stored through `do_store` with domain scopes, several agents, no date tags; wired into the regression gate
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
- [ ] Dependabot (pip + actions)
- [ ] Fix the unclosed-SQLite `ResourceWarning`s in the test run
- [ ] Speed up the unit suite (~7–9 min for 650 tests): most tests load the embedding model again; share one per session
- [ ] Flaky `tests/ui/test_graph.py::test_graph_html_served` (connection refused under load: it waits a fixed time for the server thread instead of for the port)
- [ ] Stop tests reaching the Hugging Face Hub on model load (intermittent `client has been closed` errors under xdist); share one embedder per session or run offline
- [ ] Add `CLAUDE.md`

### 9. `deps/upgrade`
- [ ] Refresh `uv.lock` (7 months stale)
- [ ] `mcp` 1.27 → 2.x as its own PR; then `huggingface-hub` 2.x and `mypy` 2.x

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
