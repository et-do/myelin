# Myelin — plan

What is in progress, what comes next, and the backlog. Finished work is not listed here: see `CHANGELOG.md` for what shipped and `git log` for the rest. Working rules live in `CLAUDE.md` and `CONTRIBUTING.md`.

## Where things stand (3 Dec 2026)

- **Released:** 0.5.0 (on PyPI).
- **On `main`, not yet released:** graph colours (#89), note markers (#97), consolidation rebuild (#98), local-day dating with schema v4 (#99), exact "yesterday" (#100), models load on first use (#101).
- **Release:** 0.6.0 is being held to batch more changes; the release PR stays open and updates itself. Its notes currently list two plan-only PRs (#95, #96) under Documentation; to drop them before releasing, add a `BEGIN_COMMIT_OVERRIDE` / `END_COMMIT_OVERRIDE` block with a `chore:` title to each merged PR's description.
- **Open branches, in merge order:**
  1. `refactor/memory-engine` → `main`: step (a) of item 3. `MemoryEngine` (`myelin/engine.py`) owns the stores and all operations; `mcp.py` is the transport layer; every CLI command and the dashboard run through one engine. `myelin stats` and `myelin graph` lost their own ChromaDB/SQLite readers and the second copy of the stats arithmetic. Output is unchanged; the one behaviour difference is that `myelin decay` now also cleans up co-access links of pruned memories, as the server's sweep already did.
  2. `docs/remove-phantom-worker` → `main` (stacked on 1): `docs/architecture.md` described a background worker, two settings and a `status` key that never existed. The section is gone, the two real settings (`decay_interval_hours`, `consolidation_interval`) say what they do, and the unused `BackgroundWorker` class and its tests are deleted.
  3. `refactor/recall-stages` → `main` (stacked on 2): step (b) of item 3, first half. Recall is split into named stages; the ones that work on a list of candidates are functions in `myelin/recall/stages.py` with their own tests. No result changes: 1,049 recall results across 185 queries are identical before and after, and the gate is unchanged.
  - Independent of the three: `chore/changelog-types` → `main` corrects which commit types CONTRIBUTING.md says reach the release notes.

## Next up, in order

One branch and one PR into `main` per item.

1. **Reranker vs short memories — investigated, no change made; needs a structural fix.** The production scenario scores 60% top-1 / 80% top-5 on paraphrased questions; every other behaviour is 100%.
   - Cause: in three of the four misses the embedding search ranks the right memory first and the cross-encoder (60% of the final score) demotes it, often in favour of chunks from a long document. Ablating every other ranking stage changes nothing. The fourth miss ("someone hammers the sign-in form" vs "five attempts per minute") is missed by both models and stays a known miss.
   - Lowering the weight is not the fix. At 0.3 the scenario improves (top-1 89.2% → 91.9%, top-5 94.6% → 97.3%) but the gate fails: LongMemEval R@1 91.7% → 83.3%, LoCoMo R@10 95.5% → 91.7%. Below 0.3 the scenario's "several results from one scope" case also breaks. The default stays at 0.6.
   - Ideas to test, each against the full gate: do not let the reranker demote a clear embedding-search winner (large margin over the runner-up); score a long document's chunks against the reranker separately from short notes; a reranker trained on short passages. Best done after recall is split into stages (item 3), when each score contribution can be seen.
2. **Entity graph follow-ups** (after `fix/entity-typing`, which stopped `TODO`/`README`-style markers becoming entities and documented the `ner` extra).
   - Existing graphs keep their junk nodes: consolidation only ever adds. Add `myelin consolidate --rebuild` (clear, then replay) — but relations asserted by hand through `store(relations=…)` live in the same tables and must survive it.
   - Every consolidation replays all memories and adds to each edge's weight again, so weights grow with the number of consolidations (it runs every 50 stores), not with real co-occurrence. Entities of forgotten memories also stay. A rebuild-style consolidation fixes both.
   - Two-letter acronyms are noisy (`VS` from "VS Code"); multi-word product names are not recognised without the `ner` extra.
3. **`refactor/memory-engine`.**
   - (a) One engine class owning the vector store, Hebbian tracker, pins and entity graph, with MCP, CLI, UI and the production scenario as clients — done on `refactor/memory-engine`.
   - (b) Recall split into named stages — done on `refactor/recall-stages`. Still to do: each stage records what it did to a score, and `debug-recall` prints that record instead of re-running parts of the pipeline (today it runs a second search and a second cross-encoder pass, which need not match what recall did). That is a `feat:` and also the "recall audit trail" in the backlog.
   - Name the inline constants (`n * 3`, `min_weight=0.3`, `alpha * 0.5`, …) as settings.
   - Remaining order of work: the score record and new `debug-recall` (b, second half); (c) constants as settings, behaviour-preserving with the gate unchanged. Then the reranker fix (item 1) on top.
   - A way to check a recall refactor in 3 minutes instead of 45: dump every result and score for the production scenario's queries before and after, and compare the files. Worth turning into a script under `benchmarks/` if (c) needs it again.
   - Recall holds one lock for the whole pipeline, so overlapping recalls queue.
4. **`feat/memory-provenance`.**
   - Fill `source` from the MCP handshake's client name when the caller passes none.
   - `myelin reassign --source <client> | --from-agent <id> --to-agent <id>`: metadata-only move between namespaces.
5. **`ci/hardening`** (each its own small PR).
   - PR-title check, so a mistyped or hidden-type title is caught before merge (the cause of the 0.5.0 changelog gap).
   - Test matrix for Python 3.11 / 3.12 / 3.13 (CI runs 3.13 only).
   - Speed up the unit suite (~7 min): most tests load the embedding model again; share one per session. Also stops tests reaching the Hugging Face Hub (intermittent failures under parallel runs).
   - Coverage floor; mypy in pre-commit; type-check `benchmarks/`; unclosed-SQLite `ResourceWarning`s.
   - Optional: a lowest-allowed-versions job.

## Things to keep an eye on

- **`myelin/lock.py` (`DataDirLock`) is not used by the package.** Its docstring offers it to callers who want sole ownership of a data directory during a bulk import. Decide whether that is a supported utility (then document it in the README) or dead code (then delete it and `tests/test_lock.py`).
- **ChromaDB advisories.** Four open advisories with no patched release (GHSA-f4j7-r4q5-qw2c, GHSA-36p7-vc44-83pf, GHSA-2wm9-hf6c-p5cr, GHSA-xph7-9rjv-w5fr) are allow-listed in `ci.yml` because they are in ChromaDB's HTTP server and Myelin only uses the embedded client. Drop each entry when ChromaDB ships a fix; never add a server or `HttpClient` code path without revisiting.
- **Timezones.** A memory's day is the local day on the machine that stored it. A data directory shared across timezones therefore mixes local days; fine for one person, approximate for a distributed team.
- **Temporal boost is a nudge, not a filter.** A memory in the asked-for time window gets +0.6 on a 0–1 score, so a clearly better-matching memory from another day can still rank first.
- **Recency gradient.** Since 0.5.0 every recall gets up to +10% for same-day memories (180-day half-life). Designed that way, but previously only active in benchmarks.
- **Scheduled CI.** GitHub disables scheduled workflows after 60 days without repository activity, and failure emails go only to the workflow's last editor. Look at the Actions tab when cutting a release.
- **Dependabot.** Check the weekly grouped PRs are not too noisy; split the group if a failure is hard to trace.
- **Schema versioning covers the memory collection only.** When a SQLite store (Hebbian, pins, entity graph) or the gist collection first needs a layout change, version it with `PRAGMA user_version` from the same `migrate()` entry point.
- **`myelin/ui/graph.html` has no browser test.** Its JavaScript is only checked at string level.

## Benchmarks and evaluation

- [ ] Larger smoke sample: 2 LongMemEval questions per category means one flip moves a category 50 points.
- [ ] A single conversation turn longer than `chunk_max_chars` is stored as one chunk (tail not embedded). Splitting it changes benchmark inputs, so measure before and after.
- [ ] Benchmarks write with `hc._collection.add()`; give them a public store path (see "Benchmark parity").
- [ ] The production scenario was never run against pre-0.4 code to confirm it fails there (old code no longer installs with current dependencies).

## Housekeeping on the maintainer's machine

- [ ] The working copy is still on the Windows drive (slow file access from the container). Move it to the WSL filesystem: fresh clone, copy `.env` and benchmark data across.
- [ ] Delete local leftovers: `.claude-backup/`, `dist/`, and the old stash on `feat/core-unit-tests`.

---

# Roadmap backlog

Longer-term items, not yet scheduled.

## P1 — Active work

### Background worker (async hot path)
There is no worker today: an unused `BackgroundWorker` class was removed in December 2026 because nothing called it. Consolidation runs inside every Nth store and costs about 0.04 s per 1,000 memories on a default install, so it does not need one yet; with the `ner` extra it runs spaCy over every memory and will be the first thing worth moving. These operations still block store/recall:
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
- [ ] Hard tenant isolation — `agent_id` namespaces are enforced in every recall, dedup and pin path (0.4.0), but they are filters on one collection, not separate stores. Hebbian links, the entity graph and gist search are still shared across agents as ranking signals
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
- [ ] Export/import round-trip fidelity — `myelin import` re-stores content, so access counts, timestamps, pins and the entity graph are lost (project, scope, type, tags and `agent_id` survive)
- [ ] `myelin export` writes each record's keys in whatever order ChromaDB returns them, which changes between runs; sort them so two exports of the same data are byte-identical
- [ ] Point-in-time backup (ChromaDB snapshot + SQLite `.backup()`)
- [ ] Memory versioning — keep history when a preference is overwritten

### Benchmark parity (benchmark ↔ production code paths)
- [ ] `store_precomputed()` public API on Hippocampus — benchmark currently bypasses `passes_gate()` and uses private `_collection.add()` directly
- [ ] Once `store_precomputed()` exists: gate check and classification granularity gaps close automatically
- [ ] p50/p95/p99 latency under concurrent load (simultaneous store + recall)
- [ ] LoCoMo temporal score wired into regression baseline

### Test coverage
- [ ] `test_amygdala.py` — test rejection *reasons* explicitly (too short, near-duplicate), not just pass/fail outcome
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
