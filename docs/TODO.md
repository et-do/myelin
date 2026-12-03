# Myelin — plan

What is in progress, what comes next, and the backlog. Finished work is not listed here: see `CHANGELOG.md` for what shipped and `git log` for the rest. Working rules live in `CLAUDE.md` and `CONTRIBUTING.md`.

## Where things stand (3 Dec 2026)

- **Released:** 0.6.0, tagged on 3 Dec 2026 with everything up to #106. The tag starts the Publish workflow, which uploads to PyPI only after the full regression gate passes (about two hours); until then PyPI still serves 0.5.0.
- **On `main`, not yet released:** nothing.
- **Open branches:** `fix/reranker-noise` → `main`: see item 1.

## Next up, in order

One branch and one PR into `main` per item.

1. **Paraphrased questions about short notes.** The production scenario scores 70% top-1 / 90% top-5 on them (60% / 80% before `fix/reranker-noise`); every other behaviour is 100%.
   - Fixed on `fix/reranker-noise`: when the cross-encoder scores every candidate as unrelated, its scores differ only by noise, and recall used to stretch that noise to the full 0-1 range and give it 60% of the final score. With `neocortex_min_spread` (default 8) a spread smaller than that is no longer stretched. The guard acts on half of the scenario's recalls but on 1 of 24 LongMemEval and 43 of 327 LoCoMo recalls, and the gate's LongMemEval and LoCoMo scores are unchanged.
   - Three questions still miss:
     - "how do I undo a bad production release": the right memory is now second (was sixth). The embedding search has it first by a small margin, and a one-point difference in cross-encoder score still tips it. It would take a guard near 16, which touches about 60% of the benchmark recalls; untested.
     - "who has to approve a pull request": the cross-encoder really does prefer the wrong memory (-0.4 against -9.3). That is not noise; only a different reranker model would change it.
     - "what happens when someone hammers the sign-in form": neither model connects it with "five attempts per minute". Known miss.
   - Lowering the cross-encoder's weight across the board is not the fix: at 0.3 the gate fails (LongMemEval R@1 91.7% → 83.3%, LoCoMo R@10 95.5% → 91.7%).
   - Left to try, each against the full gate: larger guard values; a reranker trained on short passages.
2. **Entity graph follow-ups.** Two-letter acronyms are noisy (`VS` from "VS Code"), and multi-word product names are not recognised without the `ner` extra.
3. **Recall internals.**
   - Done: the engine class (#102), recall split into named stages (#105), and the per-stage score record on `feat/debug-recall-steps`.
   - Left: name the inline constants as settings (`n * 3`, `min_weight=0.3`, `alpha * 0.5`, `0.1 * r_boost`, `top_n=5` / `top_n=8`), behaviour-preserving with the gate unchanged. Then the reranker fix (item 1), which can now be read off `debug-recall`: the "cross-encoder blend" line is where a correct short memory loses its lead.
   - To check a recall refactor in 3 minutes instead of 45: dump every result and score for the production scenario's queries before and after, and compare the files. Worth turning into a script under `benchmarks/` when it is needed a third time.
   - Recall holds one lock for the whole pipeline, so overlapping recalls queue.
4. **`feat/memory-provenance`.**
   - Fill `source` from the MCP handshake's client name when the caller passes none.
   - `myelin reassign --source <client> | --from-agent <id> --to-agent <id>`: metadata-only move between namespaces.
5. **`ci/hardening`** (each its own small PR).
   - PR-title check, so a mistyped or hidden-type title is caught before merge (the cause of the 0.5.0 changelog gap).
   - Test matrix for Python 3.11 / 3.12 / 3.13 (CI runs 3.13 only).
   - Shorten the full regression gate (about two hours, and it runs after the release tag exists). Every LongMemEval question and LoCoMo conversation builds its own store, so they can be split across parallel CI jobs: each job runs a slice and uploads its results, and a last job scores them against the baseline. Six jobs should bring it to roughly 25 minutes with identical results. Running questions in parallel on one runner would gain little, because the models already use every core. Measure first how much of each question is spent embedding: `benchmarks/longmemeval/cache.py` can precompute those vectors, which may cut more than the split does. Agreed on 3 Dec 2026 as the next branch after the reranker fix, together with: run the full gate on the release PR, before the tag exists, so a release can no longer be tagged on GitHub and missing from PyPI; and look for the same kind of saving in the other CI checks.
   - Speed up the unit suite (~7 min): most tests load the embedding model again; share one per session. Also stops tests reaching the Hugging Face Hub (intermittent failures under parallel runs).
   - Coverage floor; mypy in pre-commit; type-check `benchmarks/`; unclosed-SQLite `ResourceWarning`s.
   - Optional: a lowest-allowed-versions job.

## Things to keep an eye on

- **`myelin/lock.py` (`DataDirLock`) is not used by the package.** Its docstring offers it to callers who want sole ownership of a data directory during a bulk import. Decide whether that is a supported utility (then document it in the README) or dead code (then delete it and `tests/test_lock.py`).
- **ChromaDB advisories.** Four open advisories with no patched release (GHSA-f4j7-r4q5-qw2c, GHSA-36p7-vc44-83pf, GHSA-2wm9-hf6c-p5cr, GHSA-xph7-9rjv-w5fr) are allow-listed in `ci.yml` because they are in ChromaDB's HTTP server and Myelin only uses the embedded client. Drop each entry when ChromaDB ships a fix; never add a server or `HttpClient` code path without revisiting.
- **Timezones.** A memory's day is the local day on the machine that stored it. A data directory shared across timezones therefore mixes local days; fine for one person, approximate for a distributed team.
- **`debug-recall` still counts as an access.** It calls the same recall as everything else, which raises `access_count` and `last_accessed` of the memories it returns, so diagnosing a query makes those memories look used. It does not reinforce co-access links or touch pins.
- **Multiplicative boosts on a negative similarity push it down.** Unrelated memories can have a slightly negative cosine similarity; "recent", "shares topic keywords" and the other multipliers then make the score more negative, not less. It only affects the tail of the candidates, and the cross-encoder blend rescales everything afterwards. Seen in `debug-recall` output.
- **Temporal boost is a nudge, not a filter.** A memory in the asked-for time window gets +0.6 on a 0–1 score, so a clearly better-matching memory from another day can still rank first.
- **Recency gradient.** Since 0.5.0 every recall gets up to +10% for same-day memories (180-day half-life). Designed that way, but previously only active in benchmarks.
- **Scheduled CI.** GitHub disables scheduled workflows after 60 days without repository activity, and failure emails go only to the workflow's last editor. Look at the Actions tab when cutting a release.
- **Dependabot.** Check the weekly grouped PRs are not too noisy; split the group if a failure is hard to trace.
- **Schema versioning covers the memory collection only.** When a SQLite store (Hebbian, pins, entity graph) or the gist collection first needs a layout change, version it with `PRAGMA user_version` from the same `migrate()` entry point.
- **`myelin/ui/graph.html` has no browser test.** Its JavaScript is only checked at string level.
- **The split regression gate is new in CI (Dec 2026).** Checked before merging: three slices run one after another locally give exactly the baseline scores, the unit suite passes with the Hugging Face Hub switched off, and the workflows pass `actionlint`. The workflows themselves only run for real on GitHub, so watch the first runs: a PR that touches `myelin/` should show three "Shard" jobs and a "Regression gate" job; the Release PR should show "Release gate" running the full set in six jobs; on every other PR "Release gate" should be skipped without blocking the merge. The ruleset change in `.github/main-protection.json` takes effect when it reaches `main`.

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
- [ ] Memory metrics as MCP resource (subscribable, not just tool-polled)

### Data management
- [ ] Export/import round-trip fidelity — `myelin import` re-stores content, so access counts, timestamps, pins and the entity graph are lost (project, scope, type, tags and `agent_id` survive)
- [ ] `myelin export` writes each record's keys in whatever order ChromaDB returns them, which changes between runs; sort them so two exports of the same data are byte-identical
- [ ] `myelin backup <dest>`: one command for the README's "back up first" step, which today means stopping every client and copying the folder by hand. SQLite `.backup()` gives a consistent copy of the three stores; ChromaDB's files have to be copied while nothing writes to them.
- Decided (Dec 2026): no automatic backup and no yes/no prompt when upgrading. Installing a new version runs none of our code; the first thing to open the data afterwards is usually an editor's MCP server, which has no terminal to ask on; and migrations are additive, idempotent and change metadata only, so an interrupted one is simply run again. Revisit when a migration first has to rewrite or delete stored values, or a ChromaDB major changes its on-disk format: that step should then take its own snapshot before it runs.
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
