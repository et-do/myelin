# Myelin — plan

What is in progress, what comes next, and the backlog. Finished work is not listed here: see `CHANGELOG.md` for what shipped and `git log` for the rest. Working rules live in `.claude/CLAUDE.md` and `CONTRIBUTING.md`.

## Where things stand (3 Dec 2026)

- **Released:** 0.6.0 (on PyPI, 3 Dec 2026).
- **On `main`, not yet released:** the regression gate split over parallel jobs (#107) with its own release workflow (#114); a cross-encoder with no preference no longer decides the ranking (#108); the unit suite in 2 minutes (#110); the PR-title check (#111); the entity graph rebuilt at server start and before `myelin graph` (#112); the repo's own MCP server for Claude Code (#113); agent instructions and examples (#115). The release PR for 0.6.1 is open.
- **Open branches:** `chore/remove-mcp-json-example` → `main` (contributor docs only). `feat/redact-credentials` → `main`: `store` blanks out credentials before a memory is written (item 1 below). Merging it turns the pending release into 0.7.0; merge the release PR first if 0.6.1 should go out as fixes only.

## Next up, in order

One branch and one PR into `main` per item.

1. **Secrets and personal data.**
   - On `feat/redact-credentials`: `store` blanks out credentials (token formats, private keys, passwords in URLs, labelled values) before the text is embedded or written; `MYELIN_SECRET_SCAN` = `redact` (default), `reject` or `off`. Measured on 31M characters of benchmark conversations and this repository's docs: no false positives, and five real credentials found in the public benchmark data.
   - Next, as its own PR: the way out and what is already stored. Scrub recall results with the same patterns, so a credential stored by an older version stops reaching agents straight away; and `myelin scan` to list memories that contain credentials (ids and kinds, never values) with `--redact` to rewrite them. Rewriting needs a way to replace a memory's text while keeping its id, dates, access count and pins, which `forget` + `store` does not; the session summary of the memory has to be rebuilt too.
   - Then, optional: patterns for personal data (email addresses, phone numbers, card numbers), off by default and switched on per deployment. Not names: they cannot be detected reliably, and remembering who owns what is the product working. Decided 4 Dec 2026: credentials are the tool's job by default, personal data is the deployer's decision.
   - Related: ChromaDB's `anonymized_telemetry` setting defaults to on. In 1.5.9 its sender is an empty function, so nothing is sent, but Myelin should switch the setting off explicitly so a ChromaDB upgrade cannot change that. Careful: two clients on one path with different settings raise an error, and the tests open their own clients.
2. **Paraphrased questions about short notes.** The production scenario scores 70% top-1 / 90% top-5 on them (60% / 80% before `fix/reranker-noise`); every other behaviour is 100%.
   - Fixed on `fix/reranker-noise`: when the cross-encoder scores every candidate as unrelated, its scores differ only by noise, and recall used to stretch that noise to the full 0-1 range and give it 60% of the final score. With `neocortex_min_spread` (default 8) a spread smaller than that is no longer stretched. The guard acts on half of the scenario's recalls but on 1 of 24 LongMemEval and 43 of 327 LoCoMo recalls, and the gate's LongMemEval and LoCoMo scores are unchanged.
   - Three questions still miss:
     - "how do I undo a bad production release": the right memory is now second (was sixth). The embedding search has it first by a small margin, and a one-point difference in cross-encoder score still tips it. It would take a guard near 16, which touches about 60% of the benchmark recalls; untested.
     - "who has to approve a pull request": the cross-encoder really does prefer the wrong memory (-0.4 against -9.3). That is not noise; only a different reranker model would change it.
     - "what happens when someone hammers the sign-in form": neither model connects it with "five attempts per minute". Known miss.
   - Lowering the cross-encoder's weight across the board is not the fix: at 0.3 the gate fails (LongMemEval R@1 91.7% → 83.3%, LoCoMo R@10 95.5% → 91.7%).
   - Left to try, each against the full gate: larger guard values; a reranker trained on short passages.
3. **Entity graph follow-ups.**
   - Fixed in #112: the graph is rebuilt when the server starts and before `myelin graph` draws. The every-50-stores trigger counts from process start, so a server restarted before 50 stores never consolidated; the maintainer's own graph still had every entity typed "auto", as 0.2 wrote them.
   - Seen in that graph: "VS Code Bridge Mode" becomes `code bridge mode` (the capitalised-name pattern skips the all-caps `VS`), headings such as "Decisions Made" become entities, and `CONTRIBUTING` is not on the marker-word list next to `README` and `CHANGELOG`.
   - Two-letter acronyms are noisy (`VS` from "VS Code"), and multi-word product names are not recognised without the `ner` extra.
   - `myelin stats` could list entities per type, so a question like "why is everything auto" does not need a SQL query.
4. **Recall internals.**
   - Done: the engine class (#102), recall split into named stages (#105), and the per-stage score record on `feat/debug-recall-steps`.
   - Left: name the inline constants as settings (`n * 3`, `min_weight=0.3`, `alpha * 0.5`, `0.1 * r_boost`, `top_n=5` / `top_n=8`), behaviour-preserving with the gate unchanged. The remaining reranker work (item 2) can be read off `debug-recall`: the "cross-encoder blend" line is where a correct short memory loses its lead.
   - To check a recall refactor in 3 minutes instead of 45: dump every result and score for the production scenario's queries before and after, and compare the files. Worth turning into a script under `benchmarks/` when it is needed a third time.
   - Recall holds one lock for the whole pipeline, so overlapping recalls queue.
5. **`feat/memory-provenance`.**
   - Fill `source` from the MCP handshake's client name when the caller passes none.
   - `myelin reassign --source <client> | --from-agent <id> --to-agent <id>`: metadata-only move between namespaces.
6. **`ci/hardening`** (each its own small PR).
   - Test matrix for Python 3.11 / 3.12 / 3.13 (CI runs 3.13 only).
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
- **The split regression gate (Dec 2026).** The full set passed on the 0.6.1 release PR in six jobs. Since `ci/release-gate-own-workflow` it lives in its own workflow that only runs on the release PR, so no other PR shows skipped rows for it. Still to see once: the smaller gate's three jobs on an ordinary PR that touches `myelin/`, and how long each shard takes (to tune the number of jobs).
- **A newly required check waits on PRs that were already open.** "PR title" became required after the 0.6.1 release PR was opened, so that PR showed "Expected — waiting for status" until its next update. Editing the PR's description triggers the check.

## Benchmarks and evaluation

- [ ] Larger smoke sample: 2 LongMemEval questions per category means one flip moves a category 50 points.
- [ ] A single conversation turn longer than `chunk_max_chars` is stored as one chunk (tail not embedded). Splitting it changes benchmark inputs, so measure before and after.
- [ ] Benchmarks write with `hc._collection.add()`; give them a public store path (see "Benchmark parity").
- [ ] The production scenario was never run against pre-0.4 code to confirm it fails there (old code no longer installs with current dependencies).

## Housekeeping on the maintainer's machine

- [ ] The working copy is still on the Windows drive (slow file access from the container). Move it to the WSL filesystem: fresh clone, copy `.env` and benchmark data across.
- [ ] Delete local leftovers: `.claude-backup/` and the old stash on `feat/core-unit-tests`. (`dist/`, 299 MB of builds from April 2026, was removed on 5 Dec 2026.)
- [ ] The repo's own `myelin` server (`.mcp.json`) is defined but not yet approved on the maintainer's machine, so Claude does not have its tools. The VS Code extension shows no prompt for it: approve it in `.claude/settings.local.json` (see CONTRIBUTING, "Trying your changes through a real client"), start a new conversation and check that `/mcp` lists it. Not yet confirmed to work that way in the extension. Then rebuild the dev container once so `~/.myelin-dev` becomes a volume that survives later rebuilds.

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
