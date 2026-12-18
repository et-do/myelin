# Myelin — plan

What comes next and what is open. Finished work is in `CHANGELOG.md` and `git log`, and the measurements behind a decision are in the PR that made it. Working rules: `.claude/CLAUDE.md` and `CONTRIBUTING.md`.

## Where things stand (17 Dec 2026)

- **Released:** 0.8.0 (7 Dec 2026).
- **On `main`, not yet released:** six fixes (`github-import --incremental` #142, the Obsidian round trip #144, agent namespaces through the file formats #145, note headers #146, a call that waits for another process says so #160, a path that cannot be used says so #161), the README's benchmark claims and numbers (#157, #163), and refactors without a change in behaviour.
- **Open branches:** `chore/trim-plan-and-rules` (this file and `.claude/CLAUDE.md` cut down), `ci/shared-setup` (the jobs share one set-up step).
- **Waiting for the maintainer:** which mechanisms leave recall (see the next section).

## What is shown about the product

First result right / an answer in the top five. Every configuration returns its best chunk of five different sessions or documents (15 to 17 Dec 2026, one run each, scratch scripts kept in the git-ignored `benchmarks/external/ablation/`):

| | LongMemEval_S, 54 | LongMemEval_M, 54 | LoCoMo, 302 | Forum duplicates, 300 | Production scenario, 37 |
|---|---|---|---|---|---|
| Plain embedding search | 46 / 53 | 34 / 47 | 130 / 239 | 86 / 161 | 32 / 34 |
| Plain search, re-ordered by the cross-encoder | 51 / 53 | 42 / 49 | 213 / 285 | 112 / 170 | 33 / 35 |
| Myelin | 51 / 54 | 42 / 49 | 212 / 285 | 102 / 162 | 34 / 36 |

LongMemEval_M has about 470 sessions (1.2M tokens) a question. The forum set is CQADupStack "programmers": 32,171 posts stored on disk through `store()`, 300 of its 876 queries. On all 500 LongMemEval_S questions the rows are 430 / 488, 473 / 496 and 470 / 497.

- **The cross-encoder is what works.** Taking it out of the pipeline costs 6, 81 and 20 first results on LongMemEval_S, LoCoMo and the forum set.
- **Nothing else shows an effect** beyond what two identical runs differ by (one to four questions), switched off one at a time: query variants, summaries, the entity graph's part in ranking, the topic and speaker boosts, session aggregation. The one exception is the date boost, which answers two of the scenario's four "last week" questions.
- **On the forum set those mechanisms cost accuracy and time:** plain search with the cross-encoder is right at the first result on 16 queries where the pipeline is not, and wrong on 6; query variants double the time of a recall.
- **Recall is slow on memories of forum-post size:** 8.6 s with the cross-encoder alone, 16.6 s for the pipeline, 0.2 s for plain search (8 CPU threads). Storing manages 3.3 posts a second with the embeddings already made, and the directory is 900 MB.
- **There is headroom to test an idea against:** a duplicate comes first for 37% of the forum queries at best, and LongMemEval_M's first result is right for 42 of 54.
- Not tested: the co-access boost, which needs a store with a history of use.
- The README's LongMemEval figure is "an answer in the top five", the lenient one: 324 of the 500 questions need two to six sessions, and plain search already scores 97.6% on it.
- Nothing can be compared with Mem0 or Zep: they publish answer accuracy, and their figures do not reproduce in independent runs.
- The product is not distinct as a category (Basic Memory, mcp-memory-service and MemPalace are local and need no LLM either). A position that could be defended once shown: the most accurate memory that needs no LLM and no network, with numbers anyone can reproduce.

## Order of work

1. **Decision, the maintainer's: which mechanisms leave recall.** Candidates on the evidence above: query variants, summaries, the topic and speaker boosts, session aggregation and the entity graph's part in ranking (the graph stays as a view). Each removal is its own PR through the gate.
2. **Evidence still to get, at the cost of machine time.**
   1. ConvoMem (facts that change, facts that have to be connected), scored on the conversations returned, so without an LLM: five personas running since 17 Dec.
   2. A benchmark of the real use: many more than 37 questions on short notes asked in other words, with a fact that changed and "last week" among them.
   3. BEAM or MemoryAgentBench, after reading them; both are judged by an LLM.
   4. The neighbours in the same harness: plain ChromaDB, mcp-memory-service, Basic Memory, MemPalace.
3. **A new mechanism is tried one at a time** against the sets with headroom (LongMemEval_M, the forum set, ConvoMem): completing a memory from a part of it, then a new value replacing an old one. It stays only if it shows there.
4. **Speed:** a recall with the cross-encoder in under a second on forum-sized memories, and a faster `store()`.
5. **Other decisions, the maintainer's:** which angle a report takes; whether to pay for an answer-accuracy run with a hosted model (about 1M input tokens for LongMemEval, 4M for LoCoMo), which is needed only to stand next to Mem0 and Zep.
6. **Write** a technical report. A "better than" claim only if 2.4 and an answer-accuracy run support it.

Still not shown by any of this: the tokens returned; short notes at scale; that an old value stays away after an update.

## Open items

Each is its own PR when its time comes. None is scheduled before the evidence above.

**Benchmarks and their tooling**
- The plain baseline lives in scratch scripts: put it into `benchmarks/`, let `score.py` report "every answer session", and show both beside our number in the README.
- The runs recall through the store, not through the engine that the MCP tool calls (which adds the co-access re-rank and pins), and on ChromaDB in memory. Run the gate through `MemoryEngine`, and a sample on a directory.
- The README's LoCoMo numbers are from April 2026; R@10 and R@20 there cover a third to all of a conversation, so report R@5.
- Two runs of the same code can differ by a question (one result's score moved from 0.499 to 0.552 between identical runs). The release gate has nine questions a type and five types at 100%, so one lost question fails it: if that happens without cause, it needs more questions per type.
- LoCoMo has no embedding cache; it is half of the gate's 75 minutes.
- The cross-encoder is faster in batches of 8 on long passages (3.6 s against 4.3 s for 120); a `perf:` change once it is measured on short memories.
- A conversation with short turns is stored as a chunk a message: a ConvoMem conversation of 7,000 characters becomes 42 chunks of 160 characters (median), each with a summary. `chunk_conversation` skips its topic-shift boundary for named speakers only.

**Several processes on one data directory**
- `myelin reindex` holds the turn while it embeds (a minute per 5,000 short memories); other processes give up after 60 seconds.
- Recall holds the turn through the cross-encoder, which needs nothing from ChromaDB.
- The server could check the index when it starts instead of at the first call.
- Checks nobody runs: two real servers on one directory; a directory damaged the crashing way by two old-release processes.

**The commands that move memories in and out as files**
- An import cannot change a memory: a corrected note is skipped as a duplicate, an extended one is stored beside the original.
- A store that imported its own vault with 0.8.0 or older holds second copies with a `> [!info] Context` block.
- `export-md` and `import-md` do their work inside the command, and four commands open `sync.db` themselves; the engine should own both.
- `import` counts differently from the other imports; `export` and `import` name no encoding (not UTF-8 on Windows).
- Starting `myelin` takes over a second before any command runs.

**Recall**
- Short notes asked about in other words: 70% top-1, 90% top-5. Three questions still miss; left to try are a larger `neocortex_min_spread` and a reranker trained on short passages. Lowering the cross-encoder's weight fails the gate.
- Inline constants (`n * 3`, `min_weight=0.3`, `alpha * 0.5`, `0.1 * r_boost`, `top_n`) should be settings; the ablation needs the switches.
- A recalled chunk can begin in the middle of a word, because the overlap starts at a character count.
- Entity graph: "VS Code Bridge Mode" becomes `code bridge mode`, headings become entities, two-letter acronyms are noisy. It has no effect on ranking in the ablation, so this matters for the view only.

**Secrets and personal data**
- Known limits: a credential cut by a chunk boundary; `tags`, `source`, `scope` and hand-made relations are not scanned; exports are written as stored; overwritten text can remain in the SQLite files.
- Optional patterns for personal data, off by default (decided 4 Dec 2026: credentials by default, personal data is the deployer's choice).
- Switch ChromaDB's `anonymized_telemetry` off explicitly.

**Structure and names**
- `Neocortex` is the cross-encoder and `store/neocortex.py` the entity graph; `HebbianTracker` owns a database but lives in `recall/`; `store/` holds text processing that stores nothing. The names touch every file: decide once, with the ablation's outcome.
- `store` still imports `memory_day` from `recall`; ChromaDB's objects are typed `Any`.
- The README has about 850 lines; decide what moves to `docs/`. The backlog below has some 40 entries; delete the ones nobody will build.
- MCP surface: tool annotations, `isError` on rejections, `"reason": null` in every store result.

**Provenance** (`feat/memory-provenance`): fill `source` from the MCP handshake's client name; `myelin reassign` to move memories between namespaces.

**CI**: Python 3.11 and 3.12 (CI runs 3.13 only); the whole suite on Windows (six files run there); a coverage floor; type-checking `benchmarks/`.

## To keep an eye on

- **On a ChromaDB major upgrade,** check again what the shared directory rests on: closing the last client drops the index and writes nothing, opening one replays the log (`lock.py`, `store/chroma.py`); how the index cache is sized against the open-file limit (`store/index_cache.py`); and the four server-side advisories allow-listed in `ci.yml`.
- One store per data directory per process, and a store in memory has to be closed: ChromaDB keeps its collections otherwise and slows down with each.
- A process still running 0.6.0 or older takes no turns and can damage the index; nothing detects it. The lock may not hold across machines on a network drive.
- Windows runs six test files only. Its job failed once without a cause in the change (#166, 15 Dec 2026); the test's name is in that run's log.
- A memory's day is the local day of the machine that stored it.
- `debug-recall` counts as an access. A negative similarity gets more negative under the multiplying boosts. The date boost is a nudge (+0.6), not a filter.
- The schema version covers the memory collection only; the SQLite stores and the summaries have none yet.
- `myelin/ui/graph.html` has no browser test.
- GitHub disables scheduled workflows after 60 days without activity. A newly required check waits on PRs that were already open.
- No automatic backup before an upgrade (decided Dec 2026): `myelin backup <folder>` is the manual step.

## Benchmarks and evaluation

- [ ] The production scenario depends on the day it runs: "what happened with search last week" returns one result more on a Monday, when "yesterday" is part of last week, and scores carry today's date. Compare before and after on the same day. Fixing the scenario's clock would remove that.
- [ ] Larger smoke sample: 2 LongMemEval questions per category means one flip moves a category 50 points.
- [ ] A single conversation turn longer than `chunk_max_chars` is stored as one chunk (tail not embedded). Splitting it changes benchmark inputs, so measure before and after.
- [ ] The production scenario was never run against pre-0.4 code to confirm it fails there (old code no longer installs with current dependencies).

## Housekeeping on the maintainer's machine

- [ ] Delete local leftovers: `.claude-backup/` and the old stash on `feat/core-unit-tests`. (`dist/`, 299 MB of builds from April 2026, was removed on 5 Dec 2026.)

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
- [ ] Memory versioning — keep history when a preference is overwritten

### Benchmark parity (benchmark ↔ production code paths)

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
