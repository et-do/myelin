# Myelin — plan

What is in progress, what comes next, and the backlog. Finished work is not listed here: see `CHANGELOG.md` for what shipped and `git log` for the rest. Working rules live in `.claude/CLAUDE.md` and `CONTRIBUTING.md`.

## Where things stand (15 Dec 2026)

- **Released:** 0.8.0 (7 Dec 2026): `myelin reindex`; recall and store no longer fail with "Nothing found on disk" on Windows and macOS; a directory that 0.6.0 or older damaged is reported and not searched. `CHANGELOG.md` has the list.
- **On `main`, not yet released:** a call that gives up waiting for another Myelin process says so, in MCP clients and on the command line (#160), and a command that is handed a file or folder it cannot use says so in a line (#161). A LongMemEval run from the embedding cache stores with `store()` and only looks the vectors up, and closing an in-memory store frees it (#162). The README's LongMemEval numbers are those of 13 Dec 2026, run through the real store path: 99.4% R@5 (#163). Both benchmark runners build the entity graph with the server's consolidation step, and the gate's full baseline is saved again (#164). A data directory written by a release is opened by the checkout in a CI job of its own (#166). Four fixes to the commands that move memories in and out as files: `github-import --incremental` skips the commits it has read (#142), a vault written by `obsidian-export` is imported as the memories it was written from (#144), a memory that belongs to one agent keeps its namespace through `export-md`, the Obsidian vault and `ingest` (#145), and `import-md` and `ingest` read a note's header whole (#146). Also the command line as a package (#143), the store as three classes (#137, #140, #141) and the Obsidian exporter as a function per note and page (#149) and the store path and `debug-recall` split into their steps (#150), the counts behind `myelin stats` as a module of their own (#151), the context boosts of recall as stage functions (#152) and every function brought within ruff's default size limits (#154, #155, #156, #158), no change in behaviour. The README says what its benchmark numbers measure and no longer claims to beat GPT-4o-based systems (#157). The LongMemEval embedding cache keeps the summaries and refuses itself when chunking or summarising has changed since it was built (#159); it was rebuilt on 12 Dec 2026.
- **Open branch:** `test/upgrade-newest-release` (the upgrade check uses the newest release only; this plan update).

## Direction and order of work (14 Dec 2026)

The question on 14 Dec 2026 was whether this is a novel, validated system that a white paper could present as better than its competitors. Not yet. This section says why, what order of work follows, and what a paper would need. Claims about other projects come from search summaries of that day unless marked "read".

**What is shown, and what it is worth**

- Shown: 497 of 500 at R@5 on LongMemEval_S, retrieval at session level, through the real store path (#162, #163).
- On the measure we publish, the embedding model alone gets nearly all of it. Measured in our own harness on 14 Dec 2026, 500 questions, each system returning its best chunk of five different sessions, which is what Myelin returns. Plain search is the question's vector against the same chunks from the same model and nothing else.

  | | first result right | any answer session in five | every answer session in five |
  |---|---|---|---|
  | Plain search | 430 | 488 | 434 |
  | Plain search, its best 120 chunks put in order by the cross-encoder | 473 | 496 | 464 |
  | Myelin | 470 | 497 | 462 |

  The published figure, "any answer session", is the lenient one: 324 of the 500 questions need two to six sessions, and it counts one of them as a hit. Plain search scores 97.6% on it, so it proves little (MemPalace's 96.6% is the same kind of number: verbatim text in ChromaDB with its default model, `all-MiniLM-L6-v2`, the model Myelin uses; [analysis](https://arxiv.org/abs/2604.21284), read). Asking for every session the answer needs separates plain search from the rest: 434 against 462 and 464. All of it on the questions the ranking was tuned on, from one run.
- On this dataset the difference is earned by two standard parts and one rule: a wide pool of candidates from the embedding search, a cross-encoder to put them in order, and one result per session. That alone matches the whole pipeline on all three measures (the middle row). The summaries, the dates, the entity graph and the context boosts add nothing that can be measured here, on the questions they were tuned on. They do move categories at the first result: five preference questions gained (19 to 24 of 30), four multi-session ones lost. And the graph changed no result at all on the gate's LoCoMo questions when it was built another way (303 of 303 lists identical, 14 Dec 2026). LongMemEval asks nothing about "last week", scopes, agents or pins, so this says the mechanisms are unproven, not that they are useless: C2 and C3 have to show it either way.
- Nothing can be compared with Mem0 or Zep. They publish answer accuracy (Mem0 92.5% on LoCoMo and 94.4% on LongMemEval, self-reported), and those figures do not reproduce elsewhere: one paper's own runs give Mem0 64.4, Zep 43.2 and Letta 31.6 on LongMemEval ([Leto](https://arxiv.org/pdf/2611.33005)). LoCoMo itself is disputed: [errors in 6.4% of its answer key and a lenient judge](https://penfieldlabs.substack.com/p/we-audited-locomo-64-of-the-answer), and a plain filesystem agent at 74%. One more self-reported number adds nothing; a careful one would stand out.
- The product is weakest where it is used. An editor stores short notes and asks about them in other words: the production scenario scores 70% top-1 there (item 5), and it has 37 queries. LongMemEval's long chat sessions are not that.
- Not measured at all: more than 1,000 memories, and cost or latency next to anyone else.

**How far the benchmark runs can be trusted** (asked on 15 Dec 2026)

- *Do they measure the product?* The storing does: every session goes through `store()`, a run from the cache gave the same result lists as a live run on 58 questions, and the entity graph is the server's. The recalling goes through the store's `recall`, not the engine's, which the MCP tool calls: the engine also re-ranks by what was recalled together before (Hebbian) and puts pinned memories first. On a fresh store both should do nothing, which no run has checked, and in a store that has been in use they change the order, which nothing measures. The store is ChromaDB in memory, not a directory. The benchmark hands over each session's date and id and the question's date.
- *Are the numbers right?* They are what the code returned, scored by a set comparison a test covers. All 500 questions have their answer sessions in their haystack. Thirty are abstention questions, each with one session that holds the nearby fact; without them the figures are the same to a tenth of a point. Each figure is one run, and two runs can differ by a question. The plain-search rows come from scratch scripts that are not in the repository.
- *Are they useful?* As a gate against getting worse, yes. As proof of value, only a little (C1).
- To close the gaps: run the gate through `MemoryEngine` (the layout rule asks for that anyway) and on a directory for a sample; put the plain baseline into `benchmarks/`; run the 500 a second time and state the difference.

**Is the product distinct?**

- Not as a category. Local memory servers for MCP that need no LLM exist: Basic Memory (Markdown files), [mcp-memory-service](https://pypi.org/project/mcp-memory-service/) (local ONNX embeddings and a graph, read), MemPalace. There are hosted ones (Mem0, Supermemory; Graphiti needs a graph database and an LLM key), and every editor now has a memory of its own, each one a silo (Claude Code's files, Copilot's on GitHub's side, Cursor's rules).
- Nothing Myelin does is impossible elsewhere. What it combines: re-ranking with a cross-encoder on the CPU, recall that understands dates, several editors on one directory at once without losing data, credentials blanked out on the way in, a namespace per agent, a recall gate on every PR and numbers published with their caveats. That is quality of execution.
- A position that could be defended once it is shown: the most accurate memory that needs no LLM and no network, with numbers anyone can reproduce. The first half has a start (the measured gain over plain search); both need the evidence of phase C.

**Order of work: fixes that protect data, then evidence, then decisions, then features, then writing**

- **A. Finish what is in flight.** The benchmarks build the entity graph as the server does, and the gate's baselines are saved again (`chore/benchmark-consolidation`).
- **B. Checks and fixes that protect data and installs.** Small, and before anything that brings users. From item 2: the upgrade from a release (done, #166), then two real servers on one directory. Then a release of what is on `main`, when the maintainer decides. No other fix or feature from the list below comes before C.
- **C. Evidence that costs machine time only** (about five hours for one configuration on LongMemEval_S):
  1. Ask of each benchmark what it shows about the thing being built, before running more of them. The thing: a local store that finds context again without an LLM, so that an assistant's context window stays small and what it learned survives the session and the tool. Held against that, LongMemEval and LoCoMo are worth keeping as a gate against getting worse and for the one comparison that exists, and they fall short as proof of value:
     - *The right thing first, in few tokens.* They count a hit among five results. What keeps a context window small is the first result and the size of what comes back. Report R@1 and the number of tokens returned until the answer is in them.
     - *More than a window holds.* A LongMemEval_S question has about 50 sessions, some 115,000 tokens: a current model can read all of it, so finding the session shows nothing about saving context ([a paper argues the first 150 conversations need no retrieval](https://arxiv.org/html/2511.10523v1)). LongMemEval_M and BEAM go beyond a window.
     - *What an editor stores.* Short notes and decisions, asked about in other words. Neither dataset has them; the production scenario has 37 questions (C3).
     - *A fact that changed.* The new value has to come back and the old one must not. LongMemEval's knowledge-update questions only ask for the session; MemoryAgentBench tests forgetting.
     - *Dates, agents, size, cost.* "Last week", one agent's memories kept from another's, 50,000 memories, milliseconds per call on a CPU and no tokens spent: partly in the production scenario, otherwise nowhere.
  2. The ablations. Measured on LongMemEval_S (above): plain search, and in part plain search with the cross-encoder. `benchmarks/longmemeval/score.py` should report "every answer session" next to "any", and the README should show both with the plain baseline beside them; the gate keeps "any", which moves less between runs. Next: the same two on the production scenario and on LoCoMo, where dates, scopes, agents and pins are asked about and LongMemEval asks about none of them; then each mechanism switched off in turn inside the pipeline. This decides what is ours and what goes. It needs the switches of item 7. The scripts so far are scratch files; the baseline belongs in `benchmarks/` so that the README can show it next to our number.
  3. A benchmark of the real use: many more than 37 questions on short notes, asked in other words. Item 5 is measured here.
  4. Harder and unseen data: LongMemEval_M (500 sessions a question), LoCoMo on today's code, and one of the newer sets after reading them ([MemoryAgentBench](https://arxiv.org/html/2507.05257v3), BEAM).
  5. Size and cost: 10,000 and 50,000 memories, and latency on a real directory (both in item 2).
  6. The neighbours in the same harness, same questions and scoring: plain ChromaDB, mcp-memory-service, Basic Memory, MemPalace.
- **D. Decisions, with C's results** (the maintainer's): which mechanisms stay, and the ones that earn nothing are removed (items 3 and 6 wait for this); which angle; whether to pay for an answer-accuracy run with a hosted model (about 1M input tokens for LongMemEval, 4M for LoCoMo), which is needed only to stand next to Mem0 and Zep.
- **E. Features, chosen in D.** Candidates, by how well they fit where the field is moving: provenance (item 8; [two](https://arxiv.org/pdf/2608.29606) [papers](https://arxiv.org/pdf/2605.30771) of 2026 are about it), changing and forgetting a memory (an import cannot change one today), recall of short notes (item 5). Items 1, 4, 7 and 9 are done when they block something.
- **F. Write.** A technical report. A "better than" paper only if C6 and an answer-accuracy run say so.

**Angles a report could take** (C decides which)

1. Memory without an LLM in the loop: no model call on write or read, CPU only, nothing leaves the machine; accuracy for its cost. Needs C5, C6 and probably the answer-accuracy run.
2. What actually helps retrieval: the ablation as the result, mechanisms that do not help included.
3. Measuring memory honestly: our own cache measured another store for months, identical runs differ, published numbers do not reproduce. Others write audits already (the LoCoMo audit, [HEAMS](https://arxiv.org/pdf/2611.20144)), so this is a section, not the report.

## Next up, in order

One branch and one PR into `main` per item. The order between the items is the one in "Direction and order of work" above; their numbers are names, not ranks.

1. **Several processes on one data directory: what is left.** Until `fix/shared-data-directory` a process never saw what another one stored, and two that both wrote could erase each other's vectors (found on 5 Dec 2026; every release up to 0.6.0 has it). Now they take turns; "Things to keep an eye on" says how. Each of these is its own PR:
   - `myelin reindex` holds the turn while it embeds: about a minute per 5,000 short memories, during which the other processes' calls wait and give up after 60 seconds. Reading the text in one turn, embedding outside it and swapping the collections in during a second turn (if nothing changed meanwhile) would cut the wait to seconds.
   - The server could look at the index when it starts and log damage then, instead of at the first recall or store.
   - Recall holds the turn for its whole pipeline, including the cross-encoder, which needs nothing from ChromaDB. Giving the turn back before reranking would let another process in sooner. Measure first: a recall takes about 0.2 seconds.
   - Two processes that store in turns each reload the index before every call (0.1 seconds at 5,000 memories, 0.5 at 30,000). Fine for editors, slow for two imports at once. Only worth work if somebody does that.
2. **Checks nobody runs yet.** Listed on 6 Dec 2026, after the worst bug so far (vectors lost between processes, in every release) was found by trying `myelin backup` by hand and not by a test or a benchmark. The gate shows that recall did not get worse; none of these is covered by it. Each is its own PR, most valuable first:
   - **Upgrade from a release**, done (#166): `tests/upgrade` fetches the newest release from PyPI (its code only, on the checkout's dependencies), lets it store six notes the way the MCP server does, with a pin and a recall, and opens the directory with the checkout. Checked: the schema is the checkout's, every note and every chunk is there and found by a question, one agent's note stays with that agent, a password does not come back from recall, the pin survives, and the directory takes a new memory and a backup that opens. It needs PyPI and 40 seconds, so it is a CI job of its own ("Upgrade from a release") and not part of the plain suite. It has found no bug. What it is for: the PR that next changes what is stored, a migration, or how a directory is opened gets checked against what the last release really wrote, before that change is released. #166 also ran 0.5.0, the last release with an older schema; that passed (its version 3 was migrated, and a password it had written to disk as it was did not come back from recall), and was taken out again on `test/upgrade-newest-release`: a fixed old release only re-checks a migration that has shipped, and stops running when a dependency moves on, as 0.4 already has. Not covered: the dependencies a user had at the time (ChromaDB's own files are written by today's version), Windows, and a directory that two processes of an old release wrote at once (the damaged-index entry below).
   - **The README's benchmark numbers are from April 2026** (v0.1; LongMemEval_S 500 questions, LoCoMo 1,986; commits `de9cc64`, `df9b6fc`). The gate runs 54 and 304 of them. Add a workflow, started by hand, that runs the full sets in shards; run it before a release that changes recall and put the numbers in the README. What the numbers are worth, looked at on 11 Dec 2026:
     - They are retrieval recall at session level. The field's headline figure for both datasets is answer accuracy with one model answering and one judging (Mem0 and Zep publish that), so nothing here can be compared with those systems. MemPalace is the one project that publishes the same metric; the README called its 96.6% "GPT-4o-based" although it is from its raw mode without any LLM, and claimed to beat GPT-4o-based systems on that basis. Corrected on `docs/benchmark-claims`, which also says in the README what the numbers do not show.
     - There is no held-out set: the ranking (31 settings in `config.py`) was developed against the same questions that are reported. `longmemeval_m_cleaned.json` (500 sessions per question instead of about 50) is downloaded by the data script and used by nothing; running it once would be a harder test on haystacks the tuning never saw, though the questions are the same. A split of the 500 questions into a tuning and a reporting half would be the cleaner fix from here on.
     - LoCoMo conversations have 19 to 32 sessions, so R@10 and R@20 retrieve from a third to all of them. Report R@5 only, or score at the level of turns.
     - To be comparable with other systems Myelin would need an answer-accuracy run: a fixed model answers from the recalled memories and a judge marks it, as the LongMemEval and LoCoMo papers do. That costs API calls on every run and measures the answering model too. The maintainer decides whether it is wanted.
     - Nothing in `myelin/` is written for a benchmark, the scoring code is plain, and the gate's 54-question subset still scores 98.2% R@5: the numbers are real, the framing was the problem.
     - How long a run takes on the dev machine (4 cores, 8 threads), measured on 13 Dec 2026: one LongMemEval_S question takes 32 seconds with the embedding cache and 65 to 80 without. Of the 32, 3 go into the entity network, about 18 into storing the 50 sessions (10 of them into writing summaries, the rest into some 600 small writes to ChromaDB) and 10 into the recall (two cross-encoder calls with 120 passages of about 240 tokens and one with 20, at 28 passages a second). The 500 questions took five hours on one machine (36 seconds a question on average, 31 for the first fifty and 36 for the last: something still grows a little during a run), and the gate's 54 take about half an hour.
     - A run from the embedding cache measured another store than a user has, in two ways, found on 12 Dec 2026. The cache was stale: built on 11 April, it held the vectors of April's summaries while a run wrote each summary again with today's code (113 of 120 sampled summaries no longer matched their vector). And rebuilt, it was still loaded by a loader of the benchmark's own (`load_embedded`), which wrote one summary per session where `store()` also writes one per chunk (51 summaries instead of 528 for one question), looked for no duplicate and blanked out no credential; it had done so since the first commit, and a backlog entry here said so without anyone connecting it to the numbers. On the gate's 58 questions both ways found an answer in the top five for the same questions, but 26 result lists differed in order and scores by up to 0.12. A run of the 500 questions scored 497 at R@5 that way: a number of a store nobody has, so it is not published. CI stores each session live and was never affected; how the README's April numbers were made is not known. Since #162 there is one way to run: every session goes through `store()`, and the cache is a lookup in front of the embedding model by the digest of the text (`CachedEmbedder`). It cannot be stale, and it cannot differ from a live run; it can lack a text, which is then embedded during the run. Checked on the 58 questions against the live run: the same result list for all 58 and the same number of chunks stored, with scores within 0.0013. `load_embedded` and its record type are gone from the store.
     - The 500 questions, run on 13 Dec 2026 through `store()` (the code of #162, which stores and ranks as 0.8.0 does): R@1 470 (94.0%), R@3 491 (98.2%), R@5 497 (99.4%), NDCG@5 96.8%. April's run had 456, 490 and 491. The three questions missed at five are `d6233ab6` (preference), `9aaed6a3` (multi-session) and `eac54add` (temporal); two of them were missed in April too. These are in the README since `docs/longmemeval-numbers`, without an R@10 row (a run retrieves five) and with LoCoMo still marked as April's. The cache is built with `uv run python -m benchmarks.longmemeval.cache benchmarks/longmemeval/data/longmemeval_s_cleaned.json`: about four hours, one reading and summarising the 19,195 sessions and three embedding their 395,000 texts.
     - The benchmarks no longer build an entity graph of their own. Both runners built one from whole sessions before anything was stored, with the regex names only; since `chore/benchmark-consolidation` they store and then call `replay()`, the server's consolidation step, which reads the stored chunks. Compared on 14 Dec 2026 on the full gate's questions, `main` against the branch: no hit changed. LongMemEval, 54 questions: 51, 53 and 54 at R@1, R@3 and R@5 both times, 53 result lists identical. LoCoMo, 304 questions: 90.5% at R@5 and 97.5% at R@10 both times, every list identical to ten places. The production scenario does not use the graph and is unchanged. So the graph has no visible effect on what either benchmark returns, whichever way it is built (see "Direction"). What stays the benchmark's doing, and is said in the README: a session's date is handed over as a tag, its id as the scope, and the question's date as the day of the recall.
     - The release gate's full baseline was saved again on 14 Dec 2026, from the branch's run. The one of 5 May was below what the code scores and disagreed with itself (overall R@5 98.2%, its per-type figures adding up to 51 of 54), and had no "temporal" category for LoCoMo. Now: LongMemEval 94.4%, 98.1% and 100% at R@1, R@3 and R@5; LoCoMo 90.5% at R@5 and 97.5% at R@10. The smoke baseline did not move. One thing to watch on the next Release PR: with nine questions a type, one question is eleven points, and five types now stand at 100% at R@5, so a single lost question fails the gate. That is what it is for, but two runs of the same code can differ by a question (item 3); if the gate turns red for that, it needs more questions per type, not a looser threshold.
     - The gate's LongMemEval part uses the embedding cache where one exists (CI has none and embeds as before): the full gate took 75 minutes that way, 95 without. Half of what is left is LoCoMo's two conversations, which embed live; LoCoMo needs a cache of its own texts, since the builder reads LongMemEval's layout only.
     - Seen while timing, for the recall-constants item (7): summarising costs a store about 16 ms a chunk (0.2 seconds for a session of ten chunks, more than its other steps together once the vectors are there), and the summary of a chunk of six sentences or fewer is the chunk without its speaker labels, so the summary index holds nearly the same text and vector a second time. The benchmark's old loader ran without the per-chunk summaries and found an answer for the same 58 questions, in another order. Whether they earn their cost has not been measured.
     - The cross-encoder is faster in small batches on long passages: 120 passages took 3.6 seconds in batches of 8, 4.3 in the default 32 and 8.3 in one batch, because a batch is padded to its longest passage. Four threads are as fast as eight on this machine. Scores moved by at most 0.000002 between settings. A `perf:` change to `recall/reranker.py`, once it is measured on short memories as well.
     - Answers judged by a local model instead of a paid one: possible, since any server that speaks the OpenAI API (Ollama, llama.cpp) can answer from the recalled memories and judge the answer. Checked on 11 Dec 2026: the dev container has no GPU and no such server is reachable from it. On its CPU a 7-billion-parameter model would need about a minute per question, so roughly nine hours for LongMemEval and a day and a half for LoCoMo (an estimate, not measured); with a GPU on the host about an hour. Either way the score is that model's accuracy: fine for our own before and after, not comparable with what others publish using GPT-4o or GPT-5 as answerer and judge, and a small judge is less reliable. A figure meant for comparison needs one run with a hosted model, about one million input tokens for LongMemEval and four million for LoCoMo.
   - **Two real servers on one directory.** The shared-directory tests run two stores with a stand-in embedding model. Nothing runs two `myelin serve` processes with the real models, the three SQLite stores and the decay timer against one directory (`tests/test_mcp_integration.py` starts one).
   - **Latency on a real directory.** The weekly latency job uses in-memory ChromaDB, which takes no turn and never reloads, and nothing compares its numbers with the week before. Add a case on a directory on disk and one for the first call after another process stored. The README's latency table is from the same April run. Measured on 11 Dec 2026 while timing the benchmarks: on a store of 458 chunks of about 900 characters one recall spent 20 to 25 seconds in the cross-encoder on the dev machine (three probes, up to 120 candidates each), against the README's 134 ms on short memories. Measure recall by passage length and store size, and decide from that how many candidates a probe should re-rank (`recall_over_factor` is 8).
   - **Size.** Nothing goes past 1,000 memories. Measure 10,000 and 50,000 once: store rate, recall latency, index reload, backup time, memory use.
   - **A directory that two real old-release processes damaged.** The tests put older index files back, which gives the quiet kind of damage (memories not found). The kind that makes ChromaDB crash was only produced by hand (see "A vector index damaged by 0.6.0 or older"); a test for it needs a fixture directory and a subprocess.
   - Platforms and Python versions are under item 9. Coverage is 95% (8 Dec 2026, local run), lowest in `mcp.py` (77%); the command line went from 73% to 95% when every command got a test.
3. **A sweep before more features.** Read-only review first, findings listed here, then one PR per change. A `refactor:` must leave recall results identical (compare every result and score for the production scenario's queries before and after).
   - Layout and naming. Known so far:
     - `Neocortex` is the cross-encoder (`recall/reranker.py`, settings `neocortex_*`), while `store/neocortex.py` is the entity graph (`SemanticNetwork`): one name, two things.
     - `HebbianTracker` owns a database file but lives in `recall/activation.py`; `store/` also holds text processing that stores nothing (`amygdala`, `chunking`, `entorhinal`, `prefrontal`, `redaction`, `consolidation`).
     - `background.py` holds one class; `scripts/` holds one file.
     - The package sits at the repository root. Decide between that and a `src/` layout once, and write down why.
     - The brain-region names are the product's vocabulary. Decide whether every module keeps one or whether helpers get plain names; `docs/architecture.md` should carry the mapping either way.
   - Structure, measured on 7 Dec 2026:
     - `Hippocampus` was one class of 1,441 lines and 39 methods doing five jobs. It is three classes now: `Hippocampus` (`store/hippocampus.py`: storing, forgetting, reading back; 545 lines, 24 methods), `ChromaStore` (`store/chroma.py`: the ChromaDB connection, the turns between processes, the damage check, reindex; 361 lines) and `RecallPipeline` (`recall/pipeline.py`; 770 lines, 12 methods). The pipeline's scoring and gist injection are split since `refactor/recall-scoring`: the four context boosts are functions in `recall/stages.py` beside the later stages, and the module is down to 725 lines. `_recall_single` (100 lines) and `_multi_probe` (81) are what is left; item 7 names the inline constants.
     - `store` and `recall` imported each other. Recall is built on the store now. What `store` still takes from `recall`: `memory_day` from `recall/time_cells.py` (in `records.py` and `migrations.py`; it belongs with the store or in a module of its own), and `Hippocampus` builds its `RecallPipeline` with an import inside its constructor, because `Hippocampus.recall` is the public way in. Moving that method's home is part of the naming question.
     - The command line was one file of 1,022 lines whose `main` declared every command's arguments in 252 lines. It is a package now (`myelin/cli/`): a command is a function with its name and arguments in the decorator above it, and it takes the data directory from the engine it is handed instead of the global settings.
     - 9 of 386 functions are longer than 60 lines; the longest are `_multi_probe` 81, `cmd_github_import` 81, `MemoryEngine.recall` 80 and `MemoryEngine.debug_recall` 79.
     - Tests and benchmarks reached the store's private attributes (`_collection`, `_client`, `_summaries`) in 42 places. Since `refactor/public-record-access` they use `update_metadata` and `dump`, and the benchmarks store with `store()`; what is left is in the store's own tests (11 places) and in `benchmarks/profile_recall.py`, which times the steps of a recall one by one through the store's internals.
     - ChromaDB's objects are typed `Any` in `hippocampus.py` and `chroma.py`, so mypy checks nothing in the code that broke most often.
     - Growth is capped: every function is within ruff's defaults (50 statements, a complexity of 10; `PLR0915` and `C901`, no exemptions), and `tests/test_code_size.py` caps a module of the package at 760 lines (`engine.py`, 758), a number that only goes down. On 9 Dec 2026 the worst function had 159 statements and a complexity of 54, and the longest module 1,441 lines. (`SLF001`, private member access, is on for the package and the benchmarks.)
   - Left of the structure work: the names (above), which touch every file. Any `refactor:` in the recall or store path is checked by calling the old and the new functions side by side in one process on the same inputs; a benchmark script by driving the old and the new `main` with stand-ins for the models.
   - The commands that move memories in and out as files, found on 8 Dec 2026. No test ran `export`, `ingest`, `obsidian-export`, `obsidian-import` or `github-import` through the program; now every command has one (`tests/test_cli_transfer.py`), and writing them found two bugs. Each entry is its own PR:
     - An import cannot change a memory. Measured on 9 Dec 2026 with `obsidian-import`: a note in which one word was corrected is skipped as a near-duplicate, and a note with a sentence added is stored next to the original. The note's `id` is written by the exporter and ignored by the importer. Replacing the memory with that id would need a decision on what happens to its dates, pins and links.
     - A store that imported its own vault with 0.8.0 or older holds second copies of its memories, each with a `> [!info] Context` block at the end of its text. Nothing removes them. Since `fix/obsidian-round-trip` an export of such a store imports as clean text, in which the copies count as duplicates.
     - `export-md` and `import-md` read and write their files inside the command, while the other formats have an adapter in `integrations/`. Four commands open the record of incremental runs (`sync.db`) themselves; by the layout rule the engine should own it.
     - `import` counts a memory as imported only when it was stored, the other imports also when it replaced one. `export` and `import` open their JSON file without naming an encoding, which on Windows is not UTF-8.
     - Importing `myelin.cli` takes more than a second before any command runs, most of it in pydantic (`config`, `models`) and in `myelin.recall`, which the engine imports. Not measured carefully yet.
   - What is in the repository but belongs to one person, checked on 9 Dec 2026. The 183 tracked files hold no credential, no personal path or address, and nothing that `.gitignore` excludes (`.claude-backup/` was never committed: it is ignored, and a copy of what `~/.claude` already holds). For the maintainer to decide: the section "Housekeeping on the maintainer's machine" at the end of this file is about one machine and could live in the git-ignored `CLAUDE.local.md`; `.devcontainer/devcontainer.json` installs extensions that the checks do not need (two assistants, an IDE bridge, three viewers), which VS Code can install per user instead (`dev.containers.defaultExtensions`); `.dockerignore` has had no Dockerfile beside it since April 2026; and the two screenshots in the README show 9 of the server's 11 tools.
   - Recall scores are not exactly the same from one run to the next of the same code, measured on 10 Dec 2026 with the production scenario and six LongMemEval instances (206 results, each with its ranking steps). Which results come back and their order never changed, and the production scenario's 176 results were identical every time. But in one LongMemEval instance per pair of runs, four or five scores differed at the cross-encoder blend, by up to 0.0008 between two runs of unchanged code and by 0.000007 between two runs with the same hash seed; the cross-encoder's own score for those results was the same to the last digit, so the pool of candidates it was normalised over must have differed. Not pinned down (the vector search is approximate, and the runs were under different load). Two consequences: a refactor of the recall path is checked by calling the old and the new functions side by side in one process on the same inputs, not by comparing two runs; and the benchmark gate's scores can move by that much without any change. On 13 Dec 2026 a larger case turned up on a store filled session by session with `store()`: one LongMemEval question run six times with the same code gave its third result 0.499 five times and 0.552 once, the other four results within 0.002, and in a run of 58 questions one pair of results 0.0003 apart changed places. So a full benchmark run can differ from the next by a question at R@1, and the README should say its numbers are from one run. The likely cause is the vector index, which ChromaDB builds with several threads; not confirmed.
   - The MCP surface: tool annotations (`readOnlyHint`, `destructiveHint`) and `isError` on rejections, both in the backlog below; `"reason": null` in every store result.
   - The README has about 800 lines. Decide what moves to `docs/`.
   - The backlog below has 43 unscheduled entries. Delete the ones nobody will build.
   - Items 7 (recall constants) and 9 (CI hardening) are part of this sweep.
4. **Secrets and personal data: what is left.** Credentials are handled on the way in, on the way out and on disk (#117, #118, #119). Measured on 31M characters of benchmark conversations and this repository's docs: no false positives, and five real credentials found in the public benchmark data.
   - Known limits: a credential cut in two by a chunk boundary is not recognised; `tags`, `source`, `scope` and relations asserted by hand are not scanned; exports are written as stored, so scan before exporting; text that was overwritten can remain inside the SQLite files.
   - Optional patterns for personal data (email addresses, phone numbers, card numbers), off by default and switched on per deployment. Not names: they cannot be detected reliably, and remembering who owns what is the product working. Decided 4 Dec 2026: credentials are the tool's job by default, personal data is the deployer's decision.
   - ChromaDB's `anonymized_telemetry` setting defaults to on. In 1.5.9 its sender is an empty function, so nothing is sent, but Myelin should switch the setting off explicitly so a ChromaDB upgrade cannot change that. Careful: two clients on one path with different settings raise an error, and the tests open their own clients.
5. **Paraphrased questions about short notes.** The production scenario scores 70% top-1 / 90% top-5 on them (60% / 80% before `fix/reranker-noise`); every other behaviour is 100%.
   - Fixed on `fix/reranker-noise`: when the cross-encoder scores every candidate as unrelated, its scores differ only by noise, and recall used to stretch that noise to the full 0-1 range and give it 60% of the final score. With `neocortex_min_spread` (default 8) a spread smaller than that is no longer stretched. The guard acts on half of the scenario's recalls but on 1 of 24 LongMemEval and 43 of 327 LoCoMo recalls, and the gate's LongMemEval and LoCoMo scores are unchanged.
   - Three questions still miss:
     - "how do I undo a bad production release": the right memory is now second (was sixth). The embedding search has it first by a small margin, and a one-point difference in cross-encoder score still tips it. It would take a guard near 16, which touches about 60% of the benchmark recalls; untested.
     - "who has to approve a pull request": the cross-encoder really does prefer the wrong memory (-0.4 against -9.3). That is not noise; only a different reranker model would change it.
     - "what happens when someone hammers the sign-in form": neither model connects it with "five attempts per minute". Known miss.
   - Lowering the cross-encoder's weight across the board is not the fix: at 0.3 the gate fails (LongMemEval R@1 91.7% → 83.3%, LoCoMo R@10 95.5% → 91.7%).
   - Left to try, each against the full gate: larger guard values; a reranker trained on short passages.
6. **Entity graph follow-ups.**
   - Fixed in #112: the graph is rebuilt when the server starts and before `myelin graph` draws. The every-50-stores trigger counts from process start, so a server restarted before 50 stores never consolidated; the maintainer's own graph still had every entity typed "auto", as 0.2 wrote them.
   - Seen in that graph: "VS Code Bridge Mode" becomes `code bridge mode` (the capitalised-name pattern skips the all-caps `VS`), headings such as "Decisions Made" become entities, and `CONTRIBUTING` is not on the marker-word list next to `README` and `CHANGELOG`.
   - Two-letter acronyms are noisy (`VS` from "VS Code"), and multi-word product names are not recognised without the `ner` extra.
   - `myelin stats` could list entities per type, so a question like "why is everything auto" does not need a SQL query.
7. **Recall internals.**
   - Done: the engine class (#102), recall split into named stages (#105), and the per-stage score record on `feat/debug-recall-steps`.
   - Left: name the inline constants as settings (`n * 3`, `min_weight=0.3`, `alpha * 0.5`, `0.1 * r_boost`, `top_n=5` / `top_n=8`), behaviour-preserving with the gate unchanged. The remaining reranker work (item 5) can be read off `debug-recall`: the "cross-encoder blend" line is where a correct short memory loses its lead.
   - To check a recall refactor in 3 minutes instead of 45: dump every result and score for the production scenario's queries before and after, and compare the files. Worth turning into a script under `benchmarks/` when it is needed a third time.
   - Recall holds one lock for the whole pipeline, so overlapping recalls queue, since the shared-directory fix across processes too (see item 1).
8. **`feat/memory-provenance`.**
   - Fill `source` from the MCP handshake's client name when the caller passes none.
   - `myelin reassign --source <client> | --from-agent <id> --to-agent <id>`: metadata-only move between namespaces.
9. **`ci/hardening`** (each its own small PR).
   - Test matrix for Python 3.11 / 3.12 / 3.13 (CI runs 3.13 only).
   - The whole suite on Windows (three test files run there now).
   - Coverage floor; mypy in pre-commit; type-check `benchmarks/`; unclosed-SQLite `ResourceWarning`s.
   - Optional: a lowest-allowed-versions job.

## Things to keep an eye on

- **The Windows job failed once without a cause in the change.** On #166's commit `ef24523` (15 Dec 2026) "Data directory on Windows" ended red after 260 seconds instead of its usual 140; the same tree passed on `main` minutes later. Which test it was is in that run's log, which needs a login to read. If it happens again, that test waits for another process somewhere and the wait is too short for a slow runner.
- **A store in memory has to be closed.** ChromaDB keeps every in-memory collection of a process until it is deleted, and each one slows down the stores made after it: a benchmark question took 32 seconds at the start of a run and 65 after 58 questions (13 Dec 2026). `ChromaStore.close()` deletes an in-memory store's collections, and the LongMemEval runner closes each question's store. The tests build hundreds of in-memory stores per worker and close none; whether closing them makes the suite faster has not been measured.
- **No automatic backup before an upgrade (decided Dec 2026).** `myelin backup <folder>` is the manual step. Nothing asks or copies by itself: installing a new version runs none of our code, the first thing to open the data afterwards is usually an editor's MCP server with no terminal to ask on, and migrations are additive, idempotent and change metadata only, so an interrupted one is simply run again. Revisit when a migration first has to rewrite or delete stored values, or a ChromaDB major changes its on-disk format: that step should then take its own snapshot before it runs.
- **How `myelin backup` stays consistent.** It takes a turn like every other process (next entry), so none of them writes during the copy. For processes of older releases, which do not take turns, it also holds the write lock of ChromaDB's database while it copies the index files, and copies them again if they changed meanwhile. That rests on ChromaDB saving its index files before it records the save in its database (traced with 1.5.9; 833 backups taken while another process wrote all opened complete). Re-check the order when ChromaDB's major version changes.
- **How processes share a data directory (`myelin/lock.py`, `ChromaStore.turn`).** ChromaDB's embedded client assumes it is alone: it loads the vector index once, never applies what another process writes, and saves its own copy over the files every 1000 records. So every operation on ChromaDB holds a lock file (`myelin.lock`), and a process that finds another one changed vectors closes its ChromaDB client and opens it again before it does anything.
  - Rests on, measured with ChromaDB 1.5.9: closing the last client on a directory drops the index from memory and writes nothing; opening one loads the files and replays the log. Re-check both when ChromaDB's major version changes; `tests/store/test_shared_directory.py` runs two real processes past an index save.
  - Every code path that touches the collections must be inside `ChromaStore.turn`, with `changes_vectors=True` when it adds, replaces or removes vectors and `searches=True` when it queries the index. The benchmarks reach into `_collection` directly; they run alone on their own directory.
  - One store per directory per process. ChromaDB shares one index copy between all clients of a process, so a second store (or one dropped without `close()`) keeps it from reloading; the store raises an error then instead of going on with a stale copy.
  - A process running 0.6.0 or older does not take turns. The README tells users to restart every client after an upgrade; nothing detects one that was not.
  - The lock is `flock` / `msvcrt.locking`. Across machines on a network filesystem it may not hold, which is why the README now says one machine at a time for a shared drive.
  - Windows: CI runs the lock, backup, shared-directory, reindex and damaged-index tests there (job "Data directory on Windows"). Nothing else of the suite has ever run on Windows.
- **ChromaDB's index cache and the open-file limit (`myelin/store/index_cache.py`).** Found on 7 Dec 2026 through the Windows job, reproduced on Linux by lowering `ulimit -n`; ChromaDB 1.5.9.
  - ChromaDB caches each open collection's vector index. The cache has (open-file limit // 5) entries in 64 shards. Windows allows 512 files and macOS starts processes with 256, so a shard holds one index or none. When a store's two collections share a shard, which depends on their ids and so is fixed per data directory, each write to one pushes the other out. An index pushed out before its first save (1,000 writes) is gone from memory, and the next search raises "Error creating hnsw segment reader: Nothing found on disk".
  - Measured: 7 of 250 new directories failed at a limit of 512 and 5 of 250 at 256, on their second operation; none at 640 or above. Linux usually starts with 1024.
  - What Myelin does: `make_room()` raises the limit ChromaDB reads (to 4096, or 2048 on Windows) before a store opens its first client.
  - It rests on how ChromaDB sizes the cache (`chromadb/api/rust.py`, `rust/cache/src/foyer.rs`). The test reads ChromaDB's `hnsw_cache_size`; when a ChromaDB upgrade breaks it, look at the sizing again.
  - Read from ChromaDB's source, not measured: a write to a collection rebuilds its pushed-out index from the log, which keeps every record until the index is saved, so nothing is lost for good. In between, a search fails if the index was never saved and otherwise misses what was added since the last save. What an affected directory looks like after months of use was not looked at; `myelin status` would show missing vectors.
- **A vector index damaged by 0.6.0 or older (`myelin/store/reindex.py`).** Measured on 6 Dec 2026 by running processes that take no turns, as those releases did, with ChromaDB 1.5.9.
  - How it happens: one editor stores; another, which has had the directory open for a while, only recalls. Recall writes access counts, and after enough of them ChromaDB saves the second editor's copy of the index, which lacks the first one's memories. Neither editor sees an error. Two editors that both store, or one that forgets, fail loudly in the other (`Error finding id`) and left the directory whole in every run.
  - What it looks like: memories the database lists but the index has no vector for. They are never found. A search for some dozens of results raises `Error finding id`, and one for as many results as there are records ended the process (heap corruption inside ChromaDB). Recall asks for exactly that on a small store.
  - What Myelin does: before a process first searches or changes the index it reads every vector back (about a second per 20,000 records, for each of the two collections). If any is missing, recall, store and forget raise `DamagedIndexError`, `status` says so, and `myelin reindex` rebuilds both collections from the text. The verdict is kept for the life of the process; a process that found damage looks again after another one changed the index.
  - Not covered: an index with vectors for records the database no longer has. No run produced one.
  - `reindex` builds each collection beside the old one and swaps them by renaming; a store that opens finishes or undoes an interrupted swap (`finish_interrupted`). ChromaDB leaves a deleted collection's index directory on disk, so `reindex` removes the old ones itself, and only when the directory holds nothing but Myelin's two collections. It closes its ChromaDB client first: ChromaDB keeps those files open and Windows does not delete open files (the Windows job caught that). If another running process still has them open they stay until the next reindex.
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

- [ ] The production scenario depends on the day it runs: "what happened with search last week" returns one result more on a Monday, when "yesterday" is part of last week, and scores carry today's date. Compare before and after on the same day. Fixing the scenario's clock would remove that.
- [ ] Larger smoke sample: 2 LongMemEval questions per category means one flip moves a category 50 points.
- [ ] A single conversation turn longer than `chunk_max_chars` is stored as one chunk (tail not embedded). Splitting it changes benchmark inputs, so measure before and after.
- [ ] The production scenario was never run against pre-0.4 code to confirm it fails there (old code no longer installs with current dependencies).

## Housekeeping on the maintainer's machine

- [ ] Delete local leftovers: `.claude-backup/` and the old stash on `feat/core-unit-tests`. (`dist/`, 299 MB of builds from April 2026, was removed on 5 Dec 2026.)
- [x] The repo's own `myelin` server (`.mcp.json`) works in Claude Code since 5 Dec 2026: approved in `.claude/settings.local.json`, and a new conversation stored and recalled a memory through it. A conversation that was already open picks it up after `Developer: Reload Window` (confirmed the same day). The "Start" link VS Code shows inside `.mcp.json` belongs to VS Code's own agent feature and fails with "session runtime has not been created"; it is not needed.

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

### Recall results
- [ ] A recalled chunk can begin in the middle of a word ("atements, both set by benchmark scripts", "st `noqa` on the size rules is gone"): the overlap between two chunks starts at a character count. Seen in the dev server's results on 14 Dec 2026. Starting the overlap at a word or sentence changes what is stored and embedded, so it needs the gate.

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
