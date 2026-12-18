# Changelog

## [0.8.1](https://github.com/et-do/myelin/compare/v0.8.0...v0.8.1) (2026-12-18)


### Bug Fixes

* a call that gives up waiting for another Myelin process says so, in MCP clients and on the command line ([#160](https://github.com/et-do/myelin/issues/160)) ([d616e2d](https://github.com/et-do/myelin/commit/d616e2d195ffc418c250a3428e9e1e90182cc3ad))
* a command that is handed a file or folder it cannot use says so in a line instead of a traceback ([#161](https://github.com/et-do/myelin/issues/161)) ([fd6fe35](https://github.com/et-do/myelin/commit/fd6fe3520be91936fc8152407fdaaf55f1d436fe))
* a memory that belongs to one agent keeps its namespace through export-md, the Obsidian vault and ingest instead of coming back shared ([#145](https://github.com/et-do/myelin/issues/145)) ([d89639e](https://github.com/et-do/myelin/commit/d89639e3b1961797d842477fc351dca5efc111ae))
* a vault written by obsidian-export is imported as the memories it was written from, so importing it into its own store no longer stores them a second time ([#144](https://github.com/et-do/myelin/issues/144)) ([745692d](https://github.com/et-do/myelin/commit/745692d10cb206d4b33381c4ef6665dae97664fd))
* github-import --incremental skips the commits it has read instead of reading every commit again ([#142](https://github.com/et-do/myelin/issues/142)) ([1fb6ea2](https://github.com/et-do/myelin/commit/1fb6ea2cc785e2ce2a327c8f2fbdf2e327559cd7))
* import-md and ingest read a note's header whole: a key left empty no longer takes the next line as its value, and a list of tags is no longer cut to its first item ([#146](https://github.com/et-do/myelin/issues/146)) ([c01c58c](https://github.com/et-do/myelin/commit/c01c58ca22831b9ba01e7300349cf1042e4649e2))


### Documentation

* the README says what its benchmark numbers measure and no longer claims to beat GPT-4o-based systems ([#157](https://github.com/et-do/myelin/issues/157)) ([2f7ca60](https://github.com/et-do/myelin/commit/2f7ca60aa3ffb2130d7c44c297a669b5677aa41e))
* the README's LongMemEval numbers are from a run of 13 Dec 2026 through the real store path: 99.4% R@5, 94.0% R@1 ([#163](https://github.com/et-do/myelin/issues/163)) ([a605bbc](https://github.com/et-do/myelin/commit/a605bbc01ad3c46ed4c00ef45853cfd20006a313))


### Code Refactoring

* benchmarks and tests read and write the store's records through public operations instead of its internals ([#137](https://github.com/et-do/myelin/issues/137)) ([3a18cba](https://github.com/et-do/myelin/commit/3a18cba3b7a4839e44fa5f70432a410ae065dacc))
* storing a memory and printing a recall's breakdown are each split into their steps, and the size limits go down ([#150](https://github.com/et-do/myelin/issues/150)) ([f139992](https://github.com/et-do/myelin/commit/f1399924e5af28ca540b5cd38394f1a4bd54507f))
* the ChromaDB connection, the turns between processes, the damage check and reindex are a class of their own ([#140](https://github.com/et-do/myelin/issues/140)) ([d68db8b](https://github.com/et-do/myelin/commit/d68db8b9cdfdad57cea1daeb23a29dd282d5ccdc))
* the command line is a package, each command with its arguments above its function ([#143](https://github.com/et-do/myelin/issues/143)) ([f976a83](https://github.com/et-do/myelin/commit/f976a83cea35c8b4bb846dc25087b6d59917df61))
* the context boosts of recall are stage functions and gist injection is split into its steps; the size limits go down to a complexity of 14 and 770 lines ([#152](https://github.com/et-do/myelin/issues/152)) ([a23cf05](https://github.com/et-do/myelin/commit/a23cf059b7a20b77eed5171e4e3256f0a5707abb))
* the counts behind myelin stats are a module of their own and the command prints section by section; the size limits go down to a complexity of 16 and 840 lines ([#151](https://github.com/et-do/myelin/issues/151)) ([5e2e7ee](https://github.com/et-do/myelin/commit/5e2e7ee8f1169e8f37588ded73d628404e53545e))
* the engine's store, its debug-recall report and the parser of date phrases are split into their steps; the size limits go down to a complexity of 13 and 760 lines ([#154](https://github.com/et-do/myelin/issues/154)) ([ce00050](https://github.com/et-do/myelin/commit/ce00050e6fa101eec0ae02fec8b3917b6451d913))
* the last functions over ruff's default size limits are split or gone, gist injection is a module of its own, and the custom limits are removed ([#158](https://github.com/et-do/myelin/issues/158)) ([24b6557](https://github.com/et-do/myelin/commit/24b65571ee13aa4e6c77066593295010922ad94e))
* the main of the regression gate and of the LongMemEval runner are split into their steps; the size limits go down to 55 statements and a complexity of 11, with nothing exempt ([#155](https://github.com/et-do/myelin/issues/155)) ([33f3ac6](https://github.com/et-do/myelin/commit/33f3ac690d5d19df304b624d0642643e45003ade))
* the Obsidian exporter writes a note, each index page and the root index in a function of its own ([#149](https://github.com/et-do/myelin/issues/149)) ([3642b99](https://github.com/et-do/myelin/commit/3642b99b366b9b602783d5b60f813026e5a6077a))
* the recall pipeline is a class of its own in recall/, built on the store ([#141](https://github.com/et-do/myelin/issues/141)) ([81694a5](https://github.com/et-do/myelin/commit/81694a5321e0db75f374c8def262d304a4a86ead))
* the three GitHub importers and the embedding-cache builder are split into their steps; three functions are left over ruff's default limits ([#156](https://github.com/et-do/myelin/issues/156)) ([1a07c45](https://github.com/et-do/myelin/commit/1a07c459b2307074a93bcf3c6a8479cf8467c0f1))

## [0.8.0](https://github.com/et-do/myelin/compare/v0.7.0...v0.8.0) (2026-12-07)


### Features

* myelin reindex embeds every memory again and rebuilds the vector index ([#130](https://github.com/et-do/myelin/issues/130)) ([23a1caf](https://github.com/et-do/myelin/commit/23a1caf07fcc95b235cddbdfc66a1f3fa2b0a682))


### Bug Fixes

* a data directory that an older release damaged says so and is not searched, instead of failing or crashing on recall ([#132](https://github.com/et-do/myelin/issues/132)) ([2c7a2bf](https://github.com/et-do/myelin/commit/2c7a2bf148eb44a1464c60245cf3912de8ded825))
* a recall result is one line that starts with the memory text, so a client's preview shows what was found ([#133](https://github.com/et-do/myelin/issues/133)) ([1125635](https://github.com/et-do/myelin/commit/1125635cb37df17e0f92f536599380424aee949c))
* recall and store no longer fail with "Nothing found on disk" ([#134](https://github.com/et-do/myelin/issues/134)) ([24a0b20](https://github.com/et-do/myelin/commit/24a0b202898d51a73d65e10e51a9fe6dfe85ce00))

## [0.7.0](https://github.com/et-do/myelin/compare/v0.6.0...v0.7.0) (2026-12-06)


### ⚠ BREAKING CHANGES

* `store` no longer keeps credentials it recognises: they are replaced with `[REDACTED:<kind>]` in the stored memory. Nothing needs to be done unless you relied on storing such values, in which case set `MYELIN_SECRET_SCAN=off`. Memories stored by earlier versions are not changed.

### Features

* blank out credentials before a memory is stored ([#117](https://github.com/et-do/myelin/issues/117)) ([af6bf45](https://github.com/et-do/myelin/commit/af6bf450cc432e8dcd6a4e0a2293dfb42bcd659d))
* myelin backup copies the data directory while clients keep running ([#124](https://github.com/et-do/myelin/issues/124)) ([db0115a](https://github.com/et-do/myelin/commit/db0115a22772bd9b779f60d94fe635644335dcd0))
* myelin scan finds and blanks out credentials that are already stored ([#118](https://github.com/et-do/myelin/issues/118)) ([5c58913](https://github.com/et-do/myelin/commit/5c589138057fe849badb05882d863acd89d3c57a))


### Bug Fixes

* a cross-encoder with no preference no longer decides the ranking ([#108](https://github.com/et-do/myelin/issues/108)) ([de82dce](https://github.com/et-do/myelin/commit/de82dce1bf17e1a5b8296301f3caff2c5aae8a4e))
* rebuild the entity graph when the server starts and before drawing it ([#112](https://github.com/et-do/myelin/issues/112)) ([fe331c3](https://github.com/et-do/myelin/commit/fe331c36c2b226f1cfffe5049cba71053202f0b3))
* recall no longer hands back credentials stored by an earlier version ([#119](https://github.com/et-do/myelin/issues/119)) ([715e696](https://github.com/et-do/myelin/commit/715e696ec2650a4564a9ea64350fa5f5f40912a3))
* several processes on one data directory find each other's memories and no longer erase each other's vectors ([#128](https://github.com/et-do/myelin/issues/128)) ([43f08b7](https://github.com/et-do/myelin/commit/43f08b76b02e5234a5b80c82a6d723e4f24015e7))
* tool results arrive as plain JSON instead of JSON inside a string ([#126](https://github.com/et-do/myelin/issues/126)) ([46d9334](https://github.com/et-do/myelin/commit/46d933430e3398b8e8ae64fc97b2e3f8e3328d80))


### Documentation

* agent instructions for how Myelin works today, and Claude Code setup ([#115](https://github.com/et-do/myelin/issues/115)) ([49c2a32](https://github.com/et-do/myelin/commit/49c2a3286246f974b40456da0beed48a80638ab9))
* README images show on PyPI; move them under docs/ ([#121](https://github.com/et-do/myelin/issues/121)) ([748a047](https://github.com/et-do/myelin/commit/748a047f1abdc85ec9636df1fefe9e437649e40d))
* reloading the window gives an open Claude Code conversation a newly added server ([#125](https://github.com/et-do/myelin/issues/125)) ([43f7cc2](https://github.com/et-do/myelin/commit/43f7cc2a3dd221a3276c2fa9ba83cfa7bc3b4b62))
* say when Claude Code starts an MCP server and what to do when it is missing ([#123](https://github.com/et-do/myelin/issues/123)) ([6508db3](https://github.com/et-do/myelin/commit/6508db3034062dbf70309e124748ff23b159c2a9))

## [0.6.0](https://github.com/et-do/myelin/compare/v0.5.0...v0.6.0) (2026-12-03)


### Features

* date memories by the local day instead of the UTC day ([#99](https://github.com/et-do/myelin/issues/99)) ([0fb75c6](https://github.com/et-do/myelin/commit/0fb75c6d57b1bb549f260bbe1b2d8e0444dbf136))
* debug-recall shows what each ranking stage did to a score ([#106](https://github.com/et-do/myelin/issues/106)) ([20ea1ae](https://github.com/et-do/myelin/commit/20ea1aefef825e0cdfeaa59044ca1d13dbeba50b))


### Bug Fixes

* "yesterday" means the previous day, not a three-day window ([#100](https://github.com/et-do/myelin/issues/100)) ([6f3123f](https://github.com/et-do/myelin/commit/6f3123ff659a1f772b715db7ca94256cc473ca00))
* colour graph nodes by the entity types that are actually stored ([#89](https://github.com/et-do/myelin/issues/89)) ([b48c303](https://github.com/et-do/myelin/commit/b48c3037b0e214b9457bee3b272249c7f1ea462b))
* consolidation rebuilds the entity graph instead of adding to it ([#98](https://github.com/et-do/myelin/issues/98)) ([857c9c1](https://github.com/et-do/myelin/commit/857c9c15993d00003490ac50b115a24ad2beb306))
* stop note markers such as TODO and README becoming graph entities ([#97](https://github.com/et-do/myelin/issues/97)) ([6f5a893](https://github.com/et-do/myelin/commit/6f5a893301eadac557045ab7cbd02d2b22ddada4))


### Performance Improvements

* load the models on first use, not when the store is opened ([#101](https://github.com/et-do/myelin/issues/101)) ([7ba5e81](https://github.com/et-do/myelin/commit/7ba5e81531927695b0fe49b08a513f8b0aa2e467))


### Documentation

* point contributors to CONTRIBUTING.md from the README ([#94](https://github.com/et-do/myelin/issues/94)) ([d1ccd23](https://github.com/et-do/myelin/commit/d1ccd23a8d48edd4e2b2204e1299517ee9d4d9d6))
* record the reranker investigation result in the TODO ([#96](https://github.com/et-do/myelin/issues/96)) ([0ebd039](https://github.com/et-do/myelin/commit/0ebd039cc6035d069cc73f4700b6de36947b0482))
* restructure README upgrading guide, keep per-release notes in the changelog ([#91](https://github.com/et-do/myelin/issues/91)) ([9b5bf3d](https://github.com/et-do/myelin/commit/9b5bf3d3493d7bff9892122d1be67dfb65a4e895))
* rewrite TODO as current plan and backlog ([#95](https://github.com/et-do/myelin/issues/95)) ([fc934c8](https://github.com/et-do/myelin/commit/fc934c83fe6d9b6f491ea4a610d12471163f9f83))
* stop documenting a background worker that does not exist ([#103](https://github.com/et-do/myelin/issues/103)) ([654769d](https://github.com/et-do/myelin/commit/654769df697c7f84e402def336d6cd57bc1ab9b8))


### Code Refactoring

* one MemoryEngine behind the MCP server, CLI and dashboard ([#102](https://github.com/et-do/myelin/issues/102)) ([d7866bf](https://github.com/et-do/myelin/commit/d7866bf7b75551c2d454426d8d823d3a0eeefbd6))
* split recall into named stages ([#105](https://github.com/et-do/myelin/issues/105)) ([6c83680](https://github.com/et-do/myelin/commit/6c83680755903edb4f31ba78e464b4c4db223149))

## [0.5.0](https://github.com/et-do/myelin/compare/v0.4.1...v0.5.0) (2026-12-01)


### Features

* run on mcp 2.x ([#81](https://github.com/et-do/myelin/issues/81)) ([600caf9](https://github.com/et-do/myelin/commit/600caf91ae453b74c5d1267727110283a6284ce7))
* date every memory so time-based recall works without date tags; schema v3 backfills existing data on open ([#82](https://github.com/et-do/myelin/issues/82)) ([f1a3b61](https://github.com/et-do/myelin/commit/f1a3b613f176ef0ba3b6ab3f675048d68ec0adad))
* **deps:** allow sentence-transformers 6 (embeddings are identical to 5.x; no re-embedding needed) ([#82](https://github.com/et-do/myelin/issues/82)) ([f1a3b61](https://github.com/et-do/myelin/commit/f1a3b613f176ef0ba3b6ab3f675048d68ec0adad))
* add `myelin --version` ([#82](https://github.com/et-do/myelin/issues/82)) ([f1a3b61](https://github.com/et-do/myelin/commit/f1a3b613f176ef0ba3b6ab3f675048d68ec0adad))


### Bug Fixes

* understand "yesterday", "last week" and "last month" in recall queries ([#82](https://github.com/et-do/myelin/issues/82)) ([f1a3b61](https://github.com/et-do/myelin/commit/f1a3b613f176ef0ba3b6ab3f675048d68ec0adad))

## [0.4.1](https://github.com/et-do/myelin/compare/v0.4.0...v0.4.1) (2026-11-30)


### Bug Fixes

* persist Hebbian weights, pins and the entity graph as they are written ([#79](https://github.com/et-do/myelin/issues/79)) ([c303b43](https://github.com/et-do/myelin/commit/c303b435d360113ec119f82f383bd6de0e863a75))

## [0.4.0](https://github.com/et-do/myelin/compare/v0.3.0...v0.4.0) (2026-11-30)


### ⚠ BREAKING CHANGES

* recall without an `agent_id` now returns shared memories only (it used to return every agent's), and recall with an `agent_id` now also returns shared memories (it used to return only that agent's). The duplicate check and `overwrite` no longer reach across namespaces. What to do: if you relied on an un-namespaced recall seeing everything, either stop passing `agent_id` on store so everything is shared, or set `MYELIN_AGENT_ID` in each client's MCP config.

### Features

* version the data directory schema and migrate on open ([#69](https://github.com/et-do/myelin/issues/69)) ([751e376](https://github.com/et-do/myelin/commit/751e376d6b6a41b997cc775bc711485b8c6eeed5))


### Bug Fixes

* answer MCP initialize before models load ([#67](https://github.com/et-do/myelin/issues/67)) ([ad1e4eb](https://github.com/et-do/myelin/commit/ad1e4eb420ddb07995fe6fa92d179cd8c4cac660))
* **deps:** cap mcp below 2.0 ([#71](https://github.com/et-do/myelin/issues/71)) ([68ce7bb](https://github.com/et-do/myelin/commit/68ce7bb46f054fb9d642d8db89142e8aacf11370))
* enforce agent namespaces in recall, dedup and pins ([#70](https://github.com/et-do/myelin/issues/70)) ([01ef8e9](https://github.com/et-do/myelin/commit/01ef8e95c769677e9b6038a25ed5bf5a7e3b19a5))
* forget removes whole memory and its gists, split over-long paragraphs ([24fa2d4](https://github.com/et-do/myelin/commit/24fa2d410722cad4df4c3a5a06e071931c19f54c))
* recall diversity per memory not scope, tz-safe temporal queries, pins survive decay ([#66](https://github.com/et-do/myelin/issues/66)) ([dc54174](https://github.com/et-do/myelin/commit/dc5417493276ffc6b4971652f2acfc556bddf6b8))
* separate smoke/full regression baselines; fix stale reranker import ([ee0569f](https://github.com/et-do/myelin/commit/ee0569f777f804ec8eba68ac43d7dd08cea75adf))


### Documentation

* backfill 0.3.0 changelog entries missed in squash merge ([1585437](https://github.com/et-do/myelin/commit/158543756d0b00bc122c614b8b962fecaa67b03e))

## [0.3.0](https://github.com/et-do/myelin/compare/v0.2.4...v0.3.0) (2026-05-05)


### ⚠ BREAKING CHANGES

* myelin.server, myelin.ingest, myelin.reranker, myelin.timer, and myelin.worker are removed. Use myelin.mcp, myelin.integrations.ingest, myelin.recall.reranker, and myelin.background respectively.

### Features

* add graph UI, github-import, incremental sync, and package restructure ([#62](https://github.com/et-do/myelin/issues/62)) ([2165566](https://github.com/et-do/myelin/commit/2165566bf24fd31715919bd38f62005a1935cb1c))
* add myelin stats command — terminal KPI dashboard for memory da… ([#56](https://github.com/et-do/myelin/issues/56)) ([1c7368d](https://github.com/et-do/myelin/commit/1c7368d76a33ea96bc84465309624b05e3cf1cc1))
* add Obsidian vault export/import integration ([#61](https://github.com/et-do/myelin/issues/61)) ([6e8f34f](https://github.com/et-do/myelin/commit/6e8f34f007e1f4868c8ae074864eb8cc6deb417b))
* hybrid spaCy NER + regex typed entity extraction in consolidation ([2165566](https://github.com/et-do/myelin/commit/2165566bf24fd31715919bd38f62005a1935cb1c))
* wire thalamic pinning into recall results — pinned memories always returned, marked with `pinned: true` flag ([2165566](https://github.com/et-do/myelin/commit/2165566bf24fd31715919bd38f62005a1935cb1c))


### Bug Fixes

* entity type priority in `add_entity` — explicit types always win over `concept`/`auto` defaults ([2165566](https://github.com/et-do/myelin/commit/2165566bf24fd31715919bd38f62005a1935cb1c))

* commit regression baseline scores and exclude large results files from git ([4a8dc3b](https://github.com/et-do/myelin/commit/4a8dc3bb21e3501e077fe8c3122e503b4aabc8f3))
* keep warm_up as fire-and-forget to avoid lifespan timeout on cold start ([4a8dc3b](https://github.com/et-do/myelin/commit/4a8dc3bb21e3501e077fe8c3122e503b4aabc8f3))
* make baseline results files optional — flip tracking skipped when absent ([4a8dc3b](https://github.com/et-do/myelin/commit/4a8dc3bb21e3501e077fe8c3122e503b4aabc8f3))
* suppress noisy third-party loggers, log model load progress ([4a8dc3b](https://github.com/et-do/myelin/commit/4a8dc3bb21e3501e077fe8c3122e503b4aabc8f3))
* suppress noisy third-party loggers, log model load progress ([#58](https://github.com/et-do/myelin/issues/58)) ([21cf0ee](https://github.com/et-do/myelin/commit/21cf0ee223ca91b27a67dc4e616970a251f930d5))
* suppress noisy third-party loggers, log model load progress ([#60](https://github.com/et-do/myelin/issues/60)) ([4a8dc3b](https://github.com/et-do/myelin/commit/4a8dc3bb21e3501e077fe8c3122e503b4aabc8f3))


### Documentation

* correct conventional commit release trigger table in CONTRIBUTING ([#55](https://github.com/et-do/myelin/issues/55)) ([daf8ea4](https://github.com/et-do/myelin/commit/daf8ea4ead2dda42eacfaa6f246e36222bc32081))
* restructure TODO — compress completed work, add MCP/test/benchmark gaps ([#57](https://github.com/et-do/myelin/issues/57)) ([0f3f562](https://github.com/et-do/myelin/commit/0f3f5627c3039d2cd4ea4451fc676bd2baafe9a0))
* split README into focused guide + architecture doc, move TODO to docs/ ([#54](https://github.com/et-do/myelin/issues/54)) ([9884b64](https://github.com/et-do/myelin/commit/9884b646295d995ba332828e396705f8f0538e5c))
* update readme section header ([4a8dc3b](https://github.com/et-do/myelin/commit/4a8dc3bb21e3501e077fe8c3122e503b4aabc8f3))
* update release-please-changelog ([#63](https://github.com/et-do/myelin/issues/63)) ([c5eb1e1](https://github.com/et-do/myelin/commit/c5eb1e1d54e14d433806560ebfa42db0a2a87288))

## [0.2.4](https://github.com/et-do/myelin/compare/v0.2.3...v0.2.4) (2026-04-20)


### Bug Fixes

* export __version__ in package __all__ ([#50](https://github.com/et-do/myelin/issues/50)) ([d650e48](https://github.com/et-do/myelin/commit/d650e4895e14cff4b29df9f874c076d597280a1b))

## [0.2.3](https://github.com/et-do/myelin/compare/v0.2.2...v0.2.3) (2026-04-19)


### Documentation

* document branch naming convention to match commit types ([#45](https://github.com/et-do/myelin/issues/45)) ([44fd048](https://github.com/et-do/myelin/commit/44fd04838af3daf4b5226a908de8c25dd644a81f))

## [0.2.2](https://github.com/et-do/myelin/compare/v0.2.1...v0.2.2) (2026-04-19)


### Bug Fixes

* create benchmarks/perf/ before writing benchmark JSON ([#40](https://github.com/et-do/myelin/issues/40)) ([fe07af7](https://github.com/et-do/myelin/commit/fe07af78bb1106ddb0d8e62d5b8e89b8874f281a))
* publish on tag ([#41](https://github.com/et-do/myelin/issues/41)) ([97f3105](https://github.com/et-do/myelin/commit/97f31055e235feb2bf263891d36c1c5ac859747a))

## [0.2.1](https://github.com/et-do/myelin/compare/v0.2.0...v0.2.1) (2026-04-19)


### Bug Fixes

* remove unevaluated inputs expression from regression job name ([#38](https://github.com/et-do/myelin/issues/38)) ([7595c4a](https://github.com/et-do/myelin/commit/7595c4a62377aac4cb3248c141f187579ae9521c))

## [0.2.0](https://github.com/et-do/myelin/compare/v0.1.2...v0.2.0) (2026-04-19)


### Features

* add explicit relationship injection at store time ([#31](https://github.com/et-do/myelin/issues/31)) ([d0284d3](https://github.com/et-do/myelin/commit/d0284d37e53a1adeda4df1ab677eabb1c842bec4))
* add export-md and import-md CLI commands ([#33](https://github.com/et-do/myelin/issues/33)) ([334e7ec](https://github.com/et-do/myelin/commit/334e7ec8300e8f4c4fa6383dcf76514490fe7ee5))
* add ingest tool for bulk memory loading from files and directories ([#32](https://github.com/et-do/myelin/issues/32)) ([0ba598b](https://github.com/et-do/myelin/commit/0ba598b203ecd33e80e9ef5492a9dccb24f1e9b5))
* background worker for async consolidation and scheduled decay ([#24](https://github.com/et-do/myelin/issues/24)) ([30126d7](https://github.com/et-do/myelin/commit/30126d71d691cf9f1c8256acd41b45fa4e5450f6))
* debug-recall CLI command with full pipeline breakdown ([#25](https://github.com/et-do/myelin/issues/25)) ([d952a19](https://github.com/et-do/myelin/commit/d952a191843c42b109caecbd892b5c581c183f4d))
* multi agent namespace ([#34](https://github.com/et-do/myelin/issues/34)) ([b7a67c9](https://github.com/et-do/myelin/commit/b7a67c9cae44b31eb2296e6445142dd3f72f6149))
* respond to MCP initialize immediately, warm up models in backgr… ([#15](https://github.com/et-do/myelin/issues/15)) ([36a721b](https://github.com/et-do/myelin/commit/36a721b93f2ff53347b001cf3d303a84ad3e6ff3))
* storage cap with LRU eviction and auto-decay background timer ([#26](https://github.com/et-do/myelin/issues/26)) ([a27b46a](https://github.com/et-do/myelin/commit/a27b46ac15698d59b329d63a9cd74d377511fec6))
* test coverage ([#19](https://github.com/et-do/myelin/issues/19)) ([5372199](https://github.com/et-do/myelin/commit/5372199eee04f0b00eeb751b556aae0842298964))


### Bug Fixes

* add LoCoMo data download step to regression CI ([#29](https://github.com/et-do/myelin/issues/29)) ([7e9fb9c](https://github.com/et-do/myelin/commit/7e9fb9c33311337349877c40e2cee242a8411837))
* allow multiple MCP agent processes on the same data directory ([#20](https://github.com/et-do/myelin/issues/20)) ([cccd777](https://github.com/et-do/myelin/commit/cccd7776290f8c0fd5c4b2890f4a34496a13157e))
* create benchmarks/perf/ before writing benchmark JSON ([#37](https://github.com/et-do/myelin/issues/37)) ([9424535](https://github.com/et-do/myelin/commit/942453501c6de7744143cdb8d80f9b7b360048a1))
* harden decay against missing metadata and normalise store respon… ([#30](https://github.com/et-do/myelin/issues/30)) ([b1e6adc](https://github.com/et-do/myelin/commit/b1e6adcc7d9195dbd8338a2ed73472a7fe6478d4))


### Performance Improvements

* latency benchmarks ([#23](https://github.com/et-do/myelin/issues/23)) ([ddd4803](https://github.com/et-do/myelin/commit/ddd48031a0fc878a7c5b66c829763b9bb24c247d))


### Documentation

* update CONTRIBUTING versioning table and releases section ([ddd4803](https://github.com/et-do/myelin/commit/ddd48031a0fc878a7c5b66c829763b9bb24c247d))
* update CONTRIBUTING versioning table and releases section ([3aa1aac](https://github.com/et-do/myelin/commit/3aa1aac2e4f51adabe3e38fd13c9d54738ab1742))

## [0.1.2](https://github.com/et-do/myelin/compare/v0.1.1...v0.1.2) (2026-04-16)


### Features

* add memory upsert via store(overwrite=True) ([1a3712f](https://github.com/et-do/myelin/commit/1a3712f94440ba47aad6221636297efc1095bed0))
* add memory upsert via store(overwrite=True) ([49b146a](https://github.com/et-do/myelin/commit/49b146a4190e9258133d3d8eb2e157bcb6d8660d))
* add PyPI publishing workflow and polish install docs ([d66faa8](https://github.com/et-do/myelin/commit/d66faa8f33cb277c2346da8585664b43bab6b8da))
* add PyPI publishing workflow and polish install docs ([3d200b7](https://github.com/et-do/myelin/commit/3d200b7c4a39cc1e831387088e23d13de31693f3))


### Bug Fixes

* exclusive process lock on data directory to prevent concurrent c… ([2a9a675](https://github.com/et-do/myelin/commit/2a9a675b9e2ba215ce49a1fc8b467d9eb65f35d4))
* exclusive process lock on data directory to prevent concurrent corruption ([6ab8930](https://github.com/et-do/myelin/commit/6ab89302612ba68d56a75b290edeca30893df170))
* improve logging — centralize noise suppression, add operation co… ([dcc0ba9](https://github.com/et-do/myelin/commit/dcc0ba9efdaa3470a49d41dfff789413fa45fc50))
* improve logging — centralize noise suppression, add operation context, promote failures ([dfb62fa](https://github.com/et-do/myelin/commit/dfb62facd0c7c5e20cddcab89c7cf366a3e0f3fc))
* rename PyPI package to myelin-mcp to resolve name conflict ([#14](https://github.com/et-do/myelin/issues/14)) ([b9b0a23](https://github.com/et-do/myelin/commit/b9b0a234c0ebf1e14ca162eea4044341f1351d15))
* update stale DataDirLocked docstring references to DataDirLockedError ([639ef52](https://github.com/et-do/myelin/commit/639ef52d5b95e6eab1ea68c5267c4b9fb564cf3b))


### Documentation

* document store overwrite parameter in MCP tools table ([d89aa82](https://github.com/et-do/myelin/commit/d89aa829d2d2625c265d9a9472d1ecd887788681))
* require squash and merge in contributing workflow ([#13](https://github.com/et-do/myelin/issues/13)) ([ae8fea0](https://github.com/et-do/myelin/commit/ae8fea0a0c8e55b1dbc273f79de4306c844f5e41))

## [0.1.1](https://github.com/et-do/myelin/compare/v0.1.0...v0.1.1) (2026-04-15)


### Features

* add release-please for automated releases ([32cd7cd](https://github.com/et-do/myelin/commit/32cd7cd008a2fa96393bc8a1e53bb2de39c65b78))
* add release-please for automated releases ([c69c503](https://github.com/et-do/myelin/commit/c69c503b9fed4257b8e0cfc4fce9cf0a63f80d82))
* add release-please for automated releases ([456d311](https://github.com/et-do/myelin/commit/456d311081b0680ccbf41b460e88892f503e9d12))
* session evidence aggregation boost for multi-evidence recall ([03a8b19](https://github.com/et-do/myelin/commit/03a8b19f48f69b2a7cd7041d493d6bd22b2ff629))


### Documentation

* add CONTRIBUTING.md and slim down README ([9ecf1b2](https://github.com/et-do/myelin/commit/9ecf1b21994b0c61d92975cab929393df8a684d9))
* clarify recommended venv-based install for Myelin ([2ed1f47](https://github.com/et-do/myelin/commit/2ed1f4713a0eea315527ceade3e9c1852d84689c))
* prettify README header with centered layout and badges ([f52c3c9](https://github.com/et-do/myelin/commit/f52c3c9f1f33361176f974b9e3aa59b3a6862cb9))
* prettify README header with centered layout and badges ([f6ee006](https://github.com/et-do/myelin/commit/f6ee0066b1480d56530894033376a34c4472bae6))
* restructure pipeline walkthrough, add consolidation guidance an… ([344f1e2](https://github.com/et-do/myelin/commit/344f1e26b0a5c458225dd8c78a81b474d2d45ad2))
* restructure pipeline walkthrough, add consolidation guidance and no-admin install option ([05714c4](https://github.com/et-do/myelin/commit/05714c4860c45c6e19aa4a7f2891441f574b76b2))
* rewrite install guide with clearer steps, screenshots, and data inspection ([8ec8ba5](https://github.com/et-do/myelin/commit/8ec8ba597f61238a80d547060f2a3b11fb14bc85))
* update LoCoMo benchmark numbers after session aggregation boost ([df9b6fc](https://github.com/et-do/myelin/commit/df9b6fca73a8f9a834e5b29dd02d18ea32e1b5c4))
