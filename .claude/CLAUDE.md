# Myelin — working rules

Python package `myelin-mcp`: a long-term memory MCP server (ChromaDB + local
embedding models + three small SQLite stores). Users install it from PyPI, and
their data directories outlive releases. `docs/TODO.md` holds the current plan
and state — read its "Where things stand" block first and keep it current.

## Commands

```bash
uv sync --extra dev                        # install (lockfile pins)
uv run ruff check . && uv run ruff format --diff .    # whole repo, as CI does
uv run mypy myelin
uv run pytest <files> -n auto --benchmark-skip        # the files a change touches
uv run pytest -n auto --benchmark-skip                # full suite, ~2 min
uv run pytest tests/upgrade -m upgrade -n 0           # releases from PyPI, ~40 s
uv run python -m benchmarks.production.run            # real-usage scenario, ~3 min
uv run python -m benchmarks.regression.run            # full recall gate, ~45 min
```

- While working: lint + mypy + the test files the change touches. Full suite
  once per branch before handing it over; CI runs it on every PR.
- `tests/conftest.py` limits each xdist worker to one compute thread and
  shares the two loaded models between tests. Without that the suite takes
  four times as long; keep both when changing the fixtures.
- Anything that can change recall results (the recall pipeline, what gets
  stored, embedding/reranker dependencies) must pass the benchmark gate. CI
  runs the smoke gate on every PR that touches `myelin/` or `benchmarks/`,
  in three parallel jobs, so a local run is only needed while iterating.
  A PR that only changes `uv.lock` does not get it: run the gate locally
  when the embedding stack moves. The production scenario alone is a quick
  first check; when a
  behaviour bug is fixed, add a query for it to
  `benchmarks/production/scenario.py`.
- `tests/ui/test_graph.py::test_graph_html_served` is flaky under load
  (connection refused). Re-run it alone before treating it as a failure.
- Every bug fix lands with a regression test that fails before the fix.
- `tests/upgrade` lets the newest release and 0.5.0 write a data directory
  and opens it with the checkout. It needs PyPI, so the plain suite leaves it
  out and CI runs it as a job of its own. Run it locally after a change to
  what is stored, to the migrations or to how a directory is opened.

## Git and PRs

- The maintainer pushes, opens PRs and merges. Commit locally; do not push
  (`.claude/settings.json` denies `git push`).
  State the exact git commands for their side.
- Branch from local `main` (or a local branch), never from `origin/...`.
  Check `git branch -vv` shows no upstream before the first push.
- Before the first commit of a session, and after a rebuild of the dev
  container (which loses `~/.gitconfig`), check that `git config user.email`
  is the author address of the commits on `main`
  (`git log -1 --format=%ae origin/main`). Do not commit with another one:
  GitHub writes it into `main` as a `Co-authored-by` line when it squashes.
- Conventional commits. PRs are squash-merged and the PR title becomes the
  commit message.
- A commit message is one sentence, two at most: the subject line, no body.
- A check that is red on `main` is fixed first, in a PR that does nothing
  else. Do not hand over other work while it is red, and do not merge a test
  that is known to fail on a platform CI runs.
- Two open PRs that edit the same lines: after the first is squash-merged,
  rebase the second onto `main` locally and have the maintainer force-push
  it. GitHub's "Update branch" brings the conflict back even when one branch
  was merged into the other beforehand, because a squash is a new commit.

## Changelog — one PR into main per changelog entry

release-please builds the changelog from squash-commit **titles** only.

- Each user-visible change is its own PR into `main` with its own `feat:` /
  `fix:` title. Never put a `feat:`/`fix:` inside a PR titled with another
  type — only the title reaches the release notes.
- `feat`, `fix`, `perf`, `refactor`, `docs`, `deps` and `revert` titles are
  listed in the release notes, and any one of them makes a release pending.
  `chore`, `ci`, `test`, `build` and `style` are not listed. So `docs:` is for
  documentation users read; changes to `docs/TODO.md`, this file or
  `CONTRIBUTING.md` alone are `chore:`.
- Stacked branches: prefer merging bottom-up into `main` one PR at a time
  (replay the next branch onto `main` after each squash:
  `git rebase --onto main <old-base> <branch>`). Lines that two branches of
  a stack both edit conflict after the squash, so in a stack only the top
  branch updates `docs/TODO.md`. If a stack is merged down
  into one PR instead, that PR's description must carry a
  `BEGIN_COMMIT_OVERRIDE … END_COMMIT_OVERRIDE` block listing every
  `feat:`/`fix:` in it (see CONTRIBUTING.md).
- Before the maintainer merges a Release PR, compare its changelog with
  `git log <last tag>..main` and say what is missing. The Release PR runs
  the full regression set (the "Release gate" workflow); its "Regression
  gate" job must be green on the PR's latest commit, because publishing has
  no gate of its own.
- Breaking behaviour: `feat!:` / `fix!:` plus a `BREAKING CHANGE:` footer that
  says what changed and what the user must do. The changelog is the only
  place for per-release notes; the README "Upgrading" section stays
  version-independent (how to upgrade, back up, and what migrations are).
- The maintainer decides when to release and batches several changes into
  one release. Do not propose a release after each merge; raise it only for
  a fix that existing installs need urgently (data loss, a broken install).

## Data and upgrades

- A change to what is stored (metadata keys, when they are set, collection
  layout) needs a step in `myelin/store/migrations.py`, a `SCHEMA_VERSION`
  bump and a row in the README "Data migrations" table — as its own small PR,
  merged before the feature that needs it. Steps are idempotent and additive.
  `tests/store/test_migrations.py` enforces the layout/version match.
- SQLite stores (`myelin/sqlite.py`): every write inside `with conn:`, every
  store guarded by its own lock. Tool calls run on worker threads and several
  server processes may share one data directory.
- ChromaDB: several processes share a data directory and take turns on it.
  `ChromaStore` (`myelin/store/chroma.py`) owns the client and the two
  collections. Every code path that touches the collections runs inside its
  `turn()`, with `changes_vectors=True` when it adds, replaces or removes
  vectors and `searches=True` when it queries the index; nothing but the
  store and the recall pipeline touches them. Both kinds are refused on an index an
  older release damaged, on which ChromaDB can crash. One store per data
  directory per process.
- Agent namespaces: `agent_id=None` at the `Hippocampus` level means "all"
  (library, benchmarks); the MCP layer passes `""` for shared-only. Any new
  query path must apply the namespace filter.

## Dependencies

- Runtime dependencies and extras are capped below their next major. Raise a
  cap in its own PR after reading that release's changelog; run the benchmark
  gate when the embedding stack moves.
- Do not declare `torch`, `transformers` or `huggingface-hub`;
  `sentence-transformers` owns their ranges.
- `myelin/mcp.py` and `myelin/engine.py` must import nothing heavy at module
  level (ML stack loads on first use); a test enforces it. Note
  `myelin/store/__init__.py` imports the ML stack, so lightweight modules must
  not import from `myelin.store`.
- ChromaDB is used embedded only. Four server-side advisories are allow-listed
  in `ci.yml` on that basis — do not add a ChromaDB server or `HttpClient`
  code path without revisiting them.

## Layout

- `myelin/engine.py` (`MemoryEngine`) owns the stores and holds every
  operation. The MCP server, the CLI and the benchmarks call it; none of them
  opens a store or re-implements an operation. New behaviour goes in the
  engine and is tested there (`tests/test_engine.py`, `engine` fixture).
- A command of the `myelin` program is a function in a module of
  `myelin/cli/`, with its name and arguments in the decorator above it
  (`cli/command.py`). It works on the engine it is handed and reads no
  settings of its own. The modules import nothing heavy at module level
  (`myelin.integrations` loads the ML stack). Every command has a test that
  runs it through `main()`. An argument that names a file or a folder takes
  one of the types in `cli/command.py`, so a path that cannot be used is
  reported before the command runs. An error whose text tells the user what
  to do is listed in `errors.ACTIONABLE` when any command or tool can raise
  it, and caught in the command when only that command can.
- `Hippocampus` (`store/hippocampus.py`) stores, forgets and reads back;
  `ChromaStore` (`store/chroma.py`) owns ChromaDB; `RecallPipeline`
  (`recall/pipeline.py`) finds memories for a query. Recall is built on the
  store: nothing in `store/` imports the pipeline at module level.
- Nothing outside `myelin/store/` reaches into the store's collections or
  other private attributes (ruff's `SLF001`; tests are exempt, but only the
  store's own tests use that). Raw reads go through `dump`, metadata changes
  through `update_metadata`.
- A benchmark stores with `store()` and recalls with `recall()`, so that it
  measures the store a user has. It gets faster by putting a cache in front of
  the embedding model (`benchmarks/longmemeval/cache.py`), never by loading
  the store another way: a loader of its own measured a store that `store()`
  does not make, for months.

## The `myelin` MCP server in this repository

`.mcp.json` starts the checked-out code as an MCP server (`uv run myelin
serve`) on its own data directory, `~/.myelin-dev`, so the tools get real use
while they are being changed.

- Use it as a user would, following `.github/copilot-instructions.md` with
  `project="myelin"`: recall at the start of a task, store decisions and root
  causes when one is done. A wrong or odd result is a finding: say so, and
  when it is a ranking problem add a query for it to
  `benchmarks/production/scenario.py`.
- Its tools (`mcp__myelin__*`) are loaded when Claude Code starts. If they
  are missing, say so and ask the maintainer to reload the VS Code window
  (`Developer: Reload Window`), which keeps the conversation; do not work
  around it.
- It runs the code as it was when the server started. After changing store
  or recall behaviour, or switching branches, reconnect it (`/mcp`) before
  judging the change through the tools.
- Nothing may depend on what is stored there: the plan is `docs/TODO.md`,
  the rules are this file. If a branch has migrated the directory past what
  `main` knows, delete its contents and start again.
- Never point this server, or any code run from a checkout, at a real data
  directory such as `~/.myelin`.

## Style

- Keep the codebase small: prefer removing a dependency or a code path over
  wrapping it. No planning or analysis documents beyond `docs/TODO.md`.
- Size limits: a function stays within ruff's defaults (50 statements, a
  complexity of 10), and `tests/test_code_size.py` caps the length of a module
  in `myelin/` at the longest one there is, a number that only goes down. A
  change that hits a limit splits the function or module; it does not raise a
  number or add a `noqa`.
