# Myelin — working rules

Python package `myelin-mcp`: a long-term memory MCP server (ChromaDB, two local
models, three small SQLite stores). Users install it from PyPI, and their data
directories outlive releases. The plan is `docs/TODO.md`: read "Where things
stand" first, keep it current, and keep it short.

## Commands

```bash
uv sync --extra dev
uv run ruff check . && uv run ruff format --diff .   # whole repo, as CI does
uv run mypy myelin
uv run pytest <files> -n auto --benchmark-skip       # the files a change touches
uv run pytest -n auto --benchmark-skip               # full suite, ~1 min, once per branch
uv run pytest tests/upgrade -m upgrade -n 0          # after a change to what is stored
uv run python -m benchmarks.production.run           # real-usage scenario, ~3 min
uv run python -m benchmarks.regression.run           # recall gate, ~45 min
```

- A change that can alter recall results (the pipeline, what is stored, the
  embedding stack) must pass the benchmark gate. CI runs the smoke gate on PRs
  that touch `myelin/` or `benchmarks/`; a PR that only changes `uv.lock`
  does not get it.
- Every bug fix lands with a test that fails before the fix.
- `tests/ui/test_graph.py::test_graph_html_served` is flaky under load: re-run
  it alone before treating it as a failure.

## Git, PRs and releases

- The maintainer pushes, opens PRs and merges. Commit locally, never push, and
  give the push command and the PR title.
- Branch from local `main`. Replaying a stacked branch onto `main` after a
  merge is your job, not the maintainer's.
- Before the first commit of a session, check that `git config user.email` is
  the author address on `main` (`git log -1 --format=%ae origin/main`). A
  rebuild of the dev container loses it.
- PRs are squash-merged, and the title becomes the commit and the changelog
  line. One user-visible change per PR, with its own `feat:` or `fix:` title.
  `feat`, `fix`, `perf`, `refactor`, `docs`, `deps` and `revert` appear in the
  release notes and make a release pending; `chore`, `ci` and `test` do not.
- A commit message is one sentence.
- A check that is red on `main` is fixed first, in a PR that does nothing else.
- Breaking behaviour: `feat!:` or `fix!:` with a `BREAKING CHANGE:` footer that
  says what the user must do.
- The maintainer decides when to release. Before a Release PR is merged,
  compare its changelog with `git log <last tag>..main`; its "Regression gate"
  job must be green, because publishing has no gate of its own.

## Data

- A change to what is stored needs a step in `myelin/store/migrations.py`, a
  `SCHEMA_VERSION` bump and a row in the README's "Data migrations" table, as
  its own PR before the feature that needs it. Steps are idempotent and
  additive.
- Several processes share one data directory and take turns on it. Everything
  that touches the ChromaDB collections runs inside `ChromaStore.turn()`, with
  `changes_vectors=True` when it adds, replaces or removes vectors and
  `searches=True` when it queries. One store per data directory per process.
- SQLite stores: every write inside `with conn:`, each store behind its own
  lock.
- Agent namespaces: `agent_id=None` at the store means all; the MCP layer
  passes `""` for shared only. Every new query path applies the filter.
- Never point code run from a checkout at a real data directory such as
  `~/.myelin`. The repository's own MCP server (`.mcp.json`) uses
  `~/.myelin-dev`: use it with `project="myelin"` to recall at the start of a
  task and to store decisions, and reconnect it (`/mcp`) after changing store
  or recall code.

## Code

- `MemoryEngine` (`myelin/engine.py`) holds every operation; the MCP server,
  the CLI and the benchmarks call it. Nothing outside `myelin/store/` reaches
  into the store's collections.
- A benchmark stores with `store()` and recalls with `recall()`. It gets
  faster by a cache in front of the embedding model, never by loading the
  store another way.
- `myelin/mcp.py`, `myelin/engine.py` and the modules of `myelin/cli/` import
  nothing heavy at module level; a test enforces it.
- Runtime dependencies are capped below their next major; raise a cap in its
  own PR. Do not declare `torch`, `transformers` or `huggingface-hub`.
  ChromaDB is used embedded only: four server-side advisories are allow-listed
  in `ci.yml` on that basis.
- Keep the codebase small. Prefer removing a code path over wrapping it, and
  do not answer one mistake with a new check, rule or document. The size
  limits (ruff's defaults per function, `tests/test_code_size.py` per module)
  are met by splitting, not by raising a number.
