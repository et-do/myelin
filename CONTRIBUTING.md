# Contributing to Myelin

## Development Environment

### Dev Container (recommended)

The repo includes a Dev Container that sets up everything automatically:

1. Open the repo in VS Code
2. "Reopen in Container" when prompted (or `Ctrl+Shift+P` → "Dev Containers: Reopen in Container")
3. The container installs dependencies, pre-commit hooks, and VS Code extensions automatically

On Windows, a clone inside WSL is much faster than one on the Windows drive: the container reads the repository's files about 60 times faster. The container keeps `.venv`, Claude Code's history and the dev memory store in Docker volumes named after the folder, so a clone on the Windows drive and one in WSL share them as long as both folders are called `myelin`. Open one of the two at a time: each container takes the volumes over when it starts.

### Manual Setup

```bash
git clone https://github.com/et-do/myelin.git
cd myelin
uv sync --extra dev
uv run pre-commit install
```

## Workflow

We use a trunk-based workflow. All work goes through PRs into `main`.

1. **Branch off main** using a prefix that matches the conventional commit type you'll use (see table below)
2. **Use conventional commits** (see below)
3. **Open a PR** — the PR title becomes the squash commit message on `main`, so write it as a conventional commit
4. CI runs lint, type checks, tests, build verification, and a dependency vulnerability audit
5. **Squash and merge** when all checks pass (keeps `main` history clean and avoids duplicate changelog entries)

### Branch naming

Branch names follow the same type prefixes as conventional commits. Pick the prefix that matches what will land on `main`:

| Branch prefix | Use when |
|---------------|----------|
| `feat/description` | Adding new functionality |
| `fix/description` | Fixing a bug in shipped code |
| `perf/description` | Performance improvement |
| `refactor/description` | Code restructuring, no behaviour change |
| `docs/description` | Documentation that users read |
| `ci/description` | CI/CD workflow changes |
| `chore/description` | Maintenance, tooling, the plan and contributor docs |
| `test/description` | Adding or updating tests |

> The branch name itself has no effect on tooling — only the squash commit message matters. Consistent naming is purely for human readability.

### Conventional Commits

We use [Conventional Commits](https://www.conventionalcommits.org/) to drive automated releases. Every commit message should follow this format:

```
<type>: <description>

[optional body]
```

| Type | When to use | In the release notes? | Version bump |
|------|-------------|-----------------------|--------------|
| `feat:` | New user-facing feature | **yes** — Features | minor (`0.5.0 → 0.6.0`) |
| `fix:` | Bug fix in shipped code | **yes** — Bug Fixes | patch (`0.5.0 → 0.5.1`) |
| `feat!:` or `fix!:` | Breaking change | **yes** — Breaking Changes | minor while the version is 0.x, major from 1.0 |
| `perf:` | Performance improvement | **yes** — Performance Improvements | patch |
| `refactor:` | Code restructuring, no behaviour change | **yes** — Code Refactoring | patch |
| `docs:` | Documentation that users read (README, `docs/architecture.md`) | **yes** — Documentation | patch |
| `deps:` | Dependency change worth announcing | **yes** — Dependencies | patch |
| `revert:` | Reverting a commit | **yes** — Reverts | patch |
| `chore:` | Maintenance, tooling, `docs/TODO.md`, `.claude/CLAUDE.md`, this file | no | — |
| `ci:` | CI/CD changes | no | — |
| `test:` | Adding or updating tests | no | — |
| `build:` | Build system changes | no | — |
| `style:` | Formatting, whitespace | no | — |

Every type marked **yes** is listed in the release notes, and one such commit on `main` is enough for release-please to open a Release PR (0.2.3 was a single `docs:` commit). The other five never appear and never cause a release. The list is defined in `release-please-config.json` (`changelog-sections`); Dependabot's grouped updates use `chore(deps)` and stay out of it.

Release notes are for people who install Myelin. Use `docs:` only for documentation they read; a change to the plan, the working rules or this guide is `chore:`.

#### One PR into `main` = one changelog entry

PRs are squash-merged, and release-please reads only the squash commit's **title** (the PR title). Everything else in the PR is invisible to the changelog. So:

- Each user-visible change gets its own PR into `main`, titled with its own `feat:` / `fix:`. The **PR title** check rejects a title release-please could not parse (`Fix:`, `feature:`, a missing colon); try one locally with `python3 .github/check_pr_title.py "fix: something"`.
- Never fold a `feat:` or `fix:` into a PR whose title has another type — only the title reaches the release notes, so the feature or fix disappears from them. (This is how 0.3.0 and 0.5.0 each lost entries.)
- If stacked branches are merged down into one PR anyway, give that PR the most significant type as its title and list the rest in the PR description so release-please picks them up:

  ```
  BEGIN_COMMIT_OVERRIDE
  feat: date every memory so time-based recall works without date tags
  feat(deps): allow sentence-transformers 6
  fix: understand "yesterday" and "last week" in recall queries
  END_COMMIT_OVERRIDE
  ```

- Before merging a Release PR, read its changelog against `git log <last tag>..main`. If something is missing, fix the source PR's description (the override block works after merge too) and let release-please regenerate — do not merge and patch afterwards.

#### Stacked branches

When branch B is built on branch A and A is squash-merged first, B then conflicts with `main` wherever B changed lines that A also changed: `main` holds A's work as one new commit, while B still carries A's original commits, so Git sees two different edits of the same lines. Files only one of them touched merge cleanly.

- **Replay B onto `main`** — no conflicts as long as B was built on A's final commit:

  ```bash
  git fetch origin
  git rebase --onto origin/main <last commit of A> B
  git push --force-with-lease
  ```

- **Or resolve in the PR by keeping B's side of every conflict.** That is correct under two conditions: B was branched from A's final state (A got no commits afterwards), and nothing else has changed those lines on `main` since. If either fails, keeping B's side silently drops the other change. Mind the labels: when `main` is merged into B, "current" is B; during a rebase it is the other way round.

To keep such conflicts rare, only the top branch of a stack edits `docs/TODO.md`.

Examples:
```
feat: add TTL-based memory expiration
fix: prevent duplicate chunks on rapid store calls
docs: update setup guide for cloud deployment
feat!: change recall API to return scored results
```

### Releases

Releases are fully automated via [release-please](https://github.com/googleapis/release-please):

1. Merge PRs with conventional commits into `main`
2. Release-please accumulates changes and opens a **Release PR** with a version bump + CHANGELOG
3. Every update of the Release PR runs the full regression set (the **Release gate** workflow). When you're ready to cut a release, wait for its "Regression gate" job to be green on the PR's latest commit, then merge the Release PR
4. A GitHub Release + version tag is created automatically
5. The tag triggers `publish.yml`, which builds the package and uploads it to PyPI

The gate runs before the tag exists on purpose: a failure then blocks the merge instead of leaving a release on GitHub that PyPI does not have.

You never need to manually edit the version number.

#### Version bumping while pre-1.0

While the project is pre-1.0 (`0.X.Y`), standard semver applies with one adjustment: breaking changes do **not** bump to `1.0.0` automatically — they stay in the `0.X.Y` range until you decide the API is stable enough for 1.0. Use `feat!:` for breaking changes; release-please will bump the major when you're ready if you configure it to do so, otherwise treat the `0.X.0` bump as the signal that something significant changed.

In practice: use `feat:` freely for new features — each one bumps `0.X → 0.X+1`. Use `fix:` for patches. Save `feat!:` for genuine API breaks.

#### Changes that affect existing installs

People run Myelin against data directories created by earlier releases, so a change to stored data or to tool behaviour needs an upgrade route:

- **Stored data** (metadata keys, collection layout): add a step to `myelin/store/migrations.py`, bump `SCHEMA_VERSION`, and add a row to the "Data migrations" table in the README. Steps must be idempotent and, where possible, additive so the previous release can still read the data. Test the step against a collection in the old layout.
  - Ship a migration as its own small PR and merge it before the feature that needs it; then branch the feature from `main`. The schema has one linear history on `main` — never two open branches that each add a version.
  - `tests/store/test_migrations.py` fails if the stored metadata layout changes without a new version, and if a version lacks a step or a README row.
  - A data directory opened by a branch with a newer schema logs a warning when an older branch opens it afterwards, and `myelin status` shows `schema_version` next to `schema_version_supported`. Point `MYELIN_DATA_DIR` at a scratch directory when trying out a branch that migrates.
- **Behaviour** (what a tool returns or accepts, defaults): mark the commit breaking (`fix!:` / `feat!:`) and write the `BREAKING CHANGE:` footer for the person upgrading: what changed, and what they need to do. That footer becomes the "⚠ BREAKING CHANGES" entry in the changelog, which is the one place per-release upgrade guidance lives. The README "Upgrading" section holds only instructions that do not change from release to release.

## Trying your changes through a real client

The repository's `.mcp.json` gives Claude Code a `myelin` server that runs your checkout (`uv run myelin serve`) on a separate data directory, `~/.myelin-dev`. The server runs the code as it was when it started, so reconnect it (`/mcp`) after changing code or switching branches.

In the dev container, `myelin` in a terminal is this checkout: `uv sync` installs it into `.venv` in editable mode, its version is the one in `pyproject.toml`, and the container puts `.venv/bin` on the `PATH`. `MYELIN_DATA_DIR` is set to `~/.myelin-dev` there, so `myelin status`, `myelin stats` or `myelin graph` show the store the repository's server writes to. `myelin status` prints the directory it read (`data_dir`) and `myelin --version` the version, which is how to tell one installation from another. The Myelin you installed on your own machine is separate, with its own `~/.myelin`; the container cannot see it.

Claude Code's shared configuration for this repository lives in `.claude/`: `CLAUDE.md` holds the working rules, and `settings.json` lets the routine checks (`uv run ruff`, `mypy`, `pytest`, read-only `git`) run without a prompt, refuses `git push` (the maintainer pushes) and refuses to read `.env` files. It also lets the repository's `myelin` server recall, store and report (`recall`, `store`, `status`, `stats`, `health`) without a prompt, because the working rules ask for a recall at the start of every task and a store at the end. Its other tools (`forget`, `decay_sweep`, `consolidate`, `ingest`, `pin_memory`, `unpin_memory`) still ask. The rules go by the server's name: if you decline the repository's server and have a `myelin` server of your own, they apply to yours. Your own overrides go in `.claude/settings.local.json`, which is git-ignored.

Claude Code does not use a server that a repository defines until you approve it yourself; a repository cannot approve its own. The `claude` command asks the first time you start it in the folder. In the VS Code extension, approve it in your personal settings for this project, `.claude/settings.local.json` (git-ignored), and reload the window (`Ctrl+Shift+P` → `Developer: Reload Window`):

```json
{
  "enabledMcpjsonServers": ["myelin"]
}
```

The server starts by itself when a conversation starts; there is nothing to start by hand. A conversation that was already open when you approved the server gets it once the window has been reloaded; a new conversation gets it straight away. Check that `/mcp` lists `myelin`.

VS Code shows a "Start" link and a warning under `${HOME}` inside `.mcp.json`. Both come from VS Code's own MCP support for Copilot, which reads the same file. Its Start fails with "Cannot start an MCP server before the session runtime has been created" unless a Copilot agent chat is running, and its checker does not know the `${HOME}` syntax, which Claude Code expands. Neither affects Claude Code.

Keep it on that directory. Code from a checkout may carry a migration that is not released yet, and it should never open the data directory your installed Myelin uses (`~/.myelin`).

For GitHub Copilot in VS Code, create `.vscode/mcp.json` with the same command and a scratch directory of your own (any path that is not `~/.myelin`):

```json
{
  "servers": {
    "myelin": {
      "command": "uv",
      "args": ["run", "myelin", "serve"],
      "env": { "MYELIN_DATA_DIR": "/home/you/.myelin-dev" }
    }
  }
}
```

## Quality Checks

### CI jobs

The jobs that run on every commit are in `ci.yml`, the recall gate is `regression.yml` (called by `release-gate.yml` on the Release PR), and the two Monday jobs are in `weekly.yml`. They share one set-up step, `.github/actions/setup`: uv, the locked dependencies and, where a job loads them, the two models from the cache.

| Job | Runs on | Blocks merge? | Purpose |
|-----|---------|---------------|---------|
| **Lint & format** | PR + push to main | yes | `ruff` lint + format, lockfile freshness. All other jobs wait for this. |
| **Type check** | PR + push to main | yes | `mypy --strict` across the full package. |
| **Unit & integration tests** | PR + push to main | yes | `pytest` with coverage report. |
| **Upgrade from a release** | PR + push to main | no | The newest release, fetched from PyPI, stores memories in a fresh directory; the checkout then opens it: migration, recall, namespaces, pins, backup. |
| **Data directory on Windows** | PR + push to main | no | The lock, backup, shared-directory, reindex and damaged-index tests on Windows, where taking turns on a data directory uses a different system call. The rest of the suite runs on Linux only. |
| **Build distribution** | PR + push to main | yes | Builds wheel + sdist; uploads as artifact. |
| **Dependency vulnerability audit** | PR only | no | OSV database scan of new dependencies. |
| **PR title** | PR, and again when its title is edited | yes | The title must be a conventional commit with a type from `release-please-config.json`; it becomes the squash commit that release-please reads. The check's message says whether that type is listed in the release notes. |
| **Tests against newest allowed deps** | Weekly (Monday 05:00 UTC) + manual | no | Installs the newest versions `pyproject.toml` allows instead of `uv.lock`, then runs `myelin status` and `pytest`. This is what a fresh `uv tool install` gets. |
| **Regression gate** (smoke) | PRs and pushes to main that touch `myelin/**` or `benchmarks/**` | no | Production scenario + ~12 LME + 1 LoCoMo, split over 3 parallel jobs; fails if recall drops >2pp from baseline. |
| **Release gate** (full regression) | The Release PR only, on every update | no (it exists on that PR alone, so it cannot be a required check) | Production scenario + ~54 LME + 2 LoCoMo, split over 6 parallel jobs. Dependency updates do not get the smoke gate, so this is also where a lockfile change that hurts recall shows up. |
| **Latency benchmarks** | Weekly (Monday 05:00 UTC) + manual | no | `pytest-benchmark` micro-timings for store/recall. |
| **Publish** | `v*` tag push (every release) | — | Builds and uploads to PyPI. No gate of its own: the Release gate has already passed. |

### Dependencies

- Every runtime dependency in `pyproject.toml` has an upper bound below its next major version. Raise a bound in its own PR, after reading that release's changelog, once the suite passes on it.
- Dependabot opens weekly PRs for `uv.lock` and for GitHub Actions versions. Lockfile PRs are `chore(deps)` and do not trigger a release.
- The weekly "Tests against newest allowed deps" run covers the gap between the lockfile and what users install. If it fails, an upstream release broke something: fix it or tighten the bound in its own PR. Run it manually on any branch that changes a dependency range.

### Running checks locally

```bash
# Verify uv.lock is in sync with pyproject.toml (run after editing pyproject.toml)
uv lock --check

# Tests with coverage
uv run pytest -q --tb=short --cov=myelin

# Skip slow MCP integration tests (spawns a real server subprocess) during local dev
uv run pytest -q --tb=short --cov=myelin -m "not integration and not upgrade"

# A data directory written by a release, opened with your checkout (needs PyPI;
# left out of the plain run)
uv run pytest tests/upgrade -m upgrade -n 0

# Run integration tests explicitly
uv run pytest -m integration -v

# Linting
uv run ruff check .
uv run ruff format --diff .

# Type checking (strict)
uv run mypy myelin/ --strict

# Pre-commit (runs ruff, trailing whitespace, etc.)
uv run pre-commit run --all-files
```

## Repository Settings

Branch and tag protection rulesets are stored as JSON in `.github/` and applied via the `gh` CLI — **not** managed through the GitHub UI.

After editing a `*-protection.json` file, apply the changes:

```bash
# Requires: gh CLI authenticated + jq installed
.github/apply-rulesets.sh
```

The script PUTs each ruleset by its numeric `id` field. Running it multiple times is safe (idempotent).

> **Required status check names** must match the raw job `name:` field from the workflow YAML — not the decorated `CI / Job name (pull_request)` string shown in the GitHub UI.

## Administration

This section is for repo admins only. Contributors do not need to read this.

### RELEASE_TOKEN (fine-grained PAT)

Several workflows require a fine-grained PAT stored as the `RELEASE_TOKEN` repo secret:

| Workflow | Why GITHUB_TOKEN is insufficient |
|----------|----------------------------------|
| `release-please.yml` | Tags created by GITHUB_TOKEN don't trigger downstream `push:tags` events — `publish.yml` would never fire |
| `sync-rulesets.yml` | The GitHub Rulesets API requires `administration: write`, which is not a valid GITHUB_TOKEN scope |

**Required PAT permissions** (fine-grained, scoped to `et-do/myelin` only):
- Contents: Read and write
- Pull requests: Read and write
- Administration: Read and write

**Current token expiry: 2027-04-19.** Regenerate at https://github.com/settings/tokens?type=beta before expiry and update the `RELEASE_TOKEN` secret at https://github.com/et-do/myelin/settings/secrets/actions.

If the token expires, release-please will silently fail to create tags and PyPI publish will stop firing.

### PyPI trusted publisher

Publishing uses OIDC (no API token). The trusted publisher must be configured at https://pypi.org/manage/project/myelin-mcp/settings/publishing/ to allow workflow `publish.yml` from repo `et-do/myelin`, environment `pypi`.

## Project Structure

```
myelin/               # Core library
  store/              # Store path modules
    hippocampus.py    # Episodic store — storing, forgetting, reading back
    chroma.py         # ChromaDB side — collections, turns between processes, reload
    records.py        # A memory as ChromaDB records (metadata, bulk-load input)
    reindex.py        # Rebuilding the vector index; telling when it lacks vectors
    index_cache.py    # Room for both indexes in ChromaDB's cache (file limit)
    migrations.py     # Data-directory schema version + upgrade steps
    amygdala.py       # Input gate — rejects noise, near-duplicates
    prefrontal.py     # Auto-classifies memory_type via schema matching
    chunking.py       # Pattern separation — splits long content into chunks
    entorhinal.py     # Context coordinates — keywords, region, speakers
    perirhinal.py     # Gist extraction — extractive summaries (no LLM)
    neocortex.py      # Semantic network — entity graph + spreading activation
    consolidation.py  # Offline replay — entity extraction + graph building
    thalamus.py       # Pinned memories + recency tracking
  recall/             # Recall path modules
    pipeline.py       # The recall pipeline — what is searched, in which order
    stages.py         # What each ranking stage does to a score
    gist_injection.py # Adds the best chunk of a session whose summary matched
    explain.py        # How one result got its score, for debug-recall
    query_planner.py  # Auto-infers filters from query
    activation.py     # Hebbian co-access learning
    decay.py          # TTL pruning of stale memories
    time_cells.py     # Temporal reference detection + boost
    reranker.py       # Cross-encoder re-ranking (Neocortex class)
  integrations/       # File-format importers / exporters
    ingest.py         # Bulk-load .txt/.md/.json files into memory
    obsidian.py       # Obsidian vault import/export
    frontmatter.py    # Reads the key: value header of a Markdown note
  ui/                 # Browser-based admin dashboard
    serve.py          # Graph data builder + HTTP server
    graph.html        # 3-tab SPA (Graph | Overview | Memories)
  engine.py           # MemoryEngine: owns every store; all operations live here
  stats.py            # The counts behind `myelin stats`
  mcp.py              # MCP server: exposes the engine as tools
  cli/                # The `myelin` program: runs engine operations from the terminal
    command.py        # How a command and its arguments are declared
    operations.py     # status, decay, serve, consolidate, scan, backup, reindex, graph
    stats.py          # stats
    transfer.py       # export, import, export-md, import-md, ingest
    debug_recall.py   # debug-recall
    obsidian.py       # obsidian-export, obsidian-import
    github.py         # github-import
  background.py       # Periodic decay timer
  config.py           # Configuration (pydantic-settings)
  models.py           # Pydantic data models
tests/                # Unit tests (pytest)
benchmarks/           # LongMemEval, LoCoMo, regression gate
.github/              # CI workflows, Copilot instructions
```

## Benchmarking

### LongMemEval

```bash
bash benchmarks/longmemeval/download_data.sh

uv run python -m benchmarks.longmemeval.run \
    benchmarks/longmemeval/data/longmemeval_s_cleaned.json \
    benchmarks/longmemeval/output/myelin_s.jsonl 5 4

uv run python -m benchmarks.longmemeval.score \
    benchmarks/longmemeval/data/longmemeval_s_cleaned.json \
    benchmarks/longmemeval/output/myelin_s_YYYYMMDD_HHMMSS.jsonl
```

Use `longmemeval_s_cleaned.json`, the set the README reports: every question comes with about 50 sessions to search. `longmemeval_oracle.json` holds only the sessions that contain the answer, so a retrieval score on it says nothing.

The 500 questions take about five hours with the embedding cache and about eleven without. Build the cache once (about four hours):

```bash
uv run python -m benchmarks.longmemeval.cache benchmarks/longmemeval/data/longmemeval_s_cleaned.json
```

It holds the vector of every text a run embeds. A run stores each session with `store()` either way and only looks the vectors up, so it measures the same store with the cache as without. A text the cache does not hold, after a change to chunking or summarising for instance, is embedded during the run: that is slower and nothing else. The run says at its end how many texts came from the cache.

### LoCoMo

```bash
uv run python -m benchmarks.locomo.run
uv run python -m benchmarks.locomo.score benchmarks/locomo/output/myelin_locomo.json
```

### Production scenario

`benchmarks/production/` is a small, self-contained scenario shaped like real use: short decisions and conventions stored through the same functions the MCP tools call, a few broad scopes shared by many memories, two projects, two agents plus shared knowledge, no date tags. It needs no downloaded data and takes about three minutes.

```bash
uv run python -m benchmarks.production.run
```

Each query states which memories must come back and which must not, grouped by behaviour: paraphrased questions, several results from one scope, project filters, an agent's own notes, isolation between agents, time-based questions, facts deep in a long document, corrected and forgotten facts, and pins. It runs first in the regression gate. LongMemEval and LoCoMo measure retrieval quality on long conversations; this one checks that the product behaves correctly for ordinary memories — add a query here whenever a behaviour bug is fixed.

### Regression Gate

Two modes — both fail if any metric drops >2pp below the committed baseline files in
`benchmarks/regression/baseline/`. The baseline is **not** managed by the CI cache;
the committed JSON files are the authoritative reference.

**Updating the baseline** — run this locally after a genuine improvement (e.g. a new
algorithm that scores higher) and commit the resulting JSON files:
```bash
# Smoke baseline:
uv run python -m benchmarks.regression.run --create-baseline

# Full baseline (only needed if full scores changed):
uv run python -m benchmarks.regression.run --full --create-baseline
```

**Smoke** (default — CI runs it on pull requests and pushes to main that touch the code):
```bash
uv run python -m benchmarks.regression.run
```

**Full** (CI runs it on the Release PR):
```bash
uv run python -m benchmarks.regression.run --full
```

On one machine the smoke set takes about 45 minutes and the full set a few hours, because every question builds its own store. CI splits the work over parallel jobs, which you can also do by hand:

```bash
# On each of N machines: one slice, raw results only
uv run python -m benchmarks.regression.run --shard 2/3 --out results/

# Once, with all result files in one folder: score and compare
uv run python -m benchmarks.regression.run --compare results/
```

`--compare` exits with an error if any slice is missing or any unit of work appears twice, so a partial run can never pass.

### Latency Benchmarks

`pytest-benchmark` micro-timings for `store()` and `recall()` at corpus sizes of 100 and 500 memories.

```bash
# Run with timing output (disable xdist so each test runs serially)
uv run pytest tests/benchmarks/test_latency.py -p no:xdist -v

# Save results for future comparison
uv run pytest tests/benchmarks/test_latency.py -p no:xdist \
    --benchmark-json=benchmarks/perf/results.json

# Compare against a saved baseline
uv run pytest tests/benchmarks/test_latency.py -p no:xdist --benchmark-compare
```

These tests run as correctness checks in the normal `pytest` suite; timing collection is disabled automatically when xdist is active.
