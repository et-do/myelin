"""A production-shaped scenario: what coding agents actually store and ask.

Unlike LongMemEval and LoCoMo (one long conversation per memory, a unique
scope per session, a date tag on everything), these memories look like real
use: short decisions and conventions, a handful of broad scopes shared by many
memories, several projects, two agents plus shared knowledge, no date tags.

Each query names the memories that must come back (``expect``), how many of
them (``min_hits``), and any that must not (``forbid``).
"""

from __future__ import annotations

from typing import Any

# key, content, and optional: project, scope, agent, pin, and a date:
# days_ago, or when = "last_week" / "last_month" (resolved against the
# calendar at run time so the scenario means the same thing on any day)
MEMORIES: list[dict[str, Any]] = [
    # ── web / auth: one broad scope holding many unrelated facts ──────────
    {
        "key": "auth-jwt",
        "project": "web",
        "scope": "auth",
        "content": "Access tokens are JWTs signed with RS256 and expire after "
        "fifteen minutes; the gateway verifies them with the public key only.",
    },
    {
        "key": "auth-refresh",
        "project": "web",
        "scope": "auth",
        "content": "Refresh tokens rotate on every use and are stored hashed "
        "in Postgres, so a stolen database dump cannot be replayed.",
    },
    {
        "key": "auth-ratelimit",
        "project": "web",
        "scope": "auth",
        "content": "The login endpoint allows five attempts per minute per IP "
        "address and then answers 429 with a Retry-After header.",
    },
    {
        "key": "auth-hash",
        "project": "web",
        "scope": "auth",
        "content": "Passwords are hashed with argon2id using a 64 MiB memory "
        "cost; bcrypt hashes are upgraded the next time the user signs in.",
    },
    {
        "key": "auth-sso",
        "project": "web",
        "scope": "auth",
        "content": "Enterprise customers sign in through OIDC single sign-on; "
        "we map the IdP groups claim onto workspace roles at first login.",
    },
    {
        "key": "auth-session",
        "project": "web",
        "scope": "auth",
        "content": "Browser sessions use an HttpOnly SameSite=Lax cookie and "
        "are revoked server-side when the user changes their password.",
    },
    # ── web / database ────────────────────────────────────────────────────
    {
        "key": "db-migrations",
        "project": "web",
        "scope": "database",
        "content": "Schema migrations run with Alembic in a pre-deploy job and "
        "must be backwards compatible with the previous release.",
    },
    {
        "key": "db-pool",
        "project": "web",
        "scope": "database",
        "content": "Each API pod keeps a pool of ten Postgres connections "
        "behind PgBouncer in transaction mode.",
    },
    {
        "key": "db-softdelete",
        "project": "web",
        "scope": "database",
        "content": "We soft-delete user rows with a deleted_at column and "
        "purge them after thirty days to honour erasure requests.",
    },
    {
        "key": "db-index",
        "project": "web",
        "scope": "database",
        "content": "The orders table was slow on customer lookups until we "
        "added a composite index on (customer_id, created_at).",
    },
    # ── web / deploy ──────────────────────────────────────────────────────
    {
        "key": "deploy-argo",
        "project": "web",
        "scope": "deploy",
        "content": "Production deploys go through ArgoCD: merging to main "
        "builds an image and a bot bumps the tag in the gitops repo.",
    },
    {
        "key": "deploy-canary",
        "project": "web",
        "scope": "deploy",
        "content": "New releases start as a canary taking five percent of "
        "traffic for twenty minutes before the full rollout.",
    },
    {
        "key": "deploy-rollback",
        "project": "web",
        "scope": "deploy",
        "content": "To roll back, revert the tag bump commit in the gitops "
        "repository; never edit the live Kubernetes deployment by hand.",
    },
    # ── the same topics in a second project ───────────────────────────────
    {
        "key": "mobile-auth",
        "project": "mobile",
        "scope": "auth",
        "content": "The mobile app signs in with OAuth PKCE and keeps the "
        "refresh token in the device keychain, never in local storage.",
    },
    {
        "key": "mobile-deploy",
        "project": "mobile",
        "scope": "deploy",
        "content": "Mobile releases ship through TestFlight and a staged "
        "Play Store rollout that starts at ten percent of users.",
    },
    {
        "key": "mobile-db",
        "project": "mobile",
        "scope": "database",
        "content": "The mobile client caches data offline in SQLite and "
        "syncs with last-write-wins conflict resolution.",
    },
    # ── shared conventions (no project, no agent) ─────────────────────────
    {
        "key": "conv-commits",
        "scope": "conventions",
        "content": "All repositories use conventional commits and squash "
        "merges, so the pull request title becomes the changelog entry.",
    },
    {
        "key": "conv-logging",
        "scope": "conventions",
        "content": "Services log structured JSON to stdout with a request_id "
        "field; never log tokens or email addresses.",
    },
    {
        "key": "conv-review",
        "scope": "conventions",
        "content": "Every change needs one approving review, and anything "
        "touching billing needs a second reviewer from the payments team.",
    },
    # ── agent-private notes ───────────────────────────────────────────────
    {
        "key": "copilot-style",
        "agent": "copilot",
        "scope": "preferences",
        "content": "The user wants terse answers with code first and "
        "explanation after, and dislikes being asked to confirm small edits.",
    },
    {
        "key": "copilot-staging",
        "agent": "copilot",
        "project": "web",
        "scope": "infra",
        "content": "The staging cluster lives in eu-west-3 behind a bastion "
        "host; port-forward through it to reach the admin panel.",
    },
    {
        "key": "cibot-flaky",
        "agent": "ci-bot",
        "project": "web",
        "scope": "testing",
        "content": "The checkout end-to-end test is flaky on Mondays because "
        "the sandbox payment provider resets its fixtures weekly.",
    },
    {
        "key": "cibot-cache",
        "agent": "ci-bot",
        "project": "web",
        "scope": "testing",
        "content": "CI restores the node_modules cache keyed on the lockfile "
        "hash; a cache miss adds about four minutes to the build.",
    },
    # ── dated work: similar decisions on different days ───────────────────
    {
        "key": "billing-3d",
        "project": "web",
        "scope": "billing",
        "days_ago": 3,
        "content": "We decided to move invoice generation to a background "
        "queue so month-end runs stop timing out the API.",
    },
    {
        "key": "billing-yesterday",
        "project": "web",
        "scope": "billing",
        "days_ago": 1,
        "content": "We decided invoices will be numbered per legal entity "
        "rather than globally, to satisfy the German tax audit.",
    },
    {
        "key": "billing-old",
        "project": "web",
        "scope": "billing",
        "days_ago": 400,
        "content": "We decided to keep Stripe as the only payment processor "
        "and drop the legacy bank-transfer invoicing flow.",
    },
    {
        "key": "search-lastweek",
        "project": "web",
        "scope": "search",
        "when": "last_week",
        "content": "Search relevance dropped after the analyzer change; we "
        "reverted to the standard tokenizer with a synonym filter.",
    },
    {
        "key": "search-old",
        "project": "web",
        "scope": "search",
        "days_ago": 400,
        "content": "Search results are served from OpenSearch with BM25 and "
        "a boost for products that are in stock.",
    },
    {
        "key": "onboarding-lastmonth",
        "scope": "team",
        "when": "last_month",
        "content": "We decided new engineers get production access only "
        "after their second on-call shadow shift.",
    },
    {
        "key": "onboarding-old",
        "scope": "team",
        "days_ago": 400,
        "content": "We decided new engineers start with a two-week rotation "
        "through customer support before joining a product team.",
    },
    # ── always-on context ─────────────────────────────────────────────────
    {
        "key": "pin-identity",
        "scope": "identity",
        "pin": True,
        "content": "The team works in Europe/Berlin time and ships on "
        "Tuesdays and Thursdays; never schedule a release on a Friday.",
    },
]

# A long runbook: the facts asked about sit in the middle and at the end,
# past what a single embedding of the whole text would capture.
_RUNBOOK_SECTIONS = [
    "Incident runbook for the payments service. This document describes how "
    "the on-call engineer should respond when the payments service degrades. "
    "Start by acknowledging the page within five minutes and opening an "
    "incident channel named after the ticket number.",
    "Step one is triage. Check the service dashboard for error rate and "
    "latency, then compare against the deploy timeline. If a deploy happened "
    "in the last thirty minutes, assume it is the cause until proven "
    "otherwise and prepare a rollback.",
    "Step two covers the card processor. When the processor returns error "
    "code 5031 it means their fraud engine is throttling us; switch the "
    "routing flag to the secondary acquirer and notify the account manager "
    "named in the vendor sheet.",
    "Step three is about the ledger. The double-entry ledger must never be "
    "edited by hand. If balances disagree, run the reconciliation job with "
    "the dry-run flag first and attach its report to the incident.",
    "Step four concerns queues. The settlement queue is allowed to back up "
    "to fifty thousand messages; beyond that, scale the settlement workers "
    "to twelve replicas and pause the nightly export until it drains.",
    "Step five is customer communication. Post a status page update within "
    "fifteen minutes of confirming impact, and repeat every thirty minutes "
    "until resolved, even if there is nothing new to report.",
    "Finally, close out. Write the post-incident review within three "
    "working days, list every manual action taken, and file follow-up "
    "tickets with the label incident-followup so they are tracked weekly.",
]
MEMORIES.append(
    {
        "key": "runbook",
        "project": "web",
        "scope": "payments",
        "content": "\n\n".join(_RUNBOOK_SECTIONS),
    }
)

# A fact that is later corrected with overwrite=True, and one that is forgotten.
UPDATES: list[dict[str, Any]] = [
    {
        "key": "api-limit-new",
        "replaces": "api-limit-old",
        "project": "web",
        "scope": "api",
        "old": "The public API allows 100 requests per minute per API key.",
        "new": "The public API allows 250 requests per minute per API key.",
    },
]
FORGOTTEN: list[dict[str, Any]] = [
    {
        "key": "forgotten-vendor",
        "project": "web",
        "scope": "vendors",
        "content": "We are evaluating Acme Telemetry as the tracing vendor "
        "and expect to sign the contract in the spring.",
    },
]

# id, category, query, expect, and optional: min_hits, forbid, project,
# scope, agent, n
QUERIES: list[dict[str, Any]] = [
    # Paraphrased questions with no filters
    {
        "id": "sem-1",
        "category": "semantic",
        "query": "how do we store user passwords",
        "expect": ["auth-hash"],
    },
    {
        "id": "sem-2",
        "category": "semantic",
        "query": "what happens when someone hammers the sign-in form",
        "expect": ["auth-ratelimit"],
    },
    {
        "id": "sem-3",
        "category": "semantic",
        "query": "how do I undo a bad production release",
        "expect": ["deploy-rollback"],
    },
    {
        "id": "sem-4",
        "category": "semantic",
        "query": "why was looking up a customer's orders slow",
        "expect": ["db-index"],
    },
    {
        "id": "sem-5",
        "category": "semantic",
        "query": "how do big companies log in with their own identity provider",
        "expect": ["auth-sso"],
    },
    {
        "id": "sem-6",
        "category": "semantic",
        "query": "what are the rules for writing log lines",
        "expect": ["conv-logging"],
    },
    {
        "id": "sem-7",
        "category": "semantic",
        "query": "who has to approve a pull request",
        "expect": ["conv-review"],
    },
    {
        "id": "sem-8",
        "category": "semantic",
        "query": "how are deleted accounts removed from the database",
        "expect": ["db-softdelete"],
    },
    {
        "id": "sem-9",
        "category": "semantic",
        "query": "how many database connections does a pod open",
        "expect": ["db-pool"],
    },
    {
        "id": "sem-10",
        "category": "semantic",
        "query": "how does a merged change reach production",
        "expect": ["deploy-argo"],
    },
    # Several memories from one broad scope must all come back
    {
        "id": "dense-1",
        "category": "same-scope",
        "query": "how do tokens and sessions work for web login",
        "scope": "auth",
        "project": "web",
        "expect": ["auth-jwt", "auth-refresh", "auth-session"],
        "min_hits": 3,
    },
    {
        "id": "dense-2",
        "category": "same-scope",
        "query": "everything about how we release to production",
        "scope": "deploy",
        "project": "web",
        "expect": ["deploy-argo", "deploy-canary", "deploy-rollback"],
        "min_hits": 3,
    },
    {
        "id": "dense-3",
        "category": "same-scope",
        "query": "database practices for the web backend",
        "scope": "database",
        "project": "web",
        "expect": ["db-migrations", "db-pool", "db-softdelete", "db-index"],
        "min_hits": 3,
    },
    # The same topic exists in two projects
    {
        "id": "proj-1",
        "category": "project-filter",
        "query": "how does sign-in work",
        "project": "mobile",
        "expect": ["mobile-auth"],
        "forbid": ["auth-jwt", "auth-sso", "auth-session"],
    },
    {
        "id": "proj-2",
        "category": "project-filter",
        "query": "how do we roll out a release",
        "project": "mobile",
        "expect": ["mobile-deploy"],
        "forbid": ["deploy-argo", "deploy-canary"],
    },
    {
        "id": "proj-3",
        "category": "project-filter",
        "query": "how is data stored and synced",
        "project": "mobile",
        "expect": ["mobile-db"],
        "forbid": ["db-pool", "db-migrations"],
    },
    {
        "id": "proj-4",
        "category": "project-filter",
        "query": "how do we roll out a release",
        "project": "web",
        "expect": ["deploy-canary", "deploy-argo"],
        "forbid": ["mobile-deploy"],
    },
    # An agent finds its own notes and the shared ones
    {
        "id": "own-1",
        "category": "agent-own",
        "query": "how does the user like answers formatted",
        "agent": "copilot",
        "expect": ["copilot-style"],
    },
    {
        "id": "own-2",
        "category": "agent-own",
        "query": "where is the staging cluster and how do I reach it",
        "agent": "copilot",
        "expect": ["copilot-staging"],
    },
    {
        "id": "own-3",
        "category": "agent-own",
        "query": "which test is unreliable and why",
        "agent": "ci-bot",
        "expect": ["cibot-flaky"],
    },
    {
        "id": "own-4",
        "category": "agent-own",
        "query": "what are the commit message rules",
        "agent": "ci-bot",
        "expect": ["conv-commits"],
    },
    {
        "id": "own-5",
        "category": "agent-own",
        "query": "how do we store user passwords",
        "agent": "copilot",
        "expect": ["auth-hash"],
    },
    # Nobody else sees an agent's notes
    {
        "id": "iso-1",
        "category": "agent-isolation",
        "query": "where is the staging cluster and how do I reach it",
        "agent": "ci-bot",
        "forbid": ["copilot-staging"],
    },
    {
        "id": "iso-2",
        "category": "agent-isolation",
        "query": "how does the user like answers formatted",
        "agent": "ci-bot",
        "forbid": ["copilot-style"],
    },
    {
        "id": "iso-3",
        "category": "agent-isolation",
        "query": "which test is unreliable and why",
        "agent": "copilot",
        "forbid": ["cibot-flaky"],
    },
    {
        "id": "iso-4",
        "category": "agent-isolation",
        "query": "which test is unreliable and why",
        "forbid": ["cibot-flaky"],
    },
    {
        "id": "iso-5",
        "category": "agent-isolation",
        "query": "how long does a CI cache miss cost",
        "forbid": ["cibot-cache"],
    },
    # Time-based questions about ordinary, untagged memories
    {
        "id": "time-1",
        "category": "temporal",
        "query": "what did we decide about billing 3 days ago",
        "expect": ["billing-3d"],
    },
    {
        "id": "time-2",
        "category": "temporal",
        "query": "what did we decide about invoices yesterday",
        "expect": ["billing-yesterday"],
    },
    {
        "id": "time-3",
        "category": "temporal",
        "query": "what happened with search last week",
        "expect": ["search-lastweek"],
    },
    {
        "id": "time-4",
        "category": "temporal",
        "query": "what did we decide about onboarding new engineers last month",
        "expect": ["onboarding-lastmonth"],
    },
    # Facts buried in the middle and end of a long document
    {
        "id": "long-1",
        "category": "long-document",
        "query": "what does processor error 5031 mean and what do I do",
        "expect": ["runbook"],
    },
    {
        "id": "long-2",
        "category": "long-document",
        "query": "how many settlement workers do I scale to when the queue backs up",
        "expect": ["runbook"],
    },
    {
        "id": "long-3",
        "category": "long-document",
        "query": "when is the post-incident review due",
        "expect": ["runbook"],
    },
    # A corrected fact replaces the old one; a forgotten one is gone
    {
        "id": "upd-1",
        "category": "update-and-forget",
        "query": "what is the public API rate limit per key",
        "expect": ["api-limit-new"],
        "forbid": ["api-limit-old"],
    },
    {
        "id": "upd-2",
        "category": "update-and-forget",
        "query": "which tracing vendor are we evaluating",
        "forbid": ["forgotten-vendor"],
    },
    # A pinned memory rides along with an unrelated recall
    {
        "id": "pin-1",
        "category": "pinned",
        "query": "how many database connections does a pod open",
        "expect": ["pin-identity"],
    },
]
