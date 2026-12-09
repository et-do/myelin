"""The memory engine: one object that owns every store in a data directory.

The MCP server, the CLI and the benchmarks are clients of
:class:`MemoryEngine`.  It ties the vector store to the three SQLite stores
around it (co-access links, pins, entity graph), so a memory that is stored,
recalled, forgotten or pruned is handled the same way whoever asks.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .background import DecayTimer
from .backup import backup_data_dir
from .config import MyelinSettings, settings
from .models import MemoryMetadata, RecallResult, ScoreStep
from .recall import HebbianTracker, find_lru, find_stale

# myelin.store, the reranker and myelin.integrations pull in chromadb and,
# on first use, torch and sentence-transformers.  They are imported where
# they are first needed so that importing this module stays cheap: the MCP
# server has to answer its handshake before any of that loads.
if TYPE_CHECKING:
    from .integrations.ingest import IngestResult
    from .recall.reranker import Neocortex
    from .store import Hippocampus, SemanticNetwork, ThalamicBuffer

logger = logging.getLogger(__name__)

# Hard caps to reject absurdly large inputs at the API boundary.
_MAX_CONTENT_CHARS = 500_000  # ~125K tokens
_MAX_QUERY_CHARS = 10_000  # ~2.5K tokens


class MemoryEngine:
    """Every store of one data directory, opened on first use.

    Creating an engine opens nothing.  Each store is opened the first time
    an operation needs it, and the models load later still: on the first
    ``store`` or ``recall``.

    Methods return plain dicts and lists that are ready to serialise.
    All of them may be called from several threads.
    """

    def __init__(self, cfg: MyelinSettings | None = None) -> None:
        self.cfg = cfg or settings
        self._init_lock = threading.RLock()
        # One store at a time: the count before and after, cap eviction and
        # the consolidation trigger in store() assume no other store runs
        # in between.
        self._store_lock = threading.Lock()
        self._store_count = 0
        self._hippocampus: Hippocampus | None = None
        self._reranker: Neocortex | None = None
        self._hebbian: HebbianTracker | None = None
        self._neocortex: SemanticNetwork | None = None
        self._thalamus: ThalamicBuffer | None = None
        self._decay_timer: DecayTimer | None = None

    # ------------------------------------------------------------------
    # Stores
    # ------------------------------------------------------------------

    @property
    def hippocampus(self) -> Hippocampus:
        """The vector store of memories."""
        with self._init_lock:
            if self._hippocampus is None:
                from .recall.reranker import Neocortex
                from .store import Hippocampus

                reranker = Neocortex(model_name=self.cfg.cross_encoder_model)
                self._hippocampus = Hippocampus(
                    cfg=self.cfg,
                    reranker=reranker,
                    semantic_network=self.neocortex,
                )
                self._reranker = reranker
            return self._hippocampus

    @property
    def hebbian(self) -> HebbianTracker:
        """Links between memories that are recalled together."""
        with self._init_lock:
            if self._hebbian is None:
                self.cfg.ensure_dirs()
                self._hebbian = HebbianTracker(cfg=self.cfg)
            return self._hebbian

    @property
    def neocortex(self) -> SemanticNetwork:
        """The entity graph."""
        with self._init_lock:
            if self._neocortex is None:
                from .store import SemanticNetwork

                self.cfg.ensure_dirs()
                self._neocortex = SemanticNetwork(cfg=self.cfg)
            return self._neocortex

    @property
    def thalamus(self) -> ThalamicBuffer:
        """Pinned memories."""
        with self._init_lock:
            if self._thalamus is None:
                from .store import ThalamicBuffer

                self.cfg.ensure_dirs()
                self._thalamus = ThalamicBuffer(cfg=self.cfg)
            return self._thalamus

    @property
    def decay_timer(self) -> DecayTimer:
        """Runs :meth:`decay_sweep` periodically once started."""
        with self._init_lock:
            if self._decay_timer is None:
                self._decay_timer = DecayTimer(
                    fn=self.decay_sweep,
                    interval_hours=self.cfg.decay_interval_hours,
                )
            return self._decay_timer

    def warm_up(self) -> None:
        """Load the models now instead of on the first store or recall."""
        logger.info("loading models")
        self.hippocampus.warm_up()
        logger.info("models ready")

    def close(self) -> None:
        """Stop the decay timer and close every store that was opened.

        The engine stays usable: a later call opens the stores again.
        """
        with self._init_lock:
            timer, self._decay_timer = self._decay_timer, None
            hippocampus, self._hippocampus = self._hippocampus, None
            reranker, self._reranker = self._reranker, None
            stores = (self._hebbian, self._neocortex, self._thalamus)
            self._hebbian = self._neocortex = self._thalamus = None
        if timer is not None:
            timer.stop()
        if hippocampus is not None:
            hippocampus.close()
        if reranker is not None:
            reranker.close()
        for store in stores:
            if store is not None:
                store.close()

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def _assert_relations(self, relations: str) -> int:
        """Parse a JSON-encoded list of [subject, predicate, object] triples and
        write each as a relationship edge in the semantic network.

        Silently skips malformed input so a bad ``relations`` value never blocks
        an otherwise-valid store call.  Returns the number of edges written.
        """
        try:
            raw = json.loads(relations)
        except (json.JSONDecodeError, ValueError):
            logger.debug("relations: invalid JSON, skipping")
            return 0
        if not isinstance(raw, list):
            return 0
        net = self.neocortex
        count = 0
        for item in raw:
            if (
                isinstance(item, (list, tuple))
                and len(item) == 3
                and all(isinstance(v, str) and v.strip() for v in item)
            ):
                net.add_relationship(
                    subject=item[0].strip(),
                    object_=item[2].strip(),
                    predicate=item[1].strip(),
                )
                count += 1
            else:
                logger.debug("relations: skipping malformed triple %r", item)
        return count

    def store(
        self,
        content: str,
        project: str = "",
        language: str = "",
        scope: str = "",
        memory_type: str = "",
        tags: str = "",
        source: str = "",
        overwrite: bool = False,
        agent_id: str = "",
        relations: str = "",
    ) -> dict[str, Any]:
        """Store a memory.

        Always returns ``status``, ``id`` (``None`` when rejected), and
        ``reason`` (``None`` on success) so callers have a stable shape to
        pattern-match against without key-existence checks.
        """
        if len(content) > _MAX_CONTENT_CHARS:
            return {
                "status": "rejected",
                "id": None,
                "reason": f"content exceeds {_MAX_CONTENT_CHARS} char limit",
            }
        if self.cfg.secret_scan == "reject":
            from .store.redaction import redact

            kinds = redact(content)[1]
            if kinds:
                logger.info("store rejected: credential found (%s)", ", ".join(kinds))
                return {
                    "status": "rejected",
                    "id": None,
                    "reason": f"contains a credential ({', '.join(kinds)})",
                }
        metadata = MemoryMetadata(
            project=project or None,
            language=language or None,
            scope=scope or None,
            memory_type=memory_type or None,
            tags=[t.strip() for t in tags.split(",") if t.strip()] if tags else [],
            source=source or None,
            agent_id=agent_id or None,
        )
        with self._store_lock:
            hc = self.hippocampus
            count_before = hc.count()
            memory = hc.store(content, metadata, overwrite=overwrite)
            if memory is None:
                logger.info(
                    "store rejected: too short or near-duplicate",
                    extra={"project": project, "scope": scope},
                )
                return {
                    "status": "rejected",
                    "id": None,
                    "reason": "too short or near-duplicate",
                }
            chunks_stored = hc.count() - count_before
            status = "updated" if memory.replaced_id else "stored"
            logger.info(
                "store %s memory %s (%d chars, %d chunks)",
                status,
                memory.id,
                len(content),
                max(chunks_stored, 1),
                extra={
                    "memory_id": memory.id,
                    "project": project,
                    "scope": scope,
                    "chunks": max(chunks_stored, 1),
                    "replaced_id": memory.replaced_id,
                },
            )
            result: dict[str, Any] = {"id": memory.id, "status": status, "reason": None}
            if memory.replaced_id:
                result["replaced"] = memory.replaced_id
            if memory.redacted:
                # Say what was blanked out, never the value itself.
                result["redacted"] = memory.redacted
                logger.info(
                    "store blanked out credentials in %s (%s)",
                    memory.id,
                    ", ".join(memory.redacted),
                )
            if chunks_stored > 1:
                result["chunks"] = chunks_stored

            # Explicit relationship injection — parse before auto-consolidation so
            # edges are immediately queryable without waiting for the next replay.
            if relations:
                rel_count = self._assert_relations(relations)
                if rel_count:
                    result["relationships"] = rel_count

            # Storage cap — evict LRU memories if we're over the limit.
            # Pinned memories (thalamic relay) are never evicted.
            if self.cfg.max_memories > 0:
                current = hc.count()
                if current > self.cfg.max_memories:
                    n_evict = current - self.cfg.max_memories
                    all_meta = hc.get_all_metadata()
                    pinned_ids = {p["memory_id"] for p in self.thalamus.get_pinned()}
                    evict_ids = find_lru(all_meta, n_evict, exclude_ids=pinned_ids)
                    if evict_ids:
                        hc.forget_batch(evict_ids)
                        valid_ids = {m["id"] for m in all_meta} - set(evict_ids)
                        self.hebbian.cleanup(valid_ids)
                        self.thalamus.cleanup(valid_ids)
                        result["evicted"] = len(evict_ids)
                        logger.info(
                            "cap eviction: %d memories removed (cap=%d)",
                            len(evict_ids),
                            self.cfg.max_memories,
                            extra={
                                "evicted": len(evict_ids),
                                "cap": self.cfg.max_memories,
                            },
                        )

            # Auto-consolidation: replay into neocortex every N stores
            self._store_count += 1
            if self.cfg.consolidation_interval > 0 and (
                self._store_count % self.cfg.consolidation_interval == 0
            ):
                consolidation_result = self.consolidate()
                result["consolidation"] = consolidation_result

            return result

    def recall(
        self,
        query: str,
        n_results: int = 5,
        project: str = "",
        language: str = "",
        scope: str = "",
        memory_type: str = "",
        reference_date: datetime | None = None,
        agent_id: str = "",
    ) -> list[dict[str, Any]]:
        """Recall memories. Returns list of result dicts."""
        if len(query) > _MAX_QUERY_CHARS:
            return []
        results = self.hippocampus.recall(
            query,
            n_results=n_results,
            project=project or None,
            language=language or None,
            scope=scope or None,
            memory_type=memory_type or None,
            agent_id=agent_id,
            reference_date=reference_date or datetime.now(UTC),
        )

        logger.info(
            "recall found %d results for query (%d chars)",
            len(results),
            len(query),
            extra={"result_count": len(results), "project": project, "scope": scope},
        )

        # Hebbian boost — re-rank by co-access patterns
        if results:
            hebbian = self.hebbian
            results = hebbian.boost(results)
            hebbian.reinforce([r.memory.id for r in results])

        # Thalamus — prepend pinned memories, track recency
        thal = self.thalamus
        if results:
            thal.touch([r.memory.id for r in results])
        pinned_entries = thal.get_pinned()
        # Track all pinned IDs so the response can mark them regardless of
        # whether they arrived via natural recall or thalamic injection.
        pinned_ids: set[str] = {p["memory_id"] for p in pinned_entries}
        if pinned_entries:
            recalled_ids = {r.memory.id for r in results}
            missing_pin_ids = [
                p["memory_id"]
                for p in pinned_entries
                if p["memory_id"] not in recalled_ids
            ]
            if missing_pin_ids:
                hc = self.hippocampus
                # Pins follow the same boundaries as recall: the caller's
                # namespace plus shared, and never another project's pins.
                pinned_results = [
                    RecallResult(memory=m, score=2.0, steps=[ScoreStep("pinned", 2.0)])
                    for m in hc.get_by_ids(missing_pin_ids)
                    if (m.metadata.agent_id or "") in {agent_id, ""}
                    and (not project or m.metadata.project in {project, None})
                ]
                results = pinned_results + results

        return [
            {
                # The text first: it is what a reader of the result is after.
                "content": self._scrub(r.memory.content),
                "score": round(r.score, 4),
                "id": r.memory.id,
                "project": r.memory.metadata.project,
                "scope": r.memory.metadata.scope,
                "memory_type": r.memory.metadata.memory_type,
                "parent_id": r.memory.metadata.parent_id,
                "access_count": r.memory.access_count,
                "pinned": r.memory.id in pinned_ids,
            }
            for r in results
        ]

    def _scrub(self, content: str) -> str:
        """Content as it may leave the engine.

        ``store`` blanks out credentials on the way in, but a memory written
        by a version without that check, or while it was switched off, still
        holds them.  They are blanked out again here, so such a memory does
        not hand the credential to whoever recalls it.
        """
        if self.cfg.secret_scan == "off":
            return content
        from .store.redaction import redact

        return redact(content)[0]

    def forget(self, memory_id: str) -> dict[str, Any]:
        """Forget a memory by ID."""
        ok = self.hippocampus.forget(memory_id)
        self.thalamus.unpin(memory_id)
        status = "forgotten" if ok else "not_found"
        logger.info(
            "forget %s: %s",
            memory_id,
            status,
            extra={"memory_id": memory_id, "status": status},
        )
        return {"id": memory_id, "status": status}

    def decay_sweep(self) -> dict[str, Any]:
        """Prune stale memories."""
        hc = self.hippocampus
        metadata = hc.get_all_metadata()
        # Pinned memories (thalamic relay) never decay.
        pinned_ids = {p["memory_id"] for p in self.thalamus.get_pinned()}
        stale_ids = find_stale(metadata, exclude_ids=pinned_ids)
        if stale_ids:
            count = hc.forget_batch(stale_ids)
            valid_ids = {m["id"] for m in metadata} - set(stale_ids)
            self.hebbian.cleanup(valid_ids)
            self.thalamus.cleanup(valid_ids)
        else:
            count = 0
        remaining = hc.count()
        logger.info(
            "decay sweep: pruned %d, remaining %d",
            count,
            remaining,
            extra={"pruned": count, "remaining": remaining},
        )
        return {"pruned": count, "remaining": remaining}

    def status(self) -> dict[str, Any]:
        """Memory system status."""
        from .store.migrations import SCHEMA_VERSION

        hc = self.hippocampus
        net = self.neocortex
        missing = hc.unreadable_vectors()
        return {
            "memory_count": hc.count(),
            "vector_index": (
                f"damaged: {missing} memories or summaries have no vector and "
                f"cannot be found; run `myelin reindex`"
                if missing
                else "ok"
            ),
            "pinned_count": self.thalamus.pinned_count(),
            "entity_count": net.entity_count(),
            "relationship_count": net.relationship_count(),
            "data_dir": str(self.cfg.data_dir),
            "embedding_model": self.cfg.embedding_model,
            "schema_version": hc.schema_version,
            "schema_version_supported": SCHEMA_VERSION,
            "max_idle_days": self.cfg.max_idle_days,
            "min_access_count": self.cfg.min_access_count,
            "max_memories": self.cfg.max_memories,
            "decay_timer_running": self.decay_timer.is_running,
        }

    def stats(self, project: str = "", agent_id: str = "") -> dict[str, Any]:
        """Aggregate KPI breakdown of the memory database."""
        from collections import Counter

        hc = self.hippocampus
        net = self.neocortex
        hebb = self.hebbian

        all_meta = hc.get_all_metadata()

        # Optional project / agent filter
        if project:
            all_meta = [m for m in all_meta if m.get("project") == project]
        if agent_id:
            all_meta = [m for m in all_meta if m.get("agent_id") == agent_id]

        total = len(all_meta)
        now = datetime.now(tz=UTC)

        # --- counts by dimension ---
        by_type: Counter[str] = Counter()
        by_project: Counter[str] = Counter()
        by_scope: Counter[str] = Counter()
        by_region: Counter[str] = Counter()

        # --- access health ---
        cold = hot = lukewarm = 0

        # --- age buckets (days since created_at) ---
        age_lt7 = age_7_30 = age_30_90 = age_90_365 = age_over365 = 0

        # --- decay candidates ---
        decay_candidates = 0
        max_idle = self.cfg.max_idle_days
        min_acc = self.cfg.min_access_count

        for m in all_meta:
            mt = m.get("memory_type") or "unknown"
            by_type[mt] += 1

            proj = m.get("project") or "(none)"
            by_project[proj] += 1

            sc = m.get("scope") or "(none)"
            by_scope[sc] += 1

            region = m.get("ec_region") or "(none)"
            by_region[region] += 1

            acc = int(m.get("access_count") or 0)
            if acc == 0:
                cold += 1
            elif acc == 1:
                lukewarm += 1
            else:
                hot += 1

            try:
                created = datetime.fromisoformat(str(m["created_at"]))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=UTC)
                age_days = (now - created).days
            except (KeyError, ValueError):
                age_days = 0

            if age_days < 7:
                age_lt7 += 1
            elif age_days < 30:
                age_7_30 += 1
            elif age_days < 90:
                age_30_90 += 1
            elif age_days < 365:
                age_90_365 += 1
            else:
                age_over365 += 1

            try:
                last = datetime.fromisoformat(str(m["last_accessed"]))
                if last.tzinfo is None:
                    last = last.replace(tzinfo=UTC)
                idle_days = (now - last).days
            except (KeyError, ValueError):
                idle_days = 0
            if idle_days >= max_idle and acc < min_acc:
                decay_candidates += 1

        return {
            "total": total,
            "entity_count": net.entity_count(),
            "relationship_count": net.relationship_count(),
            "pinned_count": self.thalamus.pinned_count(),
            "hebbian": hebb.stats(),
            "by_type": dict(by_type.most_common()),
            "by_project": dict(by_project.most_common(10)),
            "by_scope": dict(by_scope.most_common(10)),
            "by_region": dict(by_region.most_common()),
            "access": {"hot": hot, "lukewarm": lukewarm, "cold": cold},
            "age": {
                "<7d": age_lt7,
                "7-30d": age_7_30,
                "30-90d": age_30_90,
                "90-365d": age_90_365,
                ">1yr": age_over365,
            },
            "decay_candidates": decay_candidates,
            "filter": {"project": project or None, "agent_id": agent_id or None},
        }

    def memories(self) -> list[dict[str, Any]]:
        """Every stored memory: its metadata fields plus ``id`` and ``content``."""
        hc = self.hippocampus
        meta_by_id = {m["id"]: m for m in hc.get_all_metadata()}
        return [
            {**meta_by_id.get(m["id"], {}), "id": m["id"], "content": m["content"]}
            for m in hc.get_all_content()
        ]

    def scan_credentials(self, fix: bool = False) -> dict[str, Any]:
        """Look for credentials in what is already stored; optionally remove them.

        Returns ``scanned`` (number of memories looked at), ``found`` (one
        entry per affected memory or summary, without the credential) and
        ``fixed``.  With *fix*, the affected text is rewritten in place and
        the entity graph is rebuilt, since an entity may have been derived
        from the text that was removed.
        """
        hc = self.hippocampus
        found = hc.scan_credentials(fix=fix)
        if fix and found and self.neocortex.entity_count() > 0:
            self.consolidate()
        logger.info(
            "credential scan: %d record(s) affected%s",
            len(found),
            ", blanked out" if fix and found else "",
        )
        return {"scanned": hc.count(), "found": found, "fixed": bool(fix and found)}

    def backup(self, dest: Path | str) -> dict[str, Any]:
        """Copy the data directory to the new directory *dest*.

        Everyone can keep using the data directory, this engine included:
        recalls and stores wait while the vector index is copied.  The copy
        is a complete data directory; restore it by putting it in place of
        the original while no client is running.  Raises
        :class:`myelin.backup.BackupError` when no backup could be made.
        """
        return backup_data_dir(self.cfg.data_dir, Path(dest))

    def reindex(
        self, progress: Callable[[int, int], None] | None = None
    ) -> dict[str, Any]:
        """Embed every memory again and build the vector index anew.

        Repairs a data directory whose index an older release damaged (some
        memories have no vector any more, and searching fails or takes the
        process down) and applies a changed embedding model.  Text, metadata
        and ids are kept, so pins, co-access links and the entity graph still
        fit.  Other processes on the directory wait until it is done.

        *progress* is called with the number of records done and the total.
        Returns ``memories``, ``summaries``, ``embedding_model``, ``seconds``.
        """
        started = time.monotonic()
        report = self.hippocampus.reindex(progress)
        seconds = round(time.monotonic() - started, 1)
        logger.info(
            "reindexed %d memories and %d summaries in %s s",
            report["memories"],
            report["summaries"],
            seconds,
        )
        return {
            **report,
            "embedding_model": self.cfg.embedding_model,
            "seconds": seconds,
        }

    def consolidate(self) -> dict[str, Any]:
        """Replay episodic memories into the semantic network (CLS)."""
        hc = self.hippocampus
        net = self.neocortex

        from .store import replay

        memories = hc.get_all_content()
        result = replay(memories, net)
        return {
            "memories_replayed": result.memories_replayed,
            "entities_found": result.entities_found,
            "relationships_created": result.relationships_created,
        }

    def ingest(
        self,
        path: str,
        *,
        project: str = "",
        scope: str = "",
        source: str = "ingest",
        recursive: bool = True,
    ) -> dict[str, Any]:
        """Bulk-load content from a file or directory into memory.

        Supports ``.txt``, ``.md`` (with optional YAML frontmatter), and
        ``.json`` (array of objects with a ``"content"`` key, as produced by
        ``myelin export``).  When *path* is a directory every supported file
        under it is ingested.

        Frontmatter metadata in Markdown/text files overrides the *project*,
        *scope*, *language*, *memory_type*, *tags*, and *source* defaults.
        A memory is shared unless its file names an ``agent_id``, as the
        files written by ``export``, ``export-md`` and ``obsidian-export`` do
        for a memory that belongs to one agent.

        Returns a summary dict with ``stored``, ``skipped``, and ``errors``.
        """
        from .integrations.ingest import ingest_directory, ingest_file

        p = Path(path)
        if p.is_dir():
            result: IngestResult = ingest_directory(
                p,
                store_fn=self.store,
                default_project=project,
                default_scope=scope,
                default_source=source,
                recursive=recursive,
            )
        else:
            result = ingest_file(
                p,
                store_fn=self.store,
                default_project=project,
                default_scope=scope,
                default_source=source,
            )
        return {
            "stored": result.stored,
            "skipped": result.skipped,
            "errors": result.errors,
        }

    def pin(self, memory_id: str, priority: int = 1, label: str = "") -> dict[str, Any]:
        """Pin a memory for always-available retrieval (thalamic relay)."""
        self.thalamus.pin(memory_id, priority, label or None)
        return {"memory_id": memory_id, "status": "pinned", "priority": priority}

    def unpin(self, memory_id: str) -> dict[str, Any]:
        """Remove a pinned memory from the thalamic buffer."""
        existed = self.thalamus.unpin(memory_id)
        return {
            "memory_id": memory_id,
            "status": "unpinned" if existed else "not_found",
        }

    def debug_recall(
        self,
        query: str,
        n_results: int = 5,
        project: str = "",
        language: str = "",
        scope: str = "",
        memory_type: str = "",
        agent_id: str = "",
    ) -> dict[str, Any]:
        """Recall, and report how each result got its score.

        Every result carries ``steps``: the ranking stages that touched it,
        in order, each with the score it left behind and, where the stage
        measured something, that number (``signal``).  The steps are recorded
        by the recall itself, so they describe this run exactly.

        Also reports what the query planner inferred and which filters were
        applied automatically vs. explicitly.
        """
        from .recall.query_planner import plan as _plan_query
        from .store.amygdala import passes_gate

        hc = self.hippocampus
        qplan = _plan_query(query)
        # Whether the query text itself would be accepted as a memory: a very
        # short query explains some odd results.
        gate_ok, gate_reason = passes_gate(query, cfg=self.cfg)

        # hc.recall() and hebbian.boost() rather than self.recall(): a
        # diagnostic call must not reinforce co-access links or touch pins.
        results = hc.recall(
            query,
            n_results=n_results,
            project=project or None,
            language=language or None,
            scope=scope or None,
            memory_type=memory_type or None,
            agent_id=agent_id,
            reference_date=datetime.now(UTC),
        )
        if results:
            results = self.hebbian.boost(results)
        hebbian_weights = self.hebbian.lookup_weights([r.memory.id for r in results])

        def last(result: RecallResult, *stages: str) -> ScoreStep | None:
            return next((s for s in reversed(result.steps) if s.stage in stages), None)

        debug_results = []
        for rank, r in enumerate(results, start=1):
            similarity = last(r, "similarity")
            reranked = last(r, "merged_reranker", "reranker")
            preview = self._scrub(r.memory.content)
            if len(preview) > 150:
                preview = preview[:147] + "..."
            debug_results.append(
                {
                    "rank": rank,
                    "id": r.memory.id,
                    "final_score": round(r.score, 4),
                    # Cosine similarity in the search that found the memory.
                    "bi_encoder_sim": round(similarity.score, 4)
                    if similarity
                    else None,
                    # The cross-encoder's raw score for (query, memory).
                    "ce_score": (
                        round(reranked.signal, 4)
                        if reranked and reranked.signal is not None
                        else None
                    ),
                    "hebbian_weight": hebbian_weights.get(r.memory.id, 0.0),
                    "memory_type": r.memory.metadata.memory_type,
                    "scope": r.memory.metadata.scope,
                    "project": r.memory.metadata.project,
                    "access_count": r.memory.access_count,
                    "content_preview": preview,
                    "steps": [
                        {
                            "stage": s.stage,
                            "score": round(s.score, 4),
                            "signal": None if s.signal is None else round(s.signal, 4),
                        }
                        for s in r.steps
                    ],
                }
            )

        return {
            "query": query,
            "query_plan": {
                "memory_type": qplan.memory_type,
                "scope_hint": qplan.scope_hint,
                "signals": qplan.signals,
            },
            "gate_check": {"would_store": gate_ok, "reason": gate_reason},
            "filters_applied": {
                "project": project or None,
                "language": language or None,
                "scope": scope or None,
                "memory_type": memory_type or None,
                "agent_id": agent_id or None,
                "auto_memory_type": qplan.memory_type if not memory_type else None,
                "auto_scope": qplan.scope_hint if not scope else None,
            },
            "memory_count": hc.count(),
            "results": debug_results,
        }
