"""Background maintenance: the periodic decay timer.

:class:`DecayTimer` calls a function every N hours on a daemon thread.  The
MCP server starts the engine's timer in its lifespan when
``decay_interval_hours`` is set, so stale memories are pruned without anyone
running ``myelin decay``.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class DecayTimer:
    """Calls *fn* repeatedly on a background thread every *interval_hours* hours.

    - ``interval_hours <= 0`` disables the timer; ``start()`` is a no-op.
    - Exceptions raised by *fn* are logged and swallowed so the loop continues.
    - ``stop()`` signals the thread and waits up to 2 s for a clean shutdown.
    """

    def __init__(self, fn: Callable[[], Any], interval_hours: float) -> None:
        self._fn = fn
        self._interval = interval_hours * 3600.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background timer thread (idempotent)."""
        if self._interval <= 0:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            daemon=True,
            name="myelin-decay-timer",
        )
        self._thread.start()
        logger.debug("decay timer started (interval=%.1fh)", self._interval / 3600.0)

    def stop(self) -> None:
        """Signal the timer to stop and wait for the thread to exit."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    @property
    def is_running(self) -> bool:
        """True while the background thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop.wait(timeout=self._interval):
            try:
                self._fn()
            except Exception:
                logger.exception("decay timer: error during sweep")


__all__ = ["DecayTimer"]
