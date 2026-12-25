"""V11 daemon debloat: the five legacy shadow loops run as ONE sequential, lag-aware scheduler.

Before V11 each of these ran as its own asyncio task (five tasks waking independently, each opening its own SQLite
connection, sometimes in the same second as a NOVA evaluation):
  meta_shadow (NFI candidate meta-labels, every 15 min), harman_shadow (hourly), and the outcome fillers of the
  fable / tradingagents / claude-review ledgers (every 30 min).
Now one task runs whichever job is due, one at a time, and postpones all of them by `BUSY_BACKOFF_SEC` while the
event loop is busy (p95 lag above `BUSY_LAG_MS`), so live ticks, the NOVA core and the daily governor stay first.
The two switch reads that other engines depend on (NFI confluence switch, HARMAN switch) still happen 30 s after boot.

`QE_LEGACY_SHADOW_MODE`: `coalesced` (default) | `off` (only the boot switch reads) | `legacy` (old separate loops).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

BUSY_LAG_MS = 250.0
BUSY_BACKOFF_SEC = 300.0
TICK_SEC = 60.0


@dataclass
class ShadowJob:
    name: str
    interval_sec: float
    first_delay_sec: float
    run: Callable[[], Awaitable[Any]]
    next_ts: float = 0.0
    runs: int = 0
    errors: int = 0
    last_sec: float = 0.0
    last_error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def shadow_mode() -> str:
    m = str(os.getenv("QE_LEGACY_SHADOW_MODE") or "coalesced").strip().lower()
    return m if m in ("coalesced", "off", "legacy") else "coalesced"


def _jobs() -> list[ShadowJob]:
    from app.ai import claude_reviewer, fable_decider, tradingagents_shadow
    from app.market import harman_shadow, meta_shadow

    async def _meta() -> Any:
        n = await meta_shadow.record_cycle()
        await meta_shadow.refresh_confluence_switch()
        return n

    async def _harman() -> Any:
        n = await harman_shadow.record_cycle()
        await harman_shadow.refresh_switch()
        return n

    return [
        ShadowJob("meta_shadow", float(meta_shadow.LOOP_SEC), 120.0, _meta),
        ShadowJob("fable_outcomes", 1800.0, 180.0, fable_decider.resolve_outcomes_once),
        ShadowJob("tradingagents_outcomes", 1800.0, 240.0, tradingagents_shadow.resolve_outcomes_once),
        ShadowJob("harman_shadow", float(harman_shadow.LOOP_SEC), 300.0, _harman),
        ShadowJob("claude_review_outcomes", 1800.0, 330.0, claude_reviewer.resolve_outcomes_once),
    ]


_STATE: dict[str, Any] = {"mode": None, "jobs": [], "postponed": 0, "started_ts": 0.0}


def _busy() -> bool:
    try:
        from app.services.perf_monitor import event_loop_monitor

        return float(event_loop_monitor.metrics().get("p95_lag_ms") or 0.0) > BUSY_LAG_MS
    except Exception:
        return False


async def run_due_jobs(jobs: list[ShadowJob], now: float, busy: bool = False) -> int:
    """Runs every due job once, sequentially. Busy loop -> everything due is pushed back. Returns jobs run."""
    ran = 0
    for job in jobs:
        if now < job.next_ts:
            continue
        if busy:
            job.next_ts = now + BUSY_BACKOFF_SEC
            _STATE["postponed"] = int(_STATE.get("postponed", 0)) + 1
            continue
        t0 = time.perf_counter()
        try:
            await job.run()
            job.runs += 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            job.errors += 1
            job.last_error = f"{type(exc).__name__}: {str(exc)[:120]}"
            logger.warning("Legacy shadow job %s failed: %s", job.name, exc)
        job.last_sec = round(time.perf_counter() - t0, 3)
        job.next_ts = time.time() + job.interval_sec
        ran += 1
        await asyncio.sleep(0)  # yield between jobs
    return ran


async def background_legacy_shadow_scheduler() -> None:
    from app.market import harman_shadow, meta_shadow

    mode = shadow_mode()
    _STATE.update({"mode": mode, "started_ts": time.time()})
    await asyncio.sleep(30.0)  # stay off the volume during boot
    for refresh in (meta_shadow.refresh_confluence_switch, harman_shadow.refresh_switch):
        try:
            await refresh()
        except Exception as exc:
            logger.warning("Legacy shadow boot switch read failed: %s", exc)
    if mode == "off":
        return
    jobs = _jobs()
    t0 = time.time() - 30.0
    for j in jobs:
        j.next_ts = t0 + j.first_delay_sec
    _STATE["jobs"] = jobs
    while True:
        await run_due_jobs(jobs, time.time(), busy=_busy())
        await asyncio.sleep(TICK_SEC)


def scheduler_status() -> dict[str, Any]:
    return {
        "mode": _STATE.get("mode") or shadow_mode(),
        "postponed_for_load": int(_STATE.get("postponed", 0)),
        "jobs": [
            {"name": j.name, "interval_sec": j.interval_sec, "runs": j.runs, "errors": j.errors, "last_sec": j.last_sec,
             "next_in_sec": round(max(0.0, j.next_ts - time.time()), 0), "last_error": j.last_error}
            for j in _STATE.get("jobs") or []
        ],
    }
