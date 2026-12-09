"""
HARMAN vs HARMAN-FIX forward shadow (owner's choice, 2026-12-09).

HARMAN-FIX (app/quant/harman_fixes.py) drops engine candidates in the conditions where the engine kept losing in
2021-2023 AND 2024-2025. Backtests could not settle it (better PF and drawdown in every period, 1.1 R less net in
2026), so both blends are recorded from MEASURE_FROM on, each signal with its real result (the same deterministic
replay the chart shows), and compared on signals that appear after that moment only.

Rule, fixed before any result: once HARMAN has >= MIN_RESOLVED resolved signals since MEASURE_FROM,
PROMOTE if HARMAN-FIX's PF >= HARMAN's PF and its net R >= HARMAN's net R; otherwise REJECT. While PROMOTE the
autonomous test trader takes HARMAN-FIX's signals; a later REJECT (or an unreadable ledger) switches it back.

Gold (2026-12-09): the gold HARMAN skips signals known in the Asian session (tools/gold_accuracy_study.py passed
its pre-set rule). XAUUSD's filtered (GOLD_HARMAN) and unfiltered (GOLD_ALL) blends are recorded the same way.
Rule, fixed now: once GOLD_HARMAN has >= GOLD_MIN_RESOLVED resolved signals, KEEP the filter if its PF >= the
unfiltered PF; otherwise REVERT (the filter turns off). An unreadable ledger keeps the filter on.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
from typing import Any, Optional

logger = logging.getLogger(__name__)

MEASURE_FROM = 1796774400  # 2026-12-09 00:00 UTC: only signals known after this count
MIN_RESOLVED = 60
CORE_PAIRS = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT", "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT")
VARIANTS = {"HARMAN": "blend", "HARMAN_FIX": "blend_challenger"}
GOLD_SYMBOL = "XAUUSD"
GOLD_VARIANTS = {"GOLD_HARMAN": "blend", "GOLD_ALL": "blend_unfiltered"}
GOLD_MIN_RESOLVED = 30
LOOP_SEC = 3600

_ACTIVE = False
_GOLD_FILTER = True

DDL = """
CREATE TABLE IF NOT EXISTS harman_shadow (
    variant TEXT NOT NULL,
    symbol TEXT NOT NULL,
    entry_ts INTEGER NOT NULL,
    direction TEXT NOT NULL,
    engine TEXT,
    outcome TEXT,          -- WIN | LOSS | OPEN
    net_r REAL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (variant, symbol, entry_ts)
);
"""


def is_active() -> bool:
    """True while HARMAN-FIX has been promoted by the forward rule."""
    return _ACTIVE


def set_active(on: bool) -> None:
    global _ACTIVE
    _ACTIVE = bool(on)


def gold_filter_on() -> bool:
    """True unless the gold session filter's forward check said REVERT."""
    return _GOLD_FILTER


def set_gold_filter(on: bool) -> None:
    global _GOLD_FILTER
    _GOLD_FILTER = bool(on)


def gold_verdict_rule(filtered: dict[str, Any], unfiltered: dict[str, Any]) -> str:
    if filtered["count"] < GOLD_MIN_RESOLVED:
        return "MEASURING"
    pf_f = filtered["pf"] if filtered["pf"] is not None else float("inf")
    pf_u = unfiltered["pf"] if unfiltered["pf"] is not None else float("inf")
    return "KEEP" if pf_f >= pf_u else "REVERT"


def _db_path() -> Path:
    from app.config import settings

    return Path(settings.resolved_data_dir) / "qe_harman_shadow.db"


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    p = path or _db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(DDL)
    return conn


def store_sync(variant: str, symbol: str, signals: list[dict[str, Any]], path: Optional[Path] = None) -> int:
    """Insert new signals known after MEASURE_FROM and refresh outcomes of open ones. Returns new rows."""
    rows = [s for s in signals if int(s.get("entry_ts") or 0) >= MEASURE_FROM]
    if not rows:
        return 0
    now = datetime.now(timezone.utc).isoformat()
    conn = _connect(path)
    try:
        before = conn.total_changes
        for s in rows:
            outcome = str(s.get("outcome") or "OPEN")
            net = s.get("net_r")
            conn.execute(
                "INSERT INTO harman_shadow (variant, symbol, entry_ts, direction, engine, outcome, net_r, recorded_at)"
                " VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(variant, symbol, entry_ts) DO UPDATE SET"
                " outcome=excluded.outcome, net_r=excluded.net_r WHERE harman_shadow.outcome='OPEN'",
                (variant, symbol, int(s["entry_ts"]), str(s["direction"]), s.get("engine"), outcome,
                 None if net is None else float(net), now),
            )
        conn.commit()
        return conn.total_changes - before
    finally:
        conn.close()


def _stats(rs: list[float]) -> dict[str, Any]:
    if not rs:
        return {"count": 0, "pf": None, "net_r": 0.0}
    gw = sum(r for r in rs if r > 0)
    gl = -sum(r for r in rs if r < 0)
    return {"count": len(rs), "win_rate_pct": round(100.0 * sum(r > 0 for r in rs) / len(rs), 1),
            "net_r": round(sum(rs), 2), "pf": round(gw / gl, 3) if gl > 0 else None}


def verdict_rule(champ: dict[str, Any], chall: dict[str, Any]) -> str:
    if champ["count"] < MIN_RESOLVED:
        return "MEASURING"
    pf_c = champ["pf"] if champ["pf"] is not None else float("inf")
    pf_x = chall["pf"] if chall["pf"] is not None else float("inf")
    return "PROMOTE" if pf_x >= pf_c and chall["net_r"] >= champ["net_r"] else "REJECT"


def report_sync(path: Optional[Path] = None) -> dict[str, Any]:
    conn = _connect(path)
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM harman_shadow ORDER BY entry_ts DESC").fetchall()]
    finally:
        conn.close()
    done = {v: [float(r["net_r"]) for r in rows if r["variant"] == v and r["outcome"] in ("WIN", "LOSS") and r["net_r"] is not None]
            for v in (*VARIANTS, *GOLD_VARIANTS)}
    champ, chall = _stats(done["HARMAN"]), _stats(done["HARMAN_FIX"])
    g_f, g_u = _stats(done["GOLD_HARMAN"]), _stats(done["GOLD_ALL"])
    gold = {"rule_tr": (f"XAUUSD: seans filtreli HARMAN'ın {GOLD_MIN_RESOLVED} sonuçlanmış sinyalinden sonra kâr faktörü "
                        "filtresiz sürümden düşük değilse filtre KALIR; düşükse filtre kapanır (GERİ AL)."),
            "filtered": g_f, "unfiltered": g_u, "verdict": gold_verdict_rule(g_f, g_u), "filter_on": gold_filter_on()}
    return {
        "measure_from": datetime.fromtimestamp(MEASURE_FROM, tz=timezone.utc).isoformat(),
        "rule_tr": (f"HARMAN'ın {MIN_RESOLVED} sonuçlanmış sinyalinden sonra: HARMAN-FIX'in kâr faktörü ve net R'si "
                    "HARMAN'dan düşük değilse TERFİ (test işlemcisi HARMAN-FIX sinyallerini alır); değilse RED."),
        "harman": champ, "harman_fix": chall, "verdict": verdict_rule(champ, chall), "active": is_active(),
        "open": {v: sum(1 for r in rows if r["variant"] == v and r["outcome"] == "OPEN") for v in VARIANTS},
        "recent": [r for r in rows if r["variant"] in VARIANTS][:30],
        "gold": gold,
    }


async def refresh_switch() -> str:
    try:
        v = str((await asyncio.to_thread(report_sync)).get("verdict") or "MEASURING")
    except Exception as exc:
        logger.warning("HARMAN shadow verdict unavailable (%s); trading HARMAN", exc)
        v = "UNKNOWN"
    was = is_active()
    set_active(v == "PROMOTE")
    if was != is_active():
        logger.warning("HARMAN-FIX %s (forward verdict %s)", "ON" if is_active() else "OFF", v)
    try:
        gv = str(((await asyncio.to_thread(report_sync)).get("gold") or {}).get("verdict") or "MEASURING")
    except Exception:
        gv = "UNKNOWN"
    g_was = gold_filter_on()
    set_gold_filter(gv != "REVERT")
    if g_was != gold_filter_on():
        logger.warning("Gold session filter %s (forward verdict %s)", "ON" if gold_filter_on() else "OFF", gv)
    return v


async def record_cycle() -> int:
    from app.market.signal_ledger import get_all_engine_signals

    total = 0
    for sym in CORE_PAIRS:
        try:
            pack = await get_all_engine_signals(symbol=sym)
        except Exception as exc:
            logger.info("HARMAN shadow skipped %s: %s", sym, exc)
            continue
        for variant, key in VARIANTS.items():
            blend = pack.get(key) or {}
            if blend.get("enabled"):
                total += await asyncio.to_thread(store_sync, variant, sym, blend.get("signals") or [])
        await asyncio.sleep(0)
    try:
        pack = await get_all_engine_signals(symbol=GOLD_SYMBOL)
        for variant, key in GOLD_VARIANTS.items():
            blend = pack.get(key) or {}
            if blend.get("enabled"):
                total += await asyncio.to_thread(store_sync, variant, GOLD_SYMBOL, blend.get("signals") or [])
    except Exception as exc:
        logger.info("HARMAN shadow skipped %s: %s", GOLD_SYMBOL, exc)
    return total


async def background_harman_shadow_loop() -> None:
    await asyncio.sleep(30)  # stay off the volume during boot; the switch is OFF until the first read anyway
    await refresh_switch()
    await asyncio.sleep(270)
    while True:
        try:
            n = await record_cycle()
            if n:
                logger.info("HARMAN shadow: %d rows written", n)
            await refresh_switch()
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("HARMAN shadow cycle error")
        await asyncio.sleep(LOOP_SEC)
