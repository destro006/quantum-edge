"""
Claude reviewer (owner's request, 2026-12-09): the owner's Claude Code session reviews each new HARMAN candidate
on a schedule and records AGREE / DISAGREE with a reason. No API key and no extra cost: the review runs in the
owner's own Claude subscription. It never opens, skips or sizes a trade.

Forward-only by construction:
  * GET  /api/signals/claude-review/pending  lists only candidates that became known within PENDING_MAX_AGE_S,
    each with the candles up to its entry only (nothing after it);
  * POST /api/signals/claude-review          accepts a verdict only while the candidate is younger than
    VERDICT_MAX_AGE_S and only with the CLAUDE_REVIEW_TOKEN secret (header X-Review-Token);
  * the real result is filled in later from the same HARMAN replay the chart uses.

Rule, fixed before any result (PROMOTE = it may later join the decision as a filter; nothing switches by itself):
  after >= MIN_RESOLVED resolved reviews with >= MIN_PER_SIDE AGREE and DISAGREE:
  PROMOTE if PF(AGREE) >= PF(all) + 0.15 and PF(DISAGREE) < PF(all); otherwise REJECT. Before that: MEASURING.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hmac
import logging
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

MEASURE_FROM = 1796774400  # 2026-12-09 00:00 UTC
PENDING_MAX_AGE_S = 3 * 3600
VERDICT_MAX_AGE_S = 4 * 3600
MIN_RESOLVED = 60
MIN_PER_SIDE = 15
PF_EDGE = 0.15
CORE_PAIRS = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT", "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT")

DDL = """
CREATE TABLE IF NOT EXISTS claude_review (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    known INTEGER NOT NULL,
    direction TEXT NOT NULL,
    engine TEXT,
    verdict TEXT NOT NULL,          -- AGREE | DISAGREE
    confidence INTEGER,
    reason_tr TEXT,
    reviewed_at TEXT NOT NULL,
    outcome TEXT,                   -- WIN | LOSS | NULL while open
    net_r REAL,
    resolved_at TEXT,
    UNIQUE (symbol, known)
);
"""


def _db_path() -> Path:
    from app.config import settings

    return Path(settings.resolved_data_dir) / "qe_claude_review.db"


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    p = path or _db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(DDL)
    return conn


def token_ok(given: Optional[str]) -> Optional[bool]:
    """None when no token is configured (writes disabled), else whether `given` matches."""
    secret = os.environ.get("CLAUDE_REVIEW_TOKEN") or ""
    if not secret:
        return None
    return bool(given) and hmac.compare_digest(str(given), secret)


def reviewed_keys_sync(path: Optional[Path] = None) -> set[tuple[str, int]]:
    conn = _connect(path)
    try:
        return {(str(r["symbol"]), int(r["known"])) for r in conn.execute("SELECT symbol, known FROM claude_review")}
    finally:
        conn.close()


def record_sync(c: dict[str, Any], verdict: str, confidence: Optional[int], reason_tr: str, path: Optional[Path] = None) -> bool:
    conn = _connect(path)
    try:
        cur = conn.execute(
            "INSERT OR IGNORE INTO claude_review (symbol, known, direction, engine, verdict, confidence, reason_tr, reviewed_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (c["symbol"], int(c["known"]), c["direction"], c.get("engine"), verdict, confidence, reason_tr[:600],
             datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        return cur.rowcount == 1
    finally:
        conn.close()


def _compact_bars(bars: list[dict[str, Any]], until_ts: int, n: int) -> list[list[float]]:
    rows = [b for b in bars if int(b["time"]) + 14400 <= until_ts][-n:]
    return [[int(b["time"]), round(float(b["open"]), 8), round(float(b["high"]), 8), round(float(b["low"]), 8),
             round(float(b["close"]), 8)] for b in rows]


async def pending(now_ts: Optional[float] = None) -> list[dict[str, Any]]:
    """Fresh HARMAN candidates not reviewed yet, each with what was known at its entry and nothing after."""
    from app.market.history import load_deep_chart_history
    from app.market.signal_ledger import _context_4h, get_all_engine_signals
    from app.quant import harman_fixes as hf

    now = float(now_ts if now_ts is not None else time.time())
    done = await asyncio.to_thread(reviewed_keys_sync)
    btc_ctx = await _context_4h("BTC/USDT")
    out: list[dict[str, Any]] = []
    for sym in CORE_PAIRS:
        try:
            pack = await get_all_engine_signals(symbol=sym)
        except Exception as exc:
            logger.info("Claude review: %s unavailable (%s)", sym, exc)
            continue
        for s in (pack.get("blend") or {}).get("signals") or []:
            known = int(s["entry_ts"])
            if known < MEASURE_FROM or not (0 <= now - known <= PENDING_MAX_AGE_S) or (sym, known) in done:
                continue
            sig = dict(s)
            hf.add_context(sig, await _context_4h(sym), btc_ctx)
            try:
                hist = await load_deep_chart_history(sym, timeframe="4h", range_key="1A", include_warmup_bars=0)
                bars4 = hist.get("_all_with_warmup") or hist.get("candles") or []
            except Exception:
                bars4 = []
            out.append({
                "symbol": sym, "known": known, "direction": sig["direction"], "engine": sig.get("engine"),
                "score": sig.get("score"), "voters": sig.get("voters"), "rule_tr": sig.get("reason_tr"),
                "entry_price": sig.get("entry_price"), "stop_loss": sig.get("stop_loss"), "target": sig.get("target"),
                "market_condition": sig.get("feat"),
                "bars_4h_before_entry": _compact_bars(bars4, known, 30),  # [time, open, high, low, close], closed before entry
            })
    return out


async def submit(body: dict[str, Any], now_ts: Optional[float] = None) -> dict[str, Any]:
    from app.market.signal_ledger import get_all_engine_signals

    now = float(now_ts if now_ts is not None else time.time())
    sym, known = str(body.get("symbol") or ""), int(body.get("known") or 0)
    verdict = str(body.get("verdict") or "").upper()
    if verdict not in ("AGREE", "DISAGREE"):
        return {"ok": False, "error": "verdict must be AGREE or DISAGREE"}
    if not (0 <= now - known <= VERDICT_MAX_AGE_S) or known < MEASURE_FROM:
        return {"ok": False, "error": "candidate too old or before the measurement start (forward-only)"}
    pack = await get_all_engine_signals(symbol=sym)
    sig = next((s for s in (pack.get("blend") or {}).get("signals") or [] if int(s["entry_ts"]) == known), None)
    if sig is None:
        return {"ok": False, "error": "no HARMAN candidate with that symbol and time"}
    conf = body.get("confidence")
    conf_i = max(0, min(100, int(conf))) if conf is not None else None
    stored = await asyncio.to_thread(
        record_sync, {"symbol": sym, "known": known, "direction": sig["direction"], "engine": sig.get("engine")},
        verdict, conf_i, str(body.get("reason_tr") or ""),
    )
    return {"ok": True, "stored": stored}


def unresolved_sync(path: Optional[Path] = None) -> list[dict[str, Any]]:
    conn = _connect(path)
    try:
        return [dict(r) for r in conn.execute("SELECT id, symbol, known FROM claude_review WHERE outcome IS NULL")]
    finally:
        conn.close()


def resolve_sync(row_id: int, outcome: str, net_r: float, path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute("UPDATE claude_review SET outcome=?, net_r=?, resolved_at=? WHERE id=? AND outcome IS NULL",
                     (outcome, float(net_r), datetime.now(timezone.utc).isoformat(), int(row_id)))
        conn.commit()
    finally:
        conn.close()


async def resolve_outcomes_once() -> int:
    from app.market.signal_ledger import get_all_engine_signals

    rows = await asyncio.to_thread(unresolved_sync)
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_sym.setdefault(r["symbol"], []).append(r)
    done = 0
    for sym, items in by_sym.items():
        try:
            pack = await get_all_engine_signals(symbol=sym)
        except Exception:
            continue
        sigs = {int(s["entry_ts"]): s for s in ((pack.get("blend") or {}).get("signals") or [])}
        for r in items:
            s = sigs.get(int(r["known"]))
            if s and s.get("outcome") in ("WIN", "LOSS") and s.get("net_r") is not None:
                await asyncio.to_thread(resolve_sync, r["id"], s["outcome"], float(s["net_r"]))
                done += 1
    return done


def _stats(rs: list[float]) -> dict[str, Any]:
    if not rs:
        return {"count": 0, "pf": None, "net_r": 0.0}
    gw = sum(r for r in rs if r > 0)
    gl = -sum(r for r in rs if r < 0)
    return {"count": len(rs), "win_rate_pct": round(100.0 * sum(r > 0 for r in rs) / len(rs), 1),
            "net_r": round(sum(rs), 2), "pf": round(gw / gl, 2) if gl > 0 else None}


def verdict_rule(all_s: dict[str, Any], agree: dict[str, Any], disagree: dict[str, Any]) -> str:
    if all_s["count"] < MIN_RESOLVED or agree["count"] < MIN_PER_SIDE or disagree["count"] < MIN_PER_SIDE:
        return "MEASURING"
    inf = float("inf")
    pf_all = all_s["pf"] if all_s["pf"] is not None else inf
    pf_ag = agree["pf"] if agree["pf"] is not None else inf
    pf_dis = disagree["pf"] if disagree["pf"] is not None else inf
    return "PROMOTE" if pf_ag >= pf_all + PF_EDGE and pf_dis < pf_all else "REJECT"


def report_sync(path: Optional[Path] = None, limit: int = 20) -> dict[str, Any]:
    conn = _connect(path)
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM claude_review ORDER BY id DESC")]
    finally:
        conn.close()
    done = [r for r in rows if r["outcome"] in ("WIN", "LOSS") and r["net_r"] is not None]
    all_s = _stats([float(r["net_r"]) for r in done])
    agree = _stats([float(r["net_r"]) for r in done if r["verdict"] == "AGREE"])
    disagree = _stats([float(r["net_r"]) for r in done if r["verdict"] == "DISAGREE"])
    return {
        "writes_enabled": token_ok("") is not None,
        "measure_from": datetime.fromtimestamp(MEASURE_FROM, tz=timezone.utc).isoformat(),
        "rule_tr": (f"{MIN_RESOLVED} sonuçlanmış inceleme (her iki tarafta en az {MIN_PER_SIDE}) sonrası: KATILDIKLARI "
                    f"tüm adaylardan en az {PF_EDGE} daha yüksek kâr faktörü, KATILMADIKLARI daha düşükse TERFİ; değilse RED. "
                    "İşlem açmaz; yalnızca ileriye dönük ölçülür."),
        "reviewed": len(rows), "resolved": len(done), "all": all_s, "agree": agree, "disagree": disagree,
        "verdict": verdict_rule(all_s, agree, disagree),
        "recent": [{k: r[k] for k in ("symbol", "known", "direction", "engine", "verdict", "confidence", "reason_tr", "outcome", "net_r")}
                   for r in rows[:limit]],
    }


async def background_claude_review_outcome_loop() -> None:
    await asyncio.sleep(300)
    while True:
        try:
            n = await resolve_outcomes_once()
            if n:
                logger.info("Claude review ledger: %d outcomes filled in", n)
        except Exception as exc:
            logger.warning("Claude review outcome loop error: %s", exc)
        await asyncio.sleep(1800)
