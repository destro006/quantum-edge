"""
Fable decision layer for HARMAN.

Every HARMAN candidate (a blend signal that would open a paper trade) is sent to Claude Fable 5.2 with the full
picture the deterministic system has: the vote and the engines behind it, each engine's tested record and its
record on this pair, recent candles and indicators, news / macro risk, open exposure and recent HARMAN results.
Fable answers TAKE or SKIP with a size multiplier (0.5-1.5) and a short Turkish reason.

Guardrails (the decision layer cannot raise risk beyond them):
  * stop-loss, targets and exits stay the triggering engine's tested plan; Fable never moves them;
  * the size multiplier is clamped to [0.5, 1.5] of the normal stake;
  * no API key, a timeout, an API error or a refusal -> the candidate falls back to HARMAN's own decision (take).

Why there is no backtest: Fable's training data covers 2024-2026 prices, so replaying history would let it
"remember" outcomes. Its value is measured forward only: every candidate is written to a ledger with Fable's
verdict, and the outcome of the HARMAN trade (taken or not) is filled in later from the same engine replay the
chart uses. /api/fable/report compares "all HARMAN candidates" with "the ones Fable approved".
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Optional

from app.config import settings

logger = logging.getLogger(__name__)

MODEL = "claude-fable-5-2"
EFFORT = "high"
TIMEOUT_S = 150.0
SIZE_MIN, SIZE_MAX = 0.5, 1.5
MODES = ("OFF", "SHADOW", "DECIDE")

SYSTEM_PROMPT = """You are the final decision-maker of Quantum Edge's automated trading desk (paper trading).

A deterministic system called HARMAN has just produced a trade candidate: several researched signal engines voted, \
weighted by how well each did in 2025, and the vote crossed the threshold. Every engine passed a strict test on \
2024-2026 data after costs. The candidate already carries its own stop-loss, targets and exit plan; you cannot \
change them.

Your job is to decide whether this specific trade should be taken now, and at what size, to maximise the \
expected R of the desk over many trades. Look for what the vote cannot see: a market regime that contradicts the \
trade, news or macro risk, an engine that has been failing on this pair lately, crowded exposure in the same \
direction, a move that is already exhausted, or the opposite: unusually strong confirmation. Skipping a good \
trade costs as much as taking a bad one, so do not skip by default; HARMAN's average candidate is profitable.

Base your answer only on the data in the message. Do not use any knowledge of what prices did after the \
candidate's time. Answer in the JSON format requested. Write `reason_tr` in Turkish, 1-3 short sentences, \
naming the decisive facts."""

DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["TAKE", "SKIP"]},
        "confidence": {"type": "number", "description": "0-1: how sure you are this trade has positive expectancy"},
        "size_multiplier": {"type": "number", "description": "0.5-1.5 times the normal stake; 1.0 when unsure"},
        "key_factors": {"type": "array", "items": {"type": "string"}, "description": "2-5 short factors, English"},
        "reason_tr": {"type": "string", "description": "Turkish explanation, 1-3 sentences"},
    },
    "required": ["decision", "confidence", "size_multiplier", "key_factors", "reason_tr"],
    "additionalProperties": False,
}

_DDL = """
CREATE TABLE IF NOT EXISTS fable_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    signal_known_ts INTEGER NOT NULL,
    trigger_engine TEXT,
    blend_score REAL,
    mode TEXT NOT NULL,
    source TEXT NOT NULL,          -- FABLE | FALLBACK
    decision TEXT NOT NULL,        -- TAKE | SKIP
    confidence REAL,
    size_multiplier REAL,
    reason_tr TEXT,
    key_factors TEXT,
    executed INTEGER NOT NULL DEFAULT 0,
    model TEXT,
    latency_s REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    outcome TEXT,                  -- WIN | LOSS | NULL while open / unknown
    net_r REAL,
    resolved_at TEXT,
    UNIQUE(symbol, signal_known_ts)
);
"""


def _db_path() -> Path:
    return Path(settings.resolved_data_dir) / "qe_fable_decisions.db"


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    p = path or _db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=15.0)
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.executescript(_DDL)
    return conn


def api_key_present() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def normalize_mode(value: Any) -> str:
    v = str(value or "DECIDE").upper()
    return v if v in MODES else "DECIDE"


def clamp_verdict(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and bound a model answer; anything malformed raises ValueError (-> fallback)."""
    d = str(raw.get("decision", "")).upper()
    if d not in ("TAKE", "SKIP"):
        raise ValueError(f"bad decision {d!r}")
    conf = float(raw.get("confidence", 0.5))
    size = float(raw.get("size_multiplier", 1.0))
    return {
        "decision": d,
        "confidence": round(min(1.0, max(0.0, conf)), 3),
        "size_multiplier": round(min(SIZE_MAX, max(SIZE_MIN, size)), 2),
        "key_factors": [str(x)[:160] for x in (raw.get("key_factors") or [])][:6],
        "reason_tr": str(raw.get("reason_tr") or "")[:600],
    }


LAST_STATUS: dict[str, Any] = {"ok": None, "at": None, "detail_tr": None}


def _note(ok: bool, detail_tr: Optional[str]) -> None:
    LAST_STATUS.update({"ok": ok, "at": datetime.now(timezone.utc).isoformat(), "detail_tr": detail_tr})


def fallback_verdict(why_tr: str) -> dict[str, Any]:
    _note(False, why_tr)
    return {"decision": "TAKE", "confidence": None, "size_multiplier": 1.0, "key_factors": [], "reason_tr": why_tr, "source": "FALLBACK"}


def build_user_message(ctx: dict[str, Any]) -> str:
    """The candidate and everything around it, as compact JSON (numbers rounded, no prose to misread)."""
    return (
        "Trade candidate and context (JSON). Decide TAKE or SKIP and the size multiplier.\n\n"
        + json.dumps(ctx, ensure_ascii=False, separators=(",", ":"), default=str)
    )


_client: Any = None


def _get_client() -> Any:
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.AsyncAnthropic(timeout=TIMEOUT_S, max_retries=1)
    return _client


async def ask_fable(ctx: dict[str, Any]) -> dict[str, Any]:
    """One decision from Claude Fable 5.2. Never raises: every failure becomes a HARMAN fallback verdict."""
    if not api_key_present():
        return fallback_verdict("Fable devre dışı: ANTHROPIC_API_KEY tanımlı değil; HARMAN kararı uygulandı.")
    import anthropic

    t0 = time.monotonic()
    try:
        resp = await asyncio.wait_for(
            _get_client().beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_user_message(ctx)}],
                output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": DECISION_SCHEMA}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ),
            timeout=TIMEOUT_S + 10.0,
        )
    except asyncio.TimeoutError:
        return fallback_verdict("Fable zaman aşımına uğradı; HARMAN kararı uygulandı.")
    except anthropic.AuthenticationError:
        return fallback_verdict("Fable anahtarı geçersiz; HARMAN kararı uygulandı.")
    except anthropic.RateLimitError:
        return fallback_verdict("Fable hız sınırında; HARMAN kararı uygulandı.")
    except anthropic.APIStatusError as exc:
        logger.warning("Fable API error %s: %s", exc.status_code, exc.message)
        return fallback_verdict(f"Fable hata verdi ({exc.status_code}: {str(exc.message)[:200]}); HARMAN kararı uygulandı.")
    except anthropic.APIConnectionError:
        return fallback_verdict("Fable'a bağlanılamadı; HARMAN kararı uygulandı.")
    latency = round(time.monotonic() - t0, 1)
    if resp.stop_reason == "refusal":
        return fallback_verdict("Fable bu isteği yanıtlamadı; HARMAN kararı uygulandı.")
    text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
    try:
        verdict = clamp_verdict(json.loads(text))
    except (ValueError, TypeError) as exc:
        logger.warning("Fable answer unusable: %s", exc)
        return fallback_verdict("Fable yanıtı okunamadı; HARMAN kararı uygulandı.")
    usage = getattr(resp, "usage", None)
    _note(True, None)
    return {
        **verdict,
        "source": "FABLE",
        "model": getattr(resp, "model", MODEL),
        "latency_s": latency,
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
    }


# ----------------------------------------------------------------------------- ledger
def record_sync(cand: dict[str, Any], verdict: dict[str, Any], mode: str, executed: bool, path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute(
            """INSERT OR IGNORE INTO fable_decisions (created_at, symbol, direction, signal_known_ts, trigger_engine,
               blend_score, mode, source, decision, confidence, size_multiplier, reason_tr, key_factors, executed, model,
               latency_s, input_tokens, output_tokens) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                datetime.now(timezone.utc).isoformat(), cand["symbol"], cand["direction"], int(cand["known"]),
                cand.get("trigger_engine"), cand.get("score"), mode, verdict.get("source", "FABLE"), verdict["decision"],
                verdict.get("confidence"), verdict.get("size_multiplier"), verdict.get("reason_tr"),
                json.dumps(verdict.get("key_factors") or [], ensure_ascii=False), int(executed), verdict.get("model"),
                verdict.get("latency_s"), verdict.get("input_tokens"), verdict.get("output_tokens"),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def unresolved_sync(path: Optional[Path] = None, older_than_ts: Optional[float] = None) -> list[dict[str, Any]]:
    conn = _connect(path)
    try:
        cur = conn.execute("SELECT id, symbol, signal_known_ts FROM fable_decisions WHERE outcome IS NULL ORDER BY id")
        rows = [{"id": r[0], "symbol": r[1], "known": r[2]} for r in cur.fetchall()]
    finally:
        conn.close()
    return [r for r in rows if older_than_ts is None or r["known"] < older_than_ts]


def resolve_sync(row_id: int, outcome: str, net_r: float, path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute(
            "UPDATE fable_decisions SET outcome=?, net_r=?, resolved_at=? WHERE id=? AND outcome IS NULL",
            (outcome, float(net_r), datetime.now(timezone.utc).isoformat(), int(row_id)),
        )
        conn.commit()
    finally:
        conn.close()


def _stats(rs: list[float]) -> dict[str, Any]:
    if not rs:
        return {"count": 0}
    wins = [r for r in rs if r > 0]
    gl = -sum(r for r in rs if r < 0)
    return {"count": len(rs), "win_rate_pct": round(100.0 * len(wins) / len(rs), 1), "net_r": round(sum(rs), 2),
            "pf": round(sum(wins) / gl, 2) if gl > 0 else None}


def report_sync(path: Optional[Path] = None, limit: int = 30) -> dict[str, Any]:
    conn = _connect(path)
    try:
        cur = conn.execute(
            """SELECT created_at, symbol, direction, trigger_engine, blend_score, mode, source, decision, confidence,
               size_multiplier, reason_tr, executed, outcome, net_r, latency_s, input_tokens, output_tokens
               FROM fable_decisions ORDER BY id DESC"""
        )
        rows = cur.fetchall()
    finally:
        conn.close()
    keys = ["created_at", "symbol", "direction", "trigger_engine", "blend_score", "mode", "source", "decision", "confidence",
            "size_multiplier", "reason_tr", "executed", "outcome", "net_r", "latency_s", "input_tokens", "output_tokens"]
    recs = [dict(zip(keys, r)) for r in rows]
    done = [r for r in recs if r["outcome"] in ("WIN", "LOSS") and r["net_r"] is not None]
    fable_done = [r for r in done if r["source"] == "FABLE"]
    return {
        "candidates": len(recs),
        "fable_answers": sum(1 for r in recs if r["source"] == "FABLE"),
        "fallbacks": sum(1 for r in recs if r["source"] == "FALLBACK"),
        "resolved": len(done),
        # The comparison that decides whether Fable helps: same candidates, with and without its filter
        "harman_all": _stats([float(r["net_r"]) for r in fable_done]),
        "fable_take": _stats([float(r["net_r"]) for r in fable_done if r["decision"] == "TAKE"]),
        "fable_skip": _stats([float(r["net_r"]) for r in fable_done if r["decision"] == "SKIP"]),
        "fable_sized_r": round(sum(float(r["net_r"]) * float(r["size_multiplier"] or 1.0) for r in fable_done if r["decision"] == "TAKE"), 2),
        "tokens": {"input": sum(int(r["input_tokens"] or 0) for r in recs), "output": sum(int(r["output_tokens"] or 0) for r in recs)},
        "recent": recs[:limit],
    }


async def resolve_outcomes_once(now_ts: Optional[float] = None, path: Optional[Path] = None) -> int:
    """Fill in the outcome of past candidates from the same engine replay the chart uses (HARMAN's blend signals).
    Taken or skipped, every candidate gets the result its trade had / would have had."""
    from app.market.signal_ledger import get_all_engine_signals

    now = now_ts if now_ts is not None else time.time()
    rows = await asyncio.to_thread(unresolved_sync, path, now)
    done = 0
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_sym.setdefault(r["symbol"], []).append(r)
    for sym, items in by_sym.items():
        try:
            pack = await get_all_engine_signals(symbol=sym)
        except Exception as exc:
            logger.info("Fable outcome lookup failed for %s: %s", sym, exc)
            continue
        sigs = {int(s_["entry_ts"]): s_ for s_ in ((pack.get("blend") or {}).get("signals") or [])}
        for r in items:
            s_ = sigs.get(int(r["known"]))
            if s_ and s_.get("outcome") in ("WIN", "LOSS") and s_.get("net_r") is not None:
                await asyncio.to_thread(resolve_sync, r["id"], s_["outcome"], float(s_["net_r"]), path)
                done += 1
    return done


async def background_fable_outcome_loop() -> None:
    await asyncio.sleep(180)
    while True:
        try:
            n = await resolve_outcomes_once()
            if n:
                logger.info("Fable ledger: %d outcomes filled in", n)
        except Exception as exc:
            logger.warning("Fable outcome loop error: %s", exc)
        await asyncio.sleep(1800)


PING_CONTEXT: dict[str, Any] = {
    "note": "CONNECTION TEST from the Quantum Edge app: not a real trade. Answer SKIP with size 1.0 and reason_tr 'Bağlantı testi'.",
    "candidate": {"symbol": "TEST/USDT", "direction": "BUY", "blend_score": 1.6, "blend_threshold": 1.5},
}


async def ping() -> dict[str, Any]:
    """One real request with a tiny test context, to confirm key, model and parameters work end to end."""
    v = await ask_fable(PING_CONTEXT)
    ok = v.get("source") == "FABLE"
    return {"ok": ok, "verdict": v, "detail_tr": None if ok else v.get("reason_tr")}
