"""
TradingAgents shadow trainer (owner's request, 2026-12-08).

TradingAgents (TauricResearch, Apache-2.0, https://github.com/TauricResearch/TradingAgents) is a multi-agent
finance research CLI: a main agent plans the research and briefs Equity / Macro / Quant / Risk agents, with
market data tools. It researches and answers; it does not trade. Here it is asked one question per HARMAN
candidate ("do you agree with this BUY / SELL right now?") through its one-question mode
(`tradingagents -p "..."`), and its verdict is written to a ledger next to the candidate's real result.

It NEVER opens, skips or sizes a trade. Why no backtest: the model behind it has seen 2024-2026 prices, so a
replay would let it remember outcomes; it is measured forward only.

Rule, fixed before any result (PROMOTE = it may join the decision as a filter; the switch is not automatic):
  after >= MIN_RESOLVED resolved candidates with >= MIN_PER_SIDE in both AGREE and DISAGREE:
  PROMOTE if PF(AGREE) >= PF(all) + 0.15 and PF(DISAGREE) < PF(all); otherwise REJECT. Before that: MEASURING.

Cost control: at most `TRADINGAGENTS_DAILY_CAP` questions per UTC day (default 12), one at a time, each capped
at QUESTION_TIME / QUESTION_TOKENS. Needs the binary (Docker image, pinned + checksum-verified) and a model key
in the environment (ANTHROPIC_API_KEY by default; see TRADINGAGENTS_MODEL).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

BINARY = "tradingagents"
DEFAULT_MODEL = "anthropic/claude-sonnet-5-5"
QUESTION_TIME = "6m"
QUESTION_TOKENS = 400_000
PROCESS_TIMEOUT_S = 420.0
MIN_RESOLVED = 60
MIN_PER_SIDE = 15
PF_EDGE = 0.15
KEY_VARS = (
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY",
    "TAURIC_API_KEY", "TRADINGAGENTS_MODEL_API_KEY",
)
_VERDICT_RE = re.compile(r"VERDICT\s*[:=]\s*(AGREE|DISAGREE)", re.IGNORECASE)
_CONF_RE = re.compile(r"CONFIDENCE\s*[:=]\s*(\d{1,3})", re.IGNORECASE)

_lock = asyncio.Lock()
_tasks: set[asyncio.Task[Any]] = set()
_last_status: dict[str, Any] = {"ok": None, "at": None, "detail_tr": None}

DDL = """
CREATE TABLE IF NOT EXISTS ta_shadow (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    known INTEGER NOT NULL,          -- the HARMAN signal's entry_ts (matches the chart replay)
    trigger_engine TEXT,
    score REAL,
    asked_at TEXT NOT NULL,
    status TEXT NOT NULL,            -- ANSWERED | UNPARSED | ERROR
    verdict TEXT,                    -- AGREE | DISAGREE | NULL
    confidence INTEGER,
    answer_tr TEXT,
    exit_code INTEGER,
    latency_s REAL,
    outcome TEXT,                    -- WIN | LOSS | NULL while open / unknown
    net_r REAL,
    resolved_at TEXT,
    UNIQUE (symbol, known)
);
"""


def _db_path() -> Path:
    from app.config import settings

    return Path(settings.resolved_data_dir) / "qe_tradingagents_shadow.db"


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    p = path or _db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(DDL)
    return conn


def binary_path() -> Optional[str]:
    return shutil.which(BINARY)


def key_present() -> bool:
    return any(os.environ.get(k) for k in KEY_VARS)


def daily_cap() -> int:
    try:
        return max(0, int(os.environ.get("TRADINGAGENTS_DAILY_CAP", "12")))
    except ValueError:
        return 12


def status() -> dict[str, Any]:
    installed = binary_path() is not None
    keyed = key_present()
    if not installed:
        why = "TradingAgents programı bu sunucuda kurulu değil."
    elif not keyed:
        why = "Yapay zekâ API anahtarı yok: Railway'e ANTHROPIC_API_KEY eklenince çalışır."
    else:
        why = None
    return {
        "installed": installed, "key_present": keyed, "ready": installed and keyed,
        "model": os.environ.get("TRADINGAGENTS_MODEL") or DEFAULT_MODEL, "daily_cap": daily_cap(),
        "blocked_tr": why, "last_status": dict(_last_status),
    }


def build_question(c: dict[str, Any]) -> str:
    """One self-contained question; the last two lines must be machine-readable."""
    sym = str(c["symbol"])
    ticker = sym.replace("/USDT", "-USD").replace("/", "-")
    when = datetime.fromtimestamp(int(c["known"]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    side = "BUY (long)" if c["direction"] == "BUY" else "SELL (short)"
    lines = [
        f"A systematic crypto strategy (HARMAN: a weighted vote of tested technical engines) proposes a {side} on {sym} "
        f"(Yahoo ticker {ticker}) at {when}, entry about {c.get('entry_price')}, stop-loss {c.get('stop_loss')}.",
        f"Vote score {c.get('score')}; triggering engine {c.get('trigger_engine')} (its rule: {c.get('reason_tr') or 'n/a'}); "
        f"engines agreeing: {c.get('voters') or 'n/a'}.",
        "Using current market data (price trend and momentum on 4h and daily, volatility, BTC and broad crypto risk, "
        "macro and news risk over the next few days), judge whether taking this trade now is more likely to reach a "
        "profit than to hit its stop. Do not place any trade.",
        "Keep the answer short. End with exactly these two lines:",
        "VERDICT: AGREE or VERDICT: DISAGREE",
        "CONFIDENCE: a number from 0 to 100",
    ]
    return "\n".join(lines)


def parse_answer(text: str) -> tuple[Optional[str], Optional[int]]:
    vs = _VERDICT_RE.findall(text or "")
    cs = _CONF_RE.findall(text or "")
    verdict = vs[-1].upper() if vs else None
    conf = max(0, min(100, int(cs[-1]))) if cs else None
    return verdict, conf


async def _run_cli(question: str) -> tuple[int, str, float]:
    env = dict(os.environ)
    home = Path(env.get("TRADINGAGENTS_HOME") or (_db_path().parent / "tradingagents"))
    home.mkdir(parents=True, exist_ok=True)
    env["TRADINGAGENTS_HOME"] = str(home)
    env.setdefault("TRADINGAGENTS_SYNC", "off")
    env.setdefault("TRADINGAGENTS_MODEL", DEFAULT_MODEL)
    t0 = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        binary_path() or BINARY, "-p", question,
        "--limit", f"question.time={QUESTION_TIME}", "--limit", f"question.tokens={QUESTION_TOKENS}",
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=PROCESS_TIMEOUT_S)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", time.monotonic() - t0
    text = out.decode("utf-8", "replace")
    if proc.returncode not in (0, 3):
        text = text or err.decode("utf-8", "replace")[-600:]
    return int(proc.returncode or 0), text, time.monotonic() - t0


def asked_today_sync(path: Optional[Path] = None) -> int:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    conn = _connect(path)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM ta_shadow WHERE asked_at >= ?", (day,)).fetchone()[0])
    finally:
        conn.close()


def already_asked_sync(symbol: str, known: int, path: Optional[Path] = None) -> bool:
    conn = _connect(path)
    try:
        return conn.execute("SELECT 1 FROM ta_shadow WHERE symbol=? AND known=?", (symbol, int(known))).fetchone() is not None
    finally:
        conn.close()


def record_sync(c: dict[str, Any], status_: str, verdict: Optional[str], conf: Optional[int], answer: str,
                exit_code: int, latency_s: float, path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute(
            "INSERT OR IGNORE INTO ta_shadow (symbol, direction, known, trigger_engine, score, asked_at, status, verdict,"
            " confidence, answer_tr, exit_code, latency_s) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (c["symbol"], c["direction"], int(c["known"]), c.get("trigger_engine"), c.get("score"),
             datetime.now(timezone.utc).isoformat(), status_, verdict, conf, (answer or "")[-1500:], exit_code,
             round(latency_s, 1)),
        )
        conn.commit()
    finally:
        conn.close()


async def consult(c: dict[str, Any], path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Ask TradingAgents about one candidate and record the answer. Returns None when skipped (not ready, cap
    reached, already asked)."""
    if not status()["ready"]:
        return None
    async with _lock:
        if await asyncio.to_thread(already_asked_sync, c["symbol"], int(c["known"]), path):
            return None
        if await asyncio.to_thread(asked_today_sync, path) >= daily_cap():
            return None
        try:
            code, text, secs = await _run_cli(build_question(c))
        except Exception as exc:  # the CLI is optional; nothing in trading depends on it
            code, text, secs = 1, f"{type(exc).__name__}: {exc}", 0.0
        verdict, conf = parse_answer(text)
        st = "ANSWERED" if verdict else ("ERROR" if code not in (0, 3) else "UNPARSED")
        _last_status.update(ok=st == "ANSWERED", at=datetime.now(timezone.utc).isoformat(),
                            detail_tr=None if st == "ANSWERED" else f"çıkış kodu {code}: {text[-160:]}")
        await asyncio.to_thread(record_sync, c, st, verdict, conf, text, code, secs, path)
        return {"status": st, "verdict": verdict, "confidence": conf, "exit_code": code}


def schedule(c: dict[str, Any]) -> None:
    """Fire-and-forget from the trader loop (a question takes minutes; trading never waits for it)."""
    if not status()["ready"]:
        return
    task = asyncio.create_task(consult(c))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


# ----------------------------------------------------------------------------- outcomes + report
def unresolved_sync(path: Optional[Path] = None) -> list[dict[str, Any]]:
    conn = _connect(path)
    try:
        rows = conn.execute("SELECT id, symbol, known FROM ta_shadow WHERE outcome IS NULL AND status='ANSWERED'").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def resolve_sync(row_id: int, outcome: str, net_r: float, path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute("UPDATE ta_shadow SET outcome=?, net_r=?, resolved_at=? WHERE id=? AND outcome IS NULL",
                     (outcome, float(net_r), datetime.now(timezone.utc).isoformat(), int(row_id)))
        conn.commit()
    finally:
        conn.close()


async def resolve_outcomes_once(path: Optional[Path] = None) -> int:
    """Each candidate's real result comes from the same HARMAN replay the chart and the Fable ledger use."""
    from app.market.signal_ledger import get_all_engine_signals

    rows = await asyncio.to_thread(unresolved_sync, path)
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_sym.setdefault(r["symbol"], []).append(r)
    done = 0
    for sym, items in by_sym.items():
        try:
            pack = await get_all_engine_signals(symbol=sym)
        except Exception as exc:
            logger.info("TradingAgents outcome lookup failed for %s: %s", sym, exc)
            continue
        sigs = {int(s["entry_ts"]): s for s in ((pack.get("blend") or {}).get("signals") or [])}
        for r in items:
            s = sigs.get(int(r["known"]))
            if s and s.get("outcome") in ("WIN", "LOSS") and s.get("net_r") is not None:
                await asyncio.to_thread(resolve_sync, r["id"], s["outcome"], float(s["net_r"]), path)
                done += 1
    return done


def _stats(rs: list[float]) -> dict[str, Any]:
    if not rs:
        return {"count": 0, "pf": None}
    gw = sum(r for r in rs if r > 0)
    gl = -sum(r for r in rs if r < 0)
    return {"count": len(rs), "win_rate_pct": round(100.0 * sum(r > 0 for r in rs) / len(rs), 1),
            "net_r": round(sum(rs), 2), "pf": round(gw / gl, 2) if gl > 0 else None}


def verdict_rule(all_s: dict[str, Any], agree: dict[str, Any], disagree: dict[str, Any]) -> str:
    if all_s["count"] < MIN_RESOLVED or agree["count"] < MIN_PER_SIDE or disagree["count"] < MIN_PER_SIDE:
        return "MEASURING"
    pf_all = all_s["pf"] if all_s["pf"] is not None else float("inf")
    pf_ag = agree["pf"] if agree["pf"] is not None else float("inf")
    pf_dis = disagree["pf"] if disagree["pf"] is not None else float("inf")
    return "PROMOTE" if pf_ag >= pf_all + PF_EDGE and pf_dis < pf_all else "REJECT"


def report_sync(path: Optional[Path] = None, limit: int = 20) -> dict[str, Any]:
    conn = _connect(path)
    try:
        rows = [dict(r) for r in conn.execute(
            "SELECT symbol, direction, known, trigger_engine, asked_at, status, verdict, confidence, outcome, net_r,"
            " latency_s, answer_tr FROM ta_shadow ORDER BY id DESC").fetchall()]
    finally:
        conn.close()
    done = [r for r in rows if r["status"] == "ANSWERED" and r["outcome"] in ("WIN", "LOSS")]
    all_s = _stats([float(r["net_r"]) for r in done])
    agree = _stats([float(r["net_r"]) for r in done if r["verdict"] == "AGREE"])
    disagree = _stats([float(r["net_r"]) for r in done if r["verdict"] == "DISAGREE"])
    return {
        **status(),
        "rule_tr": (f"{MIN_RESOLVED} sonuçlanmış aday (her iki tarafta en az {MIN_PER_SIDE}) sonrası: KATILDIKLARI "
                    f"tüm adaylardan en az {PF_EDGE} daha yüksek kâr faktörü, KATILMADIKLARI daha düşükse TERFİ; "
                    "değilse RED. İşlem açmaz, yalnızca ölçülür."),
        "asked": len(rows), "answered": sum(r["status"] == "ANSWERED" for r in rows), "resolved": len(done),
        "asked_today": sum(1 for r in rows if str(r["asked_at"]) >= datetime.now(timezone.utc).strftime("%Y-%m-%d")),
        "all": all_s, "agree": agree, "disagree": disagree,
        "verdict": verdict_rule(all_s, agree, disagree),
        "recent": [{k: r[k] for k in ("symbol", "direction", "known", "verdict", "confidence", "outcome", "net_r", "status")}
                   | {"answer_tr": (r["answer_tr"] or "")[-400:]} for r in rows[:limit]],
    }


async def background_tradingagents_outcome_loop() -> None:
    await asyncio.sleep(240)
    while True:
        try:
            n = await resolve_outcomes_once()
            if n:
                logger.info("TradingAgents ledger: %d outcomes filled in", n)
        except Exception as exc:
            logger.warning("TradingAgents outcome loop error: %s", exc)
        await asyncio.sleep(1800)
