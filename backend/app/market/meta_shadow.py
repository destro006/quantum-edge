"""
Meta-label shadow engine + eliminated-signal data.

* The shadow model (app/quant/meta_shadow_model.json, trained by tools/train_meta_shadow.py) scores every NFI
  candidate — also the ones the guards block — with a probability that the trade makes money. It never trades:
  each candidate, its guards, the score and, once known, the real result are recorded, so after a few months
  it can be judged on live data before it is ever allowed to decide anything.
* The same candidates feed the chart's "eliminated signals" layer (what each guard blocked and what happened).

Records live in their own small SQLite file (`qe_meta_shadow.db` next to the brain DB), opened per call with the
default rollback journal: a problem here can never touch the brain DB and vice versa.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import sqlite3
import time
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("quantum_edge.meta_shadow")

MODEL_PATH = Path(__file__).resolve().parents[1] / "quant" / "meta_shadow_model.json"
SHADOW_SYMBOLS: tuple[str, ...] = (
    "XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT", "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT",
)
SHADOW_TIMEFRAMES: tuple[str, ...] = ("15m", "30m", "1h")
LOOP_SEC = 900
GUARD_LABELS_TR = {
    "DUMP": "dip-satış kalkanı",
    "PUMP": "pump kalkanı",
    "CHOP": "ölü bant",
    "FEE": "komisyon kalkanı",
    "COOLDOWN": "bekleme süresi",
    "RETIRED": "kapatılan tip (dipten BUY)",
}

_model_cache: Optional[dict[str, Any]] = None


def load_model() -> Optional[dict[str, Any]]:
    global _model_cache
    if _model_cache is None:
        try:
            _model_cache = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Meta shadow model unavailable: %s", exc)
            _model_cache = {}
    return _model_cache or None


def predict_prob(feats: dict[str, float], model: Optional[dict[str, Any]] = None) -> Optional[float]:
    m = model or load_model()
    if not m:
        return None
    z = float(m["intercept"])
    for name, mu, sd, w in zip(m["features"], m["mean"], m["scale"], m["coef"]):
        x = float(feats.get(name, 0.0))
        z += w * ((x - mu) / (sd if sd else 1.0))
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


def cost_frac_for(asset_class: str) -> float:
    return 0.0010 if asset_class == "CRYPTO" else 0.0002


async def candidates_for_chart(symbol: str, timeframe: str, range_key: str = "1A") -> dict[str, Any]:
    """All NFI candidates for a symbol / timeframe with guard reasons, the shadow score and the real outcome."""
    from app.market.history import load_deep_chart_history
    from app.market.instruments import get_instrument
    from app.quant import supertrend_4h as st4h
    from app.quant.nfi_candidates import extract_candidates
    from app.quant.nfi_freqcore_v12 import compute_nfi_from_candles, retired_tags, timeframe_seconds

    spec = get_instrument(symbol)
    pack = await load_deep_chart_history(spec.symbol, timeframe=timeframe, range_key=range_key, include_warmup_bars=260)
    eff_tf = str(pack.get("effective_timeframe") or timeframe)
    bars = [b for b in (pack.get("_all_with_warmup") or pack.get("candles") or []) if not b.get("synthetic")]
    tf_sec = timeframe_seconds(eff_tf)
    now = time.time()
    bars = [b for b in bars if int(b["time"]) + tf_sec <= now]  # closed bars only
    if len(bars) < 60:
        return {"symbol": spec.symbol, "timeframe": eff_tf, "candidates": [], "window_start_ts": 0}
    htf: dict[str, Any] = {}
    for k, rng in (("1h", "6A"), ("4h", "6A")):
        try:
            hp = await load_deep_chart_history(spec.symbol, timeframe=k, range_key=rng, include_warmup_bars=0)
            htf[k] = [b for b in (hp.get("_all_with_warmup") or hp.get("candles") or []) if not b.get("synthetic")]
        except Exception:
            pass
    cost = cost_frac_for(spec.asset_class)
    med = float(np.median([float(b["close"]) for b in bars]))
    a = compute_nfi_from_candles(
        bars, timeframe=eff_tf, roundtrip_cost_px=med * cost, htf_bars=htf or None, retired_override=frozenset(),
        confluence=False,  # the ledger always measures against the all-guards rule
    )
    st_dir = st_close = None
    h4 = htf.get("4h") or []
    if len(h4) > st4h.MIN_BARS:
        st_dir = st4h.compute_arrays(h4)["st"]
        st_close = np.array([int(b["time"]) + st4h.BAR_SEC for b in h4], dtype=np.int64)
    retired_names = {"L1"} if 1 in retired_tags() else set()
    model = load_model()
    out = []
    for c in extract_candidates(a, tf_sec, cost, st_dir, st_close, from_index=min(260, len(bars) // 4)):
        guards = list(c["guards"])
        if c["tag"] in retired_names:
            guards.append("RETIRED")
        p = predict_prob(c["feats"], model)
        out.append({
            "bar_ts": c["bar_ts"], "direction": c["direction"], "tag": c["tag"], "guards": guards,
            "guards_tr": [GUARD_LABELS_TR.get(g, g) for g in guards],
            "eliminated": bool(guards), "outcome": c["outcome"], "net_r": c["net_r"],
            "meta_prob": None if p is None else round(p, 3),
            "meta_take": None if p is None or not model else bool(p >= float(model.get("threshold", 0.6))),
        })
    return {
        "symbol": spec.symbol, "timeframe": eff_tf, "window_start_ts": int(pack.get("window_start_ts") or 0),
        "candidates": out, "model_version": (model or {}).get("version"),
    }


# ----------------------------------------------------------------------------- shadow store
def _db_path() -> Path:
    from app.config import settings

    return Path(settings.resolved_data_dir) / "qe_meta_shadow.db"


_DDL = """
CREATE TABLE IF NOT EXISTS meta_shadow (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    bar_ts INTEGER NOT NULL,
    direction TEXT NOT NULL,
    tag TEXT NOT NULL,
    guards TEXT NOT NULL,
    meta_prob REAL,
    meta_take INTEGER,
    current_take INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    net_r REAL,
    model_version TEXT,
    recorded_at TEXT NOT NULL,
    resolved_at TEXT,
    PRIMARY KEY (symbol, timeframe, bar_ts)
);
"""


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    p = path or _db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=15.0)
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.executescript(_DDL)
    return conn


def store_candidates_sync(symbol: str, timeframe: str, cands: list[dict[str, Any]], model_version: Optional[str], path: Optional[Path] = None) -> int:
    """Insert new candidates; fill in results of earlier OPEN ones. Never rewrites a recorded score."""
    now = datetime.now(timezone.utc).isoformat()
    conn = _connect(path)
    n_new = 0
    try:
        for c in cands:
            cur = conn.execute(
                "INSERT OR IGNORE INTO meta_shadow (symbol, timeframe, bar_ts, direction, tag, guards, meta_prob, meta_take,"
                " current_take, outcome, net_r, model_version, recorded_at, resolved_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    symbol, timeframe, int(c["bar_ts"]), c["direction"], c["tag"], ",".join(c["guards"]),
                    c["meta_prob"], None if c["meta_take"] is None else int(c["meta_take"]), int(not c["eliminated"]),
                    c["outcome"], c["net_r"], model_version, now, now if c["outcome"] != "OPEN" else None,
                ),
            )
            n_new += cur.rowcount
            if c["outcome"] != "OPEN":
                conn.execute(
                    "UPDATE meta_shadow SET outcome = ?, net_r = ?, resolved_at = ? WHERE symbol = ? AND timeframe = ?"
                    " AND bar_ts = ? AND outcome = 'OPEN'",
                    (c["outcome"], c["net_r"], now, symbol, timeframe, int(c["bar_ts"])),
                )
        conn.commit()
    finally:
        conn.close()
    return n_new


async def record_cycle(symbols: tuple[str, ...] = SHADOW_SYMBOLS, timeframes: tuple[str, ...] = SHADOW_TIMEFRAMES) -> int:
    total = 0
    for sym in symbols:
        for tf in timeframes:
            try:
                pack = await candidates_for_chart(sym, tf, "1A")
                total += await asyncio.to_thread(
                    store_candidates_sync, pack["symbol"], pack["timeframe"], pack["candidates"], pack.get("model_version")
                )
            except Exception as exc:
                logger.warning("Meta shadow record skipped for %s %s: %s", sym, tf, exc)
            await asyncio.sleep(0)
    return total


async def refresh_confluence_switch() -> str:
    """Turn the NFI confluence rule on while its pre-registered forward verdict is PROMOTE, off otherwise."""
    from app.quant import nfi_confluence as nc

    try:
        rep = await asyncio.to_thread(report_sync)
        v = str((rep.get("nfi_confluence_challenger") or {}).get("verdict") or "MEASURING")
    except Exception as exc:
        logger.warning("Confluence verdict unavailable (%s); keeping all-guards NFI", exc)
        v = "UNKNOWN"
    was = nc.is_active()
    nc.set_active(v == "PROMOTE")
    if was != nc.is_active():
        logger.warning("NFI confluence rule %s (forward verdict %s)", "ON" if nc.is_active() else "OFF", v)
    return v


async def background_meta_shadow_loop() -> None:
    await asyncio.sleep(30.0)  # stay off the volume during boot; NFI runs the all-guards rule until the first read
    await refresh_confluence_switch()
    await asyncio.sleep(90.0)  # let warm-up finish
    while True:
        try:
            n = await record_cycle()
            if n:
                logger.info("Meta shadow: %d new candidates recorded", n)
            await refresh_confluence_switch()
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Meta shadow cycle error")
        await asyncio.sleep(LOOP_SEC)


# ----------------------------------------------------------------------------- report
def _stats(rows: list[tuple[Any, ...]], idx_r: int) -> dict[str, Any]:
    rs = [float(r[idx_r]) for r in rows if r[idx_r] is not None]
    if not rs:
        return {"count": 0}
    arr = np.array(rs)
    gl = float(-arr[arr < 0].sum())
    return {
        "count": len(rs),
        "win_rate_pct": round(100.0 * float(np.mean(arr > 0)), 1),
        "avg_r": round(float(arr.mean()), 3),
        "net_r": round(float(arr.sum()), 2),
        "pf": round(float(arr[arr > 0].sum()) / gl, 2) if gl > 0 else None,
    }


def report_sync(path: Optional[Path] = None, symbol: Optional[str] = None) -> dict[str, Any]:
    conn = _connect(path)
    try:
        q = "SELECT symbol, timeframe, guards, meta_prob, meta_take, current_take, outcome, net_r, recorded_at, bar_ts, direction, tag FROM meta_shadow"
        args: tuple[Any, ...] = ()
        if symbol:
            q += " WHERE symbol = ?"
            args = (symbol,)
        rows = conn.execute(q, args).fetchall()
    finally:
        conn.close()
    done = [r for r in rows if r[6] != "OPEN"]
    buckets = []
    for lo, hi in ((0.0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 1.01)):
        sel = [r for r in done if r[3] is not None and lo <= float(r[3]) < hi]
        buckets.append({"range": f"{lo:.1f}-{min(hi, 1.0):.1f}", **_stats(sel, 7)})
    per_guard: dict[str, Any] = {}
    for sym in sorted({r[0] for r in done}):
        for g in ("DUMP", "PUMP", "CHOP", "FEE", "COOLDOWN", "RETIRED"):
            sel = [r for r in done if r[0] == sym and g in str(r[2]).split(",")]
            if sel:
                per_guard.setdefault(sym, {})[g] = _stats(sel, 7)
    first = min((r[8] for r in rows), default=None)
    from app.quant import nfi_confluence as nc

    def _g(r: Any) -> list[str]:
        return [x for x in str(r[2]).split(",") if x]

    # forward evidence only: crypto candidates whose bar came after the rule was fixed (see nfi_confluence)
    fwd = [r for r in done if nc.counts(r[0], r[9])]
    chall = [r for r in fwd if nc.takes(_g(r))]
    extra = [r for r in chall if r[5] != 1]  # taken by the challenger only (the guards blocked them)
    st_cur, st_ch, st_ex = _stats([r for r in fwd if r[5] == 1], 7), _stats(chall, 7), _stats(extra, 7)
    high = [r for r in chall if (nc.score(_g(r)) or 0) >= nc.HIGH_AT]
    days = max(0.0, (max((int(r[9]) for r in fwd), default=nc.REGISTERED_TS) - nc.REGISTERED_TS) / 86400.0)
    # where the current system's forward signals win or lose (timeframe x direction, and by NFI tag)
    cur_f = [r for r in fwd if r[5] == 1]
    breakdown = {
        "by_timeframe_direction": {f"{tf} {d}": _stats([r for r in cur_f if r[1] == tf and r[10] == d], 7)
                                   for tf in sorted({r[1] for r in cur_f}) for d in ("BUY", "SELL")
                                   if any(r[1] == tf and r[10] == d for r in cur_f)},
        "by_tag": {t: _stats([r for r in cur_f if r[11] == t], 7) for t in sorted({str(r[11]) for r in cur_f})},
    }
    challenger = {
        "rule_tr": "Pump/Dump/L1 mutlak; ölü bant −25, komisyon −30, bekleme −20; puan ≥ 55 alınır (yalnız kripto)",
        "evidence_tr": "Yalnız kural sabitlendikten (07.12.2026) sonra oluşan kripto adaylar sayılır; geriye dönük doldurulan geçmiş kanıt değildir.",
        "current": st_cur, "challenger": st_ch, "extra_only": st_ex, "high_conviction": _stats(high, 7),
        "current_breakdown": breakdown,
        "min_extra": nc.MIN_EXTRA, "min_days": nc.MIN_DAYS, "days": round(days, 1),
        "verdict": nc.verdict(st_ex.get("count", 0), st_ex.get("pf"), st_ch.get("pf"), st_cur.get("pf"), days),
    }
    return {
        "nfi_confluence_challenger": challenger,
        "since": first,
        "recorded": len(rows),
        "resolved": len(done),
        "open": len(rows) - len(done),
        "current_system": _stats([r for r in done if r[5] == 1], 7),
        "shadow_model_would_take": _stats([r for r in done if r[4] == 1], 7),
        "eliminated_all": _stats([r for r in done if r[5] == 0], 7),
        "by_probability": buckets,
        "eliminated_by_guard": per_guard,
        "model": {k: v for k, v in (load_model() or {}).items() if k in ("version", "threshold", "training", "trained_at")},
    }
