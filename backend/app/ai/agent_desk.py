"""
Agent desk (owner's request, 2026-12-09): the TradingAgents team structure built into the app itself. It runs
on the app's own live data with no API key and no cost, on demand ("Ajan analizini başlat") and on every new
HARMAN candidate.

The team (each agent reads only data that was known at the moment it is asked about):
  * Teknik analist       - trend (EMA50 / EMA200), Supertrend, MACD and RSI on closed 4h and daily bars
  * Rejim analisti       - trend strength (ADX), volatility percentile and, for altcoins, BTC's 4h trend
  * Motor konseyi        - the latest vote of every tested signal engine within the HARMAN window
  * Türev analisti       - Binance futures funding rate and open-interest change (crowding)
  * Haber analisti       - live crypto headlines (lexicon sentiment) and high-impact macro events
  * Boğa / ayı araştırmacıları - every agent's arguments split into the case for and against
  * Risk yöneticisi      - the weighted final decision (AL / SAT / BEKLE), confidence, vetoes, plan

The weights and thresholds below were fixed before any result was looked at. Nothing here opens, sizes or
closes a trade by itself. On HARMAN candidates the desk says AGREE / DISAGREE and the verdict is measured
against the real result (forward), plus once on history with the agents that can be replayed causally
(technical, regime, engine council). Rule (same as the other shadow trainers):
  after >= MIN_RESOLVED resolved candidates with >= MIN_PER_SIDE AGREE and DISAGREE:
  PROMOTE if PF(AGREE) >= PF(all) + 0.15 and PF(DISAGREE) < PF(all); otherwise REJECT. Before that: MEASURING.
Only a forward PROMOTE switches the filter on (`is_active`): the test trader then skips candidates the desk
disagrees with.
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
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

MEASURE_FROM = 1796774400  # 2026-12-09 00:00 UTC
MIN_RESOLVED = 60
MIN_PER_SIDE = 15
PF_EDGE = 0.15
H4 = 4 * 3600
D1 = 86400
DESK_ENGINE_ID = "AJAN_MASASI"
COUNCIL_WINDOW_H = 48
WEIGHTS = {"technical": 0.35, "council": 0.25, "regime": 0.15, "derivatives": 0.15, "news": 0.10}
DECIDE_AT = 0.25        # |final score| needed for AL / SAT
AGREE_AT = 0.10         # final score in the candidate's direction needed to AGREE
EVENT_VETO_MIN = 360    # a HIGH-impact macro event within the next 6 hours vetoes a new position
# The desk's own signals (fixed before any result): a new AL / SAT decision at a 4h close with confidence >= 30,
# entry at that close, stop 1.5 ATR(4h), target 3 ATR (2R), time stop after 30 bars (5 days), costs included.
SIGNAL_MIN_CONF = 30
STOP_ATR = 1.5
TARGET_ATR = 3.0
MAX_HOLD_BARS = 30
SIG_MIN_RESOLVED = 40
SIG_PF_MIN = 1.2
AUTO_REFRESH_S = 3600
CORE_PAIRS = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT", "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT")
COIN_WORDS = {
    "BTC": ("bitcoin", "btc"), "ETH": ("ethereum", "ether", " eth"), "SOL": ("solana", " sol "), "XRP": ("xrp", "ripple"),
    "BNB": ("bnb", "binance coin"), "DOGE": ("doge", "dogecoin"), "ADA": ("cardano", " ada "), "AVAX": ("avalanche", "avax"),
    "LINK": ("chainlink", " link "),
    # gold moves on its own news and on US-dollar / Fed / inflation news (inverse to the dollar)
    "XAUUSD": ("gold", "xau", "bullion", "precious metal", "fed ", "fomc", "powell", "us dollar", "u.s. dollar", "greenback", "dxy", "treasury",
               "yields", "cpi", "inflation", "payrolls", "nfp", "safe haven", "safe-haven"),
}
AGENT_META = {
    "technical": ("Teknik analist", "4 saatlik ve günlük kapanmış mumlarda trend, Supertrend, MACD ve RSI"),
    "regime": ("Rejim analisti", "Trend gücü (ADX), oynaklık ve altcoinlerde BTC'nin 4 saatlik yönü"),
    "council": ("Motor konseyi", "Test edilmiş sinyal motorlarının son 48 saatteki oyları"),
    "derivatives": ("Türev analisti", "Vadeli işlemlerde fonlama oranı ve açık pozisyon değişimi"),
    "news": ("Haber analisti", "Canlı kripto haber başlıkları ve yüksek etkili ekonomik takvim"),
}

DDL = """
CREATE TABLE IF NOT EXISTS desk_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    ran_at TEXT NOT NULL,
    trigger TEXT NOT NULL,           -- BUTTON | HARMAN | AUTO
    bar_close INTEGER,               -- close time of the latest closed 4h bar the run saw
    decision TEXT NOT NULL,          -- BUY | SELL | WAIT
    score REAL,
    confidence INTEGER,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS desk_shadow (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    known INTEGER NOT NULL,          -- the HARMAN signal's entry_ts
    trigger_engine TEXT,
    asked_at TEXT NOT NULL,
    verdict TEXT NOT NULL,           -- AGREE | DISAGREE
    score REAL,
    confidence INTEGER,
    reason_tr TEXT,
    outcome TEXT,                    -- WIN | LOSS | NULL while open
    net_r REAL,
    resolved_at TEXT,
    UNIQUE (symbol, known)
);
CREATE TABLE IF NOT EXISTS desk_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    known INTEGER NOT NULL,          -- close time of the 4h bar the decision was made on
    entry REAL NOT NULL,
    stop_loss REAL NOT NULL,
    target REAL NOT NULL,
    score REAL,
    confidence INTEGER,
    summary_tr TEXT,
    created_at TEXT NOT NULL,
    outcome TEXT,                    -- WIN | LOSS | NULL while open
    net_r REAL,
    exit_ts INTEGER,
    exit_reason TEXT,                -- TARGET | STOP | TIME
    UNIQUE (symbol, known)
);
"""

_tasks: set[asyncio.Task[Any]] = set()
_active_cache: dict[str, Any] = {"at": 0.0, "on": False}
_history_check: dict[str, Any] = {"status": "NOT_STARTED", "at": None, "result": None}
_history_lock = asyncio.Lock()
_run_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_news_cache: dict[str, Any] = {"at": 0.0, "items": []}


def _db_path() -> Path:
    from app.config import settings

    return Path(settings.resolved_data_dir) / "qe_agent_desk.db"


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    p = path or _db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(DDL)
    return conn


# ----------------------------------------------------------------------------- helpers
def _fin(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def index_at(x: Optional[dict[str, np.ndarray]], ts: float, tf_sec: int) -> int:
    """Index of the last bar that had CLOSED at `ts` (-1 when none)."""
    if x is None or len(x["t"]) == 0:
        return -1
    return int(np.searchsorted(x["t"] + tf_sec, ts, side="right")) - 1


def _agent(key: str, score: float, points: list[tuple[int, str]], data_ok: bool = True, **extra: Any) -> dict[str, Any]:
    name, role = AGENT_META[key]
    s = round(_clip(score), 3)
    stance = "BUY" if s >= 0.15 else "SELL" if s <= -0.15 else "NEUTRAL"
    return {"id": key, "name_tr": name, "role_tr": role, "score": s, "stance": stance, "data_ok": data_ok,
            "points": [{"side": int(sd), "text_tr": t} for sd, t in points], **extra}


def _usable(x: Optional[dict[str, np.ndarray]], j: int, need: int = 210) -> bool:
    return x is not None and need <= j < len(x["t"])


# ----------------------------------------------------------------------------- agents (pure)
def _tf_view(x: dict[str, np.ndarray], j: int, label: str) -> tuple[float, list[tuple[int, str]]]:
    c, e50, e200 = float(x["c"][j]), float(x["ema50"][j]), float(x["ema200"][j])
    pts: list[tuple[int, str]] = []
    if c > e200 and e50 > e200:
        trend = 1.0
        pts.append((1, f"{label}: fiyat EMA200 üstünde ve EMA50 > EMA200 (yükseliş trendi)"))
    elif c < e200 and e50 < e200:
        trend = -1.0
        pts.append((-1, f"{label}: fiyat EMA200 altında ve EMA50 < EMA200 (düşüş trendi)"))
    else:
        trend = 0.0
        pts.append((0, f"{label}: EMA'lar karışık, net trend yok"))
    st = float(x["st"][j]) if np.isfinite(x["st"][j]) else 0.0
    if st:
        pts.append((int(np.sign(st)), f"{label}: Supertrend {'yukarı' if st > 0 else 'aşağı'}"))
    hist = float(x["macd"][j] - x["macd_sig"][j]) if np.isfinite(x["macd"][j]) and np.isfinite(x["macd_sig"][j]) else 0.0
    macd = float(np.sign(hist))
    if macd:
        pts.append((int(macd), f"{label}: MACD sinyal çizgisinin {'üstünde' if macd > 0 else 'altında'}"))
    rsi = float(x["rsi14"][j]) if np.isfinite(x["rsi14"][j]) else 50.0
    if rsi >= 75:
        rsi_c = -0.5
        pts.append((-1, f"{label}: RSI {rsi:.0f}, aşırı alım (geri çekilme riski)"))
    elif rsi <= 25:
        rsi_c = 0.5
        pts.append((1, f"{label}: RSI {rsi:.0f}, aşırı satım (tepki riski)"))
    else:
        rsi_c = _clip((rsi - 50.0) / 20.0)
        if abs(rsi - 50) >= 5:
            pts.append((1 if rsi > 50 else -1, f"{label}: RSI {rsi:.0f} ({'alıcılar' if rsi > 50 else 'satıcılar'} baskın)"))
    return 0.4 * trend + 0.3 * st + 0.15 * macd + 0.15 * rsi_c, pts


def technical_agent(x4: Optional[dict[str, np.ndarray]], j4: int, x1d: Optional[dict[str, np.ndarray]], j1d: int) -> dict[str, Any]:
    parts: list[tuple[float, float]] = []
    pts: list[tuple[int, str]] = []
    if _usable(x4, j4):
        s, p = _tf_view(x4, j4, "4s")  # type: ignore[arg-type]
        parts.append((0.55, s))
        pts += p
    if _usable(x1d, j1d):
        s, p = _tf_view(x1d, j1d, "1g")  # type: ignore[arg-type]
        parts.append((0.45, s))
        pts += p
    if not parts:
        return _agent("technical", 0.0, [(0, "Yeterli kapanmış mum yok")], data_ok=False)
    score = sum(w * s for w, s in parts) / sum(w for w, _ in parts)
    return _agent("technical", score, pts)


def _volp(x: dict[str, np.ndarray], j: int) -> float:
    a = x["atr"] / np.maximum(x["c"], 1e-12)
    past = a[max(0, j - 500):j]
    past = past[np.isfinite(past)]
    return float(np.mean(past < a[j])) if len(past) >= 50 and np.isfinite(a[j]) else 0.5


def regime_agent(x4: Optional[dict[str, np.ndarray]], j4: int, btc4: Optional[dict[str, np.ndarray]], jb: int,
                 is_btc: bool) -> dict[str, Any]:
    if not _usable(x4, j4):
        return _agent("regime", 0.0, [(0, "Yeterli 4 saatlik mum yok")], data_ok=False, chop=False, hot_vol=False)
    adx = float(x4["adx"][j4]) if np.isfinite(x4["adx"][j4]) else 0.0  # type: ignore[index]
    volp = _volp(x4, j4)  # type: ignore[arg-type]
    pts: list[tuple[int, str]] = []
    chop = adx < 18.0
    hot = volp > 0.85
    pts.append((0, f"ADX {adx:.0f}: {'zayıf trend / yatay piyasa' if chop else 'güçlü trend' if adx >= 25 else 'orta trend'}"))
    pts.append((0, f"Oynaklık geçmişin %{volp * 100:.0f}'inden yüksek" + (" (çok oynak, stoplar kolay patlar)" if hot else "")))
    score = 0.0
    if not is_btc and _usable(btc4, jb):
        bt = float(np.sign(btc4["c"][jb] - btc4["ema200"][jb]))  # type: ignore[index]
        bst = float(btc4["st"][jb]) if np.isfinite(btc4["st"][jb]) else 0.0  # type: ignore[index]
        score = 0.6 * bt + 0.4 * bst
        if bt:
            pts.append((int(bt), f"BTC 4s trendi {'yukarı' if bt > 0 else 'aşağı'} (altcoinler çoğunlukla BTC'yi izler)"))
        if bst:
            pts.append((int(np.sign(bst)), f"BTC 4s Supertrend {'yukarı' if bst > 0 else 'aşağı'}"))
    return _agent("regime", score, pts, chop=chop, hot_vol=hot, adx=round(adx, 1), vol_pct=round(volp * 100, 1))


def council_index(packs: Sequence[dict[str, Any]]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Per supported engine: its signals' known times (sorted) and directions."""
    out = []
    for p in packs:
        if not p.get("supported") or p.get("engine") == DESK_ENGINE_ID:  # the desk never votes on itself
            continue
        sg = sorted(((int(s.get("entry_ts") or 0), 1 if s.get("direction") == "BUY" else -1) for s in (p.get("signals") or [])))
        if sg:
            out.append((str(p["engine"]), np.array([a for a, _ in sg], dtype=np.int64), np.array([b for _, b in sg], dtype=np.int64)))
    return out


def council_agent(packs: Sequence[dict[str, Any]], at_ts: float, weights: dict[str, float],
                  window_h: int = COUNCIL_WINDOW_H, names: Optional[dict[str, str]] = None,
                  index: Optional[list[tuple[str, np.ndarray, np.ndarray]]] = None) -> dict[str, Any]:
    """Latest vote of every supported engine whose signal became known in [at - window, at]."""
    lo = at_ts - window_h * 3600
    total = 0.0
    pts: list[tuple[int, str]] = []
    for eng, ts, dirs in (index if index is not None else council_index(packs)):
        k = int(np.searchsorted(ts, at_ts, side="right")) - 1
        if k < 0 or ts[k] < lo:
            continue
        d = int(dirs[k])
        w = float(weights.get(eng, 0.5))
        total += w * d
        label = (names or {}).get(eng, eng)
        pts.append((d, f"{label}: {'AL' if d > 0 else 'SAT'} (ağırlık {w:.2f})"))
    if not pts:
        return _agent("council", 0.0, [(0, f"Son {window_h} saatte hiçbir motor sinyal vermedi")], votes=0)
    return _agent("council", math.tanh(total / 2.0), pts, votes=len(pts), net_weight=round(total, 2))


def derivatives_agent(funding_raw: Optional[float], oi_delta_pct: Optional[float], price_chg_pct: Optional[float],
                      source: str = "") -> dict[str, Any]:
    f = _fin(funding_raw)
    if f is None:
        return _agent("derivatives", 0.0, [(0, "Fonlama / açık pozisyon verisi yok (yalnızca kripto vadeli)")], data_ok=False)
    fp = f * 100.0
    pts: list[tuple[int, str]] = []
    if fp > 0.05:
        score = -0.6
        pts.append((-1, f"Fonlama +%{fp:.3f}: long tarafı çok kalabalık, ani düşüş (long tasfiyesi) riski"))
    elif fp > 0.03:
        score = -0.3
        pts.append((-1, f"Fonlama +%{fp:.3f}: long tarafı kalabalıklaşıyor"))
    elif fp < -0.03:
        score = 0.4
        pts.append((1, f"Fonlama %{fp:.3f}: short tarafı kalabalık, short sıkışması ile yükseliş riski"))
    elif fp < -0.01:
        score = 0.2
        pts.append((1, f"Fonlama %{fp:.3f}: piyasa short'a eğilimli"))
    else:
        score = 0.0
        pts.append((0, f"Fonlama %{fp:+.3f}: normal, kalabalık yok"))
    oi = _fin(oi_delta_pct)
    chg = _fin(price_chg_pct)
    if oi is not None and chg is not None:
        if oi > 1.0 and chg > 0:
            score += 0.2
            pts.append((1, f"Açık pozisyon +%{oi:.1f} ve fiyat yükseliyor: yükselişe yeni para giriyor"))
        elif oi > 1.0 and chg < 0:
            score -= 0.2
            pts.append((-1, f"Açık pozisyon +%{oi:.1f} ve fiyat düşüyor: düşüşe yeni short giriyor"))
        elif oi < -1.0:
            pts.append((0, f"Açık pozisyon %{oi:.1f}: pozisyonlar kapanıyor, hareket zayıflayabilir"))
    if source:
        pts.append((0, f"Kaynak: {source} vadeli"))
    return _agent("derivatives", score, pts, funding_pct=round(fp, 4), oi_delta_pct=oi, source=source or None)


def _coin(symbol: str) -> str:
    return symbol.split("/")[0].upper()


def event_currencies(symbol: str, is_crypto: bool) -> set[str]:
    """Macro calendar currencies that move this instrument: crypto follows USD events only; FX / metals their
    own legs (XAUUSD -> XAU, USD)."""
    if is_crypto:
        return {"USD"}
    s = symbol.replace("/", "").upper()
    return {s[:3], s[3:6]} if len(s) >= 6 else {"USD"}


def news_agent(headlines: Sequence[dict[str, Any]], symbol: str, events: Sequence[dict[str, Any]], is_crypto: bool) -> dict[str, Any]:
    from app.ai.intelligence import local_finlexicon_score

    coin = _coin(symbol)
    words = COIN_WORDS.get(symbol.replace("/", "").upper()) or COIN_WORDS.get(coin, (coin.lower(),))
    rel: list[tuple[float, str]] = []
    for h in headlines:
        title = str(h.get("title") or "")
        low = f" {title.lower()} "
        assets = h.get("assets") or []
        # feed-level asset tags are broad (every FX headline is tagged with gold too): outside crypto the title
        # itself must mention the instrument or its macro drivers
        hit = any(w in low for w in words) or (is_crypto and (symbol in assets or "crypto" in low or "bitcoin" in low))
        if not hit:
            continue
        s, _ = local_finlexicon_score(title, symbol)
        rel.append((float(s), title))
    pts: list[tuple[int, str]] = []
    veto = None
    ccys = event_currencies(symbol, is_crypto)
    for ev in events:
        mu = _fin(ev.get("minutes_until"))
        if str(ev.get("currency") or "").upper() not in ccys:
            continue
        if str(ev.get("impact")).upper() == "HIGH" and mu is not None and -60 <= mu <= EVENT_VETO_MIN:
            when = f"{int(mu)} dk sonra" if mu >= 0 else f"{int(-mu)} dk önce"
            veto = f"{ev.get('currency', '')} {ev.get('title', '')} ({when})".strip()
            pts.append((0, f"Yüksek etkili olay yakın: {veto}"))
            break
    if not rel:
        pts.append((0, "İlgili güncel haber başlığı yok"))
        return _agent("news", 0.0, pts, data_ok=bool(headlines) or bool(events), event_veto=veto, headlines=0)
    avg = sum(s for s, _ in rel) / len(rel)
    for s, t in sorted(rel, key=lambda z: -abs(z[0]))[:3]:
        if abs(s) >= 0.1:
            pts.append((1 if s > 0 else -1, f"\"{t[:110]}\""))
    pts.append((0, f"{len(rel)} ilgili başlık, ortalama duygu {avg:+.2f}"))
    return _agent("news", _clip(avg * 2.0), pts, event_veto=veto, headlines=len(rel))


def risk_manager(agents: Sequence[dict[str, Any]], x4: Optional[dict[str, np.ndarray]], j4: int,
                 direction: Optional[str] = None) -> dict[str, Any]:
    """The weighted final decision. `direction` (BUY / SELL) also returns AGREE / DISAGREE for a candidate."""
    by = {a["id"]: a for a in agents}
    num = den = 0.0
    for k, w in WEIGHTS.items():
        a = by.get(k)
        if a and a["data_ok"]:
            num += w * float(a["score"])
            den += w
    score = num / den if den else 0.0
    sign = 1 if score > 0 else -1 if score < 0 else 0
    voting = [a for a in agents if a["data_ok"] and a["stance"] != "NEUTRAL"]
    aligned = sum(1 for a in voting if (a["score"] > 0) == (sign > 0)) if sign else 0
    agreement = aligned / len(voting) if voting else 0.0
    confidence = int(round(min(95.0, abs(score) * 100.0 * (0.5 + 0.5 * agreement))))
    notes: list[str] = []
    veto = (by.get("news") or {}).get("event_veto")
    reg = by.get("regime") or {}
    if reg.get("chop") and abs(float((by.get("council") or {}).get("score", 0.0))) < 0.2:
        confidence //= 2
        notes.append("Piyasa yatay ve motorlar sessiz: güven yarıya indirildi")
    if reg.get("hot_vol"):
        notes.append("Oynaklık çok yüksek: pozisyon küçük tutulmalı")
    if veto:
        decision = "WAIT"
        notes.append(f"Yüksek etkili olay öncesi yeni pozisyon açılmaz: {veto}")
    elif score >= DECIDE_AT:
        decision = "BUY"
    elif score <= -DECIDE_AT:
        decision = "SELL"
    else:
        decision = "WAIT"
        notes.append(f"Toplam skor {score:+.2f}: yön için en az ±{DECIDE_AT} gerekiyor")
    plan = None
    if decision in ("BUY", "SELL") and _usable(x4, j4, need=20):
        close = float(x4["c"][j4])  # type: ignore[index]
        atr = float(x4["atr"][j4])  # type: ignore[index]
        if math.isfinite(atr) and atr > 0:
            d = 1 if decision == "BUY" else -1
            plan = {"entry": round(close, 6), "stop_loss": round(close - d * 1.5 * atr, 6),
                    "target": round(close + d * 3.0 * atr, 6), "rr": 2.0, "atr_4h": round(atr, 6)}
    out: dict[str, Any] = {"decision": decision, "score": round(score, 3), "confidence": confidence,
                           "agreement_pct": round(agreement * 100), "notes_tr": notes, "plan": plan}
    if direction in ("BUY", "SELL"):
        d = 1 if direction == "BUY" else -1
        ok = (not veto) and score * d >= AGREE_AT
        out["verdict"] = "AGREE" if ok else "DISAGREE"
    return out


def debate(agents: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    bull = [f"{a['name_tr']}: {p['text_tr']}" for a in agents for p in a["points"] if p["side"] > 0]
    bear = [f"{a['name_tr']}: {p['text_tr']}" for a in agents for p in a["points"] if p["side"] < 0]
    return {"bull_tr": bull, "bear_tr": bear}


def summary_tr(symbol: str, final: dict[str, Any], agents: Sequence[dict[str, Any]]) -> str:
    word = {"BUY": "AL", "SELL": "SAT", "WAIT": "BEKLE"}[final["decision"]]
    lead = sorted((a for a in agents if a["data_ok"]), key=lambda a: -abs(a["score"]))[:2]
    why = ", ".join(f"{a['name_tr'].lower()} {'olumlu' if a['score'] > 0 else 'olumsuz' if a['score'] < 0 else 'nötr'}"
                    for a in lead)
    return f"{symbol}: {word} (skor {final['score']:+.2f}, güven %{final['confidence']}). En belirleyici: {why}."


# ----------------------------------------------------------------------------- data
async def _bars(symbol: str, tf: str, warm: int) -> Optional[dict[str, np.ndarray]]:
    from app.market.history import load_deep_chart_history
    from app.quant import engine_lab as E
    from app.quant import signal_engines as se

    try:
        hist = await load_deep_chart_history(symbol, timeframe=tf, range_key="6A", include_warmup_bars=warm)
    except Exception as exc:
        logger.info("Agent desk: %s %s history unavailable: %s", symbol, tf, exc)
        return None
    raw = hist.get("_all_with_warmup") or ((hist.get("warmup_candles") or []) + (hist.get("candles") or []))
    bars = se.prepare_bars(raw, tf, time.time())
    return E.indicators(bars) if len(bars) >= 30 else None


async def _headlines() -> list[dict[str, Any]]:
    if time.time() - float(_news_cache["at"]) < 600:
        return list(_news_cache["items"])
    try:
        from app.ai.news_feed import fetch_raw_headlines

        items = await asyncio.wait_for(fetch_raw_headlines(limit=60), timeout=8.0)
    except Exception as exc:
        logger.info("Agent desk: headlines unavailable: %s", exc)
        items = []
    _news_cache.update(at=time.time(), items=items)
    return list(items)


def _events() -> list[dict[str, Any]]:
    try:
        from app.ai.news_feed import get_economic_calendar

        return [e.model_dump() if hasattr(e, "model_dump") else dict(e) for e in get_economic_calendar()]
    except Exception:
        return []


_DERIV_CACHE: dict[str, tuple[float, Optional[float], Optional[float], str]] = {}
BYBIT_REST = "https://api.bybit.com"


def _derivs_feed(symbol: str) -> tuple[Optional[float], Optional[float]]:
    try:
        from app.market.feed import market_feed

        f, oi, at = market_feed.derivatives.get(symbol, (None, None, 0.0))
        if time.time() - float(at or 0) > 3 * 3600:
            return None, None
        return f, oi
    except Exception:
        return None, None


def parse_bybit(tickers: dict[str, Any], oi_hist: dict[str, Any]) -> tuple[Optional[float], Optional[float]]:
    """Funding (decimal) from /v5/market/tickers and the 1h open-interest change (%) from /v5/market/open-interest
    (newest first)."""
    lst = ((tickers or {}).get("result") or {}).get("list") or []
    funding = _fin(lst[0].get("fundingRate")) if lst else None
    rows = ((oi_hist or {}).get("result") or {}).get("list") or []
    oi = None
    if len(rows) >= 2:
        last, prev = _fin(rows[0].get("openInterest")), _fin(rows[1].get("openInterest"))
        if last is not None and prev:
            oi = round((last - prev) / prev * 100.0, 3)
    return funding, oi


OKX_REST = "https://www.okx.com"
_deriv_status: dict[str, Any] = {}


def parse_okx(funding: dict[str, Any], oi_hist: dict[str, Any]) -> tuple[Optional[float], Optional[float]]:
    """Funding (decimal) from /api/v5/public/funding-rate and the 1h open-interest change (%) from
    /api/v5/rubik/stat/contracts/open-interest-volume (rows [ts, oi, volume], newest first)."""
    data = (funding or {}).get("data") or []
    f = _fin(data[0].get("fundingRate")) if data else None
    rows = (oi_hist or {}).get("data") or []
    oi = None
    if len(rows) >= 2:
        last, prev = _fin(rows[0][1]), _fin(rows[1][1])
        if last is not None and prev:
            oi = round((last - prev) / prev * 100.0, 3)
    return f, oi


async def _fetch_bybit(client: Any, pair: str) -> tuple[Optional[float], Optional[float], str]:
    r1, r2 = await asyncio.gather(
        client.get(f"{BYBIT_REST}/v5/market/tickers", params={"category": "linear", "symbol": pair}),
        client.get(f"{BYBIT_REST}/v5/market/open-interest",
                   params={"category": "linear", "symbol": pair, "intervalTime": "1h", "limit": 2}),
    )
    f, oi = parse_bybit(r1.json() if r1.status_code == 200 else {}, r2.json() if r2.status_code == 200 else {})
    return f, oi, f"HTTP {r1.status_code}"


async def _fetch_okx(client: Any, coin: str) -> tuple[Optional[float], Optional[float], str]:
    r1, r2 = await asyncio.gather(
        client.get(f"{OKX_REST}/api/v5/public/funding-rate", params={"instId": f"{coin}-USDT-SWAP"}),
        client.get(f"{OKX_REST}/api/v5/rubik/stat/contracts/open-interest-volume", params={"ccy": coin, "period": "1H"}),
    )
    f, oi = parse_okx(r1.json() if r1.status_code == 200 else {}, r2.json() if r2.status_code == 200 else {})
    return f, oi, f"HTTP {r1.status_code}"


async def _derivs(symbol: str) -> tuple[Optional[float], Optional[float], str]:
    """Binance futures via the live feed; when that is unavailable (geo-blocked), Bybit, then OKX public APIs.
    Cached 10 min. Which source answered (or why none did) is kept in `_deriv_status` for the report."""
    f, oi = _derivs_feed(symbol)
    if f is not None:
        _deriv_status[symbol] = "Binance"
        return f, oi, "Binance"
    hit = _DERIV_CACHE.get(symbol)
    if hit and time.time() - hit[0] < 600:
        return hit[1], hit[2], hit[3]
    pair = symbol.replace("/", "").upper()
    tried: list[str] = []
    f = oi = None
    src = ""
    try:
        import httpx

        async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
            for name, fn, arg in (("Bybit", _fetch_bybit, pair), ("OKX", _fetch_okx, _coin(symbol))):
                try:
                    f, oi, why = await fn(client, arg)
                except Exception as exc:
                    f, oi, why = None, None, type(exc).__name__
                if f is not None:
                    src = name
                    break
                tried.append(f"{name}: {why}")
    except Exception as exc:
        tried.append(type(exc).__name__)
    _deriv_status[symbol] = src or ("yok (" + "; ".join(tried) + ")")
    _DERIV_CACHE[symbol] = (time.time(), f, oi, src)
    return f, oi, src


def _engine_names() -> dict[str, str]:
    from app.quant import signal_engines as se

    return {e["id"]: f"{e.get('label', e['id'])} {e['timeframe']}" for m in ("CRYPTO", "GOLD")
            for e in se.engines(include_blend_only=True, market=m)}


async def analyze(symbol: str, direction: Optional[str] = None, trigger: str = "BUTTON",
                  path: Optional[Path] = None, known: Optional[int] = None) -> dict[str, Any]:
    """Run the whole desk on `symbol` now (live data). Cached 60 s per symbol for the button. For a HARMAN
    candidate (`known` = its entry_ts) the engine council sees only votes known before it, as in the replay."""
    from app.market.instruments import get_instrument
    from app.market.signal_ledger import get_all_engine_signals
    from app.quant import signal_engines as se

    spec = get_instrument(symbol)
    sym = spec.symbol
    hit = _run_cache.get(sym)
    if trigger == "BUTTON" and direction is None and hit and time.time() - hit[0] < 60:
        return hit[1]
    is_crypto = spec.asset_class == "CRYPTO"
    now = time.time()
    x4, x1d, btc4, pack, heads = await asyncio.gather(
        _bars(sym, "4h", 260), _bars(sym, "1d", 420),
        _bars("BTC/USDT", "4h", 260) if is_crypto and sym != "BTC/USDT" else asyncio.sleep(0, result=None),
        get_all_engine_signals(symbol=sym), _headlines(),
    )
    if sym == "BTC/USDT":
        btc4 = x4
    j4, j1d, jb = index_at(x4, now, H4), index_at(x1d, now, D1), index_at(btc4, now, H4)
    blend_cfg = se.blend_config(se.market_for(sym)) or {}
    chg = None
    if _usable(x4, j4, need=2):
        chg = (float(x4["c"][j4]) / float(x4["c"][j4 - 1]) - 1.0) * 100.0  # type: ignore[index]
    funding, oi, deriv_src = await _derivs(sym) if is_crypto else (None, None, "")
    agents = [
        technical_agent(x4, j4, x1d, j1d),
        regime_agent(x4, j4, btc4, jb, is_btc=(sym == "BTC/USDT" or not is_crypto)),
        council_agent(pack.get("engines") or [], (int(known) - 1) if known else now, blend_cfg.get("weights") or {},
                      names=_engine_names()),
        derivatives_agent(funding, oi, chg, source=deriv_src),
        news_agent(heads, sym, _events(), is_crypto),
    ]
    final = risk_manager(agents, x4, j4, direction)
    harman = None
    bs = ((pack.get("blend") or {}).get("signals") or [])
    if bs and int(bs[-1].get("entry_ts") or 0) >= now - 48 * 3600:
        last = bs[-1]
        harman = {"direction": last["direction"], "entry_ts": int(last["entry_ts"]), "engine": last.get("engine"),
                  "score": last.get("score"), "outcome": last.get("outcome")}
    from app.ai import tradingagents_shadow as ta

    result = {
        "symbol": sym, "ran_at": datetime.now(timezone.utc).isoformat(), "trigger": trigger,
        "price": round(float(x4["c"][j4]), 6) if _usable(x4, j4, need=1) else None,
        "bar_close_ts": int(x4["t"][j4]) + H4 if _usable(x4, j4, need=1) else None,
        "agents": agents, "debate": debate(agents), "final": final, "summary_tr": summary_tr(sym, final, agents),
        "harman_latest": harman, "llm": {"tradingagents_ready": bool(ta.status()["ready"])},
        "disclaimer_tr": "Bilgi amaçlıdır; işlem açmaz. Kararın isabeti ileriye dönük ölçülür.",
    }
    try:
        await asyncio.to_thread(_save_run, result, path)
    except Exception as exc:  # the analysis is still returned
        logger.info("Agent desk run not saved: %s", exc)
    if trigger == "BUTTON" and direction is None:
        _run_cache[sym] = (time.time(), result)
    return result


def _save_run(r: dict[str, Any], path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute("INSERT INTO desk_runs (symbol, ran_at, trigger, bar_close, decision, score, confidence, payload)"
                     " VALUES (?,?,?,?,?,?,?,?)",
                     (r["symbol"], r["ran_at"], r["trigger"], r.get("bar_close_ts"), r["final"]["decision"], r["final"]["score"],
                      r["final"]["confidence"], json.dumps(r, ensure_ascii=False, default=str)))
        conn.execute("DELETE FROM desk_runs WHERE id NOT IN (SELECT id FROM desk_runs ORDER BY id DESC LIMIT 1500)")
        conn.commit()
    finally:
        conn.close()


def recent_runs_sync(limit: int = 12, path: Optional[Path] = None) -> list[dict[str, Any]]:
    conn = _connect(path)
    try:
        rows = conn.execute("SELECT symbol, ran_at, trigger, decision, score, confidence FROM desk_runs"
                            " WHERE trigger != 'AUTO' ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ----------------------------------------------------------------------------- HARMAN candidates (shadow)
def already_sync(symbol: str, known: int, path: Optional[Path] = None) -> bool:
    conn = _connect(path)
    try:
        return conn.execute("SELECT 1 FROM desk_shadow WHERE symbol=? AND known=?", (symbol, int(known))).fetchone() is not None
    finally:
        conn.close()


def record_sync(c: dict[str, Any], verdict: str, score: float, conf: int, reason: str, path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute(
            "INSERT OR IGNORE INTO desk_shadow (symbol, direction, known, trigger_engine, asked_at, verdict, score, confidence,"
            " reason_tr) VALUES (?,?,?,?,?,?,?,?,?)",
            (c["symbol"], c["direction"], int(c["known"]), c.get("trigger_engine"), datetime.now(timezone.utc).isoformat(),
             verdict, float(score), int(conf), reason[:600]),
        )
        conn.commit()
    finally:
        conn.close()


async def consult(c: dict[str, Any], path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """The desk's AGREE / DISAGREE on one HARMAN candidate, recorded once (forward)."""
    if int(c["known"]) < MEASURE_FROM:
        return None
    if await asyncio.to_thread(already_sync, c["symbol"], int(c["known"]), path):
        return None
    r = await analyze(c["symbol"], direction=str(c["direction"]), trigger="HARMAN", path=path, known=int(c["known"]))
    f = r["final"]
    await asyncio.to_thread(record_sync, c, f["verdict"], f["score"], f["confidence"], r["summary_tr"], path)
    return {"verdict": f["verdict"], "score": f["score"], "confidence": f["confidence"], "summary_tr": r["summary_tr"]}


def schedule(c: dict[str, Any]) -> None:
    """Fire-and-forget from the trader loop while the filter is off (trading never waits for it)."""
    task = asyncio.create_task(_safe_consult(c))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


async def _safe_consult(c: dict[str, Any]) -> Optional[dict[str, Any]]:
    try:
        return await asyncio.wait_for(consult(c), timeout=60.0)
    except Exception as exc:
        logger.info("Agent desk consult failed for %s: %s", c.get("symbol"), exc)
        return None


async def gate(c: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Used by the trader only while `is_active()`: the desk's verdict on the candidate (None on failure, which
    never blocks a trade)."""
    res = await _safe_consult(c)
    if res is not None:
        return res
    conn = _connect()
    try:
        row = conn.execute("SELECT verdict, score, confidence, reason_tr FROM desk_shadow WHERE symbol=? AND known=?",
                           (c["symbol"], int(c["known"]))).fetchone()
    finally:
        conn.close()
    return {"verdict": row["verdict"], "score": row["score"], "confidence": row["confidence"], "summary_tr": row["reason_tr"]} if row else None


def unresolved_sync(path: Optional[Path] = None) -> list[dict[str, Any]]:
    conn = _connect(path)
    try:
        return [dict(r) for r in conn.execute("SELECT id, symbol, known FROM desk_shadow WHERE outcome IS NULL").fetchall()]
    finally:
        conn.close()


def resolve_sync(row_id: int, outcome: str, net_r: float, path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute("UPDATE desk_shadow SET outcome=?, net_r=?, resolved_at=? WHERE id=? AND outcome IS NULL",
                     (outcome, float(net_r), datetime.now(timezone.utc).isoformat(), int(row_id)))
        conn.commit()
    finally:
        conn.close()


async def resolve_outcomes_once(path: Optional[Path] = None) -> int:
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
            logger.info("Agent desk outcome lookup failed for %s: %s", sym, exc)
            continue
        sigs: dict[int, dict[str, Any]] = {}
        for key in ("blend", "blend_challenger"):
            for s in ((pack.get(key) or {}).get("signals") or []):
                sigs.setdefault(int(s["entry_ts"]), s)
        for r in items:
            s = sigs.get(int(r["known"]))
            if s and s.get("outcome") in ("WIN", "LOSS") and s.get("net_r") is not None:
                await asyncio.to_thread(resolve_sync, r["id"], s["outcome"], float(s["net_r"]), path)
                done += 1
    return done


# ----------------------------------------------------------------------------- stats + report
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
    pf_all = all_s["pf"] if all_s["pf"] is not None else float("inf")
    pf_ag = agree["pf"] if agree["pf"] is not None else float("inf")
    pf_dis = disagree["pf"] if disagree["pf"] is not None else float("inf")
    return "PROMOTE" if pf_ag >= pf_all + PF_EDGE and pf_dis < pf_all else "REJECT"


def split_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r.get("outcome") in ("WIN", "LOSS") and r.get("net_r") is not None]
    all_s = _stats([float(r["net_r"]) for r in done])
    agree = _stats([float(r["net_r"]) for r in done if r["verdict"] == "AGREE"])
    disagree = _stats([float(r["net_r"]) for r in done if r["verdict"] == "DISAGREE"])
    return {"all": all_s, "agree": agree, "disagree": disagree, "verdict": verdict_rule(all_s, agree, disagree)}


def forward_rows_sync(path: Optional[Path] = None) -> list[dict[str, Any]]:
    conn = _connect(path)
    try:
        return [dict(r) for r in conn.execute(
            "SELECT symbol, direction, known, trigger_engine, verdict, score, confidence, reason_tr, outcome, net_r"
            " FROM desk_shadow ORDER BY id DESC").fetchall()]
    finally:
        conn.close()


def is_active() -> bool:
    """True only after the forward verdict is PROMOTE (cached 10 min)."""
    if time.time() - float(_active_cache["at"]) < 600:
        return bool(_active_cache["on"])
    try:
        on = split_stats(forward_rows_sync())["verdict"] == "PROMOTE"
    except Exception:
        on = False
    _active_cache.update(at=time.time(), on=on)
    return on


def report_sync(path: Optional[Path] = None) -> dict[str, Any]:
    rows = forward_rows_sync(path)
    fwd = split_stats(rows)
    return {
        "measure_from": datetime.fromtimestamp(MEASURE_FROM, tz=timezone.utc).isoformat(),
        "weights": WEIGHTS, "decide_at": DECIDE_AT, "agree_at": AGREE_AT,
        "rule_tr": (f"{MIN_RESOLVED} sonuçlanmış HARMAN adayı (her iki tarafta en az {MIN_PER_SIDE}) sonrası: masanın "
                    f"KATILDIKLARI tüm adaylardan en az {PF_EDGE} daha yüksek kâr faktörü, KATILMADIKLARI daha düşükse TERFİ "
                    "(test işlemcisi masanın katılmadığı adayları açmaz); değilse RED."),
        "forward": {**fwd, "asked": len(rows), "resolved": fwd["all"]["count"]},
        "active": fwd["verdict"] == "PROMOTE",
        "history_check": {"status": _history_check["status"], "at": _history_check["at"], **(_history_check["result"] or {})},
        "recent_candidates": rows[:15],
        "recent_runs": recent_runs_sync(12, path),
        "desk_signals": desk_signals_report(path),
        "auto": {**_auto_state, "pairs": auto_pairs(), "refresh_s": AUTO_REFRESH_S},
        "derivatives_sources": dict(_deriv_status),
    }


def desk_signals_report(path: Optional[Path] = None) -> dict[str, Any]:
    rows = signals_sync(path=path)
    st = signal_stats(rows)
    return {
        "rule_tr": (f"Masanın kendi sinyali: 4 saatlik kapanışta yeni AL/SAT kararı (güven ≥ %{SIGNAL_MIN_CONF}); stop "
                    f"{STOP_ATR} ATR, hedef {TARGET_ATR} ATR (2R), en fazla {MAX_HOLD_BARS} mum (5 gün), maliyet dahil. "
                    f"{SIG_MIN_RESOLVED} sonuçlanmış sinyalden sonra kâr faktörü ≥ {SIG_PF_MIN} ve net R > 0 ise TERFİ, değilse RED."),
        "stats": st, "verdict": signal_verdict(st), "open": [r for r in rows if r["outcome"] is None],
        "recent": rows[:25],
    }


# ----------------------------------------------------------------------------- history check (causal agents only)
def replay_verdicts(signals: Sequence[dict[str, Any]], packs: Sequence[dict[str, Any]], x4: Optional[dict[str, np.ndarray]],
                    x1d: Optional[dict[str, np.ndarray]], btc4: Optional[dict[str, np.ndarray]], weights: dict[str, float],
                    is_btc: bool) -> list[dict[str, Any]]:
    """The desk's verdict on past HARMAN signals with the agents that can be replayed without look-ahead (technical,
    regime, engine council: bars closed and votes known before the entry). Derivatives and news have no reliable
    history here and are left out (their weight is redistributed)."""
    out = []
    idx = council_index(packs)
    for s in signals:
        if s.get("outcome") not in ("WIN", "LOSS") or s.get("net_r") is None:
            continue
        known = int(s["entry_ts"])
        j4, j1d, jb = index_at(x4, known, H4), index_at(x1d, known, D1), index_at(btc4, known, H4)
        if not _usable(x4, j4):
            continue
        # the candidate's own vote is HARMAN itself: the council sees only votes known strictly before it
        agents = [technical_agent(x4, j4, x1d, j1d), regime_agent(x4, j4, btc4, jb, is_btc),
                  council_agent(packs, known - 1, weights, index=idx)]
        f = risk_manager(agents, x4, j4, str(s["direction"]))
        out.append({"known": known, "direction": s["direction"], "verdict": f["verdict"], "score": f["score"],
                    "outcome": s["outcome"], "net_r": float(s["net_r"])})
    return out


# ----------------------------------------------------------------------------- the desk's own signals
def new_signal(decision: str, confidence: int, prev_decision: Optional[str]) -> Optional[str]:
    """A desk signal is a NEW AL / SAT decision (different from the one at the previous 4h close)."""
    if decision in ("BUY", "SELL") and int(confidence) >= SIGNAL_MIN_CONF and decision != prev_decision:
        return decision
    return None


def plan_levels(direction: str, entry: float, atr: float) -> tuple[float, float]:
    d = 1 if direction == "BUY" else -1
    return entry - d * STOP_ATR * atr, entry + d * TARGET_ATR * atr


def simulate_exit(x4: dict[str, np.ndarray], j_entry: int, direction: str, entry: float, stop: float, target: float,
                  cost: float, max_bars: int = MAX_HOLD_BARS) -> Optional[dict[str, Any]]:
    """Walk the 4h bars after the entry bar: stop first when both levels are touched in one bar (conservative),
    time exit at the close of bar `max_bars`. Returns None while the trade is still open. R is after costs."""
    d = 1 if direction == "BUY" else -1
    risk = abs(entry - stop)
    if risk <= 0:
        return None
    cost_r = cost * entry / risk
    n = len(x4["t"])
    for k in range(j_entry + 1, min(n, j_entry + 1 + max_bars)):
        hi, lo = float(x4["h"][k]), float(x4["lo"][k])
        hit_stop = lo <= stop if d > 0 else hi >= stop
        hit_tgt = hi >= target if d > 0 else lo <= target
        if hit_stop:
            r, why = -1.0, "STOP"
        elif hit_tgt:
            r, why = abs(target - entry) / risk, "TARGET"
        elif k == j_entry + max_bars:
            r, why = d * (float(x4["c"][k]) - entry) / risk, "TIME"
        else:
            continue
        net = round(r - cost_r, 3)
        return {"exit_ts": int(x4["t"][k]) + H4, "exit_index": k, "net_r": net, "outcome": "WIN" if net > 0 else "LOSS",
                "exit_reason": why}
    return None


def replay_desk_signals(x4: Optional[dict[str, np.ndarray]], x1d: Optional[dict[str, np.ndarray]],
                        btc4: Optional[dict[str, np.ndarray]], packs: Sequence[dict[str, Any]], weights: dict[str, float],
                        is_btc: bool, cost: float, start_ts: float = 0.0) -> list[dict[str, Any]]:
    """The desk's own signals on history, decided at every 4h close with only what was known then (technical,
    regime, engine council), one open signal per pair. Same rules as the live loop."""
    if x4 is None:
        return []
    idx = council_index(packs)
    out: list[dict[str, Any]] = []
    prev: Optional[str] = None
    busy_until = -1
    n = len(x4["t"])
    for j in range(210, n - 1):
        close_ts = int(x4["t"][j]) + H4
        if close_ts < start_ts:
            continue
        agents = [technical_agent(x4, j, x1d, index_at(x1d, close_ts, D1)),
                  regime_agent(x4, j, btc4, index_at(btc4, close_ts, H4), is_btc),
                  council_agent(packs, close_ts, weights, index=idx)]
        f = risk_manager(agents, x4, j)
        sig = new_signal(f["decision"], f["confidence"], prev)
        prev = f["decision"]
        if not sig or j <= busy_until:
            continue
        atr = float(x4["atr"][j])
        if not math.isfinite(atr) or atr <= 0:
            continue
        entry = float(x4["c"][j])
        stop, target = plan_levels(sig, entry, atr)
        res = simulate_exit(x4, j, sig, entry, stop, target, cost)
        if res is None:
            break  # still open at the end of the data
        busy_until = res["exit_index"]
        out.append({"known": close_ts, "direction": sig, "score": f["score"], "confidence": f["confidence"], **res})
    return out


def signal_stats(rows: Sequence[dict[str, Any]], days: Optional[float] = None) -> dict[str, Any]:
    done = [r for r in rows if r.get("outcome") in ("WIN", "LOSS") and r.get("net_r") is not None]
    st = _stats([float(r["net_r"]) for r in done])
    if days and days > 0:
        st["per_month"] = round(len(done) / days * 30.0, 1)
    return st


def signal_verdict(st: dict[str, Any]) -> str:
    if st["count"] < SIG_MIN_RESOLVED:
        return "MEASURING"
    pf = st["pf"] if st["pf"] is not None else float("inf")
    return "PROMOTE" if pf >= SIG_PF_MIN and st["net_r"] > 0 else "REJECT"


def process_auto_run(r: dict[str, Any], path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """After an AUTO run is saved: record a desk signal when its decision is new at this 4h close."""
    bar = r.get("bar_close_ts")
    f = r["final"]
    if not bar or f["decision"] not in ("BUY", "SELL") or not f.get("plan"):
        return None
    conn = _connect(path)
    try:
        firsts = conn.execute("SELECT COUNT(*) FROM desk_runs WHERE symbol=? AND trigger='AUTO' AND bar_close=?",
                              (r["symbol"], int(bar))).fetchone()[0]
        if firsts > 1:
            return None  # only the first run after a 4h close may open a signal (as in the replay)
        prev = conn.execute("SELECT decision FROM desk_runs WHERE symbol=? AND trigger='AUTO' AND bar_close<?"
                            " ORDER BY bar_close DESC, id DESC LIMIT 1", (r["symbol"], int(bar))).fetchone()
        sig = new_signal(f["decision"], f["confidence"], prev["decision"] if prev else None)
        if not sig:
            return None
        if conn.execute("SELECT 1 FROM desk_signals WHERE symbol=? AND outcome IS NULL", (r["symbol"],)).fetchone():
            return None
        p = f["plan"]
        conn.execute(
            "INSERT OR IGNORE INTO desk_signals (symbol, direction, known, entry, stop_loss, target, score, confidence,"
            " summary_tr, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (r["symbol"], sig, int(bar), float(p["entry"]), float(p["stop_loss"]), float(p["target"]), f["score"],
             f["confidence"], r.get("summary_tr"), datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        return {"symbol": r["symbol"], "direction": sig, "known": int(bar), **p}
    finally:
        conn.close()


def open_signals_sync(path: Optional[Path] = None) -> list[dict[str, Any]]:
    conn = _connect(path)
    try:
        return [dict(x) for x in conn.execute("SELECT * FROM desk_signals WHERE outcome IS NULL").fetchall()]
    finally:
        conn.close()


def close_signal_sync(row_id: int, res: dict[str, Any], path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute("UPDATE desk_signals SET outcome=?, net_r=?, exit_ts=?, exit_reason=? WHERE id=? AND outcome IS NULL",
                     (res["outcome"], float(res["net_r"]), int(res["exit_ts"]), res["exit_reason"], int(row_id)))
        conn.commit()
    finally:
        conn.close()


def signals_sync(limit: Optional[int] = None, symbol: Optional[str] = None, path: Optional[Path] = None) -> list[dict[str, Any]]:
    conn = _connect(path)
    try:
        q = "SELECT symbol, direction, known, entry, stop_loss, target, score, confidence, summary_tr, outcome, net_r," \
            " exit_ts, exit_reason FROM desk_signals"
        args: list[Any] = []
        if symbol:
            q += " WHERE symbol=?"
            args.append(symbol)
        q += " ORDER BY known DESC"
        if limit:
            q += f" LIMIT {int(limit)}"
        return [dict(x) for x in conn.execute(q, args).fetchall()]
    finally:
        conn.close()


async def resolve_signals_once(path: Optional[Path] = None) -> int:
    from app.market.instruments import get_instrument
    from app.quant import signal_engines as se

    done = 0
    for row in await asyncio.to_thread(open_signals_sync, path):
        x4 = await _bars(row["symbol"], "4h", 260)
        if x4 is None:
            continue
        j = index_at(x4, int(row["known"]), H4)
        if j < 0 or int(x4["t"][j]) + H4 != int(row["known"]):
            continue
        spec = get_instrument(row["symbol"])
        res = simulate_exit(x4, j, row["direction"], float(row["entry"]), float(row["stop_loss"]), float(row["target"]),
                            se.cost_for(spec.symbol, spec.asset_class))
        if res:
            await asyncio.to_thread(close_signal_sync, row["id"], res, path)
            done += 1
    return done


_auto_state: dict[str, Any] = {"last_pass": 0.0, "last_bar": 0, "runs": 0, "signals": 0, "last_error": None}


def auto_pairs() -> list[str]:
    from app.quant import signal_engines as se

    return list(dict.fromkeys(["XAUUSD"] + list(CORE_PAIRS) + se.extra_crypto_pairs()))


async def auto_pass(path: Optional[Path] = None) -> int:
    """Analyse every pair once (live data) and record the desk's new signals. Returns signals opened."""
    opened = 0
    for sym in auto_pairs():
        try:
            r = await asyncio.wait_for(analyze(sym, trigger="AUTO", path=path), timeout=90.0)
            _auto_state["runs"] += 1
            if await asyncio.to_thread(process_auto_run, r, path):
                opened += 1
        except Exception as exc:
            _auto_state["last_error"] = f"{sym}: {type(exc).__name__}: {str(exc)[:120]}"
            logger.info("Agent desk auto pass failed for %s: %s", sym, exc)
    _auto_state["signals"] += opened
    return opened


def auto_due(now: float) -> bool:
    """Hourly, and 5 minutes after every 4h close (when the new bar's data has arrived)."""
    bar = int(now // H4) * H4
    if bar > int(_auto_state["last_bar"]) and now - bar >= 300:
        return True
    return now - float(_auto_state["last_pass"]) >= AUTO_REFRESH_S


async def run_history_check() -> dict[str, Any]:
    from app.market.signal_ledger import get_all_engine_signals
    from app.quant import signal_engines as se

    weights = (se.blend_config("CRYPTO") or {}).get("weights") or {}
    btc4 = await _bars("BTC/USDT", "4h", 2600)
    rows: list[dict[str, Any]] = []
    sig_rows: list[dict[str, Any]] = []
    per_pair: dict[str, Any] = {}
    span_days = 0.0
    for sym in CORE_PAIRS:
        try:
            pack = await get_all_engine_signals(symbol=sym)
        except Exception as exc:
            logger.info("Agent desk history: %s skipped: %s", sym, exc)
            continue
        x4 = btc4 if sym == "BTC/USDT" else await _bars(sym, "4h", 2600)
        x1d = await _bars(sym, "1d", 700)
        if x4 is None or len(x4["t"]) < 260:
            continue
        engines = pack.get("engines") or []
        sigs = (pack.get("blend") or {}).get("signals") or []
        rr = await asyncio.to_thread(replay_verdicts, sigs, engines, x4, x1d, btc4, weights, sym == "BTC/USDT")
        # start where the engine council has votes (its history is shorter than the bars')
        firsts = [min(int(sg["entry_ts"]) for sg in p["signals"]) for p in engines if p.get("supported") and p.get("signals")]
        start = float(min(firsts)) + COUNCIL_WINDOW_H * 3600 if firsts else float(x4["t"][210])
        start = max(start, float(x4["t"][210]))
        ds = await asyncio.to_thread(replay_desk_signals, x4, x1d, btc4, engines, weights, sym == "BTC/USDT",
                                     se.CRYPTO_COST, start)
        days = (float(x4["t"][-1]) - start) / 86400.0
        span_days = max(span_days, days)
        rows += [{**r, "symbol": sym} for r in rr]
        sig_rows += [{**r, "symbol": sym} for r in ds]
        per_pair[sym] = {"harman": split_stats(rr), "desk_signals": signal_stats(ds, days)}
    res = split_stats(rows)
    n_pairs = max(1, len(per_pair))
    ds_all = signal_stats(sig_rows, span_days)
    if span_days > 0:
        ds_all["per_month_all_pairs"] = round(ds_all["count"] / span_days * 30.0, 1)
        ds_all["per_month"] = round(ds_all["count"] / span_days * 30.0 / n_pairs, 1)
    try:
        gold = await run_gold_history_check()
    except Exception as exc:
        logger.warning("Agent desk gold history failed: %s", exc)
        gold = {"error_tr": f"{type(exc).__name__}: {str(exc)[:160]}"}
    return {**res, "signals": len(rows), "per_pair": per_pair, "span_days": round(span_days), "gold": gold,
            "desk_signals": ds_all, "desk_signals_recent": sorted(sig_rows, key=lambda r: -r["known"])[:30],
            "agents_used_tr": "Teknik analist, rejim analisti ve motor konseyi (geçmişte bakılmadan yeniden oynatılabilenler)"}


async def paxg_history(tf: str, n_bars: int) -> list[dict[str, Any]]:
    """Closed PAXG/USDT bars (the gold proxy every gold engine was researched on), paged back from now."""
    import httpx

    from app.quant import engine_lab as E

    sec = E.TF_SEC[tf]
    rows: dict[int, dict[str, Any]] = {}
    end_ms: Optional[int] = None
    async with httpx.AsyncClient(timeout=20.0) as client:
        while len(rows) < n_bars:
            params: dict[str, Any] = {"symbol": "PAXGUSDT", "interval": tf, "limit": 1000}
            if end_ms is not None:
                params["endTime"] = end_ms
            r = await client.get("https://data-api.binance.vision/api/v3/klines", params=params)
            r.raise_for_status()
            page = r.json()
            if not page:
                break
            for k in page:
                t = int(k[0]) // 1000
                rows[t] = {"time": t, "open": float(k[1]), "high": float(k[2]), "low": float(k[3]),
                           "close": float(k[4]), "volume": float(k[5])}
            first = int(page[0][0])
            if end_ms is not None and first >= end_ms:
                break
            end_ms = first - 1
            if len(page) < 1000:
                break
    now = time.time()
    return [rows[t] for t in sorted(rows) if t + sec <= now]


def gold_replay(bars: dict[str, list[dict[str, Any]]], engines_: Sequence[dict[str, Any]], blend_cfg: dict[str, Any],
                cost: float) -> dict[str, Any]:
    """Gold HARMAN and the desk on long PAXG history: every gold engine recomputed on its own timeframe, the gold
    blend from them, then the same causal replays as crypto (no BTC context, no derivatives, no news)."""
    from app.quant import engine_lab as E
    from app.quant import signal_engines as se

    packs = []
    for eng in engines_:
        b = bars.get(eng["timeframe"]) or []
        packs.append({"engine": eng["id"], "supported": True, "signals": se.engine_signals(eng, b, cost)})
    blend = se.blend_from_packs(packs, blend_cfg) if blend_cfg else []
    x4 = E.indicators(bars["4h"]) if len(bars.get("4h") or []) >= 260 else None
    x1d = E.indicators(bars["1d"]) if len(bars.get("1d") or []) >= 30 else None
    weights = blend_cfg.get("weights") or {}
    rr = replay_verdicts(blend, packs, x4, x1d, None, weights, True)
    firsts = [min(int(sg["entry_ts"]) for sg in p["signals"]) for p in packs if p["signals"]]
    start = (float(min(firsts)) + COUNCIL_WINDOW_H * 3600) if firsts else 0.0
    if x4 is not None:
        start = max(start, float(x4["t"][210]))
    ds = replay_desk_signals(x4, x1d, None, packs, weights, True, cost, start)
    days = ((float(x4["t"][-1]) - start) / 86400.0) if x4 is not None else 0.0
    harman = signal_stats(blend, days)
    return {"harman": harman, "harman_verdicts": split_stats(rr), "desk_signals": signal_stats(ds, days),
            "span_days": round(days), "desk_signals_recent": sorted(ds, key=lambda r: -r["known"])[:15],
            "source_tr": "PAXG/USDT (Binance) mumları: altın motorlarının araştırıldığı veri; canlı analiz XAUUSD fiyatıyla yapılır."}


async def run_gold_history_check() -> dict[str, Any]:
    from app.quant import signal_engines as se

    blend_cfg = se.blend_config("GOLD") or {}
    engines_ = se.engines(include_blend_only=True, market="GOLD")
    if not engines_:
        return {"error_tr": "Altın motor kaydı bulunamadı."}
    need = {"2h": 4800, "4h": 2900, "1d": 1000}
    tfs = sorted({e["timeframe"] for e in engines_} | {"4h", "1d"})
    got = await asyncio.gather(*(paxg_history(tf, need.get(tf, 2000)) for tf in tfs))
    bars = dict(zip(tfs, got))
    return await asyncio.to_thread(gold_replay, bars, engines_, blend_cfg, se.GOLD_COST)


async def ensure_history_check(force: bool = False) -> None:
    if _history_lock.locked():
        return
    if not force and _history_check["status"] == "DONE" and _history_check["at"] and \
            time.time() - datetime.fromisoformat(_history_check["at"]).timestamp() < 12 * 3600:
        return
    async with _history_lock:
        _history_check["status"] = "COMPUTING"
        try:
            _history_check["result"] = await run_history_check()
            _history_check["status"] = "DONE"
        except Exception as exc:
            logger.warning("Agent desk history check failed: %s", exc)
            _history_check["status"] = "ERROR"
            _history_check["result"] = {"error_tr": f"{type(exc).__name__}: {str(exc)[:160]}"}
        _history_check["at"] = datetime.now(timezone.utc).isoformat()


def start_history_check() -> None:
    if _history_lock.locked() or _history_check["status"] in ("DONE", "COMPUTING"):
        return
    task = asyncio.create_task(ensure_history_check())
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


async def background_agent_desk_loop() -> None:
    """Runs on its own inside the app: analyses every pair hourly and after each 4h close, records the desk's
    signals, fills in results and keeps the history check fresh. No API key, no outside session."""
    await asyncio.sleep(180)
    last_resolve = 0.0
    while True:
        now = time.time()
        try:
            if auto_due(now):
                _auto_state["last_bar"] = int(now // H4) * H4 if now - int(now // H4) * H4 >= 300 else _auto_state["last_bar"]
                _auto_state["last_pass"] = now
                n = await auto_pass()
                if n:
                    logger.info("Agent desk: %d new desk signals", n)
            if now - last_resolve >= 1800:
                last_resolve = now
                a = await resolve_outcomes_once()
                b = await resolve_signals_once()
                if a or b:
                    logger.info("Agent desk: %d candidate and %d signal results filled in", a, b)
                _active_cache["at"] = 0.0
                await ensure_history_check()
        except Exception as exc:
            _auto_state["last_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
            logger.warning("Agent desk loop error: %s", exc)
        await asyncio.sleep(120)


# ---------------------------------------------------------------------------------------------------------------
# The desk as its own signal source on the chart (owner's request, 2026-12-09: "kendi isimleriyle yayınla"): its
# BUY / SELL signals are shown next to the engines under its own name. It is NOT part of HARMAN or the trader, and
# its numbers are shown as they are (tools/more_signals_study.py, causal replay, costs included).
DESK_EVIDENCE: dict[str, dict[str, Any]] = {"CRYPTO": {"y2024": {"n": 338, "win": 37.9, "pf": 1.02, "net_r": 3.7}, "y2025": {"n": 348, "win": 38.8, "pf": 1.14, "net_r": 30.3}, "y2026": {"n": 364, "win": 37.6, "pf": 1.01, "net_r": 1.4}}, "GOLD": {"y2024": {"n": 35, "win": 34.3, "pf": 0.86, "net_r": -3.0}, "y2025": {"n": 32, "win": 46.9, "pf": 1.26, "net_r": 4.7}, "y2026": {"n": 41, "win": 29.3, "pf": 0.8, "net_r": -5.8}}}  # tools/more_signals_result.json desk_alone
_DESK_PACK_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
DESK_PACK_TTL = 1800


def desk_engine_meta(market: str) -> dict[str, Any]:
    return {
        "id": DESK_ENGINE_ID, "name_tr": "Ajan masası (teknik + rejim + motor konseyi)", "label": "AJAN", "color": "#F59E0B",
        "family": "AGENT_DESK", "timeframe": "4h", "side": "BUY+SELL", "exit": "DESK",
        "exit_tr": f"{STOP_ATR:g} ATR stop, {TARGET_ATR:g} ATR hedef, en çok {MAX_HOLD_BARS} mum (4s)",
        "params": {}, "source": "agent-desk", "gold_ok": market == "GOLD", "status": "MEASURING",
        "note_tr": ("Ajan masasının kendi al/sat sinyalleri. HARMAN'a ve test işlemcisine girmez; geçmiş testi aşağıdaki "
                    "gibidir, ileriye dönük ölçüm sürüyor."),
        "evidence": DESK_EVIDENCE.get(market) or {},
    }


def desk_pack_signals(rows: Sequence[dict[str, Any]], x4: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """replay_desk_signals rows in the chart's engine-signal shape."""
    out = []
    t = x4["t"]
    for r in rows:
        j = int(np.searchsorted(t, int(r["known"]) - H4))
        if j >= len(t):
            continue
        entry = float(x4["c"][j])
        atr = float(x4["atr"][j])
        stop, target = plan_levels(r["direction"], entry, atr)
        out.append({"engine": DESK_ENGINE_ID, "direction": r["direction"], "signal_bar_ts": int(t[j]), "entry_ts": int(r["known"]),
                    "entry_price": round(entry, 6), "stop_loss": round(stop, 6), "target": round(target, 6),
                    "outcome": r.get("outcome") or "OPEN", "net_r": r.get("net_r"), "exit_ts": r.get("exit_ts"),
                    "reason_tr": f"Ajan masası {'AL' if r['direction'] == 'BUY' else 'SAT'} (skor {float(r.get('score') or 0):+.2f}, güven %{int(r.get('confidence') or 0)})"})
    return out


async def desk_engine_pack(symbol: str, engine_packs: Sequence[dict[str, Any]], market: str, cost: float) -> dict[str, Any]:
    """The desk's signals on `symbol` (causal replay of the chart's 4h history), cached 30 min."""
    base = {"symbol": symbol, "engine": DESK_ENGINE_ID, "timeframe": "4h", "meta": desk_engine_meta(market)}
    hit = _DESK_PACK_CACHE.get(symbol)
    now = time.time()
    if hit and now - hit[0] < DESK_PACK_TTL:
        return hit[1]
    from app.quant import signal_engines as se

    is_crypto = market == "CRYPTO"
    x4, x1d, btc4 = await asyncio.gather(
        _bars(symbol, "4h", 1300), _bars(symbol, "1d", 500),
        _bars("BTC/USDT", "4h", 1300) if is_crypto and symbol != "BTC/USDT" else asyncio.sleep(0, result=None))
    if symbol == "BTC/USDT":
        btc4 = x4
    if x4 is None or len(x4["t"]) < 260:
        out = {**base, "supported": True, "signals": [], "note_tr": "Ajan masası için yeterli 4s geçmişi yok."}
    else:
        weights = (se.blend_config(market) or {}).get("weights") or {}
        rows = await asyncio.to_thread(replay_desk_signals, x4, x1d, btc4, list(engine_packs), weights,
                                       symbol == "BTC/USDT" or not is_crypto, cost)
        sigs = desk_pack_signals(rows, x4)
        out = {**base, "supported": True, "signals": sigs, "stats": se.stats(sigs), "bars": int(len(x4["t"]))}
    if len(_DESK_PACK_CACHE) > 80:
        _DESK_PACK_CACHE.clear()
    _DESK_PACK_CACHE[symbol] = (now, out)
    return out
