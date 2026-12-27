"""
Parity-Isolated, Self-Healing Multi-Engine Online Learning & Instant Post-Mortem layer for NOVA
(`backend/app/nova/self_healing.py`).

Four parts, all computed from real closed candles and real resolved NOVA signals only (no synthetic data, no
placeholder metrics; when the evidence is missing the module says so instead of inventing a number):

1. `ParityBrainStore` — isolated, persistent brains. XAUUSD has its own brain (weights, candle anatomy, checkpoints);
   crypto learns per cluster (BTC leader / major L1s / high-beta alts) so shared momentum dynamics are pooled without
   ever touching gold. State lives in the NOVA SQLite database on the Railway data volume, so restarts keep it.
   Every promoted change is a verified checkpoint (`last_verified_state`). When a timeframe leaves an ERRATIC phase,
   its normal-regime policies are resumed from the last checkpoint verified in a NORMAL phase, while the deltas
   learned for the high-volatility regime are kept (never a reset to static defaults).
2. `DynamicEnsembleRouter` — every timeframe (1m, 5m, 10m, and 15m/30m/1h/4h) keeps its own weight matrix over four
   sub-engines (momentum/impulse, liquidity-sweep reversal, micro-structure breakout, mean-reversion pullback) per
   own-timeframe regime (trend, range/chop, high-volatility). No timeframe gates another. A weight never mutes a
   signal: a down-weighted sub-engine keeps firing, but its entries switch to confirmation (body-close) timing, so
   rotation changes HOW entries trigger, not HOW MANY.
3. `InstantPostMortemAnalyzer` — the moment a signal is stopped (or time-exits at a loss) its candles are classified
   into WICK_LIQUIDITY_SWEEP, FAKE_BREAKOUT_CHOP, COUNTER_IMPULSE_SHOCK, PREMATURE_ENTRY_TIMING or
   VOLATILITY_SPREAD_ANOMALY (or NORMAL_STRUCTURE_LOSS when no rule matches: no fix is invented then). A provisional
   tag is written instantly; the final tag (and the fix) waits for `POST_BARS` candles after the exit, which some
   rules need to see the follow-through. Each cause maps to an ordered list of remediation rules (primary +
   alternative) for that parity + timeframe + regime + sub-engine.
4. `BlindShadowValidator` — a fix is promoted only after a blind replay on resolved signals the fix never saw: every
   signal that was ever used to derive a fix for this brain/timeframe, and every signal overlapping the failing
   trade's window, is excluded. Baseline (current live policy) and candidate are replayed with the same barrier
   simulator on the same candles. Promotion needs: net R higher by max(0.25R, 0.01R x n), PF not lower, win rate not lower by more than 2 points,
   the same number of signals (no starvation) and BUY/SELL coverage kept. Otherwise the alternative rule is tried;
   if that fails too the mutation is rejected and logged.

Barrier replay (used by both sides of every comparison): fill per the entry plan (market / wick-retest limit /
body-close confirmation, with a market fallback after `WAIT_BARS` so nothing is cancelled), stop = signal stop
(optionally pushed out by `sl_buffer_atr`), one target = the signal's TP1 price, stop-first inside a bar, time exit
after `MAX_HOLD_BARS`, costs = the signal's own cost in R rescaled to the new risk. It is a like-for-like comparison
tool; NOVA's own reported outcomes (partials, runner, locks) are unchanged.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Iterable, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

SELF_HEALING_VERSION = "NOVA_SELF_HEALING_V1"

SUB_ENGINES: tuple[str, ...] = (
    "MOMENTUM_IMPULSE",
    "LIQUIDITY_SWEEP_REVERSAL",
    "MICRO_BREAKOUT",
    "MEAN_REVERSION_PULLBACK",
)
SUB_ENGINE_TR: dict[str, str] = {
    "MOMENTUM_IMPULSE": "Momentum / İtki",
    "LIQUIDITY_SWEEP_REVERSAL": "Likidite Süpürme Dönüşü",
    "MICRO_BREAKOUT": "Mikro Yapı Kırılımı",
    "MEAN_REVERSION_PULLBACK": "Ortalamaya Dönüş / Geri Çekilme",
}
REGIMES: tuple[str, ...] = ("TREND", "RANGE_CHOP", "HIGH_VOL")
REGIME_TR: dict[str, str] = {"TREND": "Trend", "RANGE_CHOP": "Yatay / Testere", "HIGH_VOL": "Yüksek Oynaklık"}
PHASE_TR: dict[str, str] = {"NORMAL": "Normal yapı", "ERRATIC": "Düzensiz (çalkantılı) faz"}
ROOT_CAUSES_TR: dict[str, str] = {
    "WICK_LIQUIDITY_SWEEP": "Fitil Likidite Süpürmesi (stop avı)",
    "FAKE_BREAKOUT_CHOP": "Sıkışık Bölgede Sahte Kırılım",
    "COUNTER_IMPULSE_SHOCK": "Ters Yönlü İtki Şoku",
    "PREMATURE_ENTRY_TIMING": "Erken Giriş (yön doğru, zamanlama erken)",
    "VOLATILITY_SPREAD_ANOMALY": "Oynaklık / Makas Anomalisi",
    "NORMAL_STRUCTURE_LOSS": "Belirgin Kök Neden Yok (normal yapı kaybı)",
}
ENTRY_MODE_TR: dict[str, str] = {
    "MARKET": "Piyasa girişi (sinyal sonrası ilk açılış)",
    "WICK_RETEST": "Fitil yeniden testi (limit, geri çekilmede)",
    "BODY_CLOSE_CONFIRM": "Gövde kapanışı onayı",
    "BODY_CLOSE_STRICT": "Kesin gövde kapanışı onayı (onay yoksa iptal)",
    "LIMIT_PULLBACK_STRICT": "Kesin limit geri çekilme (dolmazsa iptal)",
}

TF_SEC: dict[str, int] = {"1m": 60, "5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}

DEFAULT_WEIGHT = 1.0 / len(SUB_ENGINES)
WEIGHT_FLOOR = 0.08  # never mute: the smallest share a sub-engine can hold
WEIGHT_CAP = 0.55
WEIGHT_STEP = 0.08
CONFIRM_BELOW_WEIGHT = 0.18  # a sub-engine below this share enters on body-close confirmation
WAIT_BARS = 3
MAX_HOLD_BARS = 120
POST_BARS = 6  # candles after the exit before a post-mortem is final
HOLDOUT_MAX = 80
HOLDOUT_MIN = 12
MAX_BACKLOG_PER_SERIES = 6  # first sight of a series: only its most recent failures are analysed
WR_TOLERANCE_PP = 2.0
MIN_GAIN_R = 0.25  # promotion needs net R above baseline by max(MIN_GAIN_R, MIN_GAIN_PER_SIGNAL x n): no noise promotions
MIN_GAIN_PER_SIGNAL = 0.01
MAX_EVENTS_KEPT = 4000

_FAMILY_SWEEP = {
    "SMC_LIQ_SWEEP", "SFP_LIQUIDITY_RAID", "GOLD_STOP_HUNT_WICK", "NFI_DIP_ABSORPTION", "ORDERFLOW_DIVERGENCE_REV",
    "HZ1_ANCHORED_LIQUIDITY_SCALP", "LIQUIDITY_GRAB", "STOP_HUNT", "LIQUIDITY_SWEEP_RECLAIM", "CHOCH_FVG_MITIGATION",
}
_FAMILY_BREAKOUT = {
    "SESSION_MACRO_BREAKOUT", "SESSION_ORB_VWAP_IMPULSE", "DONCHIAN_N", "KELTNER", "KELTNER_P", "VOLBREAK", "SQUEEZE",
    "CRYPTO_SQUEEZE_EXPANSION", "COMPRESSION_RVOL_IMPULSE", "HZ2_SESSION_DISPLACEMENT_COIL", "HZ3_STRUCTURAL_BOS_SWING",
    "BOS", "ORB", "BOS_RETEST", "NY_13UTC_ORB_BREAKOUT", "LONDON_07UTC_ORB_BREAKOUT", "SQUEEZE_RVOL_IMPULSE",
}
_FAMILY_MEANREV = {
    "WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "MACRO_RSI_PULLBACK", "NADARAYA_ENV", "ZSCORE", "CCI", "FISHER_EXTREME",
    "MFI_PIVOT_REV", "MACD_BB_INFLECTION", "VUMANCHU_CIPHER", "BBANDS", "RSI_REV", "STOCH_REV", "OB_MITIGATION",
    "SR_SWING_BOUNCE", "VWAP_BAND_REVERSION",
}

CRYPTO_CLUSTERS: dict[str, tuple[str, ...]] = {
    "CRYPTO_BTC_LEADER": ("BTC/USDT",),
    "CRYPTO_MAJOR_L1": ("ETH/USDT", "SOL/USDT", "BNB/USDT", "ADA/USDT", "AVAX/USDT", "TON/USDT", "TRX/USDT"),
    "CRYPTO_HIGH_BETA": ("XRP/USDT", "DOGE/USDT"),
}
BRAIN_LABEL_TR: dict[str, str] = {
    "XAUUSD": "XAUUSD Özel Altın Beyni (izole)",
    "CRYPTO_BTC_LEADER": "Kripto · BTC Lider Beyni",
    "CRYPTO_MAJOR_L1": "Kripto · Büyük L1 Kümesi (ETH, SOL, BNB, ADA, AVAX, TON, TRX)",
    "CRYPTO_HIGH_BETA": "Kripto · Yüksek Beta Kümesi (XRP, DOGE)",
}


# ----------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------
def brain_key_for(symbol: str, asset_class: str = "") -> str:
    """XAUUSD is isolated; crypto goes to its cluster; any other parity gets its own isolated brain."""
    sym = str(symbol).upper()
    if sym == "XAUUSD":
        return "XAUUSD"
    for key, members in CRYPTO_CLUSTERS.items():
        if sym in members:
            return key
    if str(asset_class).upper() == "CRYPTO" or sym.endswith("/USDT"):
        return "CRYPTO_HIGH_BETA"
    return f"PARITY:{sym}"


def sub_engine_for(family: str) -> str:
    f = str(family or "").upper()
    if f in _FAMILY_BREAKOUT:
        return "MICRO_BREAKOUT"
    if f in _FAMILY_MEANREV:
        return "MEAN_REVERSION_PULLBACK"
    if f in _FAMILY_SWEEP or "SWEEP" in f or "WICK" in f or "RAID" in f:
        return "LIQUIDITY_SWEEP_REVERSAL"
    if f in _FAMILY_BREAKOUT or "BREAK" in f or "SQUEEZE" in f or "DONCHIAN" in f:
        return "MICRO_BREAKOUT"
    if f in _FAMILY_MEANREV or "PULLBACK" in f or "REV" in f or "ZSCORE" in f:
        return "MEAN_REVERSION_PULLBACK"
    return "MOMENTUM_IMPULSE"


def _arrays(bars: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "t": np.asarray([int(b["time"]) for b in bars], dtype=np.int64),
        "o": np.asarray([float(b["open"]) for b in bars], dtype=np.float64),
        "h": np.asarray([float(b["high"]) for b in bars], dtype=np.float64),
        "l": np.asarray([float(b["low"]) for b in bars], dtype=np.float64),
        "c": np.asarray([float(b["close"]) for b in bars], dtype=np.float64),
    }


def _atr_at(a: dict[str, np.ndarray], i: int, n: int = 14) -> float:
    """ATR of the n bars that closed BEFORE bar i (causal for an entry at bar i's open)."""
    s = max(1, i - n)
    if i - s < 2:
        return float(np.mean(a["h"][: max(i, 1)] - a["l"][: max(i, 1)])) if i > 0 else 0.0
    hi, lo, pc = a["h"][s:i], a["l"][s:i], a["c"][s - 1 : i - 1]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - pc), np.abs(lo - pc)))
    return float(np.mean(tr))


def _efficiency_ratio(c: np.ndarray, end: int, n: int = 20) -> float:
    s = max(0, end - n)
    if end - s < 3:
        return 0.0
    w = c[s:end]
    path = float(np.sum(np.abs(np.diff(w))))
    return float(abs(w[-1] - w[0]) / path) if path > 0 else 0.0


def classify_regime(a: dict[str, np.ndarray], end: int) -> tuple[str, str, dict[str, float]]:
    """Own-timeframe regime from bars [0, end) only: efficiency ratio + ATR percentile. Returns (regime, phase, metrics)."""
    if end < 40:
        return "RANGE_CHOP", "NORMAL", {"er": 0.0, "atr_pct": 0.5}
    er = _efficiency_ratio(a["c"], end, 20)
    rng = a["h"][max(0, end - 300) : end] - a["l"][max(0, end - 300) : end]
    cur = float(np.mean(rng[-14:])) if len(rng) >= 14 else float(np.mean(rng))
    roll = np.convolve(rng, np.ones(14) / 14.0, mode="valid") if len(rng) >= 28 else rng
    atr_pct = float(np.mean(roll <= cur)) if len(roll) else 0.5
    if atr_pct >= 0.90:
        regime = "HIGH_VOL"
    elif er >= 0.30:
        regime = "TREND"
    else:
        regime = "RANGE_CHOP"
    phase = "ERRATIC" if (atr_pct >= 0.95 and er < 0.20) else "NORMAL"
    return regime, phase, {"er": round(er, 3), "atr_pct": round(atr_pct, 3)}


def _session_of(ts: int) -> str:
    h = (int(ts) // 3600) % 24
    if h < 7:
        return "ASYA"
    if h < 13:
        return "LONDRA"
    if h < 21:
        return "NEW_YORK"
    return "GEC_SEANS"


def compute_candle_anatomy(bars: Sequence[dict[str, Any]], lookback: int = 2000, sweep_lb: int = 12) -> dict[str, Any]:
    """Wick-to-body ratios, range/ATR and liquidity-sweep rate per session, from real closed candles."""
    if len(bars) < sweep_lb + 30:
        return {"bars": len(bars), "sessions": {}, "note_tr": "Yeterli mum yok"}
    a = _arrays(bars[-lookback:])
    n = len(a["c"])
    body = np.abs(a["c"] - a["o"])
    upper = a["h"] - np.maximum(a["c"], a["o"])
    lower = np.minimum(a["c"], a["o"]) - a["l"]
    rng = a["h"] - a["l"]
    med_rng = float(np.median(rng[rng > 0])) if np.any(rng > 0) else 0.0
    sweeps = np.zeros(n, dtype=bool)
    for i in range(sweep_lb, n):
        ph = float(np.max(a["h"][i - sweep_lb : i]))
        pl = float(np.min(a["l"][i - sweep_lb : i]))
        sweeps[i] = (a["h"][i] > ph and a["c"][i] < ph) or (a["l"][i] < pl and a["c"][i] > pl)
    sess = np.asarray([_session_of(int(t)) for t in a["t"]])
    out: dict[str, Any] = {}
    for s in ("ASYA", "LONDRA", "NEW_YORK", "GEC_SEANS"):
        m = sess == s
        m[:sweep_lb] = False
        k = int(np.sum(m))
        if k < 10:
            continue
        b = np.maximum(body[m], max(med_rng * 0.02, 1e-12))
        out[s] = {
            "bars": k,
            "upper_wick_to_body": round(float(np.median(upper[m] / b)), 3),
            "lower_wick_to_body": round(float(np.median(lower[m] / b)), 3),
            "range_vs_median": round(float(np.mean(rng[m]) / med_rng), 3) if med_rng > 0 else 0.0,
            "sweep_rate_pct": round(100.0 * float(np.mean(sweeps[m])), 2),
        }
    return {"bars": n, "from_ts": int(a["t"][0]), "to_ts": int(a["t"][-1]), "sweep_lookback": sweep_lb, "sessions": out}


# ----------------------------------------------------------------------------------------------------------------
# Policy (per brain × timeframe × regime × sub-engine)
# ----------------------------------------------------------------------------------------------------------------
def default_tf_state() -> dict[str, Any]:
    return {
        "policy": {
            r: {e: {"w": DEFAULT_WEIGHT, "entry_mode": "MARKET", "retest_frac": 0.0, "sl_buffer_atr": 0.0} for e in SUB_ENGINES}
            for r in REGIMES
        },
        "regime": None,
        "phase": "NORMAL",
        "regime_metrics": {},
        "last_observed_bar_ts": 0,
        "counters": {"analyzed": 0, "promoted": 0, "rejected": 0, "no_fix": 0},
        "last_postmortem": None,
        "last_fix": None,
        "last_validation": None,
        "version": 0,
    }


def _normalize(row: dict[str, dict[str, Any]]) -> None:
    ws = np.asarray([max(WEIGHT_FLOOR, float(row[e]["w"])) for e in SUB_ENGINES])
    for _ in range(4):  # clamp then renormalise until stable
        ws = ws / ws.sum()
        ws = np.clip(ws, WEIGHT_FLOOR, WEIGHT_CAP)
    ws = ws / ws.sum()
    for e, w in zip(SUB_ENGINES, ws):
        row[e]["w"] = round(float(w), 4)


def effective_entry(cell: dict[str, Any]) -> tuple[str, float]:
    """A down-weighted sub-engine is never muted: it enters on body-close confirmation instead."""
    mode = str(cell.get("entry_mode") or "MARKET")
    if float(cell.get("w", DEFAULT_WEIGHT)) < CONFIRM_BELOW_WEIGHT and mode == "MARKET":
        mode = "BODY_CLOSE_CONFIRM"
    return mode, float(cell.get("retest_frac") or 0.0)


# ----------------------------------------------------------------------------------------------------------------
# Barrier replay
# ----------------------------------------------------------------------------------------------------------------
def _signal_side(sig: dict[str, Any]) -> int:
    return 1 if str(sig.get("direction", "")).upper() in ("BUY", "LONG", "1") else -1


def replay_signal(
    sig: dict[str, Any],
    a: dict[str, np.ndarray],
    idx_of: dict[int, int],
    cell: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Replay one resolved signal under a policy cell. Returns None when its candles are not available."""
    e = idx_of.get(int(sig.get("entry_ts") or 0))
    if e is None:
        return None
    d = _signal_side(sig)
    entry0 = float(sig["entry_price"])
    sl0 = float(sig["sl_price"])
    tp = float(sig["tp1_price"])
    risk0 = abs(entry0 - sl0)
    if risk0 <= 0:
        return None
    atr = float(sig.get("structural_atr_px") or 0.0) or _atr_at(a, e)
    sl = sl0 - d * float(cell.get("sl_buffer_atr") or 0.0) * atr
    mode, frac = effective_entry(cell)
    n = len(a["c"])
    sig_close = float(a["c"][e - 1]) if e > 0 else entry0
    fill_i, fill_px, start_i, stopped_before_fill = e, entry0, e, False
    if mode == "WICK_RETEST" and frac > 0:
        limit = entry0 - d * frac * risk0
        fill_i = None
        for j in range(e, min(n, e + WAIT_BARS)):
            if (d == 1 and a["l"][j] <= sl) or (d == -1 and a["h"][j] >= sl):
                if (d == 1 and a["l"][j] <= limit) or (d == -1 and a["h"][j] >= limit):
                    fill_i, fill_px, start_i = j, limit, j  # filled then stopped in the same bar (stop-first)
                else:
                    stopped_before_fill = True
                break
            if (d == 1 and a["l"][j] <= limit) or (d == -1 and a["h"][j] >= limit):
                fill_i, fill_px, start_i = j, limit, j
                break
        if fill_i is None and not stopped_before_fill:
            j = min(n - 1, e + WAIT_BARS - 1)
            fill_i, fill_px, start_i = j, float(a["c"][j]), j + 1
    elif mode == "LIMIT_PULLBACK_STRICT" and frac > 0:
        limit = entry0 - d * frac * risk0
        fill_i = None
        for j in range(e, min(n, e + WAIT_BARS)):
            if (d == 1 and a["l"][j] <= sl) or (d == -1 and a["h"][j] >= sl):
                if (d == 1 and a["l"][j] <= limit) or (d == -1 and a["h"][j] >= limit):
                    fill_i, fill_px, start_i = j, limit, j
                else:
                    return None  # stop traded before limit fill: strict order cancelled
                break
            if (d == 1 and a["l"][j] <= limit) or (d == -1 and a["h"][j] >= limit):
                fill_i, fill_px, start_i = j, limit, j
                break
        if fill_i is None:
            return None  # expired unfilled — no late market chase fallback
    elif mode == "BODY_CLOSE_STRICT":
        fill_i = None
        for j in range(e, min(n, e + WAIT_BARS)):
            if (d == 1 and a["l"][j] <= sl) or (d == -1 and a["h"][j] >= sl):
                return None  # stop traded before body confirmation: strict alert cancelled
            if d * (a["c"][j] - sig_close) > 0:
                if j + 1 >= n:
                    return None
                fill_i, fill_px, start_i = j, float(a["o"][j + 1]), j + 1
                break
        if fill_i is None:
            return None  # expired unconfirmed — no late market chase fallback
    elif mode == "BODY_CLOSE_CONFIRM":
        fill_i = None
        for j in range(e, min(n, e + WAIT_BARS)):
            if (d == 1 and a["l"][j] <= sl) or (d == -1 and a["h"][j] >= sl):
                stopped_before_fill = True
                break
            if d * (a["c"][j] - sig_close) > 0 or j == min(n, e + WAIT_BARS) - 1:
                fill_i, fill_px, start_i = j, float(a["c"][j]), j + 1
                break
    if stopped_before_fill:
        # the stop level traded before the plan filled: counted as a full loss, never as a skipped signal
        cost_r = float(sig.get("cost_r") or 0.0)
        return {"r": round(-1.0 - cost_r, 4), "win": False, "side": d, "fill": "STOP_BEFORE_FILL"}
    risk = d * (fill_px - sl)
    if risk <= 0 or d * (tp - fill_px) <= 0:
        cost_r = float(sig.get("cost_r") or 0.0)
        return {"r": round(-1.0 - cost_r, 4), "win": False, "side": d, "fill": "INVALID_AFTER_FILL"}
    cost_r = float(sig.get("cost_r") or 0.0) * risk0 / risk
    exit_px: Optional[float] = None
    end = min(n, start_i + MAX_HOLD_BARS)
    for j in range(start_i, end):
        if (d == 1 and a["l"][j] <= sl) or (d == -1 and a["h"][j] >= sl):
            exit_px = sl
            break
        if (d == 1 and a["h"][j] >= tp) or (d == -1 and a["l"][j] <= tp):
            exit_px = tp
            break
    if exit_px is None:
        if end <= start_i or end >= n and end - start_i < MAX_HOLD_BARS:
            return None  # still open on the available candles: not a resolved replay
        exit_px = float(a["c"][end - 1])
    r = d * (exit_px - fill_px) / risk - cost_r
    return {"r": round(float(r), 4), "win": r > 0, "side": d, "fill": mode}


def replay_stats(rows: Iterable[Optional[dict[str, Any]]]) -> dict[str, Any]:
    rs = [x for x in rows if x is not None]
    n = len(rs)
    wins = [x["r"] for x in rs if x["r"] > 0]
    losses = [-x["r"] for x in rs if x["r"] <= 0]
    gw, gl = float(sum(wins)), float(sum(losses))
    return {
        "count": n,
        "buys": sum(1 for x in rs if x["side"] == 1),
        "sells": sum(1 for x in rs if x["side"] == -1),
        "win_rate_pct": round(100.0 * len(wins) / n, 1) if n else 0.0,
        "net_r": round(float(sum(x["r"] for x in rs)), 3),
        "expectancy_r": round(float(sum(x["r"] for x in rs)) / n, 4) if n else 0.0,
        "profit_factor": round(gw / gl, 3) if gl > 1e-9 else (99.0 if gw > 0 else 0.0),
        "avg_win_r": round(gw / len(wins), 3) if wins else 0.0,
        "avg_loss_r": round(gl / len(losses), 3) if losses else 0.0,
    }


# ----------------------------------------------------------------------------------------------------------------
# Instant post-mortem
# ----------------------------------------------------------------------------------------------------------------
class InstantPostMortemAnalyzer:
    """Classifies a failed signal from its own candles; maps the cause to ordered remediation rules."""

    @staticmethod
    def is_failure(sig: dict[str, Any]) -> bool:
        return str(sig.get("outcome")) == "SL_HIT" and float(sig.get("realized_r") or 0.0) < 0 and sig.get("resolved_ts")

    @staticmethod
    def analyze(sig: dict[str, Any], a: dict[str, np.ndarray], idx_of: dict[int, int]) -> Optional[dict[str, Any]]:
        e = idx_of.get(int(sig.get("entry_ts") or 0))
        if e is None:
            return None
        n = len(a["c"])
        rts = int(sig["resolved_ts"])
        x = int(np.searchsorted(a["t"], rts, side="right")) - 1
        x = max(e, min(x, n - 1))
        d = _signal_side(sig)
        entry, sl = float(sig["entry_price"]), float(sig["sl_price"])
        risk = abs(entry - sl)
        if risk <= 0:
            return None
        atr = _atr_at(a, e) or float(sig.get("structural_atr_px") or 0.0)
        post_n = min(POST_BARS, n - 1 - x)
        regime, phase, rm = classify_regime(a, e)
        engine = sub_engine_for(str(sig.get("specialist") or ""))
        tr_h, tr_l, tr_o, tr_c = a["h"][e : x + 1], a["l"][e : x + 1], a["o"][e : x + 1], a["c"][e : x + 1]
        pre_rng = a["h"][max(0, e - 20) : e] - a["l"][max(0, e - 20) : e]
        trade_rng = tr_h - tr_l
        evidence: dict[str, Any] = {
            "atr_at_entry": round(atr, 6),
            "risk_px": round(risk, 6),
            "trade_bars": int(x - e + 1),
            "post_bars_seen": int(post_n),
            "er20_at_entry": rm.get("er"),
            "atr_pct_at_entry": rm.get("atr_pct"),
            "exit_reason": sig.get("exit_reason"),
            "mfe_r": sig.get("mfe_r"),
            "mae_r": sig.get("mae_r"),
        }
        matched: list[str] = []
        # 1. volatility / spread anomaly: the candles that hit the stop were far wider than what the stop was sized for
        near = a["h"][max(e, x - 2) : x + 1] - a["l"][max(e, x - 2) : x + 1]
        max_rng = float(np.max(near)) if len(near) else 0.0
        med_pre = float(np.median(pre_rng)) if len(pre_rng) else 0.0
        med_trade = float(np.median(trade_rng)) if len(trade_rng) else 0.0
        evidence["stop_zone_range_atr"] = round(max_rng / atr, 3) if atr > 0 else None
        evidence["trade_vs_pre_range"] = round(med_trade / med_pre, 3) if med_pre > 0 else None
        if atr > 0 and (max_rng >= 2.5 * atr or (med_pre > 0 and med_trade >= 1.8 * med_pre)):
            matched.append("VOLATILITY_SPREAD_ANOMALY")
        # 2. wick liquidity sweep: the stop bar pierced the stop with a wick and closed back on the trade's side
        xb_close, xb_low, xb_high = float(a["c"][x]), float(a["l"][x]), float(a["h"][x])
        pierced = (d == 1 and xb_low <= sl) or (d == -1 and xb_high >= sl)
        adverse_wick = (min(a["o"][x], xb_close) - xb_low) if d == 1 else (xb_high - max(a["o"][x], xb_close))
        evidence["stop_bar_closed_back_inside"] = bool(pierced and d * (xb_close - sl) > 0)
        evidence["stop_bar_adverse_wick_atr"] = round(float(adverse_wick) / atr, 3) if atr > 0 else None
        if pierced and d * (xb_close - sl) > 0 and atr > 0 and adverse_wick >= 0.25 * atr:
            matched.append("WICK_LIQUIDITY_SWEEP")
        # 3. counter-impulse shock: one opposing displacement candle
        opp_body = np.maximum(0.0, -d * (tr_c - tr_o))
        big = float(np.max(opp_body)) if len(opp_body) else 0.0
        evidence["max_opposing_body_atr"] = round(big / atr, 3) if atr > 0 else None
        if atr > 0 and big >= 1.2 * atr and big >= 0.6 * risk:
            matched.append("COUNTER_IMPULSE_SHOCK")
        # 4. premature entry: after the stop, price went the signal's way by >= 1R within POST_BARS
        if post_n >= 1:
            ph, pl = a["h"][x + 1 : x + 1 + post_n], a["l"][x + 1 : x + 1 + post_n]
            fav = float(np.max(ph) - entry) if d == 1 else float(entry - np.min(pl))
            evidence["post_exit_favorable_r"] = round(fav / risk, 3)
            if fav >= 1.0 * risk:
                matched.append("PREMATURE_ENTRY_TIMING")
        # 5. fake breakout in chop: breakout / momentum engine fired inside a compressed, inefficient range
        if engine in ("MICRO_BREAKOUT", "MOMENTUM_IMPULSE") and (float(rm.get("er") or 0) < 0.25 or regime == "RANGE_CHOP"):
            matched.append("FAKE_BREAKOUT_CHOP")
        order = (
            "VOLATILITY_SPREAD_ANOMALY", "WICK_LIQUIDITY_SWEEP", "COUNTER_IMPULSE_SHOCK", "PREMATURE_ENTRY_TIMING",
            "FAKE_BREAKOUT_CHOP",
        )
        primary = next((c for c in order if c in matched), "NORMAL_STRUCTURE_LOSS")
        final = post_n >= POST_BARS
        analysis_ts = int(a["t"][min(n - 1, x + post_n)]) + int(a["t"][1] - a["t"][0] if n > 1 else 0)
        return {
            "signal_id": str(sig.get("id") or f"{sig.get('symbol')}|{sig.get('timeframe')}|{sig.get('bar_ts')}|{d}"),
            "symbol": sig.get("symbol"),
            "timeframe": sig.get("timeframe"),
            "bar_ts": int(sig.get("bar_ts") or 0),
            "entry_ts": int(sig.get("entry_ts") or 0),
            "resolved_ts": rts,
            "analysis_ts": analysis_ts,
            "direction": "BUY" if d == 1 else "SELL",
            "specialist": sig.get("specialist"),
            "sub_engine": engine,
            "regime_at_entry": regime,
            "phase_at_entry": phase,
            "realized_r": float(sig.get("realized_r") or 0.0),
            "root_cause": primary,
            "root_cause_tr": ROOT_CAUSES_TR[primary],
            "all_matched": matched,
            "stage": "FINAL" if final else "PROVISIONAL",
            "evidence": evidence,
        }

    @staticmethod
    def remediations(pm: dict[str, Any]) -> list[dict[str, Any]]:
        """Ordered (primary, alternative) mutations for the failing cell. Empty for NORMAL_STRUCTURE_LOSS."""
        cause, eng, reg = pm["root_cause"], pm["sub_engine"], pm["regime_at_entry"]

        def shift(to: str, extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
            if to == eng:
                to = "MEAN_REVERSION_PULLBACK" if eng != "MEAN_REVERSION_PULLBACK" else "LIQUIDITY_SWEEP_REVERSAL"
            return {"kind": "WEIGHT_ROTATION", "regime": reg, "from": eng, "to": to, "step": WEIGHT_STEP, **(extra or {})}

        def cell(**kw: Any) -> dict[str, Any]:
            return {"kind": "CELL_PARAM", "regime": reg, "engine": eng, "set": kw}

        table: dict[str, list[dict[str, Any]]] = {
            "WICK_LIQUIDITY_SWEEP": [cell(sl_buffer_atr=0.20), shift("LIQUIDITY_SWEEP_REVERSAL")],
            "FAKE_BREAKOUT_CHOP": [shift("LIQUIDITY_SWEEP_REVERSAL"), cell(entry_mode="WICK_RETEST", retest_frac=0.35)],
            "COUNTER_IMPULSE_SHOCK": [cell(entry_mode="BODY_CLOSE_CONFIRM"), shift("MEAN_REVERSION_PULLBACK")],
            "PREMATURE_ENTRY_TIMING": [
                cell(entry_mode="WICK_RETEST", retest_frac=0.30),
                cell(entry_mode="WICK_RETEST", retest_frac=0.50),
            ],
            "VOLATILITY_SPREAD_ANOMALY": [cell(sl_buffer_atr=0.30), cell(entry_mode="BODY_CLOSE_CONFIRM")],
        }
        return copy.deepcopy(table.get(cause, []))


def apply_mutation(policy: dict[str, Any], mut: dict[str, Any]) -> dict[str, Any]:
    p = copy.deepcopy(policy)
    row = p[mut["regime"]]
    if mut["kind"] == "WEIGHT_ROTATION":
        step = float(mut.get("step", WEIGHT_STEP))
        give = min(step, max(0.0, float(row[mut["from"]]["w"]) - WEIGHT_FLOOR))
        row[mut["from"]]["w"] = float(row[mut["from"]]["w"]) - give
        row[mut["to"]]["w"] = float(row[mut["to"]]["w"]) + give
        _normalize(row)
    else:
        row[mut["engine"]].update(mut["set"])
    return p


def describe_mutation_tr(mut: dict[str, Any]) -> str:
    reg = REGIME_TR.get(mut["regime"], mut["regime"])
    if mut["kind"] == "WEIGHT_ROTATION":
        return (
            f"{reg} rejiminde ağırlık {SUB_ENGINE_TR[mut['from']]} → {SUB_ENGINE_TR[mut['to']]} kaydırıldı "
            f"(−{mut.get('step', WEIGHT_STEP):.2f}); düşük ağırlıklı motor susturulmaz, gövde kapanışı onayıyla girer"
        )
    s = mut["set"]
    parts = []
    if "entry_mode" in s:
        mode = ENTRY_MODE_TR.get(s["entry_mode"], s["entry_mode"])
        parts.append(mode + (f" (%{round(100 * float(s.get('retest_frac') or 0))} risk derinliği)" if s.get("retest_frac") else ""))
    if "sl_buffer_atr" in s:
        parts.append(f"stop tamponu +{float(s['sl_buffer_atr']):.2f} ATR")
    return f"{reg} · {SUB_ENGINE_TR[mut['engine']]}: " + ", ".join(parts)


# ----------------------------------------------------------------------------------------------------------------
# Blind shadow validator
# ----------------------------------------------------------------------------------------------------------------
class BlindShadowValidator:
    @staticmethod
    def holdout(
        signals: Sequence[dict[str, Any]],
        exclude_ids: set[str],
        deriv_window: tuple[int, int],
    ) -> list[dict[str, Any]]:
        lo, hi = deriv_window
        out = []
        for s in signals:
            if s.get("outcome") not in ("TP_HIT", "SL_HIT") or not s.get("resolved_ts"):
                continue
            if str(s.get("id")) in exclude_ids:
                continue
            if int(s["entry_ts"]) <= hi and int(s["resolved_ts"]) >= lo:  # overlaps the failure being learned from
                continue
            out.append(s)
        return out[-HOLDOUT_MAX:]

    @staticmethod
    def evaluate(
        holdout: Sequence[dict[str, Any]],
        a: dict[str, np.ndarray],
        idx_of: dict[int, int],
        base_policy: dict[str, Any],
        cand_policy: dict[str, Any],
    ) -> dict[str, Any]:
        base_rows, cand_rows = [], []
        for s in holdout:
            ts = int(s["entry_ts"])
            e = idx_of.get(ts)
            if e is None:
                continue
            reg, _, _ = classify_regime(a, e)
            eng = sub_engine_for(str(s.get("specialist") or ""))
            b = replay_signal(s, a, idx_of, base_policy[reg][eng])
            c = replay_signal(s, a, idx_of, cand_policy[reg][eng])
            if b is None or c is None:
                continue
            base_rows.append(b)
            cand_rows.append(c)
        bs, cs = replay_stats(base_rows), replay_stats(cand_rows)
        reasons = []
        if bs["count"] < HOLDOUT_MIN:
            reasons.append(f"kör test örneklemi yetersiz ({bs['count']} < {HOLDOUT_MIN})")
        if cs["count"] < bs["count"]:
            reasons.append("sinyal sayısı düştü")
        if (bs["buys"] > 0 and cs["buys"] == 0) or (bs["sells"] > 0 and cs["sells"] == 0):
            reasons.append("AL/SAT kapsaması kayboldu")
        need = max(MIN_GAIN_R, MIN_GAIN_PER_SIGNAL * bs["count"])
        if not cs["net_r"] >= bs["net_r"] + need:
            reasons.append(f"net R yeterince iyileşmedi ({cs['net_r']} < {bs['net_r']} + {need:.2f})")
        if cs["profit_factor"] < bs["profit_factor"]:
            reasons.append("kâr faktörü düştü")
        if cs["win_rate_pct"] < bs["win_rate_pct"] - WR_TOLERANCE_PP:
            reasons.append(f"isabet {WR_TOLERANCE_PP:.0f} puandan fazla düştü")
        return {
            "passed": not reasons,
            "reasons_tr": reasons or ["kör test geçildi"],
            "baseline": bs,
            "candidate": cs,
            "holdout_from_ts": int(holdout[0]["entry_ts"]) if holdout else None,
            "holdout_to_ts": int(holdout[-1]["entry_ts"]) if holdout else None,
        }


# ----------------------------------------------------------------------------------------------------------------
# Persistent store
# ----------------------------------------------------------------------------------------------------------------
DDL = """
CREATE TABLE IF NOT EXISTS sh_brain_state (
    brain_key TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    state_json TEXT NOT NULL,
    updated_ts INTEGER NOT NULL,
    PRIMARY KEY (brain_key, timeframe)
);
CREATE TABLE IF NOT EXISTS sh_brain_meta (
    brain_key TEXT PRIMARY KEY,
    meta_json TEXT NOT NULL,
    updated_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sh_checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    brain_key TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    phase TEXT NOT NULL,
    version INTEGER NOT NULL,
    policy_json TEXT NOT NULL,
    delta_json TEXT NOT NULL,
    validation_json TEXT NOT NULL,
    created_ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_sh_ckpt ON sh_checkpoints (brain_key, timeframe, phase, id);
CREATE TABLE IF NOT EXISTS sh_postmortems (
    signal_id TEXT PRIMARY KEY,
    brain_key TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    stage TEXT NOT NULL,
    root_cause TEXT NOT NULL,
    pm_json TEXT NOT NULL,
    fix_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    updated_ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_sh_pm ON sh_postmortems (brain_key, timeframe, updated_ts);
"""


class ParityBrainStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._ready_for: Optional[str] = None

    def path(self) -> Path:
        if self._db_path is not None:
            return Path(self._db_path)
        from app.nova.config_state import nova_db_path

        return nova_db_path()

    def _conn(self) -> sqlite3.Connection:
        p = self.path()
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(p), timeout=15.0)
        conn.row_factory = sqlite3.Row
        if self._ready_for != str(p):
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(DDL)
            conn.commit()
            self._ready_for = str(p)
        return conn

    # ---- state
    def load(self, brain_key: str, tf: str) -> dict[str, Any]:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT state_json FROM sh_brain_state WHERE brain_key=? AND timeframe=?", (brain_key, tf)).fetchone()
        if r is None:
            return default_tf_state()
        st = json.loads(r["state_json"])
        base = default_tf_state()
        base.update(st)
        return base

    def save(self, brain_key: str, tf: str, state: dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO sh_brain_state (brain_key, timeframe, state_json, updated_ts) VALUES (?,?,?,?) "
                "ON CONFLICT(brain_key, timeframe) DO UPDATE SET state_json=excluded.state_json, updated_ts=excluded.updated_ts",
                (brain_key, tf, json.dumps(state, ensure_ascii=False), int(time.time())),
            )

    def all_states(self) -> list[tuple[str, str, dict[str, Any], int]]:
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT brain_key, timeframe, state_json, updated_ts FROM sh_brain_state").fetchall()
        return [(r["brain_key"], r["timeframe"], json.loads(r["state_json"]), int(r["updated_ts"])) for r in rows]

    def save_meta(self, brain_key: str, meta: dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO sh_brain_meta (brain_key, meta_json, updated_ts) VALUES (?,?,?) "
                "ON CONFLICT(brain_key) DO UPDATE SET meta_json=excluded.meta_json, updated_ts=excluded.updated_ts",
                (brain_key, json.dumps(meta, ensure_ascii=False), int(time.time())),
            )

    def load_meta(self, brain_key: str) -> dict[str, Any]:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT meta_json FROM sh_brain_meta WHERE brain_key=?", (brain_key,)).fetchone()
        return json.loads(r["meta_json"]) if r else {}

    # ---- checkpoints
    def checkpoint(self, brain_key: str, tf: str, state: dict[str, Any], delta: dict[str, Any], validation: dict[str, Any]) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO sh_checkpoints (brain_key, timeframe, phase, version, policy_json, delta_json, validation_json, created_ts) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    brain_key, tf, str(state.get("phase") or "NORMAL"), int(state.get("version") or 0),
                    json.dumps(state["policy"]), json.dumps(delta, ensure_ascii=False), json.dumps(validation, ensure_ascii=False),
                    int(time.time()),
                ),
            )
            return int(cur.lastrowid or 0)

    def last_verified(self, brain_key: str, tf: str, phase: Optional[str] = None) -> Optional[dict[str, Any]]:
        q = "SELECT * FROM sh_checkpoints WHERE brain_key=? AND timeframe=?"
        args: list[Any] = [brain_key, tf]
        if phase:
            q += " AND phase=?"
            args.append(phase)
        with self._lock, self._conn() as c:
            r = c.execute(q + " ORDER BY id DESC LIMIT 1", args).fetchone()
        if r is None:
            return None
        return {"id": int(r["id"]), "phase": r["phase"], "version": int(r["version"]), "policy": json.loads(r["policy_json"]),
                "delta": json.loads(r["delta_json"]), "created_ts": int(r["created_ts"])}

    def timeline(self, brain_key: str, tf: str) -> list[tuple[int, dict[str, Any]]]:
        """Verified policies by activation time; live signals use the one active when their bar closed."""
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT created_ts, policy_json FROM sh_checkpoints WHERE brain_key=? AND timeframe=? ORDER BY id",
                             (brain_key, tf)).fetchall()
        return [(int(r["created_ts"]), json.loads(r["policy_json"])) for r in rows]

    def checkpoint_count(self, brain_key: str, tf: str) -> int:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT COUNT(*) AS n FROM sh_checkpoints WHERE brain_key=? AND timeframe=?", (brain_key, tf)).fetchone()
        return int(r["n"])

    # ---- post-mortems
    def pm_get(self, signal_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT * FROM sh_postmortems WHERE signal_id=?", (signal_id,)).fetchone()
        if r is None:
            return None
        return {"stage": r["stage"], "status": r["status"], "pm": json.loads(r["pm_json"]), "fix": json.loads(r["fix_json"])}

    def pm_put(self, brain_key: str, pm: dict[str, Any], fix: dict[str, Any], status: str) -> None:
        now = int(time.time())
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO sh_postmortems (signal_id, brain_key, symbol, timeframe, stage, root_cause, pm_json, fix_json, status, created_ts, updated_ts) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(signal_id) DO UPDATE SET stage=excluded.stage, root_cause=excluded.root_cause, "
                "pm_json=excluded.pm_json, fix_json=excluded.fix_json, status=excluded.status, updated_ts=excluded.updated_ts",
                (pm["signal_id"], brain_key, str(pm.get("symbol")), str(pm.get("timeframe")), pm["stage"], pm["root_cause"],
                 json.dumps(pm, ensure_ascii=False), json.dumps(fix, ensure_ascii=False), status, now, now),
            )
            c.execute(
                "DELETE FROM sh_postmortems WHERE signal_id IN (SELECT signal_id FROM sh_postmortems ORDER BY updated_ts DESC LIMIT -1 OFFSET ?)",
                (MAX_EVENTS_KEPT,),
            )

    def derivation_ids(self, brain_key: str, tf: str) -> set[str]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT signal_id FROM sh_postmortems WHERE brain_key=? AND timeframe=? AND stage='FINAL'", (brain_key, tf)
            ).fetchall()
        return {str(r["signal_id"]) for r in rows}

    def recent_pms(self, limit: int = 20, brain_key: Optional[str] = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM sh_postmortems"
        args: list[Any] = []
        if brain_key:
            q += " WHERE brain_key=?"
            args.append(brain_key)
        with self._lock, self._conn() as c:
            rows = c.execute(q + " ORDER BY updated_ts DESC LIMIT ?", (*args, int(limit))).fetchall()
        out = []
        for r in rows:
            pm, fix = json.loads(r["pm_json"]), json.loads(r["fix_json"])
            out.append({"brain_key": r["brain_key"], "status": r["status"], "stage": r["stage"], **{k: pm.get(k) for k in (
                "signal_id", "symbol", "timeframe", "direction", "bar_ts", "resolved_ts", "sub_engine", "regime_at_entry",
                "root_cause", "root_cause_tr", "all_matched", "realized_r")}, "fix": fix, "updated_ts": int(r["updated_ts"])})
        return out

    def cause_counts(self, brain_key: str) -> dict[str, int]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT root_cause, COUNT(*) AS n FROM sh_postmortems WHERE brain_key=? AND stage='FINAL' GROUP BY root_cause",
                (brain_key,),
            ).fetchall()
        return {str(r["root_cause"]): int(r["n"]) for r in rows}


# ----------------------------------------------------------------------------------------------------------------
# Dynamic ensemble router (per series observation = the self-healing loop)
# ----------------------------------------------------------------------------------------------------------------
class DynamicEnsembleRouter:
    def __init__(self, store: Optional[ParityBrainStore] = None) -> None:
        self.store = store or ParityBrainStore()
        self._series_locks: dict[tuple[str, str], threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock_for(self, key: tuple[str, str]) -> threading.Lock:
        with self._guard:
            return self._series_locks.setdefault(key, threading.Lock())

    # ---- read side: annotate signals with the active ensemble plan (never removes or delays a signal)
    def entry_plan(self, state: dict[str, Any], sig: dict[str, Any], regime: str) -> dict[str, Any]:
        eng = sub_engine_for(str(sig.get("specialist") or ""))
        cell = state["policy"][regime][eng]
        mode, frac = effective_entry(cell)
        d = _signal_side(sig)
        entry, sl = float(sig["entry_price"]), float(sig["sl_price"])
        risk = abs(entry - sl)
        atr = float(sig.get("structural_atr_px") or 0.0)
        plan: dict[str, Any] = {
            "sub_engine": eng,
            "sub_engine_tr": SUB_ENGINE_TR[eng],
            "regime": regime,
            "weight": round(float(cell["w"]), 4),
            "entry_mode": mode,
            "entry_mode_tr": ENTRY_MODE_TR[mode],
            "wait_bars": WAIT_BARS if mode != "MARKET" else 0,
            "fallback_tr": "Plan dolmazsa bekleme sonunda piyasa girişi (sinyal iptal edilmez)" if mode != "MARKET" else "",
            "sl_price_plan": round(sl - d * float(cell.get("sl_buffer_atr") or 0.0) * atr, 6),
        }
        if mode == "WICK_RETEST" and frac > 0:
            plan["limit_price"] = round(entry - d * frac * risk, 6)
        return plan

    # ---- write side
    def observe_series_sync(
        self,
        symbol: str,
        asset_class: str,
        tf: str,
        bars: Sequence[dict[str, Any]],
        signals: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        bk = brain_key_for(symbol, asset_class)
        lock = self._lock_for((bk, tf))  # one writer per brain row: cluster members never lose each other's updates
        if not lock.acquire(timeout=60.0):
            return {"status": "busy"}
        try:
            return self._observe(bk, symbol, tf, bars, signals)
        finally:
            lock.release()

    def _observe(self, bk: str, symbol: str, tf: str, bars: Sequence[dict[str, Any]], signals: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if len(bars) < 60:
            return {"status": "too_few_bars"}
        a = _arrays(bars)
        idx_of = {int(t): i for i, t in enumerate(a["t"])}
        st = self.store.load(bk, tf)
        events: list[str] = []

        # regime / phase on the latest closed candle (per member), with checkpoint recovery on ERRATIC -> NORMAL
        regime, sym_phase, rm = classify_regime(a, len(a["c"]))
        series = st.setdefault("series", {})
        series[symbol] = {"regime": regime, "phase": sym_phase, "metrics": rm, "last_bar_ts": int(a["t"][-1])}
        phases = [v.get("phase") for v in series.values()]
        phase = "ERRATIC" if phases.count("ERRATIC") * 2 >= len(phases) and phases.count("ERRATIC") > 0 else "NORMAL"
        prev_phase = st.get("phase") or "NORMAL"
        if prev_phase == "ERRATIC" and phase == "NORMAL":
            ck = self.store.last_verified(bk, tf, phase="NORMAL")
            if ck is not None:
                for r in ("TREND", "RANGE_CHOP"):
                    st["policy"][r] = ck["policy"][r]  # resume normal structure from the last verified checkpoint
                events.append(f"ERRATIC→NORMAL: checkpoint #{ck['id']} yüklendi, yüksek oynaklık deltaları korundu")
            st["recovered_from_checkpoint"] = {"id": ck["id"] if ck else None, "ts": int(time.time())}
        st.update({"regime": regime, "phase": phase, "regime_metrics": rm, "last_observed_bar_ts": int(a["t"][-1])})

        # instant post-mortems for failed signals (most recent backlog only on first sight)
        failures = [s for s in signals if InstantPostMortemAnalyzer.is_failure(s)]
        learn_from = st.setdefault("learn_from_ts", {})
        if symbol not in learn_from:  # first sight: learn only from the most recent failures, then everything new
            back = failures[-MAX_BACKLOG_PER_SERIES:]
            learn_from[symbol] = int(back[0]["resolved_ts"]) if back else int(a["t"][-1])
        known_final = self.store.derivation_ids(bk, tf)
        todo = [
            s for s in failures
            if str(s.get("id")) not in known_final and int(s["resolved_ts"]) >= int(learn_from[symbol])
        ][-MAX_BACKLOG_PER_SERIES:]
        for s in todo:
            sid = str(s.get("id"))
            prev = self.store.pm_get(sid)
            pm = InstantPostMortemAnalyzer.analyze(s, a, idx_of)
            if pm is None:
                continue
            if pm["stage"] != "FINAL":
                if prev is None:
                    self.store.pm_put(bk, pm, {"status_tr": "Kesin analiz için çıkış sonrası mumlar bekleniyor"}, "PROVISIONAL")
                    st["last_postmortem"] = _pm_brief(pm)
                    events.append(f"anlık analiz: {pm['root_cause']}")
                continue
            st["counters"]["analyzed"] += 1
            st["last_postmortem"] = _pm_brief(pm)
            muts = InstantPostMortemAnalyzer.remediations(pm)
            if not muts:
                st["counters"]["no_fix"] += 1
                self.store.pm_put(bk, pm, {"status_tr": "Kök neden belirsiz: değişiklik önerilmedi"}, "NO_FIX")
                continue
            exclude = known_final | {sid}
            hold = BlindShadowValidator.holdout(signals, exclude, (int(pm["entry_ts"]), int(pm["analysis_ts"])))
            tried = []
            promoted = None
            for k, mut in enumerate(muts):
                cand = apply_mutation(st["policy"], mut)
                if cand == st["policy"]:
                    tried.append({"rule": "PRIMARY" if k == 0 else "ALTERNATIVE", "mutation": mut, "result": {"passed": False, "reasons_tr": ["etkisiz değişiklik (zaten uygulanmış)"]}})
                    continue
                res = BlindShadowValidator.evaluate(hold, a, idx_of, st["policy"], cand)
                tried.append({"rule": "PRIMARY" if k == 0 else "ALTERNATIVE", "mutation": mut, "description_tr": describe_mutation_tr(mut), "result": res})
                if res["passed"]:
                    promoted = (mut, cand, res, k)
                    break
            if promoted is not None:
                mut, cand, res, k = promoted
                st["policy"] = cand
                st["version"] = int(st.get("version") or 0) + 1
                st["counters"]["promoted"] += 1
                delta = {"mutation": mut, "description_tr": describe_mutation_tr(mut), "signal_id": sid, "root_cause": pm["root_cause"]}
                ck_id = self.store.checkpoint(bk, tf, st, delta, res)
                fix = {"status": "PROMOTED", "rule": "PRIMARY" if k == 0 else "ALTERNATIVE", "description_tr": describe_mutation_tr(mut),
                       "checkpoint_id": ck_id, "validation": res, "tried": tried}
                st["last_fix"] = {"description_tr": describe_mutation_tr(mut), "rule": fix["rule"], "checkpoint_id": ck_id,
                                  "root_cause": pm["root_cause"], "ts": int(time.time()), "symbol": symbol}
                st["last_validation"] = {"passed": True, **_val_brief(res)}
                events.append(f"terfi: {describe_mutation_tr(mut)}")
                self.store.pm_put(bk, pm, fix, "PROMOTED")
            else:
                st["counters"]["rejected"] += 1
                last_res = tried[-1]["result"] if tried else {}
                st["last_validation"] = {"passed": False, "reasons_tr": last_res.get("reasons_tr"), **_val_brief(last_res)}
                self.store.pm_put(bk, pm, {"status": "REJECTED", "tried": tried}, "REJECTED")
                events.append("kör testte reddedildi")
            known_final.add(sid)
        self.store.save(bk, tf, st)
        return {"status": "ok", "brain_key": bk, "regime": regime, "phase": phase, "events": events}

    def update_anatomy_sync(self, symbol: str, asset_class: str, tf: str, bars: Sequence[dict[str, Any]], min_interval_sec: int = 900) -> None:
        bk = brain_key_for(symbol, asset_class)
        meta = self.store.load_meta(bk)
        key = f"{symbol}|{tf}"
        an = meta.setdefault("anatomy", {})
        if key in an and int(time.time()) - int(an[key].get("computed_ts", 0)) < min_interval_sec:
            return
        prof = compute_candle_anatomy(bars)
        prof["computed_ts"] = int(time.time())
        an[key] = prof
        self.store.save_meta(bk, meta)

    # ---- telemetry
    def snapshot(self, brain_key: Optional[str] = None, tf: Optional[str] = None) -> dict[str, Any]:
        brains: dict[str, dict[str, Any]] = {}
        for bk, t, st, upd in self.store.all_states():
            if brain_key and bk != brain_key:
                continue
            if tf and t != tf:
                continue
            b = brains.setdefault(bk, {"brain_key": bk, "label_tr": BRAIN_LABEL_TR.get(bk, f"{bk.split(':')[-1]} izole beyni"),
                                       "members": list(CRYPTO_CLUSTERS.get(bk, (bk,) if not bk.startswith("PARITY:") else (bk[7:],))),
                                       "timeframes": {}})
            reg = st.get("regime") or "RANGE_CHOP"
            b["timeframes"][t] = {
                "regime": st.get("regime"),
                "regime_tr": REGIME_TR.get(str(st.get("regime")), "—"),
                "phase": st.get("phase"),
                "phase_tr": PHASE_TR.get(str(st.get("phase")), "—"),
                "regime_metrics": st.get("regime_metrics"),
                "series": st.get("series") or {},
                "active_weights": {e: st["policy"][reg][e]["w"] for e in SUB_ENGINES},
                "active_entry_modes": {e: effective_entry(st["policy"][reg][e])[0] for e in SUB_ENGINES},
                "policy": st["policy"],
                "counters": st.get("counters"),
                "last_postmortem": st.get("last_postmortem"),
                "last_fix": st.get("last_fix"),
                "last_validation": st.get("last_validation"),
                "version": st.get("version"),
                "checkpoints": self.store.checkpoint_count(bk, t),
                "recovered_from_checkpoint": st.get("recovered_from_checkpoint"),
                "last_observed_bar_ts": st.get("last_observed_bar_ts"),
                "updated_ts": upd,
            }
        for bk, b in brains.items():
            meta = self.store.load_meta(bk)
            b["anatomy"] = meta.get("anatomy", {})
            b["root_cause_counts"] = self.store.cause_counts(bk)
        return {
            "version": SELF_HEALING_VERSION,
            "sub_engines": [{"code": e, "label_tr": SUB_ENGINE_TR[e]} for e in SUB_ENGINES],
            "regimes": [{"code": r, "label_tr": REGIME_TR[r]} for r in REGIMES],
            "rules_tr": {
                "never_mute": f"Ağırlık hiçbir zaman sinyali susturmaz; %{round(CONFIRM_BELOW_WEIGHT * 100)} altındaki motor gövde kapanışı onayıyla girer.",
                "independent_tfs": "1dk, 5dk ve 10dk kendi rejimleriyle ayrı çalışır; hiçbir periyot diğerini filtrelemez.",
                "blind_gate": "Değişiklik yalnızca hiç görülmemiş çözülmüş sinyallerde net R artarsa, sinyal sayısı ve AL/SAT kapsaması korunursa terfi eder.",
            },
            "brains": sorted(brains.values(), key=lambda z: z["brain_key"]),
            "recent_postmortems": self.store.recent_pms(20, brain_key),
        }


def _pm_brief(pm: dict[str, Any]) -> dict[str, Any]:
    return {k: pm.get(k) for k in ("signal_id", "symbol", "timeframe", "direction", "bar_ts", "resolved_ts", "sub_engine",
                                    "regime_at_entry", "root_cause", "root_cause_tr", "all_matched", "stage", "realized_r")}


def _val_brief(res: dict[str, Any]) -> dict[str, Any]:
    b, c = res.get("baseline") or {}, res.get("candidate") or {}
    return {"baseline": {k: b.get(k) for k in ("count", "buys", "sells", "win_rate_pct", "net_r", "profit_factor")},
            "candidate": {k: c.get(k) for k in ("count", "buys", "sells", "win_rate_pct", "net_r", "profit_factor")},
            "ts": int(time.time())}


# ----------------------------------------------------------------------------------------------------------------
# Process-wide singleton + async, non-blocking scheduling
# ----------------------------------------------------------------------------------------------------------------
_ROUTER: Optional[DynamicEnsembleRouter] = None
_BG_TASKS: set[asyncio.Task[Any]] = set()
_LAST_SIG: dict[tuple[str, str], tuple[int, int]] = {}


def get_router() -> DynamicEnsembleRouter:
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = DynamicEnsembleRouter()
    return _ROUTER


def schedule_observation(symbol: str, asset_class: str, tf: str, bars: Sequence[dict[str, Any]], signals: Sequence[dict[str, Any]]) -> bool:
    """Fire-and-forget: never awaited by the request path, so a slow analysis can never delay a new signal."""
    if not bars:
        return False
    sig_key = (int(bars[-1]["time"]), sum(1 for s in signals if s.get("resolved_ts")))
    if _LAST_SIG.get((symbol, tf)) == sig_key:
        return False
    _LAST_SIG[(symbol, tf)] = sig_key
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    bars_c, sigs_c = list(bars), [dict(s) for s in signals]

    async def _run() -> None:
        try:
            r = get_router()
            await asyncio.to_thread(r.observe_series_sync, symbol, asset_class, tf, bars_c, sigs_c)
            await asyncio.to_thread(r.update_anatomy_sync, symbol, asset_class, tf, bars_c)
        except Exception as exc:  # telemetry layer: must never break signal serving
            logger.warning("[SELF-HEAL] %s %s: %s", symbol, tf, exc)

    t = loop.create_task(_run())
    _BG_TASKS.add(t)
    t.add_done_callback(_BG_TASKS.discard)
    return True


def series_telemetry_sync(symbol: str, asset_class: str, tf: str) -> dict[str, Any]:
    """Compact per-series block attached to the `/api/nova/signals` payload."""
    r = get_router()
    bk = brain_key_for(symbol, asset_class)
    st = r.store.load(bk, tf)
    ser = (st.get("series") or {}).get(symbol) or {}
    reg = ser.get("regime") or st.get("regime") or "RANGE_CHOP"
    return {
        "brain_key": bk,
        "brain_label_tr": BRAIN_LABEL_TR.get(bk, f"{symbol} izole beyni"),
        "regime": ser.get("regime"),
        "regime_tr": REGIME_TR.get(str(ser.get("regime")), "Ölçülüyor"),
        "regime_metrics": ser.get("metrics"),
        "phase": st.get("phase"),
        "phase_tr": PHASE_TR.get(str(st.get("phase")), "—"),
        "weights": {e: st["policy"][reg][e]["w"] for e in SUB_ENGINES},
        "entry_modes": {e: effective_entry(st["policy"][reg][e])[0] for e in SUB_ENGINES},
        "counters": st.get("counters"),
        "last_postmortem": st.get("last_postmortem"),
        "last_fix": st.get("last_fix"),
        "last_validation": st.get("last_validation"),
        "version": st.get("version"),
    }


def annotate_signals(symbol: str, asset_class: str, tf: str, signals: list[dict[str, Any]], bars: Optional[Sequence[dict[str, Any]]] = None) -> None:
    """Attach the active entry plan to OPEN signals (in place). Resolved history keeps its real NOVA outcome."""
    open_sigs = [s for s in signals if str(s.get("outcome") or "OPEN") == "OPEN"]
    if not open_sigs:
        return
    st = get_router().store.load(brain_key_for(symbol, asset_class), tf)
    regime = ((st.get("series") or {}).get(symbol) or {}).get("regime") or st.get("regime") or "RANGE_CHOP"
    for s in open_sigs:
        try:
            s["self_heal_plan"] = get_router().entry_plan(st, s, regime)
        except (KeyError, TypeError, ValueError):
            continue

