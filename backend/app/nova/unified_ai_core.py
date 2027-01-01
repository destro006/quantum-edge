"""NOVA V11 Unified AI Signal Core: one causal decision path instead of stacked post-hoc layers (lookahead = 0).

For a cell whose registry slot carries `core = {"id": CORE_ID, ...}` the engine hands the whole evaluation to this
module; none of the legacy layers (dynamic brain promoter, DNA regime router, V8 regime priority, V9 macro gate,
self-healing entry resolver, V10 evolution timeline, V10.1 meta gate) run on top of it. At every closed bar `i`:

  (a) Structural trigger. Only structural formations may LEAD a trade: liquidity-sweep reclaim, BOS retest, order
      block / FVG mitigation, session ORB, VWAP pullback / band reversion, squeeze + RVOL impulse, swing S/R bounce.
      Lagging oscillators (CCI, three-bar, Vortex, PSAR, Hull, StochRSI, ...) can never fire alone on 1m-15m.
  (b) Side agreement. Long and short books are scored independently (2-4 specialists per side, chosen on DEV).
      A setup needs `min_agree` members of that side firing inside `agree_window` bars.
  (c) Asset-class microstructure gate on the bar time (UTC): forex liquid sessions (Tokyo only for JPY / AUD) and no
      rollover hour, US indices around the NY cash session, gold London / NY kill zones, crypto RVOL or sweep
      confirmation. Forex fast-timeframe stops get a floor so two-pip noise does not clip them.
  (d) Calibrated P(win). Each member's reliability is a Beta posterior: its DEV hit rate as a shrunk prior (cold
      start works at once) updated online by the resolved shadow outcomes of earlier candidates
      (`resolved_ts <= decision time`). Once enough outcomes exist, the causal logistic meta-labeler
      (`precision_meta_gate`) is blended in with a shrinkage weight. A trade is taken when P >= `p_min`.

One position per side at a time: a new same-side setup is skipped while the previous one is still open.
"""

from __future__ import annotations

from dataclasses import replace as _dc_replace

from dataclasses import asdict
import math
from typing import Any, Optional, Sequence

import numpy as np

CORE_ID = "UNIFIED_AI_CORE_V11"
FAST_TFS = ("1m", "5m", "10m", "15m")
DEFAULT_PRIOR_STRENGTH = 16.0
META_SHRINK_K = 40.0
META_MIN_RESOLVED = 30
AGREE_BONUS_LOGIT = 0.25

# (a) formations allowed to lead a trade
STRUCTURAL_FAMILIES: frozenset[str] = frozenset({
    "BOS_RETEST", "CHOCH_FVG_MITIGATION", "LIQUIDITY_SWEEP_RECLAIM", "LONDON_07UTC_ORB_BREAKOUT",
    "NY_13UTC_ORB_BREAKOUT", "OB_MITIGATION", "SQUEEZE_RVOL_IMPULSE", "SR_SWING_BOUNCE", "VWAP_BAND_REVERSION",
    "SMC_LIQ_SWEEP", "SFP_LIQUIDITY_RAID", "GOLD_STOP_HUNT_WICK", "SESSION_ORB_VWAP_IMPULSE", "MICRO_VWAP_PULLBACK",
    "WAVE_PULLBACK", "HZ1_ANCHORED_LIQUIDITY_SCALP", "HZ2_SESSION_DISPLACEMENT_COIL", "HZ3_STRUCTURAL_BOS_SWING",
    "COMPRESSION_RVOL_IMPULSE", "CRYPTO_SQUEEZE_EXPANSION", "NFI_DIP_ABSORPTION", "MEGALODON",
    # V11.1: price-structure trend / pullback primitives (ATR trail and channel breaks), not oscillators
    "CHANDELIER", "DONCHIAN_N",
    # V11.2: trend-structure pullbacks (cloud / Keltner band / macro-trend RSI reset inside an established trend)
    "ICHIMOKU_P", "KELTNER_P", "MACRO_RSI_PULLBACK",
    # V12: session macro range breakout (London / New York structure break, close-confirmed)
    "SESSION_MACRO_BREAKOUT",
})
# V11.1: structural pullback / wick primitives offered to every asset class on every timeframe
PULLBACK_PRIMITIVES: tuple[str, ...] = (
    "WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "CHANDELIER", "DONCHIAN_N", "GOLD_STOP_HUNT_WICK", "NFI_DIP_ABSORPTION",
    # V11.2: ZSCORE band extremes join as a regime-gated mean-reversion member (leads on 30m+, confirms on 1m-15m)
    "ICHIMOKU_P", "KELTNER_P", "MACRO_RSI_PULLBACK", "ZSCORE",
)
LIMIT_PULLBACK_FRAC = 0.25
# lagging single-indicator triggers: confirmers at most, never a solo trade on the fast timeframes
LOW_GRADE_PREFIXES: tuple[str, ...] = (
    "CCI", "THREE_BAR", "VORTEX", "PSAR", "HULL", "STOCHRSI", "ST_WAVE_FLIP", "FISHER", "ZLSMA", "KAMA", "ALPHATREND",
    "VUMANCHU", "MACD", "NADARAYA", "MFI", "RSI", "EMA_CROSS", "SUPERTREND", "WILLIAMS", "AROON", "TRIX", "DONCHIAN",
)

_INDEX_EQUITY_CORE_FAMILIES: tuple[str, ...] = (
    "NY_13UTC_ORB_BREAKOUT",
    "LONDON_07UTC_ORB_BREAKOUT",
    "SESSION_ORB_VWAP_IMPULSE",
    "SFP_LIQUIDITY_RAID",
    "LIQUIDITY_SWEEP_RECLAIM",
    "VWAP_BAND_REVERSION",
    "MICRO_VWAP_PULLBACK",
    "BOS_RETEST",
    "OB_MITIGATION",
    "SR_SWING_BOUNCE",
    "KELTNER_P",
    "ZSCORE",
    "SQUEEZE_RVOL_IMPULSE",
    "WAVE_PULLBACK",
    "HZ1_ANCHORED_LIQUIDITY_SCALP",
    "HZ2_SESSION_DISPLACEMENT_COIL",
    "HZ3_STRUCTURAL_BOS_SWING",
)

CORE_POOLS: dict[str, tuple[str, ...]] = {
    "FOREX": ("LIQUIDITY_SWEEP_RECLAIM", "SR_SWING_BOUNCE", "VWAP_BAND_REVERSION", "BOS_RETEST", "OB_MITIGATION",
              "CHOCH_FVG_MITIGATION", "LONDON_07UTC_ORB_BREAKOUT", "NY_13UTC_ORB_BREAKOUT", "SMC_LIQ_SWEEP",
              "SFP_LIQUIDITY_RAID", "WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "HZ1_ANCHORED_LIQUIDITY_SCALP",
              "HZ2_SESSION_DISPLACEMENT_COIL", "HZ3_STRUCTURAL_BOS_SWING"),
    "INDICES": _INDEX_EQUITY_CORE_FAMILIES,
    "EQUITIES": _INDEX_EQUITY_CORE_FAMILIES,
    "GOLD": ("GOLD_STOP_HUNT_WICK", "LIQUIDITY_SWEEP_RECLAIM", "LONDON_07UTC_ORB_BREAKOUT", "NY_13UTC_ORB_BREAKOUT",
             "BOS_RETEST", "WAVE_PULLBACK", "SMC_LIQ_SWEEP", "SFP_LIQUIDITY_RAID", "OB_MITIGATION",
             "VWAP_BAND_REVERSION", "SR_SWING_BOUNCE", "HZ1_ANCHORED_LIQUIDITY_SCALP", "HZ3_STRUCTURAL_BOS_SWING"),
    "CRYPTO": ("SQUEEZE_RVOL_IMPULSE", "CRYPTO_SQUEEZE_EXPANSION", "COMPRESSION_RVOL_IMPULSE", "LIQUIDITY_SWEEP_RECLAIM",
               "SMC_LIQ_SWEEP", "BOS_RETEST", "OB_MITIGATION", "MICRO_VWAP_PULLBACK", "WAVE_PULLBACK",
               "NFI_DIP_ABSORPTION", "SFP_LIQUIDITY_RAID", "MEGALODON", "VWAP_BAND_REVERSION", "SR_SWING_BOUNCE",
               "HZ1_ANCHORED_LIQUIDITY_SCALP", "HZ3_STRUCTURAL_BOS_SWING"),
}
CORE_POOLS = {k: tuple(dict.fromkeys(v + PULLBACK_PRIMITIVES)) for k, v in CORE_POOLS.items()}
# V12 GoldDedicatedEngine: per-timeframe XAUUSD pools (never shared with crypto; no tick-volume formation)
GOLD_TF_POOLS: dict[str, tuple[str, ...]] = {
    "1m": ("GOLD_STOP_HUNT_WICK", "LIQUIDITY_SWEEP_RECLAIM", "VWAP_BAND_REVERSION", "SFP_LIQUIDITY_RAID",
           "MICRO_VWAP_PULLBACK", "HZ1_ANCHORED_LIQUIDITY_SCALP"),
    "5m": ("GOLD_STOP_HUNT_WICK", "SMC_LIQ_SWEEP", "LIQUIDITY_SWEEP_RECLAIM", "OB_MITIGATION", "MICRO_VWAP_PULLBACK",
           "SFP_LIQUIDITY_RAID", "VWAP_BAND_REVERSION"),
    "10m": ("SR_SWING_BOUNCE", "LONDON_07UTC_ORB_BREAKOUT", "NY_13UTC_ORB_BREAKOUT", "BOS_RETEST", "GOLD_STOP_HUNT_WICK",
            "LIQUIDITY_SWEEP_RECLAIM", "OB_MITIGATION"),
    "15m": ("NY_13UTC_ORB_BREAKOUT", "LONDON_07UTC_ORB_BREAKOUT", "SESSION_MACRO_BREAKOUT", "MICRO_VWAP_PULLBACK",
            "GOLD_STOP_HUNT_WICK", "ICHIMOKU_P", "BOS_RETEST", "LIQUIDITY_SWEEP_RECLAIM"),
    "30m": ("NY_13UTC_ORB_BREAKOUT", "DONCHIAN_N", "KELTNER_P", "BOS_RETEST", "SR_SWING_BOUNCE", "WAVE_PULLBACK",
            "GOLD_STOP_HUNT_WICK"),
    "1h": ("CHANDELIER", "ICHIMOKU_P", "ALLIGATOR", "NY_13UTC_ORB_BREAKOUT", "BOS_RETEST", "WAVE_PULLBACK",
           "KELTNER_P", "SMC_LIQ_SWEEP"),
    "4h": ("SMC_LIQ_SWEEP", "CHANDELIER", "BOS_RETEST", "WAVE_PULLBACK", "ICHIMOKU_P", "DONCHIAN_N", "KELTNER_P"),
}
# V12.3 GoldPro (XAUUSD only): active London + NY liquidity window on 1m..15m, causal EMA50/EMA200 macro alignment,
# a same-direction cooldown after a losing exit, the GOLD_PRO harvest exit and an intraday max hold
GOLD_PRO_SESSION = (390, 1050)  # 06:30 - 17:30 UTC
GOLD_PRO_SESSION_TFS = frozenset({"1m", "5m", "10m", "15m"})
GOLD_PRO_SESSION_30M = (360, 1140)  # 06:00 - 19:00 UTC: 30m keeps the whole London + New York day
GOLD_PRO_SWEEP_SIGMA = 2.2
GOLD_PRO_SWEEP_CLV_BUY, GOLD_PRO_SWEEP_CLV_SELL = 0.72, 0.28
# climax / exhaustion chase guard: a breakout / momentum trigger on a shock bar (range > 2.2 ATR in the trade
# direction) never chases at market or late confirmation at the extreme; it needs a 0.25 R pullback limit or skips
CLIMAX_RANGE_ATR = 2.2
CLIMAX_PULLBACK_FRAC = 0.25
GOLD_PRO_SL_COOLDOWN = {"1m": 6, "5m": 6, "10m": 3, "15m": 3, "30m": 2, "1h": 2, "4h": 2}
GOLD_PRO_SL_ATR = 1.55
GOLD_PRO_POOL: tuple[tuple[str, str], ...] = (
    ("SESSION_MACRO_BREAKOUT", "st_wave"), ("GOLD_STOP_HUNT_WICK", "st_wave"), ("SMC_LIQ_SWEEP", "st_wave"),
    ("MICRO_VWAP_PULLBACK", "st_wave"), ("ALPHATREND", "ema200"), ("LIQUIDITY_SWEEP_RECLAIM", "st_wave"),
    ("NY_13UTC_ORB_BREAKOUT", "st_wave"), ("LONDON_07UTC_ORB_BREAKOUT", "st_wave"), ("CHANDELIER", "st_wave"),
    ("ICHIMOKU_P", "st_wave"),
)


def gold_pro_macro_ok(x: dict[str, np.ndarray], i: int, d: int) -> bool:
    """Causal EMA50 / EMA200 trend alignment at the close of bar i (never a counter-macro knife catch)."""
    c, e50, e200 = float(x["c"][i]), float(x["ema50"][i]), float(x["ema200"][i])
    if not (np.isfinite(e50) and np.isfinite(e200)):
        return False
    return (c > e200 and e50 >= e200 * 0.9995) if d == 1 else (c < e200 and e50 <= e200 * 1.0005)


def gold_pro_session_ok(tf: str, bar_ts: int) -> bool:
    m = (int(bar_ts) % 86400) // 60
    if tf == "30m":
        return GOLD_PRO_SESSION_30M[0] <= m <= GOLD_PRO_SESSION_30M[1]
    if tf not in GOLD_PRO_SESSION_TFS:
        return True
    return GOLD_PRO_SESSION[0] <= m <= GOLD_PRO_SESSION[1]


_GOLD_PRO_CTX_CACHE: dict[int, dict[str, Any]] = {}


def gold_pro_context(x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Causal UTC-session VWAP (equal weight: the gold feed carries no real volume) with its running sigma of the
    typical price, and the previous UTC day's high / low. Every value at bar i reads bars <= i only."""
    t, h, lo, c = x["t"], x["h"], x["lo"], x["c"]
    cached = _GOLD_PRO_CTX_CACHE.get(id(t))
    if cached is not None and cached["_t"] is t:
        return cached
    n = len(c)
    tp = (h + lo + c) / 3.0
    vwap = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    pdh = np.full(n, np.nan)
    pdl = np.full(n, np.nan)
    day_prev = None
    s1 = s2 = 0.0
    k = 0
    cur_hi, cur_lo = -np.inf, np.inf
    prev_hi = prev_lo = np.nan
    for i in range(n):
        day = int(t[i]) // 86400
        if day != day_prev:
            if day_prev is not None:
                prev_hi, prev_lo = cur_hi, cur_lo
            s1 = s2 = 0.0
            k = 0
            cur_hi, cur_lo = -np.inf, np.inf
            day_prev = day
        k += 1
        s1 += float(tp[i])
        s2 += float(tp[i]) ** 2
        mu = s1 / k
        vwap[i] = mu
        sd[i] = math.sqrt(max(s2 / k - mu * mu, 0.0)) if k >= 3 else np.nan
        cur_hi, cur_lo = max(cur_hi, float(h[i])), min(cur_lo, float(lo[i]))
        pdh[i], pdl[i] = prev_hi, prev_lo
    ctx = {"vwap": vwap, "sd": sd, "pdh": pdh, "pdl": pdl, "_t": t}
    if len(_GOLD_PRO_CTX_CACHE) > 32:
        _GOLD_PRO_CTX_CACHE.clear()
    _GOLD_PRO_CTX_CACHE[id(t)] = ctx
    return ctx


def gold_pro_sweep_reversal_ok(x: dict[str, np.ndarray], i: int, d: int) -> bool:
    """A counter-macro reversal is allowed only as a sweep-reclaim at an extreme: the bar raids VWAP -/+ 2.2 sigma or
    the previous day's low / high and closes back with a strong rejection (CLV >= 0.72 long, <= 0.28 short)."""
    ctx = gold_pro_context(x)
    h, lo, c = float(x["h"][i]), float(x["lo"][i]), float(x["c"][i])
    rng = h - lo
    if not rng > 0:
        return False
    clv = (c - lo) / rng
    vw, sd, pdh, pdl = (float(ctx[k][i]) for k in ("vwap", "sd", "pdh", "pdl"))
    if d == 1:
        extreme = (math.isfinite(sd) and lo <= vw - GOLD_PRO_SWEEP_SIGMA * sd) or (math.isfinite(pdl) and lo < pdl)
        return bool(extreme and clv >= GOLD_PRO_SWEEP_CLV_BUY)
    extreme = (math.isfinite(sd) and h >= vw + GOLD_PRO_SWEEP_SIGMA * sd) or (math.isfinite(pdh) and h > pdh)
    return bool(extreme and clv <= GOLD_PRO_SWEEP_CLV_SELL)


def is_climax_chase(x: dict[str, np.ndarray], i: int, d: int, family: str) -> bool:
    """Breakout / momentum trigger on an exhausted shock bar moving in the trade direction (causal: bar i only)."""
    from app.nova.simulator import MEAN_REV_FAMILIES

    f = str(family or "").upper()
    if f in SWEEP_FAMILIES or f in MEAN_REV_FAMILIES:
        return False
    a = float(x["atr"][i])
    if not (math.isfinite(a) and a > 0):
        return False
    rng = float(x["h"][i]) - float(x["lo"][i])
    body = float(x["c"][i]) - float(x["o"][i])
    return rng > CLIMAX_RANGE_ATR * a and body * d > 0


GOLD_1M_WINDOWS: tuple[tuple[int, int, str], ...] = ((420, 630, "Londra Kill Zone"), (750, 990, "New York Kill Zone"))
SWEEP_FAMILIES = frozenset({"LIQUIDITY_SWEEP_RECLAIM", "SMC_LIQ_SWEEP", "SFP_LIQUIDITY_RAID", "GOLD_STOP_HUNT_WICK"})
FX_FAST_SL_FLOOR = 1.35

ASSET_CLASS_TR = {"FOREX": "Forex", "INDICES": "ABD Endeksleri", "GOLD": "Değerli Metal", "CRYPTO": "Kripto"}


def is_low_grade(family: str) -> bool:
    f = str(family or "").upper()
    return f not in STRUCTURAL_FAMILIES and f.startswith(LOW_GRADE_PREFIXES)


def can_lead(family: str, tf: str) -> bool:
    """(a) on 1m-15m only structural formations may open a trade; slower timeframes accept any non-lagging trigger."""
    f = str(family or "").upper()
    if tf in FAST_TFS:
        return f in STRUCTURAL_FAMILIES
    return not is_low_grade(f)


def asset_class_of(symbol: str, asset_class: str) -> str:
    s = str(symbol or "").strip().upper()
    a = str(asset_class or "").strip().upper()
    if s in ("XAUUSD", "XAGUSD", "XPTUSD", "XPDUSD") or a in ("COMMODITIES", "METALS"):
        return "GOLD"
    if a == "CRYPTO" or "/USDT" in s:
        return "CRYPTO"
    if a in ("INDICES", "STOCKS", "EQUITIES") or s in EU_CASH_INDEX_SYMBOLS or s in US_CASH_INDEX_EQUITY_SYMBOLS:
        return "INDICES"
    return "FOREX"


def _in(m: int, a: int, b: int) -> bool:
    return a <= m < b if a <= b else (m >= a or m < b)


EU_CASH_INDEX_SYMBOLS: frozenset[str] = frozenset({"GER40", "UK100", "DE40", "EU50", "FRA40"})
US_CASH_INDEX_EQUITY_SYMBOLS: frozenset[str] = frozenset({
    "US30", "NAS100", "SPX500", "US500", "US2000",
    "AAPL", "TSLA", "NVDA", "MSFT", "AMZN", "GOOGL", "META", "AMD", "NFLX", "COIN",
})


def is_index_or_equity_symbol(symbol: str, asset_class: str = "") -> bool:
    s = str(symbol or "").strip().upper()
    a = str(asset_class or "").strip().upper()
    return (
        s in EU_CASH_INDEX_SYMBOLS
        or s in US_CASH_INDEX_EQUITY_SYMBOLS
        or a in ("INDICES", "STOCKS", "EQUITIES")
    )


def index_cash_session_ok(symbol: str, asset_class: str, bar_ts: int) -> tuple[bool, str]:
    """
    Active cash/killzone session gate for `INDICES` & `EQUITIES` (`index_cash_session_only=True`):
      - Blocks dead overnight Asian chop bars (`00:00–07:00 UTC` for EU indices; `00:00–13:00 UTC` and `20:15–24:00 UTC`
        for US indices/equities like `US30`, `NAS100`, `SPX500`, `AAPL`, `TSLA`, `NVDA`, `MSFT`) across ALL timeframes.
      - Strictly causal: reads `bar_ts` of closed bar `i` only.
    """
    wd = (int(bar_ts) // 86400 + 4) % 7  # 0 = Monday
    if wd >= 5:
        return False, "Hafta sonu kapalı piyasa"
    m = (int(bar_ts) // 60) % 1440
    s = str(symbol or "").strip().upper()
    if s in EU_CASH_INDEX_SYMBOLS:
        if _in(m, 420, 990):  # 07:00 - 16:30 UTC Frankfurt / London cash session
            return True, "Avrupa Nakit Borsa Seansı"
        return False, "Asya/Gece Seansı (Avrupa Nakit Borsa Kapalı)"
    # US Indices & Equities: 13:00 - 20:15 UTC (NY pre-open structure + NY cash session)
    if _in(m, 780, 1215):
        return True, "New York Nakit Borsa Seansı"
    return False, "Asya/Gece Yatay Seansı (ABD Nakit Seans Dışı)"


def session_ok(cls: str, symbol: str, tf: str, bar_ts: int) -> tuple[bool, str]:
    """(c) liquidity window of the bar (UTC minute of day). Returns (allowed, Turkish label)."""
    m = (int(bar_ts) // 60) % 1440
    wd = (int(bar_ts) // 86400 + 4) % 7  # 0 = Monday
    s = str(symbol or "").upper()
    fast = tf in FAST_TFS
    if cls == "CRYPTO":
        return True, "7/24 Kripto Akışı"
    if wd >= 5 and cls != "CRYPTO":
        return False, "Hafta sonu kapalı piyasa"
    if cls == "FOREX":
        if tf in FAST_TFS + ("30m", "1h") and _in(m, 1245, 1335):  # 20:45-22:15 UTC rollover: spread eats TP1
            return False, "Gün sonu rollover saati (geniş spread)"
        if not (fast or tf == "30m"):
            return True, "Forex Ana Seans"
        london, ny = _in(m, 420, 660), _in(m, 720, 990)
        tokyo = (s.endswith("JPY") or s.startswith("AUD")) and _in(m, 0, 210)
        if tf == "30m":
            london, ny = _in(m, 360, 1020), False
        if london:
            return True, "Londra Seansı Likiditesi"
        if ny:
            return True, "New York Seansı Likiditesi"
        if tokyo:
            return True, "Tokyo Seansı Likiditesi"
        return False, "Düşük likidite saati (seans dışı)"
    if cls == "INDICES":
        if not (fast or tf == "30m"):
            return True, "Endeks Ana Seans"
        if _in(m, 810, 1200):
            return True, "New York Spot Seansı"
        if _in(m, 720, 810):
            return True, "New York Açılış Öncesi Yapı"
        if tf == "30m" and _in(m, 420, 720):
            return True, "Londra-New York Ön Seans Yapısı"
        return False, "Endeks gece seansı (yatay gürültü)"
    # GOLD / metals
    if s == "XAUUSD" and tf == "1m":
        # V12: gold 1m scalps only inside London 07:00-10:30 / New York 12:30-16:30 UTC
        for a, b, lbl in GOLD_1M_WINDOWS:
            if _in(m, a, b):
                return True, lbl
        return False, "Altın 1dk kill zone dışı"
    if not (fast or tf == "30m"):
        return True, "Metal Ana Seans"
    if _in(m, 390, 630):
        return True, "Londra Kill Zone"
    if _in(m, 720, 1020):
        return True, "New York Kill Zone"
    if tf == "30m" and _in(m, 360, 1050):
        return True, "Londra-New York Seansı"
    return False, "Asya seansı (metal kill zone dışı)"


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def beta_prior(wr_pct: float, n_dev: int, strength: float = DEFAULT_PRIOR_STRENGTH) -> tuple[float, float]:
    """DEV hit rate as a shrunk Beta prior: never stronger than the DEV sample behind it."""
    s = float(min(max(n_dev, 0), strength))
    wr = min(max(float(wr_pct) / 100.0, 0.0), 1.0)
    return 1.0 + s * wr, 1.0 + s * (1.0 - wr)


def specialist_arrays(x: dict[str, np.ndarray], families: Sequence[tuple[str, str]], tf: str) -> dict[tuple[str, str], tuple[np.ndarray, float]]:
    """Causal trigger arrays of every (family, gate) pair, computed once per series."""
    from app.nova import engine as EN

    atr_s = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
    st_dir, e20 = EN.compute_timeframe_wave_state(x["h"], x["lo"], x["c"], atr_s, tf)
    ext50 = (x["c"] - x["ema50"]) / atr_s
    rsi_s = np.nan_to_num(x["rsi14"], nan=50.0)
    clv = (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-9)
    out: dict[tuple[str, str], tuple[np.ndarray, float]] = {}
    for fam, gate in dict.fromkeys(families):
        try:
            s_arr, sl_raw = EN.evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, fam, None, gate, nova_tf=tf)
        except Exception:
            continue
        out[(fam, gate)] = (np.asarray(s_arr, dtype=np.int64), float(sl_raw))
    return out


def _base_sl_mult(symbol: str, tf: str, cls: str) -> float:
    if cls == "CRYPTO":
        from app.nova.crypto_microstructure import crypto_base_sl_scale

        return float(crypto_base_sl_scale(symbol, tf))
    return 1.13 if tf in ("1m", "5m", "10m", "15m", "30m") else 1.04


def _gold_displacement_ok(x: dict[str, np.ndarray], i: int, d: int, thr: float) -> bool:
    """Causal (bars <= i) XAUUSD confirmation: the signal bar (or the bar before it) shows a range or body
    displacement of at least `thr` x ATR, and the signal bar closes in the trade direction (rejection-wick CLV)."""
    atr = float(np.nan_to_num(x["atr"][i], nan=0.0))
    if atr <= 0:
        return False
    h, lo, o, c = x["h"], x["lo"], x["o"], x["c"]
    disp = 0.0
    for j in (i, i - 1):
        if j < 0:
            continue
        disp = max(disp, float(h[j] - lo[j]) / atr, 1.6 * abs(float(c[j] - o[j])) / atr)
    rng = max(float(h[i] - lo[i]), 1e-12)
    clv = (float(c[i]) - float(lo[i])) / rng
    return bool(disp >= thr and ((d == 1 and clv >= 0.55) or (d == -1 and clv <= 0.45)))


def build_candidates(
    x: dict[str, np.ndarray],
    arrays: dict[tuple[str, str], tuple[np.ndarray, float]],
    core: dict[str, Any],
    *,
    symbol: str,
    asset_class: str,
    tf: str,
    decimals: int,
    warmup: int,
    cost_rate: Optional[float] = None,
    end_idx: Optional[int] = None,
) -> list[dict[str, Any]]:
    """(a)+(b)+(c): every bar where a side's structural lead fires with enough agreement inside the session gate.
    Each candidate carries its simulated outcome (shadow trade) for causal online learning."""
    from app.nova.engine import TF_SEC_MAP, resolve_microstructure_profile
    from app.nova.simulator import (
        apply_exit_override,
        cost_rate_for_asset,
        exit_override_sl_floor,
        select_nova_exit_plan,
        simulate_nova_candidate_at,
    )

    cls = asset_class_of(symbol, asset_class)
    is_xau = str(symbol or "").upper() == "XAUUSD"
    prof = resolve_microstructure_profile(symbol, asset_class)
    cost = cost_rate_for_asset(symbol, asset_class) if cost_rate is None else float(cost_rate)
    tf_sec = int(TF_SEC_MAP.get(tf, 900))
    n = len(x["c"])
    min_agree = max(1, int(core.get("min_votes") or core.get("min_agree") or 1))
    win = max(0, int(core.get("agree_window") or 0))
    rvol_min = 0.0 if is_xau else float(core.get("rvol_min") or 0.0)
    use_session = bool(core.get("session_gate", True))
    exit_ov = str(core.get("exit") or "")
    entry_mode = str(core.get("entry") or "MARKET")
    scale_mode = str(core.get("scale_mode") or "LEGACY")
    entry_frac = float(core.get("entry_frac") or (LIMIT_PULLBACK_FRAC if "LIMIT_PULLBACK" in entry_mode else 0.0))
    sl_mult_scale = max(0.5, float(core.get("sl_mult") or 1.0))
    chop_er_min = max(0.0, float(core.get("chop_er_min") or 0.0))
    adx_min_gate = max(0.0, float(core.get("adx_min") or 0.0))
    htf_ema_align = bool(core.get("htf_ema_align", False))
    index_cash_only = bool(core.get("index_cash_session_only", False)) and is_index_or_equity_symbol(symbol, asset_class)
    raw_allowed = core.get("allowed_sides")
    allowed_sides: set[int] = (
        {int(s) for s in raw_allowed if int(s) in (1, -1)}
        if isinstance(raw_allowed, (list, tuple, set)) and len(raw_allowed) > 0
        else {1, -1}
    )
    sl_floor = max(float(core.get("sl_floor") or 0.0), exit_override_sl_floor(exit_ov, tf) if exit_ov else 0.0)
    if cls == "FOREX" and tf in ("1m", "5m", "10m"):
        sl_floor = max(sl_floor, FX_FAST_SL_FLOOR)
    base_mult = _base_sl_mult(symbol, tf, cls)
    # V12 gold displacement confirmation (zero-volume feed: range / body displacement + rejection CLV, never tick rvol)
    gold_disp = float(core.get("gold_displacement") or 0.0) if cls == "GOLD" else 0.0
    gold_v12 = is_xau and bool(core.get("gold_v12"))
    gold_pro = is_xau and bool(core.get("gold_pro"))
    if gold_pro:
        from app.nova.simulator import GOLD_MAX_HOLD, GOLD_PRO_EXITS

        scale_mode = "GOLD_STRUCTURAL"
    crypto_v12 = cls == "CRYPTO" and bool(core.get("crypto_v12"))
    if crypto_v12:
        from app.nova.crypto_engine import crypto_confirm_ok
    from app.nova.crypto_engine import (
        compute_causal_crypto_chop_arrays,
        is_crypto_fast_chop_protected_cell,
        upgrade_entry_plan_to_strict_in_chop,
    )
    from app.nova.simulator import MEAN_REV_FAMILIES

    crypto_fast_guard = is_crypto_fast_chop_protected_cell(symbol, cls, tf)
    crypto_chop_pack = compute_causal_crypto_chop_arrays(x, tf) if crypto_fast_guard else None
    vol = np.nan_to_num(x.get("v", np.zeros(n)), nan=0.0)
    vm30 = np.nan_to_num(x.get("vol_mean30", np.zeros(n)), nan=0.0)
    rvol = np.where(vm30 > 0, vol / np.maximum(vm30, 1e-12), 1.0)
    er20: Optional[np.ndarray] = None
    if chop_er_min > 0 and n > 21:
        c_arr = np.asarray(x["c"], dtype=np.float64)
        er20 = np.ones(n, dtype=np.float64)
        abs_dc = np.abs(np.diff(c_arr, prepend=c_arr[0]))
        csum = np.cumsum(abs_dc)
        net20 = np.abs(c_arr[20:] - c_arr[:-20])
        path20 = np.maximum(csum[20:] - csum[:-20], 1e-12)
        er20[20:] = net20 / path20

    books = core.get("books") or {}
    cands: list[dict[str, Any]] = []
    for d in (1, -1):
        if d not in allowed_sides:
            continue
        book = [m for m in (books.get(str(d)) or books.get(d) or []) if (m["family"], m.get("gate", "raw")) in arrays]
        if not book:
            continue
        fired = np.zeros((len(book), n), dtype=bool)
        for k, m in enumerate(book):
            s_arr = arrays[(m["family"], m.get("gate", "raw"))][0]
            fired[k] = s_arr == d
        recent = fired.copy()
        for lag in range(1, win + 1):  # agreement inside the window: only bars <= i (causal)
            recent[:, lag:] |= fired[:, :-lag]
        leads = [k for k, m in enumerate(book) if can_lead(m["family"], tf)]
        if not leads:
            continue
        lead_any = np.zeros(n, dtype=bool)
        for k in leads:
            lead_any |= fired[k]
        stop = n if end_idx is None else max(warmup, min(n, int(end_idx)))
        for i in np.flatnonzero(lead_any[warmup:stop]) + warmup:
            i = int(i)
            members = [k for k in range(len(book)) if recent[k, i]]
            if len(members) < min_agree:
                continue
            lead_k = max((k for k in leads if fired[k, i]), key=lambda k: float(book[k].get("wr") or 0.0))
            lead = book[lead_k]
            bar_ts = int(x["t"][i])
            if index_cash_only:
                ic_ok, ic_tr = index_cash_session_ok(symbol, asset_class, bar_ts)
                if not ic_ok:
                    continue
            sess_ok, sess_tr = session_ok(cls, symbol, tf, bar_ts)
            if index_cash_only:
                sess_tr = ic_tr
            if gold_pro:
                if not gold_pro_session_ok(tf, bar_ts):
                    continue
                if not gold_pro_macro_ok(x, i, d) and not (
                    bool(core.get("sweep_reversal", True))
                    and any(book[k]["family"] in SWEEP_FAMILIES for k in members)
                    and gold_pro_sweep_reversal_ok(x, i, d)
                ):
                    continue
                sess_tr = sess_tr or "Londra + New York likiditesi"
            elif use_session and not sess_ok:
                continue
            is_sweep = any(book[k]["family"] in SWEEP_FAMILIES for k in members)
            is_mr_member = is_sweep or any(book[k]["family"] in MEAN_REV_FAMILIES for k in members)
            if gold_disp > 0 and not _gold_displacement_ok(x, i, d, gold_disp):
                continue
            if htf_ema_align and not gold_pro:
                c_i, e50_i, e200_i = float(x["c"][i]), float(x["ema50"][i]), float(x["ema200"][i])
                if not (math.isfinite(e50_i) and math.isfinite(e200_i)):
                    continue
                trend_ok = (c_i > e200_i and e50_i >= e200_i * 0.9985) if d == 1 else (c_i < e200_i and e50_i <= e200_i * 1.0015)
                if not trend_ok and not (is_sweep and bool(core.get("allow_sweep_counter_htf", False))):
                    continue
            if er20 is not None and not is_mr_member and float(er20[i]) < chop_er_min:
                continue
            if adx_min_gate > 0 and not is_mr_member and float(np.nan_to_num(x["adx"][i], nan=0.0)) < adx_min_gate:
                continue
            if crypto_v12 and not crypto_confirm_ok(x, i, d, core, [book[k]["family"] for k in members]):
                continue
            if not is_xau and rvol_min > 0 and float(vm30[i]) > 0 and not (rvol[i] >= rvol_min or is_sweep):
                continue
            plan = select_nova_exit_plan(lead["family"], quality_grade="A", dynamic_enabled=True, timeframe=tf, micro_profile=prof)
            if exit_ov == "GOLD_PRO" and is_xau:
                from app.nova.simulator import GOLD_PRO_EXITS as _GPE

                plan = _GPE.get(tf, plan)
            elif exit_ov:
                plan = apply_exit_override(plan, exit_ov)
            if gold_v12 and plan.be_trigger_r > 0 and not gold_pro and exit_ov not in ("GOLD_PRO", "GOLD_SWING_HARVEST_78"):
                plan = _dc_replace(plan, be_trigger_r=0.0)  # V12: no premature break-even scratch on legacy V12 gold exits
            sl_raw = float(arrays[(lead["family"], lead.get("gate", "raw"))][1])
            sl_mult = max(float(lead.get("sl_atr") or sl_raw) * base_mult * sl_mult_scale, sl_floor)
            max_hold = int(core.get("max_hold_bars") or 0)
            if gold_pro:
                plan = apply_exit_override(GOLD_PRO_EXITS.get(tf, plan), exit_ov) if exit_ov else GOLD_PRO_EXITS.get(tf, plan)
                sl_mult = max(float(core.get("sl_atr_mult") or GOLD_PRO_SL_ATR) * sl_mult_scale, sl_floor)
                max_hold = int(core.get("max_hold_bars") or GOLD_MAX_HOLD.get(tf, 0))
            em, ef = entry_mode, entry_frac
            if (gold_pro or core.get("climax_guard")) and is_climax_chase(x, i, d, lead["family"]):
                em, ef = "LIMIT_PULLBACK_STRICT", CLIMAX_PULLBACK_FRAC
            elif crypto_chop_pack is not None and bool(crypto_chop_pack["is_range_chop"][i]):
                is_mr_or_sw = is_sweep or any(book[k]["family"] in MEAN_REV_FAMILIES for k in members)
                raid_ok = bool(crypto_chop_pack["raid_bull"][i]) if d == 1 else bool(crypto_chop_pack["raid_bear"][i])
                box_pos = float(crypto_chop_pack["box_pos12"][i])
                at_ext = (d == 1 and box_pos >= 0.80) or (d == -1 and box_pos <= 0.20)
                if not (is_mr_or_sw or raid_ok):
                    if tf in ("1m", "5m") and at_ext and float(crypto_chop_pack["rvol20"][i]) < 1.55:
                        continue
                    strict_p = upgrade_entry_plan_to_strict_in_chop({"mode": em, "frac": ef}, force_strict_for_market=True)
                    em, ef = str(strict_p["mode"]), float(strict_p.get("frac") or ef)
                else:
                    strict_p = upgrade_entry_plan_to_strict_in_chop({"mode": em, "frac": ef}, force_strict_for_market=False)
                    em, ef = str(strict_p["mode"]), float(strict_p.get("frac") or ef)
            sim = simulate_nova_candidate_at(i, d, sl_mult, x, timeframe=tf, cost_rate=cost, decimals=decimals,
                                             exit_plan=plan, warmup_bars=warmup, entry_mode=em,
                                             entry_frac=ef, scale_mode=scale_mode, max_hold_override=max_hold)
            if sim is None:
                continue
            eb = sim.get("entry_bar_idx")
            entry_ts = int(x["t"][int(eb)]) if eb is not None and 0 <= int(eb) < n else bar_ts
            resolved_ts = (int(sim["exit_ts"]) + tf_sec) if sim.get("exit_ts") is not None and sim.get("resolved") else None
            cands.append({
                "i": i, "d": d, "bar_ts": bar_ts, "members": [book[k]["family"] for k in members],
                "member_keys": [f"{d}:{book[k]['family']}" for k in members], "lead": lead["family"],
                "lead_name_tr": str(lead.get("name_tr") or lead["family"]), "session_tr": sess_tr,
                "sim": sim, "plan": plan, "sl_mult": sl_mult, "resolved_ts": resolved_ts, "entry_ts": entry_ts,
                "win": bool(sim.get("resolved") and float(sim["net_r"]) > 0),
                "exit_bar_idx": int(sim["exit_bar_idx"]) if sim.get("exit_bar_idx") is not None else None,
            })
    cands.sort(key=lambda c: (c["i"], -c["d"]))
    return cands


def _meta_probabilities(cands: list[dict[str, Any]], x: dict[str, np.ndarray], tf_sec: int) -> list[Optional[float]]:
    """Causal logistic meta-labeler over the candidates (each fitted only on earlier resolved outcomes)."""
    from app.nova.precision_meta_gate import score_candidates

    sigs = []
    for c in cands:
        sim = c["sim"]
        sigs.append({
            "bar_ts": c["bar_ts"], "direction": "BUY" if c["d"] == 1 else "SELL", "specialist": c["lead"],
            "confirmed_family_codes": c["members"], "htf_aligned": False, "tp1_r": float(c["plan"].tp1_r),
            "cost_r": float(sim.get("cost_r", 0.0) or 0.0),
            "outcome": sim["outcome"] if sim.get("resolved") else "OPEN", "realized_r": float(sim.get("net_r", 0.0)),
            "resolved_ts": c["resolved_ts"], "sim_ctx": {"bar_idx": c["i"]},
        })
    try:
        return list(score_candidates(sigs, x, tf_sec=tf_sec, min_train=META_MIN_RESOLVED, refit_every=6))
    except Exception:
        return [None] * len(cands)


def decide(
    cands: list[dict[str, Any]],
    core: dict[str, Any],
    *,
    x: dict[str, np.ndarray],
    tf_sec: int,
    use_meta: bool = True,
    meta_p: Optional[list[Optional[float]]] = None,
    symbol: str = "",
    cls: str = "",
) -> list[dict[str, Any]]:
    """(d) causal P(win) per candidate, then gate + one open position per side. Returns the taken candidates
    (each with `p_win`). The decision at bar i reads only outcomes resolved by the close of bar i."""
    books = core.get("books") or {}
    prior: dict[str, tuple[float, float]] = {}
    strength = float(core.get("prior_strength") or DEFAULT_PRIOR_STRENGTH)
    for d in (1, -1):
        for m in books.get(str(d)) or books.get(d) or []:
            prior[f"{d}:{m['family']}"] = beta_prior(float(m.get("wr") or 50.0), int(m.get("n") or (m.get("disc") or {}).get("n") or 0), strength)
    p_min = float(core.get("p_min") or 0.0)
    if meta_p is None or len(meta_p) != len(cands):
        meta_p = _meta_probabilities(cands, x, tf_sec) if use_meta and cands else [None] * len(cands)

    by_res = sorted((c["resolved_ts"], j) for j, c in enumerate(cands) if c["resolved_ts"] is not None)
    wins: dict[str, int] = {}
    losses: dict[str, int] = {}
    n_resolved = 0
    ptr = 0
    open_until: dict[int, int] = {1: -1, -1: -1}
    # V12.3 GoldPro: after a losing exit the same side waits `cooldown` bars (one breakdown wave never books 5-7
    # stops). The loss is known only once that trade has exited (i > open_until), so the rule is causal.
    _tf_by_sec = {60: "1m", 300: "5m", 600: "10m", 900: "15m", 1800: "30m", 3600: "1h", 14400: "4h"}
    _tf_name = _tf_by_sec.get(int(tf_sec), "")
    cooldown = int(GOLD_PRO_SL_COOLDOWN.get(_tf_name, 0)) if core.get("gold_pro") else 0
    if not cooldown and symbol and _tf_name:
        from app.nova.crypto_engine import CRYPTO_POST_SL_COOLDOWN, is_crypto_fast_chop_protected_cell

        if is_crypto_fast_chop_protected_cell(symbol, cls or "CRYPTO", _tf_name):
            cooldown = int(CRYPTO_POST_SL_COOLDOWN.get(_tf_name, 0))
    if core.get("cooldown_bars") is not None:
        cooldown = max(cooldown, int(core.get("cooldown_bars") or 0))
    p_min_by_side = core.get("p_min_by_side") if isinstance(core.get("p_min_by_side"), dict) else None
    last_loss_exit: dict[int, int] = {1: -10**9, -1: -10**9}
    taken: list[dict[str, Any]] = []
    for j, c in enumerate(cands):
        decision_ts = c["bar_ts"] + tf_sec
        while ptr < len(by_res) and by_res[ptr][0] <= decision_ts:
            r = cands[by_res[ptr][1]]
            for key in r["member_keys"]:
                if r["win"]:
                    wins[key] = wins.get(key, 0) + 1
                else:
                    losses[key] = losses.get(key, 0) + 1
            n_resolved += 1
            ptr += 1
        logits = []
        for key in c["member_keys"]:
            a0, b0 = prior.get(key, (1.0, 1.0))
            w, lo_ = wins.get(key, 0), losses.get(key, 0)
            logits.append(_logit((a0 + w) / (a0 + b0 + w + lo_)))
        p_bayes = _sigmoid(sum(logits) / len(logits) + AGREE_BONUS_LOGIT * (len(logits) - 1))
        mp = meta_p[j]
        if mp is not None:
            m_w = float(min(n_resolved, 200))
            p = (META_SHRINK_K * p_bayes + m_w * float(mp)) / (META_SHRINK_K + m_w)
        else:
            p = p_bayes
        c["p_win"] = round(float(p), 4)
        c["p_bayes"] = round(float(p_bayes), 4)
        eff_p_min = float(p_min_by_side.get(str(c["d"]), p_min)) if p_min_by_side else p_min
        if p < eff_p_min:
            continue
        if c["i"] <= open_until[c["d"]]:
            continue  # one position per side
        if cooldown and c["i"] - last_loss_exit[c["d"]] < cooldown:
            continue
        open_until[c["d"]] = c["exit_bar_idx"] if c["exit_bar_idx"] is not None else len(x["c"])
        if cooldown and c["sim"].get("resolved") and float(c["sim"].get("net_r", 0.0)) < 0 and c["exit_bar_idx"] is not None:
            last_loss_exit[c["d"]] = int(c["exit_bar_idx"])
        taken.append(c)
    return taken


def _signal_dict(c: dict[str, Any], *, symbol: str, tf: str, tf_tr: str, tf_sec: int, n: int, cls: str, micro_profile: str) -> dict[str, Any]:
    from app.nova import NOVA_ENGINE_ID, NOVA_ENGINE_VERSION

    sim, plan, i = c["sim"], c["plan"], c["i"]
    p = float(c["p_win"])
    n_agree = len(c["members"])
    grade = "A+" if n_agree >= 2 else "A"
    nr = float(sim["net_r"])
    oc = str(sim["outcome"])
    if oc == "TP_HIT":
        oc_tr = f"✅ Kazandı ({nr:+.2f}R net)"
    elif oc == "SL_HIT":
        oc_tr = f"❌ Stop ({nr:+.2f}R net)"
    else:
        oc_tr = "⏳ Canlı Açık Kurulum"
    dir_tr = "AL" if c["d"] == 1 else "SAT"
    reason = (
        f"✦ NOVA AI Çekirdek {grade} · {tf_tr} {dir_tr} · {n_agree} bağımsız uzman teyidi · {c['session_tr']} · "
        f"AI Olasılık %{round(p * 100)} · Çıkış +{plan.tp1_r:.2f}R/+{plan.tp2_r:.2f}R"
    )
    bar_ts = int(c["bar_ts"])
    return {
        "sim_ctx": {"sl_atr_mult": round(float(c["sl_mult"]), 6), "bar_idx": i, "exit_plan": asdict(plan)},
        "id": f"nova5-{symbol}-{tf}-{bar_ts}",
        "engine_id": NOVA_ENGINE_ID,
        "engine_version": NOVA_ENGINE_VERSION,
        "symbol": symbol,
        "timeframe": tf,
        "timeframe_label_tr": tf_tr,
        "bar_ts": bar_ts,
        # V12.3: the real fill bar (a confirmation / limit entry can fill bars after the signal bar)
        "entry_ts": int(c.get("entry_ts") or (bar_ts + tf_sec if (i + 1 < n) else bar_ts)),
        "direction": sim["direction"],
        "entry_price": sim["entry_price"],
        "sl_price": sim["sl_price"],
        "tp1_price": sim["tp1_price"],
        "tp2_price": sim["tp2_price"],
        "tp1_r": plan.tp1_r,
        "tp2_r": plan.tp2_r,
        "tp1_part": plan.tp1_part,
        "lock_r_after_tp1": plan.lock_r_after_tp1,
        "trail_atr_mult": plan.trail_atr_mult,
        "structural_atr_px": sim["structural_atr_px"],
        "cost_r": sim["cost_r"],
        "mfe_before_sl_r": round(float(sim.get("mfe_before_sl_r", 0.0) or 0.0), 4),
        "bars_held": int(sim.get("bars_held", 0) or 0),
        "dna_cell": f"{symbol}|{tf}|{micro_profile}",
        "score": round(100.0 * p, 1),
        "quality_grade": grade,
        "exit_profile": plan.profile_code,
        "exit_profile_label_tr": plan.profile_label_tr,
        "specialist": c["lead"],
        "specialist_label_tr": c["lead_name_tr"],
        "confirmed_specialists": [c["lead_name_tr"]],
        "confirmed_family_codes": list(c["members"]),
        "is_consensus": n_agree >= 2,
        "htf_aligned": False,
        "flow_aligned": True,
        "adaptive_weight": 1.0,
        "p_edge": round(p, 4),
        "decision_trace": {
            "engine_id": NOVA_ENGINE_ID, "engine_version": NOVA_ENGINE_VERSION, "core": CORE_ID, "decision": "SIGNAL",
            "symbol": symbol, "timeframe": tf, "asset_class": cls, "bar_ts": bar_ts, "bar_close_ts": bar_ts + tf_sec,
            "agreeing_specialists": n_agree, "p_win": round(p, 4), "p_bayes": c["p_bayes"],
        },
        "tp1_hit": bool(sim["tp1_hit"]),
        "mfe_r": float(sim["mfe_r"]),
        "mae_r": abs(float(sim["mae_r"])),
        "pathology": "",
        "pathology_tr": "",
        "outcome": oc,
        "outcome_label_tr": oc_tr,
        "realized_r": round(nr, 3),
        "exit_reason": sim["exit_reason"],
        "resolved_ts": c["resolved_ts"],
        "reason_tr": reason,
    }


def evaluate_core_signals(
    x: dict[str, np.ndarray],
    core: dict[str, Any],
    *,
    symbol: str,
    asset_class: str,
    tf: str,
    decimals: int,
    warmup: int,
    cost_rate: Optional[float] = None,
    use_meta: bool = True,
) -> list[dict[str, Any]]:
    """Signals of the unified core on one indicator series (shared by the live engine and the walk-forward)."""
    from app.nova.engine import TF_LABELS_TR, TF_SEC_MAP, resolve_microstructure_profile

    tf_sec = int(TF_SEC_MAP.get(tf, 900))
    fams = [(m["family"], m.get("gate", "raw")) for d in ("1", "-1") for m in (core.get("books") or {}).get(d) or []]
    arrays = specialist_arrays(x, fams, tf)
    cands = build_candidates(x, arrays, core, symbol=symbol, asset_class=asset_class, tf=tf, decimals=decimals,
                             warmup=warmup, cost_rate=cost_rate)
    cls = asset_class_of(symbol, asset_class)
    taken = decide(cands, core, x=x, tf_sec=tf_sec, use_meta=use_meta, symbol=symbol, cls=cls)
    prof = resolve_microstructure_profile(symbol, asset_class)
    tf_tr = TF_LABELS_TR.get(tf, tf)
    n = len(x["c"])
    return [_signal_dict(c, symbol=symbol, tf=tf, tf_tr=tf_tr, tf_sec=tf_sec, n=n, cls=cls, micro_profile=prof) for c in taken]


def evaluate_unified_core_sync(
    bars: Sequence[dict[str, Any]],
    slot: dict[str, Any],
    *,
    symbol: str,
    asset_class: str,
    nova_tf: str,
    decimals: int,
    now_ts: Optional[float] = None,
    cost_mult: float = 1.0,
    btc_leader_timeline: Optional[dict[str, np.ndarray]] = None,
    precision_shield: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Full engine result (same shape as `evaluate_nova_series_sync`) produced by the unified core alone."""
    from app.nova import NOVA_ENGINE_ID, NOVA_ENGINE_VERSION
    from app.nova.ai_postmortem import summarize_signals_pathology
    from app.nova.engine import (
        NOVA_WARMUP_BARS,
        TF_LABELS_TR,
        TF_SEC_MAP,
        resolve_asset_group,
        resolve_microstructure_profile,
    )
    from app.nova.simulator import cost_rate_for_asset, describe_v2_exit_matrix_tr, summarize_nova_signals
    from app.quant import engine_lab as E

    raw_core = dict(slot["core"])
    shield_active = bool(
        isinstance(precision_shield, dict)
        and bool(precision_shield.get("active", True))
        and not slot.get("core_override")
        and f"{str(symbol or '').strip().upper()}|{nova_tf}" not in ("XAUUSD|5m", "XAUUSD|10m")
    )
    if shield_active:
        bks_sh = raw_core.get("books") or {}
        min_bk_len = min(len(bks_sh.get("1") or ()), len(bks_sh.get("-1") or ()))
        req_conf = max(2, int((precision_shield or {}).get("min_confluence") or 2))
        eff_votes = min(req_conf, max(1, min_bk_len)) if min_bk_len > 0 else req_conf
        req_p_min = max(float(raw_core.get("p_min") or 0.0), float((precision_shield or {}).get("p_min") or 0.64))
        cur_entry = str(raw_core.get("entry") or "MARKET").upper()
        strict_entry_m = cur_entry if cur_entry in ("BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT") else "BODY_CLOSE_STRICT"
        core = {
            **raw_core,
            "min_agree": eff_votes,
            "min_votes": eff_votes,
            "p_min": req_p_min,
            "entry": strict_entry_m,
            "one_open_per_side": True,
            "cooldown_bars": max(int(raw_core.get("cooldown_bars") or 0), 4 if nova_tf in ("1m", "5m") else 2),
        }
    else:
        core = raw_core
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    tf_sec = int(TF_SEC_MAP.get(nova_tf, 900))
    asset_group = resolve_asset_group(symbol, asset_class)
    prof = resolve_microstructure_profile(symbol, asset_class)
    cls = asset_class_of(symbol, asset_class)
    clean = [b for b in bars if not b.get("synthetic")]
    title = slot.get("council_title_tr") or f"{symbol} · {tf_tr} Birleşik AI Çekirdeği"
    books = core.get("books") or {}
    meta_specs = [
        {"family": m["family"], "name_tr": m.get("name_tr") or m["family"], "side": int(d)}
        for d in ("1", "-1") for m in books.get(d) or []
    ]
    base = {
        "meta_gate": {"active": False},
        "engine_id": NOVA_ENGINE_ID,
        "engine_version": NOVA_ENGINE_VERSION,
        "core": CORE_ID,
        "asset_group": asset_group,
        "micro_profile": prof,
        "timeframe": nova_tf,
        "council_title_tr": title,
        "specialists_meta": meta_specs,
        "slot_evidence": slot.get("evidence") or {},
        "exit_describe_tr": describe_v2_exit_matrix_tr(),
        "learning_namespace": _ns(symbol, asset_class),
    }
    if len(clean) < NOVA_WARMUP_BARS + 2:
        return {**base, "ai_cortex": summarize_signals_pathology(symbol, tf_tr, [], benched_engines=[], promoted_engines=[],
                                                                 fast_harvest_active=False, sl_buffer_mult=1.0,
                                                                 active_archetype_boost_tr="Birleşik AI Çekirdeği"),
                "signals": [], "stats_all": summarize_nova_signals([]),
                "xray": {"bar_ts": 0, "status_code": "WARMUP", "badge_tr": "⏳ Veri Hazırlanıyor", "trend_tr": "Isınma",
                         "htf_trend_tr": "Hazırlanıyor", "flow_summary_tr": "Hazırlanıyor", "news_shield_tr": "Aktif",
                         "adx14": 0.0, "rsi14": 50.0, "specialists_tr": "",
                         "summary_tr": f"{tf_tr} AI çekirdeği için en az {NOVA_WARMUP_BARS + 2} kapanmış mum gerekiyor."}}
    x = E.indicators(clean)
    if cls == "CRYPTO" and core.get("crypto_v12"):
        from app.nova.crypto_engine import attach_crypto_flow

        attach_crypto_flow(x, clean, symbol=symbol, tf_sec=tf_sec, btc_leader_timeline=btc_leader_timeline)
    cost = cost_rate_for_asset(symbol, asset_class) * max(0.0, float(cost_mult))
    signals = evaluate_core_signals(x, core, symbol=symbol, asset_class=asset_class, tf=nova_tf, decimals=decimals,
                                    warmup=NOVA_WARMUP_BARS, cost_rate=cost)
    if shield_active:
        p_min_sh = float((precision_shield or {}).get("p_min") or 0.64)
        signals = [
            s
            for s in signals
            if str(s.get("quality_grade") or "A") == "A+"
            and (bool(s.get("is_consensus")) or float(s.get("p_edge") or 0.0) >= p_min_sh)
        ]
    last_i = len(clean) - 1
    last_ts = int(x["t"][last_i])
    adx_last = float(np.nan_to_num(x["adx"][last_i], nan=0.0))
    rsi_last = float(np.nan_to_num(x["rsi14"], nan=50.0)[last_i])
    sess_ok, sess_tr = session_ok(cls, symbol, nova_tf, last_ts)
    if signals and signals[-1]["bar_ts"] == last_ts:
        ls = signals[-1]
        status, badge = "ACTIVE_SIGNAL", f"🟢 Yeni {ls['quality_grade']} {tf_tr} ({'AL' if ls['direction'] == 'BUY' else 'SAT'})"
        summary = ls["reason_tr"]
    elif not sess_ok:
        status, badge = "FILTERED", f"🛡️ AI Seans Kapısı ({tf_tr})"
        summary = f"{ASSET_CLASS_TR.get(cls, cls)} · {sess_tr}: AI çekirdeği bu saatte işlem açmaz"
    else:
        status, badge = "SCANNING", f"⚡ Birleşik AI Çekirdeği ({tf_tr})"
        summary = f"{symbol} {tf_tr} · {sess_tr} · yapısal tetik + iki yönlü uzman teyidi bekleniyor"
    trace = {"engine_id": NOVA_ENGINE_ID, "engine_version": NOVA_ENGINE_VERSION, "core": CORE_ID,
             "decision": "SIGNAL" if status == "ACTIVE_SIGNAL" else "ABSTAIN", "symbol": symbol, "timeframe": nova_tf,
             "bar_ts": last_ts, "bar_close_ts": last_ts + tf_sec,
             "evaluated_now_ts": round(float(now_ts), 3) if now_ts is not None else None, "closed_bars_used": len(clean)}
    return {
        **base,
        **({"precision_shield": precision_shield} if shield_active else {}),
        "ai_cortex": summarize_signals_pathology(symbol, tf_tr, signals, benched_engines=[], promoted_engines=[],
                                                 fast_harvest_active=False, sl_buffer_mult=1.0,
                                                 active_archetype_boost_tr="Birleşik AI Çekirdeği"),
        "signals": signals,
        "stats_all": summarize_nova_signals(signals),
        "xray": {
            "bar_ts": last_ts, "status_code": status, "badge_tr": badge,
            "trend_tr": "Yapısal Akış", "htf_trend_tr": ASSET_CLASS_TR.get(cls, cls), "flow_summary_tr": sess_tr,
            "news_shield_tr": "Aktif", "adx14": round(adx_last, 1), "rsi14": round(rsi_last, 1),
            "specialists_tr": ", ".join(s["name_tr"] for s in meta_specs[:6]), "summary_tr": summary,
            "last_decision_trace": trace,
        },
    }


def _ns(symbol: str, asset_class: str) -> str:
    from app.nova.domain_isolation import learning_namespace

    return learning_namespace(symbol, asset_class)


MIN_BOOK_PER_SIDE = 2


def books_bidirectional_ok(books: Optional[dict[str, Any]], min_per_side: int = MIN_BOOK_PER_SIDE) -> bool:
    """V12.3: a core may only go live with >= 2 leading specialists in BOTH the long and the short book (a one-sided
    book can never emit the other direction). Confirm-only members (lagging families) do not count."""
    if not isinstance(books, dict):
        return False
    for d in ("1", "-1"):
        book = books.get(d) or books.get(int(d)) or []
        leaders = {str(m.get("family")) for m in book if isinstance(m, dict) and not is_low_grade(str(m.get("family") or ""))}
        if len(leaders) < min_per_side:
            return False
    return True


def is_core_slot(slot: Optional[dict[str, Any]]) -> bool:
    return bool(isinstance(slot, dict) and isinstance(slot.get("core"), dict) and slot["core"].get("id") == CORE_ID)
