"""
NOVA (`NOVA_DUAL_WAVE_V3`) — Bidirectional (`5 AL + 5 SAT`) Responsive Wave-Aligned & Self-Adapting Meta-Engine.

Eliminates all four failure modes observed in V1/V2:
1. **True Bidirectionality (`5 AL Specialists + 5 SAT Specialists` per Pair & Timeframe)**:
   Never starves `AL` (`BUY`) during V-reversals below slow `EMA200` or `SAT` (`SELL`) after bull rallies.
   At least 3 specialists on EACH side use responsive `Supertrend(2.5)` wave gating (`st_wave`), unlocking
   `AL` immediately when structure flips bullish and `SAT` immediately when structure flips bearish.
2. **Orthogonal Family Clustering (`STRICT_CLUSTER`)**:
   Groups correlated fast moving averages (`ZLSMA_IMPULSE`, `SSL`, `HULL`, `EMA_CROSS`, `ALLIGATOR`, `HEIKIN`)
   and ATR trails (`SUPERTREND`, `HALFTREND`, `CHANDELIER`, `UTBOT`, `PSAR`) so 2 correlated MAs can never
   fake-confirm a counter-trend whipsaw.
3. **Online Causal 2-Loss Circuit-Breaker Quarantine (`0..i` closed bars only — zero lookahead)**:
   Continuously tracks every specialist's resolved paper trades (`exit_bar_idx <= i`); any specialist that
   loses 2 consecutive trades on the current pair is immediately quarantined until its paper signals win again.
4. **Anti-False-Signal Structural Shields**:
   - **Wave Non-Opposition**: Blocks shorting an active green `Supertrend(2.5)` wave (or buying a red crash wave)
     unless at `>= 1.95 ATR` climax exhaustion with multi-engine reversal consensus.
   - **Anti-Chasing Exhaustion Cap**: Never chases `SELL` at `<= -2.15 ATR` / `RSI < 30` bottoms or `BUY` at
     `>= +2.15 ATR` / `RSI > 70` tops.
   - **5-Bar Post-SL Cooldown**: Never revenge-enters the same direction right after a Stop-Loss hit.
"""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Optional, Sequence

import numpy as np

from app.nova.premier_engines import _prev, evaluate_premier_or_lab_family
from app.nova.simulator import (
    NovaExitPlan,
    cost_rate_for_asset,
    simulate_nova_candidate_at,
    summarize_nova_signals,
)
from app.quant import engine_lab as E
from app.quant.nfi_freqcore_v12 import _ema

REGISTRY_PATH = Path(__file__).with_name("nova_registry.json")
NOVA_WARMUP_BARS = 210

NOVA_SUPPORTED_TFS: tuple[str, ...] = ("15m", "30m", "1h", "4h")
TF_SEC_MAP: dict[str, int] = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "10m": 600,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "1d": 86400,
}

TF_LABELS_TR: dict[str, str] = {
    "15m": "15dk",
    "30m": "30dk",
    "1h": "1sa",
    "4h": "4sa",
}

NOVA_V3_EXIT = NovaExitPlan(
    tp1_r=1.00,
    tp1_part=0.60,
    lock_r_after_tp1=0.18,
    tp2_r=2.50,
    trail_atr_mult=1.95,
    max_fee_to_tp1_ratio=0.16,
)

# Orthogonal Dimension Clusters: prevents correlated MAs or ATR trails from double-counting as "2 engines"!
STRICT_CLUSTER: dict[str, str] = {
    "HULL": "FAST_MA",
    "SSL": "FAST_MA",
    "ZLSMA_IMPULSE": "FAST_MA",
    "EMA_CROSS": "FAST_MA",
    "ALLIGATOR": "FAST_MA",
    "HEIKIN": "FAST_MA",
    "SUPERTREND": "ATR_TRAIL",
    "ST_LIVE": "ATR_TRAIL",
    "HALFTREND": "ATR_TRAIL",
    "CHANDELIER": "ATR_TRAIL",
    "UTBOT": "ATR_TRAIL",
    "PSAR": "ATR_TRAIL",
    "ALPHATREND": "ALPHATREND",
    "ICHIMOKU": "ICHIMOKU",
    "ICHIMOKU_P": "ICHIMOKU",
    "KELTNER": "KELTNER",
    "KELTNER_P": "KELTNER",
    "SQUEEZE": "SQUEEZE",
    "SQUEEZE_P": "SQUEEZE",
    "DONCHIAN": "DONCHIAN",
    "DONCHIAN_N": "DONCHIAN",
    "TURTLE55": "DONCHIAN",
    "RSI2_PB": "RSI2",
    "RSI2_P": "RSI2",
    "CONNORS": "RSI2",
    "WAVETREND": "WAVETREND",
    "VUMANCHU_CIPHER": "VUMANCHU",
}

CLUSTER_MAP = STRICT_CLUSTER

FAMILY_REASON_TR: dict[str, tuple[str, str]] = {
    "ST_WAVE_FLIP": (
        "Supertrend yapısal dalga rejimi yukarı dönüş kırılımı",
        "Supertrend yapısal dalga rejimi aşağı dönüş kırılımı",
    ),
    "MEGALODON": (
        "Megalodon çoklu-aralık Fibonacci spektrumu yukarı kırılımı",
        "Megalodon çoklu-aralık Fibonacci spektrumu aşağı kırılımı",
    ),
    "LORENTZIAN_KNN": (
        "Lorentzian ML (K-NN) 5-boyutlu komşuluk + çekirdek AL onayı",
        "Lorentzian ML (K-NN) 5-boyutlu komşuluk + çekirdek SAT onayı",
    ),
    "ALPHATREND": (
        "AlphaTrend ATR-RSI dinamik kademeli destek yukarı geçişi",
        "AlphaTrend ATR-RSI dinamik kademeli direnç aşağı geçişi",
    ),
    "VUMANCHU_CIPHER": (
        "VuManChu Market Cipher WaveTrend + pozitif para akışı dip dönüşü",
        "VuManChu Market Cipher WaveTrend + negatif para akışı tepe reddi",
    ),
    "NADARAYA_ENV": (
        "Nadaraya-Watson rasyonel kuadratik çekirdek alt zarf dönüşü",
        "Nadaraya-Watson rasyonel kuadratik çekirdek üst zarf reddi",
    ),
    "SMC_LIQ_SWEEP": (
        "SMC kurumsal dip likidite süpürmesi ve güçlü gövde geri kazanımı",
        "SMC kurumsal tepe likidite süpürmesi ve güçlü gövde reddi",
    ),
    "ZLSMA_IMPULSE": (
        "Zero-Lag LSMA sıfır gecikmeli projeksiyon yukarı trend ivmesi",
        "Zero-Lag LSMA sıfır gecikmeli projeksiyon aşağı trend ivmesi",
    ),
    "FISHER_EXTREME": (
        "Ehlers Fisher dönüşümü aşırı satım bükülme onayı",
        "Ehlers Fisher dönüşümü aşırı alım bükülme onayı",
    ),
    "KAMA_BREAKOUT": (
        "Kaufman KAMA etkinlik oranı volatilite yukarı kopuşu",
        "Kaufman KAMA etkinlik oranı volatilite aşağı kopuşu",
    ),
    "MFI_PIVOT_REV": (
        "Para akışı + Bollinger aşırı satım kurumsal toparlanması",
        "Para akışı + Bollinger aşırı alım kurumsal satış baskısı",
    ),
    "RANGEF": ("Range Filter gürültü-üstü bant kırılımı (AL)", "Range Filter gürültü-altı bant kırılımı (SAT)"),
    "QQE": ("QQE dinamik RSI volatilite bandı yukarı geçişi", "QQE dinamik RSI volatilite bandı aşağı geçişi"),
    "HALFTREND": ("HalfTrend yapısal kanal yukarı geçişi", "HalfTrend yapısal kanal aşağı geçişi"),
    "CHANDELIER": ("Chandelier ATR direnç kırılımı", "Chandelier ATR destek kırılımı"),
    "UTBOT": ("UT Bot dinamik ATR iz süren yukarı kırılımı", "UT Bot dinamik ATR iz süren aşağı kırılımı"),
    "ICHIMOKU_P": ("Ichimoku bulut onayı ve Tenkan/Kijun kırılımı (AL)", "Ichimoku bulut onayı ve Tenkan/Kijun kırılımı (SAT)"),
    "SQUEEZE_P": ("Bollinger-Keltner sıkışması yukarı patlaması", "Bollinger-Keltner sıkışması aşağı patlaması"),
}

DEFAULT_RESPONSIVE_FALLBACK: list[dict[str, Any]] = [
    {"family": "ST_WAVE_FLIP", "name_tr": "Supertrend Dalga Dönüşü", "params": {"mult": 2.5}, "gate": "st_wave", "sl_atr": 1.85},
    {"family": "ALPHATREND", "name_tr": "AlphaTrend (ATR-RSI)", "params": {"per": 14, "mult": 1.5, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.85},
    {"family": "MEGALODON", "name_tr": "Megalodon Çoklu-Aralık", "params": {"mode": "thrust", "scale": 1.0, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.85},
    {"family": "LORENTZIAN_KNN", "name_tr": "Lorentzian ML (K-NN)", "params": {"k": 8, "vote": 3, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.80},
    {"family": "RANGEF", "name_tr": "Range Filter", "params": {"per": 50, "mult": 2.0, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.85},
    {"family": "QQE", "name_tr": "QQE Dinamik RSI", "params": {"rsi": 14, "sf": 5, "factor": 3.0, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.80},
]


def causal_supertrend_wave(
    h: np.ndarray, lo: np.ndarray, c: np.ndarray, atr: np.ndarray, mult: float = 2.5
) -> np.ndarray:
    """Strictly causal Supertrend wave direction (`+1` Bullish Green Wave, `-1` Bearish Red Wave)."""
    n = len(c)
    hl2 = 0.5 * (h + lo)
    atr_s = np.nan_to_num(atr, nan=0.0)
    ub = hl2 + mult * atr_s
    lb = hl2 - mult * atr_s
    f_ub = np.copy(ub)
    f_lb = np.copy(lb)
    st = np.ones(n, dtype=np.int8)
    for i in range(1, n):
        f_ub[i] = ub[i] if (ub[i] < f_ub[i - 1] or c[i - 1] > f_ub[i - 1]) else f_ub[i - 1]
        f_lb[i] = lb[i] if (lb[i] > f_lb[i - 1] or c[i - 1] < f_lb[i - 1]) else f_lb[i - 1]
        if st[i - 1] == -1 and c[i] > f_ub[i - 1]:
            st[i] = 1
        elif st[i - 1] == 1 and c[i] < f_lb[i - 1]:
            st[i] = -1
        else:
            st[i] = st[i - 1]
    return st


def evaluate_wave_specialist(
    x: dict[str, np.ndarray],
    st_dir: np.ndarray,
    e20: np.ndarray,
    ext50: np.ndarray,
    rsi_s: np.ndarray,
    clv: np.ndarray,
    family: str,
    params: dict[str, Any] | None,
    gate_mode: str,
) -> tuple[np.ndarray, float]:
    """Evaluates one specialist causally with responsive wave alignment & anti-exhaustion protection."""
    prm = params or {}
    if family == "ST_WAVE_FLIP":
        prev_st = _prev(st_dir.astype(np.float64), 1)
        s_a = ((st_dir == 1) & (prev_st == -1)).astype(np.int64) - ((st_dir == -1) & (prev_st == 1)).astype(np.int64)
        sl_d = 1.85
    else:
        s_a, sl_d = evaluate_premier_or_lab_family(x, family, (-1, 1), prm)

    c, e50, e200 = x["c"], x["ema50"], x["ema200"]
    if gate_mode == "st_wave":
        s_a = np.where((s_a == 1) & (st_dir != 1), 0, s_a)
        s_a = np.where((s_a == -1) & (st_dir != -1), 0, s_a)
    elif gate_mode == "ema200":
        s_a = np.where((s_a == 1) & ~(c > e200), 0, s_a)
        s_a = np.where((s_a == -1) & ~(c < e200), 0, s_a)
    else:
        strong_up = (st_dir == 1) & (c > e20) & (e20 > e50) & (ext50 < 1.90)
        strong_dn = (st_dir == -1) & (c < e20) & (e20 < e50) & (ext50 > -1.90)
        s_a = np.where((s_a == -1) & strong_up, 0, s_a)
        s_a = np.where((s_a == 1) & strong_dn, 0, s_a)

    exhausted_top = (ext50 > 2.15) | (rsi_s > 70.0) | (clv < 0.35)
    exhausted_bot = (ext50 < -2.15) | (rsi_s < 30.0) | (clv > 0.65)
    s_a = np.where((s_a == 1) & exhausted_top, 0, s_a)
    s_a = np.where((s_a == -1) & exhausted_bot, 0, s_a)
    return s_a.astype(np.int8), float(sl_d or 1.8)


def is_friday_preclose_noncrypto(bar_ts: int, asset_group: str, nova_tf: str) -> bool:
    if asset_group == "CRYPTO" or nova_tf == "4h":
        return False
    wd = ((bar_ts // 86400) + 3) % 7
    hr = (bar_ts // 3600) % 24
    return (wd == 4 and hr >= 18) or wd in (5, 6)


def resolve_nova_timeframe(requested_tf: str) -> tuple[str, bool, Optional[str]]:
    tf = str(requested_tf or "1h").strip().lower()
    if tf in NOVA_SUPPORTED_TFS:
        return tf, False, None
    if tf in ("1m", "3m", "5m", "10m"):
        return (
            "15m",
            True,
            f"{tf} grafiğinde gürültü ve komisyon aşınmasını önlemek için doğrulanmış 15dk NOVA çift yönlü motoru yansıtılıyor",
        )
    if tf == "2h":
        return "4h", True, "2sa grafiğinde doğrulanmış 4sa NOVA çift yönlü makro motoru aktif"
    if tf in ("1d", "1w"):
        return "4h", True, "Günlük grafikte doğrulanmış 4sa NOVA çift yönlü makro motoru aktif"
    return "1h", False, None


def resolve_asset_group(symbol: str, asset_class: str) -> str:
    sym_u = str(symbol or "").strip().upper()
    ac_u = str(asset_class or "").strip().upper()
    if sym_u in ("XAUUSD", "XAGUSD") or ac_u in ("COMMODITIES", "GOLD", "METALS"):
        return "GOLD_METALS"
    if ac_u in ("CRYPTO",):
        return "CRYPTO"
    if "/" in sym_u and any(sym_u.endswith(q) for q in ("USDT", "USDC", "USD", "BTC")) and sym_u not in (
        "XAU/USD",
        "XAG/USD",
        "EUR/USD",
        "GBP/USD",
        "AUD/USD",
    ):
        return "CRYPTO"
    return "FOREX_INDICES"


@lru_cache(maxsize=1)
def load_nova_registry() -> dict[str, Any]:
    if REGISTRY_PATH.exists():
        try:
            return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"engine_id": "NOVA", "engine_version": "NOVA_DUAL_WAVE_V3", "slots": {}, "pair_slots": {}}


def reload_nova_registry() -> dict[str, Any]:
    load_nova_registry.cache_clear()
    _SERIES_LRU_CACHE.clear()
    return load_nova_registry()


def filter_strictly_closed_bars(
    raw_bars: Sequence[dict[str, Any]], tf: str, now_ts: Optional[float] = None
) -> list[dict[str, Any]]:
    sec = TF_SEC_MAP.get(tf, 3600)
    cutoff = float(now_ts if now_ts is not None else time.time())
    by_ts: dict[int, dict[str, Any]] = {}
    for b in raw_bars:
        if not isinstance(b, dict) or b.get("synthetic"):
            continue
        try:
            ts = int(b["time"])
            if ts + sec > cutoff:
                continue
            o, h, lo, c = float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"])
            v = float(b.get("volume", 0.0) or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if c <= 0 or h < lo or not (math.isfinite(o) and math.isfinite(h) and math.isfinite(lo) and math.isfinite(c)):
            continue
        by_ts[ts] = {"time": ts, "open": o, "high": h, "low": lo, "close": c, "volume": v}
    return [by_ts[k] for k in sorted(by_ts)]


def get_dual_book_slot(symbol: str, asset_group: str, nova_tf: str) -> dict[str, Any]:
    reg = load_nova_registry()
    pair_slots = reg.get("pair_slots") or {}
    pair_key = f"{symbol}|{nova_tf}"
    if pair_key in pair_slots and (pair_slots[pair_key].get("long_book") or pair_slots[pair_key].get("specialists")):
        return pair_slots[pair_key]
    slots = reg.get("slots") or {}
    group_key = f"{asset_group}|{nova_tf}"
    if group_key in slots and (slots[group_key].get("long_book") or slots[group_key].get("specialists")):
        return slots[group_key]

    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    long_b = [{**d, "side": 1} for d in DEFAULT_RESPONSIVE_FALLBACK[:5]]
    short_b = [{**d, "side": -1} for d in DEFAULT_RESPONSIVE_FALLBACK[:5]]
    return {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": f"{symbol} · {tf_tr} Çift Yönlü (AL + SAT) Öz-Adaptif Konsey",
        "long_book": long_b,
        "short_book": short_b,
        "specialists": long_b[:3] + short_b[:3],
        "evidence": {},
    }


_CACHE_LOCK = threading.Lock()
_SERIES_LRU_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_MAX_SERIES_CACHE = 48


def _bars_fingerprint(closed_bars: Sequence[dict[str, Any]]) -> tuple[Any, ...]:
    n = len(closed_bars)
    if n == 0:
        return (0,)
    mid = closed_bars[n // 2]
    q3 = closed_bars[(3 * n) // 4]
    tail = closed_bars[-1]
    return (
        n,
        int(closed_bars[0]["time"]),
        int(tail["time"]),
        round(float(mid["close"]), 6),
        round(float(q3["close"]), 6),
        round(float(tail["close"]), 6),
        round(float(tail["high"]), 6),
        round(float(tail["low"]), 6),
    )


def evaluate_nova_series_sync(
    closed_bars: Sequence[dict[str, Any]],
    *,
    symbol: str,
    asset_class: str,
    nova_tf: str,
    decimals: int = 4,
    consensus_only: bool = False,
    exit_plan: NovaExitPlan = NOVA_V3_EXIT,
) -> dict[str, Any]:
    """
    Evaluates the pair's Asymmetric Dual-Book (`5 AL Specialists + 5 SAT Specialists`) causally across `closed_bars`
    with responsive `Supertrend(2.5)` wave alignment, online 2-loss circuit-breaker quarantine, and 5-bar post-SL cooldown.
    Every decision at index `i` uses ONLY `closed_bars[0..i]`.
    """
    asset_group = resolve_asset_group(symbol, asset_class)
    slot = get_dual_book_slot(symbol, asset_group, nova_tf)
    tf_sec = TF_SEC_MAP.get(nova_tf, 3600)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    n = len(closed_bars)

    if n < NOVA_WARMUP_BARS + 2:
        return {
            "asset_group": asset_group,
            "timeframe": nova_tf,
            "council_title_tr": slot.get("council_title_tr", f"{symbol} · {tf_tr} Çift Yönlü Konsey"),
            "specialists_meta": slot.get("specialists") or [],
            "slot_evidence": slot.get("evidence") or {},
            "signals": [],
            "stats_all": summarize_nova_signals([]),
            "xray": {
                "bar_ts": 0,
                "status_code": "WARMUP",
                "badge_tr": "⏳ Veri Hazırlanıyor",
                "trend_tr": "Isınma Serisi Bekleniyor",
                "adx14": 0.0,
                "rsi14": 50.0,
                "specialists_tr": "",
                "summary_tr": f"{tf_tr} motoru için en az {NOVA_WARMUP_BARS + 2} kapanmış mum gerekiyor ({n} mevcut).",
            },
        }

    cache_key = (
        symbol,
        asset_group,
        nova_tf,
        decimals,
        bool(consensus_only),
        exit_plan.tp1_r,
        _bars_fingerprint(closed_bars),
    )
    with _CACHE_LOCK:
        cached = _SERIES_LRU_CACHE.get(cache_key)
        if cached is not None:
            _SERIES_LRU_CACHE.move_to_end(cache_key)
            return cached

    long_book = slot.get("long_book") or [{**d, "side": 1} for d in DEFAULT_RESPONSIVE_FALLBACK[:5]]
    short_book = slot.get("short_book") or [{**d, "side": -1} for d in DEFAULT_RESPONSIVE_FALLBACK[:5]]
    specs_dual = [{**sp, "side": 1} for sp in long_book] + [{**sp, "side": -1} for sp in short_book]
    m_cnt = len(specs_dual)

    cost_rate = cost_rate_for_asset(symbol, asset_class)
    skip_dead_hours = (asset_group != "CRYPTO") and (nova_tf in ("15m", "30m", "1h"))
    sl_mult_tf = 1.15 if (asset_group != "CRYPTO" and nova_tf in ("15m", "30m")) else 1.05

    x = E.indicators(closed_bars)
    t_arr, h, lo, c, atr, adx, rsi14, e50 = (
        x["t"],
        x["h"],
        x["lo"],
        x["c"],
        x["atr"],
        x["adx"],
        x["rsi14"],
        x["ema50"],
    )
    atr_s = np.maximum(np.nan_to_num(atr, nan=1e-6), 1e-9)
    st_dir = causal_supertrend_wave(h, lo, c, atr_s, mult=2.5)
    e20 = _ema(c, 20)
    ext50 = (c - e50) / atr_s
    rsi_s = np.nan_to_num(rsi14, nan=50.0)
    clv = (c - lo) / np.maximum(h - lo, 1e-9)

    sig_m = np.zeros((m_cnt, n), dtype=np.int8)
    sl_v = np.zeros(m_cnt, dtype=np.float64)
    for idx_s, sp in enumerate(specs_dual):
        sd = int(sp["side"])
        gmode = str(sp.get("gate") or ("ema200" if sp.get("ema200_gate") else "st_wave"))
        sa, sld = evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, str(sp["family"]), sp.get("params"), gmode)
        sig_m[idx_s] = np.where(sa == sd, sd, 0).astype(np.int8)
        sl_v[idx_s] = float(sp.get("sl_atr") or sld or 1.8) * sl_mult_tf

    # Precompute strictly causal resolved paper trades bucketed at `exit_bar_idx` (zero lookahead!)
    events_at: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for idx_s in range(m_cnt):
        nz = np.flatnonzero(sig_m[idx_s, NOVA_WARMUP_BARS : n - 1]) + NOVA_WARMUP_BARS
        b_m = -1
        for j_np in nz:
            j = int(j_np)
            if j <= b_m:
                continue
            bts = int(t_arr[j])
            if skip_dead_hours and ((bts // 3600) % 24 >= 22 or (bts // 3600) % 24 < 4):
                continue
            if is_friday_preclose_noncrypto(bts, asset_group, nova_tf):
                continue
            sim_v = simulate_nova_candidate_at(
                j,
                int(sig_m[idx_s, j]),
                float(sl_v[idx_s]),
                x,
                timeframe=nova_tf,
                cost_rate=cost_rate,
                decimals=decimals,
                exit_plan=exit_plan,
                warmup_bars=NOVA_WARMUP_BARS,
            )
            if sim_v is None or not sim_v["resolved"] or sim_v["exit_bar_idx"] is None:
                continue
            ex_i = int(sim_v["exit_bar_idx"])
            b_m = ex_i
            if ex_i < n:
                events_at[ex_i].append((idx_s, float(sim_v["net_r"])))

    ew_w = np.full(m_cnt, 2.4, dtype=np.float64)
    ew_l = np.full(m_cnt, 1.4, dtype=np.float64)
    streak_l = np.zeros(m_cnt, dtype=np.int32)

    signals: list[dict[str, Any]] = []
    busy_until_idx = -1
    cd_buy_until = -1
    cd_sell_until = -1
    last_veto_tr = ""

    for i in range(NOVA_WARMUP_BARS, n):
        # 1. Strictly causal online learning from paper trades that closed ON bar `i`
        for idx_s, nr in events_at[i]:
            is_w = nr > 0
            streak_l[idx_s] = 0 if is_w else (streak_l[idx_s] + 1)
            ew_w[idx_s] = ew_w[idx_s] * 0.86 + (1.0 if is_w else 0.0)
            ew_l[idx_s] = ew_l[idx_s] * 0.86 + (0.0 if is_w else 1.0)

        if i <= busy_until_idx:
            continue
        atr_i = float(atr[i])
        if not (math.isfinite(atr_i) and atr_i > 0):
            continue

        bar_ts = int(t_arr[i])
        if skip_dead_hours:
            hr = (bar_ts // 3600) % 24
            if hr >= 22 or hr < 4:
                if i == n - 1:
                    last_veto_tr = "Gece seans geçişi (22:00–04:00 UTC düşük likidite koruması)"
                continue
        if is_friday_preclose_noncrypto(bar_ts, asset_group, nova_tf):
            if i == n - 1:
                last_veto_tr = "Cuma kapanış / hafta sonu boşluk (gap) koruması devrede"
            continue

        cls_s: dict[int, dict[str, tuple[float, str, str, float, float]]] = {1: {}, -1: {}}
        fr_s = {1: False, -1: False}
        w_start = max(NOVA_WARMUP_BARS, i - 2)
        quarantined_hits = 0

        for idx_s, sp in enumerate(specs_dual):
            sd = int(sp["side"])
            vn = int(sig_m[idx_s, i])
            if not np.any(sig_m[idx_s, w_start : i + 1] == sd):
                continue
            if streak_l[idx_s] >= 2:
                quarantined_hits += 1
                continue
            wr_live = float(ew_w[idx_s] / (ew_w[idx_s] + ew_l[idx_s]))
            if wr_live < 0.52:
                quarantined_hits += 1
                continue
            w = wr_live * (1.0 if vn == sd else 0.85)
            if vn == sd:
                fr_s[sd] = True
            cl = STRICT_CLUSTER.get(str(sp["family"]), str(sp["family"]))
            if cl not in cls_s[sd] or w > cls_s[sd][cl][0]:
                cls_s[sd][cl] = (w, str(sp["family"]), str(sp.get("name_tr") or sp["family"]), float(sl_v[idx_s]), round(wr_live * 100.0, 1))

        best_side = 0
        best_sc = 0.0
        best_list: list[tuple[float, str, str, float, float]] = []
        st_i = int(st_dir[i])

        for side in (1, -1):
            if side == 1 and i <= cd_buy_until:
                if i == n - 1 and fr_s[side]:
                    last_veto_tr = "Stop sonrası aynı yönde intikam girişini önleyen 5-mum soğuma kilidi aktif"
                continue
            if side == -1 and i <= cd_sell_until:
                if i == n - 1 and fr_s[side]:
                    last_veto_tr = "Stop sonrası aynı yönde intikam girişini önleyen 5-mum soğuma kilidi aktif"
                continue
            if not fr_s[side]:
                continue

            # Wave Non-Opposition Law: never short a green Supertrend wave or buy a red wave unless >=1.95 ATR climax!
            if st_i != side and not ((side == 1 and ext50[i] <= -1.95) or (side == -1 and ext50[i] >= 1.95)):
                if i == n - 1:
                    last_veto_tr = (
                        "Aktif Supertrend yükseliş dalgasına karşı erken satış engellendi"
                        if side == -1
                        else "Aktif Supertrend düşüş dalgasına karşı erken alım engellendi"
                    )
                continue

            cls = cls_s[side]
            if not cls:
                continue
            top1 = sorted(cls.values(), key=lambda z: -z[0])[0]
            if consensus_only:
                if len(cls) < 2:
                    continue
            else:
                # Either >= 2 orthogonal agreeing clusters, OR 1 elite hot specialist (WR >= 65% + wave-aligned + 0 opposition)
                if len(cls) < 2 and not (top1[4] >= 65.0 and len(cls_s[-side]) == 0 and st_i == side):
                    if i == n - 1:
                        last_veto_tr = f"Tek motor ({top1[2]}) tetikledi — ikinci bağımsız motor onayı bekleniyor"
                    continue

            sc = sum(v[0] for v in cls.values())
            if sum(v[0] for v in cls_s[-side].values()) > 0.25 * sc:
                if i == n - 1:
                    last_veto_tr = "AL ve SAT kitapları arasında yön ayrışması var — net dalga onayı bekleniyor"
                continue

            if sc > best_sc:
                best_side = side
                best_sc = sc
                best_list = sorted(cls.values(), key=lambda z: -z[0])

        if best_side == 0:
            if i == n - 1 and not last_veto_tr and quarantined_hits > 0:
                last_veto_tr = f"Son mumda yanılan {quarantined_hits} motor karantina devresiyle susturuldu"
            continue

        sl_mult = float(np.mean([z[3] for z in best_list[:3]]))
        sim = simulate_nova_candidate_at(
            i,
            best_side,
            sl_mult,
            x,
            timeframe=nova_tf,
            cost_rate=cost_rate,
            decimals=decimals,
            exit_plan=exit_plan,
            warmup_bars=NOVA_WARMUP_BARS,
        )
        if sim is None:
            continue

        if sim["exit_bar_idx"] is not None:
            ex_i = int(sim["exit_bar_idx"])
            busy_until_idx = ex_i
            if sim["outcome"] == "SL_HIT":
                if best_side == 1:
                    cd_buy_until = ex_i + 5
                else:
                    cd_sell_until = ex_i + 5
        elif sim["outcome"] == "OPEN" and (i + 1 < n):
            busy_until_idx = n
        else:
            busy_until_idx = i

        lead_fam = best_list[0][1]
        confirmed_fams = [z[2] for z in best_list[:3]]
        is_cons = len(best_list) >= 2
        r_pair = FAMILY_REASON_TR.get(lead_fam, (f"{lead_fam} yukarı dalga kırılımı", f"{lead_fam} aşağı dalga kırılımı"))
        base_reason = r_pair[0] if best_side == 1 else r_pair[1]
        adx_val = float(adx[i]) if math.isfinite(adx[i]) else 20.0
        avg_wr = float(np.mean([z[4] for z in best_list[:3]]))
        score = min(99.0, round(64.0 + 0.35 * avg_wr + (6.0 if is_cons else 0.0), 1))

        dir_tr = "AL" if best_side == 1 else "SAT"
        coalition_tr = " + ".join(confirmed_fams)
        wave_tr = "Supertrend Boğa Dalgası" if st_i == 1 else "Supertrend Ayı Dalgası"
        nr = float(sim["net_r"])
        oc = str(sim["outcome"])
        if oc == "TP_HIT":
            oc_tr = f"✅ Kazandı ({nr:+.2f}R net)"
        elif oc == "SL_HIT":
            oc_tr = f"❌ Stop ({nr:+.2f}R net)"
        else:
            oc_tr = "⏳ Canlı Açık Kurulum"

        signals.append(
            {
                "id": f"nova3-{symbol}-{nova_tf}-{bar_ts}",
                "symbol": symbol,
                "timeframe": nova_tf,
                "timeframe_label_tr": tf_tr,
                "bar_ts": bar_ts,
                "entry_ts": bar_ts + tf_sec if (i + 1 < n) else bar_ts,
                "direction": sim["direction"],
                "entry_price": sim["entry_price"],
                "sl_price": sim["sl_price"],
                "tp1_price": sim["tp1_price"],
                "tp2_price": sim["tp2_price"],
                "tp1_r": exit_plan.tp1_r,
                "tp2_r": exit_plan.tp2_r,
                "cost_r": sim["cost_r"],
                "score": score,
                "specialist": lead_fam,
                "specialist_label_tr": coalition_tr,
                "confirmed_specialists": confirmed_fams,
                "is_consensus": is_cons,
                "tp1_hit": bool(sim["tp1_hit"]),
                "outcome": oc,
                "outcome_label_tr": oc_tr,
                "realized_r": round(nr, 3),
                "exit_reason": sim["exit_reason"],
                "resolved_ts": (int(sim["exit_ts"]) + tf_sec) if sim["exit_ts"] is not None else None,
                "reason_tr": (
                    f"✦ NOVA v3 {tf_tr} {dir_tr} · {'★ Çift Uzman (' + coalition_tr + ')' if is_cons else 'Lider: ' + coalition_tr} · "
                    f"{base_reason} · {wave_tr} (Canlı İsabet %{avg_wr:.0f}, ADX {adx_val:.0f})"
                ),
            }
        )

    # Live Dual-Book status for popover UI (deduplicated by `family` key)
    last_i = n - 1
    st_last = int(st_dir[last_i])
    adx_last = float(adx[last_i]) if math.isfinite(adx[last_i]) else 0.0
    rsi_last = float(rsi_s[last_i])
    active_long = sum(1 for k in range(len(long_book)) if streak_l[k] < 2)
    active_short = sum(1 for k in range(len(long_book), m_cnt) if streak_l[k] < 2)
    quarantined_cnt = m_cnt - (active_long + active_short)

    seen_fams: set[str] = set()
    ui_specs: list[dict[str, Any]] = []
    for idx_s, sp in enumerate(specs_dual):
        if streak_l[idx_s] >= 2:
            continue
        fid = str(sp["family"])
        if fid in seen_fams:
            continue
        seen_fams.add(fid)
        wrl = round(100.0 * float(ew_w[idx_s] / (ew_w[idx_s] + ew_l[idx_s])), 0)
        sd_lbl = "AL" if int(sp["side"]) == 1 else "SAT"
        ui_specs.append(
            {
                "family": fid,
                "name_tr": f"{sp.get('name_tr', fid)} [{sd_lbl} %{wrl:.0f}]",
                "ema200_gate": False,
                "oos": sp.get("oos") or {"wr": wrl, "pf": sp.get("pf", 1.5)},
            }
        )
        if len(ui_specs) == 6:
            break

    trend_tr = "Supertrend Boğa Dalgası (AL Yönü Aktif)" if st_last == 1 else "Supertrend Ayı Dalgası (SAT Yönü Aktif)"
    spec_names_tr = ", ".join(s["name_tr"] for s in ui_specs[:4])
    open_sig = next((s for s in reversed(signals) if s["outcome"] == "OPEN"), None)
    if open_sig is not None:
        badge_tr = f"🟢 Aktif {tf_tr} ({'AL' if open_sig['direction'] == 'BUY' else 'SAT'})"
        summary_tr = (
            f"Aktif {'AL' if open_sig['direction'] == 'BUY' else 'SAT'} ({open_sig['specialist_label_tr']}) · "
            f"Giriş {open_sig['entry_price']} · Stop {open_sig['sl_price']} · TP1 {open_sig['tp1_price']} "
            f"(AL Kitabı: {active_long}/5, SAT Kitabı: {active_short}/5 aktif)"
        )
    elif last_veto_tr:
        badge_tr = f"🛡️ Dalga Kalkanı (AL {active_long}/5 · SAT {active_short}/5)"
        summary_tr = f"{last_veto_tr} · Dalga: {trend_tr}"
    else:
        badge_tr = f"⚖️ Çift Yönlü Tarama (AL {active_long}/5 · SAT {active_short}/5)"
        summary_tr = (
            f"{trend_tr} · Formda motorlar: {spec_names_tr}"
            + (f" ({quarantined_cnt} yanılan motor karantinada)" if quarantined_cnt > 0 else "")
        )

    result = {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": f"{symbol} · {tf_tr} Çift Yönlü (5 AL + 5 SAT) Dalga Konseyi",
        "specialists_meta": ui_specs or (slot.get("specialists") or []),
        "slot_evidence": slot.get("evidence") or {},
        "signals": signals,
        "stats_all": summarize_nova_signals(signals),
        "xray": {
            "bar_ts": int(t_arr[last_i]),
            "status_code": "ACTIVE_OPEN" if open_sig else "SCANNING",
            "badge_tr": badge_tr,
            "trend_tr": trend_tr,
            "adx14": round(adx_last, 1),
            "rsi14": round(rsi_last, 1),
            "specialists_tr": spec_names_tr,
            "summary_tr": summary_tr,
        },
    }

    with _CACHE_LOCK:
        _SERIES_LRU_CACHE[cache_key] = result
        while len(_SERIES_LRU_CACHE) > _MAX_SERIES_CACHE:
            _SERIES_LRU_CACHE.popitem(last=False)

    return result
