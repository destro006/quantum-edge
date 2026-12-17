"""
NOVA (`NOVA_ADAPTIVE_V2`) 50-Strategy Dynamic Self-Adapting Causal Multi-Engine & Regime Meta-Brain (`15m · 30m · 1h · 4h`).

Key Architectural Guarantees:
1. **Zero Static Single-Engine Domination**: Dynamically evaluates 50 orthogonal strategies across 34 distinct
   quantitative, ML, kernel, and institutional SMC families (`MEGALODON`, `LORENTZIAN_KNN`, `ALPHATREND`,
   `VUMANCHU_CIPHER`, `NADARAYA_ENV`, `SMC_LIQ_SWEEP`, `ZLSMA_IMPULSE`, `FISHER_EXTREME`, `KAMA_BREAKOUT`,
   `MFI_PIVOT_REV`, plus 24 proven TradingView/Freqtrade engines) on every closed candle.
2. **100% Strictly Causal Online Rolling Adaptation (`0..i` closed bars only — zero lookahead)**:
   At closed bar `i`, updates each engine's `(BUY / SELL)` Empirical-Bayes rolling accuracy & expectancy
   using ONLY virtual paper trades that ALREADY resolved on or before bar `i` (`exit_bar_idx <= i`).
3. **Instant Losing-Engine Quarantine (Circuit Breaker)**: Any engine that hits `>= 2` consecutive losses or
   negative fast EWMA expectancy on the active pair/direction is immediately muted until its causal paper signals recover.
4. **Live Market Regime & 4x Higher-Timeframe Routing**: Routes Trend/Breakout vs. Mean-Reversion/Sweep engines
   automatically by live Kaufman Efficiency Ratio (`ER_16`), `ADX_14`, and 4x HTF structure, requiring `>= 2`
   independent non-collinear engine clusters to agree on every trade.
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
    DEFAULT_NOVA_EXIT,
    GOLD_FX_NOVA_EXIT,
    RANGE_NOVA_EXIT,
    TREND_NOVA_EXIT,
    NovaExitPlan,
    cost_rate_for_asset,
    simulate_nova_candidate_at,
    summarize_nova_signals,
)
from app.quant import engine_lab as E
from app.quant import engine_projects as EP
from app.quant.nfi_freqcore_v12 import _ema, _rolling_mean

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

CLUSTER_MAP: dict[str, str] = {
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
    "SUPERTREND": "SUPERTREND",
    "ST_LIVE": "SUPERTREND",
    "WAVETREND": "WAVETREND",
    "VUMANCHU_CIPHER": "VUMANCHU",
}

ARCH_MAP: dict[str, str] = {
    "MEGALODON": "HYBRID",
    "LORENTZIAN_KNN": "HYBRID",
    "ALPHATREND": "TREND",
    "VUMANCHU_CIPHER": "REVERSAL",
    "NADARAYA_ENV": "REVERSAL",
    "SMC_LIQ_SWEEP": "REVERSAL",
    "ZLSMA_IMPULSE": "TREND",
    "FISHER_EXTREME": "REVERSAL",
    "KAMA_BREAKOUT": "BREAKOUT",
    "MFI_PIVOT_REV": "REVERSAL",
    "RSI2_PB": "REVERSAL",
    "RSI2_P": "REVERSAL",
    "CONNORS": "REVERSAL",
    "BB_RANGE": "REVERSAL",
    "STOCHRSI": "REVERSAL",
    "WILLR": "REVERSAL",
    "WAVETREND": "REVERSAL",
    "CCI": "REVERSAL",
    "ZSCORE": "REVERSAL",
    "DONCHIAN_N": "BREAKOUT",
    "KELTNER_P": "BREAKOUT",
    "SQUEEZE_P": "BREAKOUT",
    "RANGEF": "BREAKOUT",
    "VOLBREAK": "BREAKOUT",
    "QQE": "BREAKOUT",
}

FAMILY_REASON_TR: dict[str, tuple[str, str]] = {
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
    "ALLIGATOR": ("Williams Alligator yukarı açılımı", "Williams Alligator aşağı açılımı"),
    "HULL": ("Hull MA (HMA) ivmeli yukarı dönüşü", "Hull MA (HMA) ivmeli aşağı dönüşü"),
    "CHANDELIER": ("Chandelier ATR direnç kırılımı", "Chandelier ATR destek kırılımı"),
    "DMI": ("ADX/DMI yönlü güç (+DI > -DI) kırılımı", "ADX/DMI yönlü güç (-DI > +DI) kırılımı"),
    "ZSCORE": ("Z-Skoru istatistiksel dengeye yukarı dönüşü", "Z-Skoru istatistiksel dengeye aşağı dönüşü"),
    "KELTNER_P": ("Keltner kanalı + ADX trend kırılımı (AL)", "Keltner kanalı + ADX trend kırılımı (SAT)"),
    "HALFTREND": ("HalfTrend yapısal kanal yukarı geçişi", "HalfTrend yapısal kanal aşağı geçişi"),
    "ICHIMOKU_P": ("Ichimoku bulut onayı ve Tenkan/Kijun kırılımı (AL)", "Ichimoku bulut onayı ve Tenkan/Kijun kırılımı (SAT)"),
    "QQE": ("QQE dinamik RSI volatilite bandı yukarı geçişi", "QQE dinamik RSI volatilite bandı aşağı geçişi"),
    "UTBOT": ("UT Bot dinamik ATR iz süren yukarı kırılımı", "UT Bot dinamik ATR iz süren aşağı kırılımı"),
    "PSAR": ("Parabolic SAR ivmeli trend dönüşü (AL)", "Parabolic SAR ivmeli trend dönüşü (SAT)"),
    "RANGEF": ("Range Filter gürültü-üstü bant kırılımı (AL)", "Range Filter gürültü-altı bant kırılımı (SAT)"),
    "WAVETREND": ("WaveTrend aşırı satım yukarı kesişimi", "WaveTrend aşırı alım aşağı kesişimi"),
    "SSL": ("SSL Kanalı ortalama üstü kırılım", "SSL Kanalı ortalama altı kırılım"),
    "TSMOM": ("Zaman Serisi Momentumu pozitif rejim geçişi", "Zaman Serisi Momentumu negatif rejim geçişi"),
    "SQUEEZE_P": ("Bollinger-Keltner sıkışması yukarı patlaması", "Bollinger-Keltner sıkışması aşağı patlaması"),
    "CCI": ("CCI aşırı satım toparlanması", "CCI aşırı alım reddi"),
    "BB_RANGE": ("Bollinger alt bandından denge dönüşü", "Bollinger üst bandından denge reddi"),
    "DONCHIAN_N": ("Donchian kanal yapısal yukarı kırılımı", "Donchian kanal yapısal aşağı kırılımı"),
    "SUPERTREND": ("Supertrend ATR rejimi yukarı dönüşü", "Supertrend ATR rejimi aşağı dönüşü"),
    "AROON": ("Aroon yeni zirve hakimiyeti kırılımı", "Aroon yeni dip hakimiyeti kırılımı"),
    "RSI2_P": ("Trend içi RSI(2) indirimli geri çekilme onayı", "Düşüş içi RSI(2) tepki reddi onayı"),
    "ROUTER": ("Rejim yönlendirici kurumsal alım kurulumu", "Rejim yönlendirici kurumsal satış kurulumu"),
    "HEIKIN": ("Heikin-Ashi pürüzsüz momentum yukarı dönüşü", "Heikin-Ashi pürüzsüz momentum aşağı dönüşü"),
}


@lru_cache(maxsize=1)
def build_adaptive_50_catalog() -> list[tuple[str, str, str, str, dict[str, Any]]]:
    """
    Builds the 50 orthogonal strategies across 34 distinct families evaluated dynamically at every bar.
    Each entry: `(family_id, cluster_id, name_tr, filter_mode, params)`.
    """
    cat: list[tuple[str, str, str, str, dict[str, Any]]] = [
        ("MEGALODON", "MEGALODON_T", "Megalodon Trend", "raw", {"mode": "thrust", "scale": 1.0, "flt": "ema200"}),
        ("MEGALODON", "MEGALODON_T", "Megalodon Trend", "raw", {"mode": "thrust", "scale": 1.0, "flt": "none"}),
        ("MEGALODON", "MEGALODON_R", "Megalodon Dönüş", "raw", {"mode": "reclaim", "lvl": 24.0, "flt": "none"}),
        ("LORENTZIAN_KNN", "LORENTZIAN", "Lorentzian ML (K-NN)", "raw", {"k": 8, "vote": 3, "flt": "ema200"}),
        ("LORENTZIAN_KNN", "LORENTZIAN", "Lorentzian ML (K-NN)", "raw", {"k": 8, "vote": 4, "flt": "none"}),
        ("ALPHATREND", "ALPHATREND", "AlphaTrend (ATR-RSI)", "raw", {"per": 14, "mult": 1.5, "flt": "ema200"}),
        ("ALPHATREND", "ALPHATREND", "AlphaTrend (ATR-RSI)", "raw", {"per": 14, "mult": 1.5, "flt": "none"}),
        ("VUMANCHU_CIPHER", "VUMANCHU", "VuManChu Market Cipher", "raw", {"lvl": 44.0, "mfi_len": 45, "flt": "ema200"}),
        ("VUMANCHU_CIPHER", "VUMANCHU", "VuManChu Market Cipher", "raw", {"lvl": 44.0, "mfi_len": 45, "flt": "none"}),
        ("NADARAYA_ENV", "NADARAYA_ENV", "Nadaraya-Watson Çekirdek", "raw", {"mult": 1.80, "flt": "none"}),
        ("NADARAYA_ENV", "NADARAYA_ENV", "Nadaraya-Watson Çekirdek", "ema200", {"mult": 1.80, "flt": "none"}),
        ("SMC_LIQ_SWEEP", "SMC_LIQ_SWEEP", "SMC Likidite Süpürmesi", "raw", {"lb": 14, "flt": "none"}),
        ("SMC_LIQ_SWEEP", "SMC_LIQ_SWEEP", "SMC Likidite Süpürmesi", "ema200", {"lb": 14, "flt": "none"}),
        ("ZLSMA_IMPULSE", "ZLSMA_IMPULSE", "Zero-Lag LSMA İvme", "raw", {"flt": "none"}),
        ("ZLSMA_IMPULSE", "ZLSMA_IMPULSE", "Zero-Lag LSMA İvme", "ema200", {"flt": "none"}),
        ("FISHER_EXTREME", "FISHER_EXTREME", "Ehlers Fisher Dönüşü", "raw", {"flt": "none"}),
        ("FISHER_EXTREME", "FISHER_EXTREME", "Ehlers Fisher Dönüşü", "ema200", {"flt": "none"}),
        ("KAMA_BREAKOUT", "KAMA_BREAKOUT", "Kaufman KAMA Kırılımı", "raw", {"flt": "none"}),
        ("KAMA_BREAKOUT", "KAMA_BREAKOUT", "Kaufman KAMA Kırılımı", "ema200", {"flt": "none"}),
        ("MFI_PIVOT_REV", "MFI_PIVOT_REV", "Para Akışı & Bollinger", "raw", {"flt": "none"}),
        ("MFI_PIVOT_REV", "MFI_PIVOT_REV", "Para Akışı & Bollinger", "ema200", {"flt": "none"}),
    ]

    core_specs: list[tuple[str, dict[str, Any]]] = [
        ("SUPERTREND", {}),
        ("HALFTREND", {"amp": 3, "flt": "none"}),
        ("CHANDELIER", {"len": 22, "mult": 2.0, "flt": "none"}),
        ("UTBOT", {"a": 2.0, "c": 10, "flt": "none"}),
        ("ICHIMOKU_P", {"t": 9, "k": 26, "s": 52}),
        ("ALLIGATOR", {"scale": 1.2, "flt": "none"}),
        ("HULL", {"len": 34, "flt": "none"}),
        ("SSL", {"len": 15, "flt": "none"}),
        ("AROON", {"len": 20, "flt": "none"}),
        ("PSAR", {"step": 0.02, "max": 0.2, "flt": "none"}),
        ("TSMOM", {"len": 100, "flt": "none"}),
        ("SQUEEZE_P", {"bb": 2.0, "kc": 1.5}),
        ("RANGEF", {"per": 50, "mult": 2.0, "flt": "none"}),
        ("KELTNER_P", {"mult": 1.5, "adx": 20}),
        ("QQE", {"rsi": 14, "sf": 5, "factor": 3.0, "flt": "none"}),
        ("DONCHIAN_N", {"n": 20}),
        ("RSI2_P", {"lvl": 8}),
        ("BB_RANGE", {}),
        ("ZSCORE", {"n": 30, "k": 2.3, "flt": "none"}),
        ("CCI", {"len": 14, "lvl": 150}),
        ("WAVETREND", {"lvl": 53, "flt": "none"}),
        ("HEIKIN", {}),
        ("DMI", {}),
        ("ROUTER", {}),
    ]
    all_names = {**{k: v[0] for k, v in E.FAMILIES.items()}, **{k: v[0] for k, v in EP.PROJECTS.items()}}
    for fid, prm in core_specs:
        tr_name = str(all_names.get(fid, fid))
        cl = CLUSTER_MAP.get(fid, fid)
        cat.append((fid, cl, tr_name, "ema200", prm))
        if ARCH_MAP.get(fid) == "REVERSAL":
            cat.append((fid, cl, tr_name, "raw", prm))
    return cat


def compute_catalog_signal_matrix(x: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized causal evaluation of all 50 strategies across bars `0..n-1`."""
    cat = build_adaptive_50_catalog()
    c, e50, e200 = x["c"], x["ema50"], x["ema200"]
    n = len(c)
    bull_reg = (c > e200) & (e50 >= e200 * 0.998)
    bear_reg = (c < e200) & (e50 <= e200 * 1.002)
    m_cnt = len(cat)
    sig_mat = np.zeros((m_cnt, n), dtype=np.int8)
    sl_vec = np.zeros(m_cnt, dtype=np.float64)

    for m_idx, (fid, _cl_id, _tr_name, fmode, prm) in enumerate(cat):
        s_a, sl_d = evaluate_premier_or_lab_family(x, fid, (-1, 1), prm)
        if fmode == "ema200":
            s_a = np.where((s_a == 1) & ~bull_reg, 0, s_a)
            s_a = np.where((s_a == -1) & ~bear_reg, 0, s_a)
        sig_mat[m_idx] = np.clip(s_a, -1, 1).astype(np.int8)
        sl_vec[m_idx] = float(sl_d or 1.8) * 1.05
    return sig_mat, sl_vec


def is_friday_preclose_noncrypto(bar_ts: int, asset_group: str, nova_tf: str) -> bool:
    """Prevents opening fresh 15m/30m/1h intraday trades right into the 48-hour weekend gap on Gold/FX/Indices."""
    if asset_group == "CRYPTO" or nova_tf == "4h":
        return False
    wd = ((bar_ts // 86400) + 3) % 7  # Mon=0 .. Fri=4, Sat=5, Sun=6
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
            f"{tf} grafiğinde komisyon/spread gürültüsünü önlemek için doğrulanmış 15dk NOVA adaptif motoru yansıtılıyor",
        )
    if tf == "2h":
        return "4h", True, "2sa grafiğinde doğrulanmış 4sa NOVA adaptif makro motoru aktif"
    if tf in ("1d", "1w"):
        return "4h", True, "Günlük grafikte doğrulanmış 4sa NOVA adaptif makro motoru aktif"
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
    return {"engine_id": "NOVA", "engine_version": "NOVA_ADAPTIVE_V2", "slots": {}, "pair_slots": {}, "group_priors": {}}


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


def get_slot_config(symbol: str, asset_group: str, nova_tf: str) -> dict[str, Any]:
    reg = load_nova_registry()
    pair_slots = reg.get("pair_slots") or {}
    pair_key = f"{symbol}|{nova_tf}"
    if pair_key in pair_slots:
        return pair_slots[pair_key]
    slots = reg.get("slots") or {}
    group_key = f"{asset_group}|{nova_tf}"
    if group_key in slots:
        return slots[group_key]
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    return {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": f"{symbol} · {tf_tr} Dinamik 50-Motor Üst Beyni",
        "specialists": [],
        "evidence": {},
    }


def _get_prior_arrays(symbol: str, asset_group: str, nova_tf: str, m_cnt: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    reg = load_nova_registry()
    if asset_group != "CRYPTO":
        pp = (reg.get("pair_priors") or {}).get(f"{symbol}|{nova_tf}")
        if pp and len(pp.get("pw", [])) == m_cnt:
            return (
                np.asarray(pp["pw"], dtype=np.float64),
                np.asarray(pp["pl"], dtype=np.float64),
                np.asarray(pp["pgp"], dtype=np.float64),
                np.asarray(pp["pgl"], dtype=np.float64),
            )
    priors = (reg.get("group_priors") or {}).get(f"{asset_group}|{nova_tf}")
    if priors and len(priors.get("pw", [])) == m_cnt:
        return (
            np.asarray(priors["pw"], dtype=np.float64),
            np.asarray(priors["pl"], dtype=np.float64),
            np.asarray(priors["pgp"], dtype=np.float64),
            np.asarray(priors["pgl"], dtype=np.float64),
        )
    # Neutral balanced fallback prior when running standalone synthetic unit tests
    return (
        np.full((m_cnt, 2), 1.80, dtype=np.float64),
        np.full((m_cnt, 2), 1.40, dtype=np.float64),
        np.full((m_cnt, 2), 1.50, dtype=np.float64),
        np.full((m_cnt, 2), 1.15, dtype=np.float64),
    )


_CACHE_LOCK = threading.Lock()
_SERIES_LRU_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_MAX_SERIES_CACHE = 48


def _bars_fingerprint(closed_bars: Sequence[dict[str, Any]]) -> tuple[Any, ...]:
    n = len(closed_bars)
    if n == 0:
        return (0,)
    mid = closed_bars[n // 2]
    tail = closed_bars[-1]
    q3 = closed_bars[(3 * n) // 4]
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
    exit_plan: NovaExitPlan = DEFAULT_NOVA_EXIT,
) -> dict[str, Any]:
    """
    Evaluates all 50 strategies across 34 distinct families causally across `closed_bars`,
    dynamically updating every engine's weight, quarantining cold engines, and routing by live market regime.
    Every decision at index `i` uses ONLY `closed_bars[0..i]`.
    """
    asset_group = resolve_asset_group(symbol, asset_class)
    slot = get_slot_config(symbol, asset_group, nova_tf)
    tf_sec = TF_SEC_MAP.get(nova_tf, 3600)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    n = len(closed_bars)

    if n < NOVA_WARMUP_BARS + 2:
        return {
            "asset_group": asset_group,
            "timeframe": nova_tf,
            "council_title_tr": f"{symbol} · {tf_tr} Dinamik Adaptif Üst Beyin",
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
                "summary_tr": f"{tf_tr} adaptif motoru için en az {NOVA_WARMUP_BARS + 2} kapanmış mum gerekiyor ({n} mevcut).",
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

    cost_rate = cost_rate_for_asset(symbol, asset_class)
    skip_dead_hours = (asset_group != "CRYPTO") and (nova_tf in ("15m", "30m", "1h"))
    cat = build_adaptive_50_catalog()
    m_cnt = len(cat)

    x = E.indicators(closed_bars)
    t_arr, o, h, lo, c, atr, adx, rsi14, e50, e200 = (
        x["t"],
        x["o"],
        x["h"],
        x["lo"],
        x["c"],
        x["atr"],
        x["adx"],
        x["rsi14"],
        x["ema50"],
        x["ema200"],
    )

    e20 = _ema(c, 20)
    e_htf = _ema(c, 240 if nova_tf in ("15m", "30m") else 200)
    e_htf_f = _ema(c, 80 if nova_tf in ("15m", "30m") else 60)
    atr_s = np.maximum(np.nan_to_num(atr, nan=1e-6), 1e-9)
    clv = (c - lo) / np.maximum(h - lo, 1e-9)
    ext20 = (c - e20) / atr_s
    chg16 = np.abs(c - np.nan_to_num(_prev(c, 16), nan=c[0]))
    path16 = _rolling_mean(np.abs(c - np.nan_to_num(_prev(c, 1), nan=c[0])), 16) * 16.0
    er16 = np.clip(chg16 / np.maximum(path16, 1e-9), 0.0, 1.0)
    htf_slope = (e_htf_f - np.nan_to_num(_prev(e_htf_f, 6), nan=e_htf_f[0])) / (6.0 * atr_s)

    sig_mat, sl_vec = compute_catalog_signal_matrix(x)
    is_crypto = asset_group == "CRYPTO"
    if not is_crypto:
        tf_sl_scale = 1.22 if nova_tf == "15m" else (1.12 if nova_tf == "30m" else 1.02)
        sl_vec = sl_vec * tf_sl_scale

    # Precompute strictly causal virtual paper trade outcomes bucketed by `exit_bar_idx` (zero lookahead!)
    events_at: list[list[tuple[int, int, float]]] = [[] for _ in range(n)]
    for m_idx in range(m_cnt):
        s_row = sig_mat[m_idx]
        sl_m = float(sl_vec[m_idx])
        nz = np.flatnonzero(s_row[NOVA_WARMUP_BARS : n - 1]) + NOVA_WARMUP_BARS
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
                int(s_row[j]),
                sl_m,
                x,
                timeframe=nova_tf,
                cost_rate=cost_rate,
                decimals=decimals,
                exit_plan=TREND_NOVA_EXIT if is_crypto else GOLD_FX_NOVA_EXIT,
                warmup_bars=NOVA_WARMUP_BARS,
            )
            if sim_v is None or not sim_v["resolved"] or sim_v["exit_bar_idx"] is None:
                continue
            ex_idx = int(sim_v["exit_bar_idx"])
            b_m = ex_idx
            if ex_idx < n:
                events_at[ex_idx].append((m_idx, 0 if int(s_row[j]) == 1 else 1, float(sim_v["net_r"])))

    pw, pl, pgp, pgl = _get_prior_arrays(symbol, asset_group, nova_tf, m_cnt)
    ew_win = np.copy(pw)
    ew_los = np.copy(pl)
    ew_gp = np.copy(pgp)
    ew_gl = np.copy(pgl)
    fast_r = np.zeros((m_cnt, 2), dtype=np.float64)
    streak_l = np.zeros((m_cnt, 2), dtype=np.int32)
    res_n = np.zeros((m_cnt, 2), dtype=np.int32)

    signals: list[dict[str, Any]] = []
    busy_until_idx = -1
    last_veto_tr = ""

    for i in range(NOVA_WARMUP_BARS, n):
        # 1. Strictly causal online learning from paper trades that closed ON bar `i`
        for m_idx, s_idx, nr in events_at[i]:
            res_n[m_idx, s_idx] += 1
            is_w = nr > 0
            streak_l[m_idx, s_idx] = 0 if is_w else (streak_l[m_idx, s_idx] + 1)
            ew_win[m_idx, s_idx] = ew_win[m_idx, s_idx] * 0.92 + (1.0 if is_w else 0.0)
            ew_los[m_idx, s_idx] = ew_los[m_idx, s_idx] * 0.92 + (0.0 if is_w else 1.0)
            ew_gp[m_idx, s_idx] = ew_gp[m_idx, s_idx] * 0.92 + (nr if is_w else 0.0)
            ew_gl[m_idx, s_idx] = ew_gl[m_idx, s_idx] * 0.92 + (-nr if not is_w else 0.0)
            fast_r[m_idx, s_idx] = fast_r[m_idx, s_idx] * 0.76 + nr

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
                    last_veto_tr = "Gece seans geçişi (22:00–04:00 UTC düşük likidite / yüksek spread koruması)"
                continue
        if is_friday_preclose_noncrypto(bar_ts, asset_group, nova_tf):
            if i == n - 1:
                last_veto_tr = "Cuma kapanış / hafta sonu boşluk (gap) koruması devrede"
            continue

        htf_bull = bool((c[i] > e_htf[i]) and (e_htf_f[i] > e_htf[i] * 1.001) and (htf_slope[i] > 0.03))
        htf_bear = bool((c[i] < e_htf[i]) and (e_htf_f[i] < e_htf[i] * 0.999) and (htf_slope[i] < -0.03))
        adx_val = float(adx[i]) if math.isfinite(adx[i]) else 20.0
        er_val = float(er16[i])
        is_trend = (er_val >= 0.27) or (adx_val >= 24.0)

        side_cls: dict[int, dict[str, tuple[float, str, str, float, float, float]]] = {1: {}, -1: {}}
        side_fresh = {1: False, -1: False}
        quarantined_hits = 0

        for m_idx, (fid, cl_id, tr_name, _fmode, _prm) in enumerate(cat):
            v_now = int(sig_mat[m_idx, i])
            v_prev = int(sig_mat[m_idx, i - 1]) if i > NOVA_WARMUP_BARS else 0
            side = v_now if v_now != 0 else v_prev
            if side == 0 or v_now == -side:
                continue
            s_idx = 0 if side == 1 else 1
            if streak_l[m_idx, s_idx] >= 2 or fast_r[m_idx, s_idx] < -0.15:
                quarantined_hits += 1
                continue
            wr_est = float(ew_win[m_idx, s_idx] / max(ew_win[m_idx, s_idx] + ew_los[m_idx, s_idx], 1e-9))
            pf_est = float(ew_gp[m_idx, s_idx] / max(ew_gl[m_idx, s_idx], 0.25))
            min_wr_gate = 0.548 if is_crypto else 0.555
            min_pf_gate = 1.19 if is_crypto else 1.24
            if wr_est < min_wr_gate or pf_est < min_pf_gate:
                quarantined_hits += 1
                continue

            arch = ARCH_MAP.get(fid, "TREND")
            if is_trend:
                reg_m = 1.22 if arch in ("TREND", "BREAKOUT", "HYBRID") else 0.92
            else:
                reg_m = 1.28 if arch in ("REVERSAL", "HYBRID") else 0.78
            fr_m = 1.0 if v_now == side else 0.82
            w = wr_est * min(pf_est, 3.2) * math.log1p(2.0 + int(res_n[m_idx, s_idx])) * reg_m * fr_m
            if v_now == side:
                side_fresh[side] = True
            if cl_id not in side_cls[side] or w > side_cls[side][cl_id][0]:
                side_cls[side][cl_id] = (w, fid, tr_name, float(sl_vec[m_idx]), round(wr_est * 100.0, 1), round(pf_est, 2))

        best_side = 0
        best_sc = 0.0
        best_list: list[tuple[float, str, str, float, float, float]] = []
        best_aligned = True
        min_req_clusters = 3 if consensus_only else 2

        for side in (1, -1):
            if not side_fresh[side]:
                continue
            cls = side_cls[side]
            if len(cls) < min_req_clusters:
                if i == n - 1 and len(cls) == 1:
                    only_name = list(cls.values())[0][2]
                    last_veto_tr = f"Tek motor ({only_name}) tetikledi — tek motora bağımlılık kilidi gereği 2. bağımsız motor onayı bekleniyor"
                continue
            sc = sum(v[0] for v in cls.values())
            opp = sum(v[0] for v in side_cls[-side].values())
            if opp > 0.22 * sc:
                if i == n - 1:
                    last_veto_tr = "Aktif motorlar arasında yön ayrışması var — net uzlaşı bekleniyor"
                continue
            aligned_htf = (side == 1 and not htf_bear) or (side == -1 and not htf_bull)
            if not aligned_htf:
                c_lim = 0.65 if is_crypto else 0.75
                if side == 1 and ext20[i] > -c_lim:
                    if i == n - 1:
                        last_veto_tr = "Üst zaman dilimi düşüş trendinde erken dip alımı engellendi"
                    continue
                if side == -1 and ext20[i] < c_lim:
                    if i == n - 1:
                        last_veto_tr = "Üst zaman dilimi yükseliş trendinde erken tepe satışı engellendi"
                    continue
            if side == 1 and (clv[i] < 0.42 or ext20[i] > 2.15):
                if i == n - 1:
                    last_veto_tr = "Mum kapanış gücü (CLV) zayıf veya aşırı uzamış tepede alım engellendi"
                continue
            if side == -1 and (clv[i] > 0.58 or ext20[i] < -2.15):
                if i == n - 1:
                    last_veto_tr = "Mum kapanış gücü (CLV) alıcı lehine veya aşırı satılmış dipte satış engellendi"
                continue
            if sc > best_sc:
                best_side = side
                best_sc = sc
                best_list = sorted(cls.values(), key=lambda z: -z[0])
                best_aligned = aligned_htf

        if best_side == 0:
            if i == n - 1 and not last_veto_tr and quarantined_hits > 0:
                last_veto_tr = f"Son mumda zayıf performanslı {quarantined_hits} motor karantina filtresiyle susturuldu"
            continue

        sl_mult = float(np.mean([z[3] for z in best_list[:3]]))
        active_plan = (TREND_NOVA_EXIT if (best_aligned and is_trend) else RANGE_NOVA_EXIT) if is_crypto else GOLD_FX_NOVA_EXIT
        sim = simulate_nova_candidate_at(
            i,
            best_side,
            sl_mult,
            x,
            timeframe=nova_tf,
            cost_rate=cost_rate,
            decimals=decimals,
            exit_plan=active_plan,
            warmup_bars=NOVA_WARMUP_BARS,
        )
        if sim is None:
            if i == n - 1:
                last_veto_tr = "Komisyon/spread maliyeti TP1 hedefinin %15'ini aştığı için dar marjlı kurulum elendi"
            continue

        if sim["exit_bar_idx"] is not None:
            busy_until_idx = int(sim["exit_bar_idx"])
        elif sim["outcome"] == "OPEN" and (i + 1 < n):
            busy_until_idx = n
        else:
            busy_until_idx = i

        lead_fam = best_list[0][1]
        confirmed_fams = [z[2] for z in best_list[:4]]
        r_pair = FAMILY_REASON_TR.get(lead_fam, (f"{lead_fam} yukarı kırılım onayı", f"{lead_fam} aşağı kırılım onayı"))
        base_reason = r_pair[0] if best_side == 1 else r_pair[1]
        regime_tag_tr = "Trend İvme Rejimi" if (best_aligned and is_trend) else "Değer / Dönüş Rejimi"
        avg_wr = float(np.mean([z[4] for z in best_list[:3]]))
        score = min(99.0, round(62.0 + 0.35 * avg_wr + min(12.0, len(best_list) * 3.2), 1))

        dir_tr = "AL" if best_side == 1 else "SAT"
        coalition_tr = " + ".join(confirmed_fams[:3])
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
                "id": f"nova2-{symbol}-{nova_tf}-{bar_ts}",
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
                "tp1_r": active_plan.tp1_r,
                "tp2_r": active_plan.tp2_r,
                "cost_r": sim["cost_r"],
                "score": score,
                "specialist": lead_fam,
                "specialist_label_tr": coalition_tr,
                "confirmed_specialists": confirmed_fams,
                "is_consensus": len(best_list) >= 3,
                "tp1_hit": bool(sim["tp1_hit"]),
                "outcome": oc,
                "outcome_label_tr": oc_tr,
                "realized_r": round(nr, 3),
                "exit_reason": sim["exit_reason"],
                "resolved_ts": (int(sim["exit_ts"]) + tf_sec) if sim["exit_ts"] is not None else None,
                "reason_tr": (
                    f"✦ NOVA v2 {tf_tr} {dir_tr} · ★ {len(best_list)} Motor Uzlaşısı ({coalition_tr}) · "
                    f"{base_reason} · {regime_tag_tr} (Canlı Havuz İsabeti %{avg_wr:.0f}, ADX {adx_val:.0f})"
                ),
            }
        )

    # Build live top-ranked dynamic specialists snapshot at the latest closed bar `last_i`!
    last_i = n - 1
    live_ranked: list[tuple[float, dict[str, Any]]] = []
    quarantined_total = 0
    active_total = 0
    seen_fams: set[str] = set()
    candidates_meta: list[tuple[float, str, str, float, float]] = []

    for m_idx, (fid, _cl_id, tr_name, _fmode, _prm) in enumerate(cat):
        best_m_wr = 0.0
        best_m_pf = 0.0
        best_m_sc = -1.0
        is_q = True
        for s_idx in (0, 1):
            if streak_l[m_idx, s_idx] >= 2 or fast_r[m_idx, s_idx] < -0.15:
                continue
            wr_e = float(ew_win[m_idx, s_idx] / max(ew_win[m_idx, s_idx] + ew_los[m_idx, s_idx], 1e-9))
            pf_e = float(ew_gp[m_idx, s_idx] / max(ew_gl[m_idx, s_idx], 0.25))
            if wr_e >= (0.548 if is_crypto else 0.555) and pf_e >= (1.19 if is_crypto else 1.24):
                is_q = False
                sc_e = wr_e * min(pf_e, 3.5) * math.log1p(2.0 + int(res_n[m_idx, s_idx]))
                if sc_e > best_m_sc:
                    best_m_sc = sc_e
                    best_m_wr = round(wr_e * 100.0, 1)
                    best_m_pf = round(pf_e, 2)
        if is_q:
            quarantined_total += 1
        else:
            active_total += 1
            candidates_meta.append((best_m_sc, fid, tr_name, best_m_wr, best_m_pf))

    for sc_e, fid, tr_name, wr_pct, pf_v in sorted(candidates_meta, key=lambda z: -z[0]):
        if fid in seen_fams:
            continue
        seen_fams.add(fid)
        live_ranked.append(
            (
                sc_e,
                {
                    "family": fid,
                    "name_tr": f"{tr_name} (%{wr_pct:.0f})",
                    "ema200_gate": False,
                    "oos": {"wr": wr_pct, "pf": pf_v},
                },
            )
        )
        if len(live_ranked) == 6:
            break

    dynamic_specialists = [item[1] for item in live_ranked] or (slot.get("specialists") or [])

    c_last = float(c[last_i])
    e50_last = float(e50[last_i])
    e200_last = float(e200[last_i])
    adx_last = float(adx[last_i]) if math.isfinite(adx[last_i]) else 0.0
    rsi_last = float(rsi14[last_i]) if math.isfinite(rsi14[last_i]) else 50.0
    er_last = float(er16[last_i])

    if (er_last >= 0.27 or adx_last >= 24.0) and c_last > e50_last:
        trend_tr = f"Trend Genişlemesi · Boğa (ER {er_last:.2f})"
    elif (er_last >= 0.27 or adx_last >= 24.0) and c_last < e50_last:
        trend_tr = f"Trend Genişlemesi · Ayı (ER {er_last:.2f})"
    elif c_last >= e200_last:
        trend_tr = f"Yatay Değer / Ortalamaya Dönüş · Boğa Eğilimli (ER {er_last:.2f})"
    else:
        trend_tr = f"Yatay Değer / Ortalamaya Dönüş · Ayı Eğilimli (ER {er_last:.2f})"

    spec_names_tr = ", ".join(str(s.get("name_tr") or s["family"]) for s in dynamic_specialists[:4])
    open_sig = next((s for s in reversed(signals) if s["outcome"] == "OPEN"), None)
    if open_sig is not None:
        badge_tr = f"🟢 Aktif {tf_tr} Uzlaşı ({'AL' if open_sig['direction'] == 'BUY' else 'SAT'})"
        summary_tr = (
            f"Aktif Çoklu-Motor {'AL' if open_sig['direction'] == 'BUY' else 'SAT'} ({open_sig['specialist_label_tr']}) · "
            f"Giriş {open_sig['entry_price']} · Stop {open_sig['sl_price']} · TP1 {open_sig['tp1_price']} "
            f"({active_total}/50 motor formda, {quarantined_total} karantinada)"
        )
    elif last_veto_tr:
        badge_tr = f"🛡️ Dinamik Kalkan ({active_total} Aktif / {quarantined_total} Karantina)"
        summary_tr = f"{last_veto_tr} · Rejim: {trend_tr}"
    else:
        badge_tr = f"🧠 50 Motor Canlı Tarıyor ({active_total} Formda)"
        summary_tr = (
            f"Rejim: {trend_tr} · En formda motorlar: {spec_names_tr} "
            f"({quarantined_total} zayıf motor otomatik devreden çıkarıldı; en az 2 bağımsız motor uzlaşısı bekleniyor)"
        )

    result = {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": f"{symbol} · {tf_tr} Öz-Adaptif 50-Motor Üst Beyni",
        "specialists_meta": dynamic_specialists,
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
