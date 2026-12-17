"""
NOVA V4 (`NOVA_CORTEX_V4`) — Non-Blocking, High-Density, AI Failure-Diagnosing & Self-Adapting Multi-Engine System.

Key Capabilities (100% Closed-Bar Causal, Zero Lookahead):
  1. **Non-Blocking Independent Signal Emission**:
     Active `OPEN` trades never mute subsequent closed candles. Every closed candle is evaluated independently
     with clean geometric dedup spacing (`2-3` bars same-side, `1` bar instant opposite-side reversal).
  2. **Deep Bidirectional Multi-Archetype Bench (`6 AL + 6 SAT = 12` Specialists per Pair & Timeframe)**:
     Combines Responsive Wave/Continuation (`WAVE_PULLBACK`, `ST_WAVE_FLIP`, `ALPHATREND`, `MEGALODON`, `LORENTZIAN_KNN`),
     Liquidity-Sweep/Kernel Reversion (`SMC_LIQ_SWEEP`, `NADARAYA_ENV`, `VUMANCHU_CIPHER`, `FISHER_EXTREME`, `MFI_PIVOT_REV`),
     and Breakout/Momentum specialists across 37 distinct families with orthogonal clustering (`STRICT_CLUSTER`).
  3. **Closed-Loop Causal AI Failure-Pathology Cortex (`ai_postmortem.py`)**:
     Analyzes every resolved `SL_HIT` (`TP1_GIVEBACK`, `WICK_STOP_SWEEP`, `CHOP_WHIPSAW`, `COUNTER_WAVE_CRUSH`,
     `ENGINE_DRIFT`) strictly at `exit_bar_idx <= i` and applies **density-preserving dynamic adaptations**:
       - `TP1_GIVEBACK`       -> Switches to `AI_FAST_HARVEST` (`+0.80R` 68% quick profit bank + `+0.18R` lock).
       - `WICK_STOP_SWEEP`    -> Widens causal `SL` ATR buffer (`1.16x`) to survive stop-hunt wicks.
       - `CHOP_WHIPSAW`       -> Boosts Liquidity-Sweep & Kernel Mean-Reversion (`1.32x`) over raw breakouts.
       - `COUNTER_WAVE_CRUSH` -> Boosts Wave-Pullback & Continuation (`1.32x`) aligned with `Supertrend(2.4)`.
       - `ENGINE_DRIFT`       -> Benches 2-loss cold specialist and promotes top healthy reserve specialist.
  4. **5-Pillar Microstructure Context**:
     Causal Parent-HTF Structure (`15m->1h`, `30m->4h`, `1h->4h`), Crypto Taker CVD + Funding/OI,
     Gold/FX London-NY Killzone + Live Macro News Shield (`news_risk.py`), and Bayesian Ledger Weights.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import time
from typing import Any, Optional, Sequence

import numpy as np

from app.nova.adaptive_weights import resolve_specialist_weight
from app.nova.ai_postmortem import (
    PATHOLOGY_LABELS_TR,
    classify_failure_pathology,
    family_archetype,
    summarize_signals_pathology,
)
from app.nova.premier_engines import _prev, evaluate_premier_or_lab_family
from app.nova.simulator import (
    DEFAULT_NOVA_EXIT,
    MEAN_REV_FAMILIES,
    NovaExitPlan,
    cost_rate_for_asset,
    describe_v2_exit_matrix_tr,
    select_nova_exit_plan,
    simulate_nova_candidate_at,
    summarize_nova_signals,
)
from app.quant import engine_lab as E
from app.quant.crypto_orderflow import (
    compute_asia_and_killzone_arrays,
    compute_kline_taker_cvd_arrays,
    derivatives_store,
    evaluate_crypto_derivatives_veto,
    extract_taker_buy_array,
)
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

PARENT_HTF_MAP: dict[str, str] = {
    "15m": "1h",
    "30m": "4h",
    "1h": "4h",
    "4h": "4h",
}

TF_LABELS_TR: dict[str, str] = {
    "15m": "15dk",
    "30m": "30dk",
    "1h": "1sa",
    "2h": "2sa",
    "4h": "4sa",
}

# Orthogonal Dimension Clusters so collinear MAs or ATR trails never double-count as fake 2-engine consensus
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
    "ST_WAVE_FLIP": "ST_WAVE",
    "WAVE_PULLBACK": "WAVE_PB",
    "ALPHATREND": "ALPHATREND",
    "MEGALODON": "MEGALODON",
    "LORENTZIAN_KNN": "LORENTZIAN",
    "SMC_LIQ_SWEEP": "SMC_SWEEP",
    "NADARAYA_ENV": "NADARAYA",
    "FISHER_EXTREME": "FISHER",
    "KAMA_BREAKOUT": "KAMA",
    "MFI_PIVOT_REV": "MFI_REV",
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

DEFAULT_RESPONSIVE_BENCH: list[dict[str, Any]] = [
    {"family": "ST_WAVE_FLIP", "name_tr": "Supertrend Dalga Dönüşü", "params": {"mult": 2.0}, "gate": "st_wave", "sl_atr": 1.75},
    {"family": "WAVE_PULLBACK", "name_tr": "Dalga İçi Geri Çekilme (EMA)", "params": {"ema": 20, "tol": 0.38, "adx": 17.5, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.65},
    {"family": "ALPHATREND", "name_tr": "AlphaTrend (ATR-RSI)", "params": {"per": 14, "mult": 1.5, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.80},
    {"family": "MEGALODON", "name_tr": "Megalodon Çoklu-Aralık", "params": {"mode": "thrust", "scale": 1.0, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.80},
    {"family": "SMC_LIQ_SWEEP", "name_tr": "SMC Likidite Süpürmesi", "params": {"lb": 14, "flt": "none"}, "gate": "raw", "sl_atr": 1.65},
    {"family": "NADARAYA_ENV", "name_tr": "Nadaraya-Watson Çekirdek Zarfı", "params": {"mult": 1.80, "flt": "none"}, "gate": "raw", "sl_atr": 1.65},
    {"family": "LORENTZIAN_KNN", "name_tr": "Lorentzian ML (K-NN)", "params": {"k": 8, "vote": 3, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.75},
    {"family": "RANGEF", "name_tr": "Range Filter", "params": {"per": 50, "mult": 2.0, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.80},
]

FAMILY_REASON_TR: dict[str, tuple[str, str]] = {
    "WAVE_PULLBACK": (
        "Trend dalgası içinde EMA20 desteğine geri çekilme ve güçlü alıcı dönüşü",
        "Düşüş dalgası içinde EMA20 direncine tepki ve güçlü satıcı reddi",
    ),
    "ST_WAVE_FLIP": (
        "Supertrend yapısal dalga rejimi yukarı dönüş kırılımı",
        "Supertrend yapısal dalga rejimi aşağı dönüş kırılımı",
    ),
    "MEGALODON": (
        "Megalodon çoklu-aralık Fibonacci kompozit endeksi yukarı rejim kırılımı",
        "Megalodon çoklu-aralık Fibonacci kompozit endeksi aşağı rejim kırılımı",
    ),
    "LORENTZIAN_KNN": (
        "Lorentzian ML (K-NN) 5-boyutlu en yakın komşu + Nadaraya çekirdek AL onayı",
        "Lorentzian ML (K-NN) 5-boyutlu en yakın komşu + Nadaraya çekirdek SAT onayı",
    ),
    "ALPHATREND": (
        "AlphaTrend ATR-RSI dinamik kademeli destek yukarı geçişi",
        "AlphaTrend ATR-RSI dinamik kademeli direnç aşağı geçişi",
    ),
    "VUMANCHU_CIPHER": (
        "VuManChu Market Cipher WaveTrend + pozitif para akışı (MFI) dip dönüşü",
        "VuManChu Market Cipher WaveTrend + negatif para akışı (MFI) tepe reddi",
    ),
    "NADARAYA_ENV": (
        "Nadaraya-Watson rasyonel kuadratik çekirdek alt zarf kurumsal dönüşü",
        "Nadaraya-Watson rasyonel kuadratik çekirdek üst zarf kurumsal reddi",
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
    "ALLIGATOR": ("Williams Alligator çene-diş-dudak yukarı açılımı", "Williams Alligator çene-diş-dudak aşağı açılımı"),
    "HULL": ("Hull Hareketli Ortalama (HMA) ivmeli yukarı dönüşü", "Hull Hareketli Ortalama (HMA) ivmeli aşağı dönüşü"),
    "CHANDELIER": ("Chandelier ATR iz süren direnç kırılımı", "Chandelier ATR iz süren destek kırılımı"),
    "DMI": ("ADX/DMI yönlü güç (+DI > -DI) kırılımı", "ADX/DMI yönlü güç (-DI > +DI) kırılımı"),
    "ZSCORE": ("İstatistiksel Z-Skoru aşırı satım dengeye dönüşü", "İstatistiksel Z-Skoru aşırı alım dengeye dönüşü"),
    "KELTNER": ("Keltner kanalı + ADX volatilite genişlemesi (AL)", "Keltner kanalı + ADX volatilite genişlemesi (SAT)"),
    "KELTNER_P": ("Keltner kanalı + ADX trend kırılımı (AL)", "Keltner kanalı + ADX trend kırılımı (SAT)"),
    "HALFTREND": ("HalfTrend yapısal kanal yukarı geçişi", "HalfTrend yapısal kanal aşağı geçişi"),
    "ICHIMOKU": ("Ichimoku Tenkan/Kijun bulut üstü yukarı kesişimi", "Ichimoku Tenkan/Kijun bulut altı aşağı kesişimi"),
    "ICHIMOKU_P": ("Ichimoku bulut onayı ve Tenkan/Kijun kırılımı (AL)", "Ichimoku bulut onayı ve Tenkan/Kijun kırılımı (SAT)"),
    "QQE": ("QQE dinamik RSI volatilite bandı yukarı geçişi", "QQE dinamik RSI volatilite bandı aşağı geçişi"),
    "UTBOT": ("UT Bot dinamik ATR iz süren yukarı kırılımı", "UT Bot dinamik ATR iz süren aşağı kırılımı"),
    "PSAR": ("Parabolic SAR ivmeli trend dönüşü (AL)", "Parabolic SAR ivmeli trend dönüşü (SAT)"),
    "RANGEF": ("Range Filter gürültü-üstü bant kırılımı (AL)", "Range Filter gürültü-altı bant kırılımı (SAT)"),
    "WAVETREND": ("WaveTrend aşırı satım bölgesi yukarı kesişimi", "WaveTrend aşırı alım bölgesi aşağı kesişimi"),
    "SSL": ("SSL Kanalı yüksek/düşük ortalama üstü kırılım", "SSL Kanalı yüksek/düşük ortalama altı kırılım"),
    "TSMOM": ("Zaman Serisi Momentumu (TSMOM) pozitif rejim geçişi", "Zaman Serisi Momentumu (TSMOM) negatif rejim geçişi"),
    "SQUEEZE": ("Bollinger-Keltner sıkışması yukarı patlaması", "Bollinger-Keltner sıkışması aşağı patlaması"),
    "SQUEEZE_P": ("Bollinger-Keltner volatilite sıkışması çözülümü (AL)", "Bollinger-Keltner volatilite sıkışması çözülümü (SAT)"),
    "CCI": ("CCI trend içi aşırı satım toparlanması", "CCI trend içi aşırı alım reddi"),
    "BB_RANGE": ("Bollinger alt bandından kurumsal denge dönüşü", "Bollinger üst bandından kurumsal denge reddi"),
    "DONCHIAN": ("Donchian 20-mum kanal zirve kırılımı", "Donchian 20-mum kanal dip kırılımı"),
    "DONCHIAN_N": ("Donchian kanal yapısal kırılımı (AL)", "Donchian kanal yapısal kırılımı (SAT)"),
    "TURTLE55": ("Turtle 55-mum makro kanal kırılımı (AL)", "Turtle 55-mum makro kanal kırılımı (SAT)"),
    "SUPERTREND": ("Supertrend ATR rejimi yukarı dönüşü", "Supertrend ATR rejimi aşağı dönüşü"),
    "ST_LIVE": ("Supertrend kurumsal trend dönüşü (AL)", "Supertrend kurumsal trend dönüşü (SAT)"),
    "VORTEX": ("Vortex pozitif akış kesişimi (VI+ > VI-)", "Vortex negatif akış kesişimi (VI- > VI+)"),
    "AROON": ("Aroon yeni zirve hakimiyeti kırılımı", "Aroon yeni dip hakimiyeti kırılımı"),
    "VOLBREAK": ("Larry Williams volatilite aralığı yukarı kopuşu", "Larry Williams volatilite aralığı aşağı kopuşu"),
    "RSI2_PB": ("Trend içi RSI(2) indirimli geri çekilme dönüşü", "Düşüş trendi içi RSI(2) tepki reddi"),
    "RSI2_P": ("Trend içi RSI(2) geri çekilme onayı (AL)", "Düşüş trendi içi RSI(2) tepki onayı (SAT)"),
    "ROUTER": ("Rejim yönlendirici RSI(2) alım kurulumu", "Rejim yönlendirici RSI(2) satış kurulumu"),
    "ELLIOT": ("Elliott Dalga Osilatörü (EWO) indirimli kanal dönüşü", "Elliott Dalga Osilatörü (EWO) aşırı uzama reddi"),
    "HEIKIN": ("Heikin-Ashi pürüzsüz ivme trend dönüşü (AL)", "Heikin-Ashi pürüzsüz ivme trend dönüşü (SAT)"),
    "STOCHRSI": ("Stokastik RSI aşırı satım ivme kesişimi (AL)", "Stokastik RSI aşırı alım ivme kesişimi (SAT)"),
    "CONNORS": ("Connors RSI çoklu-bileşen aşırı satım dönüşü (AL)", "Connors RSI çoklu-bileşen aşırı alım reddi (SAT)"),
}


def causal_supertrend_wave(
    h: np.ndarray, lo: np.ndarray, c: np.ndarray, atr: np.ndarray, mult: float = 2.3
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
    """Evaluates one specialist causally (`0..i`) with responsive wave alignment & anti-exhaustion protection."""
    prm = params or {}
    if family == "ST_WAVE_FLIP":
        prev_st = _prev(st_dir.astype(np.float64), 1)
        s_a = ((st_dir == 1) & (prev_st == -1)).astype(np.int64) - ((st_dir == -1) & (prev_st == 1)).astype(np.int64)
        sl_d = 1.80
    else:
        s_a, sl_d = evaluate_premier_or_lab_family(x, family, (-1, 1), prm)

    c, e50, e200 = x["c"], x["ema50"], x["ema200"]
    atr_safe = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
    ext20 = (c - e20) / atr_safe
    is_mr = family in MEAN_REV_FAMILIES

    if gate_mode == "st_wave" or (not is_mr and gate_mode != "ema200"):
        # Trend/breakout/pullback engines MUST ride with the active Supertrend(2.0) wave (zero counter-wave suicide!)
        s_a = np.where((s_a == 1) & (st_dir != 1), 0, s_a)
        s_a = np.where((s_a == -1) & (st_dir != -1), 0, s_a)
    elif gate_mode == "ema200":
        s_a = np.where((s_a == 1) & ~(c > e200), 0, s_a)
        s_a = np.where((s_a == -1) & ~(c < e200), 0, s_a)
    else:
        # Mean-rev/sweep in raw mode: either wave-aligned dip/rally OR genuine climax stretch
        climax_hi = (ext20 >= 1.40) | (ext50 >= 1.95) | (rsi_s >= 67.5)
        climax_lo = (ext20 <= -1.40) | (ext50 <= -1.95) | (rsi_s <= 32.5)
        s_a = np.where((s_a == 1) & (st_dir != 1) & ~climax_lo, 0, s_a)
        s_a = np.where((s_a == -1) & (st_dir != -1) & ~climax_hi, 0, s_a)

    if is_mr:
        s_a = np.where((s_a == 1) & (clv < 0.38), 0, s_a)
        s_a = np.where((s_a == -1) & (clv > 0.62), 0, s_a)
    else:
        # Measure trend exhaustion vs fast EMA20 so legitimate EMA20 pullbacks inside big trends fire cleanly!
        exhausted_top = ((ext20 > 1.95) & (ext50 > 2.40)) | (rsi_s > 72.5) | (clv < 0.32)
        exhausted_bot = ((ext20 < -1.95) & (ext50 < -2.40)) | (rsi_s < 27.5) | (clv > 0.68)
        s_a = np.where((s_a == 1) & exhausted_top, 0, s_a)
        s_a = np.where((s_a == -1) & exhausted_bot, 0, s_a)

    return s_a.astype(np.int8), float(sl_d or 1.75)


def is_friday_preclose_noncrypto(bar_ts: int, asset_group: str, nova_tf: str) -> bool:
    if asset_group == "CRYPTO" or nova_tf == "4h":
        return False
    wd = ((bar_ts // 86400) + 3) % 7
    hr = (bar_ts // 3600) % 24
    return (wd == 4 and hr >= 20) or wd in (5, 6)


def resolve_nova_timeframe(requested_tf: str) -> tuple[str, bool, Optional[str]]:
    tf = str(requested_tf or "1h").strip().lower()
    if tf in NOVA_SUPPORTED_TFS:
        return tf, False, None
    if tf in ("1m", "3m", "5m", "10m"):
        return (
            "15m",
            True,
            f"{tf} grafiğinde komisyon/spread gürültüsünü önlemek için doğrulanmış 15dk NOVA V4 motoru yansıtılıyor",
        )
    if tf == "2h":
        return "4h", True, "2sa grafiğinde doğrulanmış 4sa NOVA V4 makro swing motoru aktif"
    if tf in ("1d", "1w"):
        return "4h", True, "Günlük grafikte doğrulanmış 4sa NOVA V4 makro swing motoru aktif"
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
    return {"engine_id": "NOVA", "engine_version": "NOVA_CORTEX_V4", "slots": {}, "pair_slots": {}}


def reload_nova_registry() -> dict[str, Any]:
    load_nova_registry.cache_clear()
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
        item: dict[str, Any] = {"time": ts, "open": o, "high": h, "low": lo, "close": c, "volume": v}
        tb = b.get("taker_buy_vol")
        if tb is not None:
            try:
                tb_f = float(tb)
                if math.isfinite(tb_f) and tb_f >= 0.0:
                    item["taker_buy_vol"] = tb_f
            except (TypeError, ValueError):
                pass
        by_ts[ts] = item
    return [by_ts[k] for k in sorted(by_ts)]


def get_slot_config(symbol: str, asset_group: str, nova_tf: str) -> dict[str, Any]:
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
    lb = [{**d, "side": 1} for d in DEFAULT_RESPONSIVE_BENCH[:6]]
    sb = [{**d, "side": -1} for d in DEFAULT_RESPONSIVE_BENCH[:6]]
    return {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": f"{symbol} · {tf_tr} Çift Yönlü (6 AL + 6 SAT) AI Konseyi",
        "long_book": lb,
        "short_book": sb,
        "specialists": lb[:3] + sb[:3],
        "evidence": {},
    }


def _resample_completed_htf_bars(
    closed_bars: Sequence[dict[str, Any]],
    ltf_sec: int,
    htf_sec: int,
) -> list[dict[str, Any]]:
    if not closed_bars:
        return []
    last_close_ts = int(closed_bars[-1]["time"]) + ltf_sec
    buckets: dict[int, dict[str, Any]] = {}
    for b in closed_bars:
        ts = int(b["time"])
        b_ts = (ts // htf_sec) * htf_sec
        if b_ts + htf_sec > last_close_ts:
            continue
        cur = buckets.get(b_ts)
        if cur is None:
            buckets[b_ts] = {
                "time": b_ts,
                "open": float(b["open"]),
                "high": float(b["high"]),
                "low": float(b["low"]),
                "close": float(b["close"]),
                "volume": float(b.get("volume", 0.0) or 0.0),
            }
        else:
            if float(b["high"]) > cur["high"]:
                cur["high"] = float(b["high"])
            if float(b["low"]) < cur["low"]:
                cur["low"] = float(b["low"])
            cur["close"] = float(b["close"])
            cur["volume"] += float(b.get("volume", 0.0) or 0.0)
    return [buckets[k] for k in sorted(buckets)]


def build_causal_htf_bias_array(
    closed_bars: Sequence[dict[str, Any]],
    nova_tf: str,
    htf_closed_bars: Optional[Sequence[dict[str, Any]]] = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    n = len(closed_bars)
    bias_arr = np.zeros(n, dtype=np.int8)
    hadx_arr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return bias_arr, hadx_arr, "4sa"

    ltf_sec = TF_SEC_MAP.get(nova_tf, 3600)
    if nova_tf == "4h":
        x4 = E.indicators(closed_bars)
        c4, e50_4, e200_4, adx4 = x4["c"], x4["ema50"], x4["ema200"], x4["adx"]
        for i in range(55, n):
            adx_v = float(adx4[i]) if math.isfinite(adx4[i]) else 0.0
            hadx_arr[i] = adx_v
            if c4[i] > e50_4[i] > e200_4[i] and adx_v >= 23.0:
                bias_arr[i] = 2
            elif c4[i] >= e200_4[i]:
                bias_arr[i] = 1
            elif c4[i] < e50_4[i] < e200_4[i] and adx_v >= 23.0:
                bias_arr[i] = -2
            else:
                bias_arr[i] = -1
        return bias_arr, hadx_arr, "4sa"

    parent_tf = PARENT_HTF_MAP.get(nova_tf, "4h")
    htf_sec = TF_SEC_MAP[parent_tf]
    if htf_closed_bars and len(htf_closed_bars) >= 60:
        h_bars = list(htf_closed_bars)
    else:
        h_bars = _resample_completed_htf_bars(closed_bars, ltf_sec, htf_sec)
        if len(h_bars) < 60 and nova_tf == "30m":
            parent_tf = "2h"
            htf_sec = 7200
            h_bars = _resample_completed_htf_bars(closed_bars, ltf_sec, htf_sec)

    parent_label_tr = TF_LABELS_TR.get(parent_tf, parent_tf)
    if len(h_bars) < 55:
        return bias_arr, hadx_arr, parent_label_tr

    hx = E.indicators(h_bars)
    ht_close_ts = hx["t"].astype(np.int64) + int(htf_sec)
    hc, he50, he200, hadx = hx["c"], hx["ema50"], hx["ema200"], hx["adx"]

    for i in range(n):
        ltf_close_ts = int(closed_bars[i]["time"]) + ltf_sec
        h_idx = int(np.searchsorted(ht_close_ts, ltf_close_ts, side="right")) - 1
        if h_idx < 50:
            continue
        c_v = float(hc[h_idx])
        e50_v = float(he50[h_idx])
        e200_v = float(he200[h_idx])
        adx_v = float(hadx[h_idx]) if math.isfinite(hadx[h_idx]) else 0.0
        hadx_arr[i] = adx_v
        if c_v > e50_v > e200_v and adx_v >= 23.0:
            bias_arr[i] = 2
        elif c_v >= e200_v:
            bias_arr[i] = 1
        elif c_v < e50_v < e200_v and adx_v >= 23.0:
            bias_arr[i] = -2
        else:
            bias_arr[i] = -1

    return bias_arr, hadx_arr, parent_label_tr


def evaluate_live_nova_news_shield(symbol: str, direction: str, now_ts: float) -> dict[str, Any]:
    from app.quant.news_risk import evaluate_news_risk

    calendar = None
    intel = btc_intel = None
    try:
        from app.ai import news_feed

        calendar = news_feed.get_economic_calendar() if getattr(news_feed, "_calendar_cache", None) else None
    except Exception:
        calendar = None
    try:
        from app.news.service import news_intel_service

        intel = news_intel_service.get_cached_pair_intel_sync(symbol)
        btc_intel = news_intel_service.get_cached_pair_intel_sync("BTC/USDT") if symbol != "BTC/USDT" else None
    except Exception:
        intel = btc_intel = None
    return evaluate_news_risk(symbol, direction, calendar=calendar, intel=intel, btc_intel=btc_intel, now_ts=now_ts)


def _resolve_dual_books(slot: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lb = slot.get("long_book")
    sb = slot.get("short_book")
    if lb and sb:
        return [{**sp, "side": 1} for sp in lb], [{**sp, "side": -1} for sp in sb]
    raw_specs = slot.get("specialists") or DEFAULT_RESPONSIVE_BENCH[:6]
    long_b = [
        {**sp, "side": 1, "gate": sp.get("gate") or ("ema200" if sp.get("ema200_gate") else "st_wave")}
        for sp in raw_specs
    ]
    short_b = [
        {**sp, "side": -1, "gate": sp.get("gate") or ("ema200" if sp.get("ema200_gate") else "st_wave")}
        for sp in raw_specs
    ]
    return long_b, short_b


def evaluate_nova_series_sync(
    closed_bars: Sequence[dict[str, Any]],
    *,
    symbol: str,
    asset_class: str,
    nova_tf: str,
    decimals: int = 4,
    consensus_only: bool = False,
    aplus_only: bool = False,
    htf_closed_bars: Optional[Sequence[dict[str, Any]]] = None,
    htf_filter_enabled: bool = True,
    orderflow_filter_enabled: bool = True,
    session_news_shield_enabled: bool = True,
    dynamic_exit_enabled: bool = True,
    adaptive_weights_pack: Optional[dict[str, Any]] = None,
    use_stored_derivatives: bool = False,
    live_news_check: bool = False,
    now_ts: Optional[float] = None,
    exit_plan: NovaExitPlan = DEFAULT_NOVA_EXIT,
) -> dict[str, Any]:
    """
    Non-blocking causal evaluation of the `(symbol, nova_tf)` `6 AL + 6 SAT` specialist pool across `closed_bars`
    with online AI failure-pathology diagnosis & density-preserving dynamic adaptation.
    Every decision at index `i` uses ONLY `closed_bars[0..i]` and `htf_closed_bars` closed at `<= bar_close_ts`.
    """
    asset_group = resolve_asset_group(symbol, asset_class)
    slot = get_slot_config(symbol, asset_group, nova_tf)
    long_book, short_book = _resolve_dual_books(slot)
    specs_dual = long_book + short_book
    tf_sec = TF_SEC_MAP.get(nova_tf, 3600)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    cost_rate = cost_rate_for_asset(symbol, asset_class)

    n = len(closed_bars)
    if n < NOVA_WARMUP_BARS + 2 or not specs_dual:
        empty_cortex = summarize_signals_pathology(
            symbol,
            tf_tr,
            [],
            benched_engines=[],
            promoted_engines=[],
            fast_harvest_active=False,
            sl_buffer_mult=1.0,
            active_archetype_boost_tr="Standart Dengeli",
        )
        return {
            "asset_group": asset_group,
            "timeframe": nova_tf,
            "council_title_tr": slot.get("council_title_tr", f"{tf_tr} Konseyi"),
            "specialists_meta": slot.get("specialists") or specs_dual[:6],
            "slot_evidence": slot.get("evidence") or {},
            "exit_describe_tr": describe_v2_exit_matrix_tr(),
            "ai_cortex": empty_cortex,
            "signals": [],
            "stats_all": summarize_nova_signals([]),
            "xray": {
                "bar_ts": 0,
                "status_code": "WARMUP",
                "badge_tr": "⏳ Veri Hazırlanıyor",
                "trend_tr": "Isınma Serisi Bekleniyor",
                "htf_trend_tr": "Hazırlanıyor",
                "flow_summary_tr": "Hazırlanıyor",
                "news_shield_tr": "Aktif",
                "adx14": 0.0,
                "rsi14": 50.0,
                "specialists_tr": "",
                "summary_tr": f"{tf_tr} motoru için en az {NOVA_WARMUP_BARS + 2} kapanmış mum gerekiyor ({n} mevcut).",
            },
        }

    bars_list = list(closed_bars)
    x = E.indicators(bars_list)
    t_arr, o, h, lo, c, vol, atr, adx, rsi14, e50, e200 = (
        x["t"],
        x["o"],
        x["h"],
        x["lo"],
        x["c"],
        x["v"],
        x["atr"],
        x["adx"],
        x["rsi14"],
        x["ema50"],
        x["ema200"],
    )

    atr_s = np.maximum(np.nan_to_num(atr, nan=1e-6), 1e-9)
    st_dir = causal_supertrend_wave(h, lo, c, atr_s, mult=2.3)
    e20 = _ema(c, 20)
    ext50 = (c - e50) / atr_s
    rsi_s = np.nan_to_num(rsi14, nan=50.0)
    clv = (c - lo) / np.maximum(h - lo, 1e-9)

    # 1. Causal Higher-Timeframe (HTF) Bias & Structure Array
    htf_bias_arr, htf_adx_arr, parent_tf_tr = build_causal_htf_bias_array(bars_list, nova_tf, htf_closed_bars)

    # 2. Causal Crypto Orderflow OR Gold/FX Killzone Liquidity
    cvd_z_arr = np.zeros(n, dtype=np.float64)
    cvd_div_arr = np.zeros(n, dtype=np.float64)
    fund_pct_arr = np.full(n, np.nan, dtype=np.float64)
    oi_delta_arr = np.full(n, np.nan, dtype=np.float64)
    killzone_arr = np.zeros(n, dtype=np.int8)
    judas_bull_arr = np.zeros(n, dtype=np.float64)
    judas_bear_arr = np.zeros(n, dtype=np.float64)

    if asset_group == "CRYPTO":
        tb_arr = extract_taker_buy_array(bars_list)
        cvd_pack = compute_kline_taker_cvd_arrays(o, h, lo, c, vol, tb_arr)
        cvd_z_arr = cvd_pack["taker_cvd_zscore"]
        cvd_div_arr = cvd_pack["cvd_price_divergence"]
        if use_stored_derivatives:
            try:
                oi_arr, fz_arr = derivatives_store.load_series_for_timestamps_sync(symbol, t_arr)
                oi_delta_arr = oi_arr
                fund_pct_arr = np.where(np.isfinite(fz_arr), fz_arr * 0.010 + 0.010, np.nan)
            except Exception:
                pass
    else:
        rvol20 = np.ones(n, dtype=np.float64)
        for idx_v in range(20, n):
            mv = float(np.mean(vol[idx_v - 19 : idx_v + 1]))
            rvol20[idx_v] = float(vol[idx_v]) / mv if mv > 1e-9 else 1.0
        kz_pack = compute_asia_and_killzone_arrays(t_arr, o, h, lo, c, atr, rvol20)
        killzone_arr = kz_pack["killzone_code"]
        judas_bull_arr = kz_pack["judas_bull"]
        judas_bear_arr = kz_pack["judas_bear"]

    # 3. Evaluate all 12 Dual-Book Specialists + Precompute Strictly Causal Paper-Trade Outcomes (`exit_bar_idx <= i`)
    m_cnt = len(specs_dual)
    sl_mult_tf = 1.12 if (asset_group != "CRYPTO" and nova_tf in ("15m", "30m")) else 1.04
    sig_m = np.zeros((m_cnt, n), dtype=np.int8)
    sl_v = np.zeros(m_cnt, dtype=np.float64)
    ledger_w = np.ones(m_cnt, dtype=np.float64)
    ledger_st: list[str] = []
    archetypes: list[str] = []

    for idx_s, sp in enumerate(specs_dual):
        sd = int(sp["side"])
        fam = str(sp["family"])
        gmode = str(sp.get("gate") or ("ema200" if sp.get("ema200_gate") else ("raw" if fam in MEAN_REV_FAMILIES else "st_wave")))
        sa, sld = evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, fam, sp.get("params"), gmode)
        sig_m[idx_s] = np.where(sa == sd, sd, 0).astype(np.int8)
        sl_v[idx_s] = float(sp.get("sl_atr") or sld or 1.75) * sl_mult_tf
        ad_w, ad_st = resolve_specialist_weight(adaptive_weights_pack, symbol, nova_tf, fam)
        ledger_w[idx_s] = ad_w
        ledger_st.append(ad_st)
        archetypes.append(family_archetype(fam))

    spec_events_at: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for idx_s in range(m_cnt):
        nz = np.flatnonzero(sig_m[idx_s, NOVA_WARMUP_BARS : n - 1]) + NOVA_WARMUP_BARS
        b_m = -1
        fam_s = str(specs_dual[idx_s]["family"])
        plan_s = select_nova_exit_plan(fam_s, quality_grade="A", dynamic_enabled=dynamic_exit_enabled, fallback_plan=exit_plan)
        for j_np in nz:
            j = int(j_np)
            if j <= b_m:
                continue
            sim_p = simulate_nova_candidate_at(
                j,
                int(sig_m[idx_s, j]),
                float(sl_v[idx_s]),
                x,
                timeframe=nova_tf,
                cost_rate=cost_rate,
                decimals=decimals,
                exit_plan=plan_s,
                warmup_bars=NOVA_WARMUP_BARS,
            )
            if sim_p is None or not sim_p["resolved"] or sim_p["exit_bar_idx"] is None:
                continue
            ex_i = int(sim_p["exit_bar_idx"])
            b_m = j + 2  # Independent paper spacing
            if ex_i < n:
                spec_events_at[ex_i].append((idx_s, float(sim_p["net_r"])))

    ew_w = np.full(m_cnt, 2.5, dtype=np.float64)
    ew_l = np.full(m_cnt, 1.3, dtype=np.float64)
    streak_l = np.zeros(m_cnt, dtype=np.int32)

    # Online Causal AI Failure-Pathology Heat Registers (`0..i` strictly closed resolutions only!)
    # Tuple in council_resolutions_at[ex_i]: (net_r, mfe_before_sl_r, bars_held, adx_entry, wave_aligned, fam_key)
    council_resolutions_at: list[list[tuple[float, float, int, float, bool, str]]] = [[] for _ in range(n)]
    # Tuple in council_rebounds_at[ex_i + 4]: (ex_i, dir_int, entry_price, sl_dist)
    council_rebounds_at: list[list[tuple[int, int, float, float]]] = [[] for _ in range(n)]

    giveback_heat = 0.0
    wick_sweep_heat = 0.0
    chop_whipsaw_heat = 0.0
    counter_wave_heat = 0.0

    same_dir_gap = 3 if nova_tf in ("15m", "30m") else 2
    last_emit_idx = -999
    last_emit_dir = 0
    last_emit_price = 0.0
    last_veto_tr = ""
    news_shield_tr = "Temiz (Aktif Makro Şok Yok)"
    signals: list[dict[str, Any]] = []

    for i in range(NOVA_WARMUP_BARS, n):
        # A) Strictly causal specialist paper-trade updates closing ON bar `i`
        for idx_s, nr_p in spec_events_at[i]:
            is_w = nr_p > 0.0
            streak_l[idx_s] = 0 if is_w else (streak_l[idx_s] + 1)
            ew_w[idx_s] = ew_w[idx_s] * 0.86 + (1.0 if is_w else 0.0)
            ew_l[idx_s] = ew_l[idx_s] * 0.86 + (0.0 if is_w else 1.0)

        # B) Strictly causal AI Failure-Pathology Cortex updates from council signals closing ON bar `i`
        for nr_c, mfe_bsl, b_held, adx_e, w_al, f_k in council_resolutions_at[i]:
            giveback_heat *= 0.88
            wick_sweep_heat *= 0.88
            chop_whipsaw_heat *= 0.88
            counter_wave_heat *= 0.88
            if nr_c <= 0.0:
                p_code = classify_failure_pathology(
                    mfe_before_sl_r=mfe_bsl,
                    bars_held=b_held,
                    adx_val=adx_e,
                    wave_aligned=w_al,
                    family=f_k,
                    rebounded_after_sl=False,
                )
                if p_code == "TP1_GIVEBACK":
                    giveback_heat += 1.05
                elif p_code == "COUNTER_WAVE_CRUSH":
                    counter_wave_heat += 1.05
                elif p_code == "CHOP_WHIPSAW":
                    chop_whipsaw_heat += 1.05

        # C) Strictly causal 4-bar post-SL wick-sweep rebound check completing ON bar `i` (`ex_i + 4 == i`)
        for ex_idx, d_prev, ent_prev, risk_prev in council_rebounds_at[i]:
            seg_hi = float(np.max(h[ex_idx + 1 : i + 1]))
            seg_lo = float(np.min(lo[ex_idx + 1 : i + 1]))
            fav_reb = (seg_hi - ent_prev) / max(risk_prev, 1e-9) if d_prev == 1 else (ent_prev - seg_lo) / max(risk_prev, 1e-9)
            if fav_reb >= 0.70:
                wick_sweep_heat = min(2.4, wick_sweep_heat + 1.10)

        atr_i = float(atr[i])
        if not (math.isfinite(atr_i) and atr_i > 0):
            continue

        bar_ts = int(t_arr[i])
        adx_val = float(adx[i]) if math.isfinite(adx[i]) else 20.0
        rsi_val = float(rsi14[i]) if math.isfinite(rsi14[i]) else 50.0
        st_i = int(st_dir[i])
        ext_i = float(ext50[i])

        # Active AI dynamic multipliers derived purely from causal `0..i` failure heat
        ai_fast_harvest = dynamic_exit_enabled and (giveback_heat >= 0.80)
        ai_sl_buffer = 1.16 if wick_sweep_heat >= 0.85 else (1.08 if wick_sweep_heat >= 0.45 else 1.00)
        mr_boost = 1.32 if (chop_whipsaw_heat >= 0.80 and chop_whipsaw_heat >= counter_wave_heat) else 1.00
        wave_boost = 1.32 if (counter_wave_heat >= 0.80 and counter_wave_heat > chop_whipsaw_heat) else 1.00
        brk_damp = 0.78 if mr_boost > 1.0 else 1.00

        # Check if any starter on side +1 or -1 is currently benched by AI Cortex (triggers reserve promotion!)
        benched_starters_by_side = {
            1: sum(1 for k_s, s_p in enumerate(specs_dual) if int(s_p["side"]) == 1 and s_p.get("role", "starter") == "starter" and streak_l[k_s] >= 2),
            -1: sum(1 for k_s, s_p in enumerate(specs_dual) if int(s_p["side"]) == -1 and s_p.get("role", "starter") == "starter" and streak_l[k_s] >= 2),
        }

        # Collect active (non-benched) firing specialists on bar `i`
        cand_by_side: dict[int, list[tuple[float, int, str, bool]]] = {1: [], -1: []}
        for idx_s, sp in enumerate(specs_dual):
            v_now = int(sig_m[idx_s, i])
            if v_now == 0:
                continue
            sd = int(sp["side"])
            if streak_l[idx_s] >= 2:
                continue
            fam = str(sp["family"])
            arch = archetypes[idx_s]
            arch_mult = mr_boost if arch == "MEAN_REV_SWEEP" else (wave_boost if arch == "WAVE_CONTINUATION" else brk_damp)
            is_reserve = sp.get("role", "starter") == "reserve"
            # Reserve engine is promoted to solo-eligible whenever a starter is benched OR AI Cortex boosted its archetype!
            can_solo = (not is_reserve) or (benched_starters_by_side[sd] > 0) or (arch_mult > 1.15)
            online_wr = float(ew_w[idx_s] / max(ew_w[idx_s] + ew_l[idx_s], 1e-6))
            prior_wr = float(sp.get("wr") or (sp.get("oos") or {}).get("wr") or 62.0) / 100.0
            dyn_power = (0.58 * online_wr + 0.42 * prior_wr) * float(ledger_w[idx_s]) * arch_mult
            if sd == st_i:
                dyn_power *= 1.10
            cand_by_side[sd].append((dyn_power, idx_s, STRICT_CLUSTER.get(fam, fam), can_solo))

        if not cand_by_side[1] and not cand_by_side[-1]:
            for idx_s, sp in enumerate(specs_dual):
                v_now = int(sig_m[idx_s, i])
                sd = int(sp["side"])
                if v_now != 0 and sd == st_i and streak_l[idx_s] == 2:
                    fam = str(sp["family"])
                    cand_by_side[sd].append((0.62 * float(ledger_w[idx_s]), idx_s, STRICT_CLUSTER.get(fam, fam), True))

        if not cand_by_side[1] and not cand_by_side[-1]:
            continue

        # Deduplicate per orthogonal cluster on each side; unpromoted reserves require >=2 clusters (consensus)
        side_clusters: dict[int, list[tuple[float, int, str]]] = {1: [], -1: []}
        for sd in (1, -1):
            seen_cl: set[str] = set()
            has_solo_eligible = False
            tmp_cl: list[tuple[float, int, str]] = []
            for pwr, idx_s, cl, can_solo in sorted(cand_by_side[sd], key=lambda z: -z[0]):
                if cl not in seen_cl:
                    seen_cl.add(cl)
                    tmp_cl.append((pwr, idx_s, cl))
                    if can_solo:
                        has_solo_eligible = True
            if tmp_cl and i > NOVA_WARMUP_BARS:
                for idx_s, sp in enumerate(specs_dual):
                    if int(sp["side"]) == sd and streak_l[idx_s] < 2 and int(sig_m[idx_s, i - 1]) == sd:
                        fam = str(sp["family"])
                        cl = STRICT_CLUSTER.get(fam, fam)
                        if cl not in seen_cl:
                            seen_cl.add(cl)
                            tmp_cl.append((0.55 * float(ledger_w[idx_s]), idx_s, cl))
            if has_solo_eligible or len(tmp_cl) >= 2:
                side_clusters[sd] = tmp_cl

        if not side_clusters[1] and not side_clusters[-1]:
            continue

        buy_pwr = sum(x_p[0] for x_p in side_clusters[1])
        sell_pwr = sum(x_p[0] for x_p in side_clusters[-1])

        if buy_pwr > 0 and sell_pwr > 0 and abs(buy_pwr - sell_pwr) < 0.32:
            if i == n - 1:
                last_veto_tr = "Uzman konseyinde yön gücü eşit — net kırılım teyidi bekleniyor"
            continue

        dir_int = 1 if buy_pwr >= sell_pwr else -1
        winning_team = side_clusters[dir_int]
        is_consensus = len(winning_team) >= 2

        # NON-BLOCKING GEOMETRIC SPACING: never waits for OPEN trades to close!
        if dir_int == last_emit_dir:
            req_gap = 2 if is_consensus else same_dir_gap
            if (i - last_emit_idx) < req_gap:
                continue
            # Require meaningful price progression or pullback distance (`>= 0.28 ATR`) so identical price bars don't stack
            if abs(float(c[i]) - last_emit_price) < 0.28 * atr_i and not is_consensus:
                continue

        if consensus_only and not is_consensus:
            if i == n - 1:
                last_veto_tr = "Çift uzman onayı modu açık — ikinci ortogonal uzman teyidi bekleniyor"
            continue

        lead_pwr, lead_idx, _ = winning_team[0]
        lead_sp = specs_dual[lead_idx]
        fam_key = str(lead_sp["family"])
        is_mean_rev = fam_key in MEAN_REV_FAMILIES
        lead_weight = float(ledger_w[lead_idx])
        lead_w_status = ledger_st[lead_idx]
        confirmed_fams = [str(specs_dual[idx_s].get("name_tr") or specs_dual[idx_s]["family"]) for _, idx_s, _ in winning_team]

        # Wave Non-Opposition Guard: trend/breakout never fights active wave; mean-rev requires stretched climax
        climax_req = 2.05 if counter_wave_heat >= 0.80 else 1.70
        ext20_i = float((c[i] - e20[i]) / max(atr_i, 1e-9))
        if dir_int != st_i:
            climax_ok = is_mean_rev and (
                abs(ext_i) >= climax_req
                or abs(ext20_i) >= 1.35
                or (dir_int == 1 and rsi_val <= 33.0)
                or (dir_int == -1 and rsi_val >= 67.0)
            )
            if not climax_ok:
                if i == n - 1:
                    last_veto_tr = "Aktif Supertrend dalgasına ters kırılım engellendi — dalga uyumu veya aşırı uzama bekleniyor"
                continue

        # Anti-knife / vertical-blowoff candle guard
        body_signed = float(c[i] - o[i])
        if dir_int == 1 and body_signed < -2.1 * atr_i:
            if i == n - 1:
                last_veto_tr = "Sert düşüş mumu içinde bıçak tutma engellendi — kapanış dengesi bekleniyor"
            continue
        if dir_int == -1 and body_signed > 2.1 * atr_i:
            if i == n - 1:
                last_veto_tr = "Dikey sıkıştırma mumu içinde erken satış engellendi"
            continue

        # PILLAR 3: Gold / Metals / Forex CME Maintenance Rollover & Friday Pre-Close Guard
        flow_aligned = False
        flow_tag_tr = ""
        if asset_group != "CRYPTO":
            hr = (bar_ts // 3600) % 24
            kz = int(killzone_arr[i])
            j_bull = float(judas_bull_arr[i])
            j_bear = float(judas_bear_arr[i])
            atr_base = float(np.mean(atr_s[max(0, i - 39) : i + 1]))
            atr_ratio = atr_i / max(atr_base, 1e-9)

            if session_news_shield_enabled and nova_tf in ("15m", "30m", "1h"):
                if is_friday_preclose_noncrypto(bar_ts, asset_group, nova_tf):
                    if i == n - 1:
                        last_veto_tr = "Cuma kapanış öncesi hafta sonu boşluk (gap) koruması aktif"
                    continue
                # Block only the CME daily maintenance rollover spread spike (22:00-23:59 UTC) or dead micro-bars
                if hr in (22, 23):
                    if i == n - 1:
                        last_veto_tr = "Günlük seans devir / yüksek spread penceresi (22:00–00:00 UTC koruması)"
                    continue
                if hr in (0, 1) and atr_ratio < 0.62 and not is_consensus:
                    if i == n - 1:
                        last_veto_tr = "Erken Asya düşük volatilite yatayı — hacim artışı bekleniyor"
                    continue

            if kz == 1:
                flow_aligned = True
                flow_tag_tr = "Londra Killzone Likiditesi"
            elif kz == 2:
                flow_aligned = True
                flow_tag_tr = "New York Killzone Likiditesi"
            elif 6 <= hr < 21:
                flow_aligned = True
                flow_tag_tr = "Aktif Küresel Seans"

            if (dir_int == 1 and j_bull >= 0.8) or (dir_int == -1 and j_bear >= 0.8):
                flow_aligned = True
                flow_tag_tr = "Asya Likidite Süpürmesi (Judas Onayı)"

        # PILLAR 2: Crypto Taker CVD Orderflow & Stored Derivatives Veto
        else:
            cvd_z = float(cvd_z_arr[i])
            cvd_div = float(cvd_div_arr[i])
            if orderflow_filter_enabled and not is_consensus and nova_tf in ("15m", "30m", "1h"):
                if not is_mean_rev:
                    if dir_int == 1 and (cvd_z < -1.15 or cvd_div <= -0.80):
                        if i == n - 1:
                            last_veto_tr = f"Kırılım mumunda Taker satıcı baskısı (CVD z={cvd_z:+.2f}) — sahte kırılım elendi"
                        continue
                    if dir_int == -1 and (cvd_z > 1.15 or cvd_div >= 0.80):
                        if i == n - 1:
                            last_veto_tr = f"Düşüş mumunda Taker alıcı emilimi (CVD z={cvd_z:+.2f}) — ayı tuzağı elendi"
                        continue
                else:
                    if dir_int == 1 and cvd_z < -2.05 and cvd_div < -0.50:
                        if i == n - 1:
                            last_veto_tr = f"Ağır Taker satış seli sürüyor (CVD z={cvd_z:+.2f}) — dip emilimi bekleniyor"
                        continue
                    if dir_int == -1 and cvd_z > 2.05 and cvd_div > 0.50:
                        if i == n - 1:
                            last_veto_tr = f"Ağır Taker alım sıkıştırması sürüyor (CVD z={cvd_z:+.2f}) — yorulma bekleniyor"
                        continue

            if orderflow_filter_enabled and use_stored_derivatives and math.isfinite(float(fund_pct_arr[i])):
                hi_48 = float(np.max(h[max(0, i - 47) : i + 1]))
                lo_48 = float(np.min(lo[max(0, i - 47) : i + 1]))
                rng_pct = (float(c[i]) - lo_48) / max(hi_48 - lo_48, 1e-9)
                d_veto = evaluate_crypto_derivatives_veto(
                    symbol=symbol,
                    direction="BUY" if dir_int == 1 else "SELL",
                    cvd_z=cvd_z,
                    range_pct=rng_pct,
                    funding_rate_pct=float(fund_pct_arr[i]),
                    oi_delta_pct=float(oi_delta_arr[i]),
                    is_breakout=not is_mean_rev,
                )
                if d_veto.get("blocked"):
                    if i == n - 1:
                        last_veto_tr = str(d_veto["reason_tr"])
                    continue

            if dir_int == 1 and (cvd_z >= 0.20 or cvd_div >= 0.30):
                flow_aligned = True
                flow_tag_tr = f"Taker CVD Alıcı Onayı (z={cvd_z:+.1f})"
            elif dir_int == -1 and (cvd_z <= -0.20 or cvd_div <= -0.30):
                flow_aligned = True
                flow_tag_tr = f"Taker CVD Satıcı Onayı (z={cvd_z:+.1f})"

        # PILLAR 1: Causal Higher-Timeframe (HTF) Counter-Impulse Veto
        h_bias = int(htf_bias_arr[i])
        htf_aligned = (dir_int == 1 and h_bias >= 1) or (dir_int == -1 and h_bias <= -1)
        wave_aligned = dir_int == st_i
        if htf_filter_enabled and nova_tf in ("15m", "30m", "1h") and not is_consensus and not wave_aligned:
            if h_bias == 2 and dir_int == -1 and not (is_mean_rev and rsi_val >= 67.0):
                if i == n - 1:
                    last_veto_tr = f"Üst periyot ({parent_tf_tr}) güçlü boğa trendinde — dalga onaysız SAT elendi"
                continue
            if h_bias == -2 and dir_int == 1 and not (is_mean_rev and rsi_val <= 33.0):
                if i == n - 1:
                    last_veto_tr = f"Üst periyot ({parent_tf_tr}) güçlü ayı trendinde — dalga onaysız AL elendi"
                continue

        # PILLAR 5: Cold-Specialist Ledger Demotion Guard
        if lead_weight <= 0.80 and not is_consensus and not (wave_aligned and (htf_aligned or flow_aligned)):
            if i == n - 1:
                last_veto_tr = (
                    f"{lead_sp.get('name_tr') or fam_key} soğuma korumasında ({lead_weight:.2f}x) — "
                    f"ikinci uzman veya dalga + üst periyot uyumu bekleniyor"
                )
            continue

        # Live Macro News & Shockwave Shield on Just-Closed Live Signal (`i == n - 1`)
        if i == n - 1 and live_news_check and session_news_shield_enabled:
            nr_check = evaluate_live_nova_news_shield(
                symbol,
                "BUY" if dir_int == 1 else "SELL",
                float(now_ts if now_ts is not None else time.time()),
            )
            if nr_check.get("block"):
                reasons_joined = "; ".join(nr_check.get("reasons_tr") or ["Yüksek etkili makro haber penceresi"])
                news_shield_tr = f"🛡️ Engellendi: {reasons_joined}"
                last_veto_tr = f"Makro Haber Kalkanı: {reasons_joined}"
                continue

        # PILLAR 4: Confluence Quality Tier (`A+` vs `A`) & AI-Adaptive Exit Plan
        extreme_mr_ok = is_mean_rev and ((dir_int == 1 and rsi_val <= 34.0) or (dir_int == -1 and rsi_val >= 66.0))
        is_aplus = bool(
            is_consensus
            or (wave_aligned and htf_aligned and flow_aligned and lead_weight >= 0.96)
            or (extreme_mr_ok and flow_aligned and (h_bias * dir_int >= 0))
        )
        quality_grade = "A+" if is_aplus else "A"

        if aplus_only and quality_grade != "A+":
            if i == n - 1:
                last_veto_tr = "Yalnız A+ Konfluans filtresi açık — çoklu uzman veya Dalga + HTF + Akış tam uyumu bekleniyor"
            continue

        chosen_exit = select_nova_exit_plan(
            fam_key,
            quality_grade=quality_grade,
            dynamic_enabled=dynamic_exit_enabled,
            ai_fast_harvest=ai_fast_harvest,
            fallback_plan=exit_plan,
        )

        raw_sl_mult = float(np.mean([sl_v[idx_s] for _, idx_s, _ in winning_team]))
        eff_sl_mult = raw_sl_mult * ai_sl_buffer

        sim = simulate_nova_candidate_at(
            i,
            dir_int,
            eff_sl_mult,
            x,
            timeframe=nova_tf,
            cost_rate=cost_rate,
            decimals=decimals,
            exit_plan=chosen_exit,
            warmup_bars=NOVA_WARMUP_BARS,
        )
        if sim is None:
            if i == n - 1:
                last_veto_tr = "Komisyon/spread maliyeti TP1 hedefinin izin verilen sınırını aştığı için kurulum elendi"
            continue

        # Update non-blocking geometric anchor (NEVER sets busy_until_idx = exit_bar_idx!)
        last_emit_idx = i
        last_emit_dir = dir_int
        last_emit_price = float(c[i])

        # Register strictly causal resolution callback at `ex_i` (`> i`) for online AI Cortex learning
        sig_pathology = ""
        sig_pathology_tr = ""
        if sim["resolved"] and sim["exit_bar_idx"] is not None:
            ex_i = int(sim["exit_bar_idx"])
            if ex_i < n:
                council_resolutions_at[ex_i].append(
                    (float(sim["net_r"]), float(sim["mfe_before_sl_r"]), int(sim["bars_held"]), adx_val, wave_aligned, fam_key)
                )
            if sim["outcome"] == "SL_HIT":
                reb_ok = False
                if ex_i + 4 < n:
                    council_rebounds_at[ex_i + 4].append((ex_i, dir_int, float(sim["entry_price"]), float(sim["sl_dist"])))
                    seg_hi = float(np.max(h[ex_i + 1 : ex_i + 5]))
                    seg_lo = float(np.min(lo[ex_i + 1 : ex_i + 5]))
                    fav_r = (
                        (seg_hi - float(sim["entry_price"])) / max(float(sim["sl_dist"]), 1e-9)
                        if dir_int == 1
                        else (float(sim["entry_price"]) - seg_lo) / max(float(sim["sl_dist"]), 1e-9)
                    )
                    reb_ok = fav_r >= 0.70
                sig_pathology = classify_failure_pathology(
                    mfe_before_sl_r=float(sim["mfe_before_sl_r"]),
                    bars_held=int(sim["bars_held"]),
                    adx_val=adx_val,
                    wave_aligned=wave_aligned,
                    family=fam_key,
                    rebounded_after_sl=reb_ok,
                    streak_losses=int(streak_l[lead_idx]) + 1,
                )
                sig_pathology_tr = PATHOLOGY_LABELS_TR.get(sig_pathology, sig_pathology)

        r_pair = FAMILY_REASON_TR.get(fam_key, (f"{fam_key} yukarı kırılım onayı", f"{fam_key} aşağı kırılım onayı"))
        base_reason = r_pair[0] if dir_int == 1 else r_pair[1]

        raw_score = (
            (92.0 if is_consensus else (88.0 if is_aplus else 82.0))
            + (2.0 if wave_aligned else 0.0)
            + (1.8 if htf_aligned else 0.0)
            + (1.8 if flow_aligned else 0.0)
            + min(3.5, max(0.0, (adx_val - 18.0) * 0.18))
            + (lead_weight - 1.0) * 6.0
        )
        score = round(min(99.0, max(74.0, raw_score)), 1)

        dir_tr = "AL" if dir_int == 1 else "SAT"
        conf_badge = (
            f"★ Çoklu Uzman ({' + '.join(confirmed_fams[:2])})"
            if is_consensus
            else f"Uzman: {confirmed_fams[0]}"
        )
        wave_note = "Supertrend Boğa Dalgası" if st_i == 1 else "Supertrend Ayı Dalgası"
        extra_tags = [wave_note]
        if htf_aligned:
            extra_tags.append(f"{parent_tf_tr} Trend Uyumlu")
        if flow_tag_tr:
            extra_tags.append(flow_tag_tr)
        if ai_fast_harvest:
            extra_tags.append("AI Hızlı Kâr Kilidi")
        if ai_sl_buffer > 1.03:
            extra_tags.append(f"AI İğne Tamponu ({ai_sl_buffer:.2f}x)")

        nr = float(sim["net_r"])
        oc = str(sim["outcome"])
        if oc == "TP_HIT":
            oc_tr = f"✅ Kazandı ({nr:+.2f}R net)"
        elif oc == "SL_HIT":
            oc_tr = f"❌ Stop ({nr:+.2f}R net · {sig_pathology_tr})" if sig_pathology_tr else f"❌ Stop ({nr:+.2f}R net)"
        else:
            oc_tr = "⏳ Canlı Açık Kurulum"

        signals.append(
            {
                "id": f"nova4-{symbol}-{nova_tf}-{bar_ts}",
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
                "tp1_r": chosen_exit.tp1_r,
                "tp2_r": chosen_exit.tp2_r,
                "cost_r": sim["cost_r"],
                "score": score,
                "quality_grade": quality_grade,
                "exit_profile": chosen_exit.profile_code,
                "exit_profile_label_tr": chosen_exit.profile_label_tr,
                "specialist": fam_key,
                "specialist_label_tr": str(lead_sp.get("name_tr") or fam_key),
                "confirmed_specialists": confirmed_fams,
                "is_consensus": is_consensus,
                "htf_aligned": htf_aligned,
                "flow_aligned": flow_aligned,
                "adaptive_weight": round(lead_weight, 3),
                "tp1_hit": bool(sim["tp1_hit"]),
                "mfe_r": float(sim["mfe_r"]),
                "mae_r": float(sim["mae_r"]),
                "pathology": sig_pathology,
                "pathology_tr": sig_pathology_tr,
                "outcome": oc,
                "outcome_label_tr": oc_tr,
                "realized_r": round(nr, 3),
                "exit_reason": sim["exit_reason"],
                "resolved_ts": (int(sim["exit_ts"]) + tf_sec) if sim["exit_ts"] is not None else None,
                "reason_tr": (
                    f"✦ NOVA {quality_grade} · {tf_tr} {dir_tr} · {conf_badge} · {base_reason} · "
                    f"{' · '.join(extra_tags)} · Çıkış +{chosen_exit.tp1_r:.2f}R/+{chosen_exit.tp2_r:.2f}R "
                    f"(ADX {adx_val:.0f})"
                ),
            }
        )

    # Summarize end-of-series specialist weights, benched cold engines, & promoted active leaders
    benched_names: list[str] = []
    healthy_ranked: list[tuple[float, dict[str, Any]]] = []
    seen_meta_fams: set[str] = set()
    enriched_specialists_meta: list[dict[str, Any]] = []

    for idx_s, sp in enumerate(specs_dual):
        fam = str(sp["family"])
        sd_tr = "AL" if int(sp["side"]) == 1 else "SAT"
        nm_tr = f"{sp.get('name_tr') or fam} ({sd_tr})"
        online_wr = float(ew_w[idx_s] / max(ew_w[idx_s] + ew_l[idx_s], 1e-6))
        eff_w = round(max(0.65, min(1.35, float(ledger_w[idx_s]) * (0.75 + 0.45 * online_wr))), 3)
        is_benched = int(streak_l[idx_s]) >= 2
        if is_benched:
            benched_names.append(nm_tr)
            st_label = "❄️ AI Yedekte (2 Kayıp)"
        else:
            st_label = "🔥 Formda" if eff_w >= 1.08 else ledger_st[idx_s]
            healthy_ranked.append((eff_w, {**sp, "adaptive_weight": eff_w, "adaptive_status_tr": st_label}))

        key_f = f"{fam}:{sp['side']}"
        if key_f not in seen_meta_fams:
            seen_meta_fams.add(key_f)
            enriched_specialists_meta.append(
                {
                    **sp,
                    "name_tr": nm_tr,
                    "adaptive_weight": eff_w,
                    "adaptive_status_tr": st_label,
                }
            )

    healthy_ranked.sort(key=lambda z: -z[0])
    promoted_names = [
        f"{item[1].get('name_tr') or item[1]['family']} ({'AL' if int(item[1]['side']) == 1 else 'SAT'})"
        for item in healthy_ranked[:3]
    ]

    final_fast_harvest = dynamic_exit_enabled and (giveback_heat >= 0.80)
    final_sl_buf = 1.16 if wick_sweep_heat >= 0.85 else (1.08 if wick_sweep_heat >= 0.45 else 1.00)
    if chop_whipsaw_heat >= 0.80 and chop_whipsaw_heat >= counter_wave_heat:
        arch_boost_tr = "Likidite Süpürmesi & Çekirdek Dönüşü (1.32x)"
    elif counter_wave_heat >= 0.80:
        arch_boost_tr = "Dalga İçi Geri Çekilme & Devam (1.32x)"
    else:
        arch_boost_tr = "Çift Yönlü Dengeli Konsey (6 AL + 6 SAT)"

    ai_cortex = summarize_signals_pathology(
        symbol,
        tf_tr,
        signals,
        benched_engines=benched_names,
        promoted_engines=promoted_names,
        fast_harvest_active=final_fast_harvest,
        sl_buffer_mult=final_sl_buf,
        active_archetype_boost_tr=arch_boost_tr,
    )

    last_i = n - 1
    c_last = float(c[last_i])
    e50_last = float(e50[last_i])
    e200_last = float(e200[last_i])
    adx_last = float(adx[last_i]) if math.isfinite(adx[last_i]) else 0.0
    rsi_last = float(rsi14[last_i]) if math.isfinite(rsi14[last_i]) else 50.0
    st_last = int(st_dir[last_i])

    if st_last == 1 and c_last >= e50_last:
        trend_tr = "Supertrend Boğa Dalgası (Yükseliş Aktif)"
    elif st_last == -1 and c_last <= e50_last:
        trend_tr = "Supertrend Ayı Dalgası (Düşüş Aktif)"
    elif c_last >= e200_last:
        trend_tr = "Dengelenme / Boğa Eğilimli"
    else:
        trend_tr = "Dengelenme / Ayı Eğilimli"

    hb_last = int(htf_bias_arr[last_i])
    if hb_last == 2:
        htf_trend_tr = f"{parent_tf_tr} Güçlü Boğa İvmesi"
    elif hb_last == 1:
        htf_trend_tr = f"{parent_tf_tr} Boğa Eğilimli"
    elif hb_last == -2:
        htf_trend_tr = f"{parent_tf_tr} Güçlü Ayı İvmesi"
    elif hb_last == -1:
        htf_trend_tr = f"{parent_tf_tr} Ayı Eğilimli"
    else:
        htf_trend_tr = f"{parent_tf_tr} Nötr / Geçiş"

    if asset_group == "CRYPTO":
        cz_last = float(cvd_z_arr[last_i])
        if cz_last >= 0.55:
            flow_summary_tr = f"Taker Alıcı Baskın (CVD z={cz_last:+.2f})"
        elif cz_last <= -0.55:
            flow_summary_tr = f"Taker Satıcı Baskın (CVD z={cz_last:+.2f})"
        else:
            flow_summary_tr = f"Taker Akışı Dengeli (CVD z={cz_last:+.2f})"
    else:
        kz_l = int(killzone_arr[last_i])
        hr_l = (int(t_arr[last_i]) // 3600) % 24
        if kz_l == 1:
            flow_summary_tr = "Londra Killzone Kurumsal Hacim"
        elif kz_l == 2:
            flow_summary_tr = "New York Killzone Kurumsal Hacim"
        elif hr_l in (22, 23):
            flow_summary_tr = "Günlük Seans Devir / Spread Koruması"
        else:
            flow_summary_tr = "Aktif Küresel Seans Akışı"

    active_al_cnt = sum(1 for idx_s, sp in enumerate(specs_dual) if int(sp["side"]) == 1 and streak_l[idx_s] < 2)
    active_sat_cnt = sum(1 for idx_s, sp in enumerate(specs_dual) if int(sp["side"]) == -1 and streak_l[idx_s] < 2)
    long_total = sum(1 for sp in specs_dual if int(sp["side"]) == 1)
    short_total = sum(1 for sp in specs_dual if int(sp["side"]) == -1)
    spec_names_tr = ", ".join(s["name_tr"] for s in enriched_specialists_meta[:6])
    last_bar_ts = int(t_arr[last_i])

    if signals and signals[-1]["bar_ts"] == last_bar_ts:
        ls = signals[-1]
        d_tr = "AL" if ls["direction"] == "BUY" else "SAT"
        status_code = "ACTIVE_SIGNAL"
        badge_tr = f"🟢 Yeni {ls['quality_grade']} {tf_tr} ({d_tr})"
        summary_tr = ls["reason_tr"]
    elif last_veto_tr:
        status_code = "FILTERED"
        badge_tr = f"🛡️ AI Filtre ({tf_tr})"
        summary_tr = last_veto_tr
    else:
        status_code = "SCANNING"
        badge_tr = f"⚡ Kesintisiz Çift Yön (AL {active_al_cnt}/{long_total} · SAT {active_sat_cnt}/{short_total})"
        summary_tr = (
            f"{symbol} {tf_tr} açık işlem kilidi olmadan her kapanan mumu tarıyor · "
            f"AI Modu: {arch_boost_tr} · Üst Trend: {htf_trend_tr}"
        )

    return {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": slot.get("council_title_tr", f"{symbol} · {tf_tr} Çift Yönlü AI Konseyi"),
        "specialists_meta": enriched_specialists_meta,
        "slot_evidence": slot.get("evidence") or {},
        "exit_describe_tr": describe_v2_exit_matrix_tr(),
        "ai_cortex": ai_cortex,
        "signals": signals,
        "stats_all": summarize_nova_signals(signals),
        "xray": {
            "bar_ts": last_bar_ts,
            "status_code": status_code,
            "badge_tr": badge_tr,
            "trend_tr": trend_tr,
            "htf_trend_tr": htf_trend_tr,
            "flow_summary_tr": flow_summary_tr,
            "news_shield_tr": news_shield_tr,
            "adx14": round(adx_last, 1),
            "rsi14": round(rsi_last, 1),
            "specialists_tr": spec_names_tr,
            "summary_tr": summary_tr,
        },
    }
