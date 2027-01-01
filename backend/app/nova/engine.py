"""
NOVA V5 (`NOVA_CORTEX_V5`) — Independent Multi-Timeframe (`1m · 5m · 10m · 15m · 30m · 1h · 4h`)
Dynamic Self-Learning Signal Engine with XAUUSD Priority Microstructure & Top 10 Crypto Sector Regime Layer.

Core Architecture (100% Closed-Bar Causal, `synthetic: false`, `lookahead = 0`):
  1. **True Independent Native Engines for `1m`, `5m`, `10m`, `15m`, `30m`, `1h`, `4h`**:
     - Zero `10m` gatekeeping on `1m` or `5m`: every timeframe runs its own calibrated structural wave horizon,
       fast EMA/VWAP pullback geometry, fee-aware swing volatility scale, and dedicated `6 AL + 6 SAT` council.
  2. **XAUUSD (Gold) Priority Microstructure Layer (`gold_microstructure.py`)**:
     - London/NY Overlap (`12:00–16:30 UTC`) peak liquidity acceleration, Asian range rotation to stop-hunt wick &
       envelope reversion, `GOLD_STOP_HUNT_WICK` sweep rejection scoring, and macro shock (`tr/atr_slow`) cushion.
  3. **Top 10 Crypto Sector Dynamic Regime Layer (`crypto_sector.py`)**:
     - Tracks aggregate cross-sectional market volume (`sector_rvol`), ATR expansion (`sector_atr_exp`),
       volatility clustering (`sector_vol_cluster`), and sector directional breadth (`sector_breadth`), paired
       with lightweight per-pair online contextual bandit weights.
  4. **Self-Learning `MAE_R / MFE_R` Contextual Bandit & Online SGD Meta-Brain (`dynamic_brain.py`)**:
     - Updates strictly at `exit_bar_idx <= i` using positive `mae_r` (`>= 0.0` adverse excursion) and `mfe_r`
       to adapt SL/TP geometry, keep high-excursion specialists active instead of blind `2-loss` pruning, and
       dynamically promote reserve & continuation setups where high-probability edge exists.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from typing import Any, Optional, Sequence

import numpy as np

from app.nova import NOVA_ENGINE_ID, NOVA_ENGINE_VERSION
from app.nova.adaptive_weights import quarantine_role_at, resolve_specialist_weight, slot_has_demoted_at
from app.nova.horizon_engines import MACRO_VETO_LABELS_TR, macro_gate_code, structural_context
from app.nova.ai_postmortem import (
    PATHOLOGY_LABELS_TR,
    classify_failure_pathology,
    family_archetype,
    summarize_signals_pathology,
)
from app.nova.crypto_sector import SECTOR_REGIME_LABELS_TR, align_crypto_sector_to_bars
from app.nova.crypto_microstructure import (
    align_btc_leader_to_altcoin,
    compute_crypto_microstructure_arrays,
    crypto_base_sl_scale,
    crypto_tier,
    crypto_veto_label_tr,
)
from app.nova.dynamic_brain import CausalDynamicBrain
from app.nova.gold_microstructure import compute_gold_microstructure_arrays, gold_session_label_tr
from app.nova.premier_engines import _prev, evaluate_premier_or_lab_family
from app.nova.simulator import (
    DEFAULT_NOVA_EXIT,
    MEAN_REV_FAMILIES,
    NovaExitPlan,
    cost_rate_for_asset,
    describe_v2_exit_matrix_tr,
    V9_MAGNET_EXIT,
    apply_exit_override,
    exit_override_sl_floor,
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
from app.quant.nfi_freqcore_v12 import _ema, _rolling_mean

REGISTRY_PATH = Path(__file__).with_name("nova_registry.json")
NOVA_WARMUP_BARS = 210
# families that carry their own trend / regime logic: the wave filter is skipped in `raw` gate mode
_SELF_GATED_FAMILIES = frozenset({
    "SESSION_MACRO_BREAKOUT", "MACRO_RSI_PULLBACK", "HZ1_ANCHORED_LIQUIDITY_SCALP", "HZ2_SESSION_DISPLACEMENT_COIL",
    "HZ3_STRUCTURAL_BOS_SWING", "HZ4_MACRO_REGIME_POSITION",
    # V10 SMC / session formations carry their own structure confirmation
    "LIQUIDITY_SWEEP_RECLAIM", "BOS_RETEST", "CHOCH_FVG_MITIGATION", "OB_MITIGATION", "NY_13UTC_ORB_BREAKOUT",
    "LONDON_07UTC_ORB_BREAKOUT", "SR_SWING_BOUNCE", "SQUEEZE_RVOL_IMPULSE", "VWAP_BAND_REVERSION",
})
NOVA_WARMUP_BARS_MACRO = 90  # V9: 4h / 1d horizon engine needs 90 closed bars (15 days on 4h) instead of 210
V9_FEE_TRAP_MULT = 6.5  # V9 magnet geometry: TP1 must be >= 6.5x the round-trip cost

NOVA_SUPPORTED_TFS: tuple[str, ...] = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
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

# Soft contextual HTF reference map: NEVER maps 1m or 5m to 10m!
# 1m, 5m, and 10m evaluate ONLY their own native internal trend ribbon (`self`) — ZERO 10m gatekeeping!
PARENT_HTF_MAP: dict[str, str] = {
    "1m": "1m",
    "5m": "5m",
    "10m": "10m",
    "15m": "1h",
    "30m": "4h",
    "1h": "4h",
    "4h": "4h",
}

TF_LABELS_TR: dict[str, str] = {
    "1m": "1dk",
    "3m": "3dk",
    "5m": "5dk",
    "10m": "10dk",
    "15m": "15dk",
    "30m": "30dk",
    "1h": "1sa",
    "2h": "2sa",
    "4h": "4sa",
}

# Timeframe-calibrated internal Supertrend wave multiplier, ATR smoothing span, & fast EMA pullback horizon
TF_WAVE_MULT: dict[str, float] = {
    "1m": 3.30,
    "5m": 2.75,
    "10m": 2.45,
    "15m": 2.30,
    "30m": 2.30,
    "1h": 2.30,
    "4h": 2.30,
}

TF_WAVE_ATR_SMOOTH: dict[str, int] = {
    "1m": 32,
    "5m": 18,
    "10m": 14,
    "15m": 1,
    "30m": 1,
    "1h": 1,
    "4h": 1,
}

TF_FAST_EMA_LEN: dict[str, int] = {
    "1m": 45,
    "5m": 28,
    "10m": 22,
    "15m": 20,
    "30m": 20,
    "1h": 20,
    "4h": 20,
}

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
    "MICRO_VWAP_PULLBACK": "MICRO_VWAP",
    "ALPHATREND": "ALPHATREND",
    "MEGALODON": "MEGALODON",
    "LORENTZIAN_KNN": "LORENTZIAN",
    "SMC_LIQ_SWEEP": "SMC_SWEEP",
    "GOLD_STOP_HUNT_WICK": "GOLD_WICK",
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
    "SESSION_MACRO_BREAKOUT": "SESSION_ORB",
    "MACRO_RSI_PULLBACK": "MACRO_PB",
    "ORDERFLOW_DIVERGENCE_REV": "FLOW_DIV",
    "CRYPTO_SQUEEZE_EXPANSION": "VOL_SQUEEZE",
    "SESSION_ORB_VWAP_IMPULSE": "SESSION_ORB_VWAP",
    "VORTEX": "VORTEX",
}

DEFAULT_RESPONSIVE_BENCH: list[dict[str, Any]] = [
    {"family": "WAVE_PULLBACK", "name_tr": "Dalga İçi Geri Çekilme (EMA)", "params": {"ema": 20, "tol": 0.35, "adx": 18.0, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.65},
    {"family": "ALPHATREND", "name_tr": "AlphaTrend (ATR-RSI)", "params": {"per": 14, "mult": 1.5, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.80},
    {"family": "ST_WAVE_FLIP", "name_tr": "Supertrend Dalga Dönüşü", "params": {"mult": 2.3}, "gate": "st_wave", "sl_atr": 1.75},
    {"family": "MEGALODON", "name_tr": "Megalodon Çoklu-Aralık", "params": {"mode": "thrust", "scale": 1.0, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.80},
    {"family": "NADARAYA_ENV", "name_tr": "Nadaraya-Watson Çekirdek Zarfı", "params": {"mult": 1.80, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.65},
    {"family": "LORENTZIAN_KNN", "name_tr": "Lorentzian ML (K-NN)", "params": {"k": 8, "vote": 3, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.75},
    {"family": "SMC_LIQ_SWEEP", "name_tr": "SMC Likidite Süpürmesi", "params": {"lb": 14, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.60},
    {"family": "GOLD_STOP_HUNT_WICK", "name_tr": "Likidite İğnesi & Stop-Avı Dönüşü", "params": {"lb": 12, "wick": 0.40, "flt": "none"}, "gate": "st_wave", "sl_atr": 1.60},
]

FAMILY_REASON_TR: dict[str, tuple[str, str]] = {
    "CRYPTO_SQUEEZE_EXPANSION": (
        "Bollinger-Keltner sıkışması sonrası hacimli yukarı patlama / ilk EMA20 retest (AL)",
        "Bollinger-Keltner sıkışması sonrası hacimli aşağı patlama / ilk EMA20 retest (SAT)",
    ),
    "SESSION_ORB_VWAP_IMPULSE": (
        "Seans açılış aralığı yukarı kırılımı / seans VWAP geri çekilme onayı (AL)",
        "Seans açılış aralığı aşağı kırılımı / seans VWAP tepki reddi (SAT)",
    ),
    "SESSION_MACRO_BREAKOUT": (
        "Kurumsal seans makro trend uyumlu yapısal zirve kırılımı (AL)",
        "Kurumsal seans makro trend uyumlu yapısal dip kırılımı (SAT)",
    ),
    "MACRO_RSI_PULLBACK": (
        "Ana yükseliş dalgasında hızlı RSI indirimli geri çekilme dönüşü (AL)",
        "Ana düşüş dalgasında hızlı RSI tepki satışı dönüşü (SAT)",
    ),
    "ORDERFLOW_DIVERGENCE_REV": (
        "Bollinger Z-Skoru aşırı satım + hacim/CVD alıcı emilim dönüşü (AL)",
        "Bollinger Z-Skoru aşırı alım + hacim/CVD satıcı emilim dönüşü (SAT)",
    ),
    "GOLD_STOP_HUNT_WICK": (
        "Likidite stop-avı alt iğne reddi ve güçlü kapanış geri kazanımı (AL)",
        "Likidite stop-avı üst iğne reddi ve güçlü kapanış geri çekilmesi (SAT)",
    ),
    "MICRO_VWAP_PULLBACK": (
        "Mikro VWAP dinamik değer bandı geri çekilmesi ve hacimli dönüş (AL)",
        "Mikro VWAP dinamik değer bandı tepki reddi ve hacimli dönüş (SAT)",
    ),
    "WAVE_PULLBACK": (
        "Trend dalgası içinde EMA desteğine geri çekilme ve güçlü alıcı dönüşü",
        "Düşüş dalgası içinde EMA direncine tepki ve güçlü satıcı reddi",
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


def compute_timeframe_wave_state(
    h: np.ndarray,
    lo: np.ndarray,
    c: np.ndarray,
    atr_s: np.ndarray,
    nova_tf: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes timeframe-calibrated structural Supertrend wave direction (`+1` / `-1`) and fast pullback EMA (`e_fast`)
    strictly from the timeframe's OWN closed bars (`0..i`, `lookahead = 0`, ZERO `10m` dependency).
    """
    sm_len = TF_WAVE_ATR_SMOOTH.get(nova_tf, 1)
    atr_wave = _rolling_mean(atr_s, sm_len) if sm_len > 1 else atr_s
    st_dir = causal_supertrend_wave(h, lo, c, atr_wave, mult=TF_WAVE_MULT.get(nova_tf, 2.30))
    e_fast = _ema(c, TF_FAST_EMA_LEN.get(nova_tf, 20))
    return st_dir, e_fast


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
    nova_tf: str = "1h",
) -> tuple[np.ndarray, float]:
    """Evaluates one specialist causally (`0..i`) with responsive wave alignment & anti-exhaustion protection."""
    prm = params or {}
    if family == "ST_WAVE_FLIP":
        prev_st = _prev(st_dir.astype(np.float64), 1)
        s_a = ((st_dir == 1) & (prev_st == -1)).astype(np.int64) - ((st_dir == -1) & (prev_st == 1)).astype(np.int64)
        sl_d = 1.75
    else:
        s_a, sl_d = evaluate_premier_or_lab_family(x, family, (-1, 1), prm)

    c, e200 = x["c"], x["ema200"]
    atr_safe = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
    ext20 = (c - e20) / atr_safe
    is_mr = family in MEAN_REV_FAMILIES
    fast_tf = nova_tf in ("1m", "3m", "5m", "10m", "15m")

    if fast_tf:
        if gate_mode == "st_wave" or (not is_mr and gate_mode != "ema200" and family not in _SELF_GATED_FAMILIES):
            s_a = np.where((s_a == 1) & (st_dir != 1), 0, s_a)
            s_a = np.where((s_a == -1) & (st_dir != -1), 0, s_a)
        elif gate_mode == "ema200":
            s_a = np.where((s_a == 1) & ~(c > e200), 0, s_a)
            s_a = np.where((s_a == -1) & ~(c < e200), 0, s_a)
        else:
            climax_hi = ((ext20 >= 1.90) & (ext50 >= 2.30)) | (rsi_s >= 74.0)
            climax_lo = ((ext20 <= -1.90) & (ext50 <= -2.30)) | (rsi_s <= 26.0)
            s_a = np.where((s_a == 1) & (st_dir != 1) & ~(climax_lo & (clv >= 0.54)), 0, s_a)
            s_a = np.where((s_a == -1) & (st_dir != -1) & ~(climax_hi & (clv <= 0.46)), 0, s_a)

        if is_mr:
            s_a = np.where((s_a == 1) & (clv < 0.40), 0, s_a)
            s_a = np.where((s_a == -1) & (clv > 0.60), 0, s_a)
        else:
            exhausted_top = ((ext20 > 1.85) & (ext50 > 2.35)) | (rsi_s > 73.5) | (clv < 0.33)
            exhausted_bot = ((ext20 < -1.85) & (ext50 < -2.35)) | (rsi_s < 26.5) | (clv > 0.67)
            s_a = np.where((s_a == 1) & exhausted_top, 0, s_a)
            s_a = np.where((s_a == -1) & exhausted_bot, 0, s_a)
    else:
        if gate_mode == "st_wave" or (not is_mr and gate_mode != "ema200" and family not in _SELF_GATED_FAMILIES):
            s_a = np.where((s_a == 1) & (st_dir != 1), 0, s_a)
            s_a = np.where((s_a == -1) & (st_dir != -1), 0, s_a)
        elif gate_mode == "ema200":
            s_a = np.where((s_a == 1) & ~(c > e200), 0, s_a)
            s_a = np.where((s_a == -1) & ~(c < e200), 0, s_a)
        else:
            climax_hi = (ext20 >= 1.35) | (ext50 >= 1.85) | (rsi_s >= 66.5)
            climax_lo = (ext20 <= -1.35) | (ext50 <= -1.85) | (rsi_s <= 33.5)
            s_a = np.where((s_a == 1) & (st_dir != 1) & ~climax_lo, 0, s_a)
            s_a = np.where((s_a == -1) & (st_dir != -1) & ~climax_hi, 0, s_a)

        if is_mr:
            s_a = np.where((s_a == 1) & (clv < 0.38), 0, s_a)
            s_a = np.where((s_a == -1) & (clv > 0.62), 0, s_a)
        else:
            exhausted_top = ((ext20 > 2.05) & (ext50 > 2.50)) | (rsi_s > 73.5) | (clv < 0.32)
            exhausted_bot = ((ext20 < -2.05) & (ext50 < -2.50)) | (rsi_s < 26.5) | (clv > 0.68)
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
    """
    Routes `1m`, `5m`, `10m`, `15m`, `30m`, `1h`, and `4h` directly to their OWN independent native engines!
    ZERO `15m` projection onto `1m/5m/10m`, ZERO `10m` master gatekeeping!
    """
    tf = str(requested_tf or "15m").strip().lower()
    if tf in NOVA_SUPPORTED_TFS:
        return tf, False, None
    if tf == "3m":
        return "5m", True, "3dk grafiğinde bağımsız 5dk NOVA V7 mikro-yapı motoru aktif"
    if tf == "2h":
        return "4h", True, "2sa grafiğinde doğrulanmış 4sa NOVA V7 makro swing motoru aktif"
    if tf in ("1d", "1w"):
        return "4h", True, "Günlük grafikte doğrulanmış 4sa NOVA V7 makro swing motoru aktif"
    return "15m", False, None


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


# ---------------------------------------------------------------------------
# NOVA_OMNI_APEX_V6 — 7 microstructure profiles (finer than `resolve_asset_group`, which stays backward compatible)
# ---------------------------------------------------------------------------
MICRO_PROFILES: tuple[str, ...] = (
    "GOLD_SPOT",
    "SILVER_HIGH_BETA",
    "FX_EURO_NY",
    "FX_TOKYO_COMMODITY",
    "US_EQUITY_INDEX",
    "CRYPTO_MAJOR",
    "CRYPTO_ALT",
)

_FX_TOKYO_SYMBOLS = frozenset({"USDJPY", "GBPJPY", "EURJPY", "AUDUSD", "AUDJPY", "NZDUSD", "CADJPY", "CHFJPY"})
_US_INDEX_SYMBOLS = frozenset({"NAS100", "US30", "SPX500", "US500", "US100", "NDX", "SPX", "DJI", "US2000"})


def resolve_microstructure_profile(symbol: str, asset_class: str) -> str:
    """Maps every tradable symbol onto one of the 7 `MICRO_PROFILES` by its real market mechanics."""
    sym_u = str(symbol or "").strip().upper()
    ac_u = str(asset_class or "").strip().upper()
    if sym_u in ("XAUUSD", "XAU/USD", "GOLD"):
        return "GOLD_SPOT"
    if sym_u in ("XAGUSD", "XAG/USD", "SILVER", "XPTUSD", "XPDUSD"):
        return "SILVER_HIGH_BETA"
    group = resolve_asset_group(symbol, asset_class)
    if group == "CRYPTO":
        return crypto_tier(sym_u)
    if group == "GOLD_METALS":
        return "SILVER_HIGH_BETA"
    if sym_u in _US_INDEX_SYMBOLS or ac_u in ("INDICES", "STOCKS", "EQUITIES"):
        return "US_EQUITY_INDEX"
    if sym_u.replace("/", "") in _FX_TOKYO_SYMBOLS or sym_u.endswith("JPY"):
        return "FX_TOKYO_COMMODITY"
    return "FX_EURO_NY"


# Per-profile feature switches (all calibrated on 45% Train + 25% Validation only; holdout untouched).
#
# Every switch below was ablated one-by-one on the Train (45%) and Validation (25%) slices of real cached OHLCV
# (17 deep symbols x 6 timeframes + 25-symbol 15m vault pool). A switch is ON only when it improved Net R without
# degrading Profit Factor on both slices (or clearly on Validation with neutral Train). Switches that lost on
# Train/Validation stay implemented but OFF (`crypto_gate_traps`, `crypto_book_policy`, `alt_breadth_floor`,
# `tokyo_books`), and can be enabled per call through `omni_overrides` for research.
# NOTE (2026-12-23 audit): this comment used to list `crypto_gate_session`, `crypto_sl_tier`, `crypto_reserve_lock`,
# `btc_leader`, `orb_specialist` and `gbp_wick_buffer` as OFF, but the table below has them ON. The table is what
# runs; their Train/Validation evidence is re-checked in the V7 walk-forward before any change.
OMNI_PROFILE_FEATURES: dict[str, dict[str, bool]] = {
    "GOLD_SPOT": {"pullback_reset": True},
    "SILVER_HIGH_BETA": {"silver_sl_only": True},
    "FX_EURO_NY": {"gbp_wick_buffer": True, "orb_specialist": True},
    "FX_TOKYO_COMMODITY": {"tokyo_unlock": True, "pullback_reset": True},
    "US_EQUITY_INDEX": {"nyse_unlock": True, "pullback_reset": True},
    "CRYPTO_MAJOR": {
        "profile_exits": True,
        "pullback_reset": True,
        "crypto_sweep_flow": True,
        "crypto_gate_chop": True,
        "crypto_gate_session": True,
        "crypto_sl_tier": True,
        "crypto_reserve_lock": True,
        "crypto_book_cleanup": True,
    },
    "CRYPTO_ALT": {
        "profile_exits": True,
        "pullback_reset": True,
        "crypto_sweep_flow": True,
        "crypto_gate_chop": True,
        "crypto_gate_session": True,
        "btc_leader": True,
        "crypto_sl_tier": True,
        "crypto_reserve_lock": True,
        "crypto_book_cleanup": True,
    },
}

_ALL_OMNI_FLAGS: tuple[str, ...] = (
    "silver_guard",
    "silver_sl_only",
    "gbp_wick_buffer",
    "tokyo_unlock",
    "tokyo_books",
    "nyse_unlock",
    "orb_specialist",
    "pullback_reset",
    "crypto_gate",
    "crypto_sweep_flow",
    "crypto_gate_chop",
    "crypto_gate_traps",
    "crypto_gate_session",
    "alt_breadth_floor",
    "btc_leader",
    "crypto_sl_tier",
    "crypto_reserve_lock",
    "crypto_book_policy",
    "crypto_book_cleanup",
    "profile_exits",
    # V7 pair x timeframe DNA switches (OFF unless a registry slot's `dna_features` turns them on after winning
    # Train + Validation in `tools/nova_dna_v7_tournament.py`)
    "dna_regime_router",
    "dna_early_be",
    "dna_stale_derisk",
    "v8_regime_priority",
    "v9_macro_gate",
    "v9_magnet_exit",
    "v9_wide_runner",
)


def resolve_omni_features(micro_profile: str, overrides: Optional[dict[str, bool]] = None) -> dict[str, bool]:
    base = {k: False for k in _ALL_OMNI_FLAGS}
    base.update(OMNI_PROFILE_FEATURES.get(micro_profile, {}))
    if overrides:
        for k, v in overrides.items():
            if k in base:
                base[k] = bool(v)
    return base


def is_nyse_cash_impulse(
    micro_profile: str, bar_ts: int, rvol: float, clv: float, direction: int, enabled: bool = True
) -> bool:
    """NYSE cash open (13:30-16:00 UTC) / power hour (18:30-20:30 UTC) directional, volume-confirmed close."""
    if not enabled or micro_profile != "US_EQUITY_INDEX":
        return False
    m = (int(bar_ts) // 60) % 1440
    in_win = (810 <= m < 960) or (1110 <= m < 1230)
    return bool(in_win and float(rvol) >= 1.20 and ((direction == 1 and clv >= 0.58) or (direction == -1 and clv <= 0.42)))


def is_shallow_asia_veto_exempt(micro_profile: str, enabled: bool = True) -> bool:
    """Tokyo/Sydney-driven pairs trade their primary session at 00:00-08:30 UTC: never apply the shallow-Asia veto."""
    return bool(enabled and micro_profile == "FX_TOKYO_COMMODITY")


def pullback_reset_allows(ext20_since_last: np.ndarray, clv_now: float, direction: int, st_dir_now: int, flow_ok: bool) -> bool:
    """True when price genuinely pulled back to EMA20 (|ext20| <= 0.45) since the last signal and re-closed with the wave."""
    if direction != st_dir_now or not flow_ok or ext20_since_last.size == 0:
        return False
    touched = float(np.min(np.abs(ext20_since_last))) <= 0.45
    dir_close = (clv_now >= 0.55) if direction == 1 else (clv_now <= 0.45)
    return bool(touched and dir_close)


_PROFILE_FAMILY_NAMES_TR: dict[str, str] = {
    "MICRO_VWAP_PULLBACK": "Mikro VWAP Dalga Geri Çekilmesi",
    "WAVE_PULLBACK": "Dalga İçi Geri Çekilme (EMA)",
    "MEGALODON": "Megalodon Çoklu-Aralık",
    "SMC_LIQ_SWEEP": "SMC Likidite Süpürmesi",
    "CRYPTO_SQUEEZE_EXPANSION": "Kripto Sıkışma-Patlama (BB/KC)",
    "VORTEX": "Vortex Pozitif/Negatif Akış",
    "ICHIMOKU": "Ichimoku Bulut Kırılımı",
    "SESSION_ORB_VWAP_IMPULSE": "Seans Açılış Aralığı + VWAP İvmesi",
}

_CRYPTO_FAST_PREFERRED: tuple[str, ...] = (
    "MICRO_VWAP_PULLBACK",
    "WAVE_PULLBACK",
    "MEGALODON",
    "SMC_LIQ_SWEEP",
    "CRYPTO_SQUEEZE_EXPANSION",
    "VORTEX",
)
_CRYPTO_FAST_DEMOTED = frozenset({"MFI_PIVOT_REV", "NADARAYA_ENV", "DONCHIAN_N", "SESSION_MACRO_BREAKOUT"})
_TOKYO_PREFERRED: tuple[str, ...] = ("WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "VORTEX", "ICHIMOKU")


def _family_template(fam: str) -> dict[str, Any]:
    for d in DEFAULT_RESPONSIVE_BENCH:
        if d["family"] == fam:
            return {k: v for k, v in d.items() if k != "side"}
    return {"family": fam, "name_tr": _PROFILE_FAMILY_NAMES_TR.get(fam, fam), "params": {}, "gate": "st_wave"}


def _apply_profile_book_policy(
    book: Sequence[dict[str, Any]],
    *,
    preferred: Sequence[str] = (),
    demoted: frozenset[str] = frozenset(),
    appended_starters: Sequence[str] = (),
    starters: int = 3,
    max_specs: int = 8,
) -> list[dict[str, Any]]:
    """Re-ranks one side's book: preferred families first (starters), demoted families last (reserve only)."""
    by_fam: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for sp in book:
        fam = str(sp.get("family") or "").upper()
        if fam and fam not in by_fam:
            by_fam[fam] = {k: v for k, v in sp.items() if k != "side"}
            order.append(fam)
    head = list(dict.fromkeys(list(preferred) + list(appended_starters)))
    for fam in head:
        if fam not in by_fam:
            by_fam[fam] = _family_template(fam)
    middle = [f for f in order if f not in head and f not in demoted]
    tail = [f for f in order if f not in head and f in demoted]
    ranked = (head + middle + tail)[:max_specs]
    out: list[dict[str, Any]] = []
    for rank, fam in enumerate(ranked):
        role = "starter" if (rank < starters and fam not in demoted) else "reserve"
        out.append({**by_fam[fam], "role": role})
    return out


def _cleanup_crypto_book_preserve_calibration(
    book: Sequence[dict[str, Any]],
    *,
    nova_tf: str,
    starters: int = 4,
    max_specs: int = 8,
) -> list[dict[str, Any]]:
    """
    Preserves each slot's Discovery-calibrated specialist parameters & empirical priors while:
      - On `30m`: demoting `GOLD_STOP_HUNT_WICK` from #1 starter to reserve so crypto-native engines lead.
      - On `1m..15m`: demoting raw breakout / weak MR (`SESSION_MACRO_BREAKOUT`, `DONCHIAN_N`, `MFI_PIVOT_REV`,
        `NADARAYA_ENV`) to reserve, keeping calibrated pullback/sweep/trend starters in front, and ensuring
        `CRYPTO_SQUEEZE_EXPANSION` + `MICRO_VWAP_PULLBACK` / `WAVE_PULLBACK` are available in the council.
    """
    entries = [{k: v for k, v in sp.items() if k != "side"} for sp in book if sp.get("family")]
    if nova_tf == "30m":
        kept = [e for e in entries if str(e["family"]).upper() != "GOLD_STOP_HUNT_WICK"]
        dem = [e for e in entries if str(e["family"]).upper() == "GOLD_STOP_HUNT_WICK"]
        merged = (kept + dem)[:max_specs]
        return [{**e, "role": "starter" if r < 3 else "reserve"} for r, e in enumerate(merged)]

    kept = [e for e in entries if str(e["family"]).upper() not in _CRYPTO_FAST_DEMOTED]
    dem = [e for e in entries if str(e["family"]).upper() in _CRYPTO_FAST_DEMOTED]
    existing_fams = {str(e["family"]).upper() for e in entries}
    ensured: list[dict[str, Any]] = []
    for req_fam in ("MICRO_VWAP_PULLBACK", "WAVE_PULLBACK", "CRYPTO_SQUEEZE_EXPANSION"):
        if req_fam not in existing_fams:
            ensured.append(_family_template(req_fam))
            existing_fams.add(req_fam)
    # Place calibrated kept engines first, then ensured crypto pullback/squeeze specialists, then demoted reserves
    merged = (kept + ensured + dem)[:max_specs]
    out: list[dict[str, Any]] = []
    for r, e in enumerate(merged):
        fam_u = str(e["family"]).upper()
        role = "starter" if (r < starters and fam_u not in _CRYPTO_FAST_DEMOTED) else "reserve"
        out.append({**e, "role": role})
    return out


def apply_omni_book_policy(
    long_book: list[dict[str, Any]],
    short_book: list[dict[str, Any]],
    *,
    micro_profile: str,
    nova_tf: str,
    features: dict[str, bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Returns `(long_book, short_book, starter_cap_override)`; `0` means keep the timeframe default."""
    fast = nova_tf in ("1m", "3m", "5m", "10m", "15m")
    if micro_profile in ("CRYPTO_MAJOR", "CRYPTO_ALT"):
        if fast and features.get("crypto_book_policy"):
            kw = dict(preferred=_CRYPTO_FAST_PREFERRED, demoted=_CRYPTO_FAST_DEMOTED, starters=3, max_specs=8)
            return _apply_profile_book_policy(long_book, **kw), _apply_profile_book_policy(short_book, **kw), 3
        if features.get("crypto_book_cleanup"):
            if fast:
                cap_c = 4
                return (
                    _cleanup_crypto_book_preserve_calibration(long_book, nova_tf=nova_tf, starters=cap_c),
                    _cleanup_crypto_book_preserve_calibration(short_book, nova_tf=nova_tf, starters=cap_c),
                    cap_c,
                )
            # Preserve BTC/USDT & ETH/USDT (`CRYPTO_MAJOR`) 30m/1h/4h calibrated pair books 100% untouched;
            # on `CRYPTO_ALT` 30m (group book), demote `GOLD_STOP_HUNT_WICK` to reserve without overriding starter_cap.
            if nova_tf == "30m" and micro_profile == "CRYPTO_ALT":
                has_gold_wick = any(str(s.get("family", "")).upper() == "GOLD_STOP_HUNT_WICK" for s in (long_book + short_book))
                if has_gold_wick:
                    return (
                        _cleanup_crypto_book_preserve_calibration(long_book, nova_tf="30m", starters=3),
                        _cleanup_crypto_book_preserve_calibration(short_book, nova_tf="30m", starters=3),
                        0,
                    )
    extra: list[str] = []
    if features.get("orb_specialist") and nova_tf in ("5m", "10m", "15m", "30m"):
        extra.append("SESSION_ORB_VWAP_IMPULSE")
    if micro_profile == "FX_TOKYO_COMMODITY" and features.get("tokyo_books"):
        kw2 = dict(preferred=_TOKYO_PREFERRED, appended_starters=extra, starters=4, max_specs=8)
        return _apply_profile_book_policy(long_book, **kw2), _apply_profile_book_policy(short_book, **kw2), 4
    if extra:
        lb = [dict(s) for s in long_book] + [{**_family_template(f), "role": "reserve"} for f in extra]
        sb = [dict(s) for s in short_book] + [{**_family_template(f), "role": "reserve"} for f in extra]
        return lb, sb, 0
    return long_book, short_book, 0


@lru_cache(maxsize=1)
def load_nova_registry() -> dict[str, Any]:
    if REGISTRY_PATH.exists():
        try:
            return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"engine_id": "NOVA", "engine_version": "NOVA_CORTEX_V5", "slots": {}, "pair_slots": {}}


def reload_nova_registry() -> dict[str, Any]:
    load_nova_registry.cache_clear()
    return load_nova_registry()


def filter_strictly_closed_bars(
    raw_bars: Sequence[dict[str, Any]], tf: str, now_ts: Optional[float] = None
) -> list[dict[str, Any]]:
    sec = TF_SEC_MAP.get(tf, 900)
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


DNA_EARLY_BE_TRIGGER_R = 0.60
DNA_EARLY_BE_BUFFER_R = 0.06
DNA_STALE_FRAC = 0.42
DNA_STALE_MIN_R = 0.38
GOLD_EARLY_BE_TRIGGER_R = 0.65  # V8: intraday gold locks fees once MFE >= 0.65R
V8_FEE_TRAP_MULT = 5.5  # V8: the first target must be at least 5.5x the round-trip cost
DNA_VETO_LABELS_TR: dict[str, str] = {
    "DNA_TREND_REGIME_MISSING": "Rejim yönlendirici: trend sinyali için ADX ≥ 21 ve verimlilik oranı ≥ 0.26 gerekli",
    "DNA_RANGE_EDGE_MISSING": "Rejim yönlendirici: ortalamaya dönüş sinyali aralığın kenarında değil (alt %30 / üst %30)",
    "DNA_MID_RANGE_CHOP": "Rejim yönlendirici: düşük ADX'li orta bant kararsızlığı (%42–%58) — sıkışma yok",
    "DNA_DI_OUTLIER": "Rejim yönlendirici: karşı yön DI aşırı güçlü — ters akışa girilmez",
}


def compute_dna_regime_arrays(c: np.ndarray, h: np.ndarray, lo: np.ndarray, win: int = 20, rng_win: int = 48) -> dict[str, np.ndarray]:
    """Causal regime features at each closed bar: efficiency ratio, lag-1 return autocorrelation, range position."""
    n = len(c)
    er = np.zeros(n, dtype=np.float64)
    acf1 = np.zeros(n, dtype=np.float64)
    rng_pct = np.full(n, 0.5, dtype=np.float64)
    if n <= win + 2:
        return {"er": er, "acf1": acf1, "rng_pct": rng_pct}
    absdiff = np.abs(np.diff(c, prepend=c[0]))
    csum = np.cumsum(absdiff)
    path = csum[win:] - csum[:-win]
    er[win:] = np.abs(c[win:] - c[:-win]) / np.maximum(path, 1e-12)
    r = np.diff(np.log(np.maximum(c, 1e-12)), prepend=np.log(max(c[0], 1e-12)))
    for i in range(win + 1, n):
        a = r[i - win + 1 : i + 1]
        b = r[i - win : i]
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa > 1e-12 and sb > 1e-12:
            acf1[i] = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
    for i in range(rng_win - 1, n):
        hi = float(np.max(h[i - rng_win + 1 : i + 1]))
        low = float(np.min(lo[i - rng_win + 1 : i + 1]))
        if hi - low > 1e-12:
            rng_pct[i] = (float(c[i]) - low) / (hi - low)
    return {"er": er, "acf1": acf1, "rng_pct": rng_pct}


def dna_regime_veto_code(
    reg: dict[str, np.ndarray], i: int, d: int, *, is_mean_rev: bool, adx_val: float, pdi: float, mdi: float, is_squeeze: bool
) -> str:
    """V7 dual-regime router: trend books need a trending tape, mean-reversion books need a range edge."""
    er, acf, rp = float(reg["er"][i]), float(reg["acf1"][i]), float(reg["rng_pct"][i])
    if (d == 1 and mdi >= 40.0 and mdi - pdi >= 20.0) or (d == -1 and pdi >= 40.0 and pdi - mdi >= 20.0):
        return "DNA_DI_OUTLIER"
    if adx_val < 21.0 and 0.42 <= rp <= 0.58 and not is_squeeze:
        return "DNA_MID_RANGE_CHOP"
    if is_mean_rev:
        if not (adx_val < 21.0 or acf < 0.0):
            return "DNA_RANGE_EDGE_MISSING"
        if (d == 1 and rp > 0.30) or (d == -1 and rp < 0.70):
            return "DNA_RANGE_EDGE_MISSING"
        return ""
    if not is_squeeze and not (adx_val >= 21.0 and er >= 0.26):
        return "DNA_TREND_REGIME_MISSING"
    return ""


V8_VETO_LABELS_TR = {
    "V8_DI_OUTLIER": "V8 rejim: karşı yönde aşırı güçlü DI — sinyal bekletildi",
    "V8_DEAD_MID_BOX": "V8 rejim: düşük hacimli ölü orta bant — patlama veya bant kenarı bekleniyor",
    "V8_TREND_BOOK_NO_PRIORITY": "V8 rejim: yatay piyasada trend uzmanı tek başına öncelik alamaz (konsensüs gerekli)",
    "V8_RANGE_BOOK_NO_PRIORITY": "V8 rejim: güçlü trendde dönüş uzmanı tek başına öncelik alamaz (bant kenarı veya konsensüs gerekli)",
}


def v8_regime_priority_code(
    reg: dict[str, np.ndarray], i: int, d: int, *, is_mean_rev: bool, adx_val: float, pdi: float, mdi: float,
    is_squeeze: bool, rvol: float,
) -> str:
    """
    V8 regime router. Instead of stacking a second hard veto, the regime decides WHICH book may lead alone on bar i:
    trend / impulse tape -> trend & breakout books; range / compression tape -> reversal & sweep books. Signals with
    multi-specialist consensus are never touched (the caller only asks for solo leaders). Two hard blocks remain:
    an extreme opposing DI and a low-volume dead mid-box.
    """
    er, rp = float(reg["er"][i]), float(reg["rng_pct"][i])
    if (d == 1 and mdi >= 40.0 and mdi - pdi >= 20.0) or (d == -1 and pdi >= 40.0 and pdi - mdi >= 20.0):
        return "V8_DI_OUTLIER"
    if adx_val < 21.0 and 0.42 <= rp <= 0.58 and rvol < 1.0 and not is_squeeze:
        return "V8_DEAD_MID_BOX"
    trending = (adx_val >= 21.0 and er >= 0.26) or rvol >= 1.45
    if is_mean_rev:
        at_edge = (d == 1 and rp <= 0.25) or (d == -1 and rp >= 0.75)
        return "" if (not trending or at_edge) else "V8_RANGE_BOOK_NO_PRIORITY"
    return "" if (trending or is_squeeze) else "V8_TREND_BOOK_NO_PRIORITY"


def get_slot_config(symbol: str, asset_group: str, nova_tf: str) -> dict[str, Any]:
    reg = load_nova_registry()
    slots = reg.get("slots") or {}
    pair_slots = reg.get("pair_slots") or {}

    pair_key = f"{symbol}|{nova_tf}"
    group_key = f"{asset_group}|{nova_tf}"

    if asset_group == "CRYPTO":
        if pair_key in pair_slots and pair_slots[pair_key].get("use_pair_override"):
            return pair_slots[pair_key]
        if group_key in slots and (slots[group_key].get("long_book") or slots[group_key].get("specialists")):
            return slots[group_key]
        if pair_key in pair_slots and (pair_slots[pair_key].get("long_book") or pair_slots[pair_key].get("specialists")):
            return pair_slots[pair_key]
    else:
        if (
            pair_key in pair_slots
            and pair_slots[pair_key].get("use_pair_override", True)
            and (pair_slots[pair_key].get("long_book") or pair_slots[pair_key].get("specialists"))
        ):
            return pair_slots[pair_key]
        if group_key in slots and (slots[group_key].get("long_book") or slots[group_key].get("specialists")):
            return slots[group_key]
        if pair_key in pair_slots and (pair_slots[pair_key].get("long_book") or pair_slots[pair_key].get("specialists")):
            return pair_slots[pair_key]

    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    lb = [{**d, "side": 1, "role": "starter" if k < 4 else "reserve"} for k, d in enumerate(DEFAULT_RESPONSIVE_BENCH[:6])]
    sb = [{**d, "side": -1, "role": "starter" if k < 4 else "reserve"} for k, d in enumerate(DEFAULT_RESPONSIVE_BENCH[:6])]
    return {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": f"{symbol} · {tf_tr} Bağımsız Dinamik AI Konseyi",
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
    """
    Computes strictly causal macro/internal bias array (`lookahead = 0`).
    MANDATE GUARANTEE: For `1m`, `5m`, and `10m`, evaluates ONLY the timeframe's OWN internal macro ribbon
    on its own native bars — NEVER uses `10m` to gate `1m` or `5m`!
    """
    n = len(closed_bars)
    bias_arr = np.zeros(n, dtype=np.int8)
    hadx_arr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return bias_arr, hadx_arr, TF_LABELS_TR.get(nova_tf, nova_tf)

    if nova_tf in ("1m", "5m", "10m", "4h"):
        x_own = E.indicators(closed_bars)
        c_o = x_own["c"]
        if nova_tf == "1m":
            l_m, l_s = (360, 1080) if n >= 1150 else (180, 540)
        elif nova_tf == "5m":
            l_m, l_s = (96, 288)
        elif nova_tf == "10m":
            l_m, l_s = (180, 540) if n >= 600 else (72, 216)
        else:
            l_m, l_s = (50, 200)
        e_mid = _ema(c_o, l_m)
        e_slow = _ema(c_o, l_s)
        adx_o = x_own["adx"]
        for i in range(55, n):
            adx_v = float(adx_o[i]) if math.isfinite(adx_o[i]) else 0.0
            hadx_arr[i] = adx_v
            if c_o[i] > e_mid[i] > e_slow[i] and adx_v >= 24.0:
                bias_arr[i] = 2
            elif c_o[i] >= e_slow[i]:
                bias_arr[i] = 1
            elif c_o[i] < e_mid[i] < e_slow[i] and adx_v >= 24.0:
                bias_arr[i] = -2
            else:
                bias_arr[i] = -1
        return bias_arr, hadx_arr, TF_LABELS_TR.get(nova_tf, nova_tf)

    ltf_sec = TF_SEC_MAP.get(nova_tf, 900)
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
    cal_stale = False
    cal_age_sec: Optional[float] = None
    intel = btc_intel = None
    try:
        from app.ai import news_feed

        if getattr(news_feed, "_calendar_cache", None):
            cal_st = news_feed.calendar_status(now_ts=now_ts)
            cal_stale = bool(cal_st.get("stale"))
            cal_age_sec = cal_st.get("fetched_age_sec")
            calendar = news_feed.get_economic_calendar(now_ts=now_ts) if not cal_stale else None
    except Exception:
        calendar = None
    try:
        from app.news.service import news_intel_service

        intel = news_intel_service.get_cached_pair_intel_sync(symbol, now_ts=now_ts)
        btc_intel = (
            news_intel_service.get_cached_pair_intel_sync("BTC/USDT", now_ts=now_ts)
            if symbol != "BTC/USDT"
            else None
        )
    except Exception:
        intel = btc_intel = None
    return evaluate_news_risk(
        symbol,
        direction,
        calendar=calendar,
        intel=intel,
        btc_intel=btc_intel,
        now_ts=now_ts,
        calendar_stale=cal_stale,
        calendar_age_sec=cal_age_sec,
    )


_ALLOWED_RAW_GATE_FAMILIES = frozenset(
    set(MEAN_REV_FAMILIES) | {"SESSION_MACRO_BREAKOUT", "MACRO_RSI_PULLBACK"}
)


def _normalize_book_entries(book: Sequence[dict[str, Any]], side: int, starter_cap: int = 3) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rank, sp in enumerate(book):
        fam = str(sp.get("family") or "").upper()
        raw_gate = str(sp.get("gate") or ("ema200" if sp.get("ema200_gate") else "st_wave"))
        if raw_gate == "raw" and fam not in _ALLOWED_RAW_GATE_FAMILIES:
            eff_gate = "st_wave"
        else:
            eff_gate = raw_gate
        orig_role = str(sp.get("role") or ("starter" if rank < starter_cap else "reserve"))
        eff_role = "reserve" if rank >= starter_cap else orig_role
        out.append({**sp, "side": side, "gate": eff_gate, "role": eff_role})
    return out


def _resolve_dual_books(
    slot: dict[str, Any], nova_tf: str = "1h", starter_cap_override: int = 0
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lb = slot.get("long_book")
    sb = slot.get("short_book")
    cap = 4 if nova_tf == "5m" else (6 if nova_tf in ("1m", "3m", "10m", "15m") else 3)
    if starter_cap_override > 0:
        cap = int(starter_cap_override)
    if lb and sb:
        return _normalize_book_entries(lb, 1, starter_cap=cap), _normalize_book_entries(sb, -1, starter_cap=cap)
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


_SH_MODE_ALIAS = {
    "WICK_RETEST": "LIMIT_PULLBACK", "LIMIT_PULLBACK": "LIMIT_PULLBACK", "BODY_CLOSE_CONFIRM": "BODY_CLOSE_CONFIRM", "MARKET": "MARKET",
    # V10.1: strict plans (cancel / expire instead of a late market fill); short aliases resolve to the strict default
    "BODY_CLOSE_STRICT": "BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT": "LIMIT_PULLBACK_STRICT",
    "CONFIRM": "BODY_CLOSE_STRICT", "LIMIT": "LIMIT_PULLBACK_STRICT",
}


class EntryPolicyResolver:
    """
    V10 entry plan for each emitted signal. Two sources:
      * the slot's static `entry_policy` (chosen by the walk-forward protocol; applies to the whole series, like any
        registry slot change, and is covered by the slot's calibration cutoff);
      * the live self-healing timeline [(activated_ts, policy[regime][sub_engine]), ...]: a signal uses the policy
        that was ACTIVE when its bar closed, so a fix learned today never rewrites yesterday's outcomes.
    """

    def __init__(self, static: Any, timeline: Optional[list[tuple[int, dict[str, Any]]]]) -> None:
        st = static if isinstance(static, dict) else {}
        self.base = {
            "mode": _SH_MODE_ALIAS.get(str(st.get("mode", "MARKET")).upper(), "MARKET"),
            "frac": float(st.get("frac", 0.0) or 0.0),
            "wait": int(st.get("wait", 3) or 3),
            "sl_buffer_atr": float(st.get("sl_buffer_atr", 0.0) or 0.0),
            "exit_override": st.get("exit_override"),
            "source": "SLOT" if st else "DEFAULT",
        }
        self.fam = st.get("families") if isinstance(st.get("families"), dict) else {}
        self.timeline = sorted(timeline or [], key=lambda z: int(z[0]))
        self._ts = [int(z[0]) for z in self.timeline]
        self._a: Optional[dict[str, np.ndarray]] = None

    def resolve(self, fam: str, i: int, close_ts: int, x: dict[str, np.ndarray]) -> dict[str, Any]:
        out = dict(self.base)
        fo = self.fam.get(fam)
        if isinstance(fo, dict):
            out.update({k: fo[k] for k in ("mode", "frac", "wait", "sl_buffer_atr", "exit_override") if k in fo})
            out["mode"] = _SH_MODE_ALIAS.get(str(out["mode"]).upper(), "MARKET")
            out["source"] = "SLOT_FAMILY"
        if not self.timeline:
            return out
        import bisect

        k = bisect.bisect_right(self._ts, int(close_ts)) - 1
        if k < 0:
            return out
        from app.nova import self_healing as _sh

        if self._a is None:
            self._a = {"t": x["t"].astype(np.int64), "o": x["o"], "h": x["h"], "l": x["lo"], "c": x["c"]}
        regime, _, _ = _sh.classify_regime(self._a, i + 1)
        cell = (self.timeline[k][1].get(regime) or {}).get(_sh.sub_engine_for(fam))
        if not isinstance(cell, dict):
            return out
        mode, frac = _sh.effective_entry(cell)
        mode = _SH_MODE_ALIAS.get(mode, "MARKET")
        buf = float(cell.get("sl_buffer_atr") or 0.0)
        exo = cell.get("exit_override")
        if mode != "MARKET" or buf > 0 or exo:
            out.update({"mode": mode, "frac": frac, "sl_buffer_atr": buf, "exit_override": exo or out.get("exit_override"),
                        "source": "SELF_HEAL", "regime": regime, "activated_ts": int(self._ts[k])})
        return out


def _entry_plan_fields(sim: dict[str, Any], plan: dict[str, Any], t_arr: np.ndarray, tf_sec: int, n: int) -> dict[str, Any]:
    if plan["mode"] == "MARKET" and not plan["sl_buffer_atr"] and not plan.get("exit_override"):
        return {}
    f: dict[str, Any] = {
        "entry_plan": {k: plan.get(k) for k in ("mode", "frac", "wait", "sl_buffer_atr", "exit_override", "source", "regime", "activated_ts")},
        "entry_fill": sim.get("entry_fill", "MARKET"),
    }
    if sim.get("entry_limit_price") is not None:
        f["entry_limit_price"] = sim["entry_limit_price"]
    eb = sim.get("entry_bar_idx")
    if eb is not None and int(eb) < n and sim.get("entry_fill") in ("LIMIT", "CONFIRM", "FALLBACK_MARKET"):
        f["entry_ts"] = int(t_arr[int(eb)])
    return f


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
    crypto_sector_timeline: Optional[dict[str, np.ndarray]] = None,
    htf_filter_enabled: bool = True,
    orderflow_filter_enabled: bool = True,
    session_news_shield_enabled: bool = True,
    dynamic_exit_enabled: bool = True,
    adaptive_weights_pack: Optional[dict[str, Any]] = None,
    use_stored_derivatives: bool = False,
    live_news_check: bool = False,
    now_ts: Optional[float] = None,
    exit_plan: NovaExitPlan = DEFAULT_NOVA_EXIT,
    paper_outcomes: Optional[Sequence[dict[str, Any]]] = None,
    cost_mult: float = 1.0,
    slippage_bps: float = 0.0,
    entry_delay_bars: int = 0,
    btc_leader_timeline: Optional[dict[str, np.ndarray]] = None,
    omni_overrides: Optional[dict[str, bool]] = None,
    self_heal_timeline: Optional[list[tuple[int, dict[str, Any]]]] = None,
    live_meta_gate: Optional[dict[str, Any]] = None,
    precision_shield: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Non-blocking causal evaluation of the independent `(symbol, nova_tf)` dynamic engine across `closed_bars`
    (`synthetic: false`, `lookahead = 0`) with:
      - Dedicated XAUUSD Microstructure (`gold_microstructure.py`)
      - Top 10 Crypto Sector Dynamic Regime Layer (`crypto_sector.py`)
      - Self-Learning `MAE_R / MFE_R` Contextual Bandit & Online SGD Reserve/Continuation Promoter (`dynamic_brain.py`)
    """
    asset_group = resolve_asset_group(symbol, asset_class)
    is_gold = str(symbol or "").upper() in ("XAUUSD", "XAGUSD") or asset_group == "GOLD_METALS"
    micro_profile = resolve_microstructure_profile(symbol, asset_class)
    slot = get_slot_config(symbol, asset_group, nova_tf)
    from app.nova.core_override import apply_core_override
    from app.nova.unified_ai_core import evaluate_unified_core_sync, is_core_slot

    slot = apply_core_override(slot, symbol, nova_tf)  # V11.2: blind-validated daily core override (never on locked winners)

    if is_core_slot(slot):
        # V11/V13.4: the unified AI core is the single decision path for this cell (honoring precision_shield when un-overridden)
        return evaluate_unified_core_sync(closed_bars, slot, symbol=symbol, asset_class=asset_class, nova_tf=nova_tf,
                                          decimals=decimals, now_ts=now_ts, cost_mult=cost_mult,
                                          btc_leader_timeline=btc_leader_timeline, precision_shield=precision_shield)
    from app.nova.anti_gravity_v6 import evaluate_v6_cell_sync
    from app.nova.gold_engine import GOLD_BANNED_FLAGS, evaluate_v6_sync, is_gold, is_v6_slot

    if is_gold(symbol) and is_v6_slot(slot):
        # V12: this XAUUSD timeframe runs the frozen Anti-Gravity V6 engine (commit 1d31f59), gold-only learning data
        gold_shield = (
            precision_shield
            if isinstance(precision_shield, dict) and bool(precision_shield.get("active", True)) and nova_tf not in ("5m", "10m")
            else None
        )
        return evaluate_v6_sync(
            closed_bars, nova_tf=nova_tf, asset_class=asset_class, decimals=decimals, consensus_only=consensus_only,
            aplus_only=aplus_only or bool((gold_shield or {}).get("aplus_only")), htf_closed_bars=htf_closed_bars, htf_filter_enabled=htf_filter_enabled,
            orderflow_filter_enabled=orderflow_filter_enabled, session_news_shield_enabled=session_news_shield_enabled,
            dynamic_exit_enabled=dynamic_exit_enabled, adaptive_weights_pack=adaptive_weights_pack,
            use_stored_derivatives=use_stored_derivatives, live_news_check=live_news_check, now_ts=now_ts,
            paper_outcomes=paper_outcomes, cost_mult=cost_mult, slippage_bps=slippage_bps,
            entry_delay_bars=entry_delay_bars, precision_shield=gold_shield,
        )
    if is_v6_slot(slot):
        # V12.1: any other cell (crypto / FX / indices / silver) may run the frozen Anti-Gravity V6 engine as its piece,
        # with its own learning namespace only (crypto timelines reach crypto cells only)
        return evaluate_v6_cell_sync(
            closed_bars, symbol=symbol, asset_class=asset_class, nova_tf=nova_tf, decimals=decimals,
            consensus_only=consensus_only, aplus_only=aplus_only, htf_closed_bars=htf_closed_bars,
            htf_filter_enabled=htf_filter_enabled, orderflow_filter_enabled=orderflow_filter_enabled,
            session_news_shield_enabled=session_news_shield_enabled, dynamic_exit_enabled=dynamic_exit_enabled,
            adaptive_weights_pack=adaptive_weights_pack, use_stored_derivatives=use_stored_derivatives,
            live_news_check=live_news_check, now_ts=now_ts, paper_outcomes=paper_outcomes, cost_mult=cost_mult,
            slippage_bps=slippage_bps, entry_delay_bars=entry_delay_bars, btc_leader_timeline=btc_leader_timeline,
            crypto_sector_timeline=crypto_sector_timeline, precision_shield=precision_shield,
        )
    slot_dna = slot.get("dna_features") if isinstance(slot.get("dna_features"), dict) else {}
    feats = resolve_omni_features(micro_profile, {**slot_dna, **(omni_overrides or {})})
    if is_gold(symbol):
        # V12: crypto trend / exit chokes never run on gold (0.22R early-BE scratches vs 0.85R losses)
        for _f in GOLD_BANNED_FLAGS:
            if _f in feats:
                feats[_f] = False
    entry_resolver = EntryPolicyResolver(slot.get("entry_policy"), self_heal_timeline)
    # V10.1 precision books: optional minimum number of independent clusters on the fast timeframes
    min_confluence = int(slot.get("min_confluence") or 1) if nova_tf in ("1m", "5m", "10m", "15m") else 1
    from app.nova.crypto_engine import (
        CRYPTO_POST_SL_COOLDOWN,
        compute_causal_crypto_chop_arrays,
        evaluate_crypto_fast_chop_gate,
        is_crypto_fast_chop_protected_cell,
    )
    from app.nova.fx_index_fast_gate import (
        FX_INDEX_POST_SL_COOLDOWN,
        classify_tradfi_fast_domain,
        compute_causal_tradfi_fast_arrays,
        evaluate_tradfi_fast_session_and_chop_gate,
        is_fx_index_silver_fast_protected_cell,
        upgrade_tradfi_entry_to_strict,
    )

    crypto_fast_chop_guard = is_crypto_fast_chop_protected_cell(symbol, asset_group, nova_tf)
    tradfi_fast_guard = is_fx_index_silver_fast_protected_cell(symbol, asset_class or asset_group, nova_tf)
    tradfi_fast_domain = classify_tradfi_fast_domain(symbol, asset_class or asset_group) if tradfi_fast_guard else ""
    crypto_sl_cooldown_bars = (
        int(CRYPTO_POST_SL_COOLDOWN.get(nova_tf, 0))
        if crypto_fast_chop_guard
        else (int(FX_INDEX_POST_SL_COOLDOWN.get(nova_tf, 0)) if tradfi_fast_guard else 0)
    )
    # V11.2 + V12.4 + V12.6: one active trade per direction on recalibrated slots, non-locked fast-TF crypto, and non-locked fast-TF FX/Indices/Silver
    one_open_per_side = bool(slot.get("one_open_per_side")) or crypto_fast_chop_guard or tradfi_fast_guard
    shield_cfg = (
        precision_shield
        if isinstance(precision_shield, dict)
        and bool(precision_shield.get("active", True))
        and not slot.get("core_override")
        and f"{str(symbol or '').strip().upper()}|{nova_tf}" not in ("XAUUSD|5m", "XAUUSD|10m")
        else None
    )
    shield_activated_ts = int(shield_cfg.get("activated_ts") or 0) if shield_cfg else 0
    shield_full_window_quarantine = bool(shield_cfg.get("full_window_quarantine", True)) if shield_cfg else False
    shield_aplus_only = bool(shield_cfg.get("aplus_only", True)) if shield_cfg else False
    shield_min_conf = max(2, int(shield_cfg.get("min_confluence") or 2)) if shield_cfg else 2
    shield_p_min = float(shield_cfg.get("p_min") or 0.64) if shield_cfg else 0.64
    shield_strict_entry = bool(shield_cfg.get("strict_entry", True)) if shield_cfg else False
    open_until: dict[int, int] = {1: -1, -1: -1}
    warmup_n = NOVA_WARMUP_BARS_MACRO if (nova_tf in ("4h", "1d") and feats["v9_macro_gate"]) else NOVA_WARMUP_BARS
    is_crypto_alt = micro_profile == "CRYPTO_ALT"
    raw_lb = slot.get("long_book")
    raw_sb = slot.get("short_book")
    cap_override = 0
    if raw_lb and raw_sb:
        pol_lb, pol_sb, cap_override = apply_omni_book_policy(
            list(raw_lb), list(raw_sb), micro_profile=micro_profile, nova_tf=nova_tf, features=feats
        )
        slot_eff = {**slot, "long_book": pol_lb, "short_book": pol_sb}
    else:
        slot_eff = slot
    long_book, short_book = _resolve_dual_books(slot_eff, nova_tf, starter_cap_override=cap_override)
    specs_dual = long_book + short_book
    tf_sec = TF_SEC_MAP.get(nova_tf, 900)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    cost_rate = cost_rate_for_asset(symbol, asset_class) * max(0.0, float(cost_mult))
    is_micro_tf = nova_tf in ("1m", "5m", "10m")
    raw_input_count = len(closed_bars)
    synthetic_dropped = sum(1 for b in closed_bars if isinstance(b, dict) and b.get("synthetic"))

    n = raw_input_count
    if n < warmup_n + 2 or not specs_dual:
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
                "summary_tr": f"{tf_tr} bağımsız motoru için en az {warmup_n + 2} kapanmış mum gerekiyor ({n} mevcut).",
            },
        }

    # Hard guard: ensure zero synthetic candles ever enter the engine or self-learning AI brain!
    bars_list = [b for b in closed_bars if not b.get("synthetic")]
    n = len(bars_list)
    if n < warmup_n + 2:
        return evaluate_nova_series_sync([], symbol=symbol, asset_class=asset_class, nova_tf=nova_tf, decimals=decimals)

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
    st_dir, e20 = compute_timeframe_wave_state(h, lo, c, atr_s, nova_tf)
    ext50 = (c - e50) / atr_s
    ext20_arr = (c - e20) / atr_s
    rsi_s = np.nan_to_num(rsi14, nan=50.0)
    clv = (c - lo) / np.maximum(h - lo, 1e-9)
    dna_regime = compute_dna_regime_arrays(c, h, lo) if (feats["dna_regime_router"] or feats["v8_regime_priority"]) else None
    _vm30 = np.nan_to_num(x["vol_mean30"], nan=0.0)
    rvol_arr = np.where(_vm30 > 0, np.asarray(vol, dtype=np.float64) / np.maximum(_vm30, 1e-12), 1.0)  # no volume -> neutral
    q_slot = ((adaptive_weights_pack or {}).get("quarantine") or {}).get(f"{symbol}|{nova_tf}")
    macro_arr = structural_context(x)["mi"] if feats["v9_macro_gate"] else None
    tf_sec_q = float(TF_SEC_MAP.get(nova_tf, 900))

    # 1. Causal Context Ribbon (self-contained on own bars for 1m/5m/10m — ZERO 10m gatekeeping!)
    htf_bias_arr, _htf_adx_arr, parent_tf_tr = build_causal_htf_bias_array(bars_list, nova_tf, htf_closed_bars)

    # 2. Asset & Sector Specialization Layers
    cvd_z_arr = np.zeros(n, dtype=np.float64)
    cvd_div_arr = np.zeros(n, dtype=np.float64)
    fund_pct_arr = np.full(n, np.nan, dtype=np.float64)
    oi_delta_arr = np.full(n, np.nan, dtype=np.float64)
    killzone_arr = np.zeros(n, dtype=np.int8)
    judas_bull_arr = np.zeros(n, dtype=np.float64)
    judas_bear_arr = np.zeros(n, dtype=np.float64)

    gold_pack: dict[str, np.ndarray] | None = None
    sector_pack: dict[str, np.ndarray] | None = None
    crypto_pack: dict[str, np.ndarray] | None = None
    btc_align: dict[str, np.ndarray] | None = None
    rvol20 = np.ones(n, dtype=np.float64)

    if asset_group == "CRYPTO":
        tb_arr = extract_taker_buy_array(bars_list)
        cvd_pack = compute_kline_taker_cvd_arrays(o, h, lo, c, vol, tb_arr)
        cvd_z_arr = cvd_pack["taker_cvd_zscore"]
        cvd_div_arr = cvd_pack["cvd_price_divergence"]
        sector_pack = align_crypto_sector_to_bars(bars_list, tf_sec, crypto_sector_timeline)
        if any(feats[k] for k in ("crypto_sweep_flow", "crypto_gate_chop", "crypto_gate_traps", "crypto_gate_session", "crypto_sl_tier")):
            crypto_pack = compute_crypto_microstructure_arrays(
                times=t_arr,
                opens=o,
                highs=h,
                lows=lo,
                closes=c,
                volumes=vol,
                atr14=atr_s,
                adx=adx,
                cvd_z=cvd_z_arr,
                tf_sec=tf_sec,
                nova_tf=nova_tf,
                symbol=symbol,
            )
        if feats["btc_leader"] and is_crypto_alt and btc_leader_timeline is not None:
            btc_align = align_btc_leader_to_altcoin(
                symbol=symbol,
                alt_times=t_arr,
                alt_highs=h,
                alt_lows=lo,
                alt_cvd_z=cvd_z_arr,
                tf_sec=tf_sec,
                btc_timeline=btc_leader_timeline,
            )
        if use_stored_derivatives:
            try:
                oi_arr, fz_arr = derivatives_store.load_series_for_timestamps_sync(symbol, t_arr)
                oi_delta_arr = oi_arr
                fund_pct_arr = np.where(np.isfinite(fz_arr), fz_arr * 0.010 + 0.010, np.nan)
            except Exception:
                pass
    else:
        for idx_v in range(20, n):
            mv = float(np.mean(vol[idx_v - 19 : idx_v + 1]))
            rvol20[idx_v] = float(vol[idx_v]) / mv if mv > 1e-9 else 1.0
        kz_pack = compute_asia_and_killzone_arrays(t_arr, o, h, lo, c, atr, rvol20)
        killzone_arr = kz_pack["killzone_code"]
        judas_bull_arr = kz_pack["judas_bull"]
        judas_bear_arr = kz_pack["judas_bear"]
        if is_gold:
            beta = 1.22 if (micro_profile == "SILVER_HIGH_BETA" and (feats["silver_guard"] or feats["silver_sl_only"])) else 1.0
            gold_pack = compute_gold_microstructure_arrays(
                t_arr, o, h, lo, c, vol, atr_s, timeframe=nova_tf, metal_beta_scale=beta
            )

    # 3. Evaluate all 12 Dual-Book Specialists + Precompute Strictly Causal Paper-Trade Outcomes (`exit_bar_idx <= i`)
    m_cnt = len(specs_dual)
    is_fast_intraday = nova_tf in ("1m", "3m", "5m", "10m", "15m")
    # Preserve BTC/USDT & ETH/USDT (`CRYPTO_MAJOR`) 30m/1h/4h winning engine profile untouched
    is_major_crypto_htf = micro_profile == "CRYPTO_MAJOR" and not is_fast_intraday
    sl_mult_tf = 1.13 if (asset_group != "CRYPTO" and nova_tf in ("1m", "5m", "10m", "15m", "30m")) else 1.04
    if asset_group == "CRYPTO" and feats["crypto_sl_tier"] and not is_major_crypto_htf:
        sl_mult_tf = crypto_base_sl_scale(symbol, nova_tf)
    elif micro_profile == "SILVER_HIGH_BETA" and (feats["silver_guard"] or feats["silver_sl_only"]):
        sl_mult_tf = 1.24 if nova_tf in ("1m", "5m", "10m", "15m", "30m") else 1.13
    elif str(symbol).upper() == "GBPUSD" and feats["gbp_wick_buffer"] and nova_tf in ("1m", "5m", "10m", "15m", "30m"):
        sl_mult_tf = 1.18
    sig_m = np.zeros((m_cnt, n), dtype=np.int8)
    sl_v = np.zeros(m_cnt, dtype=np.float64)
    ledger_w = np.ones(m_cnt, dtype=np.float64)
    ledger_st: list[str] = []
    archetypes: list[str] = []
    prior_wrs = np.full(m_cnt, 0.64, dtype=np.float64)
    prior_edge_mults = np.ones(m_cnt, dtype=np.float64)

    for idx_s, sp in enumerate(specs_dual):
        sd = int(sp["side"])
        fam = str(sp["family"])
        gmode = str(sp.get("gate") or ("ema200" if sp.get("ema200_gate") else ("raw" if fam in MEAN_REV_FAMILIES else "st_wave")))
        sa, sld = evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, fam, sp.get("params"), gmode, nova_tf=nova_tf)
        sig_m[idx_s] = np.where(sa == sd, sd, 0).astype(np.int8)
        sl_v[idx_s] = float(sp.get("sl_atr") or sld or 1.75) * sl_mult_tf
        ad_w, ad_st = resolve_specialist_weight(adaptive_weights_pack, symbol, nova_tf, fam)
        ledger_w[idx_s] = ad_w
        ledger_st.append(ad_st)
        archetypes.append(family_archetype(fam))
        prior_wrs[idx_s] = float(sp.get("wr") or (sp.get("disc") or {}).get("wr") or 64.0) / 100.0
        p_pf = float(sp.get("pf") or (sp.get("disc") or {}).get("pf") or 1.45)
        if is_fast_intraday:
            prior_edge_mults[idx_s] = min(1.24, max(0.84, 0.86 + 0.14 * (p_pf - 1.0)))

    # Initialize Self-Learning Contextual Bandit + MAE_R/MFE_R Online SGD Brain
    brain = CausalDynamicBrain(num_specialists=m_cnt, prior_wrs=prior_wrs)
    spec_indices_by_family_side: dict[tuple[str, int], list[int]] = {}
    for idx_s, sp in enumerate(specs_dual):
        fk = (str(sp["family"]).strip().upper(), int(sp["side"]))
        spec_indices_by_family_side.setdefault(fk, []).append(idx_s)

    # Causally schedule persisted `/test` paper-trade outcomes strictly at `bar_close_ts >= outcome.closed_ts`
    bar_close_ts_arr = t_arr.astype(np.int64) + int(tf_sec)
    warmup_close_ts = int(bar_close_ts_arr[warmup_n - 1])
    last_series_close_ts = int(bar_close_ts_arr[n - 1])
    eval_cutoff_ts = int(now_ts) if now_ts is not None else last_series_close_ts
    paper_events_at: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for po in paper_outcomes or ():
        if not isinstance(po, dict):
            continue
        if str(po.get("engine_version") or NOVA_ENGINE_VERSION) != NOVA_ENGINE_VERSION:
            continue
        c_ts = int(po.get("closed_ts") or 0)
        if c_ts <= 0 or c_ts > eval_cutoff_ts or c_ts > last_series_close_ts:
            continue
        if c_ts <= warmup_close_ts:
            brain.ingest_verified_paper_outcome(
                po,
                spec_indices_by_family_side=spec_indices_by_family_side,
                bar_idx=warmup_n - 1,
            )
        else:
            due_i = int(np.searchsorted(bar_close_ts_arr, c_ts, side="left"))
            if warmup_n <= due_i < n:
                paper_events_at[due_i].append(po)

    spec_events_at: list[list[tuple[int, int, float, float, float]]] = [[] for _ in range(n)]
    for idx_s in range(m_cnt):
        nz = np.flatnonzero(sig_m[idx_s, warmup_n : n - 1]) + warmup_n
        b_m = -1
        fam_s = str(specs_dual[idx_s]["family"])
        plan_s = select_nova_exit_plan(
            fam_s,
            quality_grade="A",
            dynamic_enabled=dynamic_exit_enabled,
            fallback_plan=exit_plan,
            timeframe=nova_tf,
            micro_profile=micro_profile,
            profile_exits_enabled=feats["profile_exits"],
        )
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
                warmup_bars=warmup_n,
                slippage_bps=slippage_bps,
                entry_delay_bars=entry_delay_bars,
            )
            if sim_p is None or not sim_p["resolved"] or sim_p["exit_bar_idx"] is None:
                continue
            ex_i = int(sim_p["exit_bar_idx"])
            b_m = j + 2
            if ex_i < n:
                adx_j = float(adx[j]) if math.isfinite(adx[j]) else 20.0
                ae_j = float(sector_pack["sector_atr_exp"][j]) if sector_pack is not None else 1.0
                sw_j = (int(sector_pack["regime_code"][j]) == 3) if sector_pack is not None else (
                    int(gold_pack["session_code"][j]) == 0 if gold_pack is not None else False
                )
                ctx_j = brain.context_id(adx_j, ae_j, sw_j)
                spec_events_at[ex_i].append(
                    (idx_s, ctx_j, float(sim_p["net_r"]), float(sim_p["mae_r"]), float(sim_p["mfe_r"]))
                )

    council_resolutions_at: list[list[tuple[float, float, float, float, int, float, bool, str, np.ndarray]]] = [
        [] for _ in range(n)
    ]
    council_rebounds_at: list[list[tuple[int, int, float, float]]] = [[] for _ in range(n)]
    sl_cooldown_events_at: list[list[int]] = [[] for _ in range(n)]
    last_sl_exit_by_side: dict[int, int] = {1: -10**9, -1: -10**9}
    crypto_chop_pack = compute_causal_crypto_chop_arrays(x, nova_tf) if crypto_fast_chop_guard else None
    tradfi_fast_pack = compute_causal_tradfi_fast_arrays(x) if tradfi_fast_guard else None

    giveback_heat = 0.0
    wick_sweep_heat = 0.0
    chop_whipsaw_heat = 0.0
    counter_wave_heat = 0.0

    base_same_dir_gap = 5 if nova_tf == "1m" else (2 if nova_tf in ("5m", "10m", "15m") else 2)
    last_emit_idx = -999
    last_emit_dir = 0
    last_emit_price = 0.0
    last_veto_tr = ""
    last_veto_code = "NO_SPECIALIST_TRIGGER"
    last_bar_contributions: list[dict[str, Any]] = []
    news_shield_tr = "Temiz (Aktif Makro Şok Yok)"
    signals: list[dict[str, Any]] = []

    for i in range(warmup_n, n):
        for d_sl in sl_cooldown_events_at[i]:
            last_sl_exit_by_side[d_sl] = i

        # A0) Time-decay cooling recovery for underused specialists + causal `/test` paper outcomes closing <= bar `i`
        brain.maybe_recover_cooled_arms(i, recovery_bars=36)
        for po_due in paper_events_at[i]:
            brain.ingest_verified_paper_outcome(
                po_due,
                spec_indices_by_family_side=spec_indices_by_family_side,
                bar_idx=i,
            )

        # A) Strictly causal specialist paper-trade updates closing ON bar `i` (positive mae_r & mfe_r!)
        for idx_s, ctx_j, nr_p, mae_p, mfe_p in spec_events_at[i]:
            brain.update_specialist_paper_close(idx_s, ctx_j, nr_p, mae_p, mfe_p, bar_idx=i)

        # B) Strictly causal AI Brain & Failure-Pathology updates from council signals closing ON bar `i`
        for nr_c, mae_c, mfe_c, mfe_bsl, b_held, adx_e, w_al, f_k, f_vec in council_resolutions_at[i]:
            brain.update_council_trade_close(
                net_r=nr_c,
                mae_r=mae_c,
                mfe_r=mfe_c,
                mfe_before_sl_r=mfe_bsl,
                feat_at_entry=f_vec,
            )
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
        ext20_i = float(ext20_arr[i])
        clv_i = float(clv[i])
        h_bias = int(htf_bias_arr[i])

        b_state = brain.dynamic_geometry_and_discovery_state()
        ae_i = float(sector_pack["sector_atr_exp"][i]) if sector_pack is not None else 1.0
        is_sweep_ctx = (
            (int(sector_pack["regime_code"][i]) == 3)
            if sector_pack is not None
            else (int(gold_pack["session_code"][i]) == 0 if gold_pack is not None else (adx_val < 19.0))
        )
        ctx_i = brain.context_id(adx_val, ae_i, is_sweep_ctx)

        ai_fast_harvest = dynamic_exit_enabled and (b_state["fast_harvest"] or giveback_heat >= 1.10)
        ai_sl_buffer = max(
            float(b_state["sl_mult"]),
            1.15 if wick_sweep_heat >= 0.85 else (1.07 if wick_sweep_heat >= 0.45 else 0.96),
        )
        if gold_pack is not None:
            ai_sl_buffer = max(ai_sl_buffer, float(gold_pack["sl_shock_buf"][i]))
        if sector_pack is not None:
            ai_sl_buffer = max(ai_sl_buffer, float(sector_pack["sl_cluster_buf"][i]))
        if crypto_pack is not None and feats["crypto_sl_tier"] and not is_major_crypto_htf:
            wick_ext_i = float(crypto_pack["wick_sl_mult"][i]) / max(sl_mult_tf, 1e-9)
            ai_sl_buffer = max(ai_sl_buffer, wick_ext_i)

        mr_boost = 1.32 if (chop_whipsaw_heat >= 0.80 and chop_whipsaw_heat >= counter_wave_heat) else 1.00
        wave_boost = 1.32 if (counter_wave_heat >= 0.80 and counter_wave_heat > chop_whipsaw_heat) else 1.00
        brk_damp = 0.80 if mr_boost > 1.0 else 1.00

        if gold_pack is not None:
            mr_boost *= float(gold_pack["mr_mult"][i])
            wave_boost *= float(gold_pack["trend_mult"][i])
            brk_damp *= float(gold_pack["trend_mult"][i])

        # Precompute bar directional flow/macro confluence for excursion-aware Brain promotion
        pb_qual = 1.0 - min(1.0, abs(ext20_i) / 1.2)
        side_flow_pre: dict[int, bool] = {}
        side_macro_pre: dict[int, bool] = {}
        side_prob_pre: dict[int, float] = {}
        for sd_c in (1, -1):
            if asset_group == "CRYPTO":
                cz = float(cvd_z_arr[i])
                cdiv = float(cvd_div_arr[i])
                sreg = int(sector_pack["regime_code"][i]) if sector_pack is not None else 0
                fl_ok = (cz >= 0.16 or cdiv >= 0.25 or sreg == 2) if sd_c == 1 else (cz <= -0.16 or cdiv <= -0.25 or sreg == -2)
            else:
                hr_c = (bar_ts // 3600) % 24
                if gold_pack is not None:
                    gs = int(gold_pack["session_code"][i])
                    wk = float(gold_pack["wick_bull_score"][i] if sd_c == 1 else gold_pack["wick_bear_score"][i])
                    fl_ok = (gs in (1, 2, 3)) or (wk >= 1.0)
                else:
                    fl_ok = (int(killzone_arr[i]) in (1, 2)) or (6 <= hr_c < 21)
            mc_ok = (sd_c == 1 and h_bias >= 1) or (sd_c == -1 and h_bias <= -1)
            side_flow_pre[sd_c] = fl_ok
            side_macro_pre[sd_c] = mc_ok
            fv_c = brain.build_feature_vector(
                wave_aligned=(sd_c == st_i),
                clv_signed=(2.0 * clv_i - 1.0) * sd_c,
                pullback_quality=pb_qual,
                flow_aligned=fl_ok,
                macro_aligned=mc_ok,
                adx_val=adx_val,
            )
            side_prob_pre[sd_c] = brain.predict_edge_prob(fv_c)

        cooled_starters_by_side = {
            1: sum(
                1
                for k_s, s_p in enumerate(specs_dual)
                if int(s_p["side"]) == 1
                and s_p.get("role", "starter") == "starter"
                and not brain.is_specialist_eligible(k_s, wave_aligned=(st_i == 1), has_confluence=(side_flow_pre[1] or side_macro_pre[1]))
            ),
            -1: sum(
                1
                for k_s, s_p in enumerate(specs_dual)
                if int(s_p["side"]) == -1
                and s_p.get("role", "starter") == "starter"
                and not brain.is_specialist_eligible(k_s, wave_aligned=(st_i == -1), has_confluence=(side_flow_pre[-1] or side_macro_pre[-1]))
            ),
        }

        cand_by_side: dict[int, list[tuple[float, int, str, bool]]] = {1: [], -1: []}
        for idx_s, sp in enumerate(specs_dual):
            v_now = int(sig_m[idx_s, i])
            if v_now == 0:
                continue
            sd = int(sp["side"])
            w_al_s = sd == st_i
            has_conf_s = side_flow_pre[sd] or side_macro_pre[sd]
            if not brain.is_specialist_eligible(idx_s, wave_aligned=w_al_s, has_confluence=has_conf_s):
                continue

            fam = str(sp["family"])
            arch = archetypes[idx_s]
            arch_mult = mr_boost if arch == "MEAN_REV_SWEEP" else (wave_boost if arch == "WAVE_CONTINUATION" else brk_damp)
            if sector_pack is not None:
                if arch == "MEAN_REV_SWEEP":
                    arch_mult *= float(sector_pack["mr_mult"][i])
                else:
                    arch_mult *= float(sector_pack["wave_mult_buy"][i] if sd == 1 else sector_pack["wave_mult_sell"][i])

            bandit_w = brain.specialist_bandit_multiplier(idx_s, ctx_i)
            unc_s = brain.specialist_uncertainty(idx_s, ctx_i)
            unc_shrink = max(0.88, 1.0 - 0.35 * max(0.0, unc_s - 0.14))
            dyn_power = bandit_w * float(ledger_w[idx_s]) * arch_mult * unc_shrink * float(prior_edge_mults[idx_s])
            if w_al_s:
                dyn_power *= 1.10
            if gold_pack is not None:
                if sd == 1 and float(gold_pack["wick_bull_score"][i]) >= 1.0:
                    dyn_power *= 1.16
                elif sd == -1 and float(gold_pack["wick_bear_score"][i]) >= 1.0:
                    dyn_power *= 1.16
            if btc_align is not None:
                if (sd == 1 and bool(btc_align["smt_bull_boost"][i])) or (sd == -1 and bool(btc_align["smt_bear_boost"][i])):
                    dyn_power *= 1.15

            role_now = str(sp.get("role", "starter"))
            if q_slot:
                bar_close_q = float(t_arr[i]) + tf_sec_q
                role_now = quarantine_role_at(q_slot, fam, role_now, bar_close_q, slot_has_demoted_at(q_slot, bar_close_q))
            is_reserve = role_now == "reserve"
            if asset_group == "CRYPTO" and feats["crypto_reserve_lock"] and is_fast_intraday:
                # Crypto 1m..15m: close unconfirmed reserve solo leaks (removes 1m/10m/15m macro bypass & arch_mult >= 1.15 bypass)
                ai_reserve_promoted = bool(
                    w_al_s
                    and side_flow_pre[sd]
                    and side_macro_pre[sd]
                    and side_prob_pre[sd] >= max(0.70, float(b_state["reserve_promo_prob"]))
                )
                can_solo = (not is_reserve) or (cooled_starters_by_side[sd] >= 2) or ai_reserve_promoted
                cand_by_side[sd].append((dyn_power, idx_s, STRICT_CLUSTER.get(fam, fam), can_solo))
                continue
            # Self-Learning AI Brain dynamically promotes Discovery-proven reserves when probability & excursion edge are high!
            ai_reserve_promoted = (
                w_al_s
                and has_conf_s
                and (
                    side_prob_pre[sd] >= float(b_state["reserve_promo_prob"])
                    or (nova_tf in ("1m", "10m", "15m") and side_macro_pre[sd])
                )
            )
            can_solo = (
                (not is_reserve)
                or (cooled_starters_by_side[sd] > 0)
                or (arch_mult >= 1.15)
                or ai_reserve_promoted
            )
            cand_by_side[sd].append((dyn_power, idx_s, STRICT_CLUSTER.get(fam, fam), can_solo))

        if not cand_by_side[1] and not cand_by_side[-1]:
            continue

        side_clusters: dict[int, list[tuple[float, int, str]]] = {1: [], -1: []}
        side_all_members: dict[int, list[tuple[float, int, str, bool]]] = {1: [], -1: []}
        for sd in (1, -1):
            by_cl: dict[str, list[tuple[float, int]]] = {}
            has_solo_eligible = False
            sorted_cands = sorted(cand_by_side[sd], key=lambda z: -z[0])
            for pwr, idx_s, cl, can_solo in sorted_cands:
                is_sec = cl in by_cl
                by_cl.setdefault(cl, []).append((pwr, idx_s))
                side_all_members[sd].append((pwr, idx_s, cl, is_sec))
                if can_solo and not is_sec:
                    has_solo_eligible = True
            tmp_cl: list[tuple[float, int, str]] = []
            for cl_key, cl_items in by_cl.items():
                lead_p, lead_i_cl = cl_items[0]
                sec_sum = sum(x_c[0] for x_c in cl_items[1:])
                # Sub-additive discounting for correlated same-cluster votes (max + 0.22 * secondary, capped at 1.25x)
                eff_cl_pwr = min(1.25 * lead_p, lead_p + 0.22 * sec_sum)
                tmp_cl.append((eff_cl_pwr, lead_i_cl, cl_key))
            tmp_cl.sort(key=lambda z: -z[0])
            seen_cl = set(by_cl.keys())
            if tmp_cl and i > warmup_n:
                for idx_s, sp in enumerate(specs_dual):
                    if int(sp["side"]) == sd and int(sig_m[idx_s, i - 1]) == sd and int(brain.streak_losses[idx_s]) <= 2:
                        fam = str(sp["family"])
                        cl = STRICT_CLUSTER.get(fam, fam)
                        if cl not in seen_cl:
                            seen_cl.add(cl)
                            lag_p = 0.55 * float(ledger_w[idx_s])
                            tmp_cl.append((lag_p, idx_s, cl))
                            side_all_members[sd].append((lag_p, idx_s, cl, False))
            if has_solo_eligible or len(tmp_cl) >= 2:
                side_clusters[sd] = tmp_cl

        if i == n - 1:
            last_bar_contributions = [
                {
                    "family": str(specs_dual[idx_s]["family"]),
                    "name_tr": str(specs_dual[idx_s].get("name_tr") or specs_dual[idx_s]["family"]),
                    "side": "BUY" if sd_k == 1 else "SELL",
                    "cluster": cl_k,
                    "role": str(specs_dual[idx_s].get("role", "starter")),
                    "effective_power": round(float(pwr_k), 4),
                    "discounted_in_cluster": bool(is_sec_k),
                    "adaptive_weight": round(float(ledger_w[idx_s]), 3),
                    "bandit_multiplier": round(brain.specialist_bandit_multiplier(idx_s, ctx_i), 3),
                    "uncertainty": brain.specialist_uncertainty(idx_s, ctx_i),
                }
                for sd_k in (1, -1)
                for pwr_k, idx_s, cl_k, is_sec_k in side_all_members[sd_k]
            ]

        if not side_clusters[1] and not side_clusters[-1]:
            if i == n - 1 and (cand_by_side[1] or cand_by_side[-1]):
                last_veto_code = "RESERVE_SOLO_NOT_PROMOTED"
                last_veto_tr = "Yalnız yedek uzman tetiklendi — AI olasılık veya ikinci uzman teyidi bekleniyor"
            continue

        buy_pwr = sum(x_p[0] for x_p in side_clusters[1])
        sell_pwr = sum(x_p[0] for x_p in side_clusters[-1])

        if buy_pwr > 0 and sell_pwr > 0 and abs(buy_pwr - sell_pwr) < 0.30:
            if i == n - 1:
                last_veto_code = "TIE_CONFLICT"
                last_veto_tr = "Uzman konseyinde yön gücü eşit — net kırılım teyidi bekleniyor"
            continue

        dir_int = 1 if buy_pwr >= sell_pwr else -1
        winning_team = side_clusters[dir_int]
        if min_confluence > 1 and len(winning_team) < min_confluence:
            if i == n - 1:
                last_veto_code = "MIN_CONFLUENCE"
                last_veto_tr = f"Hassas mod: en az {min_confluence} bağımsız uzman teyidi bekleniyor"
            continue
        is_consensus = len(winning_team) >= 2
        if is_fast_intraday:
            cur_bar_clusters = {
                STRICT_CLUSTER.get(str(specs_dual[idx_c]["family"]), str(specs_dual[idx_c]["family"]))
                for _p_c, idx_c, _cl_c, _can_c in cand_by_side[dir_int]
            }
            cur_bar_archs = {archetypes[idx_c] for _p_c, idx_c, _cl_c, _can_c in cand_by_side[dir_int]}
            all_mr_only = cur_bar_archs == {"MEAN_REV_SWEEP"}
            shield_consensus = (len(cur_bar_clusters) >= 2) and ((not all_mr_only) or (dir_int == st_i))
        else:
            shield_consensus = is_consensus
        p_edge = side_prob_pre[dir_int]

        # Dynamic continuation spacing: accelerates during peak liquidity / sector expansion / high AI brain edge
        high_edge_flow = (
            (p_edge >= 0.64 and dir_int == st_i and (side_flow_pre[dir_int] or side_macro_pre[dir_int]))
            or (is_fast_intraday and dir_int == st_i and side_macro_pre[dir_int] and side_flow_pre[dir_int])
            or (gold_pack is not None and int(gold_pack["session_code"][i]) == 2 and dir_int == st_i)
            or (sector_pack is not None and bool(sector_pack["freq_boost"][i]) and dir_int == st_i)
        )
        gap_step = 2 if nova_tf == "1m" else 1
        min_gap_floor = (
            3 if nova_tf == "1m"
            else (1 if (is_fast_intraday and (shield_consensus or high_edge_flow)) else (2 if nova_tf in ("5m", "10m") else (2 if (nova_tf == "30m" and asset_group != "CRYPTO") else 1)))
        )
        req_gap = max(min_gap_floor, base_same_dir_gap - (gap_step if (is_consensus or high_edge_flow) else 0))

        # Smart trend stepping ("Pullback Reset"): after a genuine EMA20/VWAP pullback since the last same-direction
        # signal and a fresh wave + flow aligned close, allow clean continuation steps instead of cooldown choking.
        min_prog_override: Optional[float] = None
        if (
            feats["pullback_reset"]
            and dir_int == last_emit_dir
            and i > last_emit_idx + 1
            and pullback_reset_allows(ext20_arr[last_emit_idx + 1 : i + 1], clv_i, dir_int, st_i, side_flow_pre[dir_int])
        ):
            req_gap = min(req_gap, 3 if nova_tf == "1m" else 2)
            min_prog_override = 0.08

        shield_active_i = bool(
            shield_cfg is not None and (shield_full_window_quarantine or bar_ts >= shield_activated_ts)
        )
        eff_one_open_i = one_open_per_side or shield_active_i
        eff_sl_cooldown_i = max(
            crypto_sl_cooldown_bars,
            (4 if nova_tf in ("1m", "5m") else 2) if shield_active_i else 0,
        )

        if eff_one_open_i and i <= open_until[dir_int]:
            if i == n - 1:
                last_veto_code = "ONE_OPEN_PER_SIDE"
                last_veto_tr = "Aynı yönde açık işlem sürüyor — yeni giriş için önceki işlemin kapanışı bekleniyor"
            continue

        if eff_sl_cooldown_i > 0 and 0 < (i - last_sl_exit_by_side[dir_int]) <= eff_sl_cooldown_i:
            if i == n - 1:
                last_veto_code = "POST_SL_COOLDOWN"
                last_veto_tr = (
                    f"Stop sonrası aynı yönde soğuma koruması aktif "
                    f"({i - last_sl_exit_by_side[dir_int]}/{eff_sl_cooldown_i} mum)"
                )
            continue

        if is_fast_intraday and last_emit_dir != 0 and dir_int != last_emit_dir:
            opp_gap = 3 if nova_tf == "1m" else 2
            if (i - last_emit_idx) < opp_gap and not shield_consensus and dir_int != st_i:
                if i == n - 1:
                    last_veto_code = "OPPOSITE_WHIPSAW_COOLDOWN"
                    last_veto_tr = "Ters yönde ani testere (whipsaw) koruması — dalga teyidi bekleniyor"
                continue

        if dir_int == last_emit_dir:
            if (i - last_emit_idx) < req_gap:
                if i == n - 1:
                    last_veto_code = "CONTINUATION_COOLDOWN"
                    last_veto_tr = f"Aynı yönde ardışık sinyal aralığı koruması ({i - last_emit_idx}/{req_gap} mum)"
                continue
            min_prog = (
                0.26 if nova_tf == "1m"
                else (0.16 if nova_tf == "5m" else (0.15 if nova_tf == "10m" else (0.10 if (nova_tf == "15m" and high_edge_flow) else (0.14 if nova_tf == "15m" else (0.16 if high_edge_flow else 0.22)))))
            )
            if min_prog_override is not None:
                min_prog = min(min_prog, min_prog_override)
            if abs(float(c[i]) - last_emit_price) < min_prog * atr_i and not shield_consensus:
                if i == n - 1:
                    last_veto_code = "INSUFFICIENT_ATR_PROGRESSION"
                    last_veto_tr = "Son sinyalden bu yana fiyat ilerlemesi yetersiz — yatay tekrar engellendi"
                continue

        if consensus_only and not is_consensus:
            if i == n - 1:
                last_veto_code = "CONSENSUS_ONLY_GATE"
                last_veto_tr = "Çift uzman onayı modu açık — ikinci ortogonal uzman teyidi bekleniyor"
            continue

        lead_pwr, lead_idx, _ = winning_team[0]
        lead_sp = specs_dual[lead_idx]
        fam_key = str(lead_sp["family"])
        is_mean_rev = fam_key in MEAN_REV_FAMILIES
        lead_weight = float(ledger_w[lead_idx])
        # Keep every firing specialist on the winning side recorded (lead cluster heads first, then correlated co-voters)
        ordered_win_indices: list[int] = [idx_s for _, idx_s, _ in winning_team]
        for _p_m, idx_m, _cl_m, _sec_m in side_all_members[dir_int]:
            if idx_m not in ordered_win_indices:
                ordered_win_indices.append(idx_m)
        confirmed_fams = [str(specs_dual[idx_s].get("name_tr") or specs_dual[idx_s]["family"]) for idx_s in ordered_win_indices]
        confirmed_family_codes = list(dict.fromkeys(str(specs_dual[idx_s]["family"]).upper() for idx_s in ordered_win_indices))

        # Wave Non-Opposition Guard
        climax_req = 2.05 if counter_wave_heat >= 0.80 else 1.70
        if dir_int != st_i and fam_key not in ("SESSION_MACRO_BREAKOUT", "MACRO_RSI_PULLBACK"):
            gold_wick_ok = gold_pack is not None and (
                (dir_int == 1 and float(gold_pack["wick_bull_score"][i]) >= 1.25)
                or (dir_int == -1 and float(gold_pack["wick_bear_score"][i]) >= 1.25)
            )
            if crypto_pack is not None and feats["crypto_sweep_flow"]:
                gold_wick_ok = gold_wick_ok or (
                    (dir_int == 1 and float(crypto_pack["sweep_bull_score"][i]) >= 1.0)
                    or (dir_int == -1 and float(crypto_pack["sweep_bear_score"][i]) >= 1.0)
                )
            climax_ok = (is_mean_rev or gold_wick_ok) and (
                abs(ext_i) >= climax_req
                or abs(ext20_i) >= 1.35
                or (gold_wick_ok and abs(ext20_i) >= 0.95)
                or (dir_int == 1 and rsi_val <= 33.0)
                or (dir_int == -1 and rsi_val >= 67.0)
            )
            if not climax_ok:
                if i == n - 1:
                    last_veto_tr = "Aktif Supertrend dalgasına ters kırılım engellendi — dalga uyumu veya likidite iğnesi bekleniyor"
                continue

        # High-Volatility Expansion Risk Guard (ATR >= 1.38x 40-bar baseline requires consensus or wave+flow alignment)
        local_atr_mean = float(np.mean(atr_s[max(0, i - 39) : i + 1]))
        local_atr_exp = atr_i / max(local_atr_mean, 1e-9)
        nyse_impulse = is_nyse_cash_impulse(micro_profile, bar_ts, float(rvol20[i]), clv_i, dir_int, feats["nyse_unlock"])
        if local_atr_exp >= 1.38 and not shield_consensus and not nyse_impulse:
            if not (dir_int == st_i and side_flow_pre[dir_int] and side_macro_pre[dir_int]):
                if i == n - 1:
                    last_veto_code = "HIGH_VOL_EXPANSION_GUARD"
                    last_veto_tr = f"Yüksek volatilite genişlemesi ({local_atr_exp:.2f}x ATR) — çift uzman veya tam akış uyumu bekleniyor"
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

        # Asset-Specific Microstructure Context (Gold/FX vs Top 10 Crypto Sector)
        flow_aligned = False
        flow_tag_tr = ""
        if asset_group != "CRYPTO":
            hr = (bar_ts // 3600) % 24
            kz = int(killzone_arr[i])
            j_bull = float(judas_bull_arr[i])
            j_bear = float(judas_bear_arr[i])
            atr_base = float(np.mean(atr_s[max(0, i - 39) : i + 1]))
            atr_ratio = atr_i / max(atr_base, 1e-9)

            if session_news_shield_enabled and nova_tf != "4h":
                if is_friday_preclose_noncrypto(bar_ts, asset_group, nova_tf):
                    if i == n - 1:
                        last_veto_tr = "Cuma kapanış öncesi hafta sonu boşluk (gap) koruması aktif"
                    continue
                if (hr == 22) if is_fast_intraday else (hr in (22, 23)):
                    if i == n - 1:
                        last_veto_tr = "CME günlük seans devir / yüksek spread penceresi (22:00–23:00 UTC koruması)"
                    continue
                if hr in (0, 1) and atr_ratio < 0.60 and not is_consensus and not is_shallow_asia_veto_exempt(
                    micro_profile, feats["tokyo_unlock"]
                ):
                    if i == n - 1:
                        last_veto_tr = "Erken Asya sığ mum yatayı — volatilite artışı bekleniyor"
                    continue

            if gold_pack is not None:
                if dir_int == 1 and not bool(gold_pack["shock_stabilized_bull"][i]):
                    if i == n - 1:
                        last_veto_tr = "Altın makro şok mumunda kapanış dengelenmesi bekleniyor"
                    continue
                if dir_int == -1 and not bool(gold_pack["shock_stabilized_bear"][i]):
                    if i == n - 1:
                        last_veto_tr = "Altın makro şok mumunda kapanış dengelenmesi bekleniyor"
                    continue

                g_sess = int(gold_pack["session_code"][i])
                if g_sess == 2:
                    flow_aligned = True
                    flow_tag_tr = "Londra/NY Kesişimi Zirve Likidite"
                elif g_sess in (1, 3):
                    flow_aligned = True
                    flow_tag_tr = gold_session_label_tr(g_sess)
                if (dir_int == 1 and float(gold_pack["wick_bull_score"][i]) >= 1.0) or (
                    dir_int == -1 and float(gold_pack["wick_bear_score"][i]) >= 1.0
                ):
                    flow_aligned = True
                    flow_tag_tr = "Altın Stop-Avı İğne Reddi Onayı"
            else:
                hr_frac_f = ((bar_ts % 86400) / 3600.0)
                if micro_profile == "FX_TOKYO_COMMODITY" and feats["tokyo_unlock"] and (hr_frac_f < 8.5 or 7.0 <= hr_frac_f < 16.0):
                    flow_aligned = True
                    flow_tag_tr = "Tokyo/Sidney Açılış Likiditesi" if hr_frac_f < 7.0 else "Londra/NY Kesişim Likiditesi"
                elif kz == 1:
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
            if nyse_impulse:
                flow_aligned = True
                flow_tag_tr = "NYSE Nakit Açılış Likiditesi"
            if micro_profile == "SILVER_HIGH_BETA" and feats["silver_guard"] and not shield_consensus:
                if (dir_int == 1 and clv_i < 0.60) or (dir_int == -1 and clv_i > 0.40):
                    if i == n - 1:
                        last_veto_code = "SILVER_WEAK_CLOSE_GUARD"
                        last_veto_tr = "Gümüş yüksek beta: güçlü kapanış (CLV ≥ 0.60 / ≤ 0.40) teyidi bekleniyor"
                    continue

        else:
            cvd_z = float(cvd_z_arr[i])
            cvd_div = float(cvd_div_arr[i])
            if orderflow_filter_enabled and not shield_consensus and nova_tf != "4h":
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

            sec_reg = int(sector_pack["regime_code"][i]) if sector_pack is not None else 0
            if dir_int == 1 and (cvd_z >= 0.18 or cvd_div >= 0.28 or sec_reg == 2):
                flow_aligned = True
                flow_tag_tr = (
                    f"Sektör Boğa Genişlemesi + CVD (z={cvd_z:+.1f})"
                    if sec_reg == 2
                    else f"Taker CVD Alıcı Onayı (z={cvd_z:+.1f})"
                )
            elif dir_int == -1 and (cvd_z <= -0.18 or cvd_div <= -0.28 or sec_reg == -2):
                flow_aligned = True
                flow_tag_tr = (
                    f"Sektör Ayı Genişlemesi + CVD (z={cvd_z:+.1f})"
                    if sec_reg == -2
                    else f"Taker CVD Satıcı Onayı (z={cvd_z:+.1f})"
                )

            # NOVA_CRYPTO_APEX 5-layer microstructure gate (crypto only)
            if btc_align is not None:
                if dir_int == 1 and bool(btc_align["alt_btc_veto_buy"][i]):
                    if i == n - 1:
                        last_veto_code = "BTC_LEADER_DUMP_VETO"
                        last_veto_tr = crypto_veto_label_tr(last_veto_code, symbol)
                    continue
                if dir_int == -1 and bool(btc_align["alt_btc_veto_sell"][i]):
                    if i == n - 1:
                        last_veto_code = "BTC_LEADER_PUMP_VETO"
                        last_veto_tr = crypto_veto_label_tr(last_veto_code, symbol)
                    continue
                if (dir_int == 1 and bool(btc_align["smt_bull_boost"][i])) or (
                    dir_int == -1 and bool(btc_align["smt_bear_boost"][i])
                ):
                    flow_aligned = True
                    flow_tag_tr = "Altcoin SMT Göreli Güç (BTC likidite süpürmesine karşı yapı korundu)"
            if crypto_pack is not None and not is_major_crypto_htf and (feats["crypto_sweep_flow"] or feats["crypto_gate_chop"] or feats["crypto_gate_traps"] or feats["crypto_gate_session"]):
                sweep_dir = float(crypto_pack["sweep_bull_score"][i] if dir_int == 1 else crypto_pack["sweep_bear_score"][i])
                if sweep_dir >= 0.75 and feats["crypto_sweep_flow"]:
                    flow_aligned = True
                    flow_tag_tr = "PDH/PDL Likidite Süpürmesi (SFP) Onayı"
                crypto_veto_code = ""
                is_squeeze_release = fam_key in ("CRYPTO_SQUEEZE_EXPANSION", "SQUEEZE", "SQUEEZE_P")
                if not shield_consensus:
                    if feats["crypto_gate_chop"] and bool(crypto_pack["mid_range_chop"][i]) and sweep_dir < 0.75 and not is_squeeze_release:
                        crypto_veto_code = "CRYPTO_MID_RANGE_CHOP_VETO"
                    elif feats["crypto_gate_traps"] and not is_mean_rev and dir_int == 1 and bool(crypto_pack["premium_trap_buy"][i]):
                        crypto_veto_code = "CRYPTO_PREMIUM_TRAP_VETO"
                    elif feats["crypto_gate_traps"] and not is_mean_rev and dir_int == -1 and bool(crypto_pack["discount_trap_sell"][i]):
                        crypto_veto_code = "CRYPTO_DISCOUNT_TRAP_VETO"
                    elif feats["crypto_gate_session"] and bool(crypto_pack["funding_window"][i]) and float(crypto_pack["atr_exp"][i]) >= 1.32:
                        crypto_veto_code = "CRYPTO_FUNDING_WINDOW_VETO"
                    elif feats["crypto_gate_session"] and bool(crypto_pack["dead_liquidity"][i]):
                        crypto_veto_code = "CRYPTO_DEAD_LIQUIDITY_VETO"
                if crypto_veto_code:
                    if i == n - 1:
                        last_veto_code = crypto_veto_code
                        last_veto_tr = crypto_veto_label_tr(crypto_veto_code, symbol)
                    continue

        # Causal Internal/HTF Counter-Impulse Guard (on 1m/5m/10m uses ONLY own-timeframe internal ribbon — ZERO 10m gate!)
        htf_aligned = (dir_int == 1 and h_bias >= 1) or (dir_int == -1 and h_bias <= -1)
        wave_aligned = dir_int == st_i
        if htf_filter_enabled and nova_tf != "4h" and (not shield_consensus or is_fast_intraday) and not wave_aligned:
            if h_bias == 2 and dir_int == -1 and not (is_mean_rev and rsi_val >= 67.0):
                if i == n - 1:
                    last_veto_tr = f"İç/Üst trend ({parent_tf_tr}) güçlü boğa ivmesinde — dalga onaysız SAT elendi"
                continue
            if h_bias == -2 and dir_int == 1 and not (is_mean_rev and rsi_val <= 33.0):
                if i == n - 1:
                    last_veto_tr = f"İç/Üst trend ({parent_tf_tr}) güçlü ayı ivmesinde — dalga onaysız AL elendi"
                continue

        if lead_weight <= 0.80 and not is_consensus and not (wave_aligned and (htf_aligned or flow_aligned)):
            if i == n - 1:
                last_veto_tr = (
                    f"{lead_sp.get('name_tr') or fam_key} soğuma korumasında ({lead_weight:.2f}x) — "
                    f"ikinci uzman veya dalga + akış uyumu bekleniyor"
                )
            continue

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

        entry_feat = brain.build_feature_vector(
            wave_aligned=wave_aligned,
            clv_signed=(2.0 * clv_i - 1.0) * dir_int,
            pullback_quality=pb_qual,
            flow_aligned=flow_aligned,
            macro_aligned=htf_aligned,
            adx_val=adx_val,
        )
        p_edge, p_unc = brain.predict_edge_with_uncertainty(entry_feat)
        if shield_active_i:
            conf_ok_sh = is_consensus or len(winning_team) >= shield_min_conf
            p_ok_sh = float(p_edge) >= shield_p_min
            if shield_full_window_quarantine:
                if not (conf_ok_sh and p_ok_sh):
                    if i == n - 1:
                        last_veto_code = "PRECISION_QUARANTINE_SHIELD"
                        last_veto_tr = "Yapay Zekâ Keskin Nişancı Koruması (Yüksek Seçicilik Aktif)"
                    continue
            elif not (conf_ok_sh or p_ok_sh):
                if i == n - 1:
                    last_veto_code = "PRECISION_QUARANTINE_SHIELD"
                    last_veto_tr = "Yapay Zekâ Keskin Nişancı Koruması (Yüksek Seçicilik Aktif)"
                continue
        if not shield_consensus and nova_tf != "4h":
            clim_solo_ok = is_mean_rev and flow_aligned and (
                ((dir_int == 1 and rsi_val <= (26.5 if is_fast_intraday else 31.0)) or (dir_int == -1 and rsi_val >= (73.5 if is_fast_intraday else 69.0)))
            )
            micro_1m_ok = (
                (nova_tf == "1m")
                and wave_aligned
                and flow_aligned
                and (h_bias * dir_int >= -1)
                and ((not is_mean_rev) or p_edge >= 0.65)
            )
            if not (htf_aligned or clim_solo_ok or micro_1m_ok):
                if i == n - 1:
                    last_veto_tr = f"AI Makro Yapı Kalkanı ({tf_tr}): Tekil sinyal ana trende ters — çift uzman onayı bekleniyor"
                continue
            if sector_pack is not None:
                s_br_i = float(sector_pack["sector_breadth"][i])
                br_floor = 0.08 if nova_tf in ("5m", "10m") else -0.12
                if is_crypto_alt and feats["alt_breadth_floor"]:
                    smt_ok = btc_align is not None and (
                        (dir_int == 1 and bool(btc_align["smt_bull_boost"][i]))
                        or (dir_int == -1 and bool(btc_align["smt_bear_boost"][i]))
                    )
                    if not smt_ok:
                        br_floor = 0.12 if is_fast_intraday else 0.0
                if (dir_int == 1 and s_br_i < br_floor) or (dir_int == -1 and s_br_i > -br_floor):
                    if i == n - 1:
                        last_veto_tr = f"Top 10 Kripto Sektör Genişliği Ters ({s_br_i:+.2f}) — sektör senkronu bekleniyor"
                    continue

        extreme_mr_ok = is_mean_rev and ((dir_int == 1 and rsi_val <= 33.5) or (dir_int == -1 and rsi_val >= 66.5))
        is_aplus = bool(
            is_consensus
            or (p_edge >= 0.72 and wave_aligned and flow_aligned)
            or (wave_aligned and htf_aligned and flow_aligned and lead_weight >= 0.96)
            or (extreme_mr_ok and flow_aligned and (h_bias * dir_int >= 0))
            or (
                btc_align is not None
                and wave_aligned
                and ((dir_int == 1 and bool(btc_align["smt_bull_boost"][i])) or (dir_int == -1 and bool(btc_align["smt_bear_boost"][i])))
            )
        )
        quality_grade = "A+" if is_aplus else "A"

        if (aplus_only or (shield_active_i and shield_full_window_quarantine and shield_aplus_only)) and quality_grade != "A+":
            if i == n - 1:
                last_veto_tr = "Yalnız A+ Konfluans filtresi açık — çoklu uzman veya yüksek AI olasılık uyumu bekleniyor"
            continue

        if macro_arr is not None:
            m_code = macro_gate_code(int(macro_arr[i]), dir_int)
            if m_code:  # hard: applies to consensus signals too (no top-picking into a strong parent trend)
                if i == n - 1:
                    last_veto_code = m_code
                    last_veto_tr = MACRO_VETO_LABELS_TR.get(m_code, m_code)
                continue

        if dna_regime is not None and feats["v8_regime_priority"] and not shield_consensus:
            v8_code = v8_regime_priority_code(
                dna_regime, i, dir_int, is_mean_rev=is_mean_rev, adx_val=adx_val,
                pdi=float(np.nan_to_num(x["pdi"][i], nan=0.0)), mdi=float(np.nan_to_num(x["mdi"][i], nan=0.0)),
                is_squeeze=fam_key in ("CRYPTO_SQUEEZE_EXPANSION", "SQUEEZE", "SQUEEZE_P", "COMPRESSION_RVOL_IMPULSE"),
                rvol=float(rvol_arr[i]),
            )
            if v8_code:
                if i == n - 1:
                    last_veto_code = v8_code
                    last_veto_tr = V8_VETO_LABELS_TR.get(v8_code, v8_code)
                continue
        elif dna_regime is not None and feats["dna_regime_router"] and not shield_consensus:
            dna_veto = dna_regime_veto_code(
                dna_regime, i, dir_int, is_mean_rev=is_mean_rev, adx_val=adx_val,
                pdi=float(np.nan_to_num(x["pdi"][i], nan=0.0)), mdi=float(np.nan_to_num(x["mdi"][i], nan=0.0)),
                is_squeeze=fam_key in ("CRYPTO_SQUEEZE_EXPANSION", "SQUEEZE", "SQUEEZE_P"),
            )
            if dna_veto:
                if i == n - 1:
                    last_veto_code = dna_veto
                    last_veto_tr = DNA_VETO_LABELS_TR.get(dna_veto, dna_veto)
                continue

        chosen_exit = select_nova_exit_plan(
            fam_key,
            quality_grade=quality_grade,
            dynamic_enabled=dynamic_exit_enabled,
            ai_fast_harvest=ai_fast_harvest,
            brain_runner_boost=float(b_state["runner_boost"]) if dynamic_exit_enabled else 0.0,
            fallback_plan=exit_plan,
            timeframe=nova_tf,
            micro_profile=micro_profile,
            profile_exits_enabled=feats["profile_exits"],
        )

        if feats["v9_magnet_exit"]:
            chosen_exit = V9_MAGNET_EXIT
        if feats["v9_wide_runner"]:
            # V9.1: high-WR / negative-R cells (small wins, full losses): first target >= 1.0R, half off, runner >= 3R
            chosen_exit = replace(chosen_exit, tp1_r=max(chosen_exit.tp1_r, 1.0), tp1_part=0.5, tp2_r=max(chosen_exit.tp2_r, 3.0),
                                  profile_code="V9_1_WIDE_RUNNER", profile_label_tr="Geniş Koşucu Çıkışı (TP1 ≥ 1R · %50 · koşucu ≥ 3R)")
        if feats["dna_early_be"]:
            be_trig = GOLD_EARLY_BE_TRIGGER_R if asset_group == "GOLD_METALS" else DNA_EARLY_BE_TRIGGER_R
            chosen_exit = replace(chosen_exit, be_trigger_r=be_trig, be_buffer_r=DNA_EARLY_BE_BUFFER_R)
        if feats["dna_stale_derisk"]:
            chosen_exit = replace(chosen_exit, stale_frac=DNA_STALE_FRAC, stale_min_r=DNA_STALE_MIN_R)

        raw_sl_mult = float(np.mean([sl_v[idx_s] for _, idx_s, _ in winning_team]))
        eff_sl_mult = raw_sl_mult * ai_sl_buffer
        e_plan = entry_resolver.resolve(fam_key, i, int(t_arr[i]) + tf_sec, x)
        if crypto_chop_pack is not None:
            sw_sc = (
                float(crypto_pack["sweep_bull_score"][i] if dir_int == 1 else crypto_pack["sweep_bear_score"][i])
                if crypto_pack is not None
                else 0.0
            )
            mg_p_min = float((slot.get("meta_gate") or {}).get("p_min") or (live_meta_gate or {}).get("p_min") or 0.0)
            chop_ok, chop_code, chop_reason_tr, e_plan = evaluate_crypto_fast_chop_gate(
                crypto_chop_pack,
                i=i,
                dir_int=dir_int,
                nova_tf=nova_tf,
                fam_key=fam_key,
                is_consensus=is_consensus,
                p_edge=p_edge,
                e_plan=e_plan,
                sweep_score=sw_sc,
                p_min_override=mg_p_min,
            )
            if not chop_ok:
                if i == n - 1:
                    last_veto_code = chop_code
                    last_veto_tr = chop_reason_tr
                continue
        if tradfi_fast_pack is not None:
            tf_ok, tf_code, tf_reason_tr, e_plan = evaluate_tradfi_fast_session_and_chop_gate(
                tradfi_fast_pack,
                symbol=symbol,
                domain=tradfi_fast_domain,
                nova_tf=nova_tf,
                bar_ts=bar_ts,
                i=i,
                dir_int=dir_int,
                fam_key=fam_key,
                is_consensus=is_consensus,
                e_plan=e_plan,
            )
            if not tf_ok:
                if i == n - 1:
                    last_veto_code = tf_code
                    last_veto_tr = tf_reason_tr
                continue
        if shield_active_i and shield_strict_entry:
            e_plan = upgrade_tradfi_entry_to_strict(e_plan, source="PRECISION_QUARANTINE_SHIELD")
        if e_plan["exit_override"]:
            chosen_exit = apply_exit_override(chosen_exit, e_plan["exit_override"])
            eff_sl_mult = max(eff_sl_mult, exit_override_sl_floor(e_plan["exit_override"], nova_tf))

        sim = simulate_nova_candidate_at(
            i,
            dir_int,
            eff_sl_mult,
            x,
            timeframe=nova_tf,
            cost_rate=cost_rate,
            decimals=decimals,
            exit_plan=chosen_exit,
            warmup_bars=warmup_n,
            slippage_bps=slippage_bps,
            entry_delay_bars=entry_delay_bars,
            entry_mode=e_plan["mode"],
            entry_frac=e_plan["frac"],
            entry_wait_bars=e_plan["wait"],
            sl_buffer_atr=e_plan["sl_buffer_atr"],
        )
        if sim is not None and (dna_regime is not None or feats["v9_magnet_exit"]):
            fee_mult = V9_FEE_TRAP_MULT if feats["v9_magnet_exit"] else (V8_FEE_TRAP_MULT if feats["v8_regime_priority"] else 5.0)
            if float(sim["cost_r"]) * fee_mult > float(chosen_exit.tp1_r):
                sim = None  # fee trap: the first target is under 5-5.5x the round-trip cost
        if sim is None:
            if i == n - 1:
                last_veto_code = "FEE_TO_TARGET_GUARD"
                last_veto_tr = "Ölü volatilite / spread maliyeti filtresi — aktif dalga genliği bekleniyor"
            continue

        last_emit_idx = i
        last_emit_dir = dir_int
        last_emit_price = float(c[i])
        if one_open_per_side or shield_active_i:
            open_until[dir_int] = int(sim["exit_bar_idx"]) if sim.get("exit_bar_idx") is not None else n

        sig_pathology = ""
        sig_pathology_tr = ""
        if sim["resolved"] and sim["exit_bar_idx"] is not None:
            ex_i = int(sim["exit_bar_idx"])
            if ex_i < n:
                council_resolutions_at[ex_i].append(
                    (
                        float(sim["net_r"]),
                        float(sim["mae_r"]),
                        float(sim["mfe_r"]),
                        float(sim["mfe_before_sl_r"]),
                        int(sim["bars_held"]),
                        adx_val,
                        wave_aligned,
                        fam_key,
                        entry_feat,
                    )
                )
            if sim["outcome"] == "SL_HIT" or float(sim["net_r"]) < 0.0:
                if (crypto_sl_cooldown_bars > 0 or shield_active_i) and ex_i < n:
                    sl_cooldown_events_at[ex_i].append(dir_int)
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
                    streak_losses=int(brain.streak_losses[lead_idx]) + 1,
                )
                sig_pathology_tr = PATHOLOGY_LABELS_TR.get(sig_pathology, sig_pathology)

        r_pair = FAMILY_REASON_TR.get(fam_key, (f"{fam_key} yukarı kırılım onayı", f"{fam_key} aşağı kırılım onayı"))
        base_reason = r_pair[0] if dir_int == 1 else r_pair[1]

        raw_score = (
            (92.0 if is_consensus else (88.0 if is_aplus else 82.0))
            + (p_edge - 0.55) * 14.0
            + (1.8 if wave_aligned else 0.0)
            + (1.5 if flow_aligned else 0.0)
            + (lead_weight - 1.0) * 5.0
        )
        score = round(min(99.0, max(75.0, raw_score)), 1)

        dir_tr = "AL" if dir_int == 1 else "SAT"
        conf_badge = (
            f"★ Çoklu Uzman ({' + '.join(confirmed_fams[:2])})"
            if is_consensus
            else f"Uzman: {confirmed_fams[0]}"
        )
        wave_note = "Supertrend Boğa Dalgası" if st_i == 1 else "Supertrend Ayı Dalgası"
        extra_tags = [wave_note, f"AI Olasılık %{round(p_edge * 100)}"]
        if not is_micro_tf and htf_aligned:
            extra_tags.append(f"{parent_tf_tr} Trend Uyumlu")
        if flow_tag_tr:
            extra_tags.append(flow_tag_tr)
        if ai_fast_harvest:
            extra_tags.append("AI Hızlı Kâr Kilidi")

        nr = float(sim["net_r"])
        oc = str(sim["outcome"])
        if oc == "TP_HIT":
            oc_tr = f"✅ Kazandı ({nr:+.2f}R net)"
        elif oc == "SL_HIT":
            oc_tr = f"❌ Stop ({nr:+.2f}R net · {sig_pathology_tr})" if sig_pathology_tr else f"❌ Stop ({nr:+.2f}R net)"
        else:
            oc_tr = "⏳ Canlı Açık Kurulum"

        spec_label_tr = str(lead_sp.get("name_tr") or fam_key)
        sig_contributions = [
            {
                "family": str(specs_dual[idx_m]["family"]),
                "name_tr": str(specs_dual[idx_m].get("name_tr") or specs_dual[idx_m]["family"]),
                "cluster": cl_m,
                "role": str(specs_dual[idx_m].get("role", "starter")),
                "effective_power": round(float(p_m), 4),
                "discounted_in_cluster": bool(sec_m),
                "adaptive_weight": round(float(ledger_w[idx_m]), 3),
                "bandit_multiplier": round(brain.specialist_bandit_multiplier(idx_m, ctx_i), 3),
                "uncertainty": brain.specialist_uncertainty(idx_m, ctx_i),
            }
            for p_m, idx_m, cl_m, sec_m in side_all_members[dir_int]
        ]
        feat_list = [round(float(v), 6) for v in entry_feat.tolist()]
        sig_trace = {
            "engine_id": NOVA_ENGINE_ID,
            "engine_version": NOVA_ENGINE_VERSION,
            "decision": "SIGNAL",
            "symbol": symbol,
            "asset_group": asset_group,
            "micro_profile": micro_profile,
            "timeframe": nova_tf,
            "bar_ts": bar_ts,
            "bar_close_ts": bar_ts + tf_sec,
            "evaluated_now_ts": round(float(now_ts), 3) if now_ts is not None else None,
            "closed_bars_used": n,
            "synthetic_bars_dropped": synthetic_dropped,
            "orthogonal_cluster_count": len(winning_team),
            "total_firing_specialists": len(ordered_win_indices),
            "buy_cluster_power": round(buy_pwr, 4),
            "sell_cluster_power": round(sell_pwr, 4),
            "context_id": int(ctx_i),
            "p_edge": round(p_edge, 4),
            "p_uncertainty": p_unc,
            "paper_trades_ingested": int(brain.paper_trades_ingested),
            "closed_series_trades": int(brain.closed_trades),
            "sl_buffer_mult": round(ai_sl_buffer, 3),
            "fast_harvest": bool(ai_fast_harvest),
            "contributions": sig_contributions,
        }
        signals.append(
            {
                "sim_ctx": {"sl_atr_mult": round(float(eff_sl_mult), 6), "warmup": int(warmup_n), "bar_idx": int(i),
                            "exit_plan": asdict(chosen_exit)},
                "id": f"nova5-{symbol}-{nova_tf}-{bar_ts}",
                "engine_id": NOVA_ENGINE_ID,
                "engine_version": NOVA_ENGINE_VERSION,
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
                "tp1_part": chosen_exit.tp1_part,
                "lock_r_after_tp1": chosen_exit.lock_r_after_tp1,
                "trail_atr_mult": chosen_exit.trail_atr_mult,
                "structural_atr_px": sim["structural_atr_px"],
                "cost_r": sim["cost_r"],
                "mfe_before_sl_r": round(float(sim.get("mfe_before_sl_r", 0.0) or 0.0), 4),
                "bars_held": int(sim.get("bars_held", 0) or 0),
                "dna_cell": f"{symbol}|{nova_tf}|{micro_profile}",
                "score": score,
                "quality_grade": quality_grade,
                "exit_profile": chosen_exit.profile_code,
                "exit_profile_label_tr": chosen_exit.profile_label_tr,
                "specialist": fam_key,
                "specialist_label_tr": spec_label_tr,
                "confirmed_specialists": confirmed_fams,
                "confirmed_family_codes": confirmed_family_codes,
                "is_consensus": is_consensus,
                "htf_aligned": htf_aligned,
                "flow_aligned": flow_aligned,
                "adaptive_weight": round(lead_weight, 3),
                "context_id": int(ctx_i),
                "decision_features": feat_list,
                "p_edge": round(p_edge, 4),
                "p_uncertainty": p_unc,
                "decision_trace": sig_trace,
                "tp1_hit": bool(sim["tp1_hit"]),
                "mfe_r": float(sim["mfe_r"]),
                "mae_r": abs(float(sim["mae_r"])),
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
        signals[-1].update(_entry_plan_fields(sim, e_plan, t_arr, tf_sec, n))

    last_i = n - 1
    adx_last = float(adx[last_i]) if math.isfinite(adx[last_i]) else 0.0
    rsi_last = float(rsi14[last_i]) if math.isfinite(rsi14[last_i]) else 50.0
    ae_last = float(sector_pack["sector_atr_exp"][last_i]) if sector_pack is not None else 1.0
    ctx_last = brain.context_id(adx_last, ae_last, adx_last < 19.0)

    benched_names: list[str] = []
    healthy_ranked: list[tuple[float, dict[str, Any]]] = []
    seen_meta_fams: set[str] = set()
    enriched_specialists_meta: list[dict[str, Any]] = []

    for idx_s, sp in enumerate(specs_dual):
        fam = str(sp["family"])
        sd_tr = "AL" if int(sp["side"]) == 1 else "SAT"
        nm_tr = f"{sp.get('name_tr') or fam} ({sd_tr})"
        eff_w = round(max(0.62, min(1.42, float(ledger_w[idx_s]) * brain.specialist_bandit_multiplier(idx_s, ctx_last))), 3)
        is_cooled = int(brain.streak_losses[idx_s]) >= 3
        if is_cooled:
            benched_names.append(nm_tr)
            st_label = f"⚖️ Düşük Ağırlık ({eff_w:.2f}x)"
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

    final_b_state = brain.dynamic_geometry_and_discovery_state()
    final_fast_harvest = dynamic_exit_enabled and (final_b_state["fast_harvest"] or giveback_heat >= 1.10)
    final_sl_buf = max(float(final_b_state["sl_mult"]), 1.15 if wick_sweep_heat >= 0.85 else 1.0)
    if sector_pack is not None:
        sec_code_last = int(sector_pack["regime_code"][last_i])
        arch_boost_tr = SECTOR_REGIME_LABELS_TR.get(sec_code_last, "Kripto Sektör Dengeli Akış")
    elif gold_pack is not None:
        arch_boost_tr = gold_session_label_tr(int(gold_pack["session_code"][last_i]))
    elif chop_whipsaw_heat >= 0.80 and chop_whipsaw_heat >= counter_wave_heat:
        arch_boost_tr = "Likidite Süpürmesi & Çekirdek Dönüşü (1.32x)"
    elif counter_wave_heat >= 0.80:
        arch_boost_tr = "Dalga İçi Geri Çekilme & Devam (1.32x)"
    else:
        arch_boost_tr = f"Bağımsız {tf_tr} Dinamik MAE/MFE AI Konseyi"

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

    c_last = float(c[last_i])
    e50_last = float(e50[last_i])
    e200_last = float(e200[last_i])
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
    ctx_prefix = f"{tf_tr} İç Yapı" if is_micro_tf else parent_tf_tr
    if hb_last == 2:
        htf_trend_tr = f"{ctx_prefix} Güçlü Boğa İvmesi"
    elif hb_last == 1:
        htf_trend_tr = f"{ctx_prefix} Boğa Eğilimli"
    elif hb_last == -2:
        htf_trend_tr = f"{ctx_prefix} Güçlü Ayı İvmesi"
    elif hb_last == -1:
        htf_trend_tr = f"{ctx_prefix} Ayı Eğilimli"
    else:
        htf_trend_tr = f"{ctx_prefix} Nötr / Geçiş"

    if asset_group == "CRYPTO":
        cz_last = float(cvd_z_arr[last_i])
        sec_lbl = SECTOR_REGIME_LABELS_TR.get(int(sector_pack["regime_code"][last_i]), "Sektör Dengeli") if sector_pack else "CVD"
        flow_summary_tr = f"{sec_lbl} · Taker CVD z={cz_last:+.2f}"
    elif gold_pack is not None:
        flow_summary_tr = gold_session_label_tr(int(gold_pack["session_code"][last_i]))
    else:
        kz_l = int(killzone_arr[last_i])
        flow_summary_tr = (
            "Londra Killzone Kurumsal Hacim"
            if kz_l == 1
            else ("New York Killzone Kurumsal Hacim" if kz_l == 2 else "Aktif Küresel Seans Akışı")
        )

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
        last_decision_trace = ls.get("decision_trace")
    elif last_veto_tr:
        status_code = "FILTERED"
        badge_tr = f"🛡️ AI Filtre ({tf_tr})"
        summary_tr = last_veto_tr
        last_decision_trace = {
            "engine_id": NOVA_ENGINE_ID,
            "engine_version": NOVA_ENGINE_VERSION,
            "decision": "ABSTAIN",
            "veto_code": last_veto_code if last_veto_code != "NO_SPECIALIST_TRIGGER" else "RISK_OR_CONTEXT_VETO",
            "veto_reason_tr": last_veto_tr,
            "symbol": symbol,
            "asset_group": asset_group,
            "timeframe": nova_tf,
            "bar_ts": last_bar_ts,
            "bar_close_ts": last_bar_ts + tf_sec,
            "evaluated_now_ts": round(float(now_ts), 3) if now_ts is not None else None,
            "closed_bars_used": n,
            "synthetic_bars_dropped": synthetic_dropped,
            "context_id": int(ctx_last),
            "paper_trades_ingested": int(brain.paper_trades_ingested),
            "closed_series_trades": int(brain.closed_trades),
            "contributions": last_bar_contributions,
        }
    else:
        status_code = "SCANNING"
        badge_tr = f"⚡ Bağımsız {tf_tr} AI (AL {long_total} · SAT {short_total})"
        summary_tr = (
            f"{symbol} {tf_tr} bağımsız mikro-yapı beyni tarıyor · "
            f"Rejim: {arch_boost_tr} · MAE/MFE Beklenti: {final_b_state['ewma_net_r']:+.2f}R"
        )
        last_decision_trace = {
            "engine_id": NOVA_ENGINE_ID,
            "engine_version": NOVA_ENGINE_VERSION,
            "decision": "ABSTAIN",
            "veto_code": "NO_SPECIALIST_TRIGGER",
            "veto_reason_tr": summary_tr,
            "symbol": symbol,
            "asset_group": asset_group,
            "timeframe": nova_tf,
            "bar_ts": last_bar_ts,
            "bar_close_ts": last_bar_ts + tf_sec,
            "evaluated_now_ts": round(float(now_ts), 3) if now_ts is not None else None,
            "closed_bars_used": n,
            "synthetic_bars_dropped": synthetic_dropped,
            "context_id": int(ctx_last),
            "paper_trades_ingested": int(brain.paper_trades_ingested),
            "closed_series_trades": int(brain.closed_trades),
            "contributions": last_bar_contributions,
        }

    meta_info: dict[str, Any] = {"active": False}
    mg = slot.get("meta_gate") if isinstance(slot.get("meta_gate"), dict) else None
    active_from = 0
    if not mg and isinstance(live_meta_gate, dict) and float(live_meta_gate.get("p_min") or 0.0) > 0:
        mg = live_meta_gate  # online promotion by the daily governor: applies from its activation time onward
        active_from = int(live_meta_gate.get("activated_ts") or 0)
    if mg and float(mg.get("p_min") or 0.0) > 0 and signals:
        from app.nova.precision_meta_gate import apply_meta_gate

        signals, meta_info = apply_meta_gate(
            signals, x, tf_sec=tf_sec, p_min=float(mg["p_min"]), min_train=int(mg.get("min_train") or 24),
            refit_every=int(mg.get("refit_every") or 4), active_from_ts=active_from,
        )

    return {
        "meta_gate": meta_info,
        "precision_shield": shield_cfg,
        "engine_id": NOVA_ENGINE_ID,
        "engine_version": NOVA_ENGINE_VERSION,
        "asset_group": asset_group,
        "micro_profile": micro_profile,
        "timeframe": nova_tf,
        "council_title_tr": slot.get("council_title_tr", f"{symbol} · {tf_tr} Bağımsız AI Konseyi"),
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
            "last_decision_trace": last_decision_trace,
        },
    }
