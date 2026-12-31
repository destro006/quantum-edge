"""
Pessimistic SL-first asymmetric simulator & AI-adaptive exit router for NOVA (`NOVA_CORTEX_V5`).

Guarantees:
1. Signal on closed bar `i` enters at bar `i + 1 + entry_delay_bars` open (zero intrabar lookahead).
2. Stop-Loss is checked FIRST on every bar `k >= entry_bar_idx` (pessimistic intrabar tie-breaker).
3. Breakeven/fee-lock after `TP1` activates strictly at the END of bar `k`
   (protecting bars `k + 1 .. end`, never assuming optimistic same-bar bounce survival).
4. Timeframe-calibrated structural volatility scaling (`1m`, `5m`, `10m`, `15m`, `30m`, `1h`, `4h`)
   matched to round-trip venue transaction costs (`cost_rate_for_asset`), adverse slippage (`slippage_bps`),
   and fee-erosion protection.
5. Tracks strictly positive `mae_r` (`>= 0.0` adverse R magnitude), `mfe_r`, `mfe_before_sl_r`,
   and `bars_held` for the Self-Learning `MAE_R / MFE_R` Contextual Bandit Brain.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class NovaExitPlan:
    tp1_r: float = 0.92
    tp1_part: float = 0.64
    lock_r_after_tp1: float = 0.18
    tp2_r: float = 2.48
    trail_atr_mult: float = 1.90
    max_fee_to_tp1_ratio: float = 0.19
    profile_code: str = "TREND"
    profile_label_tr: str = "Standart Dalga Çıkışı"
    # V7 (all OFF by default; enabled per DNA cell only when they win on Train + Validation):
    # - early fee-covered breakeven: once MFE reaches `be_trigger_r` before TP1, the stop moves (from bar k+1) to
    #   entry + d * (cost_r + be_buffer_r) * risk, so a stopped trade still nets about +be_buffer_r.
    # - stale de-risk: after `stale_frac` of max hold with MFE still below `stale_min_r` and momentum turned
    #   adverse at the bar close, the trade is closed at that close (`STALE_DERISK_EXIT`).
    be_trigger_r: float = 0.0
    be_buffer_r: float = 0.06
    stale_frac: float = 0.0
    stale_min_r: float = 0.38
    # V9 (OFF by default):
    # - fee-aware TP1 lock: after TP1 the stop goes to entry + (cost_r + lock_cost_plus_r) R when that is higher than
    #   `lock_r_after_tp1`, so the runner can never turn the harvested trade into a net loss;
    # - early structural invalidation: after `invalid_after_bars` bars with MFE still < `invalid_mfe_max_r`, a close at
    #   or beyond -`invalid_cut_r` R that also breaks the prior 5-bar structure against the trade with an adverse close
    #   location (CLV) is cut at that close instead of waiting for the full -1R stop.
    lock_cost_plus_r: float = 0.0
    invalid_after_bars: int = 0
    invalid_mfe_max_r: float = 0.25
    invalid_cut_r: float = 0.55

    def describe_tr(self) -> str:
        p_pct = int(round(self.tp1_part * 100))
        r_pct = 100 - p_pct
        return (
            f"{self.profile_label_tr}: +{self.tp1_r:.2f}R'de %{p_pct} kısmi kâr al, sonraki mumda stop "
            f"+{self.lock_r_after_tp1:.2f}R kâr kilidine çekilir; kalan %{r_pct} için +{self.tp2_r:.2f}R hedef + "
            f"{self.trail_atr_mult:.1f}x ATR iz süren stop"
        )


DEFAULT_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.92,
    tp1_part=0.64,
    lock_r_after_tp1=0.18,
    tp2_r=2.48,
    trail_atr_mult=1.90,
    max_fee_to_tp1_ratio=0.19,
    profile_code="TREND",
    profile_label_tr="Trend Dalga Çıkışı (A)",
)

APLUS_TREND_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.98,
    tp1_part=0.60,
    lock_r_after_tp1=0.20,
    tp2_r=2.80,
    trail_atr_mult=2.05,
    max_fee_to_tp1_ratio=0.19,
    profile_code="TREND_APLUS",
    profile_label_tr="A+ Konfluans Trend Çıkışı",
)

MEAN_REV_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.86,
    tp1_part=0.66,
    lock_r_after_tp1=0.18,
    tp2_r=2.15,
    trail_atr_mult=1.75,
    max_fee_to_tp1_ratio=0.19,
    profile_code="MEAN_REV",
    profile_label_tr="Ortalamaya Dönüş Hızlı Kilit Çıkışı",
)

FAST_HARVEST_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.83,
    tp1_part=0.66,
    lock_r_after_tp1=0.18,
    tp2_r=2.10,
    trail_atr_mult=1.75,
    max_fee_to_tp1_ratio=0.195,
    profile_code="AI_FAST_HARVEST",
    profile_label_tr="AI Hızlı Kâr Kilidi (Kârdan Dönüş Koruması)",
)

MICRO_1M_TREND_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.78,
    tp1_part=0.68,
    lock_r_after_tp1=0.22,
    tp2_r=2.20,
    trail_atr_mult=1.80,
    max_fee_to_tp1_ratio=0.21,
    profile_code="MICRO_1M_TREND",
    profile_label_tr="1dk Mikro Dalga Kâr Kilidi Çıkışı",
)

MICRO_1M_MR_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.76,
    tp1_part=0.70,
    lock_r_after_tp1=0.20,
    tp2_r=2.05,
    trail_atr_mult=1.70,
    max_fee_to_tp1_ratio=0.215,
    profile_code="MICRO_1M_MR",
    profile_label_tr="1dk Mikro İndirim Dönüşü Hızlı Kilit",
)

# ---- NOVA_OMNI_APEX_V6 asset-profile exits (never used for GOLD_SPOT / FX profiles) ----
CRYPTO_ASYMMETRIC_TREND_EXIT = NovaExitPlan(
    tp1_r=1.10,
    tp1_part=0.50,
    lock_r_after_tp1=0.25,
    tp2_r=2.65,
    trail_atr_mult=2.10,
    max_fee_to_tp1_ratio=0.18,
    profile_code="CRYPTO_APEX_TREND",
    profile_label_tr="Kripto Asimetrik Dalga Çıkışı",
)

CRYPTO_SWEEP_MR_EXIT = NovaExitPlan(
    tp1_r=1.02,
    tp1_part=0.55,
    lock_r_after_tp1=0.24,
    tp2_r=2.25,
    trail_atr_mult=1.88,
    max_fee_to_tp1_ratio=0.185,
    profile_code="CRYPTO_APEX_SWEEP",
    profile_label_tr="Kripto Likidite Süpürme Çıkışı",
)

INDEX_MOMENTUM_EXIT = NovaExitPlan(
    tp1_r=1.00,
    tp1_part=0.55,
    lock_r_after_tp1=0.22,
    tp2_r=2.75,
    trail_atr_mult=2.05,
    max_fee_to_tp1_ratio=0.19,
    profile_code="INDEX_MOMENTUM",
    profile_label_tr="Endeks/Yüksek Beta Momentum Çıkışı",
)

MEAN_REV_FAMILIES: frozenset[str] = frozenset(
    {
        "ZSCORE",
        "CCI",
        "RSI2_PB",
        "RSI2_P",
        "CONNORS",
        "ROUTER",
        "WAVETREND",
        "VUMANCHU_CIPHER",
        "BB_RANGE",
        "ELLIOT",
        "NADARAYA_ENV",
        "SMC_LIQ_SWEEP",
        "GOLD_STOP_HUNT_WICK",
        "ORDERFLOW_DIVERGENCE_REV",
        "FISHER_EXTREME",
        "MFI_PIVOT_REV",
        "STOCHRSI",
        "SFP_LIQUIDITY_RAID",
        "NFI_DIP_ABSORPTION",
        "MACD_BB_INFLECTION",
        "LIQUIDITY_SWEEP_RECLAIM",
        "SR_SWING_BOUNCE",
        "VWAP_BAND_REVERSION",
    }
)

# V10 entry plans (MARKET is the historical behaviour, bit-identical)
ENTRY_MODES: tuple[str, ...] = ("MARKET", "LIMIT_PULLBACK", "BODY_CLOSE_CONFIRM", "BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT")
STRICT_ENTRY_MODES: frozenset[str] = frozenset({"BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT"})
ENTRY_MODE_LABELS_TR: dict[str, str] = {
    "MARKET": "Piyasa girişi",
    "LIMIT_PULLBACK": "Limit geri çekilme girişi",
    "BODY_CLOSE_CONFIRM": "Gövde kapanışı onaylı giriş",
    "BODY_CLOSE_STRICT": "Kesin gövde kapanışı onaylı giriş (onay yoksa iptal)",
    "LIMIT_PULLBACK_STRICT": "Kesin limit geri çekilme girişi (dolmazsa iptal)",
}

# V10.1 precision exits (balanced payoff: first target near 1R with a fee-covered lock, so a high hit rate can no
# longer hide micro wins against full losses)
PRECISION_BALANCED_EXIT = NovaExitPlan(
    tp1_r=0.95, tp1_part=0.60, lock_r_after_tp1=0.18, tp2_r=2.20, trail_atr_mult=1.85, max_fee_to_tp1_ratio=0.19,
    profile_code="PRECISION_BALANCED", profile_label_tr="Hassas Dengeli Çıkış (TP1 0.95R · %60 · maliyet+0.20R kilit)",
    be_trigger_r=0.75, be_buffer_r=0.06, lock_cost_plus_r=0.20,
)
PRECISION_65_SCALP_EXIT = NovaExitPlan(
    tp1_r=0.85, tp1_part=0.70, lock_r_after_tp1=0.20, tp2_r=1.90, trail_atr_mult=1.75, max_fee_to_tp1_ratio=0.20,
    profile_code="PRECISION_65_SCALP", profile_label_tr="Hassas %65 Scalp Çıkışı (TP1 0.85R · %70 · maliyet+0.25R kilit)",
    be_trigger_r=0.70, be_buffer_r=0.06, lock_cost_plus_r=0.25,
)
# V12 GoldDedicatedEngine exits (XAUUSD): no early break-even scratch before TP1 (gold wicks through 0.22R BE stops)
GOLD_1M_SCALP_EXIT = NovaExitPlan(
    tp1_r=0.85, tp1_part=0.65, lock_r_after_tp1=0.20, tp2_r=1.95, trail_atr_mult=1.80, max_fee_to_tp1_ratio=0.20,
    profile_code="GOLD_1M_SCALP", profile_label_tr="Altın Kill Zone Scalp Çıkışı (TP1 0.85R · %65 · koşucu)",
    be_trigger_r=0.0, lock_cost_plus_r=0.20,
)
GOLD_SWING_092_EXIT = NovaExitPlan(
    tp1_r=0.92, tp1_part=0.60, lock_r_after_tp1=0.18, tp2_r=2.40, trail_atr_mult=1.90, max_fee_to_tp1_ratio=0.19,
    profile_code="GOLD_SWING_092", profile_label_tr="Altın Yapısal Salınım Çıkışı (TP1 0.92R · %60 · erken BE yok)",
    be_trigger_r=0.0, lock_cost_plus_r=0.20,
)
GOLD_WIDE_RUNNER_EXIT = NovaExitPlan(
    tp1_r=1.00, tp1_part=0.50, lock_r_after_tp1=0.20, tp2_r=3.20, trail_atr_mult=2.20, max_fee_to_tp1_ratio=0.18,
    profile_code="GOLD_WIDE_RUNNER", profile_label_tr="Altın Geniş Koşucu Çıkışı (TP1 1R · %50 · koşucu 3.2R)",
    be_trigger_r=0.0, lock_cost_plus_r=0.20,
)
# V12.1 domain-neutral exits for the un-starved crypto / FX / index search (no early break-even scratch: the BTC 4h
# payoff trap was 0.22R BE scratches against full -1R stops)
WIDE_RUNNER_NO_EARLY_BE_EXIT = NovaExitPlan(
    tp1_r=1.00, tp1_part=0.50, lock_r_after_tp1=0.20, tp2_r=3.00, trail_atr_mult=2.10, max_fee_to_tp1_ratio=0.18,
    profile_code="WIDE_RUNNER_NO_EARLY_BE", profile_label_tr="Geniş Koşucu Çıkışı (TP1 1R · %50 · erken BE yok)",
    be_trigger_r=0.0, lock_cost_plus_r=0.20,
)
BALANCED_NO_EARLY_BE_EXIT = NovaExitPlan(
    tp1_r=0.95, tp1_part=0.60, lock_r_after_tp1=0.18, tp2_r=2.20, trail_atr_mult=1.85, max_fee_to_tp1_ratio=0.19,
    profile_code="BALANCED_NO_EARLY_BE", profile_label_tr="Dengeli Çıkış (TP1 0.95R · %60 · erken BE yok)",
    be_trigger_r=0.0, lock_cost_plus_r=0.20,
)
STRUCTURAL_RUNNER_EXIT = NovaExitPlan(
    tp1_r=1.02, tp1_part=0.50, lock_r_after_tp1=0.22, tp2_r=2.85, trail_atr_mult=2.05, max_fee_to_tp1_ratio=0.18,
    profile_code="STRUCTURAL_RUNNER", profile_label_tr="Yapısal Koşucu Çıkışı (TP1 1.02R · %50 · koşucu 2.85R)",
    be_trigger_r=0.0, lock_cost_plus_r=0.20,
)
MEAN_REV_HARVEST_EXIT = NovaExitPlan(
    tp1_r=0.82, tp1_part=0.68, lock_r_after_tp1=0.20, tp2_r=1.95, trail_atr_mult=1.75, max_fee_to_tp1_ratio=0.20,
    profile_code="MEAN_REV_HARVEST", profile_label_tr="Ortalamaya Dönüş Hızlı Hasat Çıkışı (TP1 0.82R · %68)",
    be_trigger_r=0.66, be_buffer_r=0.06, lock_cost_plus_r=0.20,
)
# V13.1 dedicated timeframe high-win-rate first-passage harvest exits
ULTRA_FAST_HARVEST_1M_EXIT = NovaExitPlan(
    tp1_r=0.72, tp1_part=0.72, lock_r_after_tp1=0.18, tp2_r=1.80, trail_atr_mult=1.55, max_fee_to_tp1_ratio=0.22,
    profile_code="ULTRA_FAST_HARVEST_1M",
    profile_label_tr="Mikro 1dk/5dk Ultra Hızlı Hasat Çıkışı (TP1 0.72R · %72 · BE 0.58R)",
    be_trigger_r=0.58, be_buffer_r=0.06, lock_cost_plus_r=0.18,
)
INTRADAY_HIGH_PROB_78_EXIT = NovaExitPlan(
    tp1_r=0.78, tp1_part=0.68, lock_r_after_tp1=0.20, tp2_r=2.10, trail_atr_mult=1.75, max_fee_to_tp1_ratio=0.21,
    profile_code="INTRADAY_HIGH_PROB_78",
    profile_label_tr="Gün İçi Yüksek Olasılıklı Hasat Çıkışı (TP1 0.78R · %68 · BE 0.62R)",
    be_trigger_r=0.62, be_buffer_r=0.06, lock_cost_plus_r=0.20,
)
HTF_SWING_HARVEST_80_EXIT = NovaExitPlan(
    tp1_r=0.80, tp1_part=0.66, lock_r_after_tp1=0.22, tp2_r=2.50, trail_atr_mult=1.95, max_fee_to_tp1_ratio=0.20,
    profile_code="HTF_SWING_HARVEST_80",
    profile_label_tr="Üst Zaman Dilimi Salınım Hasat Çıkışı (TP1 0.80R · %66 · BE 0.65R)",
    be_trigger_r=0.65, be_buffer_r=0.05, lock_cost_plus_r=0.20,
)
GOLD_SWING_HARVEST_78_EXIT = NovaExitPlan(
    tp1_r=0.78, tp1_part=0.68, lock_r_after_tp1=0.20, tp2_r=2.20, trail_atr_mult=1.85, max_fee_to_tp1_ratio=0.20,
    profile_code="GOLD_SWING_HARVEST_78",
    profile_label_tr="Altın Yüksek Olasılıklı Salınım Hasat Çıkışı (TP1 0.78R · %68 · BE 0.60R)",
    be_trigger_r=0.60, be_buffer_r=0.08, lock_cost_plus_r=0.18,
)
# V12.3 GoldPro first-passage harvest exits (XAUUSD only): TP1 near the gold MFE distribution, a fee-covered lock from
# be_trigger_r so +0.6R..+0.9R moves stop turning into -1R reversals, runner to 2.3R
_GOLD_PRO_TP1_BE = {"1m": (0.75, 0.59), "5m": (0.75, 0.59), "10m": (0.78, 0.62), "15m": (0.80, 0.64),
                    "30m": (0.85, 0.68), "1h": (0.88, 0.70), "4h": (0.88, 0.70)}
GOLD_PRO_EXITS: dict[str, NovaExitPlan] = {
    tf: NovaExitPlan(
        tp1_r=tp1, tp1_part=0.65, lock_r_after_tp1=0.22, tp2_r=2.30, trail_atr_mult=1.85, max_fee_to_tp1_ratio=0.19,
        profile_code="GOLD_PRO", profile_label_tr=f"Altın Pro Hasat Çıkışı (TP1 {tp1:.2f}R · %65 · BE {be:.2f}R)",
        be_trigger_r=be, be_buffer_r=0.10, lock_cost_plus_r=0.18,
    )
    for tf, (tp1, be) in _GOLD_PRO_TP1_BE.items()
}
GOLD_MAX_HOLD: dict[str, int] = {"1m": 45, "5m": 36, "10m": 32, "15m": 28, "30m": 24, "1h": 22, "4h": 18}
PRECISION_EXITS: dict[str, NovaExitPlan] = {
    "PRECISION_BALANCED": PRECISION_BALANCED_EXIT, "PRECISION_65_SCALP": PRECISION_65_SCALP_EXIT,
    "STRUCTURAL_RUNNER": STRUCTURAL_RUNNER_EXIT, "MEAN_REV_HARVEST": MEAN_REV_HARVEST_EXIT,
    "ULTRA_FAST_HARVEST_1M": ULTRA_FAST_HARVEST_1M_EXIT,
    "INTRADAY_HIGH_PROB_78": INTRADAY_HIGH_PROB_78_EXIT,
    "HTF_SWING_HARVEST_80": HTF_SWING_HARVEST_80_EXIT,
    "GOLD_SWING_HARVEST_78": GOLD_SWING_HARVEST_78_EXIT,
    "GOLD_1M_SCALP": GOLD_1M_SCALP_EXIT, "GOLD_SWING_092": GOLD_SWING_092_EXIT, "GOLD_WIDE_RUNNER": GOLD_WIDE_RUNNER_EXIT,
    "WIDE_RUNNER_NO_EARLY_BE": WIDE_RUNNER_NO_EARLY_BE_EXIT, "BALANCED_NO_EARLY_BE": BALANCED_NO_EARLY_BE_EXIT,
}
PRECISION_SCALP_MIN_SL_ATR = 1.35  # stop floor (x structural ATR) for PRECISION_65_SCALP on 1m / 5m / 10m
PRECISION_SCALP_FLOOR_TFS = frozenset({"1m", "5m", "10m"})
MAX_ENTRY_WAIT_BARS = 6


def select_nova_exit_plan(
    family: str,
    *,
    quality_grade: str = "A",
    dynamic_enabled: bool = True,
    ai_fast_harvest: bool = False,
    brain_runner_boost: float = 0.0,
    fallback_plan: NovaExitPlan = DEFAULT_NOVA_EXIT,
    timeframe: str = "1h",
    micro_profile: str = "OTHER",
    profile_exits_enabled: bool = True,
) -> NovaExitPlan:
    if not dynamic_enabled:
        return fallback_plan
    fam_u = str(family or "").strip().upper()
    prof = str(micro_profile or "OTHER").upper()
    if profile_exits_enabled and prof in ("CRYPTO_MAJOR", "CRYPTO_ALT") and timeframe in ("1m", "3m", "5m", "10m", "15m"):
        # Commission-positive asymmetric crypto exits: TP1 >= 1.02R so the 10 bps round trip is cleared comfortably.
        if ai_fast_harvest or fam_u in MEAN_REV_FAMILIES:
            return CRYPTO_SWEEP_MR_EXIT
        return CRYPTO_ASYMMETRIC_TREND_EXIT
    if profile_exits_enabled and prof in ("SILVER_HIGH_BETA", "US_EQUITY_INDEX") and timeframe != "1m":
        if not ai_fast_harvest and fam_u not in MEAN_REV_FAMILIES:
            return INDEX_MOMENTUM_EXIT
    if timeframe == "1m":
        base = MICRO_1M_MR_NOVA_EXIT if (ai_fast_harvest or fam_u in MEAN_REV_FAMILIES) else MICRO_1M_TREND_NOVA_EXIT
        if brain_runner_boost > 0.02:
            boosted_tp2 = round(min(2.75, base.tp2_r + brain_runner_boost), 2)
            return replace(base, tp2_r=boosted_tp2)
        return base
    if ai_fast_harvest:
        return FAST_HARVEST_NOVA_EXIT
    if fam_u in MEAN_REV_FAMILIES:
        base = MEAN_REV_NOVA_EXIT
    elif quality_grade == "A+":
        base = APLUS_TREND_NOVA_EXIT
    else:
        base = DEFAULT_NOVA_EXIT

    if brain_runner_boost > 0.02:
        boosted_tp2 = round(min(3.15, base.tp2_r + brain_runner_boost), 2)
        return replace(base, tp2_r=boosted_tp2)
    return base


def describe_v2_exit_matrix_tr() -> str:
    return (
        "AI Dinamik Çıkış Matrisi (1dk–4sa): 1dk Mikro Dalga +0.78R (%68 kilit) / +2.20R; "
        "Ortalamaya dönüşte +0.86R (%66 kilit) / +2.15R; "
        "Dalga Trend (A) +0.92R (%64 kilit) / +2.48R; A+ Konfluans +0.98R / +2.80R; "
        "AI MAE/MFE Öğrenmeli Kârdan Dönüş Korumasında +0.83R (%66 hızlı kilit)"
    )


TIMEFRAME_MAX_HOLD: dict[str, int] = {
    "1m": 320,
    "3m": 150,
    "5m": 120,
    "10m": 84,
    "15m": 62,
    "30m": 44,
    "1h": 30,
    "2h": 26,
    "4h": 24,
}

# Timeframe-calibrated structural swing scale so 1m/5m/10m achieve viable fee-to-target ratios (`cost_r ~ 0.07–0.14R`)
TF_STRUCTURAL_ATR_SCALE: dict[str, float] = {
    "1m": 7.20,
    "3m": 5.00,
    "5m": 4.20,
    "10m": 2.90,
    "15m": 2.25,
    "30m": 1.35,
    "1h": 1.15,
    "2h": 1.05,
    "4h": 1.00,
}


# V11.2 natural timeframe structural scale for Unified AI Core slots: a 1.5 ATR structural stop stays near the real
# swing instead of the legacy 6-11 ATR on 1m-15m (where most winning intraday moves reversed before TP1). The fee guard
# (`min_viable_risk`, `max_fee_to_tp1_ratio`) is enforced identically in both modes, so fees never become a trap.
NATURAL_STRUCTURAL_ATR_SCALE: dict[str, float] = {
    "1m": 2.40,
    "3m": 2.10,
    "5m": 1.85,
    "10m": 1.55,
    "15m": 1.35,
    "30m": 1.15,
    "1h": 1.05,
    "2h": 1.02,
    "4h": 1.00,
}
# V12 Gold Structural ATR scale (XAUUSD only): gold's 1m-5m stop-hunt wicks need a wider structural stop than FX,
# while 1h / 4h gold swings stay at 1.0-1.05 ATR (fee guard unchanged)
GOLD_STRUCTURAL_ATR_SCALE: dict[str, float] = {
    "1m": 2.20, "5m": 1.75, "10m": 1.50, "15m": 1.30, "30m": 1.15, "1h": 1.05, "4h": 1.00,
}
SCALE_MODES: tuple[str, ...] = ("LEGACY", "NATURAL_STRUCTURAL", "GOLD_STRUCTURAL")

# V11.2 round-trip costs (spread + commission) of institutional-grade retail CFD / ECN venues
CRYPTO_MAJORS: frozenset[str] = frozenset({"BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT"})
FX_MAJORS: frozenset[str] = frozenset({"EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"})


def structural_atr_scale(timeframe: str, scale_mode: str = "LEGACY") -> float:
    mode = str(scale_mode or "").upper()
    table = {"NATURAL_STRUCTURAL": NATURAL_STRUCTURAL_ATR_SCALE, "GOLD_STRUCTURAL": GOLD_STRUCTURAL_ATR_SCALE}.get(mode, TF_STRUCTURAL_ATR_SCALE)
    return float(table.get(timeframe, 1.0))


def cost_rate_for_asset(symbol: str, asset_class: str) -> float:
    sym_u = str(symbol or "").upper()
    ac_u = str(asset_class or "").upper()
    if sym_u == "XAUUSD":
        return 0.00012  # ~$0.44 round trip at $3,650
    if sym_u == "XAGUSD":
        return 0.00025
    if ac_u == "COMMODITIES":
        return 0.00025
    if ac_u == "FOREX":
        return 0.00010 if sym_u in FX_MAJORS else 0.00014  # majors ~1.0-1.2 pip, crosses wider
    if ac_u in ("INDICES", "STOCKS", "EQUITIES"):
        return 0.00008  # NAS100 ~1.5 pts, US30 ~3.5 pts
    return 0.00080 if sym_u in CRYPTO_MAJORS else 0.00100


# V9 structural-magnet geometry: TP1 at a high-probability first-passage magnet (0.80R) harvesting 67 %, stop locked to
# entry + (cost + 0.15R) from the next bar, 33 % runner to +2.6R with an ATR trail; TP1 must be >= 6.5x the round-trip
# cost (fees < ~15 % of TP1); dead trades are cut early on a structural break instead of the full stop.
V9_MAGNET_EXIT = NovaExitPlan(
    tp1_r=0.80,
    tp1_part=0.67,
    lock_r_after_tp1=0.15,
    tp2_r=2.60,
    trail_atr_mult=1.90,
    max_fee_to_tp1_ratio=round(1.0 / 6.5, 4),
    profile_code="V9_MAGNET",
    profile_label_tr="V9 Yapısal Mıknatıs Çıkışı",
    lock_cost_plus_r=0.15,
    invalid_after_bars=4,
    invalid_mfe_max_r=0.25,
    invalid_cut_r=0.55,
)


def simulate_nova_candidate_at(
    idx: int,
    direction_int: int,
    sl_atr_mult: float,
    x: dict[str, np.ndarray],
    *,
    timeframe: str,
    cost_rate: float,
    decimals: int = 4,
    exit_plan: NovaExitPlan = DEFAULT_NOVA_EXIT,
    warmup_bars: int = 210,
    slippage_bps: float = 0.0,
    entry_delay_bars: int = 0,
    entry_mode: str = "MARKET",
    entry_frac: float = 0.0,
    entry_wait_bars: int = 3,
    sl_buffer_atr: float = 0.0,
    scale_mode: str = "LEGACY",
    max_hold_override: int = 0,
    own_atr_sl_bounds: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    """
    Simulate one trade signaled at closed bar `idx` (`0` .. `n - 1`).
    `max_hold_override` > 0 replaces the timeframe's default max hold (V12.3 GoldPro: intraday gold never rots
    overnight); 0 keeps every existing path bit-identical.
    `scale_mode`: "LEGACY" (TF_STRUCTURAL_ATR_SCALE, the default: untouched legacy / locked slots stay bit-identical) or
    "NATURAL_STRUCTURAL" (NATURAL_STRUCTURAL_ATR_SCALE, Unified AI Core slots); the fee guard is the same in both.
    If `idx + 1 + entry_delay_bars >= n` (the latest just-closed bar with no fill bar yet), emits an `OPEN` live signal
    anchored to `close[idx]` with causal `ATR[idx]` geometry.

    V10 entry plans (decided at bar `idx`, all causal):
      MARKET             fill at the open of bar idx+1 (+delay) — the historical behaviour.
      LIMIT_PULLBACK     limit at `entry_frac` x risk back toward the stop, valid for `entry_wait_bars` bars; a bar that
                         touches the limit fills there (no favourable excursion counted on that bar); not touched ->
                         bounded fallback: market fill at the next open, so the signal is never dropped.
      BODY_CLOSE_CONFIRM wait for a bar closing beyond the signal bar's close in the trade direction, fill at the next
                         open; none within the window -> market fallback at the next open.
      If the stop price trades while the plan is still waiting, the trade is booked as a full stop-out at the
      reference geometry (pessimistic, never skipped).
    V10.1 strict plans (realistic order handling, the default for confirmation / pullback entries):
      BODY_CLOSE_STRICT      fill at open[k+1] only when a bar k in idx+1 .. idx+wait closes beyond close[idx] in the
                             trade direction before the planned stop trades; stop first, or no confirmation within the
                             window -> the alert is cancelled (returns None, nothing booked).
      LIMIT_PULLBACK_STRICT  fill only when price touches the limit within `wait` bars (the fill bar is checked
                             stop-first, so a bar touching both books the loss); never touched -> expires unfilled
                             (None). Never chases at market.
      While the window is still open on the newest bars the signal stays OPEN (pending order).
    `sl_buffer_atr` pushes the structural stop out by that many structural ATRs (risk grows, R is recomputed).
    """
    t_arr, o, h, lo, c, atr = x["t"], x["o"], x["h"], x["lo"], x["c"], x["atr"]
    n = len(c)
    if idx < warmup_bars or idx >= n or direction_int not in (-1, 1):
        return None
    atr_val = float(atr[idx])
    if not (math.isfinite(atr_val) and atr_val > 0):
        return None

    d = int(direction_int)
    delay = max(0, int(entry_delay_bars))
    fill_idx = idx + 1 + delay
    slip_rate = max(0.0, float(slippage_bps)) * 1e-4

    base_entry = float(o[fill_idx]) if (fill_idx < n) else float(c[idx])
    if not (math.isfinite(base_entry) and base_entry > 0):
        return None
    entry_raw = base_entry * (1.0 + d * slip_rate)

    tf_scale = structural_atr_scale(timeframe, scale_mode)
    struct_atr_px = atr_val * tf_scale
    raw_struct_risk = float(sl_atr_mult) * struct_atr_px
    if own_atr_sl_bounds is not None:
        lo_m, hi_m = float(own_atr_sl_bounds[0]), float(own_atr_sl_bounds[1])
        lo_px = max(1e-9, lo_m * atr_val)
        hi_px = max(lo_px, hi_m * atr_val)
        raw_struct_risk = min(hi_px, max(lo_px, raw_struct_risk))
        struct_atr_px = min(struct_atr_px, raw_struct_risk)
    eff_cost_rate = max(0.0, float(cost_rate)) + slip_rate
    cost_px = eff_cost_rate * entry_raw
    min_viable_risk = cost_px / max(exit_plan.tp1_r * (exit_plan.max_fee_to_tp1_ratio - 0.005), 1e-9)
    # Skip dead flatline micro-bars where volatility is < 50% of viable fee-clearing swing
    if raw_struct_risk < 0.50 * min_viable_risk:
        return None

    risk = max(raw_struct_risk, min_viable_risk)
    if own_atr_sl_bounds is not None:
        hi_px = max(1e-9, float(own_atr_sl_bounds[1]) * atr_val)
        if min_viable_risk > hi_px:
            return None
        risk = min(risk, hi_px)
    eff_trail_scale = min(tf_scale, risk / max(atr_val, 1e-9)) if own_atr_sl_bounds is not None else tf_scale
    fee_ratio = cost_px / max(exit_plan.tp1_r * risk, 1e-12)
    if fee_ratio > exit_plan.max_fee_to_tp1_ratio:
        return None

    mode = str(entry_mode or "MARKET").upper()
    if mode not in ENTRY_MODES:
        mode = "MARKET"
    buf = max(0.0, float(sl_buffer_atr or 0.0))
    if buf > 0:
        risk = risk + buf * struct_atr_px
        if own_atr_sl_bounds is not None:
            risk = min(risk, max(1e-9, float(own_atr_sl_bounds[1]) * atr_val))
        fee_ratio = cost_px / max(exit_plan.tp1_r * risk, 1e-12)
    sl_initial = entry_raw - d * risk
    entry_fill_kind = "MARKET"
    first_bar_no_fav = False
    ref_entry = entry_raw
    if mode in STRICT_ENTRY_MODES and fill_idx < n:
        wait = max(1, min(int(entry_wait_bars or 3), MAX_ENTRY_WAIT_BARS))
        frac = min(max(float(entry_frac or 0.0), 0.05), 0.7) if mode == "LIMIT_PULLBACK_STRICT" else 0.0
        sig_close = float(c[idx])
        window_end = fill_idx + wait - 1
        last_k = min(n - 1, window_end)
        limit = ref_entry - d * frac * risk
        strict_fill: tuple[int, float | None, bool] | None = None
        for k in range(fill_idx, last_k + 1):
            if mode == "LIMIT_PULLBACK_STRICT":
                if (d == 1 and float(lo[k]) <= limit) or (d == -1 and float(h[k]) >= limit):
                    px = min(float(o[k]), limit) if d == 1 else max(float(o[k]), limit)
                    strict_fill = (k, px, True)
                    break
            else:
                if (d == 1 and float(lo[k]) <= sl_initial) or (d == -1 and float(h[k]) >= sl_initial):
                    return None  # the stop traded before any confirmation: alert cancelled, no position
                if (float(c[k]) - sig_close) * d > 0:
                    strict_fill = (k + 1, None, False)
                    break
        if strict_fill is None:
            if window_end <= n - 1:
                return None  # window exhausted: cancelled / expired unfilled
            fill_idx = n  # still waiting on the newest bar: pending order, signal stays OPEN
            entry_fill_kind = "PENDING"
        else:
            f_idx, px, is_limit = strict_fill
            if f_idx >= n:
                fill_idx = n
                entry_fill_kind = "PENDING"
            else:
                fill_idx = f_idx
                entry_raw = float(px) if px is not None else float(o[f_idx]) * (1.0 + d * slip_rate)
                first_bar_no_fav = bool(is_limit)
                risk = (entry_raw - sl_initial) * d
                if risk <= 0:
                    return None  # gapped through the stop before the order could rest: no fill
                cost_px = eff_cost_rate * entry_raw
                fee_ratio = cost_px / max(exit_plan.tp1_r * risk, 1e-12)
                entry_fill_kind = "LIMIT" if is_limit else "CONFIRM"
    elif mode != "MARKET" and fill_idx < n:
        wait = max(1, min(int(entry_wait_bars or 3), MAX_ENTRY_WAIT_BARS))
        frac = min(max(float(entry_frac or 0.0), 0.0), 0.7)
        sig_close = float(c[idx])
        new_fill = None
        stopped = False
        last_k = min(n - 1, fill_idx + wait - 1)
        for k in range(fill_idx, last_k + 1):
            if mode == "LIMIT_PULLBACK" and frac > 0:
                limit = ref_entry - d * frac * (ref_entry - sl_initial) * d
                touched = (d == 1 and float(lo[k]) <= limit) or (d == -1 and float(h[k]) >= limit)
                if touched:
                    px = min(float(o[k]), limit) if d == 1 else max(float(o[k]), limit)
                    new_fill = (k, px, True)
                    break
            if (d == 1 and float(lo[k]) <= sl_initial) or (d == -1 and float(h[k]) >= sl_initial):
                stopped = True
                break
            if mode == "BODY_CLOSE_CONFIRM" and (float(c[k]) - sig_close) * d > 0:
                new_fill = (k + 1, None, False)
                break
        if stopped:
            entry_fill_kind = "STOP_BEFORE_FILL"
        elif new_fill is None:
            new_fill = (last_k + 1, None, False)
            entry_fill_kind = "FALLBACK_MARKET"
        else:
            entry_fill_kind = "LIMIT" if new_fill[2] else "CONFIRM"
        if new_fill is not None:
            f_idx, px, is_limit = new_fill
            if f_idx >= n:
                fill_idx = n  # the plan is still waiting on the newest bar: the signal stays OPEN
            else:
                fill_idx = f_idx
                entry_raw = float(px) if px is not None else float(o[f_idx]) * (1.0 + d * slip_rate)
                first_bar_no_fav = bool(is_limit)
                risk = (entry_raw - sl_initial) * d
                if risk <= 0:
                    entry_fill_kind = "STOP_BEFORE_FILL"
                    entry_raw, risk = ref_entry, (ref_entry - sl_initial) * d
                else:
                    cost_px = eff_cost_rate * entry_raw
                    fee_ratio = cost_px / max(exit_plan.tp1_r * risk, 1e-12)
    tp1_price = entry_raw + d * exit_plan.tp1_r * risk
    tp2_price = entry_raw + d * exit_plan.tp2_r * risk
    cost_r = cost_px / risk
    max_hold = int(max_hold_override) if int(max_hold_override or 0) > 0 else TIMEFRAME_MAX_HOLD.get(timeframe, 28)
    plan_fields: dict[str, Any] = {}
    if mode != "MARKET" or buf > 0:
        plan_fields = {"entry_mode": mode, "entry_fill": entry_fill_kind, "entry_ref_price": round(ref_entry, decimals),
                       "sl_buffer_atr": round(buf, 3)}
        if mode in ("LIMIT_PULLBACK", "LIMIT_PULLBACK_STRICT"):
            plan_fields["entry_limit_price"] = round(ref_entry - frac_px(entry_frac) * (ref_entry - sl_initial), decimals)
    if entry_fill_kind == "STOP_BEFORE_FILL":
        k_s = next((k for k in range(idx + 1 + delay, n) if (d == 1 and lo[k] <= sl_initial) or (d == -1 and h[k] >= sl_initial)), n - 1)
        return {
            "bar_idx": idx, "bar_ts": int(t_arr[idx]), "entry_bar_idx": idx + 1 + delay, "exit_bar_idx": k_s,
            "exit_ts": int(t_arr[k_s]), "bars_held": int(k_s - idx), "dir_int": d, "direction": "BUY" if d == 1 else "SELL",
            "entry_price": round(ref_entry, decimals), "sl_price": round(sl_initial, decimals),
            "tp1_price": round(ref_entry + d * exit_plan.tp1_r * (ref_entry - sl_initial) * d, decimals),
            "tp2_price": round(ref_entry + d * exit_plan.tp2_r * (ref_entry - sl_initial) * d, decimals),
            "tp1_part": exit_plan.tp1_part, "lock_r_after_tp1": exit_plan.lock_r_after_tp1,
            "trail_atr_mult": exit_plan.trail_atr_mult, "structural_atr_px": round(struct_atr_px, decimals + 2),
            "sl_dist": risk, "cost_r": round(cost_r, 4), "fee_tp1_pct": round(fee_ratio * 100.0, 2), "tp1_hit": False,
            "mfe_r": 0.0, "mfe_before_sl_r": 0.0, "mae_r": 1.0, "resolved": True, "outcome": "SL_HIT",
            "exit_reason": "SL_HIT", "gross_r": -1.0, "net_r": round(-1.0 - cost_r, 4), **plan_fields,
        }

    if fill_idx >= n:
        return {
            "bar_idx": idx,
            "bar_ts": int(t_arr[idx]),
            "entry_bar_idx": idx,
            "exit_bar_idx": None,
            "exit_ts": None,
            "bars_held": 0,
            "dir_int": d,
            "direction": "BUY" if d == 1 else "SELL",
            "entry_price": round(entry_raw, decimals),
            "sl_price": round(sl_initial, decimals),
            "tp1_price": round(tp1_price, decimals),
            "tp2_price": round(tp2_price, decimals),
            "tp1_part": exit_plan.tp1_part,
            "lock_r_after_tp1": exit_plan.lock_r_after_tp1,
            "trail_atr_mult": exit_plan.trail_atr_mult,
            "structural_atr_px": round(struct_atr_px, decimals + 2),
            "sl_dist": risk,
            "cost_r": round(cost_r, 4),
            "fee_tp1_pct": round(fee_ratio * 100.0, 2),
            "tp1_hit": False,
            "mfe_r": 0.0,
            "mfe_before_sl_r": 0.0,
            "mae_r": 0.0,
            "resolved": False,
            "outcome": "OPEN",
            "exit_reason": "OPEN",
            "gross_r": 0.0,
            "net_r": 0.0,
            **plan_fields,
        }

    sl = sl_initial
    part_done = False
    banked = 0.0
    rem = 1.0
    best = entry_raw
    exit_r: float | None = None
    exit_reason = "OPEN"
    k_limit = fill_idx + max_hold
    k_end = min(n - 1, k_limit)
    k_exit = k_end
    max_mfe_r = 0.0
    mfe_before_sl_r = 0.0
    max_mae_r = 0.0
    be_armed = False
    stale_after = int(math.ceil(exit_plan.stale_frac * max_hold)) if exit_plan.stale_frac > 0 else 0

    for k in range(fill_idx, k_end + 1):
        ok, hk, lk = float(o[k]), float(h[k]), float(lo[k])
        adv = lk if d == 1 else hk
        cur_mae = max(0.0, (entry_raw - adv) * d / risk)
        if cur_mae > max_mae_r:
            max_mae_r = cur_mae

        # 1. Pessimistic SL check FIRST (before counting bar k's favorable wick!)
        if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
            fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > fill_idx else sl
            fill_slipped = fill - d * (base_entry * slip_rate * 0.5)
            exit_r = (fill_slipped - entry_raw) * d / risk
            exit_reason = "TRAIL_LOCK_HIT" if part_done else ("BE_FEE_LOCK_HIT" if be_armed else "SL_HIT")
            k_exit = k
            mfe_before_sl_r = max_mfe_r
            break
        if first_bar_no_fav and k == fill_idx:
            continue  # limit filled inside this bar: its favourable extreme may have printed before the fill

        fav = hk if d == 1 else lk
        mfe = max(0.0, (fav - entry_raw) * d / risk)
        if mfe > max_mfe_r:
            max_mfe_r = mfe

        # 2. Full TP2 target reached
        if mfe >= exit_plan.tp2_r:
            if not part_done:
                banked = exit_plan.tp1_part * exit_plan.tp1_r
                rem = 1.0 - exit_plan.tp1_part
                part_done = True
            exit_r = exit_plan.tp2_r
            exit_reason = "TP2_HIT"
            k_exit = k
            break

        # 3. TP1 partial reached — stop moves to fee-covered breakeven for bar k+1 onward
        if not part_done and mfe >= exit_plan.tp1_r:
            part_done = True
            banked = exit_plan.tp1_part * exit_plan.tp1_r
            rem = 1.0 - exit_plan.tp1_part
            lock_r = exit_plan.lock_r_after_tp1
            if exit_plan.lock_cost_plus_r > 0:
                lock_r = max(lock_r, cost_r + exit_plan.lock_cost_plus_r)
            lock_sl = entry_raw + d * lock_r * risk
            sl = max(sl, lock_sl) if d == 1 else min(sl, lock_sl)
            best = fav
            continue

        # 4. Chandelier ATR runner trail on bars after TP1
        if part_done and exit_plan.trail_atr_mult > 0:
            atr_k = float(atr[k]) if (math.isfinite(atr[k]) and atr[k] > 0) else atr_val
            best = max(best, fav) if d == 1 else min(best, fav)
            tr_sl = best - d * exit_plan.trail_atr_mult * atr_k * eff_trail_scale
            sl = max(sl, tr_sl) if d == 1 else min(sl, tr_sl)

        # 5. V7 early fee-covered breakeven (known at the close of bar k, protects bars k+1 onward)
        if not part_done and not be_armed and exit_plan.be_trigger_r > 0 and max_mfe_r >= exit_plan.be_trigger_r:
            be_armed = True
            be_sl = entry_raw + d * (cost_r + exit_plan.be_buffer_r) * risk
            sl = max(sl, be_sl) if d == 1 else min(sl, be_sl)

        # 5b. V9 early structural invalidation (decided at bar k's close; filled at that close)
        if (
            exit_plan.invalid_after_bars > 0
            and not part_done
            and (k - fill_idx + 1) >= exit_plan.invalid_after_bars
            and max_mfe_r < exit_plan.invalid_mfe_max_r
            and k >= 6
        ):
            ck = float(c[k])
            r_close = (ck - entry_raw) * d / risk
            rng_k = max(hk - lk, 1e-12)
            clv_k = (ck - lk) / rng_k
            prior_lo = float(np.min(lo[k - 5:k]))
            prior_hi = float(np.max(h[k - 5:k]))
            broke = (d == 1 and ck < prior_lo and clv_k <= 0.35) or (d == -1 and ck > prior_hi and clv_k >= 0.65)
            if r_close <= -exit_plan.invalid_cut_r and broke:
                exit_r = r_close
                exit_reason = "STRUCTURAL_INVALIDATION_EXIT"
                k_exit = k
                mfe_before_sl_r = max_mfe_r
                break

        # 6. V7 stale de-risk: a trade going nowhere with momentum turning against it is closed at bar k's close
        if (
            stale_after > 0
            and not part_done
            and (k - fill_idx + 1) >= stale_after
            and max_mfe_r < exit_plan.stale_min_r
            and k >= 3
        ):
            ck = float(c[k])
            if (ck - float(c[k - 3])) * d < 0 and (ck - entry_raw) * d < 0:
                exit_r = (ck - entry_raw) * d / risk
                exit_reason = "STALE_DERISK_EXIT"
                k_exit = k
                mfe_before_sl_r = max_mfe_r
                break

    resolved = True
    if exit_r is None:
        resolved = k_limit <= (n - 1)
        exit_r = (float(c[k_end]) - entry_raw) * d / risk
        k_exit = k_end
        exit_reason = "TIME_EXIT" if resolved else "OPEN"
        mfe_before_sl_r = max_mfe_r

    gross_r = banked + rem * float(exit_r)
    net_r = gross_r - cost_r
    if not resolved:
        outcome = "OPEN"
    else:
        outcome = "TP_HIT" if net_r > 0 else "SL_HIT"

    return {
        "bar_idx": idx,
        "bar_ts": int(t_arr[idx]),
        "entry_bar_idx": fill_idx,
        "exit_bar_idx": k_exit if resolved else None,
        "exit_ts": int(t_arr[k_exit]) if resolved else None,
        "bars_held": int(k_exit - idx),
        "dir_int": d,
        "direction": "BUY" if d == 1 else "SELL",
        "entry_price": round(entry_raw, decimals),
        "sl_price": round(sl_initial, decimals),
        "tp1_price": round(tp1_price, decimals),
        "tp2_price": round(tp2_price, decimals),
        "tp1_part": exit_plan.tp1_part,
        "lock_r_after_tp1": exit_plan.lock_r_after_tp1,
        "trail_atr_mult": exit_plan.trail_atr_mult,
        "structural_atr_px": round(struct_atr_px, decimals + 2),
        "sl_dist": risk,
        "cost_r": round(cost_r, 4),
        "fee_tp1_pct": round(fee_ratio * 100.0, 2),
        "tp1_hit": part_done,
        "mfe_r": round(max_mfe_r, 3),
        "mfe_before_sl_r": round(mfe_before_sl_r, 3),
        "mae_r": round(abs(max_mae_r), 3),
        "resolved": resolved,
        "outcome": outcome,
        "exit_reason": exit_reason,
        "gross_r": round(gross_r, 4),
        "net_r": round(net_r, 4),
        **plan_fields,
    }


def apply_exit_override(plan: NovaExitPlan, override: Any) -> NovaExitPlan:
    """Slot / evolution exit override on top of the selected plan (None -> unchanged)."""
    ov = str(override or "").upper()
    if ov == "WIDE_RUNNER":
        return replace(plan, tp1_r=max(plan.tp1_r, 1.0), tp1_part=0.5, tp2_r=max(plan.tp2_r, 3.0),
                       profile_code="V10_WIDE_RUNNER", profile_label_tr="Geniş Koşucu Çıkışı (TP1 ≥ 1R · %50 · koşucu ≥ 3R)")
    if ov == "NO_EARLY_BE":
        return replace(plan, be_trigger_r=0.0)
    if ov in PRECISION_EXITS:
        return PRECISION_EXITS[ov]
    return plan


def exit_override_sl_floor(override: Any, timeframe: str) -> float:
    """PRECISION_65_SCALP keeps the stop at >= 1.35 structural ATR on 1m / 5m / 10m (no micro stops)."""
    if str(override or "").upper() == "PRECISION_65_SCALP" and timeframe in PRECISION_SCALP_FLOOR_TFS:
        return PRECISION_SCALP_MIN_SL_ATR
    return 0.0


def frac_px(entry_frac: float) -> float:
    return min(max(float(entry_frac or 0.0), 0.0), 0.7)


def summarize_nova_signals(signals: Sequence[dict[str, Any]]) -> dict[str, Any]:
    done = [s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT")]
    open_cnt = sum(1 for s in signals if s.get("outcome") == "OPEN")
    aplus_done = [s for s in done if s.get("quality_grade") == "A+"]
    aplus_wins = sum(1 for s in aplus_done if float(s.get("realized_r", s.get("net_r", 0.0))) > 0)
    aplus_wr = round(100.0 * aplus_wins / len(aplus_done), 1) if aplus_done else 0.0

    if not done:
        return {
            "count": 0,
            "open_count": open_cnt,
            "buys": 0,
            "sells": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "net_r": 0.0,
            "expectancy_r": 0.0,
            "max_dd_r": 0.0,
            "tp1_hit_rate_pct": 0.0,
            "aplus_count": len(aplus_done),
            "aplus_win_rate_pct": aplus_wr,
        }
    rs = np.array([float(s.get("realized_r", s.get("net_r", 0.0))) for s in done], dtype=np.float64)
    wins = int((rs > 0).sum())
    losses = len(done) - wins
    buys = sum(1 for s in done if s.get("direction") == "BUY")
    sells = len(done) - buys
    gw = float(rs[rs > 0].sum())
    gl = float(-rs[rs < 0].sum())
    pf = round(gw / gl, 2) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    eq = np.cumsum(rs)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(np.maximum(0.0, peaks - eq))) if len(eq) else 0.0
    tp1_hits = sum(1 for s in done if s.get("tp1_hit"))
    return {
        "count": len(done),
        "open_count": open_cnt,
        "buys": buys,
        "sells": sells,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / len(done), 1),
        "profit_factor": pf,
        "net_r": round(float(rs.sum()), 2),
        "expectancy_r": round(float(rs.mean()), 3),
        "max_dd_r": round(max_dd, 2),
        "tp1_hit_rate_pct": round(100.0 * tp1_hits / len(done), 1),
        "aplus_count": len(aplus_done),
        "aplus_win_rate_pct": aplus_wr,
    }
