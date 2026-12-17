"""
NOVA V2 (`NOVA_OMEGA_V2`) Per-Pair & Per-Timeframe Specialist Council Engine (`15m · 30m · 1h · 4h`).

Integrates all 5 quantitative accuracy layers with 100% closed-bar causality (zero lookahead):
  1. Causal Higher-Timeframe (HTF) Structure & Impulse Alignment (`15m -> 1h`, `30m -> 4h`, `1h -> 4h`).
  2. Crypto Taker CVD Orderflow & Funding/OI Crowd-Trap Veto (`crypto_orderflow.py`).
  3. Gold/FX London-NY Killzone Session Liquidity Filter & Live Macro News Shield (`news_risk.py`).
  4. `A+` / `A` Council Confluence Grading & Regime-Adaptive TP1/TP2/Trail Exit Routing.
  5. Bayesian Rolling Self-Adaptive Specialist Weighting from Live Closed Outcomes (`adaptive_weights.py`).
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
from app.nova.premier_engines import evaluate_premier_or_lab_family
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

FAMILY_REASON_TR: dict[str, tuple[str, str]] = {
    "MEGALODON": (
        "Megalodon çoklu-aralık Fibonacci kompozit endeksi yukarı rejim kırılımı",
        "Megalodon çoklu-aralık Fibonacci kompozit endeksi aşağı rejim kırılımı",
    ),
    "LORENTZIAN_KNN": (
        "Lorentzian ML (K-NN) 5-boyutlu en yakın komşu sınıflandırıcı + Nadaraya-Watson çekirdek AL onayı",
        "Lorentzian ML (K-NN) 5-boyutlu en yakın komşu sınıflandırıcı + Nadaraya-Watson çekirdek SAT onayı",
    ),
    "ALPHATREND": (
        "AlphaTrend ATR-RSI dinamik kademeli destek yukarı geçişi",
        "AlphaTrend ATR-RSI dinamik kademeli direnç aşağı geçişi",
    ),
    "VUMANCHU_CIPHER": (
        "VuManChu Market Cipher WaveTrend + pozitif para akışı (MFI) dip dönüşü",
        "VuManChu Market Cipher WaveTrend + negatif para akışı (MFI) tepe reddi",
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


def resolve_nova_timeframe(requested_tf: str) -> tuple[str, bool, Optional[str]]:
    tf = str(requested_tf or "1h").strip().lower()
    if tf in NOVA_SUPPORTED_TFS:
        return tf, False, None
    if tf in ("1m", "3m", "5m", "10m"):
        return (
            "15m",
            True,
            f"{tf} grafiğinde komisyon/spread gürültüsünü önlemek için doğrulanmış 15dk NOVA V2 motoru yansıtılıyor",
        )
    if tf == "2h":
        return "4h", True, "2sa grafiğinde doğrulanmış 4sa NOVA V2 makro swing motoru aktif"
    if tf in ("1d", "1w"):
        return "4h", True, "Günlük grafikte doğrulanmış 4sa NOVA V2 makro swing motoru aktif"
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
    return {"version": "NOVA_OMEGA_V2", "slots": {}, "pair_slots": {}}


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
    if pair_key in pair_slots and (pair_slots[pair_key].get("specialists") or []):
        return pair_slots[pair_key]

    slots = reg.get("slots") or {}
    group_key = f"{asset_group}|{nova_tf}"
    if group_key in slots and (slots[group_key].get("specialists") or []):
        return slots[group_key]

    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    return {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": f"{symbol} · {tf_tr} Uzman Konseyi",
        "specialists": [
            {"family": "MEGALODON", "name_tr": "Megalodon Çoklu-Aralık", "params": {"mode": "thrust", "flt": "ema200"}, "ema200_gate": False, "sl_atr": 1.9},
            {"family": "LORENTZIAN_KNN", "name_tr": "Lorentzian ML (K-NN)", "params": {"k": 8, "vote": 4, "flt": "ema200"}, "ema200_gate": False, "sl_atr": 1.8},
            {"family": "ALPHATREND", "name_tr": "AlphaTrend (ATR-RSI)", "params": {"per": 14, "mult": 1.6, "flt": "ema200"}, "ema200_gate": False, "sl_atr": 1.9},
        ],
        "evidence": {},
    }


def _resample_completed_htf_bars(
    closed_bars: Sequence[dict[str, Any]],
    ltf_sec: int,
    htf_sec: int,
) -> list[dict[str, Any]]:
    """
    Aggregates `closed_bars` into strictly completed `htf_sec` buckets.
    Any partial trailing bucket whose `bucket_ts + htf_sec > last_bar_close_ts` is excluded,
    guaranteeing 100% bit-identical causality under future bar mutations.
    """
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
    Computes `(htf_bias_arr, htf_adx_arr, parent_tf_label_tr)` for every LTF bar `i` using ONLY
    HTF bars whose close timestamp `htf_ts + htf_sec <= t_arr[i] + tf_sec`.
    `htf_bias` values: `+2` (Strong Bull Impulse), `+1` (Bull Bias), `0` (Neutral/Warmup), `-1` (Bear Bias), `-2` (Strong Bear Impulse).
    """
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
        # If resampling locally from short slices (e.g. 30m with 370 bars), use 4x bucket if 8x has < 60 bars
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
    """Non-blocking live macro news & shockwave risk check (`news_risk.py`). Never blocks if feeds are offline."""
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
    Evaluate the dedicated `(symbol, nova_tf)` V2 specialist council causally across `closed_bars`.
    Every decision at index `i` uses ONLY `closed_bars[0..i]` and `htf_closed_bars` closed at `<= bar_close_ts`.
    """
    asset_group = resolve_asset_group(symbol, asset_class)
    slot = get_slot_config(symbol, asset_group, nova_tf)
    specialists = slot.get("specialists") or []
    tf_sec = TF_SEC_MAP.get(nova_tf, 3600)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    cost_rate = cost_rate_for_asset(symbol, asset_class)

    n = len(closed_bars)
    if n < NOVA_WARMUP_BARS + 2 or not specialists:
        return {
            "asset_group": asset_group,
            "timeframe": nova_tf,
            "council_title_tr": slot.get("council_title_tr", f"{tf_tr} Konseyi"),
            "specialists_meta": specialists,
            "slot_evidence": slot.get("evidence") or {},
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

    # 1. Causal Higher-Timeframe (HTF) Bias & Structure Array
    htf_bias_arr, htf_adx_arr, parent_tf_tr = build_causal_htf_bias_array(bars_list, nova_tf, htf_closed_bars)

    # 2. Causal Crypto Orderflow (Taker CVD + Optional Stored Funding/OI) OR Gold/FX Killzone Liquidity
    cvd_z_arr = np.zeros(n, dtype=np.float64)
    cvd_div_arr = np.zeros(n, dtype=np.float64)
    exact_cvd_mask = np.zeros(n, dtype=bool)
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
        exact_cvd_mask = cvd_pack["exact_taker_mask"]
        if use_stored_derivatives:
            try:
                oi_arr, fz_arr = derivatives_store.load_series_for_timestamps_sync(symbol, t_arr)
                oi_delta_arr = oi_arr
                # Convert z-score proxy back to funding_rate_pct (`fz = (f - 0.010)/0.010` -> `f = fz * 0.010 + 0.010`)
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

    # 3. Specialist Arrays + Adaptive Bayesian Weights
    spec_arrays: list[tuple[dict[str, Any], np.ndarray, float, float, str]] = []
    enriched_specialists_meta: list[dict[str, Any]] = []
    for sp in specialists:
        fam = str(sp["family"])
        prm = sp.get("params") or {}
        sig_arr, default_sl = evaluate_premier_or_lab_family(x, fam, (-1, 1), prm)
        sl_atr = float(sp.get("sl_atr") or default_sl or 1.8)
        gated = np.copy(sig_arr)
        if sp.get("ema200_gate"):
            bull_ok = (c > e200) & (e50 >= e200 * 0.998)
            bear_ok = (c < e200) & (e50 <= e200 * 1.002)
            gated = np.where((gated == 1) & ~bull_ok, 0, gated)
            gated = np.where((gated == -1) & ~bear_ok, 0, gated)
        ad_w, ad_status_tr = resolve_specialist_weight(adaptive_weights_pack, symbol, nova_tf, fam)
        spec_arrays.append((sp, gated, sl_atr, ad_w, ad_status_tr))
        enriched_specialists_meta.append(
            {
                **sp,
                "adaptive_weight": ad_w,
                "adaptive_status_tr": ad_status_tr,
            }
        )

    signals: list[dict[str, Any]] = []
    busy_until_idx = -1
    last_veto_tr = ""
    news_shield_tr = "Temiz (Aktif Makro Şok Yok)"

    for i in range(NOVA_WARMUP_BARS, n):
        if i <= busy_until_idx:
            continue
        atr_i = float(atr[i])
        if not (math.isfinite(atr_i) and atr_i > 0):
            continue

        bar_ts = int(t_arr[i])
        adx_val = float(adx[i]) if math.isfinite(adx[i]) else 20.0
        rsi_val = float(rsi14[i]) if math.isfinite(rsi14[i]) else 50.0

        # Collect firing specialists on bar `i`
        buy_specs: list[tuple[dict[str, Any], float, float, str]] = []
        sell_specs: list[tuple[dict[str, Any], float, float, str]] = []
        for sp, s_arr, sl_atr, ad_w, ad_st in spec_arrays:
            v = int(s_arr[i])
            if v == 1:
                buy_specs.append((sp, sl_atr, ad_w, ad_st))
            elif v == -1:
                sell_specs.append((sp, sl_atr, ad_w, ad_st))

        if not buy_specs and not sell_specs:
            continue

        if buy_specs and sell_specs:
            if i == n - 1:
                last_veto_tr = "Uzman konseyinde yön ayrışması var — net kırılım teyidi bekleniyor"
            continue

        dir_int = 1 if buy_specs else -1
        firing = sorted(
            buy_specs if dir_int == 1 else sell_specs,
            key=lambda item: -item[2],
        )
        lead_sp, _, lead_weight, lead_w_status = firing[0]
        fam_key = str(lead_sp["family"])
        is_mean_rev = fam_key in MEAN_REV_FAMILIES

        # Check 3-bar causal council confirmation & anti-whipsaw
        confirmed_fams: list[str] = []
        w_start = max(NOVA_WARMUP_BARS, i - 2)
        for sp, s_arr, _, _, _ in spec_arrays:
            if np.any(s_arr[w_start : i + 1] == dir_int):
                confirmed_fams.append(str(sp.get("name_tr") or sp["family"]))
            elif np.any(s_arr[w_start : i + 1] == -dir_int):
                confirmed_fams = []
                break

        if not confirmed_fams:
            if i == n - 1:
                last_veto_tr = "Son 2 mumda zıt yönlü konsey sinyali tespit edildi — testere filtresi devrede"
            continue

        is_consensus = len(confirmed_fams) >= 2
        if consensus_only and not is_consensus:
            if i == n - 1:
                last_veto_tr = "Çift uzman onayı modu açık — ikinci uzman teyidi bekleniyor"
            continue

        # Anti-knife / vertical-blowoff candle guard
        body_signed = float(c[i] - o[i])
        if dir_int == 1 and body_signed < -2.2 * atr_i:
            if i == n - 1:
                last_veto_tr = "Sert düşüş mumu içinde bıçak tutma engellendi — kapanış dengesi bekleniyor"
            continue
        if dir_int == -1 and body_signed > 2.2 * atr_i:
            if i == n - 1:
                last_veto_tr = "Dikey sıkıştırma mumu içinde erken satış engellendi"
            continue

        # PILLAR 3: Gold / Metals / Forex Session Liquidity & Killzone Filter
        flow_aligned = False
        flow_tag_tr = ""
        if asset_group != "CRYPTO":
            hr = (bar_ts // 3600) % 24
            kz = int(killzone_arr[i])
            j_bull = float(judas_bull_arr[i])
            j_bear = float(judas_bear_arr[i])
            atr_base = float(np.mean(atr[max(0, i - 39) : i + 1]))
            atr_ratio = atr_i / max(atr_base, 1e-9)

            if session_news_shield_enabled and nova_tf in ("15m", "30m", "1h"):
                if hr >= 21 or hr < 5:
                    if i == n - 1:
                        last_veto_tr = "Gece / erken Asya sığ likidite penceresi (21:00–05:00 UTC spread koruması)"
                    continue
                if (5 <= hr < 7 or 18 <= hr < 21) and not is_consensus:
                    if atr_ratio < 0.84 and adx_val < 21.0:
                        if i == n - 1:
                            last_veto_tr = "Seans geçişinde düşük volatilite yatayı tespit edildi — Londra/NY hacmi bekleniyor"
                        continue

            if kz == 1:
                flow_aligned = True
                flow_tag_tr = "Londra Killzone Likiditesi"
            elif kz == 2:
                flow_aligned = True
                flow_tag_tr = "New York Killzone Likiditesi"
            elif 7 <= hr < 17:
                flow_aligned = True
                flow_tag_tr = "Aktif Kurumsal Seans"

            if (dir_int == 1 and j_bull >= 0.8) or (dir_int == -1 and j_bear >= 0.8):
                flow_aligned = True
                flow_tag_tr = "Asya Likidite Süpürmesi (Judas Onayı)"

        # PILLAR 2: Crypto Taker CVD Orderflow & Funding/OI Crowd-Trap Veto
        else:
            cvd_z = float(cvd_z_arr[i])
            cvd_div = float(cvd_div_arr[i])
            if orderflow_filter_enabled and not is_consensus and nova_tf in ("15m", "30m", "1h"):
                if not is_mean_rev:
                    if dir_int == 1 and (cvd_z < -1.05 or cvd_div <= -0.75):
                        if i == n - 1:
                            last_veto_tr = f"Kırılım mumunda Taker satıcı baskısı (CVD z={cvd_z:+.2f}) — sahte kırılım elendi"
                        continue
                    if dir_int == -1 and (cvd_z > 1.05 or cvd_div >= 0.75):
                        if i == n - 1:
                            last_veto_tr = f"Düşüş mumunda Taker alıcı emilimi (CVD z={cvd_z:+.2f}) — ayı tuzağı elendi"
                        continue
                else:
                    if dir_int == 1 and cvd_z < -1.95 and cvd_div < -0.45:
                        if i == n - 1:
                            last_veto_tr = f"Ağır Taker satış seli sürüyor (CVD z={cvd_z:+.2f}) — dip emilimi bekleniyor"
                        continue
                    if dir_int == -1 and cvd_z > 1.95 and cvd_div > 0.45:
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

            if dir_int == 1 and (cvd_z >= 0.25 or cvd_div >= 0.35):
                flow_aligned = True
                flow_tag_tr = f"Taker CVD Alıcı Onayı (z={cvd_z:+.1f})"
            elif dir_int == -1 and (cvd_z <= -0.25 or cvd_div <= -0.35):
                flow_aligned = True
                flow_tag_tr = f"Taker CVD Satıcı Onayı (z={cvd_z:+.1f})"

        # PILLAR 1: Causal Higher-Timeframe (HTF) Counter-Impulse Veto
        h_bias = int(htf_bias_arr[i])
        htf_aligned = (dir_int == 1 and h_bias >= 1) or (dir_int == -1 and h_bias <= -1)
        if htf_filter_enabled and nova_tf in ("15m", "30m", "1h") and not is_consensus:
            if nova_tf in ("15m", "30m"):
                if h_bias == 2 and dir_int == -1 and not (is_mean_rev and rsi_val >= 69.0):
                    if i == n - 1:
                        last_veto_tr = f"Üst periyot ({parent_tf_tr}) güçlü boğa trendinde — tekil ters yönlü SAT sinyali elendi"
                    continue
                if h_bias == -2 and dir_int == 1 and not (is_mean_rev and rsi_val <= 31.0):
                    if i == n - 1:
                        last_veto_tr = f"Üst periyot ({parent_tf_tr}) güçlü ayı trendinde — tekil ters yönlü AL sinyali elendi"
                    continue
            elif nova_tf == "1h" and not is_mean_rev:
                if h_bias == 2 and float(htf_adx_arr[i]) >= 26.0 and dir_int == -1:
                    if i == n - 1:
                        last_veto_tr = "4sa makro trend güçlü yükselişte — 1sa tekil ters kırılım SAT sinyali elendi"
                    continue
                if h_bias == -2 and float(htf_adx_arr[i]) >= 26.0 and dir_int == 1:
                    if i == n - 1:
                        last_veto_tr = "4sa makro trend güçlü düşüşte — 1sa tekil ters kırılım AL sinyali elendi"
                    continue

        # PILLAR 5: Self-Adaptive Cold-Specialist Demotion Guard
        if lead_weight <= 0.82 and not is_consensus and not (htf_aligned and flow_aligned):
            if i == n - 1:
                last_veto_tr = (
                    f"{lead_sp.get('name_tr') or fam_key} soğuma korumasında ({lead_weight:.2f}x) — "
                    f"ikinci uzman veya tam üst periyot + hacim teyidi bekleniyor"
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

        # PILLAR 4: Confluence Quality Tier (`A+` vs `A`) & Regime-Adaptive Exit Plan
        extreme_mr_ok = is_mean_rev and ((dir_int == 1 and rsi_val <= 32.0) or (dir_int == -1 and rsi_val >= 68.0))
        is_aplus = bool(
            is_consensus
            or (htf_aligned and flow_aligned and adx_val >= 20.0 and lead_weight >= 0.98)
            or (extreme_mr_ok and flow_aligned and (h_bias * dir_int >= 0))
        )
        quality_grade = "A+" if is_aplus else "A"

        if aplus_only and quality_grade != "A+":
            if i == n - 1:
                last_veto_tr = "Yalnız A+ Konfluans filtresi açık — çoklu uzman veya HTF + Emir Akışı tam uyumu bekleniyor"
            continue

        chosen_exit = select_nova_exit_plan(
            fam_key,
            quality_grade=quality_grade,
            dynamic_enabled=dynamic_exit_enabled,
            fallback_plan=exit_plan,
        )

        sl_mult = float(np.mean([sl for _, sl, _, _ in firing]))
        sim = simulate_nova_candidate_at(
            i,
            dir_int,
            sl_mult,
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

        if sim["exit_bar_idx"] is not None:
            busy_until_idx = int(sim["exit_bar_idx"])
        elif sim["outcome"] == "OPEN" and (i + 1 < n):
            busy_until_idx = n
        else:
            busy_until_idx = i

        r_pair = FAMILY_REASON_TR.get(fam_key, (f"{fam_key} yukarı kırılım onayı", f"{fam_key} aşağı kırılım onayı"))
        base_reason = r_pair[0] if dir_int == 1 else r_pair[1]

        raw_score = (
            (91.0 if is_consensus else (87.5 if is_aplus else 81.5))
            + (2.2 if htf_aligned else 0.0)
            + (2.0 if flow_aligned else 0.0)
            + min(4.5, max(0.0, (adx_val - 18.0) * 0.20))
            + (lead_weight - 1.0) * 8.0
        )
        score = round(min(99.0, max(72.0, raw_score)), 1)

        dir_tr = "AL" if dir_int == 1 else "SAT"
        conf_badge = (
            f"★ Çift Uzman ({' + '.join(confirmed_fams[:2])})"
            if is_consensus
            else f"Uzman: {confirmed_fams[0]}"
        )
        htf_note = f"{parent_tf_tr} Trend Uyumlu" if htf_aligned else ("EMA200 Boğa" if float(c[i]) >= float(e200[i]) else "EMA200 Ayı")
        extra_tags = [htf_note]
        if flow_tag_tr:
            extra_tags.append(flow_tag_tr)
        if lead_weight >= 1.10:
            extra_tags.append(f"{lead_w_status} ({lead_weight:.2f}x)")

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
                "id": f"nova-{symbol}-{nova_tf}-{bar_ts}",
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
                "adaptive_weight": lead_weight,
                "tp1_hit": bool(sim["tp1_hit"]),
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

    last_i = n - 1
    c_last = float(c[last_i])
    e50_last = float(e50[last_i])
    e200_last = float(e200[last_i])
    adx_last = float(adx[last_i]) if math.isfinite(adx[last_i]) else 0.0
    rsi_last = float(rsi14[last_i]) if math.isfinite(rsi14[last_i]) else 50.0

    if c_last > e200_last and e50_last >= e200_last:
        trend_tr = "Güçlü Yükseliş (EMA50 > EMA200)"
    elif c_last < e200_last and e50_last <= e200_last:
        trend_tr = "Güçlü Düşüş (EMA50 < EMA200)"
    elif c_last >= e200_last:
        trend_tr = "Dengelenme / Boğa Eğilimli"
    else:
        trend_tr = "Dengelenme / Ayı Eğilimli"

    hb_last = int(htf_bias_arr[last_i])
    htf_map_tr = {
        2: f"{parent_tf_tr} Güçlü Boğa İvmesi",
        1: f"{parent_tf_tr} Boğa Eğilimli",
        0: f"{parent_tf_tr} Nötr / Dengede",
        -1: f"{parent_tf_tr} Ayı Eğilimli",
        -2: f"{parent_tf_tr} Güçlü Ayı İvmesi",
    }
    htf_trend_tr = htf_map_tr.get(hb_last, f"{parent_tf_tr} Dengede")

    if asset_group == "CRYPTO":
        cz_last = float(cvd_z_arr[last_i])
        src_lbl = "Gerçek Taker CVD" if bool(exact_cvd_mask[last_i]) else "Mum Hacim Deltası"
        if cz_last >= 0.35:
            flow_summary_tr = f"{src_lbl}: Alıcı Baskısı (z={cz_last:+.2f})"
        elif cz_last <= -0.35:
            flow_summary_tr = f"{src_lbl}: Satıcı Baskısı (z={cz_last:+.2f})"
        else:
            flow_summary_tr = f"{src_lbl}: Dengeli Akış (z={cz_last:+.2f})"
    else:
        hr_last = (int(t_arr[last_i]) // 3600) % 24
        kz_last = int(killzone_arr[last_i])
        if kz_last == 1:
            flow_summary_tr = "Londra Killzone (Yüksek Kurumsal Likidite)"
        elif kz_last == 2:
            flow_summary_tr = "New York Killzone (Yüksek Kurumsal Likidite)"
        elif 7 <= hr_last < 17:
            flow_summary_tr = "Aktif Gündüz Seansı"
        elif hr_last >= 21 or hr_last < 5:
            flow_summary_tr = "Gece Sığ Seans Koruması (21:00–05:00 UTC)"
        else:
            flow_summary_tr = "Seans Geçiş Penceresi"

    spec_names_tr = ", ".join(str(s.get("name_tr") or s["family"]) for s in specialists)
    open_sig = next((s for s in reversed(signals) if s["outcome"] == "OPEN"), None)
    if open_sig is not None:
        badge_tr = f"🟢 Aktif {tf_tr} {open_sig['quality_grade']} ({'AL' if open_sig['direction'] == 'BUY' else 'SAT'})"
        summary_tr = (
            f"Aktif {open_sig['quality_grade']} {open_sig['specialist_label_tr']} "
            f"{'AL' if open_sig['direction'] == 'BUY' else 'SAT'} kurulumu "
            f"(Giriş {open_sig['entry_price']}, Stop {open_sig['sl_price']}, TP1 {open_sig['tp1_price']})"
        )
    elif last_veto_tr:
        badge_tr = "🛡️ V2 Koruma Kalkanı"
        summary_tr = last_veto_tr
    else:
        badge_tr = f"🎯 {tf_tr} V2 Konseyi Tarıyor"
        summary_tr = f"{symbol} {tf_tr} uzmanları ({spec_names_tr}) kapanmış mum onayı bekliyor · Üst Trend: {htf_trend_tr}"

    return {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": slot.get("council_title_tr", f"{symbol} · {tf_tr} Uzman Konseyi"),
        "specialists_meta": enriched_specialists_meta,
        "slot_evidence": slot.get("evidence") or {},
        "exit_describe_tr": describe_v2_exit_matrix_tr(),
        "signals": signals,
        "stats_all": summarize_nova_signals(signals),
        "xray": {
            "bar_ts": int(t_arr[last_i]),
            "status_code": "ACTIVE_OPEN" if open_sig else "SCANNING",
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
