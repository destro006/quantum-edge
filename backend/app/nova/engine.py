"""
NOVA (`NOVA_OMEGA_V1`) Per-Pair & Per-Timeframe Specialist Council Engine (`15m · 30m · 1h · 4h`).

Routes every `(symbol, timeframe)` to its own dedicated, Walk-Forward + Out-of-Sample validated council
of non-collinear quantitative & ML specialists (including `MEGALODON`, `LORENTZIAN_KNN`, `ALPHATREND`,
`VUMANCHU_CIPHER`, and 24 open-source TradingView/Freqtrade engines in `nova_registry.json`):
  * Exact pair-timeframe match first (`pair_slots["XAUUSD|15m"]`, `pair_slots["BTC/USDT|1h"]`, etc.)
  * Asset-group timeframe match fallback (`slots["CRYPTO|15m"]`, `slots["GOLD_METALS|1h"]`, etc.)

Every evaluation is 100% causal (reads closed bars `0..i` only, NEVER forming `candles[-1]`),
bidirectional (`AL` + `SAT` active), and immune to intrabar hallucinations.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import time
from typing import Any, Optional, Sequence

import numpy as np

from app.nova.premier_engines import evaluate_premier_or_lab_family
from app.nova.simulator import (
    DEFAULT_NOVA_EXIT,
    NovaExitPlan,
    cost_rate_for_asset,
    simulate_nova_candidate_at,
    summarize_nova_signals,
)
from app.quant import engine_lab as E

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
}


def resolve_nova_timeframe(requested_tf: str) -> tuple[str, bool, Optional[str]]:
    tf = str(requested_tf or "1h").strip().lower()
    if tf in NOVA_SUPPORTED_TFS:
        return tf, False, None
    if tf in ("1m", "3m", "5m", "10m"):
        return (
            "15m",
            True,
            f"{tf} grafiğinde komisyon/spread gürültüsünü önlemek için doğrulanmış 15dk NOVA motoru yansıtılıyor",
        )
    if tf == "2h":
        return "4h", True, "2sa grafiğinde doğrulanmış 4sa NOVA makro swing motoru aktif"
    if tf in ("1d", "1w"):
        return "4h", True, "Günlük grafikte doğrulanmış 4sa NOVA makro swing motoru aktif"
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
    return {"version": "NOVA_OMEGA_V1", "slots": {}, "pair_slots": {}}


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
        by_ts[ts] = {"time": ts, "open": o, "high": h, "low": lo, "close": c, "volume": v}
    return [by_ts[k] for k in sorted(by_ts)]


def get_slot_config(symbol: str, asset_group: str, nova_tf: str) -> dict[str, Any]:
    """Resolves the dedicated per-pair timeframe council first, falling back cleanly to the asset-group council."""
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
    Evaluate the dedicated `(symbol, nova_tf)` specialist council causally across `closed_bars`.
    Every decision at index `i` uses ONLY `closed_bars[0..i]`.
    """
    asset_group = resolve_asset_group(symbol, asset_class)
    slot = get_slot_config(symbol, asset_group, nova_tf)
    specialists = slot.get("specialists") or []
    tf_sec = TF_SEC_MAP.get(nova_tf, 3600)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    cost_rate = cost_rate_for_asset(symbol, asset_class)
    skip_dead_hours = (asset_group != "CRYPTO") and (nova_tf in ("15m", "30m", "1h"))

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
                "adx14": 0.0,
                "rsi14": 50.0,
                "specialists_tr": "",
                "summary_tr": f"{tf_tr} motoru için en az {NOVA_WARMUP_BARS + 2} kapanmış mum gerekiyor ({n} mevcut).",
            },
        }

    x = E.indicators(closed_bars)
    t_arr, o, c, atr, adx, rsi14, e50, e200 = (
        x["t"],
        x["o"],
        x["c"],
        x["atr"],
        x["adx"],
        x["rsi14"],
        x["ema50"],
        x["ema200"],
    )

    spec_arrays: list[tuple[dict[str, Any], np.ndarray, float]] = []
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
        spec_arrays.append((sp, gated, sl_atr))

    signals: list[dict[str, Any]] = []
    busy_until_idx = -1
    last_veto_tr = ""

    for i in range(NOVA_WARMUP_BARS, n):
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

        buy_specs: list[tuple[dict[str, Any], float]] = []
        sell_specs: list[tuple[dict[str, Any], float]] = []
        for sp, s_arr, sl_atr in spec_arrays:
            v = int(s_arr[i])
            if v == 1:
                buy_specs.append((sp, sl_atr))
            elif v == -1:
                sell_specs.append((sp, sl_atr))

        if not buy_specs and not sell_specs:
            continue

        if buy_specs and sell_specs:
            if i == n - 1:
                last_veto_tr = "Uzman konseyinde yön ayrışması var — net kırılım teyidi bekleniyor"
            continue

        dir_int = 1 if buy_specs else -1
        firing = buy_specs if dir_int == 1 else sell_specs
        lead_sp, _ = firing[0]

        body_signed = float(c[i] - o[i])
        if dir_int == 1 and body_signed < -2.2 * atr_i:
            if i == n - 1:
                last_veto_tr = "Sert düşüş mumu içinde bıçak tutma engellendi — kapanış dengesi bekleniyor"
            continue
        if dir_int == -1 and body_signed > 2.2 * atr_i:
            if i == n - 1:
                last_veto_tr = "Dikey sıkıştırma mumu içinde erken satış engellendi"
            continue

        confirmed_fams: list[str] = []
        w_start = max(NOVA_WARMUP_BARS, i - 2)
        for sp, s_arr, _ in spec_arrays:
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

        sl_mult = float(np.mean([sl for _, sl in firing]))
        sim = simulate_nova_candidate_at(
            i,
            dir_int,
            sl_mult,
            x,
            timeframe=nova_tf,
            cost_rate=cost_rate,
            decimals=decimals,
            exit_plan=exit_plan,
            warmup_bars=NOVA_WARMUP_BARS,
        )
        if sim is None:
            if i == n - 1:
                last_veto_tr = "Komisyon/spread maliyeti TP1 hedefinin %14'ünü aştığı için dar marjlı kurulum elendi"
            continue

        if sim["exit_bar_idx"] is not None:
            busy_until_idx = int(sim["exit_bar_idx"])
        elif sim["outcome"] == "OPEN" and (i + 1 < n):
            busy_until_idx = n
        else:
            busy_until_idx = i

        fam_key = str(lead_sp["family"])
        r_pair = FAMILY_REASON_TR.get(fam_key, (f"{fam_key} yukarı kırılım onayı", f"{fam_key} aşağı kırılım onayı"))
        base_reason = r_pair[0] if dir_int == 1 else r_pair[1]
        adx_val = float(adx[i]) if math.isfinite(adx[i]) else 20.0
        score = min(98.0, round((90.0 if is_consensus else 82.0) + min(7.0, max(0.0, (adx_val - 18.0) * 0.25)), 1))

        dir_tr = "AL" if dir_int == 1 else "SAT"
        conf_badge = f"★ Çift Uzman Teyitli ({' + '.join(confirmed_fams[:2])})" if is_consensus else f"Uzman: {confirmed_fams[0]}"
        trend_align_tr = "EMA200 Boğa Rejimi" if float(c[i]) >= float(e200[i]) else "EMA200 Ayı Rejimi"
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
                "tp1_r": exit_plan.tp1_r,
                "tp2_r": exit_plan.tp2_r,
                "cost_r": sim["cost_r"],
                "score": score,
                "specialist": fam_key,
                "specialist_label_tr": str(lead_sp.get("name_tr") or fam_key),
                "confirmed_specialists": confirmed_fams,
                "is_consensus": is_consensus,
                "tp1_hit": bool(sim["tp1_hit"]),
                "outcome": oc,
                "outcome_label_tr": oc_tr,
                "realized_r": round(nr, 3),
                "exit_reason": sim["exit_reason"],
                "resolved_ts": (int(sim["exit_ts"]) + tf_sec) if sim["exit_ts"] is not None else None,
                "reason_tr": (
                    f"✦ NOVA {tf_tr} {dir_tr} · {conf_badge} · {base_reason} · {trend_align_tr} "
                    f"(ADX {adx_val:.0f}, Maliyet/TP1 %{sim['fee_tp1_pct']:.1f})"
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

    spec_names_tr = ", ".join(str(s.get("name_tr") or s["family"]) for s in specialists)
    open_sig = next((s for s in reversed(signals) if s["outcome"] == "OPEN"), None)
    if open_sig is not None:
        badge_tr = f"🟢 Aktif {tf_tr} Kurulum ({'AL' if open_sig['direction'] == 'BUY' else 'SAT'})"
        summary_tr = (
            f"Aktif {open_sig['specialist_label_tr']} {'AL' if open_sig['direction'] == 'BUY' else 'SAT'} pozisyonu "
            f"(Giriş {open_sig['entry_price']}, Stop {open_sig['sl_price']}, TP1 {open_sig['tp1_price']})"
        )
    elif last_veto_tr:
        badge_tr = "🛡️ Koruma Filtresi"
        summary_tr = last_veto_tr
    else:
        badge_tr = f"🎯 {tf_tr} Konseyi Tarıyor"
        summary_tr = f"{symbol} {tf_tr} uzmanları ({spec_names_tr}) kapanmış mum onayı bekliyor · Trend: {trend_tr}"

    return {
        "asset_group": asset_group,
        "timeframe": nova_tf,
        "council_title_tr": slot.get("council_title_tr", f"{symbol} · {tf_tr} Uzman Konseyi"),
        "specialists_meta": specialists,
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
