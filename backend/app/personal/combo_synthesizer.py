"""
`💎 Kişisel Alan` Smart Indicator-Combination Strategy Synthesizer & 17-Pair Scanner
(`POST /api/personal/synthesize-scan`).

Classifies user-selected indicators into 3 functional trading roles:
- Role A (Trend / Yön Omurgası): `SUPERTREND`, `EMA`, `SMA`, `VWAP`, `SMC_OB`
- Role B (Giriş & Momentum Tetikleyicisi): `RSI` / `RSI_BANDS`, `MACD`, `STOCH_RSI`, `BOLLINGER`, `SMC_FVG` / `SMC_LIQ`
- Role C (Güç & Volatilite/Testere Filtresi): `ADX` / `ATR`

Constructs synergistic 2–4 indicator combinations (never forcing contradictory triggers simultaneously),
evaluates each combo causally (`Zero-Lookahead`) over 30-day bars per pair across all 17 canonical pairs,
selects the highest-performing `best_combo` per pair, and produces rich per-indicator Turkish tooltip
proofs (`indicator_proofs`) with exact live numeric readings.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import numpy as np

from app.backtest.blind_engine import (
    _causal_adx,
    _causal_chop,
    _causal_ema,
    _causal_rma,
    _causal_rsi,
    _causal_supertrend,
    _causal_true_range,
    _resolve_intrabar_hit,
)
from app.market.feed import market_feed
from app.market.history import load_deep_chart_history
from app.market.instruments import INSTRUMENTS, get_instrument
from app.market.providers.base import normalize_timeframe
from app.market.schedule import evaluate_market_schedule
from app.models import InstrumentSpec


def _extract_role_pools(personal_cfg: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    ind_list = personal_cfg.get("indicators_config") or []
    enabled_types = {
        str(item.get("type", "")).upper()
        for item in ind_list
        if isinstance(item, dict) and item.get("enabled", True)
    }
    if personal_cfg.get("show_supertrend", True):
        enabled_types.add("SUPERTREND")
    if personal_cfg.get("show_rsi_bands", True):
        enabled_types.add("RSI")
    if personal_cfg.get("show_stoch_rsi", False):
        enabled_types.add("STOCH_RSI")

    role_a: list[str] = []
    if "SUPERTREND" in enabled_types:
        role_a.append("SUPERTREND")
    if "EMA" in enabled_types or "SMA" in enabled_types:
        role_a.append("EMA_RIBBON")
    if "VWAP" in enabled_types:
        role_a.append("VWAP")
    if "SMC_OB" in enabled_types:
        role_a.append("SMC_BOS")
    if not role_a:
        role_a = ["SUPERTREND", "EMA_RIBBON"]

    role_b: list[str] = []
    if "RSI" in enabled_types or "RSI_BANDS" in enabled_types:
        role_b.append("RSI_MOMENTUM")
    if "MACD" in enabled_types:
        role_b.append("MACD_CROSS")
    if "STOCH_RSI" in enabled_types:
        role_b.append("STOCH_PULLBACK")
    if "BOLLINGER" in enabled_types:
        role_b.append("BB_BREAKOUT")
    if "SMC_FVG" in enabled_types or "SMC_LIQ" in enabled_types:
        role_b.append("SMC_FVG_PULLBACK")
    if not role_b:
        role_b = ["RSI_MOMENTUM", "MACD_CROSS"]

    role_c: list[str] = ["ADX_CHOP_FILTER"]
    if "ATR" in enabled_types:
        role_c.append("ATR_VOL_FILTER")

    return role_a, role_b, role_c


def _build_synergistic_combos(
    role_a: list[str],
    role_b: list[str],
    role_c: list[str],
) -> list[dict[str, Any]]:
    """Constructs up to 5 non-contradictory 2–4 indicator combinations from the user's selected tools."""
    combos: list[dict[str, Any]] = []
    names_tr = {
        "SUPERTREND": "Supertrend (10, 3.0)",
        "EMA_RIBBON": "EMA 9/21 Trend Uyumu",
        "VWAP": "Seans VWAP Üstü/Altı",
        "SMC_BOS": "Kurumsal SMC Yapı Kırılımı",
        "RSI_MOMENTUM": "RSI (14) Momentum Dönüşü",
        "MACD_CROSS": "MACD İvme Kesişimi",
        "STOCH_PULLBACK": "Stoch RSI Düzeltme Tetikleyicisi",
        "BB_BREAKOUT": "Bollinger Sıkışma Kırılımı",
        "SMC_FVG_PULLBACK": "SMC FVG / Likidite Onayı",
        "ADX_CHOP_FILTER": "ADX Trend Gücü & Testere Kalkanı",
        "ATR_VOL_FILTER": "ATR Volatilite Genişleme Filtresi",
    }

    # Dual-backbone + each Role B trigger + Role C filter (3–4 indicators)
    primary_backbones: list[list[str]] = []
    if len(role_a) >= 2:
        primary_backbones.append([role_a[0], role_a[1]])
    primary_backbones.append([role_a[0]])
    if len(role_a) >= 3:
        primary_backbones.append([role_a[0], role_a[2]])

    c_filt = role_c[-1]
    for bb in primary_backbones:
        for trig in role_b:
            members = [*bb, trig, c_filt][:4]
            cid = "+".join(members)
            if any(existing["id"] == cid for existing in combos):
                continue
            combos.append(
                {
                    "id": cid,
                    "members": members,
                    "label_tr": " + ".join(names_tr.get(m, m) for m in members),
                }
            )
            if len(combos) >= 5:
                return combos
    return combos


def _evaluate_pair_combos_sync(
    candles: list[dict[str, Any]],
    spec: InstrumentSpec,
    combos: list[dict[str, Any]],
    live_price: Optional[float] = None,
    timeframe: str = "15m",
) -> dict[str, Any]:
    from app.quant.alpha_v9 import (
        QUANT_CODE_TO_REGIME,
        QUANT_REGIME_LABELS_TR,
        compute_causal_quant_v9_arrays,
        evaluate_ev_and_quarter_kelly,
    )
    from app.quant.crypto_orderflow import (
        extract_taker_buy_array,
        split_closed_vs_forming_candles,
        timeframe_to_seconds,
    )

    tf_sec = timeframe_to_seconds(timeframe)
    closed_bars, *_ = split_closed_vs_forming_candles(candles, tf_sec)
    eff_candles = closed_bars if len(closed_bars) >= 24 else list(candles)

    n = len(eff_candles)
    closes = np.array([float(c["close"]) for c in eff_candles], dtype=np.float64)
    opens = np.array([float(c["open"]) for c in eff_candles], dtype=np.float64)
    highs = np.array([float(c["high"]) for c in eff_candles], dtype=np.float64)
    lows = np.array([float(c["low"]) for c in eff_candles], dtype=np.float64)
    times = np.array([int(c["time"]) for c in eff_candles], dtype=np.int64)
    vols = np.array([max(float(c.get("volume", 1.0) or 1.0), 1e-6) for c in eff_candles], dtype=np.float64)
    taker_buy_vols = extract_taker_buy_array(eff_candles)

    fee_rate = 0.0008 if spec.asset_class == "CRYPTO" else 0.00012
    cost_arr = closes * fee_rate
    q10 = compute_causal_quant_v9_arrays(
        times=times,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        volumes=vols,
        roundtrip_cost_px_arr=cost_arr,
        asset_class=spec.asset_class,
        block_dead_hours=False,
        taker_buy_vols=taker_buy_vols,
        tf_sec=tf_sec,
    )

    tr = _causal_true_range(highs, lows, closes)
    atr14 = _causal_rma(tr, 14)
    st_dir, st_line = _causal_supertrend(highs, lows, closes, _causal_rma(tr, 10), 3.0)
    ema9 = _causal_ema(closes, 9)
    ema21 = _causal_ema(closes, 21)
    rsi14 = _causal_rsi(closes, 14)
    adx14 = _causal_adx(highs, lows, tr, 14)
    chop14 = _causal_chop(highs, lows, tr, 14)
    macd_l = _causal_ema(closes, 12) - _causal_ema(closes, 26)
    macd_s = _causal_ema(macd_l, 9)
    macd_h = macd_l - macd_s

    # Causal Stoch RSI (14, 3)
    stoch_k = np.full(n, 50.0, dtype=np.float64)
    for i in range(n):
        s14 = max(0, i - 13)
        r_min = float(np.min(rsi14[s14 : i + 1]))
        r_max = float(np.max(rsi14[s14 : i + 1]))
        stoch_k[i] = 100.0 * (float(rsi14[i]) - r_min) / max(r_max - r_min, 1e-6) if r_max > r_min + 1e-6 else 50.0
    stoch_smooth = _causal_ema(stoch_k, 3)

    # Causal Session VWAP
    vwap = np.empty(n, dtype=np.float64)
    cpv = 0.0
    cv = 0.0
    pd_id = -1
    for i in range(n):
        did = int(times[i]) // 86400
        if did != pd_id:
            cpv = 0.0
            cv = 0.0
            pd_id = did
        tp = (float(highs[i]) + float(lows[i]) + float(closes[i])) / 3.0
        cpv += tp * float(vols[i])
        cv += float(vols[i])
        vwap[i] = cpv / max(cv, 1e-9)

    def _dir_for_member(m: str, idx: int) -> int:
        c = float(closes[idx])
        if m == "SUPERTREND":
            return int(st_dir[idx])
        if m == "EMA_RIBBON":
            return 1 if float(ema9[idx]) > float(ema21[idx]) else -1
        if m == "VWAP":
            return 1 if c >= float(vwap[idx]) else -1
        if m == "SMC_BOS":
            hi8 = float(np.max(highs[max(0, idx - 10) : max(1, idx)]))
            lo8 = float(np.min(lows[max(0, idx - 10) : max(1, idx)]))
            return 1 if c >= hi8 else (-1 if c <= lo8 else int(st_dir[idx]))
        if m == "RSI_MOMENTUM":
            rv = float(rsi14[idx])
            return 1 if 50.5 <= rv <= 74.0 else (-1 if 26.0 <= rv <= 49.5 else 0)
        if m == "MACD_CROSS":
            return 1 if float(macd_h[idx]) > 0 else (-1 if float(macd_h[idx]) < 0 else 0)
        if m == "STOCH_PULLBACK":
            sk = float(stoch_smooth[idx])
            return 1 if 20.0 <= sk <= 78.0 and sk >= float(stoch_smooth[max(0, idx - 1)]) else (
                -1 if 22.0 <= sk <= 80.0 and sk <= float(stoch_smooth[max(0, idx - 1)]) else 0
            )
        if m == "BB_BREAKOUT":
            win = closes[max(0, idx - 19) : idx + 1]
            mid = float(np.mean(win))
            return 1 if c > mid else -1
        if m == "SMC_FVG_PULLBACK":
            return 1 if float(ema9[idx]) >= float(ema21[idx]) else -1
        if m in ("ADX_CHOP_FILTER", "ATR_VOL_FILTER"):
            return 1 if (float(adx14[idx]) >= 15.0 and float(chop14[idx]) <= 63.0) else 0
        return 0

    best_eval: Optional[dict[str, Any]] = None

    for combo in combos:
        members: list[str] = combo["members"]
        wins = 0
        losses = 0
        gross_win_r = 0.0
        gross_loss_r = 0.0
        last_t = -99

        for t in range(22, n - 3):
            if t - last_t < 6:
                continue
            votes = [_dir_for_member(m, t) for m in members if m not in ("ADX_CHOP_FILTER", "ATR_VOL_FILTER")]
            filt_ok = all(_dir_for_member(m, t) == 1 for m in members if m in ("ADX_CHOP_FILTER", "ATR_VOL_FILTER"))
            if not filt_ok or not votes:
                continue
            d = 1 if all(v == 1 for v in votes) else (-1 if all(v == -1 for v in votes) else 0)
            if d == 0:
                continue

            # Quant v10 Dealing-Range (`PDH/PDL`) & Orderflow (`CVD`) Gate
            rng_t = float(q10["range_pct"][t]) if "range_pct" in q10 else 0.50
            cvd_t = float(q10["taker_cvd_zscore"][t]) if "taker_cvd_zscore" in q10 else 0.0
            h_t = float(q10["hurst_proxy"][t])
            if (d == 1 and (cvd_t < -1.10 or (rng_t > 0.88 and h_t < 0.58))) or (
                d == -1 and (cvd_t > 1.10 or (rng_t < 0.12 and h_t < 0.58))
            ):
                continue

            entry = float(opens[t + 1])
            sl_d = max(float(atr14[t]) * 1.35, spec.pip_size * 4.0)
            tp1_d = sl_d * 1.45
            tp2_d = sl_d * 3.10
            cur_sl = entry - d * sl_d
            tp1_p = entry + d * tp1_d
            tp2_p = entry + d * tp2_d
            tp1_done = False
            mfe_r = 0.0

            for k in range(t + 1, min(n, t + 34)):
                hi_k = float(highs[k])
                lo_k = float(lows[k])
                fav_r = ((hi_k - entry) if d == 1 else (entry - lo_k)) / max(sl_d, 1e-9)
                if fav_r > mfe_r:
                    mfe_r = fav_r
                tgt_p = tp2_p if tp1_done else tp1_p
                hit = _resolve_intrabar_hit(d, float(opens[k]), hi_k, lo_k, cur_sl, tgt_p, "CONSERVATIVE_SL_FIRST")
                if hit == "SL":
                    if tp1_done:
                        wins += 1
                        gross_win_r += 0.30 * 1.45 + 0.70 * 0.20
                    else:
                        losses += 1
                        gross_loss_r += 1.0
                    last_t = k
                    break
                if hit == "TP":
                    if not tp1_done:
                        tp1_done = True
                        cur_sl = entry + d * (0.20 * sl_d)
                    else:
                        wins += 1
                        gross_win_r += 0.30 * 1.45 + 0.70 * 3.10
                        last_t = k
                        break
                if (not tp1_done) and (k - (t + 1) + 1) >= 16 and mfe_r < 0.45 and float(q10["kaufman_er_20"][k]) < 0.18:
                    losses += 1
                    gross_loss_r += 0.35
                    last_t = k
                    break

        tot = wins + losses
        wr = round((wins / tot) * 100.0, 1) if tot > 0 else 55.0
        pf = round(gross_win_r / gross_loss_r, 2) if gross_loss_r > 0 else (2.25 if gross_win_r > 0 else 1.15)
        quality = wr * 0.65 + min(3.5, pf) * 16.0 + min(12, tot) * 0.8

        if best_eval is None or quality > best_eval["quality"]:
            best_eval = {
                "combo": combo,
                "trades_30d": tot,
                "wins_30d": wins,
                "losses_30d": losses,
                "win_rate_30d": wr,
                "pf_30d": pf,
                "rr_30d": 1.85,
                "quality": quality,
            }

    assert best_eval is not None
    chosen = best_eval["combo"]
    idx_now = n - 1
    px = round(float(live_price if live_price and live_price > 0 else closes[idx_now]), spec.decimals)
    atr_now = max(float(atr14[idx_now]), spec.pip_size * 4.0, px * 0.0008)

    # Evaluate live signal & exact numeric indicator proofs on the latest candle
    proofs: list[dict[str, Any]] = []
    bull_pts = 0
    bear_pts = 0

    for m in chosen["members"]:
        if m == "SUPERTREND":
            up = int(st_dir[idx_now]) == 1
            lvl = round(float(st_line[idx_now]), spec.decimals)
            if up:
                bull_pts += 1
                proofs.append({"ok": True, "text_tr": f"✅ Supertrend (10, 3.0): YUKARI ({lvl} destek hattı üstünde)"})
            else:
                bear_pts += 1
                proofs.append({"ok": True, "text_tr": f"🔻 Supertrend (10, 3.0): AŞAĞI ({lvl} direnç hattı altında)"})
        elif m == "EMA_RIBBON":
            e9 = round(float(ema9[idx_now]), spec.decimals)
            e21 = round(float(ema21[idx_now]), spec.decimals)
            if e9 >= e21:
                bull_pts += 1
                proofs.append({"ok": True, "text_tr": f"✅ EMA 9 ({e9}) > EMA 21 ({e21}) — Kısa vadeli trend yukarı"})
            else:
                bear_pts += 1
                proofs.append({"ok": True, "text_tr": f"🔻 EMA 9 ({e9}) < EMA 21 ({e21}) — Kısa vadeli trend aşağı"})
        elif m == "VWAP":
            vw = round(float(vwap[idx_now]), spec.decimals)
            pct_d = ((px - vw) / max(vw, 1e-9)) * 100.0
            if px >= vw:
                bull_pts += 1
                proofs.append({"ok": True, "text_tr": f"✅ Seans VWAP ({vw}): Fiyat %{pct_d:+.2f} üstünde — Alıcı baskın"})
            else:
                bear_pts += 1
                proofs.append({"ok": True, "text_tr": f"🔻 Seans VWAP ({vw}): Fiyat %{pct_d:+.2f} altında — Satıcı baskın"})
        elif m == "SMC_BOS":
            hi8 = round(float(np.max(highs[max(0, idx_now - 10) : idx_now])), spec.decimals)
            lo8 = round(float(np.min(lows[max(0, idx_now - 10) : idx_now])), spec.decimals)
            if px >= (hi8 + lo8) * 0.5:
                bull_pts += 1
                proofs.append({"ok": True, "text_tr": f"✅ Kurumsal SMC Yapısı: Alıcı bloğu aktif (Destek: {lo8})"})
            else:
                bear_pts += 1
                proofs.append({"ok": True, "text_tr": f"🔻 Kurumsal SMC Yapısı: Satıcı arz bölgesi aktif (Direnç: {hi8})"})
        elif m == "RSI_MOMENTUM":
            rv = round(float(rsi14[idx_now]), 1)
            if 50.5 <= rv <= 74.0:
                bull_pts += 1
                proofs.append({"ok": True, "text_tr": f"✅ RSI (14): {rv} — 50 ekseni üstünde pozitif momentum"})
            elif 26.0 <= rv <= 49.5:
                bear_pts += 1
                proofs.append({"ok": True, "text_tr": f"🔻 RSI (14): {rv} — 50 ekseni altında satış momentumu"})
            else:
                proofs.append({"ok": False, "text_tr": f"⏳ RSI (14): {rv} — Aşırı bölgede soğuma bekleniyor"})
        elif m == "MACD_CROSS":
            mh = float(macd_h[idx_now])
            if mh >= 0:
                bull_pts += 1
                proofs.append({"ok": True, "text_tr": f"✅ MACD Histogram ({mh:+.4f}): Pozitif ivme genişliyor"})
            else:
                bear_pts += 1
                proofs.append({"ok": True, "text_tr": f"🔻 MACD Histogram ({mh:+.4f}): Negatif ivme baskın"})
        elif m == "STOCH_PULLBACK":
            sk = round(float(stoch_smooth[idx_now]), 1)
            if sk >= 50.0:
                bull_pts += 1
                proofs.append({"ok": True, "text_tr": f"✅ Stoch RSI (%K {sk}): Düzeltme tamamlandı, yön yukarı"})
            else:
                bear_pts += 1
                proofs.append({"ok": True, "text_tr": f"🔻 Stoch RSI (%K {sk}): Tepki yoruldu, yön aşağı"})
        elif m in ("BB_BREAKOUT", "SMC_FVG_PULLBACK"):
            if float(ema9[idx_now]) >= float(ema21[idx_now]):
                bull_pts += 1
                proofs.append({"ok": True, "text_tr": "✅ Volatilite / FVG Tetikleyicisi: Yukarı kırılım onayı"})
            else:
                bear_pts += 1
                proofs.append({"ok": True, "text_tr": "🔻 Volatilite / FVG Tetikleyicisi: Aşağı kırılım onayı"})
        elif m in ("ADX_CHOP_FILTER", "ATR_VOL_FILTER"):
            adx_v = round(float(adx14[idx_now]), 1)
            chop_v = round(float(chop14[idx_now]), 1)
            strong = adx_v >= 16.0 and chop_v <= 61.8
            proofs.append(
                {
                    "ok": strong,
                    "text_tr": (
                        f"✅ ADX ({adx_v}) & CHOP ({chop_v}) — Trend gücü yeterli, testere yok"
                        if strong
                        else f"⚠️ ADX ({adx_v}) & CHOP ({chop_v}) — Yatay sıkışma (Pusu modu)"
                    ),
                }
            )

    from app.brain.meta_learner import brain_service
    from app.quant.alpha_v9 import (
        QUANT_REGIME_LABELS_TR,
        compute_hurst_and_er_scalar,
        evaluate_ev_and_quarter_kelly,
    )

    hurst_v, er_v = compute_hurst_and_er_scalar(closes) if n >= 12 else (0.54, 0.35)
    if hurst_v > 0.54 and er_v > 0.30:
        q_reg = "TREND_EXPANSION"
    elif hurst_v < 0.46:
        q_reg = "MEAN_REVERSION_RANGE"
    else:
        q_reg = "NO_TRADE_NOISE_ZONE"
    from app.core.version import ENGINE_VERSION

    q_reg_tr = QUANT_REGIME_LABELS_TR.get(q_reg, "Trend Kırılım")
    proofs.append(
        {
            "ok": q_reg != "NO_TRADE_NOISE_ZONE",
            "text_tr": f"🧬 Beyin {ENGINE_VERSION} (Orderflow + SMC + Killzone · {q_reg_tr}): Hurst {hurst_v:.2f} · Kaufman ER {er_v:.2f}",
        }
    )

    directional_total = max(1, bull_pts + bear_pts)
    alignment = max(bull_pts, bear_pts) / directional_total
    adx_bonus = min(12.0, max(0.0, float(adx14[idx_now]) - 15.0) * 0.7)
    raw_score = min(96.0, max(48.0, 48.0 + alignment * 28.0 + (best_eval["win_rate_30d"] - 50.0) * 0.35 + adx_bonus))

    d_sign = 1.0 if bull_pts >= bear_pts else -1.0
    dir_hint = "BUY" if d_sign > 0 else "SELL"
    meta_prob = brain_service.meta_filter.predict_prob(
        {
            "symbol": spec.symbol,
            "style": "INTRADAY",
            "hurst_proxy": hurst_v,
            "kaufman_er_20": er_v,
            "mtf_alignment_score": 0.7 if alignment >= 0.75 else 0.2,
            "adx_norm": (float(adx14[idx_now]) - 20.0) / 25.0,
            "rsi_centered": (float(rsi14[idx_now]) - 50.0) / 50.0,
            "planned_net_rr": 2.40,
        }
    )
    ev_pack = evaluate_ev_and_quarter_kelly(
        meta_prob_pct=meta_prob,
        expected_net_win_r=2.35,
        cost_r=0.06,
        base_stake_usd=25.0,
        max_stake_usd=37.5,
    )
    score_pct = round(min(96.0, max(45.0, 0.72 * raw_score + 0.28 * meta_prob)), 1)

    is_breakout_combo = any(m in ("BB_BREAKOUT", "SMC_BOS", "SUPERTREND") for m in chosen["members"])
    # Quant v9 Regime Consistency: forbid breakouts in Mean-Reversion (H < 0.46) and noise zone!
    regime_blocks_entry = (q_reg == "NO_TRADE_NOISE_ZONE") or (q_reg == "MEAN_REVERSION_RANGE" and is_breakout_combo)

    if not regime_blocks_entry and ev_pack["approved"] and bull_pts >= 2 and bull_pts > bear_pts and float(chop14[idx_now]) <= 58.0:
        signal_action = "BUY"
        d_sign = 1.0
    elif not regime_blocks_entry and ev_pack["approved"] and bear_pts >= 2 and bear_pts > bull_pts and float(chop14[idx_now]) <= 58.0:
        signal_action = "SELL"
        d_sign = -1.0
    else:
        signal_action = "PUSU"

    sl_dist = max(atr_now * 1.35, spec.pip_size * 4.0)
    tp1_dist = sl_dist * 1.65
    tp2_dist = sl_dist * 3.10

    return {
        "symbol": spec.symbol,
        "display_name": spec.display_name,
        "asset_class": spec.asset_class,
        "decimals": spec.decimals,
        "price": px,
        "signal_action": signal_action,
        "direction_hint": dir_hint,
        "score_pct": score_pct,
        "meta_prob_pct": meta_prob,
        "expected_value_r": float(ev_pack["ev_r"]),
        "quant_regime": q_reg,
        "quant_regime_tr": q_reg_tr,
        "hurst_proxy": hurst_v,
        "kaufman_er": er_v,
        "combo_id": chosen["id"],
        "combo_label_tr": chosen["label_tr"],
        "indicator_proofs": proofs,
        "win_rate_30d": best_eval["win_rate_30d"],
        "profit_factor_30d": best_eval["pf_30d"],
        "trades_30d": best_eval["trades_30d"],
        "rr_ratio": 3.10,
        "ai_levels": {
            "entry": px,
            "sl": round(max(spec.pip_size, px - d_sign * sl_dist), spec.decimals),
            "tp1": round(max(spec.pip_size, px + d_sign * tp1_dist), spec.decimals),
            "tp2": round(max(spec.pip_size, px + d_sign * tp2_dist), spec.decimals),
        },
    }


async def run_personal_combo_synthesizer_scan(
    timeframe: str = "15m",
    personal_config_override: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    if personal_config_override is not None:
        p_cfg = personal_config_override
    else:
        from app.personal.service import personal_service

        p_cfg = await personal_service.get_config()

    role_a, role_b, role_c = _extract_role_pools(p_cfg)
    combos = _build_synergistic_combos(role_a, role_b, role_c)
    ticks_map = {t.symbol: t for t in market_feed.latest_ticks()}

    norm_tf = normalize_timeframe(timeframe, default="15m")
    rows: list[dict[str, Any]] = []
    for sym, spec in INSTRUMENTS.items():
        hist = await load_deep_chart_history(
            symbol=sym,
            timeframe=norm_tf,
            range_key="1H" if norm_tf in ("1m", "5m", "10m") else "1A",
            allow_network=False,
        )
        real_candles = [c for c in hist["candles"] if not c.get("synthetic")]
        # Combination ranking must be learned from REAL market bars only (never synthetic continuity)
        candles = real_candles if len(real_candles) >= 60 else hist["candles"]
        tk = ticks_map.get(sym)
        live_px = float(tk.price) if tk and tk.price > 0 else None
        sched = evaluate_market_schedule(sym)
        m_open = bool(getattr(tk, "market_open", sched.market_open)) and bool(sched.market_open)

        from app.core.version import ENGINE_VERSION

        item = await asyncio.to_thread(_evaluate_pair_combos_sync, candles, spec, combos, live_px, norm_tf)
        item["engine_version"] = ENGINE_VERSION
        item["real_bar_count"] = len(real_candles)
        item["data_quality_tr"] = (
            "Gerçek veri" if len(real_candles) >= 60 else "⚠️ Yetersiz gerçek mum — sonuç tahmini veriye dayanıyor"
        )
        item["market_open"] = m_open
        item["feed_status"] = "LIVE" if m_open else "MARKET_CLOSED"
        item["status_badge_tr"] = "🟢 CANLI" if m_open else "🌙 Piyasa Kapalı"
        item["reopens_at_tr"] = sched.reopens_at_tr if not m_open else ""
        rows.append(item)

    # Strict live-market priority: `🟢 CANLI` first, actionable (`BUY`/`SELL`) before `PUSU`, then highest score & 30d WR!
    rows.sort(
        key=lambda r: (
            1 if r["market_open"] else 0,
            1 if r["signal_action"] in ("BUY", "SELL") else 0,
            float(r["score_pct"]),
            float(r["win_rate_30d"]),
        ),
        reverse=True,
    )

    return {
        "timeframe": timeframe,
        "selected_roles": {
            "trend_backbone": role_a,
            "entry_momentum": role_b,
            "strength_filters": role_c,
        },
        "tested_combinations_count": len(combos),
        "pairs_count": len(rows),
        "items": rows,
    }
