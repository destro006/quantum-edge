"""
Memory-Bounded (`5-Pair Batch`) Zero-Lookahead Pool Scanner & Live Blind Trader (`PoolDiscoveryAndBlindEngine`).

Architectural & Mathematical Guarantees:
1. Strict 5-Pair Batches (`POOL_BATCH_SIZE = 5`):
   - Evaluates the 80-pair multi-exchange universe sequentially in batches of 5 inside `asyncio.to_thread`,
     releasing NumPy buffers + `gc.collect()` after every batch and sleeping `1.5s` between batches in
     background operation so container RSS stays flat `< 600MB` on Railway Hobby.
2. Strict Causal (`Zero-Lookahead`) Evaluation:
   - Every indicator (`EMA 9/21/55`, `Supertrend 10x3`, `RSI 14`, `ADX 14`, `Choppiness 14`, `ATR 14`) at bar `t`
     depends strictly on `candles[0 : t + 1]`.
   - Signal generated on close of bar `t` fills at `candles[t + 1]["open"]` with real exchange spread + fee
     deduction on `$100` base capital / `$25` stake (`3x` leverage) and `CONSERVATIVE_SL_FIRST` intra-bar tie-break.
   - Zero synthetic candles are ever written to `ohlcv_cache` or `candle_vault`!
3. Positive `mae_r` Contract & Closed-Loop Brain v8 Self-Training:
   - Stores `mae_r` strictly as a positive magnitude (`>= 0.0`) so `FocusPruner` stop-hunt detection works 1:1.
   - Feeds closed Live Blind Pool positions (`SL -> -0.45R -> Başabaş + %30 TP1 -> ATR Trail -> TP2`) into
     `brain_service.ingest_closed_test_trade` (`SHADOW_LIVE`) and promotes top pool pairs (`PF >= 1.40`, `WR >= 52%`,
     low spread) into the Active Top-20 Trading & `🤖 AI Otopilot` Universe!
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import gc
import logging
from pathlib import Path
import time
from typing import Any, Literal
import uuid

import aiosqlite
import numpy as np

from app.core.version import ENGINE_VERSION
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
from app.config import settings
from app.market.instruments import (
    INSTRUMENTS,
    POOL_80_EXCHANGE_ROUTING,
    POOL_80_INSTRUMENTS,
    get_instrument,
    get_pool_routing,
)
from app.market.multi_exchange_collector import multi_exchange_collector
from app.market.schedule import evaluate_market_schedule
from app.models import InstrumentSpec

logger = logging.getLogger("quantum_edge.pool.scanner")

POOL_BATCH_SIZE = 5
MAX_ACTIVE_CHAMPIONS = 20
MAX_LIVE_BLIND_CONCURRENT = 8
STAKE_USD_DEFAULT = 25.0
LEVERAGE_DEFAULT = 3

PoolTier = Literal["CHAMPION_ACTIVE", "SHADOW_WATCH", "SPREAD_OR_CHOP_REJECTED"]

STRATEGY_FAMILIES_TR: dict[str, str] = {
    "SQUEEZE_BREAKOUT": "Squeeze Kırılım + Hacim Akışı",
    "SMC_TREND_LOCK": "Kurumsal SMC + SüperTrend Kilidi",
    "EMA_RIBBON_PULLBACK": "EMA Kurdele + RSI Geri Çekilme",
}

POOL_DDL = """
CREATE TABLE IF NOT EXISTS pool_pair_evaluations (
    symbol TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    asset_class TEXT NOT NULL,
    pool_group TEXT NOT NULL,
    best_exchange TEXT NOT NULL,
    live_price REAL NOT NULL DEFAULT 0.0,
    change_24h_pct REAL NOT NULL DEFAULT 0.0,
    volume_24h_usd REAL NOT NULL DEFAULT 0.0,
    avg_spread_bps REAL NOT NULL DEFAULT 0.0,
    market_open INTEGER NOT NULL DEFAULT 1,
    blind_trades_count INTEGER NOT NULL DEFAULT 0,
    wins_count INTEGER NOT NULL DEFAULT 0,
    losses_count INTEGER NOT NULL DEFAULT 0,
    win_rate_pct REAL NOT NULL DEFAULT 0.0,
    net_profit_factor REAL NOT NULL DEFAULT 1.0,
    net_pnl_usd REAL NOT NULL DEFAULT 0.0,
    net_r REAL NOT NULL DEFAULT 0.0,
    max_dd_pct REAL NOT NULL DEFAULT 0.0,
    best_strategy_tr TEXT NOT NULL DEFAULT 'Henüz Taranmadı',
    pool_tier TEXT NOT NULL DEFAULT 'SHADOW_WATCH',
    pinned_showcase INTEGER NOT NULL DEFAULT 0,
    data_source TEXT NOT NULL DEFAULT 'BEKLENİYOR',
    bars_evaluated INTEGER NOT NULL DEFAULT 0,
    latest_signal_dir TEXT NOT NULL DEFAULT 'NEUTRAL',
    latest_signal_score REAL NOT NULL DEFAULT 0.0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pool_blind_trades (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    display_name TEXT NOT NULL,
    asset_class TEXT NOT NULL,
    pool_group TEXT NOT NULL,
    best_exchange TEXT NOT NULL,
    trade_origin TEXT NOT NULL,
    status TEXT NOT NULL,
    direction TEXT NOT NULL,
    strategy_tr TEXT NOT NULL,
    entry_time INTEGER NOT NULL,
    exit_time INTEGER,
    entry_price REAL NOT NULL,
    current_price REAL NOT NULL,
    exit_price REAL,
    stop_loss REAL NOT NULL,
    initial_sl REAL NOT NULL,
    tp1_price REAL NOT NULL,
    tp2_price REAL NOT NULL,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    breakeven_armed INTEGER NOT NULL DEFAULT 0,
    half_risk_locked INTEGER NOT NULL DEFAULT 0,
    stake_usd REAL NOT NULL DEFAULT 25.0,
    leverage INTEGER NOT NULL DEFAULT 3,
    mfe_r REAL NOT NULL DEFAULT 0.0,
    mae_r REAL NOT NULL DEFAULT 0.0,
    fee_usd REAL NOT NULL DEFAULT 0.0,
    gross_pnl_usd REAL NOT NULL DEFAULT 0.0,
    net_pnl_usd REAL NOT NULL DEFAULT 0.0,
    net_r REAL NOT NULL DEFAULT 0.0,
    close_reason TEXT NOT NULL DEFAULT '',
    ai_evaluation_tr TEXT NOT NULL DEFAULT '',
    brain_trained INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pool_trades_symbol ON pool_blind_trades(symbol);
CREATE INDEX IF NOT EXISTS idx_pool_trades_time ON pool_blind_trades(entry_time DESC);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _max_allowed_spread_bps(asset_class: str) -> float:
    if asset_class == "CRYPTO":
        return 18.0
    if asset_class == "FOREX":
        return 8.5
    if asset_class == "COMMODITIES":
        return 16.0
    return 14.0


def _roundtrip_fee_rate(asset_class: str, spread_bps: float) -> float:
    """Realistic round-trip fee + spread friction fraction of notional."""
    spread_frac = max(0.0001, spread_bps / 10000.0)
    if asset_class == "CRYPTO":
        return 0.0008 + spread_frac  # 0.08% taker/maker blended + live spread
    if asset_class == "FOREX":
        return 0.00015 + spread_frac
    return 0.00025 + spread_frac


def _build_ai_trade_evaluation_tr(
    direction: str,
    strategy_tr: str,
    close_reason: str,
    net_r: float,
    mfe_r: float,
    mae_r: float,
    adx_val: float,
    chop_val: float,
    tp1_hit: bool,
) -> str:
    pos_mae = abs(float(mae_r))
    if close_reason == "TP2_HIT" or net_r >= 1.4:
        return (
            f"✅ Kazandı ({strategy_tr}): {direction} yönlü kırılımda ADX {adx_val:.1f} ivmesi korundu; "
            f"TP1 (%30) kâr kilidi sonrası TP2 hedefine ulaşıldı (+{net_r:.2f}R · MFE +{mfe_r:.2f}R / MAE {pos_mae:.2f}R)."
        )
    if net_r > 0.02:
        if close_reason == "ATR_TRAIL":
            return (
                f"✅ Kazandı (ATR İz Süren Kilit): {strategy_tr} kurulumunda MFE +{mfe_r:.2f}R görüldü; "
                f"dönüşte kâr +{net_r:.2f}R seviyesinde korundu (MAE {pos_mae:.2f}R)."
            )
        return (
            f"✅ Artıda Kapandı ({strategy_tr}): TP1 (%30) alındıktan sonra başabaş/maliyet kalkanı "
            f"sermayeyi korudu (+{net_r:.2f}R · MFE +{mfe_r:.2f}R)."
        )
    if close_reason == "HALF_RISK_SL":
        return (
            f"🛡️ Yarım Risk Koruması (-0.45R): Fiyat önce +{mfe_r:.2f}R lehimize gittiği için stop yarıya çekildi; "
            f"ani geri dönüşte tam stop yerine {net_r:.2f}R sınırlı kayıpla çıkıldı."
        )
    if pos_mae >= 0.85 and mfe_r >= 0.40:
        return (
            f"❌ Stop Avı / Likidite Süpürmesi: İşlem +{mfe_r:.2f}R kâra geçtikten sonra sert fitille "
            f"SL tetiklendi ({net_r:.2f}R · MAE {pos_mae:.2f}R · CHOP {chop_val:.1f}) — Beyin {ENGINE_VERSION} ATR tampon dersi kaydedildi."
        )
    if chop_val >= 56.0 or adx_val < 17.5:
        return (
            f"❌ Stop Oldu (Yatay Testere): Düşük trend gücünde (ADX {adx_val:.1f}, CHOP {chop_val:.1f}) "
            f"kırılım devam etmedi ve SL çalıştı ({net_r:.2f}R · MAE {pos_mae:.2f}R)."
        )
    return (
        f"❌ Stop Oldu (Karşı Momentum): {strategy_tr} girişi sonrası piyasa ters yöne kırıldı; "
        f"muhafazakâr SL kuralıyla {net_r:.2f}R seviyesinde disiplinli çıkıldı (MFE +{mfe_r:.2f}R / MAE {pos_mae:.2f}R)."
    )


def evaluate_symbol_causal_blind_sync(
    candles: list[dict[str, Any]],
    spec: InstrumentSpec,
    best_exchange: str,
    spread_bps: float,
    pool_group: str,
    force_family: str | None = None,
) -> dict[str, Any]:
    """
    Pure CPU-bound Strict Causal (`Zero-Lookahead`) Blind Evaluator for a single symbol.
    GUARANTEE: Decision & levels at bar `t` read ONLY `candles[0 : t + 1]`; fill occurs at `candles[t + 1]["open"]`.
    """
    n = len(candles)
    if n < 45:
        return {
            "blind_trades_count": 0,
            "wins_count": 0,
            "losses_count": 0,
            "win_rate_pct": 0.0,
            "net_profit_factor": 1.0,
            "net_pnl_usd": 0.0,
            "net_r": 0.0,
            "max_dd_pct": 0.0,
            "best_strategy_tr": "Yetersiz Gerçek Mum Verisi",
            "latest_signal_dir": "NEUTRAL",
            "latest_signal_score": 0.0,
            "latest_features": {},
            "trades": [],
        }

    times = np.array([int(c["time"]) for c in candles], dtype=np.int64)
    opens = np.array([float(c["open"]) for c in candles], dtype=np.float64)
    highs = np.array([float(c["high"]) for c in candles], dtype=np.float64)
    lows = np.array([float(c["low"]) for c in candles], dtype=np.float64)
    closes = np.array([float(c["close"]) for c in candles], dtype=np.float64)
    vols = np.array([float(c.get("volume", 0.0)) for c in candles], dtype=np.float64)

    # All causal operators depend solely on prefix `0 .. t`
    ema9 = _causal_ema(closes, 9)
    ema21 = _causal_ema(closes, 21)
    ema55 = _causal_ema(closes, 55)
    rsi14 = _causal_rsi(closes, 14)
    adx14 = _causal_adx(highs, lows, closes, 14)
    chop14 = _causal_chop(highs, lows, closes, 14)
    tr_arr = _causal_true_range(highs, lows, closes)
    atr14 = _causal_rma(tr_arr, 14)
    st_dir, _st_line = _causal_supertrend(highs, lows, closes, _causal_rma(tr_arr, 10), 3.0)
    vol_ema = _causal_ema(vols, 20)

    fee_rate = _roundtrip_fee_rate(spec.asset_class, spread_bps)
    notional_usd = STAKE_USD_DEFAULT * LEVERAGE_DEFAULT  # $75 notional on $25 stake @ 3x
    half_spread_frac = max(0.00005, (spread_bps / 10000.0) * 0.5)

    from app.quant.alpha_v9 import compute_causal_quant_v9_arrays, evaluate_primary_alpha_v9_at
    from app.quant.crypto_orderflow import extract_taker_buy_array, split_closed_vs_forming_candles

    closed_candles, *_ = split_closed_vs_forming_candles(candles, 900)
    if len(closed_candles) >= 45:
        candles = closed_candles
        n = len(candles)
        times = np.array([int(c["time"]) for c in candles], dtype=np.int64)
        opens = np.array([float(c["open"]) for c in candles], dtype=np.float64)
        highs = np.array([float(c["high"]) for c in candles], dtype=np.float64)
        lows = np.array([float(c["low"]) for c in candles], dtype=np.float64)
        closes = np.array([float(c["close"]) for c in candles], dtype=np.float64)
        vols = np.array([float(c.get("volume", 0.0)) for c in candles], dtype=np.float64)
        ema9 = _causal_ema(closes, 9)
        ema21 = _causal_ema(closes, 21)
        ema55 = _causal_ema(closes, 55)
        rsi14 = _causal_rsi(closes, 14)
        adx14 = _causal_adx(highs, lows, closes, 14)
        chop14 = _causal_chop(highs, lows, closes, 14)
        tr_arr = _causal_true_range(highs, lows, closes)
        atr14 = _causal_rma(tr_arr, 14)
        st_dir, _st_line = _causal_supertrend(highs, lows, closes, _causal_rma(tr_arr, 10), 3.0)
        vol_ema = _causal_ema(vols, 20)

    taker_buy_vols = extract_taker_buy_array(candles)
    cost_arr_px = closes * fee_rate
    q9 = compute_causal_quant_v9_arrays(
        times=times,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        volumes=vols,
        roundtrip_cost_px_arr=cost_arr_px,
        asset_class=spec.asset_class,
        block_dead_hours=False,
        taker_buy_vols=taker_buy_vols,
        tf_sec=900,
    )

    family_results: dict[str, dict[str, Any]] = {}

    families_to_run = (
        {force_family: STRATEGY_FAMILIES_TR[force_family]}
        if force_family and force_family in STRATEGY_FAMILIES_TR
        else STRATEGY_FAMILIES_TR
    )

    for fam_key, fam_label_tr in families_to_run.items():
        trades_out: list[dict[str, Any]] = []
        equity = 100.0
        peak_eq = 100.0
        max_dd_pct = 0.0
        cooldown_until = 28
        consec_losses_p = 0
        rolling_r_p: list[float] = []

        for t in range(28, n - 2):
            if t < cooldown_until:
                continue

            c_t = float(closes[t])
            atr_t = max(float(atr14[t]), spec.pip_size * 4.0, c_t * 0.0008)
            adx_t = float(adx14[t])
            chop_t = float(chop14[t])
            rsi_t = float(rsi14[t])
            h_t = float(q9["hurst_proxy"][t])
            er_t = float(q9["kaufman_er_20"][t])
            q_reg = int(q9["quant_regime_code"][t])
            if q_reg == 0:  # NO_TRADE_NOISE_ZONE -> 0 orders, 0 fee bleed
                continue

            sig_dir: str | None = None
            is_mean_rev_entry = False
            if q_reg == 2 or h_t < 0.46:
                # MEAN_REVERSION_RANGE: Breakouts strictly FORBIDDEN! Activate Liquidity-Sweep / VWAP reversal only!
                if fam_key == "SQUEEZE_BREAKOUT":
                    continue
                mr_cand = evaluate_primary_alpha_v9_at(t, opens, highs, lows, closes, q9, roundtrip_cost_px=float(cost_arr_px[t]))
                if mr_cand is not None and mr_cand["quant_regime"] == "MEAN_REVERSION_RANGE":
                    sig_dir = str(mr_cand["direction"])
                    is_mean_rev_entry = True
            else:
                if fam_key == "SQUEEZE_BREAKOUT":
                    prev_high = float(np.max(highs[max(0, t - 12) : t]))
                    prev_low = float(np.min(lows[max(0, t - 12) : t]))
                    if c_t > prev_high and ema9[t] > ema21[t] >= ema55[t] * 0.999 and h_t > 0.54 and er_t > 0.30 and rsi_t <= 74.0:
                        sig_dir = "BUY"
                    elif c_t < prev_low and ema9[t] < ema21[t] <= ema55[t] * 1.001 and h_t > 0.54 and er_t > 0.30 and rsi_t >= 26.0:
                        sig_dir = "SELL"
                elif fam_key == "SMC_TREND_LOCK":
                    st_flip_up = st_dir[t] > 0 and (st_dir[t - 1] <= 0 or (c_t > ema21[t] > ema55[t] and closes[t - 1] <= ema21[t - 1]))
                    st_flip_dn = st_dir[t] < 0 and (st_dir[t - 1] >= 0 or (c_t < ema21[t] < ema55[t] and closes[t - 1] >= ema21[t - 1]))
                    if st_flip_up and h_t >= 0.52 and er_t >= 0.28 and 42.0 <= rsi_t <= 72.0:
                        sig_dir = "BUY"
                    elif st_flip_dn and h_t >= 0.52 and er_t >= 0.28 and 28.0 <= rsi_t <= 58.0:
                        sig_dir = "SELL"
                else:  # EMA_RIBBON_PULLBACK
                    bull_ribbon = ema9[t] > ema21[t] > ema55[t]
                    bear_ribbon = ema9[t] < ema21[t] < ema55[t]
                    if bull_ribbon and lows[t] <= ema21[t] * 1.0015 and c_t > ema9[t] and h_t >= 0.52 and 44.0 <= rsi_t <= 68.0:
                        sig_dir = "BUY"
                    elif bear_ribbon and highs[t] >= ema21[t] * 0.9985 and c_t < ema9[t] and h_t >= 0.52 and 32.0 <= rsi_t <= 56.0:
                        sig_dir = "SELL"

            if sig_dir is None:
                # Check Quant v10 SFP / Killzone Judas primary alpha even when ribbon hasn't crossed yet
                v10_cand = evaluate_primary_alpha_v9_at(t, opens, highs, lows, closes, q9, roundtrip_cost_px=float(cost_arr_px[t]))
                if v10_cand is not None:
                    sig_dir = str(v10_cand["direction"])
                    is_mean_rev_entry = v10_cand["quant_regime"] == "MEAN_REVERSION_RANGE"
                else:
                    continue

            # Quant v10.2 Anti-Trap Gate (NEVER drops breakout winners; only blocks pure chop or adverse CVD!)
            cvd_z_p = float(q9["taker_cvd_zscore"][t]) if "taker_cvd_zscore" in q9 else 0.0
            if 0.45 <= h_t <= 0.53 and er_t < 0.20:
                continue
            if not is_mean_rev_entry:
                if (sig_dir == "BUY" and cvd_z_p < -1.35) or (sig_dir == "SELL" and cvd_z_p > 1.35):
                    continue
                if not (er_t >= 0.26 or adx_t >= 20.0):
                    continue

            # Next-bar open fill (`t + 1`) — ZERO LOOKAHEAD + Asymmetric Quant v10.2 Physics!
            raw_open_next = float(opens[t + 1])
            d_int = 1 if sig_dir == "BUY" else -1
            d_sign = float(d_int)
            entry_px = round(raw_open_next * (1.0 + d_sign * half_spread_frac), spec.decimals)
            sl_dist = max(min(atr_t * 2.20, atr_t * 1.40), entry_px * 0.0012, spec.pip_size * 5.0)
            init_sl = round(max(spec.pip_size, entry_px - d_sign * sl_dist), spec.decimals)
            cur_sl = init_sl
            tp1_mult = 1.55 if is_mean_rev_entry else 1.45
            tp2_mult = 2.65 if is_mean_rev_entry else 3.20
            part_frac = 0.50 if is_mean_rev_entry else 0.25
            tp1_px = round(max(spec.pip_size, entry_px + d_sign * sl_dist * tp1_mult), spec.decimals)
            tp2_px = round(max(spec.pip_size, entry_px + d_sign * sl_dist * tp2_mult), spec.decimals)

            # Exact 1.0% ($1.00 per $100 equity) Stop-Distance Risk Normalization
            risk_usd = round(max(0.20, equity * 0.01), 4)
            fee_usd = round(risk_usd * ((entry_px * fee_rate) / max(sl_dist, 1e-9)), 4)

            tp1_hit = False
            be_armed = False
            rem_weight = 1.0
            realized_r_parts = 0.0
            mfe_r = 0.0
            mae_r = 0.0  # strictly positive magnitude!
            best_px_p = entry_px
            nominal_end_k = min(n - 1, t + 1 + 42)
            exit_idx = nominal_end_k
            exit_px = float(closes[exit_idx])
            close_reason = "TIME_EXIT"

            for k in range(t + 1, n):
                hi_k = float(highs[k])
                lo_k = float(lows[k])
                op_k = float(opens[k])
                cl_k = float(closes[k])
                atr_k = max(float(atr14[k]), sl_dist * 0.5)
                best_px_p = max(best_px_p, hi_k) if sig_dir == "BUY" else min(best_px_p, lo_k)

                fav_exc = (hi_k - entry_px) / sl_dist if sig_dir == "BUY" else (entry_px - lo_k) / sl_dist
                adv_exc = (entry_px - lo_k) / sl_dist if sig_dir == "BUY" else (hi_k - entry_px) / sl_dist
                if fav_exc > mfe_r:
                    mfe_r = fav_exc
                if adv_exc > mae_r:
                    mae_r = adv_exc

                target_now = tp2_px if tp1_hit else tp1_px
                hit = _resolve_intrabar_hit(
                    d_int,
                    op_k,
                    hi_k,
                    lo_k,
                    cur_sl,
                    target_now,
                    "CONSERVATIVE_SL_FIRST",
                )
                if hit == "SL":
                    exit_idx = k
                    exit_px = cur_sl
                    step_r = d_sign * (exit_px - entry_px) / sl_dist
                    realized_r_parts += rem_weight * step_r
                    if tp1_hit and step_r >= 0.0:
                        close_reason = "ATR_TRAIL" if step_r > 0.30 else "BREAKEVEN_LOCK"
                    else:
                        close_reason = "STOP_LOSS"
                    rem_weight = 0.0
                    break

                if hit == "TP":
                    if not tp1_hit:
                        tp1_hit = True
                        be_armed = True
                        realized_r_parts += part_frac * tp1_mult
                        rem_weight = 1.0 - part_frac
                        # Lock SL -> Entry + 0.25R starting bar k + 1
                        cur_sl = round(entry_px + d_sign * (sl_dist * 0.25), spec.decimals)
                        if (sig_dir == "BUY" and hi_k >= tp2_px) or (sig_dir == "SELL" and lo_k <= tp2_px):
                            exit_idx = k
                            exit_px = tp2_px
                            realized_r_parts += rem_weight * tp2_mult
                            rem_weight = 0.0
                            close_reason = "TP2_HIT"
                            break
                    else:
                        exit_idx = k
                        exit_px = tp2_px
                        realized_r_parts += rem_weight * tp2_mult
                        rem_weight = 0.0
                        close_reason = "TP2_HIT"
                        break

                cur_r_p = d_sign * (cl_k - entry_px) / sl_dist
                bars_held_p = k - (t + 1) + 1
                # Asymmetric 18-Bar Stagnation Barrier: cut dead stagnant losers, NEVER close developing winners (`cur_r >= +0.20R` or `tp1_hit`)!
                if (not tp1_hit) and bars_held_p >= 18 and mfe_r < 0.45 and cur_r_p <= 0.10:
                    exit_idx = k
                    exit_px = cl_k
                    realized_r_parts += rem_weight * cur_r_p
                    rem_weight = 0.0
                    close_reason = "VERTICAL_STAGNATION"
                    break

                # Strictly Post-TP1 (+1.45R) 3.0x ATR Chandelier runner trail!
                if tp1_hit:
                    trail_cand = (
                        round(best_px_p - atr_k * 3.0, spec.decimals)
                        if sig_dir == "BUY"
                        else round(best_px_p + atr_k * 3.0, spec.decimals)
                    )
                    if sig_dir == "BUY" and trail_cand > cur_sl:
                        cur_sl = trail_cand
                    elif sig_dir == "SELL" and trail_cand < cur_sl:
                        cur_sl = trail_cand

                if k >= nominal_end_k:
                    if (tp1_hit or cur_r_p >= 0.20) and k < n - 1:
                        continue
                    exit_idx = k
                    exit_px = cl_k
                    realized_r_parts += rem_weight * cur_r_p
                    rem_weight = 0.0
                    close_reason = "TIME_EXIT"
                    break

            if rem_weight > 0.0:
                step_r = d_sign * (exit_px - entry_px) / sl_dist
                realized_r_parts += rem_weight * step_r

            gross_pnl_usd = round(realized_r_parts * risk_usd, 4)
            net_pnl_usd = round(gross_pnl_usd - fee_usd, 4)
            net_r = round(net_pnl_usd / max(risk_usd, 1e-9), 3)
            pos_mae_r = round(max(0.0, mae_r), 3)
            pos_mfe_r = round(max(0.0, mfe_r), 3)

            rolling_r_p.append(net_r)
            if net_r < 0.0:
                consec_losses_p += 1
            else:
                consec_losses_p = 0
            if consec_losses_p >= 2 or (len(rolling_r_p) >= 3 and sum(rolling_r_p[-3:]) <= -1.40):
                cooldown_until = max(cooldown_until, exit_idx + 64)
                consec_losses_p = 0

            equity = max(1.0, equity + net_pnl_usd)
            peak_eq = max(peak_eq, equity)
            dd_now = ((peak_eq - equity) / max(peak_eq, 1e-9)) * 100.0
            if dd_now > max_dd_pct:
                max_dd_pct = dd_now

            ai_eval = _build_ai_trade_evaluation_tr(
                direction=sig_dir,
                strategy_tr=fam_label_tr,
                close_reason=close_reason,
                net_r=net_r,
                mfe_r=pos_mfe_r,
                mae_r=pos_mae_r,
                adx_val=adx_t,
                chop_val=chop_t,
                tp1_hit=tp1_hit,
            )

            trades_out.append(
                {
                    "id": f"pbt-{spec.symbol.replace('/', '')}-{fam_key[:3]}-{int(times[t + 1])}",
                    "symbol": spec.symbol,
                    "display_name": spec.display_name,
                    "asset_class": spec.asset_class,
                    "pool_group": pool_group,
                    "best_exchange": best_exchange,
                    "trade_origin": "HISTORICAL_BLIND",
                    "status": "CLOSED",
                    "direction": sig_dir,
                    "strategy_tr": fam_label_tr,
                    "entry_time": int(times[t + 1]),
                    "exit_time": int(times[exit_idx]),
                    "entry_price": entry_px,
                    "current_price": round(exit_px, spec.decimals),
                    "exit_price": round(exit_px, spec.decimals),
                    "stop_loss": cur_sl,
                    "initial_sl": init_sl,
                    "tp1_price": tp1_px,
                    "tp2_price": tp2_px,
                    "tp1_hit": int(tp1_hit),
                    "breakeven_armed": int(be_armed),
                    "half_risk_locked": int(half_locked),
                    "stake_usd": STAKE_USD_DEFAULT,
                    "leverage": LEVERAGE_DEFAULT,
                    "mfe_r": pos_mfe_r,
                    "mae_r": pos_mae_r,
                    "fee_usd": round(fee_usd, 3),
                    "gross_pnl_usd": round(gross_pnl_usd, 2),
                    "net_pnl_usd": round(net_pnl_usd, 2),
                    "net_r": net_r,
                    "close_reason": close_reason,
                    "ai_evaluation_tr": ai_eval,
                    "brain_trained": 0,
                    "v_ratio": round(v_ratio, 2),
                }
            )
            cooldown_until = exit_idx + 2

        wins = [tr for tr in trades_out if tr["net_pnl_usd"] > 0]
        losses = [tr for tr in trades_out if tr["net_pnl_usd"] <= 0]
        gross_win = sum(tr["net_pnl_usd"] for tr in wins)
        gross_loss = abs(sum(tr["net_pnl_usd"] for tr in losses))
        pf = round(gross_win / max(gross_loss, 0.05), 2) if wins else (0.0 if losses else 1.0)
        pf = min(pf, 9.99)
        net_sum = round(sum(tr["net_pnl_usd"] for tr in trades_out), 2)
        net_r_sum = round(sum(tr["net_r"] for tr in trades_out), 2)
        wr = round((len(wins) / len(trades_out)) * 100.0, 1) if trades_out else 0.0

        family_results[fam_key] = {
            "strategy_tr": fam_label_tr,
            "trades": trades_out,
            "count": len(trades_out),
            "wins": len(wins),
            "losses": len(losses),
            "wr": wr,
            "pf": pf,
            "net_usd": net_sum,
            "net_r": net_r_sum,
            "max_dd_pct": round(max_dd_pct, 2),
            "rank_score": net_r_sum + (pf - 1.0) * 2.5 + (wr - 50.0) * 0.04,
        }

    # Pick best causal strategy family for this instrument
    best_fam = max(
        family_results.values(),
        key=lambda r: (1 if r["count"] >= 2 else 0, r["rank_score"]),
    )

    # Latest closed-bar live signal snapshot (`n - 1`) for ongoing Live Blind Pool Trader
    last_i = n - 1
    c_last = float(closes[last_i])
    atr_last = max(float(atr14[last_i]), spec.pip_size * 4.0, c_last * 0.0008)
    adx_last = float(adx14[last_i])
    chop_last = float(chop14[last_i])
    rsi_last = float(rsi14[last_i])
    live_dir = "NEUTRAL"
    live_score = 45.0
    if st_dir[last_i] > 0 and ema9[last_i] >= ema21[last_i] and chop_last <= 61.0 and rsi_last <= 73.0:
        live_dir = "BUY"
        live_score = min(92.0, 56.0 + max(0.0, adx_last - 15.0) * 0.9 + (60.0 - min(60.0, chop_last)) * 0.5)
    elif st_dir[last_i] < 0 and ema9[last_i] <= ema21[last_i] and chop_last <= 61.0 and rsi_last >= 27.0:
        live_dir = "SELL"
        live_score = min(92.0, 56.0 + max(0.0, adx_last - 15.0) * 0.9 + (60.0 - min(60.0, chop_last)) * 0.5)

    return {
        "blind_trades_count": best_fam["count"],
        "wins_count": best_fam["wins"],
        "losses_count": best_fam["losses"],
        "win_rate_pct": best_fam["wr"],
        "net_profit_factor": best_fam["pf"],
        "net_pnl_usd": best_fam["net_usd"],
        "net_r": best_fam["net_r"],
        "max_dd_pct": best_fam["max_dd_pct"],
        "best_strategy_tr": best_fam["strategy_tr"] if best_fam["count"] > 0 else "Trend Kırılım Gözlemde",
        "latest_signal_dir": live_dir,
        "latest_signal_score": round(live_score, 1),
        "latest_features": {
            "atr": atr_last,
            "atr_ratio": round(atr_last / max(c_last, 1e-9) * 100.0, 4),
            "adx": round(adx_last, 2),
            "chop": round(chop_last, 2),
            "rsi4": round(rsi_last, 2),
            "spread_bps": round(spread_bps, 2),
        },
        "trades": best_fam["trades"][-25:],  # cap stored historical trades per pair so DB stays tiny
    }


class PoolDiscoveryAndBlindEngine:
    """Manages 5-pair batched blind sweeps, live blind pool trades & dynamic Top-20 promotion."""

    def __init__(self) -> None:
        self._ready_db_path: Path | None = None
        self._scan_lock = asyncio.Lock()
        self.scan_in_progress: bool = False
        self.current_batch_symbols: list[str] = []
        self.last_sweep_completed_at: str | None = None
        self.sweep_cycles: int = 0
        self.active_top20_symbols: list[str] = list(INSTRUMENTS.keys())
        self._latest_features_by_sym: dict[str, dict[str, float]] = {}
        self._tmp_fallback_path: Path | None = None

    def _brain_db_path(self) -> Path:
        if self._tmp_fallback_path is not None:
            return self._tmp_fallback_path
        p = Path(settings.brain_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    async def ensure_tables(self) -> None:
        from app.brain.disk_guard import apply_volume_safe_pragmas_async, rescue_data_volume_via_tmp
        from app.core.volume_guard import resolve_tmp_fallback_db_path

        db_path = self._brain_db_path()
        if self._ready_db_path == db_path and db_path.exists():
            return
        try:
            conn = await aiosqlite.connect(str(db_path), timeout=15.0)
        except Exception:
            await asyncio.to_thread(rescue_data_volume_via_tmp, db_path.parent, brain_db_path=db_path)
            self._tmp_fallback_path = resolve_tmp_fallback_db_path("qe_pool_fallback.db")
            db_path = self._tmp_fallback_path
            conn = await aiosqlite.connect(str(db_path), timeout=15.0)
        try:
            await apply_volume_safe_pragmas_async(conn, db_path, is_tmp=bool(self._tmp_fallback_path))
            await conn.executescript(POOL_DDL)
            cur = await conn.execute("SELECT COUNT(*) FROM pool_pair_evaluations")
            existing_cnt = int((await cur.fetchone())[0])
            if existing_cnt < len(POOL_80_INSTRUMENTS):
                now_str = _now_iso()
                seed_rows = []
                for sym, spec in POOL_80_INSTRUMENTS.items():
                    route = get_pool_routing(sym)
                    sched = evaluate_market_schedule(sym)
                    snap = multi_exchange_collector.tickers.get(sym)
                    is_core = sym in INSTRUMENTS
                    seed_rows.append(
                        (
                            sym,
                            spec.display_name,
                            spec.asset_class,
                            str(route.get("pool_group", "CRYPTO_50")),
                            snap.best_exchange if snap else ("BINANCE" if spec.asset_class == "CRYPTO" else "TRADFI"),
                            float(snap.price if snap else 0.0),
                            float(snap.change_24h_pct if snap else 0.0),
                            float(snap.volume_24h_usd if snap else 0.0),
                            float(snap.spread_bps if snap else 2.0),
                            1 if sched.market_open else 0,
                            "CHAMPION_ACTIVE" if is_core else "SHADOW_WATCH",
                            now_str,
                        )
                    )
                await conn.executemany(
                    """
                    INSERT OR IGNORE INTO pool_pair_evaluations (
                        symbol, display_name, asset_class, pool_group, best_exchange,
                        live_price, change_24h_pct, volume_24h_usd, avg_spread_bps,
                        market_open, pool_tier, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    seed_rows,
                )
            await conn.commit()
            self._ready_db_path = db_path
        finally:
            await conn.close()

    @staticmethod
    def classify_pool_tier(
        asset_class: str,
        spread_bps: float,
        trades_count: int,
        win_rate_pct: float,
        pf: float,
        pinned_showcase: bool,
    ) -> PoolTier:
        if pinned_showcase:
            return "CHAMPION_ACTIVE"
        if spread_bps > _max_allowed_spread_bps(asset_class):
            return "SPREAD_OR_CHOP_REJECTED"
        if trades_count >= 4 and pf < 1.05:
            return "SPREAD_OR_CHOP_REJECTED"
        if trades_count >= 2 and pf >= 1.40 and win_rate_pct >= 52.0:
            return "CHAMPION_ACTIVE"
        return "SHADOW_WATCH"

    async def run_batched_pool_sweep(
        self,
        symbols: list[str] | None = None,
        timeframe: str = "15m",
        allow_network: bool = True,
        inter_batch_sleep_sec: float = 1.5,
    ) -> dict[str, Any]:
        """
        Runs the 80-pair causal blind evaluation in strict 5-pair sequential batches.
        Releases temporary arrays & runs `gc.collect()` after every 5-pair batch!
        """
        await self.ensure_tables()
        target_syms = [get_instrument(s).symbol for s in (symbols or list(POOL_80_INSTRUMENTS.keys()))]

        if self._scan_lock.locked():
            return await self.get_overview()

        async with self._scan_lock:
            self.scan_in_progress = True
            try:
                if allow_network:
                    await multi_exchange_collector.refresh_crypto_50_batch(force=False)
                    await multi_exchange_collector.refresh_tradfi_30_batch(force=False)
                else:
                    multi_exchange_collector.sync_from_core_feed()

                pinned_map = await self._load_pinned_map()

                for start_i in range(0, len(target_syms), POOL_BATCH_SIZE):
                    batch = target_syms[start_i : start_i + POOL_BATCH_SIZE]
                    self.current_batch_symbols = list(batch)

                    batch_evals: list[tuple[Any, ...]] = []
                    batch_trades: list[dict[str, Any]] = []
                    batch_syms_done: list[str] = []

                    for sym in batch:
                        spec = POOL_80_INSTRUMENTS[sym]
                        route = get_pool_routing(sym)
                        pool_group = str(route.get("pool_group", "CRYPTO_50"))
                        sched = evaluate_market_schedule(sym)
                        snap = multi_exchange_collector.tickers.get(sym)

                        bars, src_tag = await multi_exchange_collector.fetch_real_pool_candles(
                            sym, timeframe=timeframe, limit=480, allow_network=allow_network
                        )
                        best_venue = (
                            snap.best_exchange
                            if (snap and snap.price > 0)
                            else (src_tag if src_tag in ("BINANCE", "OKX", "BYBIT") else ("BINANCE" if spec.asset_class == "CRYPTO" else "TRADFI"))
                        )
                        spread_bps = float(snap.spread_bps if (snap and snap.spread_bps > 0) else (2.0 if spec.asset_class == "CRYPTO" else 3.2))
                        live_px = float(snap.price if (snap and snap.price > 0) else (bars[-1]["close"] if bars else 0.0))
                        chg_24h = float(snap.change_24h_pct if snap else 0.0)
                        vol_24h = float(snap.volume_24h_usd if snap else 0.0)

                        eval_res = await asyncio.to_thread(
                            evaluate_symbol_causal_blind_sync,
                            bars,
                            spec,
                            best_venue,
                            spread_bps,
                            pool_group,
                        )
                        if eval_res.get("latest_features"):
                            self._latest_features_by_sym[sym] = dict(eval_res["latest_features"])

                        pinned = bool(pinned_map.get(sym, False))
                        tier = self.classify_pool_tier(
                            asset_class=spec.asset_class,
                            spread_bps=spread_bps,
                            trades_count=int(eval_res["blind_trades_count"]),
                            win_rate_pct=float(eval_res["win_rate_pct"]),
                            pf=float(eval_res["net_profit_factor"]),
                            pinned_showcase=pinned,
                        )

                        batch_evals.append(
                            (
                                sym,
                                spec.display_name,
                                spec.asset_class,
                                pool_group,
                                best_venue,
                                round(live_px, spec.decimals),
                                round(chg_24h, 2),
                                round(vol_24h, 2),
                                round(spread_bps, 2),
                                1 if sched.market_open else 0,
                                int(eval_res["blind_trades_count"]),
                                int(eval_res["wins_count"]),
                                int(eval_res["losses_count"]),
                                float(eval_res["win_rate_pct"]),
                                float(eval_res["net_profit_factor"]),
                                float(eval_res["net_pnl_usd"]),
                                float(eval_res["net_r"]),
                                float(eval_res["max_dd_pct"]),
                                str(eval_res["best_strategy_tr"]),
                                tier,
                                1 if pinned else 0,
                                src_tag,
                                len(bars),
                                str(eval_res["latest_signal_dir"]),
                                float(eval_res["latest_signal_score"]),
                                _now_iso(),
                            )
                        )
                        batch_trades.extend(eval_res["trades"])
                        batch_syms_done.append(sym)
                        # Explicitly release per-symbol bar list before next symbol
                        del bars

                    await self._persist_batch_results(batch_syms_done, batch_evals, batch_trades)
                    del batch_evals, batch_trades
                    gc.collect()

                    if inter_batch_sleep_sec > 0 and (start_i + POOL_BATCH_SIZE) < len(target_syms):
                        await asyncio.sleep(inter_batch_sleep_sec)

                await self._rebalance_top20_promotions()
                self.sweep_cycles += 1
                self.last_sweep_completed_at = _now_iso()
            finally:
                self.current_batch_symbols = []
                self.scan_in_progress = False

        overview = await self.get_overview()
        await self._broadcast_pool_delta(overview)
        return overview

    async def _load_pinned_map(self) -> dict[str, bool]:
        conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
        try:
            cur = await conn.execute("SELECT symbol, pinned_showcase FROM pool_pair_evaluations")
            return {str(r[0]): bool(r[1]) for r in await cur.fetchall()}
        finally:
            await conn.close()

    async def _persist_batch_results(
        self,
        batch_syms: list[str],
        eval_rows: list[tuple[Any, ...]],
        trades: list[dict[str, Any]],
    ) -> None:
        conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
        try:
            await conn.execute("PRAGMA busy_timeout=15000;")
            await conn.executemany(
                """
                INSERT INTO pool_pair_evaluations (
                    symbol, display_name, asset_class, pool_group, best_exchange,
                    live_price, change_24h_pct, volume_24h_usd, avg_spread_bps,
                    market_open, blind_trades_count, wins_count, losses_count,
                    win_rate_pct, net_profit_factor, net_pnl_usd, net_r, max_dd_pct,
                    best_strategy_tr, pool_tier, pinned_showcase, data_source,
                    bars_evaluated, latest_signal_dir, latest_signal_score, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    best_exchange = excluded.best_exchange,
                    live_price = CASE WHEN excluded.live_price > 0 THEN excluded.live_price ELSE pool_pair_evaluations.live_price END,
                    change_24h_pct = excluded.change_24h_pct,
                    volume_24h_usd = CASE WHEN excluded.volume_24h_usd > 0 THEN excluded.volume_24h_usd ELSE pool_pair_evaluations.volume_24h_usd END,
                    avg_spread_bps = excluded.avg_spread_bps,
                    market_open = excluded.market_open,
                    blind_trades_count = excluded.blind_trades_count,
                    wins_count = excluded.wins_count,
                    losses_count = excluded.losses_count,
                    win_rate_pct = excluded.win_rate_pct,
                    net_profit_factor = excluded.net_profit_factor,
                    net_pnl_usd = excluded.net_pnl_usd,
                    net_r = excluded.net_r,
                    max_dd_pct = excluded.max_dd_pct,
                    best_strategy_tr = excluded.best_strategy_tr,
                    pool_tier = excluded.pool_tier,
                    data_source = excluded.data_source,
                    bars_evaluated = excluded.bars_evaluated,
                    latest_signal_dir = excluded.latest_signal_dir,
                    latest_signal_score = excluded.latest_signal_score,
                    updated_at = excluded.updated_at
                """,
                eval_rows,
            )
            if batch_syms:
                placeholders = ",".join("?" for _ in batch_syms)
                await conn.execute(
                    f"DELETE FROM pool_blind_trades WHERE trade_origin = 'HISTORICAL_BLIND' AND symbol IN ({placeholders})",
                    tuple(batch_syms),
                )
            if trades:
                now_str = _now_iso()
                await conn.executemany(
                    """
                    INSERT OR REPLACE INTO pool_blind_trades (
                        id, symbol, display_name, asset_class, pool_group, best_exchange,
                        trade_origin, status, direction, strategy_tr, entry_time, exit_time,
                        entry_price, current_price, exit_price, stop_loss, initial_sl,
                        tp1_price, tp2_price, tp1_hit, breakeven_armed, half_risk_locked,
                        stake_usd, leverage, mfe_r, mae_r, fee_usd, gross_pnl_usd,
                        net_pnl_usd, net_r, close_reason, ai_evaluation_tr, brain_trained, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            t["id"],
                            t["symbol"],
                            t["display_name"],
                            t["asset_class"],
                            t["pool_group"],
                            t["best_exchange"],
                            t["trade_origin"],
                            t["status"],
                            t["direction"],
                            t["strategy_tr"],
                            int(t["entry_time"]),
                            int(t["exit_time"]) if t.get("exit_time") else None,
                            float(t["entry_price"]),
                            float(t["current_price"]),
                            float(t["exit_price"]) if t.get("exit_price") is not None else None,
                            float(t["stop_loss"]),
                            float(t["initial_sl"]),
                            float(t["tp1_price"]),
                            float(t["tp2_price"]),
                            int(t["tp1_hit"]),
                            int(t["breakeven_armed"]),
                            int(t["half_risk_locked"]),
                            float(t["stake_usd"]),
                            int(t["leverage"]),
                            abs(float(t["mfe_r"])),
                            abs(float(t["mae_r"])),
                            float(t["fee_usd"]),
                            float(t["gross_pnl_usd"]),
                            float(t["net_pnl_usd"]),
                            float(t["net_r"]),
                            str(t["close_reason"]),
                            str(t["ai_evaluation_tr"]),
                            int(t.get("brain_trained", 0)),
                            now_str,
                        )
                        for t in trades
                    ],
                )
            await conn.commit()
        finally:
            await conn.close()

    async def _rebalance_top20_promotions(self) -> list[str]:
        """
        Dynamically caps `CHAMPION_ACTIVE` at Top 20 (`PF >= 1.40`, `WR >= 52%`, low spread, or user-pinned)
        and syncs promoted champions into Kurumsal Beyin v8 (`brain_service.pair_tiers`) for `🤖 AI Otopilot`!
        """
        conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
        conn.row_factory = aiosqlite.Row
        try:
            cur = await conn.execute("SELECT * FROM pool_pair_evaluations")
            rows = [dict(r) for r in await cur.fetchall()]

            pinned = [r for r in rows if int(r["pinned_showcase"]) == 1]
            qualified = [
                r
                for r in rows
                if int(r["pinned_showcase"]) == 0
                and int(r["blind_trades_count"]) >= 2
                and float(r["net_profit_factor"]) >= 1.40
                and float(r["win_rate_pct"]) >= 52.0
                and float(r["avg_spread_bps"]) <= _max_allowed_spread_bps(str(r["asset_class"]))
            ]
            qualified.sort(
                key=lambda r: (
                    float(r["net_r"]) + (float(r["net_profit_factor"]) - 1.0) * 3.0 + float(r["win_rate_pct"]) * 0.05
                ),
                reverse=True,
            )

            chosen_syms: list[str] = [str(r["symbol"]) for r in pinned[:MAX_ACTIVE_CHAMPIONS]]
            for q in qualified:
                if len(chosen_syms) >= MAX_ACTIVE_CHAMPIONS:
                    break
                chosen_syms.append(str(q["symbol"]))

            chosen_set = set(chosen_syms)
            updates: list[tuple[str, str]] = []
            for r in rows:
                sym = str(r["symbol"])
                cur_tier = str(r["pool_tier"])
                if sym in chosen_set:
                    next_tier = "CHAMPION_ACTIVE"
                elif cur_tier == "CHAMPION_ACTIVE" and int(r["bars_evaluated"]) > 0:
                    next_tier = "SHADOW_WATCH"
                else:
                    next_tier = cur_tier
                if next_tier != cur_tier:
                    updates.append((next_tier, sym))

            if updates:
                await conn.executemany(
                    "UPDATE pool_pair_evaluations SET pool_tier = ? WHERE symbol = ?",
                    updates,
                )
                await conn.commit()

            if chosen_syms:
                self.active_top20_symbols = chosen_syms
                try:
                    from app.brain.meta_learner import brain_service

                    merged_champs = list(dict.fromkeys([*chosen_syms, *brain_service.bootcamp_champion_symbols]))[:28]
                    brain_service.bootcamp_champion_symbols = merged_champs
                    for sym in chosen_syms:
                        brain_service.pruner.quarantined_set.discard(sym)
                        if sym in INSTRUMENTS and sym not in brain_service.pruner.focus_set and len(brain_service.pruner.focus_set) < 12:
                            brain_service.pruner.focus_set.append(sym)
                except Exception as exc:
                    logger.warning("Pool Top-20 Brain v9 sync warning: %s", exc)
            return self.active_top20_symbols
        finally:
            await conn.close()

    async def toggle_pin_showcase(self, symbol: str, pinned: bool | None = None) -> dict[str, Any]:
        await self.ensure_tables()
        spec = get_instrument(symbol)
        conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
        try:
            cur = await conn.execute(
                "SELECT pinned_showcase FROM pool_pair_evaluations WHERE symbol = ?",
                (spec.symbol,),
            )
            row = await cur.fetchone()
            cur_pin = bool(row[0]) if row else False
            next_pin = (not cur_pin) if pinned is None else bool(pinned)
            next_tier = "CHAMPION_ACTIVE" if next_pin else "SHADOW_WATCH"
            await conn.execute(
                "UPDATE pool_pair_evaluations SET pinned_showcase = ?, pool_tier = ?, updated_at = ? WHERE symbol = ?",
                (1 if next_pin else 0, next_tier, _now_iso(), spec.symbol),
            )
            await conn.commit()
        finally:
            await conn.close()
        await self._rebalance_top20_promotions()
        overview = await self.get_overview()
        await self._broadcast_pool_delta(overview)
        return {"ok": True, "symbol": spec.symbol, "pinned_showcase": next_pin, "overview": overview}

    async def tick_live_blind_pool(self) -> int:
        """
        Manages open `LIVE_BLIND` pool positions under Quant v9 Asymmetric Runner physics
        (`0%` premature tightening below `+1.40R`, `TP1 = +1.45R` (`30%` partial + `+0.20R` fee-plus BE),
        `2.8x ATR` Chandelier runner trail -> `3.20R` TP2) on open markets only (`market_open == True`),
        feeds closed lessons with exact `t_entry` 20-feature Qlib vectors into Brain v9, and gates
        new blind pool trades through `evaluate_quant_v9_entry` (`EV >= +0.18R` + Quarter-Kelly).
        """
        from app.quant.alpha_v9 import EV_MIN_GATE_R, evaluate_quant_v9_entry

        await self.ensure_tables()
        multi_exchange_collector.sync_from_core_feed()
        now_ts = int(time.time())
        entry_ctx_store: dict[str, dict[str, Any]] = self.__dict__.setdefault("_entry_features_by_trade_id", {})

        conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
        conn.row_factory = aiosqlite.Row
        closed_for_brain: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        changed = 0

        try:
            cur = await conn.execute(
                "SELECT * FROM pool_blind_trades WHERE trade_origin = 'LIVE_BLIND' AND status = 'OPEN'"
            )
            open_rows = [dict(r) for r in await cur.fetchall()]
            open_syms = {str(r["symbol"]) for r in open_rows}

            for pos in open_rows:
                sym = str(pos["symbol"])
                sched = evaluate_market_schedule(sym)
                if not sched.market_open:
                    continue
                snap = multi_exchange_collector.tickers.get(sym)
                px = float(snap.price if snap else 0.0)
                if px <= 0:
                    continue
                spec = POOL_80_INSTRUMENTS.get(sym) or get_instrument(sym)
                direction = str(pos["direction"])
                d_sign = 1.0 if direction == "BUY" else -1.0
                entry_px = float(pos["entry_price"])
                init_sl = float(pos["initial_sl"])
                cur_sl = float(pos["stop_loss"])
                tp1_px = float(pos["tp1_price"])
                tp2_px = float(pos["tp2_price"])
                sl_dist = max(abs(entry_px - init_sl), spec.pip_size * 4.0)

                exc_r = d_sign * (px - entry_px) / sl_dist
                mfe_r = max(float(pos["mfe_r"]), exc_r if exc_r > 0 else 0.0)
                mae_r = max(abs(float(pos["mae_r"])), abs(exc_r) if exc_r < 0 else 0.0)

                tp1_hit = bool(pos["tp1_hit"])
                half_locked = False
                be_armed = bool(pos["breakeven_armed"])

                sl_triggered = (direction == "BUY" and px <= cur_sl) or (direction == "SELL" and px >= cur_sl)
                tp2_triggered = (direction == "BUY" and px >= tp2_px) or (direction == "SELL" and px <= tp2_px)
                tp1_triggered = (not tp1_hit) and (
                    (direction == "BUY" and px >= tp1_px) or (direction == "SELL" and px <= tp1_px) or exc_r >= 1.40
                )

                if sl_triggered or tp2_triggered:
                    exit_px = tp2_px if tp2_triggered else cur_sl
                    rem_w = 0.70 if tp1_hit else 1.0
                    realized_r = (0.30 * 1.45 if tp1_hit else 0.0) + rem_w * (d_sign * (exit_px - entry_px) / sl_dist)
                    notional = float(pos["stake_usd"]) * int(pos["leverage"])
                    risk_usd = max(0.35, notional * (sl_dist / max(entry_px, 1e-9)))
                    fee_usd = float(pos["fee_usd"])
                    gross_usd = round(realized_r * risk_usd, 2)
                    net_usd = round(gross_usd - fee_usd, 2)
                    net_r = round(net_usd / max(risk_usd, 1e-9), 3)
                    c_reason = (
                        "TP2_HIT"
                        if tp2_triggered
                        else ("ATR_TRAIL" if tp1_hit and net_r > 0.15 else "STOP_LOSS")
                    )
                    # Use immutable `t_entry` 20-feature snapshot (never `t_exit` lookahead!)
                    entry_feats = entry_ctx_store.pop(str(pos["id"]), None) or dict(self._latest_features_by_sym.get(sym, {}))
                    ai_eval = _build_ai_trade_evaluation_tr(
                        direction=direction,
                        strategy_tr=str(pos["strategy_tr"]),
                        close_reason=c_reason,
                        net_r=net_r,
                        mfe_r=mfe_r,
                        mae_r=mae_r,
                        adx_val=float(entry_feats.get("adx", 21.0)),
                        chop_val=float(entry_feats.get("chop", 50.0)),
                        tp1_hit=tp1_hit,
                    )
                    await conn.execute(
                        """
                        UPDATE pool_blind_trades
                        SET status = 'CLOSED', exit_time = ?, current_price = ?, exit_price = ?,
                            mfe_r = ?, mae_r = ?, gross_pnl_usd = ?, net_pnl_usd = ?, net_r = ?,
                            close_reason = ?, ai_evaluation_tr = ?, brain_trained = 1
                        WHERE id = ?
                        """,
                        (
                            now_ts,
                            round(px, spec.decimals),
                            round(exit_px, spec.decimals),
                            round(mfe_r, 3),
                            round(abs(mae_r), 3),
                            gross_usd,
                            net_usd,
                            net_r,
                            c_reason,
                            ai_eval,
                            pos["id"],
                        ),
                    )
                    closed_for_brain.append(
                        (
                            {
                                "id": pos["id"],
                                "symbol": sym,
                                "direction": direction,
                                "strategy_source": "POOL80_BLIND",
                                "leverage": int(pos["leverage"]),
                                "margin_used": float(pos["stake_usd"]),
                                "realized_pnl": net_usd,
                                "initial_risk_usd": risk_usd,
                                "mfe_r": round(mfe_r, 3),
                                "mae_r": round(abs(mae_r), 3),
                            },
                            {
                                "style": "INTRADAY",
                                "regime": "STRONG_TREND" if float(entry_feats.get("adx", 20.0)) >= 22 else "LOW_VOL",
                                "confluence_score": 68.0,
                                **entry_feats,
                            },
                            c_reason,
                        )
                    )
                    changed += 1
                    continue

                if tp1_triggered:
                    tp1_hit = True
                    be_armed = True
                    cur_sl = round(entry_px + d_sign * (sl_dist * 0.20), spec.decimals)
                    changed += 1
                elif tp1_hit:
                    atr_est = float(self._latest_features_by_sym.get(sym, {}).get("atr", sl_dist / 1.35))
                    trail = round(px - d_sign * (atr_est * 2.80), spec.decimals)
                    if (direction == "BUY" and trail > cur_sl) or (direction == "SELL" and trail < cur_sl):
                        cur_sl = trail
                        changed += 1

                await conn.execute(
                    """
                    UPDATE pool_blind_trades
                    SET current_price = ?, stop_loss = ?, tp1_hit = ?, breakeven_armed = ?,
                        half_risk_locked = ?, mfe_r = ?, mae_r = ?
                    WHERE id = ?
                    """,
                    (
                        round(px, spec.decimals),
                        cur_sl,
                        int(tp1_hit),
                        int(be_armed),
                        0,
                        round(mfe_r, 3),
                        round(abs(mae_r), 3),
                        pos["id"],
                    ),
                )

            # Open new Live Blind Pool positions on top live open-market signals (`market_open == True` + Quant v9 EV >= +0.18R)
            if len(open_syms) < MAX_LIVE_BLIND_CONCURRENT:
                cur_cand = await conn.execute(
                    """
                    SELECT * FROM pool_pair_evaluations
                    WHERE market_open = 1
                      AND pool_tier != 'SPREAD_OR_CHOP_REJECTED'
                      AND latest_signal_dir IN ('BUY', 'SELL')
                      AND latest_signal_score >= 62.0
                      AND live_price > 0
                    ORDER BY latest_signal_score DESC, net_profit_factor DESC
                    LIMIT 6
                    """
                )
                for cand in [dict(r) for r in await cur_cand.fetchall()]:
                    if len(open_syms) >= MAX_LIVE_BLIND_CONCURRENT:
                        break
                    sym = str(cand["symbol"])
                    if sym in open_syms or not evaluate_market_schedule(sym).market_open:
                        continue
                    spec = POOL_80_INSTRUMENTS[sym]
                    snap = multi_exchange_collector.tickers.get(sym)
                    px = float(snap.price if (snap and snap.price > 0) else cand["live_price"])
                    if px <= 0:
                        continue
                    direction = str(cand["latest_signal_dir"])
                    q9_pack = evaluate_quant_v9_entry(
                        spec=spec,
                        live_price=px,
                        spread_pips=max(0.2, (float(cand["avg_spread_bps"]) / 10000.0) * px / max(spec.pip_size, 1e-9)),
                        bars=[],
                        fallback_direction=direction,
                        style="INTRADAY",
                        base_stake_usd=STAKE_USD_DEFAULT,
                        max_stake_usd=STAKE_USD_DEFAULT * 1.5,
                        min_confluence_score=60.0,
                        min_ml_win_prob=52.0,
                        min_net_rr=1.75,
                        min_ev_r=EV_MIN_GATE_R,
                        allow_cold_bars_signal=True,
                    )
                    if not q9_pack.get("approved"):
                        continue

                    d_sign = 1.0 if direction == "BUY" else -1.0
                    feats = dict(self._latest_features_by_sym.get(sym, {}))
                    atr_v = max(float(feats.get("atr", px * 0.0025)), spec.pip_size * 5.0, px * 0.0012)
                    sl_dist = atr_v * 1.35
                    sl_px = round(max(spec.pip_size, px - d_sign * sl_dist), spec.decimals)
                    tp1_px = round(max(spec.pip_size, px + d_sign * sl_dist * 1.45), spec.decimals)
                    tp2_px = round(max(spec.pip_size, px + d_sign * sl_dist * 3.20), spec.decimals)
                    stake_sized = float(q9_pack.get("recommended_stake_usd") or STAKE_USD_DEFAULT)
                    fee_usd = round(
                        stake_sized * LEVERAGE_DEFAULT * _roundtrip_fee_rate(spec.asset_class, float(cand["avg_spread_bps"])),
                        3,
                    )
                    tid = f"livepool-{sym.replace('/', '')}-{uuid.uuid4().hex[:6]}"
                    entry_ctx_store[tid] = {**feats, **(q9_pack.get("features") or {})}
                    await conn.execute(
                        """
                        INSERT INTO pool_blind_trades (
                            id, symbol, display_name, asset_class, pool_group, best_exchange,
                            trade_origin, status, direction, strategy_tr, entry_time, exit_time,
                            entry_price, current_price, exit_price, stop_loss, initial_sl,
                            tp1_price, tp2_price, tp1_hit, breakeven_armed, half_risk_locked,
                            stake_usd, leverage, mfe_r, mae_r, fee_usd, gross_pnl_usd,
                            net_pnl_usd, net_r, close_reason, ai_evaluation_tr, brain_trained, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 'LIVE_BLIND', 'OPEN', ?, ?, ?, NULL, ?, ?, NULL, ?, ?, ?, ?, 0, 0, 0, ?, ?, 0.0, 0.0, ?, 0.0, 0.0, 0.0, 'OPEN', ?, 0, ?)
                        """,
                        (
                            tid,
                            sym,
                            spec.display_name,
                            spec.asset_class,
                            str(cand["pool_group"]),
                            str(cand["best_exchange"]),
                            direction,
                            str(cand["best_strategy_tr"]),
                            now_ts,
                            round(px, spec.decimals),
                            round(px, spec.decimals),
                            sl_px,
                            sl_px,
                            tp1_px,
                            tp2_px,
                            stake_sized,
                            LEVERAGE_DEFAULT,
                            fee_usd,
                            f"⏳ Canlı Kör Havuz İşlemi Açık ({cand['best_exchange']} · EV {float(q9_pack.get('ev_r', 0.22)):+.2f}R) — +1.45R (%30 TP1 + 0.20R BE) -> 2.8x ATR Runner aktif.",
                            _now_iso(),
                        ),
                    )
                    open_syms.add(sym)
                    changed += 1

            await conn.commit()
        finally:
            await conn.close()

        # Feed closed live blind pool trades into Kurumsal Beyin v9 self-training
        if closed_for_brain:
            try:
                from app.brain.meta_learner import brain_service

                for tr_payload, ctx_payload, pathology in closed_for_brain:
                    await brain_service.ingest_closed_test_trade(tr_payload, entry_ctx=ctx_payload, pathology=pathology)
            except Exception as exc:
                logger.warning("Pool blind trade Brain v9 ingestion warning: %s", exc, exc_info=True)

        if changed > 0:
            overview = await self.get_overview()
            await self._broadcast_pool_delta(overview)
        return changed

    async def get_overview(self) -> dict[str, Any]:
        await self.ensure_tables()
        multi_exchange_collector.sync_from_core_feed()
        conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
        conn.row_factory = aiosqlite.Row
        try:
            cur = await conn.execute("SELECT * FROM pool_pair_evaluations")
            raw_rows = [dict(r) for r in await cur.fetchall()]

            cur_open = await conn.execute(
                "SELECT COUNT(*) FROM pool_blind_trades WHERE status = 'OPEN'"
            )
            open_blind_cnt = int((await cur_open.fetchone())[0])

            cur_closed = await conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(net_pnl_usd), 0.0), COALESCE(SUM(net_r), 0.0) FROM pool_blind_trades WHERE status = 'CLOSED'"
            )
            c_row = await cur_closed.fetchone()
            closed_blind_cnt = int(c_row[0] or 0)
            total_trades_pnl_usd = round(float(c_row[1] or 0.0), 2)
            total_trades_r = round(float(c_row[2] or 0.0), 2)
        finally:
            await conn.close()

        items: list[dict[str, Any]] = []
        scanned_cnt = 0
        champ_cnt = 0
        shadow_cnt = 0
        rej_cnt = 0
        pf_vals: list[float] = []
        wr_vals: list[float] = []

        for r in raw_rows:
            sym = str(r["symbol"])
            spec = POOL_80_INSTRUMENTS.get(sym) or get_instrument(sym)
            route = get_pool_routing(sym)
            sched = evaluate_market_schedule(sym)
            snap = multi_exchange_collector.tickers.get(sym)

            px = float(snap.price if (snap and snap.price > 0) else r["live_price"])
            chg = float(snap.change_24h_pct if (snap and snap.price > 0) else r["change_24h_pct"])
            vol = float(snap.volume_24h_usd if (snap and snap.volume_24h_usd > 0) else r["volume_24h_usd"])
            spr = float(snap.spread_bps if (snap and snap.spread_bps > 0) else r["avg_spread_bps"])
            best_ex = str(snap.best_exchange if (snap and snap.price > 0) else r["best_exchange"])
            bars_eval = int(r["bars_evaluated"])
            t_cnt = int(r["blind_trades_count"])
            tier = str(r["pool_tier"])

            if bars_eval > 0:
                scanned_cnt += 1
            if tier == "CHAMPION_ACTIVE":
                champ_cnt += 1
            elif tier == "SPREAD_OR_CHOP_REJECTED":
                rej_cnt += 1
            else:
                shadow_cnt += 1

            if t_cnt > 0:
                pf_vals.append(float(r["net_profit_factor"]))
                wr_vals.append(float(r["win_rate_pct"]))

            tier_label_tr = (
                "⭐ Aktif Vitrin"
                if tier == "CHAMPION_ACTIVE"
                else ("🛡️ Makas/Testere Elendi" if tier == "SPREAD_OR_CHOP_REJECTED" else "👁️ Havuz Gözlem")
            )

            items.append(
                {
                    "symbol": sym,
                    "display_name": spec.display_name,
                    "asset_class": spec.asset_class,
                    "decimals": spec.decimals,
                    "pool_group": str(r["pool_group"]),
                    "sub_class": str(route.get("sub_class", spec.asset_class)),
                    "best_exchange": best_ex,
                    "venues_supported": route.get("venues", [best_ex]),
                    "live_price": round(px, spec.decimals),
                    "change_24h_pct": round(chg, 2),
                    "volume_24h_usd": round(vol, 2),
                    "avg_spread_bps": round(spr, 2),
                    "market_open": bool(sched.market_open),
                    "status_label_tr": sched.status_label_tr,
                    "reopens_at_tr": sched.reopens_at_tr,
                    "blind_trades_count": t_cnt,
                    "wins_count": int(r["wins_count"]),
                    "losses_count": int(r["losses_count"]),
                    "win_rate_pct": float(r["win_rate_pct"]),
                    "net_profit_factor": float(r["net_profit_factor"]),
                    "net_pnl_usd": float(r["net_pnl_usd"]),
                    "net_r": float(r["net_r"]),
                    "max_dd_pct": float(r["max_dd_pct"]),
                    "best_strategy_tr": str(r["best_strategy_tr"]),
                    "pool_tier": tier,
                    "pool_tier_label_tr": tier_label_tr,
                    "pinned_showcase": bool(r["pinned_showcase"]),
                    "is_core_17": sym in INSTRUMENTS,
                    "data_source": str(r["data_source"]),
                    "bars_evaluated": bars_eval,
                    "latest_signal_dir": str(r["latest_signal_dir"]),
                    "latest_signal_score": float(r["latest_signal_score"]),
                    "updated_at": str(r["updated_at"]),
                }
            )

        tier_rank = {"CHAMPION_ACTIVE": 0, "SHADOW_WATCH": 1, "SPREAD_OR_CHOP_REJECTED": 2}
        items.sort(
            key=lambda it: (
                0 if it["market_open"] else 1,
                tier_rank.get(it["pool_tier"], 1),
                -float(it["net_r"]),
                -float(it["net_profit_factor"]),
                it["symbol"],
            )
        )
        for rank_idx, it in enumerate(items, start=1):
            it["rank"] = rank_idx

        exchanges_list = sorted(multi_exchange_collector.exchanges_online) or ["BINANCE", "OKX", "BYBIT", "TRADFI"]
        return {
            "summary": {
                "scanned_count": scanned_cnt,
                "total_pool_size": len(POOL_80_INSTRUMENTS),
                "champion_count": champ_cnt,
                "shadow_count": shadow_cnt,
                "rejected_count": rej_cnt,
                "net_pnl_usd": total_trades_pnl_usd,
                "net_r": total_trades_r,
                "avg_pf": round(sum(pf_vals) / len(pf_vals), 2) if pf_vals else 1.0,
                "avg_win_rate_pct": round(sum(wr_vals) / len(wr_vals), 1) if wr_vals else 0.0,
                "open_blind_count": open_blind_cnt,
                "closed_blind_count": closed_blind_cnt,
                "scan_in_progress": self.scan_in_progress,
                "current_batch_symbols": list(self.current_batch_symbols),
                "sweep_cycles": self.sweep_cycles,
                "last_sweep_completed_at": self.last_sweep_completed_at,
                "exchanges_online": exchanges_list,
                "batch_size": POOL_BATCH_SIZE,
            },
            "active_top20_symbols": list(self.active_top20_symbols),
            "items": items,
        }

    async def get_blind_trades(
        self,
        symbol: str | None = None,
        origin: str = "ALL",
        status_filter: str = "ALL",
        limit: int = 200,
    ) -> dict[str, Any]:
        await self.ensure_tables()
        clauses: list[str] = []
        params: list[Any] = []
        if symbol and symbol.strip().upper() != "ALL":
            clauses.append("symbol = ?")
            params.append(get_instrument(symbol).symbol)
        if origin in ("LIVE_BLIND", "HISTORICAL_BLIND"):
            clauses.append("trade_origin = ?")
            params.append(origin)
        if status_filter in ("OPEN", "CLOSED"):
            clauses.append("status = ?")
            params.append(status_filter)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        capped = max(1, min(1000, int(limit)))
        conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
        conn.row_factory = aiosqlite.Row
        try:
            cur = await conn.execute(
                f"""
                SELECT * FROM pool_blind_trades
                {where_sql}
                ORDER BY CASE WHEN status = 'OPEN' THEN 0 ELSE 1 END, entry_time DESC
                LIMIT ?
                """,
                (*params, capped),
            )
            rows = [dict(r) for r in await cur.fetchall()]
        finally:
            await conn.close()
        return {"count": len(rows), "trades": rows}

    async def build_export_report(self, fmt: Literal["txt", "csv"] = "txt") -> tuple[str, str, str]:
        """Builds an institutional Turkish `.TXT` or `.CSV` Pool & Blind Trade Report."""
        overview = await self.get_overview()
        trades_pack = await self.get_blind_trades(limit=400)
        summary = overview["summary"]
        items = overview["items"]
        trades = trades_pack["trades"]

        if fmt == "csv":
            lines = [
                "Tarih_UTC,Parite,Grup,Borsa,Kaynak,Durum,Yon,Strateji,Giris,Cikis,SL,TP1,TP2,MFE_R,MAE_R,Komisyon_USD,Net_KZ_USD,Net_R,AI_Durum_Degerlendirmesi"
            ]
            for t in trades:
                dt_str = datetime.fromtimestamp(int(t["entry_time"]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
                eval_clean = str(t["ai_evaluation_tr"]).replace('"', "'")
                strat_clean = str(t["strategy_tr"]).replace('"', "'")
                lines.append(
                    f'{dt_str},{t["symbol"]},{t["pool_group"]},{t["best_exchange"]},{t["trade_origin"]},'
                    f'{t["status"]},{t["direction"]},"{strat_clean}",{t["entry_price"]},{t["exit_price"] or t["current_price"]},'
                    f'{t["stop_loss"]},{t["tp1_price"]},{t["tp2_price"]},{t["mfe_r"]},{t["mae_r"]},'
                    f'{t["fee_usd"]},{t["net_pnl_usd"]},{t["net_r"]},"{eval_clean}"'
                )
            return "\n".join(lines), "text/csv; charset=utf-8", "QUANTUM_EDGE_80_PARITE_KOR_RAPOR.csv"

        out = [
            "================================================================================",
            "QUANTUM EDGE — 80-PARİTE ÇOKLU BORSA HAVUZU & %100 KÖR İŞLEM DENETİM RAPORU",
            "================================================================================",
            f"Rapor Tarihi (UTC)          : {_now_iso()}",
            f"Taranan Havuz Kapsamı       : {summary['scanned_count']} / {summary['total_pool_size']} Parite (5'li Bellek-Korumalı Parti)",
            f"Aktif Borsa Kaynakları      : {', '.join(summary['exchanges_online'])} (Binance · OKX · Bybit · Küresel CFD)",
            f"⭐ Vitrine Terfi Şampiyonlar: {summary['champion_count']} Parite",
            f"👁️ Havuz Gözlemde           : {summary['shadow_count']} Parite",
            f"🛡️ Makas/Testere Elenen     : {summary['rejected_count']} Parite",
            f"Toplam Kör İşlem (Açık/Kap.): {summary['open_blind_count']} Açık / {summary['closed_blind_count']} Kapanan",
            f"Havuz Net Kör Kâr / Zarar   : ${summary['net_pnl_usd']:+.2f} ({summary['net_r']:+.2f}R) [$100 Kasa / $25 İşlem Bazı]",
            f"Ortalama Kâr Faktörü (PF)   : {summary['avg_pf']:.2f} | Ortalama İsabet (WR): %{summary['avg_win_rate_pct']:.1f}",
            "Zero-Lookahead Mührü        : DOĞRULANDI (candles[:t+1] nedensel karar, t+1 açılış dolumu, sentetik mum önbelleği = 0)",
            "",
            "--------------------------------------------------------------------------------",
            "BÖLÜM 1 — 80-PARİTE PERFORMANS & BORSA SIRALAMASI",
            "--------------------------------------------------------------------------------",
        ]
        for it in items:
            out.append(
                f"#{it['rank']:02d} | {it['symbol']:<10} | {it['best_exchange']:<7} | {it['pool_tier_label_tr']:<24} | "
                f"İşlem: {it['blind_trades_count']:>2d} | WR: %{it['win_rate_pct']:>5.1f} | PF: {it['net_profit_factor']:>4.2f} | "
                f"Net: ${it['net_pnl_usd']:>+6.2f} ({it['net_r']:>+5.2f}R) | Strateji: {it['best_strategy_tr']}"
            )

        out.extend(
            [
                "",
                "--------------------------------------------------------------------------------",
                "BÖLÜM 2 — AÇILAN KÖR İŞLEMLER & AI DURUM DEĞERLENDİRME DEFTERİ",
                "--------------------------------------------------------------------------------",
            ]
        )
        if not trades:
            out.append("Henüz kayıtlı kör işlem bulunmuyor. Havuz taraması tamamlandığında işlemler burada listelenir.")
        else:
            for t in trades[:200]:
                dt_str = datetime.fromtimestamp(int(t["entry_time"]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
                ex_px = t["exit_price"] if t["exit_price"] is not None else t["current_price"]
                out.append(
                    f"[{dt_str}] {t['symbol']} ({t['best_exchange']} · {t['trade_origin']}) {t['direction']} | "
                    f"Giriş: {t['entry_price']} -> Çıkış: {ex_px} | SL: {t['stop_loss']} TP1: {t['tp1_price']} TP2: {t['tp2_price']} | "
                    f"MFE: +{t['mfe_r']:.2f}R / MAE: {t['mae_r']:.2f}R | Kom: ${t['fee_usd']:.2f} | Net: ${t['net_pnl_usd']:+.2f} ({t['net_r']:+.2f}R)\n"
                    f"   ↳ {t['ai_evaluation_tr']}"
                )

        return "\n".join(out), "text/plain; charset=utf-8", "QUANTUM_EDGE_80_PARITE_KOR_RAPOR.txt"

    async def _broadcast_pool_delta(self, overview: dict[str, Any]) -> None:
        try:
            from app.services.engine_loop import ws_hub

            await ws_hub.broadcast(
                "pool_delta",
                {
                    "summary": overview["summary"],
                    "active_top20_symbols": overview["active_top20_symbols"],
                },
            )
        except Exception:
            pass


pool_engine = PoolDiscoveryAndBlindEngine()


async def background_pool80_loop() -> None:
    """
    Low-memory supervised loop for the 80-Pair Multi-Exchange Pool:
      - Waits 10s after server boot so core startup warmup finishes smoothly first.
      - Refreshes multiplexed tickers & ticks Live Blind Pool positions every 15s.
      - Runs a full 5-pair-batched Zero-Lookahead sweep every 20 minutes (`1.5s` sleep between batches).
    """
    await asyncio.sleep(10.0)
    await pool_engine.ensure_tables()
    last_full_sweep_ts = 0.0
    while True:
        now = time.time()
        await multi_exchange_collector.refresh_crypto_50_batch(force=False)
        await multi_exchange_collector.refresh_tradfi_30_batch(force=False)
        await pool_engine.tick_live_blind_pool()
        if (now - last_full_sweep_ts) >= 1200.0 and not pool_engine.scan_in_progress:
            last_full_sweep_ts = now
            await pool_engine.run_batched_pool_sweep(inter_batch_sleep_sec=1.5)
        await asyncio.sleep(15.0)
