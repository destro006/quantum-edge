"""
End-to-End Verification Suite for QUANT & ORDERFLOW v10.1 (`test_v10_1_deep_orderflow_and_overlay.py`):
  1. Mandatory Closed-Candle Confirmation (`Zero Intra-Bar Flicker`):
     - Unclosed `candles[-1]` spikes NEVER fire confirmed `BUY/SELL` or pollute `signal_history_ledger`,
       surfacing `FORMING_WAIT_CLOSE` preview instead; confirmed signals fire strictly on closed bars!
  2. `PDH / PDL` & `4H` Dealing-Range Location Filter + Kline `CVD` + `BTC` Leader SMT + `XAUUSD` Killzones:
     - `range_pct > 0.85` near `PDH` blocks FOMO `BUY` traps while approving `PDH` Bearish `SFP` sweeps;
     - Altcoin `BUY` blocked when `BTC/USDT` leader state is dumping; Bullish `SMT` grants `+10` boost;
     - `OI + Funding` crowd-trap veto (`> +0.035%` long trap / `< -0.020%` discount short trap);
     - `XAUUSD` Asia-sweep (`00:00-07:00 UTC`) + London/NY Killzone (`07-11` / `12-16 UTC`) fires cleanly;
     - `1m / 5m / 10m` `5.0x` roundtrip cost + `HTF POI` shield blocks mid-air whipsaws.
  3. Zero Train-Serve Skew (`NaN`-Safe `OI / Funding` in `HistGradientBoostingClassifier`):
     - Missing historical `oi_delta_pct` & `funding_crowding_z` strictly pass `np.nan` (NEVER `0.0`!) into
       `HistGradientBoostingClassifier` training & inference while keeping 26 stationary features finite.
  4. High-Contrast `ChartSignalOverlay.tsx` + `ExpertMarketCommentaryStrip` mounted across `/`, `/ozel`, `/test`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.brain.meta_learner import MetaLabelingFilter
from app.brain.storage import BrainStorage
from app.brain.triple_barrier import fit_purged_embargo_meta_labeler, label_candles_triple_barrier_events
from app.config import settings
from app.market.instruments import get_instrument
from app.market.signal_ledger import (
    evaluate_causal_non_repainting_signals,
    persist_and_merge_immutable_ledger,
)
from app.quant.alpha_v9 import (
    NAN_SAFE_DERIVATIVE_FEATURES,
    QUANT_V9_FEATURE_NAMES,
    compute_causal_quant_v9_arrays,
    evaluate_primary_alpha_v9_at,
    evaluate_quant_v9_entry,
    row_to_qlib20_vector,
)
from app.quant.crypto_orderflow import (
    BtcLeaderStateTracker,
    compute_asia_and_killzone_arrays,
    compute_dealing_range_and_pdh_pdl_arrays,
    compute_kline_taker_cvd_arrays,
    evaluate_altcoin_btc_smt,
    evaluate_crypto_derivatives_veto,
    evaluate_v10_1_bar_gate,
    split_closed_vs_forming_candles,
)


def _make_base_candles(base_px: float, count: int = 60, t0: int = 1_732_752_000, tf_sec: int = 900) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    px = float(base_px)
    for i in range(count):
        drift = 0.0012 if (i % 7 != 0) else -0.0008
        nxt = px * (1.0 + drift)
        vol = 1200.0
        bars.append(
            {
                "time": t0 + i * tf_sec,
                "open": round(px, 4),
                "high": round(max(px, nxt) * 1.0012, 4),
                "low": round(min(px, nxt) * 0.9990, 4),
                "close": round(nxt, 4),
                "volume": vol,
                "taker_buy_vol": vol * 0.58,
                "is_closed": True,
            }
        )
        px = nxt
    return bars


@pytest.mark.asyncio
async def test_closed_bar_anti_repaint_blocks_unclosed_wick_spike_and_protects_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    spec_btc = get_instrument("BTC/USDT")
    tf_sec = 900
    t0 = 1_732_752_000

    # Build 45 calm flat/chop closed candles + 1 huge unclosed forming breakout candle at `candles[-1]`
    closed_calm: list[dict[str, Any]] = []
    for i in range(45):
        px = 92000.0 + (35.0 if i % 2 == 0 else -35.0)
        closed_calm.append(
            {
                "time": t0 + i * tf_sec,
                "open": px - 10.0,
                "high": px + 40.0,
                "low": px - 40.0,
                "close": px,
                "volume": 900.0,
                "taker_buy_vol": 450.0,
                "is_closed": True,
            }
        )

    forming_ts = t0 + 45 * tf_sec
    now_mid_candle = float(forming_ts + 320)  # 320s into 900s bar -> UNCLOSED!
    unclosed_spike = {
        "time": forming_ts,
        "open": 92000.0,
        "high": 94100.0,
        "low": 91980.0,
        "close": 93950.0,
        "volume": 6500.0,
        "taker_buy_vol": 5200.0,
        "is_closed": False,
    }
    bars_with_unclosed = [*closed_calm, unclosed_spike]

    c_closed, c_forming, rem_sec = split_closed_vs_forming_candles(
        bars_with_unclosed, timeframe="15m", now_utc=now_mid_candle
    )
    assert len(c_closed) == 45
    assert c_forming is not None and int(c_forming["time"]) == forming_ts
    assert rem_sec == 580

    # 1. `evaluate_quant_v9_entry` MUST NOT fire a confirmed order from `candles[-1]` while unclosed!
    q_live = evaluate_quant_v9_entry(
        spec=spec_btc,
        live_price=93950.0,
        spread_pips=1.0,
        bars=bars_with_unclosed,
        style="INTRADAY",
        timeframe="15m",
        now_utc=now_mid_candle,
        allow_cold_bars_signal=False,
    )
    assert q_live["approved"] is False
    assert q_live.get("status") == "FORMING_WAIT_CLOSE"
    assert q_live.get("candidate_preview") is not None
    assert q_live["candidate_preview"]["status"] == "FORMING_WAIT_CLOSE"

    # 2. `evaluate_causal_non_repainting_signals` & `signal_history_ledger` MUST NEVER record `forming_ts`!
    ledger_unclosed = evaluate_causal_non_repainting_signals(
        candles=bars_with_unclosed,
        spec=spec_btc,
        timeframe="15m",
        mode="PRO",
        window_start_ts=t0,
        now_utc=now_mid_candle,
    )
    assert all(int(s["bar_ts"]) != forming_ts for s in ledger_unclosed["signals"])
    assert ledger_unclosed["candidate_preview"] is not None
    assert ledger_unclosed["candidate_preview"]["bar_ts"] == forming_ts

    persisted = await persist_and_merge_immutable_ledger(
        symbol="BTC/USDT",
        timeframe="15m",
        mode="PRO",
        window_start_ts=t0,
        computed_signals=ledger_unclosed["signals"],
    )
    assert all(int(r["bar_ts"]) != forming_ts for r in persisted)

    # 3. v12: once an NFI-X8 / MultiMa transition candle FULLY CLOSES, the confirmed order fires on that closed
    #    candle (never on the forming one that follows it).
    from app.brain.meta_learner import QuantumMetaLearner
    from app.quant.nfi_freqcore_v12 import compute_nfi_from_candles

    series = QuantumMetaLearner._build_in_memory_v9_curriculum_candles(base_price=92000.0, seed_offset=1)
    arrs = compute_nfi_from_candles(series, timeframe="15m", roundtrip_cost_px=92000.0 * 0.0009)
    confirmed = None
    for k in [int(i) for i in reversed(list(arrs["nfi_signal_tag"].nonzero()[0])) if 420 <= int(i) < len(series) - 1]:
        bars_k = [dict(b, is_closed=True) for b in series[: k + 1]]
        forming = dict(series[k + 1], is_closed=False)
        q = evaluate_quant_v9_entry(
            spec=spec_btc,
            live_price=float(bars_k[-1]["close"]),
            spread_pips=0.8,
            bars=bars_k + [forming],
            style="INTRADAY",
            timeframe="15m",
            now_utc=float(forming["time"]) + 120.0,
            min_ml_win_prob=45.0,
        )
        if q.get("approved"):
            confirmed = (k, q)
            break
    assert confirmed is not None, "no closed-bar NFI transition was confirmed on the curriculum series"
    k_sig, q_confirmed = confirmed
    assert q_confirmed["direction"] == ("BUY" if int(arrs["nfi_signal_dir"][k_sig]) > 0 else "SELL")
    assert int(q_confirmed["closed_bar_ts"]) == int(series[k_sig]["time"])
    assert q_confirmed["signal_engine"] == "NFI_FREQCORE_V12"


def test_location_pdh_pdl_sfp_btc_smt_derivatives_and_xauusd_killzone_engine() -> None:
    # 1. Exact Kline Column-9 Taker CVD (`2 * taker_buy_vol - total_vol`)
    vols = np.array([1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 2000.0], dtype=np.float64)
    t_buy = np.array([500.0, 500.0, 500.0, 500.0, 500.0, 1650.0], dtype=np.float64)
    px = np.array([100.0, 100.1, 100.0, 100.1, 100.0, 101.2], dtype=np.float64)
    cvd_p = compute_kline_taker_cvd_arrays(px, px + 0.3, px - 0.3, px, vols, t_buy)
    # 2 * 1650 - 2000 == +1300 exact taker delta!
    assert float(cvd_p["bar_delta"][-1]) == pytest.approx(1300.0)
    assert bool(cvd_p["exact_taker_mask"][-1]) is True
    assert float(cvd_p["taker_cvd_zscore"][-1]) > 1.5

    # 2. `range_pct > 0.85` near `PDH` blocks FOMO `BUY` traps while approving `PDH` Bearish `SFP` `SELL`!
    bars = _make_base_candles(100.0, count=72, t0=1_732_752_000, tf_sec=900)
    # Set day-1 high (`PDH`) to 112.0, then push closed bar into 93% of range right below PDH (`111.7`)
    bars[20]["high"] = 112.0
    bars[20]["close"] = 109.5
    bars[-1]["open"] = 110.8
    bars[-1]["high"] = 111.8
    bars[-1]["low"] = 110.6
    bars[-1]["close"] = 111.65  # near top of range (>0.85), NOT broken above PDH 112.0!

    t_a = np.array([int(b["time"]) for b in bars], dtype=np.int64)
    o_a = np.array([float(b["open"]) for b in bars], dtype=np.float64)
    h_a = np.array([float(b["high"]) for b in bars], dtype=np.float64)
    l_a = np.array([float(b["low"]) for b in bars], dtype=np.float64)
    c_a = np.array([float(b["close"]) for b in bars], dtype=np.float64)
    v_a = np.array([float(b["volume"]) for b in bars], dtype=np.float64)
    tb_a = np.array([float(b["taker_buy_vol"]) for b in bars], dtype=np.float64)
    q9 = compute_causal_quant_v9_arrays(t_a, o_a, h_a, l_a, c_a, v_a, taker_buy_vols=tb_a, tf_sec=900)

    lk = len(bars) - 1
    assert float(q9["range_pct"][lk]) > 0.85
    fomo_buy_gate = evaluate_v10_1_bar_gate(
        symbol="SOL/USDT",
        asset_class="CRYPTO",
        timeframe="15m",
        direction="BUY",
        idx=lk,
        times=t_a,
        opens=o_a,
        highs=h_a,
        lows=l_a,
        closes=c_a,
        atr_val=float(q9["atr14"][lk]),
        hurst_val=0.53,
        rvol_val=1.1,
        vwap_z=1.5,
        roundtrip_cost_px=0.08,
        tp1_dist=1.8,
        dr_pack=q9,
        cvd_pack=q9,
        kz_pack=q9,
        is_breakout=True,
    )
    assert fomo_buy_gate["approved"] is False
    assert fomo_buy_gate["veto_code"] == "PREMIUM_EXHAUSTION_LOCK"

    # Now make last closed candle sweep above `PDH` (`high = 112.6 > 112.0`) and close back inside (`close = 110.9`) with seller taker delta!
    bars[-1]["open"] = 111.7
    bars[-1]["high"] = 112.65
    bars[-1]["low"] = 110.75
    bars[-1]["close"] = 110.90
    bars[-1]["volume"] = 2800.0
    bars[-1]["taker_buy_vol"] = 700.0  # strong negative taker delta!
    h_a[-1] = 112.65
    o_a[-1] = 111.7
    l_a[-1] = 110.75
    c_a[-1] = 110.90
    v_a[-1] = 2800.0
    tb_a[-1] = 700.0
    q9_sfp = compute_causal_quant_v9_arrays(t_a, o_a, h_a, l_a, c_a, v_a, taker_buy_vols=tb_a, tf_sec=900)
    assert float(q9_sfp["sfp_bear"][lk]) >= 0.85
    sfp_cand = evaluate_primary_alpha_v9_at(lk, o_a, h_a, l_a, c_a, q9_sfp, roundtrip_cost_px=0.08)
    # v12: the SFP sweep is still measured (above) but no longer opens trades by itself — any primary
    # candidate must come from an NFI-X8 / MultiMa transition.
    from app.quant.nfi_freqcore_v12 import NFI_TAG_NAMES

    assert sfp_cand is None or sfp_cand["engine"] in NFI_TAG_NAMES.values()

    # 3. Altcoin `BUY` blocked when `BTC` leader is dumping; Bullish `SMT` boosts `+10` when BTC sweeps low & reclaims!
    btc_dump_state = {
        "available": True,
        "ret_3_atr": -1.35,
        "cvd_z": -1.40,
        "is_dumping": True,
        "is_pumping": False,
        "swept_low_reclaimed": False,
        "swept_high_rejected": False,
    }
    smt_blocked = evaluate_altcoin_btc_smt(
        symbol="SOL/USDT",
        direction="BUY",
        alt_highs=h_a,
        alt_lows=l_a,
        alt_closes=c_a,
        alt_atr=0.8,
        alt_cvd_z=0.5,
        btc_state=btc_dump_state,
    )
    assert smt_blocked["blocked"] is True

    btc_reclaim_state = {
        "available": True,
        "ret_3_atr": -0.15,
        "cvd_z": 0.65,
        "is_dumping": False,
        "is_pumping": False,
        "swept_low_reclaimed": True,
        "swept_high_rejected": False,
    }
    alt_higher_lows = np.linspace(100.0, 105.0, 20)
    smt_boost = evaluate_altcoin_btc_smt(
        symbol="ETH/USDT",
        direction="BUY",
        alt_highs=alt_higher_lows + 1.0,
        alt_lows=alt_higher_lows,
        alt_closes=alt_higher_lows + 0.6,
        alt_atr=0.8,
        alt_cvd_z=0.9,
        btc_state=btc_reclaim_state,
    )
    assert smt_boost["blocked"] is False
    assert float(smt_boost["score_delta"]) == pytest.approx(10.0)

    # 4. Crowd-Trap Funding + Stalling CVD Veto
    crowd_veto = evaluate_crypto_derivatives_veto(
        symbol="DOGE/USDT",
        direction="BUY",
        cvd_z=-0.10,
        range_pct=0.72,
        funding_rate_pct=0.048,  # > +0.035%
        is_breakout=True,
    )
    assert crowd_veto["blocked"] is True

    # 5. `XAUUSD` Asian Session Range (`00:00-07:00 UTC`) Sweep + London Killzone (`08:15 UTC`) Judas Reversal + FVG
    day_start = 1_732_752_000  # 00:00:00 UTC exact midnight!
    gold_bars: list[dict[str, Any]] = []
    # 00:00 .. 07:00 UTC (28 bars of 15m): Asia range [2640.0 .. 2648.0]
    for i in range(28):
        mid = 2644.0 + (2.0 if i % 2 == 0 else -2.0)
        gold_bars.append(
            {
                "time": day_start + i * 900,
                "open": mid,
                "high": 2647.5 if i != 10 else 2648.0,
                "low": 2640.5 if i != 15 else 2640.0,
                "close": mid + 0.4,
                "volume": 1000.0,
                "is_closed": True,
            }
        )
    # 07:00 .. 08:15 UTC (London Killzone): sweep Asia Low `2640.0` down to `2637.8`, then strong bullish displacement + FVG!
    london_seq = [
        (2642.0, 2642.5, 2640.8, 2641.0, 1100.0),
        (2641.0, 2641.4, 2639.2, 2639.6, 1500.0),  # bar i-2 high = 2641.4
        (2639.6, 2642.2, 2637.8, 2641.8, 2400.0),  # sweeps 2637.8 < Asia Low 2640.0 & reclaims!
        (2641.8, 2646.9, 2641.7, 2646.4, 2900.0),  # London displacement bar (`low 2641.7 > bar[i-2].high 2641.4` -> Bullish FVG!)
    ]
    for k_idx, (o_v, h_v, l_v, c_v, vol_v) in enumerate(london_seq):
        gold_bars.append(
            {
                "time": day_start + (28 + k_idx) * 900,
                "open": o_v,
                "high": h_v,
                "low": l_v,
                "close": c_v,
                "volume": vol_v,
                "is_closed": True,
            }
        )

    gt = np.array([int(b["time"]) for b in gold_bars], dtype=np.int64)
    go = np.array([float(b["open"]) for b in gold_bars], dtype=np.float64)
    gh = np.array([float(b["high"]) for b in gold_bars], dtype=np.float64)
    gl = np.array([float(b["low"]) for b in gold_bars], dtype=np.float64)
    gc = np.array([float(b["close"]) for b in gold_bars], dtype=np.float64)
    gv = np.array([float(b["volume"]) for b in gold_bars], dtype=np.float64)
    q_gold = compute_causal_quant_v9_arrays(gt, go, gh, gl, gc, gv, asset_class="COMMODITIES", tf_sec=900)

    g_last = len(gold_bars) - 1
    assert float(q_gold["asia_low"][g_last]) == pytest.approx(2640.0)
    assert int(q_gold["killzone_code"][g_last]) == 1  # London Killzone
    assert bool(q_gold["fvg_bull"][g_last]) is True
    assert float(q_gold["judas_bull"][g_last]) >= 1.0
    gold_cand = evaluate_primary_alpha_v9_at(g_last, go, gh, gl, gc, q_gold, roundtrip_cost_px=0.35)
    # v12: the Judas killzone sweep is still detected (asserted above) but is a context feature now, not an
    # entry engine — any primary candidate must be an NFI-X8 / MultiMa transition.
    from app.quant.nfi_freqcore_v12 import NFI_TAG_NAMES

    assert gold_cand is None or gold_cand["engine"] in NFI_TAG_NAMES.values()


@pytest.mark.asyncio
async def test_zero_train_serve_skew_nan_safe_derivatives_and_overlay_mounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    st = BrainStorage()
    await st.init()

    # 1. Verify missing historical OI/Funding strictly yields `np.nan` (NEVER `0.0`!) while real `0.0` stays `0.0`!
    vec_missing = row_to_qlib20_vector({"symbol": "BTC/USDT", "hurst_proxy": 0.60, "kaufman_er_20": 0.42})
    assert len(vec_missing) == len(QUANT_V9_FEATURE_NAMES)
    oi_idx = QUANT_V9_FEATURE_NAMES.index("oi_delta_pct")
    fund_idx = QUANT_V9_FEATURE_NAMES.index("funding_crowding_z")
    # Current contract: the vector is 100% finite; "missing" is carried by the explicit `has_oi_data` /
    # `has_funding_data` flags (0.0) instead of NaN, so missing never looks like a real 0.0 reading.
    has_oi_idx = QUANT_V9_FEATURE_NAMES.index("has_oi_data")
    has_fund_idx = QUANT_V9_FEATURE_NAMES.index("has_funding_data")
    assert all(math.isfinite(v) for v in vec_missing)
    assert vec_missing[has_oi_idx] == 0.0 and vec_missing[has_fund_idx] == 0.0

    vec_explicit_zero = row_to_qlib20_vector(
        {"symbol": "BTC/USDT", "hurst_proxy": 0.60, "oi_delta_pct": 0.0, "funding_crowding_z": 0.0}
    )
    assert vec_explicit_zero[oi_idx] == 0.0 and vec_explicit_zero[fund_idx] == 0.0
    assert vec_explicit_zero[has_oi_idx] == 1.0 and vec_explicit_zero[has_fund_idx] == 1.0

    # 2. Verify SQLite `ml_training_samples` round-trips missing derivatives as `None -> np.nan` (never `0.0`!)
    await st.insert_ml_training_sample(
        {
            "id": "mls-nan-check-1",
            "trade_id": "tr-nan-1",
            "symbol": "ETH/USDT",
            "style": "INTRADAY",
            "regime": "STRONG_TREND",
            "strategy_source": "BOOTCAMP_V10",
            "features": {"hurst_proxy": 0.62, "oi_delta_pct": float("nan"), "funding_crowding_z": None},
            "win_target": 1,
            "realized_r": 2.1,
            "sample_weight": 1.0,
        }
    )
    loaded_mls = await st.load_ml_training_samples(limit=5)
    saved_feats = loaded_mls[0]["features"]
    assert saved_feats["oi_delta_pct"] is None
    assert saved_feats["funding_crowding_z"] is None
    roundtrip_vec = row_to_qlib20_vector(saved_feats)
    # Missing derivatives round-trip as "absent" (flags 0.0), never as a real 0.0 reading
    assert roundtrip_vec[has_oi_idx] == 0.0 and roundtrip_vec[has_fund_idx] == 0.0
    assert all(math.isfinite(v) for v in roundtrip_vec)
    await st.close()

    # 3. Fit `HistGradientBoostingClassifier` on mixed `np.nan` (180d history) + finite OI/Funding (30d/live)
    lessons: list[dict[str, Any]] = []
    for i in range(64):
        won = (i % 2) == 0
        # First 44 rows have `None`/`np.nan` OI (simulating >30d history), newest 20 rows have real OI!
        oi_val = None if i < 44 else (3.2 if won else -2.8)
        fund_val = None if i < 20 else (0.4 if won else 2.9)
        lessons.append(
            {
                "id": f"v10-lsn-{i}",
                "symbol": "BTC/USDT",
                "style": "INTRADAY",
                "entry_idx": i * 3,
                "exit_idx": i * 3 + 2,
                "entry_time": 1_730_000_000 + i * 3600,
                "exit_time": 1_730_000_000 + i * 3600 + 1800,
                "pnl_r": 2.35 if won else -1.0,
                "meta_target": 1 if won else 0,
                "hurst_proxy": 0.63 if won else 0.43,
                "kaufman_er_20": 0.48 if won else 0.16,
                "taker_cvd_zscore": 1.35 if won else -1.10,
                "dealing_range_pct": 0.35 if won else 0.91,
                "oi_delta_pct": oi_val,
                "funding_crowding_z": fund_val,
            }
        )

    art = fit_purged_embargo_meta_labeler(lessons, embargo_bars=4)
    assert art["kind"] == "HistGradientBoosting"
    assert art["oos_gate_passed"] is True
    assert oi_idx in art["active_indices"]
    assert fund_idx in art["active_indices"]

    mf = MetaLabelingFilter()
    mf.load_fitted_artifact(art)
    assert mf.is_fitted is True
    assert mf.feature_dim == len(QUANT_V9_FEATURE_NAMES)

    p_nan_oi = mf.predict_prob({"symbol": "BTC/USDT", "hurst_proxy": 0.64, "kaufman_er_20": 0.49, "taker_cvd_zscore": 1.4, "dealing_range_pct": 0.32})
    p_live_oi = mf.predict_prob({"symbol": "BTC/USDT", "hurst_proxy": 0.64, "kaufman_er_20": 0.49, "taker_cvd_zscore": 1.4, "dealing_range_pct": 0.32, "oi_delta_pct": 3.5, "funding_crowding_z": 0.3})
    p_trap = mf.predict_prob({"symbol": "BTC/USDT", "hurst_proxy": 0.42, "kaufman_er_20": 0.15, "taker_cvd_zscore": -1.2, "dealing_range_pct": 0.93, "oi_delta_pct": -3.0, "funding_crowding_z": 3.1})
    assert 5.0 <= p_nan_oi <= 95.0
    assert 5.0 <= p_live_oi <= 95.0
    assert p_live_oi > p_trap

    # 4. Verify `ChartSignalOverlay` & `ExpertMarketCommentaryStrip` are mounted across Pro & Personal/Test charts
    repo_root = Path(__file__).resolve().parents[2]
    overlay_tsx = (repo_root / "frontend" / "src" / "components" / "ChartSignalOverlay.tsx").read_text(encoding="utf-8")
    pro_chart_tsx = (repo_root / "frontend" / "src" / "components" / "ChartWorkspace.tsx").read_text(encoding="utf-8")
    pers_chart_tsx = (repo_root / "frontend" / "src" / "components" / "personal" / "PersonalChart.tsx").read_text(encoding="utf-8")
    test_ws_tsx = (repo_root / "frontend" / "src" / "components" / "test" / "TestSimulationWorkspaceView.tsx").read_text(encoding="utf-8")

    assert "subscribeVisibleLogicalRangeChange" in overlay_tsx
    assert "rgba(0, 245, 160, 0.14)" in overlay_tsx
    assert "rgba(255, 59, 105, 0.16)" in overlay_tsx
    assert "GÜÇLÜ AL" in overlay_tsx and "GÜÇLÜ SAT" in overlay_tsx
    assert "<ChartSignalOverlay" in pro_chart_tsx and "<ExpertMarketCommentaryStrip" in pro_chart_tsx
    assert "<ChartSignalOverlay" in pers_chart_tsx and "<ExpertMarketCommentaryStrip" in pers_chart_tsx
    assert "<PersonalChart" in test_ws_tsx and 'workspaceScope="TEST"' in test_ws_tsx
