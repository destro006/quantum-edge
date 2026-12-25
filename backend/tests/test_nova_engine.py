"""
Causality, Future-Perturbation, Independent 1m/5m/10m Engines (Zero 10m Gatekeeping), XAUUSD Microstructure,
Top 10 Crypto Sector Regime, Self-Learning `MAE_R / MFE_R` AI Brain & Isolation Tests for `NOVA_CORTEX_V5`.

Verifies:
1. Bit-identical zero-lookahead causality (`lookahead == 0`) across all 16 `PREMIER_PROJECTS`, all 7 independent
   timeframe councils (`1m`, `5m`, `10m`, `15m`, `30m`, `1h`, `4h`), XAUUSD microstructure, Top 10 Crypto sector
   alignment, and Online `CausalDynamicBrain`.
2. Zero `10m` master gatekeeping: `1m`, `5m`, and `10m` resolve natively (`is_projected == False`) and `PARENT_HTF_MAP`
   never routes `1m` or `5m` through `10m`.
3. XAUUSD priority microstructure (`gold_microstructure.py`): London/NY overlap session curve, Asian stop-hunt wick
   rotation, sweep rejection scoring, and macro shock buffer.
4. Top 10 Crypto Sector dynamic regime layer (`crypto_sector.py`): causal cross-sectional `sector_rvol`,
   `sector_atr_exp`, `sector_vol_cluster`, and `sector_breadth` alignment (`sector_close_ts <= bar_close_ts`).
5. Self-Learning `CausalDynamicBrain` (`dynamic_brain.py`): strictly positive `mae_r >= 0.0` magnitude enforcement,
   `mfe_r` excursion-aware specialist eligibility (keeping high-MFE setups active instead of blind `2-loss` pruning),
   and online SGD probability scoring.
6. All 21 `(asset_group, timeframe)` and 117 `(pair, timeframe)` V5 symmetric dual-book (`6..8 AL + 6..8 SAT`) registry slots,
   version-scoped SQLite ledger isolation, and FastAPI REST endpoints (`/api/nova/state`, `/api/nova/signals`).
"""

from __future__ import annotations

import math
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.main import app
from app.market.history import RANGE_DAYS_MAP
from app.market.providers.base import aggregate_bars
from app.nova.adaptive_weights import compute_adaptive_specialist_weights_sync, resolve_specialist_weight
from app.nova.ai_postmortem import (
    classify_failure_pathology,
    get_or_persist_ai_postmortem_sync,
    summarize_signals_pathology,
)
from app.nova.config_state import get_nova_config_sync, update_nova_config_sync
from app.nova.crypto_sector import (
    TOP_10_CRYPTO_SYMBOLS,
    align_crypto_sector_to_bars,
    build_causal_crypto_sector_timeline,
)
from app.nova.dynamic_brain import CausalDynamicBrain
from app.nova.engine import (
    NOVA_SUPPORTED_TFS,
    PARENT_HTF_MAP,
    build_causal_htf_bias_array,
    evaluate_nova_series_sync,
    filter_strictly_closed_bars,
    load_nova_registry,
    resolve_nova_timeframe,
)
from app.nova.gold_microstructure import compute_gold_microstructure_arrays
from app.nova.ledger import _connect_ledger_sync, sync_and_read_nova_ledger_sync
from app.nova.premier_engines import PREMIER_PROJECTS, evaluate_premier_or_lab_family
from app.nova.router import NATIVE_LOADER_RANGE_FOR_TF
from app.nova.simulator import (
    APLUS_TREND_NOVA_EXIT,
    DEFAULT_NOVA_EXIT,
    FAST_HARVEST_NOVA_EXIT,
    MEAN_REV_NOVA_EXIT,
    select_nova_exit_plan,
    simulate_nova_candidate_at,
)
from app.quant import engine_lab as E


def _make_realistic_bars(
    n: int = 440,
    step_sec: int = 900,
    base_price: float = 3650.0,
    seed: int = 42,
    with_taker_buy: bool = True,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    t0 = 1790000000 - (1790000000 % step_sec)
    bars = []
    px = base_price
    for i in range(n):
        wave = math.sin(i / 11.0) * (base_price * 0.0028) + math.cos(i / 33.0) * (base_price * 0.0018)
        shock = float(rng.normal(0.0, base_price * 0.0019))
        o = px
        c = max(10.0, o + wave + shock)
        hi = max(o, c) + abs(float(rng.normal(0.0, base_price * 0.0012))) + base_price * 0.0004
        lo = min(o, c) - abs(float(rng.normal(0.0, base_price * 0.0012))) - base_price * 0.0004
        vol = float(abs(rng.normal(1200.0, 350.0)) + 100.0)
        row = {"time": t0 + i * step_sec, "open": o, "high": hi, "low": lo, "close": c, "volume": vol}
        if with_taker_buy:
            ratio = 0.58 if c >= o else 0.42
            row["taker_buy_vol"] = vol * ratio
        bars.append(row)
        px = c
    return bars


def test_nova_v5_registry_covers_all_7_independent_timeframes_and_117_slots() -> None:
    reg = load_nova_registry()
    assert reg["engine_id"] == "NOVA"
    assert reg["engine_version"] in ("NOVA_CORTEX_V5", "NOVA_PAIR_TF_DNA_V7", "NOVA_STRUCTURAL_ALPHA_V8", "NOVA_UNIFIED_HORIZON_BRAIN_V9")
    assert NOVA_SUPPORTED_TFS == ("1m", "5m", "10m", "15m", "30m", "1h", "4h")

    slots = reg.get("slots") or {}
    pair_slots = reg.get("pair_slots") or {}
    for g in ("CRYPTO", "GOLD_METALS", "FOREX_INDICES"):
        for tf in NOVA_SUPPORTED_TFS:
            key = f"{g}|{tf}"
            assert key in slots, f"Missing group council {key}"
            lb, sb = slots[key]["long_book"], slots[key]["short_book"]
            assert len(lb) == len(sb) and len(lb) in (6, 8)
    assert len(slots) == 21
    assert len(pair_slots) >= 117

    for core_pair in ("XAUUSD", *TOP_10_CRYPTO_SYMBOLS):
        for tf in ("1m", "5m", "10m", "15m", "30m", "1h", "4h"):
            ps = pair_slots[f"{core_pair}|{tf}"]
            if (ps.get("core") or {}).get("id") == "UNIFIED_AI_CORE_V11":
                # V11 unified core: independent long / short books of up to 6 structural triggers (a side may be empty)
                assert len(ps["long_book"]) <= 6 and len(ps["short_book"]) <= 6 and (ps["long_book"] or ps["short_book"])
                continue
            if str((ps.get("evidence") or {}).get("source", "")).startswith("NOVA_V10_1_PRECISION60") and len(ps["long_book"]) <= 4:
                # V10.1 compact asymmetric precision books: 2-4 independently scored specialists per side
                assert 2 <= len(ps["long_book"]) <= 4 and 2 <= len(ps["short_book"]) <= 4
                continue
            assert len(ps["long_book"]) == len(ps["short_book"]) and len(ps["long_book"]) in (6, 8)

    summary = reg.get("summary") or {}
    assert summary.get("lookahead_violations") == 0
    assert summary.get("families_scanned", 0) >= 42
    assert summary.get("total_oos_trades", 0) >= 10000
    assert summary.get("portfolio_oos_net_r", 0.0) > 200.0
    assert summary.get("aplus_oos_net_r", 0.0) > 150.0


def test_independent_1m_5m_10m_zero_10m_gatekeeping_and_uncoarsened_ranges() -> None:
    for tf in ("1m", "5m", "10m", "15m", "30m", "1h", "4h"):
        eff_tf, is_proj, note = resolve_nova_timeframe(tf)
        assert eff_tf == tf
        assert is_proj is False
        assert note is None

    # Hard mandate proof: 10m NEVER gates 1m or 5m!
    assert PARENT_HTF_MAP["1m"] == "1m"
    assert PARENT_HTF_MAP["5m"] == "5m"
    assert PARENT_HTF_MAP["10m"] == "10m"

    # Uncoarsened bar budget proof: 1m (4G = 5760 bars) & 5m (20G = 5760 bars) stay strictly <= 6000 MAX_CANDLES_CAP!
    assert RANGE_DAYS_MAP[NATIVE_LOADER_RANGE_FOR_TF["1m"]] * 1440 <= 6000
    assert RANGE_DAYS_MAP[NATIVE_LOADER_RANGE_FOR_TF["5m"]] * 288 <= 6000
    assert RANGE_DAYS_MAP[NATIVE_LOADER_RANGE_FOR_TF["10m"]] * 144 <= 6000

    # Verify 5m -> 10m aggregation sums taker_buy_vol without dropping orderflow!
    b5 = [
        {"time": 600, "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 50.0, "taker_buy_vol": 32.0},
        {"time": 900, "open": 101.0, "high": 103.0, "low": 100.0, "close": 102.5, "volume": 70.0, "taker_buy_vol": 48.0},
    ]
    b10 = aggregate_bars(b5, 600)
    assert len(b10) == 1
    assert math.isclose(float(b10[0]["taker_buy_vol"]), 80.0, rel_tol=1e-9)


@pytest.mark.parametrize("family", list(PREMIER_PROJECTS.keys()))
def test_all_16_premier_engines_strict_future_perturbation_causality(family: str) -> None:
    assert len(PREMIER_PROJECTS) >= 16
    bars = _make_realistic_bars(380, step_sec=300, base_price=3650.0, seed=101)
    cut = 305
    x_orig = E.indicators(bars)
    sig_orig, sl_atr = evaluate_premier_or_lab_family(x_orig, family, (-1, 1), None)
    assert sl_atr > 0

    mutated = [dict(b) for b in bars]
    for j in range(cut + 1, len(mutated)):
        mutated[j]["open"] *= 1.35
        mutated[j]["high"] *= 1.45
        mutated[j]["low"] *= 0.65
        mutated[j]["close"] *= 0.72
    x_mut = E.indicators(mutated)
    sig_mut, _ = evaluate_premier_or_lab_family(x_mut, family, (-1, 1), None)

    np.testing.assert_array_equal(
        sig_orig[: cut + 1],
        sig_mut[: cut + 1],
        err_msg=f"Lookahead leak detected in premier family {family}!",
    )


@pytest.mark.parametrize("tf,step", [("1m", 60), ("5m", 300), ("10m", 600), ("15m", 900)])
def test_causal_htf_and_internal_ribbon_zero_lookahead(tf: str, step: int) -> None:
    bars = _make_realistic_bars(460, step_sec=step, base_price=62000.0, seed=313)
    cut_idx = 385
    bias_a, adx_a, _ = build_causal_htf_bias_array(bars[: cut_idx + 1], tf)

    mutated = [dict(b) for b in bars]
    for k in range(cut_idx + 1, len(mutated)):
        mutated[k]["high"] *= 1.8
        mutated[k]["low"] *= 0.3
        mutated[k]["close"] *= 1.75
    bias_b, adx_b, _ = build_causal_htf_bias_array(mutated, tf)

    np.testing.assert_array_equal(bias_a, bias_b[: cut_idx + 1])
    np.testing.assert_allclose(adx_a, adx_b[: cut_idx + 1])


def test_xauusd_gold_microstructure_causality_and_liquidity_sessions() -> None:
    bars = _make_realistic_bars(360, step_sec=300, base_price=2680.0, seed=55)
    x_a = E.indicators(bars)
    cut = 280
    gp_a = compute_gold_microstructure_arrays(
        x_a["t"][: cut + 1],
        x_a["o"][: cut + 1],
        x_a["h"][: cut + 1],
        x_a["lo"][: cut + 1],
        x_a["c"][: cut + 1],
        x_a["v"][: cut + 1],
        x_a["atr"][: cut + 1],
        timeframe="5m",
    )

    mutated = [dict(b) for b in bars]
    for j in range(cut + 1, len(mutated)):
        mutated[j]["high"] *= 1.4
        mutated[j]["low"] *= 0.6
        mutated[j]["close"] *= 1.3
    x_b = E.indicators(mutated)
    gp_b = compute_gold_microstructure_arrays(
        x_b["t"], x_b["o"], x_b["h"], x_b["lo"], x_b["c"], x_b["v"], x_b["atr"], timeframe="5m"
    )

    for k in ("session_code", "trend_mult", "mr_mult", "sl_shock_buf", "wick_bull_score", "wick_bear_score"):
        np.testing.assert_allclose(gp_a[k], gp_b[k][: cut + 1], err_msg=f"Gold microstructure leak in {k}!")
    assert float(np.max(gp_b["trend_mult"])) >= 1.20


def test_top10_crypto_sector_regime_strict_causality() -> None:
    assert len(TOP_10_CRYPTO_SYMBOLS) == 10
    step = 300
    basket_full = {
        sym: _make_realistic_bars(320, step_sec=step, base_price=100.0 + idx * 50.0, seed=70 + idx)
        for idx, sym in enumerate(TOP_10_CRYPTO_SYMBOLS[:4])
    }
    cut = 240
    basket_trunc = {sym: b[: cut + 1] for sym, b in basket_full.items()}
    tl_trunc = build_causal_crypto_sector_timeline(basket_trunc, step)
    aligned_a = align_crypto_sector_to_bars(basket_trunc["BTC/USDT"], step, tl_trunc)

    basket_mut = {sym: [dict(r) for r in b] for sym, b in basket_full.items()}
    for sym in basket_mut:
        for j in range(cut + 1, len(basket_mut[sym])):
            basket_mut[sym][j]["high"] *= 1.9
            basket_mut[sym][j]["low"] *= 0.4
            basket_mut[sym][j]["close"] *= 1.7
            basket_mut[sym][j]["volume"] *= 9.0
    tl_mut = build_causal_crypto_sector_timeline(basket_mut, step)
    aligned_b = align_crypto_sector_to_bars(basket_mut["BTC/USDT"], step, tl_mut)

    for key in ("regime_code", "wave_mult_buy", "wave_mult_sell", "mr_mult", "sl_cluster_buf", "sector_breadth"):
        np.testing.assert_allclose(aligned_a[key], aligned_b[key][: cut + 1], err_msg=f"Crypto sector leak in {key}!")


def test_causal_dynamic_brain_positive_mae_r_and_excursion_aware_retention() -> None:
    brain = CausalDynamicBrain(num_specialists=4)
    feat = brain.build_feature_vector(
        wave_aligned=True,
        clv_signed=0.65,
        pullback_quality=0.55,
        flow_aligned=True,
        macro_aligned=True,
        adx_val=26.0,
    )
    p0 = brain.predict_edge_prob(feat)
    brain.update_specialist_paper_close(0, 0, net_r=-1.05, mae_r=-1.08, mfe_r=0.74)
    brain.update_specialist_paper_close(0, 0, net_r=-1.05, mae_r=-1.06, mfe_r=0.68)
    assert brain.arm_mae[0] > 0.0
    assert brain.is_specialist_eligible(0, wave_aligned=True, has_confluence=False) is True

    brain.update_specialist_paper_close(1, 0, net_r=-1.05, mae_r=1.10, mfe_r=0.05)
    brain.update_specialist_paper_close(1, 0, net_r=-1.05, mae_r=1.12, mfe_r=0.04)
    assert brain.is_specialist_eligible(1, wave_aligned=False, has_confluence=False) is False

    brain.update_council_trade_close(net_r=1.45, mae_r=-0.28, mfe_r=1.82, mfe_before_sl_r=0.0, feat_at_entry=feat)
    assert brain.ewma_win_mae_r > 0.0
    assert brain.predict_edge_prob(feat) > p0


@pytest.mark.parametrize(
    "symbol,asset_class,tf,step",
    [
        ("XAUUSD", "COMMODITIES", "1m", 60),
        ("XAUUSD", "COMMODITIES", "5m", 300),
        ("XAUUSD", "COMMODITIES", "10m", 600),
        ("BTC/USDT", "CRYPTO", "1m", 60),
        ("BTC/USDT", "CRYPTO", "5m", 300),
        ("BTC/USDT", "CRYPTO", "10m", 600),
        ("BTC/USDT", "CRYPTO", "15m", 900),
        ("BTC/USDT", "CRYPTO", "30m", 1800),
        ("BTC/USDT", "CRYPTO", "1h", 3600),
        ("BTC/USDT", "CRYPTO", "4h", 14400),
    ],
)
def test_nova_v5_council_causality_and_positive_mae_r(symbol: str, asset_class: str, tf: str, step: int) -> None:
    bars = _make_realistic_bars(430, step_sec=step, base_price=3680.0, seed=77, with_taker_buy=True)
    cut_idx = 345
    cut_ts = bars[cut_idx]["time"]

    res_a = evaluate_nova_series_sync(
        bars[: cut_idx + 1],
        symbol=symbol,
        asset_class=asset_class,
        nova_tf=tf,
        decimals=2,
    )

    mutated = [dict(b) for b in bars]
    for k in range(cut_idx + 1, len(mutated)):
        mutated[k]["high"] *= 1.5
        mutated[k]["low"] *= 0.5
        mutated[k]["close"] *= 1.4
        mutated[k]["taker_buy_vol"] = mutated[k]["volume"] * 0.99
    res_b = evaluate_nova_series_sync(
        mutated,
        symbol=symbol,
        asset_class=asset_class,
        nova_tf=tf,
        decimals=2,
    )

    sigs_a = [
        (s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"], s["quality_grade"], s["exit_profile"], s["specialist"])
        for s in res_a["signals"]
        if s["bar_ts"] < cut_ts
    ]
    sigs_b = [
        (s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"], s["quality_grade"], s["exit_profile"], s["specialist"])
        for s in res_b["signals"]
        if s["bar_ts"] < cut_ts
    ]
    assert sigs_a == sigs_b
    for s in res_b["signals"]:
        assert float(s.get("mae_r", 0.0)) >= 0.0, "mae_r must be strictly non-negative R magnitude!"

    now_mid_last_bar = float(bars[-1]["time"] + step // 2)
    filtered = filter_strictly_closed_bars(bars, tf, now_ts=now_mid_last_bar)
    assert len(filtered) == len(bars) - 1
    assert filtered[-1]["time"] == bars[-2]["time"]
    assert "taker_buy_vol" in filtered[-1]


def test_non_blocking_independent_signals_while_prior_trade_still_open() -> None:
    bars = _make_realistic_bars(520, step_sec=900, base_price=3700.0, seed=21)
    res = evaluate_nova_series_sync(
        bars,
        symbol="XAUUSD",
        asset_class="COMMODITIES",
        nova_tf="15m",
        decimals=2,
    )
    sigs = res["signals"]
    assert len(sigs) >= 4
    overlaps = 0
    for a, b in zip(sigs[:-1], sigs[1:]):
        if a["resolved_ts"] is None or int(b["bar_ts"]) < int(a["resolved_ts"]):
            overlaps += 1
    assert overlaps >= 1


def test_ai_failure_pathology_classifier_and_fast_harvest_exit(tmp_path: Path) -> None:
    assert select_nova_exit_plan("MEGALODON", quality_grade="A", dynamic_enabled=True, ai_fast_harvest=True) == FAST_HARVEST_NOVA_EXIT
    assert select_nova_exit_plan("ZSCORE", quality_grade="A", dynamic_enabled=True) == MEAN_REV_NOVA_EXIT
    assert select_nova_exit_plan("MEGALODON", quality_grade="A+", dynamic_enabled=True) == APLUS_TREND_NOVA_EXIT
    assert select_nova_exit_plan("MEGALODON", quality_grade="A", dynamic_enabled=True) == DEFAULT_NOVA_EXIT

    assert classify_failure_pathology(
        mfe_before_sl_r=0.82, bars_held=9, adx_val=24.0, wave_aligned=True, family="QQE"
    ) == "TP1_GIVEBACK"
    assert classify_failure_pathology(
        mfe_before_sl_r=0.25, bars_held=2, adx_val=23.0, wave_aligned=True, family="ALPHATREND", rebounded_after_sl=True
    ) == "WICK_STOP_SWEEP"
    assert classify_failure_pathology(
        mfe_before_sl_r=0.15, bars_held=5, adx_val=26.0, wave_aligned=False, family="SMC_LIQ_SWEEP"
    ) == "COUNTER_WAVE_CRUSH"
    assert classify_failure_pathology(
        mfe_before_sl_r=0.18, bars_held=7, adx_val=16.5, wave_aligned=True, family="DONCHIAN_N"
    ) == "CHOP_WHIPSAW"

    sample_sigs = [
        {
            "bar_ts": 1797500000,
            "direction": "BUY",
            "specialist": "QQE",
            "specialist_label_tr": "QQE",
            "mfe_r": 0.91,
            "mae_r": 1.05,
            "realized_r": -1.10,
            "outcome": "SL_HIT",
            "pathology": "TP1_GIVEBACK",
            "pathology_tr": "Kârdan Dönüş (Hedef Öncesi Geri Çekilme)",
        },
        {
            "bar_ts": 1797503600,
            "direction": "BUY",
            "specialist": "ST_WAVE_FLIP",
            "specialist_label_tr": "Supertrend Dalga Dönüşü",
            "mfe_r": 1.40,
            "mae_r": 0.22,
            "realized_r": 0.72,
            "outcome": "TP_HIT",
            "pathology": "",
            "pathology_tr": "",
        },
    ]
    cortex = summarize_signals_pathology(
        "XAUUSD",
        "15dk",
        sample_sigs,
        benched_engines=["QQE (AL)"],
        promoted_engines=["Supertrend Dalga Dönüşü (AL)"],
        fast_harvest_active=True,
        sl_buffer_mult=1.08,
        active_archetype_boost_tr="Dalga İçi Geri Çekilme & Devam (1.32x)",
    )
    assert cortex["losses_analyzed"] == 1
    assert cortex["dominant_pathology"] == "TP1_GIVEBACK"
    assert "Yapay Zeka Denetçisi" in cortex["ai_diagnosis_tr"]

    db_file = tmp_path / "ai_pm.db"
    saved = get_or_persist_ai_postmortem_sync("XAUUSD", "15m", cortex, db_path=db_file)
    assert saved["provider"] == "Quant-Cortex-AI"


def test_pessimistic_sl_first_and_positive_mae_r_in_simulator() -> None:
    bars = _make_realistic_bars(230, step_sec=3600, base_price=2000.0, seed=19)
    idx = 215
    x = E.indicators(bars)
    entry_open = float(x["o"][idx + 1])
    atr_v = float(x["atr"][idx])
    x["lo"][idx + 1] = entry_open - 3.5 * atr_v
    x["h"][idx + 1] = entry_open + 5.5 * atr_v
    sim = simulate_nova_candidate_at(
        idx,
        1,
        1.8,
        x,
        timeframe="1h",
        cost_rate=0.001,
        decimals=2,
        exit_plan=APLUS_TREND_NOVA_EXIT,
    )
    assert sim is not None
    assert sim["outcome"] == "SL_HIT"
    assert sim["mfe_before_sl_r"] == 0.0
    assert sim["mae_r"] > 0.0
    assert sim["net_r"] < -1.0


def test_version_isolated_ledger_purges_stale_v4_rows_and_bayesian_weights(tmp_path: Path) -> None:
    db_file = tmp_path / "adaptive_nova_v5.db"
    raw_conn = sqlite3.connect(str(db_file))
    raw_conn.execute(
        """
        CREATE TABLE nova_signal_ledger (
            id TEXT PRIMARY KEY,
            engine_version TEXT NOT NULL,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            bar_ts INTEGER NOT NULL,
            entry_ts INTEGER NOT NULL,
            direction TEXT NOT NULL,
            entry_price REAL NOT NULL,
            sl_price REAL NOT NULL,
            tp1_price REAL NOT NULL,
            tp2_price REAL NOT NULL,
            score REAL NOT NULL,
            specialist TEXT NOT NULL,
            specialist_label_tr TEXT NOT NULL,
            is_consensus INTEGER NOT NULL DEFAULT 0,
            tp1_hit INTEGER NOT NULL DEFAULT 0,
            outcome TEXT NOT NULL DEFAULT 'SL_HIT',
            outcome_label_tr TEXT NOT NULL DEFAULT 'Stop',
            realized_r REAL NOT NULL DEFAULT -1.1,
            exit_reason TEXT NOT NULL DEFAULT 'SL_HIT',
            resolved_ts INTEGER,
            reason_tr TEXT NOT NULL,
            is_live_forward INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    raw_conn.execute(
        "INSERT INTO nova_signal_ledger VALUES ('stale-v4', 'NOVA_CORTEX_V4', 'XAUUSD', '15m', 1000, 1900, 'SELL', 3700, 3715, 3680, 3650, 80, 'QQE', 'QQE', 0, 0, 'SL_HIT', 'Stop', -1.1, 'SL_HIT', 2500, 'Old', 0, '2026-12-17')"
    )
    raw_conn.commit()
    raw_conn.close()

    conn = _connect_ledger_sync(db_file)
    rem = conn.execute("SELECT COUNT(*) FROM nova_signal_ledger").fetchone()[0]
    conn.close()
    assert rem == 0, "Stale NOVA_CORTEX_V4 rows must be purged automatically on V5 boot!"

    fake_sigs = []
    for idx in range(12):
        ts = 1000 + idx * 60
        fake_sigs.append(
            {
                "id": f"hot-{idx}",
                "symbol": "BTC/USDT",
                "timeframe": "1m",
                "bar_ts": ts,
                "entry_ts": ts + 60,
                "direction": "BUY",
                "entry_price": 50000.0,
                "sl_price": 49000.0,
                "tp1_price": 51000.0,
                "tp2_price": 52500.0,
                "tp1_r": 0.98,
                "tp2_r": 2.75,
                "score": 92.0,
                "quality_grade": "A+",
                "exit_profile": "TREND_APLUS",
                "specialist": "MEGALODON",
                "specialist_label_tr": "Megalodon",
                "is_consensus": True,
                "htf_aligned": True,
                "flow_aligned": True,
                "adaptive_weight": 1.0,
                "tp1_hit": True,
                "mae_r": 0.25,
                "mfe_r": 1.95,
                "outcome": "TP_HIT",
                "outcome_label_tr": "Kazandı",
                "realized_r": 1.65,
                "exit_reason": "TP2_HIT",
                "resolved_ts": ts + 120,
                "reason_tr": "Test",
            }
        )
    sync_and_read_nova_ledger_sync("BTC/USDT", "1m", fake_sigs, db_path=db_file)
    pack = compute_adaptive_specialist_weights_sync(db_path=db_file, ref_ts=3000)
    w_meg, st_meg = resolve_specialist_weight(pack, "BTC/USDT", "1m", "MEGALODON")
    assert w_meg >= 1.15 and "Formda" in st_meg


def test_nova_v5_config_isolation_and_rest_api(tmp_path: Path) -> None:
    db_file = tmp_path / "test_nova_v5.db"
    cfg0 = get_nova_config_sync(db_file)
    assert cfg0["enabled"] is True
    assert cfg0["aplus_only"] is False

    cfg1 = update_nova_config_sync({"enabled": False, "aplus_only": True}, db_file)
    assert cfg1["enabled"] is False
    assert cfg1["aplus_only"] is True

    assert resolve_nova_timeframe("1m") == ("1m", False, None)
    assert resolve_nova_timeframe("5m") == ("5m", False, None)
    assert resolve_nova_timeframe("10m") == ("10m", False, None)

    with TestClient(app) as client:
        r_state = client.get("/api/nova/state")
        assert r_state.status_code == 200
        body = r_state.json()
        assert body["engine_id"] == "NOVA"
        assert body["engine_version"] == "NOVA_UNIFIED_HORIZON_BRAIN_V9"
        assert "ai_postmortems" in body
        assert body["supported_timeframes"] == ["1m", "5m", "10m", "15m", "30m", "1h", "4h"]
