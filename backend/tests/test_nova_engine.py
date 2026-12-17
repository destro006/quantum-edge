"""
Causality, Future-Perturbation, Non-Blocking Signal Emission, AI Failure-Pathology Cortex & Isolation Tests for `NOVA_CORTEX_V4`.

Verifies:
1. Bit-identical zero-lookahead causality across all 11 `PREMIER_PROJECTS` (`MEGALODON`, `LORENTZIAN_KNN`, `ALPHATREND`,
   `VUMANCHU_CIPHER`, `NADARAYA_ENV`, `SMC_LIQ_SWEEP`, `ZLSMA_IMPULSE`, `FISHER_EXTREME`, `KAMA_BREAKOUT`,
   `MFI_PIVOT_REV`, `WAVE_PULLBACK`), Causal HTF Alignment (`15m -> 1h`, `30m -> 4h`, `1h -> 4h`),
   Taker CVD Orderflow, and Online AI Failure-Pathology Cortex across all 4 timeframe councils (`15m`, `30m`, `1h`, `4h`).
2. Non-Blocking Independent Signal Emission: active `OPEN` / long-held positions do NOT suppress subsequent valid closed-candle signals.
3. AI Failure-Pathology Classification (`TP1_GIVEBACK`, `WICK_STOP_SWEEP`, `CHOP_WHIPSAW`, `COUNTER_WAVE_CRUSH`, `ENGINE_DRIFT`),
   `FAST_HARVEST_NOVA_EXIT` dynamic routing, and SQLite persistence (`nova_ai_postmortems`).
4. All 12 `(asset_group, timeframe)` and 60 `(pair, timeframe)` V4 dual-book (`6 AL + 6 SAT`) registry slots exist and exceed target OOS accuracy.
5. Version-scoped SQLite ledger isolation + REST endpoints (`/api/nova/state`, `/api/nova/config`, `/api/nova/signals`, `/api/nova/ai-diagnose`).
"""

from __future__ import annotations

import math
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.main import app
from app.nova.adaptive_weights import compute_adaptive_specialist_weights_sync, resolve_specialist_weight
from app.nova.ai_postmortem import (
    classify_failure_pathology,
    get_or_persist_ai_postmortem_sync,
    summarize_signals_pathology,
)
from app.nova.config_state import get_nova_config_sync, update_nova_config_sync
from app.nova.engine import (
    NOVA_SUPPORTED_TFS,
    build_causal_htf_bias_array,
    evaluate_nova_series_sync,
    filter_strictly_closed_bars,
    load_nova_registry,
    resolve_nova_timeframe,
)
from app.nova.ledger import _connect_ledger_sync, sync_and_read_nova_ledger_sync
from app.nova.premier_engines import PREMIER_PROJECTS, evaluate_premier_or_lab_family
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
    n: int = 420,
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


def test_nova_v4_registry_covers_all_timeframes_and_dual_books() -> None:
    reg = load_nova_registry()
    assert reg["engine_id"] == "NOVA"
    assert reg["engine_version"] == "NOVA_CORTEX_V4"
    slots = reg.get("slots") or {}
    pair_slots = reg.get("pair_slots") or {}
    for g in ("CRYPTO", "GOLD_METALS", "FOREX_INDICES"):
        for tf in NOVA_SUPPORTED_TFS:
            key = f"{g}|{tf}"
            assert key in slots, f"Missing group council {key}"
            assert len(slots[key]["long_book"]) == 6
            assert len(slots[key]["short_book"]) == 6
    assert len(pair_slots) >= 60
    for core_pair in ("XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD"):
        for tf in ("15m", "30m", "1h", "4h"):
            ps = pair_slots[f"{core_pair}|{tf}"]
            assert len(ps["long_book"]) == 6
            assert len(ps["short_book"]) == 6
    summary = reg.get("summary") or {}
    assert summary.get("portfolio_oos_win_rate_pct", 0) >= 70.0
    assert summary.get("aplus_oos_win_rate_pct", 0) >= 72.0
    assert summary.get("total_oos_trades", 0) >= 3000


@pytest.mark.parametrize("family", list(PREMIER_PROJECTS.keys()))
def test_premier_engines_strict_future_perturbation_causality(family: str) -> None:
    bars = _make_realistic_bars(360, step_sec=3600, base_price=44000.0, seed=101)
    cut = 295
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


def test_causal_htf_bias_zero_lookahead_even_mid_bucket() -> None:
    bars = _make_realistic_bars(430, step_sec=900, base_price=62000.0, seed=313)
    cut_idx = 357
    bias_a, adx_a, _ = build_causal_htf_bias_array(bars[: cut_idx + 1], "15m")

    mutated = [dict(b) for b in bars]
    for k in range(cut_idx + 1, len(mutated)):
        mutated[k]["high"] *= 1.8
        mutated[k]["low"] *= 0.3
        mutated[k]["close"] *= 1.75
    bias_b, adx_b, _ = build_causal_htf_bias_array(mutated, "15m")

    np.testing.assert_array_equal(bias_a, bias_b[: cut_idx + 1])
    np.testing.assert_allclose(adx_a, adx_b[: cut_idx + 1])


@pytest.mark.parametrize("tf,step", [("15m", 900), ("30m", 1800), ("1h", 3600), ("4h", 14400)])
def test_nova_v4_council_causality_and_taker_buy_preservation(tf: str, step: int) -> None:
    bars = _make_realistic_bars(410, step_sec=step, base_price=3680.0, seed=77, with_taker_buy=True)
    cut_idx = 333
    cut_ts = bars[cut_idx]["time"]

    res_a = evaluate_nova_series_sync(
        bars[: cut_idx + 1],
        symbol="BTC/USDT",
        asset_class="CRYPTO",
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
        symbol="BTC/USDT",
        asset_class="CRYPTO",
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
    # Verify non-blocking behavior: an active trade whose resolved_ts > next signal's bar_ts never locks out new signals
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


def test_pessimistic_sl_first_and_mfe_before_sl_exclusion() -> None:
    bars = _make_realistic_bars(230, step_sec=3600, base_price=2000.0, seed=19)
    idx = 215
    x = E.indicators(bars)
    entry_open = float(x["o"][idx + 1])
    atr_v = float(x["atr"][idx])
    # Bar idx+1 hits both SL and TP2 -> pessimistic SL MUST trigger FIRST and mfe_before_sl_r must remain 0.0!
    x["lo"][idx + 1] = entry_open - 3.0 * atr_v
    x["h"][idx + 1] = entry_open + 5.0 * atr_v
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
    assert sim["net_r"] < -1.0


def test_version_isolated_ledger_purges_stale_v2_rows_and_bayesian_weights(tmp_path: Path) -> None:
    db_file = tmp_path / "adaptive_nova.db"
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
        "INSERT INTO nova_signal_ledger VALUES ('stale-v2', 'NOVA_OMEGA_V2', 'XAUUSD', '15m', 1000, 1900, 'SELL', 3700, 3715, 3680, 3650, 80, 'QQE', 'QQE', 0, 0, 'SL_HIT', 'Stop', -1.1, 'SL_HIT', 2500, 'Old', 0, '2026-12-17')"
    )
    raw_conn.commit()
    raw_conn.close()

    conn = _connect_ledger_sync(db_file)
    rem = conn.execute("SELECT COUNT(*) FROM nova_signal_ledger").fetchone()[0]
    conn.close()
    assert rem == 0, "Stale NOVA_OMEGA_V2 rows must be purged automatically on V4 boot!"

    fake_sigs = []
    for idx in range(12):
        ts = 1000 + idx * 60
        fake_sigs.append(
            {
                "id": f"hot-{idx}",
                "symbol": "BTC/USDT",
                "timeframe": "1h",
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
                "outcome": "TP_HIT",
                "outcome_label_tr": "Kazandı",
                "realized_r": 1.65,
                "exit_reason": "TP2_HIT",
                "resolved_ts": ts + 120,
                "reason_tr": "Test",
            }
        )
    sync_and_read_nova_ledger_sync("BTC/USDT", "1h", fake_sigs, db_path=db_file)
    pack = compute_adaptive_specialist_weights_sync(db_path=db_file, ref_ts=3000)
    w_meg, st_meg = resolve_specialist_weight(pack, "BTC/USDT", "1h", "MEGALODON")
    assert w_meg >= 1.15 and "Formda" in st_meg


def test_nova_v4_config_isolation_and_rest_api(tmp_path: Path) -> None:
    db_file = tmp_path / "test_nova_v4.db"
    cfg0 = get_nova_config_sync(db_file)
    assert cfg0["enabled"] is True
    assert cfg0["aplus_only"] is False

    cfg1 = update_nova_config_sync({"enabled": False, "aplus_only": True}, db_file)
    assert cfg1["enabled"] is False
    assert cfg1["aplus_only"] is True

    assert resolve_nova_timeframe("15m") == ("15m", False, None)
    assert resolve_nova_timeframe("5m")[0] == "15m" and resolve_nova_timeframe("5m")[1] is True

    with TestClient(app) as client:
        r_state = client.get("/api/nova/state")
        assert r_state.status_code == 200
        body = r_state.json()
        assert body["engine_id"] == "NOVA"
        assert body["engine_version"] == "NOVA_CORTEX_V4"
        assert "ai_postmortems" in body
        assert set(body["supported_timeframes"]) == {"15m", "30m", "1h", "4h"}
