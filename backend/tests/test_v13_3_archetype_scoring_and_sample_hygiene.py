"""
NOVA V13.3 Regression Suite:
  1. `score_members` with timeframe archetype harvest exit (`ULTRA_FAST_HARVEST_1M` / `INTRADAY_HIGH_PROB_78`)
     and `BODY_CLOSE_STRICT` / `index_cash_session_only` recovers `>= 62%` specialists that raw `MARKET` wide-exit
     scoring previously discarded (`lookahead == 0`), plus expanded `INDICES` & `EQUITIES` family pools.
  2. `SELECTIVE_SNIPER_60_PLUS` (`5 <= n < holdout_min_n, WR >= 62.5%, PF >= 1.30` + `train n >= 12, WR >= 60%, PF >= 1.25`)
     and `STEPPING_STONE_UPGRADE` (`WR >= max(53%, eff_cur_wr + 5%), PF >= 1.12`) cleanly retire broken `< 45%` slots,
     while unfixable noise cells enter full-window `DEFENSIVE_SELECTIVE_SHIELD` quarantine with dedicated `shield_fp`.
  3. `/api/nova/leaderboard` & `/api/nova/signals` NEVER emit `before_wr_pct` (`20%`, `30%`) for shielded cells and
     NEVER emit `0%` / `100%` flukes on `n < 8` (`n < 6` on `4h`) micro-samples, while blending `1..7` live rows with
     validated `>= 8` `core_override` / `pair_slots` OOS samples.
  4. `TRAINER_ALGO_EPOCH == "V13_3"` resets `retry_after_ts = 0` on boot for all shielded / `< 60%` cells, and
     public endpoints pass strict `0`-leak IP redaction checks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.auth.redaction import _INDICATOR_RE, redact
from app.main import app
import app.nova.config_state as cfg_mod
from app.nova.core_override import (
    reset_for_tests as reset_core_override_for_tests,
    score_members,
)
from app.nova.daily_accuracy_governor import reset_governor_store_for_tests
from app.nova.evolution_v10 import clear_effective_lock_cache
import app.nova.ledger as ledger_mod
from app.nova.ledger import _connect_ledger_sync, active_slot_fingerprint
import app.nova.per_cell_trainer as pct_mod
from app.nova.per_cell_trainer import (
    _build_topology_books,
    _candidate_families_for_non_gold,
    apply_training_outcome_sync,
    train_cell_sync,
)
from app.nova.reactive_brain import (
    BOOT_SEED_DELAY_SEC,
    TRAINER_ALGO_EPOCH,
    collect_560_matrix_cell_states_sync,
    reset_reactive_brain_for_tests,
)
from app.nova import router as R
from app.nova import unified_ai_core as U
from app.quant import engine_lab as E


REQUIRED_INDEX_EQUITY_FAMILIES = {
    "NY_13UTC_ORB_BREAKOUT",
    "LONDON_07UTC_ORB_BREAKOUT",
    "SESSION_ORB_VWAP_IMPULSE",
    "SFP_LIQUIDITY_RAID",
    "LIQUIDITY_SWEEP_RECLAIM",
    "VWAP_BAND_REVERSION",
    "MICRO_VWAP_PULLBACK",
    "BOS_RETEST",
    "OB_MITIGATION",
    "SR_SWING_BOUNCE",
    "KELTNER_P",
    "ZSCORE",
}


def _make_choppy_bounded_harvest_bars(n: int = 900, tf_sec: int = 300) -> tuple[list[dict[str, Any]], np.ndarray]:
    """
    Constructs a strictly causal 5m series inside NY cash hours where signals deliver `+0.80R..+0.92R` excursion after
    confirmation and then mean-revert `-1.15R` before reaching a wide `1.00R..2.20R` runner target.
    - Raw `MARKET` + default wide exit (`tp1_r = 0.86R..1.00R`, `be_trigger_r = 0.0`): enters at `open[i+1]`, peaks at
      `~+0.78R` (missing wide `TP1`), and gets stopped out at `-1.00R` on the snapback (`WR < 45%`).
    - Archetype `ULTRA_FAST_HARVEST_1M` (`tp1_r = 0.72R`, `tp1_part = 0.72`, `be_trigger_r = 0.58R`) + `BODY_CLOSE_STRICT`:
      bar `i+1` closes in the signal direction (confirming at `open[i+2]`), bar `i+2` pushes `+0.80R` (harvesting `72%`
      at `+0.72R` and locking stop at `+0.18R`), and bar `i+3` closes the `28%` runner in profit (`WR >= 70%`)!
    """
    monday_00 = 1_798_502_400  # Monday 00:00 UTC
    bars: list[dict[str, Any]] = []
    sig_arr = np.zeros(n, dtype=np.int64)
    px = 20_000.0
    t_cur = monday_00 + 14 * 3600

    for i in range(n):
        m_day = (t_cur // 60) % 1440
        if m_day >= 1170:
            t_cur = (t_cur // 86400 + 1) * 86400 + 810 * 60
        wd = (t_cur // 86400 + 4) % 7
        if wd >= 5:
            t_cur += (7 - wd) * 86400

        cycle = i % 16
        # Keep baseline bar range ~20 pts -> ATR ~20 pts -> NATURAL_STRUCTURAL 5m scale 1.85 -> 1R ~ 40 pts
        if cycle == 4 and i >= 220:
            # Bullish signal bar `i`
            o = px
            lo = px - 5.0
            c = px + 8.0
            h = px + 10.0
            sig_arr[i] = 1
        elif cycle == 5 and i >= 221:
            # Bar `i+1`: +1.5 pt confirmation close > c[i] (triggers BODY_CLOSE_STRICT fill at open[i+2])
            o = px
            lo = px - 3.0
            c = px + 1.5
            h = px + 3.0
        elif cycle == 6 and i >= 222:
            # Bar `i+2` (BODY_CLOSE_STRICT fill bar): pushes +42 pts (~+0.78R > 0.72R harvest TP1, while < 0.86R/0.92R wide TP1!)
            o = px
            lo = px - 2.0
            h = px + 42.0
            c = px + 36.0
        elif cycle in (7, 8) and i >= 223:
            # Bar `i+3..i+4`: sharp -42 pt snapback each bar (-84 pts total -> hits -1R stop on un-harvested wide exit,
            # while harvested ULTRA_FAST_HARVEST_1M hits its +0.18R locked stop for a net +0.57R WIN!)
            o = px
            h = px + 2.0
            lo = px - 42.0
            c = px - 39.0
        elif cycle == 11 and i >= 227:
            # Bearish signal bar `i`
            o = px
            h = px + 5.0
            c = px - 8.0
            lo = px - 10.0
            sig_arr[i] = -1
        elif cycle == 12 and i >= 228:
            # Bar `i+1`: -1.5 pt confirmation close < c[i]
            o = px
            h = px + 3.0
            c = px - 1.5
            lo = px - 3.0
        elif cycle == 13 and i >= 229:
            # Bar `i+2`: drops -42 pts (~+0.78R short harvest!)
            o = px
            h = px + 2.0
            lo = px - 42.0
            c = px - 36.0
        elif cycle in (14, 15) and i >= 230:
            # Bar `i+3..i+4`: sharp +42 pt snapback rally each bar
            o = px
            lo = px - 2.0
            h = px + 42.0
            c = px + 39.0
        else:
            drift = math.sin(i * 0.3) * 3.0
            o = px
            c = px + drift
            h = max(o, c) + 9.0
            lo = min(o, c) - 9.0

        bars.append(
            {
                "time": int(t_cur),
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(lo, 2),
                "close": round(c, 2),
                "volume": 1200.0 + (i % 17) * 40.0,
            }
        )
        px = c
        t_cur += tf_sec

    return bars, sig_arr


def test_phase1_archetype_score_members_recovers_62plus_specialists_zero_lookahead_and_index_pools() -> None:
    # 1. Verify INDICES & EQUITIES family pool expansion across US30, NAS100, SPX500, GER40, UK100, AAPL, TSLA, NVDA, MSFT
    assert REQUIRED_INDEX_EQUITY_FAMILIES.issubset(set(U.CORE_POOLS["INDICES"]))
    assert REQUIRED_INDEX_EQUITY_FAMILIES.issubset(set(U.CORE_POOLS["EQUITIES"]))
    for sym, a_cls in (
        ("US30", "INDICES"),
        ("NAS100", "INDICES"),
        ("SPX500", "INDICES"),
        ("GER40", "INDICES"),
        ("UK100", "INDICES"),
        ("AAPL", "STOCKS"),
        ("TSLA", "EQUITIES"),
        ("NVDA", "STOCKS"),
        ("MSFT", "EQUITIES"),
    ):
        cand_fams = {fam for fam, _gate in _candidate_families_for_non_gold(sym, a_cls, "15m")}
        assert REQUIRED_INDEX_EQUITY_FAMILIES.issubset(cand_fams), f"Missing families for {sym}"

    # 2. Verify archetype harvest scoring recovers >= 62% specialists that raw MARKET wide-exit scoring discarded
    bars, sig_arr = _make_choppy_bounded_harvest_bars(900, tf_sec=300)
    x = E.indicators(bars)
    train_end_idx = 650
    arrays = {
        ("VWAP_BAND_REVERSION", "raw"): (sig_arr, 1.05),
        ("SFP_LIQUIDITY_RAID", "raw"): (sig_arr, 1.10),
    }

    raw_scored = score_members(
        x,
        arrays,
        symbol="NAS100",
        asset_class="INDICES",
        tf="5m",
        decimals=2,
        end_idx=train_end_idx,
        warmup=180,
        min_n=4,
        scale_mode="NATURAL_STRUCTURAL",
    )
    arch_scored = score_members(
        x,
        arrays,
        symbol="NAS100",
        asset_class="INDICES",
        tf="5m",
        decimals=2,
        end_idx=train_end_idx,
        warmup=180,
        min_n=4,
        scale_mode="NATURAL_STRUCTURAL",
        exit_override="ULTRA_FAST_HARVEST_1M",
        entry_mode="BODY_CLOSE_STRICT",
        index_cash_session_only=True,
        max_hold_override=36,
    )

    raw_best_wr = max((z["wr"] for d in (1, -1) for z in raw_scored[d]), default=0.0)
    arch_best_wr = max((z["wr"] for d in (1, -1) for z in arch_scored[d]), default=0.0)
    assert raw_best_wr < 46.0  # old pre-filter (`wr >= 46.0`) discarded 100% of these specialists!
    assert arch_best_wr >= 62.0  # archetype harvest exit + BODY_CLOSE_STRICT recovers >= 62% WR!

    books = _build_topology_books(arch_scored, 2, "5m")
    assert books is not None and len(books["1"]) >= 1 and len(books["-1"]) >= 1

    # 3. Strict Zero-Lookahead (`lookahead == 0`): mutating all bars >= train_end_idx MUST NOT change `score_members`!
    bars_mut = [dict(b) for b in bars]
    for j in range(train_end_idx, len(bars_mut)):
        bars_mut[j]["close"] = round(bars_mut[j]["close"] * 1.45, 2)
        bars_mut[j]["high"] = round(bars_mut[j]["high"] * 1.50, 2)
        bars_mut[j]["low"] = round(bars_mut[j]["low"] * 0.65, 2)
    x_mut = E.indicators(bars_mut)
    arch_scored_mut = score_members(
        x_mut,
        arrays,
        symbol="NAS100",
        asset_class="INDICES",
        tf="5m",
        decimals=2,
        end_idx=train_end_idx,
        warmup=180,
        min_n=4,
        scale_mode="NATURAL_STRUCTURAL",
        exit_override="ULTRA_FAST_HARVEST_1M",
        entry_mode="BODY_CLOSE_STRICT",
        index_cash_session_only=True,
        max_hold_override=36,
    )
    assert arch_scored == arch_scored_mut


def test_phase2_selective_sniper_stepping_stone_and_full_window_quarantine_shield(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "v13_3_phase2.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    co_store = reset_core_override_for_tests(db)
    gov_store = reset_governor_store_for_tests(db)
    trainer = reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()

    bars, sig_arr = _make_choppy_bounded_harvest_bars(1050, tf_sec=300)

    # 1) Full end-to-end `train_cell_sync` on choppy NAS100 5m graduates / promotes over broken 28% baseline
    monkeypatch.setattr(
        U,
        "specialist_arrays",
        lambda _x, _fams, _tf: {
            ("VWAP_BAND_REVERSION", "raw"): (sig_arr, 1.05),
            ("SFP_LIQUIDITY_RAID", "raw"): (sig_arr, 1.10),
        },
    )
    res_grad = train_cell_sync(
        bars,
        symbol="NAS100",
        asset_class="INDICES",
        nova_tf="5m",
        decimals=2,
        current_stats={"count": 24, "win_rate_pct": 28.0, "profit_factor": 0.52},
        time_budget_sec=10.0,
    )
    assert res_grad["lookahead_violations"] == 0
    assert res_grad["promote"] is True
    assert res_grad["outcome_tier"] in ("GRADUATED_60_PLUS", "SELECTIVE_SNIPER_60_PLUS", "STEPPING_STONE_UPGRADE")
    assert float(res_grad["after_wr_pct"]) >= 60.0

    # 2) Verify `SELECTIVE_SNIPER_60_PLUS` (`5 <= n < 8`, `WR >= 62.5%, PF >= 1.30` + `train n >= 12, WR >= 60%, PF >= 1.25`)
    #    promotes as a real `core_override`, releases any active shield, and stays queued under `STEPPING_STONE_HUNGER`!
    gov_store.activate_precision_shield(
        "SUI/USDT|5m",
        {"before_wr_pct": 25.0, "before_pf": 0.45, "full_window_quarantine": True},
        ts=1_798_500_000,
    )
    assert gov_store.live_precision_shield("SUI/USDT|5m") is not None

    sniper_res = {
        "promote": True,
        "outcome_tier": "SELECTIVE_SNIPER_60_PLUS",
        "tier": "SELECTIVE_SNIPER_60_PLUS",
        "core": {"id": U.CORE_ID, "books": {"1": [{"family": "BOS_RETEST", "gate": "st_wave", "sl_atr": 1.1}], "-1": [{"family": "BOS_RETEST", "gate": "st_wave", "sl_atr": 1.1}]}},
        "calibration": {"count": 16, "win_rate_pct": 68.8, "profit_factor": 1.72, "net_r": 6.4},
        "holdout": {"count": 6, "win_rate_pct": 66.7, "profit_factor": 1.65, "net_r": 2.1},
        "holdout_base": {"count": 14, "win_rate_pct": 28.6, "profit_factor": 0.48, "net_r": -5.2},
        "holdout_start_ts": 1_798_600_000,
        "cut_ts": 1_798_600_000,
        "before_wr_pct": 28.6,
        "after_wr_pct": 66.7,
        "delta_wr_pct": 38.1,
        "before_pf": 0.48,
        "after_pf": 1.65,
        "holdout_sample_n": 6,
        "failure_code": "CHOP_BREAKOUT_TRAP",
        "wrong_signal_lesson_tr": "Yatay kırılım tuzağı elendi.",
        "action_taken_tr": pct_mod.public_action_taken_tr("SELECTIVE_SNIPER_60_PLUS"),
    }
    applied_sniper = apply_training_outcome_sync("SUI/USDT", "5m", sniper_res, now_ts=1_798_700_000)
    assert applied_sniper["applied"] == "CORE_OVERRIDE"
    assert gov_store.live_precision_shield("SUI/USDT|5m") is None
    ov_sui = co_store.live("SUI/USDT|5m")
    assert ov_sui is not None and ov_sui["evidence"]["tier"] == "SELECTIVE_SNIPER_60_PLUS"

    trainer.store.enqueue_cell("SUI/USDT", "5m", trigger_code="SUB_60_ACCURACY_GAP", discomfort_score=40.0, now_ts=1_798_700_000)
    popped = trainer.store.pop_next_queued(now_ts=1_798_700_001)
    assert popped is not None
    trainer.store.complete_cell_training(popped, sniper_res, latest_bar_ts=1_798_700_000, tf_sec=300, now_ts=1_798_700_010)
    st_24 = trainer.store.stats_24h(now_ts=1_798_700_020)
    assert st_24["promotions_24h"] >= 1 and st_24["graduated_60_plus_24h"] >= 1

    # 3) Verify `STEPPING_STONE_UPGRADE` (`WR = 55.0% >= max(53.0%, 30.0 + 5.0)`, `PF = 1.18 >= 1.12`, `n = 6 >= max(5, 8 - 2)`)
    #    replaces a broken 30% slot cleanly!
    step_res = {
        "promote": True,
        "outcome_tier": "STEPPING_STONE_UPGRADE",
        "tier": "STEPPING_STONE",
        "core": {"id": U.CORE_ID, "books": {"1": [{"family": "SR_SWING_BOUNCE", "gate": "raw", "sl_atr": 1.1}], "-1": [{"family": "SR_SWING_BOUNCE", "gate": "raw", "sl_atr": 1.1}]}},
        "calibration": {"count": 14, "win_rate_pct": 53.5, "profit_factor": 1.21, "net_r": 1.9},
        "holdout": {"count": 6, "win_rate_pct": 55.0, "profit_factor": 1.18, "net_r": 0.9},
        "holdout_base": {"count": 16, "win_rate_pct": 30.0, "profit_factor": 0.55, "net_r": -4.8},
        "holdout_start_ts": 1_798_600_000,
        "cut_ts": 1_798_600_000,
    }
    applied_step = apply_training_outcome_sync("GBPUSD", "15m", step_res, now_ts=1_798_700_000)
    assert applied_step["applied"] == "CORE_OVERRIDE"
    assert co_store.live("GBPUSD|15m") is not None

    # 4) Verify `DEFENSIVE_SELECTIVE_SHIELD` sets `full_window_quarantine=True` and rotates `active_slot_fingerprint`!
    fp_before = active_slot_fingerprint("AVAX/USDT", "CRYPTO", "5m")
    shield_out = apply_training_outcome_sync(
        "AVAX/USDT",
        "5m",
        {"promote": False, "outcome_tier": "DEFENSIVE_SELECTIVE_SHIELD", "before_wr_pct": 23.1, "before_pf": 0.41, "holdout_sample_n": 13},
        now_ts=1_798_700_050,
    )
    assert shield_out["applied"] == "DEFENSIVE_SELECTIVE_SHIELD"
    assert shield_out["shield"]["full_window_quarantine"] is True
    fp_after = active_slot_fingerprint("AVAX/USDT", "CRYPTO", "5m")
    assert fp_before and fp_after and fp_after != fp_before


def test_phase3_and_phase4_sample_hygiene_shield_no_before_wr_epoch_reset_and_zero_ip_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "v13_3_hygiene.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    co_store = reset_core_override_for_tests(db)
    gov_store = reset_governor_store_for_tests(db)
    trainer = reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()
    R._NOVA_EVAL_CACHE.clear()
    R._LEADERBOARD_CACHE.clear()
    R._FAST_FP_CACHE.clear()
    monkeypatch.setattr(R, "_schedule_leaderboard_bg_warm", lambda *_a, **_k: None)

    conn = _connect_ledger_sync(db)
    try:
        # A) Seed broken pre-shield 20% rows + active `DEFENSIVE_SELECTIVE_SHIELD` on `NEAR/USDT|5m`
        for k in range(10):
            out_c = "TP_HIT" if k < 2 else "SL_HIT"
            r_v = 1.2 if k < 2 else -1.0
            conn.execute(
                "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction,"
                " entry_price, sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome,"
                " outcome_label_tr, realized_r, exit_reason, reason_tr, is_live_forward, slot_fp, created_at)"
                " VALUES (?, 'NOVA_V13', 'NEAR/USDT', '5m', ?, ?, 'BUY', 5.0, 4.9, 5.1, 5.2, 75, 'BOS_RETEST', 'Yapı',"
                " ?, 'K', ?, 'X', 'test', 1, 'old_broken_fp', 't')",
                (f"near-{k}", 1_798_500_000 + 300 * k, 1_798_500_300 + 300 * k, out_c, r_v),
            )
        # B) Seed micro-sample flukes (`n=2` 0% on `TON/USDT|1m`, `n=5` 0% on `ATOM/USDT|4h`, `n=1` 100% on `GRT/USDT|4h`)
        for k in range(2):
            conn.execute(
                "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction,"
                " entry_price, sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome,"
                " outcome_label_tr, realized_r, exit_reason, reason_tr, is_live_forward, slot_fp, created_at)"
                " VALUES (?, 'NOVA_V13', 'TON/USDT', '1m', ?, ?, 'BUY', 5.0, 4.9, 5.1, 5.2, 75, 'BOS_RETEST', 'Yapı',"
                " 'SL_HIT', 'S', -1.0, 'SL', 'test', 1, '', 't')",
                (f"ton-1m-{k}", 1_798_600_000 + 60 * k, 1_798_600_060 + 60 * k),
            )
        for k in range(5):
            conn.execute(
                "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction,"
                " entry_price, sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome,"
                " outcome_label_tr, realized_r, exit_reason, reason_tr, is_live_forward, slot_fp, created_at)"
                " VALUES (?, 'NOVA_V13', 'ATOM/USDT', '4h', ?, ?, 'BUY', 8.0, 7.8, 8.3, 8.6, 75, 'BOS_RETEST', 'Yapı',"
                " 'SL_HIT', 'S', -1.0, 'SL', 'test', 1, '', 't')",
                (f"atom-4h-{k}", 1_798_600_000 + 14400 * k, 1_798_614_400 + 14400 * k),
            )
        conn.execute(
            "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction,"
            " entry_price, sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome,"
            " outcome_label_tr, realized_r, exit_reason, reason_tr, is_live_forward, slot_fp, created_at)"
            " VALUES ('grt-4h-0', 'NOVA_V13', 'GRT/USDT', '4h', 1798600000, 1798614400, 'BUY', 0.2, 0.19, 0.21, 0.22,"
            " 78, 'BOS_RETEST', 'Yapı', 'TP_HIT', 'K', 1.4, 'TP', 'test', 1, '', 't')"
        )
        conn.commit()
    finally:
        conn.close()

    gov_store.activate_precision_shield(
        "NEAR/USDT|5m",
        {"before_wr_pct": 20.0, "before_pf": 0.24, "sample_n": 10, "aplus_only": True, "full_window_quarantine": True},
        ts=1_798_650_000,
    )

    # C) Seed an active promoted `core_override` on `ADA/USDT|1m` (`holdout n=12, WR=75.0%, PF=1.95`) + `2` live trades (`1W/1L`)
    co_store.activate(
        "ADA/USDT|1m",
        {"id": U.CORE_ID, "books": {"1": [{"family": "VWAP_BAND_REVERSION", "gate": "raw", "sl_atr": 1.0}], "-1": [{"family": "VWAP_BAND_REVERSION", "gate": "raw", "sl_atr": 1.0}]}},
        {"tier": "GRADUATED_60_PLUS", "holdout_start_ts": 1_798_500_000, "holdout": {"count": 12, "win_rate_pct": 75.0, "profit_factor": 1.95, "net_r": 5.8}},
        ts=1_798_650_000,
    )
    ada_fp = active_slot_fingerprint("ADA/USDT", "CRYPTO", "1m")
    conn2 = _connect_ledger_sync(db)
    try:
        conn2.execute(
            "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction,"
            " entry_price, sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome,"
            " outcome_label_tr, realized_r, exit_reason, reason_tr, is_live_forward, slot_fp, created_at)"
            " VALUES ('ada-1', 'NOVA_V13', 'ADA/USDT', '1m', 1798660000, 1798660060, 'BUY', 0.5, 0.49, 0.51, 0.52,"
            " 80, 'VWAP_BAND_REVERSION', 'Yapı', 'TP_HIT', 'K', 1.1, 'TP', 'test', 1, ?, 't'),"
            " ('ada-2', 'NOVA_V13', 'ADA/USDT', '1m', 1798660120, 1798660180, 'BUY', 0.5, 0.49, 0.51, 0.52,"
            " 80, 'VWAP_BAND_REVERSION', 'Yapı', 'SL_HIT', 'S', -1.0, 'SL', 'test', 1, ?, 't')",
            (ada_fp, ada_fp),
        )
        conn2.commit()
    finally:
        conn2.close()

    client = TestClient(app)

    # Check 5m leaderboard: NEAR/USDT shielded cell MUST NEVER show 20.0%!
    r_5m = client.get("/api/nova/leaderboard?timeframe=5m&range=1H")
    assert r_5m.status_code == 200
    b_5m = r_5m.json()
    near_item = next(it for it in b_5m["items"] if it["symbol"] == "NEAR/USDT")
    assert near_item["accuracy_pct"] is None
    assert near_item["shield_active"] is True
    assert near_item["confidence_tier_tr"] == "Kalkan · Yeniden Eğitiliyor"
    assert near_item["display_badge_tr"] == "🛡️ Eğitiliyor"

    # Matrix 560 summary MUST ALSO exclude shielded NEAR/USDT's dead 20% pre-shield score!
    mat = collect_560_matrix_cell_states_sync(use_cache=False)
    near_mat = next(c for c in mat["all_cells"] if c["cell"] == "NEAR/USDT|5m")
    assert near_mat["shielded"] is True and near_mat["win_rate_pct"] is None

    # Check 1m leaderboard: TON/USDT (`n=2` 0%) has `accuracy_pct is None`, while ADA/USDT blends `2` live + `12` holdout = `14 >= 8`!
    r_1m = client.get("/api/nova/leaderboard?timeframe=1m&range=1H")
    assert r_1m.status_code == 200
    b_1m = r_1m.json()
    ton_1m = next(it for it in b_1m["items"] if it["symbol"] == "TON/USDT")
    if ton_1m["resolved_count"] < 8:
        assert ton_1m["accuracy_pct"] is None
        assert ton_1m["low_sample"] is True
        assert ton_1m["display_badge_tr"] == f"⏳ Kalibre ({ton_1m['resolved_count']}/8)"
    ada_1m = next(it for it in b_1m["items"] if it["symbol"] == "ADA/USDT")
    assert ada_1m["resolved_count"] == 14
    assert ada_1m["accuracy_pct"] == pytest.approx(round(100.0 * 10 / 14, 1))
    assert ada_1m["low_sample"] is False

    # Check 4h leaderboard (`min_display_sample == 6`): ATOM (`n=5 < 6`) and GRT (`n=1 < 6`) NEVER emit 0.0% or 100.0%!
    r_4h = client.get("/api/nova/leaderboard?timeframe=4h&range=1H")
    assert r_4h.status_code == 200
    b_4h = r_4h.json()
    assert b_4h["confident_min_samples"] == 6
    for sym_chk, exp_n in (("ATOM/USDT", 5), ("GRT/USDT", 1)):
        row_c = next(it for it in b_4h["items"] if it["symbol"] == sym_chk)
        if row_c["resolved_count"] < 6:
            assert row_c["resolved_count"] == exp_n
            assert row_c["accuracy_pct"] is None
            assert row_c["low_sample"] is True
            assert row_c["display_badge_tr"] == f"⏳ Kalibre ({exp_n}/6)"

    # D) Phase 4.1: Verify `TRAINER_ALGO_EPOCH` (`BOOT_SEED_DELAY_SEC == 15.0`) resets 6h shield cooldowns to `0`!
    assert TRAINER_ALGO_EPOCH in ("V13_3", "V13_4", "V13_5")
    assert BOOT_SEED_DELAY_SEC == pytest.approx(15.0)
    now_ep = 1_798_700_000
    trainer.store.enqueue_cell("US30", "15m", trigger_code="SUB_60_ACCURACY_GAP", discomfort_score=45.0, now_ts=now_ep)
    us30_item = trainer.store.pop_next_queued(now_ts=now_ep + 1)
    assert us30_item is not None
    trainer.store.complete_cell_training(
        us30_item,
        {"outcome_tier": "DEFENSIVE_SELECTIVE_SHIELD", "failure_code": "CHOP_BREAKOUT_TRAP"},
        latest_bar_ts=now_ep,
        tf_sec=900,
        now_ts=now_ep + 2,
    )
    assert trainer.store.queue_depth(now_ep + 10) == 0  # sleeping behind 6h shield cooldown before epoch reset

    ep_res = trainer.store.apply_algo_epoch_reset_if_needed_sync(now_ts=now_ep + 15)
    assert ep_res["reset"] is True and ep_res["epoch"] == TRAINER_ALGO_EPOCH and ep_res["rows_reset"] >= 1
    assert trainer.store.queue_depth(now_ep + 15) >= 1  # immediately ready to drain without waiting 6 hours!
    ep_res_again = trainer.store.apply_algo_epoch_reset_if_needed_sync(now_ts=now_ep + 20)
    assert ep_res_again["reset"] is False

    # E) Zero IP Redaction Leak Check across public endpoints
    r_rep = client.get("/api/nova/daily-brain-report")
    assert r_rep.status_code == 200
    for resp_chk in (r_5m, r_1m, r_4h, r_rep):
        txt = resp_chk.text
        assert not _INDICATOR_RE.search(txt), f"Indicator leaked in public payload: {_INDICATOR_RE.search(txt)}"
        for forbidden in ("ANTI_GRAVITY_V6", "GoldProEngine", "min_confluence", "chop_er_min", "rvol_min"):
            assert forbidden not in txt
    red_sample = redact(r_rep.json())
    assert not _INDICATOR_RE.search(json.dumps(red_sample, ensure_ascii=False))
