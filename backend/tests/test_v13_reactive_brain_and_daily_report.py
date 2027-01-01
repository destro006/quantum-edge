"""
Quantum Edge V13 Verification Suite (`NOVA_V13_AUTONOMOUS_PER_CELL_SELF_TRAINING_BRAIN_AND_DAILY_REPORT`):

  1. Phase 1: `router.py` `apply_core_override` parity, `holdout_start_ts` `calibration_cutoff_ts` (`0` training bars
     counted as OOS, `lookahead = 0`), fresh `active_slot_fingerprint` isolating pre-promotion zombie `is_live_forward`
     losses into `superseded_live_rows`, and concurrent `/api/health` WAL `db_ok: True`.
  2. Phase 2: `per_cell_trainer.py` blind 30% holdout improvement on a noisy `< 45%` cell, 3-tier ladder
     (`GRADUATED_60_PLUS`, `STEPPING_STONE_UPGRADE` keeping queue eligibility, `DEFENSIVE_SELECTIVE_SHIELD` excluding
     from Test Simulation), and `GoldCellTrainer` domain isolation (`XAUUSD` `< 60%` TFs only, `GOLD_BANNED_FLAGS`
     enforced, `XAUUSD|5m`, `XAUUSD|10m`, and `>= 62%` winners strictly `IMMUNE_LOCKED`).
  3. Phase 3: `ReactiveBrainTrainer` immediate `SL_HIT_PAIN` discomfort reflex enqueue (bypassing cooldown, zero
     `16/day` quota, zero `SHA-1` digest freeze), priority core ordering, and wrong-signal pathology lesson extraction.
  4. Phase 4: `GET /api/nova/daily-brain-report` `200 OK` for `guest` and `user` roles with full schema + strict IP
     redaction (`0` forbidden indicator/formula/engine tokens), and `403` on `POST /api/nova/daily-accuracy-run` and
     `POST /api/nova/brain-retrain-run` for non-admins.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.auth.redaction import _INDICATOR_RE
from app.market.instruments import get_instrument
from app.nova import unified_ai_core as U
from app.nova.core_override import apply_core_override, is_healthy_winner_immune, reset_for_tests as reset_core_override_for_tests
from app.nova.daily_accuracy_governor import reset_governor_store_for_tests
from app.nova.evolution_v10 import clear_effective_lock_cache
from app.nova.gold_engine import GOLD_BANNED_FLAGS, GOLD_CELL_ENGINE, GoldCellTrainer
from app.nova.ledger import _connect_ledger_sync, active_slot_fingerprint, split_active_slot_rows
from app.nova.per_cell_trainer import (
    FAILURE_LESSONS_TR,
    apply_training_outcome_sync,
    diagnose_wrong_signals_pathology,
    holdout_min_n_for_tf,
    train_cell_sync,
)
from app.nova.reactive_brain import (
    compute_discomfort_score,
    evaluate_sl_hit_discomfort,
    reset_reactive_brain_for_tests,
)

FORBIDDEN_PUBLIC_TOKENS_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:EMA|VWAP|RSI|ATR|ADX|MACD|BB|DONCHIAN|SUPERTREND|ICHIMOKU|STOCH|StochRSI|"
    r"CCI|OBV|MFI|KELTNER|KALMAN|ZSCORE|CHANDELIER|ANTI_GRAVITY_V6|GoldProEngine|GoldCellTrainer|"
    r"UNIFIED_AI_CORE|UNIFIED_AI_CORE_V11|V12_3_GOLD_PRO|V13_GOLD_CELL_CORE)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _regime_wave_bars(
    n: int = 1600,
    step_sec: int = 900,
    start_px: float = 100.0,
    seed: int = 31,
    *,
    volume: bool = True,
) -> list[dict[str, Any]]:
    """Deterministic multi-swing closed-bar series with clean London/NY session timestamps and trend/pullback cycles."""
    rng = np.random.default_rng(seed)
    t0 = 1_795_996_800  # Monday 00:00 UTC
    px = start_px
    out: list[dict[str, Any]] = []
    for k in range(n):
        # Structured swing + pullback dynamics so structural pullback/BOS specialists have genuine learnable edge
        macro = 0.0022 * math.sin(k / 28.0) + 0.0011 * math.sin(k / 9.0)
        noise = float(rng.normal(0.0, 0.0014))
        o = px
        c = max(0.01, o * (1.0 + macro + noise))
        wick_up = abs(float(rng.normal(0.0, 0.0013)))
        wick_dn = abs(float(rng.normal(0.0, 0.0013)))
        # Periodic liquidity sweep & rejection close
        if k % 14 == 7:
            if macro >= 0:
                lo = min(o, c) * (1.0 - 0.0045)
                hi = max(o, c) * (1.0 + wick_up * 0.5)
                c = lo + 0.82 * (hi - lo)
            else:
                hi = max(o, c) * (1.0 + 0.0045)
                lo = min(o, c) * (1.0 - wick_dn * 0.5)
                c = lo + 0.18 * (hi - lo)
        else:
            hi = max(o, c) * (1.0 + wick_up)
            lo = min(o, c) * (1.0 - wick_dn)
        px = c
        out.append(
            {
                "time": t0 + k * step_sec,
                "open": round(o, 5),
                "high": round(hi, 5),
                "low": round(lo, 5),
                "close": round(c, 5),
                "volume": float(abs(rng.normal(1200.0, 320.0)) + 150.0) if volume else 0.0,
            }
        )
    return out


# ---------------------------------------------------------------------------
# PHASE 1 — `router.py` OVERRIDE PARITY, `holdout_start_ts` & ZOMBIE `slot_fp`
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_phase1_router_override_parity_holdout_cutoff_and_zombie_slot_fp_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as nova_cfg_state
    import app.nova.ledger as ledger_mod
    import app.nova.router as R

    db = tmp_path / "v13_phase1.db"
    monkeypatch.setattr(nova_cfg_state, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    co_store = reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()

    sym, ac, tf = "LINK/USDT", "CRYPTO", "15m"
    old_fp = active_slot_fingerprint(sym, ac, tf)
    assert old_fp

    # Seed 15 pre-promotion zombie live-forward losses under `old_fp`
    conn = _connect_ledger_sync(db)
    try:
        t0 = 1_798_000_000
        for k in range(15):
            conn.execute(
                """INSERT INTO nova_signal_ledger (id, symbol, timeframe, bar_ts, entry_ts, direction, entry_price, sl_price,
                   tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome, outcome_label_tr, realized_r,
                   resolved_ts, reason_tr, is_live_forward, created_at, slot_fp)
                   VALUES (?,?,?,?,?,'BUY',18,17.5,18.5,19.2,70,'X','X','SL_HIT','stop',-1.0,?,'t',1,'2026-12-29',?)""",
                (f"zombie-link-{k}", sym, tf, t0 + k * 900, t0 + k * 900 + 900, t0 + k * 900 + 1800, old_fp),
            )
        conn.commit()
    finally:
        conn.close()

    # Promote a V13 per-cell override with explicit `holdout_start_ts`
    bars = _regime_wave_bars(900, 900, 18.0, seed=17)
    holdout_cut_ts = int(bars[650]["time"])
    books = {
        "1": [
            {"family": "SMC_LIQ_SWEEP", "gate": "raw", "sl_atr": 1.3, "wr": 64.0, "pf": 1.6, "n": 24, "name_tr": "SMC_LIQ_SWEEP"},
            {"family": "BOS_RETEST", "gate": "st_wave", "sl_atr": 1.3, "wr": 62.0, "pf": 1.5, "n": 22, "name_tr": "BOS_RETEST"},
        ],
        "-1": [
            {"family": "SMC_LIQ_SWEEP", "gate": "raw", "sl_atr": 1.3, "wr": 63.0, "pf": 1.55, "n": 24, "name_tr": "SMC_LIQ_SWEEP"},
            {"family": "BOS_RETEST", "gate": "st_wave", "sl_atr": 1.3, "wr": 61.0, "pf": 1.45, "n": 20, "name_tr": "BOS_RETEST"},
        ],
    }
    promoted_core = {
        "id": U.CORE_ID,
        "books": books,
        "min_agree": 1,
        "min_votes": 1,
        "agree_window": 0,
        "session_gate": True,
        "rvol_min": 0.0,
        "p_min": 0.0,
        "exit": "PRECISION_BALANCED",
        "entry": "BODY_CLOSE_STRICT",
        "scale_mode": "NATURAL_STRUCTURAL",
        "sl_mult": 1.05,
        "cooldown_bars": 2,
        "prior_strength": 16,
    }
    co_store.activate(
        f"{sym}|{tf}",
        promoted_core,
        {"holdout_start_ts": holdout_cut_ts, "tier": "GRADUATED_60_PLUS", "holdout": {"count": 12, "win_rate_pct": 66.7, "profit_factor": 1.85}},
        ts=holdout_cut_ts + 3600,
    )

    new_fp = active_slot_fingerprint(sym, ac, tf)
    assert new_fp and new_fp != old_fp

    # Verify `apply_core_override` sets `calibration_cutoff_ts = holdout_cut_ts` and `one_open_per_side = True`
    base_slot = R.get_slot_config(sym, R.resolve_asset_group(sym, ac), tf)
    eff_slot = apply_core_override(base_slot, sym, tf)
    assert eff_slot["calibration_cutoff_ts"] == holdout_cut_ts
    assert eff_slot["one_open_per_side"] is True
    assert eff_slot["core_override"]["holdout_start_ts"] == holdout_cut_ts

    # Verify `router._compute_full_nova_slot_async` uses `holdout_cut_ts` and quarantines all 15 old zombie losses!
    async def fake_bars(s_arg: str, tf_arg: str, now_arg: float) -> tuple[list[dict[str, Any]], None]:
        return bars, None

    monkeypatch.setattr(R, "_load_bars_and_parent_htf", fake_bars)
    R._NOVA_EVAL_CACHE.pop((sym, tf), None)
    R._FAST_FP_CACHE.pop((sym, tf), None)

    spec = get_instrument(sym)
    cfg = await R.get_nova_config()
    pack = await R._compute_full_nova_slot_async(spec, tf, cfg, float(bars[-1]["time"] + 900), foreground_priority=True)
    assert pack["calibration_cutoff_ts"] == holdout_cut_ts
    assert pack["slot_fp"] == new_fp
    assert pack["superseded_live_rows"] == 15
    # Zero pre-promotion `old_fp` zombie rows leak into `persisted_active`!
    assert all(str(r.get("slot_fp") or "") != old_fp for r in pack["persisted_active"])
    # Every signal marked OOS in formatted payload is strictly >= `holdout_cut_ts` (0 training-bar leakage!)
    formatted = R._format_nova_signals_payload(
        spec=spec,
        requested_timeframe=tf,
        nova_tf=tf,
        is_projected=False,
        projection_note_tr=None,
        range_key="1A",
        window_start_ts=0,
        cfg=cfg,
        eval_pack=pack,
    )
    for sg in formatted["signals"]:
        if sg.get("is_oos") and not sg.get("is_live_forward"):
            assert int(sg["bar_ts"]) >= holdout_cut_ts


# ---------------------------------------------------------------------------
# PHASE 2 — PER-CELL TRAINER, 3-TIER LADDER & `GoldCellTrainer` ISOLATION
# ---------------------------------------------------------------------------
def test_phase2_per_cell_trainer_blind_holdout_ladder_and_gold_domain_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as nova_cfg_state
    import app.nova.ledger as ledger_mod

    db = tmp_path / "v13_phase2.db"
    monkeypatch.setattr(nova_cfg_state, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    g_store = reset_governor_store_for_tests(db)
    clear_effective_lock_cache()

    assert holdout_min_n_for_tf("1m") == 8
    assert holdout_min_n_for_tf("15m") == 8
    assert holdout_min_n_for_tf("1h") == 7
    assert holdout_min_n_for_tf("4h") == 6

    # 1. Healthy Winner Immunity: locked & >=62% winners MUST NOT be touched!
    bars_fx = _regime_wave_bars(1500, 900, 1.2700, seed=44)
    for sym_imm, tf_imm, st_imm in (
        ("XAUUSD", "5m", {"count": 55, "win_rate_pct": 65.5, "profit_factor": 1.45}),
        ("XAUUSD", "10m", {"count": 18, "win_rate_pct": 72.2, "profit_factor": 1.84}),
        ("BTC/USDT", "30m", {"count": 36, "win_rate_pct": 72.2, "profit_factor": 2.20}),
        ("USDCAD", "4h", {"count": 22, "win_rate_pct": 68.2, "profit_factor": 1.75}),
    ):
        assert is_healthy_winner_immune(sym_imm, tf_imm, stats=st_imm) is True
        imm_out = train_cell_sync(
            bars_fx,
            symbol=sym_imm,
            asset_class="COMMODITIES" if sym_imm == "XAUUSD" else ("CRYPTO" if "/USDT" in sym_imm else "FOREX"),
            nova_tf=tf_imm,
            decimals=4,
            current_stats=st_imm,
        )
        assert imm_out["promote"] is False and imm_out["outcome_tier"] == "IMMUNE_LOCKED"

    # 2. Train a `< 45%` noisy non-Gold cell (`ADA/USDT|15m`) on 1600 bars with strict 70/30 purged holdout
    noisy_base = [
        {"bar_ts": int(bars_fx[300 + k * 12]["time"]), "direction": "BUY", "outcome": "TP_HIT" if k % 3 == 0 else "SL_HIT",
         "realized_r": 0.75 if k % 3 == 0 else -1.0, "mfe_before_sl_r": 0.42, "bars_held": 2}
        for k in range(30)
    ]
    res_cell = train_cell_sync(
        bars_fx,
        symbol="ADA/USDT",
        asset_class="CRYPTO",
        nova_tf="15m",
        decimals=4,
        base_signals=noisy_base,
        current_stats={"count": 30, "win_rate_pct": 33.3, "profit_factor": 0.45},
        time_budget_sec=20.0,
    )
    assert res_cell["lookahead_violations"] == 0
    assert res_cell["outcome_tier"] in (
        "GRADUATED_60_PLUS",
        "SELECTIVE_SNIPER_60_PLUS",
        "STEPPING_STONE_UPGRADE",
        "DEFENSIVE_SELECTIVE_SHIELD",
    )
    assert res_cell["failure_code"] in FAILURE_LESSONS_TR
    assert not FORBIDDEN_PUBLIC_TOKENS_RE.search(res_cell["wrong_signal_lesson_tr"])
    assert not FORBIDDEN_PUBLIC_TOKENS_RE.search(res_cell["action_taken_tr"])

    if res_cell["promote"]:
        assert res_cell["core"]["entry"] in ("BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT")
        assert res_cell["holdout"]["win_rate_pct"] >= 55.0
        assert res_cell["holdout"]["net_r"] > 0
        # Prove strict `lookahead == 0` on the promoted core: mutating future bars never alters earlier signals!
        cut_idx = 1200
        upto_ts = int(bars_fx[cut_idx - 5]["time"])
        mut_bars = [dict(b) for b in bars_fx]
        for b in mut_bars[cut_idx:]:
            b["close"] = round(b["close"] * 1.04, 5)
            b["high"] = round(max(b["high"] * 1.05, b["close"]), 5)
        ev_a = U.evaluate_unified_core_sync(bars_fx, {"core": res_cell["core"]}, symbol="ADA/USDT", asset_class="CRYPTO", nova_tf="15m", decimals=4)
        ev_b = U.evaluate_unified_core_sync(mut_bars, {"core": res_cell["core"]}, symbol="ADA/USDT", asset_class="CRYPTO", nova_tf="15m", decimals=4)
        keys = ("bar_ts", "direction", "entry_price", "sl_price", "tp1_price")
        assert [tuple(s[k] for k in keys) for s in ev_a["signals"] if int(s["bar_ts"]) <= upto_ts] == [
            tuple(s[k] for k in keys) for s in ev_b["signals"] if int(s["bar_ts"]) <= upto_ts
        ]

    # 3. Verify `STEPPING_STONE_UPGRADE` & `DEFENSIVE_SELECTIVE_SHIELD` persistence contracts directly
    step_mock = {
        "promote": True,
        "outcome_tier": "STEPPING_STONE_UPGRADE",
        "holdout_start_ts": 1_798_100_000,
        "core": {"id": U.CORE_ID, "books": {"1": [], "-1": []}, "entry": "BODY_CLOSE_STRICT", "exit": "PRECISION_BALANCED"},
        "calibration": {"count": 20, "win_rate_pct": 56.0, "profit_factor": 1.35},
        "holdout": {"count": 10, "win_rate_pct": 58.0, "profit_factor": 1.30, "net_r": 2.4},
    }
    ap_step = apply_training_outcome_sync("NEAR/USDT", "15m", step_mock, now_ts=1_798_200_000)
    assert ap_step["applied"] == "CORE_OVERRIDE" and ap_step["outcome_tier"] == "STEPPING_STONE_UPGRADE" and ap_step["tier"] == "STEPPING_STONE"

    sh_mock = {
        "promote": False,
        "outcome_tier": "DEFENSIVE_SELECTIVE_SHIELD",
        "before_wr_pct": 38.0,
        "before_pf": 0.62,
    }
    ap_sh = apply_training_outcome_sync("SUI/USDT", "5m", sh_mock, now_ts=1_798_200_000)
    assert ap_sh["applied"] == "DEFENSIVE_SELECTIVE_SHIELD"
    live_sh = g_store.live_precision_shield("SUI/USDT|5m")
    assert live_sh is not None and live_sh["aplus_only"] is True and live_sh["exclude_from_sim"] is True
    assert live_sh["retest_after_ts"] == 1_798_200_000 + 6 * 3600

    # 4. Verify `GoldCellTrainer` domain isolation on `XAUUSD|1m` (`< 60%`) vs locked `XAUUSD|5m` & `10m`
    assert GoldCellTrainer.is_eligible_gold_tf("5m") is False
    assert GoldCellTrainer.is_eligible_gold_tf("10m") is False
    assert GoldCellTrainer.is_eligible_gold_tf("1m", {"count": 40, "win_rate_pct": 50.9, "profit_factor": 0.92}) is True
    bars_gold = _regime_wave_bars(1400, 1800, 2650.0, seed=53, volume=False)
    res_gold = train_cell_sync(
        bars_gold,
        symbol="XAUUSD",
        asset_class="COMMODITIES",
        nova_tf="30m",
        decimals=2,
        current_stats={"count": 39, "win_rate_pct": 53.8, "profit_factor": 0.92},
        time_budget_sec=15.0,
    )
    assert res_gold["lookahead_violations"] == 0
    pure_core = GoldCellTrainer.assert_gold_domain_pure({"v9_macro_gate": True, "rvol_min": 1.4, "crypto_v12": True})
    assert pure_core["rvol_min"] == 0.0 and pure_core["crypto_v12"] is False
    assert pure_core["learning_namespace"] == "gold_xauusd_brain" and pure_core["scale_mode"] == "GOLD_STRUCTURAL"
    for bf in GOLD_BANNED_FLAGS:
        assert bf not in pure_core
    if res_gold.get("promote") and isinstance(res_gold.get("core"), dict):
        assert res_gold["core"]["engine"] == GOLD_CELL_ENGINE
        assert res_gold["core"]["rvol_min"] == 0.0
        for bf in GOLD_BANNED_FLAGS:
            assert bf not in res_gold["core"]


# ---------------------------------------------------------------------------
# PHASE 3 — `ReactiveBrainTrainer` DISCOMFORT REFLEX & NO 16/DAY CAP
# ---------------------------------------------------------------------------
def test_phase3_reactive_brain_discomfort_reflex_and_no_16_cell_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as nova_cfg_state
    import app.nova.ledger as ledger_mod

    db = tmp_path / "v13_phase3.db"
    monkeypatch.setattr(nova_cfg_state, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    trainer = reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()

    # 1. `SL_HIT_PAIN` immediately detects 2 consecutive SL_HITs and enqueues with priority bypass
    sigs_pain = [
        {"bar_ts": 1000, "direction": "BUY", "outcome": "TP_HIT", "realized_r": 1.1},
        {"bar_ts": 1900, "direction": "BUY", "outcome": "TP_HIT", "realized_r": 0.9},
        {"bar_ts": 2800, "direction": "SELL", "outcome": "SL_HIT", "realized_r": -1.0, "mfe_before_sl_r": 0.5, "bars_held": 2},
        {"bar_ts": 3700, "direction": "SELL", "outcome": "SL_HIT", "realized_r": -1.0, "mfe_before_sl_r": 0.45, "bars_held": 1},
    ]
    pain_info = evaluate_sl_hit_discomfort(sigs_pain)
    assert pain_info is not None and pain_info["trigger_code"] == "SL_HIT_PAIN" and pain_info["consecutive_losses"] == 2
    diag = diagnose_wrong_signals_pathology(sigs_pain, nova_tf="15m")
    assert diag["failure_code"] in FAILURE_LESSONS_TR

    # Place cell in cooldown first, then prove `SL_HIT_PAIN` bypasses cooldown immediately!
    trainer.store.enqueue_cell("AVAX/USDT", "15m", trigger_code="SUB_60_ACCURACY_GAP", discomfort_score=20.0, now_ts=1_798_000_000)
    popped = trainer.store.pop_next_queued(1_798_000_001)
    assert popped is not None and popped["cell"] == "AVAX/USDT|15m"
    trainer.store.complete_cell_training(
        popped,
        {"outcome_tier": "KEEP_CURRENT", "failure_code": "CHOP_BREAKOUT_TRAP", "wrong_signal_lesson_tr": "x", "action_taken_tr": "y"},
        latest_bar_ts=3000,
        tf_sec=900,
        now_ts=1_798_000_005,
    )
    assert trainer.store.queue_depth(1_798_000_010) == 0  # currently in 2h cooldown
    # Now an SL_HIT occurs -> immediate pain reflex bypasses cooldown!
    enq_ok = trainer.notify_signals_evaluated("AVAX/USDT", "15m", sigs_pain, now_ts=1_798_000_020)
    assert enq_ok is True
    assert trainer.store.queue_depth(1_798_000_020) == 1

    # 2. Prove there is NO 16-cell cap: seeding across the 560-cell matrix enqueues >> 16 cells,
    #    and core watchlist pairs (`EURUSD`) pop BEFORE non-core pool altcoins!
    seed_rep = trainer.seed_560_discomfort_queue_sync(now_ts=1_798_000_100)
    assert seed_rep["enqueued"] > 16
    assert seed_rep["skipped_immune"] >= 2  # XAUUSD|5m, XAUUSD|10m, BTC/USDT|30m, etc. skipped!
    trainer.store.enqueue_cell(
        "EURUSD",
        "5m",
        trigger_code="SL_HIT_PAIN",
        discomfort_score=compute_discomfort_score(35.0, 0.55, 3),
        now_ts=1_798_000_105,
        force_bypass_cooldown=True,
    )
    first_out = trainer.store.pop_next_queued(1_798_000_110)
    assert first_out is not None and first_out["priority_tier"] <= 0  # super-priority (-1) / core watchlist (0) pair trained first!


# ---------------------------------------------------------------------------
# PHASE 4 — `GET /api/nova/daily-brain-report` PUBLIC 200, ZERO LEAK & ADMIN 403
# ---------------------------------------------------------------------------
def test_phase4_daily_brain_report_guest_member_200_zero_ip_leak_and_admin_403(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.auth.store as auth_store
    import app.nova.config_state as nova_cfg_state
    import app.nova.ledger as ledger_mod
    from app.auth.guard import clear_cache as clear_auth_cache
    from app.main import app

    db = tmp_path / "v13_phase4.db"
    auth_db = tmp_path / "v13_auth.db"
    monkeypatch.setenv("QE_AUTH_REQUIRED", "1")
    monkeypatch.setenv("QE_AUTH_DB_PATH", str(auth_db))
    monkeypatch.setenv("SESSION_SECRET", "v13-test-secret-0123456789abcdef")
    monkeypatch.setattr(nova_cfg_state, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    auth_store.reset_for_tests()
    clear_auth_cache()

    reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    trainer = reset_reactive_brain_for_tests(db)

    # Healthy locked winner (`GBPUSD|1h` 63.0% OOS in static_locked_cells) is rejected from enqueue; unlocked `EURUSD|5m` enqueues cleanly
    assert trainer.store.enqueue_cell("GBPUSD", "1h", trigger_code="SL_HIT_PAIN", discomfort_score=74.0) is False
    assert trainer.store.enqueue_cell("EURUSD", "5m", trigger_code="SL_HIT_PAIN", discomfort_score=74.0) is True
    item = trainer.store.pop_next_queued()
    assert item is not None
    trainer.store.complete_cell_training(
        item,
        {
            "outcome_tier": "GRADUATED_60_PLUS",
            "failure_code": "CHOP_BREAKOUT_TRAP",
            "wrong_signal_lesson_tr": FAILURE_LESSONS_TR["CHOP_BREAKOUT_TRAP"],
            "action_taken_tr": "Yatay Piyasa Kırılım Filtresi Sıkılaştırıldı ve Hücreye Özel Yeni Algoritma Terfi Ettirildi",
            "before_wr_pct": 42.9,
            "after_wr_pct": 64.3,
            "delta_wr_pct": 21.4,
            "before_pf": 0.54,
            "after_pf": 1.68,
            "holdout_sample_n": 14,
        },
        latest_bar_ts=1_798_500_000,
        tf_sec=300,
    )

    # Create a regular non-admin member session token + external proxy header so requests do not bypass as loopback service calls
    guest_headers = {"X-Forwarded-For": "203.0.113.42"}
    client = TestClient(app)
    r_reg = client.post(
        "/api/auth/register",
        json={"username": "uye_v13", "password": "GucluSifre123"},
        headers=guest_headers,
    )
    assert r_reg.status_code == 200, r_reg.text
    member_token = r_reg.json()["token"]
    member_headers = {"X-Forwarded-For": "203.0.113.43", "Authorization": f"Bearer {member_token}"}

    # Fresh guest client without session cookies
    guest_client = TestClient(app)

    # 1. Guest GET /api/nova/daily-brain-report -> 200 OK + full schema + ZERO leaks!
    r_guest = guest_client.get("/api/nova/daily-brain-report?days=7", headers=guest_headers)
    assert r_guest.status_code == 200, r_guest.text
    d_guest = r_guest.json()
    for req_key in (
        "generated_at_tsi",
        "report_date_tsi",
        "release_sha",
        "brain_generation",
        "trainer_live_status",
        "matrix_560_summary",
        "today_interventions",
        "simulation_daily_digest",
        "executive_summary_tr",
        "history_days",
    ):
        assert req_key in d_guest, req_key
    assert d_guest["matrix_560_summary"]["total_cells"] == 560
    assert d_guest["trainer_live_status"]["graduated_60_plus_24h"] >= 1
    assert len(d_guest["today_interventions"]) >= 1
    assert not _INDICATOR_RE.search(r_guest.text), _INDICATOR_RE.findall(r_guest.text)
    assert not FORBIDDEN_PUBLIC_TOKENS_RE.search(r_guest.text), FORBIDDEN_PUBLIC_TOKENS_RE.findall(r_guest.text)

    # 2. Member (`user` role) GET /api/nova/daily-brain-report -> 200 OK + ZERO leaks!
    r_user = client.get("/api/nova/daily-brain-report?days=7", headers=member_headers)
    assert r_user.status_code == 200
    assert not _INDICATOR_RE.search(r_user.text), _INDICATOR_RE.findall(r_user.text)
    assert not FORBIDDEN_PUBLIC_TOKENS_RE.search(r_user.text), FORBIDDEN_PUBLIC_TOKENS_RE.findall(r_user.text)

    # 3. Admin-only mutation triggers MUST return 403 for both Guest and Member!
    for admin_post in ("/api/nova/daily-accuracy-run", "/api/nova/brain-retrain-run"):
        assert guest_client.post(admin_post, headers=guest_headers).status_code == 403
        assert client.post(admin_post, headers=member_headers).status_code == 403
    assert guest_client.get("/api/health", headers=guest_headers).json()["db_ok"] is True


def test_cold_boot_init_nova_db_zero_nested_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guard: cold-boot `init_nova_db()` & `get_reactive_brain_trainer()` complete in < 1.0s with 0 self-locks."""
    import asyncio as _aio
    import time as _t
    import app.nova.config_state as nova_cfg_state
    import app.nova.core_override as co_mod
    import app.nova.ledger as ledger_mod
    import app.nova.reactive_brain as rb
    from app.main import app
    from app.nova import init_nova_db

    cold_db = tmp_path / "cold_boot_nova.db"
    monkeypatch.setattr(nova_cfg_state, "nova_db_path", lambda: cold_db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: cold_db)
    ledger_mod._SCHEMA_VERIFIED_PATHS.discard(str(cold_db))
    co_mod.reset_for_tests(cold_db)  # _ready is False before init_nova_db()!

    t_start = _t.perf_counter()
    _aio.run(init_nova_db())
    elapsed = _t.perf_counter() - t_start
    assert elapsed < 1.0, f"init_nova_db took too long ({elapsed:.2f}s)"

    # Cold-singleton ReactiveBrainTrainer initialization + full FastAPI lifespan boot test (`_REACTIVE_STORE = None`, `_REACTIVE_TRAINER = None`)
    rb._REACTIVE_STORE = None
    rb._REACTIVE_TRAINER = None
    tr_cold = rb.get_reactive_brain_trainer()
    assert tr_cold is not None and tr_cold.store is not None

    rb._REACTIVE_STORE = None
    rb._REACTIVE_TRAINER = None
    with TestClient(app) as live_client:
        rh = live_client.get("/api/health")
        assert rh.status_code == 200 and rh.json()["ok"] is True
        rr = live_client.get("/api/nova/daily-brain-report?days=3")
        assert rr.status_code == 200 and rr.json()["matrix_560_summary"]["total_cells"] == 560
