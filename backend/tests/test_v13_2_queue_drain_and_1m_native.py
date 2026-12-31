"""
Quantum Edge V13.2 Regression Suite (`NOVA_V13_2_QUEUE_DRAIN_NATIVE_1M_BARS_AND_FAST_TF_SAMPLE_BALANCE`):

  1. Surgical Fix 1 (`reactive_brain.py`):
     - Safe `ALTER TABLE` migration adding `last_pain_sl_bar_ts` on pre-V13.2 `nova_brain_queue_state` tables.
     - Repeated `notify_signals_evaluated` calls with the SAME `last_sl_bar_ts` do NOT bypass cooldown or re-queue
       an already-trained cell (across `COOLDOWN`, `DEFENSIVE_SELECTIVE_SHIELD`, and `STEPPING_STONE_UPGRADE`),
       allowing lower-priority / `POOL_80` queued cells to drain cleanly.
     - A genuinely NEW `SL_HIT` (`bar_ts > last_pain_sl_bar_ts`) immediately bypasses cooldown and re-queues.
  2. Surgical Fix 2 (`per_cell_trainer.py`):
     - `load_training_bars_for_cell(XAUUSD, "1m")` requests non-coarsening native window (`range_key="1H"`,
       `max_bars=15000`, `effective_timeframe == "1m"` verified directly against `resolve_effective_timeframe`).
     - Automatic `"4G"` / `"1H"` non-coarsening retry fallback ensures `0`-bar coarsening drops never occur.
  3. Surgical Fix 3 (`per_cell_trainer.py`, `gold_engine.py`, `reactive_brain.py`, `router.py`):
     - `train_one_queued_cell_async` defaults to `time_budget_sec = 24.0`.
     - `topology_grid` evaluates sample-healthy `min_votes = 1` topologies (`(2,1,0)`, `(3,1,0)`, `(1,1,0)`) with
       BOTH `BODY_CLOSE_STRICT` and `LIMIT_PULLBACK_STRICT` and the balanced unfiltered pack BEFORE multi-vote stacks.
     - `v126_precision_shield` active on a `pair_slots` cell (`GBPJPY|5m`, `GBPJPY|15m`) never blanks out its
       leaderboard row to `None% · Ölçülüyor`.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np
import pytest

from app.market.history import resolve_effective_timeframe
from app.market.instruments import get_instrument
from app.nova import unified_ai_core as U
from app.nova.core_override import reset_for_tests as reset_core_override_for_tests
from app.nova.daily_accuracy_governor import reset_governor_store_for_tests
from app.nova.evolution_v10 import clear_effective_lock_cache
from app.nova.ledger import _connect_ledger_sync
from app.nova.per_cell_trainer import (
    DEEP_TRAINING_LOADER_SPEC,
    load_training_bars_for_cell,
    train_cell_sync,
)
from app.nova.reactive_brain import (
    ReactiveBrainStore,
    ReactiveBrainTrainer,
    evaluate_sl_hit_discomfort,
    reset_reactive_brain_for_tests,
)


def _make_bars(
    n: int = 760,
    step_sec: int = 300,
    start_px: float = 100.0,
    seed: int = 11,
    *,
    t0: int = 1_795_996_800,
    volume: bool = True,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    px = start_px
    out: list[dict[str, Any]] = []
    for k in range(n):
        macro = 0.0023 * math.sin(k / 24.0) + 0.0011 * math.sin(k / 8.0)
        noise = float(rng.normal(0.0, 0.0013))
        o = px
        c = max(0.01, o * (1.0 + macro + noise))
        wu = abs(float(rng.normal(0.0, 0.0012)))
        wd = abs(float(rng.normal(0.0, 0.0012)))
        if k % 12 == 5:
            if macro >= 0:
                lo = min(o, c) * (1.0 - 0.0044)
                hi = max(o, c) * (1.0 + wu * 0.5)
                c = lo + 0.83 * (hi - lo)
            else:
                hi = max(o, c) * (1.0 + 0.0044)
                lo = min(o, c) * (1.0 - wd * 0.5)
                c = lo + 0.17 * (hi - lo)
        else:
            hi = max(o, c) * (1.0 + wu)
            lo = min(o, c) * (1.0 - wd)
        px = c
        out.append(
            {
                "time": t0 + k * step_sec,
                "open": round(o, 5),
                "high": round(hi, 5),
                "low": round(lo, 5),
                "close": round(c, 5),
                "volume": float(abs(rng.normal(1300.0, 300.0)) + 200.0) if volume else 0.0,
            }
        )
    return out


def test_fix1_duplicate_sl_hit_does_not_requeue_trained_cell_and_drains_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as cfg_mod
    import app.nova.ledger as ledger_mod

    db = tmp_path / "v13_2_queue.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)

    # Simulate pre-V13.2 schema WITHOUT `last_pain_sl_bar_ts` to verify safe ALTER TABLE migration
    raw_c = sqlite3.connect(str(db))
    try:
        raw_c.executescript(
            """
            CREATE TABLE nova_brain_meta (key TEXT PRIMARY KEY, val_text TEXT NOT NULL);
            CREATE TABLE nova_brain_queue_state (
                cell TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                trigger_code TEXT NOT NULL,
                trigger_tr TEXT NOT NULL,
                discomfort_score REAL NOT NULL,
                priority_tier INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'QUEUED',
                retry_after_ts INTEGER NOT NULL DEFAULT 0,
                last_trained_ts INTEGER NOT NULL DEFAULT 0,
                last_trained_bar_ts INTEGER NOT NULL DEFAULT 0,
                current_tier TEXT NOT NULL DEFAULT '',
                updated_ts INTEGER NOT NULL
            );
            CREATE TABLE nova_daily_brain_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts INTEGER NOT NULL, day_tsi TEXT NOT NULL, time_tsi TEXT NOT NULL,
                cell TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
                trigger_code TEXT NOT NULL, trigger_tr TEXT NOT NULL, discomfort_score REAL NOT NULL,
                failure_code TEXT NOT NULL, wrong_signal_lesson_tr TEXT NOT NULL, action_taken_tr TEXT NOT NULL,
                outcome_tier TEXT NOT NULL, before_wr_pct REAL NOT NULL, after_wr_pct REAL NOT NULL,
                delta_wr_pct REAL NOT NULL, before_pf REAL NOT NULL, after_pf REAL NOT NULL, holdout_sample_n INTEGER NOT NULL
            );
            CREATE TABLE nova_daily_brain_snapshots (
                day_tsi TEXT PRIMARY KEY, updated_ts INTEGER NOT NULL, total_ge_60_cells INTEGER NOT NULL,
                total_ge_70_cells INTEGER NOT NULL, cells_trained INTEGER NOT NULL, promotions INTEGER NOT NULL,
                avg_wr_pct REAL NOT NULL, sim_net_pnl_usd REAL NOT NULL, matrix_json TEXT NOT NULL
            );
            """
        )
        raw_c.commit()
    finally:
        raw_c.close()

    reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    trainer = reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()

    now_base = 1_798_500_000.0
    # 6 signals ending in 2 consecutive SL_HITs (`last_sl_bar_ts = 1_798_498_500`)
    sigs = [
        {"bar_ts": 1_798_497_000, "outcome": "TP_HIT", "realized_r": 0.80},
        {"bar_ts": 1_798_497_300, "outcome": "SL_HIT", "realized_r": -1.00},
        {"bar_ts": 1_798_497_600, "outcome": "TP_HIT", "realized_r": 0.80},
        {"bar_ts": 1_798_497_900, "outcome": "SL_HIT", "realized_r": -1.00},
        {"bar_ts": 1_798_498_200, "outcome": "SL_HIT", "realized_r": -1.00},
        {"bar_ts": 1_798_498_500, "outcome": "SL_HIT", "realized_r": -1.00},
    ]
    pain = evaluate_sl_hit_discomfort(sigs)
    assert pain is not None
    assert pain["last_sl_bar_ts"] == 1_798_498_500

    # Enqueue high-priority `BTC/USDT|5m` + downstream queued cells `BTC/USDT|15m` and `PEPE/USDT|15m`
    assert trainer.notify_signals_evaluated("BTC/USDT", "5m", sigs, now_ts=now_base) is True
    assert trainer.store.enqueue_cell(
        "BTC/USDT", "15m", trigger_code="SUB_60_ACCURACY_GAP", discomfort_score=32.0, now_ts=now_base
    ) is True
    assert trainer.store.enqueue_cell(
        "PEPE/USDT", "15m", trigger_code="SUB_60_ACCURACY_GAP", discomfort_score=28.0, now_ts=now_base
    ) is True

    # 1. Pop & complete `BTC/USDT|5m` (even under DEFENSIVE_SELECTIVE_SHIELD which sets status='QUEUED', retry_after=+6h!)
    popped_1 = trainer.store.pop_next_queued(now_ts=now_base + 1)
    assert popped_1 is not None and popped_1["cell"] == "BTC/USDT|5m"
    trainer.store.complete_cell_training(
        popped_1,
        {"outcome_tier": "DEFENSIVE_SELECTIVE_SHIELD", "before_wr_pct": 33.3, "after_wr_pct": 33.3},
        latest_bar_ts=1_798_498_800,
        last_sl_bar_ts=1_798_498_500,
        tf_sec=300,
        now_ts=now_base + 5,
    )

    # 2. Simulate 45s `background_nova_loop` firing repeatedly with the EXACT SAME old `SL_HIT` (`1_798_498_500`):
    #    MUST NOT bypass cooldown or re-queue `BTC/USDT|5m`!
    assert trainer.notify_signals_evaluated("BTC/USDT", "5m", sigs, now_ts=now_base + 50) is False
    assert trainer.notify_signals_evaluated("BTC/USDT", "5m", sigs, now_ts=now_base + 95) is False

    # 3. Queue drains straight through `BTC/USDT|15m` and `PEPE/USDT|15m` without spinning on `BTC/USDT|5m`!
    popped_2 = trainer.store.pop_next_queued(now_ts=now_base + 100)
    assert popped_2 is not None and popped_2["cell"] == "BTC/USDT|15m"
    trainer.store.complete_cell_training(
        popped_2,
        {"outcome_tier": "KEEP_CURRENT"},
        latest_bar_ts=1_798_498_800,
        tf_sec=900,
        now_ts=now_base + 110,
    )
    popped_3 = trainer.store.pop_next_queued(now_ts=now_base + 115)
    assert popped_3 is not None and popped_3["cell"] == "PEPE/USDT|15m"
    trainer.store.complete_cell_training(
        popped_3,
        {"outcome_tier": "KEEP_CURRENT"},
        latest_bar_ts=1_798_498_800,
        tf_sec=900,
        now_ts=now_base + 120,
    )
    assert trainer.store.pop_next_queued(now_ts=now_base + 125) is None

    # 4. Now a genuinely NEW `SL_HIT` arrives on `BTC/USDT|5m` (`bar_ts = 1_798_499_100 > 1_798_498_500`):
    #    MUST immediately bypass cooldown and wake the queue!
    sigs_new_sl = [*sigs, {"bar_ts": 1_798_499_100, "outcome": "SL_HIT", "realized_r": -1.00}]
    assert trainer.notify_signals_evaluated("BTC/USDT", "5m", sigs_new_sl, now_ts=now_base + 130) is True
    popped_new = trainer.store.pop_next_queued(now_ts=now_base + 131)
    assert popped_new is not None and popped_new["cell"] == "BTC/USDT|5m"


@pytest.mark.asyncio
async def test_fix2_xauusd_1m_native_non_coarsening_loader_and_retry_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.market.history as hist_mod

    # 1. Verify against real `history.resolve_effective_timeframe` that `DEEP_TRAINING_LOADER_SPEC` NEVER auto-coarsens!
    for tf, (rk, max_b, _min_t, _cap) in DEEP_TRAINING_LOADER_SPEC.items():
        eff_tf, _days, note = resolve_effective_timeframe(tf, rk, max_bars=max_b)
        assert eff_tf == tf, f"DEEP_TRAINING_LOADER_SPEC[{tf}] auto-coarsened {tf} -> {eff_tf} ({note})"

    # 2. Verify `load_training_bars_for_cell(XAUUSD, "1m")` passes `range_key='1H'`, `max_bars=15000` (100% native 1m)
    calls: list[dict[str, Any]] = []
    bars_4000 = _make_bars(4000, 60, 2660.0, seed=7, t0=int(time.time()) - 4200 * 60, volume=False)

    async def _verified_load(
        symbol: str,
        *,
        timeframe: str,
        range_key: str,
        allow_network: bool,
        include_warmup_bars: int,
        max_bars: int,
    ) -> dict[str, Any]:
        eff_tf, _, _ = resolve_effective_timeframe(timeframe, range_key, max_bars=max_bars)
        calls.append({"symbol": symbol, "timeframe": timeframe, "range_key": range_key, "max_bars": max_bars, "eff_tf": eff_tf})
        return {"effective_timeframe": eff_tf, "_all_with_warmup": bars_4000}

    monkeypatch.setattr(hist_mod, "load_deep_chart_history", _verified_load)
    xau_spec = get_instrument("XAUUSD")
    out_bars = await load_training_bars_for_cell(xau_spec, "1m", allow_network=False)
    assert calls[0]["range_key"] == "1H"
    assert calls[0]["max_bars"] == 15000
    assert calls[0]["eff_tf"] == "1m"
    assert len(out_bars) == 3600

    # 3. Verify automatic `"4G"` non-coarsening retry if provider ever returned coarsened `effective_timeframe="5m"` on `"1H"`
    retry_calls: list[str] = []

    async def _coarsen_first_then_native(
        symbol: str,
        *,
        timeframe: str,
        range_key: str,
        allow_network: bool,
        include_warmup_bars: int,
        max_bars: int,
    ) -> dict[str, Any]:
        retry_calls.append(range_key)
        if range_key == "1H":
            return {"effective_timeframe": "5m", "_all_with_warmup": bars_4000[:500]}
        return {"effective_timeframe": "1m", "_all_with_warmup": bars_4000[:2600]}

    monkeypatch.setattr(hist_mod, "load_deep_chart_history", _coarsen_first_then_native)
    fallback_bars = await load_training_bars_for_cell(xau_spec, "1m", allow_network=False)
    assert retry_calls[:2] == ["1H", "4G"]
    assert len(fallback_bars) >= 2500


def test_fix3_sample_healthy_min_votes_1_evaluated_first_24s_budget_and_shield_leaderboard_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as cfg_mod
    import app.nova.ledger as ledger_mod
    import app.nova.router as R

    # 1. Verify `train_one_queued_cell_async` default `time_budget_sec` is 24.0s
    sig_fn = inspect.signature(ReactiveBrainTrainer.train_one_queued_cell_async)
    assert float(sig_fn.parameters["time_budget_sec"].default) == pytest.approx(24.0)

    # 2. Spy on `U.build_candidates` to prove `min_votes=1` + balanced unfiltered pack + BOTH strict entry modes run FIRST
    seen_cores: list[dict[str, Any]] = []
    orig_build = U.build_candidates

    def _spy_build(x: Any, arrays: Any, core: dict[str, Any], **kwargs: Any) -> list[dict[str, Any]]:
        seen_cores.append(
            {
                "min_votes": int(core.get("min_votes") or 1),
                "entry": str(core.get("entry") or ""),
                "chop_er_min": float(core.get("chop_er_min") or 0.0),
                "rvol_min": float(core.get("rvol_min") or 0.0),
            }
        )
        return orig_build(x, arrays, core, **kwargs)

    monkeypatch.setattr(U, "build_candidates", _spy_build)
    bars_5m = _make_bars(820, 300, 65000.0, seed=23)
    res_5m = train_cell_sync(
        bars_5m,
        symbol="BTC/USDT",
        asset_class="CRYPTO",
        nova_tf="5m",
        decimals=2,
        current_stats={"count": 20, "win_rate_pct": 48.0, "profit_factor": 0.85},
        time_budget_sec=6.0,
    )
    assert res_5m["lookahead_violations"] == 0
    assert len(seen_cores) >= 6
    # Very first candidates MUST be `min_votes == 1` (never stuck in `min_votes == 2` starvation!)
    assert seen_cores[0]["min_votes"] == 1
    assert seen_cores[0]["chop_er_min"] == 0.0
    assert seen_cores[0]["rvol_min"] == 0.0
    first_min1_entries = {c["entry"] for c in seen_cores if c["min_votes"] == 1}
    assert {"BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT"}.issubset(first_min1_entries)

    # 3. Verify `v126_precision_shield` on `GBPJPY|5m` (`raw_p_slot` in `pair_slots`) never blanks out leaderboard accuracy
    db = tmp_path / "v13_2_shield_lb.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    gov_store = reset_governor_store_for_tests(db)
    reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()
    R._NOVA_EVAL_CACHE.clear()
    R._LEADERBOARD_CACHE.clear()
    _connect_ledger_sync(db).close()

    gov_store.activate_precision_shield(
        "GBPJPY|5m",
        {"before_wr_pct": 23.1, "before_pf": 0.48, "sample_n": 12, "aplus_only": True, "exclude_from_sim": True, "full_window_quarantine": True},
        ts=1_798_600_000,
    )
    cfg = cfg_mod.get_nova_config_sync(db)
    lb_5m = R._build_timeframe_leaderboard_sync("5m", "5m", cfg, range_key="1H")
    gbpjpy_row = next(it for it in lb_5m["items"] if it["symbol"] == "GBPJPY")
    # V13.3: shielded cells NEVER copy dead pre-shield `before_wr_pct` onto `accuracy_pct`!
    assert gbpjpy_row["accuracy_pct"] is None
    assert gbpjpy_row["shield_active"] is True
    assert gbpjpy_row["display_badge_tr"] == "🛡️ Eğitiliyor"
    assert gbpjpy_row["confidence_tier_tr"] == "Kalkan · Yeniden Eğitiliyor"
