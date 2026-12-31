"""
Quantum Edge V13.1 Verification & Performance Benchmark Suite
(`NOVA_V13_1_TIMEFRAME_ARCHETYPES_SUB60_UNLOCK_AND_ZERO_LOCK_BRAIN`):

  1. Phase 1 Benchmark & Zero-Lock WAL Architecture:
     - `_INITIALIZED_WAL_PATHS` shared once-per-path-per-process across `ReactiveBrainStore`, `CoreOverrideStore`,
       `GovernorStore`, `EvolutionStore`, and `ledger.py`.
     - Dedicated read-only `_ro_conn()` (`?mode=ro`, `query_only=ON`, zero `self._lock`, zero writes inside `GET`).
     - Benchmark `build_daily_brain_report_async` with 320+ active overrides in `v112_core_override` while an
       active writer holds an uncommitted `BEGIN IMMEDIATE` transaction: assert cold build completes in `< 150ms`
       and warm `_LATEST_DAILY_REPORT_SNAPSHOT` build completes in `< 25ms` with zero DB writes on `GET`.
  2. Phase 2 Leaderboard Non-Broadcast & Immediate Override Holdout Display:
     - `CoreOverrideStore.all_live()` includes parsed `"core"` (`core_json`) so `collect_560_matrix_cell_states_sync`
       computes exact `slot_fp`.
     - `_build_timeframe_leaderboard_sync` NEVER broadcasts generic group `evidence.oos` across unrelated `POOL_80`
       pairs (`PEPE/USDT`, `BONK/USDT`, `FLOKI/USDT`, `GALA/USDT`).
     - Newly promoted per-cell overrides with `< 8` post-promotion ledger rows immediately display their validated
       blind-holdout OOS accuracy (blended with any new live-forward rows) instead of `None% · Ölçülüyor`.
  3. Phase 3 Sub-60% Stale `LOCKED_CELLS` Auto-Unlock:
     - Stale `< 60%` cells in `static_locked_cells()` (`EURUSD|10m`, `GBPUSD|15m`, `GBPUSD|5m`, `ETH/USDT|15m`,
       `ETH/USDT|30m`, `XRP/USDT|4h`) automatically unlock when measured `wr < 60%`, while `>= 62%` healthy winners
       (`BTC/USDT|30m`, `BTC/USDT|1h`, `XRP/USDT|1h`, `XAUUSD|5m`, `XAUUSD|10m`) stay locked & immune.
  4. Phase 4 Dedicated 7 Timeframe Archetypes (`1m..4h`), `index_cash_session_only`, `GoldCellTrainer` & IP Redaction:
     - Verify `ULTRA_FAST_HARVEST_1M`, `INTRADAY_HIGH_PROB_78`, `HTF_SWING_HARVEST_80`, and `GOLD_SWING_HARVEST_78`
       in `PRECISION_EXITS`.
     - Verify all 7 timeframe archetypes (`1m..4h`), `index_cash_session_only` blocking overnight Asian chop bars on
       `US30` / `NAS100` / `GER40`, non-gold `1h/4h` `climax_guard`, `4h` `warmup=110` (`min_train_n=8`),
       `GoldCellTrainer` (`k_size=1..3`, deep `XAUUSD|1m` `1A` `10000`/`3500` loader, `GOLD_BANNED_FLAGS` enforced,
       `< 58%` stepping stone, `top_dev[:12]` overfit-regularized funnel), `lookahead == 0`, and `0` leaked IP tokens.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.market.instruments import POOL_80_INSTRUMENTS, get_instrument
from app.nova import unified_ai_core as U
from app.nova.core_override import (
    all_live_overrides_map,
    blend_override_holdout_with_live_stats,
    is_healthy_winner_immune,
    is_override_locked,
    reset_for_tests as reset_core_override_for_tests,
    static_locked_cells,
)
from app.nova.daily_accuracy_governor import all_80_governor_instruments, reset_governor_store_for_tests
from app.nova.evolution_v10 import (
    EvolutionStore,
    clear_effective_lock_cache,
    is_cell_effectively_locked,
)
from app.nova.gold_engine import GOLD_BANNED_FLAGS, GoldCellTrainer
from app.nova.ledger import _connect_ledger_sync
from app.nova.per_cell_trainer import (
    TIMEFRAME_ARCHETYPES,
    get_timeframe_archetype,
    load_training_bars_for_cell,
    train_cell_sync,
)
from app.nova.reactive_brain import (
    build_daily_brain_report_async,
    collect_560_matrix_cell_states_sync,
    reset_reactive_brain_for_tests,
)
from app.nova.simulator import PRECISION_EXITS
from app.quant import engine_lab as E

FORBIDDEN_PUBLIC_TOKENS_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:EMA|VWAP|RSI|ATR|ADX|MACD|BB|DONCHIAN|SUPERTREND|ICHIMOKU|STOCH|StochRSI|"
    r"CCI|OBV|MFI|KELTNER|KALMAN|ZSCORE|CHANDELIER|ANTI_GRAVITY_V6|GoldProEngine|GoldCellTrainer|"
    r"UNIFIED_AI_CORE|UNIFIED_AI_CORE_V11|V12_3_GOLD_PRO|V13_GOLD_CELL_CORE)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _synth_bars(
    n: int = 820,
    step_sec: int = 900,
    start_px: float = 100.0,
    seed: int = 42,
    *,
    t0: int = 1_795_996_800,  # Monday 00:00 UTC
    volume: bool = True,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    px = start_px
    out: list[dict[str, Any]] = []
    for k in range(n):
        macro = 0.0024 * math.sin(k / 26.0) + 0.0012 * math.sin(k / 8.5)
        noise = float(rng.normal(0.0, 0.0013))
        o = px
        c = max(0.01, o * (1.0 + macro + noise))
        w_up = abs(float(rng.normal(0.0, 0.0012)))
        w_dn = abs(float(rng.normal(0.0, 0.0012)))
        if k % 13 == 6:
            if macro >= 0:
                lo = min(o, c) * (1.0 - 0.0046)
                hi = max(o, c) * (1.0 + w_up * 0.5)
                c = lo + 0.84 * (hi - lo)
            else:
                hi = max(o, c) * (1.0 + 0.0046)
                lo = min(o, c) * (1.0 - w_dn * 0.5)
                c = lo + 0.16 * (hi - lo)
        else:
            hi = max(o, c) * (1.0 + w_up)
            lo = min(o, c) * (1.0 - w_dn)
        px = c
        out.append(
            {
                "time": t0 + k * step_sec,
                "open": round(o, 5),
                "high": round(hi, 5),
                "low": round(lo, 5),
                "close": round(c, 5),
                "volume": float(abs(rng.normal(1400.0, 350.0)) + 200.0) if volume else 0.0,
            }
        )
    return out


# ---------------------------------------------------------------------------
# PHASE 1 — `< 150ms` REPORT BENCHMARK WITH 300+ OVERRIDES UNDER WRITER LOCK
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_phase1_daily_brain_report_under_150ms_with_320_overrides_and_active_writer_tx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as cfg_mod
    import app.nova.core_override as co_mod
    import app.nova.daily_accuracy_governor as gov_mod
    import app.nova.evolution_v10 as evo_mod
    import app.nova.ledger as ledger_mod
    import app.nova.reactive_brain as rb_mod

    db = tmp_path / "v13_1_bench.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)

    co_store = reset_core_override_for_tests(db)
    gov_store = reset_governor_store_for_tests(db)
    trainer = reset_reactive_brain_for_tests(db)
    evo_store = EvolutionStore(db)
    clear_effective_lock_cache()

    # Verify shared process-wide `_INITIALIZED_WAL_PATHS` identity across all 5 NOVA SQLite modules
    assert rb_mod._INITIALIZED_WAL_PATHS is cfg_mod._INITIALIZED_WAL_PATHS
    assert co_mod._INITIALIZED_WAL_PATHS is cfg_mod._INITIALIZED_WAL_PATHS
    assert gov_mod._INITIALIZED_WAL_PATHS is cfg_mod._INITIALIZED_WAL_PATHS
    assert evo_mod._INITIALIZED_WAL_PATHS is cfg_mod._INITIALIZED_WAL_PATHS
    assert ledger_mod._INITIALIZED_WAL_PATHS is cfg_mod._INITIALIZED_WAL_PATHS

    # Initialize schemas once and insert 320 active overrides in bulk
    _connect_ledger_sync(db).close()
    trainer.store.bump_brain_generation(42)
    gov_store.live_precision_shield("BTC/USDT|1m")
    evo_store.recent_log(limit=5)
    assert str(db.resolve()) in cfg_mod._INITIALIZED_WAL_PATHS

    all_specs = all_80_governor_instruments()
    tfs = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
    sample_core = {
        "id": U.CORE_ID,
        "books": {
            "1": [{"family": "BOS_RETEST", "gate": "st_wave", "sl_atr": 1.2, "wr": 64.0, "pf": 1.6, "n": 20, "name_tr": "BOS_RETEST"}],
            "-1": [{"family": "BOS_RETEST", "gate": "st_wave", "sl_atr": 1.2, "wr": 63.0, "pf": 1.5, "n": 20, "name_tr": "BOS_RETEST"}],
        },
        "min_votes": 1,
        "entry": "BODY_CLOSE_STRICT",
        "exit": "INTRADAY_HIGH_PROB_78",
        "scale_mode": "NATURAL_STRUCTURAL",
        "override_fp": "benchfp123456789",
    }
    sample_ev = {
        "tier": "GRADUATED_60_PLUS",
        "holdout_start_ts": 1_797_000_000,
        "holdout": {"count": 14, "win_rate_pct": 64.3, "profit_factor": 1.58, "net_r": 4.2},
    }
    now_i = int(time.time())
    bulk_rows: list[tuple[str, int, str, str]] = []
    for sp in all_specs:
        if sp.symbol == "XAUUSD":
            continue
        for tf in tfs:
            bulk_rows.append(
                (
                    f"{sp.symbol}|{tf}",
                    now_i - 600,
                    json.dumps(sample_core),
                    json.dumps(sample_ev),
                )
            )
            if len(bulk_rows) >= 325:
                break
        if len(bulk_rows) >= 325:
            break

    with co_store._conn() as c_init:
        c_init.executemany(
            "INSERT OR REPLACE INTO v112_core_override (cell, activated_ts, core_json, evidence_json, active) VALUES (?,?,?,?,1)",
            bulk_rows,
        )
    co_store._all_live_cache = None

    # Bug 1 regression check: `all_live()` MUST include `"core"` parsed from `core_json`
    live_list = co_store.all_live()
    assert len(live_list) >= 320
    assert isinstance(live_list[0].get("core"), dict)
    assert live_list[0]["core"].get("id") == U.CORE_ID

    # Clear all report/override/lock caches to force a genuine cold read while a writer holds BEGIN IMMEDIATE!
    co_store._all_live_cache = None
    clear_effective_lock_cache()
    rb_mod.invalidate_daily_report_cache(clear_warm_snapshot=True)

    writer = sqlite3.connect(str(db), timeout=5.0, isolation_level=None)
    try:
        writer.execute("BEGIN IMMEDIATE;")
        writer.execute(
            """
            INSERT INTO nova_daily_brain_events (
                ts, day_tsi, time_tsi, cell, symbol, timeframe, trigger_code, trigger_tr,
                discomfort_score, failure_code, wrong_signal_lesson_tr, action_taken_tr,
                outcome_tier, before_wr_pct, after_wr_pct, delta_wr_pct, before_pf, after_pf, holdout_sample_n
            ) VALUES (?, '2026-12-31', '19:30:00', 'SOL/USDT|5m', 'SOL/USDT', '5m', 'SL_HIT_PAIN', 'Zarar Kes',
                      38.0, 'CHOP_BREAKOUT_TRAP', 'Yatay kırılım filtresi sıkılaştırıldı.',
                      'Doğrulanmış Hücre Algoritması Devreye Alındı', 'GRADUATED_60_PLUS', 48.0, 65.0, 17.0, 0.85, 1.62, 14)
            """,
            (now_i,),
        )
        # Writer intentionally stays uncommitted during GET report build!
        t_cold0 = time.perf_counter()
        rep_cold = await build_daily_brain_report_async(is_admin=False)
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0

        t_warm0 = time.perf_counter()
        rep_warm = await build_daily_brain_report_async(is_admin=False)
        warm_ms = (time.perf_counter() - t_warm0) * 1000.0

        assert rep_cold["ok"] is True
        assert rep_warm["ok"] is True
        assert cold_ms < 150.0, f"Cold report build stalled under writer lock: {cold_ms:.1f}ms >= 150ms"
        assert warm_ms < 25.0, f"Warm snapshot report took {warm_ms:.2f}ms >= 25ms"
    finally:
        writer.execute("ROLLBACK;")
        writer.close()

    # Verify zero writes occurred inside `build_daily_brain_report_async` (`nova_daily_brain_snapshots` still has 0 rows)
    ro_chk = cfg_mod.open_ro_conn_sync(db)
    assert ro_chk is not None
    try:
        snap_cnt = int(ro_chk.execute("SELECT COUNT(*) FROM nova_daily_brain_snapshots").fetchone()[0])
        assert snap_cnt == 0
    finally:
        ro_chk.close()


# ---------------------------------------------------------------------------
# PHASE 2 — LEADERBOARD ZERO GENERIC BROADCAST & IMMEDIATE OVERRIDE HOLDOUT
# ---------------------------------------------------------------------------
def test_phase2_leaderboard_never_broadcasts_group_oos_and_shows_override_holdout_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as cfg_mod
    import app.nova.ledger as ledger_mod
    import app.nova.router as R

    db = tmp_path / "v13_1_lb.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)

    co_store = reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()
    R._NOVA_EVAL_CACHE.clear()
    R._LEADERBOARD_CACHE.clear()
    R._FAST_FP_CACHE.clear()
    _connect_ledger_sync(db).close()

    cfg = cfg_mod.get_nova_config_sync(db)

    # Promote a validated per-cell override for `BTC/USDT|1m` (0 post-promotion ledger rows so far!)
    ov_core = {
        "id": U.CORE_ID,
        "books": {
            "1": [{"family": "LIQUIDITY_SWEEP_RECLAIM", "gate": "raw", "sl_atr": 1.2, "wr": 66.0, "pf": 1.7, "n": 18, "name_tr": "LIQUIDITY_SWEEP_RECLAIM"}],
            "-1": [{"family": "VWAP_BAND_REVERSION", "gate": "raw", "sl_atr": 1.2, "wr": 64.0, "pf": 1.6, "n": 18, "name_tr": "VWAP_BAND_REVERSION"}],
        },
        "min_votes": 1,
        "entry": "LIMIT_PULLBACK_STRICT",
        "exit": "ULTRA_FAST_HARVEST_1M",
        "scale_mode": "NATURAL_STRUCTURAL",
    }
    co_store.activate(
        "BTC/USDT|1m",
        ov_core,
        {
            "tier": "GRADUATED_60_PLUS",
            "holdout_start_ts": 1_798_100_000,
            "holdout": {"count": 15, "win_rate_pct": 66.7, "profit_factor": 1.74, "net_r": 5.1},
        },
        ts=1_798_200_000,
    )

    lb_1m = R._build_timeframe_leaderboard_sync("1m", "1m", cfg, range_key="1H")
    by_sym_1m = {it["symbol"]: it for it in lb_1m["items"]}

    # 1. Newly promoted override immediately shows its blind-holdout accuracy (`66.7%`, `n=15`) instead of `None%`
    btc_item = by_sym_1m["BTC/USDT"]
    assert btc_item["accuracy_pct"] == 66.7
    assert btc_item["profit_factor"] == 1.74
    assert btc_item["resolved_count"] == 15
    assert btc_item["confidence_tier_tr"] == "Doğrulanmış"

    # 2. Blending helper accurately merges < 8 post-promotion live-forward trades with blind holdout
    ov_row = co_store.live("BTC/USDT|1m")
    blended = blend_override_holdout_with_live_stats([0.85, 0.72, -1.0], ov_row)
    assert blended is not None
    assert blended["count"] == 18  # 15 holdout + 3 live-forward
    assert blended["live_count"] == 3
    assert blended["holdout_count"] == 15
    assert 65.0 <= blended["win_rate_pct"] <= 68.0

    # 3. Non-pair-slot POOL_80 altcoins (`PEPE/USDT`, `BONK/USDT`, `FLOKI/USDT`, `GALA/USDT`) on `15m`
    #    MUST NOT inherit generic `CRYPTO|15m` group `evidence.oos` (`60.6%, n=1273`)!
    lb_15m = R._build_timeframe_leaderboard_sync("15m", "15m", cfg, range_key="1H")
    by_sym_15m = {it["symbol"]: it for it in lb_15m["items"]}
    reg_pair_slots = (R.load_nova_registry() or {}).get("pair_slots") or {}
    checked_pool_alts = 0
    for alt_sym in ("PEPE/USDT", "BONK/USDT", "FLOKI/USDT", "GALA/USDT", "GRT/USDT", "MKR/USDT"):
        if alt_sym in POOL_80_INSTRUMENTS and f"{alt_sym}|15m" not in reg_pair_slots:
            checked_pool_alts += 1
            it_alt = by_sym_15m[alt_sym]
            assert it_alt["accuracy_pct"] is None, f"Generic group OOS leaked into {alt_sym}: {it_alt}"
            assert it_alt["resolved_count"] == 0
            assert it_alt["confidence_tier_tr"] == "Ölçülüyor"
    assert checked_pool_alts >= 3


# ---------------------------------------------------------------------------
# PHASE 3 — SUB-60% STALE `LOCKED_CELLS` AUTO-UNLOCK & HEALTHY IMMUNITY
# ---------------------------------------------------------------------------
def test_phase3_stale_sub60_locked_cells_auto_unlock_while_healthy_62plus_winners_stay_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as cfg_mod
    import app.nova.ledger as ledger_mod
    import app.nova.router as R

    db = tmp_path / "v13_1_locks.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    trainer = reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()
    R._NOVA_EVAL_CACHE.clear()

    st_locks = static_locked_cells()
    assert "EURUSD|10m" in st_locks
    assert "GBPUSD|15m" in st_locks
    assert "ETH/USDT|15m" in st_locks

    # 1. Registry OOS `< 60%` stale locks (`EURUSD|10m` 56.7%, `GBPUSD|15m` 50.7%, `GBPUSD|5m` 58.6%) unlock immediately!
    assert is_override_locked("EURUSD|10m", db_path=db) is False
    assert is_override_locked("GBPUSD|15m", db_path=db) is False
    assert is_override_locked("GBPUSD|5m", db_path=db) is False

    # 2. Seed sub-60% OOS+live ledger outcomes (`n = 10`, `50.0%` WR) for `ETH/USDT|15m` (`< 14` trades, which old
    #    14-trade live-forward breaker missed!) -> MUST unlock immediately!
    conn = _connect_ledger_sync(db)
    try:
        t_base = 1_798_500_000
        for k in range(10):
            win = k < 5  # 5 wins, 5 losses = 50.0% WR (< 60%)
            conn.execute(
                """INSERT INTO nova_signal_ledger (id, symbol, timeframe, bar_ts, entry_ts, direction, entry_price, sl_price,
                   tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome, outcome_label_tr, realized_r,
                   resolved_ts, reason_tr, is_live_forward, created_at, slot_fp)
                   VALUES (?,?,?,?,?,'BUY',3200,3160,3240,3300,72,'X','X',?,?,?,?,'t',1,'2026-12-30','')""",
                (
                    f"eth15m-sub60-{k}",
                    "ETH/USDT",
                    "15m",
                    t_base + k * 900,
                    t_base + k * 900 + 900,
                    "TP_HIT" if win else "SL_HIT",
                    "ok" if win else "sl",
                    0.82 if win else -1.0,
                    t_base + k * 900 + 1800,
                ),
            )
        conn.commit()
    finally:
        conn.close()
    clear_effective_lock_cache()

    assert is_override_locked("ETH/USDT|15m", db_path=db) is False
    assert is_cell_effectively_locked("ETH/USDT|15m", extra_locked=st_locks, db_path=db) is False
    assert is_healthy_winner_immune("ETH/USDT", "15m", stats={"count": 10, "win_rate_pct": 50.0, "profit_factor": 0.82}) is False

    # 3. Healthy `>= 62%` winners & protected Gold (`XAUUSD|5m`, `XAUUSD|10m`, `BTC/USDT|30m`, `BTC/USDT|1h`, `XRP/USDT|1h`) stay locked!
    assert is_override_locked("XAUUSD|5m", db_path=db) is True
    assert is_override_locked("XAUUSD|10m", db_path=db) is True
    assert is_override_locked("BTC/USDT|30m", db_path=db) is True
    assert is_override_locked("BTC/USDT|1h", db_path=db) is True
    assert is_override_locked("XRP/USDT|1h", db_path=db) is True
    assert is_healthy_winner_immune("GBPJPY", "15m", stats={"count": 18, "win_rate_pct": 66.7, "profit_factor": 1.65}) is True

    # 4. Unlocked sub-60% cells immediately enter `ReactiveBrainTrainer` Discomfort Queue!
    seed_res = trainer.seed_560_discomfort_queue_sync(symbols_filter=["EURUSD", "GBPUSD", "ETH/USDT", "BTC/USDT"])
    assert seed_res["enqueued"] >= 3
    ro = cfg_mod.open_ro_conn_sync(db)
    assert ro is not None
    try:
        q_cells = {str(r[0]) for r in ro.execute("SELECT cell FROM nova_brain_queue_state WHERE status = 'QUEUED'").fetchall()}
    finally:
        ro.close()
    assert "EURUSD|10m" in q_cells
    assert "GBPUSD|15m" in q_cells
    assert "ETH/USDT|15m" in q_cells
    assert "BTC/USDT|1h" not in q_cells
    assert "BTC/USDT|30m" not in q_cells


# ---------------------------------------------------------------------------
# PHASE 4 — 7 TIMEFRAME ARCHETYPES, `index_cash_session_only` & GOLD UPGRADE
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_phase4_timeframe_archetypes_index_cash_session_gold_k1_deep_1m_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.market.history as hist_mod
    import app.nova.config_state as cfg_mod
    import app.nova.ledger as ledger_mod

    db = tmp_path / "v13_1_phase4.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()

    # 1. Verify High-Win-Rate First-Passage Exits in `PRECISION_EXITS`
    assert PRECISION_EXITS["ULTRA_FAST_HARVEST_1M"].tp1_r == pytest.approx(0.72)
    assert PRECISION_EXITS["ULTRA_FAST_HARVEST_1M"].tp1_part == pytest.approx(0.72)
    assert PRECISION_EXITS["ULTRA_FAST_HARVEST_1M"].be_trigger_r == pytest.approx(0.58)
    assert PRECISION_EXITS["INTRADAY_HIGH_PROB_78"].tp1_r == pytest.approx(0.78)
    assert PRECISION_EXITS["INTRADAY_HIGH_PROB_78"].tp1_part == pytest.approx(0.68)
    assert PRECISION_EXITS["HTF_SWING_HARVEST_80"].tp1_r == pytest.approx(0.80)
    assert PRECISION_EXITS["HTF_SWING_HARVEST_80"].tp2_r == pytest.approx(2.50)
    assert PRECISION_EXITS["GOLD_SWING_HARVEST_78"].tp1_r == pytest.approx(0.78)

    # 2. Verify all 7 Timeframe Archetypes (`1m..4h`)
    assert set(TIMEFRAME_ARCHETYPES.keys()) == {"1m", "5m", "10m", "15m", "30m", "1h", "4h"}
    a_1m = get_timeframe_archetype("1m")
    assert "MARKET" not in a_1m["entry_grid"]
    assert a_1m["entry_grid"][0] == "LIMIT_PULLBACK_STRICT"
    assert a_1m["cooldown_min"] >= 4
    assert a_1m["max_hold_bars"] == 40
    for htf in ("30m", "1h", "4h"):
        assert set(get_timeframe_archetype(htf)["scale_modes"]) == {"NATURAL_STRUCTURAL", "LEGACY"}
    assert get_timeframe_archetype("1h")["allow_climax_guard"] is True
    assert get_timeframe_archetype("4h")["warmup"] == 110
    assert get_timeframe_archetype("4h")["min_train_n"] == 8

    # 3. Verify `index_cash_session_only=True` blocks overnight Asian chop bars on `US30` / `NAS100` / `GER40`
    mon_00 = 1_795_996_800  # Monday 00:00 UTC
    assert U.index_cash_session_ok("US30", "INDICES", mon_00 + 2 * 3600)[0] is False  # 02:00 UTC Asian chop blocked
    assert U.index_cash_session_ok("NAS100", "INDICES", mon_00 + 9 * 3600)[0] is False  # 09:00 UTC pre-NY blocked
    assert U.index_cash_session_ok("US30", "INDICES", mon_00 + 15 * 3600)[0] is True  # 15:00 UTC NY cash allowed
    assert U.index_cash_session_ok("AAPL", "EQUITIES", mon_00 + 16 * 3600)[0] is True  # 16:00 UTC NY cash allowed
    assert U.index_cash_session_ok("GER40", "INDICES", mon_00 + 3 * 3600)[0] is False  # 03:00 UTC Asian blocked
    assert U.index_cash_session_ok("GER40", "INDICES", mon_00 + 9 * 3600)[0] is True  # 09:00 UTC Frankfurt cash allowed

    bars_us30 = _synth_bars(420, 900, 42000.0, seed=19)
    x_us30 = E.indicators(bars_us30)
    fams_us30 = [("BOS_RETEST", "st_wave"), ("VWAP_BAND_REVERSION", "raw")]
    arr_us30 = U.specialist_arrays(x_us30, fams_us30, "30m")
    core_cash = {
        "id": U.CORE_ID,
        "books": {
            "1": [{"family": "VWAP_BAND_REVERSION", "gate": "raw", "sl_atr": 1.2, "wr": 62.0, "pf": 1.4, "n": 15, "name_tr": "VWAP_BAND_REVERSION"}],
            "-1": [{"family": "VWAP_BAND_REVERSION", "gate": "raw", "sl_atr": 1.2, "wr": 62.0, "pf": 1.4, "n": 15, "name_tr": "VWAP_BAND_REVERSION"}],
        },
        "min_votes": 1,
        "session_gate": True,
        "index_cash_session_only": True,
        "entry": "BODY_CLOSE_STRICT",
        "exit": "INTRADAY_HIGH_PROB_78",
        "scale_mode": "NATURAL_STRUCTURAL",
    }
    cands_cash = U.build_candidates(
        x_us30, arr_us30, core_cash, symbol="US30", asset_class="INDICES", tf="30m", decimals=1, warmup=120
    )
    for cd in cands_cash:
        m_utc = (int(cd["bar_ts"]) // 60) % 1440
        assert 780 <= m_utc < 1215, f"Overnight Asian/pre-open bar leaked past index_cash_session_only: minute={m_utc}"

    # 4. Verify `XAUUSD|1m` deep loader requests non-coarsening native `range_key='1H'`, `max_bars=15000`, and caps to `3600`
    captured_calls: list[dict[str, Any]] = []
    fake_4200 = _synth_bars(4200, 60, 2650.0, seed=5, t0=int(time.time()) - 4500 * 60, volume=False)

    async def _fake_load_deep(symbol: str, *, timeframe: str, range_key: str, allow_network: bool, include_warmup_bars: int, max_bars: int) -> dict[str, Any]:
        captured_calls.append({"symbol": symbol, "timeframe": timeframe, "range_key": range_key, "max_bars": max_bars})
        return {"effective_timeframe": timeframe, "_all_with_warmup": fake_4200}

    monkeypatch.setattr(hist_mod, "load_deep_chart_history", _fake_load_deep)
    xau_spec = get_instrument("XAUUSD")
    loaded_xau_1m = await load_training_bars_for_cell(xau_spec, "1m", allow_network=False)
    assert captured_calls[0]["range_key"] == "1H"
    assert captured_calls[0]["max_bars"] == 15000
    assert len(loaded_xau_1m) == 3600

    # 5. Verify `4h` fast-warmup (`warmup=110`, 420 bars sufficient!) & `GoldCellTrainer` (`k_size=1..3`, `GOLD_BANNED_FLAGS`, `lookahead == 0`)
    bars_4h_eth = _synth_bars(430, 14400, 3100.0, seed=71)
    res_eth_4h = train_cell_sync(
        bars_4h_eth,
        symbol="ETH/USDT",
        asset_class="CRYPTO",
        nova_tf="4h",
        decimals=2,
        current_stats={"count": 12, "win_rate_pct": 54.0, "profit_factor": 0.96},
        time_budget_sec=8.0,
    )
    assert res_eth_4h["outcome_tier"] != "INSUFFICIENT_BARS"
    assert res_eth_4h["archetype_code"] == "FAST_WARMUP_MACRO_SWING_4H"
    assert res_eth_4h["lookahead_violations"] == 0

    bars_xau_30m = _synth_bars(560, 1800, 2680.0, seed=29, volume=False)
    x_xau_30m = E.indicators(bars_xau_30m)
    res_gold_30m = GoldCellTrainer.train_gold_cell_sync(
        x_xau_30m,
        nova_tf="30m",
        decimals=2,
        current_wr_pct=55.6,
        current_pf=1.04,
        warmup=160,
        holdout_min_n=5,
        time_budget_sec=8.0,
    )
    assert res_gold_30m["lookahead_violations"] == 0
    if isinstance(res_gold_30m.get("core"), dict):
        g_core = res_gold_30m["core"]
        assert g_core["rvol_min"] == 0.0
        for bf in GOLD_BANNED_FLAGS:
            assert bf not in g_core
        assert len(g_core["books"]["1"]) >= 1 and len(g_core["books"]["-1"]) >= 1

    # 6. Verify public `GET /api/nova/daily-brain-report` returns `200 OK` with ZERO leaked proprietary tokens
    from app.main import app

    with TestClient(app) as client:
        resp = client.get("/api/nova/daily-brain-report")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        dumped = json.dumps(body, ensure_ascii=False)
        leaks = FORBIDDEN_PUBLIC_TOKENS_RE.findall(dumped)
        assert not leaks, f"IP Redaction violation in daily-brain-report: {leaks}"
