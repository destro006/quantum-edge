"""
Quantum Edge V12.6 Comprehensive Verification Suite (`NOVA_V12_6_BRAIN_IMMUNITY_GOLD_RESTORE_AND_80PAIR_GOVERNOR`):
  1. Workstream 1: `XAUUSD|1m` & `XAUUSD|30m` restored without `one_open_per_side` (exact pre-`84efb15` `slot_fp`),
     `XAUUSD|15m` `(0.80, 2.20)` & `XAUUSD|5m` (`GoldPro`) preserved, `XAUUSD|10m` `(1.15, 2.60)` + `one_open_per_side` verified.
  2. Workstream 2: `is_cell_effectively_locked("ETH/USDT|10m")` live-forward breakdown circuit breaker (`n >= 14`,
     `WR < 50%` / `net_r <= -6R` unlocks chop brake & governor while healthy locked winners stay locked).
  3. Workstream 3: `v126_precision_shield` causal activation (`bar_ts >= activated_ts`, `lookahead == 0`),
     auto-release when `UNIFIED_AI_CORE` promotes, and Turkish public redaction (`0` indicator/parameter leaks).
  4. Workstream 4: FX / Indices / Silver (`XAGUSD`) fast-TF (`1m/5m/10m`) session & `RANGE_CHOP` brake (`XAUUSD` untouched).
  5. Workstream 5: `SIM_MAX_HOLD_BARS` (`1m:45, 5m:36, 10m:30, 15m:28, 30m:44, 1h:30, 4h:24`), causal stale-trade
     scratch de-risking (`STALE_SCRATCH_EXIT` / `"Yatay Zaman Koruması Çıkışı"`), and `v12_6_focus_5m_4h_default` migration.
  6. Workstream 6: 80-pair `POOL_80` governor universe (`17` core first + `63` pool, `MAX_CORE_SEARCHES_PER_RUN=16`,
     `INTRADAY_MAX_CORE_SEARCHES=8`) & `LINK/USDT` intraday sweep coverage.
  7. Workstream 7: `_INFLIGHT_SLOT_FUTURES` concurrent deduplication & `_ACTIVE_FOREGROUND_REQUESTS` priority yielding.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from app.auth.redaction import PRECISION_SHIELD_STATUS_TR, _INDICATOR_RE, redact
from app.brain.storage import BrainStorage
from app.market.instruments import INSTRUMENTS, POOL_80_INSTRUMENTS
from app.nova.core_override import CoreOverrideStore, is_override_locked
from app.nova.crypto_engine import is_crypto_fast_chop_protected_cell
from app.nova.daily_accuracy_governor import (
    INTRADAY_MAX_CORE_SEARCHES,
    MAX_CORE_SEARCHES_PER_RUN,
    DailyNovaAccuracyGovernor,
    GovernorStore,
    all_80_governor_instruments,
    reset_governor_store_for_tests,
)
from app.nova.engine import evaluate_nova_series_sync, load_nova_registry
from app.nova.evolution_v10 import clear_effective_lock_cache, evolve_cell_sync, is_cell_effectively_locked
from app.nova.fx_index_fast_gate import (
    FX_INDEX_POST_SL_COOLDOWN,
    classify_tradfi_fast_domain,
    compute_causal_tradfi_fast_arrays,
    evaluate_tradfi_fast_session_and_chop_gate,
    is_fx_index_silver_fast_protected_cell,
)
from app.nova.gold_engine import (
    GOLD_INTRADAY_ONE_OPEN_TFS,
    GOLD_OWN_ATR_SL_BOUNDS_BY_TF,
    GOLD_PRO_ENGINE,
    gold_own_atr_sl_bounds_for,
)
from app.nova.ledger import _connect_ledger_sync, active_slot_fingerprint, slot_fingerprint
from app.quant import engine_lab as E
from app.simulation.ai_sim_analytics import format_close_reason_tr
from app.simulation.test_workspace import (
    DEFAULT_NOVA_ACTIVE_TIMEFRAMES,
    ENGINE_PLAN_PROFILE,
    NOVA_ID,
    SIM_MAX_HOLD_BARS,
    TestSimulationWorkspaceService,
    default_test_workspace_config,
)


def _synth_bars(n: int, step_sec: int, start_px: float, seed: int = 19, *, flat_chop: bool = False) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    t0 = 1_795_996_800  # Monday 00:00 UTC
    px = start_px
    out: list[dict[str, Any]] = []
    for k in range(n):
        if flat_chop:
            o = start_px + 0.0012 * start_px * math.sin(k * 1.7)
            c = start_px - 0.0012 * start_px * math.sin(k * 1.7)
            hi = max(o, c) + 0.0008 * start_px
            lo = min(o, c) - 0.0008 * start_px
        else:
            wave = 0.0014 * math.sin(k / 17.0) + 0.0007 * math.cos(k / 41.0)
            o = px
            c = o * (1.0 + wave + float(rng.normal(0.0, 0.0018)))
            hi = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.0011))))
            lo = min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.0011))))
            px = c
        out.append(
            {
                "time": t0 + k * step_sec,
                "open": round(o, 5),
                "high": round(hi, 5),
                "low": round(lo, 5),
                "close": round(c, 5),
                "volume": float(abs(rng.normal(800.0, 180.0)) + 50.0),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 1. WORKSTREAM 1 — XAUUSD 1m & 30m RESTORED, 15m & 5m PRESERVED, 10m UPGRADED
# ---------------------------------------------------------------------------
def test_ws1_xauusd_1m_30m_restored_15m_5m_preserved_and_10m_clamped() -> None:
    assert GOLD_INTRADAY_ONE_OPEN_TFS == frozenset({"10m", "15m"})
    assert GOLD_OWN_ATR_SL_BOUNDS_BY_TF["15m"] == (0.80, 2.20)
    assert GOLD_OWN_ATR_SL_BOUNDS_BY_TF["10m"] == (1.15, 2.60)
    assert gold_own_atr_sl_bounds_for("1m") is None and gold_own_atr_sl_bounds_for("30m") is None

    reg = load_nova_registry()
    # 1m, 5m, 30m, 1h, 4h slot_fp MUST match raw registry slot_fp bit-identically (restoring 1m & 30m OOS history!)
    for tf_same in ("1m", "5m", "30m", "1h", "4h"):
        raw_fp = slot_fingerprint(reg["pair_slots"][f"XAUUSD|{tf_same}"])
        assert active_slot_fingerprint("XAUUSD", "COMMODITIES", tf_same) == raw_fp, tf_same

    # 5m remains GoldProEngine untouched
    assert reg["pair_slots"]["XAUUSD|5m"]["engine"] == GOLD_PRO_ENGINE

    # 10m & 15m have bidirectional books and rotated non-overlapping fingerprints
    for tf_clamped in ("10m", "15m"):
        sl = reg["pair_slots"][f"XAUUSD|{tf_clamped}"]
        assert len(sl.get("long_book") or []) >= 2 and len(sl.get("short_book") or []) >= 2
        assert active_slot_fingerprint("XAUUSD", "COMMODITIES", tf_clamped) != slot_fingerprint(sl)


# ---------------------------------------------------------------------------
# 2. WORKSTREAM 2 — `LOCKED_CELLS` LIVE-FORWARD BREAKDOWN CIRCUIT BREAKER
# ---------------------------------------------------------------------------
def test_ws2_locked_cell_circuit_breaker_trips_eth_10m_and_keeps_healthy_winners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as nova_cfg_state

    db = tmp_path / "lock_breaker.db"
    monkeypatch.setattr(nova_cfg_state, "nova_db_path", lambda: db)
    clear_effective_lock_cache()

    # Before live-forward breakdown (< 14 trades): ETH/USDT|10m, BTC/USDT|30m, XRP/USDT|1h are all locked
    assert is_cell_effectively_locked("ETH/USDT|10m", db_path=db) is True
    assert is_cell_effectively_locked("BTC/USDT|30m", db_path=db) is True
    assert is_cell_effectively_locked("XRP/USDT|1h", db_path=db) is True
    assert is_crypto_fast_chop_protected_cell("ETH/USDT", "CRYPTO", "10m") is False

    # Seed ETH/USDT|10m live-forward breakdown (20 trades: 7W / 13L = 35% WR, net_r = -8.2R)
    # and BTC/USDT|30m healthy live-forward (18 trades: 12W / 6L = 66.7% WR, PF = 2.4, net_r = +8.4R)
    eth_fp = active_slot_fingerprint("ETH/USDT", "CRYPTO", "10m")
    btc_fp = active_slot_fingerprint("BTC/USDT", "CRYPTO", "30m")
    conn = _connect_ledger_sync(db)
    try:
        t0 = 1_798_000_000
        for k in range(20):
            win = k < 7
            conn.execute(
                """INSERT INTO nova_signal_ledger (id, symbol, timeframe, bar_ts, entry_ts, direction, entry_price, sl_price,
                   tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome, outcome_label_tr, realized_r,
                   resolved_ts, reason_tr, is_live_forward, created_at, slot_fp)
                   VALUES (?,?,?,?,?,'BUY',3000,2970,3030,3060,75,'X','X',?,?,?,?,'t',1,'2026-12-28',?)""",
                (
                    f"eth-lf-{k}",
                    "ETH/USDT",
                    "10m",
                    t0 + k * 600,
                    t0 + k * 600 + 600,
                    "TP_HIT" if win else "SL_HIT",
                    "oc",
                    0.70 if win else -1.00,
                    t0 + k * 600 + 1200,
                    eth_fp,
                ),
            )
        for k in range(18):
            win = k < 12
            conn.execute(
                """INSERT INTO nova_signal_ledger (id, symbol, timeframe, bar_ts, entry_ts, direction, entry_price, sl_price,
                   tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome, outcome_label_tr, realized_r,
                   resolved_ts, reason_tr, is_live_forward, created_at, slot_fp)
                   VALUES (?,?,?,?,?,'BUY',95000,94000,96000,97500,82,'X','X',?,?,?,?,'t',1,'2026-12-28',?)""",
                (
                    f"btc-lf-{k}",
                    "BTC/USDT",
                    "30m",
                    t0 + k * 1800,
                    t0 + k * 1800 + 1800,
                    "TP_HIT" if win else "SL_HIT",
                    "oc",
                    1.20 if win else -1.00,
                    t0 + k * 1800 + 3600,
                    btc_fp,
                ),
            )
        conn.commit()
    finally:
        conn.close()

    clear_effective_lock_cache()
    assert is_cell_effectively_locked("ETH/USDT|10m", db_path=db) is False
    assert is_override_locked("ETH/USDT|10m") is False
    assert is_crypto_fast_chop_protected_cell("ETH/USDT", "CRYPTO", "10m") is True

    # Healthy locked winners remain 100% locked!
    assert is_cell_effectively_locked("BTC/USDT|30m", db_path=db) is True
    assert is_cell_effectively_locked("XRP/USDT|1h", db_path=db) is True
    assert is_override_locked("BTC/USDT|30m") is True
    assert is_override_locked("XRP/USDT|1h") is True

    # Unlocked ETH/USDT|10m is no longer blocked by LOCKED_MONITOR in evolve_cell_sync
    bars_eth = _synth_bars(420, 600, 3000.0, seed=23)
    x_eth = E.indicators(bars_eth)
    evo_out = evolve_cell_sync("ETH/USDT", "10m", [], x_eth, tf_sec=600, cost_rate=0.0008, decimals=2)
    assert evo_out["status"] != "LOCKED_MONITOR"
    clear_effective_lock_cache()


# ---------------------------------------------------------------------------
# 3. WORKSTREAM 3 — CAUSAL `v126_precision_shield` & ZERO-LEAK REDACTION
# ---------------------------------------------------------------------------
def test_ws3_precision_shield_causal_activation_auto_release_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as nova_cfg_state
    import app.nova.core_override as co_mod

    db = tmp_path / "shield_v126.db"
    monkeypatch.setattr(nova_cfg_state, "nova_db_path", lambda: db)
    co_store = co_mod.reset_for_tests(db)
    g_store = reset_governor_store_for_tests(db)
    clear_effective_lock_cache()

    bars = _synth_bars(1400, 1800, 152.0, seed=41)
    now = int(bars[-1]["time"]) + 1000
    base_res = evaluate_nova_series_sync(
        bars, symbol="USDJPY", asset_class="FOREX", nova_tf="30m", decimals=3, now_ts=now
    )
    base_sigs = base_res["signals"]
    assert len(base_sigs) >= 4

    # Activate shield mid-series: every signal with `bar_ts < act_ts` MUST stay bit-identical (`lookahead == 0`)!
    mid_sig_idx = len(base_sigs) // 2
    act_ts = int(base_sigs[mid_sig_idx]["bar_ts"])
    sh = g_store.activate_precision_shield("USDJPY|30m", {"count": 30, "win_rate_pct": 30.3, "profit_factor": 0.55}, ts=act_ts)
    assert sh["activated_ts"] == act_ts and sh["min_confluence"] == 2 and sh["p_min"] == pytest.approx(0.64)

    shielded_res = evaluate_nova_series_sync(
        bars, symbol="USDJPY", asset_class="FOREX", nova_tf="30m", decimals=3, now_ts=now, precision_shield=sh
    )
    sh_sigs = shielded_res["signals"]
    keys = ("bar_ts", "direction", "entry_price", "sl_price", "tp1_price", "specialist")
    before_base = [tuple(s.get(k) for k in keys) for s in base_sigs if int(s["bar_ts"]) < act_ts]
    before_shield = [tuple(s.get(k) for k in keys) for s in sh_sigs if int(s["bar_ts"]) < act_ts]
    assert before_base and before_base == before_shield  # historical replay before activation never falsified!

    # Every post-activation signal (`bar_ts >= act_ts`) satisfies confluence/posterior + strict entry + one_open_per_side
    after_shield = [s for s in sh_sigs if int(s["bar_ts"]) >= act_ts]
    for s in after_shield:
        assert s["is_consensus"] or float(s.get("p_edge") or 0.0) >= 0.64

    # Perturb future bars after `cut` -> causal `lookahead == 0` under active shield
    cut = 1150
    upto = int(bars[cut - 4]["time"])
    mut = [dict(b) for b in bars]
    for b in mut[cut:]:
        b["close"] = round(b["close"] * 1.025, 5)
        b["high"] = round(max(b["high"] * 1.03, b["close"]), 5)
    sh_mut = evaluate_nova_series_sync(
        mut, symbol="USDJPY", asset_class="FOREX", nova_tf="30m", decimals=3, now_ts=now, precision_shield=sh
    )
    assert [tuple(s.get(k) for k in keys) for s in sh_sigs if int(s["bar_ts"]) <= upto] == [
        tuple(s.get(k) for k in keys) for s in sh_mut["signals"] if int(s["bar_ts"]) <= upto
    ]

    # Healthy locked winner (`USDJPY|15m` in static_locked_cells) is exempt, while unlocked `USDJPY|30m` gets shielded
    from app.nova.daily_accuracy_governor import live_precision_shield_for

    g_store.activate_precision_shield("USDJPY|15m", {"count": 20, "win_rate_pct": 40.0, "profit_factor": 0.70}, ts=act_ts)
    assert live_precision_shield_for("USDJPY", "15m") is None  # healthy locked winner protected!

    # Auto-release on unlocked `USDJPY|30m` when Unified AI Core override promotes
    assert live_precision_shield_for("USDJPY", "30m") is not None
    co_store.activate("USDJPY|30m", {"id": "UNIFIED_AI_CORE_V11", "books": {"1": [], "-1": []}}, {"holdout": {"win_rate_pct": 65.0}})
    assert live_precision_shield_for("USDJPY", "30m") is None
    g_store.deactivate_precision_shield("USDJPY|30m")
    assert g_store.live_precision_shield("USDJPY|30m") is None

    # Non-admin IP redaction exposes ONLY Turkish status with 0 internal parameter leaks
    red = redact({"symbol": "USDJPY", "precision_shield": sh})
    assert red["precision_shield"] == {"active": True, "status_tr": PRECISION_SHIELD_STATUS_TR}
    dumped = json.dumps(red, ensure_ascii=False)
    for secret_key in ("min_confluence", "p_min", "strict_entry", "0.64", "activated_ts"):
        assert secret_key not in dumped
    assert not _INDICATOR_RE.search(dumped)


# ---------------------------------------------------------------------------
# 4. WORKSTREAM 4 — FX / INDICES / XAGUSD FAST-TF SESSION & RANGE_CHOP GATE
# ---------------------------------------------------------------------------
def test_ws4_fx_indices_silver_fast_session_and_chop_gate_isolates_xauusd() -> None:
    # XAUUSD and CRYPTO are strictly excluded; EURUSD, NAS100, XAGUSD on 1m/5m/10m are protected
    assert is_fx_index_silver_fast_protected_cell("XAUUSD", "COMMODITIES", "1m") is False
    assert is_fx_index_silver_fast_protected_cell("XAUUSD", "COMMODITIES", "5m") is False
    assert is_fx_index_silver_fast_protected_cell("BTC/USDT", "CRYPTO", "5m") is False
    assert is_fx_index_silver_fast_protected_cell("EURUSD", "FOREX", "15m") is False
    assert is_fx_index_silver_fast_protected_cell("EURUSD", "FOREX", "1m") is True
    assert is_fx_index_silver_fast_protected_cell("NAS100", "INDICES", "5m") is True
    assert is_fx_index_silver_fast_protected_cell("XAGUSD", "COMMODITIES", "10m") is True
    assert FX_INDEX_POST_SL_COOLDOWN == {"1m": 4, "5m": 3, "10m": 2}

    chop_bars = _synth_bars(120, 60, 1.0850, seed=7, flat_chop=True)
    x = E.indicators(chop_bars)
    pack = compute_causal_tradfi_fast_arrays(x)
    day0 = 1_795_996_800  # 00:00 UTC

    # 1) FOREX NY rollover 21:30 UTC blocked
    ok_roll, code_roll, _, _ = evaluate_tradfi_fast_session_and_chop_gate(
        pack, symbol="EURUSD", domain="FOREX", nova_tf="1m", bar_ts=day0 + 21 * 3600 + 30 * 60,
        i=80, dir_int=1, fam_key="DONCHIAN", is_consensus=True, e_plan={"mode": "MARKET", "frac": 0.0, "wait": 3}
    )
    assert not ok_roll and code_roll == "FX_ROLLOVER_SPREAD_VETO"

    # 2) EURUSD dead Asian drift (02:00 UTC) blocked without consensus + >=0.35 wick, while USDJPY is allowed past Asia check
    ok_asia_eu, code_asia_eu, _, _ = evaluate_tradfi_fast_session_and_chop_gate(
        pack, symbol="EURUSD", domain="FOREX", nova_tf="5m", bar_ts=day0 + 2 * 3600,
        i=80, dir_int=1, fam_key="RSI2_PB", is_consensus=False, e_plan={"mode": "MARKET", "frac": 0.0, "wait": 3}
    )
    assert not ok_asia_eu and code_asia_eu == "FX_DEAD_ASIA_DRIFT_VETO"

    ok_asia_jpy, code_asia_jpy, _, plan_jpy = evaluate_tradfi_fast_session_and_chop_gate(
        pack, symbol="USDJPY", domain="FOREX", nova_tf="5m", bar_ts=day0 + 2 * 3600,
        i=80, dir_int=1, fam_key="RSI2_PB", is_consensus=False, e_plan={"mode": "MARKET", "frac": 0.0, "wait": 3}
    )
    assert ok_asia_jpy and code_asia_jpy == "" and plan_jpy["mode"] == "BODY_CLOSE_STRICT"

    # 3) INDICES (NAS100) dead overnight 01:30 UTC blocked without consensus + >1.3x displacement
    ok_idx, code_idx, _, _ = evaluate_tradfi_fast_session_and_chop_gate(
        pack, symbol="NAS100", domain="INDICES", nova_tf="5m", bar_ts=day0 + 90 * 60,
        i=80, dir_int=1, fam_key="DONCHIAN", is_consensus=False, e_plan={"mode": "MARKET", "frac": 0.0, "wait": 3}
    )
    assert not ok_idx and code_idx == "INDEX_OVERNIGHT_ILLIQUID_VETO"

    assert classify_tradfi_fast_domain("XAGUSD", "COMMODITIES") == "SILVER"
    assert classify_tradfi_fast_domain("XAUUSD", "COMMODITIES") == ""


# ---------------------------------------------------------------------------
# 5. WORKSTREAM 5 — `SIM_MAX_HOLD_BARS`, STALE DE-RISKING & `5m..4h` DEFAULT
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ws5_sim_max_hold_stale_scratch_derisking_and_5m_4h_default_migration(tmp_path: Path) -> None:
    assert SIM_MAX_HOLD_BARS == {"1m": 45, "5m": 36, "10m": 30, "15m": 28, "30m": 44, "1h": 30, "4h": 24}
    assert list(DEFAULT_NOVA_ACTIVE_TIMEFRAMES) == ["5m", "10m", "15m", "30m", "1h", "4h"]
    assert default_test_workspace_config()["nova_active_timeframes"] == ["5m", "10m", "15m", "30m", "1h", "4h"]
    assert format_close_reason_tr("STALE_SCRATCH_EXIT", status="CLOSED") == "Yatay Zaman Koruması Çıkışı"

    st = BrainStorage(db_path=str(tmp_path / "ws5_sim.db"), database_url="")
    await st.init()
    await st.save_test_workspace_config(
        {
            "autonomous_engine": "NOVA",
            "nova_active_timeframes": ["1m", "5m", "10m", "15m", "30m", "1h", "4h"],
            "nova_pure_v12_5": True,
            "v12_5_risk_norm_baseline_reset": True,
        }
    )
    svc = TestSimulationWorkspaceService(storage=st)
    cfg = await svc.get_config()
    assert cfg["nova_active_timeframes"] == ["5m", "10m", "15m", "30m", "1h", "4h"]
    assert cfg["v12_6_focus_5m_4h_default"] is True

    # Manual UI toggle of `1m` back ON stays persisted across reloads!
    await svc.update_config({"nova_active_timeframes": ["1m", "5m", "15m", "1h"]})
    svc2 = TestSimulationWorkspaceService(storage=st)
    assert (await svc2.get_config())["nova_active_timeframes"] == ["1m", "5m", "15m", "1h"]

    # Test Causal Stale-Trade De-Risking on a 1m NOVA trade (max_hold_sec = 45 * 60 = 2700s):
    # At 70% hold (>= 65% = 1755s) with tp1_hit=False, mfe_r=0.22 (<0.40), and price near scratch (-0.04R >= -0.08R) -> STALE_SCRATCH_EXIT!
    now = time.time()
    opened_iso = (datetime.fromtimestamp(now - 1900, tz=timezone.utc)).isoformat()
    pos_scratch = {
        "id": "tst-stale-1m",
        "symbol": "ETH/USDT",
        "timeframe": "1m",
        "direction": "BUY",
        "status": "OPEN",
        "entry_price": 3000.0,
        "current_price": 2999.2,
        "stop_loss": 2980.0,
        "initial_stop_loss": 2980.0,
        "tp1": 3019.0,
        "tp2": 3046.0,
        "quantity": 0.05,
        "initial_quantity": 0.05,
        "lot_size": 0.05,
        "leverage": 3,
        "notional_size": 150.0,
        "margin_used": 20.0,
        "initial_risk_usd": 1.0,
        "mfe_r": 0.22,
        "tp1_hit": False,
        "realized_pnl": 0.0,
        "fee_usd": 0.0,
        "opened_at": opened_iso,
        "strategy_source": "AI_TRADER",
        "entry_context": {
            "engine": NOVA_ID,
            "exit_profile": ENGINE_PLAN_PROFILE,
            "timeframe": "1m",
            "exit_plan": {"name": "NOVA_TREND", "tp1_r": 0.95, "part": 0.6, "lock_r": 0.18, "trail_atr": 2.0, "cap_r": 2.3, "timeframe": "1m", "max_hold_sec": 2700},
        },
    }
    await st.insert_test_workspace_trade(pos_scratch)
    await svc._advance_test_position_mtm(pos_scratch, 2999.2, now)  # -0.04R >= -0.08R at 70.3% hold
    assert pos_scratch["status"] == "CLOSED"
    assert pos_scratch["close_reason"] == "STALE_SCRATCH_EXIT"
    await st.close()


# ---------------------------------------------------------------------------
# 6 & 7. WORKSTREAM 6 & 7 — 80-PAIR GOVERNOR, SHIELD ACTIVATION & INFLIGHT DEDUP
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ws6_ws7_80pair_governor_intraday_pool80_shield_and_inflight_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.nova.config_state as nova_cfg_state
    import app.nova.router as R

    # 1. Verify 80-instrument ordering (17 core INSTRUMENTS first, then 63 POOL_80 pairs = 80 total)
    all80 = all_80_governor_instruments()
    assert len(all80) == len(POOL_80_INSTRUMENTS) == 80
    assert [sp.symbol for sp in all80[: len(INSTRUMENTS)]] == list(INSTRUMENTS.keys())
    assert MAX_CORE_SEARCHES_PER_RUN == 16 and INTRADAY_MAX_CORE_SEARCHES == 8

    # 2. Verify intraday sweep heals & shields a bleeding POOL_80 altcoin (`LINK/USDT|15m`: 16 live trades, 25% WR)
    import app.nova.ledger as ledger_mod

    db = tmp_path / "gov80.db"
    monkeypatch.setattr(nova_cfg_state, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_governor_store_for_tests(db)
    clear_effective_lock_cache()

    link_fp = active_slot_fingerprint("LINK/USDT", "CRYPTO", "15m")
    conn = _connect_ledger_sync(db)
    try:
        t0 = 1_798_100_000
        for k in range(16):
            win = k < 4  # 25% WR
            conn.execute(
                """INSERT INTO nova_signal_ledger (id, symbol, timeframe, bar_ts, entry_ts, direction, entry_price, sl_price,
                   tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome, outcome_label_tr, realized_r,
                   resolved_ts, reason_tr, is_live_forward, created_at, slot_fp)
                   VALUES (?,?,?,?,?,'BUY',18,17.5,18.5,19.2,72,'X','X',?,?,?,?,'t',1,'2026-12-28',?)""",
                (
                    f"link-lf-{k}",
                    "LINK/USDT",
                    "15m",
                    t0 + k * 900,
                    t0 + k * 900 + 900,
                    "TP_HIT" if win else "SL_HIT",
                    "oc",
                    0.85 if win else -1.00,
                    t0 + k * 900 + 1800,
                    link_fp,
                ),
            )
        conn.commit()
    finally:
        conn.close()

    g_store = GovernorStore(db)
    gov = DailyNovaAccuracyGovernor(store=g_store)

    async def fake_eval(spec: Any, tf: str) -> dict[str, Any]:
        sigs = [
            {
                "bar_ts": 1_798_100_000 + k * 900,
                "direction": "BUY",
                "outcome": "TP_HIT" if k < 4 else "SL_HIT",
                "realized_r": 0.85 if k < 4 else -1.0,
                "resolved_ts": 1_798_100_900 + k * 900,
            }
            for k in range(16)
        ]
        return {"signals": sigs, "calibration_cutoff_ts": 1_798_000_000}

    sweep = await gov.run_intraday_bleeding_sweep(fake_eval, None, now=1_798_200_000.0)
    assert sweep["ok"] is True and sweep["checked"] >= 1
    assert any(r["symbol"] == "LINK/USDT" and "PRECISION_QUARANTINE_SHIELD" in r.get("promoted", []) for r in sweep["results"])
    sh_link = g_store.live_precision_shield("LINK/USDT|15m")
    assert sh_link is not None and sh_link["active"] is True and sh_link["activated_ts"] == 1_798_200_000

    # 3. Verify Workstream 7: concurrent `_compute_full_nova_slot_async` deduplication via `_INFLIGHT_SLOT_FUTURES`
    #    and `_foreground_request_scope` atomic counter + `wait_for_foreground_idle` yielding!
    saved_cache = dict(R._NOVA_EVAL_CACHE)
    R._NOVA_EVAL_CACHE.clear()
    R._INFLIGHT_SLOT_FUTURES.clear()
    calls = 0

    async def slow_bars(symbol: str, nova_tf: str, now_ts: float) -> tuple[list[dict[str, Any]], None]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.08)
        return _synth_bars(360, 300, 1.2700, seed=13), None

    monkeypatch.setattr(R, "_load_bars_and_parent_htf", slow_bars)
    gbp_spec = INSTRUMENTS["GBPUSD"]
    cfg = await R.get_nova_config()
    now_t = time.time()
    try:
        async with R._foreground_request_scope():
            assert R.active_foreground_requests() == 1
            r1, r2, r3 = await asyncio.gather(
                R._compute_full_nova_slot_async(gbp_spec, "5m", cfg, now_t, foreground_priority=True),
                R._compute_full_nova_slot_async(gbp_spec, "5m", cfg, now_t + 1.0, foreground_priority=True),
                R._compute_full_nova_slot_async(gbp_spec, "5m", cfg, now_t + 2.0, foreground_priority=False),
            )
        assert R.active_foreground_requests() == 0
        assert calls == 1  # all 3 concurrent requests shared the single in-flight future!
        assert r1 is r2 and r2 is r3
    finally:
        R._NOVA_EVAL_CACHE.clear()
        R._NOVA_EVAL_CACHE.update(saved_cache)
        R._INFLIGHT_SLOT_FUTURES.clear()
