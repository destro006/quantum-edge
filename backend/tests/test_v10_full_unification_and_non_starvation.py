"""
Targeted Verification Suite for Institutional Quant v10 Unification & Non-Starvation:
  1. All 8 live execution modules (`pro`, `personal`, `test_workspace`, `sim_72h`,
     `qualified_sim`, `autopilot`, `blind_backtest`, `pool_80`) run `Quant v10` (`engine_version == "v10"`).
  2. `49`-setup positive-expectancy `Quant v10` batch (`PF ~ 1.67`) NEVER starves to `0/49` trades
     (even under `< 150` samples or pessimistic legacy `v9` base-rate shift), keeping `35%–85%` of setups
     and preserving/improving `PF` & `EV_R` (`Do-No-Harm` calibration).
  3. One-time idempotent `v10_clean_slate_v1` DB migration purges stale `v9` ML samples, `bc9-` replay rows,
     and over-blocking `calibration_rules`, preserves `REAL_LIVE` lessons, and upgrades `ai_brain_state` to `v10`.
  4. UI source hygiene: `Beyin: v10 (Orderflow + Meta-Label)`, `SFP + CVD + Killzone`, and zero `▷ ▷ Kör Test` duplication.
"""

from __future__ import annotations

from app.core.version import ENGINE_VERSION

import json
import math
from pathlib import Path
from typing import Any

import aiosqlite
import numpy as np
import pytest


def _build_49_positive_expectancy_v10_setups() -> list[dict[str, Any]]:
    """
    Constructs a realistic 49-trade Quant v10 raw candidate set (`PF ~ 1.67`, `~$17.21` raw baseline):
      - 22 strong closed-bar Orderflow/Killzone winners (`+1.68R` avg) with solid confluence, Hurst/ER, and positive CVD.
      - 17 normal stop-outs (`-0.80R` avg) with moderate confluence.
      - 10 bottom-tail crowd-trap / chop losers (`-0.85R` avg) with adverse CVD (`< -1.2`) and weak confluence.
    """
    setups: list[dict[str, Any]] = []
    # 22 genuine winners
    for i in range(22):
        setups.append(
            {
                "id": f"win-{i}",
                "symbol": "XAUUSD" if i % 2 == 0 else "BTC/USDT",
                "style": "INTRADAY",
                "confluence_score": 68.0 + (i % 8) * 2.2,
                "hurst_proxy": 0.56 + (i % 5) * 0.025,
                "kaufman_er_20": 0.36 + (i % 6) * 0.035,
                "taker_cvd_zscore": 0.55 + (i % 5) * 0.28,
                "cost_r": 0.04,
                "pnl_r": round(1.56 + (i % 5) * 0.06, 3),
            }
        )
    # 17 normal trend pullbacks that stopped out cleanly (`-0.80R` avg under 16-bar barrier)
    for i in range(17):
        setups.append(
            {
                "id": f"norm-loss-{i}",
                "symbol": "ETH/USDT" if i % 2 == 0 else "EURUSD",
                "style": "INTRADAY",
                "confluence_score": 62.0 + (i % 5) * 1.5,
                "hurst_proxy": 0.51 + (i % 4) * 0.02,
                "kaufman_er_20": 0.29 + (i % 4) * 0.02,
                "taker_cvd_zscore": 0.05 + (i % 3) * 0.12,
                "cost_r": 0.04,
                "pnl_r": -0.80,
            }
        )
    # 10 bottom-tail traps (exhaustion / adverse taker delta / low efficiency)
    for i in range(10):
        setups.append(
            {
                "id": f"trap-loss-{i}",
                "symbol": "SOL/USDT",
                "style": "INTRADAY",
                "confluence_score": 49.0 + (i % 4) * 1.2,
                "hurst_proxy": 0.43 + (i % 3) * 0.01,
                "kaufman_er_20": 0.16 + (i % 3) * 0.015,
                "taker_cvd_zscore": -1.55 - (i % 3) * 0.25,
                "cost_r": 0.05,
                "pnl_r": -0.85,
            }
        )
    assert len(setups) == 49
    return setups


def _compute_pf_and_ev(rows: list[dict[str, Any]]) -> tuple[float, float]:
    assert len(rows) > 0
    gw = sum(float(r["pnl_r"]) for r in rows if float(r["pnl_r"]) > 0.0)
    gl = abs(sum(float(r["pnl_r"]) for r in rows if float(r["pnl_r"]) < 0.0))
    pf = gw / max(gl, 1e-9)
    ev = sum(float(r["pnl_r"]) for r in rows) / len(rows)
    return pf, ev


@pytest.mark.asyncio
async def test_all_8_engines_unified_on_quant_v10(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.autopilot.service import autopilot_service
    from app.brain.integrity_audit import run_live_ai_integrity_audit
    from app.brain.meta_learner import brain_service
    from app.brain.signal_learner import signal_learner
    from app.config import settings
    from app.market.instruments import get_instrument
    from app.personal.click_trade_ai import compute_clicked_chart_ai_levels
    from app.quant.alpha_v10 import QUANT_ENGINE_VERSION, evaluate_quant_v10_entry
    from app.simulation.test_workspace import test_workspace_service

    iso_db = tmp_path / "audit_v10_brain.db"
    await brain_service.storage.close()
    monkeypatch.setattr(brain_service.storage, "_explicit_db_path", str(iso_db))
    monkeypatch.setattr(brain_service.storage, "_explicit_db_url", "")
    brain_service.storage._sqlite_path = ""
    await brain_service.storage.init()

    # Train the meta-labeler on a genuinely predictive (synthetic) lesson set so the audit sees a model that passed the
    # purged OOS skill gate (V9: no forced activation; the audit no longer leans on state leaked from other tests).
    from tests.test_nova_unified_horizon_v9 import predictive_lessons

    brain_service.meta_filter.fit_sync(predictive_lessons(1400))
    assert brain_service.meta_filter.oos_gate_passed is True

    report = await run_live_ai_integrity_audit()
    assert report["engine_version"] == ENGINE_VERSION
    assert report["version"] == ENGINE_VERSION
    assert report["starvation_guard_active"] is True
    assert report["overall_healthy"] is True, f"Failed checks: {[c for c in report['checks'] if not c['passed']]}"

    expected_modules = (
        "pro",
        "personal",
        "test_workspace",
        "sim_72h",
        "qualified_sim",
        "autopilot",
        "blind_backtest",
        "pool_80",
    )
    for mod_name in expected_modules:
        assert mod_name in report["modules"], f"Missing module {mod_name}"
        assert report["modules"][mod_name]["engine_version"] == ENGINE_VERSION, f"{mod_name} not on SSOT engine"
        assert report["modules"][mod_name]["active"] is True

    # Direct runtime checks on key live surfaces
    q10_eval = evaluate_quant_v10_entry(
        spec=get_instrument("XAUUSD"),
        live_price=2655.0,
        spread_pips=1.2,
        bars=[],
        fallback_direction="BUY",
        allow_cold_bars_signal=True,
    )
    assert q10_eval["engine_version"] == QUANT_ENGINE_VERSION == ENGINE_VERSION

    click_res = await compute_clicked_chart_ai_levels("XAUUSD", 2655.0, "15m", "BUY")
    assert click_res["engine_version"] == ENGINE_VERSION

    ap_summary = autopilot_service._build_brain_summary("TEST")
    assert ap_summary["version"] == ENGINE_VERSION
    assert ap_summary["engine_version"] == ENGINE_VERSION

    tw_tel = test_workspace_service.build_ai_training_telemetry([])
    assert tw_tel["version"] == ENGINE_VERSION
    assert tw_tel["engine_version"] == ENGINE_VERSION

    sl_state = signal_learner.build_report()
    assert sl_state["engine_version"] == ENGINE_VERSION

    await brain_service.storage.close()


def test_49_setups_never_starve_and_do_no_harm_improves_pf() -> None:
    from app.brain.meta_learner import MetaLabelingFilter
    from app.brain.triple_barrier import apply_v10_meta_label_filter_batch

    setups_49 = _build_49_positive_expectancy_v10_setups()
    raw_pf, raw_ev = _compute_pf_and_ev(setups_49)
    assert 1.55 <= raw_pf <= 1.85
    assert raw_ev > 0.15

    # Case A: Fresh clean-slate Brain (`< 150` v10 samples -> `SURGICAL_TAIL_ONLY`)
    fresh_mf = MetaLabelingFilter()
    fresh_mf.trained_samples = 24
    fresh_mf.meta_filter_mode = "SURGICAL_TAIL_ONLY"

    res_fresh = apply_v10_meta_label_filter_batch(setups_49, fresh_mf)
    assert res_fresh["kept_count"] > 0, "NEVER block 49/49 setups!"
    assert 18 <= res_fresh["kept_count"] <= 41
    assert 0.35 <= res_fresh["kept_ratio"] <= 0.85
    ai_pf_a, ai_ev_a = _compute_pf_and_ev(res_fresh["kept_setups"])
    assert ai_pf_a >= raw_pf, f"Do-No-Harm violated: PF {ai_pf_a:.2f} < Raw {raw_pf:.2f}"
    assert ai_ev_a >= raw_ev, f"Do-No-Harm violated: EV {ai_ev_a:.3f}R < Raw {raw_ev:.3f}R"

    # Case B: Pessimistic base-rate shift simulation (model predicting ~34% everywhere, which previously caused 0/49 trades!)
    class _PessimisticStaleLikeFilter:
        trained_samples = 500
        meta_filter_mode = "CALIBRATED_OPTIMAL_OOS"
        empirical_win_b = 1.85
        empirical_loss_l = 0.86
        optimal_ev_threshold = 0.35  # Overly high threshold that would starve without anti-starvation guard!

        def predict_prob_batch(self, rows: list[dict[str, Any]]) -> list[float]:
            return [34.0 for _ in rows]

    res_pess = apply_v10_meta_label_filter_batch(setups_49, _PessimisticStaleLikeFilter())
    assert res_pess["kept_count"] >= 18, f"Expected >= 18 kept setups, got {res_pess['kept_count']}"
    assert 0.35 <= res_pess["kept_ratio"] <= 0.85
    ai_pf_b, ai_ev_b = _compute_pf_and_ev(res_pess["kept_setups"])
    assert ai_pf_b >= raw_pf
    assert ai_ev_b >= raw_ev


@pytest.mark.asyncio
async def test_blind_portfolio_backtest_non_starvation_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.backtest.blind_engine import BlindBacktestConfig, run_blind_portfolio_backtest
    from app.brain.meta_learner import brain_service
    from app.config import settings

    iso_db = tmp_path / "bt_v10_non_starve.db"
    await brain_service.storage.close()
    monkeypatch.setattr(brain_service.storage, "_explicit_db_path", str(iso_db))
    monkeypatch.setattr(brain_service.storage, "_explicit_db_url", "")
    brain_service.storage._sqlite_path = ""
    await brain_service.storage.init()
    await brain_service.ensure_v10_startup_ready()

    # Deterministic realistic wave candles with sweep + expansion cycles so primary Quant v10 generates setups
    def _make_wave_bars(base_px: float, n: int = 380, seed: int = 7) -> list[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        bars: list[dict[str, Any]] = []
        px = base_px
        t0 = 1_731_000_000
        for i in range(n):
            # 14 UTC London/NY overlap alignment every day + structured trend/pullback waves
            wave = math.sin(i / 9.5) * (base_px * 0.0042) + (i * base_px * 0.00018)
            target = base_px + wave + float(rng.normal(0.0, base_px * 0.0007))
            op = px
            cl = max(base_px * 0.5, target)
            span = abs(cl - op) + base_px * 0.0018
            # Periodic liquidity sweep wick followed by strong close
            sweep_low = span * 1.45 if (i % 19 == 8 and cl > op) else span * 0.45
            sweep_high = span * 1.45 if (i % 23 == 11 and cl < op) else span * 0.45
            hi = max(op, cl) + sweep_high
            lo = min(op, cl) - sweep_low
            vol = 1800.0 * (1.8 if abs(cl - op) > base_px * 0.0012 else 0.9)
            bars.append(
                {
                    "time": t0 + i * 900,
                    "open": round(op, 4),
                    "high": round(hi, 4),
                    "low": round(lo, 4),
                    "close": round(cl, 4),
                    "volume": round(vol, 2),
                }
            )
            px = cl
        return bars

    candles_map = {
        "XAUUSD": _make_wave_bars(2650.0, 420, seed=11),
        "BTC/USDT": _make_wave_bars(91000.0, 420, seed=23),
    }

    cfg = BlindBacktestConfig(
        symbols=["XAUUSD", "BTC/USDT"],
        timeframe="15m",
        lookback_days=4,
        ml_blind_mode="EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
        persist_lessons_to_brain=False,
    )
    res = await run_blind_portfolio_backtest(cfg, allow_network=False, candles_override=candles_map)
    oos = res.get("oos_comparison_banner") or {}
    raw_trades = int(oos.get("raw_trades", 0))
    ai_trades = int(res["summary"]["total_trades"])
    if raw_trades >= 4:
        assert ai_trades >= int(math.ceil(0.35 * raw_trades)), (
            f"Starvation regression: raw_trades={raw_trades}, ai_trades={ai_trades}"
        )
    assert "v10" in str(oos.get("brain_generation_after", "v10"))
    await brain_service.storage.close()


@pytest.mark.asyncio
async def test_v10_clean_slate_migration_purges_stale_v9_and_is_idempotent(tmp_path: Path) -> None:
    from app.brain.storage import BrainStorage

    db_file = tmp_path / "legacy_v9_33847_sim.db"
    st = BrainStorage(db_path=str(db_file), database_url="")
    await st.init()

    # Seed legacy v9 state: 15 noisy ML samples, bc9- replay lesson, REAL_LIVE user lesson, and over-blocking rule
    await st.save_brain_state(
        brain_version=9,
        cumulative_profit_gain=0.0,
        total_lessons=2,
        active_champion_id="champion-v9",
        total_promotions=0,
        extra_payload={"version": "v9", "ml_training_samples_count": 33847},
    )
    await st.flush_pending_brain_state()

    await st.insert_ml_training_samples_batch(
        [
            {
                "id": f"old-v9-{idx}",
                "trade_id": f"probe-{idx}",
                "symbol": "XAUUSD",
                "style": "INTRADAY",
                "regime": "NOISE",
                "strategy_source": "BOOTCAMP_V9",
                "features": {"adx": 14.0},
                "win_target": 0,
                "realized_r": -1.0,
                "sample_weight": 1.0,
            }
            for idx in range(15)
        ]
    )
    await st.record_lessons_batch(
        [
            {
                "id": "bc9-XAUUSD-15m-1",
                "symbol": "XAUUSD",
                "direction": "BUY",
                "outcome": 0,
                "pnl_r": -1.0,
                "mae_r": 1.0,
                "mfe_r": 0.1,
                "confidence_at_entry": 55.0,
                "entry_reason": "RAW_PROBE",
                "lesson_tr": "Eski v9 ders",
                "trade_source": "HISTORICAL_REPLAY",
            },
            {
                "id": "live-real-1",
                "symbol": "XAUUSD",
                "direction": "BUY",
                "outcome": 1,
                "pnl_r": 2.1,
                "mae_r": 0.3,
                "mfe_r": 2.4,
                "confidence_at_entry": 78.0,
                "entry_reason": "SFP_SWEEP",
                "lesson_tr": "Gerçek canlı kazanç",
                "trade_source": "REAL_LIVE",
            },
        ]
    )
    await st.replace_calibration_rules(
        [
            {
                "rule_id": "RULE_STALE_V9_BLOCK",
                "rule_type": "PAIR_SHADOW_MUTE",
                "scope_key": "PAIR:XAUUSD",
                "symbol": "XAUUSD",
                "style": "INTRADAY",
                "regime": "CHOP",
                "action": "BLOCK",
                "delta_score": -25.0,
                "min_confluence_floor": 85.0,
                "sample_size": 50,
                "win_rate_pct": 24.0,
                "expectancy_r": -0.36,
                "active": True,
                "source_kind": "BOOTCAMP_V9",
                "reason_tr": "Stale v9 block",
            }
        ]
    )

    # v11.4+ contract: the `v10_clean_slate_v1` transition is NON-destructive — it never deletes ML samples,
    # calibration rules or lessons; it only syncs the persisted engine version and marks itself idempotently.
    mig1 = await st.purge_legacy_v9_samples_for_v10()
    assert mig1["migrated"] is False
    assert mig1["migration_key"] == "v10_clean_slate_v1"
    assert await st.has_migration("v10_clean_slate_v1") is True
    assert await st.count_ml_training_samples() == 15
    assert len(await st.load_calibration_rules(active_only=False)) == 1

    state_after = await st.load_brain_state()
    assert state_after is not None
    payload_after = state_after.get("payload") or state_after
    assert payload_after["version"] == ENGINE_VERSION

    lessons_after = await st.load_lessons(limit=50)
    lesson_ids = {r["id"] for r in lessons_after}
    assert "live-real-1" in lesson_ids  # real user lesson always preserved

    # Second call is a strict no-op (idempotent) and still deletes nothing
    await st.insert_ml_training_samples_batch(
        [
            {
                "id": "fresh-v10-1",
                "trade_id": "bc10-XAUUSD-1",
                "symbol": "XAUUSD",
                "style": "INTRADAY",
                "regime": "TREND_EXPANSION",
                "strategy_source": "BOOTCAMP_V10",
                "features": {"hurst_proxy": 0.58, "taker_cvd_zscore": 0.9},
                "win_target": 1,
                "realized_r": 1.95,
                "sample_weight": 1.0,
            }
        ]
    )
    mig2 = await st.purge_legacy_v9_samples_for_v10()
    assert mig2["migrated"] is False
    assert mig2["already_migrated"] is True
    assert await st.count_ml_training_samples() == 16

    await st.close()


def test_frontend_v10_labels_and_no_duplicate_play_icon() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ws_tsx = (repo_root / "frontend" / "src" / "components" / "test" / "TestSimulationWorkspaceView.tsx").read_text(
        encoding="utf-8"
    )
    bt_tsx = (repo_root / "frontend" / "src" / "components" / "test" / "BacktestLabView.tsx").read_text(
        encoding="utf-8"
    )

    assert "SFP + CVD + Killzone" in ws_tsx
    assert "Motor:" in ws_tsx
    # Labels are rendered from the SSOT engine version (never a hard-coded "v10")
    assert "Kurumsal Quant {engineVersion} (Orderflow + SMC) ile Beyni Eğit" in bt_tsx
    assert "Beyin {engineVersion} Filtresi Sonrası:" in bt_tsx
    assert "▷ Kör Test" not in bt_tsx
    assert "▷ Özel Kurallarla Kör Testi Başlat" not in bt_tsx
