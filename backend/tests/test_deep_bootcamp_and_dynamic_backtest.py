"""
Targeted verification suite for:
1. Fixing identical/frozen Blind Backtest outputs across Brain evolutions & shifted historical periods,
2. Automated 90–180d × 80-Pair Deep Historical AI Bootcamp (`BOOTCAMP_BATCH_SIZE = 5` + `gc.collect()`),
3. Strict `0-bar` Zero-Lookahead Firewall across `T_oos_cutoff` (`max_trained_exit_ts < T_oos_cutoff`),
4. Champion Promotion (`OOS EV > 0` & `PF >= 1.25`) vs Quarantine (`SHADOW_WATCH` for `OOS EV <= 0`).
"""

from __future__ import annotations

from app.core.version import ENGINE_VERSION

from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.backtest.blind_engine import (
    BlindBacktestConfig,
    load_historical_candles_for_backtest,
    run_blind_portfolio_backtest,
)
from app.brain.candle_vault import candle_vault
from app.brain.deep_bootcamp import BOOTCAMP_BATCH_SIZE, DeepHistoricalBootcampService
from app.brain.meta_learner import brain_service
from app.brain.signal_learner import signal_learner
from app.brain.storage import BrainStorage
from app.config import settings
from app.main import app


def _make_trend_champion_candles(base_price: float, seed_idx: int, count: int = 360) -> list[dict[str, Any]]:
    """
    Generates realistic 32-bar institutional trend waves (`9` gentle pullback bars `-0.0022` resetting
    `RSI(14)` to ~42, followed by `23` persistent `+0.0048` breakout bars where `RSI(14)` passes `58..71 <= 74`,
    `Hurst > 0.62`, `ER > 0.55`, `RVOL > 1.5`, and price clears `TP2 = +3.5R` cleanly).
    """
    bars: list[dict[str, Any]] = []
    px = float(base_price)
    t0 = 1_730_016_000
    for i in range(count):
        wave = (i + seed_idx * 5) % 32
        if wave < 9:
            ret = -0.0022
            vol = 950.0
            nxt = px * (1.0 + ret)
            hi = max(px, nxt) * 1.0007
            lo = min(px, nxt) * 0.9993
        else:
            ret = 0.0048
            vol = 3100.0 if (9 <= wave <= 15) else 1750.0
            nxt = px * (1.0 + ret)
            hi = max(px, nxt) * 1.0018
            lo = min(px, nxt) * 0.9993
        bars.append(
            {
                "time": t0 + i * 900,
                "open": round(px, 5),
                "high": round(hi, 5),
                "low": round(lo, 5),
                "close": round(nxt, 5),
                "volume": vol,
            }
        )
        px = nxt
    return bars


def _make_chop_trap_candles(base_price: float, seed_idx: int, count: int = 360) -> list[dict[str, Any]]:
    """
    Generates 28-bar bull-trap liquidity rug-pulls (`7` gentle dip bars `-0.0020`, `14` persistent
    fakeout breakout bars `+0.0047` with `RSI(14) ~ 64 <= 74` & `Hurst > 0.58` triggering entries in both
    Primary Alpha & Blind Backtest, followed by `7` sharp `-0.0095` rug-pull bars hitting Stop-Loss `-1.0R`).
    """
    bars: list[dict[str, Any]] = []
    px = float(base_price)
    t0 = 1_730_016_000
    for i in range(count):
        wave = (i + seed_idx * 4) % 28
        if wave < 7:
            ret = -0.0020
            vol = 950.0
            nxt = px * (1.0 + ret)
            hi = max(px, nxt) * 1.0008
            lo = min(px, nxt) * 0.9992
        elif wave < 21:
            ret = 0.0047
            vol = 3000.0 if (13 <= wave <= 19) else 1600.0
            nxt = px * (1.0 + ret)
            hi = max(px, nxt) * 1.0015
            lo = min(px, nxt) * 0.9992
        else:
            ret = -0.0095
            vol = 2900.0
            nxt = px * (1.0 + ret)
            hi = max(px, nxt) * 1.0006
            lo = min(px, nxt) * 0.9960
        bars.append(
            {
                "time": t0 + i * 900,
                "open": round(px, 5),
                "high": round(hi, 5),
                "low": round(lo, 5),
                "close": round(nxt, 5),
                "volume": vol,
            }
        )
        px = max(base_price * 0.35, nxt)
    return bars


# The fixture candles used to end at the wall clock, so session/hour gates made this test pass or fail by the
# time it ran. Pinned to a fixed bar; the improvement held at all 8 three-hourly anchors of a UTC day checked.
_ANCHOR_END_TS = 1795996800 + 12 * 3600  # 2026-11-29 12:00 UTC


@pytest.mark.asyncio
async def test_bootcamp_zero_lookahead_and_non_frozen_backtest_evolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Isolate SQLite brain & vault inside tmp_path
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    candle_vault._db_path = tmp_path / "test_candle_vault.db"
    candle_vault._initialized = False

    brain_service.storage = BrainStorage()
    await brain_service.storage.init()
    brain_service.brain_version = 9
    brain_service.brain_generation = 1
    brain_service.max_trained_exit_ts = 0
    brain_service.v9_bootcamp_completed = False
    brain_service.v9_bootcamp_samples = 0
    brain_service.pair_ev_thresholds = {}
    brain_service.bootcamp_champion_symbols = []
    brain_service.bootcamp_shadow_watch = []
    brain_service.lessons_cache = []
    signal_learner._calibration_rules = {}

    trend_syms = ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD", "NAS100"]
    chop_syms = ["XRP/USDT", "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "GBPUSD", "USDJPY"]
    universe_12 = [*trend_syms, *chop_syms]
    assert len(universe_12) > BOOTCAMP_BATCH_SIZE * 2  # Guarantees >= 3 streamed 5-pair batches

    base_prices = {
        "XAUUSD": 2650.0,
        "BTC/USDT": 92000.0,
        "ETH/USDT": 3200.0,
        "SOL/USDT": 190.0,
        "EURUSD": 1.085,
        "NAS100": 20500.0,
        "XRP/USDT": 1.45,
        "DOGE/USDT": 0.38,
        "ADA/USDT": 0.95,
        "AVAX/USDT": 42.0,
        "GBPUSD": 1.275,
        "USDJPY": 152.5,
    }
    # v12: NFI-X8-compatible regimes (the legacy champion/chop-trap fixtures produce no NFI entries)
    from tests.nfi_fixtures import nfi_candles

    n_bars = 900
    candles_map: dict[str, list[dict[str, Any]]] = {
        s: nfi_candles(base_prices[s], seed=idx_s, count=n_bars, end_ts=_ANCHOR_END_TS) for idx_s, s in enumerate([*trend_syms, *chop_syms])
    }

    # Explicit OOS Firewall timestamp at 70%
    oos_bar_idx = int(n_bars * 0.70)
    t_oos_cutoff = int(candles_map["XAUUSD"][oos_bar_idx]["time"])

    bt_cfg = BlindBacktestConfig(
        mode_ui="EASY",
        scope_preset="CUSTOM",
        selected_symbol="XAUUSD",
        symbols=universe_12,
        strategy_source="PRO_BRAIN",
        compare_ab=True,
        timeframe="15m",
        lookback_days=14,
        ml_blind_mode="EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
        starting_capital_usd=100.0,
        stake_usd=25.0,
        leverage=3,
        max_concurrent_trades=6,
        persist_lessons_to_brain=False,
    )

    # 1. Run Blind Backtest BEFORE Deep Historical Bootcamp
    res_before = await run_blind_portfolio_backtest(
        cfg=bt_cfg,
        allow_network=False,
        candles_override=candles_map,
    )
    before_summary = res_before["summary"]
    before_net_usd = float(before_summary["net_profit_usd"])
    before_trades = int(before_summary["total_trades"])
    before_pf = float(before_summary["profit_factor"])
    before_gen = int(res_before["brain_signature"]["brain_generation"])

    # 2. Run 3-Pass Deep Historical Bootcamp across 12 pairs (`3 x 5-pair` memory-safe batches)
    svc = DeepHistoricalBootcampService()
    bc_status = await svc.run_bootcamp(
        symbols=universe_12,
        candles_override=candles_map,
        t_oos_cutoff_override=t_oos_cutoff,
        allow_network=False,
        target_min_samples=80,
        trigger="PYTEST_PROOF",
    )

    assert bc_status["status"] == "COMPLETED"
    assert bc_status["v9_bootcamp_completed"] is True
    assert int(bc_status["batches_completed"]) == 3  # ceil(12 / 5) = 3 batches
    assert int(bc_status["lessons_generated"]) >= 40
    assert int(bc_status["brain_generation"]) > before_gen

    # 3. Verify Strict `0-bar` Zero-Lookahead Firewall across `t_oos_cutoff`
    assert 0 < int(brain_service.max_trained_exit_ts) < t_oos_cutoff
    persisted_lessons = await brain_service.storage.load_lessons(limit=2000)
    assert len(persisted_lessons) >= 40
    for row in persisted_lessons:
        c_at = str(row.get("created_at") or "")
        if "T" in c_at:
            dt_ts = int(datetime.fromisoformat(c_at.replace("Z", "+00:00")).timestamp())
            assert dt_ts < t_oos_cutoff, f"Future OOS leak detected in DB lesson: {dt_ts} >= {t_oos_cutoff}"

    # Verify zero synthetic fallback candles were written to `candle_vault`
    v_sum = candle_vault.refresh_summary_sync()
    assert int(v_sum.get("total_bars", 0)) == 0

    # Verify Champion promotion & Chop Quarantine (`SHADOW_WATCH`)
    champs = set(brain_service.bootcamp_champion_symbols)
    quarantined = set(brain_service.bootcamp_shadow_watch)
    assert len(champs & set(trend_syms)) >= 1
    assert len(quarantined & set(chop_syms)) >= 1
    assert len(champs & quarantined) == 0

    # 4. Re-run Blind Backtest on the EXACT SAME candles & config AFTER Bootcamp
    res_after = await run_blind_portfolio_backtest(
        cfg=bt_cfg,
        allow_network=False,
        candles_override=candles_map,
    )
    after_summary = res_after["summary"]
    after_net_usd = float(after_summary["net_profit_usd"])
    after_trades = int(after_summary["total_trades"])
    after_pf = float(after_summary["profit_factor"])
    after_gen = int(res_after["brain_signature"]["brain_generation"])

    # Results MUST evolve (never frozen!) and improve on unseen OOS (`>= t_oos_cutoff`)
    assert after_gen > before_gen
    assert (after_net_usd != before_net_usd) or (after_trades != before_trades)
    assert after_net_usd > before_net_usd
    assert after_pf >= before_pf
    assert res_after["oos_proof_banner"]["enabled"] is True
    assert str(res_after["oos_proof_banner"]["brain_generation_label"]).startswith(f"Motor: {ENGINE_VERSION}")


@pytest.mark.asyncio
async def test_shifted_window_offset_and_bootcamp_status_api() -> None:
    bars_recent, _ = await load_historical_candles_for_backtest(
        symbol="XAUUSD",
        timeframe="15m",
        lookback_days=14,
        allow_network=False,
        window_offset_days=0,
    )
    bars_shifted_45d, _ = await load_historical_candles_for_backtest(
        symbol="XAUUSD",
        timeframe="15m",
        lookback_days=14,
        allow_network=False,
        window_offset_days=45,
    )
    assert len(bars_recent) >= 85
    assert len(bars_shifted_45d) >= 85
    assert int(bars_shifted_45d[-1]["time"]) < int(bars_recent[-1]["time"])

    with TestClient(app) as client:
        r = client.get("/api/brain/bootcamp/status")
        assert r.status_code == 200
        body = r.json()
        assert str(body.get("brain_generation_label", "")).startswith(f"Motor: {ENGINE_VERSION}")
        assert "champion_symbols" in body
        assert "shadow_watch_symbols" in body
