"""
Targeted `< 15s` suite for `v12.0` — single NFI-X8 + MultiMa signal core (`nfi_freqcore_v12`):
1. `ENGINE_VERSION == "v12.0"` SSOT across backend & frontend.
2. Anti-Pump / Anti-Dump / counter-trend proofs (0 BUY at parabolic tops, 0 SELL at crashed bottoms,
   0 trades against the 1h/4h trend guards).
3. Transition-only emission (fires once on `False -> True`, 6-bar cooldown) and zero repaint
   (prefix-invariant arrays; the forming bar never produces a signal).
4. `/api/signals/history?timeframe=1m` projects authoritative `15m` signals (no `1m` generation).
5. Blind backtest + `LiveThreeModeArenaEngine` both run on `nfi_freqcore_v12` with protections wired.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from app.core.version import ENGINE_VERSION
from app.quant.nfi_freqcore_v12 import (
    NFI_TAG_NAMES,
    NfiProtectionBook,
    compute_nfi_from_candles,
    resample_closed_candles,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"
TF15 = 900


def _trend_with_dips(n: int = 900, base: float = 100.0, sign: float = 1.0, tf: int = TF15, seed: int = 3, end_ts: int = 1_764_000_000, scale: float = 1.0) -> list[dict[str, Any]]:
    """Deterministic trend + periodic pullbacks (real, non-synthetic OHLCV). `scale` widens volatility."""
    rng = np.random.default_rng(seed)
    t0 = (end_ts // tf) * tf - n * tf
    px = base
    rows: list[dict[str, Any]] = []
    for i in range(n):
        ph = i % 30
        drift = (0.0016 if ph < 22 else -0.0028) * sign * scale
        nxt = px * (1 + drift + rng.normal(0, 0.0012 * scale))
        hi = max(px, nxt) * (1 + abs(rng.normal(0, 0.0008 * scale)))
        lo = min(px, nxt) * (1 - abs(rng.normal(0, 0.0008 * scale)))
        vol = 1000 * (1.6 if ph in (22, 29, 0) else 1.0) * (1 + abs(rng.normal(0, 0.2)))
        rows.append({"time": t0 + i * tf, "open": px, "high": hi, "low": lo, "close": nxt, "volume": vol, "synthetic": False})
        px = nxt
    return rows


def _append_parabola(rows: list[dict[str, Any]], bars: int, step: float, tf: int = TF15) -> list[dict[str, Any]]:
    out = list(rows)
    px = float(out[-1]["close"])
    t = int(out[-1]["time"])
    for k in range(bars):
        nxt = px * (1 + step)
        out.append(
            {"time": t + (k + 1) * tf, "open": px, "high": max(px, nxt) * 1.0006, "low": min(px, nxt) * 0.9994,
             "close": nxt, "volume": 2600.0, "synthetic": False}
        )
        px = nxt
    return out


def test_ssot_v12_0() -> None:
    assert ENGINE_VERSION == "v12.0"
    fe_ver = (FRONTEND_DIR / "src" / "lib" / "version.ts").read_text(encoding="utf-8")
    assert 'FALLBACK_ENGINE_VERSION = "v12.0"' in fe_ver


def test_anti_pump_anti_dump_and_counter_trend_proof() -> None:
    up = _trend_with_dips(sign=1.0)
    dn = _trend_with_dips(sign=-1.0, seed=5)
    a_up = compute_nfi_from_candles(up, timeframe="15m")
    a_dn = compute_nfi_from_candles(dn, timeframe="15m")

    # Real signals exist in both regimes, and never against the 1h/4h trend
    assert int(np.sum(a_up["nfi_signal_dir"] == 1)) >= 3
    assert int(np.sum(a_dn["nfi_signal_dir"] == -1)) >= 3
    assert int(np.sum(a_up["nfi_signal_dir"] == -1)) == 0
    assert int(np.sum(a_dn["nfi_signal_dir"] == 1)) == 0

    # Invariant on every emitted BUY / SELL: guards were clean on that bar
    for arr in (a_up, a_dn):
        for t in np.nonzero(arr["nfi_signal_dir"])[0]:
            d = int(arr["nfi_signal_dir"][t])
            if d == 1:
                assert float(arr["nfi_rsi14"][t]) <= 65.0
                assert not bool(arr["nfi_pump_veto"][t])
                assert float(arr["nfi_h1_close"][t]) > float(arr["nfi_h1_ema200"][t])
            else:
                assert float(arr["nfi_rsi14"][t]) >= 35.0
                assert not bool(arr["nfi_dump_veto"][t])
                assert float(arr["nfi_h1_close"][t]) < float(arr["nfi_h1_ema200"][t])

    # Parabolic pump (+3 ATR, RSI14 > 68) at the end of an uptrend -> 0 BUY on the pump bars
    pumped = _append_parabola(up, bars=14, step=0.006)
    a_p = compute_nfi_from_candles(pumped, timeframe="15m")
    pump_zone = slice(len(up), len(pumped))
    assert float(np.max(a_p["nfi_rsi14"][pump_zone])) > 68.0
    assert int(np.sum(a_p["nfi_signal_dir"][pump_zone] == 1)) == 0

    # Crash (RSI14 < 32) at the end of a downtrend -> 0 SELL on the crash bars
    crashed = _append_parabola(dn, bars=14, step=-0.006)
    a_c = compute_nfi_from_candles(crashed, timeframe="15m")
    crash_zone = slice(len(dn), len(crashed))
    assert float(np.min(a_c["nfi_rsi14"][crash_zone])) < 32.0
    assert int(np.sum(a_c["nfi_signal_dir"][crash_zone] == -1)) == 0


def test_transition_only_cooldown_and_zero_repaint() -> None:
    rows = _trend_with_dips(base=60000.0, sign=1.0, seed=11, scale=2.5)  # realistic BTC 15m ATR vs taker fees
    a = compute_nfi_from_candles(rows, timeframe="15m")
    sig_idx = [int(t) for t in np.nonzero(a["nfi_signal_tag"])[0]]
    assert len(sig_idx) >= 3
    cond_key = {1: "nfi_cond_l1", 2: "nfi_cond_l2", -1: "nfi_cond_s1", -2: "nfi_cond_s2"}
    for t in sig_idx:
        tag = int(a["nfi_signal_tag"][t])
        assert bool(a[cond_key[tag]][t]) and not bool(a[cond_key[tag]][t - 1]), NFI_TAG_NAMES[tag]
    assert all((b - a_) >= 6 for a_, b in zip(sig_idx, sig_idx[1:]))  # CooldownPeriod: no arrow spam

    # Zero repaint: every array value at bar t is identical when computed on candles[:t+1]
    for cut in (420, 610, 777):
        part = compute_nfi_from_candles(rows[: cut + 1], timeframe="15m")
        for key in ("nfi_signal_tag", "nfi_score", "nfi_sl_dist", "nfi_rsi4", "nfi_h1_ema200"):
            assert np.allclose(part[key], a[key][: cut + 1], equal_nan=True), (key, cut)

    # Forming (unclosed) bar never fires: the ledger evaluator only sees closed candles
    from app.market.instruments import get_instrument
    from app.market.signal_ledger import evaluate_causal_non_repainting_signals

    spec = get_instrument("BTC/USDT")
    last = rows[-1]
    forming_now = float(last["time"]) + 120.0  # 2 minutes into the last 15m bar
    res = evaluate_causal_non_repainting_signals(rows, spec, timeframe="15m", mode="PRO", now_utc=forming_now)
    assert res["signal_engine"] == "NFI_FREQCORE_V12"
    assert all(int(s["bar_ts"]) < int(last["time"]) for s in res["signals"])
    assert all(s.get("nfi_tag") in NFI_TAG_NAMES.values() for s in res["signals"])
    assert len(res["signals"]) >= 1


def test_micro_resample_drops_partial_buckets() -> None:
    five = _trend_with_dips(n=61, tf=300, seed=2)
    out = resample_closed_candles(five, 300, 900)
    assert all(int(c["time"]) % 900 == 0 for c in out)
    assert len(out) <= 61 // 3


@pytest.mark.asyncio
async def test_signals_history_1m_projects_15m(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from app.main import app
    import app.market.signal_ledger as sl

    rows15 = _trend_with_dips(base=60000.0, sign=1.0, seed=7, end_ts=1_700_000_000, scale=2.5)
    requested: list[str] = []

    async def fake_history(symbol: str, timeframe: str = "15m", range_key: str = "1H", allow_network: bool = True, include_warmup_bars: int = 45) -> dict[str, Any]:
        if timeframe == "4h":
            # Supertrend trend filter's history: unavailable here, so the filter keeps every signal
            raise RuntimeError("no 4h history in this test")
        requested.append(timeframe)
        return {
            "effective_timeframe": timeframe,
            "window_start_ts": int(rows15[0]["time"]),
            "resolution_note_tr": None,
            "candles": rows15,
            "_all_with_warmup": rows15,
        }

    monkeypatch.setattr(sl, "load_deep_chart_history", fake_history)
    monkeypatch.setattr(sl, "_ledger_tmp_fallback_path", tmp_path / "ledger_v12.db")
    monkeypatch.setattr(sl, "_ledger_ready_path", None)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r = await client.get("/api/signals/history", params={"symbol": "BTC/USDT", "timeframe": "1m", "range": "1H", "mode": "PRO"})
    assert r.status_code == 200
    body = r.json()
    assert requested == ["15m"]  # never generated on 1m bars
    assert body["signal_engine"] == "NFI_FREQCORE_V12"
    assert body["signal_source_timeframe"] == "15m"
    assert body["projected_to_timeframe"] == "1m"
    assert len(body["signals"]) >= 1
    for s in body["signals"]:
        assert s["badge_tr"] == "🛡️ NFI-15dk Onaylı Sinyal"
        assert s["projected_from_timeframe"] == "15m"
        assert int(s["bar_ts"]) == int(s["source_bar_ts"]) + 900 - 60
        assert ("NFI-X8" in s["combo_label_tr"]) or ("MULTIMA" in s["combo_label_tr"])

    # The one-time `v12_nfi_clean_cutover` marker is recorded in the ledger DB
    import aiosqlite

    async with aiosqlite.connect(str(tmp_path / "ledger_v12.db")) as conn:
        cur = await conn.execute("SELECT key FROM ohlcv_cache_migrations WHERE key = 'v12_nfi_clean_cutover'")
        assert await cur.fetchone() is not None


def test_protection_book_stoploss_guard_and_low_profit() -> None:
    book = NfiProtectionBook()
    t0 = 1_760_000_000.0
    ok, _ = book.check_entry("SOL/USDT", t0, TF15, tag="NFI_L1_DIP_RECLAIM", score=80)
    assert ok
    book.record_entry("SOL/USDT", t0)
    assert book.check_entry("SOL/USDT", t0 + 3 * TF15, TF15)[1] == "COOLDOWN_PERIOD"
    book.record_exit("SOL/USDT", t0 + 4 * TF15, TF15, realized_r=-1.0, is_stoploss=True)
    book.record_exit("SOL/USDT", t0 + 20 * TF15, TF15, realized_r=-1.0, is_stoploss=True)
    assert book.check_entry("SOL/USDT", t0 + 30 * TF15, TF15)[1] == "STOPLOSS_GUARD"
    assert book.check_entry("SOL/USDT", t0 + 20 * TF15 + 49 * TF15, TF15)[0] is True
    assert book.snapshot()["stoploss_guard"]["activations"] == 1

    for k in range(6):
        book.record_exit("ETH/USDT", t0 + k * 100 * TF15, TF15, realized_r=-0.5 if k % 2 else 0.2, is_stoploss=False)
    assert book.check_entry("ETH/USDT", t0 + 900 * TF15, TF15)[1] == "LOW_PROFIT_PAIR"

    book.update_daily_drawdown(4.0)
    assert book.check_entry("XRP/USDT", t0, TF15, tag="MULTIMA_L2_TREND_ALIGN", score=90)[1] == "MAX_DRAWDOWN_SNIPER_ONLY"
    assert book.check_entry("XRP/USDT", t0, TF15, tag="NFI_L1_DIP_RECLAIM", score=82)[0] is True


def test_blind_backtest_runs_on_nfi_core() -> None:
    from app.backtest.blind_engine import BlindBacktestConfig, run_blind_backtest_pair
    from app.market.instruments import get_instrument

    spec = get_instrument("BTC/USDT")
    rows = _trend_with_dips(n=900, base=60000.0, sign=1.0, seed=3)
    cfg = BlindBacktestConfig(
        selected_symbol="BTC/USDT",
        timeframe="15m",
        cost_profile="ZERO_COST",
        sessions_enabled=["ASIA", "LONDON", "NEW_YORK", "WEEKEND_CRYPTO"],
        block_dead_hours=False,
        enable_pair_circuit_breaker=False,
    )
    res = run_blind_backtest_pair(rows, spec, cfg, blind_start_idx=300)
    assert res["signal_engine"] == "NFI_FREQCORE_V12"
    prot = res["nfi_protections"]
    assert prot["stoploss_guard"]["trades"] == 2 and prot["cooldown_bars"] == 6
    trades = res["trades"]
    assert len(trades) >= 2
    assert all(t["engine"] in NFI_TAG_NAMES.values() for t in trades)
    assert all(t["direction"] == "BUY" for t in trades)  # uptrend -> never counter-trend SELL
    gp = sum(t["pnl_r"] for t in trades if t["pnl_r"] > 0)
    gl = -sum(t["pnl_r"] for t in trades if t["pnl_r"] < 0)
    assert gp > 0 and (gl == 0 or gp / gl > 1.0)


@pytest.mark.asyncio
async def test_arena_backfill_runs_on_nfi_core(tmp_path: Path) -> None:
    from app.brain.continuous_brain import ModeRegimeBandit
    from app.notifications.mobile_push import MobilePushService
    from app.simulation.live_arena_3mode import LiveThreeModeArenaEngine

    db_file = tmp_path / "arena_v12.db"
    arena = LiveThreeModeArenaEngine(
        db_path=str(db_file), bandit=ModeRegimeBandit(), push_svc=MobilePushService(db_path=str(db_file))
    )
    await arena.ensure_initialized()
    rows = _trend_with_dips(n=700, base=150.0, sign=1.0, seed=3, end_ts=1_764_000_000)
    res = await arena.run_fast_24h_backfill(
        symbols_override=["SOL/USDT"],
        candles_override={"SOL/USDT": {"15m": rows}},
        allow_network=False,
        hours=24 * 5,
        ignore_schedule_for_test=True,
    )
    assert res["ok"] is True and res["version"] == "v12.0"
    st = res["state"]
    assert st["signal_engine"] == "NFI_FREQCORE_V12"
    assert "stoploss_guard" in st["nfi_protections"]
    touched = list(st["open_positions"]) + list(st["recent_closed_trades"])
    assert len(touched) >= 1
    assert all(p.get("direction") == "BUY" for p in touched)
    tags = {p.get("nfi_tag") for p in st["open_positions"]}
    assert tags <= set(NFI_TAG_NAMES.values())
    assert res["trades_by_mode"]["ACTIVE"] >= res["trades_by_mode"]["BALANCED"] >= res["trades_by_mode"]["SNIPER"]


def test_q9_array_cache_key_distinguishes_series_with_same_ends() -> None:
    """Same symbol/tf/length/first+last time/last close but different bars in between -> different keys."""
    import numpy as np

    from app.quant.alpha_v9 import _q9_cache_key

    t = np.arange(0, 400 * 900, 900, dtype=np.int64)
    c1 = np.linspace(100.0, 110.0, 400)
    c2 = c1.copy()
    c2[200] += 3.0  # only an interior bar differs
    h = c1 + 0.5
    k1 = _q9_cache_key("BTC/USDT", 900, t, c1, 0.1, float("nan"), float("nan"), None, (c1, h, c1 - 0.5, h, None, None))
    k2 = _q9_cache_key("BTC/USDT", 900, t, c2, 0.1, float("nan"), float("nan"), None, (c2, h, c1 - 0.5, h, None, None))
    k1b = _q9_cache_key("BTC/USDT", 900, t, c1.copy(), 0.1, float("nan"), float("nan"), None, (c1, h, c1 - 0.5, h, None, None))
    assert k1 != k2
    assert k1 == k1b


@pytest.mark.asyncio
async def test_history_scorecard_counts_only_signals_kept_by_the_trend_filter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from app.main import app
    import app.market.signal_ledger as sl

    rows15 = _trend_with_dips(base=60000.0, sign=1.0, seed=7, end_ts=1_700_000_000, scale=2.5)

    async def fake_history(symbol: str, timeframe: str = "15m", range_key: str = "1H", allow_network: bool = True, include_warmup_bars: int = 45) -> dict[str, Any]:
        return {"effective_timeframe": timeframe, "window_start_ts": int(rows15[0]["time"]), "resolution_note_tr": None,
                "candles": rows15, "_all_with_warmup": rows15}

    async def hide_all(spec: Any, signals: list[dict[str, Any]], tf: str) -> dict[str, Any]:
        return {"engine": "SUPERTREND_4H", "applied": True, "hidden": len(signals), "kept": []}

    monkeypatch.setattr(sl, "load_deep_chart_history", fake_history)
    monkeypatch.setattr(sl, "_supertrend_trend_filter", hide_all)
    monkeypatch.setattr(sl, "_ledger_tmp_fallback_path", tmp_path / "ledger_tf.db")
    monkeypatch.setattr(sl, "_ledger_ready_path", None)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r = await client.get("/api/signals/history", params={"symbol": "BTC/USDT", "timeframe": "15m", "range": "1H", "mode": "PRO"})
    body = r.json()
    assert r.status_code == 200
    assert body["signals"] == [] and body["scorecard"]["total"] == 0
    assert body["trend_filter"]["applied"] is True and body["trend_filter"]["hidden"] >= 1
