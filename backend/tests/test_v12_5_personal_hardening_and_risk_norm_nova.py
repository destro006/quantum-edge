"""
Quantum Edge V12.5 Verification Suite:
  1. Workstream 1: `/api/personal` `strategy_params` passthrough vs NOVA IP redaction + `HalfTrend`/`Vortex` zero-leak scrub.
  2. Workstream 2: Pure `NOVA` migration & clean `$100.00` baseline reset (preserving AI brain memory),
     Equal-Dollar-Risk (`1R = $1.00`) sizing across `EURUSD`, `XAUUSD`, `BTC/USDT`,
     Hard OOS quality floor (rejecting `45.9%` / unverified `rest` cells, `AGAINST` urgency>=75 news, `1m/5m` chop, >18% fee trap),
     and pre-TP1 runner choke protection.
  3. Workstream 2.4: `XAUUSD` `10m/15m/30m` `one_open_per_side = True` + 2-bar post-SL cooldown + `[0.8, 2.2] * own_tf_atr14`
     causal stop clamp (`lookahead = 0`), with zero regression on `XAUUSD` `1m/5m` and locked Crypto `30m/1h` winners.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from app.auth.redaction import _INDICATOR_RE, redact
from app.brain.storage import BrainStorage
from app.nova import NOVA_ENGINE_VERSION
from app.nova.engine import evaluate_nova_series_sync, load_nova_registry
from app.nova.evolution_v10 import LOCKED_CELLS
from app.nova.gold_engine import GOLD_PRO_ENGINE, evaluate_v6_sync
from app.quant import engine_lab as E
from app.simulation import test_workspace as tw
from app.simulation.test_workspace import (
    TestSimulationWorkspaceService,
    compute_risk_normalized_nova_sizing,
    default_test_workspace_config,
    passes_nova_oos_quality_floor,
)


def _synth_gold_bars(n: int, step_sec: int, start_px: float = 3020.0, seed: int = 17) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    t0 = 1_790_000_000 - (1_790_000_000 % 86400) + 3 * 86400  # Monday 00:00 UTC
    px = start_px
    bars: list[dict[str, Any]] = []
    for k in range(n):
        wave = 0.0011 * math.sin(k / 19.0) + 0.0005 * math.cos(k / 43.0)
        o = px
        c = o * (1.0 + wave + float(rng.normal(0.0, 0.0016)))
        h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.0011))))
        lo = min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.0011))))
        bars.append(
            {
                "time": t0 + k * step_sec,
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(lo, 2),
                "close": round(c, 2),
                "volume": 0.0,
            }
        )
        px = c
    return bars


# ---------------------------------------------------------------------------
# 1. WORKSTREAM 1 — REDACTION PASSTHROUGH & ZERO `HalfTrend` / `Vortex` LEAKS
# ---------------------------------------------------------------------------
def test_redaction_preserves_personal_strategy_params_and_scrubs_halftrend_vortex() -> None:
    personal_state_payload = {
        "config": {
            "enabled_pairs": ["BTC/USDT", "ETH/USDT", "XAUUSD"],
            "indicators_config": [{"id": "ema-20", "type": "EMA", "enabled": True, "params": {"period": 20}}],
            "buy_sell_settings": {"preset": "BALANCED", "sl_atr_mult": 1.35},
            "strategy_params": {
                "min_rr": 1.65,
                "sl_atr_mult": 1.35,
                "tp1_rr_mult": 1.65,
                "tp2_rr_mult": 2.75,
                "sensitivity": "BALANCED",
                "max_fee_erosion_pct": 15,
            },
        },
        "internal_nova_slot": {
            "engine": "V12_CRYPTO",
            "strategy_params": {"secret_sl_mult": 1.9, "secret_rsi_gate": 24},
            "specialists": [{"family": "HALFTREND"}, {"family": "VORTEX"}],
        },
    }
    red_personal = redact(personal_state_payload)
    # Member's own /api/personal strategy_params MUST remain intact (never `{}`)
    assert red_personal["config"]["strategy_params"]["min_rr"] == 1.65
    assert red_personal["config"]["strategy_params"]["sl_atr_mult"] == 1.35
    assert red_personal["config"]["strategy_params"]["tp2_rr_mult"] == 2.75
    # Internal engine strategy_params without personal config markers MUST still be redacted to `{}`
    assert red_personal["internal_nova_slot"]["strategy_params"] == {}
    assert red_personal["internal_nova_slot"]["specialists"] == []

    # Legacy `/api/test-workspace/state` closed trades mentioning HalfTrend / Vortex must have 0 leaks
    test_ws_payload = {
        "closed_trades": [
            {
                "id": "tst-legacy-1",
                "symbol": "ETH/USDT",
                "status": "CLOSED",
                "entry_context": {
                    "engine": "HARMAN",
                    "trigger_engine": "HalfTrend",
                    "reason_tr": "HARMAN oyu 2.15: tetikleyen HalfTrend 2h, destek Vortex 4h + EMA 50",
                },
            }
        ],
        "trader_activity_log": [
            {
                "id": "log-1",
                "symbol": "SOL/USDT",
                "kind": "OPEN",
                "message_tr": "◆ SOL/USDT AL açıldı — tetikleyen Vortex 2h, destek HalfTrend 4h",
            }
        ],
    }
    red_ws = redact(test_ws_payload)
    dumped = json.dumps(red_ws, ensure_ascii=False)
    for forbidden in ("HalfTrend", "HALFTREND", "halftrend", "Vortex", "VORTEX", "vortex", "EMA"):
        assert forbidden not in dumped, (forbidden, dumped)
    assert not _INDICATOR_RE.search(dumped)


# ---------------------------------------------------------------------------
# 2. WORKSTREAM 2 — PURE NOVA MIGRATION, $100 BASELINE, 1R=$1.00 SIZING & GATES
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_pure_nova_migration_and_100usd_baseline_preserve_brain_lessons(tmp_path: Path) -> None:
    st = BrainStorage(db_path=str(tmp_path / "brain_v12_5.db"), database_url="")
    await st.init()

    # Seed an AI lesson + a polluted pre-V12.5 NFI_V12 test trade + old NOVA+NFI_V12 config
    await st.record_lesson(
        {
            "id": "lsn-keep-1",
            "symbol": "XAUUSD",
            "direction": "BUY",
            "pnl_r": 1.6,
            "source": "LIVE_FORWARD",
        }
    )
    await st.save_test_workspace_config(
        {
            "starting_balance_usd": 100.0,
            "order_budget_usd": 100.0,
            "autonomous_engine": "NOVA+NFI_V12",
            "nova_mtf_default_v1": True,
        }
    )
    await st.insert_test_workspace_trade(
        {
            "id": "polluted-nfi-1",
            "symbol": "EURUSD",
            "direction": "SELL",
            "status": "CLOSED",
            "entry_price": 1.0850,
            "current_price": 1.0890,
            "exit_price": 1.0890,
            "stop_loss": 1.0890,
            "tp1": 1.0810,
            "tp2": 1.0770,
            "quantity": 0.01,
            "lot_size": 0.01,
            "leverage": 200,
            "notional_size": 1085.0,
            "margin_used": 25.0,
            "realized_pnl": -4.96,
            "unrealized_pnl": 0.0,
            "fee_usd": 0.35,
            "opened_at": "2026-12-27T10:00:00+00:00",
            "closed_at": "2026-12-27T11:00:00+00:00",
            "strategy_source": "AI_TRADER",
        }
    )

    assert default_test_workspace_config()["autonomous_engine"] == "NOVA"
    svc = TestSimulationWorkspaceService(storage=st)
    cfg = await svc.get_config()
    assert cfg["autonomous_engine"] == "NOVA"
    assert cfg["nova_pure_v12_5"] is True
    assert cfg["v12_5_risk_norm_baseline_reset"] is True

    # Polluted pre-V12.5 flat-margin/NFI test trade was cleared so simulation starts clean at $100.00
    trades_after = await st.load_test_workspace_trades(limit=50)
    assert trades_after == []

    # AI Brain learning memory MUST remain 100% untouched
    lessons_after = await st.load_lessons(limit=10)
    assert any(row.get("id") == "lsn-keep-1" for row in lessons_after)

    # Manual UI engine toggle afterwards stays respected (migration is strictly one-time idempotent)
    updated = await svc.update_config({"autonomous_engine": "NOVA+HARMAN"})
    assert updated["autonomous_engine"] == "NOVA+HARMAN"
    svc_reload = TestSimulationWorkspaceService(storage=st)
    assert (await svc_reload.get_config())["autonomous_engine"] == "NOVA+HARMAN"
    await st.close()


def test_equal_dollar_1r_risk_sizing_across_eurusd_xauusd_and_btc() -> None:
    s_fx = compute_risk_normalized_nova_sizing(
        symbol="EURUSD",
        entry_price=1.0850,
        sl_dist=0.0020,  # 20 pips
        equity_usd=100.0,
        risk_pct=1.0,
        stake_usd=20.0,
        used_margin_usd=0.0,
        budget_cap_usd=100.0,
        mt5_margin_leverage=200,
    )
    s_gold = compute_risk_normalized_nova_sizing(
        symbol="XAUUSD",
        entry_price=3025.0,
        sl_dist=11.50,  # $11.50/oz structural stop
        equity_usd=100.0,
        risk_pct=1.0,
        stake_usd=20.0,
        used_margin_usd=0.0,
        budget_cap_usd=100.0,
        mt5_margin_leverage=200,
    )
    s_btc = compute_risk_normalized_nova_sizing(
        symbol="BTC/USDT",
        entry_price=96_000.0,
        sl_dist=1_152.0,  # 1.20% stop
        equity_usd=100.0,
        risk_pct=1.0,
        stake_usd=20.0,
        used_margin_usd=0.0,
        budget_cap_usd=100.0,
        mt5_margin_leverage=200,
    )
    assert s_fx is not None and s_gold is not None and s_btc is not None
    # Every asset class risks $1.00 = 1R on $100 equity!
    assert s_fx["target_risk_usd"] == pytest.approx(1.00, abs=0.01)
    assert s_gold["target_risk_usd"] == pytest.approx(1.00, abs=0.01)
    assert s_btc["target_risk_usd"] == pytest.approx(1.00, abs=0.01)
    assert s_fx["sl_loss_usd"] == pytest.approx(1.00, abs=0.02)
    assert s_gold["sl_loss_usd"] == pytest.approx(1.00, abs=0.02)
    assert s_btc["sl_loss_usd"] == pytest.approx(1.00, abs=0.02)
    # Leverage & margin caps strictly respected
    assert s_btc["effective_leverage"] <= 5.0 and s_btc["notional_usd"] <= 5.0 * 20.0 + 0.01
    assert s_fx["margin_used_usd"] <= 20.0 and s_gold["margin_used_usd"] <= 20.0 and s_btc["margin_used_usd"] <= 20.0


@pytest.mark.asyncio
async def test_nova_entries_hard_oos_floor_vetoes_45pct_chop_counter_news_and_fee_traps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unit-check OOS floor rules directly
    assert passes_nova_oos_quality_floor("1m", 12, 45.9, 0.92) is False
    assert passes_nova_oos_quality_floor("1m", 9, 65.0, 1.40) is False  # 1m/5m need n >= 10
    assert passes_nova_oos_quality_floor("5m", 12, 62.5, 1.32) is True
    assert passes_nova_oos_quality_floor("15m", 8, 58.5, 1.22) is True
    assert passes_nova_oos_quality_floor("1h", 6, 66.7, 1.35) is True
    assert passes_nova_oos_quality_floor("15m", 12, 57.0, 1.40) is False

    st = BrainStorage(db_path=str(tmp_path / "gates.db"), database_url="")
    await st.init()
    svc = TestSimulationWorkspaceService(storage=st)
    cfg = await svc.get_config()
    now = time.time()

    fake_oos_lookup = {
        ("EURUSD", "1m"): {"symbol": "EURUSD", "timeframe": "1m", "resolved_count": 37, "accuracy_pct": 45.9, "profit_factor": 0.88},
        ("SOL/USDT", "1m"): {"symbol": "SOL/USDT", "timeframe": "1m", "resolved_count": 18, "accuracy_pct": 63.0, "profit_factor": 1.35},
        ("GBPUSD", "15m"): {"symbol": "GBPUSD", "timeframe": "15m", "resolved_count": 16, "accuracy_pct": 68.8, "profit_factor": 1.62},
        ("XAUUSD", "5m"): {"symbol": "XAUUSD", "timeframe": "5m", "resolved_count": 48, "accuracy_pct": 72.9, "profit_factor": 1.69},
        ("DOGE/USDT", "15m"): {"symbol": "DOGE/USDT", "timeframe": "15m", "resolved_count": 14, "accuracy_pct": 64.3, "profit_factor": 1.44},
    }

    fake_signals = {
        # 1) 45.9% OOS loser cell -> MUST NOT EVEN BE TAKEN
        ("EURUSD", "1m"): {
            "id": "bad-eur-1m",
            "bar_ts": int(now) - 30,
            "direction": "SELL",
            "entry_price": 1.0850,
            "sl_price": 1.0870,
            "tp1_r": 0.92,
            "tp2_r": 2.20,
            "tp1_part": 0.60,
            "quality_grade": "A",
            "slot_oos_count": 37,
            "slot_oos_accuracy_pct": 45.9,
            "slot_oos_pf": 0.88,
        },
        # 2) 1m cell with RANGE_CHOP and only grade "A" (no A+ multi-specialist confluence) -> BLOCKED
        ("SOL/USDT", "1m"): {
            "id": "chop-sol-1m",
            "bar_ts": int(now) - 30,
            "direction": "BUY",
            "entry_price": 180.0,
            "sl_price": 177.8,
            "tp1_r": 0.95,
            "tp2_r": 2.30,
            "tp1_part": 0.55,
            "quality_grade": "A",
            "is_consensus": False,
            "causal_regime": "RANGE_CHOP",
            "slot_oos_count": 18,
            "slot_oos_accuracy_pct": 63.0,
            "slot_oos_pf": 1.35,
        },
        # 3) Strong 15m cell, but news_alignment == AGAINST with urgency=88 (>=75) -> BLOCKED
        ("GBPUSD", "15m"): {
            "id": "against-gbp-15m",
            "bar_ts": int(now) - 120,
            "direction": "BUY",
            "entry_price": 1.2700,
            "sl_price": 1.2675,
            "tp1_r": 0.95,
            "tp2_r": 2.40,
            "tp1_part": 0.60,
            "quality_grade": "A+",
            "is_consensus": True,
            "slot_oos_count": 16,
            "slot_oos_accuracy_pct": 68.8,
            "slot_oos_pf": 1.62,
        },
        # 4) Ultra-tight micro-stop fee trap on crypto (`sl_dist` tiny + wide spread -> >18% of 1R cost) -> BLOCKED
        ("DOGE/USDT", "15m"): {
            "id": "fee-doge-15m",
            "bar_ts": int(now) - 120,
            "direction": "BUY",
            "entry_price": 0.4000,
            "sl_price": 0.3992,  # 0.2% micro stop
            "tp1_r": 0.95,
            "tp2_r": 2.20,
            "tp1_part": 0.55,
            "quality_grade": "A+",
            "is_consensus": True,
            "slot_oos_count": 14,
            "slot_oos_accuracy_pct": 64.3,
            "slot_oos_pf": 1.44,
        },
        # 5) Clean verified winner (`XAUUSD 5m`, 72.9% WR, PF 1.69, clean news, clean cost) -> OPENS AT 1R = $1.00!
        ("XAUUSD", "5m"): {
            "id": "win-xau-5m",
            "bar_ts": int(now) - 60,
            "direction": "BUY",
            "entry_price": 3020.0,
            "sl_price": 3010.0,
            "tp1_r": 0.95,
            "tp2_r": 2.30,
            "tp1_part": 0.60,
            "quality_grade": "A+",
            "is_consensus": True,
            "slot_oos_count": 48,
            "slot_oos_accuracy_pct": 72.9,
            "slot_oos_pf": 1.69,
        },
    }

    import app.nova.router as nova_router
    import app.simulation.ai_sim_analytics as sim_an

    async def _fake_eval_nova(s: str, t: str = "1h") -> Any:
        return fake_signals.get((s, t))

    monkeypatch.setattr(sim_an, "_collect_fast_oos_lookup", lambda: fake_oos_lookup)
    monkeypatch.setattr(nova_router, "evaluate_latest_nova_for_autotrader", _fake_eval_nova)
    monkeypatch.setattr(tw, "is_symbol_market_open", lambda _s: True)

    async def fake_quote(sym: str) -> Any:
        if sym == "XAUUSD":
            return SimpleNamespace(status="LIVE", price=3020.0, bid=3019.85, ask=3020.15, market_open=True, spread_pips=1.5)
        if sym == "DOGE/USDT":
            return SimpleNamespace(status="LIVE", price=0.4000, bid=0.39988, ask=0.40012, market_open=True, spread_pips=2.4)
        return SimpleNamespace(status="LIVE", price=1.2000, bid=1.1999, ask=1.2001, market_open=True, spread_pips=1.0)

    def fake_news(sym: str, d: str, now_ts: float) -> dict[str, Any]:
        if sym == "GBPUSD":
            return {"block": False, "reasons_tr": [], "record": {"news_alignment": "AGAINST", "news_urgency": 88}}
        return {"block": False, "reasons_tr": [], "record": {"news_alignment": "NEUTRAL", "news_urgency": 20}}

    monkeypatch.setattr(tw, "live_quote", fake_quote)
    monkeypatch.setattr(svc, "_news_risk_for", fake_news)

    ai_open: list[dict[str, Any]] = []
    open_syms: set[str] = set()
    await svc._nova_entries(
        {**cfg, "nova_active_timeframes": ["1m", "5m", "15m"]},
        ["EURUSD", "SOL/USDT", "GBPUSD", "DOGE/USDT", "XAUUSD"],
        open_syms,
        ai_open,
        4,
        0.0,
        100.0,
        20.0,
        now,
    )
    assert [t["symbol"] for t in ai_open] == ["XAUUSD"]
    opened = ai_open[0]
    assert opened["entry_context"]["target_risk_usd"] == pytest.approx(1.00, abs=0.02)
    assert float(opened["initial_risk_usd"]) == pytest.approx(1.01, abs=0.05)

    # Verify pre-TP1 runner protection: at +0.60R (before +0.95R TP1), stop MUST remain at initial SL (not choked < +0.4R)
    init_sl = float(opened["stop_loss"])
    entry_px = float(opened["entry_price"])
    await svc._advance_test_position_mtm(opened, entry_px + 6.0, now + 30)  # +0.60R < TP1 (+0.95R)
    assert opened["tp1_hit"] is False
    assert float(opened["stop_loss"]) == pytest.approx(init_sl, abs=1e-6)

    # Once TP1 (+0.95R -> +$9.80 move) hits, partial profit is banked and stop locks above entry
    await svc._advance_test_position_mtm(opened, entry_px + 9.8, now + 60)
    assert opened["tp1_hit"] is True
    assert float(opened["stop_loss"]) > entry_px
    await st.close()


# ---------------------------------------------------------------------------
# 3. WORKSTREAM 2.4 — XAUUSD 10m/15m/30m ONE_OPEN_PER_SIDE & STOP CLAMP
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tf,step_sec", [("10m", 600), ("15m", 900), ("30m", 1800), ("1m", 60)])
def test_xauusd_intraday_zero_same_side_overlap_and_bounded_10m_15m_stops(tf: str, step_sec: int) -> None:
    bars = _synth_gold_bars(1100, step_sec, start_px=3020.0, seed=29 if tf == "10m" else 31)
    now = bars[-1]["time"] + 10**6
    res = evaluate_nova_series_sync(
        bars, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf=tf, decimals=2, now_ts=now
    )
    sigs = res["signals"]
    assert len(sigs) >= 3

    # 1. Zero overlapping same-side open signals across ALL XAUUSD intraday TFs (1m, 10m, 15m, 30m)
    for side in ("BUY", "SELL"):
        side_sigs = [s for s in sigs if s["direction"] == side]
        open_seen = False
        prev_resolved_ts = -1
        prev_was_sl = False
        for s in side_sigs:
            assert not open_seen, f"XAUUSD {tf} emitted {side} while previous {side} was still OPEN!"
            b_ts = int(s["bar_ts"])
            if prev_resolved_ts > 0:
                assert b_ts >= prev_resolved_ts, f"XAUUSD {tf} {side} overlapped ({b_ts} < {prev_resolved_ts})!"
                if tf in ("10m", "15m") and prev_was_sl:
                    # 2-bar post-SL cooldown: exit bar is `ex_i` (`resolved_ts = t[ex_i] + step_sec`),
                    # cooldown blocks `ex_i + 1` and `ex_i + 2`, so earliest next bar is `ex_i + 3` (`resolved_ts + 2 * step_sec`)
                    assert b_ts >= prev_resolved_ts + 2 * step_sec
            if s["outcome"] == "OPEN" or s.get("resolved_ts") is None:
                open_seen = True
            else:
                prev_resolved_ts = int(s["resolved_ts"])
                prev_was_sl = s["outcome"] == "SL_HIT" or float(s.get("realized_r") or 0.0) < 0.0

    # 2. On XAUUSD 10m & 15m, stop distance is causally clamped to [0.8 * own_tf_atr14, 2.2 * own_tf_atr14]
    if tf in ("10m", "15m"):
        x = E.indicators(bars)
        atr_by_ts = {int(x["t"][idx]): float(x["atr"][idx]) for idx in range(len(bars))}
        for s in sigs:
            own_atr = atr_by_ts[int(s["bar_ts"])]
            sl_dist = abs(float(s["entry_price"]) - float(s["sl_price"]))
            assert 0.78 * own_atr <= sl_dist <= 2.25 * own_atr, (tf, sl_dist, own_atr)
            assert sl_dist < 35.0  # never bloated $40.45+ multi-hour stops

        # 3. Strict Causality (`lookahead == 0`) on XAUUSD 10m & 15m with stop clamp + one_open_per_side
        cut = 880
        upto = int(bars[cut - 2]["time"])
        mutated = [dict(b) for b in bars]
        for b in mutated[cut:]:
            b["close"] = round(b["close"] * 1.03, 2)
            b["high"] = round(max(b["high"] * 1.035, b["close"]), 2)
        res_mut = evaluate_v6_sync(mutated, nova_tf=tf, asset_class="COMMODITIES", decimals=2, now_ts=now)
        keys = ("bar_ts", "direction", "entry_price", "sl_price", "tp1_price", "specialist")
        dec_a = [tuple(s.get(k) for k in keys) for s in sigs if int(s["bar_ts"]) <= upto]
        dec_b = [tuple(s.get(k) for k in keys) for s in res_mut["signals"] if int(s["bar_ts"]) <= upto]
        assert dec_a and dec_a == dec_b


def test_xauusd_5m_gold_pro_and_locked_crypto_winners_untouched() -> None:
    reg = load_nova_registry()
    slot_5m = reg["pair_slots"]["XAUUSD|5m"]
    assert (slot_5m.get("core") or {}).get("engine") == GOLD_PRO_ENGINE
    assert (slot_5m.get("core") or {}).get("gold_pro") is True

    # Locked Crypto & Gold OOS winners remain intact in registry & LOCKED_CELLS
    for must_keep in ("BTC/USDT|1h", "XRP/USDT|15m", "XRP/USDT|1h", "ETH/USDT|10m", "ETH/USDT|1h", "SOL/USDT|1h"):
        assert must_keep in reg["pair_slots"]
        ev = reg["pair_slots"][must_keep].get("evidence") or {}
        oos = ev.get("oos_30pct") or ev.get("oos_15pct") or {}
        assert float(oos.get("profit_factor") or 0.0) >= 1.18, must_keep
    assert "ETH/USDT|10m" in LOCKED_CELLS and "BTC/USDT|1h" in LOCKED_CELLS


def test_ledger_slot_fp_and_active_view_purge_legacy_stacked_xauusd_bubbles(tmp_path: Path) -> None:
    from app.nova.ledger import (
        active_slot_fingerprint,
        slot_fingerprint,
        split_active_slot_rows,
        sync_and_read_nova_ledger_sync,
    )

    reg = load_nova_registry()
    # XAUUSD|5m GoldProEngine fingerprint MUST remain 100% identical (not rotated)
    raw_5m_fp = slot_fingerprint(reg["pair_slots"]["XAUUSD|5m"])
    assert active_slot_fingerprint("XAUUSD", "COMMODITIES", "5m") == raw_5m_fp

    # XAUUSD|10m & 15m & 1m active_slot_fingerprint MUST differ from raw pre-V12.5 V6 slot (due to one_open_per_side / clamp)
    raw_10m_fp = slot_fingerprint(reg["pair_slots"]["XAUUSD|10m"])
    v125_10m_fp = active_slot_fingerprint("XAUUSD", "COMMODITIES", "10m")
    assert v125_10m_fp != raw_10m_fp

    # Simulate persistent qe_nova_signals.db containing old stacked pre-V12.5 rows + orphaned OPEN replay row
    db_file = tmp_path / "qe_nova_signals_legacy.db"
    bars = _synth_gold_bars(900, 600, start_px=3020.0, seed=29)
    old_stacked = [
        {
            "id": "legacy-stack-1",
            "symbol": "XAUUSD",
            "timeframe": "10m",
            "bar_ts": int(bars[100]["time"]),
            "entry_ts": int(bars[101]["time"]),
            "direction": "SELL",
            "entry_price": 3020.0,
            "sl_price": 3060.0,
            "tp1_price": 2980.0,
            "tp2_price": 2940.0,
            "score": 70.0,
            "specialist": "LEGACY",
            "specialist_label_tr": "Legacy",
            "is_consensus": False,
            "tp1_hit": False,
            "outcome": "SL_HIT",
            "outcome_label_tr": "Stop",
            "realized_r": -1.0,
            "exit_reason": "SL",
            "resolved_ts": int(bars[130]["time"]),
            "reason_tr": "Legacy stacked 1",
        },
        {
            "id": "legacy-stack-2",
            "symbol": "XAUUSD",
            "timeframe": "10m",
            "bar_ts": int(bars[108]["time"]),
            "entry_ts": int(bars[109]["time"]),
            "direction": "SELL",
            "entry_price": 3025.0,
            "sl_price": 3065.0,
            "tp1_price": 2985.0,
            "tp2_price": 2945.0,
            "score": 70.0,
            "specialist": "LEGACY",
            "specialist_label_tr": "Legacy",
            "is_consensus": False,
            "tp1_hit": False,
            "outcome": "SL_HIT",
            "outcome_label_tr": "Stop",
            "realized_r": -1.0,
            "exit_reason": "SL",
            "resolved_ts": int(bars[130]["time"]),
            "reason_tr": "Legacy stacked 2",
        },
    ]
    sync_and_read_nova_ledger_sync(
        "XAUUSD",
        "10m",
        old_stacked,
        registered_forward_ts=int(bars[90]["time"]),
        closed_bars=bars,
        db_path=db_file,
        slot_fp=raw_10m_fp,
    )

    # Now evaluate under V12.5 active_fp: old stacked pre-V12.5 bubbles MUST NOT overlap on the active chart view!
    v125_res = evaluate_nova_series_sync(
        bars, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf="10m", decimals=2, now_ts=int(bars[-1]["time"]) + 900
    )
    persisted_all = sync_and_read_nova_ledger_sync(
        "XAUUSD",
        "10m",
        v125_res["signals"],
        registered_forward_ts=int(bars[90]["time"]),
        closed_bars=bars,
        db_path=db_file,
        slot_fp=v125_10m_fp,
    )
    # 1) Legacy `is_live_forward=0` stacked replay rows with old `slot_fp` were purged directly in SQLite
    assert not any(str(s.get("id", "")).startswith("legacy-stack") for s in persisted_all)

    # 2) Legacy `is_live_forward=1` stacked live rows with old `slot_fp` stay in learning memory but are superseded on active view
    legacy_live_rows = [
        {**old_stacked[0], "id": "legacy-live-1", "is_live_forward": True, "slot_fp": raw_10m_fp},
        {**old_stacked[1], "id": "legacy-live-2", "is_live_forward": True, "slot_fp": raw_10m_fp},
    ]
    active_view, superseded = split_active_slot_rows(
        list(persisted_all) + legacy_live_rows,
        v125_res["signals"],
        v125_10m_fp,
        enforce_one_open_per_side=True,
    )
    assert superseded >= 2
    assert not any(str(s.get("id", "")).startswith("legacy-live") for s in active_view)
    for side in ("BUY", "SELL"):
        ss = [s for s in active_view if s["direction"] == side]
        prev_res = -1
        for s in ss:
            if prev_res > 0:
                assert int(s["bar_ts"]) >= prev_res
            if s.get("resolved_ts"):
                prev_res = int(s["resolved_ts"])
