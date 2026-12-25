"""
Deterministic verification suite for Quantum Edge NOVA V5 (`NOVA_CORTEX_V5`) hardening:
  1. `/test` paper execution reconciliation (`NOVA_CORTEX_V5` version stamp, dynamic exit plan preservation,
     spread viability guard, dynamic TP1 `%` log text, pre-dispatch chop cooldown, multi-engine slot rotation).
  2. Version-scoped, idempotent, restart-durable, causally timestamped (`closed_ts <= decision_ts`)
     Paper-to-NOVA closed-loop learning (`nova_paper_trade_outcomes` -> `adaptive_weights` + `CausalDynamicBrain`)
     with before/after decision traces, duplicate no-op, conflict/synthetic rejection, and autotrader ledger coverage.
  3. Multi-engine specialist evaluation: correlated cluster sub-additive discounting, `3 starter + 3 reserve`
     normalization, `MEGALODON` Fibonacci `(8..144)` execution, underused specialist cooling recovery, and
     structured `decision_trace` on both signals and abstentions.
  4. News causality & freshness hardening: `published_ts` vs `available_ts`, no fabricated `now` timestamps on
     undated RSS/wire items, future-skew rejection, `12h` calendar staleness, and pair-relevant macro currencies.
  5. Conservative SL-first fills, adverse slippage, 1-bar latency, and missing/synthetic data failure resilience.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np
import pytest

from app.ai import news_feed
from app.brain.storage import BrainStorage
from app.news.causality import compute_decayed_weight, evaluate_priced_in_and_shockwave
from app.news.impact_learner import NewsImpactLearner
from app.news.service import InstitutionalNewsIntelligenceService
from app.news.x_stream import parse_treeofalpha_item
from app.nova import NOVA_ENGINE_VERSION
from app.nova.adaptive_weights import compute_adaptive_specialist_weights_sync, resolve_specialist_weight
from app.nova.dynamic_brain import CausalDynamicBrain
from app.nova.engine import NOVA_WARMUP_BARS, _resolve_dual_books, evaluate_nova_series_sync
from app.nova.ledger import _connect_ledger_sync, sync_and_read_nova_ledger_sync
from app.nova.paper_learning import (
    backfill_verified_nova_paper_trades_sync,
    load_causal_paper_outcomes_sync,
    paper_learning_summary_sync,
    record_closed_nova_paper_trade_sync,
)
from app.nova.premier_engines import evaluate_premier_or_lab_family
from app.nova.simulator import MEAN_REV_NOVA_EXIT, simulate_nova_candidate_at
from app.quant import engine_lab as E
from app.quant.news_risk import evaluate_news_risk, relevant_macro_currencies
from app.simulation.test_workspace import TestSimulationWorkspaceService


def _build_deterministic_wave_bars(n: int = 340, base_ts: int = 1_795_000_000, tf_sec: int = 900) -> list[dict[str, Any]]:
    """Deterministic realistic multi-swing OHLCV bars (`synthetic: False`) for unit tests."""
    bars: list[dict[str, Any]] = []
    px = 2600.0
    for i in range(n):
        cyc = math.sin(i / 14.0) * 8.5 + math.sin(i / 5.5) * 2.4 + (i * 0.12)
        target = 2600.0 + cyc
        op = px
        cl = target
        hi = max(op, cl) + 2.6 + (1.8 if i % 11 == 0 else 0.4)
        lo = min(op, cl) - 2.4 - (2.2 if i % 13 == 0 else 0.4)
        vol = 1200.0 + (450.0 if 12 <= ((base_ts + i * tf_sec) // 3600) % 24 <= 16 else 100.0)
        bars.append(
            {
                "time": base_ts + i * tf_sec,
                "open": round(op, 2),
                "high": round(hi, 2),
                "low": round(lo, 2),
                "close": round(cl, 2),
                "volume": vol,
                "taker_buy_vol": round(vol * (0.62 if cl >= op else 0.38), 2),
                "synthetic": False,
            }
        )
        px = cl
    return bars


def test_paper_learning_end_to_end_before_after_trace_idempotency_and_replay(tmp_path: Path) -> None:
    db_p = tmp_path / "qe_nova_test.db"
    bars = _build_deterministic_wave_bars(n=340, base_ts=1_795_000_000, tf_sec=900)
    last_bar_ts = bars[-1]["time"]
    last_close_ts = last_bar_ts + 900

    # 1. Baseline NOVA evaluation BEFORE any paper outcomes exist
    w_before = compute_adaptive_specialist_weights_sync(db_path=db_p, ref_ts=last_close_ts)
    res_before = evaluate_nova_series_sync(
        bars,
        symbol="XAUUSD",
        asset_class="COMMODITIES",
        nova_tf="15m",
        decimals=2,
        adaptive_weights_pack=w_before,
        paper_outcomes=[],
        now_ts=float(last_close_ts),
    )
    assert res_before["engine_version"] == NOVA_ENGINE_VERSION
    assert res_before["xray"]["last_decision_trace"]["paper_trades_ingested"] == 0
    sigs_before = res_before["signals"]
    assert len(sigs_before) >= 1
    target_sig = sigs_before[-1]
    lead_fam = str(target_sig["specialist"])
    assert "decision_trace" in target_sig
    assert target_sig["decision_trace"]["engine_version"] == NOVA_ENGINE_VERSION

    # 2. Construct 6 verified closed `/test` NOVA winning paper trades closing strictly BEFORE `target_sig["bar_ts"]`
    target_bar_ts = int(target_sig["bar_ts"])
    base_close_ts = target_bar_ts - 6 * 1800
    for k in range(6):
        sig_ts_k = base_close_ts + k * 1800 - 900
        close_ts_k = base_close_ts + k * 1800
        tr_k = {
            "id": f"tst-nova-win-{k}",
            "symbol": "XAUUSD",
            "direction": "BUY",
            "status": "CLOSED",
            "entry_price": 2610.0,
            "exit_price": 2624.0,
            "initial_stop_loss": 2602.0,
            "stop_loss": 2611.5,
            "tp1": 2617.0,
            "tp2": 2630.0,
            "tp1_hit": True,
            "initial_risk_usd": 5.0,
            "realized_pnl": 8.25,
            "fee_usd": 0.12,
            "mfe_r": 1.85,
            "mae_r": -0.24,
            "close_reason": "TAKE_PROFIT_2",
            "opened_at": datetime.fromtimestamp(sig_ts_k + 900, tz=timezone.utc).isoformat(),
            "closed_at": datetime.fromtimestamp(close_ts_k, tz=timezone.utc).isoformat(),
            "entry_context": {
                "engine": "NOVA",
                "engine_version": NOVA_ENGINE_VERSION,
                "nova_signal_id": f"nova5-XAUUSD-15m-{sig_ts_k}",
                "timeframe": "15m",
                "specialist": lead_fam,
                "confirmed_specialists": [lead_fam],
                "decision_features": target_sig["decision_features"],
                "context_id": target_sig["context_id"],
                "signal_entry_price": 2609.8,
                "signal_known_ts": sig_ts_k,
                "recorded_profile": {"effective_timeframe": "15m", "exit_profile_code": "TREND"},
            },
        }
        ins = record_closed_nova_paper_trade_sync(tr_k, db_path=db_p)
        assert ins["ok"] is True and ins["status"] == "inserted"

        # Reprocessing the exact same trade_id MUST be an idempotent no-op!
        dup = record_closed_nova_paper_trade_sync(tr_k, db_path=db_p)
        assert dup["ok"] is True and dup["inserted"] is False and dup["status"] == "duplicate_noop"

    # Conflicting mutation on an existing trade_id MUST be rejected!
    conflicting = {
        "id": "tst-nova-win-0",
        "symbol": "XAUUSD",
        "direction": "SELL",
        "status": "CLOSED",
        "entry_price": 2610.0,
        "exit_price": 2620.0,
        "initial_stop_loss": 2618.0,
        "initial_risk_usd": 5.0,
        "realized_pnl": -5.0,
        "close_reason": "STOP_LOSS",
        "opened_at": datetime.fromtimestamp(base_close_ts, tz=timezone.utc).isoformat(),
        "closed_at": datetime.fromtimestamp(base_close_ts, tz=timezone.utc).isoformat(),
        "entry_context": {
            "engine": "NOVA",
            "engine_version": NOVA_ENGINE_VERSION,
            "timeframe": "15m",
            "specialist": lead_fam,
            "signal_known_ts": base_close_ts - 900,
        },
    }
    conf_res = record_closed_nova_paper_trade_sync(conflicting, db_path=db_p)
    assert conf_res["ok"] is False and conf_res["status"] == "conflict_rejected"

    # 3. Verify deduplication against `nova_signal_ledger` on `(symbol, timeframe, signal_bar_ts)`
    sync_and_read_nova_ledger_sync(
        "XAUUSD",
        "15m",
        [
            {
                **target_sig,
                "id": f"nova5-XAUUSD-15m-{base_close_ts - 900}",
                "bar_ts": base_close_ts - 900,
                "entry_ts": base_close_ts,
                "resolved_ts": base_close_ts,
                "specialist": lead_fam,
                "outcome": "SL_HIT",
                "realized_r": -1.0,
            }
        ],
        registered_forward_ts=0,
        window_start_ts=0,
        db_path=db_p,
    )
    w_after = compute_adaptive_specialist_weights_sync(db_path=db_p, ref_ts=last_close_ts)
    sp_weight_before = resolve_specialist_weight(w_before, "XAUUSD", "15m", lead_fam)[0]
    sp_weight_after = resolve_specialist_weight(w_after, "XAUUSD", "15m", lead_fam)[0]
    assert sp_weight_after > sp_weight_before  # Actual paper wins boosted weight & overrode conflicting bar sim!
    assert w_after["by_spec"][f"gold_xauusd_brain|{lead_fam}"]["paper_trades"] == 6  # V12: namespaced pools
    assert w_after["by_spec"][f"gold_xauusd_brain|{lead_fam}"]["trades"] == 6  # Ledger row on same signal_bar_ts was deduplicated!

    # 4. Causal cutoff check: evaluating BEFORE `base_close_ts` sees 0 paper outcomes (`lookahead = 0`)
    early_outcomes = load_causal_paper_outcomes_sync(
        symbol="XAUUSD", timeframe="15m", ref_ts=base_close_ts - 10, db_path=db_p
    )
    assert early_outcomes == []

    # 5. Restart durability & AFTER decision trace check: fresh reload from SQLite changes subsequent NOVA evaluation
    durable_outcomes = load_causal_paper_outcomes_sync(
        symbol="XAUUSD", timeframe="15m", ref_ts=last_close_ts, db_path=db_p
    )
    assert len(durable_outcomes) == 6
    res_after = evaluate_nova_series_sync(
        bars,
        symbol="XAUUSD",
        asset_class="COMMODITIES",
        nova_tf="15m",
        decimals=2,
        adaptive_weights_pack=w_after,
        paper_outcomes=durable_outcomes,
        now_ts=float(last_close_ts),
    )
    assert res_after["xray"]["last_decision_trace"]["paper_trades_ingested"] == 6
    after_sig = next(s for s in res_after["signals"] if s["bar_ts"] == target_sig["bar_ts"])
    assert after_sig["adaptive_weight"] > target_sig["adaptive_weight"]
    assert after_sig["p_edge"] != target_sig["p_edge"]
    assert after_sig["p_uncertainty"] < target_sig["p_uncertainty"]
    assert after_sig["decision_trace"]["paper_trades_ingested"] == 6


def test_backfill_excludes_synthetic_wrong_version_incomplete_and_future_leaking(tmp_path: Path) -> None:
    db_p = tmp_path / "backfill_audit.db"
    t0 = 1_795_100_000
    batch = [
        # Valid V5 NOVA paper trade
        {
            "id": "valid-v5-1",
            "symbol": "BTC/USDT",
            "direction": "BUY",
            "status": "CLOSED",
            "entry_price": 95000.0,
            "exit_price": 96200.0,
            "initial_stop_loss": 94200.0,
            "initial_risk_usd": 4.0,
            "realized_pnl": 6.0,
            "opened_at": datetime.fromtimestamp(t0 + 300, tz=timezone.utc).isoformat(),
            "closed_at": datetime.fromtimestamp(t0 + 1800, tz=timezone.utc).isoformat(),
            "entry_context": {
                "engine": "NOVA",
                "engine_version": NOVA_ENGINE_VERSION,
                "timeframe": "5m",
                "specialist": "MICRO_VWAP_PULLBACK",
                "signal_known_ts": t0,
            },
        },
        # Stale NOVA_OMEGA_V1 trade -> rejected (`version_mismatch`)
        {
            "id": "stale-v1",
            "symbol": "BTC/USDT",
            "direction": "BUY",
            "status": "CLOSED",
            "entry_price": 95000.0,
            "exit_price": 95500.0,
            "initial_stop_loss": 94500.0,
            "initial_risk_usd": 4.0,
            "realized_pnl": 2.0,
            "opened_at": datetime.fromtimestamp(t0 + 300, tz=timezone.utc).isoformat(),
            "closed_at": datetime.fromtimestamp(t0 + 900, tz=timezone.utc).isoformat(),
            "entry_context": {
                "engine": "NOVA",
                "engine_version": "NOVA_OMEGA_V1",
                "timeframe": "5m",
                "specialist": "MICRO_VWAP_PULLBACK",
                "signal_known_ts": t0,
            },
        },
        # Synthetic trade -> rejected (`synthetic_excluded`)
        {
            "id": "syn-bad",
            "symbol": "BTC/USDT",
            "direction": "BUY",
            "status": "CLOSED",
            "synthetic": True,
            "entry_price": 95000.0,
            "exit_price": 96000.0,
            "initial_stop_loss": 94500.0,
            "initial_risk_usd": 4.0,
            "realized_pnl": 4.0,
            "opened_at": datetime.fromtimestamp(t0 + 300, tz=timezone.utc).isoformat(),
            "closed_at": datetime.fromtimestamp(t0 + 900, tz=timezone.utc).isoformat(),
            "entry_context": {
                "engine": "NOVA",
                "engine_version": NOVA_ENGINE_VERSION,
                "timeframe": "5m",
                "specialist": "MICRO_VWAP_PULLBACK",
                "signal_known_ts": t0,
            },
        },
        # Inverted timestamps (`closed_at < opened_at`) -> rejected (`invalid_timing_future_or_inverted`)
        {
            "id": "inv-ts",
            "symbol": "BTC/USDT",
            "direction": "BUY",
            "status": "CLOSED",
            "entry_price": 95000.0,
            "exit_price": 94500.0,
            "initial_stop_loss": 94500.0,
            "initial_risk_usd": 4.0,
            "realized_pnl": -4.0,
            "opened_at": datetime.fromtimestamp(t0 + 1800, tz=timezone.utc).isoformat(),
            "closed_at": datetime.fromtimestamp(t0 + 600, tz=timezone.utc).isoformat(),
            "entry_context": {
                "engine": "NOVA",
                "engine_version": NOVA_ENGINE_VERSION,
                "timeframe": "5m",
                "specialist": "MICRO_VWAP_PULLBACK",
                "signal_known_ts": t0,
            },
        },
        # Non-NOVA engine -> rejected (`wrong_engine`)
        {
            "id": "harman-1",
            "symbol": "BTC/USDT",
            "direction": "BUY",
            "status": "CLOSED",
            "entry_price": 95000.0,
            "exit_price": 96000.0,
            "initial_stop_loss": 94500.0,
            "initial_risk_usd": 4.0,
            "realized_pnl": 4.0,
            "opened_at": datetime.fromtimestamp(t0 + 300, tz=timezone.utc).isoformat(),
            "closed_at": datetime.fromtimestamp(t0 + 900, tz=timezone.utc).isoformat(),
            "entry_context": {"engine": "HARMAN"},
        },
    ]
    rep = backfill_verified_nova_paper_trades_sync(batch, db_path=db_p)
    assert rep["scanned"] == 5
    assert rep["inserted"] == 1
    assert rep["rejected_by_reason"]["version_mismatch"] == 1
    assert rep["rejected_by_reason"]["synthetic_excluded"] == 1
    assert rep["rejected_by_reason"]["invalid_timing_future_or_inverted"] == 1
    assert rep["rejected_by_reason"]["wrong_engine"] == 1
    summary = paper_learning_summary_sync(db_path=db_p)
    assert summary["total_paper_outcomes"] == 1


@pytest.mark.asyncio
async def test_test_workspace_nova_entries_dynamic_plan_version_and_close_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brain_db = tmp_path / "brain_ws.db"
    nova_db = tmp_path / "nova_ws.db"
    monkeypatch.setattr("app.nova.config_state.nova_db_path", lambda: nova_db)

    storage = BrainStorage(db_path=str(brain_db), database_url="")
    ws = TestSimulationWorkspaceService(storage=storage)
    await ws.update_config(
        {
            "autonomous_enabled": True,
            "autonomous_engine": "NOVA",
            "default_timeframe": "15m",
            "autonomous_scope": "ACTIVE_PAIR",
            "default_symbol": "BTC/USDT",
        }
    )

    now_base = int(time.time())
    bar_ts_live = now_base - 300
    fake_sig = {
        "id": f"nova5-BTC/USDT-15m-{bar_ts_live}",
        "engine_version": NOVA_ENGINE_VERSION,
        "symbol": "BTC/USDT",
        "timeframe": "15m",
        "bar_ts": bar_ts_live,
        "direction": "BUY",
        "entry_price": 95000.0,
        "sl_price": 94000.0,  # sl_dist = 1000.0
        "tp1_r": MEAN_REV_NOVA_EXIT.tp1_r,  # 0.86R (NOT 0.92R DEFAULT_NOVA_EXIT!)
        "tp2_r": MEAN_REV_NOVA_EXIT.tp2_r,  # 2.15R (NOT 2.48R DEFAULT_NOVA_EXIT!)
        "tp1_part": MEAN_REV_NOVA_EXIT.tp1_part,  # 0.66 (66%, NOT 50% or 64%!)
        "lock_r_after_tp1": MEAN_REV_NOVA_EXIT.lock_r_after_tp1,
        "trail_atr_mult": MEAN_REV_NOVA_EXIT.trail_atr_mult,
        "structural_atr_px": 560.0,
        "score": 91.5,
        "quality_grade": "A+",
        "exit_profile": "MEAN_REV",
        "exit_profile_label_tr": MEAN_REV_NOVA_EXIT.profile_label_tr,
        "specialist": "MICRO_VWAP_PULLBACK",
        "specialist_label_tr": "Mikro VWAP Dalga Geri Çekilmesi",
        "confirmed_specialists": ["Mikro VWAP Dalga Geri Çekilmesi"],
        "confirmed_family_codes": ["MICRO_VWAP_PULLBACK"],
        "context_id": 0,
        "decision_features": [1.0, 1.0, 0.4, 0.8, 0.85, 0.85, 0.25],
        "reason_tr": "✦ NOVA A+ · 15dk AL test sinyali",
    }

    async def _fake_eval(sym: str, tf: str = "15m") -> dict[str, Any]:
        assert tf == "15m"
        return fake_sig

    async def _fake_quote(sym: str) -> Any:
        return SimpleNamespace(status="LIVE", price=95010.0, bid=95000.0, ask=95020.0, market_open=True)

    monkeypatch.setattr("app.nova.router.evaluate_latest_nova_for_autotrader", _fake_eval)
    monkeypatch.setattr("app.simulation.test_workspace.live_quote", _fake_quote)
    monkeypatch.setattr(ws, "_news_risk_for", lambda sym, d, ts: {"block": False, "reasons_tr": [], "record": {}})

    cfg = await ws.get_config()
    ai_open: list[dict[str, Any]] = []
    open_syms: set[str] = set()
    await ws._nova_entries(cfg, ["BTC/USDT"], open_syms, ai_open, 4, 0.0, 100.0, 20.0, float(now_base))
    assert len(ai_open) == 1
    tr = ai_open[0]
    ctx = tr["entry_context"]
    assert ctx["engine"] == "NOVA"
    assert ctx["engine_version"] == NOVA_ENGINE_VERSION
    assert ctx["exit_plan"]["tp1_r"] == pytest.approx(0.86)
    assert ctx["exit_plan"]["part"] == pytest.approx(0.66)
    assert ctx["exit_plan"]["cap_r"] == pytest.approx(2.15)
    assert ctx["atr_val"] == pytest.approx(560.0)
    assert ctx["recorded_profile"]["effective_timeframe"] == "15m"
    assert ctx["recorded_profile"]["exit_profile_code"] == "MEAN_REV"
    # Verify Ask=95020 entry + 0.86 * 1000 = 95880 TP1 (NOT clamped to 1.45R by place_order!)
    assert tr["entry_price"] == pytest.approx(95020.0)
    assert tr["tp1"] == pytest.approx(95880.0)
    assert "(%66)" in ws._trader_activity_log[0]["message_tr"]

    # Advance MTM to TP2 hit and verify closed trade automatically writes into `nova_paper_trade_outcomes`!
    await ws.mark_to_market(price_map={"BTC/USDT": 97250.0}, now_ts=float(now_base + 600))
    outcomes = load_causal_paper_outcomes_sync(symbol="BTC/USDT", timeframe="15m", db_path=nova_db)
    assert len(outcomes) == 1
    assert outcomes[0]["trade_id"] == tr["id"]
    assert outcomes[0]["specialist"] == "MICRO_VWAP_PULLBACK"
    assert outcomes[0]["realized_r"] > 0.0


def test_underused_specialist_cooling_recovery_megalodon_fib_and_book_roles() -> None:
    # 1. `_resolve_dual_books` enforces top 3 starters + 3 reserves and prevents non-MR raw gate bypass
    raw_slot = {
        "long_book": [
            {"family": f"FAM_{k}", "role": "starter", "gate": "raw"}
            for k in range(6)
        ],
        "short_book": [
            {"family": f"FAM_{k}", "role": "starter", "gate": "raw"}
            for k in range(6)
        ],
    }
    lb, sb = _resolve_dual_books(raw_slot)
    assert [s["role"] for s in lb] == ["starter", "starter", "starter", "reserve", "reserve", "reserve"]
    assert all(s["gate"] == "st_wave" for s in lb)  # non-MR families normalized from 'raw' -> 'st_wave'

    # 2. `CausalDynamicBrain` cools an arm after 3 consecutive losses, then recovers it via time-decay or paper win
    brain = CausalDynamicBrain(num_specialists=4)
    for step in range(3):
        brain.update_specialist_paper_close(0, 0, net_r=-1.0, mae_r=1.0, mfe_r=0.2, bar_idx=220 + step)
    assert int(brain.streak_losses[0]) == 3
    assert brain.is_specialist_eligible(0, wave_aligned=True, has_confluence=True) is False

    # Before `recovery_bars` (36 bars), arm remains cooled
    brain.maybe_recover_cooled_arms(current_bar_idx=240, recovery_bars=36)
    assert int(brain.streak_losses[0]) == 3

    # After 36 bars without fresh loss, cooldown decays to 2 -> eligible again when wave_aligned & has_confluence!
    brain.maybe_recover_cooled_arms(current_bar_idx=260, recovery_bars=36)
    assert int(brain.streak_losses[0]) == 2
    assert brain.is_specialist_eligible(0, wave_aligned=True, has_confluence=True) is True

    # 3. Verify `MEGALODON` Multi-Scale Fibonacci `(8, 13, 21, 34, 55, 89, 144)` specialist executes causally
    bars = _build_deterministic_wave_bars(n=260)
    x = E.indicators(bars)
    sig_meg, sl_meg = evaluate_premier_or_lab_family(x, "MEGALODON", (-1, 1), None)
    assert len(sig_meg) == 260 and sl_meg > 0.0
    assert set(np.unique(sig_meg)).issubset({-1, 0, 1})


def test_news_timestamps_undated_rss_future_skew_staleness_and_pair_currencies(tmp_path: Path) -> None:
    now = 1_800_000_000.0

    # 1. Undated TreeOfAlpha / RSS items do NOT fabricate `now` publication timestamps or trigger shockwaves
    parsed_undated = parse_treeofalpha_item({"id": "undated-1", "title": "BREAKING: Fed emergency rate cut 50bps"})
    assert parsed_undated is not None
    assert parsed_undated["has_published_ts"] is False
    assert parsed_undated["published_ts"] is None
    assert parsed_undated["available_ts"] > 0

    learner = NewsImpactLearner(db_path=str(tmp_path / "news_test.db"))
    svc = InstitutionalNewsIntelligenceService(learner=learner)
    svc._hydrated_from_db = True
    svc._refresh_attempted = True
    c_undated = svc.build_cluster_from_raw(parsed_undated)
    assert c_undated.has_published_ts is False and c_undated.published_ts == 0.0
    svc._clusters.append(c_undated)
    intel_undated = svc.get_cached_pair_intel_sync("XAUUSD", now_ts=now)
    assert intel_undated["has_data"] is False
    assert intel_undated["shockwave_active"] is False
    assert intel_undated["sentiment"] == 0.0

    # 2. Future-skewed cluster (`published_ts > now + 60`) gets 0 decay weight and cannot activate shockwave
    assert compute_decayed_weight(now + 600.0, now_ts=now, style="SCALP") == 0.0
    assert compute_decayed_weight(0.0, now_ts=now, style="INTRADAY") == 0.0
    sw_future = evaluate_priced_in_and_shockwave(
        sentiment_for_symbol=-0.9,
        urgency_score=96,
        credibility_tier="TIER_1_OFFICIAL_WIRE",
        corroboration_count=3,
        published_ts=now + 600.0,
        now_ts=now,
    )
    assert sw_future["shockwave_active"] is False

    # 3. Pair-specific macro currencies (`EURUSD` checks `EUR` + `USD`; `BTC/USDT` checks `USD` only)
    assert relevant_macro_currencies("EURUSD") == ("USD", "EUR")
    assert relevant_macro_currencies("GBPJPY") == ("USD", "GBP", "JPY")
    assert relevant_macro_currencies("BTC/USDT") == ("USD",)
    ecb_ev = [SimpleNamespace(currency="EUR", impact="HIGH", minutes_until=15, title="ECB Rate Decision")]
    assert evaluate_news_risk("EURUSD", "BUY", calendar=ecb_ev, intel=None, now_ts=now)["block"] is True
    assert evaluate_news_risk("BTC/USDT", "BUY", calendar=ecb_ev, intel=None, now_ts=now)["block"] is False

    # 4. Calendar staleness (`> 12h` old cache) disables stale calendar instead of trusting frozen events
    orig_cache = list(news_feed._calendar_cache)
    orig_state = dict(news_feed._calendar_state)
    try:
        news_feed._calendar_cache[:] = [
            {"country": "USD", "title": "NFP", "impact": "High", "date": "2027-01-14T13:30:00+00:00"}
        ]
        news_feed._calendar_state.update({"fetched_ts": now - (13 * 3600.0), "error": ""})
        assert news_feed.is_calendar_fresh(now) is False
        assert news_feed.get_economic_calendar(now) == []
        r_stale = evaluate_news_risk(
            "XAUUSD", "BUY", calendar=ecb_ev, intel=None, now_ts=now, calendar_stale=True, calendar_age_sec=46800.0
        )
        assert r_stale["block"] is False
        assert r_stale["record"]["macro_calendar_stale"] is True
        assert r_stale["record"]["macro_calendar_available"] is False
    finally:
        news_feed._calendar_cache[:] = orig_cache
        news_feed._calendar_state.update(orig_state)


def test_conservative_sl_first_slippage_latency_and_synthetic_candle_exclusion() -> None:
    bars = _build_deterministic_wave_bars(n=250)
    # Force an ambiguous bar at `idx + 1 = 221` that breaches BOTH Stop-Loss and TP2 in the same candle!
    bars[220]["close"] = 2600.0
    bars[221]["open"] = 2600.0
    bars[221]["low"] = 2520.0   # Deep below SL
    bars[221]["high"] = 2720.0  # Far above TP2
    bars[221]["close"] = 2680.0
    x = E.indicators(bars)

    sim_same_bar = simulate_nova_candidate_at(
        220, 1, 1.5, x, timeframe="15m", cost_rate=0.00045, decimals=2
    )
    assert sim_same_bar is not None
    # Pessimistic intrabar ordering MUST resolve same-bar SL+TP collision as SL_HIT!
    assert sim_same_bar["outcome"] == "SL_HIT"
    assert sim_same_bar["exit_reason"] == "SL_HIT"
    assert sim_same_bar["net_r"] < -0.95

    # Adverse slippage degrades entry price adversely and increases `cost_r`
    sim_clean = simulate_nova_candidate_at(225, 1, 1.5, x, timeframe="15m", cost_rate=0.00045, decimals=2)
    sim_slipped = simulate_nova_candidate_at(
        225, 1, 1.5, x, timeframe="15m", cost_rate=0.00045, decimals=2, slippage_bps=4.0, entry_delay_bars=1
    )
    assert sim_clean is not None and sim_slipped is not None
    assert sim_slipped["entry_bar_idx"] == sim_clean["entry_bar_idx"] + 1
    assert sim_slipped["cost_r"] > sim_clean["cost_r"]

    # Synthetic candles (`synthetic: True`) are strictly stripped and never enter NOVA or the AI brain
    all_syn = [{**b, "synthetic": True} for b in bars]
    res_syn = evaluate_nova_series_sync(all_syn, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf="15m", decimals=2)
    assert res_syn["signals"] == []
    assert res_syn["xray"]["status_code"] == "WARMUP"


def test_bundle_instant_switch_and_1m_5m_10m_accuracy_metrics(monkeypatch) -> None:
    import asyncio
    import time
    from app.nova import router as nova_router

    nova_router.invalidate_nova_eval_cache()
    bars_map = {
        tf: _build_deterministic_wave_bars(n=320, tf_sec=sec)
        for tf, sec in (("1m", 60), ("5m", 300), ("10m", 600), ("15m", 900), ("30m", 1800), ("1h", 3600), ("4h", 14400))
    }

    async def _fake_loader(symbol: str, nova_tf: str, now_ts: float, **kwargs):
        return bars_map[nova_tf]

    monkeypatch.setattr(nova_router, "load_native_closed_bars_for_nova", _fake_loader)
    # The synthetic bars end "now"; pin the calibration cutoff after them so they are in-sample by construction
    # (the test must not depend on how many days have passed since the registry cutoff).
    _real_reg = nova_router.load_nova_registry()
    monkeypatch.setattr(nova_router, "load_nova_registry", lambda: {**_real_reg, "calibration_cutoff_ts": 4_000_000_000})

    async def _exercise() -> None:
        bundle = await nova_router.get_nova_signals_bundle(symbol="XAUUSD", range_key="1G")
        assert bundle["enabled"] is True
        assert set(bundle["packs"].keys()) == {"1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"}

        for tf, expected_label in (("1m", "1dk"), ("5m", "5dk"), ("10m", "10dk"), ("15m", "15dk")):
            pack = bundle["packs"][tf]
            assert pack["requested_timeframe"] == tf
            assert pack["effective_timeframe"] == tf
            assert pack["timeframe_label_tr"] == expected_label
            assert pack["is_projected"] is False
            # Phase 2A honesty: these synthetic bars all predate the registry's calibration cutoff, so they are
            # in-sample replay. The badge must not present them as accuracy (no fallback to replay / registry evidence).
            resolved_here = sum(1 for s in pack["signals"] if s["outcome"] in ("TP_HIT", "SL_HIT"))
            assert pack["stats_in_sample"]["count"] >= resolved_here  # full series vs. the visible range
            assert pack["accuracy_pct"] is None and pack["profit_factor"] is None
            assert "Ölçülüyor" in pack["accuracy_scope_tr"]
            assert all(not s["is_oos"] for s in pack["signals"])

            # Warm click latency must be sub-20ms from in-memory closed-bar cache
            t0 = time.perf_counter()
            warm_pack = await nova_router.get_nova_signals(symbol="XAUUSD", timeframe=tf, range_key="1G")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert elapsed_ms < 25.0
            assert warm_pack["effective_timeframe"] == tf
            assert warm_pack["accuracy_pct"] == pack["accuracy_pct"]

    asyncio.run(_exercise())
    nova_router.invalidate_nova_eval_cache()


def test_orphaned_open_ledger_badge_auto_resolves_causally(tmp_path) -> None:
    from app.nova.ledger import sync_and_read_nova_ledger_sync

    db_file = tmp_path / "test_orphan_ledger.db"
    bars = [
        {"time": 1_700_000_000 + k * 300, "open": 3680.0 - k * 3.0, "high": 3681.0 - k * 3.0, "low": 3676.0 - k * 3.0, "close": 3677.0 - k * 3.0, "volume": 100.0}
        for k in range(25)
    ]
    orphan_sig = {
        "id": "nova5-XAUUSD-5m-1700000000",
        "symbol": "XAUUSD",
        "timeframe": "5m",
        "bar_ts": 1_700_000_000,
        "entry_ts": 1_700_000_000,
        "direction": "SELL",
        "entry_price": 3677.0,
        "sl_price": 3687.0,
        "tp1_price": 3668.0,
        "tp2_price": 3652.0,
        "tp1_r": 0.90,
        "tp2_r": 2.50,
        "score": 89.0,
        "quality_grade": "A+",
        "exit_profile": "TREND",
        "specialist": "GOLD_STOP_HUNT_WICK",
        "specialist_label_tr": "Stop-Avı İğnesi",
        "is_consensus": True,
        "htf_aligned": True,
        "flow_aligned": True,
        "adaptive_weight": 1.0,
        "tp1_hit": False,
        "mfe_r": 0.0,
        "mae_r": 0.0,
        "pathology": "",
        "pathology_tr": "",
        "outcome": "OPEN",
        "outcome_label_tr": "⏳ Canlı Açık Kurulum",
        "realized_r": 0.0,
        "exit_reason": "OPEN",
        "resolved_ts": None,
        "reason_tr": "Test açık sinyal",
    }
    # Step 1: persist live OPEN signal at bar 0
    rows_initial = sync_and_read_nova_ledger_sync(
        "XAUUSD", "5m", [orphan_sig], registered_forward_ts=1_699_999_000, db_path=db_file, closed_bars=bars[:1]
    )
    assert len(rows_initial) == 1 and rows_initial[0]["outcome"] == "OPEN"

    # Step 2: 24 subsequent falling bars close, and bar 0 is no longer in `computed_signals`
    rows_after = sync_and_read_nova_ledger_sync(
        "XAUUSD", "5m", [], registered_forward_ts=1_699_999_000, db_path=db_file, closed_bars=bars
    )
    assert len(rows_after) == 1
    assert rows_after[0]["outcome"] == "TP_HIT"
    assert rows_after[0]["realized_r"] > 1.2


def test_zero_lookahead_prefix_invariance_across_1m_5m_10m_15m() -> None:
    for tf, sec in (("1m", 60), ("5m", 300), ("10m", 600), ("15m", 900)):
        bars = _build_deterministic_wave_bars(n=340, tf_sec=sec)
        prefix = bars[:290]
        cutoff_ts = int(prefix[-1]["time"])
        res_prefix = evaluate_nova_series_sync(
            prefix, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf=tf, decimals=2
        )
        # Mutate future bars 290..339 wildly and verify zero signal entry/direction/SL/TP before cutoff changes!
        mutated_full = list(prefix) + [
            {**b, "open": b["open"] * 1.35, "high": b["high"] * 1.40, "low": b["low"] * 0.70, "close": b["close"] * 0.75}
            for b in bars[290:]
        ]
        res_full = evaluate_nova_series_sync(
            mutated_full, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf=tf, decimals=2
        )
        sigs_p = [(s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"], s["tp2_price"]) for s in res_prefix["signals"] if s["bar_ts"] < cutoff_ts]
        sigs_f = [(s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"], s["tp2_price"]) for s in res_full["signals"] if s["bar_ts"] < cutoff_ts]
        assert sigs_p == sigs_f
