"""
End-to-end verification suite for the 5-Phase Quantum Edge V12.4 Release:
1. Phase 2: Causal (`lookahead = 0`) Fast-TF (`1m/5m/10m` non-locked) Crypto `RANGE_CHOP` Whipsaw Brake,
   strict non-chasing entries (`BODY_CLOSE_STRICT` / `LIMIT_PULLBACK_STRICT`), post-SL cooldown,
   `XAUUSD` & `LOCKED_CELLS` domain isolation, and Intraday Bleeding-Cell Governor self-correction.
2. Phase 3: Canonical Market-Cap & Live 24h USD Volume Watchlist Ordering (`BTC/USDT` #1, `ETH/USDT` #2,
   `market_cap_rank` + `volume_24h_usd` on `/api/instruments` and `/api/pool/scan`).
3. Phase 4: Fast (`< 50ms`) IP-Safe Timeframe-Aware NOVA Signal Accuracy Leaderboard
   (`GET /api/nova/leaderboard?timeframe={tf}&range={range}`) with Tier A > Tier B > Tier C statistical ranking.
4. Phase 5: Open-Access Guest Read-Only Proof (`200 OK` redacted) + Member Full Control on `/api/test-workspace`,
   7-TF (`1m..4h`) OOS-prioritized NOVA Autotrader, Paper-to-Brain bridge, `timeframe_performance`, and Turkish AI Coach.
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.auth import guard, router as auth_router, store
from app.auth.redaction import _INDICATOR_RE
from app.brain.storage import BrainStorage
from app.market.instruments import (
    POOL_80_INSTRUMENTS,
    canonical_market_rank_key,
    market_cap_rank_for,
)
from app.nova import NOVA_ENGINE_VERSION
from app.nova.crypto_engine import (
    CRYPTO_POST_SL_COOLDOWN,
    compute_causal_crypto_chop_arrays,
    evaluate_crypto_fast_chop_gate,
    is_crypto_fast_chop_protected_cell,
)
from app.nova.daily_accuracy_governor import DailyNovaAccuracyGovernor, GovernorStore
from app.nova.premier_engines import PREMIER_PROJECTS
from app.nova import self_healing as SH
from app.personal.service import DEFAULT_PERSONAL_PAIRS
from app.pool.scanner import PoolDiscoveryAndBlindEngine
from app.simulation.test_workspace import (
    TestSimulationWorkspaceService,
    default_test_workspace_config,
    engine_tokens,
)


def test_phase2_crypto_fast_tf_chop_brake_causality_strict_entry_and_isolation(tmp_path) -> None:
    # 1. Domain Isolation: XAUUSD, Forex/Indices, and LOCKED_CELLS are 100% exempt
    for sym_fast, tf_fast in (("SOL/USDT", "1m"), ("BTC/USDT", "1m"), ("BNB/USDT", "1m"), ("ETH/USDT", "5m"), ("DOGE/USDT", "5m"), ("BTC/USDT", "10m")):
        assert is_crypto_fast_chop_protected_cell(sym_fast, "CRYPTO", tf_fast) is True

    for sym_prot, ac_prot, tf_prot in (
        ("XAUUSD", "COMMODITIES", "1m"),
        ("XAUUSD", "COMMODITIES", "5m"),
        ("XAUUSD", "COMMODITIES", "10m"),
        ("EURUSD", "FOREX", "5m"),
        ("ETH/USDT", "CRYPTO", "10m"),  # LOCKED_CELLS winner!
        ("BTC/USDT", "CRYPTO", "30m"),
        ("BTC/USDT", "CRYPTO", "1h"),
        ("SOL/USDT", "CRYPTO", "15m"),
        ("SOL/USDT", "CRYPTO", "1h"),
        ("XRP/USDT", "CRYPTO", "15m"),
        ("DOGE/USDT", "CRYPTO", "30m"),
        ("DOGE/USDT", "CRYPTO", "4h"),
    ):
        assert is_crypto_fast_chop_protected_cell(sym_prot, ac_prot, tf_prot) is False, f"{sym_prot}|{tf_prot}"

    assert CRYPTO_POST_SL_COOLDOWN["1m"] == 4
    assert CRYPTO_POST_SL_COOLDOWN["5m"] == 3

    # 2. Strict Causality (`lookahead == 0`) on `compute_causal_crypto_chop_arrays`
    n = 120
    t_arr = np.arange(1_760_000_000, 1_760_000_000 + n * 60, 60, dtype=np.int64)
    # Bars 0..84 oscillate in a tight chop box; bars 85..119 break out in a clean trend
    closes = np.array(
        [100.0 + 0.15 * math.sin(k * 1.4) for k in range(85)]
        + [100.0 + 0.45 * (k - 84) for k in range(85, n)],
        dtype=np.float64,
    )
    opens = np.concatenate([[closes[0]], closes[:-1]])
    highs = np.maximum(opens, closes) + 0.08
    lows = np.minimum(opens, closes) - 0.08
    vols = np.array([50.0 if k < 85 else 180.0 for k in range(n)], dtype=np.float64)
    adx = np.array([14.0 if k < 85 else 32.0 for k in range(n)], dtype=np.float64)

    x1 = {"t": t_arr, "o": opens, "h": highs, "lo": lows, "c": closes, "v": vols, "adx": adx}
    chop1 = compute_causal_crypto_chop_arrays(x1, "1m")

    # Mutate future bars 75..119 wildly and verify indices 0..74 are BIT-IDENTICAL (`lookahead == 0`)
    closes_mut = closes.copy()
    closes_mut[75:] += 500.0
    highs_mut = highs.copy()
    highs_mut[75:] += 550.0
    x2 = {**x1, "h": highs_mut, "c": closes_mut}
    chop2 = compute_causal_crypto_chop_arrays(x2, "1m")
    for k_arr in ("er20", "atr_pct", "rvol20", "box_pos12", "raid_bull", "raid_bear", "is_range_chop"):
        assert np.array_equal(chop1[k_arr][:75], chop2[k_arr][:75]), f"lookahead leak in {k_arr}"

    assert bool(chop1["is_range_chop"][65]) is True
    assert bool(chop1["is_range_chop"][115]) is False  # Clean trend regime is NOT choked!

    # 3. `evaluate_crypto_fast_chop_gate`: blocks solo low-conviction & extreme market chases in RANGE_CHOP,
    #    upgrades breakout/non-strict plans to `BODY_CLOSE_STRICT` / `LIMIT_PULLBACK_STRICT`, passes trend untouched
    ok_solo, code_solo, _, _ = evaluate_crypto_fast_chop_gate(
        chop1,
        i=65,
        dir_int=1,
        nova_tf="1m",
        fam_key="SESSION_MACRO_BREAKOUT",
        is_consensus=False,
        p_edge=0.52,
        e_plan={"mode": "MARKET", "frac": 0.0, "wait": 3},
    )
    assert ok_solo is False and code_solo == "CRYPTO_FAST_CHOP_CONFLUENCE_VETO"

    # Force box top extreme at i=65 -> pure breakout market chase blocked even with consensus unless RVOL >= 1.55
    chop_ext = {**chop1, "box_pos12": chop1["box_pos12"].copy(), "rvol20": chop1["rvol20"].copy()}
    chop_ext["box_pos12"][65] = 0.92
    chop_ext["rvol20"][65] = 0.95
    ok_ext, code_ext, _, _ = evaluate_crypto_fast_chop_gate(
        chop_ext,
        i=65,
        dir_int=1,
        nova_tf="1m",
        fam_key="DONCHIAN_N",
        is_consensus=True,
        p_edge=0.68,
        e_plan={"mode": "MARKET", "frac": 0.0, "wait": 3},
    )
    assert ok_ext is False and code_ext == "CRYPTO_FAST_CHOP_EXTREME_VETO"

    # Mid-box consensus breakout upgrades MARKET -> BODY_CLOSE_STRICT (never raw market chase in chop!)
    chop_mid = {**chop1, "box_pos12": chop1["box_pos12"].copy()}
    chop_mid["box_pos12"][65] = 0.50
    ok_mid, _, _, plan_mid = evaluate_crypto_fast_chop_gate(
        chop_mid,
        i=65,
        dir_int=1,
        nova_tf="1m",
        fam_key="DONCHIAN_N",
        is_consensus=True,
        p_edge=0.68,
        e_plan={"mode": "MARKET", "frac": 0.0, "wait": 3},
    )
    assert ok_mid is True and plan_mid["mode"] == "BODY_CLOSE_STRICT"

    # Healthy trend bar i=115 passes MARKET untouched
    ok_tr, _, _, plan_tr = evaluate_crypto_fast_chop_gate(
        chop1,
        i=115,
        dir_int=1,
        nova_tf="1m",
        fam_key="DONCHIAN_N",
        is_consensus=False,
        p_edge=0.55,
        e_plan={"mode": "MARKET", "frac": 0.0, "wait": 3},
    )
    assert ok_tr is True and plan_tr["mode"] == "MARKET"

    # 4. `self_healing.replay_signal` strict modes cancel/expire cleanly without late WAIT_BARS market fallback
    flat_bars = [
        {"time": 1_760_000_000 + k * 60, "open": 100.0, "high": 100.1, "low": 99.9, "close": 99.95}
        for k in range(25)
    ]
    a_sh = SH._arrays(flat_bars)
    idx_sh = {int(t): idx for idx, t in enumerate(a_sh["t"])}
    sig_sh = {
        "entry_ts": flat_bars[5]["time"],
        "direction": "BUY",
        "entry_price": 100.0,
        "sl_price": 99.0,
        "tp1_price": 101.2,
        "cost_r": 0.05,
    }
    assert SH.replay_signal(sig_sh, a_sh, idx_sh, {"w": 0.25, "entry_mode": "BODY_CLOSE_STRICT"}) is None
    assert SH.replay_signal(sig_sh, a_sh, idx_sh, {"w": 0.25, "entry_mode": "LIMIT_PULLBACK_STRICT", "retest_frac": 0.35}) is None


@pytest.mark.asyncio
async def test_phase2_intraday_bleeding_governor_skips_gold_and_locked_cells(tmp_path) -> None:
    gov = DailyNovaAccuracyGovernor(store=GovernorStore(tmp_path / "gov_intraday.db"))

    async def fake_eval(_spec: Any, _tf: str) -> dict[str, Any]:
        return {"signals": [], "calibration_cutoff_ts": 0}

    # XAUUSD and LOCKED_CELLS (`ETH/USDT|10m`, `BTC/USDT|1h`) must never be altered by intraday circuit breaker
    r_gold = await gov.heal_bleeding_cell_intraday(
        SimpleNamespace(symbol="XAUUSD", asset_class="COMMODITIES"), "5m", fake_eval, None
    )
    assert r_gold["ok"] is False and r_gold["skipped"] == "locked_or_gold_isolated"

    r_locked = await gov.heal_bleeding_cell_intraday(
        SimpleNamespace(symbol="ETH/USDT", asset_class="CRYPTO"), "10m", fake_eval, None
    )
    assert r_locked["ok"] is False and r_locked["skipped"] == "locked_or_gold_isolated"

    # Non-locked fast-TF crypto cell (`SOL/USDT|1m`) runs intraday check cleanly and enforces cooldown on immediate repeat
    r_sol = await gov.heal_bleeding_cell_intraday(
        SimpleNamespace(symbol="SOL/USDT", asset_class="CRYPTO"), "1m", fake_eval, None, now=1_766_000_000.0
    )
    assert r_sol["ok"] is True and r_sol["cell"] == "SOL/USDT|1m"
    r_sol_cd = await gov.heal_bleeding_cell_intraday(
        SimpleNamespace(symbol="SOL/USDT", asset_class="CRYPTO"), "1m", fake_eval, None, now=1_766_000_120.0
    )
    assert r_sol_cd["ok"] is False and r_sol_cd["skipped"] == "cooldown"


def test_phase3_market_cap_and_24h_volume_canonical_ordering() -> None:
    # 1. Crypto: BTC/USDT #1 and ETH/USDT #2 ALWAYS, even if an altcoin has a huge 24h volume spike
    sample_crypto = [
        ("PEPE/USDT", "CRYPTO", 95_000_000_000.0),
        ("XRP/USDT", "CRYPTO", 4_500_000_000.0),
        ("SOL/USDT", "CRYPTO", 8_200_000_000.0),
        ("ETH/USDT", "CRYPTO", 18_000_000_000.0),
        ("BTC/USDT", "CRYPTO", 32_000_000_000.0),
        ("BNB/USDT", "CRYPTO", 2_100_000_000.0),
    ]
    ordered_crypto = [
        s for s, _, _ in sorted(sample_crypto, key=lambda r: canonical_market_rank_key(r[0], r[1], r[2], scope="CRYPTO"))
    ]
    assert ordered_crypto[0] == "BTC/USDT"
    assert ordered_crypto[1] == "ETH/USDT"
    assert ordered_crypto[2:5] == ["SOL/USDT", "XRP/USDT", "BNB/USDT"]
    assert ordered_crypto[5] == "PEPE/USDT"
    assert market_cap_rank_for("BTC/USDT", "CRYPTO") == 1
    assert market_cap_rank_for("ETH/USDT", "CRYPTO") == 2

    # 2. Asset-class canonical anchors (`XAUUSD=1, XAGUSD=2`; `EURUSD=1, GBPUSD=2, USDJPY=3`; `NAS100=1, SPX500=2, US30=3`)
    metals = ["WTI", "XAGUSD", "COPPER", "XAUUSD"]
    assert sorted(metals, key=lambda s: canonical_market_rank_key(s, "COMMODITIES", 0.0, scope="COMMODITIES"))[:2] == [
        "XAUUSD",
        "XAGUSD",
    ]
    fx = ["AUDUSD", "USDJPY", "GBPUSD", "EURUSD"]
    assert sorted(fx, key=lambda s: canonical_market_rank_key(s, "FOREX", 0.0, scope="FOREX"))[:3] == [
        "EURUSD",
        "GBPUSD",
        "USDJPY",
    ]
    indices = ["NVDA", "US30", "SPX500", "NAS100"]
    assert sorted(indices, key=lambda s: canonical_market_rank_key(s, "INDICES", 0.0, scope="INDICES"))[:3] == [
        "NAS100",
        "SPX500",
        "US30",
    ]

    # 3. Mixed Showcase / Pool 80 anchors BTC/USDT #1, ETH/USDT #2, XAUUSD #3
    all_80 = list(POOL_80_INSTRUMENTS.values())
    mixed_sorted = sorted(
        all_80,
        key=lambda sp: canonical_market_rank_key(sp.symbol, sp.asset_class, 0.0, scope="MIXED"),
    )
    assert [sp.symbol for sp in mixed_sorted[:3]] == ["BTC/USDT", "ETH/USDT", "XAUUSD"]
    assert DEFAULT_PERSONAL_PAIRS[:3] == ["BTC/USDT", "ETH/USDT", "XAUUSD"]


@pytest.mark.asyncio
async def test_phase3_pool_overview_and_instruments_order_btc_eth_xau_first(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = PoolDiscoveryAndBlindEngine()
    monkeypatch.setattr(engine, "_brain_db_path", lambda: tmp_path / "pool_order_test.db")
    overview = await engine.get_overview()
    syms = [it["symbol"] for it in overview["items"]]
    assert syms[:3] == ["BTC/USDT", "ETH/USDT", "XAUUSD"]
    assert overview["items"][0]["market_cap_rank"] == 1
    assert "volume_24h_usd" in overview["items"][0]
    crypto_syms = [it["symbol"] for it in overview["items"] if it["asset_class"] == "CRYPTO"]
    assert crypto_syms[:2] == ["BTC/USDT", "ETH/USDT"]


def test_phase4_nova_timeframe_leaderboard_fast_statistical_sort_and_zero_ip_leak(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app
    import app.nova.router as nova_router

    monkeypatch.setenv("QE_AUTH_DB_PATH", str(tmp_path / "auth_lb.db"))
    monkeypatch.setenv("QE_AUTH_REQUIRED", "1")
    monkeypatch.setenv("SESSION_SECRET", "test-secret-leaderboard-0123456789")
    store.reset_for_tests()
    guard.clear_cache()
    auth_router.reset_rate_limits()

    cfg_sig = nova_router._config_eval_signature(
        {
            "htf_filter_enabled": True,
            "orderflow_filter_enabled": True,
            "session_news_shield_enabled": True,
            "dynamic_exit_enabled": True,
            "adaptive_weights_enabled": True,
            "consensus_only": False,
        }
    )
    now_i = int(time.time())

    def _mk_sigs(wins: int, losses: int, direction: str = "BUY") -> list[dict[str, Any]]:
        out = []
        for i in range(wins):
            out.append({"bar_ts": now_i - (i + 1) * 60, "direction": direction, "outcome": "TP_HIT", "realized_r": 1.6, "is_live_forward": True})
        for j in range(losses):
            out.append({"bar_ts": now_i - (wins + j + 1) * 60, "direction": direction, "outcome": "SL_HIT", "realized_r": -1.0, "is_live_forward": True})
        return out

    saved_cache = dict(nova_router._NOVA_EVAL_CACHE)
    nova_router._LEADERBOARD_CACHE.clear()
    monkeypatch.setattr(nova_router, "_schedule_leaderboard_bg_warm", lambda *_a, **_k: None)
    try:
        nova_router._NOVA_EVAL_CACHE.clear()
        nova_router._NOVA_EVAL_CACHE[("DOGE/USDT", "1m")] = {
            "cfg_sig": cfg_sig,
            "persisted_active": _mk_sigs(2, 0, "BUY"),  # 2 live trades + validated pair_slots OOS blend!
            "calibration_cutoff_ts": 0,
        }
        nova_router._NOVA_EVAL_CACHE[("PEPE/USDT", "1m")] = {
            "cfg_sig": cfg_sig,
            "persisted_active": _mk_sigs(2, 0, "BUY"),  # 2 live trades without pair_slots OOS -> calibrating Tier C!
            "calibration_cutoff_ts": 0,
        }
        nova_router._NOVA_EVAL_CACHE[("SOL/USDT", "1m")] = {
            "cfg_sig": cfg_sig,
            "persisted_active": _mk_sigs(15, 5, "BUY"),  # 75.0% on 20 trades -> Tier A
            "calibration_cutoff_ts": 0,
        }
        nova_router._NOVA_EVAL_CACHE[("XAUUSD", "1m")] = {
            "cfg_sig": cfg_sig,
            "persisted_active": _mk_sigs(10, 2, "SELL"),  # 83.3% on 12 trades -> Tier A #1!
            "calibration_cutoff_ts": 0,
        }

        client = TestClient(app)
        resp = client.get("/api/nova/leaderboard?timeframe=1m&range=1H")
        assert resp.status_code == 200, resp.text
        # Cached hit MUST return in < 50ms
        t0 = time.perf_counter()
        resp_fast = client.get("/api/nova/leaderboard?timeframe=1m&range=1H")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert resp_fast.status_code == 200 and elapsed_ms < 50.0

        raw_txt = resp.text
        for code, spec in PREMIER_PROJECTS.items():
            if len(code) >= 5:
                assert code not in raw_txt
            assert spec[0] not in raw_txt
        assert not _INDICATOR_RE.search(raw_txt)

        body = resp.json()
        assert body["ok"] is True
        assert body["timeframe"] == "1m"
        assert body["timeframe_label_tr"] == "1dk"
        items = body["items"]
        assert len(items) >= 80

        by_sym = {it["symbol"]: it for it in items}
        assert by_sym["XAUUSD"]["accuracy_pct"] == 83.3
        assert by_sym["XAUUSD"]["low_sample"] is False
        assert by_sym["XAUUSD"]["confidence_tier_tr"] == "Doğrulanmış"
        assert by_sym["XAUUSD"]["last_signal_direction"] == "SELL"
        assert by_sym["SOL/USDT"]["confidence_tier_tr"] == "Yüksek Güven"
        # V13.3 sample hygiene: DOGE/USDT (2 live trades) blends with its validated pair_slots OOS (>=8 trades, never fake 100%),
        # while PEPE/USDT (2 live trades, no pair_slots OOS) withholds accuracy_pct (`None`, `⏳ Kalibre (2/8)`) in Tier C!
        assert by_sym["DOGE/USDT"]["resolved_count"] >= 8
        assert by_sym["DOGE/USDT"]["accuracy_pct"] is not None and by_sym["DOGE/USDT"]["accuracy_pct"] < 100.0
        assert by_sym["PEPE/USDT"]["accuracy_pct"] is None
        assert by_sym["PEPE/USDT"]["raw_sample_accuracy_pct"] == 100.0
        assert by_sym["PEPE/USDT"]["low_sample"] is True
        assert by_sym["PEPE/USDT"]["confidence_tier_tr"] == "Kalibre Ediliyor"
        assert by_sym["PEPE/USDT"]["display_badge_tr"] == "⏳ Kalibre (2/8)"
        assert by_sym["BTC/USDT"]["market_cap_rank"] == 1

        idx_xau = next(i for i, it in enumerate(items) if it["symbol"] == "XAUUSD")
        idx_sol = next(i for i, it in enumerate(items) if it["symbol"] == "SOL/USDT")
        idx_doge = next(i for i, it in enumerate(items) if it["symbol"] == "DOGE/USDT")
        idx_pepe = next(i for i, it in enumerate(items) if it["symbol"] == "PEPE/USDT")
        assert idx_xau < idx_sol < idx_doge < idx_pepe

        # Check `1d` -> `4h` projection + all 7 timeframes
        r_1d = client.get("/api/nova/leaderboard?timeframe=1d")
        assert r_1d.status_code == 200
        assert r_1d.json()["timeframe"] == "4h" and r_1d.json()["is_projected"] is True
    finally:
        nova_router._NOVA_EVAL_CACHE.clear()
        nova_router._NOVA_EVAL_CACHE.update(saved_cache)
        nova_router._LEADERBOARD_CACHE.clear()
        store.reset_for_tests()
        guard.clear_cache()


@pytest.mark.asyncio
async def test_phase5_7tf_nova_simulation_paper_bridge_coach_guest_and_member_access(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.nova.config_state as nova_cfg_state
    from app.nova.paper_learning import paper_learning_summary_sync

    monkeypatch.setattr(nova_cfg_state, "nova_db_path", lambda: tmp_path / "nova_paper_test.db")

    # 1. Default config enables pure NOVA (V12.5/V12.6) focused on 5m..4h (1m remains manually toggleable)
    def_cfg = default_test_workspace_config()
    assert def_cfg["autonomous_engine"] == "NOVA"
    assert engine_tokens(def_cfg["autonomous_engine"]) == {"NOVA"}
    assert def_cfg["nova_active_timeframes"] == ["5m", "10m", "15m", "30m", "1h", "4h"]

    # 2. Multi-timeframe _nova_entries opens trades across different timeframes and bridges closed NOVA trades to paper_learning
    storage = BrainStorage(db_path=str(tmp_path / "sim_mtf.db"), database_url="")
    await storage.init()
    svc = TestSimulationWorkspaceService(storage=storage)
    cfg = await svc.get_config()

    now = time.time()
    fake_sigs = {
        ("BTC/USDT", "15m"): {
            "id": "nv-btc-15m",
            "engine_version": NOVA_ENGINE_VERSION,
            "bar_ts": int(now) - 120,
            "direction": "BUY",
            "entry_price": 100_000.0,
            "sl_price": 99_200.0,
            "tp1_r": 1.1,
            "tp2_r": 2.4,
            "tp1_part": 0.4,
            "score": 76.4,
            "quality_grade": "A+",
            "slot_oos_count": 24,
            "slot_oos_accuracy_pct": 74.2,
            "slot_oos_pf": 1.65,
            "specialist": "PREMIER_INTERNAL_SECRET",
            "specialist_label_tr": "Internal Secret Label",
        },
        ("XAUUSD", "1h"): {
            "id": "nv-xau-1h",
            "engine_version": NOVA_ENGINE_VERSION,
            "bar_ts": int(now) - 300,
            "direction": "SELL",
            "entry_price": 2650.0,
            "sl_price": 2662.0,
            "tp1_r": 1.0,
            "tp2_r": 2.2,
            "tp1_part": 0.4,
            "score": 81.5,
            "quality_grade": "A+",
            "slot_oos_count": 32,
            "slot_oos_accuracy_pct": 78.6,
            "slot_oos_pf": 1.82,
            "specialist": "GOLD_INTERNAL_SECRET",
            "specialist_label_tr": "Internal Gold Label",
        },
    }

    import app.nova.router as nova_router
    import app.simulation.test_workspace as tw_mod

    saved_eval_cache = dict(nova_router._NOVA_EVAL_CACHE)
    saved_lb_cache = dict(nova_router._LEADERBOARD_CACHE)
    nova_router._NOVA_EVAL_CACHE.clear()
    nova_router._LEADERBOARD_CACHE.clear()

    async def fake_eval_nova(sym: str, tf: str = "1h") -> dict[str, Any] | None:
        return fake_sigs.get((sym, tf))

    async def fake_live_quote(sym: str) -> Any:
        px = 100_000.0 if sym == "BTC/USDT" else 2650.0
        return SimpleNamespace(status="LIVE", price=px, bid=px - 0.1, ask=px + 0.1, market_open=True, spread_pips=0.2)

    monkeypatch.setattr(nova_router, "evaluate_latest_nova_for_autotrader", fake_eval_nova)
    monkeypatch.setattr(tw_mod, "live_quote", fake_live_quote)
    monkeypatch.setattr(tw_mod, "is_symbol_market_open", lambda _s: True)

    ai_open: list[dict[str, Any]] = []
    open_syms: set[str] = set()
    try:
        await svc._nova_entries(
            {**cfg, "nova_active_timeframes": ["15m", "1h"]},
            ["BTC/USDT", "XAUUSD"],
            open_syms,
            ai_open,
            4,
            0.0,
            100.0,
            20.0,
            now,
        )
    finally:
        nova_router._NOVA_EVAL_CACHE.clear()
        nova_router._NOVA_EVAL_CACHE.update(saved_eval_cache)
        nova_router._LEADERBOARD_CACHE.clear()
        nova_router._LEADERBOARD_CACHE.update(saved_lb_cache)
    assert len(ai_open) == 2

    # Close XAUUSD 1h via _finalize_closed_test_trade -> verify paper_learning bridge increments total_paper_outcomes!
    xau_tr = next(t for t in ai_open if t["symbol"] == "XAUUSD")
    xau_tr["status"] = "CLOSED"
    xau_tr["exit_price"] = 2632.0
    xau_tr["realized_pnl"] = 4.80
    xau_tr["unrealized_pnl"] = 0.0
    xau_tr["tp1_hit"] = True
    xau_tr["close_reason"] = "TAKE_PROFIT_2"
    xau_tr["closed_at"] = datetime_from_ts(now + 1800)
    await svc._finalize_closed_test_trade(xau_tr, now_ts=now + 1800)

    pl_sum = paper_learning_summary_sync()
    assert pl_sum["total_paper_outcomes"] >= 1
    assert pl_sum["wins"] >= 1

    # Add a closed 1m loss (-$1.20) to verify per-timeframe matrix & Turkish AI coach
    loss_1m = await svc.place_order(
        symbol="SOL/USDT",
        direction="BUY",
        timeframe="1m",
        entry_price_override=200.0,
        stop_loss=198.0,
        tp1=202.0,
        tp2=205.0,
        budget_usd=15.0,
        strategy_source="AI_TRADER",
        entry_context_override={"engine": "NOVA", "timeframe": "1m", "ai_confidence_pct": 66.0},
    )
    loss_1m["status"] = "CLOSED"
    loss_1m["exit_price"] = 198.0
    loss_1m["realized_pnl"] = -1.20
    loss_1m["unrealized_pnl"] = 0.0
    loss_1m["close_reason"] = "STOP_LOSS"
    loss_1m["closed_at"] = datetime_from_ts(now + 1900)
    await storage.update_test_workspace_trade(loss_1m)

    state = await svc.get_state()
    analytics = state["ai_simulation_analytics"]
    assert len(state["timeframe_performance"]) == 7
    assert state["highlights"]["most_profitable_timeframe"]["timeframe"] == "1h"
    assert state["highlights"]["most_profitable_timeframe"]["timeframe_label_tr"] == "1sa"
    assert state["highlights"]["most_profitable_timeframe"]["net_pnl_usd"] == 4.80
    assert analytics["highlights"]["weakest_tf"]["timeframe"] == "1m"
    assert len(state["ai_coach_insights_tr"]) >= 3
    assert any("1sa" in line for line in state["ai_coach_insights_tr"])

    # 3. Auth & IP Redaction Check:
    #    - Guest GET `/api/test-workspace/state` -> 200 OK redacted (zero secret/indicator leaks!)
    #    - Guest POST `/api/test-workspace/config` -> 401 (`auth_required: True`)
    #    - Logged-in Member GET & POST -> 200 OK redacted (zero secret/indicator leaks!)
    from app.main import app
    import app.api.test_workspace as tw_api

    monkeypatch.setenv("QE_AUTH_DB_PATH", str(tmp_path / "auth_member_sim.db"))
    monkeypatch.setenv("QE_AUTH_REQUIRED", "1")
    monkeypatch.setenv("SESSION_SECRET", "test-secret-member-sim-0123456789")
    store.reset_for_tests()
    guard.clear_cache()
    auth_router.reset_rate_limits()
    monkeypatch.setattr(tw_api, "test_workspace_service", svc)

    try:
        c = TestClient(app)
        r_guest_get = c.get("/api/test-workspace/state")
        assert r_guest_get.status_code == 200, r_guest_get.text
        assert "PREMIER_INTERNAL_SECRET" not in r_guest_get.text
        assert "GOLD_INTERNAL_SECRET" not in r_guest_get.text
        assert not _INDICATOR_RE.search(r_guest_get.text)

        r_guest_put = c.put("/api/test-workspace/config", json={"default_timeframe": "15m"})
        assert r_guest_put.status_code == 401 and r_guest_put.json()["auth_required"] is True

        u = store.create_user("uye_sim_test", "GucluSifre123")
        tok, _ = store.create_session(u["id"])
        headers = {"Authorization": f"Bearer {tok}"}
        r_mem = c.get("/api/test-workspace/state", headers=headers)
        assert r_mem.status_code == 200, r_mem.text
        assert "PREMIER_INTERNAL_SECRET" not in r_mem.text
        assert "GOLD_INTERNAL_SECRET" not in r_mem.text
        assert not _INDICATOR_RE.search(r_mem.text)
        mem_json = r_mem.json()
        assert mem_json["highlights"]["most_profitable_timeframe"]["timeframe_label_tr"] == "1sa"
        assert len(mem_json["ai_coach_insights_tr"]) >= 3
        assert mem_json["open_trades"][0]["timeframe_label_tr"] == "15dk"
        assert mem_json["open_trades"][0]["ai_confidence_pct"] == 76.4
        assert mem_json["open_trades"][0]["hold_duration_tr"]

        r_mem_put = c.put("/api/test-workspace/config", json={"default_timeframe": "15m"}, headers=headers)
        assert r_mem_put.status_code == 200
    finally:
        store.reset_for_tests()
        guard.clear_cache()


def datetime_from_ts(ts: float) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
