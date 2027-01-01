"""NOVA V12.1: active-slot badge isolation (slot_fp), cross-asset Anti-Gravity V6 slots, gzip / governor boot sweep."""

from __future__ import annotations

import time

from app.nova.ledger import (
    _connect_ledger_sync,
    slot_fingerprint,
    split_active_slot_rows,
    sync_and_read_nova_ledger_sync,
)


def _sig(bar_ts: int, direction: str, entry: float, sl: float, outcome: str, r: float) -> dict:
    return {
        "id": f"t{bar_ts}{direction}", "symbol": "XAUUSD", "timeframe": "5m", "bar_ts": bar_ts, "entry_ts": bar_ts + 300,
        "direction": direction, "entry_price": entry, "sl_price": sl, "tp1_price": entry + 1, "tp2_price": entry + 2,
        "score": 0.7, "specialist": "X", "specialist_label_tr": "X", "outcome": outcome, "outcome_label_tr": outcome,
        "realized_r": r, "resolved_ts": bar_ts + 900, "reason_tr": "t",
    }


def test_slot_fingerprint_ignores_evidence_but_tracks_the_council():
    a = {"long_book": [{"family": "A"}], "engine": "X", "evidence": {"oos": 1}, "calibration_cutoff_ts": 5}
    b = {**a, "evidence": {"oos": 2}, "calibration_cutoff_ts": 9}
    c = {**a, "long_book": [{"family": "B"}]}
    assert slot_fingerprint(a) == slot_fingerprint(b) != slot_fingerprint(c)


def test_superseded_live_rows_never_reach_the_active_slot_badge(tmp_path):
    db = tmp_path / "nova.db"
    now = int(time.time())
    zombie = _sig(now - 7200, "BUY", 100.0, 99.0, "SL_HIT", -1.0)
    kept = _sig(now - 3600, "SELL", 101.0, 102.0, "TP_HIT", 1.0)
    conn = _connect_ledger_sync(db)
    for s, fp in ((zombie, "OLD_V8_CONFIG"), (kept, "ACTIVE")):
        conn.execute(
            "INSERT INTO nova_signal_ledger (id, symbol, timeframe, bar_ts, entry_ts, direction, entry_price, sl_price,"
            " tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome, outcome_label_tr, realized_r,"
            " resolved_ts, reason_tr, is_live_forward, created_at, slot_fp) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?)",
            (s["id"], "XAUUSD", "5m", s["bar_ts"], s["entry_ts"], s["direction"], s["entry_price"], s["sl_price"],
             s["tp1_price"], s["tp2_price"], 0.7, "X", "X", s["outcome"], s["outcome"], s["realized_r"], s["resolved_ts"],
             "t", "2026-01-01", fp))
    conn.commit()
    conn.close()
    # the active slot replays a different (winning) trade at the zombie's bar, and nothing else
    replay = [_sig(now - 7200, "SELL", 100.5, 101.5, "TP_HIT", 0.9)]
    rows = sync_and_read_nova_ledger_sync("XAUUSD", "5m", [], db_path=db, slot_fp="ACTIVE")
    assert len([r for r in rows if r["is_live_forward"]]) == 2  # both stay in the ledger (learning memory)
    view, superseded = split_active_slot_rows(rows, replay, "ACTIVE")
    assert superseded == 1
    live = [r for r in view if r.get("is_live_forward")]
    assert [r["bar_ts"] for r in live] == [kept["bar_ts"]]
    swapped = [r for r in view if r.get("superseded_live_row")]
    assert len(swapped) == 1 and swapped[0]["direction"] == "SELL" and not swapped[0]["is_live_forward"]
    # a legacy row (no fingerprint) that the active slot reproduces exactly still counts as live evidence
    legacy = {**zombie, "slot_fp": "", "is_live_forward": True, "direction": "SELL", "entry_price": 100.5, "sl_price": 101.5}
    view2, sup2 = split_active_slot_rows([legacy], replay, "ACTIVE")
    assert sup2 == 0 and view2[0]["is_live_forward"]


def test_new_ledger_rows_are_stamped_with_the_active_slot_fingerprint(tmp_path):
    db = tmp_path / "nova2.db"
    now = int(time.time())
    rows = sync_and_read_nova_ledger_sync("XAUUSD", "5m", [_sig(now - 3600, "BUY", 1.0, 0.5, "TP_HIT", 1.0)],
                                          db_path=db, slot_fp="FP123")
    assert rows and rows[0]["slot_fp"] == "FP123"


def test_gzip_middleware_is_outermost_and_compresses_large_json():
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.testclient import TestClient

    from app.main import app

    assert app.user_middleware[0].cls is GZipMiddleware  # outermost: compresses the already-redacted body
    assert app.user_middleware[0].kwargs.get("minimum_size") == 1000
    r = TestClient(app).get("/api/market/instruments", headers={"Accept-Encoding": "gzip"})
    if len(r.content) >= 1000:
        assert r.headers.get("content-encoding") == "gzip"


def test_background_warms_are_bounded_and_the_governor_sweeps_soon_after_boot():
    from app.nova import router as R

    assert 1 <= R._bg_warm_semaphore()._value <= 2
    assert R.GOVERNOR_BOOT_DELAY_SEC <= 600.0


def test_governor_registry_fingerprint_tracks_every_decision_relevant_slot_field(monkeypatch):
    import app.nova.engine as E
    from app.nova.daily_accuracy_governor import registry_fingerprint

    base = {"pair_slots": {"XAUUSD|5m": {"engine": "ANTI_GRAVITY_V6_1d31f59", "long_book": [{"family": "A"}]}}, "slots": {}}
    monkeypatch.setattr(E, "load_nova_registry", lambda: base)
    fp1 = registry_fingerprint()
    base["pair_slots"]["XAUUSD|5m"]["engine"] = "V12_GOLD"
    assert registry_fingerprint() != fp1


def test_research_depth_keeps_60_day_5m_native_while_the_chart_default_still_coarsens():
    from app.market.history import resolve_effective_timeframe

    assert resolve_effective_timeframe("5m", "2A")[0] == "15m"  # chart (6,000 cap) unchanged
    assert resolve_effective_timeframe("5m", "2A", 18000)[0] == "5m"
    assert resolve_effective_timeframe("1m", "1H", 18000)[0] == "1m"
    assert resolve_effective_timeframe("1m", "2A", 10**9)[0] != "1m"  # never beyond the research cap


def test_v6_piece_runs_on_any_asset_with_its_own_learning_namespace_only(monkeypatch):
    import app.nova.gold_v6.engine as v6
    from app.nova.anti_gravity_v6 import ANTI_GRAVITY_V6, evaluate_v6_cell_sync, namespace_weights_pack_v6

    import functools

    seen = {}

    @functools.wraps(v6.evaluate_nova_series_sync)  # keeps V6's signature (only arguments V6 knows are forwarded)
    def fake(closed_bars, **kw):
        seen.update(kw)
        return {"signals": [], "xray": {}}

    monkeypatch.setattr(v6, "evaluate_nova_series_sync", fake)
    pack = {"by_tf_spec": {"crypto_btc_leader_brain|5m|A": 1.4, "forex_eurusd_brain|5m|A": 0.7},
            "by_spec": {"crypto_btc_leader_brain|A": 1.3, "gold_xauusd_brain|A": 0.6},
            "by_pair_tf_spec": {"BTC/USDT|5m|A": 1.2, "EURUSD|5m|A": 0.8}}
    sentinel = {"close": [1.0]}
    out = evaluate_v6_cell_sync([], symbol="EURUSD", asset_class="FOREX", nova_tf="5m", adaptive_weights_pack=pack,
                                btc_leader_timeline=sentinel, crypto_sector_timeline=sentinel,
                                paper_outcomes=[{"symbol": "BTC/USDT"}, {"symbol": "EURUSD"}])
    assert out["active_engine"] == ANTI_GRAVITY_V6 and out["learning_namespace"] == "forex_eurusd_brain"
    assert seen["btc_leader_timeline"] is None and seen["crypto_sector_timeline"] is None
    assert seen["adaptive_weights_pack"]["by_tf_spec"] == {"5m|A": 0.7}
    assert seen["adaptive_weights_pack"]["by_spec"] == {}
    assert seen["adaptive_weights_pack"]["by_pair_tf_spec"] == {"EURUSD|5m|A": 0.8}
    assert [p["symbol"] for p in seen["paper_outcomes"]] == ["EURUSD"]
    evaluate_v6_cell_sync([], symbol="SOL/USDT", asset_class="CRYPTO", nova_tf="5m", btc_leader_timeline=sentinel)
    assert seen["btc_leader_timeline"] is sentinel  # crypto keeps its own leader feed
    crypto = namespace_weights_pack_v6(pack, "SOL/USDT", "crypto_major_l1_brain")
    assert crypto["by_tf_spec"] == {} and crypto["by_pair_tf_spec"] == {}


def test_engine_dispatches_a_v6_slot_on_crypto_and_core_override_never_replaces_it(monkeypatch):
    import app.nova.engine as E
    from app.nova.anti_gravity_v6 import ANTI_GRAVITY_V6, v6_slot
    from app.nova.core_override import apply_core_override

    slot = {**v6_slot("BTC/USDT", "CRYPTO", "5m"), "engine": ANTI_GRAVITY_V6, "use_pair_override": True}
    monkeypatch.setattr(E, "get_slot_config", lambda *a, **k: dict(slot))
    import numpy as np

    rng = np.random.default_rng(3)
    px = 60000 + np.cumsum(rng.normal(0, 40, 900))
    bars = [{"time": 1_700_000_000 + 300 * i, "open": float(p), "high": float(p) + 30, "low": float(p) - 30,
             "close": float(p) + rng.normal(0, 5), "volume": 10.0} for i, p in enumerate(px)]
    res = E.evaluate_nova_series_sync(bars, symbol="BTC/USDT", asset_class="CRYPTO", nova_tf="5m", decimals=2)
    assert res["active_engine"] == ANTI_GRAVITY_V6 and res["learning_namespace"] == "crypto_btc_leader_brain"
    assert apply_core_override(dict(slot), "BTC/USDT", "5m") == slot


def test_lookahead_zero_v6_piece_on_crypto_and_fx():
    from tests.test_v12_gold_crypto_isolation import _bars, _decisions
    from app.nova.anti_gravity_v6 import ANTI_GRAVITY_V6, evaluate_v6_cell_sync

    keys = ("bar_ts", "direction", "entry_price", "sl_price", "tp1_price", "specialist", "score")
    for sym, ac, tf, start, step in (("BTC/USDT", "CRYPTO", "15m", 60000.0, 900), ("EURUSD", "FOREX", "1h", 1.08, 3600)):
        bars = _bars(1100, step, start, 11)
        cut = 900
        upto = int(bars[cut - 2]["time"])
        mutated = [dict(b) for b in bars]
        for b in mutated[cut:]:
            b["close"] = round(b["close"] * 1.03, 6)
            b["high"] = round(max(b["high"] * 1.035, b["close"]), 6)
        now = bars[-1]["time"] + 10**6
        a = evaluate_v6_cell_sync(bars, symbol=sym, asset_class=ac, nova_tf=tf, decimals=5, now_ts=now)
        b = evaluate_v6_cell_sync(mutated, symbol=sym, asset_class=ac, nova_tf=tf, decimals=5, now_ts=now)
        assert a["active_engine"] == ANTI_GRAVITY_V6
        assert len(_decisions(a, upto, keys)) >= 10, sym
        assert _decisions(a, upto, keys) == _decisions(b, upto, keys), sym  # no future bar changes a past decision


def test_v12_1_piecewise_registry_pieces_are_valid_and_isolated():
    from app.nova.anti_gravity_v6 import is_v6_slot
    from app.nova.domain_isolation import learning_namespace
    from app.nova.engine import load_nova_registry

    reg = load_nova_registry()
    summ = reg["summary"]["v12_1_piecewise"]
    assert summ["lookahead_violations"] == 0
    for key in summ["adopted_v6"] + summ["upgraded_v12"]:
        sym, tf = key.split("|")
        slot = reg["pair_slots"][key]
        ev = slot["evidence"]
        assert ev["source"].startswith("NOVA_V12_1_PIECEWISE") and ev["lookahead_violations"] == 0
        assert slot["learning_namespace"] == learning_namespace(sym)  # never another domain's brain
        oos, dev = ev["oos_15pct"], ev["dev_validation"]
        assert oos["count"] >= (8 if tf == "4h" else 12) and oos["net_r"] > 0 and oos["profit_factor"] >= 1.15
        assert dev["net_r"] > 0  # no OOS-only luck
        if key in summ["adopted_v6"]:
            assert is_v6_slot(slot)
        else:
            assert slot["core"]["min_agree"] == 1 and slot["core"]["learning_namespace"] == learning_namespace(sym)
    assert not any(k.startswith("XAUUSD|") for k in summ["adopted_v6"] + summ["upgraded_v12"])  # gold: own tournament
