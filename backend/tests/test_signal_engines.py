"""Extra signal engines: same signals and results as the research tool, valid registry, 2h resampling and the
chart endpoints (per-engine signals, unsupported assets)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

from app.quant import engine_lab as E
from app.quant import signal_engines as se

REPO = Path(__file__).resolve().parents[2]


def _walk(seed: int, n: int = 700, step: int = 3600, start_ts: int = 1_700_000_000 - 1_700_000_000 % 7200) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    px = 100.0
    out = []
    for i in range(n):
        o = px
        px = max(1.0, px * (1.0 + rng.normal(0.0003, 0.012)))
        hi = max(o, px) * (1.0 + abs(rng.normal(0, 0.004)))
        lo = min(o, px) * (1.0 - abs(rng.normal(0, 0.004)))
        out.append({"time": start_ts + i * step, "open": o, "high": hi, "low": lo, "close": px, "volume": 1000.0 + 50 * i % 7})
    return out


def test_shared_families_match_the_strategy_lab() -> None:
    """The app's copies of the older families fire on exactly the bars the research lab used."""
    sys.path.insert(0, str(REPO / "tools"))
    import strategy_lab as lab

    pairs = {"RSI2_PB": lab.f_rsi2_pullback, "CONNORS": lab.f_connors_rsi2, "DONCHIAN": lab.f_donchian,
             "SUPERTREND": lab.f_supertrend, "BB_RANGE": lab.f_bb_range, "CLUCMAY": lab.f_clucmay, "ROUTER": lab.f_regime_router}
    for seed in (1, 2):
        bars = _walk(seed)
        x_app, x_lab = E.indicators(bars), lab.indicators(bars)
        for fam, fn in pairs.items():
            ours, sl_ours = E.FAMILIES[fam][1](x_app)
            ref, sl_ref, _ = fn(x_lab)
            assert sl_ours == sl_ref, fam
            assert np.array_equal(np.asarray(ours)[E.WARMUP:], np.asarray(ref)[E.WARMUP:]), fam


def test_simulate_matches_the_strategy_lab() -> None:
    sys.path.insert(0, str(REPO / "tools"))
    import strategy_lab as lab

    bars = _walk(3)
    x_app, x_lab = E.indicators(bars), lab.indicators(bars)
    sig, sl_atr = E.family_signal(x_app, "CONNORS", (1, -1))
    for name in ("TP0.8", "MA5", "NFI_PART", "TREND"):
        ours = [t for t in E.simulate(x_app, sig, sl_atr, E.EXITS[name], 0.001, 96) if t["resolved"]]
        ref = {t["t"]: t["net_r"] for t in lab.simulate(x_lab, sig, sl_atr, lab.EXIT_BY_NAME[name], 0.001, 96)}
        assert ours
        for t in ours:
            assert t["net_r"] == pytest.approx(ref[t["t"]], abs=1e-9), name


def test_every_new_family_is_causal() -> None:
    """A family's signal on bar i must not change when later bars are added."""
    bars = _walk(4, n=600)
    for fam in E.FAMILIES:
        full = E.FAMILIES[fam][1](E.indicators(bars))[0]
        cut = E.FAMILIES[fam][1](E.indicators(bars[:450]))[0]
        assert np.array_equal(np.asarray(full)[E.WARMUP:450], np.asarray(cut)[E.WARMUP:450]), fam


def test_every_project_and_setting_is_causal() -> None:
    """Every open-source project, at every setting in its grid, gives the same signal on bar i with or without
    the later bars (no repainting / lookahead)."""
    import itertools

    from app.quant.engine_projects import PROJECTS

    bars = _walk(11, n=650)
    x_full, x_cut = E.indicators(bars), E.indicators(bars[:480])
    for fam, (_, fn, grid, _) in PROJECTS.items():
        keys = list(grid)
        for vals in itertools.product(*(grid[k] for k in keys)):
            p = dict(zip(keys, vals))
            full = np.asarray(fn(x_full, p)[0])
            cut = np.asarray(fn(x_cut, p)[0])
            assert np.array_equal(full[E.WARMUP:480], cut[E.WARMUP:480]), (fam, p)


def test_projects_fire_on_a_random_walk() -> None:
    from app.quant.engine_projects import PROJECTS

    x = E.indicators(_walk(12, n=1500))
    for fam, (_, fn, _, default) in PROJECTS.items():
        sig = np.asarray(fn(x, default)[0])
        assert set(np.unique(sig)) <= {-1, 0, 1}, fam
        if fam != "ELLIOT":  # a dip strategy: rare on a gentle walk
            assert np.count_nonzero(sig[E.WARMUP:]) > 0, fam


def test_registry_engines_are_valid_and_passed_the_gate() -> None:
    se.registry.cache_clear()
    assert all(not e.get("blend_only") for e in se.engines())
    for e in se.engines():
        from app.quant.engine_projects import PROJECTS

        assert (e["family"] in E.FAMILIES or e["family"] in PROJECTS) and e["exit"] in E.EXITS and e["side"] in se.SIDES
        if e["family"] in PROJECTS:
            grid = PROJECTS[e["family"]][2]
            assert set(e["params"]) == set(grid) and all(e["params"][k] in grid[k] for k in grid)
        assert e["timeframe"] in se.HISTORY and e["family"] in se.REASON_TR
        ev = e["evidence"]
        assert ev["y2025"]["win"] >= 60 and ev["y2025"]["pf"] >= 1.15
        for y in ("y2024", "y2026"):
            assert ev[y]["win"] >= 57 and ev[y]["pf"] >= 1.05
    assert len({e["id"] for e in se.engines()}) == len(se.engines())


def test_resample_1h_to_2h_keeps_complete_utc_buckets() -> None:
    bars = _walk(5, n=9, start_ts=7200 * 1000 + 3600)  # starts on an odd hour: the first bucket is incomplete
    out = se.resample(bars, 7200)
    assert [b["time"] % 7200 for b in out] == [0] * len(out)
    assert len(out) == 4
    first = out[0]
    src = bars[1:3]
    assert first["open"] == src[0]["open"] and first["close"] == src[1]["close"]
    assert first["high"] == max(b["high"] for b in src) and first["low"] == min(b["low"] for b in src)


ENGINE = {"id": "CONNORS_1H", "family": "CONNORS", "name_tr": "Connors RSI2", "label": "CRSI", "color": "#38BDF8",
          "timeframe": "1h", "exit": "TP0.8", "side": "BUY+SELL", "gold_ok": False,
          "evidence": {"y2024": {"n": 100, "win": 62.0, "pf": 1.2, "net_r": 10.0}}}


@pytest.mark.asyncio
async def test_engine_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    import app.market.signal_ledger as sl
    from app.main import app

    bars = _walk(6, n=900)
    monkeypatch.setattr(se, "registry", lambda *a, **k: {"engines": [ENGINE], "rule_tr": "test"})
    sl._ENGINE_CACHE.clear()

    async def fake_history(symbol: str, timeframe: str = "1h", range_key: str = "3A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        assert timeframe == "1h" and include_warmup_bars >= E.WARMUP
        return {"effective_timeframe": "1h", "candles": bars, "_all_with_warmup": bars}

    monkeypatch.setattr(sl, "load_deep_chart_history", fake_history)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        lst = (await client.get("/api/signals/engines")).json()
        r = (await client.get("/api/signals/engine", params={"symbol": "BTC/USDT", "engine": "CONNORS_1H"})).json()
        fx = (await client.get("/api/signals/engine", params={"symbol": "EURUSD", "engine": "CONNORS_1H"})).json()
        gold = (await client.get("/api/signals/engine", params={"symbol": "XAUUSD", "engine": "CONNORS_1H"})).json()
        bad = (await client.get("/api/signals/engine", params={"symbol": "BTC/USDT", "engine": "NOPE"})).json()
    assert lst["engines"][0]["id"] == "CONNORS_1H" and "hedef" in lst["engines"][0]["exit_tr"]
    assert r["supported"] is True and r["signals"]
    s0 = r["signals"][0]
    assert s0["direction"] in ("BUY", "SELL") and s0["reason_tr"] and s0["entry_ts"] == s0["signal_bar_ts"] + 3600
    d = 1 if s0["direction"] == "BUY" else -1
    assert (s0["entry_price"] - s0["stop_loss"]) * d > 0 and (s0["target"] - s0["entry_price"]) * d > 0
    done = [s for s in r["signals"] if s["outcome"] != "OPEN"]
    assert r["stats"]["count"] == len(done)
    assert all((s["outcome"] == "WIN") == (s["net_r"] > 0) for s in done)
    assert fx["supported"] is False and gold["supported"] is False and bad["supported"] is False


@pytest.mark.asyncio
async def test_gold_daily_engine_uses_the_paxg_proxy_when_gold_history_is_short(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    import app.market.signal_ledger as sl
    from app.main import app

    eng = {**ENGINE, "id": "DONCHIAN_1D", "family": "DONCHIAN", "timeframe": "1d", "exit": "HALF_BE", "gold_ok": True}
    monkeypatch.setattr(se, "registry", lambda *a, **k: {"engines": [eng]})
    sl._ENGINE_CACHE.clear()
    short = _walk(8, n=120, step=86400)
    long = _walk(9, n=700, step=86400)

    async def fake_history(symbol: str, timeframe: str = "1d", range_key: str = "6A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        assert symbol == "XAUUSD" and timeframe == "1d" and include_warmup_bars >= 400
        return {"effective_timeframe": "1d", "candles": short, "_all_with_warmup": short}

    async def fake_proxy(min_bars: int, now_ts: float) -> list[dict[str, Any]]:
        return long

    monkeypatch.setattr(sl, "load_deep_chart_history", fake_history)
    monkeypatch.setattr(se, "gold_daily_proxy", fake_proxy)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r = (await client.get("/api/signals/engine", params={"symbol": "XAUUSD", "engine": "DONCHIAN_1D"})).json()
    assert r["supported"] is True and r["bars"] == 700 and "PAXG" in r["note_tr"]
    assert r["signals"]


def test_confirmations_are_causal_and_need_another_engine() -> None:
    h = 3600
    a = [{"direction": "SELL", "entry_ts": 100 * h}, {"direction": "BUY", "entry_ts": 300 * h}]
    b = [{"direction": "SELL", "entry_ts": 150 * h}, {"direction": "SELL", "entry_ts": 400 * h}]
    c = [{"direction": "SELL", "entry_ts": 160 * h}]
    se.mark_confirmations([("A", a), ("B", b), ("C", c)], 96)
    assert a[0]["confirmed_by"] == []  # B and C came later: they cannot confirm A
    assert b[0]["confirmed_by"] == ["A"]  # A sold 50 h earlier
    assert c[0]["confirmed_by"] == ["A", "B"]
    assert a[1]["confirmed_by"] == [] and b[1]["confirmed_by"] == []  # opposite side / outside the window


@pytest.mark.asyncio
async def test_all_engines_endpoint_marks_confirmations(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    import app.market.signal_ledger as sl
    from app.main import app

    e2 = {**ENGINE, "id": "RSI2_PB_1H", "family": "RSI2_PB", "label": "RSI2"}
    monkeypatch.setattr(se, "registry", lambda *a, **k: {"engines": [ENGINE, e2], "consensus_window_h": 48})
    sl._ENGINE_CACHE.clear()
    bars = _walk(13, n=900)

    async def fake_history(symbol: str, timeframe: str = "1h", range_key: str = "3A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        return {"effective_timeframe": timeframe, "candles": bars, "_all_with_warmup": bars}

    monkeypatch.setattr(sl, "load_deep_chart_history", fake_history)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r = (await client.get("/api/signals/engines/all", params={"symbol": "BTC/USDT"})).json()
    assert r["consensus_window_h"] == 48 and [p["engine"] for p in r["engines"]] == ["CONNORS_1H", "RSI2_PB_1H"]
    sigs = [s for p in r["engines"] for s in p["signals"]]
    assert sigs and all(isinstance(s["confirmed_by"], list) for s in sigs)
    assert all(own not in s["confirmed_by"] for p in r["engines"] for own in [p["engine"]] for s in p["signals"])


@pytest.mark.asyncio
async def test_no_confirmation_marks_when_the_study_did_not_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    import app.market.signal_ledger as sl
    from app.main import app

    monkeypatch.setattr(se, "registry", lambda *a, **k: {"engines": [ENGINE], "consensus_window_h": None})
    sl._ENGINE_CACHE.clear()
    bars = _walk(14, n=900)

    async def fake_history(symbol: str, timeframe: str = "1h", range_key: str = "3A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        return {"effective_timeframe": timeframe, "candles": bars, "_all_with_warmup": bars}

    monkeypatch.setattr(sl, "load_deep_chart_history", fake_history)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r = (await client.get("/api/signals/engines/all", params={"symbol": "BTC/USDT"})).json()
    assert r["consensus_window_h"] is None
    assert all(s["confirmed_by"] == [] for p in r["engines"] for s in p["signals"])



def test_blend_votes_are_weighted_causal_and_one_position_at_a_time() -> None:
    h = 3600
    w = {"A": 1.0, "B": 1.0, "C": 0.5}
    c = [
        {"eng": "A", "dir": -1, "known": 100 * h, "done": 110 * h},  # alone: 1.0 < 1.5 -> skipped
        {"eng": "B", "dir": -1, "known": 120 * h, "done": 200 * h},  # A agreed 20 h earlier: 2.0 -> taken
        {"eng": "C", "dir": -1, "known": 130 * h, "done": 140 * h},  # 0.5+1+1 = 2.5 but the pair is busy until 200 h
        {"eng": "A", "dir": 1, "known": 210 * h, "done": 230 * h},  # B sold within 48 h: 1 - 1 = 0 -> skipped
        {"eng": "C", "dir": 1, "known": 300 * h, "done": None},  # later than everything: nobody votes
    ]
    got = se.blend_select(c, w, 48, 1.5)
    assert [(g["eng"], g["known"]) for g in got] == [("B", 120 * h)]
    assert got[0]["score"] == 2.0 and got[0]["voters"] == [{"engine": "A", "same_side": True}]
    # a later signal never votes for an earlier one
    assert se.blend_select(c[:1] + [{"eng": "B", "dir": -1, "known": 99 * h, "done": 101 * h}], w, 48, 1.5)[0]["eng"] == "A"


@pytest.mark.asyncio
async def test_all_engines_endpoint_returns_the_blend(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    import app.market.signal_ledger as sl
    from app.main import app

    e2 = {**ENGINE, "id": "RSI2_PB_1H", "family": "RSI2_PB", "label": "RSI2"}
    voter = {**ENGINE, "id": "DC_1H", "family": "DONCHIAN", "label": "DC", "blend_only": True}
    reg = {"engines": [ENGINE, e2, voter], "consensus_window_h": None,
           "blend": {"design": "SCORE_0.5", "threshold": 0.5, "window_h": 48, "weights": {"CONNORS_1H": 1.0, "RSI2_PB_1H": 1.0, "DC_1H": 1.0}}}
    monkeypatch.setattr(se, "registry", lambda *a, **k: reg)
    sl._ENGINE_CACHE.clear()
    bars = _walk(15, n=900)

    async def fake_history(symbol: str, timeframe: str = "1h", range_key: str = "3A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        return {"effective_timeframe": timeframe, "candles": bars, "_all_with_warmup": bars}

    monkeypatch.setattr(sl, "load_deep_chart_history", fake_history)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r = (await client.get("/api/signals/engines/all", params={"symbol": "BTC/USDT"})).json()
        lst = (await client.get("/api/signals/engines")).json()
        fx = (await client.get("/api/signals/engines/all", params={"symbol": "EURUSD"})).json()
    assert fx["blend"]["enabled"] is False and "kripto" in fx["blend"]["note_tr"]
    assert [p["engine"] for p in r["engines"]] == ["CONNORS_1H", "RSI2_PB_1H"]  # the voter-only engine is not a chart engine
    # the agent desk is listed under its own name; its signals come only with `desk=true` (chart requests)
    assert [e["id"] for e in lst["engines"]] == ["CONNORS_1H", "RSI2_PB_1H", "AJAN_MASASI"]
    b = r["blend"]
    assert b["enabled"] and b["signals"] and b["stats"]["count"] == sum(1 for s in b["signals"] if s["outcome"] != "OPEN")
    assert all(s["score"] >= 0.5 for s in b["signals"])
    ts = [s["entry_ts"] for s in b["signals"]]
    assert ts == sorted(ts)
    for prev, nxt in zip(b["signals"], b["signals"][1:]):  # one position at a time
        assert prev["exit_ts"] is not None and nxt["entry_ts"] >= prev["exit_ts"]



def test_every_real_registry_engine_runs_end_to_end() -> None:
    """The shipped registry (voter-only engines included): public metadata and signals for each engine."""
    se.registry.cache_clear()
    bars_by_tf = {tf: _walk(16, n=700, step=E.TF_SEC[tf]) for tf in ("1h", "2h", "4h", "1d")}
    for e in se.engines(include_blend_only=True) + se.engines(include_blend_only=True, market="GOLD"):
        meta = se.public_engine(e)
        assert meta["color"].startswith("#") and meta["label"]
        sigs = se.engine_signals(e, bars_by_tf[e["timeframe"]], 0.001)
        assert all(s["exit_ts"] is None or s["exit_ts"] > s["entry_ts"] for s in sigs)
    cfg = se.blend_config()
    if cfg:
        ids = {e["id"] for e in se.engines(include_blend_only=True)}
        assert set(cfg["weights"]) <= ids and cfg["threshold"] > 0



def test_gold_has_its_own_engine_set_and_blend() -> None:
    se.registry.cache_clear()
    if not se.GOLD_REGISTRY_PATH.exists():
        pytest.skip("no gold registry")
    assert se.market_for("XAUUSD") == "GOLD" and se.market_for("BTC/USDT") == "CRYPTO"
    gold = se.engines(market="GOLD")
    assert gold and all(e["id"].startswith("G_") and se.supports(e, "XAUUSD", "COMMODITY") for e in gold)
    assert not any(se.supports(e, "BTC/USDT", "CRYPTO") for e in gold)  # gold research engines stay on gold
    for e in gold:
        ev = e["evidence"]
        assert ev["y2025"]["n"] >= 25 and ev["y2025"]["win"] >= 60 and ev["y2025"]["pf"] >= 1.15
        assert all(ev[y]["n"] >= 15 and ev[y]["win"] >= 57 and ev[y]["pf"] >= 1.05 for y in ("y2024", "y2026"))
    cfg = se.blend_config("GOLD")
    if cfg:
        assert set(cfg["weights"]) <= {e["id"] for e in gold} and cfg["threshold"] > 0


def test_blend_accept_filter_leaves_the_pair_flat() -> None:
    h = 3600
    c = [{"eng": "A", "dir": 1, "known": 100 * h, "done": 300 * h}, {"eng": "B", "dir": 1, "known": 150 * h, "done": 160 * h}]
    w = {"A": 2.0, "B": 2.0}
    assert [g["eng"] for g in se.blend_select(c, w, 48, 1.5)] == ["A"]  # B arrives while A's trade is open
    # a filter that rejects A: the pair stays flat, so B can be taken
    assert [g["eng"] for g in se.blend_select(c, w, 48, 1.5, accept=lambda x: x["eng"] != "A")] == ["B"]
