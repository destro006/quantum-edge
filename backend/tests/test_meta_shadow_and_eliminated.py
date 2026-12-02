"""Eliminated-signal layer and the meta-label shadow engine (records and scores every NFI candidate, never trades)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import httpx
import numpy as np
import pytest

from app.market import meta_shadow as ms
from app.quant.nfi_candidates import FEATURE_NAMES, extract_candidates, label_trade
from app.quant.nfi_freqcore_v12 import compute_nfi_from_candles
from tests.nfi_fixtures import nfi_candles

REPO = Path(__file__).resolve().parents[2]


def _arrays() -> dict[str, np.ndarray]:
    bars = nfi_candles(100.0, seed=5, count=900, end_ts=1_795_996_800)
    return compute_nfi_from_candles(bars, timeframe="15m", retired_override=frozenset())


def test_labels_match_the_research_tool() -> None:
    sys.path.insert(0, str(REPO / "tools"))
    import meta_label_research as mlr

    a = _arrays()
    cands = extract_candidates(a, 900, 0.001, from_index=100)
    assert cands
    for c in cands[:40]:
        ref = mlr.label_trade(a, c["t"], c["dir"], c["risk"], 0.001)
        ours = label_trade(a, c["t"], c["dir"], c["risk"], 0.001)
        assert ref is not None and ours is not None
        assert ours[0] == pytest.approx(ref[0]) and ours[1] == ref[1]


def test_shipped_model_matches_the_feature_list_and_scores() -> None:
    m = ms.load_model()
    assert m and m["features"] == list(FEATURE_NAMES)
    assert len(m["coef"]) == len(m["mean"]) == len(m["scale"]) == len(FEATURE_NAMES)
    assert 0.3 <= float(m["threshold"]) <= 0.9
    c = extract_candidates(_arrays(), 900, 0.001, from_index=100)[0]
    p = ms.predict_prob(c["feats"], m)
    assert p is not None and 0.0 < p < 1.0


def test_store_never_rewrites_a_score_and_fills_results(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    row = {"bar_ts": 1, "direction": "SELL", "tag": "S1", "guards": ["DUMP"], "eliminated": True,
           "outcome": "OPEN", "net_r": None, "meta_prob": 0.7, "meta_take": True}
    assert ms.store_candidates_sync("XAUUSD", "1h", [row], "v1", db) == 1
    later = {**row, "outcome": "WIN", "net_r": 0.8, "meta_prob": 0.1}
    assert ms.store_candidates_sync("XAUUSD", "1h", [later], "v1", db) == 0
    rep = ms.report_sync(db)
    assert rep["resolved"] == 1 and rep["eliminated_all"]["count"] == 1
    assert rep["shadow_model_would_take"]["count"] == 1  # the original score (0.7) is kept
    assert rep["eliminated_by_guard"]["XAUUSD"]["DUMP"]["win_rate_pct"] == 100.0


@pytest.mark.asyncio
async def test_eliminated_endpoint_returns_only_blocked_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app

    async def fake(symbol: str, tf: str, range_key: str = "1A") -> dict[str, Any]:
        mk = lambda ts, elim, oc: {"bar_ts": ts, "direction": "SELL", "tag": "S1", "guards": ["DUMP"] if elim else [],  # noqa: E731
                                   "guards_tr": [], "eliminated": elim, "outcome": oc, "net_r": 1.0 if oc == "WIN" else None,
                                   "meta_prob": 0.5, "meta_take": False}
        return {"symbol": "XAUUSD", "timeframe": "1h", "window_start_ts": 100,
                "candidates": [mk(50, True, "WIN"), mk(150, True, "WIN"), mk(160, False, "WIN"), mk(170, True, "OPEN")]}

    monkeypatch.setattr(ms, "candidates_for_chart", fake)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        r = await client.get("/api/signals/eliminated", params={"symbol": "XAUUSD", "timeframe": "1h", "range": "1A"})
    body = r.json()
    assert r.status_code == 200
    assert [c["bar_ts"] for c in body["eliminated"]] == [150, 170]  # in window, blocked only
    assert body["stats"]["would_have_won"] == 1 and body["stats"]["net_r_if_taken"] == 1.0


@pytest.mark.asyncio
async def test_candidates_for_chart_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.market.history as hist

    bars = nfi_candles(100.0, seed=8, count=900, end_ts=1_795_996_800)

    async def fake_history(symbol: str, timeframe: str = "15m", range_key: str = "1A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        return {"effective_timeframe": timeframe, "window_start_ts": int(bars[300]["time"]), "candles": bars, "_all_with_warmup": bars}

    monkeypatch.setattr(hist, "load_deep_chart_history", fake_history)
    pack = await ms.candidates_for_chart("BTC/USDT", "15m", "1A")
    assert pack["candidates"], "fixture produces NFI candidates"
    c = pack["candidates"][0]
    assert set(c) >= {"bar_ts", "direction", "guards", "guards_tr", "eliminated", "outcome", "net_r", "meta_prob", "meta_take"}
    assert any(x["eliminated"] for x in pack["candidates"])
