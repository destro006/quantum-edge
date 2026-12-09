"""Gold HARMAN second same-direction position and the agent desk as its own chart engine (tools/more_signals_study.py)."""

import numpy as np

from app.ai import agent_desk as ad
from app.quant import signal_engines as se

H = 3600
W = {"A": 1.0, "B": 1.0}


def _c(eng, d, known, done):
    return {"eng": eng, "dir": d, "known": known, "done": done}


def test_one_position_by_default_two_when_stacked_same_side_only():
    rows = [_c("A", 1, 0, 50 * H), _c("B", 1, 2 * H, 40 * H),   # B confirmed by A: first trade
            _c("A", 1, 10 * H, 60 * H), _c("B", -1, 12 * H, 30 * H)]
    one = se.blend_select(rows, W, 48, 1.5)
    assert [(t["eng"], t["known"]) for t in one] == [("B", 2 * H)]
    two = se.blend_select(rows, W, 48, 1.5, max_open=2)
    # A at 10h (scores 1 + B's same-side 1 = 2) stacks; B SELL at 12h is opposite while longs are open
    assert [(t["eng"], t["known"]) for t in two] == [("B", 2 * H), ("A", 10 * H)]


def test_gold_registry_allows_two_positions_crypto_one():
    se.registry.cache_clear()
    assert int(se.blend_config("GOLD")["max_open_per_pair"]) == 2
    assert int(se.blend_config("CRYPTO").get("max_open_per_pair") or 1) == 1


def test_desk_never_votes_on_itself_and_has_its_own_meta():
    packs = [{"engine": ad.DESK_ENGINE_ID, "supported": True, "signals": [{"direction": "BUY", "entry_ts": 10}]},
             {"engine": "A", "supported": True, "signals": [{"direction": "SELL", "entry_ts": 20}]}]
    assert [e for e, _, _ in ad.council_index(packs)] == ["A"]
    m = ad.desk_engine_meta("GOLD")
    assert m["id"] == ad.DESK_ENGINE_ID and m["label"] == "AJAN" and m["evidence"]["y2025"]["n"] > 0


def test_desk_pack_signals_shape():
    n = 300
    t = np.arange(n, dtype=np.int64) * 4 * H
    x4 = {"t": t, "c": np.full(n, 100.0), "atr": np.full(n, 2.0)}
    rows = [{"known": int(t[250]) + 4 * H, "direction": "SELL", "score": -0.4, "confidence": 41, "outcome": "WIN", "net_r": 1.9, "exit_ts": int(t[260])}]
    s = ad.desk_pack_signals(rows, x4)[0]
    assert s["engine"] == ad.DESK_ENGINE_ID and s["entry_price"] == 100.0
    assert s["stop_loss"] > s["entry_price"] > s["target"]  # SELL plan
    assert s["outcome"] == "WIN" and "SAT" in s["reason_tr"]
