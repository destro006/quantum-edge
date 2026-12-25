"""
NOVA_V9_1_SURGICAL_PATCH regression tests:
  - XAUUSD 5m / 15m / 30m / 4h are back on the pre-V9 (V8) councils unless a V9.1 candidate passed the hard
    non-regression gate on OOS; XAUUSD 1h / 1m and the winning crypto cells are never overwritten;
  - the promotion gate blocks high-WR / negative-R traps and starved candidates;
  - /api/brain/state always carries a structured `scorecard` (never None);
  - the vectorized NFI rolling helpers are bit-identical to the per-bar loops they replaced;
  - the V9.1 wide-runner exit flag exists.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

REG_PATH = Path(__file__).resolve().parents[1] / "app" / "nova" / "nova_registry.json"
FIXTURE = Path(__file__).parent / "fixtures" / "xau_pre_v9_slots.json"
RESTORED = ("XAUUSD|5m", "XAUUSD|15m", "XAUUSD|30m", "XAUUSD|4h")


def _strip(slot: dict[str, Any]) -> dict[str, Any]:
    return {k: slot.get(k) for k in ("long_book", "short_book", "dna_features")}


def test_xauusd_restored_cells_never_degrade_below_pre_v9_baseline() -> None:
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for k in RESTORED:
        slot = reg["pair_slots"][k]
        ev = slot.get("evidence") or {}
        if str(ev.get("source", "")).startswith("NOVA_V9_1_SURGICAL"):
            # replaced only through the gate: strictly better than the restored baseline on OOS net R AND PF
            c, b = ev["oos_15pct"], ev["oos_15pct_baseline"]
            assert c["net_r"] > b["net_r"] and c["profit_factor"] > b["profit_factor"], k
            assert c["profit_factor"] >= 1.25 and c["net_r"] > 0 and c["count"] >= max(10, int(0.6 * b["count"])), k
            assert not (slot.get("dna_features") or {}).get("v9_magnet_exit"), k
        elif slot.get("engine") == "V12_3_GOLD_PRO":
            # V12.3 GoldPro pick on the 70 / 30 split (rules + evidence checked in test_gold_pro_v12_3)
            assert str(ev.get("source", "")).startswith("NOVA_V12_3_GOLD_PRO"), k
        elif slot.get("engine") == "V12_GOLD":
            # V12.1 gold tournament pick (rules + evidence checked in test_v12_gold_crypto_isolation)
            assert str(ev.get("source", "")).startswith("NOVA_V12_1_GOLD_TOURNAMENT"), k
        else:
            assert _strip(slot) == _strip(fx["pair_slots"][k]), f"{k} is not the pre-V9 baseline"
            assert not (slot.get("dna_features") or {}).get("v9_macro_gate"), k


def test_protected_winning_cells_are_not_overwritten_by_v9_1() -> None:
    from nova_v9_1_surgical import PROTECTED

    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    for k in PROTECTED:
        src = str(((reg["pair_slots"].get(k) or {}).get("evidence") or {}).get("source", ""))
        assert not src.startswith("NOVA_V9_1_SURGICAL"), k
    assert "XAUUSD|1h" in PROTECTED and "XAUUSD|1m" in PROTECTED
    assert not (reg["pair_slots"]["XAUUSD|1h"].get("dna_features") or {})


def test_promotion_gate_blocks_expectancy_traps_and_starvation() -> None:
    from nova_v9_1_surgical import passes_gate, rstats

    base = {"count": 40, "net_r": -0.3, "profit_factor": 0.98}
    # 71 % WR, small wins (0.41R) and full losses (1.04R): the BTC/USDT 4h trap
    trap = [{"outcome": "TP_HIT", "realized_r": 0.41}] * 27 + [{"outcome": "SL_HIT", "realized_r": -1.04}] * 11
    st = rstats(trap)
    assert st["win_rate_pct"] > 70 and st["net_r"] < 0 and "EXPECTANCY_TRAP" in st["flags"]
    assert st["avg_win_r"] == 0.41 and st["avg_loss_r"] == 1.04 and st["break_even_wr_pct"] > st["win_rate_pct"]
    assert passes_gate(st, base)[0] is False
    starved = rstats([{"outcome": "TP_HIT", "realized_r": 1.5}] * 6 + [{"outcome": "SL_HIT", "realized_r": -1.0}] * 2)
    assert passes_gate(starved, base)[0] is False  # 8 signals < max(10, 60 % of 40)
    good = rstats([{"outcome": "TP_HIT", "realized_r": 1.1}] * 20 + [{"outcome": "SL_HIT", "realized_r": -1.0}] * 12)
    assert passes_gate(good, base)[0] is True
    assert "NEEDS_OPTIMIZATION" in good["flags"]  # 62.5 % < 70 %: honest flag even when promotable


def test_brain_state_scorecard_is_never_none(monkeypatch: Any) -> None:
    from app.brain.meta_learner import brain_service

    st = brain_service.build_brain_state()
    assert isinstance(st["scorecard"], dict) and st["scorecard"]["persistent"] is True
    assert st["scorecard"] == st["forward_test_scorecard"]
    for k in ("total_trades", "win_rate_pct", "net_r", "profit_factor", "avg_win_r", "avg_loss_r", "started_at"):
        assert k in st["scorecard"], k

    def boom() -> dict[str, Any]:
        raise RuntimeError("summary broke")

    monkeypatch.setattr(brain_service.scorecard, "summary", boom)
    st2 = brain_service.build_brain_state()
    assert isinstance(st2["scorecard"], dict) and "total_trades" in st2["scorecard"]


def _loop_reference(arr: np.ndarray, length: int, kind: str) -> np.ndarray:
    n = len(arr)
    out = np.zeros(n)
    for i in range(n):
        s = max(0, i - length + 1)
        w = arr[s : i + 1]
        if kind == "std":
            out[i] = float(np.std(w)) if i - s >= 1 else 0.0
        elif kind == "max":
            out[i] = float(np.max(w))
        elif kind == "min":
            out[i] = float(np.min(w))
        else:
            out[i] = float(np.sum(w)) / len(w)
    return out


def test_vectorized_rolling_helpers_match_the_per_bar_loops() -> None:
    from app.quant import nfi_freqcore_v12 as N

    rng = np.random.default_rng(4)
    for n in (0, 1, 3, 50, 700):
        a = np.cumsum(rng.normal(size=n)) + 50
        for L in (1, 2, 14, 48, 200):
            assert np.array_equal(N._rolling_std(a, L), _loop_reference(a, L, "std"))
            assert np.array_equal(N._rolling_max(a, L), _loop_reference(a, L, "max"))
            assert np.array_equal(N._rolling_min(a, L), _loop_reference(a, L, "min"))
            assert np.allclose(N._rolling_mean(a, L), _loop_reference(a, L, "mean"), rtol=0, atol=1e-9)


def test_wide_runner_exit_flag_is_registered() -> None:
    from app.nova.engine import resolve_omni_features

    assert resolve_omni_features("CRYPTO_MAJOR", {"v9_wide_runner": True})["v9_wide_runner"] is True
    assert resolve_omni_features("CRYPTO_MAJOR")["v9_wide_runner"] is False
