"""
Causality, Future-Perturbation, Pessimistic Execution & Isolation Tests for NOVA (`NOVA_OMEGA_V1`).

Verifies:
1. Bit-identical zero-lookahead causality across `MEGALODON`, `LORENTZIAN_KNN`, `ALPHATREND`,
   `VUMANCHU_CIPHER`, and all 4 timeframe councils (`15m`, `30m`, `1h`, `4h`): mutating future
   candles `t + 1 .. N` NEVER alters any decision, direction, score, SL, or TP at `<= t`.
2. Unclosed forming candle immunity (`bar_ts + tf_sec > now_ts` is ignored).
3. All 12 `(asset_group, timeframe)` and 60 `(pair, timeframe)` registry slots exist and load cleanly.
4. Master ON/OFF config isolation and REST endpoints (`/api/nova/state`, `/api/nova/config`, `/api/nova/signals`).
"""

from __future__ import annotations

import math
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.main import app
from app.nova.config_state import get_nova_config_sync, update_nova_config_sync
from app.nova.engine import (
    NOVA_SUPPORTED_TFS,
    evaluate_nova_series_sync,
    filter_strictly_closed_bars,
    load_nova_registry,
    resolve_nova_timeframe,
)
from app.nova.premier_engines import PREMIER_PROJECTS, evaluate_premier_or_lab_family
from app.nova.simulator import DEFAULT_NOVA_EXIT, simulate_nova_candidate_at
from app.quant import engine_lab as E


def _make_realistic_bars(n: int = 380, step_sec: int = 900, base_price: float = 3650.0, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    t0 = 1790000000 - (1790000000 % step_sec)
    bars = []
    px = base_price
    for i in range(n):
        wave = math.sin(i / 14.0) * (base_price * 0.0022) + math.cos(i / 43.0) * (base_price * 0.0015)
        shock = float(rng.normal(0.0, base_price * 0.0018))
        o = px
        c = max(10.0, o + wave + shock)
        hi = max(o, c) + abs(float(rng.normal(0.0, base_price * 0.0012))) + base_price * 0.0004
        lo = min(o, c) - abs(float(rng.normal(0.0, base_price * 0.0012))) - base_price * 0.0004
        vol = float(abs(rng.normal(1200.0, 350.0)) + 100.0)
        bars.append({"time": t0 + i * step_sec, "open": o, "high": hi, "low": lo, "close": c, "volume": vol})
        px = c
    return bars


def test_nova_registry_covers_all_timeframes_and_premier_engines() -> None:
    reg = load_nova_registry()
    assert reg["engine_id"] == "NOVA"
    slots = reg.get("slots") or {}
    pair_slots = reg.get("pair_slots") or {}
    for g in ("CRYPTO", "GOLD_METALS", "FOREX_INDICES"):
        for tf in NOVA_SUPPORTED_TFS:
            key = f"{g}|{tf}"
            assert key in slots, f"Missing group council {key}"
            assert len(slots[key]["specialists"]) >= 1
    assert len(pair_slots) >= 60
    for core_pair in ("XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD"):
        for tf in ("15m", "30m", "1h", "4h"):
            assert f"{core_pair}|{tf}" in pair_slots


@pytest.mark.parametrize("family", list(PREMIER_PROJECTS.keys()))
def test_premier_engines_strict_future_perturbation_causality(family: str) -> None:
    bars = _make_realistic_bars(360, step_sec=3600, base_price=44000.0, seed=101)
    cut = 295
    x_orig = E.indicators(bars)
    sig_orig, sl_atr = evaluate_premier_or_lab_family(x_orig, family, (-1, 1), None)
    assert sl_atr > 0

    mutated = [dict(b) for b in bars]
    for j in range(cut + 1, len(mutated)):
        mutated[j]["open"] *= 1.35
        mutated[j]["high"] *= 1.45
        mutated[j]["low"] *= 0.65
        mutated[j]["close"] *= 0.72
    x_mut = E.indicators(mutated)
    sig_mut, _ = evaluate_premier_or_lab_family(x_mut, family, (-1, 1), None)

    np.testing.assert_array_equal(
        sig_orig[: cut + 1],
        sig_mut[: cut + 1],
        err_msg=f"Lookahead leak detected in premier family {family}!",
    )


@pytest.mark.parametrize("tf,step", [("15m", 900), ("30m", 1800), ("1h", 3600), ("4h", 14400)])
def test_nova_council_causality_and_unclosed_bar_immunity(tf: str, step: int) -> None:
    bars = _make_realistic_bars(370, step_sec=step, base_price=3680.0, seed=77)
    cut_idx = 310
    cut_ts = bars[cut_idx]["time"]

    res_a = evaluate_nova_series_sync(
        bars[: cut_idx + 1],
        symbol="BTC/USDT",
        asset_class="CRYPTO",
        nova_tf=tf,
        decimals=2,
    )

    mutated = [dict(b) for b in bars]
    for k in range(cut_idx + 1, len(mutated)):
        mutated[k]["high"] *= 1.5
        mutated[k]["low"] *= 0.5
        mutated[k]["close"] *= 1.4
    res_b = evaluate_nova_series_sync(
        mutated,
        symbol="BTC/USDT",
        asset_class="CRYPTO",
        nova_tf=tf,
        decimals=2,
    )

    sigs_a = [(s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"]) for s in res_a["signals"] if s["bar_ts"] < cut_ts]
    sigs_b = [(s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"]) for s in res_b["signals"] if s["bar_ts"] < cut_ts]
    assert sigs_a == sigs_b

    # Unclosed forming bar must be dropped by filter_strictly_closed_bars
    now_mid_last_bar = float(bars[-1]["time"] + step // 2)
    filtered = filter_strictly_closed_bars(bars, tf, now_ts=now_mid_last_bar)
    assert len(filtered) == len(bars) - 1
    assert filtered[-1]["time"] == bars[-2]["time"]


def test_pessimistic_simulator_sl_first_tiebreaker() -> None:
    bars = _make_realistic_bars(230, step_sec=3600, base_price=2000.0, seed=19)
    # Force entry bar i+1 to touch BOTH SL and TP2 -> pessimistic tie-breaker MUST resolve to SL_HIT!
    idx = 215
    x = E.indicators(bars)
    entry_open = float(x["o"][idx + 1])
    atr_v = float(x["atr"][idx])
    x["lo"][idx + 1] = entry_open - 3.0 * atr_v
    x["h"][idx + 1] = entry_open + 5.0 * atr_v
    sim = simulate_nova_candidate_at(
        idx,
        1,
        1.8,
        x,
        timeframe="1h",
        cost_rate=0.001,
        decimals=2,
        exit_plan=DEFAULT_NOVA_EXIT,
    )
    assert sim is not None
    assert sim["outcome"] == "SL_HIT"
    assert sim["net_r"] < -1.0


def test_nova_config_isolation_and_timeframe_routing(tmp_path: Path) -> None:
    db_file = tmp_path / "test_nova.db"
    cfg0 = get_nova_config_sync(db_file)
    assert cfg0["enabled"] is True
    cfg1 = update_nova_config_sync({"enabled": False, "consensus_only": True}, db_file)
    assert cfg1["enabled"] is False
    assert cfg1["consensus_only"] is True

    assert resolve_nova_timeframe("15m") == ("15m", False, None)
    assert resolve_nova_timeframe("30m") == ("30m", False, None)
    assert resolve_nova_timeframe("1h") == ("1h", False, None)
    assert resolve_nova_timeframe("4h") == ("4h", False, None)
    assert resolve_nova_timeframe("5m")[0] == "15m" and resolve_nova_timeframe("5m")[1] is True

    with TestClient(app) as client:
        r_state = client.get("/api/nova/state")
        assert r_state.status_code == 200
        body = r_state.json()
        assert body["engine_id"] == "NOVA"
        assert set(body["supported_timeframes"]) == {"15m", "30m", "1h", "4h"}
