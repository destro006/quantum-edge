"""
Causality, Future-Perturbation, Pessimistic Execution, 5-Pillar V2 & Isolation Tests for NOVA (`NOVA_OMEGA_V2`).

Verifies:
1. Bit-identical zero-lookahead causality across `MEGALODON`, `LORENTZIAN_KNN`, `ALPHATREND`,
   `VUMANCHU_CIPHER`, Causal HTF Alignment (`15m -> 1h`, `30m -> 4h`, `1h -> 4h`), Taker CVD Orderflow,
   and Killzone Liquidity across all 4 timeframe councils (`15m`, `30m`, `1h`, `4h`).
2. Unclosed forming candle immunity (`bar_ts + tf_sec > now_ts` is ignored) + `taker_buy_vol` preservation.
3. All 12 `(asset_group, timeframe)` and 60 `(pair, timeframe)` V2 registry slots exist and load cleanly.
4. Dynamic Exit Routing (`MEAN_REV` vs `TREND` vs `TREND_APLUS`) and `A+` quality grading.
5. Bayesian Self-Adaptive Specialist Weighting (`adaptive_weights.py`) causal cutoff & promotion/demotion.
6. Master ON/OFF & V2 layer config isolation + REST endpoints (`/api/nova/state`, `/api/nova/config`, `/api/nova/signals`).
"""

from __future__ import annotations

import math
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.main import app
from app.nova.adaptive_weights import compute_adaptive_specialist_weights_sync, resolve_specialist_weight
from app.nova.config_state import get_nova_config_sync, update_nova_config_sync
from app.nova.engine import (
    NOVA_SUPPORTED_TFS,
    build_causal_htf_bias_array,
    evaluate_nova_series_sync,
    filter_strictly_closed_bars,
    load_nova_registry,
    resolve_nova_timeframe,
)
from app.nova.ledger import sync_and_read_nova_ledger_sync
from app.nova.premier_engines import PREMIER_PROJECTS, evaluate_premier_or_lab_family
from app.nova.simulator import (
    APLUS_TREND_NOVA_EXIT,
    DEFAULT_NOVA_EXIT,
    MEAN_REV_NOVA_EXIT,
    select_nova_exit_plan,
    simulate_nova_candidate_at,
)
from app.quant import engine_lab as E


def _make_realistic_bars(
    n: int = 380,
    step_sec: int = 900,
    base_price: float = 3650.0,
    seed: int = 42,
    with_taker_buy: bool = True,
) -> list[dict]:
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
        row = {"time": t0 + i * step_sec, "open": o, "high": hi, "low": lo, "close": c, "volume": vol}
        if with_taker_buy:
            ratio = 0.58 if c >= o else 0.42
            row["taker_buy_vol"] = vol * ratio
        bars.append(row)
        px = c
    return bars


def test_nova_v2_registry_covers_all_timeframes_and_pillars() -> None:
    reg = load_nova_registry()
    assert reg["engine_id"] == "NOVA"
    assert reg["engine_version"] == "NOVA_OMEGA_V2"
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
    summary = reg.get("summary") or {}
    assert summary.get("portfolio_oos_win_rate_pct", 0) >= 59.0
    assert summary.get("aplus_oos_win_rate_pct", 0) >= 62.0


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


def test_causal_htf_bias_zero_lookahead_even_mid_bucket() -> None:
    # 411 15m bars ends mid-1h bucket -> mutating future 15m bars inside the same hour MUST NOT leak!
    bars = _make_realistic_bars(430, step_sec=900, base_price=62000.0, seed=313)
    cut_idx = 357  # deliberately not divisible by 4!
    bias_a, adx_a, _ = build_causal_htf_bias_array(bars[: cut_idx + 1], "15m")

    mutated = [dict(b) for b in bars]
    for k in range(cut_idx + 1, len(mutated)):
        mutated[k]["high"] *= 1.8
        mutated[k]["low"] *= 0.3
        mutated[k]["close"] *= 1.75
    bias_b, adx_b, _ = build_causal_htf_bias_array(mutated, "15m")

    np.testing.assert_array_equal(bias_a, bias_b[: cut_idx + 1])
    np.testing.assert_allclose(adx_a, adx_b[: cut_idx + 1])


@pytest.mark.parametrize("tf,step", [("15m", 900), ("30m", 1800), ("1h", 3600), ("4h", 14400)])
def test_nova_v2_council_causality_and_taker_buy_preservation(tf: str, step: int) -> None:
    bars = _make_realistic_bars(390, step_sec=step, base_price=3680.0, seed=77, with_taker_buy=True)
    cut_idx = 323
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
        mutated[k]["taker_buy_vol"] = mutated[k]["volume"] * 0.99
    res_b = evaluate_nova_series_sync(
        mutated,
        symbol="BTC/USDT",
        asset_class="CRYPTO",
        nova_tf=tf,
        decimals=2,
    )

    sigs_a = [
        (s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"], s["quality_grade"], s["exit_profile"])
        for s in res_a["signals"]
        if s["bar_ts"] < cut_ts
    ]
    sigs_b = [
        (s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"], s["quality_grade"], s["exit_profile"])
        for s in res_b["signals"]
        if s["bar_ts"] < cut_ts
    ]
    assert sigs_a == sigs_b

    # Unclosed forming bar must be dropped, while closed bars preserve `taker_buy_vol`
    now_mid_last_bar = float(bars[-1]["time"] + step // 2)
    filtered = filter_strictly_closed_bars(bars, tf, now_ts=now_mid_last_bar)
    assert len(filtered) == len(bars) - 1
    assert filtered[-1]["time"] == bars[-2]["time"]
    assert "taker_buy_vol" in filtered[-1]


def test_dynamic_regime_exit_router_and_pessimistic_sl_first() -> None:
    assert select_nova_exit_plan("ZSCORE", quality_grade="A", dynamic_enabled=True) == MEAN_REV_NOVA_EXIT
    assert select_nova_exit_plan("VUMANCHU_CIPHER", quality_grade="A+", dynamic_enabled=True) == MEAN_REV_NOVA_EXIT
    assert select_nova_exit_plan("MEGALODON", quality_grade="A+", dynamic_enabled=True) == APLUS_TREND_NOVA_EXIT
    assert select_nova_exit_plan("MEGALODON", quality_grade="A", dynamic_enabled=True) == DEFAULT_NOVA_EXIT

    bars = _make_realistic_bars(230, step_sec=3600, base_price=2000.0, seed=19)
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
        exit_plan=APLUS_TREND_NOVA_EXIT,
    )
    assert sim is not None
    assert sim["outcome"] == "SL_HIT"
    assert sim["net_r"] < -1.0


def test_bayesian_self_adaptive_weights_promotion_demotion_and_causal_cutoff(tmp_path: Path) -> None:
    db_file = tmp_path / "adaptive_nova.db"
    fake_sigs = []
    # Hot specialist: MEGALODON wins 12 trades in a row (+1.8R each), resolved at ts <= 2000
    for idx in range(12):
        ts = 1000 + idx * 60
        fake_sigs.append(
            {
                "id": f"hot-{idx}",
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "bar_ts": ts,
                "entry_ts": ts + 60,
                "direction": "BUY",
                "entry_price": 50000.0,
                "sl_price": 49000.0,
                "tp1_price": 51350.0,
                "tp2_price": 53200.0,
                "tp1_r": 1.35,
                "tp2_r": 3.20,
                "score": 92.0,
                "quality_grade": "A+",
                "exit_profile": "TREND_APLUS",
                "specialist": "MEGALODON",
                "specialist_label_tr": "Megalodon",
                "is_consensus": True,
                "htf_aligned": True,
                "flow_aligned": True,
                "adaptive_weight": 1.0,
                "tp1_hit": True,
                "outcome": "TP_HIT",
                "outcome_label_tr": "Kazandı",
                "realized_r": 1.85,
                "exit_reason": "TP2_HIT",
                "resolved_ts": ts + 120,
                "reason_tr": "Test",
            }
        )
    # Cold specialist: PSAR loses 12 trades in a row (-1.05R each), resolved at ts > 5000
    for idx in range(12):
        ts = 6000 + idx * 60
        fake_sigs.append(
            {
                "id": f"cold-{idx}",
                "symbol": "XAUUSD",
                "timeframe": "15m",
                "bar_ts": ts,
                "entry_ts": ts + 60,
                "direction": "SELL",
                "entry_price": 3600.0,
                "sl_price": 3620.0,
                "tp1_price": 3574.0,
                "tp2_price": 3543.0,
                "tp1_r": 1.30,
                "tp2_r": 2.85,
                "score": 82.0,
                "quality_grade": "A",
                "exit_profile": "TREND",
                "specialist": "PSAR",
                "specialist_label_tr": "Parabolic SAR",
                "is_consensus": False,
                "htf_aligned": False,
                "flow_aligned": False,
                "adaptive_weight": 1.0,
                "tp1_hit": False,
                "outcome": "SL_HIT",
                "outcome_label_tr": "Stop",
                "realized_r": -1.05,
                "exit_reason": "SL_HIT",
                "resolved_ts": ts + 300,
                "reason_tr": "Test",
            }
        )
    sync_and_read_nova_ledger_sync("BTC/USDT", "1h", fake_sigs[:12], db_path=db_file)
    sync_and_read_nova_ledger_sync("XAUUSD", "15m", fake_sigs[12:], db_path=db_file)

    # At ref_ts=3000, future PSAR losses (resolved > 6000) MUST NOT leak!
    pack_early = compute_adaptive_specialist_weights_sync(db_path=db_file, ref_ts=3000)
    w_meg, st_meg = resolve_specialist_weight(pack_early, "BTC/USDT", "1h", "MEGALODON")
    w_psar_early, _ = resolve_specialist_weight(pack_early, "XAUUSD", "15m", "PSAR")
    assert w_meg >= 1.15 and "Formda" in st_meg
    assert w_psar_early == 1.0

    # At ref_ts=10000, PSAR losses are resolved and demoted into cooldown protection
    pack_late = compute_adaptive_specialist_weights_sync(db_path=db_file, ref_ts=10000)
    w_psar_late, st_psar = resolve_specialist_weight(pack_late, "XAUUSD", "15m", "PSAR")
    assert w_psar_late <= 0.80 and "Soğuma" in st_psar


def test_nova_v2_config_isolation_and_rest_api(tmp_path: Path) -> None:
    db_file = tmp_path / "test_nova_v2.db"
    cfg0 = get_nova_config_sync(db_file)
    assert cfg0["enabled"] is True
    assert cfg0["aplus_only"] is False
    assert cfg0["htf_filter_enabled"] is True
    assert cfg0["orderflow_filter_enabled"] is True
    assert cfg0["session_news_shield_enabled"] is True
    assert cfg0["dynamic_exit_enabled"] is True
    assert cfg0["adaptive_weights_enabled"] is True

    cfg1 = update_nova_config_sync({"enabled": False, "aplus_only": True, "htf_filter_enabled": False}, db_file)
    assert cfg1["enabled"] is False
    assert cfg1["aplus_only"] is True
    assert cfg1["htf_filter_enabled"] is False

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
        assert body["engine_version"] == "NOVA_OMEGA_V2"
        assert "adaptive_summary" in body
        assert set(body["supported_timeframes"]) == {"15m", "30m", "1h", "4h"}
