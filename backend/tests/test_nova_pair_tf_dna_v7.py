"""
NOVA_PAIR_TF_DNA_V7:
  - version tag and per-version ledger isolation;
  - the three new causal specialists (truncating the series never changes an earlier signal);
  - V7 exits: early fee-covered breakeven (from bar k+1, nets about +be_buffer_r), stale de-risk exit,
    default plans unchanged (no regression for gold / TradFi);
  - dual-regime router vetoes;
  - a registry slot's `dna_features` reach the engine; deployed DNA slots carry honest walk-forward evidence.
"""

from __future__ import annotations

from dataclasses import replace
import json
from typing import Any

import numpy as np

from app.nova import NOVA_ENGINE_VERSION
from app.nova import engine as EN
from app.nova.premier_engines import PREMIER_PROJECTS, evaluate_premier_or_lab_family
from app.nova.simulator import (
    CRYPTO_ASYMMETRIC_TREND_EXIT,
    DEFAULT_NOVA_EXIT,
    MEAN_REV_FAMILIES,
    simulate_nova_candidate_at,
)
from app.quant import engine_lab as E

from tests.test_nova_hardening_and_learning import _build_deterministic_wave_bars


def test_engine_version_is_v7() -> None:
    assert NOVA_ENGINE_VERSION == "NOVA_UNIFIED_HORIZON_BRAIN_V9"


def _noisy_bars(n: int = 900, seed: int = 7) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    px = 100.0
    out = []
    for i in range(n):
        r = rng.normal(0, 0.004) + (0.02 if i % 97 == 0 else 0.0) - (0.025 if i % 131 == 0 else 0.0)
        o = px
        c = px * (1 + r)
        h = max(o, c) * (1 + abs(rng.normal(0, 0.002)))
        lo = min(o, c) * (1 - abs(rng.normal(0, 0.002)))
        out.append({"time": 1_790_000_000 + i * 300, "open": o, "high": h, "low": lo, "close": c,
                    "volume": float(1000 + rng.integers(0, 1500)), "synthetic": False})
        px = c
    return out


def test_new_specialists_are_registered_and_causal() -> None:
    bars = _noisy_bars()
    x_full = E.indicators(bars)
    x_cut = E.indicators(bars[:650])
    fired = 0
    for fam in ("NFI_DIP_ABSORPTION", "MACD_BB_INFLECTION", "SMT_RS_MOMENTUM"):
        assert fam in PREMIER_PROJECTS
        s_full, sl = evaluate_premier_or_lab_family(x_full, fam)
        s_cut, _ = evaluate_premier_or_lab_family(x_cut, fam)
        assert sl > 1.0
        assert np.array_equal(s_full[:650], s_cut), fam  # zero lookahead
        fired += int(np.count_nonzero(s_full))
    assert fired > 0
    assert "NFI_DIP_ABSORPTION" in MEAN_REV_FAMILIES and "MACD_BB_INFLECTION" in MEAN_REV_FAMILIES
    assert "SMT_RS_MOMENTUM" not in MEAN_REV_FAMILIES


def _path_x(path: list[tuple[float, float, float, float]], atr: float = 1.0) -> dict[str, np.ndarray]:
    warm = 220
    rows = [(100.0, 100.2, 99.8, 100.0)] * warm + path
    o = np.array([r[0] for r in rows]); h = np.array([r[1] for r in rows])
    lo = np.array([r[2] for r in rows]); c = np.array([r[3] for r in rows])
    return {"t": np.arange(len(rows), dtype=np.int64) * 3600, "o": o, "h": h, "lo": lo, "c": c,
            "atr": np.full(len(rows), atr)}


def test_early_breakeven_arms_from_next_bar_and_nets_the_buffer() -> None:
    # signal at bar 219, fill at bar 220 open (100); risk = 1.75 * 1.15 * 1.0 ≈ 2.01 on 1h
    path = [(100.0, 101.3, 99.9, 101.0),   # bar 220: MFE ≈ 0.65R -> BE arms for bar 221
            (101.0, 101.1, 99.0, 99.2),    # bar 221: falls through entry -> fee-covered BE stop
            ] + [(99.2, 99.4, 99.0, 99.2)] * 40
    x = _path_x(path)
    plan = replace(CRYPTO_ASYMMETRIC_TREND_EXIT, be_trigger_r=0.60, be_buffer_r=0.06)
    on = simulate_nova_candidate_at(219, 1, 1.75, x, timeframe="1h", cost_rate=0.001, decimals=4, exit_plan=plan, warmup_bars=210)
    off = simulate_nova_candidate_at(219, 1, 1.75, x, timeframe="1h", cost_rate=0.001, decimals=4,
                                     exit_plan=CRYPTO_ASYMMETRIC_TREND_EXIT, warmup_bars=210)
    assert on is not None and off is not None
    assert on["exit_reason"] == "BE_FEE_LOCK_HIT" and on["exit_bar_idx"] == 221
    assert abs(on["net_r"] - 0.06) < 0.02
    assert off["exit_reason"] != "BE_FEE_LOCK_HIT" and off["net_r"] < on["net_r"]


def test_early_breakeven_never_protects_the_trigger_bar_itself() -> None:
    # MFE 0.65R and a stop-out on the same bar: the stop-loss is checked first, so this is a full loss
    path = [(100.0, 101.3, 97.0, 97.5)] + [(97.5, 97.6, 97.4, 97.5)] * 40
    x = _path_x(path)
    plan = replace(CRYPTO_ASYMMETRIC_TREND_EXIT, be_trigger_r=0.60)
    sim = simulate_nova_candidate_at(219, 1, 1.75, x, timeframe="1h", cost_rate=0.001, decimals=4, exit_plan=plan, warmup_bars=210)
    assert sim is not None and sim["exit_reason"] == "SL_HIT" and sim["net_r"] < -0.95


def test_stale_derisk_closes_a_dead_trade_with_adverse_momentum() -> None:
    path = [(100.0, 100.3, 99.7, 100.0)] * 12 + [(100.0, 100.05, 99.3, 99.4)] * 30
    x = _path_x(path)
    plan = replace(CRYPTO_ASYMMETRIC_TREND_EXIT, stale_frac=0.42, stale_min_r=0.38)
    sim = simulate_nova_candidate_at(219, 1, 1.75, x, timeframe="1h", cost_rate=0.001, decimals=4, exit_plan=plan, warmup_bars=210)
    assert sim is not None and sim["exit_reason"] == "STALE_DERISK_EXIT"
    assert sim["bars_held"] >= int(np.ceil(0.42 * 30))
    assert -1.0 < sim["net_r"] < 0.0


def test_default_plans_keep_v7_extras_off() -> None:
    for plan in (DEFAULT_NOVA_EXIT, CRYPTO_ASYMMETRIC_TREND_EXIT):
        assert plan.be_trigger_r == 0.0 and plan.stale_frac == 0.0


def test_regime_router_vetoes() -> None:
    c = np.linspace(100, 110, 120)
    reg = EN.compute_dna_regime_arrays(c, c + 0.1, c - 0.1)
    i = 110
    assert reg["er"][i] > 0.9 and reg["rng_pct"][i] > 0.9
    kw = dict(pdi=30.0, mdi=10.0, is_squeeze=False)
    assert EN.dna_regime_veto_code(reg, i, 1, is_mean_rev=False, adx_val=30.0, **kw) == ""
    assert EN.dna_regime_veto_code(reg, i, 1, is_mean_rev=False, adx_val=15.0, **kw) == "DNA_TREND_REGIME_MISSING"
    assert EN.dna_regime_veto_code(reg, i, 1, is_mean_rev=True, adx_val=15.0, **kw) == "DNA_RANGE_EDGE_MISSING"
    assert EN.dna_regime_veto_code(reg, i, 1, is_mean_rev=False, adx_val=30.0, pdi=10.0, mdi=45.0, is_squeeze=False) == "DNA_DI_OUTLIER"
    mid = {"er": np.zeros(5), "acf1": np.zeros(5), "rng_pct": np.full(5, 0.5)}
    assert EN.dna_regime_veto_code(mid, 2, -1, is_mean_rev=True, adx_val=15.0, **kw) == "DNA_MID_RANGE_CHOP"
    assert EN.dna_regime_veto_code(mid, 2, -1, is_mean_rev=False, adx_val=15.0, pdi=30.0, mdi=10.0, is_squeeze=True) == ""
    for code in ("DNA_TREND_REGIME_MISSING", "DNA_RANGE_EDGE_MISSING", "DNA_MID_RANGE_CHOP", "DNA_DI_OUTLIER"):
        assert EN.DNA_VETO_LABELS_TR[code]


def test_slot_dna_features_reach_the_engine(monkeypatch: Any) -> None:
    bars = _build_deterministic_wave_bars(n=700, tf_sec=900)
    reg = json.loads(EN.REGISTRY_PATH.read_text(encoding="utf-8"))
    base = EN.get_slot_config("BTC/USDT", "CRYPTO", "15m")
    seen: list[dict[str, bool]] = []
    real = EN.resolve_omni_features

    def _spy(profile: str, overrides: Any = None) -> dict[str, bool]:
        out = real(profile, overrides)
        seen.append(out)
        return out

    reg["pair_slots"]["BTC/USDT|15m"] = {**base, "use_pair_override": True,
                                         "dna_features": {"dna_regime_router": True, "dna_early_be": True}}
    monkeypatch.setattr(EN, "load_nova_registry", lambda: reg)
    monkeypatch.setattr(EN, "resolve_omni_features", _spy)
    EN.evaluate_nova_series_sync(bars, symbol="BTC/USDT", asset_class="CRYPTO", nova_tf="15m", decimals=2)
    assert seen and seen[-1]["dna_regime_router"] and seen[-1]["dna_early_be"] and not seen[-1]["dna_stale_derisk"]


def test_deployed_dna_slots_carry_walk_forward_evidence() -> None:
    reg = json.loads(EN.REGISTRY_PATH.read_text(encoding="utf-8"))
    assert reg["engine_version"] in ("NOVA_UNIFIED_HORIZON_BRAIN_V9", "NOVA_STRUCTURAL_ALPHA_V8", "NOVA_PAIR_TF_DNA_V7", "NOVA_CORTEX_V5")
    for key, slot in reg["pair_slots"].items():
        ev = slot.get("evidence") or {}
        if ev.get("source") != "NOVA_PAIR_TF_DNA_V7_WF_45_25_30_TRAIN_VAL_SELECT_HOLDOUT_ONCE":
            continue
        sym, tf = key.split("|")
        assert slot["use_pair_override"] is True
        assert slot["council_title_tr"].startswith(f"{sym} · ") and "Özel DNA Konseyi (" in slot["council_title_tr"]
        h, hi = ev["holdout"], ev["incumbent_holdout"]
        assert h["count"] >= 8 and h["net_r"] > 0 and h["profit_factor"] >= 1.05 and h["net_r"] >= hi["net_r"]
        assert ev["val_ts"] < ev["hold_ts"] <= int(slot["calibration_cutoff_ts"])


def test_dna_slot_cutoff_drives_the_oos_split(monkeypatch: Any) -> None:
    """Bars a V7 slot's holdout gate already saw are never shown as out-of-sample for that slot."""
    import asyncio

    from app.nova import router as R

    bars = _build_deterministic_wave_bars(n=420, tf_sec=900, base_ts=1_797_600_000)  # straddles the global cutoff
    reg = json.loads(EN.REGISTRY_PATH.read_text(encoding="utf-8"))
    base = EN.get_slot_config("XAUUSD", "GOLD_METALS", "15m")
    reg["pair_slots"]["XAUUSD|15m"] = {**base, "use_pair_override": True, "calibration_cutoff_ts": 2_000_000_000}

    async def _loader(symbol: str, nova_tf: str, now_ts: float, **_kw: Any) -> list[dict[str, Any]]:
        return bars

    monkeypatch.setattr(EN, "load_nova_registry", lambda: reg)
    monkeypatch.setattr(R, "load_nova_registry", lambda: reg)
    monkeypatch.setattr(R, "load_native_closed_bars_for_nova", _loader)
    R.invalidate_nova_eval_cache()
    pack = asyncio.run(R.get_nova_signals(symbol="XAUUSD", timeframe="15m", range_key="1A"))
    R.invalidate_nova_eval_cache()
    assert pack["calibration_cutoff_ts"] == 2_000_000_000
    assert all(not s["is_oos"] for s in pack["signals"])
    assert pack["accuracy_pct"] is None


def test_xauusd_changes_only_through_the_walk_forward_protocol() -> None:
    """
    V7 froze gold; V8 repaired gold intraday cells through its holdout gate. V9 re-selects every cell (gold included,
    XAUUSD 1h no longer exempt) with the 4-fold anchored purged walk-forward on the first 85 % only. A gold slot may
    therefore differ from V8 only when it carries V9 protocol evidence; no gold slot carries the V7 crypto DNA switches.
    """
    import json
    from pathlib import Path

    reg = json.loads((Path(__file__).resolve().parents[1] / "app" / "nova" / "nova_registry.json").read_text())
    assert not any(k.startswith("XAUUSD") for k in reg["summary"]["dna_v7"]["deployed"])
    v9 = (reg["summary"].get("unified_horizon_v9") or {}).get("recipes") or {}
    for k, slot in reg["pair_slots"].items():
        if not k.startswith("XAUUSD|"):
            continue
        f = slot.get("dna_features") or {}
        assert not f.get("dna_regime_router") and not f.get("dna_stale_derisk"), k
        ev = slot.get("evidence") or {}
        if str(ev.get("source", "")).startswith("NOVA_UNIFIED_HORIZON_BRAIN_V9"):
            assert ev["recipe"] == v9.get(k), k
            assert ev["cut_ts"] == slot["calibration_cutoff_ts"] < ev["last_ts"], k
            fams = {b["family"] for b in slot["long_book"] + slot["short_book"]}
            if ev["recipe"] in ("PAIR_V8", "HORIZON", "HORIZON_STD_EXIT") and k.split("|")[1] in ("1m", "10m", "15m"):
                assert not fams & {"VORTEX", "HULL", "PSAR"}, k  # newly built gold councils never use the noisy trio
