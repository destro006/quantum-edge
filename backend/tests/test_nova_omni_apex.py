"""
Deterministic verification suite for `NOVA_OMNI_APEX_V6`:
  1. 7-profile microstructure routing for all 17 terminal instruments + complete slot configs.
  2. Tokyo FX shallow-Asia unlock and NYSE cash-open volatility unlock (US indices) — profile-isolated.
  3. Crypto 5-layer microstructure (mid-range chop, premium/discount traps, SFP sweeps, funding/dead-liquidity) and the
     causal BTC/USDT leader + altcoin SMT timeline with strict zero-lookahead (future perturbation) proofs.
  4. Pullback-reset trend stepping helper.
  5. XAUUSD zero-regression golden hashes (computed on the pre-V6 engine, commit 1274730) + exit-plan isolation.
  6. NaN-safe derivatives crowd-trap veto (never fabricates 0.0 funding/OI).
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from app.market.instruments import INSTRUMENTS
from app.nova.crypto_microstructure import (
    align_btc_leader_to_altcoin,
    build_causal_btc_leader_timeline,
    compute_crypto_microstructure_arrays,
    crypto_base_sl_scale,
)
from app.nova.engine import (
    MICRO_PROFILES,
    apply_omni_book_policy,
    evaluate_nova_series_sync,
    get_slot_config,
    is_nyse_cash_impulse,
    is_shallow_asia_veto_exempt,
    load_nova_registry,
    pullback_reset_allows,
    resolve_asset_group,
    resolve_microstructure_profile,
    resolve_omni_features,
)
from app.nova.premier_engines import PREMIER_PROJECTS, evaluate_premier_or_lab_family
from app.nova.simulator import (
    APLUS_TREND_NOVA_EXIT,
    CRYPTO_ASYMMETRIC_TREND_EXIT,
    CRYPTO_SWEEP_MR_EXIT,
    DEFAULT_NOVA_EXIT,
    INDEX_MOMENTUM_EXIT,
    MEAN_REV_NOVA_EXIT,
    select_nova_exit_plan,
)
from app.quant import engine_lab as E
from app.quant.crypto_orderflow import evaluate_crypto_derivatives_veto, normalize_funding_rate_pct


def _bars(n: int, step: int, base: float, seed: int, taker: bool = False) -> list[dict]:
    rng = np.random.default_rng(seed)
    t0 = 1790000000 - (1790000000 % step)
    out = []
    px = base
    for i in range(n):
        wave = math.sin(i / 11.0) * (base * 0.0028) + math.cos(i / 33.0) * (base * 0.0018)
        shock = float(rng.normal(0.0, base * 0.0019))
        o = px
        c = max(10.0, o + wave + shock)
        hi = max(o, c) + abs(float(rng.normal(0.0, base * 0.0012))) + base * 0.0004
        lo = min(o, c) - abs(float(rng.normal(0.0, base * 0.0012))) - base * 0.0004
        vol = float(abs(rng.normal(1200.0, 350.0)) + 100.0)
        row = {"time": t0 + i * step, "open": o, "high": hi, "low": lo, "close": c, "volume": vol}
        if taker:
            row["taker_buy_vol"] = vol * (0.58 if c >= o else 0.42)
        out.append(row)
        px = c
    return out


# --------------------------------------------------------------------------- 1. Profile routing
EXPECTED_PROFILES = {
    "XAUUSD": "GOLD_SPOT",
    "XAGUSD": "SILVER_HIGH_BETA",
    "EURUSD": "FX_EURO_NY",
    "GBPUSD": "FX_EURO_NY",
    "USDCAD": "FX_EURO_NY",
    "USDJPY": "FX_TOKYO_COMMODITY",
    "GBPJPY": "FX_TOKYO_COMMODITY",
    "EURJPY": "FX_TOKYO_COMMODITY",
    "AUDUSD": "FX_TOKYO_COMMODITY",
    "NAS100": "US_EQUITY_INDEX",
    "US30": "US_EQUITY_INDEX",
    "BTC/USDT": "CRYPTO_MAJOR",
    "ETH/USDT": "CRYPTO_MAJOR",
    "SOL/USDT": "CRYPTO_ALT",
    "BNB/USDT": "CRYPTO_ALT",
    "XRP/USDT": "CRYPTO_ALT",
    "DOGE/USDT": "CRYPTO_ALT",
}


def test_microstructure_profile_routing_all_17_instruments() -> None:
    assert len(INSTRUMENTS) == 17
    assert set(EXPECTED_PROFILES) == set(INSTRUMENTS)
    reg = load_nova_registry()
    pair_slots = reg.get("pair_slots") or {}
    for sym, spec in INSTRUMENTS.items():
        prof = resolve_microstructure_profile(sym, spec.asset_class)
        assert prof == EXPECTED_PROFILES[sym], sym
        assert prof in MICRO_PROFILES
        group = resolve_asset_group(sym, spec.asset_class)
        for tf in ("1m", "5m", "10m", "15m", "30m", "1h", "4h"):
            assert f"{sym}|{tf}" in pair_slots, f"Missing pair_slots entry for {sym}|{tf}"
            slot = get_slot_config(sym, group, tf)
            if (slot.get("core") or {}).get("id") == "UNIFIED_AI_CORE_V11":
                assert slot.get("long_book") or slot.get("short_book"), f"{sym}|{tf} core has no book"
                continue  # the unified core does not use the omni book policy (it has its own session gate)
            assert slot.get("long_book") and slot.get("short_book"), f"{sym}|{tf} has no council"
            lb, sb, _ = apply_omni_book_policy(
                list(slot["long_book"]), list(slot["short_book"]), micro_profile=prof, nova_tf=tf,
                features=resolve_omni_features(prof),
            )
            if str((slot.get("evidence") or {}).get("source", "")).startswith("NOVA_V10_1_PRECISION60") and len(slot["long_book"]) <= 4:
                assert len(lb) >= 2 and len(sb) >= 2  # V10.1 compact asymmetric precision book
                continue
            assert len(lb) == len(sb) and len(lb) >= 6
    # Additional vault / pool symbols route cleanly too
    assert resolve_microstructure_profile("SPX500", "INDICES") == "US_EQUITY_INDEX"
    assert resolve_microstructure_profile("PEPE/USDT", "CRYPTO") == "CRYPTO_ALT"
    assert resolve_microstructure_profile("WIF/USDT", "CRYPTO") == "CRYPTO_ALT"
    # CRYPTO_ALT enables mandatory causal BTC/USDT leader & SMT gate; CRYPTO_MAJOR does not self-gate
    assert resolve_omni_features("CRYPTO_ALT")["btc_leader"] is True
    assert resolve_omni_features("CRYPTO_MAJOR")["btc_leader"] is False
    # GOLD_SPOT only gets the validated pullback-reset stepping layer (microstructure/exits/stops untouched)
    assert {k for k, v in resolve_omni_features("GOLD_SPOT").items() if v} == {"pullback_reset"}


def test_crypto_book_cleanup_demotes_gold_wick_on_30m_and_breakouts_on_fast_tfs() -> None:
    feats_alt = resolve_omni_features("CRYPTO_ALT")
    # CRYPTO_ALT 30m (group book) demotes GOLD_STOP_HUNT_WICK from #1 starter while preserving starter_cap
    slot_alt_30 = get_slot_config("SOL/USDT", "CRYPTO", "30m")
    lb30, _sb30, cap30 = apply_omni_book_policy(
        list(slot_alt_30["long_book"]), list(slot_alt_30["short_book"]), micro_profile="CRYPTO_ALT", nova_tf="30m",
        features=feats_alt,
    )
    assert cap30 == 0
    assert lb30[0]["family"] != "GOLD_STOP_HUNT_WICK"
    for s in lb30:
        if s["family"] == "GOLD_STOP_HUNT_WICK":
            assert s["role"] == "reserve"

    # CRYPTO_MAJOR 30m/1h/4h (BTC/USDT, ETH/USDT) preserves its calibrated winning pair book 100% untouched
    slot_btc_30 = get_slot_config("BTC/USDT", "CRYPTO", "30m")
    lb_btc, _sb_btc, cap_btc = apply_omni_book_policy(
        list(slot_btc_30["long_book"]), list(slot_btc_30["short_book"]), micro_profile="CRYPTO_MAJOR", nova_tf="30m",
        features=resolve_omni_features("CRYPTO_MAJOR"),
    )
    assert cap_btc == 0
    assert [s["family"] for s in lb_btc] == [s["family"] for s in slot_btc_30["long_book"]]

    slot_5 = get_slot_config("SOL/USDT", "CRYPTO", "5m")
    lb5, _sb5, cap5 = apply_omni_book_policy(
        list(slot_5["long_book"]), list(slot_5["short_book"]), micro_profile="CRYPTO_ALT", nova_tf="5m",
        features=feats_alt,
    )
    assert cap5 == 4
    for s in lb5:
        if s["family"] in ("SESSION_MACRO_BREAKOUT", "NADARAYA_ENV", "MFI_PIVOT_REV", "DONCHIAN_N"):
            assert s["role"] == "reserve"
    assert "CRYPTO_SQUEEZE_EXPANSION" in [s["family"] for s in lb5]


def test_crypto_fast_books_promote_pullback_specialists_and_demote_breakouts() -> None:
    slot = get_slot_config("SOL/USDT", "CRYPTO", "5m")
    feats = resolve_omni_features("CRYPTO_ALT", {"crypto_book_policy": True})
    lb, _sb, cap = apply_omni_book_policy(
        list(slot["long_book"]), list(slot["short_book"]), micro_profile="CRYPTO_ALT", nova_tf="5m", features=feats
    )
    assert cap == 3
    starters = [s["family"] for s in lb if s["role"] == "starter"]
    assert starters == ["MICRO_VWAP_PULLBACK", "WAVE_PULLBACK", "MEGALODON"]
    for s in lb:
        if s["family"] in ("SESSION_MACRO_BREAKOUT", "NADARAYA_ENV", "MFI_PIVOT_REV", "DONCHIAN_N"):
            assert s["role"] == "reserve"
    assert "CRYPTO_SQUEEZE_EXPANSION" in [s["family"] for s in lb]


# --------------------------------------------------------------------------- 2. Session unlocks
def test_tokyo_fx_and_us_index_session_unlocks() -> None:
    # 01:00 UTC Tokyo bar is exempt from the shallow-Asia veto only for Tokyo/commodity FX
    assert is_shallow_asia_veto_exempt("FX_TOKYO_COMMODITY") is True
    assert is_shallow_asia_veto_exempt("FX_EURO_NY") is False
    assert is_shallow_asia_veto_exempt("GOLD_SPOT") is False
    for sym in ("USDJPY", "AUDUSD"):
        assert resolve_omni_features(resolve_microstructure_profile(sym, "FOREX"))["tokyo_unlock"] is True

    day = 1_790_035_200 - (1_790_035_200 % 86400)
    t_1335 = day + 13 * 3600 + 35 * 60
    t_0300 = day + 3 * 3600
    assert is_nyse_cash_impulse("US_EQUITY_INDEX", t_1335, rvol=1.45, clv=0.72, direction=1) is True
    assert is_nyse_cash_impulse("US_EQUITY_INDEX", t_1335, rvol=1.45, clv=0.25, direction=-1) is True
    assert is_nyse_cash_impulse("US_EQUITY_INDEX", t_1335, rvol=0.90, clv=0.72, direction=1) is False
    assert is_nyse_cash_impulse("US_EQUITY_INDEX", t_0300, rvol=1.45, clv=0.72, direction=1) is False
    assert is_nyse_cash_impulse("GOLD_SPOT", t_1335, rvol=1.45, clv=0.72, direction=1) is False
    assert is_nyse_cash_impulse("US_EQUITY_INDEX", day + 19 * 3600, rvol=1.3, clv=0.65, direction=1) is True

    # Engine-level: Tokyo unlock never reduces signal count on the same series and never touches EURUSD
    bars = _bars(700, 900, 150.0, seed=5)
    on = evaluate_nova_series_sync(bars, symbol="USDJPY", asset_class="FOREX", nova_tf="15m", decimals=3)
    off = evaluate_nova_series_sync(
        bars, symbol="USDJPY", asset_class="FOREX", nova_tf="15m", decimals=3, omni_overrides={"tokyo_unlock": False}
    )
    asia_on = sum(1 for s in on["signals"] if (s["bar_ts"] // 3600) % 24 in (0, 1))
    asia_off = sum(1 for s in off["signals"] if (s["bar_ts"] // 3600) % 24 in (0, 1))
    assert asia_on >= asia_off
    assert on["micro_profile"] == "FX_TOKYO_COMMODITY"


# --------------------------------------------------------------------------- 3. Crypto 5-layer + BTC SMT
def _crypto_arrays(bars: list[dict], tf: str = "15m", symbol: str = "SOL/USDT") -> dict[str, np.ndarray]:
    x = E.indicators(bars)
    return compute_crypto_microstructure_arrays(
        times=x["t"], opens=x["o"], highs=x["h"], lows=x["lo"], closes=x["c"], volumes=x["v"],
        atr14=np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9), adx=x["adx"],
        cvd_z=np.zeros(len(bars)), tf_sec=900 if tf == "15m" else 300, nova_tf=tf, symbol=symbol,
    )


def test_crypto_5_layer_and_btc_smt_zero_lookahead() -> None:
    # (a) Flat low-ADX range -> mid-range chop flagged; an engineered PDL sweep -> bullish SFP score
    step = 900
    t0 = 1_790_000_000 - (1_790_000_000 % 86400)
    flat = []
    for i in range(400):
        mid = 100.0 + 0.6 * math.sin(i / 3.0)
        flat.append({"time": t0 + i * step, "open": mid - 0.05, "high": mid + 0.45, "low": mid - 0.45, "close": mid + 0.05, "volume": 1000.0})
    arr = _crypto_arrays(flat)
    assert bool(np.any(arr["mid_range_chop"][250:]))
    swept = [dict(b) for b in flat]
    k = 300
    prior_low = min(b["low"] for b in swept[k - 40 : k])
    swept[k] = {**swept[k], "open": prior_low + 0.2, "low": prior_low - 0.9, "close": prior_low + 0.55, "high": prior_low + 0.6}
    arr2 = _crypto_arrays(swept)
    assert float(arr2["sweep_bull_score"][k]) >= 0.75
    assert float(arr2["sweep_bull_score"][k - 1]) == float(arr["sweep_bull_score"][k - 1])  # past unaffected

    # (b) BTC hard dump -> altcoin BUY veto; strictly causal alignment
    btc = _bars(420, 900, 60000.0, seed=9, taker=True)
    d = 380
    for j in range(d - 2, d + 1):
        c_prev = btc[j - 1]["close"]
        btc[j] = {**btc[j], "open": c_prev, "close": c_prev * 0.985, "high": c_prev * 1.0005, "low": c_prev * 0.983,
                  "taker_buy_vol": btc[j]["volume"] * 0.15}
    tl = build_causal_btc_leader_timeline(btc, 900)
    assert bool(tl["btc_is_dumping"][d])
    alt = _bars(420, 900, 150.0, seed=10, taker=True)
    xa = E.indicators(alt)
    al = align_btc_leader_to_altcoin(
        symbol="SOL/USDT", alt_times=xa["t"], alt_highs=xa["h"], alt_lows=xa["lo"], alt_cvd_z=np.zeros(len(alt)),
        tf_sec=900, btc_timeline=tl,
    )
    assert bool(al["alt_btc_veto_buy"][d])
    # BTC itself is never vetoed by its own leader state
    xb = E.indicators(btc)
    self_al = align_btc_leader_to_altcoin(
        symbol="BTC/USDT", alt_times=xb["t"], alt_highs=xb["h"], alt_lows=xb["lo"], alt_cvd_z=np.zeros(len(btc)),
        tf_sec=900, btc_timeline=tl,
    )
    assert not bool(np.any(self_al["alt_btc_veto_buy"]))

    # (c) Future perturbation: mutating BTC + alt bars after t never changes any decision at <= t
    cut = 360
    btc_mut = [dict(b) for b in btc]
    alt_mut = [dict(b) for b in alt]
    for j in range(cut + 1, len(btc_mut)):
        btc_mut[j].update(open=btc_mut[j]["open"] * 1.3, high=btc_mut[j]["high"] * 1.5, low=btc_mut[j]["low"] * 0.6, close=btc_mut[j]["close"] * 0.7)
        alt_mut[j].update(open=alt_mut[j]["open"] * 1.3, high=alt_mut[j]["high"] * 1.5, low=alt_mut[j]["low"] * 0.6, close=alt_mut[j]["close"] * 1.4)
    tl_a = build_causal_btc_leader_timeline(btc[: cut + 1], 900)
    tl_b = build_causal_btc_leader_timeline(btc_mut, 900)
    for key in ("btc_is_dumping", "btc_is_pumping", "btc_swept_low_reclaimed", "btc_ret_3_atr"):
        np.testing.assert_allclose(tl_a[key].astype(float), tl_b[key][: cut + 1].astype(float))
    res_a = evaluate_nova_series_sync(alt[: cut + 1], symbol="SOL/USDT", asset_class="CRYPTO", nova_tf="15m", decimals=3, btc_leader_timeline=tl_a)
    res_b = evaluate_nova_series_sync(alt_mut, symbol="SOL/USDT", asset_class="CRYPTO", nova_tf="15m", decimals=3, btc_leader_timeline=tl_b)
    cut_ts = alt[cut]["time"]
    key = lambda s: (s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"], s["exit_profile"], s["specialist"])  # noqa: E731
    assert [key(s) for s in res_a["signals"] if s["bar_ts"] < cut_ts] == [key(s) for s in res_b["signals"] if s["bar_ts"] < cut_ts]
    # A future BTC bar t+1 never shifts the t-alignment (searchsorted side='right' on close_ts)
    xa_t = E.indicators(alt[: cut + 1])
    al_a = align_btc_leader_to_altcoin(symbol="SOL/USDT", alt_times=xa_t["t"], alt_highs=xa_t["h"], alt_lows=xa_t["lo"],
                                       alt_cvd_z=np.zeros(cut + 1), tf_sec=900, btc_timeline=tl_a)
    al_b = align_btc_leader_to_altcoin(symbol="SOL/USDT", alt_times=xa_t["t"], alt_highs=xa_t["h"], alt_lows=xa_t["lo"],
                                       alt_cvd_z=np.zeros(cut + 1), tf_sec=900, btc_timeline=tl_b)
    for k2 in ("alt_btc_veto_buy", "alt_btc_veto_sell", "smt_bull_boost", "smt_bear_boost"):
        np.testing.assert_array_equal(al_a[k2], al_b[k2])


@pytest.mark.parametrize("family", ["CRYPTO_SQUEEZE_EXPANSION", "SESSION_ORB_VWAP_IMPULSE"])
def test_new_specialists_registered_and_causal(family: str) -> None:
    assert family in PREMIER_PROJECTS
    bars = _bars(500, 300, 2650.0, seed=31)
    cut = 420
    s_a, _ = evaluate_premier_or_lab_family(E.indicators(bars[: cut + 1]), family, (-1, 1), None)
    mut = [dict(b) for b in bars]
    for j in range(cut + 1, len(mut)):
        mut[j].update(high=mut[j]["high"] * 1.4, low=mut[j]["low"] * 0.7, close=mut[j]["close"] * 1.2, volume=mut[j]["volume"] * 9)
    s_b, _ = evaluate_premier_or_lab_family(E.indicators(mut), family, (-1, 1), None)
    np.testing.assert_array_equal(s_a, s_b[: cut + 1])


# --------------------------------------------------------------------------- 4. Pullback reset helper
def test_pullback_step_reentry_boosts_valid_trend_signals() -> None:
    # Genuine EMA20 pullback (|ext20| dipped to 0.30) + wave-aligned strong close -> continuation allowed
    assert pullback_reset_allows(np.array([1.4, 0.9, 0.30, 0.7]), clv_now=0.72, direction=1, st_dir_now=1, flow_ok=True)
    assert pullback_reset_allows(np.array([-1.2, -0.4, -0.8]), clv_now=0.20, direction=-1, st_dir_now=-1, flow_ok=True)
    # Extended move without a pullback (same-price repeat / chase) stays blocked
    assert not pullback_reset_allows(np.array([1.4, 1.2, 1.1]), clv_now=0.80, direction=1, st_dir_now=1, flow_ok=True)
    # Counter-wave or no flow -> blocked
    assert not pullback_reset_allows(np.array([0.2]), clv_now=0.8, direction=1, st_dir_now=-1, flow_ok=True)
    assert not pullback_reset_allows(np.array([0.2]), clv_now=0.8, direction=1, st_dir_now=1, flow_ok=False)
    # Weak close -> blocked
    assert not pullback_reset_allows(np.array([0.2]), clv_now=0.40, direction=1, st_dir_now=1, flow_ok=True)


# --------------------------------------------------------------------------- 5. XAUUSD zero regression + exits
# Golden hashes produced by the pre-V6 engine (commit 1274730) on identical deterministic inputs.
XAU_GOLDEN = {
    "5m": (12, "5423f40b9b4d027bd0f5dd375e4c93d6f1048793e1f879de644b70067f92306a"),
    "15m": (15, "b149ad4328fc9e13dc92d0905acb231be5ab175ae0a3088ef933f6838bd527d9"),
    "30m": (21, "d03cbfe4c79aa1969435d43d54ab746a64a612d0f6dbaef68bf521d8674d7187"),
    "1h": (11, "ec764302fe677941d5d55e5d1ab4f336b7507d23c7a98fe37cfebd216ff179d1"),
}


@pytest.fixture
def _pre_v9_gold_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The golden hashes pin the ENGINE code on the pre-V9 gold councils (V9 re-selected some gold cells through its
    walk-forward protocol; this test guards that engine changes never alter gold output for an unchanged council)."""
    from pathlib import Path

    from app.nova import engine as EN

    fx = json.loads((Path(__file__).parent / "fixtures" / "xau_pre_v9_slots.json").read_text(encoding="utf-8"))
    base = EN.load_nova_registry()
    reg = {**base, "pair_slots": {**base.get("pair_slots", {}), **fx["pair_slots"]}, "slots": {**base.get("slots", {}), **fx["slots"]}}
    monkeypatch.setattr(EN, "load_nova_registry", lambda: reg)


@pytest.mark.parametrize("tf,step,seed", [("5m", 300, 11), ("15m", 900, 12), ("30m", 1800, 13), ("1h", 3600, 14)])
def test_xauusd_zero_regression(tf: str, step: int, seed: int, _pre_v9_gold_registry: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # V11.2 lowered the gold round-trip cost to 0.00012; the golden hashes pin the ENGINE logic, so they run on the
    # legacy 0.00045 gold cost (with it, V11.2's engine is still bit-identical to the pre-V6 output)
    import app.nova.engine as _engine

    monkeypatch.setattr(_engine, "cost_rate_for_asset", lambda symbol, asset_class: 0.00045)
    bars = _bars(900, step, 2650.0, seed)
    # With the only GOLD_SPOT V6 layer (pullback-reset stepping) disabled, output is bit-identical to pre-V6 NOVA.
    res = evaluate_nova_series_sync(
        bars, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf=tf, decimals=2, omni_overrides={"pullback_reset": False}
    )
    rows = [[s["bar_ts"], s["direction"], s["sl_price"], s["tp1_price"], s["tp2_price"], s["exit_profile"], s["specialist"], s["realized_r"]]
            for s in res["signals"]]
    assert (len(rows), hashlib.sha256(json.dumps(rows).encode()).hexdigest()) == XAU_GOLDEN[tf]
    assert res["micro_profile"] == "GOLD_SPOT"
    # Default (pullback stepping on) never removes signals: it only relaxes cooldown after a genuine EMA20 pullback.
    res_on = evaluate_nova_series_sync(bars, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf=tf, decimals=2)
    assert len(res_on["signals"]) >= XAU_GOLDEN[tf][0]
    assert all(s["exit_profile"] in ("TREND", "TREND_APLUS", "MEAN_REV", "AI_FAST_HARVEST") for s in res_on["signals"])


def test_crypto_asymmetric_exit_and_wick_sl() -> None:
    # Gold & FX exits are untouched
    assert select_nova_exit_plan("MEGALODON", quality_grade="A", timeframe="15m", micro_profile="GOLD_SPOT") == DEFAULT_NOVA_EXIT
    assert select_nova_exit_plan("MEGALODON", quality_grade="A+", timeframe="5m", micro_profile="FX_EURO_NY") == APLUS_TREND_NOVA_EXIT
    assert select_nova_exit_plan("ZSCORE", quality_grade="A", timeframe="15m", micro_profile="GOLD_SPOT") == MEAN_REV_NOVA_EXIT
    # Crypto fast timeframes get commission-positive asymmetric exits
    assert select_nova_exit_plan("WAVE_PULLBACK", timeframe="5m", micro_profile="CRYPTO_ALT") == CRYPTO_ASYMMETRIC_TREND_EXIT
    assert select_nova_exit_plan("SMC_LIQ_SWEEP", timeframe="15m", micro_profile="CRYPTO_MAJOR") == CRYPTO_SWEEP_MR_EXIT
    assert select_nova_exit_plan("MEGALODON", timeframe="30m", micro_profile="CRYPTO_MAJOR") == DEFAULT_NOVA_EXIT
    assert select_nova_exit_plan("MEGALODON", timeframe="15m", micro_profile="US_EQUITY_INDEX") == INDEX_MOMENTUM_EXIT

    # Break-even TP1 hit-rate with 10 bps round trip (cost_r ~ 0.10R) is lower for the asymmetric plan
    def breakeven(plan, cost_r: float = 0.10) -> float:
        win = plan.tp1_part * plan.tp1_r + (1 - plan.tp1_part) * plan.lock_r_after_tp1 - cost_r
        loss = 1.0 + cost_r
        return loss / (win + loss)

    assert breakeven(CRYPTO_ASYMMETRIC_TREND_EXIT) < breakeven(MEAN_REV_NOVA_EXIT)
    assert breakeven(CRYPTO_SWEEP_MR_EXIT) < breakeven(MEAN_REV_NOVA_EXIT)

    # Wick-resilient stop tiers
    assert crypto_base_sl_scale("BTC/USDT", "5m") == pytest.approx(1.18)
    assert crypto_base_sl_scale("ETH/USDT", "1h") == pytest.approx(1.10)
    assert crypto_base_sl_scale("SOL/USDT", "15m") == pytest.approx(1.26)
    assert crypto_base_sl_scale("DOGE/USDT", "4h") == pytest.approx(1.15)
    arr = _crypto_arrays(_bars(400, 900, 150.0, seed=3, taker=True))
    assert float(arr["wick_sl_mult"].min()) >= 1.26 - 1e-9
    assert float(arr["wick_sl_mult"].max()) <= 1.26 * 1.12 + 1e-9


# --------------------------------------------------------------------------- 6. Derivatives NaN safety
def test_crypto_derivatives_nan_safety_and_crowd_trap(tmp_path, monkeypatch) -> None:
    assert math.isnan(normalize_funding_rate_pct(None))
    assert math.isnan(normalize_funding_rate_pct(float("nan")))
    clean = evaluate_crypto_derivatives_veto("SOL/USDT", "BUY", cvd_z=-0.3, range_pct=0.9)
    assert clean["blocked"] is False
    trap = evaluate_crypto_derivatives_veto("SOL/USDT", "BUY", cvd_z=-0.3, range_pct=0.9, funding_rate_pct=0.045, is_breakout=True)
    assert trap["blocked"] is True

    from app.config import settings
    from app.quant.crypto_orderflow import DerivativesHistoryStore

    monkeypatch.setattr(type(settings), "ephemeral_candles_db_path", property(lambda self: str(tmp_path / "deriv.db")))
    store = DerivativesHistoryStore()
    oi, fz = store.load_series_for_timestamps_sync("SOL/USDT", np.array([1_790_000_000, 1_790_000_900], dtype=np.int64))
    assert np.isnan(oi).all() and np.isnan(fz).all()

    # Engine runs cleanly with stored derivatives enabled but absent (NaN pass-through, no fabricated 0.0)
    bars = _bars(420, 900, 150.0, seed=4, taker=True)
    res = evaluate_nova_series_sync(bars, symbol="SOL/USDT", asset_class="CRYPTO", nova_tf="15m", decimals=3, use_stored_derivatives=True)
    assert res["micro_profile"] == "CRYPTO_ALT"
    for s in res["signals"]:
        assert s["mae_r"] >= 0.0
