"""
NOVA_STRUCTURAL_ALPHA_V8:
  - structural specialists (SFP liquidity raid, compression + RVOL impulse) are registered and causal;
  - the V8 regime router only decides which book may lead ALONE (priority), it is not a second stacked veto;
  - trailing OOS quarantine / promotion is strictly causal (lookahead = 0) and only changes bars after its timestamp;
  - badge pooling (no "0% [3]" distortion) and a minimum visible lookback on upper timeframes;
  - intraday gold early breakeven triggers at 0.65R; the recalibration pools exclude lagging / noisy starters.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import numpy as np

from app.market.instruments import get_instrument
from app.nova import adaptive_weights as AW
from app.nova import engine as EN
from app.nova import router as R
from app.nova.premier_engines import PREMIER_PROJECTS, evaluate_premier_or_lab_family
from app.nova.simulator import MEAN_REV_FAMILIES
from app.quant import engine_lab as E

from tests.test_nova_pair_tf_dna_v7 import _noisy_bars


def test_v8_structural_specialists_registered_and_causal() -> None:
    bars = _noisy_bars(1200, seed=11)
    x_full, x_cut = E.indicators(bars), E.indicators(bars[:800])
    for fam in ("SFP_LIQUIDITY_RAID", "COMPRESSION_RVOL_IMPULSE"):
        assert fam in PREMIER_PROJECTS and PREMIER_PROJECTS[fam][0]  # Turkish name
        s_full, sl = evaluate_premier_or_lab_family(x_full, fam)
        s_cut, _ = evaluate_premier_or_lab_family(x_cut, fam)
        assert sl > 1.0 and np.array_equal(s_full[:800], s_cut), fam
    assert "SFP_LIQUIDITY_RAID" in MEAN_REV_FAMILIES and "COMPRESSION_RVOL_IMPULSE" not in MEAN_REV_FAMILIES


def _reg(n: int = 60, er: float = 0.4, rp: float = 0.5) -> dict[str, np.ndarray]:
    return {"er": np.full(n, er), "acf1": np.zeros(n), "rng_pct": np.full(n, rp)}


def test_v8_router_routes_priority_instead_of_stacking_vetoes() -> None:
    f = EN.v8_regime_priority_code
    kw = dict(pdi=20.0, mdi=20.0, is_squeeze=False)
    # trending tape: trend book leads, reversal book only at a range edge
    assert f(_reg(er=0.4, rp=0.6), 5, 1, is_mean_rev=False, adx_val=28.0, rvol=1.0, **kw) == ""
    assert f(_reg(er=0.4, rp=0.6), 5, 1, is_mean_rev=True, adx_val=28.0, rvol=1.0, **kw) == "V8_RANGE_BOOK_NO_PRIORITY"
    assert f(_reg(er=0.4, rp=0.2), 5, 1, is_mean_rev=True, adx_val=28.0, rvol=1.0, **kw) == ""
    # range tape: reversal book leads anywhere outside the dead mid-box, trend book needs an RVOL impulse
    assert f(_reg(er=0.1, rp=0.35), 5, 1, is_mean_rev=True, adx_val=15.0, rvol=1.0, **kw) == ""
    assert f(_reg(er=0.1, rp=0.35), 5, 1, is_mean_rev=False, adx_val=15.0, rvol=1.0, **kw) == "V8_TREND_BOOK_NO_PRIORITY"
    assert f(_reg(er=0.1, rp=0.35), 5, 1, is_mean_rev=False, adx_val=15.0, rvol=1.6, **kw) == ""
    # dead mid-box only with low volume; an active mid-box is not blocked (V7 blocked it unconditionally)
    assert f(_reg(er=0.1, rp=0.5), 5, 1, is_mean_rev=True, adx_val=15.0, rvol=0.7, **kw) == "V8_DEAD_MID_BOX"
    assert f(_reg(er=0.1, rp=0.5), 5, 1, is_mean_rev=True, adx_val=15.0, rvol=1.2, **kw) == ""
    assert f(_reg(), 5, 1, is_mean_rev=False, adx_val=30.0, rvol=1.0, pdi=10.0, mdi=45.0, is_squeeze=False) == "V8_DI_OUTLIER"
    assert all(code in EN.V8_VETO_LABELS_TR for code in ("V8_DI_OUTLIER", "V8_DEAD_MID_BOX"))


def test_v8_router_does_not_starve_like_the_v7_stack() -> None:
    bars = _noisy_bars(1500, seed=5)
    kw = dict(symbol="BTC/USDT", asset_class="CRYPTO", nova_tf="5m", decimals=2, now_ts=float(bars[-1]["time"] + 600))
    n_v7 = len(EN.evaluate_nova_series_sync(bars, omni_overrides={"dna_regime_router": True}, **kw)["signals"])
    n_v8 = len(EN.evaluate_nova_series_sync(bars, omni_overrides={"v8_regime_priority": True}, **kw)["signals"])
    assert n_v8 >= n_v7


def test_oos_quarantine_is_causal_and_releases() -> None:
    cut = 1_000
    bad = [("BTC/USDT", "5m", "QQE", -1.0 if k % 4 else 0.5, cut + 100 * (k + 1)) for k in range(10)]
    q = AW.compute_oos_quarantine(bad, cutoff_ts=cut)
    spans = q["BTC/USDT|5m"]["demote"]["QQE"]
    start = spans[0][0]
    assert start == cut + 100 * 8  # tripped by the 8th resolved result, not earlier
    slot = q["BTC/USDT|5m"]
    assert AW.quarantine_role_at(slot, "QQE", "starter", start, False) == "starter"  # same timestamp: not yet
    assert AW.quarantine_role_at(slot, "QQE", "starter", start + 1, False) == "reserve"
    # lookahead = 0: results resolved after ref_ts and before the cutoff are invisible
    assert AW.compute_oos_quarantine(bad, cutoff_ts=cut, ref_ts=cut + 750) == {"BTC/USDT|5m": {"demote": {}, "promote": {}}}
    assert AW.compute_oos_quarantine(bad, cutoff_ts=10_000) == {}
    # recovery releases the breaker
    good = [("BTC/USDT", "5m", "QQE", 1.5, cut + 2000 + 100 * k) for k in range(14)]
    spans2 = AW.compute_oos_quarantine(bad + good, cutoff_ts=cut)["BTC/USDT|5m"]["demote"]["QQE"]
    assert spans2[0][1] > 0 and AW.quarantine_role_at(
        AW.compute_oos_quarantine(bad + good, cutoff_ts=cut)["BTC/USDT|5m"], "QQE", "starter", cut + 4000, False
    ) == "starter"
    # promotion: a positive reserve becomes a starter only while some starter is demoted
    winners = [("BTC/USDT", "5m", "SFP_LIQUIDITY_RAID", 1.2 if k % 3 else -1.0, cut + 50 * (k + 1)) for k in range(12)]
    q3 = AW.compute_oos_quarantine(bad + winners, cutoff_ts=cut)["BTC/USDT|5m"]
    assert AW.quarantine_role_at(q3, "SFP_LIQUIDITY_RAID", "reserve", cut + 5000, True) == "starter"
    assert AW.quarantine_role_at(q3, "SFP_LIQUIDITY_RAID", "reserve", cut + 5000, False) == "reserve"


def test_engine_applies_quarantine_only_after_its_timestamp() -> None:
    bars = _noisy_bars(1500, seed=3)
    kw = dict(symbol="BTC/USDT", asset_class="CRYPTO", nova_tf="5m", decimals=2, now_ts=float(bars[-1]["time"] + 600))
    base = EN.evaluate_nova_series_sync(bars, **kw)["signals"]
    slot = EN.get_slot_config("BTC/USDT", "CRYPTO", "5m")
    fams = {str(s["family"]).upper() for s in (slot.get("long_book") or []) + (slot.get("short_book") or [])}
    t_q = int(bars[1000]["time"])
    pack = {"quarantine": {"BTC/USDT|5m": {"demote": {f: [[t_q, 0]] for f in fams}, "promote": {}}}}
    quar = EN.evaluate_nova_series_sync(bars, adaptive_weights_pack=pack, **kw)["signals"]
    before = lambda sigs: [(s["bar_ts"], s["direction"], s["outcome"]) for s in sigs if s["bar_ts"] + 300 <= t_q]  # noqa: E731
    assert before(base) == before(quar)  # nothing before the breaker tripped changes


def _payload(sigs: list[dict[str, Any]], nova_tf: str, window_start_ts: int) -> dict[str, Any]:
    pack = {
        "res": {"slot_evidence": {}, "xray": {}},
        "all_sigs": sigs, "persisted_all": sigs, "ai_cortex": {}, "paper_outcomes_applied": 0,
        "forward_start_ts": 0, "calibration_cutoff_ts": 1,
    }
    return R._format_nova_signals_payload(
        spec=get_instrument("BTC/USDT"), requested_timeframe=nova_tf, nova_tf=nova_tf, is_projected=False,
        projection_note_tr=None, range_key="1G", window_start_ts=window_start_ts, cfg={}, eval_pack=pack,
    )


def test_upper_timeframes_keep_a_minimum_visible_lookback() -> None:
    import time as _t

    now = int(_t.time())
    from tests.test_nova_oos_honesty import _sig

    sigs = [{**_sig(now - 3600 * k, "TP_HIT", 1.2), "is_live_forward": False} for k in range(150, 0, -5)]
    p = _payload(sigs, "1h", now - 86400)  # 1G window = 24 h used to keep only ~4 of these
    assert p["visible_window_start_ts"] <= now - R.MIN_VISIBLE_BARS * 3600 + 5
    assert len(p["signals"]) >= 25
    # V9.1: 30m / 1h / 4h markers cover the most recent MIN_VISIBLE_SIGNALS signals (capped), not 3-6 markers
    few = [{**_sig(now - 3600 * k, "TP_HIT", 1.2), "is_live_forward": False} for k in range(900, 0, -20)]
    p4 = _payload(few, "1h", now - 86400)
    assert len(p4["signals"]) >= min(R.MIN_VISIBLE_SIGNALS, len(few)) and p4["range_window_start_ts"] <= now - 86400
    p5 = _payload(sigs, "5m", now - 86400)  # short timeframes keep the plain range window
    assert p5["visible_window_start_ts"] == now - 86400


def test_gold_intraday_early_breakeven_is_banned_on_xauusd_v12(monkeypatch: Any) -> None:
    # V8 armed a 0.65R gold early break-even; V12 (GoldDedicatedEngine) permanently bans the early-BE scratch on
    # XAUUSD: even a legacy gold slot that asks for `dna_early_be` never gets a pre-TP1 break-even stop
    from app.nova.gold_engine import v6_slot_for

    seen: list[float] = []
    real = EN.simulate_nova_candidate_at

    def _spy(*a: Any, **k: Any) -> Any:
        seen.append(float(k["exit_plan"].be_trigger_r))
        return real(*a, **k)

    legacy = {**v6_slot_for("10m"), "dna_features": {"dna_early_be": True}}
    monkeypatch.setattr(EN, "get_slot_config", lambda *a, **k: dict(legacy))
    monkeypatch.setattr(EN, "simulate_nova_candidate_at", _spy)
    bars = _noisy_bars(1200, seed=9)
    EN.evaluate_nova_series_sync(bars, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf="10m", decimals=2,
                                 omni_overrides={"dna_early_be": True}, now_ts=float(bars[-1]["time"] + 900))
    assert seen and EN.GOLD_EARLY_BE_TRIGGER_R not in seen and EN.DNA_EARLY_BE_TRIGGER_R not in seen


def test_recalibration_pools_exclude_lagging_and_noisy_starters() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import recalibrate_rolling_walkforward as RW

    for tf in ("1m", "5m", "10m", "15m", "30m", "1h"):
        pool = RW.pool_for(True, tf)
        assert not (set(pool) & RW.CRYPTO_LAGGY), tf
        assert {"SFP_LIQUIDITY_RAID", "COMPRESSION_RVOL_IMPULSE"} <= set(pool)
    for tf in ("1m", "10m", "15m"):
        assert not (set(RW.pool_for(False, tf)) & RW.GOLD_NOISY), tf
    assert "XAUUSD|1h" in RW.KEEP_AS_IS


def test_deployed_v8_slots_respect_the_structural_pools() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import recalibrate_rolling_walkforward as RW

    reg = EN.load_nova_registry()
    for key, slot in (reg.get("pair_slots") or {}).items():
        ev = slot.get("evidence") or {}
        if ev.get("source") != RW.PROTOCOL or not str(ev.get("variant", "")).startswith("PAIR"):
            continue
        sym, tf = key.split("|")
        allowed = set(RW.pool_for(not sym.startswith("XAU"), tf))
        fams = {b["family"] for b in (slot.get("long_book") or []) + (slot.get("short_book") or [])}
        assert fams <= allowed, (key, fams - allowed)
        h = ev["holdout"]
        assert h["net_r"] >= ev["incumbent_holdout"]["net_r"]  # no V8 slot is worse than what it replaced
