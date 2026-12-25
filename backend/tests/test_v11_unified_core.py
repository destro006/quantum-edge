"""V11 Unified AI Signal Core: causality (lookahead 0) on every asset class, structural-only leads on fast
timeframes, the asset-class session gate and the engine delegation for core slots."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.nova import unified_ai_core as U
from app.nova.engine import NOVA_WARMUP_BARS, evaluate_nova_series_sync
from app.quant import engine_lab as E

CLASSES = [("BTC/USDT", "CRYPTO", 60000.0), ("XAUUSD", "COMMODITIES", 2400.0), ("EURUSD", "FOREX", 1.09), ("NAS100", "INDICES", 18000.0)]


def _bars(n: int, step: int, base: float, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    t0 = 1790000000 - (1790000000 % step)
    out, px = [], base
    for i in range(n):
        wave = math.sin(i / 9.0) * (base * 0.0032) + math.cos(i / 29.0) * (base * 0.0021)
        o = px
        c = max(base * 0.2, o + wave + float(rng.normal(0.0, base * 0.0021)))
        hi = max(o, c) + abs(float(rng.normal(0.0, base * 0.0013))) + base * 0.0004
        lo = min(o, c) - abs(float(rng.normal(0.0, base * 0.0013))) - base * 0.0004
        out.append({"time": t0 + i * step, "open": o, "high": hi, "low": lo, "close": c,
                    "volume": float(abs(rng.normal(1200.0, 380.0)) + 100.0)})
        px = c
    return out


def _core(symbol: str, asset_class: str, tf: str) -> dict:
    cls = U.asset_class_of(symbol, asset_class)
    fams = [f for f in U.CORE_POOLS[cls] if U.can_lead(f, tf)][:8]
    book = [{"family": f, "gate": "raw", "wr": 58.0, "n": 40} for f in fams]
    return {"id": U.CORE_ID, "books": {"1": book, "-1": book}, "min_agree": 1, "agree_window": 0, "session_gate": True,
            "rvol_min": 0.0, "p_min": 0.0, "exit": "", "entry": "MARKET", "prior_strength": 16}


def _decisions(sigs: list[dict], upto_ts: int) -> list[tuple]:
    return [(s["bar_ts"], s["direction"], s["entry_price"], s["sl_price"], s["tp1_price"]) for s in sigs if s["bar_ts"] <= upto_ts]


@pytest.mark.parametrize("symbol,asset_class,base", CLASSES)
def test_core_is_causal_prefix_equals_full(symbol, asset_class, base):
    """Lookahead == 0: every decision on a prefix is identical when the future bars are appended."""
    tf = "1h"
    bars = _bars(1500, 3600, base, seed=len(symbol))
    core = _core(symbol, asset_class, tf)
    full_x = E.indicators(bars)
    full = U.evaluate_core_signals(full_x, core, symbol=symbol, asset_class=asset_class, tf=tf, decimals=5,
                                   warmup=NOVA_WARMUP_BARS)
    cut = 1100
    pre_x = E.indicators(bars[:cut])
    pre = U.evaluate_core_signals(pre_x, core, symbol=symbol, asset_class=asset_class, tf=tf, decimals=5,
                                  warmup=NOVA_WARMUP_BARS)
    upto = int(bars[cut - 1]["time"])
    assert _decisions(pre, upto) == _decisions(full, upto)
    assert len(full) > 0, f"{symbol}: the core produced no signals on the synthetic series"
    for s in full:
        assert s["bar_ts"] <= int(bars[-1]["time"])
        assert 0.0 <= s["score"] <= 100.0


def test_low_grade_triggers_cannot_lead_on_fast_timeframes():
    for fam in ("CCI_REVERSAL", "THREE_BAR_PLAY", "VORTEX_CROSS", "PSAR_FLIP", "HULL_TURN", "STOCHRSI_CROSS"):
        for tf in ("1m", "5m", "10m", "15m"):
            assert U.can_lead(fam, tf) is False, (fam, tf)
    for fam in ("BOS_RETEST", "LIQUIDITY_SWEEP_RECLAIM", "LONDON_07UTC_ORB_BREAKOUT"):
        assert U.can_lead(fam, "5m") is True
    for cls, pool in U.CORE_POOLS.items():
        assert all(not U.is_low_grade(f) for f in pool), cls


def _ts(day: int, hh: int, mm: int = 0) -> int:
    # 2026-12-21 is a Monday
    return 1797811200 + day * 86400 + hh * 3600 + mm * 60


def test_asset_class_session_gate():
    assert U.session_ok("CRYPTO", "BTC/USDT", "5m", _ts(5, 3))[0] is True  # crypto trades on Saturday night
    assert U.session_ok("FOREX", "EURUSD", "5m", _ts(5, 9))[0] is False  # weekend closed
    assert U.session_ok("FOREX", "EURUSD", "5m", _ts(0, 8))[0] is True  # London
    assert U.session_ok("FOREX", "EURUSD", "5m", _ts(0, 21, 30))[0] is False  # rollover
    assert U.session_ok("FOREX", "EURUSD", "5m", _ts(0, 1))[0] is False  # Asia for a EUR pair
    assert U.session_ok("FOREX", "USDJPY", "5m", _ts(0, 1))[0] is True  # Tokyo for JPY
    assert U.session_ok("INDICES", "NAS100", "5m", _ts(1, 14))[0] is True  # NY cash session
    assert U.session_ok("INDICES", "NAS100", "5m", _ts(1, 2))[0] is False  # Asian session suppressed
    assert U.session_ok("GOLD", "XAUUSD", "5m", _ts(2, 8))[0] is True  # London kill zone
    assert U.session_ok("GOLD", "XAUUSD", "5m", _ts(2, 23))[0] is False


def test_engine_delegates_core_slots(monkeypatch):
    bars = _bars(900, 3600, 60000.0, seed=7)
    slot = {"core": _core("BTC/USDT", "CRYPTO", "1h"), "council_title_tr": "BTC/USDT · 1sa Birleşik AI Çekirdeği (Kripto)"}
    assert U.is_core_slot(slot)
    from app.nova import engine as EN

    monkeypatch.setattr(EN, "get_slot_config", lambda *a, **k: slot)
    res = evaluate_nova_series_sync(bars, symbol="BTC/USDT", asset_class="CRYPTO", nova_tf="1h", decimals=2,
                                    now_ts=bars[-1]["time"] + 7200)
    assert res["core"] == U.CORE_ID and res["council_title_tr"].endswith("(Kripto)")
    for s in res["signals"]:
        assert "BOS_RETEST" not in s["reason_tr"] and s["id"].startswith("nova5-BTC/USDT-1h-")


def test_registry_core_slots_are_honest():
    import json

    from app.nova.engine import REGISTRY_PATH

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    cores = {k: v for k, v in reg["pair_slots"].items() if U.is_core_slot(v)}
    assert cores, "V11 walk-forward promoted no core slot"
    for k, v in cores.items():
        ev = v["evidence"]
        assert ev["lookahead_violations"] == 0, k
        if v["core"].get("gold_pro"):  # V12.3 GoldPro: 70 % train / 30 % blind OOS, must beat the slot it replaced
            oos, cur = ev["oos_30pct"], ev["oos_30pct_current"]
            assert oos["count"] >= 10 and oos["net_r"] > 0 and oos["profit_factor"] >= 1.2, k
            assert oos["win_rate_pct"] > cur["win_rate_pct"], k
            continue
        oos = ev["oos_15pct"]
        # V12.1 gold rule: a negative-EV V6 is replaced by a profitable V12 with >= 5 OOS trades on 30m / 1h / 4h
        neg_ev_gold = v.get("engine") == "V12_GOLD" and k.split("|")[1] in ("30m", "1h", "4h") \
            and float((ev.get("oos_15pct_v6") or {}).get("net_r", 0.0)) < 0
        assert oos["count"] >= (5 if neg_ev_gold else 8) and oos["net_r"] > 0 and oos["profit_factor"] >= 1.2, k
        base = ev.get("oos_15pct_baseline") or ev["oos_15pct_v6"]  # gold tournament: the baseline is the V6 piece
        assert oos["win_rate_pct"] > base["win_rate_pct"], k


def test_legacy_shadow_loops_run_coalesced_and_back_off_under_load():
    import asyncio

    from app.services import legacy_shadow_scheduler as S

    ran: list[str] = []

    def job(name: str) -> S.ShadowJob:
        async def run() -> int:
            ran.append(name)
            return 1

        return S.ShadowJob(name, 900.0, 0.0, run)

    jobs = [job("a"), job("b")]
    assert asyncio.run(S.run_due_jobs(jobs, now=1000.0, busy=True)) == 0  # busy loop: everything postponed
    assert ran == [] and all(j.next_ts == 1000.0 + S.BUSY_BACKOFF_SEC for j in jobs)
    assert asyncio.run(S.run_due_jobs(jobs, now=2000.0, busy=False)) == 2 and ran == ["a", "b"]  # one at a time
    assert asyncio.run(S.run_due_jobs(jobs, now=2001.0, busy=False)) == 0  # not due again until the interval
    assert S.shadow_mode() in ("coalesced", "off", "legacy")


def test_v11_1_core_search_space_strict_entries_and_pullback_primitives():
    import importlib.util
    import sys
    from pathlib import Path

    from app.nova import unified_ai_core as u

    for fam in ("WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "CHANDELIER", "DONCHIAN_N", "GOLD_STOP_HUNT_WICK", "NFI_DIP_ABSORPTION"):
        assert u.can_lead(fam, "5m"), fam
        assert all(fam in pool for pool in u.CORE_POOLS.values()), fam
    for noisy in ("CCI_REV", "STOCHRSI_X", "THREE_BAR_PLAY", "PSAR_FLIP"):
        assert not u.can_lead(noisy, "5m") and u.is_low_grade(noisy), noisy

    p = Path(__file__).resolve().parents[2] / "tools" / "nova_v11_unified_core.py"
    spec = importlib.util.spec_from_file_location("nova_v11_unified_core_t", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    entries = {s["entry"] for s in mod._settings("CRYPTO", "5m")}
    assert {s["scale_mode"] for s in mod._settings("FOREX", "15m")} == {"LEGACY", "NATURAL_STRUCTURAL"}
    assert entries == {"MARKET", "BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT"}
    assert mod.DEV_MIN_N == {"1m": 20, "5m": 20, "10m": 16, "15m": 16, "30m": 12, "1h": 12, "4h": 8}
    base = {"count": 400, "win_rate_pct": 40.0, "profit_factor": 0.7, "net_r": -30.0}
    c4h = {"count": 5, "win_rate_pct": 80.0, "profit_factor": 3.0, "net_r": 3.0, "payoff": 0.75, "break_even_wr_pct": 57.1}
    assert mod.gate_v4(c4h, base, "4h")[0]  # the OOS floor no longer scales with the legacy council's spam
    assert not mod.gate_v4(c4h, base, "15m")[0]  # 5 < 8 on the fast timeframes
    lp = mod._core({"1": [], "-1": []}, {"k": 2, "min_agree": 1, "agree_window": 0, "exit": "", "rvol_min": 0.0,
                                          "entry": "LIMIT_PULLBACK_STRICT"}, 0.5)
    assert lp["entry"] == "LIMIT_PULLBACK_STRICT" and lp["entry_frac"] == 0.25
    healthy = {"count": 19, "win_rate_pct": 63.2, "profit_factor": 1.29, "net_r": 2.16}
    assert not mod.gate_v4(c4h, healthy, "4h")[0]  # a healthy slot is never swapped on a 5-trade sample
