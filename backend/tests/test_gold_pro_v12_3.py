"""NOVA V12.3 GoldProEngine: causality (lookahead = 0), gates, cooldown, harvest exit, isolation and registry."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.nova import unified_ai_core as U
from app.nova.gold_engine import GOLD_PRO_ENGINE, GoldProEngine, is_gold_pro_slot
from app.nova.simulator import DEFAULT_NOVA_EXIT, GOLD_MAX_HOLD, GOLD_PRO_EXITS, simulate_nova_candidate_at
from app.quant import engine_lab as E

REG = Path(__file__).resolve().parents[1] / "app" / "nova" / "nova_registry.json"


def _bars(n: int = 2600, seed: int = 7, tf_sec: int = 300) -> list[dict]:
    rng = np.random.default_rng(seed)
    t0 = 1_796_000_400  # a Monday 00:00 UTC grid aligned to 5m
    px = 2650.0 + np.cumsum(rng.normal(0, 1.1, n) + 0.08 * np.sin(np.arange(n) / 90.0))
    out = []
    for i in range(n):
        o = px[i - 1] if i else px[0]
        c = px[i]
        hi = max(o, c) + abs(rng.normal(0, 0.7))
        lo = min(o, c) - abs(rng.normal(0, 0.7))
        out.append({"time": t0 + i * tf_sec, "open": float(o), "high": float(hi), "low": float(lo), "close": float(c), "volume": 0.0})
    return out


def _books() -> dict:
    fams = [f for f, _ in U.GOLD_PRO_POOL if f != "ALPHATREND"]
    mk = lambda d: [{"family": f, "gate": "st_wave", "sl_atr": 1.55, "wr": 60.0, "n": 20, "name_tr": f} for f in fams]  # noqa: E731
    return {"1": mk(1), "-1": mk(-1)}


def _run(x: dict, core: dict, tf: str = "5m", symbol: str = "XAUUSD", end_idx=None):
    fams = [(m["family"], m.get("gate", "raw")) for d in ("1", "-1") for m in core["books"][d]]
    arrays = U.specialist_arrays(x, fams, tf)
    cands = U.build_candidates(x, arrays, core, symbol=symbol, asset_class="METAL" if symbol == "XAUUSD" else "CRYPTO",
                               tf=tf, decimals=2, warmup=210, end_idx=end_idx)
    return cands, U.decide([dict(c) for c in cands], core, x=x, tf_sec={"5m": 300, "10m": 600}.get(tf, 300), use_meta=False)


def test_gold_pro_exit_and_hold_tables_match_spec():
    for tf, (tp1, be) in {"5m": (0.75, 0.59), "10m": (0.78, 0.62), "15m": (0.80, 0.64), "30m": (0.85, 0.68), "1h": (0.88, 0.70)}.items():
        p = GOLD_PRO_EXITS[tf]
        assert (p.tp1_r, p.be_trigger_r, p.tp1_part, p.lock_r_after_tp1, p.lock_cost_plus_r, p.tp2_r, p.trail_atr_mult, p.be_buffer_r) == (
            tp1, be, 0.65, 0.22, 0.18, 2.30, 1.85, 0.10)
    assert GOLD_MAX_HOLD == {"1m": 45, "5m": 36, "10m": 32, "15m": 28, "30m": 24, "1h": 22, "4h": 18}
    assert U.GOLD_PRO_SL_COOLDOWN["5m"] == 6 and U.GOLD_PRO_SL_COOLDOWN["10m"] == 3 and U.GOLD_PRO_SL_COOLDOWN["1h"] == 2
    core = GoldProEngine.core(_books())
    assert core["gold_pro"] and core["sl_atr_mult"] == 1.55 and core["scale_mode"] == "GOLD_STRUCTURAL"


def test_macro_and_session_gates():
    x = {"c": np.array([101.0, 99.0]), "ema50": np.array([100.0, 100.0]), "ema200": np.array([100.0, 100.0])}
    assert U.gold_pro_macro_ok(x, 0, 1) and not U.gold_pro_macro_ok(x, 0, -1)
    assert U.gold_pro_macro_ok(x, 1, -1) and not U.gold_pro_macro_ok(x, 1, 1)
    x2 = {"c": np.array([101.0]), "ema50": np.array([99.0]), "ema200": np.array([100.0])}  # ema50 well below ema200
    assert not U.gold_pro_macro_ok(x2, 0, 1)
    day = 1_795_996_800  # 00:00 UTC
    assert U.gold_pro_session_ok("5m", day + 390 * 60) and U.gold_pro_session_ok("5m", day + 1050 * 60)
    assert not U.gold_pro_session_ok("5m", day + 385 * 60) and not U.gold_pro_session_ok("15m", day + 1055 * 60)
    assert U.gold_pro_session_ok("1h", day + 120 * 60)  # 30m / 1h / 4h are not session-gated


def test_max_hold_override_is_opt_in_and_caps_the_trade():
    x = E.indicators(_bars())
    i = 900
    base = simulate_nova_candidate_at(i, 1, 1.55, x, timeframe="5m", cost_rate=0.00012, decimals=2, exit_plan=DEFAULT_NOVA_EXIT)
    same = simulate_nova_candidate_at(i, 1, 1.55, x, timeframe="5m", cost_rate=0.00012, decimals=2, exit_plan=DEFAULT_NOVA_EXIT, max_hold_override=0)
    assert base == same
    capped = simulate_nova_candidate_at(i, 1, 1.55, x, timeframe="5m", cost_rate=0.00012, decimals=2, exit_plan=GOLD_PRO_EXITS["5m"], max_hold_override=36)
    assert capped["resolved"] and capped["exit_bar_idx"] - (i + 1) <= 36


def test_gold_pro_decisions_are_causal_lookahead_zero():
    bars = _bars()
    core = GoldProEngine.core(_books())
    x_full = E.indicators(bars)
    _, taken_full = _run(x_full, core)
    cut = 1900
    x_cut = E.indicators(bars[:cut])
    _, taken_cut = _run(x_cut, core)
    # every trade that entered and exited before the cut is identical with or without the future bars
    full = [(c["i"], c["d"], round(c["sim"]["net_r"], 6)) for c in taken_full if c["exit_bar_idx"] is not None and c["exit_bar_idx"] < cut - 1]
    part = [(c["i"], c["d"], round(c["sim"]["net_r"], 6)) for c in taken_cut if c["exit_bar_idx"] is not None and c["exit_bar_idx"] < cut - 1]
    assert full and full == part


def test_gold_pro_gates_one_trade_per_side_and_cooldown():
    bars = _bars(seed=11)
    core = GoldProEngine.core(_books())
    x = E.indicators(bars)
    cands, taken = _run(x, core)
    assert taken
    last_exit = {1: -1, -1: -1}
    last_loss = {1: -10**9, -1: -10**9}
    for c in taken:
        d, i = c["d"], c["i"]
        assert U.gold_pro_session_ok("5m", c["bar_ts"])
        # trend-aligned, or a sweep-reclaim reversal at an extreme with a strong rejection close
        assert U.gold_pro_macro_ok(x, i, d) or (
            any(m in U.SWEEP_FAMILIES for m in c["members"]) and U.gold_pro_sweep_reversal_ok(x, i, d))
        assert i > last_exit[d]  # never stacked on an open same-direction trade
        assert i - last_loss[d] >= 6  # 30-minute cooldown after a losing exit on 5m
        assert c["plan"].profile_code == "GOLD_PRO"
        last_exit[d] = c["exit_bar_idx"]
        if c["sim"]["resolved"] and c["sim"]["net_r"] < 0:
            last_loss[d] = c["exit_bar_idx"]
        assert c["sim"]["exit_bar_idx"] - (i + 1) <= GOLD_MAX_HOLD["5m"]


def test_gold_pro_flag_never_touches_crypto():
    bars = _bars(seed=3)
    x = E.indicators(bars)
    books = _books()
    plain = {**GoldProEngine.core(books), "gold_pro": False, "gold_v12": False, "sl_atr_mult": 0, "scale_mode": "LEGACY"}
    with_flag = {**plain, "gold_pro": True}
    a, _ = _run(x, plain, symbol="BTC/USDT")
    b, _ = _run(x, with_flag, symbol="BTC/USDT")
    assert [(c["i"], c["d"], c["sim"]["net_r"]) for c in a] == [(c["i"], c["d"], c["sim"]["net_r"]) for c in b]


def test_router_deep_gold_loader_only_for_xauusd_5m_10m():
    from app.market.history import resolve_effective_timeframe
    from app.nova import router as R

    assert R.native_loader_range("XAUUSD", "5m") == "2A" and R.native_loader_range("XAUUSD", "10m") == "2A"
    assert R._loader_max_bars("XAUUSD", "5m", "2A") >= 17280
    assert resolve_effective_timeframe("5m", "2A", R._loader_max_bars("XAUUSD", "5m", "2A"))[0] == "5m"  # stays native
    assert R.native_loader_range("XAUUSD", "15m") == R.MACRO_NATIVE_LOADER_RANGE_FOR_TF["15m"]
    assert R.native_loader_range("BTC/USDT", "5m") == R.NATIVE_LOADER_RANGE_FOR_TF["5m"]
    assert R.native_loader_range("EURUSD", "5m") == R.MACRO_NATIVE_LOADER_RANGE_FOR_TF["5m"]
    assert R._loader_max_bars("BTC/USDT", "5m", "20G") == 0


def test_registry_gold_pro_slots_use_true_train_end_cutoff():
    reg = json.loads(REG.read_text(encoding="utf-8"))
    summ = reg["summary"]["v12_3_gold_pro"]
    assert summ["lookahead_violations"] == 0
    for key, sel in summ["selected"].items():
        slot = reg["pair_slots"][key]
        if sel == "G":
            assert is_gold_pro_slot(slot) and slot["engine"] == GOLD_PRO_ENGINE
            ev = slot["evidence"]
            assert slot["calibration_cutoff_ts"] == ev["cut_ts"]
            oos = ev["oos_30pct"]
            assert oos["count"] >= 10 and oos["net_r"] > 0 and oos["profit_factor"] >= 1.20
            assert oos["win_rate_pct"] > ev["oos_30pct_current"]["win_rate_pct"]
            assert (ev["last_ts"] - ev["cut_ts"]) >= 14 * 86400  # a real blind window, not 2.5 days
        else:
            assert not is_gold_pro_slot(slot)
    assert summ["selected"]["XAUUSD|5m"] == "G"


def _head_registry() -> dict | None:
    try:
        out = subprocess.run(["git", "show", "db5b44a:backend/app/nova/nova_registry.json"], capture_output=True, text=True,
                             cwd=REG.parents[3], timeout=30, check=True).stdout
        return json.loads(out)
    except Exception:
        return None


def test_registry_non_gold_cells_untouched():
    old = _head_registry()
    if old is None:
        pytest.skip("git history not available")
    new = json.loads(REG.read_text(encoding="utf-8"))
    repaired = set((new["summary"].get("v12_3_bidirectional") or {}).get("repaired") or {})
    for key, slot in old["pair_slots"].items():
        if key.startswith("XAUUSD|") or key in repaired:
            continue
        assert new["pair_slots"].get(key) == slot, key
    # kept / repaired slots keep their cutoff (audit or bidirectional repair only, never a new OOS start)
    for k in repaired:
        assert new["pair_slots"][k]["calibration_cutoff_ts"] == old["pair_slots"][k]["calibration_cutoff_ts"], k
    for tf in ("1m", "10m", "15m", "30m", "1h", "4h"):
        k = f"XAUUSD|{tf}"
        assert new["pair_slots"][k]["calibration_cutoff_ts"] == old["pair_slots"][k]["calibration_cutoff_ts"]


def _legacy_sides(slot: dict) -> tuple[int, int]:
    return len(slot.get("long_book") or []), len(slot.get("short_book") or [])


def test_every_registry_slot_is_bidirectional():
    """No slot may be saved with an empty / thin long or short book (XAUUSD 30m and ADA 30m had long = [])."""
    reg = json.loads(REG.read_text(encoding="utf-8"))
    for key, slot in reg["pair_slots"].items():
        if U.is_core_slot(slot):
            assert U.books_bidirectional_ok(slot["core"].get("books")), key
        else:
            lo, sh = _legacy_sides(slot)
            assert lo >= 2 and sh >= 2, (key, lo, sh)
        assert len(slot.get("long_book") or []) >= 2 and len(slot.get("short_book") or []) >= 2, key
    assert not U.books_bidirectional_ok({"1": [], "-1": [{"family": "SMC_LIQ_SWEEP"}, {"family": "BOS_RETEST"}]})
    assert not U.books_bidirectional_ok({"1": [{"family": "SMC_LIQ_SWEEP"}, {"family": "ALPHATREND"}],
                                         "-1": [{"family": "SMC_LIQ_SWEEP"}, {"family": "BOS_RETEST"}]})


def test_core_books_from_never_returns_one_sided():
    import sys

    sys.path.insert(0, str(REG.parents[3] / "tools"))
    from nova_v11_unified_core import CoreLab

    row = lambda f, sc: {"family": f, "gate": "st_wave", "sl_atr": 1.5, "score": sc, "wr": 60.0, "pf": 1.4, "n": 20, "name_tr": f}  # noqa: E731
    one_sided = {1: [], -1: [row("SMC_LIQ_SWEEP", 1.0), row("BOS_RETEST", 0.8)]}
    assert CoreLab.books_from(one_sided, 4) is None
    both = {1: [row("SMC_LIQ_SWEEP", 1.0), row("NY_13UTC_ORB_BREAKOUT", 0.7)], -1: [row("GOLD_STOP_HUNT_WICK", 1.0), row("BOS_RETEST", 0.8)]}
    books = CoreLab.books_from(both, 4)
    assert books and len(books["1"]) >= 2 and len(books["-1"]) >= 2


def test_core_entry_ts_is_the_real_fill_bar():
    """A confirmation / limit entry that fills bars later is reported (and drawn) on the fill bar, not the signal bar."""
    bars = _bars(seed=5)
    x = E.indicators(bars)
    core = {**GoldProEngine.core(_books()), "entry": "BODY_CLOSE_STRICT"}
    cands, _ = _run(x, core)
    assert cands
    late = 0
    for c in cands:
        eb = c["sim"]["entry_bar_idx"]
        if eb < len(x["t"]):
            assert c["entry_ts"] == int(x["t"][eb])
            late += int(eb > c["i"] + 1)
    assert late > 0  # some confirmations really filled later than the next bar
    sig = U._signal_dict({**cands[0], "p_win": 0.6, "p_bayes": 0.6}, symbol="XAUUSD", tf="5m", tf_tr="5dk", tf_sec=300, n=len(x["t"]),
                         cls="GOLD", micro_profile="")
    assert sig["entry_ts"] == cands[0]["entry_ts"]


def test_climax_chase_guard_requires_pullback_on_shock_bars():
    x = {"atr": np.array([1.0, 1.0]), "h": np.array([103.0, 101.0]), "lo": np.array([100.0, 100.0]),
         "o": np.array([100.2, 100.2]), "c": np.array([102.9, 100.9])}
    assert U.is_climax_chase(x, 0, 1, "SESSION_MACRO_BREAKOUT")  # 3 ATR bull shock bar, long breakout: chase
    assert not U.is_climax_chase(x, 0, -1, "SESSION_MACRO_BREAKOUT")  # against the bar: not a chase
    assert not U.is_climax_chase(x, 0, 1, "GOLD_STOP_HUNT_WICK")  # sweep families fade, they never chase
    assert not U.is_climax_chase(x, 1, 1, "SESSION_MACRO_BREAKOUT")  # normal 1 ATR bar
    bars = _bars(seed=21)
    xx = E.indicators(bars)
    cands, _ = _run(xx, GoldProEngine.core(_books()))
    for c in cands:
        if U.is_climax_chase(xx, c["i"], c["d"], c["lead"]):
            assert c["sim"].get("entry_fill") in ("LIMIT", None) or c["sim"]["outcome"] == "OPEN"


def test_sweep_reversal_allows_counter_macro_v_bottom_only_at_an_extreme():
    n = 40
    t = np.arange(n) * 1800 + 1_795_996_800
    c = np.full(n, 100.0)
    h = np.full(n, 100.5)
    lo = np.full(n, 99.5)
    lo[-1], c[-1], h[-1] = 92.0, 100.2, 100.4  # deep raid below the session VWAP band, strong close back up
    x = {"t": t, "h": h, "lo": lo, "c": c}
    assert U.gold_pro_sweep_reversal_ok(x, n - 1, 1)
    c2 = c.copy()
    c2[-1] = 93.0  # same raid but closes near the low: no rejection, no reversal
    assert not U.gold_pro_sweep_reversal_ok({"t": t, "h": h, "lo": lo, "c": c2}, n - 1, 1)
    assert not U.gold_pro_sweep_reversal_ok(x, n - 2, 1)  # a quiet bar is not an extreme


def test_ledger_replay_follows_the_current_chain_of_the_same_slot(tmp_path):
    """A shorter-window evaluation (e.g. right after boot) emitted a shifted chain; the full evaluation replaces the
    replay rows of the same slot inside its span instead of mixing both chains on the badge."""
    import time as _t

    from app.nova.ledger import sync_and_read_nova_ledger_sync

    def sig(bar_ts: int, d: str, px: float, oc: str, r: float) -> dict:
        return {"id": f"nova5-XAUUSD-5m-{bar_ts}", "symbol": "XAUUSD", "timeframe": "5m", "bar_ts": bar_ts,
                "entry_ts": bar_ts + 300, "direction": d, "entry_price": px, "sl_price": px - 1 if d == "BUY" else px + 1,
                "tp1_price": px + 1, "tp2_price": px + 2, "score": 0.7, "specialist": "X", "specialist_label_tr": "X",
                "outcome": oc, "outcome_label_tr": oc, "realized_r": r, "resolved_ts": bar_ts + 900, "reason_tr": "t"}

    db = tmp_path / "chain.db"
    t0 = int(_t.time()) - 40 * 86400
    t0 -= t0 % 300
    short_chain = [sig(t0, "BUY", 100.0, "SL_HIT", -1.0), sig(t0 + 300, "BUY", 100.5, "SL_HIT", -1.0), sig(t0 + 600, "SELL", 99.0, "TP_HIT", 0.8)]
    sync_and_read_nova_ledger_sync("XAUUSD", "5m", short_chain, db_path=db, slot_fp="GP")
    full_chain = [sig(t0, "SELL", 100.2, "TP_HIT", 0.9), sig(t0 + 900, "BUY", 101.0, "TP_HIT", 0.7)]
    rows = sync_and_read_nova_ledger_sync("XAUUSD", "5m", full_chain, db_path=db, slot_fp="GP")
    mine = sorted((r["bar_ts"], r["direction"]) for r in rows if r.get("slot_fp") == "GP")
    assert mine == [(t0, "SELL"), (t0 + 900, "BUY")]
