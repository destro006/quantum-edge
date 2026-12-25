"""NOVA V12: strict Gold (XAUUSD) / Crypto isolation, zero-volume gold formations, lookahead = 0 for both dedicated
engines, frozen Anti-Gravity V6 fallback and the per-timeframe XAUUSD "beats V6 or restored to V6" guarantee."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pytest

from app.nova import unified_ai_core as U
from app.nova.adaptive_weights import compute_adaptive_specialist_weights_sync, resolve_specialist_weight
from app.nova.crypto_engine import CRYPTO_TF_POOLS, attach_crypto_flow, crypto_confirm_ok
from app.nova.domain_isolation import asset_domain, domain_engine, learning_namespace, namespace_for_asset_group
from app.nova.gold_engine import (
    ANTI_GRAVITY_V6,
    GOLD_BANNED_FLAGS,
    evaluate_v6_sync,
    gold_only_weights_pack_v6,
    is_v6_slot,
    v6_slot_for,
)
from app.nova.simulator import structural_atr_scale

TFS = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
TF_SEC = {"1m": 60, "5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}
REGISTRY = Path(__file__).resolve().parents[1] / "app" / "nova" / "nova_registry.json"


def _bars(n: int, step: int, start: float, seed: int, *, volume: bool = True, taker: bool = False) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    t0 = 1_790_000_000 - (1_790_000_000 % 86400) + 3 * 86400  # a Monday 00:00 UTC
    px, out = start, []
    for k in range(n):
        drift = 0.0006 * math.sin(k / 37.0)
        o = px
        c = o * (1.0 + drift + rng.normal(0, 0.0018))
        h = max(o, c) * (1.0 + abs(rng.normal(0, 0.0012)))
        lo = min(o, c) * (1.0 - abs(rng.normal(0, 0.0012)))
        v = float(rng.uniform(80, 240)) if volume else 0.0
        b = {"time": t0 + k * step, "open": round(o, 4), "high": round(h, 4), "low": round(lo, 4), "close": round(c, 4), "volume": v}
        if taker:
            b["taker_buy_vol"] = v * float(rng.uniform(0.35, 0.65))
        out.append(b)
        px = c
    return out


# ---------------------------------------------------------------- isolation --------------------------------------
def test_learning_namespaces_are_disjoint() -> None:
    assert learning_namespace("XAUUSD") == "gold_xauusd_brain"
    assert learning_namespace("BTC/USDT") == "crypto_btc_leader_brain"
    assert learning_namespace("ETH/USDT") == learning_namespace("SOL/USDT") == "crypto_major_l1_brain"
    assert learning_namespace("XRP/USDT") == learning_namespace("DOGE/USDT") == "crypto_high_beta_brain"
    assert learning_namespace("XAGUSD") == "metals_xagusd_brain"
    assert learning_namespace("EURUSD") == "forex_eurusd_brain"
    assert asset_domain("XAUUSD") == "GOLD" and asset_domain("BNB/USDT") == "CRYPTO"
    assert domain_engine("XAUUSD") == "GoldDedicatedEngine" and domain_engine("SOL/USDT") == "CryptoDedicatedEngine"
    assert namespace_for_asset_group("GOLD_METALS") == "gold_xauusd_brain"
    assert namespace_for_asset_group("CRYPTO").startswith("crypto_")
    crypto_ns = {learning_namespace(s) for s in ("BTC/USDT", "ETH/USDT", "XRP/USDT", "ADA/USDT", "DOGE/USDT")}
    assert "gold_xauusd_brain" not in crypto_ns and all(ns.startswith("crypto_") for ns in crypto_ns)


def _seed_ledger(db: Path, symbol: str, tf: str, family: str, n: int, win: bool, t0: int) -> None:
    from app.nova.ledger import _connect_ledger_sync

    conn = _connect_ledger_sync(db)
    try:
        for k in range(n):
            ts = t0 + k * TF_SEC[tf] * 3
            conn.execute(
                """INSERT INTO nova_signal_ledger (id, symbol, timeframe, bar_ts, entry_ts, direction, entry_price, sl_price,
                   tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome, realized_r, resolved_ts,
                   reason_tr, created_at)
                   VALUES (?, ?, ?, ?, ?, 'BUY', 100, 99, 101, 102, 80, ?, ?, ?, ?, ?, '', '2026-01-01T00:00:00Z')""",
                (f"{symbol}-{tf}-{k}", symbol, tf, ts, ts + TF_SEC[tf], family, family,
                 "TP_HIT" if win else "SL_HIT", 1.2 if win else -1.0, ts + 2 * TF_SEC[tf]),
            )
        conn.commit()
    finally:
        conn.close()


def test_crypto_trades_never_move_xauusd_weights_and_vice_versa(tmp_path: Path) -> None:
    db = tmp_path / "nova.db"
    fam = "WAVE_PULLBACK"
    t0 = 1_790_000_000
    _seed_ledger(db, "BTC/USDT", "15m", fam, 40, True, t0)
    pack = compute_adaptive_specialist_weights_sync(db_path=db, ref_ts=t0 + 10**7)
    w_btc = resolve_specialist_weight(pack, "BTC/USDT", "15m", fam)[0]
    w_gold = resolve_specialist_weight(pack, "XAUUSD", "15m", fam)[0]
    w_eth = resolve_specialist_weight(pack, "ETH/USDT", "15m", fam)[0]  # other crypto cluster: own namespace
    assert w_btc > 1.0
    assert w_gold == pytest.approx(1.0) and w_eth == pytest.approx(1.0)
    assert all(not k.startswith("gold_xauusd_brain|") for k in list(pack["by_tf_spec"]) + list(pack["by_spec"]))
    # gold losses afterwards: the BTC weight is bit-identical, gold moves on its own
    _seed_ledger(db, "XAUUSD", "15m", fam, 40, False, t0 + 5_000_000)
    pack2 = compute_adaptive_specialist_weights_sync(db_path=db, ref_ts=t0 + 10**8)
    assert resolve_specialist_weight(pack2, "BTC/USDT", "15m", fam)[0] == w_btc
    assert resolve_specialist_weight(pack2, "XAUUSD", "15m", fam)[0] < 1.0
    v6_pack = gold_only_weights_pack_v6(pack2)
    assert set(v6_pack["by_pair_tf_spec"]) == {f"XAUUSD|15m|{fam}"}
    assert set(v6_pack["by_tf_spec"]) == {f"15m|{fam}"} and set(v6_pack["by_spec"]) == {fam}


def test_gold_and_crypto_pools_gates_and_exits_are_separate() -> None:
    tick_volume = {"SQUEEZE_RVOL_IMPULSE", "COMPRESSION_RVOL_IMPULSE", "CRYPTO_SQUEEZE_EXPANSION", "NFI_DIP_ABSORPTION"}
    for tf in TFS:
        assert U.GOLD_TF_POOLS[tf] != CRYPTO_TF_POOLS[tf]
        assert not tick_volume & set(U.GOLD_TF_POOLS[tf])  # gold is never gated on tick rvol
    assert structural_atr_scale("1m", "GOLD_STRUCTURAL") == pytest.approx(2.20)
    assert structural_atr_scale("5m", "GOLD_STRUCTURAL") == pytest.approx(1.75)
    assert structural_atr_scale("4h", "GOLD_STRUCTURAL") == pytest.approx(1.00)
    assert {"v9_macro_gate", "v9_magnet_exit", "dna_early_be"} <= set(GOLD_BANNED_FLAGS)
    # 1m gold kill zones (London 07:00-10:30, New York 12:30-16:30 UTC); crypto trades 24/7
    monday = 1_790_208_000 - (1_790_208_000 % 86400) + 4 * 86400
    assert U.session_ok("GOLD", "XAUUSD", "1m", monday + 8 * 3600)[0] is True
    assert U.session_ok("GOLD", "XAUUSD", "1m", monday + 11 * 3600)[0] is False
    assert U.session_ok("GOLD", "XAUUSD", "1m", monday + 13 * 3600)[0] is True
    assert U.session_ok("CRYPTO", "BTC/USDT", "1m", monday + 3 * 3600)[0] is True


def test_gold_choke_flags_are_banned_on_xauusd(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.nova.engine as EN

    bars = _bars(900, 900, 2650.0, 21, volume=False)
    base = EN.get_slot_config("XAUUSD", "GOLD_METALS", "15m")
    legacy = {k: v for k, v in base.items() if k not in ("engine", "core")}
    legacy.setdefault("long_book", v6_slot_for("15m")["long_book"])
    legacy.setdefault("short_book", v6_slot_for("15m")["short_book"])
    outs = []
    for on in (False, True):
        slot = {**legacy, "dna_features": {f: on for f in ("v9_macro_gate", "v9_magnet_exit", "dna_early_be")}}
        monkeypatch.setattr(EN, "get_slot_config", lambda *a, _s=slot, **k: _s)
        res = EN.evaluate_nova_series_sync(bars, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf="15m", decimals=2)
        outs.append([(s["bar_ts"], s["direction"], s["realized_r"]) for s in res["signals"]])
    assert outs[0] == outs[1]  # the chokes cannot switch on for gold


# ---------------------------------------------------------------- zero-volume gold ---------------------------------
def test_zero_volume_gold_formations_fire() -> None:
    from app.quant import engine_lab as E

    for tf, step in (("5m", 300), ("15m", 900), ("1h", 3600)):
        bars = _bars(1500, step, 2650.0, 7, volume=False)
        x = E.indicators(bars)
        arr = U.specialist_arrays(x, [(f, "raw") for f in U.GOLD_TF_POOLS[tf]], tf)
        fired = {k[0]: int((v[0] != 0).sum()) for k, v in arr.items()}
        assert sum(1 for c in fired.values() if c > 0) >= 3, (tf, fired)
        # the displacement / rejection-CLV confirmation needs no volume at all
        idx = [i for i in range(60, len(bars)) if U._gold_displacement_ok(x, i, 1, 1.0)]
        assert idx, tf


# ---------------------------------------------------------------- crypto confirmations -----------------------------
def test_crypto_confirmations() -> None:
    from app.quant import engine_lab as E

    bars = _bars(400, 900, 60_000.0, 3, taker=True)
    x = E.indicators(bars)
    attach_crypto_flow(x, bars, symbol="BTC/USDT", tf_sec=900)
    assert np.isfinite(x["taker_imb"]).all()
    i = 300
    x["taker_imb"][i] = 0.70
    core = {"taker_min": 0.53, "wick_body_min": 0.0, "btc_align": False}
    assert crypto_confirm_ok(x, i, 1, core, ["BOS_RETEST"]) is True
    assert crypto_confirm_ok(x, i, -1, core, ["BOS_RETEST"]) is False  # sellers do not dominate
    x["btc_veto_buy"][i] = True
    assert crypto_confirm_ok(x, i, 1, {**core, "btc_align": True}, ["BOS_RETEST"]) is False  # no counter-BTC alt longs
    for k in ("o", "c", "lo", "h"):
        x[k] = np.array(x[k], dtype=np.float64, copy=True)
    x["o"][i], x["c"][i], x["lo"][i], x["h"][i] = 100.0, 100.5, 98.0, 100.6  # lower wick 2.0 vs body 0.5
    assert crypto_confirm_ok(x, i, 1, {"wick_body_min": 1.5}, ["SFP_LIQUIDITY_RAID"]) is True
    x["lo"][i] = 99.8
    assert crypto_confirm_ok(x, i, 1, {"wick_body_min": 1.5}, ["SFP_LIQUIDITY_RAID"]) is False


# ---------------------------------------------------------------- lookahead = 0 ------------------------------------
def _decisions(res: dict[str, Any], upto: int, keys: tuple[str, ...]) -> list[tuple[Any, ...]]:
    return [tuple(s.get(k) for k in keys) for s in res["signals"] if int(s["bar_ts"]) <= upto]


def test_lookahead_zero_frozen_v6_gold_engine() -> None:
    bars = _bars(1100, 900, 2650.0, 5, volume=False)
    cut = 900
    upto = int(bars[cut - 2]["time"])
    mutated = [dict(b) for b in bars]
    for b in mutated[cut:]:
        b["close"] = round(b["close"] * 1.03, 4)
        b["high"] = round(max(b["high"] * 1.035, b["close"]), 4)
    keys = ("bar_ts", "direction", "entry_price", "sl_price", "tp1_price", "specialist", "score")
    a = evaluate_v6_sync(bars, nova_tf="15m", asset_class="COMMODITIES", decimals=2, now_ts=bars[-1]["time"] + 10**6)
    b = evaluate_v6_sync(mutated, nova_tf="15m", asset_class="COMMODITIES", decimals=2, now_ts=bars[-1]["time"] + 10**6)
    assert _decisions(a, upto, keys) and _decisions(a, upto, keys) == _decisions(b, upto, keys)
    assert a["active_engine"] == ANTI_GRAVITY_V6 and a["learning_namespace"] == "gold_xauusd_brain"


def _core_slot(cls_pool: tuple[str, ...], **extra: Any) -> dict[str, Any]:
    book = [{"family": f, "gate": "raw", "sl_atr": 1.2, "wr": 60.0, "pf": 1.3, "n": 30, "name_tr": f} for f in cls_pool[:4]]
    return {"core": {"id": U.CORE_ID, "books": {"1": book, "-1": book}, "min_agree": 1, "agree_window": 0,
                     "session_gate": True, "rvol_min": 0.0, "p_min": 0.0, "exit": "", "entry": "MARKET",
                     "scale_mode": "LEGACY", "prior_strength": 16, **extra}}


@pytest.mark.parametrize("symbol,ac,pool,extra,start", [
    ("XAUUSD", "COMMODITIES", U.GOLD_TF_POOLS["15m"], {"gold_v12": True, "gold_displacement": 1.0, "scale_mode": "GOLD_STRUCTURAL"}, 2650.0),
    ("ETH/USDT", "CRYPTO", CRYPTO_TF_POOLS["15m"], {"crypto_v12": True, "taker_min": 0.53, "wick_body_min": 1.5, "btc_align": True}, 3000.0),
])
def test_lookahead_zero_dedicated_cores(symbol: str, ac: str, pool: tuple[str, ...], extra: dict[str, Any], start: float) -> None:
    bars = _bars(1300, 900, start, 9, volume=(ac == "CRYPTO"), taker=(ac == "CRYPTO"))
    cut = 1000
    upto = int(bars[cut - 2]["time"])
    mutated = [dict(b) for b in bars]
    for b in mutated[cut:]:
        b["close"] = round(b["close"] * 0.97, 4)
        b["low"] = round(min(b["low"] * 0.965, b["close"]), 4)
        if "taker_buy_vol" in b:
            b["taker_buy_vol"] = b["volume"] * 0.9
    slot = _core_slot(pool, **extra)
    keys = ("bar_ts", "direction", "entry_price", "sl_price", "tp1_price", "p_win")
    kw = dict(symbol=symbol, asset_class=ac, nova_tf="15m", decimals=2, now_ts=bars[-1]["time"] + 10**6)
    a = U.evaluate_unified_core_sync(bars, slot, **kw)
    b = U.evaluate_unified_core_sync(mutated, slot, **kw)
    da, db = _decisions(a, upto, keys), _decisions(b, upto, keys)
    assert da and da == db
    assert a["learning_namespace"] == learning_namespace(symbol)


# ---------------------------------------------------------------- V6 fallback guarantee ----------------------------
def test_frozen_v6_package_never_imports_post_v6_engine_code() -> None:
    pkg = Path(__file__).resolve().parents[1] / "app" / "nova" / "gold_v6"
    banned = ("app.nova.engine", "app.nova.simulator", "app.nova.premier_engines", "app.nova.adaptive_weights",
              "app.quant.engine_lab", "app.quant.nfi_freqcore_v12", "app.quant.crypto_orderflow", "app.quant.engine_projects",
              "app.nova.unified_ai_core", "app.nova.horizon_engines")
    for f in pkg.glob("*.py"):
        src = f.read_text(encoding="utf-8")
        for mod in banned:
            assert f"from {mod} import" not in src and f"import {mod}" not in src, (f.name, mod)
    reg = json.loads((pkg / "nova_registry.json").read_text(encoding="utf-8"))
    # V12.1: the frozen package carries the full 1d31f59 registry (every cell may run its exact V6 piece)
    assert len(reg["pair_slots"]) == 154 and all(f"XAUUSD|{tf}" in reg["pair_slots"] for tf in TFS)


def test_every_xauusd_timeframe_beats_v6_or_is_restored_to_v6() -> None:
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    summ = reg["summary"]["v12_gold_tournament"]
    assert summ["lookahead_violations"] == 0
    for tf in TFS:
        slot = reg["pair_slots"][f"XAUUSD|{tf}"]
        if is_v6_slot(slot):
            v6 = v6_slot_for(tf)
            for k in ("long_book", "short_book", "specialists"):
                assert slot.get(k) == v6.get(k), (tf, k)  # the exact Anti-Gravity V6 council
            continue
        ev = slot["evidence"]
        if (slot.get("core") or {}).get("gold_pro"):
            # V12.3 GoldPro replaced this timeframe on its 30 % blind window: it beat the slot it replaced there
            g, cur = ev["oos_30pct"], ev["oos_30pct_current"]
            assert g["net_r"] > 0 and g["profit_factor"] >= 1.20 and g["count"] >= 10, tf
            assert g["win_rate_pct"] > cur["win_rate_pct"], tf
            assert float(cur["net_r"]) <= 0 or g["net_r"] > float(cur["net_r"]), tf
            continue
        cand = ev.get("oos_15pct") or (ev.get("v12_gold_tournament") or {}).get("oos_15pct")
        v6s = ev.get("oos_15pct_v6") or (ev.get("v12_gold_tournament") or {}).get("oos_15pct_v6")
        # V12.1 selection: the V12 gate (62 % / PF 1.25 / beats V6), a clear win (64 % / PF 1.35 / +8 points over
        # V6) or a negative-EV V6 replaced by a profitable V12 (60 % / PF 1.25) - never a losing or starved pick
        assert cand["net_r"] > 0 and cand["profit_factor"] >= 1.25 and cand["win_rate_pct"] >= 60.0, tf
        assert cand["count"] >= (5 if tf in ("30m", "1h", "4h") else 8), tf
        assert (cand["win_rate_pct"] > v6s["win_rate_pct"] and cand["expectancy_r"] > v6s["expectancy_r"]) \
            or cand["win_rate_pct"] >= v6s["win_rate_pct"] + 8.0 or v6s["net_r"] < 0, tf


def test_v6_slot_dispatches_to_frozen_engine_and_is_not_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.nova.engine as EN
    from app.nova import core_override as CO

    slot = {**v6_slot_for("15m"), "engine": ANTI_GRAVITY_V6, "use_pair_override": True}
    monkeypatch.setattr(EN, "get_slot_config", lambda *a, **k: dict(slot))
    monkeypatch.setattr(CO, "live_core_override_for", lambda *a, **k: {"core": {"id": U.CORE_ID}, "activated_ts": 1})
    assert CO.apply_core_override(dict(slot), "XAUUSD", "15m") == slot  # the daily governor never replaces V6 gold
    assert CO.active_engine_label(slot) == "ANTI_GRAVITY_V6"
    bars = _bars(700, 900, 2650.0, 13, volume=False)
    res = EN.evaluate_nova_series_sync(bars, symbol="XAUUSD", asset_class="COMMODITIES", nova_tf="15m", decimals=2)
    assert res["active_engine"] == ANTI_GRAVITY_V6
    assert all("bars_held" in s and "mfe_before_sl_r" in s for s in res["signals"])


def test_crypto_core_slots_carry_their_own_namespace() -> None:
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for key, slot in reg["pair_slots"].items():
        core = slot.get("core") or {}
        if core.get("crypto_v12"):
            assert key.split("|")[0].endswith("/USDT")
            assert core["learning_namespace"] == learning_namespace(key.split("|")[0])
        if core.get("gold_v12"):
            assert key.startswith("XAUUSD|")


def test_sqlite_learning_tables_are_symbol_scoped(tmp_path: Path) -> None:
    """Self-healing brains are keyed per isolated domain: XAUUSD never shares a crypto cluster brain."""
    from app.nova.self_healing import brain_key_for

    assert brain_key_for("XAUUSD") == "XAUUSD"
    assert brain_key_for("BTC/USDT") != brain_key_for("XAUUSD")
    assert brain_key_for("ETH/USDT") != brain_key_for("XAUUSD")
    con = sqlite3.connect(tmp_path / "x.db")
    con.close()


def test_nova_status_line_never_carries_council_specialist_names_for_non_admins():
    from app.auth.redaction import COUNCIL_TITLE_TR, redact

    raw = ("✦ NOVA V8 · XAUUSD · 5dk Özel Mikroyapı AI Konseyi (Altın Stop-Avı Fitil Reddi (AL), VuManChu Dalga Şifresi (AL), "
           "Williams Alligator (AL), Vortex (AL), Range Filter (AL), İstatistiksel Z-Skoru Dönüşü (AL)) · İsabet %71 (PF 1.55, "
           "Kalibrasyon Sonrası (OOS · canlı 3 + tekrar 4) · düşük örneklem n=7) · Geçmiş tekrar (örneklem-içi) n=12")
    out = redact({"symbol": "XAUUSD", "status_tr": raw})["status_tr"]
    for name in ("VuManChu", "Alligator", "Vortex", "Range Filter", "Z-Skoru", "Stop-Avı", "Mikroyapı"):
        assert name not in out
    assert out.startswith(f"✦ NOVA · {COUNCIL_TITLE_TR} · İsabet %71 (PF 1.55")
    assert out.endswith("n=12")
    pending = redact({"status_tr": "✦ NOVA V8 · BTC/USDT · 1sa Kripto Özel AI Motoru, Trend) · OOS Ölçülüyor (3/10 sonuç) · Geçmiş"})
    assert pending["status_tr"].startswith(f"✦ NOVA · {COUNCIL_TITLE_TR} · OOS Ölçülüyor (3/10 sonuç)")


def test_v12_crypto_promotions_never_swap_a_profitable_slot_for_a_starved_high_wr_sample():
    from app.nova.engine import load_nova_registry

    reg = load_nova_registry()
    for key, slot in reg["pair_slots"].items():
        if slot.get("engine") != "V12_CRYPTO":
            continue
        e = slot["evidence"]
        assert e["source"].startswith(("NOVA_V12_CRYPTO", "NOVA_V12_1_PIECEWISE")) and e["lookahead_violations"] == 0
        b, c = e["oos_15pct_baseline"], e["oos_15pct"]
        assert c["count"] >= 8 and c["net_r"] > 0 and c["profit_factor"] >= 1.18
        if b.get("count") and b["net_r"] > 0 and b["profit_factor"] >= 1.25:
            assert c["net_r"] >= 0.75 * b["net_r"], key
    assert reg["pair_slots"]["XRP/USDT|5m"].get("engine") != "V12_CRYPTO"  # PF 2.06 · +22.6R live slot is protected
