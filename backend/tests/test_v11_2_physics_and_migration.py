"""V11.2: zero-volume physics, realistic costs, natural structural scale, one open trade per side, deeper macro history,
daily blind-validated Unified AI Core overrides and the governor's active-slot report."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_nova_omni_apex import _bars  # noqa: E402

from app.nova import core_override as CO  # noqa: E402
from app.nova import engine as EN  # noqa: E402
from app.nova import horizon_engines as HZ  # noqa: E402
from app.nova.simulator import (  # noqa: E402
    DEFAULT_NOVA_EXIT,
    cost_rate_for_asset,
    simulate_nova_candidate_at,
    structural_atr_scale,
)
from app.nova.volume_proxy import has_real_volume, range_rvol, volume_or_range_rvol  # noqa: E402
from app.quant import engine_lab as E  # noqa: E402


def _x(bars: list[dict]) -> dict:
    return E.indicators(bars)


def _zero_volume(bars: list[dict], fill: float = 0.0) -> list[dict]:
    return [{**b, "volume": fill} for b in bars]


def test_zero_volume_series_use_causal_range_expansion_instead_of_a_dead_neutral_one():
    bars = _bars(600, 900, 2650.0, 5)
    for fill in (0.0, 1.0):  # no feed, or a constant filler volume: both used to pin rvol at 1.0 (gates never fired)
        x = _x(_zero_volume(bars, fill))
        assert not has_real_volume(x["v"])
        ctx = HZ.structural_context(x)
        assert bool(ctx["has_vol"][0]) is False
        assert float(np.max(ctx["rvol"])) > 1.35  # gates such as rvol >= 1.2 / 1.35 can fire again
        assert np.allclose(ctx["rvol"], ctx["range_rvol"])
        rr = range_rvol(x["h"], x["lo"])
        k = 400  # causal: the proxy at bar k only uses bars 0..k
        assert math.isclose(rr[k], range_rvol(x["h"][: k + 1], x["lo"][: k + 1])[k], rel_tol=1e-12)
    x_vol = _x(bars)  # a real volume feed keeps its exact ratios
    assert has_real_volume(x_vol["v"])
    vr = x_vol["v"] / np.maximum(np.mean(x_vol["v"]), 1e-9)
    assert volume_or_range_rvol(x_vol, vr) is vr
    assert bool(HZ.structural_context(x_vol)["has_vol"][0]) is True


def test_realistic_round_trip_costs():
    assert cost_rate_for_asset("XAUUSD", "COMMODITIES") == 0.00012
    assert cost_rate_for_asset("XAGUSD", "COMMODITIES") == 0.00025
    assert cost_rate_for_asset("EURUSD", "FOREX") == 0.00010
    assert cost_rate_for_asset("USDJPY", "FOREX") == 0.00010
    assert cost_rate_for_asset("EURJPY", "FOREX") == 0.00014
    assert cost_rate_for_asset("NAS100", "INDICES") == 0.00008
    assert cost_rate_for_asset("BTC/USDT", "CRYPTO") == 0.00080
    assert cost_rate_for_asset("DOGE/USDT", "CRYPTO") == 0.00100


def test_natural_structural_scale_keeps_the_fee_guard():
    assert structural_atr_scale("1m") == 7.20 and structural_atr_scale("1m", "NATURAL_STRUCTURAL") == 2.40
    assert structural_atr_scale("4h", "NATURAL_STRUCTURAL") == 1.00
    x = _x(_bars(700, 300, 2650.0, 9))
    leg = nat = None
    for i in range(300, 650):
        leg = simulate_nova_candidate_at(i, 1, 1.5, x, timeframe="5m", cost_rate=0.00012, decimals=2)
        nat = simulate_nova_candidate_at(i, 1, 1.5, x, timeframe="5m", cost_rate=0.00012, decimals=2, scale_mode="NATURAL_STRUCTURAL")
        if leg and nat:
            break
    assert leg and nat
    assert abs(nat["entry_price"] - nat["sl_price"]) < abs(leg["entry_price"] - leg["sl_price"])
    # fees can never become a trap: with a huge cost the natural-scale stop widens to the viable risk or is skipped
    for i in range(300, 650):
        s = simulate_nova_candidate_at(i, 1, 1.5, x, timeframe="5m", cost_rate=0.004, decimals=2, scale_mode="NATURAL_STRUCTURAL")
        if s is not None:
            assert float(s["cost_r"]) <= DEFAULT_NOVA_EXIT.max_fee_to_tp1_ratio * DEFAULT_NOVA_EXIT.tp1_r + 1e-6


def test_one_open_trade_per_side_on_recalibrated_legacy_slots(monkeypatch):
    bars = _bars(1500, 300, 100.0, 3)
    real = EN.get_slot_config
    base = EN.evaluate_nova_series_sync(bars, symbol="BTC/USDT", asset_class="CRYPTO", nova_tf="5m", decimals=2)["signals"]
    monkeypatch.setattr(EN, "get_slot_config", lambda s, g, tf: {**real(s, g, tf), "one_open_per_side": True})
    sigs = EN.evaluate_nova_series_sync(bars, symbol="BTC/USDT", asset_class="CRYPTO", nova_tf="5m", decimals=2)["signals"]
    assert len(sigs) <= len(base)
    last_exit = {"BUY": -1, "SELL": -1}
    for s in sorted(sigs, key=lambda z: z["bar_ts"]):
        assert s["bar_ts"] >= last_exit[s["direction"]], "a same-side trade opened while the previous one was open"
        last_exit[s["direction"]] = int(s["resolved_ts"] or 10**12) - 300  # the exit bar's open time


def test_deeper_macro_history_ranges_stay_native():
    from app.market.history import RANGE_DAYS_MAP, resolve_effective_timeframe
    from app.nova.router import native_loader_range

    assert RANGE_DAYS_MAP["2A"] == 60 and RANGE_DAYS_MAP["2Y"] == 730 and RANGE_DAYS_MAP["40G"] == 40
    for tf, rk in (("15m", "2A"), ("30m", "2A"), ("10m", "40G"), ("1h", "8A"), ("4h", "2Y")):
        assert resolve_effective_timeframe(tf, rk)[0] == tf, (tf, rk)
    assert native_loader_range("EURUSD", "4h") == "2Y" and native_loader_range("XAUUSD", "15m") == "2A"
    assert native_loader_range("NAS100", "1h") == "8A"
    assert native_loader_range("BTC/USDT", "4h") == "1Y"  # crypto windows unchanged


def test_core_override_store_apply_and_locked_cells(tmp_path, monkeypatch):
    store = CO.reset_for_tests(tmp_path / "nova.db")
    core = {"id": "UNIFIED_AI_CORE_V11", "books": {"1": [], "-1": []}, "p_min": 0.56, "entry": "MARKET"}
    store.activate("EURUSD|15m", core, {"holdout": {"count": 9, "win_rate_pct": 66.7}})
    legacy = {"symbol": "EURUSD", "timeframe": "15m", "long_book": []}
    slot = CO.apply_core_override(legacy, "EURUSD", "15m")
    assert slot["core"] == core and slot["core_override"]["source"] == CO.SOURCE
    assert CO.active_engine_label(slot) == "UNIFIED_AI_CORE_OVERRIDE" and CO.active_engine_label(legacy) == "LEGACY"
    monkeypatch.setattr(CO, "locked_cells", lambda: frozenset({"EURUSD|15m"}))
    assert CO.apply_core_override(legacy, "EURUSD", "15m") is legacy  # locked winners are never overridden
    monkeypatch.undo()
    store.deactivate("EURUSD|15m")
    assert CO.apply_core_override(legacy, "EURUSD", "15m") is legacy
    CO.reset_for_tests(None)


def test_daily_core_search_is_blind_and_honest():
    bars = _bars(1400, 3600, 100.0, 21)
    x = _x(bars)
    res = CO.search_core_override_sync(x, symbol="BTC/USDT", asset_class="CRYPTO", tf="1h", decimals=2, base_signals=[],
                                       time_budget_sec=60.0)
    assert res["promote"] in (True, False) and res.get("reason_tr")
    if "holdout" in res:
        assert res["lookahead_violations"] == 0 and res["cut_ts"] == int(x["t"][210 + int(0.7 * (len(bars) - 210))])
        if res["promote"]:
            h = res["holdout"]
            assert h["count"] >= 8 and h["win_rate_pct"] >= 60.0 and h["profit_factor"] >= 1.20 and h["net_r"] > 0
    short = CO.search_core_override_sync(_x(bars[:400]), symbol="BTC/USDT", asset_class="CRYPTO", tf="1h", decimals=2,
                                         base_signals=[])
    assert short["promote"] is False


def test_governor_reports_the_active_engine_and_registry_fingerprint():
    from app.nova.daily_accuracy_governor import active_slot_info, registry_fingerprint

    reg = EN.load_nova_registry()
    core_keys = [k for k, v in reg["pair_slots"].items() if (v.get("core") or {}).get("id") == "UNIFIED_AI_CORE_V11"]
    assert core_keys
    sym, tf = core_keys[0].split("|")
    info = active_slot_info(sym, "CRYPTO" if "/" in sym else "FOREX", tf)
    assert info["active_engine"] == "UNIFIED_AI_CORE" and info["one_open_per_side"] is True
    fp = registry_fingerprint()
    assert isinstance(fp, str) and len(fp) == 16


def test_v11_2_redaction_strips_indicator_text_and_entry_feature_vectors() -> None:
    """Guests / members never receive indicator names, values or entry feature vectors (WS hydration + sim frames)."""
    import json
    import re

    from app.auth.redaction import needs_redaction, redact, scrub_indicators

    sig = {"id": 1, "symbol": "BTC/USDT", "direction": "BUY", "entry_low": 1.0, "stop_loss": 0.9, "rr_ratio": 3.2,
           "reasoning": "Macro 4H EMA50 49801.02 vs EMA200 50932.24, ADX 28.9, Daily Range 47513.97–53702.99",
           "pattern_name": "Makro 4S Geri Çekilme (EMA 50/200 + Fib 0.618)", "hurst_proxy": 0.53, "kaufman_er": 0.24,
           "pillars": {"technical_score": 61}}
    snap = json.dumps({"kaufman_er_20": 0.24, "vwap_zscore": -0.6, "squeeze_zscore": -0.5, "hurst_proxy": 0.53})
    frame = {"type": "signal_hydration", "data": {"signals_by_style": {"ALL": [sig]},
             "signal_sim_report": {"open_trades": [{"symbol": "BTC/USDT", "entry_snapshot_json": snap}]}}}
    raw = json.dumps(frame)
    assert needs_redaction(raw)
    out = json.dumps(redact(json.loads(raw)), ensure_ascii=False)
    for tok in ("EMA", "ADX", "Fib", "kaufman", "hurst", "zscore", "49801"):
        assert not re.search(tok, out, re.IGNORECASE), tok
    red = redact(json.loads(raw))["data"]
    s = red["signals_by_style"]["ALL"][0]
    assert s["pattern_name"] == "Makro 4S Geri Çekilme" and "1:3.2" in s["reasoning"]
    assert "hurst_proxy" not in s and s["pillars"] == {"technical_score": 61}  # trading fields stay intact
    assert red["signal_sim_report"]["open_trades"][0] == {"symbol": "BTC/USDT"}
    assert scrub_indicators("Likidite Süpürmesi") == "Likidite Süpürmesi"
    from app.auth.redaction import rule_label

    blocked = redact({"direction": "NEUTRAL", "entry_low": 1.0, "stop_loss": 0.9,
                      "htf_bias": "Üst Zaman Dilimi Uyumsuz: HTF uyumu -0.77 < +0.20 veya EMA100 eğimi ters",
                      "block_reason": "RSI(4) / Aşırı Alım Koruması (RSI4=81.4, VWAP=+4.06 ATR)"})
    assert blocked["htf_bias"] == "Üst Zaman Dilimi Uyumsuz" and blocked["block_reason"] == "Aşırı Alım Koruması"
    assert rule_label("Piyasa kapalı") == "Piyasa kapalı"
    ev = redact({"events": [{"headline_en": "AUDUSD (INTRADAY) early exit leak fixed -> ATR trailing & TP extension enabled",
                             "reason_tr": "ETH/USDT INTRADAY [STRONG_TREND] ADX 37 (-1.00R) -> Min. skor eşiği +3.0p artırıldı",
                             "title": "Bitcoin RSI hits a 3-month high", "kind": "VWAP"}]})["events"][0]
    assert "ATR" not in ev["headline_en"] and "ADX" not in ev["reason_tr"] and "artırıldı" in ev["reason_tr"]
    assert ev["title"] == "Bitcoin RSI hits a 3-month high" and ev["kind"] == "VWAP"  # news titles / enum codes kept
    from app.auth import guard

    assert guard._starts("/api/signals", guard.REDACT_PREFIXES) and not guard._starts("/api/signals", guard.NO_REDACT_PREFIXES)
    assert guard.needs_http_redaction("/api/signals") and guard.needs_http_redaction("/api/market/BTC/USDT/analysis")
    assert not guard.needs_http_redaction("/api/market/history") and not guard.needs_http_redaction("/api/market/BTC/USDT/candles")
    assert not guard.needs_http_redaction("/api/auth/me") and not guard.needs_http_redaction("/api/health")
    chart = redact({"indicators": {"ema20": [{"time": 1, "value": 2.0}], "ema50": [], "ema200": [], "vwap": []},
                    "custom_lines": [{"label": "EMA 20", "points": []}], "oscillators": {"rsi": {"enabled": True}},
                    "signal": {"direction": "BUY", "entry_low": 1.0, "stop_loss": 0.9, "hurst_proxy": 0.5}})
    assert chart["indicators"]["ema20"] == [{"time": 1, "value": 2.0}] and chart["custom_lines"][0]["label"] == "EMA 20"
    assert chart["oscillators"] == {"rsi": {"enabled": True}} and "hurst_proxy" not in chart["signal"]
    em = redact({"engine_metrics": {"rsi": 63.2, "delta_zscore": 0.06, "veto_type": "RSI_EXHAUSTION", "engine_version": "v12.0",
                                    "live_features": {"kaufman_er_20": 0.11, "rsi_centered": 0.26}},
                 "gates": [{"key": "ADX", "label_tr": "ADX > 20", "passed": True, "detail_tr": ""},
                           {"key": "HTF", "label_tr": "4S/1S Trend Onayı", "passed": False}]})
    assert em["engine_metrics"]["engine_version"] == "v12.0" and em["engine_metrics"]["veto_type"].startswith("QAI_FILTER_")
    assert not {"rsi", "delta_zscore", "live_features"} & set(em["engine_metrics"])
    assert em["gates"][0]["key"].startswith("QAI_FILTER_") and em["gates"][0]["label_tr"] == "Quantum AI filtresi"
    assert em["gates"][1] == {"key": "HTF", "label_tr": "4S/1S Trend Onayı", "passed": False}
    lesson = redact({"lessons": [{"direction": "SELL", "pnl_r": -0.06, "adx": 30.8, "chop": 47.2, "utc_hour": 17}]})
    assert lesson["lessons"][0] == {"direction": "SELL", "pnl_r": -0.06, "utc_hour": 17}
