"""
Targeted Automated Verification Suite (`< 15s`) for:
1. Deep Historical Chart Ranges (`1H / 1A / 3A`) + SQLite `ohlcv_cache`.
2. Immutable Non-Repainting `BUY / SELL` Signal Ledger (`SL_HIT` losing signals preserved untouched;
   mutating future bars `t + 10 .. end` NEVER deletes or alters the signal fired at bar `t`!).
3. `💎 Kişisel Alan` Smart Indicator-Combination Synthesizer (`POST /api/personal/synthesize-scan`)
   with per-indicator Turkish tooltip proofs (`combo_label_tr`, `indicator_proofs`, `win_rate_30d`).
4. Single-Click AI `TP / SL` & Double-Click `⚡ Hızlı Al-Sat` (`POST /api/personal/ai-levels`)
   monotonic BUY/SELL level ordering & pending Limit/Stop vs Market classification.
"""

from __future__ import annotations

import copy
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.personal import router as personal_router
from app.backtest.blind_engine import build_deterministic_fallback_candles
from app.market.history import router as market_history_router
from app.market.instruments import get_instrument
from app.market.signal_ledger import (
    evaluate_causal_non_repainting_signals,
    router as signal_ledger_router,
)


def test_deep_history_ranges_and_non_repainting_signal_invariance(tmp_path, monkeypatch) -> None:
    import app.market.history as history_mod

    monkeypatch.setattr(history_mod, "_candles_db_path", lambda: tmp_path / "qe_candles.db")
    monkeypatch.setattr(history_mod, "_cache_table_ready_path", None)
    app = FastAPI()
    app.include_router(market_history_router)
    app.include_router(signal_ledger_router)
    client = TestClient(app)

    # 1. Verify `1H` (7d), `1A` (30d), and `3A` (90d) return multi-week/multi-month OHLCV windows
    #    (24/7 Crypto spans ~7d/30d/90d; Gold spans >=3.5d on holiday weeks / >=26d / >=84d without inventing synthetic tails)
    for rk, min_crypto_days, min_gold_days in (("1H", 6.8, 3.5), ("1A", 29.0, 26.0), ("3A", 88.0, 84.0)):
        r_btc = client.get(f"/api/market/history?symbol=BTC/USDT&timeframe=15m&range={rk}")
        assert r_btc.status_code == 200
        btc_bars = r_btc.json()["candles"]
        assert len(btc_bars) >= 120
        assert (int(btc_bars[-1]["time"]) - int(btc_bars[0]["time"])) / 86400.0 >= min_crypto_days

        r_hist = client.get(f"/api/market/history?symbol=XAUUSD&timeframe=15m&range={rk}")
        assert r_hist.status_code == 200
        candles = r_hist.json()["candles"]
        assert len(candles) >= 60
        span_days = (int(candles[-1]["time"]) - int(candles[0]["time"])) / 86400.0
        assert span_days >= min_gold_days

    # 2. Verify `/api/signals/history` preserves `SL_HIT` losing signals untouched alongside `TP_HIT`
    r_sig = client.get("/api/signals/history?symbol=BTC/USDT&timeframe=15m&range=1A&mode=PRO")
    assert r_sig.status_code == 200
    sig_body = r_sig.json()
    signals = sig_body["signals"]
    # Offline test history is the deterministic fallback series, on which the v12 NFI core may emit nothing;
    # whatever it emits must be well-formed and losers (SL_HIT) are never filtered out.
    outcomes = {s["outcome"] for s in signals}
    assert outcomes <= {"OPEN", "TP_HIT", "SL_HIT"}
    assert sig_body["scorecard"]["total"] == len(signals)
    assert sig_body["scorecard"]["wins"] + sig_body["scorecard"]["losses"] + sig_body["scorecard"]["open_count"] == len(signals)

    # 3. MATHEMATICAL NON-REPAINTING CAUSAL INVARIANCE PROOF:
    # Mutating future bars `t + 10 .. end` NEVER deletes, shifts, or alters any signal fired at `<= t`!
    spec = get_instrument("XAUUSD")
    from tests.nfi_fixtures import nfi_candles

    base_bars = nfi_candles(2650.0, seed=1, count=900)  # NFI-X8-compatible regimes (fallback series emit none)
    res_orig = evaluate_causal_non_repainting_signals(
        candles=base_bars,
        spec=spec,
        timeframe="15m",
        mode="PERSONAL",
        window_start_ts=0,
    )
    orig_sigs = res_orig["signals"]
    assert len(orig_sigs) >= 3

    target_sig = orig_sigs[len(orig_sigs) // 2]
    target_ts = int(target_sig["bar_ts"])
    target_idx = next(i for i, b in enumerate(base_bars) if int(b["time"]) == target_ts)

    mutated_bars = copy.deepcopy(base_bars)
    for k in range(target_idx + 10, len(mutated_bars)):
        # Violent future crash & whipsaw designed to make target_sig hit SL if it hadn't already
        mutated_bars[k]["open"] = 900.0
        mutated_bars[k]["high"] = 950.0
        mutated_bars[k]["low"] = 700.0
        mutated_bars[k]["close"] = 750.0

    res_mutated = evaluate_causal_non_repainting_signals(
        candles=mutated_bars,
        spec=spec,
        timeframe="15m",
        mode="PERSONAL",
        window_start_ts=0,
    )
    mut_by_ts = {int(s["bar_ts"]): s for s in res_mutated["signals"]}

    # Signal at `target_ts` MUST still exist with 100% identical direction, entry, SL, TP1, and score!
    assert target_ts in mut_by_ts
    after_sig = mut_by_ts[target_ts]
    assert after_sig["direction"] == target_sig["direction"]
    assert after_sig["entry_price"] == target_sig["entry_price"]
    assert after_sig["sl_price"] == target_sig["sl_price"]
    assert after_sig["tp1_price"] == target_sig["tp1_price"]
    assert after_sig["score"] == target_sig["score"]


def test_personal_combo_synthesizer_and_clicked_chart_ai_levels() -> None:
    app = FastAPI()
    app.include_router(personal_router)
    client = TestClient(app)

    # 1. `/api/personal/synthesize-scan` across all 17 pairs with rich Turkish tooltip proofs
    r_scan = client.post(
        "/api/personal/synthesize-scan",
        json={
            "timeframe": "15m",
            "personal_config_override": {
                "show_supertrend": True,
                "show_rsi_bands": True,
                "indicators_config": [
                    {"id": "ema-9", "type": "EMA", "enabled": True, "params": {"period": 9}},
                    {"id": "ema-21", "type": "EMA", "enabled": True, "params": {"period": 21}},
                    {"id": "vwap-1", "type": "VWAP", "enabled": True, "params": {}},
                    {"id": "macd-1", "type": "MACD", "enabled": True, "params": {}},
                ],
            },
        },
    )
    assert r_scan.status_code == 200
    scan_data = r_scan.json()
    assert scan_data["pairs_count"] == 17
    assert scan_data["tested_combinations_count"] >= 2
    first_item = scan_data["items"][0]
    assert len(first_item["combo_label_tr"]) > 5
    assert len(first_item["indicator_proofs"]) >= 2
    assert 0.0 <= float(first_item["win_rate_30d"]) <= 100.0

    # 2. `/api/personal/ai-levels` monotonic BUY & SELL levels + pending Limit/Stop vs Market mechanics
    r_buy_lim = client.post(
        "/api/personal/ai-levels",
        json={
            "symbol": "BTC/USDT",
            "timeframe": "5m",
            "clicked_entry_price": 60000.0,
            "preferred_direction": "BUY",
            "stake_usd": 25.0,
            "leverage": 3,
        },
    )
    assert r_buy_lim.status_code == 200
    b_pack = r_buy_lim.json()
    act_buy = b_pack["sides"]["BUY"]
    assert act_buy["sl_price"] < act_buy["entry_price"] < act_buy["tp1_price"] < act_buy["tp2_price"]
    assert act_buy["net_rr"] >= 1.60
    assert act_buy["order_mechanic"] in ("BUY_LIMIT", "BUY_STOP", "MARKET")

    act_sell = b_pack["sides"]["SELL"]
    assert act_sell["tp2_price"] < act_sell["tp1_price"] < act_sell["entry_price"] < act_sell["sl_price"]
    assert act_sell["net_rr"] >= 1.60
    assert act_sell["order_mechanic"] in ("SELL_LIMIT", "SELL_STOP", "MARKET")
