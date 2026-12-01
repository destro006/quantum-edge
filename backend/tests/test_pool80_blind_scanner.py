"""
Unit & Integration Verification for the 80-Pair Multi-Exchange Pool & Batched Zero-Lookahead Blind Scanner.
"""

from __future__ import annotations

import math
from pathlib import Path
import sqlite3

import aiosqlite
from fastapi.testclient import TestClient
import pytest

from app.config import settings
from app.main import app
from app.market.instruments import (
    POOL_80_EXCHANGE_ROUTING,
    POOL_80_INSTRUMENTS,
    get_instrument,
    list_pool_80_instruments,
)
from app.market.multi_exchange_collector import multi_exchange_collector
from app.pool.scanner import (
    POOL_BATCH_SIZE,
    PoolDiscoveryAndBlindEngine,
    evaluate_symbol_causal_blind_sync,
)


def _make_trending_wave_candles(n: int = 240, base_price: float = 100.0) -> list[dict[str, float | int]]:
    bars: list[dict[str, float | int]] = []
    px = base_price
    start_ts = 1_780_000_000
    for i in range(n):
        # Realistic ~0.35% 15m trend legs with periodic pullbacks so RSI stays 35..70 & breakouts fire cleanly
        regime_drift = 0.0028 if (i // 45) % 2 == 0 else -0.0022
        pullback_osc = math.sin(i / 3.2) * 0.0042
        op = px
        cl = max(0.01, op * (1.0 + regime_drift + pullback_osc))
        wick = op * 0.0030
        hi = max(op, cl) + wick
        lo = max(0.005, min(op, cl) - wick)
        vol = 1500.0 + (i % 17) * 110.0
        bars.append(
            {
                "time": start_ts + i * 900,
                "open": round(op, 4),
                "high": round(hi, 4),
                "low": round(lo, 4),
                "close": round(cl, 4),
                "volume": vol,
            }
        )
        px = cl
    return bars


def test_exact_80_unique_pool_instruments_and_multi_exchange_routing() -> None:
    specs = list_pool_80_instruments()
    assert len(specs) == 80
    assert len(POOL_80_INSTRUMENTS) == 80
    assert len(set(POOL_80_INSTRUMENTS.keys())) == 80

    crypto = [s for s in specs if s.asset_class == "CRYPTO"]
    commodities = [s for s in specs if s.asset_class == "COMMODITIES"]
    forex = [s for s in specs if s.asset_class == "FOREX"]
    indices_eq = [s for s in specs if s.asset_class == "INDICES"]

    assert len(crypto) == 50
    assert len(commodities) == 10
    assert len(forex) == 10
    assert len(indices_eq) == 10

    for c in crypto:
        route = POOL_80_EXCHANGE_ROUTING[c.symbol]
        assert route["pool_group"] == "CRYPTO_50"
        assert route["venues"] == ["BINANCE", "OKX", "BYBIT"]
        assert get_instrument(c.symbol).symbol == c.symbol

    for t in commodities + forex + indices_eq:
        route = POOL_80_EXCHANGE_ROUTING[t.symbol]
        assert route["venues"] == ["TRADFI"]
        assert get_instrument(t.symbol).symbol == t.symbol


def test_causal_zero_lookahead_invariance_and_positive_mae_on_pool_scanner() -> None:
    spec = get_instrument("LINK/USDT")
    from tests.nfi_fixtures import nfi_candles

    bars_a = nfi_candles(18.0, seed=2, count=900)  # NFI-X8-compatible regimes
    bars_b = [dict(b) for b in bars_a]

    cutoff_idx = 600
    cutoff_ts = int(bars_a[cutoff_idx]["time"])
    # Mutate all future bars after `cutoff_idx` with an extreme -45% flash crash
    for k in range(cutoff_idx, len(bars_b)):
        bars_b[k]["open"] = round(float(bars_b[k]["open"]) * 0.55, 4)
        bars_b[k]["high"] = round(float(bars_b[k]["high"]) * 0.55, 4)
        bars_b[k]["low"] = round(float(bars_b[k]["low"]) * 0.55, 4)
        bars_b[k]["close"] = round(float(bars_b[k]["close"]) * 0.55, 4)

    total_closed_pre_cutoff = 0
    for fam in ("SQUEEZE_BREAKOUT", "SMC_TREND_LOCK", "EMA_RIBBON_PULLBACK"):
        res_a = evaluate_symbol_causal_blind_sync(bars_a, spec, "BINANCE", 1.8, "CRYPTO_50", force_family=fam)
        res_b = evaluate_symbol_causal_blind_sync(bars_b, spec, "BINANCE", 1.8, "CRYPTO_50", force_family=fam)
        for tr in res_a["trades"]:
            assert float(tr["mae_r"]) >= 0.0
            assert float(tr["mfe_r"]) >= 0.0
        early_a = [t for t in res_a["trades"] if int(t["exit_time"]) < cutoff_ts]
        early_b = [t for t in res_b["trades"] if int(t["exit_time"]) < cutoff_ts]
        total_closed_pre_cutoff += len(early_a)
        assert early_a == early_b  # Strict Zero-Lookahead proof: future crash after cutoff alters ZERO prior trades!

    assert total_closed_pre_cutoff >= 1


@pytest.mark.asyncio
async def test_5pair_batched_sweep_promotion_zero_synthetic_cache_and_export_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert POOL_BATCH_SIZE == 5
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))

    eng = PoolDiscoveryAndBlindEngine()
    monkeypatch.setattr("app.pool.router.pool_engine", eng)

    sample_bars = _make_trending_wave_candles(220, base_price=140.0)

    async def _mock_real_candles(symbol: str, timeframe: str = "15m", limit: int = 480, allow_network: bool = True):
        # Simulate unavailable feed on 1 pair -> must NOT generate or cache synthetic bars!
        if symbol == "WHEAT":
            return [], "UNAVAILABLE"
        return sample_bars[-limit:], "BINANCE" if "/" in symbol else "TRADFI"

    monkeypatch.setattr(multi_exchange_collector, "fetch_real_pool_candles", _mock_real_candles)

    subset = ["BTC/USDT", "SOL/USDT", "LINK/USDT", "AAVE/USDT", "SUI/USDT", "XAUUSD", "NVDA", "WHEAT"]
    ov = await eng.run_batched_pool_sweep(
        symbols=subset,
        timeframe="15m",
        allow_network=False,
        inter_batch_sleep_sec=0.0,
    )
    assert ov["summary"]["total_pool_size"] == 80
    assert ov["summary"]["scanned_count"] >= 7  # WHEAT had 0 real bars -> 0 bars_evaluated, zero fake cache!

    wheat_row = next(it for it in ov["items"] if it["symbol"] == "WHEAT")
    assert wheat_row["bars_evaluated"] == 0

    # Verify zero synthetic candles written to `quantum_vault.db` or `ohlcv_cache`
    vault_file = tmp_path / "quantum_vault.db"
    if vault_file.exists():
        with sqlite3.connect(str(vault_file)) as vconn:
            cnt = vconn.execute("SELECT COUNT(*) FROM vault_candles WHERE symbol = 'WHEAT'").fetchone()[0]
            assert cnt == 0

    async with aiosqlite.connect(str(eng._brain_db_path())) as conn:
        cur = await conn.execute("SELECT mae_r FROM pool_blind_trades")
        for (mae_val,) in await cur.fetchall():
            assert float(mae_val) >= 0.0

    with TestClient(app) as client:
        r_ov = client.get("/api/pool/overview")
        assert r_ov.status_code == 200
        assert len(r_ov.json()["items"]) == 80

        r_pin = client.post("/api/pool/pin-showcase", json={"symbol": "LINK/USDT", "pinned": True})
        assert r_pin.status_code == 200
        assert r_pin.json()["pinned_showcase"] is True

        r_tr = client.get("/api/pool/trades?limit=50")
        assert r_tr.status_code == 200
        assert isinstance(r_tr.json()["trades"], list)

        r_txt = client.get("/api/pool/export-report?format=txt")
        assert r_txt.status_code == 200
        assert "attachment" in r_txt.headers.get("content-disposition", "")
        txt = r_txt.text
        assert "80-PARİTE ÇOKLU BORSA HAVUZU" in txt
        assert "Zero-Lookahead Mührü" in txt

        r_csv = client.get("/api/pool/export-report?format=csv")
        assert r_csv.status_code == 200
        assert "Tarih_UTC,Parite" in r_csv.text
