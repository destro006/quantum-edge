#!/usr/bin/env python3
"""
Honest NOVA baseline (Phase 2A, `tools/nova_oos_baseline.py`).

For each (symbol, timeframe) it loads the same native closed-bar window the live engine evaluates
(`NATIVE_LOADER_RANGE_FOR_TF`), runs `evaluate_nova_series_sync` with the committed registry (static: no adaptive
weights, no paper outcomes, no live news; real round-trip costs, `i+1` open entry, stop-loss-first bars), and splits
the resolved signals at the registry's `calibration_cutoff_ts`:

  IN-SAMPLE  bar_ts <  cutoff  (the calibration could have seen these bars: never evidence)
  OOS        bar_ts >= cutoff  (no selection could have seen them)

Bars come from the production read-only history endpoint (`/api/market/history`) and are cached as JSON, so a rerun
is deterministic. Usage:
  python tools/nova_oos_baseline.py --cache DIR [--symbols ...] [--tfs ...] [--out result.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.market.instruments import get_instrument  # noqa: E402
from app.nova.engine import TF_SEC_MAP, evaluate_nova_series_sync, filter_strictly_closed_bars, load_nova_registry  # noqa: E402
from app.nova.simulator import summarize_nova_signals  # noqa: E402

PROD = "https://quantum-edge-terminal-production.up.railway.app"
LOADER_RANGE = {"1m": "4G", "5m": "20G", "10m": "1A", "15m": "1A", "30m": "3A", "1h": "6A", "4h": "6A"}
DEFAULT_SYMBOLS = ("XAUUSD", "XAGUSD", "EURUSD", "USDJPY", "NAS100", "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT",
                   "XRP/USDT", "DOGE/USDT")
TFS = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")


def fetch_bars(symbol: str, tf: str, cache: Path) -> list[dict[str, Any]]:
    f = cache / f"{symbol.replace('/', '_')}_{tf}.json"
    if f.exists():
        return json.loads(f.read_text())
    q = urllib.parse.urlencode({"symbol": symbol, "timeframe": tf, "range": LOADER_RANGE[tf]})
    with urllib.request.urlopen(f"{PROD}/api/market/history?{q}", timeout=180) as r:
        d = json.loads(r.read())
    bars = [b for b in (d.get("candles") or []) if not b.get("synthetic")]
    if d.get("effective_timeframe") != tf:
        bars = []  # coarsened: not the native series the engine runs on
    f.write_text(json.dumps(bars))
    return bars


def _split(sigs: list[dict[str, Any]], cutoff: int) -> dict[str, Any]:
    ins = [s for s in sigs if int(s["bar_ts"]) < cutoff]
    oos = [s for s in sigs if int(s["bar_ts"]) >= cutoff]
    return {"in_sample": summarize_nova_signals(ins), "oos": summarize_nova_signals(oos)}


async def _eval_like_live(sym: str, tf: str, cache: Path, now_ts: float) -> dict[str, Any] | None:
    """Same context as the live router (parent-TF bars, crypto sector, BTC leader), static weights, no ledger."""
    from app.nova import router as R

    async def _cached_loader(symbol: str, nova_tf: str, now: float, **_kw: Any) -> list[dict[str, Any]]:
        return filter_strictly_closed_bars(fetch_bars(symbol, nova_tf, cache), nova_tf, now_ts=now)

    R.load_native_closed_bars_for_nova = _cached_loader  # type: ignore[assignment]
    R._CRYPTO_SECTOR_CACHE.clear()
    R._BTC_LEADER_CACHE.clear()
    spec = get_instrument(sym)
    bars, htf = await R._load_bars_and_parent_htf(spec.symbol, tf, now_ts)
    if len(bars) < 260:
        return {"bars": len(bars), "error": "too_few_native_bars"}
    sector = btc = None
    if spec.asset_class == "CRYPTO":
        sector = await R.get_live_crypto_sector_timeline_async(tf, now_ts)
        btc = await R.get_live_btc_leader_timeline_async(tf, now_ts)
    res = evaluate_nova_series_sync(
        bars, symbol=spec.symbol, asset_class=spec.asset_class, nova_tf=tf, decimals=spec.decimals,
        htf_closed_bars=htf, crypto_sector_timeline=sector, btc_leader_timeline=btc,
        adaptive_weights_pack=None, paper_outcomes=None, use_stored_derivatives=False, live_news_check=False,
        now_ts=now_ts,
    )
    return {"bars": bars, "res": res}


def run(symbols: tuple[str, ...], tfs: tuple[str, ...], cache: Path) -> dict[str, Any]:
    import asyncio

    reg = load_nova_registry()
    cutoff = int(reg.get("calibration_cutoff_ts") or 0)
    out: dict[str, Any] = {"calibration_cutoff_ts": cutoff, "cells": {}}
    now_ts = time.time()
    for sym in symbols:
        for tf in tfs:
            t0 = time.time()
            try:
                pk = asyncio.run(_eval_like_live(sym, tf, cache, now_ts))
            except Exception as exc:  # network etc.: report, never invent
                out["cells"][f"{sym}|{tf}"] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"{sym:10} {tf:4} ERROR {exc}", flush=True)
                continue
            if "error" in pk:
                out["cells"][f"{sym}|{tf}"] = pk
                print(f"{sym:10} {tf:4} {pk}", flush=True)
                continue
            bars, res = pk["bars"], pk["res"]
            sigs = res.get("signals") or []
            cell: dict[str, Any] = {
                "bars": len(bars), "first_ts": int(bars[0]["time"]), "last_ts": int(bars[-1]["time"]),
                "council_title_tr": res.get("council_title_tr"), **_split(sigs, cutoff),
                "by_specialist": {}, "secs": round(time.time() - t0, 1),
            }
            for fam in sorted({str(s["specialist"]) for s in sigs}):
                fs = [s for s in sigs if s["specialist"] == fam]
                cell["by_specialist"][fam] = {k: {m: v[m] for m in ("count", "win_rate_pct", "profit_factor", "net_r")}
                                              for k, v in _split(fs, cutoff).items()}
            out["cells"][f"{sym}|{tf}"] = cell
            i, o = cell["in_sample"], cell["oos"]
            print(f"{sym:10} {tf:4} bars={len(bars):5} IS n={i['count']:4} PF={i['profit_factor']:5} netR={i['net_r']:7}"
                  f" | OOS n={o['count']:3} PF={o['profit_factor']:5} netR={o['net_r']:6} ({cell['secs']}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--symbols", nargs="*", default=list(DEFAULT_SYMBOLS))
    ap.add_argument("--tfs", nargs="*", default=list(TFS))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    rep = run(tuple(a.symbols), tuple(a.tfs), cache)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
