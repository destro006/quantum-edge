#!/usr/bin/env python3
"""Fetch long closed-bar history from Binance's public market-data mirror (data-api.binance.vision).

Writes one JSON list of {time, open, high, low, close, volume, qv, trades, tbv} per symbol/timeframe into --out.
Used offline by the brain research tools; never used by the live app. 10m is resampled from 5m.
Usage: python tools/nova_long_history.py --out DIR [--symbols BTC/USDT,...]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

API = "https://data-api.binance.vision/api/v3/klines"
DAYS = {"5m": 365, "15m": 730, "30m": 730, "1h": 1095, "4h": 1460}
TF_SEC = {"5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}
SYMBOLS = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT")


def fetch(sym: str, tf: str, days: int) -> list[dict]:
    end = int(time.time() // TF_SEC[tf] * TF_SEC[tf])  # only closed bars
    start = end - days * 86400
    out: dict[int, dict] = {}
    cur = start * 1000
    while cur < end * 1000:
        url = f"{API}?symbol={sym.replace('/', '')}&interval={tf}&startTime={cur}&limit=1000"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    rows = json.loads(r.read())
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"fetch failed {sym} {tf}")
        if not rows:
            break
        for k in rows:
            t = int(k[0]) // 1000
            if t + TF_SEC[tf] <= end:
                out[t] = {"time": t, "open": float(k[1]), "high": float(k[2]), "low": float(k[3]),
                          "close": float(k[4]), "volume": float(k[5]), "qv": float(k[7]), "trades": int(k[8]),
                          "tbv": float(k[9])}  # order flow: quote volume, trade count, taker-buy base volume
        cur = int(rows[-1][0]) + TF_SEC[tf] * 1000
        time.sleep(0.05)
    return [out[t] for t in sorted(out)]


def resample(bars: list[dict], sec: int) -> list[dict]:
    res: dict[int, dict] = {}
    for b in bars:
        t = b["time"] // sec * sec
        r = res.get(t)
        if r is None:
            res[t] = {**b, "time": t, "_n": 1}
        else:
            r["high"] = max(r["high"], b["high"]); r["low"] = min(r["low"], b["low"])
            r["close"] = b["close"]; r["volume"] += b["volume"]; r["_n"] += 1
            for k in ("qv", "trades", "tbv"):
                if k in b:
                    r[k] = r.get(k, 0) + b[k]
    need = sec // 300
    return [{k: v for k, v in r.items() if k != "_n"} for t, r in sorted(res.items()) if r["_n"] == need]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for sym in a.symbols.split(","):
        for tf, days in DAYS.items():
            p = out / f"{sym.replace('/', '_')}_{tf}.json"
            if p.exists():
                continue
            bars = fetch(sym, tf, days)
            p.write_text(json.dumps(bars))
            print(sym, tf, len(bars), flush=True)
            if tf == "5m":
                r10 = resample(bars, 600)
                (out / f"{sym.replace('/', '_')}_10m.json").write_text(json.dumps(r10))
                print(sym, "10m", len(r10), flush=True)


if __name__ == "__main__":
    main()
