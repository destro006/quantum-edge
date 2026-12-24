#!/usr/bin/env python3
"""Download Binance USD-M futures history from the official archive (data.binance.vision).

Per symbol: 5-minute metrics (open interest, top-trader and global long/short ratios, taker buy/sell volume
ratio) and funding-rate settlements. Writes <SYM>_metrics.npz and <SYM>_funding.npz into --out.
Offline research input for the brain study; never used by the live app.
Usage: python tools/nova_futures_history.py --out DIR [--start 2023-01-01] [--threads 24]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, timedelta, timezone
import io
from pathlib import Path
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np

BASE = "https://data.binance.vision/data/futures/um"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT")


def _get(url: str) -> bytes | None:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def _rows(blob: bytes | None) -> list[list[str]]:
    if not blob:
        return []
    z = zipfile.ZipFile(io.BytesIO(blob))
    txt = z.read(z.namelist()[0]).decode()
    rows = list(csv.reader(io.StringIO(txt)))
    return [r for r in rows if r and r[0][:1].isdigit()]


def _ts(s: str) -> int:
    if s.isdigit():
        v = int(s)
        return v // 1000 if v > 10**11 else v
    return int(datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())


def metrics(sym: str, start: date, end: date, threads: int) -> np.ndarray:
    days = [start + timedelta(d) for d in range((end - start).days + 1)]
    urls = [f"{BASE}/daily/metrics/{sym}/{sym}-metrics-{d.isoformat()}.zip" for d in days]
    with ThreadPoolExecutor(threads) as ex:
        blobs = list(ex.map(_get, urls))
    out = []
    for b in blobs:
        for r in _rows(b):
            try:
                out.append([_ts(r[0])] + [float(v) if v else np.nan for v in r[2:8]])
            except ValueError:
                continue
    a = np.asarray(out, dtype=np.float64)
    a = a[np.argsort(a[:, 0])]
    _, u = np.unique(a[:, 0], return_index=True)
    return a[u]


def funding(sym: str, start: date, end: date) -> np.ndarray:
    out = []
    m = date(start.year, start.month, 1)
    while m <= end:
        for r in _rows(_get(f"{BASE}/monthly/fundingRate/{sym}/{sym}-fundingRate-{m:%Y-%m}.zip")):
            out.append([_ts(r[0]), float(r[2])])
        m = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    # current month is only in the daily archive? fundingRate is monthly only: last partial month may be missing
    a = np.asarray(out, dtype=np.float64)
    return a[np.argsort(a[:, 0])] if len(a) else a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    start = date.fromisoformat(a.start)
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    for sym in SYMBOLS:
        t0 = time.time()
        mp = out / f"{sym}_metrics.npz"
        if not mp.exists():
            m = metrics(sym, start, end, a.threads)
            # cols: ts, oi, oi_value, top_ls_count, top_ls_sum(position), ls_count(global), taker_ls_vol
            np.savez_compressed(mp, a=m)
            print(sym, "metrics", m.shape, f"{time.time() - t0:.0f}s", flush=True)
        fp = out / f"{sym}_funding.npz"
        if not fp.exists():
            f = funding(sym, start, end)
            np.savez_compressed(fp, a=f)
            print(sym, "funding", f.shape, flush=True)


if __name__ == "__main__":
    main()
