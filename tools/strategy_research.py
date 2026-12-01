"""
Strategy research: classic, well-documented entry families tested with the same honest harness as
`autotrader_exit_backtest.py` (real non-synthetic candles from the live app, next-bar-open entries,
stop-first intrabar fills, round-trip costs, one position per pair).

Rules against fooling ourselves:
  * textbook parameters only (no tuning on this data),
  * every result is split in-sample (first 2/3 of trades in time) vs out-of-sample (last 1/3),
  * a family only counts as an edge if it is profitable after costs in BOTH halves on 1h AND on 4h.

Holdout (`--holdout`): the same families on Binance spot candles from 2025-01-01 up to the start of the
app's 180-day window, i.e. data that played no part in finding them (crypto pairs only).

Usage:  python tools/strategy_research.py [--cache DIR] [--holdout]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.quant.nfi_freqcore_v12 import (  # noqa: E402
    _atr_adx_di,
    _ema,
    _rolling_max,
    _rolling_mean,
    _rolling_min,
    _rolling_std,
    _rsi,
    compute_nfi_from_candles,
)
from autotrader_exit_backtest import LIVE_V9, NFI_V12, Exit, simulate  # noqa: E402
from nfi_band_guard_backtest import PAIRS, fetch, stats  # noqa: E402

# Trend-following exit: no partial, no fixed target, 3 ATR chandelier once +1R, hard cap at 8R
TREND_TRAIL = Exit("TREND_TRAIL", tp1_r=99.0, part=0.0, lock_r=0.0, trail_atr=3.0, trail_from_r=1.0, tp2_r=8.0)
EXITS = [LIVE_V9, NFI_V12, TREND_TRAIL]
DATASETS: list[tuple[str, str, int]] = [("1h", "6A", 96), ("4h", "6A", 30)]  # tf, range, max hold bars


def _xup(a: np.ndarray, b: np.ndarray | float) -> np.ndarray:
    b_arr = np.broadcast_to(b, a.shape)
    out = np.zeros(a.shape, dtype=bool)
    out[1:] = (a[1:] > b_arr[1:]) & (a[:-1] <= b_arr[:-1])
    return out


def _xdn(a: np.ndarray, b: np.ndarray | float) -> np.ndarray:
    b_arr = np.broadcast_to(b, a.shape)
    out = np.zeros(a.shape, dtype=bool)
    out[1:] = (a[1:] < b_arr[1:]) & (a[:-1] >= b_arr[:-1])
    return out


def _prev(x: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[1:] = x[:-1]
    return out


def indicators(o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray) -> dict[str, np.ndarray]:
    atr, adx, pdi, mdi = _atr_adx_di(h, lo, c, 14)[:4]
    mid = _rolling_mean(c, 20)
    sd = _rolling_std(c, 20)
    return {
        "atr": atr, "adx": adx, "pdi": pdi, "mdi": mdi,
        "ema20": _ema(c, 20), "ema50": _ema(c, 50), "ema200": _ema(c, 200),
        "rsi2": _rsi(c, 2), "rsi14": _rsi(c, 14),
        "dc_hi": _prev(_rolling_max(h, 20)), "dc_lo": _prev(_rolling_min(lo, 20)),
        "bb_up": mid + 2.0 * sd, "bb_lo": mid - 2.0 * sd, "bb_mid": mid,
        "roc24": np.r_[np.full(24, np.nan), c[24:] / c[:-24] - 1.0],
    }


# Each family returns (direction array {-1,0,1}, stop distance in ATR)
def fam_trend_pullback(c: np.ndarray, x: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
    """Connors-style: with the 200-EMA trend, buy when RSI(2) recovers from a deep dip (mirror for sells)."""
    up = (c > x["ema200"]) & (x["ema50"] > x["ema200"])
    dn = (c < x["ema200"]) & (x["ema50"] < x["ema200"])
    buy = up & _xup(x["rsi2"], 15.0)
    sell = dn & _xdn(x["rsi2"], 85.0)
    return buy.astype(int) - sell.astype(int), 1.5


def fam_donchian(c: np.ndarray, x: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
    """Turtle-style 20-bar channel breakout in the direction of the 200-EMA."""
    buy = _xup(c, x["dc_hi"]) & (c > x["ema200"])
    sell = _xdn(c, x["dc_lo"]) & (c < x["ema200"])
    return buy.astype(int) - sell.astype(int), 2.0


def fam_ema_cross_adx(c: np.ndarray, x: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
    """EMA20/50 cross confirmed by a trending ADX (> 20) and the DI spread."""
    trend = x["adx"] > 20.0
    buy = _xup(x["ema20"], x["ema50"]) & trend & (x["pdi"] > x["mdi"])
    sell = _xdn(x["ema20"], x["ema50"]) & trend & (x["mdi"] > x["pdi"])
    return buy.astype(int) - sell.astype(int), 2.0


def fam_bb_reversion(c: np.ndarray, x: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
    """Range only (ADX < 20): close back inside the 2-sigma Bollinger band after a close outside it."""
    rng = x["adx"] < 20.0
    buy = rng & _xup(c, x["bb_lo"])
    sell = rng & _xdn(c, x["bb_up"])
    return buy.astype(int) - sell.astype(int), 1.5


def fam_momentum(c: np.ndarray, x: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
    """Time-series momentum: 24-bar return turns positive (negative) while above (below) the 50-EMA."""
    buy = _xup(x["roc24"], 0.0) & (c > x["ema50"])
    sell = _xdn(x["roc24"], 0.0) & (c < x["ema50"])
    return buy.astype(int) - sell.astype(int), 2.0


FAMILIES: list[tuple[str, Callable[[np.ndarray, dict[str, np.ndarray]], tuple[np.ndarray, float]]]] = [
    ("Trend geri çekilme (RSI2)", fam_trend_pullback),
    ("Donchian 20 kırılım", fam_donchian),
    ("EMA20/50 + ADX", fam_ema_cross_adx),
    ("Bollinger dönüş (yatay)", fam_bb_reversion),
    ("Momentum ROC24", fam_momentum),
]


def family_arrays(bars: list[dict[str, Any]], fam: Callable[..., tuple[np.ndarray, float]]) -> dict[str, np.ndarray]:
    o = np.array([b["open"] for b in bars], dtype=np.float64)
    h = np.array([b["high"] for b in bars], dtype=np.float64)
    lo = np.array([b["low"] for b in bars], dtype=np.float64)
    c = np.array([b["close"] for b in bars], dtype=np.float64)
    x = indicators(o, h, lo, c)
    sig, sl_atr = fam(c, x)
    sig = np.where(np.isfinite(x["ema200"]) & np.isfinite(x["atr"]), sig, 0)
    sig[:210] = 0  # indicator warm-up
    return {
        "times": np.array([b["time"] for b in bars], dtype=np.int64),
        "opens": o, "highs": h, "lows": lo, "closes": c,
        "nfi_atr14": x["atr"], "nfi_sl_dist": sl_atr * x["atr"],
        "nfi_signal_dir": sig.astype(np.int64), "nfi_signal_tag": sig.astype(np.int64),
        "nfi_rsi4": x["rsi2"], "nfi_ema21": x["ema20"],
    }


HOLDOUT_START_MS = 1735689600000  # 2025-01-01 00:00 UTC


def fetch_binance(symbol: str, tf: str, end_ms: int, cache: Path) -> list[dict[str, Any]]:
    """Closed spot klines [2025-01-01, end_ms) from Binance's public market-data host (cached)."""
    import httpx

    key = cache / f"binance_{symbol.replace('/', '')}_{tf}_{HOLDOUT_START_MS}_{end_ms}.json"
    if key.exists():
        return json.loads(key.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    start = HOLDOUT_START_MS
    while start < end_ms:
        r = httpx.get(
            "https://data-api.binance.vision/api/v3/klines",
            params={"symbol": symbol.replace("/", ""), "interval": tf, "startTime": start, "endTime": end_ms - 1, "limit": 1000},
            timeout=60,
        )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        for k in batch:
            rows.append({"time": int(k[0]) // 1000, "open": float(k[1]), "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        start = int(batch[-1][0]) + 1
    key.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def split_stats(tr: list[dict[str, Any]], days: float) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    tr = sorted(tr, key=lambda z: z["t"])
    if not tr:
        e = stats([], days)
        return e, e, e
    cut = tr[int(len(tr) * 0.66)]["t"]
    return stats(tr, days), stats([x for x in tr if x["t"] < cut], days), stats([x for x in tr if x["t"] >= cut], days)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    ap.add_argument("--holdout", action="store_true")
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    if args.holdout:
        holdout(cache)
        return

    verdict: dict[tuple[str, str, str], list[bool]] = {}
    for tf, rng, hold in DATASETS:
        data: list[tuple[str, float, list[dict[str, Any]], dict[str, Any]]] = []
        days = 1.0
        for sym, cost in PAIRS:
            try:
                bars = fetch(sym, tf, rng, cache)
                htf = {"1h": fetch(sym, "1h", "6A", cache), "4h": fetch(sym, "4h", "6A", cache)}
            except Exception as exc:  # noqa: BLE001
                print(f"skip {sym} {tf}: {exc}")
                continue
            if len(bars) < 300:
                continue
            days = max(days, (bars[-1]["time"] - bars[0]["time"]) / 86400.0)
            data.append((sym, cost, bars, htf))
        print(f"\n=== {tf} · {rng} · {len(data)} parite · {days:.0f} gün · maliyet sonrası · IS=ilk 2/3, OOS=son 1/3 ===")

        rows: list[tuple[str, Callable[..., Any] | None]] = [("NFI v12 (bugünkü)", None), *FAMILIES]
        for fname, fam in rows:
            for ex in EXITS:
                for side, keep in (("BUY+SELL", (1, -1)), ("BUY", (1,)), ("SELL", (-1,))):
                    tr: list[dict[str, Any]] = []
                    pairs_pos = 0
                    for sym, cost, bars, htf in data:
                        if fam is None:
                            med = float(np.median([b["close"] for b in bars[-200:]]))
                            a = compute_nfi_from_candles(bars, timeframe=tf, roundtrip_cost_px=med * cost, htf_bars=htf)
                        else:
                            a = family_arrays(bars, fam)
                        a = dict(a)
                        a["nfi_signal_dir"] = np.where(np.isin(a["nfi_signal_dir"], keep), a["nfi_signal_dir"], 0)
                        ptr = simulate(a, cost, hold, ex)
                        if ptr and sum(x["net_r"] for x in ptr) > 0:
                            pairs_pos += 1
                        tr.extend(ptr)
                    al, ins, oos = split_stats(tr, days)
                    ok = al["n"] >= 20 and ins["net"] > 0 and oos["net"] > 0
                    verdict.setdefault((fname, ex.name, side), []).append(ok)
                    print(
                        f"{'✔' if ok else ' '} {fname:26s} {ex.name:12s} {side:8s} n={al['n']:4d} ({al['per_day']:.2f}/g) "
                        f"win%={al['win']:5.1f} PF={al['pf']:5.2f} net={al['net']:+7.1f}R dd={al['dd']:5.1f}R | "
                        f"IS PF={ins['pf']:5.2f} {ins['net']:+6.1f}R · OOS PF={oos['pf']:5.2f} {oos['net']:+6.1f}R · "
                        f"kârlı parite {pairs_pos}/{len(data)}"
                    )

    print("\n=== İki zaman diliminde de IS ve OOS kârlı (n ≥ 20) ===")
    winners = [k for k, v in verdict.items() if len(v) == len(DATASETS) and all(v)]
    print("\n".join(f"  {f} · {e} · {s}" for f, e, s in winners) or "  (yok)")


def holdout(cache: Path) -> None:
    for tf, hold in (("4h", 30), ("1h", 96)):
        data: list[tuple[str, float, list[dict[str, Any]]]] = []
        for sym, cost in PAIRS:
            if sym == "XAUUSD":
                continue
            app_bars = fetch(sym, tf, "6A", cache)
            bars = fetch_binance(sym, tf, int(app_bars[0]["time"]) * 1000, cache)
            data.append((sym, cost, bars))
        days = max((b[-1]["time"] - b[0]["time"]) / 86400.0 for _, _, b in data)
        print(f"\n=== HOLDOUT {tf} · {len(data)} kripto parite · {days:.0f} gün (araştırmada kullanılmadı) ===")
        for fname, fam in FAMILIES:
            for ex in EXITS:
                for side, keep in (("BUY+SELL", (1, -1)), ("BUY", (1,)), ("SELL", (-1,))):
                    tr: list[dict[str, Any]] = []
                    pairs_pos = 0
                    halves = [0.0, 0.0]
                    for sym, cost, bars in data:
                        a = dict(family_arrays(bars, fam))
                        a["nfi_signal_dir"] = np.where(np.isin(a["nfi_signal_dir"], keep), a["nfi_signal_dir"], 0)
                        ptr = simulate(a, cost, hold, ex)
                        pairs_pos += 1 if ptr and sum(x["net_r"] for x in ptr) > 0 else 0
                        tr.extend(ptr)
                    st = stats(sorted(tr, key=lambda z: z["t"]), days)
                    if tr:
                        mid = (min(x["t"] for x in tr) + max(x["t"] for x in tr)) / 2
                        halves = [sum(x["net_r"] for x in tr if x["t"] < mid), sum(x["net_r"] for x in tr if x["t"] >= mid)]
                    print(
                        f"{fname:26s} {ex.name:12s} {side:8s} n={st['n']:4d} ({st['per_day']:.2f}/g) win%={st['win']:5.1f} "
                        f"PF={st['pf']:5.2f} net={st['net']:+7.1f}R dd={st['dd']:5.1f}R · yarılar {halves[0]:+6.1f}R / {halves[1]:+6.1f}R "
                        f"· kârlı parite {pairs_pos}/{len(data)}"
                    )


if __name__ == "__main__":
    main()
