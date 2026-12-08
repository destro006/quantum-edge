"""
Strategy lab: more entry families (incl. Freqtrade community classics), high-win-rate exits and a
market-regime router, scored on Binance spot candles with a strict development / test split.

  development = 2025-01-01 .. 2025-12-31   (anything may be looked at here)
  test        = 2026-01-01 .. now          (only used to grade; nothing is chosen on it)

Fill model (same as the other tools): signal on a closed bar, entry at the next bar's open, stop-first
intrabar resolution, gap-through stops fill at the open, round-trip cost charged once per trade in R,
one open position per pair. Textbook parameters only.

Baskets (`--baskets`): fixed after the 2025/2026 runs, then scored on 2024 — a year never looked at.

Usage:  python tools/strategy_lab.py [--cache DIR] [--tf 15m,1h,4h] [--baskets]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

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

PAIRS: list[tuple[str, float]] = [  # Binance spot symbol, round-trip cost (taker fees + spread/slippage)
    ("BTCUSDT", 0.0010), ("ETHUSDT", 0.0010), ("SOLUSDT", 0.0010), ("XRPUSDT", 0.0010), ("BNBUSDT", 0.0010),
    ("DOGEUSDT", 0.0010), ("ADAUSDT", 0.0010), ("AVAXUSDT", 0.0010), ("LINKUSDT", 0.0010),
]
START_MS = 1735689600000  # 2025-01-01
TEST_FROM = 1767225600  # 2026-01-01 (seconds)
MAX_HOLD = {"15m": 96, "1h": 96, "4h": 30}
TF_SEC = {"15m": 900, "1h": 3600, "4h": 14400}


# ----------------------------------------------------------------------------- data
def fetch_binance(symbol: str, tf: str, cache: Path, start_ms: int = START_MS, end_ms: int | None = None) -> list[dict[str, Any]]:
    import httpx

    day = int(time.time()) // 86400
    key = cache / f"lab_{symbol}_{tf}_{start_ms}_{end_ms or day}.json"
    if key.exists():
        return json.loads(key.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    start = start_ms
    end_ms = end_ms or int(time.time() * 1000)
    while start < end_ms:
        for attempt in range(4):
            try:
                r = httpx.get(
                    # QE_KLINES_URL: the app's read-only relay (/api/evolution/klines) when this machine cannot
                    # reach the exchange; same parameters and JSON shape as Binance.
                    os.environ.get("QE_KLINES_URL", "https://data-api.binance.vision/api/v3/klines"),
                    params={"symbol": symbol, "interval": tf, "startTime": start, "endTime": end_ms - 1, "limit": 1000},
                    timeout=60,
                )
                r.raise_for_status()
                break
            except Exception:  # noqa: BLE001
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        batch = r.json()
        if not batch:
            break
        for k in batch:
            rows.append({"time": int(k[0]) // 1000, "open": float(k[1]), "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        start = int(batch[-1][0]) + 1
    rows = rows[:-1]  # drop the forming bar
    key.write_text(json.dumps(rows), encoding="utf-8")
    return rows


# ----------------------------------------------------------------------------- indicators
def _prev(x: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    out[k:] = x[:-k]
    return out


def _xup(a: np.ndarray, b: np.ndarray | float) -> np.ndarray:
    b = np.broadcast_to(b, a.shape)
    out = np.zeros(a.shape, dtype=bool)
    out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return out


def _xdn(a: np.ndarray, b: np.ndarray | float) -> np.ndarray:
    b = np.broadcast_to(b, a.shape)
    out = np.zeros(a.shape, dtype=bool)
    out[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    return out


def _supertrend(h: np.ndarray, lo: np.ndarray, c: np.ndarray, atr: np.ndarray, mult: float = 3.0) -> np.ndarray:
    n = len(c)
    hl2 = (h + lo) / 2.0
    up = hl2 - mult * atr
    dn = hl2 + mult * atr
    fu, fd = up.copy(), dn.copy()
    trend = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        fu[i] = max(up[i], fu[i - 1]) if c[i - 1] > fu[i - 1] else up[i]
        fd[i] = min(dn[i], fd[i - 1]) if c[i - 1] < fd[i - 1] else dn[i]
        if c[i] > fd[i - 1]:
            trend[i] = 1
        elif c[i] < fu[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
    return trend


def indicators(bars: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    o = np.array([b["open"] for b in bars], dtype=np.float64)
    h = np.array([b["high"] for b in bars], dtype=np.float64)
    lo = np.array([b["low"] for b in bars], dtype=np.float64)
    c = np.array([b["close"] for b in bars], dtype=np.float64)
    v = np.array([b["volume"] for b in bars], dtype=np.float64)
    atr, adx, pdi, mdi = _atr_adx_di(h, lo, c, 14)[:4]
    atr10 = _atr_adx_di(h, lo, c, 10)[0]
    m20, s20 = _rolling_mean(c, 20), _rolling_std(c, 20)
    m40, s40 = _rolling_mean(c, 40), _rolling_std(c, 40)
    return {
        "t": np.array([b["time"] for b in bars], dtype=np.int64), "o": o, "h": h, "lo": lo, "c": c, "v": v,
        "atr": atr, "adx": adx, "pdi": pdi, "mdi": mdi,
        "ema20": _ema(c, 20), "ema50": _ema(c, 50), "ema100": _ema(c, 100), "ema200": _ema(c, 200),
        "sma5": _rolling_mean(c, 5), "sma200": _rolling_mean(c, 200),
        "rsi2": _rsi(c, 2), "rsi14": _rsi(c, 14),
        "dc_hi": _prev(_rolling_max(h, 20)), "dc_lo": _prev(_rolling_min(lo, 20)),
        "bb_mid": m20, "bb_up": m20 + 2 * s20, "bb_lo": m20 - 2 * s20,
        "bb40_mid": m40, "bb40_lo": m40 - 2 * s40, "bb40_up": m40 + 2 * s40,
        "vol_mean30": _rolling_mean(v, 30),
        "st": _supertrend(h, lo, c, atr10, 3.0),
    }


# ----------------------------------------------------------------------------- entry families
# Each returns (signal direction per bar {-1,0,1}, stop distance in ATR, mean-reversion flag)
Fam = Callable[[dict[str, np.ndarray]], tuple[np.ndarray, float, bool]]


def _sig(buy: np.ndarray, sell: np.ndarray) -> np.ndarray:
    return buy.astype(np.int64) - sell.astype(np.int64)


def f_rsi2_pullback(x: dict[str, np.ndarray]) -> tuple[np.ndarray, float, bool]:
    c = x["c"]
    up = (c > x["ema200"]) & (x["ema50"] > x["ema200"])
    dn = (c < x["ema200"]) & (x["ema50"] < x["ema200"])
    return _sig(up & _xup(x["rsi2"], 15.0), dn & _xdn(x["rsi2"], 85.0)), 1.5, True


def f_connors_rsi2(x: dict[str, np.ndarray]) -> tuple[np.ndarray, float, bool]:
    """Connors: above the 200-SMA buy the close when RSI(2) < 10 (mirror for shorts)."""
    c = x["c"]
    return _sig((c > x["sma200"]) & (x["rsi2"] < 10.0), (c < x["sma200"]) & (x["rsi2"] > 90.0)), 2.0, True


def f_donchian(x: dict[str, np.ndarray]) -> tuple[np.ndarray, float, bool]:
    c = x["c"]
    return _sig(_xup(c, x["dc_hi"]) & (c > x["ema200"]), _xdn(c, x["dc_lo"]) & (c < x["ema200"])), 2.0, False


def f_supertrend(x: dict[str, np.ndarray]) -> tuple[np.ndarray, float, bool]:
    st = x["st"].astype(np.float64)
    c = x["c"]
    return _sig(_xup(st, 0.0) & (c > x["ema200"]), _xdn(st, 0.0) & (c < x["ema200"])), 2.0, False


def f_bb_range(x: dict[str, np.ndarray]) -> tuple[np.ndarray, float, bool]:
    c, rng = x["c"], x["adx"] < 20.0
    return _sig(rng & _xup(c, x["bb_lo"]), rng & _xdn(c, x["bb_up"])), 1.5, True


def f_binhv45(x: dict[str, np.ndarray]) -> tuple[np.ndarray, float, bool]:
    """Freqtrade BinHV45 (BB 40/2 capitulation candle); mirrored for shorts."""
    c, lo, h = x["c"], x["lo"], x["h"]
    bbdelta = np.abs(x["bb40_mid"] - x["bb40_lo"])
    closedelta = np.abs(c - _prev(c))
    buy = (
        (_prev(x["bb40_lo"]) > 0) & (bbdelta > c * 0.008) & (closedelta > c * 0.0175)
        & (np.abs(c - lo) < bbdelta * 0.25) & (c < _prev(x["bb40_lo"])) & (c <= _prev(c))
    )
    sell = (
        (bbdelta > c * 0.008) & (closedelta > c * 0.0175)
        & (np.abs(h - c) < bbdelta * 0.25) & (c > _prev(x["bb40_up"])) & (c >= _prev(c))
    )
    return _sig(buy, sell), 1.5, True


def f_clucmay(x: dict[str, np.ndarray]) -> tuple[np.ndarray, float, bool]:
    """Freqtrade ClucMay72018: close under the 100-EMA and 1.5% below the lower band on quiet volume."""
    c, v = x["c"], x["v"]
    quiet = v < _prev(x["vol_mean30"]) * 20
    buy = (c < x["ema100"]) & (c < 0.985 * x["bb_lo"]) & quiet
    sell = (c > x["ema100"]) & (c > 1.015 * x["bb_up"]) & quiet
    return _sig(buy, sell), 1.5, True


def f_regime_router(x: dict[str, np.ndarray]) -> tuple[np.ndarray, float, bool]:
    """Market-regime router: trend (ADX > 25) -> RSI(2) pullback with the trend; range (ADX < 20) -> Connors."""
    trend = x["adx"] > 25.0
    rng = x["adx"] < 20.0
    pb = f_rsi2_pullback(x)[0]
    cr = f_connors_rsi2(x)[0]
    return np.where(trend, pb, np.where(rng, cr, 0)), 1.75, True


FAMILIES: list[tuple[str, Fam]] = [
    ("RSI2 geri çekilme", f_rsi2_pullback),
    ("Connors RSI2", f_connors_rsi2),
    ("Donchian 20", f_donchian),
    ("Supertrend 10/3", f_supertrend),
    ("Bollinger yatay", f_bb_range),
    ("BinHV45", f_binhv45),
    ("ClucMay72018", f_clucmay),
    ("Rejim yönlendirici", f_regime_router),
]


# ----------------------------------------------------------------------------- exits
@dataclass(frozen=True)
class Exit:
    name: str
    tp_r: float | None = None  # full exit at this R
    ma_exit: bool = False  # Connors: exit at next open once the close is back across the 5-SMA
    tp1_r: float | None = None  # partial
    part: float = 0.0
    lock_r: float = 0.0
    trail_atr: float | None = None
    trail_from_r: float = 1.0
    cap_r: float | None = None


EXITS = [
    Exit("TP0.5", tp_r=0.5),
    Exit("TP0.8", tp_r=0.8),
    Exit("TP1.0", tp_r=1.0),
    Exit("MA5", ma_exit=True),
    Exit("MA5+TP0.8", ma_exit=True, tp_r=0.8),
    Exit("NFI_PART", tp1_r=1.0, part=0.4, lock_r=0.2, trail_atr=2.2, cap_r=2.4),
    Exit("TREND", trail_atr=3.0, trail_from_r=1.0, cap_r=8.0),
]


def simulate(x: dict[str, np.ndarray], sig: np.ndarray, sl_atr: float, ex: Exit, cost: float, max_hold: int) -> list[dict[str, Any]]:
    o, h, lo, c, atr, t_arr, sma5 = x["o"], x["h"], x["lo"], x["c"], x["atr"], x["t"], x["sma5"]
    n = len(c)
    trades: list[dict[str, Any]] = []
    busy = -1
    for t in np.nonzero(sig)[0]:
        t = int(t)
        if t <= busy or t + 1 >= n or t < 210 or not np.isfinite(atr[t]) or atr[t] <= 0:
            continue
        d = int(sig[t])
        risk = sl_atr * float(atr[t])
        entry = float(o[t + 1])
        sl = entry - d * risk
        banked, rem, part_done = 0.0, 1.0, False
        best = entry
        mfe = 0.0
        exit_r: float | None = None
        k_end = min(n - 1, t + 1 + max_hold)
        k = t + 1
        for k in range(t + 1, k_end + 1):
            hk, lk, ok, ck = float(h[k]), float(lo[k]), float(o[k]), float(c[k])
            if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
                fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > t + 1 else sl
                exit_r = (fill - entry) * d / risk
                break
            fav = hk if d == 1 else lk
            mfe = max(mfe, (fav - entry) * d / risk)
            if ex.tp_r is not None and mfe >= ex.tp_r:
                exit_r = ex.tp_r
                break
            if ex.tp1_r is not None and not part_done and mfe >= ex.tp1_r:
                part_done = True
                banked, rem = ex.part * ex.tp1_r, 1.0 - ex.part
                lock = entry + d * ex.lock_r * risk
                sl = max(sl, lock) if d == 1 else min(sl, lock)
            if ex.cap_r is not None and mfe >= ex.cap_r and (ex.tp1_r is None or part_done):
                exit_r = ex.cap_r
                break
            if ex.trail_atr is not None and (part_done or mfe >= ex.trail_from_r):
                best = max(best, fav) if d == 1 else min(best, fav)
                tr = best - d * ex.trail_atr * float(atr[k])
                sl = max(sl, tr) if d == 1 else min(sl, tr)
            if ex.ma_exit and k + 1 < n and ((d == 1 and ck > sma5[k]) or (d == -1 and ck < sma5[k])):
                exit_r = (float(o[k + 1]) - entry) * d / risk
                k += 1
                break
        if exit_r is None:
            exit_r = (float(c[k_end]) - entry) * d / risk
            k = k_end
        gross = banked + rem * exit_r
        cost_r = cost * entry / risk
        trades.append({"t": int(t_arr[t]), "t_exit": int(t_arr[min(k, n - 1)]), "dir": d, "net_r": gross - cost_r})
        busy = k
    return trades


# ----------------------------------------------------------------------------- scoring
def score(tr: list[dict[str, Any]]) -> dict[str, float]:
    if not tr:
        return {"n": 0, "win": 0.0, "pf": 0.0, "net": 0.0, "avg": 0.0, "dd": 0.0}
    r = np.array([x["net_r"] for x in sorted(tr, key=lambda z: z["t"])])
    gp, gl = float(r[r > 0].sum()), float(-r[r < 0].sum())
    eq = np.cumsum(r)
    return {
        "n": len(r), "win": 100.0 * float(np.mean(r > 0)), "pf": gp / gl if gl > 1e-9 else float("inf"),
        "net": float(r.sum()), "avg": float(r.mean()),
        "dd": float(np.max(np.maximum.accumulate(np.r_[0.0, eq])[1:] - eq)),
    }


# ----------------------------------------------------------------------------- baskets (fixed before the 2024 holdout)
EXIT_BY_NAME = {e.name: e for e in EXITS}
FAM_BY_NAME = dict(FAMILIES)
BASKETS: dict[str, list[tuple[str, str, tuple[int, ...]]]] = {
    # name -> [(family, exit, sides)]
    "Sepet A (isabet)": [("Bollinger yatay", "TP1.0", (1, -1)), ("Connors RSI2", "NFI_PART", (-1,))],
    "Sepet B (dengeli)": [
        ("Bollinger yatay", "TP1.0", (1, -1)), ("Connors RSI2", "NFI_PART", (-1,)), ("Supertrend 10/3", "TREND", (1,)),
    ],
}


def run_basket(x: dict[str, np.ndarray], parts: list[tuple[str, str, tuple[int, ...]]], cost: float, max_hold: int) -> list[dict[str, Any]]:
    """Every component trades on its own rules; one position per pair, the earliest signal wins."""
    cands: list[dict[str, Any]] = []
    for fam_name, exit_name, sides in parts:
        sig, sl_atr, _ = FAM_BY_NAME[fam_name](x)
        sig = np.where(np.isin(sig, sides), sig, 0)
        for tr in simulate(x, sig, sl_atr, EXIT_BY_NAME[exit_name], cost, max_hold):
            tr["src"] = fam_name
            cands.append(tr)
    out: list[dict[str, Any]] = []
    busy_until = -1
    for tr in sorted(cands, key=lambda z: (z["t"], z["src"])):
        if tr["t"] <= busy_until:
            continue
        out.append(tr)
        busy_until = tr["t_exit"]
    return out


def baskets(cache: Path) -> None:
    periods = [
        ("2024 (HİÇ GÖRÜLMEDİ)", 1704067200000, 1735689600000),
        ("2025 (geliştirme)", START_MS, TEST_FROM * 1000),
        ("2026 (sınav)", TEST_FROM * 1000, None),
    ]
    print("\n=== Sepetler · 4h · 9 kripto parite · maliyet sonrası ===")
    for label, s_ms, e_ms in periods:
        for bname, parts in BASKETS.items():
            allt: list[dict[str, Any]] = []
            by_src: dict[str, list[dict[str, Any]]] = {}
            pos = 0
            days = 1.0
            for sym, cost in PAIRS:
                # 200-bar warm-up before the period start so indicators are ready on day one
                bars = fetch_binance(sym, "4h", cache, start_ms=s_ms - 210 * 4 * 3600 * 1000, end_ms=e_ms)
                x = indicators(bars)
                tr = [z for z in run_basket(x, parts, cost, MAX_HOLD["4h"]) if z["t"] * 1000 >= s_ms]
                days = max(days, (int(x["t"][-1]) - s_ms // 1000) / 86400.0)
                pos += 1 if tr and sum(z["net_r"] for z in tr) > 0 else 0
                allt.extend(tr)
                for z in tr:
                    by_src.setdefault(z["src"], []).append(z)
            sc = score(allt)
            print(
                f"{label:22s} {bname:18s} n={sc['n']:4d} ({sc['n'] / days:.2f}/gün) win={sc['win']:5.1f}% PF={sc['pf']:4.2f} "
                f"net={sc['net']:+7.1f}R avg={sc['avg']:+.3f}R dd={sc['dd']:5.1f}R kârlı parite {pos}/{len(PAIRS)}"
            )
            for src, lst in sorted(by_src.items()):
                ss = score(lst)
                print(f"{'':42s}· {src:16s} n={ss['n']:4d} win={ss['win']:5.1f}% PF={ss['pf']:4.2f} net={ss['net']:+6.1f}R")


def nfi_family(bars: list[dict[str, Any]], htf: dict[str, list[dict[str, Any]]], tf: str, cost: float) -> np.ndarray:
    med = float(np.median([b["close"] for b in bars]))
    a = compute_nfi_from_candles(bars, timeframe=tf, roundtrip_cost_px=med * cost, htf_bars=htf)
    return a["nfi_signal_dir"].astype(np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    ap.add_argument("--tf", default="15m,1h,4h")
    ap.add_argument("--baskets", action="store_true", help="score the fixed baskets incl. the untouched 2024 holdout")
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    if args.baskets:
        baskets(cache)
        return

    survivors: list[str] = []
    for tf in args.tf.split(","):
        data = []
        for sym, cost in PAIRS:
            bars = fetch_binance(sym, tf, cache)
            x = indicators(bars)
            fams: list[tuple[str, np.ndarray, float, bool]] = [(n, *f(x)) for n, f in FAMILIES]
            if tf in ("15m", "1h"):
                htf = {"1h": fetch_binance(sym, "1h", cache), "4h": fetch_binance(sym, "4h", cache)}
                fams.insert(0, ("NFI v12 (bugünkü)", nfi_family(bars, htf, tf, cost), 0.0, False))
            data.append((sym, cost, x, fams))
        last = datetime.fromtimestamp(int(data[0][2]["t"][-1]), tz=timezone.utc).strftime("%Y-%m-%d")
        print(f"\n=== {tf} · {len(data)} kripto parite · geliştirme 2025 · sınav 2026-01-01→{last} · maliyet sonrası ===")
        print(f"{'':2s}{'strateji':20s} {'çıkış':10s} {'yön':8s} | {'GELİŞTİRME (2025)':42s} | SINAV (2026)")
        n_fams = len(data[0][3])
        for fi in range(n_fams):
            fname = data[0][3][fi][0]
            for ex in EXITS:
                for side, keep in (("BUY+SELL", (1, -1)), ("BUY", (1,)), ("SELL", (-1,))):
                    dev: list[dict[str, Any]] = []
                    test: list[dict[str, Any]] = []
                    pos_pairs = 0
                    for sym, cost, x, fams in data:
                        _, sig, sl_atr, _mr = fams[fi]
                        if fname.startswith("NFI"):
                            # NFI's own structural stop is not exported per bar here; use its 1.4-2.2 ATR midpoint
                            sl_atr = 1.8
                        s = np.where(np.isin(sig, keep), sig, 0)
                        tr = simulate(x, s, sl_atr, ex, cost, MAX_HOLD[tf])
                        te = [z for z in tr if z["t"] >= TEST_FROM]
                        pos_pairs += 1 if te and sum(z["net_r"] for z in te) > 0 else 0
                        dev.extend(z for z in tr if z["t"] < TEST_FROM)
                        test.extend(te)
                    a, b = score(dev), score(test)
                    ok = a["n"] >= 30 and b["n"] >= 30 and a["pf"] > 1.05 and b["pf"] > 1.05
                    hi = ok and b["win"] >= 65.0
                    mark = "★" if hi else ("✔" if ok else " ")
                    line = (
                        f"{mark} {fname:20s} {ex.name:10s} {side:8s} | n={a['n']:5d} win={a['win']:5.1f}% PF={a['pf']:4.2f} "
                        f"{a['net']:+7.1f}R | n={b['n']:5d} win={b['win']:5.1f}% PF={b['pf']:4.2f} {b['net']:+7.1f}R "
                        f"avg={b['avg']:+.3f}R dd={b['dd']:5.1f}R kârlı {pos_pairs}/{len(data)}"
                    )
                    print(line)
                    if ok:
                        survivors.append(f"{tf} {line}")

    print("\n=== Geliştirme VE sınav yılında PF > 1.05 (★ = sınavda kazanma ≥ %65) ===")
    print("\n".join(survivors) or "  (yok)")


if __name__ == "__main__":
    main()
