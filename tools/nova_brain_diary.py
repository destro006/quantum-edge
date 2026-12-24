#!/usr/bin/env python3
"""
Pattern diary for the NOVA brain (`tools/nova_brain_diary.py`).

Nothing is eliminated: every specialist family of the pool is evaluated on every bar of the long history. Each
signal is simulated exactly like the live engine (entry at the next bar's open, stop-loss checked first, real
costs) and stored with the market context at the signal bar (only data up to and including that bar):
trend strength, efficiency, autocorrelation, range position, volatility, session, momentum, distance to averages,
and the confluence of the OTHER families on the same bar. The brain learns from these rows *when* each pattern
works and when it fails, instead of switching patterns off.

Output: one compressed .npz per symbol/timeframe with a float feature matrix, labels and metadata.
Usage: python tools/nova_brain_diary.py --bars DIR --out DIR [--jobs 4]
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

FAMILIES = (
    "WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "CCI", "RANGEF", "ROUTER", "PSAR", "ICHIMOKU", "SMC_LIQ_SWEEP",
    "SESSION_MACRO_BREAKOUT", "NADARAYA_ENV", "TSMOM", "MFI_PIVOT_REV", "QQE", "SQUEEZE", "HULL",
    "CRYPTO_SQUEEZE_EXPANSION", "DONCHIAN_N", "RSI2_PB", "VUMANCHU_CIPHER", "MACRO_RSI_PULLBACK", "MEGALODON",
    "STOCHRSI", "CONNORS", "ZSCORE", "NFI_DIP_ABSORPTION", "MACD_BB_INFLECTION", "SMT_RS_MOMENTUM",
    "ST_WAVE_FLIP", "HEIKIN", "CHANDELIER", "GOLD_STOP_HUNT_WICK", "ALPHATREND", "KELTNER",
)
TFS = ("5m", "10m", "15m", "30m", "1h", "4h")
TF_CODE = {tf: i for i, tf in enumerate(TFS)}
SYMS = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT")
FEATURES = (
    "fam", "dir", "gate_raw", "tf", "sym", "adx", "di_align", "er20", "acf1", "rng_pos", "atr_pct", "atr_ratio",
    "ext50", "ext200", "rsi_al", "clv_al", "st_al", "slope50", "vol_z", "hour_sin", "hour_cos", "dow", "bbw",
    "macd_al", "ret5", "ret20", "cost_r", "conf_same", "conf_opp", "conf_same_trend", "conf_same_mr", "sl_atr",
    "wick_al", "body", "dist_hi20", "dist_lo20",
)
# Order flow from the klines themselves (taker-buy volume, trade count)
OF_FEATURES = ("tbr_al", "tbr5_al", "cvd20_al", "cvd_px_div", "trades_z", "size_z")
# Futures positioning (data.binance.vision 5-minute metrics + funding), as of the bar close
DV_FEATURES = ("oi_chg_1h", "oi_chg_4h", "oi_chg_24h", "oi_z7d", "oi_px_al", "top_pos_al", "top_acc_al",
               "glob_ls_al", "taker_ls_al", "taker_ls_1h_al", "top_pos_chg4h_al", "funding_al", "funding_z")
ALL_FEATURES = FEATURES + OF_FEATURES + DV_FEATURES


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=np.float64)
    out[k:] = a[:-k]
    return out


def _asof(src_ts: np.ndarray, src_val: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Value of the last snapshot with timestamp <= at (NaN before the first one)."""
    k = np.searchsorted(src_ts, at, side="right") - 1
    out = np.where(k >= 0, src_val[np.clip(k, 0, None)], np.nan)
    return out


def _roll_sum(a: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(a))])
    out = cs[w:] - cs[:-w]
    return np.concatenate([np.full(w - 1, np.nan), out])


def extra_features(bars: list[dict], t: np.ndarray, c: np.ndarray, tf_sec: int, sym: str, fut_dir: str | None) -> dict[str, np.ndarray]:
    n = len(t)
    f: dict[str, np.ndarray] = {}
    v = np.array([b.get("volume", 0.0) for b in bars], dtype=np.float64)[-n:]
    if "tbv" in bars[-1]:
        tbv = np.array([b.get("tbv", np.nan) for b in bars], dtype=np.float64)[-n:]
        tr = np.array([b.get("trades", np.nan) for b in bars], dtype=np.float64)[-n:]
        f["tbr"] = tbv / np.maximum(v, 1e-12) - 0.5
        f["tbr5"] = _roll_sum(tbv, 5) / np.maximum(_roll_sum(v, 5), 1e-12) - 0.5
        f["cvd20"] = _roll_sum(2 * tbv - v, 20) / np.maximum(_roll_sum(v, 20), 1e-12)
        f["trades_z"] = tr / np.maximum(_roll_sum(tr, 30) / 30.0, 1e-9)
        size = v / np.maximum(tr, 1.0)
        f["size_z"] = size / np.maximum(_roll_sum(size, 30) / 30.0, 1e-12)
    if fut_dir:
        fs = sym.replace("/", "")
        mp, fp = Path(fut_dir) / f"{fs}_metrics.npz", Path(fut_dir) / f"{fs}_funding.npz"
        if mp.exists():
            m = np.load(mp)["a"]
            close_ts = t + tf_sec
            mt = m[:, 0]
            oi = m[:, 1]
            oi_now = _asof(mt, oi, close_ts)
            for lab, sec in (("1h", 3600), ("4h", 14400), ("24h", 86400)):
                f[f"oi_chg_{lab}"] = oi_now / np.maximum(_asof(mt, oi, close_ts - sec), 1e-12) - 1.0
            # 7-day mean of OI via cumulative sums on the snapshot grid
            cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(oi))])
            k_now = np.searchsorted(mt, close_ts, side="right")
            k_old = np.searchsorted(mt, close_ts - 7 * 86400, side="right")
            cnt = np.maximum(k_now - k_old, 1)
            f["oi_z7d"] = np.where(k_now > 0, oi_now / np.maximum((cs[k_now] - cs[k_old]) / cnt, 1e-12) - 1.0, np.nan)
            px_4h = np.interp(close_ts - 14400, t + tf_sec, c, left=np.nan)
            f["px_chg_4h"] = c / px_4h - 1.0
            f["top_acc"] = np.log(np.maximum(_asof(mt, m[:, 3], close_ts), 1e-6))
            f["top_pos"] = np.log(np.maximum(_asof(mt, m[:, 4], close_ts), 1e-6))
            f["top_pos_4h"] = f["top_pos"] - np.log(np.maximum(_asof(mt, m[:, 4], close_ts - 14400), 1e-6))
            f["glob_ls"] = np.log(np.maximum(_asof(mt, m[:, 5], close_ts), 1e-6))
            f["taker_ls"] = np.log(np.maximum(_asof(mt, m[:, 6], close_ts), 1e-6))
            tl = np.log(np.maximum(np.nan_to_num(m[:, 6], nan=1.0), 1e-6))
            cs2 = np.concatenate([[0.0], np.cumsum(tl)])
            k1 = np.searchsorted(mt, close_ts - 3600, side="right")
            f["taker_ls_1h"] = np.where(k_now > k1, (cs2[k_now] - cs2[k1]) / np.maximum(k_now - k1, 1), np.nan)
        if fp.exists():
            fr = np.load(fp)["a"]
            if len(fr):
                rate = _asof(fr[:, 0], fr[:, 1], t + tf_sec)
                mean30 = np.convolve(fr[:, 1], np.ones(30) / 30, mode="full")[: len(fr)]
                sd30 = np.sqrt(np.maximum(np.convolve(fr[:, 1] ** 2, np.ones(30) / 30, mode="full")[: len(fr)] - mean30**2, 1e-14))
                f["funding"] = rate * 1e4
                f["funding_z"] = (rate - _asof(fr[:, 0], mean30, t + tf_sec)) / _asof(fr[:, 0], sd30, t + tf_sec)
    return f


def diary_one(job: tuple[str, str, str, str, str]) -> str:
    sym, tf, bars_dir, out_dir, fut_dir = job
    from app.market.instruments import get_instrument
    from app.nova import engine as EN
    from app.nova.crypto_microstructure import crypto_base_sl_scale
    from app.nova.simulator import MEAN_REV_FAMILIES, cost_rate_for_asset, select_nova_exit_plan, simulate_nova_candidate_at
    from app.quant import engine_lab as E

    p = Path(bars_dir) / f"{sym.replace('/', '_')}_{tf}.json"
    outp = Path(out_dir) / f"{sym.replace('/', '_')}_{tf}.npz"
    if not p.exists() or outp.exists():
        return f"skip {sym} {tf}"
    t0 = time.time()
    bars = json.loads(p.read_text())
    spec = get_instrument(sym)
    x = E.indicators(bars)
    W = EN.NOVA_WARMUP_BARS
    n = len(x["c"])
    c, h, lo, o = x["c"], x["h"], x["lo"], x["o"]
    atr = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
    st_dir, e20 = EN.compute_timeframe_wave_state(h, lo, c, atr, tf)
    ext50 = (c - x["ema50"]) / atr
    rsi = np.nan_to_num(x["rsi14"], nan=50.0)
    clv = (c - lo) / np.maximum(h - lo, 1e-9)
    reg = EN.compute_dna_regime_arrays(c, h, lo)
    er = np.nan_to_num(reg["er"], nan=0.3)
    acf = np.nan_to_num(reg["acf1"], nan=0.0)
    rng = np.nan_to_num(reg["rng_pct"], nan=0.5)
    atr_mean = np.convolve(atr, np.ones(100) / 100, mode="full")[:n]
    atr_ratio = atr / np.maximum(atr_mean, 1e-12)
    slope50 = (x["ema50"] - _shift(x["ema50"], 10)) / atr
    vol_z = x["v"] / np.maximum(np.nan_to_num(x["vol_mean30"], nan=1.0), 1e-9)
    hrs = (x["t"] % 86400) / 3600.0
    dow = ((x["t"] // 86400) + 4) % 7
    bbw = (x["bb_up"] - x["bb_lo"]) / np.maximum(c, 1e-12)
    macdh = (x["macd"] - x["macd_sig"]) / atr
    ret5 = (c - _shift(c, 5)) / atr
    ret20 = (c - _shift(c, 20)) / atr
    hi20 = np.array([h[max(0, i - 19): i + 1].max() for i in range(n)])
    lo20 = np.array([lo[max(0, i - 19): i + 1].min() for i in range(n)])
    upw = (h - np.maximum(o, c)) / atr
    dnw = (np.minimum(o, c) - lo) / atr
    body = (c - o) / atr
    TF_SEC = {"5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}
    ex = extra_features(bars, x["t"].astype(np.float64), c, TF_SEC[tf], sym, fut_dir or None)
    nanv = np.full(n, np.nan)
    g = lambda k: ex.get(k, nanv)  # noqa: E731
    cost = cost_rate_for_asset(spec.symbol, spec.asset_class)
    prof = EN.resolve_microstructure_profile(spec.symbol, spec.asset_class)
    sl_mult = crypto_base_sl_scale(spec.symbol, tf)
    gap = 3 if tf in ("5m", "10m") else 2

    # 1. raw signal arrays for every family (nothing eliminated)
    sig_arrays: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    for fi, fam in enumerate(FAMILIES):
        for gi, gmode in enumerate(("st_wave", "raw") if fam in MEAN_REV_FAMILIES else ("st_wave",)):
            try:
                s_arr, sl_raw = EN.evaluate_wave_specialist(x, st_dir, e20, ext50, rsi, clv, fam, None, gmode, nova_tf=tf)
            except Exception:
                continue
            sig_arrays[(fi, gi)] = (np.asarray(s_arr, dtype=np.int64), float(sl_raw))
    # confluence of other families per bar
    buy_cnt = np.zeros(n); sell_cnt = np.zeros(n); buy_tr = np.zeros(n); sell_tr = np.zeros(n)
    buy_mr = np.zeros(n); sell_mr = np.zeros(n)
    for (fi, gi), (s_arr, _) in sig_arrays.items():
        if gi == 1:
            continue
        is_mr = FAMILIES[fi] in MEAN_REV_FAMILIES
        b = (s_arr == 1).astype(float); s = (s_arr == -1).astype(float)
        buy_cnt += b; sell_cnt += s
        if is_mr:
            buy_mr += b; sell_mr += s
        else:
            buy_tr += b; sell_tr += s

    rows: list[list[float]] = []
    lab: list[tuple[float, float, int, int, int]] = []  # net_r, tp1_hit, bar_ts, exit_ts, bars_held
    for (fi, gi), (s_arr, sl_raw) in sig_arrays.items():
        fam = FAMILIES[fi]
        plan = select_nova_exit_plan(fam, quality_grade="A", dynamic_enabled=True, timeframe=tf, micro_profile=prof)
        last_j = -999
        for j_np in np.flatnonzero(s_arr[W: n - 1] != 0) + W:
            j = int(j_np)
            if j - last_j < gap:
                continue
            d = int(s_arr[j])
            sim = simulate_nova_candidate_at(j, d, sl_raw * sl_mult, x, timeframe=tf, cost_rate=cost,
                                             decimals=spec.decimals, exit_plan=plan, warmup_bars=W)
            if sim is None or not sim["resolved"]:
                continue
            last_j = j
            own = 1.0 if gi == 0 else 0.0
            same = (buy_cnt[j] if d == 1 else sell_cnt[j]) - own
            opp = sell_cnt[j] if d == 1 else buy_cnt[j]
            is_mr = fam in MEAN_REV_FAMILIES
            same_tr = (buy_tr[j] if d == 1 else sell_tr[j]) - (own if not is_mr else 0.0)
            same_mr = (buy_mr[j] if d == 1 else sell_mr[j]) - (own if is_mr else 0.0)
            rows.append([
                fi, d, gi, TF_CODE[tf], SYMS.index(sym), x["adx"][j], d * (x["pdi"][j] - x["mdi"][j]), er[j], acf[j],
                rng[j] if d == 1 else 1 - rng[j], atr[j] / c[j], atr_ratio[j], d * ext50[j],
                d * (c[j] - x["ema200"][j]) / atr[j], d * (rsi[j] - 50), clv[j] if d == 1 else 1 - clv[j],
                d * st_dir[j], d * slope50[j], vol_z[j], np.sin(2 * np.pi * hrs[j] / 24), np.cos(2 * np.pi * hrs[j] / 24),
                dow[j], bbw[j], d * macdh[j], d * ret5[j], d * ret20[j], float(sim["cost_r"]), same, opp, same_tr, same_mr,
                sl_raw * sl_mult, (dnw[j] - upw[j]) * d, d * body[j], (hi20[j] - c[j]) / atr[j], (c[j] - lo20[j]) / atr[j],
                # order flow
                d * g("tbr")[j], d * g("tbr5")[j], d * g("cvd20")[j], d * g("cvd20")[j] - np.sign(ret20[j]) * d * 0.1,
                g("trades_z")[j], g("size_z")[j],
                # futures positioning
                g("oi_chg_1h")[j], g("oi_chg_4h")[j], g("oi_chg_24h")[j], g("oi_z7d")[j],
                g("oi_chg_4h")[j] * np.sign(g("px_chg_4h")[j]) * d, d * g("top_pos")[j], d * g("top_acc")[j],
                d * g("glob_ls")[j], d * g("taker_ls")[j], d * g("taker_ls_1h")[j], d * g("top_pos_4h")[j],
                d * g("funding")[j], d * g("funding_z")[j],
            ])
            lab.append((float(sim["net_r"]), 1.0 if sim["tp1_hit"] else 0.0, int(sim["bar_ts"]), int(sim["exit_ts"]),
                        int(sim["bars_held"])))
    X = np.asarray(rows, dtype=np.float32)
    X[~np.isfinite(X)] = np.nan  # the model handles missing values natively
    L = np.asarray(lab, dtype=np.float64)
    np.savez_compressed(outp, X=X, net_r=L[:, 0], tp1=L[:, 1], bar_ts=L[:, 2].astype(np.int64),
                        exit_ts=L[:, 3].astype(np.int64), held=L[:, 4].astype(np.int32),
                        first_ts=int(x["t"][W]), last_ts=int(x["t"][-1]))
    return f"{sym} {tf} bars={n} signals={len(L)} {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--futures", default="")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(s, tf, a.bars, a.out, a.futures) for s in SYMS for tf in TFS if not a.only or f"{s}|{tf}" in a.only.split(",")]
    with Pool(a.jobs) as pool:
        for r in pool.imap_unordered(diary_one, jobs):
            print(r, flush=True)


if __name__ == "__main__":
    main()
