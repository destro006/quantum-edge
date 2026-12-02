"""
Meta-labeling research: instead of hard NFI vetoes, a second engine scores every NFI candidate and only the
ones it rates well are traded (López de Prado's meta-labeling: primary model = NFI direction, secondary
model = "will this trade make money?").

Data: Binance spot, 9 crypto pairs, 15m / 30m / 1h. Every NFI condition transition is a candidate (vetoed ones
and the retired dip-reclaim BUY included), labelled by replaying the NFI v12 exit plan (40% at +1R, stop to
+0.2R, 2.2 ATR trail, 2.4R target, after costs).

Honesty rules: features are causal (bar t and earlier, 4h trend from the last closed 4h bar); models and their
probability threshold are chosen on 2025 only (fit Jan-Sep, pick threshold on Oct-Dec, refit on all 2025);
2026 is never looked at before the final scoring. Portfolio scoring allows one open position per pair.

Usage:  python tools/meta_label_research.py [--cache DIR] [--tf 15m,30m,1h]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.config import settings  # noqa: E402
from app.quant import supertrend_4h as st4h  # noqa: E402
from app.quant.nfi_freqcore_v12 import (  # noqa: E402
    NFI_SL_MAX_ATR,
    NFI_SL_MIN_ATR,
    NFI_SL_SWING_PAD_ATR,
    TAG_L1,
    TAG_L2,
    TAG_S1,
    TAG_S2,
    VETO_CHOP,
    VETO_DUMP,
    VETO_FEE,
    VETO_PUMP,
    compute_nfi_from_candles,
)
import strategy_lab as L  # noqa: E402

TF_SEC = {"15m": 900, "30m": 1800, "1h": 3600}
MAX_HOLD = 96
Y2026 = 1767225600
VAL_FROM = 1759276800  # 2025-10-01: threshold is picked on Oct-Dec 2025
TAG_NAMES = {TAG_L1: "L1", TAG_L2: "L2", TAG_S1: "S1", TAG_S2: "S2"}


def label_trade(
    a: dict[str, np.ndarray], t: int, d: int, risk: float, cost: float, plan: str = "NFI"
) -> tuple[float, int] | None:
    """Exit plan on one candidate; returns (net R after costs, exit bar).
    NFI: 40% at +1R, stop -> +0.2R, 2.2 ATR trail, 2.4R target.  ST: 50% at +0.7R, stop -> entry, 3 ATR trail, 8R."""
    tp1_r, part, lock_r, trail, tp2_r = (1.0, 0.4, 0.2, 2.2, 2.4) if plan == "NFI" else (0.7, 0.5, 0.0, 3.0, 8.0)
    o, h, lo, c, atr = a["opens"], a["highs"], a["lows"], a["closes"], a["nfi_atr14"]
    n = len(c)
    if t + 1 >= n or risk <= 0:
        return None
    entry = float(o[t + 1])
    sl = entry - d * risk
    tp1, tp2 = entry + d * tp1_r * risk, entry + d * tp2_r * risk
    hit1 = False
    banked = 0.0
    best = entry
    k_end = min(n - 1, t + 1 + MAX_HOLD)
    exit_r = None
    k = t + 1
    for k in range(t + 1, k_end + 1):
        hk, lk, ok = float(h[k]), float(lo[k]), float(o[k])
        if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
            fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > t + 1 else sl
            exit_r = (fill - entry) * d / risk
            break
        fav = hk if d == 1 else lk
        if not hit1 and ((d == 1 and hk >= tp1) or (d == -1 and lk <= tp1)):
            hit1 = True
            banked = part * tp1_r
            lock = entry + d * lock_r * risk
            sl = max(sl, lock) if d == 1 else min(sl, lock)
        if hit1 and ((d == 1 and hk >= tp2) or (d == -1 and lk <= tp2)):
            exit_r = tp2_r
            break
        if hit1:
            best = max(best, fav) if d == 1 else min(best, fav)
            tr = best - d * trail * float(atr[k])
            sl = max(sl, tr) if d == 1 else min(sl, tr)
    if exit_r is None:
        exit_r = (float(c[k_end]) - entry) * d / risk
        k = k_end
    gross = banked + ((1.0 - part) if hit1 else 1.0) * exit_r
    return gross - cost * entry / risk, k


def candidates_for(sym: str, cost: float, tf: str, cache: Path, app_range: str | None = None) -> list[dict[str, Any]]:
    if app_range:
        # Instruments Binance does not list (XAUUSD): the live app's own history (non-synthetic bars only)
        from nfi_band_guard_backtest import fetch as app_fetch

        bars = app_fetch(sym, tf, app_range, cache)
        h1 = app_fetch(sym, "1h", "6A", cache)
        h4 = app_fetch(sym, "4h", "6A", cache)
    else:
        bars = L.fetch_binance(sym, tf, cache)
        h1 = L.fetch_binance(sym, "1h", cache)
        h4 = L.fetch_binance(sym, "4h", cache)
    settings.nfi_retired_tags = ""  # see every condition; the models decide
    med = float(np.median([b["close"] for b in bars]))
    a = compute_nfi_from_candles(bars, timeframe=tf, roundtrip_cost_px=med * cost, htf_bars={"1h": h1, "4h": h4})
    t_arr, c, hi, lo = a["times"], a["closes"], a["highs"], a["lows"]
    atr = a["nfi_atr14"]
    st = st4h.compute_arrays(h4)["st"]
    h4_close = np.array([b["time"] + 14400 for b in h4], dtype=np.int64)

    conds = [(TAG_L1, a["nfi_cond_l1"]), (TAG_L2, a["nfi_cond_l2"]), (TAG_S1, a["nfi_cond_s1"]), (TAG_S2, a["nfi_cond_s2"])]
    out: list[dict[str, Any]] = []
    mask = a["nfi_veto_mask"]
    for t in range(min(260, len(c) // 4), len(c) - 1):
        fired = [tag for tag, arr in conds if arr[t] and not arr[t - 1]]
        if not fired:
            continue
        tag = fired[0]
        d = 1 if tag > 0 else -1
        av = float(atr[t])
        if not av > 0:
            continue
        if d == 1:
            raw = (c[t] - float(np.min(lo[max(0, t - 5) : t + 1]))) + NFI_SL_SWING_PAD_ATR * av
        else:
            raw = (float(np.max(hi[max(0, t - 5) : t + 1])) - c[t]) + NFI_SL_SWING_PAD_ATR * av
        risk = min(max(raw, NFI_SL_MIN_ATR * av), NFI_SL_MAX_ATR * av)
        lab = label_trade(a, t, d, risk, cost)
        if lab is None:
            continue
        net_r, k_exit = lab
        lab_st = label_trade(a, t, d, risk, cost, plan="ST")
        j = int(np.searchsorted(h4_close, int(t_arr[t]) + TF_SEC[tf], side="right")) - 1
        st_al = float(st[j]) * d if j >= 210 else 0.0
        m = int(mask[t])
        hour = (int(t_arr[t]) // 3600) % 24

        def g(key: str) -> float:
            v = float(a[key][t]) if key in a else float("nan")
            return v if np.isfinite(v) else 0.0

        feats = {
            "tag_L1": float(tag == TAG_L1), "tag_L2": float(tag == TAG_L2),
            "tag_S1": float(tag == TAG_S1), "tag_S2": float(tag == TAG_S2), "dir": float(d),
            "veto_pump": float(bool(m & VETO_PUMP)), "veto_dump": float(bool(m & VETO_DUMP)),
            "veto_chop": float(bool(m & VETO_CHOP)), "veto_fee": float(bool(m & VETO_FEE)),
            "rsi4": g("nfi_rsi4"), "rsi14": g("nfi_rsi14"), "rsi14_dir": (g("nfi_rsi14") - 50) * d,
            "adx": g("nfi_adx14"), "di_dir": (g("nfi_plus_di") - g("nfi_minus_di")) * d,
            "ewo_dir": g("nfi_ewo") * d, "willr": g("nfi_williams_r"), "bbw": g("nfi_bb_width"),
            "rvol": g("nfi_rvol"),
            "stretch21": (c[t] - g("nfi_ema21")) / av * d, "stretch200": (c[t] - g("nfi_ema200")) / av * d,
            "ema50_200": (g("nfi_ema50") - g("nfi_ema200")) / av * d,
            "h1_ssl_dir": g("nfi_h1_ssl") * d, "h1_rsi": g("nfi_h1_rsi14"), "h1_roc_dir": g("nfi_h1_roc4") * d,
            "h4_ssl_dir": g("nfi_h4_ssl") * d, "h4_ewo_dir": g("nfi_h4_ewo") * d,
            "h4_above200": float(np.sign(g("nfi_h4_close") - g("nfi_h4_ema200"))) * d,
            "st4h_aligned": st_al, "atr_pct": av / c[t] * 100.0, "risk_atr": risk / av,
            "ret24_dir": (c[t] / c[max(0, t - 24)] - 1.0) * 100.0 * d,
            "hour_sin": float(np.sin(2 * np.pi * hour / 24)), "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        }
        out.append({
            "sym": sym, "t": int(t_arr[t]), "t_exit": int(t_arr[k_exit]), "tag": TAG_NAMES[tag], "dir": d,
            "vetoed": bool(m), "net_r": float(net_r), "feats": feats, "mask": m,
            "st_net_r": float(lab_st[0]) if lab_st else float(net_r), "st_t_exit": int(t_arr[lab_st[1]]) if lab_st else int(t_arr[k_exit]),
        })
    return out


def portfolio(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One open position per pair, chronological."""
    taken: list[dict[str, Any]] = []
    busy: dict[str, int] = {}
    for r in sorted(rows, key=lambda z: z["t"]):
        if r["t"] <= busy.get(r["sym"], -1):
            continue
        taken.append(r)
        busy[r["sym"]] = r["t_exit"]
    return taken


def score(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "n=   0"
    r = np.array([x["net_r"] for x in sorted(rows, key=lambda z: z["t"])])
    gp, gl = float(r[r > 0].sum()), float(-r[r < 0].sum())
    eq = np.cumsum(r)
    dd = float(np.max(np.maximum.accumulate(np.r_[0.0, eq])[1:] - eq))
    pairs = {x["sym"] for x in rows}
    prof = sum(1 for s in pairs if sum(x["net_r"] for x in rows if x["sym"] == s) > 0)
    return (f"n={len(r):4d} isabet=%{100 * np.mean(r > 0):4.1f} PF={gp / gl if gl else 99:4.2f} "
            f"net={r.sum():+7.1f}R dd={dd:5.1f}R kârlı parite {prof}/{len(pairs)}")


def fit_and_pick(
    model_factory: Any, train: list[dict[str, Any]], names: list[str], val_from: int = VAL_FROM, min_trades: int = 30
) -> tuple[Any, float]:
    """Fit on Jan-Sep 2025, pick the probability threshold on Oct-Dec 2025 (best total R of the portfolio with at
    least 30 trades), then refit on all 2025."""
    fit = [r for r in train if r["t"] < val_from]
    val = [r for r in train if r["t"] >= val_from]
    X = lambda rs: np.array([[r["feats"][k] for k in names] for r in rs])  # noqa: E731
    y = lambda rs: np.array([1 if r["net_r"] > 0 else 0 for r in rs])  # noqa: E731
    m = model_factory()
    m.fit(X(fit), y(fit))
    pv = m.predict_proba(X(val))[:, 1]
    best_thr, best_net = 0.5, -1e9
    for thr in np.arange(0.40, 0.76, 0.02):
        sel = portfolio([r for r, p in zip(val, pv) if p >= thr])
        if len(sel) < min_trades:
            continue
        net = sum(x["net_r"] for x in sel)
        if net > best_net:
            best_net, best_thr = net, float(thr)
    m2 = model_factory()
    m2.fit(X(train), y(train))
    return m2, best_thr


def main() -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    ap.add_argument("--tf", default="15m,30m,1h")
    ap.add_argument("--app-symbol", default="", help="e.g. XAUUSD: use the live app's history (time split 2/3 | 1/3)")
    args = ap.parse_args()
    cache = Path(args.cache)
    if args.app_symbol:
        app_mode(args.app_symbol, args.tf.split(","), cache)
        return

    for tf in args.tf.split(","):
        rows: list[dict[str, Any]] = []
        for sym, cost in L.PAIRS:
            rows += candidates_for(sym, cost, tf, cache)
        names = sorted(rows[0]["feats"])
        train = [r for r in rows if r["t"] < Y2026]
        test = [r for r in rows if r["t"] >= Y2026]
        lr, lr_thr = fit_and_pick(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)), train, names)
        gb, gb_thr = fit_and_pick(
            lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=60, l2_regularization=1.0),
            train, names,
        )
        Xt = np.array([[r["feats"][k] for k in names] for r in test])
        p_lr = lr.predict_proba(Xt)[:, 1] if len(test) else np.array([])
        p_gb = gb.predict_proba(Xt)[:, 1] if len(test) else np.array([])

        cur = lambda rs: [r for r in rs if not r["vetoed"] and r["tag"] != "L1"]  # noqa: E731
        print(f"\n=== {tf} · 9 kripto parite · aday sayısı 2025={len(train)} 2026={len(test)} · eşikler LR={lr_thr:.2f} GB={gb_thr:.2f} ===")
        print(f"  A  Bugünkü NFI (sıkı korumalar, L1 kapalı)   2026 {score(portfolio(cur(test)))}")
        print(f"  B  Korumasız tüm adaylar                    2026 {score(portfolio(test))}")
        print(f"  C  Meta-etiket · lojistik puan              2026 {score(portfolio([r for r, p in zip(test, p_lr) if p >= lr_thr]))}")
        print(f"  D  Meta-etiket · gradyan ağaç               2026 {score(portfolio([r for r, p in zip(test, p_gb) if p >= gb_thr]))}")
        print(f"  E  Bugünkü NFI + gradyan ağaç onayı          2026 {score(portfolio([r for r, p in zip(test, p_gb) if p >= gb_thr and not r['vetoed'] and r['tag'] != 'L1']))}")
        resc = [r for r, p in zip(test, p_gb) if p >= gb_thr and r["vetoed"]]
        print(f"     D'nin geri kazandığı (korumaya takılan) adaylar: {score(resc)}")
        if hasattr(gb, "predict_proba"):
            pass
        # F: NFI entries as timing inside the Supertrend 4h trend, managed with the Supertrend exit plan
        def as_st(rs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [{**r, "net_r": r["st_net_r"], "t_exit": r["st_t_exit"]} for r in rs]
        for lbl, rs in (("2025", train), ("2026", test)):
            al = [r for r in rs if r["feats"]["st4h_aligned"] > 0]
            print(f"  F  NFI zamanlama · ST4s yönünde · ST çıkışı  {lbl} {score(portfolio(as_st(al)))}")
            print(f"  F' F + bugünkü korumalar (L1 kapalı)       {lbl} {score(portfolio(as_st(cur(al))))}")
        # Each guard on its own: trades it blocked, had they been taken (independent labels, no portfolio)
        for lbl, rs in (("2025", train), ("2026", test)):
            parts = []
            for name, bit in (("dip-satış", VETO_DUMP), ("pump", VETO_PUMP), ("ölü bant", VETO_CHOP), ("komisyon", VETO_FEE)):
                blk = [r for r in rs if r["mask"] & bit]
                if blk:
                    rr = np.array([x["net_r"] for x in blk]); gp, gl = rr[rr > 0].sum(), -rr[rr < 0].sum()
                    parts.append(f"{name}: n={len(blk)} PF={gp / gl if gl else 99:.2f} ort={rr.mean():+.2f}R")
            print(f"     Korumaların engellediği işlemler {lbl}: " + " · ".join(parts))
        # in-sample reference (2025), to see the gap between fit and test
        X25 = np.array([[r["feats"][k] for k in names] for r in train])
        p25 = gb.predict_proba(X25)[:, 1]
        print(f"     (referans, 2025 eğitim yılı) A {score(portfolio(cur(train)))}")
        print(f"     (referans, 2025 eğitim yılı) D {score(portfolio([r for r, p in zip(train, p25) if p >= gb_thr]))}")


def app_mode(sym: str, tfs: list[str], cache: Path) -> None:
    """Same comparison on one instrument from the app's history (XAUUSD: at most ~180 days), split in time:
    first 2/3 to fit / pick the threshold (its last third validates), last 1/3 untouched test."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ranges = {"1h": "6A", "30m": "3A", "15m": "1A"}
    cost = 0.0002  # gold spread + fees as a fraction of price
    for tf in tfs:
        rows = candidates_for(sym, cost, tf, cache, app_range=ranges.get(tf, "6A"))
        if len(rows) < 60:
            print(f"\n=== {sym} {tf}: only {len(rows)} candidates — too few to measure ===")
            continue
        ts = sorted(r["t"] for r in rows)
        split = ts[int(len(ts) * 0.66)]
        train = [r for r in rows if r["t"] < split]
        test = [r for r in rows if r["t"] >= split]
        val_from = sorted(r["t"] for r in train)[int(len(train) * 0.66)]
        names = sorted(rows[0]["feats"])
        cur = lambda rs: [r for r in rs if not r["vetoed"] and r["tag"] != "L1"]  # noqa: E731
        import time as _t

        fmt = lambda x: _t.strftime("%Y-%m-%d", _t.gmtime(x))  # noqa: E731
        print(f"\n=== {sym} {tf} · {len(rows)} aday · öğrenme {fmt(ts[0])}..{fmt(split)} ({len(train)}) · sınav {fmt(split)}..{fmt(ts[-1])} ({len(test)}) ===")
        for lbl, rs in (("öğrenme", train), ("SINAV", test)):
            print(f"  A  Bugünkü NFI (sıkı korumalar, L1 kapalı)   {lbl:8s} {score(portfolio(cur(rs)))}")
            print(f"  B  Korumasız tüm adaylar                    {lbl:8s} {score(portfolio(rs))}")
            st_rows = [{**r, "net_r": r["st_net_r"], "t_exit": r["st_t_exit"]} for r in rs if r["feats"]["st4h_aligned"] > 0]
            print(f"  F  NFI zamanlama · ST4s yönünde · ST çıkışı  {lbl:8s} {score(portfolio(st_rows))}")
            parts = []
            for name, bit in (("dip-satış", VETO_DUMP), ("pump", VETO_PUMP), ("ölü bant", VETO_CHOP), ("komisyon", VETO_FEE)):
                blk = [r for r in rs if r["mask"] & bit]
                if blk:
                    rr = np.array([x["net_r"] for x in blk]); gp, gl = rr[rr > 0].sum(), -rr[rr < 0].sum()
                    parts.append(f"{name}: n={len(blk)} PF={gp / gl if gl else 99:.2f} ort={rr.mean():+.2f}R")
            print(f"     Korumaların engellediği işlemler ({lbl}): " + " · ".join(parts))
        try:
            lr, lr_thr = fit_and_pick(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)), train, names, val_from, 10)
            gb, gb_thr = fit_and_pick(lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=25, l2_regularization=1.0), train, names, val_from, 10)
            Xt = np.array([[r["feats"][k] for k in names] for r in test])
            p_lr, p_gb = lr.predict_proba(Xt)[:, 1], gb.predict_proba(Xt)[:, 1]
            print(f"  C  Meta-etiket · lojistik (eşik {lr_thr:.2f})          SINAV    {score(portfolio([r for r, p in zip(test, p_lr) if p >= lr_thr]))}")
            print(f"  D  Meta-etiket · gradyan ağaç (eşik {gb_thr:.2f})      SINAV    {score(portfolio([r for r, p in zip(test, p_gb) if p >= gb_thr]))}")
        except Exception as exc:  # noqa: BLE001
            print(f"  C/D  model kurulamadı: {exc}")


if __name__ == "__main__":
    main()
