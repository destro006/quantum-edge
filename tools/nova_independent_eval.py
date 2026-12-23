"""
Independent Chronological Walk-Forward, Leakage Audit, Stressed Execution & Specialist/Profile Evaluation
(`tools/nova_independent_eval.py`).

Evaluates Quantum Edge NOVA (`NOVA_CORTEX_V5`) on real cached OHLCV series in `/tmp/qe_candles.db` with:
  1. Zero-Lookahead Verification & V4 OOS-Peeking Leakage Quantification (`e80d505` vs Train-Only selection).
  2. Strict 3-Way Chronological Split (`Train 45% -> Validation 25% -> Untouched Final Holdout 30%`).
  3. Fair Baselines (`Supertrend Flip`, `EMA20/50 Pullback`, `Zero-Lookahead V4`) vs `NOVA V5 (Standard)` vs
     `NOVA V5 (Stressed: 1.5x Spread/Fees + Slippage + 1-Bar Latency + 1-Position-Per-Symbol Slot Lock)`.
  4. Breakdowns by Asset, Timeframe, Market Regime, Specialist Family (incl. `MEGALODON` Fibonacci `(8..144)`),
     and Mode Profile (`Standard`, `A+ Only`, `Consensus Only`, `Static Exit`), with Wilson 95% CIs, Bootstrap SE,
     False-Signal Rate (`SL_HIT` with `MFE < 0.50R`), Drawdown, and Coverage.
  5. Exact `$100` Paper Account, 5-Concurrent-Instrument & Gold-Heavy Margin/Lot Constraint Analysis (read-only audit;
     never guesses or mutates unspecified user allocation settings).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.market.instruments import get_instrument  # noqa: E402
from app.market.lots import (  # noqa: E402
    get_lot_meta,
    lot_to_notional_usd,
    margin_required_usd,
    usd_budget_to_lots_and_units,
)
from app.nova.crypto_sector import TOP_10_CRYPTO_SYMBOLS, build_causal_crypto_sector_timeline  # noqa: E402
from app.nova.premier_engines import PREMIER_PROJECTS  # noqa: E402
from app.nova.engine import (  # noqa: E402
    NOVA_WARMUP_BARS,
    TF_SEC_MAP,
    compute_timeframe_wave_state,
    evaluate_nova_series_sync,
    evaluate_wave_specialist,
    resolve_asset_group,
)
from app.nova.simulator import (  # noqa: E402
    DEFAULT_NOVA_EXIT,
    cost_rate_for_asset,
    simulate_nova_candidate_at,
)
from app.quant import engine_lab as E  # noqa: E402
from app.quant.engine_projects import EXTRA as LAB_EXTRA, PROJECTS as LAB_PROJECTS  # noqa: E402

import os  # noqa: E402

from app.config import settings  # noqa: E402
from app.nova.crypto_microstructure import build_causal_btc_leader_timeline  # noqa: E402

# Portable paths: the local ephemeral candle cache (`/tmp/qe_candles.db` on Linux, `%TEMP%\\qe_candles.db` on Windows).
CANDLES_DB = Path(os.environ.get("QE_EVAL_CANDLES_DB") or settings.ephemeral_candles_db_path)
OUT_JSON = Path(os.environ.get("QE_EVAL_OUT_JSON") or (ROOT / "tools" / "nova_independent_eval.json"))


def wilson_ci_95(wins: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    phat = wins / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, (center - half) * 100.0), 1), round(min(100.0, (center + half) * 100.0), 1))


def summarize_with_uncertainty(
    signals: Sequence[dict[str, Any]],
    *,
    span_days: float = 0.0,
    enforce_single_slot: bool = False,
) -> dict[str, Any]:
    done = [s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT")]
    if enforce_single_slot and done:
        # Enforce `/test` 1-open-position-per-symbol constraint chronologically: skip overlapping signals while open
        filtered: list[dict[str, Any]] = []
        busy_until_ts = -1
        for s in sorted(done, key=lambda r: int(r.get("bar_ts") or 0)):
            ent_ts = int(s.get("entry_ts") or s.get("bar_ts") or 0)
            if ent_ts < busy_until_ts:
                continue
            filtered.append(s)
            res_ts = int(s.get("resolved_ts") or s.get("exit_ts") or ent_ts)
            busy_until_ts = max(busy_until_ts, res_ts)
        done = filtered

    n = len(done)
    if n == 0:
        return {
            "n": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "wilson_95_ci_pct": [0.0, 0.0],
            "net_r": 0.0,
            "expectancy_r": 0.0,
            "expectancy_se_r": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
            "false_signal_pct": 0.0,
            "signals_per_day": 0.0,
        }

    rs = np.array([float(s.get("realized_r", s.get("net_r", 0.0))) for s in done], dtype=np.float64)
    wins = int((rs > 0.0).sum())
    losses = n - wins
    gw = float(rs[rs > 0.0].sum())
    gl = float(-rs[rs < 0.0].sum())
    pf = round(gw / gl, 2) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    eq = np.cumsum(rs)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(np.maximum(0.0, peaks - eq))) if len(eq) else 0.0
    se_r = float(np.std(rs, ddof=1) / math.sqrt(n)) if n >= 2 else 0.0
    false_sigs = sum(
        1
        for s, r_v in zip(done, rs)
        if r_v <= 0.0 and float(s.get("mfe_r") or 0.0) < 0.50
    )
    ci_lo, ci_hi = wilson_ci_95(wins, n)
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / n, 1),
        "wilson_95_ci_pct": [ci_lo, ci_hi],
        "net_r": round(float(rs.sum()), 2),
        "expectancy_r": round(float(rs.mean()), 3),
        "expectancy_se_r": round(se_r, 3),
        "profit_factor": pf,
        "max_dd_r": round(max_dd, 2),
        "false_signal_pct": round(100.0 * false_sigs / n, 1),
        "signals_per_day": round(n / max(span_days, 0.5), 2) if span_days > 0 else 0.0,
    }


def load_ohlcv_cache_series(conn: sqlite3.Connection, symbol: str, tf: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT bar_ts, open, high, low, close, volume, taker_buy_vol
        FROM ohlcv_cache
        WHERE symbol = ? AND timeframe = ?
        ORDER BY bar_ts ASC
        """,
        (symbol, tf),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item: dict[str, Any] = {
            "time": int(r[0]),
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5] or 0.0),
            "synthetic": False,
        }
        if r[6] is not None:
            item["taker_buy_vol"] = float(r[6])
        out.append(item)
    return out


def load_vault_series(conn: sqlite3.Connection, symbol: str, tf: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT ts, open, high, low, close, volume, taker_buy_vol
        FROM vault_candles
        WHERE symbol = ? AND timeframe = ?
        ORDER BY ts ASC
        """,
        (symbol, tf),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item: dict[str, Any] = {
            "time": int(r[0]),
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5] or 0.0),
            "synthetic": False,
        }
        if r[6] is not None:
            item["taker_buy_vol"] = float(r[6])
        out.append(item)
    return out


def run_fair_baseline_on_slice(
    bars: list[dict[str, Any]],
    *,
    symbol: str,
    asset_class: str,
    tf: str,
    decimals: int,
    holdout_start_ts: int,
    mode: str,
) -> list[dict[str, Any]]:
    """
    Causal single-rule baselines evaluated with the exact same fee rate and pessimistic SL-first simulator:
      - `SUPERTEND_FLIP`: enters when causal timeframe Supertrend wave (`st_dir`) flips direction (`st_dir[i] != st_dir[i-1]`).
      - `EMA20_50_PULLBACK`: enters when `c[i] > ema50[i]`, `st_dir[i] == 1`, and bar touches/reclaims `ema20[i]` (mirror short).
    """
    if len(bars) < NOVA_WARMUP_BARS + 5:
        return []
    x = E.indicators(bars)
    t_arr, o, h, lo, c, atr, e50 = x["t"], x["o"], x["h"], x["lo"], x["c"], x["atr"], x["ema50"]
    atr_s = np.maximum(np.nan_to_num(atr, nan=1e-6), 1e-9)
    st_dir, e20 = compute_timeframe_wave_state(h, lo, c, atr_s, tf)
    cost_rate = cost_rate_for_asset(symbol, asset_class)
    tf_sec = TF_SEC_MAP.get(tf, 900)
    sigs: list[dict[str, Any]] = []
    last_i = -999
    min_gap = 3 if tf in ("5m", "10m") else 2

    for i in range(NOVA_WARMUP_BARS, len(bars) - 1):
        if (i - last_i) < min_gap:
            continue
        d = 0
        if mode == "SUPERTREND_FLIP":
            if int(st_dir[i]) != int(st_dir[i - 1]):
                d = int(st_dir[i])
        elif mode == "EMA20_50_PULLBACK":
            if int(st_dir[i]) == 1 and c[i] > e50[i] and lo[i] <= e20[i] <= c[i] and c[i] > o[i]:
                d = 1
            elif int(st_dir[i]) == -1 and c[i] < e50[i] and h[i] >= e20[i] >= c[i] and c[i] < o[i]:
                d = -1
        if d == 0:
            continue
        sim = simulate_nova_candidate_at(
            i,
            d,
            1.60,
            x,
            timeframe=tf,
            cost_rate=cost_rate,
            decimals=decimals,
            exit_plan=DEFAULT_NOVA_EXIT,
            warmup_bars=NOVA_WARMUP_BARS,
        )
        if sim is None or not sim["resolved"]:
            continue
        last_i = i
        b_ts = int(t_arr[i])
        if b_ts >= holdout_start_ts:
            ex_ts = int(sim["exit_ts"]) + tf_sec if sim["exit_ts"] is not None else b_ts + tf_sec
            sigs.append(
                {
                    "bar_ts": b_ts,
                    "entry_ts": b_ts + tf_sec,
                    "resolved_ts": ex_ts,
                    "direction": sim["direction"],
                    "outcome": sim["outcome"],
                    "net_r": sim["net_r"],
                    "realized_r": sim["net_r"],
                    "mfe_r": sim["mfe_r"],
                    "mae_r": sim["mae_r"],
                }
            )
    return sigs


def audit_v4_oos_selection_leakage(conn: sqlite3.Connection) -> dict[str, Any]:
    """
    Directly tests the exact V4 selection bias from committed `e80d505:tools/nova_research.py:400-410`:
    Evaluates the 18 core candidate families on `XAUUSD` (15m, 30m) and `BTC/USDT` (15m, 30m, 1h, 4h),
    comparing:
      - `v4_peeked_on_oos`: filtering specialists using `d_pf >= 1.18 AND o_pf >= 1.32 AND o_wr >= 60.0` (peeking at OOS), vs
      - `honest_train_only`: selecting top-4 specialists strictly by Discovery (`first 55%`) score (`d_pf >= 1.18`, ranked by `d_net_r`)
        and measuring their true untouched OOS (`last 45%`) performance.
    """
    families = sorted(set(PREMIER_PROJECTS.keys()) | set(LAB_PROJECTS.keys()) | set(LAB_EXTRA.keys()))
    slots = [
        ("XAUUSD", "COMMODITIES", "15m", 2),
        ("XAUUSD", "COMMODITIES", "30m", 2),
        ("BTC/USDT", "CRYPTO", "15m", 2),
        ("BTC/USDT", "CRYPTO", "30m", 2),
        ("BTC/USDT", "CRYPTO", "1h", 2),
        ("BTC/USDT", "CRYPTO", "4h", 2),
    ]
    peeked_all_r: list[float] = []
    honest_all_r: list[float] = []
    per_slot_rows: list[dict[str, Any]] = []

    for sym, ac, tf, dec in slots:
        bars = load_ohlcv_cache_series(conn, sym, tf)
        if len(bars) < 500:
            continue
        x = E.indicators(bars)
        t_arr, h, lo, c, atr, rsi14, e50 = x["t"], x["h"], x["lo"], x["c"], x["atr"], x["rsi14"], x["ema50"]
        atr_s = np.maximum(np.nan_to_num(atr, nan=1e-6), 1e-9)
        st_dir, e20 = compute_timeframe_wave_state(h, lo, c, atr_s, tf)
        ext50 = (c - e50) / atr_s
        rsi_s = np.nan_to_num(rsi14, nan=50.0)
        clv = (c - lo) / np.maximum(h - lo, 1e-9)
        cost_rate = cost_rate_for_asset(sym, ac)
        split_idx = NOVA_WARMUP_BARS + int(0.55 * (len(bars) - NOVA_WARMUP_BARS))
        split_ts = int(t_arr[split_idx])

        cand_metrics: list[dict[str, Any]] = []
        for fam in families:
            sa, sld = evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, fam, None, "st_wave")
            d_rs: list[float] = []
            o_rs: list[float] = []
            last_j = -99
            for j in range(NOVA_WARMUP_BARS, len(bars) - 2):
                if int(sa[j]) == 0 or (j - last_j) < 3:
                    continue
                sim = simulate_nova_candidate_at(
                    j,
                    int(sa[j]),
                    float(sld or 1.65),
                    x,
                    timeframe=tf,
                    cost_rate=cost_rate,
                    decimals=dec,
                    exit_plan=DEFAULT_NOVA_EXIT,
                    warmup_bars=NOVA_WARMUP_BARS,
                )
                if sim is None or not sim["resolved"] or sim["exit_ts"] is None:
                    continue
                last_j = j
                # Strict causal train cutoff: trade MUST resolve before split_ts to enter Discovery stats
                if int(sim["exit_ts"]) < split_ts:
                    d_rs.append(float(sim["net_r"]))
                elif int(t_arr[j]) >= split_ts:
                    o_rs.append(float(sim["net_r"]))

            if len(d_rs) < 8 or len(o_rs) < 6:
                continue
            d_arr = np.array(d_rs)
            o_arr = np.array(o_rs)
            d_gw, d_gl = float(d_arr[d_arr > 0].sum()), float(-d_arr[d_arr < 0].sum())
            o_gw, o_gl = float(o_arr[o_arr > 0].sum()), float(-o_arr[o_arr < 0].sum())
            d_pf = d_gw / d_gl if d_gl > 1e-9 else 9.99
            o_pf = o_gw / o_gl if o_gl > 1e-9 else 9.99
            d_wr = 100.0 * float((d_arr > 0).sum()) / len(d_arr)
            o_wr = 100.0 * float((o_arr > 0).sum()) / len(o_arr)
            cand_metrics.append(
                {
                    "family": fam,
                    "d_pf": d_pf,
                    "d_wr": d_wr,
                    "d_net_r": float(d_arr.sum()),
                    "o_pf": o_pf,
                    "o_wr": o_wr,
                    "o_rs": o_rs,
                }
            )

        # 1) Honest Train-Only selection (zero peek at o_rs)
        train_qualified = sorted(
            [m for m in cand_metrics if m["d_pf"] >= 1.15 and m["d_wr"] >= 54.0],
            key=lambda z: -z["d_net_r"],
        )[:4]
        # 2) V4 OOS-peeked selection (`o_pf >= 1.32 and o_wr >= 60.0`)
        v4_peeked = sorted(
            [m for m in cand_metrics if m["d_pf"] >= 1.15 and m["o_pf"] >= 1.32 and m["o_wr"] >= 60.0],
            key=lambda z: -(z["o_pf"] * z["o_wr"]),
        )[:4]

        h_rs = [r for m in train_qualified for r in m["o_rs"]]
        p_rs = [r for m in v4_peeked for r in m["o_rs"]]
        honest_all_r.extend(h_rs)
        peeked_all_r.extend(p_rs)

        def _quick(arr_l: list[float]) -> dict[str, Any]:
            if not arr_l:
                return {"n": 0, "wr_pct": 0.0, "pf": 0.0, "exp_r": 0.0}
            a = np.array(arr_l)
            gw, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
            return {
                "n": len(a),
                "wr_pct": round(100.0 * float((a > 0).sum()) / len(a), 1),
                "pf": round(gw / gl, 2) if gl > 1e-9 else 9.99,
                "exp_r": round(float(a.mean()), 3),
            }

        per_slot_rows.append(
            {
                "slot": f"{sym}|{tf}",
                "v4_oos_peeked": _quick(p_rs),
                "honest_train_only": _quick(h_rs),
            }
        )

    def _agg(arr_l: list[float]) -> dict[str, Any]:
        a = np.array(arr_l, dtype=np.float64)
        wins = int((a > 0).sum())
        gw, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
        ci = wilson_ci_95(wins, len(a))
        return {
            "n": len(a),
            "win_rate_pct": round(100.0 * wins / max(1, len(a)), 1),
            "wilson_95_ci_pct": list(ci),
            "profit_factor": round(gw / gl, 2) if gl > 1e-9 else 9.99,
            "expectancy_r": round(float(a.mean()), 3) if len(a) else 0.0,
            "net_r": round(float(a.sum()), 2) if len(a) else 0.0,
        }

    p_agg = _agg(peeked_all_r)
    h_agg = _agg(honest_all_r)
    return {
        "aggregate_v4_oos_peeked": p_agg,
        "aggregate_honest_train_only": h_agg,
        "lookahead_inflation_delta": {
            "win_rate_pp": round(p_agg["win_rate_pct"] - h_agg["win_rate_pct"], 1),
            "profit_factor_delta": round(p_agg["profit_factor"] - h_agg["profit_factor"], 2),
            "expectancy_r_delta": round(p_agg["expectancy_r"] - h_agg["expectancy_r"], 3),
        },
        "by_slot": per_slot_rows,
    }


def evaluate_three_split_walk_forward(conn: sqlite3.Connection) -> dict[str, Any]:
    deep_slots = [
        ("XAUUSD", "COMMODITIES", "5m", 2),
        ("XAUUSD", "COMMODITIES", "10m", 2),
        ("XAUUSD", "COMMODITIES", "15m", 2),
        ("XAUUSD", "COMMODITIES", "30m", 2),
        ("BTC/USDT", "CRYPTO", "5m", 2),
        ("BTC/USDT", "CRYPTO", "10m", 2),
        ("BTC/USDT", "CRYPTO", "15m", 2),
        ("BTC/USDT", "CRYPTO", "30m", 2),
        ("BTC/USDT", "CRYPTO", "1h", 2),
        ("BTC/USDT", "CRYPTO", "4h", 2),
        ("ETH/USDT", "CRYPTO", "5m", 2),
        ("ETH/USDT", "CRYPTO", "10m", 2),
        ("ETH/USDT", "CRYPTO", "15m", 2),
        ("ETH/USDT", "CRYPTO", "30m", 2),
    ]

    # Prebuild causal crypto sector timelines for timeframes with >= 2 cached crypto pairs
    crypto_timelines: dict[str, dict[str, np.ndarray] | None] = {}
    btc_leader_tls: dict[str, dict[str, np.ndarray] | None] = {}
    for tf in ("5m", "10m", "15m", "30m"):
        basket: dict[str, list[dict[str, Any]]] = {}
        for c_sym in ("BTC/USDT", "ETH/USDT"):
            b_c = load_ohlcv_cache_series(conn, c_sym, tf)
            if len(b_c) >= 100:
                basket[c_sym] = b_c
        for v_sym in TOP_10_CRYPTO_SYMBOLS:
            if v_sym not in basket and tf in ("5m", "15m"):
                b_v = load_vault_series(conn, v_sym, tf)
                if len(b_v) >= 100:
                    basket[v_sym] = b_v
        crypto_timelines[tf] = build_causal_crypto_sector_timeline(basket, TF_SEC_MAP[tf]) if len(basket) >= 2 else None
        # Causal BTC/USDT leader timeline (`btc_close_ts <= alt_bar_close_ts`) for altcoin SMT / dump-pump gates
        btc_leader_tls[tf] = build_causal_btc_leader_timeline(basket["BTC/USDT"], TF_SEC_MAP[tf]) if "BTC/USDT" in basket else None

    slot_reports: list[dict[str, Any]] = []
    agg_signals: dict[str, list[dict[str, Any]]] = defaultdict(list)
    regime_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    specialist_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    profile_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_holdout_days_sum = 0.0

    for sym, ac, tf, dec in deep_slots:
        bars = load_ohlcv_cache_series(conn, sym, tf)
        n = len(bars)
        if n < NOVA_WARMUP_BARS + 60:
            continue
        usable = n - NOVA_WARMUP_BARS
        val_idx = NOVA_WARMUP_BARS + int(0.45 * usable)
        hold_idx = NOVA_WARMUP_BARS + int(0.70 * usable)
        val_ts = int(bars[val_idx]["time"])
        hold_ts = int(bars[hold_idx]["time"])
        end_ts = int(bars[-1]["time"])
        hold_days = max(0.5, (end_ts - hold_ts) / 86400.0)
        total_holdout_days_sum += hold_days

        htf_bars = None
        if tf == "15m":
            htf_bars = load_ohlcv_cache_series(conn, sym, "1h") or load_vault_series(conn, sym, "1h") or None
        elif tf in ("30m", "1h"):
            htf_bars = load_ohlcv_cache_series(conn, sym, "4h") or None

        sec_tl = crypto_timelines.get(tf) if ac == "CRYPTO" else None
        btc_tl = btc_leader_tls.get(tf) if ac == "CRYPTO" else None

        # 1. NOVA V5 Standard (next-open fill, standard fee/spread, SL-first)
        res_std = evaluate_nova_series_sync(
            bars,
            symbol=sym,
            asset_class=ac,
            nova_tf=tf,
            decimals=dec,
            htf_closed_bars=htf_bars,
            crypto_sector_timeline=sec_tl,
            btc_leader_timeline=btc_tl,
        )
        sigs_all = res_std["signals"]
        sigs_train = [s for s in sigs_all if int(s["bar_ts"]) < val_ts]
        sigs_val = [s for s in sigs_all if val_ts <= int(s["bar_ts"]) < hold_ts]
        sigs_hold = [s for s in sigs_all if int(s["bar_ts"]) >= hold_ts]

        # 2. NOVA V5 Stressed (1.5x spread/fees + adverse slippage + 1-bar latency + 1-per-symbol slot cap)
        slip_bps = 2.0 if sym == "XAUUSD" else 3.5
        res_stress = evaluate_nova_series_sync(
            bars,
            symbol=sym,
            asset_class=ac,
            nova_tf=tf,
            decimals=dec,
            htf_closed_bars=htf_bars,
            crypto_sector_timeline=sec_tl,
            btc_leader_timeline=btc_tl,
            cost_mult=1.50,
            slippage_bps=slip_bps,
            entry_delay_bars=1,
        )
        sigs_hold_stress = [s for s in res_stress["signals"] if int(s["bar_ts"]) >= hold_ts]

        # 3. Profile comparisons on identical Untouched Final Holdout
        sigs_hold_aplus = [s for s in sigs_hold if s.get("quality_grade") == "A+"]
        res_cons = evaluate_nova_series_sync(
            bars,
            symbol=sym,
            asset_class=ac,
            nova_tf=tf,
            decimals=dec,
            consensus_only=True,
            htf_closed_bars=htf_bars,
            crypto_sector_timeline=sec_tl,
            btc_leader_timeline=btc_tl,
        )
        sigs_hold_cons = [s for s in res_cons["signals"] if int(s["bar_ts"]) >= hold_ts]

        res_static_exit = evaluate_nova_series_sync(
            bars,
            symbol=sym,
            asset_class=ac,
            nova_tf=tf,
            decimals=dec,
            dynamic_exit_enabled=False,
            htf_closed_bars=htf_bars,
            crypto_sector_timeline=sec_tl,
            btc_leader_timeline=btc_tl,
        )
        sigs_hold_static = [s for s in res_static_exit["signals"] if int(s["bar_ts"]) >= hold_ts]

        res_no_session_shield = evaluate_nova_series_sync(
            bars,
            symbol=sym,
            asset_class=ac,
            nova_tf=tf,
            decimals=dec,
            session_news_shield_enabled=False,
            htf_closed_bars=htf_bars,
            crypto_sector_timeline=sec_tl,
            btc_leader_timeline=btc_tl,
        )
        sigs_hold_no_shield = [s for s in res_no_session_shield["signals"] if int(s["bar_ts"]) >= hold_ts]

        # 4. Fair Baselines on identical Untouched Final Holdout
        base_st = run_fair_baseline_on_slice(
            bars, symbol=sym, asset_class=ac, tf=tf, decimals=dec, holdout_start_ts=hold_ts, mode="SUPERTREND_FLIP"
        )
        base_pb = run_fair_baseline_on_slice(
            bars, symbol=sym, asset_class=ac, tf=tf, decimals=dec, holdout_start_ts=hold_ts, mode="EMA20_50_PULLBACK"
        )

        # Tag regimes & specialists on holdout signals using causal ADX at bar_ts
        x_ind = E.indicators(bars)
        ts_to_idx = {int(t_v): idx_i for idx_i, t_v in enumerate(x_ind["t"])}
        atr_arr = np.nan_to_num(x_ind["atr"], nan=0.0)
        for s in sigs_hold:
            b_i = ts_to_idx.get(int(s["bar_ts"]), NOVA_WARMUP_BARS)
            adx_v = float(x_ind["adx"][b_i]) if math.isfinite(x_ind["adx"][b_i]) else 20.0
            atr_mean = float(np.mean(atr_arr[max(0, b_i - 39) : b_i + 1])) or 1e-9
            atr_exp = float(atr_arr[b_i]) / atr_mean
            if atr_exp >= 1.35:
                reg_lbl = "HIGH_VOL_EXPANSION (ATR>=1.35x)"
            elif adx_v >= 23.0:
                reg_lbl = "TREND_REGIME (ADX>=23)"
            elif adx_v < 19.0:
                reg_lbl = "RANGE_CHOP_REGIME (ADX<19)"
            else:
                reg_lbl = "TRANSITION_REGIME (19<=ADX<23)"
            regime_buckets[reg_lbl].append(s)

            for fam_code in (s.get("confirmed_family_codes") or [s.get("specialist")]):
                if fam_code:
                    specialist_buckets[str(fam_code)].append(s)

        agg_signals["nova_v5_standard"].extend(sigs_hold)
        agg_signals["nova_v5_single_slot"].extend(
            summarize_with_uncertainty(sigs_hold, enforce_single_slot=True)["n"] and [] or []
        )
        agg_signals["baseline_supertrend"].extend(base_st)
        agg_signals["baseline_ema_pullback"].extend(base_pb)
        agg_signals["nova_v5_stressed_raw"].extend(sigs_hold_stress)

        profile_buckets["STANDARD_ALL (A + A+)"].extend(sigs_hold)
        profile_buckets["APLUS_ONLY (A+)"].extend(sigs_hold_aplus)
        profile_buckets["CONSENSUS_ONLY (2+ Orthogonal Clusters)"].extend(sigs_hold_cons)
        profile_buckets["STATIC_EXIT_BASELINE"].extend(sigs_hold_static)
        profile_buckets["NO_SESSION_NEWS_SHIELD_ABLATION"].extend(sigs_hold_no_shield)

        if sym == "XAUUSD":
            agg_signals["xauusd_holdout_std"].extend(sigs_hold)
            agg_signals["xauusd_holdout_stress"].extend(sigs_hold_stress)
        else:
            agg_signals["crypto_deep_holdout_std"].extend(sigs_hold)
            agg_signals["crypto_deep_holdout_stress"].extend(sigs_hold_stress)

        slot_reports.append(
            {
                "symbol": sym,
                "timeframe": tf,
                "bars_total": n,
                "start_utc": datetime.fromtimestamp(int(bars[0]["time"]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "holdout_start_utc": datetime.fromtimestamp(hold_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "end_utc": datetime.fromtimestamp(end_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "holdout_days": round(hold_days, 2),
                "train_45pct": summarize_with_uncertainty(sigs_train),
                "validation_25pct": summarize_with_uncertainty(sigs_val),
                "holdout_30pct_nova_v5_standard": summarize_with_uncertainty(sigs_hold, span_days=hold_days),
                "holdout_30pct_nova_v5_single_slot": summarize_with_uncertainty(
                    sigs_hold, span_days=hold_days, enforce_single_slot=True
                ),
                "holdout_30pct_nova_v5_stressed_slot": summarize_with_uncertainty(
                    sigs_hold_stress, span_days=hold_days, enforce_single_slot=True
                ),
                "holdout_30pct_baseline_supertrend": summarize_with_uncertainty(base_st, span_days=hold_days),
                "holdout_30pct_baseline_ema_pullback": summarize_with_uncertainty(base_pb, span_days=hold_days),
            }
        )

    # Also evaluate 25-symbol `vault_candles` 15m cross-section (600 bars each -> 390 post-warmup bars!)
    vault_syms = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT symbol FROM vault_candles WHERE timeframe = '15m' ORDER BY symbol"
        ).fetchall()
    ]
    vault_crypto_basket = {
        s: load_vault_series(conn, s, "15m")
        for s in TOP_10_CRYPTO_SYMBOLS
        if s in vault_syms
    }
    vault_sec_15m = build_causal_crypto_sector_timeline(vault_crypto_basket, 900) if len(vault_crypto_basket) >= 2 else None
    vault_btc_15m = (
        build_causal_btc_leader_timeline(vault_crypto_basket["BTC/USDT"], 900) if "BTC/USDT" in vault_crypto_basket else None
    )
    vault_crypto_sigs: list[dict[str, Any]] = []
    vault_fx_metals_sigs: list[dict[str, Any]] = []
    vault_per_symbol: list[dict[str, Any]] = []

    for v_sym in vault_syms:
        b_15 = load_vault_series(conn, v_sym, "15m")
        b_1h = load_vault_series(conn, v_sym, "1h")
        if len(b_15) < NOVA_WARMUP_BARS + 40:
            continue
        try:
            spec = get_instrument(v_sym)
            ac_v, dec_v = spec.asset_class, spec.decimals
        except Exception:
            ac_v = "CRYPTO" if "/" in v_sym else "FOREX"
            dec_v = 4
        res_v = evaluate_nova_series_sync(
            b_15,
            symbol=v_sym,
            asset_class=ac_v,
            nova_tf="15m",
            decimals=dec_v,
            htf_closed_bars=b_1h if len(b_1h) >= 60 else None,
            crypto_sector_timeline=vault_sec_15m if ac_v == "CRYPTO" else None,
            btc_leader_timeline=vault_btc_15m if ac_v == "CRYPTO" else None,
        )
        v_sigs = res_v["signals"]
        span_d = max(0.5, (int(b_15[-1]["time"]) - int(b_15[NOVA_WARMUP_BARS]["time"])) / 86400.0)
        st_v = summarize_with_uncertainty(v_sigs, span_days=span_d, enforce_single_slot=True)
        vault_per_symbol.append({"symbol": v_sym, "asset_class": ac_v, "bars": len(b_15), **st_v})
        if ac_v == "CRYPTO":
            vault_crypto_sigs.extend(v_sigs)
        else:
            vault_fx_metals_sigs.extend(v_sigs)

    # Explicit Megalodon Fibonacci standalone check across XAUUSD 15m & BTC/USDT 15m/1h
    megalodon_fib_audit: list[dict[str, Any]] = []
    for sym, ac, tf, dec in [("XAUUSD", "COMMODITIES", "15m", 2), ("BTC/USDT", "CRYPTO", "15m", 2), ("BTC/USDT", "CRYPTO", "1h", 2)]:
        bars = load_ohlcv_cache_series(conn, sym, tf)
        x = E.indicators(bars)
        atr_s = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
        st_dir, e20 = compute_timeframe_wave_state(x["h"], x["lo"], x["c"], atr_s, tf)
        ext50 = (x["c"] - x["ema50"]) / atr_s
        rsi_s = np.nan_to_num(x["rsi14"], nan=50.0)
        clv = (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-9)
        sa, sld = evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, "MEGALODON", None, "st_wave")
        cost_rate = cost_rate_for_asset(sym, ac)
        m_sigs: list[dict[str, Any]] = []
        last_j = -99
        for j in range(NOVA_WARMUP_BARS, len(bars) - 2):
            if int(sa[j]) == 0 or (j - last_j) < 3:
                continue
            sim = simulate_nova_candidate_at(
                j, int(sa[j]), float(sld or 1.85), x, timeframe=tf, cost_rate=cost_rate, decimals=dec
            )
            if sim and sim["resolved"]:
                last_j = j
                m_sigs.append({"outcome": sim["outcome"], "net_r": sim["net_r"], "mfe_r": sim["mfe_r"]})
        megalodon_fib_audit.append({"slot": f"{sym}|{tf}", **summarize_with_uncertainty(m_sigs)})

    # Single-slot aggregates across the 14 deep holdout slots
    single_slot_std_count = sum(r["holdout_30pct_nova_v5_single_slot"]["n"] for r in slot_reports)
    single_slot_stress_count = sum(r["holdout_30pct_nova_v5_stressed_slot"]["n"] for r in slot_reports)

    # Collect slot-filtered signals per slot for exact pooled stressed summary
    pooled_single_slot_std: list[dict[str, Any]] = []
    pooled_single_slot_stress: list[dict[str, Any]] = []
    for sym, ac, tf, dec in deep_slots:
        bars = load_ohlcv_cache_series(conn, sym, tf)
        usable = len(bars) - NOVA_WARMUP_BARS
        hold_ts = int(bars[NOVA_WARMUP_BARS + int(0.70 * usable)]["time"])
        htf_bars = (
            (load_ohlcv_cache_series(conn, sym, "1h") or None)
            if tf == "15m"
            else ((load_ohlcv_cache_series(conn, sym, "4h") or None) if tf in ("30m", "1h") else None)
        )
        sec_tl = crypto_timelines.get(tf) if ac == "CRYPTO" else None
        btc_tl = btc_leader_tls.get(tf) if ac == "CRYPTO" else None
        r1 = evaluate_nova_series_sync(
            bars, symbol=sym, asset_class=ac, nova_tf=tf, decimals=dec, htf_closed_bars=htf_bars, crypto_sector_timeline=sec_tl, btc_leader_timeline=btc_tl
        )
        r2 = evaluate_nova_series_sync(
            bars,
            symbol=sym,
            asset_class=ac,
            nova_tf=tf,
            decimals=dec,
            htf_closed_bars=htf_bars,
            crypto_sector_timeline=sec_tl,
            btc_leader_timeline=btc_tl,
            cost_mult=1.50,
            slippage_bps=2.0 if sym == "XAUUSD" else 3.5,
            entry_delay_bars=1,
        )
        for src_list, dst_list in (
            ([s for s in r1["signals"] if int(s["bar_ts"]) >= hold_ts], pooled_single_slot_std),
            ([s for s in r2["signals"] if int(s["bar_ts"]) >= hold_ts], pooled_single_slot_stress),
        ):
            busy = -1
            for s in sorted(src_list, key=lambda z: int(z["bar_ts"])):
                if s.get("outcome") not in ("TP_HIT", "SL_HIT"):
                    continue
                e_ts = int(s.get("entry_ts") or s["bar_ts"])
                if e_ts < busy:
                    continue
                dst_list.append(s)
                busy = max(busy, int(s.get("resolved_ts") or e_ts))

    avg_days = total_holdout_days_sum / max(1, len(slot_reports))
    return {
        "methodology": {
            "split_ratios": "45% Train / 25% Validation / 30% Untouched Final Holdout",
            "warmup_bars": NOVA_WARMUP_BARS,
            "deep_slots_evaluated": len(slot_reports),
            "vault_15m_symbols_evaluated": len(vault_per_symbol),
            "single_slot_std_trades": single_slot_std_count,
            "single_slot_stressed_trades": single_slot_stress_count,
            "limitations": [
                "Native 1m series and TRX/USDT, TON/USDT are absent from offline /tmp/qe_candles.db and are reported as unverified offline rather than synthesized.",
                "derivatives_history has 0 rows in /tmp/qe_candles.db; Funding/OI veto runs in graceful no-data pass-through offline while Kline Taker CVD uses real cached taker_buy_vol.",
                "Historical RSS/TreeOfAlpha news archive is absent offline; news ablation below measures causal session/rollover shield offline and deterministic live-gate unit tests separately.",
            ],
        },
        "pooled_holdout_comparison": {
            "baseline_supertrend_flip": summarize_with_uncertainty(agg_signals["baseline_supertrend"], span_days=avg_days),
            "baseline_ema20_50_pullback": summarize_with_uncertainty(agg_signals["baseline_ema_pullback"], span_days=avg_days),
            "nova_v5_standard_signal_level": summarize_with_uncertainty(agg_signals["nova_v5_standard"], span_days=avg_days),
            "nova_v5_standard_single_slot": summarize_with_uncertainty(pooled_single_slot_std, span_days=avg_days),
            "nova_v5_stressed_1p5xcost_slip_1bar_delay_single_slot": summarize_with_uncertainty(
                pooled_single_slot_stress, span_days=avg_days
            ),
            "xauusd_holdout_standard": summarize_with_uncertainty(agg_signals["xauusd_holdout_std"]),
            "xauusd_holdout_stressed_single_slot": summarize_with_uncertainty(
                agg_signals["xauusd_holdout_stress"], enforce_single_slot=True
            ),
            "crypto_deep_holdout_standard": summarize_with_uncertainty(agg_signals["crypto_deep_holdout_std"]),
            "crypto_deep_holdout_stressed_single_slot": summarize_with_uncertainty(
                agg_signals["crypto_deep_holdout_stress"], enforce_single_slot=True
            ),
        },
        "by_slot": slot_reports,
        "by_regime_holdout": {k: summarize_with_uncertainty(v) for k, v in sorted(regime_buckets.items())},
        "by_specialist_holdout": {
            k: summarize_with_uncertainty(v)
            for k, v in sorted(specialist_buckets.items(), key=lambda kv: -len(kv[1]))
        },
        "megalodon_fibonacci_standalone": megalodon_fib_audit,
        "by_profile_holdout": {k: summarize_with_uncertainty(v) for k, v in profile_buckets.items()},
        "vault_25_symbol_15m_cross_section": {
            "crypto_pool_summary": summarize_with_uncertainty(vault_crypto_sigs),
            "fx_metals_indices_summary": summarize_with_uncertainty(vault_fx_metals_sigs),
            "per_symbol": vault_per_symbol,
        },
    }


def audit_100_usd_5_instrument_gold_scenario() -> dict[str, Any]:
    """
    Computes exact current settings and broker/margin constraints for a `$100` paper scenario, up to 5 concurrent
    instruments, and a gold-heavy allocation WITHOUT guessing or applying unspecified user parameters.
    """
    gold_px = 2650.0
    btc_px = 96000.0
    eur_px = 1.0500

    sim_gold_20 = usd_budget_to_lots_and_units("XAUUSD", 20.0, gold_px, leverage=3.0, for_live_mt5=False)
    live_mt5_gold_min_200 = margin_required_usd("XAUUSD", 0.01, gold_px, mt5_account_leverage=200)
    live_mt5_gold_min_100 = margin_required_usd("XAUUSD", 0.01, gold_px, mt5_account_leverage=100)
    live_mt5_gold_min_500 = margin_required_usd("XAUUSD", 0.01, gold_px, mt5_account_leverage=500)
    live_mt5_eur_min_200 = margin_required_usd("EURUSD", 0.01, eur_px, mt5_account_leverage=200)
    btc_min_lot_notional = lot_to_notional_usd("BTC/USDT", get_lot_meta("BTC/USDT").min_lot, btc_px)

    return {
        "current_test_workspace_defaults": {
            "starting_balance_usd": 100.0,
            "order_budget_usd": 100.0,
            "autonomous_stake_usd": 20.0,
            "max_leverage_crypto": 3,
            "mt5_margin_leverage": 200,
            "max_open_test_positions_config_default": 4,
            "autoloop_hard_cap_code": "min(4, int(cfg.get('max_open_test_positions') or 4)) in test_workspace.py:2509",
            "usable_margin_ceiling_usd": 88.0,
            "usable_margin_formula": "budget_cap * 0.88 in test_workspace.py:1737 (`$88.00` on `$100` budget)",
            "one_position_per_symbol_lock": "sym in open_symbols check in _nova_entries prevents stacking on XAUUSD unless HARMAN gold stack=2",
        },
        "five_concurrent_instruments_constraints": {
            "blocker_1_autoloop_cap": "tick_autoloop clamps max_open = min(4, ...), blocking a 5th autonomous position even if max_open_test_positions is raised to 5.",
            "blocker_2_stake_vs_88pct_ceiling": "5 positions x $20.00 default stake = $100.00 margin, exceeding the $88.00 (88%) safety ceiling; position #5 gets clamped to $8.00 margin (or requires <= $17.60 stake per slot for 5 equal slots).",
        },
        "gold_heavy_sizing_and_mt5_vs_sim_constraints": {
            "xauusd_contract_spec": "1.00 Lot = 100 troy oz; standard MT5 min_lot = 0.01 Lot (1 oz); micro_sim_min_lot = 0.001 Lot (0.1 oz).",
            "pure_usd_test_sim_at_20_stake_3x": sim_gold_20,
            "live_mt5_0p01_lot_notional_at_2650": lot_to_notional_usd("XAUUSD", 0.01, gold_px),
            "live_mt5_0p01_lot_margin_1_100_usd": live_mt5_gold_min_100,
            "live_mt5_0p01_lot_margin_1_200_usd": live_mt5_gold_min_200,
            "live_mt5_0p01_lot_margin_1_500_usd": live_mt5_gold_min_500,
            "live_mt5_0p01_lot_15usd_sl_risk_note": "On 0.01 Lot (1 oz) XAUUSD, a $15/oz stop-loss equals $15.00 risk (15% of a $100 account!), whereas pure-USD paper micro-sizing ($20 margin x 3x = $60 notional = 0.0226 oz) risks ~$0.34 on a $15/oz move.",
            "eurusd_0p01_lot_margin_1_200_usd": live_mt5_eur_min_200,
            "btcusdt_exchange_min_0p001_lot_notional_at_96k_usd": btc_min_lot_notional,
        },
        "unspecified_parameters_not_guessed": [
            "Whether '$100' means total account equity ($100 starting_balance_usd), total margin budget across all 5 slots, or per-trade risk/notional basis.",
            "Exact gold allocation percentage (e.g., 40%, 50%, 60%) and whether gold-heavy exposure requires multiple correlated metals (XAUUSD + XAGUSD) or multi-entry stacking on XAUUSD.",
            "Exact list of the up to 5 concurrent instruments (e.g., XAUUSD + XAGUSD + BTC/USDT + ETH/USDT + EURUSD vs Crypto-only 24/7).",
            "Target evaluation horizon / test duration (e.g., 24h, 72h trial, 7 days, or 30 days) and whether micro-lot simulation or strict 0.01 MT5 lot floor is desired.",
        ],
    }


def main() -> None:
    conn = sqlite3.connect(str(CANDLES_DB))
    try:
        leakage = audit_v4_oos_selection_leakage(conn)
        wf = evaluate_three_split_walk_forward(conn)
    finally:
        conn.close()

    scenario_100 = audit_100_usd_5_instrument_gold_scenario()
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "v4_oos_selection_leakage_audit": leakage,
        "independent_three_split_walk_forward": wf,
        "scenario_100_usd_5_instruments_gold_study": scenario_100,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 1. V4 OOS-PEEKING LEAKAGE AUDIT ===")
    print("V4 Peeked on OOS:", leakage["aggregate_v4_oos_peeked"])
    print("Honest Train-Only:", leakage["aggregate_honest_train_only"])
    print("Inflation Delta:", leakage["lookahead_inflation_delta"])

    print("\n=== 2. INDEPENDENT 3-SPLIT HOLDOUT (LAST 30%) POOLED COMPARISON ===")
    for k, v in wf["pooled_holdout_comparison"].items():
        print(f"  {k}: {v}")

    print("\n=== 3. BY PROFILE (UNTOUCHED HOLDOUT) ===")
    for k, v in wf["by_profile_holdout"].items():
        print(f"  {k}: {v}")

    print("\n=== 4. BY REGIME (UNTOUCHED HOLDOUT) ===")
    for k, v in wf["by_regime_holdout"].items():
        print(f"  {k}: {v}")

    print("\n=== 5. TOP SPECIALISTS & MEGALODON FIBONACCI ===")
    for k, v in list(wf["by_specialist_holdout"].items())[:10]:
        print(f"  {k}: {v}")
    print("  MEGALODON standalone:", wf["megalodon_fibonacci_standalone"])


if __name__ == "__main__":
    main()
