"""
Fast per-slot 3-way chronological walk-forward harness for NOVA (`tools/nova_omni_eval.py`).

Split: 45% Train -> 25% Validation -> 30% Untouched Final Holdout (post-warmup bars, by signal `bar_ts`).
Every evaluation is causal (`evaluate_nova_series_sync` on closed bars, lookahead = 0). Calibration decisions must be
made on `--splits train,val` output only; `holdout` is printed only when explicitly requested (`--splits holdout`).

Usage:
    python tools/nova_omni_eval.py --out baseline.json --splits train,val,holdout
"""

from __future__ import annotations

import argparse
import inspect
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools"))

from app.config import settings  # noqa: E402
from app.market.instruments import INSTRUMENTS, POOL_80_INSTRUMENTS  # noqa: E402
from app.nova.crypto_sector import TOP_10_CRYPTO_SYMBOLS, build_causal_crypto_sector_timeline  # noqa: E402
from app.nova.engine import NOVA_WARMUP_BARS, TF_SEC_MAP, evaluate_nova_series_sync  # noqa: E402
from nova_independent_eval import (  # noqa: E402
    load_ohlcv_cache_series,
    load_vault_series,
    summarize_with_uncertainty,
)

try:  # optional (available once crypto_microstructure exists)
    from app.nova.crypto_microstructure import build_causal_btc_leader_timeline  # noqa: E402
except Exception:  # pragma: no cover - baseline runs before the module exists
    build_causal_btc_leader_timeline = None  # type: ignore[assignment]

_EVAL_PARAMS = set(inspect.signature(evaluate_nova_series_sync).parameters)
_OVERRIDES: dict[str, dict[str, bool]] = {}

try:
    from app.nova.engine import resolve_microstructure_profile  # noqa: E402
except Exception:  # pragma: no cover
    resolve_microstructure_profile = None  # type: ignore[assignment]

DEEP_SYMBOLS: tuple[str, ...] = (
    "XAUUSD",
    "XAGUSD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "GBPJPY",
    "AUDUSD",
    "USDCAD",
    "EURJPY",
    "NAS100",
    "US30",
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "BNB/USDT",
    "DOGE/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "TRX/USDT",
)
DEEP_TFS: tuple[str, ...] = ("5m", "10m", "15m", "30m", "1h", "4h")
HTF_FOR: dict[str, str] = {"15m": "1h", "30m": "4h", "1h": "4h"}


def _spec(sym: str) -> tuple[str, int]:
    sp = INSTRUMENTS.get(sym) or POOL_80_INSTRUMENTS.get(sym)
    if sp is None:
        return ("CRYPTO" if "/" in sym else "FOREX"), 4
    return sp.asset_class, int(sp.decimals)


def _split_metrics(sigs: list[dict[str, Any]], bars: list[dict[str, Any]], splits: set[str]) -> dict[str, Any]:
    n = len(bars)
    usable = n - NOVA_WARMUP_BARS
    v_i = NOVA_WARMUP_BARS + int(0.45 * usable)
    h_i = NOVA_WARMUP_BARS + int(0.70 * usable)
    t0 = int(bars[NOVA_WARMUP_BARS]["time"])
    v_ts = int(bars[v_i]["time"])
    h_ts = int(bars[h_i]["time"])
    end = int(bars[-1]["time"])
    out: dict[str, Any] = {}
    if "train" in splits:
        out["train"] = summarize_with_uncertainty(
            [s for s in sigs if int(s["bar_ts"]) < v_ts], span_days=max(0.5, (v_ts - t0) / 86400.0)
        )
    if "val" in splits:
        out["val"] = summarize_with_uncertainty(
            [s for s in sigs if v_ts <= int(s["bar_ts"]) < h_ts], span_days=max(0.5, (h_ts - v_ts) / 86400.0)
        )
    if "holdout" in splits:
        out["holdout"] = summarize_with_uncertainty(
            [s for s in sigs if int(s["bar_ts"]) >= h_ts], span_days=max(0.5, (end - h_ts) / 86400.0)
        )
    return out


def _crypto_ctx(
    conn: sqlite3.Connection, tf: str, loader: Any, cache: dict[tuple[str, str], Any]
) -> tuple[Any, Any]:
    key = ("ctx", tf)
    if key in cache:
        return cache[key]
    basket: dict[str, list[dict[str, Any]]] = {}
    for s in TOP_10_CRYPTO_SYMBOLS:
        b = loader(conn, s, tf)
        if len(b) >= 100:
            basket[s] = b
    sec = build_causal_crypto_sector_timeline(basket, TF_SEC_MAP[tf]) if len(basket) >= 2 else None
    btc_tl = None
    if build_causal_btc_leader_timeline is not None and "BTC/USDT" in basket:
        btc_tl = build_causal_btc_leader_timeline(basket["BTC/USDT"], TF_SEC_MAP[tf])
    cache[key] = (sec, btc_tl)
    return cache[key]


def _evaluate(
    bars: list[dict[str, Any]],
    sym: str,
    tf: str,
    htf: Any,
    sec: Any,
    btc_tl: Any,
) -> list[dict[str, Any]]:
    ac, dec = _spec(sym)
    kw: dict[str, Any] = {
        "symbol": sym,
        "asset_class": ac,
        "nova_tf": tf,
        "decimals": dec,
        "htf_closed_bars": htf,
        "crypto_sector_timeline": sec if ac == "CRYPTO" else None,
    }
    if ac == "CRYPTO" and btc_tl is not None and "btc_leader_timeline" in _EVAL_PARAMS:
        kw["btc_leader_timeline"] = btc_tl
    if _OVERRIDES and resolve_microstructure_profile is not None and "omni_overrides" in _EVAL_PARAMS:
        prof = resolve_microstructure_profile(sym, ac)
        if prof in _OVERRIDES:
            kw["omni_overrides"] = _OVERRIDES[prof]
    return evaluate_nova_series_sync(bars, **kw)["signals"]


def run(splits: set[str], symbols: tuple[str, ...], tfs: tuple[str, ...], include_vault: bool) -> dict[str, Any]:
    conn = sqlite3.connect(settings.ephemeral_candles_db_path)
    cache: dict[tuple[str, str], Any] = {}
    report: dict[str, Any] = {"slots": {}, "vault_15m": {}}
    t_start = time.time()
    for sym in symbols:
        for tf in tfs:
            bars = load_ohlcv_cache_series(conn, sym, tf)
            if len(bars) < NOVA_WARMUP_BARS + 200:
                continue
            htf = None
            if tf in HTF_FOR:
                hb = load_ohlcv_cache_series(conn, sym, HTF_FOR[tf])
                htf = hb if len(hb) >= 60 else None
            ac, _ = _spec(sym)
            sec, btc_tl = _crypto_ctx(conn, tf, load_ohlcv_cache_series, cache) if ac == "CRYPTO" else (None, None)
            sigs = _evaluate(bars, sym, tf, htf, sec, btc_tl)
            report["slots"][f"{sym}|{tf}"] = _split_metrics(sigs, bars, splits)

    if include_vault:
        vsyms = [r[0] for r in conn.execute("SELECT DISTINCT symbol FROM vault_candles WHERE timeframe='15m'").fetchall()]
        pool: dict[str, list[dict[str, Any]]] = {"CRYPTO": [], "TRADFI": []}
        pool_bars_ref: dict[str, list[dict[str, Any]]] = {}
        sec_v, btc_v = _crypto_ctx(conn, "15m", load_vault_series, cache)
        for s in sorted(vsyms):
            b = load_vault_series(conn, s, "15m")
            if len(b) < NOVA_WARMUP_BARS + 120:
                continue
            h1 = load_vault_series(conn, s, "1h")
            ac, _ = _spec(s)
            sigs = _evaluate(b, s, "15m", h1 if len(h1) >= 60 else None, sec_v, btc_v)
            report["vault_15m"][s] = _split_metrics(sigs, b, splits)
            grp = "CRYPTO" if ac == "CRYPTO" else "TRADFI"
            usable = len(b) - NOVA_WARMUP_BARS
            h_ts = int(b[NOVA_WARMUP_BARS + int(0.70 * usable)]["time"])
            v_ts = int(b[NOVA_WARMUP_BARS + int(0.45 * usable)]["time"])
            for s_sig in sigs:
                ts = int(s_sig["bar_ts"])
                s_sig["_split"] = "holdout" if ts >= h_ts else ("val" if ts >= v_ts else "train")
            pool[grp].extend(sigs)
            pool_bars_ref[s] = b
        for grp, sigs in pool.items():
            report[f"vault_15m_pool_{grp}"] = {
                sp: summarize_with_uncertainty([x for x in sigs if x.get("_split") == sp]) for sp in sorted(splits)
            }
    conn.close()
    report["elapsed_sec"] = round(time.time() - t_start, 1)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--symbols", default=",".join(DEEP_SYMBOLS))
    ap.add_argument("--tfs", default=",".join(DEEP_TFS))
    ap.add_argument("--no-vault", action="store_true")
    ap.add_argument("--ov", default="", help='JSON: {"CRYPTO_ALT": {"crypto_gate": false}}')
    a = ap.parse_args()
    if a.ov:
        _OVERRIDES.update(json.loads(a.ov))
    splits = {s.strip() for s in a.splits.split(",") if s.strip()}
    rep = run(splits, tuple(a.symbols.split(",")), tuple(a.tfs.split(",")), not a.no_vault)
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done in {rep['elapsed_sec']}s -> {a.out}")


if __name__ == "__main__":
    main()
