"""
Engine fixes found by tools/engine_failure_analysis.py (2020-2026, 9 core pairs, after costs).

Each accepted fix drops one engine's candidates in the market condition where that engine kept losing, in BOTH the
discovery years (2024-2025) and the holdout years (2021-2023). HARMAN with these fixes ("HARMAN-FIX") had a higher
PF and a smaller drawdown in 2021-2023, 2024-2025 and 2026, but 1.1 R less net in 2026 (5 % fewer trades), so the
pre-registered rule did not ship it. It runs as a forward challenger instead (app/market/harman_shadow.py).

Features are causal (known at the close of the signal bar), the same definitions as the research:
  trend    dir x sign(close - EMA200) on the pair's last closed 4h bar
  st4h     dir x Supertrend(10, 3) direction on the pair's last closed 4h bar
  btc      dir x sign(close - EMA200) on BTC's last closed 4h bar
  adx      ADX(14) of the engine's timeframe
  volp     ATR/close percentile over the previous 500 bars of the engine's timeframe
  stretch  dir x (close - EMA20) / ATR ;  rsi_ext  dir x (RSI14 - 50)
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

H4 = 14400

FIXES: dict[str, Callable[[dict[str, float]], bool]] = {  # True = drop the candidate
    "F_TREND": lambda f: f.get("trend", 0.0) < 0,
    "F_ST": lambda f: f.get("st4h", 0.0) < 0,
    "F_BTC": lambda f: f.get("btc", 0.0) < 0,
    "F_ADX18": lambda f: f.get("adx", 99.0) < 18.0,
    "F_VOL80": lambda f: f.get("volp", 0.0) >= 0.80,
    "F_STRETCH": lambda f: f.get("stretch", 0.0) > 2.5,
    "F_RSI25": lambda f: f.get("rsi_ext", 0.0) > 25.0,
}
FIX_TR = {
    "F_TREND": "4s EMA200 trendine ters", "F_ST": "Supertrend 4s yönüne ters", "F_BTC": "BTC 4s trendine ters",
    "F_ADX18": "trend yok (ADX < 18)", "F_VOL80": "aşırı oynaklık (en üst %20)", "F_STRETCH": "geç giriş",
    "F_RSI25": "aşırı uç RSI'ı kovalama",
}

# tools/engine_failure_result.json -> accepted_fixes (2026-12-09)
ENGINE_FIXES: dict[str, str] = {
    "RSI2_PB_1D": "F_ADX18",
    "DONCHIAN_1D": "F_BTC",
    "ICHIMOKU_4H": "F_VOL80",
    "SQUEEZE_4H": "F_VOL80",
    "AROON_4H": "F_ST",
    "CHANDELIER_1D": "F_VOL80",
    "HALFTREND_4H": "F_VOL80",
}


def bar_features(x: dict[str, np.ndarray], i: int, d: int) -> dict[str, float]:
    """Engine-timeframe features at signal bar `i` (x = engine_lab.indicators)."""
    atr = float(x["atr"][i]) if np.isfinite(x["atr"][i]) and x["atr"][i] > 0 else 1e-12
    a = x["atr"] / np.maximum(x["c"], 1e-12)
    past = a[max(0, i - 500):i]
    past = past[np.isfinite(past)]
    volp = float(np.mean(past < a[i])) if len(past) >= 50 and np.isfinite(a[i]) else 0.5
    return {
        "adx": round(float(x["adx"][i]), 3),
        "volp": round(volp, 4),
        "stretch": round(d * (float(x["c"][i]) - float(x["ema20"][i])) / atr, 4),
        "rsi_ext": round(d * (float(x["rsi14"][i]) - 50.0), 3),
    }


def context_4h(bars4: Sequence[dict[str, Any]]) -> Optional[dict[str, np.ndarray]]:
    from app.quant import engine_lab as E

    if len(bars4) < 260:
        return None
    x = E.indicators(bars4)
    return {"close_ts": x["t"] + H4, "trend": np.sign(x["c"] - x["ema200"]), "st": x["st"]}


def at(ctx: Optional[dict[str, np.ndarray]], key: str, ts: int) -> float:
    if ctx is None:
        return 0.0
    j = int(np.searchsorted(ctx["close_ts"], ts, side="right")) - 1
    return float(ctx[key][j]) if j >= 210 else 0.0


def add_context(sig: dict[str, Any], pair_4h: Optional[dict[str, np.ndarray]], btc_4h: Optional[dict[str, np.ndarray]]) -> None:
    d = 1 if sig["direction"] == "BUY" else -1
    known = int(sig["entry_ts"])
    f = dict(sig.get("feat") or {})
    f.update({"trend": d * at(pair_4h, "trend", known), "st4h": d * at(pair_4h, "st", known), "btc": d * at(btc_4h, "trend", known)})
    sig["feat"] = f


def dropped_by(engine_id: str, feat: Optional[dict[str, float]]) -> Optional[str]:
    """The fix that removes this candidate from HARMAN-FIX, or None. Unknown features never drop anything."""
    key = ENGINE_FIXES.get(engine_id)
    if not key or not feat:
        return None
    needed = {"F_TREND": "trend", "F_ST": "st4h", "F_BTC": "btc", "F_ADX18": "adx", "F_VOL80": "volp",
              "F_STRETCH": "stretch", "F_RSI25": "rsi_ext"}[key]
    if needed not in feat:
        return None
    return key if FIXES[key](feat) else None
