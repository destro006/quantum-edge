"""Isolated Personal Client Workspace (`Kişisel Alan / Hap Modu`) service.

Runs 100% independently from the Pro 17-pair AI Brain, Walk-Forward, and PaperBroker:
  - Own persistent config (`personal_workspace_config`) defaulting strictly to XAUUSD, ETH/USDT, BTC/USDT.
  - Multi-instance customizable chart indicators (`EMA`, `SMA`, `Supertrend`, `RSI`, `RSI Bantları`,
    `Bollinger`, `Stoch RSI`, `MACD`, `VWAP`, `ATR`, `Kurumsal SMC`).
  - Editable personal strategy rules (`min_rr`, `sl_atr_mult`, `tp1_rr_mult`, `tp2_rr_mult`, `sensitivity`).
  - Optional on-demand 4-Pillar AI Support Copilot (computed only when enabled by user toggle).
  - Permanent non-deleting historical + live `Buy` / `Sell` markers (`personal_chart_signals`).
  - Hybrid daytime 1-click API order + nighttime Autonomous ("Uyku") loop strictly scoped to enabled pairs.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import time
from typing import Any
import uuid

import numpy as np
import pandas as pd

from app.ai.intelligence import ai_intelligence
from app.brain.candle_vault import candle_vault
from app.brain.cost_model import real_cost_model
from app.brain.storage import BrainStorage
from app.brain.worker_pool import (
    quant_pool,
    worker_run_rolling_walk_forward,
    worker_run_vectorized_replay,
)
from app.database import ring_store
from app.execution.account_autonomy import (
    AccountAutonomyService,
    decrypt_credentials,
    evaluate_signal_for_account,
)
from app.execution import paper_broker as pb_exits
from app.execution.ccxt_adapter import (
    live_order_guard_status,
    live_orders_enabled,
    place_ccxt_order,
    test_ccxt_connection,
)
from app.execution.guardrails import calculate_position_size
from app.execution.leverage import compute_position_telemetry, compute_roe_pct
from app.execution.mt5_adapter import place_mt5_order, test_mt5_connection
from app.market.feed import market_feed
from app.market.indicators import (
    anchored_vwap,
    atr,
    bollinger_bands,
    candles_to_df,
    detect_fair_value_gaps,
    detect_liquidity_sweeps,
    detect_order_blocks,
    detect_session_levels,
    ema,
    macd,
    rsi,
    sma,
)
from app.market.instruments import INSTRUMENTS, InstrumentSpec, get_instrument
from app.models import TickSnapshot
from app.veteran.models import PairStyleProfile

logger = logging.getLogger("quantum_edge.personal")

DEFAULT_PERSONAL_PAIRS = ["XAUUSD", "ETH/USDT", "BTC/USDT"]
ALLOWED_TIMEFRAMES = ("1m", "5m", "15m", "1h", "4h", "1d")
ALLOWED_INDICATOR_TYPES = {
    "EMA",
    "SMA",
    "SUPERTREND",
    "RSI",
    "RSI_BANDS",
    "BOLLINGER",
    "STOCH_RSI",
    "MACD",
    "VWAP",
    "ATR",
    "SMC_OB",
    "SMC_FVG",
    "SMC_LIQ",
}
SENSITIVITY_CHOICES = {"CONSERVATIVE", "BALANCED", "SENSITIVE"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_indicators_config() -> list[dict[str, Any]]:
    """Default multi-instance customizable indicators for `/ozel`."""
    return [
        {"id": "ema-9", "type": "EMA", "enabled": True, "params": {"period": 9}, "color": "#38BDF8"},
        {"id": "ema-21", "type": "EMA", "enabled": True, "params": {"period": 21}, "color": "#D4A84B"},
        {"id": "ema-200", "type": "EMA", "enabled": False, "params": {"period": 200}, "color": "#A78BFA"},
        {"id": "st-1", "type": "SUPERTREND", "enabled": True, "params": {"period": 10, "multiplier": 3.0}, "color": "#00C896"},
        {"id": "rsib-1", "type": "RSI_BANDS", "enabled": True, "params": {"period": 14, "upper": 70, "lower": 30}, "color": "#38BDF8"},
        {"id": "rsi-1", "type": "RSI", "enabled": False, "params": {"period": 14, "upper": 70, "lower": 30}, "color": "#38BDF8"},
        {"id": "bb-1", "type": "BOLLINGER", "enabled": False, "params": {"period": 20, "std": 2.0}, "color": "#60A5FA"},
        {"id": "stoch-1", "type": "STOCH_RSI", "enabled": False, "params": {"rsi_period": 14, "k_period": 3, "d_period": 3}, "color": "#38BDF8"},
        {"id": "macd-1", "type": "MACD", "enabled": False, "params": {"fast": 12, "slow": 26, "signal": 9}, "color": "#00C896"},
        {"id": "vwap-1", "type": "VWAP", "enabled": False, "params": {}, "color": "#F59E0B"},
        {"id": "atr-1", "type": "ATR", "enabled": False, "params": {"period": 14}, "color": "#FB7185"},
        {"id": "smc-ob", "type": "SMC_OB", "enabled": False, "params": {}, "color": "#00C896"},
        {"id": "smc-fvg", "type": "SMC_FVG", "enabled": False, "params": {}, "color": "#D4A84B"},
        {"id": "smc-liq", "type": "SMC_LIQ", "enabled": False, "params": {}, "color": "#F2495C"},
    ]


def default_strategy_params() -> dict[str, Any]:
    """Default personal strategy rules editable in the parameter builder."""
    return {
        "min_rr": 1.65,
        "sl_atr_mult": 1.35,
        "tp1_rr_mult": 1.65,
        "tp2_rr_mult": 2.75,
        "sensitivity": "BALANCED",
        "max_fee_erosion_pct": 15.0,
        "rsi_exhaust_period": 4,
        "rsi_overbought": 78.0,
        "rsi_oversold": 22.0,
    }


def default_personal_config() -> dict[str, Any]:
    return {
        "enabled_pairs": list(DEFAULT_PERSONAL_PAIRS),
        "default_symbol": "XAUUSD",
        "default_timeframe": "5m",
        "autonomous_mode": False,
        "execution_mode": "PAPER",  # "PAPER" | "BROKER_API"
        "risk_pct": 0.5,
        "max_leverage": 3,
        "order_budget_usd": 1000.0,
        "ai_support_enabled": False,
        "ai_filter_in_autonomous": False,
        "show_tp_sl_lines": True,
        "show_past_markers": True,
        "show_supertrend": True,
        "show_rsi_bands": True,
        "show_stoch_rsi": False,
        "indicators_config": default_indicators_config(),
        "strategy_params": default_strategy_params(),
    }


def _clamp_float(val: Any, lo: float, hi: float, fallback: float) -> float:
    try:
        v = float(val)
        if np.isnan(v) or np.isinf(v):
            return fallback
        return max(lo, min(hi, v))
    except (TypeError, ValueError):
        return fallback


def _clamp_int(val: Any, lo: int, hi: int, fallback: int) -> int:
    try:
        return max(lo, min(hi, int(round(float(val)))))
    except (TypeError, ValueError):
        return fallback


def _sanitize_indicator_item(raw: Any, idx: int) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    itype = str(raw.get("type", "")).upper().strip()
    if itype not in ALLOWED_INDICATOR_TYPES:
        return None
    iid = str(raw.get("id") or f"{itype.lower()}-{idx + 1}").strip()[:48]
    color = str(raw.get("color") or "#38BDF8").strip()
    if not color.startswith("#") or len(color) > 9:
        color = "#38BDF8"
    p = raw.get("params") if isinstance(raw.get("params"), dict) else {}

    clean_params: dict[str, Any] = {}
    if itype in ("EMA", "SMA"):
        clean_params["period"] = _clamp_int(p.get("period"), 2, 500, 20)
    elif itype == "SUPERTREND":
        clean_params["period"] = _clamp_int(p.get("period"), 3, 50, 10)
        clean_params["multiplier"] = round(_clamp_float(p.get("multiplier"), 0.5, 8.0, 3.0), 2)
    elif itype in ("RSI", "RSI_BANDS"):
        clean_params["period"] = _clamp_int(p.get("period"), 2, 50, 14)
        upper = _clamp_int(p.get("upper"), 55, 95, 70)
        lower = _clamp_int(p.get("lower"), 5, 45, 30)
        if lower >= upper:
            lower, upper = 30, 70
        clean_params["upper"] = upper
        clean_params["lower"] = lower
    elif itype == "BOLLINGER":
        clean_params["period"] = _clamp_int(p.get("period"), 5, 100, 20)
        clean_params["std"] = round(_clamp_float(p.get("std"), 0.5, 4.5, 2.0), 2)
    elif itype == "STOCH_RSI":
        clean_params["rsi_period"] = _clamp_int(p.get("rsi_period"), 5, 50, 14)
        clean_params["k_period"] = _clamp_int(p.get("k_period"), 1, 20, 3)
        clean_params["d_period"] = _clamp_int(p.get("d_period"), 1, 20, 3)
    elif itype == "MACD":
        fast = _clamp_int(p.get("fast"), 2, 50, 12)
        slow = _clamp_int(p.get("slow"), fast + 2, 100, max(fast + 4, 26))
        sig = _clamp_int(p.get("signal"), 2, 30, 9)
        clean_params["fast"] = fast
        clean_params["slow"] = slow
        clean_params["signal"] = sig
    elif itype == "ATR":
        clean_params["period"] = _clamp_int(p.get("period"), 2, 100, 14)

    return {
        "id": iid,
        "type": itype,
        "enabled": bool(raw.get("enabled", True)),
        "params": clean_params,
        "color": color,
    }


def _sanitize_strategy_params(raw: Any) -> dict[str, Any]:
    base = default_strategy_params()
    if not isinstance(raw, dict):
        return base
    min_rr = round(_clamp_float(raw.get("min_rr"), 1.2, 4.0, base["min_rr"]), 2)
    sl_atr = round(_clamp_float(raw.get("sl_atr_mult"), 0.8, 3.0, base["sl_atr_mult"]), 2)
    tp1_rr = round(_clamp_float(raw.get("tp1_rr_mult"), 1.0, 3.5, base["tp1_rr_mult"]), 2)
    tp2_rr = round(
        _clamp_float(raw.get("tp2_rr_mult"), max(min_rr, tp1_rr + 0.3), 6.0, max(min_rr + 0.5, base["tp2_rr_mult"])),
        2,
    )
    sens = str(raw.get("sensitivity", base["sensitivity"])).upper().strip()
    if sens not in SENSITIVITY_CHOICES:
        sens = "BALANCED"
    rsi_per = _clamp_int(raw.get("rsi_exhaust_period"), 2, 21, base["rsi_exhaust_period"])
    rsi_ob = round(_clamp_float(raw.get("rsi_overbought"), 60.0, 90.0, base["rsi_overbought"]), 1)
    rsi_os = round(_clamp_float(raw.get("rsi_oversold"), 10.0, 40.0, base["rsi_oversold"]), 1)
    if rsi_os >= rsi_ob - 10:
        rsi_os, rsi_ob = 22.0, 78.0
    return {
        "min_rr": min_rr,
        "sl_atr_mult": sl_atr,
        "tp1_rr_mult": tp1_rr,
        "tp2_rr_mult": tp2_rr,
        "sensitivity": sens,
        "max_fee_erosion_pct": round(
            _clamp_float(raw.get("max_fee_erosion_pct"), 5.0, 30.0, base["max_fee_erosion_pct"]), 1
        ),
        "rsi_exhaust_period": rsi_per,
        "rsi_overbought": rsi_ob,
        "rsi_oversold": rsi_os,
    }


def _sync_legacy_flags_from_indicators(cfg: dict[str, Any]) -> None:
    inds = cfg.get("indicators_config") or []
    by_type = {item["type"]: item for item in inds if isinstance(item, dict)}
    if "SUPERTREND" in by_type:
        cfg["show_supertrend"] = any(i["type"] == "SUPERTREND" and i["enabled"] for i in inds)
    if "RSI_BANDS" in by_type:
        cfg["show_rsi_bands"] = any(i["type"] == "RSI_BANDS" and i["enabled"] for i in inds)
    if "STOCH_RSI" in by_type:
        cfg["show_stoch_rsi"] = any(i["type"] == "STOCH_RSI" and i["enabled"] for i in inds)


def _apply_legacy_flag_to_indicators(cfg: dict[str, Any], field: str, itype: str) -> None:
    enabled = bool(cfg.get(field))
    inds = cfg.get("indicators_config") or []
    found = False
    for item in inds:
        if item.get("type") == itype:
            item["enabled"] = enabled
            found = True
    if not found and enabled:
        defaults = {d["type"]: d for d in default_indicators_config()}
        if itype in defaults:
            inds.append(defaults[itype])


def _compute_supertrend(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    df: pd.DataFrame,
    period: int,
    mult: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(closes)
    atr_arr = np.maximum(atr(df, period).to_numpy(dtype=float), closes * 0.0005)
    hl2 = (highs + lows) * 0.5
    upper_basic = hl2 + mult * atr_arr
    lower_basic = hl2 - mult * atr_arr
    final_upper = upper_basic.copy()
    final_lower = lower_basic.copy()
    st_val = np.empty(n, dtype=float)
    trend = np.ones(n, dtype=int)
    for i in range(1, n):
        final_upper[i] = (
            upper_basic[i]
            if (upper_basic[i] < final_upper[i - 1] or closes[i - 1] > final_upper[i - 1])
            else final_upper[i - 1]
        )
        final_lower[i] = (
            lower_basic[i]
            if (lower_basic[i] > final_lower[i - 1] or closes[i - 1] < final_lower[i - 1])
            else final_lower[i - 1]
        )
        if trend[i - 1] == 1:
            if closes[i] < final_lower[i]:
                trend[i] = -1
                st_val[i] = final_upper[i]
            else:
                trend[i] = 1
                st_val[i] = final_lower[i]
        else:
            if closes[i] > final_upper[i]:
                trend[i] = 1
                st_val[i] = final_lower[i]
            else:
                trend[i] = -1
                st_val[i] = final_upper[i]
    st_val[0] = final_lower[0]
    return st_val, trend


def _compute_personal_overlays_sync(
    bars: list[dict[str, Any]],
    decimals: int,
    indicators_config: list[dict[str, Any]] | None = None,
    strategy_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute customizable chart overlays, sub-pane oscillators, SMC zones, and setup geometry."""
    if len(bars) < 20:
        return {
            "supertrend": [],
            "rsi_upper": [],
            "rsi_lower": [],
            "stoch_rsi": [],
            "custom_lines": [],
            "oscillators": {},
            "smc_zones": [],
            "smc_liquidity": None,
            "latest_setup": None,
        }

    inds = indicators_config if indicators_config is not None else default_indicators_config()
    sp = _sanitize_strategy_params(strategy_params)

    df = candles_to_df(bars)
    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    times = df["time"].to_numpy(dtype=int)
    n = len(df)
    tail_start = max(0, n - 260)

    # Supertrend (custom period/multiplier from enabled SUPERTREND item, or default 10/3.0)
    st_item = next((i for i in inds if i["type"] == "SUPERTREND" and i["enabled"]), None)
    st_period = int(st_item["params"].get("period", 10)) if st_item else 10
    st_mult = float(st_item["params"].get("multiplier", 3.0)) if st_item else 3.0
    st_val, trend = _compute_supertrend(highs, lows, closes, df, st_period, st_mult)

    # RSI & RSI Bands
    rsib_item = next((i for i in inds if i["type"] == "RSI_BANDS" and i["enabled"]), None)
    rsi_osc_item = next((i for i in inds if i["type"] == "RSI" and i["enabled"]), None)
    rsi_period = int((rsib_item or rsi_osc_item or {}).get("params", {}).get("period", 14))
    rsi_series = rsi(df["close"], rsi_period).to_numpy(dtype=float)
    e20 = ema(df["close"], 20).to_numpy(dtype=float)
    atr14 = np.maximum(atr(df, 14).to_numpy(dtype=float), closes * 0.0005)
    rsi_up = e20 + atr14 * (1.2 + np.maximum(0.0, rsi_series - 50.0) * 0.03)
    rsi_lo = e20 - atr14 * (1.2 + np.maximum(0.0, 50.0 - rsi_series) * 0.03)

    # Custom Main-Pane Line Overlays: EMA, SMA, VWAP, Bollinger
    custom_lines: list[dict[str, Any]] = []
    for item in inds:
        if not item.get("enabled"):
            continue
        itype = item["type"]
        params = item.get("params") or {}
        color = item.get("color") or "#38BDF8"
        iid = item["id"]
        if itype == "EMA":
            per = int(params.get("period", 20))
            arr = ema(df["close"], per).to_numpy(dtype=float)
            custom_lines.append(
                {
                    "id": iid,
                    "type": "EMA",
                    "label": f"EMA {per}",
                    "color": color,
                    "line_style": "solid",
                    "points": [
                        {"time": int(times[i]), "value": round(float(arr[i]), decimals)}
                        for i in range(tail_start, n)
                    ],
                }
            )
        elif itype == "SMA":
            per = int(params.get("period", 50))
            arr = sma(df["close"], per).to_numpy(dtype=float)
            custom_lines.append(
                {
                    "id": iid,
                    "type": "SMA",
                    "label": f"SMA {per}",
                    "color": color,
                    "line_style": "solid",
                    "points": [
                        {"time": int(times[i]), "value": round(float(arr[i]), decimals)}
                        for i in range(tail_start, n)
                    ],
                }
            )
        elif itype == "VWAP":
            arr = anchored_vwap(df).to_numpy(dtype=float)
            custom_lines.append(
                {
                    "id": iid,
                    "type": "VWAP",
                    "label": "VWAP",
                    "color": color,
                    "line_style": "dashed",
                    "points": [
                        {"time": int(times[i]), "value": round(float(arr[i]), decimals)}
                        for i in range(tail_start, n)
                    ],
                }
            )
        elif itype == "BOLLINGER":
            per = int(params.get("period", 20))
            std_m = float(params.get("std", 2.0))
            bb_u, bb_m, bb_l = bollinger_bands(df["close"], per, std_m)
            u_arr, m_arr, l_arr = bb_u.to_numpy(dtype=float), bb_m.to_numpy(dtype=float), bb_l.to_numpy(dtype=float)
            for suffix, lbl, arr, style in (
                ("up", f"BB Üst ({per})", u_arr, "dashed"),
                ("mid", f"BB Orta ({per})", m_arr, "dotted"),
                ("lo", f"BB Alt ({per})", l_arr, "dashed"),
            ):
                custom_lines.append(
                    {
                        "id": f"{iid}-{suffix}",
                        "type": "BOLLINGER",
                        "label": lbl,
                        "color": color,
                        "line_style": style,
                        "points": [
                            {"time": int(times[i]), "value": round(float(arr[i]), decimals)}
                            for i in range(tail_start, n)
                        ],
                    }
                )

    # Oscillators
    stoch_item = next((i for i in inds if i["type"] == "STOCH_RSI"), None)
    st_r_per = int((stoch_item or {}).get("params", {}).get("rsi_period", 14))
    st_k_per = int((stoch_item or {}).get("params", {}).get("k_period", 3))
    st_d_per = int((stoch_item or {}).get("params", {}).get("d_period", 3))
    r_stoch_src = pd.Series(rsi(df["close"], st_r_per).to_numpy(dtype=float))
    r_min = r_stoch_src.rolling(st_r_per, min_periods=1).min()
    r_max = r_stoch_src.rolling(st_r_per, min_periods=1).max()
    stoch = ((r_stoch_src - r_min) / (r_max - r_min).replace(0.0, np.nan)).fillna(0.5) * 100.0
    k_line = stoch.rolling(st_k_per, min_periods=1).mean().to_numpy(dtype=float)
    d_line = pd.Series(k_line).rolling(st_d_per, min_periods=1).mean().to_numpy(dtype=float)

    macd_item = next((i for i in inds if i["type"] == "MACD" and i["enabled"]), None)
    macd_points: list[dict[str, Any]] = []
    if macd_item:
        mp = macd_item.get("params") or {}
        m_l, s_l, h_l = macd(
            df["close"], int(mp.get("fast", 12)), int(mp.get("slow", 26)), int(mp.get("signal", 9))
        )
        m_a, s_a, h_a = m_l.to_numpy(dtype=float), s_l.to_numpy(dtype=float), h_l.to_numpy(dtype=float)
        macd_points = [
            {
                "time": int(times[i]),
                "macd": round(float(m_a[i]), max(4, decimals)),
                "signal": round(float(s_a[i]), max(4, decimals)),
                "hist": round(float(h_a[i]), max(4, decimals)),
            }
            for i in range(tail_start, n)
        ]

    atr_item = next((i for i in inds if i["type"] == "ATR" and i["enabled"]), None)
    atr_points: list[dict[str, Any]] = []
    if atr_item:
        aper = int((atr_item.get("params") or {}).get("period", 14))
        a_arr = atr(df, aper).to_numpy(dtype=float)
        atr_points = [
            {"time": int(times[i]), "value": round(float(a_arr[i]), max(3, decimals))}
            for i in range(tail_start, n)
        ]

    # Institutional SMC layers (optional per-toggle)
    smc_zones: list[dict[str, Any]] = []
    if any(i["type"] == "SMC_OB" and i["enabled"] for i in inds):
        smc_zones.extend(z.model_dump() for z in detect_order_blocks(df, decimals, max_items=3))
    if any(i["type"] == "SMC_FVG" and i["enabled"] for i in inds):
        smc_zones.extend(z.model_dump() for z in detect_fair_value_gaps(df, decimals, max_items=4))

    smc_liquidity: dict[str, Any] | None = None
    if any(i["type"] == "SMC_LIQ" and i["enabled"] for i in inds):
        sess = detect_session_levels(df)
        sw = detect_liquidity_sweeps(df, sess["asia_high"], sess["asia_low"], decimals)
        smc_liquidity = {"ref_high": sw["ref_high"], "ref_low": sw["ref_low"]}

    # Strategy setup evaluation driven directly by user's customizable Strategy Params
    e9 = ema(df["close"], 9).to_numpy(dtype=float)
    e21 = ema(df["close"], 21).to_numpy(dtype=float)
    rsi_ex = rsi(df["close"], int(sp["rsi_exhaust_period"])).to_numpy(dtype=float)
    c_last = float(closes[-1])
    a_last = float(atr14[-1])

    sens = sp["sensitivity"]
    rsi_ob = float(sp["rsi_overbought"])
    rsi_os = float(sp["rsi_oversold"])
    if sens == "CONSERVATIVE":
        rsi_ob = min(rsi_ob, 72.0)
        rsi_os = max(rsi_os, 28.0)
    elif sens == "SENSITIVE":
        rsi_ob = max(rsi_ob, 82.0)
        rsi_os = min(rsi_os, 18.0)

    dir_last: str | None = None
    bull_cond = trend[-1] == 1 and (e9[-1] >= e21[-1] if sens != "SENSITIVE" else closes[-1] >= e21[-1])
    bear_cond = trend[-1] == -1 and (e9[-1] <= e21[-1] if sens != "SENSITIVE" else closes[-1] <= e21[-1])
    if sens == "CONSERVATIVE" and len(e9) >= 2:
        bull_cond = bull_cond and (e9[-1] > e9[-2])
        bear_cond = bear_cond and (e9[-1] < e9[-2])

    if bull_cond and rsi_ex[-1] <= rsi_ob:
        dir_last = "BUY"
    elif bear_cond and rsi_ex[-1] >= rsi_os:
        dir_last = "SELL"

    latest_setup = None
    if dir_last:
        sl_dist = max(a_last * float(sp["sl_atr_mult"]), c_last * 0.0016)
        tp1_dist = sl_dist * float(sp["tp1_rr_mult"])
        tp2_dist = sl_dist * max(float(sp["min_rr"]), float(sp["tp2_rr_mult"]))
        latest_setup = {
            "direction": dir_last,
            "trigger_time": int(times[-1]),
            "entry_price": round(c_last, decimals),
            "sl_price": round(c_last - sl_dist if dir_last == "BUY" else c_last + sl_dist, decimals),
            "tp1_price": round(c_last + tp1_dist if dir_last == "BUY" else c_last - tp1_dist, decimals),
            "tp2_price": round(c_last + tp2_dist if dir_last == "BUY" else c_last - tp2_dist, decimals),
            "rr_ratio": round(tp2_dist / sl_dist, 2),
        }

    # Support / Resistance references for AI Copilot
    look = min(n, 48)
    support_lvl = round(float(np.min(lows[-look:])), decimals)
    resistance_lvl = round(float(np.max(highs[-look:])), decimals)

    return {
        "supertrend": [
            {
                "time": int(times[i]),
                "value": round(float(st_val[i]), decimals),
                "trend": "UP" if trend[i] == 1 else "DOWN",
            }
            for i in range(tail_start, n)
        ],
        "rsi_upper": [
            {"time": int(times[i]), "value": round(float(rsi_up[i]), decimals)}
            for i in range(tail_start, n)
        ],
        "rsi_lower": [
            {"time": int(times[i]), "value": round(float(rsi_lo[i]), decimals)}
            for i in range(tail_start, n)
        ],
        "stoch_rsi": [
            {"time": int(times[i]), "k": round(float(k_line[i]), 1), "d": round(float(d_line[i]), 1)}
            for i in range(tail_start, n)
        ],
        "custom_lines": custom_lines,
        "oscillators": {
            "rsi": {
                "enabled": bool(rsi_osc_item),
                "period": rsi_period,
                "upper": int((rsi_osc_item or rsib_item or {}).get("params", {}).get("upper", 70)),
                "lower": int((rsi_osc_item or rsib_item or {}).get("params", {}).get("lower", 30)),
                "points": (
                    [{"time": int(times[i]), "value": round(float(rsi_series[i]), 1)} for i in range(tail_start, n)]
                    if rsi_osc_item
                    else []
                ),
            },
            "macd": {
                "enabled": bool(macd_item),
                "fast": int((macd_item or {}).get("params", {}).get("fast", 12)),
                "slow": int((macd_item or {}).get("params", {}).get("slow", 26)),
                "signal": int((macd_item or {}).get("params", {}).get("signal", 9)),
                "points": macd_points,
            },
            "stoch_rsi": {
                "enabled": bool(stoch_item and stoch_item.get("enabled")),
                "rsi_period": st_r_per,
                "k_period": st_k_per,
                "d_period": st_d_per,
                "points": (
                    [
                        {"time": int(times[i]), "k": round(float(k_line[i]), 1), "d": round(float(d_line[i]), 1)}
                        for i in range(tail_start, n)
                    ]
                    if (stoch_item and stoch_item.get("enabled"))
                    else []
                ),
            },
            "atr": {
                "enabled": bool(atr_item),
                "period": int((atr_item or {}).get("params", {}).get("period", 14)),
                "points": atr_points,
            },
        },
        "smc_zones": smc_zones,
        "smc_liquidity": smc_liquidity,
        "latest_rsi": round(float(rsi_series[-1]), 1),
        "latest_trend": "AL" if trend[-1] == 1 and e9[-1] >= e21[-1] else ("SAT" if trend[-1] == -1 and e9[-1] <= e21[-1] else "İZLE"),
        "latest_atr": round(float(a_last), max(3, decimals)),
        "support_level": support_lvl,
        "resistance_level": resistance_lvl,
        "latest_setup": latest_setup,
    }


def _build_personal_ai_insight(
    spec: InstrumentSpec,
    tick: TickSnapshot,
    bars: list[dict[str, Any]],
    overlays: dict[str, Any],
    strategy_params: dict[str, Any],
    ai_sentiment: float = 0.0,
    ai_provider: str = "—",
    news_guard_active: bool = False,
) -> dict[str, Any]:
    """Build honest local 4-Pillar (40/25/20/15) Turkish AI Decision & Level Recommendation when toggled ON."""
    latest_setup = overlays.get("latest_setup")
    latest_rsi = float(overlays.get("latest_rsi", 50.0))
    latest_atr = max(float(overlays.get("latest_atr", 0.0)), tick.price * 0.0012)
    support_lvl = float(overlays.get("support_level", round(tick.price - latest_atr * 1.6, spec.decimals)))
    resistance_lvl = float(overlays.get("resistance_level", round(tick.price + latest_atr * 1.6, spec.decimals)))
    st_list = overlays.get("supertrend") or []
    st_trend = st_list[-1]["trend"] if st_list else "UP"
    dec = spec.decimals

    # Pillar 1: Technical score (40%)
    tech_score = 78.0 if latest_setup else 52.0
    if st_trend == "UP" and latest_setup and latest_setup["direction"] == "BUY":
        tech_score = 84.0
    elif st_trend == "DOWN" and latest_setup and latest_setup["direction"] == "SELL":
        tech_score = 84.0

    # Pillar 2: Momentum / Volume score (25%)
    mom_score = 76.0 if 38.0 <= latest_rsi <= 68.0 else 58.0
    if latest_rsi > float(strategy_params["rsi_overbought"]) or latest_rsi < float(strategy_params["rsi_oversold"]):
        mom_score = 32.0

    # Candidate geometry BEFORE cost evaluation so real_cost_model evaluates against TP1
    sl_dist = max(latest_atr * float(strategy_params["sl_atr_mult"]), tick.price * 0.0016)
    tp2_dist = sl_dist * max(float(strategy_params["min_rr"]), float(strategy_params["tp2_rr_mult"]))
    entry = round(tick.price, dec)
    if latest_setup:
        sl = float(latest_setup["sl_price"])
        tp1 = float(latest_setup["tp1_price"])
        tp2 = float(latest_setup["tp2_price"])
        rr = float(latest_setup["rr_ratio"])
    else:
        is_up = st_trend == "UP"
        sl = round(entry - sl_dist if is_up else entry + sl_dist, dec)
        tp1 = round(
            entry + sl_dist * float(strategy_params["tp1_rr_mult"])
            if is_up
            else max(spec.pip_size * 2.0, entry - sl_dist * float(strategy_params["tp1_rr_mult"])),
            dec,
        )
        tp2 = round(entry + tp2_dist if is_up else max(spec.pip_size, entry - tp2_dist), dec)
        rr = round(tp2_dist / max(sl_dist, 1e-9), 2)

    # Pillar 3: Honest AI News & Macro Sentiment (20%) — strict 50.0 when no real news exists
    has_news_data = bool(ai_provider and ai_provider.strip() not in ("", "—", "-") and abs(ai_sentiment) > 1e-6)
    if not has_news_data or not latest_setup:
        news_score = 50.0
    else:
        dir_sent = float(ai_sentiment) if latest_setup["direction"] == "BUY" else -float(ai_sentiment)
        news_score = round(max(0.0, min(100.0, 50.0 + dir_sent * 50.0)), 1)
    if news_guard_active and spec.asset_class in ("COMMODITIES", "FOREX"):
        news_score = min(news_score, 25.0)
    if tick.status in ("DELAYED", "DISCONNECTED", "STALE"):
        news_score = min(news_score, 35.0)

    # Pillar 4: Real Cost, Crypto Fee/Slippage & Spread Erosion Gate against TP1 (15%)
    utc_hr = datetime.now(timezone.utc).hour
    cost_bd = real_cost_model.evaluate_trade_cost(
        spec=spec,
        entry_price=entry,
        stop_loss=sl,
        tp1_price=tp1,
        utc_hour=utc_hr,
        atr_val=latest_atr,
        live_spread_pips=float(tick.spread_pips),
    )
    max_fee_pct = float(strategy_params["max_fee_erosion_pct"])
    cost_erosion_pct = round(min(99.9, cost_bd.cost_to_tp1_ratio * 100.0), 1)
    spread_ok = (
        float(tick.spread_pips) <= spec.max_spread_pips
        and not cost_bd.veto_fee_erosion
        and cost_erosion_pct <= max_fee_pct
    )
    risk_score = 84.0 if (spread_ok and tick.status == "LIVE") else 18.0

    # Exact 0.40 / 0.25 / 0.20 / 0.15 pillar weights with ZERO artificial confidence floor override
    confidence = int(
        round(
            max(
                0.0,
                min(
                    100.0,
                    tech_score * 0.40 + mom_score * 0.25 + news_score * 0.20 + risk_score * 0.15,
                ),
            )
        )
    )
    bias = "BEKLE"
    veto_reason_tr = ""
    if tick.status in ("DELAYED", "DISCONNECTED", "STALE"):
        veto_reason_tr = "Gecikmeli yedek akış aktif — canlı yürütme güvenlik nedeniyle kilitli."
    elif news_guard_active and spec.asset_class in ("COMMODITIES", "FOREX"):
        veto_reason_tr = "Yüksek Etkili USD Haber Kalkanı aktif (<15dk)."
    elif not spread_ok:
        veto_reason_tr = (
            f"Komisyon/Spread Reddi: Maliyet TP1'in %{cost_erosion_pct:.1f}'ini eritiyor "
            f"(Spread {tick.spread_pips:.1f}p, Sınır %{max_fee_pct:.0f})."
        )
    elif latest_setup:
        bias = "AL" if latest_setup["direction"] == "BUY" else "SAT"
    else:
        veto_reason_tr = "Supertrend ve EMA kesişimi henüz net onay vermedi; bekleme daha güvenli."

    can_execute = bias in ("AL", "SAT") and not veto_reason_tr

    if bias == "AL":
        headline_tr = f"Yükseliş Yapısı Onaylı — Kontrollü AL Fırsatı (%{confidence})"
        explanation_tr = (
            f"Supertrend yükseliş yönünde ve EMA momentumu AL tarafını destekliyor (RSI {latest_rsi:.1f}). "
            f"Yakın destek {support_lvl}, ana direnç {resistance_lvl}. Önerilen stop ile Risk/Ödül 1:{rr:.2f}."
        )
    elif bias == "SAT":
        headline_tr = f"Düşüş Yapısı Onaylı — Kontrollü SAT Fırsatı (%{confidence})"
        explanation_tr = (
            f"Supertrend aşağı yönlü ve kısa ortalama satıcıları doğruluyor (RSI {latest_rsi:.1f}). "
            f"Direnç {resistance_lvl} üzerinde koruma, hedef bölge {support_lvl} civarı (1:{rr:.2f} R:R)."
        )
    else:
        headline_tr = f"Bekleme Modu — Teyit Bekleniyor (%{confidence})"
        explanation_tr = (
            f"{veto_reason_tr} Mevcut aralıkta destek {support_lvl} ve direnç {resistance_lvl} seviyeleri "
            f"izleniyor (RSI {latest_rsi:.1f})."
        )

    return {
        "bias": bias,
        "confidence_pct": confidence,
        "can_execute": can_execute,
        "veto_reason_tr": veto_reason_tr,
        "headline_tr": headline_tr,
        "explanation_tr": explanation_tr,
        "pillars": {
            "technical": round(tech_score, 1),
            "momentum": round(mom_score, 1),
            "news": round(news_score, 1),
            "risk_spread": round(risk_score, 1),
        },
        "support_level": support_lvl,
        "resistance_level": resistance_lvl,
        "recommended_entry": entry,
        "recommended_sl": sl,
        "recommended_tp1": tp1,
        "recommended_tp2": tp2,
        "rr_ratio": rr,
        "cost_erosion_pct": cost_erosion_pct,
    }


class PersonalWorkspaceService:
    """100% isolated personal workspace controller backed by independent DB tables."""

    def __init__(self, storage: BrainStorage | None = None) -> None:
        self._explicit_storage = storage
        self._config_cache: dict[str, Any] | None = None
        self._lock = asyncio.Lock()

    def _storage(self) -> BrainStorage:
        if self._explicit_storage is not None:
            return self._explicit_storage
        from app.brain.meta_learner import brain_service
        return brain_service.storage

    def _normalize_config(self, raw: dict[str, Any]) -> dict[str, Any]:
        base = default_personal_config()
        base.update(raw)
        raw_pairs = base.get("enabled_pairs", [])
        valid_pairs = list(
            dict.fromkeys(s for s in raw_pairs if isinstance(s, str) and s in INSTRUMENTS)
        )
        base["enabled_pairs"] = valid_pairs or list(DEFAULT_PERSONAL_PAIRS)
        if base["default_symbol"] not in base["enabled_pairs"]:
            base["default_symbol"] = base["enabled_pairs"][0]
        if base.get("default_timeframe") not in ALLOWED_TIMEFRAMES:
            base["default_timeframe"] = "5m"
        base["max_leverage"] = max(1, min(5, int(base.get("max_leverage", 3))))
        base["risk_pct"] = max(0.1, min(2.0, float(base.get("risk_pct", 0.5))))
        base["order_budget_usd"] = round(_clamp_float(base.get("order_budget_usd"), 50.0, 1000000.0, 1000.0), 2)
        base["ai_support_enabled"] = bool(base.get("ai_support_enabled", False))
        base["ai_filter_in_autonomous"] = bool(base.get("ai_filter_in_autonomous", False))
        if base.get("execution_mode") not in ("PAPER", "BROKER_API"):
            base["execution_mode"] = "PAPER"

        raw_inds = base.get("indicators_config")
        if isinstance(raw_inds, list) and len(raw_inds) > 0:
            cleaned = []
            for idx, item in enumerate(raw_inds[:24]):
                c = _sanitize_indicator_item(item, idx)
                if c is not None:
                    cleaned.append(c)
            base["indicators_config"] = cleaned or default_indicators_config()
        else:
            base["indicators_config"] = default_indicators_config()

        base["strategy_params"] = _sanitize_strategy_params(base.get("strategy_params"))
        _sync_legacy_flags_from_indicators(base)
        return base

    async def get_config(self) -> dict[str, Any]:
        st = self._storage()
        saved = await st.load_personal_config()
        if not saved:
            cfg = default_personal_config()
            await st.save_personal_config(cfg)
            self._config_cache = cfg
            return dict(cfg)
        clean = self._normalize_config(saved)
        self._config_cache = clean
        return dict(clean)

    async def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = await self.get_config()
        for k, v in patch.items():
            if k in cur:
                cur[k] = v

        # Keep legacy show_* switches and indicators_config synchronized cleanly
        if "indicators_config" not in patch:
            if "show_supertrend" in patch:
                _apply_legacy_flag_to_indicators(cur, "show_supertrend", "SUPERTREND")
            if "show_rsi_bands" in patch:
                _apply_legacy_flag_to_indicators(cur, "show_rsi_bands", "RSI_BANDS")
            if "show_stoch_rsi" in patch:
                _apply_legacy_flag_to_indicators(cur, "show_stoch_rsi", "STOCH_RSI")

        clean = self._normalize_config(cur)
        st = self._storage()
        await st.save_personal_config(clean)
        self._config_cache = clean

        # Synchronize TopBar autonomous_mode switch <-> existing scope="PERSONAL" accounts
        if "autonomous_mode" in patch:
            acct_rows = await st.list_account_profiles(scope="PERSONAL")
            if acct_rows:
                want_auto = bool(clean["autonomous_mode"])
                if not want_auto:
                    for r in acct_rows:
                        if r.get("is_autonomous_enabled"):
                            await st.set_account_autonomy(str(r["account_id"]), False)
                elif not any(bool(r.get("is_autonomous_enabled")) for r in acct_rows):
                    await st.set_account_autonomy(str(acct_rows[0]["account_id"]), True)

        # Preserve exact user-defined watchlist order for PERSONAL CUSTOM accounts without overwriting custom rules
        if "enabled_pairs" in patch:
            acct_rows = await st.list_account_profiles(scope="PERSONAL")
            target_order = list(clean["enabled_pairs"])
            for r in acct_rows:
                if str(r.get("market_scope", "")).upper() != "CUSTOM":
                    continue
                try:
                    cur_syms = json.loads(str(r.get("custom_symbols_json") or "[]"))
                    if not isinstance(cur_syms, list):
                        cur_syms = []
                except Exception:
                    cur_syms = []
                if set(cur_syms) == set(target_order) and cur_syms != target_order:
                    await st.upsert_account_profile(
                        {
                            **r,
                            "custom_symbols": target_order,
                            "custom_symbols_json": json.dumps(target_order),
                        }
                    )
        return dict(clean)

    async def _resolve_personal_broker_status(self) -> dict[str, Any]:
        """Resolve live broker connectivity checking saved scope='PERSONAL' encrypted credentials first."""
        rows = await self._storage().list_account_profiles(scope="PERSONAL")
        crypto_row = next(
            (r for r in rows if str(r.get("exchange", "")).upper() in ("BINANCE_FUTURES", "BYBIT", "OKX", "CCXT")),
            None,
        )
        mt5_row = next(
            (r for r in rows if str(r.get("exchange", "")).upper() == "XM_MT5"),
            None,
        )
        if crypto_row:
            creds = decrypt_credentials(str(crypto_row.get("encrypted_credentials") or ""))
            if creds.get("api_key") and creds.get("api_secret"):
                ccxt_res = await test_ccxt_connection(
                    exchange=str(crypto_row.get("exchange") or "binance").lower(),
                    api_key=str(creds.get("api_key")),
                    api_secret=str(creds.get("api_secret")),
                    sandbox=bool(creds.get("sandbox", False)),
                )
            else:
                ccxt_res = await test_ccxt_connection()
        else:
            ccxt_res = await test_ccxt_connection()

        if mt5_row:
            mcreds = decrypt_credentials(str(mt5_row.get("encrypted_credentials") or ""))
            if mcreds.get("mt5_login") and mcreds.get("mt5_password"):
                mt5_res = await asyncio.to_thread(
                    test_mt5_connection,
                    str(mcreds.get("mt5_login")),
                    str(mcreds.get("mt5_password")),
                    str(mcreds.get("mt5_server") or "XMGlobal-MT5 2"),
                )
            else:
                mt5_res = await asyncio.to_thread(test_mt5_connection)
        else:
            mt5_res = await asyncio.to_thread(test_mt5_connection)

        return {
            "paper": {"connected": True, "label_tr": "Kâğıt / Test Modu ($100,000)"},
            "xm_mt5": mt5_res,
            "ccxt": ccxt_res,
        }

    async def broker_status(self) -> dict[str, Any]:
        return await self._resolve_personal_broker_status()

    async def get_state(self) -> dict[str, Any]:
        st = self._storage()
        cfg = await self.get_config()
        trades = await st.load_personal_trades(limit=80)
        open_trades = [t for t in trades if t.get("status") == "OPEN"]
        closed_trades = [t for t in trades if t.get("status") == "CLOSED"]
        latest_test = await st.load_latest_personal_test_run()

        from app.brain.meta_learner import brain_service

        available_instruments = []
        ticks = {t.symbol: t for t in market_feed.latest_ticks()}
        for sym in cfg["enabled_pairs"]:
            spec = INSTRUMENTS.get(sym)
            if not spec:
                continue
            tk = ticks.get(sym)
            bars = ring_store.get_candles(sym, cfg.get("default_timeframe", "5m")) or ring_store.get_candles(sym, "15m")
            trend_bias = "İZLE"
            latest_rsi = None
            if len(bars) >= 25:
                df_mini = candles_to_df(bars[-40:])
                r14 = float(rsi(df_mini["close"], 14).iloc[-1])
                e9 = float(ema(df_mini["close"], 9).iloc[-1])
                e21 = float(ema(df_mini["close"], 21).iloc[-1])
                latest_rsi = round(r14, 1)
                if e9 > e21 and r14 <= 75.0:
                    trend_bias = "AL"
                elif e9 < e21 and r14 >= 25.0:
                    trend_bias = "SAT"

            available_instruments.append(
                {
                    "symbol": spec.symbol,
                    "display_name": spec.display_name,
                    "asset_class": spec.asset_class,
                    "decimals": spec.decimals,
                    "tv_symbol": spec.tv_symbol,
                    "price": tk.price if tk else None,
                    "daily_change_pct": tk.change_24h_pct if tk else 0.0,
                    "spread_pips": tk.spread_pips if tk else None,
                    "status": tk.status if tk else "DISCONNECTED",
                    "trend_bias": trend_bias,
                    "latest_rsi": latest_rsi,
                    "is_quarantined": bool(brain_service.pruner.is_quarantined(spec.symbol)),
                    "pair_tier": str(brain_service.pruner.tier_for(spec.symbol)),
                }
            )
        all_pairs = [
            {"symbol": s.symbol, "display_name": s.display_name, "asset_class": s.asset_class}
            for s in INSTRUMENTS.values()
        ]
        return {
            "config": cfg,
            "instruments": available_instruments,
            "all_pairs": all_pairs,
            "open_trades": open_trades,
            "closed_trades": closed_trades[:40],
            "latest_test": latest_test,
            "brokers": await self.broker_status(),
            "live_order_guard": live_order_guard_status(),
        }

    async def _ensure_tf_bars(self, symbol: str, timeframe: str) -> list[dict[str, Any]]:
        tf = timeframe if timeframe in ALLOWED_TIMEFRAMES else "5m"
        try:
            bars = await market_feed.ensure_candles(symbol, tf)
            if bars:
                return bars
        except Exception:
            pass
        # Fallback cleanly to nearest available timeframe if e.g. 1m or 1d hasn't accumulated yet
        for fallback_tf in ("5m", "15m", "1h"):
            try:
                bars = await market_feed.ensure_candles(symbol, fallback_tf)
                if bars:
                    return bars
            except Exception:
                continue
        return await market_feed.ensure_candles(symbol, "15m")

    async def get_chart_signals(
        self,
        symbol: str,
        timeframe: str = "5m",
        include_ai: bool | None = None,
    ) -> dict[str, Any]:
        spec = get_instrument(symbol)
        tf = timeframe if timeframe in ALLOWED_TIMEFRAMES else "5m"
        st = self._storage()
        cfg = await self.get_config()

        bars = await self._ensure_tf_bars(spec.symbol, tf)
        tick = await market_feed.get_latest_tick(spec.symbol)
        overlays = await asyncio.to_thread(
            _compute_personal_overlays_sync,
            bars,
            spec.decimals,
            cfg.get("indicators_config"),
            cfg.get("strategy_params"),
        )

        markers = await st.load_personal_chart_signals(spec.symbol, tf, limit=500)
        if not markers and len(bars) >= 60:
            style = "SCALP" if tf in ("1m", "5m") else ("SWING" if tf in ("4h", "1d") else "INTRADAY")
            prof = PairStyleProfile(symbol=spec.symbol, style=style)  # type: ignore[arg-type]
            cost_cfg = asdict(real_cost_model.settings)
            _, tel = await quant_pool.run_cpu(
                worker_run_vectorized_replay,
                bars,
                spec.model_dump(),
                prof.model_dump(),
                style,
                cost_cfg,
            )
            seed_rows: list[dict[str, Any]] = []
            sp = cfg.get("strategy_params") or default_strategy_params()
            tp1_m = float(sp.get("tp1_rr_mult", 1.65))
            tp2_m = float(sp.get("tp2_rr_mult", 2.75))
            for idx_r, tr in enumerate(tel[-40:]):
                e_idx = int(tr.get("entry_idx", 0))
                if 0 <= e_idx < len(bars):
                    b = bars[e_idx]
                    ep = float(b["close"])
                    out = str(tr.get("outcome", "CLOSED"))
                    pr = float(tr.get("pnl_r", 0.0))
                    status_val = "TP2_HIT" if out in ("TP2", "TRAIL") else ("SL_HIT" if out == "SL" else "CLOSED")
                    sl_dist = max(ep * 0.0025, spec.pip_size * 5.0)
                    d = str(tr.get("direction", "BUY"))
                    seed_rows.append(
                        {
                            "id": f"pseed-{spec.symbol}-{tf}-{b['time']}-{idx_r}",
                            "symbol": spec.symbol,
                            "timeframe": tf,
                            "direction": d,
                            "trigger_time": int(b["time"]),
                            "entry_price": round(ep, spec.decimals),
                            "sl_price": round(ep - sl_dist if d == "BUY" else ep + sl_dist, spec.decimals),
                            "tp1_price": round(ep + sl_dist * tp1_m if d == "BUY" else ep - sl_dist * tp1_m, spec.decimals),
                            "tp2_price": round(ep + sl_dist * tp2_m if d == "BUY" else ep - sl_dist * tp2_m, spec.decimals),
                            "status": status_val,
                            "outcome_r": round(pr, 2),
                            "source": "SEED",
                            "created_at": _now_iso(),
                        }
                    )
            if seed_rows:
                await st.upsert_personal_chart_signals(seed_rows)
                markers = await st.load_personal_chart_signals(spec.symbol, tf, limit=500)

        # Evaluate newest setup -> persist permanently if triggered (never erase old ones)
        latest_setup = overlays.get("latest_setup")
        if latest_setup:
            t_ts = int(latest_setup["trigger_time"])
            d_val = str(latest_setup["direction"])
            already = any(int(m["trigger_time"]) == t_ts and str(m["direction"]) == d_val for m in markers)
            if not already:
                new_sig = {
                    "id": f"psig-{uuid.uuid4().hex[:12]}",
                    "symbol": spec.symbol,
                    "timeframe": tf,
                    "direction": d_val,
                    "trigger_time": t_ts,
                    "entry_price": latest_setup["entry_price"],
                    "sl_price": latest_setup["sl_price"],
                    "tp1_price": latest_setup["tp1_price"],
                    "tp2_price": latest_setup["tp2_price"],
                    "status": "ACTIVE",
                    "outcome_r": 0.0,
                    "source": "LIVE",
                    "created_at": _now_iso(),
                }
                await st.upsert_personal_chart_signals([new_sig])
                markers.append(new_sig)

        # Resolve ACTIVE markers cleanly in place (NEVER delete resolved rows)
        if tick and tick.price > 0:
            for m in markers:
                if m.get("status") != "ACTIVE":
                    continue
                d = str(m["direction"])
                ep = float(m["entry_price"])
                sl = float(m["sl_price"])
                tp2 = float(m["tp2_price"])
                risk = max(abs(ep - sl), 1e-9)
                if (d == "BUY" and tick.price >= tp2) or (d == "SELL" and tick.price <= tp2):
                    m["status"] = "TP2_HIT"
                    m["outcome_r"] = round(abs(tp2 - ep) / risk, 2)
                    await st.update_personal_signal_outcome(str(m["id"]), m["status"], m["outcome_r"])
                elif (d == "BUY" and tick.price <= sl) or (d == "SELL" and tick.price >= sl):
                    m["status"] = "SL_HIT"
                    m["outcome_r"] = -1.0
                    await st.update_personal_signal_outcome(str(m["id"]), m["status"], -1.0)

        resolved = [m for m in markers if m.get("status") in ("TP2_HIT", "TP1_HIT", "SL_HIT", "CLOSED")]
        wins = [m for m in resolved if float(m.get("outcome_r", 0.0)) > 0]
        active_sig = next((m for m in reversed(markers) if m.get("status") == "ACTIVE"), None) or (markers[-1] if markers else None)

        want_ai = cfg.get("ai_support_enabled", False) if include_ai is None else bool(include_ai)
        ai_insight = None
        if want_ai:
            ai_sent, _, ai_provider, news_guard_active = await ai_intelligence.get_asset_sentiment(spec.symbol)
            ai_insight = _build_personal_ai_insight(
                spec=spec,
                tick=tick,
                bars=bars,
                overlays=overlays,
                strategy_params=cfg.get("strategy_params") or default_strategy_params(),
                ai_sentiment=ai_sent,
                ai_provider=ai_provider,
                news_guard_active=news_guard_active,
            )

        from app.brain.meta_learner import brain_service

        return {
            "symbol": spec.symbol,
            "display_name": spec.display_name,
            "timeframe": tf,
            "decimals": spec.decimals,
            "is_quarantined": bool(brain_service.pruner.is_quarantined(spec.symbol)),
            "pair_tier": str(brain_service.pruner.tier_for(spec.symbol)),
            "tick": tick.model_dump(),
            "candles": bars[-260:],
            "overlays": overlays,
            "markers": markers,
            "active_signal": active_sig,
            "ai_insight": ai_insight,
            "hit_stats": {
                "total_signals": len(markers),
                "resolved": len(resolved),
                "wins": len(wins),
                "win_rate_pct": round(len(wins) / len(resolved) * 100.0, 1) if resolved else 0.0,
            },
        }

    async def place_order(
        self,
        symbol: str,
        direction: str,
        timeframe: str = "5m",
        stop_loss: float | None = None,
        tp1: float | None = None,
        tp2: float | None = None,
        is_auto: bool = False,
        quantity_override: float | None = None,
        leverage_override: float | None = None,
        broker_override: str | None = None,
        entry_price_override: float | None = None,
        budget_usd: float | None = None,
        risk_pct_override: float | None = None,
        account_id: str | None = None,
    ) -> dict[str, Any]:
        cfg = await self.get_config()
        spec = get_instrument(symbol)
        d = direction.upper()
        if d not in ("BUY", "SELL"):
            raise ValueError("Direction must be BUY or SELL")
        if is_auto and broker_override is None and spec.symbol not in cfg["enabled_pairs"]:
            raise ValueError(f"{spec.symbol} is not in enabled personal pairs")

        tick = await market_feed.get_latest_tick(spec.symbol)
        entry_px = round(
            float(entry_price_override) if (entry_price_override and entry_price_override > 0) else tick.price,
            spec.decimals,
        )

        sp = cfg.get("strategy_params") or default_strategy_params()
        if stop_loss is None or tp1 is None or tp2 is None:
            chart_data = await self.get_chart_signals(spec.symbol, timeframe)
            active_sig = chart_data.get("active_signal") or {}
            sl_dist = abs(entry_px - float(active_sig["sl_price"])) if active_sig.get("sl_price") else max(entry_px * 0.0028, spec.pip_size * 8.0)
            sl_dist = max(sl_dist, entry_px * 0.0015)
            tp1_m = float(sp.get("tp1_rr_mult", 1.65))
            tp2_m = max(float(sp.get("min_rr", 1.65)), float(sp.get("tp2_rr_mult", 2.75)))
            stop_loss = stop_loss if stop_loss is not None else round(entry_px - sl_dist if d == "BUY" else entry_px + sl_dist, spec.decimals)
            tp1 = tp1 if tp1 is not None else round(entry_px + sl_dist * tp1_m if d == "BUY" else max(spec.pip_size * 2.0, entry_px - sl_dist * tp1_m), spec.decimals)
            tp2 = tp2 if tp2 is not None else round(entry_px + sl_dist * tp2_m if d == "BUY" else max(spec.pip_size, entry_px - sl_dist * tp2_m), spec.decimals)

        # Enforce strict directional geometry around entry_px (prevents instant SHORT stop-out on BUY levels)
        sl_val = float(stop_loss)
        tp1_val = float(tp1)
        tp2_val = float(tp2)
        sl_dist_g = max(abs(entry_px - sl_val), entry_px * 0.0015, spec.pip_size * 4.0)
        tp1_dist_g = max(abs(tp1_val - entry_px), sl_dist_g * float(sp.get("tp1_rr_mult", 1.65)))
        tp2_dist_g = max(abs(tp2_val - entry_px), tp1_dist_g + spec.pip_size * 2.0, sl_dist_g * float(sp.get("min_rr", 1.65)))
        if d == "BUY":
            if sl_val >= entry_px or tp1_val <= entry_px or tp2_val <= tp1_val:
                stop_loss = round(max(spec.pip_size, entry_px - sl_dist_g), spec.decimals)
                tp1 = round(entry_px + tp1_dist_g, spec.decimals)
                tp2 = round(entry_px + tp2_dist_g, spec.decimals)
        else:
            if sl_val <= entry_px or tp1_val >= entry_px or tp2_val >= tp1_val:
                stop_loss = round(entry_px + sl_dist_g, spec.decimals)
                tp1 = round(max(spec.pip_size * 2.0, entry_px - tp1_dist_g), spec.decimals)
                tp2 = round(max(spec.pip_size, entry_px - tp2_dist_g), spec.decimals)

        eff_lev = (
            max(1, min(20, int(round(leverage_override))))
            if leverage_override is not None
            else max(1, min(5, int(cfg.get("max_leverage", 3))))
        )
        risk_pct = (
            max(0.1, min(5.0, float(risk_pct_override)))
            if risk_pct_override is not None
            else max(0.1, min(2.0, float(cfg.get("risk_pct", 0.5))))
        )
        equity_basis = (
            max(50.0, float(budget_usd))
            if (budget_usd is not None and budget_usd > 0)
            else max(50.0, float(cfg.get("order_budget_usd", 1000.0)))
        )
        qty = (
            float(quantity_override)
            if quantity_override is not None and quantity_override > 0
            else calculate_position_size(spec.symbol, equity_basis, risk_pct, entry_px, float(stop_loss))
        )
        tel = compute_position_telemetry(
            spec=spec,
            direction=d,
            entry_price=entry_px,
            stop_loss=float(stop_loss),
            tp2=float(tp2),
            qty=qty,
            pnl=0.0,
            max_leverage=eff_lev,
            requested_leverage=eff_lev,
            enforce_safe_buffer=True,
        )

        exec_mode = str(cfg.get("execution_mode", "PAPER"))
        broker_label = broker_override or "PAPER"
        enc_creds: str | None = None
        if broker_override is None and exec_mode == "BROKER_API":
            if not live_orders_enabled():
                # Hard safety lock closed -> track cleanly in Paper/Sim mode (no broker network calls)
                broker_label = "PAPER (Simülasyon Koruması)"
            else:
                bstat = await self._resolve_personal_broker_status()
                if spec.asset_class == "CRYPTO":
                    ccxt_res = bstat["ccxt"]
                    broker_label = f"{str(ccxt_res.get('exchange', 'BINANCE')).upper()}_API" if ccxt_res.get("connected") else "PAPER (API Bekliyor)"
                else:
                    mt5_res = bstat["xm_mt5"]
                    broker_label = "XM_MT5" if mt5_res.get("connected") else "PAPER (MT5 Bekliyor)"
                if not broker_label.startswith("PAPER"):
                    enc_creds = await self._personal_creds_for_broker(broker_label)
        elif broker_override is not None and not str(broker_override).upper().startswith("PAPER"):
            if account_id:
                try:
                    prof = await self._storage().get_account_profile(account_id)
                    enc_creds = str((prof or {}).get("encrypted_credentials") or "") or None
                except Exception:
                    enc_creds = None
            if enc_creds is None:
                enc_creds = await self._personal_creds_for_broker(str(broker_override))

        live_route: dict[str, Any] | None = None
        if live_orders_enabled() and not str(broker_label).upper().startswith("PAPER"):
            live_route = await self._route_live_entry(
                broker_label, spec, d, qty, float(stop_loss), float(tp2), float(tel.leverage), enc_creds
            )
            if not live_route.get("ok"):
                raise ValueError(f"Canlı broker emri reddedildi: {live_route.get('reason') or 'bilinmeyen hata'}")

        stop_r = round(float(stop_loss), spec.decimals)
        trade = {
            "id": f"pt-{uuid.uuid4().hex[:12]}",
            "symbol": spec.symbol,
            "direction": d,
            "broker": broker_label,
            "execution_mode": exec_mode,
            "quantity": qty,
            "entry_price": entry_px,
            "current_price": tick.price,
            "stop_loss": stop_r,
            "tp1": round(float(tp1), spec.decimals),
            "tp2": round(float(tp2), spec.decimals),
            "leverage": float(tel.leverage),
            "margin_used": float(tel.margin_used),
            "unrealized_pnl": 0.0,
            "realized_pnl": 0.0,
            "roe_pct": 0.0,
            "status": "OPEN",
            "close_reason": None,
            "opened_at": _now_iso(),
            "closed_at": None,
            "initial_quantity": qty,
            "initial_stop_loss": stop_r,
            "tp1_hit": False,
            "breakeven_armed": False,
            "best_price": entry_px,
        }
        await self._storage().insert_personal_trade(trade)
        if live_route is not None:
            trade["live_order"] = {k: live_route.get(k) for k in ("ok", "order_id", "sl_order_id", "tp_order_id", "ticket")}
        return trade

    async def _personal_creds_for_broker(self, broker_label: str) -> str | None:
        """Encrypted creds of the saved scope='PERSONAL' account matching a broker label (MT5 vs crypto)."""
        try:
            rows = await self._storage().list_account_profiles(scope="PERSONAL")
        except Exception:
            return None
        b = str(broker_label or "").upper()
        if "MT5" in b:
            row = next((r for r in rows if str(r.get("exchange", "")).upper() == "XM_MT5"), None)
        else:
            want = b.replace("_API", "")
            row = next((r for r in rows if str(r.get("exchange", "")).upper() == want), None) or next(
                (r for r in rows if str(r.get("exchange", "")).upper() in ("BINANCE_FUTURES", "BYBIT", "OKX", "CCXT")),
                None,
            )
        return str((row or {}).get("encrypted_credentials") or "") or None

    async def _route_live_entry(
        self,
        broker_label: str,
        spec: InstrumentSpec,
        direction: str,
        qty: float,
        stop_loss: float,
        take_profit: float,
        leverage: float,
        enc_creds: str | None,
    ) -> dict[str, Any]:
        """Guarded live entry routing (adapters hard-refuse while ALLOW_LIVE_BROKER_ORDERS is False)."""
        b = str(broker_label or "").upper()
        if "MT5" in b:
            return await asyncio.to_thread(
                place_mt5_order, spec.symbol, direction, qty, stop_loss, take_profit, enc_creds
            )
        exchange = b.replace("_API", "").lower() or None
        return await place_ccxt_order(
            spec.symbol,
            direction,
            qty,
            stop_loss=stop_loss,
            take_profit=take_profit,
            leverage=leverage,
            encrypted_credentials=enc_creds,
            exchange=exchange,
        )

    async def close_order(self, trade_id: str, reason: str = "MANUAL_CLOSE") -> dict[str, Any] | None:
        st = self._storage()
        trades = await st.load_personal_trades(status="OPEN", limit=80)
        target = next((t for t in trades if t["id"] == trade_id), None)
        if not target:
            return None
        target["status"] = "CLOSED"
        # Total realized = banked TP1 partial + remaining runner PnL
        target["realized_pnl"] = round(float(target.get("realized_pnl") or 0.0) + float(target["unrealized_pnl"]), 2)
        target["unrealized_pnl"] = 0.0
        target["close_reason"] = reason
        target["closed_at"] = _now_iso()
        await st.update_personal_trade(target)
        if live_orders_enabled() and not str(target.get("broker", "PAPER")).upper().startswith("PAPER"):
            enc = await self._personal_creds_for_broker(str(target.get("broker")))
            await pb_exits.route_live_close(
                str(target.get("broker")), str(target["symbol"]), str(target["direction"]), float(target["quantity"]), enc
            )
        return target

    @staticmethod
    def _compute_pnl(symbol: str, direction: str, qty: float, entry: float, price: float) -> float:
        spec = get_instrument(symbol)
        diff = (price - entry) if direction == "BUY" else (entry - price)
        if spec.asset_class == "CRYPTO":
            return round(diff * qty, 2)
        if spec.symbol.endswith("JPY"):
            return round((diff / max(price, 1.0)) * spec.contract_size * qty, 2)
        return round(diff * spec.contract_size * qty, 2)

    async def _advance_personal_exits(self, pos: dict[str, Any], px: float) -> tuple[float, float] | None:
        """Mutate one OPEN /ozel trade in place for this tick (parity with PaperBroker.mark_to_market).

        TP1 touch -> bank 35% of initial qty, stop -> entry ± 0.25R; post-TP1 runner trails best_price
        with a monotonic 2.2×ATR Chandelier stop until TP2 / stop. Returns (partial_pnl, close_qty) on TP1.
        """
        sym = str(pos["symbol"])
        spec = get_instrument(sym)
        d = str(pos["direction"])
        is_buy = d == "BUY"
        entry = float(pos["entry_price"])
        qty = float(pos["quantity"])
        qty0 = float(pos.get("initial_quantity") or 0.0) or qty
        stop = float(pos["stop_loss"])
        init_sl = float(pos.get("initial_stop_loss") or 0.0) or stop
        best = float(pos.get("best_price") or 0.0) or entry
        tp1_hit = bool(pos.get("tp1_hit"))
        be_armed = bool(pos.get("breakeven_armed"))
        realized = float(pos.get("realized_pnl") or 0.0)
        margin = float(pos.get("margin_used", 0.0) or 0.0)
        tp1_event: tuple[float, float] | None = None

        hit_sl_pre = (is_buy and px <= stop) or (not is_buy and px >= stop)
        if not tp1_hit and not hit_sl_pre and pb_exits.tp1_touched(d, px, float(pos.get("tp1") or 0.0)):
            close_qty = min(round(qty0 * pb_exits.TP1_PARTIAL_FRACTION, 8), qty)
            partial_pnl = self._compute_pnl(sym, d, close_qty, entry, px)
            qty = max(0.0, round(qty - close_qty, 8))
            realized = round(realized + partial_pnl, 2)
            be_px = pb_exits.breakeven_lock_price(d, entry, init_sl, spec.decimals)
            stop = round(pb_exits.ratchet_stop(d, stop, be_px), spec.decimals)
            tp1_hit = True
            be_armed = True
            best = pb_exits.update_best_price(d, best, px)
            tp1_event = (partial_pnl, close_qty)

        runner_pnl = self._compute_pnl(sym, d, qty, entry, px)
        hit_sl = (is_buy and px <= stop) or (not is_buy and px >= stop)
        hit_tp2 = (is_buy and px >= float(pos["tp2"])) or (not is_buy and px <= float(pos["tp2"]))
        pos["current_price"] = px
        if hit_sl or hit_tp2 or qty <= 1e-12:
            total = round(realized + runner_pnl, 2)
            pos["status"] = "CLOSED"
            pos["realized_pnl"] = total
            pos["unrealized_pnl"] = 0.0
            pos["roe_pct"] = compute_roe_pct(total, margin)
            if hit_sl:
                pos["close_reason"] = "TRAILING_STOP" if tp1_hit else "STOP_LOSS"
            else:
                pos["close_reason"] = "TAKE_PROFIT_2" if hit_tp2 else "TAKE_PROFIT_1"
            pos["closed_at"] = _now_iso()
        else:
            if tp1_hit:
                best = pb_exits.update_best_price(d, best, px)
                stop = pb_exits.chandelier_stop(d, stop, best, pb_exits.resolve_live_atr(sym), spec.decimals)
            pos["unrealized_pnl"] = runner_pnl
            pos["realized_pnl"] = realized
            pos["roe_pct"] = compute_roe_pct(runner_pnl, margin)
        pos.update(
            {
                "quantity": qty,
                "initial_quantity": qty0,
                "stop_loss": stop,
                "initial_stop_loss": init_sl,
                "best_price": best,
                "tp1_hit": tp1_hit,
                "breakeven_armed": be_armed,
            }
        )
        return tp1_event

    async def _on_personal_tp1_partial(self, pos: dict[str, Any], px: float, partial_pnl: float, close_qty: float) -> None:
        """Guarded live partial close (no-op while locked) + Turkish TP1_PARTIAL WhatsApp push (if enabled)."""
        broker = str(pos.get("broker") or "PAPER")
        try:
            if live_orders_enabled() and not broker.upper().startswith("PAPER"):
                enc = await self._personal_creds_for_broker(broker)
                await pb_exits.route_live_close(broker, str(pos["symbol"]), str(pos["direction"]), close_qty, enc)
        except Exception:
            logger.debug("Personal live TP1 partial close failed", exc_info=True)
        try:
            from app.alerts.formatter import format_whatsapp_tp1_partial

            msg = format_whatsapp_tp1_partial(
                symbol=str(pos["symbol"]),
                direction=str(pos["direction"]),
                current_price=px,
                new_stop=float(pos["stop_loss"]),
                partial_pnl=partial_pnl,
                partial_pct=pb_exits.TP1_PARTIAL_FRACTION * 100.0,
                workspace="PERSONAL",
            )
            pb_exits.schedule_lifecycle_whatsapp(str(pos["symbol"]), msg, event_id=f"tp1-{pos['id']}")
        except Exception:
            logger.debug("Personal TP1 lifecycle message failed", exc_info=True)

    async def tick_autoloop(self) -> None:
        st = self._storage()
        cfg = await self.get_config()
        open_trades = await st.load_personal_trades(status="OPEN", limit=40)
        ticks = {t.symbol: t.price for t in market_feed.latest_ticks() if t.status in ("LIVE", "DELAYED")}
        for pos in open_trades:
            px = ticks.get(pos["symbol"])
            if px is None:
                continue
            tp1_event = await self._advance_personal_exits(pos, float(px))
            await st.update_personal_trade(pos)
            if tp1_event is not None:
                await self._on_personal_tp1_partial(pos, float(px), tp1_event[0], tp1_event[1])

        # Master gate: TopBar Manuel/Otonom switch strictly governs all /ozel autonomous entries
        if not cfg.get("autonomous_mode"):
            return

        from app.brain.meta_learner import brain_service

        acct_svc = AccountAutonomyService(storage=st)
        ai_filter = bool(cfg.get("ai_filter_in_autonomous", False))
        personal_accts = await acct_svc.list_accounts(scope="PERSONAL", ensure_default=False)
        enabled_personal = [a for a in personal_accts if a.get("is_autonomous_enabled")]
        if not enabled_personal:
            # Synthesize a guarded default PERSONAL policy from cfg (enforces budget, limits & quarantine)
            enabled_personal = [
                {
                    "account_id": "personal-default",
                    "scope": "PERSONAL",
                    "exchange": "PAPER",
                    "is_autonomous_enabled": True,
                    "intensity_preset": "ACTIVE",
                    "allowed_styles": ["SCALP", "INTRADAY", "SWING"],
                    "market_scope": "CUSTOM",
                    "custom_symbols": list(cfg["enabled_pairs"]),
                    "focus_pairs_only": False,
                    "budget_mode": "FIXED_USD",
                    "budget_value": float(cfg.get("order_budget_usd", 1000.0)),
                    "wallet_balance_usd": max(10000.0, float(cfg.get("order_budget_usd", 1000.0))),
                    "risk_mode": "RISK_PCT",
                    "risk_value": float(cfg.get("risk_pct", 0.5)),
                    "max_leverage": float(cfg.get("max_leverage", 3)),
                    "position_limit_mode": "GLOBAL",
                    "position_limit_count": 3,
                    "daily_loss_limit_pct": 5.0,
                    "block_same_direction_duplicate": True,
                    "block_quarantined_pairs": True,
                    "news_shield_enabled": True,
                }
            ]

        now_ts = time.time()
        still_open = [p for p in open_trades if p.get("status") == "OPEN"]
        tf_cur = cfg.get("default_timeframe", "5m")
        tf_sec = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}.get(tf_cur, 300)
        style = "SCALP" if tf_cur in ("1m", "5m") else ("SWING" if tf_cur in ("4h", "1d") else "INTRADAY")

        for acct in enabled_personal:
            acct_id = str(acct["account_id"])
            target_syms = (
                acct.get("custom_symbols")
                if acct.get("market_scope") == "CUSTOM" and acct.get("custom_symbols")
                else cfg["enabled_pairs"]
            )
            for sym in target_syms:
                try:
                    feed_ok, _ = market_feed.can_autonomous_execute(sym)
                    if not feed_ok:
                        continue
                    sig_data = await self.get_chart_signals(sym, tf_cur, include_ai=ai_filter)
                    act = sig_data.get("active_signal")
                    if not (
                        act
                        and act.get("status") == "ACTIVE"
                        and str(act.get("source", "")).upper() != "SEED"
                        and act.get("direction") in ("BUY", "SELL")
                    ):
                        continue

                    # Strict Freshness Gate: trigger_time within 2 bars & live price within 0.35 * ATR of entry
                    candles = sig_data.get("candles") or []
                    tick_dict = sig_data.get("tick") or {}
                    ref_ts = max(int(candles[-1]["time"]) if candles else 0, int(tick_dict.get("timestamp") or 0))
                    trig_ts = int(act.get("trigger_time") or 0)
                    if trig_ts <= 0 or (ref_ts > 0 and (ref_ts - trig_ts) > 2 * tf_sec):
                        continue

                    live_px = float(tick_dict.get("price") or 0.0)
                    ep = float(act["entry_price"])
                    sl = float(act["sl_price"])
                    atr_val = float((sig_data.get("overlays") or {}).get("latest_atr") or 0.0) or max(abs(ep - sl), 1e-9)
                    if live_px <= 0 or abs(live_px - ep) > 0.35 * atr_val:
                        continue

                    if ai_filter:
                        ai_inf = sig_data.get("ai_insight") or {}
                        if not ai_inf.get("can_execute"):
                            continue

                    _, _, _, news_guard_active = await ai_intelligence.get_asset_sentiment(sym)
                    tp2 = float(act["tp2_price"])
                    rr = abs(tp2 - ep) / max(abs(ep - sl), 1e-9)
                    acct_eval = {**acct, "block_quarantined_pairs": True}
                    dec = evaluate_signal_for_account(
                        account=acct_eval,
                        symbol=sym,
                        style=style,
                        direction=str(act["direction"]),
                        confidence=85,
                        rr_ratio=rr,
                        entry_price=ep,
                        stop_loss=sl,
                        tp2=tp2,
                        open_positions=still_open,
                        daily_pnl_usd=sum(float(p.get("unrealized_pnl", 0.0)) for p in still_open),
                        now_ts=now_ts,
                        last_entry_ts=acct_svc.get_last_entry_ts(acct_id, sym),
                        is_quarantined=brain_service.pruner.is_quarantined(sym),
                        is_focus=brain_service.pruner.is_focus(sym),
                        news_guard_active=news_guard_active,
                    )
                    if dec.allowed and dec.quantity > 0:
                        tr = await self.place_order(
                            symbol=sym,
                            direction=str(act["direction"]),
                            timeframe=tf_cur,
                            stop_loss=sl,
                            tp1=float(act["tp1_price"]),
                            tp2=tp2,
                            is_auto=True,
                            quantity_override=dec.quantity,
                            leverage_override=dec.effective_leverage,
                            broker_override=str(acct.get("exchange", "PAPER")),
                            budget_usd=dec.allocated_budget_usd,
                            account_id=acct_id,
                        )
                        acct_svc.mark_entry_ts(acct_id, sym, now_ts)
                        still_open.append(tr)
                except Exception:
                    logger.exception("Personal tick_autoloop evaluation failed for %s", sym)

    async def run_scoped_test(self, timeframe: str = "15m") -> dict[str, Any]:
        """Run isolated Walk-Forward test strictly ONLY across the user's enabled personal pairs."""
        async with self._lock:
            cfg = await self.get_config()
            tf = timeframe if timeframe in ALLOWED_TIMEFRAMES else "15m"
            sp = cfg.get("strategy_params") or default_strategy_params()
            target_pairs = [s for s in cfg["enabled_pairs"] if s in INSTRUMENTS]
            cost_cfg = asdict(real_cost_model.settings)
            cost_cfg["max_fee_erosion_pct"] = float(sp.get("max_fee_erosion_pct", 15.0))
            pair_results: list[dict[str, Any]] = []
            test_markers: dict[str, list[dict[str, Any]]] = {}

            sl_mult = max(0.80, min(1.75, float(sp.get("sl_atr_mult", 1.35))))
            tp_ext = max(1.0, min(1.85, float(sp.get("tp2_rr_mult", 2.75)) / 2.1))

            for sym in target_pairs:
                spec = get_instrument(sym)
                style = "SCALP" if tf in ("1m", "5m") else ("SWING" if tf in ("4h", "1d") else "INTRADAY")
                prof = PairStyleProfile(
                    symbol=sym,
                    style=style,  # type: ignore[arg-type]
                    sl_atr_mult=sl_mult,
                    tp_ext_mult=tp_ext,
                )
                vault_tf = "5m" if tf == "1m" else ("4h" if tf == "1d" else tf)
                v_col = await asyncio.to_thread(candle_vault.get_bars_columnar_sync, sym, vault_tf, 6000)
                if isinstance(v_col, np.ndarray) and len(v_col) >= 180:
                    bars_payload: Any = v_col
                    wf = await quant_pool.run_cpu(
                        worker_run_rolling_walk_forward,
                        bars_payload,
                        spec.model_dump(),
                        prof.model_dump(),
                        style,
                        cost_cfg,
                    )
                    m = wf["oos_metrics"]
                    tel = []
                else:
                    ring_bars = await self._ensure_tf_bars(sym, tf)
                    if len(ring_bars) < 60:
                        pair_results.append(
                            {
                                "symbol": sym,
                                "display_name": spec.display_name,
                                "trades": 0,
                                "win_rate_pct": 0.0,
                                "net_profit_pct": 0.0,
                                "profit_factor": 0.0,
                                "max_drawdown_pct": 0.0,
                                "avg_rr": 0.0,
                            }
                        )
                        continue
                    m, tel = await quant_pool.run_cpu(
                        worker_run_vectorized_replay,
                        ring_bars,
                        spec.model_dump(),
                        prof.model_dump(),
                        style,
                        cost_cfg,
                    )
                    marks: list[dict[str, Any]] = []
                    for tr in tel[-30:]:
                        ei = int(tr.get("entry_idx", 0))
                        if 0 <= ei < len(ring_bars):
                            marks.append(
                                {
                                    "time": int(ring_bars[ei]["time"]),
                                    "direction": tr.get("direction", "BUY"),
                                    "pnl_r": tr.get("pnl_r", 0.0),
                                    "outcome": tr.get("outcome", "CLOSED"),
                                }
                            )
                    test_markers[sym] = marks

                wins_r = [float(t.get("pnl_r", 0.0)) for t in tel if float(t.get("pnl_r", 0.0)) > 0]
                losses_r = [abs(float(t.get("pnl_r", 0.0))) for t in tel if float(t.get("pnl_r", 0.0)) < 0]
                avg_rr = (
                    round((sum(wins_r) / len(wins_r)) / max(sum(losses_r) / max(len(losses_r), 1), 0.1), 2)
                    if wins_r
                    else float(sp.get("min_rr", 1.65))
                )
                pair_results.append(
                    {
                        "symbol": sym,
                        "display_name": spec.display_name,
                        "trades": int(m.get("trades", 0)),
                        "win_rate_pct": float(m.get("win_rate_pct", 0.0)),
                        "net_profit_pct": float(m.get("net_profit_pct", 0.0)),
                        "profit_factor": float(m.get("profit_factor", 0.0)),
                        "max_drawdown_pct": float(m.get("max_drawdown_pct", 0.0)),
                        "avg_rr": avg_rr if isinstance(m, dict) else 1.65,
                    }
                )

            run_payload = {
                "id": f"ptest-{uuid.uuid4().hex[:10]}",
                "symbols": target_pairs,
                "timeframe": tf,
                "total_trades": sum(r["trades"] for r in pair_results),
                "net_profit_pct": round(sum(r["net_profit_pct"] for r in pair_results), 2),
                "pairs": pair_results,
                "test_markers": test_markers,
                "created_at": _now_iso(),
            }
            await self._storage().save_personal_test_run(run_payload)
            return run_payload


personal_service = PersonalWorkspaceService()


async def background_personal_loop() -> None:
    """Isolated 5-second MTM & scoped autonomous loop strictly for /ozel Personal Workspace."""
    await asyncio.sleep(7.0)
    while True:
        try:
            await personal_service.tick_autoloop()
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Personal workspace background loop error")
        await asyncio.sleep(5.0)
