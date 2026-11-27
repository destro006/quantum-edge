"""Isolated Personal Client Workspace (`Kişisel Alan / Hap Modu`) service.

Runs 100% independently from the Pro 17-pair AI Brain, Walk-Forward, and PaperBroker:
  - Own persistent config (`personal_workspace_config`) defaulting strictly to XAUUSD, ETH/USDT, BTC/USDT.
  - Permanent non-deleting historical + live `Buy` / `Sell` markers (`personal_chart_signals`).
  - Hybrid daytime 1-click API order + nighttime Autonomous ("Uyku") loop strictly scoped to enabled pairs.
  - Scoped Walk-Forward & blind replay test runner (`personal_test_runs`) via Zero-GIL ProcessPoolExecutor.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import logging
from typing import Any
import uuid

import numpy as np
import pandas as pd

from app.brain.candle_vault import candle_vault
from app.brain.cost_model import real_cost_model
from app.brain.storage import BrainStorage
from app.brain.worker_pool import (
    quant_pool,
    worker_run_rolling_walk_forward,
    worker_run_vectorized_replay,
)
from app.execution.ccxt_adapter import test_ccxt_connection
from app.execution.guardrails import calculate_position_size
from app.execution.leverage import compute_position_telemetry, compute_roe_pct
from app.execution.mt5_adapter import test_mt5_connection
from app.market.feed import market_feed
from app.market.indicators import atr, candles_to_df, ema, rsi
from app.market.instruments import INSTRUMENTS, get_instrument
from app.veteran.models import PairStyleProfile

logger = logging.getLogger("quantum_edge.personal")

DEFAULT_PERSONAL_PAIRS = ["XAUUSD", "ETH/USDT", "BTC/USDT"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_personal_config() -> dict[str, Any]:
    return {
        "enabled_pairs": list(DEFAULT_PERSONAL_PAIRS),
        "default_symbol": "XAUUSD",
        "default_timeframe": "5m",
        "autonomous_mode": False,
        "execution_mode": "PAPER",  # "PAPER" | "BROKER_API"
        "risk_pct": 0.5,
        "max_leverage": 3,
        "show_tp_sl_lines": True,
        "show_past_markers": True,
        "show_supertrend": True,
        "show_rsi_bands": True,
        "show_stoch_rsi": False,
    }


def _compute_personal_overlays_sync(bars: list[dict[str, Any]], decimals: int) -> dict[str, Any]:
    """Compute Supertrend(10,3), RSI Bands, StochRSI and latest trigger setup on OHLCV bars."""
    if len(bars) < 20:
        return {"supertrend": [], "rsi_upper": [], "rsi_lower": [], "stoch_rsi": [], "latest_setup": None}

    df = candles_to_df(bars)
    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    times = df["time"].to_numpy(dtype=int)
    n = len(df)

    atr_arr = np.maximum(atr(df, 10).to_numpy(dtype=float), closes * 0.0005)
    hl2 = (highs + lows) * 0.5
    upper_basic = hl2 + 3.0 * atr_arr
    lower_basic = hl2 - 3.0 * atr_arr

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

    e20 = ema(df["close"], 20).to_numpy(dtype=float)
    rsi14 = rsi(df["close"], 14).to_numpy(dtype=float)
    rsi4 = rsi(df["close"], 4).to_numpy(dtype=float)
    atr14 = np.maximum(atr(df, 14).to_numpy(dtype=float), closes * 0.0005)

    # RSI Bands projected cleanly around EMA20
    rsi_up = e20 + atr14 * (1.2 + np.maximum(0.0, rsi14 - 50.0) * 0.03)
    rsi_lo = e20 - atr14 * (1.2 + np.maximum(0.0, 50.0 - rsi14) * 0.03)

    # StochRSI (14, 3, 3)
    r_series = pd.Series(rsi14)
    r_min = r_series.rolling(14, min_periods=1).min()
    r_max = r_series.rolling(14, min_periods=1).max()
    stoch = ((r_series - r_min) / (r_max - r_min).replace(0.0, np.nan)).fillna(0.5) * 100.0
    k_line = stoch.rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    d_line = pd.Series(k_line).rolling(3, min_periods=1).mean().to_numpy(dtype=float)

    e9 = ema(df["close"], 9).to_numpy(dtype=float)
    e21 = ema(df["close"], 21).to_numpy(dtype=float)

    # Latest setup geometry (strictly >= 1:1.60 R:R & RSI(4) exhaustion safe)
    c_last = closes[-1]
    a_last = atr14[-1]
    dir_last: str | None = None
    if trend[-1] == 1 and e9[-1] >= e21[-1] and rsi4[-1] <= 78.0:
        dir_last = "BUY"
    elif trend[-1] == -1 and e9[-1] <= e21[-1] and rsi4[-1] >= 22.0:
        dir_last = "SELL"

    latest_setup = None
    if dir_last:
        sl_dist = max(a_last * 1.35, c_last * 0.0018)
        tp1_dist = sl_dist * 1.65
        tp2_dist = sl_dist * 2.75
        latest_setup = {
            "direction": dir_last,
            "trigger_time": int(times[-1]),
            "entry_price": round(c_last, decimals),
            "sl_price": round(c_last - sl_dist if dir_last == "BUY" else c_last + sl_dist, decimals),
            "tp1_price": round(c_last + tp1_dist if dir_last == "BUY" else c_last - tp1_dist, decimals),
            "tp2_price": round(c_last + tp2_dist if dir_last == "BUY" else c_last - tp2_dist, decimals),
            "rr_ratio": round(tp2_dist / sl_dist, 2),
        }

    tail_start = max(0, n - 260)
    return {
        "supertrend": [
            {"time": int(times[i]), "value": round(float(st_val[i]), decimals), "trend": "UP" if trend[i] == 1 else "DOWN"}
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
        "latest_rsi": round(float(rsi14[-1]), 1),
        "latest_setup": latest_setup,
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

    async def get_config(self) -> dict[str, Any]:
        st = self._storage()
        saved = await st.load_personal_config()
        if not saved:
            cfg = default_personal_config()
            await st.save_personal_config(cfg)
            self._config_cache = cfg
            return dict(cfg)
        base = default_personal_config()
        base.update(saved)
        # Ensure enabled pairs are valid instruments
        valid_pairs = [s for s in base.get("enabled_pairs", []) if s in INSTRUMENTS]
        base["enabled_pairs"] = valid_pairs or list(DEFAULT_PERSONAL_PAIRS)
        if base["default_symbol"] not in base["enabled_pairs"]:
            base["default_symbol"] = base["enabled_pairs"][0]
        base["max_leverage"] = max(1, min(5, int(base.get("max_leverage", 3))))
        base["risk_pct"] = max(0.1, min(2.0, float(base.get("risk_pct", 0.5))))
        self._config_cache = base
        return dict(base)

    async def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = await self.get_config()
        for k, v in patch.items():
            if k in cur:
                cur[k] = v
        valid_pairs = [s for s in cur.get("enabled_pairs", []) if s in INSTRUMENTS]
        cur["enabled_pairs"] = valid_pairs or list(DEFAULT_PERSONAL_PAIRS)
        if cur["default_symbol"] not in cur["enabled_pairs"]:
            cur["default_symbol"] = cur["enabled_pairs"][0]
        cur["max_leverage"] = max(1, min(5, int(cur.get("max_leverage", 3))))
        cur["risk_pct"] = max(0.1, min(2.0, float(cur.get("risk_pct", 0.5))))
        if cur.get("execution_mode") not in ("PAPER", "BROKER_API"):
            cur["execution_mode"] = "PAPER"
        await self._storage().save_personal_config(cur)
        self._config_cache = cur
        return dict(cur)

    async def broker_status(self) -> dict[str, Any]:
        mt5_res = await asyncio.to_thread(test_mt5_connection)
        ccxt_res = await test_ccxt_connection()
        return {
            "paper": {"connected": True, "label_tr": "Kâğıt / Test Modu ($100,000)"},
            "xm_mt5": mt5_res,
            "ccxt": ccxt_res,
        }

    async def get_state(self) -> dict[str, Any]:
        st = self._storage()
        cfg = await self.get_config()
        trades = await st.load_personal_trades(limit=80)
        open_trades = [t for t in trades if t.get("status") == "OPEN"]
        closed_trades = [t for t in trades if t.get("status") == "CLOSED"]
        latest_test = await st.load_latest_personal_test_run()

        available_instruments = []
        ticks = {t.symbol: t for t in market_feed.latest_ticks()}
        for sym in cfg["enabled_pairs"]:
            spec = INSTRUMENTS.get(sym)
            if not spec:
                continue
            tk = ticks.get(sym)
            available_instruments.append(
                {
                    "symbol": spec.symbol,
                    "display_name": spec.display_name,
                    "asset_class": spec.asset_class,
                    "decimals": spec.decimals,
                    "tv_symbol": spec.tv_symbol,
                    "price": tk.price if tk else None,
                    "daily_change_pct": tk.change_24h_pct if tk else 0.0,
                    "status": tk.status if tk else "DISCONNECTED",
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
        }

    async def get_chart_signals(self, symbol: str, timeframe: str = "5m") -> dict[str, Any]:
        spec = get_instrument(symbol)
        tf = timeframe if timeframe in ("5m", "15m", "1h", "4h") else "5m"
        st = self._storage()

        bars = await market_feed.ensure_candles(spec.symbol, tf)
        tick = await market_feed.get_latest_tick(spec.symbol)
        overlays = await asyncio.to_thread(_compute_personal_overlays_sync, bars, spec.decimals)

        markers = await st.load_personal_chart_signals(spec.symbol, tf, limit=500)
        if not markers and len(bars) >= 60:
            # First-time historical seed so past Buy/Sell points immediately render permanently
            style = "SCALP" if tf == "5m" else ("SWING" if tf == "4h" else "INTRADAY")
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
                            "tp1_price": round(ep + sl_dist * 1.65 if d == "BUY" else ep - sl_dist * 1.65, spec.decimals),
                            "tp2_price": round(ep + sl_dist * 2.75 if d == "BUY" else ep - sl_dist * 2.75, spec.decimals),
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

        return {
            "symbol": spec.symbol,
            "display_name": spec.display_name,
            "timeframe": tf,
            "decimals": spec.decimals,
            "tick": tick.model_dump(),
            "candles": bars[-260:],
            "overlays": overlays,
            "markers": markers,
            "active_signal": active_sig,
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
    ) -> dict[str, Any]:
        cfg = await self.get_config()
        spec = get_instrument(symbol)
        d = direction.upper()
        if d not in ("BUY", "SELL"):
            raise ValueError("Direction must be BUY or SELL")
        if is_auto and broker_override is None and spec.symbol not in cfg["enabled_pairs"]:
            raise ValueError(f"{spec.symbol} is not in enabled personal pairs")

        tick = await market_feed.get_latest_tick(spec.symbol)
        entry_px = round(tick.price, spec.decimals)

        if stop_loss is None or tp1 is None or tp2 is None:
            chart_data = await self.get_chart_signals(spec.symbol, timeframe)
            active_sig = chart_data.get("active_signal") or {}
            sl_dist = abs(entry_px - float(active_sig["sl_price"])) if active_sig.get("sl_price") else max(entry_px * 0.0028, spec.pip_size * 8.0)
            sl_dist = max(sl_dist, entry_px * 0.0015)
            stop_loss = stop_loss or round(entry_px - sl_dist if d == "BUY" else entry_px + sl_dist, spec.decimals)
            tp1 = tp1 or round(entry_px + sl_dist * 1.65 if d == "BUY" else entry_px - sl_dist * 1.65, spec.decimals)
            tp2 = tp2 or round(entry_px + sl_dist * 2.75 if d == "BUY" else entry_px - sl_dist * 2.75, spec.decimals)

        eff_lev = (
            max(1, min(20, int(round(leverage_override))))
            if leverage_override is not None
            else max(1, min(5, int(cfg.get("max_leverage", 3))))
        )
        risk_pct = max(0.1, min(2.0, float(cfg.get("risk_pct", 0.5))))
        qty = (
            float(quantity_override)
            if quantity_override is not None and quantity_override > 0
            else calculate_position_size(spec.symbol, 100000.0, risk_pct, entry_px, float(stop_loss))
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
        if broker_override is None and exec_mode == "BROKER_API":
            if spec.asset_class == "CRYPTO":
                ccxt_res = await test_ccxt_connection()
                broker_label = f"{ccxt_res.get('exchange', 'BINANCE').upper()}_API" if ccxt_res.get("connected") else "PAPER (API Bekliyor)"
            else:
                mt5_res = await asyncio.to_thread(test_mt5_connection)
                broker_label = "XM_MT5" if mt5_res.get("connected") else "PAPER (MT5 Bekliyor)"

        trade = {
            "id": f"pt-{uuid.uuid4().hex[:12]}",
            "symbol": spec.symbol,
            "direction": d,
            "broker": broker_label,
            "execution_mode": exec_mode,
            "quantity": qty,
            "entry_price": entry_px,
            "current_price": entry_px,
            "stop_loss": round(float(stop_loss), spec.decimals),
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
        }
        await self._storage().insert_personal_trade(trade)
        return trade

    async def close_order(self, trade_id: str, reason: str = "MANUAL_CLOSE") -> dict[str, Any] | None:
        st = self._storage()
        trades = await st.load_personal_trades(status="OPEN", limit=80)
        target = next((t for t in trades if t["id"] == trade_id), None)
        if not target:
            return None
        target["status"] = "CLOSED"
        target["realized_pnl"] = float(target["unrealized_pnl"])
        target["unrealized_pnl"] = 0.0
        target["close_reason"] = reason
        target["closed_at"] = _now_iso()
        await st.update_personal_trade(target)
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

    async def tick_autoloop(self) -> None:
        st = self._storage()
        open_trades = await st.load_personal_trades(status="OPEN", limit=40)
        ticks = {t.symbol: t.price for t in market_feed.latest_ticks() if t.status in ("LIVE", "DELAYED")}
        for pos in open_trades:
            px = ticks.get(pos["symbol"])
            if px is None:
                continue
            pnl = self._compute_pnl(pos["symbol"], pos["direction"], float(pos["quantity"]), float(pos["entry_price"]), px)
            roe = compute_roe_pct(pnl, float(pos.get("margin_used", 0.0)))
            hit_sl = (pos["direction"] == "BUY" and px <= float(pos["stop_loss"])) or (
                pos["direction"] == "SELL" and px >= float(pos["stop_loss"])
            )
            hit_tp2 = (pos["direction"] == "BUY" and px >= float(pos["tp2"])) or (
                pos["direction"] == "SELL" and px <= float(pos["tp2"])
            )
            pos["current_price"] = px
            pos["roe_pct"] = roe
            if hit_sl or hit_tp2:
                pos["status"] = "CLOSED"
                pos["realized_pnl"] = pnl
                pos["unrealized_pnl"] = 0.0
                pos["close_reason"] = "STOP_LOSS" if hit_sl else "TAKE_PROFIT_2"
                pos["closed_at"] = _now_iso()
            else:
                pos["unrealized_pnl"] = pnl
            await st.update_personal_trade(pos)

        from app.brain.meta_learner import brain_service
        from app.execution.account_autonomy import (
            account_autonomy_service,
            evaluate_signal_for_account,
        )
        import time

        personal_accts = await account_autonomy_service.list_accounts(scope="PERSONAL", ensure_default=False)
        enabled_personal = [a for a in personal_accts if a.get("is_autonomous_enabled")]
        if enabled_personal:
            now_ts = time.time()
            still_open = [p for p in open_trades if p.get("status") == "OPEN"]
            for acct in enabled_personal:
                acct_id = str(acct["account_id"])
                target_syms = (
                    acct.get("custom_symbols")
                    if acct.get("market_scope") == "CUSTOM" and acct.get("custom_symbols")
                    else cfg["enabled_pairs"]
                )
                style = "SCALP" if cfg.get("default_timeframe", "5m") == "5m" else "INTRADAY"
                for sym in target_syms:
                    try:
                        sig_data = await self.get_chart_signals(sym, cfg.get("default_timeframe", "5m"))
                        act = sig_data.get("active_signal")
                        if not (act and act.get("status") == "ACTIVE" and act.get("direction") in ("BUY", "SELL")):
                            continue
                        ep = float(act["entry_price"])
                        sl = float(act["sl_price"])
                        tp2 = float(act["tp2_price"])
                        rr = abs(tp2 - ep) / max(abs(ep - sl), 1e-9)
                        dec = evaluate_signal_for_account(
                            account=acct,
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
                            last_entry_ts=account_autonomy_service.get_last_entry_ts(acct_id, sym),
                            is_quarantined=brain_service.pruner.is_quarantined(sym),
                            is_focus=brain_service.pruner.is_focus(sym),
                            news_guard_active=False,
                        )
                        if dec.allowed and dec.quantity > 0:
                            tr = await self.place_order(
                                symbol=sym,
                                direction=str(act["direction"]),
                                timeframe=cfg.get("default_timeframe", "5m"),
                                stop_loss=sl,
                                tp1=float(act["tp1_price"]),
                                tp2=tp2,
                                is_auto=True,
                                quantity_override=dec.quantity,
                                leverage_override=dec.effective_leverage,
                                broker_override=str(acct["exchange"]),
                            )
                            account_autonomy_service.mark_entry_ts(acct_id, sym, now_ts)
                            still_open.append(tr)
                    except Exception:
                        continue
            return

        cfg = await self.get_config()
        if not cfg.get("autonomous_mode"):
            return
        open_syms = {p["symbol"] for p in open_trades if p.get("status") == "OPEN"}
        for sym in cfg["enabled_pairs"]:
            if sym in open_syms:
                continue
            try:
                sig_data = await self.get_chart_signals(sym, cfg.get("default_timeframe", "5m"))
                act = sig_data.get("active_signal")
                if act and act.get("status") == "ACTIVE" and act.get("direction") in ("BUY", "SELL"):
                    await self.place_order(
                        symbol=sym,
                        direction=str(act["direction"]),
                        timeframe=cfg.get("default_timeframe", "5m"),
                        stop_loss=float(act["sl_price"]),
                        tp1=float(act["tp1_price"]),
                        tp2=float(act["tp2_price"]),
                        is_auto=True,
                    )
            except Exception:
                continue

    async def run_scoped_test(self, timeframe: str = "15m") -> dict[str, Any]:
        """Run isolated Walk-Forward test strictly ONLY across the user's enabled personal pairs."""
        async with self._lock:
            cfg = await self.get_config()
            target_pairs = [s for s in cfg["enabled_pairs"] if s in INSTRUMENTS]
            cost_cfg = asdict(real_cost_model.settings)
            pair_results: list[dict[str, Any]] = []
            test_markers: dict[str, list[dict[str, Any]]] = {}

            for sym in target_pairs:
                spec = get_instrument(sym)
                style = "SCALP" if timeframe == "5m" else ("SWING" if timeframe == "4h" else "INTRADAY")
                v_col = await asyncio.to_thread(candle_vault.get_bars_columnar_sync, sym, timeframe, 6000)
                if isinstance(v_col, np.ndarray) and len(v_col) >= 180:
                    bars_payload: Any = v_col
                    wf = await quant_pool.run_cpu(
                        worker_run_rolling_walk_forward,
                        bars_payload,
                        spec.model_dump(),
                        PairStyleProfile(symbol=sym, style=style).model_dump(),  # type: ignore[arg-type]
                        style,
                        cost_cfg,
                    )
                    m = wf["oos_metrics"]
                    tel = []
                else:
                    ring_bars = await market_feed.ensure_candles(sym, timeframe)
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
                        PairStyleProfile(symbol=sym, style=style).model_dump(),  # type: ignore[arg-type]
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
                    else 1.65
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
                "timeframe": timeframe,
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
