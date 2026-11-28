"""Isolated `/test` (`🧪 Test & Simülasyon`) Live Pair Test-Trading & Strategy Lab Service.

100% isolated from `⚡ Pro` and `💎 Kişisel Alan` real-broker books.
Runs live-tick mark-to-market (`35% TP1` partial + `+0.25R` BE + `2.2x ATR` Chandelier trailing),
`$100.00` default test capital (`$1.00+` micro-budget unlocked), MT5 Lot sizing (`1:200` default),
and optional autonomous Pro / Personal strategy testing without touching real accounts.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import time
from typing import Any
import uuid

from app.brain.storage import BrainStorage
from app.execution import paper_broker as pb_exits
from app.execution.leverage import compute_position_telemetry
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.market.lots import (
    DEFAULT_MT5_MARGIN_LEVERAGE,
    compute_margin_liquidation_price,
    get_lot_meta,
    normalize_lot,
    risk_usd_to_lot,
    usd_budget_to_lots_and_units,
)
from app.personal.service import (
    ALLOWED_TIMEFRAMES,
    _clamp_float,
    _clamp_timeframe_atr,
    _estimate_roundtrip_fee_usd,
    default_strategy_params,
    personal_service,
)

logger = logging.getLogger("quantum_edge.test_workspace")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_test_workspace_config() -> dict[str, Any]:
    return {
        "starting_balance_usd": 100.0,
        "order_budget_usd": 100.0,
        "risk_pct": 1.0,
        "max_leverage": 3,
        "mt5_margin_leverage": 200,
        "default_symbol": "XAUUSD",
        "default_timeframe": "5m",
        "autonomous_enabled": False,
        "autonomous_strategy": "PRO",
        "autonomous_scope": "ACTIVE_PAIR",
        "buy_sell_ai_mode": True,
        "max_open_test_positions": 5,
    }


class TestSimulationWorkspaceService:
    """Dedicated zero-risk Live Pair Test-Trading & Strategy Lab controller (`/test`)."""

    def __init__(self, storage: BrainStorage | None = None) -> None:
        self._explicit_storage = storage
        self._config_cache: dict[str, Any] | None = None
        self._cooldowns: dict[str, float] = {}
        self._lock = asyncio.Lock()

    def _storage(self) -> BrainStorage:
        if self._explicit_storage is not None:
            return self._explicit_storage
        from app.brain.meta_learner import brain_service

        return brain_service.storage

    @staticmethod
    def _normalize_config(raw: dict[str, Any] | None) -> dict[str, Any]:
        base = default_test_workspace_config()
        if isinstance(raw, dict):
            base.update(raw)
        sym = str(base.get("default_symbol") or "XAUUSD")
        base["default_symbol"] = sym if sym in INSTRUMENTS else "XAUUSD"
        tf = str(base.get("default_timeframe") or "5m")
        base["default_timeframe"] = tf if tf in ALLOWED_TIMEFRAMES else "5m"
        base["starting_balance_usd"] = round(_clamp_float(base.get("starting_balance_usd"), 1.0, 1_000_000.0, 100.0), 2)
        base["order_budget_usd"] = round(
            _clamp_float(base.get("order_budget_usd"), 1.0, 1_000_000.0, base["starting_balance_usd"]),
            2,
        )
        base["risk_pct"] = round(_clamp_float(base.get("risk_pct"), 0.1, 25.0, 1.0), 2)
        base["max_leverage"] = max(1, min(20, int(base.get("max_leverage") or 3)))
        mt5_lev = int(base.get("mt5_margin_leverage") or 200)
        base["mt5_margin_leverage"] = mt5_lev if mt5_lev in (100, 200, 500) else 200
        base["autonomous_enabled"] = bool(base.get("autonomous_enabled", False))
        strat = str(base.get("autonomous_strategy") or "PRO").upper()
        base["autonomous_strategy"] = strat if strat in ("PRO", "PERSONAL") else "PRO"
        a_scope = str(base.get("autonomous_scope") or "ACTIVE_PAIR").upper()
        base["autonomous_scope"] = a_scope if a_scope in ("ACTIVE_PAIR", "FOCUS_PAIRS") else "ACTIVE_PAIR"
        base["buy_sell_ai_mode"] = bool(base.get("buy_sell_ai_mode", True))
        base["max_open_test_positions"] = max(1, min(50, int(base.get("max_open_test_positions") or 5)))
        return base

    async def get_config(self) -> dict[str, Any]:
        if self._config_cache is not None:
            return dict(self._config_cache)
        st = self._storage()
        saved = await st.load_test_workspace_config()
        norm = self._normalize_config(saved)
        if saved is None:
            await st.save_test_workspace_config(norm)
        self._config_cache = norm
        return dict(norm)

    async def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = await self.get_config()
        merged = {**cur, **patch}
        norm = self._normalize_config(merged)
        await self._storage().save_test_workspace_config(norm)
        self._config_cache = norm
        return dict(norm)

    async def get_state(self) -> dict[str, Any]:
        from app.brain.meta_learner import brain_service

        st = self._storage()
        cfg = await self.get_config()
        starting_bal = float(cfg.get("starting_balance_usd") or 100.0)
        trades = await st.load_test_workspace_trades(limit=120)
        open_trades = [t for t in trades if t.get("status") == "OPEN"]
        closed_trades = [t for t in trades if t.get("status") == "CLOSED"]

        realized_sum = round(
            sum(float(t.get("realized_pnl") or 0.0) for t in closed_trades)
            + sum(float(t.get("realized_pnl") or 0.0) for t in open_trades),
            2,
        )
        unrealized_sum = round(sum(float(t.get("unrealized_pnl") or 0.0) for t in open_trades), 2)
        used_margin_sum = round(sum(float(t.get("margin_used") or 0.0) for t in open_trades), 2)
        total_fees_sum = round(
            sum(float(t.get("fee_usd") or 0.0) for t in closed_trades)
            + sum(float(t.get("fee_usd") or 0.0) for t in open_trades),
            2,
        )
        wins_cnt = sum(1 for t in closed_trades if float(t.get("realized_pnl") or 0.0) > 0)
        summary = {
            "starting_balance_usd": round(starting_bal, 2),
            "current_balance_usd": round(starting_bal + realized_sum, 2),
            "equity_usd": round(starting_bal + realized_sum + unrealized_sum, 2),
            "realized_pnl_usd": realized_sum,
            "unrealized_pnl_usd": unrealized_sum,
            "used_margin_usd": used_margin_sum,
            "free_margin_usd": round(max(0.0, starting_bal + realized_sum + unrealized_sum - used_margin_sum), 2),
            "total_fees_usd": total_fees_sum,
            "open_count": len(open_trades),
            "closed_count": len(closed_trades),
            "win_rate_pct": round((wins_cnt / len(closed_trades)) * 100.0, 1) if closed_trades else 0.0,
        }

        ticks = {t.symbol: t for t in market_feed.latest_ticks()}
        instruments_out = []
        for sym, spec in INSTRUMENTS.items():
            tk = ticks.get(sym)
            instruments_out.append(
                {
                    "symbol": spec.symbol,
                    "display_name": spec.display_name,
                    "asset_class": spec.asset_class,
                    "decimals": spec.decimals,
                    "tv_symbol": spec.tv_symbol,
                    "price": tk.price if tk else None,
                    "bid": tk.bid if tk else None,
                    "ask": tk.ask if tk else None,
                    "daily_change_pct": tk.change_24h_pct if tk else 0.0,
                    "spread_pips": tk.spread_pips if tk else None,
                    "market_open": tk.market_open if tk else True,
                    "status": tk.status if tk else "DISCONNECTED",
                    "status_label_tr": tk.status_label_tr if tk else "",
                    "reopens_at_tr": tk.reopens_at_tr if tk else "",
                    "feed_badge_tr": tk.feed_badge_tr if tk else "",
                    "is_quarantined": bool(brain_service.pruner.is_quarantined(spec.symbol)),
                    "is_focus": bool(brain_service.pruner.is_focus(spec.symbol)),
                    "pair_tier": str(brain_service.pruner.tier_for(spec.symbol)),
                }
            )

        latest_backtest = await st.load_latest_personal_test_run()
        return {
            "config": cfg,
            "summary": summary,
            "open_trades": open_trades,
            "closed_trades": closed_trades[:60],
            "instruments": instruments_out,
            "focus_pairs": sorted(brain_service.pruner.focus_set),
            "latest_backtest": latest_backtest,
        }

    async def get_signals(self, symbol: str = "XAUUSD", timeframe: str = "5m") -> dict[str, Any]:
        spec = get_instrument(symbol)
        tf = timeframe if timeframe in ALLOWED_TIMEFRAMES else "5m"
        chart_pack = await personal_service.get_chart_signals(spec.symbol, tf, include_ai=True)

        # Also attach live Pro Multi-Engine signal if active for this symbol
        pro_sig_dump: dict[str, Any] | None = None
        try:
            from app.services.auto_stream import auto_stream

            style_pref = "SCALP" if tf in ("1m", "5m") else ("SWING" if tf in ("4h", "1d") else "INTRADAY")
            cand = (
                auto_stream.active_signals.get((spec.symbol, style_pref))
                or auto_stream.active_signals.get((spec.symbol, "INTRADAY"))
                or auto_stream.active_signals.get((spec.symbol, "SCALP"))
            )
            if cand is not None:
                pro_sig_dump = cand.model_dump()
        except Exception:
            pro_sig_dump = None

        chart_pack["pro_signal"] = pro_sig_dump
        return chart_pack

    async def reset_account(self, new_balance_usd: float | None = None) -> dict[str, Any]:
        st = self._storage()
        await st.reset_test_workspace_trades()
        target_bal = (
            new_balance_usd
            if new_balance_usd is not None
            else float((await self.get_config()).get("starting_balance_usd") or 100.0)
        )
        clean_bal = round(_clamp_float(target_bal, 1.0, 1_000_000.0, 100.0), 2)
        await self.update_config(
            {
                "starting_balance_usd": clean_bal,
                "order_budget_usd": clean_bal,
            }
        )
        return await self.get_state()

    async def place_order(
        self,
        symbol: str,
        direction: str,
        timeframe: str = "5m",
        stop_loss: float | None = None,
        tp1: float | None = None,
        tp2: float | None = None,
        entry_price_override: float | None = None,
        lot_size: float | None = None,
        budget_usd: float | None = None,
        risk_pct_override: float | None = None,
        leverage_override: float | None = None,
        mt5_margin_leverage: int | None = None,
        strategy_source: str = "MANUAL",
    ) -> dict[str, Any]:
        cfg = await self.get_config()
        spec = get_instrument(symbol)
        d = str(direction or "").upper()
        if d not in ("BUY", "SELL"):
            raise ValueError("Direction must be BUY or SELL")

        tick = await market_feed.get_latest_tick(spec.symbol)
        live_ref = (tick.ask if d == "BUY" else tick.bid) or tick.price
        entry_px = round(
            float(entry_price_override) if (entry_price_override and entry_price_override > 0) else float(live_ref),
            spec.decimals,
        )

        sp = default_strategy_params()
        if stop_loss is None or tp1 is None or tp2 is None:
            chart_data = await personal_service.get_chart_signals(spec.symbol, timeframe, include_ai=False)
            active_sig = chart_data.get("active_signal") or {}
            atr_clamped = float((chart_data.get("overlays") or {}).get("latest_atr") or 0.0) or _clamp_timeframe_atr(
                spec.symbol, timeframe, entry_px, entry_px * 0.0018
            )
            sl_dist = (
                min(abs(float(active_sig["entry_price"]) - float(active_sig["sl_price"])), atr_clamped * 3.0)
                if active_sig.get("sl_price") and active_sig.get("entry_price")
                else max(atr_clamped * float(sp.get("sl_atr_mult", 1.35)), spec.pip_size * 6.0)
            )
            sl_dist = max(sl_dist, spec.pip_size * 5.0)
            tp1_m = float(sp.get("tp1_rr_mult", 1.65))
            tp2_m = max(float(sp.get("min_rr", 1.65)), float(sp.get("tp2_rr_mult", 2.75)))
            stop_loss = stop_loss if stop_loss is not None else round(entry_px - sl_dist if d == "BUY" else entry_px + sl_dist, spec.decimals)
            tp1 = tp1 if tp1 is not None else round(entry_px + sl_dist * tp1_m if d == "BUY" else max(spec.pip_size * 2.0, entry_px - sl_dist * tp1_m), spec.decimals)
            tp2 = tp2 if tp2 is not None else round(entry_px + sl_dist * tp2_m if d == "BUY" else max(spec.pip_size, entry_px - sl_dist * tp2_m), spec.decimals)

        sl_val = float(stop_loss)
        tp1_val = float(tp1)
        tp2_val = float(tp2)
        sl_dist_g = max(abs(entry_px - sl_val), spec.pip_size * 4.0)
        tp1_dist_g = max(abs(tp1_val - entry_px), sl_dist_g * 1.55)
        tp2_dist_g = max(abs(tp2_val - entry_px), tp1_dist_g + spec.pip_size * 2.0, sl_dist_g * 2.2)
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

        lot_meta = get_lot_meta(spec.symbol)
        raw_lev = int(round(leverage_override)) if leverage_override is not None else int(cfg.get("max_leverage", 3))
        eff_mt5_lev = (
            int(mt5_margin_leverage)
            if mt5_margin_leverage in (100, 200, 500)
            else int(cfg.get("mt5_margin_leverage", DEFAULT_MT5_MARGIN_LEVERAGE))
        )
        eff_lev = max(1, min(10 if spec.asset_class == "CRYPTO" else 20, raw_lev if raw_lev <= 20 else 3))
        risk_pct = (
            max(0.1, min(25.0, float(risk_pct_override)))
            if risk_pct_override is not None
            else max(0.1, min(25.0, float(cfg.get("risk_pct", 1.0))))
        )
        equity_basis = (
            max(1.0, float(budget_usd))
            if (budget_usd is not None and budget_usd > 0)
            else max(1.0, float(cfg.get("order_budget_usd", 100.0)))
        )

        pure_usd_sizing: dict[str, float] | None = None
        if lot_size is not None and float(lot_size) > 0:
            qty = normalize_lot(spec.symbol, float(lot_size), allow_micro_sim=True)
        elif budget_usd is not None and float(budget_usd) >= 1.0 and risk_pct_override is None:
            pure_usd_sizing = usd_budget_to_lots_and_units(
                spec.symbol,
                float(budget_usd),
                entry_px,
                leverage=eff_lev,
                for_live_mt5=False,
            )
            qty = pure_usd_sizing["lot_size"]
        else:
            qty = risk_usd_to_lot(
                spec.symbol,
                max(0.02, equity_basis * (risk_pct / 100.0)),
                entry_px,
                float(stop_loss),
                equity_usd=equity_basis,
                margin_leverage=eff_lev if spec.asset_class == "CRYPTO" else eff_mt5_lev,
                mt5_account_leverage=eff_mt5_lev,
                allow_micro_sim=True,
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
            broker_account_leverage=eff_mt5_lev,
            enforce_safe_buffer=True,
            use_mt5_margin_leverage=(pure_usd_sizing is None and spec.asset_class != "CRYPTO"),
            account_equity_usd=float(cfg.get("starting_balance_usd", 100.0)),
        )
        if pure_usd_sizing is not None:
            liq_pure = compute_margin_liquidation_price(
                spec.symbol,
                d,
                entry_px,
                qty,
                pure_usd_sizing["margin_usd"],
                account_equity_usd=float(cfg.get("starting_balance_usd", 100.0)),
            )
            tel = tel.model_copy(
                update={
                    "notional_size": pure_usd_sizing["notional_usd"],
                    "margin_used": pure_usd_sizing["margin_usd"],
                    "leverage": pure_usd_sizing["leverage"],
                    "effective_leverage": pure_usd_sizing["leverage"],
                    "broker_leverage_ratio": f"{int(pure_usd_sizing['leverage'])}x",
                    "liquidation_price": liq_pure,
                }
            )

        stop_r = round(float(stop_loss), spec.decimals)
        notional_val = round(float(tel.notional_size), 2)
        margin_val = round(max(0.05, float(tel.margin_used)), 2)
        init_gross = personal_service._compute_pnl(spec.symbol, d, qty, entry_px, tick.price)
        est_open_fee = _estimate_roundtrip_fee_usd(spec, notional_val, 1.0, qty=qty)
        init_net_unrealized = round(init_gross - est_open_fee, 2)

        trade = {
            "id": f"tst-{uuid.uuid4().hex[:12]}",
            "symbol": spec.symbol,
            "direction": d,
            "broker": "TEST_SIM",
            "execution_mode": "TEST",
            "strategy_source": strategy_source,
            "quantity": qty,
            "lot_size": qty,
            "contract_size": lot_meta.contract_size,
            "entry_price": entry_px,
            "current_price": tick.price,
            "exit_price": None,
            "stop_loss": stop_r,
            "tp1": round(float(tp1), spec.decimals),
            "tp2": round(float(tp2), spec.decimals),
            "leverage": float(tel.leverage),
            "broker_leverage_ratio": str(tel.broker_leverage_ratio or ("1:200" if spec.asset_class != "CRYPTO" else f"{eff_lev}x")),
            "liquidation_price": float(tel.liquidation_price or 0.0),
            "notional_size": notional_val,
            "margin_used": margin_val,
            "fee_usd": 0.0,
            "unrealized_pnl": init_net_unrealized,
            "realized_pnl": 0.0,
            "roe_pct": round((init_net_unrealized / max(margin_val, 0.05)) * 100.0, 2),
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
        await self._storage().insert_test_workspace_trade(trade)
        return trade

    async def close_order(self, trade_id: str, reason: str = "MANUAL_CLOSE") -> dict[str, Any] | None:
        st = self._storage()
        open_trades = await st.load_test_workspace_trades(status="OPEN", limit=80)
        target = next((t for t in open_trades if t["id"] == trade_id), None)
        if not target:
            return None
        sym = str(target["symbol"])
        spec = get_instrument(sym)
        d = str(target["direction"])
        entry = float(target["entry_price"])
        qty = float(target["quantity"])
        qty0 = float(target.get("initial_quantity") or 0.0) or qty
        lev = max(1.0, float(target.get("leverage") or 1.0))

        try:
            tk_live = await market_feed.get_latest_tick(sym)
            exit_px = round(float(tk_live.price), spec.decimals) if tk_live and tk_live.price > 0 else float(target["current_price"])
        except Exception:
            exit_px = float(target["current_price"])

        notional = float(target.get("notional_size") or 0.0)
        margin = max(0.05, float(target.get("margin_used") or 0.0))
        rem_frac = min(1.0, qty / max(qty0, 1e-9))
        runner_gross = personal_service._compute_pnl(sym, d, qty, entry, exit_px)
        runner_fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), rem_frac, qty=qty0)
        total_fee = round(float(target.get("fee_usd") or 0.0) + runner_fee, 2)
        total_realized = round(float(target.get("realized_pnl") or 0.0) + runner_gross - runner_fee, 2)

        target["status"] = "CLOSED"
        target["current_price"] = exit_px
        target["exit_price"] = exit_px
        target["fee_usd"] = total_fee
        target["realized_pnl"] = total_realized
        target["unrealized_pnl"] = 0.0
        target["roe_pct"] = round((total_realized / max(margin, 0.05)) * 100.0, 2)
        target["close_reason"] = reason
        target["closed_at"] = _now_iso()
        await st.update_test_workspace_trade(target)
        return target

    async def close_all_orders(self) -> int:
        st = self._storage()
        open_trades = await st.load_test_workspace_trades(status="OPEN", limit=80)
        closed_cnt = 0
        for t in open_trades:
            res = await self.close_order(str(t["id"]), reason="MANUAL_CLOSE_ALL")
            if res is not None:
                closed_cnt += 1
        return closed_cnt

    async def move_stop_to_breakeven(self, trade_id: str) -> dict[str, Any] | None:
        st = self._storage()
        open_trades = await st.load_test_workspace_trades(status="OPEN", limit=80)
        target = next((t for t in open_trades if t["id"] == trade_id), None)
        if not target:
            return None
        spec = get_instrument(str(target["symbol"]))
        d = str(target["direction"]).upper()
        entry = float(target["entry_price"])
        cur_px = float(target["current_price"])
        try:
            live_tk = await market_feed.get_latest_tick(spec.symbol)
            if live_tk and live_tk.price > 0:
                cur_px = float(live_tk.price)
                target["current_price"] = cur_px
        except Exception:
            pass
        cur_sl = float(target["stop_loss"])
        init_sl = float(target.get("initial_stop_loss") or cur_sl)
        be_lock = pb_exits.breakeven_lock_price(d, entry, init_sl, spec.decimals)
        if d == "BUY":
            cand = be_lock if cur_px > be_lock + spec.pip_size else round(entry, spec.decimals)
            new_sl = round(max(cur_sl, min(cand, cur_px - spec.pip_size)), spec.decimals)
        else:
            cand = be_lock if cur_px < be_lock - spec.pip_size else round(entry, spec.decimals)
            new_sl = round(min(cur_sl, max(cand, cur_px + spec.pip_size)), spec.decimals)
        target["stop_loss"] = new_sl
        target["breakeven_armed"] = True
        await st.update_test_workspace_trade(target)
        return target

    async def mark_to_market(self, price_map: dict[str, float] | None = None) -> list[dict[str, Any]]:
        st = self._storage()
        open_trades = await st.load_test_workspace_trades(status="OPEN", limit=80)
        if not open_trades:
            return []
        prices = price_map if price_map is not None else {
            t.symbol: t.price for t in market_feed.latest_ticks() if t.status in ("LIVE", "DELAYED", "MARKET_CLOSED")
        }
        for pos in open_trades:
            px = prices.get(pos["symbol"])
            if px is None or px <= 0:
                continue
            await personal_service._advance_personal_exits(pos, float(px))
            await st.update_test_workspace_trade(pos)
        return [p for p in open_trades if p.get("status") == "OPEN"]

    async def tick_autoloop(self) -> None:
        still_open = await self.mark_to_market()
        cfg = await self.get_config()
        if not cfg.get("autonomous_enabled"):
            return
        from app.execution.paper_broker import paper_broker

        if (await paper_broker.get_guardrails()).kill_switch_active:
            return

        max_open = int(cfg.get("max_open_test_positions") or 5)
        if len(still_open) >= max_open:
            return

        from app.brain.meta_learner import brain_service
        from app.services.auto_stream import auto_stream

        now_ts = time.time()
        strat_mode = str(cfg.get("autonomous_strategy") or "PRO").upper()
        scope_mode = str(cfg.get("autonomous_scope") or "ACTIVE_PAIR").upper()

        if scope_mode == "ACTIVE_PAIR":
            target_syms = [str(cfg.get("default_symbol") or "XAUUSD")]
        else:
            focus = sorted(brain_service.pruner.focus_set)
            target_syms = focus if focus else list(INSTRUMENTS.keys())[:6]

        open_same_dir = {(str(p["symbol"]), str(p["direction"]).upper()) for p in still_open}
        used_margin = sum(float(p.get("margin_used") or 0.0) for p in still_open)
        budget_cap = max(1.0, float(cfg.get("order_budget_usd") or cfg.get("starting_balance_usd") or 100.0))
        if used_margin >= budget_cap * 0.85:
            return

        tf_cur = str(cfg.get("default_timeframe") or "5m")

        for sym in target_syms:
            if len(still_open) >= max_open:
                break
            if brain_service.pruner.is_quarantined(sym):
                continue
            feed_ok, _ = market_feed.can_autonomous_execute(sym)
            if not feed_ok:
                continue
            last_entry = self._cooldowns.get(sym, 0.0)
            if (now_ts - last_entry) < 300.0:
                continue

            try:
                if strat_mode == "PRO":
                    cand = (
                        auto_stream.active_signals.get((sym, "SCALP"))
                        or auto_stream.active_signals.get((sym, "INTRADAY"))
                        or auto_stream.active_signals.get((sym, "SWING"))
                    )
                    if not (cand and cand.status == "QUALIFIED" and cand.can_execute and cand.direction in ("BUY", "SELL")):
                        continue
                    if (sym, cand.direction) in open_same_dir:
                        continue
                    tr = await self.place_order(
                        symbol=sym,
                        direction=cand.direction,
                        timeframe=tf_cur,
                        stop_loss=cand.stop_loss,
                        tp1=cand.tp1,
                        tp2=cand.tp2,
                        budget_usd=budget_cap - used_margin,
                        risk_pct_override=float(cfg.get("risk_pct") or 1.0),
                        leverage_override=float(cfg.get("max_leverage") or 3),
                        mt5_margin_leverage=int(cfg.get("mt5_margin_leverage") or 200),
                        strategy_source="AUTO_PRO",
                    )
                    self._cooldowns[sym] = now_ts
                    still_open.append(tr)
                    open_same_dir.add((sym, cand.direction))
                else:
                    sig_data = await personal_service.get_chart_signals(sym, tf_cur, include_ai=True)
                    act = sig_data.get("active_signal")
                    ai_inf = sig_data.get("ai_insight") or {}
                    if not (act and act.get("status") == "ACTIVE" and act.get("direction") in ("BUY", "SELL")):
                        continue
                    if cfg.get("buy_sell_ai_mode") and not ai_inf.get("can_execute", True):
                        continue
                    d_str = str(act["direction"]).upper()
                    if (sym, d_str) in open_same_dir:
                        continue
                    tr = await self.place_order(
                        symbol=sym,
                        direction=d_str,
                        timeframe=tf_cur,
                        stop_loss=float(act["sl_price"]),
                        tp1=float(act["tp1_price"]),
                        tp2=float(act["tp2_price"]),
                        budget_usd=budget_cap - used_margin,
                        risk_pct_override=float(cfg.get("risk_pct") or 1.0),
                        leverage_override=float(cfg.get("max_leverage") or 3),
                        mt5_margin_leverage=int(cfg.get("mt5_margin_leverage") or 200),
                        strategy_source="AUTO_PERSONAL",
                    )
                    self._cooldowns[sym] = now_ts
                    still_open.append(tr)
                    open_same_dir.add((sym, d_str))
            except Exception:
                logger.exception("Test workspace autonomous evaluation failed for %s", sym)


test_workspace_service = TestSimulationWorkspaceService()


async def background_test_workspace_loop() -> None:
    """Isolated 2-second MTM & autonomous test loop strictly for `/test`."""
    await asyncio.sleep(4.0)
    while True:
        try:
            await test_workspace_service.tick_autoloop()
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("background_test_workspace_loop cycle error")
        await asyncio.sleep(2.0)
