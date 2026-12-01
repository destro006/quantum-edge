"""Realistic Paper Execution Engine with live mark-to-market P&L and TP/SL monitoring."""

from __future__ import annotations

from datetime import datetime, timezone
import asyncio
import logging
import math
import time
from typing import Any
import uuid

from app.config import settings
from app.brain.cost_model import real_cost_model
from app.services.perf_monitor import event_loop_monitor
from app.database import get_db, get_setting, ring_store, set_setting
from app.execution.ccxt_adapter import (
    close_ccxt_order,
    live_order_guard_status,
    live_orders_enabled,
    place_ccxt_order,
)
from app.execution.guardrails import (
    calculate_position_size,
    check_correlation_cluster_guard,
    check_pretrade_guardrails,
)
from app.execution.leverage import (
    compute_position_telemetry,
    compute_roe_pct,
    set_leverage_policy,
)
from app.execution.mt5_adapter import close_mt5_order, place_mt5_order
from app.market.instruments import get_instrument
from app.models import GuardrailsConfig, ManualOrderRequest, TradePosition

logger = logging.getLogger("quantum_edge.paper_broker")

# ---------------------------------------------------------------------------
# Live exit management parity with Quant v9 Triple-Barrier (30% TP1 @ +1.40R -> +0.20R BE, 70% 2.8x ATR Runner)
# ---------------------------------------------------------------------------
TP1_PARTIAL_FRACTION = 0.30  # close 30% of the ORIGINAL quantity at +1.40R / TP1
BE_LOCK_R = 0.20  # stop -> entry ± 0.20R (covers roundtrip fees + spread)
CHANDELIER_ATR_MULT = 2.8  # runner trails best_price by 2.8 × ATR (monotonic)
_ATR_TIMEFRAMES = ("15m", "5m", "1h")
_bg_tasks: set[asyncio.Task[Any]] = set()


def tp1_touched(direction: str, price: float, tp1: float) -> bool:
    if tp1 <= 0:
        return False
    return price >= tp1 if direction == "BUY" else price <= tp1


def breakeven_lock_price(
    direction: str,
    entry: float,
    initial_stop: float,
    decimals: int = 8,
    be_lock_r: float = BE_LOCK_R,
) -> float:
    """Fee-plus breakeven: entry + 0.20R (BUY) / entry − 0.20R (SELL), R = |entry − original stop|."""
    risk = abs(float(entry) - float(initial_stop))
    px = entry + float(be_lock_r) * risk if direction == "BUY" else entry - float(be_lock_r) * risk
    return round(px, decimals)


def ratchet_stop(direction: str, current_stop: float, candidate: float) -> float:
    """Monotonic stop ratchet: a stop may only tighten (BUY up / SELL down), never loosen."""
    if direction == "BUY":
        return max(float(current_stop), float(candidate))
    return min(float(current_stop), float(candidate))


def chandelier_stop(
    direction: str,
    current_stop: float,
    best_price: float,
    atr_val: float | None,
    decimals: int = 8,
    atr_mult: float = CHANDELIER_ATR_MULT,
) -> float:
    """BUY: max(stop, best − 2.8·ATR) · SELL: min(stop, best + 2.8·ATR). No ATR -> keep stop."""
    if atr_val is None or not math.isfinite(float(atr_val)) or float(atr_val) <= 0:
        return float(current_stop)
    if direction == "BUY":
        cand = float(best_price) - float(atr_mult) * float(atr_val)
    else:
        cand = float(best_price) + float(atr_mult) * float(atr_val)
    return round(ratchet_stop(direction, current_stop, cand), decimals)


def update_best_price(direction: str, best_price: float, price: float) -> float:
    if best_price <= 0:
        return float(price)
    return max(float(best_price), float(price)) if direction == "BUY" else min(float(best_price), float(price))


def resolve_live_atr(symbol: str, period: int = 14) -> float | None:
    """Latest Pine-parity ATR(14) from the in-memory candle ring store (15m -> 5m -> 1h)."""
    try:
        from app.market.indicators import atr, candles_to_df

        for tf in _ATR_TIMEFRAMES:
            bars = ring_store.get_candles(symbol, tf)
            if len(bars) < period + 2:
                continue
            df = candles_to_df(bars[-(period * 5):])
            val = float(atr(df, period).iloc[-1])
            if math.isfinite(val) and val > 0:
                return val
    except Exception:
        return None
    return None


def compute_pnl_raw(symbol: str, direction: str, qty: float, entry: float, price: float) -> float:
    from app.market.lots import usd_per_price_unit_per_lot

    diff = (price - entry) if direction == "BUY" else (entry - price)
    return diff * usd_per_price_unit_per_lot(symbol, price) * qty


def schedule_lifecycle_whatsapp(symbol: str, message: str, event_id: str | None = None) -> None:
    """Fire-and-forget Turkish lifecycle push. No-op unless WHATSAPP_LIFECYCLE_ALERTS is enabled."""
    if not bool(getattr(settings, "whatsapp_lifecycle_alerts", False)):
        return
    if bool(getattr(settings, "signals_observation_mode", True)):
        return  # observation mode: no signal-driven notifications

    async def _send() -> None:
        try:
            from app.alerts.dispatcher import dispatch_lifecycle_message_to_recipients

            await dispatch_lifecycle_message_to_recipients(symbol, message, event_id=event_id)
        except Exception:
            logger.debug("Lifecycle WhatsApp dispatch failed for %s", symbol, exc_info=True)

    try:
        task = asyncio.get_running_loop().create_task(_send())
        _bg_tasks.add(task)
        task.add_done_callback(_bg_tasks.discard)
    except RuntimeError:
        pass


def is_simulated_broker_name(broker: str | None) -> bool:
    """Return True if a broker label belongs to zero-risk simulation/paper/test books."""
    b = str(broker or "PAPER").strip().upper()
    return b.startswith("PAPER") or b.startswith("SIM") or b.startswith("TEST")


async def route_live_close(
    broker: str,
    symbol: str,
    direction: str,
    quantity: float,
    encrypted_credentials: str | None = None,
) -> dict[str, Any] | None:
    """Guarded partial/full live close. Returns None for PAPER/TEST; adapters hard-refuse while locked."""
    if is_simulated_broker_name(broker) or not live_orders_enabled():
        return None
    b = str(broker or "").strip().upper()
    try:
        if "MT5" in b:
            return await asyncio.to_thread(
                close_mt5_order, symbol, direction, quantity, None, encrypted_credentials
            )
        return await close_ccxt_order(
            symbol, direction, quantity, encrypted_credentials=encrypted_credentials, cancel_open_orders=False
        )
    except Exception as exc:
        return {"ok": False, "blocked": False, "reason": str(exc)}


class PaperBroker:
    def __init__(self) -> None:
        self._open_cache_db: str = ""
        self._open_cache: list[TradePosition] | None = None
        self._bal_cache_db: str = ""
        self._bal_cache: dict[str, float] | None = None

    def _invalidate_caches(self) -> None:
        self._open_cache = None
        self._bal_cache = None

    async def get_balance(self) -> dict[str, float]:
        db_key = settings.database_path
        if self._bal_cache is not None and self._bal_cache_db == db_key:
            return dict(self._bal_cache)
        default_bal = float(getattr(settings, "default_sim_balance_usd", 100.0) or 100.0)
        bal = await get_setting(
            "paper_balance",
            {"equity": default_bal, "starting_equity": default_bal, "daily_pnl": 0.0},
        )
        self._bal_cache_db = db_key
        self._bal_cache = dict(bal)
        return dict(bal)

    async def reset_paper_account(self, new_balance_usd: float | None = None) -> dict[str, float]:
        """Purge PAPER demo trades and reset simulated equity cleanly (default $100.00)."""
        default_bal = float(getattr(settings, "default_sim_balance_usd", 100.0) or 100.0)
        clean_bal = round(max(1.0, min(1000000.0, float(new_balance_usd if new_balance_usd is not None else default_bal))), 2)
        conn = await get_db()
        try:
            await conn.execute("DELETE FROM trades WHERE UPPER(broker) LIKE 'PAPER%'")
            await conn.commit()
        finally:
            await conn.close()
        bal = {"equity": clean_bal, "starting_equity": clean_bal, "daily_pnl": 0.0}
        await set_setting("paper_balance", bal)
        self._invalidate_caches()
        await self.sync_open_forward_count()
        return dict(bal)

    async def move_stop_to_breakeven(self, position_id: str) -> TradePosition | None:
        """1-tap distress protection: move open position stop-loss to fee-plus breakeven (or entry)."""
        conn = await get_db()
        try:
            cur = await conn.execute("SELECT * FROM trades WHERE id = ? AND status = 'OPEN'", (position_id,))
            row = await cur.fetchone()
            if not row:
                return None
            spec = get_instrument(str(row["symbol"]))
            d = str(row["direction"]).upper()
            entry = float(row["entry_price"])
            cur_px = float(row["current_price"])
            try:
                from app.market.feed import market_feed

                live_tk = await market_feed.get_latest_tick(spec.symbol)
                if live_tk and live_tk.price > 0:
                    cur_px = float(live_tk.price)
            except Exception:
                pass
            cur_sl = float(row["stop_loss"])
            init_sl = float(row["initial_stop_loss"] or cur_sl)
            be_lock = breakeven_lock_price(d, entry, init_sl, spec.decimals)
            if d == "BUY":
                target_sl = be_lock if cur_px > be_lock + spec.pip_size else round(entry, spec.decimals)
                new_sl = round(max(cur_sl, min(target_sl, cur_px - spec.pip_size)), spec.decimals)
            else:
                target_sl = be_lock if cur_px < be_lock - spec.pip_size else round(entry, spec.decimals)
                new_sl = round(min(cur_sl, max(target_sl, cur_px + spec.pip_size)), spec.decimals)
            await conn.execute(
                "UPDATE trades SET stop_loss = ?, breakeven_armed = 1 WHERE id = ?",
                (new_sl, position_id),
            )
            await conn.commit()
        finally:
            await conn.close()
        self._invalidate_caches()
        open_pos = await self.list_positions(status="OPEN")
        return next((p for p in open_pos if p.id == position_id), None)

    async def sync_open_forward_count(self) -> int:
        open_pos = await self.list_positions(status="OPEN")
        try:
            from app.brain.meta_learner import brain_service
            brain_service.scorecard.set_open_forward_count(len(open_pos))
        except Exception:
            pass
        return len(open_pos)

    async def _record_forward_close(
        self,
        pos: TradePosition,
        close_px: float,
        pnl: float,
        roe: float,
        reason: str,
        closed_iso: str,
        remaining_open: int,
    ) -> None:
        try:
            from app.brain.meta_learner import brain_service
            if brain_service.pruner.is_quarantined(pos.symbol):
                return

            spec = get_instrument(pos.symbol)
            # Original (pre-breakeven) stop defines 1R even after the stop was ratcheted post-TP1
            init_sl = float(pos.initial_stop_loss or 0.0) or float(pos.stop_loss)
            risk_px = max(abs(pos.entry_price - init_sl), spec.pip_size * 2.0, 1e-9)
            gross_r = (
                (close_px - pos.entry_price) / risk_px
                if pos.direction == "BUY"
                else (pos.entry_price - close_px) / risk_px
            )
            if pos.tp1_hit:
                # Combined R = (TP1 35% partial + 65% runner) realized PnL / initial 1R risk in USD
                qty0 = float(pos.initial_quantity or 0.0) or float(pos.quantity)
                risk_usd = abs(compute_pnl_raw(pos.symbol, pos.direction, qty0, pos.entry_price, init_sl))
                if risk_usd > 1e-9:
                    gross_r = float(pnl) / risk_usd
            cost_bd = real_cost_model.evaluate_trade_cost(
                spec=spec,
                entry_price=pos.entry_price,
                stop_loss=init_sl,
                tp1_price=pos.tp1,
                utc_hour=datetime.now(timezone.utc).hour,
            )
            cost_r = max(
                0.01,
                (cost_bd.fee_px + cost_bd.spread_px * 0.5 + cost_bd.slippage_px * 0.5 + cost_bd.funding_px)
                / risk_px,
            )
            pnl_r = gross_r - cost_r
            rr_target = abs(pos.tp2 - pos.entry_price) / risk_px
            from app.brain.signal_learner import unpack_entry_snapshot

            snap = unpack_entry_snapshot(
                pos.entry_snapshot_json,
                fallback_symbol=pos.symbol,
                fallback_style="INTRADAY",
                fallback_regime=brain_service.active_pair_regimes.get(pos.symbol, "LOW_VOL"),
            )
            tracked_mfe = max(float(pos.mfe_r or 0.0), max(0.0, gross_r))
            tracked_mae = max(float(pos.mae_r or 0.0), max(0.0, -min(0.0, pnl_r)))
            lesson = {
                "id": f"paper-{pos.id}",
                "symbol": pos.symbol,
                "style": snap["style"],
                "regime": snap["regime"],
                "direction": pos.direction,
                "leverage": pos.leverage,
                "pnl_r": round(pnl_r, 3),
                "gross_r": round(gross_r, 3),
                "pnl_pct": round(pnl_r * 0.5, 3),
                "rr_target": round(rr_target, 2),
                "roe_pct": roe,
                "mfe_r": round(tracked_mfe, 3),
                "mae_r": round(tracked_mae, 3),
                "atr_ratio": float(snap["atr_ratio"]),
                "adx": float(snap["adx"]),
                "chop": float(snap["chop"]),
                "ewo": float(snap["ewo"]),
                "rsi4": float(snap["rsi4"]),
                "vwap_dist": float(snap["vwap_dist"]),
                "relative_vol": float(snap["relative_vol"]),
                "spread_ratio": float(snap["spread_ratio"]),
                "news_sentiment": float(snap["news_sentiment"]),
                "utc_hour": int(snap["utc_hour"]),
                "htf_alignment": float(snap["htf_alignment"]),
                "close_reason": reason,
                "outcome": 1 if pnl_r > 0 else 0,
                "source": pos.broker,
                "trade_source": "REAL_LIVE" if pos.broker != "PAPER" else "PAPER_LIVE_FORWARD",
                "created_at": closed_iso,
            }
            brain_service.scorecard.set_open_forward_count(remaining_open)
            brain_service.scorecard.record_trade(lesson)
            await brain_service.record_closed_trade_lesson(lesson, untouched_forward=True)
        except Exception:
            pass

    async def get_guardrails(self) -> GuardrailsConfig:
        raw = await get_setting("guardrails", {})
        if isinstance(raw, dict) and raw.get("max_open_positions") in (3, 0):
            raw = {**raw, "max_open_positions": None}
            await set_setting("guardrails", raw)
        cfg = GuardrailsConfig(**raw)
        if cfg.max_open_positions is not None and cfg.max_open_positions <= 0:
            cfg.max_open_positions = None
        set_leverage_policy(cfg.max_leverage, cfg.mt5_account_leverage)
        real_cost_model.configure(
            crypto_roundtrip_fee_pct=cfg.crypto_roundtrip_fee_pct,
            crypto_slippage_pct=cfg.crypto_slippage_pct,
            gold_spread_usd=cfg.gold_spread_usd,
            fx_spread_pips=cfg.fx_spread_pips,
        )
        return cfg

    async def save_guardrails(self, cfg: GuardrailsConfig) -> GuardrailsConfig:
        normalized = cfg.model_copy(
            update={"max_open_positions": None if (cfg.max_open_positions is None or cfg.max_open_positions <= 0) else cfg.max_open_positions}
        )
        await set_setting("guardrails", normalized.model_dump())
        set_leverage_policy(normalized.max_leverage, normalized.mt5_account_leverage)
        real_cost_model.configure(
            crypto_roundtrip_fee_pct=normalized.crypto_roundtrip_fee_pct,
            crypto_slippage_pct=normalized.crypto_slippage_pct,
            gold_spread_usd=normalized.gold_spread_usd,
            fx_spread_pips=normalized.fx_spread_pips,
        )
        return normalized

    async def list_positions(self, status: str | None = None, *, scope: str | None = None) -> list[TradePosition]:
        db_key = settings.database_path
        if status == "OPEN" and scope is None and self._open_cache is not None and self._open_cache_db == db_key:
            return [p.model_copy() for p in self._open_cache]
        conn = await get_db()
        try:
            if status and status.upper() != "ALL":
                cur = await conn.execute(
                    "SELECT * FROM trades WHERE status = ? ORDER BY opened_at DESC", (status,)
                )
            else:
                cur = await conn.execute("SELECT * FROM trades ORDER BY opened_at DESC LIMIT 80")
            rows = await cur.fetchall()
            out: list[TradePosition] = []
            for r in rows:
                keys = set(r.keys())
                out.append(
                    TradePosition(
                        id=r["id"],
                        signal_id=r["signal_id"],
                        symbol=r["symbol"],
                        direction=r["direction"],
                        broker=r["broker"],
                        quantity=float(r["quantity"]),
                        entry_price=float(r["entry_price"]),
                        current_price=float(r["current_price"]),
                        stop_loss=float(r["stop_loss"]),
                        tp1=float(r["tp1"]),
                        tp2=float(r["tp2"]),
                        tp3=float(r["tp3"]),
                        unrealized_pnl=float(r["unrealized_pnl"]),
                        realized_pnl=float(r["realized_pnl"]),
                        status=r["status"],
                        close_reason=r["close_reason"],
                        opened_at=r["opened_at"],
                        closed_at=r["closed_at"],
                        leverage=float(r["leverage"]) if "leverage" in keys and r["leverage"] is not None else 1.0,
                        effective_leverage=float(r["effective_leverage"]) if "effective_leverage" in keys and r["effective_leverage"] is not None else 1.0,
                        broker_leverage_ratio=str(r["broker_leverage_ratio"] or "") if "broker_leverage_ratio" in keys else "",
                        margin_used=float(r["margin_used"]) if "margin_used" in keys and r["margin_used"] is not None else 0.0,
                        notional_size=float(r["notional_size"]) if "notional_size" in keys and r["notional_size"] is not None else 0.0,
                        liquidation_price=float(r["liquidation_price"]) if "liquidation_price" in keys and r["liquidation_price"] is not None else 0.0,
                        roe_pct=float(r["roe_pct"]) if "roe_pct" in keys and r["roe_pct"] is not None else 0.0,
                        account_id=str(r["account_id"]) if "account_id" in keys and r["account_id"] is not None else None,
                        initial_quantity=(
                            float(r["initial_quantity"])
                            if "initial_quantity" in keys and r["initial_quantity"] and float(r["initial_quantity"]) > 0
                            else float(r["quantity"])
                        ),
                        initial_stop_loss=(
                            float(r["initial_stop_loss"])
                            if "initial_stop_loss" in keys and r["initial_stop_loss"] and float(r["initial_stop_loss"]) > 0
                            else float(r["stop_loss"])
                        ),
                        tp1_hit=bool(r["tp1_hit"]) if "tp1_hit" in keys and r["tp1_hit"] is not None else False,
                        breakeven_armed=bool(r["breakeven_armed"]) if "breakeven_armed" in keys and r["breakeven_armed"] is not None else False,
                        best_price=(
                            float(r["best_price"])
                            if "best_price" in keys and r["best_price"] and float(r["best_price"]) > 0
                            else float(r["entry_price"])
                        ),
                        mfe_r=float(r["mfe_r"]) if "mfe_r" in keys and r["mfe_r"] is not None else 0.0,
                        mae_r=float(r["mae_r"]) if "mae_r" in keys and r["mae_r"] is not None else 0.0,
                        entry_snapshot_json=(
                            str(r["entry_snapshot_json"] or "{}") if "entry_snapshot_json" in keys else "{}"
                        ),
                        lot_size=(
                            float(r["lot_size"])
                            if "lot_size" in keys and r["lot_size"] and float(r["lot_size"]) > 0
                            else float(r["quantity"])
                        ),
                        contract_size=(
                            float(r["contract_size"])
                            if "contract_size" in keys and r["contract_size"] and float(r["contract_size"]) > 0
                            else get_instrument(r["symbol"]).contract_size
                        ),
                    )
                )
            if status == "OPEN" and scope is None:
                self._open_cache_db = db_key
                self._open_cache = [p.model_copy() for p in out]
            if scope:
                sc_u = scope.upper()
                if sc_u == "PRO":
                    return [p for p in out if not is_simulated_broker_name(p.broker)]
                if sc_u == "TEST":
                    return [p for p in out if is_simulated_broker_name(p.broker)]
            return out
        finally:
            await conn.close()

    def _compute_pnl(self, symbol: str, direction: str, qty: float, entry: float, price: float) -> float:
        from app.market.lots import compute_lot_pnl_usd

        return compute_lot_pnl_usd(symbol, direction, qty, entry, price)

    async def open_order(
        self,
        req: ManualOrderRequest,
        live_price: float,
        news_guard_active: bool = False,
        confidence: int | None = None,
        is_auto: bool = False,
        locale: str = "tr",
    ) -> TradePosition:
        t_exec0 = time.perf_counter()
        guardrails = await self.get_guardrails()
        balance = await self.get_balance()
        open_pos = await self.list_positions(status="OPEN")

        eff_guardrails = (
            guardrails.model_copy(update={"auto_execute_enabled": True})
            if req.bypass_legacy_auto_toggle
            else guardrails
        )
        # Correlation Shield is per account: if open positions span several accounts, filter to req's account
        acct_key = req.account_id or None
        acct_pos = [p for p in open_pos if (p.account_id or None) == acct_key]
        single_account = len(acct_pos) == len(open_pos)
        ok, reason = check_pretrade_guardrails(
            guardrails=eff_guardrails,
            open_positions=open_pos,
            equity=balance["equity"],
            starting_equity=balance["starting_equity"],
            daily_pnl=balance["daily_pnl"],
            news_guard_active=news_guard_active,
            confidence=confidence,
            is_auto=is_auto,
            locale=locale,
            symbol=req.symbol if single_account else None,
            direction=req.direction if single_account else None,
        )
        if ok and not single_account:
            ok, reason = check_correlation_cluster_guard(req.symbol, req.direction, acct_pos)
        if not ok:
            fallback_msg = (
                "İşlem risk kalkanı tarafından engellendi."
                if (locale or "tr").lower().startswith("tr")
                else "Blocked by execution guardrails."
            )
            raise ValueError(reason or fallback_msg)

        spec = get_instrument(req.symbol)
        from app.brain.meta_learner import brain_service
        from app.market.feed import market_feed

        if brain_service.pruner.is_quarantined(spec.symbol):
            q_msg = (
                f"{spec.symbol} karantinada — negatif Walk-Forward beklentisi nedeniyle işlem engellendi."
                if (locale or "tr").lower().startswith("tr")
                else f"{spec.symbol} is quarantined — execution blocked."
            )
            raise ValueError(q_msg)

        if is_auto:
            if brain_service.pruner.is_observation(spec.symbol):
                o_msg = (
                    f"{spec.symbol} GÖZLEM & KALİBRASYON modunda — gerçek otonom emir kapalı, yalnızca sinyal simülatörü aktif."
                    if (locale or "tr").lower().startswith("tr")
                    else f"{spec.symbol} is in Observation & Calibration mode — real autonomous orders locked."
                )
                raise ValueError(o_msg)
            if brain_service.pruner.is_unverified(spec.symbol):
                u_msg = (
                    f"{spec.symbol} henüz Walk-Forward doğrulamasından geçmedi (DOĞRULAMA BEKLİYOR) — otonom emir kilitli."
                    if (locale or "tr").lower().startswith("tr")
                    else f"{spec.symbol} is unverified — autonomous execution locked."
                )
                raise ValueError(u_msg)
            if brain_service.pruner.focus_set and not brain_service.pruner.is_focus(spec.symbol):
                f_msg = (
                    f"{spec.symbol} odak parite değil — otonom ileri test yalnızca odak paritelere kilitli."
                    if (locale or "tr").lower().startswith("tr")
                    else f"{spec.symbol} is not a Focus pair — autonomous execution blocked."
                )
                raise ValueError(f_msg)
            feed_ok, feed_reason = market_feed.can_autonomous_execute(spec.symbol)
            if not feed_ok:
                s_msg = (
                    f"{spec.symbol} canlı/donmamış piyasa akışı doğrulaması başarısız ({feed_reason}) — otonom emir engellendi."
                    if (locale or "tr").lower().startswith("tr")
                    else f"{spec.symbol} autonomous execution blocked ({feed_reason})."
                )
                raise ValueError(s_msg)

        # Safe default 5x cap until 14-day untouched forward scorecard reaches APPROVED
        eff_broker = req.broker or guardrails.active_broker
        scorecard_approved = brain_service.scorecard.summary().get("verdict") == "APPROVED"
        in_live_ramp = bool(
            eff_broker != "PAPER"
            and guardrails.graduated_live_ramp
            and guardrails.live_executions_completed < 30
        )
        raw_entry = round(req.entry_price or live_price, spec.decimals)
        atr_hint = resolve_live_atr(spec.symbol) or max(raw_entry * 0.0025, spec.pip_size * 15.0)
        default_sl_dist = max(atr_hint * 1.35, spec.pip_size * 5.0)
        eff_sl = (
            float(req.stop_loss)
            if (req.stop_loss is not None and req.stop_loss > 0)
            else round(
                max(spec.pip_size, raw_entry - default_sl_dist)
                if req.direction == "BUY"
                else raw_entry + default_sl_dist,
                spec.decimals,
            )
        )
        eff_tp1 = (
            float(req.tp1)
            if (req.tp1 is not None and req.tp1 > 0)
            else round(
                raw_entry + abs(raw_entry - eff_sl) * 1.65
                if req.direction == "BUY"
                else max(spec.pip_size, raw_entry - abs(raw_entry - eff_sl) * 1.65),
                spec.decimals,
            )
        )
        cost_info = real_cost_model.evaluate_trade_cost(
            spec=spec,
            entry_price=live_price,
            stop_loss=eff_sl,
            tp1_price=eff_tp1,
            utc_hour=datetime.now(timezone.utc).hour,
            atr_val=max(abs(raw_entry - eff_sl), spec.pip_size * 5.0),
        )
        if eff_broker == "PAPER":
            paper_slip = cost_info.spread_px * 0.5 + cost_info.slippage_px
            fill_price = round(live_price + paper_slip if req.direction == "BUY" else max(spec.pip_size, live_price - paper_slip), spec.decimals)
        else:
            fill_price = live_price
        entry = round(req.entry_price or fill_price, spec.decimals) if eff_broker != "PAPER" else fill_price

        is_manual_override = req.leverage is not None and not is_auto and not in_live_ramp
        base_risk = float(req.risk_pct) if (req.risk_pct is not None and not is_auto) else guardrails.max_risk_per_trade_pct
        eff_risk_pct = min(base_risk, 0.50) if (in_live_ramp or (is_auto and not scorecard_approved)) else base_risk
        eff_max_lev = guardrails.max_leverage if is_manual_override else (
            min(guardrails.max_leverage, 5) if (in_live_ramp or not scorecard_approved) else guardrails.max_leverage
        )

        from app.market.lots import get_lot_meta, normalize_lot, usd_budget_to_lots_and_units

        lot_meta = get_lot_meta(spec.symbol)
        pure_usd_sizing: dict[str, float] | None = None
        if req.lot_size is not None and req.lot_size > 0:
            qty = normalize_lot(spec.symbol, float(req.lot_size), allow_micro_sim=(eff_broker == "PAPER"))
        elif req.quantity_override is not None and req.quantity_override > 0:
            qty = float(req.quantity_override)
        elif req.budget_usd is not None and req.budget_usd >= 1.0 and req.risk_pct is None:
            for_live_mt5 = bool(eff_broker == "XM_MT5" and live_orders_enabled())
            pure_lev = (
                float(min(int(req.leverage), eff_max_lev))
                if (req.leverage is not None and int(req.leverage) <= 20)
                else float(min(eff_max_lev, 3))
            )
            pure_usd_sizing = usd_budget_to_lots_and_units(
                spec.symbol,
                float(req.budget_usd),
                entry,
                leverage=pure_lev,
                for_live_mt5=for_live_mt5,
            )
            qty = pure_usd_sizing["lot_size"]
        else:
            qty = calculate_position_size(
                symbol=spec.symbol,
                equity=float(req.budget_usd) if (req.budget_usd is not None and req.budget_usd >= 1.0) else balance["equity"],
                risk_pct=eff_risk_pct,
                entry_price=entry,
                stop_loss=eff_sl,
            )

        risk = abs(entry - eff_sl)
        tp2 = req.tp2 or (round(entry + risk * 2.5, spec.decimals) if req.direction == "BUY" else round(entry - risk * 2.5, spec.decimals))
        tp3 = req.tp3 or (round(entry + risk * 4.0, spec.decimals) if req.direction == "BUY" else round(entry - risk * 4.0, spec.decimals))
        initial_pnl = self._compute_pnl(spec.symbol, req.direction, qty, entry, live_price)

        eff_mt5_lev = guardrails.mt5_account_leverage
        if req.leverage is not None and spec.asset_class != "CRYPTO" and int(req.leverage) in (100, 200, 500):
            eff_mt5_lev = int(req.leverage)  # type: ignore[assignment]
            chosen_lev: int | None = None
        elif req.leverage is not None:
            chosen_lev = min(int(req.leverage), eff_max_lev)
        elif not is_auto and guardrails.default_leverage_mode != "AUTO":
            chosen_lev = min(int(guardrails.default_leverage_mode), eff_max_lev)
        else:
            chosen_lev = None

        tel = compute_position_telemetry(
            spec=spec,
            direction=req.direction,
            entry_price=entry,
            stop_loss=eff_sl,
            tp2=tp2,
            qty=qty,
            pnl=initial_pnl,
            max_leverage=eff_max_lev,
            requested_leverage=chosen_lev,
            broker_account_leverage=eff_mt5_lev,
            enforce_safe_buffer=(chosen_lev is None or is_auto),
            use_mt5_margin_leverage=(pure_usd_sizing is None),
            account_equity_usd=balance["equity"],
        )
        if pure_usd_sizing is not None and eff_broker == "PAPER":
            from app.execution.leverage import compute_roe_pct

            tel = tel.model_copy(
                update={
                    "notional_size": pure_usd_sizing["notional_usd"],
                    "margin_used": pure_usd_sizing["margin_usd"],
                    "leverage": pure_usd_sizing["leverage"],
                    "effective_leverage": pure_usd_sizing["leverage"],
                    "broker_leverage_ratio": f"{int(pure_usd_sizing['leverage'])}x",
                    "roe_pct": compute_roe_pct(initial_pnl, pure_usd_sizing["margin_usd"]),
                }
            )

        # Log real measured execution latency and expected-vs-actual slippage into RealCostModel
        # Strip simulated half-spread from paper fill so live_slippage_pct does not double-count spread
        if req.entry_price:
            measured_latency_ms = max(0.2, round((time.perf_counter() - t_exec0) * 1000.0, 2))
            if eff_broker == "PAPER":
                slip_actual = (
                    max(spec.pip_size, fill_price - cost_info.spread_px * 0.5)
                    if req.direction == "BUY"
                    else fill_price + cost_info.spread_px * 0.5
                )
            else:
                slip_actual = fill_price
            real_cost_model.record_live_slippage(
                symbol=spec.symbol,
                signal_entry=req.entry_price,
                actual_fill=slip_actual,
                latency_ms=measured_latency_ms,
                spec=spec,
            )
        # Guarded live routing: only when ALLOW_LIVE_BROKER_ORDERS=true; otherwise tracked in Sim mode
        if eff_broker != "PAPER" and live_orders_enabled():
            enc_creds: str | None = None
            if req.account_id:
                try:
                    prof = await brain_service.storage.get_account_profile(req.account_id)
                    enc_creds = str((prof or {}).get("encrypted_credentials") or "") or None
                except Exception:
                    enc_creds = None
            if eff_broker == "XM_MT5":
                live_res = await asyncio.to_thread(
                    place_mt5_order, spec.symbol, req.direction, qty, eff_sl, tp2, enc_creds
                )
            else:
                live_res = await place_ccxt_order(
                    spec.symbol,
                    req.direction,
                    qty,
                    stop_loss=eff_sl,
                    take_profit=tp2,
                    leverage=tel.leverage,
                    encrypted_credentials=enc_creds,
                )
            if not live_res.get("ok"):
                raise ValueError(f"Canlı broker emri reddedildi: {live_res.get('reason') or 'bilinmeyen hata'}")
        if eff_broker != "PAPER":
            guardrails.live_executions_completed += 1
            await self.save_guardrails(guardrails)

        if req.entry_snapshot_json:
            snap_json = req.entry_snapshot_json
        else:
            from app.brain.signal_learner import capture_entry_snapshot

            matched_sig = None
            if req.signal_id:
                try:
                    from app.services import engine_loop as _el

                    matched_sig = _el._style_signal_by_id.get(req.signal_id)
                except Exception:
                    matched_sig = None
            _, snap_json = capture_entry_snapshot(
                symbol=spec.symbol,
                style=matched_sig.style if matched_sig is not None else "INTRADAY",
                direction=req.direction,
                signal=matched_sig,
                confidence=confidence,
                signal_id=req.signal_id,
                engine_key=spec.engine_key,
            )

        pos = TradePosition(
            id=str(uuid.uuid4()),
            signal_id=req.signal_id,
            symbol=spec.symbol,
            direction=req.direction,
            broker=req.broker or guardrails.active_broker,
            quantity=qty,
            entry_price=entry,
            current_price=live_price,
            stop_loss=round(eff_sl, spec.decimals),
            tp1=round(eff_tp1, spec.decimals),
            tp2=round(tp2, spec.decimals),
            tp3=round(tp3, spec.decimals),
            unrealized_pnl=initial_pnl,
            realized_pnl=0.0,
            status="OPEN",
            opened_at=datetime.now(timezone.utc).isoformat(),
            leverage=tel.leverage,
            effective_leverage=tel.effective_leverage,
            broker_leverage_ratio=tel.broker_leverage_ratio,
            margin_used=tel.margin_used,
            notional_size=tel.notional_size,
            liquidation_price=tel.liquidation_price,
            roe_pct=tel.roe_pct,
            account_id=req.account_id,
            initial_quantity=qty,
            initial_stop_loss=round(eff_sl, spec.decimals),
            tp1_hit=False,
            breakeven_armed=False,
            best_price=entry,
            mfe_r=0.0,
            mae_r=0.0,
            entry_snapshot_json=snap_json,
            lot_size=qty,
            contract_size=lot_meta.contract_size,
        )

        conn = await get_db()
        try:
            await conn.execute(
                """
                INSERT INTO trades (
                    id, signal_id, symbol, direction, broker, quantity, entry_price, current_price,
                    stop_loss, tp1, tp2, tp3, unrealized_pnl, realized_pnl, status, close_reason, opened_at, closed_at,
                    leverage, effective_leverage, broker_leverage_ratio, margin_used, notional_size, liquidation_price, roe_pct,
                    account_id, initial_quantity, initial_stop_loss, tp1_hit, breakeven_armed, best_price,
                    mfe_r, mae_r, entry_snapshot_json, lot_size, contract_size
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pos.id,
                    pos.signal_id,
                    pos.symbol,
                    pos.direction,
                    pos.broker,
                    pos.quantity,
                    pos.entry_price,
                    pos.current_price,
                    pos.stop_loss,
                    pos.tp1,
                    pos.tp2,
                    pos.tp3,
                    pos.unrealized_pnl,
                    0.0,
                    "OPEN",
                    None,
                    pos.opened_at,
                    None,
                    pos.leverage,
                    pos.effective_leverage,
                    pos.broker_leverage_ratio,
                    pos.margin_used,
                    pos.notional_size,
                    pos.liquidation_price,
                    pos.roe_pct,
                    pos.account_id,
                    pos.initial_quantity,
                    pos.initial_stop_loss,
                    0,
                    0,
                    pos.best_price,
                    pos.mfe_r,
                    pos.mae_r,
                    pos.entry_snapshot_json,
                    pos.lot_size,
                    pos.contract_size,
                ),
            )
            await conn.commit()
        finally:
            await conn.close()
        self._invalidate_caches()
        try:
            brain_service.scorecard.set_open_forward_count(len(open_pos) + 1)
        except Exception:
            pass
        event_loop_monitor.record_order_latency((time.perf_counter() - t_exec0) * 1000.0)
        return pos

    async def mark_to_market(self, prices: dict[str, float]) -> list[TradePosition]:
        open_pos = await self.list_positions(status="OPEN")
        if not open_pos:
            return []

        balance = await self.get_balance()
        balance_dirty = False
        conn = await get_db()
        updated: list[TradePosition] = []
        closed_events: list[tuple[TradePosition, float, float, float, str]] = []
        tp1_events: list[tuple[TradePosition, float, float, float]] = []
        now = datetime.now(timezone.utc).isoformat()
        try:
            for pos in open_pos:
                px = prices.get(pos.symbol)
                if px is None:
                    updated.append(pos)
                    continue
                spec = get_instrument(pos.symbol)
                is_buy = pos.direction == "BUY"
                if pos.initial_quantity <= 0:
                    pos.initial_quantity = pos.quantity
                if pos.initial_stop_loss <= 0:
                    pos.initial_stop_loss = pos.stop_loss
                if pos.best_price <= 0:
                    pos.best_price = pos.entry_price

                risk_px = max(abs(pos.entry_price - pos.initial_stop_loss), spec.pip_size * 2.0, 1e-9)
                cur_r = ((px - pos.entry_price) / risk_px) if is_buy else ((pos.entry_price - px) / risk_px)
                pos.mfe_r = round(max(float(pos.mfe_r or 0.0), max(0.0, cur_r)), 4)
                pos.mae_r = round(max(float(pos.mae_r or 0.0), max(0.0, -cur_r)), 4)

                hit_sl_pre = (is_buy and px <= pos.stop_loss) or (not is_buy and px >= pos.stop_loss)

                # 1. TP1 touch -> guarded partial scale-out (MIN_NOTIONAL / 0.01 Lot safe) + lock stop at entry ± 0.25R
                if not pos.tp1_hit and not hit_sl_pre and tp1_touched(pos.direction, px, pos.tp1):
                    from app.execution.ccxt_adapter import evaluate_partial_tp1_guard

                    tp1_guard = evaluate_partial_tp1_guard(
                        pos.symbol, pos.quantity, TP1_PARTIAL_FRACTION, px, pos.broker
                    )
                    close_qty = float(tp1_guard["close_qty"]) if tp1_guard["execute_partial"] else 0.0
                    partial_pnl = (
                        self._compute_pnl(pos.symbol, pos.direction, close_qty, pos.entry_price, px)
                        if close_qty > 0
                        else 0.0
                    )
                    if close_qty > 0:
                        pos.quantity = max(0.0, round(pos.quantity - close_qty, 8))
                        pos.realized_pnl = round(pos.realized_pnl + partial_pnl, 2)
                        balance["equity"] = round(balance["equity"] + partial_pnl, 2)
                        balance["daily_pnl"] = round(balance["daily_pnl"] + partial_pnl, 2)
                        balance_dirty = True
                    be_px = breakeven_lock_price(pos.direction, pos.entry_price, pos.initial_stop_loss, spec.decimals)
                    pos.stop_loss = round(ratchet_stop(pos.direction, pos.stop_loss, be_px), spec.decimals)
                    pos.tp1_hit = True
                    pos.breakeven_armed = True
                    pos.best_price = update_best_price(pos.direction, pos.best_price, px)
                    tp1_events.append((pos.model_copy(), px, partial_pnl, close_qty))

                runner_pnl = self._compute_pnl(pos.symbol, pos.direction, pos.quantity, pos.entry_price, px)
                hit_sl = (is_buy and px <= pos.stop_loss) or (not is_buy and px >= pos.stop_loss)
                hit_tp2 = (is_buy and px >= pos.tp2) or (not is_buy and px <= pos.tp2)
                hit_tp3 = (is_buy and px >= pos.tp3) or (not is_buy and px <= pos.tp3)
                fully_scaled = pos.quantity <= 1e-12

                if hit_sl or hit_tp2 or hit_tp3 or fully_scaled:
                    if hit_sl:
                        reason = (
                            "TRAILING_STOP"
                            if pos.tp1_hit
                            else ("BREAKEVEN_STOP" if pos.breakeven_armed else "STOP_LOSS")
                        )
                    elif hit_tp3:
                        reason = "TAKE_PROFIT_3"
                    elif hit_tp2:
                        reason = "TAKE_PROFIT_2"
                    else:
                        reason = "TAKE_PROFIT_1"
                    # Final close: PnL only on the remaining runner qty; total realized = partial + runner
                    total_pnl = round(pos.realized_pnl + runner_pnl, 2)
                    roe = compute_roe_pct(total_pnl, pos.margin_used)
                    balance["equity"] = round(balance["equity"] + runner_pnl, 2)
                    balance["daily_pnl"] = round(balance["daily_pnl"] + runner_pnl, 2)
                    balance_dirty = True
                    pos.current_price = px
                    pos.unrealized_pnl = 0.0
                    pos.realized_pnl = total_pnl
                    pos.roe_pct = roe
                    await conn.execute(
                        """
                        UPDATE trades SET current_price = ?, unrealized_pnl = 0, realized_pnl = ?, roe_pct = ?,
                        status = 'CLOSED', close_reason = ?, closed_at = ?, quantity = ?, stop_loss = ?,
                        initial_quantity = ?, initial_stop_loss = ?, tp1_hit = ?, breakeven_armed = ?, best_price = ?,
                        mfe_r = ?, mae_r = ?
                        WHERE id = ?
                        """,
                        (
                            px, total_pnl, roe, reason, now, pos.quantity, pos.stop_loss,
                            pos.initial_quantity, pos.initial_stop_loss, int(pos.tp1_hit), int(pos.breakeven_armed),
                            pos.best_price, pos.mfe_r, pos.mae_r, pos.id,
                        ),
                    )
                    closed_events.append((pos, px, total_pnl, roe, reason))
                    continue

                # 2. Pre-TP1 Adaptive +0.55R / +0.85R MFE Giveback Protection; Post-TP1 2.2×ATR Chandelier stop
                if pos.tp1_hit:
                    pos.best_price = update_best_price(pos.direction, pos.best_price, px)
                    atr_val = resolve_live_atr(pos.symbol)
                    pos.stop_loss = chandelier_stop(
                        pos.direction, pos.stop_loss, pos.best_price, atr_val, spec.decimals
                    )
                elif pos.mfe_r >= 0.85:
                    be_cand = round(
                        (pos.entry_price + 0.20 * risk_px) if is_buy else (pos.entry_price - 0.20 * risk_px),
                        spec.decimals,
                    )
                    safe_be = (
                        min(be_cand, round(px - spec.pip_size, spec.decimals))
                        if is_buy
                        else max(be_cand, round(px + spec.pip_size, spec.decimals))
                    )
                    pos.stop_loss = round(ratchet_stop(pos.direction, pos.stop_loss, safe_be), spec.decimals)
                    pos.breakeven_armed = True
                elif pos.mfe_r >= 0.55:
                    soft_cand = round(
                        (pos.entry_price - 0.35 * risk_px) if is_buy else (pos.entry_price + 0.35 * risk_px),
                        spec.decimals,
                    )
                    safe_soft = (
                        min(soft_cand, round(px - spec.pip_size, spec.decimals))
                        if is_buy
                        else max(soft_cand, round(px + spec.pip_size, spec.decimals))
                    )
                    pos.stop_loss = round(ratchet_stop(pos.direction, pos.stop_loss, safe_soft), spec.decimals)

                roe = compute_roe_pct(runner_pnl, pos.margin_used)
                pos.current_price = px
                pos.unrealized_pnl = runner_pnl
                pos.roe_pct = roe
                await conn.execute(
                    """
                    UPDATE trades SET current_price = ?, unrealized_pnl = ?, roe_pct = ?, quantity = ?,
                    realized_pnl = ?, stop_loss = ?, initial_quantity = ?, initial_stop_loss = ?,
                    tp1_hit = ?, breakeven_armed = ?, best_price = ?, mfe_r = ?, mae_r = ? WHERE id = ?
                    """,
                    (
                        px, runner_pnl, roe, pos.quantity, pos.realized_pnl, pos.stop_loss,
                        pos.initial_quantity, pos.initial_stop_loss, int(pos.tp1_hit), int(pos.breakeven_armed),
                        pos.best_price, pos.mfe_r, pos.mae_r, pos.id,
                    ),
                )
                updated.append(pos)
            await conn.commit()
        finally:
            await conn.close()

        self._open_cache_db = settings.database_path
        self._open_cache = [p.model_copy() for p in updated]
        if balance_dirty:
            await set_setting("paper_balance", balance)
            self._bal_cache_db = settings.database_path
            self._bal_cache = dict(balance)
        for t_pos, t_px, t_pnl, t_qty in tp1_events:
            await self._on_tp1_partial(t_pos, t_px, t_pnl, t_qty)
        for c_pos, c_px, c_pnl, c_roe, c_reason in closed_events:
            await self._record_forward_close(c_pos, c_px, c_pnl, c_roe, c_reason, now, len(updated))
        return updated

    async def _on_tp1_partial(self, pos: TradePosition, px: float, partial_pnl: float, close_qty: float) -> None:
        """Side effects of a TP1 scale-out: guarded live partial close + Turkish WhatsApp lifecycle push."""
        if close_qty > 0:
            try:
                await route_live_close(pos.broker, pos.symbol, pos.direction, close_qty)
            except Exception:
                logger.debug("Live TP1 partial close failed for %s", pos.symbol, exc_info=True)
        try:
            from app.alerts.formatter import format_whatsapp_tp1_partial

            eff_pct = (
                round((close_qty / max(pos.initial_quantity, 1e-9)) * 100.0, 0)
                if close_qty > 0
                else 0.0
            )
            msg = format_whatsapp_tp1_partial(
                symbol=pos.symbol,
                direction=pos.direction,
                current_price=px,
                new_stop=pos.stop_loss,
                partial_pnl=partial_pnl,
                partial_pct=eff_pct,
                workspace="PRO",
            )
            schedule_lifecycle_whatsapp(pos.symbol, msg, event_id=f"tp1-{pos.id}")
        except Exception:
            logger.debug("TP1 lifecycle message failed for %s", pos.symbol, exc_info=True)

    def live_order_guard(self) -> dict[str, Any]:
        return live_order_guard_status()

    async def close_position(self, position_id: str, reason: str = "MANUAL_CLOSE") -> TradePosition | None:
        conn = await get_db()
        closed_px = 0.0
        runner_pnl = 0.0
        total_pnl = 0.0
        roe = 0.0
        live_close_args: tuple[str, str, str, float] | None = None
        now = datetime.now(timezone.utc).isoformat()
        try:
            cur = await conn.execute("SELECT * FROM trades WHERE id = ?", (position_id,))
            row = await cur.fetchone()
            if not row or row["status"] == "CLOSED":
                return None
            closed_px = float(row["current_price"])
            runner_pnl = float(row["unrealized_pnl"])
            prior_realized = float(row["realized_pnl"] or 0.0)
            # Total realized = already-banked TP1 partial + remaining runner PnL
            total_pnl = round(prior_realized + runner_pnl, 2)
            keys = set(row.keys())
            margin = float(row["margin_used"]) if "margin_used" in keys and row["margin_used"] is not None else 0.0
            roe = compute_roe_pct(total_pnl, margin)
            live_close_args = (str(row["broker"]), str(row["symbol"]), str(row["direction"]), float(row["quantity"]))
            await conn.execute(
                """
                UPDATE trades SET status = 'CLOSED', realized_pnl = ?, unrealized_pnl = 0, roe_pct = ?,
                close_reason = ?, closed_at = ? WHERE id = ?
                """,
                (total_pnl, roe, reason, now, position_id),
            )
            await conn.commit()
        finally:
            await conn.close()

        if live_close_args is not None:
            await route_live_close(*live_close_args)

        balance = await self.get_balance()
        balance["equity"] = round(balance["equity"] + runner_pnl, 2)
        balance["daily_pnl"] = round(balance["daily_pnl"] + runner_pnl, 2)
        await set_setting("paper_balance", balance)
        self._invalidate_caches()

        all_pos = await self.list_positions()
        remaining_open = sum(1 for p in all_pos if p.status == "OPEN")
        closed_pos = next((p for p in all_pos if p.id == position_id), None)
        if closed_pos is not None:
            await self._record_forward_close(closed_pos, closed_px or closed_pos.current_price, total_pnl, roe, reason, now, remaining_open)
        return closed_pos


paper_broker = PaperBroker()
