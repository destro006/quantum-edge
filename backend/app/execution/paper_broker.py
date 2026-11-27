"""Realistic Paper Execution Engine with live mark-to-market P&L and TP/SL monitoring."""

from __future__ import annotations

from datetime import datetime, timezone
import time
import uuid

from app.config import settings
from app.brain.cost_model import real_cost_model
from app.services.perf_monitor import event_loop_monitor
from app.database import get_db, get_setting, set_setting
from app.execution.guardrails import calculate_position_size, check_pretrade_guardrails
from app.execution.leverage import (
    compute_position_telemetry,
    compute_roe_pct,
    set_leverage_policy,
)
from app.market.instruments import get_instrument
from app.models import GuardrailsConfig, ManualOrderRequest, TradePosition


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
        bal = await get_setting(
            "paper_balance",
            {"equity": 100000.0, "starting_equity": 100000.0, "daily_pnl": 0.0},
        )
        self._bal_cache_db = db_key
        self._bal_cache = dict(bal)
        return dict(bal)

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
            risk_px = max(abs(pos.entry_price - pos.stop_loss), spec.pip_size * 2.0, 1e-9)
            gross_r = (
                (close_px - pos.entry_price) / risk_px
                if pos.direction == "BUY"
                else (pos.entry_price - close_px) / risk_px
            )
            cost_bd = real_cost_model.evaluate_trade_cost(
                spec=spec,
                entry_price=pos.entry_price,
                stop_loss=pos.stop_loss,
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
            lesson = {
                "id": f"paper-{pos.id}",
                "symbol": pos.symbol,
                "style": "INTRADAY",
                "regime": brain_service.active_pair_regimes.get(pos.symbol, "LOW_VOL"),
                "direction": pos.direction,
                "leverage": pos.leverage,
                "pnl_r": round(pnl_r, 3),
                "gross_r": round(gross_r, 3),
                "pnl_pct": round(pnl_r * 0.5, 3),
                "rr_target": round(rr_target, 2),
                "roe_pct": roe,
                "mfe_r": max(0.0, round(gross_r, 2)),
                "mae_r": max(0.0, round(-min(0.0, pnl_r), 2)),
                "utc_hour": datetime.now(timezone.utc).hour,
                "htf_alignment": 1.0,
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

    async def list_positions(self, status: str | None = None) -> list[TradePosition]:
        db_key = settings.database_path
        if status == "OPEN" and self._open_cache is not None and self._open_cache_db == db_key:
            return [p.model_copy() for p in self._open_cache]
        conn = await get_db()
        try:
            if status:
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
                    )
                )
            if status == "OPEN":
                self._open_cache_db = db_key
                self._open_cache = [p.model_copy() for p in out]
            return out
        finally:
            await conn.close()

    def _compute_pnl(self, symbol: str, direction: str, qty: float, entry: float, price: float) -> float:
        spec = get_instrument(symbol)
        diff = (price - entry) if direction == "BUY" else (entry - price)
        if spec.asset_class == "CRYPTO":
            return round(diff * qty, 2)
        if spec.symbol.endswith("JPY"):
            return round((diff / max(price, 1.0)) * spec.contract_size * qty, 2)
        return round(diff * spec.contract_size * qty, 2)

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
        )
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
        cost_info = real_cost_model.evaluate_trade_cost(
            spec=spec,
            entry_price=live_price,
            stop_loss=req.stop_loss,
            tp1_price=req.tp1,
            utc_hour=datetime.now(timezone.utc).hour,
            atr_val=max(abs(raw_entry - req.stop_loss), spec.pip_size * 5.0),
        )
        if eff_broker == "PAPER":
            paper_slip = cost_info.spread_px * 0.5 + cost_info.slippage_px
            fill_price = round(live_price + paper_slip if req.direction == "BUY" else max(spec.pip_size, live_price - paper_slip), spec.decimals)
        else:
            fill_price = live_price
        entry = round(req.entry_price or fill_price, spec.decimals) if eff_broker != "PAPER" else fill_price

        is_manual_override = req.leverage is not None and not is_auto and not in_live_ramp
        eff_risk_pct = min(guardrails.max_risk_per_trade_pct, 0.50) if (in_live_ramp or not scorecard_approved) else guardrails.max_risk_per_trade_pct
        eff_max_lev = guardrails.max_leverage if is_manual_override else (
            min(guardrails.max_leverage, 5) if (in_live_ramp or not scorecard_approved) else guardrails.max_leverage
        )

        qty = (
            float(req.quantity_override)
            if req.quantity_override is not None and req.quantity_override > 0
            else calculate_position_size(
                symbol=spec.symbol,
                equity=balance["equity"],
                risk_pct=eff_risk_pct,
                entry_price=entry,
                stop_loss=req.stop_loss,
            )
        )

        risk = abs(entry - req.stop_loss)
        tp2 = req.tp2 or (round(entry + risk * 2.5, spec.decimals) if req.direction == "BUY" else round(entry - risk * 2.5, spec.decimals))
        tp3 = req.tp3 or (round(entry + risk * 4.0, spec.decimals) if req.direction == "BUY" else round(entry - risk * 4.0, spec.decimals))
        initial_pnl = self._compute_pnl(spec.symbol, req.direction, qty, entry, live_price)

        if req.leverage is not None:
            chosen_lev: int | None = min(int(req.leverage), eff_max_lev)
        elif not is_auto and guardrails.default_leverage_mode != "AUTO":
            chosen_lev = min(int(guardrails.default_leverage_mode), eff_max_lev)
        else:
            chosen_lev = None

        tel = compute_position_telemetry(
            spec=spec,
            direction=req.direction,
            entry_price=entry,
            stop_loss=req.stop_loss,
            tp2=tp2,
            qty=qty,
            pnl=initial_pnl,
            max_leverage=eff_max_lev,
            requested_leverage=chosen_lev,
            broker_account_leverage=guardrails.mt5_account_leverage,
            enforce_safe_buffer=(chosen_lev is None or is_auto),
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
        if eff_broker != "PAPER":
            guardrails.live_executions_completed += 1
            await self.save_guardrails(guardrails)

        pos = TradePosition(
            id=str(uuid.uuid4()),
            signal_id=req.signal_id,
            symbol=spec.symbol,
            direction=req.direction,
            broker=req.broker or guardrails.active_broker,
            quantity=qty,
            entry_price=entry,
            current_price=live_price,
            stop_loss=round(req.stop_loss, spec.decimals),
            tp1=round(req.tp1, spec.decimals),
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
        )

        conn = await get_db()
        try:
            await conn.execute(
                """
                INSERT INTO trades (
                    id, signal_id, symbol, direction, broker, quantity, entry_price, current_price,
                    stop_loss, tp1, tp2, tp3, unrealized_pnl, realized_pnl, status, close_reason, opened_at, closed_at,
                    leverage, effective_leverage, broker_leverage_ratio, margin_used, notional_size, liquidation_price, roe_pct,
                    account_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        conn = await get_db()
        updated: list[TradePosition] = []
        closed_events: list[tuple[TradePosition, float, float, float, str]] = []
        now = datetime.now(timezone.utc).isoformat()
        try:
            for pos in open_pos:
                px = prices.get(pos.symbol)
                if px is None:
                    updated.append(pos)
                    continue
                pnl = self._compute_pnl(pos.symbol, pos.direction, pos.quantity, pos.entry_price, px)
                roe = compute_roe_pct(pnl, pos.margin_used)

                hit_sl = (pos.direction == "BUY" and px <= pos.stop_loss) or (
                    pos.direction == "SELL" and px >= pos.stop_loss
                )
                hit_tp2 = (pos.direction == "BUY" and px >= pos.tp2) or (
                    pos.direction == "SELL" and px <= pos.tp2
                )
                hit_tp3 = (pos.direction == "BUY" and px >= pos.tp3) or (
                    pos.direction == "SELL" and px <= pos.tp3
                )

                if hit_sl or hit_tp2 or hit_tp3:
                    reason = "STOP_LOSS" if hit_sl else ("TAKE_PROFIT_3" if hit_tp3 else "TAKE_PROFIT_2")
                    balance["equity"] = round(balance["equity"] + pnl, 2)
                    balance["daily_pnl"] = round(balance["daily_pnl"] + pnl, 2)
                    await conn.execute(
                        """
                        UPDATE trades SET current_price = ?, unrealized_pnl = 0, realized_pnl = ?, roe_pct = ?,
                        status = 'CLOSED', close_reason = ?, closed_at = ? WHERE id = ?
                        """,
                        (px, pnl, roe, reason, now, pos.id),
                    )
                    closed_events.append((pos, px, pnl, roe, reason))
                else:
                    pos.current_price = px
                    pos.unrealized_pnl = pnl
                    pos.roe_pct = roe
                    await conn.execute(
                        "UPDATE trades SET current_price = ?, unrealized_pnl = ?, roe_pct = ? WHERE id = ?",
                        (px, pnl, roe, pos.id),
                    )
                    updated.append(pos)
            await conn.commit()
        finally:
            await conn.close()

        self._open_cache_db = settings.database_path
        self._open_cache = [p.model_copy() for p in updated]
        if closed_events:
            await set_setting("paper_balance", balance)
            self._bal_cache_db = settings.database_path
            self._bal_cache = dict(balance)
            for c_pos, c_px, c_pnl, c_roe, c_reason in closed_events:
                await self._record_forward_close(c_pos, c_px, c_pnl, c_roe, c_reason, now, len(updated))
        return updated

    async def close_position(self, position_id: str, reason: str = "MANUAL_CLOSE") -> TradePosition | None:
        conn = await get_db()
        closed_px = 0.0
        pnl = 0.0
        roe = 0.0
        now = datetime.now(timezone.utc).isoformat()
        try:
            cur = await conn.execute("SELECT * FROM trades WHERE id = ?", (position_id,))
            row = await cur.fetchone()
            if not row or row["status"] == "CLOSED":
                return None
            closed_px = float(row["current_price"])
            pnl = float(row["unrealized_pnl"])
            keys = set(row.keys())
            margin = float(row["margin_used"]) if "margin_used" in keys and row["margin_used"] is not None else 0.0
            roe = compute_roe_pct(pnl, margin)
            await conn.execute(
                """
                UPDATE trades SET status = 'CLOSED', realized_pnl = ?, unrealized_pnl = 0, roe_pct = ?,
                close_reason = ?, closed_at = ? WHERE id = ?
                """,
                (pnl, roe, reason, now, position_id),
            )
            await conn.commit()
        finally:
            await conn.close()

        balance = await self.get_balance()
        balance["equity"] = round(balance["equity"] + pnl, 2)
        balance["daily_pnl"] = round(balance["daily_pnl"] + pnl, 2)
        await set_setting("paper_balance", balance)
        self._invalidate_caches()

        all_pos = await self.list_positions()
        remaining_open = sum(1 for p in all_pos if p.status == "OPEN")
        closed_pos = next((p for p in all_pos if p.id == position_id), None)
        if closed_pos is not None:
            await self._record_forward_close(closed_pos, closed_px or closed_pos.current_price, pnl, roe, reason, now, remaining_open)
        return closed_pos


paper_broker = PaperBroker()
