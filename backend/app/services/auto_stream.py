"""Continuous Event-Driven AutoStreamEngine & SignalValidityGuard (Zero-Click Streaming)."""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
import logging
import time
from typing import Any

from app.database import ring_store
from app.execution.paper_broker import paper_broker
from app.i18n import localize_signal
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS
from app.models import ManualOrderRequest, SignalRecord
from app.alerts.dispatcher import dispatch_signal_to_recipients, is_actionable_for_auto_whatsapp
from app.services import engine_loop
from app.services.perf_monitor import event_loop_monitor
from app.strategies.style_analyzers import STYLE_TIMEFRAMES, sort_signals_strict

logger = logging.getLogger("quantum_edge.auto_stream")


class SignalValidityGuard:
    """
    Purges invalid signals in real time (<1s):
      - Feed disconnected or missing live price
      - Stop-Loss or TP2 already hit
      - Chased / missed entries (> 0.35 ATR past entry zone)
      - V-reversal structural invalidation (> 0.85 SL distance past entry band)
      - Style TTL expiration (Scalp 15m, Intraday 90m, Swing 8h)
    """

    @staticmethod
    def is_valid(
        sig: SignalRecord,
        live_price: float | None,
        feed_status: str,
        atr_val: float | None = None,
        now_ts: float | None = None,
    ) -> tuple[bool, str | None]:
        if feed_status == "DISCONNECTED" or live_price is None:
            return False, "FEED_DISCONNECTED"

        sl_dist = abs(((sig.entry_low + sig.entry_high) / 2.0) - sig.stop_loss)
        chase_buf = (atr_val * 0.35) if (atr_val and atr_val > 0) else (sl_dist * 0.40)

        if sig.direction == "BUY":
            if live_price <= sig.stop_loss:
                return False, "STOP_LOSS_HIT"
            if live_price >= sig.tp2:
                return False, "TP2_TARGET_REACHED"
            if sig.entry_high > 0 and live_price > sig.entry_high + chase_buf:
                return False, "CHASED_ENTRY_MISSED"
            if sig.entry_low > 0 and sl_dist > 0 and live_price < sig.entry_low - sl_dist * 0.85:
                return False, "V_REVERSAL_INVALIDATED"
        elif sig.direction == "SELL":
            if live_price >= sig.stop_loss:
                return False, "STOP_LOSS_HIT"
            if live_price <= sig.tp2:
                return False, "TP2_TARGET_REACHED"
            if sig.entry_low > 0 and live_price < sig.entry_low - chase_buf:
                return False, "CHASED_ENTRY_MISSED"
            if sig.entry_high > 0 and sl_dist > 0 and live_price > sig.entry_high + sl_dist * 0.85:
                return False, "V_REVERSAL_INVALIDATED"

        if now_ts is not None and sig.created_at:
            try:
                created_ts = datetime.fromisoformat(sig.created_at.replace("Z", "+00:00")).timestamp()
                ttl = 900.0 if sig.style == "SCALP" else (5400.0 if sig.style == "INTRADAY" else 28800.0)
                if (now_ts - created_ts) > ttl:
                    return False, "SIGNAL_TTL_EXPIRED"
            except Exception:
                pass

        return True, None


class AutoStreamEngine:
    """
    Runs continuous Scalp (1.8s) and Intraday/Swing (7s) evaluations over real cached bars/ticks,
    computes exact signal deltas (SIGNAL_ADDED, SIGNAL_UPDATED, SIGNAL_PURGED, SCORE_CHANGED),
    syncs strict score-sorted caches, and pushes zero-lag WebSocket updates.
    """

    def __init__(self) -> None:
        self.active_signals: dict[tuple[str, str], SignalRecord] = {}
        self.last_heartbeat_ms: int = int(time.time() * 1000)
        self.last_cycle_ms: float = 4.2
        self.last_ws_hydration_ms: float = 2.5
        self.scalp_cycles: int = 0
        self.full_cycles: int = 0
        self.purged_total: int = 0
        self._last_alerted: dict[tuple[str, str], tuple[str, float]] = {}
        self._daily_aplus_execs: tuple[str, int] = ("", 0)
        self._localized_dump_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def seed_from_cache(self) -> None:
        for style in ("SCALP", "INTRADAY", "SWING"):
            for sig in engine_loop._style_signal_cache.get(style, []):
                self.active_signals[(sig.symbol, style)] = sig
        self.last_heartbeat_ms = int(time.time() * 1000)

    def _sync_engine_cache(self) -> dict[str, list[SignalRecord]]:
        buckets: dict[str, list[SignalRecord]] = {"SCALP": [], "INTRADAY": [], "SWING": []}
        for (_sym, st), sig in self.active_signals.items():
            if st in buckets:
                buckets[st].append(sig)
                engine_loop._style_signal_by_id[sig.id] = sig

        for st in ("SCALP", "INTRADAY", "SWING"):
            engine_loop._style_signal_cache[st] = sort_signals_strict(buckets[st])
        engine_loop._style_signal_cache["ALL"] = sort_signals_strict(
            buckets["SCALP"] + buckets["INTRADAY"] + buckets["SWING"]
        )
        engine_loop._style_unavailable = sorted(
            sym for sym in INSTRUMENTS if market_feed.quote_status(sym)[0] == "DISCONNECTED"
        )
        engine_loop._style_cache_updated_at = time.time()
        return engine_loop._style_signal_cache

    def _localized_buckets(self, locale: str = "tr") -> dict[str, list[dict[str, Any]]]:
        if len(self._localized_dump_cache) > 512:
            self._localized_dump_cache.clear()
        by_id: dict[str, dict[str, Any]] = {}
        out: dict[str, list[dict[str, Any]]] = {}
        for st in ("SCALP", "INTRADAY", "SWING"):
            rows: list[dict[str, Any]] = []
            for s in engine_loop._style_signal_cache.get(st, []):
                ckey = (
                    s.id,
                    s.confidence,
                    s.status,
                    s.direction,
                    s.rr_ratio,
                    s.stop_loss,
                    s.tp2,
                    locale,
                )
                dumped = self._localized_dump_cache.get(ckey)
                if dumped is None:
                    dumped = localize_signal(s, locale).model_dump()
                    self._localized_dump_cache[ckey] = dumped
                by_id[f"{s.symbol}:{s.style}"] = dumped
                rows.append(dumped)
            out[st] = rows
        out["ALL"] = [
            by_id.get(f"{s.symbol}:{s.style}") or localize_signal(s, locale).model_dump()
            for s in engine_loop._style_signal_cache.get("ALL", [])
        ]
        return out

    def status_summary(self) -> dict[str, Any]:
        return {
            "active": True,
            "heartbeat_ts_ms": self.last_heartbeat_ms,
            "cycle_ms": self.last_cycle_ms,
            "ws_hydration_ms": self.last_ws_hydration_ms,
            "scalp_cycles": self.scalp_cycles,
            "full_cycles": self.full_cycles,
            "purged_total": self.purged_total,
            "counts": {k: len(v) for k, v in engine_loop._style_signal_cache.items()},
        }

    def build_hydration_payload(self, locale: str = "tr") -> dict[str, Any]:
        from app.brain.signal_learner import signal_learner
        from app.veteran.service import veteran_service

        t0 = time.perf_counter()
        if not self.active_signals and engine_loop._style_signal_cache.get("ALL"):
            self.seed_from_cache()
        buckets = self._localized_buckets(locale)
        hyd_ms = round(max(0.1, (time.perf_counter() - t0) * 1000.0), 2)
        self.last_ws_hydration_ms = hyd_ms
        event_loop_monitor.record_ws_hydration(hyd_ms)
        return {
            "heartbeat_ts_ms": self.last_heartbeat_ms or int(time.time() * 1000),
            "cycle_ms": self.last_cycle_ms,
            "ws_hydration_ms": hyd_ms,
            "cycles": self.scalp_cycles + self.full_cycles,
            "purged_total": self.purged_total,
            "counts": {k: len(v) for k, v in buckets.items()},
            "signals_by_style": buckets,
            "feeds": market_feed.feed_status(),
            "veteran_state": veteran_service.build_state().model_dump(),
            "signal_sim_report": signal_learner.build_report(),
        }

    async def evaluate_styles(
        self,
        styles: tuple[str, ...],
        dispatch_alerts: bool = True,
        persist_all: bool = False,
    ) -> dict[str, Any]:
        t_cycle_start = time.perf_counter()
        now = time.time()
        deltas: list[dict[str, Any]] = []
        latest_prices = market_feed.latest_prices()

        # 1. Validity Guard purge across all existing signals first
        for key, existing in list(self.active_signals.items()):
            sym, st = key
            feed_st, _ = market_feed.quote_status(sym)
            tf = STYLE_TIMEFRAMES.get(st, "15m")
            buf = ring_store.candles.get((sym, tf))
            atr_est: float | None = None
            if buf and len(buf) >= 15:
                atr_est = sum(abs(float(buf[-k]["high"]) - float(buf[-k]["low"])) for k in range(1, 15)) / 14.0
            ok, reason = SignalValidityGuard.is_valid(
                existing,
                latest_prices.get(sym),
                feed_st,
                atr_val=atr_est,
                now_ts=now,
            )
            if not ok:
                self.active_signals.pop(key, None)
                self.purged_total += 1
                deltas.append(
                    {
                        "event": "SIGNAL_PURGED",
                        "key": f"{sym}:{st}",
                        "symbol": sym,
                        "style": st,
                        "reason": reason,
                    }
                )

        # 2. Evaluate requested styles in ONE single vectorized zero-IO batch (with monkeypatch fallback for tests)
        if engine_loop.analyze_pair is engine_loop._ORIGINAL_ANALYZE_PAIR:
            warm_styles = {k[1] for k in engine_loop._fast_batch_eval_cache}
            if all(st in warm_styles for st in styles):
                batch_map = engine_loop.evaluate_styles_batch_sync(styles)
            else:
                batch_map = await asyncio.to_thread(engine_loop.evaluate_styles_batch_sync, styles)
            raw = [batch_map.get((sym, st), RuntimeError("missing")) for st in styles for sym in INSTRUMENTS]
        else:
            async def _bounded_analyze_style(sym: str, st: str):
                async with event_loop_monitor.cpu_semaphore:
                    return await engine_loop.analyze_pair(
                        sym,
                        timeframe=STYLE_TIMEFRAMES[st],
                        persist_if_qualified=False,
                        style=st,
                        include_chart_data=False,
                    )

            tasks = [
                _bounded_analyze_style(sym, st)
                for st in styles
                for sym in INSTRUMENTS
            ]
            raw = await asyncio.gather(*tasks, return_exceptions=True)

        to_persist: list[SignalRecord] = []
        idx = 0
        for st in styles:
            for sym in INSTRUMENTS:
                item = raw[idx]
                idx += 1
                key = (sym, st)
                if isinstance(item, BaseException):
                    if key in self.active_signals:
                        self.active_signals.pop(key, None)
                        self.purged_total += 1
                        deltas.append(
                            {
                                "event": "SIGNAL_PURGED",
                                "key": f"{sym}:{st}",
                                "symbol": sym,
                                "style": st,
                                "reason": "FEED_UNAVAILABLE",
                            }
                        )
                    continue

                sig = item.signal
                ok, reason = SignalValidityGuard.is_valid(sig, item.tick.price, item.tick.status)
                if not ok:
                    if key in self.active_signals:
                        self.active_signals.pop(key, None)
                        self.purged_total += 1
                        deltas.append(
                            {
                                "event": "SIGNAL_PURGED",
                                "key": f"{sym}:{st}",
                                "symbol": sym,
                                "style": st,
                                "reason": reason,
                            }
                        )
                    continue

                prev = self.active_signals.get(key)
                if prev is None:
                    self.active_signals[key] = sig
                    deltas.append(
                        {
                            "event": "SIGNAL_ADDED",
                            "key": f"{sym}:{st}",
                            "symbol": sym,
                            "style": st,
                            "direction": sig.direction,
                            "confidence": sig.confidence,
                        }
                    )
                else:
                    # Lock SignalRecord.id & created_at while same directional setup remains active
                    if prev.direction == sig.direction and sig.direction in ("BUY", "SELL"):
                        prev_entry_mid = (prev.entry_low + prev.entry_high) / 2.0
                        new_entry_mid = (sig.entry_low + sig.entry_high) / 2.0
                        tf_buf = ring_store.candles.get((sym, STYLE_TIMEFRAMES.get(st, "15m")))
                        if tf_buf and len(tf_buf) >= 14:
                            ref_atr = max(
                                sum(abs(float(tf_buf[-k]["high"]) - float(tf_buf[-k]["low"])) for k in range(1, 15)) / 14.0,
                                1e-6,
                            )
                        else:
                            ref_atr = max(abs(prev_entry_mid - prev.stop_loss) / 1.35, 1e-6)
                        newly_upgraded = prev.status in ("NEUTRAL", "BLOCKED") and sig.status == "QUALIFIED"
                        zone_shifted = abs(new_entry_mid - prev_entry_mid) > (1.5 * ref_atr)
                        if not newly_upgraded and not zone_shifted:
                            sig = sig.model_copy(update={"id": prev.id, "created_at": prev.created_at})

                    changed_score = sig.confidence != prev.confidence
                    changed_levels = (
                        sig.direction != prev.direction
                        or sig.stop_loss != prev.stop_loss
                        or sig.tp2 != prev.tp2
                        or sig.rr_ratio != prev.rr_ratio
                        or sig.status != prev.status
                    )
                    if changed_score or changed_levels:
                        self.active_signals[key] = sig
                        deltas.append(
                            {
                                "event": "SCORE_CHANGED" if (changed_score and not changed_levels) else "SIGNAL_UPDATED",
                                "key": f"{sym}:{st}",
                                "symbol": sym,
                                "style": st,
                                "direction": sig.direction,
                                "prev_confidence": prev.confidence,
                                "confidence": sig.confidence,
                            }
                        )
                    else:
                        # Keep both ID and original setup creation timestamp stable on zero-delta ticks
                        self.active_signals[key] = sig

                # Batch SQLite writes instead of 34 separate sequential commits
                if persist_all or (sig.status == "QUALIFIED" and (prev is None or prev.status != "QUALIFIED" or self.active_signals[key].id != prev.id)):
                    to_persist.append(self.active_signals[key])

                # Always-On Approved Signal Simulator (strictly zero-risk simulation, runs for LIVE_FORWARD + OBSERVATION CALIBRATION)
                active_sig = self.active_signals[key]
                if (
                    active_sig.status == "QUALIFIED"
                    and (active_sig.can_execute or active_sig.pair_tier == "OBSERVATION")
                    and item.tick.status == "LIVE"
                    and getattr(item.tick, "market_open", True)
                ):
                    try:
                        from app.brain.signal_learner import signal_learner

                        await signal_learner.on_qualified_signal(
                            sig=active_sig,
                            tick=item.tick,
                            live_features=(item.engine_metrics or {}).get("live_features"),
                            now_ts=now,
                            persist_in_bg=False,
                            mode="CALIBRATION" if active_sig.pair_tier == "OBSERVATION" else "LIVE_FORWARD",
                        )
                    except Exception:
                        logger.exception("SignalSimulatorService auto-entry failed for %s:%s", sym, st)

                # Automatic WhatsApp dispatch & guarded auto-exec on LIVE actionable setups (never NEUTRAL/vetoed)
                if is_actionable_for_auto_whatsapp(active_sig) and dispatch_alerts and item.tick.status == "LIVE":
                    last_alert = self._last_alerted.get(key)
                    if not last_alert or last_alert[0] != active_sig.direction or (now - last_alert[1]) > 2700.0:
                        self._last_alerted[key] = (active_sig.direction, now)
                        try:
                            deliveries = await dispatch_signal_to_recipients(active_sig)
                            await engine_loop.ws_hub.broadcast(
                                "signal_alert",
                                {"signal": localize_signal(active_sig, "tr").model_dump(), "deliveries_count": len(deliveries)},
                            )
                        except Exception:
                            logger.exception("Auto WhatsApp dispatch failed for %s:%s", sym, st)
                        try:
                            from app.brain.meta_learner import brain_service
                            from app.execution.account_autonomy import (
                                account_autonomy_service,
                                evaluate_signal_for_account,
                            )
                            from app.execution.ccxt_adapter import live_orders_enabled

                            pro_accounts = await account_autonomy_service.list_accounts(
                                scope="PRO", ensure_default=False
                            )
                            enabled_accounts = [
                                a
                                for a in pro_accounts
                                if a.get("is_autonomous_enabled") and str(a.get("exchange", "")).upper() != "PAPER"
                            ]

                            guard_now = await paper_broker.get_guardrails()
                            if (
                                not guard_now.kill_switch_active
                                and enabled_accounts
                                and live_orders_enabled()
                                and active_sig.direction in ("BUY", "SELL")
                            ):
                                open_pos_all = await paper_broker.list_positions("OPEN", scope="PRO")
                                is_quar = brain_service.pruner.is_autonomous_blocked(active_sig.symbol)
                                is_focus = brain_service.pruner.is_focus(active_sig.symbol)
                                parity_ok, _ = market_feed.can_autonomous_execute(active_sig.symbol)
                                if (not is_quar) and parity_ok:
                                    entry_mid = (active_sig.entry_low + active_sig.entry_high) / 2.0
                                    for acct in enabled_accounts:
                                        acct_id = str(acct["account_id"])
                                        acct_open = [
                                            p
                                            for p in open_pos_all
                                            if (p.account_id == acct_id or p.account_id is None)
                                        ]
                                        daily_pnl_usd = sum(float(p.unrealized_pnl) for p in acct_open)
                                        dec = evaluate_signal_for_account(
                                            account=acct,
                                            symbol=active_sig.symbol,
                                            style=st,
                                            direction=active_sig.direction,
                                            confidence=active_sig.confidence,
                                            rr_ratio=active_sig.rr_ratio,
                                            entry_price=entry_mid,
                                            stop_loss=active_sig.stop_loss,
                                            tp2=active_sig.tp2,
                                            open_positions=acct_open,
                                            daily_pnl_usd=daily_pnl_usd,
                                            now_ts=now,
                                            last_entry_ts=account_autonomy_service.get_last_entry_ts(
                                                acct_id, active_sig.symbol
                                            ),
                                            is_quarantined=is_quar,
                                            is_focus=is_focus,
                                            news_guard_active=active_sig.news_guard_active,
                                        )
                                        if not dec.allowed or dec.quantity <= 0 or dec.broker_type == "PAPER":
                                            continue
                                        try:
                                            pos = await paper_broker.open_order(
                                                ManualOrderRequest(
                                                    symbol=active_sig.symbol,
                                                    direction=active_sig.direction,
                                                    broker=dec.broker_type,  # type: ignore[arg-type]
                                                    entry_price=entry_mid,
                                                    stop_loss=active_sig.stop_loss,
                                                    tp1=active_sig.tp1,
                                                    tp2=active_sig.tp2,
                                                    tp3=active_sig.tp3,
                                                    signal_id=active_sig.id,
                                                    leverage=max(1, int(round(dec.effective_leverage))),
                                                    account_id=acct_id,
                                                    quantity_override=dec.quantity,
                                                    bypass_legacy_auto_toggle=True,
                                                ),
                                                live_price=item.tick.price,
                                                news_guard_active=active_sig.news_guard_active,
                                                confidence=active_sig.confidence,
                                                is_auto=True,
                                            )
                                            account_autonomy_service.mark_entry_ts(
                                                acct_id, active_sig.symbol, now
                                            )
                                            open_pos_all.append(pos)
                                            await engine_loop.ws_hub.broadcast(
                                                "execution_update", pos.model_dump()
                                            )
                                        except Exception:
                                            logger.exception(
                                                "Pro autonomous order failed for account %s on %s:%s",
                                                acct_id,
                                                active_sig.symbol,
                                                st,
                                            )
                        except Exception:
                            logger.exception("Autonomous execution evaluation failed for %s:%s", sym, st)

        if to_persist:
            engine_loop.enqueue_signals_write(to_persist)

        self._sync_engine_cache()
        self.last_cycle_ms = round(max(0.1, (time.perf_counter() - t_cycle_start) * 1000.0), 2)
        event_loop_monitor.record_signal_cycle(self.last_cycle_ms)
        self.last_heartbeat_ms = int(time.time() * 1000)
        if "SCALP" in styles:
            self.scalp_cycles += 1
        if "INTRADAY" in styles or "SWING" in styles:
            self.full_cycles += 1

        if engine_loop.ws_hub.clients:
            buckets = self._localized_buckets("tr")
        else:
            buckets = {}
        payload = {
            "heartbeat_ts_ms": self.last_heartbeat_ms,
            "cycle_ms": self.last_cycle_ms,
            "cycles": self.scalp_cycles + self.full_cycles,
            "purged_total": self.purged_total,
            "deltas": deltas,
            "counts": {k: len(v) for k, v in engine_loop._style_signal_cache.items()},
            "signals_by_style": buckets,
        }
        if engine_loop.ws_hub.clients:
            await engine_loop.ws_hub.broadcast("signal_delta", payload)
            if deltas:
                await engine_loop.ws_hub.broadcast("styles_delta", payload)
            try:
                from app.brain.signal_learner import signal_learner

                if signal_learner.dirty_ws:
                    signal_learner.dirty_ws = False
                    await engine_loop.ws_hub.broadcast("signal_sim_update", signal_learner.build_report())
            except Exception:
                pass
        return payload

    async def send_hydration(self, ws: Any, locale: str = "tr") -> None:
        from app.utils.fast_json import dumps_str as fast_dumps_str

        t0 = time.perf_counter()
        frame = fast_dumps_str(
            {
                "type": "signal_hydration",
                "server_ts_ms": int(time.time() * 1000),
                "data": self.build_hydration_payload(locale),
            }
        )
        await ws.send_text(frame)
        hyd_ms = round(max(0.1, (time.perf_counter() - t0) * 1000.0), 2)
        self.last_ws_hydration_ms = hyd_ms
        event_loop_monitor.record_ws_hydration(hyd_ms)


auto_stream = AutoStreamEngine()


async def background_scalp_stream_loop() -> None:
    """High-frequency 1.5s Scalp (5m/1m) & SignalValidityGuard zero-lag stream."""
    await asyncio.sleep(2.0)
    while True:
        try:
            await auto_stream.evaluate_styles(("SCALP",), dispatch_alerts=True, persist_all=False)
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Scalp auto-stream cycle failed")
        await asyncio.sleep(1.5)


async def background_htf_stream_loop() -> None:
    """Continuous 6.0s Intraday (15m) + Swing (4H) + Alpha Scanner zero-lag stream."""
    await asyncio.sleep(3.5)
    while True:
        try:
            await auto_stream.evaluate_styles(("INTRADAY", "SWING"), dispatch_alerts=True, persist_all=True)
            await engine_loop.compute_alpha_opportunities(trigger_auto_forward=True)
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("HTF auto-stream cycle failed")
        await asyncio.sleep(6.0)
