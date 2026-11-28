"""Simulation service: state snapshots, quick-trade entries, persistence and the 1s background loop."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from app.database import get_setting, set_setting
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.models import AlphaOpportunity
from app.services.engine_loop import (
    _score_single_alpha,
    get_alpha_filter_config,
    get_latest_alpha_snapshot,
    ws_hub,
)
from app.simulation.autonomous_trial import AutonomousTrialEngine
from app.simulation.engine import SimulationEngine
from app.simulation.models import (
    DataMode,
    EquityPoint,
    NewsMeter,
    SimBook,
    SimOpportunity,
    SimPosition,
    SimStateResponse,
    TrialState,
)
from app.simulation.news_sync import classify_news_weight

logger = logging.getLogger("quantum_edge.simulation")

SETTINGS_KEY = "sim_state"
MAX_CURVE_POINTS_OUT = 600
LIVE_EXCLUDE = {"elite_pairs", "standby_pairs", "opportunities", "scorecard", "equity_curves", "recent_closed", "data_mode"}


def _downsample(points: list[EquityPoint], limit: int) -> list[EquityPoint]:
    if len(points) <= limit:
        return points
    step = len(points) / limit
    out = [points[int(i * step)] for i in range(limit - 1)]
    out.append(points[-1])
    return out


class SimulationService:
    def __init__(self) -> None:
        self.sim = SimulationEngine()
        self.trial = AutonomousTrialEngine(self.sim)

    # ------------------------------------------------------------------ persistence
    async def load(self) -> None:
        data = await get_setting(SETTINGS_KEY)
        if not data:
            return
        try:
            for name, raw in data.get("books", {}).items():
                if name in self.sim.books:
                    self.sim.books[name] = SimBook.model_validate(raw)
            if data.get("trial"):
                self.trial.state = TrialState.model_validate(data["trial"])
                if self.trial.state.status == "RUNNING":
                    # Downtime is not counted toward the 72H clock
                    self.trial.state.resumed_ts = time.time()
        except Exception:
            logger.exception("Failed to restore simulation state; starting fresh")

    async def save(self) -> None:
        state = self.trial.state.model_copy()
        if state.status == "RUNNING":
            state = state.model_copy(update={"accumulated_sec": self.trial.elapsed(time.time()), "resumed_ts": None})
            # store as RUNNING with accumulated time so a restart resumes cleanly
            state.status = "RUNNING"
        await set_setting(
            SETTINGS_KEY,
            {
                "books": {name: book.model_dump() for name, book in self.sim.books.items()},
                "trial": state.model_dump(),
            },
        )

    # ------------------------------------------------------------------ market helpers
    def latest_prices(self) -> dict[str, float]:
        return market_feed.latest_prices()

    def _latest_opps(self) -> list[AlphaOpportunity]:
        snap = get_latest_alpha_snapshot()
        return list(snap.opportunities) if snap else []

    def opportunities(self) -> list[SimOpportunity]:
        prices = self.latest_prices()
        items: list[SimOpportunity] = []
        for o in self._latest_opps():
            if o.direction == "NEUTRAL" or not o.trend_lock_passed:
                continue
            news = self.sim.cached_news(o.symbol, o.direction)
            spec = get_instrument(o.symbol)
            items.append(
                SimOpportunity(
                    symbol=o.symbol,
                    display_name=o.display_name,
                    asset_class=o.asset_class,
                    direction=o.direction,
                    decimals=spec.decimals,
                    price=prices.get(o.symbol, o.price),
                    alpha_score=o.alpha_score,
                    rr_ratio=o.rr_ratio,
                    projected_profit_pct=o.projected_profit_pct,
                    entry_low=o.entry_low,
                    entry_high=o.entry_high,
                    stop_loss=o.stop_loss,
                    tp1=o.tp1,
                    tp2=o.tp2,
                    tp3=o.tp3,
                    trend_regime=o.trend_regime,
                    passes_filter=o.passes_filter,
                    news_weight=news.news_weight,
                    news_label=news.impact_label,
                    news_headline=news.headline,
                    ai_catalyst=o.ai_catalyst,
                    data_source=market_feed.data_source(o.symbol),
                    recommended_leverage=o.recommended_leverage,
                    projected_roe_pct=o.projected_roe_pct,
                    liquidation_price=o.liquidation_price,
                    broker_leverage_ratio=o.broker_leverage_ratio,
                )
            )
        items.sort(key=lambda x: (x.passes_filter, x.alpha_score), reverse=True)
        return items[:12]

    def news_meter(self) -> NewsMeter:
        books = list(self.sim.books.values())
        closed = [p for b in books for p in b.closed]
        open_pos = [p for b in books for p in b.positions]
        if open_pos:
            agg = sum(p.news_weight_current for p in open_pos) / len(open_pos)
            source = f"{len(open_pos)} open simulated position(s)"
        elif self.trial.state.elite_pairs:
            elite = self.trial.state.elite_pairs
            agg = sum(p.news_weight for p in elite) / len(elite)
            source = f"{len(elite)} elite pair(s) on watch"
        else:
            agg = 0.0
            source = "No positions or elite pairs yet"

        news_exits = sum(1 for p in closed if p.news_driven_exit)
        tightened = sum(b.news_tightened_stops for b in books)
        boosted = sum(b.news_boosted_entries for b in books)
        blocked = sum(b.news_blocked_entries for b in books)
        entries = sum(b.total_entries for b in books)
        decisions = entries + blocked + len(closed)
        influenced = boosted + blocked + tightened + news_exits
        return NewsMeter(
            aggregate_weight=round(agg, 3),
            label=classify_news_weight(agg, False)["label"],
            source=source,
            news_driven_exits=news_exits,
            total_exits=len(closed),
            news_tightened_stops=tightened,
            news_boosted_entries=boosted,
            news_blocked_entries=blocked,
            news_protected_pnl=round(sum(p.news_protected_pnl for p in closed + open_pos), 2),
            influence_share_pct=round(min(100.0, influenced / decisions * 100.0), 1) if decisions else 0.0,
        )

    def data_mode(self) -> DataMode:
        buckets: dict[str, list[str]] = {
            "LIVE": [],
            "MARKET_CLOSED": [],
            "DELAYED": [],
            "STALE": [],
            "DISCONNECTED": [],
        }
        for s in INSTRUMENTS:
            st_k = market_feed.quote_status(s)[0]
            buckets.setdefault(st_k, []).append(s)
        parts = [f"{len(buckets['LIVE'])} live"]
        if buckets["MARKET_CLOSED"]:
            parts.append(f"{len(buckets['MARKET_CLOSED'])} market closed (weekend)")
        if buckets["DELAYED"]:
            parts.append(f"{len(buckets['DELAYED'])} delayed (not traded by the trial)")
        if buckets["STALE"]:
            parts.append(f"{len(buckets['STALE'])} stale")
        if buckets["DISCONNECTED"]:
            parts.append(f"{len(buckets['DISCONNECTED'])} feed disconnected")
        note = "Real market data only: " + ", ".join(parts) + ". Pairs without a live quote are never traded."
        return DataMode(
            live_symbols=buckets["LIVE"],
            delayed_symbols=buckets["DELAYED"],
            stale_symbols=buckets["MARKET_CLOSED"] + buckets["STALE"],
            disconnected_symbols=buckets["DISCONNECTED"],
            note=note,
        )

    def build_state(self, full: bool = True) -> dict[str, Any]:
        now = time.time()
        events = sorted(
            [e for b in self.sim.books.values() for e in b.events], key=lambda e: e.ts, reverse=True
        )[:40]
        open_positions = sorted(self.sim.open_positions(), key=lambda p: p.opened_ts, reverse=True)
        state = SimStateResponse(
            server_ts_ms=int(now * 1000),
            trial=self.trial.status_view(now),
            books={name: self.sim.book_summary(name) for name in self.sim.books},
            open_positions=open_positions,
            events=events,
            news_meter=self.news_meter(),
        )
        if not full:
            return state.model_dump(exclude=LIVE_EXCLUDE)

        recent_closed = sorted(
            [p for b in self.sim.books.values() for p in b.closed], key=lambda p: p.closed_ts or 0.0, reverse=True
        )[:30]
        state.elite_pairs = self.trial.state.elite_pairs
        state.standby_pairs = self.trial.state.standby_pairs
        state.opportunities = self.opportunities()
        state.scorecard = self.trial.build_scorecard(now)
        state.equity_curves = {
            name: _downsample(book.equity_curve, MAX_CURVE_POINTS_OUT) for name, book in self.sim.books.items()
        }
        state.recent_closed = recent_closed
        state.data_mode = self.data_mode()
        return state.model_dump()

    # ------------------------------------------------------------------ actions
    async def quick_enter(self, symbol: str, leverage: int | None = None) -> SimPosition:
        spec = get_instrument(symbol)
        opp = next((o for o in self._latest_opps() if o.symbol == spec.symbol), None)
        if opp is None or opp.direction == "NEUTRAL":
            opp = await _score_single_alpha(spec.symbol, "15m", await get_alpha_filter_config(), time.time(), persist=False)
        if opp.direction == "NEUTRAL":
            raise ValueError(f"{spec.symbol} has no directional setup right now.")
        if not opp.trend_lock_passed:
            raise ValueError(f"Hard Trend-Lock blocked {spec.symbol}: {opp.trend_lock_label}.")
        tradeable, feed_reason = market_feed.is_tradeable(spec.symbol, allow_delayed=True)
        if not tradeable:
            raise ValueError(f"{spec.symbol} feed is {feed_reason} — simulated entries need a real quote.")
        news = await self.sim.news_for(spec.symbol, opp.direction, max_age_sec=0.0)
        tick = await market_feed.get_latest_tick(spec.symbol)
        return await self.sim.open_position(
            "MANUAL",
            spec,
            opp.direction,
            tick.price,
            (opp.entry_low + opp.entry_high) / 2.0,
            opp.stop_loss,
            opp.tp1,
            opp.tp2,
            opp.tp3,
            opp.signal.confidence,
            opp.alpha_score,
            news,
            requested_leverage=leverage,
            signal=opp.signal,
        )

    def close_position(self, position_id: str) -> SimPosition:
        prices = self.latest_prices()
        for book in self.sim.books.values():
            for pos in book.positions:
                if pos.id == position_id:
                    self.sim.close_position(
                        book, pos, prices.get(pos.symbol, pos.current_price), "MANUAL_CLOSE", "MANUAL_CLOSE"
                    )
                    return pos
        raise KeyError("Open simulated position not found")

    def reset_manual(self) -> None:
        self.sim.reset_book("MANUAL")

    async def start_trial(self) -> None:
        now = time.time()
        was_paused = self.trial.state.status == "PAUSED"
        self.trial.start(now)
        if not was_paused:
            await self.trial.refresh_selection(now)
        await self.trial.run_entries(now)
        await self.save()

    async def pause_trial(self) -> None:
        self.trial.pause(time.time())
        await self.save()

    async def reset_trial(self) -> None:
        self.trial.reset()
        await self.save()

    # ------------------------------------------------------------------ loop helpers
    async def refresh_news(self) -> None:
        pairs = {(p.symbol, p.direction) for p in self.sim.open_positions()}
        pairs |= {(o.symbol, o.direction) for o in self._latest_opps() if o.direction in ("BUY", "SELL")}
        for sym, direction in pairs:
            await self.sim.news_for(sym, direction, max_age_sec=0.0)


sim_service = SimulationService()


async def background_sim_loop() -> None:
    await asyncio.sleep(3.0)
    last_ctx = last_news = last_sel = last_ws = last_save = 0.0
    while True:
        try:
            now = time.time()
            if now - last_ctx >= 15.0:
                last_ctx = now
                await sim_service.sim.refresh_contexts(list(INSTRUMENTS.keys()))
            if now - last_news >= 10.0:
                last_news = now
                await sim_service.refresh_news()
            if now - last_sel >= 30.0:
                last_sel = now
                await sim_service.trial.refresh_selection(now)
                await sim_service.trial.run_entries(now)

            prices = sim_service.latest_prices()
            sim_service.sim.on_tick(prices, now)
            if sim_service.sim.pending_lessons:
                from app.brain.meta_learner import brain_service

                while sim_service.sim.pending_lessons:
                    lsn = sim_service.sim.pending_lessons.pop(0)
                    await brain_service.record_closed_trade_lesson(lsn)
            sim_service.trial.tick(now, prices)
            sim_service.sim.sample_equity("MANUAL", now)
            if sim_service.trial.state.status == "RUNNING":
                sim_service.sim.sample_equity("TRIAL", now)

            if now - last_ws >= 2.0:
                last_ws = now
                await ws_hub.broadcast("sim_update", sim_service.build_state(full=False))
            if now - last_save >= 30.0:
                last_save = now
                await sim_service.save()
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Simulation loop iteration failed")
        await asyncio.sleep(1.0)
