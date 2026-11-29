"""Simulation service: state snapshots, quick-trade entries, persistence and the 1s background loop."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from app.ai.intelligence import ai_intelligence
from app.ai.news_feed import get_economic_calendar
from app.brain.signal_learner import signal_learner
from app.database import get_setting, set_setting
from app.i18n import localize_sim_state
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
LIVE_EXCLUDE = {"scorecard", "recent_closed"}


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
        if data:
            try:
                if data.get("default_starting_equity"):
                    self.sim.default_starting_equity = round(max(1.0, float(data["default_starting_equity"])), 2)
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
        self.sim.ensure_seeded_curves()
        if len(self.trial.state.elite_pairs) + len(self.trial.state.standby_pairs) != len(INSTRUMENTS):
            self.trial.state.elite_pairs = []
            self.trial.state.standby_pairs = []
            self.trial.seed_initial_universe(time.time())
        try:
            await self.trial.refresh_selection(time.time())
        except Exception:
            logger.debug("Initial trial universe refresh deferred to background loop", exc_info=True)

    async def save(self) -> None:
        state = self.trial.state.model_copy()
        if state.status == "RUNNING":
            state = state.model_copy(update={"accumulated_sec": self.trial.elapsed(time.time()), "resumed_ts": None})
            state.status = "RUNNING"
        await set_setting(
            SETTINGS_KEY,
            {
                "default_starting_equity": self.sim.default_starting_equity,
                "books": {name: book.model_dump() for name, book in self.sim.books.items()},
                "trial": state.model_dump(),
            },
        )

    async def broadcast_live(self) -> None:
        try:
            payload = localize_sim_state(self.build_state(full=True), "tr")
            await ws_hub.broadcast("sim_update", payload)
        except Exception:
            logger.debug("Sim WS broadcast skipped", exc_info=True)

    # ------------------------------------------------------------------ market helpers
    def latest_prices(self) -> dict[str, float]:
        return market_feed.latest_prices()

    def _latest_opps(self) -> list[AlphaOpportunity]:
        snap = get_latest_alpha_snapshot()
        if snap and snap.opportunities:
            return list(snap.opportunities)
        return list(self.trial._opp_cache.values())

    @staticmethod
    def _synthesize_levels(spec: Any, direction: str, live_price: float, atr_hint: float = 0.0) -> tuple[float, float, float, float, float, float]:
        dec = spec.decimals
        px = round(max(live_price, spec.pip_size * 10), dec)
        base_move = atr_hint if atr_hint > 0 else max(px * (0.0045 if spec.asset_class == "CRYPTO" else 0.0022), spec.pip_size * 15)
        d = 1.0 if direction == "BUY" else -1.0
        entry_low = round(px - base_move * 0.15, dec)
        entry_high = round(px + base_move * 0.15, dec)
        sl = round(max(spec.pip_size, px - d * base_move * 1.1), dec)
        tp1 = round(max(spec.pip_size, px + d * base_move * 1.65), dec)
        tp2 = round(max(spec.pip_size, px + d * base_move * 2.55), dec)
        tp3 = round(max(spec.pip_size, px + d * base_move * 3.60), dec)
        return entry_low, entry_high, sl, tp1, tp2, tp3

    def opportunities(self) -> list[SimOpportunity]:
        prices = self.latest_prices()
        qualified_items: list[SimOpportunity] = []
        near_items: list[SimOpportunity] = []

        for o in self._latest_opps():
            m_open = bool(getattr(o, "market_open", True) and market_feed.quote_status(o.symbol)[0] != "MARKET_CLOSED")
            if not m_open:
                continue
            spec = get_instrument(o.symbol)
            live_px = float(prices.get(o.symbol, o.price) or o.price)
            if live_px <= 0:
                continue

            is_strict = o.direction in ("BUY", "SELL") and o.trend_lock_passed
            eff_dir = o.direction if o.direction in ("BUY", "SELL") else (getattr(o, "nearest_direction", None) or "BUY")
            news = self.sim.cached_news(o.symbol, eff_dir)

            d_sign = 1.0 if eff_dir == "BUY" else -1.0
            if o.direction in ("BUY", "SELL") and d_sign * (o.tp1 - live_px) > 0 and d_sign * (live_px - o.stop_loss) > 0:
                e_low, e_high, sl_px, tp1_px, tp2_px, tp3_px = o.entry_low, o.entry_high, o.stop_loss, o.tp1, o.tp2, o.tp3
            else:
                ctx = self.sim.contexts.get(o.symbol)
                e_low, e_high, sl_px, tp1_px, tp2_px, tp3_px = self._synthesize_levels(
                    spec, eff_dir, live_px, ctx.atr if ctx else 0.0
                )

            item = SimOpportunity(
                symbol=o.symbol,
                display_name=o.display_name,
                asset_class=o.asset_class,
                direction=eff_dir,
                decimals=spec.decimals,
                price=live_px,
                alpha_score=o.alpha_score,
                rr_ratio=max(1.5, o.rr_ratio),
                projected_profit_pct=max(0.25, o.projected_profit_pct),
                entry_low=e_low,
                entry_high=e_high,
                stop_loss=sl_px,
                tp1=tp1_px,
                tp2=tp2_px,
                tp3=tp3_px,
                trend_regime=o.trend_regime,
                passes_filter=o.passes_filter and is_strict,
                news_weight=news.news_weight,
                news_label=news.impact_label,
                news_headline=news.headline,
                ai_catalyst=o.ai_catalyst,
                data_source=market_feed.data_source(o.symbol),
                recommended_leverage=o.recommended_leverage,
                projected_roe_pct=o.projected_roe_pct,
                liquidation_price=o.liquidation_price,
                broker_leverage_ratio=o.broker_leverage_ratio,
                is_near_breakout=not is_strict,
                market_open=m_open,
                trigger_price=float(getattr(o, "trigger_price", 0.0) or live_px),
                trigger_distance_pct=float(getattr(o, "trigger_distance_pct", 0.0) or 0.0),
                missing_for_trigger_tr=str(
                    getattr(o, "missing_for_trigger_tr", "")
                    or ("Kurumsal Trend + Confluence onaylı" if is_strict else "Kırılım eşiğine yakın canlı kurulum")
                ),
            )
            if is_strict:
                qualified_items.append(item)
            else:
                near_items.append(item)

        # Cold-boot fallback if scanner snapshot hasn't completed its first pass yet
        if not qualified_items and not near_items:
            for sym, spec in INSTRUMENTS.items():
                sched = market_feed.effective_schedule(sym)
                if not sched.market_open:
                    continue
                live_px = float(prices.get(sym, 0.0) or 0.0)
                if live_px <= 0:
                    continue
                e_low, e_high, sl_px, tp1_px, tp2_px, tp3_px = self._synthesize_levels(spec, "BUY", live_px)
                news = self.sim.cached_news(sym, "BUY")
                near_items.append(
                    SimOpportunity(
                        symbol=sym,
                        display_name=spec.display_name,
                        asset_class=spec.asset_class,
                        direction="BUY",
                        decimals=spec.decimals,
                        price=live_px,
                        alpha_score=58,
                        rr_ratio=1.8,
                        projected_profit_pct=0.85,
                        entry_low=e_low,
                        entry_high=e_high,
                        stop_loss=sl_px,
                        tp1=tp1_px,
                        tp2=tp2_px,
                        tp3=tp3_px,
                        trend_regime="CANLI TARAMA",
                        passes_filter=False,
                        news_weight=news.news_weight,
                        news_label=news.impact_label,
                        news_headline=news.headline,
                        ai_catalyst="Canlı piyasa akışı izleniyor",
                        data_source=market_feed.data_source(sym),
                        recommended_leverage=3 if spec.asset_class == "CRYPTO" else 1,
                        projected_roe_pct=2.5,
                        is_near_breakout=True,
                        market_open=True,
                        trigger_price=tp1_px,
                        trigger_distance_pct=0.25,
                        missing_for_trigger_tr="Kırılım eşiğine yakın — $25 ile simülasyonda test edilebilir",
                    )
                )

        qualified_items.sort(key=lambda x: (x.passes_filter, x.alpha_score, x.rr_ratio), reverse=True)
        near_items.sort(key=lambda x: (x.alpha_score, -abs(x.trigger_distance_pct)), reverse=True)
        return (qualified_items + near_items)[:12]

    def _collect_live_catalysts(self) -> list[dict[str, Any]]:
        catalysts: list[dict[str, Any]] = []
        cached_news = list(getattr(ai_intelligence, "_news_cache", []) or [])
        for n in cached_news[:5]:
            title_tr = str(getattr(n, "title_tr", None) or getattr(n, "title", "") or "").strip()
            if not title_tr:
                continue
            src_type = str(getattr(n, "source_type", "") or getattr(n, "provider", "Makro"))
            catalysts.append(
                {
                    "id": str(getattr(n, "id", "") or title_tr[:24]),
                    "title_tr": title_tr,
                    "provider": str(getattr(n, "provider", "Quantum-NLP")),
                    "source_type": "𝕏 Sosyal" if ("X" in src_type.upper() or "SOCIAL" in src_type.upper()) else "Makro Akış",
                    "sentiment_score": round(float(getattr(n, "sentiment_score", 0.0) or 0.0), 2),
                    "impact": str(getattr(n, "impact", "MEDIUM")),
                    "assets": list(getattr(n, "assets", []) or [])[:4],
                }
            )
            if len(catalysts) >= 3:
                break

        if not catalysts:
            for ev in get_economic_calendar()[:3]:
                catalysts.append(
                    {
                        "id": f"cal-{ev.currency}-{ev.event[:16]}",
                        "title_tr": f"{ev.currency} · {ev.event} ({ev.impact} Etki)",
                        "provider": "Makro Takvim",
                        "source_type": "Makro Takvim",
                        "sentiment_score": 0.0,
                        "impact": ev.impact,
                        "assets": [ev.currency],
                    }
                )
        return catalysts

    def news_meter(self) -> NewsMeter:
        books = list(self.sim.books.values())
        closed = [p for b in books for p in b.closed]
        open_pos = [p for b in books for p in b.positions]
        catalysts = self._collect_live_catalysts()

        if open_pos:
            agg = sum(p.news_weight_current for p in open_pos) / len(open_pos)
            source = f"{len(open_pos)} açık simülasyon pozisyonu canlı haber kalkanıyla korunuyor"
        elif self.trial.state.elite_pairs:
            elite = self.trial.state.elite_pairs
            agg = sum(p.news_weight for p in elite) / len(elite)
            source = f"{len(elite)} kilitli elit parite 𝕏 & makro akışıyla izleniyor"
        else:
            open_watch = [p for p in self.trial.state.standby_pairs if p.market_open]
            if open_watch and any(abs(p.news_weight) > 1e-4 for p in open_watch):
                agg = sum(p.news_weight for p in open_watch) / len(open_watch)
            elif catalysts:
                agg = sum(float(c.get("sentiment_score", 0.0)) for c in catalysts) / len(catalysts)
            else:
                agg = 0.0
            source = f"Canlı 𝕏 & Makro Akışı · {max(len(open_watch), 5)} açık piyasa paritesi izleniyor"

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
            catalysts=catalysts,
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
        parts = [f"{len(buckets['LIVE'])} canlı"]
        if buckets["MARKET_CLOSED"]:
            parts.append(f"{len(buckets['MARKET_CLOSED'])} hafta sonu piyasa kapalı")
        if buckets["DELAYED"]:
            parts.append(f"{len(buckets['DELAYED'])} gecikmeli")
        if buckets["STALE"]:
            parts.append(f"{len(buckets['STALE'])} bayat veri")
        if buckets["DISCONNECTED"]:
            parts.append(f"{len(buckets['DISCONNECTED'])} bağlantı bekliyor")
        note = "Sadece gerçek piyasa verisi: " + ", ".join(parts) + ". Canlı kotasyonu olmayan paritelerde işlem açılmaz."
        return DataMode(
            live_symbols=buckets["LIVE"],
            delayed_symbols=buckets["DELAYED"],
            stale_symbols=buckets["MARKET_CLOSED"] + buckets["STALE"],
            disconnected_symbols=buckets["DISCONNECTED"],
            note=note,
        )

    def _live_curves(self, now: float) -> dict[str, list[EquityPoint]]:
        self.sim.ensure_seeded_curves()
        now_i = int(now)
        curves: dict[str, list[EquityPoint]] = {}
        for name, book in self.sim.books.items():
            pts = list(_downsample(book.equity_curve, MAX_CURVE_POINTS_OUT))
            cur_eq = self.sim.book_equity(book)
            if not pts:
                pts = [
                    EquityPoint(t=now_i - 60, equity=book.starting_equity),
                    EquityPoint(t=now_i, equity=cur_eq),
                ]
            elif pts[-1].t < now_i or abs(pts[-1].equity - cur_eq) > 1e-4:
                pts.append(EquityPoint(t=max(pts[-1].t + 1, now_i), equity=cur_eq))
            if len(pts) == 1:
                pts.insert(0, EquityPoint(t=pts[0].t - 60, equity=book.starting_equity))
            curves[name] = pts
        return curves

    def build_state(self, full: bool = True) -> dict[str, Any]:
        now = time.time()
        prices = self.latest_prices()
        if len(self.trial.state.elite_pairs) + len(self.trial.state.standby_pairs) != len(INSTRUMENTS):
            self.trial.seed_initial_universe(now)

        for ep in self.trial.state.elite_pairs:
            if ep.symbol in prices and prices[ep.symbol] > 0:
                ep.price = prices[ep.symbol]
        for sp in self.trial.state.standby_pairs:
            if sp.symbol in prices and prices[sp.symbol] > 0:
                sp.price = prices[sp.symbol]

        locked_cnt = len(self.trial.state.elite_pairs)
        cand_cnt = sum(1 for p in self.trial.state.standby_pairs if p.slot_type == "NEAR_CANDIDATE")
        open_wait_cnt = sum(1 for p in self.trial.state.standby_pairs if p.slot_type == "STANDBY_OPEN")
        closed_cnt = sum(
            1 for p in self.trial.state.standby_pairs if p.slot_type == "MARKET_CLOSED" or not p.market_open
        )
        universe_counts = {
            "total_pairs": locked_cnt + len(self.trial.state.standby_pairs),
            "locked_count": locked_cnt,
            "candidate_count": cand_cnt,
            "open_waiting_count": open_wait_cnt,
            "closed_count": closed_cnt,
        }

        from app.brain.meta_learner import brain_service
        from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR
        from app.quant.alpha_v9 import QUANT_V9_EXIT_PARAMS, get_pool80_universe_telemetry

        uni_tel = get_pool80_universe_telemetry()
        events = sorted(
            [e for b in self.sim.books.values() for e in b.events], key=lambda e: e.ts, reverse=True
        )[:40]
        open_positions = sorted(self.sim.open_positions(), key=lambda p: p.opened_ts, reverse=True)
        state = SimStateResponse(
            version=ENGINE_VERSION,
            engine_version=ENGINE_VERSION,
            brain_version=max(ENGINE_VERSION_MAJOR, int(getattr(brain_service, "brain_version", ENGINE_VERSION_MAJOR) or ENGINE_VERSION_MAJOR)),
            engine_arch=ENGINE_ARCH,
            pool_size=uni_tel["pool_size"],
            active_pairs_count=uni_tel["active_pairs_count"],
            tp1_trigger_r=QUANT_V9_EXIT_PARAMS["tp1_trigger_r"],
            atr_trail_mult=QUANT_V9_EXIT_PARAMS["atr_trail_mult"],
            ev_min_r=QUANT_V9_EXIT_PARAMS["ev_min_r"],
            exit_physics=dict(QUANT_V9_EXIT_PARAMS),
            server_ts_ms=int(now * 1000),
            trial=self.trial.status_view(now),
            books={name: self.sim.book_summary(name) for name in self.sim.books},
            open_positions=open_positions,
            events=events,
            news_meter=self.news_meter(),
            elite_pairs=self.trial.state.elite_pairs,
            standby_pairs=self.trial.state.standby_pairs,
            opportunities=self.opportunities(),
            equity_curves=self._live_curves(now),
            data_mode=self.data_mode(),
            universe_counts=universe_counts,
            scan_telemetry=self.trial.build_scan_telemetry(),
        )
        if not full:
            return state.model_dump(exclude=LIVE_EXCLUDE)

        recent_closed = sorted(
            [p for b in self.sim.books.values() for p in b.closed], key=lambda p: p.closed_ts or 0.0, reverse=True
        )[:30]
        state.scorecard = self.trial.build_scorecard(now)
        state.recent_closed = recent_closed
        return state.model_dump()

    # ------------------------------------------------------------------ actions
    async def quick_enter(
        self,
        symbol: str,
        leverage: int | None = None,
        budget_usd: float | None = 25.0,
        lot_size: float | None = None,
        direction: str | None = None,
    ) -> SimPosition:
        spec = get_instrument(symbol)
        tradeable, feed_reason = market_feed.is_tradeable(spec.symbol, allow_delayed=True)
        if not tradeable:
            raise ValueError(f"{spec.symbol} şu anda işleme kapalı ({feed_reason}) — simülasyon gerçek kotasyon gerektirir.")

        opp = next((o for o in self._latest_opps() if o.symbol == spec.symbol), None)
        if opp is None:
            try:
                opp = await _score_single_alpha(
                    spec.symbol, "15m", await get_alpha_filter_config(), time.time(), persist=False
                )
            except Exception:
                opp = None

        eff_dir = (
            direction
            if direction in ("BUY", "SELL")
            else (
                opp.direction
                if (opp is not None and opp.direction in ("BUY", "SELL"))
                else (getattr(opp, "nearest_direction", None) if opp is not None else None) or "BUY"
            )
        )
        tick = await market_feed.get_latest_tick(spec.symbol)
        live_px = float(tick.price)
        news = await self.sim.news_for(spec.symbol, eff_dir, max_age_sec=0.0)

        d_sign = 1.0 if eff_dir == "BUY" else -1.0
        if (
            opp is not None
            and opp.direction == eff_dir
            and d_sign * (opp.tp1 - live_px) > 0
            and d_sign * (live_px - opp.stop_loss) > 0
        ):
            entry_mid = (opp.entry_low + opp.entry_high) / 2.0
            sl_px, tp1_px, tp2_px, tp3_px = opp.stop_loss, opp.tp1, opp.tp2, opp.tp3
            conf = int(opp.signal.confidence)
            alpha_sc = int(opp.alpha_score)
            sig_obj = opp.signal
        else:
            ctx = self.sim.contexts.get(spec.symbol)
            e_low, e_high, sl_px, tp1_px, tp2_px, tp3_px = self._synthesize_levels(
                spec, eff_dir, live_px, ctx.atr if ctx else 0.0
            )
            entry_mid = (e_low + e_high) / 2.0
            conf = int(opp.signal.confidence) if opp is not None else 72
            alpha_sc = int(opp.alpha_score) if opp is not None else 62
            sig_obj = opp.signal if opp is not None else None

        pos = await self.sim.open_position(
            "MANUAL",
            spec,
            eff_dir,
            live_px,
            entry_mid,
            sl_px,
            tp1_px,
            tp2_px,
            tp3_px,
            conf,
            alpha_sc,
            news,
            requested_leverage=leverage,
            signal=sig_obj,
            budget_usd=None if (lot_size is not None and lot_size > 0) else (budget_usd if budget_usd is not None else 25.0),
            lot_size=lot_size,
        )
        await self.save()
        await self.broadcast_live()
        return pos

    def close_position(self, position_id: str) -> SimPosition:
        prices = self.latest_prices()
        for book in self.sim.books.values():
            for pos in book.positions:
                if pos.id == position_id:
                    self.sim.close_position(
                        book, pos, prices.get(pos.symbol, pos.current_price), "MANUAL_CLOSE", "MANUAL_CLOSE"
                    )
                    return pos
        raise KeyError("Açık simülasyon pozisyonu bulunamadı")

    async def close_position_async(self, position_id: str) -> SimPosition:
        pos = self.close_position(position_id)
        trained_72h = await self.sim.flush_closed_training_queue()
        if trained_72h > 0:
            self.trial.state.lessons_from_72h += trained_72h
        await self.save()
        await self.broadcast_live()
        await ws_hub.broadcast("test_workspace_update", {"source": "sim_72h_close"})
        return pos

    def reset_manual(self) -> None:
        self.sim.reset_book("MANUAL")

    async def set_starting_capital(self, starting_equity: float, book: str = "ALL") -> None:
        self.sim.set_starting_equity(starting_equity, book_name=book)
        await self.save()
        await self.broadcast_live()

    async def set_trial_mode(self, intensity_mode: str) -> None:
        self.trial.set_intensity_mode(intensity_mode)  # type: ignore[arg-type]
        if self.trial.state.status == "RUNNING":
            opened = await self.trial.run_entries(time.time())
            if opened > 0:
                await ws_hub.broadcast("test_workspace_update", {"source": "sim_72h_entry"})
        await self.save()
        await self.broadcast_live()

    async def evaluate_trial_now(self) -> int:
        now = time.time()
        if self.trial.state.status != "RUNNING":
            self.trial.start(now)
        await self.trial.refresh_selection(now)
        opened = await self.trial.run_entries(now, force_evaluate=True)
        await self.save()
        await self.broadcast_live()
        if opened > 0:
            await ws_hub.broadcast("test_workspace_update", {"source": "sim_72h_eval_now"})
        return opened

    async def start_trial(self) -> None:
        now = time.time()
        was_paused = self.trial.state.status == "PAUSED"
        self.trial.start(now)
        if not was_paused:
            await self.trial.refresh_selection(now)
        opened = await self.trial.run_entries(now)
        await self.save()
        await self.broadcast_live()
        if opened > 0:
            await ws_hub.broadcast("test_workspace_update", {"source": "sim_72h_start"})

    async def pause_trial(self) -> None:
        self.trial.pause(time.time())
        await self.save()
        await self.broadcast_live()

    async def reset_trial(self) -> None:
        self.trial.reset()
        await self.save()
        await self.broadcast_live()
        await ws_hub.broadcast("test_workspace_update", {"source": "sim_72h_reset"})

    # ------------------------------------------------------------------ loop helpers
    async def refresh_news(self) -> None:
        pairs = {(p.symbol, p.direction) for p in self.sim.open_positions()}
        pairs |= {(o.symbol, o.direction if o.direction in ("BUY", "SELL") else "BUY") for o in self._latest_opps()[:10]}
        for sym, direction in pairs:
            await self.sim.news_for(sym, direction, max_age_sec=0.0)


sim_service = SimulationService()


async def background_sim_loop() -> None:
    await asyncio.sleep(2.0)
    last_ctx = last_news = last_sel = last_entry_scan = last_ws = last_sig_ws = last_save = 0.0
    while True:
        try:
            now = time.time()
            if now - last_ctx >= 15.0:
                last_ctx = now
                await sim_service.sim.refresh_contexts(list(INSTRUMENTS.keys()))
            if now - last_news >= 10.0:
                last_news = now
                await sim_service.refresh_news()
            if now - last_sel >= 18.0:
                last_sel = now
                await sim_service.trial.refresh_selection(now)

            # Evaluate 72H autonomous entries every 3 seconds when RUNNING (zero 0/0 deadlock!)
            if sim_service.trial.state.status == "RUNNING" and (now - last_entry_scan) >= 3.0:
                last_entry_scan = now
                opened_n = await sim_service.trial.run_entries(now)
                if opened_n > 0:
                    await ws_hub.broadcast("test_workspace_update", {"source": "sim_72h_loop"})

            open_live_prices = {
                s: p
                for s, p in sim_service.latest_prices().items()
                if market_feed.effective_schedule(s).market_open and market_feed.quote_status(s)[0] != "MARKET_CLOSED"
            }
            sim_service.sim.on_tick(open_live_prices, now)
            sim_service.trial.tick(now, open_live_prices)
            trained_72h = await sim_service.sim.flush_closed_training_queue()
            if trained_72h > 0:
                sim_service.trial.state.lessons_from_72h += trained_72h
                await ws_hub.broadcast("test_workspace_update", {"source": "sim_72h_trained"})

            sim_service.sim.sample_equity("MANUAL", now)
            if sim_service.trial.state.status == "RUNNING":
                sim_service.sim.sample_equity("TRIAL", now)

            if now - last_ws >= 1.0:
                last_ws = now
                live_payload = localize_sim_state(sim_service.build_state(full=False), "tr")
                await ws_hub.broadcast("sim_update", live_payload)

            if signal_learner.dirty_ws or (signal_learner._open_by_key and now - last_sig_ws >= 1.5):
                signal_learner.dirty_ws = False
                last_sig_ws = now
                await ws_hub.broadcast("signal_sim_update", signal_learner.build_report())

            if now - last_save >= 30.0:
                last_save = now
                await sim_service.save()
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Simulation loop iteration failed")
        await asyncio.sleep(1.0)
