"""SimulationEngine — zero-risk simulated execution with news-synchronized precision exits.

Exit stack evaluated on every tick (in order):
  1. Stop hit (initial / breakeven / news-tightened / chandelier trailing)
  2. Breaking-news contradiction  -> instant precision exit
  3. News uncertainty or sentiment shift -> stop tightened to 1.0x ATR
  4. 15m structure break (EMA20 + 5-bar swing) -> instant precision exit
  5. Momentum exhaustion (RSI extreme + volume-delta divergence) -> exit runner / lock breakeven
  6. TP1 -> scale out 40%, stop to breakeven
  7. TP2 -> scale out 30%, arm chandelier trailing stop (ATR multiple set by news)
  8. TP3 -> close runner, unless news tailwind allows trailing extension
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import time
import uuid

from app.database import ring_store
from app.execution.guardrails import calculate_position_size
from app.execution.leverage import compute_position_telemetry, compute_roe_pct
from app.execution.paper_broker import paper_broker
from app.market.feed import market_feed
from app.market.indicators import atr, candles_to_df, ema, rsi, volume_delta_zscore
from app.market.instruments import get_instrument
from app.models import InstrumentSpec
from app.simulation.models import (
    BookSummary,
    EquityPoint,
    NewsSyncDecision,
    SimBook,
    SimEvent,
    SimPosition,
)
from app.simulation.news_sync import neutral_decision, news_sync_optimizer

MAX_EVENTS = 250
MAX_CLOSED = 400
MAX_CURVE_POINTS = 4320  # 72h at one point per minute
CURVE_INTERVAL_SEC = 60
MIN_HOLD_FOR_STRUCTURE_EXIT_SEC = 120
TP1_SCALE_FRACTION = 0.40
TP2_SCALE_FRACTION = 0.30
NEWS_SHIFT_TIGHTEN = 0.5


def _iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).isoformat()


@dataclass
class MarketContext:
    atr: float
    ema20: float
    swing_low: float
    swing_high: float
    rsi: float
    delta_z: float
    updated_ts: float
    atr_median: float = 0.0  # median 15m ATR over the last 100 real bars (volatility normalization)


class SimulationEngine:
    def __init__(self) -> None:
        self.books: dict[str, SimBook] = {"MANUAL": SimBook(name="MANUAL"), "TRIAL": SimBook(name="TRIAL")}
        self.contexts: dict[str, MarketContext] = {}
        self.news_cache: dict[tuple[str, str], NewsSyncDecision] = {}
        self.pending_lessons: list[dict] = []

    # ------------------------------------------------------------------ context & news
    async def refresh_context(self, symbol: str) -> MarketContext:
        spec = get_instrument(symbol)
        bars = ring_store.get_candles(spec.symbol, "15m")
        if len(bars) < 30:
            bars = await market_feed.ensure_candles(spec.symbol, "15m")

        def _compute_ctx() -> MarketContext:
            df = candles_to_df(bars)
            atr_series = atr(df, 14)
            return MarketContext(
                atr=max(float(atr_series.iloc[-1]), spec.pip_size),
                ema20=float(ema(df["close"], 20).iloc[-1]),
                swing_low=float(df["low"].iloc[-6:-1].min()),
                swing_high=float(df["high"].iloc[-6:-1].max()),
                rsi=float(rsi(df["close"], 14).iloc[-1]),
                delta_z=float(volume_delta_zscore(df)["delta_zscore"]),
                updated_ts=time.time(),
                atr_median=float(atr_series.iloc[-100:].median()),
            )

        ctx = await asyncio.to_thread(_compute_ctx)
        self.contexts[spec.symbol] = ctx
        return ctx

    async def refresh_contexts(self, symbols: list[str]) -> None:
        for sym in symbols:
            try:
                await self.refresh_context(sym)
            except Exception:
                continue
            await asyncio.sleep(0.01)

    async def news_for(self, symbol: str, direction: str, max_age_sec: float = 10.0) -> NewsSyncDecision:
        key = (symbol, direction)
        cached = self.news_cache.get(key)
        if cached and time.time() - cached.evaluated_ts < max_age_sec:
            return cached
        try:
            decision = await news_sync_optimizer.evaluate(symbol, direction)
        except Exception:
            decision = neutral_decision(symbol, direction)
        self.news_cache[key] = decision
        return decision

    def cached_news(self, symbol: str, direction: str) -> NewsSyncDecision:
        return self.news_cache.get((symbol, direction)) or neutral_decision(symbol, direction)

    # ------------------------------------------------------------------ helpers
    def open_positions(self) -> list[SimPosition]:
        return [p for b in self.books.values() for p in b.positions]

    def _pnl(self, symbol: str, direction: str, qty: float, from_px: float, to_px: float) -> float:
        return paper_broker._compute_pnl(symbol, direction, qty, from_px, to_px)

    def book_unrealized(self, book: SimBook) -> float:
        return round(sum(p.unrealized_pnl for p in book.positions), 2)

    def book_equity(self, book: SimBook) -> float:
        return round(book.balance + self.book_unrealized(book), 2)

    def _event(
        self,
        book: SimBook,
        pos: SimPosition | None,
        kind: str,
        message: str,
        news_weight: float = 0.0,
        news_driven: bool = False,
        pnl: float = 0.0,
    ) -> None:
        book.events.append(
            SimEvent(
                id=uuid.uuid4().hex[:12],
                ts=_iso(),
                book=book.name,
                position_id=pos.id if pos else "",
                symbol=pos.symbol if pos else "SYSTEM",
                kind=kind,  # type: ignore[arg-type]
                message=message,
                news_weight=round(news_weight, 3),
                news_driven=news_driven,
                pnl=round(pnl, 2),
            )
        )
        if len(book.events) > MAX_EVENTS:
            book.events = book.events[-MAX_EVENTS:]

    def system_event(self, book_name: str, kind: str, message: str, news_driven: bool = False) -> None:
        self._event(self.books[book_name], None, kind, message, news_driven=news_driven)

    def _size(
        self,
        spec: InstrumentSpec,
        equity: float,
        entry: float,
        stop: float,
        confidence: int,
        atr_val: float,
        typical_atr: float,
        news_mult: float,
    ) -> tuple[float, float]:
        """Risk scales with confidence (0.5%..1.2%), is normalized by real volatility, then by the news multiplier."""
        conf_factor = min(1.0, max(0.0, (confidence - 60) / 35.0))
        risk_pct = 0.5 + 0.7 * conf_factor
        if typical_atr > 0:
            vol_ratio = atr_val / typical_atr
            vol_adj = min(1.25, max(0.6, 1.0 / max(vol_ratio, 1e-6)))
        else:
            vol_adj = 1.0
        risk_pct = round(min(1.5, max(0.2, risk_pct * vol_adj * news_mult)), 3)
        qty = calculate_position_size(spec.symbol, equity, risk_pct, entry, stop)
        return qty, risk_pct

    # ------------------------------------------------------------------ entries
    async def open_position(
        self,
        book_name: str,
        spec: InstrumentSpec,
        direction: str,
        live_price: float,
        entry_mid: float,
        stop: float,
        tp1: float,
        tp2: float,
        tp3: float,
        confidence: int,
        alpha_score: int,
        news: NewsSyncDecision,
        requested_leverage: int | None = None,
        signal: object | None = None,
        entry_snapshot_json: str | None = None,
    ) -> SimPosition:
        book = self.books[book_name]
        if direction not in ("BUY", "SELL"):
            raise ValueError("Only directional (BUY/SELL) setups can be simulated.")
        if any(p.symbol == spec.symbol for p in book.positions):
            raise ValueError(f"{spec.symbol} already has an open {book_name.lower()} simulation position.")
        if news.force_exit or news.size_multiplier <= 0:
            book.news_blocked_entries += 1
            raise ValueError(f"NewsSyncOptimizer blocked entry: {news.rationale}")

        ctx = self.contexts.get(spec.symbol) or await self.refresh_context(spec.symbol)
        d = 1.0 if direction == "BUY" else -1.0
        dec = spec.decimals
        sl_dist = max(abs(entry_mid - stop), spec.pip_size * 3)
        price = round(live_price, dec)
        new_stop = round(price - d * sl_dist, dec)
        new_tps = [round(price + (tp - entry_mid), dec) for tp in (tp1, tp2, tp3)]
        if any(d * (tp - price) <= 0 for tp in new_tps):
            raise ValueError("Target levels are not on the profit side of the live price.")

        qty, risk_pct = self._size(
            spec, self.book_equity(book), price, new_stop, confidence, ctx.atr, ctx.atr_median, news.size_multiplier
        )
        tel = compute_position_telemetry(
            spec=spec,
            direction=direction,
            entry_price=price,
            stop_loss=new_stop,
            tp2=new_tps[1],
            qty=qty,
            pnl=0.0,
            requested_leverage=requested_leverage,
            enforce_safe_buffer=(requested_leverage is None),
            use_mt5_margin_leverage=True,
            account_equity_usd=self.book_equity(book),
        )
        now = time.time()
        if entry_snapshot_json:
            snap_json = entry_snapshot_json
        else:
            from app.brain.signal_learner import capture_entry_snapshot

            _, snap_json = capture_entry_snapshot(
                symbol=spec.symbol,
                style=getattr(signal, "style", "INTRADAY") if signal is not None else "INTRADAY",
                direction=direction,
                signal=signal,  # type: ignore[arg-type]
                ai_sentiment=news.raw_sentiment,
                confidence=confidence,
                engine_key=spec.engine_key,
            )
        pos = SimPosition(
            id=uuid.uuid4().hex[:12],
            book=book_name,  # type: ignore[arg-type]
            symbol=spec.symbol,
            display_name=spec.display_name,
            asset_class=spec.asset_class,
            direction=direction,  # type: ignore[arg-type]
            decimals=dec,
            data_source=market_feed.data_source(spec.symbol),
            entry_price=price,
            current_price=price,
            initial_qty=qty,
            remaining_qty=qty,
            initial_stop=new_stop,
            stop_loss=new_stop,
            tp1=new_tps[0],
            tp2=new_tps[1],
            tp3=new_tps[2],
            risk_per_unit=sl_dist,
            initial_risk_usd=abs(self._pnl(spec.symbol, direction, qty, price, new_stop)),
            risk_pct=risk_pct,
            atr=ctx.atr,
            confidence=confidence,
            alpha_score=alpha_score,
            tp_extension=news.allow_tp_extension,
            best_price=price,
            news_weight_entry=news.news_weight,
            news_label_entry=news.impact_label,
            news_weight_current=news.news_weight,
            news_label_current=news.impact_label,
            news_size_multiplier=news.size_multiplier,
            opened_at=_iso(now),
            opened_ts=now,
            leverage=tel.leverage,
            effective_leverage=tel.effective_leverage,
            broker_leverage_ratio=tel.broker_leverage_ratio,
            margin_used=tel.margin_used,
            notional_size=tel.notional_size,
            liquidation_price=tel.liquidation_price,
            roe_pct=tel.roe_pct,
            mfe_r=0.0,
            mae_r=0.0,
            entry_snapshot_json=snap_json,
        )
        book.positions.append(pos)
        book.total_entries += 1
        boosted = news.impact_label in ("STRONG_TAILWIND", "TAILWIND")
        if boosted:
            book.news_boosted_entries += 1
        side = "LONG" if direction == "BUY" else "SHORT"
        self._event(
            book,
            pos,
            "ENTRY",
            f"{side} {qty:g} @ {price:.{dec}f} | SL {new_stop:.{dec}f} | risk {risk_pct}% | "
            f"⚡ Kaldıraç: {int(tel.leverage)}x · Teminat: ${tel.margin_used:,.0f} · Likidasyon: {tel.liquidation_price:.{dec}f} | "
            f"haber {news.impact_label.replace('_', ' ').lower()} ({news.news_weight:+.2f})",
            news.news_weight,
            news_driven=news.impact_label != "NEUTRAL",
        )
        return pos

    # ------------------------------------------------------------------ exits
    def _scale_out(self, book: SimBook, pos: SimPosition, fraction: float, price: float, label: str) -> float:
        qty = min(pos.remaining_qty, pos.initial_qty * fraction)
        if qty <= 0:
            return 0.0
        pnl = self._pnl(pos.symbol, pos.direction, qty, pos.entry_price, price)
        pos.remaining_qty = max(0.0, pos.remaining_qty - qty)
        pos.realized_pnl = round(pos.realized_pnl + pnl, 2)
        book.balance = round(book.balance + pnl, 2)
        self._event(
            book,
            pos,
            "SCALE_OUT",
            f"{label}: scaled out {fraction * 100:.0f}% @ {price:.{pos.decimals}f} ({pnl:+,.2f})",
            pos.news_weight_current,
            pnl=pnl,
        )
        return pnl

    def close_position(
        self,
        book: SimBook,
        pos: SimPosition,
        price: float,
        reason: str,
        kind: str,
        news_driven: bool = False,
        message: str | None = None,
    ) -> None:
        if pos.status == "CLOSED":
            return
        qty = pos.remaining_qty
        pnl = self._pnl(pos.symbol, pos.direction, qty, pos.entry_price, price) if qty > 0 else 0.0

        # News-protected profit: value preserved versus the stop that would otherwise have applied
        protected = 0.0
        if qty > 0:
            if reason == "NEWS_TIGHTENED_STOP" and pos.pre_news_stop is not None:
                protected = self._pnl(pos.symbol, pos.direction, qty, pos.pre_news_stop, price)
            elif news_driven:
                protected = self._pnl(pos.symbol, pos.direction, qty, pos.stop_loss, price)
        pos.news_protected_pnl = round(pos.news_protected_pnl + max(0.0, protected), 2)

        now = time.time()
        pos.realized_pnl = round(pos.realized_pnl + pnl, 2)
        book.balance = round(book.balance + pnl, 2)
        pos.remaining_qty = 0.0
        pos.unrealized_pnl = 0.0
        pos.current_price = price
        pos.exit_price = price
        pos.exit_reason = reason
        pos.news_driven_exit = news_driven
        pos.status = "CLOSED"
        pos.closed_at = _iso(now)
        pos.closed_ts = now
        pos.hold_minutes = round((now - pos.opened_ts) / 60.0, 1)
        pos.r_multiple = round(pos.realized_pnl / max(pos.initial_risk_usd, 1e-9), 2)
        pos.roe_pct = compute_roe_pct(pos.realized_pnl, pos.margin_used)

        d_sign = 1.0 if pos.direction == "BUY" else -1.0
        close_exc_r = d_sign * (price - pos.entry_price) / max(pos.risk_per_unit, 1e-12)
        pos.mfe_r = round(max(pos.mfe_r, max(0.0, close_exc_r), max(0.0, pos.r_multiple)), 4)
        pos.mae_r = round(max(pos.mae_r, max(0.0, -close_exc_r), max(0.0, -min(0.0, pos.r_multiple))), 4)

        book.positions = [p for p in book.positions if p.id != pos.id]
        book.closed.append(pos)
        if len(book.closed) > MAX_CLOSED:
            book.closed = book.closed[-MAX_CLOSED:]

        from app.brain.signal_learner import unpack_entry_snapshot

        snap = unpack_entry_snapshot(
            pos.entry_snapshot_json,
            fallback_symbol=pos.symbol,
            fallback_style="INTRADAY",
            fallback_regime="LOW_VOL",
        )
        self.pending_lessons.append(
            {
                "id": f"sim-{pos.id}",
                "symbol": pos.symbol,
                "style": snap["style"],
                "regime": snap["regime"],
                "direction": pos.direction,
                "leverage": pos.leverage,
                "pnl_r": pos.r_multiple,
                "pnl_pct": round(pos.r_multiple * pos.risk_pct, 3),
                "roe_pct": pos.roe_pct,
                "mfe_r": round(pos.mfe_r, 3),
                "mae_r": round(pos.mae_r, 3),
                "atr_ratio": float(snap["atr_ratio"]),
                "adx": float(snap["adx"]),
                "chop": float(snap["chop"]),
                "ewo": float(snap["ewo"]),
                "rsi4": float(snap["rsi4"]),
                "vwap_dist": float(snap["vwap_dist"]),
                "relative_vol": float(snap["relative_vol"]),
                "spread_ratio": float(snap["spread_ratio"]),
                "news_sentiment": float(snap.get("news_sentiment", pos.news_weight_entry)),
                "utc_hour": int(snap["utc_hour"]),
                "htf_alignment": float(snap["htf_alignment"]),
                "outcome": 1 if pos.realized_pnl > 0 else 0,
                "source": f"SIM_{book.name}",
                "trade_source": "SHADOW_LIVE",
                "created_at": pos.closed_at or _iso(),
            }
        )

        self._event(
            book,
            pos,
            kind,
            message
            or f"{reason.replace('_', ' ').title()} @ {price:.{pos.decimals}f} | {pos.realized_pnl:+,.2f} ({pos.r_multiple:+.2f}R · ROE {pos.roe_pct:+.1f}%)",
            pos.news_weight_current,
            news_driven=news_driven,
            pnl=pnl,
        )

    def close_all(self, book_name: str, prices: dict[str, float], reason: str, kind: str) -> None:
        book = self.books[book_name]
        for pos in list(book.positions):
            self.close_position(book, pos, prices.get(pos.symbol, pos.current_price), reason, kind)

    def manage_position(
        self,
        book: SimBook,
        pos: SimPosition,
        price: float,
        ctx: MarketContext | None,
        news: NewsSyncDecision,
        now: float,
    ) -> None:
        if pos.status != "OPEN":
            return
        is_buy = pos.direction == "BUY"
        d = 1.0 if is_buy else -1.0
        dec = pos.decimals
        atr_v = ctx.atr if ctx else pos.atr
        pos.current_price = price
        pos.best_price = max(pos.best_price, price) if is_buy else min(pos.best_price, price)
        exc_r = d * (price - pos.entry_price) / max(pos.risk_per_unit, 1e-12)
        pos.mfe_r = round(max(pos.mfe_r, max(0.0, exc_r)), 4)
        pos.mae_r = round(max(pos.mae_r, max(0.0, -exc_r)), 4)
        pos.news_weight_current = news.news_weight
        pos.news_label_current = news.impact_label

        # 1. Stop
        if d * (price - pos.stop_loss) <= 0:
            if pos.trailing_active:
                reason = "TRAILING_STOP"
            elif pos.news_tightened:
                reason = "NEWS_TIGHTENED_STOP"
            elif pos.breakeven_active:
                reason = "BREAKEVEN_STOP"
            else:
                reason = "STOP_LOSS"
            self.close_position(book, pos, price, reason, "STOP", news_driven=reason == "NEWS_TIGHTENED_STOP")
            return

        # 2. Breaking-news contradiction -> instant precision exit
        if news.force_exit:
            self.close_position(
                book,
                pos,
                price,
                "NEWS_CONTRADICTION_EXIT",
                "PRECISION_EXIT",
                news_driven=True,
                message=f"Instant precision exit — news contradicts trade: {news.headline[:96]}",
            )
            return

        # 3. News uncertainty or adverse sentiment shift -> tighten stop to 1.0x ATR
        shift = pos.news_weight_entry - news.news_weight
        if news.tighten_stop or shift >= NEWS_SHIFT_TIGHTEN:
            tight = round(price - d * atr_v * 1.0, dec)
            improves = d * (tight - pos.stop_loss) > 0
            meaningful = (not pos.news_tightened) or abs(tight - pos.stop_loss) >= atr_v * 0.25
            if improves and meaningful:
                if pos.pre_news_stop is None:
                    pos.pre_news_stop = pos.stop_loss
                if not pos.news_tightened:
                    book.news_tightened_stops += 1
                pos.stop_loss = tight
                pos.news_tightened = True
                self._event(
                    book,
                    pos,
                    "NEWS_TIGHTEN",
                    f"News {news.impact_label.replace('_', ' ').lower()} ({news.news_weight:+.2f}) — stop tightened to {tight:.{dec}f}",
                    news.news_weight,
                    news_driven=True,
                )

        # 4. Structure break -> instant precision exit
        hold = now - pos.opened_ts
        if ctx and hold >= MIN_HOLD_FOR_STRUCTURE_EXIT_SEC:
            broke = (price < ctx.ema20 and price < ctx.swing_low) if is_buy else (price > ctx.ema20 and price > ctx.swing_high)
            if broke:
                self.close_position(
                    book,
                    pos,
                    price,
                    "STRUCTURE_BREAK_EXIT",
                    "PRECISION_EXIT",
                    message="Instant precision exit — 15m structure broke (EMA20 + 5-bar swing)",
                )
                return

        # 5. Momentum exhaustion
        profit_r = d * (price - pos.entry_price) / max(pos.risk_per_unit, 1e-12)
        if ctx and profit_r >= 1.0:
            if is_buy:
                exhausted = (ctx.rsi >= 76 and ctx.delta_z < -0.3) or ctx.rsi >= 82
            else:
                exhausted = (ctx.rsi <= 24 and ctx.delta_z > 0.3) or ctx.rsi <= 18
            if exhausted:
                if pos.stage != "INITIAL":
                    self.close_position(
                        book,
                        pos,
                        price,
                        "MOMENTUM_EXHAUSTION_EXIT",
                        "PRECISION_EXIT",
                        message=f"Precision exit — momentum exhaustion (RSI {ctx.rsi:.0f}, volume-delta divergence)",
                    )
                    return
                if not pos.breakeven_active:
                    be = round(pos.entry_price + d * atr_v * 0.05, dec)
                    if d * (be - pos.stop_loss) > 0:
                        pos.stop_loss = be
                    pos.breakeven_active = True
                    self._event(book, pos, "BREAKEVEN", "Momentum exhaustion — stop moved to breakeven", news.news_weight)

        # 6. TP1 -> scale out 40%, stop to breakeven
        if pos.stage == "INITIAL" and d * (price - pos.tp1) >= 0:
            self._scale_out(book, pos, TP1_SCALE_FRACTION, price, "TP1")
            be = round(pos.entry_price + d * atr_v * 0.05, dec)
            if d * (be - pos.stop_loss) > 0:
                pos.stop_loss = be
            pos.breakeven_active = True
            pos.stage = "TP1_SCALED"
            self._event(book, pos, "BREAKEVEN", f"Stop moved to breakeven {pos.stop_loss:.{dec}f}", news.news_weight)

        # 7. TP2 -> scale out 30%, arm chandelier trailing
        if pos.stage == "TP1_SCALED" and d * (price - pos.tp2) >= 0:
            self._scale_out(book, pos, TP2_SCALE_FRACTION, price, "TP2")
            pos.trailing_active = True
            pos.stage = "TP2_TRAILING"
            pos.tp_extension = news.allow_tp_extension
            self._event(
                book,
                pos,
                "TRAIL",
                f"Chandelier trailing armed at {news.trail_atr_mult:.1f}×ATR for the 30% runner",
                news.news_weight,
                news_driven=news.trail_atr_mult != 2.2,
            )

        # 8. Chandelier trailing stop
        if pos.trailing_active:
            chandelier = round(pos.best_price - d * atr_v * news.trail_atr_mult, dec)
            if d * (chandelier - pos.stop_loss) > 0:
                pos.stop_loss = chandelier
                if pos.last_trail_logged is None or abs(chandelier - pos.last_trail_logged) >= atr_v * 0.5:
                    pos.last_trail_logged = chandelier
                    self._event(book, pos, "TRAIL", f"Trailing stop raised to {chandelier:.{dec}f}", news.news_weight)

        # 9. TP3 -> close runner unless news tailwind allows trailing extension
        if pos.stage == "TP2_TRAILING" and d * (price - pos.tp3) >= 0:
            if news.allow_tp_extension:
                pos.stage = "EXTENDED"
                pos.tp_extension = True
                self._event(
                    book,
                    pos,
                    "TRAIL",
                    "TP3 reached — news tailwind keeps the runner open under the trailing stop",
                    news.news_weight,
                    news_driven=True,
                )
            else:
                self.close_position(book, pos, price, "TP3_TARGET", "TARGET")
                return

        pos.unrealized_pnl = (
            self._pnl(pos.symbol, pos.direction, pos.remaining_qty, pos.entry_price, price) if pos.remaining_qty > 0 else 0.0
        )
        pos.r_multiple = round((pos.realized_pnl + pos.unrealized_pnl) / max(pos.initial_risk_usd, 1e-9), 2)
        pos.roe_pct = compute_roe_pct(pos.realized_pnl + pos.unrealized_pnl, pos.margin_used)

    def on_tick(self, prices: dict[str, float], now: float) -> None:
        for book in self.books.values():
            for pos in list(book.positions):
                px = prices.get(pos.symbol)
                if px is None:
                    continue
                self.manage_position(
                    book, pos, px, self.contexts.get(pos.symbol), self.cached_news(pos.symbol, pos.direction), now
                )
            self._update_drawdown(book)

    # ------------------------------------------------------------------ equity
    def _update_drawdown(self, book: SimBook) -> None:
        eq = self.book_equity(book)
        book.peak_equity = max(book.peak_equity, eq)
        dd = (book.peak_equity - eq) / max(book.peak_equity, 1e-9) * 100.0
        book.max_drawdown_pct = round(max(book.max_drawdown_pct, dd), 3)

    def sample_equity(self, book_name: str, now: float, force: bool = False) -> None:
        book = self.books[book_name]
        if force or now - book.last_curve_ts >= CURVE_INTERVAL_SEC:
            book.equity_curve.append(EquityPoint(t=int(now), equity=self.book_equity(book)))
            if len(book.equity_curve) > MAX_CURVE_POINTS:
                book.equity_curve = book.equity_curve[-MAX_CURVE_POINTS:]
            book.last_curve_ts = now

    def book_summary(self, book_name: str) -> BookSummary:
        book = self.books[book_name]
        equity = self.book_equity(book)
        return BookSummary(
            name=book.name,
            starting_equity=book.starting_equity,
            balance=round(book.balance, 2),
            unrealized_pnl=self.book_unrealized(book),
            equity=equity,
            return_pct=round((equity - book.starting_equity) / book.starting_equity * 100.0, 3),
            open_positions=len(book.positions),
            closed_trades=len(book.closed),
            max_drawdown_pct=round(book.max_drawdown_pct, 2),
        )

    def reset_book(self, book_name: str) -> None:
        self.books[book_name] = SimBook(name=book_name)  # type: ignore[arg-type]
