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
TP1_SCALE_FRACTION = 0.25
TP2_SCALE_FRACTION = 0.25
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
    def __init__(self, starting_equity: float = 100.0) -> None:
        self.default_starting_equity: float = round(max(1.0, float(starting_equity)), 2)
        self.books: dict[str, SimBook] = {
            "MANUAL": self._make_seeded_book("MANUAL", self.default_starting_equity),
            "TRIAL": self._make_seeded_book("TRIAL", self.default_starting_equity),
        }
        self.contexts: dict[str, MarketContext] = {}
        self.news_cache: dict[tuple[str, str], NewsSyncDecision] = {}
        self.pair_chop_cooldown_until: dict[str, float] = {}
        self.pending_lessons: list[dict] = []
        self.pending_closed_positions: list[tuple[str, SimPosition]] = []

    @staticmethod
    def _estimate_fee_usd(spec: InstrumentSpec, notional_usd: float, fraction: float = 1.0) -> float:
        rate = 0.0008 if spec.asset_class == "CRYPTO" else 0.00035
        return round(max(0.0, float(notional_usd) * rate * max(0.0, min(1.0, fraction))), 4)

    @staticmethod
    def _make_seeded_book(book_name: str, starting_equity: float = 100.0) -> SimBook:
        eq = round(max(1.0, float(starting_equity)), 2)
        now = time.time()
        now_i = int(now)
        return SimBook(
            name=book_name,  # type: ignore[arg-type]
            starting_equity=eq,
            balance=eq,
            peak_equity=eq,
            equity_curve=[
                EquityPoint(t=now_i - 60, equity=eq),
                EquityPoint(t=now_i, equity=eq),
            ],
            last_curve_ts=now,
        )

    def ensure_seeded_curves(self) -> None:
        now = time.time()
        now_i = int(now)
        for book in self.books.values():
            eq_now = self.book_equity(book)
            if len(book.equity_curve) == 0:
                book.equity_curve = [
                    EquityPoint(t=now_i - 60, equity=book.starting_equity),
                    EquityPoint(t=now_i, equity=eq_now),
                ]
                book.last_curve_ts = now
            elif len(book.equity_curve) == 1:
                pt0 = book.equity_curve[0]
                t1 = max(pt0.t + 1, now_i)
                book.equity_curve.append(EquityPoint(t=t1, equity=eq_now))
                book.last_curve_ts = now

    def set_starting_equity(self, starting_equity: float, book_name: str = "ALL") -> None:
        eq = round(max(1.0, float(starting_equity)), 2)
        if book_name == "ALL":
            self.default_starting_equity = eq
            targets = ("MANUAL", "TRIAL")
        else:
            targets = (book_name,)
        now = time.time()
        now_i = int(now)
        for name in targets:
            if name not in self.books:
                continue
            book = self.books[name]
            delta = eq - book.starting_equity
            book.starting_equity = eq
            book.balance = round(max(0.01, book.balance + delta), 2)
            cur_eq = self.book_equity(book)
            book.peak_equity = max(eq, cur_eq)
            book.max_drawdown_pct = round(max(0.0, (book.peak_equity - cur_eq) / max(book.peak_equity, 1e-9) * 100.0), 3)
            book.equity_curve = [
                EquityPoint(t=now_i - 60, equity=eq),
                EquityPoint(t=now_i, equity=cur_eq),
            ]
            book.last_curve_ts = now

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
        budget_usd: float | None = None,
        lot_size: float | None = None,
        regime_mode: str = "TREND",
    ) -> SimPosition:
        book = self.books[book_name]
        if direction not in ("BUY", "SELL"):
            raise ValueError("Yalnızca yönlü (AL/SAT) kurulumlar simüle edilebilir.")
        if any(p.symbol == spec.symbol for p in book.positions):
            raise ValueError(f"{spec.symbol} için zaten açık bir {book_name} simülasyon pozisyonu var.")
        if news.force_exit or news.size_multiplier <= 0:
            book.news_blocked_entries += 1
            raise ValueError(f"Haber Kalkanı girişi engelledi: {news.rationale}")

        if book_name == "TRIAL" and self.pair_chop_cooldown_until.get(spec.symbol, 0.0) > time.time():
            raise ValueError(f"{spec.symbol} 24 saatlik dinamik testere soğuma kalkanında (PF < 0.85 / 3 ardışık SL).")

        ctx = self.contexts.get(spec.symbol) or await self.refresh_context(spec.symbol)
        d = 1.0 if direction == "BUY" else -1.0
        dec = spec.decimals
        sl_dist = max(abs(entry_mid - stop), spec.pip_size * 3)
        price = round(live_price, dec)
        new_stop = round(price - d * sl_dist, dec)
        new_tps = [round(price + (tp - entry_mid), dec) for tp in (tp1, tp2, tp3)]
        if any(d * (tp - price) <= 0 for tp in new_tps) or abs(new_tps[0] - price) < sl_dist * 1.45:
            new_tps = [
                round(price + d * sl_dist * 1.55, dec),
                round(price + d * sl_dist * 2.75, dec),
                round(price + d * sl_dist * 3.60, dec),
            ]

        book_eq = max(self.book_equity(book), 1.0)
        if lot_size is not None and float(lot_size) > 0:
            from app.market.lots import normalize_lot

            qty = normalize_lot(spec.symbol, float(lot_size), allow_micro_sim=True)
            risk_usd_est = abs(self._pnl(spec.symbol, direction, qty, price, new_stop))
            risk_pct = round(max(0.05, (risk_usd_est / book_eq) * 100.0), 3)
        elif budget_usd is not None and float(budget_usd) > 0:
            from app.market.lots import usd_budget_to_lots_and_units

            eff_lev_u = float(requested_leverage) if requested_leverage else (3.0 if spec.asset_class == "CRYPTO" else 20.0)
            sized = usd_budget_to_lots_and_units(
                spec.symbol,
                float(budget_usd),
                price,
                leverage=eff_lev_u,
                for_live_mt5=False,
            )
            qty = max(1e-6, float(sized["lot_size"]))
            risk_usd_est = abs(self._pnl(spec.symbol, direction, qty, price, new_stop))
            risk_pct = round(max(0.05, (risk_usd_est / book_eq) * 100.0), 3)
        else:
            qty, risk_pct = self._size(
                spec, book_eq, price, new_stop, confidence, ctx.atr, ctx.atr_median, news.size_multiplier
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
        est_full_fee = self._estimate_fee_usd(spec, float(tel.notional_size), 1.0)
        init_unreal = round(-est_full_fee, 2)
        init_roe = compute_roe_pct(init_unreal, tel.margin_used)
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
            initial_risk_usd=max(0.05, abs(self._pnl(spec.symbol, direction, qty, price, new_stop)) + est_full_fee),
            risk_pct=risk_pct,
            atr=ctx.atr,
            confidence=confidence,
            alpha_score=alpha_score,
            tp_extension=news.allow_tp_extension,
            best_price=price,
            unrealized_pnl=init_unreal,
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
            roe_pct=init_roe,
            mfe_r=0.0,
            mae_r=0.0,
            entry_snapshot_json=snap_json,
            regime_mode=regime_mode,
            fee_usd=0.0,
        )
        book.positions.append(pos)
        book.total_entries += 1
        boosted = news.impact_label in ("STRONG_TAILWIND", "TAILWIND")
        if boosted:
            book.news_boosted_entries += 1
        side = "AL" if direction == "BUY" else "SAT"
        self._event(
            book,
            pos,
            "ENTRY",
            f"{side} {qty:g} @ {price:.{dec}f} | SL {new_stop:.{dec}f} | risk %{risk_pct} | "
            f"⚡ Kaldıraç: {int(tel.leverage)}x · Teminat: ${tel.margin_used:,.2f} · Likidasyon: {tel.liquidation_price:.{dec}f} | "
            f"haber ({news.news_weight:+.2f})",
            news.news_weight,
            news_driven=news.impact_label != "NEUTRAL",
        )
        return pos

    # ------------------------------------------------------------------ exits
    def _scale_out(self, book: SimBook, pos: SimPosition, fraction: float, price: float, label: str) -> float:
        qty = min(pos.remaining_qty, pos.initial_qty * fraction)
        if qty <= 0:
            return 0.0
        spec = get_instrument(pos.symbol)
        gross = self._pnl(pos.symbol, pos.direction, qty, pos.entry_price, price)
        fee_part = self._estimate_fee_usd(spec, pos.notional_size or (pos.margin_used * max(1.0, pos.leverage)), fraction)
        pnl = round(gross - fee_part, 4)
        pos.fee_usd = round(pos.fee_usd + fee_part, 4)
        pos.remaining_qty = max(0.0, pos.remaining_qty - qty)
        pos.realized_pnl = round(pos.realized_pnl + pnl, 2)
        book.balance = round(book.balance + pnl, 2)
        self._event(
            book,
            pos,
            "SCALE_OUT",
            f"{label}: %{fraction * 100:.0f} kademeli kâr al @ {price:.{pos.decimals}f} (${pnl:+,.2f})",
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
        spec = get_instrument(pos.symbol)
        rem_frac = min(1.0, qty / max(pos.initial_qty, 1e-12)) if qty > 0 else 0.0
        gross = self._pnl(pos.symbol, pos.direction, qty, pos.entry_price, price) if qty > 0 else 0.0
        fee_part = (
            self._estimate_fee_usd(spec, pos.notional_size or (pos.margin_used * max(1.0, pos.leverage)), rem_frac)
            if qty > 0
            else 0.0
        )
        pnl = gross - fee_part
        pos.fee_usd = round(pos.fee_usd + fee_part, 4)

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

        if book.name == "TRIAL":
            sym_closed = [c.r_multiple for c in book.closed if c.symbol == pos.symbol][-5:]
            streak3 = len(sym_closed) >= 3 and all(r < 0 for r in sym_closed[-3:])
            low_pf5 = False
            if len(sym_closed) >= 5:
                gw5 = sum(r for r in sym_closed if r > 0)
                gl5 = abs(sum(r for r in sym_closed if r < 0))
                pf5 = (gw5 / gl5) if gl5 > 1e-6 else (9.99 if gw5 > 0 else 0.0)
                if pf5 < 0.85 and (sum(sym_closed) / 5.0) < -0.15:
                    low_pf5 = True
            if streak3 or low_pf5:
                self.pair_chop_cooldown_until[pos.symbol] = now + 86400.0

        self.pending_closed_positions.append((book.name, pos))
        self._queue_lesson_preview(book.name, pos, reason)

        reason_labels_tr = {
            "TRAILING_STOP": "İz Süren Stop",
            "NEWS_TIGHTENED_STOP": "Haber Korumalı Stop",
            "BREAKEVEN_STOP": "Başa Baş (BE) Stop",
            "STOP_LOSS": "Zarar Kes (SL)",
            "TP3_TARGET": "TP3 Ana Hedef",
            "MANUAL_CLOSE": "Manuel Kapatma",
            "TRIAL_COMPLETE": "72S Deneme Tamamlandı",
        }
        r_lbl = reason_labels_tr.get(reason, reason.replace("_", " ").title())
        self._event(
            book,
            pos,
            kind,
            message
            or f"{r_lbl} @ {price:.{pos.decimals}f} | ${pos.realized_pnl:+,.2f} ({pos.r_multiple:+.2f}R · ROE %{pos.roe_pct:+.1f})",
            pos.news_weight_current,
            news_driven=news_driven,
            pnl=pnl,
        )

    def _queue_lesson_preview(self, book_name: str, pos: SimPosition, reason: str) -> None:
        """Build the 13-feature closed-trade lesson (MFE/MAE as positive R magnitudes) for Brain v8.

        `pending_lessons` is the in-memory audit trail of what the closed-loop learner receives
        (Sim Lab "Son Dersler" + tests); the durable write happens in `flush_closed_training_queue`.
        """
        try:
            from app.brain.signal_learner import unpack_entry_snapshot
            from app.brain.storage import normalize_trade_source

            snap = unpack_entry_snapshot(
                pos.entry_snapshot_json,
                fallback_symbol=pos.symbol,
                fallback_style="SCALP" if pos.regime_mode == "RANGE_SCALP" else "INTRADAY",
                fallback_regime="LOW_VOL" if pos.regime_mode == "RANGE_SCALP" else "STRONG_TREND",
            )
            src = "SIM_TRIAL" if book_name == "TRIAL" else "SIM_MANUAL"
            lesson = {
                "id": f"72h-{pos.id}" if book_name == "TRIAL" else f"sim-{pos.id}",
                "symbol": pos.symbol,
                "style": snap.get("style", "INTRADAY"),
                "regime": snap.get("regime", "LOW_VOL"),
                "direction": pos.direction,
                "leverage": pos.leverage,
                "pnl_r": round(float(pos.r_multiple), 3),
                "roe_pct": float(pos.roe_pct),
                "mfe_r": round(abs(float(pos.mfe_r)), 4),
                "mae_r": round(abs(float(pos.mae_r)), 4),
                "close_reason": reason,
                "outcome": 1 if pos.r_multiple > 0 else 0,
                "source": src,
                "trade_source": normalize_trade_source(None, src),
                "created_at": pos.closed_at or _iso(),
            }
            for feat in (
                "atr_ratio", "adx", "chop", "ewo", "rsi4", "vwap_dist", "relative_vol",
                "spread_ratio", "news_sentiment", "utc_hour", "htf_alignment",
            ):
                if feat in snap:
                    lesson[feat] = snap[feat]
            self.pending_lessons.append(lesson)
            if len(self.pending_lessons) > MAX_CLOSED:
                self.pending_lessons = self.pending_lessons[-MAX_CLOSED:]
        except Exception:
            # A lesson preview must never block a position close
            pass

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
                message=f"Anlık haber çıkışı — ters yönlü şok: {news.headline[:96]}",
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
                    f"Haber kalkanı ({news.news_weight:+.2f}) — stop {tight:.{dec}f} seviyesine sıkılaştırıldı",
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
                    message="Hassas çıkış — 15D piyasa yapısı kırıldı (EMA20 + 5-mum dip/tepe)",
                )
                return

        # 5. Momentum exhaustion (0% premature tightening below +1.40R!)
        profit_r = d * (price - pos.entry_price) / max(pos.risk_per_unit, 1e-12)
        if ctx and profit_r >= 1.40:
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
                        message=f"Hassas çıkış — momentum yorulması (RSI {ctx.rsi:.0f}, hacim-delta uyumsuzluğu)",
                    )
                    return
                if not pos.breakeven_active:
                    be = round(pos.entry_price + d * pos.risk_per_unit * 0.20, dec)
                    if d * (be - pos.stop_loss) > 0:
                        pos.stop_loss = be
                    pos.breakeven_active = True
                    self._event(book, pos, "BREAKEVEN", "Momentum yorulması (+1.40R+) — stop Giriş+0.20R kilitlendi", news.news_weight)

        # 6. Asymmetric Triple-Barrier TP1 (>= +1.40R) -> scale out 30% (60% MR), lock SL -> Entry + 0.20R
        eff_tp1_frac = 0.60 if pos.regime_mode in ("RANGE_SCALP", "MEAN_REVERSION_RANGE") else TP1_SCALE_FRACTION
        if pos.stage == "INITIAL" and (d * (price - pos.tp1) >= 0 or profit_r >= 1.40):
            self._scale_out(book, pos, eff_tp1_frac, price, "TP1")
            be = round(pos.entry_price + d * pos.risk_per_unit * 0.20, dec)
            if d * (be - pos.stop_loss) > 0:
                pos.stop_loss = be
            pos.breakeven_active = True
            pos.stage = "TP1_SCALED"
            self._event(book, pos, "BREAKEVEN", f"Stop Giriş+0.20R kilitlendi: {pos.stop_loss:.{dec}f}", news.news_weight)

        # 7. TP2 -> scale out 25%, arm wide 2.8x ATR chandelier trailing on remaining runner up to 3.5R
        eff_trail_mult = max(2.8, float(news.trail_atr_mult))
        if pos.stage == "TP1_SCALED" and d * (price - pos.tp2) >= 0:
            self._scale_out(book, pos, TP2_SCALE_FRACTION, price, "TP2")
            pos.trailing_active = True
            pos.stage = "TP2_TRAILING"
            pos.tp_extension = news.allow_tp_extension
            self._event(
                book,
                pos,
                "TRAIL",
                f"Kalan runner pozisyon için {eff_trail_mult:.1f}×ATR Chandelier iz süren stop aktif",
                news.news_weight,
                news_driven=news.trail_atr_mult != 2.2,
            )

        # 8. Chandelier trailing stop (2.6x+ ATR)
        if pos.trailing_active:
            chandelier = round(pos.best_price - d * atr_v * eff_trail_mult, dec)
            if d * (chandelier - pos.stop_loss) > 0:
                pos.stop_loss = chandelier
                if pos.last_trail_logged is None or abs(chandelier - pos.last_trail_logged) >= atr_v * 0.5:
                    pos.last_trail_logged = chandelier
                    self._event(book, pos, "TRAIL", f"İz süren stop yükseltildi: {chandelier:.{dec}f}", news.news_weight)

        # 9. TP3 -> close runner unless news tailwind allows trailing extension
        if pos.stage == "TP2_TRAILING" and d * (price - pos.tp3) >= 0:
            if news.allow_tp_extension:
                pos.stage = "EXTENDED"
                pos.tp_extension = True
                self._event(
                    book,
                    pos,
                    "TRAIL",
                    "TP3 aşıldı — olumlu haber rüzgarıyla iz süren stop altında açık tutuluyor",
                    news.news_weight,
                    news_driven=True,
                )
            else:
                self.close_position(book, pos, price, "TP3_TARGET", "TARGET")
                return

        if pos.remaining_qty > 0:
            spec = get_instrument(pos.symbol)
            rem_frac = min(1.0, pos.remaining_qty / max(pos.initial_qty, 1e-12))
            gross_u = self._pnl(pos.symbol, pos.direction, pos.remaining_qty, pos.entry_price, price)
            fee_u = self._estimate_fee_usd(spec, pos.notional_size or (pos.margin_used * max(1.0, pos.leverage)), rem_frac)
            pos.unrealized_pnl = round(gross_u - fee_u, 2)
        else:
            pos.unrealized_pnl = 0.0
        pos.r_multiple = round((pos.realized_pnl + pos.unrealized_pnl) / max(pos.initial_risk_usd, 1e-9), 2)
        pos.roe_pct = compute_roe_pct(pos.realized_pnl + pos.unrealized_pnl, pos.margin_used)

    async def flush_closed_training_queue(self) -> int:
        """Feed 100% of closed 72H & Manual Sim trades into Closed-Loop Brain v8 ML + Bandit + Calibration."""
        if not self.pending_closed_positions:
            return 0
        from app.brain.meta_learner import brain_service
        from app.brain.signal_learner import unpack_entry_snapshot

        trained_n = 0
        while self.pending_closed_positions:
            # Peek (do not pop) so a transient DB error ("database is locked") never silently drops
            # a closed trade from the closed-loop learner; it is retried on the next 1s sim tick.
            book_name, pos = self.pending_closed_positions[0]
            if pos.brain_trained:
                self.pending_closed_positions.pop(0)
                continue
            snap = unpack_entry_snapshot(
                pos.entry_snapshot_json,
                fallback_symbol=pos.symbol,
                fallback_style="SCALP" if pos.regime_mode == "RANGE_SCALP" else "INTRADAY",
                fallback_regime="LOW_VOL" if pos.regime_mode == "RANGE_SCALP" else "STRONG_TREND",
            )
            entry_ctx = {
                **snap,
                "confluence_score": float(max(pos.confidence, pos.alpha_score, 58)),
                "rr_ratio": round(abs(pos.tp2 - pos.entry_price) / max(pos.risk_per_unit, 1e-9), 2),
                "initial_risk_usd": max(0.05, float(pos.initial_risk_usd)),
                "x_news_sentiment": float(pos.news_weight_entry),
            }
            if pos.r_multiple < 0:
                if pos.mfe_r >= 0.40:
                    pathology = "REVERSED_FROM_PROFIT"
                elif float(snap.get("adx", 20.0)) < 18.0:
                    pathology = "FALSE_BREAKOUT_CHOP"
                else:
                    pathology = "STOP_LOSS_HIT"
            elif pos.r_multiple >= 0.75:
                pathology = "CLEAN_TREND_WIN"
            else:
                pathology = "PARTIAL_OR_SCRATCH_WIN"

            trade_payload = {
                "id": f"72h-{pos.id}" if book_name == "TRIAL" else f"sim-{pos.id}",
                "symbol": pos.symbol,
                "direction": pos.direction,
                "strategy_source": "AI_TRADER" if book_name == "TRIAL" else "MANUAL",
                "leverage": pos.leverage,
                "margin_used": max(0.05, pos.margin_used),
                "realized_pnl": pos.realized_pnl,
                "initial_risk_usd": max(0.05, pos.initial_risk_usd),
                "mfe_r": pos.mfe_r,
                "mae_r": abs(pos.mae_r),
            }
            try:
                delta = await brain_service.ingest_closed_test_trade(
                    trade_payload, entry_ctx=entry_ctx, pathology=pathology
                )
            except Exception:
                pos.train_attempts = int(pos.train_attempts or 0) + 1
                if pos.train_attempts >= 5:
                    self.pending_closed_positions.pop(0)  # poison trade: give up after 5 tries
                    pos.brain_trained = True
                break
            self.pending_closed_positions.pop(0)
            pos.brain_trained = True
            pos.ai_lesson_tr = str(delta.get("ai_lesson_tr") or "")
            pos.lesson_id = str(delta.get("lesson_id") or "")
            if book_name == "TRIAL":
                trained_n += 1
        return trained_n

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

    def reset_book(self, book_name: str, starting_equity: float | None = None) -> None:
        eq = (
            float(starting_equity)
            if starting_equity is not None
            else (self.books[book_name].starting_equity if book_name in self.books else self.default_starting_equity)
        )
        self.books[book_name] = self._make_seeded_book(book_name, eq)
