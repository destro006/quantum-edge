"""AutonomousTrialEngine — 72-hour zero-risk self-testing protocol on the Top 10 elite pairs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import time

from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.models import AlphaFilterConfig, AlphaOpportunity
from app.services.engine_loop import _score_single_alpha
from app.simulation.engine import SimulationEngine, _iso
from app.simulation.models import (
    ElitePair,
    NewsSyncDecision,
    PairScore,
    ReadinessCheck,
    Scorecard,
    SimBook,
    SimPosition,
    TrialState,
    TrialStatusView,
)

UNIVERSE_CLASSES = ("CRYPTO", "COMMODITIES", "FOREX")
TRIAL_DURATION_SEC = 72 * 3600
ELITE_ADX_MIN = 22.0
ELITE_CHOP_MAX = 45.0
ELITE_RR_MIN = 2.0
MAX_ELITE_PAIRS = 10
REENTRY_COOLDOWN_SEC = 900

READINESS_MIN_TRADES = 30
READINESS_MIN_WIN_RATE = 55.0
READINESS_MIN_PF = 1.5
READINESS_MAX_DD_PCT = 8.0


def evaluate_elite_criteria(opp: AlphaOpportunity, news: NewsSyncDecision, feed_status: str = "LIVE") -> list[str]:
    """Return the reasons a pair fails the elite gate (empty list = eligible)."""
    reasons: list[str] = []
    if feed_status != "LIVE":
        reasons.append(f"Feed {feed_status.lower()} — trial trades live quotes only")
    if opp.direction == "NEUTRAL":
        reasons.append("No directional setup")
    if not opp.trend_lock_passed:
        reasons.append("Hard Trend-Lock failed")
    if opp.adx <= ELITE_ADX_MIN:
        reasons.append(f"ADX {opp.adx:.1f} ≤ {ELITE_ADX_MIN:.0f}")
    if opp.chop_index >= ELITE_CHOP_MAX:
        reasons.append(f"CHOP {opp.chop_index:.1f} ≥ {ELITE_CHOP_MAX:.0f}")
    if not opp.spread_ok:
        reasons.append("Spread above broker limit")
    if opp.rr_ratio < ELITE_RR_MIN:
        reasons.append(f"R:R 1:{opp.rr_ratio} < 1:{ELITE_RR_MIN}")
    if news.news_weight < 0:
        reasons.append(f"News {news.impact_label.replace('_', ' ').lower()} ({news.news_weight:+.2f})")
    return reasons


def _pair_score(symbol: str, closed: list[SimPosition], open_positions: list[SimPosition]) -> PairScore:
    ordered = sorted(closed, key=lambda p: p.closed_ts or 0.0)
    pnls = [p.realized_pnl for p in ordered]
    wins = sum(1 for x in pnls if x > 0)
    losses = sum(1 for x in pnls if x <= 0)
    gross_profit = sum(x for x in pnls if x > 0)
    gross_loss = -sum(x for x in pnls if x < 0)
    if gross_loss > 0:
        pf = round(gross_profit / gross_loss, 2)
    else:
        pf = 99.0 if gross_profit > 0 else 0.0

    cum = peak = mdd = 0.0
    for x in pnls:
        cum += x
        peak = max(peak, cum)
        mdd = max(mdd, peak - cum)

    realized_closed = sum(pnls)
    realized_open = sum(p.realized_pnl for p in open_positions)
    unrealized = sum(p.unrealized_pnl for p in open_positions)
    holds = [p.hold_minutes for p in ordered]
    return PairScore(
        symbol=symbol,
        trades=len(ordered),
        wins=wins,
        losses=losses,
        win_rate_pct=round(wins / len(ordered) * 100.0, 1) if ordered else 0.0,
        profit_factor=pf,
        net_pnl=round(realized_closed + realized_open + unrealized, 2),
        realized_pnl=round(realized_closed + realized_open, 2),
        unrealized_pnl=round(unrealized, 2),
        max_drawdown_usd=round(mdd, 2),
        avg_hold_minutes=round(sum(holds) / len(holds), 1) if holds else 0.0,
        news_protected_pnl=round(sum(p.news_protected_pnl for p in ordered + open_positions), 2),
        news_exits=sum(1 for p in ordered if p.news_driven_exit),
        open_positions=len(open_positions),
    )


class AutonomousTrialEngine:
    def __init__(self, sim: SimulationEngine) -> None:
        self.sim = sim
        self.state = TrialState(duration_sec=TRIAL_DURATION_SEC)
        self._opp_cache: dict[str, AlphaOpportunity] = {}

    # ------------------------------------------------------------------ clock
    def elapsed(self, now: float) -> float:
        base = self.state.accumulated_sec
        if self.state.status == "RUNNING" and self.state.resumed_ts:
            base += now - self.state.resumed_ts
        return min(base, float(self.state.duration_sec))

    def status_view(self, now: float) -> TrialStatusView:
        elapsed = self.elapsed(now)
        return TrialStatusView(
            status=self.state.status,
            duration_sec=self.state.duration_sec,
            elapsed_sec=round(elapsed, 1),
            remaining_sec=round(max(0.0, self.state.duration_sec - elapsed), 1),
            progress_pct=round(elapsed / self.state.duration_sec * 100.0, 3),
            started_at=self.state.started_at,
            completed_at=self.state.completed_at,
            elite_count=len(self.state.elite_pairs),
            total_entries=self.state.total_entries,
            last_selection_at=_iso(self.state.last_selection_ts) if self.state.last_selection_ts else None,
        )

    def start(self, now: float) -> None:
        if self.state.status == "RUNNING":
            return
        if self.state.status == "PAUSED":
            self.state.status = "RUNNING"
            self.state.resumed_ts = now
            self.sim.system_event("TRIAL", "TRIAL", "72H autonomous trial resumed")
            return
        elite, standby = self.state.elite_pairs, self.state.standby_pairs
        self.sim.books["TRIAL"] = SimBook(name="TRIAL")
        self.state = TrialState(
            status="RUNNING",
            duration_sec=TRIAL_DURATION_SEC,
            started_at=_iso(now),
            resumed_ts=now,
            elite_pairs=elite,
            standby_pairs=standby,
            last_selection_ts=self.state.last_selection_ts,
        )
        self.sim.sample_equity("TRIAL", now, force=True)
        self.sim.system_event("TRIAL", "TRIAL", "72H autonomous trial started on $100,000 simulated capital")

    def pause(self, now: float) -> None:
        if self.state.status != "RUNNING":
            return
        self.state.accumulated_sec = self.elapsed(now)
        self.state.resumed_ts = None
        self.state.status = "PAUSED"
        self.sim.system_event(
            "TRIAL", "TRIAL", "Trial paused — clock and new entries stopped; open positions stay protected"
        )

    def reset(self) -> None:
        elite, standby, last_sel = self.state.elite_pairs, self.state.standby_pairs, self.state.last_selection_ts
        self.sim.books["TRIAL"] = SimBook(name="TRIAL")
        self.state = TrialState(
            duration_sec=TRIAL_DURATION_SEC, elite_pairs=elite, standby_pairs=standby, last_selection_ts=last_sel
        )

    def tick(self, now: float, prices: dict[str, float]) -> None:
        if self.state.status == "RUNNING" and self.elapsed(now) >= self.state.duration_sec:
            self.sim.close_all("TRIAL", prices, "TRIAL_COMPLETE", "TRIAL")
            self.state.accumulated_sec = float(self.state.duration_sec)
            self.state.resumed_ts = None
            self.state.status = "COMPLETED"
            self.state.completed_at = _iso(now)
            self.sim.sample_equity("TRIAL", now, force=True)
            self.sim.system_event("TRIAL", "TRIAL", "72H trial complete — final readiness scorecard locked")

    # ------------------------------------------------------------------ selection
    async def refresh_selection(self, now: float) -> None:
        cfg = AlphaFilterConfig(preset="ACTIVE")
        symbols = [s for s, spec in INSTRUMENTS.items() if spec.asset_class in UNIVERSE_CLASSES]
        results = await asyncio.gather(
            *(_score_single_alpha(s, "15m", cfg, now, persist=False) for s in symbols), return_exceptions=True
        )

        pairs: list[ElitePair] = []
        for opp in results:
            if isinstance(opp, BaseException):
                continue
            self._opp_cache[opp.symbol] = opp
            news = await self.sim.news_for(opp.symbol, opp.direction)
            reasons = evaluate_elite_criteria(opp, news, market_feed.quote_status(opp.symbol)[0])
            spec = get_instrument(opp.symbol)
            pairs.append(
                ElitePair(
                    symbol=opp.symbol,
                    display_name=opp.display_name,
                    asset_class=opp.asset_class,
                    direction=opp.direction,
                    decimals=spec.decimals,
                    alpha_score=opp.alpha_score,
                    adx=opp.adx,
                    chop=opp.chop_index,
                    rr_ratio=opp.rr_ratio,
                    projected_profit_pct=opp.projected_profit_pct,
                    spread_pips=opp.spread_pips,
                    max_spread_pips=opp.max_spread_pips,
                    trend_lock_passed=opp.trend_lock_passed,
                    trend_lock_label=opp.trend_lock_label,
                    news_weight=news.news_weight,
                    news_label=news.impact_label,
                    composite=round(opp.alpha_score + news.entry_priority_boost + min(opp.rr_ratio, 5.0) * 2.0, 2),
                    eligible=not reasons,
                    reasons=reasons,
                    data_source=market_feed.data_source(opp.symbol),
                    price=opp.price,
                )
            )

        eligible = sorted([p for p in pairs if p.eligible], key=lambda p: p.composite, reverse=True)
        elite = eligible[:MAX_ELITE_PAIRS]
        overflow = eligible[MAX_ELITE_PAIRS:]
        for p in overflow:
            p.reasons = [f"Ranked below Top {MAX_ELITE_PAIRS}"]
        standby = overflow + sorted([p for p in pairs if not p.eligible], key=lambda p: p.composite, reverse=True)
        for idx, p in enumerate(elite, start=1):
            p.rank = idx
        for idx, p in enumerate(standby, start=len(elite) + 1):
            p.rank = idx

        self.state.elite_pairs = elite
        self.state.standby_pairs = standby
        self.state.last_selection_ts = now

    async def run_entries(self, now: float) -> None:
        if self.state.status != "RUNNING":
            return
        book = self.sim.books["TRIAL"]
        open_syms = {p.symbol for p in book.positions}
        from app.brain.meta_learner import brain_service
        for ep in self.state.elite_pairs:
            if ep.symbol in open_syms:
                continue
            if brain_service.pruner.is_quarantined(ep.symbol):
                continue
            last_close = max((p.closed_ts or 0.0 for p in book.closed if p.symbol == ep.symbol), default=0.0)
            if now - last_close < REENTRY_COOLDOWN_SEC:
                continue
            opp = self._opp_cache.get(ep.symbol)
            if not opp or opp.direction not in ("BUY", "SELL"):
                continue
            if not market_feed.is_tradeable(ep.symbol, allow_delayed=False)[0]:
                continue
            news = await self.sim.news_for(ep.symbol, opp.direction, max_age_sec=5.0)
            if news.force_exit or news.size_multiplier <= 0:
                book.news_blocked_entries += 1
                self.sim.system_event("TRIAL", "NEWS_BLOCK", f"{ep.symbol} entry blocked — {news.rationale}", news_driven=True)
                continue
            tick = await market_feed.get_latest_tick(ep.symbol)
            spec = get_instrument(ep.symbol)
            try:
                await self.sim.open_position(
                    "TRIAL",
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
                    signal=opp.signal,
                )
            except ValueError:
                continue
            self.state.total_entries += 1

    # ------------------------------------------------------------------ scorecard
    def build_scorecard(self, now: float) -> Scorecard:
        book = self.sim.books["TRIAL"]
        symbols = sorted({p.symbol for p in book.closed} | {p.symbol for p in book.positions})
        pairs = [
            _pair_score(
                s,
                [p for p in book.closed if p.symbol == s],
                [p for p in book.positions if p.symbol == s],
            )
            for s in symbols
        ]
        pairs.sort(key=lambda ps: ps.net_pnl, reverse=True)
        totals = _pair_score("ALL PAIRS", list(book.closed), list(book.positions))

        summary = self.sim.book_summary("TRIAL")
        status = self.state.status
        progress = self.elapsed(now) / self.state.duration_sec * 100.0

        checks = [
            ReadinessCheck(label="Full 72H run completed", passed=status == "COMPLETED", value=f"{progress:.1f}%"),
            ReadinessCheck(
                label=f"≥ {READINESS_MIN_TRADES} closed trades",
                passed=totals.trades >= READINESS_MIN_TRADES,
                value=str(totals.trades),
            ),
            ReadinessCheck(
                label=f"Win rate ≥ {READINESS_MIN_WIN_RATE:.0f}%",
                passed=totals.win_rate_pct >= READINESS_MIN_WIN_RATE,
                value=f"{totals.win_rate_pct:.1f}%",
            ),
            ReadinessCheck(
                label=f"Profit factor ≥ {READINESS_MIN_PF}",
                passed=totals.profit_factor >= READINESS_MIN_PF,
                value="∞" if totals.profit_factor >= 99 else f"{totals.profit_factor:.2f}",
            ),
            ReadinessCheck(
                label=f"Max drawdown ≤ {READINESS_MAX_DD_PCT:.0f}%",
                passed=summary.max_drawdown_pct <= READINESS_MAX_DD_PCT,
                value=f"{summary.max_drawdown_pct:.2f}%",
            ),
            ReadinessCheck(label="Net PnL positive", passed=totals.net_pnl > 0, value=f"{totals.net_pnl:+,.2f}"),
        ]

        if status == "IDLE" and totals.trades == 0:
            verdict, note = "NOT_STARTED", "Start the 72H trial to build a readiness record."
        elif status in ("RUNNING", "PAUSED"):
            verdict, note = "IN_PROGRESS", f"Trial {progress:.1f}% complete — keep live execution disabled until it finishes."
        elif all(c.passed for c in checks):
            verdict = "READY_FOR_LIVE"
            note = "All readiness criteria passed on real live quotes. Enable live execution with small size first."
        else:
            failed = ", ".join(c.label for c in checks if not c.passed)
            verdict, note = "NOT_READY", f"Failed: {failed}. Keep live execution disabled."

        return Scorecard(
            pairs=pairs,
            totals=totals,
            equity=summary.equity,
            return_pct=summary.return_pct,
            max_drawdown_pct=summary.max_drawdown_pct,
            verdict=verdict,  # type: ignore[arg-type]
            verdict_note=note,
            checks=checks,
        )
