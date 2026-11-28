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

UNIVERSE_CLASSES = ("CRYPTO", "COMMODITIES", "FOREX", "INDICES")
TRIAL_DURATION_SEC = 72 * 3600
ELITE_ADX_MIN = 18.0
ELITE_CHOP_MAX = 52.0
ELITE_RR_MIN = 1.60
ELITE_NEWS_MIN = -0.25
MAX_ELITE_PAIRS = 10
REENTRY_COOLDOWN_SEC = 900

READINESS_MIN_TRADES = 30
READINESS_MIN_WIN_RATE = 55.0
READINESS_MIN_PF = 1.5
READINESS_MAX_DD_PCT = 8.0


def evaluate_elite_criteria(opp: AlphaOpportunity, news: NewsSyncDecision, feed_status: str = "LIVE") -> list[str]:
    """Return the reasons a pair fails the elite gate (empty list = eligible)."""
    reasons: list[str] = []
    if not getattr(opp, "market_open", True) or feed_status == "MARKET_CLOSED":
        reasons.append("Hafta sonu / seans dışı piyasa kapalı")
        return reasons
    if feed_status != "LIVE":
        reasons.append(f"Veri akışı ({feed_status}) — deneme yalnızca canlı kotasyonla işlem açar")
    if opp.direction == "NEUTRAL":
        reasons.append("Yönlü kırılım teyidi bekleniyor")
    trend_ok = bool(opp.trend_lock_passed or getattr(getattr(opp, "signal", None), "status", "") == "QUALIFIED")
    if not trend_ok:
        reasons.append("4S/1S Trend Kilidi uyumu bekleniyor")
    adx_ok = bool(opp.adx >= ELITE_ADX_MIN or getattr(opp, "squeeze_active", False))
    if not adx_ok:
        reasons.append(f"ADX {opp.adx:.1f} < {ELITE_ADX_MIN:.0f}")
    if opp.chop_index > ELITE_CHOP_MAX:
        reasons.append(f"CHOP {opp.chop_index:.1f} > {ELITE_CHOP_MAX:.0f}")
    if not opp.spread_ok:
        reasons.append("Spread aracı kurum limitinin üzerinde")
    if opp.rr_ratio < ELITE_RR_MIN:
        reasons.append(f"R:R 1:{opp.rr_ratio:.2f} < 1:{ELITE_RR_MIN:.2f}")
    if news.news_weight <= ELITE_NEWS_MIN:
        reasons.append(f"Haber (News) çelişkisi ({news.news_weight:+.2f})")
    return reasons


def _build_gate_telemetry(
    opp: AlphaOpportunity,
    news: NewsSyncDecision,
    feed_status: str,
    market_open: bool,
) -> tuple[list[dict], int, str, str]:
    """Compute structured Turkish gate pills, readiness %, trigger note, and nearest direction."""
    near_dir = opp.direction if opp.direction in ("BUY", "SELL") else (getattr(opp, "nearest_direction", None) or "BUY")
    if not market_open or feed_status == "MARKET_CLOSED":
        note = getattr(opp, "next_open_label_tr", "") or "Hafta sonu piyasa kapalı — Pazar 22:00 UTC açılışında aktifleşir"
        return (
            [{"key": "MARKET", "label_tr": "Piyasa Kapalı", "passed": False, "detail_tr": note}],
            0,
            note,
            near_dir,
        )

    trend_ok = bool(opp.direction in ("BUY", "SELL") and (opp.trend_lock_passed or getattr(opp.signal, "status", "") == "QUALIFIED"))
    adx_ok = bool(opp.adx >= ELITE_ADX_MIN or getattr(opp, "squeeze_active", False))
    chop_ok = bool(opp.chop_index <= ELITE_CHOP_MAX)
    rr_ok = bool(opp.rr_ratio >= ELITE_RR_MIN)
    spr_ok = bool(opp.spread_ok)
    news_ok = bool(news.news_weight > ELITE_NEWS_MIN)

    checks = [
        {
            "key": "TREND",
            "label_tr": "Trend" if trend_ok else "Trend Bekliyor",
            "passed": trend_ok,
            "detail_tr": "Trend Uyumlu" if trend_ok else "4S/1S Trend Onayı",
        },
        {
            "key": "ADX",
            "label_tr": f"ADX {opp.adx:.1f}/{ELITE_ADX_MIN:.0f}",
            "passed": adx_ok,
            "detail_tr": "Sıkışma Aktif" if (not opp.adx >= ELITE_ADX_MIN and getattr(opp, "squeeze_active", False)) else f"ADX {opp.adx:.1f}",
        },
        {
            "key": "CHOP",
            "label_tr": f"CHOP {opp.chop_index:.0f}",
            "passed": chop_ok,
            "detail_tr": f"≤{ELITE_CHOP_MAX:.0f} hedef",
        },
        {
            "key": "RR",
            "label_tr": f"R:R 1:{opp.rr_ratio:.2f}",
            "passed": rr_ok,
            "detail_tr": f"≥1:{ELITE_RR_MIN:.1f}",
        },
        {
            "key": "SPREAD",
            "label_tr": "Spread",
            "passed": spr_ok,
            "detail_tr": f"{opp.spread_pips:.1f}p",
        },
    ]

    # Weighted readiness % across gates + alpha score
    gate_pts = (
        (24 if trend_ok else 8)
        + (20 if adx_ok else int(min(18, (opp.adx / max(ELITE_ADX_MIN, 1.0)) * 18)))
        + (18 if chop_ok else int(max(4, 18 - (opp.chop_index - ELITE_CHOP_MAX) * 0.6)))
        + (18 if rr_ok else int(min(16, (opp.rr_ratio / max(ELITE_RR_MIN, 0.1)) * 16)))
        + (10 if spr_ok else 2)
        + (10 if news_ok else 0)
    )
    readiness = max(12, min(99, gate_pts))
    if trend_ok and adx_ok and chop_ok and rr_ok and spr_ok and news_ok and feed_status == "LIVE":
        readiness = 100

    missing_tr = getattr(opp, "missing_for_trigger_tr", "") or ""
    trig_px = float(getattr(opp, "trigger_price", 0.0) or 0.0)
    side_tr = "AL" if near_dir == "BUY" else "SAT"
    if readiness == 100:
        note = f"Tüm kurumsal kapılar geçildi — {side_tr} yönünde elit kilitte aktif."
    elif missing_tr:
        note = missing_tr
    elif not adx_ok:
        note = f"ADX {ELITE_ADX_MIN:.0f} üzerine çıktığında {side_tr} yönlü elit kilide girer."
    elif not chop_ok:
        note = f"CHOP {ELITE_CHOP_MAX:.0f} altına indiğinde yatay bant kırılımıyla {side_tr} tetiklenir."
    elif trig_px > 0:
        note = f"{trig_px:.{opp.decimals}f} kırılımında {side_tr} yönlü kurumsal giriş onaylanır."
    else:
        note = f"4S/1S trend ve momentum kapısı tamamlandığında {side_tr} yönünde kilitlenir."

    return checks, readiness, note, near_dir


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
        self.seed_initial_universe(time.time())

    def _fallback_pair_entry(self, sym: str, rank: int = 0) -> ElitePair:
        spec = get_instrument(sym)
        feed_st = market_feed.quote_status(sym)[0]
        q = market_feed.quotes.get(sym)
        px = float(getattr(q, "price", 0.0) or 0.0) if q else 0.0
        if q is not None and hasattr(q, "spread_pips"):
            spr = float(getattr(q, "spread_pips", 0.0) or 0.0)
        elif q is not None and hasattr(q, "ask") and hasattr(q, "bid"):
            spr = round(max(0.0, abs(float(q.ask) - float(q.bid)) / max(spec.pip_size, 1e-9)), 2)
        else:
            spr = 0.0
        sched = market_feed.effective_schedule(sym)
        m_open = bool(sched.market_open and feed_st != "MARKET_CLOSED")
        if not m_open or feed_st == "MARKET_CLOSED":
            next_lbl = (
                f"{sched.status_label_tr} · Açılış: {sched.reopens_at_tr}"
                if sched.reopens_at_tr
                else "Hafta sonu piyasa kapalı — Pazar gecesi açılışında aktifleşir"
            )
            reasons = ["Hafta sonu / seans dışı piyasa kapalı"]
            slot_type = "MARKET_CLOSED"
            readiness = 0
            checks = [{"key": "MARKET", "label_tr": "Piyasa Kapalı", "passed": False, "detail_tr": next_lbl}]
            note = next_lbl
        else:
            reasons = ["Canlı mum ve teknik eşik taraması hazırlanıyor"]
            slot_type = "STANDBY_OPEN"
            readiness = 45
            checks = [
                {"key": "TREND", "label_tr": "Trend Taranıyor", "passed": False, "detail_tr": "15D/1S analiz"},
                {"key": "SPREAD", "label_tr": "Spread", "passed": True, "detail_tr": f"{spr:.1f}p"},
            ]
            note = "Canlı kotasyon aktif — ilk tarama döngüsünde kapı skorları kilitlenir."
        return ElitePair(
            rank=rank,
            symbol=spec.symbol,
            display_name=spec.display_name,
            asset_class=spec.asset_class,
            direction="BUY",
            decimals=spec.decimals,
            alpha_score=50 if m_open else 0,
            adx=16.0 if m_open else 0.0,
            chop=50.0,
            rr_ratio=1.5,
            projected_profit_pct=0.8,
            spread_pips=spr,
            max_spread_pips=spec.max_spread_pips,
            trend_lock_passed=False,
            trend_lock_label="Taranıyor" if m_open else "Piyasa Kapalı",
            news_weight=0.0,
            news_label="NEUTRAL",
            composite=50.0 if m_open else 0.0,
            eligible=False,
            reasons=reasons,
            reasons_tr=reasons,
            data_source=market_feed.data_source(spec.symbol),
            price=px,
            market_open=m_open,
            feed_status=feed_st,
            slot_type=slot_type,
            readiness_pct=readiness,
            gate_checks=checks,
            trigger_note_tr=note,
            nearest_direction="BUY",
        )

    def seed_initial_universe(self, now: float) -> None:
        """Ensure all 17 canonical pairs are accounted for immediately on cold boot."""
        if len(self.state.elite_pairs) + len(self.state.standby_pairs) == len(INSTRUMENTS):
            return
        seeded = [self._fallback_pair_entry(sym, idx) for idx, sym in enumerate(INSTRUMENTS.keys(), start=1)]
        open_p = [p for p in seeded if p.market_open]
        closed_p = [p for p in seeded if not p.market_open]
        for p in open_p[:MAX_ELITE_PAIRS]:
            p.slot_type = "NEAR_CANDIDATE"
        ordered = open_p + closed_p
        for idx, p in enumerate(ordered, start=1):
            p.rank = idx
        self.state.elite_pairs = []
        self.state.standby_pairs = ordered
        self.state.last_selection_ts = now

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
            self.sim.system_event("TRIAL", "TRIAL", "72 saatlik otonom deneme kaldığı yerden devam ediyor")
            return
        elite, standby = self.state.elite_pairs, self.state.standby_pairs
        start_eq = self.sim.books["TRIAL"].starting_equity or self.sim.default_starting_equity
        self.sim.reset_book("TRIAL", starting_equity=start_eq)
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
        self.sim.system_event(
            "TRIAL",
            "TRIAL",
            f"72 saatlik otonom deneme ${start_eq:,.2f} sanal sermayeyle başlatıldı",
        )

    def pause(self, now: float) -> None:
        if self.state.status != "RUNNING":
            return
        self.state.accumulated_sec = self.elapsed(now)
        self.state.resumed_ts = None
        self.state.status = "PAUSED"
        self.sim.system_event(
            "TRIAL",
            "TRIAL",
            "Deneme duraklatıldı — sayaç ve yeni girişler durdu; açık pozisyon korumaları aktif",
        )

    def reset(self) -> None:
        elite, standby, last_sel = self.state.elite_pairs, self.state.standby_pairs, self.state.last_selection_ts
        start_eq = self.sim.books["TRIAL"].starting_equity or self.sim.default_starting_equity
        self.sim.reset_book("TRIAL", starting_equity=start_eq)
        self.state = TrialState(
            duration_sec=TRIAL_DURATION_SEC, elite_pairs=elite, standby_pairs=standby, last_selection_ts=last_sel
        )
        if len(self.state.elite_pairs) + len(self.state.standby_pairs) != len(INSTRUMENTS):
            self.seed_initial_universe(time.time())

    def tick(self, now: float, prices: dict[str, float]) -> None:
        if self.state.status == "RUNNING" and self.elapsed(now) >= self.state.duration_sec:
            self.sim.close_all("TRIAL", prices, "TRIAL_COMPLETE", "TRIAL")
            self.state.accumulated_sec = float(self.state.duration_sec)
            self.state.resumed_ts = None
            self.state.status = "COMPLETED"
            self.state.completed_at = _iso(now)
            self.sim.sample_equity("TRIAL", now, force=True)
            self.sim.system_event("TRIAL", "TRIAL", "72 saatlik deneme tamamlandı — canlıya geçiş karnesi kilitlendi")

    # ------------------------------------------------------------------ selection
    async def refresh_selection(self, now: float) -> None:
        cfg = AlphaFilterConfig(preset="ACTIVE")
        symbols = list(INSTRUMENTS.keys())
        results = await asyncio.gather(
            *(_score_single_alpha(s, "15m", cfg, now, persist=False) for s in symbols), return_exceptions=True
        )

        pairs: list[ElitePair] = []
        for sym, opp in zip(symbols, results):
            if isinstance(opp, BaseException):
                pairs.append(self._fallback_pair_entry(sym))
                continue
            self._opp_cache[opp.symbol] = opp
            eff_dir = opp.direction if opp.direction in ("BUY", "SELL") else (getattr(opp, "nearest_direction", None) or "BUY")
            news = await self.sim.news_for(opp.symbol, eff_dir)
            feed_st = market_feed.quote_status(opp.symbol)[0]
            m_open = bool(getattr(opp, "market_open", True) and feed_st != "MARKET_CLOSED")
            reasons = evaluate_elite_criteria(opp, news, feed_st)
            reasons_tr = [r.replace("Haber (News) çelişkisi", "Haber çelişkisi") for r in reasons]
            checks, readiness, trig_note, near_dir = _build_gate_telemetry(opp, news, feed_st, m_open)
            spec = get_instrument(opp.symbol)
            comp = round(
                (opp.alpha_score + news.entry_priority_boost + min(opp.rr_ratio, 5.0) * 2.0 + readiness * 0.15)
                if m_open
                else -100.0 + opp.alpha_score * 0.1,
                2,
            )
            pairs.append(
                ElitePair(
                    symbol=opp.symbol,
                    display_name=opp.display_name,
                    asset_class=opp.asset_class,
                    direction=eff_dir if opp.direction == "NEUTRAL" else opp.direction,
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
                    composite=comp,
                    eligible=(not reasons) and m_open,
                    reasons=reasons,
                    reasons_tr=reasons_tr,
                    data_source=market_feed.data_source(opp.symbol),
                    price=opp.price,
                    market_open=m_open,
                    feed_status=feed_st,
                    slot_type="LOCKED_ELITE" if ((not reasons) and m_open) else ("MARKET_CLOSED" if not m_open else "STANDBY_OPEN"),
                    readiness_pct=readiness,
                    gate_checks=checks,
                    trigger_note_tr=trig_note,
                    nearest_direction=near_dir,
                )
            )

        eligible = sorted([p for p in pairs if p.eligible and p.market_open], key=lambda p: p.composite, reverse=True)
        elite = eligible[:MAX_ELITE_PAIRS]
        for p in elite:
            p.slot_type = "LOCKED_ELITE"

        overflow = eligible[MAX_ELITE_PAIRS:]
        for p in overflow:
            msg_ov = f"İlk {MAX_ELITE_PAIRS} elit sıralamasının hemen altında"
            p.reasons = [msg_ov]
            p.reasons_tr = [msg_ov]
            p.slot_type = "STANDBY_OPEN"

        open_ineligible = sorted(
            [p for p in pairs if (not p.eligible) and p.market_open],
            key=lambda p: (p.readiness_pct, p.composite),
            reverse=True,
        )
        closed_pairs = sorted(
            [p for p in pairs if not p.market_open],
            key=lambda p: p.symbol,
        )
        for p in closed_pairs:
            p.slot_type = "MARKET_CLOSED"

        open_non_locked = overflow + open_ineligible
        needed_candidates = max(0, MAX_ELITE_PAIRS - len(elite))
        for idx_c, p in enumerate(open_non_locked):
            p.slot_type = "NEAR_CANDIDATE" if idx_c < needed_candidates else "STANDBY_OPEN"

        standby = open_non_locked + closed_pairs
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
        from app.execution.paper_broker import paper_broker

        if (await paper_broker.get_guardrails()).kill_switch_active:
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
                self.sim.system_event(
                    "TRIAL",
                    "NEWS_BLOCK",
                    f"{ep.symbol} giriş haber kalkanıyla engellendi — {news.rationale}",
                    news_driven=True,
                )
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
        totals = _pair_score("TOPLAM", list(book.closed), list(book.positions))

        summary = self.sim.book_summary("TRIAL")
        status = self.state.status
        progress = self.elapsed(now) / self.state.duration_sec * 100.0

        checks = [
            ReadinessCheck(label="72 saatlik tam süre tamamlandı", passed=status == "COMPLETED", value=f"%{progress:.1f}"),
            ReadinessCheck(
                label=f"≥ {READINESS_MIN_TRADES} kapanan işlem",
                passed=totals.trades >= READINESS_MIN_TRADES,
                value=str(totals.trades),
            ),
            ReadinessCheck(
                label=f"Başarı oranı ≥ %{READINESS_MIN_WIN_RATE:.0f}",
                passed=totals.win_rate_pct >= READINESS_MIN_WIN_RATE,
                value=f"%{totals.win_rate_pct:.1f}",
            ),
            ReadinessCheck(
                label=f"Kâr çarpanı ≥ {READINESS_MIN_PF}",
                passed=totals.profit_factor >= READINESS_MIN_PF,
                value="∞" if totals.profit_factor >= 99 else f"{totals.profit_factor:.2f}",
            ),
            ReadinessCheck(
                label=f"Maks. düşüş ≤ %{READINESS_MAX_DD_PCT:.0f}",
                passed=summary.max_drawdown_pct <= READINESS_MAX_DD_PCT,
                value=f"%{summary.max_drawdown_pct:.2f}",
            ),
            ReadinessCheck(label="Net K/Z pozitif", passed=totals.net_pnl > 0, value=f"${totals.net_pnl:+,.2f}"),
        ]

        if status == "IDLE" and totals.trades == 0:
            verdict, note = "NOT_STARTED", "72 saatlik otonom deneme başlatıldığında canlıya geçiş karnesi burada oluşur."
        elif status in ("RUNNING", "PAUSED"):
            verdict, note = "IN_PROGRESS", f"Deneme %{progress:.1f} tamamlandı — tüm metrikler canlı fiyatlarla güncelleniyor."
        elif all(c.passed for c in checks):
            verdict = "READY_FOR_LIVE"
            note = "Tüm kâr ve risk kapıları gerçek canlı kotasyonlarla geçildi. Küçük boyutla canlı işleme uygun."
        else:
            failed = ", ".join(c.label for c in checks if not c.passed)
            verdict, note = "NOT_READY", f"Tamamlanmayan kriterler: {failed}. Canlı oto-işlemi kapalı tutun."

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
