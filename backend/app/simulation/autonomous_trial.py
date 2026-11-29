"""AutonomousTrialEngine — 72-hour zero-risk self-testing protocol on the Top 10 elite pairs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import time

from app.core.version import ENGINE_VERSION as QUANT_ENGINE_VERSION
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
    TrialIntensityMode,
    TrialScanTelemetry,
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
REENTRY_COOLDOWN_SEC = 600
MAX_CONCURRENT_TRIAL_POSITIONS = 4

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
        try:
            px = float(getattr(q, "price", 0.0) or 0.0) if q is not None else 0.0
        except (TypeError, ValueError):
            px = 0.0
        q_spr = getattr(q, "spread_pips", None) if q is not None else None
        q_ask = getattr(q, "ask", None) if q is not None else None
        q_bid = getattr(q, "bid", None) if q is not None else None
        if q_spr is not None:
            try:
                spr = float(q_spr)
            except (TypeError, ValueError):
                spr = 0.0
        elif q_ask is not None and q_bid is not None:
            try:
                spr = round(max(0.0, abs(float(q_ask) - float(q_bid)) / max(spec.pip_size, 1e-9)), 2)
            except (TypeError, ValueError):
                spr = 0.0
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
        trained_72h = max(
            int(self.state.lessons_from_72h),
            sum(1 for p in self.sim.books["TRIAL"].closed if p.brain_trained),
        )
        return TrialStatusView(
            status=self.state.status,
            intensity_mode=self.state.intensity_mode,
            duration_sec=self.state.duration_sec,
            elapsed_sec=round(elapsed, 1),
            remaining_sec=round(max(0.0, self.state.duration_sec - elapsed), 1),
            progress_pct=round(elapsed / self.state.duration_sec * 100.0, 3),
            started_at=self.state.started_at,
            completed_at=self.state.completed_at,
            elite_count=len(self.state.elite_pairs),
            total_entries=self.state.total_entries,
            last_selection_at=_iso(self.state.last_selection_ts) if self.state.last_selection_ts else None,
            scan_seq=self.state.scan_seq,
            lessons_from_72h=trained_72h,
            last_action_tr=self.state.last_action_tr or "Açık piyasalarda otonom tarama hazır",
        )

    def set_intensity_mode(self, mode: TrialIntensityMode) -> None:
        clean: TrialIntensityMode = (
            mode if mode in ("ACTIVE_AI_TRAIN", "BALANCED", "SNIPER") else "ACTIVE_AI_TRAIN"
        )
        self.state.intensity_mode = clean
        mode_tr = {
            "ACTIVE_AI_TRAIN": "⚡ Aktif AI Eğitim (Çift Rejim: Trend + Yatay Scalp)",
            "BALANCED": "⚖️ Dengeli",
            "SNIPER": "🎯 Keskin (Sadece Elit Trend)",
        }[clean]
        self.state.last_action_tr = f"Mod değiştirildi: {mode_tr}"
        self.sim.system_event("TRIAL", "TRIAL", f"72S otonom yoğunluk modu güncellendi -> {mode_tr}")

    def start(self, now: float) -> None:
        if self.state.status == "RUNNING":
            return
        cur_mode = self.state.intensity_mode
        if self.state.status == "PAUSED":
            self.state.status = "RUNNING"
            self.state.resumed_ts = now
            self.state.last_action_tr = "72S deneme kaldığı yerden devam ediyor"
            self.sim.system_event("TRIAL", "TRIAL", "72 saatlik otonom deneme kaldığı yerden devam ediyor")
            return
        elite, standby = self.state.elite_pairs, self.state.standby_pairs
        start_eq = self.sim.books["TRIAL"].starting_equity or self.sim.default_starting_equity
        self.sim.reset_book("TRIAL", starting_equity=start_eq)
        self.state = TrialState(
            status="RUNNING",
            intensity_mode=cur_mode,
            duration_sec=TRIAL_DURATION_SEC,
            started_at=_iso(now),
            resumed_ts=now,
            elite_pairs=elite,
            standby_pairs=standby,
            last_selection_ts=self.state.last_selection_ts,
            last_action_tr=f"72S deneme ${start_eq:,.2f} sermayeyle başlatıldı — canlı adaylar taranıyor",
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
        self.state.last_action_tr = "Deneme duraklatıldı — açık pozisyon korumaları aktif"
        self.sim.system_event(
            "TRIAL",
            "TRIAL",
            "Deneme duraklatıldı — sayaç ve yeni girişler durdu; açık pozisyon korumaları aktif",
        )

    def reset(self) -> None:
        elite, standby, last_sel = self.state.elite_pairs, self.state.standby_pairs, self.state.last_selection_ts
        cur_mode = self.state.intensity_mode
        kept_lessons = self.state.lessons_from_72h
        start_eq = self.sim.books["TRIAL"].starting_equity or self.sim.default_starting_equity
        self.sim.reset_book("TRIAL", starting_equity=start_eq)
        self.state = TrialState(
            intensity_mode=cur_mode,
            duration_sec=TRIAL_DURATION_SEC,
            elite_pairs=elite,
            standby_pairs=standby,
            last_selection_ts=last_sel,
            lessons_from_72h=kept_lessons,
            last_action_tr=f"72S deneme ${start_eq:,.2f} başlangıç sermayesine sıfırlandı",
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

    def _resolve_dual_regime_setup(
        self,
        pair: ElitePair,
        live_px: float,
        mode: TrialIntensityMode,
    ) -> dict | None:
        """
        Evaluate a live open-market pair through the unified Institutional Quant v9 pipeline
        (`Hurst + Kaufman ER` Regime Router + 20-Feature `Meta-Label` + `EV_R >= +0.18R` + Quarter-Kelly):
          - `ACTIVE_AI_TRAIN` (Default): `min_confluence >= 54`, `min_ml >= 50`, `min_net_rr >= 1.65`, `EV >= +0.18R`
          - `BALANCED`: `min_confluence >= 62`, `min_ml >= 54`, `min_net_rr >= 1.75`, `EV >= +0.18R`
          - `SNIPER`: `min_confluence >= 70`, `min_ml >= 58`, `min_net_rr >= 1.95`, `EV >= +0.22R`
        NOTE: Real-money `KARANTİNA` is intentionally bypassed inside the risk-free 72H Simulation Lab
        so Beyin v9 can collect fresh forward outcomes and calibrate quarantined pairs!
        """
        from app.database import ring_store
        from app.quant.alpha_v10 import EV_MIN_GATE_R, QUANT_ENGINE_VERSION, evaluate_quant_v10_entry

        spec = get_instrument(pair.symbol)
        opp = self._opp_cache.get(pair.symbol)
        ctx = self.sim.contexts.get(pair.symbol)
        adx_val = float(opp.adx if opp is not None else pair.adx)

        sig_dir = opp.direction if (opp is not None and opp.direction in ("BUY", "SELL")) else None
        if sig_dir is None and pair.direction in ("BUY", "SELL"):
            sig_dir = pair.direction
        if sig_dir is None and ctx is not None:
            sig_dir = "BUY" if (ctx.rsi <= 48.0 or live_px >= ctx.ema20) else "SELL"
        if sig_dir not in ("BUY", "SELL"):
            sig_dir = str(pair.nearest_direction or "BUY").upper()
            if sig_dir not in ("BUY", "SELL"):
                sig_dir = "BUY"

        if mode == "SNIPER":
            min_sc, min_ml, min_rr, min_ev = 70.0, 58.0, 1.95, 0.22
        elif mode == "BALANCED":
            min_sc, min_ml, min_rr, min_ev = 62.0, 54.0, 1.75, EV_MIN_GATE_R
        else:
            min_sc, min_ml, min_rr, min_ev = 54.0, 50.0, 1.65, EV_MIN_GATE_R

        bars = ring_store.get_candles(spec.symbol, "15m") or ring_store.get_candles(spec.symbol, "5m") or []
        book = self.sim.books["TRIAL"]
        base_stake = round(max(1.0, min(25.0, book.starting_equity * 0.20)), 2)

        q9 = evaluate_quant_v10_entry(
            spec=spec,
            live_price=live_px,
            spread_pips=float(pair.spread_pips or 0.5),
            bars=bars,
            base_signal=opp.signal if opp is not None else None,
            fallback_direction=sig_dir,
            style="INTRADAY",
            base_stake_usd=base_stake,
            max_stake_usd=round(base_stake * 1.40, 2),
            min_confluence_score=min_sc,
            min_ml_win_prob=min_ml,
            min_net_rr=min_rr,
            min_ev_r=min_ev,
            allow_cold_bars_signal=True,
        )

        q_reg = str(q9.get("quant_regime") or "TREND_EXPANSION")
        regime_mode = "MEAN_REVERSION_RANGE" if q_reg == "MEAN_REVERSION_RANGE" else "TREND_EXPANSION"
        eff_dir = str(q9.get("direction") or sig_dir).upper()
        if eff_dir not in ("BUY", "SELL"):
            eff_dir = sig_dir

        if q9.get("approved"):
            sl_px = float(q9["stop_loss"])
            tp1_px = float(q9["tp1"])
            tp2_px = float(q9["tp2"])
            tp3_px = float(q9["tp3"])
            eff_score = int(round(float(q9["confluence_score"])))
            rr_val = float(q9["net_rr"])
            stake_q9 = float(q9["recommended_stake_usd"])
        else:
            atr_ref = (
                ctx.atr
                if (ctx is not None and ctx.atr > 0)
                else max(live_px * (0.0038 if spec.asset_class == "CRYPTO" else 0.0020), spec.pip_size * 12.0)
            )
            d_sign = 1.0 if eff_dir == "BUY" else -1.0
            sl_dist = max(atr_ref * 1.35, spec.pip_size * 8.0)
            sl_px = round(max(spec.pip_size, live_px - d_sign * sl_dist), spec.decimals)
            tp1_px = round(max(spec.pip_size, live_px + d_sign * sl_dist * 1.50), spec.decimals)
            tp2_px = round(max(spec.pip_size, live_px + d_sign * sl_dist * 3.20), spec.decimals)
            tp3_px = round(max(spec.pip_size, live_px + d_sign * sl_dist * 3.60), spec.decimals)
            eff_score = int(max(pair.alpha_score, float(q9.get("confluence_score") or 50.0)))
            rr_val = round(abs(tp2_px - live_px) / max(abs(live_px - sl_px), 1e-9), 2)
            stake_q9 = base_stake

        return {
            "symbol": pair.symbol,
            "spec": spec,
            "direction": eff_dir,
            "score": eff_score,
            "rr": round(rr_val, 2),
            "adx": round(adx_val, 1),
            "regime_mode": regime_mode,
            "quant_regime": q_reg,
            "ev_r": float(q9.get("expected_value_r") or 0.0),
            "kelly_mult": float(q9.get("kelly_mult") or 0.0),
            "recommended_stake_usd": stake_q9,
            "entry_mid": live_px,
            "stop_loss": sl_px,
            "tp1": tp1_px,
            "tp2": tp2_px,
            "tp3": tp3_px,
            "signal": opp.signal if opp is not None else None,
            "engine_version": QUANT_ENGINE_VERSION,
            "qualifies": bool(q9.get("approved")),
        }

    def build_scan_telemetry(self) -> TrialScanTelemetry:
        from app.quant.alpha_v10 import get_pool80_universe_telemetry

        uni_tel = get_pool80_universe_telemetry()
        all_u = [*self.state.elite_pairs, *self.state.standby_pairs]
        open_pairs = [
            p
            for p in all_u
            if p.market_open and p.feed_status != "MARKET_CLOSED" and market_feed.quote_status(p.symbol)[0] == "LIVE"
        ]
        top_p = open_pairs[0] if open_pairs else (all_u[0] if all_u else None)
        top_sym = top_p.symbol if top_p else "BTC/USDT"
        top_dir = (
            top_p.direction
            if (top_p and top_p.direction in ("BUY", "SELL"))
            else (top_p.nearest_direction if top_p else "BUY")
        )
        top_sc = int(top_p.alpha_score) if top_p else 0
        top_rr = round(max(1.75, float(top_p.rr_ratio)), 2) if top_p else 2.20
        top_reg = "BANT DÖNÜŞÜ" if (top_p and top_p.adx < 18.0) else "TREND KIRILIM"
        trained_72h = max(
            int(self.state.lessons_from_72h),
            sum(1 for p in self.sim.books["TRIAL"].closed if p.brain_trained),
        )
        return TrialScanTelemetry(
            scan_seq=int(self.state.scan_seq),
            open_markets_count=uni_tel["active_pairs_count"],
            total_markets_count=uni_tel["pool_size"],
            top_symbol=top_sym,
            top_direction=str(top_dir or "BUY"),
            top_score=top_sc,
            top_rr=top_rr,
            top_regime=top_reg,
            last_action_tr=self.state.last_action_tr or f"80-parite Quant {QUANT_ENGINE_VERSION} evreni canlı taranıyor",
            lessons_from_72h=trained_72h,
            last_scan_ts_ms=int(time.time() * 1000),
        )

    async def run_entries(self, now: float, force_evaluate: bool = False) -> int:
        if self.state.status != "RUNNING" and not force_evaluate:
            return 0
        from app.execution.paper_broker import paper_broker

        if (await paper_broker.get_guardrails()).kill_switch_active:
            self.state.last_action_tr = "🛑 Acil Durdur (Kill Switch) aktif — girişler durduruldu"
            return 0

        self.state.scan_seq += 1
        book = self.sim.books["TRIAL"]
        mode: TrialIntensityMode = self.state.intensity_mode
        max_conc = 3 if mode == "SNIPER" else MAX_CONCURRENT_TRIAL_POSITIONS
        open_syms = {p.symbol for p in book.positions}

        # Evaluate across ALL live open-market pairs (Elites + Near Candidates + Open Standby) — NEVER wait for 10/10 locked elites!
        universe = [*self.state.elite_pairs, *self.state.standby_pairs]
        if not universe:
            self.seed_initial_universe(now)
            universe = [*self.state.elite_pairs, *self.state.standby_pairs]

        live_candidates: list[dict] = []
        for ep in universe:
            feed_st, _ = market_feed.quote_status(ep.symbol)
            sched = market_feed.effective_schedule(ep.symbol)
            is_open_live = bool(ep.market_open and sched.market_open and feed_st == "LIVE")
            if not is_open_live:
                continue
            try:
                tick = await market_feed.get_latest_tick(ep.symbol)
            except Exception:
                continue
            if not tick or tick.status != "LIVE" or not getattr(tick, "market_open", True) or tick.price <= 0:
                continue
            setup = self._resolve_dual_regime_setup(ep, float(tick.price), mode=mode)
            if setup is not None:
                setup["tick"] = tick
                live_candidates.append(setup)

        live_candidates.sort(key=lambda s: (1 if s["qualifies"] else 0, s["score"], s["rr"]), reverse=True)

        if len(book.positions) >= max_conc:
            self.state.last_action_tr = (
                f"Maks. eşzamanlı 72S pozisyon dolu ({len(book.positions)}/{max_conc}) — açık işlemler yönetiliyor"
            )
            return 0

        if not live_candidates:
            self.state.last_action_tr = "Açık canlı piyasa kotasyonu bekleniyor"
            return 0

        opened_now = 0
        stake_usd = round(max(1.0, min(20.0, book.starting_equity * 0.18)), 2)

        for cand in live_candidates:
            if len(book.positions) >= max_conc:
                break
            sym = str(cand["symbol"])
            if sym in open_syms:
                continue
            if not cand["qualifies"]:
                continue
            last_close = max((p.closed_ts or 0.0 for p in book.closed if p.symbol == sym), default=0.0)
            if not force_evaluate and (now - last_close) < REENTRY_COOLDOWN_SEC:
                continue

            news = await self.sim.news_for(sym, cand["direction"], max_age_sec=5.0)
            if news.force_exit or news.size_multiplier <= 0:
                book.news_blocked_entries += 1
                self.sim.system_event(
                    "TRIAL",
                    "NEWS_BLOCK",
                    f"{sym} giriş haber kalkanıyla engellendi — {news.rationale}",
                    news_driven=True,
                )
                continue

            spec = cand["spec"]
            safe_lev = 3 if spec.asset_class == "CRYPTO" else 2
            cand_stake = round(float(cand.get("recommended_stake_usd") or stake_usd), 2)
            try:
                pos = await self.sim.open_position(
                    "TRIAL",
                    spec,
                    cand["direction"],
                    float(cand["tick"].price),
                    float(cand["entry_mid"]),
                    float(cand["stop_loss"]),
                    float(cand["tp1"]),
                    float(cand["tp2"]),
                    float(cand["tp3"]),
                    int(cand["score"]),
                    int(cand["score"]),
                    news,
                    requested_leverage=safe_lev,
                    signal=cand["signal"],
                    budget_usd=cand_stake,
                    regime_mode=str(cand["regime_mode"]),
                )
            except ValueError:
                continue
            self.state.total_entries += 1
            open_syms.add(sym)
            opened_now += 1
            reg_lbl = "Bant Dönüşü" if cand["regime_mode"] == "MEAN_REVERSION_RANGE" else "Trend Kırılım"
            self.state.last_action_tr = (
                f"✅ {sym} {cand['direction']} (${pos.margin_used:.2f} · {safe_lev}x · {reg_lbl} · EV {cand.get('ev_r', 0.2):+.2f}R) @ {pos.entry_price} açıldı"
            )

        if opened_now == 0:
            best = live_candidates[0]
            self.state.last_action_tr = (
                f"Taranıyor: En yakın {best['symbol']} ({best['direction']} Skor %{best['score']} · R:R 1:{best['rr']})"
            )
        return opened_now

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
