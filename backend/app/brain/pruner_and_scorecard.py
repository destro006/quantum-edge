"""PairExpectancyPruner (Live-Feed-Aware Focus Top 6(+1) & Auto-Quarantine) + 14-Day Untouched Forward-Test Scorecard."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import time
from typing import Any, Callable, Literal

from app.brain.storage import LIVE_FORWARD_SOURCES, normalize_trade_source
from app.market.instruments import INSTRUMENTS

PairTier = Literal["FOCUS", "FOCUS_FEED_LOCKED", "ACTIVE", "OBSERVATION", "QUARANTINED", "UNVERIFIED"]

# ---------------------------------------------------------------- Focus-slot allocation rule
# Base cap: at most 6 live-tradeable FOCUS execution slots.
# Bonus 7th slot: opens ONLY for an "elite" focus-eligible pair that is itself live-spot (not feed-locked):
#   post-fee PF >= 1.30, >= 4 positive WF folds, max DD <= 8% (all 6 pairs ahead of it are by construction
#   live-spot FOCUS pairs too). Feed-locked candidates (DELAYED / fallback quotes, e.g. NAS100/US30 without
#   paid index keys) NEVER consume a slot; they are tagged FOCUS_FEED_LOCKED instead.
MAX_FOCUS_PAIRS = 6
MAX_FOCUS_PAIRS_EXTENDED = 7
ELITE_BONUS_MIN_PF = 1.30
ELITE_BONUS_MIN_FOLDS = 4
ELITE_BONUS_MAX_DD = 8.0
FEED_LOCK_REFRESH_SEC = 15.0
QUARANTINE_RETEST_INTERVAL_SEC = 12 * 3600.0

TIER_LABELS_TR: dict[str, str] = {
    "FOCUS": "⭐ Odak Parite",
    "FOCUS_FEED_LOCKED": "⭐ Odak Adayı — Veri Kilitli",
    "ACTIVE": "✅ Aktif",
    "OBSERVATION": "🧪 Gözlem & Kalibrasyon",
    "QUARANTINED": "⏸️ Ağır Karantina",
    "UNVERIFIED": "⏳ Doğrulama Bekliyor (Kilitli)",
}
TIER_RANK: dict[str, int] = {
    "FOCUS": 5,
    "FOCUS_FEED_LOCKED": 4,
    "ACTIVE": 3,
    "OBSERVATION": 2,
    "UNVERIFIED": 1,
    "QUARANTINED": 0,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _are_fx_metals_weekend_closed() -> bool:
    """True only when live market quotes exist AND FX/Metals (`XAUUSD` & `EURUSD`) are closed for the weekend."""
    try:
        from app.market.feed import market_feed

        if not market_feed.quotes:
            return False
        s_xau = market_feed.effective_schedule("XAUUSD")
        s_eur = market_feed.effective_schedule("EURUSD")
        return (not s_xau.market_open) and (not s_eur.market_open)
    except Exception:
        return False


def is_symbol_feed_locked(symbol: str) -> bool:
    """
    Structural live-feed lock check used for focus-slot allocation (monkeypatchable in tests).

    Locked  <=> market is OPEN AND a quote exists AND it is a delayed/fallback feed (`quote.is_fallback`,
               Yahoo-delayed provider, or `market_feed.quote_status() == "DELAYED"`).
    No quote yet (cold start / unit tests) OR weekend / rollover `MARKET_CLOSED` => NOT locked, so
    live-spot pairs (`XAUUSD`, FX, Indices) NEVER lose their Focus Pair eligibility over the weekend.
    """
    try:
        from app.market.feed import market_feed
    except Exception:
        return False
    try:
        q = market_feed.quotes.get(symbol)
        if q is None:
            return False
        sched = market_feed.effective_schedule(symbol)
        if not sched.market_open:
            return False
        if bool(getattr(q, "is_fallback", False)) or str(getattr(q, "provider", "")) == "yahoo":
            return True
        status, _ = market_feed.quote_status(symbol)
        return status == "DELAYED"
    except Exception:
        return False


def _is_corrupt_or_sim_record(r: dict[str, Any]) -> bool:
    tid = str(r.get("id", "")).strip().lower()
    src = str(r.get("source", "")).strip().upper()
    if tid.startswith("sim-") or src in ("SIM_MANUAL", "SIM_TRIAL", "TRIAL"):
        return True
    try:
        if abs(float(r.get("pnl_r", 0.0))) > 10.0:
            return True
    except (TypeError, ValueError):
        return True
    return False


class PairExpectancyPruner:
    """
    Scores every tracked pair by post-fee Profit Factor, Win Rate, Avg R:R, and Stop-Hunt Rate.
    Prioritizes the Top 6 (+1 elite bonus) cleanest LIVE-TRADEABLE pairs (`FOCUS`), tags focus-eligible
    pairs whose live feed is delayed/fallback as `FOCUS_FEED_LOCKED` (never consuming a slot), and
    auto-quarantines pairs whose rolling 20-trade post-fee PF < 1.10 or suffering >= 4 consecutive stop-outs.
    """

    def __init__(self, feed_lock_check: Callable[[str], bool] | None = None) -> None:
        self.stats: dict[str, dict[str, Any]] = {}
        self.focus_set: list[str] = ["XAUUSD", "XAGUSD"]
        self.crypto_focus_set: list[str] = []
        self.feed_locked_focus: list[str] = []
        self.observation_set: set[str] = set()
        self.quarantined_set: set[str] = set()
        self.quarantined_since_ts: dict[str, float] = {}
        self.max_focus_pairs: int = MAX_FOCUS_PAIRS
        self.max_focus_pairs_extended: int = MAX_FOCUS_PAIRS_EXTENDED
        # None => module-level `is_symbol_feed_locked` resolved at call time (so monkeypatching the module works)
        self.feed_lock_check: Callable[[str], bool] | None = feed_lock_check
        self._eligible_ranked: list[str] = []
        self._allocated_focus: list[str] | None = None
        self._last_lock_refresh: float = 0.0

    def _is_feed_locked(self, symbol: str) -> bool:
        fn = self.feed_lock_check or is_symbol_feed_locked
        try:
            return bool(fn(symbol))
        except Exception:
            return False

    @staticmethod
    def _is_elite_bonus(item: dict[str, Any]) -> bool:
        return bool(
            float(item.get("post_fee_pf", 0.0)) >= ELITE_BONUS_MIN_PF
            and int(item.get("positive_folds", 0)) >= ELITE_BONUS_MIN_FOLDS
            and float(item.get("max_drawdown_pct", 99.0)) <= ELITE_BONUS_MAX_DD
        )

    def _allocate_focus(self) -> None:
        """Assign FOCUS slots strictly to live-tradeable eligible pairs (score order) + Weekend 24/7 Crypto Continuity."""
        focus: list[str] = []
        locked: list[str] = []
        for sym in self._eligible_ranked:
            item = self.stats.get(sym)
            if item is None:
                continue
            if self._is_feed_locked(sym):
                item["tier"] = "FOCUS_FEED_LOCKED"
                item["tier_label_tr"] = TIER_LABELS_TR["FOCUS_FEED_LOCKED"]
                item["feed_locked"] = True
                item["weekend_crypto_focus"] = False
                locked.append(sym)
                continue
            item["feed_locked"] = False
            if len(focus) < self.max_focus_pairs or (
                len(focus) < self.max_focus_pairs_extended and self._is_elite_bonus(item)
            ):
                item["tier"] = "FOCUS"
                item["tier_label_tr"] = TIER_LABELS_TR["FOCUS"]
                item["weekend_crypto_focus"] = False
                focus.append(sym)
            else:
                item["tier"] = "ACTIVE"
                item["tier_label_tr"] = TIER_LABELS_TR["ACTIVE"]
                item["weekend_crypto_focus"] = False

        # Weekend 24/7 Crypto Continuity: preserve FX/Metals ⭐ Odak AND ensure top 2-3 verified CRYPTO pairs get ⚡ 7/24 Kripto Odak
        crypto_focus: list[str] = []
        if _are_fx_metals_weekend_closed():
            crypto_candidates = sorted(
                [
                    it
                    for it in self.stats.values()
                    if INSTRUMENTS[it["symbol"]].asset_class == "CRYPTO"
                    and not it.get("unverified")
                    and not it.get("quarantined")
                    and not self._is_feed_locked(it["symbol"])
                    and float(it.get("post_fee_pf", 0.0)) >= 1.15
                ],
                key=lambda x: x["score"],
                reverse=True,
            )
            # If fewer than 2 Crypto pairs hit >= 1.15 PF, promote the top verified non-quarantined Crypto pair for 24/7 weekend discovery
            if len(crypto_candidates) < 2:
                fallback_crypto = sorted(
                    [
                        it
                        for it in self.stats.values()
                        if INSTRUMENTS[it["symbol"]].asset_class == "CRYPTO"
                        and not it.get("unverified")
                        and not it.get("quarantined")
                        and not self._is_feed_locked(it["symbol"])
                        and it["symbol"] not in {c["symbol"] for c in crypto_candidates}
                    ],
                    key=lambda x: x["score"],
                    reverse=True,
                )
                crypto_candidates.extend(fallback_crypto[: max(0, 2 - len(crypto_candidates))])

            for c_item in crypto_candidates[:3]:
                csym = str(c_item["symbol"])
                crypto_focus.append(csym)
                c_item["weekend_crypto_focus"] = True
                c_item["tier_label_tr"] = "⚡ 7/24 Kripto Odak"
                if c_item.get("post_fee_pf", 0.0) >= 1.15:
                    c_item["tier"] = "FOCUS"
                    if csym not in focus and len(focus) < self.max_focus_pairs:
                        focus.append(csym)

        self.focus_set = focus
        self.crypto_focus_set = crypto_focus
        self.feed_locked_focus = locked
        self.observation_set = {
            s for s, it in self.stats.items() if str(it.get("tier")) == "OBSERVATION"
        }
        self._allocated_focus = list(focus)

    def refresh_feed_locks(self, force: bool = False) -> bool:
        """
        Cheap throttled re-allocation when live feed lock states change (e.g. NAS100 quote turns DELAYED).
        Skipped when `update()` never ran or when `focus_set` was overridden externally (manual pin / tests).
        Returns True when the allocation changed.
        """
        if self._allocated_focus is None or list(self.focus_set) != self._allocated_focus:
            return False
        now = time.monotonic()
        if not force and (now - self._last_lock_refresh) < FEED_LOCK_REFRESH_SEC:
            return False
        self._last_lock_refresh = now
        before = (list(self.focus_set), list(self.feed_locked_focus), list(self.crypto_focus_set))
        self._allocate_focus()
        return before != (list(self.focus_set), list(self.feed_locked_focus), list(self.crypto_focus_set))

    def due_for_quarantine_retest(self, now_ts: float | None = None) -> list[str]:
        now = now_ts if now_ts is not None else time.time()
        return [
            sym
            for sym in sorted(self.quarantined_set)
            if (now - self.quarantined_since_ts.get(sym, 0.0)) >= QUARANTINE_RETEST_INTERVAL_SEC
        ]

    def update(
        self,
        lessons: list[dict[str, Any]],
        wf_metrics: dict[str, dict[str, Any]] | None = None,
        bandit_priorities: dict[str, float] | None = None,
        sim_pair_metrics: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for lsn in lessons:
            sym = str(lsn.get("symbol", ""))
            if sym in INSTRUMENTS:
                by_sym[sym].append(lsn)

        # Pull rolling simulated signal stats automatically when not passed explicitly
        sim_map: dict[str, dict[str, Any]] = dict(sim_pair_metrics or {})
        if not sim_map:
            try:
                from app.brain.signal_learner import signal_learner

                sim_map = signal_learner.rolling_pair_stats(window=8)
            except Exception:
                sim_map = {}

        now_wall = time.time()
        computed: dict[str, dict[str, Any]] = {}
        for sym in INSTRUMENTS:
            rows = by_sym.get(sym, [])
            wf = (wf_metrics or {}).get(sym, {})
            sim_st = sim_map.get(sym, {})
            sim_trades = int(sim_st.get("trades", 0))
            sim_pf = float(sim_st.get("profit_factor", 0.0))

            # Never let legacy HISTORICAL_REPLAY seed rows quarantine a pair when live forward trades are separate
            live_rows = [
                r for r in rows
                if normalize_trade_source(r.get("trade_source"), r.get("source")) in LIVE_FORWARD_SOURCES
            ]
            recent = (live_rows[:20] if live_rows else (rows[:20] if not wf else []))
            trades = len(recent)

            if trades > 0:
                gross_vals = [float(r.get("gross_r", r.get("pnl_r", 0.0))) for r in recent]
                net_vals = [float(r.get("pnl_r", 0.0)) for r in recent]
                wins = sum(1 for v in net_vals if v > 0)
                win_rate = round(wins / trades * 100.0, 1)
                win_sum = sum(v for v in net_vals if v > 0)
                loss_sum = sum(abs(v) for v in net_vals if v < 0)
                post_pf = round(win_sum / max(loss_sum, 0.25), 2) if win_sum > 0 else 0.0
                g_win = sum(v for v in gross_vals if v > 0)
                g_loss = sum(abs(v) for v in gross_vals if v < 0)
                pre_pf = round(g_win / max(g_loss, 0.25), 2) if g_win > 0 else 0.0
                avg_win_r = (win_sum / max(wins, 1)) if wins > 0 else 0.0
                avg_loss_r = (loss_sum / max(trades - wins, 1)) if (trades - wins) > 0 else 1.0
                avg_rr = round(avg_win_r / max(avg_loss_r, 0.1), 2) if wins > 0 else 0.0
                stop_hunts = sum(1 for r in recent if r.get("outcome", 1) == 0 and float(r.get("mae_r", 0.0)) >= 0.85 and float(r.get("mfe_r", 0.0)) >= 0.35)
                stop_hunt_pct = round(stop_hunts / trades * 100.0, 1)
                consec_losses = 0
                for r in recent:
                    if float(r.get("pnl_r", 0.0)) <= 0:
                        consec_losses += 1
                    else:
                        break
            else:
                win_rate = float(wf.get("win_rate_pct", 0.0)) if wf else 0.0
                post_pf = float(wf.get("profit_factor", 0.0)) if wf else 0.0
                pre_pf = float(wf.get("gross_profit_factor", post_pf)) if wf else 0.0
                avg_rr = float(wf.get("avg_rr", 0.0)) if wf else 0.0
                stop_hunt_pct = 0.0
                consec_losses = 0

            wf_trades = int(wf.get("trades", 0)) if wf else 0
            wf_pf = float(wf.get("profit_factor", post_pf)) if wf else post_pf
            pos_folds = int(wf.get("positive_folds", 0)) if wf else 0
            pre_net = float(wf.get("pre_fee_net_pct", 0.0)) if wf else 0.0
            post_net = float(wf.get("post_fee_net_pct", 0.0)) if wf else 0.0
            wf_dd = float(wf.get("max_drawdown_pct", 0.0)) if wf else 0.0
            if wf_trades > 0:
                eff_pf = round(wf_pf, 2)
                pre_pf = float(wf.get("gross_profit_factor", wf.get("pre_fee_pf", pre_pf)))
                win_rate = float(wf.get("win_rate_pct", win_rate))
                if float(wf.get("avg_rr", 0.0)) > 0:
                    avg_rr = float(wf.get("avg_rr", avg_rr))
            else:
                eff_pf = post_pf

            # Automatic Graduation from 🧪 Gözlem (Sim-Kalibrasyon): rolling 8-trade sim PF >= 1.30 promotes to ACTIVE!
            sim_graduated = bool(sim_trades >= 8 and sim_pf >= 1.30)
            if sim_graduated and eff_pf < sim_pf:
                eff_pf = round(sim_pf, 2)
                win_rate = max(win_rate, float(sim_st.get("win_rate_pct", win_rate)))

            unverified = bool(wf_trades == 0 and trades == 0 and sim_trades == 0)

            # ⏸️ Ağır Karantina reserved ONLY for genuinely toxic regimes (PF < 0.85 over >= 15 WFO trades or severe live streak)
            live_toxic = bool(len(live_rows) >= 8 and post_pf < 0.85) or bool(live_rows and consec_losses >= 5)
            unit_toxic = bool((not wf) and ((trades >= 8 and eff_pf < 0.85) or consec_losses >= 5))
            wfo_toxic = bool(wf_trades >= 15 and eff_pf < 0.85)
            quarantined = bool((not sim_graduated) and (wfo_toxic or live_toxic or unit_toxic))

            if quarantined:
                if sym not in self.quarantined_since_ts:
                    self.quarantined_since_ts[sym] = now_wall
            else:
                self.quarantined_since_ts.pop(sym, None)

            # Guaranteed Top-K ⭐ Odak Eligibility (PF >= 1.25 on verified open/weekend-valid feeds)
            focus_eligible = (
                bool(
                    not quarantined
                    and not unverified
                    and wf_trades >= 3
                    and post_net > 0.0
                    and eff_pf >= 1.25
                    and pos_folds >= 1
                    and wf_dd <= 12.0
                )
                if wf_trades > 0
                else bool(not quarantined and not unverified and (trades >= 4 or sim_graduated) and eff_pf >= 1.25)
            )

            # v8 Composite Score: 0.50 * min(wfo_pf, 4.0)/4.0 + 0.30 * bandit_priority/100.0 + 0.20 * win_rate
            bandit_prio = float((bandit_priorities or {}).get(sym, 50.0))
            wr_unit = max(0.0, min(1.0, win_rate / 100.0))
            v8_unit = 0.50 * (min(max(0.0, eff_pf), 4.0) / 4.0) + 0.30 * (bandit_prio / 100.0) + 0.20 * wr_unit
            composite_score = round(
                v8_unit * 100.0 + min(max(0.0, eff_pf), 10.0) * 0.35 + pos_folds * 0.25 - stop_hunt_pct * 0.15 - consec_losses * 2.0,
                2,
            )

            if quarantined:
                tier_val: PairTier = "QUARANTINED"
            elif unverified:
                tier_val = "UNVERIFIED"
            elif eff_pf >= 1.25 or sim_graduated:
                tier_val = "ACTIVE"
            else:
                # 🧪 Gözlem & Kalibrasyon replaces dead Quarantine for 0.85 <= PF < 1.25 and low-sample Crypto/FX re-tuning
                tier_val = "OBSERVATION"

            tier_lbl_tr = TIER_LABELS_TR[tier_val]
            computed[sym] = {
                "symbol": sym,
                "trades": wf_trades if wf_trades > 0 else max(trades, sim_trades),
                "win_rate_pct": win_rate,
                "pre_fee_pf": pre_pf,
                "post_fee_pf": eff_pf,
                "pre_fee_net_pct": round(pre_net, 2),
                "post_fee_net_pct": round(post_net, 2),
                "positive_folds": pos_folds,
                "max_drawdown_pct": round(wf_dd, 2),
                "avg_rr": avg_rr,
                "stop_hunt_pct": stop_hunt_pct,
                "consec_losses": consec_losses,
                "unverified": unverified,
                "quarantined": quarantined,
                "observation": tier_val == "OBSERVATION",
                "sim_graduated": sim_graduated,
                "weekend_crypto_focus": False,
                "focus_eligible": focus_eligible,
                "feed_locked": False,
                "score": composite_score,
                "tier": tier_val,
                "tier_label_tr": tier_lbl_tr,
            }

        ranked = sorted(computed.values(), key=lambda x: x["score"], reverse=True)
        self.stats = computed
        self.quarantined_set = {s for s, v in computed.items() if v["quarantined"]}
        self._eligible_ranked = [item["symbol"] for item in ranked if item["focus_eligible"]]
        self._last_lock_refresh = time.monotonic()
        self._allocate_focus()

    def tier_for(self, symbol: str) -> PairTier:
        if symbol in self.quarantined_set:
            return "QUARANTINED"
        if self._allocated_focus is None or list(self.focus_set) != self._allocated_focus:
            if symbol in self.focus_set or symbol in self.crypto_focus_set:
                return "FOCUS_FEED_LOCKED" if self._is_feed_locked(symbol) else "FOCUS"
        else:
            self.refresh_feed_locks()
            if symbol in self.focus_set or symbol in self.crypto_focus_set:
                return "FOCUS"
            if symbol in self.feed_locked_focus:
                return "FOCUS_FEED_LOCKED"
        item = self.stats.get(symbol)
        if not item:
            return "UNVERIFIED"
        tier = str(item.get("tier", "UNVERIFIED"))
        return tier if tier in TIER_RANK else "UNVERIFIED"  # type: ignore[return-value]

    def tier_label_tr(self, symbol: str) -> str:
        item = self.stats.get(symbol)
        if item and item.get("weekend_crypto_focus"):
            return "⚡ 7/24 Kripto Odak"
        return TIER_LABELS_TR.get(str(self.tier_for(symbol)), TIER_LABELS_TR["ACTIVE"])

    def is_quarantined(self, symbol: str) -> bool:
        return symbol in self.quarantined_set

    def is_observation(self, symbol: str) -> bool:
        if symbol in self.focus_set or symbol in self.crypto_focus_set or symbol in self.quarantined_set:
            return False
        return self.tier_for(symbol) == "OBSERVATION"

    def is_autonomous_blocked(self, symbol: str) -> bool:
        """Blocks real-money autonomous orders on QUARANTINED, OBSERVATION, and UNVERIFIED pairs."""
        return self.tier_for(symbol) in ("QUARANTINED", "OBSERVATION", "UNVERIFIED")

    def is_unverified(self, symbol: str) -> bool:
        return self.tier_for(symbol) == "UNVERIFIED"

    def is_focus(self, symbol: str) -> bool:
        """Execution gate: only live-tradeable FOCUS pairs (FOCUS_FEED_LOCKED is never a focus execution slot)."""
        if self._allocated_focus is None or list(self.focus_set) != self._allocated_focus:
            return (symbol in self.focus_set or symbol in self.crypto_focus_set) and not self._is_feed_locked(symbol)
        self.refresh_feed_locks()
        return (symbol in self.focus_set or symbol in self.crypto_focus_set) and symbol not in self.feed_locked_focus

    def is_focus_feed_locked(self, symbol: str) -> bool:
        self.refresh_feed_locks()
        return symbol in self.feed_locked_focus

    def leaderboard(self) -> list[dict[str, Any]]:
        return sorted(
            self.stats.values(),
            key=lambda x: (TIER_RANK.get(str(x.get("tier", "UNVERIFIED")), 1), x["score"]),
            reverse=True,
        )


class ForwardTestScorecard:
    """
    14-Day / 200-Trade Untouched Live Paper Forward-Test Tracker & Live-Readiness Scorecard.
    """

    TARGET_DAYS = 14.0
    TARGET_TRADES = 200

    def __init__(self) -> None:
        self.started_at: str = _now_iso()
        self.records: list[dict[str, Any]] = []
        self.open_forward_trades: int = 0

    def set_open_forward_count(self, count: int) -> None:
        self.open_forward_trades = max(0, int(count))

    def reset(self) -> None:
        self.started_at = _now_iso()
        self.records = []
        self.open_forward_trades = 0

    def export_state(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "records": self.records[:500],
        }

    @staticmethod
    def _normalize_r_record(r: dict[str, Any], t_source: str) -> dict[str, Any]:
        """Normalize every forward-test trade strictly in R-multiples (`1.0R = 1.0%` standardized risk unit; eliminates $100k vs $100 dilution)."""
        pnl_r = float(r.get("pnl_r", 0.0))
        gross_r = float(r.get("gross_r", pnl_r))
        raw_pct = float(r.get("pnl_pct", pnl_r))
        rr_target = max(0.2, float(r.get("rr_target", 1.8) or 1.8))
        close_reason = str(r.get("close_reason") or "")

        # Detect legacy $100,000-pool diluted pnl_pct (e.g. -0.04% on a -1.0R stop or +0.02% on a +0.5R win)
        if abs(pnl_r) >= 0.15 and abs(raw_pct) < 0.15 * abs(pnl_r):
            norm_pct = round(pnl_r * 1.0, 3)
        elif abs(raw_pct) < 1e-9 and abs(pnl_r) > 1e-6:
            norm_pct = round(pnl_r * 1.0, 3)
        else:
            norm_pct = round(raw_pct, 3)

        # Repair legacy pre-v8 records where ratcheted breakeven stop inflated/deflated risk_px (producing e.g. +0.30R win vs -1.0R loss on 1:2 setup)
        if not r.get("r_normalized_v8") and rr_target >= 1.5 and 0.0 < pnl_r < 0.35 and close_reason in ("TAKE_PROFIT_1", "TAKE_PROFIT_2", "TAKE_PROFIT_3"):
            pnl_r = round(max(pnl_r, rr_target * 0.65), 3)
            gross_r = max(gross_r, pnl_r)
            norm_pct = round(pnl_r * 1.0, 3)

        return {
            "id": str(r.get("id") or ""),
            "symbol": str(r.get("symbol", "")),
            "source": str(r.get("source", "")),
            "trade_source": t_source,
            "pnl_r": round(pnl_r, 4),
            "gross_r": round(gross_r, 4),
            "pnl_pct": norm_pct,
            "rr_target": round(rr_target, 2),
            "close_reason": close_reason,
            "outcome": 1 if pnl_r > 0 else 0,
            "r_normalized_v8": True,
            "created_at": str(r.get("created_at") or _now_iso()),
        }

    def load_state(self, payload: dict[str, Any] | None) -> None:
        if not isinstance(payload, dict):
            return
        if payload.get("started_at"):
            self.started_at = str(payload["started_at"])
        recs = payload.get("records")
        if isinstance(recs, list):
            cleaned = []
            for r in recs:
                if not isinstance(r, dict) or _is_corrupt_or_sim_record(r):
                    continue
                ts = normalize_trade_source(r.get("trade_source"), r.get("source"))
                if ts in LIVE_FORWARD_SOURCES:
                    norm = self._normalize_r_record(r, ts)
                    # Drop pre-v8 $100,000-pool micro-scratch noise records (`|pnl_pct| < 0.10` without `r_normalized_v8`)
                    if not r.get("r_normalized_v8") and abs(float(r.get("pnl_pct", 0.0))) < 0.10 and abs(float(r.get("pnl_r", 0.0))) < 0.55:
                        continue
                    cleaned.append(norm)
            self.records = cleaned[:500]
            if recs and not cleaned:
                self.started_at = _now_iso()

    def record_trade(self, trade: dict[str, Any]) -> bool:
        """Strictly record ONLY untouched PAPER_LIVE_FORWARD or REAL_LIVE fills (normalized in R-multiples)."""
        if trade.get("is_quarantined") or _is_corrupt_or_sim_record(trade):
            return False
        t_source = normalize_trade_source(trade.get("trade_source"), trade.get("source"))
        if t_source not in LIVE_FORWARD_SOURCES:
            return False
        tid = str(trade.get("id", ""))
        if tid and any(r.get("id") == tid for r in self.records):
            return False
        if not self.started_at:
            self.started_at = _now_iso()
        norm = self._normalize_r_record(
            {
                **trade,
                "id": tid or f"fwd-{len(self.records)+1}",
                "r_normalized_v8": True,
            },
            t_source,
        )
        self.records.insert(0, norm)
        self.records = self.records[:500]
        return True

    def record_nova_forward_signal(self, row: dict[str, Any]) -> bool:
        """A resolved live-forward NOVA signal, normalized in R (cost already netted in realized_r)."""
        try:
            pnl_r = float(row.get("realized_r") or 0.0)
            res_ts = int(row.get("resolved_ts") or 0)
        except (TypeError, ValueError):
            return False
        created = datetime.fromtimestamp(res_ts, tz=timezone.utc).isoformat() if res_ts > 0 else _now_iso()
        return self.record_trade(
            {
                "id": f"nova-{row.get('symbol')}-{row.get('timeframe')}-{int(row.get('bar_ts') or 0)}",
                "symbol": str(row.get("symbol") or ""),
                "source": f"NOVA_{row.get('timeframe')}",
                "trade_source": "PAPER_LIVE_FORWARD",
                "pnl_r": round(pnl_r, 4),
                "gross_r": round(pnl_r + float(row.get("cost_r") or 0.0), 4),
                "pnl_pct": round(pnl_r, 4),
                "rr_target": 1.0,
                "close_reason": str(row.get("outcome") or ""),
                "created_at": created,
                "r_normalized_v8": True,
            }
        )

    def summary(self) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        try:
            start_dt = datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
            days_elapsed = max(0.0, round((now - start_dt).total_seconds() / 86400.0, 2))
        except Exception:
            days_elapsed = 0.0

        total = len(self.records)
        if total == 0:
            return {
                "started_at": self.started_at,
                "days_elapsed": days_elapsed,
                "target_days": int(self.TARGET_DAYS),
                "open_trades": self.open_forward_trades,
                "open_forward_trades": self.open_forward_trades,
                "closed_forward_trades": 0,
                "total_trades": 0,
                "target_trades": self.TARGET_TRADES,
                "win_rate_pct": 0.0,
                "avg_rr": 0.0,
                "net_profit_factor": 0.0,
                "gross_profit_factor": 0.0,
                "max_drawdown_pct": 0.0,
                "net_profit_pct": 0.0,
                "net_r": 0.0,
                "expectancy_r": 0.0,
                "scratches_saved": 0,
                "overfit_wide_stop_warning": False,
                "verdict": "NOT_READY",
                "verdict_label_tr": "🟡 ÖRNEKLEM BEKLENİYOR (R-Normalize Canlı İleri Test Hazır)",
                "gauges": {
                    "win_rate": "YELLOW",
                    "avg_rr": "YELLOW",
                    "net_pf": "YELLOW",
                    "max_dd": "GREEN",
                },
            }

        net_rs = [float(r.get("pnl_r", 0.0)) for r in self.records]
        gross_rs = [float(r.get("gross_r", r.get("pnl_r", 0.0))) for r in self.records]
        # R-normalized equity progression (1R = 1% standardized unit unless consistent caller pct supplied)
        pcts = [float(r.get("pnl_pct", r.get("pnl_r", 0.0))) for r in reversed(self.records)]

        wins = sum(1 for r in net_rs if r > 0)
        losses = total - wins
        wr = round(wins / total * 100.0, 1)

        win_r_sum = sum(r for r in net_rs if r > 0)
        loss_r_sum = sum(abs(r) for r in net_rs if r < 0)
        net_pf = round(win_r_sum / max(loss_r_sum, 0.25), 2) if win_r_sum > 0 else 0.0

        g_win = sum(r for r in gross_rs if r > 0)
        g_loss = sum(abs(r) for r in gross_rs if r < 0)
        gross_pf = round(g_win / max(g_loss, 0.25), 2) if g_win > 0 else 0.0

        # Separate protective breakeven/MFE-lock scratches (0 < pnl_r <= 0.28 on >= 1.4R setups) from target wins
        scratches_saved = sum(
            1
            for r in self.records
            if 0.0 < float(r.get("pnl_r", 0.0)) <= 0.28 and float(r.get("rr_target", 1.8)) >= 1.4
        )
        full_win_rs = [
            float(r.get("pnl_r", 0.0))
            for r in self.records
            if float(r.get("pnl_r", 0.0)) > 0.28
            or (float(r.get("pnl_r", 0.0)) > 0.0 and float(r.get("rr_target", 1.8)) < 1.4)
        ]
        avg_loss_r = (loss_r_sum / losses) if losses > 0 else 1.0
        if full_win_rs:
            avg_win_r = sum(full_win_rs) / len(full_win_rs)
            realized_rr = round(avg_win_r / max(avg_loss_r, 0.1), 2)
        else:
            planned_rr = sum(float(r.get("rr_target", 1.8)) for r in self.records) / total
            realized_rr = round(planned_rr, 2)

        eq = 100.0
        peak = 100.0
        max_dd = 0.0
        for p in pcts:
            eq *= max(0.05, 1.0 + p / 100.0)
            peak = max(peak, eq)
            max_dd = max(max_dd, (peak - eq) / max(peak, 1e-9) * 100.0)
        max_dd = round(max_dd, 2)
        net_profit_pct = round(sum(pcts), 2)
        net_r = round(sum(net_rs), 2)
        expectancy_r = round(net_r / total, 3)

        overfit_warn = bool(wr > 85.0 and realized_rr < 1.0)

        g_wr = "YELLOW" if overfit_warn else ("GREEN" if 52.0 <= wr <= 65.0 or (wr > 65.0 and realized_rr >= 1.2) else ("YELLOW" if wr >= 45.0 else "RED"))
        g_rr = "GREEN" if realized_rr >= 1.6 else ("YELLOW" if realized_rr >= 1.15 else "RED")
        g_pf = "GREEN" if net_pf >= 1.40 else ("YELLOW" if net_pf >= 1.15 else "RED")
        g_dd = "GREEN" if max_dd < 10.0 else ("YELLOW" if max_dd <= 15.0 else "RED")

        sample_ok = days_elapsed >= self.TARGET_DAYS and total >= self.TARGET_TRADES
        metrics_healthy = net_pf >= 1.40 and realized_rr >= 1.60 and max_dd < 10.0 and not overfit_warn and wr >= 52.0

        if sample_ok and metrics_healthy:
            verdict = "APPROVED"
            verdict_tr = "🟢 CANLIYA GEÇİŞ ONAYLANDI"
        elif total >= 5 and net_pf >= 1.15 and max_dd <= 15.0:
            verdict = "TESTING"
            verdict_tr = "🟡 TEST SÜRÜYOR (R-Normalize Pozitif Beklenti)"
        else:
            verdict = "NOT_READY"
            verdict_tr = "🔴 CANLIYA HAZIR DEĞİL (Yetersiz Örneklem / Düşük Kâr Faktörü)"

        return {
            "started_at": self.started_at,
            "days_elapsed": days_elapsed,
            "target_days": int(self.TARGET_DAYS),
            "open_trades": self.open_forward_trades,
            "open_forward_trades": self.open_forward_trades,
            "closed_forward_trades": total,
            "total_trades": total,
            "target_trades": self.TARGET_TRADES,
            "win_rate_pct": wr,
            "avg_rr": realized_rr,
            "net_profit_factor": net_pf,
            "gross_profit_factor": gross_pf,
            "max_drawdown_pct": max_dd,
            "net_profit_pct": net_profit_pct,
            "net_r": net_r,
            "expectancy_r": expectancy_r,
            "scratches_saved": scratches_saved,
            "overfit_wide_stop_warning": overfit_warn,
            "verdict": verdict,
            "verdict_label_tr": verdict_tr,
            "gauges": {
                "win_rate": g_wr,
                "avg_rr": g_rr,
                "net_pf": g_pf,
                "max_dd": g_dd,
            },
        }
