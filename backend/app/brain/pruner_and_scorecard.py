"""PairExpectancyPruner (Live-Feed-Aware Focus Top 6(+1) & Auto-Quarantine) + 14-Day Untouched Forward-Test Scorecard."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import time
from typing import Any, Callable, Literal

from app.brain.storage import LIVE_FORWARD_SOURCES, normalize_trade_source
from app.market.instruments import INSTRUMENTS

PairTier = Literal["FOCUS", "FOCUS_FEED_LOCKED", "ACTIVE", "QUARANTINED", "UNVERIFIED"]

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

TIER_LABELS_TR: dict[str, str] = {
    "FOCUS": "⭐ Odak Parite",
    "FOCUS_FEED_LOCKED": "⭐ Odak Adayı — Veri Kilitli",
    "ACTIVE": "Aktif",
    "QUARANTINED": "⏸️ Karantinada — Gölge Takip",
    "UNVERIFIED": "⏳ Doğrulama Bekliyor (Kilitli)",
}
TIER_RANK: dict[str, int] = {"FOCUS": 4, "FOCUS_FEED_LOCKED": 3, "ACTIVE": 2, "UNVERIFIED": 1, "QUARANTINED": 0}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_symbol_feed_locked(symbol: str) -> bool:
    """
    Structural live-feed lock check used for focus-slot allocation (monkeypatchable in tests).

    Locked  <=> a quote exists AND it is a delayed/fallback feed: `quote.is_fallback`, Yahoo-delayed provider,
               or `market_feed.quote_status() == "DELAYED"` (same definition as FeedParityGuard `is_fallback`).
    No quote yet (cold start / unit tests) => NOT locked (we never lock on missing evidence).
    Transient STALE / DISCONNECTED / weekend-closed states are deliberately NOT treated as a lock so that
    live-spot pairs (XAUUSD) never flip out of Focus because the market is temporarily closed.
    """
    try:
        from app.market.feed import market_feed
    except Exception:
        return False
    try:
        q = market_feed.quotes.get(symbol)
        if q is None:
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
        self.feed_locked_focus: list[str] = []
        self.quarantined_set: set[str] = set()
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
        """Assign FOCUS slots strictly to live-tradeable eligible pairs (score order); tag feed-locked ones."""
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
                locked.append(sym)
                continue
            item["feed_locked"] = False
            if len(focus) < self.max_focus_pairs or (
                len(focus) < self.max_focus_pairs_extended and self._is_elite_bonus(item)
            ):
                item["tier"] = "FOCUS"
                item["tier_label_tr"] = TIER_LABELS_TR["FOCUS"]
                focus.append(sym)
            else:
                item["tier"] = "ACTIVE"
                item["tier_label_tr"] = TIER_LABELS_TR["ACTIVE"]
        self.focus_set = focus
        self.feed_locked_focus = locked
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
        before = (list(self.focus_set), list(self.feed_locked_focus))
        self._allocate_focus()
        return before != (list(self.focus_set), list(self.feed_locked_focus))

    def update(self, lessons: list[dict[str, Any]], wf_metrics: dict[str, dict[str, Any]] | None = None) -> None:
        by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for lsn in lessons:
            sym = str(lsn.get("symbol", ""))
            if sym in INSTRUMENTS:
                by_sym[sym].append(lsn)

        computed: dict[str, dict[str, Any]] = {}
        for sym in INSTRUMENTS:
            rows = by_sym.get(sym, [])
            wf = (wf_metrics or {}).get(sym, {})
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

            # Ground Focus & Quarantine strictly on 126-Day Post-Fee Walk-Forward OOS + Live Forward truth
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

            live_bad = bool(len(live_rows) >= 6 and post_pf < 1.10) or bool(live_rows and consec_losses >= 4)
            unit_bad = bool((not wf) and ((trades >= 6 and eff_pf < 1.10) or consec_losses >= 4))
            unverified = bool(wf_trades == 0 and trades == 0)
            quarantined = bool(
                (wf_trades >= 10 and (wf_pf < 1.05 or post_net <= 0.0))
                or (wf and wf_trades < 10 and post_net <= 0.0)
                or live_bad
                or unit_bad
            )
            focus_eligible = (
                bool(
                    not quarantined
                    and not unverified
                    and wf_trades >= 10
                    and post_net > 0.0
                    and eff_pf >= 1.15
                    and pos_folds >= 3
                    and wf_dd <= 12.0
                )
                if wf_trades > 0
                else bool(not quarantined and not unverified and trades >= 6 and eff_pf >= 1.15)
            )
            composite_score = round(
                eff_pf * 32.0 + win_rate * 0.45 + avg_rr * 8.0 + pos_folds * 3.5 - stop_hunt_pct * 0.35 - consec_losses * 5.0,
                1,
            )
            tier_val: PairTier = "QUARANTINED" if quarantined else ("UNVERIFIED" if unverified else "ACTIVE")
            tier_lbl_tr = TIER_LABELS_TR[tier_val]
            computed[sym] = {
                "symbol": sym,
                "trades": wf_trades if wf_trades > 0 else trades,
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
        self.refresh_feed_locks()
        if symbol in self.focus_set:
            return "FOCUS"
        if symbol in self.feed_locked_focus:
            return "FOCUS_FEED_LOCKED"
        item = self.stats.get(symbol)
        if not item:
            return "UNVERIFIED"
        tier = str(item.get("tier", "UNVERIFIED"))
        return tier if tier in TIER_RANK else "UNVERIFIED"  # type: ignore[return-value]

    def tier_label_tr(self, symbol: str) -> str:
        return TIER_LABELS_TR.get(str(self.tier_for(symbol)), TIER_LABELS_TR["ACTIVE"])

    def is_quarantined(self, symbol: str) -> bool:
        return symbol in self.quarantined_set

    def is_unverified(self, symbol: str) -> bool:
        return self.tier_for(symbol) == "UNVERIFIED"

    def is_focus(self, symbol: str) -> bool:
        """Execution gate: only live-tradeable FOCUS pairs (FOCUS_FEED_LOCKED is never a focus execution slot)."""
        self.refresh_feed_locks()
        return symbol in self.focus_set and symbol not in self.feed_locked_focus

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
                    cleaned.append({**r, "trade_source": ts})
            self.records = cleaned[:500]
            if recs and not cleaned:
                self.started_at = _now_iso()

    def record_trade(self, trade: dict[str, Any]) -> bool:
        """Strictly record ONLY untouched PAPER_LIVE_FORWARD or REAL_LIVE fills (zero replay, SIM_TRIAL, outlier, or quarantine contamination)."""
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
        self.records.insert(
            0,
            {
                "id": tid or f"fwd-{len(self.records)+1}",
                "symbol": str(trade.get("symbol", "")),
                "source": str(trade.get("source", "")),
                "trade_source": t_source,
                "pnl_r": float(trade.get("pnl_r", 0.0)),
                "gross_r": float(trade.get("gross_r", trade.get("pnl_r", 0.0))),
                "pnl_pct": float(trade.get("pnl_pct", 0.0)),
                "rr_target": float(trade.get("rr_target", 1.8)),
                "outcome": int(trade.get("outcome", 1 if float(trade.get("pnl_r", 0.0)) > 0 else 0)),
                "created_at": str(trade.get("created_at") or _now_iso()),
            },
        )
        self.records = self.records[:500]
        return True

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
                "overfit_wide_stop_warning": False,
                "verdict": "NOT_READY",
                "verdict_label_tr": "🔴 CANLIYA HAZIR DEĞİL (Yetersiz Örneklem / Düşük Kâr Faktörü)",
                "gauges": {
                    "win_rate": "YELLOW",
                    "avg_rr": "YELLOW",
                    "net_pf": "RED",
                    "max_dd": "GREEN",
                },
            }

        net_rs = [float(r.get("pnl_r", 0.0)) for r in self.records]
        gross_rs = [float(r.get("gross_r", r.get("pnl_r", 0.0))) for r in self.records]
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

        avg_win_r = (win_r_sum / wins) if wins > 0 else 0.0
        avg_loss_r = (loss_r_sum / losses) if losses > 0 else 1.0
        realized_rr = round(avg_win_r / max(avg_loss_r, 0.1), 2) if wins > 0 else round(
            sum(float(r.get("rr_target", 1.8)) for r in self.records) / total, 2
        )

        eq = 100.0
        peak = 100.0
        max_dd = 0.0
        for p in pcts:
            eq *= 1.0 + p / 100.0
            peak = max(peak, eq)
            max_dd = max(max_dd, (peak - eq) / max(peak, 1e-9) * 100.0)
        max_dd = round(max_dd, 2)
        net_profit_pct = round(sum(pcts), 2)

        overfit_warn = bool(wr > 85.0 and realized_rr < 1.0)

        g_wr = "YELLOW" if overfit_warn else ("GREEN" if 52.0 <= wr <= 65.0 or (wr > 65.0 and realized_rr >= 1.2) else ("YELLOW" if wr >= 45.0 else "RED"))
        g_rr = "GREEN" if realized_rr >= 1.6 else ("YELLOW" if realized_rr >= 1.15 else "RED")
        g_pf = "GREEN" if net_pf >= 1.40 else ("YELLOW" if net_pf >= 1.15 else "RED")
        g_dd = "GREEN" if max_dd < 10.0 else ("YELLOW" if max_dd <= 15.0 else "RED")

        sample_ok = days_elapsed >= self.TARGET_DAYS or total >= self.TARGET_TRADES
        metrics_healthy = net_pf >= 1.40 and realized_rr >= 1.60 and max_dd < 10.0 and not overfit_warn and wr >= 52.0

        if sample_ok and metrics_healthy:
            verdict = "APPROVED"
            verdict_tr = "🟢 CANLIYA GEÇİŞ ONAYLANDI"
        elif total >= 10 and net_pf >= 1.15 and max_dd <= 15.0:
            verdict = "TESTING"
            verdict_tr = "🟡 TEST SÜRÜYOR"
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
