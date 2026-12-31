"""Isolated `/test` (`🧪 Test & Simülasyon`) Live Pair Test-Trading, Human-Like AI Trader & Closed-Loop ML Pipeline.

100% isolated from `⚡ Pro` and `💎 Kişisel Alan` real-broker books.
Every closed `/test` position (whether `🤖 AI_TRADER` or `👤 MANUAL`) feeds `brain_service.ingest_closed_test_trade`
with full 13-feature + 4-pillar entry snapshots, tick-level `MFE / MAE`, post-stop counterfactual tracking,
anti-noise sample weighting, Thompson Bandit updates, CalibrationRuleEngine synthesis, and non-blocking ML refits.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import math
import time
from typing import Any, Optional
import uuid

import pandas as pd

from app.brain.storage import BrainStorage
from app.execution import paper_broker as pb_exits
from app.execution.leverage import compute_position_telemetry
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.market.lots import (
    DEFAULT_MT5_MARGIN_LEVERAGE,
    compute_margin_liquidation_price,
    get_lot_meta,
    lot_to_notional_usd,
    normalize_lot,
    risk_usd_to_lot,
    usd_budget_to_lots_and_units,
    usd_per_price_unit_per_lot,
)
from app.market.schedule import evaluate_market_schedule
from app.quant import supertrend_4h as st4h
from app.quant.engine_lab import EXITS as _ENGINE_EXITS
from app.ai import agent_desk, fable_decider, tradingagents_shadow
from app.simulation import risk_gate

NOVA_ID = "NOVA"
HARMAN_ID = "HARMAN"
APEX_ID = "APEX"
NFI_ID = "NFI_V12"
ENGINE_PLAN_PROFILE = "ENGINE_PLAN"
_ENGINE_TOKENS = (NOVA_ID, HARMAN_ID, APEX_ID, st4h.ENGINE_ID, NFI_ID)


def E_DESCRIBE(plan: dict[str, Any]) -> str:  # noqa: N802
    ex = _ENGINE_EXITS.get(str(plan.get("name") or ""))
    return ex.describe_tr() if ex else "motor planı"


POOL_QUOTE_MAX_AGE_S = 90.0
HARMAN_SLOT_SEC = 7200  # 2h / 4h / 1d bars all close on 2-hour boundaries (UTC)
HARMAN_WINDOW_SEC = 45 * 60  # look for the new close's signal during this long after it
HARMAN_RECHECK_SEC = 600


async def live_quote(symbol: str) -> Any:
    """Latest quote: the core feed (6 crypto + majors); for the app's other pool pairs (e.g. SUI/USDT) the
    multi-exchange pool collector, if its price is fresh. Raises FeedUnavailableError-like errors when neither has one."""
    try:
        return await market_feed.get_latest_tick(symbol)
    except Exception:
        from types import SimpleNamespace

        from app.market.multi_exchange_collector import multi_exchange_collector

        snap = multi_exchange_collector.tickers.get(symbol)
        if snap is None or not snap.price or snap.price <= 0 or time.time() - float(snap.updated_ts or 0) > POOL_QUOTE_MAX_AGE_S:
            raise
        bid = float(snap.bid or snap.price)
        ask = float(snap.ask or snap.price)
        return SimpleNamespace(status="LIVE", price=float(snap.price), bid=bid, ask=ask, market_open=bool(snap.market_open))


def engine_tokens(value: Any) -> set[str]:
    """Engines in an `autonomous_engine` setting ("NOVA+HARMAN", "HARMAN+APEX", "APEX", "BOTH", "NONE", ...)."""
    raw = str(value or "").strip().upper()
    if raw == "NONE":
        return set()
    if raw == "BOTH":
        return {st4h.ENGINE_ID, NFI_ID}
    toks = {t.strip() for t in raw.split("+") if t.strip() in _ENGINE_TOKENS}
    return toks or {HARMAN_ID}


def normalize_engine_setting(value: Any) -> str:
    if str(value or "").strip().upper() == "NONE":
        return "NONE"
    toks = engine_tokens(value)
    if toks == {st4h.ENGINE_ID, NFI_ID}:
        return "BOTH"
    return "+".join(t for t in _ENGINE_TOKENS if t in toks)
from app.simulation.test_reporting import build_test_daily_report, istanbul_day_bounds


def is_symbol_market_open(symbol: str) -> bool:
    return bool(evaluate_market_schedule(symbol).market_open)
from app.personal.service import (
    ALLOWED_TIMEFRAMES,
    _clamp_float,
    _clamp_timeframe_atr,
    _estimate_roundtrip_fee_usd,
    default_strategy_params,
    personal_service,
)
from app.utils.fast_json import dumps_str as fast_dumps_str

logger = logging.getLogger("quantum_edge.test_workspace")

COUNTERFACTUAL_WINDOW_SEC = 2700.0  # 45-minute post-SL counterfactual observation window
AUTONOMOUS_DIRECTION_COOLDOWN_SEC = 1800.0  # 30-minute (6x5m) anti-overtrading cooldown per (symbol, direction)

AUTONOMOUS_MODE_PRESETS: dict[str, tuple[float, float]] = {
    "ACTIVE": (60.0, 1.75),
    "BALANCED": (68.0, 1.85),
    "SNIPER": (78.0, 2.15),
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _session_code_for_utc(hour_utc: int) -> str:
    if 13 <= hour_utc < 17:
        return "LDN_NY_OVERLAP"
    if 7 <= hour_utc < 13:
        return "LONDON"
    if 17 <= hour_utc < 22:
        return "NEW_YORK"
    return "ASIA"


def passes_nova_oos_quality_floor(
    nova_tf: str,
    n_oos: int,
    wr_oos: float | None,
    pf_oos: float | None,
) -> bool:
    """Hard OOS quality floor for autonomous NOVA entries (zero fallthrough to unverified or <58% OOS cells)."""
    if wr_oos is None or pf_oos is None:
        return False
    n = int(n_oos or 0)
    wr = float(wr_oos)
    pf = float(pf_oos)
    tf = str(nova_tf or "15m").strip().lower()
    if tf in ("1m", "5m"):
        return n >= 10 and wr >= 60.0 and pf >= 1.25
    return (n >= 8 and wr >= 58.0 and pf >= 1.18) or (n >= 6 and wr >= 64.0 and pf >= 1.30)


def compute_nova_candidate_sort_key(
    symbol: str,
    nova_tf: str,
    wr_oos: float,
    pf_oos: float,
) -> tuple[int, float, str, str]:
    """Ranks verified NOVA cells by expected edge (`wr_oos * min(pf_oos, 3.5)`), preferring 15m/30m/1h/10m & Gold 1m/5m."""
    tf = str(nova_tf or "15m").strip().lower()
    sym_u = str(symbol or "").strip().upper()
    if tf in ("15m", "30m", "1h", "10m", "4h") or (sym_u == "XAUUSD" and tf in ("1m", "5m")):
        tf_pref = 0
    elif tf == "5m":
        tf_pref = 1
    else:
        tf_pref = 2
    edge_score = float(wr_oos) * min(max(0.0, float(pf_oos)), 3.5)
    return (tf_pref, -round(edge_score, 4), sym_u, tf)


def compute_risk_normalized_nova_sizing(
    *,
    symbol: str,
    entry_price: float,
    sl_dist: float,
    equity_usd: float,
    risk_pct: float = 1.0,
    stake_usd: float = 20.0,
    used_margin_usd: float = 0.0,
    budget_cap_usd: float = 100.0,
    mt5_margin_leverage: int = 200,
) -> Optional[dict[str, float]]:
    """
    Equal-Dollar-Risk (`1R`) Position Sizing across FX, Gold, Indices & Crypto:
      `target_risk_usd = clamp(equity_usd * (risk_pct / 100.0), 0.75, equity_usd * 0.015)`
      (`1R = $1.00` on `$100` equity with `risk_pct = 1.0%`), capped safely by asset-class leverage & margin headroom.
    """
    spec = get_instrument(symbol)
    ep = float(entry_price or 0.0)
    sd = abs(float(sl_dist or 0.0))
    if ep <= 0.0 or sd <= 0.0:
        return None

    eq = max(10.0, float(equity_usd or 100.0))
    rp = max(0.1, min(25.0, float(risk_pct or 1.0)))
    target_risk_usd = min(eq * 0.015, max(0.75, eq * (rp / 100.0)))

    avail_margin = max(0.0, float(budget_cap_usd) * 0.88 - float(used_margin_usd))
    max_trade_margin = min(max(1.0, float(stake_usd)), avail_margin)
    if max_trade_margin < 0.50:
        return None

    unit_val = max(usd_per_price_unit_per_lot(spec.symbol, ep), 1e-9)
    one_lot_notional = max(lot_to_notional_usd(spec.symbol, 1.0, ep), 1e-9)
    raw_lot = target_risk_usd / max(sd * unit_val, 1e-9)
    raw_notional = raw_lot * one_lot_notional

    if spec.asset_class == "CRYPTO":
        max_crypto_lev = 5.0
        max_notional = max_trade_margin * max_crypto_lev
        capped_notional = min(raw_notional, max_notional)
        eff_lot = round(max(1e-6, capped_notional / one_lot_notional), 6)
        req_lev = int(math.ceil(capped_notional / max(max_trade_margin, 1e-6)))
        eff_lev = float(max(1, min(5, max(3, req_lev))))
        margin_used = round(min(max_trade_margin, max(0.05, capped_notional / eff_lev)), 2)
    else:
        eff_mt5_lev = float(mt5_margin_leverage if mt5_margin_leverage in (100, 200, 500) else DEFAULT_MT5_MARGIN_LEVERAGE)
        max_notional = max_trade_margin * eff_mt5_lev
        capped_notional = min(raw_notional, max_notional)
        eff_lot = round(max(1e-6, capped_notional / one_lot_notional), 6)
        eff_lev = eff_mt5_lev
        margin_used = round(min(max_trade_margin, max(0.05, capped_notional / eff_mt5_lev)), 2)

    sl_loss_usd = round(eff_lot * unit_val * sd, 4)
    return {
        "target_risk_usd": round(target_risk_usd, 4),
        "lot_size": eff_lot,
        "notional_usd": round(capped_notional, 2),
        "margin_used_usd": margin_used,
        "effective_leverage": eff_lev,
        "sl_loss_usd": max(0.05, sl_loss_usd),
    }


SIM_MAX_HOLD_BARS: dict[str, int] = {
    "1m": 45,
    "5m": 36,
    "10m": 30,
    "15m": 28,
    "30m": 44,
    "1h": 30,
    "4h": 24,
}
DEFAULT_NOVA_ACTIVE_TIMEFRAMES: tuple[str, ...] = ("5m", "10m", "15m", "30m", "1h", "4h")


def default_test_workspace_config() -> dict[str, Any]:
    return {
        "starting_balance_usd": 100.0,
        "order_budget_usd": 100.0,
        "risk_pct": 1.0,
        "max_leverage": 3,
        "mt5_margin_leverage": 200,
        "default_symbol": "XAUUSD",
        "default_timeframe": "5m",
        "autonomous_enabled": True,
        "autonomous_mode_preset": "ACTIVE",
        "autonomous_stake_usd": 20.0,
        "autonomous_strategy": "PRO",
        # V12.5 + V12.6 Pure NOVA autonomous engine default focused on positive-expectancy 5m..4h cells
        # (`1m` remains 100% interactive via UI toggle whenever manually enabled).
        "autonomous_engine": NOVA_ID,
        "nova_active_timeframes": list(DEFAULT_NOVA_ACTIVE_TIMEFRAMES),
        # HARMAN's final decision: DECIDE = Claude Fable 5.2 takes or skips each candidate and sizes it (0.5-1.5x);
        # SHADOW = HARMAN decides, Fable's verdict is only recorded; OFF = no Fable (app/ai/fable_decider.py).
        "fable_mode": "DECIDE",
        "autonomous_scope": "ALL_LIVE",
        "buy_sell_ai_mode": True,
        "max_open_test_positions": 4,
    }


class TestSimulationWorkspaceService:
    """Dedicated zero-risk Live Pair Test-Trading, Human-Like AI Trader & Closed-Loop ML Lab (`/test`)."""

    def __init__(self, storage: BrainStorage | None = None) -> None:
        self._explicit_storage = storage
        self._config_cache: dict[str, Any] | None = None
        self._cooldowns: dict[tuple[str, str], float] = {}
        self._pair_chop_cooldown_until: dict[str, float] = {}
        self._counterfactual_watchers: dict[str, dict[str, Any]] = {}
        self._trader_activity_log: list[dict[str, Any]] = []
        # Supertrend 4h: last closed bar checked per pair, retry time when history lagged, per-bar scan tally
        self._st_checked_bar: dict[str, int] = {}
        self._harman_checked_hour: dict[str, int] = {}  # last check time per pair
        self._harman_done_slot: dict[str, int] = {}
        self._harman_taken: set[tuple[str, int]] = set()
        self._apex_checked_hour: dict[str, int] = {}
        self._apex_done_slot: dict[str, int] = {}
        self._apex_taken: set[tuple[str, int]] = set()
        self._nova_taken: set[tuple[str, str, int]] = set()
        self._nova_checked_bucket: dict[tuple[str, str], int] = {}
        self._nova_tf_scan_cursor: int = 0
        self._fable_tasks: set[Any] = set()
        self._risk_logged: dict[tuple[str, str], float] = {}
        self._st_retry_at: dict[str, float] = {}
        self._st_bar_tally: dict[int, dict[str, int]] = {}
        self._engine_dispatch_cursor: int = 0
        self._lock = asyncio.Lock()

    def _storage(self) -> BrainStorage:
        if self._explicit_storage is not None:
            return self._explicit_storage
        from app.brain.meta_learner import brain_service

        return brain_service.storage

    def _append_trader_log(self, symbol: str, kind: str, message_tr: str) -> None:
        self._trader_activity_log.insert(
            0,
            {
                "id": f"tlog-{uuid.uuid4().hex[:8]}",
                "ts": _now_iso(),
                "symbol": symbol,
                "kind": kind,
                "message_tr": message_tr,
            },
        )
        self._trader_activity_log = self._trader_activity_log[:40]

    @staticmethod
    def _normalize_config(raw: dict[str, Any] | None) -> dict[str, Any]:
        base = default_test_workspace_config()
        if isinstance(raw, dict):
            base.update(raw)
        sym = str(base.get("default_symbol") or "XAUUSD")
        base["default_symbol"] = sym if sym in INSTRUMENTS else "XAUUSD"
        tf = str(base.get("default_timeframe") or "5m")
        base["default_timeframe"] = tf if tf in ALLOWED_TIMEFRAMES else "5m"
        base["starting_balance_usd"] = round(_clamp_float(base.get("starting_balance_usd"), 1.0, 1_000_000.0, 100.0), 2)
        base["order_budget_usd"] = round(
            _clamp_float(base.get("order_budget_usd"), 1.0, 1_000_000.0, base["starting_balance_usd"]),
            2,
        )
        base["risk_pct"] = round(_clamp_float(base.get("risk_pct"), 0.1, 25.0, 1.0), 2)
        base["max_leverage"] = max(1, min(20, int(base.get("max_leverage") or 3)))
        mt5_lev = int(base.get("mt5_margin_leverage") or 200)
        base["mt5_margin_leverage"] = mt5_lev if mt5_lev in (100, 200, 500) else 200
        base["autonomous_enabled"] = bool(base.get("autonomous_enabled", True))
        preset = str(base.get("autonomous_mode_preset") or "ACTIVE").upper()
        base["autonomous_mode_preset"] = preset if preset in AUTONOMOUS_MODE_PRESETS else "ACTIVE"
        base["autonomous_stake_usd"] = round(_clamp_float(base.get("autonomous_stake_usd"), 1.0, 100_000.0, 20.0), 2)
        strat = str(base.get("autonomous_strategy") or "PRO").upper()
        base["autonomous_strategy"] = strat if strat in ("PRO", "PERSONAL") else "PRO"
        has_explicit_engine = isinstance(raw, dict) and "autonomous_engine" in raw
        base["autonomous_engine"] = normalize_engine_setting(base.get("autonomous_engine"))
        if not has_explicit_engine:
            base["harman_default_v1"] = True
            base["nfi_off_v1"] = True
        if not base.get("harman_default_v1"):
            # HARMAN comes switched on (owner's request, once): added to whatever engines were chosen before.
            # After this the owner's own switches decide; it is never forced back on.
            toks = engine_tokens(base["autonomous_engine"]) | {HARMAN_ID}
            base["autonomous_engine"] = normalize_engine_setting("+".join(toks))
            base["harman_default_v1"] = True
        if not base.get("nfi_off_v1"):
            # NFI v12 lost money after costs in 2024, 2025 and 2026; the owner asked to switch it off (once)
            toks = engine_tokens(base["autonomous_engine"]) - {NFI_ID}
            base["autonomous_engine"] = normalize_engine_setting("+".join(toks) or HARMAN_ID)
            base["nfi_off_v1"] = True
        base["fable_mode"] = fable_decider.normalize_mode(base.get("fable_mode"))
        base["risk_max_daily_loss_pct"] = round(_clamp_float(base.get("risk_max_daily_loss_pct"), 0.5, 50.0, 5.0), 2)
        base["risk_max_drawdown_pct"] = round(_clamp_float(base.get("risk_max_drawdown_pct"), 2.0, 90.0, 25.0), 2)
        base["risk_max_same_side_crypto"] = max(1, min(20, int(base.get("risk_max_same_side_crypto") or 3)))
        base["risk_suspended"] = bool(base.get("risk_suspended", False))
        a_scope = str(base.get("autonomous_scope") or "ALL_LIVE").upper()
        base["autonomous_scope"] = a_scope if a_scope in ("ALL_LIVE", "ACTIVE_PAIR", "FOCUS_PAIRS") else "ALL_LIVE"
        valid_nova_tfs = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
        raw_ntfs = base.get("nova_active_timeframes")
        if isinstance(raw_ntfs, list):
            cleaned_tfs = [str(t).strip().lower() for t in raw_ntfs if str(t).strip().lower() in valid_nova_tfs]
            base["nova_active_timeframes"] = list(dict.fromkeys(cleaned_tfs)) or list(DEFAULT_NOVA_ACTIVE_TIMEFRAMES)
        else:
            base["nova_active_timeframes"] = list(DEFAULT_NOVA_ACTIVE_TIMEFRAMES)
        base["buy_sell_ai_mode"] = bool(base.get("buy_sell_ai_mode", True))
        base["max_open_test_positions"] = max(1, min(50, int(base.get("max_open_test_positions") or 4)))
        return base

    async def get_config(self) -> dict[str, Any]:
        if self._config_cache is not None:
            return dict(self._config_cache)
        st = self._storage()
        saved = await st.load_test_workspace_config()
        if saved is None:
            await st.reset_test_workspace_trades()
            self._counterfactual_watchers.clear()
            norm = self._normalize_config(None)
            norm["nova_mtf_default_v1"] = True
            norm["nova_pure_v12_5"] = True
            norm["v12_5_risk_norm_baseline_reset"] = True
            norm["v12_6_focus_5m_4h_default"] = True
            await st.save_test_workspace_config(norm)
            self._config_cache = dict(norm)
            return dict(norm)

        migrated = dict(saved)
        need_save = False
        if not migrated.get("nova_pure_v12_5"):
            cur_eng = str(migrated.get("autonomous_engine") or "").strip().upper()
            migrated["autonomous_engine"] = "NONE" if cur_eng == "NONE" else NOVA_ID
            migrated["harman_default_v1"] = True
            migrated["nfi_off_v1"] = True
            migrated["nova_mtf_default_v1"] = True
            migrated["nova_pure_v12_5"] = True
            need_save = True
        if not migrated.get("v12_5_risk_norm_baseline_reset"):
            # One-time V12.5 clean $100.00 simulation baseline reset (never touches quantum_brain.db AI lessons or qe_nova_signals.db)
            await st.reset_test_workspace_trades()
            self._counterfactual_watchers.clear()
            migrated["starting_balance_usd"] = 100.0
            migrated["order_budget_usd"] = 100.0
            migrated["v12_5_risk_norm_baseline_reset"] = True
            need_save = True
        if not migrated.get("v12_6_focus_5m_4h_default"):
            # One-time V12.6 default scan focus on positive-expectancy 5m..4h cells (1m remains manually toggleable in UI)
            cur_tfs = migrated.get("nova_active_timeframes")
            if isinstance(cur_tfs, list):
                filtered_tfs = [str(t).strip().lower() for t in cur_tfs if str(t).strip().lower() != "1m"]
                migrated["nova_active_timeframes"] = filtered_tfs or list(DEFAULT_NOVA_ACTIVE_TIMEFRAMES)
            else:
                migrated["nova_active_timeframes"] = list(DEFAULT_NOVA_ACTIVE_TIMEFRAMES)
            migrated["v12_6_focus_5m_4h_default"] = True
            need_save = True

        norm = self._normalize_config(migrated)
        norm["nova_mtf_default_v1"] = True
        norm["nova_pure_v12_5"] = True
        norm["v12_5_risk_norm_baseline_reset"] = True
        norm["v12_6_focus_5m_4h_default"] = True
        if need_save:
            await st.save_test_workspace_config(norm)
        self._config_cache = dict(norm)
        return dict(norm)

    async def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = await self.get_config()
        merged = {**cur, **patch}
        norm = self._normalize_config(merged)
        await self._storage().save_test_workspace_config(norm)
        self._config_cache = norm
        if "autonomous_engine" in patch:
            try:
                from app.apex.config_state import update_apex_config

                apex_on_in_test = APEX_ID in engine_tokens(norm.get("autonomous_engine"))
                await update_apex_config({"test_trader_enabled": apex_on_in_test})
                from app.nova.config_state import update_nova_config
                await update_nova_config({"test_trader_enabled": NOVA_ID in engine_tokens(norm.get("autonomous_engine"))})
            except Exception as exc:
                logger.debug("APEX test_trader_enabled sync warning: %s", exc)
        return dict(norm)

    async def _broadcast_positions_delta(self) -> None:
        try:
            from app.services.engine_loop import ws_hub
            from app.simulation.ai_sim_analytics import build_ai_simulation_analytics

            st = self._storage()
            cfg = await self.get_config()
            trades = await st.load_test_workspace_trades(limit=80)
            open_trades = [t for t in trades if t.get("status") == "OPEN"]
            closed_trades = [t for t in trades if t.get("status") == "CLOSED"][:40]
            e_open, e_closed, ai_analytics = build_ai_simulation_analytics(
                open_trades,
                closed_trades,
                active_timeframes=cfg.get("nova_active_timeframes"),
                now_ts=time.time(),
            )
            await ws_hub.broadcast(
                "test_positions_delta",
                {
                    "open_trades": e_open,
                    "closed_trades": e_closed,
                    "ai_simulation_analytics": ai_analytics,
                    "trader_activity_log": self._trader_activity_log[:25],
                },
            )
            await ws_hub.broadcast("test_workspace_update", {"open_count": len(e_open)})
        except Exception as exc:
            logger.warning("TestWorkspace position broadcast failed: %s", exc)

    def build_ai_training_telemetry(self, closed_trades: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        from app.brain.meta_learner import brain_service
        from app.brain.signal_learner import signal_learner

        trained_in_ledger = (
            sum(1 for t in closed_trades if t.get("brain_trained")) if closed_trades is not None else 0
        )
        ml_cnt = max(
            int(getattr(brain_service, "ml_training_samples_count", 0)),
            int(brain_service.meta_filter.trained_samples or 0),
        )
        last_lsn = str(
            getattr(brain_service, "last_learned_lesson_tr", "")
            or (closed_trades[0].get("ai_lesson_tr") if closed_trades else "")
            or brain_service.last_post_mortem_tr
            or ""
        )
        from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR, format_engine_cycle_label_tr
        from app.quant.alpha_v9 import QUANT_V9_EXIT_PARAMS, get_pool80_universe_telemetry

        uni_tel = get_pool80_universe_telemetry()
        eff_ver_num = max(ENGINE_VERSION_MAJOR, int(brain_service.brain_version))
        gen_num = max(1, int(getattr(brain_service, "brain_generation", 1) or 1))
        return {
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "brain_version": eff_ver_num,
            "brain_generation": gen_num,
            "brain_generation_label": format_engine_cycle_label_tr(gen_num),
            "engine_arch": ENGINE_ARCH,
            "regime_filter": "SFP + CVD + Killzone",
            "motor": "SFP + CVD + Killzone",
            "meta_filter_mode": str(getattr(brain_service.meta_filter, "meta_filter_mode", "SURGICAL_TAIL_ONLY")),
            "starvation_guard_active": True,
            "pool_size": uni_tel["pool_size"],
            "active_pairs_count": uni_tel["active_pairs_count"],
            "exit_physics": dict(QUANT_V9_EXIT_PARAMS),
            "total_lessons": int(brain_service.total_lessons),
            "test_trained_trades": max(trained_in_ledger, int(getattr(brain_service, "ml_training_samples_count", 0))),
            "ml_samples": ml_cnt,
            "active_rules_count": len(signal_learner._calibration_rules),
            "last_lesson_tr": last_lsn,
            "last_trained_at": brain_service.meta_filter.last_trained_at,
            "counterfactual_watchers_active": len(self._counterfactual_watchers),
        }

    async def get_state(self) -> dict[str, Any]:
        from app.brain.meta_learner import brain_service
        from app.services.auto_stream import auto_stream

        st = self._storage()
        cfg = await self.get_config()
        starting_bal = float(cfg.get("starting_balance_usd") or 100.0)
        trades = await st.load_test_workspace_trades(limit=120)
        open_trades = [t for t in trades if t.get("status") == "OPEN"]
        closed_trades = [t for t in trades if t.get("status") == "CLOSED"]
        day, day_start, day_end = istanbul_day_bounds(time.time())
        try:
            day_rows = await st.load_test_workspace_closed_between(day_start, day_end, limit=501)
            daily_report = build_test_daily_report(
                day_rows[:500], open_trades, day, complete=len(day_rows) <= 500
            )
        except Exception as exc:
            logger.warning("TestWorkspace daily report unavailable: %s", exc)
            day_rows = []
            daily_report = build_test_daily_report([], open_trades, day, complete=False)

        # Mirror active & closed 72H Autonomous Trial (`⏱️ 72S Otonom`) positions across `/test` views
        mirrored_72h_open: list[dict[str, Any]] = []
        mirrored_72h_closed: list[dict[str, Any]] = []
        try:
            from app.simulation.service import sim_service

            trial_book = sim_service.sim.books.get("TRIAL")
            if trial_book is not None:
                for sp in trial_book.positions:
                    mirrored_72h_open.append(
                        {
                            "id": f"sim72-{sp.id}",
                            "symbol": sp.symbol,
                            "direction": sp.direction,
                            "broker": "TEST_SIM",
                            "execution_mode": "TEST",
                            "strategy_source": "72H_TRIAL",
                            "quantity": sp.remaining_qty,
                            "lot_size": sp.remaining_qty,
                            "contract_size": 1.0,
                            "entry_price": sp.entry_price,
                            "current_price": sp.current_price,
                            "exit_price": None,
                            "stop_loss": sp.stop_loss,
                            "tp1": sp.tp1,
                            "tp2": sp.tp2,
                            "leverage": sp.leverage,
                            "broker_leverage_ratio": sp.broker_leverage_ratio or f"{int(max(1, sp.leverage))}x",
                            "liquidation_price": sp.liquidation_price,
                            "notional_size": sp.notional_size,
                            "margin_used": sp.margin_used,
                            "fee_usd": sp.fee_usd,
                            "unrealized_pnl": sp.unrealized_pnl,
                            "realized_pnl": sp.realized_pnl,
                            "roe_pct": sp.roe_pct,
                            "status": "OPEN",
                            "close_reason": None,
                            "opened_at": sp.opened_at,
                            "closed_at": None,
                            "initial_quantity": sp.initial_qty,
                            "initial_stop_loss": sp.initial_stop,
                            "tp1_hit": sp.stage != "INITIAL",
                            "breakeven_armed": sp.breakeven_active,
                            "best_price": sp.best_price,
                            "mfe_r": sp.mfe_r,
                            "mae_r": -abs(sp.mae_r),
                            "brain_trained": False,
                            "ai_lesson_tr": "",
                        }
                    )
                for cp in reversed(trial_book.closed[-30:]):
                    mirrored_72h_closed.append(
                        {
                            "id": f"sim72-{cp.id}",
                            "symbol": cp.symbol,
                            "direction": cp.direction,
                            "broker": "TEST_SIM",
                            "execution_mode": "TEST",
                            "strategy_source": "72H_TRIAL",
                            "quantity": cp.initial_qty,
                            "lot_size": cp.initial_qty,
                            "contract_size": 1.0,
                            "entry_price": cp.entry_price,
                            "current_price": cp.exit_price or cp.current_price,
                            "exit_price": cp.exit_price or cp.current_price,
                            "stop_loss": cp.stop_loss,
                            "tp1": cp.tp1,
                            "tp2": cp.tp2,
                            "leverage": cp.leverage,
                            "broker_leverage_ratio": cp.broker_leverage_ratio or f"{int(max(1, cp.leverage))}x",
                            "liquidation_price": cp.liquidation_price,
                            "notional_size": cp.notional_size,
                            "margin_used": cp.margin_used,
                            "fee_usd": cp.fee_usd,
                            "unrealized_pnl": 0.0,
                            "realized_pnl": cp.realized_pnl,
                            "roe_pct": cp.roe_pct,
                            "status": "CLOSED",
                            "close_reason": cp.exit_reason or "TARGET",
                            "opened_at": cp.opened_at,
                            "closed_at": cp.closed_at,
                            "initial_quantity": cp.initial_qty,
                            "initial_stop_loss": cp.initial_stop,
                            "tp1_hit": cp.stage != "INITIAL",
                            "breakeven_armed": cp.breakeven_active,
                            "best_price": cp.best_price,
                            "mfe_r": cp.mfe_r,
                            "mae_r": -abs(cp.mae_r),
                            "brain_trained": cp.brain_trained,
                            "ai_lesson_tr": cp.ai_lesson_tr,
                        }
                    )
        except Exception as exc:
            logger.warning("TestWorkspace _capture_entry_context feature fallback (%s): %s", spec.symbol, exc)

        combined_open = [*open_trades, *mirrored_72h_open]
        combined_closed = sorted(
            [*closed_trades, *mirrored_72h_closed],
            key=lambda x: str(x.get("closed_at") or x.get("opened_at") or ""),
            reverse=True,
        )

        open_by_sym: dict[str, int] = {}
        for ot in combined_open:
            s_key = str(ot.get("symbol") or "")
            open_by_sym[s_key] = open_by_sym.get(s_key, 0) + 1

        realized_sum = round(
            sum(float(t.get("realized_pnl") or 0.0) for t in closed_trades)
            + sum(float(t.get("realized_pnl") or 0.0) for t in open_trades),
            2,
        )
        unrealized_sum = round(sum(float(t.get("unrealized_pnl") or 0.0) for t in open_trades), 2)
        used_margin_sum = round(sum(float(t.get("margin_used") or 0.0) for t in open_trades), 2)
        total_fees_sum = round(
            sum(float(t.get("fee_usd") or 0.0) for t in closed_trades)
            + sum(float(t.get("fee_usd") or 0.0) for t in open_trades),
            2,
        )
        wins_cnt = sum(1 for t in closed_trades if float(t.get("realized_pnl") or 0.0) > 0)
        summary = {
            "starting_balance_usd": round(starting_bal, 2),
            "current_balance_usd": round(starting_bal + realized_sum, 2),
            "equity_usd": round(starting_bal + realized_sum + unrealized_sum, 2),
            "realized_pnl_usd": realized_sum,
            "unrealized_pnl_usd": unrealized_sum,
            "used_margin_usd": used_margin_sum,
            "free_margin_usd": round(max(0.0, starting_bal + realized_sum + unrealized_sum - used_margin_sum), 2),
            "total_fees_usd": total_fees_sum,
            "open_count": len(open_trades),
            "closed_count": len(closed_trades),
            "win_rate_pct": round((wins_cnt / len(closed_trades)) * 100.0, 1) if closed_trades else 0.0,
        }

        ticks = {t.symbol: t for t in market_feed.latest_ticks()}
        instruments_out = []
        for sym, spec in INSTRUMENTS.items():
            tk = ticks.get(sym)
            m_open = bool(tk.market_open) if tk is not None else bool(is_symbol_market_open(sym))
            sig_cand = (
                auto_stream.active_signals.get((sym, "SCALP"))
                or auto_stream.active_signals.get((sym, "INTRADAY"))
                or auto_stream.active_signals.get((sym, "SWING"))
            )
            ai_dir = (
                str(sig_cand.direction).upper()
                if (sig_cand and sig_cand.direction in ("BUY", "SELL"))
                else "NEUTRAL"
            )
            ai_conf = int(sig_cand.confidence) if sig_cand else 50
            instruments_out.append(
                {
                    "symbol": spec.symbol,
                    "display_name": spec.display_name,
                    "asset_class": spec.asset_class,
                    "decimals": spec.decimals,
                    "tv_symbol": spec.tv_symbol,
                    "price": tk.price if tk else None,
                    "bid": tk.bid if tk else None,
                    "ask": tk.ask if tk else None,
                    "daily_change_pct": tk.change_24h_pct if tk else 0.0,
                    "spread_pips": tk.spread_pips if tk else None,
                    "market_open": m_open,
                    "status": tk.status if tk else ("LIVE" if m_open else "MARKET_CLOSED"),
                    "status_label_tr": tk.status_label_tr if tk else ("Canlı" if m_open else "🌙 Piyasa Kapalı"),
                    "reopens_at_tr": tk.reopens_at_tr if tk else "",
                    "feed_badge_tr": tk.feed_badge_tr if tk else "",
                    "is_quarantined": bool(brain_service.pruner.is_quarantined(spec.symbol)),
                    "is_focus": bool(brain_service.pruner.is_focus(spec.symbol)),
                    "pair_tier": str(brain_service.pruner.tier_for(spec.symbol)),
                    "ai_direction": ai_dir,
                    "ai_confidence": ai_conf,
                    "open_test_count": open_by_sym.get(spec.symbol, 0),
                }
            )

        # Smart Live-First Sorting: market_open == True first (with open positions & higher AI confidence prioritized), closed weekend pairs below
        instruments_out.sort(
            key=lambda it: (
                0 if it.get("market_open", True) else 1,
                0 if int(it.get("open_test_count") or 0) > 0 else 1,
                0 if str(it.get("asset_class")) == "CRYPTO" else 1,
                -int(it.get("ai_confidence") or 0),
                str(it.get("symbol") or ""),
            )
        )

        from app.simulation.ai_sim_analytics import build_ai_simulation_analytics

        enriched_open, enriched_closed, ai_sim_analytics = build_ai_simulation_analytics(
            combined_open,
            combined_closed[:120],
            active_timeframes=cfg.get("nova_active_timeframes"),
            now_ts=time.time(),
        )
        enriched_day_rows = [
            next((c for c in enriched_closed if c.get("id") == dr.get("id")), dr) for dr in day_rows[:100]
        ]

        latest_backtest = await st.load_latest_personal_test_run()
        return {
            "config": cfg,
            "summary": summary,
            "open_trades": enriched_open,
            "closed_trades": enriched_closed[:60],
            "daily_report": daily_report,
            "daily_closed_trades": enriched_day_rows,
            "ai_simulation_analytics": ai_sim_analytics,
            "timeframe_performance": ai_sim_analytics.get("timeframe_performance") or ai_sim_analytics.get("by_timeframe") or [],
            "pair_timeframe_leaders": ai_sim_analytics.get("pair_timeframe_leaders") or ai_sim_analytics.get("by_pair") or [],
            "highlights": ai_sim_analytics.get("highlights") or {},
            "ai_coach_insights_tr": ai_sim_analytics.get("ai_coach_insights_tr") or [],
            "instruments": instruments_out,
            "focus_pairs": sorted(brain_service.pruner.focus_set),
            "latest_backtest": latest_backtest,
            "ai_training_telemetry": self.build_ai_training_telemetry(combined_closed),
            "trader_activity_log": self._trader_activity_log[:30],
        }

    async def get_signals(self, symbol: str = "XAUUSD", timeframe: str = "5m") -> dict[str, Any]:
        spec = get_instrument(symbol)
        tf = timeframe if timeframe in ALLOWED_TIMEFRAMES else "5m"
        chart_pack = await personal_service.get_chart_signals(spec.symbol, tf, include_ai=True)

        pro_sig_dump: dict[str, Any] | None = None
        try:
            from app.services.auto_stream import auto_stream

            style_pref = "SCALP" if tf in ("1m", "5m") else ("SWING" if tf in ("4h", "1d") else "INTRADAY")
            cand = (
                auto_stream.active_signals.get((spec.symbol, style_pref))
                or auto_stream.active_signals.get((spec.symbol, "INTRADAY"))
                or auto_stream.active_signals.get((spec.symbol, "SCALP"))
            )
            if cand is not None:
                pro_sig_dump = cand.model_dump()
        except Exception:
            pro_sig_dump = None

        chart_pack["pro_signal"] = pro_sig_dump
        return chart_pack

    async def reset_account(self, new_balance_usd: float | None = None) -> dict[str, Any]:
        st = self._storage()
        await st.reset_test_workspace_trades()
        self._counterfactual_watchers.clear()
        target_bal = (
            new_balance_usd
            if new_balance_usd is not None
            else float((await self.get_config()).get("starting_balance_usd") or 100.0)
        )
        clean_bal = round(_clamp_float(target_bal, 1.0, 1_000_000.0, 100.0), 2)
        await self.update_config(
            {
                "starting_balance_usd": clean_bal,
                "order_budget_usd": clean_bal,
            }
        )
        return await self.get_state()

    def _capture_entry_context(
        self,
        spec: Any,
        direction: str,
        timeframe: str,
        tick: Any,
        entry_px: float,
        stop_px: float,
        tp1_px: float,
        tp2_px: float,
        initial_risk_usd: float,
        ai_hint: dict[str, Any] | None = None,
        sig_hint: Any | None = None,
    ) -> dict[str, Any]:
        from app.brain.meta_learner import brain_service
        from app.database import ring_store
        from app.news import news_intel_service

        style = "SCALP" if timeframe in ("1m", "5m") else ("SWING" if timeframe in ("4h", "1d") else "INTRADAY")
        now_utc = datetime.now(timezone.utc)
        hour_utc = now_utc.hour

        x_sent = 0.0
        try:
            p_intel = news_intel_service.get_cached_pair_intel_sync(spec.symbol)
            if isinstance(p_intel, dict):
                x_sent = float(p_intel.get("sentiment_score", 0.0) or 0.0)
        except Exception:
            x_sent = 0.0

        feats: dict[str, Any] = {
            "symbol": spec.symbol,
            "style": style,
            "atr_ratio": 1.0,
            "adx": 22.0,
            "chop": 48.0,
            "ewo": 0.0,
            "rsi4": 50.0,
            "vwap_dist": 0.0,
            "relative_vol": 1.0,
            "spread_ratio": round(
                (float(getattr(tick, "spread_pips", 0.5) or 0.5)) / max(float(spec.max_spread_pips or 2.0), 1e-6),
                3,
            ),
            "news_sentiment": round(x_sent, 3),
            "utc_hour": hour_utc,
            "htf_alignment": 0.5,
        }
        regime = str(brain_service.active_pair_regimes.get(spec.symbol, "LOW_VOL"))
        atr_val = max(abs(entry_px - stop_px) / 1.35, spec.pip_size * 4.0)

        try:
            bars = ring_store.get_candles(spec.symbol, timeframe) or ring_store.get_candles(spec.symbol, "5m") or []
            if len(bars) >= 22:
                df_ltf = pd.DataFrame(bars[-140:])
                feats, regime_det = brain_service.extract_live_features(
                    spec=spec,
                    style=style,
                    df_ltf=df_ltf,
                    tick=tick,
                    ai_sentiment=x_sent,
                    htf_aligned=True,
                    direction=direction,
                )
                regime = str(regime_det)
                atr_val = max(
                    float((df_ltf["high"] - df_ltf["low"]).tail(14).mean()),
                    spec.pip_size * 4.0,
                )
        except Exception as exc:
            logger.warning("TestWorkspace _capture_entry_context feature fallback (%s): %s", spec.symbol, exc)

        risk_span = max(abs(entry_px - stop_px), 1e-9)
        rr_ratio = round(abs(tp2_px - entry_px) / risk_span, 2)
        tp1_span = max(abs(tp1_px - entry_px), 1e-9)
        spread_px = abs(float(getattr(tick, "ask", entry_px) or entry_px) - float(getattr(tick, "bid", entry_px) or entry_px))
        spread_cost_ratio = round(min(1.5, spread_px / tp1_span), 4)

        pillars = (ai_hint or {}).get("pillars") if isinstance(ai_hint, dict) else None
        if isinstance(pillars, dict):
            p_tech = float(pillars.get("technical", 65.0))
            p_flow = float(pillars.get("mtf_trend", pillars.get("flow", 62.0)))
            p_news = float(pillars.get("news_sentiment", 55.0))
            p_risk = float(pillars.get("risk_spread", 65.0))
        elif sig_hint is not None:
            bd = getattr(sig_hint, "confluence_breakdown", None) or {}
            p_tech = float(bd.get("technical_structure", 20.0))
            p_flow = float(bd.get("order_flow", 18.0))
            p_news = float(bd.get("ai_sentiment", 14.0))
            p_risk = float(bd.get("risk_efficiency", 16.0))
        else:
            p_tech, p_flow, p_news, p_risk = 60.0, 58.0, 52.0, 62.0

        if sig_hint is not None and getattr(sig_hint, "confidence", None) is not None:
            conf_score = float(sig_hint.confidence)
        elif isinstance(ai_hint, dict) and ai_hint.get("confidence_pct") is not None:
            ai_bias_raw = str(ai_hint.get("bias") or "").upper()
            ai_dir = "BUY" if ai_bias_raw in ("BUY", "AL") else ("SELL" if ai_bias_raw in ("SELL", "SAT") else "NEUTRAL")
            raw_c = float(ai_hint.get("confidence_pct") or 55.0)
            conf_score = max(25.0, 100.0 - raw_c) if (ai_dir in ("BUY", "SELL") and ai_dir != direction) else raw_c
        else:
            htf_v = float(feats.get("htf_alignment", 0.0))
            conf_score = 64.0 if htf_v >= 0.10 else (40.0 if htf_v <= -0.20 else 54.0)

        return {
            **feats,
            "confluence_score": round(conf_score, 1),
            "pillar_tech": round(p_tech, 1),
            "pillar_flow": round(p_flow, 1),
            "pillar_news": round(p_news, 1),
            "pillar_risk": round(p_risk, 1),
            "rsi": float(feats.get("rsi4", 50.0)),
            "atr_val": round(atr_val, 6),
            "atr_pct": round((atr_val / max(entry_px, 1e-9)) * 100.0, 4),
            "spread_cost_ratio": spread_cost_ratio,
            "rr_ratio": rr_ratio,
            "mtf_alignment": float(feats.get("htf_alignment", 0.5)),
            "session_code": _session_code_for_utc(hour_utc),
            "regime": regime,
            "style": style,
            "timeframe": timeframe,
            "hour_utc": hour_utc,
            "x_news_sentiment": round(x_sent, 3),
            "initial_risk_usd": round(max(0.05, initial_risk_usd), 4),
            "brain_version_at_entry": int(brain_service.brain_version),
        }

    async def place_order(
        self,
        symbol: str,
        direction: str,
        timeframe: str = "5m",
        stop_loss: float | None = None,
        tp1: float | None = None,
        tp2: float | None = None,
        entry_price_override: float | None = None,
        lot_size: float | None = None,
        budget_usd: float | None = None,
        risk_pct_override: float | None = None,
        leverage_override: float | None = None,
        mt5_margin_leverage: int | None = None,
        strategy_source: str = "MANUAL",
        entry_context_override: dict[str, Any] | None = None,
        exact_sim_lot: bool = False,
    ) -> dict[str, Any]:
        cfg = await self.get_config()
        spec = get_instrument(symbol)
        d = str(direction or "").upper()
        if d not in ("BUY", "SELL"):
            raise ValueError("Yön BUY (AL) veya SELL (SAT) olmalıdır.")

        tick = await live_quote(spec.symbol)
        live_ref = (tick.ask if d == "BUY" else tick.bid) or tick.price
        entry_px = round(
            float(entry_price_override) if (entry_price_override and entry_price_override > 0) else float(live_ref),
            spec.decimals,
        )

        chart_data_cached: dict[str, Any] | None = None
        sp = default_strategy_params()
        if stop_loss is None or tp1 is None or tp2 is None:
            chart_data_cached = await personal_service.get_chart_signals(spec.symbol, timeframe, include_ai=True)
            active_sig = chart_data_cached.get("active_signal") or {}
            atr_clamped = float((chart_data_cached.get("overlays") or {}).get("latest_atr") or 0.0) or _clamp_timeframe_atr(
                spec.symbol, timeframe, entry_px, entry_px * 0.0018
            )
            sl_dist = (
                min(abs(float(active_sig["entry_price"]) - float(active_sig["sl_price"])), atr_clamped * 3.0)
                if active_sig.get("sl_price") and active_sig.get("entry_price")
                else max(atr_clamped * float(sp.get("sl_atr_mult", 1.35)), spec.pip_size * 6.0)
            )
            sl_dist = max(sl_dist, spec.pip_size * 5.0)
            tp1_m = max(1.55, float(sp.get("tp1_rr_mult", 1.65)))
            tp2_m = max(2.75, float(sp.get("min_rr", 1.75)), float(sp.get("tp2_rr_mult", 2.85)))
            stop_loss = (
                stop_loss
                if stop_loss is not None
                else round(entry_px - sl_dist if d == "BUY" else entry_px + sl_dist, spec.decimals)
            )
            tp1 = (
                tp1
                if tp1 is not None
                else round(
                    entry_px + sl_dist * tp1_m if d == "BUY" else max(spec.pip_size * 2.0, entry_px - sl_dist * tp1_m),
                    spec.decimals,
                )
            )
            tp2 = (
                tp2
                if tp2 is not None
                else round(
                    entry_px + sl_dist * tp2_m if d == "BUY" else max(spec.pip_size, entry_px - sl_dist * tp2_m),
                    spec.decimals,
                )
            )

        sl_val = float(stop_loss)
        tp1_val = float(tp1)
        tp2_val = float(tp2)
        is_nova_order = isinstance(entry_context_override, dict) and str(entry_context_override.get("engine") or "").upper() == NOVA_ID
        min_tp1_r_g = 0.75 if is_nova_order else 1.45
        min_tp2_r_g = 1.85 if is_nova_order else 2.15
        sl_dist_g = max(abs(entry_px - sl_val), spec.pip_size * 4.0)
        tp1_dist_g = max(abs(tp1_val - entry_px), sl_dist_g * min_tp1_r_g)
        tp2_dist_g = max(abs(tp2_val - entry_px), tp1_dist_g + spec.pip_size * 2.0, sl_dist_g * min_tp2_r_g)
        if d == "BUY":
            if sl_val >= entry_px or tp1_val <= entry_px or tp2_val <= tp1_val:
                stop_loss = round(max(spec.pip_size, entry_px - sl_dist_g), spec.decimals)
                tp1 = round(entry_px + tp1_dist_g, spec.decimals)
                tp2 = round(entry_px + tp2_dist_g, spec.decimals)
        else:
            if sl_val <= entry_px or tp1_val >= entry_px or tp2_val >= tp1_val:
                stop_loss = round(entry_px + sl_dist_g, spec.decimals)
                tp1 = round(max(spec.pip_size * 2.0, entry_px - tp1_dist_g), spec.decimals)
                tp2 = round(max(spec.pip_size, entry_px - tp2_dist_g), spec.decimals)

        lot_meta = get_lot_meta(spec.symbol)
        raw_lev = int(round(leverage_override)) if leverage_override is not None else int(cfg.get("max_leverage", 3))
        eff_mt5_lev = (
            int(mt5_margin_leverage)
            if mt5_margin_leverage in (100, 200, 500)
            else int(cfg.get("mt5_margin_leverage", DEFAULT_MT5_MARGIN_LEVERAGE))
        )
        eff_lev = max(1, min(10 if spec.asset_class == "CRYPTO" else 20, raw_lev if raw_lev <= 20 else 3))
        risk_pct = (
            max(0.1, min(25.0, float(risk_pct_override)))
            if risk_pct_override is not None
            else max(0.1, min(25.0, float(cfg.get("risk_pct", 1.0))))
        )
        equity_basis = (
            max(1.0, float(budget_usd))
            if (budget_usd is not None and budget_usd > 0)
            else max(1.0, float(cfg.get("order_budget_usd", 100.0)))
        )

        pure_usd_sizing: dict[str, float] | None = None
        if lot_size is not None and float(lot_size) > 0:
            qty = (
                round(max(1e-6, float(lot_size)), 6)
                if exact_sim_lot
                else normalize_lot(spec.symbol, float(lot_size), allow_micro_sim=True)
            )
        elif budget_usd is not None and float(budget_usd) >= 1.0 and risk_pct_override is None:
            pure_usd_sizing = usd_budget_to_lots_and_units(
                spec.symbol,
                float(budget_usd),
                entry_px,
                leverage=eff_lev,
                for_live_mt5=False,
            )
            qty = pure_usd_sizing["lot_size"]
        else:
            qty = risk_usd_to_lot(
                spec.symbol,
                max(0.02, equity_basis * (risk_pct / 100.0)),
                entry_px,
                float(stop_loss),
                equity_usd=equity_basis,
                margin_leverage=eff_lev if spec.asset_class == "CRYPTO" else eff_mt5_lev,
                mt5_account_leverage=eff_mt5_lev,
                allow_micro_sim=True,
            )

        tel = compute_position_telemetry(
            spec=spec,
            direction=d,
            entry_price=entry_px,
            stop_loss=float(stop_loss),
            tp2=float(tp2),
            qty=qty,
            pnl=0.0,
            max_leverage=eff_lev,
            requested_leverage=eff_lev,
            broker_account_leverage=eff_mt5_lev,
            enforce_safe_buffer=True,
            use_mt5_margin_leverage=(pure_usd_sizing is None and spec.asset_class != "CRYPTO"),
            account_equity_usd=float(cfg.get("starting_balance_usd", 100.0)),
        )
        if pure_usd_sizing is not None:
            liq_pure = compute_margin_liquidation_price(
                spec.symbol,
                d,
                entry_px,
                qty,
                pure_usd_sizing["margin_usd"],
                account_equity_usd=float(cfg.get("starting_balance_usd", 100.0)),
            )
            tel = tel.model_copy(
                update={
                    "notional_size": pure_usd_sizing["notional_usd"],
                    "margin_used": pure_usd_sizing["margin_usd"],
                    "leverage": pure_usd_sizing["leverage"],
                    "effective_leverage": pure_usd_sizing["leverage"],
                    "broker_leverage_ratio": f"{int(pure_usd_sizing['leverage'])}x",
                    "liquidation_price": liq_pure,
                }
            )

        stop_r = round(float(stop_loss), spec.decimals)
        tp1_r = round(float(tp1), spec.decimals)
        tp2_r = round(float(tp2), spec.decimals)
        notional_val = round(float(tel.notional_size), 2)
        margin_val = round(max(0.05, float(tel.margin_used)), 2)
        est_open_fee = _estimate_roundtrip_fee_usd(spec, notional_val, 1.0, qty=qty)
        raw_sl_loss = abs(personal_service._compute_pnl(spec.symbol, d, qty, entry_px, stop_r))
        initial_risk_usd = round(max(0.05, raw_sl_loss + est_open_fee), 4)

        mtm_px = (tick.bid if d == "BUY" else tick.ask) or tick.price
        init_gross = personal_service._compute_pnl(spec.symbol, d, qty, entry_px, mtm_px)
        init_net_unrealized = round(init_gross - est_open_fee, 2)

        ai_hint = (chart_data_cached or {}).get("ai_insight") if isinstance(chart_data_cached, dict) else None
        sig_hint = None
        try:
            from app.services.auto_stream import auto_stream

            sig_hint = (
                auto_stream.active_signals.get((spec.symbol, "SCALP"))
                or auto_stream.active_signals.get((spec.symbol, "INTRADAY"))
            )
        except Exception:
            sig_hint = None

        entry_ctx = self._capture_entry_context(
            spec=spec,
            direction=d,
            timeframe=timeframe,
            tick=tick,
            entry_px=entry_px,
            stop_px=stop_r,
            tp1_px=tp1_r,
            tp2_px=tp2_r,
            initial_risk_usd=initial_risk_usd,
            ai_hint=ai_hint,
            sig_hint=sig_hint,
        )
        if isinstance(entry_context_override, dict):
            entry_ctx.update(entry_context_override)

        trade = {
            "id": f"tst-{uuid.uuid4().hex[:12]}",
            "symbol": spec.symbol,
            "timeframe": str(timeframe or "15m"),
            "direction": d,
            "broker": "TEST_SIM",
            "execution_mode": "TEST",
            "strategy_source": strategy_source,
            "quantity": qty,
            "lot_size": qty,
            "contract_size": lot_meta.contract_size,
            "entry_price": entry_px,
            "current_price": mtm_px,
            "exit_price": None,
            "stop_loss": stop_r,
            "tp1": tp1_r,
            "tp2": tp2_r,
            "leverage": float(tel.leverage),
            "broker_leverage_ratio": str(
                tel.broker_leverage_ratio or ("1:200" if spec.asset_class != "CRYPTO" else f"{eff_lev}x")
            ),
            "liquidation_price": float(tel.liquidation_price or 0.0),
            "notional_size": notional_val,
            "margin_used": margin_val,
            "fee_usd": 0.0,
            "unrealized_pnl": init_net_unrealized,
            "realized_pnl": 0.0,
            "roe_pct": round((init_net_unrealized / max(margin_val, 0.05)) * 100.0, 2),
            "status": "OPEN",
            "close_reason": None,
            "opened_at": _now_iso(),
            "closed_at": None,
            "initial_quantity": qty,
            "initial_stop_loss": stop_r,
            "tp1_hit": False,
            "breakeven_armed": False,
            "best_price": entry_px,
            "entry_context": entry_ctx,
            "entry_context_json": fast_dumps_str(entry_ctx),
            "initial_risk_usd": initial_risk_usd,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "giveback_r": 0.0,
            "hold_seconds": 0.0,
            "brain_trained": False,
            "ai_lesson_tr": "",
            "pathology": "",
            "lesson_id": "",
            "sl_tightened_half": False,
        }
        await self._storage().insert_test_workspace_trade(trade)
        actor_lbl = "🤖 AI Trader" if strategy_source in ("AI_TRADER", "AUTO_PRO", "AUTO_PERSONAL") else "👤 Manuel"
        self._append_trader_log(
            spec.symbol,
            "ENTRY",
            f"{actor_lbl}: {spec.symbol} TEST {d} (${margin_val:.2f} · {trade['broker_leverage_ratio']}) @ {entry_px} açıldı "
            f"[Skor: {entry_ctx.get('confluence_score', 60):.0f} · R:R 1:{entry_ctx.get('rr_ratio', 1.65):.2f}]",
        )
        await self._broadcast_positions_delta()
        return trade

    async def _finalize_closed_test_trade(self, pos: dict[str, Any], now_ts: float | None = None) -> dict[str, Any]:
        """Run mandatory closed-loop Brain v8 ML training + post-SL counterfactual registration on close."""
        from app.brain.meta_learner import brain_service

        now = now_ts if now_ts is not None else time.time()
        sym = str(pos.get("symbol") or "XAUUSD")
        d = str(pos.get("direction") or "BUY").upper()
        entry = float(pos.get("entry_price") or 0.0)
        init_sl = float(pos.get("initial_stop_loss") or pos.get("stop_loss") or entry)
        one_r_px = max(abs(entry - init_sl), 1e-9)

        opened_iso = str(pos.get("opened_at") or "")
        hold_sec = float(pos.get("hold_seconds") or 0.0)
        if opened_iso:
            try:
                dt_o = datetime.fromisoformat(opened_iso.replace("Z", "+00:00"))
                hold_sec = max(hold_sec, max(0.0, now - dt_o.timestamp()))
            except Exception:
                pass
        pos["hold_seconds"] = round(hold_sec, 1)

        margin = max(0.05, float(pos.get("margin_used") or 1.0))
        init_risk_usd = max(0.05, float(pos.get("initial_risk_usd") or (margin * 0.25)))
        realized_pnl = float(pos.get("realized_pnl") or 0.0)
        realized_r = round(max(-3.5, min(6.0, realized_pnl / init_risk_usd)), 4)
        mfe_r = round(max(float(pos.get("mfe_r") or 0.0), max(0.0, realized_r)), 4)
        mae_r = round(min(float(pos.get("mae_r") or 0.0), min(0.0, realized_r)), 4)
        giveback_r = round(max(0.0, mfe_r - realized_r), 4)
        pos["mfe_r"] = mfe_r
        pos["mae_r"] = mae_r
        pos["giveback_r"] = giveback_r

        ctx = pos.get("entry_context") if isinstance(pos.get("entry_context"), dict) else {}
        adx_v = float(ctx.get("adx") or 22.0)
        reason_u = str(pos.get("close_reason") or "").upper()

        if realized_r < 0.0:
            if mfe_r >= 0.40:
                pathology = "REVERSED_FROM_PROFIT"
            elif adx_v < 20.0:
                pathology = "FALSE_BREAKOUT_CHOP"
            elif hold_sec < 180.0:
                pathology = "IMMEDIATE_REVERSAL"
            else:
                pathology = "STOP_LOSS_HIT"
        elif realized_r >= 0.80:
            pathology = "CLEAN_TREND_WIN"
        else:
            pathology = "PARTIAL_OR_SCRATCH_WIN"
        pos["pathology"] = pathology

        # Register 45m Post-SL Counterfactual Watcher when stopped out in loss
        if realized_r < 0.0 and ("STOP" in reason_u or reason_u == "SL"):
            self._counterfactual_watchers[str(pos["id"])] = {
                "trade_id": str(pos["id"]),
                "trade": dict(pos),
                "symbol": sym,
                "direction": d,
                "entry_price": entry,
                "tp1": float(pos.get("tp1") or entry),
                "one_r_px": one_r_px,
                "entry_context": dict(ctx),
                "closed_ts": now,
                "invalidated": False,
            }

        if not pos.get("brain_trained"):
            delta = await brain_service.ingest_closed_test_trade(pos, entry_ctx=ctx, pathology=pathology)
            pos["brain_trained"] = True
            pos["ai_lesson_tr"] = str(delta.get("ai_lesson_tr") or "")
            pos["lesson_id"] = str(delta.get("lesson_id") or "")
            self._append_trader_log(sym, "TRAIN", pos["ai_lesson_tr"])

        if str(ctx.get("engine") or "").strip().upper() == NOVA_ID:
            try:
                from app.nova.paper_learning import record_closed_nova_paper_trade

                nova_payload = dict(pos)
                if now_ts is not None:
                    nova_payload["closed_ts"] = int(now)
                nova_res = await record_closed_nova_paper_trade(nova_payload)
                pos["nova_paper_learning"] = nova_res
            except Exception as exc:
                logger.warning("NOVA paper learning bridge warning (%s): %s", sym, exc)

        await self._storage().update_test_workspace_trade(pos)
        await self._broadcast_positions_delta()
        return pos

    async def evaluate_counterfactual_watchers(
        self,
        price_map: dict[str, float] | None = None,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate 15m-45m post-SL counterfactual price path to detect premature stop wicks vs true reversals."""
        if not self._counterfactual_watchers:
            return []
        from app.brain.meta_learner import brain_service

        now = now_ts if now_ts is not None else time.time()
        prices = (
            price_map
            if price_map is not None
            else {t.symbol: t.price for t in market_feed.latest_ticks() if t.price > 0}
        )
        resolved: list[dict[str, Any]] = []

        for tid, w in list(self._counterfactual_watchers.items()):
            if (now - float(w["closed_ts"])) > COUNTERFACTUAL_WINDOW_SEC:
                self._counterfactual_watchers.pop(tid, None)
                continue
            sym = str(w["symbol"])
            px = prices.get(sym)
            if px is None or px <= 0:
                continue
            d = str(w["direction"]).upper()
            entry = float(w["entry_price"])
            tp1 = float(w["tp1"])
            one_r = max(float(w["one_r_px"]), 1e-9)

            verdict: str | None = None
            if d == "BUY":
                if px <= entry - 2.0 * one_r:
                    w["invalidated"] = True
                if not w.get("invalidated") and px >= tp1:
                    verdict = "STOP_TOO_TIGHT_WICKED"
                elif px <= entry - 1.6 * one_r:
                    verdict = "WRONG_DIRECTION_OR_CHOP"
            else:
                if px >= entry + 2.0 * one_r:
                    w["invalidated"] = True
                if not w.get("invalidated") and px <= tp1:
                    verdict = "STOP_TOO_TIGHT_WICKED"
                elif px >= entry + 1.6 * one_r:
                    verdict = "WRONG_DIRECTION_OR_CHOP"

            if verdict is not None:
                self._counterfactual_watchers.pop(tid, None)
                tr_snap = dict(w["trade"])
                note_tr = await brain_service.record_counterfactual_stop_verdict(
                    tr_snap, verdict=verdict, entry_ctx=w.get("entry_context")
                )
                tr_snap["pathology"] = verdict
                tr_snap["ai_lesson_tr"] = note_tr
                await self._storage().update_test_workspace_trade(tr_snap)
                self._append_trader_log(sym, "COUNTERFACTUAL", note_tr)
                resolved.append({"trade_id": tid, "symbol": sym, "verdict": verdict, "note_tr": note_tr})
        if resolved:
            await self._broadcast_positions_delta()
        return resolved

    async def close_order(self, trade_id: str, reason: str = "MANUAL_CLOSE") -> dict[str, Any] | None:
        if str(trade_id).startswith("sim72-"):
            from app.simulation.service import sim_service

            raw_id = str(trade_id)[len("sim72-") :]
            try:
                cp = await sim_service.close_position_async(raw_id)
                return {
                    "id": f"sim72-{cp.id}",
                    "symbol": cp.symbol,
                    "direction": cp.direction,
                    "status": "CLOSED",
                    "realized_pnl": cp.realized_pnl,
                    "roe_pct": cp.roe_pct,
                    "entry_price": cp.entry_price,
                    "exit_price": cp.exit_price or cp.current_price,
                    "current_price": cp.exit_price or cp.current_price,
                    "margin_used": cp.margin_used,
                    "fee_usd": cp.fee_usd,
                    "close_reason": cp.exit_reason or reason,
                    "strategy_source": "72H_TRIAL",
                    "brain_trained": cp.brain_trained,
                    "ai_lesson_tr": cp.ai_lesson_tr,
                }
            except KeyError:
                return None

        st = self._storage()
        open_trades = await st.load_test_workspace_trades(status="OPEN", limit=80)
        target = next((t for t in open_trades if t["id"] == trade_id), None)
        if not target:
            return None
        sym = str(target["symbol"])
        spec = get_instrument(sym)
        d = str(target["direction"])
        entry = float(target["entry_price"])
        qty = float(target["quantity"])
        qty0 = float(target.get("initial_quantity") or 0.0) or qty
        lev = max(1.0, float(target.get("leverage") or 1.0))

        try:
            tk_live = await market_feed.get_latest_tick(sym)
            ref_live = (tk_live.bid if d == "BUY" else tk_live.ask) or tk_live.price if tk_live else 0.0
            exit_px = round(float(ref_live), spec.decimals) if ref_live and ref_live > 0 else float(target["current_price"])
        except Exception:
            exit_px = float(target["current_price"])

        notional = float(target.get("notional_size") or 0.0)
        margin = max(0.05, float(target.get("margin_used") or 0.0))
        rem_frac = min(1.0, qty / max(qty0, 1e-9))
        runner_gross = personal_service._compute_pnl(sym, d, qty, entry, exit_px)
        runner_fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), rem_frac, qty=qty0)
        total_fee = round(float(target.get("fee_usd") or 0.0) + runner_fee, 2)
        total_realized = round(float(target.get("realized_pnl") or 0.0) + runner_gross - runner_fee, 2)

        target["status"] = "CLOSED"
        target["current_price"] = exit_px
        target["exit_price"] = exit_px
        target["fee_usd"] = total_fee
        target["realized_pnl"] = total_realized
        target["unrealized_pnl"] = 0.0
        target["roe_pct"] = round((total_realized / max(margin, 0.05)) * 100.0, 2)
        target["close_reason"] = reason
        target["closed_at"] = _now_iso()
        await self._finalize_closed_test_trade(target)
        return target

    async def close_all_orders(self) -> int:
        st = self._storage()
        open_trades = await st.load_test_workspace_trades(status="OPEN", limit=80)
        closed_cnt = 0
        for t in open_trades:
            res = await self.close_order(str(t["id"]), reason="MANUAL_CLOSE_ALL")
            if res is not None:
                closed_cnt += 1
        return closed_cnt

    async def move_stop_to_breakeven(self, trade_id: str) -> dict[str, Any] | None:
        st = self._storage()
        open_trades = await st.load_test_workspace_trades(status="OPEN", limit=80)
        target = next((t for t in open_trades if t["id"] == trade_id), None)
        if not target:
            return None
        spec = get_instrument(str(target["symbol"]))
        d = str(target["direction"]).upper()
        entry = float(target["entry_price"])
        cur_px = float(target["current_price"])
        try:
            live_tk = await market_feed.get_latest_tick(spec.symbol)
            if live_tk and live_tk.price > 0:
                cur_px = float(live_tk.price)
                target["current_price"] = cur_px
        except Exception as exc:
            logger.warning("TestWorkspace _capture_entry_context feature fallback (%s): %s", spec.symbol, exc)
        cur_sl = float(target["stop_loss"])
        init_sl = float(target.get("initial_stop_loss") or cur_sl)
        be_lock = pb_exits.breakeven_lock_price(d, entry, init_sl, spec.decimals)
        if d == "BUY":
            cand = be_lock if cur_px > be_lock + spec.pip_size else round(entry, spec.decimals)
            new_sl = round(max(cur_sl, min(cand, cur_px - spec.pip_size)), spec.decimals)
        else:
            cand = be_lock if cur_px < be_lock - spec.pip_size else round(entry, spec.decimals)
            new_sl = round(min(cur_sl, max(cand, cur_px + spec.pip_size)), spec.decimals)
        target["stop_loss"] = new_sl
        target["breakeven_armed"] = True
        await st.update_test_workspace_trade(target)
        await self._broadcast_positions_delta()
        return target

    async def _advance_test_position_mtm(self, pos: dict[str, Any], px: float, now_ts: float) -> bool:
        """
        Human-like tick-by-tick position manager:
          - Tracks `mfe_r`, `mae_r`, `hold_seconds`, `best_price`
          - No premature stop tighten below TP1 (`sl_tightened_half` stays False; v9+ exit physics)
          - `TP1`: Realizes `30%` partial profit + locks `SL -> Başabaş + Komisyon (+0.12R)`
          - `Runner (70%)`: Trails toward `TP2` with `2.0x ATR` Chandelier stop
        Returns True if a state transition (SL tighten / TP1 / Close) occurred.
        """
        sym = str(pos["symbol"])
        spec = get_instrument(sym)
        d = str(pos["direction"]).upper()
        entry = float(pos["entry_price"])
        qty = float(pos["quantity"])
        qty0 = float(pos.get("initial_quantity") or 0.0) or qty
        cur_sl = float(pos["stop_loss"])
        init_sl = float(pos.get("initial_stop_loss") or cur_sl)
        tp1 = float(pos["tp1"])
        tp2 = float(pos["tp2"])
        lev = max(1.0, float(pos.get("leverage") or 1.0))
        notional = float(pos.get("notional_size") or 0.0)
        margin = max(0.05, float(pos.get("margin_used") or 0.05))
        one_r = max(abs(entry - init_sl), spec.pip_size * 2.0, 1e-9)

        best_prev = float(pos.get("best_price") or entry)
        best_px = max(best_prev, px) if d == "BUY" else min(best_prev, px)
        pos["best_price"] = round(best_px, spec.decimals)
        pos["current_price"] = round(px, spec.decimals)

        cur_r = ((px - entry) if d == "BUY" else (entry - px)) / one_r
        pos["mfe_r"] = round(max(float(pos.get("mfe_r") or 0.0), cur_r), 4)
        pos["mae_r"] = round(min(float(pos.get("mae_r") or 0.0), cur_r), 4)

        opened_iso = str(pos.get("opened_at") or "")
        if opened_iso:
            try:
                dt_o = datetime.fromisoformat(opened_iso.replace("Z", "+00:00"))
                pos["hold_seconds"] = round(max(0.0, now_ts - dt_o.timestamp()), 1)
            except Exception:
                pass

        transitioned = False
        ctx = pos.get("entry_context") if isinstance(pos.get("entry_context"), dict) else {}
        atr_val = float(ctx.get("atr_val") or 0.0) or max(one_r * 0.75, spec.pip_size * 4.0)

        # 1. Check Stop Loss / Trailing Stop hit first
        sl_hit = (px <= cur_sl) if d == "BUY" else (px >= cur_sl)
        if sl_hit:
            rem_frac = min(1.0, qty / max(qty0, 1e-9))
            gross = personal_service._compute_pnl(sym, d, qty, entry, cur_sl)
            fee_part = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), rem_frac, qty=qty0)
            pos["fee_usd"] = round(float(pos.get("fee_usd") or 0.0) + fee_part, 2)
            pos["realized_pnl"] = round(float(pos.get("realized_pnl") or 0.0) + gross - fee_part, 2)
            pos["unrealized_pnl"] = 0.0
            pos["current_price"] = cur_sl
            pos["exit_price"] = cur_sl
            pos["roe_pct"] = round((float(pos["realized_pnl"]) / margin) * 100.0, 2)
            pos["status"] = "CLOSED"
            pos["close_reason"] = (
                "TRAILING_STOP" if (pos.get("tp1_hit") or pos.get("breakeven_armed")) else "STOP_LOSS"
            )
            pos["closed_at"] = _now_iso()
            self._append_trader_log(
                sym,
                "EXIT",
                f"🛑 {sym} {pos['close_reason']} @ {cur_sl} kapandı ({float(pos['realized_pnl']):+.2f}$)",
            )
            await self._finalize_closed_test_trade(pos, now_ts=now_ts)
            return True

        # 2. Check TP2 full target hit
        tp2_hit = (px >= tp2) if d == "BUY" else (px <= tp2)
        if tp2_hit:
            rem_frac = min(1.0, qty / max(qty0, 1e-9))
            gross = personal_service._compute_pnl(sym, d, qty, entry, tp2)
            fee_part = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), rem_frac, qty=qty0)
            pos["fee_usd"] = round(float(pos.get("fee_usd") or 0.0) + fee_part, 2)
            pos["realized_pnl"] = round(float(pos.get("realized_pnl") or 0.0) + gross - fee_part, 2)
            pos["unrealized_pnl"] = 0.0
            pos["current_price"] = tp2
            pos["exit_price"] = tp2
            pos["roe_pct"] = round((float(pos["realized_pnl"]) / margin) * 100.0, 2)
            pos["status"] = "CLOSED"
            pos["close_reason"] = "TAKE_PROFIT_2"
            pos["closed_at"] = _now_iso()
            self._append_trader_log(
                sym,
                "EXIT",
                f"🎯 {sym} TP2 Ana Hedef @ {tp2} alındı! Net: {float(pos['realized_pnl']):+.2f}$",
            )
            await self._finalize_closed_test_trade(pos, now_ts=now_ts)
            return True

        # HARMAN positions follow the exit plan of the engine that triggered them (same numbers as the backtest)
        if str(ctx.get("exit_profile") or "") == ENGINE_PLAN_PROFILE:
            return await self._advance_engine_plan_position(pos, px, now_ts, spec, d, entry, qty, qty0, one_r, best_px, atr_val)

        # Supertrend 4h positions follow their own backtested plan (app/quant/supertrend_4h.py), not v9 physics
        if str(ctx.get("exit_profile") or "") == st4h.EXIT_PROFILE:
            return await self._advance_supertrend_position(pos, px, now_ts, spec, d, entry, qty, qty0, one_r, best_px, atr_val)

        # 3. Asymmetric Triple-Barrier Runner: 0% partial below +1.40R!
        # At >= +1.40R (or TP1), bank 30% partial (60% in Mean-Reversion) + lock SL -> Entry + 0.20R!
        q_reg = str(ctx.get("quant_regime") or "TREND_EXPANSION")
        part_frac = 0.60 if q_reg == "MEAN_REVERSION_RANGE" else 0.30
        tp1_reached = ((px >= tp1) if d == "BUY" else (px <= tp1)) and cur_r >= 1.38
        if (not pos.get("tp1_hit")) and (tp1_reached or cur_r >= 1.40):
            close_qty = round(qty0 * part_frac, 6)
            rem_qty = max(1e-6, round(qty - close_qty, 6))
            part_gross = personal_service._compute_pnl(sym, d, close_qty, entry, px)
            part_fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), part_frac, qty=qty0)
            pos["fee_usd"] = round(float(pos.get("fee_usd") or 0.0) + part_fee, 2)
            pos["realized_pnl"] = round(float(pos.get("realized_pnl") or 0.0) + part_gross - part_fee, 2)
            pos["quantity"] = rem_qty
            pos["lot_size"] = rem_qty
            pos["tp1_hit"] = True
            pos["breakeven_armed"] = True
            be_plus = round(
                (entry + 0.20 * one_r) if d == "BUY" else max(spec.pip_size, entry - 0.20 * one_r),
                spec.decimals,
            )
            pos["stop_loss"] = max(cur_sl, be_plus) if d == "BUY" else min(cur_sl, be_plus)
            cur_sl = float(pos["stop_loss"])
            qty = rem_qty
            transitioned = True
            self._append_trader_log(
                sym,
                "MANAGE",
                f"✅ {sym} +{max(1.40, cur_r):.2f}R ulaşıldı (%{int(part_frac * 100)} kâr alındı) · SL Giriş+0.20R ({cur_sl}) kilitlendi",
            )

        # 4. Vertical Stagnation Barrier: if open >= 16 bars (~80m on 5m) with MFE < +0.45R & decayed ER < 0.18, exit near scratch!
        hold_s = float(pos.get("hold_seconds") or 0.0)
        er_ctx = float(ctx.get("kaufman_er_20", 0.35) or 0.35)
        if (not pos.get("tp1_hit")) and hold_s >= 4800.0 and float(pos.get("mfe_r") or 0.0) < 0.45 and er_ctx < 0.18:
            rem_frac_s = min(1.0, qty / max(qty0, 1e-9))
            gross_s = personal_service._compute_pnl(sym, d, qty, entry, px)
            fee_s = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), rem_frac_s, qty=qty0)
            pos["fee_usd"] = round(float(pos.get("fee_usd") or 0.0) + fee_s, 2)
            pos["realized_pnl"] = round(float(pos.get("realized_pnl") or 0.0) + gross_s - fee_s, 2)
            pos["unrealized_pnl"] = 0.0
            pos["exit_price"] = px
            pos["roe_pct"] = round((float(pos["realized_pnl"]) / margin) * 100.0, 2)
            pos["status"] = "CLOSED"
            pos["close_reason"] = "VERTICAL_STAGNATION"
            pos["closed_at"] = _now_iso()
            self._append_trader_log(
                sym,
                "EXIT",
                f"⏱️ {sym} Dikey Zaman Bariyeri (16+ mum ivmesiz <+0.45R) @ {px} başabaş/scratch çıkıldı ({float(pos['realized_pnl']):+.2f}$)",
            )
            await self._finalize_closed_test_trade(pos, now_ts=now_ts)
            return True

        # 5. Trail remaining 70% runner toward 3.5R with wide 2.8x ATR Chandelier stop
        trail_m = 2.4 if q_reg == "MEAN_REVERSION_RANGE" else 2.8
        if pos.get("tp1_hit") or cur_r >= 1.45:
            if d == "BUY":
                trail_cand = round(best_px - trail_m * atr_val, spec.decimals)
                if trail_cand > cur_sl + spec.pip_size and trail_cand < px - spec.pip_size:
                    pos["stop_loss"] = trail_cand
                    transitioned = True
            else:
                trail_cand = round(best_px + trail_m * atr_val, spec.decimals)
                if trail_cand < cur_sl - spec.pip_size and trail_cand > px + spec.pip_size:
                    pos["stop_loss"] = trail_cand
                    transitioned = True

        # Update live unrealized PnL & ROE on open remainder
        rem_frac = min(1.0, qty / max(qty0, 1e-9))
        open_gross = personal_service._compute_pnl(sym, d, qty, entry, px)
        est_rem_fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), rem_frac, qty=qty0)
        net_unreal = round(open_gross - est_rem_fee, 2)
        pos["unrealized_pnl"] = net_unreal
        total_eq_pnl = float(pos.get("realized_pnl") or 0.0) + net_unreal
        pos["roe_pct"] = round((total_eq_pnl / margin) * 100.0, 2)
        return transitioned

    async def _supertrend_entries(
        self,
        cfg: dict[str, Any],
        candidate_syms: list[str],
        open_symbols: set[str],
        ai_open: list[dict[str, Any]],
        max_open: int,
        used_margin: float,
        budget_cap: float,
        stake_usd: float,
        now_ts: float,
    ) -> float:
        """Supertrend 4h entries (returns the margin in use afterwards): each pair is checked once per newly closed 4h bar (crypto only — the
        strategy was validated on crypto). Writes one 'why nothing opened' line per bar to the trader log."""
        from app.market.history import load_deep_chart_history

        last_closed = (int(now_ts) // st4h.BAR_SEC) * st4h.BAR_SEC - st4h.BAR_SEC
        checked = self._st_checked_bar
        retry_at = self._st_retry_at
        tally = self._st_bar_tally.setdefault(last_closed, {"scanned": 0, "opened": 0, "logged": 0})
        for old in [k for k in self._st_bar_tally if k < last_closed]:
            self._st_bar_tally.pop(old, None)
        for sym in candidate_syms:
            if len(ai_open) >= max_open:
                break
            spec = get_instrument(sym)
            if spec.asset_class != "CRYPTO" or sym in open_symbols:
                continue
            if checked.get(sym) == last_closed or retry_at.get(sym, 0.0) > now_ts:
                continue
            if not is_symbol_market_open(sym):
                continue
            try:
                hist = await load_deep_chart_history(sym, timeframe=st4h.TIMEFRAME, range_key="3A", include_warmup_bars=0)
            except Exception as exc:
                logger.warning("Supertrend 4h history failed for %s: %s", sym, exc)
                retry_at[sym] = now_ts + 60.0
                continue
            bars = hist.get("_all_with_warmup") or hist.get("candles") or []
            rows = st4h.closed_bars(bars, now_ts)
            if hist.get("effective_timeframe") not in (None, st4h.TIMEFRAME) or not rows or int(rows[-1]["time"]) < last_closed:
                # The history source has not caught up with the bar that just closed: look again shortly
                retry_at[sym] = now_ts + 60.0
                continue
            checked[sym] = last_closed
            tally["scanned"] += 1
            sig = st4h.evaluate_latest(rows, now_ts)
            if sig is None:
                continue
            d = str(sig["direction"])
            risk = self._news_risk_for(sym, d, now_ts)
            if risk["block"]:
                self._append_trader_log(
                    sym,
                    "SKIP",
                    f"🛡️ {sym} {'AL' if d == 'BUY' else 'SAT'} sinyali haber kalkanı nedeniyle açılmadı — "
                    + " · ".join(risk["reasons_tr"]),
                )
                continue
            if not await self._risk_allows(cfg, sym, d, spec.asset_class, None):
                continue
            try:
                tk = await market_feed.get_latest_tick(sym)
            except Exception:
                continue
            if not tk or tk.status != "LIVE" or tk.price <= 0:
                continue
            ref = float((tk.ask if d == "BUY" else tk.bid) or tk.price)
            lv = st4h.plan_levels(ref, d, float(sig["sl_dist"]))
            eff_stake = min(stake_usd, max(1.0, round(budget_cap * 0.88 - used_margin, 2)))
            tr = await self.place_order(
                symbol=sym,
                direction=d,
                timeframe=st4h.TIMEFRAME,
                stop_loss=round(lv["stop_loss"], spec.decimals),
                tp1=round(lv["tp1"], spec.decimals),
                tp2=round(lv["tp2"], spec.decimals),
                budget_usd=eff_stake,
                leverage_override=float(min(3, max(2, int(cfg.get("max_leverage") or 3)))),
                mt5_margin_leverage=int(cfg.get("mt5_margin_leverage") or 200),
                strategy_source="AI_TRADER",
                entry_context_override={
                    "engine": st4h.ENGINE_ID,
                    "exit_profile": st4h.EXIT_PROFILE,
                    "timeframe": st4h.TIMEFRAME,
                    "atr_val": float(sig["atr"]),
                    "signal_bar_ts": int(sig["bar_ts"]),
                    "reason_tr": sig["reason_tr"],
                    "rr_ratio": st4h.TP1_R,
                    # News state at entry, to measure later whether trades with the news did better
                    **risk["record"],
                },
            )
            self._append_trader_log(
                sym,
                "OPEN",
                f"🧭 {sym} {'AL' if d == 'BUY' else 'SAT'} açıldı — {sig['reason_tr']} · stop 2×ATR, +{st4h.TP1_R:.1f}R'de yarısı kâra",
            )
            tally["opened"] += 1
            ai_open.append(tr)
            open_symbols.add(sym)
            used_margin += float(tr.get("margin_used") or eff_stake)

        pending = [
            s_
            for s_ in candidate_syms
            if get_instrument(s_).asset_class == "CRYPTO" and s_ not in open_symbols and checked.get(s_) != last_closed
        ]
        if tally["scanned"] and not pending and not tally["logged"]:
            tally["logged"] = 1
            if tally["opened"] == 0:
                self._append_trader_log(
                    "—",
                    "SCAN",
                    f"🔎 Supertrend 4s: {tally['scanned']} kripto parite son kapanan 4 saatlik mumda tarandı — "
                    "yeni dönüş sinyali yok, sonraki mum bekleniyor",
                )
        return used_margin

    async def _harman_entries(
        self,
        cfg: dict[str, Any],
        candidate_syms: list[str],
        open_symbols: set[str],
        ai_open: list[dict[str, Any]],
        max_open: int,
        used_margin: float,
        budget_cap: float,
        stake_usd: float,
        now_ts: float,
    ) -> float:
        """HARMAN entries (returns the margin in use afterwards): each crypto pair is looked at once per hour; a
        blend signal whose bar closed within the last hour opens a trade with the triggering engine's own plan.
        At most 3 pairs are evaluated per pass (each evaluation runs every engine on the pair)."""
        from app.market.signal_ledger import get_all_engine_signals
        from app.quant import signal_engines as se

        # HARMAN's engines run on 2h / 4h / 1d bars, which all close on 2-hour boundaries. Right after each close
        # every pair is checked every HARMAN_RECHECK_SEC for HARMAN_WINDOW_SEC (the history can lag a few minutes),
        # and only a signal of that latest close is taken. (An hourly check used to miss a signal whose bar data
        # arrived after the check: the next check found it more than an hour old.)
        slot = (int(now_ts) // HARMAN_SLOT_SEC) * HARMAN_SLOT_SEC
        if now_ts - slot > HARMAN_WINDOW_SEC:
            return used_margin
        if str(cfg.get("autonomous_scope") or "ALL_LIVE").upper() == "ALL_LIVE":
            # the validated pool pairs too (tools/universe_check.py), after the core list
            candidate_syms = list(candidate_syms) + [p_ for p_ in se.extra_crypto_pairs() if p_ not in candidate_syms]
        names = {e["id"]: f"{e.get('label', e['id'])} {e['timeframe']}" for m in ("CRYPTO", "GOLD") for e in se.engines(include_blend_only=True, market=m)}
        names["ST4H"] = "Supertrend 4s"
        budget = 3
        for sym in candidate_syms:
            if len(ai_open) >= max_open or budget <= 0:
                break
            spec = get_instrument(sym)
            market = se.market_for(sym)
            # crypto HARMAN on crypto pairs; gold has its own HARMAN when its research passed (tools/gold_search.py)
            allowed = (market == "CRYPTO" and spec.asset_class == "CRYPTO") or market == "GOLD"
            # gold HARMAN may hold a second same-direction position (blend `max_open_per_pair`, tools/more_signals_study.py)
            stack = int((se.blend_config(market) or {}).get("max_open_per_pair") or 1)
            mine = [t for t in ai_open if str(t.get("symbol") or "") == sym]
            if not allowed or not se.blend_config(market):
                continue
            if sym in open_symbols and (stack < 2 or not mine or len(mine) >= stack):
                continue
            last = self._harman_checked_hour.get(sym, 0)
            if last >= slot and now_ts - last < HARMAN_RECHECK_SEC:
                continue
            if self._harman_done_slot.get(sym) == slot:
                continue  # this close's signal was already found (taken or skipped)
            if not is_symbol_market_open(sym):
                continue
            budget -= 1
            self._harman_checked_hour[sym] = int(now_ts)
            try:
                pack = await get_all_engine_signals(symbol=sym)
            except Exception as exc:
                logger.warning("HARMAN signals failed for %s: %s", sym, exc)
                self._harman_checked_hour.pop(sym, None)
                continue
            # HARMAN-FIX replaces HARMAN only while its forward shadow verdict is PROMOTE (app/market/harman_shadow.py)
            from app.market import harman_shadow

            use_key = "blend_challenger" if harman_shadow.is_active() and (pack.get("blend_challenger") or {}).get("enabled") else "blend"
            sigs = (pack.get(use_key) or {}).get("signals") or []
            if not sigs:
                continue
            sig = sigs[-1]
            known = int(sig["entry_ts"])
            if not (slot <= known <= now_ts) or (sym, known) in self._harman_taken:
                continue
            self._harman_done_slot[sym] = slot
            eng = se.get_engine(str(sig["engine"]), market)
            if eng is None:
                continue
            # TradingAgents shadow trainer: its opinion is recorded next to the real result; it never decides here
            tradingagents_shadow.schedule({
                "symbol": sym, "direction": str(sig["direction"]), "known": int(sig["entry_ts"]),
                "trigger_engine": names.get(eng["id"], eng["id"]), "score": sig.get("score"),
                "voters": ", ".join(str(v.get("engine")) for v in (sig.get("voters") or []) if isinstance(v, dict) and v.get("same_side")) or None,
                "entry_price": sig.get("entry_price"), "stop_loss": sig.get("stop_loss"), "reason_tr": sig.get("reason_tr"),
            })
            d = str(sig["direction"])
            if mine and any(str(t.get("direction") or "") != d for t in mine):
                self._harman_taken.add((sym, known))  # a second position only in the open one's direction
                continue
            # Agent desk (app/ai/agent_desk.py): its verdict is always recorded; it filters only after its forward
            # verdict is PROMOTE. A failed or slow desk never blocks a trade.
            desk_c = {"symbol": sym, "direction": d, "known": known, "trigger_engine": names.get(eng["id"], eng["id"])}
            if agent_desk.is_active():
                desk = await agent_desk.gate(desk_c)
                if desk and desk.get("verdict") == "DISAGREE":
                    self._harman_taken.add((sym, known))
                    self._harman_done_slot[sym] = slot
                    self._append_trader_log(
                        sym, "SKIP", f"🧑‍💼 {sym} HARMAN {'AL' if d == 'BUY' else 'SAT'} ajan masası katılmadığı için açılmadı — "
                        + str(desk.get("summary_tr") or "")[:220]
                    )
                    continue
            else:
                agent_desk.schedule(desk_c)
            risk = self._news_risk_for(sym, d, now_ts)
            if risk["block"]:
                self._harman_taken.add((sym, known))
                self._append_trader_log(
                    sym, "SKIP", f"🛡️ {sym} HARMAN {'AL' if d == 'BUY' else 'SAT'} haber kalkanı nedeniyle açılmadı — " + " · ".join(risk["reasons_tr"])
                )
                continue
            eff_stake = min(stake_usd, max(1.0, round(budget_cap * 0.88 - used_margin, 2)))
            self._harman_taken.add((sym, known))
            mode = fable_decider.normalize_mode(cfg.get("fable_mode"))
            if mode != "OFF":
                # Fable decides in the background: a decision can take a minute and position management must not wait
                task = asyncio.create_task(
                    self._fable_decide_and_open(cfg, sym, sig, eng, market, eff_stake, risk, pack, names, mode, now_ts)
                )
                self._fable_tasks.add(task)
                task.add_done_callback(self._fable_tasks.discard)
                open_symbols.add(sym)  # reserved for this pass
                continue
            tr = await self._harman_open(cfg, sym, sig, eng, eff_stake, risk, names)
            if tr is None:
                continue
            ai_open.append(tr)
            open_symbols.add(sym)
            used_margin += float(tr.get("margin_used") or eff_stake)
        return used_margin


    async def _nova_entries(
        self,
        cfg: dict[str, Any],
        candidate_syms: list[str],
        open_symbols: set[str],
        ai_open: list[dict[str, Any]],
        max_open: int,
        used_margin: float,
        budget_cap: float,
        stake_usd: float,
        now_ts: float,
    ) -> float:
        """
        Multi-Timeframe (`1m, 5m, 10m, 15m, 30m, 1h, 4h`) NOVA AI autonomous paper trader pass.
        Uses closed-candle bucket deduplication + rotating evaluation budget so all 7 timeframes
        are tracked continuously with near-zero CPU overhead.
        """
        from app.nova import NOVA_ENGINE_VERSION
        from app.nova.config_state import get_nova_config
        from app.nova.engine import TF_LABELS_TR, TF_SEC_MAP, resolve_nova_timeframe
        from app.nova.router import evaluate_latest_nova_for_autotrader
        from app.nova.simulator import DEFAULT_NOVA_EXIT, TIMEFRAME_MAX_HOLD

        nova_cfg = await get_nova_config()
        if not nova_cfg.get("enabled", True):
            return used_margin

        raw_tfs = cfg.get("nova_active_timeframes")
        if isinstance(raw_tfs, list) and raw_tfs:
            active_tfs = []
            for t_item in raw_tfs:
                ntf, _, _ = resolve_nova_timeframe(str(t_item))
                if ntf not in active_tfs:
                    active_tfs.append(ntf)
        else:
            active_tfs = ["1m", "5m", "10m", "15m", "30m", "1h", "4h"]
        if not active_tfs:
            return used_margin

        from app.simulation.ai_sim_analytics import _collect_fast_oos_lookup

        oos_map = _collect_fast_oos_lookup()
        has_live_oos_cache = any(not bool(v.get("from_registry")) for v in oos_map.values())

        # Compute live virtual equity for Equal-Dollar-Risk (`1R = fixed % of equity`) sizing
        equity_usd = float(cfg.get("starting_balance_usd") or 100.0)
        try:
            st_eq = self._storage()
            closed_eq = await st_eq.load_test_workspace_trades(status="CLOSED", limit=500)
            open_eq = await st_eq.load_test_workspace_trades(status="OPEN", limit=80)
            realized_eq = sum(float(t.get("realized_pnl") or 0.0) for t in closed_eq) + sum(
                float(t.get("realized_pnl") or 0.0) for t in open_eq
            )
            unreal_eq = sum(float(t.get("unrealized_pnl") or 0.0) for t in open_eq)
            equity_usd = max(10.0, round(equity_usd + realized_eq + unreal_eq, 2))
        except Exception:
            equity_usd = max(10.0, float(cfg.get("starting_balance_usd") or 100.0))
        risk_pct_cfg = float(cfg.get("risk_pct") or 1.0)
        mt5_lev_cfg = int(cfg.get("mt5_margin_leverage") or 200)

        # HARD QUALITY FLOOR (ZERO `rest` FALLTHROUGH!):
        # Only schedule cells with verified OOS edge (`1m/5m`: n>=10, WR>=60%, PF>=1.25;
        # `10m..4h`: (n>=8, WR>=58%, PF>=1.18) or (n>=6, WR>=64%, PF>=1.30)).
        from app.nova.daily_accuracy_governor import live_precision_shield_for

        verified_candidates: list[tuple[int, float, str, str]] = []
        cold_probe_candidates: list[tuple[str, str]] = []
        for sym in candidate_syms:
            if sym in open_symbols:
                continue
            if self._pair_chop_cooldown_until.get(sym, 0.0) > now_ts:
                continue
            if not is_symbol_market_open(sym):
                continue
            for n_tf in active_tfs:
                tf_sec_k = TF_SEC_MAP.get(n_tf, 900)
                cur_bucket = int(now_ts) // tf_sec_k
                if self._nova_checked_bucket.get((sym, n_tf)) == cur_bucket:
                    continue
                sh_cell = live_precision_shield_for(sym, n_tf)
                if isinstance(sh_cell, dict) and bool(sh_cell.get("active", True)) and bool(sh_cell.get("exclude_from_sim", True)):
                    # V13 DEFENSIVE_SELECTIVE_SHIELD: noisy <55% cell excluded from autonomous Test Simulation auto-entries
                    self._nova_checked_bucket[(sym, n_tf)] = cur_bucket
                    continue
                oos_hit = oos_map.get((sym, n_tf))
                if oos_hit is not None:
                    n_oos = int(oos_hit.get("resolved_count") or 0)
                    wr_oos = float(oos_hit["accuracy_pct"]) if oos_hit.get("accuracy_pct") is not None else None
                    pf_oos = float(oos_hit["profit_factor"]) if oos_hit.get("profit_factor") is not None else None
                    if passes_nova_oos_quality_floor(n_tf, n_oos, wr_oos, pf_oos):
                        verified_candidates.append(
                            compute_nova_candidate_sort_key(sym, n_tf, float(wr_oos or 0.0), float(pf_oos or 0.0))
                        )
                    else:
                        # Known OOS failed the hard quality floor: mark bucket checked & never trade
                        self._nova_checked_bucket[(sym, n_tf)] = cur_bucket
                else:
                    # Uncached cell on cold boot (e.g. XAUUSD GoldPro 5m / 1h before first eval):
                    # probe once per bar to populate OOS cache; post-eval hard OOS floor still strictly gates entry!
                    cold_probe_candidates.append((sym, n_tf))

        verified_candidates.sort()
        ordered_work: list[tuple[str, str]] = [(s, t) for _tp, _es, s, t in verified_candidates]
        if cold_probe_candidates:
            # Prioritize XAUUSD and core swing/intraday TFs when warming uncached cells
            cold_probe_candidates.sort(
                key=lambda pair: (
                    0 if pair[0] == "XAUUSD" else 1,
                    0 if pair[1] in ("15m", "30m", "1h", "10m", "5m") else 1,
                )
            )
            r_idx = self._nova_tf_scan_cursor % len(cold_probe_candidates)
            rotated_probes = cold_probe_candidates[r_idx:] + cold_probe_candidates[:r_idx]
            self._nova_tf_scan_cursor = (r_idx + max(2, len(active_tfs) // 2)) % max(1, len(cold_probe_candidates))
            ordered_work.extend(rotated_probes)
        if not ordered_work:
            return used_margin
        eval_budget = min(len(ordered_work), max(10, len(active_tfs) * 2))

        for sym, nova_tf in ordered_work[:eval_budget]:
            if len(ai_open) >= max_open or (budget_cap * 0.88 - used_margin) < 0.50:
                break
            if sym in open_symbols:
                continue
            tf_sec = TF_SEC_MAP.get(nova_tf, 900)
            self._nova_checked_bucket[(sym, nova_tf)] = int(now_ts) // tf_sec
            try:
                sig = await evaluate_latest_nova_for_autotrader(sym, nova_tf)
            except Exception:
                continue
            if not sig:
                continue
            bar_ts = int(sig["bar_ts"])
            if (sym, nova_tf, bar_ts) in self._nova_taken:
                continue

            # Post-evaluation HARD OOS QUALITY FLOOR (never allow <58%/60% OOS or unverified cells through!)
            oos_cached = oos_map.get((sym, nova_tf)) or {}
            has_explicit_sig_oos_meta = ("slot_oos_count" in sig) or ("slot_oos_pf" in sig)
            if has_explicit_sig_oos_meta:
                eff_n_oos = int(sig.get("slot_oos_count") or 0)
                eff_wr_oos = (
                    float(sig["slot_oos_accuracy_pct"])
                    if sig.get("slot_oos_accuracy_pct") is not None
                    else None
                )
                eff_pf_oos = float(sig.get("slot_oos_pf") or 0.0) if sig.get("slot_oos_pf") is not None else None
            elif sig.get("slot_oos_accuracy_pct") is not None:
                eff_wr_oos = float(sig["slot_oos_accuracy_pct"])
                live_cached_ok = bool(oos_cached) and not bool(oos_cached.get("from_registry"))
                eff_n_oos = int((oos_cached.get("resolved_count") if live_cached_ok else 0) or 12)
                eff_pf_oos = float(
                    (oos_cached.get("profit_factor") if live_cached_ok else 0.0)
                    or (1.45 if eff_wr_oos >= 58.0 else 0.95)
                )
            elif oos_cached:
                eff_n_oos = int(oos_cached.get("resolved_count") or 0)
                eff_wr_oos = float(oos_cached["accuracy_pct"]) if oos_cached.get("accuracy_pct") is not None else None
                eff_pf_oos = float(oos_cached["profit_factor"]) if oos_cached.get("profit_factor") is not None else None
            else:
                eff_n_oos, eff_wr_oos, eff_pf_oos = 0, None, None

            if not passes_nova_oos_quality_floor(nova_tf, eff_n_oos, eff_wr_oos, eff_pf_oos):
                self._nova_taken.add((sym, nova_tf, bar_ts))
                continue

            d = str(sig["direction"])
            spec = get_instrument(sym)
            tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)

            # 1) Counter-News & High-Urgency Shock Veto (`news_alignment == "AGAINST"` with `urgency >= 75`)
            risk = self._news_risk_for(sym, d, now_ts)
            news_rec = risk.get("record") or {}
            news_align = str(news_rec.get("news_alignment") or "").upper()
            news_urg = float(news_rec.get("news_urgency") or 0.0)
            if risk["block"] or (news_align == "AGAINST" and news_urg >= 75.0):
                self._nova_taken.add((sym, nova_tf, bar_ts))
                why_news = (
                    " · ".join(risk["reasons_tr"])
                    if risk["block"]
                    else f"Ters yönlü yüksek aciliyetli haber akışı (aciliyet {int(news_urg)})"
                )
                self._append_trader_log(
                    sym,
                    "SKIP",
                    f"🛡️ {sym} NOVA ({tf_tr}) {'AL' if d == 'BUY' else 'SAT'} haber kalkanı nedeniyle açılmadı — {why_news}",
                )
                continue

            # 2) Fast-TF (`1m/5m`) Causal Regime Noise / Range-Chop Veto without A+ Multi-Specialist Confluence
            conf_codes = list(sig.get("confirmed_family_codes") or [])
            lead_spec_code = str(sig.get("specialist") or "").upper()
            if lead_spec_code and lead_spec_code not in conf_codes:
                conf_codes.insert(0, lead_spec_code)
            q_grade_sig = str(sig.get("quality_grade") or "A").upper()
            has_aplus_confluence = q_grade_sig == "A+" and (bool(sig.get("is_consensus")) or len(conf_codes) >= 2)
            if nova_tf in ("1m", "5m") and not has_aplus_confluence:
                from app.brain.meta_learner import brain_service

                sig_regimes = {
                    str(sig.get("quant_regime") or "").upper(),
                    str(sig.get("causal_regime") or "").upper(),
                    str(sig.get("regime") or "").upper(),
                    str((sig.get("decision_trace") or {}).get("regime") or "").upper(),
                    str(brain_service.active_pair_regimes.get(sym, "")).upper(),
                }
                if sig_regimes & {"NO_TRADE_NOISE_ZONE", "RANGE_CHOP"}:
                    self._nova_taken.add((sym, nova_tf, bar_ts))
                    self._append_trader_log(
                        sym,
                        "SKIP",
                        f"🛡️ {sym} NOVA ({tf_tr}) yatay/gürültü rejiminde A+ çoklu uzman teyidi olmadan açılmadı",
                    )
                    continue

            if not await self._risk_allows(cfg, sym, d, spec.asset_class, bar_ts):
                self._nova_taken.add((sym, nova_tf, bar_ts))
                continue
            try:
                tk = await live_quote(sym)
            except Exception:
                continue
            if not tk or tk.status != "LIVE" or tk.price <= 0:
                continue

            ref = float((tk.ask if d == "BUY" else tk.bid) or tk.price)
            sl_dist = abs(float(sig["entry_price"]) - float(sig["sl_price"]))
            if sl_dist <= 0:
                continue

            raw_tp1_r = float(sig.get("tp1_r") or DEFAULT_NOVA_EXIT.tp1_r)
            tp1_r = max(0.85, raw_tp1_r)
            tp2_r = max(tp1_r + 0.85, float(sig.get("tp2_r") or DEFAULT_NOVA_EXIT.tp2_r))
            tp1_part = float(sig.get("tp1_part") or DEFAULT_NOVA_EXIT.tp1_part)
            lock_r = float(sig.get("lock_r_after_tp1") or DEFAULT_NOVA_EXIT.lock_r_after_tp1)
            trail_atr = float(sig.get("trail_atr_mult") or DEFAULT_NOVA_EXIT.trail_atr_mult)
            struct_atr_px = float(sig.get("structural_atr_px") or (sl_dist / 1.8))

            spread_px = max(0.0, float(getattr(tk, "ask", ref) or ref) - float(getattr(tk, "bid", ref) or ref))
            if spread_px > 0.32 * tp1_r * sl_dist:
                self._nova_taken.add((sym, nova_tf, bar_ts))
                self._append_trader_log(
                    sym,
                    "SKIP",
                    f"🛡️ {sym} NOVA ({tf_tr}) anlık spread yüksek ({spread_px:.4f}) — TP1 kâr oranı korundu",
                )
                continue

            # 3) Equal-Dollar-Risk (`1R`) Position Sizing + Round-Trip Fee-to-Risk Veto (`<= 18%` of `1R`)
            sizing = compute_risk_normalized_nova_sizing(
                symbol=sym,
                entry_price=ref,
                sl_dist=sl_dist,
                equity_usd=equity_usd,
                risk_pct=risk_pct_cfg,
                stake_usd=stake_usd,
                used_margin_usd=used_margin,
                budget_cap_usd=budget_cap,
                mt5_margin_leverage=mt5_lev_cfg,
            )
            if sizing is None:
                continue
            qty_norm = float(sizing["lot_size"])
            notional_norm = float(sizing["notional_usd"])
            target_risk_usd = float(sizing["target_risk_usd"])
            actual_1r_risk_usd = min(target_risk_usd, max(0.05, float(sizing["sl_loss_usd"])))
            unit_val_px = max(usd_per_price_unit_per_lot(spec.symbol, ref), 1e-9)
            est_spread_usd = spread_px * unit_val_px * qty_norm
            est_fee_usd = _estimate_roundtrip_fee_usd(spec, notional_norm, 1.0, qty=qty_norm)
            est_roundtrip_cost_usd = est_spread_usd + est_fee_usd
            if est_roundtrip_cost_usd > 0.18 * actual_1r_risk_usd:
                self._nova_taken.add((sym, nova_tf, bar_ts))
                self._append_trader_log(
                    sym,
                    "SKIP",
                    f"🛡️ {sym} NOVA ({tf_tr}) tahmini komisyon+spread (${est_roundtrip_cost_usd:.2f}) 1R riskin (${actual_1r_risk_usd:.2f}) %18 sınırını aştığı için elendi",
                )
                continue

            sgn = 1 if d == "BUY" else -1
            eff_stake = float(sizing["margin_used_usd"])
            cost_r_cushion = round((est_roundtrip_cost_usd / max(float(sizing["sl_loss_usd"]), 0.05)) + 0.12, 3)
            eff_lock_r = round(min(tp1_r * 0.65, max(lock_r, cost_r_cushion)), 3)
            max_hold_bars = SIM_MAX_HOLD_BARS.get(nova_tf, TIMEFRAME_MAX_HOLD.get(nova_tf, 30))
            sig_ver = str(sig.get("engine_version") or NOVA_ENGINE_VERSION)
            exit_prof_code = str(sig.get("exit_profile") or DEFAULT_NOVA_EXIT.profile_code)

            p_edge_raw = sig.get("p_edge")
            raw_score_val = float(sig.get("score") or 72.0)
            if p_edge_raw is not None and 0.0 < float(p_edge_raw) <= 1.0:
                ai_conf_pct = round(max(raw_score_val, float(p_edge_raw) * 100.0), 1)
            else:
                ai_conf_pct = round(min(98.0, max(45.0, raw_score_val)), 1)
            slot_oos_acc = round(float(eff_wr_oos), 1) if eff_wr_oos is not None else None

            nova_plan = {
                "name": f"NOVA_{exit_prof_code}",
                "tp_r": None,
                "ma_exit": False,
                "tp1_r": tp1_r,
                "part": tp1_part,
                "lock_r": eff_lock_r,
                "lock_after_ts": 0,
                "lock_applied": False,
                "trail_atr": trail_atr,
                "trail_from_r": round(max(tp1_r + 0.25, 1.15), 2),
                "cap_r": tp2_r,
                "timeframe": nova_tf,
                "max_hold_sec": max_hold_bars * tf_sec,
            }
            recorded_profile = {
                "autonomous_mode_preset": str(cfg.get("autonomous_mode_preset") or "ACTIVE"),
                "autonomous_scope": str(cfg.get("autonomous_scope") or "ALL_LIVE"),
                "sizing_mode": "RISK_1R_V12_5",
                "target_risk_usd": round(target_risk_usd, 2),
                "stake_usd": round(eff_stake, 2),
                "max_leverage": int(sizing["effective_leverage"]) if spec.asset_class == "CRYPTO" else int(cfg.get("max_leverage") or 3),
                "mt5_margin_leverage": mt5_lev_cfg,
                "requested_timeframe": nova_tf,
                "effective_timeframe": nova_tf,
                "aplus_only": bool(nova_cfg.get("aplus_only", False)),
                "consensus_only": bool(nova_cfg.get("consensus_only", False)),
                "dynamic_exit_enabled": bool(nova_cfg.get("dynamic_exit_enabled", True)),
                "exit_profile_code": exit_prof_code,
            }

            self._nova_taken.add((sym, nova_tf, bar_ts))
            tr = await self.place_order(
                symbol=sym,
                direction=d,
                timeframe=nova_tf,
                stop_loss=round(ref - sgn * sl_dist, spec.decimals),
                tp1=round(ref + sgn * tp1_r * sl_dist, spec.decimals),
                tp2=round(ref + sgn * tp2_r * sl_dist, spec.decimals),
                entry_price_override=ref,
                lot_size=qty_norm,
                leverage_override=float(sizing["effective_leverage"]) if spec.asset_class == "CRYPTO" else None,
                mt5_margin_leverage=mt5_lev_cfg,
                strategy_source="AI_TRADER",
                exact_sim_lot=True,
                entry_context_override={
                    "engine": NOVA_ID,
                    "engine_version": sig_ver,
                    "nova_signal_id": str(sig.get("id") or ""),
                    "specialist": lead_spec_code,
                    "specialist_label_tr": str(sig.get("specialist_label_tr") or lead_spec_code),
                    "confirmed_specialists": conf_codes,
                    "confirmed_specialist_labels_tr": list(sig.get("confirmed_specialists") or []),
                    "decision_features": list(sig.get("decision_features") or []),
                    "context_id": int(sig.get("context_id") or 0),
                    "signal_entry_price": float(sig.get("entry_price") or ref),
                    "quality_grade": str(sig.get("quality_grade") or "A"),
                    "exit_profile": ENGINE_PLAN_PROFILE,
                    "exit_profile_code": exit_prof_code,
                    "exit_profile_label_tr": str(sig.get("exit_profile_label_tr") or ""),
                    "exit_plan": nova_plan,
                    "recorded_profile": recorded_profile,
                    "sizing_mode": "RISK_1R_V12_5",
                    "target_risk_usd": round(target_risk_usd, 4),
                    "timeframe": nova_tf,
                    "timeframe_label_tr": tf_tr,
                    "ai_confidence_pct": ai_conf_pct,
                    "slot_oos_accuracy_pct": slot_oos_acc,
                    "slot_oos_pf": round(float(eff_pf_oos), 2) if eff_pf_oos is not None else None,
                    "slot_oos_count": eff_n_oos,
                    "atr_val": struct_atr_px,
                    "signal_known_ts": bar_ts,
                    "signal_bar_ts": bar_ts,
                    "confluence_score": ai_conf_pct,
                    "reason_tr": str(sig.get("reason_tr") or "✦ NOVA AI çoklu zaman dilimi onayı"),
                    "rr_ratio": tp2_r,
                    **risk["record"],
                },
            )
            if tr is None:
                continue
            part_pct = int(round(tp1_part * 100))
            oos_note = f" · OOS %{slot_oos_acc:.1f}" if slot_oos_acc is not None else ""
            self._append_trader_log(
                sym,
                "OPEN",
                f"✦ {sym} NOVA AI ({tf_tr}) {'AL' if d == 'BUY' else 'SAT'} açıldı — "
                f"1R=${target_risk_usd:.2f} · AI Güven %{ai_conf_pct:.1f}{oos_note} · +{tp1_r:.2f}R (%{part_pct}) / +{tp2_r:.2f}R hedef",
            )
            ai_open.append(tr)
            open_symbols.add(sym)
            used_margin += float(tr.get("margin_used") or eff_stake)
        return used_margin

    async def _apex_entries(
        self,
        cfg: dict[str, Any],
        candidate_syms: list[str],
        open_symbols: set[str],
        ai_open: list[dict[str, Any]],
        max_open: int,
        used_margin: float,
        budget_cap: float,
        stake_usd: float,
        now_ts: float,
    ) -> float:
        """Isolated APEX (`APEX_TRUTH_V1`) entries for `/test` $100 simulated trader.
        Immediately returns with zero work if APEX master switch (`enabled`) is OFF."""
        from app.apex import (
            evaluate_apex_for_symbol,
            get_apex_config,
            is_apex_enabled_fast,
            load_apex_registry_sync,
        )
        from app.apex.regime import timeframe_to_seconds

        if not is_apex_enabled_fast():
            return used_margin
        apex_cfg = await get_apex_config()
        if not apex_cfg.get("enabled", True):
            return used_margin

        reg_doc = await asyncio.to_thread(load_apex_registry_sync)
        pairs_reg = reg_doc.get("pairs") or {}
        budget = 3

        for sym in candidate_syms:
            if len(ai_open) >= max_open or budget <= 0:
                break
            pinfo = pairs_reg.get(sym)
            if not pinfo or not pinfo.get("supported") or sym in open_symbols:
                continue
            pair_tf_sec = timeframe_to_seconds(str(pinfo.get("timeframe") or "4h"))
            slot = (int(now_ts) // pair_tf_sec) * pair_tf_sec
            if now_ts - slot > min(HARMAN_WINDOW_SEC, max(1800, pair_tf_sec // 2)):
                continue
            last = self._apex_checked_hour.get(sym, 0)
            if last >= slot and now_ts - last < HARMAN_RECHECK_SEC:
                continue
            if self._apex_done_slot.get(sym) == slot:
                continue
            if not is_symbol_market_open(sym):
                continue

            budget -= 1
            self._apex_checked_hour[sym] = int(now_ts)
            try:
                pack = await evaluate_apex_for_symbol(sym, range_key="1A", now_ts=now_ts, mark_live_forward=True)
            except Exception as exc:
                logger.warning("APEX evaluation failed for %s: %s", sym, exc)
                self._apex_checked_hour.pop(sym, None)
                continue

            sigs = pack.get("signals") or []
            if not sigs:
                continue
            sig = sigs[-1]
            known = int(sig["entry_ts"])
            if not (slot <= known <= now_ts) or (sym, known) in self._apex_taken:
                continue
            self._apex_done_slot[sym] = slot
            d = str(sig["direction"])
            spec = get_instrument(sym)

            risk = self._news_risk_for(sym, d, now_ts)
            if risk["block"]:
                self._apex_taken.add((sym, known))
                self._append_trader_log(
                    sym,
                    "SKIP",
                    f"🛡️ {sym} APEX {'AL' if d == 'BUY' else 'SAT'} haber kalkanı nedeniyle açılmadı — "
                    + " · ".join(risk["reasons_tr"]),
                )
                continue
            if not await self._risk_allows(cfg, sym, d, spec.asset_class, known):
                self._apex_taken.add((sym, known))
                continue
            try:
                tk = await live_quote(sym)
            except Exception:
                continue
            if not tk or tk.status != "LIVE" or tk.price <= 0:
                continue

            tf = str(sig.get("timeframe") or pinfo.get("timeframe") or "4h")
            tf_sec = timeframe_to_seconds(tf)
            ex_raw = pinfo.get("exit_config") or {}
            tp1_r = float(ex_raw.get("tp1_r") or 1.5)
            tp2_r = float(ex_raw.get("tp2_r") or 3.0)
            part = float(ex_raw.get("tp1_part") or 0.50)
            lock_r = float(ex_raw.get("lock_r_after_tp1") or 0.15)
            trail_atr = float(ex_raw.get("chandelier_atr_mult") or 2.6)
            max_hold_bars = int(ex_raw.get("max_hold_bars") or 32)

            ref = float((tk.ask if d == "BUY" else tk.bid) or tk.price)
            sl_dist = abs(float(sig["entry_price"]) - float(sig["sl_price"]))
            if sl_dist <= 0:
                continue
            sgn = 1 if d == "BUY" else -1
            eff_stake = min(stake_usd, max(1.0, round(budget_cap * 0.88 - used_margin, 2)))
            next_bar_open_close_ts = ((int(now_ts) // tf_sec) + 1) * tf_sec

            apex_plan = {
                "name": "APEX_ASYM",
                "tp_r": None,
                "ma_exit": False,
                "tp1_r": tp1_r,
                "part": part,
                "lock_r": lock_r,
                "lock_after_ts": next_bar_open_close_ts,
                "lock_applied": False,
                "trail_atr": trail_atr,
                "trail_from_r": tp1_r,
                "cap_r": tp2_r,
                "timeframe": tf,
                "max_hold_sec": max_hold_bars * tf_sec,
            }
            self._apex_taken.add((sym, known))
            tr = await self.place_order(
                symbol=sym,
                direction=d,
                timeframe=tf,
                stop_loss=round(ref - sgn * sl_dist, spec.decimals),
                tp1=round(ref + sgn * tp1_r * sl_dist, spec.decimals),
                tp2=round(ref + sgn * tp2_r * sl_dist, spec.decimals),
                budget_usd=eff_stake,
                leverage_override=float(min(3, max(2, int(cfg.get("max_leverage") or 3)))),
                mt5_margin_leverage=int(cfg.get("mt5_margin_leverage") or 200),
                strategy_source="AI_TRADER",
                entry_context_override={
                    "engine": APEX_ID,
                    "engine_version": "APEX_TRUTH_V2",
                    "exit_profile": ENGINE_PLAN_PROFILE,
                    "exit_plan": apex_plan,
                    "timeframe": tf,
                    "atr_val": sl_dist / 1.65,
                    "signal_known_ts": known,
                    "confluence_score": float(sig.get("score") or 80.0),
                    "reason_tr": str(sig.get("reason_tr") or "◈ APEX 3 sütun onayı"),
                    "rr_ratio": tp2_r,
                    **risk["record"],
                },
            )
            if tr is None:
                continue
            self._append_trader_log(
                sym,
                "OPEN",
                f"◈ {sym} APEX {'AL' if d == 'BUY' else 'SAT'} açıldı — {sig.get('regime_label_tr')} · "
                f"+{tp1_r:.1f}R (%50) / +{tp2_r:.1f}R hedef",
            )
            ai_open.append(tr)
            open_symbols.add(sym)
            used_margin += float(tr.get("margin_used") or eff_stake)
        return used_margin

    async def _risk_allows(self, cfg: dict[str, Any], sym: str, d: str, asset_class: str, signal_known_ts: Optional[int]) -> bool:
        """Deterministic risk gate (app/simulation/risk_gate.py); logs the reason once per pair and rule."""
        st = self._storage()
        open_t = await st.load_test_workspace_trades(status="OPEN", limit=200)
        closed_t = await st.load_test_workspace_trades(status="CLOSED", limit=500)
        ok, why = risk_gate.check(cfg, symbol=sym, direction=d, asset_class=asset_class, signal_known_ts=signal_known_ts,
                                  open_trades=open_t, closed_trades=closed_t, now_ts=time.time())
        if not ok:
            key = (sym, why[:40])
            if self._risk_logged.get(key, 0.0) < time.time() - 3600:
                self._risk_logged[key] = time.time()
                self._append_trader_log(sym, "SKIP", f"🛡️ {sym} {'AL' if d == 'BUY' else 'SAT'} açılmadı — {why}")
        return ok

    async def risk_status(self) -> dict[str, Any]:
        cfg = await self.get_config()
        st = self._storage()
        open_t = await st.load_test_workspace_trades(status="OPEN", limit=200)
        closed_t = await st.load_test_workspace_trades(status="CLOSED", limit=500)
        return risk_gate.status(cfg, open_t, closed_t, time.time())

    async def _harman_open(
        self,
        cfg: dict[str, Any],
        sym: str,
        sig: dict[str, Any],
        eng: dict[str, Any],
        stake: float,
        risk: dict[str, Any],
        names: dict[str, str],
        fable: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Open one HARMAN paper trade with the triggering engine's plan, at the live price (levels keep the
        signal's stop distance in price, so R stays what the backtest measured)."""
        from app.quant import signal_engines as se

        spec = get_instrument(sym)
        d = str(sig["direction"])
        if not await self._risk_allows(cfg, sym, d, spec.asset_class, int(sig["entry_ts"])):
            return None
        try:
            tk = await live_quote(sym)
        except Exception:
            return None
        if not tk or tk.status != "LIVE" or tk.price <= 0:
            return None
        plan = se.exit_plan(eng)
        sgn = 1 if d == "BUY" else -1
        ref = float((tk.ask if d == "BUY" else tk.bid) or tk.price)
        sl_dist = abs(float(sig["entry_price"]) - float(sig["stop_loss"]))
        if not sl_dist > 0:
            return None
        first_r = plan["tp_r"] if plan["tp_r"] is not None else (plan["tp1_r"] or 1.0)
        final_r = plan["tp_r"] if (plan["tp_r"] is not None and not plan["ma_exit"]) else (plan["cap_r"] or 10.0)
        yes = [names.get(v["engine"], v["engine"]) for v in sig.get("voters", []) if v.get("same_side")]
        reason = f"HARMAN oyu {float(sig['score']):.2f}: tetikleyen {names.get(eng['id'], eng['id'])}" + (f", destek {', '.join(yes)}" if yes else "")
        fable_ctx: dict[str, Any] = {}
        if fable:
            fable_ctx = {
                "fable_mode": fable.get("mode"),
                "fable_source": fable.get("source"),
                "fable_decision": fable.get("decision"),
                "fable_confidence": fable.get("confidence"),
                "fable_size_multiplier": fable.get("size_multiplier"),
                "fable_reason_tr": fable.get("reason_tr"),
            }
        tr = await self.place_order(
            symbol=sym,
            direction=d,
            timeframe=plan["timeframe"],
            stop_loss=round(ref - sgn * sl_dist, spec.decimals),
            tp1=round(ref + sgn * first_r * sl_dist, spec.decimals),
            tp2=round(ref + sgn * final_r * sl_dist, spec.decimals),
            budget_usd=max(1.0, round(stake, 2)),
            leverage_override=float(min(3, max(2, int(cfg.get("max_leverage") or 3)))),
            mt5_margin_leverage=int(cfg.get("mt5_margin_leverage") or 200),
            strategy_source="AI_TRADER",
            entry_context_override={
                "engine": HARMAN_ID,
                "trigger_engine": eng["id"],
                "exit_profile": ENGINE_PLAN_PROFILE,
                "exit_plan": plan,
                "timeframe": plan["timeframe"],
                "atr_val": float(sig.get("atr") or sl_dist / 2.0),
                "signal_known_ts": int(sig["entry_ts"]),
                "blend_score": float(sig["score"]),
                "blend_voters": sig.get("voters", []),
                "reason_tr": reason,
                "rr_ratio": first_r,
                **risk["record"],
                **fable_ctx,
            },
        )
        fable_txt = ""
        if fable and fable.get("source") == "FABLE":
            fable_txt = f" · Fable {fable.get('decision')} ×{fable.get('size_multiplier')}: {fable.get('reason_tr')}"
        self._append_trader_log(sym, "OPEN", f"◆ {sym} {'AL' if d == 'BUY' else 'SAT'} açıldı — {reason} · plan: {E_DESCRIBE(plan)}{fable_txt}")
        return tr

    async def _fable_decide_and_open(
        self,
        cfg: dict[str, Any],
        sym: str,
        sig: dict[str, Any],
        eng: dict[str, Any],
        market: str,
        stake: float,
        risk: dict[str, Any],
        pack: dict[str, Any],
        names: dict[str, str],
        mode: str,
        now_ts: float,
    ) -> None:
        """Ask Fable about one HARMAN candidate, then open it if the mode and the answer say so. Every candidate is
        written to the Fable ledger (outcome filled in later), so 'HARMAN alone' and 'with Fable' can be compared."""
        d = str(sig["direction"])
        try:
            ctx = await self._fable_context(sym, sig, eng, market, risk, pack, names, now_ts)
        except Exception as exc:  # the decision still runs on the candidate alone
            logger.warning("Fable context failed for %s: %s", sym, exc)
            ctx = {"candidate": {"symbol": sym, "direction": d, "blend_score": sig.get("score"), "trigger_engine": eng.get("id")}}
        verdict = await fable_decider.ask_fable(ctx)
        verdict["mode"] = mode
        take = mode == "SHADOW" or verdict["decision"] == "TAKE"
        executed = False
        side = "AL" if d == "BUY" else "SAT"
        if not take:
            self._append_trader_log(sym, "SKIP", f"◆ {sym} HARMAN {side} adayı Fable tarafından alınmadı — {verdict.get('reason_tr')}")
        else:
            open_now = await self._storage().load_test_workspace_trades(status="OPEN", limit=200)
            ai_open = [p for p in open_now if str(p.get("strategy_source") or "") in ("AI_TRADER", "AUTO_PRO", "AUTO_PERSONAL")]
            max_open = min(4, int(cfg.get("max_open_test_positions") or 4))
            if any(str(p.get("symbol")) == sym for p in open_now):
                self._append_trader_log(sym, "SKIP", f"◆ {sym} HARMAN {side}: Fable kararı gelene kadar paritede pozisyon açıldı, atlandı")
            elif len(ai_open) >= max_open:
                self._append_trader_log(sym, "SKIP", f"◆ {sym} HARMAN {side}: pozisyon sınırı dolu ({max_open}), atlandı")
            else:
                size = verdict["size_multiplier"] if (mode == "DECIDE" and verdict.get("source") == "FABLE") else 1.0
                tr = await self._harman_open(cfg, sym, sig, eng, stake * float(size or 1.0), risk, names, fable=verdict)
                executed = tr is not None
        cand = {"symbol": sym, "direction": d, "known": int(sig["entry_ts"]), "trigger_engine": eng.get("id"), "score": sig.get("score")}
        try:
            await asyncio.to_thread(fable_decider.record_sync, cand, verdict, mode, executed)
        except Exception as exc:
            logger.warning("Fable ledger write failed: %s", exc)

    async def _fable_context(
        self,
        sym: str,
        sig: dict[str, Any],
        eng: dict[str, Any],
        market: str,
        risk: dict[str, Any],
        pack: dict[str, Any],
        names: dict[str, str],
        now_ts: float,
    ) -> dict[str, Any]:
        """Everything the deterministic system knows about this candidate, compact and JSON-ready."""
        from app.market.history import load_deep_chart_history
        from app.quant import engine_lab as E
        from app.quant import signal_engines as se

        def iso(ts: Any) -> Optional[str]:
            return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if ts else None

        def r4(v: Any) -> Any:
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return round(f, 4) if f == f else None

        tf = eng["timeframe"]
        if str(eng.get("source", "")).startswith("gold-"):
            bars = await se.gold_proxy_bars(tf, 400, now_ts)
        else:
            loader_tf, rk = se.HISTORY[tf]
            hist = await load_deep_chart_history(sym, timeframe=loader_tf, range_key=rk, include_warmup_bars=260)
            bars = se.prepare_bars(hist.get("_all_with_warmup") or hist.get("candles") or [], tf, now_ts)
        ind: dict[str, Any] = {}
        if len(bars) > E.WARMUP:
            x = E.indicators(bars)
            i = len(bars) - 1
            c = float(x["c"][i])
            ind = {
                "close": r4(c), "rsi14": r4(x["rsi14"][i]), "adx14": r4(x["adx"][i]), "atr14_pct": r4(100 * x["atr"][i] / c),
                "dist_ema50_pct": r4(100 * (c / x["ema50"][i] - 1)), "dist_ema200_pct": r4(100 * (c / x["ema200"][i] - 1)),
                "change_24_bars_pct": r4(100 * (c / x["c"][max(0, i - 24)] - 1)),
            }
        candles = [[iso(b["time"]), r4(b["open"]), r4(b["high"]), r4(b["low"]), r4(b["close"])] for b in bars[-40:]]

        engines_on_pair = []
        for p in pack.get("engines") or []:
            meta = p.get("meta") or {}
            ev = meta.get("evidence") or {}
            done = [s_ for s_ in (p.get("signals") or []) if s_.get("outcome") != "OPEN"][-5:]
            engines_on_pair.append({
                "engine": names.get(p.get("engine"), p.get("engine")),
                "side": meta.get("side"),
                "tested_win_pf": {y: [ev[y]["win"], ev[y]["pf"]] for y in ("y2024", "y2025", "y2026") if isinstance(ev.get(y), dict)},
                "on_this_pair": p.get("stats"),
                "last_results": [[s_["direction"], iso(s_["entry_ts"]), s_.get("net_r")] for s_ in done],
            })
        blend = pack.get("blend") or {}
        recent_blend = [[s_["direction"], iso(s_["entry_ts"]), s_.get("outcome"), s_.get("net_r")] for s_ in (blend.get("signals") or [])[-9:-1]]

        open_now = await self._storage().load_test_workspace_trades(status="OPEN", limit=50)
        closed = await self._storage().load_test_workspace_trades(status="CLOSED", limit=40)
        harman_closed = [t for t in closed if (t.get("entry_context") or {}).get("engine") == HARMAN_ID][:10]
        d = str(sig["direction"])
        plan = se.exit_plan(eng)
        return {
            "now_utc": iso(now_ts),
            "candidate": {
                "symbol": sym, "market": market, "direction": d, "signal_time_utc": iso(sig["entry_ts"]),
                "trigger_engine": names.get(eng["id"], eng["id"]), "trigger_timeframe": tf,
                "entry_ref": r4(sig.get("entry_price")), "stop_distance_pct": r4(100 * abs(float(sig["entry_price"]) - float(sig["stop_loss"])) / float(sig["entry_price"])),
                "exit_plan": E_DESCRIBE(plan), "max_hold_hours": round(plan["max_hold_sec"] / 3600),
                "blend_score": sig.get("score"), "blend_threshold": blend.get("threshold"),
                "votes": [{"engine": names.get(v["engine"], v["engine"]), "same_side": v["same_side"]} for v in sig.get("voters", [])],
            },
            "harman_tested": blend.get("evidence"),
            "harman_on_this_pair": {"stats": blend.get("stats"), "previous_signals": recent_blend},
            "engines_on_this_pair": engines_on_pair,
            "market": {"timeframe": tf, "indicators": ind, "last_40_candles_ohlc": candles},
            "news_and_macro": {"record": risk.get("record"), "warnings_tr": risk.get("reasons_tr")},
            "portfolio": {
                "open_positions": [{"symbol": t.get("symbol"), "direction": t.get("direction"), "engine": (t.get("entry_context") or {}).get("engine")} for t in open_now],
                "recent_harman_results": [{"symbol": t.get("symbol"), "direction": t.get("direction"), "pnl_usd": t.get("realized_pnl"), "close_reason": t.get("close_reason")} for t in harman_closed],
            },
        }

    async def _advance_engine_plan_position(
        self,
        pos: dict[str, Any],
        px: float,
        now_ts: float,
        spec: Any,
        d: str,
        entry: float,
        qty: float,
        qty0: float,
        one_r: float,
        best_px: float,
        atr_val: float,
    ) -> bool:
        """The triggering engine's exit plan (app/quant/engine_lab.EXITS): an optional partial at +tp1_r with the
        stop moved to entry + lock_r, an ATR trail, an exit at the 5-SMA (MA5 plans, checked on each closed bar of
        the engine's timeframe) and a time stop. Stop-loss and the final target (tp2) are handled before this."""
        ctx = pos.get("entry_context") if isinstance(pos.get("entry_context"), dict) else {}
        plan = ctx.get("exit_plan") if isinstance(ctx.get("exit_plan"), dict) else {}
        sym = str(pos["symbol"])
        notional = float(pos.get("notional_size") or 0.0)
        margin = max(0.05, float(pos.get("margin_used") or 0.05))
        lev = max(1.0, float(pos.get("leverage") or 1.0))
        cur_sl = float(pos["stop_loss"])
        mfe = float(pos.get("mfe_r") or 0.0)
        transitioned = False

        is_nova_pos = str(ctx.get("engine") or "").strip().upper() == NOVA_ID
        tp1_r, part = plan.get("tp1_r"), float(plan.get("part") or 0.0)
        if tp1_r is not None and part > 0 and not pos.get("tp1_hit") and mfe >= float(tp1_r):
            close_qty = round(qty0 * part, 6)
            rem_qty = max(1e-6, round(qty - close_qty, 6))
            part_gross = personal_service._compute_pnl(sym, d, close_qty, entry, px)
            part_fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), part, qty=qty0)
            pos["fee_usd"] = round(float(pos.get("fee_usd") or 0.0) + part_fee, 2)
            pos["realized_pnl"] = round(float(pos.get("realized_pnl") or 0.0) + part_gross - part_fee, 2)
            pos["quantity"] = rem_qty
            pos["lot_size"] = rem_qty
            pos["tp1_hit"] = True
            pos["breakeven_armed"] = True
            lock_after = 0.0 if is_nova_pos else float(plan.get("lock_after_ts") or 0.0)
            if lock_after <= 0.0 or now_ts >= lock_after:
                raw_lock_r = float(plan.get("lock_r") or 0.0)
                if is_nova_pos:
                    full_fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), 1.0, qty=qty0)
                    init_risk = max(0.05, float(pos.get("initial_risk_usd") or 1.0))
                    raw_lock_r = max(raw_lock_r, min(float(tp1_r) * 0.65, (full_fee / init_risk) + 0.12))
                raw_lock_px = round(entry + (1 if d == "BUY" else -1) * raw_lock_r * one_r, spec.decimals)
                if d == "BUY":
                    safe_lock = min(raw_lock_px, round(px - spec.pip_size * 2.0, spec.decimals)) if is_nova_pos else raw_lock_px
                    pos["stop_loss"] = max(cur_sl, safe_lock)
                else:
                    safe_lock = max(raw_lock_px, round(px + spec.pip_size * 2.0, spec.decimals)) if is_nova_pos else raw_lock_px
                    pos["stop_loss"] = min(cur_sl, safe_lock)
                cur_sl = float(pos["stop_loss"])
                plan["lock_applied"] = True
            qty = rem_qty
            transitioned = True
            self._append_trader_log(sym, "MANAGE", f"✅ {sym} +{float(tp1_r):.1f}R: %{part * 100:.0f} kâra alındı, stop {cur_sl}")

        if pos.get("tp1_hit") and not plan.get("lock_applied"):
            lock_after = float(plan.get("lock_after_ts") or 0.0)
            if lock_after > 0.0 and now_ts >= lock_after:
                lock = round(entry + (1 if d == "BUY" else -1) * float(plan.get("lock_r") or 0.0) * one_r, spec.decimals)
                next_sl = max(cur_sl, lock) if d == "BUY" else min(cur_sl, lock)
                if next_sl != cur_sl:
                    pos["stop_loss"] = next_sl
                    cur_sl = next_sl
                    transitioned = True
                plan["lock_applied"] = True

        trail = plan.get("trail_atr")
        if is_nova_pos:
            # Protect NOVA winning runners: NEVER pull trailing stop inside entry+0.4R before TP1 is hit,
            # and after TP1 only advance the Chandelier trail once runner extends past trail_from_r (>= TP1 + 0.25R).
            min_trail_r = max(float(plan.get("trail_from_r") or 1.15), float(tp1_r or 0.85) + 0.20)
            allow_trail = bool(trail) and bool(pos.get("tp1_hit")) and mfe >= min_trail_r
        else:
            allow_trail = bool(trail) and (bool(pos.get("tp1_hit")) or mfe >= float(plan.get("trail_from_r") or 1.0))

        if allow_trail:
            dist = max(float(trail) * atr_val, 0.75 * one_r) if is_nova_pos else float(trail) * atr_val
            if d == "BUY":
                cand = round(best_px - dist, spec.decimals)
                if cand > cur_sl + spec.pip_size and cand < px - spec.pip_size:
                    pos["stop_loss"] = cand
                    transitioned = True
            else:
                cand = round(best_px + dist, spec.decimals)
                if cand < cur_sl - spec.pip_size and cand > px + spec.pip_size:
                    pos["stop_loss"] = cand
                    transitioned = True

        reason = None
        hold_sec_now = float(pos.get("hold_seconds") or 0.0)
        tf_plan = str(plan.get("timeframe") or ctx.get("timeframe") or pos.get("timeframe") or "15m").strip().lower()
        tf_sec_map_local = {"1m": 60, "5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}
        eff_max_hold_sec = float(plan.get("max_hold_sec") or 30 * 14400)
        if is_nova_pos and tf_plan in SIM_MAX_HOLD_BARS:
            eff_max_hold_sec = min(
                eff_max_hold_sec,
                float(SIM_MAX_HOLD_BARS[tf_plan] * tf_sec_map_local.get(tf_plan, 900)),
            )

        # V12.6 Causal Stale-Trade De-Risking on fast/intraday NOVA positions (1m, 5m, 10m, 15m):
        # Prevents dead non-trending setups from rotting for hours into full TIME_STOP / -1R bleed.
        if (
            is_nova_pos
            and tf_plan in ("1m", "5m", "10m", "15m")
            and not pos.get("tp1_hit")
            and mfe < 0.40
            and eff_max_hold_sec > 0.0
        ):
            cur_unreal_r = ((px - entry) if d == "BUY" else (entry - px)) / max(one_r, 1e-9)
            hold_frac = hold_sec_now / eff_max_hold_sec
            if hold_frac >= 0.65 and cur_unreal_r >= -0.08:
                reason = ("STALE_SCRATCH_EXIT", f"🛡️ {sym} Yatay Zaman Koruması Çıkışı (başabaş korundu)")
            elif hold_frac >= 0.75 and cur_unreal_r <= -0.35:
                reason = ("STALE_SCRATCH_EXIT", f"🛡️ {sym} Yatay Zaman Koruması Çıkışı (ivme kaybı sınırlandı)")

        if reason is None and hold_sec_now >= eff_max_hold_sec:
            reason = ("TIME_STOP", f"⏱️ {sym} süre doldu")
        elif reason is None and plan.get("ma_exit"):
            reason = await self._ma5_exit_reason(pos, ctx, plan, sym, d, now_ts)
        if reason:
            rem_frac = min(1.0, qty / max(qty0, 1e-9))
            gross = personal_service._compute_pnl(sym, d, qty, entry, px)
            fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), rem_frac, qty=qty0)
            pos["fee_usd"] = round(float(pos.get("fee_usd") or 0.0) + fee, 2)
            pos["realized_pnl"] = round(float(pos.get("realized_pnl") or 0.0) + gross - fee, 2)
            pos["unrealized_pnl"] = 0.0
            pos["exit_price"] = px
            pos["roe_pct"] = round((float(pos["realized_pnl"]) / margin) * 100.0, 2)
            pos["status"] = "CLOSED"
            pos["close_reason"] = reason[0]
            pos["closed_at"] = _now_iso()
            self._append_trader_log(sym, "EXIT", f"{reason[1]}, pozisyon {px} ile kapandı ({float(pos['realized_pnl']):+.2f}$)")
            await self._finalize_closed_test_trade(pos, now_ts=now_ts)
            return True
        return transitioned

    async def _ma5_exit_reason(self, pos: dict[str, Any], ctx: dict[str, Any], plan: dict[str, Any], sym: str, d: str, now_ts: float):  # noqa: ANN201
        """MA5 plans: on each newly closed bar of the engine's timeframe, exit once the close is back across the 5-SMA."""
        from app.market.history import load_deep_chart_history
        from app.quant import signal_engines as se

        tf = str(plan.get("timeframe") or "1d")
        sec = int(se.E.TF_SEC.get(tf, 86400))
        last_closed = (int(now_ts) // sec) * sec - sec
        if int(ctx.get("ma_checked_bar") or 0) >= last_closed or last_closed < int(ctx.get("signal_known_ts") or 0):
            return None
        loader_tf, range_key = se.HISTORY.get(tf, ("1d", "6A"))
        try:
            hist = await load_deep_chart_history(sym, timeframe=loader_tf, range_key=range_key, include_warmup_bars=10)
        except Exception:
            return None
        bars = se.prepare_bars(hist.get("_all_with_warmup") or hist.get("candles") or [], tf, now_ts)
        if len(bars) < 5 or int(bars[-1]["time"]) < last_closed:
            return None  # the history has not caught up with the bar that just closed
        ctx["ma_checked_bar"] = last_closed
        closes = [float(b["close"]) for b in bars[-5:]]
        sma5 = sum(closes) / 5.0
        if (d == "BUY" and closes[-1] > sma5) or (d == "SELL" and closes[-1] < sma5):
            return ("MA5_EXIT", f"〰️ {sym} kapanış 5 SMA'ya döndü")
        return None

    @staticmethod
    def _news_risk_for(sym: str, direction: str, now_ts: float) -> dict[str, Any]:
        """Causal news risk filter for autonomous paper entries; never blocks when news services are unavailable."""
        from app.quant.news_risk import evaluate_news_risk

        calendar = None
        cal_stale = False
        cal_age_sec: Optional[float] = None
        intel = btc_intel = None
        try:
            from app.ai import news_feed

            if news_feed._calendar_cache:
                cal_st = news_feed.calendar_status(now_ts=now_ts)
                cal_stale = bool(cal_st.get("stale"))
                cal_age_sec = cal_st.get("fetched_age_sec")
                calendar = news_feed.get_economic_calendar(now_ts=now_ts) if not cal_stale else None
        except Exception:
            calendar = None
        try:
            from app.news.service import news_intel_service

            intel = news_intel_service.get_cached_pair_intel_sync(sym, now_ts=now_ts)
            btc_intel = (
                news_intel_service.get_cached_pair_intel_sync("BTC/USDT", now_ts=now_ts)
                if sym != "BTC/USDT"
                else None
            )
        except Exception:
            intel = btc_intel = None
        return evaluate_news_risk(
            sym,
            direction,
            calendar=calendar,
            intel=intel,
            btc_intel=btc_intel,
            now_ts=now_ts,
            calendar_stale=cal_stale,
            calendar_age_sec=cal_age_sec,
        )

    async def _advance_supertrend_position(
        self,
        pos: dict[str, Any],
        px: float,
        now_ts: float,
        spec: Any,
        d: str,
        entry: float,
        qty: float,
        qty0: float,
        one_r: float,
        best_px: float,
        atr_val: float,
    ) -> bool:
        """Supertrend 4h exit plan: half off at +TP1_R with the stop moved to entry, the rest trailed 3 x ATR,
        time stop after 30 bars. Stop-loss and the +8R target are handled by the shared checks before this."""
        sym = str(pos["symbol"])
        notional = float(pos.get("notional_size") or 0.0)
        margin = max(0.05, float(pos.get("margin_used") or 0.05))
        lev = max(1.0, float(pos.get("leverage") or 1.0))
        cur_sl = float(pos["stop_loss"])
        transitioned = False

        if (not pos.get("tp1_hit")) and float(pos.get("mfe_r") or 0.0) >= st4h.TP1_R:
            close_qty = round(qty0 * st4h.TP1_PART, 6)
            rem_qty = max(1e-6, round(qty - close_qty, 6))
            part_gross = personal_service._compute_pnl(sym, d, close_qty, entry, px)
            part_fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), st4h.TP1_PART, qty=qty0)
            pos["fee_usd"] = round(float(pos.get("fee_usd") or 0.0) + part_fee, 2)
            pos["realized_pnl"] = round(float(pos.get("realized_pnl") or 0.0) + part_gross - part_fee, 2)
            pos["quantity"] = rem_qty
            pos["lot_size"] = rem_qty
            pos["tp1_hit"] = True
            pos["breakeven_armed"] = True
            be = round(entry, spec.decimals)
            pos["stop_loss"] = max(cur_sl, be) if d == "BUY" else min(cur_sl, be)
            cur_sl = float(pos["stop_loss"])
            qty = rem_qty
            transitioned = True
            self._append_trader_log(
                sym,
                "MANAGE",
                f"✅ {sym} +{st4h.TP1_R:.1f}R: pozisyonun yarısı kâra alındı, stop girişe ({cur_sl}) çekildi",
            )

        if pos.get("tp1_hit") or float(pos.get("mfe_r") or 0.0) >= st4h.TP1_R:
            dist = st4h.TRAIL_ATR * atr_val
            if d == "BUY":
                cand = round(best_px - dist, spec.decimals)
                if cand > cur_sl + spec.pip_size and cand < px - spec.pip_size:
                    pos["stop_loss"] = cand
                    transitioned = True
            else:
                cand = round(best_px + dist, spec.decimals)
                if cand < cur_sl - spec.pip_size and cand > px + spec.pip_size:
                    pos["stop_loss"] = cand
                    transitioned = True

        rem_frac = min(1.0, qty / max(qty0, 1e-9))
        if float(pos.get("hold_seconds") or 0.0) >= st4h.MAX_HOLD_BARS * st4h.BAR_SEC:
            gross = personal_service._compute_pnl(sym, d, qty, entry, px)
            fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), rem_frac, qty=qty0)
            pos["fee_usd"] = round(float(pos.get("fee_usd") or 0.0) + fee, 2)
            pos["realized_pnl"] = round(float(pos.get("realized_pnl") or 0.0) + gross - fee, 2)
            pos["unrealized_pnl"] = 0.0
            pos["exit_price"] = px
            pos["roe_pct"] = round((float(pos["realized_pnl"]) / margin) * 100.0, 2)
            pos["status"] = "CLOSED"
            pos["close_reason"] = "TIME_STOP"
            pos["closed_at"] = _now_iso()
            self._append_trader_log(sym, "EXIT", f"⏱️ {sym} 5 gün doldu, kalan pozisyon {px} ile kapandı ({float(pos['realized_pnl']):+.2f}$)")
            await self._finalize_closed_test_trade(pos, now_ts=now_ts)
            return True

        open_gross = personal_service._compute_pnl(sym, d, qty, entry, px)
        est_rem_fee = _estimate_roundtrip_fee_usd(spec, notional or (margin * lev), rem_frac, qty=qty0)
        pos["unrealized_pnl"] = round(open_gross - est_rem_fee, 2)
        pos["roe_pct"] = round(((float(pos.get("realized_pnl") or 0.0) + float(pos["unrealized_pnl"])) / margin) * 100.0, 2)
        return transitioned

    async def mark_to_market(
        self,
        price_map: dict[str, float] | None = None,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        now = now_ts if now_ts is not None else time.time()
        await self.evaluate_counterfactual_watchers(price_map=price_map, now_ts=now)

        st = self._storage()
        open_trades = await st.load_test_workspace_trades(status="OPEN", limit=80)
        if not open_trades:
            return []

        explicit_prices = price_map is not None
        if price_map is not None:
            prices = price_map
        else:
            prices = {}
            for t in market_feed.latest_ticks():
                if t.status in ("LIVE", "DELAYED") and getattr(t, "market_open", True) and t.price > 0:
                    prices[t.symbol] = t.price
            for t in open_trades:
                sym_ = str(t.get("symbol"))
                if sym_ not in prices:
                    try:
                        q = await live_quote(sym_)
                        if q.price > 0:
                            prices[sym_] = float(q.price)
                    except Exception:
                        pass

        any_transition = False
        for pos in open_trades:
            sym = str(pos["symbol"])
            if not explicit_prices and not is_symbol_market_open(sym):
                # Weekend / closed market: freeze MTM cleanly until Sunday reopen
                continue
            px = prices.get(sym)
            if px is None or px <= 0:
                continue
            changed = await self._advance_test_position_mtm(pos, float(px), now_ts=now)
            if pos.get("status") == "OPEN":
                await st.update_test_workspace_trade(pos)
            if changed:
                any_transition = True

        if any_transition:
            await self._broadcast_positions_delta()
        return [p for p in open_trades if p.get("status") == "OPEN"]

    async def tick_autoloop(self) -> None:
        now_ts = time.time()
        still_open = await self.mark_to_market(now_ts=now_ts)
        cfg = await self.get_config()
        if not cfg.get("autonomous_enabled"):
            return
        from app.execution.paper_broker import paper_broker

        if (await paper_broker.get_guardrails()).kill_switch_active:
            return

        from app.brain.meta_learner import brain_service
        from app.services.auto_stream import auto_stream

        # 1. Human-like smart structural reversal exit on open AI_TRADER positions (>=120s hold & strong >=72 opposing signal)
        for pos in list(still_open):
            if str(pos.get("strategy_source") or "") not in ("AI_TRADER", "AUTO_PRO", "AUTO_PERSONAL"):
                continue
            sym = str(pos["symbol"])
            if not is_symbol_market_open(sym):
                continue
            if float(pos.get("hold_seconds") or 0.0) < 120.0:
                continue
            pctx = pos.get("entry_context") if isinstance(pos.get("entry_context"), dict) else {}
            if str(pctx.get("exit_profile") or "") in (st4h.EXIT_PROFILE, ENGINE_PLAN_PROFILE):
                continue
            opp_sig = auto_stream.active_signals.get((sym, "SCALP")) or auto_stream.active_signals.get((sym, "INTRADAY"))
            if (
                opp_sig
                and opp_sig.status == "QUALIFIED"
                and opp_sig.direction in ("BUY", "SELL")
                and opp_sig.direction != str(pos["direction"]).upper()
                and int(opp_sig.confidence) >= 74
            ):
                await self.close_order(str(pos["id"]), reason="AI_REVERSAL_EXIT")
                self._append_trader_log(
                    sym,
                    "EXIT",
                    f"🔄 {sym} güçlü ters yapı (%{opp_sig.confidence} {opp_sig.direction}) algılandı -> AI Trader erken kapattı",
                )
                still_open = [p for p in still_open if p["id"] != pos["id"]]

        ai_open = [
            p for p in still_open if str(p.get("strategy_source") or "") in ("AI_TRADER", "AUTO_PRO", "AUTO_PERSONAL")
        ]
        max_open = min(4, int(cfg.get("max_open_test_positions") or 4))
        if len(ai_open) >= max_open or len(still_open) >= int(cfg.get("max_open_test_positions") or 4):
            return

        preset_key = str(cfg.get("autonomous_mode_preset") or "ACTIVE").upper()
        min_score, min_rr = AUTONOMOUS_MODE_PRESETS.get(preset_key, (56.0, 1.45))
        stake_usd = max(1.0, float(cfg.get("autonomous_stake_usd") or 20.0))
        scope_mode = str(cfg.get("autonomous_scope") or "ALL_LIVE").upper()

        if scope_mode == "ACTIVE_PAIR":
            candidate_syms = [str(cfg.get("default_symbol") or "BTC/USDT")]
        elif scope_mode == "FOCUS_PAIRS":
            focus = sorted(brain_service.pruner.focus_set)
            candidate_syms = focus if focus else list(INSTRUMENTS.keys())
        else:
            # ALL_LIVE: prioritize Crypto 24/7 + open Focus pairs, strictly excluding closed weekend markets
            candidate_syms = sorted(
                INSTRUMENTS.keys(),
                key=lambda s: (
                    0 if INSTRUMENTS[s].asset_class == "CRYPTO" else 1,
                    0 if brain_service.pruner.is_focus(s) else 1,
                    s,
                ),
            )

        open_symbols = {str(p["symbol"]) for p in still_open}
        used_margin = sum(float(p.get("margin_used") or 0.0) for p in still_open)
        budget_cap = max(1.0, float(cfg.get("order_budget_usd") or cfg.get("starting_balance_usd") or 100.0))
        if used_margin + stake_usd > budget_cap * 0.90 and (budget_cap - used_margin) < 1.0:
            return

        tf_cur = str(cfg.get("default_timeframe") or "5m")

        # Rolling Pair Circuit-Breaker (`3 consecutive losses` or `5-trade PF < 0.85` -> 24h chop cooldown)
        # Computed BEFORE multi-engine dispatch so every active engine benefits equally.
        try:
            closed_recent = await self._storage().load_test_workspace_trades(status="CLOSED", limit=60)
            by_s_r: dict[str, list[float]] = {}
            for ct in closed_recent:
                s_k = str(ct.get("symbol") or "")
                if s_k:
                    r_u = max(0.05, float(ct.get("initial_risk_usd") or 1.0))
                    by_s_r.setdefault(s_k, []).append(float(ct.get("realized_pnl") or 0.0) / r_u)
            for s_k, r_vals in by_s_r.items():
                rec5 = r_vals[:5]
                trip3 = len(rec5) >= 3 and all(x < 0 for x in rec5[:3])
                trip5 = False
                if len(rec5) >= 5:
                    gw5 = sum(x for x in rec5 if x > 0)
                    gl5 = abs(sum(x for x in rec5 if x < 0))
                    pf5 = (gw5 / gl5) if gl5 > 1e-6 else (9.99 if gw5 > 0 else 0.0)
                    if pf5 < 0.85 and (sum(rec5) / 5.0) < -0.15:
                        trip5 = True
                if (trip3 or trip5) and self._pair_chop_cooldown_until.get(s_k, 0.0) <= now_ts:
                    self._pair_chop_cooldown_until[s_k] = now_ts + 86400.0
        except Exception as exc:
            logger.warning("TestWorkspace chop circuit-breaker evaluation warning: %s", exc)

        tokens = engine_tokens(cfg.get("autonomous_engine"))
        non_nfi_order = [e for e in (NOVA_ID, HARMAN_ID, APEX_ID, st4h.ENGINE_ID) if e in tokens]
        if len(non_nfi_order) >= 2:
            shift = self._engine_dispatch_cursor % len(non_nfi_order)
            self._engine_dispatch_cursor = (self._engine_dispatch_cursor + 1) % len(non_nfi_order)
            non_nfi_order = non_nfi_order[shift:] + non_nfi_order[:shift]

        for eng_tok in non_nfi_order:
            if len(ai_open) >= max_open or (budget_cap - used_margin) < 1.0:
                break
            if eng_tok == NOVA_ID:
                used_margin = await self._nova_entries(
                    cfg, candidate_syms, open_symbols, ai_open, max_open, used_margin, budget_cap, stake_usd, now_ts
                )
            elif eng_tok == HARMAN_ID:
                used_margin = await self._harman_entries(
                    cfg, candidate_syms, open_symbols, ai_open, max_open, used_margin, budget_cap, stake_usd, now_ts
                )
            elif eng_tok == APEX_ID:
                used_margin = await self._apex_entries(
                    cfg, candidate_syms, open_symbols, ai_open, max_open, used_margin, budget_cap, stake_usd, now_ts
                )
            elif eng_tok == st4h.ENGINE_ID:
                used_margin = await self._supertrend_entries(
                    cfg, candidate_syms, open_symbols, ai_open, max_open, used_margin, budget_cap, stake_usd, now_ts
                )

        if NFI_ID not in tokens:
            return

        for sym in candidate_syms:
            if len(ai_open) >= max_open:
                break
            if sym in open_symbols:
                continue
            if self._pair_chop_cooldown_until.get(sym, 0.0) > now_ts:
                continue
            if not is_symbol_market_open(sym):
                # NEVER open autonomous positions on frozen weekend markets
                continue
            if brain_service.pruner.is_quarantined(sym) and preset_key != "ACTIVE":
                continue
            try:
                tk = await market_feed.get_latest_tick(sym)
            except Exception:
                continue
            if not tk or tk.status != "LIVE" or not getattr(tk, "market_open", True) or tk.price <= 0:
                continue

            try:
                from app.database import ring_store
                from app.quant.alpha_v9 import EV_MIN_GATE_R, evaluate_quant_v9_entry

                cand = (
                    auto_stream.active_signals.get((sym, "SCALP"))
                    or auto_stream.active_signals.get((sym, "INTRADAY"))
                    or auto_stream.active_signals.get((sym, "SWING"))
                )
                bars_q9 = (
                    ring_store.get_candles(sym, tf_cur)
                    or ring_store.get_candles(sym, "5m")
                    or ring_store.get_candles(sym, "15m")
                    or []
                )
                spec_sym = get_instrument(sym)
                q9_eval = evaluate_quant_v9_entry(
                    spec=spec_sym,
                    live_price=float(tk.price),
                    spread_pips=float(getattr(tk, "spread_pips", 0.5) or 0.5),
                    bars=bars_q9,
                    base_signal=cand,
                    style="SCALP" if tf_cur in ("1m", "5m") else "INTRADAY",
                    base_stake_usd=stake_usd,
                    max_stake_usd=round(stake_usd * 1.40, 2),
                    min_confluence_score=float(min_score),
                    min_ml_win_prob=50.0,
                    min_net_rr=max(1.75, float(min_rr)),
                    min_ev_r=EV_MIN_GATE_R,
                    allow_cold_bars_signal=True,
                )
                if not q9_eval.get("approved"):
                    continue

                chosen_dir = str(q9_eval["direction"]).upper()
                sl_px = float(q9_eval["stop_loss"])
                tp1_px = float(q9_eval["tp1"])
                tp2_px = float(q9_eval["tp2"])
                sig_score = float(q9_eval["confluence_score"])
                sig_rr = float(q9_eval["net_rr"])

                cd_key = (sym, chosen_dir)
                if (now_ts - self._cooldowns.get(cd_key, 0.0)) < AUTONOMOUS_DIRECTION_COOLDOWN_SEC:
                    continue

                qk_stake = float(q9_eval.get("recommended_stake_usd") or stake_usd)
                eff_stake = min(qk_stake, max(1.0, round(budget_cap * 0.88 - used_margin, 2)))
                safe_lev = min(3, max(2, int(cfg.get("max_leverage") or 3)))
                tr = await self.place_order(
                    symbol=sym,
                    direction=chosen_dir,
                    timeframe=tf_cur,
                    stop_loss=sl_px,
                    tp1=tp1_px,
                    tp2=tp2_px,
                    budget_usd=eff_stake,
                    leverage_override=float(safe_lev),
                    mt5_margin_leverage=int(cfg.get("mt5_margin_leverage") or 200),
                    strategy_source="AI_TRADER",
                    entry_context_override={
                        **(q9_eval.get("features") or {}),
                        "confluence_score": round(sig_score, 1),
                        "rr_ratio": round(sig_rr, 2),
                        "quant_regime": q9_eval.get("quant_regime"),
                        "expected_value_r": q9_eval.get("expected_value_r"),
                        "kelly_mult": q9_eval.get("kelly_mult"),
                    },
                )
                self._cooldowns[cd_key] = now_ts
                ai_open.append(tr)
                still_open.append(tr)
                open_symbols.add(sym)
                used_margin += float(tr.get("margin_used") or eff_stake)
            except Exception:
                logger.exception("Test workspace AI_TRADER evaluation failed for %s", sym)


test_workspace_service = TestSimulationWorkspaceService()


async def background_test_workspace_loop() -> None:
    """Isolated 1-second MTM, counterfactual stop check & human-like AI_TRADER loop for `/test`."""
    await asyncio.sleep(3.0)
    while True:
        try:
            await test_workspace_service.tick_autoloop()
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("background_test_workspace_loop cycle error")
        await asyncio.sleep(1.0)
