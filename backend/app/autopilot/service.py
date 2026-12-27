"""
Unified `AIAutopilotController` Powered by Trained Kurumsal Beyin v9.

Capabilities & Guarantees:
1. Strict 3-Workspace Isolation (`PRO`, `PERSONAL`, `TEST`) persisted in `quantum_brain.db`:
   - `TEST` (`/test`): Executes immediately against the `$100` virtual `/test` portfolio,
     bypasses real-money quarantine so it trades live open markets 24/7, and feeds 100% of
     closed trades into Brain v9 Closed-Loop AI Self-Training.
   - `PRO` (`/`) & `PERSONAL` (`/ozel`): Strictly requires a verified connected live broker
     (`CCXT` Binance/Bybit/OKX or `XM_MT5`) and respects real-money `Kill Switch`,
     `MIN_NOTIONAL` safety, and quarantine shields. Returns `status="NEEDS_BROKER"` with a
     1-click `/test` handoff prompt if no live broker is connected.
2. 1-Second Trained-Brain v9 Execution & Lifecycle Loop:
   - Scores open live pairs through `Hurst/ER` Regime Router + 20-Feature `MetaLabelingFilter` +
     `ThompsonBandit` + `CalibrationRuleEngine` + `EV_R >= +0.18R` + `Quarter-Kelly` + `𝕏/Macro Shield`.
   - Manages `+1.40R / TP1` (`30%` Trend / `60%` MR) partial close + `+0.20R` breakeven lock,
     `2.8x ATR` Chandelier runner trail, opposing shockwave exits, and daily circuit breakers.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Literal, Optional
import uuid

import aiosqlite
import pandas as pd
from pydantic import BaseModel, Field

from app.config import settings
from app.core.version import ENGINE_VERSION
from app.database import ring_store
from app.execution.account_autonomy import account_autonomy_service
from app.execution.ccxt_adapter import live_order_guard_status, live_orders_enabled
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.market.schedule import evaluate_market_schedule


def is_symbol_market_open(symbol: str) -> bool:
    return bool(evaluate_market_schedule(symbol).market_open)

logger = logging.getLogger("quantum_edge.autopilot")

AutopilotScope = Literal["PRO", "PERSONAL", "TEST"]

PRESET_THRESHOLDS: dict[str, dict[str, float]] = {
    "CONSERVATIVE": {"min_confluence_score": 72.0, "min_ml_win_prob": 62.0, "min_net_rr": 1.95},
    "BALANCED": {"min_confluence_score": 64.0, "min_ml_win_prob": 55.0, "min_net_rr": 1.75},
    "ACTIVE": {"min_confluence_score": 58.0, "min_ml_win_prob": 52.0, "min_net_rr": 1.75},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_day_key(ts: float | None = None) -> str:
    t = ts if ts is not None else time.time()
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d")


class AIAutopilotConfig(BaseModel):
    """Comprehensive persistent AI Autopilot rules per workspace (`PRO`, `PERSONAL`, `TEST`)."""

    scope: AutopilotScope = "TEST"
    enabled: bool = False
    pause_new_entries: bool = False

    # Intelligence Preset & Custom Brain Overrides
    intelligence_preset: Literal["CONSERVATIVE", "BALANCED", "ACTIVE", "CUSTOM"] = "BALANCED"
    min_confluence_score: float = Field(default=64.0, ge=45.0, le=90.0)
    min_ml_win_prob: float = Field(default=55.0, ge=45.0, le=85.0)
    min_net_rr: float = Field(default=1.75, ge=1.2, le=3.5)
    use_brain_calibration_rules: bool = True
    use_x_news_shield: bool = True

    # Sizing & Risk ($ USD Default, Turkish comma `0,5` safe on frontend)
    sizing_unit: Literal["USD", "LOT", "RISK_PCT"] = "USD"
    stake_usd: float = Field(default=25.0, ge=1.0, le=100_000.0)
    max_stake_usd: float = Field(default=50.0, ge=1.0, le=200_000.0)
    fixed_lot: float = Field(default=0.01, ge=0.01, le=100.0)
    risk_pct: float = Field(default=1.0, ge=0.1, le=25.0)
    ai_dynamic_sizing: bool = True
    leverage: int = Field(default=3, ge=1, le=20)
    ai_auto_leverage: bool = True
    max_concurrent_positions: int = Field(default=3, ge=1, le=10)
    max_per_symbol: int = Field(default=1, ge=1, le=5)
    max_per_cluster: int = Field(default=1, ge=1, le=5)

    # Universe, Styles & Direction
    universe_mode: Literal[
        "BRAIN_FOCUS",
        "ALL_OPEN",
        "CRYPTO_ONLY",
        "FX_METALS_ONLY",
        "CUSTOM_LIST",
    ] = "ALL_OPEN"
    allowed_symbols: list[str] = Field(
        default_factory=lambda: ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD", "NAS100"]
    )
    allowed_styles: list[Literal["SCALP", "INTRADAY", "SWING"]] = Field(
        default_factory=lambda: ["SCALP", "INTRADAY", "SWING"]
    )
    direction_mode: Literal["BOTH", "BUY_ONLY", "SELL_ONLY"] = "BOTH"

    # Autonomous Exit & Daily Circuit Breakers (Quant v10.2 Asymmetric Runner: +1.45R -> 25% TP1 + 0.25R BE, 75% 3.0x ATR Chandelier)
    half_risk_at_055r: bool = False
    breakeven_and_tp1_at_085r: bool = True
    tp1_close_pct: int = Field(default=25, ge=10, le=80)
    chandelier_atr_trail: bool = True
    atr_mult: float = Field(default=3.0, ge=0.8, le=5.0)
    exit_on_opposing_shockwave: bool = True
    daily_max_loss_usd: float = Field(default=15.0, ge=1.0, le=1_000_000.0)
    daily_profit_target_usd: Optional[float] = Field(default=None, ge=1.0, le=1_000_000.0)
    cooldown_after_consecutive_losses: int = Field(default=2, ge=1, le=10)


def normalize_autopilot_config(scope: AutopilotScope, raw: dict[str, Any] | None) -> AIAutopilotConfig:
    data = dict(raw or {})
    data["scope"] = scope
    if scope in ("PRO", "PERSONAL") and "universe_mode" not in data:
        data["universe_mode"] = "BRAIN_FOCUS"
    cfg = AIAutopilotConfig(**data)
    if cfg.intelligence_preset in PRESET_THRESHOLDS:
        p = PRESET_THRESHOLDS[cfg.intelligence_preset]
        cfg.min_confluence_score = p["min_confluence_score"]
        cfg.min_ml_win_prob = p["min_ml_win_prob"]
        cfg.min_net_rr = p["min_net_rr"]
    if cfg.max_stake_usd < cfg.stake_usd:
        cfg.max_stake_usd = round(cfg.stake_usd * 1.5, 2)
    clean_syms = [s.strip().upper() for s in cfg.allowed_symbols if s.strip().upper() in INSTRUMENTS]
    cfg.allowed_symbols = clean_syms or ["XAUUSD", "BTC/USDT", "ETH/USDT"]
    if not cfg.allowed_styles:
        cfg.allowed_styles = ["SCALP", "INTRADAY"]
    return cfg


class AIAutopilotController:
    """Persistent per-workspace Trained-Brain v8 Autopilot Orchestrator."""

    def __init__(self) -> None:
        self._configs: dict[AutopilotScope, AIAutopilotConfig] = {}
        self._decision_feeds: dict[AutopilotScope, list[dict[str, Any]]] = {
            "PRO": [],
            "PERSONAL": [],
            "TEST": [],
        }
        self._cooldown_until_ts: dict[AutopilotScope, float] = {"PRO": 0.0, "PERSONAL": 0.0, "TEST": 0.0}
        self._circuit_breaker_msg: dict[AutopilotScope, str | None] = {
            "PRO": None,
            "PERSONAL": None,
            "TEST": None,
        }
        self._last_entry_ts_by_sym: dict[tuple[AutopilotScope, str], float] = {}
        self._pair_chop_cooldown_until: dict[tuple[AutopilotScope, str], float] = {}
        self._last_skip_log_ts: dict[tuple[AutopilotScope, str], float] = {}
        self._last_scan_ts: dict[AutopilotScope, float] = {"PRO": 0.0, "PERSONAL": 0.0, "TEST": 0.0}
        self._last_scanned_count: dict[AutopilotScope, int] = {"PRO": 0, "PERSONAL": 0, "TEST": 0}
        self._last_quant_telemetry: dict[AutopilotScope, dict[str, Any]] = {
            "PRO": {"quant_regime": "TREND_EXPANSION", "quant_regime_tr": "Trend Kırılım", "hurst_proxy": 0.54, "kaufman_er": 0.36, "meta_prob_pct": 56.0, "ev_r": 0.24, "kelly_mult": 1.0},
            "PERSONAL": {"quant_regime": "TREND_EXPANSION", "quant_regime_tr": "Trend Kırılım", "hurst_proxy": 0.54, "kaufman_er": 0.36, "meta_prob_pct": 56.0, "ev_r": 0.24, "kelly_mult": 1.0},
            "TEST": {"quant_regime": "TREND_EXPANSION", "quant_regime_tr": "Trend Kırılım", "hurst_proxy": 0.54, "kaufman_er": 0.36, "meta_prob_pct": 56.0, "ev_r": 0.24, "kelly_mult": 1.0},
        }
        self._db_initialized_path: Path | None = None
        self._tmp_fallback_path: Path | None = None
        self._lock = asyncio.Lock()

    def _brain_db_path(self) -> Path:
        if self._tmp_fallback_path is not None:
            return self._tmp_fallback_path
        p = Path(settings.brain_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    async def _ensure_table(self) -> None:
        from app.brain.disk_guard import apply_volume_safe_pragmas_async, rescue_data_volume_via_tmp
        from app.core.volume_guard import resolve_tmp_fallback_db_path

        db_path = self._brain_db_path()
        if self._db_initialized_path == db_path and db_path.exists():
            return
        try:
            conn = await aiosqlite.connect(str(db_path), timeout=15.0)
            try:
                await apply_volume_safe_pragmas_async(conn, db_path, is_tmp=bool(self._tmp_fallback_path))
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ai_autopilot_configs (
                        scope TEXT PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                cur = await conn.execute("PRAGMA table_info(ai_autopilot_configs)")
                cols = {str(r[1]) for r in await cur.fetchall()}
                if "updated_at" not in cols:
                    await conn.execute(
                        "ALTER TABLE ai_autopilot_configs ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''"
                    )
                await conn.commit()
                self._db_initialized_path = db_path
            finally:
                await conn.close()
        except Exception as exc:
            logger.warning("[Autopilot] DB table init failed on %s (%s); switching to /tmp fallback", db_path, exc)
            await asyncio.to_thread(rescue_data_volume_via_tmp, db_path.parent, brain_db_path=db_path)
            self._tmp_fallback_path = resolve_tmp_fallback_db_path("qe_autopilot_fallback.db")
            self._db_initialized_path = None
            conn2 = await aiosqlite.connect(str(self._tmp_fallback_path), timeout=15.0)
            try:
                await apply_volume_safe_pragmas_async(conn2, self._tmp_fallback_path, is_tmp=True)
                await conn2.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ai_autopilot_configs (
                        scope TEXT PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                await conn2.commit()
                self._db_initialized_path = self._tmp_fallback_path
            finally:
                await conn2.close()

    async def get_config(self, scope: AutopilotScope) -> AIAutopilotConfig:
        sc: AutopilotScope = scope if scope in ("PRO", "PERSONAL", "TEST") else "TEST"
        if sc in self._configs:
            return self._configs[sc].model_copy(deep=True)
        row = None
        try:
            await self._ensure_table()
            conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
            conn.row_factory = aiosqlite.Row
            try:
                cur = await conn.execute("SELECT payload_json FROM ai_autopilot_configs WHERE scope = ?", (sc,))
                row = await cur.fetchone()
            finally:
                await conn.close()
        except Exception as exc:
            logger.warning("[Autopilot] get_config fallback on %s: %s", sc, exc)
            row = None

        raw_dict: dict[str, Any] | None = None
        if row and row["payload_json"]:
            try:
                raw_dict = json.loads(str(row["payload_json"]))
            except Exception:
                raw_dict = None
        norm = normalize_autopilot_config(sc, raw_dict)
        self._configs[sc] = norm
        if raw_dict is None:
            await self._save_config_db(norm)
        return norm.model_copy(deep=True)

    async def _save_config_db(self, cfg: AIAutopilotConfig) -> None:
        from app.core.volume_guard import (
            apply_lean_wal_pragmas_async,
            enforce_data_volume_cap_sync,
            is_sqlite_disk_full_error,
            resolve_tmp_fallback_db_path,
        )

        await self._ensure_table()
        payload_str = json.dumps(cfg.model_dump(), ensure_ascii=False)
        target_p = self._brain_db_path()
        try:
            conn = await aiosqlite.connect(str(target_p), timeout=15.0)
            try:
                await apply_lean_wal_pragmas_async(conn)
                await conn.execute(
                    """
                    INSERT INTO ai_autopilot_configs (scope, payload_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(scope) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (cfg.scope, payload_str, _now_iso()),
                )
                await conn.commit()
            finally:
                await conn.close()
        except BaseException as exc:
            if not is_sqlite_disk_full_error(exc):
                raise
            await asyncio.to_thread(enforce_data_volume_cap_sync, target_p.parent, brain_db=target_p, force_compact=True)
            fb_p = resolve_tmp_fallback_db_path("qe_autopilot_fallback.db")
            conn2 = await aiosqlite.connect(str(fb_p), timeout=15.0)
            try:
                await apply_lean_wal_pragmas_async(conn2, is_tmp=True)
                await conn2.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ai_autopilot_configs (
                        scope TEXT PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                await conn2.execute(
                    "INSERT OR REPLACE INTO ai_autopilot_configs (scope, payload_json, updated_at) VALUES (?, ?, ?)",
                    (cfg.scope, payload_str, _now_iso()),
                )
                await conn2.commit()
            finally:
                await conn2.close()

    def _append_decision(
        self,
        scope: AutopilotScope,
        kind: Literal["ENTRY", "MANAGE", "EXIT", "SKIP", "CIRCUIT", "SYSTEM"],
        symbol: str,
        message_tr: str,
    ) -> None:
        item = {
            "id": f"apd-{uuid.uuid4().hex[:8]}",
            "ts": _now_iso(),
            "scope": scope,
            "kind": kind,
            "symbol": symbol,
            "message_tr": message_tr,
        }
        feed = self._decision_feeds.setdefault(scope, [])
        # Deduplicate identical back-to-back skip messages
        if feed and feed[0].get("message_tr") == message_tr:
            feed[0]["ts"] = item["ts"]
            return
        feed.insert(0, item)
        del feed[25:]

    async def check_broker_readiness(self, scope: AutopilotScope) -> dict[str, Any]:
        """Checks whether `scope` has an execution target respecting 3-Workspace Isolation."""
        if scope == "TEST":
            return {
                "ready": True,
                "broker_connected": True,
                "broker_label": "🧪 Test & Simülasyon Kasası ($100)",
                "kill_switch_active": False,
            }

        from app.execution.paper_broker import paper_broker

        guardrails = await paper_broker.get_guardrails()
        if guardrails.kill_switch_active:
            return {
                "ready": False,
                "broker_connected": False,
                "broker_label": "🛑 Acil Durdur (Kill Switch) Aktif",
                "kill_switch_active": True,
                "reason_code": "KILL_SWITCH",
            }

        guard = live_order_guard_status()
        env_live = bool(live_orders_enabled() and guard.get("live_orders_enabled"))
        accounts = await account_autonomy_service.list_accounts(scope=scope, ensure_default=False)
        connected_accts = [
            a
            for a in accounts
            if str(a.get("exchange", "")).upper() != "PAPER"
            and (bool(a.get("has_credentials")) or str(a.get("status", "")).upper() == "CONNECTED")
        ]
        if env_live or connected_accts:
            lbl = connected_accts[0].get("label") if connected_accts else str(guardrails.active_broker or "Canlı Borsa")
            return {
                "ready": True,
                "broker_connected": True,
                "broker_label": f"🟢 {lbl}",
                "kill_switch_active": False,
            }

        return {
            "ready": False,
            "broker_connected": False,
            "broker_label": "🔌 Gerçek Borsa Bağlı Değil",
            "kill_switch_active": False,
            "reason_code": "NEEDS_BROKER",
        }

    async def _compute_scope_portfolio_telemetry(self, scope: AutopilotScope, cfg: AIAutopilotConfig) -> dict[str, Any]:
        today_prefix = _utc_day_key()
        open_positions: list[dict[str, Any]] = []
        daily_realized_usd = 0.0
        unrealized_usd = 0.0
        consecutive_losses = 0
        equity_usd = 100.0

        if scope == "TEST":
            from app.simulation.test_workspace import test_workspace_service

            st_data = await test_workspace_service.get_state()
            equity_usd = float(st_data.get("summary", {}).get("equity_usd") or 100.0)
            for op in st_data.get("open_trades", []):
                if str(op.get("id", "")).startswith("sim72-"):
                    continue
                open_positions.append(op)
                unrealized_usd += float(op.get("unrealized_pnl") or 0.0)
            closed_list = [
                c for c in st_data.get("closed_trades", []) if not str(c.get("id", "")).startswith("sim72-")
            ]
            for cl in closed_list:
                c_at = str(cl.get("closed_at") or "")
                pnl = float(cl.get("realized_pnl") or 0.0)
                if c_at.startswith(today_prefix):
                    daily_realized_usd += pnl
            for cl in closed_list:
                pnl = float(cl.get("realized_pnl") or 0.0)
                if pnl < -0.02:
                    consecutive_losses += 1
                elif pnl > 0.02:
                    break
        elif scope == "PERSONAL":
            from app.personal.service import personal_service

            p_state = await personal_service.get_state()
            equity_usd = float(p_state.get("paper_summary", {}).get("equity_usd") or 100.0)
            for op in p_state.get("open_trades", []):
                if str(op.get("execution_mode", "")).upper() == "LIVE":
                    open_positions.append(op)
                    unrealized_usd += float(op.get("unrealized_pnl") or 0.0)
        else:
            from app.execution.paper_broker import paper_broker

            bal = await paper_broker.get_balance()
            equity_usd = float(bal.get("equity") or 0.0)
            open_pos = await paper_broker.list_positions(status="OPEN")
            for op in open_pos:
                if str(op.broker).upper() != "PAPER":
                    open_positions.append(op.model_dump())
                    unrealized_usd += float(op.unrealized_pnl or 0.0)

        return {
            "equity_usd": round(equity_usd, 2),
            "open_ai_count": len(open_positions),
            "open_positions": open_positions,
            "daily_realized_pnl_usd": round(daily_realized_usd, 2),
            "daily_total_pnl_usd": round(daily_realized_usd + unrealized_usd, 2),
            "consecutive_losses": consecutive_losses,
        }

    def _build_brain_summary(self, scope: AutopilotScope = "TEST") -> dict[str, Any]:
        from app.brain.meta_learner import brain_service
        from app.brain.signal_learner import signal_learner

        focus_syms = [
            sym
            for sym, tier in getattr(brain_service, "pair_tiers", {}).items()
            if str(tier).upper() in ("FOCUS", "CHAMPION", "ELITE")
        ]
        if not focus_syms:
            focus_syms = ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT"]
        from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR, format_engine_cycle_label_tr
        from app.quant.alpha_v10 import QUANT_ENGINE_VERSION, get_pool80_universe_telemetry

        uni_tel = get_pool80_universe_telemetry()
        qv9 = self._last_quant_telemetry.get(scope, {})
        gen = max(1, int(getattr(brain_service, "brain_generation", 1) or 1))
        return {
            "version": QUANT_ENGINE_VERSION,
            "engine_version": QUANT_ENGINE_VERSION,
            "brain_version": max(ENGINE_VERSION_MAJOR, int(getattr(brain_service, "brain_version", ENGINE_VERSION_MAJOR) or ENGINE_VERSION_MAJOR)),
            "brain_generation": gen,
            "brain_generation_label": format_engine_cycle_label_tr(gen),
            "v9_bootcamp_completed": bool(getattr(brain_service, "v9_bootcamp_completed", False)),
            "champion_symbols": list(getattr(brain_service, "bootcamp_champion_symbols", [])[:12]),
            "engine_arch": ENGINE_ARCH,
            "regime_filter": "SFP + CVD + Killzone",
            "pool_size": uni_tel["pool_size"],
            "active_pairs_count": uni_tel["active_pairs_count"],
            "total_lessons": int(getattr(brain_service, "total_lessons", 0)),
            "ml_samples": max(
                int(getattr(brain_service, "ml_training_samples_count", 0)),
                int(getattr(brain_service.meta_filter, "trained_samples", 0)),
            ),
            "active_rules_count": len(getattr(signal_learner, "_calibration_rules", {})),
            "focus_symbols": focus_syms[:10],
            "last_lesson_tr": str(getattr(brain_service, "last_learned_lesson_tr", "") or ""),
            "quant_regime": str(qv9.get("quant_regime", "TREND_EXPANSION")),
            "quant_regime_tr": str(qv9.get("quant_regime_tr", "Trend Kırılım")),
            "hurst_proxy": float(qv9.get("hurst_proxy", 0.54)),
            "kaufman_er": float(qv9.get("kaufman_er", 0.36)),
            "meta_prob_pct": float(qv9.get("meta_prob_pct", 56.0)),
            "expected_value_r": float(qv9.get("ev_r", 0.24)),
            "kelly_mult": float(qv9.get("kelly_mult", 1.0)),
        }

    async def get_state(self, scope: AutopilotScope = "TEST") -> dict[str, Any]:
        sc: AutopilotScope = scope if scope in ("PRO", "PERSONAL", "TEST") else "TEST"
        cfg = await self.get_config(sc)
        readiness = await self.check_broker_readiness(sc)
        telemetry = await self._compute_scope_portfolio_telemetry(sc, cfg)
        now = time.time()
        cooldown_rem = max(0, int(self._cooldown_until_ts.get(sc, 0.0) - now))

        status_str = "OFF"
        if cfg.enabled:
            if not readiness["ready"]:
                status_str = "NEEDS_BROKER"
            elif self._circuit_breaker_msg.get(sc):
                status_str = "CIRCUIT_BREAKER"
            elif cooldown_rem > 0:
                status_str = "COOLDOWN"
            elif cfg.pause_new_entries:
                status_str = "PAUSED_ENTRIES"
            else:
                status_str = "ACTIVE"

        ai_sim_analytics: dict[str, Any] | None = None
        try:
            from app.simulation.ai_sim_analytics import build_ai_simulation_analytics
            from app.simulation.test_workspace import test_workspace_service

            if sc == "TEST":
                tw_st = test_workspace_service._storage()
                tw_open = await tw_st.load_test_workspace_trades(status="OPEN", limit=80)
                tw_closed = await tw_st.load_test_workspace_trades(status="CLOSED", limit=120)
                tw_cfg = await test_workspace_service.get_config()
                _, _, ai_sim_analytics = build_ai_simulation_analytics(
                    tw_open,
                    tw_closed,
                    active_timeframes=tw_cfg.get("nova_active_timeframes"),
                    now_ts=now,
                )
            else:
                _, _, ai_sim_analytics = build_ai_simulation_analytics(
                    telemetry.get("open_positions") or [],
                    [],
                    now_ts=now,
                )
        except Exception:
            ai_sim_analytics = None

        return {
            "scope": sc,
            "status": status_str,
            "broker_ready": readiness["ready"],
            "broker_connected": readiness["broker_connected"],
            "broker_label": readiness["broker_label"],
            "kill_switch_active": readiness.get("kill_switch_active", False),
            "config": cfg.model_dump(),
            "runtime": {
                **telemetry,
                "max_concurrent_positions": cfg.max_concurrent_positions,
                "cooldown_remaining_sec": cooldown_rem,
                "circuit_breaker_reason": self._circuit_breaker_msg.get(sc),
                "last_scan_age_sec": (
                    round(max(0.0, now - self._last_scan_ts[sc]), 1) if self._last_scan_ts.get(sc) else None
                ),
                "scanned_open_pairs": self._last_scanned_count.get(sc, 0),
                "quant_v9": self._last_quant_telemetry.get(sc, {}),
            },
            "ai_simulation_analytics": ai_sim_analytics,
            "brain_summary": self._build_brain_summary(sc),
            "decision_feed": list(self._decision_feeds.get(sc, [])),
        }

    async def _broadcast_delta(self, scope: AutopilotScope) -> dict[str, Any]:
        state = await self.get_state(scope)
        try:
            from app.services.engine_loop import ws_hub

            await ws_hub.broadcast("autopilot_delta", state)
        except Exception:
            pass
        return state

    async def update_config(self, scope: AutopilotScope, patch: dict[str, Any]) -> dict[str, Any]:
        sc: AutopilotScope = scope if scope in ("PRO", "PERSONAL", "TEST") else "TEST"
        cur = await self.get_config(sc)
        merged = {**cur.model_dump(), **patch, "scope": sc}
        norm = normalize_autopilot_config(sc, merged)

        # Enforce real-broker safety gate if `enabled=True` was sent via config update on PRO/PERSONAL
        if norm.enabled and sc in ("PRO", "PERSONAL"):
            readiness = await self.check_broker_readiness(sc)
            if not readiness["ready"]:
                norm.enabled = False
                self._configs[sc] = norm
                await self._save_config_db(norm)
                st = await self._broadcast_delta(sc)
                return {
                    **st,
                    "status": "NEEDS_BROKER",
                    "prompt_tr": (
                        "⚡ Gerçek para AI Otopilotu için bağlı bir canlı borsa (Binance/Bybit/OKX veya XM MT5) "
                        "gereklidir. Gerçek borsanızı bağlayabilir veya sıfır riskli 🧪 Test Otopilotunu başlatabilirsiniz."
                    ),
                }

        # Sync `/test` workspace stake & autonomy flags when TEST autopilot config updates
        if sc == "TEST":
            try:
                from app.simulation.test_workspace import test_workspace_service

                await test_workspace_service.update_config(
                    {
                        "autonomous_stake_usd": norm.stake_usd,
                        "order_budget_usd": norm.stake_usd,
                        "max_leverage": norm.leverage,
                        "max_open_test_positions": norm.max_concurrent_positions,
                    }
                )
            except Exception:
                pass

        if not norm.pause_new_entries:
            self._circuit_breaker_msg[sc] = None

        self._configs[sc] = norm
        await self._save_config_db(norm)
        self._append_decision(
            sc,
            "SYSTEM",
            "ALL",
            f"⚙️ AI Otopilot kuralları güncellendi ({norm.intelligence_preset} · ${norm.stake_usd:.0f} · {norm.leverage}x)",
        )
        return await self._broadcast_delta(sc)

    async def toggle(
        self,
        scope: AutopilotScope,
        enabled: bool,
        pause_new_entries: Optional[bool] = None,
    ) -> dict[str, Any]:
        sc: AutopilotScope = scope if scope in ("PRO", "PERSONAL", "TEST") else "TEST"
        cur = await self.get_config(sc)

        if enabled and sc in ("PRO", "PERSONAL"):
            readiness = await self.check_broker_readiness(sc)
            if not readiness["ready"]:
                cur.enabled = False
                self._configs[sc] = cur
                await self._save_config_db(cur)
                self._append_decision(
                    sc,
                    "SYSTEM",
                    "ALL",
                    "🔌 Başlatma durduruldu — Gerçek borsa bağlı değil (Test Otopilotu önerildi)",
                )
                st = await self._broadcast_delta(sc)
                return {
                    **st,
                    "status": "NEEDS_BROKER",
                    "prompt_tr": (
                        "🔌 Bu çalışma alanı gerçek borsa emirleri içindir ve henüz canlı borsa API'niz bağlı değil. "
                        "Gerçek borsa bağlayabilir veya tek tıkla 🧪 Test & Simülasyon ($100) AI Otopilotunu başlatabilirsiniz."
                    ),
                }

        cur.enabled = bool(enabled)
        if pause_new_entries is not None:
            cur.pause_new_entries = bool(pause_new_entries)
        elif enabled:
            cur.pause_new_entries = False
            self._circuit_breaker_msg[sc] = None
            self._cooldown_until_ts[sc] = 0.0

        self._configs[sc] = cur
        await self._save_config_db(cur)

        if sc == "TEST":
            try:
                from app.simulation.test_workspace import test_workspace_service

                # Avoid duplicate entries from legacy test_workspace autoloop while Master AI Autopilot is driving
                await test_workspace_service.update_config(
                    {
                        "autonomous_enabled": False if enabled else False,
                        "autonomous_stake_usd": cur.stake_usd,
                        "max_leverage": cur.leverage,
                        "max_open_test_positions": cur.max_concurrent_positions,
                    }
                )
            except Exception:
                pass

        self._append_decision(
            sc,
            "SYSTEM",
            "ALL",
            (
                f"🟢 🤖 AI Otopilot AKTİF ({sc}) — Kurumsal Beyin {ENGINE_VERSION} (Meta-Label + EV ≥ +0.18R) 1sn canlı taramaya başladı"
                if cur.enabled
                else f"⏸️ 🤖 AI Otopilot DURDURULDU ({sc})"
            ),
        )
        if cur.enabled:
            # Run an immediate non-blocking evaluation pass so user sees instant telemetry
            await self.run_cycle_for_scope(sc)
        return await self._broadcast_delta(sc)

    async def panic_close(self, scope: AutopilotScope, disable_autopilot: bool = True) -> dict[str, Any]:
        sc: AutopilotScope = scope if scope in ("PRO", "PERSONAL", "TEST") else "TEST"
        closed_count = 0

        if sc == "TEST":
            from app.simulation.test_workspace import test_workspace_service

            closed_count = await test_workspace_service.close_all_orders()

        cfg = await self.get_config(sc)
        if disable_autopilot:
            cfg.enabled = False
        cfg.pause_new_entries = True
        self._configs[sc] = cfg
        await self._save_config_db(cfg)

        self._append_decision(
            sc,
            "EXIT",
            "ALL",
            f"🛑 ACİL KAPAT (Panic Close): {closed_count} açık pozisyon piyasa fiyatından kapatıldı ve yeni girişler durduruldu.",
        )
        st = await self._broadcast_delta(sc)
        return {**st, "closed_count": closed_count}

    def _resolve_allowed_universe(self, cfg: AIAutopilotConfig) -> list[str]:
        from app.brain.meta_learner import brain_service

        all_syms = list(INSTRUMENTS.keys())
        if cfg.universe_mode == "CRYPTO_ONLY":
            return [s for s in all_syms if INSTRUMENTS[s].asset_class == "CRYPTO"]
        if cfg.universe_mode == "FX_METALS_ONLY":
            return [s for s in all_syms if INSTRUMENTS[s].asset_class in ("COMMODITIES", "FOREX")]
        if cfg.universe_mode == "CUSTOM_LIST":
            valid = [s for s in cfg.allowed_symbols if s in INSTRUMENTS]
            return valid or all_syms
        if cfg.universe_mode == "BRAIN_FOCUS":
            champ_syms = [
                s for s in getattr(brain_service, "bootcamp_champion_symbols", []) if s in INSTRUMENTS
            ]
            shadow_set = set(getattr(brain_service, "bootcamp_shadow_watch", []))
            focus = [
                s
                for s, tier in getattr(brain_service, "pair_tiers", {}).items()
                if s in INSTRUMENTS
                and s not in shadow_set
                and str(tier).upper() in ("FOCUS", "CHAMPION", "ELITE", "ACTIVE")
            ]
            merged = list(dict.fromkeys([*champ_syms, *focus]))
            return merged or ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD", "NAS100"]
        shadow_watch = set(getattr(brain_service, "bootcamp_shadow_watch", []))
        if shadow_watch:
            filtered = [s for s in all_syms if s not in shadow_watch]
            if filtered:
                return filtered
        return all_syms

    async def _manage_open_test_positions(self, cfg: AIAutopilotConfig, now_ts: float) -> None:
        """Applies custom AI Autopilot exit & shockwave shields on open `/test` positions."""
        from app.news import news_intel_service
        from app.simulation.test_workspace import test_workspace_service

        open_list = await test_workspace_service.mark_to_market(now_ts=now_ts)
        if not open_list or not cfg.exit_on_opposing_shockwave:
            return

        for pos in list(open_list):
            sym = str(pos.get("symbol", ""))
            d = str(pos.get("direction", "BUY")).upper()
            try:
                intel = news_intel_service.get_cached_pair_intel_sync(sym)
            except Exception:
                intel = None
            if not isinstance(intel, dict):
                continue
            sent = float(intel.get("sentiment_score", 0.0) or 0.0)
            shock = bool(intel.get("shockwave_active") or abs(sent) >= 0.72)
            opposing = (d == "BUY" and sent <= -0.65) or (d == "SELL" and sent >= 0.65)
            if shock and opposing:
                closed = await test_workspace_service.close_order(str(pos["id"]))
                if closed:
                    pnl_v = float(closed.get("realized_pnl") or 0.0)
                    self._append_decision(
                        "TEST",
                        "EXIT",
                        sym,
                        f"🚨 {sym} ters yönlü 𝕏/Makro şok dalgası ({sent:+.2f}) — AI Otopilot koruma çıkışı ({pnl_v:+.2f}$)",
                    )

    def _evaluate_candidate_for_symbol(
        self,
        scope: AutopilotScope,
        sym: str,
        tick: Any,
        cfg: AIAutopilotConfig,
        now_ts: float,
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """
        Scores `sym` through the shared Institutional Quant v9 pipeline (`evaluate_quant_v9_entry`:
        Hurst/ER Regime Router + 20-Feature Meta-Labeling + CalibrationRuleEngine + X/News Shield + EV >= +0.18R + Quarter-Kelly).
        Returns `(candidate_dict, skip_reason_tr)`.
        """
        from app.brain.meta_learner import brain_service
        from app.quant.alpha_v10 import EV_MIN_GATE_R, evaluate_quant_v10_entry
        from app.services.auto_stream import auto_stream

        spec = get_instrument(sym)

        # Real-money scopes strictly respect Brain quarantine; TEST bypasses quarantine for 24/7 AI training!
        if scope in ("PRO", "PERSONAL") and sym in getattr(brain_service, "quarantined_symbols", set()):
            return None, f"🛡️ {sym} pas geçildi — Gerçek hesap karantina koruması aktif"

        px = float(getattr(tick, "price", 0.0) or 0.0)
        if px <= 0:
            return None, None

        best_sig = None
        best_style = "INTRADAY"
        for st_name in cfg.allowed_styles:
            cand_sig = auto_stream.active_signals.get((sym, st_name))
            if cand_sig is not None and cand_sig.direction in ("BUY", "SELL"):
                if best_sig is None or float(cand_sig.confidence) > float(best_sig.confidence):
                    best_sig = cand_sig
                    best_style = st_name

        bars = ring_store.get_candles(sym, "5m") or ring_store.get_candles(sym, "15m") or []
        if len(bars) < 28:
            from app.brain.candle_vault import candle_vault

            bars = candle_vault.get_bars_sync(sym, "5m", 180) or candle_vault.get_bars_sync(sym, "15m", 180) or bars
        q9_eval = evaluate_quant_v10_entry(
            spec=spec,
            live_price=px,
            spread_pips=float(getattr(tick, "spread_pips", 0.6) or 0.6),
            bars=bars,
            base_signal=best_sig,
            style=best_style,
            base_stake_usd=float(cfg.stake_usd),
            max_stake_usd=float(cfg.max_stake_usd),
            min_confluence_score=float(cfg.min_confluence_score),
            min_ml_win_prob=float(cfg.min_ml_win_prob),
            min_net_rr=max(1.75, float(cfg.min_net_rr)),
            min_ev_r=EV_MIN_GATE_R,
            use_calibration_rules=bool(cfg.use_brain_calibration_rules),
            use_news_shield=bool(cfg.use_x_news_shield),
            allow_cold_bars_signal=True,
        )

        self._last_quant_telemetry[scope] = {
            "quant_regime": str(q9_eval.get("quant_regime", "TREND_EXPANSION")),
            "quant_regime_tr": str(q9_eval.get("quant_regime_tr", "Trend Kırılım")),
            "hurst_proxy": float(q9_eval.get("hurst_proxy", 0.54)),
            "kaufman_er": float(q9_eval.get("kaufman_er", 0.35)),
            "meta_prob_pct": float(q9_eval.get("ml_prob_pct", 55.0)),
            "ev_r": float(q9_eval.get("expected_value_r", 0.0)),
            "kelly_mult": float(q9_eval.get("kelly_mult", 0.0)),
        }

        if not q9_eval.get("approved"):
            return None, q9_eval.get("skip_reason_tr")

        direction = str(q9_eval["direction"]).upper()
        if cfg.direction_mode == "BUY_ONLY" and direction != "BUY":
            return None, None
        if cfg.direction_mode == "SELL_ONLY" and direction != "SELL":
            return None, None

        stake_final = (
            float(q9_eval["recommended_stake_usd"])
            if (cfg.ai_dynamic_sizing and cfg.sizing_unit == "USD")
            else float(cfg.stake_usd)
        )
        atr_val = float(q9_eval.get("atr_val") or (px * 0.003))
        lev_final = int(cfg.leverage)
        if cfg.ai_auto_leverage:
            atr_pct = (atr_val / max(px, 1e-9)) * 100.0
            if atr_pct >= 1.2:
                lev_final = 1
            elif atr_pct >= 0.65:
                lev_final = min(cfg.leverage, 2)
            elif atr_pct >= 0.30:
                lev_final = min(cfg.leverage, 3)
            else:
                lev_final = min(cfg.leverage, 5)
            lev_final = max(1, lev_final)

        return (
            {
                "symbol": sym,
                "style": best_style,
                "direction": direction,
                "entry_price": float(q9_eval["entry_price"]),
                "stop_loss": float(q9_eval["stop_loss"]),
                "tp1": float(q9_eval["tp1"]),
                "tp2": float(q9_eval["tp2"]),
                "net_rr": float(q9_eval["net_rr"]),
                "confluence_score": float(q9_eval["confluence_score"]),
                "ml_prob_pct": float(q9_eval["ml_prob_pct"]),
                "expected_value_r": float(q9_eval["expected_value_r"]),
                "kelly_mult": float(q9_eval["kelly_mult"]),
                "quant_regime": str(q9_eval["quant_regime"]),
                "quant_regime_tr": str(q9_eval["quant_regime_tr"]),
                "hurst_proxy": float(q9_eval["hurst_proxy"]),
                "kaufman_er": float(q9_eval["kaufman_er"]),
                "stake_usd": round(stake_final, 2),
                "leverage": lev_final,
                "edge_rank": float(q9_eval["edge_rank"]),
            },
            None,
        )

    async def run_cycle_for_scope(self, scope: AutopilotScope, now_ts: float | None = None) -> dict[str, Any]:
        """Runs a single 1-second evaluation + trade lifecycle cycle for `scope`."""
        now = now_ts if now_ts is not None else time.time()
        cfg = await self.get_config(scope)
        if not cfg.enabled:
            return {"executed": 0, "status": "OFF"}

        readiness = await self.check_broker_readiness(scope)
        if not readiness["ready"]:
            return {"executed": 0, "status": "NEEDS_BROKER"}

        if scope == "TEST":
            await self._manage_open_test_positions(cfg, now_ts=now)

        telemetry = await self._compute_scope_portfolio_telemetry(scope, cfg)

        # 1. Check Daily Max Loss & Profit Target Circuit Breakers
        daily_pnl = float(telemetry["daily_realized_pnl_usd"])
        if daily_pnl <= -abs(cfg.daily_max_loss_usd):
            msg = f"🛑 Günlük zarar kesici devreye girdi ({daily_pnl:+.2f}$ <= -${cfg.daily_max_loss_usd:.2f})"
            if self._circuit_breaker_msg.get(scope) != msg:
                self._circuit_breaker_msg[scope] = msg
                self._append_decision(scope, "CIRCUIT", "ALL", msg)
                await self._broadcast_delta(scope)
            return {"executed": 0, "status": "CIRCUIT_BREAKER"}

        if cfg.daily_profit_target_usd is not None and daily_pnl >= float(cfg.daily_profit_target_usd):
            msg = f"🎯 Günlük kâr hedefi kilitlendi (+${daily_pnl:.2f} >= +${cfg.daily_profit_target_usd:.2f})"
            if self._circuit_breaker_msg.get(scope) != msg:
                self._circuit_breaker_msg[scope] = msg
                self._append_decision(scope, "CIRCUIT", "ALL", msg)
                await self._broadcast_delta(scope)
            return {"executed": 0, "status": "PROFIT_LOCKED"}

        self._circuit_breaker_msg[scope] = None

        # 2. Check Consecutive Losses Cooldown
        if int(telemetry["consecutive_losses"]) >= cfg.cooldown_after_consecutive_losses:
            if self._cooldown_until_ts.get(scope, 0.0) <= now:
                # Arm a 30-minute cooldown once per streak unless already cooled
                last_armed = self._last_skip_log_ts.get((scope, "__STREAK__"), 0.0)
                if now - last_armed > 1800.0:
                    self._cooldown_until_ts[scope] = now + 1800.0
                    self._last_skip_log_ts[(scope, "__STREAK__")] = now
                    self._append_decision(
                        scope,
                        "CIRCUIT",
                        "ALL",
                        f"🧊 Art arda {telemetry['consecutive_losses']} zarar sonrası 30dk soğuma molası başlatıldı",
                    )
                    await self._broadcast_delta(scope)
                    return {"executed": 0, "status": "COOLDOWN"}

        if self._cooldown_until_ts.get(scope, 0.0) > now or cfg.pause_new_entries:
            return {"executed": 0, "status": "PAUSED_ENTRIES"}

        # The autopilot's entries come from the NFI pipeline. On the test account one setting decides which
        # engines may open trades: with the test trader on Supertrend 4h only, the autopilot opens nothing new
        # there (its open positions are still managed above).
        if scope == "TEST":
            try:
                from app.simulation.test_workspace import test_workspace_service

                t_cfg = await test_workspace_service.get_config()
                from app.simulation.test_workspace import NFI_ID, engine_tokens

                if NFI_ID not in engine_tokens(t_cfg.get("autonomous_engine")):
                    return {"executed": 0, "status": "NFI_ENGINE_OFF"}
            except Exception:
                pass

        from app.quant.alpha_v10 import get_correlation_cluster

        open_positions = telemetry["open_positions"]
        open_count = len(open_positions)
        eff_max_open = min(3, max(1, int(cfg.max_concurrent_positions)))
        if open_count >= eff_max_open:
            return {"executed": 0, "status": "MAX_POSITIONS_FULL"}

        open_by_sym: dict[str, int] = {}
        open_by_cluster: dict[str, int] = {}
        for op in open_positions:
            s_k = str(op.get("symbol", ""))
            open_by_sym[s_k] = open_by_sym.get(s_k, 0) + 1
            cl_k = get_correlation_cluster(s_k)
            open_by_cluster[cl_k] = open_by_cluster.get(cl_k, 0) + 1

        ticks_by_sym = {t.symbol: t for t in market_feed.latest_ticks()}
        universe = self._resolve_allowed_universe(cfg)

        candidates: list[dict[str, Any]] = []
        open_market_count = 0

        # Fast 16-Hour (`64` 15m bars) Pair Chop Breaker (`2 consecutive losses` or rolling 3-trade `net_r <= -1.40R`)
        if scope == "TEST":
            try:
                from app.simulation.test_workspace import test_workspace_service

                st_closed = (await test_workspace_service.get_state()).get("closed_trades", [])
                by_s: dict[str, list[float]] = {}
                for ct in st_closed:
                    s_c = str(ct.get("symbol", ""))
                    if not s_c:
                        continue
                    r_u = max(0.05, float(ct.get("initial_risk_usd") or 1.0))
                    by_s.setdefault(s_c, []).append(float(ct.get("realized_pnl") or 0.0) / r_u)
                for s_c, r_list in by_s.items():
                    recent = r_list[:3]  # closed_trades is newest-first
                    streak2 = len(recent) >= 2 and all(x < 0 for x in recent[:2])
                    bleed3 = len(recent) >= 3 and sum(recent[:3]) <= -1.40
                    if (streak2 or bleed3) and self._pair_chop_cooldown_until.get((scope, s_c), 0.0) <= now:
                        self._pair_chop_cooldown_until[(scope, s_c)] = now + 57600.0
            except Exception:
                pass

        for sym in universe:
            if open_by_sym.get(sym, 0) >= cfg.max_per_symbol:
                continue
            if open_by_cluster.get(get_correlation_cluster(sym), 0) >= cfg.max_per_cluster:
                continue
            if self._pair_chop_cooldown_until.get((scope, sym), 0.0) > now:
                continue
            if now - self._last_entry_ts_by_sym.get((scope, sym), 0.0) < 1800.0:
                continue

            tk = ticks_by_sym.get(sym)
            m_open = bool(getattr(tk, "market_open", True)) and is_symbol_market_open(sym)
            if not m_open or (tk is not None and getattr(tk, "status", "LIVE") == "MARKET_CLOSED"):
                if now - self._last_skip_log_ts.get((scope, f"closed:{sym}"), 0.0) > 600.0:
                    self._last_skip_log_ts[(scope, f"closed:{sym}")] = now
                    self._append_decision(scope, "SKIP", sym, f"⏳ {sym} pas geçildi — Hafta sonu / seans dışı piyasa kapalı")
                continue

            if tk is None or getattr(tk, "status", "") not in ("LIVE", "DELAYED"):
                continue
            if scope in ("PRO", "PERSONAL") and getattr(tk, "status", "") != "LIVE":
                continue

            open_market_count += 1
            cand, skip_msg = self._evaluate_candidate_for_symbol(scope, sym, tk, cfg, now)
            if cand is not None:
                candidates.append(cand)
            elif skip_msg and (now - self._last_skip_log_ts.get((scope, sym), 0.0) > 120.0):
                self._last_skip_log_ts[(scope, sym)] = now
                self._append_decision(scope, "SKIP", sym, skip_msg)

        self._last_scan_ts[scope] = now
        self._last_scanned_count[scope] = open_market_count

        if not candidates:
            return {"executed": 0, "status": "SCANNING", "scanned_open_pairs": open_market_count}

        candidates.sort(key=lambda c: float(c["edge_rank"]), reverse=True)
        slots_avail = max(0, cfg.max_concurrent_positions - open_count)
        executed = 0

        for winner in candidates[: min(1, slots_avail)]:
            sym = str(winner["symbol"])
            try:
                if scope == "TEST":
                    from app.simulation.test_workspace import test_workspace_service

                    await test_workspace_service.place_order(
                        symbol=sym,
                        direction=str(winner["direction"]),
                        timeframe="5m" if winner["style"] == "SCALP" else "15m",
                        stop_loss=float(winner["stop_loss"]),
                        tp1=float(winner["tp1"]),
                        tp2=float(winner["tp2"]),
                        entry_price_override=float(winner["entry_price"]),
                        lot_size=cfg.fixed_lot if cfg.sizing_unit == "LOT" else None,
                        budget_usd=float(winner["stake_usd"]) if cfg.sizing_unit == "USD" else None,
                        risk_pct_override=cfg.risk_pct if cfg.sizing_unit == "RISK_PCT" else None,
                        leverage_override=int(winner["leverage"]),
                        strategy_source="AI_TRADER",
                    )
                    self._last_entry_ts_by_sym[(scope, sym)] = now
                    executed += 1
                    self._append_decision(
                        scope,
                        "ENTRY",
                        sym,
                        (
                            f"⚡ {sym} AI {winner['direction']} (${winner['stake_usd']:.0f} · {winner['leverage']}x · QK {winner.get('kelly_mult', 1.0):.2f}x) açıldı — "
                            f"{winner.get('quant_regime_tr', 'Trend Kırılım')} (H:{winner.get('hurst_proxy', 0.54):.2f}) · Meta %{winner['ml_prob_pct']:.0f} · EV +{winner.get('expected_value_r', 0.22):.2f}R"
                        ),
                    )
                else:
                    # Connected real broker execution via AccountAutonomyService / Personal broker path
                    if scope == "PERSONAL":
                        from app.personal.service import personal_service

                        await personal_service.place_manual_order(
                            symbol=sym,
                            direction=str(winner["direction"]),
                            lot_size=cfg.fixed_lot if cfg.sizing_unit == "LOT" else None,
                            budget_usd=float(winner["stake_usd"]),
                            risk_pct=cfg.risk_pct,
                            leverage=int(winner["leverage"]),
                            stop_loss=float(winner["stop_loss"]),
                            tp1=float(winner["tp1"]),
                            tp2=float(winner["tp2"]),
                        )
                        self._last_entry_ts_by_sym[(scope, sym)] = now
                        executed += 1
                        self._append_decision(
                            scope,
                            "ENTRY",
                            sym,
                            f"⚡ [CANLI BORSA] {sym} AI {winner['direction']} (${winner['stake_usd']:.0f}) iletildi — ML %{winner['ml_prob_pct']:.0f}",
                        )
            except Exception as exc:
                self._append_decision(scope, "SKIP", sym, f"⚠️ {sym} emir iletim uyarısı: {exc}")

        if executed > 0:
            await self._broadcast_delta(scope)

        return {"executed": executed, "status": "ACTIVE", "scanned_open_pairs": open_market_count}

    async def tick_all_scopes(self) -> None:
        async with self._lock:
            now = time.time()
            for sc in ("TEST", "PRO", "PERSONAL"):
                cfg = await self.get_config(sc)
                if cfg.enabled:
                    try:
                        await self.run_cycle_for_scope(sc, now_ts=now)
                    except Exception as exc:
                        logger.debug("Autopilot cycle warning (%s): %s", sc, exc)


autopilot_controller = AIAutopilotController()
autopilot_service = autopilot_controller


async def background_autopilot_loop() -> None:
    """1-Second Trained-Brain v9 Autonomous Execution & Trade Lifecycle Loop."""
    await asyncio.sleep(1.5)
    while True:
        try:
            await autopilot_controller.tick_all_scopes()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("background_autopilot_loop error: %s", exc)
        await asyncio.sleep(1.0)
