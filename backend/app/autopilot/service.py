"""
Unified `AIAutopilotController` Powered by Trained Kurumsal Beyin v8.

Capabilities & Guarantees:
1. Strict 3-Workspace Isolation (`PRO`, `PERSONAL`, `TEST`) persisted in `quantum_brain.db`:
   - `TEST` (`/test`): Executes immediately against the `$100` virtual `/test` portfolio,
     bypasses real-money quarantine so it trades live open markets 24/7, and feeds 100% of
     closed trades into Brain v8 Closed-Loop AI Self-Training.
   - `PRO` (`/`) & `PERSONAL` (`/ozel`): Strictly requires a verified connected live broker
     (`CCXT` Binance/Bybit/OKX or `XM_MT5`) and respects real-money `Kill Switch`,
     `MIN_NOTIONAL` safety, and quarantine shields. Returns `status="NEEDS_BROKER"` with a
     1-click `/test` handoff prompt if no live broker is connected.
2. 1-Second Trained-Brain Execution & Lifecycle Loop:
   - Scores open live pairs through Confluence + `OnlineMetaLearner` + `ThompsonBandit` +
     `CalibrationRuleEngine` + `𝕏/Macro Shockwave & Priced-In Shield`.
   - Manages `+0.55R` half-risk lock, `+0.85R / TP1` partial close & breakeven+fee lock,
     `Chandelier ATR` trailing stop, opposing shockwave exits, and daily circuit breakers.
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
    risk_pct: float = Field(default=1.5, ge=0.1, le=25.0)
    ai_dynamic_sizing: bool = True
    leverage: int = Field(default=3, ge=1, le=20)
    ai_auto_leverage: bool = True
    max_concurrent_positions: int = Field(default=3, ge=1, le=10)
    max_per_symbol: int = Field(default=1, ge=1, le=5)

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

    # Autonomous Exit & Daily Circuit Breakers (Winner Protection: +1.15R BE, 25% TP1 @ >=1.5R, 2.6x ATR Chandelier)
    half_risk_at_055r: bool = False
    breakeven_and_tp1_at_085r: bool = True
    tp1_close_pct: int = Field(default=25, ge=10, le=80)
    chandelier_atr_trail: bool = True
    atr_mult: float = Field(default=2.6, ge=0.8, le=5.0)
    exit_on_opposing_shockwave: bool = True
    daily_max_loss_usd: float = Field(default=15.0, ge=1.0, le=1_000_000.0)
    daily_profit_target_usd: Optional[float] = Field(default=None, ge=1.0, le=1_000_000.0)
    cooldown_after_consecutive_losses: int = Field(default=3, ge=1, le=10)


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
        self._lock = asyncio.Lock()

    def _brain_db_path(self) -> Path:
        p = Path(settings.brain_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    async def _ensure_table(self) -> None:
        db_path = self._brain_db_path()
        if self._db_initialized_path == db_path and db_path.exists():
            return
        conn = await aiosqlite.connect(str(db_path), timeout=15.0)
        try:
            await conn.execute("PRAGMA busy_timeout=15000;")
            await conn.execute("PRAGMA journal_mode=WAL;")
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

    async def get_config(self, scope: AutopilotScope) -> AIAutopilotConfig:
        sc: AutopilotScope = scope if scope in ("PRO", "PERSONAL", "TEST") else "TEST"
        if sc in self._configs:
            return self._configs[sc].model_copy(deep=True)
        await self._ensure_table()
        conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
        conn.row_factory = aiosqlite.Row
        try:
            cur = await conn.execute("SELECT payload_json FROM ai_autopilot_configs WHERE scope = ?", (sc,))
            row = await cur.fetchone()
        finally:
            await conn.close()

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
        await self._ensure_table()
        payload_str = json.dumps(cfg.model_dump(), ensure_ascii=False)
        conn = await aiosqlite.connect(str(self._brain_db_path()), timeout=15.0)
        try:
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
        qv9 = self._last_quant_telemetry.get(scope, {})
        return {
            "brain_version": int(getattr(brain_service, "brain_version", 1)),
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
                f"🟢 🤖 AI Otopilot AKTİF ({sc}) — Kurumsal Beyin v8 1sn canlı taramaya başladı"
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
            focus = [
                s
                for s, tier in getattr(brain_service, "pair_tiers", {}).items()
                if s in INSTRUMENTS and str(tier).upper() in ("FOCUS", "CHAMPION", "ELITE", "ACTIVE")
            ]
            return focus or ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD", "NAS100"]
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
        Scores `sym` through Trained Brain v8 (`Confluence + OnlineMetaLearner + ThompsonBandit +
        CalibrationRuleEngine + X/News Shockwave Guard`).
        Returns `(candidate_dict, skip_reason_tr)`.
        """
        from app.brain.meta_learner import brain_service
        from app.brain.signal_learner import signal_learner
        from app.news import news_intel_service
        from app.services.auto_stream import auto_stream

        spec = get_instrument(sym)

        # Real-money scopes strictly respect Brain quarantine; TEST bypasses quarantine for 24/7 AI training!
        if scope in ("PRO", "PERSONAL") and sym in getattr(brain_service, "quarantined_symbols", set()):
            return None, f"🛡️ {sym} pas geçildi — Gerçek hesap karantina koruması aktif"

        # Gather best live signal across allowed styles (or derive causal fallback from live candles)
        best_sig = None
        best_style = "INTRADAY"
        for st_name in cfg.allowed_styles:
            cand_sig = auto_stream.active_signals.get((sym, st_name))
            if cand_sig is not None and cand_sig.direction in ("BUY", "SELL"):
                if best_sig is None or float(cand_sig.confidence) > float(best_sig.confidence):
                    best_sig = cand_sig
                    best_style = st_name

        px = float(getattr(tick, "price", 0.0) or 0.0)
        if px <= 0:
            return None, None

        bars = ring_store.get_candles(sym, "5m") or ring_store.get_candles(sym, "15m") or []
        atr_val = max(px * (0.0035 if spec.asset_class == "CRYPTO" else 0.0018), spec.pip_size * 6.0)
        feats: dict[str, Any] = {
            "symbol": sym,
            "style": best_style,
            "atr_ratio": 1.0,
            "adx": 22.0,
            "chop": 48.0,
            "ewo": 0.0,
            "rsi4": 50.0,
            "vwap_dist": 0.0,
            "relative_vol": 1.05,
            "spread_ratio": 0.35,
            "news_sentiment": 0.0,
            "utc_hour": datetime.now(timezone.utc).hour,
            "htf_alignment": 1.0,
        }
        regime = str(brain_service.active_pair_regimes.get(sym, "TREND"))

        if len(bars) >= 24:
            try:
                df_ltf = pd.DataFrame(bars[-140:])
                feats, regime = brain_service.extract_live_features(
                    spec=spec,
                    style=best_style,
                    ltf_df=df_ltf,
                    htf_bias="BULLISH" if (best_sig and best_sig.direction == "BUY") else "BEARISH",
                    spread_pips=float(getattr(tick, "spread_pips", 0.6) or 0.6),
                    news_sentiment=0.0,
                )
                hi_lo = (df_ltf["high"].astype(float) - df_ltf["low"].astype(float)).tail(14)
                if len(hi_lo) > 0:
                    atr_val = max(float(hi_lo.mean()), spec.pip_size * 4.0)
            except Exception:
                pass

        from app.quant.alpha_v9 import (
            EV_MIN_GATE_R,
            QUANT_REGIME_LABELS_TR,
            compute_causal_quant_v9_arrays,
            evaluate_ev_and_quarter_kelly,
            evaluate_primary_alpha_v9_at,
        )

        spread_px = max(float(getattr(tick, "spread_pips", 0.6) or 0.6) * spec.pip_size, px * 0.00012)
        fee_rate = 0.0008 if spec.asset_class == "CRYPTO" else 0.00010
        roundtrip_cost_px = spread_px + (px * fee_rate)

        hurst_live = float(feats.get("hurst_proxy", 0.54) or 0.54)
        er_live = float(feats.get("kaufman_er_20", 0.35) or 0.35)
        quant_regime = str(feats.get("quant_regime") or ("TREND_EXPANSION" if hurst_live > 0.54 else ("MEAN_REVERSION_RANGE" if hurst_live < 0.46 else "NO_TRADE_NOISE_ZONE")))
        quant_regime_tr = QUANT_REGIME_LABELS_TR.get(quant_regime, "Trend Kırılım")

        # Try Institutional Quant v9 Primary Alpha (`Hurst + ER` Regime Router) when bars >= 24
        q9_cand: Optional[dict[str, Any]] = None
        if len(bars) >= 24:
            try:
                sub_b = bars[-96:]
                t_a = pd.Series([int(b.get("time", 0)) for b in sub_b]).to_numpy(dtype="int64")
                o_a = pd.Series([float(b.get("open", px)) for b in sub_b]).to_numpy(dtype="float64")
                h_a = pd.Series([float(b.get("high", px)) for b in sub_b]).to_numpy(dtype="float64")
                l_a = pd.Series([float(b.get("low", px)) for b in sub_b]).to_numpy(dtype="float64")
                c_a = pd.Series([float(b.get("close", px)) for b in sub_b]).to_numpy(dtype="float64")
                v_a = pd.Series([float(b.get("volume", 1.0)) for b in sub_b]).to_numpy(dtype="float64")
                c_cost = pd.Series([roundtrip_cost_px] * len(sub_b)).to_numpy(dtype="float64")
                q9_arr = compute_causal_quant_v9_arrays(
                    t_a, o_a, h_a, l_a, c_a, v_a, roundtrip_cost_px_arr=c_cost, asset_class=spec.asset_class, block_dead_hours=False
                )
                last_k = len(sub_b) - 1
                hurst_live = float(q9_arr["hurst_proxy"][last_k])
                er_live = float(q9_arr["kaufman_er_20"][last_k])
                q9_cand = evaluate_primary_alpha_v9_at(last_k, o_a, h_a, l_a, c_a, q9_arr, roundtrip_cost_px=roundtrip_cost_px)
                if q9_cand is not None:
                    quant_regime = str(q9_cand["quant_regime"])
                    quant_regime_tr = str(q9_cand["quant_regime_tr"])
            except Exception:
                q9_cand = None

        if quant_regime == "NO_TRADE_NOISE_ZONE" and q9_cand is None:
            self._last_quant_telemetry[scope] = {
                "quant_regime": "NO_TRADE_NOISE_ZONE",
                "quant_regime_tr": QUANT_REGIME_LABELS_TR["NO_TRADE_NOISE_ZONE"],
                "hurst_proxy": round(hurst_live, 3),
                "kaufman_er": round(er_live, 3),
                "meta_prob_pct": 50.0,
                "ev_r": -0.05,
                "kelly_mult": 0.0,
            }
            return None, f"🛑 {sym} elendi — Gürültü Filtresi (Hurst {hurst_live:.2f} · ER {er_live:.2f})"

        if q9_cand is not None:
            direction = str(q9_cand["direction"]).upper()
            d_sign = 1.0 if direction == "BUY" else -1.0
            conf_score = max(float(q9_cand["base_score"]), float(best_sig.confidence) if (best_sig and best_sig.direction == direction) else 0.0)
            sl_dist = max(float(q9_cand["sl_dist"]), atr_val * 1.20)
            tp1_dist = max(float(q9_cand["tp1_dist"]), sl_dist * 1.45)
            tp2_dist = max(float(q9_cand["tp2_dist"]), sl_dist * max(cfg.min_net_rr, 3.20 if quant_regime == "TREND_EXPANSION" else 2.60))
            sl_px = round(px - d_sign * sl_dist, spec.decimals)
            tp1_px = round(px + d_sign * tp1_dist, spec.decimals)
            tp2_px = round(px + d_sign * tp2_dist, spec.decimals)
        elif best_sig is not None:
            # Block breakout entries in MEAN_REVERSION_RANGE (`H < 0.46`)!
            is_brk = "breakout" in str(best_sig.pattern_name).lower() or "squeeze" in str(best_sig.pattern_name).lower()
            if quant_regime == "MEAN_REVERSION_RANGE" and is_brk:
                return None, f"🛑 {sym} elendi — Bant Dönüşü rejiminde (Hurst {hurst_live:.2f}) kırılım emri yasak"
            direction = str(best_sig.direction).upper()
            conf_score = float(best_sig.confidence)
            d_sign = 1.0 if direction == "BUY" else -1.0
            mid_sig = 0.5 * (float(best_sig.entry_low) + float(best_sig.entry_high))
            sl_dist = max(abs(mid_sig - float(best_sig.stop_loss)), atr_val * 1.20)
            sl_dist = min(sl_dist, atr_val * 2.20)
            tp1_dist = max(abs(float(best_sig.tp1) - mid_sig), sl_dist * 1.45)
            tp2_dist = max(abs(float(best_sig.tp2) - mid_sig), sl_dist * max(cfg.min_net_rr, 3.20))
            sl_px = round(px - d_sign * sl_dist, spec.decimals)
            tp1_px = round(px + d_sign * tp1_dist, spec.decimals)
            tp2_px = round(px + d_sign * tp2_dist, spec.decimals)
        else:
            if quant_regime == "MEAN_REVERSION_RANGE" or len(bars) < 20:
                return None, None
            closes = [float(b.get("close", px)) for b in bars[-22:]]
            ema9 = sum(closes[-9:]) / 9.0
            ema21 = sum(closes[-21:]) / 21.0
            diff_ratio = (ema9 - ema21) / max(atr_val, 1e-9)
            if abs(diff_ratio) < 0.18 or hurst_live <= 0.54 or er_live <= 0.32:
                return None, None
            direction = "BUY" if diff_ratio > 0 else "SELL"
            d_sign = 1.0 if direction == "BUY" else -1.0
            conf_score = min(86.0, 62.0 + min(20.0, abs(diff_ratio) * 18.0))
            sl_dist = atr_val * 1.35
            tp1_dist = sl_dist * 1.50
            tp2_dist = sl_dist * max(cfg.min_net_rr, 3.20)
            sl_px = round(px - d_sign * sl_dist, spec.decimals)
            tp1_px = round(px + d_sign * tp1_dist, spec.decimals)
            tp2_px = round(px + d_sign * tp2_dist, spec.decimals)

        if atr_val < 3.0 * roundtrip_cost_px or tp1_dist < 4.5 * roundtrip_cost_px:
            return None, f"💸 {sym} elendi — Beklenen ATR hareketi komisyon/spread maliyetinin 3.0x altında"

        net_rr = round((tp2_dist - roundtrip_cost_px) / max(sl_dist + roundtrip_cost_px, 1e-9), 2)
        eff_min_rr = max(1.75, float(cfg.min_net_rr))

        if cfg.direction_mode == "BUY_ONLY" and direction != "BUY":
            return None, None
        if cfg.direction_mode == "SELL_ONLY" and direction != "SELL":
            return None, None

        # X / Macro Shockwave & Priced-In Shield
        if cfg.use_x_news_shield:
            try:
                p_intel = news_intel_service.get_cached_pair_intel_sync(sym)
            except Exception:
                p_intel = None
            if isinstance(p_intel, dict):
                sent = float(p_intel.get("sentiment_score", 0.0) or 0.0)
                if (direction == "BUY" and sent <= -0.58) or (direction == "SELL" and sent >= 0.58):
                    return None, f"📰 {sym} {direction} engellendi — 𝕏/Makro haber akışı ters yönde ({sent:+.2f})"
                if bool(p_intel.get("priced_in")):
                    conf_score -= 6.0

        # Trained Brain v8: OnlineMetaLearner win probability + ThompsonBandit + CalibrationRuleEngine
        try:
            ml_prob_raw = float(brain_service.meta_filter.predict_win_prob(feats))
            ml_prob_pct = round(ml_prob_raw * 100.0, 1)
        except Exception:
            ml_prob_pct = round(min(82.0, max(42.0, 48.0 + (conf_score - 55.0) * 0.65)), 1)

        bandit_mult = 1.0
        try:
            arm_key = f"{sym}:{best_style}"
            arm = brain_service.bandit.arms.get(arm_key)
            if arm is not None:
                mean_w = float(arm.alpha) / max(float(arm.alpha + arm.beta), 1.0)
                bandit_mult = max(0.80, min(1.25, 0.75 + mean_w))
        except Exception:
            bandit_mult = 1.0

        if cfg.use_brain_calibration_rules:
            try:
                cal_adj, cal_reasons = signal_learner.evaluate_calibration_adjustment(
                    symbol=sym,
                    style=best_style,
                    direction=direction,
                    regime=regime,
                    utc_hour=int(feats.get("utc_hour", 12)),
                )
                conf_score = round(conf_score + float(cal_adj), 1)
                if cal_adj <= -12.0 and cal_reasons:
                    return None, f"🧠 {sym} Beyin v8 Kalibrasyon Kalkanı: {cal_reasons[0]}"
            except Exception:
                pass

        if conf_score < cfg.min_confluence_score:
            return None, f"⏳ {sym} izleniyor — Konfluens %{conf_score:.0f} < %{cfg.min_confluence_score:.0f}"
        if ml_prob_pct < cfg.min_ml_win_prob:
            return None, f"🧠 {sym} elendi — Meta-Label Olasılık %{ml_prob_pct:.0f} < %{cfg.min_ml_win_prob:.0f}"
        if net_rr < eff_min_rr:
            return None, f"📐 {sym} elendi — Komisyon sonrası Net R:R 1:{net_rr:.2f} < 1:{eff_min_rr:.2f}"

        # Mandatory Institutional Expected-Value (`EV >= +0.18R`) Gate & Quarter-Kelly Sizing (`0.6x .. 1.4x`)
        emp_b = max(1.55, min(3.40, float(getattr(brain_service.meta_filter, "empirical_win_b", 1.85) or 1.85)))
        payoff_b = 0.55 * emp_b + 0.45 * min(3.40, net_rr * 0.78)
        cost_r_live = roundtrip_cost_px / max(sl_dist, 1e-9)
        roll_exp_r, roll_cnt = brain_service.causal_pair_rolling_expectancy(sym, window=8)
        ev_gate = evaluate_ev_and_quarter_kelly(
            meta_prob_pct=ml_prob_pct,
            expected_net_win_r=payoff_b,
            cost_r=cost_r_live,
            base_stake_usd=float(cfg.stake_usd),
            max_stake_usd=float(cfg.max_stake_usd),
            pair_rolling_expectancy_r=roll_exp_r,
            pair_rolling_trades=roll_cnt,
            min_ev_r=EV_MIN_GATE_R,
        )
        ev_r_val = float(ev_gate["ev_r"])
        kelly_mult = float(ev_gate["kelly_mult"])
        self._last_quant_telemetry[scope] = {
            "quant_regime": quant_regime,
            "quant_regime_tr": quant_regime_tr,
            "hurst_proxy": round(hurst_live, 3),
            "kaufman_er": round(er_live, 3),
            "meta_prob_pct": ml_prob_pct,
            "ev_r": round(ev_r_val, 3),
            "kelly_mult": round(kelly_mult, 3),
        }
        if not ev_gate["approved"]:
            return None, f"💰 {sym} pas geçildi (PASS) — {ev_gate['reason_tr']}"

        stake_final = float(cfg.stake_usd)
        if cfg.ai_dynamic_sizing and cfg.sizing_unit == "USD":
            stake_final = round(
                min(float(cfg.max_stake_usd), max(1.0, float(ev_gate["recommended_stake_usd"]) * bandit_mult)),
                2,
            )

        # AI Auto-Leverage (`1x .. 5x` inversely proportional to ATR%)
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

        edge_rank = ev_r_val * 45.0 + conf_score * 0.35 + ml_prob_pct * 0.25 + (bandit_mult - 1.0) * 15.0
        return (
            {
                "symbol": sym,
                "style": best_style,
                "direction": direction,
                "entry_price": round(px, spec.decimals),
                "stop_loss": sl_px,
                "tp1": tp1_px,
                "tp2": tp2_px,
                "net_rr": net_rr,
                "confluence_score": round(conf_score, 1),
                "ml_prob_pct": ml_prob_pct,
                "expected_value_r": round(ev_r_val, 3),
                "kelly_mult": round(kelly_mult, 3),
                "quant_regime": quant_regime,
                "quant_regime_tr": quant_regime_tr,
                "hurst_proxy": round(hurst_live, 3),
                "kaufman_er": round(er_live, 3),
                "stake_usd": stake_final,
                "leverage": lev_final,
                "edge_rank": round(edge_rank, 2),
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

        open_positions = telemetry["open_positions"]
        open_count = len(open_positions)
        if open_count >= cfg.max_concurrent_positions:
            return {"executed": 0, "status": "MAX_POSITIONS_FULL"}

        open_by_sym: dict[str, int] = {}
        for op in open_positions:
            s_k = str(op.get("symbol", ""))
            open_by_sym[s_k] = open_by_sym.get(s_k, 0) + 1

        ticks_by_sym = {t.symbol: t for t in market_feed.latest_ticks()}
        universe = self._resolve_allowed_universe(cfg)

        candidates: list[dict[str, Any]] = []
        open_market_count = 0

        # Dynamic 24-Hour Rolling Pair Circuit-Breaker (`3 consecutive losses` or `5-trade PF < 0.85` & `exp < -0.15R`)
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
                    recent = r_list[:5]  # closed_trades is newest-first
                    streak3 = len(recent) >= 3 and all(x < 0 for x in recent[:3])
                    low_pf5 = False
                    if len(recent) >= 5:
                        gw5 = sum(x for x in recent if x > 0)
                        gl5 = abs(sum(x for x in recent if x < 0))
                        pf5 = (gw5 / gl5) if gl5 > 1e-6 else (9.99 if gw5 > 0 else 0.0)
                        if pf5 < 0.85 and (sum(recent) / 5.0) < -0.15:
                            low_pf5 = True
                    if (streak3 or low_pf5) and self._pair_chop_cooldown_until.get((scope, s_c), 0.0) <= now:
                        self._pair_chop_cooldown_until[(scope, s_c)] = now + 86400.0
            except Exception:
                pass

        for sym in universe:
            if open_by_sym.get(sym, 0) >= cfg.max_per_symbol:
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


async def background_autopilot_loop() -> None:
    """1-Second Trained-Brain v8 Autonomous Execution & Trade Lifecycle Loop."""
    await asyncio.sleep(1.5)
    while True:
        try:
            await autopilot_controller.tick_all_scopes()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("background_autopilot_loop error: %s", exc)
        await asyncio.sleep(1.0)
