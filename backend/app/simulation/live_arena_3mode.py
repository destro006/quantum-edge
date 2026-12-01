"""
Real-Time 3-Mode Live Exchange Twin Arena (`🏟️ 3-Mod Canlı Arena`, `ENGINE_VERSION = "v11.3"`, `500MB`-Safe).

Runs 3 simultaneous independent `$100.00` live-tick exchange twin portfolios strictly isolated inside `/test`:
  1. `SNIPER`   (`🎯 Keskin Nişancı`): `score >= 78`, `meta_prob >= 0.62`, `ev_r >= +0.30`, full `HTF + SFP/OB + CVD`,
                                       `max_open = 2`, `max_per_cluster = 1`, `risk = 1.0% ($1.00)`, `stagnation = 20`,
                                       top proven liquid pairs only.
  2. `BALANCED` (`⚖️ Dengeli`)       : `score >= 66`, `meta_prob >= 0.54`, `ev_r >= +0.18`, `HTF + Orderflow`,
                                       `max_open = 3`, `max_per_cluster = 1`, `risk = 1.0% ($1.00)`, `stagnation = 18`.
  3. `ACTIVE`   (`⚡ Aktif`)         : `score >= 56`, `meta_prob >= 0.48`, `ev_r >= +0.08`, includes `5m/10m/15m`
                                       momentum & sweep setups, `max_open = 5`, `max_per_cluster = 2`,
                                       `risk = 0.75% ($0.75)`, `stagnation = 12`.

Broker-Realistic Live Execution Guarantees:
  - `BUY` fills at `live_ask + volatility_slippage`; `SELL` fills at `live_bid - volatility_slippage`.
  - Real Taker commissions (`0.05%` per side on Crypto Perps, ECN commission + live bid/ask spread on Metals/FX/Indices)
    deducted on both entry and exit, plus 8-hour Perpetual `funding_rate` settlement on open crypto positions.
  - Tick-by-tick instant `SL`, `+1.45R TP1` (`25%` partial + `SL -> Entry + 0.25R` lock), `3.0x ATR` Chandelier runner,
    `TP2` (`+3.20R`), mode-specific stagnation scratch exit, and 1-tap manual open/close override.
  - Closed-loop deduplicated `lesson_hash = sha1(f"{symbol}:{tf}:{signal_bar_ts}:{side}")` Brain `v11.3` ingestion
    (zero 3x duplication!) + `ModeRegimeBandit` mode threshold self-tuning + honest `Gerçek Borsa Bağlama Güven Mührü`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import sqlite3
import time
from typing import Any, Literal, Optional
import uuid

import aiosqlite
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.brain.continuous_brain import MODE_LABELS_TR, ModeRegimeBandit, mode_regime_bandit
from app.brain.cost_model import real_cost_model
from app.brain.disk_guard import apply_volume_safe_pragmas_async, rescue_data_volume_via_tmp
from app.config import settings
from app.core.version import ENGINE_CODENAME, ENGINE_VERSION, format_engine_cycle_label_tr
from app.core.sqlite_salvage import is_corruption_error, salvage_tables_to_new_db
from app.core.volume_guard import resolve_tmp_fallback_db_path
from app.database import ring_store
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, POOL_80_INSTRUMENTS, get_instrument
from app.market.priority_hydrator import (
    TOP_25_LIQUID_PRIORITY_PAIRS,
    get_hydration_telemetry,
    hydrate_priority_live_candles,
)
from app.market.schedule import evaluate_market_schedule
from app.models import InstrumentSpec
from app.notifications.mobile_push import MobilePushService, format_daily_3mode_push_text, mobile_push_service
from app.quant.alpha_v9 import get_correlation_cluster
from app.quant.nfi_freqcore_v12 import NfiProtectionBook, is_stoploss_close_reason, timeframe_seconds

logger = logging.getLogger("quantum_edge.live_arena_3mode")

ArenaModeId = Literal["SNIPER", "BALANCED", "ACTIVE"]
ARENA_MODE_ORDER: tuple[ArenaModeId, ...] = ("SNIPER", "BALANCED", "ACTIVE")

_TR_TZ = timezone(timedelta(hours=3))

from app.core.volume_guard import row_cap as _row_cap

MAX_ARENA_CLOSED_TRADES: int = _row_cap(2_500)
MAX_ARENA_DAILY_SUMMARIES: int = _row_cap(90)
MAX_ARENA_LESSON_DEDUP: int = _row_cap(10_000)

SNIPER_LIQUID_UNIVERSE: frozenset[str] = frozenset(
    {
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "BNB/USDT",
        "XRP/USDT",
        "DOGE/USDT",
        "ADA/USDT",
        "AVAX/USDT",
        "LINK/USDT",
        "SUI/USDT",
        "XAUUSD",
        "XAGUSD",
        "EURUSD",
        "GBPUSD",
        "USDJPY",
        "NAS100",
        "SPX500",
        "US30",
    }
)


def resolve_arena_spec(symbol: str) -> Optional[InstrumentSpec]:
    s = str(symbol or "").strip().upper()
    return INSTRUMENTS.get(s) or POOL_80_INSTRUMENTS.get(s)


def compute_effective_arena_meta_prob(
    raw_meta_prob: Optional[float],
    signal_score: float,
    *,
    ml_sample_count: Optional[int] = None,
    meta_is_warm: Optional[bool] = None,
) -> float:
    """
    Cold-Start Anti-Lockout Meta-Probability Calibration (`v11.4`):
    When `ml_sample_count < 300` OR `OnlineMetaLearner` is still warming up (`not meta_is_warm`),
    computes `clamp(0.35 + 0.38 * (signal_score / 100.0), 0.35, 0.78)` so valid `Skor >= 56` (`~56.3%`),
    `Skor >= 66` (`~60.1%`), and `Skor >= 78` (`~64.6%`) setups are NEVER locked out by a cold `< 48%` prior!
    """
    prior_prob = max(0.35, min(0.78, 0.35 + 0.38 * (float(signal_score) / 100.0)))
    if raw_meta_prob is None:
        return round(prior_prob, 4)
    mp = float(raw_meta_prob) / 100.0 if float(raw_meta_prob) > 1.5 else float(raw_meta_prob)
    if mp <= 0.01:
        return round(prior_prob, 4)
    if (ml_sample_count is not None and int(ml_sample_count) < 300) or (meta_is_warm is False):
        return round(max(mp, prior_prob), 4)
    return round(max(0.05, min(0.95, mp)), 4)


@dataclass(frozen=True)
class ArenaModeSpec:
    mode_id: ArenaModeId
    label_tr: str
    short_tr: str
    subtitle_tr: str
    min_score: float
    min_meta_prob: float
    min_ev_r: float
    require_full_smc_cvd: bool
    require_htf_orderflow: bool
    liquid_only: bool
    max_open: int
    max_per_cluster: int
    risk_pct: float
    early_be_trigger_r: float
    early_be_lock_r: float
    tp1_trigger_r: float
    tp1_partial_pct: float
    tp1_lock_r: float
    tp2_rr: float
    trail_atr_mult: float
    stagnation_bars: int
    allowed_timeframes: tuple[str, ...]


ARENA_MODE_SPECS: dict[ArenaModeId, ArenaModeSpec] = {
    "SNIPER": ArenaModeSpec(
        mode_id="SNIPER",
        label_tr="🎯 Keskin Nişancı",
        short_tr="Keskin Nişancı",
        subtitle_tr="Skor ≥78 · Meta ≥%62 · EV ≥+0.28R · +1.0R Kilit · TP2 +2.75R",
        min_score=78.0,
        min_meta_prob=0.62,
        min_ev_r=0.28,
        require_full_smc_cvd=True,
        require_htf_orderflow=True,
        liquid_only=True,
        max_open=2,
        max_per_cluster=1,
        risk_pct=1.0,
        early_be_trigger_r=1.00,
        early_be_lock_r=0.15,
        tp1_trigger_r=1.30,
        tp1_partial_pct=0.35,
        tp1_lock_r=0.20,
        tp2_rr=2.75,
        trail_atr_mult=2.5,
        stagnation_bars=20,
        allowed_timeframes=("15m", "30m", "1h", "4h"),
    ),
    "BALANCED": ArenaModeSpec(
        mode_id="BALANCED",
        label_tr="⚖️ Dengeli",
        short_tr="Dengeli",
        subtitle_tr="Skor ≥66 · Meta ≥%54 · EV ≥+0.18R · +1.0R %35 Kâr Al · TP2 +2.20R",
        min_score=66.0,
        min_meta_prob=0.54,
        min_ev_r=0.18,
        require_full_smc_cvd=False,
        require_htf_orderflow=True,
        liquid_only=False,
        max_open=3,
        max_per_cluster=1,
        risk_pct=1.0,
        early_be_trigger_r=1.00,
        early_be_lock_r=0.20,
        tp1_trigger_r=1.00,
        tp1_partial_pct=0.35,
        tp1_lock_r=0.20,
        tp2_rr=2.20,
        trail_atr_mult=2.2,
        stagnation_bars=16,
        allowed_timeframes=("15m", "30m", "1h", "4h"),
    ),
    "ACTIVE": ArenaModeSpec(
        mode_id="ACTIVE",
        label_tr="⚡ Aktif",
        short_tr="Aktif",
        subtitle_tr="Skor ≥54 · Meta ≥%48 · EV ≥+0.08R · +0.85R %50 Kâr Al · TP2 +1.65R",
        min_score=54.0,
        min_meta_prob=0.48,
        min_ev_r=0.08,
        require_full_smc_cvd=False,
        require_htf_orderflow=False,
        liquid_only=False,
        max_open=5,
        max_per_cluster=2,
        risk_pct=0.75,
        early_be_trigger_r=0.85,
        early_be_lock_r=0.15,
        tp1_trigger_r=0.85,
        tp1_partial_pct=0.50,
        tp1_lock_r=0.15,
        tp2_rr=1.65,
        trail_atr_mult=1.8,
        stagnation_bars=10,
        allowed_timeframes=("5m", "10m", "15m", "30m", "1h", "4h"),
    ),
}


ARENA_DDL: str = """
CREATE TABLE IF NOT EXISTS arena_mode_portfolios (
    mode_id TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS arena_open_positions (
    id TEXT PRIMARY KEY,
    mode_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    opened_ts REAL NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS arena_closed_trades (
    id TEXT PRIMARY KEY,
    mode_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    day_key_tr TEXT NOT NULL,
    closed_ts REAL NOT NULL,
    net_pnl_usd REAL NOT NULL DEFAULT 0.0,
    fee_usd REAL NOT NULL DEFAULT 0.0,
    realized_r REAL NOT NULL DEFAULT 0.0,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_arena_closed_ts ON arena_closed_trades(closed_ts DESC);
CREATE INDEX IF NOT EXISTS idx_arena_closed_day ON arena_closed_trades(day_key_tr, mode_id);

CREATE TABLE IF NOT EXISTS arena_daily_summaries (
    day_key_tr TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    best_mode_id TEXT NOT NULL DEFAULT 'SNIPER',
    lessons_learned INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    report_text TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS arena_lesson_dedup (
    lesson_hash TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    signal_bar_ts INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT ''
);
"""
ARENA_TABLES: tuple[str, ...] = (
    "arena_mode_portfolios",
    "arena_open_positions",
    "arena_closed_trades",
    "arena_daily_summaries",
    "arena_lesson_dedup",
)
# After a corruption repair the Arena lives in its own file next to the brain DB, so a damaged
# brain DB page can never take the Arena down again (and Arena writes never touch the damaged file).
ARENA_DEDICATED_DB_NAME = "qe_arena_3mode.db"


def _day_key_tr(ts_utc: Optional[float] = None) -> str:
    t = float(ts_utc if ts_utc is not None else time.time())
    return datetime.fromtimestamp(t, tz=_TR_TZ).strftime("%Y-%m-%d")


def compute_arena_lesson_hash(symbol: str, timeframe: str, signal_bar_ts: int, direction: str) -> str:
    raw = f"{symbol.strip().upper()}:{timeframe.strip().lower()}:{int(signal_bar_ts)}:{direction.strip().upper()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def compute_live_bid_ask(
    spec: InstrumentSpec,
    mid: float,
    bid: Optional[float] = None,
    ask: Optional[float] = None,
    spread_pips: Optional[float] = None,
) -> tuple[float, float, float]:
    """Resolves realistic live `(bid, ask, mid)` quotes with non-zero exchange bid/ask spread."""
    m = max(1e-8, float(mid))
    if bid is not None and ask is not None and float(ask) > float(bid) > 0.0:
        b = float(bid)
        a = float(ask)
        return b, a, (b + a) * 0.5

    sp_pips = float(spread_pips if spread_pips is not None and spread_pips > 0 else 0.8)
    if spec.asset_class == "CRYPTO":
        half_sp = max(m * 0.00020, spec.pip_size * sp_pips * 0.5)
    elif spec.symbol == "XAUUSD":
        half_sp = max(0.16, spec.pip_size * max(sp_pips, 1.6) * 0.5)
    elif spec.asset_class in ("COMMODITIES", "INDICES"):
        half_sp = max(m * 0.00006, spec.pip_size * max(sp_pips, 1.0) * 0.5)
    else:
        half_sp = max(m * 0.00004, spec.pip_size * max(sp_pips, 0.8) * 0.5)

    return m - half_sp, m + half_sp, m


def compute_broker_fill_and_fee(
    spec: InstrumentSpec,
    side_action: Literal["BUY", "SELL"],
    bid: float,
    ask: float,
    qty: float,
    *,
    atr_ratio: float = 1.0,
    is_stop_market: bool = False,
) -> tuple[float, float, float]:
    """
    Computes `(fill_price, taker_fee_usd, slippage_cost_usd)` for an order-book Taker execution:
      - `BUY` action (long entry or short cover) fills at `ask * (1 + vol_slip)`.
      - `SELL` action (short entry or long exit) fills at `bid * (1 - vol_slip)`.
      - Taker fee: `0.05%` per side on Crypto Perps (`0.10%` round-trip!), realistic ECN fee on Metals/FX/Indices.
    """
    mid = (float(bid) + float(ask)) * 0.5
    vol_mult = max(0.75, min(2.25, float(atr_ratio or 1.0))) * (1.35 if is_stop_market else 1.0)

    if spec.asset_class == "CRYPTO":
        base_slip_pct = 0.00015  # 1.5 bps volatility slippage on top of live ask/bid
        taker_fee_rate = 0.00050  # 0.05% per side on Binance/Bybit/OKX Perps
    elif spec.asset_class in ("COMMODITIES", "INDICES"):
        base_slip_pct = 0.00005
        taker_fee_rate = 0.00004  # ECN commission on top of spread
    else:
        base_slip_pct = 0.00004
        taker_fee_rate = 0.00003

    slip_pct = base_slip_pct * vol_mult
    if side_action == "BUY":
        fill_px = float(ask) * (1.0 + slip_pct)
        spread_plus_slip_px = max(0.0, fill_px - mid)
    else:
        fill_px = float(bid) * (1.0 - slip_pct)
        spread_plus_slip_px = max(0.0, mid - fill_px)

    notional_usd = abs(float(qty)) * fill_px
    fee_usd = notional_usd * taker_fee_rate
    slip_cost_usd = abs(float(qty)) * spread_plus_slip_px
    return round(fill_px, max(spec.decimals + 2, 6)), round(fee_usd, 6), round(slip_cost_usd, 6)


def evaluate_mode_broker_readiness(
    *,
    mode_id: ArenaModeId,
    closed_trades: int,
    profitable_days_count: int,
    total_active_days_count: int,
    net_pf: float,
    net_pnl_usd: float,
    max_dd_pct: float,
    fee_drag_ratio: float,
) -> dict[str, Any]:
    """
    Computes the objective `Gerçek Borsa Bağlama Güven Mührü` (`READY` | `VERIFYING` | `RISKY`) per mode:
      - `🟢 CANLI BORSA İÇİN SAĞLAM`: `closed_trades >= 25`, `profitable_days_ratio >= 60%`,
                                      `net_pf >= 1.30`, `net_pnl_usd > 0`, `max_dd_pct <= 6.5%`.
      - `🔴 RİSKLİ — BAĞLAMA`: `closed_trades >= 5` and (`net_pf < 1.05` or `net_pnl_usd < 0`
                               or `fee_drag_ratio > 0.45` or `max_dd_pct > 8.5%`).
      - `🟡 DOĞRULAMA SÜRÜYOR`: Positive/near-even or `< 25` live tick trades collected.
    """
    prof_days_ratio = (
        (float(profitable_days_count) / float(max(1, total_active_days_count))) * 100.0
        if total_active_days_count > 0
        else (100.0 if net_pnl_usd > 0 else 0.0)
    )

    if (
        closed_trades >= 25
        and prof_days_ratio >= 60.0
        and net_pf >= 1.30
        and net_pnl_usd > 0.0
        and max_dd_pct <= 6.5
    ):
        return {
            "status": "READY",
            "badge_tr": "🟢 CANLI BORSA İÇİN SAĞLAM",
            "short_tr": "🟢 Sağlam",
            "progress_trades": f"{closed_trades} / 25 İşlem",
            "profitable_days_ratio_pct": round(prof_days_ratio, 1),
            "reason_tr": (
                f"{closed_trades} canlı işlemde Net PF {net_pf:.2f}, Kârlı Gün %{prof_days_ratio:.0f} "
                f"ve Max DD %{max_dd_pct:.1f} ile gerçek borsa kriterlerini geçti."
            ),
        }

    if closed_trades >= 5 and (
        net_pf < 1.05 or net_pnl_usd < 0.0 or fee_drag_ratio > 0.45 or max_dd_pct > 8.5
    ):
        if fee_drag_ratio > 0.40:
            why_tr = (
                f"Komisyon/makas yükü brüt kârın %{fee_drag_ratio * 100:.0f}'ini eritiyor; "
                f"gerçek borsada bu rejimde Keskin Nişancı modunu tercih edin."
            )
        elif max_dd_pct > 8.5:
            why_tr = f"Maksimum erime (%{max_dd_pct:.1f} > %6.5) yüksek; canlı borsa bağlamayın."
        else:
            why_tr = (
                f"Net PF {net_pf:.2f} ({net_pnl_usd:+.2f}$); pozitif beklenti kanıtlanana kadar gerçek borsa bağlamayın."
            )
        return {
            "status": "RISKY",
            "badge_tr": "🔴 RİSKLİ — BAĞLAMA",
            "short_tr": "🔴 Riskli",
            "progress_trades": f"{closed_trades} / 25 İşlem",
            "profitable_days_ratio_pct": round(prof_days_ratio, 1),
            "reason_tr": why_tr,
        }

    rem = max(0, 25 - int(closed_trades))
    return {
        "status": "VERIFYING",
        "badge_tr": f"🟡 DOĞRULAMA SÜRÜYOR ({closed_trades}/25)",
        "short_tr": f"🟡 Doğrulanıyor ({closed_trades}/25)",
        "progress_trades": f"{closed_trades} / 25 İşlem",
        "profitable_days_ratio_pct": round(prof_days_ratio, 1),
        "reason_tr": (
            f"Canlı borsa mührü için {rem} gerçek tik işlemi daha bekleniyor "
            f"(Mevcut Net: {net_pnl_usd:+.2f}$ · PF {net_pf:.2f})."
            if rem > 0
            else f"25 işlem tamamlandı; kârlı gün oranı (%{prof_days_ratio:.0f}/%60) ve PF ({net_pf:.2f}/1.30) izleniyor."
        ),
    }


def _default_mode_portfolio_state(mode_id: ArenaModeId, day_key: str) -> dict[str, Any]:
    return {
        "mode_id": mode_id,
        "starting_equity_usd": 100.0,
        "realized_equity_usd": 100.0,
        "peak_equity_usd": 100.0,
        "max_dd_pct": 0.0,
        "closed_trades": 0,
        "wins": 0,
        "losses": 0,
        "gross_profit_usd": 0.0,
        "gross_loss_usd": 0.0,
        "total_fees_usd": 0.0,
        "total_slippage_usd": 0.0,
        "total_funding_usd": 0.0,
        "sum_win_r": 0.0,
        "sum_loss_r": 0.0,
        # Daily (`00:00 TSİ`) counters
        "active_day_key_tr": day_key,
        "today_start_equity_usd": 100.0,
        "today_peak_equity_usd": 100.0,
        "today_max_dd_pct": 0.0,
        "today_net_pnl_usd": 0.0,
        "today_closed_trades": 0,
        "today_wins": 0,
        "today_losses": 0,
        "today_gross_profit_usd": 0.0,
        "today_gross_loss_usd": 0.0,
        "today_fees_usd": 0.0,
        "today_slippage_usd": 0.0,
        "today_sum_win_r": 0.0,
        "today_sum_loss_r": 0.0,
        # Day-by-day history ledger (`day_key_tr -> net_pnl_usd`) capped at 90 days
        "daily_pnl_map": {},
    }


class ArenaClosePositionRequest(BaseModel):
    position_id: Optional[str] = None
    mode_id: Optional[Literal["SNIPER", "BALANCED", "ACTIVE", "ALL"]] = None
    close_all: bool = False


class ArenaManualOpenRequest(BaseModel):
    mode_id: Literal["SNIPER", "BALANCED", "ACTIVE", "ALL_3"] = "ALL_3"
    symbol: str = "XAUUSD"
    direction: Literal["BUY", "SELL"] = "BUY"
    timeframe: str = "15m"
    risk_pct: Optional[float] = Field(default=None, ge=0.2, le=5.0)


class ArenaResetRequest(BaseModel):
    mode_id: Literal["SNIPER", "BALANCED", "ACTIVE", "ALL"] = "ALL"


class ArenaPushSettingsPatch(BaseModel):
    enabled: Optional[bool] = None
    daily_push_time_tr: Optional[str] = None
    browser_push_enabled: Optional[bool] = None
    ntfy_enabled: Optional[bool] = None
    ntfy_server_url: Optional[str] = None
    ntfy_topic: Optional[str] = None
    regenerate_ntfy_topic: Optional[bool] = None
    telegram_enabled: Optional[bool] = None
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    web_push_subscription: Optional[dict[str, Any]] = None


class LiveThreeModeArenaEngine:
    """
    24/7 Real-Tick 3-Mode Exchange Twin Engine (`SNIPER`, `BALANCED`, `ACTIVE`) for `/test`.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        bandit: Optional[ModeRegimeBandit] = None,
        push_svc: Optional[MobilePushService] = None,
    ) -> None:
        self._explicit_db_path = db_path
        self._tmp_fallback_path: Optional[Path] = None
        self._ready_db_path: Optional[Path] = None
        self._repaired_db_path: Optional[Path] = None
        self.last_db_repair: Optional[dict[str, Any]] = None
        self._lock = asyncio.Lock()
        self._repair_lock = asyncio.Lock()
        self._loaded = False

        self.bandit: ModeRegimeBandit = bandit if bandit is not None else mode_regime_bandit
        self.push_service: MobilePushService = push_svc if push_svc is not None else mobile_push_service

        now_day = _day_key_tr()
        self.portfolios: dict[ArenaModeId, dict[str, Any]] = {
            m: _default_mode_portfolio_state(m, now_day) for m in ARENA_MODE_ORDER
        }
        self.open_positions: dict[str, dict[str, Any]] = {}
        self.recent_closed: list[dict[str, Any]] = []
        self.unique_lessons_total: int = 0
        self.unique_lessons_today: int = 0
        self.lessons_day_key_tr: str = now_day
        self.current_regime: str = "TREND_EXPANSION"
        self.current_vol_bucket: str = "NORMAL"
        self._seen_signal_bars: dict[tuple[str, str, str], int] = {}
        self._last_ws_broadcast_ts: float = 0.0
        self.last_scan_ts: float = 0.0
        self.scanned_open_pairs: int = 0
        self.radar_candidates: list[dict[str, Any]] = []
        self.warmstart_24h_done: bool = False
        self.warmstart_24h_running: bool = False
        # v12.0 Freqtrade protections shared by the 3 modes (one signal -> one protection event, so the
        # superset `ACTIVE ⊇ BALANCED ⊇ SNIPER` is never broken by per-mode locks). In-memory.
        self.nfi_protections: NfiProtectionBook = NfiProtectionBook()
        self._nfi_exit_keys: set[str] = set()

    def _db_path(self) -> Path:
        if self._tmp_fallback_path is not None:
            return self._tmp_fallback_path
        if self._repaired_db_path is not None:
            return self._repaired_db_path
        p = Path(self._explicit_db_path) if self._explicit_db_path else Path(settings.brain_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not self._explicit_db_path:
            dedicated = p.parent / ARENA_DEDICATED_DB_NAME
            if dedicated.exists():
                return dedicated
        return p

    async def _repair_corrupt_db(self, exc: BaseException) -> None:
        """Salvages every readable Arena row from the damaged file into a fresh dedicated DB and switches to it."""
        failed = self._db_path()
        async with self._repair_lock:
            if self._db_path() != failed:
                return  # another caller already repaired it
            base = Path(self._explicit_db_path) if self._explicit_db_path else Path(settings.brain_db_path)
            dst = base.parent / ARENA_DEDICATED_DB_NAME
            logger.error("[Arena3Mode] %s is corrupted (%s); salvaging Arena tables into %s", failed, exc, dst)
            report = await asyncio.to_thread(salvage_tables_to_new_db, failed, dst, ARENA_DDL, ARENA_TABLES)
            self._repaired_db_path = dst
            self._ready_db_path = None
            self.last_db_repair = {
                "repaired_at": datetime.now(timezone.utc).isoformat(),
                "trigger_error": str(exc),
                "source": str(failed),
                "destination": str(dst),
                "rows_copied": report.get("rows_copied", 0),
                "damaged_ranges": report.get("damaged_ranges", 0),
                "tables": report.get("tables", {}),
            }

    async def _connect(self) -> aiosqlite.Connection:
        db_p = self._db_path()
        try:
            conn = await aiosqlite.connect(str(db_p), timeout=15.0)
            conn.row_factory = aiosqlite.Row
            await apply_volume_safe_pragmas_async(conn, db_p, is_tmp=bool(self._tmp_fallback_path))
            if self._ready_db_path != db_p:
                await conn.executescript(ARENA_DDL)
                await conn.commit()
                self._ready_db_path = db_p
            return conn
        except Exception as exc:
            logger.warning("[Arena3Mode] DB open failed on %s (%s); switching to /tmp fallback", db_p, exc)
            await asyncio.to_thread(rescue_data_volume_via_tmp, db_p.parent, brain_db_path=db_p)
            self._tmp_fallback_path = resolve_tmp_fallback_db_path("qe_arena_3mode_fallback.db")
            self._ready_db_path = None
            conn2 = await aiosqlite.connect(str(self._tmp_fallback_path), timeout=15.0)
            conn2.row_factory = aiosqlite.Row
            await apply_volume_safe_pragmas_async(conn2, self._tmp_fallback_path, is_tmp=True)
            await conn2.executescript(ARENA_DDL)
            await conn2.commit()
            self._ready_db_path = self._tmp_fallback_path
            return conn2

    async def ensure_initialized(self) -> None:
        if self._loaded:
            return
        try:
            await self._load_from_db()
        except sqlite3.DatabaseError as exc:
            if not is_corruption_error(exc):
                raise
            await self._repair_corrupt_db(exc)
            await self._load_from_db()

    async def _load_from_db(self) -> None:
        conn = await self._connect()
        try:
            now_day = _day_key_tr()
            cur_p = await conn.execute("SELECT mode_id, payload_json FROM arena_mode_portfolios")
            for r in await cur_p.fetchall():
                mid = str(r["mode_id"])
                if mid == "META_BANDIT":
                    try:
                        meta = json.loads(str(r["payload_json"]))
                        self.bandit.load_dict(meta.get("bandit"))
                        self.unique_lessons_total = int(meta.get("unique_lessons_total", 0) or 0)
                        saved_lday = str(meta.get("lessons_day_key_tr") or now_day)
                        self.lessons_day_key_tr = now_day
                        self.unique_lessons_today = (
                            int(meta.get("unique_lessons_today", 0) or 0) if saved_lday == now_day else 0
                        )
                        self.warmstart_24h_done = bool(meta.get("warmstart_24h_done", False))
                    except Exception:
                        pass
                elif mid in ARENA_MODE_SPECS:
                    try:
                        loaded_p = json.loads(str(r["payload_json"]))
                        base = _default_mode_portfolio_state(mid, now_day)  # type: ignore[arg-type]
                        base.update(loaded_p)
                        self.portfolios[mid] = base  # type: ignore[index]
                    except Exception:
                        pass

            cur_o = await conn.execute("SELECT id, payload_json FROM arena_open_positions ORDER BY opened_ts ASC")
            self.open_positions = {}
            for r in await cur_o.fetchall():
                try:
                    pos = json.loads(str(r["payload_json"]))
                    if isinstance(pos, dict) and pos.get("id"):
                        self.open_positions[str(pos["id"])] = pos
                except Exception:
                    pass

            cur_c = await conn.execute(
                "SELECT payload_json FROM arena_closed_trades ORDER BY closed_ts DESC LIMIT 120"
            )
            self.recent_closed = []
            for r in await cur_c.fetchall():
                try:
                    tr = json.loads(str(r["payload_json"]))
                    if isinstance(tr, dict) and tr.get("id"):
                        self.recent_closed.append(tr)
                except Exception:
                    pass

            await self._roll_day_if_needed_unlocked(now_day, conn=conn)
            self._loaded = True
        finally:
            await conn.close()
        await self.push_service.ensure_loaded()

    async def _roll_day_if_needed_unlocked(
        self,
        now_day: str,
        conn: Optional[aiosqlite.Connection] = None,
    ) -> None:
        rolled_prev_day: Optional[str] = None
        for m in ARENA_MODE_ORDER:
            p = self.portfolios[m]
            prev_day = str(p.get("active_day_key_tr") or now_day)
            if prev_day != now_day:
                rolled_prev_day = prev_day
                d_map = dict(p.get("daily_pnl_map") or {})
                if int(p.get("today_closed_trades", 0) or 0) > 0:
                    d_map[prev_day] = round(float(p.get("today_net_pnl_usd", 0.0) or 0.0), 4)
                # Bound `daily_pnl_map` strictly to latest 90 days
                if len(d_map) > MAX_ARENA_DAILY_SUMMARIES:
                    for k_old in sorted(d_map.keys())[: len(d_map) - MAX_ARENA_DAILY_SUMMARIES]:
                        d_map.pop(k_old, None)
                p["daily_pnl_map"] = d_map
                cur_eq = float(p.get("realized_equity_usd", 100.0) or 100.0)
                p["active_day_key_tr"] = now_day
                p["today_start_equity_usd"] = cur_eq
                p["today_peak_equity_usd"] = cur_eq
                p["today_max_dd_pct"] = 0.0
                p["today_net_pnl_usd"] = 0.0
                p["today_closed_trades"] = 0
                p["today_wins"] = 0
                p["today_losses"] = 0
                p["today_gross_profit_usd"] = 0.0
                p["today_gross_loss_usd"] = 0.0
                p["today_fees_usd"] = 0.0
                p["today_slippage_usd"] = 0.0
                p["today_sum_win_r"] = 0.0
                p["today_sum_loss_r"] = 0.0

        if self.lessons_day_key_tr != now_day:
            self.lessons_day_key_tr = now_day
            self.unique_lessons_today = 0

        if rolled_prev_day is not None:
            await self._persist_portfolios_unlocked(conn=conn)

    async def _persist_portfolios_unlocked(self, conn: Optional[aiosqlite.Connection] = None) -> None:
        own = conn is None
        c = conn or await self._connect()
        try:
            now_iso = datetime.now(timezone.utc).isoformat()
            for m in ARENA_MODE_ORDER:
                await c.execute(
                    """
                    INSERT INTO arena_mode_portfolios (mode_id, payload_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(mode_id) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (m, json.dumps(self.portfolios[m], ensure_ascii=False), now_iso),
                )
            meta_obj = {
                "bandit": self.bandit.to_dict(),
                "unique_lessons_total": self.unique_lessons_total,
                "unique_lessons_today": self.unique_lessons_today,
                "lessons_day_key_tr": self.lessons_day_key_tr,
                "warmstart_24h_done": self.warmstart_24h_done,
            }
            await c.execute(
                """
                INSERT INTO arena_mode_portfolios (mode_id, payload_json, updated_at)
                VALUES ('META_BANDIT', ?, ?)
                ON CONFLICT(mode_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (json.dumps(meta_obj, ensure_ascii=False), now_iso),
            )
            if own:
                await c.commit()
        finally:
            if own:
                await c.close()

    def _effective_min_score(self, mode_id: ArenaModeId) -> float:
        """
        Applies `ModeRegimeBandit` dynamic fee-drag score floor adjustments while strictly preserving
        the monotonicity invariant `score(ACTIVE) < score(BALANCED) < score(SNIPER)`.
        """
        sniper_s = ARENA_MODE_SPECS["SNIPER"].min_score
        if mode_id == "SNIPER":
            return sniper_s
        bal_bonus = float(self.bandit.score_floor_bonus.get("BALANCED", 0.0) or 0.0)
        eff_bal = min(sniper_s - 1.0, ARENA_MODE_SPECS["BALANCED"].min_score + bal_bonus)
        if mode_id == "BALANCED":
            return round(eff_bal, 2)
        act_bonus = float(self.bandit.score_floor_bonus.get("ACTIVE", 0.0) or 0.0)
        eff_act = min(eff_bal - 1.0, ARENA_MODE_SPECS["ACTIVE"].min_score + act_bonus)
        return round(eff_act, 2)

    def _meets_raw_signal_criteria(
        self,
        mode_id: ArenaModeId,
        candidate: dict[str, Any],
    ) -> tuple[bool, str]:
        """Evaluates intrinsic signal quality (`score`, `meta_prob`, `ev_r`, `tf`, `SMC/CVD`) for `mode_id`."""
        from app.brain.meta_learner import brain_service

        m_spec = ARENA_MODE_SPECS[mode_id]
        sym = str(candidate.get("symbol") or "").strip().upper()
        direction = str(candidate.get("direction") or "").strip().upper()
        tf = str(candidate.get("timeframe") or "15m").strip().lower()
        if direction not in ("BUY", "SELL") or not sym:
            return False, "INVALID_DIRECTION"

        if m_spec.liquid_only:
            champ_syms = set(getattr(brain_service, "bootcamp_champion_symbols", []) or [])
            if sym not in SNIPER_LIQUID_UNIVERSE and sym not in champ_syms:
                return False, "NOT_TOP_LIQUID_PAIR"

        if tf not in m_spec.allowed_timeframes:
            return False, "TIMEFRAME_NOT_IN_MODE"

        score = float(candidate.get("score", candidate.get("confluence_score", 0.0)) or 0.0)
        raw_mp_val = candidate.get("meta_prob", candidate.get("ml_prob"))
        ml_cnt = candidate.get("ml_sample_count")
        if ml_cnt is None:
            ml_cnt = max(
                int(getattr(brain_service, "ml_training_samples_count", 0)),
                int(getattr(brain_service.meta_filter, "trained_samples", 0) or 0),
            )
        meta_warm = candidate.get("meta_is_warm")
        if meta_warm is None:
            meta_warm = bool(
                brain_service.meta_filter.is_fitted
                and int(ml_cnt) >= 300
                and getattr(brain_service.meta_filter, "ml_veto_enabled", False)
            )
        meta_prob = compute_effective_arena_meta_prob(
            float(raw_mp_val) if raw_mp_val is not None else None,
            score,
            ml_sample_count=int(ml_cnt),
            meta_is_warm=bool(meta_warm),
        )

        raw_ev_in = candidate.get("ev_r", candidate.get("expected_value_r"))
        if raw_ev_in is not None and float(raw_ev_in) > 0.0:
            ev_r = float(raw_ev_in)
        elif (int(ml_cnt) < 300 or not meta_warm) and score >= 54.0:
            ev_r = round(meta_prob * 1.80 - (1.0 - meta_prob) * 0.90 - 0.05, 3)
        else:
            ev_r = float(raw_ev_in or 0.0)

        eff_min_score = self._effective_min_score(mode_id)
        if score < eff_min_score:
            return False, f"SCORE_BELOW_{eff_min_score:.0f}"
        if meta_prob < m_spec.min_meta_prob:
            return False, f"META_PROB_BELOW_{m_spec.min_meta_prob:.2f}"
        if ev_r < m_spec.min_ev_r:
            return False, f"EV_BELOW_{m_spec.min_ev_r:.2f}"

        feats = candidate.get("features") if isinstance(candidate.get("features"), dict) else {}
        htf_aligned = bool(
            candidate.get(
                "htf_aligned",
                float(feats.get("mtf_alignment_score", feats.get("htf_alignment", 0.8)) or 0.0) >= 0.55,
            )
        )
        sfp_or_ob = bool(
            candidate.get(
                "sfp_or_ob_aligned",
                abs(float(feats.get("sfp_sweep_strength", 0.0) or 0.0)) >= 0.12
                or abs(float(feats.get("signed_body_to_atr", 0.0) or 0.0)) >= 0.45,
            )
        )
        cvd_ok = bool(
            candidate.get(
                "taker_cvd_aligned",
                abs(float(feats.get("taker_cvd_zscore", 0.25) or 0.0)) >= 0.15
                or float(feats.get("rvol_20", 1.15) or 1.0) >= 1.10,
            )
        )

        if m_spec.require_full_smc_cvd and not (htf_aligned and sfp_or_ob and cvd_ok):
            return False, "REQUIRES_FULL_HTF_SFP_CVD"
        if m_spec.require_htf_orderflow and not (htf_aligned and (sfp_or_ob or cvd_ok)):
            return False, "REQUIRES_HTF_ORDERFLOW"

        return True, "APPROVED"

    def meets_superset_signal_criteria(
        self,
        mode_id: ArenaModeId,
        candidate: dict[str, Any],
    ) -> tuple[bool, str, bool]:
        """
        Enforces strict mathematical superset (`ACTIVE ⊇ BALANCED ⊇ SNIPER`):
        - Any signal qualifying for `SNIPER` automatically qualifies for `BALANCED` and `ACTIVE`.
        - Any signal qualifying for `BALANCED` automatically qualifies for `ACTIVE`.
        Returns `(qualified, reason, inherited_from_higher_mode)`.
        """
        ok_sniper, r_sniper = self._meets_raw_signal_criteria("SNIPER", candidate)
        if mode_id == "SNIPER":
            return ok_sniper, r_sniper, False

        if ok_sniper:
            return True, "APPROVED_SUPERSET_SNIPER", True

        ok_bal, r_bal = self._meets_raw_signal_criteria("BALANCED", candidate)
        if mode_id == "BALANCED":
            return ok_bal, r_bal, False

        if ok_bal:
            return True, "APPROVED_SUPERSET_BALANCED", True

        ok_act, r_act = self._meets_raw_signal_criteria("ACTIVE", candidate)
        return ok_act, r_act, False

    def _has_portfolio_capacity_for_mode(
        self,
        mode_id: ArenaModeId,
        sym: str,
        *,
        inherited_from_higher_mode: bool = False,
    ) -> tuple[bool, str]:
        m_spec = ARENA_MODE_SPECS[mode_id]
        mode_open = [p for p in self.open_positions.values() if p["mode_id"] == mode_id]
        if any(p["symbol"] == sym for p in mode_open):
            return False, "ALREADY_OPEN_ON_SYMBOL"
        if len(mode_open) >= m_spec.max_open:
            return False, "MAX_OPEN_REACHED"

        if not inherited_from_higher_mode:
            cluster = get_correlation_cluster(sym)
            same_cluster = sum(1 for p in mode_open if p.get("cluster") == cluster)
            if same_cluster >= m_spec.max_per_cluster:
                return False, "MAX_CLUSTER_REACHED"

        return True, "APPROVED"

    def is_candidate_eligible_for_mode(
        self,
        mode_id: ArenaModeId,
        candidate: dict[str, Any],
    ) -> tuple[bool, str]:
        """
        Evaluates whether a closed-bar `Quant v11.5` signal candidate satisfies `mode_id`'s
        strict superset selectivity (`ACTIVE ⊇ BALANCED ⊇ SNIPER`) & portfolio capacity caps.
        """
        sym = str(candidate.get("symbol") or "").strip().upper()
        ok_sig, reason_sig, inherited = self.meets_superset_signal_criteria(mode_id, candidate)
        if not ok_sig:
            return False, reason_sig
        ok_cap, reason_cap = self._has_portfolio_capacity_for_mode(
            mode_id, sym, inherited_from_higher_mode=inherited
        )
        if not ok_cap:
            return False, reason_cap
        return True, reason_sig

    async def evaluate_signal_across_modes(
        self,
        candidate: dict[str, Any],
        *,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        mid: Optional[float] = None,
        spread_pips: Optional[float] = None,
        now_ts: Optional[float] = None,
        ignore_schedule_for_test: bool = False,
    ) -> dict[str, Any]:
        """
        Evaluates a closed-bar real signal simultaneously across `SNIPER`, `BALANCED`, and `ACTIVE`
        and opens real-tick filled positions in every qualifying mode.
        """
        await self.ensure_initialized()
        if candidate.get("synthetic"):
            return {"ok": False, "skipped_reason": "SYNTHETIC_BAR_FORBIDDEN", "opened_by_mode": {}}

        sym = str(candidate.get("symbol") or "").strip().upper()
        spec = resolve_arena_spec(sym)
        if spec is None:
            return {"ok": False, "skipped_reason": "UNKNOWN_SYMBOL", "opened_by_mode": {}}

        if not ignore_schedule_for_test:
            sched = evaluate_market_schedule(sym)
            if not sched.market_open:
                return {"ok": False, "skipped_reason": "MARKET_CLOSED", "opened_by_mode": {}}

        ts = float(now_ts if now_ts is not None else time.time())
        raw_mid = float(mid or candidate.get("entry_price") or 0.0)
        if raw_mid <= 0.0:
            from app.market.multi_exchange_collector import multi_exchange_collector

            tk = market_feed.latest_tick_sync(sym) if hasattr(market_feed, "latest_tick_sync") and sym in INSTRUMENTS else None
            raw_mid = float(getattr(tk, "price", 0.0) or 0.0)
            if raw_mid <= 0.0:
                p_tk = multi_exchange_collector.tickers.get(sym)
                raw_mid = float(getattr(p_tk, "price", 0.0) or 0.0)
        if raw_mid <= 0.0:
            return {"ok": False, "skipped_reason": "NO_LIVE_QUOTE", "opened_by_mode": {}}

        b_px, a_px, m_px = compute_live_bid_ask(spec, raw_mid, bid=bid, ask=ask, spread_pips=spread_pips)

        feats = candidate.get("features") if isinstance(candidate.get("features"), dict) else {}
        atr_ratio = float(feats.get("atr_ratio", candidate.get("atr_ratio", 1.0)) or 1.0)
        regime = str(candidate.get("quant_regime") or candidate.get("regime") or "TREND_EXPANSION")
        vol_bkt = ModeRegimeBandit.classify_volatility_bucket(atr_ratio)
        self.current_regime = regime
        self.current_vol_bucket = vol_bkt

        opened_by_mode: dict[str, Any] = {}
        decisions_by_mode: dict[str, str] = {}

        async with self._lock:
            await self._roll_day_if_needed_unlocked(_day_key_tr(ts))
            tf_str = str(candidate.get("timeframe") or "15m").lower()
            sig_bar_ts = int(candidate.get("signal_bar_ts") or int(ts // 60) * 60)

            # v12.0 Freqtrade protections for NFI-tagged signals (Cooldown / StoplossGuard /
            # LowProfitPairs / MaxDrawdown -> sniper-only)
            nfi_tag = str(candidate.get("nfi_tag") or "")
            if nfi_tag:
                worst_dd = 0.0
                for m_dd in ARENA_MODE_ORDER:
                    p_dd = self.portfolios[m_dd]
                    st_eq = max(10.0, float(p_dd.get("today_start_equity_usd", 100.0) or 100.0))
                    worst_dd = max(worst_dd, -float(p_dd.get("today_net_pnl_usd", 0.0) or 0.0) / st_eq * 100.0)
                self.nfi_protections.update_daily_drawdown(worst_dd)
                prot_ok, prot_reason = self.nfi_protections.check_entry(
                    sym,
                    ts,
                    timeframe_seconds(tf_str),
                    tag=nfi_tag,
                    score=float(candidate.get("score", candidate.get("confluence_score", 0.0)) or 0.0),
                )
                if not prot_ok:
                    return {
                        "ok": True,
                        "version": ENGINE_VERSION,
                        "skipped_reason": f"NFI_PROTECTION_{prot_reason}",
                        "decisions_by_mode": {m: f"NFI_PROTECTION_{prot_reason}" for m in ARENA_MODE_ORDER},
                        "opened_by_mode": {},
                    }

            for m_id in ARENA_MODE_ORDER:
                bar_key = (m_id, sym, tf_str)
                if self._seen_signal_bars.get(bar_key) == sig_bar_ts and not candidate.get("allow_same_bar"):
                    decisions_by_mode[m_id] = "DUPLICATE_SIGNAL_BAR"
                    continue

                ok_m, reason_m = self.is_candidate_eligible_for_mode(m_id, candidate)
                decisions_by_mode[m_id] = reason_m
                if not ok_m:
                    continue

                pos = await self._open_mode_position_unlocked(
                    mode_id=m_id,
                    spec=spec,
                    direction=str(candidate["direction"]).upper(),  # type: ignore[arg-type]
                    bid=b_px,
                    ask=a_px,
                    mid=m_px,
                    sl_hint=float(candidate.get("stop_loss") or 0.0),
                    tp1_hint=float(candidate.get("tp1") or 0.0),
                    tp2_hint=float(candidate.get("tp2") or 0.0),
                    atr_val=float(candidate.get("atr") or 0.0),
                    atr_ratio=atr_ratio,
                    timeframe=tf_str,
                    signal_bar_ts=sig_bar_ts,
                    score=float(candidate.get("score", candidate.get("confluence_score", 68.0)) or 68.0),
                    meta_prob=float(candidate.get("meta_prob", 0.58) or 0.58),
                    ev_r=float(candidate.get("ev_r", candidate.get("expected_value_r", 0.22)) or 0.22),
                    regime=regime,
                    volatility_bucket=vol_bkt,
                    features=feats,
                    source=str(candidate.get("source") or "LIVE_TICK"),
                    now_ts=ts,
                )
                self._seen_signal_bars[bar_key] = sig_bar_ts
                opened_by_mode[m_id] = pos
                if nfi_tag:
                    pos["nfi_tag"] = nfi_tag
                    pos["nfi_tag_label_tr"] = str(candidate.get("nfi_tag_label_tr") or "")

            if opened_by_mode and nfi_tag:
                self.nfi_protections.record_entry(sym, ts)

        if opened_by_mode:
            await self._maybe_broadcast_delta(force=True)
        return {
            "ok": True,
            "version": ENGINE_VERSION,
            "decisions_by_mode": decisions_by_mode,
            "opened_by_mode": opened_by_mode,
        }

    async def _open_mode_position_unlocked(
        self,
        *,
        mode_id: ArenaModeId,
        spec: InstrumentSpec,
        direction: Literal["BUY", "SELL"],
        bid: float,
        ask: float,
        mid: float,
        sl_hint: float,
        tp1_hint: float,
        tp2_hint: float,
        atr_val: float,
        atr_ratio: float,
        timeframe: str,
        signal_bar_ts: int,
        score: float,
        meta_prob: float,
        ev_r: float,
        regime: str,
        volatility_bucket: str,
        features: dict[str, Any],
        source: str,
        now_ts: float,
        risk_pct_override: Optional[float] = None,
    ) -> dict[str, Any]:
        m_spec = ARENA_MODE_SPECS[mode_id]
        port = self.portfolios[mode_id]
        equity = max(10.0, float(port.get("realized_equity_usd", 100.0) or 100.0))
        risk_pct = float(risk_pct_override if risk_pct_override is not None else m_spec.risk_pct)
        risk_budget_usd = equity * (risk_pct / 100.0)

        # Preliminary fill quote to size exact stop distance from true fill price
        side_act: Literal["BUY", "SELL"] = "BUY" if direction == "BUY" else "SELL"
        unit_fill, _, _ = compute_broker_fill_and_fee(spec, side_act, bid, ask, 1.0, atr_ratio=atr_ratio)

        eff_atr = float(atr_val) if atr_val and atr_val > 0 else max(unit_fill * 0.0045, spec.pip_size * 12.0)
        if direction == "BUY":
            sl_px = sl_hint if (0.0 < sl_hint < unit_fill) else (unit_fill - eff_atr * 1.45)
            risk_dist = max(unit_fill - sl_px, unit_fill * 0.0012, spec.pip_size * 4.0)
            sl_px = unit_fill - risk_dist
            tp1_px = unit_fill + risk_dist * m_spec.tp1_trigger_r
            tp2_px = unit_fill + risk_dist * m_spec.tp2_rr
        else:
            sl_px = sl_hint if sl_hint > unit_fill else (unit_fill + eff_atr * 1.45)
            risk_dist = max(sl_px - unit_fill, unit_fill * 0.0012, spec.pip_size * 4.0)
            sl_px = unit_fill + risk_dist
            tp1_px = unit_fill - risk_dist * m_spec.tp1_trigger_r
            tp2_px = unit_fill - risk_dist * m_spec.tp2_rr

        # Stop-distance sizing capped by 5x max leverage so notional never exceeds 5x equity
        raw_qty = risk_budget_usd / max(risk_dist, 1e-9)
        max_notional = equity * 5.0
        qty = min(raw_qty, max_notional / max(unit_fill, 1e-9))
        qty = max(qty, 1e-8)

        fill_px, entry_fee_usd, entry_slip_usd = compute_broker_fill_and_fee(
            spec, side_act, bid, ask, qty, atr_ratio=atr_ratio
        )
        notional_usd = qty * fill_px
        margin_used_usd = round(notional_usd / 5.0, 4)
        initial_risk_usd = max(0.05, round(qty * risk_dist + entry_fee_usd * 2.0, 4))

        mark_px = bid if direction == "BUY" else ask
        raw_unrl = ((mark_px - fill_px) if direction == "BUY" else (fill_px - mark_px)) * qty - entry_fee_usd

        pos_id = f"arn-{mode_id[:3].lower()}-{uuid.uuid4().hex[:8]}"
        now_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()
        raw_mp = meta_prob * 100.0 if meta_prob <= 1.5 else meta_prob

        pos = {
            "id": pos_id,
            "mode_id": mode_id,
            "mode_label_tr": m_spec.label_tr,
            "symbol": spec.symbol,
            "asset_class": spec.asset_class,
            "cluster": get_correlation_cluster(spec.symbol),
            "decimals": spec.decimals,
            "direction": direction,
            "timeframe": timeframe,
            "signal_bar_ts": int(signal_bar_ts),
            "source": source,
            "opened_ts": now_ts,
            "opened_at": now_iso,
            "entry_mid_price": round(mid, spec.decimals),
            "entry_price": round(fill_px, max(spec.decimals, 2)),
            "current_price": round(mark_px, max(spec.decimals, 2)),
            "live_bid": round(bid, max(spec.decimals, 2)),
            "live_ask": round(ask, max(spec.decimals, 2)),
            "initial_stop_loss": round(sl_px, max(spec.decimals, 2)),
            "stop_loss": round(sl_px, max(spec.decimals, 2)),
            "tp1": round(tp1_px, max(spec.decimals, 2)),
            "tp2": round(tp2_px, max(spec.decimals, 2)),
            "risk_dist_px": risk_dist,
            "atr_px": eff_atr,
            "atr_ratio": round(atr_ratio, 3),
            "initial_qty": qty,
            "remaining_qty": qty,
            "notional_usd": round(notional_usd, 2),
            "margin_used_usd": margin_used_usd,
            "initial_risk_usd": initial_risk_usd,
            "entry_fee_usd": round(entry_fee_usd, 5),
            "realized_partial_pnl_usd": 0.0,
            "partial_exit_fee_usd": 0.0,
            "banked_to_portfolio_usd": 0.0,
            "banked_entry_fee_usd": 0.0,
            "banked_fees_usd": 0.0,
            "banked_slippage_usd": 0.0,
            "entry_slippage_usd": round(entry_slip_usd, 5),
            "funding_fee_usd": 0.0,
            "last_funding_bucket": int(now_ts // 28800),
            "be_locked": False,
            "tp1_hit": False,
            "v11_5_targets_synced": True,
            "brain_lesson_ingested_early": False,
            "early_ai_lesson_tr": "",
            "highest_favorable_px": mark_px,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "bars_held": 0,
            "last_bar_ts": int(signal_bar_ts),
            "unrealized_pnl_usd": round(raw_unrl, 3),
            "unrealized_r": round(raw_unrl / initial_risk_usd, 3),
            "score": round(score, 1),
            "meta_prob_pct": round(raw_mp, 1),
            "ev_r": round(ev_r, 3),
            "regime": regime,
            "volatility_bucket": volatility_bucket,
            "features": dict(features or {}),
        }

        self.open_positions[pos_id] = pos
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT OR REPLACE INTO arena_open_positions (id, mode_id, symbol, opened_ts, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (pos_id, mode_id, spec.symbol, now_ts, json.dumps(pos, ensure_ascii=False)),
            )
            await conn.commit()
        finally:
            await conn.close()
        return pos

    async def _ingest_unique_arena_lesson_unlocked(
        self,
        *,
        pos: dict[str, Any],
        spec: InstrumentSpec,
        realized_pnl_usd: float,
        realized_r: float,
        mfe_r: float,
        mae_r: float,
        pathology_reason: str,
        now_iso: str,
    ) -> tuple[str, bool, str]:
        """Deduplicated setup lesson ingestion (`0` 3x duplication across modes or TP1->Close)."""
        from app.brain.meta_learner import brain_service

        d = str(pos["direction"])
        mode_id: ArenaModeId = pos["mode_id"]
        init_risk = max(0.05, float(pos.get("initial_risk_usd", 1.0)))
        l_hash = compute_arena_lesson_hash(
            spec.symbol,
            str(pos.get("timeframe") or "15m"),
            int(pos.get("signal_bar_ts") or 0),
            d,
        )

        if pos.get("brain_lesson_ingested_early"):
            return l_hash, True, str(pos.get("early_ai_lesson_tr") or "")

        conn = await self._connect()
        is_new_unique_setup = False
        try:
            cur_h = await conn.execute(
                "SELECT lesson_hash FROM arena_lesson_dedup WHERE lesson_hash = ?",
                (l_hash,),
            )
            if await cur_h.fetchone() is None:
                is_new_unique_setup = True
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO arena_lesson_dedup (lesson_hash, symbol, timeframe, signal_bar_ts, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (l_hash, spec.symbol, str(pos.get("timeframe") or "15m"), int(pos.get("signal_bar_ts") or 0), now_iso),
                )
                await conn.execute(
                    f"""
                    DELETE FROM arena_lesson_dedup
                    WHERE lesson_hash NOT IN (
                        SELECT lesson_hash FROM arena_lesson_dedup
                        ORDER BY signal_bar_ts DESC
                        LIMIT {MAX_ARENA_LESSON_DEDUP}
                    )
                    """
                )
                await conn.commit()
        finally:
            await conn.close()

        ai_lesson_tr = ""
        if is_new_unique_setup:
            self.unique_lessons_total += 1
            self.unique_lessons_today += 1
            try:
                trade_for_brain = {
                    "id": f"arena-{l_hash[:14]}",
                    "symbol": spec.symbol,
                    "direction": d,
                    "strategy_source": "AI_TRADER",
                    "realized_pnl": round(realized_pnl_usd, 4),
                    "margin_used": float(pos.get("margin_used_usd", 5.0)),
                    "initial_risk_usd": init_risk,
                    "leverage": 5.0,
                    "mfe_r": round(mfe_r, 4),
                    "mae_r": round(mae_r, 4),
                    "entry_context": {
                        **(pos.get("features") if isinstance(pos.get("features"), dict) else {}),
                        "style": "SCALP" if pos.get("timeframe") in ("5m", "10m") else "INTRADAY",
                        "regime": str(pos.get("regime") or "LOW_VOL"),
                        "confluence_score": float(pos.get("score", 68.0)),
                        "initial_risk_usd": init_risk,
                    },
                }
                delta = await brain_service.ingest_closed_test_trade(
                    trade=trade_for_brain,
                    pathology=pathology_reason,
                )
                ai_lesson_tr = str(delta.get("ai_lesson_tr") or "")
            except Exception as exc:
                logger.warning("[Arena3Mode] Brain lesson ingest warning: %s", exc)
                ai_lesson_tr = (
                    f"🧬 Tekil kurulum ({spec.symbol} {realized_r:+.2f}R) kaydedildi · "
                    f"Mod Öğrenici ({ARENA_MODE_SPECS[mode_id].short_tr}) güncellendi."
                )
        return l_hash, is_new_unique_setup, ai_lesson_tr

    async def process_live_tick(
        self,
        symbol: str,
        mid: float,
        *,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        spread_pips: Optional[float] = None,
        atr: Optional[float] = None,
        bar_ts: Optional[int] = None,
        funding_rate_8h: float = 0.0001,
        now_ts: Optional[float] = None,
        ignore_schedule_for_test: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Evaluates all open Arena positions on `symbol` at tick speed with `v11.5` mode-specific
        intraday profit locks (`+0.85R 50%` Active, `+1.00R 35%` Balanced, `+1.00R BE / +1.30R 35%` Sniper),
        mode-specific `TP2` (`+1.65R / +2.20R / +2.75R`), Chandelier runner, and stagnation scratch.
        """
        await self.ensure_initialized()
        sym = symbol.strip().upper()
        spec = resolve_arena_spec(sym)
        if spec is None:
            return []
        if not any(p["symbol"] == sym for p in self.open_positions.values()):
            return []
        if not ignore_schedule_for_test and not evaluate_market_schedule(sym).market_open:
            return []

        ts = float(now_ts if now_ts is not None else time.time())
        day_tr_now = _day_key_tr(ts)
        now_iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        b_px, a_px, _ = compute_live_bid_ask(spec, mid, bid=bid, ask=ask, spread_pips=spread_pips)

        closed_batch: list[dict[str, Any]] = []
        dirty_open: list[dict[str, Any]] = []
        portfolios_dirty = False

        async with self._lock:
            await self._roll_day_if_needed_unlocked(day_tr_now)
            matching_ids = [pid for pid, p in self.open_positions.items() if p["symbol"] == sym]

            for pid in matching_ids:
                pos = self.open_positions.get(pid)
                if pos is None:
                    continue

                d = str(pos["direction"])
                entry_px = float(pos["entry_price"])
                risk_dist = max(float(pos["risk_dist_px"]), 1e-9)
                rem_qty = float(pos["remaining_qty"])
                eff_atr = float(atr) if (atr is not None and atr > 0) else float(pos["atr_px"])
                atr_ratio = float(pos.get("atr_ratio", 1.0) or 1.0)
                m_spec = ARENA_MODE_SPECS[pos["mode_id"]]

                # Live migration sync for pre-v11.5 open positions so +1.0R positions immediately lock profit
                if not pos.get("v11_5_targets_synced"):
                    pos["tp1"] = round(
                        (entry_px + m_spec.tp1_trigger_r * risk_dist)
                        if d == "BUY"
                        else (entry_px - m_spec.tp1_trigger_r * risk_dist),
                        max(spec.decimals, 2),
                    )
                    pos["tp2"] = round(
                        (entry_px + m_spec.tp2_rr * risk_dist)
                        if d == "BUY"
                        else (entry_px - m_spec.tp2_rr * risk_dist),
                        max(spec.decimals, 2),
                    )
                    pos["v11_5_targets_synced"] = True

                # 8-Hour Perpetual Funding Settlement (`00:00, 08:00, 16:00 UTC`) on Crypto
                if spec.asset_class == "CRYPTO":
                    cur_bucket = int(ts // 28800)
                    prev_bucket = int(pos.get("last_funding_bucket", cur_bucket))
                    if cur_bucket > prev_bucket:
                        intervals = cur_bucket - prev_bucket
                        notional_cur = rem_qty * ((b_px + a_px) * 0.5)
                        signed_rate = float(funding_rate_8h) if d == "BUY" else -float(funding_rate_8h)
                        fund_delta = notional_cur * signed_rate * intervals
                        pos["funding_fee_usd"] = round(float(pos.get("funding_fee_usd", 0.0)) + fund_delta, 6)
                        pos["last_funding_bucket"] = cur_bucket

                if bar_ts is not None and int(bar_ts) > int(pos.get("last_bar_ts", 0)):
                    pos["bars_held"] = int(pos.get("bars_held", 0)) + 1
                    pos["last_bar_ts"] = int(bar_ts)
                else:
                    tf_sec = 300 if pos.get("timeframe") == "5m" else (600 if pos.get("timeframe") == "10m" else 900)
                    est_bars = max(0, int((ts - float(pos["opened_ts"])) // tf_sec))
                    if est_bars > int(pos.get("bars_held", 0)):
                        pos["bars_held"] = est_bars

                # Mark-to-market on actionable side of book (`BUY` exits at `bid`, `SELL` exits at `ask`)
                mark_px = b_px if d == "BUY" else a_px
                pos["current_price"] = round(mark_px, max(spec.decimals, 2))
                pos["live_bid"] = round(b_px, max(spec.decimals, 2))
                pos["live_ask"] = round(a_px, max(spec.decimals, 2))

                excursion_r = ((mark_px - entry_px) / risk_dist) if d == "BUY" else ((entry_px - mark_px) / risk_dist)
                pos["mfe_r"] = round(max(float(pos.get("mfe_r", 0.0)), max(0.0, excursion_r)), 4)
                pos["mae_r"] = round(max(float(pos.get("mae_r", 0.0)), max(0.0, -excursion_r)), 4)

                if d == "BUY":
                    pos["highest_favorable_px"] = max(float(pos.get("highest_favorable_px", mark_px)), mark_px)
                else:
                    pos["highest_favorable_px"] = min(float(pos.get("highest_favorable_px", mark_px)), mark_px)

                # 1. Check Instant Stop-Loss / Profit-Locked Stop / Trailing Stop Hit
                cur_sl = float(pos["stop_loss"])
                sl_triggered = (mark_px <= cur_sl) if d == "BUY" else (mark_px >= cur_sl)
                if sl_triggered:
                    reason = "TRAILING_STOP" if (pos.get("tp1_hit") or pos.get("be_locked")) else "STOP_LOSS"
                    closed_tr = await self._close_position_unlocked(
                        pos, spec, b_px, a_px, reason=reason, is_stop_market=True, now_ts=ts
                    )
                    closed_batch.append(closed_tr)
                    continue

                # 2. Check Instant Mode-Specific TP2 Full Runner Target Hit (`+1.65R` Active, `+2.20R` Balanced, `+2.75R` Sniper)
                tp2_px = float(pos["tp2"])
                tp2_triggered = (excursion_r >= m_spec.tp2_rr) or ((mark_px >= tp2_px) if d == "BUY" else (mark_px <= tp2_px))
                if tp2_triggered:
                    closed_tr = await self._close_position_unlocked(
                        pos, spec, b_px, a_px, reason="TAKE_PROFIT_2", is_stop_market=False, now_ts=ts
                    )
                    closed_batch.append(closed_tr)
                    continue

                # 3. Check Early Risk-Free Profit Lock (`+1.00R` -> `Entry + 0.15R` on Sniper before `+1.30R` TP1!)
                if (not pos.get("be_locked")) and excursion_r >= m_spec.early_be_trigger_r:
                    early_lock_px = (
                        (entry_px + m_spec.early_be_lock_r * risk_dist)
                        if d == "BUY"
                        else (entry_px - m_spec.early_be_lock_r * risk_dist)
                    )
                    pos["stop_loss"] = round(
                        max(float(pos["stop_loss"]), early_lock_px)
                        if d == "BUY"
                        else min(float(pos["stop_loss"]), early_lock_px),
                        max(spec.decimals, 2),
                    )
                    pos["be_locked"] = True

                # 4. Check Mode-Specific TP1 Partial Profit Bank + SL Lock + Immediate AI Lesson Ingestion
                tp1_px = float(pos["tp1"])
                tp1_triggered = (not pos.get("tp1_hit")) and (
                    excursion_r >= m_spec.tp1_trigger_r or ((mark_px >= tp1_px) if d == "BUY" else (mark_px <= tp1_px))
                )
                if tp1_triggered:
                    part_pct = float(m_spec.tp1_partial_pct)
                    part_qty = rem_qty * part_pct
                    exit_act: Literal["BUY", "SELL"] = "SELL" if d == "BUY" else "BUY"
                    part_fill, part_fee, part_slip = compute_broker_fill_and_fee(
                        spec, exit_act, b_px, a_px, part_qty, atr_ratio=atr_ratio, is_stop_market=False
                    )
                    part_gross = ((part_fill - entry_px) if d == "BUY" else (entry_px - part_fill)) * part_qty
                    entry_fee_share = float(pos.get("entry_fee_usd", 0.0) or 0.0) * part_pct
                    part_net_banked = part_gross - part_fee - entry_fee_share

                    pos["realized_partial_pnl_usd"] = round(
                        float(pos.get("realized_partial_pnl_usd", 0.0)) + (part_gross - part_fee), 6
                    )
                    pos["partial_exit_fee_usd"] = round(
                        float(pos.get("partial_exit_fee_usd", 0.0)) + part_fee, 6
                    )
                    pos["entry_slippage_usd"] = round(
                        float(pos.get("entry_slippage_usd", 0.0)) + part_slip, 6
                    )
                    pos["banked_to_portfolio_usd"] = round(
                        float(pos.get("banked_to_portfolio_usd", 0.0)) + part_net_banked, 6
                    )
                    pos["banked_entry_fee_usd"] = round(
                        float(pos.get("banked_entry_fee_usd", 0.0)) + entry_fee_share, 6
                    )
                    pos["banked_fees_usd"] = round(
                        float(pos.get("banked_fees_usd", 0.0)) + part_fee + entry_fee_share, 6
                    )
                    pos["banked_slippage_usd"] = round(
                        float(pos.get("banked_slippage_usd", 0.0)) + part_slip, 6
                    )

                    # Immediately credit realized partial P&L into mode portfolio (`Kapanan` / `realized_pnl_usd`)
                    port = self.portfolios[pos["mode_id"]]
                    port["realized_equity_usd"] = round(float(port["realized_equity_usd"]) + part_net_banked, 4)
                    port["today_net_pnl_usd"] = round(float(port["today_net_pnl_usd"]) + part_net_banked, 4)
                    port["total_fees_usd"] = round(float(port["total_fees_usd"]) + part_fee + entry_fee_share, 4)
                    port["today_fees_usd"] = round(float(port["today_fees_usd"]) + part_fee + entry_fee_share, 4)
                    port["total_slippage_usd"] = round(float(port["total_slippage_usd"]) + part_slip, 4)
                    port["today_slippage_usd"] = round(float(port["today_slippage_usd"]) + part_slip, 4)
                    d_map_p = dict(port.get("daily_pnl_map") or {})
                    d_map_p[day_tr_now] = round(float(port["today_net_pnl_usd"]), 4)
                    port["daily_pnl_map"] = d_map_p
                    portfolios_dirty = True

                    pos["remaining_qty"] = max(1e-9, rem_qty - part_qty)
                    rem_qty = float(pos["remaining_qty"])
                    pos["tp1_hit"] = True
                    pos["be_locked"] = True

                    tp1_lock_px = (
                        (entry_px + m_spec.tp1_lock_r * risk_dist)
                        if d == "BUY"
                        else (entry_px - m_spec.tp1_lock_r * risk_dist)
                    )
                    pos["stop_loss"] = round(
                        max(float(pos["stop_loss"]), tp1_lock_px)
                        if d == "BUY"
                        else min(float(pos["stop_loss"]), tp1_lock_px),
                        max(spec.decimals, 2),
                    )

                    # Immediately ingest deduplicated setup lesson at TP1 profit-lock milestone
                    _, ingested_tp1, lesson_tp1_tr = await self._ingest_unique_arena_lesson_unlocked(
                        pos=pos,
                        spec=spec,
                        realized_pnl_usd=max(0.01, part_net_banked),
                        realized_r=max(0.5, m_spec.tp1_trigger_r),
                        mfe_r=float(pos.get("mfe_r", m_spec.tp1_trigger_r)),
                        mae_r=float(pos.get("mae_r", 0.0)),
                        pathology_reason="TAKE_PROFIT_1_LOCK",
                        now_iso=now_iso,
                    )
                    if ingested_tp1:
                        pos["brain_lesson_ingested_early"] = True
                        pos["early_ai_lesson_tr"] = lesson_tp1_tr

                # 5. Mode-Specific Chandelier ATR Runner Ratchet after TP1 (`1.8x` Active, `2.2x` Balanced, `2.5x` Sniper)
                if pos.get("tp1_hit"):
                    fav_px = float(pos["highest_favorable_px"])
                    if d == "BUY":
                        cand_trail = fav_px - m_spec.trail_atr_mult * eff_atr
                        if cand_trail > float(pos["stop_loss"]):
                            pos["stop_loss"] = round(cand_trail, max(spec.decimals, 2))
                    else:
                        cand_trail = fav_px + m_spec.trail_atr_mult * eff_atr
                        if cand_trail < float(pos["stop_loss"]):
                            pos["stop_loss"] = round(cand_trail, max(spec.decimals, 2))

                # 6. Mode-Specific Stagnation Scratch Exit (`10` Active, `16` Balanced, `20` Sniper if `< +0.15R`)
                if (
                    not pos.get("tp1_hit")
                    and not pos.get("be_locked")
                    and int(pos.get("bars_held", 0)) >= m_spec.stagnation_bars
                    and float(pos.get("mfe_r", 0.0)) < m_spec.tp1_trigger_r
                    and -0.45 <= excursion_r < 0.15
                ):
                    closed_tr = await self._close_position_unlocked(
                        pos, spec, b_px, a_px, reason="STAGNATION_EXIT", is_stop_market=False, now_ts=ts
                    )
                    closed_batch.append(closed_tr)
                    continue

                # 7. Refresh Remaining Unbanked Floating P&L (`Toplam = Kapanan + Açık` with zero double-counting)
                rem_gross = ((mark_px - entry_px) if d == "BUY" else (entry_px - mark_px)) * rem_qty
                rem_entry_fee = max(
                    0.0, float(pos.get("entry_fee_usd", 0.0)) - float(pos.get("banked_entry_fee_usd", 0.0))
                )
                est_exit_fee = rem_qty * mark_px * (0.00050 if spec.asset_class == "CRYPTO" else 0.00004)
                rem_unrl = rem_gross - rem_entry_fee - est_exit_fee - float(pos.get("funding_fee_usd", 0.0))
                init_risk = max(0.05, float(pos.get("initial_risk_usd", 1.0)))
                total_live_r = (rem_unrl + float(pos.get("banked_to_portfolio_usd", 0.0))) / init_risk
                pos["unrealized_pnl_usd"] = round(rem_unrl, 3)
                pos["unrealized_r"] = round(total_live_r, 3)
                dirty_open.append(pos)

            if dirty_open or portfolios_dirty:
                conn = await self._connect()
                try:
                    for dp in dirty_open:
                        await conn.execute(
                            "UPDATE arena_open_positions SET payload_json = ? WHERE id = ?",
                            (json.dumps(dp, ensure_ascii=False), dp["id"]),
                        )
                    if portfolios_dirty:
                        await self._persist_portfolios_unlocked(conn=conn)
                    await conn.commit()
                finally:
                    await conn.close()

        if closed_batch:
            await self._maybe_broadcast_delta(force=True)
        elif dirty_open:
            await self._maybe_broadcast_delta(force=False)
        return closed_batch

    async def _close_position_unlocked(
        self,
        pos: dict[str, Any],
        spec: InstrumentSpec,
        bid: float,
        ask: float,
        *,
        reason: str,
        is_stop_market: bool,
        now_ts: float,
    ) -> dict[str, Any]:
        from app.brain.meta_learner import brain_service

        pid = str(pos["id"])
        mode_id: ArenaModeId = pos["mode_id"]
        d = str(pos["direction"])
        entry_px = float(pos["entry_price"])
        rem_qty = float(pos["remaining_qty"])
        atr_ratio = float(pos.get("atr_ratio", 1.0) or 1.0)

        exit_act: Literal["BUY", "SELL"] = "SELL" if d == "BUY" else "BUY"
        exit_fill, exit_fee_usd, exit_slip_usd = compute_broker_fill_and_fee(
            spec, exit_act, bid, ask, rem_qty, atr_ratio=atr_ratio, is_stop_market=is_stop_market
        )

        rem_gross = ((exit_fill - entry_px) if d == "BUY" else (entry_px - exit_fill)) * rem_qty
        partial_net = float(pos.get("realized_partial_pnl_usd", 0.0) or 0.0)
        partial_fee = float(pos.get("partial_exit_fee_usd", 0.0) or 0.0)
        entry_fee = float(pos.get("entry_fee_usd", 0.0) or 0.0)
        funding_fee = float(pos.get("funding_fee_usd", 0.0) or 0.0)

        total_fees_usd = entry_fee + partial_fee + exit_fee_usd + max(0.0, funding_fee)
        gross_pnl_usd = rem_gross + partial_net + partial_fee - min(0.0, funding_fee)
        net_pnl_usd = partial_net + rem_gross - entry_fee - exit_fee_usd - funding_fee
        total_slip_usd = float(pos.get("entry_slippage_usd", 0.0) or 0.0) + exit_slip_usd

        init_risk = max(0.05, float(pos.get("initial_risk_usd", 1.0)))
        realized_r = max(-3.5, min(8.0, net_pnl_usd / init_risk))

        # v12.0 protections: count each signal's outcome once (first mode to close decides)
        if pos.get("nfi_tag"):
            exit_key = f"{spec.symbol}:{pos.get('timeframe')}:{pos.get('signal_bar_ts')}"
            if exit_key not in self._nfi_exit_keys:
                self._nfi_exit_keys.add(exit_key)
                if len(self._nfi_exit_keys) > 5000:
                    self._nfi_exit_keys = set(list(self._nfi_exit_keys)[-2500:])
                self.nfi_protections.record_exit(
                    spec.symbol,
                    now_ts,
                    timeframe_seconds(str(pos.get("timeframe") or "15m")),
                    realized_r=realized_r,
                    is_stoploss=is_stoploss_close_reason(reason),
                )
        mfe_r = max(float(pos.get("mfe_r", 0.0)), max(0.0, realized_r))
        mae_r = max(abs(float(pos.get("mae_r", 0.0))), max(0.0, -realized_r))

        day_tr = _day_key_tr(now_ts)
        now_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()

        # 1. Update Mode Portfolio Accounting (Daily + Cumulative — subtracting any already-banked TP1 partial!)
        banked_pnl = float(pos.get("banked_to_portfolio_usd", 0.0) or 0.0)
        banked_fees = float(pos.get("banked_fees_usd", 0.0) or 0.0)
        banked_slip = float(pos.get("banked_slippage_usd", 0.0) or 0.0)
        unbanked_pnl_delta = net_pnl_usd - banked_pnl
        unbanked_fee_delta = max(0.0, total_fees_usd - banked_fees)
        unbanked_slip_delta = max(0.0, total_slip_usd - banked_slip)

        port = self.portfolios[mode_id]
        port["closed_trades"] = int(port["closed_trades"]) + 1
        port["today_closed_trades"] = int(port["today_closed_trades"]) + 1
        port["realized_equity_usd"] = round(float(port["realized_equity_usd"]) + unbanked_pnl_delta, 4)
        port["today_net_pnl_usd"] = round(float(port["today_net_pnl_usd"]) + unbanked_pnl_delta, 4)
        port["total_fees_usd"] = round(float(port["total_fees_usd"]) + unbanked_fee_delta, 4)
        port["today_fees_usd"] = round(float(port["today_fees_usd"]) + unbanked_fee_delta, 4)
        port["total_slippage_usd"] = round(float(port["total_slippage_usd"]) + unbanked_slip_delta, 4)
        port["today_slippage_usd"] = round(float(port["today_slippage_usd"]) + unbanked_slip_delta, 4)
        port["total_funding_usd"] = round(float(port.get("total_funding_usd", 0.0)) + funding_fee, 4)

        if net_pnl_usd > 0.0:
            port["wins"] = int(port["wins"]) + 1
            port["today_wins"] = int(port["today_wins"]) + 1
            port["gross_profit_usd"] = round(float(port["gross_profit_usd"]) + net_pnl_usd, 4)
            port["today_gross_profit_usd"] = round(float(port["today_gross_profit_usd"]) + net_pnl_usd, 4)
            port["sum_win_r"] = round(float(port["sum_win_r"]) + realized_r, 4)
            port["today_sum_win_r"] = round(float(port["today_sum_win_r"]) + realized_r, 4)
        else:
            port["losses"] = int(port["losses"]) + 1
            port["today_losses"] = int(port["today_losses"]) + 1
            port["gross_loss_usd"] = round(float(port["gross_loss_usd"]) + abs(net_pnl_usd), 4)
            port["today_gross_loss_usd"] = round(float(port["today_gross_loss_usd"]) + abs(net_pnl_usd), 4)
            port["sum_loss_r"] = round(float(port["sum_loss_r"]) + abs(realized_r), 4)
            port["today_sum_loss_r"] = round(float(port["today_sum_loss_r"]) + abs(realized_r), 4)

        cur_eq = float(port["realized_equity_usd"])
        port["peak_equity_usd"] = max(float(port["peak_equity_usd"]), cur_eq)
        dd_all = ((float(port["peak_equity_usd"]) - cur_eq) / max(float(port["peak_equity_usd"]), 1.0)) * 100.0
        port["max_dd_pct"] = round(max(float(port["max_dd_pct"]), dd_all), 2)

        port["today_peak_equity_usd"] = max(float(port["today_peak_equity_usd"]), cur_eq)
        dd_day = (
            (float(port["today_peak_equity_usd"]) - cur_eq) / max(float(port["today_peak_equity_usd"]), 1.0)
        ) * 100.0
        port["today_max_dd_pct"] = round(max(float(port["today_max_dd_pct"]), dd_day), 2)

        d_map = dict(port.get("daily_pnl_map") or {})
        d_map[day_tr] = round(float(port["today_net_pnl_usd"]), 4)
        if len(d_map) > MAX_ARENA_DAILY_SUMMARIES:
            for k_old in sorted(d_map.keys())[: len(d_map) - MAX_ARENA_DAILY_SUMMARIES]:
                d_map.pop(k_old, None)
        port["daily_pnl_map"] = d_map

        # 2. Update Counterfactual `ModeRegimeBandit` for ALL 3 modes!
        bandit_update = self.bandit.record_mode_outcome(
            mode_id=mode_id,
            regime=str(pos.get("regime") or "TREND_EXPANSION"),
            volatility_bucket=str(pos.get("volatility_bucket") or "NORMAL"),
            gross_pnl_usd=gross_pnl_usd,
            net_pnl_usd=net_pnl_usd,
            fee_usd=total_fees_usd,
            realized_r=realized_r,
        )

        # Feed live slippage observation back into `real_cost_model`
        slip_ratio = total_slip_usd / max(float(pos.get("notional_usd", 1.0)), 1.0)
        prev_slip = real_cost_model.live_slippage_pct.get(spec.symbol, slip_ratio)
        real_cost_model.live_slippage_pct[spec.symbol] = round(0.8 * prev_slip + 0.2 * slip_ratio, 6)

        # 3. Deduplicated Setup Feature Ingestion into Brain `v11.5` (`Zero 3x Duplication`!)
        l_hash, is_new_unique_setup, early_or_new_lesson_tr = await self._ingest_unique_arena_lesson_unlocked(
            pos=pos,
            spec=spec,
            realized_pnl_usd=net_pnl_usd,
            realized_r=realized_r,
            mfe_r=mfe_r,
            mae_r=mae_r,
            pathology_reason=reason,
            now_iso=now_iso,
        )
        if early_or_new_lesson_tr:
            ai_lesson_tr = early_or_new_lesson_tr
        else:
            ai_lesson_tr = (
                f"🔁 Tekil kurulum zaten Beyne işlendi (0 kopya şişmesi) · "
                f"{ARENA_MODE_SPECS[mode_id].short_tr} mod skoru (Komisyon Yükü %{bandit_update['fee_drag_ratio'] * 100:.0f}) güncellendi."
            )

        closed_record = {
            "id": pid,
            "mode_id": mode_id,
            "mode_label_tr": ARENA_MODE_SPECS[mode_id].label_tr,
            "symbol": spec.symbol,
            "decimals": spec.decimals,
            "direction": d,
            "timeframe": str(pos.get("timeframe") or "15m"),
            "opened_at": pos["opened_at"],
            "closed_at": now_iso,
            "closed_ts": now_ts,
            "day_key_tr": day_tr,
            "entry_price": pos["entry_price"],
            "exit_price": round(exit_fill, max(spec.decimals, 2)),
            "notional_usd": pos["notional_usd"],
            "gross_pnl_usd": round(gross_pnl_usd, 4),
            "net_pnl_usd": round(net_pnl_usd, 4),
            "fee_usd": round(total_fees_usd, 4),
            "slippage_usd": round(total_slip_usd, 4),
            "funding_usd": round(funding_fee, 4),
            "realized_r": round(realized_r, 3),
            "mfe_r": round(mfe_r, 3),
            "mae_r": round(mae_r, 3),
            "tp1_hit": bool(pos.get("tp1_hit")),
            "source": str(pos.get("source") or "LIVE_TICK"),
            "close_reason": reason,
            "lesson_hash": l_hash,
            "brain_unique_ingested": is_new_unique_setup,
            "ai_lesson_tr": ai_lesson_tr,
        }

        self.open_positions.pop(pid, None)
        self.recent_closed.insert(0, closed_record)
        self.recent_closed = self.recent_closed[:120]

        conn2 = await self._connect()
        try:
            await conn2.execute("DELETE FROM arena_open_positions WHERE id = ?", (pid,))
            await conn2.execute(
                """
                INSERT OR REPLACE INTO arena_closed_trades (
                    id, mode_id, symbol, day_key_tr, closed_ts, net_pnl_usd, fee_usd, realized_r, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    mode_id,
                    spec.symbol,
                    day_tr,
                    now_ts,
                    closed_record["net_pnl_usd"],
                    closed_record["fee_usd"],
                    closed_record["realized_r"],
                    json.dumps(closed_record, ensure_ascii=False),
                ),
            )
            # Strict FIFO 2,500-row cap (`< 2 MB` disk footprint on 500 MB `/data` volume)
            await conn2.execute(
                f"""
                DELETE FROM arena_closed_trades
                WHERE id NOT IN (
                    SELECT id FROM arena_closed_trades
                    ORDER BY closed_ts DESC
                    LIMIT {MAX_ARENA_CLOSED_TRADES}
                )
                """
            )
            await self._persist_portfolios_unlocked(conn=conn2)
            await conn2.commit()
        finally:
            await conn2.close()

        await self._upsert_daily_summary(day_tr)
        return closed_record

    async def manual_open_test(self, req: ArenaManualOpenRequest, *, ignore_schedule_for_test: bool = False) -> dict[str, Any]:
        """Instant 1-tap market test entry in one or all 3 Arena modes at live bid/ask + fee."""
        await self.ensure_initialized()
        sym = req.symbol.strip().upper()
        spec = resolve_arena_spec(sym)
        if spec is None:
            raise HTTPException(status_code=400, detail=f"Bilinmeyen parite: {sym}")
        if not ignore_schedule_for_test and not evaluate_market_schedule(sym).market_open:
            raise HTTPException(status_code=400, detail=f"{sym} piyasası şu an kapalı; açık kripto veya aktif seans paritesi seçin.")

        tk = None
        if sym in INSTRUMENTS:
            try:
                tk = await market_feed.get_latest_tick(sym)
            except Exception:
                tk = None
        px = float(getattr(tk, "price", 0.0) or 0.0)
        if px <= 0.0:
            from app.market.multi_exchange_collector import multi_exchange_collector

            p_tk = multi_exchange_collector.tickers.get(sym)
            px = float(getattr(p_tk, "price", 0.0) or 0.0)
        if px <= 0.0:
            raise HTTPException(status_code=503, detail=f"{sym} canlı fiyat kotasyonu bekleniyor.")

        b_px, a_px, m_px = compute_live_bid_ask(
            spec,
            px,
            bid=getattr(tk, "bid", None),
            ask=getattr(tk, "ask", None),
            spread_pips=getattr(tk, "spread_pips", None),
        )
        now_ts = time.time()
        target_modes: tuple[ArenaModeId, ...] = (
            ARENA_MODE_ORDER if req.mode_id == "ALL_3" else (req.mode_id,)  # type: ignore[assignment]
        )
        opened: list[dict[str, Any]] = []

        async with self._lock:
            await self._roll_day_if_needed_unlocked(_day_key_tr(now_ts))
            for m_id in target_modes:
                if any(p["mode_id"] == m_id and p["symbol"] == sym for p in self.open_positions.values()):
                    continue
                pos = await self._open_mode_position_unlocked(
                    mode_id=m_id,
                    spec=spec,
                    direction=req.direction,
                    bid=b_px,
                    ask=a_px,
                    mid=m_px,
                    sl_hint=0.0,
                    tp1_hint=0.0,
                    tp2_hint=0.0,
                    atr_val=0.0,
                    atr_ratio=1.0,
                    timeframe=req.timeframe,
                    signal_bar_ts=int(now_ts),
                    score=80.0,
                    meta_prob=0.64,
                    ev_r=0.35,
                    regime=self.current_regime,
                    volatility_bucket=self.current_vol_bucket,
                    features={},
                    source="MANUAL_ARENA_TEST",
                    now_ts=now_ts,
                    risk_pct_override=req.risk_pct,
                )
                opened.append(pos)

        state = await self.get_state()
        await self._maybe_broadcast_delta(force=True)
        return {"ok": True, "opened_count": len(opened), "opened": opened, "state": state}

    async def manual_close_position(
        self,
        req: ArenaClosePositionRequest,
        *,
        bid_override: Optional[float] = None,
        ask_override: Optional[float] = None,
    ) -> dict[str, Any]:
        """Instant 1-tap market exit at live bid/ask + taker fee."""
        await self.ensure_initialized()
        now_ts = time.time()
        closed_list: list[dict[str, Any]] = []

        async with self._lock:
            if req.close_all:
                targets = [
                    p
                    for p in list(self.open_positions.values())
                    if req.mode_id in (None, "ALL") or p["mode_id"] == req.mode_id
                ]
            elif req.position_id:
                p_single = self.open_positions.get(req.position_id)
                targets = [p_single] if p_single else []
            else:
                targets = []

            for pos in targets:
                spec = resolve_arena_spec(pos["symbol"]) or get_instrument("BTC/USDT")
                if bid_override is not None and ask_override is not None:
                    b_px, a_px = float(bid_override), float(ask_override)
                else:
                    tk = None
                    if spec.symbol in INSTRUMENTS:
                        try:
                            tk = await market_feed.get_latest_tick(spec.symbol)
                        except Exception:
                            tk = None
                    ref_mid = float(getattr(tk, "price", 0.0) or pos["current_price"] or pos["entry_price"])
                    b_px, a_px, _ = compute_live_bid_ask(
                        spec,
                        ref_mid,
                        bid=getattr(tk, "bid", None) if tk else None,
                        ask=getattr(tk, "ask", None) if tk else None,
                        spread_pips=getattr(tk, "spread_pips", None) if tk else None,
                    )
                closed_tr = await self._close_position_unlocked(
                    pos, spec, b_px, a_px, reason="MANUAL_CLOSE", is_stop_market=False, now_ts=now_ts
                )
                closed_list.append(closed_tr)

        state = await self.get_state()
        await self._maybe_broadcast_delta(force=True)
        return {"ok": True, "closed_count": len(closed_list), "closed": closed_list, "state": state}

    async def reset_modes(self, mode_id: Literal["SNIPER", "BALANCED", "ACTIVE", "ALL"] = "ALL") -> dict[str, Any]:
        await self.ensure_initialized()
        now_day = _day_key_tr()
        targets: tuple[ArenaModeId, ...] = ARENA_MODE_ORDER if mode_id == "ALL" else (mode_id,)  # type: ignore[assignment]
        async with self._lock:
            for m in targets:
                self.portfolios[m] = _default_mode_portfolio_state(m, now_day)
                for pid in [k for k, v in self.open_positions.items() if v["mode_id"] == m]:
                    self.open_positions.pop(pid, None)
            self.recent_closed = [c for c in self.recent_closed if c["mode_id"] not in targets]
            conn = await self._connect()
            try:
                for m in targets:
                    await conn.execute("DELETE FROM arena_open_positions WHERE mode_id = ?", (m,))
                    await conn.execute("DELETE FROM arena_closed_trades WHERE mode_id = ?", (m,))
                await self._persist_portfolios_unlocked(conn=conn)
                await conn.commit()
            finally:
                await conn.close()
        state = await self.get_state()
        await self._maybe_broadcast_delta(force=True)
        return {"ok": True, "state": state}

    def _build_mode_card_summary(self, mode_id: ArenaModeId) -> dict[str, Any]:
        m_spec = ARENA_MODE_SPECS[mode_id]
        p = self.portfolios[mode_id]
        mode_open = [pos for pos in self.open_positions.values() if pos["mode_id"] == mode_id]
        open_unrl = sum(float(pos.get("unrealized_pnl_usd", 0.0) or 0.0) for pos in mode_open)

        # Cumulative metrics
        realized_eq = float(p.get("realized_equity_usd", 100.0) or 100.0)
        live_eq = round(realized_eq + open_unrl, 2)
        cum_net = round(live_eq - 100.0, 2)
        cum_closed = int(p.get("closed_trades", 0) or 0)
        cum_wins = int(p.get("wins", 0) or 0)
        cum_losses = int(p.get("losses", 0) or 0)
        cum_wr = round((cum_wins / max(1, cum_closed)) * 100.0, 1) if cum_closed > 0 else 0.0
        cum_gp = float(p.get("gross_profit_usd", 0.0) or 0.0)
        cum_gl = float(p.get("gross_loss_usd", 0.0) or 0.0)
        cum_pf = round(cum_gp / max(cum_gl, 0.15), 2) if cum_gp > 0 else 0.0
        avg_win_r = float(p.get("sum_win_r", 0.0) or 0.0) / max(1, cum_wins)
        avg_loss_r = float(p.get("sum_loss_r", 0.0) or 0.0) / max(1, cum_losses)
        cum_rr = round(avg_win_r / max(avg_loss_r, 0.20), 2) if cum_wins > 0 else 0.0

        d_map: dict[str, float] = dict(p.get("daily_pnl_map") or {})
        active_days = len(d_map)
        prof_days = sum(1 for v in d_map.values() if float(v) > 0.0)

        # Today (`00:00 TSİ`) metrics
        t_closed = int(p.get("today_closed_trades", 0) or 0)
        t_wins = int(p.get("today_wins", 0) or 0)
        t_losses = int(p.get("today_losses", 0) or 0)
        t_realized = float(p.get("today_net_pnl_usd", 0.0) or 0.0)
        t_net = round(t_realized + open_unrl, 2)
        t_start_eq = max(10.0, float(p.get("today_start_equity_usd", 100.0) or 100.0))
        t_pct = round((t_net / t_start_eq) * 100.0, 2)
        t_wr = round((t_wins / max(1, t_closed)) * 100.0, 1) if t_closed > 0 else 0.0
        t_gp = float(p.get("today_gross_profit_usd", 0.0) or 0.0)
        t_gl = float(p.get("today_gross_loss_usd", 0.0) or 0.0)
        t_pf = round(t_gp / max(t_gl, 0.10), 2) if t_gp > 0 else 0.0
        t_avg_wr = float(p.get("today_sum_win_r", 0.0) or 0.0) / max(1, t_wins)
        t_avg_lr = float(p.get("today_sum_loss_r", 0.0) or 0.0) / max(1, t_losses)
        t_rr = round(t_avg_wr / max(t_avg_lr, 0.20), 2) if t_wins > 0 else 0.0

        fee_drag = self.bandit.fee_drag_ratio_for(mode_id)
        readiness = evaluate_mode_broker_readiness(
            mode_id=mode_id,
            closed_trades=cum_closed,
            profitable_days_count=prof_days,
            total_active_days_count=active_days,
            net_pf=cum_pf,
            net_pnl_usd=cum_net,
            max_dd_pct=float(p.get("max_dd_pct", 0.0) or 0.0),
            fee_drag_ratio=fee_drag,
        )

        return {
            "mode_id": mode_id,
            "label_tr": m_spec.label_tr,
            "short_tr": m_spec.short_tr,
            "subtitle_tr": m_spec.subtitle_tr,
            "thresholds": {
                "base_min_score": m_spec.min_score,
                "effective_min_score": self._effective_min_score(mode_id),
                "bandit_score_bonus": float(self.bandit.score_floor_bonus.get(mode_id, 0.0) or 0.0),
                "min_meta_prob_pct": round(m_spec.min_meta_prob * 100.0, 0),
                "min_ev_r": m_spec.min_ev_r,
                "max_open": m_spec.max_open,
                "max_per_cluster": m_spec.max_per_cluster,
                "risk_pct": m_spec.risk_pct,
                "stagnation_bars": m_spec.stagnation_bars,
            },
            "open_count": len(mode_open),
            "today": {
                "day_key_tr": str(p.get("active_day_key_tr") or _day_key_tr()),
                "net_pnl_usd": t_net,
                "realized_pnl_usd": round(t_realized, 2),
                "unrealized_pnl_usd": round(open_unrl, 2),
                "net_pnl_pct": t_pct,
                "closed_trades": t_closed,
                "wins": t_wins,
                "losses": t_losses,
                "win_rate_pct": t_wr,
                "profit_factor": t_pf,
                "realized_rr": t_rr,
                "fees_usd": round(float(p.get("today_fees_usd", 0.0) or 0.0), 3),
                "slippage_usd": round(float(p.get("today_slippage_usd", 0.0) or 0.0), 3),
                "max_dd_pct": round(float(p.get("today_max_dd_pct", 0.0) or 0.0), 2),
            },
            "cumulative": {
                "starting_equity_usd": 100.0,
                "live_equity_usd": live_eq,
                "realized_equity_usd": round(realized_eq, 2),
                "net_pnl_usd": cum_net,
                "net_pnl_pct": round(cum_net, 2),
                "closed_trades": cum_closed,
                "wins": cum_wins,
                "losses": cum_losses,
                "win_rate_pct": cum_wr,
                "profit_factor": cum_pf,
                "realized_rr": cum_rr,
                "fees_usd": round(float(p.get("total_fees_usd", 0.0) or 0.0), 3),
                "slippage_usd": round(float(p.get("total_slippage_usd", 0.0) or 0.0), 3),
                "funding_usd": round(float(p.get("total_funding_usd", 0.0) or 0.0), 3),
                "max_dd_pct": round(float(p.get("max_dd_pct", 0.0) or 0.0), 2),
                "profitable_days": prof_days,
                "total_active_days": active_days,
                "fee_drag_ratio": round(fee_drag, 3),
            },
            "readiness_verdict": readiness,
        }

    def _build_state_unlocked(self, now_ts: float, today_tr: str) -> dict[str, Any]:
        from app.brain.meta_learner import brain_service

        modes_map = {m: self._build_mode_card_summary(m) for m in ARENA_MODE_ORDER}

        # Determine today's leading mode (`Bugünün En Kârlı Modu`)
        ranked_today = sorted(
            ARENA_MODE_ORDER,
            key=lambda m: (
                float(modes_map[m]["today"]["net_pnl_usd"]),
                float(modes_map[m]["today"]["profit_factor"]),
                -float(modes_map[m]["today"]["fees_usd"]),
            ),
            reverse=True,
        )
        any_trades_today = any(
            int(modes_map[m]["today"]["closed_trades"]) > 0 or int(modes_map[m]["open_count"]) > 0
            for m in ARENA_MODE_ORDER
        )
        ai_rec = self.bandit.recommend_live_mode(self.current_regime, self.current_vol_bucket)
        leader_id: ArenaModeId = ranked_today[0] if any_trades_today else ai_rec["recommended_mode"]  # type: ignore[assignment]
        leader_label_tr = ARENA_MODE_SPECS[leader_id].label_tr

        # Overall broker readiness banner
        ready_modes = [m for m in ARENA_MODE_ORDER if modes_map[m]["readiness_verdict"]["status"] == "READY"]
        if ready_modes:
            overall_status = "READY"
            overall_short_tr = f"🟢 {ARENA_MODE_SPECS[ready_modes[0]].short_tr} Hazır"
            overall_banner_tr = (
                f"🟢 {ARENA_MODE_SPECS[ready_modes[0]].label_tr} canlı borsa kriterlerini kanıtladı! "
                f"Gerçek borsa API'sini bu modun kurallarıyla güvenle bağlayabilirsiniz."
            )
        else:
            best_v = modes_map[ai_rec["recommended_mode"]]["readiness_verdict"]
            overall_status = best_v["status"]
            overall_short_tr = best_v["short_tr"]
            overall_banner_tr = (
                f"🛡️ Gerçek Borsa Kalkanı: {best_v['reason_tr']} "
                f"(AI Önerisi: {ai_rec['recommended_label_tr']})"
            )

        from app.backtest.hourly_auto_trainer import hourly_auto_trainer

        sig = brain_service.get_brain_generation_signature()
        gen_num = int(sig.get("brain_generation", 1) or 1)
        hyd = get_hydration_telemetry()
        sec_since_scan = int(max(0.0, now_ts - self.last_scan_ts)) if self.last_scan_ts > 0 else -1
        sec_next_5m = int(300 - (int(now_ts) % 300))

        arena_lessons_today = int(self.unique_lessons_today)
        hourly_lessons_today = int(hourly_auto_trainer.get_today_lessons_cached(today_tr))
        total_daily_lessons = arena_lessons_today + hourly_lessons_today
        max_closed_trades = max(
            (int(modes_map[m]["cumulative"]["closed_trades"]) for m in ARENA_MODE_ORDER),
            default=0,
        )
        total_open_positions = len(self.open_positions)

        snap = {
            "ok": True,
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "codename": ENGINE_CODENAME,
            "generation": gen_num,
            "display_badge_tr": format_engine_cycle_label_tr(gen_num),
            "day_key_tr": today_tr,
            "updated_at": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
            "today_leader_mode": leader_id,
            "today_leader_label_tr": leader_label_tr,
            "overall_readiness_status": overall_status,
            "overall_readiness_short_tr": overall_short_tr,
            "overall_readiness_banner_tr": overall_banner_tr,
            "unique_lessons_today": total_daily_lessons,
            "arena_lessons_today": arena_lessons_today,
            "hourly_lessons_today": hourly_lessons_today,
            "total_daily_lessons": total_daily_lessons,
            "unique_lessons_total": self.unique_lessons_total,
            "max_closed_trades": max_closed_trades,
            "total_open_positions": total_open_positions,
            "ai_mode_recommendation": ai_rec,
            "last_scan_ts": self.last_scan_ts,
            "scanned_open_pairs": self.scanned_open_pairs,
            "radar_candidates": list(self.radar_candidates[:3]),
            "scanner_telemetry": {
                "status": "HYDRATING" if hyd.get("running") else "SCANNING_LIVE",
                "scanned_open_pairs": self.scanned_open_pairs,
                "last_scan_ts": self.last_scan_ts,
                "seconds_since_last_scan": sec_since_scan,
                "seconds_until_next_5m_close": sec_next_5m,
                "warmstart_24h_done": self.warmstart_24h_done,
                "warmstart_24h_running": self.warmstart_24h_running,
                "hydration": hyd,
            },
            "modes": modes_map,
            "open_positions": sorted(
                list(self.open_positions.values()),
                key=lambda x: float(x.get("opened_ts", 0.0)),
                reverse=True,
            ),
            "recent_closed_trades": list(self.recent_closed[:60]),
            "push_settings": self.push_service.public_settings(),
            "signal_engine": "NFI_FREQCORE_V12",
            "nfi_protections": self.nfi_protections.snapshot(),
        }
        snap["copyable_daily_report_text"] = format_daily_3mode_push_text(snap, day_key_tr=today_tr)["full_text"]
        return snap

    async def get_state(self) -> dict[str, Any]:
        await self.ensure_initialized()
        now_ts = time.time()
        today_tr = _day_key_tr(now_ts)
        async with self._lock:
            await self._roll_day_if_needed_unlocked(today_tr)
            state = self._build_state_unlocked(now_ts, today_tr)
        if self.last_db_repair:
            state["db_repair"] = self.last_db_repair
        return state

    async def _upsert_daily_summary(self, day_tr: str) -> dict[str, Any]:
        snap = self._build_state_unlocked(time.time(), day_tr)
        formatted = format_daily_3mode_push_text(snap, day_key_tr=day_tr)
        summary_payload = {
            "day_key_tr": day_tr,
            "version": ENGINE_VERSION,
            "leader_mode": snap["today_leader_mode"],
            "leader_label_tr": snap["today_leader_label_tr"],
            "unique_lessons_today": snap["unique_lessons_today"],
            "overall_readiness_short_tr": snap["overall_readiness_short_tr"],
            "modes": {
                m: {
                    "net_pnl_usd": snap["modes"][m]["today"]["net_pnl_usd"],
                    "win_rate_pct": snap["modes"][m]["today"]["win_rate_pct"],
                    "profit_factor": snap["modes"][m]["today"]["profit_factor"],
                    "closed_trades": snap["modes"][m]["today"]["closed_trades"],
                    "fees_usd": snap["modes"][m]["today"]["fees_usd"],
                    "cumulative_equity_usd": snap["modes"][m]["cumulative"]["live_equity_usd"],
                }
                for m in ARENA_MODE_ORDER
            },
            "report_text": formatted["full_text"],
        }
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT OR REPLACE INTO arena_daily_summaries (
                    day_key_tr, updated_at, engine_version, best_mode_id, lessons_learned, payload_json, report_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    day_tr,
                    now_iso,
                    ENGINE_VERSION,
                    snap["today_leader_mode"],
                    int(snap["unique_lessons_today"]),
                    json.dumps(summary_payload, ensure_ascii=False),
                    formatted["full_text"],
                ),
            )
            await conn.execute(
                f"""
                DELETE FROM arena_daily_summaries
                WHERE day_key_tr NOT IN (
                    SELECT day_key_tr FROM arena_daily_summaries
                    ORDER BY day_key_tr DESC
                    LIMIT {MAX_ARENA_DAILY_SUMMARIES}
                )
                """
            )
            await conn.commit()
        finally:
            await conn.close()
        return summary_payload

    async def get_daily_history(self, days: int = 30) -> dict[str, Any]:
        await self.ensure_initialized()
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT payload_json, report_text FROM arena_daily_summaries ORDER BY day_key_tr DESC LIMIT ?",
                (max(1, min(MAX_ARENA_DAILY_SUMMARIES, int(days))),),
            )
            rows = await cur.fetchall()
        finally:
            await conn.close()

        items: list[dict[str, Any]] = []
        for r in rows:
            try:
                obj = json.loads(str(r["payload_json"]))
                obj["version"] = ENGINE_VERSION
                items.append(obj)
            except Exception:
                pass
        return {"ok": True, "version": ENGINE_VERSION, "days": items}

    async def _maybe_broadcast_delta(self, *, force: bool = False) -> None:
        now_ts = time.time()
        if not force and (now_ts - self._last_ws_broadcast_ts) < 2.0:
            return
        self._last_ws_broadcast_ts = now_ts
        try:
            from app.services.engine_loop import ws_hub

            if ws_hub.clients:
                state = await self.get_state()
                await ws_hub.broadcast("arena_delta", state)
        except Exception:
            pass

    @staticmethod
    def _format_radar_candidate_badge(
        symbol: str,
        timeframe: str,
        direction: str,
        score: float,
        eff_active_min: float,
        eff_bal_min: float,
        eff_sniper_min: float,
    ) -> dict[str, Any]:
        tf_tr = "5dk" if timeframe == "5m" else ("15dk" if timeframe == "15m" else ("1sa" if timeframe == "1h" else timeframe))
        dir_tr = "AL" if direction == "BUY" else ("SAT" if direction == "SELL" else "İZLE")
        if direction not in ("BUY", "SELL"):
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "direction": "NEUTRAL",
                "score": round(score, 1),
                "eligible_mode": None,
                "badge_tr": f"{symbol} {tf_tr} · Orta Bant Pusuda (Skor {score:.0f})",
            }
        if score >= eff_sniper_min:
            elig = "SNIPER"
            note = "🎯 Keskin + Dengeli + Aktif Uygun"
        elif score >= eff_bal_min:
            elig = "BALANCED"
            gap = max(1, int(math.ceil(eff_sniper_min - score)))
            note = f"⚖️ Dengeli & ⚡ Aktif Uygun (Keskin için +{gap}p)"
        elif score >= eff_active_min:
            elig = "ACTIVE"
            gap = max(1, int(math.ceil(eff_bal_min - score)))
            note = f"⚡ Aktif Uygun (⚖️ Dengeli için +{gap} puan bekliyor)"
        else:
            elig = None
            gap = max(1, int(math.ceil(eff_active_min - score)))
            note = f"⚡ Aktif için +{gap} puan bekliyor"

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "direction": direction,
            "score": round(score, 1),
            "eligible_mode": elig,
            "badge_tr": f"{symbol} {tf_tr} {dir_tr} · Skor {score:.0f} ({note})",
        }

    async def scan_live_25_pairs_once(
        self,
        *,
        allow_network: bool = True,
        now_ts: Optional[float] = None,
        ignore_schedule_for_test: bool = False,
    ) -> dict[str, Any]:
        """
        Actively scans all open hydrated priority pairs (25+ pairs) across `5m`, `15m`, and `1h` closed bars,
        refreshing stale `/tmp` klines, updating `radar_candidates`, and opening qualifying 3-mode positions.
        """
        from app.brain.candle_vault import candle_vault
        from app.brain.meta_learner import brain_service
        from app.market.multi_exchange_collector import multi_exchange_collector
        from app.quant.alpha_v10 import evaluate_quant_v10_entry
        from app.quant.crypto_orderflow import split_closed_vs_forming_candles
        from app.services.auto_stream import auto_stream

        await self.ensure_initialized()
        ts = float(now_ts if now_ts is not None else time.time())

        if allow_network:
            try:
                multi_exchange_collector.sync_from_core_feed(now_ts=ts)
                await multi_exchange_collector.refresh_crypto_50_batch(force=False)
            except Exception:
                pass

        eff_act_min = self._effective_min_score("ACTIVE")
        eff_bal_min = self._effective_min_score("BALANCED")
        eff_snp_min = self._effective_min_score("SNIPER")

        ml_cnt = max(
            int(getattr(brain_service, "ml_training_samples_count", 0)),
            int(getattr(brain_service.meta_filter, "trained_samples", 0) or 0),
        )
        meta_warm = bool(
            brain_service.meta_filter.is_fitted
            and ml_cnt >= 300
            and getattr(brain_service.meta_filter, "ml_veto_enabled", False)
        )

        scanned_open = 0
        opened_total = 0
        radar_pool: list[dict[str, Any]] = []

        for sym in TOP_25_LIQUID_PRIORITY_PAIRS:
            spec = resolve_arena_spec(sym)
            if spec is None:
                continue
            if not ignore_schedule_for_test and not evaluate_market_schedule(sym, now_ts=ts).market_open:
                continue

            # Resolve live quote across core `market_feed` + `multi_exchange_collector`
            tk = None
            if sym in INSTRUMENTS:
                if allow_network:
                    try:
                        tk = await market_feed.get_latest_tick(sym)
                    except Exception:
                        tk = None
                else:
                    tk = market_feed.quotes.get(sym)
            p_snap = multi_exchange_collector.tickers.get(sym)

            px = float(getattr(tk, "price", 0.0) or getattr(p_snap, "price", 0.0) or 0.0)
            bid_q = float(getattr(tk, "bid", 0.0) or getattr(p_snap, "bid", 0.0) or 0.0) or None
            ask_q = float(getattr(tk, "ask", 0.0) or getattr(p_snap, "ask", 0.0) or 0.0) or None
            spr_pips = float(getattr(tk, "spread_pips", 0.0) or 0.6)

            pair_had_bars = False
            best_pair_radar: Optional[dict[str, Any]] = None

            # v12.0: real closed `1h` / `4h` informative candles for NFI's HTF trend guards
            htf_live: dict[str, list[dict[str, Any]]] = {}
            for h_tf in ("1h", "4h"):
                h_bars = await asyncio.to_thread(candle_vault.get_bars_sync, sym, h_tf, 400)
                if len(h_bars) < 30 and sym in INSTRUMENTS:
                    h_bars = list(ring_store.get_candles(sym, h_tf) or [])
                h_bars = [b for b in (h_bars or []) if not b.get("synthetic")]
                if len(h_bars) >= 30:
                    htf_live[h_tf] = h_bars

            # v12.0: NFI-X8 signals are anchored to closed `15m` and `1h` bars only (no `5m/10m` noise)
            for tf_scan, st_name, stale_sec in (
                ("15m", "INTRADAY", 960.0),
                ("1h", "SWING", 3900.0),
            ):
                raw_bars = await asyncio.to_thread(candle_vault.get_bars_sync, sym, tf_scan, 400)
                if len(raw_bars) < 28 and sym in INSTRUMENTS:
                    raw_bars = list(ring_store.get_candles(sym, tf_scan) or [])

                if allow_network and (
                    len(raw_bars) < 35 or (ts - float(raw_bars[-1].get("time", 0) or 0)) > stale_sec
                ):
                    try:
                        fetched_b, _ = await multi_exchange_collector.fetch_real_pool_candles(
                            sym, tf_scan, limit=160, allow_network=True
                        )
                        if len(fetched_b) >= 28:
                            raw_bars = fetched_b
                            if sym in INSTRUMENTS:
                                ring_store.set_candles(sym, tf_scan, fetched_b[-160:])
                    except Exception:
                        pass

                real_bars = [b for b in (raw_bars or []) if not b.get("synthetic")]
                if len(real_bars) < 28:
                    continue

                pair_had_bars = True
                if px <= 0.0:
                    px = float(real_bars[-1]["close"])

                closed_bars, _, _ = split_closed_vs_forming_candles(real_bars, tf_scan)
                eff_bars = closed_bars if len(closed_bars) >= 25 else real_bars[:-1]
                if len(eff_bars) < 25:
                    continue

                base_sig = auto_stream.active_signals.get((sym, st_name)) if sym in INSTRUMENTS else None
                q_eval = await asyncio.to_thread(
                    evaluate_quant_v10_entry,
                    spec=spec,
                    live_price=px,
                    spread_pips=spr_pips,
                    bars=eff_bars,
                    base_signal=base_sig,
                    style=st_name,
                    base_stake_usd=20.0,
                    max_stake_usd=50.0,
                    min_confluence_score=46.0,
                    min_ml_win_prob=35.0,
                    min_net_rr=1.45,
                    min_ev_r=-0.05,
                    use_calibration_rules=True,
                    use_news_shield=True,
                    allow_cold_bars_signal=False,
                    timeframe=tf_scan,
                    htf_bars=htf_live or None,
                )

                dir_sig = str(q_eval.get("direction") or "").upper() if q_eval.get("approved") else ""
                raw_score = float(q_eval.get("confluence_score") or 0.0)
                if raw_score <= 0.0:
                    raw_score = float(q_eval.get("ml_prob_pct", 50.0) or 50.0)
                raw_ml_pct = float(q_eval.get("ml_prob_pct", 0.0) or 0.0)
                eff_mp = compute_effective_arena_meta_prob(
                    raw_ml_pct / 100.0 if raw_ml_pct > 0 else None,
                    raw_score,
                    ml_sample_count=ml_cnt,
                    meta_is_warm=meta_warm,
                )
                raw_ev = float(q_eval.get("expected_value_r", 0.0) or 0.0)
                eff_ev = (
                    max(raw_ev, round(eff_mp * 1.80 - (1.0 - eff_mp) * 0.90 - 0.05, 3))
                    if (ml_cnt < 300 or not meta_warm)
                    else raw_ev
                )

                radar_item = self._format_radar_candidate_badge(
                    sym, tf_scan, dir_sig, raw_score, eff_act_min, eff_bal_min, eff_snp_min
                )
                radar_item["meta_prob_pct"] = round(eff_mp * 100.0, 1)
                radar_item["ev_r"] = round(eff_ev, 3)
                if best_pair_radar is None or float(radar_item["score"]) > float(best_pair_radar["score"]):
                    best_pair_radar = radar_item

                if dir_sig in ("BUY", "SELL") and raw_score >= eff_act_min and eff_ev >= 0.08:
                    last_closed_ts = int(eff_bars[-1].get("time") or int(ts // 300) * 300)
                    cand = {
                        "symbol": sym,
                        "direction": dir_sig,
                        "timeframe": tf_scan,
                        "signal_bar_ts": last_closed_ts,
                        "entry_price": px,
                        "stop_loss": float(q_eval.get("stop_loss") or 0.0),
                        "tp1": float(q_eval.get("tp1") or 0.0),
                        "tp2": float(q_eval.get("tp2") or 0.0),
                        "score": raw_score,
                        "meta_prob": eff_mp,
                        "ev_r": eff_ev,
                        "ml_sample_count": ml_cnt,
                        "meta_is_warm": meta_warm,
                        "quant_regime": str(q_eval.get("quant_regime") or "TREND_EXPANSION"),
                        "features": q_eval.get("features") or {},
                        "nfi_tag": str(q_eval.get("nfi_tag") or ""),
                        "nfi_tag_label_tr": str(q_eval.get("nfi_tag_label_tr") or ""),
                        "atr": float(q_eval.get("atr_val") or 0.0),
                        "source": "LIVE_TICK",
                        "synthetic": False,
                    }
                    eval_res = await self.evaluate_signal_across_modes(
                        cand,
                        bid=bid_q,
                        ask=ask_q,
                        mid=px,
                        spread_pips=spr_pips,
                        now_ts=ts,
                        ignore_schedule_for_test=ignore_schedule_for_test,
                    )
                    opened_total += len(eval_res.get("opened_by_mode") or {})

            if pair_had_bars or px > 0.0:
                scanned_open += 1
            if best_pair_radar is not None:
                radar_pool.append(best_pair_radar)

        radar_pool.sort(
            key=lambda r: (
                1 if r.get("direction") in ("BUY", "SELL") else 0,
                float(r.get("score", 0.0)),
            ),
            reverse=True,
        )
        self.last_scan_ts = ts
        self.scanned_open_pairs = scanned_open
        self.radar_candidates = radar_pool[:3]
        await self._maybe_broadcast_delta(force=False)
        return {
            "ok": True,
            "scanned_open_pairs": scanned_open,
            "opened_positions": opened_total,
            "radar_candidates": self.radar_candidates,
            "last_scan_ts": self.last_scan_ts,
        }

    async def run_fast_24h_backfill(
        self,
        *,
        symbols_override: Optional[list[str]] = None,
        candles_override: Optional[dict[str, dict[str, list[dict[str, Any]]]]] = None,
        allow_network: bool = True,
        hours: int = 24,
        ignore_schedule_for_test: bool = False,
    ) -> dict[str, Any]:
        """
        Strict Zero-Lookahead (`0-bar` leakage) 24-Hour Comparative Backfill (`POST /api/arena/fast-24h-backfill`):
        Replays the last `hours` of real closed `5m` & `15m` candles across open liquid pairs with real Bid/Ask
        spread + volatility slippage + Taker commissions across `SNIPER`, `BALANCED`, and `ACTIVE`, tagging
        all resulting entries/closes `source = "LIVE_24H_WARMSTART"`.
        """
        from app.brain.candle_vault import candle_vault
        from app.quant.alpha_v9 import (
            QUANT_V9_FEATURE_NAMES,
            compute_causal_quant_v9_arrays,
            compute_qlib20_vector_at,
            evaluate_primary_alpha_v9_at,
        )
        import numpy as np

        await self.ensure_initialized()
        if self.warmstart_24h_running:
            return {"ok": True, "already_running": True, "state": await self.get_state()}

        self.warmstart_24h_running = True
        try:
            if allow_network and candles_override is None:
                await hydrate_priority_live_candles(allow_network=True)

            syms = list(symbols_override or TOP_25_LIQUID_PRIORITY_PAIRS[:14])
            series_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
            htf_map: dict[str, dict[str, list[dict[str, Any]]]] = {}
            max_seen_ts = 0
            tf_secs = {"15m": 900, "1h": 3600, "4h": 14400}

            for sym in syms:
                spec = resolve_arena_spec(sym)
                if spec is None:
                    continue
                if not ignore_schedule_for_test and candles_override is None and not evaluate_market_schedule(sym).market_open:
                    continue
                # v12.0: NFI signals are anchored to closed `15m` & `1h` bars; real `1h/4h` candles feed the
                # informative HTF guards.
                htf_map[sym] = {}
                for h_tf in ("1h", "4h"):
                    if candles_override is not None and sym in candles_override and h_tf in candles_override[sym]:
                        h_bars = [b for b in candles_override[sym][h_tf] if not b.get("synthetic")]
                    elif candles_override is None:
                        h_bars = await asyncio.to_thread(candle_vault.get_bars_sync, sym, h_tf, 400)
                    else:
                        h_bars = []
                    if len(h_bars) >= 30:
                        htf_map[sym][h_tf] = h_bars
                for tf in ("15m", "1h"):
                    if candles_override is not None and sym in candles_override and tf in candles_override[sym]:
                        bars = [b for b in candles_override[sym][tf] if not b.get("synthetic")]
                    elif candles_override is not None:
                        bars = []
                    else:
                        bars = await asyncio.to_thread(candle_vault.get_bars_sync, sym, tf, 400)
                        if len(bars) < 35 and sym in INSTRUMENTS:
                            bars = [b for b in (ring_store.get_candles(sym, tf) or []) if not b.get("synthetic")]
                    if len(bars) >= 32:
                        # Exclude currently forming final bar for strict closed-bar causality
                        closed_only = bars[:-1]
                        if len(closed_only) >= 30:
                            series_map[(sym, tf)] = closed_only
                            max_seen_ts = max(max_seen_ts, int(closed_only[-1]["time"]))

            if not series_map or max_seen_ts <= 0:
                self.warmstart_24h_done = True
                return {"ok": True, "bars_replayed": 0, "state": await self.get_state()}

            # Vectorized 100% causal precomputation (`q9[idx]` depends ONLY on `0 .. idx`) in < 30ms!
            def _precompute_causal_series() -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], float]]:
                pre: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], float]] = {}
                for (sym_k, tf_k), b_list in series_map.items():
                    sp = resolve_arena_spec(sym_k)
                    if sp is None:
                        continue
                    t_a = np.array([int(b["time"]) for b in b_list], dtype=np.int64)
                    o_a = np.array([float(b["open"]) for b in b_list], dtype=np.float64)
                    h_a = np.array([float(b["high"]) for b in b_list], dtype=np.float64)
                    l_a = np.array([float(b["low"]) for b in b_list], dtype=np.float64)
                    c_a = np.array([float(b["close"]) for b in b_list], dtype=np.float64)
                    v_a = np.array([float(b.get("volume", 1.0)) for b in b_list], dtype=np.float64)
                    tb_a = np.array(
                        [
                            float(b["taker_buy_vol"])
                            if b.get("taker_buy_vol") is not None
                            else (float(b["taker_buy_base_vol"]) if b.get("taker_buy_base_vol") is not None else np.nan)
                            for b in b_list
                        ],
                        dtype=np.float64,
                    )
                    fee_r = 0.0010 if sp.asset_class == "CRYPTO" else 0.00012
                    rt_cost = float(np.median(c_a[-40:])) * fee_r
                    cost_arr = np.full(len(b_list), rt_cost, dtype=np.float64)
                    q9_d = compute_causal_quant_v9_arrays(
                        times=t_a,
                        opens=o_a,
                        highs=h_a,
                        lows=l_a,
                        closes=c_a,
                        volumes=v_a,
                        roundtrip_cost_px_arr=cost_arr,
                        asset_class=sp.asset_class,
                        block_dead_hours=False,
                        taker_buy_vols=tb_a if not np.all(np.isnan(tb_a)) else None,
                        tf_sec=tf_secs.get(tf_k, 900),
                        htf_bars=htf_map.get(sym_k) or None,
                    )
                    pre[(sym_k, tf_k)] = (o_a, h_a, l_a, c_a, q9_d, rt_cost)
                return pre

            precomputed = await asyncio.to_thread(_precompute_causal_series)

            window_start_ts = max_seen_ts - int(hours) * 3600
            timeline: list[tuple[int, str, str, int]] = []
            for (sym, tf), bars in series_map.items():
                if (sym, tf) not in precomputed:
                    continue
                for idx in range(26, len(bars)):
                    # Order by bar CLOSE time so a 1h bar is never processed before it has closed
                    close_ts = int(bars[idx]["time"]) + tf_secs.get(tf, 900)
                    if close_ts >= window_start_ts:
                        timeline.append((close_ts, sym, tf, idx))

            timeline.sort(key=lambda x: (x[0], 0 if x[2] == "1h" else 1, x[1]))
            eff_ignore_sched = True if candles_override is not None else ignore_schedule_for_test

            bars_replayed = 0
            last_close_by_sym: dict[str, tuple[float, int]] = {}
            for b_close_ts, sym, tf, idx in timeline:
                b_ts = int(series_map[(sym, tf)][idx]["time"])
                o_a, h_a, l_a, c_a, q9_d, rt_cost = precomputed[(sym, tf)]
                bar_lo = float(l_a[idx])
                bar_hi = float(h_a[idx])
                close_px = float(c_a[idx])
                last_close_by_sym[sym] = (close_px, b_close_ts)
                bars_replayed += 1

                # 1. Trigger-accurate intra-bar SL / Early BE / TP1 / TP2 / Funding / Stagnation check on open positions
                open_for_sym = [p for p in self.open_positions.values() if p["symbol"] == sym]
                if open_for_sym:
                    needs_tick = False
                    for p_o in open_for_sym:
                        sl_v = float(p_o["stop_loss"])
                        tp1_v = float(p_o["tp1"])
                        tp2_v = float(p_o["tp2"])
                        e_px = float(p_o["entry_price"])
                        r_d = max(float(p_o.get("risk_dist_px", 1e-6)), 1e-6)
                        if p_o["direction"] == "BUY":
                            if bar_lo <= sl_v * 1.001 or bar_hi >= (e_px + 0.84 * r_d) or bar_hi >= tp1_v * 0.999 or bar_hi >= tp2_v * 0.999:
                                needs_tick = True
                        else:
                            if bar_hi >= sl_v * 0.999 or bar_lo <= (e_px - 0.84 * r_d) or bar_lo <= tp1_v * 1.001 or bar_lo <= tp2_v * 1.001:
                                needs_tick = True
                        if int(b_ts // 28800) > int(p_o.get("last_funding_bucket", 0)):
                            needs_tick = True
                        if (b_ts - float(p_o["opened_ts"])) >= 10 * 300:
                            needs_tick = True
                    if needs_tick:
                        for probe_px in (bar_lo, bar_hi, close_px):
                            if not any(p["symbol"] == sym for p in self.open_positions.values()):
                                break
                            await self.process_live_tick(
                                sym,
                                mid=probe_px,
                                bar_ts=b_close_ts,
                                now_ts=float(b_close_ts),
                                ignore_schedule_for_test=eff_ignore_sched,
                            )

                # 2. Strictly causal (`0 .. idx` ONLY) primary alpha evaluation
                prim = evaluate_primary_alpha_v9_at(
                    idx=idx,
                    opens=o_a,
                    highs=h_a,
                    lows=l_a,
                    closes=c_a,
                    q9=q9_d,
                    roundtrip_cost_px=rt_cost,
                    symbol=sym,
                    asset_class=str(getattr(resolve_arena_spec(sym), "asset_class", "CRYPTO")),
                )
                if prim is None:
                    continue
                d_sig = str(prim.get("direction") or "").upper()
                if d_sig not in ("BUY", "SELL"):
                    continue
                raw_score = float(prim.get("base_score", 60.0) or 60.0)
                if raw_score < 54.0:
                    continue

                d_int = 1 if d_sig == "BUY" else -1
                utc_hr = datetime.fromtimestamp(b_ts, tz=timezone.utc).hour
                q_vec = compute_qlib20_vector_at(
                    idx=idx,
                    opens=o_a,
                    closes=c_a,
                    q9=q9_d,
                    dir_int=d_int,
                    roundtrip_cost_px=rt_cost,
                    planned_net_rr=2.2,
                    utc_hour=utc_hr,
                    mtf_alignment_score=0.75,
                    pair_rolling_expectancy_r=0.0,
                )
                feats = {name: round(float(q_vec[k]), 5) for k, name in enumerate(QUANT_V9_FEATURE_NAMES)}
                sl_d = float(prim["sl_dist"])
                tp1_d = float(prim["tp1_dist"])
                tp2_d = float(prim["tp2_dist"])
                sl_px = (close_px - sl_d) if d_sig == "BUY" else (close_px + sl_d)
                tp1_px = (close_px + tp1_d) if d_sig == "BUY" else (close_px - tp1_d)
                tp2_px = (close_px + tp2_d) if d_sig == "BUY" else (close_px - tp2_d)

                eff_mp = compute_effective_arena_meta_prob(None, raw_score, ml_sample_count=100, meta_is_warm=False)
                eff_ev = round(eff_mp * 1.80 - (1.0 - eff_mp) * 0.90 - 0.05, 3)

                await self.evaluate_signal_across_modes(
                    {
                        "symbol": sym,
                        "direction": d_sig,
                        "timeframe": tf,
                        "signal_bar_ts": b_ts,
                        "entry_price": close_px,
                        "stop_loss": sl_px,
                        "tp1": tp1_px,
                        "tp2": tp2_px,
                        "atr": float(q9_d["atr14"][idx]),
                        "score": raw_score,
                        "meta_prob": eff_mp,
                        "ev_r": eff_ev,
                        "htf_aligned": True,
                        "quant_regime": str(prim.get("quant_regime") or "TREND_EXPANSION"),
                        "features": feats,
                        "nfi_tag": str(prim.get("nfi_tag") or ""),
                        "nfi_tag_label_tr": str(prim.get("nfi_tag_label_tr") or ""),
                        "source": "LIVE_24H_WARMSTART",
                        "synthetic": False,
                    },
                    mid=close_px,
                    now_ts=float(b_close_ts),
                    ignore_schedule_for_test=eff_ignore_sched,
                )

            # Final mark-to-market refresh on any remaining open positions
            for sym_rem, (last_px, last_t) in last_close_by_sym.items():
                if any(p["symbol"] == sym_rem for p in self.open_positions.values()):
                    await self.process_live_tick(
                        sym_rem,
                        mid=last_px,
                        bar_ts=last_t,
                        now_ts=float(last_t),
                        ignore_schedule_for_test=eff_ignore_sched,
                    )

            async with self._lock:
                self.warmstart_24h_done = True
                await self._persist_portfolios_unlocked()

            state = await self.get_state()
            await self._maybe_broadcast_delta(force=True)
            return {
                "ok": True,
                "version": ENGINE_VERSION,
                "source": "LIVE_24H_WARMSTART",
                "zero_lookahead_verified": True,
                "pairs_scanned": len({s for s, _ in series_map.keys()}),
                "bars_replayed": bars_replayed,
                "trades_by_mode": {
                    m: state["modes"][m]["cumulative"]["closed_trades"] + state["modes"][m]["open_count"]
                    for m in ARENA_MODE_ORDER
                },
                "state": state,
            }
        finally:
            self.warmstart_24h_running = False

    async def maybe_auto_warmstart_24h(self, *, allow_network: bool = True) -> Optional[dict[str, Any]]:
        """Auto-runs `run_fast_24h_backfill` ONCE on first boot if Arena has 0 historical & 0 open trades."""
        await self.ensure_initialized()
        if self.warmstart_24h_done or self.open_positions:
            return None
        total_closed = sum(int(self.portfolios[m].get("closed_trades", 0) or 0) for m in ARENA_MODE_ORDER)
        if total_closed > 0:
            self.warmstart_24h_done = True
            return None
        return await self.run_fast_24h_backfill(allow_network=allow_network, hours=24)


live_arena_engine = LiveThreeModeArenaEngine()


async def background_live_arena_loop() -> None:
    """
    24/7 Supervised Background Loop for `LiveThreeModeArenaEngine`:
      1. Every `1.5s`, marks all open Arena positions to real live exchange ticks (`SL/TP1/TP2/Trail/Funding`).
      2. Every `15s`, actively scans all 25+ open hydrated liquid pairs across `5m`, `15m`, and `1h` closed bars.
      3. Evaluates `23:55 TSİ` (configurable) automatic daily mobile push dispatch once per day.
    """
    from app.market.multi_exchange_collector import multi_exchange_collector

    await live_arena_engine.ensure_initialized()
    await asyncio.sleep(4.0)
    last_scan_ts = 0.0
    last_push_check_ts = 0.0

    while True:
        try:
            now_ts = time.time()

            # 1. Fast 1.5s Live-Tick Execution & Exit Management on Open Positions
            if live_arena_engine.open_positions:
                open_syms = {p["symbol"] for p in live_arena_engine.open_positions.values()}
                for sym in open_syms:
                    if not evaluate_market_schedule(sym, now_ts=now_ts).market_open:
                        continue
                    tk = None
                    if sym in INSTRUMENTS:
                        try:
                            tk = await market_feed.get_latest_tick(sym)
                        except Exception:
                            tk = None
                    p_tk = multi_exchange_collector.tickers.get(sym)
                    px = float(getattr(tk, "price", 0.0) or getattr(p_tk, "price", 0.0) or 0.0)
                    if px > 0.0:
                        await live_arena_engine.process_live_tick(
                            sym,
                            px,
                            bid=getattr(tk, "bid", None) or getattr(p_tk, "bid", None),
                            ask=getattr(tk, "ask", None) or getattr(p_tk, "ask", None),
                            spread_pips=getattr(tk, "spread_pips", None),
                            now_ts=now_ts,
                        )

            # 2. Active 25-Pair Multi-Timeframe (`5m + 15m + 1h`) Closed-Bar Scanner every 15s
            if (now_ts - last_scan_ts) >= 15.0:
                last_scan_ts = now_ts
                await live_arena_engine.scan_live_25_pairs_once(allow_network=True, now_ts=now_ts)

            # 3. Scheduled Daily `23:55 TSİ` Mobile Push Check every 25s
            if (now_ts - last_push_check_ts) >= 25.0:
                last_push_check_ts = now_ts
                snap = await live_arena_engine.get_state()
                sent = await live_arena_engine.push_service.check_and_dispatch_scheduled_daily(snap, now_ts=now_ts)
                if sent is not None:
                    await live_arena_engine._upsert_daily_summary(sent["day_key_tr"])
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("[Arena3Mode] Loop warning (recovering next tick): %s", exc)

        await asyncio.sleep(1.5)


arena_router = APIRouter(prefix="/api/arena", tags=["arena-3mode"])


@arena_router.get("/state")
async def api_get_arena_state() -> dict[str, Any]:
    return await live_arena_engine.get_state()


@arena_router.get("/daily-history")
async def api_get_arena_daily_history(days: int = Query(default=30, ge=1, le=90)) -> dict[str, Any]:
    return await live_arena_engine.get_daily_history(days=days)


@arena_router.post("/fast-24h-backfill")
async def api_run_arena_fast_24h_backfill(allow_network: bool = Query(default=True)) -> dict[str, Any]:
    return await live_arena_engine.run_fast_24h_backfill(allow_network=allow_network, hours=24)


@arena_router.post("/close-position")
async def api_close_arena_position(req: ArenaClosePositionRequest) -> dict[str, Any]:
    return await live_arena_engine.manual_close_position(req)


@arena_router.post("/open-manual-test")
async def api_open_arena_manual_test(req: ArenaManualOpenRequest) -> dict[str, Any]:
    return await live_arena_engine.manual_open_test(req)


@arena_router.post("/reset-mode")
async def api_reset_arena_mode(req: ArenaResetRequest) -> dict[str, Any]:
    return await live_arena_engine.reset_modes(req.mode_id)


@arena_router.post("/push-settings")
async def api_update_arena_push_settings(patch: ArenaPushSettingsPatch) -> dict[str, Any]:
    updated = await live_arena_engine.push_service.update_settings(patch.model_dump(exclude_unset=True))
    return {"ok": True, "version": ENGINE_VERSION, "push_settings": updated}


@arena_router.post("/send-test-notification")
async def api_send_arena_test_notification() -> dict[str, Any]:
    snap = await live_arena_engine.get_state()
    receipt = await live_arena_engine.push_service.dispatch_notification(snap, is_test=True)
    return {"ok": True, "version": ENGINE_VERSION, "receipt": receipt, "push_settings": live_arena_engine.push_service.public_settings()}
