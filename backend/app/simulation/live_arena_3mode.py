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
from app.core.volume_guard import resolve_tmp_fallback_db_path
from app.database import ring_store
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.market.schedule import evaluate_market_schedule
from app.models import InstrumentSpec
from app.notifications.mobile_push import MobilePushService, format_daily_3mode_push_text, mobile_push_service
from app.quant.alpha_v9 import get_correlation_cluster

logger = logging.getLogger("quantum_edge.live_arena_3mode")

ArenaModeId = Literal["SNIPER", "BALANCED", "ACTIVE"]
ARENA_MODE_ORDER: tuple[ArenaModeId, ...] = ("SNIPER", "BALANCED", "ACTIVE")

_TR_TZ = timezone(timedelta(hours=3))

MAX_ARENA_CLOSED_TRADES: int = 2_500
MAX_ARENA_DAILY_SUMMARIES: int = 90
MAX_ARENA_LESSON_DEDUP: int = 10_000

SNIPER_LIQUID_UNIVERSE: frozenset[str] = frozenset(
    {
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "BNB/USDT",
        "XRP/USDT",
        "XAUUSD",
        "EURUSD",
        "GBPUSD",
        "NAS100",
        "US30",
    }
)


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
    stagnation_bars: int
    allowed_timeframes: tuple[str, ...]


ARENA_MODE_SPECS: dict[ArenaModeId, ArenaModeSpec] = {
    "SNIPER": ArenaModeSpec(
        mode_id="SNIPER",
        label_tr="🎯 Keskin Nişancı",
        short_tr="Keskin Nişancı",
        subtitle_tr="Skor ≥78 · Meta ≥%62 · EV ≥+0.30R · Tam HTF+SFP+CVD",
        min_score=78.0,
        min_meta_prob=0.62,
        min_ev_r=0.30,
        require_full_smc_cvd=True,
        require_htf_orderflow=True,
        liquid_only=True,
        max_open=2,
        max_per_cluster=1,
        risk_pct=1.0,
        stagnation_bars=20,
        allowed_timeframes=("15m", "30m", "1h", "4h"),
    ),
    "BALANCED": ArenaModeSpec(
        mode_id="BALANCED",
        label_tr="⚖️ Dengeli",
        short_tr="Dengeli",
        subtitle_tr="Skor ≥66 · Meta ≥%54 · EV ≥+0.18R · HTF+Orderflow",
        min_score=66.0,
        min_meta_prob=0.54,
        min_ev_r=0.18,
        require_full_smc_cvd=False,
        require_htf_orderflow=True,
        liquid_only=False,
        max_open=3,
        max_per_cluster=1,
        risk_pct=1.0,
        stagnation_bars=18,
        allowed_timeframes=("15m", "30m", "1h", "4h"),
    ),
    "ACTIVE": ArenaModeSpec(
        mode_id="ACTIVE",
        label_tr="⚡ Aktif",
        short_tr="Aktif",
        subtitle_tr="Skor ≥56 · Meta ≥%48 · EV ≥+0.08R · 5dk/15dk İvme+Sweep",
        min_score=56.0,
        min_meta_prob=0.48,
        min_ev_r=0.08,
        require_full_smc_cvd=False,
        require_htf_orderflow=False,
        liquid_only=False,
        max_open=5,
        max_per_cluster=2,
        risk_pct=0.75,
        stagnation_bars=12,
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
        self._lock = asyncio.Lock()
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

    def _db_path(self) -> Path:
        if self._tmp_fallback_path is not None:
            return self._tmp_fallback_path
        p = Path(self._explicit_db_path) if self._explicit_db_path else Path(settings.brain_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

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

    def is_candidate_eligible_for_mode(
        self,
        mode_id: ArenaModeId,
        candidate: dict[str, Any],
    ) -> tuple[bool, str]:
        """
        Evaluates whether a closed-bar `Quant v11.3` signal candidate satisfies `mode_id`'s
        ascending selectivity & portfolio correlation caps.
        """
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
        raw_mp = float(candidate.get("meta_prob", candidate.get("ml_prob", 0.0)) or 0.0)
        meta_prob = raw_mp / 100.0 if raw_mp > 1.5 else raw_mp
        ev_r = float(candidate.get("ev_r", candidate.get("expected_value_r", 0.0)) or 0.0)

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

        # Check open positions & correlation cluster caps in this mode
        mode_open = [p for p in self.open_positions.values() if p["mode_id"] == mode_id]
        if any(p["symbol"] == sym for p in mode_open):
            return False, "ALREADY_OPEN_ON_SYMBOL"
        if len(mode_open) >= m_spec.max_open:
            return False, "MAX_OPEN_REACHED"

        cluster = get_correlation_cluster(sym)
        same_cluster = sum(1 for p in mode_open if p.get("cluster") == cluster)
        if same_cluster >= m_spec.max_per_cluster:
            return False, "MAX_CLUSTER_REACHED"

        return True, "APPROVED"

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
        if sym not in INSTRUMENTS:
            return {"ok": False, "skipped_reason": "UNKNOWN_SYMBOL", "opened_by_mode": {}}

        if not ignore_schedule_for_test:
            sched = evaluate_market_schedule(sym)
            if not sched.market_open:
                return {"ok": False, "skipped_reason": "MARKET_CLOSED", "opened_by_mode": {}}

        spec = get_instrument(sym)
        ts = float(now_ts if now_ts is not None else time.time())
        raw_mid = float(mid or candidate.get("entry_price") or 0.0)
        if raw_mid <= 0.0:
            tk = market_feed.latest_tick_sync(sym) if hasattr(market_feed, "latest_tick_sync") else None
            raw_mid = float(getattr(tk, "price", 0.0) or 0.0)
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
                    source="LIVE_QUANT_SIGNAL",
                    now_ts=ts,
                )
                self._seen_signal_bars[bar_key] = sig_bar_ts
                opened_by_mode[m_id] = pos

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
            tp1_px = tp1_hint if tp1_hint > unit_fill else (unit_fill + risk_dist * 1.45)
            tp2_px = tp2_hint if tp2_hint > tp1_px else (unit_fill + risk_dist * 3.20)
        else:
            sl_px = sl_hint if sl_hint > unit_fill else (unit_fill + eff_atr * 1.45)
            risk_dist = max(sl_px - unit_fill, unit_fill * 0.0012, spec.pip_size * 4.0)
            sl_px = unit_fill + risk_dist
            tp1_px = tp1_hint if (0.0 < tp1_hint < unit_fill) else (unit_fill - risk_dist * 1.45)
            tp2_px = tp2_hint if (0.0 < tp2_hint < tp1_px) else (unit_fill - risk_dist * 3.20)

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
            "entry_slippage_usd": round(entry_slip_usd, 5),
            "funding_fee_usd": 0.0,
            "last_funding_bucket": int(now_ts // 28800),
            "tp1_hit": False,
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
        Evaluates all open Arena positions on `symbol` at tick speed (`SL`, `+1.45R TP1` `25%` partial +
        `+0.25R` BE lock, `3.0x ATR` Chandelier runner, `TP2`, 8h funding, and mode stagnation scratch).
        """
        await self.ensure_initialized()
        sym = symbol.strip().upper()
        if sym not in INSTRUMENTS:
            return []
        if not any(p["symbol"] == sym for p in self.open_positions.values()):
            return []
        if not ignore_schedule_for_test and not evaluate_market_schedule(sym).market_open:
            return []

        spec = get_instrument(sym)
        ts = float(now_ts if now_ts is not None else time.time())
        b_px, a_px, _ = compute_live_bid_ask(spec, mid, bid=bid, ask=ask, spread_pips=spread_pips)

        closed_batch: list[dict[str, Any]] = []
        dirty_open: list[dict[str, Any]] = []

        async with self._lock:
            await self._roll_day_if_needed_unlocked(_day_key_tr(ts))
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

                # 8-Hour Perpetual Funding Settlement (`00:00, 08:00, 16:00 UTC`) on Crypto
                if spec.asset_class == "CRYPTO":
                    cur_bucket = int(ts // 28800)
                    prev_bucket = int(pos.get("last_funding_bucket", cur_bucket))
                    if cur_bucket > prev_bucket:
                        intervals = cur_bucket - prev_bucket
                        notional_cur = rem_qty * ((b_px + a_px) * 0.5)
                        # Longs pay positive funding; shorts pay when funding is negative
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

                # 1. Check Instant Stop-Loss / Trailing Stop Hit
                cur_sl = float(pos["stop_loss"])
                sl_triggered = (mark_px <= cur_sl) if d == "BUY" else (mark_px >= cur_sl)
                if sl_triggered:
                    reason = "TRAILING_STOP" if pos.get("tp1_hit") else "STOP_LOSS"
                    closed_tr = await self._close_position_unlocked(
                        pos, spec, b_px, a_px, reason=reason, is_stop_market=True, now_ts=ts
                    )
                    closed_batch.append(closed_tr)
                    continue

                # 2. Check Instant TP2 Full Runner Target Hit
                tp2_px = float(pos["tp2"])
                tp2_triggered = (mark_px >= tp2_px) if d == "BUY" else (mark_px <= tp2_px)
                if tp2_triggered:
                    closed_tr = await self._close_position_unlocked(
                        pos, spec, b_px, a_px, reason="TAKE_PROFIT_2", is_stop_market=False, now_ts=ts
                    )
                    closed_batch.append(closed_tr)
                    continue

                # 3. Check Instant +1.45R TP1 (`25%` Partial Close + `SL -> Entry + 0.25R` Lock)
                tp1_px = float(pos["tp1"])
                tp1_triggered = (not pos.get("tp1_hit")) and (
                    excursion_r >= 1.45 or ((mark_px >= tp1_px) if d == "BUY" else (mark_px <= tp1_px))
                )
                if tp1_triggered:
                    part_qty = rem_qty * 0.25
                    exit_act: Literal["BUY", "SELL"] = "SELL" if d == "BUY" else "BUY"
                    part_fill, part_fee, part_slip = compute_broker_fill_and_fee(
                        spec, exit_act, b_px, a_px, part_qty, atr_ratio=atr_ratio, is_stop_market=False
                    )
                    part_gross = ((part_fill - entry_px) if d == "BUY" else (entry_px - part_fill)) * part_qty
                    pos["realized_partial_pnl_usd"] = round(
                        float(pos.get("realized_partial_pnl_usd", 0.0)) + (part_gross - part_fee), 6
                    )
                    pos["partial_exit_fee_usd"] = round(
                        float(pos.get("partial_exit_fee_usd", 0.0)) + part_fee, 6
                    )
                    pos["entry_slippage_usd"] = round(
                        float(pos.get("entry_slippage_usd", 0.0)) + part_slip, 6
                    )
                    pos["remaining_qty"] = max(1e-9, rem_qty - part_qty)
                    rem_qty = float(pos["remaining_qty"])
                    pos["tp1_hit"] = True
                    # Lock stop at Entry + 0.25R so runner is guaranteed fee-positive!
                    be_lock = (entry_px + 0.25 * risk_dist) if d == "BUY" else (entry_px - 0.25 * risk_dist)
                    pos["stop_loss"] = round(
                        max(cur_sl, be_lock) if d == "BUY" else min(cur_sl, be_lock),
                        max(spec.decimals, 2),
                    )

                # 4. Chandelier 3.0x ATR Runner Ratchet after TP1
                if pos.get("tp1_hit"):
                    fav_px = float(pos["highest_favorable_px"])
                    if d == "BUY":
                        cand_trail = fav_px - 3.0 * eff_atr
                        if cand_trail > float(pos["stop_loss"]):
                            pos["stop_loss"] = round(cand_trail, max(spec.decimals, 2))
                    else:
                        cand_trail = fav_px + 3.0 * eff_atr
                        if cand_trail < float(pos["stop_loss"]):
                            pos["stop_loss"] = round(cand_trail, max(spec.decimals, 2))

                # 5. Mode-Specific Stagnation Scratch Exit
                if (
                    not pos.get("tp1_hit")
                    and int(pos.get("bars_held", 0)) >= m_spec.stagnation_bars
                    and float(pos.get("mfe_r", 0.0)) < 0.45
                    and -0.35 <= excursion_r <= 0.12
                ):
                    closed_tr = await self._close_position_unlocked(
                        pos, spec, b_px, a_px, reason="STAGNATION_EXIT", is_stop_market=False, now_ts=ts
                    )
                    closed_batch.append(closed_tr)
                    continue

                # Refresh live unrealized P&L (including partial banked P&L, entry fee, and funding)
                rem_gross = ((mark_px - entry_px) if d == "BUY" else (entry_px - mark_px)) * rem_qty
                est_exit_fee = rem_qty * mark_px * (0.00050 if spec.asset_class == "CRYPTO" else 0.00004)
                net_unrl = (
                    float(pos.get("realized_partial_pnl_usd", 0.0))
                    + rem_gross
                    - float(pos.get("entry_fee_usd", 0.0))
                    - est_exit_fee
                    - float(pos.get("funding_fee_usd", 0.0))
                )
                init_risk = max(0.05, float(pos.get("initial_risk_usd", 1.0)))
                pos["unrealized_pnl_usd"] = round(net_unrl, 3)
                pos["unrealized_r"] = round(net_unrl / init_risk, 3)
                dirty_open.append(pos)

            if dirty_open:
                conn = await self._connect()
                try:
                    for dp in dirty_open:
                        await conn.execute(
                            "UPDATE arena_open_positions SET payload_json = ? WHERE id = ?",
                            (json.dumps(dp, ensure_ascii=False), dp["id"]),
                        )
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
        mfe_r = max(float(pos.get("mfe_r", 0.0)), max(0.0, realized_r))
        mae_r = max(abs(float(pos.get("mae_r", 0.0))), max(0.0, -realized_r))

        day_tr = _day_key_tr(now_ts)
        now_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()

        # 1. Update Mode Portfolio Accounting (Daily + Cumulative)
        port = self.portfolios[mode_id]
        port["closed_trades"] = int(port["closed_trades"]) + 1
        port["today_closed_trades"] = int(port["today_closed_trades"]) + 1
        port["realized_equity_usd"] = round(float(port["realized_equity_usd"]) + net_pnl_usd, 4)
        port["today_net_pnl_usd"] = round(float(port["today_net_pnl_usd"]) + net_pnl_usd, 4)
        port["total_fees_usd"] = round(float(port["total_fees_usd"]) + total_fees_usd, 4)
        port["today_fees_usd"] = round(float(port["today_fees_usd"]) + total_fees_usd, 4)
        port["total_slippage_usd"] = round(float(port["total_slippage_usd"]) + total_slip_usd, 4)
        port["today_slippage_usd"] = round(float(port["today_slippage_usd"]) + total_slip_usd, 4)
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

        # 3. Deduplicated Setup Feature Ingestion into Brain `v11.3` (`Zero 3x Duplication`!)
        l_hash = compute_arena_lesson_hash(
            spec.symbol,
            str(pos.get("timeframe") or "15m"),
            int(pos.get("signal_bar_ts") or 0),
            d,
        )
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
                    "realized_pnl": round(net_pnl_usd, 4),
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
                    pathology=reason,
                )
                ai_lesson_tr = str(delta.get("ai_lesson_tr") or "")
            except Exception as exc:
                logger.warning("[Arena3Mode] Brain lesson ingest warning: %s", exc)
                ai_lesson_tr = (
                    f"🧬 Tekil kurulum ({spec.symbol} {realized_r:+.2f}R) kaydedildi · "
                    f"Mod Öğrenici ({ARENA_MODE_SPECS[mode_id].short_tr}) güncellendi."
                )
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
        if sym not in INSTRUMENTS:
            raise HTTPException(status_code=400, detail=f"Bilinmeyen parite: {sym}")
        if not ignore_schedule_for_test and not evaluate_market_schedule(sym).market_open:
            raise HTTPException(status_code=400, detail=f"{sym} piyasası şu an kapalı; açık kripto veya aktif seans paritesi seçin.")

        spec = get_instrument(sym)
        tk = await market_feed.get_latest_tick(sym)
        px = float(getattr(tk, "price", 0.0) or 0.0)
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
                spec = get_instrument(pos["symbol"])
                if bid_override is not None and ask_override is not None:
                    b_px, a_px = float(bid_override), float(ask_override)
                else:
                    tk = None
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

        sig = brain_service.get_brain_generation_signature()
        gen_num = int(sig.get("brain_generation", 1) or 1)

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
            "unique_lessons_today": self.unique_lessons_today,
            "unique_lessons_total": self.unique_lessons_total,
            "ai_mode_recommendation": ai_rec,
            "modes": modes_map,
            "open_positions": sorted(
                list(self.open_positions.values()),
                key=lambda x: float(x.get("opened_ts", 0.0)),
                reverse=True,
            ),
            "recent_closed_trades": list(self.recent_closed[:60]),
            "push_settings": self.push_service.public_settings(),
        }
        snap["copyable_daily_report_text"] = format_daily_3mode_push_text(snap, day_key_tr=today_tr)["full_text"]
        return snap

    async def get_state(self) -> dict[str, Any]:
        await self.ensure_initialized()
        now_ts = time.time()
        today_tr = _day_key_tr(now_ts)
        async with self._lock:
            await self._roll_day_if_needed_unlocked(today_tr)
            return self._build_state_unlocked(now_ts, today_tr)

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


live_arena_engine = LiveThreeModeArenaEngine()


async def background_live_arena_loop() -> None:
    """
    24/7 Supervised Background Loop for `LiveThreeModeArenaEngine`:
      1. Every `1.5s`, marks all open Arena positions to real live exchange ticks (`SL/TP1/TP2/Trail/Funding`).
      2. Every `12s`, scans open live instruments (`market_open == True`) on closed real candles (`synthetic == False`)
         through `Quant v11.3` (`evaluate_quant_v10_entry`) and routes signals into `SNIPER` · `BALANCED` · `ACTIVE`.
      3. Evaluates `23:55 TSİ` (configurable) automatic daily mobile push dispatch once per day.
    """
    from app.quant.alpha_v10 import evaluate_quant_v10_entry
    from app.quant.crypto_orderflow import split_closed_vs_forming_candles
    from app.services.auto_stream import auto_stream

    await live_arena_engine.ensure_initialized()
    await asyncio.sleep(6.0)
    last_scan_ts = 0.0
    last_push_check_ts = 0.0

    while True:
        try:
            now_ts = time.time()

            # 1. Fast 1.5s Live-Tick Execution & Exit Management on Open Positions
            if live_arena_engine.open_positions:
                open_syms = {p["symbol"] for p in live_arena_engine.open_positions.values()}
                for sym in open_syms:
                    if not evaluate_market_schedule(sym).market_open:
                        continue
                    try:
                        tk = await market_feed.get_latest_tick(sym)
                    except Exception:
                        tk = None
                    if tk is not None and float(getattr(tk, "price", 0.0) or 0.0) > 0.0:
                        await live_arena_engine.process_live_tick(
                            sym,
                            float(tk.price),
                            bid=getattr(tk, "bid", None),
                            ask=getattr(tk, "ask", None),
                            spread_pips=getattr(tk, "spread_pips", None),
                            now_ts=now_ts,
                        )

            # 2. Closed-Bar Quant v11.3 Multi-Mode Scanner every 12s (`market_open == True` strictly)
            if (now_ts - last_scan_ts) >= 12.0:
                last_scan_ts = now_ts
                for sym, spec in INSTRUMENTS.items():
                    if not evaluate_market_schedule(sym).market_open:
                        continue
                    try:
                        tk = await market_feed.get_latest_tick(sym)
                    except Exception:
                        continue
                    if tk is None or getattr(tk, "status", "LIVE") == "MARKET_CLOSED":
                        continue
                    px = float(getattr(tk, "price", 0.0) or 0.0)
                    if px <= 0.0:
                        continue

                    for tf_scan, st_name in (("5m", "SCALP"), ("15m", "INTRADAY")):
                        raw_bars = ring_store.get_candles(sym, tf_scan) or []
                        real_bars = [b for b in raw_bars if not b.get("synthetic")]
                        if len(real_bars) < 28:
                            continue
                        closed_bars, _, _ = split_closed_vs_forming_candles(real_bars, tf_scan)
                        eff_bars = closed_bars if len(closed_bars) >= 24 else real_bars[:-1]
                        if len(eff_bars) < 24:
                            continue

                        base_sig = auto_stream.active_signals.get((sym, st_name))
                        q_eval = await asyncio.to_thread(
                            evaluate_quant_v10_entry,
                            spec=spec,
                            live_price=px,
                            spread_pips=float(getattr(tk, "spread_pips", 0.6) or 0.6),
                            bars=eff_bars,
                            base_signal=base_sig,
                            style=st_name,
                            base_stake_usd=20.0,
                            max_stake_usd=50.0,
                            min_confluence_score=55.0,
                            min_ml_win_prob=47.0,
                            min_net_rr=1.55,
                            min_ev_r=0.07,
                            use_calibration_rules=True,
                            use_news_shield=True,
                            allow_cold_bars_signal=False,
                        )
                        if not q_eval.get("approved") or q_eval.get("direction") not in ("BUY", "SELL"):
                            continue

                        last_closed_ts = int(eff_bars[-1].get("time") or int(now_ts // 300) * 300)
                        cand = {
                            "symbol": sym,
                            "direction": q_eval["direction"],
                            "timeframe": tf_scan,
                            "signal_bar_ts": last_closed_ts,
                            "entry_price": px,
                            "stop_loss": float(q_eval.get("stop_loss") or 0.0),
                            "tp1": float(q_eval.get("tp1") or 0.0),
                            "tp2": float(q_eval.get("tp2") or 0.0),
                            "score": float(q_eval.get("confluence_score", q_eval.get("ml_prob_pct", 62.0)) or 62.0),
                            "meta_prob": float(q_eval.get("ml_prob_pct", 55.0) or 55.0) / 100.0,
                            "ev_r": float(q_eval.get("expected_value_r", 0.15) or 0.15),
                            "quant_regime": str(q_eval.get("quant_regime") or "TREND_EXPANSION"),
                            "features": q_eval.get("features") or {},
                            "synthetic": False,
                        }
                        await live_arena_engine.evaluate_signal_across_modes(
                            cand,
                            bid=getattr(tk, "bid", None),
                            ask=getattr(tk, "ask", None),
                            mid=px,
                            spread_pips=getattr(tk, "spread_pips", None),
                            now_ts=now_ts,
                        )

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
