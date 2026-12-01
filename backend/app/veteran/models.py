"""Pydantic schemas for Veteran Market Master autonomous auditor & auto-correction engine."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


LeakType = Literal[
    "STOP_HUNT_WICK",
    "EARLY_EXIT_LEAK",
    "TOXIC_SESSION_HOURS",
    "FALSE_BREAKOUT_SPREAD",
    "NEWS_SHOCK_VULNERABILITY",
]
FixStatus = Literal["DEPLOYED", "REJECTED_NO_EDGE", "ROLLED_BACK"]
StyleType = Literal["SCALP", "INTRADAY", "SWING"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PairStyleProfile(BaseModel):
    symbol: str
    style: StyleType
    sl_atr_mult: float = Field(default=1.10, ge=0.80, le=1.75)
    tp_ext_mult: float = Field(default=1.05, ge=1.0, le=1.85)
    trailing_enabled: bool = True
    trailing_atr_mult: float = Field(default=2.20, ge=0.8, le=3.0)
    blacklisted_utc_hours: list[int] = Field(default_factory=list)
    min_volume_ratio: float = Field(default=0.95, ge=0.5, le=2.0)
    max_spread_mult: float = Field(default=1.0, ge=0.5, le=1.2)
    news_blackout_min: int = Field(default=15, ge=5, le=60)
    breakeven_trigger_r: float = Field(default=1.35, ge=0.4, le=1.8)
    version: int = 1
    updated_at: str = Field(default_factory=_now_iso)


class ReplayMetrics(BaseModel):
    trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate_pct: float = 0.0
    net_profit_pct: float = 0.0
    profit_factor: float = 0.0
    max_drawdown_pct: float = 0.0
    trade_sharpe_ratio: Optional[float] = None
    trade_sortino_ratio: Optional[float] = None
    max_consecutive_losses: int = 0
    expectancy_r: float = 0.0
    avg_leverage: float = 1.0
    net_roe_pct: float = 0.0
    gross_net_profit_pct: float = 0.0
    gross_profit_factor: float = 0.0
    total_cost_pct: float = 0.0
    fee_vetoed_trades: int = 0
    filter_vetoed_trades: int = 0


class LeakDiagnosis(BaseModel):
    leak_type: LeakType
    severity: Literal["HIGH", "MEDIUM", "LOW"]
    affected_count: int
    evidence_tr: str
    evidence_en: str
    proposed_changes: dict[str, Any] = Field(default_factory=dict)


class VeteranSnapshot(BaseModel):
    id: str
    version: int
    symbol: str
    style: str
    created_at: str
    reason_tr: str
    prior_profile: PairStyleProfile
    deployed_profile: PairStyleProfile
    rolled_back: bool = False


class VeteranCommandReceipt(BaseModel):
    id: str
    snapshot_id: Optional[str] = None
    version: int
    symbol: str
    display_name: str
    style: str
    leak_type: LeakType
    status: FixStatus
    headline_tr: str
    headline_en: str
    detail_tr: str
    detail_en: str
    before: ReplayMetrics
    after: ReplayMetrics
    profit_delta_pct: float
    win_rate_delta_pct: float
    pf_delta: float
    dd_delta_pct: float
    parameter_diff: dict[str, Any] = Field(default_factory=dict)
    trigger: str = "AUTO_AUDIT"
    created_at: str


class VeteranStateResponse(BaseModel):
    version: int = 1
    auto_audit_enabled: bool = True
    total_audits: int = 0
    total_deployed: int = 0
    total_rejected: int = 0
    total_rollbacks: int = 0
    cumulative_profit_lift_pct: float = 0.0
    avg_win_rate_lift_pct: float = 0.0
    last_audit_at: Optional[str] = None
    latest_receipt: Optional[VeteranCommandReceipt] = None
    receipts: list[VeteranCommandReceipt] = Field(default_factory=list)
    snapshots: list[VeteranSnapshot] = Field(default_factory=list)
    profiles: list[PairStyleProfile] = Field(default_factory=list)
    last_blind_replay: Optional[dict[str, Any]] = None
