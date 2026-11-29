"""Pydantic schemas for the Simulation Lab, NewsSyncOptimizer and 72H Autonomous Trial."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

BookName = Literal["MANUAL", "TRIAL"]
NewsLabel = Literal["STRONG_TAILWIND", "TAILWIND", "NEUTRAL", "UNCERTAIN", "CONTRADICTION"]
TrialStatus = Literal["IDLE", "RUNNING", "PAUSED", "COMPLETED"]
TrialIntensityMode = Literal["ACTIVE_AI_TRAIN", "BALANCED", "SNIPER"]
PositionStage = Literal["INITIAL", "TP1_SCALED", "TP2_TRAILING", "EXTENDED"]
EventKind = Literal[
    "ENTRY",
    "SCALE_OUT",
    "BREAKEVEN",
    "TRAIL",
    "NEWS_TIGHTEN",
    "NEWS_BLOCK",
    "PRECISION_EXIT",
    "STOP",
    "TARGET",
    "MANUAL_CLOSE",
    "TRIAL",
]
Verdict = Literal["NOT_STARTED", "IN_PROGRESS", "READY_FOR_LIVE", "NOT_READY"]


class NewsSyncDecision(BaseModel):
    symbol: str
    direction: str
    raw_sentiment: float
    news_weight: float  # directional alignment, -1 (contradicts) .. +1 (confirms)
    impact_label: NewsLabel
    entry_priority_boost: float
    size_multiplier: float
    trail_atr_mult: float
    allow_tp_extension: bool
    tighten_stop: bool
    force_exit: bool
    guard_active: bool
    headline: str
    provider: str
    rationale: str
    evaluated_ts: float


class SimEvent(BaseModel):
    id: str
    ts: str
    book: BookName
    position_id: str
    symbol: str
    kind: EventKind
    message: str
    news_weight: float = 0.0
    news_driven: bool = False
    pnl: float = 0.0


class SimPosition(BaseModel):
    id: str
    book: BookName
    symbol: str
    display_name: str
    asset_class: str
    direction: Literal["BUY", "SELL"]
    decimals: int
    data_source: str = "SYNTHETIC"
    entry_price: float
    current_price: float
    initial_qty: float
    remaining_qty: float
    initial_stop: float
    stop_loss: float
    tp1: float
    tp2: float
    tp3: float
    risk_per_unit: float
    initial_risk_usd: float
    risk_pct: float
    atr: float
    confidence: int
    alpha_score: int
    stage: PositionStage = "INITIAL"
    breakeven_active: bool = False
    trailing_active: bool = False
    tp_extension: bool = False
    best_price: float
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    r_multiple: float = 0.0
    news_weight_entry: float = 0.0
    news_label_entry: str = "NEUTRAL"
    news_weight_current: float = 0.0
    news_label_current: str = "NEUTRAL"
    news_size_multiplier: float = 1.0
    news_tightened: bool = False
    pre_news_stop: Optional[float] = None
    news_protected_pnl: float = 0.0
    last_trail_logged: Optional[float] = None
    status: Literal["OPEN", "CLOSED"] = "OPEN"
    exit_reason: Optional[str] = None
    exit_price: Optional[float] = None
    news_driven_exit: bool = False
    opened_at: str
    opened_ts: float
    closed_at: Optional[str] = None
    closed_ts: Optional[float] = None
    hold_minutes: float = 0.0
    leverage: float = 1.0
    effective_leverage: float = 1.0
    broker_leverage_ratio: str = ""
    margin_used: float = 0.0
    notional_size: float = 0.0
    liquidation_price: float = 0.0
    roe_pct: float = 0.0
    mfe_r: float = 0.0
    mae_r: float = 0.0
    entry_snapshot_json: str = "{}"
    regime_mode: str = "TREND"
    fee_usd: float = 0.0
    brain_trained: bool = False
    train_attempts: int = 0
    ai_lesson_tr: str = ""
    lesson_id: str = ""


class EquityPoint(BaseModel):
    t: int
    equity: float


class SimBook(BaseModel):
    name: BookName
    starting_equity: float = 100.0
    balance: float = 100.0
    positions: list[SimPosition] = Field(default_factory=list)
    closed: list[SimPosition] = Field(default_factory=list)
    events: list[SimEvent] = Field(default_factory=list)
    equity_curve: list[EquityPoint] = Field(default_factory=list)
    peak_equity: float = 100.0
    max_drawdown_pct: float = 0.0
    last_curve_ts: float = 0.0
    total_entries: int = 0
    news_boosted_entries: int = 0
    news_blocked_entries: int = 0
    news_tightened_stops: int = 0


class ElitePair(BaseModel):
    rank: int = 0
    symbol: str
    display_name: str
    asset_class: str
    direction: str
    decimals: int
    alpha_score: int
    adx: float
    chop: float
    rr_ratio: float
    projected_profit_pct: float
    spread_pips: float
    max_spread_pips: float
    trend_lock_passed: bool
    trend_lock_label: str
    news_weight: float
    news_label: str
    composite: float
    eligible: bool
    reasons: list[str] = Field(default_factory=list)
    reasons_tr: list[str] = Field(default_factory=list)
    data_source: str = "SYNTHETIC"
    price: float = 0.0
    market_open: bool = True
    feed_status: str = "LIVE"
    slot_type: str = "STANDBY_OPEN"
    readiness_pct: int = 0
    gate_checks: list[dict[str, Any]] = Field(default_factory=list)
    trigger_note_tr: str = ""
    nearest_direction: str = "BUY"


class TrialScanTelemetry(BaseModel):
    scan_seq: int = 0
    open_markets_count: int = 0
    total_markets_count: int = 80
    top_symbol: str = ""
    top_direction: str = "BUY"
    top_score: int = 0
    top_rr: float = 0.0
    top_regime: str = "TREND"
    last_action_tr: str = "72S otonom tarayıcı açık piyasaları izliyor"
    lessons_from_72h: int = 0
    last_scan_ts_ms: int = 0


class TrialState(BaseModel):
    status: TrialStatus = "IDLE"
    intensity_mode: TrialIntensityMode = "ACTIVE_AI_TRAIN"
    duration_sec: int = 72 * 3600
    accumulated_sec: float = 0.0
    resumed_ts: Optional[float] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    elite_pairs: list[ElitePair] = Field(default_factory=list)
    standby_pairs: list[ElitePair] = Field(default_factory=list)
    last_selection_ts: float = 0.0
    total_entries: int = 0
    scan_seq: int = 0
    lessons_from_72h: int = 0
    last_action_tr: str = ""


class TrialStatusView(BaseModel):
    status: TrialStatus
    intensity_mode: TrialIntensityMode = "ACTIVE_AI_TRAIN"
    duration_sec: int
    elapsed_sec: float
    remaining_sec: float
    progress_pct: float
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    elite_count: int
    total_entries: int
    last_selection_at: Optional[str] = None
    scan_seq: int = 0
    lessons_from_72h: int = 0
    last_action_tr: str = ""


class PairScore(BaseModel):
    symbol: str
    trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate_pct: float = 0.0
    profit_factor: float = 0.0
    net_pnl: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    max_drawdown_usd: float = 0.0
    avg_hold_minutes: float = 0.0
    news_protected_pnl: float = 0.0
    news_exits: int = 0
    open_positions: int = 0


class ReadinessCheck(BaseModel):
    label: str
    passed: bool
    value: str


class Scorecard(BaseModel):
    pairs: list[PairScore] = Field(default_factory=list)
    totals: PairScore
    equity: float
    return_pct: float
    max_drawdown_pct: float
    verdict: Verdict
    verdict_note: str
    checks: list[ReadinessCheck] = Field(default_factory=list)


class NewsMeter(BaseModel):
    aggregate_weight: float
    label: str
    source: str
    news_driven_exits: int
    total_exits: int
    news_tightened_stops: int
    news_boosted_entries: int
    news_blocked_entries: int
    news_protected_pnl: float
    influence_share_pct: float
    catalysts: list[dict[str, Any]] = Field(default_factory=list)


class SimOpportunity(BaseModel):
    symbol: str
    display_name: str
    asset_class: str
    direction: str
    decimals: int
    price: float
    alpha_score: int
    rr_ratio: float
    projected_profit_pct: float
    entry_low: float
    entry_high: float
    stop_loss: float
    tp1: float
    tp2: float
    tp3: float
    trend_regime: str
    passes_filter: bool
    news_weight: float
    news_label: str
    news_headline: str
    ai_catalyst: str
    data_source: str
    recommended_leverage: int = 1
    projected_roe_pct: float = 0.0
    liquidation_price: float = 0.0
    broker_leverage_ratio: str = ""
    is_near_breakout: bool = False
    market_open: bool = True
    trigger_price: float = 0.0
    trigger_distance_pct: float = 0.0
    missing_for_trigger_tr: str = ""


class BookSummary(BaseModel):
    name: BookName
    starting_equity: float
    balance: float
    unrealized_pnl: float
    equity: float
    return_pct: float
    open_positions: int
    closed_trades: int
    max_drawdown_pct: float


class DataMode(BaseModel):
    live_symbols: list[str] = Field(default_factory=list)
    delayed_symbols: list[str] = Field(default_factory=list)
    stale_symbols: list[str] = Field(default_factory=list)
    disconnected_symbols: list[str] = Field(default_factory=list)
    note: str


from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR


class SimStateResponse(BaseModel):
    version: str = ENGINE_VERSION
    engine_version: str = ENGINE_VERSION
    brain_version: int = ENGINE_VERSION_MAJOR
    engine_arch: str = ENGINE_ARCH
    pool_size: int = 80
    active_pairs_count: int = 50
    tp1_trigger_r: float = 1.4
    atr_trail_mult: float = 2.8
    ev_min_r: float = 0.18
    exit_physics: dict[str, Any] = Field(
        default_factory=lambda: {
            "tp1_trigger_r": 1.4,
            "tp1_partial_pct": 30,
            "mr_tp1_partial_pct": 60,
            "be_lock_r": 0.2,
            "runner_pct": 70,
            "atr_trail_mult": 2.8,
            "stagnation_bars": 16,
            "ev_min_r": 0.18,
        }
    )
    server_ts_ms: int
    trial: TrialStatusView
    books: dict[str, BookSummary]
    open_positions: list[SimPosition] = Field(default_factory=list)
    events: list[SimEvent] = Field(default_factory=list)
    news_meter: NewsMeter
    elite_pairs: list[ElitePair] = Field(default_factory=list)
    standby_pairs: list[ElitePair] = Field(default_factory=list)
    opportunities: list[SimOpportunity] = Field(default_factory=list)
    scorecard: Optional[Scorecard] = None
    equity_curves: dict[str, list[EquityPoint]] = Field(default_factory=dict)
    recent_closed: list[SimPosition] = Field(default_factory=list)
    data_mode: Optional[DataMode] = None
    universe_counts: dict[str, int] = Field(default_factory=dict)
    scan_telemetry: Optional[TrialScanTelemetry] = None


class SetTrialModeRequest(BaseModel):
    intensity_mode: TrialIntensityMode = "ACTIVE_AI_TRAIN"


class QuickEnterRequest(BaseModel):
    symbol: str = Field(..., min_length=3, max_length=20)
    leverage: Optional[int] = Field(default=None, ge=1, le=50)
    budget_usd: Optional[float] = Field(default=25.0, ge=1.0, le=1_000_000.0)
    lot_size: Optional[float] = Field(default=None, gt=0.0)
    direction: Optional[Literal["BUY", "SELL"]] = Field(default=None)


class SetSimCapitalRequest(BaseModel):
    starting_equity: float = Field(default=100.0, ge=1.0, le=1_000_000.0)
    book: Literal["ALL", "TRIAL", "MANUAL"] = "ALL"
