"""Pydantic domain schemas for QUANTUM EDGE."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


AssetClass = Literal["CRYPTO", "COMMODITIES", "FOREX", "INDICES"]
Direction = Literal["BUY", "SELL", "NEUTRAL"]
SignalStatus = Literal["QUALIFIED", "MONITORING", "BLOCKED", "EXPIRED"]
BrokerType = Literal["PAPER", "TEST_PAPER", "CCXT", "XM_MT5"]
AlphaPreset = Literal["SNIPER", "BALANCED", "ACTIVE", "CUSTOM"]
TimeframeScope = Literal["SCALP", "INTRADAY", "SWING"]
TradingStyle = Literal["SCALP", "INTRADAY", "SWING"]
TrendRegime = Literal["STRONG_TREND", "MODERATE_TREND", "RANGING_CHOP"]


class InstrumentSpec(BaseModel):
    symbol: str
    display_name: str
    asset_class: AssetClass
    engine_key: Literal["crypto", "gold_smc", "forex_majors"]
    engine_label: str
    decimals: int
    pip_size: float
    contract_size: float
    max_spread_pips: float
    tv_symbol: str = ""


class CandleBar(BaseModel):
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class TickSnapshot(BaseModel):
    symbol: str
    price: float
    bid: float
    ask: float
    spread_pips: float
    change_24h_pct: float
    volume_24h: float
    dxy_proxy: Optional[float] = None
    dxy_change_pct: Optional[float] = None
    funding_rate: Optional[float] = None
    open_interest_delta_pct: Optional[float] = None
    timestamp: int
    source: str = ""  # e.g. "BINANCE WS", "SWISSQUOTE SPOT", "XM MT5", "YFINANCE"
    provider_symbol: str = ""
    tv_symbol: str = ""
    market_open: bool = True
    status: str = "LIVE"  # LIVE | MARKET_CLOSED | DELAYED | DISCONNECTED
    status_label_tr: str = ""
    reopens_at_tr: str = ""
    quote_age_sec: float = 0.0
    tick_age_ms: int = 0
    daily_open_price: Optional[float] = None
    daily_change_anchor: str = "UTC 00:00"
    is_fallback: bool = False
    scalp_locked: bool = False
    feed_badge_tr: str = ""
    spread_estimated: bool = False


class ChartZoneOverlay(BaseModel):
    id: str
    kind: Literal["OB_BULL", "OB_BEAR", "FVG_BULL", "FVG_BEAR"]
    label: str
    start_time: int
    end_time: int
    high: float
    low: float
    mitigated: bool = False


class ChartPriceLine(BaseModel):
    id: str
    label: str
    price: float
    color: str
    style: Literal["solid", "dashed", "dotted"] = "dashed"
    category: Literal["LEVEL", "LIQUIDITY", "ORB"] = "LEVEL"


class ChartMarker(BaseModel):
    time: int
    position: Literal["aboveBar", "belowBar"]
    color: str
    shape: Literal["arrowUp", "arrowDown", "circle", "square"]
    text: str


class IndicatorPoint(BaseModel):
    time: int
    value: float


class IndicatorSeries(BaseModel):
    ema20: list[IndicatorPoint] = Field(default_factory=list)
    ema50: list[IndicatorPoint] = Field(default_factory=list)
    ema200: list[IndicatorPoint] = Field(default_factory=list)
    vwap: list[IndicatorPoint] = Field(default_factory=list)


class PillarBreakdown(BaseModel):
    technical_score: float = Field(..., ge=0, le=100)
    momentum_score: float = Field(..., ge=0, le=100)
    ai_sentiment_score: float = Field(..., ge=0, le=100)
    rr_spread_score: float = Field(..., ge=0, le=100)
    weighted_total: float = Field(..., ge=0, le=100)


class SignalRecord(BaseModel):
    id: str
    symbol: str
    display_name: str
    asset_class: AssetClass
    engine_key: str
    timeframe: str
    style: TradingStyle = "INTRADAY"
    htf_bias: str
    direction: Direction
    status: SignalStatus
    confidence: int = Field(..., ge=0, le=100)
    pillars: PillarBreakdown
    entry_low: float
    entry_high: float
    stop_loss: float
    sl_pct: float
    tp1: float
    tp2: float
    tp3: float
    rr_ratio: float
    spread_pips: float
    pattern_name: str
    ai_news_check: str
    ai_provider: str
    reasoning: str
    block_reason: Optional[str] = None
    recommended_leverage: int = 1
    projected_roe_pct: float = 0.0
    projected_roe_tp2_pct: float = 0.0
    liquidation_price: float = 0.0
    broker_leverage_ratio: str = ""
    ml_win_prob: float = 55.0
    active_regime: str = "LOW_VOL"
    quant_regime: str = "TREND_EXPANSION"
    quant_regime_tr: str = "Trend Kırılım"
    hurst_proxy: float = 0.52
    kaufman_er: float = 0.35
    meta_prob_pct: float = 55.0
    expected_value_r: float = 0.22
    kelly_mult: float = 1.0
    pair_tier: Literal["FOCUS", "FOCUS_FEED_LOCKED", "ACTIVE", "OBSERVATION", "QUARANTINED", "UNVERIFIED"] = "ACTIVE"
    cost_to_tp1_pct: float = 0.0
    killzone_label: str = ""
    is_a_plus: bool = False
    can_execute: bool = False
    ai_news_has_data: bool = False
    news_guard_active: bool = False
    shockwave_active: bool = False
    shockwave_note_tr: str = ""
    priced_in_warning: bool = False
    priced_in_note_tr: str = ""
    top_news_catalyst_tr: str = ""
    causal_chain_tr: str = ""
    news_source_type: str = ""
    created_at: str


class PairAnalysisResponse(BaseModel):
    symbol: str
    timeframe: str
    tick: TickSnapshot
    candles: list[CandleBar]
    indicators: IndicatorSeries
    zones: list[ChartZoneOverlay]
    price_lines: list[ChartPriceLine]
    markers: list[ChartMarker]
    signal: SignalRecord
    engine_metrics: dict[str, Any] = Field(default_factory=dict)


class NewsItem(BaseModel):
    id: str
    title: str
    title_tr: str = ""
    original_title: str = ""
    source: str
    source_type: Literal["X_TWEET", "MACRO_WIRE", "EXCHANGE_ALERT", "ECONOMIC_CALENDAR"] = "MACRO_WIRE"
    source_handle: str = ""
    credibility_tier: str = "TIER_2_VERIFIED_DESK"
    corroboration_count: int = 1
    published_at: str
    assets: list[str]
    sentiment_score: float  # -1.0 to +1.0
    urgency_score: int = 50
    impact: Literal["HIGH", "MEDIUM", "LOW"]
    ai_summary: str
    summary_tr: str = ""
    causal_chain_tr: str = ""
    symbol_impacts: dict[str, float] = Field(default_factory=dict)
    priced_in: bool = False
    priced_in_note_tr: str = ""
    shockwave_active: bool = False
    learned_reliability_weight: float = 1.0
    reliability_pct: int = 78
    provider: str
    url: str = ""


class EconomicEvent(BaseModel):
    id: str
    currency: str
    title: str
    impact: Literal["HIGH", "MEDIUM", "LOW"]
    scheduled_utc: str
    minutes_until: int
    forecast: str
    previous: str
    guard_active: bool


class RecipientCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    phone: str = Field(..., min_length=6, max_length=30)
    assigned_pairs: list[str] = Field(default_factory=lambda: ["ALL"])
    min_confidence: int = Field(default=75, ge=50, le=100)
    enabled: bool = True


class RecipientRecord(RecipientCreate):
    id: str
    created_at: str


class WhatsAppDeliveryRecord(BaseModel):
    id: str
    signal_id: str
    symbol: str
    recipient_id: str
    recipient_name: str
    recipient_phone: str
    status: Literal["DELIVERED", "FAILED", "DEMO_PREVIEW"]
    mode: str
    latency_ms: int
    message_preview: str
    error: Optional[str] = None
    sent_at: str


class GuardrailsConfig(BaseModel):
    auto_execute_enabled: bool = False
    kill_switch_active: bool = False
    active_broker: BrokerType = "PAPER"
    max_risk_per_trade_pct: float = Field(default=1.0, ge=0.1, le=5.0)
    max_daily_drawdown_pct: float = Field(default=3.0, ge=0.5, le=15.0)
    max_open_positions: Optional[int] = Field(default=None, ge=0, le=500)
    news_guard_block: bool = True
    min_confidence_exec: int = Field(default=75, ge=60, le=100)
    max_leverage: int = Field(default=5, ge=1, le=50)
    default_leverage_mode: Literal["AUTO", "3", "5", "10", "20"] = "AUTO"
    mt5_account_leverage: Literal[100, 200, 500] = 200
    a_plus_only_mode: bool = False
    focus_pairs_only: bool = True
    graduated_live_ramp: bool = True
    live_executions_completed: int = 0
    crypto_roundtrip_fee_pct: float = Field(default=0.08, ge=0.0, le=0.5)
    crypto_slippage_pct: float = Field(default=0.025, ge=0.0, le=0.5)
    gold_spread_usd: float = Field(default=0.35, ge=0.05, le=2.0)
    fx_spread_pips: float = Field(default=1.1, ge=0.1, le=5.0)


class TradePosition(BaseModel):
    id: str
    signal_id: Optional[str] = None
    symbol: str
    direction: Literal["BUY", "SELL"]
    broker: BrokerType
    quantity: float
    entry_price: float
    current_price: float
    stop_loss: float
    tp1: float
    tp2: float
    tp3: float
    unrealized_pnl: float
    realized_pnl: float = 0.0
    status: Literal["OPEN", "CLOSED"]
    close_reason: Optional[str] = None
    opened_at: str
    closed_at: Optional[str] = None
    leverage: float = 1.0
    effective_leverage: float = 1.0
    broker_leverage_ratio: str = ""
    margin_used: float = 0.0
    notional_size: float = 0.0
    liquidation_price: float = 0.0
    roe_pct: float = 0.0
    account_id: Optional[str] = None
    # Live TP1 scale-out / fee-plus breakeven / Chandelier trailing state (parity with Walk-Forward)
    initial_quantity: float = 0.0
    initial_stop_loss: float = 0.0
    tp1_hit: bool = False
    breakeven_armed: bool = False
    best_price: float = 0.0
    mfe_r: float = 0.0
    mae_r: float = 0.0
    entry_snapshot_json: str = "{}"
    lot_size: float = 0.0
    contract_size: float = 1.0


class ManualOrderRequest(BaseModel):
    symbol: str
    direction: Literal["BUY", "SELL"]
    broker: Optional[BrokerType] = None
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    tp1: Optional[float] = None
    tp2: Optional[float] = None
    tp3: Optional[float] = None
    signal_id: Optional[str] = None
    leverage: Optional[int] = Field(default=None, ge=1, le=500)
    account_id: Optional[str] = None
    quantity_override: Optional[float] = None
    lot_size: Optional[float] = Field(default=None, gt=0.0)
    budget_usd: Optional[float] = Field(default=None, ge=1.0, le=1_000_000.0)
    risk_pct: Optional[float] = Field(default=None, ge=0.1, le=25.0)
    bypass_legacy_auto_toggle: bool = False
    entry_snapshot_json: Optional[str] = None


class PaperResetRequest(BaseModel):
    new_balance_usd: Optional[float] = Field(default=None, ge=1.0, le=1000000.0)


class RuntimeSettingsUpdate(BaseModel):
    groq_api_key: Optional[str] = None
    groq_model: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    xai_api_key: Optional[str] = None
    custom_x_watchlist: Optional[str] = None
    mobile_hide_idle_bar: Optional[bool] = None
    mobile_shock_alerts: Optional[bool] = None
    meta_wa_token: Optional[str] = None
    meta_wa_phone_id: Optional[str] = None
    ccxt_exchange: Optional[str] = None
    ccxt_api_key: Optional[str] = None
    ccxt_api_secret: Optional[str] = None
    ccxt_sandbox: Optional[bool] = None
    mt5_login: Optional[str] = None
    mt5_password: Optional[str] = None
    mt5_server: Optional[str] = None
    mt5_path: Optional[str] = None


class AlphaFactorBreakdown(BaseModel):
    rr_score: float = Field(..., ge=0, le=100)
    trend_momentum_score: float = Field(..., ge=0, le=100)
    volatility_expansion_score: float = Field(..., ge=0, le=100)
    ai_catalyst_score: float = Field(..., ge=0, le=100)
    historical_expectancy_score: float = Field(..., ge=0, le=100)


class AlphaFilterConfig(BaseModel):
    preset: AlphaPreset = "BALANCED"
    strictness: int = Field(default=55, ge=0, le=100)
    min_alpha_score: int = Field(default=78, ge=60, le=95)
    min_rr: float = Field(default=2.2, ge=1.5, le=4.0)
    strong_trend_only: bool = False
    asset_class: Literal["ALL", "CRYPTO", "COMMODITIES", "FOREX", "INDICES"] = "ALL"
    timeframe_scope: TimeframeScope = "INTRADAY"
    cooldown_minutes: Literal[5, 15, 30, 60] = 15
    whatsapp_auto_forward_top3: bool = False


class AlphaOpportunity(BaseModel):
    rank: int
    signal_id: str
    symbol: str
    display_name: str
    asset_class: AssetClass
    engine_key: str
    timeframe: str
    direction: Direction
    price: float
    change_24h_pct: float
    alpha_score: int = Field(..., ge=0, le=100)
    factors: AlphaFactorBreakdown
    projected_profit_pct: float
    rr_ratio: float
    entry_low: float
    entry_high: float
    stop_loss: float
    tp1: float
    tp2: float
    tp3: float
    trend_lock_passed: bool
    trend_lock_label: str
    trend_regime: TrendRegime
    adx: float
    chop_index: float = 50.0
    squeeze_active: bool
    killzone_active: bool
    ai_catalyst: str
    win_rate_pct: float
    profit_factor: float
    spread_pips: float
    max_spread_pips: float
    spread_ok: bool
    sparkline: list[float] = Field(default_factory=list)
    passes_filter: bool
    filter_reasons: list[str] = Field(default_factory=list)
    cooldown_remaining_sec: int = 0
    recommended_leverage: int = 1
    projected_roe_pct: float = 0.0
    liquidation_price: float = 0.0
    broker_leverage_ratio: str = ""
    ml_win_prob: float = 55.0
    bandit_priority: float = 50.0
    active_regime: str = "LOW_VOL"
    market_open: bool = True
    feed_status: str = "LIVE"
    reopens_at_tr: str = ""
    tier_status: Literal["FOCUS", "ACTIVE", "CALIBRATION", "QUARANTINE"] = "ACTIVE"
    tier_label_tr: str = "✅ Aktif"
    sample_trades: int = 0
    nearest_direction: Literal["BUY", "SELL"] = "BUY"
    trigger_price: float = 0.0
    trigger_distance_pct: float = 0.0
    missing_for_trigger_tr: str = ""
    alpha_edge_score: float = 0.0
    radar_mode: Literal["QUALIFIED", "NEAR_BREAKOUT"] = "NEAR_BREAKOUT"
    signal: SignalRecord


class AlphaScannerResponse(BaseModel):
    filter: AlphaFilterConfig
    total_monitored: int
    trend_locked_count: int
    passing_count: int
    filtered_out_count: int
    top3: list[AlphaOpportunity] = Field(default_factory=list)
    radar_top3: list[AlphaOpportunity] = Field(default_factory=list)
    opportunities: list[AlphaOpportunity] = Field(default_factory=list)
    unavailable: list[str] = Field(default_factory=list)
    updated_at: str


class StyleSignalsResponse(BaseModel):
    style: Literal["ALL", "SCALP", "INTRADAY", "SWING"]
    signals: list[SignalRecord] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    unavailable: list[str] = Field(default_factory=list)
    updated_at: str
