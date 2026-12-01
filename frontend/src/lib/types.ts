export type AssetClass = "CRYPTO" | "COMMODITIES" | "FOREX" | "INDICES";
export type Direction = "BUY" | "SELL" | "NEUTRAL";
export type SignalStatus = "QUALIFIED" | "MONITORING" | "BLOCKED" | "EXPIRED";
export type BrokerType = "PAPER" | "TEST_PAPER" | "CCXT" | "XM_MT5";
export type NavTab =
  | "terminal"
  | "alpha"
  | "pool"
  | "simulation"
  | "veteran"
  | "engines"
  | "news"
  | "whatsapp"
  | "execution";
export type AlphaPreset = "SNIPER" | "BALANCED" | "ACTIVE" | "CUSTOM";
export type TimeframeScope = "SCALP" | "INTRADAY" | "SWING";
export type SignalStyle = "SCALP" | "INTRADAY" | "SWING";
export type TradingStyle = "ALL" | SignalStyle;
export type FeedState = "LIVE" | "MARKET_CLOSED" | "DELAYED" | "STALE" | "DISCONNECTED";
export type TrendRegime = "STRONG_TREND" | "MODERATE_TREND" | "RANGING_CHOP";

export interface TickSnapshot {
  symbol: string;
  price: number;
  bid: number;
  ask: number;
  spread_pips: number;
  change_24h_pct: number;
  volume_24h: number;
  dxy_proxy?: number | null;
  dxy_change_pct?: number | null;
  funding_rate?: number | null;
  open_interest_delta_pct?: number | null;
  timestamp: number;
  source?: string;
  provider_symbol?: string;
  tv_symbol?: string;
  market_open?: boolean;
  status?: FeedState;
  status_label_tr?: string;
  reopens_at_tr?: string;
  quote_age_sec?: number;
  tick_age_ms?: number;
  daily_open_price?: number | null;
  daily_change_anchor?: string;
  is_fallback?: boolean;
  scalp_locked?: boolean;
  feed_badge_tr?: string;
  spread_estimated?: boolean;
}

export interface FeedSymbolStatus {
  provider: string;
  provider_symbol?: string | null;
  tv_symbol?: string | null;
  market_open?: boolean;
  status_label_tr?: string;
  reopens_at_tr?: string;
  feed_badge_tr?: string | null;
  scalp_locked?: boolean;
  tick_age_ms?: number | null;
  status: FeedState;
  age_sec?: number | null;
  history?: string | null;
  has_history: boolean;
}

export interface FeedGroupStatus {
  key: string;
  label: string;
  state: FeedState;
  badge: string;
  total: number;
  live: number;
  market_closed?: number;
  delayed: number;
  stale: number;
  disconnected: number;
}

export interface FeedProviderHealth {
  name: string;
  label: string;
  connected: boolean;
  last_ok_ts: number;
  last_error?: string | null;
}

export interface FeedStatusResponse {
  ts: number;
  groups: FeedGroupStatus[];
  providers: FeedProviderHealth[];
  symbols: Record<string, FeedSymbolStatus>;
}

export interface InstrumentWithTick {
  symbol: string;
  display_name: string;
  asset_class: AssetClass;
  engine_key: "crypto" | "gold_smc" | "forex_majors";
  engine_label: string;
  decimals: number;
  pip_size: number;
  contract_size: number;
  max_spread_pips: number;
  tv_symbol?: string;
  tick: TickSnapshot | null;
  feed?: FeedSymbolStatus;
}

export interface CandleBar {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface IndicatorPoint {
  time: number;
  value: number;
}

export interface IndicatorSeries {
  ema20: IndicatorPoint[];
  ema50: IndicatorPoint[];
  ema200: IndicatorPoint[];
  vwap: IndicatorPoint[];
}

export interface ChartZoneOverlay {
  id: string;
  kind: "OB_BULL" | "OB_BEAR" | "FVG_BULL" | "FVG_BEAR";
  label: string;
  start_time: number;
  end_time: number;
  high: number;
  low: number;
  mitigated: boolean;
}

export interface ChartPriceLine {
  id: string;
  label: string;
  price: number;
  color: string;
  style: "solid" | "dashed" | "dotted";
  category: "LEVEL" | "LIQUIDITY" | "ORB";
}

export interface ChartMarker {
  time: number;
  position: "aboveBar" | "belowBar";
  color: string;
  shape: "arrowUp" | "arrowDown" | "circle" | "square";
  text: string;
}

export interface PillarBreakdown {
  technical_score: number;
  momentum_score: number;
  ai_sentiment_score: number;
  rr_spread_score: number;
  weighted_total: number;
}

export interface SignalRecord {
  id: string;
  symbol: string;
  display_name: string;
  asset_class: AssetClass;
  engine_key: string;
  timeframe: string;
  style?: SignalStyle;
  htf_bias: string;
  direction: Direction;
  status: SignalStatus;
  confidence: number;
  pillars: PillarBreakdown;
  entry_low: number;
  entry_high: number;
  stop_loss: number;
  sl_pct: number;
  tp1: number;
  tp2: number;
  tp3: number;
  rr_ratio: number;
  spread_pips: number;
  pattern_name: string;
  ai_news_check: string;
  ai_provider: string;
  reasoning: string;
  block_reason?: string | null;
  recommended_leverage?: number;
  projected_roe_pct?: number;
  projected_roe_tp2_pct?: number;
  liquidation_price?: number;
  broker_leverage_ratio?: string;
  ml_win_prob?: number;
  active_regime?: string;
  quant_regime?: "TREND_EXPANSION" | "MEAN_REVERSION_RANGE" | "NO_TRADE_NOISE_ZONE" | string;
  quant_regime_tr?: string;
  hurst_proxy?: number;
  kaufman_er?: number;
  meta_prob_pct?: number;
  expected_value_r?: number;
  kelly_mult?: number;
  pair_tier?: "FOCUS" | "FOCUS_FEED_LOCKED" | "ACTIVE" | "OBSERVATION" | "QUARANTINED" | "UNVERIFIED";
  cost_to_tp1_pct?: number;
  killzone_label?: string;
  is_a_plus?: boolean;
  can_execute?: boolean;
  ai_news_has_data?: boolean;
  news_guard_active?: boolean;
  shockwave_active?: boolean;
  shockwave_note_tr?: string;
  priced_in_warning?: boolean;
  priced_in_note_tr?: string;
  top_news_catalyst_tr?: string;
  causal_chain_tr?: string;
  news_source_type?: string;
  created_at: string;
}

export interface PairAnalysisResponse {
  symbol: string;
  timeframe: string;
  tick: TickSnapshot;
  candles: CandleBar[];
  indicators: IndicatorSeries;
  zones: ChartZoneOverlay[];
  price_lines: ChartPriceLine[];
  markers: ChartMarker[];
  signal: SignalRecord;
  engine_metrics: Record<string, unknown>;
}

export interface NewsItem {
  id: string;
  title: string;
  title_tr?: string;
  original_title?: string;
  source: string;
  source_type?: "X_TWEET" | "MACRO_WIRE" | "EXCHANGE_ALERT" | "ECONOMIC_CALENDAR";
  source_handle?: string;
  credibility_tier?: string;
  corroboration_count?: number;
  published_at: string;
  assets: string[];
  sentiment_score: number;
  urgency_score?: number;
  impact: "HIGH" | "MEDIUM" | "LOW";
  ai_summary: string;
  summary_tr?: string;
  causal_chain_tr?: string;
  symbol_impacts?: Record<string, number>;
  priced_in?: boolean;
  priced_in_note_tr?: string;
  shockwave_active?: boolean;
  learned_reliability_weight?: number;
  reliability_pct?: number;
  provider: string;
  url?: string;
}

export interface EconomicEvent {
  id: string;
  currency: string;
  title: string;
  impact: "HIGH" | "MEDIUM" | "LOW";
  scheduled_utc: string;
  minutes_until: number;
  forecast: string;
  previous: string;
  guard_active: boolean;
}

export interface RecipientRecord {
  id: string;
  name: string;
  phone: string;
  assigned_pairs: string[];
  min_confidence: number;
  enabled: boolean;
  created_at: string;
}

export interface WhatsAppDeliveryRecord {
  id: string;
  signal_id: string;
  symbol: string;
  recipient_id: string;
  recipient_name: string;
  recipient_phone: string;
  status: "DELIVERED" | "FAILED" | "DEMO_PREVIEW";
  mode: string;
  latency_ms: number;
  message_preview: string;
  error?: string | null;
  sent_at: string;
}

export interface GuardrailsConfig {
  auto_execute_enabled: boolean;
  kill_switch_active: boolean;
  active_broker: BrokerType;
  max_risk_per_trade_pct: number;
  max_daily_drawdown_pct: number;
  max_open_positions: number | null;
  news_guard_block: boolean;
  min_confidence_exec: number;
  max_leverage?: number;
  default_leverage_mode?: "AUTO" | "3" | "5" | "10" | "20";
  mt5_account_leverage?: 100 | 200 | 500;
  a_plus_only_mode?: boolean;
  focus_pairs_only?: boolean;
  graduated_live_ramp?: boolean;
  live_executions_completed?: number;
  crypto_roundtrip_fee_pct?: number;
  crypto_slippage_pct?: number;
  gold_spread_usd?: number;
  fx_spread_pips?: number;
}

export interface TradePosition {
  id: string;
  signal_id?: string | null;
  symbol: string;
  direction: "BUY" | "SELL";
  broker: BrokerType;
  quantity: number;
  lot_size?: number;
  contract_size?: number;
  entry_price: number;
  current_price: number;
  stop_loss: number;
  tp1: number;
  tp2: number;
  tp3: number;
  unrealized_pnl: number;
  realized_pnl: number;
  status: "OPEN" | "CLOSED";
  close_reason?: string | null;
  opened_at: string;
  closed_at?: string | null;
  leverage?: number;
  effective_leverage?: number;
  broker_leverage_ratio?: string;
  margin_used?: number;
  notional_size?: number;
  liquidation_price?: number;
  roe_pct?: number;
  initial_quantity?: number;
  initial_stop_loss?: number;
  tp1_hit?: boolean;
  breakeven_armed?: boolean;
  best_price?: number;
  mfe_r?: number;
  mae_r?: number;
}

export interface ExecutionStateResponse {
  scope?: "PRO" | "TEST";
  balance: {
    equity: number;
    starting_equity: number;
    daily_pnl: number;
  };
  guardrails: GuardrailsConfig;
  open_positions: TradePosition[];
  history: TradePosition[];
  live_broker_connected?: boolean;
}

export interface AlphaFactorBreakdown {
  rr_score: number;
  trend_momentum_score: number;
  volatility_expansion_score: number;
  ai_catalyst_score: number;
  historical_expectancy_score: number;
}

export interface AlphaFilterConfig {
  preset: AlphaPreset;
  strictness: number;
  min_alpha_score: number;
  min_rr: number;
  strong_trend_only: boolean;
  asset_class: "ALL" | AssetClass;
  timeframe_scope: TimeframeScope;
  cooldown_minutes: 5 | 15 | 30 | 60;
  whatsapp_auto_forward_top3: boolean;
}

export interface AlphaOpportunity {
  rank: number;
  signal_id: string;
  symbol: string;
  display_name: string;
  asset_class: AssetClass;
  engine_key: string;
  timeframe: string;
  direction: Direction;
  price: number;
  change_24h_pct: number;
  alpha_score: number;
  factors: AlphaFactorBreakdown;
  projected_profit_pct: number;
  rr_ratio: number;
  entry_low: number;
  entry_high: number;
  stop_loss: number;
  tp1: number;
  tp2: number;
  tp3: number;
  trend_lock_passed: boolean;
  trend_lock_label: string;
  trend_regime: TrendRegime;
  adx: number;
  squeeze_active: boolean;
  killzone_active: boolean;
  ai_catalyst: string;
  win_rate_pct: number;
  profit_factor: float_or_number;
  spread_pips: number;
  max_spread_pips: number;
  spread_ok: boolean;
  sparkline: number[];
  passes_filter: boolean;
  filter_reasons: string[];
  cooldown_remaining_sec: number;
  recommended_leverage?: number;
  projected_roe_pct?: number;
  liquidation_price?: number;
  broker_leverage_ratio?: string;
  ml_win_prob?: number;
  bandit_priority?: number;
  active_regime?: string;
  market_open?: boolean;
  feed_status?: string;
  reopens_at_tr?: string;
  tier_status?: "FOCUS" | "ACTIVE" | "CALIBRATION" | "QUARANTINE";
  tier_label_tr?: string;
  sample_trades?: number;
  nearest_direction?: "BUY" | "SELL";
  trigger_price?: number;
  trigger_distance_pct?: number;
  missing_for_trigger_tr?: string;
  alpha_edge_score?: number;
  radar_mode?: "QUALIFIED" | "NEAR_BREAKOUT";
  signal: SignalRecord;
}

type float_or_number = number;

export interface AlphaScannerResponse {
  filter: AlphaFilterConfig;
  total_monitored: number;
  trend_locked_count: number;
  passing_count: number;
  filtered_out_count: number;
  top3: AlphaOpportunity[];
  radar_top3?: AlphaOpportunity[];
  opportunities: AlphaOpportunity[];
  unavailable?: string[];
  updated_at: string;
}

export interface StyleSignalsResponse {
  style: TradingStyle;
  signals: SignalRecord[];
  counts: Record<string, number>;
  unavailable: string[];
  updated_at: string;
}

// ---------------------------------------------------------------------------
// Simulation Lab & 72H Autonomous Trial
// ---------------------------------------------------------------------------

export type SimBookName = "MANUAL" | "TRIAL";
export type NewsLabel = "STRONG_TAILWIND" | "TAILWIND" | "NEUTRAL" | "UNCERTAIN" | "CONTRADICTION";
export type TrialStatus = "IDLE" | "RUNNING" | "PAUSED" | "COMPLETED";
export type PositionStage = "INITIAL" | "TP1_SCALED" | "TP2_TRAILING" | "EXTENDED";
export type SimVerdict = "NOT_STARTED" | "IN_PROGRESS" | "READY_FOR_LIVE" | "NOT_READY";

export interface SimEvent {
  id: string;
  ts: string;
  book: SimBookName;
  position_id: string;
  symbol: string;
  kind: string;
  message: string;
  news_weight: number;
  news_driven: boolean;
  pnl: number;
}

export interface SimPosition {
  id: string;
  book: SimBookName;
  symbol: string;
  display_name: string;
  asset_class: string;
  direction: "BUY" | "SELL";
  decimals: number;
  data_source: string;
  entry_price: number;
  current_price: number;
  initial_qty: number;
  remaining_qty: number;
  initial_stop: number;
  stop_loss: number;
  tp1: number;
  tp2: number;
  tp3: number;
  risk_per_unit: number;
  initial_risk_usd: number;
  risk_pct: number;
  atr: number;
  confidence: number;
  alpha_score: number;
  stage: PositionStage;
  breakeven_active: boolean;
  trailing_active: boolean;
  tp_extension: boolean;
  best_price: number;
  realized_pnl: number;
  unrealized_pnl: number;
  r_multiple: number;
  news_weight_entry: number;
  news_label_entry: NewsLabel;
  news_weight_current: number;
  news_label_current: NewsLabel;
  news_size_multiplier: number;
  news_tightened: boolean;
  news_protected_pnl: number;
  status: "OPEN" | "CLOSED";
  exit_reason?: string | null;
  exit_price?: number | null;
  news_driven_exit: boolean;
  opened_at: string;
  opened_ts: number;
  closed_at?: string | null;
  hold_minutes: number;
  leverage?: number;
  effective_leverage?: number;
  broker_leverage_ratio?: string;
  margin_used?: number;
  notional_size?: number;
  liquidation_price?: number;
  roe_pct?: number;
  mfe_r?: number;
  mae_r?: number;
  regime_mode?: string;
  fee_usd?: number;
  brain_trained?: boolean;
  ai_lesson_tr?: string;
  lesson_id?: string;
}

export type TrialIntensityMode = "ACTIVE_AI_TRAIN" | "BALANCED" | "SNIPER";

export interface TrialScanTelemetry {
  scan_seq: number;
  open_markets_count: number;
  total_markets_count: number;
  top_symbol: string;
  top_direction: string;
  top_score: number;
  top_rr: number;
  top_regime: string;
  last_action_tr: string;
  lessons_from_72h: number;
  last_scan_ts_ms: number;
}

export interface EquityPoint {
  t: number;
  equity: number;
}

export interface EliteGateCheck {
  key: string;
  label_tr: string;
  passed: boolean;
  detail_tr: string;
}

export interface ElitePair {
  rank: number;
  symbol: string;
  display_name: string;
  asset_class: string;
  direction: string;
  decimals: number;
  alpha_score: number;
  adx: number;
  chop: number;
  rr_ratio: number;
  projected_profit_pct: number;
  spread_pips: number;
  max_spread_pips: number;
  trend_lock_passed: boolean;
  trend_lock_label: string;
  news_weight: number;
  news_label: NewsLabel;
  composite: number;
  eligible: boolean;
  reasons: string[];
  reasons_tr?: string[];
  data_source: string;
  price: number;
  market_open?: boolean;
  feed_status?: string;
  slot_type?: "LOCKED_ELITE" | "NEAR_CANDIDATE" | "STANDBY_OPEN" | "MARKET_CLOSED" | string;
  readiness_pct?: number;
  gate_checks?: EliteGateCheck[];
  trigger_note_tr?: string;
  nearest_direction?: "BUY" | "SELL" | string;
}

export interface TrialStatusView {
  status: TrialStatus;
  intensity_mode?: TrialIntensityMode;
  duration_sec: number;
  elapsed_sec: number;
  remaining_sec: number;
  progress_pct: number;
  started_at?: string | null;
  completed_at?: string | null;
  elite_count: number;
  total_entries: number;
  last_selection_at?: string | null;
  scan_seq?: number;
  lessons_from_72h?: number;
  last_action_tr?: string;
}

export interface PairScore {
  symbol: string;
  trades: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  profit_factor: number;
  net_pnl: number;
  realized_pnl: number;
  unrealized_pnl: number;
  max_drawdown_usd: number;
  avg_hold_minutes: number;
  news_protected_pnl: number;
  news_exits: number;
  open_positions: number;
}

export interface ReadinessCheck {
  label: string;
  passed: boolean;
  value: string;
}

export interface SimScorecard {
  pairs: PairScore[];
  totals: PairScore;
  equity: number;
  return_pct: number;
  max_drawdown_pct: number;
  verdict: SimVerdict;
  verdict_note: string;
  checks: ReadinessCheck[];
}

export interface NewsCatalystItem {
  id: string;
  title_tr: string;
  provider: string;
  source_type: string;
  sentiment_score: number;
  impact: string;
  assets: string[];
}

export interface NewsMeter {
  aggregate_weight: number;
  label: NewsLabel;
  source: string;
  news_driven_exits: number;
  total_exits: number;
  news_tightened_stops: number;
  news_boosted_entries: number;
  news_blocked_entries: number;
  news_protected_pnl: number;
  influence_share_pct: number;
  catalysts?: NewsCatalystItem[];
}

export interface SimOpportunity {
  symbol: string;
  display_name: string;
  asset_class: string;
  direction: "BUY" | "SELL";
  decimals: number;
  price: number;
  alpha_score: number;
  rr_ratio: number;
  projected_profit_pct: number;
  entry_low: number;
  entry_high: number;
  stop_loss: number;
  tp1: number;
  tp2: number;
  tp3: number;
  trend_regime: string;
  passes_filter: boolean;
  news_weight: number;
  news_label: NewsLabel;
  news_headline: string;
  ai_catalyst: string;
  data_source: string;
  recommended_leverage?: number;
  projected_roe_pct?: number;
  liquidation_price?: number;
  broker_leverage_ratio?: string;
  is_near_breakout?: boolean;
  market_open?: boolean;
  trigger_price?: number;
  trigger_distance_pct?: number;
  missing_for_trigger_tr?: string;
}

export interface SimBookSummary {
  name: SimBookName;
  starting_equity: number;
  balance: number;
  unrealized_pnl: number;
  equity: number;
  return_pct: number;
  open_positions: number;
  closed_trades: number;
  max_drawdown_pct: number;
}

export interface SimDataMode {
  live_symbols: string[];
  delayed_symbols: string[];
  stale_symbols: string[];
  disconnected_symbols: string[];
  note: string;
}

export interface SimExitPhysics {
  tp1_trigger_r: number;
  tp1_partial_pct: number;
  mr_tp1_partial_pct?: number;
  be_lock_r: number;
  runner_pct: number;
  atr_trail_mult: number;
  stagnation_bars: number;
  ev_min_r: number;
}

export interface SimStateResponse {
  version?: string;
  brain_version?: number;
  engine_arch?: string;
  pool_size?: number;
  active_pairs_count?: number;
  tp1_trigger_r?: number;
  atr_trail_mult?: number;
  ev_min_r?: number;
  exit_physics?: SimExitPhysics;
  server_ts_ms: number;
  trial: TrialStatusView;
  books: Record<SimBookName, SimBookSummary>;
  open_positions: SimPosition[];
  events: SimEvent[];
  news_meter: NewsMeter;
  elite_pairs: ElitePair[];
  standby_pairs: ElitePair[];
  opportunities: SimOpportunity[];
  scorecard: SimScorecard | null;
  equity_curves: Partial<Record<SimBookName, EquityPoint[]>>;
  recent_closed: SimPosition[];
  data_mode: SimDataMode | null;
  universe_counts?: {
    total_pairs: number;
    locked_count: number;
    candidate_count: number;
    open_waiting_count: number;
    closed_count: number;
  };
  scan_telemetry?: TrialScanTelemetry | null;
}

export type SimLiveUpdate = Partial<SimStateResponse> &
  Pick<SimStateResponse, "server_ts_ms" | "trial" | "books" | "open_positions" | "events" | "news_meter">;

// ---------------------------------------------------------------------------
// Veteran Market Master — Autonomous Self-Diagnosis & Auto-Correction
// ---------------------------------------------------------------------------

export type LeakType =
  | "STOP_HUNT_WICK"
  | "EARLY_EXIT_LEAK"
  | "TOXIC_SESSION_HOURS"
  | "FALSE_BREAKOUT_SPREAD"
  | "NEWS_SHOCK_VULNERABILITY";

export type FixStatus = "DEPLOYED" | "REJECTED_NO_EDGE" | "ROLLED_BACK";

export interface PairStyleProfile {
  symbol: string;
  style: SignalStyle;
  sl_atr_mult: number;
  tp_ext_mult: number;
  trailing_enabled: boolean;
  trailing_atr_mult: number;
  blacklisted_utc_hours: number[];
  min_volume_ratio: number;
  max_spread_mult: number;
  news_blackout_min: number;
  breakeven_trigger_r: number;
  version: number;
  updated_at: string;
}

export interface ReplayMetrics {
  trades: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  net_profit_pct: number;
  profit_factor: number;
  max_drawdown_pct: number;
  expectancy_r: number;
  avg_leverage?: number;
  net_roe_pct?: number;
}

export interface VeteranSnapshot {
  id: string;
  version: number;
  symbol: string;
  style: string;
  created_at: string;
  reason_tr: string;
  prior_profile: PairStyleProfile;
  deployed_profile: PairStyleProfile;
  rolled_back: boolean;
}

export interface VeteranCommandReceipt {
  id: string;
  snapshot_id?: string | null;
  version: number;
  symbol: string;
  display_name: string;
  style: string;
  leak_type: LeakType;
  status: FixStatus;
  headline_tr: string;
  headline_en: string;
  detail_tr: string;
  detail_en: string;
  before: ReplayMetrics;
  after: ReplayMetrics;
  profit_delta_pct: number;
  win_rate_delta_pct: number;
  pf_delta: number;
  dd_delta_pct: number;
  parameter_diff: Record<string, { from: unknown; to: unknown }>;
  trigger: string;
  created_at: string;
}

export interface BlindScalpReplayPair {
  symbol: string;
  bars: number;
  before: ReplayMetrics;
  after: ReplayMetrics;
  fixed: boolean;
}

export interface BlindScalpReplaySummary {
  run_at: string;
  pairs_replayed: number;
  fixes_deployed: number;
  before_avg_win_rate_pct: number;
  after_avg_win_rate_pct: number;
  before_net_profit_pct: number;
  after_net_profit_pct: number;
  profit_uplift_pct: number;
  avg_leverage?: number;
  before_net_roe_pct?: number;
  after_net_roe_pct?: number;
  roe_uplift_pct?: number;
  pairs: BlindScalpReplayPair[];
  receipts: VeteranCommandReceipt[];
}

export interface VeteranStateResponse {
  version: number;
  auto_audit_enabled: boolean;
  total_audits: number;
  total_deployed: number;
  total_rejected: number;
  total_rollbacks: number;
  cumulative_profit_lift_pct: number;
  avg_win_rate_lift_pct: number;
  last_audit_at?: string | null;
  latest_receipt?: VeteranCommandReceipt | null;
  receipts: VeteranCommandReceipt[];
  snapshots: VeteranSnapshot[];
  profiles: PairStyleProfile[];
  last_blind_replay?: BlindScalpReplaySummary | null;
}

// ---------------------------------------------------------------------------
// Persistent 24/7 AI Brain & Performance Metrics
// ---------------------------------------------------------------------------

export interface BrainStorageStatus {
  backend_type: "POSTGRESQL" | "VOLUME_WAL" | "EPHEMERAL_SQLITE" | "LOCAL_WAL";
  is_persistent: boolean;
  status_label_tr: string;
  db_target: string;
  last_save_ms: number;
  last_error?: string;
  last_backup_at?: string | null;
  backups_retained?: number;
  multi_instance_warning_tr?: string;
}

export interface ShadowExperiment {
  id: string;
  symbol: string;
  style: string;
  regime: string;
  champion_version: number;
  challenger_version: number;
  status: "RUNNING" | "PROMOTED" | "REJECTED";
  promotion_tier?: string;
  status_badge_tr?: string;
  market_paused?: boolean;
  active_market_seconds?: number;
  oos_profit_delta: number;
  oos_pf_delta: number;
  live_samples: number;
  min_live_samples?: number;
  champion_live_score: number;
  challenger_live_score: number;
  created_at: string;
  updated_at: string;
}

export interface EvolutionLogEntry {
  id: string;
  brain_version: number;
  event_type: string;
  symbol: string;
  style: string;
  summary_tr: string;
  metrics: Record<string, unknown>;
  created_at: string;
}

export interface RegimeProfileSummary {
  symbol: string;
  style: string;
  regime: string;
  regime_tr: string;
  version: number;
  sl_atr_mult: number;
  tp_ext_mult: number;
  breakeven_trigger_r: number;
}

export interface BanditRankItem {
  symbol: string;
  wins: number;
  losses: number;
  win_rate_est_pct: number;
  priority_score: number;
}

export interface ForwardTestScorecard {
  started_at: string;
  days_elapsed: number;
  target_days: number;
  open_trades?: number;
  total_trades: number;
  target_trades: number;
  scratches_saved?: number;
  win_rate_pct: number;
  avg_rr: number;
  net_r?: number;
  expectancy_r?: number;
  net_profit_factor: number;
  gross_profit_factor: number;
  max_drawdown_pct: number;
  net_profit_pct: number;
  overfit_wide_stop_warning: boolean;
  verdict: "NOT_READY" | "TESTING" | "APPROVED";
  verdict_label_tr: string;
  gauges: {
    win_rate: "GREEN" | "YELLOW" | "RED";
    avg_rr: "GREEN" | "YELLOW" | "RED";
    net_pf: "GREEN" | "YELLOW" | "RED";
    max_dd: "GREEN" | "YELLOW" | "RED";
  };
}

export interface PairLeaderboardItem {
  symbol: string;
  trades: number;
  win_rate_pct: number;
  pre_fee_pf: number;
  post_fee_pf: number;
  avg_rr: number;
  stop_hunt_pct: number;
  consec_losses: number;
  quarantined: boolean;
  observation?: boolean;
  weekend_crypto_focus?: boolean;
  score: number;
  tier: "FOCUS" | "FOCUS_FEED_LOCKED" | "ACTIVE" | "OBSERVATION" | "QUARANTINED" | "UNVERIFIED";
  tier_label_tr: string;
  feed_locked?: boolean;
}

export interface WalkForwardSummary {
  run_at?: string;
  timeframe?: string;
  coverage_days?: number;
  total_bars?: number;
  pairs_evaluated?: number;
  multi_regime_passed_pairs?: number;
  pre_fee_net_profit_pct?: number;
  post_fee_net_profit_pct?: number;
  total_cost_drag_pct?: number;
  avg_pre_fee_pf?: number;
  avg_post_fee_pf?: number;
  fee_vetoed_trades?: number;
  pairs?: Array<{
    symbol: string;
    trades: number;
    trade_sharpe_ratio?: number | null;
    trade_sortino_ratio?: number | null;
    max_consecutive_losses?: number;
  }>;
}

export interface BrainStateResponse {
  version?: string;
  brain_version: number;
  brain_generation?: number;
  brain_generation_label?: string;
  engine_arch?: string;
  pool_size?: number;
  active_pairs_count?: number;
  tp1_trigger_r?: number;
  atr_trail_mult?: number;
  ev_min_r?: number;
  exit_physics?: SimExitPhysics;
  active_champion_id: string;
  cumulative_profit_gain: number;
  total_lessons: number;
  replay_lessons_count?: number;
  shadow_lessons_count?: number;
  live_forward_lessons_count?: number;
  lesson_source_breakdown?: Record<string, number>;
  total_promotions: number;
  last_saved_at?: string | null;
  last_evolution_at?: string | null;
  last_post_mortem_tr: string;
  storage: BrainStorageStatus;
  worker_pool?: {
    mode: string;
    max_workers: number;
    active: boolean;
    prewarmed?: boolean;
    tasks_completed: number;
    last_task_ms?: number;
  };
  ml_filter: {
    model_kind: string;
    trained_samples: number;
    last_trained_at?: string | null;
    dropped_features?: string[];
    oos_auc?: number | null;
    brier_score?: number | null;
    oos_gate_passed?: boolean;
    oos_gate_threshold?: number;
    neutral_prior_prob?: number;
    calibration?: string;
    oos_train_samples?: number;
    oos_test_samples?: number;
    purge_trades?: number;
    live_influence?: "CALIBRATED_MODEL" | "NEUTRAL_PRIOR";
  };
  active_shadows: ShadowExperiment[];
  recent_shadows: ShadowExperiment[];
  regime_profiles: RegimeProfileSummary[];
  bandit_top5: BanditRankItem[];
  audit_log: EvolutionLogEntry[];
  walk_forward_summary?: WalkForwardSummary;
  pair_leaderboard?: PairLeaderboardItem[];
  focus_pairs?: string[];
  crypto_focus_pairs?: string[];
  observation_pairs?: string[];
  focus_feed_locked_pairs?: string[];
  max_focus_pairs?: number;
  quarantined_pairs?: string[];
  provisional_guards_count?: number;
  forward_test_scorecard?: ForwardTestScorecard;
  cost_model?: {
    settings: {
      crypto_roundtrip_fee_pct: number;
      crypto_slippage_pct: number;
      gold_spread_usd: number;
      fx_spread_pips: number;
    };
    tracked_live_fills: number;
    avg_observed_slippage_pct: number;
    avg_fill_latency_ms: number;
  };
  candle_vault?: {
    symbols_cached: number;
    series_count: number;
    total_bars: number;
    coverage_days: number;
    last_sync_at?: string | null;
  };
}

export interface PerfMetricsResponse {
  event_loop_lag_ms?: number;
  ws_hydration_ms?: number;
  signal_cycle_ms?: number;
  event_loop: {
    p50_lag_ms: number;
    p95_lag_ms: number;
    max_lag_ms: number;
    last_lag_ms: number;
    samples: number;
    order_avg_ms?: number;
    order_p95_ms?: number;
    signal_cycle_last_ms?: number;
    signal_cycle_avg_ms?: number;
    ws_hydration_last_ms?: number;
    ws_hydration_avg_ms?: number;
    uptime_sec: number;
  };
  stream?: {
    active?: boolean;
    heartbeat_ts_ms?: number;
    cycle_ms?: number;
    ws_hydration_ms?: number;
    scalp_cycles?: number;
    full_cycles?: number;
    purged_total?: number;
    counts?: Record<string, number>;
  };
  storage: BrainStorageStatus;
  worker_pool?: {
    mode: string;
    max_workers: number;
    active: boolean;
    prewarmed?: boolean;
    tasks_completed: number;
    last_task_ms?: number;
  };
  ws_clients: number;
}

// ---------------------------------------------------------------------------
// Always-On Approved Signal Simulator & AI Self-Learning Report
// ---------------------------------------------------------------------------

export interface SignalSimKpis {
  open_count: number;
  closed_count: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  realized_pnl_usd: number;
  unrealized_pnl_usd: number;
  net_pnl_usd: number;
  net_pnl_pct: number;
  net_r: number;
  expectancy_r: number;
  profit_factor: number;
  avg_win_r: number;
  avg_loss_r: number;
  avg_mfe_r: number;
  avg_mae_r: number;
  total_cost_usd: number;
  evolution_triggers?: number;
  next_review_in?: number;
  active_rules_count?: number;
  total_lessons_count?: number;
}

export interface SignalSimGroupRow extends SignalSimKpis {
  symbol?: string;
  display_name?: string;
  asset_class?: string;
  style?: string;
  style_label_tr?: string;
  engine_key?: string;
  pattern_name?: string;
  has_live_sim?: boolean;
  tier?: string;
  tier_label_tr?: string;
  wfo_trades?: number;
  wfo_win_rate_pct?: number;
  wfo_profit_factor?: number;
  wfo_net_r?: number;
  baseline_trades?: number;
  baseline_win_rate_pct?: number;
  baseline_profit_factor?: number;
  baseline_net_r?: number;
}

export interface SignalSimCalibration {
  calib_key: string;
  scope_type: "ENGINE_STYLE_REGIME" | "SYMBOL_STYLE" | "DEAD_HOUR_BLOCK" | "ADAPTIVE_MFE_LOCK" | string;
  engine_key: string;
  symbol: string;
  style: string;
  regime: string;
  closed_trades: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  profit_factor: number;
  net_r: number;
  expectancy_r: number;
  delta_score: number;
  reason_tr: string;
  updated_at: string;
}

export interface SignalSimTrade {
  id: string;
  signal_id: string;
  symbol: string;
  display_name: string;
  asset_class: string;
  style: string;
  timeframe: string;
  engine_key: string;
  pattern_name: string;
  regime: string;
  direction: "BUY" | "SELL";
  confidence: number;
  entry_price: number;
  current_price: number;
  initial_stop_loss: number;
  stop_loss: number;
  tp1: number;
  tp2: number;
  tp3: number;
  initial_quantity: number;
  quantity: number;
  leverage: number;
  margin_used: number;
  risk_usd: number;
  tp1_hit: boolean;
  tp2_hit: boolean;
  breakeven_armed: boolean;
  trailing_active: boolean;
  best_price: number;
  mfe_r: number;
  mae_r: number;
  realized_pnl: number;
  unrealized_pnl: number;
  total_cost_usd: number;
  pnl_r: number;
  pnl_pct: number;
  roe_pct: number;
  status: "OPEN" | "CLOSED";
  exit_reason?: string | null;
  pathology?: string | null;
  pathology_label_tr?: string;
  opened_at: string;
  closed_at?: string | null;
}

export interface SignalSimAiReview {
  id: string;
  closed_milestone: number;
  trades_analyzed: number;
  win_rate_pct: number;
  profit_factor: number;
  net_r: number;
  dominant_pathology: string;
  dominant_pathology_tr?: string;
  provider: string;
  review_tr: string;
  adjustments?: string[];
  created_at: string;
}

export interface SignalSimPathologyRow {
  pathology: string;
  label_tr: string;
  count: number;
  share_pct: number;
  net_r: number;
}

export interface SignalSimLesson {
  id: string;
  symbol: string;
  style: string;
  style_label_tr: string;
  regime: string;
  direction: "BUY" | "SELL" | string;
  pnl_r: number;
  mfe_r: number;
  mae_r: number;
  adx: number;
  chop: number;
  utc_hour: number;
  pathology: string;
  pathology_label_tr: string;
  lesson_tr: string;
  applied_fix_tr: string;
  source: string;
  created_at: string;
}

export interface SignalSimulatorReport {
  version?: string;
  brain_version?: number;
  engine_arch?: string;
  pool_size?: number;
  active_pairs_count?: number;
  tp1_trigger_r?: number;
  atr_trail_mult?: number;
  ev_min_r?: number;
  exit_physics?: SimExitPhysics;
  updated_at: string;
  virtual_equity: {
    starting_equity: number;
    current_equity: number;
    realized_pnl_usd: number;
    unrealized_pnl_usd: number;
  };
  equity_curve?: EquityPoint[];
  kpis: SignalSimKpis;
  by_pair: SignalSimGroupRow[];
  by_style: SignalSimGroupRow[];
  by_engine: SignalSimGroupRow[];
  pathology_breakdown: SignalSimPathologyRow[];
  active_calibrations: SignalSimCalibration[];
  open_trades: SignalSimTrade[];
  recent_closed: SignalSimTrade[];
  ai_reviews: SignalSimAiReview[];
  ai_lessons?: SignalSimLesson[];
  total_lessons_count?: number;
}
