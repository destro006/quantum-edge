/** Typed Frontend Client for True Blind (`Zero-Lookahead`) Backtest Studio v3 (`/api/backtest/*`). */

import { fetchWithSilentRetry, getApiBase } from "@/lib/api";
import type { TestWorkspaceStateResponse } from "@/lib/testWorkspaceApi";

export type BlindModeUi = "EASY" | "ADVANCED";
export type BlindScopePreset =
  | "SELECTED_PAIR"
  | "CRYPTO_6"
  | "METAL_FX_9"
  | "ALL_17"
  | "ALL_80"
  | "TOP_12_PROFITABLE_REGIME"
  | "CHAMPIONS"
  | "CUSTOM";
export type BlindStrategySource = "PRO_BRAIN" | "PERSONAL" | "AB_COMPARE" | "CUSTOM_RULES";
export type MlBlindMode =
  | "EVOLVING_WALK_FORWARD_WITH_OOS_PROOF"
  | "STRICT_FROZEN_PRIOR"
  | "EXPANDING_WALK_FORWARD"
  | "RAW_NO_AI_BASELINE"
  | "TRAIN_AND_VERIFY_2STAGE";
export type SizingMode = "FIXED_USD" | "RISK_PCT" | "FIXED_LOT";
export type SlModel = "ATR_MULT" | "SWING_OB" | "FIXED_PCT";
export type CostProfile = "REAL_EXCHANGE" | "STRESS_2X" | "ZERO_COST";
export type IntrabarTieBreaker = "CONSERVATIVE_SL_FIRST" | "OHLC_PROXIMITY";

export interface BlindBacktestConfig {
  mode_ui: BlindModeUi;
  scope_preset: BlindScopePreset;
  selected_symbol: string;
  symbols: string[];
  strategy_source: BlindStrategySource;
  compare_ab: boolean;
  timeframe: "1m" | "5m" | "10m" | "15m" | "30m" | "1h" | "4h" | "1d";
  lookback_days: number;
  window_offset_days?: number;
  ml_blind_mode: MlBlindMode;
  train_split_pct: number;

  engines_enabled: string[];
  ema_fast: number;
  ema_slow: number;
  ema_macro: number;
  supertrend_enabled: boolean;
  supertrend_period: number;
  supertrend_mult: number;
  use_vwap_filter: boolean;
  min_confluence_score: number;
  min_ml_prob_pct: number;
  min_adx: number;
  max_chop: number;
  rsi_buy_max: number;
  rsi_sell_min: number;
  require_mtf_alignment: boolean;
  direction_filter: "BOTH" | "BUY_ONLY" | "SELL_ONLY";

  starting_capital_usd: number;
  sizing_mode: SizingMode;
  stake_usd: number;
  risk_pct: number;
  fixed_lot: number;
  leverage: number;
  max_concurrent_trades: number;
  cooldown_bars: number;
  sl_model: SlModel;
  sl_atr_mult: number;
  sl_fixed_pct: number;
  min_rr: number;
  tp1_rr: number;
  tp1_partial_pct: number;
  half_risk_lock_enabled: boolean;
  breakeven_lock_enabled: boolean;
  breakeven_trigger_r?: number;
  tp2_rr: number;
  trailing_atr_mult: number;
  max_hold_bars: number;
  exit_on_opposite_signal: boolean;
  ai_dynamic_sizing?: boolean;
  min_ev_r?: number;

  sessions_enabled: string[];
  block_dead_hours: boolean;
  cost_profile: CostProfile;
  intrabar_tie_breaker: IntrabarTieBreaker;
  enforce_fee_coverage_gate?: boolean;
  enable_pair_circuit_breaker?: boolean;
  persist_lessons_to_brain?: boolean;
  wait_for_completion?: boolean;
}

export interface BlindBacktestProgress {
  job_id?: string;
  progress_pct: number;
  current_symbol: string;
  completed_pairs: number;
  total_pairs: number;
  bars_scanned: number;
  trades_found: number;
  elapsed_ms: number;
  status: "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED";
  error?: string;
}

export interface BlindBacktestSummary {
  starting_capital_usd: number;
  ending_equity_usd: number;
  net_profit_usd: number;
  net_profit_pct: number;
  net_profit_r: number;
  gross_before_fees_usd: number;
  total_fees_usd: number;
  total_trades: number;
  wins: number;
  losses: number;
  breakevens: number;
  win_rate_pct: number;
  avg_win_r: number;
  avg_loss_r: number;
  realized_rr: number;
  profit_factor: number;
  expectancy_r: number;
  avg_meta_prob_pct?: number;
  avg_ev_r?: number;
  avg_hurst?: number;
  avg_kaufman_er?: number;
  active_quant_regime_tr?: string;
  max_drawdown_pct: number;
  max_drawdown_usd: number;
  pairs_evaluated: number;
  multi_regime_passed_pairs: number;
  bars_scanned_total: number;
  timeframe: string;
  lookback_days: number;
  ml_blind_mode: MlBlindMode;
  cost_profile: CostProfile;
  intrabar_tie_breaker: IntrabarTieBreaker;
}

export interface BlindEquityPoint {
  idx: number;
  time: number;
  equity: number;
  drawdown_pct: number;
  symbol: string;
}

export interface BlindMatrixRow {
  key: string;
  label: string;
  symbol?: string;
  display_name?: string;
  asset_class?: string;
  bars_scanned?: number;
  data_source?: string;
  passed?: boolean;
  trades: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  profit_factor: number;
  net_pnl_usd: number;
  net_r: number;
  expectancy_r: number;
  fees_usd: number;
}

export interface BlindTradeRecord {
  id: string;
  seq: number;
  symbol: string;
  display_name: string;
  asset_class: string;
  decimals: number;
  direction: "BUY" | "SELL";
  engine: string;
  confluence_score: number;
  ml_prob_pct: number;
  expected_value_r?: number;
  kelly_mult?: number;
  quant_regime?: string;
  quant_regime_tr?: string;
  hurst_proxy?: number;
  kaufman_er?: number;
  signal_bar_idx: number;
  entry_bar_idx: number;
  exit_bar_idx: number;
  signal_time: number;
  entry_time: number;
  exit_time: number;
  hold_bars: number;
  entry_price: number;
  exit_price: number;
  stop_loss: number;
  final_stop_loss: number;
  tp1: number;
  tp2: number;
  mfe_r: number;
  mae_r: number;
  tp1_hit: boolean;
  risk_usd: number;
  gross_pnl_usd: number;
  fee_usd: number;
  pnl_usd: number;
  pnl_r: number;
  equity_after_usd: number;
  drawdown_after_pct: number;
  close_reason: string;
  close_reason_tr: string;
  regime: string;
  regime_tr: string;
  session: string;
  session_tr: string;
  utc_hour: number;
}

export interface BlindCandleBar {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume?: number;
}

export interface BlindReplayPayload {
  symbol: string;
  display_name?: string;
  decimals?: number;
  blind_start_time?: number;
  candles: BlindCandleBar[];
  trades?: BlindTradeRecord[];
}

export interface BlindAbComparison {
  enabled: boolean;
  ai_summary: BlindBacktestSummary;
  raw_summary: BlindBacktestSummary;
  ai_equity_curve: BlindEquityPoint[];
  raw_equity_curve: BlindEquityPoint[];
  deltas: {
    net_profit_usd_delta: number;
    net_profit_pct_delta: number;
    win_rate_pct_delta: number;
    max_drawdown_pct_delta: number;
    profit_factor_delta: number;
    trades_filtered: number;
  };
}

export interface BlindLearnedRuleCard {
  rule_id: string;
  category_tr: string;
  badge_tr: string;
  title_tr: string;
  impact_tr: string;
}

export interface BlindTwoStageEvolution {
  enabled: boolean;
  split_train_pct: number;
  split_verify_pct: number;
  stage1_discovery: {
    bars_scanned: number;
    trades_analyzed: number;
    losses_diagnosed: number;
    pathology_counts: Record<string, number>;
    muted_pairs: string[];
    blocked_hours: number[];
    brain_version_before: number;
    brain_version_after: number;
    lessons_persisted: number;
    rules_persisted: number;
  };
  stage2_unseen_proof: {
    before_summary: BlindBacktestSummary;
    after_summary: BlindBacktestSummary;
    profitable_pairs_before: number;
    profitable_pairs_after: number;
    deltas: {
      net_profit_usd_delta: number;
      win_rate_pct_delta: number;
      realized_rr_delta: number;
      profit_factor_delta: number;
      fees_saved_usd: number;
      expectancy_r_delta: number;
      profitable_pairs_delta: number;
    };
  };
}

export interface BlindOosProofBanner {
  enabled: boolean;
  brain_generation: number;
  brain_generation_label: string;
  v9_bootcamp_completed?: boolean;
  window_offset_days: number;
  t_oos_cutoff?: number;
  raw_summary: BlindBacktestSummary;
  ai_summary: BlindBacktestSummary;
  blocked_bad_trades: number;
  net_improvement_usd: number;
  pf_delta: number;
  ev_r_delta: number;
}

export interface BootcampStatusResponse {
  status: "IDLE" | "RUNNING" | "COMPLETED" | "STOPPED" | "FAILED";
  phase: string;
  phase_tr: string;
  progress_pct: number;
  pairs_scanned: number;
  total_pairs: number;
  bars_scanned: number;
  lessons_generated: number;
  target_lessons: number;
  batches_completed: number;
  batch_size: number;
  t_oos_cutoff: number;
  oos_holdout_days: number;
  brain_version: number;
  brain_generation: number;
  brain_generation_label: string;
  v9_bootcamp_completed: boolean;
  v9_bootcamp_samples: number;
  active_rules_count: number;
  champion_symbols: string[];
  shadow_watch_symbols: string[];
  oos_exam_summary?: {
    pairs_examined?: number;
    raw_trades?: number;
    raw_net_r?: number;
    raw_ev_r?: number;
    ai_trades?: number;
    ai_net_r?: number;
    ai_ev_r?: number;
    blocked_bad_trades?: number;
    champions_promoted?: number;
    quarantined_shadow_watch?: number;
    completed_at?: string;
  };
  started_at?: string | null;
  completed_at?: string | null;
  error?: string | null;
}

export interface BlindBacktestResult {
  job_id: string;
  status: string;
  completed_at: string;
  elapsed_ms: number;
  config: BlindBacktestConfig;
  brain_signature?: {
    brain_version: number;
    brain_generation: number;
    brain_generation_label: string;
    total_lessons: number;
    ml_samples: number;
    active_rules_count: number;
    v9_bootcamp_completed: boolean;
    champions_count: number;
    shadow_watch_count: number;
  };
  oos_proof_banner?: BlindOosProofBanner | null;
  audit_seal: {
    zero_lookahead_verified: boolean;
    next_bar_open_fill: boolean;
    closed_htf_only: boolean;
    intrabar_tie_breaker: IntrabarTieBreaker;
    ml_blind_mode: MlBlindMode;
    cost_profile: CostProfile;
    brain_generation_label?: string;
    window_offset_days?: number;
    verified_at: string;
  };
  summary: BlindBacktestSummary;
  equity_curve: BlindEquityPoint[];
  by_pair: BlindMatrixRow[];
  by_regime: BlindMatrixRow[];
  by_engine: BlindMatrixRow[];
  by_session: BlindMatrixRow[];
  trades: BlindTradeRecord[];
  ab_comparison: BlindAbComparison | null;
  learned_rules?: BlindLearnedRuleCard[];
  two_stage_evolution?: BlindTwoStageEvolution | null;
  quant_v9_meta_report?: {
    framework: string;
    feature_count: number;
    embargo_bars: number;
    triple_barrier_events: number;
    meta_model_kind: string;
    oos_gate_passed: boolean;
    oos_auc?: number | null;
    oos_raw_expectancy_r: number;
    oos_meta_expectancy_r: number;
    oos_raw_pf: number;
    oos_meta_pf: number;
    empirical_win_b: number;
    retrained_at: string;
  } | null;
  replay: BlindReplayPayload;
  available_replay_symbols: string[];
}

export interface BlindJobEnvelope {
  job_id: string;
  status: "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED";
  progress: BlindBacktestProgress;
  error?: string | null;
  result?: BlindBacktestResult | null;
}

export const DEFAULT_BLIND_CONFIG: BlindBacktestConfig = {
  mode_ui: "EASY",
  scope_preset: "ALL_17",
  selected_symbol: "XAUUSD",
  symbols: [],
  strategy_source: "AB_COMPARE",
  compare_ab: true,
  timeframe: "15m",
  lookback_days: 30,
  window_offset_days: 0,
  ml_blind_mode: "EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
  train_split_pct: 35,

  engines_enabled: ["SQUEEZE_VOL", "SMC_ICT", "ORB_EMA_ADX"],
  ema_fast: 9,
  ema_slow: 21,
  ema_macro: 200,
  supertrend_enabled: true,
  supertrend_period: 10,
  supertrend_mult: 3.0,
  use_vwap_filter: true,
  min_confluence_score: 62,
  min_ml_prob_pct: 53,
  min_adx: 18,
  max_chop: 50,
  rsi_buy_max: 74,
  rsi_sell_min: 26,
  require_mtf_alignment: true,
  direction_filter: "BOTH",

  starting_capital_usd: 100,
  sizing_mode: "FIXED_USD",
  stake_usd: 25,
  risk_pct: 1.0,
  fixed_lot: 0.01,
  leverage: 3,
  max_concurrent_trades: 3,
  cooldown_bars: 6,
  sl_model: "ATR_MULT",
  sl_atr_mult: 1.35,
  sl_fixed_pct: 0.65,
  min_rr: 1.75,
  tp1_rr: 1.45,
  tp1_partial_pct: 25,
  half_risk_lock_enabled: false,
  breakeven_lock_enabled: true,
  breakeven_trigger_r: 1.45,
  tp2_rr: 3.2,
  trailing_atr_mult: 3.0,
  max_hold_bars: 56,
  exit_on_opposite_signal: true,
  ai_dynamic_sizing: true,
  min_ev_r: 0.18,

  sessions_enabled: ["ASIA", "LONDON", "NEW_YORK", "WEEKEND_CRYPTO"],
  block_dead_hours: true,
  cost_profile: "REAL_EXCHANGE",
  intrabar_tie_breaker: "CONSERVATIVE_SL_FIRST",
  enforce_fee_coverage_gate: true,
  enable_pair_circuit_breaker: true,
};

async function reqJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetchWithSilentRetry(`${getApiBase()}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    cache: "no-store",
  });
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as Record<string, unknown>;
    throw new Error((typeof body.detail === "string" && body.detail) || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const backtestApi = {
  getLatest: (symbol: string = "XAUUSD") =>
    reqJson<BlindJobEnvelope>(`/api/backtest/latest?symbol=${encodeURIComponent(symbol)}`),

  startRun: (cfg: BlindBacktestConfig, wait: boolean = false) =>
    reqJson<BlindJobEnvelope>(`/api/backtest/run?wait=${wait ? "true" : "false"}`, {
      method: "POST",
      body: JSON.stringify(cfg),
    }),

  trainAndVerify: (cfg: BlindBacktestConfig, wait: boolean = false) =>
    reqJson<BlindJobEnvelope>(`/api/backtest/train-and-verify?wait=${wait ? "true" : "false"}`, {
      method: "POST",
      body: JSON.stringify({ ...cfg, ml_blind_mode: "TRAIN_AND_VERIFY_2STAGE" }),
    }),

  retrainQuantV9: (cfg: BlindBacktestConfig, wait: boolean = false) =>
    reqJson<BlindJobEnvelope>(`/api/backtest/retrain-quant-v9?wait=${wait ? "true" : "false"}`, {
      method: "POST",
      body: JSON.stringify({ ...cfg, ml_blind_mode: "TRAIN_AND_VERIFY_2STAGE" }),
    }),

  getJobResult: (jobId: string) =>
    reqJson<BlindJobEnvelope>(`/api/backtest/result/${encodeURIComponent(jobId)}`),

  getReplayCandles: (jobId: string, symbol: string) =>
    reqJson<BlindReplayPayload>(
      `/api/backtest/replay-candles?job_id=${encodeURIComponent(jobId)}&symbol=${encodeURIComponent(symbol)}`
    ),

  getExportUrl: (jobId: string, fmt: "csv" | "txt") =>
    `${getApiBase()}/api/backtest/export/${encodeURIComponent(jobId)}.${fmt}`,

  applyRulesToWorkspace: (body: {
    target: "PERSONAL" | "TEST_AUTONOMOUS";
    mode: "PERSONAL" | "WALK_FORWARD" | "PRO";
    symbol: string;
    timeframe: string;
    starting_capital_usd: number;
    stake_usd?: number;
    leverage?: number;
    risk_pct: number;
    ai_mode: boolean;
    strategy_params?: Record<string, unknown>;
  }) =>
    reqJson<{
      ok: boolean;
      target: string;
      message_tr: string;
      state?: TestWorkspaceStateResponse;
    }>("/api/test-workspace/backtest/apply", {
      method: "POST",
      body: JSON.stringify(body),
    }),
};

export const bootcampApi = {
  getStatus: () => reqJson<BootcampStatusResponse>("/api/brain/bootcamp/status"),

  start: (targetMinSamples: number = 2000) =>
    reqJson<BootcampStatusResponse>(
      `/api/brain/bootcamp/start?target_min_samples=${encodeURIComponent(String(targetMinSamples))}`,
      { method: "POST" }
    ),

  stop: () => reqJson<BootcampStatusResponse>("/api/brain/bootcamp/stop", { method: "POST" }),
};
