/** Frontend API client & types for `/test` (`🧪 Test & Simülasyon`) Workspace. */

import { fetchWithSilentRetry, getApiBase } from "@/lib/api";
import type {
  PersonalSignalsResponse,
  PersonalTestRun,
  PersonalTrade,
} from "@/lib/personalApi";
import type { SignalRecord } from "@/lib/types";

export const TEST_WORKSPACE_DELTA_EVENT = "test-workspace-delta";

export function dispatchTestWorkspaceDelta(detail?: unknown): void {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent(TEST_WORKSPACE_DELTA_EVENT, { detail }));
  }
}

export interface TestWorkspaceConfig {
  starting_balance_usd: number;
  order_budget_usd: number;
  risk_pct: number;
  max_leverage: number;
  mt5_margin_leverage: 100 | 200 | 500;
  default_symbol: string;
  default_timeframe: string;
  autonomous_enabled: boolean;
  autonomous_mode_preset?: "ACTIVE" | "BALANCED" | "SNIPER";
  autonomous_stake_usd?: number;
  autonomous_strategy: "PRO" | "PERSONAL";
  /** Entry engines: BOTH (default), SUPERTREND_4H only (backtested on 2024-2026) or NFI_V12 only */
  /** "+"-joined engines: HARMAN, SUPERTREND_4H, NFI_V12 ("BOTH" = SUPERTREND_4H + NFI_V12) */
  autonomous_engine?: string;
  /** HARMAN's final decision: DECIDE = Claude Fable 5.2, SHADOW = Fable only recorded, OFF = HARMAN alone */
  fable_mode?: "DECIDE" | "SHADOW" | "OFF";
  /** Deterministic risk gate (backend app/simulation/risk_gate.py) */
  risk_suspended?: boolean;
  risk_peak_reset_at?: string;
  risk_max_daily_loss_pct?: number;
  risk_max_drawdown_pct?: number;
  risk_max_same_side_crypto?: number;
  autonomous_scope: "ALL_LIVE" | "ACTIVE_PAIR" | "FOCUS_PAIRS";
  nova_active_timeframes?: string[];
  buy_sell_ai_mode: boolean;
  max_open_test_positions: number;
}

export interface TestAiTrainingTelemetry {
  version?: string;
  engine_version?: string;
  engine_arch?: string;
  regime_filter?: string;
  pool_size?: number;
  active_pairs_count?: number;
  total_lessons: number;
  test_trained_trades: number;
  ml_samples: number;
  brain_version: number;
  brain_generation?: number;
  brain_generation_label?: string;
  active_rules_count: number;
  last_lesson_tr: string;
  last_trained_at?: string | null;
  counterfactual_watchers_active?: number;
}

export interface TestTraderActivityItem {
  id: string;
  ts: string;
  symbol: string;
  kind: "ENTRY" | "MANAGE" | "EXIT" | "TRAIN" | "COUNTERFACTUAL";
  message_tr: string;
}

export interface TestWorkspaceSummary {
  starting_balance_usd: number;
  current_balance_usd: number;
  equity_usd: number;
  realized_pnl_usd: number;
  unrealized_pnl_usd: number;
  used_margin_usd: number;
  free_margin_usd: number;
  total_fees_usd: number;
  open_count: number;
  closed_count: number;
  win_rate_pct: number;
}

export interface TestWorkspaceDailyReport {
  date_tr: string;
  timezone: string;
  closed_count: number;
  wins: number;
  losses: number;
  breakeven: number;
  gross_pnl_usd: number;
  fees_usd: number;
  net_pnl_usd: number;
  open_count: number;
  open_unrealized_pnl_usd: number;
  complete: boolean;
  simulation: true;
}

export interface TestWorkspaceInstrument {
  symbol: string;
  display_name: string;
  asset_class: string;
  decimals: number;
  tv_symbol?: string;
  price: number | null;
  bid: number | null;
  ask: number | null;
  daily_change_pct: number;
  spread_pips: number | null;
  market_open?: boolean;
  status: string;
  status_label_tr?: string;
  reopens_at_tr?: string;
  feed_badge_tr?: string;
  is_quarantined: boolean;
  is_focus: boolean;
  pair_tier: string;
  ai_direction?: "BUY" | "SELL" | "NEUTRAL";
  ai_confidence?: number;
  open_test_count?: number;
}

export interface TestWorkspaceTrade extends PersonalTrade {
  engine?: string;
  nova_signal_id?: string;
  quality_grade?: string;
  timeframe?: string;
  timeframe_label_tr?: string;
  direction_label_tr?: string;
  ai_confidence_pct?: number;
  slot_oos_accuracy_pct?: number | null;
  current_or_exit_price?: number;
  sl_price?: number;
  tp1_price?: number;
  tp2_price?: number;
  duration_tr?: string;
  hold_duration_tr?: string;
  close_reason_tr?: string;
  stake_usd?: number;
  realized_pnl_usd?: number;
  unrealized_pnl_usd?: number;
  net_pnl_usd?: number;
  realized_r?: number;
  unrealized_r?: number;
  net_r?: number;
  engine_public_tr?: string;
  strategy_source?: "MANUAL" | "AI_TRADER" | "AUTO_PRO" | "AUTO_PERSONAL" | string;
  entry_context?: Record<string, unknown>;
  initial_risk_usd?: number;
  mfe_r?: number;
  mae_r?: number;
  giveback_r?: number;
  hold_seconds?: number;
  brain_trained?: boolean;
  ai_lesson_tr?: string;
  pathology?: string;
  lesson_id?: string;
  sl_tightened_half?: boolean;
}

export interface AiSimulationTimeframeRow {
  timeframe: string;
  timeframe_label_tr: string;
  open_count: number;
  closed_count: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  avg_ai_confidence_pct: number;
  oos_benchmark_accuracy_pct?: number | null;
  realized_pnl_usd: number;
  unrealized_pnl_usd: number;
  net_pnl_usd: number;
  net_r: number;
  profit_factor: number;
  tp1_lock_hits: number;
  sl_hits: number;
  best_pair?: string | null;
  best_pair_pnl_usd?: number;
}

export interface AiSimulationPairRow {
  symbol: string;
  open_count: number;
  closed_count: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  avg_ai_confidence_pct: number;
  net_pnl_usd: number;
  net_r: number;
  profit_factor: number;
  best_timeframe: string;
  best_timeframe_label_tr: string;
}

export interface AiSimulationAnalytics {
  active_timeframes: string[];
  totals: {
    open_count: number;
    closed_count: number;
    wins: number;
    losses: number;
    win_rate_pct: number;
    avg_ai_confidence_pct: number;
    realized_pnl_usd: number;
    unrealized_pnl_usd: number;
    net_pnl_usd: number;
    net_r: number;
    profit_factor: number;
    tp1_lock_hits: number;
    sl_hits: number;
  };
  by_timeframe: AiSimulationTimeframeRow[];
  timeframe_performance?: AiSimulationTimeframeRow[];
  by_pair: AiSimulationPairRow[];
  pair_timeframe_leaders?: AiSimulationPairRow[];
  highlights: {
    most_profitable_tf?: {
      timeframe: string;
      timeframe_label_tr: string;
      net_pnl_usd: number;
      net_r: number;
      win_rate_pct: number;
      closed_count: number;
      open_count?: number;
    } | null;
    most_profitable_timeframe?: {
      timeframe: string;
      timeframe_label_tr: string;
      net_pnl_usd: number;
      net_r: number;
      win_rate_pct: number;
      closed_count: number;
      open_count?: number;
    } | null;
    most_accurate_tf?: {
      timeframe: string;
      timeframe_label_tr: string;
      win_rate_pct: number;
      profit_factor: number;
      closed_count: number;
      source_tr: string;
    } | null;
    highest_accuracy_timeframe?: {
      timeframe: string;
      timeframe_label_tr: string;
      win_rate_pct: number;
      profit_factor: number;
      closed_count: number;
      source_tr: string;
    } | null;
    most_profitable_pair?: Record<string, unknown> | null;
    overall_hit_rate_pct?: number;
    active_ai_positions_count?: number;
    best_combo?: {
      symbol: string;
      timeframe: string;
      timeframe_label_tr: string;
      net_pnl_usd: number;
      net_r: number;
      win_rate_pct: number;
      closed_count: number;
    } | null;
    weakest_tf?: {
      timeframe: string;
      timeframe_label_tr: string;
      net_pnl_usd: number;
      net_r: number;
      win_rate_pct: number;
      closed_count: number;
    } | null;
  };
  ai_coach_insights_tr: string[];
}

export interface TestWorkspaceStateResponse {
  config: TestWorkspaceConfig;
  summary: TestWorkspaceSummary;
  open_trades: TestWorkspaceTrade[];
  closed_trades: TestWorkspaceTrade[];
  daily_closed_trades?: TestWorkspaceTrade[];
  daily_report?: TestWorkspaceDailyReport;
  ai_simulation_analytics?: AiSimulationAnalytics;
  instruments: TestWorkspaceInstrument[];
  focus_pairs: string[];
  latest_backtest: PersonalTestRun | null;
  ai_training_telemetry?: TestAiTrainingTelemetry;
  trader_activity_log?: TestTraderActivityItem[];
}

export interface TestWorkspaceSignalsResponse extends PersonalSignalsResponse {
  pro_signal?: SignalRecord | null;
}

export interface WalkForwardPairSummary {
  symbol: string;
  asset_class?: string;
  style?: string;
  trades?: number;
  oos_trades?: number;
  win_rate_pct?: number;
  profit_factor?: number;
  post_fee_pf?: number;
  net_profit_pct?: number;
  post_fee_net_profit_pct?: number;
  max_drawdown_pct?: number;
  passed?: boolean;
}

export interface BacktestEquityPoint {
  idx: number;
  time: number;
  equity: number;
}

export interface BacktestTradeRow {
  symbol: string;
  direction: "BUY" | "SELL";
  entry_price: number;
  exit_price: number;
  pnl_r: number;
  pnl_usd: number;
  equity_after_usd: number;
  outcome: string;
  outcome_tr: string;
  time: number;
}

export interface NormalizedBacktestSummary {
  starting_capital_usd: number;
  ending_equity_usd: number;
  net_profit_usd: number;
  net_profit_pct: number;
  total_trades: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  realized_rr: number;
  profit_factor: number;
  max_drawdown_pct: number;
  include_fees: boolean;
  timeframe: string;
  symbol_scope: string;
  equity_curve: BacktestEquityPoint[];
  trades_list: BacktestTradeRow[];
  pair_breakdown: {
    symbol: string;
    display_name: string;
    trades: number;
    win_rate_pct: number;
    net_profit_pct: number;
    profit_factor: number;
    max_drawdown_pct: number;
  }[];
}

export interface TestWorkspaceBacktestResponse {
  mode: "PERSONAL" | "WALK_FORWARD";
  summary?: NormalizedBacktestSummary;
  result:
    | PersonalTestRun
    | {
        pairs_evaluated?: number;
        post_fee_net_profit_pct?: number;
        avg_post_fee_pf?: number;
        multi_regime_passed_pairs?: number;
        pairs?: WalkForwardPairSummary[];
        pair_results?: Record<string, WalkForwardPairSummary>;
      };
}

async function reqTestJson<T>(path: string, init?: RequestInit): Promise<T> {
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

export const testWorkspaceApi = {
  getState: () => reqTestJson<TestWorkspaceStateResponse>("/api/test-workspace/state"),
  updateConfig: async (patch: Partial<TestWorkspaceConfig>) => {
    const out = await reqTestJson<{ config: TestWorkspaceConfig; state: TestWorkspaceStateResponse }>(
      "/api/test-workspace/config",
      {
        method: "PUT",
        body: JSON.stringify(patch),
      }
    );
    dispatchTestWorkspaceDelta(out.state);
    return out;
  },
  getSignals: (symbol: string, timeframe: string) => {
    const q = new URLSearchParams({ symbol, timeframe });
    return reqTestJson<TestWorkspaceSignalsResponse>(`/api/test-workspace/signals?${q.toString()}`);
  },
  placeOrder: (body: {
    symbol: string;
    direction: "BUY" | "SELL";
    timeframe: string;
    entry_price?: number;
    stop_loss?: number;
    tp1?: number;
    tp2?: number;
    lot_size?: number;
    budget_usd?: number;
    risk_pct?: number;
    leverage?: number;
    mt5_margin_leverage?: number;
  }) =>
    reqTestJson<TestWorkspaceTrade>("/api/test-workspace/orders", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  closePosition: async (tradeId: string) => {
    const out = await reqTestJson<TestWorkspaceTrade>(
      `/api/test-workspace/positions/${encodeURIComponent(tradeId)}/close`,
      { method: "POST" }
    );
    dispatchTestWorkspaceDelta(out);
    return out;
  },
  breakevenPosition: (tradeId: string) =>
    reqTestJson<TestWorkspaceTrade>(
      `/api/test-workspace/positions/${encodeURIComponent(tradeId)}/breakeven`,
      { method: "POST" }
    ),
  closeAllPositions: () =>
    reqTestJson<{ closed_count: number; state: TestWorkspaceStateResponse }>(
      "/api/test-workspace/positions/close-all",
      { method: "POST" }
    ),
  resetAccount: (newBalanceUsd?: number) =>
    reqTestJson<TestWorkspaceStateResponse>("/api/test-workspace/reset", {
      method: "POST",
      body: JSON.stringify(
        newBalanceUsd !== undefined ? { new_balance_usd: newBalanceUsd } : {}
      ),
    }),
  runBacktest: (
    mode: "PERSONAL" | "WALK_FORWARD",
    timeframe: string,
    extra?: {
      starting_capital_usd?: number;
      risk_pct?: number;
      symbol?: string;
      strategy_family?: string;
      ai_mode?: boolean;
      include_fees?: boolean;
    }
  ) =>
    reqTestJson<TestWorkspaceBacktestResponse>("/api/test-workspace/backtest", {
      method: "POST",
      body: JSON.stringify({
        mode,
        timeframe,
        starting_capital_usd: extra?.starting_capital_usd ?? 100,
        risk_pct: extra?.risk_pct ?? 1.0,
        symbol: extra?.symbol ?? "ALL",
        strategy_family: extra?.strategy_family ?? "ALL",
        ai_mode: extra?.ai_mode ?? true,
        include_fees: extra?.include_fees ?? true,
      }),
    }),
  applyBacktest: (body: {
    target: "PERSONAL" | "TEST_AUTONOMOUS";
    mode: "PERSONAL" | "WALK_FORWARD";
    symbol: string;
    timeframe: string;
    starting_capital_usd: number;
    risk_pct: number;
    ai_mode: boolean;
  }) =>
    reqTestJson<{ ok: boolean; message_tr: string; state?: TestWorkspaceStateResponse }>(
      "/api/test-workspace/backtest/apply",
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),
};
