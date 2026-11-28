/** Isolated Personal Client Workspace (`/ozel`) frontend API client & types. */

import { fetchWithSilentRetry, getApiBase, type RealBrokerRequiredErrorShape } from "@/lib/api";

export type PersonalIndicatorType =
  | "EMA"
  | "SMA"
  | "SUPERTREND"
  | "RSI"
  | "RSI_BANDS"
  | "BOLLINGER"
  | "STOCH_RSI"
  | "MACD"
  | "VWAP"
  | "ATR"
  | "SMC_OB"
  | "SMC_FVG"
  | "SMC_LIQ";

export interface PersonalIndicatorConfigItem {
  id: string;
  type: PersonalIndicatorType;
  enabled: boolean;
  params: Record<string, number>;
  color: string;
}

export type IndicatorType = PersonalIndicatorType;
export type PersonalIndicatorInstance = PersonalIndicatorConfigItem;

export interface PersonalStrategyParams {
  min_rr: number;
  sl_atr_mult: number;
  tp1_rr_mult: number;
  tp2_rr_mult: number;
  sensitivity: "CONSERVATIVE" | "BALANCED" | "SENSITIVE";
  max_fee_erosion_pct: number;
  rsi_exhaust_period: number;
  rsi_overbought: number;
  rsi_oversold: number;
}

export interface PersonalBuySellSettings {
  preset: "SCALP" | "BALANCED" | "TREND" | "CUSTOM";
  supertrend_period: number;
  supertrend_mult: number;
  ema_filter_period: number;
  noise_guard_enabled: boolean;
  adx_min_threshold: number;
  min_signal_gap_bars: number;
  sl_atr_mult: number;
  tp1_rr_mult: number;
  tp2_rr_mult: number;
  apply_preset_defaults?: boolean;
}

export interface PersonalConfig {
  enabled_pairs: string[];
  default_symbol: string;
  default_timeframe: string;
  autonomous_mode: boolean;
  execution_mode: "PAPER" | "BROKER_API";
  risk_pct: number;
  max_leverage: number;
  order_budget_usd: number;
  paper_starting_balance_usd?: number;
  ai_support_enabled: boolean;
  ai_filter_in_autonomous: boolean;
  show_tp_sl_lines: boolean;
  show_past_markers: boolean;
  show_buy_sell_signals?: boolean;
  buy_sell_ai_mode?: boolean;
  buy_sell_settings?: PersonalBuySellSettings;
  show_supertrend: boolean;
  show_rsi_bands: boolean;
  show_stoch_rsi: boolean;
  indicators_config: PersonalIndicatorConfigItem[];
  strategy_params: PersonalStrategyParams;
}

export interface PersonalInstrument {
  symbol: string;
  display_name: string;
  asset_class: string;
  decimals: number;
  tv_symbol?: string;
  price: number | null;
  daily_change_pct: number;
  spread_pips?: number | null;
  market_open?: boolean;
  status: string;
  status_label_tr?: string;
  reopens_at_tr?: string;
  feed_badge_tr?: string;
  trend_bias?: "BUY" | "SELL" | "AL" | "SAT" | "İZLE";
  latest_rsi?: number | null;
  is_quarantined?: boolean;
  pair_tier?: string;
}

export interface PersonalChartMarker {
  id: string;
  symbol: string;
  timeframe: string;
  direction: "BUY" | "SELL";
  trigger_time: number;
  entry_price: number;
  sl_price: number;
  tp1_price: number;
  tp2_price: number;
  status: "ACTIVE" | "TP1_HIT" | "TP2_HIT" | "SL_HIT" | "CLOSED";
  outcome_r: number;
  source: "SEED" | "LIVE" | "TEST" | "AI";
  confidence_pct?: number;
  created_at: string;
}

export interface PersonalCustomLineSeries {
  id: string;
  type: "EMA" | "SMA" | "VWAP" | "BOLLINGER";
  label: string;
  color: string;
  line_style: "solid" | "dashed" | "dotted";
  points: { time: number; value: number }[];
}

export interface PersonalOscillatorBundle {
  rsi?: {
    enabled: boolean;
    period: number;
    upper: number;
    lower: number;
    points: { time: number; value: number }[];
  };
  macd?: {
    enabled: boolean;
    fast: number;
    slow: number;
    signal: number;
    points: { time: number; macd: number; signal: number; hist: number }[];
  };
  stoch_rsi?: {
    enabled: boolean;
    rsi_period: number;
    k_period: number;
    d_period: number;
    points: { time: number; k: number; d: number }[];
  };
  atr?: {
    enabled: boolean;
    period: number;
    points: { time: number; value: number }[];
  };
}

export interface PersonalSmcZone {
  kind: "OB" | "FVG";
  bias: "BULL" | "BEAR";
  top: number;
  bottom: number;
  high?: number;
  low?: number;
  start_time: number;
  label: string;
}

export interface PersonalMtfItem {
  tf: string;
  label: string;
  bias: "BUY" | "SELL" | "NEUTRAL";
}

export interface PersonalAiInsight {
  bias: "BUY" | "SELL" | "AL" | "SAT" | "BEKLE";
  confidence_pct: number;
  can_execute: boolean;
  veto_reason_tr: string;
  headline_tr: string;
  explanation_tr: string;
  pillars: {
    technical: number;
    momentum: number;
    news: number;
    risk_spread: number;
  };
  mtf_matrix?: PersonalMtfItem[];
  market_regime?: string;
  regime_label_tr?: string;
  ml_win_prob_pct?: number;
  buy_trigger_tr?: string;
  sell_trigger_tr?: string;
  support_level: number;
  resistance_level: number;
  recommended_entry: number;
  recommended_sl: number;
  recommended_tp1: number;
  recommended_tp2: number;
  rr_ratio: number;
  cost_erosion_pct: number;
  news_catalyst?: {
    id: string;
    title_tr: string;
    causal_chain_tr?: string;
    source_name: string;
    source_handle?: string;
    source_type?: string;
    urgency_score?: number;
    sentiment?: number;
    corroboration_count?: number;
    reliability_pct?: number;
    published_at?: string;
  } | null;
  causal_chain_tr?: string;
  priced_in?: boolean;
  priced_in_note_tr?: string;
  shockwave_active?: boolean;
  shockwave_direction?: string;
  shockwave_note_tr?: string;
}

export interface PersonalPaperSummary {
  starting_balance_usd: number;
  current_balance_usd: number;
  equity_usd: number;
  realized_pnl_usd: number;
  unrealized_pnl_usd: number;
  used_margin_usd: number;
  total_fees_usd: number;
  closed_count: number;
  win_rate_pct: number;
}

export interface PersonalTrade {
  id: string;
  symbol: string;
  direction: "BUY" | "SELL";
  broker: string;
  execution_mode: string;
  quantity: number;
  lot_size?: number;
  contract_size?: number;
  entry_price: number;
  current_price: number;
  exit_price?: number | null;
  stop_loss: number;
  tp1: number;
  tp2: number;
  leverage: number;
  broker_leverage_ratio?: string;
  liquidation_price?: number;
  notional_size?: number;
  margin_used: number;
  fee_usd?: number;
  unrealized_pnl: number;
  realized_pnl: number;
  roe_pct: number;
  status: "OPEN" | "CLOSED";
  close_reason: string | null;
  opened_at: string;
  closed_at: string | null;
  initial_stop_loss?: number;
  best_price?: number;
  tp1_hit?: boolean;
  breakeven_armed?: boolean;
}

export interface PersonalTestRun {
  id: string;
  symbols: string[];
  timeframe: string;
  total_trades: number;
  net_profit_pct: number;
  pairs: {
    symbol: string;
    display_name: string;
    style: string;
    trades: number;
    win_rate_pct: number;
    profit_factor: number;
    expectancy_r: number;
    net_profit_pct: number;
    max_drawdown_pct: number;
  }[];
  test_markers: Record<
    string,
    { time: number; direction: "BUY" | "SELL"; pnl_r: number; outcome: string }[]
  >;
  created_at: string;
}

export interface PersonalStateResponse {
  config: PersonalConfig;
  instruments: PersonalInstrument[];
  all_pairs: { symbol: string; display_name: string; asset_class: string }[];
  open_trades: PersonalTrade[];
  closed_trades: PersonalTrade[];
  paper_summary?: PersonalPaperSummary;
  latest_test: PersonalTestRun | null;
  brokers: {
    paper: { connected: boolean; label_tr: string };
    xm_mt5: { connected: boolean; mode?: string; message?: string; server?: string };
    ccxt: { connected: boolean; mode?: string; exchange?: string; message?: string };
  };
  live_order_guard?: {
    live_orders_enabled: boolean;
    simulation_guard_active: boolean;
    env_flag: string;
    badge_tr: string;
    badge_en: string;
  };
}

export interface PersonalSignalsResponse {
  symbol: string;
  display_name: string;
  timeframe: string;
  decimals: number;
  is_quarantined?: boolean;
  pair_tier?: string;
  buy_sell_ai_mode?: boolean;
  candidate_preview?: {
    status: "FORMING_WAIT_CLOSE";
    label_tr: string;
    direction: "BUY" | "SELL";
    bar_ts: number;
    timeframe: string;
    seconds_to_close: number;
    entry_price: number;
    sl_price: number;
    tp1_price: number;
    tp2_price: number;
    reason_tr: string;
  } | null;
  expert_commentary?: {
    verdict: "ONAYLI_AL" | "ONAYLI_SAT" | "PUSUDA_BEKLE" | string;
    badge_tr: string;
    reason_tr: string;
  } | null;
  ai_calibrated?: {
    regime_label_tr: string;
    supertrend_period: number;
    supertrend_mult: number;
    ema_filter_period: number;
    min_signal_gap_bars: number;
    adx_now: number;
  } | null;
  tick: {
    price: number;
    bid: number;
    ask: number;
    spread_pips: number;
    change_24h_pct: number;
    market_open?: boolean;
    status: string;
    status_label_tr?: string;
    reopens_at_tr?: string;
    feed_badge_tr?: string;
    is_fallback?: boolean;
    timestamp?: number;
  };
  candles: { time: number; open: number; high: number; low: number; close: number; volume: number }[];
  overlays: {
    supertrend: { time: number; value: number; trend: "UP" | "DOWN" }[];
    rsi_upper: { time: number; value: number }[];
    rsi_lower: { time: number; value: number }[];
    stoch_rsi: { time: number; k: number; d: number }[];
    custom_lines: PersonalCustomLineSeries[];
    oscillators: PersonalOscillatorBundle;
    smc_zones: PersonalSmcZone[];
    smc_liquidity: { ref_high: number; ref_low: number } | null;
    latest_rsi: number;
    latest_trend: "BUY" | "SELL" | "AL" | "SAT" | "İZLE";
    latest_atr: number;
    support_level: number;
    resistance_level: number;
  };
  markers: PersonalChartMarker[];
  active_signal: PersonalChartMarker | null;
  ai_insight: PersonalAiInsight | null;
  hit_stats: {
    total_signals: number;
    resolved: number;
    wins: number;
    win_rate_pct: number;
  };
}

async function reqJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetchWithSilentRetry(`${getApiBase()}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    cache: "no-store",
  });
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as Record<string, unknown>;
    const msg =
      (typeof body.message_tr === "string" && body.message_tr) ||
      (typeof body.detail === "string" && body.detail) ||
      `HTTP ${res.status}`;
    const richErr = new Error(msg) as RealBrokerRequiredErrorShape;
    richErr.status = res.status;
    if (typeof body.code === "string") richErr.code = body.code;
    if (typeof body.message_tr === "string") richErr.message_tr = body.message_tr;
    if (body.order_draft && typeof body.order_draft === "object") {
      richErr.order_draft = body.order_draft as Record<string, unknown>;
    }
    throw richErr;
  }
  return res.json() as Promise<T>;
}

export const personalApi = {
  getState: () => reqJson<PersonalStateResponse>("/api/personal/state"),
  updateConfig: (patch: Partial<PersonalConfig>) =>
    reqJson<PersonalConfig>("/api/personal/config", {
      method: "PUT",
      body: JSON.stringify(patch),
    }),
  getSignals: (symbol: string, timeframe: string, includeAi?: boolean) => {
    const q = new URLSearchParams({ symbol, timeframe });
    if (includeAi !== undefined) q.set("include_ai", String(includeAi));
    return reqJson<PersonalSignalsResponse>(`/api/personal/signals?${q.toString()}`);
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
    reqJson<PersonalTrade>("/api/personal/order", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  closePosition: (tradeId: string) =>
    reqJson<PersonalTrade>(`/api/personal/positions/${tradeId}/close`, {
      method: "POST",
    }),
  breakevenPosition: (tradeId: string) =>
    reqJson<PersonalTrade>(`/api/personal/positions/${tradeId}/breakeven`, {
      method: "POST",
    }),
  runTest: (timeframe: string) =>
    reqJson<PersonalTestRun>("/api/personal/run-test", {
      method: "POST",
      body: JSON.stringify({ timeframe }),
    }),
  resetPaperAccount: (newBalanceUsd?: number) =>
    reqJson<PersonalStateResponse>("/api/personal/paper-reset", {
      method: "POST",
      body: JSON.stringify(
        newBalanceUsd !== undefined ? { new_balance_usd: newBalanceUsd } : {}
      ),
    }),
};
