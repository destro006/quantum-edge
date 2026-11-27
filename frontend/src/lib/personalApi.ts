import { api } from "@/lib/api";

export type IndicatorType =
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

export interface PersonalIndicatorInstance {
  id: string;
  type: IndicatorType;
  enabled: boolean;
  params: Record<string, number>;
  color: string;
}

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

export interface PersonalConfig {
  enabled_pairs: string[];
  default_symbol: string;
  default_timeframe: string;
  autonomous_mode: boolean;
  execution_mode: "PAPER" | "BROKER_API";
  risk_pct: number;
  max_leverage: number;
  order_budget_usd: number;
  ai_support_enabled: boolean;
  ai_filter_in_autonomous: boolean;
  show_tp_sl_lines: boolean;
  show_past_markers: boolean;
  show_supertrend: boolean;
  show_rsi_bands: boolean;
  show_stoch_rsi: boolean;
  indicators_config: PersonalIndicatorInstance[];
  strategy_params: PersonalStrategyParams;
}

export interface PersonalInstrument {
  symbol: string;
  display_name: string;
  asset_class: string;
  decimals: number;
  tv_symbol?: string;
  price?: number | null;
  daily_change_pct: number;
  spread_pips?: number | null;
  status: string;
  trend_bias?: "AL" | "SAT" | "İZLE";
  latest_rsi?: number | null;
  is_quarantined?: boolean;
  pair_tier?: string;
}

export interface PersonalTrade {
  id: string;
  symbol: string;
  direction: "BUY" | "SELL";
  broker: string;
  execution_mode: string;
  quantity: number;
  entry_price: number;
  current_price: number;
  stop_loss: number;
  tp1: number;
  tp2: number;
  leverage: number;
  margin_used: number;
  unrealized_pnl: number;
  realized_pnl: number;
  roe_pct: number;
  status: "OPEN" | "CLOSED";
  close_reason?: string | null;
  opened_at: string;
  closed_at?: string | null;
  initial_quantity?: number;
  tp1_hit?: boolean;
  breakeven_armed?: boolean;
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
  status: string;
  outcome_r: number;
  source: string;
  created_at: string;
}

export interface PersonalTestPairResult {
  symbol: string;
  display_name: string;
  trades: number;
  win_rate_pct: number;
  net_profit_pct: number;
  profit_factor: number;
  max_drawdown_pct: number;
  avg_rr: number;
}

export interface PersonalTestRun {
  id: string;
  symbols: string[];
  timeframe: string;
  total_trades: number;
  net_profit_pct: number;
  pairs: PersonalTestPairResult[];
  test_markers: Record<
    string,
    { time: number; direction: "BUY" | "SELL"; pnl_r: number; outcome: string }[]
  >;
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

export interface PersonalSmcZone {
  id: string;
  kind: "OB_BULL" | "OB_BEAR" | "FVG_BULL" | "FVG_BEAR";
  label: string;
  start_time: number;
  end_time: number;
  high: number;
  low: number;
  mitigated: boolean;
}

export interface PersonalOscillatorsPayload {
  rsi?: { enabled: boolean; period: number; upper: number; lower: number; points: { time: number; value: number }[] };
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
  atr?: { enabled: boolean; period: number; points: { time: number; value: number }[] };
}

export interface PersonalAiInsight {
  bias: "AL" | "SAT" | "BEKLE";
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
  support_level: number;
  resistance_level: number;
  recommended_entry: number;
  recommended_sl: number;
  recommended_tp1: number;
  recommended_tp2: number;
  rr_ratio: number;
  cost_erosion_pct: number;
}

export interface PersonalStateResponse {
  config: PersonalConfig;
  instruments: PersonalInstrument[];
  all_pairs: { symbol: string; display_name: string; asset_class: string }[];
  open_trades: PersonalTrade[];
  closed_trades: PersonalTrade[];
  latest_test: PersonalTestRun | null;
  brokers: {
    paper: { connected: boolean; label_tr: string };
    xm_mt5: { connected: boolean; message?: string };
    ccxt: { connected: boolean; message?: string };
  };
  live_order_guard?: {
    live_orders_enabled: boolean;
    simulation_guard_active: boolean;
    mode: string;
    badge_tr: string;
    env_flag: string;
  };
}

export interface PersonalSignalsResponse {
  symbol: string;
  display_name: string;
  timeframe: string;
  decimals: number;
  is_quarantined?: boolean;
  pair_tier?: string;
  tick: {
    symbol: string;
    price: number;
    bid: number;
    ask: number;
    spread_pips: number;
    change_24h_pct: number;
    timestamp: number;
    status: string;
  };
  candles: { time: number; open: number; high: number; low: number; close: number; volume: number }[];
  overlays: {
    supertrend: { time: number; value: number; trend: "UP" | "DOWN" }[];
    rsi_upper: { time: number; value: number }[];
    rsi_lower: { time: number; value: number }[];
    stoch_rsi: { time: number; k: number; d: number }[];
    custom_lines?: PersonalCustomLineSeries[];
    oscillators?: PersonalOscillatorsPayload;
    smc_zones?: PersonalSmcZone[];
    smc_liquidity?: { ref_high: number; ref_low: number } | null;
    latest_rsi?: number;
    latest_trend?: "AL" | "SAT" | "İZLE";
    latest_atr?: number;
    support_level?: number;
    resistance_level?: number;
    latest_setup?: {
      direction: "BUY" | "SELL";
      trigger_time: number;
      entry_price: number;
      sl_price: number;
      tp1_price: number;
      tp2_price: number;
      rr_ratio: number;
    } | null;
  };
  markers: PersonalChartMarker[];
  active_signal: PersonalChartMarker | null;
  ai_insight?: PersonalAiInsight | null;
  hit_stats: {
    total_signals: number;
    resolved: number;
    wins: number;
    win_rate_pct: number;
  };
}

export const personalApi = {
  getState: () => api.get<PersonalStateResponse>("/api/personal/state"),
  updateConfig: (patch: Partial<PersonalConfig>) =>
    api.put<PersonalConfig>("/api/personal/config", patch),
  getSignals: (symbol: string, timeframe: string, includeAi?: boolean) => {
    const aiParam = includeAi === undefined ? "" : `&include_ai=${includeAi ? "true" : "false"}`;
    return api.get<PersonalSignalsResponse>(
      `/api/personal/signals?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}${aiParam}`
    );
  },
  placeOrder: (body: {
    symbol: string;
    direction: "BUY" | "SELL";
    timeframe: string;
    stop_loss?: number;
    tp1?: number;
    tp2?: number;
    entry_price?: number;
    budget_usd?: number;
    risk_pct?: number;
    leverage?: number;
  }) => api.post<PersonalTrade>("/api/personal/order", body),
  closePosition: (id: string) =>
    api.post<PersonalTrade>(`/api/personal/positions/${encodeURIComponent(id)}/close`),
  runTest: (timeframe: string = "15m") =>
    api.post<PersonalTestRun>("/api/personal/run-test", { timeframe }),
};
