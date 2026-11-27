import { api } from "@/lib/api";

export interface PersonalConfig {
  enabled_pairs: string[];
  default_symbol: string;
  default_timeframe: string;
  autonomous_mode: boolean;
  execution_mode: "PAPER" | "BROKER_API";
  risk_pct: number;
  max_leverage: number;
  show_tp_sl_lines: boolean;
  show_past_markers: boolean;
  show_supertrend: boolean;
  show_rsi_bands: boolean;
  show_stoch_rsi: boolean;
}

export interface PersonalInstrument {
  symbol: string;
  display_name: string;
  asset_class: string;
  decimals: number;
  tv_symbol?: string;
  price?: number | null;
  daily_change_pct: number;
  status: string;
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
}

export interface PersonalSignalsResponse {
  symbol: string;
  display_name: string;
  timeframe: string;
  decimals: number;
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
    latest_rsi?: number;
  };
  markers: PersonalChartMarker[];
  active_signal: PersonalChartMarker | null;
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
  getSignals: (symbol: string, timeframe: string) =>
    api.get<PersonalSignalsResponse>(
      `/api/personal/signals?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}`
    ),
  placeOrder: (body: {
    symbol: string;
    direction: "BUY" | "SELL";
    timeframe: string;
    stop_loss?: number;
    tp1?: number;
    tp2?: number;
  }) => api.post<PersonalTrade>("/api/personal/order", body),
  closePosition: (id: string) =>
    api.post<PersonalTrade>(`/api/personal/positions/${encodeURIComponent(id)}/close`),
  runTest: (timeframe: string = "15m") =>
    api.post<PersonalTestRun>("/api/personal/run-test", { timeframe }),
};
