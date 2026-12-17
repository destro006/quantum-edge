/** Typed API client for APEX (`APEX_TRUTH_V2`) Zero-Hallucination Dual-Book Signal & Regime Engine. */

import { fetchWithSilentRetry, getApiBase } from "@/lib/api";

export type ApexStrictnessMode = "INSTITUTIONAL" | "BALANCED";

export interface ApexRuntimeConfig {
  enabled: boolean;
  chart_overlay_default: boolean;
  test_trader_enabled: boolean;
  alerts_enabled: boolean;
  strictness_mode: ApexStrictnessMode;
  updated_at: string;
}

export interface ApexScorecard {
  count: number;
  open_count: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  avg_r: number;
  expectancy_r: number;
  net_r: number;
  profit_factor: number;
  max_dd_r: number;
  tp1_hit_rate_pct?: number;
  sharpe_per_trade?: number;
  deflated_sharpe_ratio?: number;
  positive_years?: number;
  compression_breakout_trades?: number;
  trend_value_sweep_trades?: number;
  structural_reversal_choch_trades?: number;
  buy_trades?: number;
  sell_trades?: number;
}

export interface ApexPairXray {
  symbol: string;
  timeframe: string;
  supported: boolean;
  bar_ts: number;
  status_code: string;
  status_badge_tr: string;
  regime: string;
  regime_label_tr: string;
  er20: number;
  chop14: number;
  vol_pct: number;
  adx14: number;
  htf_bias: number;
  htf_label_tr: string;
  long_ready?: boolean;
  short_ready?: boolean;
  long_status_tr?: string;
  short_status_tr?: string;
  summary_tr: string;
  updated_at?: string;
}

export interface ApexSignalRecord {
  id: string;
  symbol: string;
  timeframe: string;
  bar_ts: number;
  entry_ts: number;
  direction: "BUY" | "SELL";
  entry_price: number;
  sl_price: number;
  tp1_price: number;
  tp2_price: number;
  sl_dist: number;
  tp1_r: number;
  tp2_r: number;
  cost_rate: number;
  cost_r: number;
  score: number;
  trigger_type: string;
  regime: string;
  regime_label_tr: string;
  pillar_a_tr: string;
  pillar_b_tr: string;
  pillar_c_tr: string;
  reason_tr: string;
  is_live_forward?: boolean;
  outcome: "OPEN" | "TP_HIT" | "SL_HIT";
  outcome_label_tr: string;
  tp1_hit: boolean;
  realized_r: number;
  exit_reason: string | null;
  resolved_ts: number | null;
  created_at?: string;
}

export interface ApexVetoLogItem {
  id: number;
  symbol: string;
  timeframe: string;
  bar_ts: number;
  regime: string;
  regime_label_tr: string;
  er20: number;
  chop14: number;
  vol_pct: number;
  adx14: number;
  htf_bias: number;
  htf_label_tr: string;
  veto_stage: string;
  veto_code: string;
  veto_tr: string;
  recorded_at: string;
}

export interface ApexPairCard {
  symbol: string;
  asset_class: string;
  supported: boolean;
  timeframe: string;
  allow_sides: string;
  status_tr: string;
  exit_describe_tr: string;
  research_discovery: Partial<ApexScorecard>;
  research_oos: Partial<ApexScorecard>;
  research_years: {
    y2024: Partial<ApexScorecard>;
    y2025: Partial<ApexScorecard>;
    y2026: Partial<ApexScorecard>;
  };
  xray: ApexPairXray;
}

export interface ApexStateResponse {
  engine_id: string;
  engine_version: string;
  registered_forward_ts: number;
  config: ApexRuntimeConfig;
  methodology: Record<string, unknown>;
  research_summary: {
    tested_pairs_count: number;
    supported_pairs_count: number;
    unsupported_pairs_count: number;
    portfolio_oos_trades_stressed: number;
    portfolio_oos_win_rate_pct: number;
    portfolio_oos_net_r_stressed: number;
    portfolio_oos_expectancy_r_stressed: number;
  };
  supported_symbols: string[];
  unsupported_symbols: string[];
  pairs: ApexPairCard[];
  forward_scorecard: ApexScorecard;
  recent_signals: ApexSignalRecord[];
  recent_vetoes: ApexVetoLogItem[];
  ledger_health: {
    db_path: string;
    is_tmp_fallback: boolean;
    signals_rows: number;
    signals_cap: number;
    vetoes_rows: number;
    vetoes_cap: number;
  };
}

export interface ApexSignalsResponse {
  enabled: boolean;
  engine_id: string;
  engine_version: string;
  symbol: string;
  supported: boolean;
  supported_symbols?: string[];
  timeframe: string;
  chart_tf?: string | null;
  projection_note_tr?: string | null;
  range_key: string;
  window_start_ts: number;
  strictness_mode: ApexStrictnessMode;
  status_tr: string;
  exit_describe_tr: string;
  xray: ApexPairXray | null;
  stats: ApexScorecard;
  total_signals_available?: number;
  last_signal?: ApexSignalRecord | null;
  signals: ApexSignalRecord[];
}

export const apexApi = {
  async getState(): Promise<ApexStateResponse> {
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/apex/state`, { cache: "no-store" });
    if (!res.ok) {
      throw new Error("APEX durum verisi alınamadı.");
    }
    return (await res.json()) as ApexStateResponse;
  },

  async updateConfig(patch: Partial<ApexRuntimeConfig>): Promise<ApexStateResponse> {
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/apex/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (!res.ok) {
      throw new Error("APEX ayarı güncellenemedi.");
    }
    return (await res.json()) as ApexStateResponse;
  },

  async getSignals(symbol: string, rangeKey = "3A", chartTf?: string): Promise<ApexSignalsResponse> {
    const qs = new URLSearchParams({ symbol, range: rangeKey });
    if (chartTf) qs.set("chart_tf", chartTf);
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/apex/signals?${qs.toString()}`, {
      cache: "no-store",
    });
    if (!res.ok) {
      throw new Error("APEX grafik sinyalleri alınamadı.");
    }
    return (await res.json()) as ApexSignalsResponse;
  },
};
