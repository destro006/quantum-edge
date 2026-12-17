/** Typed API client for NOVA (`NOVA_OMEGA_V1`) Per-Pair & Per-Timeframe (`15m · 30m · 1h · 4h`) Signal System. */

import { fetchWithSilentRetry, getApiBase } from "@/lib/api";
import type { ChartHistoryRangeKey } from "@/lib/chartDeepApi";

export interface NovaRuntimeConfig {
  enabled: boolean;
  chart_overlay_default: boolean;
  test_trader_enabled: boolean;
  alerts_enabled: boolean;
  consensus_only: boolean;
  updated_at: string;
}

export interface NovaScorecard {
  count: number;
  open_count: number;
  buys?: number;
  sells?: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  profit_factor: number;
  net_r: number;
  expectancy_r: number;
  max_dd_r: number;
  tp1_hit_rate_pct?: number;
}

export interface NovaSignalRecord {
  id: string;
  symbol: string;
  timeframe: string;
  timeframe_label_tr: string;
  bar_ts: number;
  entry_ts: number;
  direction: "BUY" | "SELL" | string;
  entry_price: number;
  sl_price: number;
  tp1_price: number;
  tp2_price: number;
  tp1_r: number;
  tp2_r: number;
  cost_r?: number;
  score: number;
  specialist: string;
  specialist_label_tr: string;
  confirmed_specialists?: string[];
  is_consensus: boolean;
  tp1_hit: boolean;
  outcome: "OPEN" | "TP_HIT" | "SL_HIT" | string;
  outcome_label_tr: string;
  realized_r: number;
  exit_reason: string;
  resolved_ts: number | null;
  reason_tr: string;
  is_live_forward?: boolean;
}

export interface NovaXray {
  bar_ts: number;
  status_code: string;
  badge_tr: string;
  trend_tr: string;
  adx14: number;
  rsi14: number;
  specialists_tr: string;
  summary_tr: string;
}

export interface NovaSpecialistMeta {
  family: string;
  name_tr: string;
  ema200_gate?: boolean;
  oos?: { n: number; buys: number; sells: number; wr: number; pf: number; net_r: number; exp_r: number };
  disc?: { n: number; buys: number; sells: number; wr: number; pf: number; net_r: number; exp_r: number };
}

export interface NovaSignalsResponse {
  enabled: boolean;
  engine_id: string;
  engine_version: string;
  symbol: string;
  asset_group?: string;
  requested_timeframe: string;
  effective_timeframe: string;
  timeframe_label_tr: string;
  is_projected: boolean;
  projection_note_tr: string | null;
  range_key: ChartHistoryRangeKey;
  supported: boolean;
  council_title_tr: string;
  specialists?: NovaSpecialistMeta[];
  slot_evidence?: {
    oos?: { n: number; buys: number; sells: number; wr: number; pf: number; net_r: number; exp_r: number };
    disc?: { n: number; buys: number; sells: number; wr: number; pf: number; net_r: number; exp_r: number };
  };
  exit_describe_tr: string;
  status_tr: string;
  xray: NovaXray;
  stats: NovaScorecard;
  stats_range?: NovaScorecard;
  stats_full_window?: NovaScorecard;
  total_signals_available: number;
  last_signal: NovaSignalRecord | null;
  signals: NovaSignalRecord[];
}

export interface NovaStateResponse {
  engine_id: string;
  engine_version: string;
  config: NovaRuntimeConfig;
  supported_timeframes: string[];
  exit_describe_tr: string;
  registered_forward_ts: number;
  research_summary: {
    group_slots_validated?: number;
    pair_slots_validated?: number;
    families_scanned?: number;
    premier_engines_integrated?: string[];
    timeframes?: string[];
    total_oos_trades?: number;
    portfolio_oos_win_rate_pct?: number;
    portfolio_oos_net_r?: number;
    portfolio_oos_expectancy_r?: number;
  };
  slots: Array<{
    slot_key: string;
    asset_group: string;
    timeframe: string;
    timeframe_label_tr: string;
    council_title_tr: string;
    specialists: NovaSpecialistMeta[];
    evidence?: {
      oos?: { n: number; wr: number; pf: number; net_r: number };
    };
  }>;
  forward_stats: NovaScorecard;
  all_recorded_stats: NovaScorecard;
  recent_signals: NovaSignalRecord[];
}

export const novaApi = {
  async getState(): Promise<NovaStateResponse> {
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/state`, { cache: "no-store" });
    if (!res.ok) throw new Error(`NOVA state HTTP ${res.status}`);
    return (await res.json()) as NovaStateResponse;
  },

  async updateConfig(patch: Partial<NovaRuntimeConfig>): Promise<{ ok: boolean; config: NovaRuntimeConfig }> {
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (!res.ok) throw new Error(`NOVA config HTTP ${res.status}`);
    return (await res.json()) as { ok: boolean; config: NovaRuntimeConfig };
  },

  async getSignals(
    symbol: string,
    timeframe: string,
    rangeKey: ChartHistoryRangeKey = "1H",
  ): Promise<NovaSignalsResponse> {
    const qs = new URLSearchParams({
      symbol,
      timeframe,
      range: rangeKey,
    });
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/signals?${qs.toString()}`, {
      cache: "no-store",
    });
    if (!res.ok) throw new Error(`NOVA signals HTTP ${res.status}`);
    return (await res.json()) as NovaSignalsResponse;
  },
};
