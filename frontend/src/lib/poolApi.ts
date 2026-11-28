/** Typed Frontend API Client & Live Event Bus for the 80-Pair Multi-Exchange Pool (`/api/pool/*`). */

import { fetchWithSilentRetry, getApiBase } from "@/lib/api";
import type { AssetClass } from "@/lib/types";

export type PoolGroupKey =
  | "CRYPTO_50"
  | "COMMODITIES_10"
  | "FOREX_10"
  | "INDICES_EQUITIES_10";

export type PoolTierKey =
  | "CHAMPION_ACTIVE"
  | "SHADOW_WATCH"
  | "SPREAD_OR_CHOP_REJECTED";

export interface PoolPairEvaluationItem {
  rank: number;
  symbol: string;
  display_name: string;
  asset_class: AssetClass;
  decimals: number;
  pool_group: PoolGroupKey;
  sub_class: string;
  best_exchange: "BINANCE" | "OKX" | "BYBIT" | "TRADFI" | string;
  venues_supported: string[];
  live_price: number;
  change_24h_pct: number;
  volume_24h_usd: number;
  avg_spread_bps: number;
  market_open: boolean;
  status_label_tr: string;
  reopens_at_tr: string;
  blind_trades_count: number;
  wins_count: number;
  losses_count: number;
  win_rate_pct: number;
  net_profit_factor: number;
  net_pnl_usd: number;
  net_r: number;
  max_dd_pct: number;
  best_strategy_tr: string;
  pool_tier: PoolTierKey;
  pool_tier_label_tr: string;
  pinned_showcase: boolean;
  is_core_17: boolean;
  data_source: string;
  bars_evaluated: number;
  latest_signal_dir: "BUY" | "SELL" | "NEUTRAL";
  latest_signal_score: number;
  updated_at: string;
}

export interface PoolSummary {
  scanned_count: number;
  total_pool_size: number;
  champion_count: number;
  shadow_count: number;
  rejected_count: number;
  net_pnl_usd: number;
  net_r: number;
  avg_pf: number;
  avg_win_rate_pct: number;
  open_blind_count: number;
  closed_blind_count: number;
  scan_in_progress: boolean;
  current_batch_symbols: string[];
  sweep_cycles: number;
  last_sweep_completed_at: string | null;
  exchanges_online: string[];
  batch_size: number;
}

export interface PoolOverviewResponse {
  summary: PoolSummary;
  active_top20_symbols: string[];
  items: PoolPairEvaluationItem[];
}

export interface PoolBlindTradeItem {
  id: string;
  symbol: string;
  display_name: string;
  asset_class: AssetClass;
  pool_group: PoolGroupKey;
  best_exchange: string;
  trade_origin: "HISTORICAL_BLIND" | "LIVE_BLIND";
  status: "OPEN" | "CLOSED";
  direction: "BUY" | "SELL";
  strategy_tr: string;
  entry_time: number;
  exit_time: number | null;
  entry_price: number;
  current_price: number;
  exit_price: number | null;
  stop_loss: number;
  initial_sl: number;
  tp1_price: number;
  tp2_price: number;
  tp1_hit: number;
  breakeven_armed: number;
  half_risk_locked: number;
  stake_usd: number;
  leverage: number;
  mfe_r: number;
  mae_r: number;
  fee_usd: number;
  gross_pnl_usd: number;
  net_pnl_usd: number;
  net_r: number;
  close_reason: string;
  ai_evaluation_tr: string;
  brain_trained: number;
  created_at: string;
}

export interface PoolTradesResponse {
  count: number;
  trades: PoolBlindTradeItem[];
}

let _cachedPoolOverview: PoolOverviewResponse | null = null;
let _inflightOverview: Promise<PoolOverviewResponse> | null = null;

export function getCachedPoolOverview(): PoolOverviewResponse | null {
  return _cachedPoolOverview;
}

export function dispatchPoolDelta(delta: Partial<PoolOverviewResponse>): void {
  if (typeof window === "undefined") return;
  if (_cachedPoolOverview && delta.summary) {
    _cachedPoolOverview = {
      ..._cachedPoolOverview,
      summary: { ..._cachedPoolOverview.summary, ...delta.summary },
      active_top20_symbols: delta.active_top20_symbols ?? _cachedPoolOverview.active_top20_symbols,
    };
  }
  window.dispatchEvent(new CustomEvent("qe:pool-delta", { detail: delta }));
}

async function reqPoolJson<T>(path: string, init?: RequestInit): Promise<T> {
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

export const poolApi = {
  getOverview: async (force: boolean = false): Promise<PoolOverviewResponse> => {
    if (!force && _inflightOverview) return _inflightOverview;
    _inflightOverview = reqPoolJson<PoolOverviewResponse>("/api/pool/overview")
      .then((res) => {
        _cachedPoolOverview = res;
        return res;
      })
      .finally(() => {
        _inflightOverview = null;
      });
    return _inflightOverview;
  },

  getTrades: (params?: {
    symbol?: string;
    origin?: "ALL" | "LIVE_BLIND" | "HISTORICAL_BLIND";
    status?: "ALL" | "OPEN" | "CLOSED";
    limit?: number;
  }): Promise<PoolTradesResponse> => {
    const q = new URLSearchParams();
    if (params?.symbol && params.symbol !== "ALL") q.set("symbol", params.symbol);
    if (params?.origin && params.origin !== "ALL") q.set("origin", params.origin);
    if (params?.status && params.status !== "ALL") q.set("status", params.status);
    q.set("limit", String(params?.limit ?? 200));
    return reqPoolJson<PoolTradesResponse>(`/api/pool/trades?${q.toString()}`);
  },

  scanNow: async (wait: boolean = false): Promise<PoolOverviewResponse> => {
    const res = await reqPoolJson<PoolOverviewResponse>(`/api/pool/scan-now?wait=${wait ? "true" : "false"}`, {
      method: "POST",
      body: JSON.stringify({ timeframe: "15m", wait }),
    });
    _cachedPoolOverview = res;
    return res;
  },

  pinShowcase: async (symbol: string, pinned?: boolean): Promise<{
    ok: boolean;
    symbol: string;
    pinned_showcase: boolean;
    overview: PoolOverviewResponse;
  }> => {
    const res = await reqPoolJson<{
      ok: boolean;
      symbol: string;
      pinned_showcase: boolean;
      overview: PoolOverviewResponse;
    }>("/api/pool/pin-showcase", {
      method: "POST",
      body: JSON.stringify({ symbol, ...(pinned !== undefined ? { pinned } : {}) }),
    });
    _cachedPoolOverview = res.overview;
    dispatchPoolDelta(res.overview);
    return res;
  },

  getExportUrl: (fmt: "txt" | "csv" = "txt"): string =>
    `${getApiBase()}/api/pool/export-report?format=${fmt}`,
};
