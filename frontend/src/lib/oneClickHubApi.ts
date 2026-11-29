/** Typed Frontend Client for 1-Click `EĞİT ➔ KÖR TEST ➔ KOPYALANABİLİR RAPOR` Hub (`/api/test-hub/*`). */

import { fetchWithSilentRetry, getApiBase } from "@/lib/api";
import type {
  BlindBacktestSummary,
  BlindEquityPoint,
  BlindMatrixRow,
  BlindScopePreset,
  BlindTradeRecord,
} from "@/lib/backtestApi";
import { hydrateEngineVersion } from "@/lib/version";

export interface OneClickPipelineProgress {
  job_id: string;
  version: string;
  engine_version: string;
  status: "IDLE" | "RUNNING" | "COMPLETED" | "FAILED";
  stage: 1 | 2 | 3;
  progress_pct: number;
  stage_label_tr: string;
  detail_tr: string;
  elapsed_ms?: number;
}

export interface OneClickTrainingStats {
  pairs_trained: number;
  lessons_ingested: number;
  ml_samples: number;
  active_rules_count: number;
  filter_mode: string;
  filter_mode_tr: string;
  ml_veto_enabled: boolean;
}

export interface OneClickPipelineReport {
  has_report: boolean;
  job_id: string | null;
  status: "IDLE" | "RUNNING" | "COMPLETED" | "FAILED";
  version: string;
  engine_version: string;
  brain_version?: number;
  codename?: string;
  engine_arch?: string;
  generation: number;
  brain_generation: number;
  brain_generation_label: string;
  display_badge_tr: string;
  completed_at?: string;
  completed_at_tr?: string;
  elapsed_ms?: number;
  zero_lookahead_verified?: boolean;
  t_oos_cutoff?: number;
  training_stats?: OneClickTrainingStats;
  summary?: BlindBacktestSummary;
  raw_summary?: BlindBacktestSummary;
  by_pair?: BlindMatrixRow[];
  equity_curve?: BlindEquityPoint[];
  trades?: BlindTradeRecord[];
  copyable_report_text: string;
  progress?: OneClickPipelineProgress | null;
  active_run?: OneClickPipelineProgress | null;
}

export interface OneClickJobStatusEnvelope {
  job_id: string;
  version: string;
  engine_version: string;
  status: "RUNNING" | "COMPLETED" | "FAILED";
  progress: OneClickPipelineProgress;
  error?: string | null;
  result?: OneClickPipelineReport | null;
}

export interface OneClickStartRequest {
  scope_preset?: BlindScopePreset;
  selected_symbol?: string;
  timeframe?: "1m" | "5m" | "10m" | "15m" | "30m" | "1h" | "4h" | "1d";
  lookback_days?: number;
  starting_capital_usd?: number;
}

async function reqHubJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetchWithSilentRetry(`${getApiBase()}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data?.detail || data?.error || detail;
    } catch {
      // ignore parse error
    }
    throw new Error(detail);
  }
  const payload = (await res.json()) as T;
  if (payload && typeof payload === "object") {
    hydrateEngineVersion(
      payload as {
        version?: string;
        engine_version?: string;
        codename?: string;
        generation?: number;
        brain_generation?: number;
      }
    );
  }
  return payload;
}

export const oneClickHubApi = {
  startRun: (body: OneClickStartRequest = {}, wait = false) =>
    reqHubJson<{
      job_id: string;
      version: string;
      engine_version: string;
      status: "RUNNING" | "COMPLETED" | "FAILED";
      progress: OneClickPipelineProgress;
      copyable_report_text?: string;
      summary?: BlindBacktestSummary;
    }>(`/api/test-hub/one-click-run${wait ? "?wait=true" : ""}`, {
      method: "POST",
      body: JSON.stringify({
        scope_preset: body.scope_preset ?? "TOP_12_PROFITABLE_REGIME",
        selected_symbol: body.selected_symbol ?? "XAUUSD",
        timeframe: body.timeframe ?? "15m",
        lookback_days: body.lookback_days ?? 30,
        starting_capital_usd: body.starting_capital_usd ?? 100,
      }),
    }),

  getJobStatus: (jobId: string) =>
    reqHubJson<OneClickJobStatusEnvelope>(`/api/test-hub/status/${encodeURIComponent(jobId)}`),

  getLatestReport: () => reqHubJson<OneClickPipelineReport>("/api/test-hub/latest-report"),
};
