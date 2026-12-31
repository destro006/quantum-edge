/** Typed API client for NOVA V5 (`NOVA_CORTEX_V5`) Causal Multi-Timeframe & Paper-Learning Signal System. */

import { fetchWithSilentRetry, getApiBase } from "@/lib/api";
import type { ChartHistoryRangeKey } from "@/lib/chartDeepApi";

export const NOVA_CONFIG_UPDATED_EVENT = "nova-config-updated";
export const NOVA_BRAIN_GENERATION_EVENT = "nova-brain-generation-changed";

export interface NovaRuntimeConfig {
  enabled: boolean;
  chart_overlay_default: boolean;
  test_trader_enabled: boolean;
  alerts_enabled: boolean;
  consensus_only: boolean;
  aplus_only: boolean;
  htf_filter_enabled: boolean;
  orderflow_filter_enabled: boolean;
  session_news_shield_enabled: boolean;
  dynamic_exit_enabled: boolean;
  adaptive_weights_enabled: boolean;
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
  aplus_count?: number;
  aplus_win_rate_pct?: number;
}

export interface NovaDecisionContribution {
  family: string;
  name_tr: string;
  side?: string;
  cluster: string;
  role: string;
  effective_power: number;
  discounted_in_cluster: boolean;
  adaptive_weight: number;
  bandit_multiplier: number;
  uncertainty: number;
}

export interface NovaDecisionTrace {
  engine_id: string;
  engine_version: string;
  decision: "SIGNAL" | "ABSTAIN" | string;
  veto_code?: string;
  veto_reason_tr?: string;
  symbol: string;
  asset_group: string;
  timeframe: string;
  bar_ts: number;
  bar_close_ts: number;
  evaluated_now_ts?: number | null;
  closed_bars_used: number;
  synthetic_bars_dropped: number;
  orthogonal_cluster_count?: number;
  total_firing_specialists?: number;
  buy_cluster_power?: number;
  sell_cluster_power?: number;
  context_id: number;
  p_edge?: number;
  p_uncertainty?: number;
  paper_trades_ingested: number;
  closed_series_trades: number;
  sl_buffer_mult?: number;
  fast_harvest?: boolean;
  contributions: NovaDecisionContribution[];
}

export interface NovaSignalRecord {
  id: string;
  engine_id?: string;
  engine_version?: string;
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
  tp1_part?: number;
  lock_r_after_tp1?: number;
  trail_atr_mult?: number;
  structural_atr_px?: number;
  cost_r?: number;
  score: number;
  quality_grade?: "A+" | "A" | string;
  exit_profile?: string;
  exit_profile_label_tr?: string;
  specialist: string;
  specialist_label_tr: string;
  confirmed_specialists?: string[];
  confirmed_family_codes?: string[];
  is_consensus: boolean;
  htf_aligned?: boolean;
  flow_aligned?: boolean;
  adaptive_weight?: number;
  context_id?: number;
  decision_features?: number[];
  p_edge?: number;
  p_uncertainty?: number;
  decision_trace?: NovaDecisionTrace;
  tp1_hit: boolean;
  mfe_r?: number;
  mae_r?: number;
  pathology?: string;
  pathology_tr?: string;
  outcome: "OPEN" | "TP_HIT" | "SL_HIT" | string;
  outcome_label_tr: string;
  realized_r: number;
  exit_reason: string;
  resolved_ts: number | null;
  reason_tr: string;
  is_live_forward?: boolean;
  /** true when the bar is after the registry's calibration cutoff (or recorded live): out-of-sample */
  is_oos?: boolean;
  mfe_before_sl_r?: number;
  bars_held?: number;
  dna_cell?: string;
}

export interface NovaAiCortex {
  active: boolean;
  non_blocking_mode: boolean;
  provider: string;
  loss_fingerprint?: string;
  losses_analyzed: number;
  dominant_pathology: string;
  dominant_pathology_tr: string;
  dynamic_solution_tr: string;
  active_archetype_boost_tr?: string;
  fast_harvest_active?: boolean;
  sl_buffer_mult?: number;
  benched_engines?: string[];
  promoted_engines?: string[];
  pathology_counts?: Record<string, number>;
  ai_diagnosis_tr: string;
  updated_at?: string;
}

export interface NovaXray {
  bar_ts: number;
  status_code: string;
  badge_tr: string;
  trend_tr: string;
  htf_trend_tr?: string;
  flow_summary_tr?: string;
  news_shield_tr?: string;
  adx14: number;
  rsi14: number;
  specialists_tr: string;
  summary_tr: string;
  last_decision_trace?: NovaDecisionTrace;
}

export interface NovaSpecialistMeta {
  family: string;
  name_tr: string;
  ema200_gate?: boolean;
  adaptive_weight?: number;
  adaptive_status_tr?: string;
  oos?: { n?: number; buys?: number; sells?: number; wr: number; pf: number; net_r?: number; exp_r?: number };
  disc?: { n?: number; buys?: number; sells?: number; wr: number; pf: number; net_r?: number; exp_r?: number };
}

export interface NovaPaperLearningSummary {
  engine_version: string;
  total_paper_outcomes: number;
  wins: number;
  losses: number;
  win_rate_pct: number | null;
  net_r: number;
  expectancy_r: number | null;
  last_closed_ts: number | null;
  recent_outcomes?: Array<{
    trade_id: string;
    symbol: string;
    timeframe: string;
    direction: string;
    specialist: string;
    realized_r: number;
    realized_pnl_usd: number;
    close_reason: string;
    closed_ts: number;
  }>;
}

export interface NovaSelfHealValidation {
  passed: boolean;
  reasons_tr?: string[] | null;
  baseline?: { count?: number; buys?: number; sells?: number; win_rate_pct?: number; net_r?: number; profit_factor?: number };
  candidate?: { count?: number; buys?: number; sells?: number; win_rate_pct?: number; net_r?: number; profit_factor?: number };
  ts?: number;
}

export interface NovaSelfHealPostmortem {
  signal_id?: string;
  symbol?: string;
  timeframe?: string;
  direction?: string;
  bar_ts?: number;
  resolved_ts?: number;
  sub_engine?: string;
  regime_at_entry?: string;
  root_cause?: string;
  root_cause_tr?: string;
  all_matched?: string[];
  stage?: string;
  realized_r?: number;
}

export interface NovaSelfHealSeries {
  brain_key: string;
  brain_label_tr: string;
  regime: string | null;
  regime_tr: string;
  regime_metrics?: { er?: number; atr_pct?: number } | null;
  phase: string | null;
  phase_tr: string;
  weights: Record<string, number>;
  entry_modes: Record<string, string>;
  counters?: { analyzed: number; promoted: number; rejected: number; no_fix: number } | null;
  last_postmortem?: NovaSelfHealPostmortem | null;
  last_fix?: { description_tr: string; rule: string; checkpoint_id: number; root_cause: string; ts: number; symbol?: string } | null;
  last_validation?: NovaSelfHealValidation | null;
  version?: number;
}

export interface NovaSelfHealSnapshot {
  version: string;
  sub_engines: Array<{ code: string; label_tr: string }>;
  regimes: Array<{ code: string; label_tr: string }>;
  rules_tr: Record<string, string>;
  brains: Array<{
    brain_key: string;
    label_tr: string;
    members: string[];
    timeframes: Record<
      string,
      {
        regime: string | null;
        regime_tr: string;
        phase: string | null;
        phase_tr: string;
        active_weights: Record<string, number>;
        active_entry_modes: Record<string, string>;
        counters?: { analyzed: number; promoted: number; rejected: number; no_fix: number };
        last_fix?: NovaSelfHealSeries["last_fix"];
        last_validation?: NovaSelfHealValidation | null;
        checkpoints: number;
      }
    >;
    root_cause_counts: Record<string, number>;
  }>;
  recent_postmortems: Array<NovaSelfHealPostmortem & { status: string; brain_key: string }>;
}

export interface NovaSignalsResponse {
  enabled: boolean;
  engine_id: string;
  engine_version: string;
  symbol: string;
  asset_group?: string;
  micro_profile?: string;
  requested_timeframe: string;
  effective_timeframe: string;
  timeframe_label_tr: string;
  is_projected: boolean;
  projection_note_tr: string | null;
  range_key: ChartHistoryRangeKey;
  self_healing?: NovaSelfHealSeries | null;
  supported: boolean;
  aplus_only?: boolean;
  council_title_tr: string;
  specialists?: NovaSpecialistMeta[];
  slot_evidence?: {
    oos?: { n: number; buys: number; sells: number; wr: number; pf: number; net_r: number; exp_r: number };
    disc?: { n: number; buys: number; sells: number; wr: number; pf: number; net_r: number; exp_r: number };
  };
  exit_describe_tr: string;
  status_tr: string;
  ai_cortex?: NovaAiCortex | null;
  xray: NovaXray;
  paper_outcomes_applied?: number;
  /** out-of-sample win rate; null while fewer than min_display_sample OOS signals have resolved (never the in-sample replay) */
  accuracy_pct?: number | null;
  raw_sample_accuracy_pct?: number | null;
  profit_factor?: number | null;
  resolved_count?: number;
  min_display_sample?: number;
  low_sample?: boolean;
  shield_active?: boolean;
  display_badge_tr?: string;
  brain_generation?: number;
  precision_shield?: { active: boolean; status_tr?: string } | null;
  visible_window_start_ts?: number;
  accuracy_scope_tr?: string;
  stats: NovaScorecard;
  stats_range?: NovaScorecard;
  stats_full_window?: NovaScorecard;
  stats_live_forward?: NovaScorecard;
  stats_oos_replay?: NovaScorecard;
  stats_in_sample?: NovaScorecard;
  in_sample_note_tr?: string;
  forward_start_ts?: number;
  calibration_cutoff_ts?: number;
  total_signals_available: number;
  last_signal: NovaSignalRecord | null;
  signals: NovaSignalRecord[];
}

export interface NovaSignalsBundleResponse {
  enabled: boolean;
  symbol: string;
  range_key: ChartHistoryRangeKey;
  packs: Record<string, NovaSignalsResponse>;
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
    dual_book_per_pair?: string;
    premier_engines_integrated?: string[];
    v2_pillars?: string[];
    timeframes?: string[];
    total_oos_trades?: number;
    portfolio_oos_win_rate_pct?: number;
    portfolio_oos_net_r?: number;
    portfolio_oos_expectancy_r?: number;
    aplus_oos_trades?: number;
    aplus_oos_win_rate_pct?: number;
    aplus_oos_net_r?: number;
    aplus_oos_expectancy_r?: number;
  };
  adaptive_summary?: {
    window_trades: number;
    paper_outcomes_sampled?: number;
    ledger_outcomes_sampled?: number;
    total_resolved_sampled: number;
    specialists: Record<
      string,
      {
        trades: number;
        paper_trades?: number;
        win_rate_pct: number;
        expectancy_r: number;
        weight: number;
        status_tr: string;
      }
    >;
  };
  paper_learning?: NovaPaperLearningSummary;
  ai_postmortems?: Array<{
    slot_key: string;
    symbol: string;
    timeframe: string;
    losses_analyzed: number;
    dominant_pathology_tr: string;
    dynamic_solution_tr: string;
    provider: string;
    ai_diagnosis_tr: string;
    updated_at: string;
  }>;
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

export interface NovaLeaderboardItem {
  symbol: string;
  asset_class?: string;
  timeframe: string;
  timeframe_label_tr: string;
  is_projected?: boolean;
  accuracy_pct: number | null;
  raw_sample_accuracy_pct?: number | null;
  profit_factor: number | null;
  net_r: number | null;
  resolved_count: number;
  min_display_sample?: number;
  open_count?: number;
  low_sample: boolean;
  shield_active?: boolean;
  display_badge_tr?: string;
  confidence_tier_tr?: string;
  last_signal_direction?: "BUY" | "SELL" | null;
  last_direction: "BUY" | "SELL" | null;
  last_signal_ts?: number | null;
  market_cap_rank?: number;
  volume_24h_usd?: number;
}

export interface NovaLeaderboardResponse {
  ok: boolean;
  timeframe: string;
  requested_timeframe: string;
  timeframe_label_tr: string;
  is_projected?: boolean;
  projection_note_tr?: string | null;
  range_key?: string;
  confident_min_samples: number;
  brain_generation?: number;
  count: number;
  items: NovaLeaderboardItem[];
}

export interface NovaTrainerLiveStatus {
  active: boolean;
  queue_depth: number;
  current_cell: string | null;
  cells_trained_24h: number;
  promotions_24h: number;
  graduated_60_plus_24h: number;
  stepping_stones_24h: number;
  shields_activated_24h: number;
}

export interface NovaMatrixTopPerformer {
  symbol: string;
  timeframe: string;
  win_rate_pct: number;
  profit_factor: number;
  sample_size: number;
}

export interface NovaMatrixTimeframeSummary {
  total_cells: number;
  confident_cells: number;
  ge_70_count: number;
  ge_60_count: number;
  stepping_stone_55_60_count: number;
  under_60_count: number;
  shielded_count: number;
  avg_win_rate_pct: number;
  top_performers: NovaMatrixTopPerformer[];
}

export interface NovaMatrix560Summary extends NovaMatrixTimeframeSummary {
  by_timeframe?: Record<string, NovaMatrixTimeframeSummary>;
}

export interface NovaBrainInterventionRow {
  ts: number;
  time_tsi: string;
  symbol: string;
  timeframe: string;
  trigger_tr: string;
  discomfort_score: number;
  wrong_signal_lesson_tr: string;
  action_taken_tr: string;
  outcome_tier:
    | "GRADUATED_60_PLUS"
    | "SELECTIVE_SNIPER_60_PLUS"
    | "STEPPING_STONE_UPGRADE"
    | "DEFENSIVE_SELECTIVE_SHIELD"
    | "KEEP_CURRENT"
    | string;
  before_wr_pct: number;
  after_wr_pct: number;
  delta_wr_pct: number;
  before_pf: number;
  after_pf: number;
  holdout_sample_n: number;
}

export interface NovaSimulationDailyDigest {
  balance_usd: number;
  equity_usd: number;
  net_pnl_24h_usd: number;
  closed_24h: number;
  wins_24h: number;
  win_rate_24h_pct: number;
  open_positions_count: number;
}

export interface NovaBrainHistoryDay {
  date_tsi: string;
  total_ge_60_cells: number;
  cells_trained: number;
  promotions: number;
  avg_wr_pct: number;
  sim_net_pnl_usd: number;
}

export interface NovaDailyBrainReportResponse {
  ok?: boolean;
  generated_at_tsi: string;
  report_date_tsi: string;
  release_sha: string;
  brain_generation: number;
  trainer_live_status: NovaTrainerLiveStatus;
  matrix_560_summary: NovaMatrix560Summary;
  today_interventions: NovaBrainInterventionRow[];
  simulation_daily_digest: NovaSimulationDailyDigest;
  executive_summary_tr: string;
  history_days: NovaBrainHistoryDay[];
}

const _leaderboardClientCache = new Map<string, { ts: number; data: NovaLeaderboardResponse }>();
const LEADERBOARD_CLIENT_TTL_MS = 6000;
let _dailyBrainReportMemo: { ts: number; key: string; data: NovaDailyBrainReportResponse } | null = null;
let _dailyBrainReportInflight: Promise<NovaDailyBrainReportResponse> | null = null;
let _observedBrainGeneration = 0;

function noteObservedBrainGeneration(gen?: number | null): void {
  const g = Number(gen || 0);
  if (!Number.isFinite(g) || g <= 0) return;
  if (_observedBrainGeneration > 0 && g !== _observedBrainGeneration) {
    _leaderboardClientCache.clear();
    _dailyBrainReportMemo = null;
    if (typeof window !== "undefined") {
      window.dispatchEvent(new Event(NOVA_BRAIN_GENERATION_EVENT));
    }
  }
  _observedBrainGeneration = g;
}

export const novaApi = {
  async getDailyBrainReport(
    opts?: { date?: string; days?: number; force?: boolean },
  ): Promise<NovaDailyBrainReportResponse> {
    const days = Math.max(1, Math.min(30, Number(opts?.days ?? 7) || 7));
    const dateKey = opts?.date ? String(opts.date).trim() : "";
    const cacheKey = `${dateKey}:${days}`;
    const now = Date.now();
    if (!opts?.force && _dailyBrainReportMemo && _dailyBrainReportMemo.key === cacheKey && now - _dailyBrainReportMemo.ts <= 12_000) {
      return _dailyBrainReportMemo.data;
    }
    if (!opts?.force && _dailyBrainReportInflight) {
      return _dailyBrainReportInflight;
    }
    const qs = new URLSearchParams({ days: String(days) });
    if (dateKey) qs.set("date", dateKey);
    const p = (async () => {
      try {
        const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/daily-brain-report?${qs.toString()}`, {
          cache: "no-store",
        });
        if (!res.ok) throw new Error(`AI Beyin raporu HTTP ${res.status}`);
        const data = (await res.json()) as NovaDailyBrainReportResponse;
        noteObservedBrainGeneration(data.brain_generation);
        _dailyBrainReportMemo = { ts: Date.now(), key: cacheKey, data };
        return data;
      } finally {
        _dailyBrainReportInflight = null;
      }
    })();
    _dailyBrainReportInflight = p;
    return p;
  },

  async triggerBrainRetrain(symbols?: string[]): Promise<{ ok: boolean; enqueued: number; queue_depth: number; message_tr?: string }> {
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/brain-retrain-run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(symbols && symbols.length > 0 ? { symbols } : {}),
    });
    if (!res.ok) throw new Error(`Öz-eğitim tetikleme HTTP ${res.status}`);
    _dailyBrainReportMemo = null;
    return (await res.json()) as { ok: boolean; enqueued: number; queue_depth: number; message_tr?: string };
  },
  async getLeaderboard(
    timeframe: string,
    force = false,
    rangeKey: ChartHistoryRangeKey = "1H",
  ): Promise<NovaLeaderboardResponse> {
    const tfKey = String(timeframe || "15m").trim().toLowerCase();
    const cKey = `${tfKey}:${rangeKey}`;
    const now = Date.now();
    const hit = _leaderboardClientCache.get(cKey);
    if (!force && hit && now - hit.ts <= LEADERBOARD_CLIENT_TTL_MS) {
      return hit.data;
    }
    const qs = new URLSearchParams({ timeframe: tfKey, range: rangeKey });
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/leaderboard?${qs.toString()}`, {
      cache: "no-store",
    });
    if (!res.ok) throw new Error(`NOVA sıralama HTTP ${res.status}`);
    const data = (await res.json()) as NovaLeaderboardResponse;
    noteObservedBrainGeneration(data.brain_generation);
    _leaderboardClientCache.set(cKey, { ts: now, data });
    return data;
  },
  async getSelfHealing(brain?: string): Promise<NovaSelfHealSnapshot> {
    const qs = brain ? `?${new URLSearchParams({ brain }).toString()}` : "";
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/self-healing${qs}`, { cache: "no-store" });
    if (!res.ok) throw new Error(`Öz-iyileşme HTTP ${res.status}`);
    return (await res.json()) as NovaSelfHealSnapshot;
  },

  async getState(): Promise<NovaStateResponse> {
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/state`, { cache: "no-store" });
    if (!res.ok) throw new Error(`NOVA durum HTTP ${res.status}`);
    return (await res.json()) as NovaStateResponse;
  },

  async updateConfig(patch: Partial<NovaRuntimeConfig>): Promise<{ ok: boolean; config: NovaRuntimeConfig }> {
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (!res.ok) throw new Error(`NOVA ayar HTTP ${res.status}`);
    const data = (await res.json()) as { ok: boolean; config: NovaRuntimeConfig };
    if (typeof window !== "undefined") {
      window.dispatchEvent(new Event(NOVA_CONFIG_UPDATED_EVENT));
    }
    return data;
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
    if (!res.ok) throw new Error(`NOVA sinyal HTTP ${res.status}`);
    const data = (await res.json()) as NovaSignalsResponse;
    noteObservedBrainGeneration(data.brain_generation);
    return data;
  },

  async getSignalsBundle(
    symbol: string,
    rangeKey: ChartHistoryRangeKey = "1H",
  ): Promise<NovaSignalsBundleResponse> {
    const qs = new URLSearchParams({
      symbol,
      range: rangeKey,
    });
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/signals/bundle?${qs.toString()}`, {
      cache: "no-store",
    });
    if (!res.ok) throw new Error(`NOVA paket HTTP ${res.status}`);
    const bundle = (await res.json()) as NovaSignalsBundleResponse;
    if (bundle?.packs) {
      for (const pk of Object.values(bundle.packs)) {
        if (pk?.brain_generation) {
          noteObservedBrainGeneration(pk.brain_generation);
          break;
        }
      }
    }
    return bundle;
  },

  async diagnoseFailures(
    symbol: string,
    timeframe: string,
    rangeKey: ChartHistoryRangeKey = "1H",
  ): Promise<{ ok: boolean; symbol: string; timeframe: string; ai_cortex: NovaAiCortex }> {
    const qs = new URLSearchParams({
      symbol,
      timeframe,
      range: rangeKey,
    });
    const res = await fetchWithSilentRetry(`${getApiBase()}/api/nova/ai-diagnose?${qs.toString()}`, {
      method: "POST",
    });
    if (!res.ok) throw new Error(`NOVA AI analiz HTTP ${res.status}`);
    return (await res.json()) as { ok: boolean; symbol: string; timeframe: string; ai_cortex: NovaAiCortex };
  },
};
