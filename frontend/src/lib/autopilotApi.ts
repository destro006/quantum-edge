"use client";

import { useCallback, useEffect, useState } from "react";
import { fetchWithSilentRetry, getApiBase } from "@/lib/api";

export type AutopilotScope = "PRO" | "PERSONAL" | "TEST";
export type AutopilotPreset = "CONSERVATIVE" | "BALANCED" | "ACTIVE" | "CUSTOM";
export type AutopilotSizingUnit = "USD" | "LOT" | "RISK_PCT";
export type AutopilotUniverseMode =
  | "BRAIN_FOCUS"
  | "ALL_OPEN"
  | "CRYPTO_ONLY"
  | "FX_METALS_ONLY"
  | "CUSTOM_LIST";

export interface AIAutopilotConfig {
  scope: AutopilotScope;
  enabled: boolean;
  pause_new_entries: boolean;
  intelligence_preset: AutopilotPreset;
  min_confluence_score: number;
  min_ml_win_prob: number;
  min_net_rr: number;
  use_brain_calibration_rules: boolean;
  use_x_news_shield: boolean;

  sizing_unit: AutopilotSizingUnit;
  stake_usd: number;
  max_stake_usd: number;
  fixed_lot: number;
  risk_pct: number;
  ai_dynamic_sizing: boolean;
  leverage: number;
  ai_auto_leverage: boolean;
  max_concurrent_positions: number;
  max_per_symbol: number;

  universe_mode: AutopilotUniverseMode;
  allowed_symbols: string[];
  allowed_styles: ("SCALP" | "INTRADAY" | "SWING")[];
  direction_mode: "BOTH" | "BUY_ONLY" | "SELL_ONLY";

  half_risk_at_055r: boolean;
  breakeven_and_tp1_at_085r: boolean;
  tp1_close_pct: number;
  chandelier_atr_trail: boolean;
  atr_mult: number;
  exit_on_opposing_shockwave: boolean;
  daily_max_loss_usd: number;
  daily_profit_target_usd: number | null;
  cooldown_after_consecutive_losses: number;
}

export interface AutopilotDecisionItem {
  id: string;
  ts: string;
  scope: AutopilotScope;
  kind: "ENTRY" | "MANAGE" | "EXIT" | "SKIP" | "CIRCUIT" | "SYSTEM";
  symbol: string;
  message_tr: string;
}

export interface AutopilotRuntime {
  equity_usd: number;
  open_ai_count: number;
  open_positions: Record<string, unknown>[];
  daily_realized_pnl_usd: number;
  daily_total_pnl_usd: number;
  consecutive_losses: number;
  max_concurrent_positions: number;
  cooldown_remaining_sec: number;
  circuit_breaker_reason: string | null;
  last_scan_age_sec: number | null;
  scanned_open_pairs: number;
  quant_v9?: {
    quant_regime?: string;
    quant_regime_tr?: string;
    hurst_proxy?: number;
    kaufman_er?: number;
    meta_prob_pct?: number;
    ev_r?: number;
    kelly_mult?: number;
  };
}

export interface AutopilotBrainSummary {
  brain_version: number;
  brain_generation?: number;
  brain_generation_label?: string;
  v9_bootcamp_completed?: boolean;
  champion_symbols?: string[];
  total_lessons: number;
  ml_samples: number;
  active_rules_count: number;
  focus_symbols: string[];
  last_lesson_tr: string;
  quant_regime?: string;
  quant_regime_tr?: string;
  hurst_proxy?: number;
  kaufman_er?: number;
  meta_prob_pct?: number;
  expected_value_r?: number;
  kelly_mult?: number;
}

export interface AutopilotStateResponse {
  scope: AutopilotScope;
  status: "OFF" | "ACTIVE" | "PAUSED_ENTRIES" | "COOLDOWN" | "CIRCUIT_BREAKER" | "NEEDS_BROKER";
  broker_ready: boolean;
  broker_connected: boolean;
  broker_label: string;
  kill_switch_active: boolean;
  config: AIAutopilotConfig;
  runtime: AutopilotRuntime;
  brain_summary: AutopilotBrainSummary;
  decision_feed: AutopilotDecisionItem[];
  prompt_tr?: string;
  closed_count?: number;
}

const _stateCache: Partial<Record<AutopilotScope, AutopilotStateResponse>> = {};

export function dispatchAutopilotDelta(state: AutopilotStateResponse): void {
  if (!state?.scope) return;
  _stateCache[state.scope] = state;
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("qe:autopilot-delta", { detail: state }));
  }
}

export function openRightSideAiAutopilotTab(scope: AutopilotScope): void {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("qe:open-ai-autopilot-tab", { detail: { scope } }));
  }
}

async function reqAutopilot<T>(path: string, init?: RequestInit): Promise<T> {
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

export const autopilotApi = {
  getState: async (scope: AutopilotScope): Promise<AutopilotStateResponse> => {
    const data = await reqAutopilot<AutopilotStateResponse>(
      `/api/autopilot/config?scope=${encodeURIComponent(scope)}`
    );
    dispatchAutopilotDelta(data);
    return data;
  },

  updateConfig: async (
    scope: AutopilotScope,
    patch: Partial<AIAutopilotConfig> & { clear_daily_profit_target?: boolean }
  ): Promise<AutopilotStateResponse> => {
    const data = await reqAutopilot<AutopilotStateResponse>("/api/autopilot/config", {
      method: "PUT",
      body: JSON.stringify({ scope, ...patch }),
    });
    dispatchAutopilotDelta(data);
    return data;
  },

  toggle: async (
    scope: AutopilotScope,
    enabled: boolean,
    pauseNewEntries?: boolean
  ): Promise<AutopilotStateResponse> => {
    const data = await reqAutopilot<AutopilotStateResponse>("/api/autopilot/toggle", {
      method: "POST",
      body: JSON.stringify({
        scope,
        enabled,
        ...(pauseNewEntries !== undefined ? { pause_new_entries: pauseNewEntries } : {}),
      }),
    });
    dispatchAutopilotDelta(data);
    return data;
  },

  panicClose: async (scope: AutopilotScope): Promise<AutopilotStateResponse> => {
    const data = await reqAutopilot<AutopilotStateResponse>("/api/autopilot/panic-close", {
      method: "POST",
      body: JSON.stringify({ scope, disable_autopilot: true }),
    });
    dispatchAutopilotDelta(data);
    return data;
  },
};

export function useAutopilotState(scope: AutopilotScope) {
  const [state, setState] = useState<AutopilotStateResponse | null>(() => _stateCache[scope] ?? null);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const next = await autopilotApi.getState(scope);
      setState(next);
    } catch {
      // ignore transient network errors
    }
  }, [scope]);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 4000);
    const onDelta = (ev: Event) => {
      const d = (ev as CustomEvent<AutopilotStateResponse>).detail;
      if (d?.scope === scope) {
        setState(d);
      }
    };
    window.addEventListener("qe:autopilot-delta", onDelta);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("qe:autopilot-delta", onDelta);
    };
  }, [scope, refresh]);

  const toggleMaster = useCallback(
    async (enabled: boolean, pauseNewEntries?: boolean) => {
      setBusy(true);
      try {
        return await autopilotApi.toggle(scope, enabled, pauseNewEntries);
      } finally {
        setBusy(false);
      }
    },
    [scope]
  );

  const patchConfig = useCallback(
    async (patch: Partial<AIAutopilotConfig> & { clear_daily_profit_target?: boolean }) => {
      setBusy(true);
      try {
        return await autopilotApi.updateConfig(scope, patch);
      } finally {
        setBusy(false);
      }
    },
    [scope]
  );

  const triggerPanicClose = useCallback(async () => {
    setBusy(true);
    try {
      return await autopilotApi.panicClose(scope);
    } finally {
      setBusy(false);
    }
  }, [scope]);

  return {
    state,
    busy,
    refresh,
    toggleMaster,
    patchConfig,
    triggerPanicClose,
  };
}
