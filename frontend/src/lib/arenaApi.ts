"use client";

import { getApiBase } from "@/lib/api";
import { hydrateEngineVersion } from "@/lib/version";

export type ArenaModeId = "SNIPER" | "BALANCED" | "ACTIVE";

export interface ArenaReadinessVerdict {
  status: "READY" | "VERIFYING" | "RISKY";
  badge_tr: string;
  short_tr: string;
  progress_trades: string;
  profitable_days_ratio_pct: number;
  reason_tr: string;
}

export interface ArenaModeCardSummary {
  mode_id: ArenaModeId;
  label_tr: string;
  short_tr: string;
  subtitle_tr: string;
  thresholds: {
    base_min_score: number;
    effective_min_score: number;
    bandit_score_bonus: number;
    min_meta_prob_pct: number;
    min_ev_r: number;
    max_open: number;
    max_per_cluster: number;
    risk_pct: number;
    stagnation_bars: number;
  };
  open_count: number;
  today: {
    day_key_tr: string;
    net_pnl_usd: number;
    realized_pnl_usd: number;
    unrealized_pnl_usd: number;
    net_pnl_pct: number;
    closed_trades: number;
    wins: number;
    losses: number;
    win_rate_pct: number;
    profit_factor: number;
    realized_rr: number;
    fees_usd: number;
    slippage_usd: number;
    max_dd_pct: number;
  };
  cumulative: {
    starting_equity_usd: number;
    live_equity_usd: number;
    realized_equity_usd: number;
    net_pnl_usd: number;
    net_pnl_pct: number;
    closed_trades: number;
    wins: number;
    losses: number;
    win_rate_pct: number;
    profit_factor: number;
    realized_rr: number;
    fees_usd: number;
    slippage_usd: number;
    funding_usd: number;
    max_dd_pct: number;
    profitable_days: number;
    total_active_days: number;
    fee_drag_ratio: number;
  };
  readiness_verdict: ArenaReadinessVerdict;
}

export interface ArenaOpenPosition {
  id: string;
  nfi_tag?: string;
  nfi_tag_label_tr?: string;
  mode_id: ArenaModeId;
  mode_label_tr: string;
  symbol: string;
  asset_class: string;
  cluster: string;
  decimals: number;
  direction: "BUY" | "SELL";
  timeframe: string;
  opened_at: string;
  entry_price: number;
  current_price: number;
  live_bid: number;
  live_ask: number;
  stop_loss: number;
  tp1: number;
  tp2: number;
  notional_usd: number;
  margin_used_usd: number;
  initial_risk_usd: number;
  entry_fee_usd: number;
  funding_fee_usd: number;
  tp1_hit: boolean;
  mfe_r: number;
  mae_r: number;
  bars_held: number;
  unrealized_pnl_usd: number;
  unrealized_r: number;
  score: number;
  meta_prob_pct: number;
  ev_r: number;
}

export interface ArenaClosedTrade {
  id: string;
  mode_id: ArenaModeId;
  mode_label_tr: string;
  symbol: string;
  decimals: number;
  direction: "BUY" | "SELL";
  timeframe: string;
  opened_at: string;
  closed_at: string;
  day_key_tr: string;
  entry_price: number;
  exit_price: number;
  notional_usd: number;
  gross_pnl_usd: number;
  net_pnl_usd: number;
  fee_usd: number;
  slippage_usd: number;
  funding_usd: number;
  realized_r: number;
  mfe_r: number;
  mae_r: number;
  tp1_hit: boolean;
  source?: string;
  close_reason: string;
  brain_unique_ingested: boolean;
  ai_lesson_tr: string;
}

export interface ArenaRadarCandidate {
  symbol: string;
  timeframe: string;
  direction: "BUY" | "SELL" | "NEUTRAL";
  score: number;
  eligible_mode: ArenaModeId | null;
  meta_prob_pct?: number;
  ev_r?: number;
  badge_tr: string;
}

export interface ArenaScannerTelemetry {
  status: "HYDRATING" | "SCANNING_LIVE";
  scanned_open_pairs: number;
  last_scan_ts: number;
  seconds_since_last_scan: number;
  seconds_until_next_5m_close: number;
  warmstart_24h_done: boolean;
  warmstart_24h_running: boolean;
  hydration: {
    running: boolean;
    completed: boolean;
    hydrated_pairs: number;
    total_pairs: number;
    progress_pct: number;
    current_symbol?: string;
    restore_running?: boolean;
    restore_completed?: boolean;
    restored_samples?: number;
    restored_rules?: number;
  };
}

export interface ArenaBrowserNotificationPayload {
  id: string;
  kind?: string;
  version?: string;
  day_key_tr: string;
  title_tr: string;
  body_tr: string;
  full_text: string;
  click_url?: string;
  created_ts?: number;
  created_at?: string;
}

export interface ArenaDeliveryReceipt {
  ok: boolean;
  id: string;
  is_test: boolean;
  version: string;
  sent_at: string;
  day_key_tr: string;
  title_tr: string;
  body_tr: string;
  full_text: string;
  delivered_channels: string[];
  delivered_count: number;
  channels: Record<
    string,
    {
      attempted: boolean;
      ok: boolean;
      status_code?: number;
      topic?: string;
      detail?: string;
    }
  >;
  ntfy_subscribe_url?: string;
}

export interface ArenaPushSettings {
  version: string;
  enabled: boolean;
  daily_push_time_tr: string;
  browser_push_enabled: boolean;
  ntfy_enabled: boolean;
  ntfy_server_url: string;
  ntfy_topic: string;
  ntfy_subscribe_url: string;
  ntfy_android_deep_link: string;
  telegram_enabled: boolean;
  telegram_configured: boolean;
  telegram_bot_token_masked: string;
  telegram_chat_id: string;
  web_push_subscription_count: number;
  last_daily_sent_day_tr: string;
  latest_browser_notification: ArenaBrowserNotificationPayload | null;
  last_delivery_receipt: ArenaDeliveryReceipt | null;
}

export interface ArenaStateResponse {
  ok: boolean;
  version: string;
  engine_version: string;
  codename: string;
  generation: number;
  display_badge_tr: string;
  day_key_tr: string;
  updated_at: string;
  today_leader_mode: ArenaModeId;
  today_leader_label_tr: string;
  overall_readiness_status: "READY" | "VERIFYING" | "RISKY";
  overall_readiness_short_tr: string;
  overall_readiness_banner_tr: string;
  unique_lessons_today: number;
  unique_lessons_total: number;
  arena_lessons_today?: number;
  hourly_lessons_today?: number;
  total_daily_lessons?: number;
  max_closed_trades?: number;
  total_open_positions?: number;
  last_scan_ts?: number;
  scanned_open_pairs?: number;
  radar_candidates?: ArenaRadarCandidate[];
  scanner_telemetry?: ArenaScannerTelemetry;
  ai_mode_recommendation: {
    recommended_mode: ArenaModeId;
    recommended_label_tr: string;
    reason_tr: string;
    current_regime: string;
    volatility_bucket: string;
    score_floor_adjustments: Record<string, number>;
  };
  modes: Record<ArenaModeId, ArenaModeCardSummary>;
  open_positions: ArenaOpenPosition[];
  recent_closed_trades: ArenaClosedTrade[];
  push_settings: ArenaPushSettings;
  copyable_daily_report_text: string;
}

export interface ArenaDailyHistoryItem {
  day_key_tr: string;
  version: string;
  leader_mode: ArenaModeId;
  leader_label_tr: string;
  unique_lessons_today: number;
  overall_readiness_short_tr: string;
  modes: Record<
    ArenaModeId,
    {
      net_pnl_usd: number;
      win_rate_pct: number;
      profit_factor: number;
      closed_trades: number;
      fees_usd: number;
      cumulative_equity_usd: number;
    }
  >;
  report_text: string;
}

let _swRegisteredOnce = false;
const LAST_SHOWN_PUSH_KEY = "qe_last_shown_arena_push_id";

export async function ensureArenaServiceWorkerRegistered(): Promise<ServiceWorkerRegistration | null> {
  if (typeof window === "undefined" || !("serviceWorker" in navigator)) {
    return null;
  }
  try {
    if (!_swRegisteredOnce) {
      _swRegisteredOnce = true;
      return await navigator.serviceWorker.register("/sw.js", { scope: "/" });
    }
    return (await navigator.serviceWorker.getRegistration("/")) ?? null;
  } catch {
    return null;
  }
}

export async function maybeShowNativeArenaNotification(
  payload: ArenaBrowserNotificationPayload | null | undefined,
  forceShow = false
): Promise<boolean> {
  if (!payload || typeof window === "undefined" || !("Notification" in window)) {
    return false;
  }
  if (Notification.permission !== "granted") {
    return false;
  }
  try {
    if (!forceShow && payload.id) {
      const prevId = window.localStorage.getItem(LAST_SHOWN_PUSH_KEY);
      if (prevId === payload.id) return false;
      window.localStorage.setItem(LAST_SHOWN_PUSH_KEY, payload.id);
    }
  } catch {
    // ignore storage errors
  }

  try {
    const reg = await ensureArenaServiceWorkerRegistered();
    if (reg && reg.active) {
      reg.active.postMessage({ type: "SHOW_ARENA_NOTIFICATION", payload });
      return true;
    }
    if (reg && "showNotification" in reg) {
      await reg.showNotification(payload.title_tr, {
        body: payload.body_tr,
        icon: "/icon.svg",
        tag: payload.id || "qe-arena-daily",
      });
      return true;
    }
    new Notification(payload.title_tr, { body: payload.body_tr, icon: "/icon.svg" });
    return true;
  } catch {
    return false;
  }
}

export async function getArenaState(): Promise<ArenaStateResponse> {
  const res = await fetch(`${getApiBase()}/api/arena/state`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Arena durumu alınamadı (HTTP ${res.status})`);
  }
  const data = (await res.json()) as ArenaStateResponse;
  hydrateEngineVersion(data);
  if (data.push_settings?.latest_browser_notification) {
    void maybeShowNativeArenaNotification(data.push_settings.latest_browser_notification, false);
  }
  return data;
}

export async function getArenaDailyHistory(days = 30): Promise<ArenaDailyHistoryItem[]> {
  const res = await fetch(`${getApiBase()}/api/arena/daily-history?days=${days}`, {
    cache: "no-store",
  });
  if (!res.ok) return [];
  const data = (await res.json()) as { ok: boolean; days?: ArenaDailyHistoryItem[]; version?: string };
  if (data.version) hydrateEngineVersion({ version: data.version });
  return Array.isArray(data.days) ? data.days : [];
}

export async function closeArenaPosition(params: {
  position_id?: string;
  mode_id?: ArenaModeId | "ALL";
  close_all?: boolean;
}): Promise<{ ok: boolean; closed_count: number; state: ArenaStateResponse }> {
  const res = await fetch(`${getApiBase()}/api/arena/close-position`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    throw new Error(`Pozisyon kapatılamadı (HTTP ${res.status})`);
  }
  const data = (await res.json()) as { ok: boolean; closed_count: number; state: ArenaStateResponse };
  if (data.state) hydrateEngineVersion(data.state);
  return data;
}

export async function openArenaManualTest(params: {
  mode_id: ArenaModeId | "ALL_3";
  symbol: string;
  direction: "BUY" | "SELL";
  timeframe?: string;
}): Promise<{ ok: boolean; opened_count: number; state: ArenaStateResponse }> {
  const res = await fetch(`${getApiBase()}/api/arena/open-manual-test`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.detail || `Anlık test emri açılamadı (HTTP ${res.status})`);
  }
  const data = (await res.json()) as { ok: boolean; opened_count: number; state: ArenaStateResponse };
  if (data.state) hydrateEngineVersion(data.state);
  return data;
}

export async function resetArenaMode(
  mode_id: ArenaModeId | "ALL"
): Promise<{ ok: boolean; state: ArenaStateResponse }> {
  const res = await fetch(`${getApiBase()}/api/arena/reset-mode`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode_id }),
  });
  if (!res.ok) {
    throw new Error(`Arena sıfırlanamadı (HTTP ${res.status})`);
  }
  return (await res.json()) as { ok: boolean; state: ArenaStateResponse };
}

export async function runArenaFast24hBackfill(): Promise<{
  ok: boolean;
  bars_replayed?: number;
  pairs_scanned?: number;
  trades_by_mode?: Record<ArenaModeId, number>;
  state: ArenaStateResponse;
}> {
  const res = await fetch(`${getApiBase()}/api/arena/fast-24h-backfill`, {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(`Son 24 saat doğrulaması çalıştırılamadı (HTTP ${res.status})`);
  }
  const data = (await res.json()) as {
    ok: boolean;
    bars_replayed?: number;
    pairs_scanned?: number;
    trades_by_mode?: Record<ArenaModeId, number>;
    state: ArenaStateResponse;
  };
  if (data.state) hydrateEngineVersion(data.state);
  return data;
}

export async function updateArenaPushSettings(
  patch: Partial<{
    enabled: boolean;
    daily_push_time_tr: string;
    browser_push_enabled: boolean;
    ntfy_enabled: boolean;
    ntfy_server_url: string;
    ntfy_topic: string;
    regenerate_ntfy_topic: boolean;
    telegram_enabled: boolean;
    telegram_bot_token: string;
    telegram_chat_id: string;
  }>
): Promise<ArenaPushSettings> {
  const res = await fetch(`${getApiBase()}/api/arena/push-settings`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) {
    throw new Error(`Bildirim ayarları kaydedilemedi (HTTP ${res.status})`);
  }
  const data = (await res.json()) as { ok: boolean; push_settings: ArenaPushSettings };
  return data.push_settings;
}

export async function sendArenaTestNotification(): Promise<{
  ok: boolean;
  receipt: ArenaDeliveryReceipt;
  push_settings: ArenaPushSettings;
}> {
  const res = await fetch(`${getApiBase()}/api/arena/send-test-notification`, {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(`Test bildirimi gönderilemedi (HTTP ${res.status})`);
  }
  const data = (await res.json()) as {
    ok: boolean;
    receipt: ArenaDeliveryReceipt;
    push_settings: ArenaPushSettings;
  };
  if (data.receipt) {
    void maybeShowNativeArenaNotification(
      {
        id: data.receipt.id,
        day_key_tr: data.receipt.day_key_tr,
        title_tr: data.receipt.title_tr,
        body_tr: data.receipt.body_tr,
        full_text: data.receipt.full_text,
        click_url: "/test?tab=arena",
      },
      true
    );
  }
  return data;
}
