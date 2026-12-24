"use client";

import { getApiBase } from "@/lib/api";
import { useTerminalStore } from "@/store/useTerminalStore";

/**
 * Per-member workspace sync. One JSON document per member on the server (`/api/workspace`) mirrors:
 * every `qe:*` preference key (chart style, personal view prefs, last view, engines / NOVA toggles, Heikin Ashi …),
 * the shared pair context, LOT/USD mode, dock height, alert prefs and the Pro terminal overlay toggles.
 * Writes are debounced (800 ms). Security / device keys (PIN lock, server URL, auth token, candle cache) never sync.
 */

const EXACT_KEYS = new Set([
  "qe_shared_pair_context_v1",
  "qe_size_display_mode",
  "qe_default_usd_mode_v2",
  "quantum-dock-height",
  "qe_alert_cooldown_min",
  "qe_specialist_tts",
  "qe_watchlist_favorites_v1",
  "qe_preferred_mode_v1",
]);
const NEVER = [/pin/i, /server_url/i, /auth_token/i, /^qe_candles/, /^qe_pending_/, /^qe_last_shown/];
const DEBOUNCE_MS = 800;
const HYDRATED_FLAG = "qe_ws_hydrated_v1";
export const WORKSPACE_SAVED_EVENT = "qe-workspace-saved";

export interface UsageStats {
  [kind: string]: Record<string, number>;
}

interface WorkspaceDoc {
  v?: number;
  local?: Record<string, string>;
  overlays?: Record<string, boolean>;
}

export function isSyncedKey(key: string): boolean {
  if (NEVER.some((re) => re.test(key))) return false;
  return key.startsWith("qe:") || EXACT_KEYS.has(key);
}

let timer: ReturnType<typeof setTimeout> | null = null;
let active = false;
let pendingUsage: { kind: string; key: string }[] = [];
let lastUsage: UsageStats = {};
const usageListeners = new Set<(u: UsageStats) => void>();

function snapshot(): WorkspaceDoc {
  const local: Record<string, string> = {};
  try {
    for (let i = 0; i < window.localStorage.length; i++) {
      const k = window.localStorage.key(i);
      if (!k || !isSyncedKey(k)) continue;
      const v = window.localStorage.getItem(k);
      if (v != null && v.length < 20000) local[k] = v;
    }
  } catch {
    // storage disabled
  }
  const overlays = { ...(useTerminalStore.getState().overlays as unknown as Record<string, boolean>) };
  return { v: 1, local, overlays };
}

async function push(): Promise<void> {
  timer = null;
  const usage = pendingUsage;
  pendingUsage = [];
  try {
    const res = await fetch(`${getApiBase()}/api/workspace`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workspace: snapshot(), usage_events: usage }),
    });
    if (res.ok) {
      const data = (await res.json()) as { usage_stats?: UsageStats };
      if (data.usage_stats) {
        lastUsage = data.usage_stats;
        usageListeners.forEach((fn) => fn(lastUsage));
      }
      window.dispatchEvent(new CustomEvent(WORKSPACE_SAVED_EVENT, { detail: { at: Date.now() } }));
    }
  } catch {
    pendingUsage = usage.concat(pendingUsage).slice(-50);
  }
}

export function scheduleWorkspaceSave(): void {
  if (!active || typeof window === "undefined") return;
  if (timer) clearTimeout(timer);
  timer = setTimeout(() => void push(), DEBOUNCE_MS);
}

export function recordUsage(kind: "pair" | "tf" | "view" | "mode", key: string): void {
  if (!active || !key) return;
  pendingUsage.push({ kind, key });
  if (pendingUsage.length > 50) pendingUsage = pendingUsage.slice(-50);
  scheduleWorkspaceSave();
}

export function subscribeUsage(fn: (u: UsageStats) => void): () => void {
  usageListeners.add(fn);
  fn(lastUsage);
  return () => usageListeners.delete(fn);
}

let storagePatched = false;

function patchStorage(): void {
  if (storagePatched) return;
  storagePatched = true;
  const proto = Storage.prototype;
  const origSet = proto.setItem;
  const origRemove = proto.removeItem;
  proto.setItem = function (this: Storage, key: string, value: string) {
    origSet.call(this, key, value);
    if (this === window.localStorage && isSyncedKey(key)) scheduleWorkspaceSave();
  };
  proto.removeItem = function (this: Storage, key: string) {
    origRemove.call(this, key);
    if (this === window.localStorage && isSyncedKey(key)) scheduleWorkspaceSave();
  };
}

/** Pulls the member's saved layout, applies it (reloading once if stored prefs changed) and starts auto-save. */
export async function startWorkspaceSync(): Promise<void> {
  if (typeof window === "undefined" || active) return;
  try {
    const res = await fetch(`${getApiBase()}/api/workspace`, { cache: "no-store" });
    if (res.ok) {
      const data = (await res.json()) as { workspace?: WorkspaceDoc; usage_stats?: UsageStats };
      lastUsage = data.usage_stats || {};
      usageListeners.forEach((fn) => fn(lastUsage));
      const ws = data.workspace || {};
      let changed = false;
      for (const [k, v] of Object.entries(ws.local || {})) {
        if (!isSyncedKey(k) || typeof v !== "string") continue;
        if (window.localStorage.getItem(k) !== v) {
          window.localStorage.setItem(k, v);
          changed = true;
        }
      }
      if (ws.overlays && typeof ws.overlays === "object") {
        const cur = useTerminalStore.getState().overlays as unknown as Record<string, boolean>;
        const next = { ...cur };
        for (const [k, v] of Object.entries(ws.overlays)) if (k in cur && typeof v === "boolean") next[k] = v;
        useTerminalStore.setState({ overlays: next as unknown as ReturnType<typeof useTerminalStore.getState>["overlays"] });
      }
      if (changed && !window.sessionStorage.getItem(HYDRATED_FLAG)) {
        window.sessionStorage.setItem(HYDRATED_FLAG, "1");
        window.location.reload();
        return;
      }
      window.sessionStorage.setItem(HYDRATED_FLAG, "1");
    }
  } catch {
    // offline: keep the local layout, auto-save resumes on the next change
  }
  active = true;
  patchStorage();
  let prev = useTerminalStore.getState();
  useTerminalStore.subscribe((s) => {
    if (s.overlays !== prev.overlays) scheduleWorkspaceSave();
    if (s.selectedSymbol !== prev.selectedSymbol) recordUsage("pair", s.selectedSymbol);
    if (s.timeframe !== prev.timeframe) recordUsage("tf", s.timeframe);
    prev = s;
  });
}

export function stopWorkspaceSync(): void {
  active = false;
  if (timer) clearTimeout(timer);
  timer = null;
}

/** "Düzeni Sıfırla": clears the saved layout on the server and the synced keys on this device. */
export async function resetWorkspace(): Promise<void> {
  try {
    await fetch(`${getApiBase()}/api/workspace`, { method: "DELETE" });
  } catch {
    // ignore
  }
  stopWorkspaceSync();
  try {
    const keys: string[] = [];
    for (let i = 0; i < window.localStorage.length; i++) {
      const k = window.localStorage.key(i);
      if (k && isSyncedKey(k)) keys.push(k);
    }
    keys.forEach((k) => window.localStorage.removeItem(k));
    window.sessionStorage.removeItem(HYDRATED_FLAG);
  } catch {
    // ignore
  }
  window.location.reload();
}
