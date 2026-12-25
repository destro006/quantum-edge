"use client";

import { useCallback, useEffect, useState } from "react";
import { DEFAULT_TRADE_USD, setSavedSizeDisplayMode } from "@/lib/lots";

/**
 * Member cockpit preferences. Every key lives in localStorage under a synced name (`qe:*` or an exact synced key),
 * so `workspaceSync` mirrors it to `/api/workspace` for signed-in members and restores it on any device.
 */
export const FAVORITES_KEY = "qe_watchlist_favorites_v1";
export const PREFS_KEY = "qe:member_prefs_v1";
export const PREFS_EVENT = "qe-member-prefs";
/** Fired when the default trade budget changes: order tickets drop per-symbol amounts and re-fill from it. */
export const BUDGET_EVENT = "qe-member-budget";

export type BudgetMode = "25" | "50" | "100" | "CUSTOM" | "LOT";

export interface MemberPrefs {
  budget: BudgetMode;
  customBudgetUsd: number;
  soundAlerts: boolean;
}

export const DEFAULT_PREFS: MemberPrefs = { budget: "25", customBudgetUsd: 100, soundAlerts: true };

function read<T>(key: string, fallback: T): T {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? ({ ...(fallback as object), ...JSON.parse(raw) } as T) : fallback;
  } catch {
    return fallback;
  }
}

export function getMemberPrefs(): MemberPrefs {
  return read<MemberPrefs>(PREFS_KEY, DEFAULT_PREFS);
}

export function setMemberPrefs(patch: Partial<MemberPrefs>): MemberPrefs {
  const next = { ...getMemberPrefs(), ...patch };
  try {
    window.localStorage.setItem(PREFS_KEY, JSON.stringify(next));
  } catch {
    // storage disabled
  }
  if (patch.budget) setSavedSizeDisplayMode(patch.budget === "LOT" ? "LOT" : "USD"); // LOT / USD everywhere
  window.dispatchEvent(new CustomEvent(PREFS_EVENT));
  if (patch.budget !== undefined || patch.customBudgetUsd !== undefined) {
    window.dispatchEvent(new CustomEvent(BUDGET_EVENT, { detail: { usd: defaultBudgetUsd(next) } }));
  }
  return next;
}

export function useMemberPrefs(): [MemberPrefs, (patch: Partial<MemberPrefs>) => void] {
  const [prefs, setPrefs] = useState<MemberPrefs>(DEFAULT_PREFS);
  useEffect(() => {
    const sync = () => setPrefs(getMemberPrefs());
    sync();
    window.addEventListener(PREFS_EVENT, sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(PREFS_EVENT, sync);
      window.removeEventListener("storage", sync);
    };
  }, []);
  const update = useCallback((patch: Partial<MemberPrefs>) => setPrefs(setMemberPrefs(patch)), []);
  return [prefs, update];
}

/** USD amount for the selected budget (null for lot mode). */
export function budgetUsd(p: MemberPrefs): number | null {
  if (p.budget === "LOT") return null;
  if (p.budget === "CUSTOM") return Math.max(1, Number(p.customBudgetUsd) || 100);
  return Number(p.budget);
}

/** The member's default order amount in USD: the saved budget, or the platform default in lot mode / for guests. */
export function defaultBudgetUsd(p: MemberPrefs = getMemberPrefs()): number {
  return budgetUsd(p) ?? DEFAULT_TRADE_USD;
}

/** React hook form of `defaultBudgetUsd` (SSR-safe: starts at the platform default, then follows the saved prefs). */
export function useDefaultBudgetUsd(): number {
  const [prefs] = useMemberPrefs();
  return defaultBudgetUsd(prefs);
}

/** Keeps a component's own amount state pre-filled with the member's default budget (re-fills when it changes). */
export function useBudgetPrefill(setUsd: (usd: number) => void): number {
  const usd = useDefaultBudgetUsd();
  useEffect(() => {
    setUsd(usd);
  }, [usd, setUsd]);
  return usd;
}

export function getFavorites(): string[] {
  if (typeof window === "undefined") return [];
  try {
    const v = JSON.parse(window.localStorage.getItem(FAVORITES_KEY) || "[]");
    return Array.isArray(v) ? v.filter((s) => typeof s === "string").slice(0, 12) : [];
  } catch {
    return [];
  }
}

export function useFavorites(): [string[], (symbol: string) => void] {
  const [favs, setFavs] = useState<string[]>([]);
  useEffect(() => {
    const sync = () => setFavs(getFavorites());
    sync();
    window.addEventListener(PREFS_EVENT, sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(PREFS_EVENT, sync);
      window.removeEventListener("storage", sync);
    };
  }, []);
  const toggle = useCallback((symbol: string) => {
    const cur = getFavorites();
    const next = cur.includes(symbol) ? cur.filter((s) => s !== symbol) : [...cur, symbol].slice(-12);
    try {
      window.localStorage.setItem(FAVORITES_KEY, JSON.stringify(next));
    } catch {
      // storage disabled
    }
    window.dispatchEvent(new CustomEvent(PREFS_EVENT));
    setFavs(next);
  }, []);
  return [favs, toggle];
}

let audioCtx: AudioContext | null = null;

/** Short two-tone chime for a new signal, only when the member enabled 🔔 sound alerts. */
export function playSignalChime(direction: "BUY" | "SELL"): void {
  if (typeof window === "undefined" || !getMemberPrefs().soundAlerts) return;
  try {
    const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return;
    audioCtx = audioCtx || new Ctor();
    const t = audioCtx.currentTime;
    const tones = direction === "BUY" ? [660, 880] : [880, 560];
    tones.forEach((f, i) => {
      const o = audioCtx!.createOscillator();
      const g = audioCtx!.createGain();
      o.frequency.value = f;
      g.gain.setValueAtTime(0.0001, t + i * 0.16);
      g.gain.exponentialRampToValueAtTime(0.12, t + i * 0.16 + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + i * 0.16 + 0.15);
      o.connect(g).connect(audioCtx!.destination);
      o.start(t + i * 0.16);
      o.stop(t + i * 0.16 + 0.16);
    });
  } catch {
    // audio blocked until the first user gesture
  }
}
