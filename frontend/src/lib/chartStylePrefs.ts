"use client";

import { useSyncExternalStore } from "react";

/** Candle style shared by the Personal and Pro charts, remembered on this device. */
export type CandleStyle = "CANDLE" | "HEIKIN_ASHI";

const KEY = "qe:candle-style";
const listeners = new Set<() => void>();

function read(): CandleStyle {
  try {
    return window.localStorage.getItem(KEY) === "HEIKIN_ASHI" ? "HEIKIN_ASHI" : "CANDLE";
  } catch {
    return "CANDLE";
  }
}

let current: CandleStyle | null = null;

function snapshot(): CandleStyle {
  if (current === null) current = typeof window === "undefined" ? "CANDLE" : read();
  return current;
}

export function setCandleStyle(next: CandleStyle): void {
  current = next;
  try {
    window.localStorage.setItem(KEY, next);
  } catch {
    /* storage unavailable: keep it for this session only */
  }
  listeners.forEach((l) => l());
}

const ST_KEY = "qe:show-supertrend";
const stListeners = new Set<() => void>();
let stCurrent: boolean | null = null;

function stSnapshot(): boolean {
  if (stCurrent === null) {
    try {
      stCurrent = typeof window === "undefined" ? true : window.localStorage.getItem(ST_KEY) !== "0";
    } catch {
      stCurrent = true;
    }
  }
  return stCurrent;
}

/** Supertrend 4h signals on the charts (on by default), remembered on this device. */
export function useShowSupertrend(): [boolean, (v: boolean) => void] {
  const v = useSyncExternalStore(
    (cb) => {
      stListeners.add(cb);
      return () => stListeners.delete(cb);
    },
    stSnapshot,
    () => true,
  );
  const set = (next: boolean) => {
    stCurrent = next;
    try {
      window.localStorage.setItem(ST_KEY, next ? "1" : "0");
    } catch {
      /* session only */
    }
    stListeners.forEach((l) => l());
  };
  return [v, set];
}

type NfiScope = "PRO" | "PERSONAL";
// Separate, remembered choice per workspace. v2 key for Pro: the default flipped to ON (owner's choice
// 2026-12-01), so an older stored "off" does not linger. Both workspaces show NFI signals by default.
const NFI_KEYS: Record<NfiScope, string> = { PRO: "qe:show-nfi-signals-v2", PERSONAL: "qe:personal:show-nfi-signals" };
const NFI_DEFAULTS: Record<NfiScope, boolean> = { PRO: true, PERSONAL: true };
const nfiListeners = new Set<() => void>();
const nfiCurrent: Partial<Record<NfiScope, boolean>> = {};

function nfiSnapshot(scope: NfiScope): boolean {
  if (nfiCurrent[scope] === undefined) {
    try {
      const raw = typeof window === "undefined" ? null : window.localStorage.getItem(NFI_KEYS[scope]);
      nfiCurrent[scope] = raw === null ? NFI_DEFAULTS[scope] : raw === "1";
    } catch {
      nfiCurrent[scope] = NFI_DEFAULTS[scope];
    }
  }
  return nfiCurrent[scope] as boolean;
}

/**
 * NFI past signals on the charts. ON by default at the owner's request (2026-12-01): on crypto the server keeps
 * only those in the direction of the Supertrend 4h trend. They were not profitable after costs in most tested
 * cells (9 crypto pairs, 15m/30m/1h, 2025-2026), so each one carries a warning in its hover card.
 * One tap hides them (remembered).
 */
export function useShowNfiSignals(scope: NfiScope = "PRO"): [boolean, (v: boolean) => void] {
  const v = useSyncExternalStore(
    (cb) => {
      nfiListeners.add(cb);
      return () => nfiListeners.delete(cb);
    },
    () => nfiSnapshot(scope),
    () => NFI_DEFAULTS[scope],
  );
  const set = (next: boolean) => {
    nfiCurrent[scope] = next;
    try {
      window.localStorage.setItem(NFI_KEYS[scope], next ? "1" : "0");
    } catch {
      /* session only */
    }
    nfiListeners.forEach((l) => l());
  };
  return [v, set];
}

export function useCandleStyle(): [CandleStyle, (s: CandleStyle) => void] {
  const style = useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    snapshot,
    () => "CANDLE" as CandleStyle,
  );
  return [style, setCandleStyle];
}
