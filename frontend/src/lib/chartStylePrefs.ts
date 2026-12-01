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
const NFI_KEYS: Record<NfiScope, string> = { PRO: "qe:show-nfi-signals", PERSONAL: "qe:personal:show-nfi-signals" };
// Personal shows NFI signals by default (the owner's choice); Pro and Test lead with Supertrend 4h
const NFI_DEFAULTS: Record<NfiScope, boolean> = { PRO: false, PERSONAL: true };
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
 * NFI past signals on the charts. Off by default: across 9 crypto pairs (15m/30m/1h, 2025-2026) they were not
 * profitable in most cells, while Supertrend 4h was in every year tested. One tap turns them on (remembered).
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
