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

// v2 key: the default flipped to ON (owner's choice 2026-12-01), so an older stored "off" does not linger
const NFI_KEY = "qe:show-nfi-signals-v2";
const nfiListeners = new Set<() => void>();
let nfiCurrent: boolean | null = null;

function nfiSnapshot(): boolean {
  if (nfiCurrent === null) {
    try {
      nfiCurrent = typeof window === "undefined" ? true : window.localStorage.getItem(NFI_KEY) !== "0";
    } catch {
      nfiCurrent = true;
    }
  }
  return nfiCurrent;
}

/**
 * NFI past signals on the charts. ON by default at the owner's request (2026-12-01): on crypto the server keeps
 * only those in the direction of the Supertrend 4h trend. They were not profitable after costs in most tested
 * cells (9 crypto pairs, 15m/30m/1h, 2025-2026), so each one carries a warning in its hover card.
 * One tap hides them (remembered).
 */
export function useShowNfiSignals(): [boolean, (v: boolean) => void] {
  const v = useSyncExternalStore(
    (cb) => {
      nfiListeners.add(cb);
      return () => nfiListeners.delete(cb);
    },
    nfiSnapshot,
    () => true,
  );
  const set = (next: boolean) => {
    nfiCurrent = next;
    try {
      window.localStorage.setItem(NFI_KEY, next ? "1" : "0");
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
