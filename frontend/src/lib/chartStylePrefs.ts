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
