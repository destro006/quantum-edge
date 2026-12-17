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

type ElimScope = "PRO" | "PERSONAL";
const ELIM_KEYS: Record<ElimScope, string> = { PRO: "qe:show-eliminated", PERSONAL: "qe:personal:show-eliminated" };
// Personal shows what the guards blocked by default (the owner asked to see missed opportunities)
const ELIM_DEFAULTS: Record<ElimScope, boolean> = { PRO: false, PERSONAL: true };
const elimListeners = new Set<() => void>();
const elimCurrent: Partial<Record<ElimScope, boolean>> = {};

function elimSnapshot(scope: ElimScope): boolean {
  if (elimCurrent[scope] === undefined) {
    try {
      const raw = typeof window === "undefined" ? null : window.localStorage.getItem(ELIM_KEYS[scope]);
      elimCurrent[scope] = raw === null ? ELIM_DEFAULTS[scope] : raw === "1";
    } catch {
      elimCurrent[scope] = ELIM_DEFAULTS[scope];
    }
  }
  return elimCurrent[scope] as boolean;
}

/** Grey "Elendi" badges: NFI candidates a guard blocked, with what happened afterwards (display only). */
export function useShowEliminated(scope: ElimScope = "PRO"): [boolean, (v: boolean) => void] {
  const v = useSyncExternalStore(
    (cb) => {
      elimListeners.add(cb);
      return () => elimListeners.delete(cb);
    },
    () => elimSnapshot(scope),
    () => ELIM_DEFAULTS[scope],
  );
  const set = (next: boolean) => {
    elimCurrent[scope] = next;
    try {
      window.localStorage.setItem(ELIM_KEYS[scope], next ? "1" : "0");
    } catch {
      /* session only */
    }
    elimListeners.forEach((l) => l());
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

type EngScope = "PRO" | "PERSONAL";
const ENG_KEYS: Record<EngScope, string> = { PRO: "qe:engines:v1", PERSONAL: "qe:personal:engines:v1" };
// Owner's choice (2026-12-08): every validated single engine is drawn by default next to HARMAN, for more
// BUY / SELL on the charts. Charts only: the autonomous trader still trades HARMAN's weighted vote.
const ENG_DEFAULT_ON: Record<EngScope, boolean> = { PRO: true, PERSONAL: true };
export const BLEND_ID = "HARMAN";
export const APEX_ID = "APEX";
const BLEND_DEFAULT_ON: Record<EngScope, boolean> = { PRO: true, PERSONAL: true }; // HARMAN on everywhere by default
const APEX_DEFAULT_ON: Record<EngScope, boolean> = { PRO: true, PERSONAL: true }; // APEX overlay on by default per workspace
const engListeners = new Set<() => void>();
const engCurrent: Partial<Record<EngScope, string>> = {};

function engSnapshot(scope: EngScope): string {
  if (engCurrent[scope] === undefined) {
    try {
      engCurrent[scope] = (typeof window === "undefined" ? null : window.localStorage.getItem(ENG_KEYS[scope])) ?? "{}";
    } catch {
      engCurrent[scope] = "{}";
    }
  }
  return engCurrent[scope] as string;
}

function parseEng(raw: string): Record<string, boolean> {
  try {
    const v = JSON.parse(raw) as unknown;
    return v && typeof v === "object" ? (v as Record<string, boolean>) : {};
  } catch {
    return {};
  }
}

/** On / off per extra signal engine (like the NFI and Supertrend switches), remembered on this device. */
export function useEngineToggles(scope: EngScope = "PRO"): {
  isOn: (id: string) => boolean;
  set: (id: string, on: boolean) => void;
  raw: string;
} {
  const raw = useSyncExternalStore(
    (cb) => {
      engListeners.add(cb);
      return () => engListeners.delete(cb);
    },
    () => engSnapshot(scope),
    () => "{}",
  );
  const map = parseEng(raw);
  const isOn = (id: string) =>
    id in map
      ? Boolean(map[id])
      : id === BLEND_ID
        ? BLEND_DEFAULT_ON[scope]
        : id === APEX_ID
          ? APEX_DEFAULT_ON[scope]
          : ENG_DEFAULT_ON[scope];
  const set = (id: string, on: boolean) => {
    const next = JSON.stringify({ ...parseEng(engSnapshot(scope)), [id]: on });
    engCurrent[scope] = next;
    try {
      window.localStorage.setItem(ENG_KEYS[scope], next);
    } catch {
      /* session only */
    }
    engListeners.forEach((l) => l());
  };
  return { isOn, set, raw };
}

const CONF_KEYS: Record<EngScope, string> = { PRO: "qe:engines:confirmed-only", PERSONAL: "qe:personal:engines:confirmed-only" };
const confListeners = new Set<() => void>();
const confCurrent: Partial<Record<EngScope, boolean>> = {};

function confSnapshot(scope: EngScope): boolean {
  if (confCurrent[scope] === undefined) {
    try {
      confCurrent[scope] = (typeof window === "undefined" ? null : window.localStorage.getItem(CONF_KEYS[scope])) === "1";
    } catch {
      confCurrent[scope] = false;
    }
  }
  return confCurrent[scope] as boolean;
}

/** Show only engine signals another engine confirmed (same direction, same pair, in the window before). */
export function useConfirmedOnly(scope: EngScope = "PRO"): [boolean, (v: boolean) => void] {
  const v = useSyncExternalStore(
    (cb) => {
      confListeners.add(cb);
      return () => confListeners.delete(cb);
    },
    () => confSnapshot(scope),
    () => false,
  );
  const set = (next: boolean) => {
    confCurrent[scope] = next;
    try {
      window.localStorage.setItem(CONF_KEYS[scope], next ? "1" : "0");
    } catch {
      /* session only */
    }
    confListeners.forEach((l) => l());
  };
  return [v, set];
}


type SignalGroupScope = "PRO" | "PERSONAL";
const NOVA_KEYS: Record<SignalGroupScope, string> = {
  PRO: "qe:nova:on:v1",
  PERSONAL: "qe:personal:nova:on:v1",
};
const novaListeners = new Set<() => void>();
const novaCurrent: Partial<Record<SignalGroupScope, boolean>> = {};

function novaSnapshot(scope: SignalGroupScope): boolean {
  if (novaCurrent[scope] === undefined) {
    try {
      const raw = typeof window === "undefined" ? null : window.localStorage.getItem(NOVA_KEYS[scope]);
      novaCurrent[scope] = raw === null ? true : raw === "1";
    } catch {
      novaCurrent[scope] = true;
    }
  }
  return novaCurrent[scope] as boolean;
}

/** Control 1: Dedicated NOVA multi-timeframe (15dk-4sa) signals switch (ON by default). */
export function useShowNovaSignals(scope: SignalGroupScope = "PRO"): [boolean, (v: boolean) => void] {
  const v = useSyncExternalStore(
    (cb) => {
      novaListeners.add(cb);
      return () => novaListeners.delete(cb);
    },
    () => novaSnapshot(scope),
    () => true,
  );
  const set = (next: boolean) => {
    novaCurrent[scope] = next;
    try {
      window.localStorage.setItem(NOVA_KEYS[scope], next ? "1" : "0");
    } catch {
      /* session only */
    }
    novaListeners.forEach((l) => l());
  };
  return [v, set];
}

const LEGACY_MASTER_KEYS: Record<SignalGroupScope, string> = {
  PRO: "qe:legacy-master:on:v1",
  PERSONAL: "qe:personal:legacy-master:on:v1",
};
const legacyListeners = new Set<() => void>();
const legacyCurrent: Partial<Record<SignalGroupScope, boolean>> = {};

function legacySnapshot(scope: SignalGroupScope): boolean {
  if (legacyCurrent[scope] === undefined) {
    try {
      const raw = typeof window === "undefined" ? null : window.localStorage.getItem(LEGACY_MASTER_KEYS[scope]);
      legacyCurrent[scope] = raw === null ? false : raw === "1";
    } catch {
      legacyCurrent[scope] = false;
    }
  }
  return legacyCurrent[scope] as boolean;
}

/** Control 2: Single unified master switch for ALL legacy/other signals (OFF by default so charts stay clean). */
export function useShowLegacyMaster(scope: SignalGroupScope = "PRO"): [boolean, (v: boolean) => void] {
  const v = useSyncExternalStore(
    (cb) => {
      legacyListeners.add(cb);
      return () => legacyListeners.delete(cb);
    },
    () => legacySnapshot(scope),
    () => false,
  );
  const set = (next: boolean) => {
    legacyCurrent[scope] = next;
    try {
      window.localStorage.setItem(LEGACY_MASTER_KEYS[scope], next ? "1" : "0");
    } catch {
      /* session only */
    }
    legacyListeners.forEach((l) => l());
  };
  return [v, set];
}
