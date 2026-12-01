"use client";

import { useSyncExternalStore } from "react";

/** Which blocks of the Personal workspace are shown. Stored per device (localStorage). */
export interface PersonalViewPrefs {
  /** Grafik üstü zaman dilimi + geçmiş aralığı çubuğu */
  chartToolbar: boolean;
  /** Sinyal özeti (dönem sinyal sayısı / isabet) */
  signalStats: boolean;
  /** Uzman piyasa yorumu şeridi */
  commentary: boolean;
  /** Grafik üzerindeki hızlı lot / AL-SAT çubuğu */
  lotBar: boolean;
  /** Üst bardaki ikinci araç satırı (zaman dilimi, BUY/SELL, indikatör) */
  subBar: boolean;
  /** Sol izleme listesi */
  watchlist: boolean;
  /** Sağ işlem / AI paneli */
  actionDock: boolean;
  /** Alt açık işlemler / sinyal geçmişi paneli */
  bottomDock: boolean;
}

export type PersonalViewKey = keyof PersonalViewPrefs;

export const PERSONAL_VIEW_LABELS: Record<PersonalViewKey, string> = {
  chartToolbar: "Zaman dilimi ve geçmiş aralığı",
  signalStats: "Sinyal özeti",
  commentary: "Uzman yorumu şeridi",
  lotBar: "Grafikte hızlı lot / AL-SAT",
  subBar: "Üst araç satırı",
  watchlist: "İzleme listesi",
  actionDock: "Sağ işlem / AI paneli",
  bottomDock: "Alt işlem paneli",
};

export const FULL_VIEW: PersonalViewPrefs = {
  chartToolbar: true,
  signalStats: true,
  commentary: true,
  lotBar: true,
  subBar: true,
  watchlist: true,
  actionDock: true,
  bottomDock: true,
};

export const SIMPLE_VIEW: PersonalViewPrefs = {
  chartToolbar: true,
  signalStats: false,
  commentary: false,
  lotBar: false,
  subBar: false,
  watchlist: false,
  actionDock: false,
  bottomDock: false,
};

/** Phone held sideways: only blocks that fit next to a usable chart. */
const LANDSCAPE_ALLOWED: PersonalViewKey[] = ["chartToolbar", "watchlist", "actionDock"];

const KEY = "qe:personal-view-prefs";
let current: PersonalViewPrefs = FULL_VIEW;
let loaded = false;
const listeners = new Set<() => void>();

function load(): void {
  if (loaded || typeof window === "undefined") return;
  loaded = true;
  try {
    const raw = window.localStorage.getItem(KEY);
    if (raw) current = { ...FULL_VIEW, ...(JSON.parse(raw) as Partial<PersonalViewPrefs>) };
  } catch {
    /* storage unavailable: full view */
  }
}

function save(next: PersonalViewPrefs): void {
  current = next;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    /* ignore */
  }
  listeners.forEach((l) => l());
}

function subscribe(l: () => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

function snapshot(): PersonalViewPrefs {
  load();
  return current;
}

export function isSimpleView(p: PersonalViewPrefs): boolean {
  return (Object.keys(SIMPLE_VIEW) as PersonalViewKey[]).every((k) => p[k] === SIMPLE_VIEW[k]);
}

export function usePersonalViewPrefs() {
  const prefs = useSyncExternalStore(subscribe, snapshot, () => FULL_VIEW);
  return {
    prefs,
    simple: isSimpleView(prefs),
    setPref: (k: PersonalViewKey, v: boolean) => save({ ...current, [k]: v }),
    applyPreset: (p: "simple" | "full") => save(p === "simple" ? SIMPLE_VIEW : FULL_VIEW),
  };
}

/** Prefs actually applied: on a phone held sideways, blocks that would crush the chart stay hidden. */
export function effectiveViewPrefs(p: PersonalViewPrefs, landscapePhone: boolean): PersonalViewPrefs {
  if (!landscapePhone) return p;
  const out = { ...p };
  (Object.keys(out) as PersonalViewKey[]).forEach((k) => {
    if (!LANDSCAPE_ALLOWED.includes(k)) out[k] = false;
  });
  return out;
}
