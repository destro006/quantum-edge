"use client";

import { useEffect, useMemo, useState } from "react";
import { chartDeepApi, type EngineSignalsResponse, type ImmutableSignalRecord, type SignalEngineMeta } from "@/lib/chartDeepApi";
import { useConfirmedOnly, useEngineToggles } from "@/lib/chartStylePrefs";
import { engineHoverRecords, engineSignalItems, type SignalItem } from "@/lib/signalMarkers";

let enginesCache: SignalEngineMeta[] | null = null;
let enginesInflight: Promise<SignalEngineMeta[]> | null = null;

function loadEngines(): Promise<SignalEngineMeta[]> {
  if (enginesCache) return Promise.resolve(enginesCache);
  if (!enginesInflight) {
    enginesInflight = chartDeepApi
      .getSignalEngines()
      .then((r) => (enginesCache = r.engines ?? []))
      .catch(() => [])
      .finally(() => {
        enginesInflight = null;
      });
  }
  return enginesInflight;
}

export interface SignalEngineLayer {
  engines: SignalEngineMeta[];
  isOn: (id: string) => boolean;
  toggle: (id: string) => void;
  confirmedOnly: boolean;
  setConfirmedOnly: (v: boolean) => void;
  consensusWindowH: number | null;
  packs: Record<string, EngineSignalsResponse>;
  /** Badges for every switched-on engine that supports `symbol` (only confirmed ones in confirmed-only mode) */
  items: (symbol: string) => SignalItem[];
  hoverRecords: ImmutableSignalRecord[];
  /** Changes whenever what the chart should draw changes (for effect deps) */
  version: string;
}

/** The validated extra engines on a chart: their list, per-engine switches, each engine's signals and which
 *  signals another engine confirmed (one request per pair, refreshed every 5 minutes). */
export function useSignalEngineLayer(symbol: string | undefined, scope: "PRO" | "PERSONAL"): SignalEngineLayer {
  const [engines, setEngines] = useState<SignalEngineMeta[]>(enginesCache ?? []);
  const { isOn, set, raw } = useEngineToggles(scope);
  const [confirmedOnly, setConfirmedOnly] = useConfirmedOnly(scope);
  const [packs, setPacks] = useState<Record<string, EngineSignalsResponse>>({});
  const [windowH, setWindowH] = useState<number | null>(null);

  useEffect(() => {
    let alive = true;
    void loadEngines().then((e) => alive && setEngines(e));
    return () => {
      alive = false;
    };
  }, []);

  const anyOn = engines.some((e) => isOn(e.id));

  useEffect(() => {
    if (!symbol || !anyOn) {
      setPacks({});
      return;
    }
    let alive = true;
    const load = async () => {
      try {
        const res = await chartDeepApi.getAllEngineSignals(symbol);
        if (!alive) return;
        const next: Record<string, EngineSignalsResponse> = {};
        for (const p of res.engines ?? []) next[p.engine] = p;
        setPacks(next);
        setWindowH(res.consensus_window_h ?? null);
      } catch {
        /* keep the last good set; the chart works without it */
      }
    };
    void load();
    const t = window.setInterval(() => void load(), 300_000);
    return () => {
      alive = false;
      window.clearInterval(t);
    };
  }, [symbol, anyOn]);

  const keep = (sigs: EngineSignalsResponse["signals"]) =>
    confirmedOnly && windowH !== null ? sigs.filter((s) => (s.confirmed_by?.length ?? 0) > 0) : sigs;

  const version = `${raw}|${confirmedOnly ? 1 : 0}|${Object.values(packs)
    .map((p) => `${p.engine}:${p.symbol}:${p.signals.length}:${p.stats?.count ?? 0}`)
    .join(",")}`;

  const hoverRecords = useMemo(() => {
    const out: ImmutableSignalRecord[] = [];
    for (const e of engines) {
      const p = packs[e.id];
      if (isOn(e.id) && p?.supported) out.push(...engineHoverRecords(e, keep(p.signals), p.symbol));
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engines, version]);

  return {
    engines,
    isOn,
    toggle: (id) => set(id, !isOn(id)),
    confirmedOnly,
    setConfirmedOnly,
    consensusWindowH: windowH,
    packs,
    items: (sym) => {
      const out: SignalItem[] = [];
      for (const e of engines) {
        const p = packs[e.id];
        if (isOn(e.id) && p?.supported && p.symbol === sym) out.push(...engineSignalItems(e, keep(p.signals)));
      }
      return out;
    },
    hoverRecords,
    version,
  };
}
