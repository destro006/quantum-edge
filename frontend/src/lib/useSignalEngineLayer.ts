"use client";

import { useEffect, useMemo, useState } from "react";
import { chartDeepApi, type EngineSignalsResponse, type ImmutableSignalRecord, type SignalEngineMeta } from "@/lib/chartDeepApi";
import { useEngineToggles } from "@/lib/chartStylePrefs";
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
  packs: Record<string, EngineSignalsResponse>;
  /** Badges for every switched-on engine that supports `symbol` */
  items: (symbol: string) => SignalItem[];
  hoverRecords: ImmutableSignalRecord[];
  /** Changes whenever what the chart should draw changes (for effect deps) */
  version: string;
}

/** The validated extra engines on a chart: their list, per-engine switches and each engine's signals. */
export function useSignalEngineLayer(symbol: string | undefined, scope: "PRO" | "PERSONAL"): SignalEngineLayer {
  const [engines, setEngines] = useState<SignalEngineMeta[]>(enginesCache ?? []);
  const { isOn, set, raw } = useEngineToggles(scope);
  const [packs, setPacks] = useState<Record<string, EngineSignalsResponse>>({});

  useEffect(() => {
    let alive = true;
    void loadEngines().then((e) => alive && setEngines(e));
    return () => {
      alive = false;
    };
  }, []);

  const onIds = engines.filter((e) => isOn(e.id)).map((e) => e.id);
  const onKey = onIds.join(",");

  useEffect(() => {
    if (!symbol || !onKey) {
      setPacks({});
      return;
    }
    let alive = true;
    const ids = onKey.split(",");
    const load = async () => {
      const res = await Promise.all(ids.map((id) => chartDeepApi.getEngineSignals(symbol, id).catch(() => null)));
      if (!alive) return;
      const next: Record<string, EngineSignalsResponse> = {};
      res.forEach((r, i) => {
        if (r) next[ids[i]] = r;
      });
      setPacks(next);
    };
    void load();
    const t = window.setInterval(() => void load(), 300_000);
    return () => {
      alive = false;
      window.clearInterval(t);
    };
  }, [symbol, onKey]);

  const version = `${raw}|${Object.values(packs)
    .map((p) => `${p.engine}:${p.symbol}:${p.signals.length}:${p.stats?.count ?? 0}`)
    .join(",")}`;

  const hoverRecords = useMemo(() => {
    const out: ImmutableSignalRecord[] = [];
    for (const e of engines) {
      const p = packs[e.id];
      if (isOn(e.id) && p?.supported) out.push(...engineHoverRecords(e, p.signals, p.symbol));
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engines, version]);

  return {
    engines,
    isOn,
    toggle: (id) => set(id, !isOn(id)),
    packs,
    items: (sym) => {
      const out: SignalItem[] = [];
      for (const e of engines) {
        const p = packs[e.id];
        if (isOn(e.id) && p?.supported && p.symbol === sym) out.push(...engineSignalItems(e, p.signals));
      }
      return out;
    },
    hoverRecords,
    version,
  };
}
