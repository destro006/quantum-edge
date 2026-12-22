"use client";

import { useEffect, useMemo, useState } from "react";
import { apexApi, type ApexSignalsResponse } from "@/lib/apexApi";
import {
  chartDeepApi,
  type BlendPack,
  type ChartHistoryRangeKey,
  type EngineSignalsResponse,
  type ImmutableSignalRecord,
  type SignalEngineMeta,
} from "@/lib/chartDeepApi";
import { APEX_ID, BLEND_ID, useConfirmedOnly, useEngineToggles } from "@/lib/chartStylePrefs";
import {
  apexHoverRecords,
  apexSignalItems,
  blendHoverRecords,
  blendSignalItems,
  engineHoverRecords,
  engineSignalItems,
  type SignalItem,
} from "@/lib/signalMarkers";

const enginesCache = new Map<string, SignalEngineMeta[]>();
const enginesInflight = new Map<string, Promise<SignalEngineMeta[]>>();

/** The engine set of a pair's market (crypto, or gold's own research), cached per pair. */
function loadEngines(symbol: string): Promise<SignalEngineMeta[]> {
  const hit = enginesCache.get(symbol);
  if (hit) return Promise.resolve(hit);
  let p = enginesInflight.get(symbol);
  if (!p) {
    p = chartDeepApi
      .getSignalEngines(symbol)
      .then((r) => {
        const list = r.engines ?? [];
        enginesCache.set(symbol, list);
        return list;
      })
      .catch(() => [] as SignalEngineMeta[])
      .finally(() => enginesInflight.delete(symbol));
    enginesInflight.set(symbol, p);
  }
  return p;
}

export interface SignalEngineLayer {
  engines: SignalEngineMeta[];
  isOn: (id: string) => boolean;
  toggle: (id: string) => void;
  confirmedOnly: boolean;
  setConfirmedOnly: (v: boolean) => void;
  consensusWindowH: number | null;
  packs: Record<string, EngineSignalsResponse>;
  /** The blended system on this pair (weighted vote of every engine, one position at a time) */
  blend: BlendPack | null;
  blendOn: boolean;
  toggleBlend: () => void;
  /** Isolated APEX (`APEX_TRUTH_V2`) closed-bar dual-book 3-archetype engine on this pair */
  apex: ApexSignalsResponse | null;
  apexRangeKey: ChartHistoryRangeKey;
  apexOn: boolean;
  toggleApex: () => void;
  /** Badges for every switched-on engine that supports `symbol` (only confirmed ones in confirmed-only mode) */
  items: (symbol: string) => SignalItem[];
  hoverRecords: ImmutableSignalRecord[];
  /** Changes whenever what the chart should draw changes (for effect deps) */
  version: string;
}

/** The validated extra engines on a chart: only fetches network resources when `masterEnabled` is true. */
export function useSignalEngineLayer(
  symbol: string | undefined,
  scope: "PRO" | "PERSONAL",
  rangeKey: ChartHistoryRangeKey = "3A",
  chartTf?: string,
  masterEnabled: boolean = true,
): SignalEngineLayer {
  const [engines, setEngines] = useState<SignalEngineMeta[]>((symbol && enginesCache.get(symbol)) || []);
  const { isOn, set, raw } = useEngineToggles(scope);
  const [confirmedOnly, setConfirmedOnly] = useConfirmedOnly(scope);
  const [packs, setPacks] = useState<Record<string, EngineSignalsResponse>>({});
  const [windowH, setWindowH] = useState<number | null>(null);
  const [blend, setBlend] = useState<BlendPack | null>(null);
  const [apex, setApex] = useState<ApexSignalsResponse | null>(null);
  const blendOn = isOn(BLEND_ID);
  const apexOn = isOn(APEX_ID);

  useEffect(() => {
    if (!symbol || !masterEnabled) return;
    let alive = true;
    void loadEngines(symbol).then((e) => alive && setEngines(e));
    return () => {
      alive = false;
    };
  }, [symbol, masterEnabled]);

  const anyLegacyOn = masterEnabled && (blendOn || engines.some((e) => isOn(e.id)));

  useEffect(() => {
    if (!symbol || !anyLegacyOn) {
      setPacks({});
      setBlend(null);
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
        setBlend(res.blend ?? null);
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
  }, [symbol, anyLegacyOn]);

  useEffect(() => {
    if (!symbol || !masterEnabled || !apexOn) {
      setApex(null);
      return;
    }
    let alive = true;
    const loadApex = async () => {
      try {
        const res = await apexApi.getSignals(symbol, rangeKey, chartTf);
        if (!alive) return;
        setApex(res);
      } catch {
        /* isolated failure: legacy chart engines continue unaffected */
      }
    };
    void loadApex();
    const t = window.setInterval(() => void loadApex(), 180_000);
    return () => {
      alive = false;
      window.clearInterval(t);
    };
  }, [symbol, masterEnabled, apexOn, rangeKey, chartTf]);

  const keep = (sigs: EngineSignalsResponse["signals"]) =>
    confirmedOnly && windowH !== null ? sigs.filter((s) => (s.confirmed_by?.length ?? 0) > 0) : sigs;

  const version = `${masterEnabled ? 1 : 0}|${raw}|${rangeKey}|${chartTf ?? ""}|${confirmedOnly ? 1 : 0}|a${apex?.enabled ? 1 : 0}:${apex?.supported ? 1 : 0}:${apex?.signals?.length ?? -1}:${apex?.last_signal?.entry_ts ?? 0}|b${blend?.signals?.length ?? -1}:${blend?.stats?.count ?? 0}|${Object.values(packs)
    .map((p) => `${p.engine}:${p.symbol}:${p.signals.length}:${p.stats?.count ?? 0}`)
    .join(",")}`;

  const hoverRecords = useMemo(() => {
    if (!masterEnabled) return [];
    const out: ImmutableSignalRecord[] = [];
    if (apexOn && apex?.enabled && apex.supported && apex.signals?.length && symbol) {
      out.push(...apexHoverRecords(apex.signals, symbol));
    }
    for (const e of engines) {
      const p = packs[e.id];
      if (isOn(e.id) && p?.supported) out.push(...engineHoverRecords(e, keep(p.signals), p.symbol));
    }
    if (blendOn && blend?.enabled && blend.signals && symbol) {
      const names = Object.fromEntries(engines.map((e) => [e.id, `${e.label} ${e.timeframe}`]));
      names.ST4H = "Supertrend 4s";
      out.push(...blendHoverRecords(blend.signals, names, symbol, blend.threshold ?? 0));
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engines, version, masterEnabled]);

  return {
    engines,
    isOn,
    toggle: (id) => set(id, !isOn(id)),
    confirmedOnly,
    setConfirmedOnly,
    consensusWindowH: windowH,
    packs,
    blend,
    blendOn,
    toggleBlend: () => set(BLEND_ID, !blendOn),
    apex,
    apexRangeKey: rangeKey,
    apexOn,
    toggleApex: () => set(APEX_ID, !apexOn),
    items: (sym) => {
      if (!masterEnabled) return [];
      const out: SignalItem[] = [];
      if (apexOn && apex?.enabled && apex.supported && apex.signals && symbol === sym) {
        out.push(...apexSignalItems(apex.signals));
      }
      if (blendOn && blend?.enabled && blend.signals && symbol === sym) out.push(...blendSignalItems(blend.signals));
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
