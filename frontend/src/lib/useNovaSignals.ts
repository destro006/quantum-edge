"use client";

import { useEffect, useMemo, useState } from "react";
import type { ChartHistoryRangeKey, ImmutableSignalRecord } from "@/lib/chartDeepApi";
import { NOVA_CONFIG_UPDATED_EVENT, novaApi, type NovaSignalsResponse } from "@/lib/novaApi";
import { novaHoverRecords, novaSignalItems, type SignalItem } from "@/lib/signalMarkers";

/**
 * Isolated hook for NOVA V2 (`NOVA_OMEGA_V2`): fetches the dedicated specialist council for the
 * exact `(symbol, timeframe, rangeKey)` selected on the chart when `enabled` is true, and refreshes
 * immediately whenever any V2 filter (`aplus_only`, HTF, CVD, Killzone) is toggled.
 */
export function useNovaSignals(
  symbol: string | undefined,
  timeframe: string,
  rangeKey: ChartHistoryRangeKey,
  enabled: boolean,
): {
  pack: NovaSignalsResponse | null;
  loading: boolean;
  items: SignalItem[];
  hoverRecords: ImmutableSignalRecord[];
} {
  const [pack, setPack] = useState<NovaSignalsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [rev, setRev] = useState<number>(0);

  useEffect(() => {
    const onCfg = () => setRev((v) => v + 1);
    window.addEventListener(NOVA_CONFIG_UPDATED_EVENT, onCfg);
    return () => window.removeEventListener(NOVA_CONFIG_UPDATED_EVENT, onCfg);
  }, []);

  useEffect(() => {
    if (!symbol || !enabled) {
      setPack(null);
      setLoading(false);
      return;
    }
    let alive = true;
    const load = async () => {
      setLoading(true);
      try {
        const res = await novaApi.getSignals(symbol, timeframe, rangeKey);
        if (alive) setPack(res);
      } catch {
        /* keep previous state if transient network hiccup occurs */
      } finally {
        if (alive) setLoading(false);
      }
    };
    void load();
    const timer = window.setInterval(() => void load(), 120_000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [symbol, timeframe, rangeKey, enabled, rev]);

  const items = useMemo(() => {
    if (!enabled || !pack?.enabled || !pack.signals?.length || pack.symbol !== symbol) return [];
    return novaSignalItems(pack.signals);
  }, [enabled, pack, symbol]);

  const hoverRecords = useMemo(() => {
    if (!enabled || !pack?.enabled || !pack.signals?.length || !symbol || pack.symbol !== symbol) return [];
    return novaHoverRecords(pack.signals, symbol);
  }, [enabled, pack, symbol]);

  return { pack, loading, items, hoverRecords };
}
