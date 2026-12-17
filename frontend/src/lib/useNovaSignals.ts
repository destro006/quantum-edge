"use client";

import { useEffect, useMemo, useState } from "react";
import type { ChartHistoryRangeKey, ImmutableSignalRecord } from "@/lib/chartDeepApi";
import { novaApi, type NovaSignalsResponse } from "@/lib/novaApi";
import { novaHoverRecords, novaSignalItems, type SignalItem } from "@/lib/signalMarkers";

/**
 * Isolated hook for NOVA (`NOVA_OMEGA_V1`): fetches the dedicated specialist council for the
 * exact `(symbol, timeframe, rangeKey)` selected on the chart when `enabled` is true.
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
  }, [symbol, timeframe, rangeKey, enabled]);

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
