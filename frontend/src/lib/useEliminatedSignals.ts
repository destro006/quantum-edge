"use client";

import { useEffect, useState } from "react";
import { chartDeepApi, type ChartHistoryRangeKey, type EliminatedSignalsResponse } from "@/lib/chartDeepApi";

/** Guard-blocked NFI candidates for the chart window; refreshed every 2 minutes. */
export function useEliminatedSignals(
  symbol: string | undefined,
  timeframe: string | undefined,
  range: ChartHistoryRangeKey,
  enabled: boolean,
): EliminatedSignalsResponse | null {
  const [pack, setPack] = useState<EliminatedSignalsResponse | null>(null);
  useEffect(() => {
    if (!enabled || !symbol || !timeframe) {
      setPack(null);
      return;
    }
    let alive = true;
    const load = async () => {
      try {
        const res = await chartDeepApi.getEliminatedSignals(symbol, timeframe, range);
        if (alive) setPack(res);
      } catch {
        /* keep the last good set; the chart works without it */
      }
    };
    void load();
    const id = window.setInterval(() => void load(), 120_000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [symbol, timeframe, range, enabled]);
  return pack;
}
