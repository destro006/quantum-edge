"use client";

import { useEffect, useState } from "react";
import { chartDeepApi, type SupertrendSignalsResponse } from "@/lib/chartDeepApi";

/** Supertrend 4h signals for the chart; refreshed every 5 minutes (signals only change when a 4h bar closes). */
export function useSupertrendSignals(symbol: string | undefined, enabled: boolean): SupertrendSignalsResponse | null {
  const [pack, setPack] = useState<SupertrendSignalsResponse | null>(null);

  useEffect(() => {
    if (!enabled || !symbol) {
      setPack(null);
      return;
    }
    let alive = true;
    const load = async () => {
      try {
        const res = await chartDeepApi.getSupertrendSignals(symbol, "3A");
        if (alive) setPack(res);
      } catch {
        /* keep the last good set; the chart works without it */
      }
    };
    void load();
    const id = window.setInterval(() => void load(), 300_000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [symbol, enabled]);

  return pack;
}
