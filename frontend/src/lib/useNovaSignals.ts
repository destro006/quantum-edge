"use client";

import { useEffect, useMemo, useState } from "react";
import type { ChartHistoryRangeKey, ImmutableSignalRecord } from "@/lib/chartDeepApi";
import {
  NOVA_BRAIN_GENERATION_EVENT,
  NOVA_CONFIG_UPDATED_EVENT,
  novaApi,
  type NovaSignalsResponse,
} from "@/lib/novaApi";
import { novaHoverRecords, novaSignalItems, type SignalItem } from "@/lib/signalMarkers";

const ALL_CHART_TFS = ["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"] as const;

interface CachedNovaEntry {
  ts: number;
  pack: NovaSignalsResponse;
}

const _novaPackCache = new Map<string, CachedNovaEntry>();
const _novaInflight = new Map<string, Promise<NovaSignalsResponse>>();
const _bundleWarmTs = new Map<string, number>();
const _bundleInflight = new Map<string, Promise<void>>();
const MAX_NOVA_CLIENT_CACHE = 160;
const CLIENT_FRESH_MS = 25_000;
const BUNDLE_FRESH_MS = 45_000;

export function resolveClientEffectiveNovaTf(tf: string): string {
  const clean = (tf || "15m").trim().toLowerCase();
  if (clean === "3m") return "5m";
  if (clean === "2h" || clean === "1d" || clean === "1w") return "4h";
  if (["1m", "5m", "10m", "15m", "30m", "1h", "4h"].includes(clean)) return clean;
  return "15m";
}

function makeCacheKey(symbol: string, timeframe: string, rangeKey: ChartHistoryRangeKey): string {
  return `${symbol}|${timeframe}|${rangeKey}`;
}

function writeCacheEntry(symbol: string, timeframe: string, rangeKey: ChartHistoryRangeKey, pack: NovaSignalsResponse): void {
  const key = makeCacheKey(symbol, timeframe, rangeKey);
  const prev = _novaPackCache.get(key);
  if (prev) {
    const genChanged =
      Boolean(pack.brain_generation) &&
      Boolean(prev.pack.brain_generation) &&
      pack.brain_generation !== prev.pack.brain_generation;
    const slotChanged =
      prev.pack.council_title_tr !== pack.council_title_tr ||
      prev.pack.calibration_cutoff_ts !== pack.calibration_cutoff_ts ||
      Boolean(prev.pack.shield_active) !== Boolean(pack.shield_active);
    if (genChanged || slotChanged) {
      _bundleWarmTs.delete(`${symbol}|${rangeKey}`);
      if (genChanged) {
        for (const [ck, cv] of Array.from(_novaPackCache.entries())) {
          if (cv.pack.brain_generation && cv.pack.brain_generation !== pack.brain_generation) {
            _novaPackCache.delete(ck);
          }
        }
      }
    }
    _novaPackCache.delete(key);
  } else if (_novaPackCache.size >= MAX_NOVA_CLIENT_CACHE) {
    const oldest = _novaPackCache.keys().next().value;
    if (oldest !== undefined) _novaPackCache.delete(oldest);
  }
  _novaPackCache.set(key, { ts: Date.now(), pack });
}

function readMatchingCachedPack(
  symbol: string | undefined,
  timeframe: string,
  rangeKey: ChartHistoryRangeKey,
): NovaSignalsResponse | null {
  if (!symbol) return null;
  const direct = _novaPackCache.get(makeCacheKey(symbol, timeframe, rangeKey));
  if (direct) return direct.pack;
  const effTf = resolveClientEffectiveNovaTf(timeframe);
  if (effTf !== timeframe) {
    const effHit = _novaPackCache.get(makeCacheKey(symbol, effTf, rangeKey));
    if (effHit) {
      return {
        ...effHit.pack,
        requested_timeframe: timeframe,
        is_projected: true,
      };
    }
  }
  return null;
}

function fetchSingleCached(
  symbol: string,
  timeframe: string,
  rangeKey: ChartHistoryRangeKey,
  onUpdate?: (pack: NovaSignalsResponse) => void,
): Promise<NovaSignalsResponse> {
  const key = makeCacheKey(symbol, timeframe, rangeKey);
  let p = _novaInflight.get(key);
  if (!p) {
    p = novaApi
      .getSignals(symbol, timeframe, rangeKey)
      .then((res) => {
        writeCacheEntry(symbol, timeframe, rangeKey, res);
        onUpdate?.(res);
        return res;
      })
      .finally(() => {
        _novaInflight.delete(key);
      });
    _novaInflight.set(key, p);
  } else if (onUpdate) {
    void p.then(onUpdate).catch(() => {});
  }
  return p;
}

function warmAllTimeframesInBackground(
  symbol: string,
  rangeKey: ChartHistoryRangeKey,
  onAnyReady?: () => void,
): void {
  const bKey = `${symbol}|${rangeKey}`;
  const lastTs = _bundleWarmTs.get(bKey) ?? 0;
  if (Date.now() - lastTs < BUNDLE_FRESH_MS || _bundleInflight.has(bKey)) return;

  const task = novaApi
    .getSignalsBundle(symbol, rangeKey)
    .then((bundle) => {
      if (!bundle?.packs) return;
      _bundleWarmTs.set(bKey, Date.now());
      for (const [tfKey, pk] of Object.entries(bundle.packs)) {
        if (pk && pk.symbol === symbol) {
          writeCacheEntry(symbol, tfKey, rangeKey, pk);
        }
      }
      onAnyReady?.();
    })
    .catch(async () => {
      // Graceful fallback if talking to an older server without `/signals/bundle`
      _bundleWarmTs.set(bKey, Date.now());
      for (const tfKey of ALL_CHART_TFS) {
        if (!_novaPackCache.has(makeCacheKey(symbol, tfKey, rangeKey))) {
          try {
            await fetchSingleCached(symbol, tfKey, rangeKey);
            onAnyReady?.();
          } catch {
            /* ignore transient background error */
          }
        }
      }
    })
    .finally(() => {
      _bundleInflight.delete(bKey);
    });

  _bundleInflight.set(bKey, task);
}

/**
 * Instant-switch (`0ms` memory-cached + background all-timeframe pre-warmed) hook for NOVA V5 (`NOVA_CORTEX_V5`).
 * Clicking between `1dk`, `5dk`, `10dk`, `15dk`, `30dk`, `1sa`, `4sa`, and `1gün` resolves synchronously from
 * `_novaPackCache` without showing stale previous-timeframe badges or waiting on cold round-trips.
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
  const [cacheTick, setCacheTick] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [rev, setRev] = useState<number>(0);

  useEffect(() => {
    const onInvalidate = () => {
      _novaPackCache.clear();
      _bundleWarmTs.clear();
      setRev((v) => v + 1);
    };
    window.addEventListener(NOVA_CONFIG_UPDATED_EVENT, onInvalidate);
    window.addEventListener(NOVA_BRAIN_GENERATION_EVENT, onInvalidate);
    return () => {
      window.removeEventListener(NOVA_CONFIG_UPDATED_EVENT, onInvalidate);
      window.removeEventListener(NOVA_BRAIN_GENERATION_EVENT, onInvalidate);
    };
  }, []);


  useEffect(() => {
    if (!symbol || !enabled) {
      setLoading(false);
      return;
    }
    let alive = true;
    const key = makeCacheKey(symbol, timeframe, rangeKey);
    const hit = _novaPackCache.get(key);
    const isFresh = Boolean(hit && Date.now() - hit.ts <= CLIENT_FRESH_MS);

    const loadActive = async (showSpinner: boolean) => {
      if (showSpinner) setLoading(true);
      try {
        await fetchSingleCached(symbol, timeframe, rangeKey, () => {
          if (alive) setCacheTick((v) => v + 1);
        });
      } catch {
        /* keep cached pack if transient network hiccup occurs */
      } finally {
        if (alive) setLoading(false);
      }
      if (alive) {
        warmAllTimeframesInBackground(symbol, rangeKey, () => {
          if (alive) setCacheTick((v) => v + 1);
        });
      }
    };

    if (!isFresh) {
      void loadActive(!hit);
    } else {
      setLoading(false);
      warmAllTimeframesInBackground(symbol, rangeKey, () => {
        if (alive) setCacheTick((v) => v + 1);
      });
    }

    const timer = window.setInterval(() => void loadActive(false), 30_000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [symbol, timeframe, rangeKey, enabled, rev]);

  const pack = useMemo(() => {
    if (!enabled || !symbol) return null;
    const found = readMatchingCachedPack(symbol, timeframe, rangeKey);
    if (!found || found.symbol !== symbol) return null;
    const effExpected = resolveClientEffectiveNovaTf(timeframe);
    if (found.requested_timeframe !== timeframe && found.effective_timeframe !== effExpected) {
      return null;
    }
    return found;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, symbol, timeframe, rangeKey, cacheTick, rev]);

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
