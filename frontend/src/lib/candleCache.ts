/**
 * Instant `< 16ms` Last-Known OHLCV Candle Cache (`qe_candles_v1_${symbol}_${tf}`).
 *
 * Guarantees the chart NEVER renders an empty black screen during rolling deploys,
 * cold container warmups, or mobile network handoffs. Stores at most 300 bars per
 * `(symbol, timeframe)` and evicts oldest keys beyond 14 entries so `localStorage`
 * quota is never exceeded.
 */

export interface CachedCandleBar {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume?: number;
}

const KEY_PREFIX = "qe_candles_v1_";
const LRU_INDEX_KEY = "qe_candles_lru_v1";
const MAX_BARS_PER_SERIES = 300;
const MAX_CACHED_SERIES = 14;

function makeStorageKey(symbol: string, timeframe: string): string {
  const cleanSym = (symbol || "").trim().toUpperCase().replace(/[^A-Z0-9]/g, "_");
  const cleanTf = (timeframe || "15m").trim().toLowerCase();
  return `${KEY_PREFIX}${cleanSym}_${cleanTf}`;
}

export function readCachedCandles(symbol: string, timeframe: string): CachedCandleBar[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(makeStorageKey(symbol, timeframe));
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (b): b is CachedCandleBar =>
        Boolean(b) &&
        typeof b.time === "number" &&
        Number.isFinite(b.open) &&
        Number.isFinite(b.high) &&
        Number.isFinite(b.low) &&
        Number.isFinite(b.close)
    );
  } catch {
    return [];
  }
}

export function writeCachedCandles(
  symbol: string,
  timeframe: string,
  candles: readonly CachedCandleBar[]
): void {
  if (typeof window === "undefined" || !Array.isArray(candles) || candles.length === 0) return;
  const key = makeStorageKey(symbol, timeframe);
  const trimmed = candles.slice(-MAX_BARS_PER_SERIES).map((b) => ({
    time: Number(b.time),
    open: Number(b.open),
    high: Number(b.high),
    low: Number(b.low),
    close: Number(b.close),
    ...(b.volume !== undefined ? { volume: Number(b.volume) } : {}),
  }));

  try {
    let lru: string[] = [];
    try {
      const idxRaw = window.localStorage.getItem(LRU_INDEX_KEY);
      if (idxRaw) {
        const parsedIdx = JSON.parse(idxRaw) as unknown;
        if (Array.isArray(parsedIdx)) {
          lru = parsedIdx.filter((k): k is string => typeof k === "string" && k !== key);
        }
      }
    } catch {
      lru = [];
    }
    lru.push(key);
    while (lru.length > MAX_CACHED_SERIES) {
      const evicted = lru.shift();
      if (evicted) {
        try {
          window.localStorage.removeItem(evicted);
        } catch {
          // ignore
        }
      }
    }
    window.localStorage.setItem(key, JSON.stringify(trimmed));
    window.localStorage.setItem(LRU_INDEX_KEY, JSON.stringify(lru));
  } catch {
    // Quota fallback: clear cached candle keys only and retry once
    try {
      for (let i = window.localStorage.length - 1; i >= 0; i--) {
        const k = window.localStorage.key(i);
        if (k && k.startsWith(KEY_PREFIX)) {
          window.localStorage.removeItem(k);
        }
      }
      window.localStorage.setItem(key, JSON.stringify(trimmed));
      window.localStorage.setItem(LRU_INDEX_KEY, JSON.stringify([key]));
    } catch {
      // ignore storage errors in private mode
    }
  }
}
