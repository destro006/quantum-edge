/**
 * Causal chart overlays computed over the exact candles drawn on the chart (zero lookahead: the value at bar i reads
 * bars <= i only), so the EMA ribbon and VWAP span the whole loaded history instead of only the short analysis tail.
 */
export interface IndicatorBar {
  time: number;
  high: number;
  low: number;
  close: number;
  volume?: number;
}

export interface LinePoint {
  time: number;
  value: number;
}

/** Exponential moving average seeded with the first close (the line starts at the first visible candle). */
export function emaSeries(bars: IndicatorBar[], period: number): LinePoint[] {
  const out: LinePoint[] = [];
  if (!bars.length || period <= 0) return out;
  const k = 2 / (period + 1);
  let ema = bars[0].close;
  for (const b of bars) {
    if (!Number.isFinite(b.close)) continue;
    ema = b.close * k + ema * (1 - k);
    out.push({ time: b.time, value: ema });
  }
  return out;
}

/** Session VWAP reset at each UTC day; HLC3 x volume, equal-weight HLC3 when the feed carries no volume (spot FX / gold). */
export function sessionVwapSeries(bars: IndicatorBar[]): LinePoint[] {
  const out: LinePoint[] = [];
  const hasVolume = bars.some((b) => (b.volume ?? 0) > 0);
  let day = Number.NaN;
  let pv = 0;
  let vol = 0;
  for (const b of bars) {
    const d = Math.floor(b.time / 86400);
    if (d !== day) {
      day = d;
      pv = 0;
      vol = 0;
    }
    const tp = (b.high + b.low + b.close) / 3;
    if (!Number.isFinite(tp)) continue;
    const w = hasVolume ? Math.max(b.volume ?? 0, 0) : 1;
    pv += tp * w;
    vol += w;
    out.push({ time: b.time, value: vol > 0 ? pv / vol : tp });
  }
  return out;
}
