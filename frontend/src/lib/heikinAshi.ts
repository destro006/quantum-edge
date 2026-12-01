/**
 * Heikin Ashi candles (display only — orders, stops and signals always use real prices).
 *   HA close = (open + high + low + close) / 4
 *   HA open  = (previous HA open + previous HA close) / 2   (first bar: (open + close) / 2)
 *   HA high  = max(high, HA open, HA close),  HA low = min(low, HA open, HA close)
 */
export interface OhlcBar {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
}

export function heikinAshiBar(raw: OhlcBar, prevHa: OhlcBar | null): OhlcBar {
  const close = (raw.open + raw.high + raw.low + raw.close) / 4;
  const open = prevHa ? (prevHa.open + prevHa.close) / 2 : (raw.open + raw.close) / 2;
  return {
    time: raw.time,
    open,
    high: Math.max(raw.high, open, close),
    low: Math.min(raw.low, open, close),
    close,
  };
}

export function toHeikinAshi(bars: OhlcBar[]): OhlcBar[] {
  const out: OhlcBar[] = [];
  let prev: OhlcBar | null = null;
  for (const b of bars) {
    prev = heikinAshiBar(b, prev);
    out.push(prev);
  }
  return out;
}
