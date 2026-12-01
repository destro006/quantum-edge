/**
 * What the Personal workspace showed last on this device (pair, candle timeframe, history range), so it opens
 * the same way next time. First start: XAUUSD on daily candles. Choices made in Pro / Test do not change it.
 */
export interface PersonalLastView {
  symbol: string;
  timeframe: string;
  range: "1G" | "1H" | "1A" | "3A";
}

export const PERSONAL_DEFAULT_VIEW: PersonalLastView = { symbol: "XAUUSD", timeframe: "1d", range: "1H" };

const KEY = "qe:personal:last-view";
const TIMEFRAMES = ["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"];
const RANGES = ["1G", "1H", "1A", "3A"];

export function readPersonalLastView(): PersonalLastView {
  if (typeof window === "undefined") return { ...PERSONAL_DEFAULT_VIEW };
  try {
    const raw = window.localStorage.getItem(KEY);
    if (!raw) return { ...PERSONAL_DEFAULT_VIEW };
    const v = JSON.parse(raw) as Partial<PersonalLastView>;
    return {
      symbol: typeof v.symbol === "string" && v.symbol.trim() ? v.symbol.trim().toUpperCase() : PERSONAL_DEFAULT_VIEW.symbol,
      timeframe: typeof v.timeframe === "string" && TIMEFRAMES.includes(v.timeframe) ? v.timeframe : PERSONAL_DEFAULT_VIEW.timeframe,
      range: typeof v.range === "string" && RANGES.includes(v.range) ? (v.range as PersonalLastView["range"]) : PERSONAL_DEFAULT_VIEW.range,
    };
  } catch {
    return { ...PERSONAL_DEFAULT_VIEW };
  }
}

export function savePersonalLastView(patch: Partial<PersonalLastView>): void {
  if (typeof window === "undefined") return;
  try {
    const next = { ...readPersonalLastView(), ...patch };
    window.localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    /* storage unavailable: the defaults are used next time */
  }
}
