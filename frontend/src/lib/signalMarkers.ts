import type { SeriesMarker, Time } from "lightweight-charts";
import type { SignalBadge } from "@/components/SignalBadgePrimitive";
import type { ImmutableSignalRecord } from "@/lib/chartDeepApi";

/**
 * BUY / SELL marker colours. They are deliberately NOT the candle colours (green #00C896 / red #F2495C):
 * an arrow in the same colour as the candle under it disappeared into the bar. Cyan / magenta stay
 * readable on the dark chart and on top of both green and red candles.
 */
export const SIGNAL_BUY_COLOR = "#22E1FF";
export const SIGNAL_SELL_COLOR = "#FF4FD8";
export const SIGNAL_SYNTH_COLOR = "#64748B";
export const SIGNAL_MARKER_SIZE = 2;

export function signalMarkerColor(direction: string, synthetic = false): string {
  if (synthetic) return SIGNAL_SYNTH_COLOR;
  return direction === "BUY" ? SIGNAL_BUY_COLOR : SIGNAL_SELL_COLOR;
}

/** One BUY / SELL arrow: the colour always says the direction, the text says the outcome. */
export function signalMarker(
  time: number,
  direction: string,
  outcomeText: string,
  synthetic = false,
): SeriesMarker<Time> {
  const isBuy = direction === "BUY";
  return {
    time: time as unknown as Time,
    position: isBuy ? "belowBar" : "aboveBar",
    color: signalMarkerColor(direction, synthetic),
    shape: isBuy ? "arrowUp" : "arrowDown",
    text: `${isBuy ? "▲ BUY" : "▼ SELL"}${outcomeText}`,
    size: SIGNAL_MARKER_SIZE,
  };
}

/**
 * Historical BUY / SELL signals as native chart markers: every signal is drawn (no collision culling),
 * glued to its bar while zooming/scrolling. BUY = cyan arrow under the bar, SELL = magenta arrow over it.
 */
export function buildSignalMarkers(signals: ImmutableSignalRecord[]): SeriesMarker<Time>[] {
  return signals.map((s) => {
    let suffix = " ⏳";
    if (s.outcome === "TP_HIT") suffix = s.realized_r > 0 ? ` ✅ +${s.realized_r.toFixed(1)}R` : " ✅";
    else if (s.outcome === "SL_HIT") suffix = " ❌";
    return signalMarker(s.bar_ts, s.direction, `${suffix}${s.synthetic ? " 🧪" : ""}`, Boolean(s.synthetic));
  });
}

/** One BUY / SELL signal as both layers: the native arrow and a filled badge carrying the text. */
export interface SignalItem {
  time: number;
  direction: string;
  outcomeText: string;
  synthetic?: boolean;
}

export function immutableSignalItems(signals: ImmutableSignalRecord[]): SignalItem[] {
  return signals.map((s) => {
    let suffix = " ⏳";
    if (s.outcome === "TP_HIT") suffix = s.realized_r > 0 ? ` ✅ +${s.realized_r.toFixed(1)}R` : " ✅";
    else if (s.outcome === "SL_HIT") suffix = " ❌";
    return { time: s.bar_ts, direction: s.direction, outcomeText: `${suffix}${s.synthetic ? " 🧪" : ""}`, synthetic: Boolean(s.synthetic) };
  });
}

/**
 * Arrows go to the native marker layer (glued to the bar); the "▲ BUY ✅" text goes into a solid badge under
 * the bar's low / over its high. A signal whose bar is not on the chart keeps its text on the arrow instead.
 */
export function buildSignalLayers(
  items: SignalItem[],
  bars: Map<number, { high: number; low: number }>,
): { markers: SeriesMarker<Time>[]; badges: SignalBadge[] } {
  const markers: SeriesMarker<Time>[] = [];
  const badges: SignalBadge[] = [];
  for (const it of items) {
    const bar = bars.get(it.time);
    const m = signalMarker(it.time, it.direction, it.outcomeText, it.synthetic);
    if (bar) {
      const isBuy = it.direction === "BUY";
      badges.push({
        time: it.time,
        price: isBuy ? bar.low : bar.high,
        direction: isBuy ? "BUY" : "SELL",
        text: String(m.text ?? ""),
        fill: signalMarkerColor(it.direction, it.synthetic),
      });
      m.text = "";
    }
    markers.push(m);
  }
  return { markers, badges };
}

export function barExtremes(candles: { time: number; high: number; low: number }[]): Map<number, { high: number; low: number }> {
  const out = new Map<number, { high: number; low: number }>();
  for (const c of candles) out.set(Number(c.time), { high: c.high, low: c.low });
  return out;
}

export function sortMarkers(markers: SeriesMarker<Time>[]): SeriesMarker<Time>[] {
  return [...markers].sort((a, b) => Number(a.time) - Number(b.time));
}

const TF_SECONDS: Record<string, number> = {
  "1m": 60, "5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400,
};

/** Signal at (or within one bar of) the hovered time, so the tooltip opens even when the cursor is a bar off. */
export function findSignalNear(
  signals: ImmutableSignalRecord[],
  time: number,
  timeframe: string,
): ImmutableSignalRecord | null {
  const tol = TF_SECONDS[timeframe] ?? 900;
  let best: ImmutableSignalRecord | null = null;
  let bestD = Number.POSITIVE_INFINITY;
  for (const s of signals) {
    const d = Math.abs(s.bar_ts - time);
    if (d <= tol && d < bestD) {
      best = s;
      bestD = d;
    }
  }
  return best;
}

/** Plain-language "why BUY / why SELL" lines built from the engine's own reason label. */
export function explainSignalTr(s: ImmutableSignalRecord): { title: string; reasons: string[] } {
  const isBuy = s.direction === "BUY";
  const raw = (s.combo_label_tr || "").replace(/^[^A-Za-zÇĞİÖŞÜçğıöşü0-9]+/, "");
  const parts = raw.split("·").map((p) => p.trim()).filter(Boolean);
  const head = parts.shift() ?? "";
  const reasons = parts.flatMap((p) => p.split("+").map((x) => x.trim()).filter(Boolean));
  return {
    title: `${isBuy ? "Neden BUY" : "Neden SELL"}: ${head || (isBuy ? "yükseliş kurulumu" : "düşüş kurulumu")}`,
    reasons,
  };
}
