import type { SeriesMarker, Time } from "lightweight-charts";
import type { ImmutableSignalRecord } from "@/lib/chartDeepApi";

/**
 * Historical BUY / SELL signals as native chart markers: every signal is drawn (no collision culling),
 * glued to its bar while zooming/scrolling. BUY = green arrow under the bar, SELL = red arrow over it.
 */
export function buildSignalMarkers(signals: ImmutableSignalRecord[]): SeriesMarker<Time>[] {
  const out: SeriesMarker<Time>[] = [];
  for (const s of signals) {
    const isBuy = s.direction === "BUY";
    let suffix = " ⏳";
    let color = isBuy ? "#00C896" : "#F2495C";
    if (s.outcome === "TP_HIT") {
      suffix = s.realized_r > 0 ? ` ✅ +${s.realized_r.toFixed(1)}R` : " ✅";
    } else if (s.outcome === "SL_HIT") {
      suffix = " ❌";
      color = isBuy ? "#0E8F6E" : "#B8394A";
    }
    if (s.synthetic) color = "#64748B";
    out.push({
      time: s.bar_ts as unknown as Time,
      position: isBuy ? "belowBar" : "aboveBar",
      color,
      shape: isBuy ? "arrowUp" : "arrowDown",
      text: `${s.direction}${suffix}`,
      size: 1.4,
    });
  }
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
