import type { SeriesMarker, Time } from "lightweight-charts";
import type { SignalBadge } from "@/components/SignalBadgePrimitive";
import type { ApexSignalRecord } from "@/lib/apexApi";
import type { NovaSignalRecord } from "@/lib/novaApi";
import type { BlendSignal, EliminatedSignal, EngineSignal, ImmutableSignalRecord, SignalEngineMeta, SupertrendSignal } from "@/lib/chartDeepApi";

/**
 * BUY / SELL colours: BUY green, SELL red. On the chart they are drawn as callout badges with a white rim
 * (`SignalBadgePrimitive`), which keeps them apart from the green / red candles behind them.
 */
export const SIGNAL_BUY_COLOR = "#1ED68A";
export const SIGNAL_SELL_COLOR = "#FF4D61";
const SIGNAL_BUY_DARK = "#0E9F63";
const SIGNAL_SELL_DARK = "#D42A40";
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
  /** "ST" = Supertrend 4h signal: gold rim, "ST" prefix, drawn one step further from the candle.
   *  "ELIM" = NFI candidate a guard blocked: grey, "Elendi" prefix, drawn furthest out (display only). */
  kind?: "ST" | "ELIM" | "ENG";
  /** "ENG" only: the engine's short badge prefix and rim colour */
  label?: string;
  rim?: string;
}

/** Extra-engine signals (StochRSI, Connors...): the engine's label as prefix, its own rim colour. */
export function engineSignalItems(meta: SignalEngineMeta, signals: EngineSignal[]): SignalItem[] {
  return signals.map((s) => {
    const r = s.net_r;
    const outcome =
      s.outcome === "OPEN" ? " ⏳" : `${s.outcome === "WIN" ? " ✅" : " ❌"} ${r !== null && r >= 0 ? "+" : ""}${(r ?? 0).toFixed(1)}R`;
    const conf = (s.confirmed_by?.length ?? 0) > 0 ? " ✓" : "";
    return { time: s.entry_ts, direction: s.direction, outcomeText: outcome, kind: "ENG" as const, label: `${meta.label}${conf}`, rim: meta.color };
  });
}

export const BLEND_RIM = "#F8FAFC";
export const APEX_RIM = "#38BDF8";

/** APEX (`APEX_TRUTH_V2`) zero-hallucination closed-bar dual-book signals: electric-cyan rim (`◈ APEX`). */
export function apexSignalItems(signals: ApexSignalRecord[]): SignalItem[] {
  return signals.map((s) => {
    const r = s.realized_r;
    const outcome =
      s.outcome === "OPEN"
        ? " ⏳"
        : `${s.outcome === "TP_HIT" ? " ✅" : " ❌"} ${r >= 0 ? "+" : ""}${r.toFixed(1)}R`;
    return {
      time: s.entry_ts,
      direction: s.direction,
      outcomeText: outcome,
      kind: "ENG" as const,
      label: "◈ APEX",
      rim: APEX_RIM,
    };
  });
}

/** APEX signals mapped into `ImmutableSignalRecord` for chart hover/click inspection & 3-pillar Turkish card. */
export function apexHoverRecords(signals: ApexSignalRecord[], symbol: string): ImmutableSignalRecord[] {
  return signals.map((s) => ({
    id: s.id || `apex-${symbol.replace("/", "")}-${s.timeframe}-${s.bar_ts}`,
    symbol: s.symbol || symbol,
    timeframe: s.timeframe,
    mode: "PRO",
    bar_ts: s.entry_ts,
    direction: s.direction,
    entry_price: s.entry_price,
    sl_price: s.sl_price,
    tp1_price: s.tp1_price,
    tp2_price: s.tp2_price,
    score: s.score,
    combo_label_tr: `◈ APEX (${s.timeframe}) · Rejim: ${s.regime_label_tr} · ${s.pillar_a_tr} · ${s.pillar_b_tr} · ${s.pillar_c_tr}`,
    outcome: s.outcome,
    outcome_label_tr: s.outcome_label_tr,
    realized_r: s.realized_r,
    resolved_ts: s.resolved_ts,
    signal_engine: "APEX_TRUTH_V2",
    badge_tr: `◈ APEX (APEX_TRUTH_V2) · TP1 +${s.tp1_r.toFixed(1)}R (%50) · TP2 +${s.tp2_r.toFixed(1)}R · Kötümser SL-Öncelikli`,
  }));
}

/** The blended system's trades: "HARMAN" badge (white rim) + the engine that triggered it. */
export function blendSignalItems(signals: BlendSignal[]): SignalItem[] {
  return signals.map((s) => {
    const r = s.net_r;
    const outcome =
      s.outcome === "OPEN" ? " ⏳" : `${s.outcome === "WIN" ? " ✅" : " ❌"} ${r !== null && r >= 0 ? "+" : ""}${(r ?? 0).toFixed(1)}R`;
    return { time: s.entry_ts, direction: s.direction, outcomeText: outcome, kind: "ENG" as const, label: "HARMAN", rim: BLEND_RIM };
  });
}

export function blendHoverRecords(signals: BlendSignal[], names: Record<string, string>, symbol: string, threshold: number): ImmutableSignalRecord[] {
  return signals.map((s) => {
    const r = s.net_r ?? 0;
    const done = s.outcome !== "OPEN";
    const yes = s.voters.filter((v) => v.same_side).map((v) => names[v.engine] ?? v.engine);
    const no = s.voters.filter((v) => !v.same_side).map((v) => names[v.engine] ?? v.engine);
    return {
      id: `blend-${symbol}-${s.entry_ts}`,
      symbol,
      timeframe: "harman",
      mode: "PRO",
      bar_ts: s.entry_ts,
      direction: s.direction,
      entry_price: s.entry_price,
      sl_price: s.stop_loss,
      tp1_price: s.target ?? Number.NaN,
      tp2_price: Number.NaN,
      score: s.score,
      combo_label_tr: `Harman oylaması ${s.score.toFixed(2)} ≥ ${threshold}: tetikleyen ${names[s.engine] ?? s.engine}${
        yes.length ? ` · destek: ${yes.join(", ")}` : ""
      }${no.length ? ` · karşı: ${no.join(", ")}` : ""}`,
      outcome: !done ? "OPEN" : s.outcome === "WIN" ? "TP_HIT" : "SL_HIT",
      outcome_label_tr: !done ? "⏳ Açık" : `${s.outcome === "WIN" ? "✅ Kazandı" : "❌ Kaybetti"} (${r >= 0 ? "+" : ""}${r.toFixed(2)}R, komisyon sonrası)`,
      realized_r: r,
      resolved_ts: null,
      badge_tr: "HARMAN · motorların ağırlıklı oylaması, paritede tek pozisyon",
    };
  });
}

/** Extra-engine signals in the hover-card shape, so each badge explains why it fired and how it ended. */
export function engineHoverRecords(meta: SignalEngineMeta, signals: EngineSignal[], symbol: string): ImmutableSignalRecord[] {
  return signals.map((s) => {
    const r = s.net_r ?? 0;
    const done = s.outcome !== "OPEN";
    return {
      id: `eng-${meta.id}-${symbol}-${s.entry_ts}`,
      symbol,
      timeframe: meta.timeframe,
      mode: "PRO",
      bar_ts: s.entry_ts,
      direction: s.direction,
      entry_price: s.entry_price,
      sl_price: s.stop_loss,
      tp1_price: s.target ?? Number.NaN,
      tp2_price: Number.NaN,
      score: Number.NaN,
      combo_label_tr: `${meta.name_tr} (${meta.timeframe}): ${s.reason_tr}${
        s.confirmed_by && s.confirmed_by.length > 0 ? ` · ✓ Teyit: ${s.confirmed_by.join(", ")}` : ""
      }`,
      outcome: !done ? "OPEN" : s.outcome === "WIN" ? "TP_HIT" : "SL_HIT",
      outcome_label_tr: !done ? "⏳ Açık" : `${s.outcome === "WIN" ? "✅ Kazandı" : "❌ Kaybetti"} (${r >= 0 ? "+" : ""}${r.toFixed(2)}R, komisyon sonrası)`,
      realized_r: r,
      resolved_ts: null,
      badge_tr: `${meta.label} · ${meta.name_tr} ${meta.timeframe} · çıkış: ${meta.exit_tr}`,
    };
  });
}

export const SUPERTREND_RIM = "#F5C542";
const ELIM_FILL = "#64748B";
const ELIM_FILL_DARK = "#334155";
const ELIM_RIM = "rgba(203, 213, 225, 0.55)";

/** Guard-blocked NFI candidates with what happened afterwards ("would have won / lost") */
export function eliminatedSignalItems(signals: EliminatedSignal[]): SignalItem[] {
  return signals.map((s) => {
    const r = s.net_r;
    const why = s.guards_tr[0] ?? "kalkan";
    const outcome =
      s.outcome === "OPEN"
        ? " ⏳"
        : `${s.outcome === "WIN" ? " ✅" : " ❌"} ${r !== null && r >= 0 ? "+" : ""}${(r ?? 0).toFixed(1)}R`;
    return { time: s.bar_ts, direction: s.direction, outcomeText: ` · ${why}${outcome}`, kind: "ELIM" as const };
  });
}

export function supertrendSignalItems(signals: SupertrendSignal[]): SignalItem[] {
  return signals.map((s) => {
    const r = s.net_r;
    const outcome =
      s.outcome === "OPEN" ? " ⏳" : `${s.outcome === "WIN" ? " ✅" : " ❌"} ${r !== null && r >= 0 ? "+" : ""}${(r ?? 0).toFixed(1)}R`;
    return { time: s.entry_ts, direction: s.direction, outcomeText: outcome, kind: "ST" as const };
  });
}

/** Supertrend 4h signals in the shape the hover card reads, so their badges explain themselves too. */
export function supertrendHoverRecords(signals: SupertrendSignal[], symbol: string): ImmutableSignalRecord[] {
  return signals.map((s) => {
    const r = s.net_r ?? 0;
    const done = s.outcome !== "OPEN";
    return {
      id: `st-${symbol}-${s.entry_ts}`,
      symbol,
      timeframe: "4h",
      mode: "PRO",
      bar_ts: s.entry_ts,
      direction: s.direction,
      entry_price: s.entry_price,
      sl_price: s.stop_loss,
      tp1_price: s.tp1,
      tp2_price: Number.NaN,
      score: Number.NaN,
      combo_label_tr: s.reason_tr || `Supertrend 4s ${s.direction === "BUY" ? "yukarı" : "aşağı"} döndü`,
      outcome: !done ? "OPEN" : s.outcome === "WIN" ? "TP_HIT" : "SL_HIT",
      outcome_label_tr: !done ? "⏳ Açık" : `${s.outcome === "WIN" ? "✅ Kazandı" : "❌ Kaybetti"} (${r >= 0 ? "+" : ""}${r.toFixed(2)}R, komisyon sonrası)`,
      realized_r: r,
      resolved_ts: null,
      badge_tr: "ST · Supertrend 4 saatlik (otonom test stratejisi)",
    };
  });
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
 * A signal whose bar is on the chart becomes a callout badge pointing at the bar's low (BUY) / high (SELL);
 * one whose bar is not on the chart falls back to a native arrow marker with the text next to it.
 */
export function buildSignalLayers(
  items: SignalItem[],
  bars: Map<number, { high: number; low: number }>,
): { markers: SeriesMarker<Time>[]; badges: SignalBadge[] } {
  const markers: SeriesMarker<Time>[] = [];
  const badges: SignalBadge[] = [];
  const times = Array.from(bars.keys()).sort((a, b) => a - b);
  if (times.length === 0) return { markers, badges };
  const step = times.length > 1 ? times[times.length - 1] - times[times.length - 2] : 0;
  const first = times[0];
  const last = times[times.length - 1];
  // One signal per bar and direction (the latest), so finer-timeframe signals never stack on one candle
  const latest = new Map<string, SignalItem>();
  for (const raw of items) {
    if (raw.time < first || raw.time >= last + Math.max(step, 1)) continue;
    const barTime = floorToBar(times, raw.time);
    const k = `${barTime}:${raw.direction}:${raw.kind ?? ""}:${raw.label ?? ""}`;
    const prev = latest.get(k);
    if (!prev || raw.time >= prev.time) latest.set(k, raw);
  }
  // Several badges on one bar and side stack outwards: NFI, then Supertrend, then the extra engines, then "Elendi"
  const rank = (v: SignalItem) =>
    !v.kind ? "0" : v.label === "◈ APEX" ? "04" : v.label === "HARMAN" ? "05" : v.kind === "ST" ? "1" : v.kind === "ENG" ? `2${v.label ?? ""}` : "9";
  const stackIndex = new Map<string, number>();
  const perBar = new Map<string, string[]>();
  for (const [k, v] of Array.from(latest.entries())) {
    const bar = k.split(":").slice(0, 2).join(":");
    perBar.set(bar, [...(perBar.get(bar) ?? []), `${rank(v)}|${k}`]);
  }
  for (const list of Array.from(perBar.values())) {
    list.sort().forEach((entry, i) => stackIndex.set(entry.slice(entry.indexOf("|") + 1), i));
  }
  for (const raw of Array.from(latest.values())) {
    // A signal outside the loaded candles used to be snapped onto the edge bar, so older signals piled up
    // there in one column (and stretched the price scale). Drop those; place the rest on their own bar,
    // also when the signal came from a finer timeframe than the chart's candles.
    if (raw.time < first || raw.time >= last + Math.max(step, 1)) continue;
    const barTime = floorToBar(times, raw.time);
    const stackKey = `${barTime}:${raw.direction}:${raw.kind ?? ""}:${raw.label ?? ""}`;
    const it = { ...raw, time: barTime };
    const bar = bars.get(it.time);
    const m = signalMarker(it.time, it.direction, it.outcomeText, it.synthetic);
    if (bar) {
      const isBuy = it.direction === "BUY";
      badges.push({
        time: it.time,
        price: isBuy ? bar.low : bar.high,
        direction: isBuy ? "BUY" : "SELL",
        text:
          it.kind === "ELIM"
            ? `Elendi ${it.direction}${it.outcomeText}`
            : `${it.kind === "ST" ? "ST " : it.kind === "ENG" ? `${it.label ?? ""} ` : ""}${String(m.text ?? "").replace(/^[▲▼]\s*/, "")}`,
        rim: it.kind === "ST" ? SUPERTREND_RIM : it.kind === "ELIM" ? ELIM_RIM : it.kind === "ENG" ? it.rim : undefined,
        offsetPx: 28 * (stackIndex.get(stackKey) ?? 0),
        fill: it.kind === "ELIM" ? ELIM_FILL : signalMarkerColor(it.direction, it.synthetic),
        fillDark: it.kind === "ELIM" ? ELIM_FILL_DARK : it.synthetic ? "#475569" : isBuy ? SIGNAL_BUY_DARK : SIGNAL_SELL_DARK,
      });
      continue; // the badge's pointer marks the bar; no separate arrow
    }
    markers.push(m);
  }
  return { markers, badges };
}

/** Start time of the bar that contains `t` (largest bar time <= t); `times` is sorted ascending. */
function floorToBar(times: number[], t: number): number {
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (times[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return times[lo];
}

export function barExtremes(candles: { time: number; high: number; low: number }[]): Map<number, { high: number; low: number }> {
  const out = new Map<number, { high: number; low: number }>();
  for (const c of candles) out.set(Number(c.time), { high: c.high, low: c.low });
  return out;
}

export function sortMarkers(markers: SeriesMarker<Time>[]): SeriesMarker<Time>[] {
  if (!Array.isArray(markers)) return [];
  return markers
    .filter((m) => m && Number.isFinite(Number(m.time)) && Number(m.time) > 0)
    .sort((a, b) => Number(a.time) - Number(b.time));
}

const TF_SECONDS: Record<string, number> = {
  "1m": 60, "5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400, "1d": 86400,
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


export const NOVA_RIM_BUY = "#34D399";
export const NOVA_RIM_SELL = "#FB7185";

/** V12.3: a resolved trade is drawn on the candle it actually filled on (confirmation / limit entries can fill
 * bars after the signal bar); an open setup stays on its signal bar. */
export function novaAnchorTs(s: NovaSignalRecord): number {
  return s.outcome !== "OPEN" && s.entry_ts ? s.entry_ts : s.bar_ts;
}

export function novaSignalItems(signals: NovaSignalRecord[]): SignalItem[] {
  return signals.map((s) => {
    const r = s.realized_r ?? 0;
    const isAplus = s.quality_grade === "A+" || s.is_consensus;
    const outcome =
      s.outcome === "OPEN"
        ? " ⏳"
        : `${s.outcome === "TP_HIT" ? " ✅" : " ❌"} ${r >= 0 ? "+" : ""}${r.toFixed(1)}R`;
    return {
      time: novaAnchorTs(s),
      direction: s.direction,
      outcomeText: outcome,
      kind: "ENG" as const,
      label: isAplus ? "✦NOVA A+" : "✦NOVA",
      rim: s.direction === "BUY" ? NOVA_RIM_BUY : NOVA_RIM_SELL,
    };
  });
}

export function novaHoverRecords(signals: NovaSignalRecord[], symbol: string): ImmutableSignalRecord[] {
  return signals.map((s) => {
    const grade = s.quality_grade ?? (s.is_consensus ? "A+" : "A");
    return {
      id: s.id,
      symbol,
      timeframe: s.timeframe,
      mode: "PRO",
      bar_ts: novaAnchorTs(s),
      direction: s.direction === "BUY" ? "BUY" : "SELL",
      entry_price: s.entry_price,
      sl_price: s.sl_price,
      tp1_price: s.tp1_price,
      tp2_price: s.tp2_price,
      score: s.score,
      combo_label_tr: s.reason_tr,
      outcome: s.outcome === "OPEN" ? "OPEN" : s.outcome === "TP_HIT" ? "TP_HIT" : "SL_HIT",
      outcome_label_tr: s.outcome_label_tr,
      realized_r: s.realized_r,
      resolved_ts: s.resolved_ts,
      badge_tr: `✦ NOVA V2 (${grade}) · ${s.timeframe_label_tr} · ${s.specialist_label_tr} · +${s.tp1_r}R / +${s.tp2_r}R`,
    };
  });
}
