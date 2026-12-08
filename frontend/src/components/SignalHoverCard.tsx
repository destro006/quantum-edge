"use client";

import type { ImmutableSignalRecord } from "@/lib/chartDeepApi";
import { explainSignalTr } from "@/lib/signalMarkers";

function fmtTs(ts: number): string {
  try {
    return new Date(ts * 1000).toLocaleString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return String(ts);
  }
}

/** Hover explanation for a BUY / SELL marker: why it fired, levels, and how it ended. */
export function SignalHoverCard({ signal, decimals }: { signal: ImmutableSignalRecord; decimals: number }) {
  const isBuy = signal.direction === "BUY";
  const { title, reasons } = explainSignalTr(signal);
  const fx = (v: number) => (Number.isFinite(v) ? v.toFixed(decimals) : "—");
  const outcomeColor =
    signal.outcome === "TP_HIT" ? "text-long" : signal.outcome === "SL_HIT" ? "text-amber-300" : "text-muted";
  return (
    <div
      data-testid="signal-hover-card"
      className="pointer-events-none absolute bottom-3 left-3 z-30 w-[min(92%,26rem)] rounded-xl border border-hairline bg-[#0B101A]/95 px-3 py-2.5 text-xs shadow-2xl"
    >
      <div className="flex items-center gap-2">
        <span
          className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-bold ${
            isBuy ? "bg-long/15 text-long" : "bg-short/15 text-short"
          }`}
        >
          {signal.direction}
        </span>
        <span className="text-muted">
          {fmtTs(signal.bar_ts)}
          {Number.isFinite(signal.score) && signal.score > 0 ? ` · Skor %${signal.score.toFixed(0)}` : ""}
        </span>
        <span className={`ml-auto font-bold ${outcomeColor}`}>{signal.outcome_label_tr}</span>
      </div>
      <div className="mt-1.5 font-semibold text-ink">{title}</div>
      {reasons.length > 0 && (
        <ul className="mt-1 space-y-0.5 text-[11px] text-ink/80">
          {reasons.map((r) => (
            <li key={r}>• {r}</li>
          ))}
        </ul>
      )}
      <div className="mt-1.5 font-mono text-[11px] text-muted">
        Giriş {fx(signal.entry_price)} · SL {fx(signal.sl_price)} · TP1 {fx(signal.tp1_price)} · TP2 {fx(signal.tp2_price)}
      </div>
      {signal.badge_tr && <div className="mt-1 text-[10px] text-[#38BDF8]">{signal.badge_tr}</div>}
      {!/^(st|blend|eng)-/.test(signal.id) && (
        <div className="mt-1.5 text-[10.5px] text-amber-300">
          ⚠️ NFI sinyali: 4 saatlik trendle aynı yönde olduğu için gösteriliyor; testlerde komisyon sonrası zayıf kaldı.
        </div>
      )}
    </div>
  );
}
