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

function parseApexPillarsTr(combo: string): {
  regimeTr: string;
  structVolTr: string;
  derivMacroTr: string;
} {
  const parts = (combo || "")
    .split("·")
    .map((p) => p.trim())
    .filter(Boolean);
  const regimePart = parts.find((p) => p.startsWith("Rejim:")) ?? "Rejim: Kapanmış Mum Onaylı";
  const structParts = parts.filter(
    (p) =>
      p.startsWith("Yapı") ||
      p.startsWith("EMA20") ||
      p.startsWith("4S") ||
      p.startsWith("Hacim") ||
      p.startsWith("CLV") ||
      p.startsWith("CHoCH") ||
      p.startsWith("TR/") ||
      p.startsWith("Gövde") ||
      p.startsWith("Süpürme"),
  );
  const derivParts = parts.filter(
    (p) =>
      p.startsWith("Türev & Makro:") ||
      p.startsWith("Maliyet/TP1") ||
      p.startsWith("BTC") ||
      p.startsWith("Londra") ||
      p.startsWith("Çapraz"),
  );
  return {
    regimeTr: regimePart,
    structVolTr: structParts.join(" · ") || "Yapı & Hacim: Arketip Kırılımı / Denge Tepkisi + CLV Onaylı",
    derivMacroTr: derivParts.join(" · ") || "Türev & Makro: Çapraz Varlık ve Komisyon Kapısı Temiz",
  };
}

/** Hover/click explanation for a BUY / SELL marker: why it fired, levels, and how it ended. */
export function SignalHoverCard({ signal, decimals }: { signal: ImmutableSignalRecord; decimals: number }) {
  const isBuy = signal.direction === "BUY";
  const isApex = signal.id.startsWith("apex-") || Boolean(signal.signal_engine?.startsWith("APEX_TRUTH"));
  const { title, reasons } = explainSignalTr(signal);
  const fx = (v: number) => (Number.isFinite(v) ? v.toFixed(decimals) : "—");
  const outcomeColor =
    signal.outcome === "TP_HIT" ? "text-long" : signal.outcome === "SL_HIT" ? "text-amber-300" : "text-muted";

  if (isApex) {
    const pillars = parseApexPillarsTr(signal.combo_label_tr);
    const dirTr = isBuy ? "AL (LONG)" : "SAT (SHORT)";
    const rText =
      signal.outcome === "OPEN"
        ? "Açık Pozisyon"
        : `${signal.realized_r >= 0 ? "+" : ""}${signal.realized_r.toFixed(2)}R net`;
    return (
      <div
        data-testid="signal-hover-card"
        className="pointer-events-none absolute bottom-3 left-3 z-30 w-[min(94%,28rem)] rounded-xl border border-[#38BDF8]/60 bg-[#07111E]/95 px-3 py-2.5 text-xs shadow-2xl"
      >
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded bg-[#38BDF8]/20 border border-[#38BDF8]/50 px-1.5 py-0.5 font-mono text-[10.5px] font-extrabold text-[#38BDF8]">
            ◈ APEX ({signal.timeframe})
          </span>
          <span
            className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-bold ${
              isBuy ? "bg-long/15 text-long" : "bg-short/15 text-short"
            }`}
          >
            {dirTr}
          </span>
          <span className="text-muted">
            {fmtTs(signal.bar_ts)}
            {Number.isFinite(signal.score) && signal.score > 0 ? ` · Skor %${signal.score.toFixed(0)}` : ""}
          </span>
          <span className={`ml-auto font-bold ${outcomeColor}`}>{signal.outcome_label_tr}</span>
        </div>

        <div className="mt-1.5 grid grid-cols-2 gap-1 rounded-lg border border-hairline bg-[#0B1728]/80 px-2.5 py-1.5 font-mono text-[11px]">
          <span className="text-ink">Giriş: {fx(signal.entry_price)}</span>
          <span className="text-short">SL (-1.0R): {fx(signal.sl_price)}</span>
          <span className="text-long">TP1 (+1.5R %50): {fx(signal.tp1_price)}</span>
          <span className="text-[#38BDF8]">TP2 (Ana Hedef): {fx(signal.tp2_price)}</span>
        </div>

        <div className="mt-1.5 space-y-1 text-[11px] leading-snug text-ink/90">
          <div>
            <strong className="text-[#38BDF8]">1. Rejim Kapısı:</strong> {pillars.regimeTr.replace(/^Rejim:\s*/, "")}
          </div>
          <div>
            <strong className="text-emerald-300">2. Yapı &amp; Hacim:</strong> {pillars.structVolTr}
          </div>
          <div>
            <strong className="text-gold">3. Türev &amp; Makro:</strong> {pillars.derivMacroTr}
          </div>
        </div>

        <div className="mt-1.5 flex items-center justify-between text-[10px] text-muted">
          <span>Kapanmış mum · Kötümser SL-öncelikli simülasyon</span>
          <span className="font-mono font-semibold text-ink">{rText}</span>
        </div>
      </div>
    );
  }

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
      {!/^(st|blend|eng|apex)-/.test(signal.id) && (
        <div className="mt-1.5 text-[10.5px] text-amber-300">
          ⚠️ NFI sinyali: 4 saatlik trendle aynı yönde olduğu için gösteriliyor; testlerde komisyon sonrası zayıf kaldı.
        </div>
      )}
    </div>
  );
}
