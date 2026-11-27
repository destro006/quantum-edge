"use client";

import { BrainCircuit, FileCheck2, ShieldCheck } from "lucide-react";
import { useTerminalStore } from "@/store/useTerminalStore";

export function VeteranEvolutionBar() {
  const {
    veteranState,
    locale,
    setLocale,
    setReceiptDrawerOpen,
    setActiveTab,
  } = useTerminalStore();

  const version = veteranState?.version ?? 1;
  const deployed = veteranState?.total_deployed ?? 0;
  const lift = veteranState?.cumulative_profit_lift_pct ?? 0;
  const latest = veteranState?.latest_receipt;
  const isTr = locale === "tr";

  const headline = latest
    ? isTr
      ? latest.headline_tr
      : latest.headline_en
    : isTr
      ? "Veteran Uzman aktif — Kapanan her işlemde ve akışta kâr sızıntıları otonom düzeltiliyor."
      : "Veteran Master active — Autonomously auditing and correcting profit leaks in real time.";

  return (
    <div className="hidden md:flex h-8 bg-panel/95 border-b border-hairline px-2 sm:px-3 flex-nowrap items-center justify-between gap-2 shrink-0 select-none overflow-hidden">
      <div className="flex flex-nowrap items-center gap-2 min-w-0">
        <button
          onClick={() => setActiveTab("veteran")}
          className="px-2 py-0.5 rounded bg-gold/15 border border-gold/40 text-gold text-[10px] font-mono font-bold flex items-center gap-1 shrink-0 hover:bg-gold/25 transition-colors whitespace-nowrap"
        >
          <BrainCircuit className="w-3 h-3" />
          <span>{isTr ? `VETERAN v${version}` : `VETERAN v${version}`}</span>
        </button>

        <span className="hidden lg:inline-flex items-center gap-1 text-[10px] font-mono px-1.5 py-0.5 rounded bg-long/10 border border-long/30 text-long shrink-0 tabular-nums whitespace-nowrap">
          <ShieldCheck className="w-3 h-3" />
          <span>
            {deployed} {isTr ? "Düzeltme" : "Fixes"}
          </span>
        </span>

        <span
          className={`hidden xl:inline-block text-[10px] font-mono px-1.5 py-0.5 rounded border shrink-0 tabular-nums whitespace-nowrap ${
            lift >= 0 ? "bg-long/10 border-long/30 text-long" : "bg-elevated border-hairline text-muted"
          }`}
        >
          {isTr ? "Kâr" : "Lift"} {lift >= 0 ? "+" : ""}
          %{lift.toFixed(2)}
        </span>

        <span className="text-[11px] text-ink/90 truncate min-w-0" title={headline}>
          {headline}
        </span>
      </div>

      <div className="flex flex-nowrap items-center gap-1.5 shrink-0">
        <span className="hidden xl:inline-flex items-center gap-1.5 h-6 px-2 rounded bg-long/10 border border-long/30 text-long text-[10px] font-mono whitespace-nowrap">
          <span className="w-1.5 h-1.5 rounded-full bg-long animate-pulse motion-reduce:animate-none" />
          <span>{isTr ? "OTONOM DENETİM AKTİF" : "AUTO-AUDIT ACTIVE"}</span>
        </span>

        <button
          onClick={() => void setLocale(isTr ? "en" : "tr")}
          className="hidden xl:inline-flex h-6 px-1.5 rounded bg-canvas border border-hairline text-[10px] font-mono text-muted hover:text-ink items-center"
          title={isTr ? "Dil / Language" : "Language"}
        >
          {locale.toUpperCase()}
        </button>

        <button
          onClick={() => setReceiptDrawerOpen(true)}
          className="h-6 px-2 rounded bg-gold/15 hover:bg-gold/25 border border-gold/40 text-gold text-[10px] sm:text-[11px] font-semibold flex items-center gap-1 whitespace-nowrap shrink-0"
        >
          <FileCheck2 className="w-3 h-3" />
          <span>{isTr ? "Komut Fişi" : "Receipt"}</span>
        </button>
      </div>
    </div>
  );
}
