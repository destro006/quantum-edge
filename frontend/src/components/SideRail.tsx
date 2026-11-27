"use client";

import {
  BrainCircuit,
  CandlestickChart,
  Cpu,
  FlaskConical,
  MessageSquareText,
  Newspaper,
  Radar,
  Settings2,
} from "lucide-react";
import type { NavTab } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

const NAV_ITEMS: { id: NavTab; labelTr: string; labelEn: string; icon: typeof CandlestickChart }[] = [
  { id: "terminal", labelTr: "Terminal", labelEn: "Terminal", icon: CandlestickChart },
  { id: "alpha", labelTr: "Fırsatlar", labelEn: "Alpha", icon: Radar },
  { id: "simulation", labelTr: "Simülasyon", labelEn: "Sim Lab", icon: FlaskConical },
  { id: "veteran", labelTr: "AI Eğitim", labelEn: "Veteran AI", icon: BrainCircuit },
  { id: "engines", labelTr: "Strateji", labelEn: "Strategy", icon: Cpu },
  { id: "news", labelTr: "Haberler", labelEn: "News", icon: Newspaper },
  { id: "whatsapp", labelTr: "WhatsApp", labelEn: "WhatsApp", icon: MessageSquareText },
  { id: "execution", labelTr: "Borsa", labelEn: "Broker", icon: Settings2 },
];

export function SideRail() {
  const { activeTab, setActiveTab, signals, alphaData, simState, veteranState, locale } =
    useTerminalStore();
  const isTr = locale === "tr";
  const qualifiedCount = signals.filter((s) => s.status === "QUALIFIED").length;
  const alphaPassingCount = alphaData?.passing_count ?? 0;
  const trialRunning = simState?.trial.status === "RUNNING";
  const veteranFixes = veteranState?.total_deployed ?? 0;

  return (
    <aside className="fixed bottom-0 inset-x-0 z-30 h-14 bg-panel border-t border-hairline flex flex-row items-center justify-around px-1 pb-[env(safe-area-inset-bottom)] overflow-x-auto no-scrollbar md:static md:h-auto md:w-[56px] md:border-t-0 md:border-r md:flex-col md:justify-start md:py-2 md:gap-1.5 shrink-0 select-none">
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        const active = activeTab === item.id;
        return (
          <button
            key={item.id}
            onClick={() => setActiveTab(item.id)}
            className={`relative min-w-[52px] md:w-12 py-1.5 px-1 rounded flex flex-col items-center justify-center gap-1 transition-colors shrink-0 ${
              active
                ? "bg-elevated text-ink border border-hairline"
                : "text-muted hover:text-ink hover:bg-elevated/50 border border-transparent"
            }`}
          >
            {active && (
              <span className="hidden md:block absolute left-0 top-2 bottom-2 w-0.5 rounded-r bg-gold" />
            )}
            <Icon className={`w-4 h-4 ${active ? "text-gold" : ""}`} />
            <span className="text-[9px] font-medium leading-none text-center whitespace-nowrap">
              {isTr ? item.labelTr : item.labelEn}
            </span>
            {item.id === "simulation" && trialRunning && (
              <span
                className="absolute top-1 right-1 w-2 h-2 rounded-full bg-long animate-pulse motion-reduce:animate-none"
                aria-label={isTr ? "72S deneme çalışıyor" : "72H trial running"}
              />
            )}
            {item.id === "alpha" && alphaPassingCount > 0 && (
              <span className="absolute top-0.5 right-0.5 w-3.5 h-3.5 rounded-full bg-gold/20 border border-gold/60 text-gold text-[8px] font-mono flex items-center justify-center">
                {alphaPassingCount}
              </span>
            )}
            {item.id === "engines" && qualifiedCount > 0 && (
              <span className="absolute top-0.5 right-0.5 w-3.5 h-3.5 rounded-full bg-long/20 border border-long/60 text-long text-[8px] font-mono flex items-center justify-center">
                {qualifiedCount}
              </span>
            )}
            {item.id === "veteran" && veteranFixes > 0 && (
              <span className="absolute top-0.5 right-0.5 w-3.5 h-3.5 rounded-full bg-gold/20 border border-gold/60 text-gold text-[8px] font-mono flex items-center justify-center">
                {veteranFixes}
              </span>
            )}
          </button>
        );
      })}
    </aside>
  );
}
