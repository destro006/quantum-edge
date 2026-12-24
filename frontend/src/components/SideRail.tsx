"use client";

import { AdminOnly, useIsAdmin } from "@/components/auth/AuthProvider";
import { useState } from "react";
import Link from "next/link";
import {
  BrainCircuit,
  CandlestickChart,
  Cpu,
  FlaskConical,
  Gem,
  Globe,
  Menu,
  MessageSquareText,
  Newspaper,
  Radar,
  Settings2,
  Smartphone,
  Sparkles,
  X,
} from "lucide-react";
import { openMobileAppSettings } from "@/components/mobile/MobileAppSettingsSheet";
import { SlideToKillSwitch } from "@/components/mobile/SlideToKillSwitch";
import { buildWorkspaceHref, saveSharedPairContext } from "@/components/WorkspaceSwitcher";
import { openQuantumSpecialist } from "@/lib/assistantApi";
import type { NavTab } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

const NAV_ITEMS: { id: NavTab; labelTr: string; labelEn: string; icon: typeof CandlestickChart }[] = [
  { id: "terminal", labelTr: "Terminal", labelEn: "Terminal", icon: CandlestickChart },
  { id: "alpha", labelTr: "Fırsatlar", labelEn: "Alpha", icon: Radar },
  { id: "pool", labelTr: "Havuz 80", labelEn: "Pool 80", icon: Globe },
  { id: "veteran", labelTr: "AI Eğitim", labelEn: "Veteran AI", icon: BrainCircuit },
  { id: "engines", labelTr: "Strateji", labelEn: "Strategy", icon: Cpu },
  { id: "news", labelTr: "Haberler", labelEn: "News", icon: Newspaper },
  { id: "whatsapp", labelTr: "WhatsApp", labelEn: "WhatsApp", icon: MessageSquareText },
  { id: "execution", labelTr: "Borsa", labelEn: "Broker", icon: Settings2 },
];

const SECONDARY_TABS: NavTab[] = ["pool", "engines", "news", "whatsapp"];

const ADMIN_TABS: NavTab[] = ["veteran", "engines"];

export function SideRail() {
  const isAdmin = useIsAdmin();
  const navItems = isAdmin ? NAV_ITEMS : NAV_ITEMS.filter((it) => !ADMIN_TABS.includes(it.id));
  const {
    activeTab,
    setActiveTab,
    selectedSymbol,
    timeframe,
    signals,
    alphaData,
    veteranState,
    execution,
    locale,
    setLocale,
    updateGuardrails,
    setCompactDrawer,
  } = useTerminalStore();

  const [menuOpen, setMenuOpen] = useState(false);

  const isTr = locale === "tr";
  const qualifiedCount = signals.filter((s) => s.status === "QUALIFIED").length;
  const alphaPassingCount = alphaData?.passing_count ?? 0;
  const veteranFixes = veteranState?.total_deployed ?? 0;
  const guardrails = execution?.guardrails;
  const killSwitch = guardrails?.kill_switch_active ?? false;
  const menuActive = menuOpen || SECONDARY_TABS.includes(activeTab);

  const selectMobileTab = (tab: NavTab) => {
    setCompactDrawer("none");
    setMenuOpen(false);
    setActiveTab(tab);
  };

  const toggleKillSwitch = () => {
    if (!guardrails) return;
    void updateGuardrails({ ...guardrails, kill_switch_active: !killSwitch });
  };

  return (
    <>
      {/* Desktop Vertical 8-Tab Left Rail (md+) */}
      <aside className="hidden md:flex md:w-[56px] bg-panel border-r border-hairline flex-col items-center justify-start py-2 gap-1.5 shrink-0 select-none">
        {navItems.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              className={`relative w-12 py-1.5 px-1 rounded flex flex-col items-center justify-center gap-1 transition-colors shrink-0 ${
                active
                  ? "bg-elevated text-ink border border-hairline"
                  : "text-muted hover:text-ink hover:bg-elevated/50 border border-transparent"
              }`}
            >
              {active && <span className="absolute left-0 top-2 bottom-2 w-0.5 rounded-r bg-gold" />}
              <Icon className={`w-4 h-4 ${active ? "text-gold" : ""}`} />
              <span className="text-[9px] font-medium leading-none text-center whitespace-nowrap">
                {isTr ? item.labelTr : item.labelEn}
              </span>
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

      {/* Mobile Native 5-Tab Bottom Navigation Bar (< md) */}
      <nav
        data-testid="mobile-bottom-nav"
        aria-label={isTr ? "Mobil Ana Navigasyon" : "Mobile Navigation"}
        className="md:hidden fixed bottom-0 inset-x-0 z-30 grid grid-cols-5 items-center bg-[#0B0F17]/95 backdrop-blur-md border-t border-[#1E2636] h-[calc(58px+var(--qe-safe-bottom))] pb-[var(--qe-safe-bottom)] px-1 select-none"
      >
        <button
          type="button"
          onClick={() => selectMobileTab("terminal")}
          className={`relative h-12 rounded-xl flex flex-col items-center justify-center gap-0.5 transition-colors ${
            activeTab === "terminal" && !menuOpen ? "text-gold font-semibold" : "text-muted hover:text-ink"
          }`}
        >
          <CandlestickChart className="w-4 h-4" />
          <span className="text-[10px] leading-none">Terminal</span>
        </button>

        <button
          type="button"
          onClick={() => selectMobileTab("alpha")}
          className={`relative h-12 rounded-xl flex flex-col items-center justify-center gap-0.5 transition-colors ${
            activeTab === "alpha" && !menuOpen ? "text-gold font-semibold" : "text-muted hover:text-ink"
          }`}
        >
          <Radar className="w-4 h-4" />
          <span className="text-[10px] leading-none">{isTr ? "Fırsatlar" : "Alpha"}</span>
          {alphaPassingCount > 0 && (
            <span className="absolute top-1 right-2.5 min-w-[15px] h-[15px] px-1 rounded-full bg-gold/20 border border-gold/60 text-gold text-[8px] font-mono flex items-center justify-center">
              {alphaPassingCount}
            </span>
          )}
        </button>

        <AdminOnly>
        <button
          type="button"
          onClick={() => selectMobileTab("veteran")}
          className={`relative h-12 rounded-xl flex flex-col items-center justify-center gap-0.5 transition-colors ${
            activeTab === "veteran" && !menuOpen ? "text-gold font-semibold" : "text-muted hover:text-ink"
          }`}
        >
          <BrainCircuit className="w-4 h-4" />
          <span className="text-[10px] leading-none">{isTr ? "AI Beyin" : "AI Brain"}</span>
          {veteranFixes > 0 && (
            <span className="absolute top-1 right-2.5 min-w-[15px] h-[15px] px-1 rounded-full bg-gold/20 border border-gold/60 text-gold text-[8px] font-mono flex items-center justify-center">
              {veteranFixes}
            </span>
          )}
        </button>
        </AdminOnly>

        <button
          type="button"
          onClick={() => selectMobileTab("execution")}
          className={`relative h-12 rounded-xl flex flex-col items-center justify-center gap-0.5 transition-colors ${
            activeTab === "execution" && !menuOpen ? "text-gold font-semibold" : "text-muted hover:text-ink"
          }`}
        >
          <Settings2 className="w-4 h-4" />
          <span className="text-[10px] leading-none">{isTr ? "Borsa" : "Broker"}</span>
        </button>

        <button
          type="button"
          data-testid="mobile-menu-tab-btn"
          onClick={() => setMenuOpen((v) => !v)}
          className={`relative h-12 rounded-xl flex flex-col items-center justify-center gap-0.5 transition-colors ${
            menuActive ? "text-gold font-semibold" : "text-muted hover:text-ink"
          }`}
        >
          <Menu className="w-4 h-4" />
          <span className="text-[10px] leading-none">{isTr ? "Menü" : "Menu"}</span>
          {qualifiedCount > 0 && (
            <span className="absolute top-1.5 right-3.5 w-2 h-2 rounded-full bg-long animate-pulse motion-reduce:animate-none" />
          )}
        </button>
      </nav>

      {/* Sleek Mobile Navigation Bottom Sheet */}
      {menuOpen && (
        <div
          onClick={() => setMenuOpen(false)}
          className="md:hidden fixed inset-0 z-50 bg-black/65 backdrop-blur-[2px] flex items-end"
        >
          <div
            data-testid="mobile-nav-bottom-sheet"
            onClick={(e) => e.stopPropagation()}
            className="w-full rounded-t-2xl bg-[#0F141C] border-t border-[#253044] p-4 pb-[calc(18px+var(--qe-safe-bottom))] space-y-3.5 shadow-2xl"
          >
            <div className="w-10 h-1 rounded-full bg-[#2B384E] mx-auto" />

            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-gold">
                {isTr ? "Quantum Edge Modülleri & Hızlı Komutlar" : "Modules & Quick Actions"}
              </span>
              <button
                type="button"
                onClick={() => setMenuOpen(false)}
                className="p-1.5 rounded-lg bg-[#151C26] text-muted hover:text-ink"
                aria-label="Kapat"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* 2x2 Rich Navigation Tiles */}
            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={() => selectMobileTab("pool")}
                className={`col-span-2 p-3 rounded-xl border text-left space-y-1 transition-colors ${
                  activeTab === "pool"
                    ? "bg-[#152236] border-[#38BDF8] text-ink"
                    : "bg-[#0B0F17] border-gold/45 text-ink hover:border-gold"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-gold">
                    🌐 {isTr ? "80-Parite Havuz & Kör İşlem Raporu" : "80-Pair Pool & Blind Report"}
                  </span>
                  <span className="px-1.5 py-0.2 rounded-full bg-gold/15 text-gold text-[10px] font-mono">80</span>
                </div>
                <p className="text-[10px] text-muted leading-snug">
                  {isTr
                    ? "Binance · OKX · Bybit Top 50 Kripto + 30 Emtia/Forex/Endeks kör test & şampiyon vitrini"
                    : "Top 50 Crypto + 30 TradFi causal blind scanner & report"}
                </p>
              </button>

              <AdminOnly><Link
                href={buildWorkspaceHref("/test", selectedSymbol, timeframe)}
                onClick={() => {
                  saveSharedPairContext(selectedSymbol, timeframe);
                  setMenuOpen(false);
                }}
                className="p-3 rounded-xl border bg-[#0B0F17] border-[#38BDF8]/40 text-ink hover:border-[#38BDF8] text-left space-y-1 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#38BDF8] inline-flex items-center gap-1">
                    <FlaskConical className="w-3.5 h-3.5" />
                    <span>{isTr ? "Test & Simülasyon" : "Test & Sim"}</span>
                  </span>
                </div>
                <p className="text-[10px] text-muted leading-snug">
                  {isTr ? "Canlı parite test işlemi, 72S & strateji testi" : "Live test trades, 72H & backtest"}
                </p>
              </Link></AdminOnly>

              <AdminOnly>
              <button
                type="button"
                onClick={() => selectMobileTab("engines")}
                className={`p-3 rounded-xl border text-left space-y-1 transition-colors ${
                  activeTab === "engines"
                    ? "bg-[#151C26] border-gold text-ink"
                    : "bg-[#0B0F17] border-[#1E2636] text-ink hover:border-gold/40"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold">⚙️ {isTr ? "Strateji Motorları" : "Strategy Engines"}</span>
                  {qualifiedCount > 0 && (
                    <span className="px-1.5 py-0.2 rounded-full bg-long/20 text-long text-[10px] font-mono">
                      {qualifiedCount}
                    </span>
                  )}
                </div>
                <p className="text-[10px] text-muted leading-snug">
                  {isTr ? "Kripto, Altın SMC & Forex motorları" : "Crypto, Gold SMC & Forex engines"}
                </p>
              </button>
              </AdminOnly>

              <button
                type="button"
                onClick={() => selectMobileTab("news")}
                className={`p-3 rounded-xl border text-left space-y-1 transition-colors ${
                  activeTab === "news"
                    ? "bg-[#151C26] border-gold text-ink"
                    : "bg-[#0B0F17] border-[#1E2636] text-ink hover:border-gold/40"
                }`}
              >
                <div className="text-xs font-semibold">📰 {isTr ? "AI Haber & Takvim" : "AI News & Macro"}</div>
                <p className="text-[10px] text-muted leading-snug">
                  {isTr ? "Canlı duygu analizi & ekonomik kilit" : "Macro sentiment & calendar guard"}
                </p>
              </button>

              <button
                type="button"
                onClick={() => selectMobileTab("whatsapp")}
                className={`p-3 rounded-xl border text-left space-y-1 transition-colors ${
                  activeTab === "whatsapp"
                    ? "bg-[#151C26] border-gold text-ink"
                    : "bg-[#0B0F17] border-[#1E2636] text-ink hover:border-gold/40"
                }`}
              >
                <div className="text-xs font-semibold">💬 {isTr ? "WhatsApp Uyarıları" : "WhatsApp Alerts"}</div>
                <p className="text-[10px] text-muted leading-snug">
                  {isTr ? "QR köprü & çoklu alıcı yönlendirme" : "QR bridge & recipient routing"}
                </p>
              </button>
            </div>

            {/* Bottom Quick Action Strip */}
            <div className="pt-2 border-t border-[#1E2636] space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    openQuantumSpecialist();
                  }}
                  className="h-9 px-3 rounded-xl bg-gold/15 border border-gold/50 text-gold text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap"
                >
                  <Sparkles className="w-3.5 h-3.5 shrink-0" />
                  <span>Quantum Uzman</span>
                </button>

                <button
                  type="button"
                  data-testid="open-mobile-app-settings-btn"
                  onClick={() => {
                    setMenuOpen(false);
                    openMobileAppSettings();
                  }}
                  className="h-9 px-3 rounded-xl bg-[#111824] border border-[#243248] text-ink text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap"
                >
                  <Smartphone className="w-3.5 h-3.5 text-gold shrink-0" />
                  <span>{isTr ? "Uygulama" : "App"}</span>
                </button>

                <Link
                  href="/ozel"
                  onClick={() => setMenuOpen(false)}
                  className="h-9 px-3 rounded-xl bg-long/15 border border-long/40 text-long text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap"
                >
                  <Gem className="w-3.5 h-3.5 shrink-0" />
                  <span>{isTr ? "Özel (/ozel)" : "/ozel"}</span>
                </Link>

                <button
                  type="button"
                  onClick={() => void setLocale(isTr ? "en" : "tr")}
                  className="h-9 px-2.5 rounded-xl bg-[#0B0F17] border border-[#1E2636] text-xs font-mono text-gold inline-flex items-center gap-1 whitespace-nowrap"
                >
                  <Globe className="w-3.5 h-3.5" />
                  <span>{isTr ? "TR" : "EN"}</span>
                </button>
              </div>

              <SlideToKillSwitch active={killSwitch} onConfirmToggle={toggleKillSwitch} compact />
            </div>
          </div>
        </div>
      )}
    </>
  );
}
