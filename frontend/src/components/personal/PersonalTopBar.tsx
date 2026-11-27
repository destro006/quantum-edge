"use client";

import { useState } from "react";
import Link from "next/link";
import {
  BarChart3,
  Brain,
  Briefcase,
  ChevronDown,
  Gem,
  ListTree,
  Moon,
  Plus,
  Settings,
  SlidersHorizontal,
  User,
  Zap,
} from "lucide-react";
import type { PersonalConfig } from "@/lib/personalApi";

const TF_OPTIONS = [
  { id: "1m", label: "1D" },
  { id: "5m", label: "5D" },
  { id: "15m", label: "15D" },
  { id: "1h", label: "1S" },
  { id: "4h", label: "4S" },
  { id: "1d", label: "1G" },
];

const PAIR_GROUPS: { key: string; title: string; match: (ac: string) => boolean }[] = [
  { key: "CRYPTO", title: "Kripto", match: (c) => c === "CRYPTO" },
  { key: "METAL", title: "Emtia", match: (c) => c === "COMMODITY" || c === "METALS" || c === "METAL" },
  { key: "FOREX", title: "Forex", match: (c) => c === "FOREX" },
  { key: "INDEX", title: "Endeks", match: (c) => c === "INDEX" || c === "INDICES" },
];

export function PersonalTopBar({
  config,
  allPairs,
  selectedSymbol,
  timeframe,
  curPrice,
  curChg,
  spreadPips,
  decimals,
  activeIndicatorCount,
  isQuarantined = false,
  onSelectSymbol,
  onSelectTimeframe,
  onTogglePair,
  onToggleAiSupport,
  onToggleAutonomous,
  onOpenParams,
  onOpenDrawer,
  onToggleMobileWatchlist,
  onToggleMobileAction,
}: {
  config: PersonalConfig;
  allPairs: { symbol: string; display_name: string; asset_class: string }[];
  selectedSymbol: string;
  timeframe: string;
  curPrice?: number;
  curChg: number;
  spreadPips?: number;
  decimals: number;
  activeIndicatorCount: number;
  isQuarantined?: boolean;
  onSelectSymbol: (sym: string) => void;
  onSelectTimeframe: (tf: string) => void;
  onTogglePair: (sym: string) => void;
  onToggleAiSupport: () => void;
  onToggleAutonomous: (auto: boolean) => void;
  onOpenParams: () => void;
  onOpenDrawer: (tab: "strategy" | "trades" | "settings", subTab?: "positions" | "accounts") => void;
  onToggleMobileWatchlist: () => void;
  onToggleMobileAction: () => void;
}) {
  const [pairPopoverOpen, setPairPopoverOpen] = useState(false);

  const groupedPairs = PAIR_GROUPS.map((g) => ({
    ...g,
    items: allPairs.filter((p) => g.match(String(p.asset_class || "").toUpperCase())),
  })).filter((g) => g.items.length > 0);

  return (
    <div className="shrink-0 relative z-30">
      {/* Main 48px Top Command Bar */}
      <header className="h-12 bg-[#0B0F17] border-b border-[#1E2636] px-2 sm:px-3 flex items-center justify-between gap-2">
        {/* LEFT: Mode Switch + Active Pair Pill + + Parite Popover + Live Price/Spread */}
        <div className="flex items-center gap-1.5 sm:gap-2 min-w-0">
          <nav
            aria-label="Çalışma Alanı Seçimi"
            className="h-8 p-0.5 rounded-lg bg-[#080B0F] border border-[#1E2636] flex items-center gap-0.5 shrink-0 text-[11px] font-medium"
          >
            <Link
              href="/"
              className="h-7 px-2 rounded-md text-muted hover:text-ink hover:bg-[#151C26] inline-flex items-center gap-1 whitespace-nowrap"
            >
              <Zap className="w-3 h-3 text-gold shrink-0" />
              <span className="hidden sm:inline">Pro</span>
            </Link>
            <span className="h-7 px-2 rounded-md bg-[#151C26] border border-long/40 text-long inline-flex items-center gap-1 whitespace-nowrap">
              <Gem className="w-3 h-3 shrink-0" />
              <span className="hidden md:inline">Kişisel Alan</span>
              <span className="md:hidden">Özel</span>
            </span>
          </nav>

          {/* Active Pair Selector + Quick Add Popover */}
          <div className="relative flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => setPairPopoverOpen((v) => !v)}
              data-testid="pair-popover-btn"
              className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172030] border border-[#243044] text-xs font-mono font-bold text-ink inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <span className="text-gold">{selectedSymbol}</span>
              <ChevronDown className="w-3.5 h-3.5 text-muted" />
            </button>

            <button
              type="button"
              onClick={() => setPairPopoverOpen((v) => !v)}
              title="Parite Ekle / Çıkar"
              className="hidden sm:inline-flex h-8 px-2 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-[11px] font-medium text-muted hover:text-gold items-center gap-1 whitespace-nowrap"
            >
              <Plus className="w-3 h-3" />
              <span className="hidden xl:inline">Parite</span>
            </button>

            {pairPopoverOpen && (
              <>
                <div
                  className="fixed inset-0 z-40"
                  onClick={() => setPairPopoverOpen(false)}
                />
                <div
                  data-testid="pair-popover-menu"
                  className="absolute left-0 top-10 z-50 w-[min(360px,92vw)] rounded-xl bg-[#0F141C] border border-[#253044] shadow-2xl p-3 space-y-2.5"
                >
                  <div className="flex items-center justify-between border-b border-[#1E2636] pb-2">
                    <span className="text-xs font-semibold text-gold">
                      Kişisel Pariteler ({config.enabled_pairs.length})
                    </span>
                    <span className="text-[10px] text-muted">Seç veya ekle</span>
                  </div>
                  <div className="max-h-[320px] overflow-y-auto space-y-2.5 pr-1">
                    {groupedPairs.map((grp) => (
                      <div key={grp.key} className="space-y-1">
                        <div className="text-[10px] font-mono uppercase tracking-wider text-muted">
                          {grp.title}
                        </div>
                        <div className="grid grid-cols-3 gap-1.5">
                          {grp.items.map((p) => {
                            const inList = config.enabled_pairs.includes(p.symbol);
                            const isCur = p.symbol === selectedSymbol;
                            return (
                              <div
                                key={p.symbol}
                                className={`flex items-center justify-between rounded-lg border px-2 py-1 text-[11px] font-mono ${
                                  isCur
                                    ? "bg-gold/15 border-gold text-gold font-bold"
                                    : inList
                                      ? "bg-[#151C26] border-[#2C3A52] text-ink"
                                      : "bg-[#080B0F] border-[#1A2230] text-muted"
                                }`}
                              >
                                <button
                                  type="button"
                                  onClick={() => {
                                    if (!inList) onTogglePair(p.symbol);
                                    onSelectSymbol(p.symbol);
                                    setPairPopoverOpen(false);
                                  }}
                                  className="truncate text-left flex-1"
                                >
                                  {p.symbol}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => onTogglePair(p.symbol)}
                                  title={inList ? "Listeden Çıkar" : "Listeye Ekle"}
                                  className={`ml-1 text-[10px] px-1 rounded ${
                                    inList
                                      ? "text-long hover:text-short"
                                      : "text-muted hover:text-gold"
                                  }`}
                                >
                                  {inList ? "✓" : "+"}
                                </button>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>

          {/* Live Price, Daily % & Spread (visible md+) */}
          <div className="hidden md:flex items-baseline gap-2 font-mono tabular-nums whitespace-nowrap pl-1">
            <span className="text-sm font-bold text-ink">
              {curPrice !== undefined ? curPrice.toFixed(decimals) : "—"}
            </span>
            <span className={`text-[11px] ${curChg >= 0 ? "text-long" : "text-short"}`}>
              {curChg >= 0 ? "+" : ""}
              {curChg.toFixed(2)}%
            </span>
            {spreadPips !== undefined && (
              <span className="hidden xl:inline text-[10px] px-1.5 py-0.5 rounded bg-[#080B0F] border border-[#1E2636] text-muted">
                Spread {spreadPips.toFixed(1)}p
              </span>
            )}
            {isQuarantined && (
              <span
                data-testid="topbar-quarantine-badge"
                className="hidden sm:inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-full bg-amber-500/15 border border-amber-400/50 text-amber-300 font-sans font-semibold whitespace-nowrap"
              >
                🛡️ Karantina Koruması
              </span>
            )}
          </div>
        </div>

        {/* CENTER (lg+): 6 Timeframes + Parametre & İndikatör Ekle */}
        <div className="hidden lg:flex items-center gap-2 shrink-0">
          <div className="flex items-center bg-[#080B0F] rounded-lg border border-[#1E2636] p-0.5">
            {TF_OPTIONS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => onSelectTimeframe(t.id)}
                className={`h-7 px-2 rounded-md text-[11px] font-mono whitespace-nowrap transition-colors ${
                  timeframe === t.id
                    ? "bg-[#151C26] text-gold font-bold"
                    : "text-muted hover:text-ink"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            data-testid="open-params-btn"
            onClick={onOpenParams}
            className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172030] border border-[#243044] text-[11px] font-medium text-ink inline-flex items-center gap-1.5 whitespace-nowrap transition-colors"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 text-gold shrink-0" />
            <span>Parametre &amp; İndikatör</span>
            <span className="px-1.5 py-0.2 rounded-full bg-gold/15 text-gold font-mono text-[10px] font-bold">
              {activeIndicatorCount}
            </span>
          </button>
        </div>

        {/* RIGHT: AI Support Toggle + Manuel/Otonom Switch + Drawers */}
        <div className="flex items-center gap-1.5 shrink-0">
          {/* AI Desteği Toggle Pill */}
          <button
            type="button"
            data-testid="ai-support-toggle"
            onClick={onToggleAiSupport}
            className={`h-8 px-2 sm:px-2.5 rounded-lg border text-[11px] font-semibold inline-flex items-center gap-1.5 whitespace-nowrap transition-all ${
              config.ai_support_enabled
                ? "bg-indigo-500/15 border-indigo-400/60 text-indigo-200 shadow-[0_0_12px_rgba(99,102,241,0.22)]"
                : "bg-[#0F141C] border-[#1E2636] text-muted hover:text-ink"
            }`}
          >
            <Brain
              className={`w-3.5 h-3.5 shrink-0 ${
                config.ai_support_enabled ? "text-emerald-400" : "text-muted"
              }`}
            />
            <span className="hidden sm:inline">
              AI Desteği: {config.ai_support_enabled ? "AÇIK" : "KAPALI"}
            </span>
            <span className="sm:hidden">{config.ai_support_enabled ? "AI" : "AI"}</span>
          </button>

          {/* Clean Manuel | Otonom Segmented Switch */}
          <div
            data-testid="mode-segmented-switch"
            className="h-8 p-0.5 rounded-lg bg-[#080B0F] border border-[#1E2636] inline-flex items-center shrink-0 text-[11px]"
          >
            <button
              type="button"
              onClick={() => onToggleAutonomous(false)}
              className={`h-7 px-2 rounded-md inline-flex items-center gap-1 whitespace-nowrap transition-colors ${
                !config.autonomous_mode
                  ? "bg-[#151C26] text-gold font-semibold"
                  : "text-muted hover:text-ink"
              }`}
            >
              <User className="w-3 h-3 shrink-0" />
              <span className="hidden sm:inline">Manuel</span>
            </button>
            <button
              type="button"
              onClick={() => onToggleAutonomous(true)}
              className={`h-7 px-2 rounded-md inline-flex items-center gap-1 whitespace-nowrap transition-colors ${
                config.autonomous_mode
                  ? "bg-long/20 text-long font-semibold"
                  : "text-muted hover:text-ink"
              }`}
            >
              <Moon className="w-3 h-3 shrink-0" />
              <span className="hidden sm:inline">Otonom</span>
            </button>
          </div>

          {/* Compact Action Drawers */}
          <button
            type="button"
            onClick={() => onOpenDrawer("strategy")}
            title="Strateji & Test"
            className="hidden sm:inline-flex h-8 px-2 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-[11px] text-ink items-center gap-1 whitespace-nowrap"
          >
            <BarChart3 className="w-3.5 h-3.5 text-gold shrink-0" />
            <span className="hidden xl:inline">Test</span>
          </button>

          <button
            type="button"
            data-testid="open-broker-drawer-btn"
            onClick={() => onOpenDrawer("trades", "accounts")}
            title="Borsa API & İşlemler"
            className="h-8 px-2 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-[11px] text-ink inline-flex items-center gap-1 whitespace-nowrap"
          >
            <Briefcase className="w-3.5 h-3.5 text-long shrink-0" />
            <span className="hidden md:inline">Borsa API</span>
          </button>

          <button
            type="button"
            onClick={() => onOpenDrawer("settings")}
            title="Ayarlar"
            className="hidden sm:inline-flex h-8 w-8 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-muted hover:text-ink items-center justify-center shrink-0"
          >
            <Settings className="w-3.5 h-3.5" />
          </button>
        </div>
      </header>

      {/* Slim <lg Sub-Bar for Mobile / Magic V2 Unfolded (Keeps top bar 100% zero-overflow) */}
      <div className="flex lg:hidden h-9 bg-[#090D14] border-b border-[#1E2636] px-2 items-center justify-between gap-2 overflow-x-auto no-scrollbar">
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={onToggleMobileWatchlist}
            className="h-7 px-2 rounded bg-[#111824] border border-[#1E2636] text-[11px] text-ink inline-flex items-center gap-1 whitespace-nowrap"
          >
            <ListTree className="w-3.5 h-3.5 text-gold" />
            <span>Pariteler</span>
          </button>
          <span className="md:hidden font-mono text-xs font-bold tabular-nums text-ink whitespace-nowrap">
            {curPrice !== undefined ? curPrice.toFixed(decimals) : "—"}
          </span>
        </div>

        <div className="flex items-center bg-[#080B0F] rounded border border-[#1E2636] p-0.5 shrink-0">
          {TF_OPTIONS.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => onSelectTimeframe(t.id)}
              className={`px-1.5 py-0.5 rounded text-[10px] font-mono whitespace-nowrap ${
                timeframe === t.id ? "bg-[#151C26] text-gold font-bold" : "text-muted"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={onOpenParams}
            className="h-7 px-2 rounded bg-[#111824] border border-[#1E2636] text-[11px] text-gold inline-flex items-center gap-1 whitespace-nowrap"
          >
            <SlidersHorizontal className="w-3 h-3" />
            <span>({activeIndicatorCount})</span>
          </button>
          <button
            type="button"
            onClick={onToggleMobileAction}
            className="h-7 px-2 rounded bg-gold/15 border border-gold/50 text-[11px] font-semibold text-gold whitespace-nowrap"
          >
            İşlem / AI
          </button>
        </div>
      </div>
    </div>
  );
}
