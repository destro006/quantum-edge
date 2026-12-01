"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import {
  BarChart3,
  Brain,
  Briefcase,
  ChevronDown,
  Columns2,
  Download,
  Gem,
  ListTree,
  Moon,
  PlugZap,
  Plus,
  Search,
  Settings,
  ShieldAlert,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Target,
  User,
  X,
  Zap,
} from "lucide-react";
import { openMobileAppSettings } from "@/components/mobile/MobileAppSettingsSheet";
import { AIAutopilotMasterButton } from "@/components/autopilot/AIAutopilotDock";
import { SizeDisplayToggle } from "@/components/MT5LotPicker";
import { WorkspaceSwitcher } from "@/components/WorkspaceSwitcher";
import { PersonalViewMenu } from "@/components/personal/PersonalViewMenu";
import { openQuantumSpecialist } from "@/lib/assistantApi";
import { openRightSideAiAutopilotTab } from "@/lib/autopilotApi";
import type { PersonalConfig } from "@/lib/personalApi";

const TF_OPTIONS = [
  { id: "1m", label: "1dk" },
  { id: "5m", label: "5dk" },
  { id: "10m", label: "10dk" },
  { id: "15m", label: "15dk" },
  { id: "30m", label: "30dk" },
  { id: "1h", label: "1sa" },
  { id: "4h", label: "4sa" },
  { id: "1d", label: "1gün" },
];

const FOLDABLE_TF_OPTIONS = TF_OPTIONS;

const PAIR_GROUPS: { key: string; title: string; match: (ac: string) => boolean }[] = [
  { key: "CRYPTO", title: "Kripto", match: (c) => c === "CRYPTO" },
  { key: "METAL", title: "Emtia", match: (c) => c === "COMMODITIES" || c === "COMMODITY" || c === "METALS" || c === "METAL" },
  { key: "FOREX", title: "Forex", match: (c) => c === "FOREX" },
  { key: "INDEX", title: "Endeks", match: (c) => c === "INDEX" || c === "INDICES" },
];
// Anything the groups above do not cover still appears, so every pair of the 80-pair pool can be picked
PAIR_GROUPS.push({
  key: "OTHER",
  title: "Diğer",
  match: (c) => !PAIR_GROUPS.slice(0, 4).some((g) => g.match(c)),
});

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
  feedStatus,
  reopensAtTr,
  isQuarantined = false,
  isFoldableUnfolded = false,
  liveBrokerConnected = false,
  liveBalanceUsd = 0,
  killSwitchActive = false,
  onSelectSymbol,
  onSelectTimeframe,
  onTogglePair,
  onToggleAiSupport,
  onToggleAutonomous,
  onOpenParams,
  onOpenBuySellModal,
  onOpenDrawer,
  onToggleMobileWatchlist,
  onToggleMobileAction,
  foldableSplitOpen = true,
  onToggleFoldableSplit,
  showSubBar = true,
  showSubBarTimeframes = true,
  landscapePhone = false,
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
  feedStatus?: string;
  reopensAtTr?: string;
  isQuarantined?: boolean;
  isFoldableUnfolded?: boolean;
  liveBrokerConnected?: boolean;
  liveBalanceUsd?: number;
  killSwitchActive?: boolean;
  onSelectSymbol: (sym: string) => void;
  onSelectTimeframe: (tf: string) => void;
  onTogglePair: (sym: string) => void;
  onToggleAiSupport: () => void;
  onToggleAutonomous: (auto: boolean) => void;
  onOpenParams: () => void;
  onOpenBuySellModal: () => void;
  onOpenDrawer: (tab: "strategy" | "trades" | "settings", subTab?: "positions" | "accounts") => void;
  onToggleMobileWatchlist: () => void;
  onToggleMobileAction: () => void;
  foldableSplitOpen?: boolean;
  onToggleFoldableSplit?: () => void;
  /** Second tool row (timeframes, BUY/SELL, indicators) — a Personal "Görünüm" choice */
  showSubBar?: boolean;
  /** Hidden when the chart's own timeframe strip is visible, so the selector never appears twice */
  showSubBarTimeframes?: boolean;
  /** Phone held sideways: both header rows sit on one line */
  landscapePhone?: boolean;
}) {
  const [pairPopoverOpen, setPairPopoverOpen] = useState(false);
  const [pairQuery, setPairQuery] = useState("");
  const [activeCategory, setActiveCategory] = useState<string>("ALL");

  const groupedPairs = useMemo(() => {
    const q = pairQuery.trim().toLowerCase();
    return PAIR_GROUPS.filter((g) => activeCategory === "ALL" || g.key === activeCategory)
      .map((g) => ({
        ...g,
        items: allPairs.filter(
          (p) =>
            g.match(String(p.asset_class || "").toUpperCase()) &&
            (!q || p.symbol.toLowerCase().includes(q) || p.display_name.toLowerCase().includes(q))
        ),
      }))
      .filter((g) => g.items.length > 0);
  }, [allPairs, pairQuery, activeCategory]);

  const showBuySell = config.show_buy_sell_signals ?? config.show_past_markers ?? true;
  const aiSigMode = Boolean(config.buy_sell_ai_mode);

  const renderPairPopover = () => {
    if (!pairPopoverOpen) return null;
    return (
      <>
        <div
          className="fixed inset-0 z-40 bg-black/50 sm:bg-transparent"
          onClick={() => setPairPopoverOpen(false)}
        />
        <div
          data-testid="pair-popover-menu"
          className="fixed inset-x-3 top-[calc(var(--qe-safe-top)+88px)] sm:absolute sm:inset-x-auto sm:left-0 sm:top-10 z-50 sm:w-[360px] max-h-[72dvh] rounded-2xl bg-[#0F141C] border border-[#253044] shadow-2xl p-3 flex flex-col gap-2.5 overflow-hidden"
        >
          <div className="flex items-center justify-between border-b border-[#1E2636] pb-2 shrink-0">
            <span className="text-xs font-semibold text-gold">
              Kişisel Pariteler ({config.enabled_pairs.length})
            </span>
            <button
              type="button"
              onClick={() => setPairPopoverOpen(false)}
              className="p-1 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
              aria-label="Kapat"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="relative shrink-0">
            <Search className="w-3.5 h-3.5 text-muted absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              value={pairQuery}
              onChange={(e) => setPairQuery(e.target.value)}
              placeholder="Parite ara (XAU, BTC, EUR...)"
              className="w-full h-8 pl-8 pr-2.5 rounded-lg bg-[#080B0F] border border-[#1E2636] text-xs font-mono text-ink placeholder:text-muted outline-none focus:border-gold/60"
            />
          </div>

          <div className="flex items-center gap-1 overflow-x-auto no-scrollbar shrink-0">
            {[
              { key: "ALL", title: "Tümü" },
              ...PAIR_GROUPS.map((g) => ({ key: g.key, title: g.title })),
            ].map((cat) => (
              <button
                key={cat.key}
                type="button"
                onClick={() => setActiveCategory(cat.key)}
                className={`px-2 py-1 rounded-lg text-[10px] font-mono whitespace-nowrap border ${
                  activeCategory === cat.key
                    ? "bg-gold/15 border-gold/60 text-gold font-semibold"
                    : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
                }`}
              >
                {cat.title}
              </button>
            ))}
          </div>

          <div className="flex-1 overflow-y-auto space-y-2.5 pr-0.5">
            {groupedPairs.map((grp) => (
              <div key={grp.key} className="space-y-1">
                <div className="text-[10px] font-mono uppercase tracking-wider text-muted">
                  {grp.title}
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
                  {grp.items.map((p) => {
                    const inList = config.enabled_pairs.includes(p.symbol);
                    const isCur = p.symbol === selectedSymbol;
                    return (
                      <div
                        key={p.symbol}
                        className={`flex items-center justify-between rounded-lg border px-2 py-1.5 text-[11px] font-mono ${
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
                          className={`ml-1 text-xs px-1 rounded ${
                            inList ? "text-long hover:text-short" : "text-muted hover:text-gold"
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
    );
  };

  return (
    <div className="shrink-0 relative z-30">
      {/* Main Top Command Bar: Clean 2-Row Mobile/Foldable (< lg) & Single-Row Desktop (lg+) */}
      <header
        data-testid={isFoldableUnfolded ? "foldable-ozel-single-topbar" : "ozel-topbar"}
        className="bg-[#0B0F17] border-b border-[#1E2636] px-2 sm:px-3 py-1.5 lg:py-0 lg:h-12 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-1.5"
      >
        {/* MOBILE & FOLDABLE (< lg / < 1024px): Clean Zero-Collision 2-Row Header Grid */}
        <div className={`lg:hidden flex gap-1.5 w-full min-w-0 ${landscapePhone ? "flex-row-reverse items-center" : "flex-col"}`}>
          {/* Row 1: Workspace Switcher (Left) + Live Balance / Broker Badge & Settings (Right) */}
          <div className={`flex items-center justify-between gap-1.5 min-w-0 ${landscapePhone ? "flex-1" : "w-full"}`}>
            <WorkspaceSwitcher active="personal" symbol={selectedSymbol} timeframe={timeframe} />

            <div className="flex items-center gap-1 shrink-0">
              {killSwitchActive && (
                <span
                  data-testid="ozel-kill-switch-badge-mobile"
                  className="h-8 px-2 rounded-lg bg-short/25 border border-short text-[10px] font-bold text-short inline-flex items-center gap-1 shrink-0 whitespace-nowrap animate-pulse motion-reduce:animate-none"
                >
                  <ShieldAlert className="w-3 h-3 shrink-0" />
                  <span>🛑</span>
                </span>
              )}

              <button
                type="button"
                data-testid="open-broker-drawer-btn-mobile"
                onClick={() => onOpenDrawer("trades", "accounts")}
                className={`h-8 px-2.5 rounded-lg border text-[11px] font-mono font-semibold inline-flex items-center gap-1 shrink-0 whitespace-nowrap ${
                  liveBrokerConnected
                    ? "bg-long/15 border-long/50 text-long"
                    : "bg-[#111824] border-[#243044] text-gold"
                }`}
              >
                {liveBrokerConnected ? (
                  <>
                    <PlugZap className="w-3 h-3 text-long shrink-0" />
                    <span>
                      ${liveBalanceUsd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                    </span>
                  </>
                ) : (
                  <>
                    <Briefcase className="w-3 h-3 text-gold shrink-0" />
                    <span>Borsa Bağla</span>
                  </>
                )}
              </button>

              {isFoldableUnfolded && onToggleFoldableSplit && (
                <button
                  type="button"
                  data-testid="ozel-foldable-split-toggle"
                  onClick={onToggleFoldableSplit}
                  className={`h-8 px-2 rounded-lg border text-[11px] font-semibold inline-flex items-center gap-1 shrink-0 whitespace-nowrap ${
                    foldableSplitOpen
                      ? "bg-[#151C28] border-gold/60 text-gold"
                      : "bg-[#111824] border-[#243044] text-ink"
                  }`}
                >
                  <Columns2 className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">{foldableSplitOpen ? "Tam Grafik" : "2-Panel"}</span>
                </button>
              )}

              <button
                type="button"
                onClick={() => onOpenDrawer("settings")}
                aria-label="Kişisel Alan Ayarları"
                className="h-8 w-8 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-muted hover:text-ink inline-flex items-center justify-center shrink-0"
              >
                <Settings className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Row 2: Symbol Selector Pill (Left, max-w-[48%] truncate) + Compact AI Autopilot Pill (Right) */}
          <div className={`flex items-center justify-between gap-1.5 min-w-0 ${landscapePhone ? "flex-1" : "w-full"}`}>
            <div className="relative flex items-center gap-1.5 min-w-0 max-w-[48%]">
              <button
                type="button"
                onClick={() => setPairPopoverOpen((v) => !v)}
                data-testid="pair-popover-btn-mobile"
                data-ai-target="ozel-pair-selector"
                className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172030] border border-[#243044] text-xs font-mono font-bold text-ink inline-flex items-center gap-1.5 min-w-0 max-w-full"
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                    feedStatus === "MARKET_CLOSED" ? "bg-indigo-300" : "bg-long"
                  }`}
                />
                <span className="text-gold truncate">{selectedSymbol}</span>
                <ChevronDown className="w-3 h-3 text-muted shrink-0" />
              </button>
              {renderPairPopover()}
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <PersonalViewMenu landscapePhone={landscapePhone} />
              <AIAutopilotMasterButton
                scope="PERSONAL"
                symbol={selectedSymbol}
                timeframe={timeframe}
                compact
                onOpenDock={() => {
                  if (isFoldableUnfolded && !foldableSplitOpen) {
                    onToggleFoldableSplit?.();
                  } else {
                    onToggleMobileAction();
                  }
                  openRightSideAiAutopilotTab("PERSONAL");
                }}
              />
            </div>
          </div>
        </div>

        {/* DESKTOP (lg+ / >= 1024px): Single-Row Institutional Header */}
        <div className="hidden lg:flex items-center justify-between gap-2 w-full min-w-0">
          {/* LEFT: Unified 3-Tab Workspace Switcher + Active Pair Pill + Live Price/Spread */}
          <div className="flex items-center gap-2 min-w-0">
            <WorkspaceSwitcher active="personal" symbol={selectedSymbol} timeframe={timeframe} />

            <div className="relative flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => setPairPopoverOpen((v) => !v)}
                data-testid="pair-popover-btn"
                data-ai-target="ozel-pair-selector"
                className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172030] border border-[#243044] text-xs font-mono font-bold text-ink inline-flex items-center gap-1 whitespace-nowrap"
              >
                <span className="text-gold">{selectedSymbol}</span>
                <ChevronDown className="w-3 h-3 text-muted" />
              </button>

              <button
                type="button"
                onClick={() => setPairPopoverOpen((v) => !v)}
                title="Parite Ekle / Çıkar"
                className="hidden 2xl:inline-flex h-8 px-2 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-[11px] font-medium text-muted hover:text-gold items-center gap-1 whitespace-nowrap"
              >
                <Plus className="w-3 h-3" />
                <span>Parite</span>
              </button>

              {renderPairPopover()}
            </div>

            <div className="flex items-baseline gap-2 font-mono tabular-nums whitespace-nowrap pl-1">
              <span className="text-sm font-bold text-ink">
                {curPrice !== undefined ? curPrice.toFixed(decimals) : "—"}
              </span>
              <span className={`text-[11px] ${curChg >= 0 ? "text-long" : "text-short"}`}>
                {curChg >= 0 ? "+" : ""}
                {curChg.toFixed(2)}%
              </span>
              {spreadPips !== undefined && (
                <span className="hidden 2xl:inline text-[10px] px-1.5 py-0.5 rounded bg-[#080B0F] border border-[#1E2636] text-muted">
                  Spread {spreadPips.toFixed(1)}p
                </span>
              )}
              {feedStatus === "MARKET_CLOSED" ? (
                <span
                  data-testid="ozel-topbar-market-closed-badge"
                  title={`Hafta sonu tatili${reopensAtTr ? ` — Açılış: ${reopensAtTr}` : ""}`}
                  className="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-full bg-indigo-500/15 border border-indigo-400/45 text-indigo-200 font-sans font-semibold whitespace-nowrap"
                >
                  🌙 Piyasa Kapalı
                </span>
              ) : feedStatus === "DELAYED" ? (
                <span className="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-full bg-amber-500/15 border border-amber-400/45 text-amber-300 font-sans font-semibold whitespace-nowrap">
                  ⚠️ Yedek Akış
                </span>
              ) : (
                <span className="hidden xl:inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-full bg-long/10 border border-long/40 text-long font-mono font-semibold whitespace-nowrap">
                  <span className="w-1.5 h-1.5 rounded-full bg-long" />
                  <span>CANLI</span>
                </span>
              )}
            </div>
          </div>

          {/* CENTER (lg+): 6 Timeframes + 🎯 BUY/SELL + Parametre & İndikatör */}
          <div className="flex items-center gap-2 shrink-0">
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
              data-testid="open-buy-sell-modal-btn"
              onClick={onOpenBuySellModal}
              className={`h-8 px-2.5 rounded-lg border text-[11px] font-bold inline-flex items-center gap-1.5 whitespace-nowrap transition-all ${
                aiSigMode
                  ? "bg-emerald-500/20 border-emerald-400/65 text-emerald-300 shadow-[0_0_12px_rgba(16,185,129,0.2)]"
                  : showBuySell
                    ? "bg-gold/15 border-gold/55 text-gold"
                    : "bg-[#111824] border-[#243044] text-muted"
              }`}
            >
              <Target className="w-3.5 h-3.5 shrink-0" />
              <span>BUY/SELL</span>
              {aiSigMode && <span className="text-[10px] text-gold">✨AI</span>}
            </button>

            <button
              type="button"
              data-testid="open-params-btn"
              data-ai-target="ozel-param-btn"
              onClick={onOpenParams}
              className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172030] border border-[#243044] text-[11px] font-medium text-ink inline-flex items-center gap-1.5 whitespace-nowrap transition-colors"
            >
              <SlidersHorizontal className="w-3.5 h-3.5 text-gold shrink-0" />
              <span className="hidden xl:inline">İndikatör</span>
              <span className="px-1.5 py-0.2 rounded-full bg-gold/15 text-gold font-mono text-[10px] font-bold">
                {activeIndicatorCount}
              </span>
            </button>
          </div>

          {/* RIGHT (lg+): AI Autopilot + AI Support + Broker + Settings */}
          <div className="flex items-center gap-1.5 shrink-0">
            <div className="hidden 2xl:block">
              <SizeDisplayToggle compact />
            </div>
            <button
              type="button"
              data-testid="open-specialist-btn"
              onClick={() => openQuantumSpecialist()}
              title="Quantum Uzman (Ctrl+K)"
              aria-label="Quantum Uzman"
              className="h-8 px-2.5 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-[11px] font-semibold text-gold inline-flex items-center gap-1 whitespace-nowrap transition-colors"
            >
              <Sparkles className="w-3.5 h-3.5 shrink-0" />
              <span className="hidden xl:inline">Uzman</span>
            </button>

            <AIAutopilotMasterButton
              scope="PERSONAL"
              symbol={selectedSymbol}
              timeframe={timeframe}
              compact
              onOpenDock={() => openRightSideAiAutopilotTab("PERSONAL")}
            />

            <button
              type="button"
              data-testid="ai-support-toggle"
              onClick={onToggleAiSupport}
              className={`hidden xl:inline-flex h-8 px-2.5 rounded-lg border text-[11px] font-semibold items-center gap-1 whitespace-nowrap transition-all ${
                config.ai_support_enabled
                  ? "bg-indigo-500/15 border-indigo-400/60 text-indigo-200"
                  : "bg-[#0F141C] border-[#1E2636] text-muted hover:text-ink"
              }`}
            >
              <Brain
                className={`w-3.5 h-3.5 shrink-0 ${
                  config.ai_support_enabled ? "text-emerald-400" : "text-muted"
                }`}
              />
              <span>AI: {config.ai_support_enabled ? "AÇIK" : "KAPALI"}</span>
            </button>

            {killSwitchActive && (
              <span
                data-testid="ozel-kill-switch-badge"
                className="h-8 px-2 rounded-lg bg-short/25 border border-short text-[11px] font-bold text-short inline-flex items-center gap-1 shrink-0 whitespace-nowrap animate-pulse motion-reduce:animate-none"
              >
                <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                <span>🛑 ACİL DURDUR</span>
              </span>
            )}

            <button
              type="button"
              data-testid="open-broker-drawer-btn"
              onClick={() => onOpenDrawer("trades", "accounts")}
              aria-label="Borsa API"
              className={`h-8 px-2.5 rounded-lg border text-[11px] inline-flex items-center justify-center gap-1 shrink-0 whitespace-nowrap ${
                liveBrokerConnected
                  ? "bg-long/15 border-long/50 text-long font-mono font-semibold"
                  : "bg-[#0F141C] hover:bg-[#172030] border-[#1E2636] text-ink"
              }`}
            >
              {liveBrokerConnected ? (
                <>
                  <PlugZap className="w-3.5 h-3.5 text-long shrink-0" />
                  <span>
                    🟢 ${liveBalanceUsd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                  </span>
                </>
              ) : (
                <>
                  <Briefcase className="w-3.5 h-3.5 text-gold shrink-0" />
                  <span className="hidden xl:inline">🔌 Gerçek Borsa Bağla</span>
                  <span className="xl:hidden">Borsa</span>
                </>
              )}
            </button>

            <PersonalViewMenu />
            <button
              type="button"
              data-testid="open-settings-drawer-btn"
              onClick={() => onOpenDrawer("settings")}
              title="Ayarlar"
              aria-label="Kişisel Alan Ayarları"
              className="h-8 w-8 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-muted hover:text-ink inline-flex items-center justify-center shrink-0"
            >
              <Settings className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* Slim <lg Sub-Bar for Compact Phones (<700px) */}
      <div className={`${showSubBar ? "flex" : "hidden"} lg:hidden h-9 bg-[#090D14] border-b border-[#1E2636] px-2 items-center justify-between gap-1.5 overflow-x-auto no-scrollbar`}>
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={onToggleMobileWatchlist}
            className="h-7 px-2 rounded-lg bg-[#111824] border border-[#1E2636] text-[11px] text-ink inline-flex items-center gap-1 whitespace-nowrap"
          >
            <ListTree className="w-3.5 h-3.5 text-gold" />
          </button>
          <span className="md:hidden font-mono text-xs font-bold tabular-nums text-ink whitespace-nowrap">
            {curPrice !== undefined ? curPrice.toFixed(decimals) : "—"}
          </span>
        </div>

        <div className={`${showSubBarTimeframes ? "flex" : "hidden"} items-center bg-[#080B0F] rounded-lg border border-[#1E2636] p-0.5 shrink-0`}>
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
            data-testid="open-buy-sell-mobile-btn"
            onClick={onOpenBuySellModal}
            className={`h-7 px-2 rounded-lg border text-[10px] font-bold inline-flex items-center gap-1 whitespace-nowrap ${
              aiSigMode
                ? "bg-emerald-500/20 border-emerald-400/60 text-emerald-300"
                : showBuySell
                  ? "bg-gold/15 border-gold/55 text-gold"
                  : "bg-[#111824] border-[#1E2636] text-muted"
            }`}
          >
            <Target className="w-3 h-3" />
            <span>{aiSigMode ? "AI BUY/SELL" : "BUY/SELL"}</span>
          </button>

          <button
            type="button"
            data-testid="open-specialist-mobile-btn"
            onClick={() => openQuantumSpecialist()}
            aria-label="Quantum Uzman"
            className="sm:hidden h-7 px-2 rounded-lg bg-gold/15 border border-gold/50 text-[11px] font-semibold text-gold inline-flex items-center gap-1 whitespace-nowrap"
          >
            <Sparkles className="w-3 h-3" />
          </button>
          <button
            type="button"
            data-ai-target="ozel-param-btn"
            onClick={onOpenParams}
            aria-label="Parametre ve İndikatörler"
            className="h-7 px-1.5 rounded-lg bg-[#111824] border border-[#1E2636] text-[10px] text-gold inline-flex items-center gap-0.5 whitespace-nowrap"
          >
            <SlidersHorizontal className="w-3 h-3" />
            <span>{activeIndicatorCount}</span>
          </button>
          <button
            type="button"
            onClick={onToggleMobileAction}
            className="hidden sm:inline-flex h-7 px-2 rounded-lg bg-gold/15 border border-gold/50 text-[11px] font-semibold text-gold items-center whitespace-nowrap"
          >
            İşlem / AI
          </button>
        </div>
      </div>
    </div>
  );
}
