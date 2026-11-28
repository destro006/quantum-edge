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
import { openQuantumSpecialist } from "@/lib/assistantApi";
import { openRightSideAiAutopilotTab } from "@/lib/autopilotApi";
import type { PersonalConfig } from "@/lib/personalApi";

const TF_OPTIONS = [
  { id: "1m", label: "1D" },
  { id: "5m", label: "5D" },
  { id: "15m", label: "15D" },
  { id: "1h", label: "1S" },
  { id: "4h", label: "4S" },
  { id: "1d", label: "1G" },
];

const FOLDABLE_TF_OPTIONS = TF_OPTIONS.slice(0, 5);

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
          className="fixed inset-x-3 top-[calc(var(--qe-safe-top)+52px)] sm:absolute sm:inset-x-auto sm:left-0 sm:top-11 z-50 sm:w-[360px] max-h-[75dvh] rounded-2xl bg-[#0F141C] border border-[#253044] shadow-2xl p-3 flex flex-col gap-2.5 overflow-hidden"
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

  // HONOR MAGIC V2 / UNFOLDED FOLDABLE BESPOKE SINGLE-ROW HEADER (700px–1120px)
  if (isFoldableUnfolded) {
    return (
      <header
        data-testid="foldable-ozel-single-topbar"
        className="h-12 shrink-0 relative z-30 bg-[#0B0F17] border-b border-[#1E2636] px-2.5 flex items-center justify-between gap-2 select-none"
      >
        {/* LEFT: Unified 3-Tab Workspace Switcher + Pair Selector + Live Price */}
        <div className="flex items-center gap-2 min-w-0">
          <WorkspaceSwitcher active="personal" symbol={selectedSymbol} timeframe={timeframe} />

          <div className="relative shrink-0">
            <button
              type="button"
              onClick={() => setPairPopoverOpen((v) => !v)}
              data-testid="pair-popover-btn"
              data-ai-target="ozel-pair-selector"
              className="h-9 px-2.5 rounded-xl bg-[#111824] hover:bg-[#172030] border border-[#243044] text-xs font-mono font-bold text-gold inline-flex items-center gap-1 whitespace-nowrap"
            >
              <span>{selectedSymbol}</span>
              <ChevronDown className="w-3.5 h-3.5 text-muted" />
            </button>
            {renderPairPopover()}
          </div>

          <div className="hidden min-[880px]:flex items-baseline gap-1.5 font-mono tabular-nums whitespace-nowrap">
            <span className="text-sm font-bold text-ink">
              {curPrice !== undefined ? curPrice.toFixed(decimals) : "—"}
            </span>
            <span className={`text-[11px] ${curChg >= 0 ? "text-long" : "text-short"}`}>
              {curChg >= 0 ? "+" : ""}
              {curChg.toFixed(2)}%
            </span>
          </div>
        </div>

        {/* CENTER: Clean Timeframes + Dedicated BUY/SELL Button */}
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="flex items-center bg-[#080B0F] rounded-xl border border-[#1E2636] p-0.5">
            {FOLDABLE_TF_OPTIONS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => onSelectTimeframe(t.id)}
                className={`h-8 px-2 rounded-lg text-[11px] font-mono whitespace-nowrap transition-colors ${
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
            className={`h-9 px-2.5 rounded-xl border text-xs font-bold inline-flex items-center gap-1.5 whitespace-nowrap transition-all ${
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
        </div>

        {/* RIGHT: Honest Live Balance + Size Toggle + Indicators + Specialist + Full Chart / 2-Pane Switch */}
        <div className="flex items-center gap-1.5 shrink-0">
          {killSwitchActive && (
            <span
              data-testid="ozel-kill-switch-badge"
              className="h-9 px-2 rounded-xl bg-short/25 border border-short text-[11px] font-bold text-short inline-flex items-center gap-1 whitespace-nowrap animate-pulse motion-reduce:animate-none"
            >
              <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
              <span>🛑 ACİL DURDUR</span>
            </span>
          )}
          <AIAutopilotMasterButton
            scope="PERSONAL"
            symbol={selectedSymbol}
            timeframe={timeframe}
            compact
            onOpenDock={() => {
              if (!foldableSplitOpen) onToggleFoldableSplit?.();
              openRightSideAiAutopilotTab("PERSONAL");
            }}
          />
          <button
            type="button"
            data-testid="ozel-live-balance-badge"
            onClick={() => onOpenDrawer("trades", "accounts")}
            className={`h-9 px-2.5 rounded-xl border text-[11px] font-mono font-semibold inline-flex items-center gap-1 whitespace-nowrap ${
              liveBrokerConnected
                ? "bg-long/15 border-long/50 text-long"
                : "bg-[#111824] border-[#243044] text-gold hover:border-gold/60"
            }`}
          >
            <PlugZap className="w-3.5 h-3.5 shrink-0" />
            <span>
              {liveBrokerConnected
                ? `🟢 Gerçek Bakiye: $${liveBalanceUsd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
                : "🔌 Gerçek Borsa Bağla"}
            </span>
          </button>
          <div className="hidden min-[960px]:block">
            <SizeDisplayToggle compact />
          </div>
          <button
            type="button"
            data-ai-target="ozel-param-btn"
            onClick={onOpenParams}
            title="İndikatör & Parametreler"
            className="h-9 px-2 rounded-xl bg-[#111824] hover:bg-[#172030] border border-[#243044] text-xs font-mono text-gold inline-flex items-center gap-1 whitespace-nowrap"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>{activeIndicatorCount}</span>
          </button>

          <button
            type="button"
            data-testid="open-specialist-btn"
            onClick={() => openQuantumSpecialist()}
            title="Quantum Uzman"
            className="h-9 px-2 rounded-xl bg-gold/15 hover:bg-gold/25 border border-gold/50 text-xs font-semibold text-gold inline-flex items-center gap-1 whitespace-nowrap"
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0" />
            <span className="hidden min-[900px]:inline">Uzman</span>
          </button>

          {onToggleFoldableSplit && (
            <button
              type="button"
              data-testid="ozel-foldable-split-toggle"
              onClick={onToggleFoldableSplit}
              className={`h-9 px-2.5 rounded-xl border text-xs font-semibold inline-flex items-center gap-1 whitespace-nowrap ${
                foldableSplitOpen
                  ? "bg-[#151C28] border-gold/60 text-gold"
                  : "bg-[#111824] border-[#243044] text-ink"
              }`}
            >
              <Columns2 className="w-3.5 h-3.5" />
              <span>{foldableSplitOpen ? "Tam Grafik" : "2-Panel"}</span>
            </button>
          )}
        </div>
      </header>
    );
  }

  return (
    <div className="shrink-0 relative z-30">
      {/* Main Top Command Bar */}
      <header className="h-11 sm:h-12 bg-[#0B0F17] border-b border-[#1E2636] px-2 sm:px-3 flex items-center justify-between gap-1 sm:gap-2 overflow-hidden">
        {/* LEFT: Unified 3-Tab Workspace Switcher + Active Pair Pill + Live Price/Spread */}
        <div className="flex items-center gap-1 sm:gap-2 min-w-0">
          <WorkspaceSwitcher active="personal" symbol={selectedSymbol} timeframe={timeframe} />

          {/* Active Pair Selector + Non-Overflowing Centered Mobile Sheet */}
          <div className="relative flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => setPairPopoverOpen((v) => !v)}
              data-testid="pair-popover-btn"
              data-ai-target="ozel-pair-selector"
              className="h-8 px-2 sm:px-2.5 rounded-lg bg-[#111824] hover:bg-[#172030] border border-[#243044] text-[11px] sm:text-xs font-mono font-bold text-ink inline-flex items-center gap-0.5 sm:gap-1 whitespace-nowrap"
            >
              <span className="text-gold">{selectedSymbol}</span>
              <ChevronDown className="w-3 h-3 text-muted" />
            </button>

            <button
              type="button"
              onClick={() => setPairPopoverOpen((v) => !v)}
              title="Parite Ekle / Çıkar"
              className="hidden xl:inline-flex h-8 px-2 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-[11px] font-medium text-muted hover:text-gold items-center gap-1 whitespace-nowrap"
            >
              <Plus className="w-3 h-3" />
              <span>Parite</span>
            </button>

            {renderPairPopover()}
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

        {/* CENTER (lg+): 6 Timeframes + 🎯 BUY/SELL + Parametre & İndikatör */}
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
            <span>İndikatör</span>
            <span className="px-1.5 py-0.2 rounded-full bg-gold/15 text-gold font-mono text-[10px] font-bold">
              {activeIndicatorCount}
            </span>
          </button>
        </div>

        {/* RIGHT: Size Toggle + AI Support Toggle + Manuel/Otonom Switch + Strategy/Broker/Settings Drawers */}
        <div className="flex items-center gap-1 sm:gap-1.5 shrink-0">
          <div className="hidden xl:block">
            <SizeDisplayToggle compact />
          </div>
          <button
            type="button"
            data-testid="open-specialist-btn"
            onClick={() => openQuantumSpecialist()}
            title="Quantum Uzman (Ctrl+K)"
            aria-label="Quantum Uzman"
            className="hidden sm:inline-flex h-8 px-2.5 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-[11px] font-semibold text-gold items-center gap-1 whitespace-nowrap transition-colors"
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0" />
            <span className="hidden xl:inline">Uzman</span>
          </button>

          <AIAutopilotMasterButton
            scope="PERSONAL"
            symbol={selectedSymbol}
            timeframe={timeframe}
            compact
            onOpenDock={() => {
              if (typeof window !== "undefined" && window.innerWidth < 1024) {
                onToggleMobileAction();
              }
              openRightSideAiAutopilotTab("PERSONAL");
            }}
          />

          <button
            type="button"
            data-testid="ai-support-toggle"
            onClick={onToggleAiSupport}
            className={`h-7 sm:h-8 px-1.5 sm:px-2.5 rounded-lg border text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap transition-all ${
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
          </button>

          <div
            data-testid="mode-segmented-switch"
            data-ai-target="ozel-autonomous-switch"
            className="hidden sm:inline-flex h-8 p-0.5 rounded-lg bg-[#080B0F] border border-[#1E2636] items-center shrink-0 text-[11px]"
          >
            <button
              type="button"
              onClick={() => onToggleAutonomous(false)}
              title="Manuel Mod"
              className={`h-7 px-2 rounded-md inline-flex items-center gap-1 whitespace-nowrap transition-colors ${
                !config.autonomous_mode
                  ? "bg-[#151C26] text-gold font-semibold"
                  : "text-muted hover:text-ink"
              }`}
            >
              <User className="w-3 h-3 shrink-0" />
              <span className="hidden md:inline">Manuel</span>
            </button>
            <button
              type="button"
              onClick={() => onToggleAutonomous(true)}
              title="Otonom Mod"
              className={`h-7 px-2 rounded-md inline-flex items-center gap-1 whitespace-nowrap transition-colors ${
                config.autonomous_mode
                  ? "bg-long/20 text-long font-semibold"
                  : "text-muted hover:text-ink"
              }`}
            >
              <Moon className="w-3 h-3 shrink-0" />
              <span className="hidden md:inline">Otonom</span>
            </button>
          </div>

          {killSwitchActive && (
            <span
              data-testid="ozel-kill-switch-badge"
              className="h-7 sm:h-8 px-2 rounded-lg bg-short/25 border border-short text-[10px] sm:text-[11px] font-bold text-short inline-flex items-center gap-1 shrink-0 whitespace-nowrap animate-pulse motion-reduce:animate-none"
            >
              <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
              <span className="hidden sm:inline">🛑 ACİL DURDUR AKTİF</span>
              <span className="sm:hidden">🛑 KİLİTLİ</span>
            </span>
          )}
          <button
            type="button"
            data-testid="open-broker-drawer-btn"
            onClick={() => onOpenDrawer("trades", "accounts")}
            title={
              liveBrokerConnected
                ? "Bağlı Kişisel Gerçek Borsa Cüzdan Bakiyesi"
                : "Kişisel Alan yalnızca gerçek borsa işlemleri içindir — Gerçek Borsa API bağlayın"
            }
            aria-label="Borsa API"
            className={`h-7 sm:h-8 px-1.5 sm:px-2.5 rounded-lg border text-[11px] inline-flex items-center justify-center gap-1 shrink-0 whitespace-nowrap ${
              liveBrokerConnected
                ? "bg-long/15 border-long/50 text-long font-mono font-semibold"
                : "bg-[#0F141C] hover:bg-[#172030] border-[#1E2636] text-ink"
            }`}
          >
            {liveBrokerConnected ? (
              <>
                <PlugZap className="w-3.5 h-3.5 text-long shrink-0" />
                <span className="hidden md:inline">
                  🟢 Gerçek Bakiye: $
                  {liveBalanceUsd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                </span>
                <span className="md:hidden">${liveBalanceUsd.toFixed(0)}</span>
              </>
            ) : (
              <>
                <Briefcase className="w-3.5 h-3.5 text-gold shrink-0" />
                <span className="hidden md:inline">🔌 Gerçek Borsa Bağla</span>
              </>
            )}
          </button>

          <Link
            href="/indir"
            title="Android APK İndir & QR Kurulum"
            className="hidden xl:inline-flex h-8 px-2 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-[11px] font-medium text-ink items-center gap-1 shrink-0 whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5 text-gold shrink-0" />
            <span>APK</span>
          </Link>

          <button
            type="button"
            data-testid="ozel-mobile-settings-btn"
            onClick={() => openMobileAppSettings()}
            title="Mobil & Sunucu Ayarları"
            aria-label="Mobil ve Sunucu Ayarları"
            className="hidden sm:inline-flex h-8 w-8 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-gold items-center justify-center shrink-0"
          >
            <Smartphone className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            data-testid="open-settings-drawer-btn"
            onClick={() => onOpenDrawer("settings")}
            title="Ayarlar"
            aria-label="Kişisel Alan Ayarları"
            className="h-7 w-7 sm:h-8 sm:w-8 rounded-lg bg-[#0F141C] hover:bg-[#172030] border border-[#1E2636] text-muted hover:text-ink inline-flex items-center justify-center shrink-0"
          >
            <Settings className="w-3.5 h-3.5" />
          </button>
        </div>
      </header>

      {/* Slim <lg Sub-Bar for Compact Phones (<700px) */}
      <div className="flex lg:hidden h-9 bg-[#090D14] border-b border-[#1E2636] px-2 items-center justify-between gap-1.5 overflow-x-auto no-scrollbar">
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

        <div className="flex items-center bg-[#080B0F] rounded-lg border border-[#1E2636] p-0.5 shrink-0">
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
