"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  ChevronDown,
  Columns2,
  Download,
  Gem,
  ListFilter,
  ShieldAlert,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Target,
  Wifi,
  WifiOff,
  Zap,
} from "lucide-react";
import { openMobileAppSettings, verifySecurityPinIfEnabled } from "@/components/mobile/MobileAppSettingsSheet";
import { SizeDisplayToggle } from "@/components/MT5LotPicker";
import { openQuantumSpecialist } from "@/lib/assistantApi";
import { formatBroker, formatFeedBadge } from "@/lib/i18n";
import { useTerminalStore } from "@/store/useTerminalStore";

export function TopBar({
  isFoldableUnfolded = false,
  foldablePane = "confluence",
  onSelectFoldablePane,
}: {
  isFoldableUnfolded?: boolean;
  foldablePane?: "confluence" | "watchlist" | "none";
  onSelectFoldablePane?: (pane: "confluence" | "watchlist" | "none") => void;
} = {}) {
  const {
    wsConnected,
    wsLatencyMs,
    feedStatus,
    execution,
    selectedSymbol,
    instruments,
    latestTicks,
    analysis,
    activeTab,
    compactDrawer,
    setCompactDrawer,
    lastSignalHeartbeatMs,
    locale,
    setLocale,
    updateGuardrails,
    setActiveTab,
  } = useTerminalStore();

  const [mounted, setMounted] = useState(false);
  const [nowMs, setNowMs] = useState<number>(0);
  useEffect(() => {
    setMounted(true);
    setNowMs(Date.now());
    const timer = setInterval(() => setNowMs(Date.now()), 500);
    return () => clearInterval(timer);
  }, []);

  const isTr = locale === "tr";
  const activeInst = instruments.find((i) => i.symbol === selectedSymbol);
  const liveTick = latestTicks[selectedSymbol] ?? activeInst?.tick ?? analysis?.tick;
  const dec = activeInst?.decimals ?? 2;
  const sigConf = analysis?.signal?.confidence ?? 0;
  const groups = feedStatus?.groups ?? [];
  const equity = execution?.balance?.equity ?? 100;
  const dailyPnl = execution?.balance?.daily_pnl ?? 0;
  const guardrails = execution?.guardrails;
  const killSwitch = guardrails?.kill_switch_active ?? false;
  const ageSec =
    mounted && nowMs > 0 && lastSignalHeartbeatMs > 0 ? Math.max(0.1, (nowMs - lastSignalHeartbeatMs) / 1000) : 0.1;

  const toggleKillSwitch = () => {
    if (!guardrails) return;
    if (!verifySecurityPinIfEnabled("Acil Durdur (Kill Switch)")) return;
    void updateGuardrails({ ...guardrails, kill_switch_active: !killSwitch });
  };

  const openMobileSheet = (sheet: "watchlist" | "confluence") => {
    if (activeTab !== "terminal") setActiveTab("terminal");
    setCompactDrawer(compactDrawer === sheet ? "none" : sheet);
  };

  // HONOR MAGIC V2 / UNFOLDED FOLDABLE SINGLE-ROW PRO COMMAND BAR (700px–1120px)
  if (isFoldableUnfolded) {
    return (
      <header
        data-testid="foldable-pro-single-topbar"
        className="h-12 bg-[#0B0F17] border-b border-[#1E2636] px-2.5 flex items-center justify-between gap-2 select-none shrink-0 overflow-hidden"
      >
        {/* LEFT: Ergonomic Pro | Kişisel Segmented Switcher + Pair + Live Price */}
        <div className="flex items-center gap-2 min-w-0">
          <nav
            data-testid="foldable-pro-workspace-switcher"
            aria-label={isTr ? "Çalışma Alanı Seçimi" : "Workspace Switcher"}
            className="h-9 p-0.5 rounded-xl bg-[#080B0F] border border-[#243044] flex items-center gap-0.5 shrink-0 text-xs font-semibold"
          >
            <span
              data-testid="foldable-pro-active-pill"
              className="h-8 px-3 rounded-lg bg-[#151C26] border border-gold/50 text-gold inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <Zap className="w-3.5 h-3.5 shrink-0" />
              <span>Pro</span>
            </span>
            <Link
              href="/ozel"
              data-testid="foldable-switch-to-ozel"
              className="h-8 px-3 rounded-lg text-long hover:bg-[#151C26] inline-flex items-center gap-1.5 whitespace-nowrap transition-colors"
            >
              <Gem className="w-3.5 h-3.5 shrink-0" />
              <span>Kişisel</span>
            </Link>
          </nav>

          <button
            type="button"
            data-ai-target="pro-pair-selector"
            onClick={() => openMobileSheet("watchlist")}
            className="h-9 px-2.5 rounded-xl bg-[#111824] hover:bg-[#172030] border border-[#243044] text-xs font-mono font-bold text-gold inline-flex items-center gap-1 shrink-0 whitespace-nowrap"
          >
            <span>{selectedSymbol}</span>
            <ChevronDown className="w-3.5 h-3.5 text-muted" />
          </button>

          {liveTick?.price !== undefined && (
            <div className="flex items-baseline gap-1.5 font-mono tabular-nums whitespace-nowrap">
              <span className="text-sm font-bold text-ink">{liveTick.price.toFixed(dec)}</span>
              <span
                className={`text-[11px] ${
                  (liveTick.change_24h_pct ?? 0) >= 0 ? "text-long" : "text-short"
                }`}
              >
                {(liveTick.change_24h_pct ?? 0) >= 0 ? "+" : ""}
                {(liveTick.change_24h_pct ?? 0).toFixed(2)}%
              </span>
            </div>
          )}
        </div>

        {/* CENTER: Clean 2-Pane Split Switcher (Only when on Terminal tab) */}
        {activeTab === "terminal" && onSelectFoldablePane && (
          <div className="flex items-center gap-1 bg-[#080B0F] p-0.5 rounded-xl border border-[#1E2636] shrink-0">
            <button
              type="button"
              onClick={() => onSelectFoldablePane(foldablePane === "watchlist" ? "none" : "watchlist")}
              className={`h-8 px-2.5 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap ${
                foldablePane === "watchlist" ? "bg-[#151C26] text-gold" : "text-muted hover:text-ink"
              }`}
            >
              <ListFilter className="w-3.5 h-3.5" />
              <span>{isTr ? "Pariteler" : "Pairs"}</span>
            </button>
            <button
              type="button"
              onClick={() => onSelectFoldablePane(foldablePane === "confluence" ? "none" : "confluence")}
              className={`h-8 px-2.5 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap ${
                foldablePane === "confluence" ? "bg-[#151C26] text-gold" : "text-muted hover:text-ink"
              }`}
            >
              <Target className="w-3.5 h-3.5 text-long" />
              <span>{isTr ? "Sinyal & İşlem" : "Signal"}</span>
            </button>
            <button
              type="button"
              onClick={() => onSelectFoldablePane("none")}
              className={`h-8 px-2.5 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap ${
                foldablePane === "none" ? "bg-[#151C26] text-gold" : "text-muted hover:text-ink"
              }`}
            >
              <Columns2 className="w-3.5 h-3.5" />
              <span>{isTr ? "Tam Grafik" : "Chart"}</span>
            </button>
          </div>
        )}

        {/* RIGHT: Size Toggle + Specialist + App Settings + Kill Switch */}
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="hidden min-[820px]:block">
            <SizeDisplayToggle compact />
          </div>
          <button
            type="button"
            data-testid="open-specialist-desktop-btn"
            onClick={() => openQuantumSpecialist()}
            className="h-9 px-2.5 rounded-xl bg-gold/15 hover:bg-gold/25 border border-gold/50 text-xs font-semibold text-gold inline-flex items-center gap-1 whitespace-nowrap"
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0" />
            <span>Uzman</span>
          </button>

          <button
            type="button"
            onClick={() => openMobileAppSettings()}
            title="Uygulama & Bildirim Ayarları"
            className="h-9 w-9 rounded-xl bg-[#111824] border border-[#243044] text-gold inline-flex items-center justify-center shrink-0"
          >
            <Smartphone className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={toggleKillSwitch}
            className={`h-9 px-2.5 rounded-xl border text-xs font-semibold inline-flex items-center gap-1 shrink-0 ${
              killSwitch
                ? "bg-short/20 border-short text-short"
                : "bg-[#111824] border-[#243044] text-long"
            }`}
          >
            {killSwitch ? <ShieldAlert className="w-4 h-4" /> : <ShieldCheck className="w-4 h-4" />}
          </button>
        </div>
      </header>
    );
  }

  return (
    <header className="h-11 bg-panel border-b border-hairline px-2.5 sm:px-3 flex items-center justify-between gap-2 select-none shrink-0 overflow-hidden">
      {/* MOBILE (< md): Streamlined Chart-First Header */}
      <div className="md:hidden flex items-center justify-between gap-1.5 w-full min-w-0">
        <div className="flex items-center gap-1.5 min-w-0">
          <div className="w-6 h-6 rounded bg-gold/15 border border-gold/40 flex items-center justify-center shrink-0">
            <Zap className="w-3.5 h-3.5 text-gold" />
          </div>

          <button
            type="button"
            data-testid="mobile-topbar-pair-btn"
            data-ai-target="pro-pair-selector"
            onClick={() => openMobileSheet("watchlist")}
            className="h-8 px-2 rounded-lg bg-[#111824] border border-[#243044] text-xs font-mono font-bold text-gold inline-flex items-center gap-1 shrink-0 whitespace-nowrap"
          >
            <span>{selectedSymbol}</span>
            <ChevronDown className="w-3 h-3 text-muted" />
          </button>

          {liveTick?.price !== undefined && (
            <div className="flex items-baseline gap-1 font-mono tabular-nums min-w-0 truncate">
              <span className="text-xs font-bold text-ink whitespace-nowrap">
                {liveTick.price.toFixed(dec)}
              </span>
              <span
                className={`text-[10px] whitespace-nowrap ${
                  (liveTick.change_24h_pct ?? 0) >= 0 ? "text-long" : "text-short"
                }`}
              >
                {(liveTick.change_24h_pct ?? 0) >= 0 ? "+" : ""}
                {(liveTick.change_24h_pct ?? 0).toFixed(2)}%
              </span>
            </div>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${
              wsConnected ? "bg-long animate-pulse motion-reduce:animate-none" : "bg-short"
            }`}
            title={wsConnected ? "Canlı Bağlı" : "Bağlantı Bekleniyor"}
          />

          <button
            type="button"
            data-testid="open-specialist-btn"
            onClick={() => openQuantumSpecialist()}
            title="Quantum Uzman (Sesli & Doğrudan İcra)"
            aria-label="Quantum Uzman"
            className="h-8 w-8 rounded-lg bg-gold/15 border border-gold/50 text-gold inline-flex items-center justify-center shrink-0"
          >
            <Sparkles className="w-3.5 h-3.5" />
          </button>

          <Link
            href="/ozel"
            className="h-8 px-2 rounded-lg bg-[#0F141C] border border-long/40 text-[11px] font-semibold text-long inline-flex items-center gap-1 whitespace-nowrap"
          >
            <Gem className="w-3 h-3 shrink-0" />
            <span>{isTr ? "Kişisel" : "Solo"}</span>
          </Link>

          <button
            type="button"
            data-testid="mobile-topbar-confluence-btn"
            onClick={() => openMobileSheet("confluence")}
            className="h-8 px-2 rounded-lg bg-gold/15 border border-gold/50 text-[11px] font-mono font-semibold text-gold inline-flex items-center gap-1 whitespace-nowrap"
          >
            <Target className="w-3 h-3 shrink-0" />
            <span>%{sigConf}</span>
          </button>
        </div>
      </div>

      {/* DESKTOP & TABLET (md+): Full Institutional Command Bar */}
      <div className="hidden md:flex flex-nowrap items-center justify-between gap-2 w-full min-w-0 overflow-hidden">
        <div className="flex flex-nowrap items-center gap-2 shrink-0 overflow-hidden">
          <div className="flex items-center gap-1.5 shrink-0">
            <div className="w-6 h-6 rounded bg-gold/15 border border-gold/40 flex items-center justify-center shrink-0">
              <Zap className="w-3.5 h-3.5 text-gold" />
            </div>
            <span className="font-semibold tracking-tight text-sm text-ink whitespace-nowrap">QUANTUM EDGE</span>
            <span className="hidden 2xl:inline text-[11px] font-mono px-1.5 py-0.5 rounded bg-elevated border border-hairline text-muted shrink-0">
              v2.2
            </span>
          </div>

          <div className="h-4 w-px bg-hairline hidden lg:block shrink-0" />

          {activeInst && (
            <div className="hidden lg:flex items-center gap-2 text-xs shrink-0">
              <span className="font-mono font-semibold text-ink whitespace-nowrap">{activeInst.symbol}</span>
              <span className="hidden 2xl:inline text-muted truncate max-w-[150px]">{activeInst.engine_label}</span>
              {activeInst.tick?.price !== undefined && (
                <span className="font-mono text-xs tabular-nums text-gold whitespace-nowrap">
                  {activeInst.tick.price.toFixed(activeInst.decimals)}
                </span>
              )}
            </div>
          )}
        </div>

        <div className="flex flex-nowrap items-center justify-end gap-1.5 min-w-0 flex-1 overflow-hidden">
          <nav
            aria-label={isTr ? "Çalışma Alanı Seçimi" : "Workspace Switcher"}
            className="h-8 p-0.5 rounded-lg bg-canvas border border-hairline flex items-center gap-0.5 shrink-0 text-[11px] font-medium"
          >
            <span className="px-2.5 py-1 rounded-md bg-elevated border border-gold/40 text-gold inline-flex items-center gap-1 whitespace-nowrap">
              <Zap className="w-3 h-3 shrink-0" />
              <span>{isTr ? "Pro Sistem" : "Pro"}</span>
            </span>
            <Link
              href="/ozel"
              className="px-2.5 py-1 rounded-md text-muted hover:text-ink hover:bg-elevated/60 inline-flex items-center gap-1 whitespace-nowrap transition-colors"
            >
              <Gem className="w-3 h-3 text-long shrink-0" />
              <span>{isTr ? "Kişisel Alan" : "Personal"}</span>
            </Link>
          </nav>

          {groups.length > 0 && (
            <div className="hidden 2xl:flex items-center gap-1.5 shrink-0">
              {groups.map((g) => (
                <span
                  key={g.key}
                  title={`${g.label}: ${g.live} canlı, ${g.delayed} gecikmeli, ${g.stale} kapalı, ${g.disconnected} bağlı değil`}
                  className={`h-7 px-2 rounded border text-[10px] font-mono flex items-center gap-1.5 whitespace-nowrap ${
                    g.state === "LIVE"
                      ? "bg-long/10 border-long/40 text-long"
                      : g.state === "DELAYED" || g.state === "STALE"
                        ? "bg-gold/10 border-gold/40 text-gold"
                        : "bg-short/15 border-short/40 text-short"
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      g.state === "LIVE"
                        ? "bg-long"
                        : g.state === "DELAYED" || g.state === "STALE"
                          ? "bg-gold"
                          : "bg-short"
                    }`}
                  />
                  <span>{formatFeedBadge(g.badge, locale)}</span>
                </span>
              ))}
            </div>
          )}

          <div
            className="h-7 px-2 rounded bg-long/10 border border-long/40 text-[11px] font-mono flex items-center gap-1.5 shrink-0 whitespace-nowrap"
            title={
              isTr
                ? "Otonom arka plan motoru 1.8 sn aralıklarla kesintisiz tarama yapar"
                : "Autonomous background engine continuously scans every 1.8s"
            }
          >
            <span className="w-2 h-2 rounded-full bg-long animate-pulse motion-reduce:animate-none shrink-0" />
            <span className="text-long font-bold hidden xl:inline">
              {isTr ? "CANLI TARAMA AKTİF" : "LIVE AUTO-SCAN"}
            </span>
            <span className="text-long font-bold xl:hidden">{isTr ? "CANLI" : "LIVE"}</span>
            <span className="hidden xl:inline text-muted tabular-nums">
              · {isTr ? `Son: ${ageSec.toFixed(1)}sn` : `${ageSec.toFixed(1)}s`}
            </span>
            <span className="xl:hidden text-muted tabular-nums">• {wsLatencyMs}ms</span>
          </div>

          <div className="hidden xl:block">
            <SizeDisplayToggle compact />
          </div>

          <button
            onClick={() => setActiveTab("execution")}
            className="flex h-7 px-2 rounded bg-elevated border border-hairline items-center gap-1.5 text-xs hover:border-muted/50 transition-colors shrink-0 whitespace-nowrap"
          >
            <span className="hidden xl:inline text-muted">{isTr ? "Simülasyon" : "Sim"}</span>
            <span className="font-mono font-semibold tabular-nums text-ink">
              ${equity.toLocaleString("en-US", {
                minimumFractionDigits: equity < 1000 ? 2 : 0,
                maximumFractionDigits: equity < 1000 ? 2 : 0,
              })}
            </span>
            <span className={`hidden lg:inline font-mono tabular-nums ${dailyPnl >= 0 ? "text-long" : "text-short"}`}>
              {dailyPnl >= 0 ? "+" : ""}
              {dailyPnl.toFixed(equity < 1000 ? 2 : 0)}
            </span>
          </button>

          <div
            className="hidden xl:flex h-7 px-2 rounded bg-elevated border border-hairline items-center gap-1.5 text-[11px] font-mono tabular-nums shrink-0 whitespace-nowrap"
            title={isTr ? "Canlı WebSocket akış durumu ve gecikme" : "Live WebSocket stream status & latency"}
          >
            {wsConnected ? (
              <>
                <Wifi className="w-3 h-3 text-long" />
                <span className="text-long">{isTr ? "Bağlı" : "Connected"}</span>
                <span className="text-muted">{wsLatencyMs}ms</span>
              </>
            ) : (
              <>
                <WifiOff className="w-3 h-3 text-short" />
                <span className="text-short">{isTr ? "Bağlı Değil" : "Disconnected"}</span>
              </>
            )}
          </div>

          <Link
            href="/indir"
            title="Android APK İndir & QR Kurulum"
            className="hidden lg:inline-flex h-7 px-2 rounded bg-elevated hover:bg-hairline border border-hairline text-[11px] font-medium text-ink items-center gap-1 shrink-0 whitespace-nowrap"
          >
            <Download className="w-3 h-3 text-gold shrink-0" />
            <span>APK</span>
          </Link>

          <button
            type="button"
            onClick={() => openMobileAppSettings()}
            title="Mobil & Sunucu Ayarları"
            className="h-7 px-2 rounded bg-elevated hover:bg-hairline border border-hairline text-[11px] font-medium text-muted hover:text-ink inline-flex items-center gap-1 shrink-0 whitespace-nowrap"
          >
            <Smartphone className="w-3 h-3 text-gold shrink-0" />
          </button>

          <button
            type="button"
            data-testid="open-specialist-desktop-btn"
            onClick={() => openQuantumSpecialist()}
            title="Quantum Uzman (Ctrl+K)"
            className="h-7 px-2.5 rounded bg-gold/15 hover:bg-gold/25 border border-gold/50 text-[11px] font-semibold text-gold inline-flex items-center gap-1 shrink-0 whitespace-nowrap transition-colors"
          >
            <Sparkles className="w-3 h-3 shrink-0" />
            <span>Uzman</span>
          </button>

          <button
            onClick={() => void setLocale(isTr ? "en" : "tr")}
            className="h-7 px-2 rounded bg-elevated border border-hairline text-[11px] font-mono text-gold hover:bg-hairline/70 shrink-0 whitespace-nowrap"
            title={isTr ? "Dili değiştir (TR / EN)" : "Switch language (TR / EN)"}
          >
            {locale.toUpperCase()}
          </button>

          <button
            onClick={toggleKillSwitch}
            className={`flex h-7 px-2 rounded border text-xs font-medium items-center gap-1 transition-colors shrink-0 whitespace-nowrap ${
              killSwitch
                ? "bg-short/20 border-short text-short"
                : "bg-elevated border-hairline text-muted hover:text-ink"
            }`}
            title={isTr ? "Acil Durdur (Master Kill Switch)" : "Emergency Master Kill Switch"}
          >
            {killSwitch ? (
              <>
                <ShieldAlert className="w-3.5 h-3.5" />
                <span className="hidden lg:inline">{isTr ? "ACİL DURDUR" : "KILLED"}</span>
              </>
            ) : (
              <>
                <ShieldCheck className="w-3.5 h-3.5 text-long" />
                <span className="hidden xl:inline">
                  {isTr
                    ? `${formatBroker(guardrails?.active_broker ?? "PAPER", locale)} (Hazır)`
                    : `Armed (${guardrails?.active_broker ?? "PAPER"})`}
                </span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
