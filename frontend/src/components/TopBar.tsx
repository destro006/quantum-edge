"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useShallow } from "zustand/react/shallow";
import {
  ChevronDown,
  Columns2,
  Download,
  ListFilter,
  PlugZap,
  ShieldAlert,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Target,
  Wifi,
  WifiOff,
} from "lucide-react";
import { openMobileAppSettings, verifySecurityPinIfEnabled } from "@/components/mobile/MobileAppSettingsSheet";
import { AIAutopilotMasterButton } from "@/components/autopilot/AIAutopilotDock";
import { SizeDisplayToggle } from "@/components/MT5LotPicker";
import { WorkspaceSwitcher } from "@/components/WorkspaceSwitcher";
import { openRightSideAiAutopilotTab } from "@/lib/autopilotApi";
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
    timeframe,
    instruments,
    selectedLiveTick,
    analysis,
    activeTab,
    compactDrawer,
    setCompactDrawer,
    lastSignalHeartbeatMs,
    locale,
    setLocale,
    updateGuardrails,
    setActiveTab,
  } = useTerminalStore(
    useShallow((s) => ({
      wsConnected: s.wsConnected,
      wsLatencyMs: s.wsLatencyMs,
      feedStatus: s.feedStatus,
      execution: s.execution,
      selectedSymbol: s.selectedSymbol,
      timeframe: s.timeframe,
      instruments: s.instruments,
      selectedLiveTick: s.latestTicks[s.selectedSymbol],
      analysis: s.analysis,
      activeTab: s.activeTab,
      compactDrawer: s.compactDrawer,
      setCompactDrawer: s.setCompactDrawer,
      lastSignalHeartbeatMs: s.lastSignalHeartbeatMs,
      locale: s.locale,
      setLocale: s.setLocale,
      updateGuardrails: s.updateGuardrails,
      setActiveTab: s.setActiveTab,
    }))
  );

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
  const liveTick = selectedLiveTick ?? activeInst?.tick ?? analysis?.tick;
  const dec = activeInst?.decimals ?? 2;
  const sigConf = analysis?.signal?.confidence ?? 0;
  const groups = feedStatus?.groups ?? [];
  const guardrails = execution?.guardrails;
  const killSwitch = guardrails?.kill_switch_active ?? false;
  const liveBrokerConnected = Boolean(execution?.live_broker_connected);
  const liveBalanceUsd = Number(execution?.balance?.equity ?? 0);
  const activeBrokerRaw = guardrails?.active_broker ?? "XM_MT5";
  const activeLiveBroker = activeBrokerRaw === "PAPER" ? null : activeBrokerRaw;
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
        {/* LEFT: Unified 3-Tab Workspace Switcher + Pair + Live Price */}
        <div className="flex items-center gap-2 min-w-0">
          <WorkspaceSwitcher active="pro" symbol={selectedSymbol} timeframe={timeframe} isTr={isTr} />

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
            <div className="hidden min-[880px]:flex items-baseline gap-1.5 font-mono tabular-nums whitespace-nowrap">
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
          <div className="flex items-center gap-0.5 bg-[#080B0F] p-0.5 rounded-xl border border-[#1E2636] shrink-0">
            <button
              type="button"
              onClick={() => onSelectFoldablePane(foldablePane === "watchlist" ? "none" : "watchlist")}
              className={`h-8 px-2 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap ${
                foldablePane === "watchlist" ? "bg-[#151C26] text-gold" : "text-muted hover:text-ink"
              }`}
            >
              <ListFilter className="w-3.5 h-3.5" />
              <span className="hidden min-[900px]:inline">{isTr ? "Pariteler" : "Pairs"}</span>
            </button>
            <button
              type="button"
              onClick={() => onSelectFoldablePane(foldablePane === "confluence" ? "none" : "confluence")}
              className={`h-8 px-2 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap ${
                foldablePane === "confluence" ? "bg-[#151C26] text-gold" : "text-muted hover:text-ink"
              }`}
            >
              <Target className="w-3.5 h-3.5 text-long" />
              <span>{isTr ? "Sinyal" : "Signal"}</span>
            </button>
            <button
              type="button"
              onClick={() => onSelectFoldablePane("none")}
              className={`h-8 px-2 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap ${
                foldablePane === "none" ? "bg-[#151C26] text-gold" : "text-muted hover:text-ink"
              }`}
            >
              <Columns2 className="w-3.5 h-3.5" />
              <span className="hidden min-[900px]:inline">{isTr ? "Grafik" : "Chart"}</span>
            </button>
          </div>
        )}

        {/* RIGHT: Honest Live Balance / Connect + AI Autopilot + Size Toggle + Specialist + App Settings + Kill Switch */}
        <div className="flex items-center gap-1.5 shrink-0">
          <AIAutopilotMasterButton
            scope="PRO"
            symbol={selectedSymbol}
            timeframe={timeframe}
            compact
            onOpenDock={() => {
              if (activeTab !== "terminal") setActiveTab("terminal");
              onSelectFoldablePane?.("confluence");
              openRightSideAiAutopilotTab("PRO");
            }}
          />
          <button
            type="button"
            data-testid="pro-live-balance-badge"
            onClick={() => setActiveTab("execution")}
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
            <span className="hidden min-[800px]:inline">Uzman</span>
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
            data-testid="pro-kill-switch-btn"
            onClick={toggleKillSwitch}
            className={`h-9 px-2.5 rounded-xl border text-xs font-semibold inline-flex items-center gap-1 shrink-0 ${
              killSwitch
                ? "bg-short/25 border-short text-short animate-pulse motion-reduce:animate-none"
                : "bg-[#111824] border-[#243044] text-long"
            }`}
          >
            {killSwitch ? (
              <>
                <ShieldAlert className="w-4 h-4" />
                <span>🛑 ACİL DURDUR AKTİF</span>
              </>
            ) : (
              <ShieldCheck className="w-4 h-4" />
            )}
          </button>
        </div>
      </header>
    );
  }

  return (
    <header className="h-11 sm:h-12 bg-panel border-b border-hairline px-2 sm:px-3 flex items-center justify-between gap-1.5 sm:gap-2 select-none shrink-0 overflow-hidden">
      {/* MOBILE (< md): Unified Top-Left 3-Tab Switcher + Active Pair + Specialist + Confluence */}
      <div className="md:hidden flex items-center justify-between gap-1 w-full min-w-0">
        <div className="flex items-center gap-1 min-w-0">
          <WorkspaceSwitcher active="pro" symbol={selectedSymbol} timeframe={timeframe} isTr={isTr} />

          <button
            type="button"
            data-testid="mobile-topbar-pair-btn"
            data-ai-target="pro-pair-selector"
            onClick={() => openMobileSheet("watchlist")}
            className="h-8 px-2 rounded-lg bg-[#111824] border border-[#243044] text-[11px] font-mono font-bold text-gold inline-flex items-center gap-0.5 shrink-0 whitespace-nowrap"
          >
            <span>{selectedSymbol}</span>
            <ChevronDown className="w-3 h-3 text-muted" />
          </button>

          {liveTick?.price !== undefined && (
            <span className="hidden min-[460px]:inline font-mono text-xs font-bold tabular-nums text-ink whitespace-nowrap">
              {liveTick.price.toFixed(dec)}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {killSwitch && (
            <button
              type="button"
              data-testid="mobile-kill-switch-unlock-btn"
              onClick={toggleKillSwitch}
              className="h-8 px-2 rounded-lg bg-short/25 border border-short text-[10px] font-bold text-short inline-flex items-center gap-1 whitespace-nowrap animate-pulse motion-reduce:animate-none"
              title="Acil Durdur Aktif — Kilidi Açmak İçin Dokun"
            >
              <ShieldAlert className="w-3 h-3 shrink-0" />
              <span>🛑 KİLİTLİ</span>
            </button>
          )}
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

          <AIAutopilotMasterButton
            scope="PRO"
            symbol={selectedSymbol}
            timeframe={timeframe}
            compact
            onOpenDock={() => {
              if (activeTab !== "terminal") setActiveTab("terminal");
              setCompactDrawer("confluence");
              openRightSideAiAutopilotTab("PRO");
            }}
          />
          <button
            type="button"
            data-testid="mobile-topbar-confluence-btn"
            onClick={() => openMobileSheet("confluence")}
            className="h-8 px-1.5 rounded-lg bg-gold/15 border border-gold/50 text-[11px] font-mono font-semibold text-gold inline-flex items-center gap-0.5 whitespace-nowrap"
          >
            <Target className="w-3 h-3 shrink-0" />
            <span>%{sigConf}</span>
          </button>
        </div>
      </div>

      {/* DESKTOP & TABLET (md+): Unified Top-Left 3-Tab Switcher + Institutional Command Bar */}
      <div className="hidden md:flex flex-nowrap items-center justify-between gap-2 w-full min-w-0 overflow-hidden">
        <div className="flex flex-nowrap items-center gap-2 shrink-0 overflow-hidden">
          <WorkspaceSwitcher active="pro" symbol={selectedSymbol} timeframe={timeframe} isTr={isTr} />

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
          {groups.length > 0 && (
            <div className="hidden 2xl:flex items-center gap-1.5 shrink-0">
              {groups.map((g) => (
                <span
                  key={g.key}
                  title={`${g.label}: ${g.live} canlı, ${g.market_closed ?? g.stale} piyasa kapalı, ${g.delayed} yedek akış`}
                  className={`h-7 px-2 rounded border text-[10px] font-mono flex items-center gap-1.5 whitespace-nowrap ${
                    g.state === "LIVE"
                      ? "bg-long/10 border-long/40 text-long"
                      : g.state === "MARKET_CLOSED" || g.state === "STALE"
                        ? "bg-indigo-500/10 border-indigo-400/40 text-indigo-200"
                        : g.state === "DELAYED"
                          ? "bg-gold/10 border-gold/40 text-gold"
                          : "bg-short/15 border-short/40 text-short"
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      g.state === "LIVE"
                        ? "bg-long"
                        : g.state === "MARKET_CLOSED" || g.state === "STALE"
                          ? "bg-indigo-300"
                          : g.state === "DELAYED"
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

          <AIAutopilotMasterButton
            scope="PRO"
            symbol={selectedSymbol}
            timeframe={timeframe}
            onOpenDock={() => {
              if (activeTab !== "terminal") setActiveTab("terminal");
              if (typeof window !== "undefined" && window.innerWidth < 1280) {
                setCompactDrawer("confluence");
              }
              openRightSideAiAutopilotTab("PRO");
            }}
          />

          <button
            type="button"
            data-testid="pro-live-balance-badge"
            onClick={() => setActiveTab("execution")}
            title={
              liveBrokerConnected
                ? `Bağlı Borsa (${activeLiveBroker ? formatBroker(activeLiveBroker, locale) : "Canlı"}) — Gerçek Cüzdan Bakiyesi`
                : "Pro alanı yalnızca gerçek borsa işlemleri içindir — API bağlamak için tıklayın"
            }
            className={`flex h-7 px-2.5 rounded border items-center gap-1.5 text-xs transition-colors shrink-0 whitespace-nowrap ${
              liveBrokerConnected
                ? "bg-long/15 border-long/50 text-long font-mono font-semibold"
                : "bg-elevated border-hairline text-ink hover:border-gold/50"
            }`}
          >
            <PlugZap className={`w-3 h-3 shrink-0 ${liveBrokerConnected ? "text-long" : "text-gold"}`} />
            <span className="font-medium">
              {liveBrokerConnected
                ? `🟢 Gerçek Bakiye: $${liveBalanceUsd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
                : isTr
                  ? "🔌 Gerçek Borsa Bağla"
                  : "🔌 Connect Live Broker"}
            </span>
          </button>

          {!liveBrokerConnected && (
            <Link
              href={`/test?symbol=${encodeURIComponent(selectedSymbol)}&tf=${encodeURIComponent(timeframe)}`}
              title="Sıfır riskli $100 Test Kasası için Test & Simülasyon alanına geç"
              className="hidden 2xl:inline-flex h-7 px-2 rounded bg-[#0F1824] hover:bg-[#152233] border border-[#38BDF8]/45 text-[11px] font-mono font-semibold text-[#38BDF8] items-center gap-1 shrink-0 whitespace-nowrap"
            >
              <span>🧪 Test: $100</span>
            </Link>
          )}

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
            type="button"
            data-testid="pro-kill-switch-btn"
            onClick={toggleKillSwitch}
            className={`flex h-7 px-2.5 rounded border text-xs font-semibold items-center gap-1 transition-colors shrink-0 whitespace-nowrap ${
              killSwitch
                ? "bg-short/25 border-short text-short animate-pulse motion-reduce:animate-none"
                : "bg-elevated border-hairline text-muted hover:text-ink"
            }`}
            title={isTr ? "Acil Durdur (Master Kill Switch)" : "Emergency Master Kill Switch"}
          >
            {killSwitch ? (
              <>
                <ShieldAlert className="w-3.5 h-3.5" />
                <span>{isTr ? "🛑 ACİL DURDUR AKTİF — Kilidi Aç" : "🛑 KILL SWITCH ACTIVE"}</span>
              </>
            ) : (
              <>
                <ShieldCheck className="w-3.5 h-3.5 text-long" />
                <span className="hidden xl:inline">{isTr ? "Kalkan Hazır" : "Armed"}</span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
