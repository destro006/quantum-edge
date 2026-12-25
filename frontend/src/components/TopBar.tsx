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
import { formatEngineCycleBadgeTr, useEngineVersion } from "@/lib/version";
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

  const { version: engineVersion, generation: engineGeneration } = useEngineVersion();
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

  return (
    <header
      data-testid={isFoldableUnfolded ? "foldable-pro-single-topbar" : "pro-topbar"}
      className="bg-panel border-b border-hairline px-2 sm:px-3 py-1.5 lg:py-0 lg:h-12 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-1.5 select-none shrink-0 relative z-30"
    >
      {/* MOBILE & FOLDABLE (< lg / < 1024px): Clean Zero-Collision 2-Row Header Grid */}
      <div className="lg:hidden flex flex-col gap-1.5 w-full min-w-0">
        {/* Row 1: Workspace Switcher (Left) + Live Balance / Broker Badge & Utilities (Right) */}
        <div className="flex items-center justify-between gap-1.5 w-full min-w-0">
          <WorkspaceSwitcher active="pro" symbol={selectedSymbol} timeframe={timeframe} isTr={isTr} />

          <div className="flex items-center gap-1 shrink-0">
            {killSwitch && (
              <button
                type="button"
                data-testid="mobile-kill-switch-unlock-btn"
                onClick={toggleKillSwitch}
                className="h-8 px-2 rounded-lg bg-short/25 border border-short text-[10px] font-bold text-short inline-flex items-center gap-1 whitespace-nowrap animate-pulse motion-reduce:animate-none shrink-0"
                title="Acil Durdur Aktif — Kilidi Açmak İçin Dokun"
              >
                <ShieldAlert className="w-3 h-3 shrink-0" />
                <span>🛑</span>
              </button>
            )}

            <button
              type="button"
              data-testid="pro-live-balance-badge-mobile"
              onClick={() => setActiveTab("execution")}
              className={`h-8 px-2.5 rounded-lg border text-[11px] font-mono font-semibold inline-flex items-center gap-1 shrink-0 whitespace-nowrap ${
                liveBrokerConnected
                  ? "bg-long/15 border-long/50 text-long"
                  : "bg-[#111824] border-[#243044] text-gold"
              }`}
            >
              <PlugZap className="w-3 h-3 shrink-0" />
              <span>
                {liveBrokerConnected
                  ? `$${liveBalanceUsd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
                  : isTr
                    ? "Borsa Bağla"
                    : "Connect"}
              </span>
            </button>

            <button
              type="button"
              data-testid="open-specialist-btn"
              onClick={() => openQuantumSpecialist()}
              title="Quantum Uzman"
              aria-label="Quantum Uzman"
              className="h-8 w-8 rounded-lg bg-gold/15 border border-gold/50 text-gold inline-flex items-center justify-center shrink-0"
            >
              <Sparkles className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={() => openMobileAppSettings()}
              title="Uygulama Ayarları"
              aria-label="Uygulama Ayarları"
              className="hidden sm:inline-flex h-8 w-8 rounded-lg bg-[#111824] border border-[#243044] text-gold items-center justify-center shrink-0"
            >
              <Smartphone className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Row 2: Symbol Selector Pill (Left, max-w-[48%] truncate) + Compact AI Autopilot Pill (Right) */}
        <div className="flex items-center justify-between gap-1.5 w-full min-w-0">
          <div className="flex items-center gap-1.5 min-w-0 max-w-[48%]">
            <button
              type="button"
              data-testid="mobile-topbar-pair-btn"
              data-ai-target="pro-pair-selector"
              onClick={() => openMobileSheet("watchlist")}
              className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172030] border border-[#243044] text-xs font-mono font-bold text-gold inline-flex items-center gap-1.5 min-w-0 max-w-full"
            >
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  liveTick?.status === "MARKET_CLOSED" || liveTick?.market_open === false
                    ? "bg-indigo-300"
                    : "bg-long"
                }`}
              />
              <span className="truncate">{selectedSymbol}</span>
              <ChevronDown className="w-3 h-3 text-muted shrink-0" />
            </button>

            {liveTick?.price !== undefined && (
              <span className="hidden sm:inline font-mono text-xs font-bold tabular-nums text-ink truncate">
                {liveTick.price.toFixed(dec)}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <span
            data-testid="pro-topbar-version-badge"
            title={formatEngineCycleBadgeTr(engineVersion, engineGeneration)}
            className="hidden 2xl:inline-flex h-7 px-2 rounded bg-emerald-500/15 border border-emerald-400/50 text-[10.5px] font-mono font-bold text-emerald-300 items-center shrink-0 whitespace-nowrap"
          >
            {engineVersion} · #{engineGeneration}
          </span>

          <AIAutopilotMasterButton
              scope="PRO"
              symbol={selectedSymbol}
              timeframe={timeframe}
              compact
              onOpenDock={() => {
                if (activeTab !== "terminal") setActiveTab("terminal");
                if (isFoldableUnfolded && onSelectFoldablePane) {
                  onSelectFoldablePane("confluence");
                } else {
                  setCompactDrawer("confluence");
                }
                openRightSideAiAutopilotTab("PRO");
              }}
            />

            <button
              type="button"
              data-testid="mobile-topbar-confluence-btn"
              onClick={() => openMobileSheet("confluence")}
              className="h-8 px-2 rounded-lg bg-gold/15 border border-gold/50 text-[11px] font-mono font-semibold text-gold inline-flex items-center gap-0.5 shrink-0 whitespace-nowrap"
            >
              <Target className="w-3 h-3 shrink-0" />
              <span>%{sigConf}</span>
            </button>
          </div>
        </div>
      </div>

      {/* DESKTOP (lg+ / >= 1024px): Single-Row Institutional Command Bar */}
      <div className="hidden lg:flex flex-nowrap items-center justify-between gap-2 w-full min-w-0">
        <div className="flex flex-nowrap items-center gap-2 shrink-0">
          <WorkspaceSwitcher active="pro" symbol={selectedSymbol} timeframe={timeframe} isTr={isTr} />

          <div className="h-4 w-px bg-hairline shrink-0" />

          {activeInst && (
            <div className="flex items-center gap-2 text-xs shrink-0">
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

        <div className="flex flex-nowrap items-center justify-end gap-1.5 min-w-0 flex-1">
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
            <span className="text-long font-bold hidden 2xl:inline">
              {isTr ? "CANLI TARAMA AKTİF" : "LIVE AUTO-SCAN"}
            </span>
            <span className="text-long font-bold 2xl:hidden">{isTr ? "CANLI" : "LIVE"}</span>
            <span className="hidden 2xl:inline text-muted tabular-nums">
              · {isTr ? `Son: ${ageSec.toFixed(1)}sn` : `${ageSec.toFixed(1)}s`}
            </span>
            <span className="2xl:hidden text-muted tabular-nums">• {wsLatencyMs}ms</span>
          </div>

          <div className="hidden xl:block">
            <SizeDisplayToggle compact />
          </div>

          <span
            data-testid="pro-topbar-version-badge"
            title={formatEngineCycleBadgeTr(engineVersion, engineGeneration)}
            className="hidden 2xl:inline-flex h-7 px-2 rounded bg-emerald-500/15 border border-emerald-400/50 text-[10.5px] font-mono font-bold text-emerald-300 items-center shrink-0 whitespace-nowrap"
          >
            {engineVersion} · #{engineGeneration}
          </span>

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
