"use client";

import { AdminOnly } from "@/components/auth/AuthProvider";
import { useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { Columns2, ListFilter, Target, X } from "lucide-react";
import { AlphaScannerView } from "@/components/AlphaScannerView";
import { ChartWorkspace } from "@/components/ChartWorkspace";
import { ConfluencePanel } from "@/components/ConfluencePanel";
import { EnginesView } from "@/components/EnginesView";
import { ExecutionSettingsView } from "@/components/ExecutionSettingsView";
import { NewsIntelView } from "@/components/NewsIntelView";
import { PoolUniverseReportView } from "@/components/pool/PoolUniverseReportView";
import { PositionsDock } from "@/components/PositionsDock";
import { RealBrokerRequiredPrompt } from "@/components/RealBrokerRequiredPrompt";
import { SideRail } from "@/components/SideRail";
import { TopBar } from "@/components/TopBar";
import { VeteranCommandReceiptDrawer } from "@/components/VeteranCommandReceiptDrawer";
import { VeteranEvolutionBar } from "@/components/VeteranEvolutionBar";
import { VeteranMasterView } from "@/components/VeteranMasterView";
import { WatchlistPanel } from "@/components/WatchlistPanel";
import { WhatsAppAlertsView } from "@/components/WhatsAppAlertsView";
import { readSharedPairContext, saveSharedPairContext } from "@/components/WorkspaceSwitcher";
import { useFoldableCockpit } from "@/hooks/useFoldableCockpit";
import { computeReconnectDelayMs, getWsBase } from "@/lib/api";
import { dispatchAutopilotDelta } from "@/lib/autopilotApi";
import { dispatchPoolDelta } from "@/lib/poolApi";
import { dispatchTestWorkspaceDelta } from "@/lib/testWorkspaceApi";
import { attachWsWakeAndHeartbeat } from "@/lib/wsHeartbeat";
import { useTerminalStore } from "@/store/useTerminalStore";

export default function HomePage() {
  const {
    activeTab,
    locale,
    compactDrawer,
    setCompactDrawer,
    setActiveTab,
    setSelectedSymbol,
    setTimeframe,
    bootstrap,
    applyTicksDelta,
    applyTickBatch,
    applySignalStream,
    setWsConnected,
    setAlphaData,
    applySimUpdate,
    setSignalSimReport,
    setVeteranState,
    setBrainState,
    fetchDeliveries,
    realBrokerPrompt,
    setRealBrokerPrompt,
    toast,
  } = useTerminalStore(
    useShallow((s) => ({
      activeTab: s.activeTab,
      locale: s.locale,
      compactDrawer: s.compactDrawer,
      setCompactDrawer: s.setCompactDrawer,
      setActiveTab: s.setActiveTab,
      setSelectedSymbol: s.setSelectedSymbol,
      setTimeframe: s.setTimeframe,
      bootstrap: s.bootstrap,
      applyTicksDelta: s.applyTicksDelta,
      applyTickBatch: s.applyTickBatch,
      applySignalStream: s.applySignalStream,
      setWsConnected: s.setWsConnected,
      setAlphaData: s.setAlphaData,
      applySimUpdate: s.applySimUpdate,
      setSignalSimReport: s.setSignalSimReport,
      setVeteranState: s.setVeteranState,
      setBrainState: s.setBrainState,
      fetchDeliveries: s.fetchDeliveries,
      realBrokerPrompt: s.realBrokerPrompt,
      setRealBrokerPrompt: s.setRealBrokerPrompt,
      toast: s.toast,
    }))
  );

  const { isFoldableUnfolded } = useFoldableCockpit();
  const [foldablePane, setFoldablePane] = useState<"confluence" | "watchlist" | "none">("confluence");

  useEffect(() => {
    try {
      const qs = new URLSearchParams(window.location.search);
      const symParam = qs.get("symbol");
      const tfParam = qs.get("tf");
      const shared = readSharedPairContext();
      const targetSym = symParam?.trim().toUpperCase() || shared?.symbol;
      const targetTf = tfParam?.trim().toLowerCase() || shared?.timeframe;
      if (targetSym) {
        useTerminalStore.setState({ selectedSymbol: targetSym });
      }
      if (targetTf) {
        useTerminalStore.setState({ timeframe: targetTf });
      }
      if (targetSym) {
        saveSharedPairContext(targetSym, targetTf || useTerminalStore.getState().timeframe);
      }
    } catch {
      // ignore
    }
    void bootstrap();

    let ws: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let reconnectAttempt = 0;
    let alertRefreshTimer: ReturnType<typeof setTimeout> | null = null;
    let executionRefreshTimer: ReturnType<typeof setTimeout> | null = null;
    let tickFlushTimer: ReturnType<typeof setTimeout> | null = null;
    let bootstrapRetryTimer: ReturnType<typeof setInterval> | null = null;
    let rafId: number | null = null;
    let deltaRafId: number | null = null;
    let pendingTickBatch: Parameters<typeof applyTickBatch>[0] | null = null;
    let pendingDeltaTicks: Map<string, Parameters<typeof applyTicksDelta>[0]["ticks"][number]> = new Map();
    let pendingDeltaLatency = 1;
    let alive = true;

    bootstrapRetryTimer = setInterval(() => {
      if (!alive) return;
      if (useTerminalStore.getState().instruments.length > 0) {
        if (bootstrapRetryTimer) {
          clearInterval(bootstrapRetryTimer);
          bootstrapRetryTimer = null;
        }
        return;
      }
      void bootstrap();
    }, 4000);

    const flushPendingTicks = () => {
      if (!pendingTickBatch || !alive) return;
      const batch = pendingTickBatch;
      pendingTickBatch = null;
      rafId = window.requestAnimationFrame(() => {
        if (alive) applyTickBatch(batch);
      });
    };

    const connect = () => {
      if (!alive) return;
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      try {
        ws?.close();
      } catch {
        // ignore
      }
      ws = new WebSocket(getWsBase());
      ws.onopen = () => {
        reconnectAttempt = 0;
        wakeHandle.markRx();
        setWsConnected(true);
        if (useTerminalStore.getState().instruments.length === 0) {
          void bootstrap();
        }
      };
      ws.onclose = () => {
        setWsConnected(false);
        if (alive) {
          const delay = computeReconnectDelayMs(reconnectAttempt++);
          reconnectTimer = setTimeout(connect, delay);
        }
      };
      ws.onerror = () => ws?.close();
      ws.onmessage = (evt) => {
        wakeHandle.markRx();
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === "pong") return;
          if (msg.type === "ping") {
            try {
              ws?.send(JSON.stringify({ type: "pong" }));
            } catch {
              // ignore
            }
            return;
          }
          const latencyMs = Math.max(1, Date.now() - Number(msg.server_ts_ms || Date.now()));
          if (msg.type === "ticks_delta" && Array.isArray(msg.data?.ticks)) {
            for (const tk of msg.data.ticks) {
              if (tk?.symbol) pendingDeltaTicks.set(tk.symbol, tk);
            }
            pendingDeltaLatency = latencyMs;
            if (deltaRafId === null) {
              deltaRafId = window.requestAnimationFrame(() => {
                deltaRafId = null;
                if (!alive || pendingDeltaTicks.size === 0) return;
                const ticks = Array.from(pendingDeltaTicks.values());
                pendingDeltaTicks.clear();
                applyTicksDelta({ ticks, latencyMs: pendingDeltaLatency });
              });
            }
          } else if (msg.type === "tick_batch") {
            pendingTickBatch = { ...msg.data, latencyMs };
            if (!tickFlushTimer) {
              tickFlushTimer = setTimeout(() => {
                tickFlushTimer = null;
                flushPendingTicks();
              }, 160);
            }
          } else if (
            msg.type === "signal_hydration" ||
            msg.type === "signal_delta" ||
            msg.type === "styles_delta"
          ) {
            applySignalStream(msg.data);
          } else if (msg.type === "alpha_update" || msg.type === "alpha_delta") {
            setAlphaData(msg.data);
          } else if (msg.type === "sim_update") {
            applySimUpdate(msg.data);
          } else if (msg.type === "signal_sim_update") {
            setSignalSimReport(msg.data);
          } else if (msg.type === "veteran_update") {
            setVeteranState(msg.data);
          } else if (msg.type === "brain_update") {
            setBrainState(msg.data);
          } else if (msg.type === "brain_learning_delta" && msg.data?.brain_state) {
            setBrainState(msg.data.brain_state);
          } else if (msg.type === "autopilot_delta" && msg.data) {
            dispatchAutopilotDelta(msg.data);
          } else if (msg.type === "pool_delta" && msg.data) {
            dispatchPoolDelta(msg.data);
          } else if (msg.type === "test_positions_delta" || msg.type === "test_workspace_update") {
            dispatchTestWorkspaceDelta(msg.data);
          } else if (msg.type === "kill_switch_update" && msg.data) {
            const curExec = useTerminalStore.getState().execution;
            if (curExec) {
              useTerminalStore.setState({
                execution: {
                  ...curExec,
                  guardrails: msg.data.guardrails ?? {
                    ...curExec.guardrails,
                    kill_switch_active: Boolean(msg.data.kill_switch_active),
                  },
                },
              });
            }
          } else if (msg.type === "trigger_alert_fired" && msg.data?.message_tr) {
            useTerminalStore.getState().showToast(String(msg.data.message_tr), "ok");
          } else if (msg.type === "news_item" && msg.data?.id) {
            const curNews = useTerminalStore.getState().news;
            if (!curNews.some((n) => n.id === msg.data.id)) {
              useTerminalStore.setState({ news: [msg.data, ...curNews].slice(0, 60) });
            }
          } else if (msg.type === "news_shockwave" && msg.data?.title) {
            const stNow = useTerminalStore.getState();
            if (Array.isArray(msg.data.assets) && msg.data.assets.includes(stNow.selectedSymbol)) {
              stNow.showToast(`🚨 Son Dakika 𝕏/Makro Şoku (${stNow.selectedSymbol}): ${msg.data.title}`, "err");
            }
          } else if (msg.type === "execution_update") {
            // Backend engine loop opened/closed/managed a ⚡ Pro position (SL/TP/BE) -> refresh the
            // execution book (debounced so bursts of TP1/BE/TP2 updates trigger a single fetch).
            if (executionRefreshTimer) clearTimeout(executionRefreshTimer);
            executionRefreshTimer = setTimeout(() => {
              executionRefreshTimer = null;
              void useTerminalStore.getState().fetchExecution();
            }, 400);
          } else if (msg.type === "signal_alert") {
            if (alertRefreshTimer) clearTimeout(alertRefreshTimer);
            alertRefreshTimer = setTimeout(() => {
              void fetchDeliveries();
            }, 800);
          }
        } catch {
          // ignore malformed frames
        }
      };
    };

    const wakeHandle = attachWsWakeAndHeartbeat({
      getWs: () => ws,
      reconnectNow: () => {
        if (!alive) return;
        reconnectAttempt = 0;
        connect();
      },
      onDeltaSync: () => {
        if (!alive) return;
        const stNow = useTerminalStore.getState();
        void bootstrap();
        void stNow.fetchAnalysis(stNow.selectedSymbol, stNow.timeframe);
      },
    });

    connect();

    return () => {
      alive = false;
      wakeHandle.dispose();
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (alertRefreshTimer) clearTimeout(alertRefreshTimer);
      if (executionRefreshTimer) clearTimeout(executionRefreshTimer);
      if (tickFlushTimer) clearTimeout(tickFlushTimer);
      if (bootstrapRetryTimer) clearInterval(bootstrapRetryTimer);
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      if (deltaRafId !== null) window.cancelAnimationFrame(deltaRafId);
      ws?.close();
    };
  }, [
    bootstrap,
    applyTicksDelta,
    applyTickBatch,
    applySignalStream,
    setWsConnected,
    setAlphaData,
    applySimUpdate,
    setSignalSimReport,
    setVeteranState,
    setBrainState,
    fetchDeliveries,
  ]);

  useEffect(() => {
    const onEffects = (ev: Event) => {
      const eff = (ev as CustomEvent<{
        select_tab?: Parameters<typeof setActiveTab>[0];
        select_symbol?: string;
        select_timeframe?: string;
        refresh_pro?: boolean;
      }>).detail;
      if (!eff) return;
      if (eff.select_tab) setActiveTab(eff.select_tab);
      if (eff.select_symbol) setSelectedSymbol(eff.select_symbol);
      if (eff.select_timeframe) setTimeframe(eff.select_timeframe);
      if (eff.refresh_pro) void bootstrap();
    };

    const onSpotlightPrepare = (ev: Event) => {
      const sp = (ev as CustomEvent<{
        tab?: Parameters<typeof setActiveTab>[0];
        mobile_sheet?: string;
      }>).detail;
      if (!sp) return;
      if (sp.tab) setActiveTab(sp.tab);
      if (sp.mobile_sheet === "watchlist" || sp.mobile_sheet === "confluence") {
        if (window.innerWidth < 1280) {
          setCompactDrawer(sp.mobile_sheet);
        }
      }
    };

    window.addEventListener("qe:specialist-effects", onEffects);
    window.addEventListener("qe:spotlight-prepare", onSpotlightPrepare);
    return () => {
      window.removeEventListener("qe:specialist-effects", onEffects);
      window.removeEventListener("qe:spotlight-prepare", onSpotlightPrepare);
    };
  }, [bootstrap, setSelectedSymbol, setActiveTab, setCompactDrawer, setTimeframe]);

  const isTr = locale === "tr";

  return (
    <div
      data-testid="pro-terminal-root"
      className="h-dvh w-screen overflow-hidden flex flex-col bg-canvas text-ink pt-[var(--qe-safe-top)] md:pb-[var(--qe-safe-bottom)]"
    >
      <TopBar
        isFoldableUnfolded={isFoldableUnfolded}
        foldablePane={foldablePane}
        onSelectFoldablePane={setFoldablePane}
      />
      {!isFoldableUnfolded && <VeteranEvolutionBar />}

      <div className="flex-1 flex min-h-0 pb-[calc(58px+var(--qe-safe-bottom))] md:pb-0">
        <SideRail />

        {activeTab === "terminal" && (
          <main className="flex-1 flex flex-col min-w-0 min-h-0 relative">
            {/* Tablet Landscape Selector Bar (only when not in Bespoke Foldable Single-Header Mode) */}
            {!isFoldableUnfolded && (
              <div
                data-testid="foldable-cockpit-bar"
                className="hidden min-[600px]:flex xl:hidden px-2.5 py-1 bg-panel border-b border-hairline items-center justify-between gap-2 shrink-0"
              >
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setFoldablePane(foldablePane === "watchlist" ? "none" : "watchlist")}
                    className={`h-7 px-2.5 rounded border text-xs font-medium inline-flex items-center gap-1.5 ${
                      foldablePane === "watchlist"
                        ? "bg-gold/15 border-gold/50 text-gold"
                        : "bg-elevated border-hairline text-ink"
                    }`}
                  >
                    <ListFilter className="w-3.5 h-3.5 text-gold" />
                    <span>{isTr ? "Pariteler" : "Pairs"}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setFoldablePane(foldablePane === "confluence" ? "none" : "confluence")}
                    className={`h-7 px-2.5 rounded border text-xs font-medium inline-flex items-center gap-1.5 ${
                      foldablePane === "confluence"
                        ? "bg-gold/15 border-gold/50 text-gold"
                        : "bg-elevated border-hairline text-ink"
                    }`}
                  >
                    <Target className="w-3.5 h-3.5 text-long" />
                    <span>{isTr ? "2-Panel Sinyal" : "Split Signal"}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setFoldablePane("none")}
                    className={`h-7 px-2 rounded border text-[11px] font-medium inline-flex items-center gap-1 ${
                      foldablePane === "none"
                        ? "bg-elevated border-gold/40 text-gold"
                        : "bg-canvas border-hairline text-muted hover:text-ink"
                    }`}
                  >
                    <Columns2 className="w-3 h-3" />
                    <span>{isTr ? "Tam Grafik" : "Full Chart"}</span>
                  </button>
                </div>
                <span className="text-[10px] font-mono text-muted truncate">
                  {isTr ? "Katlanabilir 2-Panel Kokpit" : "Adaptive 2-Pane"}
                </span>
              </div>
            )}

            <div className="flex-1 flex min-h-0 min-w-0 relative overflow-hidden">
              <div className="hidden xl:flex min-h-0">
                <WatchlistPanel />
              </div>
              <ChartWorkspace />
              {/* Unfolded Foldable (37% width) / Compact Tablet Side-by-Side 2nd Pane */}
              {foldablePane !== "none" && (
                <div
                  data-testid={`foldable-split-pane-${foldablePane}`}
                  className="hidden min-[600px]:flex xl:hidden w-[37%] min-w-[268px] max-w-[388px] shrink-0 min-h-0 border-l border-hairline overflow-y-auto"
                >
                  {foldablePane === "watchlist" ? (
                    <WatchlistPanel className="w-full h-full border-r-0" />
                  ) : (
                    <ConfluencePanel className="w-full h-full border-l-0" />
                  )}
                </div>
              )}
              <div className="hidden xl:flex min-h-0">
                <ConfluencePanel />
              </div>

              {compactDrawer !== "none" && (
                <div
                  onClick={() => setCompactDrawer("none")}
                  className="xl:hidden fixed inset-0 z-50 bg-black/65 backdrop-blur-[2px] flex items-end md:items-stretch pt-[var(--qe-safe-top)] pb-[var(--qe-safe-bottom)]"
                >
                  <div
                    data-testid={`mobile-sheet-${compactDrawer}`}
                    onClick={(e) => e.stopPropagation()}
                    className={`w-full md:w-[min(340px,88vw)] max-h-[82dvh] md:max-h-none md:h-full rounded-t-2xl md:rounded-none bg-[#0F141C] md:bg-panel shadow-2xl flex flex-col border-t border-[#253044] md:border-t-0 md:border-hairline md:fixed md:top-[var(--qe-safe-top)] md:bottom-[var(--qe-safe-bottom)] ${
                      compactDrawer === "watchlist"
                        ? "md:left-[56px] md:border-r"
                        : "md:right-0 md:border-l"
                    }`}
                  >
                    <div className="md:hidden w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />
                    <div className="h-10 px-3.5 border-b border-hairline flex items-center justify-between shrink-0">
                      <span className="text-xs font-semibold text-gold">
                        {compactDrawer === "watchlist"
                          ? isTr ? "Pariteler & Sinyal Akışı" : "Watchlist"
                          : isTr ? "4 Ayaklı Sinyal Onayı & İşlem" : "Signal Confluence"}
                      </span>
                      <button
                        onClick={() => setCompactDrawer("none")}
                        className="p-1.5 rounded-lg hover:bg-elevated text-muted hover:text-ink"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>
                    <div className="flex-1 min-h-0 overflow-y-auto flex">
                      {compactDrawer === "watchlist" ? (
                        <WatchlistPanel
                          className="w-full h-full border-r-0"
                          onItemSelected={() => setCompactDrawer("none")}
                        />
                      ) : (
                        <ConfluencePanel className="w-full h-full border-l-0" />
                      )}
                    </div>
                  </div>
                </div>
              )}
            </div>
            <PositionsDock />
          </main>
        )}

        {activeTab === "alpha" && <AlphaScannerView />}
        {activeTab === "pool" && <PoolUniverseReportView />}
        {activeTab === "veteran" && <AdminOnly><VeteranMasterView /></AdminOnly>}
        {activeTab === "engines" && <AdminOnly><EnginesView /></AdminOnly>}
        {activeTab === "news" && <NewsIntelView />}
        {activeTab === "whatsapp" && <WhatsAppAlertsView />}
        {activeTab === "execution" && <ExecutionSettingsView />}
      </div>

      <VeteranCommandReceiptDrawer />

      <RealBrokerRequiredPrompt
        open={Boolean(realBrokerPrompt)}
        workspaceLabel="Pro"
        messageTr={realBrokerPrompt?.messageTr}
        draft={realBrokerPrompt?.draft ?? null}
        onClose={() => setRealBrokerPrompt(null)}
        onConnectBroker={() => {
          setCompactDrawer("none");
          setActiveTab("execution");
        }}
      />

      {toast && (
        <div
          className={`fixed top-14 inset-x-3 md:top-auto md:bottom-5 md:right-5 md:left-auto z-[70] px-3.5 py-2 rounded-xl border text-xs font-medium shadow-xl ${
            toast.tone === "err"
              ? "bg-panel border-short text-short"
              : toast.tone === "warn"
                ? "bg-panel border-gold text-gold"
                : "bg-panel border-long text-long"
          }`}
        >
          {toast.message}
        </div>
      )}
    </div>
  );
}
