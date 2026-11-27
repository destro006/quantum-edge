"use client";

import { useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { ListFilter, Target, X } from "lucide-react";
import { AlphaScannerView } from "@/components/AlphaScannerView";
import { ChartWorkspace } from "@/components/ChartWorkspace";
import { ConfluencePanel } from "@/components/ConfluencePanel";
import { EnginesView } from "@/components/EnginesView";
import { ExecutionSettingsView } from "@/components/ExecutionSettingsView";
import { NewsIntelView } from "@/components/NewsIntelView";
import { PositionsDock } from "@/components/PositionsDock";
import { SideRail } from "@/components/SideRail";
import { SimulationLabView } from "@/components/SimulationLabView";
import { TopBar } from "@/components/TopBar";
import { VeteranCommandReceiptDrawer } from "@/components/VeteranCommandReceiptDrawer";
import { VeteranEvolutionBar } from "@/components/VeteranEvolutionBar";
import { VeteranMasterView } from "@/components/VeteranMasterView";
import { WatchlistPanel } from "@/components/WatchlistPanel";
import { WhatsAppAlertsView } from "@/components/WhatsAppAlertsView";
import { getWsBase } from "@/lib/api";
import { useTerminalStore } from "@/store/useTerminalStore";

export default function HomePage() {
  const [compactDrawer, setCompactDrawer] = useState<"none" | "watchlist" | "confluence">("none");
  const {
    activeTab,
    locale,
    bootstrap,
    applyTickBatch,
    applySignalStream,
    setWsConnected,
    setAlphaData,
    applySimUpdate,
    setVeteranState,
    setBrainState,
    fetchDeliveries,
    toast,
  } = useTerminalStore(
    useShallow((s) => ({
      activeTab: s.activeTab,
      locale: s.locale,
      bootstrap: s.bootstrap,
      applyTickBatch: s.applyTickBatch,
      applySignalStream: s.applySignalStream,
      setWsConnected: s.setWsConnected,
      setAlphaData: s.setAlphaData,
      applySimUpdate: s.applySimUpdate,
      setVeteranState: s.setVeteranState,
      setBrainState: s.setBrainState,
      fetchDeliveries: s.fetchDeliveries,
      toast: s.toast,
    }))
  );

  useEffect(() => {
    void bootstrap();

    let ws: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let alertRefreshTimer: ReturnType<typeof setTimeout> | null = null;
    let tickFlushTimer: ReturnType<typeof setTimeout> | null = null;
    let bootstrapRetryTimer: ReturnType<typeof setInterval> | null = null;
    let rafId: number | null = null;
    let pendingTickBatch: Parameters<typeof applyTickBatch>[0] | null = null;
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
      ws = new WebSocket(getWsBase());
      ws.onopen = () => {
        setWsConnected(true);
        if (useTerminalStore.getState().instruments.length === 0) {
          void bootstrap();
        }
      };
      ws.onclose = () => {
        setWsConnected(false);
        if (alive) {
          reconnectTimer = setTimeout(connect, 2500);
        }
      };
      ws.onerror = () => ws?.close();
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          const latencyMs = Math.max(1, Date.now() - Number(msg.server_ts_ms || Date.now()));
          if (msg.type === "tick_batch") {
            // 180ms throttled rAF batching eliminates React cascade stutter on high-frequency ticks
            pendingTickBatch = { ...msg.data, latencyMs };
            if (!tickFlushTimer) {
              tickFlushTimer = setTimeout(() => {
                tickFlushTimer = null;
                flushPendingTicks();
              }, 180);
            }
          } else if (msg.type === "signal_hydration" || msg.type === "signal_delta") {
            applySignalStream(msg.data);
          } else if (msg.type === "alpha_update") {
            setAlphaData(msg.data);
          } else if (msg.type === "sim_update") {
            applySimUpdate(msg.data);
          } else if (msg.type === "veteran_update") {
            setVeteranState(msg.data);
          } else if (msg.type === "brain_update") {
            setBrainState(msg.data);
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

    connect();

    return () => {
      alive = false;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (alertRefreshTimer) clearTimeout(alertRefreshTimer);
      if (tickFlushTimer) clearTimeout(tickFlushTimer);
      if (bootstrapRetryTimer) clearInterval(bootstrapRetryTimer);
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      ws?.close();
    };
  }, [
    bootstrap,
    applyTickBatch,
    applySignalStream,
    setWsConnected,
    setAlphaData,
    applySimUpdate,
    setVeteranState,
    setBrainState,
    fetchDeliveries,
  ]);

  const isTr = locale === "tr";

  return (
    <div className="h-dvh w-screen overflow-hidden flex flex-col bg-canvas text-ink">
      <TopBar />
      <VeteranEvolutionBar />

      <div className="flex-1 flex min-h-0 pb-14 md:pb-0">
        <SideRail />

        {activeTab === "terminal" && (
          <main className="flex-1 flex flex-col min-w-0 min-h-0 relative">
            {/* Compact Foldable/Tablet Slide-Over Toggle Strip (< xl) */}
            <div className="xl:hidden px-2.5 py-1 bg-panel border-b border-hairline flex items-center justify-between gap-2 shrink-0">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setCompactDrawer((d) => (d === "watchlist" ? "none" : "watchlist"))}
                  className={`h-7 px-2.5 rounded border text-xs font-medium inline-flex items-center gap-1.5 ${
                    compactDrawer === "watchlist"
                      ? "bg-gold/15 border-gold/50 text-gold"
                      : "bg-elevated border-hairline text-ink"
                  }`}
                >
                  <ListFilter className="w-3.5 h-3.5 text-gold" />
                  <span>{isTr ? "Pariteler" : "Pairs"}</span>
                </button>
                <button
                  onClick={() => setCompactDrawer((d) => (d === "confluence" ? "none" : "confluence"))}
                  className={`h-7 px-2.5 rounded border text-xs font-medium inline-flex items-center gap-1.5 ${
                    compactDrawer === "confluence"
                      ? "bg-gold/15 border-gold/50 text-gold"
                      : "bg-elevated border-hairline text-ink"
                  }`}
                >
                  <Target className="w-3.5 h-3.5 text-long" />
                  <span>{isTr ? "Sinyal Onayı" : "Confluence"}</span>
                </button>
              </div>
              <span className="text-[10px] font-mono text-muted">
                {isTr ? "Grafik Öncelikli Görünüm" : "Chart-First View"}
              </span>
            </div>

            <div className="flex-1 flex min-h-0 relative">
              <div className="hidden xl:flex min-h-0">
                <WatchlistPanel />
              </div>
              <ChartWorkspace />
              <div className="hidden xl:flex min-h-0">
                <ConfluencePanel />
              </div>

              {compactDrawer !== "none" && (
                <div
                  onClick={() => setCompactDrawer("none")}
                  className="xl:hidden fixed inset-0 z-40 bg-black/60 backdrop-blur-[1px]"
                >
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className={`fixed inset-y-0 ${
                      compactDrawer === "watchlist" ? "left-0 md:left-[56px]" : "right-0"
                    } z-50 w-[min(340px,88vw)] bg-panel shadow-2xl flex flex-col border-hairline ${
                      compactDrawer === "watchlist" ? "border-r" : "border-l"
                    }`}
                  >
                    <div className="h-10 px-3 border-b border-hairline flex items-center justify-between shrink-0">
                      <span className="text-xs font-semibold text-gold">
                        {compactDrawer === "watchlist"
                          ? isTr ? "Pariteler" : "Watchlist"
                          : isTr ? "4 Ayaklı Sinyal Onayı" : "Signal Confluence"}
                      </span>
                      <button
                        onClick={() => setCompactDrawer("none")}
                        className="p-1 rounded hover:bg-elevated text-muted hover:text-ink"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>
                    <div className="flex-1 min-h-0 flex">
                      {compactDrawer === "watchlist" ? (
                        <WatchlistPanel className="w-full h-full border-r-0" onItemSelected={() => setCompactDrawer("none")} />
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
        {activeTab === "simulation" && <SimulationLabView />}
        {activeTab === "veteran" && <VeteranMasterView />}
        {activeTab === "engines" && <EnginesView />}
        {activeTab === "news" && <NewsIntelView />}
        {activeTab === "whatsapp" && <WhatsAppAlertsView />}
        {activeTab === "execution" && <ExecutionSettingsView />}
      </div>

      <VeteranCommandReceiptDrawer />

      {toast && (
        <div
          className={`fixed bottom-4 right-4 z-50 px-3.5 py-2 rounded border text-xs font-medium shadow-lg ${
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
