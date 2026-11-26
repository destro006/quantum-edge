"use client";

import { useEffect } from "react";
import { useShallow } from "zustand/react/shallow";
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
  const {
    activeTab,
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

  return (
    <div className="h-dvh w-screen overflow-hidden flex flex-col bg-canvas text-ink">
      <TopBar />
      <VeteranEvolutionBar />

      <div className="flex-1 flex min-h-0">
        <SideRail />

        {activeTab === "terminal" && (
          <main className="flex-1 flex flex-col min-w-0 min-h-0">
            <div className="flex-1 flex min-h-0">
              <WatchlistPanel />
              <ChartWorkspace />
              <ConfluencePanel />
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
