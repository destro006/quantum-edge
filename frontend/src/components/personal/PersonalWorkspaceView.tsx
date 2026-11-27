"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { BarChart3, Briefcase, Gem, Moon, Settings, User, Zap } from "lucide-react";
import { PersonalChart } from "@/components/personal/PersonalChart";
import { PersonalDrawers, type PersonalDrawerTab } from "@/components/personal/PersonalDrawers";
import {
  personalApi,
  type PersonalConfig,
  type PersonalSignalsResponse,
  type PersonalStateResponse,
} from "@/lib/personalApi";
import { getWsBase } from "@/lib/api";

const TF_OPTIONS = [
  { id: "5m", label: "5D" },
  { id: "15m", label: "15D" },
  { id: "1h", label: "1S" },
  { id: "4h", label: "4S" },
];

export function PersonalWorkspaceView() {
  const [state, setState] = useState<PersonalStateResponse | null>(null);
  const [selectedSymbol, setSelectedSymbol] = useState<string>("XAUUSD");
  const [timeframe, setTimeframe] = useState<string>("5m");
  const [signalData, setSignalData] = useState<PersonalSignalsResponse | null>(null);
  const [drawer, setDrawer] = useState<PersonalDrawerTab>("none");
  const [testRunning, setTestRunning] = useState(false);
  const [showTestMarkers, setShowTestMarkers] = useState(false);
  const [ordering, setOrdering] = useState(false);
  const [toast, setToast] = useState<{ msg: string; tone: "ok" | "err" } | null>(null);
  const [liveTicks, setLiveTicks] = useState<
    Record<string, { price: number; bid: number; ask: number; timestamp: number; change_24h_pct?: number }>
  >({});

  const flashToast = useCallback((msg: string, tone: "ok" | "err" = "ok") => {
    setToast({ msg, tone });
    setTimeout(() => setToast(null), 3200);
  }, []);

  const refreshState = useCallback(async () => {
    try {
      const s = await personalApi.getState();
      setState(s);
      setSelectedSymbol((prev) =>
        s.config.enabled_pairs.includes(prev) ? prev : s.config.default_symbol
      );
    } catch {
      // keep existing state cleanly
    }
  }, []);

  const refreshChart = useCallback(async (sym: string, tf: string) => {
    try {
      const sigs = await personalApi.getSignals(sym, tf);
      setSignalData(sigs);
    } catch {
      // ignore transient error
    }
  }, []);

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  useEffect(() => {
    void refreshChart(selectedSymbol, timeframe);
    const timer = setInterval(() => void refreshChart(selectedSymbol, timeframe), 15000);
    return () => clearInterval(timer);
  }, [selectedSymbol, timeframe, refreshChart]);

  // Scoped 60fps WebSocket tick listener: filters strictly to enabled personal pairs
  useEffect(() => {
    let ws: WebSocket | null = null;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (!alive) return;
      ws = new WebSocket(getWsBase());
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === "tick_batch" && Array.isArray(msg.data?.ticks)) {
            const next: Record<
              string,
              { price: number; bid: number; ask: number; timestamp: number; change_24h_pct?: number }
            > = {};
            for (const tk of msg.data.ticks) {
              next[tk.symbol] = {
                price: Number(tk.price),
                bid: Number(tk.bid),
                ask: Number(tk.ask),
                timestamp: Number(tk.timestamp || Math.floor(Date.now() / 1000)),
                change_24h_pct: Number(tk.change_24h_pct ?? 0),
              };
            }
            setLiveTicks(next);
          }
        } catch {
          // ignore
        }
      };
      ws.onclose = () => {
        if (alive) timer = setTimeout(connect, 3000);
      };
      ws.onerror = () => ws?.close();
    };
    connect();
    return () => {
      alive = false;
      if (timer) clearTimeout(timer);
      ws?.close();
    };
  }, []);

  const cfg = state?.config ?? {
    enabled_pairs: ["XAUUSD", "ETH/USDT", "BTC/USDT"],
    default_symbol: "XAUUSD",
    default_timeframe: "5m",
    autonomous_mode: false,
    execution_mode: "PAPER" as const,
    risk_pct: 0.5,
    max_leverage: 3,
    show_tp_sl_lines: true,
    show_past_markers: true,
    show_supertrend: true,
    show_rsi_bands: true,
    show_stoch_rsi: false,
  };

  const handleUpdateConfig = async (patch: Partial<PersonalConfig>) => {
    try {
      const updated = await personalApi.updateConfig(patch);
      setState((prev) => (prev ? { ...prev, config: updated } : prev));
      await refreshState();
    } catch {
      flashToast("Ayar kaydedilemedi", "err");
    }
  };

  const handleQuickOrder = async (direction: "BUY" | "SELL") => {
    if (ordering) return;
    setOrdering(true);
    try {
      const trade = await personalApi.placeOrder({
        symbol: selectedSymbol,
        direction,
        timeframe,
      });
      flashToast(
        `${trade.symbol} ${direction === "BUY" ? "AL" : "SAT"} emri iletildi (${trade.broker} • ${Math.round(trade.leverage)}x)`
      );
      await refreshState();
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "Emir iletilemedi", "err");
    } finally {
      setOrdering(false);
    }
  };

  const handleRunTest = async () => {
    setTestRunning(true);
    try {
      await personalApi.runTest(timeframe === "5m" ? "15m" : timeframe);
      await refreshState();
      setShowTestMarkers(true);
      flashToast("Seçili pariteler için test tamamlandı");
    } catch {
      flashToast("Test çalıştırılamadı", "err");
    } finally {
      setTestRunning(false);
    }
  };

  const handleCloseTrade = async (id: string) => {
    try {
      await personalApi.closePosition(id);
      await refreshState();
      flashToast("Pozisyon kapatıldı");
    } catch {
      flashToast("Kapatılamadı", "err");
    }
  };

  const activeTick = liveTicks[selectedSymbol];
  const curPrice = activeTick?.price ?? signalData?.tick?.price;
  const curChg = activeTick?.change_24h_pct ?? signalData?.tick?.change_24h_pct ?? 0;
  const dec = signalData?.decimals ?? 2;
  const testMarks =
    showTestMarkers && state?.latest_test?.test_markers?.[selectedSymbol]
      ? state.latest_test.test_markers[selectedSymbol]
      : [];

  return (
    <div className="h-dvh w-screen overflow-hidden flex flex-col bg-canvas text-ink select-none">
      {/* Ultra-Clean Zero-Collision Top Bar */}
      <header className="h-11 bg-panel border-b border-hairline px-2 sm:px-3 flex flex-nowrap items-center justify-between gap-2 shrink-0 overflow-hidden">
        <div className="flex flex-nowrap items-center gap-2 min-w-0 overflow-hidden">
          <nav
            aria-label="Çalışma Alanı Seçimi"
            className="h-7 p-0.5 rounded bg-canvas border border-hairline flex items-center gap-0.5 shrink-0 text-[10px] sm:text-[11px] font-medium"
          >
            <Link
              href="/"
              className="px-1.5 sm:px-2 py-0.5 rounded text-muted hover:text-ink hover:bg-elevated/60 inline-flex items-center gap-1 whitespace-nowrap"
            >
              <Zap className="w-3 h-3 text-gold shrink-0" />
              <span className="hidden sm:inline">Pro Otonom</span>
              <span className="sm:hidden">Pro</span>
            </Link>
            <span className="px-1.5 sm:px-2 py-0.5 rounded bg-elevated border border-long/40 text-long inline-flex items-center gap-1 whitespace-nowrap">
              <Gem className="w-3 h-3 shrink-0" />
              <span className="hidden sm:inline">Kişisel Alan</span>
              <span className="sm:hidden">Kişisel</span>
            </span>
          </nav>

          {/* Compact Enabled Pairs Strip on >= sm */}
          <div className="hidden sm:flex flex-nowrap items-center gap-1 overflow-x-auto no-scrollbar min-w-0">
            {cfg.enabled_pairs.map((sym) => {
              const active = sym === selectedSymbol;
              const label = sym === "XAUUSD" ? "Altın (XAU)" : sym.replace("/USDT", "");
              return (
                <button
                  key={sym}
                  onClick={() => setSelectedSymbol(sym)}
                  className={`h-7 px-2.5 rounded-full text-[11px] font-mono border transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? "bg-gold/15 border-gold/60 text-gold font-bold"
                      : "bg-canvas border-hairline text-muted hover:text-ink"
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Prominent Manual vs Autonomous Switch */}
        <button
          onClick={() => void handleUpdateConfig({ autonomous_mode: !cfg.autonomous_mode })}
          className={`h-7 px-2 sm:px-2.5 rounded-full border text-[11px] font-semibold inline-flex items-center gap-1.5 shrink-0 whitespace-nowrap transition-colors ${
            cfg.autonomous_mode
              ? "bg-long/15 border-long/50 text-long"
              : "bg-elevated border-hairline text-ink hover:border-gold/50"
          }`}
        >
          {cfg.autonomous_mode ? (
            <>
              <Moon className="w-3.5 h-3.5 shrink-0" />
              <span>Otonom: AÇIK</span>
            </>
          ) : (
            <>
              <User className="w-3.5 h-3.5 text-gold shrink-0" />
              <span className="hidden sm:inline">Manuel Kontrol</span>
              <span className="sm:hidden">Manuel</span>
            </>
          )}
        </button>
      </header>

      {/* Mobile Pair Selector Strip (< 640px so header stays 100% collision-free) */}
      <div className="flex sm:hidden h-9 bg-panel/90 border-b border-hairline px-2 items-center gap-1.5 overflow-x-auto no-scrollbar shrink-0">
        {cfg.enabled_pairs.map((sym) => {
          const active = sym === selectedSymbol;
          const label = sym === "XAUUSD" ? "Altın (XAU)" : sym.replace("/USDT", "");
          return (
            <button
              key={sym}
              onClick={() => setSelectedSymbol(sym)}
              className={`h-6 px-2.5 rounded-full text-[11px] font-mono border transition-colors whitespace-nowrap shrink-0 ${
                active
                  ? "bg-gold/15 border-gold/60 text-gold font-bold"
                  : "bg-canvas border-hairline text-muted hover:text-ink"
              }`}
            >
              {label}
            </button>
          );
        })}
      </div>

      {/* Single-Row Price & Timeframe Strip */}
      <div className="h-9 bg-panel/70 border-b border-hairline px-2.5 flex flex-nowrap items-center justify-between gap-2 overflow-x-auto whitespace-nowrap no-scrollbar shrink-0">
        <div className="flex items-baseline gap-2 shrink-0 font-mono">
          <span className="text-xs sm:text-sm font-bold text-ink">{selectedSymbol}</span>
          <span className="text-sm sm:text-base font-bold tabular-nums text-ink">
            {curPrice !== undefined ? curPrice.toFixed(dec) : "—"}
          </span>
          <span className={`text-xs tabular-nums ${curChg >= 0 ? "text-long" : "text-short"}`}>
            {curChg >= 0 ? "+" : ""}
            {curChg.toFixed(2)}%
          </span>
          {signalData?.overlays?.latest_rsi !== undefined && (
            <span className="text-[10px] px-1.5 py-0.5 rounded bg-canvas border border-hairline text-muted">
              RSI {signalData.overlays.latest_rsi}
            </span>
          )}
        </div>

        <div className="flex items-center bg-canvas rounded border border-hairline p-0.5 shrink-0">
          {TF_OPTIONS.map((t) => (
            <button
              key={t.id}
              onClick={() => setTimeframe(t.id)}
              className={`px-2 py-0.5 rounded text-[11px] font-mono ${
                timeframe === t.id ? "bg-elevated text-gold font-bold" : "text-muted hover:text-ink"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* Dominant 75%+ Dark Candlestick Canvas */}
      <PersonalChart
        data={signalData}
        config={cfg}
        liveTick={activeTick ?? null}
        extraTestMarkers={testMarks}
      />

      {/* Ergonomic Bottom Control Bar: 1-Click AL / SAT + 3 Grouped Action Buttons */}
      <footer className="bg-panel border-t border-hairline px-2.5 py-2 pb-[max(0.5rem,env(safe-area-inset-bottom))] space-y-2 shrink-0">
        {cfg.autonomous_mode ? (
          <div className="h-10 px-3 rounded-lg bg-long/10 border border-long/40 flex items-center justify-between text-xs">
            <span className="text-long font-semibold inline-flex items-center gap-1.5 truncate">
              <Moon className="w-3.5 h-3.5 shrink-0" />
              <span>🌙 Otonom Mod Aktif — Seçili {cfg.enabled_pairs.length} Parite Yönetiliyor</span>
            </span>
            <button
              onClick={() => void handleUpdateConfig({ autonomous_mode: false })}
              className="px-2.5 py-1 rounded bg-elevated border border-hairline text-[11px] text-ink shrink-0"
            >
              Manuele Geç
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2">
            <button
              onClick={() => void handleQuickOrder("BUY")}
              disabled={ordering}
              className="h-10 rounded-lg bg-long/20 hover:bg-long/30 border border-long/60 text-long font-bold text-sm flex items-center justify-center gap-2 transition-colors disabled:opacity-50"
            >
              <span>AL (Buy)</span>
              <span className="text-[10px] font-mono opacity-80">
                {cfg.execution_mode === "BROKER_API" ? "API" : "Test"} • {cfg.max_leverage}x
              </span>
            </button>
            <button
              onClick={() => void handleQuickOrder("SELL")}
              disabled={ordering}
              className="h-10 rounded-lg bg-short/20 hover:bg-short/30 border border-short/60 text-short font-bold text-sm flex items-center justify-center gap-2 transition-colors disabled:opacity-50"
            >
              <span>SAT (Sell)</span>
              <span className="text-[10px] font-mono opacity-80">
                {cfg.execution_mode === "BROKER_API" ? "API" : "Test"} • {cfg.max_leverage}x
              </span>
            </button>
          </div>
        )}

        <div className="grid grid-cols-3 gap-1.5">
          <button
            onClick={() => setDrawer("strategy")}
            className="h-9 px-2 rounded-lg bg-elevated hover:bg-hairline/70 border border-hairline text-xs font-medium text-ink flex items-center justify-center gap-1.5 truncate"
          >
            <BarChart3 className="w-3.5 h-3.5 text-gold shrink-0" />
            <span className="truncate">Strateji & Test</span>
          </button>
          <button
            onClick={() => setDrawer("trades")}
            className="h-9 px-2 rounded-lg bg-elevated hover:bg-hairline/70 border border-hairline text-xs font-medium text-ink flex items-center justify-center gap-1.5 truncate"
          >
            <Briefcase className="w-3.5 h-3.5 text-long shrink-0" />
            <span className="truncate">
              İşlemler ({state?.open_trades?.length ?? 0})
            </span>
          </button>
          <button
            onClick={() => setDrawer("settings")}
            className="h-9 px-2 rounded-lg bg-elevated hover:bg-hairline/70 border border-hairline text-xs font-medium text-ink flex items-center justify-center gap-1.5 truncate"
          >
            <Settings className="w-3.5 h-3.5 text-muted shrink-0" />
            <span className="truncate">Ayarlarım</span>
          </button>
        </div>
      </footer>

      <PersonalDrawers
        tab={drawer}
        onClose={() => setDrawer("none")}
        state={state}
        signalData={signalData}
        testRunning={testRunning}
        showTestMarkers={showTestMarkers}
        onToggleTestMarkers={() => setShowTestMarkers((v) => !v)}
        onRunTest={() => void handleRunTest()}
        onUpdateConfig={(patch) => void handleUpdateConfig(patch)}
        onCloseTrade={(id) => void handleCloseTrade(id)}
      />

      {toast && (
        <div
          className={`fixed top-14 right-3 z-50 px-3 py-2 rounded-lg border text-xs font-medium shadow-xl ${
            toast.tone === "err"
              ? "bg-panel border-short text-short"
              : "bg-panel border-long text-long"
          }`}
        >
          {toast.msg}
        </div>
      )}
    </div>
  );
}
