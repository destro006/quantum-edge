"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { PersonalActionDock, type EditableOrderLevels } from "@/components/personal/PersonalActionDock";
import { PersonalBottomDock } from "@/components/personal/PersonalBottomDock";
import { PersonalChart } from "@/components/personal/PersonalChart";
import { PersonalDrawers, type PersonalDrawerTab } from "@/components/personal/PersonalDrawers";
import { PersonalParameterModal } from "@/components/personal/PersonalParameterModal";
import { PersonalTopBar } from "@/components/personal/PersonalTopBar";
import { PersonalWatchlistRail } from "@/components/personal/PersonalWatchlistRail";
import { getWsBase } from "@/lib/api";
import {
  personalApi,
  type PersonalConfig,
  type PersonalInstrument,
  type PersonalSignalsResponse,
  type PersonalStateResponse,
} from "@/lib/personalApi";

const FALLBACK_CONFIG: PersonalConfig = {
  enabled_pairs: ["XAUUSD", "ETH/USDT", "BTC/USDT"],
  default_symbol: "XAUUSD",
  default_timeframe: "5m",
  autonomous_mode: false,
  execution_mode: "PAPER",
  risk_pct: 0.5,
  max_leverage: 3,
  order_budget_usd: 1000,
  ai_support_enabled: false,
  ai_filter_in_autonomous: false,
  show_tp_sl_lines: true,
  show_past_markers: true,
  show_supertrend: true,
  show_rsi_bands: true,
  show_stoch_rsi: false,
  indicators_config: [],
  strategy_params: {
    min_rr: 1.65,
    sl_atr_mult: 1.35,
    tp1_rr_mult: 1.65,
    tp2_rr_mult: 2.75,
    sensitivity: "BALANCED",
    max_fee_erosion_pct: 15,
    rsi_exhaust_period: 4,
    rsi_overbought: 78,
    rsi_oversold: 22,
  },
};

export function PersonalWorkspaceView() {
  const [state, setState] = useState<PersonalStateResponse | null>(null);
  const [selectedSymbol, setSelectedSymbol] = useState<string>("XAUUSD");
  const [timeframe, setTimeframe] = useState<string>("5m");
  const [signalData, setSignalData] = useState<PersonalSignalsResponse | null>(null);

  const [drawer, setDrawer] = useState<PersonalDrawerTab>("none");
  const [drawerSubTab, setDrawerSubTab] = useState<"positions" | "accounts">("accounts");
  const [paramModalOpen, setParamModalOpen] = useState(false);

  const [watchlistCollapsed, setWatchlistCollapsed] = useState(false);
  const [actionCollapsed, setActionCollapsed] = useState(false);
  const [mobileWatchlistOpen, setMobileWatchlistOpen] = useState(false);
  const [mobileActionOpen, setMobileActionOpen] = useState(false);

  const [editableLevels, setEditableLevels] = useState<EditableOrderLevels | null>(null);
  const [testRunning, setTestRunning] = useState(false);
  const [showTestMarkers, setShowTestMarkers] = useState(false);
  const [ordering, setOrdering] = useState(false);
  const [toast, setToast] = useState<{ msg: string; tone: "ok" | "err" } | null>(null);
  const configReqSeqRef = useRef(0);
  const [liveTicks, setLiveTicks] = useState<
    Record<string, { price: number; bid: number; ask: number; timestamp: number; change_24h_pct?: number }>
  >({});

  const flashToast = useCallback((msg: string, tone: "ok" | "err" = "ok") => {
    setToast({ msg, tone });
    setTimeout(() => setToast(null), 3200);
  }, []);

  const refreshState = useCallback(async () => {
    const seqAtStart = configReqSeqRef.current;
    try {
      const s = await personalApi.getState();
      if (configReqSeqRef.current !== seqAtStart) {
        return;
      }
      setState(s);
      setSelectedSymbol((prev) =>
        s.config.enabled_pairs.includes(prev) ? prev : s.config.default_symbol
      );
    } catch {
      // preserve current UI cleanly
    }
  }, []);

  const refreshChart = useCallback(
    async (sym: string, tf: string, includeAi?: boolean) => {
      try {
        const sigs = await personalApi.getSignals(sym, tf, includeAi);
        setSignalData(sigs);
      } catch {
        // ignore transient fetch errors
      }
    },
    []
  );

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  const cfg = state?.config ?? FALLBACK_CONFIG;

  useEffect(() => {
    void refreshChart(selectedSymbol, timeframe, cfg.ai_support_enabled);
    const timer = setInterval(
      () => void refreshChart(selectedSymbol, timeframe, cfg.ai_support_enabled),
      15000
    );
    return () => clearInterval(timer);
  }, [selectedSymbol, timeframe, cfg.ai_support_enabled, refreshChart]);

  // Scoped 60fps WebSocket tick listener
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

  const handleUpdateConfig = async (patch: Partial<PersonalConfig>) => {
    try {
      const updated = await personalApi.updateConfig(patch);
      setState((prev) => (prev ? { ...prev, config: updated } : prev));
      void refreshState();
      void refreshChart(selectedSymbol, timeframe, updated.ai_support_enabled);
    } catch {
      flashToast("Ayar kaydedilemedi", "err");
    }
  };

  const handleReorderPairs = async (nextOrder: string[]) => {
    const cleanOrder = Array.from(new Set(nextOrder)).filter(Boolean);
    if (cleanOrder.length === 0) return;
    const reqId = ++configReqSeqRef.current;

    // Immediate zero-snap-back optimistic reorder on both config and rendered cards
    setState((prev) => {
      if (!prev) return prev;
      const bySym = new Map(prev.instruments.map((inst) => [inst.symbol, inst]));
      const orderedInsts = cleanOrder
        .map((sym) => bySym.get(sym))
        .filter((item): item is PersonalInstrument => Boolean(item));
      return {
        ...prev,
        config: { ...prev.config, enabled_pairs: cleanOrder },
        instruments: orderedInsts,
      };
    });

    try {
      const updated = await personalApi.updateConfig({ enabled_pairs: cleanOrder });
      if (configReqSeqRef.current !== reqId) return;
      setState((prev) => (prev ? { ...prev, config: updated } : prev));
    } catch {
      flashToast("Sıralama kaydedilemedi", "err");
      configReqSeqRef.current += 1;
      void refreshState();
    }
  };

  const handleRemovePair = async (sym: string) => {
    const cur = state?.config.enabled_pairs ?? cfg.enabled_pairs;
    if (!cur.includes(sym)) return;
    if (cur.length <= 1) {
      flashToast("En az 1 parite aktif kalmalı", "err");
      return;
    }

    const nextOrder = cur.filter((s) => s !== sym);
    const curDefault = state?.config.default_symbol ?? cfg.default_symbol;
    const nextDefault = curDefault === sym ? nextOrder[0] : curDefault;
    const nextSelected = selectedSymbol === sym ? nextOrder[0] : selectedSymbol;

    if (selectedSymbol === sym) {
      setSelectedSymbol(nextSelected);
    }

    const reqId = ++configReqSeqRef.current;
    setState((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        config: {
          ...prev.config,
          enabled_pairs: nextOrder,
          default_symbol: nextDefault,
        },
        instruments: prev.instruments.filter((inst) => inst.symbol !== sym),
      };
    });

    try {
      const updated = await personalApi.updateConfig({
        enabled_pairs: nextOrder,
        default_symbol: nextDefault,
      });
      if (configReqSeqRef.current !== reqId) return;
      setState((prev) => (prev ? { ...prev, config: updated } : prev));
    } catch {
      flashToast("Parite kaldırılamadı", "err");
      configReqSeqRef.current += 1;
      void refreshState();
    }
  };

  const handleTogglePair = async (sym: string) => {
    const cur = state?.config.enabled_pairs ?? cfg.enabled_pairs;
    if (cur.includes(sym)) {
      await handleRemovePair(sym);
      return;
    }

    const nextOrder = [...cur, sym];
    const reqId = ++configReqSeqRef.current;

    // Optimistically synthesize & append new watchlist card immediately
    setState((prev) => {
      if (!prev) return prev;
      const meta = prev.all_pairs.find((p) => p.symbol === sym);
      const tk = liveTicks[sym];
      const decimals =
        sym === "BTC/USDT" || sym === "XAUUSD" || sym === "NAS100" || sym === "US30" || sym === "XAGUSD"
          ? 2
          : sym.includes("JPY")
            ? 3
            : sym.includes("DOGE") || sym.includes("XRP")
              ? 4
              : sym.includes("/")
                ? 2
                : 5;
      const placeholder: PersonalInstrument = {
        symbol: sym,
        display_name: meta?.display_name ?? sym,
        asset_class: meta?.asset_class ?? "FOREX",
        decimals,
        price: tk?.price ?? null,
        daily_change_pct: tk?.change_24h_pct ?? 0,
        status: tk ? "LIVE" : "WAIT",
        trend_bias: "İZLE",
      };
      const alreadyHas = prev.instruments.some((i) => i.symbol === sym);
      return {
        ...prev,
        config: { ...prev.config, enabled_pairs: nextOrder },
        instruments: alreadyHas ? prev.instruments : [...prev.instruments, placeholder],
      };
    });

    try {
      await personalApi.updateConfig({ enabled_pairs: nextOrder });
      if (configReqSeqRef.current !== reqId) return;
      const fresh = await personalApi.getState();
      if (configReqSeqRef.current !== reqId) return;
      setState(fresh);
    } catch {
      flashToast("Parite eklenemedi", "err");
      configReqSeqRef.current += 1;
      void refreshState();
    }
  };

  const handleQuickOrder = async (
    direction: "BUY" | "SELL",
    opts: {
      budget_usd: number;
      risk_pct: number;
      leverage: number;
      entry_price?: number;
      stop_loss?: number;
      tp1?: number;
      tp2?: number;
    }
  ) => {
    if (ordering) return;
    setOrdering(true);
    try {
      const trade = await personalApi.placeOrder({
        symbol: selectedSymbol,
        direction,
        timeframe,
        ...opts,
      });
      flashToast(
        `${trade.symbol} ${direction === "BUY" ? "AL" : "SAT"} emri iletildi (${trade.broker} · ${Math.round(trade.leverage)}x)`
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
      await personalApi.runTest(timeframe === "1m" ? "5m" : timeframe);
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

  const activeIndicatorCount = useMemo(
    () => (cfg.indicators_config || []).filter((i) => i.enabled).length,
    [cfg.indicators_config]
  );
  const activeIsQuarantined = Boolean(
    signalData?.is_quarantined ??
      state?.instruments?.find((i) => i.symbol === selectedSymbol)?.is_quarantined
  );

  return (
    <div
      data-testid="personal-cockpit-root"
      className="h-dvh w-screen overflow-hidden flex flex-col bg-canvas text-ink select-none"
    >
      {/* Balanced 48px Top Command Bar */}
      <PersonalTopBar
        config={cfg}
        allPairs={state?.all_pairs ?? []}
        selectedSymbol={selectedSymbol}
        timeframe={timeframe}
        curPrice={curPrice}
        curChg={curChg}
        spreadPips={signalData?.tick?.spread_pips}
        decimals={dec}
        activeIndicatorCount={activeIndicatorCount}
        isQuarantined={activeIsQuarantined}
        onSelectSymbol={setSelectedSymbol}
        onSelectTimeframe={setTimeframe}
        onTogglePair={handleTogglePair}
        onToggleAiSupport={() => void handleUpdateConfig({ ai_support_enabled: !cfg.ai_support_enabled })}
        onToggleAutonomous={(auto) => void handleUpdateConfig({ autonomous_mode: auto })}
        onOpenParams={() => setParamModalOpen(true)}
        onOpenDrawer={(t, sub) => {
          if (sub) setDrawerSubTab(sub);
          setDrawer(t);
        }}
        onToggleMobileWatchlist={() => setMobileWatchlistOpen(true)}
        onToggleMobileAction={() => setMobileActionOpen(true)}
      />

      {/* 3-Zone Modular Trading Cockpit */}
      <main className="flex-1 flex min-h-0 min-w-0 overflow-hidden">
        {/* Zone 1: Left Mini Watchlist & Signal Rail (220px collapsible) */}
        <PersonalWatchlistRail
          instruments={state?.instruments ?? []}
          allPairs={state?.all_pairs ?? []}
          enabledPairs={cfg.enabled_pairs}
          selectedSymbol={selectedSymbol}
          liveTicks={liveTicks}
          collapsed={watchlistCollapsed}
          mobileOpen={mobileWatchlistOpen}
          onToggleCollapse={() => setWatchlistCollapsed((v) => !v)}
          onCloseMobile={() => setMobileWatchlistOpen(false)}
          onSelectSymbol={setSelectedSymbol}
          onTogglePair={(sym) => void handleTogglePair(sym)}
          onRemovePair={(sym) => void handleRemovePair(sym)}
          onReorderPairs={(next) => void handleReorderPairs(next)}
        />

        {/* Zone 2: Center Candlestick Canvas + Collapsible Bottom Mini-Dock */}
        <div className="flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden">
          <PersonalChart
            data={signalData}
            config={cfg}
            liveTick={activeTick ?? null}
            extraTestMarkers={testMarks}
            editableLevels={editableLevels}
          />
          <PersonalBottomDock
            openTrades={state?.open_trades ?? []}
            markers={signalData?.markers ?? []}
            latestTest={state?.latest_test ?? null}
            testRunning={testRunning}
            showTestMarkers={showTestMarkers}
            onToggleTestMarkers={() => setShowTestMarkers((v) => !v)}
            onRunTest={() => void handleRunTest()}
            onCloseTrade={(id) => void handleCloseTrade(id)}
          />
        </div>

        {/* Zone 3: Right Modular Action & Conditional AI Copilot Dock (320px-340px) */}
        <PersonalActionDock
          symbol={selectedSymbol}
          signalData={signalData}
          config={cfg}
          curPrice={curPrice}
          ordering={ordering}
          collapsed={actionCollapsed}
          mobileOpen={mobileActionOpen}
          levels={editableLevels}
          liveOrderGuard={state?.live_order_guard ?? null}
          onLevelsChange={setEditableLevels}
          onToggleCollapse={() => setActionCollapsed((v) => !v)}
          onCloseMobile={() => setMobileActionOpen(false)}
          onQuickOrder={(dir, opts) => void handleQuickOrder(dir, opts)}
          onUpdateConfig={(patch) => void handleUpdateConfig(patch)}
        />
      </main>

      {/* Parameter & Custom Indicator Builder Modal */}
      <PersonalParameterModal
        open={paramModalOpen}
        config={cfg}
        onClose={() => setParamModalOpen(false)}
        onSave={handleUpdateConfig}
      />

      {/* Side Drawers: Strateji Testi / İşlemler & Borsa API / Ayarlar */}
      <PersonalDrawers
        tab={drawer}
        initialTradesSubTab={drawerSubTab}
        onClose={() => setDrawer("none")}
        state={state}
        signalData={signalData}
        testRunning={testRunning}
        showTestMarkers={showTestMarkers}
        onToggleTestMarkers={() => setShowTestMarkers((v) => !v)}
        onRunTest={() => void handleRunTest()}
        onUpdateConfig={(patch) => void handleUpdateConfig(patch)}
        onCloseTrade={(id) => void handleCloseTrade(id)}
        onAccountsChanged={() => void refreshState()}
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
