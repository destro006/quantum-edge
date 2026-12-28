"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Bot,
  Brain,
  Briefcase,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Columns2,
  FlaskConical,
  ListFilter,
  Lock,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Target,
  Wallet,
  X,
} from "lucide-react";
import {
  AiInstantExecutionBlock,
  triggerNativeSuccessHaptic,
  type NormalizedAiOrderLevels,
} from "@/components/AiInstantExecutionBlock";
import { openMobileAppSettings } from "@/components/mobile/MobileAppSettingsSheet";
import { MT5LotPicker, SizeDisplayToggle, useSizeDisplayMode } from "@/components/MT5LotPicker";
import {
  normalizeOrderLevelsForDirection,
  type EditableOrderLevels,
} from "@/components/personal/PersonalActionDock";
import { PersonalChart } from "@/components/personal/PersonalChart";
import { SimulationLabView } from "@/components/SimulationLabView";
import { AiSimulationPerformanceCenter } from "@/components/simulation/AiSimulationPerformanceCenter";
import { AIAutopilotDock, AIAutopilotMasterButton } from "@/components/autopilot/AIAutopilotDock";
import { PoolUniverseReportView } from "@/components/pool/PoolUniverseReportView";
import { BacktestLabView } from "@/components/test/BacktestLabView";
import { LiveThreeModeArenaView } from "@/components/test/LiveThreeModeArenaView";
import { ensureArenaServiceWorkerRegistered, maybeShowNativeArenaNotification } from "@/lib/arenaApi";
import { dispatchAutopilotDelta, openRightSideAiAutopilotTab } from "@/lib/autopilotApi";
import { dispatchPoolDelta } from "@/lib/poolApi";
import { formatEngineCycleBadgeTr, hydrateEngineVersion } from "@/lib/version";
import {
  OpenPositionDistressBadge,
  TradeRiskWarningBanner,
} from "@/components/TradeRiskWarningBanner";
import {
  readSharedPairContext,
  saveSharedPairContext,
  WorkspaceSwitcher,
} from "@/components/WorkspaceSwitcher";
import { useFoldableCockpit } from "@/hooks/useFoldableCockpit";
import { computeReconnectDelayMs, getWsBase } from "@/lib/api";
import { openQuantumSpecialist } from "@/lib/assistantApi";
import { LocaleNumberInput, normalizeDecimalDraft, parseLocaleNumber } from "@/lib/num";
import { attachWsWakeAndHeartbeat } from "@/lib/wsHeartbeat";
import {
  computeLiveLotOrderMetrics,
  DEFAULT_TRADE_USD,
  evaluateOpenPositionDistress,
  evaluatePreTradeDangers,
  formatLotLabel,
  formatSizeByDisplayMode,
  formatUsdAmount,
  getLotSpec,
  normalizeLot,
  usdBudgetToLotsAndUnits,
  usdPerPriceUnitPerLot,
  type Mt5MarginLeverage,
} from "@/lib/lots";
import type { PersonalConfig, PersonalTestRun } from "@/lib/personalApi";
import {
  testWorkspaceApi,
  type TestWorkspaceConfig,
  type TestWorkspaceSignalsResponse,
  type TestWorkspaceStateResponse,
  type TestWorkspaceTrade,
  type WalkForwardPairSummary,
} from "@/lib/testWorkspaceApi";
import { useTerminalStore } from "@/store/useTerminalStore";

export type TestSubViewId = "live" | "arena" | "autosim" | "backtest" | "pool";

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

const VALID_TIMEFRAME_IDS = ["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"];

const PAIR_GROUPS: { key: string; title: string; match: (ac: string) => boolean }[] = [
  { key: "CRYPTO", title: "Kripto", match: (c) => c === "CRYPTO" },
  { key: "METAL", title: "Emtia", match: (c) => c === "COMMODITY" || c === "METALS" || c === "METAL" },
  { key: "FOREX", title: "Forex", match: (c) => c === "FOREX" },
  { key: "INDEX", title: "Endeks", match: (c) => c === "INDEX" || c === "INDICES" },
];

const DEFAULT_TEST_CFG: TestWorkspaceConfig = {
  starting_balance_usd: 100,
  order_budget_usd: 100,
  risk_pct: 1.0,
  max_leverage: 3,
  mt5_margin_leverage: 200,
  default_symbol: "XAUUSD",
  default_timeframe: "5m",
  autonomous_enabled: true,
  autonomous_mode_preset: "ACTIVE",
  autonomous_stake_usd: 20,
  autonomous_strategy: "PRO",
  autonomous_scope: "ALL_LIVE",
  buy_sell_ai_mode: true,
  max_open_test_positions: 4,
};

function formatCloseReasonBadge(reason: string | null | undefined): { label: string; cls: string } {
  const r = String(reason || "").toUpperCase();
  if (r.includes("TAKE_PROFIT_2") || r === "TP2") {
    return { label: "TP2 Kâr Al", cls: "bg-long/15 border-long/45 text-long" };
  }
  if (r.includes("TAKE_PROFIT_1") || r === "TP1") {
    return { label: "TP1 (%30)", cls: "bg-long/15 border-long/45 text-long" };
  }
  if (r.includes("REVERSAL")) {
    return { label: "AI Ters Dönüş Çıkışı", cls: "bg-[#38BDF8]/15 border-[#38BDF8]/45 text-[#38BDF8]" };
  }
  if (r.includes("TRAILING")) {
    return { label: "İz Süren Stop", cls: "bg-gold/15 border-gold/45 text-gold" };
  }
  if (r.includes("STOP_LOSS") || r === "SL") {
    return { label: "SL Zarar Kes", cls: "bg-short/15 border-short/45 text-short" };
  }
  return { label: "Manuel Kapatıldı", cls: "bg-[#151C28] border-[#28364D] text-ink" };
}

function formatShortTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleTimeString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "—";
  }
}

let _cachedTestState: TestWorkspaceStateResponse | null = null;
const _testSignalsLru = new Map<string, TestWorkspaceSignalsResponse>();
const MAX_TEST_LRU = 12;

function getTestSignalsLru(key: string): TestWorkspaceSignalsResponse | undefined {
  const hit = _testSignalsLru.get(key);
  if (hit) {
    _testSignalsLru.delete(key);
    _testSignalsLru.set(key, hit);
  }
  return hit;
}

function setTestSignalsLru(key: string, val: TestWorkspaceSignalsResponse): void {
  if (_testSignalsLru.has(key)) {
    _testSignalsLru.delete(key);
  } else if (_testSignalsLru.size >= MAX_TEST_LRU) {
    const oldest = _testSignalsLru.keys().next().value;
    if (oldest !== undefined) _testSignalsLru.delete(oldest);
  }
  _testSignalsLru.set(key, val);
}

export function TestSimulationWorkspaceView() {
  const { isFoldableUnfolded } = useFoldableCockpit();
  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";

  const [subView, setSubView] = useState<TestSubViewId>(() => {
    if (typeof window !== "undefined") {
      const tab = new URLSearchParams(window.location.search).get("tab");
      if (tab === "arena") return "arena";
    }
    return "live";
  });
  const [state, setState] = useState<TestWorkspaceStateResponse | null>(() => _cachedTestState);
  const [selectedSymbol, setSelectedSymbol] = useState<string>(
    () => readSharedPairContext()?.symbol || _cachedTestState?.config.default_symbol || "XAUUSD"
  );
  const [timeframe, setTimeframe] = useState<string>(
    () => readSharedPairContext()?.timeframe || _cachedTestState?.config.default_timeframe || "5m"
  );
  const [signalData, setSignalData] = useState<TestWorkspaceSignalsResponse | null>(() => {
    const initSym = readSharedPairContext()?.symbol || _cachedTestState?.config.default_symbol || "XAUUSD";
    const initTf = readSharedPairContext()?.timeframe || _cachedTestState?.config.default_timeframe || "5m";
    return getTestSignalsLru(`${initSym}:${initTf}`) ?? null;
  });

  const [pairPopoverOpen, setPairPopoverOpen] = useState(false);
  const [pairQuery, setPairQuery] = useState("");
  const [pairCategory, setPairCategory] = useState<string>("ALL");

  // Left 17-Pair Watchlist Rail & Live AI Self-Training UI State
  const [railCollapsed, setRailCollapsed] = useState(false);
  const [mobileWatchlistOpen, setMobileWatchlistOpen] = useState(false);
  const [railSearch, setRailSearch] = useState("");
  const [railFilter, setRailFilter] = useState<"ALL" | "LIVE" | "CRYPTO" | "FX_METAL">("ALL");
  const [tickFlashBySym, setTickFlashBySym] = useState<Record<string, "up" | "down">>({});
  const [brainLearningPulse, setBrainLearningPulse] = useState(false);
  const [traderLogExpanded, setTraderLogExpanded] = useState(true);
  const [autoStakeText, setAutoStakeText] = useState<string>("20");

  const [activeSide, setActiveSide] = useState<"BUY" | "SELL">("BUY");
  const [lotBySymbol, setLotBySymbol] = useState<Record<string, number>>({});
  const [usdBySymbol, setUsdBySymbol] = useState<Record<string, number>>({});
  const [budgetUsd, setBudgetUsd] = useState<number>(100);
  const [riskPct, setRiskPct] = useState<number>(1.0);
  const [cryptoLeverage, setCryptoLeverage] = useState<number>(3);
  const [mt5MarginLeverage, setMt5MarginLeverage] = useState<Mt5MarginLeverage>(200);
  const [editableLevels, setEditableLevels] = useState<EditableOrderLevels | null>(null);
  const [levelSyncMode, setLevelSyncMode] = useState<"live" | "locked">("live");
  const [handoffBanner, setHandoffBanner] = useState<string | null>(null);

  const [testBalText, setTestBalText] = useState<string>("100");
  const [testBalFocused, setTestBalFocused] = useState<boolean>(false);
  const [editBalOpen, setEditBalOpen] = useState<boolean>(false);

  const [ordering, setOrdering] = useState(false);
  const [dockTab, setDockTab] = useState<"ai_center" | "open" | "history">("ai_center");
  const [dailyHistoryOnly, setDailyHistoryOnly] = useState(true);
  const [dockExpanded, setDockExpanded] = useState(true);
  const [foldableSplitOpen, setFoldableSplitOpen] = useState(true);
  const [mobileTicketOpen, setMobileTicketOpen] = useState(false);
  const [mobilePositionsOpen, setMobilePositionsOpen] = useState(false);

  // Backtest Sub-View State ($100 Default Capital, $1+ Unlocked, Pro Motors + Personal/AI)
  const [btMode, setBtMode] = useState<"PERSONAL" | "WALK_FORWARD">("WALK_FORWARD");
  const [btTimeframe, setBtTimeframe] = useState<string>("15m");
  const [btSymbol, setBtSymbol] = useState<string>("ALL");
  const [btFamily, setBtFamily] = useState<string>("ALL");
  const [btCapitalText, setBtCapitalText] = useState<string>("100");
  const [btRiskPct, setBtRiskPct] = useState<number>(1.0);
  const [btAiMode, setBtAiMode] = useState<boolean>(true);
  const [btIncludeFees, setBtIncludeFees] = useState<boolean>(true);
  const [btBusy, setBtBusy] = useState<boolean>(false);
  const [btApplyBusy, setBtApplyBusy] = useState<boolean>(false);
  const [killSwitchActive, setKillSwitchActive] = useState<boolean>(false);
  const [wfResult, setWfResult] = useState<{
    pairs_evaluated?: number;
    post_fee_net_profit_pct?: number;
    avg_post_fee_pf?: number;
    multi_regime_passed_pairs?: number;
    rows: WalkForwardPairSummary[];
  } | null>(null);
  const [personalBtResult, setPersonalBtResult] = useState<PersonalTestRun | null>(null);
  const [btSummary, setBtSummary] = useState<
    import("@/lib/testWorkspaceApi").NormalizedBacktestSummary | null
  >(null);

  const [toast, setToast] = useState<{ msg: string; tone: "ok" | "err" } | null>(null);
  const [liveTicks, setLiveTicks] = useState<
    Record<
      string,
      {
        price: number;
        bid: number;
        ask: number;
        timestamp: number;
        change_24h_pct?: number;
        status?: string;
        market_open?: boolean;
        reopens_at_tr?: string;
        is_fallback?: boolean;
      }
    >
  >({});

  const initializedQueryRef = useRef(false);
  const hasExplicitSymbolRef = useRef(false);

  const flashToast = useCallback((msg: string, tone: "ok" | "err" = "ok") => {
    setToast({ msg, tone });
    window.setTimeout(() => setToast(null), 3400);
  }, []);

  const refreshState = useCallback(async () => {
    try {
      const s = await testWorkspaceApi.getState();
      _cachedTestState = s;
      setState(s);
      if (s.latest_backtest && !personalBtResult) {
        setPersonalBtResult(s.latest_backtest);
      }
      if (s.ai_training_telemetry) {
        hydrateEngineVersion(s.ai_training_telemetry);
      }
      if (!testBalFocused) {
        setTestBalText(String(s.summary.starting_balance_usd ?? 100));
      }
      if (!hasExplicitSymbolRef.current && s.config.default_symbol) {
        setSelectedSymbol(s.config.default_symbol);
      }
    } catch {
      // preserve current state on transient failure
    }
  }, [personalBtResult, testBalFocused]);

  const refreshSignals = useCallback(async (sym: string, tf: string) => {
    const lruKey = `${sym}:${tf}`;
    const cached = getTestSignalsLru(lruKey);
    if (cached) {
      setSignalData((prev) => (prev?.symbol === sym && prev?.timeframe === tf ? prev : cached));
    }
    try {
      const sigs = await testWorkspaceApi.getSignals(sym, tf);
      setTestSignalsLru(lruKey, sigs);
      setSignalData(sigs);
    } catch {
      // ignore transient error
    }
  }, []);

  // Read URL params (`?symbol=...&tf=...&side=...&lot=...&sl=...&tp1=...&tp2=...&tab=...`) or shared pair context
  useEffect(() => {
    if (initializedQueryRef.current) return;
    initializedQueryRef.current = true;
    try {
      const qs = new URLSearchParams(window.location.search);
      const tabParam = qs.get("tab")?.trim().toLowerCase();
      if (tabParam === "autosim" || tabParam === "sim") setSubView("autosim");
      else if (tabParam === "backtest" || tabParam === "wf") setSubView("backtest");
      if (qs.get("autopilot") === "1") {
        setRightDockMode("autopilot");
        if (window.innerWidth < 1024) setMobileTicketOpen(true);
      }

      const shared = readSharedPairContext();
      const symParam = qs.get("symbol")?.trim().toUpperCase() || shared?.symbol;
      const tfParam = qs.get("tf")?.trim().toLowerCase() || shared?.timeframe;

      if (symParam) {
        hasExplicitSymbolRef.current = true;
        setSelectedSymbol(symParam);
      }
      if (tfParam && VALID_TIMEFRAME_IDS.includes(tfParam)) {
        setTimeframe(tfParam);
      }

      const sideParam = qs.get("side")?.trim().toUpperCase();
      const lotParam = Number(qs.get("lot"));
      const budgetParam = Number(qs.get("budget"));
      const entryParam = Number(qs.get("entry"));
      const slParam = Number(qs.get("sl"));
      const tp1Param = Number(qs.get("tp1"));
      const tp2Param = Number(qs.get("tp2"));
      const levParam = Number(qs.get("lev"));
      const mt5LevParam = Number(qs.get("mt5lev"));
      const autoExecParam = qs.get("autoexec") === "1";

      if (sideParam === "BUY" || sideParam === "SELL") {
        setActiveSide(sideParam);
        const targetS = symParam || "XAUUSD";
        const targetTf = tfParam && VALID_TIMEFRAME_IDS.includes(tfParam) ? tfParam : "5m";
        const normLotParam =
          Number.isFinite(lotParam) && lotParam > 0
            ? normalizeLot(targetS, lotParam, true)
            : undefined;
        if (normLotParam) {
          setLotBySymbol((prev) => ({
            ...prev,
            [targetS]: normLotParam,
          }));
        }
        if (Number.isFinite(budgetParam) && budgetParam >= 1) {
          if (normLotParam) {
            setBudgetUsd(budgetParam);
          } else {
            setUsdBySymbol((prev) => ({
              ...prev,
              [targetS]: Number(budgetParam.toFixed(2)),
            }));
          }
        }
        if (Number.isFinite(levParam) && levParam >= 1) {
          setCryptoLeverage(Math.min(20, Math.round(levParam)));
        }
        if (mt5LevParam === 100 || mt5LevParam === 200 || mt5LevParam === 500) {
          setMt5MarginLeverage(mt5LevParam);
        }
        const hasFullLevels =
          Number.isFinite(entryParam) &&
          entryParam > 0 &&
          Number.isFinite(slParam) &&
          slParam > 0 &&
          Number.isFinite(tp1Param) &&
          tp1Param > 0 &&
          Number.isFinite(tp2Param) &&
          tp2Param > 0;
        if (hasFullLevels) {
          setLevelSyncMode("locked");
          setEditableLevels({
            entry: entryParam,
            sl: slParam,
            tp1: tp1Param,
            tp2: tp2Param,
          });
        }

        if (autoExecParam) {
          try {
            const cleanQs = new URLSearchParams(window.location.search);
            cleanQs.delete("autoexec");
            const nextUrl = cleanQs.toString() ? `/test?${cleanQs.toString()}` : "/test";
            window.history.replaceState(null, "", nextUrl);
          } catch {
            // ignore
          }
          void testWorkspaceApi
            .placeOrder({
              symbol: targetS,
              direction: sideParam,
              timeframe: targetTf,
              ...(hasFullLevels
                ? {
                    entry_price: entryParam,
                    stop_loss: slParam,
                    tp1: tp1Param,
                    tp2: tp2Param,
                  }
                : {}),
              ...(normLotParam ? { lot_size: normLotParam } : {}),
              ...(Number.isFinite(budgetParam) && budgetParam >= 1 ? { budget_usd: budgetParam } : {}),
              ...(Number.isFinite(levParam) && levParam >= 1 ? { leverage: Math.min(20, Math.round(levParam)) } : {}),
              ...(mt5LevParam === 100 || mt5LevParam === 200 || mt5LevParam === 500
                ? { mt5_margin_leverage: mt5LevParam }
                : {}),
            })
            .then((tr) => {
              triggerNativeSuccessHaptic();
              void refreshState();
              flashToast(
                `✅ ${tr.symbol} ${sideParam} (${formatLotLabel(tr.symbol, tr.lot_size ?? tr.quantity)}) AI seviyeleriyle Test & Simülasyon'da açıldı · SL: ${tr.stop_loss} · TP1: ${tr.tp1}`
              );
            })
            .catch((err) => {
              flashToast(err instanceof Error ? err.message : "Test emri açılamadı", "err");
            });
        } else {
          setHandoffBanner(
            `${targetS} ${sideParam} emir taslağı yüklendi — tek dokunuşla sıfır riskli canlı test işlemi açabilirsiniz.`
          );
          if (window.innerWidth < 1024 && !(window.innerWidth >= 700 && window.innerWidth <= 1120)) {
            setMobileTicketOpen(true);
          }
        }
      }
    } catch {
      // ignore
    }
    void refreshState();
  }, [refreshState]);

  // Keep shared pair context synced across workspaces & Specialist
  useEffect(() => {
    saveSharedPairContext(selectedSymbol, timeframe);
    window.dispatchEvent(
      new CustomEvent("qe:personal-context", {
        detail: { symbol: selectedSymbol, timeframe },
      })
    );
  }, [selectedSymbol, timeframe]);

  // Listen to Quantum Specialist cross-route effects on `/test`
  const [rightDockMode, setRightDockMode] = useState<"manual" | "autopilot">("manual");
  useEffect(() => {
    const onOpenAp = (ev: Event) => {
      const sc = (ev as CustomEvent<{ scope?: string }>).detail?.scope;
      if (!sc || sc === "TEST") setRightDockMode("autopilot");
    };
    window.addEventListener("qe:open-ai-autopilot-tab", onOpenAp);
    return () => window.removeEventListener("qe:open-ai-autopilot-tab", onOpenAp);
  }, []);
  useEffect(() => {
    const onEffects = (ev: Event) => {
      const eff = (ev as CustomEvent<{
        select_tab?: string;
        select_symbol?: string;
        select_timeframe?: string;
        refresh_personal?: boolean;
        refresh_pro?: boolean;
      }>).detail;
      if (!eff) return;
      if (eff.select_tab === "autosim" || eff.select_tab === "simulation") setSubView("autosim");
      else if (eff.select_tab === "backtest") setSubView("backtest");
      else if (eff.select_tab === "live") setSubView("live");
      if (eff.select_symbol) {
        hasExplicitSymbolRef.current = true;
        setSelectedSymbol(eff.select_symbol);
      }
      if (eff.select_timeframe) setTimeframe(eff.select_timeframe);
      void refreshState();
    };
    window.addEventListener("qe:specialist-effects", onEffects);
    return () => window.removeEventListener("qe:specialist-effects", onEffects);
  }, [refreshState]);

  // Poll live chart signals & state when on Live Test tab
  useEffect(() => {
    if (subView !== "live") return;
    void refreshSignals(selectedSymbol, timeframe);
    const sigTimer = window.setInterval(() => void refreshSignals(selectedSymbol, timeframe), 2800);
    const stTimer = window.setInterval(() => void refreshState(), 3500);
    return () => {
      window.clearInterval(sigTimer);
      window.clearInterval(stTimer);
    };
  }, [subView, selectedSymbol, timeframe, refreshSignals, refreshState]);

  // Hydrate SimLab store when user switches to `autosim` sub-view
  useEffect(() => {
    if (subView !== "autosim") return;
    const st = useTerminalStore.getState();
    void st.fetchSimState();
    void st.fetchSignalSimReport();
    if (st.instruments.length === 0) {
      void st.bootstrap();
    }
  }, [subView]);

  // Live 60fps WebSocket tick stream + test_workspace_update listener
  useEffect(() => {
    void ensureArenaServiceWorkerRegistered();
    let ws: WebSocket | null = null;
    let alive = true;
    let attempt = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (!alive) return;
      if (timer) clearTimeout(timer);
      try {
        ws?.close();
      } catch {
        // ignore
      }
      ws = new WebSocket(getWsBase());
      ws.onopen = () => {
        attempt = 0;
        wakeHandle.markRx();
      };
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
          if (msg.type === "kill_switch_update" && msg.data) {
            setKillSwitchActive(Boolean(msg.data.kill_switch_active));
            return;
          }
          if (msg.type === "trigger_alert_fired" && msg.data?.message_tr) {
            flashToast(String(msg.data.message_tr), "ok");
            return;
          }
          if ((msg.type === "tick_batch" || msg.type === "ticks_delta") && Array.isArray(msg.data?.ticks)) {
            const incomingTicks = msg.data.ticks;
            useTerminalStore.getState().applyTicksDelta({ ticks: incomingTicks, latencyMs: 5 });
            setLiveTicks((prev) => {
              const next = msg.type === "ticks_delta" ? { ...prev } : {};
              const flashes: Record<string, "up" | "down"> = {};
              for (const tk of incomingTicks) {
                const newPx = Number(tk.price);
                const oldPx = prev[tk.symbol]?.price;
                if (oldPx !== undefined && Number.isFinite(newPx) && Math.abs(newPx - oldPx) > 1e-9) {
                  flashes[tk.symbol] = newPx > oldPx ? "up" : "down";
                }
                next[tk.symbol] = {
                  price: newPx,
                  bid: Number(tk.bid),
                  ask: Number(tk.ask),
                  timestamp: Number(tk.timestamp || Math.floor(Date.now() / 1000)),
                  change_24h_pct: Number(tk.change_24h_pct ?? prev[tk.symbol]?.change_24h_pct ?? 0),
                  status: tk.status ? String(tk.status) : prev[tk.symbol]?.status,
                  market_open:
                    typeof tk.market_open === "boolean" ? tk.market_open : prev[tk.symbol]?.market_open,
                  reopens_at_tr: tk.reopens_at_tr ? String(tk.reopens_at_tr) : prev[tk.symbol]?.reopens_at_tr,
                  is_fallback: Boolean(tk.is_fallback),
                };
              }
              if (Object.keys(flashes).length > 0) {
                setTickFlashBySym((fPrev) => ({ ...fPrev, ...flashes }));
                window.setTimeout(() => {
                  setTickFlashBySym((fCur) => {
                    const cleaned = { ...fCur };
                    for (const k of Object.keys(flashes)) {
                      delete cleaned[k];
                    }
                    return cleaned;
                  });
                }, 360);
              }
              return next;
            });
            return;
          } else if (msg.type === "test_positions_delta" && msg.data) {
            setState((prev) => {
              if (!prev) return prev;
              const nextOpen = Array.isArray(msg.data.open_trades) ? msg.data.open_trades : prev.open_trades;
              const nextClosed = Array.isArray(msg.data.closed_trades) ? msg.data.closed_trades : prev.closed_trades;
              const nextLog = Array.isArray(msg.data.trader_activity_log)
                ? msg.data.trader_activity_log
                : prev.trader_activity_log;
              const updated = {
                ...prev,
                open_trades: nextOpen,
                closed_trades: nextClosed,
                trader_activity_log: nextLog,
              };
              _cachedTestState = updated;
              return updated;
            });
            void refreshState();
          } else if (msg.type === "brain_learning_delta" && msg.data) {
            setBrainLearningPulse(true);
            window.setTimeout(() => setBrainLearningPulse(false), 2000);
            if (msg.data.brain_state) {
              useTerminalStore.getState().setBrainState(msg.data.brain_state);
            }
            setState((prev) => {
              if (!prev) return prev;
              const prevTel = prev.ai_training_telemetry;
              return {
                ...prev,
                ai_training_telemetry: {
                  total_lessons: Number(msg.data.total_lessons ?? prevTel?.total_lessons ?? 0),
                  test_trained_trades: Number(msg.data.ml_samples ?? prevTel?.test_trained_trades ?? 0),
                  ml_samples: Number(msg.data.ml_samples ?? prevTel?.ml_samples ?? 0),
                  brain_version: Number(msg.data.brain_version ?? prevTel?.brain_version ?? 1),
                  active_rules_count: Number(msg.data.active_rules_count ?? prevTel?.active_rules_count ?? 0),
                  last_lesson_tr: String(msg.data.ai_lesson_tr ?? prevTel?.last_lesson_tr ?? ""),
                  last_trained_at: new Date().toISOString(),
                },
              };
            });
          } else if (msg.type === "test_workspace_update") {
            void refreshState();
          } else if (msg.type === "sim_update") {
            useTerminalStore.getState().applySimUpdate(msg.data);
          } else if (msg.type === "signal_sim_update") {
            useTerminalStore.getState().setSignalSimReport(msg.data);
          } else if (msg.type === "system_version" && msg.data) {
            hydrateEngineVersion(msg.data);
          } else if (msg.type === "one_click_progress" || msg.type === "one_click_complete") {
            if (msg.data) hydrateEngineVersion(msg.data);
            window.dispatchEvent(new CustomEvent("qe:one-click-ws", { detail: msg }));
          } else if (msg.type === "hourly_blind_completed") {
            if (msg.data) hydrateEngineVersion(msg.data);
            window.dispatchEvent(new CustomEvent("qe:hourly-blind-ws", { detail: msg }));
          } else if (msg.type === "arena_delta" || msg.type === "arena_daily_push") {
            if (msg.data) hydrateEngineVersion(msg.data);
            if (msg.type === "arena_daily_push" && msg.data) {
              void maybeShowNativeArenaNotification(msg.data, false);
            }
            window.dispatchEvent(new CustomEvent("qe:arena-ws", { detail: msg }));
          } else if (msg.type === "backtest_progress" || msg.type === "backtest_complete") {
            window.dispatchEvent(new CustomEvent("qe:backtest-ws", { detail: msg }));
          } else if (msg.type === "bootcamp_progress" || msg.type === "bootcamp_complete") {
            window.dispatchEvent(new CustomEvent("qe:bootcamp-ws", { detail: msg }));
          } else if (msg.type === "autopilot_delta" && msg.data) {
            dispatchAutopilotDelta(msg.data);
          } else if (msg.type === "pool_delta" && msg.data) {
            dispatchPoolDelta(msg.data);
          }
        } catch {
          // ignore
        }
      };
      ws.onclose = () => {
        if (!alive) return;
        timer = setTimeout(connect, computeReconnectDelayMs(attempt++));
      };
      ws.onerror = () => ws?.close();
    };

    const wakeHandle = attachWsWakeAndHeartbeat({
      getWs: () => ws,
      reconnectNow: () => {
        if (!alive) return;
        attempt = 0;
        connect();
      },
      onDeltaSync: () => {
        if (!alive) return;
        void refreshState();
        void refreshSignals(selectedSymbol, timeframe);
      },
    });

    connect();
    return () => {
      alive = false;
      wakeHandle.dispose();
      if (timer) clearTimeout(timer);
      ws?.close();
    };
  }, [refreshSignals, refreshState, selectedSymbol, timeframe]);

  const cfg = state?.config ?? DEFAULT_TEST_CFG;
  const summary = state?.summary ?? {
    starting_balance_usd: 100,
    current_balance_usd: 100,
    equity_usd: 100,
    realized_pnl_usd: 0,
    unrealized_pnl_usd: 0,
    used_margin_usd: 0,
    free_margin_usd: 100,
    total_fees_usd: 0,
    open_count: 0,
    closed_count: 0,
    win_rate_pct: 0,
  };

  useEffect(() => {
    setBudgetUsd(cfg.order_budget_usd ?? summary.current_balance_usd ?? 100);
    setRiskPct(cfg.risk_pct || 1.0);
    setCryptoLeverage(cfg.max_leverage || 3);
    if (cfg.autonomous_stake_usd && cfg.autonomous_stake_usd >= 1) {
      setAutoStakeText(String(cfg.autonomous_stake_usd));
    }
    if (cfg.mt5_margin_leverage === 100 || cfg.mt5_margin_leverage === 200 || cfg.mt5_margin_leverage === 500) {
      setMt5MarginLeverage(cfg.mt5_margin_leverage);
    }
  }, [
    cfg.autonomous_stake_usd,
    cfg.order_budget_usd,
    cfg.risk_pct,
    cfg.max_leverage,
    cfg.mt5_margin_leverage,
    summary.current_balance_usd,
  ]);

  const activeInst = state?.instruments.find((i) => i.symbol === selectedSymbol);
  const activeTick = liveTicks[selectedSymbol];
  const curPrice = activeTick?.price ?? signalData?.tick?.price ?? activeInst?.price ?? undefined;
  const curAsk = activeTick?.ask ?? signalData?.tick?.ask ?? curPrice;
  const curBid = activeTick?.bid ?? signalData?.tick?.bid ?? curPrice;
  const curChg = activeTick?.change_24h_pct ?? signalData?.tick?.change_24h_pct ?? activeInst?.daily_change_pct ?? 0;
  const dec = signalData?.decimals ?? activeInst?.decimals ?? 2;
  const latestAtr = signalData?.overlays?.latest_atr ?? 0;
  const activeSig = signalData?.active_signal;
  const ai = signalData?.ai_insight;
  const lotSpec = getLotSpec(selectedSymbol);
  const activeLot = lotBySymbol[selectedSymbol] ?? lotSpec.minLot;
  const activeTradeUsd = usdBySymbol[selectedSymbol] ?? DEFAULT_TRADE_USD;

  const setActiveLot = useCallback(
    (nextLot: number) => {
      setLotBySymbol((prev) => ({
        ...prev,
        [selectedSymbol]: normalizeLot(selectedSymbol, nextLot, true),
      }));
    },
    [selectedSymbol]
  );

  const setActiveTradeUsd = useCallback(
    (nextUsd: number) => {
      const clean = Math.max(1, Number(nextUsd.toFixed(2)));
      setUsdBySymbol((prev) => ({
        ...prev,
        [selectedSymbol]: clean,
      }));
    },
    [selectedSymbol]
  );

  // Sync live Entry/SL/TP1/TP2 when levelSyncMode === "live"
  const computeLiveLevels = useCallback(
    (side: "BUY" | "SELL", refPrice: number): EditableOrderLevels | null => {
      if (refPrice <= 0) return null;
      let slDist = latestAtr > 0 ? latestAtr * 1.35 : refPrice * 0.0022;
      if (activeSig && activeSig.entry_price > 0 && activeSig.sl_price > 0) {
        const sigDist = Math.abs(activeSig.entry_price - activeSig.sl_price);
        const cap = latestAtr > 0 ? latestAtr * 3.0 : refPrice * 0.012;
        slDist = Math.min(Math.max(sigDist, refPrice * 0.0006), cap);
      }
      const ep = Number(refPrice.toFixed(dec));
      if (side === "BUY") {
        return {
          entry: ep,
          sl: Number(Math.max(0.00001, ep - slDist).toFixed(dec)),
          tp1: Number((ep + slDist * 1.65).toFixed(dec)),
          tp2: Number((ep + slDist * 2.75).toFixed(dec)),
        };
      }
      return {
        entry: ep,
        sl: Number((ep + slDist).toFixed(dec)),
        tp1: Number(Math.max(0.00001, ep - slDist * 1.65).toFixed(dec)),
        tp2: Number(Math.max(0.00001, ep - slDist * 2.75).toFixed(dec)),
      };
    },
    [activeSig, dec, latestAtr]
  );

  const liveEntryRef = (activeSide === "BUY" ? curAsk : curBid) ?? curPrice ?? 0;

  useEffect(() => {
    if (levelSyncMode !== "live" || liveEntryRef <= 0) return;
    const next = computeLiveLevels(activeSide, liveEntryRef);
    if (
      next &&
      (!editableLevels ||
        editableLevels.entry !== next.entry ||
        editableLevels.sl !== next.sl ||
        editableLevels.tp1 !== next.tp1 ||
        editableLevels.tp2 !== next.tp2)
    ) {
      setEditableLevels(next);
    }
  }, [activeSide, computeLiveLevels, editableLevels, levelSyncMode, liveEntryRef]);

  const effectiveEntry = Math.max(liveEntryRef || editableLevels?.entry || 0, 1e-6);
  const normLevels = useMemo(
    () => normalizeOrderLevelsForDirection(activeSide, editableLevels, effectiveEntry, dec, latestAtr),
    [activeSide, dec, editableLevels, effectiveEntry, latestAtr]
  );

  // Sub-second 250ms Bid/Ask mark-to-market open test positions on every tick
  const liveOpenTrades: TestWorkspaceTrade[] = useMemo(() => {
    const rows = state?.open_trades ?? [];
    const instMap = new Map((state?.instruments ?? []).map((i) => [i.symbol, i]));
    return rows.map((t) => {
      const tk = liveTicks[t.symbol];
      const inst = instMap.get(t.symbol);
      const isOpenMkt =
        tk?.market_open !== undefined
          ? tk.market_open && tk.status !== "MARKET_CLOSED"
          : inst?.market_open !== false && inst?.status !== "MARKET_CLOSED";
      if (!tk || tk.price <= 0 || !isOpenMkt) return t;
      const markPx =
        (t.direction === "BUY" ? tk.bid || tk.price : tk.ask || tk.price) || tk.price;
      const dDec = inst?.decimals ?? 2;
      const lots = t.lot_size ?? t.quantity;
      const unitVal = usdPerPriceUnitPerLot(t.symbol, markPx);
      const diff = t.direction === "BUY" ? markPx - t.entry_price : t.entry_price - markPx;
      const gross = diff * unitVal * lots;
      const netUnrealized = Number((gross - (t.fee_usd ?? 0)).toFixed(2));
      const totalEqPnl = (t.realized_pnl ?? 0) + netUnrealized;
      const roe = Number(((totalEqPnl / Math.max(t.margin_used || 1, 0.05)) * 100).toFixed(2));
      return {
        ...t,
        current_price: Number(markPx.toFixed(dDec)),
        unrealized_pnl: netUnrealized,
        roe_pct: roe,
      };
    });
  }, [liveTicks, state?.instruments, state?.open_trades]);

  const liveUnrealizedSum = useMemo(
    () => Number(liveOpenTrades.reduce((a, t) => a + (t.unrealized_pnl ?? 0), 0).toFixed(2)),
    [liveOpenTrades]
  );
  const liveEquityUsd = Number((summary.current_balance_usd + liveUnrealizedSum).toFixed(2));
  const effectiveAccountBal = Math.max(1, budgetUsd || liveEquityUsd || 100);

  const usdSizing = useMemo(
    () => usdBudgetToLotsAndUnits(selectedSymbol, activeTradeUsd, effectiveEntry, cryptoLeverage),
    [selectedSymbol, activeTradeUsd, effectiveEntry, cryptoLeverage]
  );
  const effectiveLotForCalc = isLotMode ? activeLot : usdSizing.lotSize;

  const metrics = useMemo(
    () =>
      computeLiveLotOrderMetrics({
        symbol: selectedSymbol,
        direction: activeSide,
        lotSize: effectiveLotForCalc,
        entryPrice: effectiveEntry,
        stopLoss: normLevels.sl,
        tp1Price: normLevels.tp1,
        tp2Price: normLevels.tp2,
        balanceUsd: effectiveAccountBal,
        cryptoLeverage,
        mt5MarginLeverage,
        decimals: dec,
        allowSubMicroLot: !isLotMode,
        directMarginUsd: isLotMode ? undefined : activeTradeUsd,
      }),
    [
      activeSide,
      activeTradeUsd,
      cryptoLeverage,
      dec,
      effectiveAccountBal,
      effectiveEntry,
      effectiveLotForCalc,
      isLotMode,
      mt5MarginLeverage,
      normLevels.sl,
      normLevels.tp1,
      normLevels.tp2,
      selectedSymbol,
    ]
  );

  const preTradeWarnings = useMemo(
    () =>
      evaluatePreTradeDangers({
        symbol: selectedSymbol,
        selectedSide: activeSide,
        lotSize: effectiveLotForCalc,
        entryPrice: effectiveEntry,
        stopLoss: normLevels.sl,
        tp1Price: normLevels.tp1,
        tp2Price: normLevels.tp2,
        balanceUsd: effectiveAccountBal,
        usedMarginUsd: summary.used_margin_usd,
        cryptoLeverage,
        mt5MarginLeverage,
        aiBias: ai?.bias ?? signalData?.pro_signal?.direction ?? null,
        aiConfidencePct: ai?.confidence_pct ?? signalData?.pro_signal?.confidence ?? null,
        riskSpreadScore: ai?.pillars?.risk_spread ?? null,
        costErosionPct: ai?.cost_erosion_pct ?? null,
        liveRsi: signalData?.overlays?.latest_rsi ?? null,
        trendBias: signalData?.overlays?.latest_trend ?? null,
        pricedIn: Boolean(ai?.priced_in),
        pricedInNoteTr: ai?.priced_in_note_tr,
        shockwaveActive: Boolean(ai?.shockwave_active),
        shockwaveNoteTr: ai?.shockwave_note_tr,
      }),
    [
      activeSide,
      ai,
      cryptoLeverage,
      effectiveAccountBal,
      effectiveEntry,
      effectiveLotForCalc,
      mt5MarginLeverage,
      normLevels.sl,
      normLevels.tp1,
      normLevels.tp2,
      selectedSymbol,
      signalData?.overlays?.latest_rsi,
      signalData?.overlays?.latest_trend,
      signalData?.pro_signal?.confidence,
      signalData?.pro_signal?.direction,
      summary.used_margin_usd,
    ]
  );

  // Build synthetic PersonalConfig so PersonalChart renders cleanly in `/test`
  const chartConfig: PersonalConfig = useMemo(
    () => ({
      enabled_pairs: (state?.instruments ?? []).map((i) => i.symbol),
      default_symbol: selectedSymbol,
      default_timeframe: timeframe,
      autonomous_mode: cfg.autonomous_enabled,
      execution_mode: "PAPER",
      risk_pct: riskPct,
      max_leverage: cryptoLeverage,
      order_budget_usd: effectiveAccountBal,
      paper_starting_balance_usd: summary.starting_balance_usd,
      ai_support_enabled: true,
      ai_filter_in_autonomous: true,
      show_tp_sl_lines: true,
      show_past_markers: true,
      show_buy_sell_signals: true,
      buy_sell_ai_mode: cfg.buy_sell_ai_mode,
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
    }),
    [
      cfg.autonomous_enabled,
      cfg.buy_sell_ai_mode,
      cryptoLeverage,
      effectiveAccountBal,
      riskPct,
      selectedSymbol,
      state?.instruments,
      summary.starting_balance_usd,
      timeframe,
    ]
  );

  const handleUpdateTestConfig = async (patch: Partial<TestWorkspaceConfig>) => {
    try {
      const res = await testWorkspaceApi.updateConfig(patch);
      setState(res.state);
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "Test ayarı güncellenemedi", "err");
    }
  };

  const handleExecuteTestOrder = async (
    direction: "BUY" | "SELL",
    lotOverride?: number,
    usdOverride?: number
  ) => {
    if (ordering) return;
    setOrdering(true);
    setActiveSide(direction);
    try {
      const refPx = (direction === "BUY" ? curAsk : curBid) ?? curPrice ?? normLevels.entry;
      const lv = normalizeOrderLevelsForDirection(
        direction,
        levelSyncMode === "live" ? computeLiveLevels(direction, refPx) : editableLevels,
        refPx,
        dec,
        latestAtr
      );
      setEditableLevels(lv);
      const useLot = lotOverride !== undefined || (usdOverride === undefined && isLotMode);
      const chosenLot = lotOverride ?? activeLot;
      const chosenUsd = usdOverride ?? activeTradeUsd;
      const trade = await testWorkspaceApi.placeOrder({
        symbol: selectedSymbol,
        direction,
        timeframe,
        entry_price: lv.entry,
        stop_loss: lv.sl,
        tp1: lv.tp1,
        tp2: lv.tp2,
        ...(useLot
          ? {
              lot_size: chosenLot,
              budget_usd: effectiveAccountBal,
              risk_pct: riskPct,
            }
          : {
              budget_usd: chosenUsd,
            }),
        leverage: cryptoLeverage,
        mt5_margin_leverage: mt5MarginLeverage,
      });
      setHandoffBanner(null);
      setMobileTicketOpen(false);
      await refreshState();
      const sizeStr = useLot
        ? formatLotLabel(trade.symbol, trade.lot_size ?? chosenLot)
        : formatUsdAmount(trade.margin_used ?? chosenUsd);
      flashToast(`🧪 TEST ${trade.symbol} ${direction} ${sizeStr} @ ${trade.entry_price} açıldı`);
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "Test emri açılamadı", "err");
    } finally {
      setOrdering(false);
    }
  };

  const handleExecuteAiTestOrder = async (
    direction: "BUY" | "SELL",
    levels: NormalizedAiOrderLevels,
    chosenLot?: number,
    chosenUsd?: number
  ) => {
    if (ordering) return { ok: false };
    setOrdering(true);
    setActiveSide(direction);
    setLevelSyncMode("locked");
    setEditableLevels(levels);
    try {
      const useLot = chosenLot !== undefined && chosenLot > 0;
      const effUsd = chosenUsd ?? activeTradeUsd;
      const trade = await testWorkspaceApi.placeOrder({
        symbol: selectedSymbol,
        direction,
        timeframe,
        entry_price: levels.entry,
        stop_loss: levels.sl,
        tp1: levels.tp1,
        tp2: levels.tp2,
        ...(useLot
          ? {
              lot_size: chosenLot,
              budget_usd: effectiveAccountBal,
              risk_pct: riskPct,
            }
          : {
              budget_usd: effUsd,
            }),
        leverage: cryptoLeverage,
        mt5_margin_leverage: mt5MarginLeverage,
      });
      setHandoffBanner(null);
      setMobileTicketOpen(false);
      await refreshState();
      const sizeStr = useLot
        ? formatLotLabel(trade.symbol, trade.lot_size ?? chosenLot!)
        : formatUsdAmount(trade.margin_used ?? effUsd);
      flashToast(
        `✅ ${trade.symbol} ${direction} (${sizeStr}) AI seviyeleriyle açıldı · SL: ${trade.stop_loss} · TP1: ${trade.tp1}`
      );
      return { ok: true };
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "AI test emri açılamadı", "err");
      return { ok: false };
    } finally {
      setOrdering(false);
    }
  };

  const handleClosePosition = async (id: string) => {
    try {
      const closed = await testWorkspaceApi.closePosition(id);
      await refreshState();
      flashToast(
        `${closed.symbol} test işlemi kapatıldı (${closed.realized_pnl >= 0 ? "+" : ""}$${closed.realized_pnl.toFixed(2)})`
      );
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "Pozisyon kapatılamadı", "err");
    }
  };

  const handleBreakeven = async (id: string) => {
    try {
      await testWorkspaceApi.breakevenPosition(id);
      await refreshState();
      flashToast("Test stop seviyesi başabaşa (Giriş) çekildi 🛡️");
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "Başabaş güncellenemedi", "err");
    }
  };

  const handleCloseAll = async () => {
    try {
      const res = await testWorkspaceApi.closeAllPositions();
      setState(res.state);
      flashToast(`${res.closed_count} açık test pozisyonu kapatıldı`);
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "Pozisyonlar kapatılamadı", "err");
    }
  };

  const handleResetTestAccount = async (targetBal: number = 100) => {
    try {
      const clean = Math.max(1, Number(targetBal.toFixed(2)));
      const fresh = await testWorkspaceApi.resetAccount(clean);
      setState(fresh);
      setBudgetUsd(clean);
      setTestBalText(String(clean));
      setEditBalOpen(false);
      flashToast(`Test cüzdanı $${clean.toFixed(2)} seviyesine sıfırlandı ve geçmiş temizlendi`);
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "Test bakiyesi sıfırlanamadı", "err");
    }
  };

  const handleRunBacktest = async () => {
    setBtBusy(true);
    try {
      const capParsed = parseLocaleNumber(btCapitalText, 100);
      const cleanCap = Math.max(1, Number((Number.isFinite(capParsed) ? capParsed : 100).toFixed(2)));
      setBtCapitalText(String(cleanCap));
      const res = await testWorkspaceApi.runBacktest(btMode, btTimeframe, {
        starting_capital_usd: cleanCap,
        risk_pct: btRiskPct,
        symbol: btSymbol,
        strategy_family: btFamily,
        ai_mode: btAiMode,
        include_fees: btIncludeFees,
      });
      if (res.summary) {
        setBtSummary(res.summary);
      }
      if (res.mode === "PERSONAL") {
        setPersonalBtResult(res.result as PersonalTestRun);
        flashToast(`💎 Kişisel + AI geçmiş testi tamamlandı ($${cleanCap.toFixed(0)} sermaye)`);
      } else {
        const raw = res.result as {
          pairs_evaluated?: number;
          post_fee_net_profit_pct?: number;
          avg_post_fee_pf?: number;
          multi_regime_passed_pairs?: number;
          pairs?: WalkForwardPairSummary[];
          pair_results?: Record<string, WalkForwardPairSummary>;
        };
        const rows: WalkForwardPairSummary[] = Array.isArray(raw.pairs)
          ? raw.pairs
          : raw.pair_results
            ? Object.entries(raw.pair_results).map(([sym, item]) => ({
                ...item,
                symbol: item.symbol || sym,
              }))
            : [];
        setWfResult({
          pairs_evaluated: raw.pairs_evaluated ?? rows.length,
          post_fee_net_profit_pct: raw.post_fee_net_profit_pct ?? 0,
          avg_post_fee_pf: raw.avg_post_fee_pf ?? 1,
          multi_regime_passed_pairs: raw.multi_regime_passed_pairs ?? 0,
          rows,
        });
        flashToast(`⚡ Pro Kurumsal Motor testi tamamlandı ($${cleanCap.toFixed(0)} sermaye)`);
      }
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "Geçmiş testi çalıştırılamadı", "err");
    } finally {
      setBtBusy(false);
    }
  };

  const handleApplyBacktest = async (target: "PERSONAL" | "TEST_AUTONOMOUS") => {
    setBtApplyBusy(true);
    try {
      const capParsed = parseLocaleNumber(btCapitalText, 100);
      const cleanCap = Math.max(1, Number((Number.isFinite(capParsed) ? capParsed : 100).toFixed(2)));
      const res = await testWorkspaceApi.applyBacktest({
        target,
        mode: btMode,
        symbol: btSymbol === "ALL" ? selectedSymbol : btSymbol,
        timeframe: btTimeframe,
        starting_capital_usd: cleanCap,
        risk_pct: btRiskPct,
        ai_mode: btAiMode,
      });
      if (res.state) setState(res.state);
      flashToast(res.message_tr);
    } catch (err) {
      flashToast(err instanceof Error ? err.message : "Ayarlar uygulanamadı", "err");
    } finally {
      setBtApplyBusy(false);
    }
  };

  const groupedPairs = useMemo(() => {
    const all = state?.instruments ?? [];
    const q = pairQuery.trim().toLowerCase();
    return PAIR_GROUPS.filter((g) => pairCategory === "ALL" || g.key === pairCategory)
      .map((g) => ({
        ...g,
        items: all.filter(
          (p) =>
            g.match(String(p.asset_class || "").toUpperCase()) &&
            (!q || p.symbol.toLowerCase().includes(q) || p.display_name.toLowerCase().includes(q))
        ),
      }))
      .filter((g) => g.items.length > 0);
  }, [pairCategory, pairQuery, state?.instruments]);

  const levBadgeStr = lotSpec.assetClass === "CRYPTO" ? `${cryptoLeverage}x` : `1:${mt5MarginLeverage}`;

  const openCountBySymbol = useMemo(() => {
    const map: Record<string, number> = {};
    for (const tr of liveOpenTrades) {
      map[tr.symbol] = (map[tr.symbol] ?? 0) + 1;
    }
    return map;
  }, [liveOpenTrades]);

  const sortedRailPairs = useMemo(() => {
    const all = state?.instruments ?? [];
    const q = railSearch.trim().toLowerCase();
    const enriched = all.map((p) => {
      const tk = liveTicks[p.symbol];
      const statusStr = tk?.status ?? p.status ?? "LIVE";
      const mOpen =
        tk?.market_open !== undefined
          ? tk.market_open && statusStr !== "MARKET_CLOSED"
          : p.market_open !== false && statusStr !== "MARKET_CLOSED";
      const px = tk?.price ?? p.price;
      const chg = tk?.change_24h_pct ?? p.daily_change_pct ?? 0;
      const openCnt = openCountBySymbol[p.symbol] ?? p.open_test_count ?? 0;
      const isCrypto = String(p.asset_class || "").toUpperCase() === "CRYPTO";
      return {
        ...p,
        livePrice: px,
        liveChg: chg,
        isMarketOpen: mOpen,
        openCnt,
        isCrypto,
      };
    });

    const filtered = enriched.filter((p) => {
      if (q && !p.symbol.toLowerCase().includes(q) && !p.display_name.toLowerCase().includes(q)) {
        return false;
      }
      if (railFilter === "LIVE") return p.isMarketOpen;
      if (railFilter === "CRYPTO") return p.isCrypto;
      if (railFilter === "FX_METAL") return !p.isCrypto;
      return true;
    });

    filtered.sort((a, b) => {
      if (a.isMarketOpen !== b.isMarketOpen) return a.isMarketOpen ? -1 : 1;
      if ((a.openCnt > 0) !== (b.openCnt > 0)) return a.openCnt > 0 ? -1 : 1;
      if (a.isCrypto !== b.isCrypto) return a.isCrypto ? -1 : 1;
      const confDiff = (b.ai_confidence ?? 50) - (a.ai_confidence ?? 50);
      if (confDiff !== 0) return confDiff;
      return a.symbol.localeCompare(b.symbol);
    });
    return filtered;
  }, [liveTicks, openCountBySymbol, railFilter, railSearch, state?.instruments]);

  const topLiveCryptoSymbol = useMemo(() => {
    const liveCrypto = sortedRailPairs.find((p) => p.isCrypto && p.isMarketOpen);
    return liveCrypto?.symbol || "BTC/USDT";
  }, [sortedRailPairs]);

  const aiTelemetry = state?.ai_training_telemetry;
  const traderLogs = state?.trader_activity_log ?? [];

  const renderWatchlistRailContent = (inDrawer: boolean = false) => {
    const liveGroup = sortedRailPairs.filter((p) => p.isMarketOpen);
    const closedGroup = sortedRailPairs.filter((p) => !p.isMarketOpen);
    const totalLiveCount = (state?.instruments ?? []).filter((p) => {
      const tk = liveTicks[p.symbol];
      const st = tk?.status ?? p.status;
      return tk?.market_open !== undefined
        ? tk.market_open && st !== "MARKET_CLOSED"
        : p.market_open !== false && st !== "MARKET_CLOSED";
    }).length;

    const renderRow = (p: (typeof sortedRailPairs)[number]) => {
      const isSelected = p.symbol === selectedSymbol;
      const flash = tickFlashBySym[p.symbol];
      const sigDir =
        p.symbol === selectedSymbol && ai?.bias
          ? ai.bias === "AL"
            ? "BUY"
            : ai.bias === "SAT"
              ? "SELL"
              : ai.bias
          : p.ai_direction || "NEUTRAL";

      return (
        <button
          key={p.symbol}
          type="button"
          data-testid={`test-rail-pair-${p.symbol}`}
          onClick={() => {
            hasExplicitSymbolRef.current = true;
            setSelectedSymbol(p.symbol);
            void handleUpdateTestConfig({ default_symbol: p.symbol });
            if (inDrawer) setMobileWatchlistOpen(false);
          }}
          className={`w-full px-2.5 py-1.5 rounded-lg border text-left transition-colors flex items-center justify-between gap-1.5 ${
            isSelected
              ? "bg-[#38BDF8]/15 border-[#38BDF8]/70 shadow-sm"
              : p.isMarketOpen
                ? "bg-[#090D14] hover:bg-[#101724] border-[#1A2332]"
                : "bg-[#070A10]/75 hover:bg-[#0D131E] border-[#151D2A] opacity-80"
          }`}
        >
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-1 min-w-0">
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  p.isMarketOpen ? "bg-long" : "bg-indigo-400/70"
                }`}
              />
              <span
                className={`font-mono text-[11px] font-bold truncate ${
                  isSelected ? "text-[#38BDF8]" : "text-ink"
                }`}
              >
                {p.symbol}
              </span>
              {p.openCnt > 0 && (
                <span className="px-1 py-0.2 rounded bg-[#38BDF8]/20 border border-[#38BDF8]/55 text-[8.5px] font-mono font-bold text-[#38BDF8] shrink-0">
                  {p.openCnt} Açık
                </span>
              )}
            </div>
            <div className="flex items-center gap-1 mt-0.5">
              {!p.isMarketOpen ? (
                <span className="text-[9px] text-indigo-300/90 font-sans truncate">🌙 Piyasa Kapalı</span>
              ) : sigDir === "BUY" ? (
                <span className="px-1 py-0.1 rounded bg-long/15 text-long font-mono text-[8.5px] font-bold">
                  BUY
                </span>
              ) : sigDir === "SELL" ? (
                <span className="px-1 py-0.1 rounded bg-short/15 text-short font-mono text-[8.5px] font-bold">
                  SELL
                </span>
              ) : (
                <span className="px-1 py-0.1 rounded bg-[#141C28] text-muted font-mono text-[8.5px]">
                  NÖTR
                </span>
              )}
              <span className="text-[9px] text-muted truncate">{p.display_name}</span>
            </div>
          </div>

          <div className="text-right font-mono tabular-nums shrink-0">
            <div
              className={`text-[11px] font-bold px-1 rounded transition-colors ${
                flash === "up"
                  ? "bg-long/25 text-long"
                  : flash === "down"
                    ? "bg-short/25 text-short"
                    : "text-ink"
              }`}
            >
              {p.livePrice != null ? p.livePrice.toFixed(p.decimals) : "—"}
            </div>
            <div className={`text-[9.5px] ${p.liveChg >= 0 ? "text-long" : "text-short"}`}>
              {p.liveChg >= 0 ? "+" : ""}
              {p.liveChg.toFixed(2)}%
            </div>
          </div>
        </button>
      );
    };

    return (
      <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
        <div className="p-2 border-b border-[#1E2636] space-y-1.5 shrink-0 bg-[#090D14]">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-muted absolute left-2 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              data-testid="test-watchlist-search"
              value={railSearch}
              onChange={(e) => setRailSearch(e.target.value)}
              placeholder="Parite ara (BTC, XAU, SOL...)"
              className="w-full h-7 pl-7 pr-2 rounded-lg bg-[#06090E] border border-[#1E2636] text-[11px] font-mono text-ink placeholder:text-muted outline-none focus:border-[#38BDF8]/65"
            />
          </div>
          <div className="grid grid-cols-2 gap-1">
            {(
              [
                ["LIVE", `🔥 Açık (${totalLiveCount})`],
                ["ALL", `Tümü (${state?.instruments.length ?? 17})`],
                ["CRYPTO", "₿ Kripto"],
                ["FX_METAL", "🥇 Emtia/FX"],
              ] as [typeof railFilter, string][]
            ).map(([fid, label]) => (
              <button
                key={fid}
                type="button"
                data-testid={`test-rail-filter-${fid}`}
                onClick={() => setRailFilter(fid)}
                className={`h-6 px-1.5 rounded text-[9.5px] font-semibold truncate border transition-colors ${
                  railFilter === fid
                    ? "bg-[#38BDF8]/15 border-[#38BDF8]/60 text-[#38BDF8]"
                    : "bg-[#06090E] border-[#1A2230] text-muted hover:text-ink"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-1.5 space-y-1">
          {liveGroup.length > 0 && (
            <div className="space-y-1">
              <div className="px-1.5 pt-0.5 text-[9.5px] font-mono uppercase tracking-wider text-long flex items-center justify-between">
                <span>🟢 Canlı Akış ({liveGroup.length})</span>
                <span>250ms</span>
              </div>
              {liveGroup.map(renderRow)}
            </div>
          )}

          {closedGroup.length > 0 && (
            <div className="space-y-1 pt-1.5">
              <div className="px-1.5 py-0.5 rounded bg-indigo-500/10 border border-indigo-400/25 text-[9.5px] font-sans font-semibold text-indigo-200 flex items-center justify-between">
                <span>🌙 Hafta Sonu Kapalı ({closedGroup.length})</span>
                <span className="text-[8.5px] text-muted">Pazar Açılır</span>
              </div>
              {closedGroup.map(renderRow)}
            </div>
          )}

          {sortedRailPairs.length === 0 && (
            <div className="py-6 px-2 text-center text-[11px] text-muted">
              Eşleşen parite bulunamadı.
            </div>
          )}
        </div>
      </div>
    );
  };

  const renderPairPopover = () => {
    if (!pairPopoverOpen) return null;
    return (
      <>
        <div
          className="fixed inset-0 z-40 bg-black/55 sm:bg-transparent"
          onClick={() => setPairPopoverOpen(false)}
        />
        <div
          data-testid="test-pair-popover-menu"
          className="fixed inset-x-3 top-[calc(var(--qe-safe-top)+52px)] sm:absolute sm:inset-x-auto sm:left-0 sm:top-11 z-50 sm:w-[360px] max-h-[75dvh] rounded-2xl bg-[#0F141C] border border-[#253044] shadow-2xl p-3 flex flex-col gap-2.5 overflow-hidden"
        >
          <div className="flex items-center justify-between border-b border-[#1E2636] pb-2 shrink-0">
            <span className="text-xs font-semibold text-[#38BDF8]">
              Canlı Test Paritesi Seç ({state?.instruments.length ?? 17})
            </span>
            <button
              type="button"
              onClick={() => setPairPopoverOpen(false)}
              className="p-1 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="relative shrink-0">
            <Search className="w-3.5 h-3.5 text-muted absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              value={pairQuery}
              onChange={(e) => setPairQuery(e.target.value)}
              placeholder="Parite ara (XAU, BTC, EUR, NAS100...)"
              className="w-full h-8 pl-8 pr-2.5 rounded-lg bg-[#080B0F] border border-[#1E2636] text-xs font-mono text-ink placeholder:text-muted outline-none focus:border-[#38BDF8]/60"
            />
          </div>

          <div className="flex items-center gap-1 overflow-x-auto no-scrollbar shrink-0">
            {[{ key: "ALL", title: "Tümü" }, ...PAIR_GROUPS.map((g) => ({ key: g.key, title: g.title }))].map(
              (cat) => (
                <button
                  key={cat.key}
                  type="button"
                  onClick={() => setPairCategory(cat.key)}
                  className={`px-2 py-1 rounded-lg text-[10px] font-mono whitespace-nowrap border ${
                    pairCategory === cat.key
                      ? "bg-[#38BDF8]/15 border-[#38BDF8]/60 text-[#38BDF8] font-semibold"
                      : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
                  }`}
                >
                  {cat.title}
                </button>
              )
            )}
          </div>

          <div className="flex-1 overflow-y-auto space-y-2.5 pr-0.5">
            {groupedPairs.map((grp) => (
              <div key={grp.key} className="space-y-1">
                <div className="text-[10px] font-mono uppercase tracking-wider text-muted">{grp.title}</div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
                  {grp.items.map((p) => {
                    const isCur = p.symbol === selectedSymbol;
                    const tk = liveTicks[p.symbol];
                    const px = tk?.price ?? p.price;
                    return (
                      <button
                        key={p.symbol}
                        type="button"
                        onClick={() => {
                          hasExplicitSymbolRef.current = true;
                          setSelectedSymbol(p.symbol);
                          void handleUpdateTestConfig({ default_symbol: p.symbol });
                          setPairPopoverOpen(false);
                        }}
                        className={`rounded-lg border px-2 py-1.5 text-left font-mono transition-colors ${
                          isCur
                            ? "bg-[#38BDF8]/15 border-[#38BDF8] text-[#38BDF8] font-bold"
                            : "bg-[#080B0F] border-[#1A2230] text-ink hover:border-[#38BDF8]/45"
                        }`}
                      >
                        <div className="text-[11px] truncate">{p.symbol}</div>
                        <div className="text-[9.5px] text-muted tabular-nums">
                          {px != null ? px.toFixed(p.decimals) : "—"}
                        </div>
                      </button>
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

  const renderOrderTicketContent = () => (
    <div className="flex-1 overflow-y-auto p-3 space-y-2.5 text-xs">
      {handoffBanner && (
        <div
          data-testid="test-handoff-banner"
          className="p-2.5 rounded-xl bg-[#38BDF8]/15 border border-[#38BDF8]/55 text-[#38BDF8] text-[11px] flex items-start justify-between gap-2"
        >
          <span>🎯 {handoffBanner}</span>
          <button
            type="button"
            onClick={() => setHandoffBanner(null)}
            className="text-muted hover:text-ink shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* $100 Test Wallet & Reset Card */}
      <section
        data-testid="test-wallet-card"
        className="p-2.5 rounded-xl bg-[#0F141C] border border-[#38BDF8]/35 space-y-2"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Wallet className="w-3.5 h-3.5 text-[#38BDF8]" />
            <span className="font-semibold text-ink">Test Bakiyesi</span>
            <span className="px-1.5 py-0.2 rounded bg-[#38BDF8]/15 text-[#38BDF8] text-[9.5px] font-mono font-semibold">
              SIFIR RİSK
            </span>
          </div>
          <div className="text-right font-mono tabular-nums">
            <span data-testid="test-equity-value" className="text-sm font-bold text-ink">
              ${liveEquityUsd.toFixed(2)}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-1.5 font-mono text-[10px] tabular-nums">
          <div className="p-1.5 rounded-lg bg-[#080B0F] border border-[#1E2636]">
            <span className="text-muted block font-sans text-[9.5px]">Başlangıç</span>
            <span className="text-ink font-semibold">${summary.starting_balance_usd.toFixed(0)}</span>
          </div>
          <div className="p-1.5 rounded-lg bg-[#080B0F] border border-[#1E2636]">
            <span className="text-muted block font-sans text-[9.5px]">Net K/Z</span>
            <span
              className={`font-semibold ${
                summary.realized_pnl_usd + liveUnrealizedSum >= 0 ? "text-long" : "text-short"
              }`}
            >
              {summary.realized_pnl_usd + liveUnrealizedSum >= 0 ? "+" : ""}$
              {(summary.realized_pnl_usd + liveUnrealizedSum).toFixed(2)}
            </span>
          </div>
          <div className="p-1.5 rounded-lg bg-[#080B0F] border border-[#1E2636]">
            <span className="text-muted block font-sans text-[9.5px]">Teminat</span>
            <span className="text-gold font-semibold">${summary.used_margin_usd.toFixed(2)}</span>
          </div>
        </div>

        <div className="flex items-center justify-between gap-1.5">
          <button
            type="button"
            data-testid="test-balance-edit-toggle"
            onClick={() => setEditBalOpen((v) => !v)}
            className="h-7 px-2.5 rounded-lg bg-[#141C28] hover:bg-[#1B2638] border border-[#26344B] text-[10px] text-[#38BDF8] font-semibold"
          >
            {editBalOpen ? "Kapat" : "Bakiye Düzenle ($1+)"}
          </button>
          <button
            type="button"
            data-testid="test-reset-100-btn"
            onClick={() => void handleResetTestAccount(100)}
            className="h-7 px-2.5 rounded-lg bg-short/15 hover:bg-short/25 border border-short/45 text-[10px] text-short font-semibold inline-flex items-center gap-1"
          >
            <RotateCcw className="w-3 h-3" />
            <span>↺ $100&apos;a Sıfırla</span>
          </button>
        </div>

        {editBalOpen && (
          <div className="pt-1.5 border-t border-[#1A2230] space-y-1.5">
            <div className="grid grid-cols-4 gap-1">
              {[10, 25, 50, 100].map((chip) => (
                <button
                  key={chip}
                  type="button"
                  onClick={() => void handleResetTestAccount(chip)}
                  className="h-6 rounded border border-[#243044] bg-[#080B0F] hover:border-[#38BDF8] font-mono text-[10px] text-ink"
                >
                  ${chip}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1.5">
              <input
                type="text"
                inputMode="decimal"
                data-testid="test-balance-input"
                value={testBalText}
                onFocus={() => setTestBalFocused(true)}
                onChange={(e) => setTestBalText(normalizeDecimalDraft(e.target.value))}
                onBlur={() => {
                  setTestBalFocused(false);
                  const p = parseLocaleNumber(testBalText);
                  const clean =
                    Number.isFinite(p) && testBalText.trim() !== ""
                      ? Math.max(1, Number(p.toFixed(2)))
                      : 1;
                  setTestBalText(String(clean));
                }}
                className="flex-1 h-7 px-2 rounded bg-[#080B0F] border border-[#38BDF8]/50 font-mono text-xs text-ink outline-none"
              />
              <button
                type="button"
                onClick={() => {
                  const p = parseLocaleNumber(testBalText);
                  const clean =
                    Number.isFinite(p) && testBalText.trim() !== ""
                      ? Math.max(1, Number(p.toFixed(2)))
                      : 1;
                  void handleResetTestAccount(clean);
                }}
                className="h-7 px-2.5 rounded bg-[#38BDF8]/20 hover:bg-[#38BDF8]/30 border border-[#38BDF8]/60 text-[#38BDF8] text-[10px] font-bold whitespace-nowrap"
              >
                Uygula &amp; Sıfırla
              </button>
            </div>
          </div>
        )}
      </section>

      {/* Proactive Pre-Trade Danger Shield */}
      <TradeRiskWarningBanner
        symbol={selectedSymbol}
        warnings={preTradeWarnings}
        onApplySafeLot={(safeLot) => setActiveLot(safeLot)}
      />

      {/* Dedicated 1-Click TEST BUY / TEST SELL Buttons */}
      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          data-testid="test-buy-btn"
          disabled={ordering}
          onMouseEnter={() => setActiveSide("BUY")}
          onFocus={() => setActiveSide("BUY")}
          onClick={() => void handleExecuteTestOrder("BUY")}
          className={`h-12 rounded-xl bg-long/20 hover:bg-long/30 border text-long font-bold text-xs flex flex-col items-center justify-center transition-colors disabled:opacity-50 ${
            activeSide === "BUY" ? "border-long ring-1 ring-long/60" : "border-long/60"
          }`}
        >
          <span>🟢 TEST BUY {(curAsk ?? 0) > 0 ? (curAsk ?? 0).toFixed(dec) : ""}</span>
          <span className="text-[10px] font-mono text-ink/90">
            {isLotMode ? formatLotLabel(selectedSymbol, activeLot) : formatUsdAmount(activeTradeUsd)} · {levBadgeStr}
          </span>
        </button>

        <button
          type="button"
          data-testid="test-sell-btn"
          disabled={ordering}
          onMouseEnter={() => setActiveSide("SELL")}
          onFocus={() => setActiveSide("SELL")}
          onClick={() => void handleExecuteTestOrder("SELL")}
          className={`h-12 rounded-xl bg-short/20 hover:bg-short/30 border text-short font-bold text-xs flex flex-col items-center justify-center transition-colors disabled:opacity-50 ${
            activeSide === "SELL" ? "border-short ring-1 ring-short/60" : "border-short/60"
          }`}
        >
          <span>🔴 TEST SELL {(curBid ?? 0) > 0 ? (curBid ?? 0).toFixed(dec) : ""}</span>
          <span className="text-[10px] font-mono text-ink/90">
            {isLotMode ? formatLotLabel(selectedSymbol, activeLot) : formatUsdAmount(activeTradeUsd)} · {levBadgeStr}
          </span>
        </button>
      </div>

      {/* Universal Dollar ($ USD) Default & Optional MT5 Lot Picker */}
      <div className="p-2.5 rounded-xl bg-[#0F141C] border border-[#1E2636] space-y-2.5">
        <MT5LotPicker
          symbol={selectedSymbol}
          lotSize={activeLot}
          tradeAmountUsd={activeTradeUsd}
          entryPrice={effectiveEntry}
          stopLoss={normLevels.sl}
          budgetUsd={budgetUsd}
          riskPct={riskPct}
          cryptoLeverage={cryptoLeverage}
          mt5MarginLeverage={mt5MarginLeverage}
          onLotChange={setActiveLot}
          onTradeAmountUsdChange={setActiveTradeUsd}
          onBudgetChange={(nextBal) => setBudgetUsd(nextBal)}
          onBudgetCommit={(committed) => {
            setBudgetUsd(committed);
            void handleUpdateTestConfig({ order_budget_usd: committed });
          }}
          onRiskPctChange={(pct) => {
            setRiskPct(pct);
            void handleUpdateTestConfig({ risk_pct: pct });
          }}
          onCryptoLeverageChange={(lv) => {
            setCryptoLeverage(lv);
            void handleUpdateTestConfig({ max_leverage: lv });
          }}
          onMt5MarginLeverageChange={(mlv) => {
            setMt5MarginLeverage(mlv);
            void handleUpdateTestConfig({ mt5_margin_leverage: mlv });
          }}
        />

        {/* Editable Entry / SL / TP1 / TP2 */}
        <div className="space-y-1.5 pt-1 border-t border-[#1A2230]">
          <div className="flex items-center justify-between gap-1.5">
            <button
              type="button"
              onClick={() => {
                if (levelSyncMode === "live") {
                  setLevelSyncMode("locked");
                } else {
                  setLevelSyncMode("live");
                  const freshLv = computeLiveLevels(activeSide, liveEntryRef);
                  if (freshLv) setEditableLevels(freshLv);
                }
              }}
              className={`px-2 py-0.5 rounded-full border text-[10px] font-semibold inline-flex items-center gap-1 ${
                levelSyncMode === "live"
                  ? "bg-emerald-500/15 border-emerald-400/55 text-emerald-300"
                  : "bg-amber-500/15 border-amber-400/55 text-amber-200"
              }`}
            >
              {levelSyncMode === "live" ? (
                <>
                  <RefreshCw className="w-2.5 h-2.5 animate-spin [animation-duration:4s] motion-reduce:animate-none" />
                  <span>🔄 Canlı Senkron</span>
                </>
              ) : (
                <>
                  <Lock className="w-2.5 h-2.5" />
                  <span>🔒 Manuel Kilit</span>
                </>
              )}
            </button>
            {levelSyncMode === "locked" && (
              <button
                type="button"
                onClick={() => {
                  setLevelSyncMode("live");
                  const freshLv = computeLiveLevels(activeSide, liveEntryRef);
                  if (freshLv) setEditableLevels(freshLv);
                }}
                className="text-[10px] text-[#38BDF8] hover:underline"
              >
                Canlıya Dön
              </button>
            )}
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <label className="space-y-0.5">
              <span className="text-[10px] text-muted block">Giriş</span>
              <LocaleNumberInput
                value={normLevels.entry}
                minVal={0.000001}
                decimals={dec}
                onValueChange={(v) => {
                  if (v > 0) {
                    setLevelSyncMode("locked");
                    setEditableLevels({ ...normLevels, entry: v });
                  }
                }}
                className="w-full h-7 px-2 rounded bg-[#080B0F] border border-[#1E2636] font-mono text-[11px] text-ink tabular-nums outline-none focus:border-[#38BDF8]/60"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-[10px] text-short block">SL (Zarar Kes)</span>
              <LocaleNumberInput
                value={normLevels.sl}
                minVal={0.000001}
                decimals={dec}
                onValueChange={(v) => {
                  if (v > 0) {
                    setLevelSyncMode("locked");
                    setEditableLevels({ ...normLevels, sl: v });
                  }
                }}
                className="w-full h-7 px-2 rounded bg-[#080B0F] border border-short/30 font-mono text-[11px] text-short tabular-nums outline-none focus:border-short"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-[10px] text-long block">TP1 (%30 Kısmi)</span>
              <LocaleNumberInput
                value={normLevels.tp1}
                minVal={0.000001}
                decimals={dec}
                onValueChange={(v) => {
                  if (v > 0) {
                    setLevelSyncMode("locked");
                    setEditableLevels({ ...normLevels, tp1: v });
                  }
                }}
                className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/30 font-mono text-[11px] text-long tabular-nums outline-none focus:border-long"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-[10px] text-long block">TP2 (Ana Hedef)</span>
              <LocaleNumberInput
                value={normLevels.tp2}
                minVal={0.000001}
                decimals={dec}
                onValueChange={(v) => {
                  if (v > 0) {
                    setLevelSyncMode("locked");
                    setEditableLevels({ ...normLevels, tp2: v });
                  }
                }}
                className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/30 font-mono text-[11px] text-long tabular-nums outline-none focus:border-long"
              />
            </label>
          </div>
        </div>

        {/* Live Telemetry Grid */}
        <div
          data-testid="test-live-telemetry-grid"
          className="rounded-lg bg-[#080B0F] border border-[#1A2230] p-2 grid grid-cols-2 gap-1.5 font-mono text-[10px] tabular-nums"
        >
          <div>
            <span className="text-muted block">Beklenen Kâr (TP2)</span>
            <span className="text-long font-bold">
              {metrics.expectedProfitUsd >= 0 ? "+" : ""}${metrics.expectedProfitUsd.toFixed(2)}
            </span>
          </div>
          <div>
            <span className="text-muted block">Maks. Zarar (SL)</span>
            <span className="text-short font-bold">-${metrics.riskUsd.toFixed(2)}</span>
          </div>
          <div>
            <span className="text-muted block">Gerekli Teminat</span>
            <span className="text-ink font-semibold">
              ${metrics.marginUsedUsd.toFixed(2)} ({levBadgeStr})
            </span>
          </div>
          <div>
            <span className="text-muted block">Tahmini Likidasyon</span>
            <span className="text-ink">{metrics.estLiqPrice > 0 ? metrics.estLiqPrice.toFixed(dec) : "—"}</span>
          </div>
          <div className="col-span-2 pt-1 border-t border-[#141C28] flex items-center justify-between">
            <span className="text-muted">R:R · Net ROE</span>
            <span className="text-[#38BDF8] font-bold">
              1:{metrics.rr.toFixed(2)} · {metrics.netRoePct >= 0 ? "+" : ""}
              {metrics.netRoePct.toFixed(1)}% ROE
            </span>
          </div>
        </div>
      </div>

      {/* Human-Like Autonomous AI Test Trader & Live Activity Log */}
      <section
        data-testid="test-autonomy-card"
        className="p-2.5 rounded-xl bg-[#0F141C] border border-[#38BDF8]/35 space-y-2"
      >
        <div className="flex items-center justify-between gap-2">
          <span className="font-semibold text-ink inline-flex items-center gap-1.5">
            <Bot className="w-3.5 h-3.5 text-[#38BDF8]" />
            <span>🤖 Otonom Test Trader</span>
          </span>
          <button
            type="button"
            data-testid="test-autonomy-toggle"
            onClick={() =>
              void handleUpdateTestConfig({
                autonomous_enabled: !cfg.autonomous_enabled,
                default_symbol: selectedSymbol,
                default_timeframe: timeframe,
              })
            }
            className={`h-7 px-2.5 rounded-full border text-[10px] font-mono font-bold transition-colors ${
              cfg.autonomous_enabled
                ? "bg-long/20 border-long text-long"
                : "bg-[#080B0F] border-[#253044] text-muted hover:text-ink"
            }`}
          >
            {cfg.autonomous_enabled ? "AÇIK (AKTİF)" : "KAPALI"}
          </button>
        </div>

        {/* Mode Selector: AKTİF | DENGELİ | KESKİN */}
        <div className="grid grid-cols-3 gap-1 bg-[#080B0F] p-0.5 rounded-lg border border-[#1E2636] text-[9.5px]">
          {(
            [
              ["ACTIVE", "⚡ AKTİF", "≥56 · 1.45R"],
              ["BALANCED", "⚖️ DENGELİ", "≥68 · 1.75R"],
              ["SNIPER", "🎯 KESKİN", "≥78 · 2.10R"],
            ] as [NonNullable<TestWorkspaceConfig["autonomous_mode_preset"]>, string, string][]
          ).map(([presetId, title, sub]) => {
            const curPreset = cfg.autonomous_mode_preset || "ACTIVE";
            return (
              <button
                key={presetId}
                type="button"
                data-testid={`test-auto-preset-${presetId}`}
                onClick={() => void handleUpdateTestConfig({ autonomous_mode_preset: presetId })}
                className={`py-1 px-1 rounded flex flex-col items-center leading-tight transition-colors ${
                  curPreset === presetId
                    ? "bg-[#151C28] border border-[#38BDF8]/55 text-[#38BDF8] font-bold"
                    : "text-muted hover:text-ink"
                }`}
              >
                <span>{title}</span>
                <span className="text-[8.5px] font-mono opacity-80">{sub}</span>
              </button>
            );
          })}
        </div>

        {/* Stake ($20 Default, $1+ Min) & Scope */}
        <div className="flex items-center justify-between gap-1.5 text-[10px]">
          <span className="text-muted">İşlem Bütçesi ($1+):</span>
          <div className="flex items-center gap-1">
            {[10, 20, 35].map((stVal) => (
              <button
                key={stVal}
                type="button"
                onClick={() => {
                  setAutoStakeText(String(stVal));
                  void handleUpdateTestConfig({ autonomous_stake_usd: stVal });
                }}
                className={`h-6 px-1.5 rounded font-mono border ${
                  Math.round(cfg.autonomous_stake_usd ?? 20) === stVal
                    ? "bg-[#38BDF8]/20 border-[#38BDF8] text-[#38BDF8] font-bold"
                    : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
                }`}
              >
                ${stVal}
              </button>
            ))}
            <input
              type="text"
              inputMode="decimal"
              aria-label="Otonom İşlem Tutarı USD"
              value={autoStakeText}
              onChange={(e) => setAutoStakeText(normalizeDecimalDraft(e.target.value))}
              onBlur={() => {
                const p = parseLocaleNumber(autoStakeText, 20);
                const clean = Math.max(1, Number((Number.isFinite(p) ? p : 20).toFixed(2)));
                setAutoStakeText(String(clean));
                void handleUpdateTestConfig({ autonomous_stake_usd: clean });
              }}
              className="w-14 h-6 px-1.5 rounded bg-[#080B0F] border border-[#26344B] font-mono text-[10px] text-ink text-right outline-none focus:border-[#38BDF8]"
            />
          </div>
        </div>

        <div className="grid grid-cols-3 gap-1 bg-[#080B0F] p-0.5 rounded-lg border border-[#1E2636] text-[9.5px]">
          <button
            type="button"
            onClick={() => void handleUpdateTestConfig({ autonomous_scope: "ALL_LIVE" })}
            className={`py-1 rounded font-semibold truncate px-1 ${
              (cfg.autonomous_scope || "ALL_LIVE") === "ALL_LIVE"
                ? "bg-[#151C26] text-long"
                : "text-muted"
            }`}
          >
            🌐 Tüm Canlılar
          </button>
          <button
            type="button"
            onClick={() =>
              void handleUpdateTestConfig({
                autonomous_scope: "ACTIVE_PAIR",
                default_symbol: selectedSymbol,
              })
            }
            className={`py-1 rounded font-semibold truncate px-1 ${
              cfg.autonomous_scope === "ACTIVE_PAIR" ? "bg-[#151C26] text-[#38BDF8]" : "text-muted"
            }`}
          >
            🎯 {selectedSymbol}
          </button>
          <button
            type="button"
            onClick={() => void handleUpdateTestConfig({ autonomous_scope: "FOCUS_PAIRS" })}
            className={`py-1 rounded font-semibold truncate px-1 ${
              cfg.autonomous_scope === "FOCUS_PAIRS" ? "bg-[#151C26] text-gold" : "text-muted"
            }`}
          >
            🔥 Odak
          </button>
        </div>

        <div className="text-[9.5px] text-muted leading-snug bg-[#080B0F] rounded-lg px-2 py-1.5 border border-[#182130]">
          İnsan gibi yönetir: <strong className="text-ink">+0.55R</strong>&apos;de SL daraltır ·{" "}
          <strong className="text-long">TP1&apos;de %30 kâr</strong> alıp SL&apos;yi başabaşa çeker · kalan{" "}
          <strong className="text-[#38BDF8]">%70&apos;i 2.0x ATR</strong> ile sürer · kapanan her işlem beyni eğitir.
        </div>

        {/* Collapsible Live Trader & AI Training Log */}
        <div
          data-testid="test-trader-activity-log"
          className="rounded-lg bg-[#070A10] border border-[#1A2436] overflow-hidden"
        >
          <button
            type="button"
            onClick={() => setTraderLogExpanded((v) => !v)}
            className="w-full px-2 py-1.5 flex items-center justify-between text-[10px] font-semibold text-emerald-300 hover:bg-[#0D131E]"
          >
            <span>🧠 Canlı Trader &amp; AI Eğitim Günlüğü ({traderLogs.length})</span>
            <ChevronDown className={`w-3 h-3 transition-transform ${traderLogExpanded ? "rotate-180" : ""}`} />
          </button>
          {traderLogExpanded && (
            <div className="max-h-[124px] overflow-y-auto divide-y divide-[#131B28] px-2 pb-1.5 text-[9.5px] font-mono">
              {traderLogs.length === 0 ? (
                <div className="py-2 text-muted font-sans">
                  Otonom AI Trader açık piyasalarda yüksek teyitli kurulum tarıyor...
                </div>
              ) : (
                traderLogs.slice(0, 10).map((lg) => (
                  <div key={lg.id} className="py-1 text-ink/90 leading-snug">
                    <span className="text-muted mr-1">[{formatShortTime(lg.ts)}]</span>
                    <span>{lg.message_tr}</span>
                  </div>
                ))
              )}
            </div>
          )}
        </div>
      </section>

      {/* Live AI Karar & Analiz Card with 1-Tap Instant AI-Level Execution */}
      {ai && (
        <section
          data-testid="test-ai-card"
          className="p-2.5 rounded-xl bg-[#0F141C] border border-indigo-400/40 space-y-2"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-semibold text-indigo-200 text-xs">
              <Brain className="w-3.5 h-3.5 text-emerald-400" />
              <span>AI Karar &amp; Analiz Kartı</span>
            </span>
            <span className="font-mono text-[11px] font-bold text-ink">
              {ai.bias} · %{ai.confidence_pct}
            </span>
          </div>
          <p className="text-[10.5px] text-muted leading-relaxed">{ai.headline_tr}</p>

          {(ai.news_catalyst || ai.causal_chain_tr || ai.shockwave_active || ai.priced_in) && (
            <div
              data-testid="test-news-catalyst-strip"
              className={`p-2 rounded-lg border space-y-1 text-[10px] leading-snug ${
                ai.shockwave_active
                  ? "bg-short/10 border-short/45"
                  : ai.priced_in
                    ? "bg-amber-500/10 border-amber-400/45"
                    : "bg-[#080C14] border-[#1D283A]"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-1">
                <span className="inline-flex items-center gap-1 font-mono font-bold text-[#38BDF8]">
                  <span>{ai.news_catalyst?.source_type === "X_TWEET" ? "𝕏 Canlı Tweet" : "𝕏 / Makro Özeti"}</span>
                  {ai.news_catalyst && (
                    <span className="text-muted font-normal">
                      · {ai.news_catalyst.source_handle || ai.news_catalyst.source_name} (🎯 %
                      {ai.news_catalyst.reliability_pct})
                    </span>
                  )}
                </span>
                <div className="flex items-center gap-1">
                  {ai.shockwave_active && (
                    <span className="px-1.5 py-0.2 rounded bg-short/20 border border-short/45 text-[9px] font-mono font-bold text-short">
                      🚨 Şok Dalga
                    </span>
                  )}
                  {ai.priced_in && (
                    <span className="px-1.5 py-0.2 rounded bg-amber-500/20 border border-amber-400/45 text-[9px] font-mono font-bold text-amber-300">
                      ⚠️ Fiyatlandı
                    </span>
                  )}
                </div>
              </div>
              {ai.news_catalyst?.title_tr && (
                <div className="text-ink font-medium">{ai.news_catalyst.title_tr}</div>
              )}
              {(ai.causal_chain_tr || ai.news_catalyst?.causal_chain_tr) && (
                <div className="text-muted">🧭 {ai.causal_chain_tr || ai.news_catalyst?.causal_chain_tr}</div>
              )}
            </div>
          )}

          <AiInstantExecutionBlock
            workspace="TEST"
            symbol={selectedSymbol}
            timeframe={timeframe}
            decimals={dec}
            aiBias={ai.bias}
            aiConfidencePct={ai.confidence_pct}
            aiRefEntry={ai.recommended_entry}
            aiSl={ai.recommended_sl}
            aiTp1={ai.recommended_tp1}
            aiTp2={ai.recommended_tp2}
            pricedIn={Boolean(ai.priced_in)}
            pricedInNoteTr={ai.priced_in_note_tr}
            shockwaveActive={Boolean(ai.shockwave_active)}
            shockwaveNoteTr={ai.shockwave_note_tr}
            askPrice={curAsk}
            bidPrice={curBid}
            midPrice={curPrice}
            atrHint={latestAtr}
            lotSize={activeLot}
            tradeAmountUsd={activeTradeUsd}
            budgetUsd={effectiveAccountBal}
            usedMarginUsd={summary.used_margin_usd}
            riskPct={riskPct}
            cryptoLeverage={cryptoLeverage}
            mt5MarginLeverage={mt5MarginLeverage}
            riskSpreadScore={ai.pillars.risk_spread}
            costErosionPct={ai.cost_erosion_pct}
            liveRsi={signalData?.overlays?.latest_rsi ?? null}
            ordering={ordering}
            onLotChange={setActiveLot}
            onTradeAmountUsdChange={setActiveTradeUsd}
            onBudgetChange={(nextBal) => {
              setBudgetUsd(nextBal);
              void handleUpdateTestConfig({ order_budget_usd: nextBal });
            }}
            onSyncChartLevels={(lv, side) => {
              setActiveSide(side);
              setLevelSyncMode("locked");
              setEditableLevels(lv);
            }}
            onApplyLevelsToForm={(lv, side) => {
              setActiveSide(side);
              setLevelSyncMode("locked");
              setEditableLevels(lv);
            }}
            onExecuteAiOrder={(dir, lv, chosenLot, chosenUsd) =>
              handleExecuteAiTestOrder(dir, lv, chosenLot, chosenUsd)
            }
          />
        </section>
      )}
    </div>
  );

  const renderPositionsList = () => {
    const closedRows = dailyHistoryOnly
      ? (state?.daily_closed_trades ?? [])
      : (state?.closed_trades ?? []);
    if (dockTab === "open") {
      if (liveOpenTrades.length === 0) {
        return (
          <div className="py-5 px-3 text-center text-muted text-xs">
            Açık test pozisyonu yok. Sağdaki (veya alttaki) <strong>TEST BUY / TEST SELL</strong> butonlarıyla anında canlı test işlemi açabilirsiniz.
          </div>
        );
      }
      return (
        <div className="space-y-1.5">
          {liveOpenTrades.map((t) => {
            const posInst = state?.instruments.find((i) => i.symbol === t.symbol);
            const posTick = liveTicks[t.symbol];
            const posStatus = posTick?.status ?? posInst?.status ?? "LIVE";
            const posMarketOpen =
              posTick?.market_open !== undefined
                ? posTick.market_open && posStatus !== "MARKET_CLOSED"
                : posInst?.market_open !== false && posStatus !== "MARKET_CLOSED";
            const is72hSource = t.strategy_source === "72H_TRIAL";
            const isAiSource =
              is72hSource ||
              t.strategy_source === "AI_TRADER" ||
              t.strategy_source === "AUTO_PRO" ||
              t.strategy_source === "AUTO_PERSONAL";

            const distress = evaluateOpenPositionDistress({
              direction: t.direction,
              entryPrice: t.entry_price,
              currentPrice: t.current_price,
              stopLoss: t.stop_loss,
              initialStopLoss: t.initial_stop_loss,
              bestPrice: t.best_price,
              mfeR: t.mfe_r,
              breakevenArmed: t.breakeven_armed,
              liveTrendOrSignalDir:
                t.symbol === selectedSymbol ? ai?.bias ?? signalData?.overlays?.latest_trend ?? null : null,
              shockwaveActive: Boolean(t.symbol === selectedSymbol && ai?.shockwave_active),
              shockwaveDirection: t.symbol === selectedSymbol ? ai?.shockwave_direction ?? null : null,
              shockwaveNoteTr: t.symbol === selectedSymbol ? ai?.shockwave_note_tr : undefined,
              marketOpen: posMarketOpen,
              openedAtIso: t.opened_at,
              atr: t.symbol === selectedSymbol ? latestAtr : undefined,
            });
            const sizeText = formatSizeByDisplayMode(
              t.symbol,
              t.lot_size ?? t.quantity,
              t.notional_size ?? t.entry_price,
              sizeMode,
              Boolean(t.notional_size)
            );
            const posFlash = tickFlashBySym[t.symbol];
            return (
              <div
                key={t.id}
                data-testid={`test-open-position-${t.id}`}
                className="px-3 py-2 rounded-xl bg-[#0F141C] border border-[#1E2636] space-y-1.5 font-mono text-[11px] tabular-nums"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        hasExplicitSymbolRef.current = true;
                        setSelectedSymbol(t.symbol);
                      }}
                      className="font-bold text-ink hover:text-[#38BDF8] underline-offset-2 hover:underline"
                    >
                      {t.symbol}
                    </button>
                    <span
                      className={`px-1.5 py-0.2 rounded text-[9.5px] font-sans font-bold border ${
                        is72hSource
                          ? "bg-gold/15 border-gold/55 text-gold"
                          : isAiSource
                            ? "bg-[#38BDF8]/15 border-[#38BDF8]/50 text-[#38BDF8]"
                            : "bg-amber-500/15 border-amber-400/45 text-amber-200"
                      }`}
                    >
                      {is72hSource ? "⏱️ 72S Otonom" : isAiSource ? "🤖 AI Trader" : "👤 Manuel"}
                    </span>
                    <span
                      className={`px-1.5 py-0.2 rounded text-[10px] font-bold ${
                        t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                      }`}
                    >
                      TEST {t.direction}
                    </span>
                    <span className="px-1.5 py-0.2 rounded bg-[#141C28] border border-[#38BDF8]/40 text-[10px] text-[#38BDF8] font-bold">
                      {sizeText}
                    </span>
                    <span className="text-[10px] text-muted">
                      {t.broker_leverage_ratio || `${Math.round(t.leverage)}x`}
                    </span>
                    {t.tp1_hit && (
                      <span className="px-1.5 py-0.2 rounded bg-long/15 border border-long/45 text-[9px] text-long font-sans font-semibold">
                        ✅ TP1 Alındı · SL Başabaş
                      </span>
                    )}
                    {!t.tp1_hit && t.sl_tightened_half && (
                      <span className="px-1.5 py-0.2 rounded bg-emerald-500/15 border border-emerald-400/40 text-[9px] text-emerald-200 font-sans font-semibold">
                        🛡️ +0.55R SL Daraltıldı
                      </span>
                    )}
                    {!t.tp1_hit && t.breakeven_armed && (
                      <span className="px-1.5 py-0.2 rounded bg-emerald-500/15 border border-emerald-400/40 text-[9px] text-emerald-200 font-sans">
                        Başa Baş
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-2 ml-auto">
                    <span className={t.unrealized_pnl >= 0 ? "text-long font-bold" : "text-short font-bold"}>
                      {t.unrealized_pnl >= 0 ? "+" : ""}${t.unrealized_pnl.toFixed(2)} ({t.roe_pct >= 0 ? "+" : ""}
                      %{t.roe_pct.toFixed(1)} ROE)
                    </span>
                    {!t.breakeven_armed && posMarketOpen && (
                      <button
                        type="button"
                        onClick={() => void handleBreakeven(t.id)}
                        className="h-6 px-2 rounded bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/45 text-emerald-200 font-sans text-[10px] inline-flex items-center gap-0.5"
                      >
                        <ShieldCheck className="w-3 h-3" />
                        <span>SL→BE</span>
                      </button>
                    )}
                    <button
                      type="button"
                      data-testid={`close-test-pos-${t.id}`}
                      onClick={() => void handleClosePosition(t.id)}
                      className="h-6 px-2 rounded bg-short/15 hover:bg-short/25 border border-short/45 text-short font-sans text-[10px]"
                    >
                      1-Tık Kapat
                    </button>
                  </div>
                </div>

                <div className="text-[10px] text-muted flex flex-wrap items-center justify-between gap-2">
                  <span>
                    Giriş <strong className="text-ink">{t.entry_price}</strong> → Güncel{" "}
                    <strong
                      className={`px-1 rounded transition-colors ${
                        posFlash === "up"
                          ? "bg-long/25 text-long"
                          : posFlash === "down"
                            ? "bg-short/25 text-short"
                            : "text-ink"
                      }`}
                    >
                      {t.current_price}
                    </strong>{" "}
                    · Teminat <strong className="text-ink">${(t.margin_used ?? 0).toFixed(2)}</strong>
                  </span>
                  <span>
                    SL <strong className="text-short">{t.stop_loss}</strong> · TP1 {t.tp1} · TP2{" "}
                    <strong className="text-long">{t.tp2}</strong>
                  </span>
                </div>

                {!posMarketOpen && (
                  <div
                    data-testid={`test-closed-market-banner-${t.id}`}
                    className="px-2.5 py-1.5 rounded-lg bg-indigo-500/15 border border-indigo-400/40 flex flex-wrap items-center justify-between gap-2 font-sans text-[10.5px] text-indigo-100"
                  >
                    <span>
                      🌙 Piyasa Hafta Sonu Kapalı (Cuma Kapanışı: <strong className="font-mono">{t.current_price}</strong>{" "}
                      — Pazar Gece Açılışta Canlı İlerler)
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        hasExplicitSymbolRef.current = true;
                        setSelectedSymbol(topLiveCryptoSymbol);
                        void handleUpdateTestConfig({ default_symbol: topLiveCryptoSymbol });
                      }}
                      className="px-2 py-0.5 rounded bg-long/20 hover:bg-long/30 border border-long/55 text-long font-semibold text-[10px] whitespace-nowrap"
                    >
                      ⚡ Şimdi Canlı Hareket Eden Kripto Testine Geç ({topLiveCryptoSymbol})
                    </button>
                  </div>
                )}

                <OpenPositionDistressBadge
                  distress={distress}
                  onMoveBreakeven={() => void handleBreakeven(t.id)}
                />
              </div>
            );
          })}
        </div>
      );
    }

    return (
      <div className="space-y-1.5">
        {state?.daily_report && (
          <div data-testid="test-daily-pnl-report" className="p-2.5 rounded-xl border border-emerald-400/35 bg-emerald-500/5 font-sans text-[11px]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <strong className="text-emerald-300">🧪 Günlük Test Kâr/Zarar · {state.daily_report.date_tr}</strong>
              <span className="text-muted">Simülasyon · İstanbul saati</span>
            </div>
            {state.daily_report.complete ? (
              <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 font-mono tabular-nums">
                <span>Net <strong className={state.daily_report.net_pnl_usd >= 0 ? "text-long" : "text-short"}>{state.daily_report.net_pnl_usd >= 0 ? "+" : ""}${state.daily_report.net_pnl_usd.toFixed(2)}</strong></span>
                <span>Brüt <strong className="text-ink">${state.daily_report.gross_pnl_usd.toFixed(2)}</strong></span>
                <span>Komisyon <strong className="text-ink">${state.daily_report.fees_usd.toFixed(2)}</strong></span>
                <span>Kapanan <strong className="text-ink">{state.daily_report.closed_count}</strong> ({state.daily_report.wins} kazanç / {state.daily_report.losses} kayıp)</span>
                <span>Açık pozisyon kâğıt K/Z <strong className="text-ink">${state.daily_report.open_unrealized_pnl_usd.toFixed(2)}</strong></span>
              </div>
            ) : (
              <p className="mt-1 text-amber-300">Günlük kayıtlar doğrulanamadı; gösterilen tutarlar eksik olabilir.</p>
            )}
          </div>
        )}
        <div className="flex items-center gap-1 text-[10px] font-sans">
          <button type="button" onClick={() => setDailyHistoryOnly(true)} className={`px-2 py-1 rounded border ${dailyHistoryOnly ? "border-emerald-400/60 text-emerald-300" : "border-[#263449] text-muted"}`}>Bugün</button>
          <button type="button" onClick={() => setDailyHistoryOnly(false)} className={`px-2 py-1 rounded border ${dailyHistoryOnly ? "border-emerald-400/60 text-emerald-300" : "border-[#263449] text-muted"}`}>Tüm geçmiş</button>
        </div>
        {closedRows.length === 0 && (
          <div className="py-5 px-3 text-center text-muted text-xs">
            {dailyHistoryOnly ? "Bugün kapanmış test işlemi yok." : "Henüz kapanmış test işlemi yok."} Her işlemin giriş/çıkış fiyatı, net K/Z ve komisyonu burada saklanır.
          </div>
        )}
        {closedRows.map((t) => {
          const badge = formatCloseReasonBadge(t.close_reason);
          const exitPx = t.exit_price ?? t.current_price;
          const is72hClosed = t.strategy_source === "72H_TRIAL";
          const isAiSource =
            is72hClosed ||
            t.strategy_source === "AI_TRADER" ||
            t.strategy_source === "AUTO_PRO" ||
            t.strategy_source === "AUTO_PERSONAL";
          const sizeText = formatSizeByDisplayMode(
            t.symbol,
            t.lot_size ?? t.quantity,
            t.notional_size ?? t.entry_price,
            sizeMode,
            Boolean(t.notional_size)
          );
          return (
            <div
              key={t.id}
              data-testid={`test-closed-position-${t.id}`}
              className="px-3 py-2 rounded-xl bg-[#0F141C] border border-[#1E2636] space-y-1 font-mono text-[11px] tabular-nums"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="font-bold text-ink">{t.symbol}</span>
                  <span
                    className={`px-1.5 py-0.2 rounded text-[9.5px] font-sans font-bold border ${
                      is72hClosed
                        ? "bg-gold/15 border-gold/55 text-gold"
                        : isAiSource
                          ? "bg-[#38BDF8]/15 border-[#38BDF8]/50 text-[#38BDF8]"
                          : "bg-amber-500/15 border-amber-400/45 text-amber-200"
                    }`}
                  >
                    {is72hClosed ? "⏱️ 72S Otonom" : isAiSource ? "🤖 AI Trader" : "👤 Manuel"}
                  </span>
                  <span
                    className={`px-1.5 py-0.2 rounded text-[10px] font-bold ${
                      t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                    }`}
                  >
                    {t.direction}
                  </span>
                  <span className="px-1.5 py-0.2 rounded bg-[#141C28] border border-[#38BDF8]/40 text-[10px] text-[#38BDF8] font-bold">
                    {sizeText}
                  </span>
                  <span className={`px-1.5 py-0.2 rounded border text-[9px] font-sans font-semibold ${badge.cls}`}>
                    {badge.label}
                  </span>
                  {t.brain_trained !== false && (
                    <span
                      data-testid={`test-brain-trained-badge-${t.id}`}
                      className="px-1.5 py-0.2 rounded bg-emerald-500/15 border border-emerald-400/50 text-[9px] font-sans font-semibold text-emerald-300"
                    >
                      🧬 Beyne İşlendi (+1 Eğitim Dersi)
                    </span>
                  )}
                </div>
                <span className={t.realized_pnl >= 0 ? "text-long font-bold" : "text-short font-bold"}>
                  {t.realized_pnl >= 0 ? "+" : ""}${t.realized_pnl.toFixed(2)} ({t.roe_pct >= 0 ? "+" : ""}%
                  {(t.roe_pct ?? 0).toFixed(1)} ROE)
                </span>
              </div>
              <div className="text-[10px] text-muted flex flex-wrap items-center justify-between gap-2">
                <span>
                  Fiyat: <strong className="text-ink">{t.entry_price} → {exitPx}</strong> · Teminat{" "}
                  <strong className="text-ink">${(t.margin_used ?? 0).toFixed(2)}</strong> · Kom{" "}
                  <strong className="text-ink">${(t.fee_usd ?? 0).toFixed(2)}</strong>
                  {typeof t.mfe_r === "number" && (
                    <>
                      {" "}
                      · MFE <strong className="text-long">+{t.mfe_r.toFixed(2)}R</strong>
                    </>
                  )}
                </span>
                <span>{formatShortTime(t.closed_at || t.opened_at)}</span>
              </div>
              {t.ai_lesson_tr && (
                <div className="px-2 py-1 rounded bg-emerald-500/10 border border-emerald-400/25 font-sans text-[10px] text-emerald-200 leading-snug">
                  {t.ai_lesson_tr}
                </div>
              )}
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div
      data-testid="test-workspace-root"
      className="h-dvh w-screen overflow-hidden flex flex-col bg-canvas text-ink select-none pt-[var(--qe-safe-top)] lg:pb-[var(--qe-safe-bottom)]"
    >
      {/* TOP BAR: Clean 2-Row Mobile/Foldable (< lg) & Single-Row Desktop (lg+) */}
      <header className="bg-[#0B0F17] border-b border-[#1E2636] px-2 sm:px-3 py-1.5 lg:py-0 lg:h-12 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-1.5 shrink-0 relative z-30">
        {/* MOBILE & FOLDABLE (< lg / < 1024px): Clean Zero-Collision 2-Row Header Grid */}
        <div className="lg:hidden flex flex-col gap-1.5 w-full min-w-0">
          {/* Row 1: Workspace Switcher (Left) + Test Vault Balance & Utilities (Right) */}
          <div className="flex items-center justify-between gap-1.5 w-full min-w-0">
            <WorkspaceSwitcher active="test" symbol={selectedSymbol} timeframe={timeframe} />

            <div className="flex items-center gap-1 shrink-0">
              {killSwitchActive && (
                <span
                  data-testid="test-kill-switch-badge-mobile"
                  className="h-8 px-2 rounded-lg bg-short/25 border border-short text-[10px] font-bold text-short inline-flex items-center gap-1 shrink-0 whitespace-nowrap animate-pulse motion-reduce:animate-none"
                >
                  <ShieldAlert className="w-3 h-3 shrink-0" />
                  <span>🛑</span>
                </span>
              )}

              <button
                type="button"
                data-testid="test-topbar-vault-badge-mobile"
                onClick={() => {
                  setSubView("live");
                  setEditBalOpen(true);
                }}
                title="Sıfır riskli Test & Simülasyon Kasası"
                className="h-8 px-2.5 rounded-lg bg-[#0F1824] hover:bg-[#152233] border border-[#38BDF8]/50 text-xs font-mono font-bold text-ink inline-flex items-center gap-1 shrink-0 whitespace-nowrap tabular-nums"
              >
                <Wallet className="w-3 h-3 text-[#38BDF8] shrink-0" />
                <span>${liveEquityUsd.toFixed(2)}</span>
              </button>

              <button
                type="button"
                onClick={() => openQuantumSpecialist()}
                aria-label="Quantum Uzman"
                className="h-8 w-8 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-gold inline-flex items-center justify-center shrink-0"
              >
                <Sparkles className="w-3.5 h-3.5" />
              </button>

              <button
                type="button"
                onClick={() => openMobileAppSettings()}
                aria-label="Uygulama Ayarları"
                className="hidden sm:inline-flex h-8 w-8 rounded-lg bg-[#111824] border border-[#243044] text-gold items-center justify-center shrink-0"
              >
                <Smartphone className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Row 2: Symbol Selector Pill (Left, max-w-[48%] truncate) + Compact AI Autopilot Pill (Right) */}
          <div className="flex items-center justify-between gap-1.5 w-full min-w-0">
            <div className="relative flex items-center gap-1.5 min-w-0 max-w-[48%]">
              <button
                type="button"
                data-testid="test-pair-popover-btn-mobile"
                onClick={() => setPairPopoverOpen((v) => !v)}
                className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172030] border border-[#243044] text-xs font-mono font-bold text-[#38BDF8] inline-flex items-center gap-1.5 min-w-0 max-w-full"
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                    (liveTicks[selectedSymbol]?.status ?? signalData?.tick?.status) === "MARKET_CLOSED"
                      ? "bg-indigo-300"
                      : "bg-long"
                  }`}
                />
                <span className="truncate">{selectedSymbol}</span>
                <ChevronDown className="w-3 h-3 text-muted shrink-0" />
              </button>
              {renderPairPopover()}

              {typeof curPrice === "number" && Number.isFinite(curPrice) && (
                <span className="hidden sm:inline font-mono text-xs font-bold tabular-nums text-ink truncate">
                  {curPrice.toFixed(dec)}
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <AIAutopilotMasterButton
                scope="TEST"
                symbol={selectedSymbol}
                timeframe={timeframe}
                compact
                onOpenDock={() => {
                  setSubView("live");
                  setMobileTicketOpen(true);
                  openRightSideAiAutopilotTab("TEST");
                }}
              />

              {isFoldableUnfolded && subView === "live" && (
                <button
                  type="button"
                  onClick={() => setFoldableSplitOpen((v) => !v)}
                  className={`h-8 px-2 rounded-lg border text-[11px] font-semibold inline-flex items-center gap-1 shrink-0 whitespace-nowrap ${
                    foldableSplitOpen
                      ? "bg-[#151C28] border-[#38BDF8]/60 text-[#38BDF8]"
                      : "bg-[#111824] border-[#243044] text-ink"
                  }`}
                >
                  <Columns2 className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">{foldableSplitOpen ? "Tam Grafik" : "2-Panel"}</span>
                </button>
              )}
            </div>
          </div>
        </div>

        {/* DESKTOP (lg+ / >= 1024px): Single-Row Institutional Header */}
        <div className="hidden lg:flex items-center justify-between gap-2 w-full min-w-0">
          <div className="flex items-center gap-2 min-w-0">
            <WorkspaceSwitcher active="test" symbol={selectedSymbol} timeframe={timeframe} />

            <div className="relative shrink-0">
              <button
                type="button"
                data-testid="test-pair-popover-btn"
                onClick={() => setPairPopoverOpen((v) => !v)}
                className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172030] border border-[#243044] text-xs font-mono font-bold text-[#38BDF8] inline-flex items-center gap-1 whitespace-nowrap"
              >
                <span>{selectedSymbol}</span>
                <ChevronDown className="w-3 h-3 text-muted" />
              </button>
              {renderPairPopover()}
            </div>

            <div className="flex items-baseline gap-1.5 font-mono tabular-nums whitespace-nowrap">
              <span className="text-sm font-bold text-ink">
                {typeof curPrice === "number" && Number.isFinite(curPrice) ? curPrice.toFixed(dec) : "—"}
              </span>
              <span className={`text-[11px] ${(Number(curChg) || 0) >= 0 ? "text-long" : "text-short"}`}>
                {(Number(curChg) || 0) >= 0 ? "+" : ""}
                {(Number(curChg) || 0).toFixed(2)}%
              </span>
              {(liveTicks[selectedSymbol]?.status ?? signalData?.tick?.status) === "MARKET_CLOSED" ? (
                <span
                  data-testid="test-market-closed-badge"
                  title={`Hafta sonu tatili${
                    liveTicks[selectedSymbol]?.reopens_at_tr || signalData?.tick?.reopens_at_tr
                      ? ` — Açılış: ${liveTicks[selectedSymbol]?.reopens_at_tr || signalData?.tick?.reopens_at_tr}`
                      : ""
                  }`}
                  className="px-1.5 py-0.5 rounded-full bg-indigo-500/15 border border-indigo-400/45 text-[10px] font-sans font-semibold text-indigo-200"
                >
                  🌙 Piyasa Kapalı
                </span>
              ) : (liveTicks[selectedSymbol]?.status ?? signalData?.tick?.status) === "DELAYED" ? (
                <span className="px-1.5 py-0.5 rounded-full bg-amber-500/15 border border-amber-400/45 text-[10px] font-sans font-semibold text-amber-300">
                  ⚠️ Yedek Akış
                </span>
              ) : (
                <span className="px-1.5 py-0.5 rounded-full bg-long/10 border border-long/40 text-[10px] font-mono font-semibold text-long inline-flex items-center gap-1">
                  <span className="w-1.5 h-1.5 rounded-full bg-long" />
                  <span>CANLI</span>
                </span>
              )}
            </div>
          </div>

          {/* CENTER (xl+): 5 Sub-View Switcher inside TopBar */}
          <div
            data-testid="test-subview-desktop-switcher"
            className="hidden xl:flex items-center gap-1 p-0.5 rounded-xl bg-[#080B0F] border border-[#1E2636] shrink-0 text-xs font-semibold"
          >
            {(
              [
                ["live", "📈 Canlı Test"],
                ["arena", "🏟️ 3-Mod Arena"],
                ["autosim", "🤖 72S Simülatör"],
                ["backtest", "📊 Strateji Testi"],
                ["pool", "🌐 80 Havuz"],
              ] as [TestSubViewId, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                data-testid={`test-subview-btn-${id}`}
                onClick={() => setSubView(id)}
                className={`h-8 px-2.5 rounded-lg whitespace-nowrap transition-colors ${
                  subView === id
                    ? "bg-[#151C26] border border-[#38BDF8]/55 text-[#38BDF8]"
                    : "text-muted hover:text-ink"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* RIGHT (lg+): Honest Test Vault Pill + AI Autopilot + Timeframes + Size Toggle + Specialist */}
          <div className="flex items-center gap-1.5 shrink-0">
            {killSwitchActive && (
              <span
                data-testid="test-kill-switch-badge"
                className="h-8 px-2 rounded-lg bg-short/25 border border-short text-[10px] font-bold text-short inline-flex items-center gap-1 whitespace-nowrap animate-pulse motion-reduce:animate-none"
              >
                <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                <span>🛑 ACİL DURDUR</span>
              </span>
            )}

            <AIAutopilotMasterButton
              scope="TEST"
              symbol={selectedSymbol}
              timeframe={timeframe}
              compact
              onOpenDock={() => {
                setSubView("live");
                openRightSideAiAutopilotTab("TEST");
              }}
            />

            <button
              type="button"
              data-testid="test-topbar-vault-badge"
              onClick={() => {
                setSubView("live");
                setEditBalOpen(true);
              }}
              title="Sıfır riskli Test & Simülasyon Kasası (Düzenlemek veya sıfırlamak için tıklayın)"
              className="h-8 px-2.5 rounded-lg bg-[#0F1824] hover:bg-[#152233] border border-[#38BDF8]/50 text-[11px] font-mono font-semibold text-[#38BDF8] inline-flex items-center gap-1 whitespace-nowrap tabular-nums"
            >
              <Wallet className="w-3 h-3 shrink-0" />
              <span className="hidden 2xl:inline">🧪 Test Kasası:</span>
              <span className="text-ink font-bold">${liveEquityUsd.toFixed(2)}</span>
              <span
                className={`hidden 2xl:inline text-[10px] ${
                  summary.realized_pnl_usd + liveUnrealizedSum >= 0 ? "text-long" : "text-short"
                }`}
              >
                ({summary.realized_pnl_usd + liveUnrealizedSum >= 0 ? "+" : ""}$
                {(summary.realized_pnl_usd + liveUnrealizedSum).toFixed(2)})
              </span>
            </button>

            {subView === "live" && (
              <div className="hidden 2xl:flex items-center bg-[#080B0F] rounded-lg border border-[#1E2636] p-0.5">
                {TF_OPTIONS.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setTimeframe(t.id)}
                    className={`h-7 px-2 rounded text-[11px] font-mono whitespace-nowrap ${
                      timeframe === t.id ? "bg-[#151C26] text-[#38BDF8] font-bold" : "text-muted hover:text-ink"
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
            )}

            <div className="hidden 2xl:block">
              <SizeDisplayToggle compact />
            </div>

            <button
              type="button"
              data-testid="test-open-specialist-btn"
              onClick={() => openQuantumSpecialist()}
              aria-label="Quantum Uzman"
              className="h-8 px-2.5 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-[11px] font-semibold text-gold inline-flex items-center gap-1 whitespace-nowrap"
            >
              <Sparkles className="w-3.5 h-3.5 shrink-0" />
              <span className="hidden xl:inline">Uzman</span>
            </button>

            <button
              type="button"
              onClick={() => openMobileAppSettings()}
              aria-label="Uygulama Ayarları"
              className="h-8 w-8 rounded-lg bg-[#111824] border border-[#243044] text-gold inline-flex items-center justify-center shrink-0"
            >
              <Smartphone className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* ROW 3: COMPACT SUB-BAR (< xl): 5 Sub-View Tabs + Timeframes */}
      <div
        data-testid="test-subview-compact-bar"
        className="xl:hidden min-h-[38px] py-1 bg-[#090D14] border-b border-[#1E2636] px-2 flex items-center justify-between gap-1.5 overflow-x-auto no-scrollbar shrink-0"
      >
        <div className="flex items-center gap-1.5 shrink-0">
          {(
            [
              ["live", "📈 Canlı Test"],
              ["arena", "🏟️ 3-Mod Arena"],
              ["autosim", "🤖 72S Simülatör"],
              ["backtest", "📊 Strateji Testi"],
              ["pool", "🌐 80 Havuz"],
            ] as [TestSubViewId, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              data-testid={`test-compact-subview-${id}`}
              onClick={() => setSubView(id)}
              className={`h-7 px-2.5 rounded-lg text-[11px] font-semibold whitespace-nowrap border shrink-0 transition-colors ${
                subView === id
                  ? "bg-[#151C26] border-[#38BDF8]/60 text-[#38BDF8]"
                  : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {subView === "live" && (
          <div className="lg:hidden flex items-center bg-[#080B0F] rounded-lg border border-[#1E2636] p-0.5 shrink-0">
            {TF_OPTIONS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTimeframe(t.id)}
                className={`px-1.5 py-0.5 rounded text-[10px] font-mono whitespace-nowrap ${
                  timeframe === t.id ? "bg-[#151C26] text-[#38BDF8] font-bold" : "text-muted"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* LIVE CLOSED-LOOP AI SELF-TRAINING TELEMETRY STRIP (`🧬 Canlı AI Öz-Eğitim Merkezi`) */}
      <div
        data-testid="test-ai-self-training-bar"
        className={`min-h-[30px] px-2.5 sm:px-3.5 py-1 border-b flex flex-wrap items-center justify-between gap-2 text-[10.5px] shrink-0 transition-colors ${
          brainLearningPulse
            ? "bg-emerald-500/20 border-emerald-400/70 text-emerald-100"
            : "bg-[#070B12] border-[#1A2434] text-muted"
        }`}
      >
        <div className="flex flex-wrap items-center gap-2 font-mono tabular-nums min-w-0">
          <span className="inline-flex items-center gap-1 font-sans font-bold text-emerald-300">
            <Brain className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            <span>🧬 Canlı AI Öz-Eğitim:</span>
          </span>
          <span
            data-testid="test-unified-version-badge"
            className="px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/50 text-emerald-300 font-bold"
          >
            {formatEngineCycleBadgeTr(
              aiTelemetry?.engine_version || aiTelemetry?.version,
              aiTelemetry?.brain_generation
            )}
          </span>
          <span>·</span>
          <span>
            Eğitilen İşlem: <strong className="text-ink">{aiTelemetry?.total_lessons ?? 0}</strong>
          </span>
          <span>·</span>
          <span>
            ML Örneklem: <strong className="text-emerald-300">{aiTelemetry?.ml_samples ?? 0}</strong>
          </span>
          <span>·</span>
          <span>
            Aktif Kural: <strong className="text-gold">{aiTelemetry?.active_rules_count ?? 0}</strong>
          </span>
          <span>·</span>
          <span>
            Motor:{" "}
            <strong className="text-emerald-200">
              {aiTelemetry?.regime_filter && aiTelemetry.regime_filter !== "Hurst + EV"
                ? aiTelemetry.regime_filter
                : "SFP + CVD + Killzone"}
            </strong>
          </span>
        </div>

        <div className="flex items-center gap-2 min-w-0 max-w-full lg:max-w-[52%]">
          {subView !== "backtest" && (
            <button
              type="button"
              data-testid="test-quick-one-click-btn"
              onClick={() => setSubView("backtest")}
              className="h-6 px-2.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/70 text-emerald-300 font-bold text-[10.5px] inline-flex items-center gap-1 shrink-0"
            >
              <span>🚀 Tek Tık Eğit &amp; Rapor</span>
            </button>
          )}
          {subView === "live" && (
            <button
              type="button"
              data-testid="test-mobile-watchlist-btn"
              onClick={() => setMobileWatchlistOpen(true)}
              className="lg:hidden h-6 px-2 rounded bg-[#111824] border border-[#38BDF8]/50 text-[#38BDF8] font-semibold text-[10px] inline-flex items-center gap-1 shrink-0"
            >
              <ListFilter className="w-3 h-3" />
              <span>
                {aiTelemetry?.active_pairs_count ?? state?.instruments.length ?? 50} Aktif / {aiTelemetry?.pool_size ?? 80} Havuz
              </span>
            </button>
          )}
          {aiTelemetry?.last_lesson_tr && (
            <span className="truncate text-[10px] text-emerald-200/95">
              Son Öğrenilen: &ldquo;{aiTelemetry.last_lesson_tr}&rdquo;
            </span>
          )}
        </div>
      </div>

      {/* SUB-VIEW 1 (DEFAULT): 📈 CANLI TEST İŞLEMİ (GRAFİK) */}
      {subView === "live" && (
        <>
          <main className="flex-1 flex min-h-0 min-w-0 overflow-hidden">
            {/* LEFT LIVE WATCHLIST RAIL (Desktop lg+ & Collapsible) */}
            <aside
              data-testid="test-watchlist-rail"
              className={`hidden lg:flex shrink-0 bg-[#080C13] border-r border-[#1E2636] flex-col min-h-0 transition-all ${
                railCollapsed ? "w-[36px]" : "w-[258px]"
              }`}
            >
              <div className="h-9 px-2 border-b border-[#1E2636] bg-[#090D14] flex items-center justify-between shrink-0">
                {!railCollapsed && (
                  <span className="text-[11px] font-semibold text-[#38BDF8] inline-flex items-center gap-1.5 truncate">
                    <ListFilter className="w-3.5 h-3.5 shrink-0" />
                    <span>
                      {aiTelemetry?.active_pairs_count ?? state?.instruments.length ?? 50} Aktif / {aiTelemetry?.pool_size ?? 80} Havuz Parite
                    </span>
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => setRailCollapsed((v) => !v)}
                  title={railCollapsed ? "Parite listesini aç" : "Parite listesini daralt"}
                  className="h-6 w-6 rounded hover:bg-[#141C28] text-muted hover:text-ink inline-flex items-center justify-center mx-auto lg:mx-0"
                >
                  {railCollapsed ? <ChevronRight className="w-3.5 h-3.5" /> : <ChevronLeft className="w-3.5 h-3.5" />}
                </button>
              </div>
              {!railCollapsed && renderWatchlistRailContent(false)}
            </aside>

            {/* Center Chart + Collapsible Open/History Dock */}
            <div className="flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden">
              <PersonalChart
                data={signalData}
                config={chartConfig}
                liveTick={activeTick ?? null}
                editableLevels={normLevels}
                lotSize={activeLot}
                tradeAmountUsd={activeTradeUsd}
                balanceUsd={effectiveAccountBal}
                usedMarginUsd={summary.used_margin_usd}
                mt5MarginLeverage={mt5MarginLeverage}
                ordering={ordering}
                workspaceScope="TEST"
                liveBrokerConnected
                activeTimeframe={timeframe}
                onSelectTimeframe={(nextTf) => {
                  setTimeframe(nextTf);
                  void testWorkspaceApi.updateConfig({ default_timeframe: nextTf }).catch(() => {});
                }}
                onLotChange={setActiveLot}
                onTradeAmountUsdChange={setActiveTradeUsd}
                onLevelsChange={(lv) => {
                  setLevelSyncMode("locked");
                  setEditableLevels(lv);
                }}
                onFlashToast={flashToast}
                onQuickChartOrder={async (ord) => {
                  const tr = await testWorkspaceApi.placeOrder({
                    symbol: selectedSymbol,
                    direction: ord.direction,
                    timeframe,
                    entry_price: ord.entryPrice,
                    stop_loss: ord.stopLoss,
                    tp1: ord.tp1,
                    tp2: ord.tp2,
                    lot_size: ord.lotSize,
                    budget_usd: ord.lotSize ? undefined : ord.stakeUsd,
                    leverage: ord.leverage,
                  });
                  await refreshState();
                  flashToast(
                    `✅ ${tr.symbol} ${ord.direction} @ ${ord.entryPrice} AI TP/SL ile Test Kasasında açıldı!`,
                    "ok"
                  );
                }}
                onExecuteSide={(side, lotVal, usdVal) => void handleExecuteTestOrder(side, lotVal, usdVal)}
              />

              {/* Desktop / Foldable Test Positions & Verified History Dock */}
              <section
                data-testid="test-positions-dock"
                className="hidden md:flex shrink-0 bg-[#0B0F17] border-t border-[#1E2636] flex-col"
              >
                <div className="h-[38px] px-3 flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      data-testid="test-dock-tab-ai-center"
                      onClick={() => {
                        setDockTab("ai_center");
                        setDockExpanded(true);
                      }}
                      className={`h-7 px-2.5 rounded-md text-[11px] font-bold whitespace-nowrap ${
                        dockExpanded && dockTab === "ai_center"
                          ? "bg-emerald-500/20 border border-emerald-400/60 text-emerald-300"
                          : "text-emerald-300/80 hover:text-emerald-200"
                      }`}
                    >
                      🤖 AI İşlem &amp; Periyot Analizi ({liveOpenTrades.length} Açık · {state?.closed_trades.length ?? 0} Kapanan)
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setDockTab("open");
                        setDockExpanded(true);
                      }}
                      className={`h-7 px-2.5 rounded-md text-[11px] font-semibold whitespace-nowrap ${
                        dockExpanded && dockTab === "open"
                          ? "bg-[#151C26] border border-[#38BDF8]/50 text-[#38BDF8]"
                          : "text-muted hover:text-ink"
                      }`}
                    >
                      Açık Test Pozisyonları ({liveOpenTrades.length})
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setDockTab("history");
                        setDockExpanded(true);
                      }}
                      className={`h-7 px-2.5 rounded-md text-[11px] font-semibold whitespace-nowrap ${
                        dockExpanded && dockTab === "history"
                          ? "bg-[#151C26] border border-[#38BDF8]/50 text-[#38BDF8]"
                          : "text-muted hover:text-ink"
                      }`}
                    >
                      Test Geçmişi ({state?.closed_trades.length ?? 0})
                    </button>
                    {liveOpenTrades.length > 0 && (
                      <button
                        type="button"
                        onClick={() => void handleCloseAll()}
                        className="h-6 px-2 rounded bg-short/15 hover:bg-short/25 border border-short/40 text-short text-[10px] font-semibold whitespace-nowrap"
                      >
                        Tümünü Kapat
                      </button>
                    )}
                  </div>

                  <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums">
                    <span className="text-muted">
                      Test Özsermaye: <strong className="text-ink">${liveEquityUsd.toFixed(2)}</strong>
                    </span>
                    <button
                      type="button"
                      onClick={() => setDockExpanded((v) => !v)}
                      className="h-7 px-2 rounded text-muted hover:text-ink inline-flex items-center gap-1 font-sans"
                    >
                      <span>{dockExpanded ? "Küçült" : "Aç"}</span>
                      <ChevronUp className={`w-3.5 h-3.5 transition-transform ${dockExpanded ? "rotate-180" : ""}`} />
                    </button>
                  </div>
                </div>

                {dockExpanded && (
                  <div
                    className={`${
                      dockTab === "ai_center" ? "max-h-[300px]" : "max-h-[190px]"
                    } border-t border-[#1E2636] overflow-y-auto p-2.5 bg-[#080B0F]`}
                  >
                    {dockTab === "ai_center" ? (
                      <AiSimulationPerformanceCenter
                        config={state?.config}
                        openTrades={liveOpenTrades}
                        closedTrades={state?.closed_trades ?? []}
                        analytics={state?.ai_simulation_analytics}
                        onJumpToChart={(sym, tf) => {
                          hasExplicitSymbolRef.current = true;
                          setSelectedSymbol(sym);
                          setTimeframe(tf);
                        }}
                        onUpdateConfig={async (patch) => {
                          const updated = await testWorkspaceApi.updateConfig(patch);
                          setState(updated.state);
                        }}
                      />
                    ) : (
                      renderPositionsList()
                    )}
                  </div>
                )}
              </section>
            </div>

            {/* Right Test Order Ticket & 🤖 AI İşlem Control Dock (Desktop lg+ OR Foldable Unfolded 2-Pane Split) */}
            {(isFoldableUnfolded ? foldableSplitOpen : true) && (
              <aside
                data-testid="test-order-ticket-aside"
                className={`${
                  isFoldableUnfolded
                    ? "flex w-[38%] min-w-[292px] max-w-[392px]"
                    : "hidden lg:flex w-[346px]"
                } shrink-0 bg-[#0B0F17] border-l border-[#1E2636] flex-col min-h-0`}
              >
                <div className="h-10 px-2 border-b border-[#1E2636] bg-[#090D14] grid grid-cols-2 gap-1 items-center shrink-0">
                  <button
                    type="button"
                    data-testid="test-right-tab-manual"
                    onClick={() => setRightDockMode("manual")}
                    className={`h-7 rounded-md text-[11px] font-semibold inline-flex items-center justify-center gap-1 transition-colors ${
                      rightDockMode === "manual"
                        ? "bg-[#151C28] border border-[#38BDF8]/60 text-[#38BDF8]"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    <FlaskConical className="w-3.5 h-3.5" />
                    <span>Manuel Emir ({levBadgeStr})</span>
                  </button>
                  <button
                    type="button"
                    data-testid="test-right-tab-ai-autopilot"
                    onClick={() => setRightDockMode("autopilot")}
                    className={`h-7 rounded-md text-[11px] font-bold inline-flex items-center justify-center gap-1 transition-colors ${
                      rightDockMode === "autopilot"
                        ? "bg-emerald-500/20 border border-emerald-400/65 text-emerald-300"
                        : "text-[#38BDF8] hover:text-emerald-300"
                    }`}
                  >
                    <Bot className="w-3.5 h-3.5" />
                    <span>🤖 AI İşlem</span>
                  </button>
                </div>
                {rightDockMode === "autopilot" ? (
                  <AIAutopilotDock
                    scope="TEST"
                    symbol={selectedSymbol}
                    timeframe={timeframe}
                    onToast={flashToast}
                  />
                ) : (
                  renderOrderTicketContent()
                )}
              </aside>
            )}
          </main>

          {/* Mobile Sticky Thumb Bar (< lg when not in Foldable Unfolded Split) */}
          {(!isFoldableUnfolded || !foldableSplitOpen) && (
            <div
              data-testid="test-mobile-thumb-bar"
              className="lg:hidden shrink-0 bg-[#0B0F17] border-t border-[#1E2636] px-2 pt-1.5 pb-[calc(6px+var(--qe-safe-bottom))] grid grid-cols-4 gap-1.5 z-30"
            >
              <button
                type="button"
                data-testid="test-thumb-buy-btn"
                onClick={() => {
                  setActiveSide("BUY");
                  setMobileTicketOpen(true);
                }}
                className="h-11 rounded-xl bg-long/20 hover:bg-long/30 border border-long/60 text-long flex flex-col items-center justify-center leading-tight"
              >
                <span className="text-[11px] font-bold">🟢 TEST BUY</span>
                <span className="text-[9.5px] font-mono text-ink">
                  {isLotMode ? formatLotLabel(selectedSymbol, activeLot) : formatUsdAmount(activeTradeUsd)}
                </span>
              </button>

              <button
                type="button"
                data-testid="test-thumb-sell-btn"
                onClick={() => {
                  setActiveSide("SELL");
                  setMobileTicketOpen(true);
                }}
                className="h-11 rounded-xl bg-short/20 hover:bg-short/30 border border-short/60 text-short flex flex-col items-center justify-center leading-tight"
              >
                <span className="text-[11px] font-bold">🔴 TEST SELL</span>
                <span className="text-[9.5px] font-mono text-ink">
                  {isLotMode ? formatLotLabel(selectedSymbol, activeLot) : formatUsdAmount(activeTradeUsd)}
                </span>
              </button>

              <button
                type="button"
                data-testid="test-thumb-ai-autopilot-btn"
                onClick={() => {
                  setRightDockMode("autopilot");
                  setMobileTicketOpen(true);
                }}
                className="h-11 rounded-xl bg-emerald-500/15 border border-emerald-400/55 text-emerald-300 flex flex-col items-center justify-center leading-tight"
              >
                <span className="text-[11px] font-bold inline-flex items-center gap-1">
                  <Bot className="w-3.5 h-3.5" />
                  <span>🤖 AI İşlem</span>
                </span>
                <span className="text-[9.5px] font-mono text-ink">${liveEquityUsd.toFixed(0)} Kasa</span>
              </button>

              <button
                type="button"
                data-testid="test-thumb-positions-btn"
                onClick={() => setMobilePositionsOpen(true)}
                className="h-11 rounded-xl bg-[#111824] border border-[#243044] text-ink flex flex-col items-center justify-center leading-tight"
              >
                <span className="text-[11px] font-semibold inline-flex items-center gap-1">
                  <Briefcase className="w-3 h-3 text-[#38BDF8]" />
                  <span>Testler</span>
                </span>
                <span className="text-[10px] font-mono text-[#38BDF8]">({liveOpenTrades.length})</span>
              </button>
            </div>
          )}

          {/* Mobile Test Order Ticket Sheet */}
          {mobileTicketOpen && (
            <div
              onClick={() => setMobileTicketOpen(false)}
              className="lg:hidden fixed inset-0 z-50 bg-black/65 backdrop-blur-[2px] flex items-end pt-[var(--qe-safe-top)]"
            >
              <div
                data-testid="test-mobile-ticket-sheet"
                onClick={(e) => e.stopPropagation()}
                className="w-full max-h-[86dvh] rounded-t-2xl bg-[#0B0F17] border-t border-[#253044] pb-[var(--qe-safe-bottom)] flex flex-col shadow-2xl"
              >
                <div className="w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />
                <div className="h-10 px-3 border-b border-[#1E2636] flex items-center justify-between gap-2 shrink-0">
                  <div className="inline-flex rounded-lg bg-[#080B0F] border border-[#1E2636] p-0.5 text-[11px] font-semibold">
                    <button
                      type="button"
                      onClick={() => setRightDockMode("manual")}
                      className={`h-7 px-2.5 rounded-md ${
                        rightDockMode === "manual" ? "bg-[#151C28] text-[#38BDF8]" : "text-muted"
                      }`}
                    >
                      ⚡ Manuel Emir
                    </button>
                    <button
                      type="button"
                      onClick={() => setRightDockMode("autopilot")}
                      className={`h-7 px-2.5 rounded-md font-bold ${
                        rightDockMode === "autopilot" ? "bg-emerald-500/20 text-emerald-300" : "text-[#38BDF8]"
                      }`}
                    >
                      🤖 AI İşlem
                    </button>
                  </div>
                  <button
                    type="button"
                    onClick={() => setMobileTicketOpen(false)}
                    className="p-1.5 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                {rightDockMode === "autopilot" ? (
                  <AIAutopilotDock
                    scope="TEST"
                    symbol={selectedSymbol}
                    timeframe={timeframe}
                    onToast={flashToast}
                  />
                ) : (
                  renderOrderTicketContent()
                )}
              </div>
            </div>
          )}

          {/* Mobile 17-Pair Watchlist Drawer */}
          {mobileWatchlistOpen && (
            <div
              onClick={() => setMobileWatchlistOpen(false)}
              className="lg:hidden fixed inset-0 z-50 bg-black/65 backdrop-blur-[2px] flex pt-[var(--qe-safe-top)] pb-[var(--qe-safe-bottom)]"
            >
              <div
                data-testid="test-mobile-watchlist-drawer"
                onClick={(e) => e.stopPropagation()}
                className="w-[min(310px,88vw)] h-full bg-[#090D14] border-r border-[#253044] flex flex-col shadow-2xl"
              >
                <div className="h-10 px-3 border-b border-[#1E2636] flex items-center justify-between shrink-0">
                  <span className="text-xs font-semibold text-[#38BDF8]">
                    📋 17 Canlı Test Paritesi
                  </span>
                  <button
                    type="button"
                    onClick={() => setMobileWatchlistOpen(false)}
                    className="p-1.5 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                {renderWatchlistRailContent(true)}
              </div>
            </div>
          )}

          {/* Mobile Open Test Positions & History Sheet */}
          {mobilePositionsOpen && (
            <div
              onClick={() => setMobilePositionsOpen(false)}
              className="lg:hidden fixed inset-0 z-50 bg-black/65 backdrop-blur-[2px] flex items-end pt-[var(--qe-safe-top)]"
            >
              <div
                onClick={(e) => e.stopPropagation()}
                className="w-full max-h-[84dvh] rounded-t-2xl bg-[#0B0F17] border-t border-[#253044] pb-[calc(12px+var(--qe-safe-bottom))] flex flex-col shadow-2xl"
              >
                <div className="w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />
                <div className="h-11 px-4 border-b border-[#1E2636] flex items-center justify-between shrink-0">
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => setDockTab("ai_center")}
                      className={`h-7 px-2.5 rounded-lg text-xs font-bold ${
                        dockTab === "ai_center" ? "bg-emerald-500/20 text-emerald-300" : "text-emerald-300/80"
                      }`}
                    >
                      🤖 AI Analiz
                    </button>
                    <button
                      type="button"
                      onClick={() => setDockTab("open")}
                      className={`h-7 px-2.5 rounded-lg text-xs font-semibold ${
                        dockTab === "open" ? "bg-[#151C26] text-[#38BDF8]" : "text-muted"
                      }`}
                    >
                      Açık ({liveOpenTrades.length})
                    </button>
                    <button
                      type="button"
                      onClick={() => setDockTab("history")}
                      className={`h-7 px-2.5 rounded-lg text-xs font-semibold ${
                        dockTab === "history" ? "bg-[#151C26] text-[#38BDF8]" : "text-muted"
                      }`}
                    >
                      Geçmiş ({state?.closed_trades.length ?? 0})
                    </button>
                  </div>
                  <button
                    type="button"
                    onClick={() => setMobilePositionsOpen(false)}
                    className="p-1.5 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <div className="flex-1 overflow-y-auto p-3">
                  {dockTab === "ai_center" ? (
                    <AiSimulationPerformanceCenter
                      config={state?.config}
                      openTrades={liveOpenTrades}
                      closedTrades={state?.closed_trades ?? []}
                      analytics={state?.ai_simulation_analytics}
                      onJumpToChart={(sym, tf) => {
                        hasExplicitSymbolRef.current = true;
                        setSelectedSymbol(sym);
                        setTimeframe(tf);
                        setMobilePositionsOpen(false);
                      }}
                      onUpdateConfig={async (patch) => {
                        const updated = await testWorkspaceApi.updateConfig(patch);
                        setState(updated.state);
                      }}
                    />
                  ) : (
                    renderPositionsList()
                  )}
                </div>
              </div>
            </div>
          )}
        </>
      )}

      {/* SUB-VIEW 1B: 🏟️ 3-MOD CANLI BORSA İKİZİ ARENASI */}
      {subView === "arena" && (
        <div className="flex-1 flex min-h-0 overflow-hidden">
          <LiveThreeModeArenaView
            selectedSymbol={selectedSymbol}
            onInspectSymbol={(sym) => {
              hasExplicitSymbolRef.current = true;
              setSelectedSymbol(sym);
              setSubView("live");
            }}
            onFlashToast={flashToast}
          />
        </div>
      )}

      {/* SUB-VIEW 2: 🤖 OTO-SİNYAL & 72S SİMÜLATÖR */}
      {subView === "autosim" && (
        <div className="flex-1 flex min-h-0 overflow-hidden pb-[var(--qe-safe-bottom)]">
          <SimulationLabView />
        </div>
      )}

      {/* SUB-VIEW 3: 📊 GEÇMİŞ STRATEJİ TESTİ (%100 KÖR WALK-FORWARD & KURAL STÜDYOSU v3) */}
      {subView === "backtest" && (
        <BacktestLabView
          instruments={state?.instruments ?? []}
          selectedSymbol={selectedSymbol}
          onAppliedState={(nextState) => {
            _cachedTestState = nextState;
            setState(nextState);
          }}
          onFlashToast={flashToast}
        />
      )}

      {/* SUB-VIEW 4: 🌐 80-PARİTE ÇOKLU BORSA HAVUZU & KÖR İŞLEM RAPORU */}
      {subView === "pool" && (
        <div className="flex-1 flex min-h-0 overflow-hidden pb-[var(--qe-safe-bottom)]">
          <PoolUniverseReportView
            onInspectSymbol={(sym) => {
              hasExplicitSymbolRef.current = true;
              setSelectedSymbol(sym);
              setSubView("live");
            }}
          />
        </div>
      )}

      {toast && (
        <div
          className={`fixed top-[calc(var(--qe-safe-top)+52px)] inset-x-3 md:top-auto md:bottom-[calc(20px+var(--qe-safe-bottom))] md:right-5 md:left-auto z-[70] px-3.5 py-2 rounded-xl border text-xs font-medium shadow-xl ${
            toast.tone === "err"
              ? "bg-panel border-short text-short"
              : "bg-panel border-[#38BDF8] text-[#38BDF8]"
          }`}
        >
          {toast.msg}
        </div>
      )}
    </div>
  );
}
