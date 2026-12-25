"use client";

import { create } from "zustand";
import { api, isRealBrokerRequiredError, setApiLocale } from "@/lib/api";
import { playSignalChime } from "@/lib/audioChime";
import { DEFAULT_LOCALE, formatDirection, type Locale } from "@/lib/i18n";
import {
  DEFAULT_TRADE_USD,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
  getSavedSizeDisplayMode,
  normalizeLot,
} from "@/lib/lots";
import type { LeverageChoice } from "@/components/LeverageBadge";
import { saveSharedPairContext, type TestOrderDraftHandoff } from "@/components/WorkspaceSwitcher";
import { hydrateEngineVersion } from "@/lib/version";
import { BUDGET_EVENT, defaultBudgetUsd } from "@/lib/memberPrefs";
import type {
  AlphaFilterConfig,
  AlphaScannerResponse,
  BrainStateResponse,
  EconomicEvent,
  ExecutionStateResponse,
  FeedStatusResponse,
  GuardrailsConfig,
  InstrumentWithTick,
  NavTab,
  NewsItem,
  PairAnalysisResponse,
  PerfMetricsResponse,
  RecipientRecord,
  SignalRecord,
  SignalSimulatorReport,
  SignalStyle,
  SimLiveUpdate,
  SimPosition,
  SimStateResponse,
  StyleSignalsResponse,
  TickSnapshot,
  TradePosition,
  TradingStyle,
  VeteranStateResponse,
  WhatsAppDeliveryRecord,
} from "@/lib/types";

export interface OverlayToggles {
  emaRibbon: boolean;
  vwap: boolean;
  orderBlocks: boolean;
  fvg: boolean;
  liquidity: boolean;
  tradeLevels: boolean;
}

function normalizeGuardrails(g: GuardrailsConfig): GuardrailsConfig {
  const cap = g.max_open_positions;
  return {
    ...g,
    max_open_positions: cap == null || cap === 3 || cap <= 0 ? null : cap,
  };
}

function migrateLegacyGuardrailsStorage(): void {
  if (typeof window === "undefined") return;
  try {
    for (const key of ["quantum-edge-guardrails", "guardrails", "quantum-edge-store"]) {
      const raw = window.localStorage.getItem(key);
      if (!raw) continue;
      if (raw.includes('"max_open_positions":3') || raw.includes('"max_open_positions": 3')) {
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        if (parsed && typeof parsed === "object") {
          if ("max_open_positions" in parsed && (parsed.max_open_positions === 3 || parsed.max_open_positions === 0)) {
            parsed.max_open_positions = null;
          }
          const execObj = parsed.execution as Record<string, unknown> | undefined;
          const gObj = (execObj?.guardrails ?? parsed.guardrails) as Record<string, unknown> | undefined;
          if (gObj && (gObj.max_open_positions === 3 || gObj.max_open_positions === 0)) {
            gObj.max_open_positions = null;
          }
          window.localStorage.setItem(key, JSON.stringify(parsed));
        }
      }
    }
  } catch {
    // ignore storage parse failures
  }
}

const _analysisLruCache = new Map<string, PairAnalysisResponse>();
const MAX_ANALYSIS_LRU = 12;

function getAnalysisLru(key: string): PairAnalysisResponse | undefined {
  const hit = _analysisLruCache.get(key);
  if (hit) {
    _analysisLruCache.delete(key);
    _analysisLruCache.set(key, hit);
  }
  return hit;
}

function setAnalysisLru(key: string, val: PairAnalysisResponse): void {
  if (_analysisLruCache.has(key)) {
    _analysisLruCache.delete(key);
  } else if (_analysisLruCache.size >= MAX_ANALYSIS_LRU) {
    const oldest = _analysisLruCache.keys().next().value;
    if (oldest !== undefined) _analysisLruCache.delete(oldest);
  }
  _analysisLruCache.set(key, val);
}

interface TerminalState {
  activeTab: NavTab;
  selectedSymbol: string;
  timeframe: string;
  wsConnected: boolean;
  wsLatencyMs: number;
  feedStatus: FeedStatusResponse | null;
  instruments: InstrumentWithTick[];
  latestTicks: Record<string, TickSnapshot>;
  analysis: PairAnalysisResponse | null;
  analysisError: string | null;
  activeAnalysisStyle: SignalStyle | null;
  activeSignalStyle: TradingStyle;
  signals: SignalRecord[];
  styleSignals: SignalRecord[];
  signalsByStyle: Partial<Record<TradingStyle, SignalRecord[]>>;
  styleCounts: Record<string, number>;
  lastSignalHeartbeatMs: number;
  lastSignalCycleMs: number;
  autoScanCycles: number;
  chimeEnabled: boolean;
  flashingSignals: Record<string, "BUY" | "SELL" | "NEUTRAL">;
  loadingStyleSignals: boolean;
  news: NewsItem[];
  calendar: EconomicEvent[];
  recipients: RecipientRecord[];
  deliveries: WhatsAppDeliveryRecord[];
  execution: ExecutionStateResponse | null;
  alphaData: AlphaScannerResponse | null;
  loadingAlpha: boolean;
  simState: SimStateResponse | null;
  signalSimReport: SignalSimulatorReport | null;
  compactDrawer: "none" | "watchlist" | "confluence";
  simReceivedAt: number;
  simBusy: string | null;
  veteranState: VeteranStateResponse | null;
  veteranBusy: boolean;
  brainState: BrainStateResponse | null;
  perfMetrics: PerfMetricsResponse | null;
  brainBusy: boolean;
  locale: Locale;
  veteranLocale: Locale;
  selectedLeverage: LeverageChoice;
  selectedLotBySymbol: Record<string, number>;
  selectedUsdBySymbol: Record<string, number>;
  receiptDrawerOpen: boolean;
  realBrokerPrompt: { messageTr?: string; draft: TestOrderDraftHandoff } | null;
  overlays: OverlayToggles;
  toast: { message: string; tone: "ok" | "err" | "warn" } | null;
  loadingAnalysis: boolean;

  setActiveTab: (tab: NavTab) => void;
  setSelectedSymbol: (symbol: string) => void;
  setTimeframe: (tf: string) => void;
  setRealBrokerPrompt: (prompt: { messageTr?: string; draft: TestOrderDraftHandoff } | null) => void;
  toggleOverlay: (key: keyof OverlayToggles) => void;
  showToast: (message: string, tone?: "ok" | "err" | "warn") => void;

  bootstrap: () => Promise<void>;
  fetchAnalysis: (symbol?: string, tf?: string, style?: SignalStyle | null) => Promise<void>;
  fetchSignals: () => Promise<void>;
  fetchStyleSignals: (style?: TradingStyle, refresh?: boolean) => Promise<void>;
  setActiveSignalStyle: (style: TradingStyle) => void;
  selectSignalCard: (sig: SignalRecord) => Promise<void>;
  scanAllPairs: () => Promise<void>;
  fetchAlphaOpportunities: () => Promise<void>;
  updateAlphaFilter: (cfg: AlphaFilterConfig) => Promise<void>;
  scanAlphaNow: () => Promise<void>;
  inspectOpportunity: (symbol: string, timeframe: string) => Promise<void>;
  setAlphaData: (data: AlphaScannerResponse) => void;
  fetchSimState: () => Promise<void>;
  fetchSignalSimReport: () => Promise<void>;
  setSignalSimReport: (report: SignalSimulatorReport) => void;
  setCompactDrawer: (drawer: "none" | "watchlist" | "confluence") => void;
  applySimUpdate: (update: SimLiveUpdate) => void;
  startTrial: () => Promise<void>;
  pauseTrial: () => Promise<void>;
  resetTrial: () => Promise<void>;
  setSimCapital: (startingEquity: number, book?: "ALL" | "TRIAL" | "MANUAL") => Promise<void>;
  quickEnterSim: (
    symbol: string,
    leverageOverride?: LeverageChoice,
    budgetUsdOverride?: number | null,
    lotSizeOverride?: number | null,
    directionOverride?: "BUY" | "SELL" | null
  ) => Promise<void>;
  closeSimPosition: (id: string) => Promise<void>;
  resetManualSim: () => Promise<void>;
  fetchVeteranState: () => Promise<void>;
  setVeteranState: (state: VeteranStateResponse) => void;
  fetchBrainState: () => Promise<void>;
  setBrainState: (state: BrainStateResponse) => void;
  fetchPerfMetrics: () => Promise<void>;
  triggerBrainEvolution: () => Promise<void>;
  runWalkForwardSuite: () => Promise<void>;
  restoreBrainJson: (payload: Record<string, unknown>) => Promise<void>;
  setVeteranLocale: (loc: "tr" | "en") => void;
  setSelectedLeverage: (lev: LeverageChoice) => void;
  setSelectedLot: (symbol: string, lot: number) => void;
  getSelectedLot: (symbol: string) => number;
  setSelectedUsd: (symbol: string, usd: number) => void;
  getSelectedUsd: (symbol: string) => number;
  setReceiptDrawerOpen: (open: boolean) => void;
  runVeteranAudit: (symbol?: string, style?: string) => Promise<void>;
  runBlindScalpReplay: () => Promise<void>;
  rollbackVeteranSnapshot: (snapshotId: string) => Promise<void>;
  resetVeteranProfiles: () => Promise<void>;
  fetchNews: (refresh?: boolean) => Promise<void>;
  fetchRecipients: () => Promise<void>;
  fetchDeliveries: () => Promise<void>;
  fetchExecution: () => Promise<void>;
  updateGuardrails: (cfg: GuardrailsConfig) => Promise<void>;
  executeSignalOrder: (
    sig: SignalRecord,
    leverageOverride?: LeverageChoice,
    lotSizeOverride?: number,
    budgetUsdOverride?: number
  ) => Promise<void>;
  executeAiLevelsOrder: (
    symbol: string,
    direction: "BUY" | "SELL",
    levels: { entry: number; sl: number; tp1: number; tp2: number },
    lotSize?: number,
    budgetUsd?: number
  ) => Promise<{ ok: boolean; code?: string; messageTr?: string; draft?: TestOrderDraftHandoff }>;
  executeManualLotOrder: (
    symbol: string,
    direction: "BUY" | "SELL",
    lotSize?: number,
    budgetUsd?: number
  ) => Promise<void>;
  movePositionBreakeven: (id: string) => Promise<void>;
  resetPaperAccount: (newBalanceUsd?: number) => Promise<void>;
  closePosition: (id: string) => Promise<void>;
  closeAllPositions: () => Promise<void>;
  dispatchSignalWhatsApp: (signalId: string) => Promise<void>;
  setLocale: (loc: Locale) => Promise<void>;
  toggleChime: () => void;
  applySignalStream: (payload: {
    heartbeat_ts_ms: number;
    cycle_ms?: number;
    cycles: number;
    counts?: Record<string, number>;
    signals_by_style?: Partial<Record<TradingStyle, SignalRecord[]>>;
    deltas?: Array<{
      event: string;
      key: string;
      symbol: string;
      style: string;
      direction?: "BUY" | "SELL" | "NEUTRAL";
      confidence?: number;
      prev_confidence?: number;
    }>;
    feeds?: FeedStatusResponse;
    veteran_state?: VeteranStateResponse;
    signal_sim_report?: SignalSimulatorReport;
  }) => void;

  applyTicksDelta: (payload: { ticks: TickSnapshot[]; latencyMs?: number }) => void;

  applyTickBatch: (payload: {
    ticks: TickSnapshot[];
    open_positions: TradePosition[];
    balance: { equity: number; starting_equity: number; daily_pnl: number };
    feeds?: FeedStatusResponse;
    latencyMs: number;
  }) => void;
  setWsConnected: (connected: boolean) => void;
}

export const useTerminalStore = create<TerminalState>((set, get) => ({
  activeTab: "terminal",
  selectedSymbol: "XAUUSD",
  timeframe: "15m",
  wsConnected: false,
  wsLatencyMs: 0,
  feedStatus: null,
  instruments: [],
  latestTicks: {},
  analysis: null,
  analysisError: null,
  activeAnalysisStyle: null,
  activeSignalStyle: "ALL",
  signals: [],
  styleSignals: [],
  signalsByStyle: {},
  styleCounts: { ALL: 0, SCALP: 0, INTRADAY: 0, SWING: 0 },
  lastSignalHeartbeatMs: Date.now(),
  lastSignalCycleMs: 4.2,
  autoScanCycles: 0,
  chimeEnabled: true,
  flashingSignals: {},
  loadingStyleSignals: false,
  news: [],
  calendar: [],
  recipients: [],
  deliveries: [],
  execution: null,
  alphaData: null,
  loadingAlpha: false,
  simState: null,
  signalSimReport: null,
  compactDrawer: "none",
  simReceivedAt: 0,
  simBusy: null,
  veteranState: null,
  veteranBusy: false,
  brainState: null,
  perfMetrics: null,
  brainBusy: false,
  locale: DEFAULT_LOCALE,
  veteranLocale: DEFAULT_LOCALE,
  selectedLeverage: "AUTO",
  selectedLotBySymbol: {},
  selectedUsdBySymbol: {},
  receiptDrawerOpen: false,
  realBrokerPrompt: null,
  overlays: {
    emaRibbon: true,
    vwap: true,
    orderBlocks: true,
    fvg: true,
    liquidity: true,
    tradeLevels: true,
  },
  toast: null,
  loadingAnalysis: false,

  setActiveTab: (tab) => set({ activeTab: tab }),

  setSelectedSymbol: (symbol) => {
    saveSharedPairContext(symbol, get().timeframe);
    set({ selectedSymbol: symbol, activeAnalysisStyle: null });
    void get().fetchAnalysis(symbol, get().timeframe, null);
  },

  setTimeframe: (tf) => {
    saveSharedPairContext(get().selectedSymbol, tf);
    set({ timeframe: tf, activeAnalysisStyle: null });
    void get().fetchAnalysis(get().selectedSymbol, tf, null);
  },

  setRealBrokerPrompt: (realBrokerPrompt) => set({ realBrokerPrompt }),

  toggleOverlay: (key) =>
    set((s) => ({ overlays: { ...s.overlays, [key]: !s.overlays[key] } })),

  showToast: (message, tone = "ok") => {
    set({ toast: { message, tone } });
    setTimeout(() => {
      if (get().toast?.message === message) set({ toast: null });
    }, 3800);
  },

  bootstrap: async () => {
    setApiLocale(DEFAULT_LOCALE);
    migrateLegacyGuardrailsStorage();
    if (typeof window !== "undefined") {
      try {
        window.localStorage.removeItem("i18nextLng");
        window.localStorage.removeItem("locale");
        window.localStorage.setItem("quantum-edge-locale", DEFAULT_LOCALE);
      } catch {
        // ignore storage errors
      }
    }
    try {
      const [
        instruments,
        signals,
        styleResp,
        news,
        calendar,
        recipients,
        deliveries,
        execution,
        alphaData,
        simState,
        feedStatus,
        veteranState,
        brainState,
        perfMetrics,
        signalSimReport,
      ] = await Promise.all([
        api.get<InstrumentWithTick[]>("/api/market/instruments").catch(() => get().instruments),
        api.get<SignalRecord[]>("/api/signals?limit=40").catch(() => get().signals),
        api.get<StyleSignalsResponse>("/api/signals/styles?style=ALL").catch(() => null),
        api.get<NewsItem[]>("/api/news").catch(() => get().news),
        api.get<EconomicEvent[]>("/api/news/calendar").catch(() => get().calendar),
        api.get<RecipientRecord[]>("/api/recipients").catch(() => get().recipients),
        api.get<WhatsAppDeliveryRecord[]>("/api/whatsapp/deliveries?limit=40").catch(() => get().deliveries),
        api.get<ExecutionStateResponse>("/api/execution/state?scope=PRO").catch(() => get().execution),
        api.get<AlphaScannerResponse>("/api/alpha/opportunities").catch(() => get().alphaData),
        api.get<SimStateResponse>("/api/sim/state").catch(() => get().simState),
        api.get<FeedStatusResponse>("/api/feeds/status").catch(() => get().feedStatus),
        api.get<VeteranStateResponse>("/api/veteran/state").catch(() => get().veteranState),
        api.get<BrainStateResponse>("/api/brain/state").catch(() => get().brainState),
        api.get<PerfMetricsResponse>("/api/perf/metrics").catch(() => get().perfMetrics),
        api.get<SignalSimulatorReport>("/api/sim/signal-report").catch(() => null),
      ]);
      const latestTicks: Record<string, TickSnapshot> = {};
      for (const inst of instruments) {
        if (inst.tick) latestTicks[inst.symbol] = inst.tick;
      }
      const currentSym = get().selectedSymbol;
      const currentValid = instruments.some((i) => i.symbol === currentSym);
      const fallbackLive = instruments.find((i) => i.tick !== null)?.symbol ?? currentSym;
      const initialSymbol = currentValid ? currentSym : fallbackLive;
      saveSharedPairContext(initialSymbol, get().timeframe);
      if (brainState) hydrateEngineVersion(brainState);
      set({
        selectedSymbol: initialSymbol,
        feedStatus,
        instruments,
        latestTicks,
        signals: signals.slice(0, 80),
        styleSignals: styleResp ? styleResp.signals.slice(0, 80) : get().styleSignals,
        signalsByStyle: styleResp ? { ...get().signalsByStyle, ALL: styleResp.signals } : get().signalsByStyle,
        styleCounts: styleResp ? styleResp.counts : get().styleCounts,
        news: news.slice(0, 60),
        calendar: calendar.slice(0, 40),
        recipients,
        deliveries: deliveries.slice(0, 80),
        execution: execution ? { ...execution, guardrails: normalizeGuardrails(execution.guardrails) } : get().execution,
        alphaData,
        simState,
        veteranState,
        brainState,
        perfMetrics,
        signalSimReport: signalSimReport ?? get().signalSimReport,
        simReceivedAt: Date.now(),
      });
      await get().fetchAnalysis(initialSymbol, get().timeframe, null);
    } catch {
      // Fault-isolated bootstrap: always attempt chart analysis without spamming global error banner
      await get().fetchAnalysis(get().selectedSymbol, get().timeframe, null);
    }
  },

  fetchAnalysis: async (symbol, tf, style) => {
    const sym = symbol || get().selectedSymbol;
    const timeframe = tf || get().timeframe;
    const styleParam = style !== undefined ? style : get().activeAnalysisStyle;
    const lruKey = `${sym}:${timeframe}:${styleParam || "DEFAULT"}`;
    const cached = getAnalysisLru(lruKey);
    if (cached) {
      set({ analysis: cached, analysisError: null, loadingAnalysis: false });
    } else {
      set({ loadingAnalysis: true, analysisError: null });
    }
    try {
      const encoded = encodeURIComponent(sym);
      const styleQ = styleParam ? `&style=${encodeURIComponent(styleParam)}` : "";
      const data = await api.get<PairAnalysisResponse>(
        `/api/market/${encoded}/analysis?timeframe=${timeframe}${styleQ}`
      );
      setAnalysisLru(lruKey, data);
      if (get().selectedSymbol === sym && get().timeframe === timeframe) {
        set({ analysis: data, analysisError: null, loadingAnalysis: false });
      } else {
        set({ loadingAnalysis: false });
      }
    } catch (err) {
      const msg = (err as Error).message;
      if (!cached) {
        set({ analysis: null, analysisError: msg, loadingAnalysis: false });
        get().showToast(`Analiz hatası: ${msg}`, "err");
      } else {
        set({ loadingAnalysis: false });
      }
    }
  },

  fetchSignals: async () => {
    const signals = await api.get<SignalRecord[]>("/api/signals?limit=40");
    set({ signals });
  },

  fetchStyleSignals: async (style, refresh = false) => {
    const target = style ?? get().activeSignalStyle;
    set({ loadingStyleSignals: true });
    try {
      const resp = await api.get<StyleSignalsResponse>(
        `/api/signals/styles?style=${encodeURIComponent(target)}&refresh=${refresh}`
      );
      set({
        styleSignals: resp.signals,
        styleCounts: resp.counts,
        loadingStyleSignals: false,
      });
    } catch (err) {
      set({ loadingStyleSignals: false });
      get().showToast(`Sinyal stili hatası: ${(err as Error).message}`, "err");
    }
  },

  setActiveSignalStyle: (style) => {
    const cached = get().signalsByStyle[style];
    if (cached && cached.length > 0) {
      set({ activeSignalStyle: style, styleSignals: cached });
      return;
    }
    set({ activeSignalStyle: style });
    void get().fetchStyleSignals(style, false);
  },

  toggleChime: () => set((s) => ({ chimeEnabled: !s.chimeEnabled })),

  applySignalStream: (payload) => {
    const activeStyle = get().activeSignalStyle;
    const byStyle = payload.signals_by_style ?? {};
    const nextList = byStyle[activeStyle] ?? byStyle.ALL ?? get().styleSignals;
    const allList = byStyle.ALL ?? get().signals;

    // Trigger 2-second Emerald/Coral flash & optional chime on new/upgraded >=75 signals
    const deltas = payload.deltas ?? [];
    const newFlash: Record<string, "BUY" | "SELL" | "NEUTRAL"> = {};
    let chimeDir: "BUY" | "SELL" | "NEUTRAL" | null = null;
    for (const d of deltas) {
      if (
        (d.event === "SIGNAL_ADDED" ||
          (d.event === "SCORE_CHANGED" && (d.confidence ?? 0) > (d.prev_confidence ?? 0))) &&
        (d.confidence ?? 0) >= 75
      ) {
        const dir = d.direction ?? "NEUTRAL";
        newFlash[d.key] = dir;
        if (!chimeDir) chimeDir = dir;
      }
    }

    if (Object.keys(newFlash).length > 0) {
      set((s) => ({
        signalsByStyle: { ...s.signalsByStyle, ...byStyle },
        styleSignals: nextList.slice(0, 80),
        signals: allList.slice(0, 80),
        styleCounts: payload.counts ?? s.styleCounts,
        lastSignalHeartbeatMs: payload.heartbeat_ts_ms || Date.now(),
        lastSignalCycleMs:
          typeof payload.cycle_ms === "number" && payload.cycle_ms > 0 ? payload.cycle_ms : s.lastSignalCycleMs,
        autoScanCycles: payload.cycles ?? s.autoScanCycles,
        feedStatus: payload.feeds ?? s.feedStatus,
        veteranState: payload.veteran_state ?? s.veteranState,
        signalSimReport: payload.signal_sim_report ?? s.signalSimReport,
        flashingSignals: { ...s.flashingSignals, ...newFlash },
      }));
      if (chimeDir && get().chimeEnabled) {
        playSignalChime(chimeDir);
      }
      setTimeout(() => {
        set((s) => {
          const remaining = { ...s.flashingSignals };
          for (const k of Object.keys(newFlash)) {
            delete remaining[k];
          }
          return { flashingSignals: remaining };
        });
      }, 2000);
    } else {
      set((s) => ({
        signalsByStyle: { ...s.signalsByStyle, ...byStyle },
        styleSignals: nextList.slice(0, 80),
        signals: allList.slice(0, 80),
        styleCounts: payload.counts ?? s.styleCounts,
        lastSignalHeartbeatMs: payload.heartbeat_ts_ms || Date.now(),
        lastSignalCycleMs:
          typeof payload.cycle_ms === "number" && payload.cycle_ms > 0 ? payload.cycle_ms : s.lastSignalCycleMs,
        autoScanCycles: payload.cycles ?? s.autoScanCycles,
        feedStatus: payload.feeds ?? s.feedStatus,
        veteranState: payload.veteran_state ?? s.veteranState,
        signalSimReport: payload.signal_sim_report ?? s.signalSimReport,
      }));
    }
  },

  selectSignalCard: async (sig) => {
    const sigStyle: SignalStyle = sig.style ?? "INTRADAY";
    const tf = sigStyle === "SCALP" ? "5m" : sigStyle === "SWING" ? "4h" : "15m";
    set({
      selectedSymbol: sig.symbol,
      timeframe: tf,
      activeAnalysisStyle: sigStyle,
      activeTab: "terminal",
    });
    await get().fetchAnalysis(sig.symbol, tf, sigStyle);
  },

  scanAllPairs: async () => {
    try {
      const scanned = await api.post<SignalRecord[]>(
        `/api/signals/scan?timeframe=${get().timeframe}&dispatch_alerts=true`
      );
      const [signals, deliveries] = await Promise.all([
        api.get<SignalRecord[]>("/api/signals?limit=40"),
        api.get<WhatsAppDeliveryRecord[]>("/api/whatsapp/deliveries?limit=40"),
        get().fetchStyleSignals(get().activeSignalStyle, false),
      ]);
      set({ signals, deliveries });
      const qualCount = scanned.filter((s) => s.status === "QUALIFIED").length;
      get().showToast(`${scanned.length} parite tarandı — ${qualCount} onaylı sinyal (>=75/100)`, "ok");
    } catch (err) {
      get().showToast(`Tarama başarısız: ${(err as Error).message}`, "err");
    }
  },

  fetchNews: async (refresh = false) => {
    const [news, calendar] = await Promise.all([
      api.get<NewsItem[]>(`/api/news?refresh=${refresh}`),
      api.get<EconomicEvent[]>("/api/news/calendar"),
    ]);
    set({ news, calendar });
  },

  fetchRecipients: async () => {
    const recipients = await api.get<RecipientRecord[]>("/api/recipients");
    set({ recipients });
  },

  fetchDeliveries: async () => {
    const deliveries = await api.get<WhatsAppDeliveryRecord[]>("/api/whatsapp/deliveries?limit=40");
    set({ deliveries });
  },

  fetchExecution: async () => {
    migrateLegacyGuardrailsStorage();
    const execution = await api.get<ExecutionStateResponse>("/api/execution/state?scope=PRO");
    set({
      execution: { ...execution, guardrails: normalizeGuardrails(execution.guardrails) },
    });
  },

  updateGuardrails: async (cfg) => {
    try {
      const normalized = normalizeGuardrails(cfg);
      const saved = await api.put<GuardrailsConfig>("/api/execution/guardrails", normalized);
      set((s) => ({
        execution: s.execution ? { ...s.execution, guardrails: normalizeGuardrails(saved) } : null,
      }));
      get().showToast(
        saved.kill_switch_active ? "ACİL DURDUR AKTİF — Tüm işlemler durduruldu" : "Risk kalkanları kaydedildi",
        saved.kill_switch_active ? "warn" : "ok"
      );
    } catch (err) {
      get().showToast((err as Error).message, "err");
    }
  },

  executeSignalOrder: async (sig, leverageOverride, lotSizeOverride, budgetUsdOverride) => {
    if (!sig.can_execute || sig.direction === "NEUTRAL" || sig.status === "BLOCKED") {
      get().showToast(
        sig.block_reason || "Onaysız veya engellenmiş sinyal ile işleme girilemez",
        "warn"
      );
      return;
    }
    const chosen = leverageOverride ?? get().selectedLeverage;
    const levPayload = chosen === "AUTO" ? (sig.recommended_leverage || 3) : chosen;
    const useUsdMode =
      (budgetUsdOverride !== undefined && budgetUsdOverride >= 1) ||
      (lotSizeOverride === undefined && getSavedSizeDisplayMode() !== "LOT");
    const cleanUsd = Math.max(
      1,
      Number((budgetUsdOverride ?? get().getSelectedUsd(sig.symbol)).toFixed(2))
    );
    const lotVal = useUsdMode
      ? undefined
      : (lotSizeOverride ?? get().selectedLotBySymbol[sig.symbol] ?? getLotSpec(sig.symbol).minLot);
    const midEntry = (sig.entry_low + sig.entry_high) / 2;
    try {
      const pos = await api.post<TradePosition>("/api/execution/order?scope=PRO", {
        symbol: sig.symbol,
        direction: sig.direction,
        entry_price: midEntry,
        stop_loss: sig.stop_loss,
        tp1: sig.tp1,
        tp2: sig.tp2,
        tp3: sig.tp3,
        signal_id: sig.id,
        leverage: levPayload,
        ...(useUsdMode ? { budget_usd: cleanUsd } : lotVal && lotVal > 0 ? { lot_size: lotVal } : {}),
      });
      await get().fetchExecution();
      const sizeStr = useUsdMode
        ? formatUsdAmount(cleanUsd)
        : formatLotLabel(sig.symbol, pos.lot_size ?? pos.quantity);
      const levStr = pos.broker_leverage_ratio || (pos.leverage ? `${Math.round(pos.leverage)}x` : "");
      get().showToast(
        `${sig.symbol} ${formatDirection(sig.direction, get().locale)} ${sizeStr} (${levStr}) işleme girildi (%${sig.confidence})`,
        "ok"
      );
    } catch (err) {
      if (isRealBrokerRequiredError(err)) {
        set({
          realBrokerPrompt: {
            messageTr: err.message_tr || err.message,
            draft: {
              symbol: sig.symbol,
              timeframe: get().timeframe,
              direction: sig.direction === "SELL" ? "SELL" : "BUY",
              ...(useUsdMode ? { budget_usd: cleanUsd } : { lot_size: lotVal }),
              entry_price: midEntry,
              stop_loss: sig.stop_loss,
              tp1: sig.tp1,
              tp2: sig.tp2,
              leverage: typeof levPayload === "number" ? levPayload : 3,
            },
          },
        });
        return;
      }
      get().showToast((err as Error).message, "err");
    }
  },

  executeAiLevelsOrder: async (symbol, direction, levels, lotSize, budgetUsd) => {
    const useUsdMode =
      (budgetUsd !== undefined && budgetUsd >= 1) &&
      (lotSize === undefined || getSavedSizeDisplayMode() !== "LOT");
    const cleanUsd = Math.max(1, Number((budgetUsd ?? get().getSelectedUsd(symbol)).toFixed(2)));
    const cleanLot = lotSize !== undefined ? normalizeLot(symbol, lotSize, true) : undefined;
    const chosen = get().selectedLeverage;
    const levPayload = chosen === "AUTO" ? 3 : chosen;
    try {
      const pos = await api.post<TradePosition>("/api/execution/order?scope=PRO", {
        symbol,
        direction,
        entry_price: levels.entry,
        stop_loss: levels.sl,
        tp1: levels.tp1,
        tp2: levels.tp2,
        ...(useUsdMode
          ? { budget_usd: cleanUsd }
          : { lot_size: cleanLot ?? getLotSpec(symbol).minLot }),
        leverage: levPayload,
      });
      await get().fetchExecution();
      const sizeStr = useUsdMode
        ? formatUsdAmount(cleanUsd)
        : formatLotLabel(symbol, pos.lot_size ?? cleanLot);
      get().showToast(
        `✅ ${symbol} ${direction} (${sizeStr}) AI seviyeleriyle açıldı · SL: ${pos.stop_loss} · TP1: ${pos.tp1}`,
        "ok"
      );
      return { ok: true };
    } catch (err) {
      if (isRealBrokerRequiredError(err)) {
        return {
          ok: false,
          code: "REAL_BROKER_REQUIRED",
          messageTr: err.message_tr || err.message,
          draft: {
            symbol,
            timeframe: get().timeframe,
            direction,
            ...(useUsdMode
              ? { budget_usd: cleanUsd }
              : { lot_size: cleanLot ?? getLotSpec(symbol).minLot }),
            entry_price: levels.entry,
            stop_loss: levels.sl,
            tp1: levels.tp1,
            tp2: levels.tp2,
            leverage: typeof levPayload === "number" ? levPayload : 3,
            auto_execute: true,
          },
        };
      }
      get().showToast((err as Error).message, "err");
      return { ok: false };
    }
  },

  executeManualLotOrder: async (symbol, direction, lotSize, budgetUsd) => {
    const useUsdMode =
      (budgetUsd !== undefined && budgetUsd >= 1) ||
      (lotSize === undefined && getSavedSizeDisplayMode() !== "LOT");
    const cleanUsd = Math.max(1, Number((budgetUsd ?? get().getSelectedUsd(symbol)).toFixed(2)));
    const cleanLot = lotSize !== undefined ? normalizeLot(symbol, lotSize, true) : getLotSpec(symbol).minLot;
    const liveTk = get().latestTicks[symbol];
    const sig = get().analysis?.symbol === symbol ? get().analysis?.signal : null;
    const rawPx =
      (direction === "BUY" ? liveTk?.ask : liveTk?.bid) ??
      liveTk?.price ??
      (sig ? (sig.entry_low + sig.entry_high) / 2 : 0);
    if (!rawPx || rawPx <= 0) {
      get().showToast("Canlı fiyat bekleniyor, lütfen birkaç saniye sonra tekrar deneyin", "warn");
      return;
    }
    const inst = get().instruments.find((i) => i.symbol === symbol);
    const dec = inst?.decimals ?? 2;
    const dist =
      sig && sig.stop_loss > 0
        ? Math.max(Math.abs(((sig.entry_low + sig.entry_high) / 2) - sig.stop_loss), rawPx * 0.0018)
        : rawPx * 0.0025;
    const entry = Number(rawPx.toFixed(dec));
    const sl = Number((direction === "BUY" ? entry - dist : entry + dist).toFixed(dec));
    const tp1 = Number((direction === "BUY" ? entry + dist * 1.65 : entry - dist * 1.65).toFixed(dec));
    const tp2 = Number((direction === "BUY" ? entry + dist * 2.6 : entry - dist * 2.6).toFixed(dec));
    const tp3 = Number((direction === "BUY" ? entry + dist * 3.5 : entry - dist * 3.5).toFixed(dec));
    const chosen = get().selectedLeverage;
    const levPayload = chosen === "AUTO" ? 3 : chosen;
    try {
      const pos = await api.post<TradePosition>("/api/execution/order?scope=PRO", {
        symbol,
        direction,
        entry_price: entry,
        stop_loss: sl,
        tp1,
        tp2,
        tp3,
        ...(useUsdMode ? { budget_usd: cleanUsd } : { lot_size: cleanLot }),
        leverage: levPayload,
      });
      await get().fetchExecution();
      const sizeStr = useUsdMode
        ? formatUsdAmount(cleanUsd)
        : formatLotLabel(symbol, pos.lot_size ?? cleanLot);
      get().showToast(
        `${symbol} ${formatDirection(direction, get().locale)} ${sizeStr} @ ${pos.entry_price} açıldı`,
        "ok"
      );
    } catch (err) {
      if (isRealBrokerRequiredError(err)) {
        set({
          realBrokerPrompt: {
            messageTr: err.message_tr || err.message,
            draft: {
              symbol,
              timeframe: get().timeframe,
              direction,
              ...(useUsdMode ? { budget_usd: cleanUsd } : { lot_size: cleanLot }),
              entry_price: entry,
              stop_loss: sl,
              tp1,
              tp2,
              leverage: typeof levPayload === "number" ? levPayload : 3,
            },
          },
        });
        return;
      }
      get().showToast((err as Error).message, "err");
    }
  },

  movePositionBreakeven: async (id) => {
    try {
      await api.post(`/api/execution/positions/${id}/breakeven`);
      await get().fetchExecution();
      get().showToast("Stop seviyesi başabaşa (Giriş) çekildi 🛡️", "ok");
    } catch (err) {
      get().showToast((err as Error).message, "err");
    }
  },

  resetPaperAccount: async (newBalanceUsd) => {
    try {
      const nextExec = await api.post<ExecutionStateResponse>(
        "/api/execution/paper-reset",
        newBalanceUsd !== undefined ? { new_balance_usd: newBalanceUsd } : {}
      );
      set({
        execution: { ...nextExec, guardrails: normalizeGuardrails(nextExec.guardrails) },
      });
      get().showToast(
        `Simülasyon bakiyesi $${(nextExec.balance.starting_equity ?? newBalanceUsd ?? 100).toFixed(2)} seviyesine sıfırlandı`,
        "ok"
      );
    } catch (err) {
      get().showToast((err as Error).message, "err");
    }
  },

  closePosition: async (id) => {
    try {
      await api.post(`/api/execution/positions/${id}/close`);
      await get().fetchExecution();
      get().showToast("Pozisyon kapatıldı", "ok");
    } catch (err) {
      get().showToast((err as Error).message, "err");
    }
  },

  closeAllPositions: async () => {
    try {
      const res = await api.post<{ closed_count: number }>("/api/execution/positions/close-all");
      await get().fetchExecution();
      get().showToast(`${res.closed_count} açık pozisyon kapatıldı`, "ok");
    } catch (err) {
      get().showToast((err as Error).message, "err");
    }
  },

  dispatchSignalWhatsApp: async (signalId) => {
    try {
      const res = await api.post<{ deliveries_count: number }>(
        `/api/signals/${signalId}/dispatch-whatsapp`
      );
      await get().fetchDeliveries();
      get().showToast(`WhatsApp uyarısı ${res.deliveries_count} alıcıya iletildi`, "ok");
    } catch (err) {
      get().showToast((err as Error).message, "err");
    }
  },

  setLocale: async (loc) => {
    setApiLocale(loc);
    set({ locale: loc, veteranLocale: loc });
    if (typeof window !== "undefined") {
      try {
        window.localStorage.setItem("quantum-edge-locale", loc);
      } catch {
        // ignore
      }
    }
    await Promise.all([
      get().fetchAnalysis(get().selectedSymbol, get().timeframe, get().activeAnalysisStyle),
      get().fetchSignals(),
      get().fetchStyleSignals(get().activeSignalStyle, false),
      get().fetchAlphaOpportunities(),
      get().fetchNews(false),
    ]);
  },

  applyTicksDelta: ({ ticks, latencyMs }) => {
    if (!ticks || ticks.length === 0) return;
    set((s) => {
      let changedAny = false;
      const latestTicks: Record<string, TickSnapshot> = { ...s.latestTicks };
      const deltaMap = new Map<string, TickSnapshot>();
      for (const t of ticks) {
        const prev = s.latestTicks[t.symbol];
        if (
          !prev ||
          prev.price !== t.price ||
          prev.bid !== t.bid ||
          prev.ask !== t.ask ||
          prev.status !== t.status ||
          prev.change_24h_pct !== t.change_24h_pct
        ) {
          latestTicks[t.symbol] = t;
          deltaMap.set(t.symbol, t);
          changedAny = true;
        }
      }
      if (!changedAny) return s;
      const instruments = s.instruments.map((inst) => {
        const nextTick = deltaMap.get(inst.symbol);
        return nextTick ? { ...inst, tick: nextTick } : inst;
      });
      return {
        latestTicks,
        instruments,
        wsLatencyMs: latencyMs ?? s.wsLatencyMs,
      };
    });
  },

  applyTickBatch: ({ ticks, open_positions, balance, feeds, latencyMs }) => {
    const tickMap = new Map(ticks.map((t) => [t.symbol, t]));
    set((s) => {
      const nextFeedStatus = feeds ?? s.feedStatus;
      const latestTicks: Record<string, TickSnapshot> = { ...s.latestTicks };
      for (const t of ticks) latestTicks[t.symbol] = t;

      const instruments = s.instruments.map((inst) => {
        const nextTick = tickMap.get(inst.symbol);
        const nextFeed = nextFeedStatus?.symbols?.[inst.symbol] ?? inst.feed;
        const prevTick = inst.tick;
        const tickUnchanged =
          (!nextTick ||
            (prevTick &&
              prevTick.price === nextTick.price &&
              prevTick.bid === nextTick.bid &&
              prevTick.ask === nextTick.ask &&
              prevTick.status === nextTick.status &&
              prevTick.change_24h_pct === nextTick.change_24h_pct)) &&
          nextFeed === inst.feed;
        if (tickUnchanged) return inst;
        return {
          ...inst,
          tick: nextTick ?? inst.tick,
          feed: nextFeed,
        };
      });

      const execution = s.execution
        ? { ...s.execution, open_positions, balance }
        : s.execution;

      return { instruments, latestTicks, execution, feedStatus: nextFeedStatus, wsLatencyMs: latencyMs };
    });
  },

  setWsConnected: (connected) => {
    const prev = get();
    const clearErrToast =
      connected && prev.toast?.tone === "err" ? null : prev.toast;
    set({
      wsConnected: connected,
      ...(connected ? { analysisError: null, toast: clearErrToast } : {}),
    });
    if (connected) {
      if (prev.instruments.length === 0) {
        void get().bootstrap();
      } else if (!prev.analysis) {
        void get().fetchAnalysis(prev.selectedSymbol, prev.timeframe, prev.activeAnalysisStyle);
      }
    }
  },

  setAlphaData: (alphaData) => set({ alphaData }),

  fetchAlphaOpportunities: async () => {
    set({ loadingAlpha: true });
    try {
      const alphaData = await api.get<AlphaScannerResponse>("/api/alpha/opportunities");
      set({ alphaData, loadingAlpha: false });
    } catch (err) {
      set({ loadingAlpha: false });
      get().showToast(`Fırsat tarama hatası: ${(err as Error).message}`, "err");
    }
  },

  updateAlphaFilter: async (cfg) => {
    set({ loadingAlpha: true });
    try {
      const alphaData = await api.put<AlphaScannerResponse>("/api/alpha/config", cfg);
      set({ alphaData, loadingAlpha: false });
    } catch (err) {
      set({ loadingAlpha: false });
      get().showToast(`Filtre güncelleme hatası: ${(err as Error).message}`, "err");
    }
  },

  scanAlphaNow: async () => {
    set({ loadingAlpha: true });
    try {
      const alphaData = await api.post<AlphaScannerResponse>("/api/alpha/scan");
      set({ alphaData, loadingAlpha: false });
      await Promise.all([get().fetchSignals(), get().fetchDeliveries()]);
      get().showToast(
        `Fırsat Tarayıcısı güncellendi — ${alphaData.passing_count}/${alphaData.total_monitored} uygun`,
        "ok"
      );
    } catch (err) {
      set({ loadingAlpha: false });
      get().showToast(`Fırsat tarama hatası: ${(err as Error).message}`, "err");
    }
  },

  inspectOpportunity: async (symbol, timeframe) => {
    const tf = timeframe.toLowerCase();
    set({ selectedSymbol: symbol, timeframe: tf, activeTab: "terminal" });
    await get().fetchAnalysis(symbol, tf);
  },

  fetchSimState: async () => {
    try {
      const simState = await api.get<SimStateResponse>("/api/sim/state");
      set({ simState, simReceivedAt: Date.now() });
    } catch {
      // transient — the next poll or WebSocket frame will refresh
    }
  },

  fetchSignalSimReport: async () => {
    try {
      const signalSimReport = await api.get<SignalSimulatorReport>("/api/sim/signal-report");
      set({ signalSimReport });
    } catch {
      // ignore transient error
    }
  },

  setSignalSimReport: (signalSimReport) => set({ signalSimReport }),
  setCompactDrawer: (compactDrawer) => set({ compactDrawer }),

  applySimUpdate: (update) =>
    set((s) => ({
      simState: s.simState ? { ...s.simState, ...update } : s.simState,
      simReceivedAt: Date.now(),
    })),

  startTrial: async () => {
    set({ simBusy: "trial" });
    try {
      const simState = await api.post<SimStateResponse>("/api/sim/trial/start");
      set({ simState, simReceivedAt: Date.now(), simBusy: null });
      get().showToast(
        `72S deneme başlatıldı — ${simState.trial.elite_count} elit parite kilitli, ${simState.books.TRIAL.open_positions} pozisyon açıldı`,
        "ok"
      );
    } catch (err) {
      set({ simBusy: null });
      get().showToast((err as Error).message, "err");
    }
  },

  pauseTrial: async () => {
    set({ simBusy: "trial" });
    try {
      const simState = await api.post<SimStateResponse>("/api/sim/trial/pause");
      set({ simState, simReceivedAt: Date.now(), simBusy: null });
      get().showToast("Deneme duraklatıldı — açık pozisyonlar korunuyor", "warn");
    } catch (err) {
      set({ simBusy: null });
      get().showToast((err as Error).message, "err");
    }
  },

  resetTrial: async () => {
    set({ simBusy: "trial" });
    try {
      const simState = await api.post<SimStateResponse>("/api/sim/trial/reset");
      set({ simState, simReceivedAt: Date.now(), simBusy: null });
      get().showToast("72S deneme sıfırlandı", "warn");
    } catch (err) {
      set({ simBusy: null });
      get().showToast((err as Error).message, "err");
    }
  },

  setSimCapital: async (startingEquity, book = "ALL") => {
    const cleanEq = Math.max(1, Number(startingEquity) || 100);
    set({ simBusy: "capital" });
    try {
      const simState = await api.post<SimStateResponse>("/api/sim/capital", {
        starting_equity: cleanEq,
        book,
      });
      set({ simState, simReceivedAt: Date.now(), simBusy: null });
      get().showToast(`Simülasyon başlangıç sermayesi $${cleanEq.toFixed(2)} olarak güncellendi`, "ok");
    } catch (err) {
      set({ simBusy: null });
      get().showToast((err as Error).message, "err");
    }
  },

  quickEnterSim: async (
    symbol,
    leverageOverride,
    budgetUsdOverride,
    lotSizeOverride,
    directionOverride
  ) => {
    set({ simBusy: symbol });
    const chosen = leverageOverride ?? get().selectedLeverage;
    const levPayload = chosen === "AUTO" ? null : chosen;
    const fallbackUsd = get().selectedUsdBySymbol[symbol] ?? defaultBudgetUsd();
    const useLot = lotSizeOverride != null && lotSizeOverride > 0;
    try {
      const res = await api.post<{ position: SimPosition; state: SimStateResponse }>("/api/sim/quick-enter", {
        symbol,
        leverage: levPayload,
        budget_usd: useLot ? null : Math.max(1, budgetUsdOverride ?? fallbackUsd),
        lot_size: useLot ? lotSizeOverride : null,
        direction: directionOverride ?? null,
      });
      set({ simState: res.state, simReceivedAt: Date.now(), simBusy: null });
      const p = res.position;
      const levTag = p.leverage ? ` · ${Math.round(p.leverage)}x` : "";
      const marginTag = p.margin_used ? ` · $${p.margin_used.toFixed(2)}` : "";
      get().showToast(
        `Simüle ${formatDirection(p.direction, get().locale)} ${p.symbol}${levTag}${marginTag} @ ${p.entry_price.toFixed(p.decimals)}`,
        "ok"
      );
    } catch (err) {
      set({ simBusy: null });
      get().showToast((err as Error).message, "err");
    }
  },

  closeSimPosition: async (id) => {
    try {
      const res = await api.post<{ position: SimPosition; state: SimStateResponse }>(
        `/api/sim/positions/${id}/close`
      );
      set({ simState: res.state, simReceivedAt: Date.now() });
      get().showToast(
        `${res.position.symbol} kapatıldı — ${res.position.realized_pnl >= 0 ? "+" : ""}$${res.position.realized_pnl.toFixed(2)}`,
        "ok"
      );
    } catch (err) {
      get().showToast((err as Error).message, "err");
    }
  },

  resetManualSim: async () => {
    try {
      const simState = await api.post<SimStateResponse>("/api/sim/manual/reset");
      set({ simState, simReceivedAt: Date.now() });
      get().showToast("Manuel simülasyon cüzdanı $100.00 seviyesine sıfırlandı", "warn");
    } catch (err) {
      get().showToast((err as Error).message, "err");
    }
  },

  fetchVeteranState: async () => {
    try {
      const veteranState = await api.get<VeteranStateResponse>("/api/veteran/state");
      set({ veteranState });
    } catch {
      // ignore transient error
    }
  },

  setVeteranState: (veteranState) => set({ veteranState }),
  fetchBrainState: async () => {
    try {
      const brainState = await api.get<BrainStateResponse>("/api/brain/state");
      hydrateEngineVersion(brainState);
      set({ brainState });
    } catch {
      // ignore transient error
    }
  },
  setBrainState: (brainState) => {
    hydrateEngineVersion(brainState);
    set({ brainState });
  },
  fetchPerfMetrics: async () => {
    try {
      const perfMetrics = await api.get<PerfMetricsResponse>("/api/perf/metrics");
      set({ perfMetrics });
    } catch {
      // ignore transient error
    }
  },
  triggerBrainEvolution: async () => {
    set({ brainBusy: true });
    try {
      const res = await api.post<{ created_shadows: number; state: BrainStateResponse }>("/api/brain/evolve");
      set({ brainState: res.state, brainBusy: false });
      get().showToast(
        `Kalıcı Beyin v${res.state.brain_version}: ${res.created_shadows} yeni OOS gölge deneyi başlatıldı`,
        "ok"
      );
    } catch (err) {
      set({ brainBusy: false });
      get().showToast(`Beyin evrim hatası: ${(err as Error).message}`, "err");
    }
  },
  runWalkForwardSuite: async () => {
    set({ brainBusy: true });
    try {
      const res = await api.post<{
        walk_forward: {
          pairs_evaluated: number;
          post_fee_net_profit_pct: number;
          avg_post_fee_pf: number;
          multi_regime_passed_pairs: number;
        };
        state: BrainStateResponse;
      }>("/api/brain/walk-forward");
      set({ brainState: res.state, brainBusy: false });
      get().showToast(
        `30–90G Walk-Forward (${res.walk_forward.pairs_evaluated} parite): Komisyon sonrası ${res.walk_forward.post_fee_net_profit_pct >= 0 ? "+" : ""}${res.walk_forward.post_fee_net_profit_pct.toFixed(1)}% | PF ${res.walk_forward.avg_post_fee_pf.toFixed(2)}`,
        res.walk_forward.post_fee_net_profit_pct >= 0 ? "ok" : "warn"
      );
    } catch (err) {
      set({ brainBusy: false });
      get().showToast(`Walk-Forward hatası: ${(err as Error).message}`, "err");
    }
  },
  restoreBrainJson: async (payload) => {
    set({ brainBusy: true });
    try {
      const res = await api.post<{ restored_version: number; state: BrainStateResponse }>("/api/brain/restore", payload);
      set({ brainState: res.state, brainBusy: false });
      get().showToast(`Kalıcı Beyin yedeği geri yüklendi (v${res.restored_version})`, "ok");
    } catch (err) {
      set({ brainBusy: false });
      get().showToast(`Yedek geri yükleme hatası: ${(err as Error).message}`, "err");
    }
  },
  setVeteranLocale: (veteranLocale) => void get().setLocale(veteranLocale),
  setSelectedLeverage: (selectedLeverage) => set({ selectedLeverage }),
  setSelectedLot: (symbol, lot) =>
    set((s) => ({
      selectedLotBySymbol: {
        ...s.selectedLotBySymbol,
        [symbol]: normalizeLot(symbol, lot, true),
      },
    })),
  getSelectedLot: (symbol) => {
    const saved = get().selectedLotBySymbol[symbol];
    if (saved && saved > 0) return saved;
    return getLotSpec(symbol).minLot;
  },
  setSelectedUsd: (symbol, usd) =>
    set((s) => ({
      selectedUsdBySymbol: {
        ...s.selectedUsdBySymbol,
        [symbol]: Math.max(1, Math.min(1_000_000, Number((Number.isFinite(usd) ? usd : DEFAULT_TRADE_USD).toFixed(2)))),
      },
    })),
  getSelectedUsd: (symbol) => {
    const saved = get().selectedUsdBySymbol[symbol];
    if (saved && saved >= 1) return saved;
    return defaultBudgetUsd();
  },
  setReceiptDrawerOpen: (receiptDrawerOpen) => set({ receiptDrawerOpen }),

  runVeteranAudit: async (symbol, style) => {
    set({ veteranBusy: true });
    try {
      const params = new URLSearchParams();
      if (symbol) params.set("symbol", symbol);
      if (style) params.set("style", style);
      const qs = params.toString() ? `?${params.toString()}` : "";
      const veteranState = await api.post<VeteranStateResponse>(`/api/veteran/audit${qs}`);
      set({ veteranState, veteranBusy: false });
      await get().fetchStyleSignals(get().activeSignalStyle, false);
      const latest = veteranState.latest_receipt;
      get().showToast(
        latest ? latest.headline_tr : `Veteran denetimi tamamlandı (v${veteranState.version})`,
        "ok"
      );
    } catch (err) {
      set({ veteranBusy: false });
      get().showToast(`Veteran denetim hatası: ${(err as Error).message}`, "err");
    }
  },

  runBlindScalpReplay: async () => {
    set({ veteranBusy: true });
    try {
      const res = await api.post<{
        replay: { fixes_deployed: number; profit_uplift_pct: number; pairs_replayed: number };
        state: VeteranStateResponse;
      }>("/api/veteran/blind-scalp-replay");
      set({ veteranState: res.state, veteranBusy: false });
      await get().fetchStyleSignals(get().activeSignalStyle, false);
      get().showToast(
        `3 Günlük Kör Scalp Tekrarı: ${res.replay.pairs_replayed} parite tarandı, ${res.replay.fixes_deployed} düzeltme canlıya alındı (+%${res.replay.profit_uplift_pct.toFixed(2)})`,
        "ok"
      );
    } catch (err) {
      set({ veteranBusy: false });
      get().showToast(`Tekrar testi hatası: ${(err as Error).message}`, "err");
    }
  },

  rollbackVeteranSnapshot: async (snapshotId) => {
    set({ veteranBusy: true });
    try {
      const veteranState = await api.post<VeteranStateResponse>(`/api/veteran/rollback/${snapshotId}`);
      set({ veteranState, veteranBusy: false });
      await get().fetchStyleSignals(get().activeSignalStyle, false);
      get().showToast("Veteran ayarı önceki anlık görüntüye başarıyla geri alındı", "warn");
    } catch (err) {
      set({ veteranBusy: false });
      get().showToast((err as Error).message, "err");
    }
  },

  resetVeteranProfiles: async () => {
    set({ veteranBusy: true });
    try {
      const veteranState = await api.post<VeteranStateResponse>("/api/veteran/reset");
      set({ veteranState, veteranBusy: false });
      await get().fetchStyleSignals(get().activeSignalStyle, false);
      get().showToast("Tüm Veteran profilleri varsayılan v1'e sıfırlandı", "warn");
    } catch (err) {
      set({ veteranBusy: false });
      get().showToast((err as Error).message, "err");
    }
  },
}));

if (typeof window !== "undefined") {
  window.addEventListener("qe:api-recovered", () => {
    const s = useTerminalStore.getState();
    const clearToast = s.toast?.tone === "err" ? null : s.toast;
    if (s.analysisError || s.toast?.tone === "err") {
      useTerminalStore.setState({ analysisError: null, toast: clearToast });
    }
    if (s.instruments.length === 0) {
      void s.bootstrap();
    } else if (!s.analysis && !s.loadingAnalysis) {
      void s.fetchAnalysis(s.selectedSymbol, s.timeframe, s.activeAnalysisStyle);
    }
  });
}

// A new default budget re-fills every order ticket: per-symbol amounts typed earlier are dropped.
if (typeof window !== "undefined") {
  window.addEventListener(BUDGET_EVENT, () => useTerminalStore.setState({ selectedUsdBySymbol: {} }));
}
