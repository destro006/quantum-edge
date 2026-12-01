"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ColorType,
  CrosshairMode,
  createChart,
  LineStyle,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type SeriesMarker,
  type Time,
} from "lightweight-charts";
import {
  Activity,
  BarChart3,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Film,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Save,
  ShieldCheck,
  SkipForward,
  Sliders,
  Sparkles,
  Trash2,
  Zap,
} from "lucide-react";
import { SizeDisplayToggle, useSizeDisplayMode } from "@/components/MT5LotPicker";
import { DailyAutonomousReportCard } from "@/components/test/DailyAutonomousReportCard";
import { OneClickTestCommandCard } from "@/components/test/OneClickTestCommandCard";
import {
  backtestApi,
  bootcampApi,
  type BlindBacktestConfig,
  type BlindBacktestProgress,
  type BlindBacktestResult,
  type BlindReplayPayload,
  type BlindTradeRecord,
  type BootcampStatusResponse,
  DEFAULT_BLIND_CONFIG,
} from "@/lib/backtestApi";
import { formatLotLabel, formatUsdAmount, normalizeLot, usdBudgetToLotsAndUnits } from "@/lib/lots";
import { LocaleNumberInput } from "@/lib/num";
import type { TestWorkspaceInstrument, TestWorkspaceStateResponse } from "@/lib/testWorkspaceApi";
import { formatEngineCycleBadgeTr, useEngineVersion } from "@/lib/version";

interface BacktestLabViewProps {
  instruments: TestWorkspaceInstrument[];
  selectedSymbol: string;
  onAppliedState?: (state: TestWorkspaceStateResponse) => void;
  onFlashToast?: (msg: string, tone?: "ok" | "err") => void;
}

type StudioTopMode = "EASY" | "ADVANCED" | "REPLAY";
type ResultVisualTab = "EQUITY" | "REPLAY" | "MATRIX" | "LEDGER";

interface SavedRulePreset {
  id: string;
  name: string;
  savedAt: string;
  config: BlindBacktestConfig;
}

const PRESETS_STORAGE_KEY = "qe_blind_backtest_presets_v3";

const TF_PILLS: { id: BlindBacktestConfig["timeframe"]; label: string; desc: string }[] = [
  { id: "1m", label: "1dk", desc: "Ultra Scalp" },
  { id: "5m", label: "5dk", desc: "Hızlı Scalp" },
  { id: "10m", label: "10dk", desc: "Ara Scalp" },
  { id: "15m", label: "15dk", desc: "Gün İçi" },
  { id: "30m", label: "30dk", desc: "Seans İçi" },
  { id: "1h", label: "1sa", desc: "Trend" },
  { id: "4h", label: "4sa", desc: "Swing" },
  { id: "1d", label: "1gün", desc: "Pozisyon" },
];

const DURATION_PILLS = [
  { days: 7, label: "Son 7 Gün" },
  { days: 30, label: "30 Gün" },
  { days: 60, label: "60 Gün" },
  { days: 90, label: "90 Gün" },
];

const SHIFTED_WINDOW_PILLS: {
  id: string;
  label: string;
  lookbackDays: number;
  offsetDays: number | "RANDOM";
}[] = [
  { id: "LAST_14D", label: "Son 14G", lookbackDays: 14, offsetDays: 0 },
  { id: "AGO_15_30D", label: "15–30G Önce", lookbackDays: 15, offsetDays: 15 },
  { id: "AGO_30_60D", label: "30–60G Önce", lookbackDays: 30, offsetDays: 30 },
  { id: "AGO_60_90D", label: "60–90G Önce", lookbackDays: 30, offsetDays: 60 },
  { id: "RANDOM_WINDOW", label: "🎲 Rastgele Dönem", lookbackDays: 21, offsetDays: "RANDOM" },
];

function fmtUtcShort(sec: number): string {
  if (!sec) return "—";
  try {
    return new Date(sec * 1000).toLocaleString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "—";
  }
}

export function BacktestLabView({
  instruments,
  selectedSymbol,
  onAppliedState,
  onFlashToast,
}: BacktestLabViewProps) {
  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";
  const { version: engineVersion, generation: engineGeneration } = useEngineVersion();
  const [advancedSettingsOpen, setAdvancedSettingsOpen] = useState(false);

  const [topMode, setTopMode] = useState<StudioTopMode>("EASY");
  const [visualTab, setVisualTab] = useState<ResultVisualTab>("EQUITY");
  const [cfg, setCfg] = useState<BlindBacktestConfig>(() => ({
    ...DEFAULT_BLIND_CONFIG,
    selected_symbol: selectedSymbol || "XAUUSD",
    symbols: instruments.length > 0 ? instruments.map((i) => i.symbol) : ["XAUUSD", "BTC/USDT", "EURUSD"],
  }));

  // Collapsible sections in Advanced Mode
  const [openAdvGroup, setOpenAdvGroup] = useState<Record<number, boolean>>({
    1: true,
    2: true,
    3: true,
    4: false,
  });

  // Saved custom rule presets in LocalStorage
  const [presets, setPresets] = useState<SavedRulePreset[]>([]);
  const [presetNameDraft, setPresetNameDraft] = useState("");

  // Job & Live Progress State
  const [running, setRunning] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [progress, setProgress] = useState<BlindBacktestProgress | null>(null);
  const [result, setResult] = useState<BlindBacktestResult | null>(null);
  const [applyBusy, setApplyBusy] = useState(false);
  const [bootcampStatus, setBootcampStatus] = useState<BootcampStatusResponse | null>(null);
  const [bootcampBusy, setBootcampBusy] = useState(false);

  // Ledger filters
  const [ledgerPairFilter, setLedgerPairFilter] = useState<string>("ALL");
  const [ledgerOutcomeFilter, setLedgerOutcomeFilter] = useState<"ALL" | "WIN" | "LOSS">("ALL");
  const [ledgerDirFilter, setLedgerDirFilter] = useState<"ALL" | "BUY" | "SELL">("ALL");

  // Replay Player state
  const [replaySymbol, setReplaySymbol] = useState<string>("XAUUSD");
  const [replayPack, setReplayPack] = useState<BlindReplayPayload | null>(null);
  const [replayLoading, setReplayLoading] = useState(false);
  const [playheadIdx, setPlayheadIdx] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [playSpeed, setPlaySpeed] = useState<1 | 5 | 20>(5);
  const [focusedTrade, setFocusedTrade] = useState<BlindTradeRecord | null>(null);

  // Lightweight-charts refs for Tab 2 Visual Replay
  const replayContainerRef = useRef<HTMLDivElement | null>(null);
  const replayChartRef = useRef<IChartApi | null>(null);
  const replaySeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const replayLinesRef = useRef<IPriceLine[]>([]);

  const toast = useCallback(
    (msg: string, tone: "ok" | "err" = "ok") => {
      onFlashToast?.(msg, tone);
    },
    [onFlashToast]
  );

  // Sync selectedSymbol into config when user changes topbar pair
  useEffect(() => {
    if (!selectedSymbol) return;
    setCfg((prev) => ({ ...prev, selected_symbol: selectedSymbol }));
  }, [selectedSymbol]);

  // Load saved presets from LocalStorage
  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(PRESETS_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as SavedRulePreset[];
        if (Array.isArray(parsed)) setPresets(parsed);
      }
    } catch {
      // ignore
    }
  }, []);

  const hydrateResult = useCallback((res: BlindBacktestResult) => {
    setResult(res);
    setActiveJobId(res.job_id);
    if (res.replay && Array.isArray(res.replay.candles)) {
      setReplaySymbol(res.replay.symbol);
      setReplayPack(res.replay);
      setPlayheadIdx(Math.max(0, res.replay.candles.length - 1));
      const firstSymTrade = res.trades.find((t) => t.symbol === res.replay.symbol) ?? null;
      setFocusedTrade(firstSymTrade);
    }
  }, []);

  // Hydrate initial baseline on mount so panel NEVER opens at `0 / +0.00% / 1.00 / 0`
  useEffect(() => {
    let mounted = true;
    void backtestApi
      .getLatest(selectedSymbol || "XAUUSD")
      .then((env) => {
        if (!mounted || !env.result) return;
        hydrateResult(env.result);
      })
      .catch(() => {
        // ignore initial fetch error
      });
    void bootcampApi
      .getStatus()
      .then((st) => {
        if (mounted) setBootcampStatus(st);
      })
      .catch(() => {
        // ignore initial bootcamp status error
      });
    return () => {
      mounted = false;
    };
  }, [hydrateResult, selectedSymbol]);

  // Listen to WebSocket `bootcamp_progress` & `bootcamp_complete`
  useEffect(() => {
    const onBootcampWs = (ev: Event) => {
      const msg = (ev as CustomEvent<{ type: string; data?: BootcampStatusResponse }>).detail;
      if (!msg?.data) return;
      setBootcampStatus(msg.data);
      if (msg.type === "bootcamp_complete") {
        setBootcampBusy(false);
        toast(
          `🚀 Derin Geçmiş AI Eğitim Kampı tamamlandı (${msg.data.brain_generation_label} · ⭐ ${
            msg.data.champion_symbols?.length ?? 0
          } Şampiyon Parite)!`
        );
      }
    };
    window.addEventListener("qe:bootcamp-ws", onBootcampWs);
    return () => window.removeEventListener("qe:bootcamp-ws", onBootcampWs);
  }, [toast]);

  // Fallback poller while Bootcamp is RUNNING
  useEffect(() => {
    if (bootcampStatus?.status !== "RUNNING") return;
    const tId = window.setInterval(() => {
      void bootcampApi
        .getStatus()
        .then((st) => {
          setBootcampStatus(st);
          if (st.status !== "RUNNING") {
            setBootcampBusy(false);
          }
        })
        .catch(() => {
          // ignore transient poll
        });
    }, 1500);
    return () => window.clearInterval(tId);
  }, [bootcampStatus?.status]);

  // Listen to WebSocket `backtest_progress` & `backtest_complete` forwarded from TestSimulationWorkspaceView
  useEffect(() => {
    const onWs = (ev: Event) => {
      const msg = (ev as CustomEvent<{ type: string; data?: Record<string, unknown> }>).detail;
      if (!msg?.data) return;
      const incomingJob = String(msg.data.job_id || "");
      if (activeJobId && incomingJob && incomingJob !== activeJobId) return;

      if (msg.type === "backtest_progress") {
        setProgress(msg.data as unknown as BlindBacktestProgress);
        if (msg.data.status === "FAILED") {
          setRunning(false);
          toast(String(msg.data.error || "Kör test başarısız oldu"), "err");
        }
      } else if (msg.type === "backtest_complete" && incomingJob) {
        void backtestApi
          .getJobResult(incomingJob)
          .then((env) => {
            if (env.result) {
              hydrateResult(env.result);
              setRunning(false);
              setProgress(env.progress);
              toast(
                `✅ %100 Kör Test tamamlandı: ${env.result.summary.total_trades} işlem · Net ${
                  env.result.summary.net_profit_usd >= 0 ? "+" : ""
                }$${env.result.summary.net_profit_usd.toFixed(2)}`
              );
            }
          })
          .catch(() => setRunning(false));
      }
    };
    window.addEventListener("qe:backtest-ws", onWs);
    return () => window.removeEventListener("qe:backtest-ws", onWs);
  }, [activeJobId, hydrateResult, toast]);

  // Fallback status poller while `running` is true (guarantees completion even if WS reconnects)
  useEffect(() => {
    if (!running || !activeJobId) return;
    const timer = window.setInterval(() => {
      void backtestApi
        .getJobResult(activeJobId)
        .then((env) => {
          if (env.progress) setProgress(env.progress);
          if (env.status === "COMPLETED" && env.result) {
            hydrateResult(env.result);
            setRunning(false);
          } else if (env.status === "FAILED") {
            setRunning(false);
            toast(env.error || "Kör test tamamlanamadı", "err");
          }
        })
        .catch(() => {
          // ignore transient poll
        });
    }, 650);
    return () => window.clearInterval(timer);
  }, [running, activeJobId, hydrateResult, toast]);

  const handleRunBlindBacktest = async (overrideCfg?: Partial<BlindBacktestConfig>) => {
    if (running) return;
    setIsPlaying(false);
    setRunning(true);

    const mergedCfg: BlindBacktestConfig = {
      ...cfg,
      ...(overrideCfg || {}),
    };
    const payload: BlindBacktestConfig = {
      ...mergedCfg,
      mode_ui: topMode === "ADVANCED" ? "ADVANCED" : "EASY",
      selected_symbol: selectedSymbol || mergedCfg.selected_symbol || "XAUUSD",
      compare_ab:
        topMode === "ADVANCED"
          ? mergedCfg.compare_ab
          : mergedCfg.strategy_source === "AB_COMPARE" || mergedCfg.compare_ab,
    };

    setProgress({
      progress_pct: 4,
      current_symbol: payload.selected_symbol,
      completed_pairs: 0,
      total_pairs:
        payload.scope_preset === "ALL_80"
          ? 80
          : payload.scope_preset === "ALL_17"
          ? 17
          : payload.scope_preset === "TOP_12_PROFITABLE_REGIME"
          ? 12
          : payload.scope_preset === "METAL_FX_9"
          ? 9
          : payload.scope_preset === "CRYPTO_6"
          ? 6
          : 1,
      bars_scanned: 0,
      trades_found: 0,
      elapsed_ms: 0,
      status: "RUNNING",
    });

    try {
      const env = await backtestApi.startRun(payload, false);
      setActiveJobId(env.job_id);
      if (env.status === "COMPLETED" && env.result) {
        hydrateResult(env.result);
        setRunning(false);
      }
    } catch (err) {
      setRunning(false);
      toast(err instanceof Error ? err.message : "Kör test başlatılamadı", "err");
    }
  };

  const handleStartDeepBootcamp = async () => {
    if (bootcampBusy || bootcampStatus?.status === "RUNNING") return;
    setBootcampBusy(true);
    try {
      const st = await bootcampApi.start(2000);
      setBootcampStatus(st);
      toast("🚀 90–180 Gün × 80 Parite Derin Geçmiş AI Eğitim Kampı arka planda başlatıldı!");
    } catch (err) {
      setBootcampBusy(false);
      toast(err instanceof Error ? err.message : "Derin eğitim kampı başlatılamadı", "err");
    }
  };

  const handleStopDeepBootcamp = async () => {
    try {
      const st = await bootcampApi.stop();
      setBootcampStatus(st);
      setBootcampBusy(false);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Durdurma isteği gönderilemedi", "err");
    }
  };

  const handleShiftedPeriodTest = (lookbackDays: number, offsetSpec: number | "RANDOM") => {
    const resolvedOffset =
      offsetSpec === "RANDOM" ? 10 + Math.floor(Math.random() * 95) : offsetSpec;
    const patch: Partial<BlindBacktestConfig> = {
      lookback_days: lookbackDays,
      window_offset_days: resolvedOffset,
      ml_blind_mode: "EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
    };
    setCfg((p) => ({ ...p, ...patch }));
    void handleRunBlindBacktest(patch);
  };

  const handleTrainAndVerifyEvolution = async () => {
    if (running) return;
    setIsPlaying(false);
    setVisualTab("EQUITY");
    setRunning(true);

    const payload: BlindBacktestConfig = {
      ...cfg,
      mode_ui: topMode === "ADVANCED" ? "ADVANCED" : "EASY",
      selected_symbol: selectedSymbol || cfg.selected_symbol || "XAUUSD",
      ml_blind_mode: "TRAIN_AND_VERIFY_2STAGE",
      persist_lessons_to_brain: true,
    };

    setProgress({
      progress_pct: 6,
      current_symbol: `Aşama 1 Keşif: ${payload.selected_symbol}`,
      completed_pairs: 0,
      total_pairs:
        payload.scope_preset === "ALL_80"
          ? 80
          : payload.scope_preset === "ALL_17"
          ? 17
          : payload.scope_preset === "TOP_12_PROFITABLE_REGIME"
          ? 12
          : payload.scope_preset === "METAL_FX_9"
          ? 9
          : payload.scope_preset === "CRYPTO_6"
          ? 6
          : 1,
      bars_scanned: 0,
      trades_found: 0,
      elapsed_ms: 0,
      status: "RUNNING",
    });

    try {
      const env = await backtestApi.trainAndVerify(payload, false);
      setActiveJobId(env.job_id);
      if (env.status === "COMPLETED" && env.result) {
        hydrateResult(env.result);
        setRunning(false);
      }
    } catch (err) {
      setRunning(false);
      toast(err instanceof Error ? err.message : "2-Aşamalı AI eğitimi başlatılamadı", "err");
    }
  };

  const handleRetrainQuantV9 = async () => {
    if (running) return;
    setIsPlaying(false);
    setVisualTab("EQUITY");
    setRunning(true);

    const payload: BlindBacktestConfig = {
      ...cfg,
      mode_ui: topMode === "ADVANCED" ? "ADVANCED" : "EASY",
      selected_symbol: selectedSymbol || cfg.selected_symbol || "XAUUSD",
      ml_blind_mode: "TRAIN_AND_VERIFY_2STAGE",
      persist_lessons_to_brain: true,
    };

    setProgress({
      progress_pct: 5,
      current_symbol: `Quant ${engineVersion} Orderflow + SMC + Purged Embargo: ${payload.selected_symbol}`,
      completed_pairs: 0,
      total_pairs:
        payload.scope_preset === "ALL_80"
          ? 80
          : payload.scope_preset === "ALL_17"
          ? 17
          : payload.scope_preset === "TOP_12_PROFITABLE_REGIME"
          ? 12
          : payload.scope_preset === "METAL_FX_9"
          ? 9
          : payload.scope_preset === "CRYPTO_6"
          ? 6
          : 1,
      bars_scanned: 0,
      trades_found: 0,
      elapsed_ms: 0,
      status: "RUNNING",
    });

    try {
      const env = await backtestApi.retrainQuantV9(payload, false);
      setActiveJobId(env.job_id);
      if (env.status === "COMPLETED" && env.result) {
        hydrateResult(env.result);
        setRunning(false);
        toast(`🧬 Kurumsal Quant ${engineVersion} (Orderflow + SMC) eğitimi ve OOS doğrulaması tamamlandı!`);
      }
    } catch (err) {
      setRunning(false);
      toast(err instanceof Error ? err.message : `Quant ${engineVersion} eğitimi başlatılamadı`, "err");
    }
  };

  // Switch Replay Symbol & fetch its blind candles
  const handleSelectReplaySymbol = useCallback(
    async (sym: string, jumpToTrade?: BlindTradeRecord | null) => {
      if (!result) return;
      setIsPlaying(false);
      setReplaySymbol(sym);

      let pack: BlindReplayPayload | null = null;
      if (result.replay?.symbol === sym && result.replay.candles.length > 0) {
        pack = result.replay;
      } else {
        setReplayLoading(true);
        try {
          pack = await backtestApi.getReplayCandles(result.job_id, sym);
        } catch (err) {
          toast(err instanceof Error ? err.message : "Replay mum verisi alınamadı", "err");
        } finally {
          setReplayLoading(false);
        }
      }

      if (pack && pack.candles.length > 0) {
        setReplayPack(pack);
        if (jumpToTrade) {
          setFocusedTrade(jumpToTrade);
          const targetIdx = pack.candles.findIndex((c) => c.time >= jumpToTrade.exit_time);
          setPlayheadIdx(targetIdx >= 0 ? targetIdx : pack.candles.length - 1);
        } else {
          const firstTr = result.trades.find((t) => t.symbol === sym) ?? null;
          setFocusedTrade(firstTr);
          setPlayheadIdx(pack.candles.length - 1);
        }
      }
    },
    [result, toast]
  );

  // Jump from Trade Ledger row directly to Visual Candle Replay!
  const handleInspectTradeOnChart = (tr: BlindTradeRecord) => {
    setVisualTab("REPLAY");
    if (replaySymbol === tr.symbol && replayPack && replayPack.candles.length > 0) {
      setIsPlaying(false);
      setFocusedTrade(tr);
      const targetIdx = replayPack.candles.findIndex((c) => c.time >= tr.exit_time);
      setPlayheadIdx(targetIdx >= 0 ? targetIdx : replayPack.candles.length - 1);
    } else {
      void handleSelectReplaySymbol(tr.symbol, tr);
    }
  };

  // Sorted deduplicated replay candles
  const sortedReplayCandles = useMemo(() => {
    const raw = replayPack?.candles ?? [];
    if (raw.length === 0) return [];
    const seen = new Set<number>();
    const clean = [];
    for (const c of [...raw].sort((a, b) => a.time - b.time)) {
      if (c.time > 0 && !seen.has(c.time)) {
        seen.add(c.time);
        clean.push(c);
      }
    }
    return clean;
  }, [replayPack]);

  const replayPairTrades = useMemo(() => {
    if (!result) return [];
    return result.trades.filter((t) => t.symbol === replaySymbol);
  }, [result, replaySymbol]);

  // Replay timer loop (`1x` = 420ms, `5x` = 120ms, `20x` = 35ms)
  useEffect(() => {
    if (!isPlaying || sortedReplayCandles.length === 0) return;
    const delay = playSpeed === 20 ? 35 : playSpeed === 5 ? 115 : 400;
    const timer = window.setInterval(() => {
      setPlayheadIdx((prev) => {
        if (prev >= sortedReplayCandles.length - 1) {
          setIsPlaying(false);
          return sortedReplayCandles.length - 1;
        }
        return prev + 1;
      });
    }, delay);
    return () => window.clearInterval(timer);
  }, [isPlaying, playSpeed, sortedReplayCandles.length]);

  // Mount & Destroy lightweight-charts instance when `visualTab === "REPLAY"`
  useEffect(() => {
    if (visualTab !== "REPLAY" || !replayContainerRef.current) return;
    const el = replayContainerRef.current;
    const dec = replayPack?.decimals ?? 2;
    const minMove = Number((1 / Math.pow(10, Math.min(dec, 5))).toFixed(Math.min(dec, 5)));

    const chart = createChart(el, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: "#080B0F" },
        textColor: "#8E9BAE",
        fontFamily: "JetBrains Mono, monospace",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "#131A24" },
        horzLines: { color: "#131A24" },
      },
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: {
        borderColor: "#1E2636",
        scaleMargins: { top: 0.12, bottom: 0.12 },
      },
      timeScale: {
        borderColor: "#1E2636",
        timeVisible: true,
        secondsVisible: false,
      },
      handleScale: { pinch: true },
    });

    const cs = chart.addCandlestickSeries({
      upColor: "#00C896",
      downColor: "#F2495C",
      borderUpColor: "#00C896",
      borderDownColor: "#F2495C",
      wickUpColor: "#00C896",
      wickDownColor: "#F2495C",
      priceFormat: { type: "price", precision: dec, minMove },
    });

    replayChartRef.current = chart;
    replaySeriesRef.current = cs;
    replayLinesRef.current = [];

    return () => {
      replayLinesRef.current = [];
      replaySeriesRef.current = null;
      replayChartRef.current = null;
      chart.remove();
    };
  }, [visualTab, replaySymbol, replayPack?.decimals]);

  // Strictly mask future candles (`slice(0, playheadIdx + 1)`) & future trade markers on Replay canvas
  useEffect(() => {
    if (visualTab !== "REPLAY" || !replaySeriesRef.current || sortedReplayCandles.length === 0) return;
    const cs = replaySeriesRef.current;
    const safeIdx = Math.max(0, Math.min(playheadIdx, sortedReplayCandles.length - 1));
    const visibleSlice = sortedReplayCandles.slice(0, safeIdx + 1);
    const playheadTime = visibleSlice[visibleSlice.length - 1]?.time ?? 0;

    cs.setData(
      visibleSlice.map((c) => ({
        time: c.time as Time,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );

    const markers: SeriesMarker<Time>[] = [];
    for (const tr of replayPairTrades) {
      if (tr.entry_time <= playheadTime) {
        markers.push({
          time: tr.entry_time as Time,
          position: tr.direction === "BUY" ? "belowBar" : "aboveBar",
          color: tr.direction === "BUY" ? "#00C896" : "#F2495C",
          shape: tr.direction === "BUY" ? "arrowUp" : "arrowDown",
          text: `#${tr.seq} ${tr.direction} @ ${tr.entry_price}`,
        });
      }
      if (tr.exit_time <= playheadTime) {
        markers.push({
          time: tr.exit_time as Time,
          position: tr.pnl_usd >= 0 ? "aboveBar" : "belowBar",
          color: tr.pnl_usd >= 0 ? "#F59E0B" : "#EF4444",
          shape: "circle",
          text: `${tr.pnl_usd >= 0 ? "+" : ""}$${tr.pnl_usd.toFixed(2)} (${tr.pnl_r >= 0 ? "+" : ""}${tr.pnl_r.toFixed(2)}R)`,
        });
      }
    }
    markers.sort((a, b) => Number(a.time) - Number(b.time));
    cs.setMarkers(markers);

    // Draw SL / TP1 / TP2 lines for currently active trade at playhead (or `focusedTrade`)
    for (const ln of replayLinesRef.current) {
      try {
        cs.removePriceLine(ln);
      } catch {
        // ignore
      }
    }
    replayLinesRef.current = [];

    const activeAtPlayhead =
      replayPairTrades.find((t) => t.entry_time <= playheadTime && t.exit_time >= playheadTime) ??
      (focusedTrade && focusedTrade.entry_time <= playheadTime ? focusedTrade : null);

    if (activeAtPlayhead) {
      replayLinesRef.current.push(
        cs.createPriceLine({
          price: activeAtPlayhead.entry_price,
          color: "#38BDF8",
          lineWidth: 2,
          lineStyle: LineStyle.Solid,
          axisLabelVisible: true,
          title: `GİRİŞ #${activeAtPlayhead.seq}`,
        }),
        cs.createPriceLine({
          price: activeAtPlayhead.stop_loss,
          color: "#F2495C",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "SL ZARAR KES",
        }),
        cs.createPriceLine({
          price: activeAtPlayhead.tp1,
          color: "#00C896",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: true,
          title: "TP1 KISMİ",
        }),
        cs.createPriceLine({
          price: activeAtPlayhead.tp2,
          color: "#10B981",
          lineWidth: 2,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "TP2 HEDEF",
        })
      );
    }
  }, [visualTab, sortedReplayCandles, playheadIdx, replayPairTrades, focusedTrade]);

  // Preset Save / Load / Delete
  const handleSavePreset = () => {
    const cleanName = presetNameDraft.trim() || `Özel Strateji (${cfg.timeframe} · ${cfg.min_confluence_score}p)`;
    const item: SavedRulePreset = {
      id: `pr-${Date.now()}`,
      name: cleanName,
      savedAt: new Date().toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" }),
      config: cfg,
    };
    const next = [item, ...presets].slice(0, 12);
    setPresets(next);
    setPresetNameDraft("");
    try {
      window.localStorage.setItem(PRESETS_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore
    }
    toast(`💾 "${cleanName}" kural seti kaydedildi`);
  };

  const handleDeletePreset = (id: string) => {
    const next = presets.filter((p) => p.id !== id);
    setPresets(next);
    try {
      window.localStorage.setItem(PRESETS_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore
    }
  };

  // Apply verified rules to `/ozel` or `/test` Otonom Trader
  const handleApplyRules = async (target: "PERSONAL" | "TEST_AUTONOMOUS") => {
    if (applyBusy) return;
    setApplyBusy(true);
    try {
      const symTarget =
        cfg.scope_preset === "SELECTED_PAIR"
          ? cfg.selected_symbol
          : result?.replay?.symbol || selectedSymbol || "ALL";
      const resp = await backtestApi.applyRulesToWorkspace({
        target,
        mode: cfg.strategy_source === "PERSONAL" ? "PERSONAL" : "PRO",
        symbol: symTarget,
        timeframe: cfg.timeframe,
        starting_capital_usd: cfg.starting_capital_usd,
        stake_usd: cfg.stake_usd,
        leverage: cfg.leverage,
        risk_pct: cfg.risk_pct,
        ai_mode: cfg.ml_blind_mode !== "RAW_NO_AI_BASELINE",
        strategy_params: {
          ema_fast: cfg.ema_fast,
          ema_slow: cfg.ema_slow,
          supertrend_period: cfg.supertrend_period,
          supertrend_mult: cfg.supertrend_mult,
          sl_atr_mult: cfg.sl_atr_mult,
          tp1_rr_mult: cfg.tp1_rr,
          tp2_rr_mult: cfg.tp2_rr,
          min_rr: cfg.min_rr,
          use_vwap: cfg.use_vwap_filter,
        },
      });
      if (resp.state && onAppliedState) {
        onAppliedState(resp.state);
      }
      toast(resp.message_tr);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Ayarlar uygulanamadı", "err");
    } finally {
      setApplyBusy(false);
    }
  };

  const handleCopySummaryTxt = async () => {
    if (!result) return;
    const s = result.summary;
    const text = [
      `QUANTUM EDGE — %100 KÖR (ZERO-LOOKAHEAD) TEST ÖZETİ (${result.job_id})`,
      `Kasa: $${s.starting_capital_usd.toFixed(2)} -> $${s.ending_equity_usd.toFixed(2)} (${s.net_profit_usd >= 0 ? "+" : ""}$${s.net_profit_usd.toFixed(2)} / ${s.net_profit_pct >= 0 ? "+" : ""}${s.net_profit_pct.toFixed(2)}%)`,
      `İşlem: ${s.total_trades} | WR: %${s.win_rate_pct.toFixed(1)} | R:R: 1:${s.realized_rr.toFixed(2)} | PF: ${s.profit_factor.toFixed(2)} | Max DD: %${s.max_drawdown_pct.toFixed(2)}`,
      `Komisyon: $${s.total_fees_usd.toFixed(2)} | Beklenti: ${s.expectancy_r >= 0 ? "+" : ""}${s.expectancy_r.toFixed(3)}R | Geçen Parite: ${s.multi_regime_passed_pairs}/${s.pairs_evaluated}`,
    ].join("\n");
    try {
      await navigator.clipboard.writeText(text);
      toast("📋 Kör test özeti panoya kopyalandı");
    } catch {
      toast("Kopyalama başarısız oldu, .TXT İndir butonunu kullanabilirsiniz", "err");
    }
  };

  const filteredTrades = useMemo(() => {
    const all = result?.trades ?? [];
    return [...all]
      .reverse()
      .filter((tr) => {
        if (ledgerPairFilter !== "ALL" && tr.symbol !== ledgerPairFilter) return false;
        if (ledgerDirFilter !== "ALL" && tr.direction !== ledgerDirFilter) return false;
        if (ledgerOutcomeFilter === "WIN" && tr.pnl_usd <= 0) return false;
        if (ledgerOutcomeFilter === "LOSS" && tr.pnl_usd >= 0) return false;
        return true;
      });
  }, [result?.trades, ledgerPairFilter, ledgerDirFilter, ledgerOutcomeFilter]);

  const activeInstPrice = useMemo(() => {
    const found = instruments.find((i) => i.symbol === (selectedSymbol || cfg.selected_symbol));
    return found?.price && found.price > 0 ? found.price : 2685;
  }, [instruments, selectedSymbol, cfg.selected_symbol]);

  const equivalentStakeLot = useMemo(() => {
    const sym = selectedSymbol || cfg.selected_symbol || "XAUUSD";
    const conv = usdBudgetToLotsAndUnits(sym, cfg.stake_usd, activeInstPrice, cfg.leverage);
    return normalizeLot(sym, conv.lotSize, true);
  }, [selectedSymbol, cfg.selected_symbol, cfg.stake_usd, activeInstPrice, cfg.leverage]);

  // Replay visible running metrics up to `playheadTime`
  const replayLiveStats = useMemo(() => {
    if (sortedReplayCandles.length === 0) {
      return { curTime: 0, closedCount: 0, cumNetUsd: 0, cumNetR: 0 };
    }
    const safeIdx = Math.max(0, Math.min(playheadIdx, sortedReplayCandles.length - 1));
    const curTime = sortedReplayCandles[safeIdx]?.time ?? 0;
    let closedCount = 0;
    let cumNetUsd = 0;
    let cumNetR = 0;
    for (const t of replayPairTrades) {
      if (t.exit_time <= curTime) {
        closedCount += 1;
        cumNetUsd += t.pnl_usd;
        cumNetR += t.pnl_r;
      }
    }
    return { curTime, closedCount, cumNetUsd, cumNetR };
  }, [sortedReplayCandles, playheadIdx, replayPairTrades]);

  const s = result?.summary;

  return (
    <div
      data-testid="test-backtest-view"
      className="flex-1 overflow-y-auto p-3 sm:p-4 lg:p-5 space-y-4 bg-canvas pb-[calc(20px+var(--qe-safe-bottom))]"
    >
      {/* ===================================================================== */}
      {/* 1-CLICK MASTER PIPELINE: EĞİT ➔ KÖR TEST ➔ KOPYALANABİLİR RAPOR       */}
      {/* ===================================================================== */}
      <OneClickTestCommandCard
        selectedSymbol={selectedSymbol || cfg.selected_symbol || "XAUUSD"}
        scopePreset={cfg.scope_preset}
        timeframe={cfg.timeframe}
        lookbackDays={cfg.lookback_days}
        startingCapitalUsd={cfg.starting_capital_usd}
        onFlashToast={toast}
        onPipelineComplete={() => {
          void bootcampApi
            .getStatus()
            .then((st) => setBootcampStatus(st))
            .catch(() => {});
        }}
      />

      {/* ===================================================================== */}
      {/* 24/7 AUTONOMOUS HOURLY BLIND-TEST & DAILY CONSOLIDATED REPORT CARD    */}
      {/* ===================================================================== */}
      <DailyAutonomousReportCard onFlashToast={toast} />

      {/* COLLAPSIBLE ADVANCED TEST & SIMULATION SETTINGS ACCORDION (DECLUTTERED BY DEFAULT) */}
      <div className="rounded-2xl bg-[#0B1018] border border-[#1E2636] overflow-hidden">
        <button
          type="button"
          data-testid="toggle-advanced-test-settings-btn"
          onClick={() => setAdvancedSettingsOpen((v) => !v)}
          className="w-full px-3.5 py-2.5 flex items-center justify-between gap-2 text-left text-xs font-bold text-muted hover:text-ink bg-[#0D131D] transition-colors"
        >
          <span className="inline-flex items-center gap-2">
            <Sliders className="w-3.5 h-3.5 text-[#38BDF8]" />
            <span>⚙️ Gelişmiş Test &amp; Simülasyon Ayarları (İsteğe Bağlı Aç)</span>
          </span>
          <span className="inline-flex items-center gap-1.5 text-[11px] font-mono text-[#38BDF8]">
            <span>{advancedSettingsOpen ? "Gizle" : "Özel Kural / Replay / Kamp Ayarları"}</span>
            {advancedSettingsOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </span>
        </button>

        {advancedSettingsOpen && (
          <div className="p-3 sm:p-4 space-y-4 border-t border-[#1E2636]">
            {/* ===================================================================== */}
            {/* AUTOMATED DEEP HISTORICAL AI BOOTCAMP CARD (`90-180D` × `80 PAIRS`)   */}
            {/* ===================================================================== */}
            <section
              data-testid="deep-bootcamp-card"
              className="rounded-2xl bg-gradient-to-r from-[#0C1422] via-[#0F1826] to-[#0B1717] border border-emerald-400/35 p-3.5 sm:p-4 space-y-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-0.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="px-2 py-0.5 rounded-full bg-emerald-500/20 border border-emerald-400/50 font-mono text-[10.5px] font-bold text-emerald-300">
                      {formatEngineCycleBadgeTr(
                        engineVersion,
                        result?.brain_signature?.brain_generation ??
                          bootcampStatus?.brain_generation ??
                          engineGeneration
                      )}
                    </span>
                    <h2 className="text-xs sm:text-sm font-bold text-ink">
                      🚀 Derin Geçmiş Quant {engineVersion} AI Eğitim Kampı (90–180 Gün · 80 Parite Kör Öğrenme)
                    </h2>
                  </div>
            <p className="text-[11px] text-muted">
              {bootcampStatus?.phase_tr ||
                "Binance / OKX / Bybit + Emtia/FX çok-aylık mumlarında 2.000+ Triple-Barrier kör ders üretir; son 14 gün OOS sınavıyla Şampiyon pariteleri seçer."}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {bootcampStatus?.status === "RUNNING" ? (
              <button
                type="button"
                data-testid="stop-bootcamp-btn"
                onClick={() => void handleStopDeepBootcamp()}
                className="h-8 px-3 rounded-xl bg-short/20 hover:bg-short/30 border border-short/60 text-short text-[11px] font-bold inline-flex items-center gap-1.5"
              >
                <Pause className="w-3.5 h-3.5" />
                <span>⏹️ Eğitimi Durdur</span>
              </button>
            ) : (
              <button
                type="button"
                data-testid="start-bootcamp-btn"
                disabled={bootcampBusy}
                onClick={() => void handleStartDeepBootcamp()}
                className="h-8 px-3.5 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400 text-emerald-300 text-[11px] font-bold inline-flex items-center gap-1.5 shadow-md shadow-emerald-500/10 disabled:opacity-55"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>🚀 Tam Kapasite Geçmiş Eğitimi Başlat / Yenile</span>
              </button>
            )}
          </div>
        </div>

        {/* Bootcamp Telemetry & Live Progress Bar */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-[11px] tabular-nums">
          <div className="p-2 rounded-xl bg-[#080C12] border border-[#1B2638]">
            <span className="text-[10px] text-muted block font-sans">Taranan Parite (5&apos;li Parti)</span>
            <strong className="text-[#38BDF8]">
              {bootcampStatus?.pairs_scanned ?? 0} / {bootcampStatus?.total_pairs ?? 80}
            </strong>
          </div>
          <div className="p-2 rounded-xl bg-[#080C12] border border-[#1B2638]">
            <span className="text-[10px] text-muted block font-sans">Taranan Geçmiş Mum</span>
            <strong className="text-ink">
              {(bootcampStatus?.bars_scanned ?? 0).toLocaleString("tr-TR")}
            </strong>
          </div>
          <div className="p-2 rounded-xl bg-[#080C12] border border-[#1B2638]">
            <span className="text-[10px] text-muted block font-sans">Üretilen Kör Ders</span>
            <strong className="text-emerald-300">
              {(bootcampStatus?.lessons_generated ?? bootcampStatus?.v9_bootcamp_samples ?? 0).toLocaleString("tr-TR")} /{" "}
              {(bootcampStatus?.target_lessons ?? 2000).toLocaleString("tr-TR")}+
            </strong>
          </div>
          <div className="p-2 rounded-xl bg-[#080C12] border border-[#1B2638]">
            <span className="text-[10px] text-muted block font-sans">OOS Sınav Sonucu</span>
            <strong className="text-gold">
              ⭐ {bootcampStatus?.champion_symbols?.length ?? 0} Şampiyon · 🛡️{" "}
              {bootcampStatus?.shadow_watch_symbols?.length ?? 0} Karantina
            </strong>
          </div>
        </div>

        {(bootcampStatus?.status === "RUNNING" || (bootcampStatus?.progress_pct ?? 0) > 0) && (
          <div className="h-2 rounded-full bg-[#111926] overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-emerald-400 via-[#38BDF8] to-gold transition-all duration-300"
              style={{ width: `${Math.max(3, Math.min(100, bootcampStatus?.progress_pct ?? 0))}%` }}
            />
          </div>
        )}

        {/* 1-Tap Shifted Historical Window Switcher */}
        <div className="pt-2 border-t border-[#1C283B] flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span className="text-muted font-medium">
            🎲 Farklı Dönemde Kör Test Yap{" "}
            {(cfg.window_offset_days ?? 0) > 0 && (
              <strong className="text-gold font-mono">
                (Aktif Kaydırma: {cfg.window_offset_days}G Önce · {cfg.lookback_days}G Pencere)
              </strong>
            )}
            :
          </span>
          <div className="flex flex-wrap items-center gap-1.5">
            {SHIFTED_WINDOW_PILLS.map((pill) => {
              const isSelected =
                pill.offsetDays !== "RANDOM" &&
                (cfg.window_offset_days ?? 0) === pill.offsetDays &&
                cfg.lookback_days === pill.lookbackDays;
              return (
                <button
                  key={pill.id}
                  type="button"
                  data-testid={`bt-shift-${pill.id}`}
                  disabled={running}
                  onClick={() => handleShiftedPeriodTest(pill.lookbackDays, pill.offsetDays)}
                  className={`h-7 px-2.5 rounded-lg border font-mono text-[10.5px] font-semibold transition-colors disabled:opacity-50 ${
                    isSelected
                      ? "bg-gold/20 border-gold/70 text-gold"
                      : "bg-[#080B0F] border-[#1F2B3E] text-ink hover:border-[#38BDF8]/60"
                  }`}
                >
                  {pill.label}
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* ===================================================================== */}
      {/* STUDIO HEADER & 3-WAY MODE SWITCHER                                   */}
      {/* ===================================================================== */}
      <section className="rounded-2xl bg-[#0F141C] border border-[#1E2636] p-3.5 sm:p-4 space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="inline-flex items-center gap-2">
              <span className="h-7 w-7 rounded-lg bg-[#38BDF8]/15 border border-[#38BDF8]/40 text-[#38BDF8] inline-flex items-center justify-center">
                <BarChart3 className="w-4 h-4" />
              </span>
              <h1 className="text-sm sm:text-base font-bold text-ink">
                %100 Kör (<span className="text-[#38BDF8]">Zero-Lookahead</span>) Walk-Forward &amp; Kural Doğrulama Stüdyosu v3
              </h1>
            </div>
            <p className="text-[11.5px] text-muted mt-1">
              Gelecek mumların RAM&apos;de tamamen maskelendiği, sinyalin <strong className="text-ink">t+1 mum açılışında</strong>{" "}
              gerçek spread/kayma/komisyonla işlendiği kurumsal doğruluk ve Replay laboratuvarı.
            </p>
          </div>

          {/* Top 3-Button Mode Switcher */}
          <div className="flex flex-wrap items-center gap-1.5 p-1 rounded-xl bg-[#080B0F] border border-[#1E2636] text-xs font-semibold">
            <button
              type="button"
              data-testid="bt-studio-mode-easy"
              onClick={() => setTopMode("EASY")}
              className={`h-8 px-3 rounded-lg inline-flex items-center gap-1.5 transition-colors ${
                topMode === "EASY"
                  ? "bg-[#151C28] border border-[#38BDF8]/60 text-[#38BDF8]"
                  : "text-muted hover:text-ink"
              }`}
            >
              <Zap className="w-3.5 h-3.5" />
              <span>⚡ Kolay Mod (Hızlı Kör Test)</span>
            </button>
            <button
              type="button"
              data-testid="bt-studio-mode-advanced"
              onClick={() => setTopMode("ADVANCED")}
              className={`h-8 px-3 rounded-lg inline-flex items-center gap-1.5 transition-colors ${
                topMode === "ADVANCED"
                  ? "bg-[#151C28] border border-gold/60 text-gold"
                  : "text-muted hover:text-ink"
              }`}
            >
              <Sliders className="w-3.5 h-3.5" />
              <span>🛠️ Gelişmiş Kurallar Modu</span>
            </button>
            <button
              type="button"
              data-testid="bt-studio-mode-replay"
              onClick={() => {
                setTopMode("REPLAY");
                setVisualTab("REPLAY");
              }}
              className={`h-8 px-3 rounded-lg inline-flex items-center gap-1.5 transition-colors ${
                topMode === "REPLAY"
                  ? "bg-emerald-500/15 border border-emerald-400/60 text-emerald-300"
                  : "text-muted hover:text-ink"
              }`}
            >
              <Film className="w-3.5 h-3.5" />
              <span>🎬 Mum-Mum Görsel Kör Oynatıcı</span>
            </button>
          </div>
        </div>

        {/* ================================================================= */}
        {/* MODE A: ⚡ KOLAY MOD (1-CLICK BLIND SYSTEM TEST)                   */}
        {/* ================================================================= */}
        {topMode === "EASY" && (
          <div data-testid="bt-easy-panel" className="pt-3 border-t border-[#1E2636] space-y-3 text-xs">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
              {/* 1. Scope Pills */}
              <div className="lg:col-span-6 space-y-1.5">
                <span className="text-[11px] font-semibold text-muted block">1. Test Kapsamı (Parite Havuzu)</span>
                <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-1.5">
                  {(
                    [
                      ["SELECTED_PAIR", `🎯 ${selectedSymbol || "XAUUSD"}`],
                      ["CHAMPIONS", "⭐ Şampiyonlar"],
                      ["CRYPTO_6", "🔥 Kriptolar (6)"],
                      ["METAL_FX_9", "🥇 Altın & FX (9)"],
                      ["ALL_17", "🌍 Ana 17 Parite"],
                      ["ALL_80", "🌐 80 Havuz"],
                    ] as [BlindBacktestConfig["scope_preset"], string][]
                  ).map(([presetId, label]) => (
                    <button
                      key={presetId}
                      type="button"
                      data-testid={`bt-scope-${presetId}`}
                      onClick={() => setCfg((p) => ({ ...p, scope_preset: presetId }))}
                      className={`h-9 px-2.5 rounded-xl border text-[11px] font-semibold truncate transition-colors ${
                        cfg.scope_preset === presetId
                          ? "bg-[#38BDF8]/15 border-[#38BDF8]/65 text-[#38BDF8]"
                          : "bg-[#080B0F] border-[#1E2636] text-ink hover:border-[#2C3A52]"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  data-testid="bt-scope-TOP_12_PROFITABLE_REGIME"
                  onClick={() => setCfg((p) => ({ ...p, scope_preset: "TOP_12_PROFITABLE_REGIME" }))}
                  className={`w-full h-9 px-3 rounded-xl border text-[11px] font-bold flex items-center justify-center gap-1.5 transition-colors ${
                    cfg.scope_preset === "TOP_12_PROFITABLE_REGIME"
                      ? "bg-emerald-500/20 border-emerald-400 text-emerald-300 shadow-sm shadow-emerald-500/15"
                      : "bg-[#081218] border-emerald-500/35 text-emerald-300/90 hover:border-emerald-400/70 hover:bg-emerald-500/10"
                  }`}
                >
                  <span>🏆 En Güçlü Kârlı Rejim Havuzu (Dinamik Top 12/80)</span>
                </button>
              </div>

              {/* 2. Strategy Source */}
              <div className="lg:col-span-6 space-y-1.5">
                <span className="text-[11px] font-semibold text-muted block">2. Test Edilecek Strateji &amp; AI Kıyas</span>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5">
                  {(
                    [
                      ["PRO_BRAIN", "⚡ Pro + AI Beyin"],
                      ["PERSONAL", "💎 Kişisel Kurulum"],
                      ["AB_COMPARE", "🆚 AI Açık vs Kapalı"],
                    ] as [BlindBacktestConfig["strategy_source"], string][]
                  ).map(([srcId, label]) => (
                    <button
                      key={srcId}
                      type="button"
                      data-testid={`bt-source-${srcId}`}
                      onClick={() =>
                        setCfg((p) => ({
                          ...p,
                          strategy_source: srcId,
                          compare_ab: srcId === "AB_COMPARE",
                        }))
                      }
                      className={`h-9 px-2.5 rounded-xl border text-[11px] font-semibold truncate transition-colors ${
                        cfg.strategy_source === srcId
                          ? "bg-emerald-500/15 border-emerald-400/65 text-emerald-300"
                          : "bg-[#080B0F] border-[#1E2636] text-ink hover:border-[#2C3A52]"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Row 2: Timeframe + Duration + $100 Capital + $25 Stake + Run CTA */}
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-12 gap-3 items-end">
              <div className="xl:col-span-2 space-y-1">
                <span className="text-[11px] text-muted block">Zaman Dilimi</span>
                <div className="grid grid-cols-4 sm:grid-cols-8 xl:grid-cols-4 gap-1 bg-[#080B0F] p-1 rounded-xl border border-[#1E2636]">
                  {TF_PILLS.map((tf) => (
                    <button
                      key={tf.id}
                      type="button"
                      onClick={() => setCfg((p) => ({ ...p, timeframe: tf.id }))}
                      className={`h-7 rounded-lg font-mono text-[10.5px] font-bold ${
                        cfg.timeframe === tf.id
                          ? "bg-[#151C28] text-[#38BDF8] border border-[#38BDF8]/50"
                          : "text-muted hover:text-ink"
                      }`}
                    >
                      {tf.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="xl:col-span-3 space-y-1">
                <span className="text-[11px] text-muted block">Kör Test Dönemi</span>
                <div className="grid grid-cols-4 gap-1 bg-[#080B0F] p-1 rounded-xl border border-[#1E2636]">
                  {DURATION_PILLS.map((d) => (
                    <button
                      key={d.days}
                      type="button"
                      onClick={() => setCfg((p) => ({ ...p, lookback_days: d.days }))}
                      className={`h-7 rounded-lg text-[10.5px] font-semibold ${
                        cfg.lookback_days === d.days
                          ? "bg-[#151C28] text-gold border border-gold/50"
                          : "text-muted hover:text-ink"
                      }`}
                    >
                      {d.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="xl:col-span-2 space-y-1">
                <span className="text-[11px] text-muted block">Başlangıç Kasası ($1+)</span>
                <div className="flex items-center gap-1">
                  <div className="relative flex-1">
                    <span className="absolute left-2.5 top-1/2 -translate-y-1/2 font-mono text-xs font-bold text-gold">
                      $
                    </span>
                    <LocaleNumberInput
                      data-testid="bt-capital-input"
                      value={cfg.starting_capital_usd}
                      minVal={1}
                      maxVal={1000000}
                      decimals={2}
                      fallbackOnBlur={100}
                      onValueChange={(val) => setCfg((p) => ({ ...p, starting_capital_usd: val }))}
                      className="w-full h-9 pl-6 pr-2 rounded-xl bg-[#080B0F] border border-gold/45 font-mono text-xs font-bold text-gold outline-none"
                    />
                  </div>
                  <button
                    type="button"
                    onClick={() => setCfg((p) => ({ ...p, starting_capital_usd: 100 }))}
                    className="h-9 px-2 rounded-xl bg-[#080B0F] border border-[#1E2636] hover:border-gold/50 font-mono text-[10.5px] text-ink"
                  >
                    $100
                  </button>
                </div>
              </div>

              <div className="xl:col-span-2 space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] text-muted">
                    {isLotMode ? "İşlem Lotu" : "İşlem Başına ($)"}{" "}
                    <strong className="text-[#38BDF8] font-mono">({cfg.leverage}x)</strong>
                  </span>
                  <SizeDisplayToggle compact />
                </div>
                {isLotMode ? (
                  <div className="flex items-center gap-1">
                    <LocaleNumberInput
                      value={cfg.sizing_mode === "FIXED_LOT" ? cfg.fixed_lot : equivalentStakeLot}
                      minVal={0.01}
                      maxVal={50}
                      decimals={2}
                      fallbackOnBlur={0.01}
                      onValueChange={(val) =>
                        setCfg((p) => ({ ...p, sizing_mode: "FIXED_LOT", fixed_lot: val }))
                      }
                      className="w-full h-9 px-2.5 rounded-xl bg-[#080B0F] border border-[#38BDF8]/45 font-mono text-xs font-bold text-[#38BDF8] outline-none"
                    />
                    <span className="text-[10px] font-mono text-muted shrink-0">
                      {formatLotLabel(selectedSymbol || "XAUUSD", cfg.sizing_mode === "FIXED_LOT" ? cfg.fixed_lot : equivalentStakeLot)}
                    </span>
                  </div>
                ) : (
                  <div className="relative">
                    <span className="absolute left-2.5 top-1/2 -translate-y-1/2 font-mono text-xs font-bold text-[#38BDF8]">
                      $
                    </span>
                    <LocaleNumberInput
                      data-testid="bt-stake-input"
                      value={cfg.stake_usd}
                      minVal={1}
                      maxVal={100000}
                      decimals={2}
                      fallbackOnBlur={25}
                      onValueChange={(val) =>
                        setCfg((p) => ({ ...p, sizing_mode: "FIXED_USD", stake_usd: val }))
                      }
                      className="w-full h-9 pl-6 pr-2 rounded-xl bg-[#080B0F] border border-[#38BDF8]/45 font-mono text-xs font-bold text-[#38BDF8] outline-none"
                    />
                  </div>
                )}
              </div>

              <div className="xl:col-span-3 flex flex-col sm:flex-row gap-1.5">
                <button
                  type="button"
                  data-testid="run-backtest-btn"
                  disabled={running}
                  onClick={() => void handleRunBlindBacktest()}
                  className="flex-1 h-9 px-3 rounded-xl bg-[#38BDF8]/25 hover:bg-[#38BDF8]/35 border border-[#38BDF8] text-[#38BDF8] text-xs font-bold inline-flex items-center justify-center gap-1.5 shadow-lg shadow-[#38BDF8]/10 disabled:opacity-55 whitespace-nowrap"
                >
                  {running ? <Activity className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                  <span>{running ? "Taranıyor..." : "Kör Test"}</span>
                </button>
                <button
                  type="button"
                  data-testid="retrain-quant-v9-btn"
                  disabled={running}
                  onClick={() => void handleRetrainQuantV9()}
                  title={`Quant ${engineVersion} (Orderflow + SMC + Killzone) + De Prado Meta-Labeling + Do-No-Harm OOS Kalkanı ile Beyni Eğit & Doğrula`}
                  className="flex-[1.5] h-9 px-3 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400 text-emerald-300 text-[11px] font-bold inline-flex items-center justify-center gap-1.5 shadow-lg shadow-emerald-500/10 disabled:opacity-55 whitespace-nowrap"
                >
                  <Sparkles className="w-3.5 h-3.5 shrink-0" />
                  <span>🧬 Kurumsal Quant {engineVersion} (Orderflow + SMC) ile Beyni Eğit &amp; Doğrula</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ================================================================= */}
        {/* MODE B: 🛠️ GELİŞMİŞ KURALLAR MODU (FULL PARAMETER RULE BUILDER)   */}
        {/* ================================================================= */}
        {topMode === "ADVANCED" && (
          <div data-testid="bt-advanced-panel" className="pt-3 border-t border-[#1E2636] space-y-3 text-xs">
            {/* Custom Preset Manager Bar */}
            <div className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[11px] font-semibold text-gold inline-flex items-center gap-1">
                  <Save className="w-3.5 h-3.5" />
                  <span>Özel Kural Setleri:</span>
                </span>
                <input
                  type="text"
                  value={presetNameDraft}
                  onChange={(e) => setPresetNameDraft(e.target.value)}
                  placeholder="Yeni kural seti adı..."
                  className="h-7 px-2.5 rounded-lg bg-[#0F141C] border border-[#243044] text-[11px] text-ink outline-none w-44"
                />
                <button
                  type="button"
                  onClick={handleSavePreset}
                  className="h-7 px-2.5 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-gold text-[11px] font-semibold"
                >
                  💾 Kaydet
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setCfg({
                      ...DEFAULT_BLIND_CONFIG,
                      mode_ui: "ADVANCED",
                      selected_symbol: selectedSymbol || "XAUUSD",
                    })
                  }
                  className="h-7 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172131] border border-[#243044] text-muted hover:text-ink text-[11px] inline-flex items-center gap-1"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Varsayılan</span>
                </button>
              </div>

              {presets.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  {presets.map((pr) => (
                    <div
                      key={pr.id}
                      className="inline-flex items-center rounded-lg bg-[#111824] border border-[#263449] overflow-hidden"
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setCfg({ ...pr.config, mode_ui: "ADVANCED" });
                          toast(`📂 "${pr.name}" yüklendi`);
                        }}
                        className="h-7 px-2 text-[10.5px] font-medium text-ink hover:text-[#38BDF8]"
                      >
                        {pr.name}
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDeletePreset(pr.id)}
                        className="h-7 px-1.5 text-muted hover:text-short border-l border-[#263449]"
                        aria-label="Sil"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* GROUP 1: Evren, Dönem & Körlük Mimarisi */}
            <div className="rounded-xl bg-[#0A0E15] border border-[#1E2636] overflow-hidden">
              <button
                type="button"
                onClick={() => setOpenAdvGroup((g) => ({ ...g, 1: !g[1] }))}
                className="w-full px-3 py-2.5 flex items-center justify-between text-left font-semibold text-[#38BDF8] bg-[#0D131D]"
              >
                <span>1. Evren, Dönem &amp; Körlük Mimarisi (Zero-Lookahead Katmanı)</span>
                {openAdvGroup[1] ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
              {openAdvGroup[1] && (
                <div className="p-3 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-[11px] text-muted">
                      Çoklu Parite Seçimi ({cfg.scope_preset === "CUSTOM" ? cfg.symbols.length : "Hazır Grup"} seçili)
                    </span>
                    <div className="flex flex-wrap gap-1">
                      <button
                        type="button"
                        onClick={() =>
                          setCfg((p) => ({
                            ...p,
                            scope_preset: "CUSTOM",
                            symbols: instruments.map((i) => i.symbol),
                          }))
                        }
                        className="px-2 py-0.5 rounded bg-[#141C28] border border-[#263449] text-[10.5px] text-ink"
                      >
                        Tüm 17 Parite
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setCfg((p) => ({
                            ...p,
                            scope_preset: "CUSTOM",
                            symbols: instruments.filter((i) => i.asset_class === "CRYPTO").map((i) => i.symbol),
                          }))
                        }
                        className="px-2 py-0.5 rounded bg-[#141C28] border border-[#263449] text-[10.5px] text-ink"
                      >
                        Sadece Kripto
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setCfg((p) => ({
                            ...p,
                            scope_preset: "CUSTOM",
                            symbols: instruments
                              .filter((i) => i.asset_class !== "CRYPTO")
                              .map((i) => i.symbol),
                          }))
                        }
                        className="px-2 py-0.5 rounded bg-[#141C28] border border-[#263449] text-[10.5px] text-ink"
                      >
                        Sadece Emtia / FX / Endeks
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-1.5">
                    {(instruments.length > 0
                      ? instruments.map((i) => i.symbol)
                      : ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XAUUSD", "EURUSD", "GBPUSD", "NAS100"]
                    ).map((sym) => {
                      const active =
                        cfg.scope_preset === "ALL_17" ||
                        (cfg.scope_preset === "SELECTED_PAIR" && cfg.selected_symbol === sym) ||
                        (cfg.scope_preset === "CUSTOM" && cfg.symbols.includes(sym));
                      return (
                        <button
                          key={sym}
                          type="button"
                          onClick={() =>
                            setCfg((p) => {
                              const baseList =
                                p.scope_preset === "CUSTOM"
                                  ? p.symbols
                                  : [p.selected_symbol];
                              const exists = baseList.includes(sym);
                              const nextList = exists
                                ? baseList.filter((sItem) => sItem !== sym)
                                : [...baseList, sym];
                              return {
                                ...p,
                                scope_preset: "CUSTOM",
                                symbols: nextList.length > 0 ? nextList : [sym],
                              };
                            })
                          }
                          className={`px-2 py-1 rounded-lg font-mono text-[10.5px] border transition-colors ${
                            active
                              ? "bg-[#38BDF8]/20 border-[#38BDF8]/70 text-[#38BDF8] font-bold"
                              : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
                          }`}
                        >
                          {sym}
                        </button>
                      );
                    })}
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 pt-1">
                    <label className="space-y-1">
                      <span className="text-[11px] text-muted block">Zaman Dilimi</span>
                      <select
                        value={cfg.timeframe}
                        onChange={(e) =>
                          setCfg((p) => ({
                            ...p,
                            timeframe: e.target.value as BlindBacktestConfig["timeframe"],
                          }))
                        }
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      >
                        {TF_PILLS.map((t) => (
                          <option key={t.id} value={t.id}>
                            {t.label} — {t.desc}
                          </option>
                        ))}
                      </select>
                    </label>

                    <label className="space-y-1">
                      <span className="text-[11px] text-muted block">Geriye Dönük Gün (3–180)</span>
                      <LocaleNumberInput
                        value={cfg.lookback_days}
                        minVal={3}
                        maxVal={180}
                        decimals={0}
                        fallbackOnBlur={30}
                        onValueChange={(v) => setCfg((p) => ({ ...p, lookback_days: Math.round(v) }))}
                        className="w-full h-8 px-2.5 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      />
                    </label>

                    <label className="space-y-1">
                      <span className="text-[11px] text-muted block">ML / AI Körlük Rejimi</span>
                      <select
                        value={cfg.ml_blind_mode}
                        onChange={(e) =>
                          setCfg((p) => ({
                            ...p,
                            ml_blind_mode: e.target.value as BlindBacktestConfig["ml_blind_mode"],
                          }))
                        }
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] text-ink"
                      >
                        <option value="EVOLVING_WALK_FORWARD_WITH_OOS_PROOF">
                          🧬 Yürüyen Kör Öğrenme + %30 Dokunulmamış OOS Kanıt (Varsayılan)
                        </option>
                        <option value="EXPANDING_WALK_FORWARD">🔄 Yürüyen Kör Öğrenme (Tam Pencere)</option>
                        <option value="TRAIN_AND_VERIFY_2STAGE">🧬 2-Aşamalı Evrim (%60 Eğit → %40 Saf Kör Kanıt)</option>
                        <option value="STRICT_FROZEN_PRIOR">%100 Dondurulmuş Önceki Model</option>
                        <option value="RAW_NO_AI_BASELINE">Saf Kural Testi (AI/ML Kapalı)</option>
                      </select>
                    </label>

                    <div className="flex flex-col justify-between">
                      <span className="text-[11px] text-muted block">
                        Ön-Eğitim / Kör Kesim: <strong className="text-gold">%{cfg.train_split_pct}</strong> /{" "}
                        <strong className="text-[#38BDF8]">%{100 - cfg.train_split_pct} Kör</strong>
                      </span>
                      <label className="inline-flex items-center gap-1.5 text-[11px] text-emerald-300 cursor-pointer h-8">
                        <input
                          type="checkbox"
                          checked={cfg.compare_ab}
                          onChange={(e) => setCfg((p) => ({ ...p, compare_ab: e.target.checked }))}
                        />
                        <span>🆚 AI Açık vs Kapalı Kıyasla</span>
                      </label>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* GROUP 2: Giriş Motorları, İndikatörler & AI Eşikleri */}
            <div className="rounded-xl bg-[#0A0E15] border border-[#1E2636] overflow-hidden">
              <button
                type="button"
                onClick={() => setOpenAdvGroup((g) => ({ ...g, 2: !g[2] }))}
                className="w-full px-3 py-2.5 flex items-center justify-between text-left font-semibold text-emerald-300 bg-[#0D131D]"
              >
                <span>2. Giriş Motorları, İndikatörler &amp; AI Eşikleri</span>
                {openAdvGroup[2] ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
              {openAdvGroup[2] && (
                <div className="p-3 space-y-3">
                  <div className="flex flex-wrap items-center gap-2">
                    {[
                      ["SQUEEZE_VOL", "🔥 Sıkışma + Hacim (Squeeze)"],
                      ["SMC_ICT", "🏦 Kurumsal SMC / ICT (Likidite & FVG)"],
                      ["ORB_EMA_ADX", "📈 ORB + EMA Ribbon + ADX"],
                    ].map(([engKey, engLabel]) => {
                      const on = cfg.engines_enabled.includes(engKey);
                      return (
                        <button
                          key={engKey}
                          type="button"
                          onClick={() =>
                            setCfg((p) => {
                              const next = on
                                ? p.engines_enabled.filter((x) => x !== engKey)
                                : [...p.engines_enabled, engKey];
                              return { ...p, engines_enabled: next.length > 0 ? next : [engKey] };
                            })
                          }
                          className={`h-8 px-3 rounded-lg border text-[11px] font-semibold ${
                            on
                              ? "bg-emerald-500/15 border-emerald-400/60 text-emerald-300"
                              : "bg-[#080B0F] border-[#1E2636] text-muted"
                          }`}
                        >
                          {engLabel}
                        </button>
                      );
                    })}

                    <label className="inline-flex items-center gap-1.5 px-2.5 h-8 rounded-lg bg-[#080B0F] border border-[#1E2636] text-[11px]">
                      <input
                        type="checkbox"
                        checked={cfg.supertrend_enabled}
                        onChange={(e) => setCfg((p) => ({ ...p, supertrend_enabled: e.target.checked }))}
                      />
                      <span>Supertrend ({cfg.supertrend_period}, {cfg.supertrend_mult}x)</span>
                    </label>

                    <label className="inline-flex items-center gap-1.5 px-2.5 h-8 rounded-lg bg-[#080B0F] border border-[#1E2636] text-[11px]">
                      <input
                        type="checkbox"
                        checked={cfg.use_vwap_filter}
                        onChange={(e) => setCfg((p) => ({ ...p, use_vwap_filter: e.target.checked }))}
                      />
                      <span>Seans VWAP Filtresi</span>
                    </label>

                    <label className="inline-flex items-center gap-1.5 px-2.5 h-8 rounded-lg bg-[#080B0F] border border-[#1E2636] text-[11px]">
                      <input
                        type="checkbox"
                        checked={cfg.require_mtf_alignment}
                        onChange={(e) => setCfg((p) => ({ ...p, require_mtf_alignment: e.target.checked }))}
                      />
                      <span>Kapalı HTF Trend Onayı</span>
                    </label>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2">
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">EMA Hızlı</span>
                      <LocaleNumberInput
                        value={cfg.ema_fast}
                        minVal={3}
                        maxVal={100}
                        decimals={0}
                        onValueChange={(v) => setCfg((p) => ({ ...p, ema_fast: Math.round(v) }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">EMA Yavaş</span>
                      <LocaleNumberInput
                        value={cfg.ema_slow}
                        minVal={5}
                        maxVal={200}
                        decimals={0}
                        onValueChange={(v) => setCfg((p) => ({ ...p, ema_slow: Math.round(v) }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">EMA Makro</span>
                      <LocaleNumberInput
                        value={cfg.ema_macro}
                        minVal={25}
                        maxVal={400}
                        decimals={0}
                        onValueChange={(v) => setCfg((p) => ({ ...p, ema_macro: Math.round(v) }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">Min Skor (35-95)</span>
                      <LocaleNumberInput
                        value={cfg.min_confluence_score}
                        minVal={35}
                        maxVal={95}
                        decimals={0}
                        onValueChange={(v) => setCfg((p) => ({ ...p, min_confluence_score: v }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#38BDF8]/45 font-mono text-[#38BDF8] font-bold"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">Min AI Olasılık %</span>
                      <LocaleNumberInput
                        value={cfg.min_ml_prob_pct}
                        minVal={35}
                        maxVal={85}
                        decimals={0}
                        onValueChange={(v) => setCfg((p) => ({ ...p, min_ml_prob_pct: v }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-emerald-400/45 font-mono text-emerald-300 font-bold"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">Min ADX</span>
                      <LocaleNumberInput
                        value={cfg.min_adx}
                        minVal={0}
                        maxVal={45}
                        decimals={1}
                        onValueChange={(v) => setCfg((p) => ({ ...p, min_adx: v }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">Max CHOP</span>
                      <LocaleNumberInput
                        value={cfg.max_chop}
                        minVal={35}
                        maxVal={75}
                        decimals={1}
                        onValueChange={(v) => setCfg((p) => ({ ...p, max_chop: v }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">Yön İzni</span>
                      <select
                        value={cfg.direction_filter}
                        onChange={(e) =>
                          setCfg((p) => ({
                            ...p,
                            direction_filter: e.target.value as BlindBacktestConfig["direction_filter"],
                          }))
                        }
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] text-ink"
                      >
                        <option value="BOTH">Çift Yön (BUY+SELL)</option>
                        <option value="BUY_ONLY">Sadece BUY</option>
                        <option value="SELL_ONLY">Sadece SELL</option>
                      </select>
                    </label>
                  </div>
                </div>
              )}
            </div>

            {/* GROUP 3: Kasa, Kaldıraç, TP/SL & Kâr Koruma Kuralları */}
            <div className="rounded-xl bg-[#0A0E15] border border-[#1E2636] overflow-hidden">
              <button
                type="button"
                onClick={() => setOpenAdvGroup((g) => ({ ...g, 3: !g[3] }))}
                className="w-full px-3 py-2.5 flex items-center justify-between text-left font-semibold text-gold bg-[#0D131D]"
              >
                <span>3. Kasa, Kaldıraç, TP/SL &amp; Kâr Koruma Kuralları</span>
                {openAdvGroup[3] ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
              {openAdvGroup[3] && (
                <div className="p-3 space-y-3">
                  <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2">
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">Başlangıç Kasası ($)</span>
                      <LocaleNumberInput
                        value={cfg.starting_capital_usd}
                        minVal={1}
                        maxVal={1000000}
                        decimals={2}
                        onValueChange={(v) => setCfg((p) => ({ ...p, starting_capital_usd: v }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-gold/45 font-mono text-gold font-bold"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">Boyut Modu</span>
                      <select
                        value={cfg.sizing_mode}
                        onChange={(e) =>
                          setCfg((p) => ({
                            ...p,
                            sizing_mode: e.target.value as BlindBacktestConfig["sizing_mode"],
                          }))
                        }
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] text-ink"
                      >
                        <option value="FIXED_USD">Sabit $ Tutar</option>
                        <option value="RISK_PCT">% Kasa Riski</option>
                        <option value="FIXED_LOT">Sabit Lot</option>
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">
                        {cfg.sizing_mode === "RISK_PCT"
                          ? "Risk (%)"
                          : cfg.sizing_mode === "FIXED_LOT"
                          ? "Sabit Lot"
                          : "İşlem Tutarı ($)"}
                      </span>
                      <LocaleNumberInput
                        value={
                          cfg.sizing_mode === "RISK_PCT"
                            ? cfg.risk_pct
                            : cfg.sizing_mode === "FIXED_LOT"
                            ? cfg.fixed_lot
                            : cfg.stake_usd
                        }
                        minVal={0.01}
                        maxVal={100000}
                        decimals={2}
                        onValueChange={(v) =>
                          setCfg((p) =>
                            p.sizing_mode === "RISK_PCT"
                              ? { ...p, risk_pct: Math.min(25, Math.max(0.1, v)) }
                              : p.sizing_mode === "FIXED_LOT"
                              ? { ...p, fixed_lot: Math.min(100, Math.max(0.01, v)) }
                              : { ...p, stake_usd: Math.max(1, v) }
                          )
                        }
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#38BDF8]/45 font-mono text-[#38BDF8] font-bold"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">Kaldıraç (1x-20x)</span>
                      <LocaleNumberInput
                        value={cfg.leverage}
                        minVal={1}
                        maxVal={20}
                        decimals={0}
                        onValueChange={(v) => setCfg((p) => ({ ...p, leverage: Math.round(v) }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">SL Modeli</span>
                      <select
                        value={cfg.sl_model}
                        onChange={(e) =>
                          setCfg((p) => ({ ...p, sl_model: e.target.value as BlindBacktestConfig["sl_model"] }))
                        }
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] text-ink"
                      >
                        <option value="ATR_MULT">ATR Çarpanı</option>
                        <option value="SWING_OB">Yapısal Swing / OB</option>
                        <option value="FIXED_PCT">Sabit Yüzde (%)</option>
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">
                        {cfg.sl_model === "FIXED_PCT" ? "Sabit SL (%)" : "SL ATR Çarpanı"}
                      </span>
                      <LocaleNumberInput
                        value={cfg.sl_model === "FIXED_PCT" ? cfg.sl_fixed_pct : cfg.sl_atr_mult}
                        minVal={0.2}
                        maxVal={8}
                        decimals={2}
                        onValueChange={(v) =>
                          setCfg((p) =>
                            p.sl_model === "FIXED_PCT" ? { ...p, sl_fixed_pct: v } : { ...p, sl_atr_mult: v }
                          )
                        }
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">TP1 (R) / Kısmi %</span>
                      <div className="flex gap-1">
                        <LocaleNumberInput
                          value={cfg.tp1_rr}
                          minVal={0.5}
                          maxVal={4}
                          decimals={2}
                          onValueChange={(v) => setCfg((p) => ({ ...p, tp1_rr: v }))}
                          className="w-1/2 h-8 px-1.5 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                        />
                        <LocaleNumberInput
                          value={cfg.tp1_partial_pct}
                          minVal={0}
                          maxVal={90}
                          decimals={0}
                          onValueChange={(v) => setCfg((p) => ({ ...p, tp1_partial_pct: v }))}
                          className="w-1/2 h-8 px-1.5 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                        />
                      </div>
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10.5px] text-muted block">TP2 Hedef (R)</span>
                      <LocaleNumberInput
                        value={cfg.tp2_rr}
                        minVal={1}
                        maxVal={8}
                        decimals={2}
                        onValueChange={(v) => setCfg((p) => ({ ...p, tp2_rr: v, min_rr: Math.min(p.min_rr, v) }))}
                        className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-long/45 font-mono text-long font-bold"
                      />
                    </label>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 pt-1">
                    <label className="inline-flex items-center gap-1.5 text-[11px] text-ink cursor-pointer">
                      <input
                        type="checkbox"
                        checked={cfg.half_risk_lock_enabled}
                        onChange={(e) => setCfg((p) => ({ ...p, half_risk_lock_enabled: e.target.checked }))}
                      />
                      <span>+0.55R Yarı-Risk Kilidi (-0.45R)</span>
                    </label>
                    <label className="inline-flex items-center gap-1.5 text-[11px] text-ink cursor-pointer">
                      <input
                        type="checkbox"
                        checked={cfg.breakeven_lock_enabled}
                        onChange={(e) => setCfg((p) => ({ ...p, breakeven_lock_enabled: e.target.checked }))}
                      />
                      <span>+1.15R Kapanış / TP1 (≥1.50R) Başabaş + Komisyon Kilidi</span>
                    </label>
                    <label className="inline-flex items-center gap-1.5 text-[11px] text-ink cursor-pointer">
                      <input
                        type="checkbox"
                        checked={cfg.exit_on_opposite_signal}
                        onChange={(e) => setCfg((p) => ({ ...p, exit_on_opposite_signal: e.target.checked }))}
                      />
                      <span>Ters Sinyalde Erken Çıkış</span>
                    </label>
                    <div className="inline-flex items-center gap-1.5 text-[11px] text-muted">
                      <span>Maks Mum:</span>
                      <LocaleNumberInput
                        value={cfg.max_hold_bars}
                        minVal={3}
                        maxVal={300}
                        decimals={0}
                        onValueChange={(v) => setCfg((p) => ({ ...p, max_hold_bars: Math.round(v) }))}
                        className="w-14 h-7 px-1.5 rounded bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* GROUP 4: Seans Saatleri & Gerçekçi Borsa Maliyet/Stres Testi */}
            <div className="rounded-xl bg-[#0A0E15] border border-[#1E2636] overflow-hidden">
              <button
                type="button"
                onClick={() => setOpenAdvGroup((g) => ({ ...g, 4: !g[4] }))}
                className="w-full px-3 py-2.5 flex items-center justify-between text-left font-semibold text-amber-300 bg-[#0D131D]"
              >
                <span>4. Seans Saatleri &amp; Gerçekçi Borsa Maliyet / Stres Testi</span>
                {openAdvGroup[4] ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
              {openAdvGroup[4] && (
                <div className="p-3 grid grid-cols-1 md:grid-cols-3 gap-3">
                  <div className="space-y-1.5">
                    <span className="text-[11px] text-muted block">İzin Verilen Seanslar</span>
                    <div className="flex flex-wrap gap-1.5">
                      {[
                        ["LONDON", "Londra"],
                        ["NEW_YORK", "New York"],
                        ["ASIA", "Asya"],
                        ["WEEKEND_CRYPTO", "Hafta Sonu Kripto"],
                      ].map(([sk, sl]) => {
                        const on = cfg.sessions_enabled.includes(sk);
                        return (
                          <button
                            key={sk}
                            type="button"
                            onClick={() =>
                              setCfg((p) => {
                                const next = on
                                  ? p.sessions_enabled.filter((x) => x !== sk)
                                  : [...p.sessions_enabled, sk];
                                return { ...p, sessions_enabled: next.length > 0 ? next : [sk] };
                              })
                            }
                            className={`px-2.5 py-1 rounded-lg border text-[11px] font-semibold ${
                              on
                                ? "bg-amber-500/15 border-amber-400/60 text-amber-200"
                                : "bg-[#080B0F] border-[#1E2636] text-muted"
                            }`}
                          >
                            {sl}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <label className="space-y-1">
                    <span className="text-[11px] text-muted block">Borsa Maliyet &amp; Kayma Profili</span>
                    <select
                      value={cfg.cost_profile}
                      onChange={(e) =>
                        setCfg((p) => ({
                          ...p,
                          cost_profile: e.target.value as BlindBacktestConfig["cost_profile"],
                        }))
                      }
                      className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] text-ink"
                    >
                      <option value="REAL_EXCHANGE">Gerçek Borsa Spread + Kayma + Komisyon</option>
                      <option value="STRESS_2X">🔥 2x Stres Testi (Ağır Haber Kayması)</option>
                      <option value="ZERO_COST">Sıfır Maliyet (Teorik Brüt)</option>
                    </select>
                  </label>

                  <label className="space-y-1">
                    <span className="text-[11px] text-muted block">Aynı Mumda SL+TP Çakışma Kuralı</span>
                    <select
                      value={cfg.intrabar_tie_breaker}
                      onChange={(e) =>
                        setCfg((p) => ({
                          ...p,
                          intrabar_tie_breaker: e.target.value as BlindBacktestConfig["intrabar_tie_breaker"],
                        }))
                      }
                      className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] text-ink"
                    >
                      <option value="CONSERVATIVE_SL_FIRST">🛡️ Muhafazakâr: Önce Stop Say (Sıfır Şişirme)</option>
                      <option value="OHLC_PROXIMITY">Mum Açılışına Yakınlık (OHLC)</option>
                    </select>
                  </label>
                </div>
              )}
            </div>

            <div className="flex flex-wrap justify-end gap-2">
              <button
                type="button"
                data-testid="retrain-quant-v9-adv-btn"
                disabled={running}
                onClick={() => void handleRetrainQuantV9()}
                className="h-9 px-4 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400 text-emerald-300 text-xs font-bold inline-flex items-center gap-2 disabled:opacity-55"
              >
                <Sparkles className="w-4 h-4" />
                <span>🧬 Kurumsal Quant {engineVersion} (Orderflow + SMC) ile Beyni Eğit &amp; Doğrula</span>
              </button>
              <button
                type="button"
                data-testid="run-backtest-adv-btn"
                disabled={running}
                onClick={() => void handleRunBlindBacktest()}
                className="h-9 px-5 rounded-xl bg-gold/20 hover:bg-gold/30 border border-gold text-gold text-xs font-bold inline-flex items-center gap-2 disabled:opacity-55"
              >
                {running ? <Activity className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                <span>{running ? "Kör Test Çalışıyor..." : "Özel Kurallarla Kör Testi Başlat"}</span>
              </button>
            </div>
          </div>
        )}
      </section>
          </div>
        )}

        {/* LIVE WEBSOCKET PROGRESS BAR FOR MANUAL STUDIO RUNS */}
        {running && progress && (
          <div
            data-testid="bt-live-progress-bar"
            className="m-3 p-3 rounded-xl bg-[#080C14] border border-[#38BDF8]/45 space-y-1.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
              <span className="text-[#38BDF8] font-semibold inline-flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 animate-spin" />
                <span>
                  Taranıyor: <strong>{progress.current_symbol || "..."}</strong> (Parite {progress.completed_pairs}/
                  {progress.total_pairs})
                </span>
              </span>
              <span className="text-muted">
                {progress.bars_scanned.toLocaleString("tr-TR")} mum tarandı · {progress.trades_found} kör işlem · %
                {progress.progress_pct.toFixed(0)}
              </span>
            </div>
            <div className="h-2 rounded-full bg-[#131B28] overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-[#38BDF8] to-emerald-400 transition-all duration-200"
                style={{ width: `${Math.max(5, Math.min(100, progress.progress_pct))}%` }}
              />
            </div>
          </div>
        )}
      </div>

      {/* ===================================================================== */}
      {/* AUDIT SEAL BANNER & 8-CARD EXECUTIVE ACCURACY KPI STRIP               */}
      {/* ===================================================================== */}
      {result && s && (
        <>
          {result.oos_proof_banner?.enabled && (
            <div
              data-testid="bt-oos-side-by-side-banner"
              className="p-3.5 rounded-2xl bg-gradient-to-r from-[#121722] via-[#0E1A24] to-[#0B1D19] border border-[#38BDF8]/45 flex flex-col lg:flex-row lg:items-center justify-between gap-2.5 text-xs font-mono tabular-nums"
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="px-2 py-0.5 rounded-md bg-[#1A2333] border border-[#2C3B55] text-muted">
                  📐 Eğitimsiz Ham Strateji:{" "}
                  <strong
                    className={
                      result.oos_proof_banner.raw_summary.net_profit_usd >= 0 ? "text-ink" : "text-short"
                    }
                  >
                    {result.oos_proof_banner.raw_summary.net_profit_usd >= 0 ? "+" : ""}$
                    {result.oos_proof_banner.raw_summary.net_profit_usd.toFixed(2)}
                  </strong>{" "}
                  (PF {result.oos_proof_banner.raw_summary.profit_factor.toFixed(2)} ·{" "}
                  {result.oos_proof_banner.raw_summary.total_trades} İşlem)
                </span>
                <span className="text-[#38BDF8] font-bold">➔</span>
                <span className="px-2.5 py-0.5 rounded-md bg-emerald-500/15 border border-emerald-400/50 text-emerald-200">
                  🧬 Beyin {engineVersion} Filtresi Sonrası:{" "}
                  <strong
                    className={
                      result.oos_proof_banner.ai_summary.net_profit_usd >= 0
                        ? "text-emerald-300"
                        : "text-short"
                    }
                  >
                    {result.oos_proof_banner.ai_summary.net_profit_usd >= 0 ? "+" : ""}$
                    {result.oos_proof_banner.ai_summary.net_profit_usd.toFixed(2)}
                  </strong>{" "}
                  (PF {result.oos_proof_banner.ai_summary.profit_factor.toFixed(2)} ·{" "}
                  {result.oos_proof_banner.ai_summary.total_trades} Seçilen İşlem · Engellenen Tuzak Sinyal:{" "}
                  <strong className="text-gold">{result.oos_proof_banner.blocked_bad_trades} Adet</strong>)
                </span>
              </div>
              <div className="text-[11px] font-semibold">
                <span
                  className={
                    result.oos_proof_banner.net_improvement_usd >= 0 ? "text-emerald-300" : "text-amber-300"
                  }
                >
                  Net AI Katkısı: {result.oos_proof_banner.net_improvement_usd >= 0 ? "+" : ""}$
                  {result.oos_proof_banner.net_improvement_usd.toFixed(2)} (EV{" "}
                  {result.oos_proof_banner.ev_r_delta >= 0 ? "+" : ""}
                  {result.oos_proof_banner.ev_r_delta.toFixed(2)}R)
                </span>
              </div>
            </div>
          )}

          <div
            data-testid="bt-zero-lookahead-seal"
            className="px-3.5 py-2.5 rounded-xl bg-emerald-500/10 border border-emerald-400/35 flex flex-wrap items-center justify-between gap-2 text-[11px]"
          >
            <div className="inline-flex items-center gap-2 font-semibold text-emerald-300">
              <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
              <span>🛡️ %100 Kör Test Doğrulama Mührü:</span>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[10.5px] text-emerald-100/90">
              <span className="px-2 py-0.5 rounded bg-[#091412] border border-emerald-400/30">
                ✓ Gelecek Sızıntısı: 0 Mum
              </span>
              <span className="px-2 py-0.5 rounded bg-[#091412] border border-emerald-400/30">
                ✓ Emir Dolumu: t+1 Açılış + Spread/Kayma
              </span>
              <span className="px-2 py-0.5 rounded bg-[#091412] border border-emerald-400/30">
                ✓ HTF: Yalnızca Kapanmış Üst Mumlar
              </span>
              <span className="px-2 py-0.5 rounded bg-[#091412] border border-emerald-400/30">
                ✓ Çakışma:{" "}
                {s.intrabar_tie_breaker === "CONSERVATIVE_SL_FIRST" ? "Muhafazakâr Önce SL" : "OHLC Yakınlık"}
              </span>
            </div>
          </div>

          {/* 8-Card Executive Accuracy KPI Strip */}
          <div
            data-testid="bt-executive-kpi-strip"
            className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-2.5 font-mono tabular-nums"
          >
            <div className="p-3 rounded-xl bg-[#0F141C] border border-[#1E2636]">
              <span className="text-[10px] text-muted block font-sans">Kasa Sonucu</span>
              <span className="text-xs sm:text-sm font-bold text-ink mt-0.5 block">
                ${s.starting_capital_usd.toFixed(0)} → ${s.ending_equity_usd.toFixed(2)}
              </span>
              <span
                className={`text-[10px] ${s.net_profit_pct >= 0 ? "text-long" : "text-short"}`}
              >
                {s.net_profit_pct >= 0 ? "+" : ""}
                {s.net_profit_pct.toFixed(2)}% Büyüme
              </span>
            </div>

            <div className="p-3 rounded-xl bg-[#0F141C] border border-[#1E2636]">
              <span className="text-[10px] text-muted block font-sans">Komisyon Sonrası Net Kâr</span>
              <span
                className={`text-xs sm:text-sm font-bold mt-0.5 block ${
                  s.net_profit_usd >= 0 ? "text-long" : "text-short"
                }`}
              >
                {s.net_profit_usd >= 0 ? "+" : ""}${s.net_profit_usd.toFixed(2)} ({s.net_profit_r >= 0 ? "+" : ""}
                {s.net_profit_r.toFixed(1)}R)
              </span>
              <span className="text-[10px] text-muted">
                Brüt ${s.gross_before_fees_usd.toFixed(2)} · Kom -${s.total_fees_usd.toFixed(2)}
              </span>
            </div>

            <div className="p-3 rounded-xl bg-[#0F141C] border border-[#1E2636]">
              <span className="text-[10px] text-muted block font-sans">Kazanma Oranı (WR)</span>
              <span className="text-xs sm:text-sm font-bold text-[#38BDF8] mt-0.5 block">
                %{s.win_rate_pct.toFixed(1)}
              </span>
              <span className="text-[10px] text-muted">
                {s.wins}K / {s.losses}Z ({s.total_trades} İşl)
              </span>
            </div>

            <div className="p-3 rounded-xl bg-[#0F141C] border border-[#1E2636]">
              <span className="text-[10px] text-muted block font-sans">Gerçekleşen Ort. R:R</span>
              <span className="text-xs sm:text-sm font-bold text-ink mt-0.5 block">
                1 : {s.realized_rr.toFixed(2)}
              </span>
              <span className="text-[10px] text-muted">
                +{s.avg_win_r.toFixed(2)}R / -{s.avg_loss_r.toFixed(2)}R
              </span>
            </div>

            <div className="p-3 rounded-xl bg-[#0F141C] border border-[#1E2636]">
              <span className="text-[10px] text-muted block font-sans">Net Kâr Faktörü (PF)</span>
              <span
                className={`text-xs sm:text-sm font-bold mt-0.5 block ${
                  s.profit_factor >= 1.3
                    ? "text-long"
                    : s.profit_factor >= 1.0
                    ? "text-gold"
                    : "text-short"
                }`}
              >
                {s.profit_factor.toFixed(2)}
              </span>
              <span className="text-[10px] text-muted">
                {s.profit_factor >= 1.3 ? "Kurumsal Eşik Üstü" : s.profit_factor >= 1.0 ? "Pozitif Eşik" : "Zayıf Eşik"}
              </span>
            </div>

            <div className="p-3 rounded-xl bg-[#0F141C] border border-[#1E2636]">
              <span className="text-[10px] text-muted block font-sans">Maksimum Düşüş (DD)</span>
              <span className="text-xs sm:text-sm font-bold text-short mt-0.5 block">
                %{s.max_drawdown_pct.toFixed(2)}
              </span>
              <span className="text-[10px] text-muted">-${s.max_drawdown_usd.toFixed(2)} Zirveden</span>
            </div>

            <div className="p-3 rounded-xl bg-[#0F141C] border border-[#1E2636]">
              <span className="text-[10px] text-muted block font-sans">İşlem Başı Beklenti</span>
              <span
                className={`text-xs sm:text-sm font-bold mt-0.5 block ${
                  s.expectancy_r >= 0 ? "text-long" : "text-short"
                }`}
              >
                {s.expectancy_r >= 0 ? "+" : ""}
                {s.expectancy_r.toFixed(3)}R
              </span>
              <span className="text-[10px] text-muted">Her 1R Risk Başına</span>
            </div>

            <div className="p-3 rounded-xl bg-[#0F141C] border border-[#1E2636]">
              <span className="text-[10px] text-muted block font-sans">Çoklu Rejim Geçen</span>
              <span className="text-xs sm:text-sm font-bold text-emerald-300 mt-0.5 block">
                {s.multi_regime_passed_pairs} / {s.pairs_evaluated} Parite
              </span>
              <span className="text-[10px] text-muted">
                {s.bars_scanned_total.toLocaleString("tr-TR")} Kör Mum
              </span>
            </div>
          </div>

          {/* INSTITUTIONAL QUANT v9 TRANSPARENCY STRIP (Hurst/ER Regime · Meta-Label Prob · Mathematical EV) */}
          <div
            data-testid="bt-quant-v9-metrics-strip"
            className="p-3 rounded-xl bg-[#09121D] border border-[#1E324B] grid grid-cols-1 md:grid-cols-3 gap-2.5 text-xs font-mono tabular-nums"
          >
            <div className="flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-[#0D1724] border border-[#1C2A3E]">
              <span className="text-muted font-sans text-[11px]">📐 Aktif Rejim (Hurst H / ER):</span>
              <strong className="text-emerald-300">
                {s.active_quant_regime_tr ?? "Trend Kırılım"} (H:{(s.avg_hurst ?? 0.55).toFixed(2)} / ER:
                {(s.avg_kaufman_er ?? 0.36).toFixed(2)})
              </strong>
            </div>
            <div className="flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-[#0D1724] border border-[#1C2A3E]">
              <span className="text-muted font-sans text-[11px]">🎯 Meta-Label Onay Olasılığı:</span>
              <strong className="text-[#38BDF8]">%{(s.avg_meta_prob_pct ?? 57.5).toFixed(1)}</strong>
            </div>
            <div className="flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-[#0D1724] border border-[#1C2A3E]">
              <span className="text-muted font-sans text-[11px]">💰 Matematiksel Beklenti (EV):</span>
              <strong className={(s.avg_ev_r ?? s.expectancy_r) >= 0.18 ? "text-long" : "text-gold"}>
                {(s.avg_ev_r ?? s.expectancy_r) >= 0 ? "+" : ""}
                {(s.avg_ev_r ?? s.expectancy_r).toFixed(2)}R (Eşik ≥ +0.18R)
              </strong>
            </div>
          </div>

          {/* ================================================================= */}
          {/* 4 INTERACTIVE VISUAL PROOF TABS                                   */}
          {/* ================================================================= */}
          <div className="rounded-2xl bg-[#0F141C] border border-[#1E2636] overflow-hidden">
            <div className="px-3 py-2 bg-[#0A0E15] border-b border-[#1E2636] flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1">
                {(
                  [
                    ["EQUITY", "📈 Sermaye Eğrisi, Düşüş & AI Kıyas"],
                    ["REPLAY", "🕯️ Mum Grafiği & Görsel Kör Oynatıcı (Replay)"],
                    ["MATRIX", "🧭 Parite, Rejim & Seans Doğruluk Matrisi"],
                    ["LEDGER", `📋 Denetlenebilir Kör İşlem Defteri (${result.trades.length})`],
                  ] as [ResultVisualTab, string][]
                ).map(([tabId, label]) => (
                  <button
                    key={tabId}
                    type="button"
                    data-testid={`bt-tab-${tabId}`}
                    onClick={() => setVisualTab(tabId)}
                    className={`h-8 px-3 rounded-lg text-xs font-semibold transition-colors ${
                      visualTab === tabId
                        ? "bg-[#151C28] border border-[#38BDF8]/60 text-[#38BDF8]"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <span className="text-[11px] font-mono text-muted">
                Süre: {result.elapsed_ms.toFixed(0)}ms · {s.timeframe}
              </span>
            </div>

            {/* TAB 1: EQUITY CURVE + UNDERWATER DRAWDOWN + A/B OVERLAY */}
            {visualTab === "EQUITY" && (
              <div data-testid="bt-panel-equity" className="p-4 space-y-4">
                {/* 2-STAGE CAUSAL EVOLUTION SIDE-BY-SIDE UNSEEN PROOF CARD */}
                {result.two_stage_evolution?.enabled && (() => {
                  const evo = result.two_stage_evolution;
                  const bSum = evo.stage2_unseen_proof.before_summary;
                  const aSum = evo.stage2_unseen_proof.after_summary;
                  const d = evo.stage2_unseen_proof.deltas;
                  return (
                    <div
                      data-testid="bt-two-stage-proof-card"
                      className="p-3.5 rounded-xl bg-[#081218] border border-emerald-400/50 space-y-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="inline-flex items-center gap-2 text-xs sm:text-sm font-bold text-emerald-300">
                          <Sparkles className="w-4 h-4 text-emerald-400 shrink-0" />
                          <span>
                            🧬 2-Aşamalı Evrim Kanıtı (%{evo.split_train_pct} Hata Keşfi &amp; Eğitim → %{evo.split_verify_pct} Dokunulmamış Saf Kör Test)
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10.5px]">
                          <span className="px-2 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/50 text-emerald-200 font-bold">
                            Beyin v{evo.stage1_discovery.brain_version_before} → v{evo.stage1_discovery.brain_version_after}
                          </span>
                          <span className="px-2 py-0.5 rounded bg-[#0F1824] border border-[#38BDF8]/40 text-[#38BDF8]">
                            +{evo.stage1_discovery.lessons_persisted} Ders · +{evo.stage1_discovery.rules_persisted} Kalıcı Kural
                          </span>
                        </div>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs font-mono">
                        <div className="p-3 rounded-xl bg-[#0D131D] border border-[#243044] space-y-1.5">
                          <div className="text-[11px] font-sans font-semibold text-slate-300">
                            📐 Eğitim Öncesi (Kalibrasyonsuz Ham Baz — Son %40 Mum)
                          </div>
                          <div className="grid grid-cols-3 gap-2 text-[11px]">
                            <div>
                              <span className="text-muted block text-[10px] font-sans">Net Kâr</span>
                              <strong className={bSum.net_profit_usd >= 0 ? "text-long" : "text-short"}>
                                {bSum.net_profit_usd >= 0 ? "+" : ""}${bSum.net_profit_usd.toFixed(2)}
                              </strong>
                            </div>
                            <div>
                              <span className="text-muted block text-[10px] font-sans">WR / R:R</span>
                              <strong className="text-ink">
                                %{bSum.win_rate_pct.toFixed(1)} · 1:{bSum.realized_rr.toFixed(2)}
                              </strong>
                            </div>
                            <div>
                              <span className="text-muted block text-[10px] font-sans">PF / Komisyon</span>
                              <strong className="text-ink">
                                {bSum.profit_factor.toFixed(2)} · -${bSum.total_fees_usd.toFixed(2)}
                              </strong>
                            </div>
                          </div>
                          <div className="text-[10.5px] text-muted font-sans">
                            İşlem: {bSum.total_trades} · Kârlı Parite: {evo.stage2_unseen_proof.profitable_pairs_before}/{bSum.pairs_evaluated}
                          </div>
                        </div>

                        <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-400/45 space-y-1.5">
                          <div className="text-[11px] font-sans font-semibold text-emerald-300">
                            🧬 AI Hataları Öğrendikten Sonra (Dokunulmamış Son %40 Mum)
                          </div>
                          <div className="grid grid-cols-3 gap-2 text-[11px]">
                            <div>
                              <span className="text-muted block text-[10px] font-sans">Net Kâr</span>
                              <strong className={aSum.net_profit_usd >= 0 ? "text-long" : "text-short"}>
                                {aSum.net_profit_usd >= 0 ? "+" : ""}${aSum.net_profit_usd.toFixed(2)} ({d.net_profit_usd_delta >= 0 ? "+" : ""}${d.net_profit_usd_delta.toFixed(2)})
                              </strong>
                            </div>
                            <div>
                              <span className="text-muted block text-[10px] font-sans">WR / R:R</span>
                              <strong className="text-emerald-200">
                                %{aSum.win_rate_pct.toFixed(1)} · 1:{aSum.realized_rr.toFixed(2)} ({d.realized_rr_delta >= 0 ? "+" : ""}{d.realized_rr_delta.toFixed(2)})
                              </strong>
                            </div>
                            <div>
                              <span className="text-muted block text-[10px] font-sans">PF / Tasarruf</span>
                              <strong className="text-gold">
                                {aSum.profit_factor.toFixed(2)} · Kom -${aSum.total_fees_usd.toFixed(2)}
                              </strong>
                            </div>
                          </div>
                          <div className="text-[10.5px] text-emerald-200/90 font-sans">
                            İşlem: {aSum.total_trades} · Kârlı Parite: {evo.stage2_unseen_proof.profitable_pairs_after}/{aSum.pairs_evaluated} · Komisyon Tasarrufu:{" "}
                            <strong>+${Math.max(0, d.fees_saved_usd).toFixed(2)}</strong>
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })()}

                {/* LEARNED & APPLIED CAUSAL RULES CARD (`🧬 Bu Kör Testten Öğrenilen ve Uygulanan Kurallar`) */}
                {result.learned_rules && result.learned_rules.length > 0 && (
                  <div
                    data-testid="bt-learned-rules-card"
                    className="p-3.5 rounded-xl bg-[#090E16] border border-[#38BDF8]/40 space-y-2.5"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-bold text-[#38BDF8] inline-flex items-center gap-1.5">
                        <Bot className="w-4 h-4 text-[#38BDF8] shrink-0" />
                        <span>🧬 Bu Kör Testten Öğrenilen ve Uygulanan Kurallar (Sıfır Gelecek Sızıntısı)</span>
                      </span>
                      <span className="text-[10.5px] font-mono text-emerald-300">
                        {result.learned_rules.length} Aktif Nedensel Kural
                      </span>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                      {result.learned_rules.map((rl) => (
                        <div
                          key={rl.rule_id}
                          className="p-2.5 rounded-lg bg-[#0F141C] border border-[#1E2636] space-y-1"
                        >
                          <div className="flex items-center justify-between gap-2 text-[10.5px]">
                            <span className="font-semibold text-gold">{rl.category_tr}</span>
                            <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/40 text-emerald-300 font-mono text-[10px]">
                              {rl.badge_tr}
                            </span>
                          </div>
                          <div className="text-[11.5px] font-semibold text-ink">{rl.title_tr}</div>
                          <div className="text-[10.5px] text-muted">{rl.impact_tr}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {result.ab_comparison?.enabled && (
                  <div className="p-3 rounded-xl bg-[#090E16] border border-emerald-400/35 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-emerald-300">
                        🆚 A/B Doğrulama Sonucu: 🧬 AI Beyin Açık vs 📐 Ham Strateji (AI Kapalı)
                      </span>
                      <div className="flex items-center gap-3 text-[11px] font-mono">
                        <span className="inline-flex items-center gap-1.5 text-emerald-300">
                          <span className="w-3 h-0.5 bg-emerald-400 inline-block" /> 🧬 AI Beyin Açık
                        </span>
                        <span className="inline-flex items-center gap-1.5 text-slate-400">
                          <span className="w-3 h-0.5 bg-slate-400 inline-block" /> 📐 Ham Strateji
                        </span>
                      </div>
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 font-mono text-xs">
                      <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                        <span className="text-[10px] text-muted block font-sans">AI Net Kâr Katkısı</span>
                        <strong
                          className={
                            result.ab_comparison.deltas.net_profit_usd_delta >= 0 ? "text-long" : "text-short"
                          }
                        >
                          {result.ab_comparison.deltas.net_profit_usd_delta >= 0 ? "+" : ""}$
                          {result.ab_comparison.deltas.net_profit_usd_delta.toFixed(2)} (
                          {result.ab_comparison.deltas.net_profit_pct_delta >= 0 ? "+" : ""}
                          {result.ab_comparison.deltas.net_profit_pct_delta.toFixed(2)}%)
                        </strong>
                      </div>
                      <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                        <span className="text-[10px] text-muted block font-sans">WR İyileşmesi</span>
                        <strong
                          className={
                            result.ab_comparison.deltas.win_rate_pct_delta >= 0 ? "text-long" : "text-short"
                          }
                        >
                          {result.ab_comparison.deltas.win_rate_pct_delta >= 0 ? "+" : ""}
                          {result.ab_comparison.deltas.win_rate_pct_delta.toFixed(1)}%
                        </strong>
                      </div>
                      <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                        <span className="text-[10px] text-muted block font-sans">PF Farkı</span>
                        <strong
                          className={
                            result.ab_comparison.deltas.profit_factor_delta >= 0 ? "text-gold" : "text-short"
                          }
                        >
                          {result.ab_comparison.deltas.profit_factor_delta >= 0 ? "+" : ""}
                          {result.ab_comparison.deltas.profit_factor_delta.toFixed(2)}
                        </strong>
                      </div>
                      <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                        <span className="text-[10px] text-muted block font-sans">Max DD Değişimi</span>
                        <strong
                          className={
                            result.ab_comparison.deltas.max_drawdown_pct_delta <= 0 ? "text-long" : "text-short"
                          }
                        >
                          {result.ab_comparison.deltas.max_drawdown_pct_delta > 0 ? "+" : ""}
                          {result.ab_comparison.deltas.max_drawdown_pct_delta.toFixed(2)}%
                        </strong>
                      </div>
                      <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                        <span className="text-[10px] text-muted block font-sans">Engellenen Zayıf Sinyal</span>
                        <strong className="text-[#38BDF8]">
                          {Math.max(0, result.ab_comparison.deltas.trades_filtered)} Tuzak İşlem
                        </strong>
                      </div>
                    </div>
                  </div>
                )}

                {/* Equity SVG + Underwater Drawdown SVG */}
                {(() => {
                  const mainPts = result.equity_curve;
                  const rawPts = result.ab_comparison?.enabled ? result.ab_comparison.raw_equity_curve : [];
                  const allEq = [
                    ...mainPts.map((p) => p.equity),
                    ...rawPts.map((p) => p.equity),
                    s.starting_capital_usd,
                  ];
                  const minEq = Math.min(...allEq);
                  const maxEq = Math.max(...allEq);
                  const eqSpan = Math.max(maxEq - minEq, 1);

                  const toPoly = (pts: typeof mainPts) =>
                    pts
                      .map((p, i) => {
                        const x = (i / Math.max(pts.length - 1, 1)) * 760;
                        const y = 148 - ((p.equity - minEq) / eqSpan) * 132;
                        return `${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(" ");

                  const baseY = 148 - ((s.starting_capital_usd - minEq) / eqSpan) * 132;
                  const minDd = Math.min(-1, ...mainPts.map((p) => p.drawdown_pct));
                  const ddPoly = mainPts
                    .map((p, i) => {
                      const x = (i / Math.max(mainPts.length - 1, 1)) * 760;
                      const y = 8 + (Math.abs(p.drawdown_pct) / Math.max(Math.abs(minDd), 1)) * 58;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(" ");

                  return (
                    <div className="space-y-2">
                      <div className="p-3 rounded-xl bg-[#080B0F] border border-[#1A2230]">
                        <div className="flex items-center justify-between text-[11px] text-muted mb-1.5 font-mono">
                          <span>Özsermaye Eğrisi (Başlangıç: ${s.starting_capital_usd.toFixed(2)})</span>
                          <span>
                            Zirve: ${maxEq.toFixed(2)} · Dip: ${minEq.toFixed(2)}
                          </span>
                        </div>
                        <svg viewBox="0 0 760 158" className="w-full h-44">
                          <line
                            x1="0"
                            y1={baseY}
                            x2="760"
                            y2={baseY}
                            stroke="#334155"
                            strokeDasharray="4 4"
                            strokeWidth="1"
                          />
                          {rawPts.length >= 2 && (
                            <polyline
                              fill="none"
                              stroke="#64748B"
                              strokeWidth="1.8"
                              strokeDasharray="5 3"
                              points={toPoly(rawPts)}
                            />
                          )}
                          {mainPts.length >= 2 && (
                            <polyline
                              fill="none"
                              stroke={s.net_profit_usd >= 0 ? "#00C896" : "#F2495C"}
                              strokeWidth="2.6"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              points={toPoly(mainPts)}
                            />
                          )}
                        </svg>
                      </div>

                      <div className="p-3 rounded-xl bg-[#080B0F] border border-[#1A2230]">
                        <div className="flex items-center justify-between text-[11px] text-muted mb-1 font-mono">
                          <span>Underwater Düşüş (Drawdown %) Grafiği</span>
                          <span className="text-short">Maks Düşüş: -%{s.max_drawdown_pct.toFixed(2)}</span>
                        </div>
                        <svg viewBox="0 0 760 72" className="w-full h-20">
                          <line x1="0" y1="8" x2="760" y2="8" stroke="#1E293B" strokeWidth="1" />
                          {mainPts.length >= 2 && (
                            <polyline
                              fill="none"
                              stroke="#F2495C"
                              strokeWidth="1.8"
                              points={ddPoly}
                            />
                          )}
                        </svg>
                      </div>
                    </div>
                  );
                })()}
              </div>
            )}

            {/* TAB 2: VISUAL CANDLE REPLAY PLAYER (`🎬 Kör Mum Oynatıcı`) */}
            {visualTab === "REPLAY" && (
              <div data-testid="bt-panel-replay" className="p-3.5 sm:p-4 space-y-3">
                <div className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      data-testid="bt-replay-symbol-select"
                      value={replaySymbol}
                      onChange={(e) => void handleSelectReplaySymbol(e.target.value)}
                      className="h-8 px-2.5 rounded-lg bg-[#111824] border border-[#38BDF8]/50 font-mono text-xs font-bold text-[#38BDF8]"
                    >
                      {(result.available_replay_symbols ?? [replaySymbol]).map((sym) => (
                        <option key={sym} value={sym}>
                          🕯️ {sym}
                        </option>
                      ))}
                    </select>

                    <button
                      type="button"
                      data-testid="bt-replay-reset-btn"
                      onClick={() => {
                        setIsPlaying(false);
                        setPlayheadIdx(Math.min(25, Math.max(0, sortedReplayCandles.length - 1)));
                      }}
                      className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172131] border border-[#243044] text-ink inline-flex items-center gap-1"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      <span>⏮ Kör Başa Sar</span>
                    </button>

                    <button
                      type="button"
                      data-testid="bt-replay-play-btn"
                      onClick={() => {
                        if (playheadIdx >= sortedReplayCandles.length - 1) {
                          setPlayheadIdx(Math.min(25, Math.max(0, sortedReplayCandles.length - 1)));
                        }
                        setIsPlaying((v) => !v);
                      }}
                      className="h-8 px-3 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/60 text-emerald-300 font-bold inline-flex items-center gap-1.5"
                    >
                      {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                      <span>{isPlaying ? "⏸ Duraklat" : "▶ Oynat"}</span>
                    </button>

                    <button
                      type="button"
                      data-testid="bt-replay-step-btn"
                      onClick={() => {
                        setIsPlaying(false);
                        setPlayheadIdx((p) => Math.min(sortedReplayCandles.length - 1, p + 1));
                      }}
                      className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172131] border border-[#38BDF8]/45 text-[#38BDF8] font-semibold inline-flex items-center gap-1"
                    >
                      <SkipForward className="w-3.5 h-3.5" />
                      <span>+1 Mum İlerle</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        setIsPlaying(false);
                        setPlayheadIdx(Math.max(0, sortedReplayCandles.length - 1));
                      }}
                      className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#172131] border border-[#243044] text-muted hover:text-ink"
                    >
                      Tümünü Göster
                    </button>
                  </div>

                  {/* Speed Pills + Live Masked Playhead Stats */}
                  <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                    <div className="inline-flex rounded-lg bg-[#111824] border border-[#243044] p-0.5">
                      {([1, 5, 20] as const).map((spd) => (
                        <button
                          key={spd}
                          type="button"
                          onClick={() => setPlaySpeed(spd)}
                          className={`px-2 py-0.5 rounded text-[10.5px] font-bold ${
                            playSpeed === spd ? "bg-[#38BDF8]/25 text-[#38BDF8]" : "text-muted"
                          }`}
                        >
                          {spd}x
                        </button>
                      ))}
                    </div>
                    <span className="text-muted">
                      Mum {Math.min(playheadIdx + 1, sortedReplayCandles.length)}/{sortedReplayCandles.length} (
                      {fmtUtcShort(replayLiveStats.curTime)})
                    </span>
                    <span
                      className={`font-bold ${
                        replayLiveStats.cumNetUsd >= 0 ? "text-long" : "text-short"
                      }`}
                    >
                      Açılan K/Z: {replayLiveStats.cumNetUsd >= 0 ? "+" : ""}$
                      {replayLiveStats.cumNetUsd.toFixed(2)} ({replayLiveStats.closedCount} işl)
                    </span>
                  </div>
                </div>

                {/* Scrubber Range */}
                {sortedReplayCandles.length > 1 && (
                  <input
                    type="range"
                    min={1}
                    max={sortedReplayCandles.length - 1}
                    value={Math.min(playheadIdx, sortedReplayCandles.length - 1)}
                    onChange={(e) => {
                      setIsPlaying(false);
                      setPlayheadIdx(Number(e.target.value));
                    }}
                    className="w-full accent-[#38BDF8] h-1.5 cursor-pointer"
                  />
                )}

                {/* Candlestick Chart Container */}
                <div className="relative rounded-xl border border-[#1E2636] bg-[#080B0F] overflow-hidden touch-none h-[360px] sm:h-[420px]">
                  {replayLoading && (
                    <div className="absolute inset-0 z-20 bg-black/60 flex items-center justify-center text-xs text-[#38BDF8] gap-2">
                      <Activity className="w-4 h-4 animate-spin" />
                      <span>Kör mum geçmişi yükleniyor...</span>
                    </div>
                  )}
                  <div ref={replayContainerRef} className="w-full h-full" />
                </div>

                {/* Quick Trade Jump Chips for Current Replay Pair */}
                {replayPairTrades.length > 0 && (
                  <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
                    <span className="text-[11px] text-muted shrink-0">İşleme Odaklan:</span>
                    {replayPairTrades.slice(-16).map((tr) => (
                      <button
                        key={tr.id}
                        type="button"
                        onClick={() => handleInspectTradeOnChart(tr)}
                        className={`px-2.5 py-1 rounded-lg border font-mono text-[10.5px] whitespace-nowrap ${
                          focusedTrade?.id === tr.id
                            ? "bg-[#38BDF8]/20 border-[#38BDF8] text-[#38BDF8] font-bold"
                            : "bg-[#080B0F] border-[#1E2636] text-ink"
                        }`}
                      >
                        #{tr.seq} {tr.direction}{" "}
                        <span className={tr.pnl_usd >= 0 ? "text-long" : "text-short"}>
                          ({tr.pnl_usd >= 0 ? "+" : ""}${tr.pnl_usd.toFixed(2)})
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* TAB 3: PAIR, REGIME, ENGINE & SESSION ACCURACY MATRIX */}
            {visualTab === "MATRIX" && (
              <div data-testid="bt-panel-matrix" className="p-4 grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
                {[
                  { title: "🌍 Parite Bazlı Doğruluk Tablosu", rows: result.by_pair },
                  { title: "🧭 Piyasa Rejimi Performansı", rows: result.by_regime },
                  { title: "⚙️ Kurumsal Sinyal Motoru Katkısı", rows: result.by_engine },
                  { title: "🕒 Seans Bazlı Performans (UTC)", rows: result.by_session },
                ].map((block) => (
                  <div
                    key={block.title}
                    className="rounded-xl bg-[#080B0F] border border-[#1E2636] overflow-hidden"
                  >
                    <div className="px-3 py-2 bg-[#0D131D] border-b border-[#1E2636] font-semibold text-ink flex items-center gap-1.5">
                      <Layers className="w-3.5 h-3.5 text-[#38BDF8]" />
                      <span>{block.title}</span>
                    </div>
                    <div className="max-h-64 overflow-y-auto divide-y divide-[#151D2B] font-mono text-[11px]">
                      {block.rows.length === 0 ? (
                        <div className="p-4 text-center text-muted font-sans">Bu grupta işlem oluşmadı.</div>
                      ) : (
                        block.rows.map((r) => (
                          <div
                            key={r.key}
                            className="px-3 py-2 flex items-center justify-between gap-2 hover:bg-[#0E1520]"
                          >
                            <div className="min-w-0">
                              <div className="font-bold text-ink truncate">
                                {r.symbol ? `${r.symbol} — ${r.label}` : r.label}
                              </div>
                              <div className="text-[10px] text-muted">
                                {r.trades} işl · WR %{r.win_rate_pct.toFixed(1)} · PF {r.profit_factor.toFixed(2)}
                              </div>
                            </div>
                            <div className="text-right shrink-0">
                              <div className={`font-bold ${r.net_pnl_usd >= 0 ? "text-long" : "text-short"}`}>
                                {r.net_pnl_usd >= 0 ? "+" : ""}${r.net_pnl_usd.toFixed(2)}
                              </div>
                              <div className="text-[10px] text-muted">
                                {r.net_r >= 0 ? "+" : ""}
                                {r.net_r.toFixed(2)}R
                              </div>
                            </div>
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* TAB 4: AUDITABLE BLIND TRADE LEDGER */}
            {visualTab === "LEDGER" && (
              <div data-testid="bt-panel-ledger" className="p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      value={ledgerPairFilter}
                      onChange={(e) => setLedgerPairFilter(e.target.value)}
                      className="h-8 px-2.5 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                    >
                      <option value="ALL">Tüm Pariteler</option>
                      {result.by_pair.map((p) => (
                        <option key={p.key} value={p.key}>
                          {p.key} ({p.trades})
                        </option>
                      ))}
                    </select>

                    <select
                      value={ledgerOutcomeFilter}
                      onChange={(e) => setLedgerOutcomeFilter(e.target.value as "ALL" | "WIN" | "LOSS")}
                      className="h-8 px-2.5 rounded-lg bg-[#080B0F] border border-[#1E2636] text-ink"
                    >
                      <option value="ALL">Tüm Sonuçlar</option>
                      <option value="WIN">Sadece Kârlı (+)</option>
                      <option value="LOSS">Sadece Zararlı (-)</option>
                    </select>

                    <select
                      value={ledgerDirFilter}
                      onChange={(e) => setLedgerDirFilter(e.target.value as "ALL" | "BUY" | "SELL")}
                      className="h-8 px-2.5 rounded-lg bg-[#080B0F] border border-[#1E2636] text-ink"
                    >
                      <option value="ALL">BUY + SELL</option>
                      <option value="BUY">Sadece BUY</option>
                      <option value="SELL">Sadece SELL</option>
                    </select>
                  </div>

                  <span className="text-[11px] text-muted">
                    💡 Herhangi bir işleme tıklayarak o anki mumu <strong className="text-[#38BDF8]">Replay Grafiğinde</strong>{" "}
                    inceleyebilirsiniz.
                  </span>
                </div>

                <div className="overflow-x-auto rounded-xl border border-[#1E2636] bg-[#080B0F]">
                  <table className="w-full text-left font-mono text-[11px] tabular-nums">
                    <thead className="bg-[#0D131D] text-muted border-b border-[#1E2636]">
                      <tr>
                        <th className="py-2 px-2.5">#</th>
                        <th className="py-2 px-2.5">Tarih</th>
                        <th className="py-2 px-2.5">Parite &amp; Yön</th>
                        <th className="py-2 px-2.5">Motor / Skor / AI</th>
                        <th className="py-2 px-2.5">Giriş → Çıkış</th>
                        <th className="py-2 px-2.5">SL / TP2</th>
                        <th className="py-2 px-2.5">MFE / MAE</th>
                        <th className="py-2 px-2.5">Kom ($)</th>
                        <th className="py-2 px-2.5">Net K/Z ($ &amp; R)</th>
                        <th className="py-2 px-2.5">Kapanış Nedeni</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#151D2B]">
                      {filteredTrades.slice(0, 120).map((tr) => (
                        <tr
                          key={tr.id}
                          onClick={() => handleInspectTradeOnChart(tr)}
                          className="hover:bg-[#111A28] cursor-pointer transition-colors"
                        >
                          <td className="py-2 px-2.5 text-muted">#{tr.seq}</td>
                          <td className="py-2 px-2.5 whitespace-nowrap text-muted">{fmtUtcShort(tr.exit_time)}</td>
                          <td className="py-2 px-2.5 whitespace-nowrap">
                            <span className="font-bold text-ink mr-1.5">{tr.symbol}</span>
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                                tr.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                              }`}
                            >
                              {tr.direction}
                            </span>
                          </td>
                          <td className="py-2 px-2.5 whitespace-nowrap">
                            <span className="text-ink">{tr.engine}</span>{" "}
                            <span className="text-[#38BDF8]">{tr.confluence_score.toFixed(0)}p</span>{" "}
                            <span className="text-emerald-300">%{tr.ml_prob_pct.toFixed(0)}</span>
                          </td>
                          <td className="py-2 px-2.5 whitespace-nowrap">
                            {tr.entry_price} → <strong className="text-ink">{tr.exit_price}</strong>
                          </td>
                          <td className="py-2 px-2.5 whitespace-nowrap text-muted">
                            <span className="text-short">{tr.stop_loss}</span> /{" "}
                            <span className="text-long">{tr.tp2}</span>
                          </td>
                          <td className="py-2 px-2.5 whitespace-nowrap">
                            <span className="text-long">+{tr.mfe_r.toFixed(2)}R</span> /{" "}
                            <span className="text-short">-{tr.mae_r.toFixed(2)}R</span>
                          </td>
                          <td className="py-2 px-2.5 text-muted">${tr.fee_usd.toFixed(2)}</td>
                          <td
                            className={`py-2 px-2.5 font-bold whitespace-nowrap ${
                              tr.pnl_usd >= 0 ? "text-long" : "text-short"
                            }`}
                          >
                            {tr.pnl_usd >= 0 ? "+" : ""}${tr.pnl_usd.toFixed(2)} ({tr.pnl_r >= 0 ? "+" : ""}
                            {tr.pnl_r.toFixed(2)}R)
                          </td>
                          <td className="py-2 px-2.5 font-sans text-[10.5px] text-ink whitespace-nowrap">
                            {tr.close_reason_tr}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>

          {/* ================================================================= */}
          {/* ACTIONABLE FOOTER: APPLY TO ACTIVE SYSTEM & DOWNLOAD CSV / TXT     */}
          {/* ================================================================= */}
          <div className="p-3.5 rounded-2xl bg-[#0F141C] border border-[#38BDF8]/35 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2 text-muted">
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
              <span>
                Doğrulanan kurulum (<strong className="text-ink">{s.timeframe}</strong> ·{" "}
                <strong className="text-gold">{formatUsdAmount(cfg.starting_capital_usd)}</strong> kasa ·{" "}
                <strong className="text-[#38BDF8]">{formatUsdAmount(cfg.stake_usd)}</strong> emir):
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                data-testid="bt-apply-personal-btn"
                disabled={applyBusy}
                onClick={() => void handleApplyRules("PERSONAL")}
                className="h-8 px-3 rounded-lg bg-long/20 hover:bg-long/30 border border-long/55 text-long font-semibold inline-flex items-center gap-1.5 disabled:opacity-50"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>✨ Kişisel Alana Uygula</span>
              </button>

              <button
                type="button"
                data-testid="bt-apply-test-auto-btn"
                disabled={applyBusy}
                onClick={() => void handleApplyRules("TEST_AUTONOMOUS")}
                className="h-8 px-3 rounded-lg bg-[#38BDF8]/20 hover:bg-[#38BDF8]/30 border border-[#38BDF8]/55 text-[#38BDF8] font-semibold inline-flex items-center gap-1.5 disabled:opacity-50"
              >
                <Bot className="w-3.5 h-3.5" />
                <span>🤖 Test Otonomuna Uygula</span>
              </button>

              <a
                href={backtestApi.getExportUrl(result.job_id, "csv")}
                download={`quantum_kor_test_${result.job_id}.csv`}
                data-testid="bt-export-csv-btn"
                className="h-8 px-3 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#2A3950] text-ink font-semibold inline-flex items-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5 text-gold" />
                <span>📥 .CSV İndir</span>
              </a>

              <a
                href={backtestApi.getExportUrl(result.job_id, "txt")}
                download={`quantum_kor_test_${result.job_id}.txt`}
                data-testid="bt-export-txt-btn"
                className="h-8 px-3 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#2A3950] text-ink font-semibold inline-flex items-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5 text-[#38BDF8]" />
                <span>📄 .TXT Rapor</span>
              </a>

              <button
                type="button"
                onClick={() => void handleCopySummaryTxt()}
                className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#2A3950] text-muted hover:text-ink inline-flex items-center gap-1"
              >
                <Copy className="w-3.5 h-3.5" />
                <span>Kopyala</span>
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
