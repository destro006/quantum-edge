"use client";

import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type LineData,
  type SeriesMarker,
  type Time,
  type WhitespaceData,
} from "lightweight-charts";
import { Eye, EyeOff, RefreshCw, X, Zap } from "lucide-react";
import type { EditableOrderLevels } from "@/components/personal/PersonalActionDock";
import {
  QuickChartTradePopover,
  type QuickChartOrderSubmission,
} from "@/components/personal/QuickChartTradePopover";
import {
  ChartSignalOverlay,
  ExpertMarketCommentaryStrip,
  type ActivePositionOverlaySetup,
  type DraftClickPlanOverlay,
  type OverlaySignalViewMode,
} from "@/components/ChartSignalOverlay";
import { MT5LotQuickBar } from "@/components/MT5LotQuickBar";
import { SignalHoverCard } from "@/components/SignalHoverCard";
import { barExtremes, buildSignalLayers, eliminatedSignalItems, findSignalNear, immutableSignalItems, sortMarkers, supertrendHoverRecords, supertrendSignalItems, type SignalItem } from "@/lib/signalMarkers";
import { SignalBadgePrimitive } from "@/components/SignalBadgePrimitive";
import { useCandleStyle, useShowEliminated, useShowLegacyMaster, useShowNfiSignals, useShowNovaSignals, useShowSupertrend } from "@/lib/chartStylePrefs";
import { useNovaSignals } from "@/lib/useNovaSignals";
import { NovaAndLegacyControls } from "@/components/NovaAndLegacyControls";
import { useEliminatedSignals } from "@/lib/useEliminatedSignals";
import { useSignalEngineLayer } from "@/lib/useSignalEngineLayer";
import { EngineToggles } from "@/components/EngineToggles";
import { readPersonalLastView, savePersonalLastView, type PersonalLastView } from "@/lib/personalLastView";
import { useSupertrendSignals } from "@/lib/useSupertrendSignals";
import { heikinAshiBar, toHeikinAshi, type OhlcBar } from "@/lib/heikinAshi";
import { ZonePrimitive } from "@/components/ZonePrimitive";
import {
  buildInstantClickedAiLevels,
  chartDeepApi,
  peekCachedMarketHistory,
  type ChartHistoryRangeKey,
  type ClickedChartAiLevelsResponse,
  type DeepMarketHistoryResponse,
  type ImmutableSignalRecord,
  type SignalsHistoryResponse,
} from "@/lib/chartDeepApi";
import { readCachedCandles, writeCachedCandles } from "@/lib/candleCache";
import type { Mt5MarginLeverage } from "@/lib/lots";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";
import type { PersonalChartMarker, PersonalConfig, PersonalSignalsResponse } from "@/lib/personalApi";
import type { ChartZoneOverlay } from "@/lib/types";
import { useDefaultBudgetUsd } from "@/lib/memberPrefs";

const TF_SEC: Record<string, number> = {
  "1m": 60,
  "5m": 300,
  "10m": 600,
  "15m": 900,
  "30m": 1800,
  "1h": 3600,
  "4h": 14400,
  "1d": 86400,
};

export const CHART_TIMEFRAME_PILLS: { id: string; label: string; title: string }[] = [
  { id: "1m", label: "1dk", title: "1 Dakikalık Mumlar" },
  { id: "5m", label: "5dk", title: "5 Dakikalık Mumlar" },
  { id: "10m", label: "10dk", title: "10 Dakikalık Mumlar (2×5dk Gerçek OHLCV)" },
  { id: "15m", label: "15dk", title: "15 Dakikalık Mumlar" },
  { id: "30m", label: "30dk", title: "30 Dakikalık Mumlar" },
  { id: "1h", label: "1sa", title: "1 Saatlik Mumlar" },
  { id: "4h", label: "4sa", title: "4 Saatlik Mumlar" },
  { id: "1d", label: "1gün", title: "1 Günlük Mumlar" },
];

const RANGE_PILLS: { key: ChartHistoryRangeKey; label: string; title: string }[] = [
  { key: "1G", label: "1G", title: "Son 24 Saat" },
  { key: "1H", label: "1H", title: "1 Haftalık Derin Mum & Sinyal Geçmişi" },
  { key: "1A", label: "1A", title: "1 Aylık Derin Mum & Sinyal Geçmişi" },
  { key: "3A", label: "3A", title: "3 Aylık Derin Mum & Sinyal Geçmişi" },
];

type OscKey = "rsi" | "macd" | "stoch_rsi" | "atr";

export function sanitizeSeriesAsc<T extends { time: unknown }>(
  rows: readonly T[] | null | undefined,
  valueKeys: (keyof T)[],
  allowOptionalValueKey?: keyof T,
): T[] {
  if (!Array.isArray(rows) || rows.length === 0) return [];
  const valid: T[] = [];
  for (const row of rows) {
    if (!row || typeof row !== "object") continue;
    const tNum = Number(row.time);
    if (!Number.isFinite(tNum) || tNum <= 0) continue;
    let ok = true;
    for (const vk of valueKeys) {
      if (!isFiniteNum(Number(row[vk]))) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    if (allowOptionalValueKey !== undefined && row[allowOptionalValueKey] !== undefined) {
      if (!isFiniteNum(Number(row[allowOptionalValueKey]))) continue;
    }
    valid.push({ ...row, time: tNum as unknown as T["time"] });
  }
  valid.sort((a, b) => Number(a.time) - Number(b.time));
  const dedup: T[] = [];
  for (const item of valid) {
    const tCur = Number(item.time);
    if (dedup.length > 0 && Number(dedup[dedup.length - 1].time) === tCur) {
      dedup[dedup.length - 1] = item;
    } else {
      dedup.push(item);
    }
  }
  return dedup;
}

function sanitizeMarkersAsc(markers: SeriesMarker<Time>[]): SeriesMarker<Time>[] {
  if (!Array.isArray(markers) || markers.length === 0) return [];
  return sortMarkers(
    markers.filter((m) => m && Number.isFinite(Number(m.time)) && Number(m.time) > 0)
  );
}

function fmtSignalTsTr(sec: number): string {
  try {
    return new Date(sec * 1000).toLocaleString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

export const PersonalChart = memo(function PersonalChart({
  data,
  config,
  liveTick,
  extraTestMarkers = [],
  editableLevels = null,
  lotSize = 0.01,
  tradeAmountUsd,
  balanceUsd = 100,
  usedMarginUsd = 0,
  mt5MarginLeverage = 200,
  ordering = false,
  workspaceScope = "PERSONAL",
  liveBrokerConnected = false,
  activeTimeframe,
  onSelectSymbol,
  onSelectTimeframe,
  onLotChange,
  onTradeAmountUsdChange,
  onLevelsChange,
  onExecuteSide,
  onQuickChartOrder,
  onFlashToast,
  view,
}: {
  /** Which chart strips are shown (Personal "Görünüm" menu); undefined = everything */
  view?: { chartToolbar: boolean; signalStats: boolean; commentary: boolean; lotBar: boolean };
  data: PersonalSignalsResponse | null;
  config: PersonalConfig;
  liveTick?: { price: number; bid: number; ask: number; timestamp: number } | null;
  extraTestMarkers?: { time: number; direction: "BUY" | "SELL"; pnl_r: number; outcome: string }[];
  editableLevels?: EditableOrderLevels | null;
  lotSize?: number;
  tradeAmountUsd?: number;
  balanceUsd?: number;
  usedMarginUsd?: number;
  mt5MarginLeverage?: Mt5MarginLeverage;
  ordering?: boolean;
  workspaceScope?: "PERSONAL" | "TEST";
  liveBrokerConnected?: boolean;
  activeTimeframe?: string;
  onSelectSymbol?: (sym: string) => void;
  onSelectTimeframe?: (tf: string) => void;
  onLotChange?: (nextLot: number) => void;
  onTradeAmountUsdChange?: (nextUsd: number) => void;
  onLevelsChange?: (lv: EditableOrderLevels | null) => void;
  onExecuteSide?: (side: "BUY" | "SELL", lotSize?: number, budgetUsd?: number) => void;
  onQuickChartOrder?: (order: QuickChartOrderSubmission) => Promise<void> | void;
  onFlashToast?: (msg: string, tone?: "ok" | "err") => void;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasBoxRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const stUpRef = useRef<ISeriesApi<"Line"> | null>(null);
  const stDownRef = useRef<ISeriesApi<"Line"> | null>(null);
  const rsiUpRef = useRef<ISeriesApi<"Line"> | null>(null);
  const rsiLoRef = useRef<ISeriesApi<"Line"> | null>(null);
  const customLinesRef = useRef<Map<string, ISeriesApi<"Line">>>(new Map());
  const zonePrimitiveRef = useRef<ZonePrimitive | null>(null);
  const badgePrimitiveRef = useRef<SignalBadgePrimitive | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);
  const clickedLinesRef = useRef<IPriceLine[]>([]);

  const oscWrapRef = useRef<HTMLDivElement | null>(null);
  const oscChartRef = useRef<IChartApi | null>(null);
  const oscLineARef = useRef<ISeriesApi<"Line"> | null>(null);
  const oscLineBRef = useRef<ISeriesApi<"Line"> | null>(null);
  const oscHistRef = useRef<ISeriesApi<"Histogram"> | null>(null);

  const lastBarRef = useRef<{ time: number; open: number; high: number; low: number; close: number } | null>(null);
  const lastKeyRef = useRef<string>("");
  const tickRafRef = useRef<number | null>(null);
  // Heikin Ashi display: HA of the bar before the forming one (seeds the live update) and of the forming one
  const defaultUsd = useDefaultBudgetUsd();
  const stakeUsd = Math.max(1, tradeAmountUsd ?? defaultUsd);
  const [candleStyle, setCandleStyle] = useCandleStyle();
  const isHa = candleStyle === "HEIKIN_ASHI";
  const [showSupertrend, setShowSupertrend] = useShowSupertrend();
  const haPrevRef = useRef<OhlcBar | null>(null);
  const haLastRef = useRef<OhlcBar | null>(null);

  // Deep History (`1G / 1H / 1A / 3A`) + Immutable Non-Repainting Signals State
  // Personal opens on the history range used last on this device
  // (restored after mount, so the first render matches the server render)
  const [rangeKey, setRangeKey] = useState<ChartHistoryRangeKey>("1H");
  // Target of the restore; nothing is saved until the screen shows it
  const pendingRangeRef = useRef<ChartHistoryRangeKey | null | undefined>(undefined);
  useEffect(() => {
    if (workspaceScope !== "PERSONAL") return;
    if (pendingRangeRef.current === undefined) {
      const saved = readPersonalLastView().range;
      pendingRangeRef.current = saved;
      setRangeKey(saved);
    }
  }, [workspaceScope]);
  useEffect(() => {
    if (workspaceScope !== "PERSONAL") return;
    const pending = pendingRangeRef.current;
    if (pending === undefined) return;
    if (pending !== null) {
      if (rangeKey !== pending && rangeKey === "1H") return; // first render's default still on screen
      pendingRangeRef.current = null;
    }
    savePersonalLastView({ range: rangeKey as PersonalLastView["range"] });
  }, [rangeKey, workspaceScope]);
  // NFI past signals: off by default (see useShowNfiSignals); Supertrend 4h signals are the default view
  const [showImmutableSignals, setShowImmutableSignals] = useShowNfiSignals(
    workspaceScope === "PERSONAL" ? "PERSONAL" : "PRO",
  );
  const [overlayViewMode, setOverlayViewMode] = useState<OverlaySignalViewMode>("ALL_SIGNALS");
  const [deepHistory, setDeepHistory] = useState<DeepMarketHistoryResponse | null>(null);
  const [immutablePack, setImmutablePack] = useState<SignalsHistoryResponse | null>(null);
  const [signalHistoryError, setSignalHistoryError] = useState(false);
  const [historyLoading, setHistoryLoading] = useState<boolean>(false);
  const [usingCachedCandles, setUsingCachedCandles] = useState<boolean>(false);
  const [hoveredImmutable, setHoveredImmutable] = useState<ImmutableSignalRecord | null>(null);
  const [hoveredLegacyMarker, setHoveredLegacyMarker] = useState<PersonalChartMarker | null>(null);

  // Single-Click AI TP/SL & Double-Click Quick Trade Popover State
  const [clickedAiPack, setClickedAiPack] = useState<ClickedChartAiLevelsResponse | null>(null);
  const [clickPlanModeEnabled, setClickPlanModeEnabled] = useState<boolean>(() => workspaceScope === "PERSONAL");
  const [quickPopover, setQuickPopover] = useState<{ open: boolean; x: number; y: number }>({
    open: false,
    x: 120,
    y: 120,
  });
  const pointerDownRef = useRef<{ x: number; y: number; ts: number } | null>(null);
  const lastTapRef = useRef<{ ts: number; x: number; y: number; price: number } | null>(null);

  const [countdown, setCountdown] = useState<string>("00:00");
  const [activeOscTab, setActiveOscTab] = useState<OscKey>("stoch_rsi");

  const sym = data?.symbol || config.default_symbol || "XAUUSD";
  const tf = activeTimeframe || data?.timeframe || config.default_timeframe || "5m";
  const scopeKey = workspaceScope === "PERSONAL" ? "PERSONAL" : "PRO";
  const [novaOn, setNovaOn] = useShowNovaSignals(scopeKey);
  const [legacyMasterOn, setLegacyMasterOn] = useShowLegacyMaster(scopeKey);
  const novaLayer = useNovaSignals(sym, tf, rangeKey, novaOn);
  const stPack = useSupertrendSignals(sym, legacyMasterOn && showSupertrend);
  const stUnsupported = stPack?.supported === false || (!sym.includes("/") && !sym.toUpperCase().endsWith("USDT"));
  const stHoverRef = useRef<ImmutableSignalRecord[]>([]);
  const engineLayer = useSignalEngineLayer(
    sym,
    workspaceScope === "PERSONAL" ? "PERSONAL" : "PRO",
    rangeKey,
    tf,
    legacyMasterOn,
  );
  stHoverRef.current = [
    ...novaLayer.hoverRecords,
    ...(legacyMasterOn && showSupertrend && stPack?.supported ? supertrendHoverRecords(stPack.signals, stPack.symbol) : []),
    ...(legacyMasterOn ? engineLayer.hoverRecords : []),
  ];
  // Grey "Elendi" badges: what the NFI guards blocked in this window and what happened afterwards
  const [showEliminated, setShowEliminated] = useShowEliminated(workspaceScope === "PERSONAL" ? "PERSONAL" : "PRO");
  const elimPack = useEliminatedSignals(sym, tf, rangeKey, legacyMasterOn && showEliminated);
  const dec = data?.decimals ?? 2;
  const bid = liveTick?.bid ?? data?.tick?.bid;
  const ask = liveTick?.ask ?? data?.tick?.ask;
  const curLivePrice = liveTick?.price ?? data?.tick?.price ?? 0;

  useEffect(() => {
    setClickPlanModeEnabled(workspaceScope === "PERSONAL");
  }, [workspaceScope]);

  // Clear clicked draft when symbol changes or ESC is pressed
  useEffect(() => {
    setClickedAiPack(null);
    setQuickPopover((p) => ({ ...p, open: false }));
  }, [sym]);

  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        setClickedAiPack(null);
        setQuickPopover((p) => ({ ...p, open: false }));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const needPersonalLegacyNfi = legacyMasterOn && showImmutableSignals;

  // Fetch Deep OHLCV (LRU-cached for 0ms timeframe switching) + optional Legacy NFI Ledger
  useEffect(() => {
    let alive = true;
    let fetching = false;
    const cachedHist = peekCachedMarketHistory(sym, tf, rangeKey);
    setDeepHistory(cachedHist);
    setHistoryLoading(!cachedHist && rangeKey !== "1G");
    if (!needPersonalLegacyNfi) {
      setImmutablePack(null);
      setSignalHistoryError(false);
    }
    const sigMode = workspaceScope === "TEST" ? "PRO" : "PERSONAL";
    const refresh = async () => {
      if (!alive || fetching || document.visibilityState === "hidden") return;
      fetching = true;
      try {
        const [historyResult, signalsResult] = await Promise.allSettled([
          rangeKey === "1G" ? Promise.resolve(null) : chartDeepApi.getMarketHistory(sym, tf, rangeKey),
          needPersonalLegacyNfi ? chartDeepApi.getSignalsHistory(sym, tf, rangeKey, sigMode) : Promise.resolve(null),
        ]);
        if (!alive) return;
        if (historyResult.status === "fulfilled") setDeepHistory(historyResult.value);
        if (needPersonalLegacyNfi) {
          if (signalsResult.status === "fulfilled" && signalsResult.value) {
            setImmutablePack(signalsResult.value);
            setSignalHistoryError(Boolean(signalsResult.value.warning));
          } else if (signalsResult.status === "rejected") {
            setSignalHistoryError(true);
          }
        }
      } finally {
        fetching = false;
        if (alive) setHistoryLoading(false);
      }
    };
    const onVisible = () => { if (document.visibilityState === "visible") void refresh(); };
    void refresh();
    const timer = window.setInterval(() => void refresh(), 30_000);
    window.addEventListener("focus", onVisible);
    window.addEventListener("visibilitychange", onVisible);

    return () => {
      alive = false;
      window.clearInterval(timer);
      window.removeEventListener("focus", onVisible);
      window.removeEventListener("visibilitychange", onVisible);
    };
  }, [sym, tf, rangeKey, workspaceScope, needPersonalLegacyNfi]);

  const immutableByTime = useMemo(() => {
    const m = new Map<number, ImmutableSignalRecord>();
    for (const s of immutablePack?.signals ?? []) {
      m.set(s.bar_ts, s);
    }
    return m;
  }, [immutablePack?.signals]);
  const immutableByTimeRef = useRef(immutableByTime);
  const tfRef = useRef<string>(tf);
  tfRef.current = tf;
  immutableByTimeRef.current = immutableByTime;

  const legacyMarkerByTime = useMemo(() => {
    const map = new Map<number, PersonalChartMarker>();
    for (const m of data?.markers ?? []) {
      map.set(m.trigger_time, m);
    }
    return map;
  }, [data?.markers]);
  const legacyMarkerByTimeRef = useRef(legacyMarkerByTime);
  legacyMarkerByTimeRef.current = legacyMarkerByTime;

  const enabledOscillators = useMemo<OscKey[]>(() => {
    const osc = data?.overlays?.oscillators;
    const list: OscKey[] = [];
    if (osc?.rsi?.enabled) list.push("rsi");
    if (osc?.macd?.enabled) list.push("macd");
    if (osc?.stoch_rsi?.enabled || config.show_stoch_rsi) list.push("stoch_rsi");
    if (osc?.atr?.enabled) list.push("atr");
    return list;
  }, [data?.overlays?.oscillators, config.show_stoch_rsi]);

  const effectiveOsc: OscKey | null = useMemo(() => {
    if (enabledOscillators.length === 0) return null;
    return enabledOscillators.includes(activeOscTab) ? activeOscTab : enabledOscillators[0];
  }, [enabledOscillators, activeOscTab]);

  // Candle countdown timer
  useEffect(() => {
    const step = TF_SEC[tf] ?? 300;
    const updateClock = () => {
      const nowSec = Math.floor(Date.now() / 1000);
      const rem = step - (nowSec % step);
      const hh = Math.floor(rem / 3600);
      const mm = String(Math.floor((rem % 3600) / 60)).padStart(2, "0");
      const ss = String(rem % 60).padStart(2, "0");
      setCountdown(hh > 0 ? `${hh}:${mm}:${ss}` : `${mm}:${ss}`);
    };
    updateClock();
    const id = setInterval(updateClock, 1000);
    return () => clearInterval(id);
  }, [tf]);

  // Main Lightweight Charts setup
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#080B0F" },
        textColor: "#8B98A9",
        fontFamily: '"JetBrains Mono", Consolas, monospace',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(30, 39, 51, 0.32)" },
        horzLines: { color: "rgba(30, 39, 51, 0.32)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: "#D4A84B", width: 1, style: LineStyle.Dashed },
        horzLine: { color: "#D4A84B", width: 1, style: LineStyle.Dashed },
      },
      rightPriceScale: {
        borderColor: "#1E2733",
        scaleMargins: { top: 0.08, bottom: 0.1 },
      },
      timeScale: {
        borderColor: "#1E2733",
        timeVisible: true,
        secondsVisible: false,
      },
      handleScale: { pinch: true },
      autoSize: true,
    });

    const cs = chart.addCandlestickSeries({
      upColor: "#00C896",
      downColor: "#F2495C",
      borderVisible: false,
      wickUpColor: "#00C896",
      wickDownColor: "#F2495C",
    });

    const zp = new ZonePrimitive();
    cs.attachPrimitive(zp);
    const badges = new SignalBadgePrimitive();
    cs.attachPrimitive(badges);
    badgePrimitiveRef.current = badges;

    const stUp = chart.addLineSeries({ color: "#00C896", lineWidth: 2, priceLineVisible: false, lastValueVisible: false });
    const stDown = chart.addLineSeries({ color: "#F2495C", lineWidth: 2, priceLineVisible: false, lastValueVisible: false });
    const rsiUp = chart.addLineSeries({
      color: "rgba(56, 189, 248, 0.55)",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    const rsiLo = chart.addLineSeries({
      color: "rgba(56, 189, 248, 0.55)",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chart.subscribeCrosshairMove((param) => {
      if (!param.time || typeof param.time !== "number") {
        setHoveredImmutable(null);
        setHoveredLegacyMarker(null);
        return;
      }
      const imm =
        immutableByTimeRef.current.get(param.time) ??
        findSignalNear(Array.from(immutableByTimeRef.current.values()), param.time, tfRef.current) ??
        findSignalNear(stHoverRef.current, param.time, tfRef.current);
      setHoveredImmutable(imm);
      setHoveredLegacyMarker(imm ? null : legacyMarkerByTimeRef.current.get(param.time) ?? null);
    });

    chartRef.current = chart;
    candleRef.current = cs;
    zonePrimitiveRef.current = zp;
    stUpRef.current = stUp;
    stDownRef.current = stDown;
    rsiUpRef.current = rsiUp;
    rsiLoRef.current = rsiLo;
    const customMap = customLinesRef.current;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        const h = Math.floor(entry.contentRect.height);
        if (w > 0 && h > 0) {
          chart.applyOptions({ width: w, height: h });
        }
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      customMap.clear();
      clickedLinesRef.current = [];
      priceLinesRef.current = [];
      chart.remove();
      chartRef.current = null;
    };
  }, []);

  // Lower Oscillator Sub-Pane
  useEffect(() => {
    const el = oscWrapRef.current;
    if (!effectiveOsc || !el) {
      if (oscChartRef.current) {
        oscChartRef.current.remove();
        oscChartRef.current = null;
      }
      return;
    }
    const oc = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#0B1017" },
        textColor: "#8B98A9",
        fontFamily: '"JetBrains Mono", Consolas, monospace',
        fontSize: 10,
      },
      grid: {
        vertLines: { color: "rgba(30, 39, 51, 0.25)" },
        horzLines: { color: "rgba(30, 39, 51, 0.25)" },
      },
      rightPriceScale: { borderColor: "#1E2733" },
      timeScale: { borderColor: "#1E2733", visible: false },
      autoSize: true,
    });

    const hist = oc.addHistogramSeries({ priceLineVisible: false, lastValueVisible: false });
    const lineA = oc.addLineSeries({ color: "#38BDF8", lineWidth: 1, priceLineVisible: false });
    const lineB = oc.addLineSeries({ color: "#F59E0B", lineWidth: 1, priceLineVisible: false });

    oscChartRef.current = oc;
    oscHistRef.current = hist;
    oscLineARef.current = lineA;
    oscLineBRef.current = lineB;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        const h = Math.floor(entry.contentRect.height);
        if (w > 0 && h > 0) oc.applyOptions({ width: w, height: h });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      oc.remove();
      oscChartRef.current = null;
    };
  }, [effectiveOsc]);

  // Render candles (`1G` live data or `1H / 1A / 3A` deep history), overlays & immutable non-repainting markers
  useEffect(() => {
    const cs = candleRef.current;
    const chart = chartRef.current;
    if (!cs || !chart) return;

    if (!data || data.candles.length === 0) {
      const cachedBars = sanitizeSeriesAsc(readCachedCandles(sym, tf), ["open", "high", "low", "close"]);
      if (cachedBars.length > 0) {
        cs.applyOptions({
          priceFormat: {
            type: "price",
            precision: dec,
            minMove: Number((1 / Math.pow(10, Math.min(dec, 5))).toFixed(Math.min(dec, 5))),
          },
        });
        const cachedShown = sanitizeSeriesAsc(
          isHa ? toHeikinAshi(cachedBars) : cachedBars,
          ["open", "high", "low", "close"]
        );
        if (cachedShown.length === 0) {
          setUsingCachedCandles(false);
          return;
        }
        try {
          cs.setData(
            cachedShown.map((c) => ({
              time: c.time as unknown as Time,
              open: c.open,
              high: c.high,
              low: c.low,
              close: c.close,
            }))
          );
        } catch {
          // ignore malformed cache bar
        }
        haPrevRef.current = isHa && cachedShown.length > 1 ? cachedShown[cachedShown.length - 2] : null;
        haLastRef.current = isHa ? cachedShown[cachedShown.length - 1] : null;
        const cTail = cachedBars[cachedBars.length - 1];
        lastBarRef.current = {
          time: cTail.time,
          open: cTail.open,
          high: cTail.high,
          low: cTail.low,
          close: cTail.close,
        };
        const cacheKey = `cached:${sym}:${tf}`;
        if (lastKeyRef.current !== cacheKey) {
          lastKeyRef.current = cacheKey;
          chart.timeScale().fitContent();
        }
        setUsingCachedCandles(true);
      } else {
        setUsingCachedCandles(false);
      }
      return;
    }

    setUsingCachedCandles(false);
    writeCachedCandles(data.symbol, data.timeframe, data.candles);

    const useDeep = rangeKey !== "1G" && deepHistory && deepHistory.symbol === data.symbol && deepHistory.candles.length > 0;
    const rawSourceCandles: readonly OhlcBar[] = useDeep ? deepHistory.candles : data.candles;
    const sourceCandles = sanitizeSeriesAsc(rawSourceCandles, ["open", "high", "low", "close"]);
    if (sourceCandles.length === 0) return;

    const key = `${data.symbol}:${data.timeframe}:${rangeKey}:${useDeep ? deepHistory.effective_timeframe : "live"}`;
    const isNew = lastKeyRef.current !== key;

    cs.applyOptions({
      priceFormat: {
        type: "price",
        precision: dec,
        minMove: Number((1 / Math.pow(10, Math.min(dec, 5))).toFixed(Math.min(dec, 5))),
      },
    });

    const shownCandles: OhlcBar[] = sanitizeSeriesAsc(
      isHa ? toHeikinAshi(sourceCandles) : sourceCandles,
      ["open", "high", "low", "close"]
    );
    if (shownCandles.length === 0) return;
    haPrevRef.current = isHa && shownCandles.length > 1 ? shownCandles[shownCandles.length - 2] : null;
    haLastRef.current = isHa ? shownCandles[shownCandles.length - 1] : null;
    const candleData = shownCandles.map((c) => ({
      time: c.time as unknown as Time,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }));
    try {
      cs.setData(candleData);
    } catch {
      return;
    }
    const tail = sourceCandles[sourceCandles.length - 1];
    lastBarRef.current = { time: tail.time, open: tail.open, high: tail.high, low: tail.low, close: tail.close };

    // 100% Honest Non-Repainting Historical BUY/SELL Markers (`TP_HIT` = ✅, `SL_HIT` = ❌ kept permanently!)
    const markers: SeriesMarker<Time>[] = [];
    let signalItems: SignalItem[] = [...novaLayer.items];
    if (legacyMasterOn) {
      if (showImmutableSignals && immutablePack && immutablePack.symbol === data.symbol && immutablePack.signals.length > 0) {
        signalItems = [...signalItems, ...immutableSignalItems(immutablePack.signals)];
      } else if (showImmutableSignals && (config.show_buy_sell_signals ?? config.show_past_markers)) {
        signalItems = [
          ...signalItems,
          ...data.markers.map((m) => ({
            time: m.trigger_time,
            direction: m.direction,
            outcomeText: m.status === "SL_HIT" ? " ❌ (SL)" : " ✅",
          })),
        ];
      }
      if (showSupertrend && stPack?.supported && stPack.symbol === data.symbol) {
        signalItems = [...signalItems, ...supertrendSignalItems(stPack.signals)];
      }
      signalItems = [...signalItems, ...engineLayer.items(data.symbol)];
      if (showEliminated && elimPack && elimPack.symbol === data.symbol) {
        signalItems = [...signalItems, ...eliminatedSignalItems(elimPack.eliminated)];
      }
    }
    const layers = buildSignalLayers(signalItems, barExtremes(shownCandles));
    markers.push(...layers.markers);
    badgePrimitiveRef.current?.setBadges(layers.badges);

    for (const tm of extraTestMarkers) {
      markers.push({
        time: tm.time as unknown as Time,
        position: tm.direction === "BUY" ? "belowBar" : "aboveBar",
        color: "#D4A84B",
        shape: "circle",
        text: `Test ${tm.direction}`,
      });
    }
    // Every historical BUY / SELL signal is a native marker (glued to its bar, never culled on collision);
    // the overlay only draws the live / forming setup boxes.
    try {
      cs.setMarkers(sanitizeMarkersAsc(markers));
    } catch {
      // ignore invalid marker sequence
    }

    // Overlays on 1G view (or when timeframe resolution was not coarsened)
    const overlaysCompatible = !useDeep || deepHistory.effective_timeframe === data.timeframe;
    try {
      if (overlaysCompatible && config.show_supertrend && data.overlays?.supertrend?.length) {
        const stPts = sanitizeSeriesAsc(data.overlays.supertrend, ["value"]);
        stUpRef.current?.setData(
          sanitizeSeriesAsc(
            stPts.map((p): LineData<Time> | WhitespaceData<Time> =>
              p.trend === "UP" ? { time: p.time as unknown as Time, value: p.value } : { time: p.time as unknown as Time }
            ),
            [],
            "value" as never
          )
        );
        stDownRef.current?.setData(
          sanitizeSeriesAsc(
            stPts.map((p): LineData<Time> | WhitespaceData<Time> =>
              p.trend === "DOWN" ? { time: p.time as unknown as Time, value: p.value } : { time: p.time as unknown as Time }
            ),
            [],
            "value" as never
          )
        );
      } else {
        stUpRef.current?.setData([]);
        stDownRef.current?.setData([]);
      }

      if (overlaysCompatible && config.show_rsi_bands && data.overlays?.rsi_upper?.length) {
        rsiUpRef.current?.setData(
          sanitizeSeriesAsc(
            data.overlays.rsi_upper.map((p) => ({ time: p.time as unknown as Time, value: p.value })),
            ["value"]
          )
        );
        rsiLoRef.current?.setData(
          sanitizeSeriesAsc(
            (data.overlays.rsi_lower ?? []).map((p) => ({ time: p.time as unknown as Time, value: p.value })),
            ["value"]
          )
        );
      } else {
        rsiUpRef.current?.setData([]);
        rsiLoRef.current?.setData([]);
      }
    } catch {
      // ignore malformed overlay series
    }

    const customLines = overlaysCompatible ? data.overlays?.custom_lines ?? [] : [];
    const activeIds = new Set(customLines.map((l) => l.id));
    for (const [id, series] of Array.from(customLinesRef.current.entries())) {
      if (!activeIds.has(id)) {
        try {
          chart.removeSeries(series);
        } catch {
          // ignore
        }
        customLinesRef.current.delete(id);
      }
    }
    for (const line of customLines) {
      let s = customLinesRef.current.get(line.id);
      const lStyle =
        line.line_style === "dashed"
          ? LineStyle.Dashed
          : line.line_style === "dotted"
          ? LineStyle.Dotted
          : LineStyle.Solid;
      if (!s) {
        s = chart.addLineSeries({
          color: line.color,
          lineWidth: 1,
          lineStyle: lStyle,
          priceLineVisible: false,
          lastValueVisible: false,
        });
        customLinesRef.current.set(line.id, s);
      } else {
        s.applyOptions({ color: line.color, lineStyle: lStyle });
      }
      try {
        s.setData(
          sanitizeSeriesAsc(
            (line.points ?? []).map((p) => ({ time: p.time as unknown as Time, value: p.value })),
            ["value"]
          )
        );
      } catch {
        // ignore malformed custom line points
      }
    }

    const zones = (overlaysCompatible ? data.overlays?.smc_zones ?? [] : []) as unknown as ChartZoneOverlay[];
    zonePrimitiveRef.current?.setZones(zones);

    if (effectiveOsc && oscLineARef.current && oscLineBRef.current && oscHistRef.current) {
      const osc = data.overlays?.oscillators;
      try {
        if (effectiveOsc === "rsi" && osc?.rsi?.points?.length) {
          oscHistRef.current.setData([]);
          oscLineARef.current.setData(
            sanitizeSeriesAsc(
              osc.rsi.points.map((p) => ({ time: p.time as unknown as Time, value: p.value })),
              ["value"]
            )
          );
          oscLineBRef.current.setData([]);
        } else if (effectiveOsc === "macd" && osc?.macd?.points?.length) {
          const macdValid = sanitizeSeriesAsc(osc.macd.points, ["hist", "macd", "signal"]);
          oscHistRef.current.setData(
            macdValid.map((p) => ({
              time: p.time as unknown as Time,
              value: p.hist,
              color: p.hist >= 0 ? "rgba(0, 200, 150, 0.55)" : "rgba(242, 73, 92, 0.55)",
            }))
          );
          oscLineARef.current.setData(macdValid.map((p) => ({ time: p.time as unknown as Time, value: p.macd })));
          oscLineBRef.current.setData(macdValid.map((p) => ({ time: p.time as unknown as Time, value: p.signal })));
        } else if (effectiveOsc === "atr" && osc?.atr?.points?.length) {
          oscHistRef.current.setData([]);
          oscLineARef.current.setData(
            sanitizeSeriesAsc(
              osc.atr.points.map((p) => ({ time: p.time as unknown as Time, value: p.value })),
              ["value"]
            )
          );
          oscLineBRef.current.setData([]);
        } else if (data.overlays?.stoch_rsi?.length) {
          const stochValid = sanitizeSeriesAsc(data.overlays.stoch_rsi, ["k", "d"]);
          oscHistRef.current.setData([]);
          oscLineARef.current.setData(stochValid.map((p) => ({ time: p.time as unknown as Time, value: p.k })));
          oscLineBRef.current.setData(stochValid.map((p) => ({ time: p.time as unknown as Time, value: p.d })));
        }
      } catch {
        // ignore malformed oscillator bars
      }
    }

    // Standard ActionDock TP/SL lines (suppressed when `clickedAiPack` is actively drawn so lines stay crisp)
    for (const pl of priceLinesRef.current) {
      try {
        cs.removePriceLine(pl);
      } catch {
        // ignore
      }
    }
    priceLinesRef.current = [];

    if (!clickedAiPack && config.show_tp_sl_lines && (editableLevels || data.active_signal)) {
      const lvSrc = editableLevels
        ? editableLevels
        : {
            entry: data.active_signal!.entry_price,
            sl: data.active_signal!.sl_price,
            tp1: data.active_signal!.tp1_price,
            tp2: data.active_signal!.tp2_price,
          };
      const defs = [
        { price: lvSrc.entry, color: "#E6EDF3", title: "Giriş", style: LineStyle.Solid },
        { price: lvSrc.sl, color: "#F2495C", title: "SL", style: LineStyle.Dashed },
        { price: lvSrc.tp1, color: "#00C896", title: "TP1", style: LineStyle.Dashed },
        { price: lvSrc.tp2, color: "#00C896", title: "TP2", style: LineStyle.Dashed },
      ];
      for (const lv of defs) {
        if (Number.isFinite(lv.price) && lv.price > 0) {
          priceLinesRef.current.push(
            cs.createPriceLine({
              price: lv.price,
              color: lv.color,
              lineWidth: 1,
              lineStyle: lv.style,
              axisLabelVisible: true,
              title: lv.title,
            })
          );
        }
      }
    }

    if (isNew) {
      lastKeyRef.current = key;
      chart.timeScale().fitContent();
    }
  }, [
    data,
    config,
    dec,
    rangeKey,
    deepHistory,
    showImmutableSignals,
    immutablePack,
    extraTestMarkers,
    editableLevels,
    clickedAiPack,
    effectiveOsc,
    isHa,
    showSupertrend,
    novaOn,
    novaLayer.items,
    legacyMasterOn,
    stPack,
    showEliminated,
    elimPack,
    engineLayer.version,
  ]);

  // Draw Single-Click / Double-Click AI Structural `Giriş / SL / TP1 / TP2` Price Lines
  useEffect(() => {
    const cs = candleRef.current;
    if (!cs) return;
    for (const ln of clickedLinesRef.current) {
      try {
        cs.removePriceLine(ln);
      } catch {
        // ignore
      }
    }
    clickedLinesRef.current = [];

    if (!clickedAiPack) return;
    const act = clickedAiPack.active;
    if (!act || !isFiniteNum(act.entry_price) || act.entry_price <= 0) return;
    try {
      clickedLinesRef.current.push(
        cs.createPriceLine({
          price: act.entry_price,
          color: "#38BDF8",
          lineWidth: 2,
          lineStyle: LineStyle.Solid,
          axisLabelVisible: true,
          title: `🎯 Giriş (${act.direction}): ${fmtFixed(act.entry_price, dec)}`,
        })
      );
      if (isFiniteNum(act.sl_price) && act.sl_price > 0) {
        clickedLinesRef.current.push(
          cs.createPriceLine({
            price: act.sl_price,
            color: "#F2495C",
            lineWidth: 2,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: true,
            title: `🛑 AI SL (-$${fmtFixed(act.risk_usd, 2, "0.00")} · -1.0R)`,
          })
        );
      }
      if (isFiniteNum(act.tp1_price) && act.tp1_price > 0) {
        clickedLinesRef.current.push(
          cs.createPriceLine({
            price: act.tp1_price,
            color: "#00C896",
            lineWidth: 1,
            lineStyle: LineStyle.Dotted,
            axisLabelVisible: true,
            title: `🎯 AI TP1 (+$${fmtFixed(act.tp1_profit_usd, 2, "0.00")} · +${act.tp1_rr ?? 0}R)`,
          })
        );
      }
      if (isFiniteNum(act.tp2_price) && act.tp2_price > 0) {
        clickedLinesRef.current.push(
          cs.createPriceLine({
            price: act.tp2_price,
            color: "#10B981",
            lineWidth: 2,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: true,
            title: `🚀 AI TP2 (+$${fmtFixed(act.tp2_profit_usd, 2, "0.00")} · +${act.net_rr ?? 0}R)`,
          })
        );
      }
    } catch {
      // ignore unmount/priceLine errors
    }
  }, [clickedAiPack, dec]);

  // 60fps imperative live candle update
  useEffect(() => {
    const cs = candleRef.current;
    const base = lastBarRef.current;
    if (!cs || !base || !liveTick || !isFiniteNum(liveTick.price) || liveTick.price <= 0 || !data) return;
    const effTf = rangeKey !== "1G" && deepHistory ? deepHistory.effective_timeframe : data.timeframe;
    const step = TF_SEC[effTf] ?? 300;
    const tickTs = Math.floor((liveTick.timestamp || Math.floor(Date.now() / 1000)) / step) * step;
    if (tickTs < base.time) return;
    const upd =
      tickTs > base.time
        ? {
            time: tickTs as unknown as Time,
            open: base.close,
            high: Math.max(base.close, liveTick.price),
            low: Math.min(base.close, liveTick.price),
            close: liveTick.price,
          }
        : {
            time: base.time as unknown as Time,
            open: base.open,
            high: Math.max(base.high, liveTick.price),
            low: Math.min(base.low, liveTick.price),
            close: liveTick.price,
          };
    lastBarRef.current = { time: tickTs, open: upd.open, high: upd.high, low: upd.low, close: upd.close };
    let shown: typeof upd = upd;
    if (isHa) {
      // A new bar closes the previous one: its last HA value seeds the new bar's HA open
      if (tickTs > base.time) haPrevRef.current = haLastRef.current;
      const ha = heikinAshiBar({ time: tickTs, open: upd.open, high: upd.high, low: upd.low, close: upd.close }, haPrevRef.current);
      haLastRef.current = ha;
      shown = { time: upd.time, open: ha.open, high: ha.high, low: ha.low, close: ha.close };
    }
    if (tickRafRef.current !== null) {
      window.cancelAnimationFrame(tickRafRef.current);
    }
    tickRafRef.current = window.requestAnimationFrame(() => {
      tickRafRef.current = null;
      try {
        candleRef.current?.update(shown);
      } catch {
        // ignore unmount
      }
    });
    return () => {
      if (tickRafRef.current !== null) {
        window.cancelAnimationFrame(tickRafRef.current);
        tickRafRef.current = null;
      }
    };
  }, [liveTick, data, rangeKey, deepHistory, isHa]);

  const activeCandlesForOverlay = useMemo(() => {
    const useDeep =
      rangeKey !== "1G" && deepHistory && deepHistory.symbol === sym && deepHistory.candles.length > 0;
    return useDeep ? deepHistory.candles : data?.candles ?? [];
  }, [rangeKey, deepHistory, sym, data?.candles]);

  // Precision Single-Click (`AI TP/SL`) & Double-Click (`⚡ Hızlı Al-Sat Popover`) Handler
  const triggerAiLevelsAtPrice = useCallback(
    (clickedPx: number, preferredDir?: "BUY" | "SELL" | null) => {
      const stake = stakeUsd;
      const lev = config.max_leverage || 3;
      const instant = buildInstantClickedAiLevels({
        symbol: sym,
        decimals: dec,
        timeframe: tf,
        clickedEntryPrice: clickedPx,
        livePrice: curLivePrice,
        liveBid: bid,
        liveAsk: ask,
        atrHint: data?.overlays?.latest_atr,
        aiBiasHint:
          data?.ai_insight?.bias === "AL" || data?.ai_insight?.bias === "BUY"
            ? "BUY"
            : data?.ai_insight?.bias === "SAT" || data?.ai_insight?.bias === "SELL"
            ? "SELL"
            : null,
        preferredDirection: preferredDir,
        stakeUsd: stake,
        leverage: lev,
        candles: activeCandlesForOverlay,
      });
      setClickedAiPack(instant);
      onLevelsChange?.({
        entry: instant.active.entry_price,
        sl: instant.active.sl_price,
        tp1: instant.active.tp1_price,
        tp2: instant.active.tp2_price,
      });

      // Async backend Quant Brain closed-candle structural refinement
      void chartDeepApi
        .fetchClickedAiLevels({
          symbol: sym,
          timeframe: tf,
          clicked_entry_price: clickedPx,
          preferred_direction: preferredDir ?? undefined,
          stake_usd: stake,
          leverage: lev,
        })
        .then((refined) => {
          setClickedAiPack((cur) => {
            if (!cur || Math.abs(cur.clicked_entry_price - refined.clicked_entry_price) > 1e-9) return cur;
            return refined;
          });
          onLevelsChange?.({
            entry: refined.active.entry_price,
            sl: refined.active.sl_price,
            tp1: refined.active.tp1_price,
            tp2: refined.active.tp2_price,
          });
        })
        .catch(() => {
          // keep instant client-side structural levels
        });
    },
    [
      sym,
      dec,
      tf,
      curLivePrice,
      bid,
      ask,
      data?.overlays?.latest_atr,
      data?.ai_insight?.bias,
      tradeAmountUsd,
      config.max_leverage,
      activeCandlesForOverlay,
      onLevelsChange,
    ]
  );

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const target = e.target as HTMLElement | null;
    if (target?.closest("[data-chart-ui]")) return;
    pointerDownRef.current = { x: e.clientX, y: e.clientY, ts: Date.now() };
  };

  const handleCanvasPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const start = pointerDownRef.current;
    pointerDownRef.current = null;
    if (!start) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest("[data-chart-ui]")) return;

    // Strict clean-click guard: pan/drag >= 4px or press hold >= 250ms -> ignore!
    const dist = Math.hypot(e.clientX - start.x, e.clientY - start.y);
    const durationMs = Date.now() - start.ts;
    if (dist >= 4 || durationMs >= 250) return;

    const box = canvasBoxRef.current;
    const cs = candleRef.current;
    if (!box || !cs) return;
    const rect = box.getBoundingClientRect();
    const localX = e.clientX - rect.left;
    const localY = e.clientY - rect.top;

    // Ignore clicks on right price scale or bottom time axis
    if (localX > rect.width - 66 || localY > rect.height - 28 || localY < 4) return;

    const rawPrice = cs.coordinateToPrice(localY);
    if (rawPrice === null || !Number.isFinite(rawPrice) || rawPrice <= 0) return;
    const clickedPx = Number(Number(rawPrice).toFixed(dec));

    const now = Date.now();
    const prevTap = lastTapRef.current;
    const isDoubleClick =
      prevTap !== null &&
      now - prevTap.ts <= 330 &&
      Math.hypot(localX - prevTap.x, localY - prevTap.y) <= 24;

    if (isDoubleClick) {
      lastTapRef.current = null;
      const lockedPx = prevTap.price;
      triggerAiLevelsAtPrice(lockedPx);
      setQuickPopover({ open: true, x: localX, y: localY });
      return;
    }

    lastTapRef.current = { ts: now, x: localX, y: localY, price: clickedPx };
    // In `/test` (`TEST`), casual single taps never spawn a draft plan unless `[ 🎯 Tıkla TP/SL Planla ]` is ON!
    if (!clickPlanModeEnabled) return;
    triggerAiLevelsAtPrice(clickedPx);
  };

  const handleFlipClickedDirection = () => {
    if (!clickedAiPack) return;
    const nextDir = clickedAiPack.active.direction === "BUY" ? "SELL" : "BUY";
    triggerAiLevelsAtPrice(clickedAiPack.clicked_entry_price, nextDir);
  };

  const scorecard = immutablePack?.scorecard;
  const resolutionNote = rangeKey !== "1G" ? deepHistory?.resolution_note_tr || immutablePack?.resolution_note_tr : null;

  const formingPreview = data?.candidate_preview ?? immutablePack?.candidate_preview ?? null;
  const expertCommentary = data?.expert_commentary ?? immutablePack?.expert_commentary ?? null;

  // Personal/test chart markers are separate from the Pro engine's QUALIFIED trade signals.
  // User manual chart clicks go exclusively into `draftClickPlan`.
  const activeOverlaySetup = useMemo<ActivePositionOverlaySetup | null>(() => {
    if (!config.show_tp_sl_lines) return null;
    const as = data?.active_signal;
    if (
      as &&
      (as.status === "ACTIVE" || String(as.status) === "CONFIRMED") &&
      (as.direction === "BUY" || as.direction === "SELL")
    ) {
      const risk = Math.max(Math.abs(as.entry_price - as.sl_price), 1e-9);
      const rr = Math.abs(as.tp2_price - as.entry_price) / risk;
      const sc = as.confidence_pct ?? data.ai_insight?.confidence_pct ?? 0;
      if (sc < 60) return null;
      return {
        direction: as.direction,
        status: "ACTIVE",
        barTs: as.trigger_time,
        entryPrice: editableLevels?.entry ?? as.entry_price,
        slPrice: editableLevels?.sl ?? as.sl_price,
        tp1Price: editableLevels?.tp1 ?? as.tp1_price,
        tp2Price: editableLevels?.tp2 ?? as.tp2_price,
        scorePct: sc,
        evR: 0,
        rrRatio: rr,
      };
    }
    return null;
  }, [config.show_tp_sl_lines, data?.active_signal, data?.ai_insight?.confidence_pct, editableLevels]);

  const draftClickPlan = useMemo<DraftClickPlanOverlay | null>(() => {
    if (!clickedAiPack) return null;
    const act = clickedAiPack.active;
    return {
      direction: act.direction,
      aiRecommendedDirection: clickedAiPack.ai_recommended_direction,
      entryPrice: act.entry_price,
      slPrice: act.sl_price,
      tp1Price: act.tp1_price,
      tp2Price: act.tp2_price,
      rrRatio: act.net_rr,
      alignmentScorePct: clickedAiPack.alignment_score_pct ?? clickedAiPack.ai_confidence_pct,
      isCounterTrend: clickedAiPack.is_counter_trend ?? act.direction !== clickedAiPack.ai_recommended_direction,
      rationaleTr: clickedAiPack.rationale_tr,
    };
  }, [clickedAiPack]);

  return (
    <div className="flex-1 flex flex-col min-w-0 min-h-0 bg-canvas overflow-hidden relative">
      {/* =================================================================== */}
      {/* DEEP HISTORY (`1G · 1H · 1A · 3A`) + IMMUTABLE HONESTY SCORECARD BAR */}
      {/* =================================================================== */}
      {(view?.chartToolbar ?? true) || (view?.signalStats ?? true) ? (
      <div
        data-chart-ui="true"
        data-testid="personal-chart-history-bar"
        className="px-2.5 py-1 bg-[#0A0E15] border-b border-[#1E2636] flex flex-wrap items-center justify-between gap-1.5 text-[11px] shrink-0"
      >
        {(view?.chartToolbar ?? true) && (
        <div className="flex flex-wrap items-center gap-1.5 min-w-0 max-w-full">
          {/* Always-Visible Candle Timeframe Selector Strip (`1dk .. 1gün`) */}
          <div
            data-testid="chart-timeframe-strip"
            className="flex flex-nowrap items-center gap-0.5 rounded-lg bg-[#070A10] border border-[#1E2636] p-0.5 font-mono overflow-x-auto no-scrollbar max-w-full shrink-0"
          >
            {CHART_TIMEFRAME_PILLS.map((tp) => (
              <button
                key={tp.id}
                type="button"
                data-testid={`chart-tf-pill-${tp.id}`}
                title={tp.title}
                onClick={() => onSelectTimeframe?.(tp.id)}
                className={`h-6 px-1.5 sm:px-2 rounded text-[10.5px] font-bold whitespace-nowrap shrink-0 transition-colors ${
                  tf === tp.id
                    ? workspaceScope === "TEST"
                      ? "bg-[#152236] text-[#38BDF8] border border-[#38BDF8]/55"
                      : "bg-[#19150A] text-gold border border-gold/55"
                    : "text-muted hover:text-ink"
                }`}
              >
                {tp.label}
              </button>
            ))}
            <button
              type="button"
              data-testid="chart-candle-style-toggle"
              aria-pressed={isHa}
              onClick={() => setCandleStyle(isHa ? "CANDLE" : "HEIKIN_ASHI")}
              title={
                isHa
                  ? "Heikin Ashi açık: mumlar ortalama fiyatla çizilir; giriş, stop ve hedefler gerçek fiyattır. Normal mumlara dön"
                  : "Heikin Ashi mumlarına geç (trendi daha sade gösterir)"
              }
              className={`h-6 px-1.5 sm:px-2 rounded text-[10.5px] font-bold whitespace-nowrap shrink-0 border-l border-[#1E2636] ml-0.5 transition-colors ${
                isHa ? "bg-[#0F1A16] text-long border border-long/50" : "text-muted hover:text-ink"
              }`}
            >
              {isHa ? "Heikin Ashi ✓" : "Heikin Ashi"}
            </button>
            <span
              data-testid="chart-candle-countdown"
              title="Mevcut mum kapanış geri sayımı"
              className="hidden sm:inline-flex items-center px-1.5 text-[10px] text-muted tabular-nums whitespace-nowrap border-l border-[#1E2636] ml-0.5"
            >
              ⏱ {countdown}
            </span>
          </div>

          <div className="inline-flex items-center rounded-lg bg-[#070A10] border border-[#1E2636] p-0.5 font-mono shrink-0">
            {RANGE_PILLS.map((rp) => (
              <button
                key={rp.key}
                type="button"
                data-testid={`chart-range-pill-${rp.key}`}
                title={rp.title}
                onClick={() => setRangeKey(rp.key)}
                className={`h-6 px-2 rounded text-[10.5px] font-bold transition-colors ${
                  rangeKey === rp.key
                    ? "bg-[#152236] text-[#38BDF8] border border-[#38BDF8]/55"
                    : "text-muted hover:text-ink"
                }`}
              >
                {rp.label}
              </button>
            ))}
          </div>

          <NovaAndLegacyControls
            size="xs"
            timeframe={tf}
            rangeKey={rangeKey}
            onSelectRange={setRangeKey}
            novaOn={novaOn}
            onToggleNova={() => setNovaOn(!novaOn)}
            novaPack={novaLayer.pack}
            legacyMasterOn={legacyMasterOn}
            onToggleLegacyMaster={() => setLegacyMasterOn(!legacyMasterOn)}
            showNfi={showImmutableSignals}
            onToggleNfi={() => setShowImmutableSignals(!showImmutableSignals)}
            showSupertrend={showSupertrend}
            onToggleSupertrend={() => setShowSupertrend(!showSupertrend)}
            stPack={stPack}
            showEliminated={showEliminated}
            onToggleEliminated={() => setShowEliminated(!showEliminated)}
            elimPack={elimPack}
            engineLayer={engineLayer}
          />

          <button
            type="button"
            data-testid="toggle-click-plan-mode-btn"
            onClick={() => {
              setClickPlanModeEnabled((v) => {
                if (v) setClickedAiPack(null);
                return !v;
              });
            }}
            className={`h-6 px-2 rounded-lg border text-[10.5px] font-semibold inline-flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors ${
              clickPlanModeEnabled
                ? "bg-[#0F243A] border-[#38BDF8] text-[#38BDF8]"
                : "bg-[#070A10] border-[#1E2636] text-muted hover:text-ink"
            }`}
            title="Açıkken grafikte tek tıkladığınız fiyata göre yapısal Giriş / TP / SL planı hazırlar"
          >
            <span>🎯 Tıkla TP/SL Planla: {clickPlanModeEnabled ? "AÇIK" : "KAPALI"}</span>
          </button>

          {historyLoading && <RefreshCw className="w-3 h-3 animate-spin text-[#38BDF8]" />}
        </div>
        )}

        {/* Period Signal Honesty Scorecard Strip */}
        {(view?.signalStats ?? true) && (
        <div className="flex flex-wrap items-center gap-2 font-mono text-[10.5px] tabular-nums">
          {scorecard && (
            <span data-testid="chart-signal-honesty-strip" className="text-muted">
              📊 Dönem ({rangeKey}): <strong className="text-ink">{scorecard.total}</strong> Sinyal ·{" "}
              <strong className="text-long">{scorecard.wins} Doğru (✅)</strong> ·{" "}
              <strong className="text-amber-300">{scorecard.losses} Hatalı/Stop (❌)</strong> · Net İsabet:{" "}
              <strong className="text-[#38BDF8]">%{fmtFixed(scorecard.win_rate_pct, 1, "0.0")}</strong>
              {immutablePack?.trend_filter?.applied && immutablePack.trend_filter.hidden > 0 && (
                <span
                  data-testid="chart-trend-filter-note"
                  title="Supertrend 4 saatlik trendine ters NFI sinyalleri gösterilmez; ölçümlerde bu sinyaller daha kötü sonuç verdi."
                >
                  {" "}· <span className="text-[#F5C542]">{immutablePack.trend_filter.hidden} sinyal 4s trende ters, gizlendi</span>
                </span>
              )}
            </span>
          )}
          {signalHistoryError && <span className="text-amber-200">Geçmiş sinyaller yüklenemedi; bağlantı yenilenince tekrar denenecek.</span>}
          {!signalHistoryError && scorecard?.total === 0 && (
            <span className="text-amber-200">Bu aralıkta onaylı AL/SAT yok. Geçmiş için 1H veya 1A seçin.</span>
          )}
          <span className="hidden xl:inline text-[10px] text-muted/80 font-sans">
            💡 Tek Tık: TP/SL Planla · Çift Tık: ⚡ Hızlı Al-Sat · ESC: Temizle
          </span>
        </div>
        )}
      </div>
      ) : null}

      {isHa && (
        <div
          data-testid="chart-heikin-ashi-note"
          className="px-2.5 py-0.5 bg-[#0B1511] border-b border-[#1E2636] text-[10px] text-long/90 truncate shrink-0"
        >
          Heikin Ashi açık · mumlar ortalama fiyatla çizilir; giriş, stop ve hedef çizgileri gerçek fiyattır
        </div>
      )}

      {resolutionNote && (
        <div className="px-2.5 py-0.5 bg-[#0D1420] border-b border-[#1E2636] text-[10px] text-[#38BDF8] font-mono truncate shrink-0">
          {resolutionNote}
        </div>
      )}

      {(view?.commentary ?? true) && (
      <ExpertMarketCommentaryStrip
        commentary={expertCommentary}
        formingPreview={formingPreview}
        countdownText={countdown}
        syncingLive={usingCachedCandles}
        viewMode={showImmutableSignals ? overlayViewMode : "LIVE_ONLY"}
        onChangeViewMode={(next) => {
          setOverlayViewMode(next);
          setShowImmutableSignals(next === "ALL_SIGNALS");
        }}
      />
      )}

      {/* =================================================================== */}
      {/* MAIN CANDLESTICK CANVAS + CLICK/DBLCLICK OVERLAYS                   */}
      {/* =================================================================== */}
      <div
        ref={canvasBoxRef}
        data-testid="personal-chart-canvas"
        onPointerDown={handleCanvasPointerDown}
        onPointerUp={handleCanvasPointerUp}
        className="relative flex-1 min-h-[260px] [@media(max-height:520px)]:min-h-[150px] overflow-hidden touch-none"
      >
        <div ref={wrapRef} className="absolute inset-0 w-full h-full" />

        <ChartSignalOverlay
          chartRef={chartRef}
          candleSeriesRef={candleRef}
          containerRef={wrapRef}
          candles={activeCandlesForOverlay}
          decimals={dec}
          activeSetup={activeOverlaySetup}
          draftClickPlan={draftClickPlan}
          onFlipDraftDirection={handleFlipClickedDirection}
          onClearDraftPlan={() => setClickedAiPack(null)}
          onOpenDraftQuickOrder={() => setQuickPopover({ open: true, x: 90, y: 110 })}
          formingPreview={formingPreview}
          countdownText={countdown}
          historicalSignals={[]}
          viewMode={showImmutableSignals ? overlayViewMode : "LIVE_ONLY"}
          inspectedApexSignal={hoveredImmutable?.id.startsWith("apex-") ? hoveredImmutable : null}
        />

        {/* Classic MT5 One-Click Chart Lot Bar */}
        {(view?.lotBar ?? true) && data?.symbol && onLotChange && onExecuteSide && (
          <div data-chart-ui="true" className="hidden sm:block">
            <MT5LotQuickBar
              symbol={data.symbol}
              bid={bid}
              ask={ask}
              price={curLivePrice}
              decimals={dec}
              lotSize={lotSize}
              tradeAmountUsd={tradeAmountUsd}
              balanceUsd={balanceUsd}
              usedMarginUsd={usedMarginUsd}
              cryptoLeverage={config.max_leverage || 3}
              mt5MarginLeverage={mt5MarginLeverage}
              stopLoss={clickedAiPack?.active.sl_price ?? editableLevels?.sl ?? data.active_signal?.sl_price}
              tp2Price={clickedAiPack?.active.tp2_price ?? editableLevels?.tp2 ?? data.active_signal?.tp2_price}
              aiBias={data.ai_insight?.bias ?? null}
              aiConfidencePct={data.ai_insight?.confidence_pct ?? null}
              liveRsi={data.overlays?.latest_rsi ?? null}
              ordering={ordering}
              onLotChange={onLotChange}
              onTradeAmountUsdChange={onTradeAmountUsdChange}
              onExecuteSide={onExecuteSide}
            />
          </div>
        )}

        {/* Single-Click Draft Plan Compact Action Chip (`🔄 Yönü Çevir: AL ↔ SAT` + `⚡ Hızlı Al-Sat`) */}
        {clickedAiPack && !quickPopover.open && (
          <div
            data-chart-ui="true"
            data-testid="clicked-ai-levels-chip"
            className="absolute bottom-3 right-16 z-20 px-2.5 py-1.5 rounded-xl bg-[#0B101A]/95 border border-[#38BDF8]/65 shadow-xl flex flex-wrap items-center gap-2 text-[11px]"
          >
            <span className="font-mono font-bold text-[#38BDF8]">
              🎯 Seçilen Plan ({clickedAiPack.active.direction === "BUY" ? "AL" : "SAT"}):{" "}
              {fmtFixed(clickedAiPack.clicked_entry_price, dec)}
            </span>
            <button
              type="button"
              data-testid="flip-clicked-ai-dir-btn"
              onClick={handleFlipClickedDirection}
              className="px-2 py-0.5 rounded-lg bg-[#142033] hover:bg-[#1B2B44] border border-[#2C3E5A] text-ink font-semibold"
            >
              🔄 Yönü Çevir: AL ↔ SAT
            </button>
            <button
              type="button"
              data-testid="open-quick-popover-from-chip-btn"
              onClick={() => setQuickPopover({ open: true, x: 90, y: 110 })}
              className="px-2 py-0.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/60 text-emerald-300 font-bold inline-flex items-center gap-1"
            >
              <Zap className="w-3 h-3" />
              <span>⚡ Hızlı Al-Sat</span>
            </button>
            <button
              type="button"
              onClick={() => setClickedAiPack(null)}
              className="p-0.5 rounded text-muted hover:text-ink"
              aria-label="Seviyeleri Temizle"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Double-Click Floating Quick Trade Popover (`⚡ Hızlı Al-Sat`) */}
        {clickedAiPack && (
          <QuickChartTradePopover
            open={quickPopover.open}
            anchorX={quickPopover.x}
            anchorY={quickPopover.y}
            containerWidth={canvasBoxRef.current?.clientWidth ?? 820}
            containerHeight={canvasBoxRef.current?.clientHeight ?? 480}
            symbol={sym}
            timeframe={tf}
            decimals={dec}
            aiPack={clickedAiPack}
            livePrice={curLivePrice}
            workspaceScope={workspaceScope}
            liveBrokerConnected={liveBrokerConnected}
            initialStakeUsd={stakeUsd}
            initialLeverage={config.max_leverage || 3}
            ordering={ordering}
            onClose={() => setQuickPopover((p) => ({ ...p, open: false }))}
            onLevelsDraftChange={(lv) => {
              onLevelsChange?.(lv);
              setClickedAiPack((prev) =>
                prev
                  ? {
                      ...prev,
                      active: {
                        ...prev.active,
                        entry_price: lv.entry,
                        sl_price: lv.sl,
                        tp1_price: lv.tp1,
                        tp2_price: lv.tp2,
                      },
                    }
                  : null
              );
            }}
            onSubmitOrder={async (ord) => {
              if (onQuickChartOrder) {
                await onQuickChartOrder(ord);
              } else if (onExecuteSide) {
                onExecuteSide(ord.direction, ord.lotSize, ord.stakeUsd);
              }
            }}
            onToast={onFlashToast}
          />
        )}

        {/* Live Bid/Ask Price Pill + Candle Countdown */}
        <div className="pointer-events-none absolute top-2 sm:top-2.5 right-14 z-10 flex items-center gap-1.5 text-[10px] font-mono tabular-nums">
          {isFiniteNum(ask) && (
            <span className="hidden sm:inline-flex px-1.5 py-0.5 rounded bg-long/15 border border-long/40 text-long">
              BUY {ask.toFixed(dec)}
            </span>
          )}
          {isFiniteNum(bid) && (
            <span className="hidden sm:inline-flex px-1.5 py-0.5 rounded bg-short/15 border border-short/40 text-short">
              SELL {bid.toFixed(dec)}
            </span>
          )}
          <span className="px-1.5 py-0.5 rounded bg-panel/90 border border-hairline text-gold">
            ⏱ {countdown}
          </span>
        </div>

        {/* Hover Proof Badge for Immutable Non-Repainting Historical Signals */}
        {hoveredImmutable && <SignalHoverCard signal={hoveredImmutable} decimals={dec} />}

        {!hoveredImmutable && hoveredLegacyMarker && (
          <div className="pointer-events-none absolute bottom-3 left-3 z-20 px-3 py-2 rounded-lg bg-panel/95 border border-gold/40 shadow-xl text-xs font-mono space-y-0.5">
            <div className="flex items-center gap-2">
              <span className={hoveredLegacyMarker.direction === "BUY" ? "text-long font-bold" : "text-short font-bold"}>
                {hoveredLegacyMarker.direction}
              </span>
              <span className="text-gold">{hoveredLegacyMarker.status}</span>
            </div>
            <div className="text-[11px] text-ink tabular-nums">
              Giriş: {hoveredLegacyMarker.entry_price} • TP: {hoveredLegacyMarker.tp2_price} • SL:{" "}
              {hoveredLegacyMarker.sl_price}
            </div>
          </div>
        )}
      </div>

      {/* Collapsible Bottom Oscillator Sub-Pane */}
      {effectiveOsc && (
        <div
          data-chart-ui="true"
          data-testid="personal-oscillator-pane"
          className="h-[110px] border-t border-[#1E2636] bg-[#0B1017] relative shrink-0 overflow-hidden"
        >
          <div className="absolute top-1 left-2 z-10 flex items-center gap-1">
            {enabledOscillators.map((ok) => {
              const lbl = ok === "stoch_rsi" ? "Stoch RSI" : ok.toUpperCase();
              return (
                <button
                  key={ok}
                  type="button"
                  onClick={() => setActiveOscTab(ok)}
                  className={`px-1.5 py-0.2 rounded text-[10px] font-mono border ${
                    effectiveOsc === ok
                      ? "bg-[#151C26] border-gold/50 text-gold font-bold"
                      : "bg-[#080B0F]/80 border-[#1E2636] text-muted hover:text-ink"
                  }`}
                >
                  {lbl}
                </button>
              );
            })}
          </div>
          <div ref={oscWrapRef} className="w-full h-full" />
        </div>
      )}
    </div>
  );
});
