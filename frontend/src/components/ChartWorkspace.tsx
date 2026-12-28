"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type SeriesMarker,
  type Time,
} from "lightweight-charts";
import { Check, Eye, EyeOff, Layers, Lock, Maximize2, Minimize2, RefreshCw, WifiOff } from "lucide-react";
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
import { ProChartSimulationStrip } from "@/components/ProChartSimulationStrip";
import { useEliminatedSignals } from "@/lib/useEliminatedSignals";
import { useSignalEngineLayer } from "@/lib/useSignalEngineLayer";
import { EngineToggles } from "@/components/EngineToggles";
import { useSupertrendSignals } from "@/lib/useSupertrendSignals";
import { heikinAshiBar, toHeikinAshi, type OhlcBar } from "@/lib/heikinAshi";
import { emaSeries, sessionVwapSeries } from "@/lib/chartIndicators";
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
import { formatFeedState, formatTrendLock } from "@/lib/i18n";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";
import { DEFAULT_TRADE_USD, getLotSpec, type Mt5MarginLeverage } from "@/lib/lots";
import { useTerminalStore, type OverlayToggles } from "@/store/useTerminalStore";
import { ZonePrimitive } from "@/components/ZonePrimitive";
import { FavoritesBar } from "@/components/auth/FavoritesBar";
import { NovaSignalClarityCard } from "@/components/NovaSignalClarityCard";
import { useDefaultBudgetUsd } from "@/lib/memberPrefs";

const TIMEFRAMES = [
  { id: "1m", tr: "1dk", en: "1m" },
  { id: "5m", tr: "5dk", en: "5m" },
  { id: "10m", tr: "10dk", en: "10m" },
  { id: "15m", tr: "15dk", en: "15m" },
  { id: "30m", tr: "30dk", en: "30m" },
  { id: "1h", tr: "1sa", en: "1h" },
  { id: "4h", tr: "4sa", en: "4h" },
];

const TF_SECONDS_MAP: Record<string, number> = {
  "1m": 60,
  "5m": 300,
  "10m": 600,
  "15m": 900,
  "30m": 1800,
  "1h": 3600,
  "4h": 14400,
  "1d": 86400,
};

const OVERLAY_CHIPS: { key: keyof OverlayToggles; labelTr: string; labelEn: string }[] = [
  { key: "emaRibbon", labelTr: "EMA 20/50/200", labelEn: "EMA 20/50/200" },
  { key: "vwap", labelTr: "VWAP", labelEn: "VWAP" },
  { key: "orderBlocks", labelTr: "Emir Blokları", labelEn: "Order Blocks" },
  { key: "fvg", labelTr: "FVG", labelEn: "FVG" },
  { key: "liquidity", labelTr: "Likidite / ORB", labelEn: "Liquidity / ORB" },
  { key: "tradeLevels", labelTr: "Giriş / SL / TP", labelEn: "Entry / SL / TP" },
];

export function ChartWorkspace() {
  const {
    analysis,
    analysisError,
    selectedSymbol,
    setSelectedSymbol,
    instruments,
    activeAnalysisStyle,
    timeframe,
    locale,
    liveTick,
    execution,
    selectedLotBySymbol,
    selectedUsdBySymbol,
    setSelectedLot,
    setSelectedUsd,
    executeManualLotOrder,
    setTimeframe,
    overlays,
    toggleOverlay,
    fetchAnalysis,
    loadingAnalysis,
  } = useTerminalStore(
    useShallow((s) => ({
      analysis: s.analysis,
      analysisError: s.analysisError,
      selectedSymbol: s.selectedSymbol,
      setSelectedSymbol: s.setSelectedSymbol,
      instruments: s.instruments,
      activeAnalysisStyle: s.activeAnalysisStyle,
      timeframe: s.timeframe,
      locale: s.locale,
      liveTick: s.latestTicks[s.selectedSymbol],
      execution: s.execution,
      selectedLotBySymbol: s.selectedLotBySymbol,
      selectedUsdBySymbol: s.selectedUsdBySymbol,
      setSelectedLot: s.setSelectedLot,
      setSelectedUsd: s.setSelectedUsd,
      executeManualLotOrder: s.executeManualLotOrder,
      setTimeframe: s.setTimeframe,
      overlays: s.overlays,
      toggleOverlay: s.toggleOverlay,
      fetchAnalysis: s.fetchAnalysis,
      loadingAnalysis: s.loadingAnalysis,
    }))
  );
  const defaultUsd = useDefaultBudgetUsd(); // member's saved default budget pre-fills every order ticket

  const selectedSpec = instruments.find((i) => i.symbol === selectedSymbol);
  const dec = selectedSpec?.decimals ?? 2;

  const isTr = locale === "tr";
  const containerRef = useRef<HTMLDivElement | null>(null);
  // Full-screen chart (mobile Pro view is crowded): the canvas box becomes a fixed full-viewport layer.
  const [chartFullscreen, setChartFullscreen] = useState(false);
  useEffect(() => {
    if (!chartFullscreen) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setChartFullscreen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [chartFullscreen]);
  const fsHudRef = useRef<HTMLDivElement | null>(null);
  const [fsHudHeight, setFsHudHeight] = useState(0);
  useEffect(() => {
    if (!chartFullscreen) {
      setFsHudHeight(0);
      return;
    }
    const el = fsHudRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setFsHudHeight(Math.ceil(el.getBoundingClientRect().height)));
    ro.observe(el);
    setFsHudHeight(Math.ceil(el.getBoundingClientRect().height));
    return () => ro.disconnect();
  }, [chartFullscreen]);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const ema20Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const ema50Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const ema200Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const vwapRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zonePrimitiveRef = useRef<ZonePrimitive | null>(null);
  const badgePrimitiveRef = useRef<SignalBadgePrimitive | null>(null);
  // Heikin Ashi display (shared preference with the Personal chart)
  const [candleStyle, setCandleStyle] = useCandleStyle();
  const isHa = candleStyle === "HEIKIN_ASHI";
  const [rangeKey, setRangeKey] = useState<ChartHistoryRangeKey>("1H");
  const [novaOn, setNovaOn] = useShowNovaSignals("PRO");
  const [legacyMasterOn, setLegacyMasterOn] = useShowLegacyMaster("PRO");
  const novaLayer = useNovaSignals(selectedSymbol, timeframe, rangeKey, novaOn);
  const [showSupertrend, setShowSupertrend] = useShowSupertrend();
  const stPack = useSupertrendSignals(selectedSymbol, legacyMasterOn && showSupertrend);
  const stUnsupported =
    stPack?.supported === false ||
    (!selectedSymbol.includes("/") && !selectedSymbol.toUpperCase().endsWith("USDT"));
  const stHoverRef = useRef<ImmutableSignalRecord[]>([]);
  const engineLayer = useSignalEngineLayer(selectedSymbol, "PRO", rangeKey, timeframe, legacyMasterOn);
  stHoverRef.current = [
    ...novaLayer.hoverRecords,
    ...(legacyMasterOn && showSupertrend && stPack?.supported ? supertrendHoverRecords(stPack.signals, stPack.symbol) : []),
    ...(legacyMasterOn ? engineLayer.hoverRecords : []),
  ];
  const haPrevRef = useRef<OhlcBar | null>(null);
  const haLastRef = useRef<OhlcBar | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);
  const lastSymbolTfRef = useRef<string>("");
  const lastCandleRef = useRef<{ time: number; open: number; high: number; low: number; close: number } | null>(null);
  const tickRafRef = useRef<number | null>(null);

  const [showEliminated, setShowEliminated] = useShowEliminated("PRO");
  const elimPack = useEliminatedSignals(selectedSymbol, timeframe, rangeKey, legacyMasterOn && showEliminated);
  // NFI past signals: off by default (see useShowNfiSignals); Supertrend 4h signals are the default view
  const [showPastSignals, setShowPastSignals] = useShowNfiSignals();
  const [overlayViewMode, setOverlayViewMode] = useState<OverlaySignalViewMode>("ALL_SIGNALS");
  const [deepHistory, setDeepHistory] = useState<DeepMarketHistoryResponse | null>(null);
  const [immutableSignals, setImmutableSignals] = useState<SignalsHistoryResponse | null>(null);
  const [signalHistoryError, setSignalHistoryError] = useState(false);
  const [hoveredSignal, setHoveredSignal] = useState<ImmutableSignalRecord | null>(null);
  const [usingCachedCandles, setUsingCachedCandles] = useState<boolean>(false);
  const immutableMapRef = useRef<Map<number, ImmutableSignalRecord>>(new Map());
  const timeframeRef = useRef<string>(timeframe);
  timeframeRef.current = timeframe;

  const needLegacyNfi = legacyMasterOn && showPastSignals;

  useEffect(() => {
    let alive = true;
    let fetching = false;
    setDeepHistory(peekCachedMarketHistory(selectedSymbol, timeframe, rangeKey));
    if (!needLegacyNfi) {
      setImmutableSignals(null);
      setSignalHistoryError(false);
      immutableMapRef.current = new Map();
    }

    const refresh = async () => {
      if (!alive || fetching || document.visibilityState === "hidden") return;
      fetching = true;
      try {
        const [historyResult, signalsResult] = await Promise.allSettled([
          rangeKey === "1G" ? Promise.resolve(null) : chartDeepApi.getMarketHistory(selectedSymbol, timeframe, rangeKey),
          needLegacyNfi ? chartDeepApi.getSignalsHistory(selectedSymbol, timeframe, rangeKey, "PRO") : Promise.resolve(null),
        ]);
        if (!alive) return;
        if (historyResult.status === "fulfilled") setDeepHistory(historyResult.value);
        if (needLegacyNfi) {
          if (signalsResult.status === "fulfilled" && signalsResult.value) {
            setImmutableSignals(signalsResult.value);
            setSignalHistoryError(Boolean(signalsResult.value.warning));
            const nextMap = new Map<number, ImmutableSignalRecord>();
            for (const item of signalsResult.value.signals) nextMap.set(item.bar_ts, item);
            immutableMapRef.current = nextMap;
          } else if (signalsResult.status === "rejected") {
            setSignalHistoryError(true);
          }
        }
      } finally {
        fetching = false;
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
  }, [selectedSymbol, timeframe, rangeKey, needLegacyNfi]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#080B0F" },
        textColor: "#8B98A9",
        fontFamily: '"JetBrains Mono", Consolas, monospace',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(30, 39, 51, 0.55)" },
        horzLines: { color: "rgba(30, 39, 51, 0.55)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: "#D4A84B", width: 1, style: LineStyle.Dashed },
        horzLine: { color: "#D4A84B", width: 1, style: LineStyle.Dashed },
      },
      rightPriceScale: {
        borderColor: "#1E2733",
        scaleMargins: { top: 0.08, bottom: 0.08 },
      },
      timeScale: {
        borderColor: "#1E2733",
        timeVisible: true,
        secondsVisible: false,
        fixLeftEdge: true, // the first loaded candle sits on the left edge: no blank dead space before history
      },
      handleScale: { pinch: true },
      autoSize: true,
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#00C896",
      downColor: "#F2495C",
      borderVisible: false,
      wickUpColor: "#00C896",
      wickDownColor: "#F2495C",
    });

    const zonePrimitive = new ZonePrimitive();
    candleSeries.attachPrimitive(zonePrimitive);
    const badgePrimitive = new SignalBadgePrimitive();
    candleSeries.attachPrimitive(badgePrimitive);
    badgePrimitiveRef.current = badgePrimitive;

    const ema20 = chart.addLineSeries({ color: "#38BDF8", lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
    const ema50 = chart.addLineSeries({ color: "#D4A84B", lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
    const ema200 = chart.addLineSeries({ color: "#A78BFA", lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
    const vwap = chart.addLineSeries({
      color: "#60A5FA",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    ema20Ref.current = ema20;
    ema50Ref.current = ema50;
    ema200Ref.current = ema200;
    vwapRef.current = vwap;
    zonePrimitiveRef.current = zonePrimitive;

    chart.subscribeCrosshairMove((param) => {
      if (!param.time || typeof param.time !== "number") {
        setHoveredSignal(null);
        return;
      }
      setHoveredSignal(
        immutableMapRef.current.get(param.time) ??
          findSignalNear(Array.from(immutableMapRef.current.values()), param.time, timeframeRef.current) ??
          findSignalNear(stHoverRef.current, param.time, timeframeRef.current)
      );
    });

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
      chart.remove();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    const cs = candleSeriesRef.current;
    const chart = chartRef.current;
    if (!cs || !chart) return;

    if (!analysis) {
      const cachedBars = readCachedCandles(selectedSymbol, timeframe);
      if (cachedBars.length > 0) {
        cs.applyOptions({
          priceFormat: {
            type: "price",
            precision: dec,
            minMove: Number((1 / Math.pow(10, dec)).toFixed(dec)),
          },
        });
        const cachedShown = isHa ? toHeikinAshi(cachedBars) : cachedBars;
        cs.setData(
          cachedShown.map((c) => ({
            time: c.time as unknown as Time,
            open: c.open,
            high: c.high,
            low: c.low,
            close: c.close,
          }))
        );
        haPrevRef.current = isHa && cachedShown.length > 1 ? cachedShown[cachedShown.length - 2] : null;
        haLastRef.current = isHa ? cachedShown[cachedShown.length - 1] : null;
        lastCandleRef.current = { ...cachedBars[cachedBars.length - 1] };
        const cachedLayers = buildSignalLayers([...novaLayer.items], barExtremes(cachedShown));
        badgePrimitiveRef.current?.setBadges(cachedLayers.badges);
        cs.setMarkers(sortMarkers(cachedLayers.markers));
        const cacheKey = `cached:${selectedSymbol}:${timeframe}`;
        if (lastSymbolTfRef.current !== cacheKey) {
          lastSymbolTfRef.current = cacheKey;
          chart.timeScale().fitContent();
        }
        setUsingCachedCandles(true);
      } else {
        setUsingCachedCandles(false);
      }
      return;
    }

    setUsingCachedCandles(false);
    if (analysis.candles.length > 0) {
      writeCachedCandles(analysis.symbol, analysis.timeframe, analysis.candles);
    }

    const matchedDeep =
      rangeKey !== "1G" &&
      deepHistory &&
      deepHistory.symbol === selectedSymbol &&
      deepHistory.requested_timeframe === timeframe &&
      deepHistory.candles.length > 0
        ? deepHistory
        : peekCachedMarketHistory(selectedSymbol, timeframe, rangeKey);
    const analysisMatchesTf = analysis.symbol === selectedSymbol && analysis.timeframe === timeframe;
    const fallbackCached = !analysisMatchesTf ? readCachedCandles(selectedSymbol, timeframe) : [];
    const srcCandles = matchedDeep ? matchedDeep.candles : analysisMatchesTf ? analysis.candles : fallbackCached;
    const shownCandles: OhlcBar[] = isHa ? toHeikinAshi(srcCandles) : srcCandles;
    haPrevRef.current = isHa && shownCandles.length > 1 ? shownCandles[shownCandles.length - 2] : null;
    haLastRef.current = isHa ? shownCandles[shownCandles.length - 1] : null;
    const candleData = shownCandles.map((c) => ({
      time: c.time as unknown as Time,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }));

    const key = `${analysis.symbol}:${analysis.timeframe}:${rangeKey}`;
    const isNewInstrument = lastSymbolTfRef.current !== key;

    if (isNewInstrument || candleData.length > 0) {
      cs.applyOptions({
        priceFormat: {
          type: "price",
          precision: dec,
          minMove: Number((1 / Math.pow(10, dec)).toFixed(dec)),
        },
      });
      cs.setData(candleData);
      lastCandleRef.current = candleData.length > 0 ? { ...srcCandles[srcCandles.length - 1] } : null;
    }

    // V12.3: causal EMA 20 / 50 / 200 and session VWAP over the full drawn history (real candles, never HA), so the
    // overlay lines span the whole chart instead of only the short /api/analysis tail
    const indBars = srcCandles as Array<OhlcBar & { volume?: number }>;
    const toLine = (pts: { time: number; value: number }[]) => pts.map((p) => ({ time: p.time as unknown as Time, value: p.value }));
    ema20Ref.current?.setData(overlays.emaRibbon ? toLine(emaSeries(indBars, 20)) : []);
    ema50Ref.current?.setData(overlays.emaRibbon ? toLine(emaSeries(indBars, 50)) : []);
    ema200Ref.current?.setData(overlays.emaRibbon ? toLine(emaSeries(indBars, 200)) : []);
    vwapRef.current?.setData(overlays.vwap ? toLine(sessionVwapSeries(indBars)) : []);

    const activeZones = analysis.zones.filter((z) => {
      if (z.kind.startsWith("OB_")) return overlays.orderBlocks;
      if (z.kind.startsWith("FVG_")) return overlays.fvg;
      return true;
    });
    zonePrimitiveRef.current?.setZones(activeZones);

    const markers: SeriesMarker<Time>[] = overlays.liquidity
      ? analysis.markers
          .filter((m) => !m.text.includes("Scalp ") && !m.text.includes("BUY") && !m.text.includes("SELL"))
          .map((m) => ({
            time: m.time as unknown as Time,
            position: m.position,
            color: m.color,
            shape: m.shape,
            text: m.text,
          }))
      : [];
    const legacyLiveMarkers = legacyMasterOn ? markers : [];
    markers.length = 0;
    markers.push(...legacyLiveMarkers);
    let items: SignalItem[] = [...novaLayer.items];
    if (legacyMasterOn) {
      if (showPastSignals && immutableSignals && immutableSignals.symbol === analysis.symbol) {
        items = [...items, ...immutableSignalItems(immutableSignals.signals)];
      }
      if (showSupertrend && stPack?.supported && stPack.symbol === analysis.symbol) {
        items = [...items, ...supertrendSignalItems(stPack.signals)];
      }
      items = [...items, ...engineLayer.items(analysis.symbol)];
      if (showEliminated && elimPack && elimPack.symbol === analysis.symbol) {
        items = [...items, ...eliminatedSignalItems(elimPack.eliminated)];
      }
    }
    const layers = buildSignalLayers(items, barExtremes(shownCandles));
    markers.push(...layers.markers);
    badgePrimitiveRef.current?.setBadges(layers.badges);
    cs.setMarkers(sortMarkers(markers));

    for (const pl of priceLinesRef.current) {
      try {
        cs.removePriceLine(pl);
      } catch {
        // ignore
      }
    }
    priceLinesRef.current = [];

    if (overlays.liquidity) {
      for (const line of analysis.price_lines) {
        if (line.id === "vwap") continue;
        priceLinesRef.current.push(
          cs.createPriceLine({
            price: line.price,
            color: line.color,
            lineWidth: 1,
            lineStyle:
              line.style === "solid"
                ? LineStyle.Solid
                : line.style === "dotted"
                  ? LineStyle.Dotted
                  : LineStyle.Dashed,
            axisLabelVisible: true,
            title: line.label,
          })
        );
      }
    }

    if (overlays.tradeLevels && analysis.signal.direction !== "NEUTRAL") {
      const sig = analysis.signal;
      const entryMid = (sig.entry_low + sig.entry_high) / 2;
      const levelDefs = [
        { price: entryMid, color: "#E6EDF3", title: isTr ? "GİRİŞ" : "ENTRY", style: LineStyle.Solid },
        { price: sig.stop_loss, color: "#F2495C", title: "SL", style: LineStyle.Solid },
        { price: sig.tp1, color: "#00C896", title: "TP1", style: LineStyle.Dashed },
        { price: sig.tp2, color: "#00C896", title: "TP2", style: LineStyle.Dashed },
        { price: sig.tp3, color: "#D4A84B", title: "TP3", style: LineStyle.Dotted },
      ];
      for (const lv of levelDefs) {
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

    if (isNewInstrument) {
      lastSymbolTfRef.current = key;
      chart.timeScale().fitContent();
    }
  }, [analysis, overlays, isTr, dec, rangeKey, deepHistory, showPastSignals, immutableSignals, selectedSymbol, timeframe, isHa, showSupertrend, stPack, showEliminated, elimPack, engineLayer.version, novaOn, novaLayer.items, legacyMasterOn]);

  // Enter / exit full screen: resize the canvas on the next frames (layout settles over 1-2 frames on mobile) so
  // candles and the signal overlay never clip or drift.
  useEffect(() => {
    let raf1 = 0;
    let raf2 = 0;
    const sync = () => {
      const chart = chartRef.current;
      const el = containerRef.current;
      if (!chart || !el) return;
      const r = el.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) chart.applyOptions({ width: Math.floor(r.width), height: Math.floor(r.height) });
      window.dispatchEvent(new Event("resize"));
    };
    raf1 = window.requestAnimationFrame(() => {
      sync();
      raf2 = window.requestAnimationFrame(sync);
    });
    return () => {
      window.cancelAnimationFrame(raf1);
      window.cancelAnimationFrame(raf2);
    };
  }, [chartFullscreen, fsHudHeight]);

  // 60fps Zero-Reconcile Imperative Candle Update & Exact UTC Boundary Bar Rollover
  useEffect(() => {
    const cs = candleSeriesRef.current;
    const baseCandle = lastCandleRef.current;
    if (!cs || !baseCandle || !liveTick || liveTick.status === "DISCONNECTED") return;
    if (liveTick.symbol !== selectedSymbol) return;
    const step = TF_SECONDS_MAP[timeframe] ?? 900;
    const tickTs = Math.floor((liveTick.timestamp || Math.floor(Date.now() / 1000)) / step) * step;
    if (tickTs < baseCandle.time) return;

    // After a gap (market break, stale history, reconnect) the new bar opens at the first real tick instead of
    // bridging from an old close, which drew one giant bar at the right edge of the chart.
    const rollOpen = tickTs > baseCandle.time + step ? liveTick.price : baseCandle.close;
    const updated =
      tickTs > baseCandle.time
        ? {
            time: tickTs as unknown as Time,
            open: rollOpen,
            high: Math.max(rollOpen, liveTick.price),
            low: Math.min(rollOpen, liveTick.price),
            close: liveTick.price,
          }
        : {
            time: baseCandle.time as unknown as Time,
            open: baseCandle.open,
            high: Math.max(baseCandle.high, liveTick.price),
            low: Math.min(baseCandle.low, liveTick.price),
            close: liveTick.price,
          };
    lastCandleRef.current = {
      time: tickTs,
      open: updated.open,
      high: updated.high,
      low: updated.low,
      close: updated.close,
    };
    let shown: typeof updated = updated;
    if (isHa) {
      if (tickTs > baseCandle.time) haPrevRef.current = haLastRef.current;
      const ha = heikinAshiBar(
        { time: tickTs, open: updated.open, high: updated.high, low: updated.low, close: updated.close },
        haPrevRef.current,
      );
      haLastRef.current = ha;
      shown = { time: updated.time, open: ha.open, high: ha.high, low: ha.low, close: ha.close };
    }
    if (tickRafRef.current !== null) {
      window.cancelAnimationFrame(tickRafRef.current);
    }
    tickRafRef.current = window.requestAnimationFrame(() => {
      tickRafRef.current = null;
      try {
        candleSeriesRef.current?.update(shown);
      } catch {
        // ignore if series unmounted or bar time rotated
      }
    });
    return () => {
      if (tickRafRef.current !== null) {
        window.cancelAnimationFrame(tickRafRef.current);
        tickRafRef.current = null;
      }
    };
  }, [liveTick, selectedSymbol, timeframe, isHa]);

  const tick = liveTick ?? analysis?.tick;
  const sig = analysis?.signal;
  const [layersOpen, setLayersOpen] = useState(false);
  const [proClickPlanMode, setProClickPlanMode] = useState<boolean>(false);
  const [proClickedPack, setProClickedPack] = useState<ClickedChartAiLevelsResponse | null>(null);
  const proCanvasBoxRef = useRef<HTMLDivElement | null>(null);
  const proPointerDownRef = useRef<{ x: number; y: number; ts: number } | null>(null);
  const activeOverlayCount = OVERLAY_CHIPS.filter((c) => overlays[c.key]).length;

  useEffect(() => {
    setProClickedPack(null);
  }, [selectedSymbol, timeframe]);

  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        setProClickedPack(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const activeCandlesForOverlay = useMemo(() => {
    if (!analysis) return [];
    const useDeep = rangeKey !== "1G" && deepHistory && deepHistory.symbol === analysis.symbol && deepHistory.candles.length > 0;
    return useDeep ? deepHistory.candles : analysis.candles;
  }, [analysis, rangeKey, deepHistory]);

  const proFormingPreview = useMemo(() => {
    const raw = (analysis?.engine_metrics as Record<string, unknown> | undefined)?.candidate_preview as
      | import("@/lib/chartDeepApi").FormingCandidatePreview
      | undefined;
    return raw ?? immutableSignals?.candidate_preview ?? null;
  }, [analysis?.engine_metrics, immutableSignals?.candidate_preview]);

  const proExpertCommentary = useMemo(() => {
    const raw = (analysis?.engine_metrics as Record<string, unknown> | undefined)?.expert_commentary as
      | import("@/lib/chartDeepApi").ExpertMarketCommentary
      | undefined;
    return raw ?? immutableSignals?.expert_commentary ?? null;
  }, [analysis?.engine_metrics, immutableSignals?.expert_commentary]);

  // STRICT RULE: ONLY render confirmed closed-candle live signal (`status === "QUALIFIED"` & `BUY/SELL` & `EV >= 0.18`).
  // Never fall back to stale historical `openLedger` rows when the live engine state is `MONITORING` / `NEUTRAL`!
  const proActiveOverlaySetup = useMemo<ActivePositionOverlaySetup | null>(() => {
    if (!overlays.tradeLevels || !analysis || !sig) return null;
    if (sig.status === "QUALIFIED" && (sig.direction === "BUY" || sig.direction === "SELL")) {
      const closedTs = Number(
        (analysis.engine_metrics as Record<string, unknown> | undefined)?.closed_bar_ts ||
          activeCandlesForOverlay[Math.max(0, activeCandlesForOverlay.length - 2)]?.time ||
          0
      );
      const entryMid = (sig.entry_low + sig.entry_high) / 2;
      const evVal = Number((sig as unknown as Record<string, unknown>).expected_value_r ?? 0.24);
      const cleanEv = Number.isFinite(evVal) ? evVal : 0.24;
      if (sig.confidence < 60 || cleanEv < 0.18) return null;
      return {
        direction: sig.direction,
        status: "QUALIFIED",
        barTs: closedTs,
        entryPrice: entryMid,
        slPrice: sig.stop_loss,
        tp1Price: sig.tp1,
        tp2Price: sig.tp2,
        scorePct: sig.confidence,
        evR: cleanEv,
        rrRatio: sig.rr_ratio,
        reasonTr: sig.reasoning,
      };
    }
    return null;
  }, [overlays.tradeLevels, analysis, sig, activeCandlesForOverlay]);

  const triggerProClickedPlan = (clickedPx: number, preferredDir?: "BUY" | "SELL" | null) => {
    const stake = selectedUsdBySymbol[selectedSymbol] ?? defaultUsd;
    const lev = execution?.guardrails.max_leverage ?? 3;
    const instant = buildInstantClickedAiLevels({
      symbol: selectedSymbol,
      decimals: dec,
      timeframe,
      clickedEntryPrice: clickedPx,
      livePrice: tick?.price ?? clickedPx,
      liveBid: tick?.bid,
      liveAsk: tick?.ask,
      aiBiasHint: sig?.direction === "BUY" || sig?.direction === "SELL" ? sig.direction : null,
      preferredDirection: preferredDir,
      stakeUsd: stake,
      leverage: lev,
      candles: activeCandlesForOverlay,
    });
    setProClickedPack(instant);
    void chartDeepApi
      .fetchClickedAiLevels({
        symbol: selectedSymbol,
        timeframe,
        clicked_entry_price: clickedPx,
        preferred_direction: preferredDir ?? undefined,
        stake_usd: stake,
        leverage: lev,
      })
      .then((refined) => {
        setProClickedPack((cur) => {
          if (!cur || Math.abs(cur.clicked_entry_price - refined.clicked_entry_price) > 1e-9) return cur;
          return refined;
        });
      })
      .catch(() => {});
  };

  const handleProPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!proClickPlanMode) return;
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const target = e.target as HTMLElement | null;
    if (target?.closest("[data-chart-ui]")) return;
    proPointerDownRef.current = { x: e.clientX, y: e.clientY, ts: Date.now() };
  };

  const handleProPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const start = proPointerDownRef.current;
    proPointerDownRef.current = null;
    if (!proClickPlanMode || !start) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest("[data-chart-ui]")) return;

    const dist = Math.hypot(e.clientX - start.x, e.clientY - start.y);
    const durationMs = Date.now() - start.ts;
    if (dist >= 4 || durationMs >= 250) return;

    const box = proCanvasBoxRef.current;
    const cs = candleSeriesRef.current;
    if (!box || !cs) return;
    const rect = box.getBoundingClientRect();
    const localX = e.clientX - rect.left;
    const localY = e.clientY - rect.top;
    if (localX > rect.width - 66 || localY > rect.height - 28 || localY < 4) return;

    const rawPrice = cs.coordinateToPrice(localY);
    if (rawPrice === null || !Number.isFinite(rawPrice) || rawPrice <= 0) return;
    triggerProClickedPlan(Number(Number(rawPrice).toFixed(dec)));
  };

  const proDraftClickPlan = useMemo<DraftClickPlanOverlay | null>(() => {
    if (!proClickedPack) return null;
    const act = proClickedPack.active;
    return {
      direction: act.direction,
      aiRecommendedDirection: proClickedPack.ai_recommended_direction,
      entryPrice: act.entry_price,
      slPrice: act.sl_price,
      tp1Price: act.tp1_price,
      tp2Price: act.tp2_price,
      rrRatio: act.net_rr,
      alignmentScorePct: proClickedPack.alignment_score_pct ?? proClickedPack.ai_confidence_pct,
      isCounterTrend: proClickedPack.is_counter_trend ?? act.direction !== proClickedPack.ai_recommended_direction,
      rationaleTr: proClickedPack.rationale_tr,
    };
  }, [proClickedPack]);

  const novaControlsEl = (
    <NovaAndLegacyControls
      size="sm"
      timeframe={timeframe}
      rangeKey={rangeKey}
      onSelectRange={setRangeKey}
      novaOn={novaOn}
      onToggleNova={() => setNovaOn(!novaOn)}
      novaPack={novaLayer.pack}
      legacyMasterOn={legacyMasterOn}
      onToggleLegacyMaster={() => setLegacyMasterOn(!legacyMasterOn)}
      showNfi={showPastSignals}
      onToggleNfi={() => setShowPastSignals(!showPastSignals)}
      showSupertrend={showSupertrend}
      onToggleSupertrend={() => setShowSupertrend(!showSupertrend)}
      stPack={stPack}
      showEliminated={showEliminated}
      onToggleEliminated={() => setShowEliminated(!showEliminated)}
      elimPack={elimPack}
      engineLayer={engineLayer}
    />
  );

  return (
    <div className="flex-1 flex flex-col min-w-0 min-h-0 bg-canvas overflow-hidden">
      {/* Compact Header Strip (md+ only; mobile shows symbol + price directly in TopBar) */}
      <div className="hidden md:flex px-2.5 py-1.5 bg-panel border-b border-hairline flex-nowrap items-center justify-between gap-2 overflow-x-auto whitespace-nowrap no-scrollbar shrink-0">
        {analysis ? (
          <div className="flex flex-nowrap items-center gap-2 shrink-0">
            <span className="font-mono text-sm font-bold text-ink">{analysis.symbol}</span>
            {(tick?.tv_symbol || selectedSpec?.tv_symbol) && (
              <span
                className="hidden sm:inline text-[10px] font-mono px-1.5 py-0.5 rounded bg-elevated border border-hairline text-muted"
                title={
                  isTr
                    ? `TradingView 1:1 Eşleşme Referansı · Günlük Açılış: ${tick?.daily_change_anchor ?? "UTC 00:00"}`
                    : "TradingView 1:1 Reference Symbol"
                }
              >
                TV: {tick?.tv_symbol || selectedSpec?.tv_symbol}
              </span>
            )}
            <span className="font-mono text-sm sm:text-base font-bold tabular-nums text-ink">
              {isFiniteNum(tick?.price) ? tick.price.toFixed(dec) : "—"}
            </span>
            <span
              className={`font-mono text-xs tabular-nums ${
                (isFiniteNum(tick?.change_24h_pct) ? tick.change_24h_pct : 0) >= 0 ? "text-long" : "text-short"
              }`}
              title={
                isTr
                  ? `Günlük Değişim Bazı: ${tick?.daily_change_anchor ?? "UTC 00:00"} (${tick?.daily_open_price ?? "—"})`
                  : `Daily anchor: ${tick?.daily_change_anchor ?? "UTC 00:00"}`
              }
            >
              {(isFiniteNum(tick?.change_24h_pct) ? tick.change_24h_pct : 0) >= 0 ? "+" : ""}
              {fmtFixed(tick?.change_24h_pct, 2, "0.00")}%
            </span>
            <span className="text-[11px] font-mono text-muted tabular-nums">
              {tick?.spread_pips}p
            </span>
            {(tick?.feed_badge_tr || tick?.source || tick?.status) && (
              <span
                data-testid="chart-feed-status-badge"
                title={
                  tick.status === "MARKET_CLOSED" || tick.market_open === false
                    ? `🌙 Hafta sonu tatili${tick.reopens_at_tr ? ` — Açılış: ${tick.reopens_at_tr}` : ""}`
                    : tick.source || ""
                }
                className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                  tick.status === "MARKET_CLOSED" || tick.market_open === false
                    ? "bg-indigo-500/15 border-indigo-400/45 text-indigo-200"
                    : tick.status === "LIVE" && !tick.is_fallback
                      ? "bg-long/10 border-long/40 text-long"
                      : tick.status === "DELAYED" || tick.is_fallback
                        ? "bg-gold/10 border-gold/40 text-gold"
                        : "bg-short/15 border-short/40 text-short"
                }`}
              >
                {tick.status === "MARKET_CLOSED" || tick.market_open === false
                  ? isTr
                    ? "🌙 Piyasa Kapalı"
                    : "🌙 Market Closed"
                  : tick.status === "DELAYED" || tick.is_fallback
                    ? isTr
                      ? "⚠️ Yedek Akış"
                      : "⚠️ Fallback Feed"
                    : isTr && tick.feed_badge_tr
                      ? tick.feed_badge_tr
                      : `${formatFeedState(tick.status || "LIVE", locale)}: ${tick.source}`}
              </span>
            )}
            {sig && (
              <span className="hidden md:inline-flex text-[10px] font-mono px-1.5 py-0.5 rounded bg-elevated border border-gold/40 text-gold items-center gap-1">
                <Lock className="w-2.5 h-2.5" />
                <span>{formatTrendLock(sig.direction, sig.htf_bias, locale)}</span>
              </span>
            )}
            {activeAnalysisStyle && (
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-gold/15 border border-gold/40 text-gold">
                {activeAnalysisStyle === "SCALP"
                  ? "SCALP 5D"
                  : activeAnalysisStyle === "SWING"
                    ? "SWING 4S"
                    : "GÜN İÇİ 15D"}
              </span>
            )}
          </div>
        ) : (
          <div className="flex items-center gap-2 shrink-0">
            <span className="font-mono text-sm font-bold text-ink">{selectedSymbol}</span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-short/15 border border-short/40 text-short">
              {isTr ? "VERİ AKIŞI BAĞLI DEĞİL" : "FEED DISCONNECTED"}
            </span>
          </div>
        )}
      </div>

      {/* Always-Visible Scrollable 7-Timeframe Strip + Range Pills + Desktop Chips / Mobile Popover */}
      <div className="relative z-20 px-2 sm:px-2.5 py-1 bg-panel/80 border-b border-hairline flex flex-wrap items-center justify-between gap-1.5 shrink-0">
        <div className="flex flex-wrap items-center gap-1.5 min-w-0 max-w-full">
          <div
            data-testid="pro-chart-timeframe-strip"
            className="flex flex-nowrap items-center gap-0.5 bg-canvas rounded-lg border border-hairline p-0.5 overflow-x-auto no-scrollbar max-w-full shrink-0"
          >
            {TIMEFRAMES.map((tf) => (
              <button
                key={tf.id}
                type="button"
                data-testid={`pro-tf-pill-${tf.id}`}
                onClick={() => setTimeframe(tf.id)}
                className={`px-1.5 sm:px-2 py-0.5 rounded text-[10px] sm:text-[11px] font-mono whitespace-nowrap shrink-0 transition-colors ${
                  timeframe === tf.id
                    ? "bg-elevated text-gold font-semibold"
                    : "text-muted hover:text-ink"
                }`}
              >
                {isTr ? tf.tr : tf.en}
              </button>
            ))}
          </div>

          <FavoritesBar symbol={selectedSymbol} onSelect={(sym) => setSelectedSymbol(sym)} />

          {novaControlsEl}

          <button
            type="button"
            data-testid="pro-candle-style-toggle"
            aria-pressed={isHa}
            onClick={() => setCandleStyle(isHa ? "CANDLE" : "HEIKIN_ASHI")}
            title={
              isHa
                ? "Heikin Ashi açık: mumlar ortalama fiyatla çizilir; giriş, stop ve hedefler gerçek fiyattır. Normal mumlara dön"
                : "Heikin Ashi mumlarına geç (trendi daha sade gösterir)"
            }
            className={`px-2 py-0.5 rounded-lg border text-[10px] sm:text-[11px] font-bold whitespace-nowrap shrink-0 transition-colors ${
              isHa ? "border-long/50 bg-long/10 text-long" : "border-hairline bg-canvas text-muted hover:text-ink"
            }`}
          >
            {isHa ? "Heikin Ashi ✓" : "Heikin Ashi"}
          </button>

          <div className="flex flex-nowrap items-center bg-canvas rounded-lg border border-hairline p-0.5 font-mono shrink-0">
            {(["1G", "1H", "1A", "3A"] as ChartHistoryRangeKey[]).map((rk) => (
              <button
                key={rk}
                type="button"
                data-testid={`pro-range-pill-${rk}`}
                onClick={() => setRangeKey(rk)}
                className={`px-1.5 py-0.5 rounded text-[10px] font-bold transition-colors ${
                  rangeKey === rk
                    ? "bg-[#152236] text-[#38BDF8] border border-[#38BDF8]/50"
                    : "text-muted hover:text-ink"
                }`}
              >
                {rk}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setShowPastSignals(!showPastSignals)}
            className={`hidden sm:inline-flex px-2 py-0.5 rounded text-[10.5px] border items-center gap-1 ${
              showPastSignals
                ? "bg-emerald-500/15 border-emerald-400/50 text-emerald-300"
                : "bg-canvas border-hairline text-muted"
            }`}
          >
            {showPastSignals ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
            <span>{immutableSignals ? `NFI ${immutableSignals.scorecard.total} sinyal · ${immutableSignals.scorecard.wins}✅/${immutableSignals.scorecard.losses}❌ (%${fmtFixed(immutableSignals.scorecard.win_rate_pct, 0, "0")})` : "NFI Sinyalleri"}</span>
          </button>

          <button
            type="button"
            data-testid="pro-toggle-click-plan-btn"
            onClick={() => {
              setProClickPlanMode((v) => {
                if (v) setProClickedPack(null);
                return !v;
              });
            }}
            className={`px-2 py-0.5 rounded text-[10.5px] border font-semibold whitespace-nowrap transition-colors ${
              proClickPlanMode
                ? "bg-[#0F243A] border-[#38BDF8] text-[#38BDF8]"
                : "bg-canvas border-hairline text-muted hover:text-ink"
            }`}
            title="Açıldığında grafikte tıkladığınız fiyata göre yapısal TP/SL planı çizer"
          >
            🎯 Tıkla TP/SL Planla
          </button>
        </div>

        <div className="flex flex-nowrap items-center gap-1.5 shrink-0">
          <div className="hidden md:flex flex-nowrap items-center gap-1.5">
            {OVERLAY_CHIPS.map((chip) => {
              const on = overlays[chip.key];
              return (
                <button
                  key={chip.key}
                  onClick={() => toggleOverlay(chip.key)}
                  className={`px-2 py-0.5 rounded text-[11px] border transition-colors shrink-0 ${
                    on
                      ? "bg-elevated border-gold/40 text-ink"
                      : "bg-canvas border-hairline text-muted hover:text-ink"
                  }`}
                >
                  {isTr ? chip.labelTr : chip.labelEn}
                </button>
              );
            })}
          </div>

          {/* Mobile Katmanlar (N) Popover */}
          <div className="md:hidden relative">
            <button
              type="button"
              data-testid="mobile-layers-btn"
              onClick={() => setLayersOpen((v) => !v)}
              className="h-7 px-2 rounded-lg bg-elevated border border-hairline text-[11px] font-medium text-ink inline-flex items-center gap-1 whitespace-nowrap"
            >
              <Layers className="w-3.5 h-3.5 text-gold" />
              <span>{isTr ? `Katmanlar (${activeOverlayCount})` : `Layers (${activeOverlayCount})`}</span>
            </button>

            {layersOpen && (
              <>
                <div className="fixed inset-0 z-30" onClick={() => setLayersOpen(false)} />
                <div className="absolute right-0 top-8 z-40 w-52 rounded-xl bg-[#0F141C] border border-[#253044] shadow-2xl p-2 space-y-1">
                  <div className="px-1.5 pb-1 border-b border-[#1E2636] text-[10px] font-semibold text-gold">
                    {isTr ? "Grafik Katmanları" : "Chart Overlays"}
                  </div>
                  {OVERLAY_CHIPS.map((chip) => {
                    const on = overlays[chip.key];
                    return (
                      <button
                        key={chip.key}
                        type="button"
                        onClick={() => toggleOverlay(chip.key)}
                        className={`w-full px-2 py-1.5 rounded-lg text-xs flex items-center justify-between transition-colors ${
                          on ? "bg-[#151C26] text-ink font-medium" : "text-muted hover:text-ink"
                        }`}
                      >
                        <span>{isTr ? chip.labelTr : chip.labelEn}</span>
                        {on && <Check className="w-3.5 h-3.5 text-gold" />}
                      </button>
                    );
                  })}
                </div>
              </>
            )}
          </div>

          <button
            onClick={() => void fetchAnalysis()}
            className="h-7 w-7 rounded-lg bg-elevated border border-hairline text-muted hover:text-ink flex items-center justify-center shrink-0"
            title={isTr ? "Grafiği ve katmanları yenile" : "Refresh chart & overlays"}
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loadingAnalysis ? "animate-spin text-gold" : ""}`} />
          </button>
        </div>
      </div>

      <ProChartSimulationStrip
        selectedSymbol={selectedSymbol}
        chartTimeframe={timeframe}
        liveBrokerOpenCount={execution?.open_positions?.length ?? 0}
        onSelectSymbol={(sym) => setSelectedSymbol(sym)}
        onSelectChartTimeframe={(tf) => setTimeframe(tf)}
      />

      {(signalHistoryError || immutableSignals?.scorecard.total === 0) && (
        <div data-testid="pro-signal-history-status" className="px-2.5 py-1 text-[10.5px] text-amber-200 bg-amber-500/10 border-b border-amber-400/25">
          {signalHistoryError
            ? "Geçmiş sinyaller yüklenemedi; bağlantı yenilenince tekrar denenecek."
            : "Bu aralıkta kapanmış mumdan onaylı AL/SAT sinyali yok. Daha eski sinyaller için 1H veya 1A seçin."}
        </div>
      )}

      <ExpertMarketCommentaryStrip
        commentary={proExpertCommentary}
        formingPreview={proFormingPreview}
        syncingLive={usingCachedCandles}
        viewMode={showPastSignals ? overlayViewMode : "LIVE_ONLY"}
        onChangeViewMode={(next) => {
          setOverlayViewMode(next);
          setShowPastSignals(next === "ALL_SIGNALS");
        }}
      />

      {chartFullscreen && (
        <div
          ref={fsHudRef}
          data-testid="chart-fullscreen-hud"
          className="fixed inset-x-0 top-0 z-[220] bg-panel/95 backdrop-blur border-b border-hairline px-2 py-1.5 pt-[calc(6px+var(--qe-safe-top,0px))] flex flex-wrap items-center gap-1.5"
        >
          <button
            type="button"
            data-testid="chart-fullscreen-exit"
            onClick={() => setChartFullscreen(false)}
            title={isTr ? "Tam ekrandan çık (Esc)" : "Exit full screen (Esc)"}
            className="flex items-center gap-1 px-2 py-1 rounded-lg border border-hairline bg-canvas text-ink text-[11px] font-bold hover:bg-elevated shrink-0"
          >
            <Minimize2 className="w-3.5 h-3.5" />
            <span>{isTr ? "Küçült" : "Exit"}</span>
          </button>
          <select
            data-testid="chart-fullscreen-symbol"
            value={selectedSymbol}
            onChange={(e) => setSelectedSymbol(e.target.value)}
            className="px-1.5 py-1 rounded-lg border border-hairline bg-canvas text-ink text-[11px] font-mono font-bold shrink-0 max-w-[8.5rem]"
            aria-label={isTr ? "Parite seç" : "Select symbol"}
          >
            {(instruments.some((i) => i.symbol === selectedSymbol) ? instruments : [{ symbol: selectedSymbol } as (typeof instruments)[number], ...instruments]).map((i) => (
              <option key={i.symbol} value={i.symbol}>
                {i.symbol}
              </option>
            ))}
          </select>
          <span className="font-mono text-[11px] font-bold tabular-nums text-ink shrink-0">
            {isFiniteNum(tick?.price) ? tick.price.toFixed(dec) : "—"}
          </span>
          {isFiniteNum(tick?.change_24h_pct) && (
            <span className={`font-mono text-[10.5px] tabular-nums shrink-0 ${tick.change_24h_pct >= 0 ? "text-long" : "text-short"}`}>
              {tick.change_24h_pct >= 0 ? "+" : ""}
              {tick.change_24h_pct.toFixed(2)}%
            </span>
          )}
          <div
            data-testid="chart-fullscreen-tf-strip"
            className="flex flex-nowrap items-center gap-0.5 bg-canvas rounded-lg border border-hairline p-0.5 overflow-x-auto no-scrollbar max-w-full shrink-0"
          >
            {TIMEFRAMES.map((tf) => (
              <button
                key={tf.id}
                type="button"
                data-testid={`fs-tf-pill-${tf.id}`}
                onClick={() => setTimeframe(tf.id)}
                className={`px-1.5 py-0.5 rounded text-[10.5px] font-mono whitespace-nowrap shrink-0 ${
                  timeframe === tf.id ? "bg-elevated text-gold font-semibold" : "text-muted hover:text-ink"
                }`}
              >
                {isTr ? tf.tr : tf.en}
              </button>
            ))}
          </div>
          <div className="flex flex-nowrap items-center bg-canvas rounded-lg border border-hairline p-0.5 font-mono shrink-0">
            {(["1G", "1H", "1A", "3A"] as ChartHistoryRangeKey[]).map((rk) => (
              <button
                key={rk}
                type="button"
                data-testid={`fs-range-pill-${rk}`}
                onClick={() => setRangeKey(rk)}
                className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                  rangeKey === rk ? "bg-[#152236] text-[#38BDF8] border border-[#38BDF8]/50" : "text-muted hover:text-ink"
                }`}
              >
                {rk}
              </button>
            ))}
          </div>
          {novaControlsEl}
          <button
            type="button"
            data-testid="fs-candle-style-toggle"
            aria-pressed={isHa}
            onClick={() => setCandleStyle(isHa ? "CANDLE" : "HEIKIN_ASHI")}
            className={`px-2 py-0.5 rounded-lg border text-[10.5px] font-bold whitespace-nowrap shrink-0 ${
              isHa ? "border-long/50 bg-long/10 text-long" : "border-hairline bg-canvas text-muted hover:text-ink"
            }`}
          >
            {isHa ? "Heikin Ashi ✓" : "Heikin Ashi"}
          </button>
        </div>
      )}

      {/* 60fps Lightweight Charts Canvas — ergonomic mobile min-height & strict overflow containment */}
      <div
        ref={proCanvasBoxRef}
        onPointerDown={handleProPointerDown}
        onPointerUp={handleProPointerUp}
        className={
          chartFullscreen
            ? "fixed inset-x-0 bottom-0 z-[200] bg-canvas overflow-hidden touch-none"
            : "relative flex-1 min-h-[250px] sm:min-h-[360px] overflow-hidden touch-none"
        }
        style={chartFullscreen ? { top: fsHudHeight } : undefined}
      >
        <div ref={containerRef} className="absolute inset-0 w-full h-full" />

        {!chartFullscreen && (
        <button
          type="button"
          data-testid="chart-fullscreen-btn"
          onPointerDown={(e) => e.stopPropagation()}
          onPointerUp={(e) => e.stopPropagation()}
          onClick={(e) => {
            e.stopPropagation();
            setChartFullscreen((v) => !v);
          }}
          title={chartFullscreen ? (isTr ? "Tam ekrandan çık" : "Exit full screen") : isTr ? "Grafiği tam ekran yap" : "Full screen chart"}
          aria-label={chartFullscreen ? (isTr ? "Tam ekrandan çık" : "Exit full screen") : isTr ? "Grafiği tam ekran yap" : "Full screen chart"}
          className="absolute top-2 left-2 z-[210] flex items-center gap-1 px-2 py-1.5 rounded-lg border border-hairline bg-panel/90 text-ink text-[11px] font-bold shadow-lg backdrop-blur hover:bg-elevated"
        >
          {chartFullscreen ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
          <span>{chartFullscreen ? (isTr ? "Küçült" : "Exit") : isTr ? "Tam Ekran" : "Full"}</span>
        </button>
        )}

        <ChartSignalOverlay
          chartRef={chartRef}
          candleSeriesRef={candleSeriesRef}
          containerRef={containerRef}
          candles={activeCandlesForOverlay}
          decimals={dec}
          activeSetup={proActiveOverlaySetup}
          draftClickPlan={proDraftClickPlan}
          onFlipDraftDirection={() => {
            if (!proClickedPack) return;
            const nextDir = proClickedPack.active.direction === "BUY" ? "SELL" : "BUY";
            triggerProClickedPlan(proClickedPack.clicked_entry_price, nextDir);
          }}
          onClearDraftPlan={() => setProClickedPack(null)}
          formingPreview={proFormingPreview}
          historicalSignals={[]}
          viewMode={showPastSignals ? overlayViewMode : "LIVE_ONLY"}
          inspectedApexSignal={hoveredSignal?.id.startsWith("apex-") ? hoveredSignal : null}
        />

        {hoveredSignal && <SignalHoverCard signal={hoveredSignal} decimals={dec} />}
        {novaOn && <NovaSignalClarityCard pack={novaLayer.pack} decimals={dec} />}

        {/* Classic MT5 One-Click Chart Lot Bar */}
        <div className="hidden sm:block">
          <MT5LotQuickBar
            symbol={selectedSymbol}
            bid={tick?.bid}
            ask={tick?.ask}
            price={tick?.price}
            decimals={dec}
            lotSize={selectedLotBySymbol[selectedSymbol] ?? getLotSpec(selectedSymbol).minLot}
            tradeAmountUsd={selectedUsdBySymbol[selectedSymbol] ?? defaultUsd}
            balanceUsd={execution?.balance?.equity ?? 100}
            usedMarginUsd={(execution?.open_positions ?? []).reduce((a, p) => a + (p.margin_used ?? 0), 0)}
            cryptoLeverage={execution?.guardrails.max_leverage ?? 3}
            mt5MarginLeverage={(execution?.guardrails.mt5_account_leverage ?? 200) as Mt5MarginLeverage}
            stopLoss={sig?.stop_loss}
            tp2Price={sig?.tp2}
            aiBias={sig?.direction ?? null}
            aiConfidencePct={sig?.confidence ?? null}
            onLotChange={(nextLot) => setSelectedLot(selectedSymbol, nextLot)}
            onTradeAmountUsdChange={(nextUsd) => setSelectedUsd(selectedSymbol, nextUsd)}
            onExecuteSide={(side, lotVal, usdVal) => void executeManualLotOrder(selectedSymbol, side, lotVal, usdVal)}
          />
        </div>
        {!analysis && !usingCachedCandles && analysisError && (
          <div className="absolute inset-0 z-20 bg-canvas/95 flex flex-col items-center justify-center p-6 text-center gap-3">
            <div className="w-10 h-10 rounded-full bg-short/15 border border-short/40 flex items-center justify-center">
              <WifiOff className="w-5 h-5 text-short" />
            </div>
            <div className="font-mono text-sm font-bold text-short">
              {isTr ? `VERİ AKIŞI BAĞLI DEĞİL — ${selectedSymbol}` : `FEED DISCONNECTED — ${selectedSymbol}`}
            </div>
            <p className="text-xs text-muted max-w-md">{analysisError}</p>
            <button
              onClick={() => void fetchAnalysis()}
              className="h-8 px-3 rounded bg-elevated hover:bg-hairline border border-hairline text-xs text-ink font-medium flex items-center gap-1.5"
            >
              <RefreshCw className={`w-3.5 h-3.5 text-gold ${loadingAnalysis ? "animate-spin" : ""}`} />
              <span>{isTr ? "Canlı Akışı Yenile" : "Retry Real Feed"}</span>
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
