"use client";

import { memo, useEffect, useMemo, useRef, useState } from "react";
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
import type { EditableOrderLevels } from "@/components/personal/PersonalActionDock";
import { MT5LotQuickBar } from "@/components/MT5LotQuickBar";
import { ZonePrimitive } from "@/components/ZonePrimitive";
import type { Mt5MarginLeverage } from "@/lib/lots";
import type { PersonalChartMarker, PersonalConfig, PersonalSignalsResponse } from "@/lib/personalApi";
import type { ChartZoneOverlay } from "@/lib/types";

const TF_SEC: Record<string, number> = {
  "1m": 60,
  "5m": 300,
  "15m": 900,
  "1h": 3600,
  "4h": 14400,
  "1d": 86400,
};

type OscKey = "rsi" | "macd" | "stoch_rsi" | "atr";

function statusLabelTr(status: string, outcomeR: number): string {
  if (status === "TP2_HIT" || status === "TP1_HIT") return `Kâr Al (+${outcomeR.toFixed(1)}R)`;
  if (status === "SL_HIT") return "Zarar Durdur (-1.0R)";
  if (status === "ACTIVE") return "Aktif Sinyal";
  return `Tamamlandı (${outcomeR >= 0 ? "+" : ""}${outcomeR.toFixed(1)}R)`;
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
  onLotChange,
  onTradeAmountUsdChange,
  onExecuteSide,
}: {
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
  onLotChange?: (nextLot: number) => void;
  onTradeAmountUsdChange?: (nextUsd: number) => void;
  onExecuteSide?: (side: "BUY" | "SELL", lotSize?: number, budgetUsd?: number) => void;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const stUpRef = useRef<ISeriesApi<"Line"> | null>(null);
  const stDownRef = useRef<ISeriesApi<"Line"> | null>(null);
  const rsiUpRef = useRef<ISeriesApi<"Line"> | null>(null);
  const rsiLoRef = useRef<ISeriesApi<"Line"> | null>(null);
  const customLinesRef = useRef<Map<string, ISeriesApi<"Line">>>(new Map());
  const zonePrimitiveRef = useRef<ZonePrimitive | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);

  const oscWrapRef = useRef<HTMLDivElement | null>(null);
  const oscChartRef = useRef<IChartApi | null>(null);
  const oscLineARef = useRef<ISeriesApi<"Line"> | null>(null);
  const oscLineBRef = useRef<ISeriesApi<"Line"> | null>(null);
  const oscHistRef = useRef<ISeriesApi<"Histogram"> | null>(null);

  const lastBarRef = useRef<{ time: number; open: number; high: number; low: number; close: number } | null>(null);
  const lastKeyRef = useRef<string>("");
  const tickRafRef = useRef<number | null>(null);

  const [hoveredMarker, setHoveredMarker] = useState<PersonalChartMarker | null>(null);
  const [countdown, setCountdown] = useState<string>("00:00");
  const [activeOscTab, setActiveOscTab] = useState<OscKey>("stoch_rsi");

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

  const markerByTime = useMemo(() => {
    const map = new Map<number, PersonalChartMarker>();
    for (const m of data?.markers ?? []) {
      map.set(m.trigger_time, m);
    }
    return map;
  }, [data?.markers]);
  const markerByTimeRef = useRef(markerByTime);
  markerByTimeRef.current = markerByTime;

  // Candle countdown timer updated once per second
  useEffect(() => {
    const tf = data?.timeframe || config.default_timeframe || "5m";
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
  }, [data?.timeframe, config.default_timeframe]);

  // Main Lightweight Charts setup + ResizeObserver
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
        setHoveredMarker(null);
        return;
      }
      const match = markerByTimeRef.current.get(param.time) ?? null;
      setHoveredMarker(match);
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
      chart.remove();
      chartRef.current = null;
    };
  }, []);

  // Collapsible Lower Oscillator Pane (RSI / MACD / Stoch RSI / ATR)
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

  // Apply candles, custom indicator instances, SMC zones, markers, and TP/SL lines
  useEffect(() => {
    const cs = candleRef.current;
    const chart = chartRef.current;
    if (!cs || !chart || !data || data.candles.length === 0) return;

    const key = `${data.symbol}:${data.timeframe}`;
    const isNew = lastKeyRef.current !== key;

    const candleData = data.candles.map((c) => ({
      time: c.time as unknown as Time,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }));
    cs.setData(candleData);
    const tail = data.candles[data.candles.length - 1];
    lastBarRef.current = { time: tail.time, open: tail.open, high: tail.high, low: tail.low, close: tail.close };

    // Permanent non-deleting BUY/SELL transition markers + optional scoped test markers
    const markers: SeriesMarker<Time>[] = [];
    const showBuySell = config.show_buy_sell_signals ?? config.show_past_markers;
    const isAiSigMode = Boolean(config.buy_sell_ai_mode || data.buy_sell_ai_mode);
    if (showBuySell) {
      for (const m of data.markers) {
        const showConf = (isAiSigMode || m.source === "AI") && m.confidence_pct && m.confidence_pct > 0;
        markers.push({
          time: m.trigger_time as unknown as Time,
          position: m.direction === "BUY" ? "belowBar" : "aboveBar",
          color: m.direction === "BUY" ? "#00C896" : "#F2495C",
          shape: m.direction === "BUY" ? "arrowUp" : "arrowDown",
          text: showConf ? `${m.direction} %${m.confidence_pct}` : m.direction,
        });
      }
    }
    for (const tm of extraTestMarkers) {
      markers.push({
        time: tm.time as unknown as Time,
        position: tm.direction === "BUY" ? "belowBar" : "aboveBar",
        color: "#D4A84B",
        shape: "circle",
        text: `Test ${tm.direction}`,
      });
    }
    markers.sort((a, b) => Number(a.time) - Number(b.time));
    cs.setMarkers(markers);

    // Supertrend (emit whitespace on non-matching bars so Lightweight Charts never draws diagonal lines across candles)
    if (config.show_supertrend && data.overlays?.supertrend?.length) {
      const stPts = data.overlays.supertrend;
      stUpRef.current?.setData(
        stPts.map((p): LineData<Time> | WhitespaceData<Time> =>
          p.trend === "UP"
            ? { time: p.time as unknown as Time, value: p.value }
            : { time: p.time as unknown as Time }
        )
      );
      stDownRef.current?.setData(
        stPts.map((p): LineData<Time> | WhitespaceData<Time> =>
          p.trend === "DOWN"
            ? { time: p.time as unknown as Time, value: p.value }
            : { time: p.time as unknown as Time }
        )
      );
    } else {
      stUpRef.current?.setData([]);
      stDownRef.current?.setData([]);
    }

    // RSI Bands
    if (config.show_rsi_bands && data.overlays?.rsi_upper?.length) {
      rsiUpRef.current?.setData(data.overlays.rsi_upper.map((p) => ({ time: p.time as unknown as Time, value: p.value })));
      rsiLoRef.current?.setData(data.overlays.rsi_lower.map((p) => ({ time: p.time as unknown as Time, value: p.value })));
    } else {
      rsiUpRef.current?.setData([]);
      rsiLoRef.current?.setData([]);
    }

    // Dynamic Multi-Instance Line Overlays (EMA / SMA / VWAP / Bollinger)
    const customLines = data.overlays?.custom_lines ?? [];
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
      s.setData(line.points.map((p) => ({ time: p.time as unknown as Time, value: p.value })));
    }

    // SMC Zones (Order Blocks + Fair Value Gaps)
    const zones = (data.overlays?.smc_zones ?? []) as unknown as ChartZoneOverlay[];
    zonePrimitiveRef.current?.setZones(zones);

    // Oscillator sub-chart data
    if (effectiveOsc && oscLineARef.current && oscLineBRef.current && oscHistRef.current) {
      const osc = data.overlays?.oscillators;
      if (effectiveOsc === "rsi" && osc?.rsi?.points?.length) {
        oscHistRef.current.setData([]);
        oscLineARef.current.setData(osc.rsi.points.map((p) => ({ time: p.time as unknown as Time, value: p.value })));
        oscLineBRef.current.setData([]);
      } else if (effectiveOsc === "macd" && osc?.macd?.points?.length) {
        oscHistRef.current.setData(
          osc.macd.points.map((p) => ({
            time: p.time as unknown as Time,
            value: p.hist,
            color: p.hist >= 0 ? "rgba(0, 200, 150, 0.55)" : "rgba(242, 73, 92, 0.55)",
          }))
        );
        oscLineARef.current.setData(osc.macd.points.map((p) => ({ time: p.time as unknown as Time, value: p.macd })));
        oscLineBRef.current.setData(osc.macd.points.map((p) => ({ time: p.time as unknown as Time, value: p.signal })));
      } else if (effectiveOsc === "atr" && osc?.atr?.points?.length) {
        oscHistRef.current.setData([]);
        oscLineARef.current.setData(osc.atr.points.map((p) => ({ time: p.time as unknown as Time, value: p.value })));
        oscLineBRef.current.setData([]);
      } else if (data.overlays?.stoch_rsi?.length) {
        oscHistRef.current.setData([]);
        oscLineARef.current.setData(data.overlays.stoch_rsi.map((p) => ({ time: p.time as unknown as Time, value: p.k })));
        oscLineBRef.current.setData(data.overlays.stoch_rsi.map((p) => ({ time: p.time as unknown as Time, value: p.d })));
      }
    }

    // On-chart Giriş / TP / SL horizontal lines (synced live with ActionDock editable inputs!) + SMC Liquidity
    for (const pl of priceLinesRef.current) {
      try {
        cs.removePriceLine(pl);
      } catch {
        // ignore
      }
    }
    priceLinesRef.current = [];

    if (config.show_tp_sl_lines && (editableLevels || data.active_signal)) {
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

    if (data.overlays?.smc_liquidity) {
      const liq = data.overlays.smc_liquidity;
      priceLinesRef.current.push(
        cs.createPriceLine({
          price: liq.ref_high,
          color: "#F2495C",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: false,
          title: "BSL",
        }),
        cs.createPriceLine({
          price: liq.ref_low,
          color: "#00C896",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: false,
          title: "SSL",
        })
      );
    }

    if (isNew) {
      lastKeyRef.current = key;
      chart.timeScale().fitContent();
    }
  }, [data, config, extraTestMarkers, editableLevels, effectiveOsc]);

  // 60fps imperative series.update()
  useEffect(() => {
    const cs = candleRef.current;
    const base = lastBarRef.current;
    if (!cs || !base || !liveTick || !data) return;
    const step = TF_SEC[data.timeframe] ?? 300;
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
    if (tickRafRef.current !== null) {
      window.cancelAnimationFrame(tickRafRef.current);
    }
    tickRafRef.current = window.requestAnimationFrame(() => {
      tickRafRef.current = null;
      try {
        candleRef.current?.update(upd);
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
  }, [liveTick, data]);

  const dec = data?.decimals ?? 2;
  const bid = liveTick?.bid ?? data?.tick?.bid;
  const ask = liveTick?.ask ?? data?.tick?.ask;
  const activeLegends = useMemo(() => {
    const seen = new Set<string>();
    const out: { label: string; color: string }[] = [];
    for (const l of data?.overlays?.custom_lines ?? []) {
      const base = l.type === "BOLLINGER" ? "BB" : l.label;
      if (!seen.has(base)) {
        seen.add(base);
        out.push({ label: base, color: l.color });
      }
    }
    return out.slice(0, 6);
  }, [data?.overlays?.custom_lines]);

  return (
    <div className="flex-1 flex flex-col min-w-0 min-h-0 bg-canvas overflow-hidden relative">
      <div
        data-testid="personal-chart-canvas"
        className="relative flex-1 min-h-[260px] overflow-hidden"
      >
        <div ref={wrapRef} className="absolute inset-0 w-full h-full" />

        {/* Classic MT5 One-Click Chart Lot Bar (sm+ so compact phone keeps full chart canvas) */}
        {data?.symbol && onLotChange && onExecuteSide && (
          <div className="hidden sm:block">
            <MT5LotQuickBar
              symbol={data.symbol}
              bid={bid}
              ask={ask}
              price={liveTick?.price ?? data.tick?.price}
              decimals={dec}
              lotSize={lotSize}
              tradeAmountUsd={tradeAmountUsd}
              balanceUsd={balanceUsd}
              usedMarginUsd={usedMarginUsd}
              cryptoLeverage={config.max_leverage || 3}
              mt5MarginLeverage={mt5MarginLeverage}
              stopLoss={editableLevels?.sl ?? data.active_signal?.sl_price}
              tp2Price={editableLevels?.tp2 ?? data.active_signal?.tp2_price}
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

        {/* Subtle Active Indicators Legend + ✨ AI BUY/SELL Badge */}
        {(activeLegends.length > 0 || config.buy_sell_ai_mode) && (
          <>
            <div className="sm:hidden pointer-events-none absolute top-2 left-2 z-10 flex items-center gap-1 text-[10px] font-mono">
              {config.buy_sell_ai_mode && (
                <span
                  data-testid="chart-ai-buysell-badge-mobile"
                  className="px-1.5 py-0.5 rounded-md bg-emerald-500/20 border border-emerald-400/60 text-emerald-300 font-semibold"
                >
                  ✨ AI BUY/SELL
                </span>
              )}
              {activeLegends.length > 0 && (
                <span className="px-1.5 py-0.5 rounded-md bg-[#0B0F17]/90 border border-[#1E2636] text-gold">
                  📈 {activeLegends.length} İndikatör
                </span>
              )}
            </div>
            <div className="hidden sm:flex pointer-events-none absolute top-2.5 left-3 z-10 flex-wrap items-center gap-1.5 text-[10px] font-mono">
              {config.buy_sell_ai_mode && (
                <span
                  data-testid="chart-ai-buysell-badge"
                  className="px-2 py-0.5 rounded-md bg-emerald-500/20 border border-emerald-400/65 text-emerald-300 font-semibold shadow-[0_0_12px_rgba(16,185,129,0.2)]"
                >
                  ✨ AI BUY/SELL Aktif
                </span>
              )}
              {activeLegends.map((lg) => (
                <span
                  key={lg.label}
                  className="px-1.5 py-0.5 rounded bg-[#0B0F17]/85 border border-[#1E2636]"
                  style={{ color: lg.color }}
                >
                  {lg.label}
                </span>
              ))}
            </div>
          </>
        )}

        {/* Live Bid/Ask Price Pill (sm+ only; shown in mobile thumb buttons on < sm) + Candle Countdown */}
        <div className="pointer-events-none absolute top-2 sm:top-2.5 right-14 z-10 flex items-center gap-1.5 text-[10px] font-mono tabular-nums">
          {ask !== undefined && (
            <span className="hidden sm:inline-flex px-1.5 py-0.5 rounded bg-long/15 border border-long/40 text-long">
              BUY {ask.toFixed(dec)}
            </span>
          )}
          {bid !== undefined && (
            <span className="hidden sm:inline-flex px-1.5 py-0.5 rounded bg-short/15 border border-short/40 text-short">
              SELL {bid.toFixed(dec)}
            </span>
          )}
          <span className="px-1.5 py-0.5 rounded bg-panel/90 border border-hairline text-gold">
            ⏱ {countdown}
          </span>
        </div>

        {/* Hover/Tap Tooltip for Historical Non-Deleting Buy/Sell Markers */}
        {hoveredMarker && (
          <div className="pointer-events-none absolute bottom-3 left-3 z-20 px-3 py-2 rounded-lg bg-panel/95 border border-gold/40 shadow-xl text-xs font-mono space-y-0.5">
            <div className="flex items-center gap-2">
              <span className={hoveredMarker.direction === "BUY" ? "text-long font-bold" : "text-short font-bold"}>
                {hoveredMarker.direction}
                {hoveredMarker.confidence_pct ? ` %${hoveredMarker.confidence_pct}` : ""}
              </span>
              <span className="text-muted">•</span>
              <span className="text-gold">{statusLabelTr(hoveredMarker.status, hoveredMarker.outcome_r)}</span>
            </div>
            <div className="text-[11px] text-ink tabular-nums">
              Giriş: {hoveredMarker.entry_price} • TP: {hoveredMarker.tp2_price} • SL: {hoveredMarker.sl_price}
            </div>
          </div>
        )}
      </div>

      {/* Collapsible Bottom Oscillator Sub-Pane */}
      {effectiveOsc && (
        <div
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
