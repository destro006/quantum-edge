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
  type SeriesMarker,
  type Time,
} from "lightweight-charts";
import type { PersonalChartMarker, PersonalConfig, PersonalSignalsResponse } from "@/lib/personalApi";

const TF_SEC: Record<string, number> = {
  "5m": 300,
  "15m": 900,
  "1h": 3600,
  "4h": 14400,
};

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
}: {
  data: PersonalSignalsResponse | null;
  config: PersonalConfig;
  liveTick?: { price: number; bid: number; ask: number; timestamp: number } | null;
  extraTestMarkers?: { time: number; direction: "BUY" | "SELL"; pnl_r: number; outcome: string }[];
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const stUpRef = useRef<ISeriesApi<"Line"> | null>(null);
  const stDownRef = useRef<ISeriesApi<"Line"> | null>(null);
  const rsiUpRef = useRef<ISeriesApi<"Line"> | null>(null);
  const rsiLoRef = useRef<ISeriesApi<"Line"> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);

  const stochWrapRef = useRef<HTMLDivElement | null>(null);
  const stochChartRef = useRef<IChartApi | null>(null);
  const stochKRef = useRef<ISeriesApi<"Line"> | null>(null);
  const stochDRef = useRef<ISeriesApi<"Line"> | null>(null);

  const lastBarRef = useRef<{ time: number; open: number; high: number; low: number; close: number } | null>(null);
  const lastKeyRef = useRef<string>("");

  const [hoveredMarker, setHoveredMarker] = useState<PersonalChartMarker | null>(null);
  const [countdown, setCountdown] = useState<string>("00:00");

  const markerByTime = useMemo(() => {
    const map = new Map<number, PersonalChartMarker>();
    for (const m of data?.markers ?? []) {
      map.set(m.trigger_time, m);
    }
    return map;
  }, [data?.markers]);
  const markerByTimeRef = useRef(markerByTime);
  markerByTimeRef.current = markerByTime;

  // Candle countdown timer updated cleanly once per second
  useEffect(() => {
    const tf = data?.timeframe || config.default_timeframe || "5m";
    const step = TF_SEC[tf] ?? 300;
    const updateClock = () => {
      const nowSec = Math.floor(Date.now() / 1000);
      const rem = step - (nowSec % step);
      const mm = String(Math.floor(rem / 60)).padStart(2, "0");
      const ss = String(rem % 60).padStart(2, "0");
      setCountdown(`${mm}:${ss}`);
    };
    updateClock();
    const id = setInterval(updateClock, 1000);
    return () => clearInterval(id);
  }, [data?.timeframe, config.default_timeframe]);

  // Main Lightweight Charts setup + ResizeObserver for fold/unfold responsiveness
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
        vertLines: { color: "rgba(30, 39, 51, 0.35)" },
        horzLines: { color: "rgba(30, 39, 51, 0.35)" },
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
    stUpRef.current = stUp;
    stDownRef.current = stDown;
    rsiUpRef.current = rsiUp;
    rsiLoRef.current = rsiLo;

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

  // Optional StochRSI sub-chart
  useEffect(() => {
    const el = stochWrapRef.current;
    if (!config.show_stoch_rsi || !el) {
      if (stochChartRef.current) {
        stochChartRef.current.remove();
        stochChartRef.current = null;
      }
      return;
    }
    const sc = createChart(el, {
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
    const kLine = sc.addLineSeries({ color: "#38BDF8", lineWidth: 1, priceLineVisible: false });
    const dLine = sc.addLineSeries({ color: "#F59E0B", lineWidth: 1, priceLineVisible: false });
    stochChartRef.current = sc;
    stochKRef.current = kLine;
    stochDRef.current = dLine;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        const h = Math.floor(entry.contentRect.height);
        if (w > 0 && h > 0) sc.applyOptions({ width: w, height: h });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      sc.remove();
      stochChartRef.current = null;
    };
  }, [config.show_stoch_rsi]);

  // Apply candles, permanent Buy/Sell markers, TP/SL lines, and visual overlays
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

    // Permanent non-deleting Buy/Sell markers + optional scoped test markers
    const markers: SeriesMarker<Time>[] = [];
    if (config.show_past_markers) {
      for (const m of data.markers) {
        markers.push({
          time: m.trigger_time as unknown as Time,
          position: m.direction === "BUY" ? "belowBar" : "aboveBar",
          color: m.direction === "BUY" ? "#00C896" : "#F2495C",
          shape: m.direction === "BUY" ? "arrowUp" : "arrowDown",
          text: m.direction === "BUY" ? "Al" : "Sat",
        });
      }
    }
    for (const tm of extraTestMarkers) {
      markers.push({
        time: tm.time as unknown as Time,
        position: tm.direction === "BUY" ? "belowBar" : "aboveBar",
        color: "#D4A84B",
        shape: "circle",
        text: `Test ${tm.direction === "BUY" ? "Al" : "Sat"}`,
      });
    }
    markers.sort((a, b) => Number(a.time) - Number(b.time));
    cs.setMarkers(markers);

    // Supertrend
    if (config.show_supertrend && data.overlays?.supertrend?.length) {
      const upPts = data.overlays.supertrend
        .filter((p) => p.trend === "UP")
        .map((p) => ({ time: p.time as unknown as Time, value: p.value }));
      const dnPts = data.overlays.supertrend
        .filter((p) => p.trend === "DOWN")
        .map((p) => ({ time: p.time as unknown as Time, value: p.value }));
      stUpRef.current?.setData(upPts);
      stDownRef.current?.setData(dnPts);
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

    // StochRSI sub-chart
    if (config.show_stoch_rsi && stochKRef.current && stochDRef.current && data.overlays?.stoch_rsi?.length) {
      stochKRef.current.setData(data.overlays.stoch_rsi.map((p) => ({ time: p.time as unknown as Time, value: p.k })));
      stochDRef.current.setData(data.overlays.stoch_rsi.map((p) => ({ time: p.time as unknown as Time, value: p.d })));
    }

    // On-chart TP / SL / Giriş horizontal lines
    for (const pl of priceLinesRef.current) {
      try {
        cs.removePriceLine(pl);
      } catch {
        // ignore
      }
    }
    priceLinesRef.current = [];

    if (config.show_tp_sl_lines && data.active_signal) {
      const s = data.active_signal;
      const defs = [
        { price: s.entry_price, color: "#E6EDF3", title: "Giriş", style: LineStyle.Solid },
        { price: s.sl_price, color: "#F2495C", title: "SL (Durdur)", style: LineStyle.Dashed },
        { price: s.tp1_price, color: "#00C896", title: "TP1", style: LineStyle.Dashed },
        { price: s.tp2_price, color: "#00C896", title: "TP2 (Hedef)", style: LineStyle.Dashed },
      ];
      for (const lv of defs) {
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

    if (isNew) {
      lastKeyRef.current = key;
      chart.timeScale().fitContent();
    }
  }, [data, config, extraTestMarkers]);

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
    try {
      cs.update(upd);
    } catch {
      // ignore unmount
    }
  }, [liveTick, data]);

  const dec = data?.decimals ?? 2;
  const bid = liveTick?.bid ?? data?.tick?.bid;
  const ask = liveTick?.ask ?? data?.tick?.ask;

  return (
    <div className="flex-1 flex flex-col min-w-0 min-h-0 bg-canvas overflow-hidden relative">
      <div
        data-testid="personal-chart-canvas"
        className="relative flex-1 min-h-[380px] overflow-hidden"
      >
        <div ref={wrapRef} className="absolute inset-0 w-full h-full" />

        {/* Live Bid/Ask Price Pill + Candle Countdown Overlay */}
        <div className="pointer-events-none absolute top-2.5 right-14 z-10 flex items-center gap-1.5 text-[10px] font-mono tabular-nums">
          {ask !== undefined && (
            <span className="px-1.5 py-0.5 rounded bg-long/15 border border-long/40 text-long">
              Al {ask.toFixed(dec)}
            </span>
          )}
          {bid !== undefined && (
            <span className="px-1.5 py-0.5 rounded bg-short/15 border border-short/40 text-short">
              Sat {bid.toFixed(dec)}
            </span>
          )}
          <span className="px-1.5 py-0.5 rounded bg-panel/90 border border-hairline text-gold">
            ⏱ {countdown}
          </span>
        </div>

        {/* Hover/Tap Grouped Tooltip for Historical Non-Deleting Buy/Sell Markers */}
        {hoveredMarker && (
          <div className="pointer-events-none absolute bottom-3 left-3 z-20 px-3 py-2 rounded-lg bg-panel/95 border border-gold/40 shadow-xl text-xs font-mono space-y-0.5">
            <div className="flex items-center gap-2">
              <span className={hoveredMarker.direction === "BUY" ? "text-long font-bold" : "text-short font-bold"}>
                {hoveredMarker.direction === "BUY" ? "AL (Buy)" : "SAT (Sell)"}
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

      {config.show_stoch_rsi && (
        <div className="h-[100px] border-t border-hairline bg-panel relative shrink-0 overflow-hidden">
          <span className="absolute top-1 left-2 z-10 text-[10px] font-mono text-muted">Stoch RSI (14,3,3)</span>
          <div ref={stochWrapRef} className="w-full h-full" />
        </div>
      )}
    </div>
  );
});
