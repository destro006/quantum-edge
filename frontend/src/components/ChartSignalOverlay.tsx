"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type MutableRefObject } from "react";
import type { IChartApi, ISeriesApi, Time } from "lightweight-charts";
import type {
  ExpertMarketCommentary,
  FormingCandidatePreview,
  ImmutableSignalRecord,
} from "@/lib/chartDeepApi";

export type OverlaySignalViewMode = "LIVE_ONLY" | "ALL_SIGNALS";

export interface ActivePositionOverlaySetup {
  direction: "BUY" | "SELL";
  barTs: number;
  entryPrice: number;
  slPrice: number;
  tp1Price: number;
  tp2Price: number;
  scorePct: number;
  evR: number;
  rrRatio: number;
  reasonTr?: string;
}

export interface OverlayCandleItem {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
}

interface PositionedBadge {
  key: string;
  x: number;
  y: number;
  isAbove: boolean;
  kind: "LIVE_BUY" | "LIVE_SELL" | "FORMING" | "HIST_WIN_BUY" | "HIST_WIN_SELL" | "HIST_SL" | "HIST_OPEN_BUY" | "HIST_OPEN_SELL";
  label: string;
  priority: number;
}

interface BoxCoords {
  left: number;
  width: number;
  profitTop: number;
  profitHeight: number;
  stopTop: number;
  stopHeight: number;
  entryY: number;
  tp1Y: number | null;
  tp2Y: number;
  slY: number;
  isBuy: boolean;
}

function clampNum(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function formatCountdownSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

export function ExpertMarketCommentaryStrip({
  commentary,
  formingPreview,
  countdownText,
  viewMode,
  onChangeViewMode,
}: {
  commentary?: ExpertMarketCommentary | null;
  formingPreview?: FormingCandidatePreview | null;
  countdownText?: string;
  viewMode: OverlaySignalViewMode;
  onChangeViewMode: (next: OverlaySignalViewMode) => void;
}) {
  const verdict = commentary?.verdict ?? (formingPreview ? "PUSUDA_BEKLE" : "PUSUDA_BEKLE");
  const isBuy = verdict === "ONAYLI_AL";
  const isSell = verdict === "ONAYLI_SAT";

  const badgeText =
    commentary?.badge_tr ||
    (isBuy
      ? "🟢 ONAYLI AL"
      : isSell
        ? "🔴 ONAYLI SAT"
        : formingPreview
          ? `⏳ PUSUDA BEKLE — Mum Kapanışı (${countdownText || formatCountdownSec(formingPreview.seconds_to_close)})`
          : "⏳ PUSUDA BEKLE — Orta Bant / Mum Kapanışı Bekleniyor");

  const reasonText =
    commentary?.reason_tr ||
    formingPreview?.reason_tr ||
    "Fiyat kurumsal ilgi bölgesi (PDH/PDL, Killzone veya FVG) onayı için izleniyor.";

  return (
    <div
      data-chart-ui="true"
      data-testid="expert-market-commentary-strip"
      className={`px-2.5 py-1 border-b flex flex-wrap sm:flex-nowrap items-center justify-between gap-2 text-[11px] shrink-0 ${
        isBuy
          ? "bg-[#061A14]/95 border-[#00E699]/40"
          : isSell
            ? "bg-[#1E0911]/95 border-[#FF3366]/40"
            : "bg-[#090E17]/95 border-[#1E293B]"
      }`}
    >
      <div className="flex items-center gap-2 min-w-0 flex-1">
        <span
          className={`px-2 py-0.5 rounded-md font-mono text-[10.5px] font-extrabold whitespace-nowrap shrink-0 border ${
            isBuy
              ? "bg-[#00E699] text-[#04130D] border-[#00F5A0] shadow-[0_0_10px_rgba(0,230,153,0.35)]"
              : isSell
                ? "bg-[#FF3366] text-white border-[#FF6B8B] shadow-[0_0_10px_rgba(255,51,102,0.35)]"
                : "bg-amber-500/15 text-amber-200 border-amber-400/45"
          }`}
        >
          {badgeText}
        </span>
        <span className="text-[11px] text-ink/95 leading-snug line-clamp-2 sm:line-clamp-1 min-w-0">
          <strong className="text-gold font-semibold mr-1">Uzman Okuması:</strong>
          {reasonText}
        </span>
      </div>

      {/* 1-Tap Signal Visibility Mode Toggle */}
      <div
        data-testid="chart-signal-overlay-mode-toggle"
        className="inline-flex items-center rounded-lg bg-[#06090F] border border-[#1E293B] p-0.5 text-[10px] font-semibold shrink-0"
      >
        <button
          type="button"
          onClick={() => onChangeViewMode("LIVE_ONLY")}
          className={`px-2 py-0.5 rounded-md whitespace-nowrap transition-colors ${
            viewMode === "LIVE_ONLY"
              ? "bg-[#132238] text-[#00F5A0] border border-[#00F5A0]/45"
              : "text-muted hover:text-ink"
          }`}
        >
          🎯 Sadece Canlı Kutu
        </button>
        <button
          type="button"
          onClick={() => onChangeViewMode("ALL_SIGNALS")}
          className={`px-2 py-0.5 rounded-md whitespace-nowrap transition-colors ${
            viewMode === "ALL_SIGNALS"
              ? "bg-[#132238] text-[#38BDF8] border border-[#38BDF8]/45"
              : "text-muted hover:text-ink"
          }`}
        >
          👁️ Tüm Sinyaller
        </button>
      </div>
    </div>
  );
}

export function ChartSignalOverlay({
  chartRef,
  candleSeriesRef,
  containerRef,
  candles,
  decimals,
  activeSetup,
  formingPreview,
  countdownText,
  historicalSignals = [],
  viewMode = "ALL_SIGNALS",
  suppressPositionBox = false,
}: {
  chartRef: MutableRefObject<IChartApi | null>;
  candleSeriesRef: MutableRefObject<ISeriesApi<"Candlestick"> | null>;
  containerRef: MutableRefObject<HTMLDivElement | null>;
  candles: OverlayCandleItem[];
  decimals: number;
  activeSetup: ActivePositionOverlaySetup | null;
  formingPreview?: FormingCandidatePreview | null;
  countdownText?: string;
  historicalSignals?: ImmutableSignalRecord[];
  viewMode?: OverlaySignalViewMode;
  suppressPositionBox?: boolean;
}) {
  const [box, setBox] = useState<BoxCoords | null>(null);
  const [badges, setBadges] = useState<PositionedBadge[]>([]);
  const [dims, setDims] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const rafRef = useRef<number | null>(null);

  const candleByTs = useMemo(() => {
    const m = new Map<number, OverlayCandleItem>();
    for (const c of candles) {
      m.set(c.time, c);
    }
    return m;
  }, [candles]);

  const computeCoordinates = useCallback(() => {
    const chart = chartRef.current;
    const cs = candleSeriesRef.current;
    const el = containerRef.current;
    if (!chart || !cs || !el || candles.length === 0) {
      setBox(null);
      setBadges([]);
      return;
    }

    const w = el.clientWidth;
    const h = el.clientHeight;
    if (w <= 40 || h <= 40) return;
    setDims((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));

    // Reserve right 68px for price axis & bottom 26px for time axis
    const plotRight = Math.max(80, w - 68);
    const plotBottom = Math.max(60, h - 28);
    const tsApi = chart.timeScale();

    const lastBar = candles[candles.length - 1];
    const lastBarCoord = tsApi.timeToCoordinate(lastBar.time as unknown as Time);
    const latestX = lastBarCoord !== null ? Number(lastBarCoord) : plotRight - 64;

    // 1. Compute Active Setup TradingView-Style Shaded TP/SL Position Box
    if (activeSetup && !suppressPositionBox && activeSetup.entryPrice > 0 && activeSetup.slPrice > 0 && activeSetup.tp2Price > 0) {
      const anchorRaw = tsApi.timeToCoordinate(activeSetup.barTs as unknown as Time);
      const entryYRaw = cs.priceToCoordinate(activeSetup.entryPrice);
      const slYRaw = cs.priceToCoordinate(activeSetup.slPrice);
      const tp1YRaw = activeSetup.tp1Price > 0 ? cs.priceToCoordinate(activeSetup.tp1Price) : null;
      const tp2YRaw = cs.priceToCoordinate(activeSetup.tp2Price);

      if (entryYRaw !== null && slYRaw !== null && tp2YRaw !== null) {
        const entryY = clampNum(Number(entryYRaw), 8, plotBottom - 8);
        const slY = clampNum(Number(slYRaw), 6, plotBottom - 4);
        const tp2Y = clampNum(Number(tp2YRaw), 6, plotBottom - 4);
        const tp1Y = tp1YRaw !== null ? clampNum(Number(tp1YRaw), 6, plotBottom - 4) : null;

        const rawLeft = anchorRaw !== null ? Number(anchorRaw) : Math.max(16, latestX - 140);
        const left = clampNum(rawLeft, 8, Math.max(12, plotRight - 96));
        const right = clampNum(Math.max(latestX + 76, left + 116), left + 72, plotRight - 4);

        const profitTop = Math.min(entryY, tp2Y);
        const profitHeight = Math.max(10, Math.abs(tp2Y - entryY));
        const stopTop = Math.min(entryY, slY);
        const stopHeight = Math.max(10, Math.abs(slY - entryY));

        setBox({
          left,
          width: Math.max(64, right - left),
          profitTop,
          profitHeight,
          stopTop,
          stopHeight,
          entryY,
          tp1Y,
          tp2Y,
          slY,
          isBuy: activeSetup.direction === "BUY",
        });
      } else {
        setBox(null);
      }
    } else {
      setBox(null);
    }

    // 2. Compute High-Contrast Callout Badges (Active + Forming Preview + Historical)
    const rawBadges: PositionedBadge[] = [];

    if (activeSetup) {
      const cBar = candleByTs.get(activeSetup.barTs) ?? candles[Math.max(0, candles.length - 2)];
      const xCoord = tsApi.timeToCoordinate((cBar?.time ?? activeSetup.barTs) as unknown as Time);
      const isBuy = activeSetup.direction === "BUY";
      const anchorPrice = cBar ? (isBuy ? cBar.low : cBar.high) : activeSetup.entryPrice;
      const yCoord = cs.priceToCoordinate(anchorPrice);
      if (xCoord !== null && yCoord !== null && Number(xCoord) >= 8 && Number(xCoord) <= plotRight) {
        rawBadges.push({
          key: `live-${activeSetup.barTs}-${activeSetup.direction}`,
          x: Number(xCoord),
          y: clampNum(Number(yCoord), 28, plotBottom - 26),
          isAbove: !isBuy,
          kind: isBuy ? "LIVE_BUY" : "LIVE_SELL",
          label: isBuy ? "🟢 GÜÇLÜ AL" : "🔴 GÜÇLÜ SAT",
          priority: 100,
        });
      }
    }

    if (formingPreview && (!activeSetup || formingPreview.bar_ts !== activeSetup.barTs)) {
      const fBar = candleByTs.get(formingPreview.bar_ts) ?? lastBar;
      const xCoord = tsApi.timeToCoordinate((fBar?.time ?? formingPreview.bar_ts) as unknown as Time);
      const isBuy = formingPreview.direction === "BUY";
      const anchorPrice = fBar ? (isBuy ? fBar.low : fBar.high) : formingPreview.entry_price;
      const yCoord = cs.priceToCoordinate(anchorPrice);
      if (xCoord !== null && yCoord !== null && Number(xCoord) >= 8 && Number(xCoord) <= plotRight) {
        const cd = countdownText || formatCountdownSec(formingPreview.seconds_to_close);
        rawBadges.push({
          key: `forming-${formingPreview.bar_ts}`,
          x: Number(xCoord),
          y: clampNum(Number(yCoord), 28, plotBottom - 26),
          isAbove: !isBuy,
          kind: "FORMING",
          label: `⏳ ADAY ${isBuy ? "AL" : "SAT"} (Kapanış: ${cd})`,
          priority: 90,
        });
      }
    }

    if (viewMode === "ALL_SIGNALS" && historicalSignals.length > 0) {
      for (const s of historicalSignals) {
        if (activeSetup && s.bar_ts === activeSetup.barTs) continue;
        const xCoord = tsApi.timeToCoordinate(s.bar_ts as unknown as Time);
        if (xCoord === null || Number(xCoord) < 14 || Number(xCoord) > plotRight - 10) continue;
        const sBar = candleByTs.get(s.bar_ts);
        const isBuy = s.direction === "BUY";
        const anchorPx = sBar ? (isBuy ? sBar.low : sBar.high) : s.entry_price;
        const yCoord = cs.priceToCoordinate(anchorPx);
        if (yCoord === null) continue;

        let kind: PositionedBadge["kind"] = isBuy ? "HIST_OPEN_BUY" : "HIST_OPEN_SELL";
        let lbl = isBuy ? "🟢 AL ⏳" : "🔴 SAT ⏳";
        if (s.outcome === "TP_HIT") {
          kind = isBuy ? "HIST_WIN_BUY" : "HIST_WIN_SELL";
          const rTxt = s.realized_r > 0 ? `+${s.realized_r.toFixed(1)}R` : "+TP";
          lbl = isBuy ? `🟢 AL ✅ ${rTxt}` : `🔴 SAT ✅ ${rTxt}`;
        } else if (s.outcome === "SL_HIT") {
          kind = "HIST_SL";
          lbl = isBuy ? "🟠 AL ❌ SL" : "🟠 SAT ❌ SL";
        }

        rawBadges.push({
          key: s.id || `hist-${s.bar_ts}-${s.direction}`,
          x: Number(xCoord),
          y: clampNum(Number(yCoord), 26, plotBottom - 24),
          isAbove: !isBuy,
          kind,
          label: lbl,
          priority: s.outcome === "OPEN" ? 70 : 50,
        });
      }
    }

    // Horizontal de-clustering so mobile (390px) & dense zoom ranges never overlap badges
    rawBadges.sort((a, b) => b.priority - a.priority || b.x - a.x);
    const minGapPx = w < 520 ? 78 : 92;
    const accepted: PositionedBadge[] = [];
    for (const cand of rawBadges) {
      const collidesSameSide = accepted.some(
        (ex) => ex.isAbove === cand.isAbove && Math.abs(ex.x - cand.x) < minGapPx
      );
      if (!collidesSameSide) {
        accepted.push(cand);
      }
      if (accepted.length >= (w < 520 ? 7 : 14)) break;
    }
    setBadges(accepted);
  }, [
    chartRef,
    candleSeriesRef,
    containerRef,
    candles,
    candleByTs,
    activeSetup,
    formingPreview,
    countdownText,
    historicalSignals,
    viewMode,
    suppressPositionBox,
  ]);

  const scheduleSync = useCallback(() => {
    if (rafRef.current !== null) return;
    rafRef.current = window.requestAnimationFrame(() => {
      rafRef.current = null;
      computeCoordinates();
    });
  }, [computeCoordinates]);

  useEffect(() => {
    scheduleSync();
  }, [scheduleSync]);

  useEffect(() => {
    const chart = chartRef.current;
    const el = containerRef.current;
    if (!chart || !el) return;

    const ts = chart.timeScale();
    const onRange = () => scheduleSync();
    ts.subscribeVisibleLogicalRangeChange(onRange);

    const ro = new ResizeObserver(() => scheduleSync());
    ro.observe(el);

    scheduleSync();
    return () => {
      try {
        ts.unsubscribeVisibleLogicalRangeChange(onRange);
      } catch {
        // chart may already be disposed
      }
      ro.disconnect();
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [chartRef, containerRef, scheduleSync, candles.length]);

  const isCompactMobile = dims.w > 0 && dims.w < 480;

  return (
    <div
      data-testid="chart-custom-signal-overlay"
      className="pointer-events-none absolute inset-0 z-[14] overflow-hidden select-none"
    >
      {/* 1. TradingView-Style Shaded Profit (`TP`) & Risk (`SL`) Position Box */}
      {box && activeSetup && (
        <>
          {/* Emerald Profit Zone (`Entry -> TP2`) */}
          <div
            data-testid="chart-overlay-profit-box"
            style={{
              left: `${box.left}px`,
              top: `${box.profitTop}px`,
              width: `${box.width}px`,
              height: `${box.profitHeight}px`,
              backgroundColor: "rgba(0, 245, 160, 0.14)",
              borderTop: box.isBuy ? "2px solid #00F5A0" : "none",
              borderBottom: !box.isBuy ? "2px solid #00F5A0" : "none",
              borderLeft: "1px solid rgba(0, 245, 160, 0.40)",
              borderRight: "1px dashed rgba(0, 245, 160, 0.30)",
            }}
            className="absolute"
          />

          {/* Crimson Stop Zone (`Entry -> SL`) */}
          <div
            data-testid="chart-overlay-stop-box"
            style={{
              left: `${box.left}px`,
              top: `${box.stopTop}px`,
              width: `${box.width}px`,
              height: `${box.stopHeight}px`,
              backgroundColor: "rgba(255, 59, 105, 0.16)",
              borderBottom: box.isBuy ? "2px solid #FF3B69" : "none",
              borderTop: !box.isBuy ? "2px solid #FF3B69" : "none",
              borderLeft: "1px solid rgba(255, 59, 105, 0.45)",
              borderRight: "1px dashed rgba(255, 59, 105, 0.30)",
            }}
            className="absolute"
          />

          {/* Internal Dashed TP1 Line */}
          {box.tp1Y !== null && Math.abs(box.tp1Y - box.entryY) > 12 && Math.abs(box.tp1Y - box.tp2Y) > 12 && (
            <div
              style={{
                left: `${box.left}px`,
                top: `${box.tp1Y}px`,
                width: `${box.width}px`,
                borderTop: "1px dashed rgba(0, 245, 160, 0.72)",
              }}
              className="absolute"
            >
              {!isCompactMobile && (
                <span className="absolute right-1.5 -top-4 px-1.5 py-0.2 rounded bg-[#051B14]/90 border border-[#00F5A0]/50 font-mono text-[9.5px] font-bold text-[#00F5A0] whitespace-nowrap">
                  🎯 TP1: {activeSetup.tp1Price.toFixed(decimals)}
                </span>
              )}
            </div>
          )}

          {/* Crisp Entry Divider Line */}
          <div
            style={{
              left: `${box.left}px`,
              top: `${box.entryY}px`,
              width: `${box.width}px`,
              borderTop: "1.5px solid #F8FAFC",
            }}
            className="absolute"
          />

          {/* Floating Pill: TP2 */}
          <div
            style={{
              left: `${clampNum(box.left + 6, 8, Math.max(12, dims.w - 220))}px`,
              top: `${clampNum(box.tp2Y - 10, 4, Math.max(12, dims.h - 48))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#041912]/95 border border-[#00F5A0] shadow-lg font-mono text-[10px] font-extrabold text-[#00F5A0] whitespace-nowrap"
          >
            🎯 TP2: {activeSetup.tp2Price.toFixed(decimals)} (+{activeSetup.rrRatio.toFixed(1)}R)
          </div>

          {/* Floating Pill: Entry + Score + EV */}
          <div
            style={{
              left: `${clampNum(box.left + 6, 8, Math.max(12, dims.w - 265))}px`,
              top: `${clampNum(box.entryY - 10, 22, Math.max(26, dims.h - 66))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#0B111D]/95 border border-white/80 shadow-xl font-mono text-[10px] font-extrabold text-white whitespace-nowrap"
          >
            ⚡ {activeSetup.direction === "BUY" ? "AL" : "SAT"} GİRİŞ: {activeSetup.entryPrice.toFixed(decimals)}
            {!isCompactMobile && (
              <span className="text-[#38BDF8] ml-1">
                (Skor %{Math.round(activeSetup.scorePct)} · EV {activeSetup.evR >= 0 ? "+" : ""}
                {activeSetup.evR.toFixed(2)}R)
              </span>
            )}
          </div>

          {/* Floating Pill: STOP */}
          <div
            style={{
              left: `${clampNum(box.left + 6, 8, Math.max(12, dims.w - 205))}px`,
              top: `${clampNum(box.slY - 10, 4, Math.max(12, dims.h - 46))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#22070E]/95 border border-[#FF3B69] shadow-lg font-mono text-[10px] font-extrabold text-[#FF6B8B] whitespace-nowrap"
          >
            🛑 STOP: {activeSetup.slPrice.toFixed(decimals)} (-1.0R)
          </div>
        </>
      )}

      {/* 2. High-Contrast Signal Callout Badges (Active + Forming Preview + Historical) */}
      {badges.map((b) => {
        const isLiveBuy = b.kind === "LIVE_BUY";
        const isLiveSell = b.kind === "LIVE_SELL";
        const isForming = b.kind === "FORMING";
        const isSl = b.kind === "HIST_SL";
        const isHistSell = b.kind === "HIST_WIN_SELL" || b.kind === "HIST_OPEN_SELL";

        const pillClass = isLiveBuy
          ? "bg-[#00E699] text-[#04130D] border-[#A7F3D0] shadow-[0_0_16px_rgba(0,230,153,0.65)] font-extrabold text-[10.5px] px-2.5 py-0.5"
          : isLiveSell
            ? "bg-[#FF3366] text-white border-[#FDA4AF] shadow-[0_0_16px_rgba(255,51,102,0.65)] font-extrabold text-[10.5px] px-2.5 py-0.5"
            : isForming
              ? "bg-[#0B101B]/95 text-amber-200 border border-dashed border-amber-400 shadow-lg font-bold text-[10px] px-2 py-0.5"
              : isSl
                ? "bg-[#1F1406]/95 text-amber-300 border border-amber-400/75 shadow-md font-bold text-[9.5px] px-1.5 py-0.5"
                : isHistSell
                  ? "bg-[#260812]/95 text-[#FF6B8B] border border-[#FF3366]/80 shadow-md font-bold text-[9.5px] px-1.5 py-0.5"
                  : "bg-[#052017]/95 text-[#00F5A0] border border-[#00E699]/80 shadow-md font-bold text-[9.5px] px-1.5 py-0.5";

        const stemColor = isLiveBuy
          ? "#00E699"
          : isLiveSell
            ? "#FF3366"
            : isForming
              ? "#FBBF24"
              : isSl
                ? "#F59E0B"
                : isHistSell
                  ? "#FF3366"
                  : "#00E699";

        return (
          <div
            key={b.key}
            data-testid={`chart-callout-${b.kind.toLowerCase()}`}
            style={{
              left: `${clampNum(b.x, 38, Math.max(44, dims.w - 108))}px`,
              top: `${b.isAbove ? Math.max(6, b.y - 30) : Math.min(Math.max(24, dims.h - 48), b.y + 8)}px`,
              transform: "translateX(-50%)",
            }}
            className="absolute flex flex-col items-center z-[16]"
          >
            {!b.isAbove && (
              <span
                style={{ borderBottomColor: stemColor }}
                className="w-0 h-0 border-l-[5px] border-l-transparent border-r-[5px] border-r-transparent border-b-[6px] -mb-[1px]"
              />
            )}
            <div className={`rounded-full border font-mono whitespace-nowrap inline-flex items-center gap-1 ${pillClass}`}>
              {(isLiveBuy || isLiveSell) && (
                <span
                  className={`w-2 h-2 rounded-full animate-ping ${
                    isLiveBuy ? "bg-[#04130D]" : "bg-white"
                  }`}
                />
              )}
              <span>{b.label}</span>
            </div>
            {b.isAbove && (
              <span
                style={{ borderTopColor: stemColor }}
                className="w-0 h-0 border-l-[5px] border-l-transparent border-r-[5px] border-r-transparent border-t-[6px] -mt-[1px]"
              />
            )}
          </div>
        );
      })}
    </div>
  );
}
