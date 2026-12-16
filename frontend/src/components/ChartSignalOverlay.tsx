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
  status?: "CONFIRMED" | "QUALIFIED" | "ACTIVE";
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

export interface DraftClickPlanOverlay {
  direction: "BUY" | "SELL";
  aiRecommendedDirection: "BUY" | "SELL";
  entryPrice: number;
  slPrice: number;
  tp1Price: number;
  tp2Price: number;
  rrRatio: number;
  alignmentScorePct: number;
  isCounterTrend?: boolean;
  rationaleTr?: string;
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
  kind:
    | "LIVE_BUY"
    | "LIVE_SELL"
    | "FORMING"
    | "HIST_WIN_BUY"
    | "HIST_WIN_SELL"
    | "HIST_SL"
    | "HIST_OPEN_BUY"
    | "HIST_OPEN_SELL";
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
  syncingLive = false,
}: {
  commentary?: ExpertMarketCommentary | null;
  formingPreview?: FormingCandidatePreview | null;
  countdownText?: string;
  viewMode: OverlaySignalViewMode;
  onChangeViewMode: (next: OverlaySignalViewMode) => void;
  syncingLive?: boolean;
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

  // What the engine waits for: an active setup, a closed-candle confirmation, or a pullback into FVG / support
  const stageText = isBuy || isSell
    ? "Aktif kurulum: giriş, stop ve hedefler grafikte"
    : formingPreview
      ? `${formingPreview.direction === "BUY" ? "⏳ ADAY AL" : "⏳ ADAY SAT"} · ${formingPreview.stage_tr ?? "Mum kapanışı teyidi bekleniyor"}`
      : "Geri çekilme (FVG / destek-direnç) ya da kapanış teyidi bekleniyor";
  const reasonText = `${
    commentary?.reason_tr ||
    formingPreview?.reason_tr ||
    "Fiyat kurumsal ilgi bölgesi (PDH/PDL, Killzone veya FVG) onayı için izleniyor."
  } · ${stageText}`;

  return (
    <div
      data-chart-ui="true"
      data-testid="expert-market-commentary-strip"
      className={`px-2.5 py-1.5 border-b flex flex-col md:flex-row md:items-center md:justify-between gap-1.5 text-[11px] shrink-0 relative z-20 ${
        isBuy
          ? "bg-[#061A14]/95 border-[#00E699]/40"
          : isSell
            ? "bg-[#1E0911]/95 border-[#FF3366]/40"
            : "bg-[#090E17]/95 border-[#1E293B]"
      }`}
    >
      {/* Row A (< 768px full-width single-line truncated; >= 768px left flex-1): Zero overlap with filter pills */}
      <div className="flex items-center gap-2 min-w-0 w-full md:flex-1">
        <span
          className={`px-2 py-0.5 rounded-md font-mono text-[10.5px] font-extrabold truncate max-w-[64%] sm:max-w-none sm:whitespace-nowrap shrink-0 border ${
            isBuy
              ? "bg-[#00E699] text-[#04130D] border-[#00F5A0] shadow-[0_0_10px_rgba(0,230,153,0.35)]"
              : isSell
                ? "bg-[#FF3366] text-white border-[#FF6B8B] shadow-[0_0_10px_rgba(255,51,102,0.35)]"
                : "bg-amber-500/15 text-amber-200 border-amber-400/45"
          }`}
        >
          {badgeText}
        </span>
        <span className="text-[11px] text-ink/95 leading-snug truncate min-w-0 flex-1">
          <strong className="text-gold font-semibold mr-1">Uzman Okuması:</strong>
          {reasonText}
        </span>
      </div>

      {/* Row B (< 768px clean non-overlapping second row; >= 768px right-aligned): Compact Sync Indicator + Mode Toggle */}
      <div className="flex items-center justify-between md:justify-end gap-1.5 w-full md:w-auto shrink-0">
        <span
          data-testid="chart-inline-sync-indicator"
          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border font-mono text-[10px] whitespace-nowrap shrink-0 ${
            syncingLive
              ? "bg-amber-500/15 border-amber-400/45 text-amber-200"
              : "bg-emerald-500/10 border-emerald-400/35 text-emerald-300"
          }`}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              syncingLive ? "bg-amber-400 animate-pulse" : "bg-emerald-400"
            }`}
          />
          <span>{syncingLive ? "Senkronize..." : "Canlı"}</span>
        </span>

        <div
          data-testid="chart-signal-overlay-mode-toggle"
          className="inline-flex items-center rounded-lg bg-[#06090F] border border-[#1E293B] p-0.5 text-[10px] font-semibold shrink-0 ml-auto md:ml-0"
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
    </div>
  );
}

/**
 * Computes coordinates for a TP/Entry/SL position box on the Lightweight-Charts canvas.
 */
function buildBoxCoords(
  cs: ISeriesApi<"Candlestick">,
  tsApi: ReturnType<IChartApi["timeScale"]>,
  anchorTs: number | null,
  entryPrice: number,
  slPrice: number,
  tp1Price: number,
  tp2Price: number,
  isBuy: boolean,
  latestX: number,
  plotRight: number,
  plotBottom: number
): BoxCoords | null {
  if (entryPrice <= 0 || slPrice <= 0 || tp2Price <= 0) return null;
  const anchorRaw = anchorTs ? tsApi.timeToCoordinate(anchorTs as unknown as Time) : null;
  const entryYRaw = cs.priceToCoordinate(entryPrice);
  const slYRaw = cs.priceToCoordinate(slPrice);
  const tp1YRaw = tp1Price > 0 ? cs.priceToCoordinate(tp1Price) : null;
  const tp2YRaw = cs.priceToCoordinate(tp2Price);

  if (entryYRaw === null || slYRaw === null || tp2YRaw === null) return null;

  const entryY = clampNum(Number(entryYRaw), 8, plotBottom - 8);
  const slY = clampNum(Number(slYRaw), 6, plotBottom - 4);
  const tp2Y = clampNum(Number(tp2YRaw), 6, plotBottom - 4);
  const tp1Y = tp1YRaw !== null ? clampNum(Number(tp1YRaw), 6, plotBottom - 4) : null;

  const rawLeft = anchorRaw !== null ? Number(anchorRaw) : Math.max(20, latestX - 150);
  const left = clampNum(rawLeft, 8, Math.max(12, plotRight - 110));
  const right = clampNum(Math.max(latestX + 76, left + 132), left + 80, plotRight - 4);

  const profitTop = Math.min(entryY, tp2Y);
  const profitHeight = Math.max(10, Math.abs(tp2Y - entryY));
  const stopTop = Math.min(entryY, slY);
  const stopHeight = Math.max(10, Math.abs(slY - entryY));

  return {
    left,
    width: Math.max(72, right - left),
    profitTop,
    profitHeight,
    stopTop,
    stopHeight,
    entryY,
    tp1Y,
    tp2Y,
    slY,
    isBuy,
  };
}

export function ChartSignalOverlay({
  chartRef,
  candleSeriesRef,
  containerRef,
  candles,
  decimals,
  activeSetup,
  draftClickPlan = null,
  onFlipDraftDirection,
  onClearDraftPlan,
  onOpenDraftQuickOrder,
  formingPreview,
  countdownText,
  historicalSignals = [],
  viewMode = "ALL_SIGNALS",
  suppressPositionBox = false,
  inspectedApexSignal = null,
}: {
  chartRef: MutableRefObject<IChartApi | null>;
  candleSeriesRef: MutableRefObject<ISeriesApi<"Candlestick"> | null>;
  containerRef: MutableRefObject<HTMLDivElement | null>;
  candles: OverlayCandleItem[];
  decimals: number;
  activeSetup: ActivePositionOverlaySetup | null;
  draftClickPlan?: DraftClickPlanOverlay | null;
  onFlipDraftDirection?: () => void;
  onClearDraftPlan?: () => void;
  onOpenDraftQuickOrder?: () => void;
  formingPreview?: FormingCandidatePreview | null;
  countdownText?: string;
  historicalSignals?: ImmutableSignalRecord[];
  viewMode?: OverlaySignalViewMode;
  suppressPositionBox?: boolean;
  inspectedApexSignal?: ImmutableSignalRecord | null;
}) {
  const [liveBox, setLiveBox] = useState<BoxCoords | null>(null);
  const [draftBox, setDraftBox] = useState<BoxCoords | null>(null);
  const [apexBox, setApexBox] = useState<BoxCoords | null>(null);
  const [badges, setBadges] = useState<PositionedBadge[]>([]);
  const [dims, setDims] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const rafRef = useRef<number | null>(null);

  // Keep qualified Pro signals distinct from active personal/test chart markers.
  const confirmedLiveSetup = useMemo<ActivePositionOverlaySetup | null>(() => {
    if (!activeSetup) return null;
    if (activeSetup.direction !== "BUY" && activeSetup.direction !== "SELL") return null;
    if (
      activeSetup.status &&
      activeSetup.status !== "CONFIRMED" &&
      activeSetup.status !== "QUALIFIED" &&
      activeSetup.status !== "ACTIVE"
    ) {
      return null;
    }
    if (activeSetup.scorePct < 60) return null;
    if (activeSetup.status === "QUALIFIED" && activeSetup.evR < 0.18) return null;
    return activeSetup;
  }, [activeSetup]);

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
      setLiveBox(null);
      setDraftBox(null);
      setApexBox(null);
      setBadges([]);
      return;
    }

    const w = el.clientWidth;
    const h = el.clientHeight;
    if (w <= 40 || h <= 40) return;
    setDims((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));

    const plotRight = Math.max(80, w - 68);
    const plotBottom = Math.max(60, h - 28);
    const tsApi = chart.timeScale();

    const lastBar = candles[candles.length - 1];
    const lastBarCoord = tsApi.timeToCoordinate(lastBar.time as unknown as Time);
    const latestX = lastBarCoord !== null ? Number(lastBarCoord) : plotRight - 64;

    // 1A. Confirmed Live Signal Position Box (suppressed while user inspects a manual draft click plan)
    if (confirmedLiveSetup && !suppressPositionBox && !draftClickPlan) {
      setLiveBox(
        buildBoxCoords(
          cs,
          tsApi,
          confirmedLiveSetup.barTs,
          confirmedLiveSetup.entryPrice,
          confirmedLiveSetup.slPrice,
          confirmedLiveSetup.tp1Price,
          confirmedLiveSetup.tp2Price,
          confirmedLiveSetup.direction === "BUY",
          latestX,
          plotRight,
          plotBottom
        )
      );
    } else {
      setLiveBox(null);
    }

    // 1B. User Manual Click Draft Plan (`🎯 SEÇİLEN GİRİŞ PLANI`) — NEVER spawns a live candle signal pill!
    if (draftClickPlan) {
      setDraftBox(
        buildBoxCoords(
          cs,
          tsApi,
          null,
          draftClickPlan.entryPrice,
          draftClickPlan.slPrice,
          draftClickPlan.tp1Price,
          draftClickPlan.tp2Price,
          draftClickPlan.direction === "BUY",
          latestX,
          plotRight,
          plotBottom
        )
      );
    } else {
      setDraftBox(null);
    }

    // 1C. Inspected APEX Signal Level Box (Entry / SL / TP1 +1.5R / TP2 +3.0R)
    if (inspectedApexSignal && !draftClickPlan) {
      setApexBox(
        buildBoxCoords(
          cs,
          tsApi,
          inspectedApexSignal.bar_ts,
          inspectedApexSignal.entry_price,
          inspectedApexSignal.sl_price,
          inspectedApexSignal.tp1_price,
          inspectedApexSignal.tp2_price,
          inspectedApexSignal.direction === "BUY",
          latestX,
          plotRight,
          plotBottom
        )
      );
    } else {
      setApexBox(null);
    }

    // 2. Chart badges for qualified signals, personal markers, forming previews, and history.
    const rawBadges: PositionedBadge[] = [];

    if (confirmedLiveSetup) {
      const cBar = candleByTs.get(confirmedLiveSetup.barTs) ?? candles[Math.max(0, candles.length - 2)];
      const xCoord = tsApi.timeToCoordinate((cBar?.time ?? confirmedLiveSetup.barTs) as unknown as Time);
      const isBuy = confirmedLiveSetup.direction === "BUY";
      const anchorPrice = cBar ? (isBuy ? cBar.low : cBar.high) : confirmedLiveSetup.entryPrice;
      const yCoord = cs.priceToCoordinate(anchorPrice);
      const isStrongTier = confirmedLiveSetup.scorePct >= 75 && confirmedLiveSetup.evR >= 0.25;
      const livePillLabel = confirmedLiveSetup.status !== "QUALIFIED"
        ? isBuy ? "🟢 GRAFİK AL" : "🔴 GRAFİK SAT"
        : isStrongTier
          ? isBuy ? "🟢 GÜÇLÜ AL" : "🔴 GÜÇLÜ SAT"
          : isBuy ? "🟢 AL" : "🔴 SAT";

      if (xCoord !== null && yCoord !== null && Number(xCoord) >= 8 && Number(xCoord) <= plotRight) {
        rawBadges.push({
          key: `live-${confirmedLiveSetup.barTs}-${confirmedLiveSetup.direction}`,
          x: Number(xCoord),
          y: clampNum(Number(yCoord), 28, plotBottom - 26),
          isAbove: !isBuy,
          kind: isBuy ? "LIVE_BUY" : "LIVE_SELL",
          label: livePillLabel,
          priority: 100,
        });
      }
    }

    if (formingPreview && (!confirmedLiveSetup || formingPreview.bar_ts !== confirmedLiveSetup.barTs)) {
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
        if (confirmedLiveSetup && s.bar_ts === confirmedLiveSetup.barTs) continue;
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
    confirmedLiveSetup,
    draftClickPlan,
    formingPreview,
    countdownText,
    historicalSignals,
    viewMode,
    suppressPositionBox,
    inspectedApexSignal,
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
      {/* 1A. Confirmed Live Signal TradingView-Style Shaded Position Box */}
      {liveBox && confirmedLiveSetup && !draftClickPlan && (
        <>
          <div
            data-testid="chart-overlay-profit-box"
            style={{
              left: `${liveBox.left}px`,
              top: `${liveBox.profitTop}px`,
              width: `${liveBox.width}px`,
              height: `${liveBox.profitHeight}px`,
              backgroundColor: "rgba(0, 245, 160, 0.14)",
              borderTop: liveBox.isBuy ? "2px solid #00F5A0" : "none",
              borderBottom: !liveBox.isBuy ? "2px solid #00F5A0" : "none",
              borderLeft: "1px solid rgba(0, 245, 160, 0.40)",
              borderRight: "1px dashed rgba(0, 245, 160, 0.30)",
            }}
            className="absolute"
          />

          <div
            data-testid="chart-overlay-stop-box"
            style={{
              left: `${liveBox.left}px`,
              top: `${liveBox.stopTop}px`,
              width: `${liveBox.width}px`,
              height: `${liveBox.stopHeight}px`,
              backgroundColor: "rgba(255, 59, 105, 0.16)",
              borderBottom: liveBox.isBuy ? "2px solid #FF3B69" : "none",
              borderTop: !liveBox.isBuy ? "2px solid #FF3B69" : "none",
              borderLeft: "1px solid rgba(255, 59, 105, 0.45)",
              borderRight: "1px dashed rgba(255, 59, 105, 0.30)",
            }}
            className="absolute"
          />

          {liveBox.tp1Y !== null &&
            Math.abs(liveBox.tp1Y - liveBox.entryY) > 12 &&
            Math.abs(liveBox.tp1Y - liveBox.tp2Y) > 12 && (
              <div
                style={{
                  left: `${liveBox.left}px`,
                  top: `${liveBox.tp1Y}px`,
                  width: `${liveBox.width}px`,
                  borderTop: "1px dashed rgba(0, 245, 160, 0.72)",
                }}
                className="absolute"
              >
                {!isCompactMobile && (
                  <span className="absolute right-1.5 -top-4 px-1.5 py-0.2 rounded bg-[#051B14]/90 border border-[#00F5A0]/50 font-mono text-[9.5px] font-bold text-[#00F5A0] whitespace-nowrap">
                    🎯 TP1: {confirmedLiveSetup.tp1Price.toFixed(decimals)}
                  </span>
                )}
              </div>
            )}

          <div
            style={{
              left: `${liveBox.left}px`,
              top: `${liveBox.entryY}px`,
              width: `${liveBox.width}px`,
              borderTop: "1.5px solid #F8FAFC",
            }}
            className="absolute"
          />

          <div
            style={{
              left: `${clampNum(liveBox.left + 6, 8, Math.max(12, dims.w - 220))}px`,
              top: `${clampNum(liveBox.tp2Y - 10, 4, Math.max(12, dims.h - 48))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#041912]/95 border border-[#00F5A0] shadow-lg font-mono text-[10px] font-extrabold text-[#00F5A0] whitespace-nowrap"
          >
            🎯 TP2: {confirmedLiveSetup.tp2Price.toFixed(decimals)} (+{confirmedLiveSetup.rrRatio.toFixed(1)}R)
          </div>

          <div
            style={{
              left: `${clampNum(liveBox.left + 6, 8, Math.max(12, dims.w - 265))}px`,
              top: `${clampNum(liveBox.entryY - 10, 22, Math.max(26, dims.h - 66))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#0B111D]/95 border border-white/80 shadow-xl font-mono text-[10px] font-extrabold text-white whitespace-nowrap"
          >
            ⚡ {confirmedLiveSetup.status === "QUALIFIED" ? "ONAYLI" : "GRAFİK"}{" "}
            {confirmedLiveSetup.direction === "BUY" ? "AL" : "SAT"}{" "}
            {confirmedLiveSetup.status === "QUALIFIED" ? "GİRİŞ" : "PLANI"}:{" "}
            {confirmedLiveSetup.entryPrice.toFixed(decimals)}
            {!isCompactMobile && (
              <span className="text-[#38BDF8] ml-1">
                (Skor %{Math.round(confirmedLiveSetup.scorePct)}
                {confirmedLiveSetup.status === "QUALIFIED" && (
                  <> · EV {confirmedLiveSetup.evR >= 0 ? "+" : ""}{confirmedLiveSetup.evR.toFixed(2)}R</>
                )})
              </span>
            )}
          </div>

          <div
            style={{
              left: `${clampNum(liveBox.left + 6, 8, Math.max(12, dims.w - 205))}px`,
              top: `${clampNum(liveBox.slY - 10, 4, Math.max(12, dims.h - 46))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#22070E]/95 border border-[#FF3B69] shadow-lg font-mono text-[10px] font-extrabold text-[#FF6B8B] whitespace-nowrap"
          >
            🛑 STOP: {confirmedLiveSetup.slPrice.toFixed(decimals)} (-1.0R)
          </div>
        </>
      )}

      {/* 1B. User Click Draft Plan (`🎯 SEÇİLEN GİRİŞ PLANI (AL / SAT)`) — Clean Manual Preview, NEVER a Live Signal */}
      {draftBox && draftClickPlan && (
        <div data-testid="chart-draft-click-plan">
          <div
            style={{
              left: `${draftBox.left}px`,
              top: `${draftBox.profitTop}px`,
              width: `${draftBox.width}px`,
              height: `${draftBox.profitHeight}px`,
              backgroundColor: "rgba(56, 189, 248, 0.10)",
              borderTop: draftBox.isBuy ? "1.5px dashed #38BDF8" : "none",
              borderBottom: !draftBox.isBuy ? "1.5px dashed #38BDF8" : "none",
              borderLeft: "1px dashed rgba(56, 189, 248, 0.45)",
              borderRight: "1px dashed rgba(56, 189, 248, 0.25)",
            }}
            className="absolute"
          />

          <div
            style={{
              left: `${draftBox.left}px`,
              top: `${draftBox.stopTop}px`,
              width: `${draftBox.width}px`,
              height: `${draftBox.stopHeight}px`,
              backgroundColor: "rgba(244, 63, 94, 0.10)",
              borderBottom: draftBox.isBuy ? "1.5px dashed #FB7185" : "none",
              borderTop: !draftBox.isBuy ? "1.5px dashed #FB7185" : "none",
              borderLeft: "1px dashed rgba(251, 113, 133, 0.45)",
              borderRight: "1px dashed rgba(251, 113, 133, 0.25)",
            }}
            className="absolute"
          />

          {draftBox.tp1Y !== null &&
            Math.abs(draftBox.tp1Y - draftBox.entryY) > 12 &&
            Math.abs(draftBox.tp1Y - draftBox.tp2Y) > 12 && (
              <div
                style={{
                  left: `${draftBox.left}px`,
                  top: `${draftBox.tp1Y}px`,
                  width: `${draftBox.width}px`,
                  borderTop: "1px dashed rgba(56, 189, 248, 0.60)",
                }}
                className="absolute"
              >
                {!isCompactMobile && (
                  <span className="absolute right-1.5 -top-4 px-1.5 py-0.2 rounded bg-[#071524]/90 border border-[#38BDF8]/50 font-mono text-[9.5px] font-bold text-[#38BDF8] whitespace-nowrap">
                    TP1: {draftClickPlan.tp1Price.toFixed(decimals)}
                  </span>
                )}
              </div>
            )}

          <div
            style={{
              left: `${draftBox.left}px`,
              top: `${draftBox.entryY}px`,
              width: `${draftBox.width}px`,
              borderTop: "1.5px dashed #38BDF8",
            }}
            className="absolute"
          />

          <div
            style={{
              left: `${clampNum(draftBox.left + 6, 8, Math.max(12, dims.w - 220))}px`,
              top: `${clampNum(draftBox.tp2Y - 10, 4, Math.max(12, dims.h - 48))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#061826]/95 border border-[#38BDF8]/80 shadow-md font-mono text-[10px] font-bold text-[#38BDF8] whitespace-nowrap"
          >
            🎯 Plan TP2: {draftClickPlan.tp2Price.toFixed(decimals)} (1:{draftClickPlan.rrRatio.toFixed(2)} R:R)
          </div>

          <div
            style={{
              left: `${clampNum(draftBox.left + 6, 8, Math.max(12, dims.w - 205))}px`,
              top: `${clampNum(draftBox.slY - 10, 4, Math.max(12, dims.h - 46))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#22070E]/95 border border-[#FB7185]/80 shadow-md font-mono text-[10px] font-bold text-[#FDA4AF] whitespace-nowrap"
          >
            🛑 Plan SL: {draftClickPlan.slPrice.toFixed(decimals)} (-1.0R)
          </div>

          {/* Interactive Draft Plan Header Bar with Inline Flip (`AL ↔ SAT`) & Close (`✕`) */}
          <div
            data-chart-ui="true"
            data-testid="chart-draft-plan-header"
            style={{
              left: `${clampNum(draftBox.left + 6, 8, Math.max(12, dims.w - (isCompactMobile ? 250 : 410)))}px`,
              top: `${clampNum(draftBox.entryY - 13, 24, Math.max(28, dims.h - 72))}px`,
            }}
            className="pointer-events-auto absolute z-[22] px-2 py-0.5 rounded-lg bg-[#081220]/95 border border-[#38BDF8] shadow-xl flex items-center gap-1.5 font-mono text-[10px] text-white whitespace-nowrap"
          >
            <span className="font-extrabold text-[#38BDF8]">
              🎯 SEÇİLEN GİRİŞ PLANI ({draftClickPlan.direction === "BUY" ? "AL" : "SAT"}):{" "}
              {draftClickPlan.entryPrice.toFixed(decimals)}
            </span>
            {draftClickPlan.isCounterTrend ? (
              <span className="px-1.5 py-0.2 rounded bg-amber-500/20 border border-amber-400/60 text-amber-200 font-bold text-[9.5px]">
                ⚠️ Trend Tersi Seçim
              </span>
            ) : (
              !isCompactMobile && (
                <span className="text-emerald-300 text-[9.5px]">
                  (Uyum %{Math.round(draftClickPlan.alignmentScorePct)})
                </span>
              )
            )}
            {onFlipDraftDirection && (
              <button
                type="button"
                data-chart-ui="true"
                data-testid="overlay-flip-draft-dir-btn"
                onClick={(ev) => {
                  ev.stopPropagation();
                  onFlipDraftDirection();
                }}
                className="px-1.5 py-0.5 rounded bg-[#13263E] hover:bg-[#1C3554] border border-[#38BDF8]/60 text-[9.5px] font-bold text-white transition-colors"
              >
                🔄 Yönü Çevir: AL ↔ SAT
              </button>
            )}
            {onOpenDraftQuickOrder && !isCompactMobile && (
              <button
                type="button"
                data-chart-ui="true"
                onClick={(ev) => {
                  ev.stopPropagation();
                  onOpenDraftQuickOrder();
                }}
                className="px-1.5 py-0.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/60 text-[9.5px] font-bold text-emerald-300 transition-colors"
              >
                ⚡ Emir
              </button>
            )}
            {onClearDraftPlan && (
              <button
                type="button"
                data-chart-ui="true"
                data-testid="overlay-clear-draft-btn"
                onClick={(ev) => {
                  ev.stopPropagation();
                  onClearDraftPlan();
                }}
                className="px-1.5 py-0.5 rounded bg-[#1E293B] hover:bg-[#334155] text-[9.5px] font-bold text-slate-200 transition-colors"
              >
                ✕ Kapat
              </button>
            )}
          </div>
        </div>
      )}

      {/* 1C. Inspected APEX Signal Asymmetric R:R Box (Entry / SL -1.0R / TP1 +1.5R / TP2 +3.0R) */}
      {apexBox && inspectedApexSignal && !draftClickPlan && (
        <div data-testid="chart-apex-signal-box">
          <div
            style={{
              left: `${apexBox.left}px`,
              top: `${apexBox.profitTop}px`,
              width: `${apexBox.width}px`,
              height: `${apexBox.profitHeight}px`,
              backgroundColor: "rgba(56, 189, 248, 0.13)",
              borderTop: apexBox.isBuy ? "2px solid #38BDF8" : "none",
              borderBottom: !apexBox.isBuy ? "2px solid #38BDF8" : "none",
              borderLeft: "1.5px solid rgba(56, 189, 248, 0.65)",
              borderRight: "1px dashed rgba(56, 189, 248, 0.35)",
            }}
            className="absolute"
          />
          <div
            style={{
              left: `${apexBox.left}px`,
              top: `${apexBox.stopTop}px`,
              width: `${apexBox.width}px`,
              height: `${apexBox.stopHeight}px`,
              backgroundColor: "rgba(255, 59, 105, 0.15)",
              borderBottom: apexBox.isBuy ? "2px solid #FF3B69" : "none",
              borderTop: !apexBox.isBuy ? "2px solid #FF3B69" : "none",
              borderLeft: "1.5px solid rgba(255, 59, 105, 0.55)",
              borderRight: "1px dashed rgba(255, 59, 105, 0.30)",
            }}
            className="absolute"
          />
          {apexBox.tp1Y !== null && (
            <div
              style={{
                left: `${apexBox.left}px`,
                top: `${apexBox.tp1Y}px`,
                width: `${apexBox.width}px`,
                borderTop: "1px dashed rgba(0, 245, 160, 0.80)",
              }}
              className="absolute"
            >
              {!isCompactMobile && (
                <span className="absolute right-1.5 -top-4 px-1.5 py-0.2 rounded bg-[#051B14]/95 border border-[#00F5A0]/60 font-mono text-[9.5px] font-bold text-[#00F5A0] whitespace-nowrap">
                  ◈ TP1 (+1.5R %50): {inspectedApexSignal.tp1_price.toFixed(decimals)}
                </span>
              )}
            </div>
          )}
          <div
            style={{
              left: `${apexBox.left}px`,
              top: `${apexBox.entryY}px`,
              width: `${apexBox.width}px`,
              borderTop: "1.5px solid #38BDF8",
            }}
            className="absolute"
          />
          <div
            style={{
              left: `${clampNum(apexBox.left + 6, 8, Math.max(12, dims.w - 230))}px`,
              top: `${clampNum(apexBox.tp2Y - 10, 4, Math.max(12, dims.h - 48))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#061826]/95 border border-[#38BDF8] shadow-md font-mono text-[10px] font-bold text-[#38BDF8] whitespace-nowrap"
          >
            ◈ TP2 (+3.0R): {inspectedApexSignal.tp2_price.toFixed(decimals)}
          </div>
          <div
            style={{
              left: `${clampNum(apexBox.left + 6, 8, Math.max(12, dims.w - 260))}px`,
              top: `${clampNum(apexBox.entryY - 10, 22, Math.max(26, dims.h - 66))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#07111E]/95 border border-[#38BDF8]/80 shadow-xl font-mono text-[10px] font-extrabold text-white whitespace-nowrap"
          >
            ◈ APEX {inspectedApexSignal.direction === "BUY" ? "AL" : "SAT"}: {inspectedApexSignal.entry_price.toFixed(decimals)}
          </div>
          <div
            style={{
              left: `${clampNum(apexBox.left + 6, 8, Math.max(12, dims.w - 210))}px`,
              top: `${clampNum(apexBox.slY - 10, 4, Math.max(12, dims.h - 46))}px`,
            }}
            className="absolute px-2 py-0.5 rounded-md bg-[#22070E]/95 border border-[#FF3B69] shadow-md font-mono text-[10px] font-bold text-[#FDA4AF] whitespace-nowrap"
          >
            🛑 STOP (-1.0R): {inspectedApexSignal.sl_price.toFixed(decimals)}
          </div>
        </div>
      )}

      {/* 2. High-Contrast Signal Callout Badges (STRICTLY Confirmed Engine Signals + Forming + Historical) */}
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
