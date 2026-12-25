"use client";

import { useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  FlaskConical,
  Loader2,
  Minus,
  PlugZap,
  Plus,
  Sparkles,
  Target,
  Zap,
} from "lucide-react";
import { useSizeDisplayMode } from "@/components/MT5LotPicker";
import {
  buildTestWorkspaceHref,
  saveSharedPairContext,
  type TestOrderDraftHandoff,
} from "@/components/WorkspaceSwitcher";
import {
  computeLiveLotOrderMetrics,
  DEFAULT_TRADE_USD,
  evaluatePreTradeDangers,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
  normalizeLot,
  riskUsdToLot,
  usdBudgetToLotsAndUnits,
  type Mt5MarginLeverage,
} from "@/lib/lots";
import { useBudgetPrefill } from "@/lib/memberPrefs";

export interface NormalizedAiOrderLevels {
  entry: number;
  sl: number;
  tp1: number;
  tp2: number;
}

export interface AiExecutionOutcome {
  ok: boolean;
  code?: string;
  messageTr?: string;
  draft?: TestOrderDraftHandoff;
}

/**
 * Compute strictly valid directional `{ entry, sl, tp1, tp2 }` anchored to `liveEntry` (`Ask` for BUY, `Bid` for SELL)
 * using AI's structural SL/TP1/TP2 distances, automatically mirroring when the user chooses the opposite side.
 * Guarantees:
 * - BUY:  `sl < entry < tp1 < tp2`
 * - SELL: `tp2 < tp1 < entry < sl`
 */
export function computeDirectionalAiLevels(
  direction: "BUY" | "SELL",
  liveEntry: number,
  aiSl: number,
  aiTp1: number,
  aiTp2: number,
  decimals: number = 2,
  aiRefEntry?: number,
  atrHint?: number
): NormalizedAiOrderLevels {
  const safeDec = Math.max(0, Math.min(8, Math.round(decimals)));
  const minStep = Math.pow(10, -safeDec);
  const entry = Number(Math.max(liveEntry || aiRefEntry || 1, minStep).toFixed(safeDec));
  const origin = aiRefEntry && aiRefEntry > 0 ? aiRefEntry : entry;

  const fallbackDist = atrHint && atrHint > 0 ? atrHint * 1.35 : Math.max(entry * 0.0022, minStep * 6);
  const rawSlSpan = aiSl > 0 ? Math.abs(origin - aiSl) : fallbackDist;
  const rawTp1Span = aiTp1 > 0 ? Math.abs(aiTp1 - origin) : rawSlSpan * 1.65;
  const rawTp2Span = aiTp2 > 0 ? Math.abs(aiTp2 - origin) : rawSlSpan * 2.75;

  const slDist = Math.max(rawSlSpan, minStep * 4);
  const tp1Dist = Math.max(rawTp1Span, minStep * 4);
  const tp2Dist = Math.max(rawTp2Span, tp1Dist + minStep * 2);

  if (direction === "BUY") {
    const sl = Number(Math.max(minStep, entry - slDist).toFixed(safeDec));
    const tp1 = Number(Math.max(entry + minStep * 2, entry + tp1Dist).toFixed(safeDec));
    const tp2 = Number(Math.max(tp1 + minStep * 2, entry + tp2Dist).toFixed(safeDec));
    return { entry, sl, tp1, tp2 };
  }

  const sl = Number(Math.max(entry + minStep * 2, entry + slDist).toFixed(safeDec));
  const tp1 = Number(Math.max(minStep * 2, entry - tp1Dist).toFixed(safeDec));
  const tp2 = Number(Math.max(minStep, Math.min(tp1 - minStep, entry - tp2Dist)).toFixed(safeDec));
  return { entry, sl, tp1, tp2 };
}

export function triggerNativeSuccessHaptic(): void {
  if (typeof window === "undefined") return;
  try {
    const win = window as unknown as {
      QuantumAndroid?: { triggerHaptic?: (kind: string) => void };
    };
    win.QuantumAndroid?.triggerHaptic?.("success");
    if (!win.QuantumAndroid && typeof navigator !== "undefined" && "vibrate" in navigator) {
      navigator.vibrate([18, 28, 22]);
    }
  } catch {
    // ignore unsupported environments
  }
}

export function AiInstantExecutionBlock({
  workspace,
  symbol,
  timeframe = "5m",
  decimals = 2,
  aiBias,
  aiConfidencePct,
  aiRefEntry,
  aiSl,
  aiTp1,
  aiTp2,
  askPrice,
  bidPrice,
  midPrice,
  atrHint,
  lotSize,
  tradeAmountUsd,
  budgetUsd,
  usedMarginUsd = 0,
  riskPct = 1.0,
  cryptoLeverage = 3,
  mt5MarginLeverage = 200,
  riskSpreadScore,
  costErosionPct,
  liveRsi,
  pricedIn,
  pricedInNoteTr,
  shockwaveActive,
  shockwaveNoteTr,
  ordering = false,
  onLotChange,
  onTradeAmountUsdChange,
  onBudgetChange,
  onSyncChartLevels,
  onApplyLevelsToForm,
  onConnectBroker,
  onExecuteAiOrder,
}: {
  workspace: "PRO" | "PERSONAL" | "TEST";
  symbol: string;
  timeframe?: string;
  decimals?: number;
  aiBias: string | null | undefined;
  aiConfidencePct?: number | null;
  aiRefEntry?: number;
  aiSl: number;
  aiTp1: number;
  aiTp2: number;
  askPrice?: number;
  bidPrice?: number;
  midPrice?: number;
  atrHint?: number;
  lotSize: number;
  tradeAmountUsd?: number;
  budgetUsd: number;
  usedMarginUsd?: number;
  riskPct?: number;
  cryptoLeverage?: number;
  mt5MarginLeverage?: Mt5MarginLeverage;
  riskSpreadScore?: number | null;
  costErosionPct?: number | null;
  liveRsi?: number | null;
  pricedIn?: boolean;
  pricedInNoteTr?: string;
  shockwaveActive?: boolean;
  shockwaveNoteTr?: string;
  ordering?: boolean;
  onLotChange: (nextLot: number) => void;
  onTradeAmountUsdChange?: (nextUsd: number) => void;
  onBudgetChange?: (nextBudgetUsd: number) => void;
  onSyncChartLevels?: (levels: NormalizedAiOrderLevels, side: "BUY" | "SELL") => void;
  onApplyLevelsToForm?: (levels: NormalizedAiOrderLevels, side: "BUY" | "SELL") => void;
  onConnectBroker?: () => void;
  onExecuteAiOrder: (
    direction: "BUY" | "SELL",
    levels: NormalizedAiOrderLevels,
    lotSize?: number,
    budgetUsd?: number
  ) => Promise<AiExecutionOutcome | void>;
}) {
  const router = useRouter();
  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";
  const lotSpec = getLotSpec(symbol);
  const [internalTradeUsd, setInternalTradeUsd] = useState<number>(DEFAULT_TRADE_USD);
  useBudgetPrefill(setInternalTradeUsd); // pre-filled with the member's default budget
  const activeTradeUsd = Math.max(
    1,
    Number.isFinite(tradeAmountUsd) && (tradeAmountUsd ?? 0) > 0
      ? (tradeAmountUsd as number)
      : internalTradeUsd
  );

  const updateTradeUsd = (nextVal: number) => {
    const clean = Math.max(1, Number(nextVal.toFixed(2)));
    setInternalTradeUsd(clean);
    onTradeAmountUsdChange?.(clean);
  };

  const verdict: "BUY" | "SELL" | "WAIT" = useMemo(() => {
    const b = String(aiBias || "").toUpperCase();
    if (b === "BUY" || b === "AL") return "BUY";
    if (b === "SELL" || b === "SAT") return "SELL";
    return "WAIT";
  }, [aiBias]);

  const [previewSide, setPreviewSide] = useState<"BUY" | "SELL">(verdict === "SELL" ? "SELL" : "BUY");
  const [submittingSide, setSubmittingSide] = useState<"BUY" | "SELL" | null>(null);
  const [inlineBrokerPrompt, setInlineBrokerPrompt] = useState<{
    messageTr?: string;
    draft: TestOrderDraftHandoff;
  } | null>(null);

  useEffect(() => {
    if (verdict === "BUY" || verdict === "SELL") {
      setPreviewSide(verdict);
    }
  }, [verdict, symbol]);

  useEffect(() => {
    setInlineBrokerPrompt(null);
  }, [symbol, lotSize]);

  const fallbackPx = midPrice ?? aiRefEntry ?? 0;
  const buyEntry = (askPrice && askPrice > 0 ? askPrice : fallbackPx) || 1;
  const sellEntry = (bidPrice && bidPrice > 0 ? bidPrice : fallbackPx) || 1;

  const buyLevels = useMemo(
    () =>
      computeDirectionalAiLevels(
        "BUY",
        buyEntry,
        aiSl,
        aiTp1,
        aiTp2,
        decimals,
        aiRefEntry,
        atrHint
      ),
    [aiRefEntry, aiSl, aiTp1, aiTp2, atrHint, buyEntry, decimals]
  );

  const sellLevels = useMemo(
    () =>
      computeDirectionalAiLevels(
        "SELL",
        sellEntry,
        aiSl,
        aiTp1,
        aiTp2,
        decimals,
        aiRefEntry,
        atrHint
      ),
    [aiRefEntry, aiSl, aiTp1, aiTp2, atrHint, decimals, sellEntry]
  );

  const activeLevels = previewSide === "SELL" ? sellLevels : buyLevels;
  const safeBalance = Math.max(1, Number.isFinite(budgetUsd) && budgetUsd > 0 ? budgetUsd : 100);
  const freeMarginUsd = Math.max(0, safeBalance - Math.max(0, usedMarginUsd));

  const usdSizing = useMemo(
    () => usdBudgetToLotsAndUnits(symbol, activeTradeUsd, activeLevels.entry, cryptoLeverage || 3),
    [symbol, activeTradeUsd, activeLevels.entry, cryptoLeverage]
  );
  const effectiveLotForCalc = isLotMode ? lotSize : usdSizing.lotSize;

  const liveMetrics = useMemo(
    () =>
      computeLiveLotOrderMetrics({
        symbol,
        direction: previewSide,
        lotSize: effectiveLotForCalc,
        entryPrice: activeLevels.entry,
        stopLoss: activeLevels.sl,
        tp1Price: activeLevels.tp1,
        tp2Price: activeLevels.tp2,
        balanceUsd: safeBalance,
        cryptoLeverage,
        mt5MarginLeverage,
        decimals,
        allowSubMicroLot: !isLotMode,
        directMarginUsd: isLotMode ? undefined : activeTradeUsd,
      }),
    [
      activeLevels.entry,
      activeLevels.sl,
      activeLevels.tp1,
      activeLevels.tp2,
      activeTradeUsd,
      cryptoLeverage,
      decimals,
      effectiveLotForCalc,
      isLotMode,
      mt5MarginLeverage,
      previewSide,
      safeBalance,
      symbol,
    ]
  );

  const tp1NetUsd = liveMetrics.expectedTp1ProfitUsd;

  const warnings = useMemo(
    () =>
      evaluatePreTradeDangers({
        symbol,
        selectedSide: previewSide,
        lotSize: effectiveLotForCalc,
        entryPrice: activeLevels.entry,
        stopLoss: activeLevels.sl,
        tp1Price: activeLevels.tp1,
        tp2Price: activeLevels.tp2,
        balanceUsd: safeBalance,
        usedMarginUsd,
        cryptoLeverage,
        mt5MarginLeverage,
        aiBias: verdict === "WAIT" ? null : verdict,
        aiConfidencePct: aiConfidencePct ?? null,
        riskSpreadScore: riskSpreadScore ?? null,
        costErosionPct: costErosionPct ?? null,
        liveRsi: liveRsi ?? null,
        pricedIn: Boolean(pricedIn),
        pricedInNoteTr,
        shockwaveActive: Boolean(shockwaveActive),
        shockwaveNoteTr,
      }),
    [
      activeLevels.entry,
      activeLevels.sl,
      activeLevels.tp1,
      activeLevels.tp2,
      aiConfidencePct,
      costErosionPct,
      cryptoLeverage,
      effectiveLotForCalc,
      liveRsi,
      mt5MarginLeverage,
      previewSide,
      pricedIn,
      pricedInNoteTr,
      riskSpreadScore,
      safeBalance,
      shockwaveActive,
      shockwaveNoteTr,
      symbol,
      usedMarginUsd,
      verdict,
    ]
  );

  // Surface critical margin/liquidation/R:R/shockwave danger + 1-tap safe lot right above buttons
  const criticalWarning = useMemo(() => {
    const crit = warnings.find(
      (w) =>
        w.severity === "critical" ||
        w.id === "OVERSIZED_LOT" ||
        w.id === "POOR_RR_OR_SPREAD" ||
        w.id === "NEWS_SHOCKWAVE" ||
        w.id === "NEWS_PRICED_IN"
    );
    if (crit) return crit;
    if (freeMarginUsd > 0 && liveMetrics.marginUsedUsd > freeMarginUsd * 0.95) {
      const safeLot = riskUsdToLot(
        symbol,
        Math.max(0.05, safeBalance * 0.015),
        activeLevels.entry,
        activeLevels.sl,
        freeMarginUsd,
        cryptoLeverage,
        mt5MarginLeverage,
        true
      );
      return {
        id: "OVERSIZED_LOT" as const,
        severity: "critical" as const,
        titleTr: `Teminat serbest bakiyenin %95'ini aşıyor ($${liveMetrics.marginUsedUsd.toFixed(2)} / $${freeMarginUsd.toFixed(2)})`,
        detailTr: "",
        safeLotSuggestion: safeLot < lotSize ? safeLot : lotSpec.minLot,
      };
    }
    return null;
  }, [
    activeLevels.entry,
    activeLevels.sl,
    cryptoLeverage,
    freeMarginUsd,
    liveMetrics.marginUsedUsd,
    lotSize,
    lotSpec.minLot,
    mt5MarginLeverage,
    safeBalance,
    symbol,
    warnings,
  ]);

  const stepLot = (deltaDir: -1 | 1) => {
    const next = normalizeLot(symbol, lotSize + deltaDir * lotSpec.step, true);
    onLotChange(next);
  };

  const stepTradeUsd = (deltaDir: -1 | 1) => {
    const stepAmt = activeTradeUsd < 10 ? 1 : activeTradeUsd < 50 ? 5 : activeTradeUsd < 200 ? 10 : 25;
    const nextUsd = Math.max(1, Number((activeTradeUsd + deltaDir * stepAmt).toFixed(2)));
    updateTradeUsd(nextUsd);
  };

  const handleTapExecute = async (side: "BUY" | "SELL") => {
    if (ordering || submittingSide) return;
    setPreviewSide(side);
    setInlineBrokerPrompt(null);
    const chosenLevels = side === "SELL" ? sellLevels : buyLevels;
    onSyncChartLevels?.(chosenLevels, side);

    setSubmittingSide(side);
    try {
      const outcome = await onExecuteAiOrder(
        side,
        chosenLevels,
        isLotMode ? lotSize : undefined,
        isLotMode ? undefined : activeTradeUsd
      );
      if (outcome && !outcome.ok && outcome.code === "REAL_BROKER_REQUIRED") {
        setInlineBrokerPrompt({
          messageTr: outcome.messageTr,
          draft: outcome.draft ?? {
            symbol,
            timeframe,
            direction: side,
            lot_size: isLotMode ? lotSize : undefined,
            budget_usd: isLotMode ? safeBalance : activeTradeUsd,
            entry_price: chosenLevels.entry,
            stop_loss: chosenLevels.sl,
            tp1: chosenLevels.tp1,
            tp2: chosenLevels.tp2,
            leverage: cryptoLeverage,
            mt5_margin_leverage: mt5MarginLeverage,
            auto_execute: true,
          },
        });
        return;
      }
      if (!outcome || outcome.ok) {
        triggerNativeSuccessHaptic();
      }
    } finally {
      setSubmittingSide(null);
    }
  };

  const handleOpenAndExecuteInTest = () => {
    if (!inlineBrokerPrompt) return;
    const draftWithAuto: TestOrderDraftHandoff = {
      ...inlineBrokerPrompt.draft,
      auto_execute: true,
    };
    saveSharedPairContext(draftWithAuto.symbol, draftWithAuto.timeframe || timeframe);
    const url = buildTestWorkspaceHref(draftWithAuto);
    setInlineBrokerPrompt(null);
    router.push(url);
  };

  const isBusy = ordering || submittingSide !== null;
  const lotLabel = formatLotLabel(symbol, lotSize);
  const sizeBadgeText = isLotMode ? lotLabel : formatUsdAmount(activeTradeUsd);

  return (
    <div
      data-testid="ai-instant-execution-block"
      className="rounded-xl bg-[#080B0F] border border-indigo-400/35 p-2.5 space-y-2 text-xs"
    >
      {/* Live AI SL / TP1 / TP2 Line */}
      <div
        data-testid="ai-levels-summary-line"
        className="flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono tabular-nums"
      >
        <span className="text-muted">
          SL <strong className="text-short">{activeLevels.sl}</strong> · TP1{" "}
          <strong className="text-long">{activeLevels.tp1}</strong> · TP2{" "}
          <strong className="text-long">{activeLevels.tp2}</strong>
        </span>
        <span className="text-[9.5px] text-indigo-300 font-semibold">
          Giriş ({previewSide === "BUY" ? "Ask" : "Bid"}): {activeLevels.entry}
        </span>
      </div>

      {/* 1-Line Mini Lot / Budget Stepper + Live Margin / Risk / TP1 Strip */}
      <div
        data-testid="ai-mini-risk-strip"
        className="flex flex-wrap items-center justify-between gap-1.5 rounded-lg bg-[#0D131D] border border-[#1E293B] px-2 py-1.5"
      >
        <div className="inline-flex items-center gap-1 bg-[#070A0F] border border-[#243248] rounded-lg p-0.5 shrink-0">
          <button
            type="button"
            data-testid="ai-mini-lot-minus"
            disabled={isBusy}
            onClick={() => (isLotMode ? stepLot(-1) : stepTradeUsd(-1))}
            aria-label="Azalt"
            className="w-6 h-6 rounded-md bg-[#131B28] hover:bg-[#1B2638] text-ink inline-flex items-center justify-center disabled:opacity-40"
          >
            <Minus className="w-3 h-3" />
          </button>
          <span
            data-testid="ai-mini-lot-value"
            className="px-1.5 font-mono text-[11px] font-bold text-gold tabular-nums whitespace-nowrap"
          >
            {sizeBadgeText}
          </span>
          <button
            type="button"
            data-testid="ai-mini-lot-plus"
            disabled={isBusy}
            onClick={() => (isLotMode ? stepLot(1) : stepTradeUsd(1))}
            aria-label="Artır"
            className="w-6 h-6 rounded-md bg-[#131B28] hover:bg-[#1B2638] text-ink inline-flex items-center justify-center disabled:opacity-40"
          >
            <Plus className="w-3 h-3" />
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[10px] tabular-nums">
          <span className="text-muted">
            Teminat: <strong className="text-ink">${liveMetrics.marginUsedUsd.toFixed(2)}</strong>
          </span>
          <span className="text-muted">
            Risk: <strong className="text-short">-${liveMetrics.riskUsd.toFixed(2)}</strong>
          </span>
          <span className="text-muted">
            TP1:{" "}
            <strong className="text-long">
              {tp1NetUsd >= 0 ? "+" : ""}${tp1NetUsd.toFixed(2)}
            </strong>
          </span>
        </div>
      </div>

      {/* Inline Critical Risk Warning + 1-Tap Safe Lot Pill */}
      {criticalWarning && (
        <div
          data-testid="ai-critical-risk-warning"
          className="rounded-lg bg-short/12 border border-short/45 px-2 py-1.5 flex flex-wrap items-center justify-between gap-1.5 text-[10px]"
        >
          <span className="text-short font-medium inline-flex items-center gap-1 min-w-0">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span className="leading-snug">{criticalWarning.titleTr}</span>
          </span>
          {criticalWarning.safeLotSuggestion && criticalWarning.safeLotSuggestion < lotSize && (
            <button
              type="button"
              data-testid="ai-safe-lot-btn"
              onClick={() => onLotChange(criticalWarning.safeLotSuggestion!)}
              className="h-6 px-2 rounded-md bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/60 text-emerald-200 font-mono text-[10px] font-bold inline-flex items-center gap-1 whitespace-nowrap"
            >
              <Target className="w-3 h-3 shrink-0" />
              <span>🎯 Güvenli Lota Düşür ({formatLotLabel(symbol, criticalWarning.safeLotSuggestion)})</span>
            </button>
          )}
        </div>
      )}

      {/* Instant Execution Action Buttons Based on AI Verdict */}
      {verdict === "BUY" && (
        <div className="space-y-1.5">
          <button
            type="button"
            data-testid="ai-instant-buy-btn"
            disabled={isBusy}
            onMouseEnter={() => setPreviewSide("BUY")}
            onFocus={() => setPreviewSide("BUY")}
            onClick={() => void handleTapExecute("BUY")}
            className="w-full min-h-[44px] px-2.5 py-1.5 rounded-xl bg-emerald-500/22 hover:bg-emerald-500/32 border border-emerald-400/75 text-emerald-200 shadow-[0_0_16px_rgba(16,185,129,0.22)] flex flex-col items-center justify-center gap-0.5 transition-all disabled:opacity-50"
          >
            <div className="flex flex-wrap items-center justify-center gap-1.5 text-[11px] font-bold leading-tight">
              {submittingSide === "BUY" ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                  <span>İşlem Açılıyor...</span>
                </>
              ) : (
                <>
                  <Zap className="w-3.5 h-3.5 text-emerald-300 shrink-0" />
                  <span>
                    ⚡ AI Seviyeleriyle Hemen {workspace === "TEST" ? "TEST BUY" : "BUY"} ({sizeBadgeText})
                  </span>
                  <span className="px-1.5 py-0.2 rounded-full bg-emerald-400/20 border border-emerald-300/50 text-[9px] text-emerald-100 font-semibold">
                    ⭐ AI Önerisi
                  </span>
                </>
              )}
            </div>
            <span className="text-[9.5px] font-mono text-ink/90 tabular-nums">
              SL {buyLevels.sl} · TP1 {buyLevels.tp1} · TP2 {buyLevels.tp2}
            </span>
          </button>

          <div className={`grid ${onApplyLevelsToForm ? "grid-cols-2" : "grid-cols-1"} gap-1.5`}>
            <button
              type="button"
              data-testid="ai-instant-sell-btn"
              disabled={isBusy}
              onMouseEnter={() => setPreviewSide("SELL")}
              onFocus={() => setPreviewSide("SELL")}
              onClick={() => void handleTapExecute("SELL")}
              className="min-h-[36px] px-2 rounded-lg bg-short/15 hover:bg-short/25 border border-short/45 text-short text-[10.5px] font-bold inline-flex items-center justify-center gap-1 transition-colors disabled:opacity-50"
            >
              {submittingSide === "SELL" ? (
                <>
                  <Loader2 className="w-3 h-3 animate-spin" />
                  <span>Açılıyor...</span>
                </>
              ) : (
                <span>⚡ AI Seviyeleriyle SELL</span>
              )}
            </button>

            {onApplyLevelsToForm && (
              <button
                type="button"
                data-testid="ai-apply-levels-btn"
                onClick={() => onApplyLevelsToForm(activeLevels, previewSide)}
                className="min-h-[36px] px-2 rounded-lg bg-indigo-500/12 hover:bg-indigo-500/22 border border-indigo-400/45 text-indigo-200 text-[10.5px] font-semibold inline-flex items-center justify-center gap-1 transition-colors"
              >
                <Sparkles className="w-3 h-3 text-emerald-400 shrink-0" />
                <span className="truncate">Seviyeleri Forma Aktar</span>
              </button>
            )}
          </div>
        </div>
      )}

      {verdict === "SELL" && (
        <div className="space-y-1.5">
          <button
            type="button"
            data-testid="ai-instant-sell-btn"
            disabled={isBusy}
            onMouseEnter={() => setPreviewSide("SELL")}
            onFocus={() => setPreviewSide("SELL")}
            onClick={() => void handleTapExecute("SELL")}
            className="w-full min-h-[44px] px-2.5 py-1.5 rounded-xl bg-short/22 hover:bg-short/32 border border-short/75 text-short shadow-[0_0_16px_rgba(242,73,92,0.22)] flex flex-col items-center justify-center gap-0.5 transition-all disabled:opacity-50"
          >
            <div className="flex flex-wrap items-center justify-center gap-1.5 text-[11px] font-bold leading-tight">
              {submittingSide === "SELL" ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                  <span>İşlem Açılıyor...</span>
                </>
              ) : (
                <>
                  <Zap className="w-3.5 h-3.5 shrink-0" />
                  <span>
                    ⚡ AI Seviyeleriyle Hemen {workspace === "TEST" ? "TEST SELL" : "SELL"} ({sizeBadgeText})
                  </span>
                  <span className="px-1.5 py-0.2 rounded-full bg-short/25 border border-short/60 text-[9px] text-rose-100 font-semibold">
                    ⭐ AI Önerisi
                  </span>
                </>
              )}
            </div>
            <span className="text-[9.5px] font-mono text-ink/90 tabular-nums">
              SL {sellLevels.sl} · TP1 {sellLevels.tp1} · TP2 {sellLevels.tp2}
            </span>
          </button>

          <div className={`grid ${onApplyLevelsToForm ? "grid-cols-2" : "grid-cols-1"} gap-1.5`}>
            <button
              type="button"
              data-testid="ai-instant-buy-btn"
              disabled={isBusy}
              onMouseEnter={() => setPreviewSide("BUY")}
              onFocus={() => setPreviewSide("BUY")}
              onClick={() => void handleTapExecute("BUY")}
              className="min-h-[36px] px-2 rounded-lg bg-long/15 hover:bg-long/25 border border-long/45 text-long text-[10.5px] font-bold inline-flex items-center justify-center gap-1 transition-colors disabled:opacity-50"
            >
              {submittingSide === "BUY" ? (
                <>
                  <Loader2 className="w-3 h-3 animate-spin" />
                  <span>Açılıyor...</span>
                </>
              ) : (
                <span>⚡ AI Seviyeleriyle BUY</span>
              )}
            </button>

            {onApplyLevelsToForm && (
              <button
                type="button"
                data-testid="ai-apply-levels-btn"
                onClick={() => onApplyLevelsToForm(activeLevels, previewSide)}
                className="min-h-[36px] px-2 rounded-lg bg-indigo-500/12 hover:bg-indigo-500/22 border border-indigo-400/45 text-indigo-200 text-[10.5px] font-semibold inline-flex items-center justify-center gap-1 transition-colors"
              >
                <Sparkles className="w-3 h-3 text-emerald-400 shrink-0" />
                <span className="truncate">Seviyeleri Forma Aktar</span>
              </button>
            )}
          </div>
        </div>
      )}

      {verdict === "WAIT" && (
        <div className="space-y-1.5">
          <div
            data-testid="ai-wait-caution-note"
            className="px-2 py-1 rounded-lg bg-amber-500/10 border border-amber-400/35 text-amber-200 text-[10px] leading-snug"
          >
            ⚠️ AI henüz teyit bekliyor — işlem kendi onayınızla AI SL/TP seviyelerinde açılır.
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              data-testid="ai-instant-buy-btn"
              disabled={isBusy}
              onMouseEnter={() => setPreviewSide("BUY")}
              onFocus={() => setPreviewSide("BUY")}
              onClick={() => void handleTapExecute("BUY")}
              className="min-h-[42px] px-2 py-1 rounded-xl bg-long/20 hover:bg-long/30 border border-long/65 text-long font-bold text-[11px] flex flex-col items-center justify-center leading-tight transition-colors disabled:opacity-50"
            >
              {submittingSide === "BUY" ? (
                <span className="inline-flex items-center gap-1">
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>Açılıyor...</span>
                </span>
              ) : (
                <>
                  <span>⚡ AI Seviyeleriyle {workspace === "TEST" ? "TEST BUY" : "BUY"}</span>
                  <span className="text-[9.5px] font-mono text-ink/90">{sizeBadgeText}</span>
                </>
              )}
            </button>

            <button
              type="button"
              data-testid="ai-instant-sell-btn"
              disabled={isBusy}
              onMouseEnter={() => setPreviewSide("SELL")}
              onFocus={() => setPreviewSide("SELL")}
              onClick={() => void handleTapExecute("SELL")}
              className="min-h-[42px] px-2 py-1 rounded-xl bg-short/20 hover:bg-short/30 border border-short/65 text-short font-bold text-[11px] flex flex-col items-center justify-center leading-tight transition-colors disabled:opacity-50"
            >
              {submittingSide === "SELL" ? (
                <span className="inline-flex items-center gap-1">
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>Açılıyor...</span>
                </span>
              ) : (
                <>
                  <span>⚡ AI Seviyeleriyle {workspace === "TEST" ? "TEST SELL" : "SELL"}</span>
                  <span className="text-[9.5px] font-mono text-ink/90">{sizeBadgeText}</span>
                </>
              )}
            </button>
          </div>

          {onApplyLevelsToForm && (
            <button
              type="button"
              data-testid="ai-apply-levels-btn"
              onClick={() => onApplyLevelsToForm(activeLevels, previewSide)}
              className="w-full h-8 rounded-lg bg-indigo-500/12 hover:bg-indigo-500/22 border border-indigo-400/45 text-indigo-200 text-[10.5px] font-semibold inline-flex items-center justify-center gap-1.5 transition-colors"
            >
              <Sparkles className="w-3 h-3 text-emerald-400 shrink-0" />
              <span>✨ AI Seviyelerini Uygula (Forma Aktar)</span>
            </button>
          )}
        </div>
      )}

      {/* Inline Real-Broker Boundary Prompt Inside AI Card (for Pro & Personal) */}
      {inlineBrokerPrompt && (
        <div
          data-testid="ai-inline-broker-prompt"
          className="rounded-xl bg-[#0D1420] border border-[#38BDF8]/55 p-2.5 space-y-2 text-[11px]"
        >
          <p className="text-muted leading-snug">
            {inlineBrokerPrompt.messageTr ||
              "Aktif gerçek borsa API bağlantısı bulunamadı. AI seviyelerindeki bu emri tek tıkla Test Alanında açabilir veya gerçek borsa bağlayabilirsiniz:"}
          </p>
          <div className="grid grid-cols-1 gap-1.5">
            <button
              type="button"
              data-testid="ai-open-in-test-btn"
              onClick={handleOpenAndExecuteInTest}
              className="min-h-[38px] px-2.5 py-1.5 rounded-lg bg-[#38BDF8]/20 hover:bg-[#38BDF8]/30 border border-[#38BDF8]/70 text-[#38BDF8] font-bold text-[11px] inline-flex items-center justify-center gap-1.5 transition-colors"
            >
              <FlaskConical className="w-3.5 h-3.5 shrink-0" />
              <span>🧪 Tek Tıkla Test Alanında Aç</span>
            </button>
            {onConnectBroker && (
              <button
                type="button"
                data-testid="ai-connect-broker-inline-btn"
                onClick={() => {
                  setInlineBrokerPrompt(null);
                  onConnectBroker();
                }}
                className="min-h-[36px] px-2.5 py-1.5 rounded-lg bg-[#141C28] hover:bg-[#1B2638] border border-gold/50 text-gold font-semibold text-[11px] inline-flex items-center justify-center gap-1.5 transition-colors"
              >
                <PlugZap className="w-3.5 h-3.5 shrink-0" />
                <span>🔌 Gerçek Borsa Bağla</span>
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
