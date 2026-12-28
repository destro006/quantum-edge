"use client";

import { useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import { FlaskConical, Sparkles, X, Zap } from "lucide-react";
import { SizeDisplayToggle, useSizeDisplayMode } from "@/components/MT5LotPicker";
import type { ClickedChartAiLevelsResponse } from "@/lib/chartDeepApi";
import { formatLotLabel, getLotSpec, normalizeLot, usdBudgetToLotsAndUnits } from "@/lib/lots";
import { LocaleNumberInput } from "@/lib/num";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";
import { testWorkspaceApi } from "@/lib/testWorkspaceApi";
import { useDefaultBudgetUsd } from "@/lib/memberPrefs";

export interface QuickChartOrderSubmission {
  direction: "BUY" | "SELL";
  entryPrice: number;
  stopLoss: number;
  tp1: number;
  tp2: number;
  stakeUsd: number;
  lotSize?: number;
  leverage: number;
  useClickedEntry: boolean;
}

export function QuickChartTradePopover({
  open,
  anchorX,
  anchorY,
  containerWidth,
  containerHeight,
  symbol,
  timeframe,
  decimals,
  aiPack,
  livePrice,
  workspaceScope = "PERSONAL",
  liveBrokerConnected = false,
  initialStakeUsd,
  initialLeverage = 3,
  ordering = false,
  onClose,
  onLevelsDraftChange,
  onSubmitOrder,
  onToast,
}: {
  open: boolean;
  anchorX: number;
  anchorY: number;
  containerWidth: number;
  containerHeight: number;
  symbol: string;
  timeframe: string;
  decimals: number;
  aiPack: ClickedChartAiLevelsResponse;
  livePrice: number;
  workspaceScope?: "PERSONAL" | "TEST";
  liveBrokerConnected?: boolean;
  initialStakeUsd?: number;
  initialLeverage?: number;
  ordering?: boolean;
  onClose: () => void;
  onLevelsDraftChange?: (lv: { entry: number; sl: number; tp1: number; tp2: number }) => void;
  onSubmitOrder: (order: QuickChartOrderSubmission) => Promise<void> | void;
  onToast?: (msg: string, tone?: "ok" | "err") => void;
}) {
  const router = useRouter();
  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";
  const lotSpec = getLotSpec(symbol);

  const [entryMode, setEntryMode] = useState<"CLICKED" | "MARKET">("CLICKED");
  const [previewSide, setPreviewSide] = useState<"BUY" | "SELL">(aiPack.active.direction);
  const [slPrice, setSlPrice] = useState<number>(aiPack.active.sl_price);
  const [tp1Price, setTp1Price] = useState<number>(aiPack.active.tp1_price);
  const [tp2Price, setTp2Price] = useState<number>(aiPack.active.tp2_price);
  const defaultUsd = useDefaultBudgetUsd();
  const [stakeUsd, setStakeUsd] = useState<number>(Math.max(1, initialStakeUsd || defaultUsd));
  const [lotInput, setLotInput] = useState<number>(lotSpec.minLot);
  const [leverage, setLeverage] = useState<number>(Math.max(1, Math.min(20, initialLeverage || 3)));
  const [testSubmitting, setTestSubmitting] = useState(false);

  // Sync when user double-clicks a new point on the chart
  useEffect(() => {
    setEntryMode("CLICKED");
    setPreviewSide(aiPack.active.direction);
    setSlPrice(aiPack.active.sl_price);
    setTp1Price(aiPack.active.tp1_price);
    setTp2Price(aiPack.active.tp2_price);
  }, [
    aiPack.clicked_entry_price,
    aiPack.active.direction,
    aiPack.active.sl_price,
    aiPack.active.tp1_price,
    aiPack.active.tp2_price,
  ]);

  // Dismiss cleanly on ESC
  useEffect(() => {
    if (!open) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const activeEntry = useMemo(() => {
    const clickedVal = isFiniteNum(aiPack.clicked_entry_price) ? aiPack.clicked_entry_price : 0;
    if (entryMode === "CLICKED") return clickedVal;
    const mktRef = isFiniteNum(livePrice) && livePrice > 0 ? livePrice : (Number(aiPack.live_price) || clickedVal);
    return Number(mktRef.toFixed(decimals));
  }, [entryMode, aiPack.clicked_entry_price, aiPack.live_price, livePrice, decimals]);

  const switchSideLevels = (nextSide: "BUY" | "SELL") => {
    setPreviewSide(nextSide);
    const preset = aiPack.sides[nextSide];
    const delta = activeEntry - aiPack.clicked_entry_price;
    const nextSl = Number((preset.sl_price + delta).toFixed(decimals));
    const nextTp1 = Number((preset.tp1_price + delta).toFixed(decimals));
    const nextTp2 = Number((preset.tp2_price + delta).toFixed(decimals));
    setSlPrice(nextSl);
    setTp1Price(nextTp1);
    setTp2Price(nextTp2);
    onLevelsDraftChange?.({ entry: activeEntry, sl: nextSl, tp1: nextTp1, tp2: nextTp2 });
  };

  // Compute live dollar risk, profit, and Net R:R
  const liveMetrics = useMemo(() => {
    const pip = Math.pow(10, -Math.min(decimals, 5));
    const slSpan = Math.max(Math.abs(activeEntry - slPrice), pip * 2);
    const tp2Span = Math.max(Math.abs(tp2Price - activeEntry), pip * 2);
    const rr = Number((tp2Span / slSpan).toFixed(2));
    const cfdScale = lotSpec.assetClass === "CRYPTO" ? 1 : lotSpec.assetClass === "FOREX" ? 10 : 6;
    const notional = stakeUsd * leverage * cfdScale;
    const riskUsd = Number(Math.min(stakeUsd * 0.95, notional * (slSpan / Math.max(activeEntry, 1e-9))).toFixed(2));
    const rewardUsd = Number((riskUsd * rr).toFixed(2));
    const conv = usdBudgetToLotsAndUnits(symbol, stakeUsd, activeEntry, leverage);
    return {
      rr,
      riskUsd,
      rewardUsd,
      eqLot: normalizeLot(symbol, conv.lotSize, true),
    };
  }, [activeEntry, slPrice, tp2Price, decimals, lotSpec.assetClass, stakeUsd, leverage, symbol]);

  if (!open) return null;

  // Viewport-clamp popover coordinates inside the chart container so it NEVER overflows screen edges
  const cardW = Math.min(340, Math.max(288, containerWidth - 16));
  const cardH = 398;
  const clampedLeft = Math.max(8, Math.min(anchorX + 14, Math.max(8, containerWidth - cardW - 8)));
  const clampedTop = Math.max(8, Math.min(anchorY - 70, Math.max(8, containerHeight - cardH - 8)));

  const buildValidLevelsForDirection = (side: "BUY" | "SELL") => {
    const pip = Math.pow(10, -Math.min(decimals, 5));
    const slValid = side === "BUY" ? slPrice < activeEntry : slPrice > activeEntry;
    const tpValid = side === "BUY" ? tp1Price > activeEntry && tp2Price > tp1Price : tp1Price < activeEntry && tp2Price < tp1Price;

    if (side === previewSide && slValid && tpValid) {
      return { sl: slPrice, tp1: tp1Price, tp2: tp2Price };
    }
    // Automatically mirror/recompute valid levels for the clicked side so invalid SL/TP errors are impossible!
    const preset = aiPack.sides[side];
    const slSpan = Math.max(Math.abs(preset.entry_price - preset.sl_price), pip * 5);
    const tp1Span = Math.max(Math.abs(preset.tp1_price - preset.entry_price), slSpan * 1.6);
    const tp2Span = Math.max(Math.abs(preset.tp2_price - preset.entry_price), slSpan * 2.5);
    if (side === "BUY") {
      return {
        sl: Number(Math.max(pip, activeEntry - slSpan).toFixed(decimals)),
        tp1: Number((activeEntry + tp1Span).toFixed(decimals)),
        tp2: Number((activeEntry + tp2Span).toFixed(decimals)),
      };
    }
    return {
      sl: Number((activeEntry + slSpan).toFixed(decimals)),
      tp1: Number(Math.max(pip, activeEntry - tp1Span).toFixed(decimals)),
      tp2: Number(Math.max(pip, activeEntry - tp2Span).toFixed(decimals)),
    };
  };

  const handleExecute = async (side: "BUY" | "SELL") => {
    const valid = buildValidLevelsForDirection(side);
    setPreviewSide(side);
    setSlPrice(valid.sl);
    setTp1Price(valid.tp1);
    setTp2Price(valid.tp2);
    onLevelsDraftChange?.({ entry: activeEntry, ...valid });

    await onSubmitOrder({
      direction: side,
      entryPrice: activeEntry,
      stopLoss: valid.sl,
      tp1: valid.tp1,
      tp2: valid.tp2,
      stakeUsd,
      lotSize: isLotMode ? lotInput : undefined,
      leverage,
      useClickedEntry: entryMode === "CLICKED",
    });
    onClose();
  };

  const handleInstantTestHandoff = async () => {
    if (testSubmitting) return;
    setTestSubmitting(true);
    const side = previewSide;
    const valid = buildValidLevelsForDirection(side);
    try {
      const tr = await testWorkspaceApi.placeOrder({
        symbol,
        direction: side,
        timeframe,
        entry_price: activeEntry,
        stop_loss: valid.sl,
        tp1: valid.tp1,
        tp2: valid.tp2,
        budget_usd: isLotMode ? undefined : stakeUsd,
        lot_size: isLotMode ? lotInput : undefined,
        leverage,
      });
      onToast?.(
        `✅ ${tr.symbol} ${side} @ ${activeEntry} ($${stakeUsd}) Test & Simülasyon kasasında açıldı!`,
        "ok"
      );
      onClose();
      router.push(`/test?symbol=${encodeURIComponent(symbol)}&tf=${encodeURIComponent(timeframe)}`);
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : "Test emri açılamadı", "err");
    } finally {
      setTestSubmitting(false);
    }
  };

  const mechBadge = aiPack.sides[previewSide].order_mechanic_tr;
  const aiFavored = aiPack.ai_recommended_direction;

  return (
    <div
      data-chart-ui="true"
      data-testid="quick-chart-trade-popover"
      style={{ left: `${clampedLeft}px`, top: `${clampedTop}px`, width: `${cardW}px` }}
      onPointerDown={(e) => e.stopPropagation()}
      onPointerUp={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}
      className="absolute z-40 rounded-2xl bg-[#0B101A]/95 backdrop-blur-md border border-[#38BDF8]/65 shadow-[0_18px_48px_rgba(0,0,0,0.75)] p-3 space-y-2.5 text-xs select-none"
    >
      {/* Header */}
      <div className="flex items-center justify-between gap-2 border-b border-[#1E293B] pb-2">
        <div className="min-w-0">
          <div className="font-bold text-[#38BDF8] inline-flex items-center gap-1.5">
            <Zap className="w-3.5 h-3.5 text-gold shrink-0" />
            <span>⚡ Hızlı Al-Sat ({symbol})</span>
          </div>
          <div className="text-[10px] text-emerald-300 font-mono truncate mt-0.5">
            {entryMode === "CLICKED" ? mechBadge : "⚡ Anlık Piyasa Fiyatı Aktif"}
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Kapat"
          className="h-6 w-6 rounded-lg bg-[#131C2B] hover:bg-[#1B273B] text-muted hover:text-ink inline-flex items-center justify-center shrink-0"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Clicked Entry Price vs Instant Market Toggle (Clicked Active by Default!) */}
      <div className="grid grid-cols-2 gap-1 p-0.5 rounded-xl bg-[#070A10] border border-[#1E2636] font-mono text-[10.5px]">
        <button
          type="button"
          data-testid="quick-popover-clicked-price-btn"
          onClick={() => setEntryMode("CLICKED")}
          className={`h-7 px-2 rounded-lg font-bold truncate transition-colors ${
            entryMode === "CLICKED"
              ? "bg-[#152236] border border-[#38BDF8]/65 text-[#38BDF8]"
              : "text-muted hover:text-ink"
          }`}
        >
          🎯 Tıklanan: {fmtFixed(aiPack.clicked_entry_price, decimals)}
        </button>
        <button
          type="button"
          data-testid="quick-popover-market-price-btn"
          onClick={() => setEntryMode("MARKET")}
          className={`h-7 px-2 rounded-lg font-semibold truncate transition-colors ${
            entryMode === "MARKET"
              ? "bg-[#152236] border border-gold/65 text-gold"
              : "text-muted hover:text-ink"
          }`}
        >
          ⚡ Anlık: {fmtFixed(isFiniteNum(livePrice) && livePrice > 0 ? livePrice : aiPack.live_price, decimals)}
        </button>
      </div>

      {/* Editable AI SL & TP1 / TP2 Inputs + Live Dollar Risk/Reward */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[10.5px]">
          <span className="text-muted">
            AI Seviyeleri (Yön:{" "}
            <button
              type="button"
              onClick={() => switchSideLevels(previewSide === "BUY" ? "SELL" : "BUY")}
              className="underline font-bold text-ink hover:text-[#38BDF8]"
            >
              {previewSide} 🔄
            </button>
            )
          </span>
          <span className="font-mono text-emerald-300 font-bold">Net R:R 1:{fmtFixed(liveMetrics.rr, 2, "0.00")}</span>
        </div>

        <div className="grid grid-cols-3 gap-1.5 font-mono">
          <label className="space-y-0.5">
            <span className="text-[9.5px] text-short block font-sans">
              🛑 SL (-${fmtFixed(liveMetrics.riskUsd, 2, "0.00")})
            </span>
            <LocaleNumberInput
              data-testid="quick-popover-sl-input"
              value={slPrice}
              decimals={decimals}
              onValueChange={(v) => {
                setSlPrice(v);
                onLevelsDraftChange?.({ entry: activeEntry, sl: v, tp1: tp1Price, tp2: tp2Price });
              }}
              className="w-full h-7 px-1.5 rounded-lg bg-[#070A10] border border-short/50 text-[11px] text-short font-bold outline-none"
            />
          </label>

          <label className="space-y-0.5">
            <span className="text-[9.5px] text-long block font-sans">🎯 TP1</span>
            <LocaleNumberInput
              data-testid="quick-popover-tp1-input"
              value={tp1Price}
              decimals={decimals}
              onValueChange={(v) => {
                setTp1Price(v);
                onLevelsDraftChange?.({ entry: activeEntry, sl: slPrice, tp1: v, tp2: tp2Price });
              }}
              className="w-full h-7 px-1.5 rounded-lg bg-[#070A10] border border-long/45 text-[11px] text-long font-bold outline-none"
            />
          </label>

          <label className="space-y-0.5">
            <span className="text-[9.5px] text-emerald-300 block font-sans">
              🚀 TP2 (+${fmtFixed(liveMetrics.rewardUsd, 2, "0.00")})
            </span>
            <LocaleNumberInput
              data-testid="quick-popover-tp2-input"
              value={tp2Price}
              decimals={decimals}
              onValueChange={(v) => {
                setTp2Price(v);
                onLevelsDraftChange?.({ entry: activeEntry, sl: slPrice, tp1: tp1Price, tp2: v });
              }}
              className="w-full h-7 px-1.5 rounded-lg bg-[#070A10] border border-emerald-400/55 text-[11px] text-emerald-300 font-bold outline-none"
            />
          </label>
        </div>
      </div>

      {/* $ USD Default Sizing ($25 default, comma-safe) + Quick Chips + Leverage */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between gap-1">
          <span className="text-[10.5px] text-muted">
            {isLotMode ? `Miktar (${formatLotLabel(symbol, lotInput)})` : `İşlem Tutarı (≈ ${formatLotLabel(symbol, liveMetrics.eqLot)})`}
          </span>
          <div className="flex items-center gap-1">
            {[1, 3, 5, 10].map((lv) => (
              <button
                key={lv}
                type="button"
                onClick={() => setLeverage(lv)}
                className={`px-1.5 py-0.5 rounded font-mono text-[10px] border ${
                  leverage === lv
                    ? "bg-gold/20 border-gold/60 text-gold font-bold"
                    : "bg-[#070A10] border-[#1E2636] text-muted"
                }`}
              >
                {lv}x
              </button>
            ))}
            <SizeDisplayToggle compact />
          </div>
        </div>

        {isLotMode ? (
          <LocaleNumberInput
            value={lotInput}
            minVal={lotSpec.minLot}
            maxVal={100}
            decimals={2}
            onValueChange={setLotInput}
            className="w-full h-8 px-2.5 rounded-lg bg-[#070A10] border border-[#38BDF8]/50 font-mono text-xs font-bold text-[#38BDF8]"
          />
        ) : (
          <div className="flex items-center gap-1">
            <div className="relative flex-1">
              <span className="absolute left-2 top-1/2 -translate-y-1/2 font-mono text-gold font-bold">$</span>
              <LocaleNumberInput
                data-testid="quick-popover-usd-input"
                value={stakeUsd}
                minVal={1}
                maxVal={100000}
                decimals={2}
                fallbackOnBlur={25}
                onValueChange={setStakeUsd}
                className="w-full h-8 pl-5 pr-2 rounded-lg bg-[#070A10] border border-gold/55 font-mono text-xs font-bold text-gold outline-none"
              />
            </div>
            {[10, 25, 50, 100].map((chip) => (
              <button
                key={chip}
                type="button"
                onClick={() => setStakeUsd(chip)}
                className={`h-8 px-2 rounded-lg font-mono text-[10.5px] border ${
                  stakeUsd === chip
                    ? "bg-gold/20 border-gold text-gold font-bold"
                    : "bg-[#070A10] border-[#1E2636] text-ink hover:border-gold/45"
                }`}
              >
                ${chip}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Side-by-Side 1-Click Execution Buttons */}
      <div className="grid grid-cols-2 gap-2 pt-0.5">
        <button
          type="button"
          data-testid="quick-popover-buy-btn"
          disabled={ordering}
          onClick={() => void handleExecute("BUY")}
          className="h-11 rounded-xl bg-long/25 hover:bg-long/35 border border-long text-long flex flex-col items-center justify-center leading-tight disabled:opacity-50 relative"
        >
          {aiFavored === "BUY" && (
            <span className="absolute -top-2 left-2 px-1.5 py-0.2 rounded-full bg-emerald-500 text-[#04130D] text-[8.5px] font-bold inline-flex items-center gap-0.5">
              <Sparkles className="w-2.5 h-2.5" /> AI Önerisi
            </span>
          )}
          <span className="text-[11px] font-bold">🟢 HIZLI BUY</span>
          <span className="text-[10px] font-mono text-ink">@ {fmtFixed(activeEntry, decimals)}</span>
        </button>

        <button
          type="button"
          data-testid="quick-popover-sell-btn"
          disabled={ordering}
          onClick={() => void handleExecute("SELL")}
          className="h-11 rounded-xl bg-short/25 hover:bg-short/35 border border-short text-short flex flex-col items-center justify-center leading-tight disabled:opacity-50 relative"
        >
          {aiFavored === "SELL" && (
            <span className="absolute -top-2 right-2 px-1.5 py-0.2 rounded-full bg-amber-400 text-[#1A1002] text-[8.5px] font-bold inline-flex items-center gap-0.5">
              <Sparkles className="w-2.5 h-2.5" /> AI Önerisi
            </span>
          )}
          <span className="text-[11px] font-bold">🔴 HIZLI SELL</span>
          <span className="text-[10px] font-mono text-ink">@ {fmtFixed(activeEntry, decimals)}</span>
        </button>
      </div>

      {/* Clean 1-Tap Test Handoff when on `/ozel` without a connected Real Broker (`0` fake rows in `/ozel`!) */}
      {workspaceScope === "PERSONAL" && !liveBrokerConnected && (
        <button
          type="button"
          data-testid="quick-popover-test-handoff-btn"
          disabled={testSubmitting}
          onClick={() => void handleInstantTestHandoff()}
          className="w-full h-8 rounded-xl bg-[#111C2D] hover:bg-[#17263D] border border-[#38BDF8]/55 text-[#38BDF8] text-[10.5px] font-bold inline-flex items-center justify-center gap-1.5"
        >
          <FlaskConical className="w-3.5 h-3.5" />
          <span>
            🧪 Test Hesabında Hemen Aç (${fmtFixed(stakeUsd, 0, "25")} · {previewSide} @ {fmtFixed(activeEntry, decimals)})
          </span>
        </button>
      )}
    </div>
  );
}
