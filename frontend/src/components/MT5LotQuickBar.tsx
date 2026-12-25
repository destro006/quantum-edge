"use client";

import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, ShieldAlert, Target, X } from "lucide-react";
import { SizeDisplayToggle, useSizeDisplayMode } from "@/components/MT5LotPicker";
import {
  computeSafeLotForBalance,
  DEFAULT_TRADE_USD,
  evaluatePreTradeDangers,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
  lotToMarginUsd,
  normalizeLot,
  usdBudgetToLotsAndUnits,
  type Mt5MarginLeverage,
} from "@/lib/lots";
import { normalizeDecimalDraft, parseLocaleNumber } from "@/lib/num";
import { useBudgetPrefill } from "@/lib/memberPrefs";

export function MT5LotQuickBar({
  symbol,
  bid,
  ask,
  price,
  decimals = 2,
  lotSize,
  tradeAmountUsd,
  balanceUsd = 100,
  usedMarginUsd = 0,
  cryptoLeverage = 3,
  mt5MarginLeverage = 200,
  stopLoss,
  tp2Price,
  aiBias,
  aiConfidencePct,
  liveRsi,
  ordering = false,
  onLotChange,
  onTradeAmountUsdChange,
  onExecuteSide,
}: {
  symbol: string;
  bid?: number;
  ask?: number;
  price?: number;
  decimals?: number;
  lotSize: number;
  tradeAmountUsd?: number;
  balanceUsd?: number;
  usedMarginUsd?: number;
  cryptoLeverage?: number;
  mt5MarginLeverage?: Mt5MarginLeverage;
  stopLoss?: number;
  tp2Price?: number;
  aiBias?: string | null;
  aiConfidencePct?: number | null;
  liveRsi?: number | null;
  ordering?: boolean;
  onLotChange: (nextLot: number) => void;
  onTradeAmountUsdChange?: (nextUsd: number) => void;
  onExecuteSide: (side: "BUY" | "SELL", lotSize?: number, budgetUsd?: number) => void;
}) {
  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";
  const spec = getLotSpec(symbol);
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [hoveredSide, setHoveredSide] = useState<"BUY" | "SELL">("BUY");
  const [rawLotText, setRawLotText] = useState(String(lotSize));
  const [internalUsd, setInternalUsd] = useState<number>(DEFAULT_TRADE_USD);
  useBudgetPrefill(setInternalUsd); // pre-filled with the member's default budget
  const activeUsd = Math.max(1, tradeAmountUsd ?? internalUsd);
  const [rawUsdText, setRawUsdText] = useState(String(activeUsd));
  const [usdFocused, setUsdFocused] = useState(false);

  useEffect(() => {
    setRawLotText(String(lotSize));
  }, [lotSize, symbol]);

  useEffect(() => {
    if (!usdFocused) {
      setRawUsdText(String(activeUsd));
    }
  }, [activeUsd, symbol, usdFocused]);

  const setCleanUsd = (val: number) => {
    const clean = Math.max(1, Number(val.toFixed(2)));
    setInternalUsd(clean);
    onTradeAmountUsdChange?.(clean);
    setRawUsdText(String(clean));
  };

  const liveBid = bid ?? price ?? 0;
  const liveAsk = ask ?? price ?? 0;
  const refPx = hoveredSide === "BUY" ? liveAsk : liveBid;
  if (refPx <= 0) return null;

  const estSl =
    stopLoss && stopLoss > 0
      ? stopLoss
      : hoveredSide === "BUY"
        ? refPx * 0.9975
        : refPx * 1.0025;
  const estTp2 =
    tp2Price && tp2Price > 0
      ? tp2Price
      : hoveredSide === "BUY"
        ? refPx * 1.0055
        : refPx * 0.9945;

  const usdSizing = usdBudgetToLotsAndUnits(symbol, activeUsd, refPx, cryptoLeverage || 3);
  const effLotForWarn = isLotMode ? lotSize : usdSizing.lotSize;
  const marginUsd = isLotMode
    ? lotToMarginUsd(symbol, lotSize, refPx, cryptoLeverage, mt5MarginLeverage)
    : activeUsd;
  const warnings = evaluatePreTradeDangers({
    symbol,
    selectedSide: hoveredSide,
    lotSize: effLotForWarn,
    entryPrice: refPx,
    stopLoss: estSl,
    tp2Price: estTp2,
    balanceUsd,
    usedMarginUsd,
    cryptoLeverage,
    mt5MarginLeverage,
    aiBias,
    aiConfidencePct,
    liveRsi,
  });
  const topWarning = warnings[0] ?? null;

  const step = spec.step;
  const setCleanLot = (val: number) => {
    const clean = normalizeLot(symbol, val, true);
    onLotChange(clean);
    setRawLotText(String(clean));
  };

  const stepUsd = (dir: -1 | 1) => {
    const stepAmt = activeUsd < 10 ? 1 : activeUsd < 50 ? 5 : activeUsd < 200 ? 10 : 25;
    setCleanUsd(activeUsd + dir * stepAmt);
  };

  return (
    <div
      data-testid="mt5-chart-quick-bar"
      className="pointer-events-auto absolute top-2 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center gap-1 max-w-[95%]"
    >
      {/* One-Click Chart Strip: [ SELL bid | ⌄ $25 (or 0.01 Lot) ⌃ | BUY ask ] */}
      <div className="inline-flex items-center rounded-xl bg-[#0B0F17]/95 backdrop-blur-md border border-[#243044] shadow-xl p-0.5 font-mono text-[11px] tabular-nums">
        <button
          type="button"
          data-testid="mt5-quickbar-sell-btn"
          disabled={ordering}
          onMouseEnter={() => setHoveredSide("SELL")}
          onClick={() =>
            onExecuteSide("SELL", isLotMode ? lotSize : undefined, isLotMode ? undefined : activeUsd)
          }
          className="h-7 px-2 sm:px-2.5 rounded-lg bg-short/20 hover:bg-short/35 border border-short/50 text-short font-bold inline-flex items-center gap-1 transition-colors disabled:opacity-45"
        >
          <span>SELL</span>
          <span className="text-ink text-[10px]">{liveBid.toFixed(decimals)}</span>
        </button>

        <div className="inline-flex items-center px-1 gap-0.5">
          <button
            type="button"
            aria-label={isLotMode ? "Lot Azalt" : "Tutar Azalt"}
            onClick={() => (isLotMode ? setCleanLot(lotSize - step) : stepUsd(-1))}
            className="w-5 h-6 rounded hover:bg-[#172132] text-muted hover:text-ink inline-flex items-center justify-center"
          >
            <ChevronDown className="w-3 h-3" />
          </button>

          <button
            type="button"
            data-testid="mt5-quickbar-lot-trigger"
            onClick={() => setPopoverOpen((v) => !v)}
            className="h-6 px-1.5 rounded bg-[#131B28] hover:bg-[#1A2536] border border-gold/45 text-gold font-bold text-[11px] whitespace-nowrap"
            title={`Teminat: $${marginUsd.toFixed(2)} (Hızlı Tutar / Lot Seçici için tıkla)`}
          >
            {isLotMode ? formatLotLabel(symbol, lotSize) : formatUsdAmount(activeUsd)}
          </button>

          <button
            type="button"
            aria-label={isLotMode ? "Lot Artır" : "Tutar Artır"}
            onClick={() => (isLotMode ? setCleanLot(lotSize + step) : stepUsd(1))}
            className="w-5 h-6 rounded hover:bg-[#172132] text-muted hover:text-ink inline-flex items-center justify-center"
          >
            <ChevronUp className="w-3 h-3" />
          </button>
        </div>

        <button
          type="button"
          data-testid="mt5-quickbar-buy-btn"
          disabled={ordering}
          onMouseEnter={() => setHoveredSide("BUY")}
          onClick={() =>
            onExecuteSide("BUY", isLotMode ? lotSize : undefined, isLotMode ? undefined : activeUsd)
          }
          className="h-7 px-2 sm:px-2.5 rounded-lg bg-long/20 hover:bg-long/35 border border-long/50 text-long font-bold inline-flex items-center gap-1 transition-colors disabled:opacity-45"
        >
          <span>BUY</span>
          <span className="text-ink text-[10px]">{liveAsk.toFixed(decimals)}</span>
        </button>
      </div>

      {/* Compact Live Danger Pill directly beneath Quick Bar when lot/risk is dangerous */}
      {topWarning && topWarning.severity === "critical" && (
        <div className="px-2.5 py-1 rounded-lg bg-[#1A0D12]/95 border border-short/60 text-[10px] text-short flex items-center gap-1.5 shadow-lg">
          <ShieldAlert className="w-3 h-3 shrink-0" />
          <span className="truncate max-w-[210px] sm:max-w-[300px]">{topWarning.titleTr}</span>
          {isLotMode && topWarning.safeLotSuggestion !== undefined && (
            <button
              type="button"
              onClick={() => setCleanLot(topWarning.safeLotSuggestion!)}
              className="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/50 text-emerald-300 font-mono font-bold whitespace-nowrap"
            >
              🎯 {topWarning.safeLotSuggestion} Lot
            </button>
          )}
        </div>
      )}

      {/* Floating Quick-Size Popover ($ USD by Default, LOT Optional) */}
      {popoverOpen && (
        <div
          data-testid="mt5-quickbar-popover"
          className="w-[272px] rounded-xl bg-[#0B0F17] border border-[#26344B] shadow-2xl p-2.5 space-y-2 text-[11px]"
        >
          <div className="flex items-center justify-between border-b border-[#1E2636] pb-1.5 gap-1.5">
            <span className="font-semibold text-gold truncate">{symbol}</span>
            <div className="flex items-center gap-1">
              <SizeDisplayToggle compact />
              <button
                type="button"
                onClick={() => setPopoverOpen(false)}
                className="p-0.5 rounded hover:bg-[#151C28] text-muted hover:text-ink"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {!isLotMode ? (
            <>
              <div className="flex items-center gap-1.5">
                <div className="relative flex-1">
                  <span className="absolute left-2 top-1/2 -translate-y-1/2 text-[11px] font-mono font-bold text-emerald-400 pointer-events-none">
                    $
                  </span>
                  <input
                    type="text"
                    inputMode="decimal"
                    value={rawUsdText}
                    onFocus={() => setUsdFocused(true)}
                    onChange={(e) => {
                      const clean = normalizeDecimalDraft(e.target.value);
                      setRawUsdText(clean);
                      if (clean.endsWith(".")) return;
                      const v = parseLocaleNumber(clean);
                      if (Number.isFinite(v) && v >= 1) {
                        setInternalUsd(Number(v.toFixed(2)));
                        onTradeAmountUsdChange?.(Number(v.toFixed(2)));
                      }
                    }}
                    onBlur={() => {
                      setUsdFocused(false);
                      const v = parseLocaleNumber(rawUsdText);
                      setCleanUsd(Number.isFinite(v) && rawUsdText.trim() !== "" ? Math.max(1, v) : 1);
                    }}
                    className="w-full h-7 pl-5 pr-2 rounded-lg bg-[#06090E] border border-emerald-400/55 font-mono text-xs font-bold text-emerald-300 text-center outline-none"
                  />
                </div>
                <span className="font-mono text-[10px] text-muted whitespace-nowrap">
                  Hacim: <strong className="text-ink">${usdSizing.notionalUsd.toFixed(0)}</strong>
                </span>
              </div>

              <div className="grid grid-cols-5 gap-1">
                {[5, 10, 25, 50, 100].map((chip) => (
                  <button
                    key={chip}
                    type="button"
                    onClick={() => setCleanUsd(chip)}
                    className={`h-6.5 py-0.5 rounded border font-mono text-[10px] ${
                      Math.abs(activeUsd - chip) < 0.01
                        ? "bg-emerald-500/20 border-emerald-400 text-emerald-300 font-bold"
                        : "bg-[#111824] border-[#222D40] text-ink hover:border-emerald-400/50"
                    }`}
                  >
                    ${chip}
                  </button>
                ))}
              </div>
            </>
          ) : (
            <>
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  inputMode="decimal"
                  value={rawLotText}
                  onChange={(e) => {
                    const clean = normalizeDecimalDraft(e.target.value);
                    setRawLotText(clean);
                    if (clean.endsWith(".")) return;
                    const v = parseLocaleNumber(clean);
                    if (Number.isFinite(v) && v > 0) setCleanLot(v);
                  }}
                  onBlur={() => {
                    const v = parseLocaleNumber(rawLotText);
                    if (Number.isFinite(v) && v > 0) setCleanLot(v);
                    else setRawLotText(String(lotSize));
                  }}
                  className="flex-1 h-7 px-2 rounded-lg bg-[#06090E] border border-gold/50 font-mono text-xs font-bold text-gold text-center outline-none"
                />
                <span className="font-mono text-[10px] text-muted whitespace-nowrap">
                  Teminat: <strong className="text-ink">${marginUsd.toFixed(2)}</strong>
                </span>
              </div>

              <div className="grid grid-cols-5 gap-1">
                {spec.microPresets.map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => setCleanLot(p)}
                    className={`h-6.5 py-0.5 rounded border font-mono text-[10px] ${
                      Math.abs(lotSize - p) < 1e-6
                        ? "bg-gold/20 border-gold text-gold font-bold"
                        : "bg-[#111824] border-[#222D40] text-ink hover:border-gold/50"
                    }`}
                  >
                    {p}
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-5 gap-1">
                {[0.1, 0.2, 0.3, 0.5, 1.0].map((p) => {
                  const m = lotToMarginUsd(symbol, p, refPx, cryptoLeverage, mt5MarginLeverage);
                  const over = m > balanceUsd * 0.85;
                  return (
                    <button
                      key={p}
                      type="button"
                      onClick={() => setCleanLot(p)}
                      className={`h-6.5 py-0.5 rounded border font-mono text-[10px] ${
                        Math.abs(lotSize - p) < 1e-6
                          ? "bg-gold/20 border-gold text-gold font-bold"
                          : over
                            ? "bg-[#06090E] border-[#1A2230] text-muted/40"
                            : "bg-[#111824] border-[#222D40] text-ink hover:border-gold/50"
                      }`}
                    >
                      {p}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={() => {
                  const safe = computeSafeLotForBalance(
                    symbol,
                    refPx,
                    estSl,
                    balanceUsd,
                    cryptoLeverage,
                    mt5MarginLeverage
                  );
                  setCleanLot(safe);
                  setPopoverOpen(false);
                }}
                className="w-full h-7 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/50 text-emerald-300 font-semibold inline-flex items-center justify-center gap-1"
              >
                <Target className="w-3 h-3" />
                <span>🎯 %2 Güvenli Otomatik Lot</span>
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
