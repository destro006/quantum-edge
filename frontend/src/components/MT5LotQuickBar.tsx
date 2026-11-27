"use client";

import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, ShieldAlert, Target, X } from "lucide-react";
import {
  computeSafeLotForBalance,
  evaluatePreTradeDangers,
  formatLotLabel,
  getLotSpec,
  lotToMarginUsd,
  normalizeLot,
  type Mt5MarginLeverage,
} from "@/lib/lots";

export function MT5LotQuickBar({
  symbol,
  bid,
  ask,
  price,
  decimals = 2,
  lotSize,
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
  onExecuteSide,
}: {
  symbol: string;
  bid?: number;
  ask?: number;
  price?: number;
  decimals?: number;
  lotSize: number;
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
  onExecuteSide: (side: "BUY" | "SELL", lotSize: number) => void;
}) {
  const spec = getLotSpec(symbol);
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [hoveredSide, setHoveredSide] = useState<"BUY" | "SELL">("BUY");
  const [rawLotText, setRawLotText] = useState(String(lotSize));

  useEffect(() => {
    setRawLotText(String(lotSize));
  }, [lotSize, symbol]);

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

  const marginUsd = lotToMarginUsd(symbol, lotSize, refPx, cryptoLeverage, mt5MarginLeverage);
  const warnings = evaluatePreTradeDangers({
    symbol,
    selectedSide: hoveredSide,
    lotSize,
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

  return (
    <div
      data-testid="mt5-chart-quick-bar"
      className="pointer-events-auto absolute top-2 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center gap-1 max-w-[95%]"
    >
      {/* Classic MT5 One-Click Strip: [ SELL bid | ⌄ 0.01 Lot ⌃ | BUY ask ] */}
      <div className="inline-flex items-center rounded-xl bg-[#0B0F17]/95 backdrop-blur-md border border-[#243044] shadow-xl p-0.5 font-mono text-[11px] tabular-nums">
        <button
          type="button"
          data-testid="mt5-quickbar-sell-btn"
          disabled={ordering}
          onMouseEnter={() => setHoveredSide("SELL")}
          onClick={() => onExecuteSide("SELL", lotSize)}
          className="h-7 px-2 sm:px-2.5 rounded-lg bg-short/20 hover:bg-short/35 border border-short/50 text-short font-bold inline-flex items-center gap-1 transition-colors disabled:opacity-45"
        >
          <span>SELL</span>
          <span className="text-ink text-[10px]">{liveBid.toFixed(decimals)}</span>
        </button>

        <div className="inline-flex items-center px-1 gap-0.5">
          <button
            type="button"
            aria-label="Lot Azalt"
            onClick={() => setCleanLot(lotSize - step)}
            className="w-5 h-6 rounded hover:bg-[#172132] text-muted hover:text-ink inline-flex items-center justify-center"
          >
            <ChevronDown className="w-3 h-3" />
          </button>

          <button
            type="button"
            data-testid="mt5-quickbar-lot-trigger"
            onClick={() => setPopoverOpen((v) => !v)}
            className="h-6 px-1.5 rounded bg-[#131B28] hover:bg-[#1A2536] border border-gold/45 text-gold font-bold text-[11px] whitespace-nowrap"
            title={`Gerekli Teminat: $${marginUsd.toFixed(2)} (Hızlı Lot Seçici için tıkla)`}
          >
            {formatLotLabel(symbol, lotSize)}
          </button>

          <button
            type="button"
            aria-label="Lot Artır"
            onClick={() => setCleanLot(lotSize + step)}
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
          onClick={() => onExecuteSide("BUY", lotSize)}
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
          {topWarning.safeLotSuggestion !== undefined && (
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

      {/* Floating MT5 Quick-Lot Popover */}
      {popoverOpen && (
        <div
          data-testid="mt5-quickbar-popover"
          className="w-[264px] rounded-xl bg-[#0B0F17] border border-[#26344B] shadow-2xl p-2.5 space-y-2 text-[11px]"
        >
          <div className="flex items-center justify-between border-b border-[#1E2636] pb-1.5">
            <span className="font-semibold text-gold">{symbol} · MT5 Lot Seçici</span>
            <button
              type="button"
              onClick={() => setPopoverOpen(false)}
              className="p-0.5 rounded hover:bg-[#151C28] text-muted hover:text-ink"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="flex items-center gap-1.5">
            <input
              type="number"
              step={spec.microStep}
              min={spec.microMinLot}
              value={rawLotText}
              onChange={(e) => {
                setRawLotText(e.target.value);
                const v = Number(e.target.value);
                if (Number.isFinite(v) && v > 0) setCleanLot(v);
              }}
              className="flex-1 h-7 px-2 rounded-lg bg-[#06090E] border border-gold/50 font-mono text-xs font-bold text-gold text-center"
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
        </div>
      )}
    </div>
  );
}
