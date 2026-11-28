"use client";

import { useEffect, useState } from "react";
import { ChevronDown, DollarSign, Package, Target } from "lucide-react";
import {
  DEFAULT_TRADE_USD,
  formatLotLabel,
  getLotSpec,
  getSavedSizeDisplayMode,
  lotToMarginUsd,
  lotToNotionalUsd,
  normalizeLot,
  riskUsdToLot,
  setSavedSizeDisplayMode,
  usdBudgetToLotsAndUnits,
  usdPerPriceUnitPerLot,
  type Mt5MarginLeverage,
  type SizeDisplayMode,
} from "@/lib/lots";
import { normalizeDecimalDraft, parseLocaleNumber } from "@/lib/num";

export function useSizeDisplayMode(): [SizeDisplayMode, (m: SizeDisplayMode) => void] {
  const [mode, setMode] = useState<SizeDisplayMode>("USD");

  useEffect(() => {
    setMode(getSavedSizeDisplayMode());
    const handler = (ev: Event) => {
      const next = (ev as CustomEvent<SizeDisplayMode>).detail;
      if (next === "LOT" || next === "USD" || next === "AUTO") {
        setMode(next === "LOT" ? "LOT" : "USD");
      }
    };
    window.addEventListener("qe:size-display-mode", handler);
    return () => window.removeEventListener("qe:size-display-mode", handler);
  }, []);

  const update = (next: SizeDisplayMode) => {
    const clean: SizeDisplayMode = next === "LOT" ? "LOT" : "USD";
    setMode(clean);
    setSavedSizeDisplayMode(clean);
  };

  return [mode, update];
}

export function SizeDisplayToggle({ compact = false }: { compact?: boolean }) {
  const [mode, setMode] = useSizeDisplayMode();
  const isLot = mode === "LOT";

  return (
    <div
      data-testid="global-size-display-toggle"
      className="inline-flex items-center rounded-lg bg-[#080B0F] border border-[#1E2636] p-0.5 text-[10px] font-mono shrink-0"
    >
      <button
        type="button"
        data-testid="size-toggle-usd"
        title="Dolar ($ USD) ile işlem gir (Varsayılan)"
        onClick={() => setMode("USD")}
        className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap ${
          !isLot
            ? "bg-[#151C28] text-gold font-bold border border-gold/50"
            : "text-muted hover:text-ink border border-transparent"
        }`}
      >
        💵 USD
      </button>
      <button
        type="button"
        data-testid="size-toggle-lot"
        title={compact ? "Lot girişine geç" : "Opsiyonel MT5 Lot girişine geç"}
        onClick={() => setMode("LOT")}
        className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap ${
          isLot
            ? "bg-[#151C28] text-gold font-bold border border-gold/50"
            : "text-muted hover:text-ink border border-transparent"
        }`}
      >
        📦 LOT
      </button>
    </div>
  );
}

const QUICK_USD_CHIPS = [5, 10, 25, 50, 100] as const;

export function MT5LotPicker({
  symbol,
  lotSize,
  tradeAmountUsd,
  entryPrice,
  stopLoss,
  budgetUsd,
  riskPct,
  cryptoLeverage,
  mt5MarginLeverage = 200,
  compact = false,
  defaultGridOpen = false,
  onLotChange,
  onTradeAmountUsdChange,
  onBudgetChange,
  onBudgetCommit,
  onRiskPctChange,
  onCryptoLeverageChange,
  onMt5MarginLeverageChange,
}: {
  symbol: string;
  lotSize: number;
  tradeAmountUsd?: number;
  entryPrice: number;
  stopLoss: number;
  budgetUsd: number;
  riskPct: number;
  cryptoLeverage: number;
  mt5MarginLeverage?: Mt5MarginLeverage;
  compact?: boolean;
  defaultGridOpen?: boolean;
  onLotChange: (nextLot: number) => void;
  onTradeAmountUsdChange?: (nextUsd: number) => void;
  onBudgetChange?: (nextBudgetUsd: number) => void;
  onBudgetCommit?: (committedBudgetUsd: number) => void;
  onRiskPctChange?: (nextRiskPct: number) => void;
  onCryptoLeverageChange?: (nextLev: number) => void;
  onMt5MarginLeverageChange?: (nextMt5Lev: Mt5MarginLeverage) => void;
}) {
  const spec = getLotSpec(symbol);
  const [sizeMode, setSizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";

  const activeUsd = Math.max(
    1,
    Number.isFinite(tradeAmountUsd) && (tradeAmountUsd ?? 0) > 0
      ? (tradeAmountUsd as number)
      : Number.isFinite(budgetUsd) && budgetUsd > 0 && budgetUsd <= 50
        ? budgetUsd
        : DEFAULT_TRADE_USD
  );

  const [gridOpen, setGridOpen] = useState<boolean>(defaultGridOpen);
  const [rawLotText, setRawLotText] = useState<string>(String(lotSize));
  const [lotFocused, setLotFocused] = useState<boolean>(false);
  const [rawUsdText, setRawUsdText] = useState<string>(String(activeUsd));
  const [usdFocused, setUsdFocused] = useState<boolean>(false);

  useEffect(() => {
    const onSpecialistLot = (ev: Event) => {
      const detail = (ev as CustomEvent<{ symbol?: string; lotSize?: number }>).detail;
      if (!detail || typeof detail.lotSize !== "number" || detail.lotSize <= 0) return;
      if (!detail.symbol || detail.symbol.toUpperCase() === symbol.toUpperCase()) {
        const clean = normalizeLot(symbol, detail.lotSize, true);
        setRawLotText(String(clean));
        onLotChange(clean);
      }
    };
    window.addEventListener("qe:set-lot-size", onSpecialistLot);
    return () => window.removeEventListener("qe:set-lot-size", onSpecialistLot);
  }, [onLotChange, symbol]);

  useEffect(() => {
    if (!lotFocused) {
      setRawLotText(String(lotSize));
    }
  }, [lotSize, symbol, lotFocused]);

  useEffect(() => {
    if (!usdFocused) {
      const cleanU = Number.isFinite(activeUsd) && activeUsd >= 1 ? Number(activeUsd.toFixed(2)) : DEFAULT_TRADE_USD;
      setRawUsdText(String(cleanU));
    }
  }, [activeUsd, usdFocused]);

  const ep = Math.max(entryPrice, 1e-6);
  const slDist = Math.max(Math.abs(ep - stopLoss), ep * 0.001);
  const safeBal = Math.max(1, budgetUsd || 100);
  const marginUsd = lotToMarginUsd(symbol, lotSize, ep, cryptoLeverage, mt5MarginLeverage);
  const notionalUsd = lotToNotionalUsd(symbol, lotSize, ep);
  const usdInfo = usdBudgetToLotsAndUnits(symbol, activeUsd, ep, cryptoLeverage || 3);

  const applyLot = (candidate: number, syncRawText = true) => {
    const clean = normalizeLot(symbol, candidate, true);
    onLotChange(clean);
    if (syncRawText) {
      setRawLotText(String(clean));
    }
    if (onRiskPctChange && safeBal > 0 && ep > 0) {
      const unitVal = usdPerPriceUnitPerLot(symbol, ep);
      const impliedRiskUsd = slDist * unitVal * clean;
      const impliedPct = Math.max(0.1, Math.min(25, Number(((impliedRiskUsd / safeBal) * 100).toFixed(2))));
      onRiskPctChange(impliedPct);
    }
  };

  const applyAutoRiskLot = (pctOverride?: number, balOverride?: number) => {
    const effPct = pctOverride ?? riskPct;
    const effBal = Math.max(1, balOverride ?? safeBal);
    const targetRiskUsd = Math.max(0.02, (effBal * effPct) / 100);
    const autoLot = riskUsdToLot(
      symbol,
      targetRiskUsd,
      ep,
      stopLoss,
      effBal,
      cryptoLeverage,
      mt5MarginLeverage,
      true
    );
    onLotChange(autoLot);
    if (!lotFocused) {
      setRawLotText(String(autoLot));
    }
  };

  const emitUsdChange = (nextVal: number, commit = false) => {
    const clamped = Math.max(1, Math.min(1_000_000, Number((Number.isFinite(nextVal) ? nextVal : 1).toFixed(2))));
    if (commit) {
      setRawUsdText(String(clamped));
    }
    if (onTradeAmountUsdChange) {
      onTradeAmountUsdChange(clamped);
    } else {
      onBudgetChange?.(clamped);
      if (commit) {
        onBudgetCommit?.(clamped);
      }
    }
  };

  const stepBase = spec.step;
  const bigStep = Number((stepBase * 10).toFixed(4));
  const halfBigStep = Number((stepBase * 50).toFixed(4));

  return (
    <div
      data-testid="mt5-universal-lot-picker"
      className="rounded-xl bg-[#090D14] border border-[#1E2636] p-2 space-y-2 text-xs"
    >
      {/* Dual-Mode Segmented Switch: [ 💵 Dolar ile Gir ($ USD) | 📦 Lot ile Gir ] */}
      <div className="flex items-center justify-between gap-1.5">
        <div className="grid grid-cols-2 gap-1 bg-[#06090E] p-0.5 rounded-lg border border-[#1A2230] flex-1">
          <button
            type="button"
            data-testid="picker-mode-usd"
            onClick={() => setSizeMode("USD")}
            className={`h-7 px-2 rounded-md text-[11px] font-semibold inline-flex items-center justify-center gap-1 transition-colors ${
              !isLotMode
                ? "bg-[#151C28] border border-gold/55 text-gold"
                : "text-muted hover:text-ink"
            }`}
          >
            <DollarSign className="w-3 h-3 shrink-0" />
            <span>💵 Dolar ile Gir</span>
          </button>
          <button
            type="button"
            data-testid="lot-mode-tab-lot"
            onClick={() => setSizeMode("LOT")}
            className={`h-7 px-2 rounded-md text-[11px] font-semibold inline-flex items-center justify-center gap-1 transition-colors ${
              isLotMode
                ? "bg-[#151C28] border border-gold/55 text-gold"
                : "text-muted hover:text-ink"
            }`}
          >
            <Package className="w-3 h-3 shrink-0" />
            <span>📦 Lot ile Gir</span>
          </button>
        </div>

        {isLotMode && (
          <button
            type="button"
            data-testid="mt5-lot-grid-toggle"
            onClick={() => setGridOpen((v) => !v)}
            className="h-7 px-2 rounded-lg bg-[#111824] hover:bg-[#172132] border border-[#243044] text-[10px] font-mono text-gold inline-flex items-center gap-0.5 shrink-0"
            title="MT5 Hızlı Lot Seçici"
          >
            <span>Hızlı</span>
            <ChevronDown className={`w-3 h-3 transition-transform ${gridOpen ? "rotate-180" : ""}`} />
          </button>
        )}
      </div>

      {!isLotMode ? (
        /* DEFAULT MODE: Pure Dollar ($ USD) Entry ($1+ unlocked, $5 · $10 · $25 · $50 · $100 chips) */
        <div className="space-y-1.5 rounded-lg bg-[#06090E] border border-[#182130] p-2">
          <div className="flex items-center justify-between text-[10px] font-mono text-muted">
            <span className="font-sans font-medium text-ink">İşlem Tutarı ($ USD)</span>
            <span>
              Hacim: <strong className="text-ink">${usdInfo.notionalUsd.toFixed(2)}</strong> ({usdInfo.leverage}x) ·{" "}
              <span className="text-gold">
                ≈{" "}
                {usdInfo.lotSize >= 0.01
                  ? formatLotLabel(symbol, usdInfo.lotSize)
                  : `${Number(usdInfo.lotSize.toFixed(4))} Lot`}
              </span>
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => emitUsdChange(Math.max(1, activeUsd - (activeUsd <= 10 ? 1 : 5)), true)}
              className="h-8 px-2 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-xs text-short font-bold"
            >
              -${activeUsd <= 10 ? 1 : 5}
            </button>

            <div className="relative flex-1 min-w-0">
              <span className="absolute left-2.5 top-1/2 -translate-y-1/2 font-mono text-xs font-bold text-gold pointer-events-none">
                $
              </span>
              <input
                type="text"
                inputMode="decimal"
                data-testid="mt5-budget-input"
                aria-label="İşlem Tutarı ($ USD)"
                value={rawUsdText}
                onFocus={() => setUsdFocused(true)}
                onChange={(e) => {
                  const txt = normalizeDecimalDraft(e.target.value);
                  setRawUsdText(txt);
                  if (txt.endsWith(".")) return;
                  const parsed = parseLocaleNumber(txt);
                  if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                    emitUsdChange(parsed, false);
                  }
                }}
                onBlur={() => {
                  setUsdFocused(false);
                  const parsed = parseLocaleNumber(rawUsdText);
                  emitUsdChange(Number.isFinite(parsed) && rawUsdText.trim() !== "" ? parsed : 1, true);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    (e.currentTarget as HTMLInputElement).blur();
                  }
                }}
                className="w-full h-8 pl-6 pr-2 rounded-lg bg-[#0B1018] border border-gold/50 focus:border-gold text-center font-mono text-xs font-bold text-gold outline-none"
              />
            </div>

            <button
              type="button"
              onClick={() => emitUsdChange(activeUsd + (activeUsd < 10 ? 1 : 5), true)}
              className="h-8 px-2 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-xs text-long font-bold"
            >
              +${activeUsd < 10 ? 1 : 5}
            </button>
          </div>

          <div className="grid grid-cols-5 gap-1 pt-0.5">
            {QUICK_USD_CHIPS.map((chipVal) => {
              const isSelected = Math.abs(activeUsd - chipVal) < 0.01;
              return (
                <button
                  key={chipVal}
                  type="button"
                  data-testid={`micro-budget-chip-${chipVal}`}
                  onClick={() => emitUsdChange(chipVal, true)}
                  className={`h-6.5 py-0.5 rounded-md border font-mono text-[10px] transition-colors ${
                    isSelected
                      ? "bg-gold/20 border-gold text-gold font-bold"
                      : "bg-[#0F141C] border-[#222D40] text-ink hover:border-gold/50"
                  }`}
                >
                  ${chipVal}
                </button>
              );
            })}
          </div>
        </div>
      ) : (
        /* OPTIONAL MODE: MT5 Lot Stepper & Quick Preset Grid */
        <>
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[10px] font-mono text-muted">
              <span>Lot Miktarı ({spec.unitLabelTr})</span>
              <span>
                Teminat: <strong className="text-ink">${marginUsd.toFixed(2)}</strong> · Hacim: $
                {notionalUsd.toLocaleString("en-US", { maximumFractionDigits: notionalUsd < 10 ? 2 : 0 })}
              </span>
            </div>

            <div className="grid grid-cols-[auto_auto_1fr_auto_auto_auto] gap-1 items-center">
              <button
                type="button"
                onClick={() => applyLot(lotSize - bigStep, true)}
                className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-short font-semibold"
              >
                -{bigStep}
              </button>
              <button
                type="button"
                onClick={() => applyLot(lotSize - stepBase, true)}
                className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-short font-semibold"
              >
                -{stepBase}
              </button>
              <input
                type="text"
                inputMode="decimal"
                data-testid="mt5-lot-input"
                value={rawLotText}
                onFocus={() => {
                  setLotFocused(true);
                  setGridOpen(true);
                }}
                onChange={(e) => {
                  const txt = normalizeDecimalDraft(e.target.value);
                  setRawLotText(txt);
                  if (txt.endsWith(".")) return;
                  const parsed = parseLocaleNumber(txt);
                  if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                    applyLot(parsed, false);
                  }
                }}
                onBlur={() => {
                  setLotFocused(false);
                  const parsed = parseLocaleNumber(rawLotText);
                  if (rawLotText.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                    applyLot(parsed, true);
                  } else {
                    setRawLotText(String(lotSize));
                  }
                }}
                aria-label="MT5 Lot Miktarı"
                className="w-full h-8 px-2 rounded-lg bg-[#06090E] border border-gold/50 text-center font-mono text-xs font-bold text-gold outline-none focus:border-gold"
              />
              <button
                type="button"
                onClick={() => applyLot(lotSize + stepBase, true)}
                className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-long font-semibold"
              >
                +{stepBase}
              </button>
              <button
                type="button"
                onClick={() => applyLot(lotSize + bigStep, true)}
                className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-long font-semibold"
              >
                +{bigStep}
              </button>
              {!compact && (
                <button
                  type="button"
                  onClick={() => applyLot(lotSize + halfBigStep, true)}
                  className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-gold font-semibold"
                >
                  +{halfBigStep}
                </button>
              )}
            </div>
          </div>

          {gridOpen && (
            <div
              data-testid="mt5-quick-lot-grid"
              className="pt-1.5 border-t border-[#1A2230] space-y-1.5"
            >
              <div className="text-[10px] font-mono text-muted flex items-center justify-between">
                <span>Mikro Lot ($100 Bakiye Uyumlu)</span>
                <span className="text-gold">Bakiye: ${safeBal.toFixed(0)}</span>
              </div>
              <div className="grid grid-cols-5 gap-1">
                {spec.microPresets.map((preset) => {
                  const pMargin = lotToMarginUsd(symbol, preset, ep, cryptoLeverage, mt5MarginLeverage);
                  const overMargin = pMargin > safeBal * 0.85;
                  const selected = Math.abs(lotSize - preset) < 1e-6;
                  return (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => applyLot(preset)}
                      title={`Teminat: $${pMargin.toFixed(2)}`}
                      className={`h-7 rounded-md border font-mono text-[11px] transition-colors ${
                        selected
                          ? "bg-gold/20 border-gold text-gold font-bold"
                          : overMargin
                            ? "bg-[#06090E] border-short/30 text-muted/50"
                            : "bg-[#0F141C] border-[#222D40] text-ink hover:border-gold/50"
                      }`}
                    >
                      {preset}
                    </button>
                  );
                })}
              </div>

              <div className="text-[10px] font-mono text-muted">Standart MT5 Lot (0.10 – 1.00)</div>
              <div className="grid grid-cols-2 gap-1.5">
                {[spec.standardGridLeft, spec.standardGridRight].map((col, cIdx) => (
                  <div key={cIdx} className="grid grid-cols-5 gap-1">
                    {col.map((preset) => {
                      const pMargin = lotToMarginUsd(symbol, preset, ep, cryptoLeverage, mt5MarginLeverage);
                      const overMargin = pMargin > safeBal * 0.85;
                      const selected = Math.abs(lotSize - preset) < 1e-6;
                      return (
                        <button
                          key={preset}
                          type="button"
                          onClick={() => applyLot(preset)}
                          title={
                            overMargin
                              ? `Yüksek Teminat ($${pMargin.toFixed(0)} > $${safeBal.toFixed(0)} bakiye)`
                              : `Teminat: $${pMargin.toFixed(2)}`
                          }
                          className={`h-7 rounded-md border font-mono text-[10px] transition-colors ${
                            selected
                              ? "bg-gold/20 border-gold text-gold font-bold"
                              : overMargin
                                ? "bg-[#06090E] border-[#1A2230] text-muted/40"
                                : "bg-[#0F141C] border-[#222D40] text-ink hover:border-gold/50"
                          }`}
                        >
                          {preset}
                        </button>
                      );
                    })}
                  </div>
                ))}
              </div>

              <button
                type="button"
                data-testid="mt5-auto-risk-lot-btn"
                onClick={() => applyAutoRiskLot()}
                className="w-full h-7 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/50 text-emerald-300 text-[11px] font-semibold inline-flex items-center justify-center gap-1.5"
              >
                <Target className="w-3 h-3" />
                <span>🎯 %{riskPct} Riskime Göre Otomatik Lot Hesapla</span>
              </button>
            </div>
          )}
        </>
      )}

      {/* Leverage Selector: Crypto (1x..10x) vs MT5 Margin Ratio in LOT mode / Multiplier in USD mode */}
      <div data-ai-target="leverage-selector" className="flex items-center justify-between gap-2 pt-0.5">
        {spec.assetClass === "CRYPTO" || !isLotMode ? (
          <>
            <span className="text-[10px] text-muted whitespace-nowrap">Kaldıraç</span>
            <div className="grid grid-cols-5 gap-1 flex-1">
              {[1, 2, 3, 5, 10].map((lv) => (
                <button
                  key={lv}
                  type="button"
                  onClick={() => onCryptoLeverageChange?.(lv)}
                  className={`h-6.5 py-0.5 rounded-md border font-mono text-[10px] ${
                    cryptoLeverage === lv
                      ? "bg-[#151C26] border-gold text-gold font-bold"
                      : "bg-[#06090E] border-[#1E2636] text-muted hover:text-ink"
                  }`}
                >
                  {lv}x
                </button>
              ))}
            </div>
          </>
        ) : (
          <>
            <span className="text-[10px] text-muted whitespace-nowrap">MT5 Marjin</span>
            <div className="grid grid-cols-3 gap-1 flex-1">
              {([100, 200, 500] as Mt5MarginLeverage[]).map((mlv) => (
                <button
                  key={mlv}
                  type="button"
                  onClick={() => onMt5MarginLeverageChange?.(mlv)}
                  className={`h-6.5 py-0.5 rounded-md border font-mono text-[10px] ${
                    mt5MarginLeverage === mlv
                      ? "bg-[#151C26] border-gold text-gold font-bold"
                      : "bg-[#06090E] border-[#1E2636] text-muted hover:text-ink"
                  }`}
                >
                  1:{mlv}
                </button>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
