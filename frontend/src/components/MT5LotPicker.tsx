"use client";

import { useEffect, useState } from "react";
import { ChevronDown, Package, Target } from "lucide-react";
import {
  getLotSpec,
  getSavedSizeDisplayMode,
  lotToMarginUsd,
  lotToNotionalUsd,
  normalizeLot,
  riskUsdToLot,
  setSavedSizeDisplayMode,
  usdPerPriceUnitPerLot,
  type Mt5MarginLeverage,
  type SizeDisplayMode,
} from "@/lib/lots";

export function useSizeDisplayMode(): [SizeDisplayMode, (m: SizeDisplayMode) => void] {
  const [mode, setMode] = useState<SizeDisplayMode>("AUTO");

  useEffect(() => {
    setMode(getSavedSizeDisplayMode());
    const handler = (ev: Event) => {
      const next = (ev as CustomEvent<SizeDisplayMode>).detail;
      if (next === "AUTO" || next === "LOT" || next === "USD") {
        setMode(next);
      }
    };
    window.addEventListener("qe:size-display-mode", handler);
    return () => window.removeEventListener("qe:size-display-mode", handler);
  }, []);

  const update = (next: SizeDisplayMode) => {
    setMode(next);
    setSavedSizeDisplayMode(next);
  };

  return [mode, update];
}

export function SizeDisplayToggle({ compact = false }: { compact?: boolean }) {
  const [mode, setMode] = useSizeDisplayMode();
  const items: { id: SizeDisplayMode; label: string; title: string }[] = [
    { id: "AUTO", label: compact ? "⚡Oto" : "⚡ Oto", title: "Otomatik (MT5 Lot / Coin)" },
    { id: "LOT", label: "📦 LOT", title: "Her yerde MT5 Lot göster" },
    { id: "USD", label: "💵 USD", title: "Dolar büyüklüğü ($ Notional) göster" },
  ];

  return (
    <div
      data-testid="global-size-display-toggle"
      className="inline-flex items-center rounded-lg bg-[#080B0F] border border-[#1E2636] p-0.5 text-[10px] font-mono shrink-0"
    >
      {items.map((it) => {
        const active = mode === it.id;
        return (
          <button
            key={it.id}
            type="button"
            title={it.title}
            onClick={() => setMode(it.id)}
            className={`px-1.5 py-0.5 rounded transition-colors whitespace-nowrap ${
              active
                ? "bg-[#151C28] text-gold font-bold border border-gold/45"
                : "text-muted hover:text-ink border border-transparent"
            }`}
          >
            {it.label}
          </button>
        );
      })}
    </div>
  );
}

export function MT5LotPicker({
  symbol,
  lotSize,
  entryPrice,
  stopLoss,
  budgetUsd,
  riskPct,
  cryptoLeverage,
  mt5MarginLeverage = 200,
  compact = false,
  defaultGridOpen = false,
  onLotChange,
  onBudgetChange,
  onRiskPctChange,
  onCryptoLeverageChange,
  onMt5MarginLeverageChange,
}: {
  symbol: string;
  lotSize: number;
  entryPrice: number;
  stopLoss: number;
  budgetUsd: number;
  riskPct: number;
  cryptoLeverage: number;
  mt5MarginLeverage?: Mt5MarginLeverage;
  compact?: boolean;
  defaultGridOpen?: boolean;
  onLotChange: (nextLot: number) => void;
  onBudgetChange?: (nextBudgetUsd: number) => void;
  onRiskPctChange?: (nextRiskPct: number) => void;
  onCryptoLeverageChange?: (nextLev: number) => void;
  onMt5MarginLeverageChange?: (nextMt5Lev: Mt5MarginLeverage) => void;
}) {
  const spec = getLotSpec(symbol);
  const [inputMode, setInputMode] = useState<"lot" | "risk">("lot");
  const [gridOpen, setGridOpen] = useState<boolean>(defaultGridOpen);
  const [rawLotText, setRawLotText] = useState<string>(String(lotSize));

  useEffect(() => {
    setRawLotText(String(lotSize));
  }, [lotSize, symbol]);

  const ep = Math.max(entryPrice, 1e-6);
  const slDist = Math.max(Math.abs(ep - stopLoss), ep * 0.001);
  const safeBal = Math.max(10, budgetUsd || 100);
  const marginUsd = lotToMarginUsd(symbol, lotSize, ep, cryptoLeverage, mt5MarginLeverage);
  const notionalUsd = lotToNotionalUsd(symbol, lotSize, ep);

  const applyLot = (candidate: number) => {
    const clean = normalizeLot(symbol, candidate, true);
    onLotChange(clean);
    setRawLotText(String(clean));
    if (onRiskPctChange && safeBal > 0 && ep > 0) {
      const unitVal = usdPerPriceUnitPerLot(symbol, ep);
      const impliedRiskUsd = slDist * unitVal * clean;
      const impliedPct = Math.max(0.1, Math.min(25, Number(((impliedRiskUsd / safeBal) * 100).toFixed(2))));
      onRiskPctChange(impliedPct);
    }
  };

  const applyAutoRiskLot = (pctOverride?: number, balOverride?: number) => {
    const effPct = pctOverride ?? riskPct;
    const effBal = Math.max(10, balOverride ?? safeBal);
    const targetRiskUsd = Math.max(0.1, (effBal * effPct) / 100);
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
    setRawLotText(String(autoLot));
  };

  const stepBase = spec.step;
  const bigStep = Number((stepBase * 10).toFixed(4));
  const halfBigStep = Number((stepBase * 50).toFixed(4));

  return (
    <div
      data-testid="mt5-universal-lot-picker"
      className="rounded-xl bg-[#090D14] border border-[#1E2636] p-2 space-y-2 text-xs"
    >
      {/* Mode Switcher: [ 📦 Lot Girişi | 💵 Bütçe & % Risk ] */}
      <div className="flex items-center justify-between gap-1.5">
        <div className="grid grid-cols-2 gap-1 bg-[#06090E] p-0.5 rounded-lg border border-[#1A2230] flex-1">
          <button
            type="button"
            data-testid="lot-mode-tab-lot"
            onClick={() => setInputMode("lot")}
            className={`h-7 px-2 rounded-md text-[11px] font-semibold inline-flex items-center justify-center gap-1 transition-colors ${
              inputMode === "lot"
                ? "bg-[#151C28] border border-gold/55 text-gold"
                : "text-muted hover:text-ink"
            }`}
          >
            <Package className="w-3 h-3 shrink-0" />
            <span>Lot Girişi</span>
          </button>
          <button
            type="button"
            data-testid="lot-mode-tab-risk"
            onClick={() => setInputMode("risk")}
            className={`h-7 px-2 rounded-md text-[11px] font-semibold inline-flex items-center justify-center gap-1 transition-colors ${
              inputMode === "risk"
                ? "bg-[#151C28] border border-gold/55 text-gold"
                : "text-muted hover:text-ink"
            }`}
          >
            <span>💵 Bütçe &amp; % Risk</span>
          </button>
        </div>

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
      </div>

      {/* Primary MT5 Stepper & Direct Lot Input (always accessible) */}
      {inputMode === "lot" ? (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[10px] font-mono text-muted">
            <span>{spec.unitLabelTr}</span>
            <span>
              Teminat: <strong className="text-ink">${marginUsd.toFixed(2)}</strong> · Hacim: $
              {notionalUsd.toLocaleString("en-US", { maximumFractionDigits: 0 })}
            </span>
          </div>

          <div className="grid grid-cols-[auto_auto_1fr_auto_auto_auto] gap-1 items-center">
            <button
              type="button"
              onClick={() => applyLot(lotSize - bigStep)}
              className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-short font-semibold"
            >
              -{bigStep}
            </button>
            <button
              type="button"
              onClick={() => applyLot(lotSize - stepBase)}
              className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-short font-semibold"
            >
              -{stepBase}
            </button>
            <input
              type="number"
              data-testid="mt5-lot-input"
              step={spec.microStep}
              min={spec.microMinLot}
              max={spec.maxLot}
              value={rawLotText}
              onFocus={() => setGridOpen(true)}
              onChange={(e) => {
                setRawLotText(e.target.value);
                const parsed = Number(e.target.value);
                if (Number.isFinite(parsed) && parsed > 0) {
                  applyLot(parsed);
                }
              }}
              onBlur={() => setRawLotText(String(lotSize))}
              aria-label="MT5 Lot Miktarı"
              className="w-full h-8 px-2 rounded-lg bg-[#06090E] border border-gold/50 text-center font-mono text-xs font-bold text-gold outline-none focus:border-gold"
            />
            <button
              type="button"
              onClick={() => applyLot(lotSize + stepBase)}
              className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-long font-semibold"
            >
              +{stepBase}
            </button>
            <button
              type="button"
              onClick={() => applyLot(lotSize + bigStep)}
              className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-long font-semibold"
            >
              +{bigStep}
            </button>
            {!compact && (
              <button
                type="button"
                onClick={() => applyLot(lotSize + halfBigStep)}
                className="h-8 px-1.5 rounded-lg bg-[#111824] hover:bg-[#182233] border border-[#243044] font-mono text-[10px] text-gold font-semibold"
              >
                +{halfBigStep}
              </button>
            )}
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-2">
          <label className="space-y-0.5">
            <span className="text-[10px] text-muted block">Simülasyon / Emir Bütçesi ($)</span>
            <input
              type="number"
              data-testid="mt5-budget-input"
              min={10}
              step={10}
              value={budgetUsd}
              onChange={(e) => {
                const nextBal = Math.max(10, Number(e.target.value) || 100);
                onBudgetChange?.(nextBal);
                applyAutoRiskLot(riskPct, nextBal);
              }}
              className="w-full h-8 px-2 rounded-lg bg-[#06090E] border border-[#1E2636] font-mono text-xs text-ink"
            />
          </label>
          <label className="space-y-0.5">
            <span className="text-[10px] text-muted block">Risk % (Oto: {lotSize} Lot)</span>
            <input
              type="number"
              data-testid="mt5-risk-pct-input"
              min={0.1}
              max={15}
              step={0.25}
              value={riskPct}
              onChange={(e) => {
                const nextPct = Math.max(0.1, Math.min(15, Number(e.target.value) || 1.0));
                onRiskPctChange?.(nextPct);
                applyAutoRiskLot(nextPct, safeBal);
              }}
              className="w-full h-8 px-2 rounded-lg bg-[#06090E] border border-[#1E2636] font-mono text-xs text-ink"
            />
          </label>
        </div>
      )}

      {/* Expandable MT5 Quick-Lot Grid ($100 Micro Row + Classic 2-Column 0.1..1.0 Grid) */}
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

      {/* Asset-Class Leverage Selector: MT5 Margin Ratio (1:100 / 1:200 / 1:500) vs Crypto (1x..10x) */}
      <div data-ai-target="leverage-selector" className="flex items-center justify-between gap-2 pt-0.5">
        {spec.assetClass === "CRYPTO" ? (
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
