/**
 * Canonical MetaTrader 5 (MT5) & Exchange Lot / Margin / Live Risk Shield Math.
 * Mirrors `backend/app/market/lots.py` 1:1 for zero-latency tick-by-tick UI updates.
 */

export type SizeDisplayMode = "AUTO" | "LOT" | "USD";
export type Mt5MarginLeverage = 100 | 200 | 500;

export interface LotSpec {
  symbol: string;
  assetClass: "CRYPTO" | "COMMODITIES" | "FOREX" | "INDICES";
  contractSize: number;
  minLot: number;
  step: number;
  microMinLot: number;
  microStep: number;
  maxLot: number;
  lotDecimals: number;
  unitLabelTr: string;
  defaultMarginLeverage: number;
  microPresets: number[];
  standardGridLeft: number[];
  standardGridRight: number[];
}

const SIZE_MODE_KEY = "qe_size_display_mode";
export const USD_DEFAULT_MIGRATION_KEY = "qe_default_usd_mode_v2";
export const DEFAULT_TRADE_USD = 25;

export function getSavedSizeDisplayMode(): SizeDisplayMode {
  if (typeof window === "undefined") return "USD";
  try {
    // One-time migration: reset stale cached "AUTO" or "LOT" to "USD" so Dollar is primary everywhere
    const migrated = window.localStorage.getItem(USD_DEFAULT_MIGRATION_KEY);
    if (migrated !== "1") {
      window.localStorage.setItem(SIZE_MODE_KEY, "USD");
      window.localStorage.setItem(USD_DEFAULT_MIGRATION_KEY, "1");
      return "USD";
    }
    const raw = window.localStorage.getItem(SIZE_MODE_KEY);
    if (raw === "LOT") return "LOT";
    return "USD";
  } catch {
    // ignore storage errors
  }
  return "USD";
}

export function setSavedSizeDisplayMode(mode: SizeDisplayMode): void {
  if (typeof window === "undefined") return;
  const normalized: SizeDisplayMode = mode === "LOT" ? "LOT" : "USD";
  try {
    window.localStorage.setItem(USD_DEFAULT_MIGRATION_KEY, "1");
    window.localStorage.setItem(SIZE_MODE_KEY, normalized);
    window.dispatchEvent(new CustomEvent("qe:size-display-mode", { detail: normalized }));
  } catch {
    // ignore storage errors
  }
}

export function formatUsdAmount(usd: number | undefined | null): string {
  const val = Number(usd ?? DEFAULT_TRADE_USD);
  const clean = Number.isFinite(val) && val >= 1 ? val : DEFAULT_TRADE_USD;
  return Number.isInteger(clean) ? `$${clean}` : `$${clean.toFixed(2)}`;
}

export function getLotSpec(rawSymbol: string): LotSpec {
  const sym = String(rawSymbol || "XAUUSD").toUpperCase().trim();

  if (sym === "XAUUSD") {
    return {
      symbol: "XAUUSD",
      assetClass: "COMMODITIES",
      contractSize: 100,
      minLot: 0.01,
      step: 0.01,
      microMinLot: 0.001,
      microStep: 0.001,
      maxLot: 50,
      lotDecimals: 2,
      unitLabelTr: "100 oz / Lot",
      defaultMarginLeverage: 200,
      microPresets: [0.001, 0.005, 0.01, 0.02, 0.05],
      standardGridLeft: [0.1, 0.2, 0.3, 0.4, 0.5],
      standardGridRight: [0.6, 0.7, 0.8, 0.9, 1.0],
    };
  }

  if (sym === "XAGUSD") {
    return {
      symbol: "XAGUSD",
      assetClass: "COMMODITIES",
      contractSize: 5000,
      minLot: 0.01,
      step: 0.01,
      microMinLot: 0.001,
      microStep: 0.001,
      maxLot: 50,
      lotDecimals: 3,
      unitLabelTr: "5,000 oz / Lot",
      defaultMarginLeverage: 200,
      microPresets: [0.001, 0.002, 0.005, 0.01, 0.02],
      standardGridLeft: [0.05, 0.1, 0.2, 0.3, 0.5],
      standardGridRight: [0.6, 0.7, 0.8, 0.9, 1.0],
    };
  }

  if (
    sym === "XPTUSD" ||
    sym === "XPDUSD" ||
    sym === "WTI" ||
    sym === "BRENT" ||
    sym === "NATGAS" ||
    sym === "COPPER" ||
    sym === "CORN" ||
    sym === "WHEAT"
  ) {
    return {
      symbol: sym,
      assetClass: "COMMODITIES",
      contractSize: 100,
      minLot: 0.01,
      step: 0.01,
      microMinLot: 0.001,
      microStep: 0.001,
      maxLot: 50,
      lotDecimals: 2,
      unitLabelTr: "Emtia CFD / Lot",
      defaultMarginLeverage: 200,
      microPresets: [0.005, 0.01, 0.02, 0.05, 0.1],
      standardGridLeft: [0.1, 0.2, 0.3, 0.4, 0.5],
      standardGridRight: [0.6, 0.7, 0.8, 0.9, 1.0],
    };
  }

  if (
    sym === "NAS100" ||
    sym === "SPX500" ||
    sym === "US30" ||
    sym === "DE40" ||
    sym === "UK100" ||
    sym === "JP225" ||
    sym === "NVDA" ||
    sym === "AAPL" ||
    sym === "TSLA" ||
    sym === "MSFT"
  ) {
    return {
      symbol: sym,
      assetClass: "INDICES",
      contractSize: 1,
      minLot: 0.01,
      step: 0.01,
      microMinLot: 0.001,
      microStep: 0.001,
      maxLot: 100,
      lotDecimals: 2,
      unitLabelTr: "1 Kontrat / Lot",
      defaultMarginLeverage: 200,
      microPresets: [0.005, 0.01, 0.02, 0.03, 0.05],
      standardGridLeft: [0.1, 0.2, 0.3, 0.4, 0.5],
      standardGridRight: [0.6, 0.7, 0.8, 0.9, 1.0],
    };
  }

  if (sym.includes("/") || sym.endsWith("USDT")) {
    const base = sym.split("/")[0].replace("USDT", "");
    if (base === "BTC") {
      return {
        symbol: sym,
        assetClass: "CRYPTO",
        contractSize: 1,
        minLot: 0.001,
        step: 0.001,
        microMinLot: 0.00001,
        microStep: 0.00001,
        maxLot: 50,
        lotDecimals: 4,
        unitLabelTr: "1 BTC / Lot",
        defaultMarginLeverage: 3,
        microPresets: [0.0001, 0.0005, 0.001, 0.002, 0.005],
        standardGridLeft: [0.01, 0.02, 0.03, 0.04, 0.05],
        standardGridRight: [0.1, 0.2, 0.3, 0.5, 1.0],
      };
    }
    if (base === "ETH" || base === "BNB") {
      return {
        symbol: sym,
        assetClass: "CRYPTO",
        contractSize: 1,
        minLot: 0.01,
        step: 0.01,
        microMinLot: 0.0001,
        microStep: 0.0001,
        maxLot: 500,
        lotDecimals: 3,
        unitLabelTr: `1 ${base} / Lot`,
        defaultMarginLeverage: 3,
        microPresets: [0.001, 0.005, 0.01, 0.02, 0.05],
        standardGridLeft: [0.1, 0.2, 0.3, 0.4, 0.5],
        standardGridRight: [0.6, 0.7, 0.8, 0.9, 1.0],
      };
    }
    if (base === "SOL") {
      return {
        symbol: sym,
        assetClass: "CRYPTO",
        contractSize: 1,
        minLot: 0.01,
        step: 0.01,
        microMinLot: 0.001,
        microStep: 0.001,
        maxLot: 5000,
        lotDecimals: 2,
        unitLabelTr: "1 SOL / Lot",
        defaultMarginLeverage: 3,
        microPresets: [0.01, 0.05, 0.1, 0.2, 0.5],
        standardGridLeft: [1, 2, 3, 4, 5],
        standardGridRight: [6, 7, 8, 9, 10],
      };
    }
    return {
      symbol: sym,
      assetClass: "CRYPTO",
      contractSize: 1,
      minLot: 1,
      step: 1,
      microMinLot: 0.1,
      microStep: 0.1,
      maxLot: 500000,
      lotDecimals: 0,
      unitLabelTr: `1 ${base} / Lot`,
      defaultMarginLeverage: 3,
      microPresets: [1, 5, 10, 25, 50],
      standardGridLeft: [100, 200, 300, 400, 500],
      standardGridRight: [600, 700, 800, 900, 1000],
    };
  }

  const baseCcy = sym.slice(0, 3) || "FX";
  return {
    symbol: sym,
    assetClass: "FOREX",
    contractSize: 100000,
    minLot: 0.01,
    step: 0.01,
    microMinLot: 0.001,
    microStep: 0.001,
    maxLot: 100,
    lotDecimals: 2,
    unitLabelTr: `100,000 ${baseCcy} / Lot`,
    defaultMarginLeverage: 200,
    microPresets: [0.001, 0.005, 0.01, 0.02, 0.05],
    standardGridLeft: [0.1, 0.2, 0.3, 0.4, 0.5],
    standardGridRight: [0.6, 0.7, 0.8, 0.9, 1.0],
  };
}

export function normalizeLot(rawSymbol: string, rawLot: number, allowMicroSim = true): number {
  const spec = getLotSpec(rawSymbol);
  const minL = allowMicroSim ? spec.microMinLot : spec.minLot;
  const st = allowMicroSim ? spec.microStep : spec.step;
  if (!Number.isFinite(rawLot) || rawLot <= 0) return minL;
  const clamped = Math.max(minL, Math.min(spec.maxLot, rawLot));
  const steps = Math.round(clamped / st);
  const snapped = Math.max(minL, steps * st);
  const dec = Math.max(
    spec.lotDecimals,
    st < 0.0001 ? 5 : st < 0.001 ? 4 : st < 0.01 ? 3 : st < 0.1 ? 2 : st < 1 ? 1 : 0
  );
  return Number(snapped.toFixed(dec));
}

export function usdPerPriceUnitPerLot(
  rawSymbol: string,
  price: number,
  usdjpyRate = 152.5,
  usdcadRate = 1.38
): number {
  const spec = getLotSpec(rawSymbol);
  const sym = spec.symbol;
  const px = Math.max(price, 1e-9);
  if (spec.assetClass !== "FOREX") return spec.contractSize;
  if (sym.endsWith("USD")) return spec.contractSize;
  if (sym === "USDJPY") return spec.contractSize / Math.max(px, 50);
  if (sym.endsWith("JPY")) return spec.contractSize / Math.max(usdjpyRate, 50);
  if (sym === "USDCAD") return spec.contractSize / Math.max(px, 0.5);
  if (sym.endsWith("CAD")) return spec.contractSize / Math.max(usdcadRate, 0.5);
  if (sym.startsWith("USD")) return spec.contractSize / Math.max(px, 0.1);
  return spec.contractSize;
}

export function lotToNotionalUsd(
  rawSymbol: string,
  lotSize: number,
  price: number,
  usdjpyRate = 152.5,
  usdcadRate = 1.38
): number {
  const spec = getLotSpec(rawSymbol);
  const sym = spec.symbol;
  const lots = Math.max(0, lotSize);
  const px = Math.max(price, 1e-9);
  if (lots <= 0) return 0;

  if (spec.assetClass !== "FOREX") {
    return Number((lots * spec.contractSize * px).toFixed(2));
  }
  if (sym.startsWith("USD")) {
    return Number((lots * spec.contractSize).toFixed(2));
  }
  if (sym.endsWith("USD")) {
    return Number((lots * spec.contractSize * px).toFixed(2));
  }
  if (sym.endsWith("JPY")) {
    return Number(((lots * spec.contractSize * px) / Math.max(usdjpyRate, 50)).toFixed(2));
  }
  if (sym.endsWith("CAD")) {
    return Number(((lots * spec.contractSize * px) / Math.max(usdcadRate, 0.5)).toFixed(2));
  }
  return Number((lots * spec.contractSize * px).toFixed(2));
}

export function resolveEffectiveMarginLeverage(
  rawSymbol: string,
  cryptoLeverage: number,
  mt5MarginLeverage: number = 200
): number {
  const spec = getLotSpec(rawSymbol);
  if (spec.assetClass === "CRYPTO") {
    return Math.max(1, Math.min(20, cryptoLeverage || spec.defaultMarginLeverage));
  }
  if (mt5MarginLeverage >= 25) return Math.min(500, mt5MarginLeverage);
  if (cryptoLeverage >= 25) return Math.min(500, cryptoLeverage);
  return spec.defaultMarginLeverage;
}

export function lotToMarginUsd(
  rawSymbol: string,
  lotSize: number,
  price: number,
  cryptoLeverage = 3,
  mt5MarginLeverage = 200,
  usdjpyRate = 152.5
): number {
  const notional = lotToNotionalUsd(rawSymbol, lotSize, price, usdjpyRate);
  if (notional <= 0) return 0;
  const effLev = resolveEffectiveMarginLeverage(rawSymbol, cryptoLeverage, mt5MarginLeverage);
  return Number(Math.max(0.05, notional / Math.max(effLev, 1)).toFixed(2));
}

export function riskUsdToLot(
  rawSymbol: string,
  riskUsd: number,
  entryPrice: number,
  stopLoss: number,
  equityUsd?: number,
  cryptoLeverage = 3,
  mt5MarginLeverage = 200,
  allowMicroSim = true
): number {
  const spec = getLotSpec(rawSymbol);
  const minL = allowMicroSim ? spec.microMinLot : spec.minLot;
  const ep = Math.max(entryPrice, 1e-9);
  const slDist = Math.abs(ep - stopLoss);
  if (slDist <= 0 || riskUsd <= 0) return minL;

  const unitVal = Math.max(usdPerPriceUnitPerLot(spec.symbol, ep), 1e-9);
  let rawLot = riskUsd / Math.max(slDist * unitVal, 1e-9);

  if (equityUsd !== undefined && equityUsd > 0) {
    const oneLotMargin = lotToMarginUsd(spec.symbol, 1, ep, cryptoLeverage, mt5MarginLeverage);
    if (oneLotMargin > 0) {
      const maxAffordable = (equityUsd * 0.8) / oneLotMargin;
      rawLot = Math.min(rawLot, Math.max(minL, maxAffordable));
    }
  }
  return normalizeLot(spec.symbol, rawLot, allowMicroSim);
}

export function computeSafeLotForBalance(
  rawSymbol: string,
  entryPrice: number,
  stopLoss: number,
  balanceUsd: number,
  cryptoLeverage = 3,
  mt5MarginLeverage = 200
): number {
  const spec = getLotSpec(rawSymbol);
  const safeBal = Math.max(1, balanceUsd || 100);
  const ep = Math.max(entryPrice, 1e-9);
  const slDist = Math.max(Math.abs(ep - stopLoss), ep * 0.0012);
  const unitVal = Math.max(usdPerPriceUnitPerLot(spec.symbol, ep), 1e-9);
  // Target <= 2.0% balance risk AND <= 45% margin utilization
  const byRisk = (safeBal * 0.02) / Math.max(slDist * unitVal, 1e-9);
  const oneLotMargin = lotToMarginUsd(spec.symbol, 1, ep, cryptoLeverage, mt5MarginLeverage);
  const byMargin = oneLotMargin > 0 ? (safeBal * 0.45) / oneLotMargin : byRisk;
  return normalizeLot(spec.symbol, Math.min(byRisk, byMargin), true);
}

export interface LiveLotOrderTelemetry {
  lotSize: number;
  notionalUsd: number;
  marginUsedUsd: number;
  riskUsd: number;
  expectedProfitUsd: number;
  expectedTp1ProfitUsd: number;
  rr: number;
  netRoePct: number;
  estLiqPrice: number;
  effectiveMarginLeverage: number;
  estRoundtripFeeUsd: number;
  feeToTp1Pct: number;
}

export function usdBudgetToLotsAndUnits(
  rawSymbol: string,
  budgetUsd: number,
  entryPrice: number,
  leverage = 3
): {
  lotSize: number;
  notionalUsd: number;
  marginUsd: number;
  baseUnits: number;
  leverage: number;
} {
  const spec = getLotSpec(rawSymbol);
  const cleanBudget = Math.max(1, Number.isFinite(budgetUsd) && budgetUsd > 0 ? budgetUsd : DEFAULT_TRADE_USD);
  const effLev = Math.max(1, Math.min(500, Number.isFinite(leverage) && leverage >= 1 ? leverage : 3));
  const px = Math.max(entryPrice, 1e-9);
  const notionalUsd = Number((cleanBudget * effLev).toFixed(2));
  const oneLotNotional = Math.max(lotToNotionalUsd(spec.symbol, 1, px), 1e-9);
  const lotSize = Number(Math.max(1e-6, notionalUsd / oneLotNotional).toFixed(6));
  const baseUnits = Number((notionalUsd / px).toFixed(6));
  return {
    lotSize,
    notionalUsd,
    marginUsd: Number(cleanBudget.toFixed(2)),
    baseUnits,
    leverage: effLev,
  };
}

export function computeLiveLotOrderMetrics(params: {
  symbol: string;
  direction: "BUY" | "SELL";
  lotSize: number;
  entryPrice: number;
  stopLoss: number;
  tp1Price?: number;
  tp2Price: number;
  balanceUsd: number;
  cryptoLeverage?: number;
  mt5MarginLeverage?: number;
  decimals?: number;
  allowSubMicroLot?: boolean;
  directMarginUsd?: number;
}): LiveLotOrderTelemetry {
  const spec = getLotSpec(params.symbol);
  const dec = params.decimals ?? 2;
  const ep = Math.max(params.entryPrice, 1e-9);
  const lots = params.allowSubMicroLot
    ? Math.max(1e-6, params.lotSize || spec.minLot)
    : Math.max(spec.microMinLot, params.lotSize || spec.minLot);
  const slDist = Math.abs(ep - params.stopLoss);
  const tp2Dist = Math.abs(params.tp2Price - ep);
  const tp1Dist = params.tp1Price ? Math.abs(params.tp1Price - ep) : tp2Dist * 0.6;
  const unitVal = usdPerPriceUnitPerLot(spec.symbol, ep);

  const notionalUsd = lotToNotionalUsd(spec.symbol, lots, ep);
  const effLev =
    params.directMarginUsd && params.directMarginUsd > 0
      ? Math.max(1, Number((notionalUsd / params.directMarginUsd).toFixed(1)))
      : resolveEffectiveMarginLeverage(
          spec.symbol,
          params.cryptoLeverage ?? 3,
          params.mt5MarginLeverage ?? 200
        );
  const marginUsedUsd =
    params.directMarginUsd && params.directMarginUsd > 0
      ? Number(params.directMarginUsd.toFixed(2))
      : lotToMarginUsd(
          spec.symbol,
          lots,
          ep,
          params.cryptoLeverage ?? 3,
          params.mt5MarginLeverage ?? 200
        );

  const estFeeUsd =
    spec.assetClass === "CRYPTO" || params.allowSubMicroLot
      ? Math.max(0.01, notionalUsd * 0.0008)
      : Math.max(0.01, lots * 3.5);

  const grossRiskUsd = slDist * unitVal * lots;
  const riskUsd = Number((grossRiskUsd + estFeeUsd * 0.5).toFixed(2));
  const grossTp2Usd = tp2Dist * unitVal * lots;
  const grossTp1Usd = tp1Dist * unitVal * lots;
  const expectedProfitUsd = Number((grossTp2Usd - estFeeUsd).toFixed(2));
  const expectedTp1ProfitUsd = Number((grossTp1Usd - estFeeUsd).toFixed(2));
  const rr = slDist > 0 ? Number((tp2Dist / slDist).toFixed(2)) : 0;
  const netRoePct = Number(((expectedProfitUsd / Math.max(marginUsedUsd, 0.05)) * 100).toFixed(1));
  const feeToTp1Pct = grossTp1Usd > 0 ? Number(Math.min(99.9, (estFeeUsd / grossTp1Usd) * 100).toFixed(1)) : 0;

  // Liquidation / Stop-out price
  const safeBal = Math.max(1, params.balanceUsd || 100);
  const isoLossCap = Math.max(0.05, marginUsedUsd * 0.85);
  const acctLossCap = Math.max(0.05, safeBal - marginUsedUsd * 0.5);
  const maxLossBeforeStopout =
    spec.assetClass === "CRYPTO"
      ? Math.min(isoLossCap, safeBal * 0.92)
      : Math.min(Math.max(isoLossCap, acctLossCap), safeBal * 0.92);
  const liqMove = maxLossBeforeStopout / Math.max(unitVal * lots, 1e-9);
  const rawLiq = params.direction === "SELL" ? ep + liqMove : Math.max(0, ep - liqMove);
  const estLiqPrice = Number(rawLiq.toFixed(dec));

  return {
    lotSize: lots,
    notionalUsd,
    marginUsedUsd,
    riskUsd,
    expectedProfitUsd,
    expectedTp1ProfitUsd,
    rr,
    netRoePct,
    estLiqPrice,
    effectiveMarginLeverage: effLev,
    estRoundtripFeeUsd: Number(estFeeUsd.toFixed(2)),
    feeToTp1Pct,
  };
}

export function formatLotLabel(rawSymbol: string, quantityOrLot: number | undefined | null): string {
  const spec = getLotSpec(rawSymbol);
  const val = Number(quantityOrLot ?? 0);
  if (!Number.isFinite(val) || val <= 0) return `${spec.minLot.toFixed(spec.lotDecimals)} Lot`;
  const dec = val < 0.0001 ? 5 : val < 0.001 ? 4 : val < 0.01 ? 3 : val < 1 && spec.lotDecimals === 0 ? 1 : spec.lotDecimals;
  return `${Number(val.toFixed(dec))} Lot`;
}

export function formatSizeByDisplayMode(
  rawSymbol: string,
  quantityOrLot: number | undefined | null,
  priceOrNotionalUsd: number | undefined | null,
  mode: SizeDisplayMode = "USD",
  isNotionalAlready = false
): string {
  const spec = getLotSpec(rawSymbol);
  const lots = Number(quantityOrLot ?? 0);
  const notional = isNotionalAlready
    ? Number(priceOrNotionalUsd ?? 0)
    : lotToNotionalUsd(spec.symbol, lots, Number(priceOrNotionalUsd ?? 0));

  if (mode !== "LOT" && notional > 0) {
    return `$${notional.toLocaleString("en-US", { maximumFractionDigits: notional < 100 ? 2 : 0 })}`;
  }
  return formatLotLabel(spec.symbol, lots);
}

// ---------------------------------------------------------------------------
// STEP 5: Live Pre-Trade Danger & Open-Position Distress Evaluators
// ---------------------------------------------------------------------------

export interface PreTradeDangerItem {
  id:
    | "OVERSIZED_LOT"
    | "COUNTER_TREND"
    | "POOR_RR_OR_SPREAD"
    | "RSI_EXHAUSTION"
    | "NEWS_SHOCKWAVE"
    | "NEWS_PRICED_IN";
  severity: "critical" | "warn";
  titleTr: string;
  detailTr: string;
  safeLotSuggestion?: number;
}

export function evaluatePreTradeDangers(input: {
  symbol: string;
  selectedSide: "BUY" | "SELL";
  lotSize: number;
  entryPrice: number;
  stopLoss: number;
  tp1Price?: number;
  tp2Price: number;
  balanceUsd: number;
  usedMarginUsd?: number;
  cryptoLeverage?: number;
  mt5MarginLeverage?: number;
  aiBias?: string | null;
  aiConfidencePct?: number | null;
  riskSpreadScore?: number | null;
  costErosionPct?: number | null;
  liveRsi?: number | null;
  trendBias?: string | null;
  pricedIn?: boolean;
  pricedInNoteTr?: string | null;
  shockwaveActive?: boolean;
  shockwaveNoteTr?: string | null;
}): PreTradeDangerItem[] {
  const warnings: PreTradeDangerItem[] = [];
  if (input.entryPrice <= 0) return warnings;

  // 0. Breaking X / Macro Shockwave 5-Minute Whipsaw Shield
  if (input.shockwaveActive) {
    warnings.push({
      id: "NEWS_SHOCKWAVE",
      severity: "critical",
      titleTr: "🚨 Son Dakika 𝕏 / Makro Şok Dalgası (5dk Volatilite Kalkanı)",
      detailTr:
        input.shockwaveNoteTr ||
        "Son 5 dakika içinde yüksek aciliyetli son dakika haberi düştü — çift yönlü iğne (whipsaw) ve ani spread açılmasına karşı dikkatli olun.",
    });
  }

  // 0b. "Already Priced-In" (`Fiyatlandı`) Late-Entry Exhaustion Warning
  if (input.pricedIn) {
    warnings.push({
      id: "NEWS_PRICED_IN",
      severity: "warn",
      titleTr: "⚠️ Haber Zaten Fiyatlandı — Geç Giriş Riski",
      detailTr:
        input.pricedInNoteTr ||
        "Haber etkisi fiyata ≥1.8 ATR yansıdı — tepeden/dipten geç giriş ters düzeltme riski taşır.",
    });
  }

  const safeBal = Math.max(1, input.balanceUsd || 100);
  const freeMargin = Math.max(0, safeBal - (input.usedMarginUsd ?? 0));
  const tel = computeLiveLotOrderMetrics({
    symbol: input.symbol,
    direction: input.selectedSide,
    lotSize: input.lotSize,
    entryPrice: input.entryPrice,
    stopLoss: input.stopLoss,
    tp1Price: input.tp1Price,
    tp2Price: input.tp2Price,
    balanceUsd: safeBal,
    cryptoLeverage: input.cryptoLeverage,
    mt5MarginLeverage: input.mt5MarginLeverage,
  });

  // 1. Oversized Lot / Margin / Liquidation Danger
  const slBeyondLiq =
    tel.estLiqPrice > 0 &&
    ((input.selectedSide === "BUY" && input.stopLoss <= tel.estLiqPrice) ||
      (input.selectedSide === "SELL" && input.stopLoss >= tel.estLiqPrice));
  const highRiskUsd = tel.riskUsd > safeBal * 0.05;
  const highMarginUse = tel.marginUsedUsd > Math.max(freeMargin * 0.6, 0.5) || tel.marginUsedUsd > safeBal * 0.75;

  if (slBeyondLiq || highRiskUsd || highMarginUse) {
    const safeLot = computeSafeLotForBalance(
      input.symbol,
      input.entryPrice,
      input.stopLoss,
      Math.max(1, freeMargin > 0 ? freeMargin : safeBal),
      input.cryptoLeverage ?? 3,
      input.mt5MarginLeverage ?? 200
    );
    const reasonParts: string[] = [];
    if (highRiskUsd) {
      reasonParts.push(
        `Maks. zarar (-$${tel.riskUsd.toFixed(2)}) $${safeBal.toFixed(0)} bakiyenin %${((tel.riskUsd / safeBal) * 100).toFixed(0)}'ini eritiyor`
      );
    }
    if (highMarginUse) {
      reasonParts.push(
        `Gerekli teminat ($${tel.marginUsedUsd.toFixed(2)}) serbest marjinin %60 sınırını aşıyor`
      );
    }
    if (slBeyondLiq) {
      reasonParts.push(`Stop seviyesi tahmini likidasyonun (${tel.estLiqPrice}) gerisinde`);
    }
    warnings.push({
      id: "OVERSIZED_LOT",
      severity: "critical",
      // A position-size warning, not a timing signal: the setup may be valid, the chosen lot is too big for the balance
      titleTr: "🚨 Lot Bakiyeye Göre Çok Büyük — Lotu Küçült",
      detailTr: `Seçilen ${formatLotLabel(input.symbol, input.lotSize)} ($${safeBal.toFixed(0)} bakiyeye göre) çok yüksek — ${reasonParts.join("; ")}. Stop olmadan likidasyon veya ağır kayıp yaşayabilirsin!`,
      safeLotSuggestion: safeLot < input.lotSize ? safeLot : undefined,
    });
  }

  // 2. Counter-Trend / Weak AI Confluence
  const normAi =
    input.aiBias === "AL" ? "BUY" : input.aiBias === "SAT" ? "SELL" : input.aiBias?.toUpperCase() ?? null;
  const normTrend =
    input.trendBias === "AL"
      ? "BUY"
      : input.trendBias === "SAT"
        ? "SELL"
        : input.trendBias?.toUpperCase() ?? null;
  const contradictsAi =
    (normAi === "BUY" && input.selectedSide === "SELL") ||
    (normAi === "SELL" && input.selectedSide === "BUY");
  const contradictsTrend =
    !contradictsAi &&
    ((normTrend === "BUY" && input.selectedSide === "SELL") ||
      (normTrend === "SELL" && input.selectedSide === "BUY"));
  const weakConf = input.aiConfidencePct != null && input.aiConfidencePct > 0 && input.aiConfidencePct < 55;

  if (contradictsAi || contradictsTrend || weakConf) {
    const confStr = input.aiConfidencePct != null ? ` (%${Math.round(input.aiConfidencePct)})` : "";
    warnings.push({
      id: "COUNTER_TREND",
      severity: contradictsAi ? "critical" : "warn",
      titleTr: "⚠️ Şu an işleme girmek senin için zararlı olabilir",
      detailTr: contradictsAi
        ? `Seçtiğin yön (${input.selectedSide}) canlı AI sinyaline (${normAi}${confStr}) ters yönde.`
        : contradictsTrend
          ? `Piyasa ana momentumu ${normTrend} yönünde — ters yönde (${input.selectedSide}) giriş yüksek stop riski taşır.`
          : `AI 4-Sütun teyidi henüz zayıf${confStr} (<%55); net kırılım beklenmeli.`,
    });
  }

  // 3. Poor R:R or High Spread / Fee Erosion
  const badRr = tel.rr > 0 && tel.rr < 1.25;
  const badSpreadPillar = input.riskSpreadScore != null && input.riskSpreadScore < 30;
  const highFee = (input.costErosionPct != null && input.costErosionPct > 18) || tel.feeToTp1Pct > 25;

  if (badRr || badSpreadPillar || highFee) {
    warnings.push({
      id: "POOR_RR_OR_SPREAD",
      severity: "warn",
      titleTr: "⚠️ Şu an işleme girmek senin için zararlı olabilir",
      detailTr: badRr
        ? `Risk/Ödül oranı zayıf (1:${tel.rr.toFixed(2)} < 1:1.25) — olası zarar beklenen kâra göre pahalı.`
        : `Spread ve komisyon hedef kârın önemli kısmını eritiyor (%${Math.max(input.costErosionPct ?? 0, tel.feeToTp1Pct).toFixed(0)} maliyet erozyonu).`,
    });
  }

  // 4. Overextended Top / Bottom Entry (RSI Exhaustion)
  if (input.liveRsi != null && Number.isFinite(input.liveRsi)) {
    if (input.selectedSide === "BUY" && input.liveRsi > 74) {
      warnings.push({
        id: "RSI_EXHAUSTION",
        severity: "warn",
        titleTr: "⚠️ Tepeden Geç Giriş Riski",
        detailTr: `Fiyat aşırı alım bölgesinde uzamış durumda (RSI ${input.liveRsi.toFixed(1)}) — buradan BUY girmek ters tepki stoplarına yakalanma riski taşır.`,
      });
    } else if (input.selectedSide === "SELL" && input.liveRsi < 26) {
      warnings.push({
        id: "RSI_EXHAUSTION",
        severity: "warn",
        titleTr: "⚠️ Dipten Geç Giriş Riski",
        detailTr: `Fiyat aşırı satım bölgesinde uzamış durumda (RSI ${input.liveRsi.toFixed(1)}) — buradan SELL girmek sert tepki yükselişine yakalanma riski taşır.`,
      });
    }
  }

  return warnings;
}

export interface OpenPositionDistress {
  nearStop: boolean;
  profitEroding: boolean;
  trendFlipped: boolean;
  canMoveBreakeven: boolean;
  primaryBadgeTr: string | null;
  severity: "critical" | "warn" | null;
}

export function evaluateOpenPositionDistress(params: {
  direction: "BUY" | "SELL";
  entryPrice: number;
  currentPrice: number;
  stopLoss: number;
  initialStopLoss?: number;
  bestPrice?: number;
  mfeR?: number;
  breakevenArmed?: boolean;
  liveTrendOrSignalDir?: string | null;
  shockwaveActive?: boolean;
  shockwaveDirection?: string | null;
  shockwaveNoteTr?: string | null;
  marketOpen?: boolean;
  openedAtIso?: string | null;
  atr?: number;
}): OpenPositionDistress {
  const isBuy = params.direction === "BUY";
  const ep = params.entryPrice;
  const cur = params.currentPrice;
  const sl = params.stopLoss;
  const initSl = params.initialStopLoss && params.initialStopLoss > 0 ? params.initialStopLoss : sl;
  const isAlreadyBe =
    Boolean(params.breakevenArmed) || (isBuy ? sl >= ep : sl <= ep);

  // Suppress false distress on weekend/closed-market positions — price is frozen until reopen
  if (params.marketOpen === false) {
    return {
      nearStop: false,
      profitEroding: false,
      trendFlipped: false,
      canMoveBreakeven: false,
      primaryBadgeTr: null,
      severity: null,
    };
  }

  // 0. Breaking X / Macro Shockwave opposing open position
  const swDir = params.shockwaveDirection?.toUpperCase() ?? null;
  const shockOpposes =
    Boolean(params.shockwaveActive) &&
    ((isBuy && swDir === "SELL") || (!isBuy && swDir === "BUY") || swDir === "NEUTRAL");
  if (shockOpposes) {
    return {
      nearStop: false,
      profitEroding: false,
      trendFlipped: true,
      canMoveBreakeven: !isAlreadyBe,
      primaryBadgeTr:
        params.shockwaveNoteTr ||
        "🚨 Son Dakika 𝕏/Makro Şoku — Açık pozisyonunuz için SL/Başabaş korumasını kontrol edin!",
      severity: "critical",
    };
  }

  // 1. >= 75% of distance toward SL
  const slSpan = isBuy ? ep - sl : sl - ep;
  const adverseMove = isBuy ? ep - cur : cur - ep;
  const nearStop = slSpan > 0 && adverseMove >= 0.75 * slSpan;

  // 2. Reached >= +0.8R MFE and gave back > 50% without breakeven
  const oneR = Math.max(Math.abs(ep - initSl), 1e-9);
  const bestExcursion = params.bestPrice
    ? isBuy
      ? Math.max(0, params.bestPrice - ep)
      : Math.max(0, ep - params.bestPrice)
    : 0;
  const peakR = Math.max(params.mfeR ?? 0, bestExcursion / oneR);
  const curR = (isBuy ? cur - ep : ep - cur) / oneR;
  const profitEroding = !isAlreadyBe && peakR >= 0.8 && curR < peakR * 0.5 && curR > 0.02;

  // 3. Live trend / signal flipped against open position (with anti-noise guards: >= 90s hold & >= 0.20 ATR move)
  const normLive =
    params.liveTrendOrSignalDir === "AL"
      ? "BUY"
      : params.liveTrendOrSignalDir === "SAT"
        ? "SELL"
        : params.liveTrendOrSignalDir?.toUpperCase() ?? null;
  let holdAgeSec = 999;
  if (params.openedAtIso) {
    const parsedMs = Date.parse(params.openedAtIso);
    if (Number.isFinite(parsedMs)) {
      holdAgeSec = Math.max(0, (Date.now() - parsedMs) / 1000);
    }
  }
  const refAtr = params.atr && params.atr > 0 ? params.atr : oneR * 0.75;
  const meaningfulAdverseDelta =
    adverseMove > 0 && Math.abs(cur - ep) >= Math.max(0.2 * refAtr, ep * 0.00025);
  const trendFlipped =
    holdAgeSec >= 90 &&
    meaningfulAdverseDelta &&
    ((isBuy && normLive === "SELL") || (!isBuy && normLive === "BUY"));

  if (nearStop) {
    return {
      nearStop: true,
      profitEroding,
      trendFlipped,
      canMoveBreakeven: false,
      primaryBadgeTr: "⚠️ Stop bölgesine çok yaklaştı",
      severity: "critical",
    };
  }
  if (profitEroding) {
    return {
      nearStop: false,
      profitEroding: true,
      trendFlipped,
      canMoveBreakeven: true,
      primaryBadgeTr: "⚠️ Kâr eriyor — SL'yi başabaşa çekmeyi düşün",
      severity: "warn",
    };
  }
  if (trendFlipped) {
    return {
      nearStop: false,
      profitEroding: false,
      trendFlipped: true,
      canMoveBreakeven: !isAlreadyBe && curR > 0.15,
      primaryBadgeTr: "🚨 Trend tersine dönüyor — pozisyonu gözden geçir",
      severity: "critical",
    };
  }
  return {
    nearStop: false,
    profitEroding: false,
    trendFlipped: false,
    canMoveBreakeven: false,
    primaryBadgeTr: null,
    severity: null,
  };
}
