"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Brain,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Lock,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Wallet,
  X,
} from "lucide-react";
import {
  AiInstantExecutionBlock,
  type AiExecutionOutcome,
} from "@/components/AiInstantExecutionBlock";
import { AIAutopilotDock } from "@/components/autopilot/AIAutopilotDock";
import { MT5LotPicker, useSizeDisplayMode } from "@/components/MT5LotPicker";
import { TradeRiskWarningBanner } from "@/components/TradeRiskWarningBanner";
import { LocaleNumberInput } from "@/lib/num";
import {
  computeLiveLotOrderMetrics,
  DEFAULT_TRADE_USD,
  evaluatePreTradeDangers,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
  usdBudgetToLotsAndUnits,
  type Mt5MarginLeverage,
} from "@/lib/lots";
import type {
  PersonalConfig,
  PersonalPaperSummary,
  PersonalSignalsResponse,
  PersonalStrategyParams,
} from "@/lib/personalApi";
import { useBudgetPrefill } from "@/lib/memberPrefs";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";

const DEFAULT_DOCK_STRATEGY_PARAMS: PersonalStrategyParams = {
  min_rr: 1.65,
  sl_atr_mult: 1.35,
  tp1_rr_mult: 1.65,
  tp2_rr_mult: 2.75,
  sensitivity: "BALANCED",
  max_fee_erosion_pct: 15,
  rsi_exhaust_period: 4,
  rsi_overbought: 78,
  rsi_oversold: 22,
};

export interface EditableOrderLevels {
  entry: number;
  sl: number;
  tp1: number;
  tp2: number;
}

export function normalizeOrderLevelsForDirection(
  direction: "BUY" | "SELL",
  lv: EditableOrderLevels | null,
  fallbackPrice: number,
  dec: number,
  atrHint?: number
): EditableOrderLevels {
  const entry = Number(((lv?.entry && lv.entry > 0 ? lv.entry : fallbackPrice) || 1).toFixed(dec));
  const defaultDist = atrHint && atrHint > 0 ? atrHint * 1.35 : entry * 0.0022;
  const rawSl = lv?.sl ?? (direction === "BUY" ? entry - defaultDist : entry + defaultDist);
  const rawTp1 = lv?.tp1 ?? (direction === "BUY" ? entry + defaultDist * 1.65 : entry - defaultDist * 1.65);
  const rawTp2 = lv?.tp2 ?? (direction === "BUY" ? entry + defaultDist * 2.75 : entry - defaultDist * 2.75);
  const slDist = Math.max(Math.abs(entry - rawSl), entry * 0.0008);
  const tp1Dist = Math.max(Math.abs(rawTp1 - entry), slDist * 1.55);
  const tp2Dist = Math.max(Math.abs(rawTp2 - entry), tp1Dist * 1.18, slDist * 2.35);

  if (direction === "BUY") {
    if (rawSl >= entry || rawTp1 <= entry || rawTp2 <= rawTp1) {
      return {
        entry,
        sl: Number(Math.max(0.00001, entry - slDist).toFixed(dec)),
        tp1: Number((entry + tp1Dist).toFixed(dec)),
        tp2: Number((entry + tp2Dist).toFixed(dec)),
      };
    }
    return { entry, sl: rawSl, tp1: rawTp1, tp2: rawTp2 };
  }

  if (rawSl <= entry || rawTp1 >= entry || rawTp2 >= rawTp1) {
    return {
      entry,
      sl: Number((entry + slDist).toFixed(dec)),
      tp1: Number(Math.max(0.00001, entry - tp1Dist).toFixed(dec)),
      tp2: Number(Math.max(0.00001, entry - tp2Dist).toFixed(dec)),
    };
  }
  return { entry, sl: rawSl, tp1: rawTp1, tp2: rawTp2 };
}

export function PersonalActionDock({
  symbol,
  signalData,
  config,
  curPrice,
  bid,
  ask,
  lotSize,
  tradeAmountUsd,
  mt5MarginLeverage = 200,
  paperSummary,
  ordering,
  collapsed,
  mobileOpen,
  foldableSplitOpen = true,
  mobileInitialFocus = "trade",
  preferredSide = null,
  levels,
  levelSyncMode = "live",
  liveOrderGuard,
  onLotChange,
  onTradeAmountUsdChange,
  onMt5MarginLeverageChange,
  onResetPaper,
  onLevelsChange,
  onLevelSyncModeChange,
  onToggleCollapse,
  onToggleFoldableSplit,
  onCloseMobile,
  onConnectBroker,
  onQuickOrder,
  onUpdateConfig,
}: {
  symbol: string;
  signalData: PersonalSignalsResponse | null;
  config: PersonalConfig;
  curPrice?: number;
  bid?: number;
  ask?: number;
  lotSize: number;
  tradeAmountUsd?: number;
  mt5MarginLeverage?: Mt5MarginLeverage;
  paperSummary?: PersonalPaperSummary;
  ordering: boolean;
  collapsed: boolean;
  mobileOpen: boolean;
  foldableSplitOpen?: boolean;
  mobileInitialFocus?: "trade" | "ai";
  preferredSide?: "BUY" | "SELL" | null;
  levels: EditableOrderLevels | null;
  levelSyncMode?: "live" | "locked";
  liveOrderGuard?: {
    live_orders_enabled: boolean;
    simulation_guard_active: boolean;
    badge_tr: string;
  } | null;
  onLotChange: (nextLot: number) => void;
  onTradeAmountUsdChange?: (nextUsd: number) => void;
  onMt5MarginLeverageChange?: (nextLev: Mt5MarginLeverage) => void;
  onResetPaper?: (newBal?: number) => void;
  onLevelsChange: (lv: EditableOrderLevels | null) => void;
  onLevelSyncModeChange?: (mode: "live" | "locked") => void;
  onToggleCollapse: () => void;
  onToggleFoldableSplit?: () => void;
  onCloseMobile: () => void;
  onConnectBroker?: () => void;
  onQuickOrder: (
    direction: "BUY" | "SELL",
    opts: {
      lot_size?: number;
      budget_usd: number;
      risk_pct?: number;
      leverage: number;
      mt5_margin_leverage?: number;
      entry_price?: number;
      stop_loss?: number;
      tp1?: number;
      tp2?: number;
      ai_instant?: boolean;
    }
  ) => Promise<AiExecutionOutcome | void> | void;
  onUpdateConfig: (patch: Partial<PersonalConfig>) => void;
}) {
  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";
  const lotSpec = getLotSpec(symbol);
  const [internalTradeUsd, setInternalTradeUsd] = useState<number>(DEFAULT_TRADE_USD);
  useBudgetPrefill(setInternalTradeUsd); // pre-filled with the member's default budget
  const activeTradeUsd = Math.max(1, tradeAmountUsd ?? internalTradeUsd);
  const handleTradeUsdChange = (nextUsd: number) => {
    const clean = Math.max(1, Number(nextUsd.toFixed(2)));
    setInternalTradeUsd(clean);
    onTradeAmountUsdChange?.(clean);
  };
  const [tradeCardOpen, setTradeCardOpen] = useState(true);
  const [aiCardOpen, setAiCardOpen] = useState(true);
  const [budgetUsd, setBudgetUsd] = useState<number>(
    config.order_budget_usd ?? paperSummary?.current_balance_usd ?? 100
  );
  const [riskPct, setRiskPct] = useState<number>(config.risk_pct || 1.0);
  const [leverage, setLeverage] = useState<number>(config.max_leverage || 3);
  const [activeSide, setActiveSide] = useState<"BUY" | "SELL">(preferredSide ?? "BUY");
  const [editingSimBalance, setEditingSimBalance] = useState(false);
  const [simBalanceDraftText, setSimBalanceDraftText] = useState<string>(
    String(paperSummary?.starting_balance_usd ?? config.paper_starting_balance_usd ?? 100)
  );

  useEffect(() => {
    if (preferredSide) setActiveSide(preferredSide);
  }, [preferredSide]);

  useEffect(() => {
    if (!mobileOpen) return;
    if (mobileInitialFocus === "ai") {
      setAiCardOpen(true);
      setTradeCardOpen(false);
    } else {
      setTradeCardOpen(true);
    }
  }, [mobileOpen, mobileInitialFocus]);

  useEffect(() => {
    setBudgetUsd(config.order_budget_usd ?? paperSummary?.current_balance_usd ?? 100);
    setRiskPct(config.risk_pct || 1.0);
    setLeverage(config.max_leverage || 3);
  }, [config.order_budget_usd, config.risk_pct, config.max_leverage, paperSummary?.current_balance_usd]);

  useEffect(() => {
    if (!editingSimBalance) {
      setSimBalanceDraftText(
        String(paperSummary?.starting_balance_usd ?? config.paper_starting_balance_usd ?? config.order_budget_usd ?? 100)
      );
    }
  }, [paperSummary?.starting_balance_usd, config.paper_starting_balance_usd, config.order_budget_usd, editingSimBalance]);

  const dec = isFiniteNum(signalData?.decimals) ? signalData!.decimals : 2;
  const activeSig = signalData?.active_signal;
  const ai = signalData?.ai_insight;
  const latestAtr = isFiniteNum(signalData?.overlays?.latest_atr) ? signalData!.overlays.latest_atr! : 0;
  const rawBasePrice = curPrice ?? signalData?.tick?.price ?? 0;
  const basePrice = isFiniteNum(rawBasePrice) ? rawBasePrice : 0;
  const rawMarketEntry =
    activeSide === "BUY"
      ? ask ?? basePrice
      : bid ?? basePrice;
  const liveMarketEntry = isFiniteNum(rawMarketEntry) ? rawMarketEntry : basePrice;

  // Compute dynamic live SL/TP offsets anchored to clamped ATR or active signal geometry
  const computeSyncedLevels = (side: "BUY" | "SELL", refPrice: number): EditableOrderLevels | null => {
    if (!isFiniteNum(refPrice) || refPrice <= 0) return null;
    const sp = { ...DEFAULT_DOCK_STRATEGY_PARAMS, ...(config.strategy_params || {}) };
    const slMult = Number(sp.sl_atr_mult) || 1.35;
    const tp1Mult = Number(sp.tp1_rr_mult) || 1.65;
    const tp2Mult = Math.max(Number(sp.min_rr) || 1.65, Number(sp.tp2_rr_mult) || 2.75);

    let slDist = latestAtr > 0 ? latestAtr * slMult : refPrice * 0.0022;
    if (activeSig && activeSig.entry_price > 0 && activeSig.sl_price > 0) {
      const sigDist = Math.abs(activeSig.entry_price - activeSig.sl_price);
      const maxCap = latestAtr > 0 ? latestAtr * 3.0 : refPrice * 0.012;
      slDist = Math.min(Math.max(sigDist, refPrice * 0.0006), maxCap);
    }
    const tp1Dist = slDist * tp1Mult;
    const tp2Dist = slDist * tp2Mult;
    const ep = Number(refPrice.toFixed(dec));
    if (side === "BUY") {
      return {
        entry: ep,
        sl: Number(Math.max(0.00001, ep - slDist).toFixed(dec)),
        tp1: Number((ep + tp1Dist).toFixed(dec)),
        tp2: Number((ep + tp2Dist).toFixed(dec)),
      };
    }
    return {
      entry: ep,
      sl: Number((ep + slDist).toFixed(dec)),
      tp1: Number(Math.max(0.00001, ep - tp1Dist).toFixed(dec)),
      tp2: Number(Math.max(0.00001, ep - tp2Dist).toFixed(dec)),
    };
  };

  // Real-time tick-by-tick synchronization whenever `levelSyncMode === "live"`
  useEffect(() => {
    if (levelSyncMode !== "live") return;
    if (liveMarketEntry <= 0) return;
    const next = computeSyncedLevels(activeSide, liveMarketEntry);
    if (!next) return;
    if (
      !levels ||
      levels.entry !== next.entry ||
      levels.sl !== next.sl ||
      levels.tp1 !== next.tp1 ||
      levels.tp2 !== next.tp2
    ) {
      onLevelsChange(next);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [symbol, activeSig?.id, liveMarketEntry, activeSide, levelSyncMode, latestAtr]);

  const resetLevelsToLiveSync = () => {
    onLevelSyncModeChange?.("live");
    const next = computeSyncedLevels(activeSide, liveMarketEntry || basePrice);
    if (next) onLevelsChange(next);
  };

  const lockManualLevel = (patch: Partial<EditableOrderLevels>) => {
    onLevelSyncModeChange?.("locked");
    const cur = levels ?? computeSyncedLevels(activeSide, liveMarketEntry || basePrice);
    if (!cur) return;
    onLevelsChange({ ...cur, ...patch });
  };

  // Live tick-by-tick order telemetry (updates on EVERY WebSocket tick even when SL/TP are manually locked!)
  const effectiveEntryForCalc =
    levelSyncMode === "live"
      ? Math.max(liveMarketEntry || levels?.entry || basePrice, 1e-6)
      : Math.max(liveMarketEntry || levels?.entry || basePrice, 1e-6);

  const activeNormLevels = useMemo(
    () =>
      normalizeOrderLevelsForDirection(
        activeSide,
        levels,
        effectiveEntryForCalc,
        dec,
        latestAtr
      ),
    [activeSide, levels, effectiveEntryForCalc, dec, latestAtr]
  );

  const simAccountEquity =
    paperSummary?.equity_usd ??
    paperSummary?.current_balance_usd ??
    config.paper_starting_balance_usd ??
    100;
  const accountBalance = Math.max(1, budgetUsd || simAccountEquity || 100);
  const usedMarginUsd = paperSummary?.used_margin_usd ?? 0;

  const usdSizing = useMemo(
    () => usdBudgetToLotsAndUnits(symbol, activeTradeUsd, effectiveEntryForCalc, leverage),
    [symbol, activeTradeUsd, effectiveEntryForCalc, leverage]
  );
  const effectiveLotForCalc = isLotMode ? lotSize : usdSizing.lotSize;

  const metrics = useMemo(
    () =>
      computeLiveLotOrderMetrics({
        symbol,
        direction: activeSide,
        lotSize: effectiveLotForCalc,
        entryPrice: effectiveEntryForCalc,
        stopLoss: activeNormLevels.sl,
        tp1Price: activeNormLevels.tp1,
        tp2Price: activeNormLevels.tp2,
        balanceUsd: accountBalance,
        cryptoLeverage: leverage,
        mt5MarginLeverage,
        decimals: dec,
        allowSubMicroLot: !isLotMode,
        directMarginUsd: isLotMode ? undefined : activeTradeUsd,
      }),
    [
      symbol,
      activeSide,
      activeTradeUsd,
      effectiveLotForCalc,
      isLotMode,
      effectiveEntryForCalc,
      activeNormLevels.sl,
      activeNormLevels.tp1,
      activeNormLevels.tp2,
      accountBalance,
      leverage,
      mt5MarginLeverage,
      dec,
    ]
  );

  // Live-interpolated RSI & AI telemetry between 2.5s server polls so AI Card updates on every tick!
  const liveAiView = useMemo(() => {
    if (!ai || typeof ai !== "object") return null;
    const recEntry = Number(ai.recommended_entry) || basePrice || 1;
    const recSl = Number(ai.recommended_sl) || recEntry * 0.995;
    const recTp1 = Number(ai.recommended_tp1) || recEntry * 1.005;
    const recTp2 = Number(ai.recommended_tp2) || recEntry * 1.01;
    const supLv = Number(ai.support_level) || recEntry;
    const resLv = Number(ai.resistance_level) || recEntry;
    const pTech = Number(ai.pillars?.technical) || 50;
    const pMom = Number(ai.pillars?.momentum) || 50;
    const pNews = Number(ai.pillars?.news) || 50;
    const pRisk = Number(ai.pillars?.risk_spread) || 50;

    const snapEntry = recEntry;
    const tickRef = basePrice > 0 ? basePrice : snapEntry;
    const atrUnit = Math.max(latestAtr, snapEntry * 0.0018, 1e-6);
    const signedMoveAtr = (tickRef - snapEntry) / atrUnit;

    const baseRsi = Number(signalData?.overlays?.latest_rsi) || 50;
    const liveRsi = Number(Math.max(4, Math.min(96, baseRsi + signedMoveAtr * 3.2)).toFixed(1));

    const aiDir = ai.bias === "BUY" || ai.bias === "AL" ? "BUY" : ai.bias === "SELL" || ai.bias === "SAT" ? "SELL" : null;
    const alignedDelta = aiDir === "BUY" ? signedMoveAtr * 2.4 : aiDir === "SELL" ? -signedMoveAtr * 2.4 : 0;
    const liveMomentum = Number(Math.max(5, Math.min(99, pMom + alignedDelta)).toFixed(1));
    const liveTech = Number(Math.max(5, Math.min(99, pTech + alignedDelta * 0.6)).toFixed(1));
    const liveConf = Math.round(
      Math.max(
        1,
        Math.min(
          99,
          liveTech * 0.4 + liveMomentum * 0.25 + pNews * 0.2 + pRisk * 0.15
        )
      )
    );
    const slSpan = Math.max(Math.abs(tickRef - recSl), snapEntry * 0.0005);
    const tp2Span = Math.abs(recTp2 - tickRef);
    const liveRr = Number((tp2Span / slSpan).toFixed(2));

    return {
      ...ai,
      recommended_entry: recEntry,
      recommended_sl: recSl,
      recommended_tp1: recTp1,
      recommended_tp2: recTp2,
      support_level: supLv,
      resistance_level: resLv,
      pillars: {
        technical: pTech,
        momentum: pMom,
        news: pNews,
        risk_spread: pRisk,
      },
      liveRsi,
      liveConf,
      liveMomentum,
      liveTech,
      liveRr,
      distToSupportPct: Number((((tickRef - supLv) / Math.max(tickRef, 1e-6)) * 100).toFixed(2)),
      distToResistancePct: Number((((resLv - tickRef) / Math.max(tickRef, 1e-6)) * 100).toFixed(2)),
    };
  }, [ai, basePrice, latestAtr, signalData?.overlays?.latest_rsi]);

  const preTradeWarnings = useMemo(
    () =>
      evaluatePreTradeDangers({
        symbol,
        selectedSide: activeSide,
        lotSize: effectiveLotForCalc,
        entryPrice: effectiveEntryForCalc,
        stopLoss: activeNormLevels.sl,
        tp1Price: activeNormLevels.tp1,
        tp2Price: activeNormLevels.tp2,
        balanceUsd: accountBalance,
        usedMarginUsd,
        cryptoLeverage: leverage,
        mt5MarginLeverage,
        aiBias: liveAiView?.bias ?? ai?.bias ?? null,
        aiConfidencePct: liveAiView?.liveConf ?? ai?.confidence_pct ?? null,
        riskSpreadScore: ai?.pillars?.risk_spread ?? null,
        costErosionPct: ai?.cost_erosion_pct ?? null,
        liveRsi: liveAiView?.liveRsi ?? signalData?.overlays?.latest_rsi ?? null,
        trendBias: signalData?.overlays?.latest_trend ?? null,
        pricedIn: Boolean(ai?.priced_in),
        pricedInNoteTr: ai?.priced_in_note_tr,
        shockwaveActive: Boolean(ai?.shockwave_active),
        shockwaveNoteTr: ai?.shockwave_note_tr,
      }),
    [
      symbol,
      activeSide,
      effectiveLotForCalc,
      effectiveEntryForCalc,
      activeNormLevels.sl,
      activeNormLevels.tp1,
      activeNormLevels.tp2,
      accountBalance,
      usedMarginUsd,
      leverage,
      mt5MarginLeverage,
      liveAiView,
      ai,
      signalData?.overlays?.latest_rsi,
      signalData?.overlays?.latest_trend,
    ]
  );

  const applyAiLevels = () => {
    if (!ai) return;
    const eVal = Number(ai.recommended_entry) || basePrice;
    const slVal = Number(ai.recommended_sl) || eVal;
    const tp1Val = Number(ai.recommended_tp1) || eVal;
    const tp2Val = Number(ai.recommended_tp2) || eVal;
    if (eVal <= 0) return;
    onLevelSyncModeChange?.("locked");
    onLevelsChange({
      entry: Number(eVal.toFixed(dec)),
      sl: Number(slVal.toFixed(dec)),
      tp1: Number(tp1Val.toFixed(dec)),
      tp2: Number(tp2Val.toFixed(dec)),
    });
  };

  const levBadgeStr = lotSpec.assetClass === "CRYPTO" ? `${leverage}x` : `1:${mt5MarginLeverage}`;
  const [dockTabMode, setDockTabMode] = useState<"manual" | "autopilot">("manual");

  useEffect(() => {
    const onOpenAp = (ev: Event) => {
      const sc = (ev as CustomEvent<{ scope?: string }>).detail?.scope;
      if (!sc || sc === "PERSONAL") setDockTabMode("autopilot");
    };
    window.addEventListener("qe:open-ai-autopilot-tab", onOpenAp);
    return () => window.removeEventListener("qe:open-ai-autopilot-tab", onOpenAp);
  }, []);

  const renderDockContent = () => (
    <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
      <div className="h-9 px-2 bg-[#090D14] border-b border-[#1E2636] grid grid-cols-2 gap-1 items-center shrink-0">
        <button
          type="button"
          data-testid="personal-right-tab-manual"
          onClick={() => setDockTabMode("manual")}
          className={`h-7 rounded-md text-[11px] font-semibold transition-colors ${
            dockTabMode === "manual"
              ? "bg-[#151C28] border border-gold/55 text-gold"
              : "text-muted hover:text-ink"
          }`}
        >
          ⚡ Manuel İşlem
        </button>
        <button
          type="button"
          data-testid="personal-right-tab-ai-autopilot"
          onClick={() => setDockTabMode("autopilot")}
          className={`h-7 rounded-md text-[11px] font-bold transition-colors ${
            dockTabMode === "autopilot"
              ? "bg-emerald-500/20 border border-emerald-400/65 text-emerald-300"
              : "text-[#38BDF8] hover:text-emerald-300"
          }`}
        >
          🤖 AI İşlem
        </button>
      </div>

      {dockTabMode === "autopilot" ? (
        <AIAutopilotDock
          scope="PERSONAL"
          symbol={symbol}
          timeframe={config.default_timeframe || "5m"}
          onConnectBroker={onConnectBroker}
        />
      ) : (
        <div className="flex-1 overflow-y-auto p-2.5 space-y-2.5">
      {/* CARD 1: Hızlı İşlem & Seviye Kartı */}
      <section className="rounded-xl bg-[#0F141C] border border-[#1E2636] overflow-hidden">
        <button
          type="button"
          onClick={() => setTradeCardOpen((v) => !v)}
          className="w-full px-3 py-2 flex items-center justify-between text-xs font-semibold text-ink hover:bg-[#141B26]"
        >
          <span>{isLotMode ? "Hızlı İşlem & MT5 Lot Kartı" : "Hızlı İşlem & Tutar ($ USD) Kartı"}</span>
          <ChevronDown
            className={`w-4 h-4 text-muted transition-transform ${tradeCardOpen ? "rotate-180 text-gold" : ""}`}
          />
        </button>

        {tradeCardOpen && (
          <div className="p-3 pt-2 border-t border-[#1A2230] space-y-2.5 text-xs">
            {signalData?.is_quarantined && (
              <div
                data-testid="dock-quarantine-badge"
                data-ai-target="dock-quarantine-badge"
                className="px-2.5 py-1.5 rounded-lg bg-amber-500/10 border border-amber-400/40 text-amber-200 text-[11px] flex items-center justify-between gap-2"
              >
                <span className="font-semibold">🛡️ Karantina Koruması</span>
                <span className="text-[10px] text-amber-300/80">Pro WF negatif</span>
              </div>
            )}

            <div
              data-testid="ozel-live-order-guard-badge"
              className={`px-2.5 py-1.5 rounded-lg border text-[10px] leading-snug font-medium ${
                liveOrderGuard?.live_orders_enabled
                  ? "bg-short/10 border-short/40 text-short"
                  : "bg-emerald-500/10 border-emerald-500/35 text-emerald-300"
              }`}
            >
              🛡️ {liveOrderGuard?.badge_tr ?? "Kişisel Alan — Yalnızca Gerçek Borsa API Emirleri"}
            </div>

            {(signalData?.tick?.status === "MARKET_CLOSED" || signalData?.tick?.market_open === false) && (
              <div
                data-testid="ozel-weekend-market-closed-banner"
                className="p-2 rounded-lg bg-indigo-500/12 border border-indigo-400/45 text-indigo-200 text-[10.5px] leading-snug"
              >
                🌙 Küresel Altın/Forex piyasası şu an hafta sonu tatilinde (Son Kapanış:{" "}
                <span className="font-mono font-semibold text-ink">{fmtFixed(basePrice, dec)}</span>
                {signalData?.tick?.reopens_at_tr ? ` · Açılış: ${signalData.tick.reopens_at_tr}` : ""}). Kripto
                paritelerde 7/24 canlı işlem yapabilir veya 🧪 Test &amp; Simülasyon alanında strateji testi
                çalıştırabilirsiniz.
              </div>
            )}

            {/* STEP 5: Proactive Pre-Trade Danger Shield directly above BUY / SELL */}
            <TradeRiskWarningBanner
              symbol={symbol}
              warnings={preTradeWarnings}
              onApplySafeLot={(safeLot) => onLotChange(safeLot)}
            />

            {/* 1-Click BUY / SELL Buttons with Live Lot & Bid/Ask */}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                data-testid="dock-buy-btn"
                disabled={ordering}
                onMouseEnter={() => setActiveSide("BUY")}
                onFocus={() => setActiveSide("BUY")}
                onClick={() => {
                  setActiveSide("BUY");
                  const refEntry = ask ?? basePrice;
                  const norm = normalizeOrderLevelsForDirection(
                    "BUY",
                    levelSyncMode === "live" ? computeSyncedLevels("BUY", refEntry) : levels,
                    refEntry,
                    dec,
                    latestAtr
                  );
                  onLevelsChange(norm);
                  onQuickOrder("BUY", {
                    lot_size: isLotMode ? lotSize : undefined,
                    budget_usd: isLotMode ? accountBalance : activeTradeUsd,
                    risk_pct: isLotMode ? riskPct : undefined,
                    leverage,
                    mt5_margin_leverage: mt5MarginLeverage,
                    entry_price: norm.entry,
                    stop_loss: norm.sl,
                    tp1: norm.tp1,
                    tp2: norm.tp2,
                  });
                }}
                className={`h-11 rounded-lg bg-long/20 hover:bg-long/30 border text-long font-bold text-xs flex flex-col items-center justify-center transition-colors disabled:opacity-50 ${
                  activeSide === "BUY" ? "border-long ring-1 ring-long/60" : "border-long/60"
                }`}
              >
                <span>🟢 BUY {isFiniteNum(ask ?? basePrice) && (ask ?? basePrice) > 0 ? fmtFixed(ask ?? basePrice, dec, "") : ""}</span>
                <span className="text-[9.5px] font-mono text-ink/90">
                  {isLotMode ? formatLotLabel(symbol, lotSize) : formatUsdAmount(activeTradeUsd)} · {levBadgeStr}
                </span>
              </button>

              <button
                type="button"
                data-testid="dock-sell-btn"
                disabled={ordering}
                onMouseEnter={() => setActiveSide("SELL")}
                onFocus={() => setActiveSide("SELL")}
                onClick={() => {
                  setActiveSide("SELL");
                  const refEntry = bid ?? basePrice;
                  const norm = normalizeOrderLevelsForDirection(
                    "SELL",
                    levelSyncMode === "live" ? computeSyncedLevels("SELL", refEntry) : levels,
                    refEntry,
                    dec,
                    latestAtr
                  );
                  onLevelsChange(norm);
                  onQuickOrder("SELL", {
                    lot_size: isLotMode ? lotSize : undefined,
                    budget_usd: isLotMode ? accountBalance : activeTradeUsd,
                    risk_pct: isLotMode ? riskPct : undefined,
                    leverage,
                    mt5_margin_leverage: mt5MarginLeverage,
                    entry_price: norm.entry,
                    stop_loss: norm.sl,
                    tp1: norm.tp1,
                    tp2: norm.tp2,
                  });
                }}
                className={`h-11 rounded-lg bg-short/20 hover:bg-short/30 border text-short font-bold text-xs flex flex-col items-center justify-center transition-colors disabled:opacity-50 ${
                  activeSide === "SELL" ? "border-short ring-1 ring-short/60" : "border-short/60"
                }`}
              >
                <span>🔴 SELL {isFiniteNum(bid ?? basePrice) && (bid ?? basePrice) > 0 ? fmtFixed(bid ?? basePrice, dec, "") : ""}</span>
                <span className="text-[9.5px] font-mono text-ink/90">
                  {isLotMode ? formatLotLabel(symbol, lotSize) : formatUsdAmount(activeTradeUsd)} · {levBadgeStr}
                </span>
              </button>
            </div>

            {/* Universal Dollar ($ USD) Default & Optional MT5 Lot Picker */}
            <MT5LotPicker
              symbol={symbol}
              lotSize={lotSize}
              tradeAmountUsd={activeTradeUsd}
              entryPrice={effectiveEntryForCalc}
              stopLoss={activeNormLevels.sl}
              budgetUsd={budgetUsd}
              riskPct={riskPct}
              cryptoLeverage={leverage}
              mt5MarginLeverage={mt5MarginLeverage}
              onLotChange={onLotChange}
              onTradeAmountUsdChange={handleTradeUsdChange}
              onBudgetChange={(nextBal) => setBudgetUsd(nextBal)}
              onBudgetCommit={(committedBal) => {
                setBudgetUsd(committedBal);
                onUpdateConfig({ order_budget_usd: committedBal });
              }}
              onRiskPctChange={(nextPct) => setRiskPct(nextPct)}
              onCryptoLeverageChange={(nextLev) => setLeverage(nextLev)}
              onMt5MarginLeverageChange={onMt5MarginLeverageChange}
            />

            {/* 1-Tap ✨ AI ile Devam Et Signal Mode Toggle */}
            <button
              type="button"
              data-testid="dock-ai-continue-btn"
              onClick={() =>
                onUpdateConfig({
                  show_buy_sell_signals: true,
                  buy_sell_ai_mode: !config.buy_sell_ai_mode,
                  ai_support_enabled: !config.buy_sell_ai_mode ? true : config.ai_support_enabled,
                })
              }
              className={`w-full h-8 rounded-lg border text-[11px] font-semibold inline-flex items-center justify-center gap-1.5 transition-all ${
                config.buy_sell_ai_mode
                  ? "bg-emerald-500/20 border-emerald-400/65 text-emerald-300 shadow-[0_0_12px_rgba(16,185,129,0.18)]"
                  : "bg-indigo-500/15 hover:bg-indigo-500/25 border-indigo-400/45 text-indigo-200"
              }`}
            >
              <Sparkles className="w-3.5 h-3.5 text-gold shrink-0" />
              <span>
                {config.buy_sell_ai_mode
                  ? "✨ AI BUY/SELL Modu Aktif (Grafikte Otomatik)"
                  : "✨ AI ile Devam Et (Otomatik BUY/SELL)"}
              </span>
            </button>

            {/* Editable Giriş / SL / TP1 / TP2 with 🔄 Canlı Senkron / 🔒 Manuel Kilit */}
            <div className="space-y-1.5 pt-0.5">
              <div className="flex items-center justify-between gap-1.5">
                <button
                  type="button"
                  data-testid="level-sync-mode-pill"
                  onClick={() =>
                    levelSyncMode === "live"
                      ? onLevelSyncModeChange?.("locked")
                      : resetLevelsToLiveSync()
                  }
                  className={`px-2 py-0.5 rounded-full border text-[10px] font-semibold inline-flex items-center gap-1 transition-colors ${
                    levelSyncMode === "live"
                      ? "bg-emerald-500/15 border-emerald-400/55 text-emerald-300"
                      : "bg-amber-500/15 border-amber-400/55 text-amber-200"
                  }`}
                >
                  {levelSyncMode === "live" ? (
                    <>
                      <RefreshCw className="w-2.5 h-2.5 animate-spin [animation-duration:4s] motion-reduce:animate-none" />
                      <span>🔄 Canlı Senkron</span>
                    </>
                  ) : (
                    <>
                      <Lock className="w-2.5 h-2.5" />
                      <span>🔒 Manuel Kilit</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  data-testid="reset-live-levels-btn"
                  onClick={resetLevelsToLiveSync}
                  className="text-[10px] text-gold hover:underline inline-flex items-center gap-0.5"
                >
                  <RotateCcw className="w-2.5 h-2.5" />
                  <span>{levelSyncMode === "locked" ? "Canlıya Dön" : "Sıfırla"}</span>
                </button>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <label className="space-y-0.5">
                  <span className="text-[10px] text-muted block">
                    Giriş ({activeSide === "BUY" ? "Ask" : "Bid"})
                  </span>
                  <LocaleNumberInput
                    value={activeNormLevels.entry}
                    minVal={0.000001}
                    decimals={dec}
                    onValueChange={(v) => {
                      if (v > 0) lockManualLevel({ entry: v });
                    }}
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-[#1E2636] font-mono text-[11px] text-ink tabular-nums outline-none focus:border-gold/60"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-short block">SL (Zarar Durdur)</span>
                  <LocaleNumberInput
                    value={activeNormLevels.sl}
                    minVal={0.000001}
                    decimals={dec}
                    onValueChange={(v) => {
                      if (v > 0) lockManualLevel({ sl: v });
                    }}
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-short/30 font-mono text-[11px] text-short tabular-nums outline-none focus:border-short"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-long block">TP1</span>
                  <LocaleNumberInput
                    value={activeNormLevels.tp1}
                    minVal={0.000001}
                    decimals={dec}
                    onValueChange={(v) => {
                      if (v > 0) lockManualLevel({ tp1: v });
                    }}
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/30 font-mono text-[11px] text-long tabular-nums outline-none focus:border-long"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-long block">TP2 (Hedef)</span>
                  <LocaleNumberInput
                    value={activeNormLevels.tp2}
                    minVal={0.000001}
                    decimals={dec}
                    onValueChange={(v) => {
                      if (v > 0) lockManualLevel({ tp2: v });
                    }}
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/30 font-mono text-[11px] text-long tabular-nums outline-none focus:border-long"
                  />
                </label>
              </div>
            </div>

            {/* Live Tick-by-Tick Risk / Reward / Margin / Net ROE / Est Liq Telemetry */}
            <div
              data-testid="live-order-telemetry-grid"
              className="rounded-lg bg-[#080B0F] border border-[#1A2230] p-2 grid grid-cols-2 gap-1.5 font-mono text-[10px] tabular-nums"
            >
              <div>
                <span className="text-muted block">Beklenen Kâr (TP2)</span>
                <span className="text-long font-bold">
                  {(metrics.expectedProfitUsd ?? 0) >= 0 ? "+" : ""}${fmtFixed(metrics.expectedProfitUsd, 2, "0.00")}
                </span>
              </div>
              <div>
                <span className="text-muted block">Maks. Zarar (SL)</span>
                <span className="text-short font-bold">-${fmtFixed(metrics.riskUsd, 2, "0.00")}</span>
              </div>
              <div>
                <span className="text-muted block">Gerekli Teminat</span>
                <span className="text-ink font-semibold">
                  ${fmtFixed(metrics.marginUsedUsd, 2, "0.00")} ({levBadgeStr})
                </span>
              </div>
              <div>
                <span className="text-muted block">Tahmini Likidasyon</span>
                <span className="text-ink">
                  {isFiniteNum(metrics.estLiqPrice) && metrics.estLiqPrice > 0 ? metrics.estLiqPrice.toFixed(dec) : "—"}
                </span>
              </div>
              <div className="col-span-2 pt-1 border-t border-[#141C28] flex items-center justify-between">
                <span className="text-muted">R:R · Net ROE</span>
                <span className="text-gold font-bold">
                  1:{fmtFixed(metrics.rr, 2, "0.00")} · {(metrics.netRoePct ?? 0) >= 0 ? "+" : ""}
                  {fmtFixed(metrics.netRoePct, 1, "0.0")}% ROE
                </span>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* CARD 2: 🧠 AI Karar & Analiz Kartı (Live Streaming Telemetry) */}
      {config.ai_support_enabled && (
        <section
          data-testid="personal-ai-card"
          className="rounded-xl bg-[#0F141C] border border-indigo-400/40 overflow-hidden shadow-[0_0_20px_rgba(99,102,241,0.08)]"
        >
          <button
            type="button"
            onClick={() => setAiCardOpen((v) => !v)}
            className="w-full px-3 py-2 flex items-center justify-between text-xs font-semibold text-indigo-200 hover:bg-[#141B26]"
          >
            <span className="inline-flex items-center gap-1.5">
              <Brain className="w-3.5 h-3.5 text-emerald-400" />
              <span>AI Karar &amp; Analiz Kartı</span>
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse motion-reduce:animate-none" />
            </span>
            <ChevronDown
              className={`w-4 h-4 text-muted transition-transform ${aiCardOpen ? "rotate-180 text-indigo-300" : ""}`}
            />
          </button>

          {aiCardOpen && (
            <div className="p-3 pt-2 border-t border-[#1A2230] space-y-2.5 text-xs">
              {liveAiView ? (
                <>
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[11px] font-mono font-bold border ${
                        liveAiView.bias === "BUY" || liveAiView.bias === "AL"
                          ? "bg-long/15 border-long/50 text-long"
                          : liveAiView.bias === "SELL" || liveAiView.bias === "SAT"
                            ? "bg-short/15 border-short/50 text-short"
                            : "bg-[#151C26] border-[#2C3A52] text-gold"
                      }`}
                    >
                      {liveAiView.bias === "AL"
                        ? "BUY"
                        : liveAiView.bias === "SAT"
                          ? "SELL"
                          : liveAiView.bias}
                    </span>
                    <span className="font-mono text-xs font-bold text-ink tabular-nums">
                      Güven %{liveAiView.liveConf} · RSI {liveAiView.liveRsi}
                    </span>
                  </div>

                  {/* Multi-Timeframe (MTF) Alignment Matrix: 1D · 5D · 15D · 1S · 4S */}
                  {liveAiView.mtf_matrix && liveAiView.mtf_matrix.length > 0 && (
                    <div data-testid="ai-mtf-matrix" className="grid grid-cols-5 gap-1">
                      {liveAiView.mtf_matrix.map((m) => (
                        <div
                          key={m.tf}
                          className={`py-1 rounded-md border text-center font-mono text-[10px] leading-tight ${
                            m.bias === "BUY"
                              ? "bg-long/15 border-long/45 text-long font-bold"
                              : m.bias === "SELL"
                                ? "bg-short/15 border-short/45 text-short font-bold"
                                : "bg-[#080B0F] border-[#1E2636] text-muted"
                          }`}
                        >
                          <div>{m.label}</div>
                          <div className="text-[9px]">{m.bias === "NEUTRAL" ? "NÖTR" : m.bias}</div>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Regime, Live R:R & Cost Erosion Summary */}
                  <div className="grid grid-cols-3 gap-1.5 p-2 rounded-lg bg-[#080B0F] border border-[#1A2230] font-mono text-[10px] tabular-nums">
                    <div>
                      <span className="text-muted block">Rejim</span>
                      <span className="text-gold font-semibold">{liveAiView.regime_label_tr ?? "Dengeli"}</span>
                    </div>
                    <div>
                      <span className="text-muted block">Canlı R:R</span>
                      <span className="text-ink font-semibold">1:{liveAiView.liveRr}</span>
                    </div>
                    <div>
                      <span className="text-muted block">Maliyet/TP1</span>
                      <span className="text-ink">%{liveAiView.cost_erosion_pct}</span>
                    </div>
                  </div>

                  {/* 4-Pillar Live Confluence Bars */}
                  <div className="space-y-1.5">
                    {(
                      [
                        ["Teknik", liveAiView.liveTech],
                        ["Hacim / Momentum", liveAiView.liveMomentum],
                        ["AI Haber", liveAiView.pillars.news],
                        ["Risk / Spread", liveAiView.pillars.risk_spread],
                      ] as [string, number][]
                    ).map(([lbl, val]) => (
                      <div key={lbl} className="space-y-0.5">
                        <div className="flex justify-between text-[10px]">
                          <span className="text-muted">{lbl}</span>
                          <span className="font-mono text-ink tabular-nums">%{val}</span>
                        </div>
                        <div className="h-1.5 rounded-full bg-[#080B0F] overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              val >= 65 ? "bg-long" : val <= 35 ? "bg-short" : "bg-gold"
                            }`}
                            style={{ width: `${Math.max(4, Math.min(100, val))}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Live 𝕏 / Haber Özeti Micro-Strip */}
                  {(liveAiView.news_catalyst ||
                    liveAiView.causal_chain_tr ||
                    liveAiView.shockwave_active ||
                    liveAiView.priced_in) && (
                    <div
                      data-testid="ai-news-catalyst-strip"
                      className={`p-2 rounded-lg border space-y-1 text-[10px] leading-snug ${
                        liveAiView.shockwave_active
                          ? "bg-short/10 border-short/45"
                          : liveAiView.priced_in
                            ? "bg-amber-500/10 border-amber-400/45"
                            : "bg-[#080C14] border-[#1D283A]"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1">
                        <span className="inline-flex items-center gap-1 font-mono font-bold text-[#38BDF8]">
                          <span>
                            {liveAiView.news_catalyst?.source_type === "X_TWEET"
                              ? "𝕏 Canlı Tweet"
                              : "𝕏 / Makro Özeti"}
                          </span>
                          {liveAiView.news_catalyst && (
                            <span className="text-muted font-normal">
                              · {liveAiView.news_catalyst.source_handle || liveAiView.news_catalyst.source_name} (🎯 %
                              {liveAiView.news_catalyst.reliability_pct})
                            </span>
                          )}
                        </span>
                        <div className="flex items-center gap-1">
                          {liveAiView.shockwave_active && (
                            <span className="px-1.5 py-0.2 rounded bg-short/20 border border-short/45 text-[9px] font-mono font-bold text-short">
                              🚨 Şok Dalga
                            </span>
                          )}
                          {liveAiView.priced_in && (
                            <span className="px-1.5 py-0.2 rounded bg-amber-500/20 border border-amber-400/45 text-[9px] font-mono font-bold text-amber-300">
                              ⚠️ Fiyatlandı
                            </span>
                          )}
                        </div>
                      </div>
                      {liveAiView.news_catalyst?.title_tr && (
                        <div className="text-ink font-medium">{liveAiView.news_catalyst.title_tr}</div>
                      )}
                      {(liveAiView.causal_chain_tr || liveAiView.news_catalyst?.causal_chain_tr) && (
                        <div className="text-muted">
                          🧭 {liveAiView.causal_chain_tr || liveAiView.news_catalyst?.causal_chain_tr}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Plain-Turkish Explanation + Actionable Local S/R with Live Distance */}
                  <div className="p-2.5 rounded-lg bg-[#080B0F] border border-[#1A2230] space-y-1">
                    <div className="text-[11px] font-semibold text-gold">{liveAiView.headline_tr}</div>
                    <p className="text-[11px] text-muted leading-relaxed">{liveAiView.explanation_tr}</p>
                    <div className="pt-1 flex items-center justify-between text-[10px] font-mono text-ink tabular-nums">
                      <span>
                        Destek: {liveAiView.support_level} (-%{Math.abs(liveAiView.distToSupportPct)})
                      </span>
                      <span>
                        Direnç: {liveAiView.resistance_level} (+%{Math.abs(liveAiView.distToResistancePct)})
                      </span>
                    </div>
                  </div>

                  {/* Concrete Action Plan Triggers */}
                  {liveAiView.buy_trigger_tr && (
                    <div className="p-2 rounded-lg bg-[#090D14] border border-[#1E2636] space-y-1 text-[10px] leading-snug">
                      <div className="text-long">● {liveAiView.buy_trigger_tr}</div>
                      {liveAiView.sell_trigger_tr && (
                        <div className="text-short">● {liveAiView.sell_trigger_tr}</div>
                      )}
                    </div>
                  )}

                  {/* 1-Tap Instant Execution with AI Levels + Secondary Apply/Chart Controls */}
                  <AiInstantExecutionBlock
                    workspace="PERSONAL"
                    symbol={symbol}
                    timeframe={signalData?.timeframe ?? config.default_timeframe}
                    decimals={dec}
                    aiBias={liveAiView.bias}
                    aiConfidencePct={liveAiView.liveConf}
                    aiRefEntry={liveAiView.recommended_entry}
                    aiSl={liveAiView.recommended_sl}
                    aiTp1={liveAiView.recommended_tp1}
                    aiTp2={liveAiView.recommended_tp2}
                    pricedIn={Boolean(liveAiView.priced_in)}
                    pricedInNoteTr={liveAiView.priced_in_note_tr}
                    shockwaveActive={Boolean(liveAiView.shockwave_active)}
                    shockwaveNoteTr={liveAiView.shockwave_note_tr}
                    askPrice={ask ?? basePrice}
                    bidPrice={bid ?? basePrice}
                    midPrice={basePrice}
                    atrHint={latestAtr}
                    lotSize={lotSize}
                    tradeAmountUsd={activeTradeUsd}
                    budgetUsd={accountBalance}
                    usedMarginUsd={usedMarginUsd}
                    riskPct={riskPct}
                    cryptoLeverage={leverage}
                    mt5MarginLeverage={mt5MarginLeverage}
                    riskSpreadScore={liveAiView.pillars.risk_spread}
                    costErosionPct={liveAiView.cost_erosion_pct}
                    liveRsi={liveAiView.liveRsi}
                    ordering={ordering}
                    onLotChange={onLotChange}
                    onTradeAmountUsdChange={handleTradeUsdChange}
                    onBudgetChange={(nextBal) => {
                      setBudgetUsd(nextBal);
                      onUpdateConfig({ order_budget_usd: nextBal });
                    }}
                    onSyncChartLevels={(lv, side) => {
                      setActiveSide(side);
                      onLevelSyncModeChange?.("locked");
                      onLevelsChange(lv);
                    }}
                    onApplyLevelsToForm={(lv, side) => {
                      setActiveSide(side);
                      onLevelSyncModeChange?.("locked");
                      onLevelsChange(lv);
                      setTradeCardOpen(true);
                    }}
                    onConnectBroker={onConnectBroker}
                    onExecuteAiOrder={async (dir, lv, chosenLot, chosenUsd) => {
                      const res = await onQuickOrder(dir, {
                        lot_size: chosenLot,
                        budget_usd: chosenUsd ?? (chosenLot ? accountBalance : activeTradeUsd),
                        risk_pct: chosenLot ? riskPct : undefined,
                        leverage,
                        mt5_margin_leverage: mt5MarginLeverage,
                        entry_price: lv.entry,
                        stop_loss: lv.sl,
                        tp1: lv.tp1,
                        tp2: lv.tp2,
                        ai_instant: true,
                      });
                      return res ?? undefined;
                    }}
                  />

                  <div className="space-y-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateConfig({
                          show_buy_sell_signals: true,
                          buy_sell_ai_mode: !config.buy_sell_ai_mode,
                        })
                      }
                      className={`w-full h-8 rounded-lg border text-[11px] font-semibold inline-flex items-center justify-center gap-1.5 transition-colors ${
                        config.buy_sell_ai_mode
                          ? "bg-emerald-500/20 border-emerald-400/60 text-emerald-300"
                          : "bg-[#080B0F] border-[#253044] text-gold hover:border-gold/55"
                      }`}
                    >
                      <span>
                        {config.buy_sell_ai_mode
                          ? "✓ AI BUY/SELL Grafikte Aktif"
                          : "🤖 AI BUY/SELL Sinyallerini Grafiğe Yansıt"}
                      </span>
                    </button>
                  </div>

                  {/* Autonomous AI Filter Toggle */}
                  <label className="flex items-center justify-between gap-2 pt-1 border-t border-[#1A2230] cursor-pointer">
                    <span className="text-[11px] text-muted">Otonomda AI Filtresi Zorunlu</span>
                    <input
                      type="checkbox"
                      checked={Boolean(config.ai_filter_in_autonomous)}
                      onChange={(e) => onUpdateConfig({ ai_filter_in_autonomous: e.target.checked })}
                      className="accent-emerald-400 w-3.5 h-3.5"
                    />
                  </label>
                </>
              ) : (
                <div className="py-4 text-center text-[11px] text-muted">
                  AI analiz verisi hesaplanıyor...
                </div>
              )}
            </div>
          )}
        </section>
      )}
        </div>
      )}
    </div>
  );

  return (
    <>
      {/* Desktop Right Modular Dock (320px–340px) */}
      {collapsed ? (
        <div className="hidden lg:flex w-9 shrink-0 bg-[#0B0F17] border-l border-[#1E2636] flex-col items-center py-2">
          <button
            type="button"
            onClick={onToggleCollapse}
            title="İşlem & AI Panelini Aç"
            className="w-7 h-7 rounded-md bg-[#111824] border border-[#1E2636] text-muted hover:text-gold flex items-center justify-center"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
        </div>
      ) : (
        <aside
          data-testid="personal-action-dock"
          className="hidden lg:flex w-[320px] xl:w-[340px] shrink-0 bg-[#0B0F17] border-l border-[#1E2636] flex-col min-h-0"
        >
          <div className="h-9 px-3 border-b border-[#1E2636] flex items-center justify-between shrink-0">
            <span className="text-[11px] font-semibold text-gold">{symbol} · Kokpit</span>
            <button
              type="button"
              onClick={onToggleCollapse}
              title="Daralt"
              className="w-6 h-6 rounded hover:bg-[#151C26] text-muted hover:text-ink flex items-center justify-center"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
          {renderDockContent()}
        </aside>
      )}

      {/* Foldable / Unfolded Split 2-Pane Right Dock (600px–1023px) */}
      {foldableSplitOpen && (
        <aside
          data-testid="personal-foldable-action-pane"
          className="hidden min-[600px]:flex lg:hidden w-[276px] shrink-0 bg-[#0B0F17] border-l border-[#1E2636] flex-col min-h-0"
        >
          <div className="h-9 px-2.5 border-b border-[#1E2636] flex items-center justify-between shrink-0">
            <span className="text-[11px] font-semibold text-gold truncate">{symbol} · 2-Panel Kokpit</span>
            {onToggleFoldableSplit && (
              <button
                type="button"
                onClick={onToggleFoldableSplit}
                title="Bölünmüş Paneli Gizle"
                className="w-6 h-6 rounded hover:bg-[#151C26] text-muted hover:text-ink flex items-center justify-center"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
          {renderDockContent()}
        </aside>
      )}

      {/* Mobile Bottom Sheet (< sm) / Foldable Slide-Over (sm..lg) */}
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          className="fixed inset-0 z-50 lg:hidden bg-black/65 backdrop-blur-[2px] flex items-end sm:items-stretch justify-end pt-[var(--qe-safe-top)]"
        >
          <aside
            data-testid="personal-mobile-action-sheet"
            onClick={(e) => e.stopPropagation()}
            className="w-full sm:w-[min(360px,92vw)] max-h-[88dvh] sm:max-h-none sm:h-full rounded-t-2xl sm:rounded-none bg-[#0B0F17] border-t sm:border-t-0 sm:border-l border-[#253044] sm:border-[#1E2636] flex flex-col shadow-2xl pb-[var(--qe-safe-bottom)]"
          >
            <div className="sm:hidden w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />
            <div className="h-11 px-3.5 border-b border-[#1E2636] flex items-center justify-between shrink-0">
              <span className="text-xs font-semibold text-gold">
                {symbol} · {mobileInitialFocus === "ai" ? "AI Karar & Analiz" : "Hızlı İşlem Bileti"}
              </span>
              <button
                type="button"
                onClick={onCloseMobile}
                className="p-1.5 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            {renderDockContent()}
          </aside>
        </div>
      )}
    </>
  );
}
