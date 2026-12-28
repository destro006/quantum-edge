"use client";

import { AdminOnly } from "@/components/auth/AuthProvider";
import { useEffect, useMemo, useState } from "react";
import { LocaleNumberInput } from "@/lib/num";
import Link from "next/link";
import {
  ArrowDown,
  ArrowUp,
  Bell,
  Brain,
  Briefcase,
  FlaskConical,
  ListTree,
  Lock,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Settings,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import {
  AiInstantExecutionBlock,
  type AiExecutionOutcome,
} from "@/components/AiInstantExecutionBlock";
import { AIAutopilotDock } from "@/components/autopilot/AIAutopilotDock";
import { MT5LotPicker, useSizeDisplayMode } from "@/components/MT5LotPicker";
import {
  normalizeOrderLevelsForDirection,
  type EditableOrderLevels,
} from "@/components/personal/PersonalActionDock";
import { TradeRiskWarningBanner } from "@/components/TradeRiskWarningBanner";
import { buildWorkspaceHref, saveSharedPairContext } from "@/components/WorkspaceSwitcher";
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
  PersonalInstrument,
  PersonalPaperSummary,
  PersonalSignalsResponse,
  PersonalStrategyParams,
} from "@/lib/personalApi";
import { useBudgetPrefill } from "@/lib/memberPrefs";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";

const DEFAULT_HUB_STRATEGY_PARAMS: PersonalStrategyParams = {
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

export type FoldableHubTab = "trade" | "autopilot" | "ai" | "pairs" | "quick";

export function PersonalFoldableHub({
  symbol,
  config,
  signalData,
  instruments,
  allPairs,
  liveTicks,
  curPrice,
  bid,
  ask,
  lotSize,
  tradeAmountUsd,
  mt5MarginLeverage = 200,
  ordering,
  levels,
  levelSyncMode = "live",
  paperSummary,
  openTradesCount,
  testRunning,
  onLotChange,
  onTradeAmountUsdChange,
  onMt5MarginLeverageChange,
  onLevelsChange,
  onLevelSyncModeChange,
  onSelectSymbol,
  onTogglePair,
  onRemovePair,
  onReorderPairs,
  onQuickOrder,
  onUpdateConfig,
  onResetPaper,
  onRunTest,
  onOpenDrawer,
  onOpenBuySellModal,
}: {
  symbol: string;
  config: PersonalConfig;
  signalData: PersonalSignalsResponse | null;
  instruments: PersonalInstrument[];
  allPairs: { symbol: string; display_name: string; asset_class: string }[];
  liveTicks: Record<string, { price: number; bid?: number; ask?: number; change_24h_pct?: number }>;
  curPrice?: number;
  bid?: number;
  ask?: number;
  lotSize: number;
  tradeAmountUsd?: number;
  mt5MarginLeverage?: Mt5MarginLeverage;
  ordering: boolean;
  levels: EditableOrderLevels | null;
  levelSyncMode?: "live" | "locked";
  paperSummary?: PersonalPaperSummary;
  openTradesCount: number;
  testRunning: boolean;
  onLotChange: (nextLot: number) => void;
  onTradeAmountUsdChange?: (nextUsd: number) => void;
  onMt5MarginLeverageChange?: (nextLev: Mt5MarginLeverage) => void;
  onLevelsChange: (lv: EditableOrderLevels | null) => void;
  onLevelSyncModeChange?: (mode: "live" | "locked") => void;
  onSelectSymbol: (sym: string) => void;
  onTogglePair: (sym: string) => void;
  onRemovePair: (sym: string) => void;
  onReorderPairs: (next: string[]) => void;
  onQuickOrder: (
    dir: "BUY" | "SELL",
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
  onResetPaper: (newBal?: number) => void;
  onRunTest: () => void;
  onOpenDrawer: (tab: "strategy" | "trades" | "settings", subTab?: "positions" | "accounts") => void;
  onOpenBuySellModal: () => void;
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
  const [hubTab, setHubTab] = useState<FoldableHubTab>("trade");
  useEffect(() => {
    const onOpenAp = (ev: Event) => {
      const sc = (ev as CustomEvent<{ scope?: string }>).detail?.scope;
      if (!sc || sc === "PERSONAL") setHubTab("autopilot");
    };
    window.addEventListener("qe:open-ai-autopilot-tab", onOpenAp);
    return () => window.removeEventListener("qe:open-ai-autopilot-tab", onOpenAp);
  }, []);
  const [budgetUsd, setBudgetUsd] = useState<number>(
    config.order_budget_usd ?? paperSummary?.current_balance_usd ?? 100
  );
  const [riskPct, setRiskPct] = useState<number>(config.risk_pct || 1.0);
  const [leverage, setLeverage] = useState<number>(config.max_leverage || 3);
  const [activeSide, setActiveSide] = useState<"BUY" | "SELL">("BUY");
  const [paperBalText, setPaperBalText] = useState<string>(
    String(paperSummary?.starting_balance_usd ?? config.paper_starting_balance_usd ?? config.order_budget_usd ?? 100)
  );
  const [paperBalFocused, setPaperBalFocused] = useState<boolean>(false);
  const [pairSearch, setPairSearch] = useState("");
  const [pickerOpen, setPickerOpen] = useState(false);
  const [cooldownMin, setCooldownMin] = useState<number>(45);

  useEffect(() => {
    setBudgetUsd(config.order_budget_usd ?? paperSummary?.current_balance_usd ?? 100);
    setRiskPct(config.risk_pct || 1.0);
    setLeverage(config.max_leverage || 3);
  }, [config.order_budget_usd, config.risk_pct, config.max_leverage, paperSummary?.current_balance_usd]);

  useEffect(() => {
    if (!paperBalFocused) {
      setPaperBalText(
        String(paperSummary?.starting_balance_usd ?? config.paper_starting_balance_usd ?? config.order_budget_usd ?? 100)
      );
    }
  }, [paperSummary?.starting_balance_usd, config.paper_starting_balance_usd, config.order_budget_usd, paperBalFocused]);

  useEffect(() => {
    try {
      const bridge = (window as unknown as { QuantumAndroid?: { getAlertCooldownMinutes?: () => number } })
        .QuantumAndroid;
      if (bridge && typeof bridge.getAlertCooldownMinutes === "function") {
        setCooldownMin(bridge.getAlertCooldownMinutes());
      } else {
        const saved = Number(window.localStorage.getItem("qe_alert_cooldown_min") || 45);
        if (Number.isFinite(saved)) setCooldownMin(saved);
      }
    } catch {
      // ignore
    }
  }, []);

  const dec = isFiniteNum(signalData?.decimals) ? signalData!.decimals : 2;
  const latestAtr = isFiniteNum(signalData?.overlays?.latest_atr) ? signalData!.overlays.latest_atr! : 0;
  const activeSig = signalData?.active_signal;
  const rawBasePrice = curPrice ?? signalData?.tick?.price ?? 0;
  const basePrice = isFiniteNum(rawBasePrice) ? rawBasePrice : 0;
  const rawMarketEntry = activeSide === "BUY" ? ask ?? basePrice : bid ?? basePrice;
  const liveMarketEntry = isFiniteNum(rawMarketEntry) ? rawMarketEntry : basePrice;
  const ai = signalData?.ai_insight;
  const aiMode = Boolean(config.buy_sell_ai_mode);

  const computeSyncedLevels = (side: "BUY" | "SELL", refPrice: number): EditableOrderLevels | null => {
    if (!isFiniteNum(refPrice) || refPrice <= 0) return null;
    const sp = { ...DEFAULT_HUB_STRATEGY_PARAMS, ...(config.strategy_params || {}) };
    let slDist = latestAtr > 0 ? latestAtr * (Number(sp.sl_atr_mult) || 1.35) : refPrice * 0.0022;
    if (activeSig && activeSig.entry_price > 0 && activeSig.sl_price > 0) {
      const sigDist = Math.abs(activeSig.entry_price - activeSig.sl_price);
      const maxCap = latestAtr > 0 ? latestAtr * 3.0 : refPrice * 0.012;
      slDist = Math.min(Math.max(sigDist, refPrice * 0.0006), maxCap);
    }
    const tp1Dist = slDist * (Number(sp.tp1_rr_mult) || 1.65);
    const tp2Dist = slDist * Math.max(Number(sp.min_rr) || 1.65, Number(sp.tp2_rr_mult) || 2.75);
    const ep = Number(refPrice.toFixed(dec));
    return side === "BUY"
      ? {
          entry: ep,
          sl: Number(Math.max(0.00001, ep - slDist).toFixed(dec)),
          tp1: Number((ep + tp1Dist).toFixed(dec)),
          tp2: Number((ep + tp2Dist).toFixed(dec)),
        }
      : {
          entry: ep,
          sl: Number((ep + slDist).toFixed(dec)),
          tp1: Number(Math.max(0.00001, ep - tp1Dist).toFixed(dec)),
          tp2: Number(Math.max(0.00001, ep - tp2Dist).toFixed(dec)),
        };
  };

  useEffect(() => {
    if (levelSyncMode !== "live" || liveMarketEntry <= 0) return;
    const next = computeSyncedLevels(activeSide, liveMarketEntry);
    if (
      next &&
      (!levels ||
        levels.entry !== next.entry ||
        levels.sl !== next.sl ||
        levels.tp1 !== next.tp1 ||
        levels.tp2 !== next.tp2)
    ) {
      onLevelsChange(next);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [symbol, activeSig?.id, liveMarketEntry, activeSide, levelSyncMode, latestAtr]);

  const effectiveEntry = Math.max(liveMarketEntry || levels?.entry || basePrice, 1e-6);
  const activeNormLevels = useMemo(
    () => normalizeOrderLevelsForDirection(activeSide, levels, effectiveEntry, dec, latestAtr),
    [activeSide, levels, effectiveEntry, dec, latestAtr]
  );

  const simAccountEquity =
    paperSummary?.equity_usd ?? paperSummary?.current_balance_usd ?? config.paper_starting_balance_usd ?? 100;
  const accountBalance = Math.max(1, budgetUsd || simAccountEquity || 100);
  const usedMarginUsd = paperSummary?.used_margin_usd ?? 0;

  const usdSizing = useMemo(
    () => usdBudgetToLotsAndUnits(symbol, activeTradeUsd, effectiveEntry, leverage),
    [symbol, activeTradeUsd, effectiveEntry, leverage]
  );
  const effectiveLotForCalc = isLotMode ? lotSize : usdSizing.lotSize;

  const metrics = useMemo(
    () =>
      computeLiveLotOrderMetrics({
        symbol,
        direction: activeSide,
        lotSize: effectiveLotForCalc,
        entryPrice: effectiveEntry,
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
      effectiveEntry,
      activeNormLevels.sl,
      activeNormLevels.tp1,
      activeNormLevels.tp2,
      accountBalance,
      leverage,
      mt5MarginLeverage,
      dec,
    ]
  );

  const liveRsi = useMemo(() => {
    const baseRsi = signalData?.overlays?.latest_rsi ?? 50;
    const snapEntry = ai?.recommended_entry || basePrice || 1;
    const atrUnit = Math.max(latestAtr, snapEntry * 0.0018, 1e-6);
    const move = basePrice > 0 ? (basePrice - snapEntry) / atrUnit : 0;
    return Number(Math.max(4, Math.min(96, baseRsi + move * 3.2)).toFixed(1));
  }, [signalData?.overlays?.latest_rsi, ai?.recommended_entry, basePrice, latestAtr]);

  const warnings = useMemo(
    () =>
      evaluatePreTradeDangers({
        symbol,
        selectedSide: activeSide,
        lotSize: effectiveLotForCalc,
        entryPrice: effectiveEntry,
        stopLoss: activeNormLevels.sl,
        tp1Price: activeNormLevels.tp1,
        tp2Price: activeNormLevels.tp2,
        balanceUsd: accountBalance,
        usedMarginUsd,
        cryptoLeverage: leverage,
        mt5MarginLeverage,
        aiBias: ai?.bias ?? null,
        aiConfidencePct: ai?.confidence_pct ?? null,
        riskSpreadScore: ai?.pillars?.risk_spread ?? null,
        costErosionPct: ai?.cost_erosion_pct ?? null,
        liveRsi,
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
      effectiveEntry,
      activeNormLevels.sl,
      activeNormLevels.tp1,
      activeNormLevels.tp2,
      accountBalance,
      usedMarginUsd,
      leverage,
      mt5MarginLeverage,
      ai,
      liveRsi,
      signalData?.overlays?.latest_trend,
    ]
  );

  const movePair = (sym: string, delta: -1 | 1) => {
    const order = instruments.map((i) => i.symbol);
    const idx = order.indexOf(sym);
    const target = idx + delta;
    if (idx < 0 || target < 0 || target >= order.length) return;
    const next = [...order];
    const [item] = next.splice(idx, 1);
    next.splice(target, 0, item);
    onReorderPairs(next);
  };

  const applyCooldown = (mins: number) => {
    setCooldownMin(mins);
    try {
      window.localStorage.setItem("qe_alert_cooldown_min", String(mins));
      const bridge = (window as unknown as {
        QuantumAndroid?: { setAlertCooldownMinutes?: (m: number) => void };
      }).QuantumAndroid;
      bridge?.setAlertCooldownMinutes?.(mins);
    } catch {
      // ignore
    }
  };

  const levBadgeStr = lotSpec.assetClass === "CRYPTO" ? `${leverage}x` : `1:${mt5MarginLeverage}`;

  return (
    <aside
      data-testid="foldable-magic-control-hub"
      className="w-[37%] min-w-[292px] max-w-[388px] shrink-0 bg-[#0B0F17] border-l border-[#1E2636] flex flex-col min-h-0 select-none"
    >
      {/* 5-Tab Ergonomic Foldable Switcher */}
      <div className="h-11 px-1.5 bg-[#090D14] border-b border-[#1E2636] grid grid-cols-5 gap-1 items-center shrink-0">
        {(
          [
            { id: "trade" as const, label: "İşlem", icon: Zap },
            { id: "autopilot" as const, label: "AI İşlem", icon: Sparkles },
            { id: "ai" as const, label: "Analiz", icon: Brain },
            { id: "pairs" as const, label: "Parite", icon: ListTree },
            { id: "quick" as const, label: "Ayar", icon: Settings },
          ] as const
        ).map((t) => {
          const Icon = t.icon;
          const active = hubTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              data-testid={`foldable-hub-tab-${t.id}`}
              onClick={() => {
                setHubTab(t.id);
                if (t.id === "ai" && !config.ai_support_enabled) {
                  onUpdateConfig({ ai_support_enabled: true });
                }
              }}
              className={`h-8.5 py-1.5 rounded-lg border text-[11px] font-semibold inline-flex items-center justify-center gap-1 whitespace-nowrap transition-colors ${
                active
                  ? "bg-[#151C28] border-gold/60 text-gold"
                  : "bg-transparent border-transparent text-muted hover:text-ink"
              }`}
            >
              <Icon className="w-3.5 h-3.5 shrink-0" />
              <span>{t.label}</span>
            </button>
          );
        })}
      </div>

      {/* TAB CONTENT */}
      <div className="flex-1 overflow-y-auto p-3 space-y-2.5 text-xs">
        {hubTab === "autopilot" && (
          <AIAutopilotDock
            scope="PERSONAL"
            symbol={symbol}
            timeframe={config.default_timeframe || "5m"}
            onConnectBroker={() => onOpenDrawer("trades", "accounts")}
          />
        )}
        {hubTab === "trade" && (
          <>
            {/* Pre-Trade Danger Shield directly above BUY / SELL */}
            <TradeRiskWarningBanner
              symbol={symbol}
              warnings={warnings}
              onApplySafeLot={(safeLot) => onLotChange(safeLot)}
            />

            {/* 1-Tap BUY / SELL Execution Buttons */}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                data-testid="foldable-buy-btn"
                disabled={ordering}
                onMouseEnter={() => setActiveSide("BUY")}
                onFocus={() => setActiveSide("BUY")}
                onClick={() => {
                  setActiveSide("BUY");
                  const refPx = ask ?? basePrice;
                  const norm = normalizeOrderLevelsForDirection(
                    "BUY",
                    levelSyncMode === "live" ? computeSyncedLevels("BUY", refPx) : levels,
                    refPx,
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
                className={`h-12 rounded-xl bg-long/20 hover:bg-long/30 border text-long font-bold flex flex-col items-center justify-center leading-tight disabled:opacity-50 ${
                  activeSide === "BUY" ? "border-long ring-1 ring-long/60" : "border-long/65"
                }`}
              >
                <span className="text-xs">🟢 BUY {isFiniteNum(ask ?? basePrice) && (ask ?? basePrice) > 0 ? fmtFixed(ask ?? basePrice, dec, "") : ""}</span>
                <span className="text-[10px] font-mono text-ink">
                  {isLotMode ? formatLotLabel(symbol, lotSize) : formatUsdAmount(activeTradeUsd)} · {levBadgeStr}
                </span>
              </button>

              <button
                type="button"
                data-testid="foldable-sell-btn"
                disabled={ordering}
                onMouseEnter={() => setActiveSide("SELL")}
                onFocus={() => setActiveSide("SELL")}
                onClick={() => {
                  setActiveSide("SELL");
                  const refPx = bid ?? basePrice;
                  const norm = normalizeOrderLevelsForDirection(
                    "SELL",
                    levelSyncMode === "live" ? computeSyncedLevels("SELL", refPx) : levels,
                    refPx,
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
                className={`h-12 rounded-xl bg-short/20 hover:bg-short/30 border text-short font-bold flex flex-col items-center justify-center leading-tight disabled:opacity-50 ${
                  activeSide === "SELL" ? "border-short ring-1 ring-short/60" : "border-short/65"
                }`}
              >
                <span className="text-xs">🔴 SELL {isFiniteNum(bid ?? basePrice) && (bid ?? basePrice) > 0 ? fmtFixed(bid ?? basePrice, dec, "") : ""}</span>
                <span className="text-[10px] font-mono text-ink">
                  {isLotMode ? formatLotLabel(symbol, lotSize) : formatUsdAmount(activeTradeUsd)} · {levBadgeStr}
                </span>
              </button>
            </div>

            {/* Universal Dollar ($ USD) Default & Optional MT5 Lot Picker */}
            <MT5LotPicker
              symbol={symbol}
              lotSize={lotSize}
              tradeAmountUsd={activeTradeUsd}
              entryPrice={effectiveEntry}
              stopLoss={activeNormLevels.sl}
              budgetUsd={budgetUsd}
              riskPct={riskPct}
              cryptoLeverage={leverage}
              mt5MarginLeverage={mt5MarginLeverage}
              compact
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

            {/* ✨ AI ile Devam Et + BUY/SELL Presets */}
            <div className="p-2.5 rounded-xl bg-[#0F141C] border border-[#1E2636] space-y-2">
              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  data-testid="foldable-ai-continue-toggle"
                  onClick={() =>
                    onUpdateConfig({
                      show_buy_sell_signals: true,
                      buy_sell_ai_mode: !aiMode,
                      ai_support_enabled: !aiMode ? true : config.ai_support_enabled,
                    })
                  }
                  className={`flex-1 h-8.5 py-1 px-2.5 rounded-lg border text-[11px] font-bold inline-flex items-center justify-center gap-1.5 transition-all ${
                    aiMode
                      ? "bg-emerald-500/20 border-emerald-400/70 text-emerald-300 shadow-[0_0_14px_rgba(16,185,129,0.2)]"
                      : "bg-indigo-500/15 border-indigo-400/45 text-indigo-200 hover:bg-indigo-500/25"
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5 text-gold shrink-0" />
                  <span>{aiMode ? "✨ AI BUY/SELL Aktif" : "✨ AI ile Devam Et"}</span>
                </button>
                <button
                  type="button"
                  onClick={onOpenBuySellModal}
                  className="h-8.5 py-1 px-2.5 rounded-lg bg-[#080B0F] border border-[#243044] text-[11px] font-semibold text-gold whitespace-nowrap"
                >
                  Ayar
                </button>
              </div>

              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    ["SCALP", "Scalp"],
                    ["BALANCED", "Dengeli"],
                    ["TREND", "Trend"],
                  ] as const
                ).map(([pKey, pLbl]) => {
                  const isAct = !aiMode && (config.buy_sell_settings?.preset ?? "BALANCED") === pKey;
                  return (
                    <button
                      key={pKey}
                      type="button"
                      onClick={() =>
                        onUpdateConfig({
                          show_buy_sell_signals: true,
                          buy_sell_ai_mode: false,
                          buy_sell_settings: {
                            ...(config.buy_sell_settings ?? {
                              preset: pKey,
                              supertrend_period: 10,
                              supertrend_mult: 3.0,
                              ema_filter_period: 21,
                              noise_guard_enabled: true,
                              adx_min_threshold: 18,
                              min_signal_gap_bars: 8,
                              sl_atr_mult: 1.35,
                              tp1_rr_mult: 1.65,
                              tp2_rr_mult: 2.75,
                            }),
                            preset: pKey,
                            apply_preset_defaults: true,
                          },
                        })
                      }
                      className={`h-7 rounded-md border text-[10px] font-semibold ${
                        isAct
                          ? "bg-gold/15 border-gold/60 text-gold"
                          : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
                      }`}
                    >
                      {pLbl}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Live Levels + Tick-by-Tick Telemetry */}
            <div className="p-2.5 rounded-xl bg-[#0F141C] border border-[#1E2636] space-y-2">
              <div className="flex items-center justify-between">
                <button
                  type="button"
                  onClick={() =>
                    levelSyncMode === "live"
                      ? onLevelSyncModeChange?.("locked")
                      : (() => {
                          onLevelSyncModeChange?.("live");
                          const n = computeSyncedLevels(activeSide, liveMarketEntry || basePrice);
                          if (n) onLevelsChange(n);
                        })()
                  }
                  className={`px-2 py-0.5 rounded-full border text-[10px] font-semibold inline-flex items-center gap-1 ${
                    levelSyncMode === "live"
                      ? "bg-emerald-500/15 border-emerald-400/55 text-emerald-300"
                      : "bg-amber-500/15 border-amber-400/55 text-amber-200"
                  }`}
                >
                  {levelSyncMode === "live" ? (
                    <>
                      <RefreshCw className="w-2.5 h-2.5" />
                      <span>🔄 Canlı Senkron</span>
                    </>
                  ) : (
                    <>
                      <Lock className="w-2.5 h-2.5" />
                      <span>🔒 Manuel Kilit</span>
                    </>
                  )}
                </button>
                {levelSyncMode === "locked" && (
                  <button
                    type="button"
                    onClick={() => {
                      onLevelSyncModeChange?.("live");
                      const n = computeSyncedLevels(activeSide, liveMarketEntry || basePrice);
                      if (n) onLevelsChange(n);
                    }}
                    className="text-[10px] text-gold hover:underline"
                  >
                    ↺ Canlıya Dön
                  </button>
                )}
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <label className="space-y-0.5">
                  <span className="text-[10px] text-muted block">Giriş</span>
                  <LocaleNumberInput
                    value={activeNormLevels.entry}
                    onValueChange={(v) => {
                      if (v > 0) {
                        onLevelSyncModeChange?.("locked");
                        onLevelsChange({ ...activeNormLevels, entry: v });
                      }
                    }}
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-[#1E2636] font-mono text-[11px] text-ink tabular-nums"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-short block">SL</span>
                  <LocaleNumberInput
                    value={activeNormLevels.sl}
                    onValueChange={(v) => {
                      if (v > 0) {
                        onLevelSyncModeChange?.("locked");
                        onLevelsChange({ ...activeNormLevels, sl: v });
                      }
                    }}
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-short/35 font-mono text-[11px] text-short tabular-nums"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-long block">TP1</span>
                  <LocaleNumberInput
                    value={activeNormLevels.tp1}
                    onValueChange={(v) => {
                      if (v > 0) {
                        onLevelSyncModeChange?.("locked");
                        onLevelsChange({ ...activeNormLevels, tp1: v });
                      }
                    }}
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/35 font-mono text-[11px] text-long tabular-nums"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-long block">TP2</span>
                  <LocaleNumberInput
                    value={activeNormLevels.tp2}
                    onValueChange={(v) => {
                      if (v > 0) {
                        onLevelSyncModeChange?.("locked");
                        onLevelsChange({ ...activeNormLevels, tp2: v });
                      }
                    }}
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/35 font-mono text-[11px] text-long tabular-nums"
                  />
                </label>
              </div>

              <div className="p-2 rounded-lg bg-[#080B0F] border border-[#1A2230] grid grid-cols-3 gap-1 font-mono text-[10px] tabular-nums">
                <div>
                  <span className="text-muted block">Hedef / Risk</span>
                  <span className="text-long font-bold">
                    {(metrics.expectedProfitUsd ?? 0) >= 0 ? "+" : ""}${fmtFixed(metrics.expectedProfitUsd, 2, "0.00")}
                  </span>
                  <span className="text-short block">-${fmtFixed(metrics.riskUsd, 2, "0.00")}</span>
                </div>
                <div>
                  <span className="text-muted block">Teminat</span>
                  <span className="text-ink font-semibold">${fmtFixed(metrics.marginUsedUsd, 2, "0.00")}</span>
                  <span className="text-muted block text-[9px]">Lik: {metrics.estLiqPrice}</span>
                </div>
                <div>
                  <span className="text-muted block">R:R · ROE</span>
                  <span className="text-gold font-bold">
                    1:{fmtFixed(metrics.rr, 2, "0.00")}
                  </span>
                  <span className="text-long block">
                    {(metrics.netRoePct ?? 0) >= 0 ? "+" : ""}
                    {fmtFixed(metrics.netRoePct, 1, "0.0")}%
                  </span>
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onOpenDrawer("trades", "positions")}
              className="w-full h-9 rounded-xl bg-[#111824] hover:bg-[#172132] border border-[#253248] text-ink font-semibold inline-flex items-center justify-between px-3"
            >
              <span className="inline-flex items-center gap-1.5">
                <Briefcase className="w-3.5 h-3.5 text-gold" />
                <span>Açık İşlemler &amp; K/Z Geçmişi</span>
              </span>
              <span className="font-mono text-gold">({openTradesCount})</span>
            </button>
          </>
        )}

        {hubTab === "ai" && (
          <div className="space-y-2.5">
            {ai ? (
              <>
                <div className="p-2.5 rounded-xl bg-[#0F141C] border border-indigo-400/40 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`px-2.5 py-0.5 rounded-full text-[11px] font-mono font-bold border ${
                        ai.bias === "BUY" || ai.bias === "AL"
                          ? "bg-long/15 border-long/50 text-long"
                          : ai.bias === "SELL" || ai.bias === "SAT"
                            ? "bg-short/15 border-short/50 text-short"
                            : "bg-[#151C26] border-[#2C3A52] text-gold"
                      }`}
                    >
                      {ai.bias === "AL" ? "BUY" : ai.bias === "SAT" ? "SELL" : ai.bias}
                    </span>
                    <span className="font-mono text-xs font-bold text-ink tabular-nums">
                      Güven %{ai.confidence_pct} · RSI {liveRsi}
                    </span>
                  </div>

                  {/* MTF Alignment Matrix */}
                  {ai.mtf_matrix && ai.mtf_matrix.length > 0 && (
                    <div className="grid grid-cols-5 gap-1 pt-0.5">
                      {ai.mtf_matrix.map((m) => (
                        <div
                          key={m.tf}
                          className={`py-1 rounded-md border text-center font-mono text-[10px] ${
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

                  {/* Regime & Cost Summary */}
                  <div className="grid grid-cols-3 gap-1.5 p-2 rounded-lg bg-[#080B0F] border border-[#1A2230] font-mono text-[10px] tabular-nums">
                    <div>
                      <span className="text-muted block">Rejim</span>
                      <span className="text-gold font-semibold">{ai.regime_label_tr ?? "Dengeli"}</span>
                    </div>
                    <div>
                      <span className="text-muted block">R:R Oranı</span>
                      <span className="text-ink font-semibold">1:{ai.rr_ratio}</span>
                    </div>
                    <div>
                      <span className="text-muted block">Maliyet/TP1</span>
                      <span className="text-ink">%{ai.cost_erosion_pct}</span>
                    </div>
                  </div>

                  {(ai.news_catalyst || ai.causal_chain_tr || ai.shockwave_active || ai.priced_in) && (
                    <div
                      data-testid="foldable-news-catalyst-strip"
                      className={`p-2 rounded-lg border space-y-1 text-[10px] leading-snug ${
                        ai.shockwave_active
                          ? "bg-short/10 border-short/45"
                          : ai.priced_in
                            ? "bg-amber-500/10 border-amber-400/45"
                            : "bg-[#080C14] border-[#1D283A]"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1">
                        <span className="inline-flex items-center gap-1 font-mono font-bold text-[#38BDF8]">
                          <span>
                            {ai.news_catalyst?.source_type === "X_TWEET" ? "𝕏 Canlı Tweet" : "𝕏 / Makro Özeti"}
                          </span>
                          {ai.news_catalyst && (
                            <span className="text-muted font-normal">
                              · {ai.news_catalyst.source_handle || ai.news_catalyst.source_name} (🎯 %
                              {ai.news_catalyst.reliability_pct})
                            </span>
                          )}
                        </span>
                        <div className="flex items-center gap-1">
                          {ai.shockwave_active && (
                            <span className="px-1.5 py-0.2 rounded bg-short/20 border border-short/45 text-[9px] font-mono font-bold text-short">
                              🚨 Şok Dalga
                            </span>
                          )}
                          {ai.priced_in && (
                            <span className="px-1.5 py-0.2 rounded bg-amber-500/20 border border-amber-400/45 text-[9px] font-mono font-bold text-amber-300">
                              ⚠️ Fiyatlandı
                            </span>
                          )}
                        </div>
                      </div>
                      {ai.news_catalyst?.title_tr && (
                        <div className="text-ink font-medium">{ai.news_catalyst.title_tr}</div>
                      )}
                      {(ai.causal_chain_tr || ai.news_catalyst?.causal_chain_tr) && (
                        <div className="text-muted">
                          🧭 {ai.causal_chain_tr || ai.news_catalyst?.causal_chain_tr}
                        </div>
                      )}
                    </div>
                  )}

                  <div className="space-y-1 text-[11px]">
                    <div className="font-semibold text-gold">{ai.headline_tr}</div>
                    <p className="text-muted leading-relaxed">{ai.explanation_tr}</p>
                    <div className="pt-1 flex items-center justify-between font-mono text-[10px] text-ink tabular-nums">
                      <span>Destek: {ai.support_level}</span>
                      <span>Direnç: {ai.resistance_level}</span>
                    </div>
                  </div>

                  {ai.buy_trigger_tr && (
                    <div className="p-2 rounded-lg bg-[#080B0F] border border-[#1E2636] space-y-1 text-[10px] leading-snug">
                      <div className="text-long">● {ai.buy_trigger_tr}</div>
                      {ai.sell_trigger_tr && <div className="text-short">● {ai.sell_trigger_tr}</div>}
                    </div>
                  )}

                  <AiInstantExecutionBlock
                    workspace="PERSONAL"
                    symbol={symbol}
                    timeframe={signalData?.timeframe ?? config.default_timeframe}
                    decimals={dec}
                    aiBias={ai.bias}
                    aiConfidencePct={ai.confidence_pct}
                    aiRefEntry={Number(ai.recommended_entry) || basePrice}
                    aiSl={Number(ai.recommended_sl) || basePrice}
                    aiTp1={Number(ai.recommended_tp1) || basePrice}
                    aiTp2={Number(ai.recommended_tp2) || basePrice}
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
                    riskSpreadScore={Number(ai.pillars?.risk_spread) || 50}
                    costErosionPct={ai.cost_erosion_pct}
                    liveRsi={liveRsi}
                    pricedIn={Boolean(ai.priced_in)}
                    pricedInNoteTr={ai.priced_in_note_tr}
                    shockwaveActive={Boolean(ai.shockwave_active)}
                    shockwaveNoteTr={ai.shockwave_note_tr}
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
                      setHubTab("trade");
                    }}
                    onConnectBroker={() => onOpenDrawer("trades", "accounts")}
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

                  <div className="grid grid-cols-1 gap-1.5 pt-0.5">
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateConfig({
                          show_buy_sell_signals: true,
                          buy_sell_ai_mode: !aiMode,
                        })
                      }
                      className={`w-full h-8 rounded-lg border text-[11px] font-semibold inline-flex items-center justify-center gap-1.5 ${
                        aiMode
                          ? "bg-emerald-500/20 border-emerald-400/60 text-emerald-300"
                          : "bg-[#080B0F] border-[#253044] text-gold hover:border-gold/50"
                      }`}
                    >
                      <span>{aiMode ? "✓ AI BUY/SELL Grafikte Aktif" : "🤖 AI BUY/SELL Sinyallerini Grafiğe Yansıt"}</span>
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <div className="p-4 rounded-xl bg-[#0F141C] border border-[#1E2636] text-center text-muted">
                AI analiz verisi yükleniyor...
              </div>
            )}
          </div>
        )}

        {hubTab === "pairs" && (
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-gold">
                Aktif Pariteler ({instruments.length})
              </span>
              <button
                type="button"
                onClick={() => setPickerOpen((v) => !v)}
                className="h-7 px-2.5 rounded-lg bg-gold/15 border border-gold/50 text-[11px] font-semibold text-gold inline-flex items-center gap-1"
              >
                {pickerOpen ? <X className="w-3 h-3" /> : <Plus className="w-3 h-3" />}
                <span>{pickerOpen ? "Kapat" : "Parite Ekle"}</span>
              </button>
            </div>

            {pickerOpen && (
              <div className="p-2 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-2">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-muted absolute left-2 top-1/2 -translate-y-1/2" />
                  <input
                    value={pairSearch}
                    onChange={(e) => setPairSearch(e.target.value)}
                    placeholder="Parite ara (XAU, SOL, EUR...)"
                    className="w-full h-7 pl-7 pr-2 rounded-md bg-[#0F141C] border border-[#243044] text-[11px] text-ink outline-none"
                  />
                </div>
                <div className="max-h-[160px] overflow-y-auto grid grid-cols-2 gap-1">
                  {allPairs
                    .filter(
                      (p) =>
                        !pairSearch.trim() ||
                        p.symbol.toLowerCase().includes(pairSearch.toLowerCase()) ||
                        p.display_name.toLowerCase().includes(pairSearch.toLowerCase())
                    )
                    .map((p) => {
                      const inList = config.enabled_pairs.includes(p.symbol);
                      return (
                        <button
                          key={p.symbol}
                          type="button"
                          onClick={() => onTogglePair(p.symbol)}
                          className={`px-2 py-1.5 rounded-md border text-left font-mono text-[11px] flex items-center justify-between ${
                            inList
                              ? "bg-[#141C28] border-long/45 text-ink"
                              : "bg-[#0F141C] border-[#1E2636] text-muted"
                          }`}
                        >
                          <span className="truncate">{p.symbol}</span>
                          <span className={inList ? "text-long font-bold" : "text-gold"}>
                            {inList ? "✓" : "+"}
                          </span>
                        </button>
                      );
                    })}
                </div>
              </div>
            )}

            <div className="space-y-1.5">
              {instruments.map((inst, idx) => {
                const tk = liveTicks[inst.symbol];
                const px = tk?.price ?? inst.price;
                const chg = tk?.change_24h_pct ?? inst.daily_change_pct ?? 0;
                const biasRaw = inst.trend_bias ?? "İZLE";
                const bias = biasRaw === "AL" ? "BUY" : biasRaw === "SAT" ? "SELL" : biasRaw;
                const active = inst.symbol === symbol;
                return (
                  <div
                    key={inst.symbol}
                    onClick={() => onSelectSymbol(inst.symbol)}
                    className={`p-2 rounded-xl border cursor-pointer flex items-center justify-between gap-2 ${
                      active
                        ? "bg-[#141C28] border-gold/70"
                        : "bg-[#0F141C] border-[#1E2636] hover:border-[#2C3A52]"
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className={`font-mono text-xs font-bold ${active ? "text-gold" : "text-ink"}`}>
                          {inst.symbol}
                        </span>
                        <span
                          className={`px-1.5 py-0.2 rounded text-[9px] font-mono font-bold border ${
                            bias === "BUY"
                              ? "bg-long/15 border-long/40 text-long"
                              : bias === "SELL"
                                ? "bg-short/15 border-short/40 text-short"
                                : "bg-[#151C26] border-[#253044] text-muted"
                          }`}
                        >
                          {bias}
                        </span>
                      </div>
                      <div className="font-mono text-[11px] tabular-nums text-ink mt-0.5">
                        {isFiniteNum(px) ? fmtFixed(px, inst.decimals) : "—"}{" "}
                        <span className={(isFiniteNum(chg) ? chg : 0) >= 0 ? "text-long text-[10px]" : "text-short text-[10px]"}>
                          ({(isFiniteNum(chg) ? chg : 0) >= 0 ? "+" : ""}
                          {fmtFixed(chg, 2, "0.00")}%)
                        </span>
                      </div>
                    </div>

                    <div className="flex items-center gap-0.5 shrink-0" onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        disabled={idx === 0}
                        onClick={() => movePair(inst.symbol, -1)}
                        className="p-1 rounded hover:bg-[#1A2436] text-muted hover:text-gold disabled:opacity-25"
                        aria-label="Yukarı"
                      >
                        <ArrowUp className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={idx === instruments.length - 1}
                        onClick={() => movePair(inst.symbol, 1)}
                        className="p-1 rounded hover:bg-[#1A2436] text-muted hover:text-gold disabled:opacity-25"
                        aria-label="Aşağı"
                      >
                        <ArrowDown className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onRemovePair(inst.symbol)}
                        className="p-1 rounded hover:bg-short/15 text-muted hover:text-short"
                        aria-label="Kaldır"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {hubTab === "quick" && (
          <div className="space-y-2.5">
            {/* Autonomous + Real Broker Routing */}
            <div className="p-2.5 rounded-xl bg-[#0F141C] border border-[#1E2636] space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-ink">Çalışma Modu</span>
                <div className="grid grid-cols-2 gap-1 bg-[#080B0F] p-0.5 rounded-lg border border-[#1E2636]">
                  <button
                    type="button"
                    onClick={() => onUpdateConfig({ autonomous_mode: false })}
                    className={`px-2.5 py-1 rounded text-[11px] font-semibold ${
                      !config.autonomous_mode ? "bg-[#151C26] text-gold" : "text-muted"
                    }`}
                  >
                    Manuel
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateConfig({ autonomous_mode: true })}
                    className={`px-2.5 py-1 rounded text-[11px] font-semibold ${
                      config.autonomous_mode ? "bg-long/20 text-long" : "text-muted"
                    }`}
                  >
                    Otonom
                  </button>
                </div>
              </div>
              <p className="text-[10px] text-muted leading-relaxed">
                Kişisel Alan yalnızca gerçek borsa API emirlerini işler. Sanal test işlemleri ve geçmiş strateji testleri için üst sekmeden{" "}
                <strong className="text-[#38BDF8]">🧪 Test &amp; Simülasyon</strong> alanına geçebilirsiniz.
              </p>
            </div>

            {/* Notification Frequency */}
            <div className="p-2.5 rounded-xl bg-[#0F141C] border border-[#1E2636] space-y-1.5">
              <div className="flex items-center gap-1.5 font-semibold text-ink">
                <Bell className="w-3.5 h-3.5 text-gold" />
                <span>Sinyal Bildirim Sıklığı</span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {(
                  [
                    [15, "15dk"],
                    [45, "45dk"],
                    [120, "2 Saat"],
                    [-1, "Yön Değ."],
                  ] as const
                ).map(([mVal, mLbl]) => (
                  <button
                    key={mVal}
                    type="button"
                    onClick={() => applyCooldown(mVal)}
                    className={`h-7 rounded-md border text-[10px] font-mono ${
                      cooldownMin === mVal
                        ? "bg-gold/20 border-gold text-gold font-bold"
                        : "bg-[#080B0F] border-[#1E2636] text-muted"
                    }`}
                  >
                    {mLbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <AdminOnly><Link
                href={buildWorkspaceHref("/test", symbol, config.default_timeframe)}
                onClick={() => saveSharedPairContext(symbol, config.default_timeframe)}
                className="h-9 rounded-xl bg-[#38BDF8]/15 border border-[#38BDF8]/55 text-[#38BDF8] font-semibold text-[11px] inline-flex items-center justify-center gap-1"
              >
                <FlaskConical className="w-3.5 h-3.5" />
                <span>Test &amp; Simülasyon</span>
              </Link></AdminOnly>
              <button
                type="button"
                onClick={() => onOpenDrawer("trades", "accounts")}
                className="h-9 rounded-xl bg-[#111824] border border-[#243044] text-ink font-semibold text-[11px] inline-flex items-center justify-center gap-1"
              >
                <Briefcase className="w-3.5 h-3.5 text-gold" />
                <span>Borsa API</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
