"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Brain,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  RotateCcw,
  Sparkles,
  X,
} from "lucide-react";
import type {
  PersonalConfig,
  PersonalSignalsResponse,
} from "@/lib/personalApi";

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
  dec: number
): EditableOrderLevels {
  const entry = Number(((lv?.entry && lv.entry > 0 ? lv.entry : fallbackPrice) || 1).toFixed(dec));
  const rawSl = lv?.sl ?? entry * 0.997;
  const rawTp1 = lv?.tp1 ?? entry * 1.005;
  const rawTp2 = lv?.tp2 ?? entry * 1.008;
  const slDist = Math.max(Math.abs(entry - rawSl), entry * 0.0015);
  const tp1Dist = Math.max(Math.abs(rawTp1 - entry), slDist * 1.65);
  const tp2Dist = Math.max(Math.abs(rawTp2 - entry), tp1Dist * 1.2, slDist * 2.5);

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
  ordering,
  collapsed,
  mobileOpen,
  foldableSplitOpen = true,
  mobileInitialFocus = "trade",
  preferredSide = null,
  levels,
  liveOrderGuard,
  onLevelsChange,
  onToggleCollapse,
  onToggleFoldableSplit,
  onCloseMobile,
  onQuickOrder,
  onUpdateConfig,
}: {
  symbol: string;
  signalData: PersonalSignalsResponse | null;
  config: PersonalConfig;
  curPrice?: number;
  ordering: boolean;
  collapsed: boolean;
  mobileOpen: boolean;
  foldableSplitOpen?: boolean;
  mobileInitialFocus?: "trade" | "ai";
  preferredSide?: "BUY" | "SELL" | null;
  levels: EditableOrderLevels | null;
  liveOrderGuard?: {
    live_orders_enabled: boolean;
    simulation_guard_active: boolean;
    badge_tr: string;
  } | null;
  onLevelsChange: (lv: EditableOrderLevels | null) => void;
  onToggleCollapse: () => void;
  onToggleFoldableSplit?: () => void;
  onCloseMobile: () => void;
  onQuickOrder: (
    direction: "BUY" | "SELL",
    opts: {
      budget_usd: number;
      risk_pct: number;
      leverage: number;
      entry_price?: number;
      stop_loss?: number;
      tp1?: number;
      tp2?: number;
    }
  ) => void;
  onUpdateConfig: (patch: Partial<PersonalConfig>) => void;
}) {
  const [tradeCardOpen, setTradeCardOpen] = useState(true);
  const [aiCardOpen, setAiCardOpen] = useState(true);
  const [budgetUsd, setBudgetUsd] = useState<number>(config.order_budget_usd || 1000);
  const [riskPct, setRiskPct] = useState<number>(config.risk_pct || 0.5);
  const [leverage, setLeverage] = useState<number>(config.max_leverage || 3);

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
    setBudgetUsd(config.order_budget_usd || 1000);
    setRiskPct(config.risk_pct || 0.5);
    setLeverage(config.max_leverage || 3);
  }, [config.order_budget_usd, config.risk_pct, config.max_leverage]);

  const dec = signalData?.decimals ?? 2;
  const activeSig = signalData?.active_signal;
  const basePrice = curPrice ?? signalData?.tick?.price ?? 0;

  const resetLevelsFromSignal = () => {
    if (activeSig) {
      onLevelsChange({
        entry: Number(activeSig.entry_price.toFixed(dec)),
        sl: Number(activeSig.sl_price.toFixed(dec)),
        tp1: Number(activeSig.tp1_price.toFixed(dec)),
        tp2: Number(activeSig.tp2_price.toFixed(dec)),
      });
    } else if (basePrice > 0) {
      const dist = basePrice * 0.003;
      onLevelsChange({
        entry: Number(basePrice.toFixed(dec)),
        sl: Number((basePrice - dist).toFixed(dec)),
        tp1: Number((basePrice + dist * 1.65).toFixed(dec)),
        tp2: Number((basePrice + dist * 2.75).toFixed(dec)),
      });
    }
  };

  // Sync defaults when symbol switches and levels aren't manually overridden
  useEffect(() => {
    if (activeSig) {
      onLevelsChange({
        entry: Number(activeSig.entry_price.toFixed(dec)),
        sl: Number(activeSig.sl_price.toFixed(dec)),
        tp1: Number(activeSig.tp1_price.toFixed(dec)),
        tp2: Number(activeSig.tp2_price.toFixed(dec)),
      });
    } else if (basePrice > 0) {
      const dist = basePrice * 0.003;
      onLevelsChange({
        entry: Number(basePrice.toFixed(dec)),
        sl: Number((basePrice - dist).toFixed(dec)),
        tp1: Number((basePrice + dist * 1.65).toFixed(dec)),
        tp2: Number((basePrice + dist * 2.75).toFixed(dec)),
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [symbol, activeSig?.id]);

  const metrics = useMemo(() => {
    const ep = Math.max(levels?.entry ?? basePrice, 1e-6);
    const sl = levels?.sl ?? ep * 0.997;
    const tp2 = levels?.tp2 ?? ep * 1.008;
    const riskUsd = Math.max(1, (budgetUsd * riskPct) / 100);
    const slDist = Math.abs(ep - sl);
    const tpDist = Math.abs(tp2 - ep);
    const rr = slDist > 0 ? tpDist / slDist : 0;
    const expectedProfitUsd = riskUsd * rr;
    const effLev = Math.max(1, leverage);
    const isShort = tp2 < ep || sl > ep;
    const slPctFrac = Math.max(slDist / ep, 1e-6);
    const notional = Math.min(riskUsd / slPctFrac, Math.max(budgetUsd, 1) * effLev);
    const marginUsed = Math.min(Math.max(1, notional / effLev), Math.max(1, budgetUsd));
    const mmr = 0.005;
    const roundtripFee = symbol.includes("/") || symbol.endsWith("USDT") ? 0.00105 : 0.0002;
    const liqMovePct = Math.max(0, 1 / effLev - mmr);
    const estLiq = ep > 0 ? (isShort ? ep * (1 + liqMovePct) : Math.max(0, ep * (1 - liqMovePct))) : 0;
    const netRoePct = ((expectedProfitUsd - notional * roundtripFee) / marginUsed) * 100;
    return {
      riskUsd,
      expectedProfitUsd,
      rr,
      estLiq,
      netRoePct,
    };
  }, [levels, basePrice, budgetUsd, riskPct, leverage, symbol]);

  const ai = signalData?.ai_insight;

  const applyAiLevels = () => {
    if (!ai) return;
    onLevelsChange({
      entry: Number(ai.recommended_entry.toFixed(dec)),
      sl: Number(ai.recommended_sl.toFixed(dec)),
      tp1: Number(ai.recommended_tp1.toFixed(dec)),
      tp2: Number(ai.recommended_tp2.toFixed(dec)),
    });
  };

  const renderDockContent = () => (
    <div className="flex-1 overflow-y-auto p-2.5 space-y-2.5">
      {/* CARD 1: Hızlı İşlem & Seviye Kartı */}
      <section className="rounded-xl bg-[#0F141C] border border-[#1E2636] overflow-hidden">
        <button
          type="button"
          onClick={() => setTradeCardOpen((v) => !v)}
          className="w-full px-3 py-2 flex items-center justify-between text-xs font-semibold text-ink hover:bg-[#141B26]"
        >
          <span>Hızlı İşlem &amp; Seviye Kartı</span>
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
            {config.execution_mode === "BROKER_API" && (
              <div
                data-testid="ozel-live-order-guard-badge"
                className={`px-2.5 py-1.5 rounded-lg border text-[10px] leading-snug font-medium ${
                  liveOrderGuard?.live_orders_enabled
                    ? "bg-short/10 border-short/40 text-short"
                    : "bg-emerald-500/10 border-emerald-500/35 text-emerald-300"
                }`}
              >
                🛡️ {liveOrderGuard?.badge_tr ?? "Simülasyon Koruması Aktif — Gerçek Emir Kilidi Kapalı"}
              </div>
            )}
            {/* 1-Click BUY / SELL Buttons */}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                data-testid="dock-buy-btn"
                disabled={ordering}
                onClick={() => {
                  const norm = normalizeOrderLevelsForDirection("BUY", levels, basePrice, dec);
                  onLevelsChange(norm);
                  onQuickOrder("BUY", {
                    budget_usd: budgetUsd,
                    risk_pct: riskPct,
                    leverage,
                    entry_price: norm.entry,
                    stop_loss: norm.sl,
                    tp1: norm.tp1,
                    tp2: norm.tp2,
                  });
                }}
                className={`h-10 rounded-lg bg-long/20 hover:bg-long/30 border text-long font-bold text-xs flex flex-col items-center justify-center transition-colors disabled:opacity-50 ${
                  preferredSide === "BUY" ? "border-long ring-1 ring-long/60" : "border-long/60"
                }`}
              >
                <span>🟢 BUY (Long)</span>
                <span className="text-[9px] font-mono opacity-80">
                  {config.execution_mode === "BROKER_API" ? "API" : "Paper"} · {leverage}x
                </span>
              </button>

              <button
                type="button"
                data-testid="dock-sell-btn"
                disabled={ordering}
                onClick={() => {
                  const norm = normalizeOrderLevelsForDirection("SELL", levels, basePrice, dec);
                  onLevelsChange(norm);
                  onQuickOrder("SELL", {
                    budget_usd: budgetUsd,
                    risk_pct: riskPct,
                    leverage,
                    entry_price: norm.entry,
                    stop_loss: norm.sl,
                    tp1: norm.tp1,
                    tp2: norm.tp2,
                  });
                }}
                className={`h-10 rounded-lg bg-short/20 hover:bg-short/30 border text-short font-bold text-xs flex flex-col items-center justify-center transition-colors disabled:opacity-50 ${
                  preferredSide === "SELL" ? "border-short ring-1 ring-short/60" : "border-short/60"
                }`}
              >
                <span>🔴 SELL (Short)</span>
                <span className="text-[9px] font-mono opacity-80">
                  {config.execution_mode === "BROKER_API" ? "API" : "Paper"} · {leverage}x
                </span>
              </button>
            </div>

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

            {/* Budget, Risk %, Leverage */}
            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="text-[10px] text-muted block">Bütçe ($)</span>
                <input
                  type="number"
                  min={50}
                  step={50}
                  value={budgetUsd}
                  onChange={(e) => setBudgetUsd(Math.max(50, Number(e.target.value) || 100))}
                  className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-xs text-ink"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-muted block">Risk %</span>
                <input
                  type="number"
                  min={0.1}
                  max={5.0}
                  step={0.1}
                  value={riskPct}
                  onChange={(e) => setRiskPct(Math.max(0.1, Math.min(5, Number(e.target.value) || 0.5)))}
                  className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-xs text-ink"
                />
              </label>
            </div>

            <div data-ai-target="leverage-selector" className="flex items-center justify-between gap-2">
              <span className="text-[10px] text-muted whitespace-nowrap">Kaldıraç</span>
              <div className="grid grid-cols-4 gap-1 flex-1">
                {[1, 2, 3, 5].map((lv) => (
                  <button
                    key={lv}
                    type="button"
                    onClick={() => setLeverage(lv)}
                    className={`h-7 rounded-md border text-[11px] font-mono whitespace-nowrap ${
                      leverage === lv
                        ? "bg-[#151C26] border-gold text-gold font-bold"
                        : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    {lv}x
                  </button>
                ))}
              </div>
            </div>

            {/* Editable Giriş / SL / TP1 / TP2 synced with chart lines */}
            <div className="space-y-1.5 pt-0.5">
              <div className="flex items-center justify-between">
                <span className="text-[10px] text-muted">Grafik Seviyeleri (Canlı Senkron)</span>
                <button
                  type="button"
                  onClick={resetLevelsFromSignal}
                  className="text-[10px] text-gold hover:underline inline-flex items-center gap-0.5"
                >
                  <RotateCcw className="w-2.5 h-2.5" />
                  <span>Sıfırla</span>
                </button>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <label className="space-y-0.5">
                  <span className="text-[10px] text-muted block">Giriş</span>
                  <input
                    type="number"
                    step="any"
                    value={levels?.entry ?? ""}
                    onChange={(e) =>
                      levels && onLevelsChange({ ...levels, entry: Number(e.target.value) || levels.entry })
                    }
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-[#1E2636] font-mono text-[11px] text-ink"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-short block">SL (Zarar Durdur)</span>
                  <input
                    type="number"
                    step="any"
                    value={levels?.sl ?? ""}
                    onChange={(e) =>
                      levels && onLevelsChange({ ...levels, sl: Number(e.target.value) || levels.sl })
                    }
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-short/30 font-mono text-[11px] text-short"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-long block">TP1</span>
                  <input
                    type="number"
                    step="any"
                    value={levels?.tp1 ?? ""}
                    onChange={(e) =>
                      levels && onLevelsChange({ ...levels, tp1: Number(e.target.value) || levels.tp1 })
                    }
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/30 font-mono text-[11px] text-long"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-long block">TP2 (Hedef)</span>
                  <input
                    type="number"
                    step="any"
                    value={levels?.tp2 ?? ""}
                    onChange={(e) =>
                      levels && onLevelsChange({ ...levels, tp2: Number(e.target.value) || levels.tp2 })
                    }
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/30 font-mono text-[11px] text-long"
                  />
                </label>
              </div>
            </div>

            {/* Live Risk / Reward / Net ROE / Est Liq Telemetry */}
            <div className="rounded-lg bg-[#080B0F] border border-[#1A2230] p-2 grid grid-cols-2 gap-1.5 font-mono text-[10px] tabular-nums">
              <div>
                <span className="text-muted block">Beklenen Kâr</span>
                <span className="text-long font-bold">+${metrics.expectedProfitUsd.toFixed(2)}</span>
              </div>
              <div>
                <span className="text-muted block">Maks. Zarar</span>
                <span className="text-short font-bold">-${metrics.riskUsd.toFixed(2)}</span>
              </div>
              <div>
                <span className="text-muted block">R:R / Net ROE</span>
                <span className="text-gold font-bold">
                  1:{metrics.rr.toFixed(2)} · {metrics.netRoePct >= 0 ? "+" : ""}
                  {metrics.netRoePct.toFixed(1)}%
                </span>
              </div>
              <div>
                <span className="text-muted block">Tahmini Likidasyon</span>
                <span className="text-ink">{metrics.estLiq > 0 ? metrics.estLiq.toFixed(dec) : "—"}</span>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* CARD 2: 🧠 AI Karar & Analiz Kartı (ONLY rendered when AI Desteği is ON) */}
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
            </span>
            <ChevronDown
              className={`w-4 h-4 text-muted transition-transform ${aiCardOpen ? "rotate-180 text-indigo-300" : ""}`}
            />
          </button>

          {aiCardOpen && (
            <div className="p-3 pt-2 border-t border-[#1A2230] space-y-2.5 text-xs">
              {ai ? (
                <>
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[11px] font-mono font-bold border ${
                        ai.bias === "BUY" || ai.bias === "AL"
                          ? "bg-long/15 border-long/50 text-long"
                          : ai.bias === "SELL" || ai.bias === "SAT"
                            ? "bg-short/15 border-short/50 text-short"
                            : "bg-[#151C26] border-[#2C3A52] text-gold"
                      }`}
                    >
                      {ai.bias === "AL" ? "BUY" : ai.bias === "SAT" ? "SELL" : ai.bias}
                    </span>
                    <span className="font-mono text-xs font-bold text-ink">
                      Güven %{ai.confidence_pct} · ML %{ai.ml_win_prob_pct ?? ai.confidence_pct}
                    </span>
                  </div>

                  {/* Multi-Timeframe (MTF) Alignment Matrix: 1D · 5D · 15D · 1S · 4S */}
                  {ai.mtf_matrix && ai.mtf_matrix.length > 0 && (
                    <div data-testid="ai-mtf-matrix" className="grid grid-cols-5 gap-1">
                      {ai.mtf_matrix.map((m) => (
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

                  {/* Regime, R:R & Cost Erosion Summary */}
                  <div className="grid grid-cols-3 gap-1.5 p-2 rounded-lg bg-[#080B0F] border border-[#1A2230] font-mono text-[10px] tabular-nums">
                    <div>
                      <span className="text-muted block">Rejim</span>
                      <span className="text-gold font-semibold">{ai.regime_label_tr ?? "Dengeli"}</span>
                    </div>
                    <div>
                      <span className="text-muted block">Tahmini R:R</span>
                      <span className="text-ink font-semibold">1:{ai.rr_ratio}</span>
                    </div>
                    <div>
                      <span className="text-muted block">Maliyet/TP1</span>
                      <span className="text-ink">%{ai.cost_erosion_pct}</span>
                    </div>
                  </div>

                  {/* 4-Pillar Confluence Bars */}
                  <div className="space-y-1.5">
                    {(
                      [
                        ["Teknik", ai.pillars.technical],
                        ["Hacim / Momentum", ai.pillars.momentum],
                        ["AI Haber", ai.pillars.news],
                        ["Risk / Spread", ai.pillars.risk_spread],
                      ] as [string, number][]
                    ).map(([lbl, val]) => (
                      <div key={lbl} className="space-y-0.5">
                        <div className="flex justify-between text-[10px]">
                          <span className="text-muted">{lbl}</span>
                          <span className="font-mono text-ink">%{val}</span>
                        </div>
                        <div className="h-1.5 rounded-full bg-[#080B0F] overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              val >= 65 ? "bg-long" : val <= 35 ? "bg-short" : "bg-gold"
                            }`}
                            style={{ width: `${Math.max(4, Math.min(100, val))}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Plain-Turkish Explanation + Actionable Local S/R */}
                  <div className="p-2.5 rounded-lg bg-[#080B0F] border border-[#1A2230] space-y-1">
                    <div className="text-[11px] font-semibold text-gold">{ai.headline_tr}</div>
                    <p className="text-[11px] text-muted leading-relaxed">{ai.explanation_tr}</p>
                    <div className="pt-1 flex items-center justify-between text-[10px] font-mono text-ink">
                      <span>Destek: {ai.support_level}</span>
                      <span>Direnç: {ai.resistance_level}</span>
                    </div>
                  </div>

                  {/* Concrete Action Plan Triggers */}
                  {ai.buy_trigger_tr && (
                    <div className="p-2 rounded-lg bg-[#090D14] border border-[#1E2636] space-y-1 text-[10px] leading-snug">
                      <div className="text-long">● {ai.buy_trigger_tr}</div>
                      {ai.sell_trigger_tr && <div className="text-short">● {ai.sell_trigger_tr}</div>}
                    </div>
                  )}

                  {/* Dynamic TP/SL + Apply CTAs */}
                  <div className="flex items-center justify-between text-[10px] font-mono text-muted">
                    <span>
                      SL {ai.recommended_sl} · TP1 {ai.recommended_tp1} · TP2 {ai.recommended_tp2}
                    </span>
                  </div>

                  <div className="space-y-1.5">
                    <button
                      type="button"
                      onClick={applyAiLevels}
                      className="w-full h-8 rounded-lg bg-indigo-500/20 hover:bg-indigo-500/30 border border-indigo-400/50 text-indigo-100 text-[11px] font-semibold inline-flex items-center justify-center gap-1.5 transition-colors"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
                      <span>AI Seviyelerini Uygula</span>
                    </button>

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
