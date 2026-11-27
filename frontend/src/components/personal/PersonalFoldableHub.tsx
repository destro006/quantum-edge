"use client";

import { useEffect, useMemo, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  BarChart3,
  Bell,
  Brain,
  Briefcase,
  ListTree,
  Plus,
  RotateCcw,
  Search,
  Settings,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import {
  normalizeOrderLevelsForDirection,
  type EditableOrderLevels,
} from "@/components/personal/PersonalActionDock";
import type {
  PersonalConfig,
  PersonalInstrument,
  PersonalPaperSummary,
  PersonalSignalsResponse,
} from "@/lib/personalApi";

export type FoldableHubTab = "trade" | "ai" | "pairs" | "quick";

export function PersonalFoldableHub({
  symbol,
  config,
  signalData,
  instruments,
  allPairs,
  liveTicks,
  curPrice,
  ordering,
  levels,
  paperSummary,
  openTradesCount,
  testRunning,
  onLevelsChange,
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
  liveTicks: Record<string, { price: number; change_24h_pct?: number }>;
  curPrice?: number;
  ordering: boolean;
  levels: EditableOrderLevels | null;
  paperSummary?: PersonalPaperSummary;
  openTradesCount: number;
  testRunning: boolean;
  onLevelsChange: (lv: EditableOrderLevels | null) => void;
  onSelectSymbol: (sym: string) => void;
  onTogglePair: (sym: string) => void;
  onRemovePair: (sym: string) => void;
  onReorderPairs: (next: string[]) => void;
  onQuickOrder: (
    dir: "BUY" | "SELL",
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
  onResetPaper: (newBal?: number) => void;
  onRunTest: () => void;
  onOpenDrawer: (tab: "strategy" | "trades" | "settings", subTab?: "positions" | "accounts") => void;
  onOpenBuySellModal: () => void;
}) {
  const [hubTab, setHubTab] = useState<FoldableHubTab>("trade");
  const [budgetUsd, setBudgetUsd] = useState<number>(config.order_budget_usd || 1000);
  const [riskPct, setRiskPct] = useState<number>(config.risk_pct || 0.5);
  const [leverage, setLeverage] = useState<number>(config.max_leverage || 3);
  const [paperBalInput, setPaperBalInput] = useState<number>(
    paperSummary?.starting_balance_usd ?? config.paper_starting_balance_usd ?? config.order_budget_usd ?? 1000
  );
  const [pairSearch, setPairSearch] = useState("");
  const [pickerOpen, setPickerOpen] = useState(false);
  const [cooldownMin, setCooldownMin] = useState<number>(45);

  useEffect(() => {
    setBudgetUsd(config.order_budget_usd || 1000);
    setRiskPct(config.risk_pct || 0.5);
    setLeverage(config.max_leverage || 3);
  }, [config.order_budget_usd, config.risk_pct, config.max_leverage]);

  useEffect(() => {
    setPaperBalInput(
      paperSummary?.starting_balance_usd ?? config.paper_starting_balance_usd ?? config.order_budget_usd ?? 1000
    );
  }, [paperSummary?.starting_balance_usd, config.paper_starting_balance_usd, config.order_budget_usd]);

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

  const dec = signalData?.decimals ?? 2;
  const basePrice = curPrice ?? signalData?.tick?.price ?? 0;
  const ai = signalData?.ai_insight;
  const aiMode = Boolean(config.buy_sell_ai_mode);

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
    const slPctFrac = Math.max(slDist / ep, 1e-6);
    const notional = Math.min(riskUsd / slPctFrac, Math.max(budgetUsd, 1) * effLev);
    const marginUsed = Math.min(Math.max(1, notional / effLev), Math.max(1, budgetUsd));
    const roundtripFee = symbol.includes("/") || symbol.endsWith("USDT") ? 0.001 : 0.00018;
    const netRoePct = ((expectedProfitUsd - notional * roundtripFee) / marginUsed) * 100;
    return { riskUsd, expectedProfitUsd, rr, netRoePct, marginUsed };
  }, [levels, basePrice, budgetUsd, riskPct, leverage, symbol]);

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

  return (
    <aside
      data-testid="foldable-magic-control-hub"
      className="w-[37%] min-w-[292px] max-w-[388px] shrink-0 bg-[#0B0F17] border-l border-[#1E2636] flex flex-col min-h-0 select-none"
    >
      {/* 4-Tab Ergonomic Foldable Switcher */}
      <div className="h-11 px-1.5 bg-[#090D14] border-b border-[#1E2636] grid grid-cols-4 gap-1 items-center shrink-0">
        {(
          [
            { id: "trade" as const, label: "İşlem", icon: Zap },
            { id: "ai" as const, label: "AI Analiz", icon: Brain },
            { id: "pairs" as const, label: "Pariteler", icon: ListTree },
            { id: "quick" as const, label: "Ayarlar", icon: Settings },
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
      <div className="flex-1 overflow-y-auto p-3 space-y-3 text-xs">
        {hubTab === "trade" && (
          <>
            {/* 1-Tap BUY / SELL Execution Buttons */}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                data-testid="foldable-buy-btn"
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
                className="h-12 rounded-xl bg-long/20 hover:bg-long/30 border border-long/65 text-long font-bold flex flex-col items-center justify-center leading-tight disabled:opacity-50"
              >
                <span className="text-xs">🟢 BUY</span>
                <span className="text-[10px] font-mono text-ink">
                  {config.execution_mode === "BROKER_API" ? "API" : "Paper"} · {leverage}x
                </span>
              </button>

              <button
                type="button"
                data-testid="foldable-sell-btn"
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
                className="h-12 rounded-xl bg-short/20 hover:bg-short/30 border border-short/65 text-short font-bold flex flex-col items-center justify-center leading-tight disabled:opacity-50"
              >
                <span className="text-xs">🔴 SELL</span>
                <span className="text-[10px] font-mono text-ink">
                  {config.execution_mode === "BROKER_API" ? "API" : "Paper"} · {leverage}x
                </span>
              </button>
            </div>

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
                  className={`flex-1 h-9 px-2.5 rounded-lg border text-[11px] font-bold inline-flex items-center justify-center gap-1.5 transition-all ${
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
                  className="h-9 px-2.5 rounded-lg bg-[#080B0F] border border-[#243044] text-[11px] font-semibold text-gold whitespace-nowrap"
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

            {/* Budget, Risk, Leverage & Levels */}
            <div className="p-2.5 rounded-xl bg-[#0F141C] border border-[#1E2636] space-y-2">
              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-0.5">
                  <span className="text-[10px] text-muted block">Bütçe ($)</span>
                  <input
                    type="number"
                    min={50}
                    step={50}
                    value={budgetUsd}
                    onChange={(e) => setBudgetUsd(Math.max(50, Number(e.target.value) || 1000))}
                    className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-xs text-ink"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-muted block">Risk (%)</span>
                  <input
                    type="number"
                    min={0.1}
                    max={5}
                    step={0.1}
                    value={riskPct}
                    onChange={(e) => setRiskPct(Math.max(0.1, Math.min(5, Number(e.target.value) || 0.5)))}
                    className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-xs text-ink"
                  />
                </label>
              </div>

              <div className="grid grid-cols-4 gap-1">
                {[1, 2, 3, 5].map((lv) => (
                  <button
                    key={lv}
                    type="button"
                    onClick={() => setLeverage(lv)}
                    className={`h-7 rounded-md border font-mono text-[11px] ${
                      leverage === lv
                        ? "bg-[#151C26] border-gold text-gold font-bold"
                        : "bg-[#080B0F] border-[#1E2636] text-muted"
                    }`}
                  >
                    {lv}x
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-2 gap-1.5 pt-0.5">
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
                  <span className="text-[10px] text-short block">SL</span>
                  <input
                    type="number"
                    step="any"
                    value={levels?.sl ?? ""}
                    onChange={(e) =>
                      levels && onLevelsChange({ ...levels, sl: Number(e.target.value) || levels.sl })
                    }
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-short/35 font-mono text-[11px] text-short"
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
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/35 font-mono text-[11px] text-long"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[10px] text-long block">TP2</span>
                  <input
                    type="number"
                    step="any"
                    value={levels?.tp2 ?? ""}
                    onChange={(e) =>
                      levels && onLevelsChange({ ...levels, tp2: Number(e.target.value) || levels.tp2 })
                    }
                    className="w-full h-7 px-2 rounded bg-[#080B0F] border border-long/35 font-mono text-[11px] text-long"
                  />
                </label>
              </div>

              <div className="p-2 rounded-lg bg-[#080B0F] border border-[#1A2230] grid grid-cols-3 gap-1 font-mono text-[10px] tabular-nums">
                <div>
                  <span className="text-muted block">Hedef / Risk</span>
                  <span className="text-long font-bold">+${metrics.expectedProfitUsd.toFixed(1)}</span>
                  <span className="text-short"> / -${metrics.riskUsd.toFixed(1)}</span>
                </div>
                <div>
                  <span className="text-muted block">Teminat</span>
                  <span className="text-ink font-semibold">${metrics.marginUsed.toFixed(0)}</span>
                </div>
                <div>
                  <span className="text-muted block">R:R · ROE</span>
                  <span className="text-gold font-bold">
                    1:{metrics.rr.toFixed(1)} · {metrics.netRoePct >= 0 ? "+" : ""}
                    {metrics.netRoePct.toFixed(1)}%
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
                    <span className="font-mono text-xs font-bold text-ink">
                      Güven %{ai.confidence_pct} · ML %{ai.ml_win_prob_pct ?? ai.confidence_pct}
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
                  <div className="grid grid-cols-3 gap-1.5 p-2 rounded-lg bg-[#080B0F] border border-[#1A2230] font-mono text-[10px]">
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

                  <div className="space-y-1 text-[11px]">
                    <div className="font-semibold text-gold">{ai.headline_tr}</div>
                    <p className="text-muted leading-relaxed">{ai.explanation_tr}</p>
                    <div className="pt-1 flex items-center justify-between font-mono text-[10px] text-ink">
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

                  <div className="grid grid-cols-1 gap-1.5 pt-0.5">
                    <button
                      type="button"
                      onClick={() => {
                        onLevelsChange({
                          entry: Number(ai.recommended_entry.toFixed(dec)),
                          sl: Number(ai.recommended_sl.toFixed(dec)),
                          tp1: Number(ai.recommended_tp1.toFixed(dec)),
                          tp2: Number(ai.recommended_tp2.toFixed(dec)),
                        });
                        setHubTab("trade");
                      }}
                      className="w-full h-8 rounded-lg bg-indigo-500/20 hover:bg-indigo-500/30 border border-indigo-400/50 text-indigo-100 text-[11px] font-semibold inline-flex items-center justify-center gap-1.5"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
                      <span>AI Seviyelerini İşlem Kartına Uygula</span>
                    </button>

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
                        {px != null ? px.toFixed(inst.decimals) : "—"}{" "}
                        <span className={chg >= 0 ? "text-long text-[10px]" : "text-short text-[10px]"}>
                          ({chg >= 0 ? "+" : ""}
                          {chg.toFixed(2)}%)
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
            {/* Autonomous + Execution Routing */}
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

              <div className="flex items-center justify-between">
                <span className="text-muted">Emir Yönü</span>
                <div className="grid grid-cols-2 gap-1 bg-[#080B0F] p-0.5 rounded-lg border border-[#1E2636]">
                  <button
                    type="button"
                    onClick={() => onUpdateConfig({ execution_mode: "PAPER" })}
                    className={`px-2.5 py-1 rounded text-[11px] font-semibold ${
                      config.execution_mode === "PAPER" ? "bg-gold/20 text-gold" : "text-muted"
                    }`}
                  >
                    Paper
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateConfig({ execution_mode: "BROKER_API" })}
                    className={`px-2.5 py-1 rounded text-[11px] font-semibold ${
                      config.execution_mode === "BROKER_API" ? "bg-long/20 text-long" : "text-muted"
                    }`}
                  >
                    Borsa API
                  </button>
                </div>
              </div>
            </div>

            {/* Paper Balance Configurator & Reset */}
            <div className="p-2.5 rounded-xl bg-[#0F141C] border border-[#1E2636] space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-gold">Paper Bakiye &amp; Sıfırlama</span>
                <span className="font-mono font-bold text-ink">
                  ${(paperSummary?.current_balance_usd ?? paperBalInput).toFixed(2)}
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  min={50}
                  step={100}
                  value={paperBalInput}
                  onChange={(e) => setPaperBalInput(Math.max(50, Number(e.target.value) || 1000))}
                  className="flex-1 h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-xs text-ink"
                />
                <button
                  type="button"
                  onClick={() => onResetPaper(paperBalInput)}
                  className="h-8 px-2.5 rounded-lg bg-short/15 hover:bg-short/25 border border-short/45 text-short text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Sıfırla</span>
                </button>
              </div>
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
              <button
                type="button"
                disabled={testRunning}
                onClick={onRunTest}
                className="h-9 rounded-xl bg-long/15 border border-long/45 text-long font-semibold text-[11px] inline-flex items-center justify-center gap-1"
              >
                <BarChart3 className="w-3.5 h-3.5" />
                <span>{testRunning ? "Test..." : "Strateji Testi"}</span>
              </button>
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
