"use client";

import { AdminOnly } from "@/components/auth/AuthProvider";
import { useEffect, useState } from "react";
import Link from "next/link";
import { FlaskConical, PlugZap, X } from "lucide-react";
import { AccountAutonomyConfigPanel } from "@/components/AccountAutonomyConfigPanel";
import { useSizeDisplayMode } from "@/components/MT5LotPicker";
import { OpenPositionDistressBadge } from "@/components/TradeRiskWarningBanner";
import { buildWorkspaceHref, saveSharedPairContext } from "@/components/WorkspaceSwitcher";
import { evaluateOpenPositionDistress, formatSizeByDisplayMode } from "@/lib/lots";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";
import type {
  PersonalConfig,
  PersonalSignalsResponse,
  PersonalStateResponse,
  PersonalStrategyParams,
} from "@/lib/personalApi";

const DEFAULT_DRAWER_STRATEGY_PARAMS: PersonalStrategyParams = {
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

export type PersonalDrawerTab = "none" | "strategy" | "trades" | "settings";

function formatCloseReasonTr(reason: string | null | undefined): { label: string; cls: string } {
  const r = String(reason || "").toUpperCase();
  if (r.includes("TAKE_PROFIT_2") || r === "TP2") {
    return { label: "TP2 Kâr Al", cls: "bg-long/15 border-long/45 text-long" };
  }
  if (r.includes("TAKE_PROFIT_1") || r === "TP1") {
    return { label: "TP1 Kâr Al", cls: "bg-long/15 border-long/45 text-long" };
  }
  if (r.includes("TRAILING")) {
    return { label: "İz Süren Stop", cls: "bg-gold/15 border-gold/45 text-gold" };
  }
  if (r.includes("STOP_LOSS") || r === "SL") {
    return { label: "SL Zarar Durdur", cls: "bg-short/15 border-short/45 text-short" };
  }
  return { label: "Manuel Kapatıldı", cls: "bg-[#151C28] border-[#28364D] text-ink" };
}

function formatShortTs(iso: string | null | undefined): string {
  if (!iso) return "—";
  try {
    const d = new Date(iso);
    return d.toLocaleTimeString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "—";
  }
}

export function PersonalDrawers({
  tab,
  initialTradesSubTab = "accounts",
  onClose,
  state,
  signalData,
  testRunning,
  showTestMarkers,
  onToggleTestMarkers,
  onRunTest,
  onUpdateConfig,
  onCloseTrade,
  onBreakevenTrade,
  onResetPaper,
  onAccountsChanged,
}: {
  tab: PersonalDrawerTab;
  initialTradesSubTab?: "positions" | "accounts";
  onClose: () => void;
  state: PersonalStateResponse | null;
  signalData: PersonalSignalsResponse | null;
  testRunning: boolean;
  showTestMarkers: boolean;
  onToggleTestMarkers: () => void;
  onRunTest: () => void;
  onUpdateConfig: (patch: Partial<PersonalConfig>) => void;
  onCloseTrade: (id: string) => void;
  onBreakevenTrade?: (id: string) => void;
  onResetPaper?: (newBalanceUsd?: number) => void;
  onAccountsChanged?: () => void;
}) {
  const [sizeMode] = useSizeDisplayMode();
  const [tradesSubTab, setTradesSubTab] = useState<"positions" | "accounts">(initialTradesSubTab);
  const [paperBalText, setPaperBalText] = useState<string>("100");
  const [paperBalFocused, setPaperBalFocused] = useState<boolean>(false);
  const [cfgBudgetText, setCfgBudgetText] = useState<string>("100");
  const [cfgBudgetFocused, setCfgBudgetFocused] = useState<boolean>(false);
  const [cfgRiskText, setCfgRiskText] = useState<string>("0.5");
  const [cfgRiskFocused, setCfgRiskFocused] = useState<boolean>(false);

  useEffect(() => {
    setTradesSubTab(initialTradesSubTab);
  }, [initialTradesSubTab, tab]);

  useEffect(() => {
    if (!state) return;
    const startBal =
      state.paper_summary?.starting_balance_usd ??
      state.config.paper_starting_balance_usd ??
      state.config.order_budget_usd ??
      100;
    if (!paperBalFocused) {
      setPaperBalText(String(startBal));
    }
    if (!cfgBudgetFocused) {
      setCfgBudgetText(String(state.config.order_budget_usd ?? 100));
    }
    if (!cfgRiskFocused) {
      setCfgRiskText(String(state.config.risk_pct ?? 0.5));
    }
  }, [
    state,
    state?.paper_summary?.starting_balance_usd,
    state?.config.paper_starting_balance_usd,
    state?.config.order_budget_usd,
    state?.config.risk_pct,
    paperBalFocused,
    cfgBudgetFocused,
    cfgRiskFocused,
  ]);

  if (tab === "none") return null;

  const rawCfg = state?.config;
  const cfg: PersonalConfig = {
    enabled_pairs: ["BTC/USDT", "ETH/USDT", "XAUUSD"],
    default_symbol: "XAUUSD",
    default_timeframe: "5m",
    autonomous_mode: false,
    execution_mode: "PAPER",
    risk_pct: 0.5,
    max_leverage: 3,
    order_budget_usd: 100,
    paper_starting_balance_usd: 100,
    ai_support_enabled: false,
    ai_filter_in_autonomous: false,
    show_tp_sl_lines: true,
    show_past_markers: true,
    show_buy_sell_signals: true,
    buy_sell_ai_mode: false,
    show_supertrend: true,
    show_rsi_bands: true,
    show_stoch_rsi: false,
    indicators_config: [],
    ...(rawCfg || {}),
    strategy_params: {
      ...DEFAULT_DRAWER_STRATEGY_PARAMS,
      ...(rawCfg?.strategy_params || {}),
    },
  };
  const openTrades = state?.open_trades ?? [];
  const closedTrades = state?.closed_trades ?? [];
  const allPairs = state?.all_pairs ?? [];
  const hit = signalData?.hit_stats;
  const latestTest = state?.latest_test ?? null;
  const pSum = state?.paper_summary;
  const startBal = pSum?.starting_balance_usd ?? cfg.paper_starting_balance_usd ?? cfg.order_budget_usd ?? 100;
  const curBal = pSum?.current_balance_usd ?? startBal;
  const realizedSum = pSum?.realized_pnl_usd ?? 0;

  const titleMap: Record<Exclude<PersonalDrawerTab, "none">, string> = {
    strategy: "📊 Strateji & Walk-Forward Testi",
    trades: "💼 İşlemler & Borsa API",
    settings: "⚙️ Kişisel Alan Ayarları",
  };

  const togglePair = (sym: string) => {
    const cur = cfg.enabled_pairs;
    const exists = cur.includes(sym);
    if (exists && cur.length <= 1) return;
    const next = exists ? cur.filter((s) => s !== sym) : [...cur, sym];
    onUpdateConfig({ enabled_pairs: next });
  };

  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-50 bg-black/65 backdrop-blur-[2px] flex items-end sm:items-stretch justify-end pt-[var(--qe-safe-top)]"
    >
      <aside
        data-testid={`personal-drawer-${tab}`}
        onClick={(e) => e.stopPropagation()}
        className="w-full sm:w-[min(680px,96vw)] max-h-[88dvh] sm:max-h-none sm:h-full rounded-t-2xl sm:rounded-none bg-[#0F141C] border-t sm:border-t-0 sm:border-l border-[#253044] sm:border-[#1E2636] shadow-2xl flex flex-col pb-[var(--qe-safe-bottom)]"
      >
        <div className="sm:hidden w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />
        <div className="h-11 sm:h-12 px-4 border-b border-[#1E2636] bg-[#0B0F17] rounded-t-2xl sm:rounded-none flex items-center justify-between shrink-0">
          <h2 className="text-sm font-semibold text-gold">{titleMap[tab]}</h2>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
            aria-label="Paneli Kapat"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Clean 2-Tab Header inside İşlemler & Borsa API */}
        {tab === "trades" && (
          <div className="px-4 py-2 border-b border-[#1E2636] bg-[#090D14] flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => setTradesSubTab("positions")}
              className={`h-8 px-3 rounded-lg border text-xs font-semibold whitespace-nowrap transition-colors ${
                tradesSubTab === "positions"
                  ? "bg-[#151C26] border-gold text-gold"
                  : "bg-transparent border-transparent text-muted hover:text-ink"
              }`}
            >
              📊 Açık İşlemler &amp; Geçmiş ({openTrades.length})
            </button>
            <button
              type="button"
              onClick={() => setTradesSubTab("accounts")}
              className={`h-8 px-3 rounded-lg border text-xs font-semibold whitespace-nowrap transition-colors ${
                tradesSubTab === "accounts"
                  ? "bg-[#151C26] border-gold text-gold"
                  : "bg-transparent border-transparent text-muted hover:text-ink"
              }`}
            >
              🔌 Hesap &amp; Otonom Kurallar
            </button>
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-4 text-xs">
          {tab === "strategy" && (
            <div className="p-4 rounded-xl bg-[#080B0F] border border-[#38BDF8]/40 space-y-3 text-center">
              <div className="text-sm font-semibold text-[#38BDF8]">
                🧪 Strateji Testi &amp; Simülasyon Ayrıştırıldı
              </div>
              <p className="text-muted leading-relaxed">
                Kişisel Alan yalnızca canlı grafik analizi ve gerçek borsa API emirleri için ayrıldı. Tüm sanal test işlemleri ve Walk-Forward strateji testleri artık{" "}
                <strong className="text-[#38BDF8]">🧪 Test &amp; Simülasyon</strong> alanında çalışır.
              </p>
              <AdminOnly><Link
                href={buildWorkspaceHref("/test", signalData?.symbol ?? cfg.default_symbol, signalData?.timeframe ?? cfg.default_timeframe)}
                onClick={() => {
                  saveSharedPairContext(signalData?.symbol ?? cfg.default_symbol, signalData?.timeframe ?? cfg.default_timeframe);
                  onClose();
                }}
                className="h-9 px-4 rounded-xl bg-[#38BDF8]/20 hover:bg-[#38BDF8]/30 border border-[#38BDF8]/65 text-[#38BDF8] font-semibold inline-flex items-center justify-center gap-1.5"
              >
                <FlaskConical className="w-4 h-4" />
                <span>🧪 Test &amp; Simülasyon Alanına Geç</span>
              </Link></AdminOnly>
            </div>
          )}

          {tab === "trades" && tradesSubTab === "accounts" && (
            <AccountAutonomyConfigPanel scope="PERSONAL" compact onChanged={onAccountsChanged} />
          )}

          {tab === "trades" && tradesSubTab === "positions" && (
            <>
              {/* Clean Real-Broker Summary Banner */}
              <div
                data-testid="personal-real-broker-summary-card"
                className="p-3.5 rounded-xl bg-[#080B0F] border border-[#1E2636] flex flex-wrap items-center justify-between gap-2.5"
              >
                <div>
                  <div className="font-semibold text-long">Kişisel Gerçek Borsa Defteri</div>
                  <div className="text-[11px] text-muted">
                    Bu listede yalnızca gerçek borsa API (Binance, Bybit, OKX, XM MT5) pozisyonları yer alır; test/sanal işlemler yer almaz.
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setTradesSubTab("accounts")}
                    className="h-8 px-3 rounded-lg bg-[#141C28] hover:bg-[#1C2738] border border-gold/50 text-gold text-[11px] font-semibold inline-flex items-center gap-1"
                  >
                    <PlugZap className="w-3.5 h-3.5" />
                    <span>Borsa Bağla</span>
                  </button>
                  <AdminOnly><Link
                    href={buildWorkspaceHref("/test", signalData?.symbol ?? cfg.default_symbol, signalData?.timeframe ?? cfg.default_timeframe)}
                    onClick={() => {
                      saveSharedPairContext(signalData?.symbol ?? cfg.default_symbol, signalData?.timeframe ?? cfg.default_timeframe);
                      onClose();
                    }}
                    className="h-8 px-3 rounded-lg bg-[#38BDF8]/15 hover:bg-[#38BDF8]/25 border border-[#38BDF8]/55 text-[#38BDF8] text-[11px] font-semibold inline-flex items-center gap-1"
                  >
                    <FlaskConical className="w-3.5 h-3.5" />
                    <span>Test &amp; Simülasyon</span>
                  </Link></AdminOnly>
                </div>
              </div>

              {/* Open Positions */}
              <div className="space-y-2">
                <div className="font-semibold text-ink">Açık İşlemler ({openTrades.length})</div>
                {openTrades.length === 0 ? (
                  <div className="p-4 rounded-xl bg-[#080B0F] border border-[#1E2636] text-muted text-center">
                    Açık kişisel pozisyon yok. Kokpit panelinden tek dokunuşla BUY / SELL işlemi açabilirsiniz.
                  </div>
                ) : (
                  openTrades.map((t) => {
                    const liveDir =
                      state?.instruments?.find((i) => i.symbol === t.symbol)?.trend_bias ?? null;
                    const distress = evaluateOpenPositionDistress({
                      direction: t.direction,
                      entryPrice: t.entry_price,
                      currentPrice: t.current_price,
                      stopLoss: t.stop_loss,
                      initialStopLoss: t.initial_stop_loss,
                      bestPrice: t.best_price,
                      breakevenArmed: t.breakeven_armed,
                      liveTrendOrSignalDir: liveDir,
                      shockwaveActive: Boolean(
                        t.symbol === signalData?.symbol && signalData?.ai_insight?.shockwave_active
                      ),
                      shockwaveDirection:
                        t.symbol === signalData?.symbol
                          ? signalData?.ai_insight?.shockwave_direction ?? null
                          : null,
                      shockwaveNoteTr:
                        t.symbol === signalData?.symbol
                          ? signalData?.ai_insight?.shockwave_note_tr
                          : undefined,
                    });
                    const sizeText = formatSizeByDisplayMode(
                      t.symbol,
                      t.lot_size ?? t.quantity,
                      t.notional_size ?? t.entry_price,
                      sizeMode,
                      Boolean(t.notional_size)
                    );
                    const levLabel = t.broker_leverage_ratio || `${Math.round(t.leverage)}x`;
                    return (
                    <div
                      key={t.id}
                      className="p-3 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-2 font-mono tabular-nums"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-bold text-ink">{t.symbol}</span>
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                              t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                            }`}
                          >
                            {t.direction}
                          </span>
                          <span className="px-1.5 py-0.5 rounded bg-[#141C28] border border-gold/40 text-[10px] text-gold font-bold">
                            {sizeText}
                          </span>
                          <span className="text-[11px] text-gold">{levLabel}</span>
                          <span className="text-[10px] text-muted font-sans">({t.broker})</span>
                        </div>
                        <div
                          className={`text-right font-bold ${
                            (isFiniteNum(t.unrealized_pnl) ? t.unrealized_pnl : 0) >= 0 ? "text-long" : "text-short"
                          }`}
                        >
                          {(isFiniteNum(t.unrealized_pnl) ? t.unrealized_pnl : 0) >= 0 ? "+" : ""}${fmtFixed(t.unrealized_pnl, 2, "0.00")}{" "}
                          <span className="text-[10px] font-normal">
                            ({(isFiniteNum(t.roe_pct) ? t.roe_pct : 0) >= 0 ? "+" : ""}%{fmtFixed(t.roe_pct, 2, "0.00")} ROE)
                          </span>
                        </div>
                      </div>

                      <OpenPositionDistressBadge
                        distress={distress}
                        onMoveBreakeven={
                          onBreakevenTrade ? () => onBreakevenTrade(t.id) : undefined
                        }
                      />

                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted">
                        <span>
                          Giriş <strong className="text-ink">{t.entry_price}</strong> → Güncel{" "}
                          <strong className="text-ink">{t.current_price}</strong> • Teminat{" "}
                          <strong className="text-ink">${fmtFixed(t.margin_used, 2, "0.00")}</strong>
                        </span>
                        <button
                          onClick={() => onCloseTrade(t.id)}
                          className="px-2.5 py-1 rounded-md bg-short/15 border border-short/40 text-short font-sans font-semibold hover:bg-short/25"
                        >
                          1-Tık Kapat
                        </button>
                      </div>
                      <div className="text-[10px] text-muted flex items-center justify-between">
                        <span>
                          SL {t.stop_loss} • TP1 {t.tp1} • TP2 {t.tp2}
                        </span>
                        <span>Açılış: {formatShortTs(t.opened_at)}</span>
                      </div>
                    </div>
                  );
                  })
                )}
              </div>

              {/* Closed Trade History with Full Execution Proof */}
              <div className="space-y-2">
                <div className="font-semibold text-ink">Kapanan İşlem Geçmişi ({closedTrades.length})</div>
                {closedTrades.length === 0 ? (
                  <div className="p-3 rounded-xl bg-[#080B0F] border border-[#1E2636] text-muted text-center">
                    Henüz kapanmış işlem bulunmuyor.
                  </div>
                ) : (
                  closedTrades.slice(0, 30).map((t) => {
                    const reasonBadge = formatCloseReasonTr(t.close_reason);
                    const exitPx = t.exit_price ?? t.current_price;
                    return (
                      <div
                        key={t.id}
                        data-testid={`personal-closed-trade-${t.id}`}
                        className="p-3 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-1.5 font-mono text-[11px] tabular-nums"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-bold text-ink">{t.symbol}</span>
                            <span
                              className={`px-1.5 py-0.2 rounded text-[10px] font-bold ${
                                t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                              }`}
                            >
                              {t.direction}
                            </span>
                            <span className="px-1.5 py-0.2 rounded bg-[#141C28] border border-gold/40 text-[10px] text-gold font-bold">
                              {formatSizeByDisplayMode(
                                t.symbol,
                                t.lot_size ?? t.quantity,
                                t.notional_size ?? t.entry_price,
                                sizeMode,
                                Boolean(t.notional_size)
                              )}
                            </span>
                            <span className="text-gold">{t.broker_leverage_ratio || `${Math.round(t.leverage)}x`}</span>
                            <span
                              className={`px-1.5 py-0.2 rounded border text-[9px] font-sans font-semibold ${reasonBadge.cls}`}
                            >
                              {reasonBadge.label}
                            </span>
                          </div>
                          <div
                            className={`text-right font-bold ${
                              (isFiniteNum(t.realized_pnl) ? t.realized_pnl : 0) >= 0 ? "text-long" : "text-short"
                            }`}
                          >
                            {(isFiniteNum(t.realized_pnl) ? t.realized_pnl : 0) >= 0 ? "+" : ""}${fmtFixed(t.realized_pnl, 2, "0.00")}{" "}
                            <span className="text-[10px] font-normal">
                              ({(isFiniteNum(t.roe_pct) ? t.roe_pct : 0) >= 0 ? "+" : ""}%{fmtFixed(t.roe_pct, 2, "0.00")} ROE)
                            </span>
                          </div>
                        </div>

                        <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5 text-[10px] text-muted pt-0.5">
                          <div>
                            Fiyat:{" "}
                            <strong className="text-ink">
                              {t.entry_price} → {exitPx}
                            </strong>
                          </div>
                          <div>
                            Teminat: <strong className="text-ink">${fmtFixed(t.margin_used, 2, "0.00")}</strong> • Kom:{" "}
                            <strong className="text-ink">${fmtFixed(t.fee_usd, 2, "0.00")}</strong>
                          </div>
                          <div className="col-span-2 sm:col-span-1 sm:text-right">
                            {formatShortTs(t.opened_at)} → {formatShortTs(t.closed_at)}
                          </div>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </>
          )}

          {tab === "settings" && (
            <div className="space-y-4">
              <div className="p-3.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-2.5">
                <div className="font-semibold text-gold">1. Gerçek Emir &amp; Risk Varsayılanları</div>

                <div className="flex flex-wrap items-center gap-1.5 pt-1">
                  <span className="text-[10px] text-muted">Hızlı Bütçe:</span>
                  {[10, 25, 50, 100].map((chip) => (
                    <button
                      key={chip}
                      type="button"
                      onClick={() => {
                        setCfgBudgetText(String(chip));
                        onUpdateConfig({ order_budget_usd: chip });
                      }}
                      className={`h-6 px-2 rounded border font-mono text-[10px] ${
                        Math.abs((cfg.order_budget_usd ?? 100) - chip) < 0.01
                          ? "bg-gold/20 border-gold text-gold font-bold"
                          : "bg-[#0F141C] border-[#1E2636] text-ink hover:border-gold/50"
                      }`}
                    >
                      ${chip}
                    </button>
                  ))}
                </div>

                <div className="grid grid-cols-3 gap-2 pt-1">
                  <div>
                    <label className="block text-[11px] text-muted mb-1">Varsayılan Bütçe ($1+)</label>
                    <input
                      type="text"
                      inputMode="decimal"
                      data-testid="personal-settings-budget-input"
                      value={cfgBudgetText}
                      onFocus={() => setCfgBudgetFocused(true)}
                      onChange={(e) => setCfgBudgetText(e.target.value.replace(",", "."))}
                      onBlur={() => {
                        setCfgBudgetFocused(false);
                        const p = Number(cfgBudgetText);
                        const clean = Number.isFinite(p) && cfgBudgetText.trim() !== "" ? Math.max(1, Number(p.toFixed(2))) : 1;
                        setCfgBudgetText(String(clean));
                        onUpdateConfig({ order_budget_usd: clean });
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") (e.currentTarget as HTMLInputElement).blur();
                      }}
                      className="w-full h-8 px-2 rounded-lg bg-[#0F141C] border border-[#1E2636] focus:border-gold font-mono text-ink outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-muted mb-1">İşlem Başı Risk (%)</label>
                    <input
                      type="text"
                      inputMode="decimal"
                      value={cfgRiskText}
                      onFocus={() => setCfgRiskFocused(true)}
                      onChange={(e) => setCfgRiskText(e.target.value.replace(",", "."))}
                      onBlur={() => {
                        setCfgRiskFocused(false);
                        const p = Number(cfgRiskText);
                        const clean =
                          Number.isFinite(p) && cfgRiskText.trim() !== ""
                            ? Math.max(0.1, Math.min(2.0, Number(p.toFixed(2))))
                            : 0.5;
                        setCfgRiskText(String(clean));
                        onUpdateConfig({ risk_pct: clean });
                      }}
                      className="w-full h-8 px-2 rounded-lg bg-[#0F141C] border border-[#1E2636] focus:border-gold font-mono text-ink outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-muted mb-1">Maks. Kaldıraç</label>
                    <select
                      value={cfg.max_leverage}
                      onChange={(e) => onUpdateConfig({ max_leverage: Number(e.target.value) })}
                      className="w-full h-8 px-2 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                    >
                      {[1, 2, 3, 4, 5].map((lv) => (
                        <option key={lv} value={lv}>
                          {lv}x
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>

              <div className="p-3.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-2">
                <div className="font-semibold text-gold">2. Grafik Çizgileri &amp; BUY / SELL Sinyalleri</div>
                {(
                  [
                    ["show_tp_sl_lines", "Grafikte Giriş / TP / SL Çizgileri"],
                    ["show_buy_sell_signals", "BUY / SELL Dönüş Sinyalleri (Tekrarsız)"],
                    ["buy_sell_ai_mode", "✨ AI ile Devam Et (Otomatik Rejim Kalibrasyonu)"],
                    ["show_supertrend", "Supertrend Trend Çizgisi"],
                    ["show_rsi_bands", "RSI Bantları Kanalı"],
                  ] as [keyof PersonalConfig, string][]
                ).map(([field, label]) => (
                  <label key={field} className="flex items-center justify-between cursor-pointer py-0.5">
                    <span>{label}</span>
                    <input
                      type="checkbox"
                      checked={Boolean(cfg[field])}
                      onChange={(e) => onUpdateConfig({ [field]: e.target.checked })}
                      className="accent-gold w-4 h-4"
                    />
                  </label>
                ))}
              </div>

              <div className="p-3.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-2">
                <div className="font-semibold text-gold">3. Seçili Paritelerim ({cfg.enabled_pairs.length})</div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
                  {allPairs.map((p) => {
                    const active = cfg.enabled_pairs.includes(p.symbol);
                    return (
                      <button
                        key={p.symbol}
                        onClick={() => togglePair(p.symbol)}
                        className={`px-2.5 py-1.5 rounded-lg border text-left transition-colors ${
                          active
                            ? "bg-gold/15 border-gold/50 text-ink font-semibold"
                            : "bg-[#0F141C] border-[#1E2636] text-muted hover:text-ink"
                        }`}
                      >
                        <div className="font-mono text-[11px]">{p.symbol}</div>
                        <div className="text-[10px] text-muted truncate">{p.display_name}</div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
