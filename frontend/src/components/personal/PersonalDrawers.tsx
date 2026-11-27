"use client";

import { useEffect, useState } from "react";
import { Play, RotateCcw, X } from "lucide-react";
import { AccountAutonomyConfigPanel } from "@/components/AccountAutonomyConfigPanel";
import { useSizeDisplayMode } from "@/components/MT5LotPicker";
import { OpenPositionDistressBadge } from "@/components/TradeRiskWarningBanner";
import { evaluateOpenPositionDistress, formatSizeByDisplayMode } from "@/lib/lots";
import type {
  PersonalConfig,
  PersonalSignalsResponse,
  PersonalStateResponse,
} from "@/lib/personalApi";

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

  const cfg: PersonalConfig = state?.config ?? {
    enabled_pairs: ["XAUUSD", "ETH/USDT", "BTC/USDT"],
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
    strategy_params: {
      min_rr: 1.65,
      sl_atr_mult: 1.35,
      tp1_rr_mult: 1.65,
      tp2_rr_mult: 2.75,
      sensitivity: "BALANCED",
      max_fee_erosion_pct: 15,
      rsi_exhaust_period: 4,
      rsi_overbought: 78,
      rsi_oversold: 22,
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
            <>
              <div className="p-3.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-1.5">
                <div className="font-semibold text-ink">Kişisel Strateji Özeti</div>
                <p className="text-muted leading-relaxed">
                  Kişisel Alan stratejisi Supertrend trend geçişini, EMA filtre onayını, RSI/ADX gürültü
                  korumasını ve belirlediğiniz minimum Risk/Ödül kapısını kullanır. Geçmiş BUY / SELL
                  işaretleri grafikten silinmez ve ardışık mumlarda tekrar etmez.
                </p>
                {hit && (
                  <div className="pt-2 grid grid-cols-3 gap-2 font-mono tabular-nums text-center">
                    <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                      <div className="text-[10px] text-muted">Toplam Sinyal</div>
                      <div className="text-sm font-bold text-ink">{hit.total_signals}</div>
                    </div>
                    <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                      <div className="text-[10px] text-muted">Çözülen</div>
                      <div className="text-sm font-bold text-ink">{hit.resolved}</div>
                    </div>
                    <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                      <div className="text-[10px] text-muted">İsabet Oranı</div>
                      <div className="text-sm font-bold text-long">%{hit.win_rate_pct}</div>
                    </div>
                  </div>
                )}
              </div>

              <div className="p-3.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="font-semibold text-ink">Seçili Parite Test Motoru</div>
                    <div className="text-[11px] text-muted">
                      Yalnızca: {cfg.enabled_pairs.join(", ")} (Pro 17 pariteyi etkilemez)
                    </div>
                  </div>
                  <button
                    onClick={onRunTest}
                    disabled={testRunning}
                    className="h-8 px-3 rounded-lg bg-long/20 hover:bg-long/30 border border-long/50 text-long font-semibold inline-flex items-center gap-1.5 disabled:opacity-50 shrink-0"
                  >
                    <Play className="w-3.5 h-3.5" />
                    <span>{testRunning ? "Test Ediliyor..." : "Seçili Paritelerimi Test Et"}</span>
                  </button>
                </div>

                {latestTest && (
                  <div className="space-y-2 pt-1">
                    <div className="flex items-center justify-between text-[11px] font-mono">
                      <span className="text-muted">
                        Toplam İşlem: <strong className="text-ink">{latestTest.total_trades}</strong>
                      </span>
                      <span className={latestTest.net_profit_pct >= 0 ? "text-long" : "text-short"}>
                        Net Kâr: {latestTest.net_profit_pct >= 0 ? "+" : ""}
                        %{latestTest.net_profit_pct.toFixed(2)}
                      </span>
                    </div>

                    <label className="flex items-center justify-between p-2.5 rounded-lg bg-[#0F141C] border border-[#1E2636] cursor-pointer">
                      <span className="text-ink">Grafikte test BUY / SELL noktalarını göster</span>
                      <input
                        type="checkbox"
                        checked={showTestMarkers}
                        onChange={onToggleTestMarkers}
                        className="accent-gold"
                      />
                    </label>

                    <div className="space-y-1.5">
                      {latestTest.pairs.map((p) => (
                        <div
                          key={p.symbol}
                          className="p-2.5 rounded-lg bg-[#0F141C] border border-[#1E2636] flex items-center justify-between font-mono tabular-nums"
                        >
                          <div>
                            <div className="font-semibold text-ink">{p.symbol}</div>
                            <div className="text-[10px] text-muted">
                              {p.trades} işlem • WR %{p.win_rate_pct} • PF {p.profit_factor.toFixed(2)}
                            </div>
                          </div>
                          <div className="text-right">
                            <div className={`font-bold ${p.net_profit_pct >= 0 ? "text-long" : "text-short"}`}>
                              {p.net_profit_pct >= 0 ? "+" : ""}
                              %{p.net_profit_pct.toFixed(2)}
                            </div>
                            <div className="text-[10px] text-muted">DD %{p.max_drawdown_pct.toFixed(2)}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </>
          )}

          {tab === "trades" && tradesSubTab === "accounts" && (
            <AccountAutonomyConfigPanel scope="PERSONAL" compact onChanged={onAccountsChanged} />
          )}

          {tab === "trades" && tradesSubTab === "positions" && (
            <>
              {/* Realistic Configurable Paper Account Summary & Reset */}
              <div
                data-testid="personal-paper-summary-card"
                className="p-3.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-2.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="font-semibold text-gold">Kişisel Simülasyon Hesap Özeti ($100 Bazlı)</div>
                    <div className="text-[11px] text-muted">
                      İzole defter; gerçek MT5 lot büyüklüğü, komisyon ve kullanılan teminat (% ROE) bazlı.
                    </div>
                  </div>
                  <div className="text-right font-mono tabular-nums">
                    <div className="text-sm font-bold text-ink">${curBal.toFixed(2)}</div>
                    <div className={`text-[11px] ${realizedSum >= 0 ? "text-long" : "text-short"}`}>
                      Net K/Z: {realizedSum >= 0 ? "+" : ""}${realizedSum.toFixed(2)}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-2 font-mono text-[11px] tabular-nums">
                  <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                    <span className="text-[10px] text-muted block font-sans">Başlangıç</span>
                    <span className="font-semibold text-ink">${startBal.toFixed(0)}</span>
                  </div>
                  <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                    <span className="text-[10px] text-muted block font-sans">Teminat (Açık)</span>
                    <span className="font-semibold text-ink">${(pSum?.used_margin_usd ?? 0).toFixed(2)}</span>
                  </div>
                  <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                    <span className="text-[10px] text-muted block font-sans">Toplam Komisyon</span>
                    <span className="font-semibold text-muted">${(pSum?.total_fees_usd ?? 0).toFixed(2)}</span>
                  </div>
                </div>

                <div className="space-y-1.5 pt-0.5">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-[10px] text-muted">Hızlı Bakiye:</span>
                    {[10, 25, 50, 100].map((chip) => (
                      <button
                        key={chip}
                        type="button"
                        onClick={() => {
                          setPaperBalText(String(chip));
                          onUpdateConfig({
                            paper_starting_balance_usd: chip,
                            order_budget_usd: chip,
                          });
                        }}
                        className="h-6 px-2 rounded border border-[#243044] bg-[#0F141C] hover:border-gold/60 font-mono text-[10px] text-ink"
                      >
                        ${chip}
                      </button>
                    ))}
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <label className="text-[11px] text-muted whitespace-nowrap">Simülasyon Bakiyesi ($1+):</label>
                    <input
                      type="text"
                      inputMode="decimal"
                      value={paperBalText}
                      onFocus={() => setPaperBalFocused(true)}
                      onChange={(e) => setPaperBalText(e.target.value.replace(",", "."))}
                      onBlur={() => {
                        setPaperBalFocused(false);
                        const p = Number(paperBalText);
                        const clean = Number.isFinite(p) && paperBalText.trim() !== "" ? Math.max(1, Number(p.toFixed(2))) : 1;
                        setPaperBalText(String(clean));
                      }}
                      className="w-28 h-8 px-2.5 rounded-lg bg-[#0F141C] border border-[#243044] focus:border-gold font-mono text-xs text-ink outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        const p = Number(paperBalText);
                        const clean = Number.isFinite(p) && paperBalText.trim() !== "" ? Math.max(1, Number(p.toFixed(2))) : 1;
                        setPaperBalText(String(clean));
                        onUpdateConfig({
                          paper_starting_balance_usd: clean,
                          order_budget_usd: clean,
                        });
                      }}
                      className="h-8 px-3 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-gold font-semibold text-[11px]"
                    >
                      Bakiyeyi Kaydet
                    </button>
                    {onResetPaper && (
                      <button
                        type="button"
                        data-testid="personal-paper-reset-btn"
                        onClick={() => {
                          const p = Number(paperBalText);
                          const clean = Number.isFinite(p) && paperBalText.trim() !== "" ? Math.max(1, Number(p.toFixed(2))) : 1;
                          setPaperBalText(String(clean));
                          onResetPaper(clean);
                        }}
                        className="h-8 px-3 rounded-lg bg-short/15 hover:bg-short/25 border border-short/45 text-short font-semibold text-[11px] inline-flex items-center gap-1 ml-auto"
                      >
                        <RotateCcw className="w-3 h-3" />
                        <span>Bakiyeyi &amp; Geçmişi Sıfırla</span>
                      </button>
                    )}
                  </div>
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
                            t.unrealized_pnl >= 0 ? "text-long" : "text-short"
                          }`}
                        >
                          {t.unrealized_pnl >= 0 ? "+" : ""}${t.unrealized_pnl.toFixed(2)}{" "}
                          <span className="text-[10px] font-normal">
                            ({t.roe_pct >= 0 ? "+" : ""}%{t.roe_pct.toFixed(2)} ROE)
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
                          <strong className="text-ink">${(t.margin_used ?? 0).toFixed(2)}</strong>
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
                              t.realized_pnl >= 0 ? "text-long" : "text-short"
                            }`}
                          >
                            {t.realized_pnl >= 0 ? "+" : ""}${t.realized_pnl.toFixed(2)}{" "}
                            <span className="text-[10px] font-normal">
                              ({t.roe_pct >= 0 ? "+" : ""}%{(t.roe_pct ?? 0).toFixed(2)} ROE)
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
                            Teminat: <strong className="text-ink">${(t.margin_used ?? 0).toFixed(2)}</strong> • Kom:{" "}
                            <strong className="text-ink">${(t.fee_usd ?? 0).toFixed(2)}</strong>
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
                <div className="font-semibold text-gold">1. Çalışma &amp; Yönlendirme Varsayılanları</div>

                <div className="flex items-center justify-between gap-2">
                  <span>İşlem Yönlendirmesi</span>
                  <div className="flex rounded-lg border border-[#1E2636] bg-[#0F141C] p-0.5 text-[11px]">
                    <button
                      onClick={() => onUpdateConfig({ execution_mode: "PAPER" })}
                      className={`px-2.5 py-1 rounded-md whitespace-nowrap ${
                        cfg.execution_mode === "PAPER" ? "bg-gold/20 text-gold font-semibold" : "text-muted"
                      }`}
                    >
                      Test / Kâğıt
                    </button>
                    <button
                      onClick={() => onUpdateConfig({ execution_mode: "BROKER_API" })}
                      className={`px-2.5 py-1 rounded-md whitespace-nowrap ${
                        cfg.execution_mode === "BROKER_API" ? "bg-long/20 text-long font-semibold" : "text-muted"
                      }`}
                    >
                      Kayıtlı Borsa API
                    </button>
                  </div>
                </div>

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
