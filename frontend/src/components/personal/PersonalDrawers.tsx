"use client";

import { useEffect, useState } from "react";
import { Play, X } from "lucide-react";
import { AccountAutonomyConfigPanel } from "@/components/AccountAutonomyConfigPanel";
import type {
  PersonalConfig,
  PersonalSignalsResponse,
  PersonalStateResponse,
} from "@/lib/personalApi";

export type PersonalDrawerTab = "none" | "strategy" | "trades" | "settings";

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
  onAccountsChanged?: () => void;
}) {
  const [tradesSubTab, setTradesSubTab] = useState<"positions" | "accounts">(initialTradesSubTab);

  useEffect(() => {
    setTradesSubTab(initialTradesSubTab);
  }, [initialTradesSubTab, tab]);

  if (tab === "none" || !state) return null;

  const cfg = state.config;
  const hit = signalData?.hit_stats;
  const latestTest = state.latest_test;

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
      className="fixed inset-0 z-50 bg-black/65 backdrop-blur-[2px] flex items-end sm:items-stretch justify-end"
    >
      <aside
        data-testid={`personal-drawer-${tab}`}
        onClick={(e) => e.stopPropagation()}
        className="w-full sm:w-[min(680px,96vw)] max-h-[88dvh] sm:max-h-none sm:h-full rounded-t-2xl sm:rounded-none bg-[#0F141C] border-t sm:border-t-0 sm:border-l border-[#253044] sm:border-[#1E2636] shadow-2xl flex flex-col pb-[env(safe-area-inset-bottom)]"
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
              📊 Açık İşlemler &amp; Geçmiş ({state.open_trades.length})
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
                  Kişisel Alan stratejisi Supertrend trend yönünü, EMA kesişimini, RSI aşırı alım/satım
                  korumasını ve özel belirlediğiniz minimum Risk/Ödül kapısını kullanır. Geçmiş Buy/Sell
                  işaretleri grafikten asla silinmez.
                </p>
                {hit && (
                  <div className="pt-2 grid grid-cols-3 gap-2 font-mono tabular-nums text-center">
                    <div className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636]">
                      <div className="text-[10px] text-muted">Toplam İşaret</div>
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
                      <span className="text-ink">Grafikte test Buy/Sell noktalarını göster</span>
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
              <div className="space-y-2">
                <div className="font-semibold text-ink">Açık İşlemler ({state.open_trades.length})</div>
                {state.open_trades.length === 0 ? (
                  <div className="p-4 rounded-xl bg-[#080B0F] border border-[#1E2636] text-muted text-center">
                    Açık kişisel pozisyon yok. Sağ kokpit panelinden tek tıkla işlem açabilirsiniz.
                  </div>
                ) : (
                  state.open_trades.map((t) => (
                    <div
                      key={t.id}
                      className="p-3 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-1.5 font-mono"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-ink">
                          {t.symbol} •{" "}
                          <span className={t.direction === "BUY" ? "text-long" : "text-short"}>
                            {t.direction === "BUY" ? "AL" : "SAT"}
                          </span>{" "}
                          • {Math.round(t.leverage)}x
                        </span>
                        <span className={t.unrealized_pnl >= 0 ? "text-long font-bold" : "text-short font-bold"}>
                          {t.unrealized_pnl >= 0 ? "+" : ""}${t.unrealized_pnl.toFixed(2)} ({t.roe_pct >= 0 ? "+" : ""}
                          %{t.roe_pct.toFixed(1)})
                        </span>
                      </div>
                      <div className="flex items-center justify-between text-[11px] text-muted">
                        <span>
                          Giriş {t.entry_price} • SL {t.stop_loss} • TP {t.tp2}
                        </span>
                        <button
                          onClick={() => onCloseTrade(t.id)}
                          className="px-2.5 py-0.5 rounded-md bg-short/15 border border-short/40 text-short font-sans hover:bg-short/25"
                        >
                          1-Tık Kapat
                        </button>
                      </div>
                    </div>
                  ))
                )}
              </div>

              <div className="space-y-2">
                <div className="font-semibold text-ink">Kapanan İşlem Geçmişi ({state.closed_trades.length})</div>
                {state.closed_trades.length === 0 ? (
                  <div className="p-3 rounded-xl bg-[#080B0F] border border-[#1E2636] text-muted text-center">
                    Henüz kapanmış işlem bulunmuyor.
                  </div>
                ) : (
                  state.closed_trades.slice(0, 20).map((t) => (
                    <div
                      key={t.id}
                      className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] flex items-center justify-between font-mono text-[11px]"
                    >
                      <div>
                        <span className="font-semibold text-ink">{t.symbol}</span>{" "}
                        <span className={t.direction === "BUY" ? "text-long" : "text-short"}>{t.direction}</span>{" "}
                        <span className="text-muted">({t.broker})</span>
                      </div>
                      <span className={t.realized_pnl >= 0 ? "text-long font-bold" : "text-short font-bold"}>
                        {t.realized_pnl >= 0 ? "+" : ""}${t.realized_pnl.toFixed(2)}
                      </span>
                    </div>
                  ))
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

                <div className="grid grid-cols-3 gap-2 pt-1">
                  <div>
                    <label className="block text-[11px] text-muted mb-1">Varsayılan Bütçe ($)</label>
                    <input
                      type="number"
                      step={50}
                      min={50}
                      value={cfg.order_budget_usd}
                      onChange={(e) => onUpdateConfig({ order_budget_usd: Number(e.target.value) || 1000 })}
                      className="w-full h-8 px-2 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-muted mb-1">İşlem Başı Risk (%)</label>
                    <input
                      type="number"
                      step={0.1}
                      min={0.1}
                      max={2.0}
                      value={cfg.risk_pct}
                      onChange={(e) => onUpdateConfig({ risk_pct: Number(e.target.value) || 0.5 })}
                      className="w-full h-8 px-2 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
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
                <div className="font-semibold text-gold">2. Grafik Çizgileri &amp; İşaretler</div>
                {(
                  [
                    ["show_tp_sl_lines", "Grafikte Giriş / TP / SL Çizgileri"],
                    ["show_past_markers", "Geçmiş Buy / Sell İşaretleri (Silinmez)"],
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
                  {state.all_pairs.map((p) => {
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
