"use client";

import { Play, X } from "lucide-react";
import type {
  PersonalConfig,
  PersonalSignalsResponse,
  PersonalStateResponse,
} from "@/lib/personalApi";

export type PersonalDrawerTab = "none" | "strategy" | "trades" | "settings";

export function PersonalDrawers({
  tab,
  onClose,
  state,
  signalData,
  testRunning,
  showTestMarkers,
  onToggleTestMarkers,
  onRunTest,
  onUpdateConfig,
  onCloseTrade,
}: {
  tab: PersonalDrawerTab;
  onClose: () => void;
  state: PersonalStateResponse | null;
  signalData: PersonalSignalsResponse | null;
  testRunning: boolean;
  showTestMarkers: boolean;
  onToggleTestMarkers: () => void;
  onRunTest: () => void;
  onUpdateConfig: (patch: Partial<PersonalConfig>) => void;
  onCloseTrade: (id: string) => void;
}) {
  if (tab === "none" || !state) return null;

  const cfg = state.config;
  const hit = signalData?.hit_stats;
  const latestTest = state.latest_test;

  const titleMap: Record<Exclude<PersonalDrawerTab, "none">, string> = {
    strategy: "📊 Strateji & Test (Kişisel)",
    trades: "💼 İşlemler & Borsa API",
    settings: "⚙️ Ayarlarım (Tek Seferlik)",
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
      className="fixed inset-0 z-50 bg-black/60 backdrop-blur-[1px] flex justify-end"
    >
      <aside
        onClick={(e) => e.stopPropagation()}
        className="w-[min(430px,94vw)] h-full bg-panel border-l border-hairline shadow-2xl flex flex-col"
      >
        <div className="h-12 px-4 border-b border-hairline flex items-center justify-between shrink-0">
          <h2 className="text-sm font-semibold text-gold">{titleMap[tab]}</h2>
          <button
            onClick={onClose}
            className="p-1.5 rounded hover:bg-elevated text-muted hover:text-ink"
            aria-label="Paneli Kapat"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs">
          {tab === "strategy" && (
            <>
              <div className="p-3 rounded-lg bg-canvas border border-hairline space-y-1.5">
                <div className="font-semibold text-ink">Sade Strateji Özeti</div>
                <p className="text-muted leading-relaxed">
                  Kişisel Alan stratejisi Supertrend trend yönünü, EMA 9/21 pullback bölgesini,
                  RSI(4) aşırı alım/satım korumasını ve minimum 1:1.60 Risk/Ödül kapısını kullanır.
                  Geçmiş Buy/Sell işaretleri grafikten asla silinmez.
                </p>
                {hit && (
                  <div className="pt-2 grid grid-cols-3 gap-2 font-mono tabular-nums text-center">
                    <div className="p-2 rounded bg-elevated border border-hairline">
                      <div className="text-[10px] text-muted">Toplam İşaret</div>
                      <div className="text-sm font-bold text-ink">{hit.total_signals}</div>
                    </div>
                    <div className="p-2 rounded bg-elevated border border-hairline">
                      <div className="text-[10px] text-muted">Çözülen</div>
                      <div className="text-sm font-bold text-ink">{hit.resolved}</div>
                    </div>
                    <div className="p-2 rounded bg-elevated border border-hairline">
                      <div className="text-[10px] text-muted">İsabet Oranı</div>
                      <div className="text-sm font-bold text-long">%{hit.win_rate_pct}</div>
                    </div>
                  </div>
                )}
              </div>

              <div className="p-3 rounded-lg bg-canvas border border-hairline space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="font-semibold text-ink">Seçili Parite Test Motoru</div>
                    <div className="text-[11px] text-muted">
                      Yalnızca: {cfg.enabled_pairs.join(", ")} (Pro 17 pariteyi etkilemez)
                    </div>
                  </div>
                  <button
                    onClick={onRunTest}
                    disabled={testRunning}
                    className="h-8 px-3 rounded bg-long/20 hover:bg-long/30 border border-long/50 text-long font-semibold inline-flex items-center gap-1.5 disabled:opacity-50 shrink-0"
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

                    <label className="flex items-center justify-between p-2 rounded bg-elevated border border-hairline cursor-pointer">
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
                          className="p-2.5 rounded bg-elevated border border-hairline flex items-center justify-between font-mono tabular-nums"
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

          {tab === "trades" && (
            <>
              <div className="p-3 rounded-lg bg-canvas border border-hairline space-y-2">
                <div className="font-semibold text-ink">Bağlı Borsa / Aracı Kurum API Durumu</div>
                <div className="grid grid-cols-1 gap-1.5 font-mono text-[11px]">
                  <div className="flex items-center justify-between p-2 rounded bg-elevated border border-hairline">
                    <span>XM MT5 (Altın / FX)</span>
                    <span className={state.brokers.xm_mt5.connected ? "text-long" : "text-gold"}>
                      {state.brokers.xm_mt5.connected ? "BAĞLI" : "Paper Yedek Hazır"}
                    </span>
                  </div>
                  <div className="flex items-center justify-between p-2 rounded bg-elevated border border-hairline">
                    <span>CCXT Kripto (Binance / Bybit)</span>
                    <span className={state.brokers.ccxt.connected ? "text-long" : "text-gold"}>
                      {state.brokers.ccxt.connected ? "BAĞLI" : "Paper Yedek Hazır"}
                    </span>
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <div className="font-semibold text-ink">Açık İşlemler ({state.open_trades.length})</div>
                {state.open_trades.length === 0 ? (
                  <div className="p-3 rounded bg-canvas border border-hairline text-muted text-center">
                    Açık kişisel pozisyon yok. Grafik altındaki AL / SAT butonlarıyla anında işlem açabilirsiniz.
                  </div>
                ) : (
                  state.open_trades.map((t) => (
                    <div key={t.id} className="p-2.5 rounded bg-canvas border border-hairline space-y-1.5 font-mono">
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
                          className="px-2 py-0.5 rounded bg-short/15 border border-short/40 text-short font-sans hover:bg-short/25"
                        >
                          Kapat
                        </button>
                      </div>
                    </div>
                  ))
                )}
              </div>

              <div className="space-y-2">
                <div className="font-semibold text-ink">Kapanan İşlem Geçmişi ({state.closed_trades.length})</div>
                {state.closed_trades.slice(0, 15).map((t) => (
                  <div
                    key={t.id}
                    className="p-2 rounded bg-canvas border border-hairline flex items-center justify-between font-mono text-[11px]"
                  >
                    <div>
                      <span className="font-semibold text-ink">{t.symbol}</span>{" "}
                      <span className={t.direction === "BUY" ? "text-long" : "text-short"}>{t.direction}</span>{" "}
                      <span className="text-muted">({t.broker})</span>
                    </div>
                    <span className={t.realized_pnl >= 0 ? "text-long" : "text-short"}>
                      {t.realized_pnl >= 0 ? "+" : ""}${t.realized_pnl.toFixed(2)}
                    </span>
                  </div>
                ))}
              </div>
            </>
          )}

          {tab === "settings" && (
            <div className="space-y-4">
              <div className="p-3 rounded-lg bg-canvas border border-hairline space-y-2.5">
                <div className="font-semibold text-gold">1. Çalışma & Borsa Modu</div>

                <label className="flex items-center justify-between cursor-pointer">
                  <span>🌙 Otonom Mod (Gece / 7/24 Sadece Seçili Pariteler)</span>
                  <input
                    type="checkbox"
                    checked={cfg.autonomous_mode}
                    onChange={(e) => onUpdateConfig({ autonomous_mode: e.target.checked })}
                    className="accent-gold w-4 h-4"
                  />
                </label>

                <div className="flex items-center justify-between gap-2">
                  <span>İşlem Yönlendirmesi</span>
                  <div className="flex rounded border border-hairline bg-elevated p-0.5 text-[11px]">
                    <button
                      onClick={() => onUpdateConfig({ execution_mode: "PAPER" })}
                      className={`px-2 py-1 rounded ${
                        cfg.execution_mode === "PAPER" ? "bg-gold/20 text-gold font-semibold" : "text-muted"
                      }`}
                    >
                      Test / Kâğıt
                    </button>
                    <button
                      onClick={() => onUpdateConfig({ execution_mode: "BROKER_API" })}
                      className={`px-2 py-1 rounded ${
                        cfg.execution_mode === "BROKER_API" ? "bg-long/20 text-long font-semibold" : "text-muted"
                      }`}
                    >
                      Kayıtlı Borsa API
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 pt-1">
                  <div>
                    <label className="block text-[11px] text-muted mb-1">İşlem Başı Risk (%)</label>
                    <input
                      type="number"
                      step={0.1}
                      min={0.1}
                      max={2.0}
                      value={cfg.risk_pct}
                      onChange={(e) => onUpdateConfig({ risk_pct: Number(e.target.value) })}
                      className="w-full h-8 px-2 rounded bg-elevated border border-hairline font-mono text-ink"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-muted mb-1">Maks. Kaldıraç (1x–5x)</label>
                    <select
                      value={cfg.max_leverage}
                      onChange={(e) => onUpdateConfig({ max_leverage: Number(e.target.value) })}
                      className="w-full h-8 px-2 rounded bg-elevated border border-hairline font-mono text-ink"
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

              <div className="p-3 rounded-lg bg-canvas border border-hairline space-y-2">
                <div className="font-semibold text-gold">2. Grafik Göstergeleri & İşaretler</div>
                {(
                  [
                    ["show_tp_sl_lines", "Grafikte TP / SL / Giriş Çizgileri"],
                    ["show_past_markers", "Geçmiş Buy / Sell İşaretleri (Silinmez)"],
                    ["show_supertrend", "Supertrend Trend Çizgisi"],
                    ["show_rsi_bands", "RSI Bantları Kanalı"],
                    ["show_stoch_rsi", "Stoch RSI Alt Paneli"],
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

              <div className="p-3 rounded-lg bg-canvas border border-hairline space-y-2">
                <div className="font-semibold text-gold">3. Seçili Paritelerim ({cfg.enabled_pairs.length})</div>
                <div className="grid grid-cols-2 gap-1.5">
                  {state.all_pairs.map((p) => {
                    const active = cfg.enabled_pairs.includes(p.symbol);
                    return (
                      <button
                        key={p.symbol}
                        onClick={() => togglePair(p.symbol)}
                        className={`px-2.5 py-1.5 rounded border text-left transition-colors ${
                          active
                            ? "bg-gold/15 border-gold/50 text-ink font-semibold"
                            : "bg-elevated border-hairline text-muted hover:text-ink"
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
