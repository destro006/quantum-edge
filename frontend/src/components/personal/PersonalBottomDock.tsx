"use client";

import { useState } from "react";
import { ChevronUp, Play } from "lucide-react";
import { useSizeDisplayMode } from "@/components/MT5LotPicker";
import { OpenPositionDistressBadge } from "@/components/TradeRiskWarningBanner";
import { evaluateOpenPositionDistress, formatSizeByDisplayMode } from "@/lib/lots";
import type {
  PersonalChartMarker,
  PersonalTestRun,
  PersonalTrade,
} from "@/lib/personalApi";

type BottomTab = "open" | "signals" | "test";

export function PersonalBottomDock({
  openTrades,
  markers,
  latestTest,
  testRunning,
  showTestMarkers,
  liveTrendBySymbol = {},
  onToggleTestMarkers,
  onRunTest,
  onCloseTrade,
  onBreakevenTrade,
}: {
  openTrades: PersonalTrade[];
  markers: PersonalChartMarker[];
  latestTest: PersonalTestRun | null;
  testRunning: boolean;
  showTestMarkers: boolean;
  liveTrendBySymbol?: Record<string, string | null>;
  onToggleTestMarkers: () => void;
  onRunTest: () => void;
  onCloseTrade: (id: string) => void;
  onBreakevenTrade?: (id: string) => void;
}) {
  const [sizeMode] = useSizeDisplayMode();
  const [expanded, setExpanded] = useState(false);
  const [tab, setTab] = useState<BottomTab>("open");

  const selectTab = (next: BottomTab) => {
    if (tab === next && expanded) {
      setExpanded(false);
    } else {
      setTab(next);
      setExpanded(true);
    }
  };

  return (
    <section
      data-testid="personal-bottom-dock"
      className="hidden md:flex shrink-0 bg-[#0B0F17] border-t border-[#1E2636] flex-col"
    >
      {/* Clean 38px Collapsed Header Strip */}
      <div className="h-[38px] px-2.5 flex items-center justify-between gap-2 overflow-x-auto no-scrollbar">
        <div className="flex items-center gap-1 shrink-0">
          {(
            [
              ["open", `Açık İşlemler (${openTrades.length})`],
              ["signals", `Sinyal Geçmişi (${markers.length})`],
              ["test", "Strateji Testi"],
            ] as [BottomTab, string][]
          ).map(([id, label]) => {
            const active = expanded && tab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => selectTab(id)}
                className={`h-7 px-2.5 rounded-md text-[11px] font-medium whitespace-nowrap transition-colors ${
                  active
                    ? "bg-[#151C26] text-gold border border-gold/40"
                    : "text-muted hover:text-ink hover:bg-[#111824]"
                }`}
              >
                {label}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="h-7 px-2 rounded-md text-[11px] text-muted hover:text-ink inline-flex items-center gap-1 shrink-0 whitespace-nowrap"
        >
          <span className="hidden sm:inline">{expanded ? "Daralt" : "Genişlet"}</span>
          <ChevronUp className={`w-3.5 h-3.5 transition-transform ${expanded ? "rotate-180" : ""}`} />
        </button>
      </div>

      {/* Expanded 220px Content Pane */}
      {expanded && (
        <div className="h-[220px] border-t border-[#1E2636] overflow-y-auto p-2.5 bg-[#080B0F] text-xs">
          {tab === "open" && (
            <>
              {openTrades.length === 0 ? (
                <div className="h-full flex items-center justify-center text-muted text-[11px]">
                  Açık kişisel pozisyon yok. Sağ panelden tek tıkla işlem açabilirsiniz.
                </div>
              ) : (
                <div className="space-y-1.5">
                  {openTrades.map((t) => {
                    const distress = evaluateOpenPositionDistress({
                      direction: t.direction,
                      entryPrice: t.entry_price,
                      currentPrice: t.current_price,
                      stopLoss: t.stop_loss,
                      initialStopLoss: t.initial_stop_loss,
                      bestPrice: t.best_price,
                      breakevenArmed: t.breakeven_armed,
                      liveTrendOrSignalDir: liveTrendBySymbol[t.symbol] ?? null,
                    });
                    const sizeText = formatSizeByDisplayMode(
                      t.symbol,
                      t.lot_size ?? t.quantity,
                      t.notional_size ?? t.entry_price,
                      sizeMode,
                      Boolean(t.notional_size)
                    );
                    return (
                    <div
                      key={t.id}
                      className="px-3 py-2 rounded-lg bg-[#0F141C] border border-[#1E2636] space-y-1 font-mono text-[11px]"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-ink">{t.symbol}</span>
                          <span className={t.direction === "BUY" ? "text-long font-bold" : "text-short font-bold"}>
                            {t.direction}
                          </span>
                          <span className="px-1.5 py-0.2 rounded bg-[#141C28] border border-gold/40 text-[10px] text-gold font-bold">
                            {sizeText}
                          </span>
                          <span className="text-muted">
                            {t.broker_leverage_ratio || `${Math.round(t.leverage)}x`} · {t.broker}
                          </span>
                        </div>

                        <div className="text-muted">
                          Giriş {t.entry_price} · SL {t.stop_loss} · TP {t.tp2}
                        </div>

                        <div className="flex items-center gap-2.5 ml-auto">
                          <span className={t.unrealized_pnl >= 0 ? "text-long font-bold" : "text-short font-bold"}>
                            {t.unrealized_pnl >= 0 ? "+" : ""}${t.unrealized_pnl.toFixed(2)} ({t.roe_pct >= 0 ? "+" : ""}
                            %{t.roe_pct.toFixed(1)})
                          </span>
                          <button
                            type="button"
                            onClick={() => onCloseTrade(t.id)}
                            className="h-6 px-2 rounded bg-short/15 hover:bg-short/25 border border-short/40 text-short font-sans text-[10px]"
                          >
                            1-Tık Kapat
                          </button>
                        </div>
                      </div>
                      <OpenPositionDistressBadge
                        distress={distress}
                        onMoveBreakeven={
                          onBreakevenTrade ? () => onBreakevenTrade(t.id) : undefined
                        }
                      />
                    </div>
                  );
                  })}
                </div>
              )}
            </>
          )}

          {tab === "signals" && (
            <div className="space-y-1">
              {markers
                .slice()
                .reverse()
                .slice(0, 25)
                .map((m) => (
                  <div
                    key={m.id}
                    className="px-3 py-1.5 rounded-lg bg-[#0F141C] border border-[#1E2636] flex items-center justify-between gap-2 font-mono text-[11px]"
                  >
                    <div className="flex items-center gap-2">
                      <span className={m.direction === "BUY" ? "text-long font-bold" : "text-short font-bold"}>
                        {m.direction}
                        {m.confidence_pct ? ` %${m.confidence_pct}` : ""}
                      </span>
                      <span className="text-ink">{m.entry_price}</span>
                      <span className="text-muted">SL {m.sl_price} / TP {m.tp2_price}</span>
                    </div>
                    <span
                      className={
                        m.outcome_r > 0
                          ? "text-long font-bold"
                          : m.outcome_r < 0
                            ? "text-short font-bold"
                            : "text-gold"
                      }
                    >
                      {m.status === "ACTIVE"
                        ? "AKTİF"
                        : `${m.outcome_r >= 0 ? "+" : ""}${m.outcome_r.toFixed(1)}R`}
                    </span>
                  </div>
                ))}
            </div>
          )}

          {tab === "test" && (
            <div className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] text-muted">
                  Seçili kişisel paritelerde izole Walk-Forward testi çalıştırır.
                </span>
                <div className="flex items-center gap-2">
                  {latestTest && (
                    <label className="inline-flex items-center gap-1.5 text-[11px] text-ink cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showTestMarkers}
                        onChange={onToggleTestMarkers}
                        className="accent-gold"
                      />
                      <span>Grafikte Test İşaretleri</span>
                    </label>
                  )}
                  <button
                    type="button"
                    onClick={onRunTest}
                    disabled={testRunning}
                    className="h-7 px-2.5 rounded-lg bg-long/20 hover:bg-long/30 border border-long/50 text-long text-[11px] font-semibold inline-flex items-center gap-1 disabled:opacity-50"
                  >
                    <Play className="w-3 h-3" />
                    <span>{testRunning ? "Test Ediliyor..." : "Testi Çalıştır"}</span>
                  </button>
                </div>
              </div>

              {latestTest && (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5 font-mono">
                  {latestTest.pairs.map((p) => (
                    <div
                      key={p.symbol}
                      className="p-2 rounded-lg bg-[#0F141C] border border-[#1E2636] flex items-center justify-between text-[11px]"
                    >
                      <div>
                        <div className="font-bold text-ink">{p.symbol}</div>
                        <div className="text-[10px] text-muted">
                          {p.trades} işlem · WR %{p.win_rate_pct} · PF {p.profit_factor.toFixed(2)}
                        </div>
                      </div>
                      <span className={p.net_profit_pct >= 0 ? "text-long font-bold" : "text-short font-bold"}>
                        {p.net_profit_pct >= 0 ? "+" : ""}
                        %{p.net_profit_pct.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
