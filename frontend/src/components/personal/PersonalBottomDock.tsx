"use client";

import { AdminOnly, useAuth } from "@/components/auth/AuthProvider";
import { InlineAiAuthGate } from "@/components/auth/InlineAiAuthGate";
import { openRightSideAiAutopilotTab } from "@/lib/autopilotApi";
import { useState } from "react";
import Link from "next/link";
import { ChevronUp, FlaskConical } from "lucide-react";
import { useSizeDisplayMode } from "@/components/MT5LotPicker";
import { OpenPositionDistressBadge } from "@/components/TradeRiskWarningBanner";
import { buildWorkspaceHref, saveSharedPairContext } from "@/components/WorkspaceSwitcher";
import { evaluateOpenPositionDistress, formatSizeByDisplayMode } from "@/lib/lots";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";
import type { PersonalChartMarker, PersonalTrade } from "@/lib/personalApi";

type BottomTab = "open" | "signals" | "ai";

export function PersonalBottomDock({
  openTrades,
  markers,
  activeSymbol,
  activeTimeframe,
  liveTrendBySymbol = {},
  onCloseTrade,
  onBreakevenTrade,
}: {
  openTrades: PersonalTrade[];
  markers: PersonalChartMarker[];
  activeSymbol?: string;
  activeTimeframe?: string;
  liveTrendBySymbol?: Record<string, string | null>;
  onCloseTrade: (id: string) => void;
  onBreakevenTrade?: (id: string) => void;
}) {
  const [sizeMode] = useSizeDisplayMode();
  const [expanded, setExpanded] = useState(false);
  const [tab, setTab] = useState<BottomTab>("open");
  const { user } = useAuth();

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
              ["open", `Açık Gerçek İşlemler (${openTrades.length})`],
              ["signals", `Sinyal Geçmişi (${markers.length})`],
              ["ai", "🧠 AI"],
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

        <div className="flex items-center gap-1.5 shrink-0">
          <AdminOnly><Link
            href={buildWorkspaceHref("/test", activeSymbol, activeTimeframe)}
            onClick={() => saveSharedPairContext(activeSymbol, activeTimeframe)}
            className="h-7 px-2.5 rounded-md bg-[#38BDF8]/12 hover:bg-[#38BDF8]/22 border border-[#38BDF8]/45 text-[#38BDF8] text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap"
          >
            <FlaskConical className="w-3 h-3" />
            <span>Test &amp; Simülasyon</span>
          </Link></AdminOnly>

          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="h-7 px-2 rounded-md text-[11px] text-muted hover:text-ink inline-flex items-center gap-1 shrink-0 whitespace-nowrap"
          >
            <span className="hidden sm:inline">{expanded ? "Daralt" : "Genişlet"}</span>
            <ChevronUp className={`w-3.5 h-3.5 transition-transform ${expanded ? "rotate-180" : ""}`} />
          </button>
        </div>
      </div>

      {/* Expanded 220px Content Pane */}
      {expanded && (
        <div className="h-[220px] border-t border-[#1E2636] overflow-y-auto p-2.5 bg-[#080B0F] text-xs">
          {tab === "open" && (
            <>
              {openTrades.length === 0 ? (
                <div className="h-full flex items-center justify-center text-muted text-[11px]">
                  Açık gerçek borsa pozisyonu yok. Sanal denemeler için üst menüden 🧪 Test &amp; Simülasyon alanını kullanabilirsiniz.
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
                            <span className={(isFiniteNum(t.unrealized_pnl) ? t.unrealized_pnl : 0) >= 0 ? "text-long font-bold" : "text-short font-bold"}>
                              {(isFiniteNum(t.unrealized_pnl) ? t.unrealized_pnl : 0) >= 0 ? "+" : ""}${fmtFixed(t.unrealized_pnl, 2, "0.00")} ({(isFiniteNum(t.roe_pct) ? t.roe_pct : 0) >= 0 ? "+" : ""}
                              %{fmtFixed(t.roe_pct, 1, "0.0")})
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

          {tab === "ai" && (
            <div data-testid="personal-bottom-ai" className="max-w-xl mx-auto">
              {!user ? (
                <InlineAiAuthGate compact title="🧠 Kişisel AI Bot üyelere açık" />
              ) : (
                <div className="space-y-2 text-[12px] text-ink">
                  <div className="font-semibold text-gold">🧠 Kişisel AI Bot</div>
                  <div className="text-muted">
                    {activeSymbol} · {activeTimeframe} için AI Otopilot ayarları ve canlı durum sağ panelde.
                  </div>
                  <button
                    type="button"
                    data-testid="personal-bottom-ai-open"
                    onClick={() => openRightSideAiAutopilotTab("PERSONAL")}
                    className="h-8 px-3 rounded-lg bg-[#38BDF8]/15 border border-[#38BDF8]/50 text-[#38BDF8] font-semibold"
                  >
                    🤖 AI Otopilot Panelini Aç
                  </button>
                </div>
              )}
            </div>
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
                        (isFiniteNum(m.outcome_r) ? m.outcome_r : 0) > 0
                          ? "text-long font-bold"
                          : (isFiniteNum(m.outcome_r) ? m.outcome_r : 0) < 0
                            ? "text-short font-bold"
                            : "text-gold"
                      }
                    >
                      {m.status === "ACTIVE"
                        ? "AKTİF"
                        : `${(isFiniteNum(m.outcome_r) ? m.outcome_r : 0) >= 0 ? "+" : ""}${fmtFixed(m.outcome_r, 1, "0.0")}R`}
                    </span>
                  </div>
                ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
