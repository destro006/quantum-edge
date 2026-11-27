"use client";

import { memo, useCallback, useEffect, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { Briefcase, ChevronDown, ChevronUp, GripHorizontal, X } from "lucide-react";
import { LeverageBadge } from "@/components/LeverageBadge";
import { formatBroker, formatDirection, type Locale } from "@/lib/i18n";
import type { TradePosition } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

const PositionRow = memo(function PositionRow({
  pos,
  tab,
  locale,
  isTr,
  onClose,
}: {
  pos: TradePosition;
  tab: "open" | "history";
  locale: Locale;
  isTr: boolean;
  onClose: (id: string) => void;
}) {
  const pnl = tab === "open" ? pos.unrealized_pnl : pos.realized_pnl;
  const roe = pos.roe_pct ?? 0;
  const lev = pos.leverage ?? 1;
  const isBreakeven =
    (pos.direction === "BUY" && pos.stop_loss >= pos.entry_price) ||
    (pos.direction === "SELL" && pos.stop_loss <= pos.entry_price);

  return (
    <tr className="hover:bg-elevated/40">
      <td className="py-1.5 px-3 font-semibold text-ink">
        <div className="flex items-center gap-1.5">
          <span>{pos.symbol}</span>
          <span className="text-[10px] text-muted">
            • {formatDirection(pos.direction, locale)} • {Math.round(lev)}x
          </span>
        </div>
      </td>
      <td className={`py-1.5 px-2 font-semibold ${pos.direction === "BUY" ? "text-long" : "text-short"}`}>
        {formatDirection(pos.direction, locale)}
      </td>
      <td className="py-1.5 px-2">
        <LeverageBadge leverage={lev} brokerRatio={pos.broker_leverage_ratio} locale={locale} />
      </td>
      <td className="py-1.5 px-2 text-muted font-sans">{formatBroker(pos.broker, locale)}</td>
      <td className="py-1.5 px-2 text-right text-ink">{pos.quantity}</td>
      <td className="py-1.5 px-2 text-right text-ink">
        ${(pos.margin_used ?? 0).toLocaleString("en-US", { minimumFractionDigits: 0, maximumFractionDigits: 0 })}
      </td>
      <td className="py-1.5 px-2 text-right text-ink">{pos.entry_price}</td>
      <td className="py-1.5 px-2 text-right text-ink">{pos.current_price}</td>
      <td className="py-1.5 px-2 text-right text-short">
        {pos.stop_loss}
        {pos.tp1_hit && (
          <span className="ml-1 px-1 py-0.5 rounded bg-long/15 border border-long/40 text-[9px] font-sans font-semibold text-long">
            TP1 ✓
          </span>
        )}
        {isBreakeven && (
          <span className="ml-1 text-[9px] font-sans text-long">({isTr ? "Başa Baş" : "BE"})</span>
        )}
      </td>
      <td className="py-1.5 px-2 text-right text-short/80">
        {pos.liquidation_price ? pos.liquidation_price : "—"}
      </td>
      <td className="py-1.5 px-2 text-right text-long">
        {pos.tp1} / {pos.tp2}
      </td>
      <td className={`py-1.5 px-3 text-right font-semibold ${pnl >= 0 ? "text-long" : "text-short"}`}>
        <span>
          {pnl >= 0 ? "+" : ""}${pnl.toFixed(2)}
        </span>
        <span className="ml-1.5 text-[10px] font-normal opacity-90">
          | {roe >= 0 ? "+" : ""}%{roe.toFixed(1)} ROE
        </span>
      </td>
      {tab === "open" && (
        <td className="py-1.5 px-3 text-right">
          <button
            onClick={() => onClose(pos.id)}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-elevated hover:bg-short/20 border border-hairline hover:border-short/40 text-ink hover:text-short font-sans text-[11px]"
          >
            <X className="w-3 h-3" />
            <span>{isTr ? "Kapat" : "Close"}</span>
          </button>
        </td>
      )}
    </tr>
  );
});

export function PositionsDock() {
  const { execution, closePosition, closeAllPositions, locale } = useTerminalStore(
    useShallow((s) => ({
      execution: s.execution,
      closePosition: s.closePosition,
      closeAllPositions: s.closeAllPositions,
      locale: s.locale,
    }))
  );
  const [tab, setTab] = useState<"open" | "history">("open");
  const [compactViewport, setCompactViewport] = useState<boolean>(false);
  const [collapsed, setCollapsed] = useState<boolean>(false);
  const [heightPx, setHeightPx] = useState<number>(() => {
    if (typeof window === "undefined") return 176;
    const saved = Number(window.localStorage.getItem("quantum-dock-height") || 176);
    return Number.isFinite(saved) && saved >= 120 && saved <= 440 ? saved : 176;
  });
  const draggingRef = useRef(false);
  const startYRef = useRef(0);
  const startHRef = useRef(176);
  const isTr = locale === "tr";

  useEffect(() => {
    const syncCompact = () => {
      const isCompact = window.innerWidth < 1280 || window.innerHeight < 860;
      setCompactViewport((prev) => {
        if (prev !== isCompact) {
          setCollapsed(isCompact);
        }
        return isCompact;
      });
    };
    syncCompact();
    window.addEventListener("resize", syncCompact);
    return () => window.removeEventListener("resize", syncCompact);
  }, []);

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      if (!draggingRef.current) return;
      const dy = startYRef.current - e.clientY;
      const next = Math.max(120, Math.min(440, startHRef.current + dy));
      setHeightPx(next);
    };
    const onUp = () => {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      try {
        window.localStorage.setItem("quantum-dock-height", String(heightPx));
      } catch {
        // ignore storage failure
      }
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [heightPx]);

  const startResize = useCallback(
    (e: React.PointerEvent) => {
      draggingRef.current = true;
      startYRef.current = e.clientY;
      startHRef.current = heightPx;
    },
    [heightPx]
  );

  const openPositions = execution?.open_positions ?? [];
  const history = execution?.history ?? [];
  const rows = tab === "open" ? openPositions : history;
  const maxPos = execution?.guardrails.max_open_positions ?? null;
  const totalUnrealizedPnl = openPositions.reduce((acc, p) => acc + (p.unrealized_pnl ?? 0), 0);

  if (collapsed) {
    return (
      <section
        data-testid="positions-dock-collapsed"
        className="h-11 bg-panel border-t border-hairline px-3 flex items-center justify-between gap-2 shrink-0"
      >
        <div className="flex items-center gap-2 min-w-0">
          <Briefcase className="w-3.5 h-3.5 text-gold shrink-0" />
          <span className="text-xs font-semibold text-ink whitespace-nowrap">
            {isTr ? `Açık Pozisyonlar (${openPositions.length})` : `Open Positions (${openPositions.length})`}
          </span>
          <span
            className={`text-xs font-mono font-semibold tabular-nums whitespace-nowrap ${
              totalUnrealizedPnl >= 0 ? "text-long" : "text-short"
            }`}
          >
            {totalUnrealizedPnl >= 0 ? "+" : ""}${totalUnrealizedPnl.toFixed(2)}
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="hidden sm:inline text-[11px] font-mono text-muted">
            {formatBroker(execution?.guardrails.active_broker ?? "PAPER", locale)}
          </span>
          <button
            type="button"
            onClick={() => setCollapsed(false)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-elevated hover:bg-canvas border border-hairline text-[11px] font-medium text-ink transition-colors whitespace-nowrap"
          >
            <ChevronUp className="w-3.5 h-3.5 text-gold" />
            <span>{isTr ? "Aç" : "Open"}</span>
          </button>
        </div>
      </section>
    );
  }

  return (
    <section
      data-testid="positions-dock-expanded"
      style={compactViewport ? undefined : { height: `${heightPx}px`, transform: "translate3d(0,0,0)" }}
      className={
        compactViewport
          ? "fixed inset-x-0 bottom-14 md:bottom-0 md:left-[56px] z-40 h-[45vh] max-h-[45vh] bg-panel border-t-2 border-gold/40 shadow-2xl flex flex-col"
          : "bg-panel border-t border-hairline flex flex-col shrink-0 will-change-transform"
      }
    >
      {!compactViewport && (
        <div
          onPointerDown={startResize}
          title={isTr ? "Panel boyutunu sürükleyerek ayarla" : "Drag to resize dock"}
          className="h-2 w-full flex items-center justify-center cursor-ns-resize hover:bg-gold/15 transition-colors border-b border-hairline/50 shrink-0"
        >
          <GripHorizontal className="w-3.5 h-3 text-muted/60" />
        </div>
      )}
      <div className="px-3 py-1.5 border-b border-hairline flex items-center justify-between gap-2 overflow-x-auto no-scrollbar">
        <div className="flex items-center gap-2 shrink-0">
          <button
            onClick={() => setTab("open")}
            className={`px-2 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap ${
              tab === "open" ? "bg-elevated text-ink border border-hairline" : "text-muted hover:text-ink"
            }`}
          >
            {isTr ? `Açık Pozisyonlar (${openPositions.length})` : `Open Positions (${openPositions.length})`}
          </button>
          <button
            onClick={() => setTab("history")}
            className={`px-2 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap ${
              tab === "history"
                ? "bg-elevated text-ink border border-hairline"
                : "text-muted hover:text-ink"
            }`}
          >
            {isTr ? `İşlem Geçmişi (${history.length})` : `Trade History (${history.length})`}
          </button>
          {tab === "open" && openPositions.length > 0 && (
            <button
              onClick={() => void closeAllPositions()}
              className="px-2 py-0.5 rounded text-[11px] font-medium bg-short/15 hover:bg-short/25 border border-short/40 text-short transition-colors whitespace-nowrap"
            >
              {isTr ? "Tümünü Kapat" : "Close All"}
            </button>
          )}
        </div>

        <div className="text-[11px] font-mono text-muted flex items-center gap-3 tabular-nums shrink-0">
          <div className="hidden lg:flex items-center gap-3">
            <span>
              {isTr ? "Borsa:" : "Broker:"}{" "}
              <strong className="text-ink">
                {formatBroker(execution?.guardrails.active_broker ?? "PAPER", locale)}
              </strong>
            </span>
            <span>
              {isTr ? "Limit:" : "Limit:"}{" "}
              <strong className="text-long">
                {maxPos == null || maxPos <= 0 ? (isTr ? "Sınırsız" : "Unlimited") : maxPos}
              </strong>
            </span>
            <span>
              {isTr ? "Risk/İşlem:" : "Risk/Trade:"}{" "}
              <strong className="text-ink">
                %{execution?.guardrails.max_risk_per_trade_pct ?? 1.0}
              </strong>
            </span>
            <span>
              {isTr ? "Maks. Kaldıraç:" : "Max Lev:"}{" "}
              <strong className="text-gold">{execution?.guardrails.max_leverage ?? 20}x</strong>
            </span>
            <span>
              {isTr ? "Oto-İşlem:" : "Auto-Trade:"}{" "}
              <strong
                className={
                  execution?.guardrails.auto_execute_enabled ? "text-long" : "text-muted"
                }
              >
                {execution?.guardrails.auto_execute_enabled
                  ? isTr ? "AÇIK" : "ON"
                  : isTr ? "KAPALI" : "OFF"}
              </strong>
            </span>
          </div>
          <button
            type="button"
            onClick={() => setCollapsed(true)}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-elevated hover:bg-canvas border border-hairline text-[11px] font-sans font-medium text-ink transition-colors whitespace-nowrap"
          >
            <ChevronDown className="w-3.5 h-3.5 text-gold" />
            <span>{isTr ? "Küçült" : "Minimize"}</span>
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-auto">
        {rows.length === 0 ? (
          <div className="h-full flex items-center justify-center text-xs text-muted px-4 text-center">
            {tab === "open"
              ? isTr
                ? "Açık pozisyon yok. Risk boyutlu emir göndermek için onaylı bir kurulumda 'İşleme Gir' butonuna tıklayın."
                : "No open positions. Click Execute on any qualified setup to route a risk-sized order."
              : isTr
                ? "Henüz kapatılmış işlem kaydı yok."
                : "No closed trades recorded yet."}
          </div>
        ) : (
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-canvas/70 text-muted border-b border-hairline sticky top-0">
              <tr>
                <th className="py-1.5 px-3 font-medium">{isTr ? "Parite" : "Pair"}</th>
                <th className="py-1.5 px-2 font-medium">{isTr ? "Yön" : "Side"}</th>
                <th className="py-1.5 px-2 font-medium">{isTr ? "Kaldıraç" : "Leverage"}</th>
                <th className="py-1.5 px-2 font-medium">{isTr ? "Borsa" : "Broker"}</th>
                <th className="py-1.5 px-2 font-medium text-right">{isTr ? "Miktar" : "Size"}</th>
                <th className="py-1.5 px-2 font-medium text-right">{isTr ? "Teminat ($)" : "Margin ($)"}</th>
                <th className="py-1.5 px-2 font-medium text-right">{isTr ? "Giriş" : "Entry"}</th>
                <th className="py-1.5 px-2 font-medium text-right">{isTr ? "Güncel" : "Current"}</th>
                <th className="py-1.5 px-2 font-medium text-right">SL</th>
                <th className="py-1.5 px-2 font-medium text-right">{isTr ? "Likidasyon" : "Liq."}</th>
                <th className="py-1.5 px-2 font-medium text-right">TP1 / TP2</th>
                <th className="py-1.5 px-3 font-medium text-right">{isTr ? "Kâr/Zarar ($ | % ROE)" : "PnL ($ | % ROE)"}</th>
                {tab === "open" && <th className="py-1.5 px-3 font-medium text-right">{isTr ? "İşlem" : "Action"}</th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/50 font-mono tabular-nums">
              {rows.map((pos) => (
                <PositionRow
                  key={pos.id}
                  pos={pos}
                  tab={tab}
                  locale={locale}
                  isTr={isTr}
                  onClose={(id) => void closePosition(id)}
                />
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}
