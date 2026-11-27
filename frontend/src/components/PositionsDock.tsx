"use client";

import { memo, useCallback, useEffect, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { Briefcase, ChevronDown, ChevronUp, GripHorizontal, RotateCcw, ShieldCheck, Wallet, X } from "lucide-react";
import { LeverageBadge } from "@/components/LeverageBadge";
import { useSizeDisplayMode } from "@/components/MT5LotPicker";
import { OpenPositionDistressBadge } from "@/components/TradeRiskWarningBanner";
import { formatBroker, type Locale } from "@/lib/i18n";
import {
  evaluateOpenPositionDistress,
  formatSizeByDisplayMode,
  type OpenPositionDistress,
  type SizeDisplayMode,
} from "@/lib/lots";
import type { TradePosition } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

function closeReasonLabel(reason: string | null | undefined, isTr: boolean): string {
  const r = String(reason || "").toUpperCase();
  if (r.includes("TAKE_PROFIT_3")) return "TP3";
  if (r.includes("TAKE_PROFIT_2")) return "TP2";
  if (r.includes("TAKE_PROFIT_1")) return "TP1";
  if (r.includes("TRAILING")) return isTr ? "İz Süren" : "Trail";
  if (r.includes("STOP_LOSS")) return "SL";
  if (r.includes("MANUAL")) return isTr ? "Manuel" : "Manual";
  return "";
}

const PositionRow = memo(function PositionRow({
  pos,
  tab,
  locale,
  isTr,
  sizeMode,
  distress,
  onClose,
  onBreakeven,
}: {
  pos: TradePosition;
  tab: "open" | "history";
  locale: Locale;
  isTr: boolean;
  sizeMode: SizeDisplayMode;
  distress: OpenPositionDistress;
  onClose: (id: string) => void;
  onBreakeven: (id: string) => void;
}) {
  const pnl = tab === "open" ? pos.unrealized_pnl : pos.realized_pnl;
  const lev = Math.max(1, pos.leverage ?? 1);
  const marginVal = pos.margin_used ?? 0;
  const roe = marginVal > 0 ? (pnl / marginVal) * 100 : (pos.roe_pct ?? 0);
  const reasonTag = tab === "history" ? closeReasonLabel(pos.close_reason, isTr) : "";
  const isBreakeven =
    Boolean(pos.breakeven_armed) ||
    (pos.direction === "BUY" && pos.stop_loss >= pos.entry_price) ||
    (pos.direction === "SELL" && pos.stop_loss <= pos.entry_price);
  const sizeText = formatSizeByDisplayMode(
    pos.symbol,
    pos.lot_size ?? pos.quantity,
    pos.notional_size ?? pos.entry_price,
    sizeMode,
    Boolean(pos.notional_size)
  );

  return (
    <tr className="hover:bg-elevated/40">
      <td className="py-1.5 px-3 font-semibold text-ink">
        <div className="flex flex-wrap items-center gap-1.5">
          <span>{pos.symbol}</span>
          <span className="text-[10px] text-muted">
            • {pos.direction} • {pos.broker_leverage_ratio || `${Math.round(lev)}x`}
          </span>
          {reasonTag && (
            <span className="px-1.5 py-0.2 rounded bg-elevated border border-hairline text-[9px] font-sans text-gold">
              {reasonTag}
            </span>
          )}
          {tab === "open" && distress.primaryBadgeTr && (
            <span
              className={`px-1.5 py-0.2 rounded border text-[9px] font-sans font-semibold ${
                distress.severity === "critical"
                  ? "bg-short/15 border-short/50 text-short"
                  : "bg-amber-500/15 border-amber-400/50 text-amber-200"
              }`}
            >
              {distress.primaryBadgeTr}
            </span>
          )}
        </div>
      </td>
      <td className={`py-1.5 px-2 font-semibold ${pos.direction === "BUY" ? "text-long" : "text-short"}`}>
        {pos.direction}
      </td>
      <td className="py-1.5 px-2">
        <LeverageBadge leverage={lev} brokerRatio={pos.broker_leverage_ratio} locale={locale} />
      </td>
      <td className="py-1.5 px-2 text-muted font-sans">{formatBroker(pos.broker, locale)}</td>
      <td className="py-1.5 px-2 text-right text-gold font-semibold">{sizeText}</td>
      <td className="py-1.5 px-2 text-right text-ink">
        ${(pos.margin_used ?? 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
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
          <div className="inline-flex items-center justify-end gap-1">
            {distress.canMoveBreakeven && (
              <button
                type="button"
                data-testid="move-sl-breakeven-btn"
                onClick={() => onBreakeven(pos.id)}
                className="inline-flex items-center gap-0.5 px-2 py-0.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/50 text-emerald-200 font-sans text-[10px] font-semibold"
              >
                <ShieldCheck className="w-3 h-3" />
                <span>SL→BE</span>
              </button>
            )}
            <button
              onClick={() => onClose(pos.id)}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-elevated hover:bg-short/20 border border-hairline hover:border-short/40 text-ink hover:text-short font-sans text-[11px]"
            >
              <X className="w-3 h-3" />
              <span>{isTr ? "Kapat" : "Close"}</span>
            </button>
          </div>
        </td>
      )}
    </tr>
  );
});

const MobilePositionCard = memo(function MobilePositionCard({
  pos,
  tab,
  locale,
  isTr,
  sizeMode,
  distress,
  onClose,
  onBreakeven,
}: {
  pos: TradePosition;
  tab: "open" | "history";
  locale: Locale;
  isTr: boolean;
  sizeMode: SizeDisplayMode;
  distress: OpenPositionDistress;
  onClose: (id: string) => void;
  onBreakeven: (id: string) => void;
}) {
  const pnl = tab === "open" ? pos.unrealized_pnl : pos.realized_pnl;
  const lev = Math.max(1, pos.leverage ?? 1);
  const marginVal = pos.margin_used ?? 0;
  const roe = marginVal > 0 ? (pnl / marginVal) * 100 : (pos.roe_pct ?? 0);
  const isBuy = pos.direction === "BUY";
  const reasonTag = tab === "history" ? closeReasonLabel(pos.close_reason, isTr) : "";
  const isBreakeven =
    Boolean(pos.breakeven_armed) ||
    (isBuy && pos.stop_loss >= pos.entry_price) ||
    (!isBuy && pos.stop_loss <= pos.entry_price);
  const sizeText = formatSizeByDisplayMode(
    pos.symbol,
    pos.lot_size ?? pos.quantity,
    pos.notional_size ?? pos.entry_price,
    sizeMode,
    Boolean(pos.notional_size)
  );

  return (
    <div className="p-3 rounded-xl bg-[#0B0F17] border border-[#1E2636] space-y-2">
      {/* Row 1: Symbol + BUY/SELL + Lot + Leverage on left; PnL & ROE on right */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 min-w-0">
          <span className="font-mono text-xs font-bold text-ink">{pos.symbol}</span>
          <span
            className={`px-1.5 py-0.5 rounded text-[10px] font-mono font-bold ${
              isBuy ? "bg-long/15 text-long" : "bg-short/15 text-short"
            }`}
          >
            {pos.direction}
          </span>
          <span className="px-1.5 py-0.5 rounded bg-[#141C28] border border-gold/40 font-mono text-[10px] text-gold font-bold">
            {sizeText}
          </span>
          <LeverageBadge leverage={lev} brokerRatio={pos.broker_leverage_ratio} size="sm" locale={locale} />
          {reasonTag && (
            <span className="px-1.5 py-0.5 rounded bg-elevated border border-hairline text-[9px] font-sans font-semibold text-gold">
              {reasonTag}
            </span>
          )}
        </div>
        <div className={`text-right font-mono tabular-nums ${pnl >= 0 ? "text-long" : "text-short"}`}>
          <div className="text-xs font-bold">
            {pnl >= 0 ? "+" : ""}${pnl.toFixed(2)}
          </div>
          <div className="text-[10px] opacity-90">
            {roe >= 0 ? "+" : ""}%{roe.toFixed(2)} ROE
          </div>
        </div>
      </div>

      {tab === "open" && (
        <OpenPositionDistressBadge
          distress={distress}
          onMoveBreakeven={() => onBreakeven(pos.id)}
        />
      )}

      {/* Row 2: 2x2 Compact Mono Grid with Entry->Exit & Margin Proof */}
      <div className="grid grid-cols-2 gap-x-3 gap-y-1 p-2 rounded-lg bg-canvas border border-hairline/70 font-mono text-[11px] tabular-nums">
        <div className="flex items-center justify-between gap-1">
          <span className="text-muted text-[10px] font-sans">{isTr ? "Giriş" : "Entry"}</span>
          <span className="text-ink">{pos.entry_price}</span>
        </div>
        <div className="flex items-center justify-between gap-1">
          <span className="text-muted text-[10px] font-sans">
            {tab === "history" ? (isTr ? "Çıkış" : "Exit") : isTr ? "Güncel" : "Current"}
          </span>
          <span className="text-ink">{pos.current_price}</span>
        </div>
        <div className="flex items-center justify-between gap-1">
          <span className="text-muted text-[10px] font-sans">{isTr ? "Teminat" : "Margin"}</span>
          <span className="text-ink">${marginVal.toFixed(2)}</span>
        </div>
        <div className="flex items-center justify-between gap-1">
          <span className="text-muted text-[10px] font-sans">SL / TP</span>
          <span className="text-long truncate">
            <span className="text-short">{pos.stop_loss}</span>
            {isBreakeven ? " (BE)" : ""} · {pos.tp2}
          </span>
        </div>
      </div>

      {/* Row 3: Thumb-Friendly Close Action */}
      {tab === "open" && (
        <button
          type="button"
          onClick={() => onClose(pos.id)}
          className="w-full h-8 rounded-lg bg-short/15 hover:bg-short/25 border border-short/40 text-short text-xs font-semibold inline-flex items-center justify-center gap-1.5 transition-colors"
        >
          <X className="w-3.5 h-3.5" />
          <span>{isTr ? "Pozisyonu Kapat" : "Close Position"}</span>
        </button>
      )}
    </div>
  );
});

export function PositionsDock() {
  const {
    execution,
    signals,
    closePosition,
    closeAllPositions,
    movePositionBreakeven,
    resetPaperAccount,
    showToast,
    locale,
  } = useTerminalStore(
    useShallow((s) => ({
      execution: s.execution,
      signals: s.signals,
      closePosition: s.closePosition,
      closeAllPositions: s.closeAllPositions,
      movePositionBreakeven: s.movePositionBreakeven,
      resetPaperAccount: s.resetPaperAccount,
      showToast: s.showToast,
      locale: s.locale,
    }))
  );
  const [sizeMode] = useSizeDisplayMode();
  const [editSimBal, setEditSimBal] = useState(false);
  const [simBalText, setSimBalText] = useState<string>("100");
  const distressAlertedRef = useRef<Set<string>>(new Set());
  const [tab, setTab] = useState<"open" | "history">("open");
  const [compactViewport, setCompactViewport] = useState<boolean>(false);
  const [collapsed, setCollapsed] = useState<boolean>(false);
  const [heightPx, setHeightPx] = useState<number>(176);

  useEffect(() => {
    try {
      const saved = Number(window.localStorage.getItem("quantum-dock-height") || 176);
      if (Number.isFinite(saved) && saved >= 120 && saved <= 440) {
        setHeightPx(saved);
      }
    } catch {
      // ignore storage errors
    }
  }, []);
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
  const simEquity = execution?.balance?.equity ?? 100;

  const getDistress = useCallback(
    (pos: TradePosition): OpenPositionDistress => {
      if (pos.status !== "OPEN") {
        return {
          nearStop: false,
          profitEroding: false,
          trendFlipped: false,
          canMoveBreakeven: false,
          primaryBadgeTr: null,
          severity: null,
        };
      }
      const sigMatch = signals.find((s) => s.symbol === pos.symbol && s.direction !== "NEUTRAL");
      return evaluateOpenPositionDistress({
        direction: pos.direction,
        entryPrice: pos.entry_price,
        currentPrice: pos.current_price,
        stopLoss: pos.stop_loss,
        initialStopLoss: pos.initial_stop_loss,
        bestPrice: pos.best_price,
        mfeR: pos.mfe_r,
        breakevenArmed: pos.breakeven_armed,
        liveTrendOrSignalDir: sigMatch?.direction ?? null,
      });
    },
    [signals]
  );

  useEffect(() => {
    for (const p of openPositions) {
      const d = getDistress(p);
      if (d.primaryBadgeTr) {
        const key = `${p.id}:${d.primaryBadgeTr}`;
        if (!distressAlertedRef.current.has(key)) {
          distressAlertedRef.current.add(key);
          showToast(`${p.symbol}: ${d.primaryBadgeTr}`, "warn");
        }
      }
    }
  }, [openPositions, getDistress, showToast]);

  if (collapsed) {
    return (
      <section
        data-testid="positions-dock-collapsed"
        className="h-10 sm:h-11 bg-panel border-t border-hairline px-2.5 sm:px-3 flex items-center justify-between gap-2 shrink-0"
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
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-elevated hover:bg-canvas border border-hairline text-[11px] font-medium text-ink transition-colors whitespace-nowrap"
          >
            <ChevronUp className="w-3.5 h-3.5 text-gold" />
            <span>{isTr ? "Yukarı Aç" : "Open"}</span>
          </button>
        </div>
      </section>
    );
  }

  return (
    <>
      {compactViewport && (
        <div
          onClick={() => setCollapsed(true)}
          className="md:hidden fixed inset-0 z-30 bg-black/50 backdrop-blur-[1px]"
        />
      )}
      <section
        data-testid="positions-dock-expanded"
        style={compactViewport ? undefined : { height: `${heightPx}px`, transform: "translate3d(0,0,0)" }}
        className={
          compactViewport
            ? "fixed inset-x-0 bottom-[calc(58px+var(--qe-safe-bottom))] md:bottom-[var(--qe-safe-bottom)] md:left-[56px] z-40 max-h-[68dvh] md:h-[45vh] md:max-h-[45vh] rounded-t-2xl md:rounded-none bg-[#0F141C] md:bg-panel border-t border-[#253044] md:border-t-2 md:border-gold/40 shadow-2xl flex flex-col"
            : "bg-panel border-t border-hairline flex flex-col shrink-0 will-change-transform"
        }
      >
        {compactViewport && <div className="md:hidden w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />}
        {!compactViewport && (
          <div
            onPointerDown={startResize}
            title={isTr ? "Panel boyutunu sürükleyerek ayarla" : "Drag to resize dock"}
            className="h-2 w-full flex items-center justify-center cursor-ns-resize hover:bg-gold/15 transition-colors border-b border-hairline/50 shrink-0"
          >
            <GripHorizontal className="w-3.5 h-3 text-muted/60" />
          </div>
        )}
        <div className="px-3 py-1.5 border-b border-hairline flex items-center justify-between gap-2 overflow-x-auto no-scrollbar shrink-0">
          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            <button
              onClick={() => setTab("open")}
              className={`px-2 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                tab === "open" ? "bg-elevated text-ink border border-hairline" : "text-muted hover:text-ink"
              }`}
            >
              {isTr ? `Açık (${openPositions.length})` : `Open (${openPositions.length})`}
            </button>
            <button
              onClick={() => setTab("history")}
              className={`px-2 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                tab === "history"
                  ? "bg-elevated text-ink border border-hairline"
                  : "text-muted hover:text-ink"
              }`}
            >
              {isTr ? `Geçmiş (${history.length})` : `History (${history.length})`}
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
            {(execution?.guardrails.active_broker ?? "PAPER") === "PAPER" && (
              <div className="flex items-center gap-1.5 bg-canvas px-2 py-0.5 rounded border border-hairline">
                <Wallet className="w-3 h-3 text-gold shrink-0" />
                <span>Sim: <strong className="text-ink">${simEquity.toFixed(2)}</strong></span>
                {editSimBal ? (
                  <>
                    <input
                      type="text"
                      inputMode="decimal"
                      value={simBalText}
                      onChange={(e) => setSimBalText(e.target.value.replace(",", "."))}
                      onBlur={() => {
                        const p = Number(simBalText);
                        const clean = Number.isFinite(p) && simBalText.trim() !== "" ? Math.max(1, Number(p.toFixed(2))) : 1;
                        setSimBalText(String(clean));
                      }}
                      className="w-16 h-5 px-1 rounded bg-elevated border border-gold/50 text-ink text-[10px] outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        const p = Number(simBalText);
                        const clean = Number.isFinite(p) && simBalText.trim() !== "" ? Math.max(1, Number(p.toFixed(2))) : 1;
                        setSimBalText(String(clean));
                        void resetPaperAccount(clean);
                        setEditSimBal(false);
                      }}
                      className="px-1.5 py-0.5 rounded bg-gold/20 text-gold text-[10px] font-sans font-semibold"
                    >
                      Uygula
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => {
                        setSimBalText(String(execution?.balance?.starting_equity ?? 100));
                        setEditSimBal(true);
                      }}
                      className="text-[10px] text-gold hover:underline font-sans"
                    >
                      Düzenle
                    </button>
                    <button
                      type="button"
                      onClick={() => void resetPaperAccount(100)}
                      className="text-[10px] text-short hover:underline font-sans inline-flex items-center gap-0.5"
                    >
                      <RotateCcw className="w-2.5 h-2.5" />
                      <span>Sıfırla</span>
                    </button>
                  </>
                )}
              </div>
            )}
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
                <strong className="text-ink">%{execution?.guardrails.max_risk_per_trade_pct ?? 1.0}</strong>
              </span>
              <span>
                {isTr ? "Maks. Kaldıraç:" : "Max Lev:"}{" "}
                <strong className="text-gold">{execution?.guardrails.max_leverage ?? 20}x</strong>
              </span>
              <span>
                {isTr ? "Oto-İşlem:" : "Auto-Trade:"}{" "}
                <strong className={execution?.guardrails.auto_execute_enabled ? "text-long" : "text-muted"}>
                  {execution?.guardrails.auto_execute_enabled ? (isTr ? "AÇIK" : "ON") : isTr ? "KAPALI" : "OFF"}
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

        <div className="flex-1 overflow-y-auto">
          {rows.length === 0 ? (
            <div className="py-8 px-4 flex items-center justify-center text-xs text-muted text-center">
              {tab === "open"
                ? isTr
                  ? "Açık pozisyon yok. Risk boyutlu emir göndermek için onaylı bir kurulumda 'İşleme Gir' butonuna tıklayın."
                  : "No open positions. Click Execute on any qualified setup to route a risk-sized order."
                : isTr
                  ? "Henüz kapatılmış işlem kaydı yok."
                  : "No closed trades recorded yet."}
            </div>
          ) : (
            <>
              {/* Mobile Trade Cards (< md) */}
              <div className="md:hidden p-2.5 space-y-2">
                {rows.map((pos) => (
                  <MobilePositionCard
                    key={pos.id}
                    pos={pos}
                    tab={tab}
                    locale={locale}
                    isTr={isTr}
                    sizeMode={sizeMode}
                    distress={getDistress(pos)}
                    onClose={(id) => void closePosition(id)}
                    onBreakeven={(id) => void movePositionBreakeven(id)}
                  />
                ))}
              </div>

              {/* Desktop 13-Column Table (md+) */}
              <table className="hidden md:table w-full text-left border-collapse text-xs">
                <thead className="bg-canvas/70 text-muted border-b border-hairline sticky top-0">
                  <tr>
                    <th className="py-1.5 px-3 font-medium">{isTr ? "Parite" : "Pair"}</th>
                    <th className="py-1.5 px-2 font-medium">{isTr ? "Yön" : "Side"}</th>
                    <th className="py-1.5 px-2 font-medium">{isTr ? "Kaldıraç" : "Leverage"}</th>
                    <th className="py-1.5 px-2 font-medium">{isTr ? "Borsa" : "Broker"}</th>
                    <th className="py-1.5 px-2 font-medium text-right">{isTr ? "Lot / Miktar" : "Lot / Size"}</th>
                    <th className="py-1.5 px-2 font-medium text-right">{isTr ? "Teminat ($)" : "Margin ($)"}</th>
                    <th className="py-1.5 px-2 font-medium text-right">{isTr ? "Giriş" : "Entry"}</th>
                    <th className="py-1.5 px-2 font-medium text-right">
                      {tab === "history" ? (isTr ? "Çıkış" : "Exit") : isTr ? "Güncel" : "Current"}
                    </th>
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
                      sizeMode={sizeMode}
                      distress={getDistress(pos)}
                      onClose={(id) => void closePosition(id)}
                      onBreakeven={(id) => void movePositionBreakeven(id)}
                    />
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      </section>
    </>
  );
}
