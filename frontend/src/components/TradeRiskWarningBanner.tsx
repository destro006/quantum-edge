"use client";

import { AlertTriangle, ShieldAlert, ShieldCheck, Target } from "lucide-react";
import {
  formatLotLabel,
  type OpenPositionDistress,
  type PreTradeDangerItem,
} from "@/lib/lots";

export function TradeRiskWarningBanner({
  symbol,
  warnings,
  onApplySafeLot,
}: {
  symbol: string;
  warnings: PreTradeDangerItem[];
  onApplySafeLot?: (safeLot: number) => void;
}) {
  if (!warnings || warnings.length === 0) return null;

  const hasCritical = warnings.some((w) => w.severity === "critical");
  const primary = warnings[0];
  const safeLotItem = warnings.find((w) => w.safeLotSuggestion !== undefined);

  return (
    <div
      data-testid="trade-risk-warning-banner"
      role="alert"
      className={`rounded-xl border p-2.5 space-y-1.5 text-[11px] leading-snug transition-all ${
        hasCritical
          ? "bg-short/15 border-short/65 text-short shadow-[0_0_16px_rgba(242,73,92,0.18)]"
          : "bg-amber-500/12 border-amber-400/55 text-amber-200"
      }`}
    >
      <div className="flex items-start gap-1.5">
        {hasCritical ? (
          <ShieldAlert className="w-4 h-4 text-short shrink-0 mt-0.5 animate-pulse motion-reduce:animate-none" />
        ) : (
          <AlertTriangle className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
        )}
        <div className="space-y-1 min-w-0 flex-1">
          <div className="font-bold">{primary.titleTr}</div>
          <p className={hasCritical ? "text-ink/90 text-[10.5px]" : "text-amber-100/90 text-[10.5px]"}>
            {primary.detailTr}
          </p>
          {warnings.length > 1 && (
            <ul className="space-y-0.5 pt-0.5 text-[10px] opacity-90 list-disc pl-3.5">
              {warnings.slice(1, 3).map((extra) => (
                <li key={extra.id}>{extra.detailTr}</li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {safeLotItem?.safeLotSuggestion !== undefined && onApplySafeLot && (
        <button
          type="button"
          data-testid="apply-safe-lot-btn"
          onClick={() => onApplySafeLot(safeLotItem.safeLotSuggestion!)}
          className="w-full h-7 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/60 text-emerald-200 font-mono text-[11px] font-bold inline-flex items-center justify-center gap-1.5 transition-colors"
        >
          <Target className="w-3.5 h-3.5 text-emerald-300 shrink-0" />
          <span>🎯 Güvenli Lota Düşür ({formatLotLabel(symbol, safeLotItem.safeLotSuggestion)})</span>
        </button>
      )}
    </div>
  );
}

export function OpenPositionDistressBadge({
  distress,
  onMoveBreakeven,
  busy = false,
}: {
  distress: OpenPositionDistress;
  onMoveBreakeven?: () => void;
  busy?: boolean;
}) {
  if (!distress.primaryBadgeTr) return null;
  const isCrit = distress.severity === "critical";

  return (
    <div
      data-testid="open-position-distress-alert"
      className={`mt-1 px-2 py-1 rounded-lg border text-[10px] font-sans flex flex-wrap items-center justify-between gap-1.5 ${
        isCrit
          ? "bg-short/15 border-short/50 text-short"
          : "bg-amber-500/15 border-amber-400/50 text-amber-200"
      }`}
    >
      <span className="font-semibold">{distress.primaryBadgeTr}</span>
      {distress.canMoveBreakeven && onMoveBreakeven && (
        <button
          type="button"
          data-testid="move-sl-breakeven-btn"
          disabled={busy}
          onClick={(e) => {
            e.stopPropagation();
            onMoveBreakeven();
          }}
          className="px-2 py-0.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/60 text-emerald-200 font-semibold inline-flex items-center gap-1 disabled:opacity-50"
        >
          <ShieldCheck className="w-3 h-3" />
          <span>🛡️ SL → Başabaş</span>
        </button>
      )}
    </div>
  );
}
