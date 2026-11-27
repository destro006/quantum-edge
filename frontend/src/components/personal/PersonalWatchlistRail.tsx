"use client";

import { ChevronLeft, ChevronRight, Plus, X } from "lucide-react";
import type { PersonalInstrument } from "@/lib/personalApi";

export function PersonalWatchlistRail({
  instruments,
  selectedSymbol,
  liveTicks,
  collapsed,
  mobileOpen,
  onToggleCollapse,
  onCloseMobile,
  onSelectSymbol,
  onOpenAddPair,
}: {
  instruments: PersonalInstrument[];
  selectedSymbol: string;
  liveTicks: Record<string, { price: number; change_24h_pct?: number }>;
  collapsed: boolean;
  mobileOpen: boolean;
  onToggleCollapse: () => void;
  onCloseMobile: () => void;
  onSelectSymbol: (sym: string) => void;
  onOpenAddPair: () => void;
}) {
  const renderList = () => (
    <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
      {instruments.map((inst) => {
        const active = inst.symbol === selectedSymbol;
        const tick = liveTicks[inst.symbol];
        const px = tick?.price ?? inst.price;
        const chg = tick?.change_24h_pct ?? inst.daily_change_pct ?? 0;
        const bias = inst.trend_bias ?? "İZLE";
        const badgeCls =
          bias === "AL"
            ? "bg-long/15 border-long/40 text-long"
            : bias === "SAT"
              ? "bg-short/15 border-short/40 text-short"
              : "bg-[#151C26] border-[#253044] text-muted";

        return (
          <button
            key={inst.symbol}
            type="button"
            onClick={() => {
              onSelectSymbol(inst.symbol);
              onCloseMobile();
            }}
            className={`w-full p-2 rounded-lg border text-left transition-colors ${
              active
                ? "bg-[#141C28] border-gold/70"
                : "bg-[#080B0F] border-[#1A2230] hover:border-[#2C3A52]"
            }`}
          >
            <div className="flex items-center justify-between gap-1">
              <span className={`text-xs font-mono font-bold ${active ? "text-gold" : "text-ink"}`}>
                {inst.symbol}
              </span>
              <div className="flex items-center gap-1">
                {inst.is_quarantined && (
                  <span
                    title="Karantina Koruması Aktif"
                    className="px-1 py-0.2 rounded border border-amber-400/50 bg-amber-500/15 text-amber-300 text-[9px] font-sans font-semibold"
                  >
                    🛡️ Karantina
                  </span>
                )}
                <span className={`px-1.5 py-0.2 rounded border text-[9px] font-mono font-bold ${badgeCls}`}>
                  {bias}
                </span>
              </div>
            </div>

            <div className="mt-1 flex items-baseline justify-between gap-1 font-mono tabular-nums">
              <span className="text-[11px] font-semibold text-ink">
                {px != null ? px.toFixed(inst.decimals) : "—"}
              </span>
              <span className={`text-[10px] ${chg >= 0 ? "text-long" : "text-short"}`}>
                {chg >= 0 ? "+" : ""}
                {chg.toFixed(2)}%
              </span>
            </div>

            <div className="mt-0.5 flex items-center justify-between text-[10px] text-muted">
              <span className="truncate">{inst.display_name}</span>
              {inst.latest_rsi != null && (
                <span className="font-mono shrink-0">RSI {inst.latest_rsi}</span>
              )}
            </div>
          </button>
        );
      })}
    </div>
  );

  return (
    <>
      {/* Desktop Collapsible Left Rail (220px) */}
      {collapsed ? (
        <div className="hidden lg:flex w-9 shrink-0 bg-[#0B0F17] border-r border-[#1E2636] flex-col items-center py-2">
          <button
            type="button"
            onClick={onToggleCollapse}
            title="İzleme Listesini Aç"
            className="w-7 h-7 rounded-md bg-[#111824] border border-[#1E2636] text-muted hover:text-gold flex items-center justify-center"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      ) : (
        <aside
          data-testid="personal-watchlist-rail"
          className="hidden lg:flex w-[220px] shrink-0 bg-[#0B0F17] border-r border-[#1E2636] flex-col min-h-0"
        >
          <div className="h-9 px-2.5 border-b border-[#1E2636] flex items-center justify-between shrink-0">
            <span className="text-[11px] font-semibold text-ink">Paritelerim ({instruments.length})</span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={onOpenAddPair}
                title="Parite Ekle"
                className="w-6 h-6 rounded bg-[#111824] border border-[#1E2636] text-gold hover:bg-[#172030] flex items-center justify-center"
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={onToggleCollapse}
                title="Daralt"
                className="w-6 h-6 rounded hover:bg-[#151C26] text-muted hover:text-ink flex items-center justify-center"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          {renderList()}
        </aside>
      )}

      {/* Mobile / Foldable Slide-Over Drawer */}
      {mobileOpen && (
        <div onClick={onCloseMobile} className="fixed inset-0 z-50 lg:hidden bg-black/60 flex">
          <aside
            onClick={(e) => e.stopPropagation()}
            className="w-[260px] h-full bg-[#0B0F17] border-r border-[#1E2636] flex flex-col shadow-2xl"
          >
            <div className="h-11 px-3 border-b border-[#1E2636] flex items-center justify-between shrink-0">
              <span className="text-xs font-semibold text-gold">Paritelerim ({instruments.length})</span>
              <button
                type="button"
                onClick={onCloseMobile}
                className="p-1 rounded hover:bg-[#151C26] text-muted"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            {renderList()}
          </aside>
        </div>
      )}
    </>
  );
}
