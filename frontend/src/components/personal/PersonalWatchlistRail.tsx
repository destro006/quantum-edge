"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ChevronLeft,
  ChevronRight,
  GripVertical,
  Plus,
  RotateCcw,
  Search,
  X,
} from "lucide-react";
import { PersonalStrategyScannerPanel } from "@/components/personal/PersonalStrategyScannerPanel";
import { NOVA_CONFIG_UPDATED_EVENT, novaApi, type NovaLeaderboardItem } from "@/lib/novaApi";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";
import type { PersonalInstrument } from "@/lib/personalApi";
import {
  accuracyBadgeToneClass,
  formatAccuracyBadgeLabelTr,
  formatCompactUsdVolumeTr,
  formatNovaTfLabelTr,
  sortByMarketSizeAndVolume,
  sortByTimeframeSignalAccuracy,
  type WatchlistOrderScope,
  type WatchlistSortMode,
} from "@/lib/watchlistOrder";

export interface WatchlistPairOption {
  symbol: string;
  display_name: string;
  asset_class: string;
  volume_24h_usd?: number;
}

const PICKER_GROUPS: {
  key: string;
  title: string;
  scope: WatchlistOrderScope;
  match: (cls: string) => boolean;
}[] = [
  { key: "CRYPTO", title: "Kripto (Hacim & Büyüklük)", scope: "CRYPTO", match: (c) => c === "CRYPTO" },
  {
    key: "METAL",
    title: "Emtia",
    scope: "COMMODITIES",
    match: (c) => c === "COMMODITIES" || c === "COMMODITY" || c === "METALS" || c === "METAL",
  },
  { key: "FOREX", title: "Forex", scope: "FOREX", match: (c) => c === "FOREX" },
  {
    key: "INDEX",
    title: "Endeks & Hisse",
    scope: "INDICES",
    match: (c) => c === "INDEX" || c === "INDICES",
  },
];

export function PersonalWatchlistRail({
  instruments,
  allPairs,
  enabledPairs,
  selectedSymbol,
  liveTicks,
  collapsed,
  mobileOpen,
  onToggleCollapse,
  onCloseMobile,
  onSelectSymbol,
  onTogglePair,
  onRemovePair,
  onReorderPairs,
  hasCustomOrder = false,
  onResetToVolumeOrder,
  timeframe = "15m",
  onApplyAiLevelsFromScan,
}: {
  instruments: PersonalInstrument[];
  allPairs: WatchlistPairOption[];
  enabledPairs: string[];
  selectedSymbol: string;
  liveTicks: Record<
    string,
    {
      price: number;
      change_24h_pct?: number;
      volume_24h?: number;
      status?: string;
      market_open?: boolean;
      reopens_at_tr?: string;
      is_fallback?: boolean;
    }
  >;
  collapsed: boolean;
  mobileOpen: boolean;
  onToggleCollapse: () => void;
  onCloseMobile: () => void;
  onSelectSymbol: (sym: string) => void;
  onTogglePair: (sym: string) => void;
  onRemovePair: (sym: string) => void;
  onReorderPairs: (nextOrder: string[]) => void;
  hasCustomOrder?: boolean;
  onResetToVolumeOrder?: (volumeSortedSymbols: string[]) => void;
  timeframe?: string;
  onApplyAiLevelsFromScan?: (lv: { entry: number; sl: number; tp1: number; tp2: number }) => void;
}) {
  const [addOpen, setAddOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [sortMode, setSortMode] = useState<WatchlistSortMode>("VOLUME");
  const [includeLowSample, setIncludeLowSample] = useState(false);
  const [leaderboardMap, setLeaderboardMap] = useState<Map<string, NovaLeaderboardItem>>(() => new Map());
  const [draggingSym, setDraggingSym] = useState<string | null>(null);
  const [dragOrder, setDragOrder] = useState<string[] | null>(null);
  const desktopListRef = useRef<HTMLDivElement | null>(null);
  const mobileListRef = useRef<HTMLDivElement | null>(null);

  const tfLabelTr = useMemo(() => formatNovaTfLabelTr(timeframe), [timeframe]);

  useEffect(() => {
    if (hasCustomOrder && sortMode === "VOLUME") {
      setSortMode("CUSTOM");
    } else if (!hasCustomOrder && sortMode === "CUSTOM") {
      setSortMode("VOLUME");
    }
    // Only sync when hasCustomOrder flips externally
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasCustomOrder]);

  useEffect(() => {
    let cancelled = false;
    const loadLb = (force = false) => {
      void novaApi
        .getLeaderboard(timeframe || "15m", force)
        .then((res) => {
          if (cancelled || !res?.items) return;
          const next = new Map<string, NovaLeaderboardItem>();
          for (const it of res.items) next.set(it.symbol, it);
          setLeaderboardMap(next);
        })
        .catch(() => {});
    };
    loadLb(false);
    const timer = window.setInterval(() => loadLb(true), 20000);
    const onCfg = () => loadLb(true);
    window.addEventListener(NOVA_CONFIG_UPDATED_EVENT, onCfg);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
      window.removeEventListener(NOVA_CONFIG_UPDATED_EVENT, onCfg);
    };
  }, [timeframe]);

  const volBySym = useMemo(() => {
    const m = new Map<string, number>();
    for (const p of allPairs) {
      if (p.volume_24h_usd && p.volume_24h_usd > 0) m.set(p.symbol, p.volume_24h_usd);
    }
    return m;
  }, [allPairs]);

  const sortedBaseInstruments = useMemo(() => {
    const metaOf = (inst: PersonalInstrument) => ({
      symbol: inst.symbol,
      assetClass: inst.asset_class,
      volume24hUsd: liveTicks[inst.symbol]?.volume_24h ?? volBySym.get(inst.symbol) ?? 0,
    });
    if (sortMode === "ACCURACY") {
      return sortByTimeframeSignalAccuracy(instruments, metaOf, leaderboardMap, includeLowSample, "MIXED");
    }
    if (sortMode === "CUSTOM" && hasCustomOrder) {
      return instruments;
    }
    return sortByMarketSizeAndVolume(instruments, metaOf, "MIXED");
  }, [instruments, sortMode, hasCustomOrder, liveTicks, volBySym, leaderboardMap, includeLowSample]);

  const displayInstruments = useMemo(() => {
    if (!draggingSym || !dragOrder) return sortedBaseInstruments;
    const bySym = new Map(instruments.map((inst) => [inst.symbol, inst]));
    return dragOrder
      .map((sym) => bySym.get(sym))
      .filter((item): item is PersonalInstrument => Boolean(item));
  }, [sortedBaseInstruments, instruments, draggingSym, dragOrder]);

  const groupedAllPairs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = q
      ? allPairs.filter(
          (p) =>
            p.symbol.toLowerCase().includes(q) ||
            String(p.display_name || "").toLowerCase().includes(q)
        )
      : allPairs;
    const groups = PICKER_GROUPS.map((g) => {
      const groupItems = filtered.filter((p) => g.match(String(p.asset_class || "").toUpperCase()));
      const sortedGroupItems = sortByMarketSizeAndVolume(
        groupItems,
        (item) => ({
          symbol: item.symbol,
          assetClass: item.asset_class,
          volume24hUsd: liveTicks[item.symbol]?.volume_24h ?? item.volume_24h_usd ?? 0,
        }),
        g.scope
      );
      return { ...g, items: sortedGroupItems };
    }).filter((g) => g.items.length > 0);
    const matched = new Set(groups.flatMap((g) => g.items.map((i) => i.symbol)));
    const other = filtered.filter((p) => !matched.has(p.symbol));
    if (other.length > 0) {
      groups.push({ key: "OTHER", title: "Diğer", scope: "MIXED", match: () => true, items: other });
    }
    return groups;
  }, [allPairs, searchQuery, liveTicks]);

  const handleResetToVolume = useCallback(() => {
    const volOrdered = sortByMarketSizeAndVolume(
      instruments,
      (inst) => ({
        symbol: inst.symbol,
        assetClass: inst.asset_class,
        volume24hUsd: liveTicks[inst.symbol]?.volume_24h ?? volBySym.get(inst.symbol) ?? 0,
      }),
      "MIXED"
    ).map((i) => i.symbol);
    setSortMode("VOLUME");
    if (onResetToVolumeOrder) {
      onResetToVolumeOrder(volOrdered);
    } else {
      onReorderPairs(volOrdered);
    }
  }, [instruments, liveTicks, volBySym, onResetToVolumeOrder, onReorderPairs]);

  const moveByStep = useCallback(
    (sym: string, delta: -1 | 1) => {
      const order = displayInstruments.map((i) => i.symbol);
      const idx = order.indexOf(sym);
      const targetIdx = idx + delta;
      if (idx < 0 || targetIdx < 0 || targetIdx >= order.length) return;
      const next = [...order];
      const [moved] = next.splice(idx, 1);
      next.splice(targetIdx, 0, moved);
      setSortMode("CUSTOM");
      onReorderPairs(next);
    },
    [displayInstruments, onReorderPairs]
  );

  const handleCardPointerDown = useCallback(
    (
      e: React.PointerEvent<HTMLDivElement>,
      sym: string,
      containerRef: React.RefObject<HTMLDivElement>,
      isMobileDrawer: boolean
    ) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      const target = e.target as HTMLElement | null;
      if (target?.closest("[data-no-drag]")) return;

      const startX = e.clientX;
      const startY = e.clientY;
      const baseOrder = displayInstruments.map((i) => i.symbol);
      let curOrder = [...baseOrder];
      let isDragging = false;

      const onMove = (ev: PointerEvent) => {
        const dist = Math.hypot(ev.clientX - startX, ev.clientY - startY);
        if (!isDragging && dist < 5) return;
        if (!isDragging) {
          isDragging = true;
          setDraggingSym(sym);
          setDragOrder(curOrder);
        }

        const root = containerRef.current;
        if (!root) return;
        const els = Array.from(root.querySelectorAll<HTMLElement>("[data-watchlist-symbol]"));
        const otherRects = els
          .filter((el) => el.dataset.watchlistSymbol && el.dataset.watchlistSymbol !== sym)
          .map((el) => ({
            sym: el.dataset.watchlistSymbol!,
            midY: el.getBoundingClientRect().top + el.getBoundingClientRect().height / 2,
          }))
          .sort((a, b) => a.midY - b.midY);

        let insertIdx = 0;
        for (const item of otherRects) {
          if (ev.clientY > item.midY) {
            insertIdx += 1;
          }
        }

        const withoutSym = curOrder.filter((s) => s !== sym);
        withoutSym.splice(insertIdx, 0, sym);
        if (withoutSym.some((s, i) => s !== curOrder[i])) {
          curOrder = withoutSym;
          setDragOrder([...withoutSym]);
        }
      };

      const finish = () => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", finish);
        window.removeEventListener("pointercancel", finish);
        setDraggingSym(null);
        setDragOrder(null);

        if (!isDragging) {
          onSelectSymbol(sym);
          if (isMobileDrawer) onCloseMobile();
          return;
        }
        if (curOrder.some((s, i) => s !== baseOrder[i])) {
          setSortMode("CUSTOM");
          onReorderPairs(curOrder);
        }
      };

      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", finish);
      window.addEventListener("pointercancel", finish);
    },
    [displayInstruments, onCloseMobile, onReorderPairs, onSelectSymbol]
  );

  const renderSortBar = () => (
    <div className="px-2 py-1.5 border-b border-[#1E2636] bg-[#080C13] space-y-1 shrink-0">
      <div className="flex items-center gap-1">
        <button
          type="button"
          data-testid="personal-sort-volume"
          onClick={() => setSortMode("VOLUME")}
          className={`flex-1 px-1.5 py-1 rounded text-[9.5px] font-semibold truncate border transition-colors ${
            sortMode === "VOLUME"
              ? "bg-[#151D2B] text-gold border-gold/50"
              : "bg-[#0B1018] text-muted hover:text-ink border-[#1B2434]"
          }`}
          title="Piyasa büyüklüğü ve canlı 24 saatlik USD işlem hacmine göre sırala (BTC #1, ETH #2)"
        >
          📊 Hacim &amp; Büyüklük
        </button>
        <button
          type="button"
          data-testid="personal-sort-accuracy"
          onClick={() => setSortMode("ACCURACY")}
          className={`flex-1 px-1.5 py-1 rounded text-[9.5px] font-semibold truncate border transition-colors ${
            sortMode === "ACCURACY"
              ? "bg-emerald-500/20 text-emerald-300 border-emerald-400/55"
              : "bg-[#0B1018] text-muted hover:text-ink border-[#1B2434]"
          }`}
          title={`Seçili ${tfLabelTr} periyodundaki doğrulanmış NOVA sinyal isabet yüzdesine göre sırala`}
        >
          🎯 Doğruluk % ({tfLabelTr})
        </button>
      </div>

      {hasCustomOrder && (
        <div className="flex items-center justify-between gap-1 text-[9.5px]">
          <button
            type="button"
            data-testid="personal-sort-custom"
            onClick={() => setSortMode("CUSTOM")}
            className={`px-1.5 py-0.5 rounded border truncate ${
              sortMode === "CUSTOM"
                ? "bg-sky-500/15 border-sky-400/50 text-sky-200 font-semibold"
                : "bg-[#0B1018] border-[#1B2434] text-muted hover:text-ink"
            }`}
          >
            ✋ Özel Sıram
          </button>
          <button
            type="button"
            data-testid="personal-reset-volume-order"
            onClick={handleResetToVolume}
            className="px-1.5 py-0.5 rounded border border-gold/40 bg-gold/10 hover:bg-gold/20 text-gold text-[9px] font-semibold inline-flex items-center gap-0.5 shrink-0"
            title="Özel sıralamayı temizle ve otomatik Piyasa Büyüklüğü & Hacim sırasına sıfırla"
          >
            <RotateCcw className="w-2.5 h-2.5" />
            <span>Hacim Sırasına Sıfırla</span>
          </button>
        </div>
      )}

      {sortMode === "ACCURACY" && (
        <div className="flex items-center justify-between gap-1 text-[9px]">
          <span className="text-muted truncate">{tfLabelTr} en yüksek isabet üstte</span>
          <button
            type="button"
            data-testid="personal-include-low-sample"
            onClick={() => setIncludeLowSample((v) => !v)}
            className={`px-1.5 py-0.5 rounded border font-mono shrink-0 ${
              includeLowSample
                ? "bg-amber-500/20 border-amber-400/50 text-amber-200 font-semibold"
                : "bg-[#0B1018] border-[#1B2434] text-muted hover:text-ink"
            }`}
          >
            {includeLowSample ? "✓ Az Verili Dahil" : "Az Verili Dahil"}
          </button>
        </div>
      )}
    </div>
  );

  const renderInlinePicker = () => {
    if (!addOpen) return null;
    return (
      <div
        data-testid="watchlist-inline-picker"
        className="border-b border-[#1E2636] bg-[#090D14] p-2 space-y-2 shrink-0"
      >
        <div className="relative flex items-center">
          <Search className="w-3.5 h-3.5 text-muted absolute left-2 pointer-events-none" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            data-testid="watchlist-search-input"
            placeholder="Parite ara... ör. BTC, ETH, XAU, SOL"
            className="w-full h-7 pl-7 pr-6 rounded-md bg-[#0F141C] border border-[#243044] focus:border-gold outline-none text-[11px] text-ink placeholder:text-muted/70"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => setSearchQuery("")}
              aria-label="Aramayı Temizle"
              className="absolute right-1.5 text-muted hover:text-ink p-0.5"
            >
              <X className="w-3 h-3" />
            </button>
          )}
        </div>

        <div className="max-h-[210px] overflow-y-auto space-y-2 pr-0.5">
          {groupedAllPairs.length === 0 ? (
            <div className="text-[11px] text-muted py-2 text-center">Eşleşen parite yok</div>
          ) : (
            groupedAllPairs.map((grp) => (
              <div key={grp.key} className="space-y-1">
                <div className="text-[9px] font-mono uppercase tracking-wider text-muted px-0.5">
                  {grp.title}
                </div>
                <div className="space-y-1">
                  {grp.items.map((p) => {
                    const added = enabledPairs.includes(p.symbol);
                    return (
                      <button
                        key={p.symbol}
                        type="button"
                        data-testid={`watchlist-picker-item-${p.symbol}`}
                        onClick={() => onTogglePair(p.symbol)}
                        className={`w-full px-2 py-1 rounded-md border flex items-center justify-between gap-1.5 text-left transition-colors ${
                          added
                            ? "bg-[#141C28] border-long/40 text-ink"
                            : "bg-[#0F141C] border-[#1E2636] hover:border-gold/50 text-muted hover:text-ink"
                        }`}
                      >
                        <div className="min-w-0 flex items-baseline gap-1.5">
                          <span className="text-[11px] font-mono font-bold text-ink shrink-0">
                            {p.symbol}
                          </span>
                          <span className="text-[10px] text-muted truncate">{p.display_name}</span>
                        </div>
                        <span
                          className={`text-[11px] font-mono font-bold shrink-0 ${
                            added ? "text-long" : "text-gold"
                          }`}
                        >
                          {added ? "✓" : "+"}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    );
  };

  const renderList = (
    containerRef: React.RefObject<HTMLDivElement>,
    isMobileDrawer: boolean
  ) => (
    <div
      ref={containerRef}
      data-testid={isMobileDrawer ? "watchlist-cards-mobile" : "watchlist-cards"}
      className="flex-1 overflow-y-auto p-2 space-y-1.5 select-none"
    >
      {displayInstruments.map((inst, idx) => {
        const active = inst.symbol === selectedSymbol;
        const isDragging = draggingSym === inst.symbol;
        const tick = liveTicks[inst.symbol];
        const px = tick?.price ?? inst.price;
        const chg = tick?.change_24h_pct ?? inst.daily_change_pct ?? 0;
        const rawBias = inst.trend_bias ?? "İZLE";
        const biasTr = rawBias === "BUY" ? "AL" : rawBias === "SELL" ? "SAT" : rawBias;
        const badgeCls =
          biasTr === "AL"
            ? "bg-long/15 border-long/40 text-long"
            : biasTr === "SAT"
              ? "bg-short/15 border-short/40 text-short"
              : "bg-[#151C26] border-[#253044] text-muted";
        const accItem = leaderboardMap.get(inst.symbol);
        const hasNovaAcc =
          accItem !== undefined &&
          (Boolean(accItem.shield_active) ||
            accItem.resolved_count > 0 ||
            (accItem.accuracy_pct !== null && Number.isFinite(accItem.accuracy_pct)));

        return (
          <div
            key={inst.symbol}
            role="button"
            tabIndex={0}
            data-watchlist-symbol={inst.symbol}
            data-testid={`watchlist-card-${inst.symbol}`}
            onPointerDown={(e) => handleCardPointerDown(e, inst.symbol, containerRef, isMobileDrawer)}
            onKeyDown={(e) => {
              if (e.altKey && e.key === "ArrowUp") {
                e.preventDefault();
                moveByStep(inst.symbol, -1);
                return;
              }
              if (e.altKey && e.key === "ArrowDown") {
                e.preventDefault();
                moveByStep(inst.symbol, 1);
                return;
              }
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onSelectSymbol(inst.symbol);
                if (isMobileDrawer) onCloseMobile();
              }
            }}
            className={`group relative w-full p-2 rounded-lg border text-left transition-all cursor-pointer ${
              isDragging
                ? "border-gold ring-1 ring-gold/70 bg-[#182234] shadow-xl scale-[1.01] z-20 cursor-grabbing"
                : active
                  ? "bg-[#141C28] border-gold/70"
                  : "bg-[#080B0F] border-[#1A2230] hover:border-[#2C3A52]"
            }`}
          >
            <div className="flex items-start gap-1.5">
              {/* Left Grip Handle */}
              <span
                data-grip-handle="true"
                data-testid={`watchlist-grip-${inst.symbol}`}
                title="Sürükleyerek özel sırala"
                className="pt-0.5 text-muted/60 group-hover:text-gold cursor-grab active:cursor-grabbing shrink-0 touch-none"
              >
                <GripVertical className="w-3.5 h-3.5" />
              </span>

              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between gap-1">
                  <span className={`text-xs font-mono font-bold truncate ${active ? "text-gold" : "text-ink"}`}>
                    {inst.symbol}
                  </span>

                  <div className="flex items-center gap-0.5 shrink-0">
                    {inst.is_quarantined && (
                      <span
                        title="Karantina Koruması Aktif"
                        className="px-1 py-0.2 rounded border border-amber-400/50 bg-amber-500/15 text-amber-300 text-[9px] font-sans font-semibold"
                      >
                        🛡️
                      </span>
                    )}
                    <span className={`px-1.5 py-0.2 rounded border text-[9px] font-mono font-bold ${badgeCls}`}>
                      {biasTr}
                    </span>

                    <div
                      data-no-drag="true"
                      className={
                        isMobileDrawer
                          ? "flex items-center ml-0.5"
                          : "hidden sm:flex items-center opacity-0 group-hover:opacity-100 focus-within:opacity-100 transition-opacity ml-0.5"
                      }
                    >
                      <button
                        type="button"
                        data-no-drag="true"
                        data-testid={`watchlist-up-${inst.symbol}`}
                        disabled={idx === 0}
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={(e) => {
                          e.stopPropagation();
                          moveByStep(inst.symbol, -1);
                        }}
                        title="Yukarı taşı"
                        aria-label={`${inst.symbol} yukarı taşı`}
                        className="p-0.5 rounded text-muted hover:text-gold disabled:opacity-25"
                      >
                        <ArrowUp className="w-2.5 h-2.5" />
                      </button>
                      <button
                        type="button"
                        data-no-drag="true"
                        data-testid={`watchlist-down-${inst.symbol}`}
                        disabled={idx === displayInstruments.length - 1}
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={(e) => {
                          e.stopPropagation();
                          moveByStep(inst.symbol, 1);
                        }}
                        title="Aşağı taşı"
                        aria-label={`${inst.symbol} aşağı taşı`}
                        className="p-0.5 rounded text-muted hover:text-gold disabled:opacity-25"
                      >
                        <ArrowDown className="w-2.5 h-2.5" />
                      </button>
                    </div>

                    <button
                      type="button"
                      data-no-drag="true"
                      data-testid={`watchlist-remove-${inst.symbol}`}
                      onPointerDown={(e) => e.stopPropagation()}
                      onClick={(e) => {
                        e.stopPropagation();
                        onRemovePair(inst.symbol);
                      }}
                      title={`${inst.symbol} listeden çıkar`}
                      aria-label={`${inst.symbol} listeden çıkar`}
                      className="p-0.5 rounded text-muted hover:text-short hover:bg-short/15 opacity-65 lg:opacity-0 lg:group-hover:opacity-100 focus:opacity-100 transition-opacity ml-0.5"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>
                </div>

                {hasNovaAcc && accItem && (
                  <div className="mt-1 flex items-center justify-between gap-1">
                    <span
                      data-testid={`personal-acc-pill-${inst.symbol}`}
                      className={`px-1.5 py-0.5 rounded border font-mono text-[9px] font-semibold tabular-nums truncate ${accuracyBadgeToneClass(
                        accItem.accuracy_pct,
                        accItem.low_sample,
                        accItem.shield_active
                      )}`}
                    >
                      {formatAccuracyBadgeLabelTr(accItem, tfLabelTr)}
                    </span>
                  </div>
                )}

                <div className="mt-1 flex items-baseline justify-between gap-1 font-mono tabular-nums">
                  <span className="text-[11px] font-semibold text-ink">
                    {isFiniteNum(px) ? fmtFixed(px, inst.decimals) : "—"}
                  </span>
                  <span className={`text-[10px] ${(isFiniteNum(chg) ? chg : 0) >= 0 ? "text-long" : "text-short"}`}>
                    {(isFiniteNum(chg) ? chg : 0) >= 0 ? "+" : ""}
                    {fmtFixed(chg, 2, "0.00")}%
                  </span>
                </div>

                <div className="mt-0.5 flex items-center justify-between gap-1 text-[10px] text-muted">
                  {(tick?.status ?? inst.status) === "MARKET_CLOSED" ||
                  tick?.market_open === false ||
                  inst.market_open === false ? (
                    <span
                      title={`Hafta sonu tatili${
                        tick?.reopens_at_tr || inst.reopens_at_tr
                          ? ` — Açılış: ${tick?.reopens_at_tr || inst.reopens_at_tr}`
                          : ""
                      }`}
                      className="text-indigo-300 font-mono truncate"
                    >
                      🌙 Piyasa Kapalı
                    </span>
                  ) : (tick?.status ?? inst.status) === "DELAYED" || tick?.is_fallback ? (
                    <span className="text-gold font-mono truncate">⚠️ Yedek Akış</span>
                  ) : (
                    <span className="text-long font-mono inline-flex items-center gap-1 truncate">
                      <span className="w-1.5 h-1.5 rounded-full bg-long shrink-0" />
                      <span>CANLI</span>
                    </span>
                  )}
                  {(() => {
                    const vLbl = formatCompactUsdVolumeTr(
                      tick?.volume_24h ?? volBySym.get(inst.symbol) ?? accItem?.volume_24h_usd ?? 0
                    );
                    if (vLbl) {
                      return (
                        <span className="font-mono text-[9.5px] text-muted/90 shrink-0" title="24 Saatlik USD Hacmi">
                          Hacim {vLbl}
                        </span>
                      );
                    }
                    return inst.latest_rsi != null ? (
                      <span className="font-mono shrink-0">RSI {inst.latest_rsi}</span>
                    ) : null;
                  })()}
                </div>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );

  return (
    <>
      {/* Desktop Collapsible Left Rail (228px) */}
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
          className="hidden lg:flex w-[228px] shrink-0 bg-[#0B0F17] border-r border-[#1E2636] flex-col min-h-0"
        >
          <div className="h-9 px-2.5 border-b border-[#1E2636] flex items-center justify-between shrink-0">
            <span className="text-[11px] font-semibold text-ink">
              Paritelerim ({displayInstruments.length})
            </span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                data-testid="watchlist-add-btn"
                onClick={() => setAddOpen((v) => !v)}
                title={addOpen ? "Parite Seçiciyi Kapat" : "Parite Ekle / Çıkar"}
                className={`w-6 h-6 rounded border flex items-center justify-center transition-colors ${
                  addOpen
                    ? "bg-gold/20 border-gold text-gold"
                    : "bg-[#111824] border-[#1E2636] text-gold hover:bg-[#172030]"
                }`}
              >
                {addOpen ? <X className="w-3.5 h-3.5" /> : <Plus className="w-3.5 h-3.5" />}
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
          {renderSortBar()}
          <div className="p-2 border-b border-[#1E2636] shrink-0">
            <PersonalStrategyScannerPanel
              timeframe={timeframe}
              selectedSymbol={selectedSymbol}
              onSelectPairAndLevels={(sym, lv) => {
                if (!enabledPairs.includes(sym)) onTogglePair(sym);
                onSelectSymbol(sym);
                if (lv) onApplyAiLevelsFromScan?.(lv);
              }}
            />
          </div>
          {renderInlinePicker()}
          {renderList(desktopListRef, false)}
        </aside>
      )}

      {/* Mobile / Foldable Slide-Over Drawer */}
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          className="fixed inset-0 z-50 lg:hidden bg-black/60 flex pt-[var(--qe-safe-top)] pb-[var(--qe-safe-bottom)]"
        >
          <aside
            onClick={(e) => e.stopPropagation()}
            className="w-[268px] h-full bg-[#0B0F17] border-r border-[#1E2636] flex flex-col shadow-2xl"
          >
            <div className="h-11 px-3 border-b border-[#1E2636] flex items-center justify-between shrink-0">
              <span className="text-xs font-semibold text-gold">
                Paritelerim ({displayInstruments.length})
              </span>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setAddOpen((v) => !v)}
                  title="Parite Ekle / Çıkar"
                  className={`p-1 rounded border flex items-center justify-center ${
                    addOpen
                      ? "bg-gold/20 border-gold text-gold"
                      : "bg-[#111824] border-[#1E2636] text-gold"
                  }`}
                >
                  {addOpen ? <X className="w-3.5 h-3.5" /> : <Plus className="w-3.5 h-3.5" />}
                </button>
                <button
                  type="button"
                  onClick={onCloseMobile}
                  className="p-1 rounded hover:bg-[#151C26] text-muted"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>
            {renderSortBar()}
            <div className="p-2 border-b border-[#1E2636] shrink-0">
              <PersonalStrategyScannerPanel
                timeframe={timeframe}
                selectedSymbol={selectedSymbol}
                onSelectPairAndLevels={(sym, lv) => {
                  if (!enabledPairs.includes(sym)) onTogglePair(sym);
                  onSelectSymbol(sym);
                  if (lv) onApplyAiLevelsFromScan?.(lv);
                  onCloseMobile();
                }}
              />
            </div>
            {renderInlinePicker()}
            {renderList(mobileListRef, true)}
          </aside>
        </div>
      )}
    </>
  );
}
