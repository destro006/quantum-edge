"use client";

import { memo, useMemo, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import type { AssetClass, InstrumentWithTick, PairLeaderboardItem, SignalRecord } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

const FILTERS: { labelTr: string; labelEn: string; value: "ALL" | AssetClass }[] = [
  { labelTr: "Tümü", labelEn: "All", value: "ALL" },
  { labelTr: "Kripto", labelEn: "Crypto", value: "CRYPTO" },
  { labelTr: "Altın", labelEn: "Gold", value: "COMMODITIES" },
  { labelTr: "Forex", labelEn: "Forex", value: "FOREX" },
  { labelTr: "Endeks", labelEn: "Index", value: "INDICES" },
];

const WatchlistRow = memo(function WatchlistRow({
  inst,
  active,
  sig,
  tier,
  isTr,
  onSelect,
}: {
  inst: InstrumentWithTick;
  active: boolean;
  sig?: SignalRecord;
  tier?: PairLeaderboardItem["tier"];
  isTr: boolean;
  onSelect: (sym: string) => void;
}) {
  const tick = inst.tick;
  const feedState = tick?.status ?? inst.feed?.status ?? "DISCONNECTED";
  const isDisconnected = !tick || feedState === "DISCONNECTED";
  const isMarketClosed =
    !isDisconnected &&
    (feedState === "MARKET_CLOSED" || tick?.market_open === false || inst.feed?.market_open === false);
  const isFallback = !isMarketClosed && Boolean(tick?.is_fallback || feedState === "DELAYED");
  const reopensAtTr = tick?.reopens_at_tr || inst.feed?.reopens_at_tr || "";
  const tvRef = tick?.tv_symbol || inst.tv_symbol || inst.feed?.tv_symbol || inst.symbol;
  const feedLabelTr = isMarketClosed
    ? "🌙 Piyasa Kapalı"
    : isFallback
      ? "⚠️ Yedek Akış"
      : tick?.feed_badge_tr || inst.feed?.feed_badge_tr || tick?.source || inst.feed?.provider || (isTr ? "CANLI" : "LIVE");
  const up = (tick?.change_24h_pct ?? 0) >= 0;

  return (
    <button
      onClick={() => onSelect(inst.symbol)}
      title={
        isMarketClosed
          ? `🌙 Hafta sonu tatili${reopensAtTr ? ` — Açılış: ${reopensAtTr}` : ""} · TV: ${tvRef}`
          : `TV: ${tvRef} · ${tick?.daily_change_anchor ?? "UTC 00:00"}`
      }
      className={`w-full px-2.5 py-2 text-left transition-colors flex flex-col gap-1 ${
        active ? "bg-elevated/90" : "hover:bg-elevated/40"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          {active && <span className="w-1.5 h-1.5 rounded-full bg-gold shrink-0" />}
          <span className="font-mono text-xs font-semibold text-ink truncate">
            {inst.symbol}
          </span>
          {tier === "FOCUS" && (
            <span
              className="text-[9px] px-1 py-0.2 rounded bg-gold/15 border border-gold/40 text-gold font-mono shrink-0"
              title={isTr ? "Odak Parite (Yüksek Beklenti)" : "Focus Pair"}
            >
              ⭐ {isTr ? "Odak" : "Focus"}
            </span>
          )}
          {tier === "FOCUS_FEED_LOCKED" && (
            <span
              className="text-[9px] px-1 py-0.2 rounded bg-gold/5 border border-dashed border-gold/40 text-gold/80 font-mono shrink-0"
              title={isTr ? "⭐ Odak Adayı — Veri Kilitli (gecikmeli/yedek veri, odak slotu kullanmaz)" : "Focus Candidate — Feed Locked"}
            >
              ⭐ {isTr ? "Odak Adayı — Veri Kilitli" : "Focus (Feed Locked)"}
            </span>
          )}
          {tier === "QUARANTINED" && (
            <span
              className="text-[9px] px-1 py-0.2 rounded bg-short/15 border border-short/40 text-short font-mono shrink-0"
              title={isTr ? "Karantinada — Yalnızca Gölge Takip" : "Quarantined"}
            >
              ⏸️ {isTr ? "Karantina" : "Shadow"}
            </span>
          )}
        </div>
        {isDisconnected ? (
          <span className="font-mono text-[10px] font-semibold text-short">
            {isTr ? "KAPALI" : "FEED OFF"}
          </span>
        ) : (
          <span className="font-mono text-xs font-semibold tabular-nums text-ink">
            {tick.price.toFixed(inst.decimals)}
          </span>
        )}
      </div>

      <div className="flex items-center justify-between gap-2 text-[11px]">
        <span
          data-testid={`watchlist-status-${inst.symbol}`}
          className={`truncate flex items-center gap-1 ${
            isMarketClosed
              ? "text-indigo-300"
              : isFallback
                ? "text-gold"
                : "text-muted"
          }`}
        >
          {!isMarketClosed && !isFallback && (
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                feedState === "LIVE" ? "bg-long" : "bg-short"
              }`}
            />
          )}
          <span className="truncate">
            {isTr ? feedLabelTr.replace(/^●\s*/, "") : isMarketClosed ? "🌙 Market Closed" : tick?.source || inst.feed?.provider}
          </span>
        </span>
        <div className="flex items-center gap-1.5 font-mono tabular-nums">
          {sig && !isDisconnected && (
            <span
              className={`px-1 rounded text-[10px] ${
                sig.status === "QUALIFIED"
                  ? sig.direction === "BUY"
                    ? "bg-long/15 text-long"
                    : "bg-short/15 text-short"
                  : "bg-elevated text-muted"
              }`}
            >
              %{sig.confidence}
            </span>
          )}
          {isDisconnected ? (
            <span className="text-[10px] text-short">
              {isTr ? "BAĞLI DEĞİL" : "DISCONNECTED"}
            </span>
          ) : (
            <span className={up ? "text-long" : "text-short"}>
              {up ? "+" : ""}
              {tick.change_24h_pct.toFixed(2)}%
            </span>
          )}
        </div>
      </div>
    </button>
  );
});

export function WatchlistPanel({
  className = "w-60",
  onItemSelected,
}: {
  className?: string;
  onItemSelected?: () => void;
}) {
  const { instruments, selectedSymbol, setSelectedSymbol, signals, styleSignals, brainState, locale } =
    useTerminalStore(
      useShallow((s) => ({
        instruments: s.instruments,
        selectedSymbol: s.selectedSymbol,
        setSelectedSymbol: s.setSelectedSymbol,
        signals: s.signals,
        styleSignals: s.styleSignals,
        brainState: s.brainState,
        locale: s.locale,
      }))
    );
  const [filter, setFilter] = useState<"ALL" | AssetClass>("ALL");
  const isTr = locale === "tr";

  const tierBySymbol = useMemo(() => {
    const map = new Map<string, PairLeaderboardItem["tier"]>();
    for (const row of brainState?.pair_leaderboard ?? []) {
      map.set(row.symbol, row.tier);
    }
    return map;
  }, [brainState?.pair_leaderboard]);

  const visible = useMemo(
    () => instruments.filter((i) => filter === "ALL" || i.asset_class === filter),
    [instruments, filter]
  );

  const latestSignalBySymbol = useMemo(() => {
    const map = new Map<string, SignalRecord>();
    for (const s of styleSignals.length > 0 ? styleSignals : signals) {
      const prev = map.get(s.symbol);
      if (!prev || s.confidence > prev.confidence) {
        map.set(s.symbol, s);
      }
    }
    return map;
  }, [signals, styleSignals]);

  return (
    <section className={`bg-panel border-r border-hairline flex flex-col shrink-0 min-h-0 ${className}`}>
      <div className="px-2.5 py-2 border-b border-hairline flex items-center justify-between">
        <span className="text-xs font-semibold text-ink">
          {isTr ? "Çoklu Piyasa İzleme Listesi" : "Multi-Asset Watchlist"}
        </span>
        <span className="text-[11px] font-mono text-muted">{visible.length}</span>
      </div>

      <div className="px-2 py-1.5 border-b border-hairline grid grid-cols-5 gap-1">
        {FILTERS.map((f) => (
          <button
            key={f.value}
            onClick={() => setFilter(f.value)}
            className={`py-1 rounded text-[10px] font-medium transition-colors ${
              filter === f.value
                ? "bg-elevated text-ink border border-hairline"
                : "text-muted hover:text-ink"
            }`}
          >
            {isTr ? f.labelTr : f.labelEn}
          </button>
        ))}
      </div>

      <div className="flex-1 overflow-y-auto divide-y divide-hairline/60">
        {visible.map((inst) => (
          <WatchlistRow
            key={inst.symbol}
            inst={inst}
            active={inst.symbol === selectedSymbol}
            sig={latestSignalBySymbol.get(inst.symbol)}
            tier={tierBySymbol.get(inst.symbol)}
            isTr={isTr}
            onSelect={(sym) => {
              setSelectedSymbol(sym);
              onItemSelected?.();
            }}
          />
        ))}
      </div>
    </section>
  );
}
