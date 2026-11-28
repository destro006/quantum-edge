"use client";

import { memo, useEffect, useMemo, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { getCachedPoolOverview, poolApi, type PoolOverviewResponse } from "@/lib/poolApi";
import type { InstrumentWithTick, PairLeaderboardItem, SignalRecord } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

type WatchlistPoolScope =
  | "SHOWCASE"
  | "POOL_80"
  | "CRYPTO_50"
  | "COMMODITIES_10"
  | "FOREX_10"
  | "INDICES_10";

const FILTERS: { labelTr: string; labelEn: string; value: WatchlistPoolScope }[] = [
  { labelTr: "⭐ Aktif Vitrin", labelEn: "⭐ Showcase", value: "SHOWCASE" },
  { labelTr: "🌐 Tüm Havuz (80)", labelEn: "🌐 Pool (80)", value: "POOL_80" },
  { labelTr: "₿ Top 50 Kripto", labelEn: "₿ Crypto 50", value: "CRYPTO_50" },
  { labelTr: "🥇 Emtia (10)", labelEn: "🥇 Metals 10", value: "COMMODITIES_10" },
  { labelTr: "💱 Forex (10)", labelEn: "💱 Forex 10", value: "FOREX_10" },
  { labelTr: "📈 Endeks & Hisse (10)", labelEn: "📈 Indices 10", value: "INDICES_10" },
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
  const [filter, setFilter] = useState<WatchlistPoolScope>("SHOWCASE");
  const [poolData, setPoolData] = useState<PoolOverviewResponse | null>(() => getCachedPoolOverview());
  const isTr = locale === "tr";

  useEffect(() => {
    void poolApi.getOverview().then(setPoolData).catch(() => {});
    const onDelta = () => {
      void poolApi.getOverview(true).then(setPoolData).catch(() => {});
    };
    window.addEventListener("qe:pool-delta", onDelta);
    return () => window.removeEventListener("qe:pool-delta", onDelta);
  }, []);

  const tierBySymbol = useMemo(() => {
    const map = new Map<string, PairLeaderboardItem["tier"]>();
    for (const row of brainState?.pair_leaderboard ?? []) {
      map.set(row.symbol, row.tier);
    }
    return map;
  }, [brainState?.pair_leaderboard]);

  const mergedPoolInstruments = useMemo<InstrumentWithTick[]>(() => {
    const coreBySym = new Map<string, InstrumentWithTick>();
    for (const c of instruments) coreBySym.set(c.symbol, c);
    if (!poolData?.items?.length) return instruments;

    return poolData.items.map((p) => {
      const core = coreBySym.get(p.symbol);
      if (core) return core;
      const engineKey =
        p.asset_class === "CRYPTO"
          ? "crypto"
          : p.asset_class === "FOREX"
            ? "forex_majors"
            : "gold_smc";
      return {
        symbol: p.symbol,
        display_name: p.display_name,
        asset_class: p.asset_class,
        engine_key: engineKey,
        engine_label: p.best_strategy_tr,
        decimals: p.decimals,
        pip_size: Math.pow(10, -Math.min(p.decimals, 5)),
        contract_size: 1,
        max_spread_pips: 15,
        tick:
          p.live_price > 0
            ? {
                symbol: p.symbol,
                price: p.live_price,
                bid: p.live_price,
                ask: p.live_price,
                spread_pips: p.avg_spread_bps,
                change_24h_pct: p.change_24h_pct,
                volume_24h: p.volume_24h_usd,
                timestamp: Math.floor(Date.now() / 1000),
                source: p.best_exchange,
                market_open: p.market_open,
                status: p.market_open ? "LIVE" : "MARKET_CLOSED",
                status_label_tr: p.status_label_tr,
                reopens_at_tr: p.reopens_at_tr,
                feed_badge_tr: `${p.best_exchange} Havuz`,
              }
            : null,
      };
    });
  }, [instruments, poolData]);

  const visible = useMemo(() => {
    if (filter === "SHOWCASE") {
      if (!poolData?.items?.length) return instruments;
      const champSet = new Set(
        poolData.items.filter((i) => i.pool_tier === "CHAMPION_ACTIVE").map((i) => i.symbol)
      );
      const champs = mergedPoolInstruments.filter((i) => champSet.has(i.symbol));
      return champs.length > 0 ? champs : instruments;
    }
    if (filter === "POOL_80") return mergedPoolInstruments;
    if (filter === "CRYPTO_50") return mergedPoolInstruments.filter((i) => i.asset_class === "CRYPTO");
    if (filter === "COMMODITIES_10") return mergedPoolInstruments.filter((i) => i.asset_class === "COMMODITIES");
    if (filter === "FOREX_10") return mergedPoolInstruments.filter((i) => i.asset_class === "FOREX");
    return mergedPoolInstruments.filter((i) => i.asset_class === "INDICES");
  }, [instruments, mergedPoolInstruments, poolData, filter]);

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

      <div className="px-2 py-1.5 border-b border-hairline grid grid-cols-2 gap-1">
        {FILTERS.map((f) => (
          <button
            key={f.value}
            onClick={() => setFilter(f.value)}
            className={`px-1.5 py-1 rounded text-[9.5px] font-medium truncate transition-colors ${
              filter === f.value
                ? "bg-elevated text-gold border border-gold/40 font-semibold"
                : "bg-canvas/60 text-muted hover:text-ink border border-hairline/60"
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
