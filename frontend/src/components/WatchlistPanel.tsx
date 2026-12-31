"use client";

import { memo, useEffect, useMemo, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { NOVA_CONFIG_UPDATED_EVENT, novaApi, type NovaLeaderboardItem } from "@/lib/novaApi";
import { getCachedPoolOverview, poolApi, type PoolOverviewResponse } from "@/lib/poolApi";
import type { InstrumentWithTick, PairLeaderboardItem, SignalRecord } from "@/lib/types";
import {
  accuracyBadgeToneClass,
  formatAccuracyBadgeLabelTr,
  formatCompactUsdVolumeTr,
  formatNovaTfLabelTr,
  sortByMarketSizeAndVolume,
  sortByTimeframeSignalAccuracy,
  type WatchlistOrderScope,
} from "@/lib/watchlistOrder";
import { useTerminalStore } from "@/store/useTerminalStore";

type WatchlistPoolScope =
  | "SHOWCASE"
  | "POOL_80"
  | "CRYPTO_50"
  | "COMMODITIES_10"
  | "FOREX_10"
  | "INDICES_10";

const FILTERS: { labelTr: string; value: WatchlistPoolScope }[] = [
  { labelTr: "⭐ Aktif Vitrin", value: "SHOWCASE" },
  { labelTr: "🌐 Tüm Havuz (80)", value: "POOL_80" },
  { labelTr: "₿ Top 50 Kripto", value: "CRYPTO_50" },
  { labelTr: "🥇 Emtia (10)", value: "COMMODITIES_10" },
  { labelTr: "💱 Forex (10)", value: "FOREX_10" },
  { labelTr: "📈 Endeks & Hisse (10)", value: "INDICES_10" },
];

function orderScopeForFilter(filter: WatchlistPoolScope): WatchlistOrderScope {
  if (filter === "CRYPTO_50") return "CRYPTO";
  if (filter === "COMMODITIES_10") return "COMMODITIES";
  if (filter === "FOREX_10") return "FOREX";
  if (filter === "INDICES_10") return "INDICES";
  return "MIXED";
}

const WatchlistRow = memo(function WatchlistRow({
  inst,
  active,
  sig,
  tier,
  accItem,
  tfLabelTr,
  volume24hUsd,
  onSelect,
}: {
  inst: InstrumentWithTick;
  active: boolean;
  sig?: SignalRecord;
  tier?: PairLeaderboardItem["tier"];
  accItem?: NovaLeaderboardItem;
  tfLabelTr: string;
  volume24hUsd?: number;
  onSelect: (sym: string) => void;
}) {
  const tick = inst.tick;
  const volLabel = formatCompactUsdVolumeTr(tick?.volume_24h || volume24hUsd || accItem?.volume_24h_usd || 0);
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
      : tick?.feed_badge_tr || inst.feed?.feed_badge_tr || tick?.source || inst.feed?.provider || "CANLI";
  const up = (tick?.change_24h_pct ?? 0) >= 0;

  const hasNovaAcc =
    accItem !== undefined &&
    (Boolean(accItem.shield_active) ||
      accItem.resolved_count > 0 ||
      (accItem.accuracy_pct !== null && Number.isFinite(accItem.accuracy_pct)));

  return (
    <button
      onClick={() => onSelect(inst.symbol)}
      data-testid={`watchlist-row-${inst.symbol}`}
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
          <span className="font-mono text-xs font-semibold text-ink truncate">{inst.symbol}</span>
          {tier === "FOCUS" && (
            <span
              className="text-[9px] px-1 py-0.2 rounded bg-gold/15 border border-gold/40 text-gold font-mono shrink-0"
              title="Odak Parite (Yüksek Beklenti)"
            >
              ⭐ Odak
            </span>
          )}
          {tier === "FOCUS_FEED_LOCKED" && (
            <span
              className="text-[9px] px-1 py-0.2 rounded bg-gold/5 border border-dashed border-gold/40 text-gold/80 font-mono shrink-0"
              title="⭐ Odak Adayı — Veri Kilitli (gecikmeli/yedek veri, odak slotu kullanmaz)"
            >
              ⭐ Odak Adayı
            </span>
          )}
          {tier === "QUARANTINED" && (
            <span
              className="text-[9px] px-1 py-0.2 rounded bg-short/15 border border-short/40 text-short font-mono shrink-0"
              title="Karantinada — Yalnızca Gölge Takip"
            >
              ⏸️ Karantina
            </span>
          )}
        </div>
        {isDisconnected ? (
          <span className="font-mono text-[10px] font-semibold text-short">KAPALI</span>
        ) : (
          <span className="font-mono text-xs font-semibold tabular-nums text-ink">
            {tick.price.toFixed(inst.decimals)}
          </span>
        )}
      </div>

      {hasNovaAcc && accItem && (
        <div className="flex items-center justify-between gap-1.5">
          <span
            data-testid={`watchlist-acc-pill-${inst.symbol}`}
            title={`NOVA ${accItem.timeframe_label_tr || tfLabelTr} doğrulanmış sinyal isabeti (${accItem.resolved_count} sonuçlanmış sinyal)`}
            className={`px-1.5 py-0.5 rounded border font-mono text-[9.5px] font-semibold tabular-nums truncate ${accuracyBadgeToneClass(
              accItem.accuracy_pct,
              accItem.low_sample,
              accItem.shield_active
            )}`}
          >
            {formatAccuracyBadgeLabelTr(accItem, tfLabelTr)}
          </span>
          {accItem.last_direction && (
            <span
              className={`px-1 py-0.2 rounded font-mono text-[9px] font-bold shrink-0 ${
                accItem.last_direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
              }`}
            >
              {accItem.last_direction === "BUY" ? "AL" : "SAT"}
            </span>
          )}
        </div>
      )}

      <div className="flex items-center justify-between gap-2 text-[11px]">
        <span
          data-testid={`watchlist-status-${inst.symbol}`}
          className={`truncate flex items-center gap-1 ${
            isMarketClosed ? "text-indigo-300" : isFallback ? "text-gold" : "text-muted"
          }`}
        >
          {!isMarketClosed && !isFallback && (
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${feedState === "LIVE" ? "bg-long" : "bg-short"}`}
            />
          )}
          <span className="truncate">{feedLabelTr.replace(/^●\s*/, "")}</span>
          {volLabel && (
            <span className="text-[9.5px] font-mono text-muted/85 shrink-0" title="24 Saatlik USD İşlem Hacmi">
              · Hacim {volLabel}
            </span>
          )}
        </span>
        <div className="flex items-center gap-1.5 font-mono tabular-nums">
          {sig && !isDisconnected && !hasNovaAcc && (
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
            <span className="text-[10px] text-short">BAĞLI DEĞİL</span>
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
  const { instruments, selectedSymbol, setSelectedSymbol, timeframe, signals, styleSignals, brainState } =
    useTerminalStore(
      useShallow((s) => ({
        instruments: s.instruments,
        selectedSymbol: s.selectedSymbol,
        setSelectedSymbol: s.setSelectedSymbol,
        timeframe: s.timeframe,
        signals: s.signals,
        styleSignals: s.styleSignals,
        brainState: s.brainState,
      }))
    );

  const [filter, setFilter] = useState<WatchlistPoolScope>("SHOWCASE");
  const [sortMode, setSortMode] = useState<"VOLUME" | "ACCURACY">("VOLUME");
  const [includeLowSample, setIncludeLowSample] = useState<boolean>(false);
  const [poolData, setPoolData] = useState<PoolOverviewResponse | null>(() => getCachedPoolOverview());
  const [leaderboardMap, setLeaderboardMap] = useState<Map<string, NovaLeaderboardItem>>(() => new Map());

  const tfLabelTr = useMemo(() => formatNovaTfLabelTr(timeframe), [timeframe]);

  useEffect(() => {
    void poolApi.getOverview().then(setPoolData).catch(() => {});
    const onDelta = () => {
      void poolApi.getOverview(true).then(setPoolData).catch(() => {});
    };
    window.addEventListener("qe:pool-delta", onDelta);
    return () => window.removeEventListener("qe:pool-delta", onDelta);
  }, []);

  useEffect(() => {
    let cancelled = false;
    const loadLb = (force = false) => {
      void novaApi
        .getLeaderboard(timeframe || "15m", force)
        .then((res) => {
          if (cancelled || !res?.items) return;
          const next = new Map<string, NovaLeaderboardItem>();
          for (const it of res.items) {
            next.set(it.symbol, it);
          }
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

  const tierBySymbol = useMemo(() => {
    const map = new Map<string, PairLeaderboardItem["tier"]>();
    for (const row of brainState?.pair_leaderboard ?? []) {
      map.set(row.symbol, row.tier);
    }
    return map;
  }, [brainState?.pair_leaderboard]);

  const poolVolBySymbol = useMemo(() => {
    const map = new Map<string, number>();
    for (const item of poolData?.items ?? []) {
      if (item.volume_24h_usd > 0) {
        map.set(item.symbol, item.volume_24h_usd);
      }
    }
    return map;
  }, [poolData]);

  const mergedPoolInstruments = useMemo<InstrumentWithTick[]>(() => {
    const coreBySym = new Map<string, InstrumentWithTick>();
    for (const c of instruments) coreBySym.set(c.symbol, c);
    if (!poolData?.items?.length) return instruments;

    const merged: InstrumentWithTick[] = poolData.items.map((p): InstrumentWithTick => {
      const core = coreBySym.get(p.symbol);
      if (core) {
        if (core.tick && (!core.tick.volume_24h || core.tick.volume_24h <= 0) && p.volume_24h_usd > 0) {
          return { ...core, tick: { ...core.tick, volume_24h: p.volume_24h_usd } };
        }
        return core;
      }
      const engineKey: InstrumentWithTick["engine_key"] =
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

    // Include any core instrument not yet present in poolData.items (ensuring BTC/USDT & ETH/USDT are always included)
    const seen = new Set(merged.map((m) => m.symbol));
    for (const c of instruments) {
      if (!seen.has(c.symbol)) merged.push(c);
    }
    return merged;
  }, [instruments, poolData]);

  const visible = useMemo(() => {
    let scoped: InstrumentWithTick[];
    if (filter === "SHOWCASE") {
      if (!poolData?.items?.length) {
        scoped = instruments;
      } else {
        const champSet = new Set(
          poolData.items.filter((i) => i.pool_tier === "CHAMPION_ACTIVE").map((i) => i.symbol)
        );
        // Always ensure BTC/USDT, ETH/USDT, and XAUUSD are anchored in Active Showcase
        champSet.add("BTC/USDT");
        champSet.add("ETH/USDT");
        champSet.add("XAUUSD");
        const champs = mergedPoolInstruments.filter((i) => champSet.has(i.symbol));
        scoped = champs.length > 0 ? champs : instruments;
      }
    } else if (filter === "POOL_80") {
      scoped = mergedPoolInstruments;
    } else if (filter === "CRYPTO_50") {
      scoped = mergedPoolInstruments.filter((i) => i.asset_class === "CRYPTO");
    } else if (filter === "COMMODITIES_10") {
      scoped = mergedPoolInstruments.filter((i) => i.asset_class === "COMMODITIES");
    } else if (filter === "FOREX_10") {
      scoped = mergedPoolInstruments.filter((i) => i.asset_class === "FOREX");
    } else {
      scoped = mergedPoolInstruments.filter((i) => i.asset_class === "INDICES");
    }

    const orderScope = orderScopeForFilter(filter);
    const metaOf = (inst: InstrumentWithTick) => ({
      symbol: inst.symbol,
      assetClass: inst.asset_class,
      volume24hUsd: inst.tick?.volume_24h || poolVolBySymbol.get(inst.symbol) || 0,
    });

    if (sortMode === "ACCURACY") {
      return sortByTimeframeSignalAccuracy(scoped, metaOf, leaderboardMap, includeLowSample, orderScope);
    }
    return sortByMarketSizeAndVolume(scoped, metaOf, orderScope);
  }, [instruments, mergedPoolInstruments, poolData, filter, sortMode, leaderboardMap, includeLowSample, poolVolBySymbol]);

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
        <span className="text-xs font-semibold text-ink">Çoklu Piyasa İzleme Listesi</span>
        <span className="text-[11px] font-mono text-muted">{visible.length}</span>
      </div>

      <div className="px-2 py-1.5 border-b border-hairline grid grid-cols-2 gap-1">
        {FILTERS.map((f) => (
          <button
            key={f.value}
            type="button"
            onClick={() => setFilter(f.value)}
            className={`px-1.5 py-1 rounded text-[9.5px] font-medium truncate transition-colors ${
              filter === f.value
                ? "bg-elevated text-gold border border-gold/40 font-semibold"
                : "bg-canvas/60 text-muted hover:text-ink border border-hairline/60"
            }`}
          >
            {f.labelTr}
          </button>
        ))}
      </div>

      {/* Sıralama Seçici: Hacim & Büyüklük (Varsayılan) vs Seçili Periyot Sinyal Doğruluğu % */}
      <div className="px-2 py-1.5 border-b border-hairline bg-canvas/40 space-y-1">
        <div className="grid grid-cols-2 gap-1">
          <button
            type="button"
            data-testid="watchlist-sort-volume"
            onClick={() => setSortMode("VOLUME")}
            className={`px-1.5 py-1 rounded text-[9.5px] font-semibold truncate transition-colors ${
              sortMode === "VOLUME"
                ? "bg-elevated text-ink border border-gold/50"
                : "bg-canvas/70 text-muted hover:text-ink border border-hairline/60"
            }`}
            title="Piyasa büyüklüğü ve canlı 24 saatlik USD işlem hacmine göre sırala (BTC #1, ETH #2)"
          >
            📊 Hacim &amp; Büyüklük
          </button>
          <button
            type="button"
            data-testid="watchlist-sort-accuracy"
            onClick={() => setSortMode("ACCURACY")}
            className={`px-1.5 py-1 rounded text-[9.5px] font-semibold truncate transition-colors ${
              sortMode === "ACCURACY"
                ? "bg-emerald-500/20 text-emerald-300 border border-emerald-400/55"
                : "bg-canvas/70 text-muted hover:text-ink border border-hairline/60"
            }`}
            title={`Seçili ${tfLabelTr} grafik periyodundaki doğrulanmış NOVA sinyal isabet yüzdesine göre sırala`}
          >
            🎯 Doğruluk % ({tfLabelTr})
          </button>
        </div>

        {sortMode === "ACCURACY" && (
          <div className="flex items-center justify-between gap-1 text-[9.5px] px-0.5">
            <span className="text-muted truncate">{tfLabelTr} en yüksek isabet üstte</span>
            <button
              type="button"
              data-testid="watchlist-include-low-sample"
              onClick={() => setIncludeLowSample((v) => !v)}
              className={`px-1.5 py-0.5 rounded border font-mono text-[9px] shrink-0 transition-colors ${
                includeLowSample
                  ? "bg-amber-500/20 border-amber-400/55 text-amber-200 font-semibold"
                  : "bg-canvas border-hairline text-muted hover:text-ink"
              }`}
              title="8'den az sinyali olan az verili pariteleri de üst sıralamaya dahil et"
            >
              {includeLowSample ? "✓ Az Verili Dahil" : "Az Verili Dahil"}
            </button>
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto divide-y divide-hairline/60">
        {visible.map((inst) => (
          <WatchlistRow
            key={inst.symbol}
            inst={inst}
            active={inst.symbol === selectedSymbol}
            sig={latestSignalBySymbol.get(inst.symbol)}
            tier={tierBySymbol.get(inst.symbol)}
            accItem={leaderboardMap.get(inst.symbol)}
            tfLabelTr={tfLabelTr}
            volume24hUsd={poolVolBySymbol.get(inst.symbol)}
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
