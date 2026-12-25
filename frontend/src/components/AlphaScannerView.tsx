"use client";

import { memo, useEffect, useMemo, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  ArrowDownRight,
  ArrowUpDown,
  ArrowUpRight,
  Bell,
  BellRing,
  CandlestickChart,
  Crosshair,
  Filter,
  Lock,
  Play,
  Radar,
  RefreshCw,
  Send,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { getApiBase } from "@/lib/api";
import { formatAssetClass, formatDirection, formatTrendRegime } from "@/lib/i18n";
import { useEngineVersion } from "@/lib/version";
import { LeverageBadge } from "@/components/LeverageBadge";
import { SizeDisplayToggle, useSizeDisplayMode } from "@/components/MT5LotPicker";
import {
  DEFAULT_TRADE_USD,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
  lotToMarginUsd,
} from "@/lib/lots";
import { normalizeDecimalDraft, parseLocaleNumber } from "@/lib/num";
import type {
  AlphaFilterConfig,
  AlphaOpportunity,
  AlphaPreset,
  AssetClass,
  TimeframeScope,
} from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

const PRESETS: {
  id: AlphaPreset;
  labelTr: string;
  labelEn: string;
  subTr: string;
  subEn: string;
  strictness: number;
  min_alpha_score: number;
  min_rr: number;
  strong_trend_only: boolean;
  cooldown_minutes: 5 | 15 | 30 | 60;
}[] = [
  {
    id: "SNIPER",
    labelTr: "KESKİN NİŞANCI",
    labelEn: "SNIPER",
    subTr: "Nadir · ≥88 · 1:3.0 · 30dk",
    subEn: "Rare · ≥88 · 1:3.0 · 30m",
    strictness: 88,
    min_alpha_score: 88,
    min_rr: 3.0,
    strong_trend_only: true,
    cooldown_minutes: 30,
  },
  {
    id: "BALANCED",
    labelTr: "DENGELİ",
    labelEn: "BALANCED",
    subTr: "Önerilen · ≥78 · 1:2.2 · 15dk",
    subEn: "Sweet Spot · ≥78 · 1:2.2 · 15m",
    strictness: 55,
    min_alpha_score: 78,
    min_rr: 2.2,
    strong_trend_only: false,
    cooldown_minutes: 15,
  },
  {
    id: "ACTIVE",
    labelTr: "AKTİF",
    labelEn: "ACTIVE",
    subTr: "Sık · ≥68 · 1:1.6 · 5dk",
    subEn: "Frequent · ≥68 · 1:1.6 · 5m",
    strictness: 25,
    min_alpha_score: 68,
    min_rr: 1.6,
    strong_trend_only: false,
    cooldown_minutes: 5,
  },
];

// Piecewise-linear knots matching backend `strictness_to_thresholds` 1:1 (zero preset/slider jump)
const SLIDER_KNOTS: [number, number, number][] = [
  [0, 60, 1.5],
  [25, 68, 1.6],
  [55, 78, 2.2],
  [88, 88, 3.0],
  [100, 94, 3.6],
];

function strictnessToThresholds(strictnessVal: number): { minAlpha: number; minRr: number; matchedPreset: AlphaPreset } {
  const s = Math.max(0, Math.min(100, Math.round(strictnessVal)));
  if (s === 25) return { minAlpha: 68, minRr: 1.6, matchedPreset: "ACTIVE" };
  if (s === 55) return { minAlpha: 78, minRr: 2.2, matchedPreset: "BALANCED" };
  if (s === 88) return { minAlpha: 88, minRr: 3.0, matchedPreset: "SNIPER" };
  for (let i = 0; i < SLIDER_KNOTS.length - 1; i++) {
    const [s0, a0, r0] = SLIDER_KNOTS[i];
    const [s1, a1, r1] = SLIDER_KNOTS[i + 1];
    if (s >= s0 && s <= s1) {
      const t = (s - s0) / Math.max(s1 - s0, 1e-9);
      return {
        minAlpha: Math.round(a0 + t * (a1 - a0)),
        minRr: Number((r0 + t * (r1 - r0)).toFixed(1)),
        matchedPreset: "CUSTOM",
      };
    }
  }
  return { minAlpha: 94, minRr: 3.6, matchedPreset: "CUSTOM" };
}

const ASSET_FILTERS: { id: "ALL" | AssetClass; labelTr: string; labelEn: string }[] = [
  { id: "ALL", labelTr: "Tüm Piyasalar", labelEn: "All Markets" },
  { id: "CRYPTO", labelTr: "Kripto", labelEn: "Crypto" },
  { id: "COMMODITIES", labelTr: "Altın / Emtia", labelEn: "Gold / Metals" },
  { id: "FOREX", labelTr: "Forex Majörler", labelEn: "Forex Majors" },
  { id: "INDICES", labelTr: "Endeksler", labelEn: "Indices" },
];

const TF_SCOPES: { id: TimeframeScope; labelTr: string; labelEn: string }[] = [
  { id: "SCALP", labelTr: "Scalp (1D–5D)", labelEn: "Scalp (1m–5m)" },
  { id: "INTRADAY", labelTr: "Gün İçi (15D–1S)", labelEn: "Intraday (15m–1H)" },
  { id: "SWING", labelTr: "Swing (4S–1G)", labelEn: "Swing (4H–1D)" },
];

type SortKey =
  | "rank"
  | "alpha_score"
  | "trigger_distance_pct"
  | "projected_profit_pct"
  | "rr_ratio"
  | "win_rate_pct";

function tierBadgeStyle(tierStatus?: string): string {
  if (tierStatus === "FOCUS") return "bg-gold/15 border-gold/40 text-gold";
  if (tierStatus === "CALIBRATION") return "bg-sky-500/15 border-sky-500/35 text-sky-300";
  if (tierStatus === "QUARANTINE") return "bg-short/15 border-short/40 text-short";
  return "bg-long/10 border-long/30 text-long";
}

function MiniSparkline({ data, positive }: { data: number[]; positive: boolean }) {
  if (!data || data.length < 2) return null;
  const min = Math.min(...data);
  const max = Math.max(...data);
  const span = Math.max(max - min, 1e-9);
  const w = 80;
  const h = 22;
  const pts = data
    .map((v, i) => {
      const x = (i / (data.length - 1)) * w;
      const y = h - 2 - ((v - min) / span) * (h - 4);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg width={w} height={h} className="overflow-visible shrink-0">
      <polyline
        fill="none"
        stroke={positive ? "#00C896" : "#F2495C"}
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={pts}
      />
    </svg>
  );
}

const AlphaLivePriceBadge = memo(function AlphaLivePriceBadge({
  symbol,
  fallbackPrice,
  decimals,
}: {
  symbol: string;
  fallbackPrice?: number;
  decimals: number;
}) {
  const tick = useTerminalStore((s) => s.latestTicks[symbol]);
  const prevRef = useRef<number | null>(null);
  const [flash, setFlash] = useState<"up" | "down" | null>(null);

  const px = tick?.price ?? fallbackPrice;
  const chg = tick?.change_24h_pct ?? 0;
  const isClosed = tick?.status === "MARKET_CLOSED" || tick?.market_open === false;

  useEffect(() => {
    if (!px || px <= 0) return;
    const prev = prevRef.current;
    prevRef.current = px;
    if (prev !== null && prev !== px) {
      setFlash(px > prev ? "up" : "down");
      const timer = window.setTimeout(() => setFlash(null), 300);
      return () => window.clearTimeout(timer);
    }
  }, [px]);

  if (!px || px <= 0) return null;

  return (
    <span
      data-testid={`alpha-live-price-${symbol}`}
      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded font-mono text-[11px] tabular-nums transition-colors duration-200 ${
        flash === "up"
          ? "bg-long/20 text-long"
          : flash === "down"
            ? "bg-short/20 text-short"
            : "bg-canvas text-ink"
      }`}
    >
      <span className="font-semibold">{px.toFixed(decimals)}</span>
      {isClosed ? (
        <span className="text-[9px] text-indigo-300">🌙</span>
      ) : (
        <span className={`text-[10px] ${chg >= 0 ? "text-long" : "text-short"}`}>
          {chg >= 0 ? "+" : ""}
          {chg.toFixed(2)}%
        </span>
      )}
    </span>
  );
});

export function AlphaScannerView() {
  const {
    alphaData,
    loadingAlpha,
    locale,
    instruments,
    selectedLotBySymbol,
    selectedUsdBySymbol,
    setSelectedLot,
    setSelectedUsd,
    updateAlphaFilter,
    scanAlphaNow,
    inspectOpportunity,
    executeSignalOrder,
    dispatchSignalWhatsApp,
  } = useTerminalStore(
    useShallow((s) => ({
      alphaData: s.alphaData,
      loadingAlpha: s.loadingAlpha,
      locale: s.locale,
      instruments: s.instruments,
      selectedLotBySymbol: s.selectedLotBySymbol,
      selectedUsdBySymbol: s.selectedUsdBySymbol,
      setSelectedLot: s.setSelectedLot,
      setSelectedUsd: s.setSelectedUsd,
      updateAlphaFilter: s.updateAlphaFilter,
      scanAlphaNow: s.scanAlphaNow,
      inspectOpportunity: s.inspectOpportunity,
      executeSignalOrder: s.executeSignalOrder,
      dispatchSignalWhatsApp: s.dispatchSignalWhatsApp,
    }))
  );

  const closedAlphaKey = useTerminalStore((s) =>
    Object.values(s.latestTicks)
      .filter((t) => t.status === "MARKET_CLOSED" || t.market_open === false)
      .map((t) => t.symbol)
      .sort()
      .join(",")
  );
  const closedAlphaSet = useMemo(
    () => new Set(closedAlphaKey ? closedAlphaKey.split(",") : []),
    [closedAlphaKey]
  );
  const decimalsBySym = useMemo(() => {
    const m: Record<string, number> = {};
    for (const inst of instruments) m[inst.symbol] = inst.decimals;
    return m;
  }, [instruments]);

  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";
  const isTr = locale === "tr";
  const [showFilteredOut, setShowFilteredOut] = useState(true);
  const [sortKey, setSortKey] = useState<SortKey>("rank");
  const [sortAsc, setSortAsc] = useState(true);
  const [usdDrafts, setUsdDrafts] = useState<Record<string, string>>({});
  const [lotDrafts, setLotDrafts] = useState<Record<string, string>>({});
  const [activeTriggers, setActiveTriggers] = useState<Record<string, { id: string; trigger_price: number; direction: string }>>({});

  useEffect(() => {
    let cancelled = false;
    const loadTriggers = async () => {
      try {
        const res = await fetch(`${getApiBase()}/api/alerts/triggers?status=ACTIVE`, { cache: "no-store" });
        if (!res.ok || cancelled) return;
        const rows = (await res.json()) as { id: string; symbol: string; trigger_price: number; direction: string }[];
        const map: Record<string, { id: string; trigger_price: number; direction: string }> = {};
        for (const r of rows) {
          map[r.symbol] = { id: r.id, trigger_price: r.trigger_price, direction: r.direction };
        }
        setActiveTriggers(map);
      } catch {
        // ignore
      }
    };
    void loadTriggers();
    return () => {
      cancelled = true;
    };
  }, []);

  const toggleTriggerAlarm = async (opp: AlphaOpportunity) => {
    const existing = activeTriggers[opp.symbol];
    const stNow = useTerminalStore.getState();
    try {
      if (existing) {
        await fetch(`${getApiBase()}/api/alerts/triggers/${encodeURIComponent(existing.id)}`, { method: "DELETE" });
        setActiveTriggers((prev) => {
          const next = { ...prev };
          delete next[opp.symbol];
          return next;
        });
        stNow.showToast(`🔕 ${opp.symbol} tetik alarmı kaldırıldı`, "ok");
        return;
      }
      const effDir = opp.direction !== "NEUTRAL" ? opp.direction : (opp.nearest_direction ?? "BUY");
      const trigPx = Number(opp.trigger_price ?? opp.price ?? 0);
      const res = await fetch(`${getApiBase()}/api/alerts/triggers`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symbol: opp.symbol,
          direction: effDir,
          trigger_price: trigPx,
          min_alpha_score: 0,
          notify_whatsapp: true,
        }),
      });
      if (!res.ok) throw new Error("Alarm kaydedilemedi");
      const created = (await res.json()) as { id: string; trigger_price: number; direction: string };
      setActiveTriggers((prev) => ({
        ...prev,
        [opp.symbol]: { id: created.id, trigger_price: created.trigger_price, direction: created.direction },
      }));
      stNow.showToast(
        `🔔 ${opp.symbol} ${effDir} kırılım alarmı kuruldu (Tetik: ${trigPx.toFixed(decimalsBySym[opp.symbol] ?? 2)})`,
        "ok"
      );
    } catch {
      stNow.showToast("Tetik alarmı kaydedilemedi", "err");
    }
  };

  const resolveRowUsd = (sym: string) => selectedUsdBySymbol[sym] ?? DEFAULT_TRADE_USD;
  const resolveRowLot = (sym: string) => selectedLotBySymbol[sym] ?? getLotSpec(sym).minLot;

  const filter: AlphaFilterConfig = alphaData?.filter ?? {
    preset: "BALANCED",
    strictness: 55,
    min_alpha_score: 78,
    min_rr: 2.2,
    strong_trend_only: false,
    asset_class: "ALL",
    timeframe_scope: "INTRADAY",
    cooldown_minutes: 15,
    whatsapp_auto_forward_top3: false,
  };

  const [sliderDraft, setSliderDraft] = useState<number>(filter.strictness);
  const sliderTimerRef = useRef<number | null>(null);

  useEffect(() => {
    setSliderDraft(filter.strictness);
  }, [filter.strictness, filter.preset]);

  const liveThresholds = useMemo(() => {
    if (sliderDraft === filter.strictness) {
      return { minAlpha: filter.min_alpha_score, minRr: filter.min_rr };
    }
    const calc = strictnessToThresholds(sliderDraft);
    return { minAlpha: calc.minAlpha, minRr: calc.minRr };
  }, [sliderDraft, filter.strictness, filter.min_alpha_score, filter.min_rr]);

  const applyPreset = (p: (typeof PRESETS)[number]) => {
    if (sliderTimerRef.current) window.clearTimeout(sliderTimerRef.current);
    setSliderDraft(p.strictness);
    void updateAlphaFilter({
      ...filter,
      preset: p.id,
      strictness: p.strictness,
      min_alpha_score: p.min_alpha_score,
      min_rr: p.min_rr,
      strong_trend_only: p.strong_trend_only,
      cooldown_minutes: p.cooldown_minutes,
    });
  };

  const handleSliderChange = (strictnessVal: number) => {
    setSliderDraft(strictnessVal);
    if (sliderTimerRef.current) window.clearTimeout(sliderTimerRef.current);
    const { minAlpha, minRr, matchedPreset } = strictnessToThresholds(strictnessVal);
    sliderTimerRef.current = window.setTimeout(() => {
      void updateAlphaFilter({
        ...filter,
        preset: matchedPreset,
        strictness: strictnessVal,
        min_alpha_score: minAlpha,
        min_rr: minRr,
        strong_trend_only: strictnessVal >= 85,
      });
    }, 180);
  };

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(key === "rank" || key === "trigger_distance_pct");
    }
  };

  const isOppClosed = (o: AlphaOpportunity) =>
    o.market_open === false || o.feed_status === "MARKET_CLOSED" || closedAlphaSet.has(o.symbol);

  const assetCounts = useMemo(() => {
    const counts: Record<string, number> = { ALL: 0, CRYPTO: 0, COMMODITIES: 0, FOREX: 0, INDICES: 0 };
    for (const o of alphaData?.opportunities ?? []) {
      counts.ALL += 1;
      counts[o.asset_class] = (counts[o.asset_class] ?? 0) + 1;
    }
    return counts;
  }, [alphaData?.opportunities]);

  // Strictly filter by selected Asset Class AND keep live-open markets above closed weekend markets!
  const sortedRows = useMemo(() => {
    const list = alphaData?.opportunities ?? [];
    const byAsset =
      filter.asset_class === "ALL" ? list : list.filter((o) => o.asset_class === filter.asset_class);
    const base = showFilteredOut ? byAsset : byAsset.filter((o) => o.passes_filter);

    return [...base].sort((a, b) => {
      const aOpen = isOppClosed(a) ? 0 : 1;
      const bOpen = isOppClosed(b) ? 0 : 1;
      if (bOpen !== aOpen) return bOpen - aOpen;

      if (sortKey === "rank") {
        return sortAsc ? a.rank - b.rank : b.rank - a.rank;
      }
      const av = Number(a[sortKey] ?? 0);
      const bv = Number(b[sortKey] ?? 0);
      if (av !== bv) return sortAsc ? av - bv : bv - av;
      return a.rank - b.rank;
    });
  }, [alphaData?.opportunities, filter.asset_class, showFilteredOut, sortKey, sortAsc, closedAlphaSet]);

  // Top-3 Breakout Radar: Qualified Passing first, then Top Open-Market Near-Breakout Watch Candidates
  const radarCards = useMemo(() => {
    const rawRadar = alphaData?.radar_top3?.length ? alphaData.radar_top3 : alphaData?.top3 ?? [];
    const filteredRadar =
      filter.asset_class === "ALL"
        ? rawRadar
        : rawRadar.filter((o) => o.asset_class === filter.asset_class);
    if (filteredRadar.length >= 3) return filteredRadar.slice(0, 3);

    const used = new Set(filteredRadar.map((o) => o.symbol));
    const extras = sortedRows.filter((o) => !used.has(o.symbol));
    return [...filteredRadar, ...extras].slice(0, 3);
  }, [alphaData?.radar_top3, alphaData?.top3, filter.asset_class, sortedRows]);

  const scopedPassingCount = useMemo(
    () => sortedRows.filter((o) => o.passes_filter).length,
    [sortedRows]
  );
  const { version: engineVersion } = useEngineVersion();

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 sm:space-y-5 bg-canvas">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <Radar className="w-5 h-5 text-gold shrink-0" />
            <h1 className="text-base sm:text-lg font-semibold text-ink">
              {isTr
                ? "Fırsat Tarayıcısı — Canlı Kırılım & Alfa Radarı"
                : "Alpha Scanner — Live Breakout & Profit Radar"}
            </h1>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-elevated border border-hairline text-gold">
              {isTr
                ? `Canlı Piyasa Öncelikli · Beyin ${engineVersion} (Orderflow + Meta-Label)`
                : `Live-Market Priority · Brain ${engineVersion} (Orderflow + Meta-Label)`}
            </span>
          </div>
          <p className="text-xs text-muted mt-0.5">
            {isTr
              ? `Açık piyasaları en üstte sıralar; her parite için Quant ${engineVersion} (SFP + CVD + Killzone + Kapalı Mum), Hurst/ER rejimini ve kalibre edilmiş EV kapısını canlı hesaplar.`
              : `Prioritizes live open markets first with genuine Brain ${engineVersion} Orderflow + SMC (SFP + CVD + Killzone), Hurst/ER regime routing, and calibrated EV qualification gates.`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            data-testid="open-pool80-from-alpha-btn"
            onClick={() => useTerminalStore.getState().setActiveTab("pool")}
            className="h-8 px-3 rounded-lg bg-[#132238] hover:bg-[#192D49] border border-[#38BDF8]/60 text-[#38BDF8] text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <span>🌐 80-Parite Havuz &amp; Kör Rapor</span>
          </button>
          <SizeDisplayToggle />
          <span className="px-2.5 py-1 rounded bg-long/15 border border-long/40 text-long font-mono text-xs tabular-nums">
            {scopedPassingCount} {isTr ? "Onaylı" : "Passing"}
          </span>
          <span className="px-2.5 py-1 rounded bg-elevated border border-hairline text-muted font-mono text-xs tabular-nums">
            {Math.max(0, sortedRows.length - scopedPassingCount)} {isTr ? "İzlemede" : "Watching"}
          </span>
          <button
            onClick={() => void scanAlphaNow()}
            className="h-8 px-3 rounded bg-elevated hover:bg-hairline border border-hairline text-ink text-xs font-semibold flex items-center gap-1.5"
          >
            <RefreshCw className={`w-3.5 h-3.5 text-gold ${loadingAlpha ? "animate-spin" : ""}`} />
            <span>{isTr ? "Yeniden Tara" : "Rescan"}</span>
          </button>
        </div>
      </div>

      {/* Persistent Filter & Synced Frequency Control Bar */}
      <section className="p-3.5 rounded bg-panel border border-hairline space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* 1-Click Preset Segmented Control */}
          <div className="flex flex-wrap items-center gap-1.5">
            {PRESETS.map((p) => {
              const active = filter.preset === p.id;
              return (
                <button
                  key={p.id}
                  data-testid={`alpha-preset-${p.id.toLowerCase()}`}
                  onClick={() => applyPreset(p)}
                  className={`px-3 py-1.5 rounded border text-left transition-colors ${
                    active
                      ? "bg-elevated border-gold text-ink"
                      : "bg-canvas border-hairline text-muted hover:text-ink"
                  }`}
                >
                  <div className="text-xs font-mono font-bold leading-tight">
                    {isTr ? p.labelTr : p.labelEn}
                  </div>
                  <div className="text-[10px] font-mono text-muted">{isTr ? p.subTr : p.subEn}</div>
                </button>
              );
            })}
            {filter.preset === "CUSTOM" && (
              <span className="px-2.5 py-1.5 rounded border border-gold/50 bg-gold/10 text-gold font-mono text-[11px] font-semibold">
                {isTr ? `ÖZEL (%${sliderDraft})` : `CUSTOM (${sliderDraft}%)`}
              </span>
            )}
          </div>

          {/* Synced Smooth Frequency / Strictness Slider */}
          <div className="w-full sm:flex-1 sm:min-w-[240px] max-w-md px-1 sm:px-2 space-y-1">
            <div className="flex items-center justify-between text-[11px] gap-1">
              <span className="text-muted">{isTr ? "Daha Sık" : "More Frequent"}</span>
              <span
                data-testid="alpha-slider-readout"
                className="font-mono text-gold font-semibold tabular-nums"
              >
                {isTr
                  ? `Min Skor ≥ ${liveThresholds.minAlpha} · Min R:R 1:${liveThresholds.minRr.toFixed(1)}`
                  : `Min Alpha ≥ ${liveThresholds.minAlpha} · Min R:R 1:${liveThresholds.minRr.toFixed(1)}`}
              </span>
              <span className="text-muted">{isTr ? "Daha Seçici" : "Fewer & Stricter"}</span>
            </div>
            <input
              type="range"
              min={0}
              max={100}
              data-testid="alpha-strictness-slider"
              value={sliderDraft}
              onChange={(e) => handleSliderChange(Number(e.target.value))}
              className="w-full accent-[#D4A84B] cursor-pointer h-1.5 bg-canvas rounded-lg"
            />
          </div>

          {/* Cooldown & Auto-Forward */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label className="flex items-center gap-1.5 text-muted">
              <span>{isTr ? "Bekleme:" : "Cooldown:"}</span>
              <select
                value={filter.cooldown_minutes}
                onChange={(e) =>
                  void updateAlphaFilter({
                    ...filter,
                    cooldown_minutes: Number(e.target.value) as 5 | 15 | 30 | 60,
                  })
                }
                className="h-7 px-2 rounded bg-canvas border border-hairline font-mono text-ink text-xs"
              >
                <option value={5}>{isTr ? "5dk" : "5m"}</option>
                <option value={15}>{isTr ? "15dk" : "15m"}</option>
                <option value={30}>{isTr ? "30dk" : "30m"}</option>
                <option value={60}>{isTr ? "1S" : "1H"}</option>
              </select>
            </label>

            <button
              onClick={() =>
                void updateAlphaFilter({
                  ...filter,
                  whatsapp_auto_forward_top3: !filter.whatsapp_auto_forward_top3,
                })
              }
              className={`h-7 px-2.5 rounded border text-xs font-medium flex items-center gap-1.5 transition-colors ${
                filter.whatsapp_auto_forward_top3
                  ? "bg-long/15 border-long/50 text-long"
                  : "bg-canvas border-hairline text-muted hover:text-ink"
              }`}
            >
              <Send className="w-3 h-3" />
              <span>
                {isTr
                  ? `Oto-WhatsApp İlk 3: ${filter.whatsapp_auto_forward_top3 ? "AÇIK" : "KAPALI"}`
                  : `Auto-WhatsApp Top 3: ${filter.whatsapp_auto_forward_top3 ? "ON" : "OFF"}`}
              </span>
            </button>
          </div>
        </div>

        {/* Working Asset Class & Timeframe Scope Pills */}
        <div className="pt-2 border-t border-hairline/70 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {ASSET_FILTERS.map((af) => (
              <button
                key={af.id}
                data-testid={`alpha-asset-filter-${af.id.toLowerCase()}`}
                onClick={() => void updateAlphaFilter({ ...filter, asset_class: af.id })}
                className={`px-2.5 py-1 rounded text-[11px] font-medium border transition-colors inline-flex items-center gap-1 ${
                  filter.asset_class === af.id
                    ? "bg-elevated border-gold/60 text-gold font-semibold"
                    : "bg-canvas border-hairline text-muted hover:text-ink"
                }`}
              >
                <span>{isTr ? af.labelTr : af.labelEn}</span>
                <span className="font-mono text-[10px] opacity-80">({assetCounts[af.id] ?? 0})</span>
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {TF_SCOPES.map((tf) => (
              <button
                key={tf.id}
                data-testid={`alpha-tf-${tf.id.toLowerCase()}`}
                onClick={() => void updateAlphaFilter({ ...filter, timeframe_scope: tf.id })}
                className={`px-2.5 py-1 rounded text-[11px] font-mono border transition-colors ${
                  filter.timeframe_scope === tf.id
                    ? "bg-elevated border-gold/50 text-gold font-semibold"
                    : "bg-canvas border-hairline text-muted hover:text-ink"
                }`}
              >
                {isTr ? tf.labelTr : tf.labelEn}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Unavailable Feeds Notice */}
      {(alphaData?.unavailable?.length ?? 0) > 0 && (
        <div className="px-3 py-2 rounded bg-short/10 border border-short/30 text-xs text-short flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 shrink-0" />
          <span>
            {isTr
              ? `Veri Akışı Bağlı Değil (sıralama dışı): ${alphaData?.unavailable?.join(", ")}`
              : `Feed Disconnected (excluded from live ranking): ${alphaData?.unavailable?.join(", ")}`}
          </span>
        </div>
      )}

      {/* Top 3 Spotlight & Near-Breakout Radar Cards */}
      <section className="space-y-2.5" data-testid="alpha-top3-radar">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <span className="text-xs font-semibold text-ink flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-gold" />
            {isTr ? "İlk 3 Canlı Fırsat & Kırılım Radarı" : "Top 3 Live Setups & Breakout Radar"}
          </span>
          <span className="text-[11px] font-mono text-muted">
            {scopedPassingCount > 0
              ? isTr
                ? `${scopedPassingCount} Onaylı Fırsat Aktif`
                : `${scopedPassingCount} Qualified Setups Active`
              : isTr
                ? "Eşik Altında En Yakın 3 Kırılım Adayı İzleniyor"
                : "Monitoring Top 3 Nearest Breakout Candidates"}
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-3.5">
          {radarCards.map((opp: AlphaOpportunity, idx: number) => {
            const closedMkt = isOppClosed(opp);
            const effDir = opp.direction !== "NEUTRAL" ? opp.direction : (opp.nearest_direction ?? "BUY");
            const isBuy = effDir === "BUY";
            const isQualifiedCard = opp.passes_filter || (opp.signal?.status === "QUALIFIED" && opp.direction !== "NEUTRAL");
            const dec = decimalsBySym[opp.symbol] ?? 2;

            return (
              <div
                key={opp.symbol}
                data-testid={`alpha-radar-card-${opp.symbol}`}
                className={`p-4 rounded bg-panel border flex flex-col justify-between gap-3 ${
                  isQualifiedCard
                    ? isBuy
                      ? "border-long/60 shadow-[0_0_24px_-10px_rgba(0,200,150,0.55)]"
                      : "border-short/60 shadow-[0_0_24px_-10px_rgba(242,73,92,0.55)]"
                    : "border-gold/35"
                }`}
              >
                <div className="space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-gold/15 border border-gold/40 text-gold font-bold">
                          {isQualifiedCard
                            ? idx === 0
                              ? isTr
                                ? "#1 ONAYLI"
                                : "#1 LIVE"
                              : `#${idx + 1} ONAYLI`
                            : `🎯 RADAR #${idx + 1}`}
                        </span>
                        <span className="font-mono text-base font-bold text-ink">{opp.symbol}</span>
                        <span
                          className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-bold flex items-center gap-0.5 ${
                            isBuy ? "bg-long/15 text-long" : "bg-short/15 text-short"
                          }`}
                        >
                          {isBuy ? <ArrowUpRight className="w-3 h-3" /> : <ArrowDownRight className="w-3 h-3" />}
                          {opp.direction !== "NEUTRAL"
                            ? formatDirection(opp.direction, locale)
                            : `${effDir} ADAYI`}
                        </span>
                        {opp.tier_label_tr && (
                          <span
                            className={`px-1.5 py-0.5 rounded border text-[10px] font-sans ${tierBadgeStyle(opp.tier_status)}`}
                          >
                            {opp.tier_label_tr}
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-muted mt-1 flex items-center gap-1.5 flex-wrap">
                        <span>
                          {opp.display_name} · {opp.timeframe}
                        </span>
                        <AlphaLivePriceBadge symbol={opp.symbol} fallbackPrice={opp.price} decimals={dec} />
                      </div>
                    </div>

                    <div className="text-right shrink-0">
                      <div className="font-mono text-xl font-bold tabular-nums text-gold leading-none">
                        %{opp.alpha_score}
                      </div>
                      <div className="text-[10px] font-mono text-muted mt-0.5">
                        WR %{opp.win_rate_pct.toFixed(1)} · PF {opp.profit_factor.toFixed(2)}
                      </div>
                    </div>
                  </div>

                  {/* Breakout Trigger & Target Strip */}
                  <div className="grid grid-cols-2 gap-2 p-2 rounded bg-canvas border border-hairline text-xs font-mono tabular-nums">
                    <div>
                      <div className="text-[10px] text-muted flex items-center gap-1 font-sans">
                        <Crosshair className="w-3 h-3 text-gold" />
                        <span>{isTr ? "TETİK & UZAKLIK" : "TRIGGER & DIST"}</span>
                      </div>
                      <div className="text-ink font-bold mt-0.5">
                        {(opp.trigger_price ?? opp.price).toFixed(dec)}{" "}
                        <span className="text-gold text-[11px]">
                          (%{(opp.trigger_distance_pct ?? 0).toFixed(2)})
                        </span>
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-[10px] text-muted font-sans">
                        {isTr ? "HEDEF & R:R" : "TARGET & R:R"}
                      </div>
                      <div className={isBuy ? "text-long font-bold mt-0.5" : "text-short font-bold mt-0.5"}>
                        +%{opp.projected_profit_pct.toFixed(2)} · 1:{opp.rr_ratio}
                      </div>
                    </div>
                  </div>

                  {/* Exact Missing Gate / Trigger Explanation */}
                  <div className="px-2.5 py-1.5 rounded bg-elevated/60 border border-hairline text-[11px] text-ink/90 leading-snug">
                    {opp.missing_for_trigger_tr || opp.ai_catalyst}
                  </div>
                </div>

                {/* Inline $ USD (Default) / Optional Lot Selector + Instant Action Buttons */}
                <div className="space-y-1.5 pt-1">
                  {!isLotMode ? (
                    <div className="flex items-center justify-between gap-1.5 px-2 py-1 rounded bg-canvas border border-hairline font-mono text-[11px]">
                      <span className="text-muted text-[10px]">💵 Tutar ($):</span>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => {
                            const cur = resolveRowUsd(opp.symbol);
                            const next = Math.max(1, cur - (cur <= 10 ? 1 : 5));
                            setSelectedUsd(opp.symbol, next);
                            setUsdDrafts((p) => ({ ...p, [opp.symbol]: String(next) }));
                          }}
                          className="w-5 h-5 rounded bg-elevated border border-hairline text-short font-bold"
                        >
                          -
                        </button>
                        <div className="relative">
                          <span className="absolute left-1.5 top-1/2 -translate-y-1/2 text-[10px] text-gold font-bold pointer-events-none">
                            $
                          </span>
                          <input
                            type="text"
                            inputMode="decimal"
                            data-testid={`alpha-card-usd-input-${opp.symbol}`}
                            aria-label={`${opp.symbol} Dolar Tutarı`}
                            value={usdDrafts[opp.symbol] ?? String(resolveRowUsd(opp.symbol))}
                            onChange={(e) => {
                              const txt = normalizeDecimalDraft(e.target.value);
                              setUsdDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                              if (txt.endsWith(".")) return;
                              const parsed = parseLocaleNumber(txt);
                              if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                                setSelectedUsd(opp.symbol, parsed);
                              }
                            }}
                            onBlur={() => {
                              const raw = usdDrafts[opp.symbol];
                              const parsed = parseLocaleNumber(raw);
                              const clean =
                                raw !== undefined && raw.trim() !== "" && Number.isFinite(parsed)
                                  ? Math.max(1, Number(parsed.toFixed(2)))
                                  : resolveRowUsd(opp.symbol);
                              setSelectedUsd(opp.symbol, clean);
                              setUsdDrafts((p) => ({ ...p, [opp.symbol]: String(clean) }));
                            }}
                            className="w-16 h-5 pl-4 pr-1 rounded bg-panel border border-gold/45 text-gold font-bold text-center text-[11px] outline-none"
                          />
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const cur = resolveRowUsd(opp.symbol);
                            const next = cur + (cur < 10 ? 1 : 5);
                            setSelectedUsd(opp.symbol, next);
                            setUsdDrafts((p) => ({ ...p, [opp.symbol]: String(next) }));
                          }}
                          className="w-5 h-5 rounded bg-elevated border border-hairline text-long font-bold"
                        >
                          +
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-center justify-between gap-1.5 px-2 py-1 rounded bg-canvas border border-hairline font-mono text-[11px]">
                      <span className="text-muted text-[10px]">
                        📦 Lot (≈$
                        {lotToMarginUsd(
                          opp.symbol,
                          resolveRowLot(opp.symbol),
                          opp.signal ? (opp.signal.entry_low + opp.signal.entry_high) / 2 : 1,
                          opp.recommended_leverage || 3
                        ).toFixed(0)}
                        ):
                      </span>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => {
                            const cur = resolveRowLot(opp.symbol);
                            const next = Math.max(getLotSpec(opp.symbol).microMinLot, cur - getLotSpec(opp.symbol).step);
                            setSelectedLot(opp.symbol, next);
                            setLotDrafts((p) => ({ ...p, [opp.symbol]: String(next) }));
                          }}
                          className="w-5 h-5 rounded bg-elevated border border-hairline text-short font-bold"
                        >
                          -
                        </button>
                        <input
                          type="text"
                          inputMode="decimal"
                          data-testid={`alpha-card-lot-input-${opp.symbol}`}
                          value={lotDrafts[opp.symbol] ?? String(resolveRowLot(opp.symbol))}
                          onChange={(e) => {
                            const txt = normalizeDecimalDraft(e.target.value);
                            setLotDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                            if (txt.endsWith(".")) return;
                            const parsed = parseLocaleNumber(txt);
                            if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                              setSelectedLot(opp.symbol, parsed);
                            }
                          }}
                          onBlur={() => {
                            const raw = lotDrafts[opp.symbol];
                            const parsed = parseLocaleNumber(raw);
                            if (raw !== undefined && raw.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                              setSelectedLot(opp.symbol, parsed);
                            }
                            setLotDrafts((p) => {
                              const c = { ...p };
                              delete c[opp.symbol];
                              return c;
                            });
                          }}
                          className="w-16 h-5 px-1 rounded bg-panel border border-gold/45 text-gold font-bold text-center text-[11px] outline-none"
                        />
                        <button
                          type="button"
                          onClick={() => {
                            const cur = resolveRowLot(opp.symbol);
                            const next = cur + getLotSpec(opp.symbol).step;
                            setSelectedLot(opp.symbol, next);
                            setLotDrafts((p) => ({ ...p, [opp.symbol]: String(next) }));
                          }}
                          className="w-5 h-5 rounded bg-elevated border border-hairline text-long font-bold"
                        >
                          +
                        </button>
                      </div>
                    </div>
                  )}
                  <div className="grid grid-cols-3 gap-1.5">
                    <button
                      onClick={() => void inspectOpportunity(opp.symbol, opp.timeframe)}
                      className="h-8 px-2 rounded bg-elevated hover:bg-hairline border border-hairline text-ink text-[11px] font-medium flex items-center justify-center gap-1"
                    >
                      <CandlestickChart className="w-3.5 h-3.5 text-gold" />
                      <span>{isTr ? "Grafik" : "Inspect"}</span>
                    </button>
                    <button
                      type="button"
                      data-testid={`alpha-trigger-alarm-${opp.symbol}`}
                      onClick={() => void toggleTriggerAlarm(opp)}
                      disabled={closedMkt}
                      className={`h-8 px-2 rounded border text-[11px] font-medium flex items-center justify-center gap-1 disabled:opacity-40 ${
                        activeTriggers[opp.symbol]
                          ? "bg-gold/20 border-gold text-gold font-semibold"
                          : "bg-elevated hover:bg-gold/15 border-hairline hover:border-gold/40 text-ink"
                      }`}
                      title="Kırılım tetik seviyesine ulaşıldığında bildirim + WhatsApp gönder"
                    >
                      {activeTriggers[opp.symbol] ? (
                        <BellRing className="w-3.5 h-3.5 text-gold shrink-0" />
                      ) : (
                        <Bell className="w-3.5 h-3.5 text-gold shrink-0" />
                      )}
                      <span className="truncate">{activeTriggers[opp.symbol] ? "Alarm Aktif" : "Tetikte Bildir"}</span>
                    </button>
                    <button
                      onClick={() =>
                        void executeSignalOrder(
                          opp.signal,
                          undefined,
                          isLotMode ? resolveRowLot(opp.symbol) : undefined,
                          isLotMode ? undefined : resolveRowUsd(opp.symbol)
                        )
                      }
                      disabled={
                        closedMkt ||
                        !opp.signal?.can_execute ||
                        opp.signal?.direction === "NEUTRAL" ||
                        opp.signal?.status === "BLOCKED" ||
                        opp.direction === "NEUTRAL"
                      }
                      className={`h-8 px-2 rounded border text-[11px] font-semibold flex items-center justify-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed ${
                        isBuy
                          ? "bg-long/20 hover:bg-long/30 border-long/45 text-long"
                          : "bg-short/20 hover:bg-short/30 border-short/45 text-short"
                      }`}
                    >
                      <Play className="w-3 h-3 shrink-0" />
                      <span className="truncate">
                        {isLotMode
                          ? `${formatLotLabel(opp.symbol, resolveRowLot(opp.symbol))} ${effDir}`
                          : `${formatUsdAmount(resolveRowUsd(opp.symbol))} ${effDir}`}
                      </span>
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Live Ranked Opportunity Table */}
      <section className="rounded bg-panel border border-hairline overflow-hidden">
        <div className="px-4 py-2.5 border-b border-hairline flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-semibold text-ink">
              {isTr
                ? `Canlı Sıralı Piyasa Matrisi (${sortedRows.length} Parite)`
                : `Live Ranked Market Matrix (${sortedRows.length} Monitored)`}
            </span>
            <span className="font-mono text-[11px] text-muted">
              {alphaData?.trend_locked_count ?? 0} {isTr ? "Trend Kilitli" : "Trend-Locked"}
            </span>
          </div>

          <button
            onClick={() => setShowFilteredOut(!showFilteredOut)}
            className={`px-2.5 py-1 rounded text-[11px] border flex items-center gap-1.5 ${
              showFilteredOut
                ? "bg-elevated border-hairline text-ink"
                : "bg-canvas border-hairline text-muted"
            }`}
          >
            <Filter className="w-3 h-3 text-gold" />
            <span>
              {showFilteredOut
                ? isTr
                  ? "Tüm Pariteler"
                  : "Showing All Pairs"
                : isTr
                  ? "Sadece Onaylılar"
                  : "Qualifying Only"}
            </span>
          </button>
        </div>

        <div className="overflow-x-auto">
          {/* Mobile & Compact Foldable Cards */}
          <div className="md:hidden p-3 space-y-2.5">
            {sortedRows.map((opp, idx) => {
              const closedMkt = isOppClosed(opp);
              const effDir = opp.direction !== "NEUTRAL" ? opp.direction : (opp.nearest_direction ?? "BUY");
              const isBuy = opp.direction === "BUY";
              const isSell = opp.direction === "SELL";
              const dec = decimalsBySym[opp.symbol] ?? 2;
              return (
                <div
                  key={opp.symbol}
                  className={`p-3 rounded-xl bg-canvas border border-hairline space-y-2.5 ${
                    closedMkt ? "opacity-55" : !opp.passes_filter ? "opacity-85" : ""
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="space-y-1 min-w-0">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="font-mono text-[11px] text-muted">#{idx + 1}</span>
                        <span className="font-mono text-sm font-bold text-ink">{opp.symbol}</span>
                        <AlphaLivePriceBadge symbol={opp.symbol} fallbackPrice={opp.price} decimals={dec} />
                        <span
                          className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-bold ${
                            isBuy
                              ? "bg-long/15 text-long"
                              : isSell
                                ? "bg-short/15 text-short"
                                : "bg-elevated text-gold"
                          }`}
                        >
                          {opp.direction !== "NEUTRAL"
                            ? formatDirection(opp.direction, locale)
                            : `İZLEME (${effDir})`}
                        </span>
                        {closedMkt ? (
                          <span className="px-1.5 py-0.5 rounded bg-indigo-500/15 border border-indigo-400/30 text-indigo-300 text-[10px]">
                            🌙 Piyasa Kapalı
                          </span>
                        ) : (
                          opp.tier_label_tr && (
                            <span
                              className={`px-1.5 py-0.5 rounded border text-[10px] ${tierBadgeStyle(opp.tier_status)}`}
                            >
                              {opp.tier_label_tr}
                            </span>
                          )
                        )}
                      </div>
                      <div className="text-[11px] text-muted leading-snug">
                        {opp.missing_for_trigger_tr || opp.trend_lock_label}
                      </div>
                    </div>

                    <span
                      className={`px-2 py-1 rounded-lg font-mono text-xs font-bold tabular-nums shrink-0 ${
                        opp.passes_filter ? "bg-gold/15 border border-gold/40 text-gold" : "bg-elevated text-muted"
                      }`}
                    >
                      %{opp.alpha_score}
                    </span>
                  </div>

                  <div className="grid grid-cols-3 gap-1.5 p-2 rounded-lg bg-panel border border-hairline/70 text-[11px] font-mono tabular-nums">
                    <div>
                      <div className="text-[9px] text-muted font-sans">{isTr ? "Tetik & Uzaklık" : "Trigger"}</div>
                      <div className="text-gold font-semibold">
                        {(opp.trigger_price ?? opp.price).toFixed(dec)} (%{(opp.trigger_distance_pct ?? 0).toFixed(2)})
                      </div>
                    </div>
                    <div>
                      <div className="text-[9px] text-muted font-sans">{isTr ? "Hedef & R:R" : "Target & R:R"}</div>
                      <div className="text-long font-semibold">
                        +%{opp.projected_profit_pct.toFixed(2)} · 1:{opp.rr_ratio}
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-[9px] text-muted font-sans">WR / PF ({opp.sample_trades ?? 0})</div>
                      <div className="text-ink font-semibold">
                        %{opp.win_rate_pct.toFixed(1)} / {opp.profit_factor.toFixed(2)}
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5 pt-0.5">
                    {!isLotMode ? (
                      <div className="relative w-20 shrink-0">
                        <span className="absolute left-2 top-1/2 -translate-y-1/2 font-mono text-[11px] text-gold font-bold pointer-events-none">
                          $
                        </span>
                        <input
                          type="text"
                          inputMode="decimal"
                          data-testid={`alpha-mob-usd-input-${opp.symbol}`}
                          value={usdDrafts[opp.symbol] ?? String(resolveRowUsd(opp.symbol))}
                          onChange={(e) => {
                            const txt = normalizeDecimalDraft(e.target.value);
                            setUsdDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                            if (txt.endsWith(".")) return;
                            const parsed = parseLocaleNumber(txt);
                            if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                              setSelectedUsd(opp.symbol, parsed);
                            }
                          }}
                          onBlur={() => {
                            const raw = usdDrafts[opp.symbol];
                            const parsed = parseLocaleNumber(raw);
                            const clean =
                              raw !== undefined && raw.trim() !== "" && Number.isFinite(parsed)
                                ? Math.max(1, Number(parsed.toFixed(2)))
                                : resolveRowUsd(opp.symbol);
                            setSelectedUsd(opp.symbol, clean);
                            setUsdDrafts((p) => ({ ...p, [opp.symbol]: String(clean) }));
                          }}
                          className="w-full h-8 pl-5 pr-1.5 rounded-lg bg-panel border border-gold/45 font-mono text-xs text-gold font-bold text-center outline-none"
                        />
                      </div>
                    ) : (
                      <input
                        type="text"
                        inputMode="decimal"
                        value={lotDrafts[opp.symbol] ?? String(resolveRowLot(opp.symbol))}
                        onChange={(e) => {
                          const txt = normalizeDecimalDraft(e.target.value);
                          setLotDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                          if (txt.endsWith(".")) return;
                          const parsed = parseLocaleNumber(txt);
                          if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                            setSelectedLot(opp.symbol, parsed);
                          }
                        }}
                        className="w-20 h-8 px-1.5 rounded-lg bg-panel border border-gold/45 font-mono text-xs text-gold font-bold text-center outline-none shrink-0"
                      />
                    )}
                    <button
                      type="button"
                      onClick={() => void toggleTriggerAlarm(opp)}
                      disabled={closedMkt}
                      title="Tetikte Bildir"
                      className={`h-8 px-2 rounded-lg border text-[11px] inline-flex items-center justify-center ${
                        activeTriggers[opp.symbol]
                          ? "bg-gold/20 border-gold text-gold"
                          : "bg-elevated border-hairline text-gold"
                      }`}
                    >
                      {activeTriggers[opp.symbol] ? <BellRing className="w-3.5 h-3.5" /> : <Bell className="w-3.5 h-3.5" />}
                    </button>
                    <button
                      type="button"
                      onClick={() => void inspectOpportunity(opp.symbol, opp.timeframe)}
                      className="h-8 px-2.5 rounded-lg bg-elevated hover:bg-hairline border border-hairline text-ink text-[11px] font-medium flex items-center justify-center gap-1"
                    >
                      <CandlestickChart className="w-3.5 h-3.5 text-gold" />
                      <span>{isTr ? "Grafik" : "Chart"}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void executeSignalOrder(
                          opp.signal,
                          undefined,
                          isLotMode ? resolveRowLot(opp.symbol) : undefined,
                          isLotMode ? undefined : resolveRowUsd(opp.symbol)
                        )
                      }
                      disabled={
                        closedMkt ||
                        !opp.signal?.can_execute ||
                        opp.signal?.direction === "NEUTRAL" ||
                        opp.signal?.status === "BLOCKED" ||
                        opp.direction === "NEUTRAL"
                      }
                      className={`flex-1 h-8 px-2 rounded-lg border text-[11px] font-semibold flex items-center justify-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed ${
                        effDir === "SELL"
                          ? "bg-short/20 hover:bg-short/30 border-short/45 text-short"
                          : "bg-long/20 hover:bg-long/30 border-long/45 text-long"
                      }`}
                    >
                      <Play className="w-3 h-3 shrink-0" />
                      <span>
                        {isLotMode
                          ? `${formatLotLabel(opp.symbol, resolveRowLot(opp.symbol))} ${effDir}`
                          : `${formatUsdAmount(resolveRowUsd(opp.symbol))} ${effDir}`}
                      </span>
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Desktop Institutional Matrix */}
          <table className="hidden md:table w-full text-left border-collapse text-xs">
            <thead className="bg-canvas text-muted border-b border-hairline">
              <tr>
                <th className="py-2 px-3 font-medium">
                  <button onClick={() => toggleSort("rank")} className="inline-flex items-center gap-1 hover:text-ink">
                    # <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-3 font-medium">
                  {isTr ? "Parite / Kırılım Koşulu" : "Pair / Breakout Gate"}
                </th>
                <th className="py-2 px-2 font-medium">{isTr ? "Yön / Eğilim" : "Side / Bias"}</th>
                <th className="py-2 px-2 font-medium text-right">
                  <button
                    onClick={() => toggleSort("trigger_distance_pct")}
                    className="inline-flex items-center gap-1 hover:text-ink"
                  >
                    {isTr ? "Tetik & Mesafe" : "Trigger & Dist"} <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-2 font-medium text-right">
                  <button
                    onClick={() => toggleSort("alpha_score")}
                    className="inline-flex items-center gap-1 hover:text-ink"
                  >
                    {isTr ? "Skor" : "Alpha"} <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-2 font-medium text-right">
                  <button
                    onClick={() => toggleSort("projected_profit_pct")}
                    className="inline-flex items-center gap-1 hover:text-ink"
                  >
                    {isTr ? "Hedef / R:R" : "Target / R:R"} <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-2 font-medium">{isTr ? "Rejim & ADX" : "Regime & ADX"}</th>
                <th className="py-2 px-2 font-medium">{isTr ? "24 Mum" : "24-Bar"}</th>
                <th className="py-2 px-2 font-medium text-right">
                  <button
                    onClick={() => toggleSort("win_rate_pct")}
                    className="inline-flex items-center gap-1 hover:text-ink"
                  >
                    {isTr ? "Gerçek WR / PF" : "Real WR / PF"} <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-3 font-medium text-right">{isTr ? "İşlemler" : "Actions"}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/60">
              {sortedRows.map((opp, idx) => {
                const closedMkt = isOppClosed(opp);
                const effDir = opp.direction !== "NEUTRAL" ? opp.direction : (opp.nearest_direction ?? "BUY");
                const dec = decimalsBySym[opp.symbol] ?? 2;
                return (
                  <tr
                    key={opp.symbol}
                    data-testid={`alpha-row-${opp.symbol}`}
                    className={`hover:bg-elevated/40 ${closedMkt ? "opacity-50" : !opp.passes_filter ? "opacity-85" : ""}`}
                  >
                    <td className="py-2 px-3 font-mono text-muted tabular-nums">#{idx + 1}</td>
                    <td className="py-2 px-3 max-w-xs">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="font-mono font-semibold text-ink">{opp.symbol}</span>
                        <AlphaLivePriceBadge symbol={opp.symbol} fallbackPrice={opp.price} decimals={dec} />
                        <span className="text-[10px] px-1 rounded bg-elevated text-muted">
                          {formatAssetClass(opp.asset_class, locale)}
                        </span>
                        {closedMkt ? (
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-500/15 border border-indigo-400/30 text-indigo-300">
                            🌙 Piyasa Kapalı
                          </span>
                        ) : (
                          opp.tier_label_tr && (
                            <span
                              className={`text-[10px] px-1.5 py-0.5 rounded border ${tierBadgeStyle(opp.tier_status)}`}
                            >
                              {opp.tier_label_tr}
                            </span>
                          )
                        )}
                      </div>
                      <div
                        className="text-[10px] text-muted mt-0.5 truncate max-w-[330px]"
                        title={opp.missing_for_trigger_tr || opp.trend_lock_label}
                      >
                        {opp.missing_for_trigger_tr || (
                          <span className={opp.trend_lock_passed ? "text-long" : "text-short"}>
                            {opp.trend_lock_label}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-2 px-2 font-mono font-semibold">
                      {opp.direction !== "NEUTRAL" ? (
                        <span className={opp.direction === "BUY" ? "text-long" : "text-short"}>
                          {formatDirection(opp.direction, locale)}
                        </span>
                      ) : (
                        <span className="text-muted text-[11px]">
                          NÖTR{" "}
                          <span className={effDir === "BUY" ? "text-long" : "text-short"}>
                            (→{effDir})
                          </span>
                        </span>
                      )}
                    </td>
                    <td className="py-2 px-2 text-right font-mono tabular-nums">
                      <div className="text-ink font-semibold">{(opp.trigger_price ?? opp.price).toFixed(dec)}</div>
                      <div className="text-[10px] text-gold">%{(opp.trigger_distance_pct ?? 0).toFixed(2)}</div>
                    </td>
                    <td className="py-2 px-2 text-right font-mono font-bold tabular-nums">
                      <span
                        className={`px-1.5 py-0.5 rounded ${
                          opp.passes_filter ? "bg-gold/15 text-gold" : "bg-elevated text-muted"
                        }`}
                      >
                        %{opp.alpha_score}
                      </span>
                    </td>
                    <td className="py-2 px-2 text-right font-mono tabular-nums">
                      <div className="text-long font-semibold">+%{opp.projected_profit_pct.toFixed(2)}</div>
                      <div className="text-[10px] text-muted">
                        1:{opp.rr_ratio}{" "}
                        {opp.direction !== "NEUTRAL" && opp.recommended_leverage ? (
                          <span className="text-gold">· {opp.recommended_leverage}x</span>
                        ) : null}
                      </div>
                    </td>
                    <td className="py-2 px-2">
                      <span
                        className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                          opp.trend_regime === "STRONG_TREND"
                            ? "bg-long/15 text-long"
                            : opp.trend_regime === "MODERATE_TREND"
                              ? "bg-gold/15 text-gold"
                              : "bg-elevated text-muted"
                        }`}
                      >
                        {formatTrendRegime(opp.trend_regime, locale)}
                        {typeof opp.adx === "number" ? ` · ADX ${opp.adx}` : ""}
                      </span>
                    </td>
                    <td className="py-2 px-2">
                      <MiniSparkline data={opp.sparkline} positive={opp.change_24h_pct >= 0} />
                    </td>
                    <td className="py-2 px-2 text-right font-mono tabular-nums">
                      <div className="text-ink font-semibold">
                        %{opp.win_rate_pct.toFixed(1)} /{" "}
                        <span className={opp.profit_factor >= 1.25 ? "text-long" : opp.profit_factor >= 0.9 ? "text-gold" : "text-short"}>
                          {opp.profit_factor.toFixed(2)}
                        </span>
                      </div>
                      <div className="text-[10px] text-muted">
                        {opp.sample_trades ?? 0} {isTr ? "işl" : "trd"} ·{" "}
                        <span className={opp.spread_ok ? "text-long" : "text-short"}>{opp.spread_pips}p</span>
                      </div>
                    </td>
                    <td className="py-2 px-3 text-right">
                      <div className="inline-flex items-center gap-1">
                        <button
                          onClick={() => void inspectOpportunity(opp.symbol, opp.timeframe)}
                          className="p-1.5 rounded bg-elevated hover:bg-hairline border border-hairline text-ink"
                          title={isTr ? "Grafikte İncele" : "Inspect Chart"}
                        >
                          <CandlestickChart className="w-3 h-3" />
                        </button>
                        <button
                          type="button"
                          data-testid={`alpha-row-trigger-btn-${opp.symbol}`}
                          onClick={() => void toggleTriggerAlarm(opp)}
                          disabled={closedMkt}
                          className={`p-1.5 rounded border ${
                            activeTriggers[opp.symbol]
                              ? "bg-gold/25 border-gold text-gold"
                              : "bg-elevated hover:bg-gold/20 border-hairline text-gold"
                          }`}
                          title={activeTriggers[opp.symbol] ? "Tetik Alarmı Aktif (İptal için tıkla)" : "🔔 Tetikte Bildir (Fiyat Kırılım Alarmı)"}
                        >
                          {activeTriggers[opp.symbol] ? <BellRing className="w-3 h-3" /> : <Bell className="w-3 h-3" />}
                        </button>
                        <button
                          onClick={() => void dispatchSignalWhatsApp(opp.signal_id)}
                          className="p-1.5 rounded bg-elevated hover:bg-gold/20 border border-hairline text-gold"
                          title={isTr ? "WhatsApp Gönder" : "Send to WhatsApp"}
                        >
                          <Send className="w-3 h-3" />
                        </button>
                        {!isLotMode ? (
                          <div className="relative">
                            <span className="absolute left-1.5 top-1/2 -translate-y-1/2 font-mono text-[10px] text-gold font-bold pointer-events-none">
                              $
                            </span>
                            <input
                              type="text"
                              inputMode="decimal"
                              data-testid={`alpha-usd-input-${opp.symbol}`}
                              aria-label={`${opp.symbol} Dolar Tutarı`}
                              value={usdDrafts[opp.symbol] ?? String(resolveRowUsd(opp.symbol))}
                              onChange={(e) => {
                                const txt = normalizeDecimalDraft(e.target.value);
                                setUsdDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                                if (txt.endsWith(".")) return;
                                const parsed = parseLocaleNumber(txt);
                                if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                                  setSelectedUsd(opp.symbol, parsed);
                                }
                              }}
                              onBlur={() => {
                                const raw = usdDrafts[opp.symbol];
                                const parsed = parseLocaleNumber(raw);
                                const clean =
                                  raw !== undefined && raw.trim() !== "" && Number.isFinite(parsed)
                                    ? Math.max(1, Number(parsed.toFixed(2)))
                                    : resolveRowUsd(opp.symbol);
                                setSelectedUsd(opp.symbol, clean);
                                setUsdDrafts((p) => ({ ...p, [opp.symbol]: String(clean) }));
                              }}
                              className="w-16 h-7 pl-4 pr-1 rounded bg-canvas border border-gold/45 font-mono text-[11px] text-gold font-bold text-center outline-none"
                            />
                          </div>
                        ) : (
                          <input
                            type="text"
                            inputMode="decimal"
                            data-testid={`alpha-lot-input-${opp.symbol}`}
                            aria-label={`${opp.symbol} Lot`}
                            value={lotDrafts[opp.symbol] ?? String(resolveRowLot(opp.symbol))}
                            onChange={(e) => {
                              const txt = normalizeDecimalDraft(e.target.value);
                              setLotDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                              if (txt.endsWith(".")) return;
                              const parsed = parseLocaleNumber(txt);
                              if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                                setSelectedLot(opp.symbol, parsed);
                              }
                            }}
                            onBlur={() => {
                              const raw = lotDrafts[opp.symbol];
                              const parsed = parseLocaleNumber(raw);
                              if (raw !== undefined && raw.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                                setSelectedLot(opp.symbol, parsed);
                              }
                              setLotDrafts((p) => {
                                const c = { ...p };
                                delete c[opp.symbol];
                                return c;
                              });
                            }}
                            title={`≈ $${lotToMarginUsd(
                              opp.symbol,
                              resolveRowLot(opp.symbol),
                              opp.signal ? (opp.signal.entry_low + opp.signal.entry_high) / 2 : 1,
                              opp.recommended_leverage || 3
                            ).toFixed(2)} teminat`}
                            className="w-16 h-7 px-1 rounded bg-canvas border border-gold/45 font-mono text-[11px] text-gold font-bold text-center outline-none"
                          />
                        )}
                        <button
                          data-testid={`alpha-exec-btn-${opp.symbol}`}
                          onClick={() =>
                            void executeSignalOrder(
                              opp.signal,
                              undefined,
                              isLotMode ? resolveRowLot(opp.symbol) : undefined,
                              isLotMode ? undefined : resolveRowUsd(opp.symbol)
                            )
                          }
                          disabled={
                            closedMkt ||
                            !opp.signal?.can_execute ||
                            opp.signal?.direction === "NEUTRAL" ||
                            opp.signal?.status === "BLOCKED" ||
                            opp.direction === "NEUTRAL"
                          }
                          className={`px-2 py-1 rounded border font-mono text-[10px] font-semibold inline-flex items-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap ${
                            effDir === "SELL"
                              ? "bg-short/20 hover:bg-short/30 border-short/45 text-short"
                              : "bg-long/20 hover:bg-long/30 border-long/45 text-long"
                          }`}
                          title={isTr ? "İşleme Gir" : "Quick Execute"}
                        >
                          <Play className="w-3 h-3 shrink-0" />
                          <span>
                            {isLotMode
                              ? `${formatLotLabel(opp.symbol, resolveRowLot(opp.symbol))} ${effDir}`
                              : `${formatUsdAmount(resolveRowUsd(opp.symbol))} ${effDir}`}
                          </span>
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
