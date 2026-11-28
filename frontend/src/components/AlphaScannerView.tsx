"use client";

import { memo, useEffect, useMemo, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  ArrowDownRight,
  ArrowUpDown,
  ArrowUpRight,
  CandlestickChart,
  Filter,
  Lock,
  Play,
  Radar,
  RefreshCw,
  Send,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { formatAssetClass, formatDirection, formatTrendRegime } from "@/lib/i18n";
import { LeverageBadge } from "@/components/LeverageBadge";
import { SizeDisplayToggle, useSizeDisplayMode } from "@/components/MT5LotPicker";
import {
  DEFAULT_TRADE_USD,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
  lotToMarginUsd,
} from "@/lib/lots";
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

type SortKey = "rank" | "alpha_score" | "projected_profit_pct" | "rr_ratio" | "adx" | "win_rate_pct";

function MiniSparkline({ data, positive }: { data: number[]; positive: boolean }) {
  if (!data || data.length < 2) return null;
  const min = Math.min(...data);
  const max = Math.max(...data);
  const span = Math.max(max - min, 1e-9);
  const w = 88;
  const h = 24;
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
  decimals,
}: {
  symbol: string;
  decimals: number;
}) {
  const tick = useTerminalStore((s) => s.latestTicks[symbol]);
  const prevRef = useRef<number | null>(null);
  const [flash, setFlash] = useState<"up" | "down" | null>(null);

  const px = tick?.price;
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
  const [sortKey, setSortKey] = useState<SortKey>("alpha_score");
  const [sortAsc, setSortAsc] = useState(false);
  const [usdDrafts, setUsdDrafts] = useState<Record<string, string>>({});
  const [lotDrafts, setLotDrafts] = useState<Record<string, string>>({});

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

  const applyPreset = (p: (typeof PRESETS)[number]) => {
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
    const s = Math.max(0, Math.min(100, strictnessVal)) / 100;
    const minAlpha = Math.round(60 + s * 35);
    const minRr = Number((1.5 + s * 2.5).toFixed(1));
    void updateAlphaFilter({
      ...filter,
      preset: "CUSTOM",
      strictness: strictnessVal,
      min_alpha_score: minAlpha,
      min_rr: minRr,
      strong_trend_only: strictnessVal >= 80,
    });
  };

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(key === "rank");
    }
  };

  const sortedRows = useMemo(() => {
    const list = alphaData?.opportunities ?? [];
    const base = showFilteredOut ? list : list.filter((o) => o.passes_filter);
    return [...base].sort((a, b) => {
      if (sortKey === "alpha_score" && !sortAsc) {
        const aOpen = closedAlphaSet.has(a.symbol) ? 0 : 1;
        const bOpen = closedAlphaSet.has(b.symbol) ? 0 : 1;
        if (bOpen !== aOpen) return bOpen - aOpen;
      }
      const av = Number(a[sortKey]);
      const bv = Number(b[sortKey]);
      if (av !== bv) return sortAsc ? av - bv : bv - av;
      if (b.alpha_score !== a.alpha_score) return b.alpha_score - a.alpha_score;
      if (b.rr_ratio !== a.rr_ratio) return b.rr_ratio - a.rr_ratio;
      return Date.parse(b.signal.created_at) - Date.parse(a.signal.created_at);
    });
  }, [alphaData?.opportunities, showFilteredOut, sortKey, sortAsc, closedAlphaSet]);

  const top3 = useMemo(() => {
    return [...(alphaData?.top3 ?? [])].sort((a, b) => {
      if (b.alpha_score !== a.alpha_score) return b.alpha_score - a.alpha_score;
      if (b.rr_ratio !== a.rr_ratio) return b.rr_ratio - a.rr_ratio;
      return Date.parse(b.signal.created_at) - Date.parse(a.signal.created_at);
    });
  }, [alphaData?.top3]);

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 sm:space-y-5 bg-canvas">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <Radar className="w-5 h-5 text-gold shrink-0" />
            <h1 className="text-base sm:text-lg font-semibold text-ink">
              {isTr
                ? "Fırsat Tarayıcısı — En Yüksek Kâr Fırsatları"
                : "Alpha Scanner — Top Profit Opportunities"}
            </h1>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-elevated border border-hairline text-gold">
              {isTr ? "Trend Kilidi Aktif" : "Hard Trend-Lock Active"}
            </span>
          </div>
          <p className="text-xs text-muted mt-0.5">
            {isTr
              ? "Her pariteyi R:R (%30), 4S+1S Trend/ADX (%25), Volatilite Patlaması (%20), AI Katalizör (%15) ve Strateji Beklentisine (%10) göre 0–100 arası sıralar."
              : "Ranks every market (0–100 Alpha Score) across R:R (30%), 4H+1H Trend/ADX (25%), Volatility Expansion (20%), AI Catalyst (15%), and Strategy Expectancy (10%)."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <SizeDisplayToggle />
          <span className="px-2.5 py-1 rounded bg-long/15 border border-long/40 text-long font-mono text-xs tabular-nums">
            {alphaData?.passing_count ?? 0} {isTr ? "Uygun" : "Passing"}
          </span>
          <span className="px-2.5 py-1 rounded bg-elevated border border-hairline text-muted font-mono text-xs tabular-nums">
            {alphaData?.filtered_out_count ?? 0} {isTr ? "Elenen" : "Filtered Out"}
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

      {/* Persistent Filter & Frequency Control Bar */}
      <section className="p-3.5 rounded bg-panel border border-hairline space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* 1-Click Preset Segmented Control */}
          <div className="flex flex-wrap items-center gap-1.5">
            {PRESETS.map((p) => {
              const active = filter.preset === p.id;
              return (
                <button
                  key={p.id}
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
          </div>

          {/* Smooth Frequency / Strictness Slider */}
          <div className="w-full sm:flex-1 sm:min-w-[240px] max-w-md px-1 sm:px-2 space-y-1">
            <div className="flex items-center justify-between text-[11px] gap-1">
              <span className="text-muted">{isTr ? "Daha Sık" : "More Frequent"}</span>
              <span className="font-mono text-gold font-semibold tabular-nums">
                {isTr
                  ? `Min Skor ≥ ${filter.min_alpha_score} · Min R:R 1:${filter.min_rr.toFixed(1)}`
                  : `Min Alpha ≥ ${filter.min_alpha_score} · Min R:R 1:${filter.min_rr.toFixed(1)}`}
              </span>
              <span className="text-muted">{isTr ? "Daha Seçici" : "Fewer & Stricter"}</span>
            </div>
            <input
              type="range"
              min={0}
              max={100}
              value={filter.strictness}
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

        {/* Asset Class & Timeframe Scope Pills */}
        <div className="pt-2 border-t border-hairline/70 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {ASSET_FILTERS.map((af) => (
              <button
                key={af.id}
                onClick={() => void updateAlphaFilter({ ...filter, asset_class: af.id })}
                className={`px-2.5 py-1 rounded text-[11px] font-medium border transition-colors ${
                  filter.asset_class === af.id
                    ? "bg-elevated border-gold/50 text-ink"
                    : "bg-canvas border-hairline text-muted hover:text-ink"
                }`}
              >
                {isTr ? af.labelTr : af.labelEn}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {TF_SCOPES.map((tf) => (
              <button
                key={tf.id}
                onClick={() => void updateAlphaFilter({ ...filter, timeframe_scope: tf.id })}
                className={`px-2.5 py-1 rounded text-[11px] font-mono border transition-colors ${
                  filter.timeframe_scope === tf.id
                    ? "bg-elevated border-gold/50 text-gold"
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

      {/* Top 3 Spotlight Cards */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-ink flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-gold" />
            {isTr ? "İlk 3 Öne Çıkan Fırsat" : "Top 3 Spotlight Setups"}
          </span>
          <span className="text-[11px] font-mono text-muted">
            {isTr ? "Ters Trend İşlem Yasaklı" : "Zero Counter-Trend Permitted"}
          </span>
        </div>

        {top3.length === 0 ? (
          <div className="p-6 rounded bg-panel border border-hairline text-center space-y-2">
            <div className="text-sm font-medium text-ink">
              {isTr
                ? `Şu anda seçili eşiği sağlayan parite yok (Skor ≥ ${filter.min_alpha_score}, R:R ≥ 1:${filter.min_rr.toFixed(1)}).`
                : `No pairs currently satisfy your ${filter.preset} strictness threshold (Alpha ≥ ${filter.min_alpha_score}, R:R ≥ 1:${filter.min_rr.toFixed(1)}).`}
            </div>
            <div className="text-xs text-muted">
              {isTr
                ? "Daha fazla kurulum görmek için DENGELİ / AKTİF moduna geçin veya kaydırıcıyı sola çekin."
                : "Switch to BALANCED or ACTIVE, or move the frequency slider left to surface more setups."}
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-3.5">
            {top3.map((opp: AlphaOpportunity, idx: number) => {
              const isBuy = opp.direction === "BUY";
              return (
                <div
                  key={opp.symbol}
                  className={`p-4 rounded bg-panel border flex flex-col justify-between gap-3 ${
                    isBuy
                      ? "border-long/60 shadow-[0_0_24px_-10px_rgba(0,200,150,0.55)]"
                      : "border-short/60 shadow-[0_0_24px_-10px_rgba(242,73,92,0.55)]"
                  }`}
                >
                  <div className="space-y-2.5">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-gold/15 border border-gold/40 text-gold font-bold">
                            {idx === 0 ? (isTr ? "#1 EN YÜKSEK" : "#1 TOP") : `#${idx + 1}`}
                          </span>
                          <span className="font-mono text-base font-bold text-ink">
                            {opp.symbol}
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded font-mono text-[11px] font-bold flex items-center gap-0.5 ${
                              isBuy ? "bg-long/15 text-long" : "bg-short/15 text-short"
                            }`}
                          >
                            {isBuy ? (
                              <ArrowUpRight className="w-3 h-3" />
                            ) : (
                              <ArrowDownRight className="w-3 h-3" />
                            )}
                            {formatDirection(opp.direction, locale)}
                          </span>
                        </div>
                        <div className="text-[11px] text-muted mt-0.5 flex items-center gap-1.5 flex-wrap">
                          <span>{opp.display_name} · {opp.timeframe}</span>
                          <AlphaLivePriceBadge symbol={opp.symbol} decimals={decimalsBySym[opp.symbol] ?? 2} />
                        </div>
                      </div>

                      <div className="text-right">
                        <div className="font-mono text-xl font-bold tabular-nums text-gold leading-none">
                          %{opp.alpha_score}
                        </div>
                        <div className="text-[10px] font-mono text-muted mt-0.5">
                          {isTr ? "FIRSAT SKORU" : "ALPHA SCORE"}
                        </div>
                      </div>
                    </div>

                    {/* Profit Potential & Trend-Lock Strip */}
                    <div className="grid grid-cols-2 gap-2 p-2 rounded bg-canvas border border-hairline text-xs font-mono tabular-nums">
                      <div>
                        <div className="text-[10px] text-muted">
                          {isTr ? "TAHMİNİ HEDEF & ROE" : "PROJECTED TARGET & ROE"}
                        </div>
                        <div className={isBuy ? "text-long font-bold" : "text-short font-bold"}>
                          +%{opp.projected_profit_pct.toFixed(2)} · 1:{opp.rr_ratio} R:R
                        </div>
                        <div className="mt-1 flex items-center gap-1.5">
                          {opp.direction === "NEUTRAL" || !opp.liquidation_price ? (
                            <span className="text-[11px] text-muted">—</span>
                          ) : (
                            <>
                              <LeverageBadge
                                leverage={opp.recommended_leverage}
                                brokerRatio={opp.broker_leverage_ratio}
                                prefix={isTr ? "Önerilen:" : "Rec:"}
                                locale={locale}
                              />
                              <span className="text-[11px] text-long font-semibold">
                                ROE +{(opp.projected_roe_pct ?? 0).toFixed(1)}%
                              </span>
                            </>
                          )}
                        </div>
                      </div>
                      <div className="text-right">
                        <div className="text-[10px] text-muted">
                          {isTr ? "TREND KİLİDİ" : "TREND-LOCK"}
                        </div>
                        <div className="text-long font-semibold flex items-center justify-end gap-1">
                          <Lock className="w-3 h-3" />
                          <span>{opp.trend_lock_label}</span>
                        </div>
                        {opp.liquidation_price ? (
                          <div className="text-[10px] text-muted mt-1">
                            {isTr ? "Lik:" : "Liq:"} {opp.liquidation_price}
                          </div>
                        ) : null}
                      </div>
                    </div>

                    {/* 5-Factor Compact Pills */}
                    <div className="grid grid-cols-5 gap-1 text-[10px] font-mono tabular-nums text-center">
                      <div className="p-1 rounded bg-elevated">
                        <div className="text-muted">R:R</div>
                        <div className="text-ink font-semibold">{opp.factors.rr_score.toFixed(0)}</div>
                      </div>
                      <div className="p-1 rounded bg-elevated">
                        <div className="text-muted">TREND</div>
                        <div className="text-ink font-semibold">
                          {opp.factors.trend_momentum_score.toFixed(0)}
                        </div>
                      </div>
                      <div className="p-1 rounded bg-elevated">
                        <div className="text-muted">VOL</div>
                        <div className="text-ink font-semibold">
                          {opp.factors.volatility_expansion_score.toFixed(0)}
                        </div>
                      </div>
                      <div className="p-1 rounded bg-elevated">
                        <div className="text-muted">AI</div>
                        <div className="text-ink font-semibold">
                          {opp.factors.ai_catalyst_score.toFixed(0)}
                        </div>
                      </div>
                      <div className="p-1 rounded bg-elevated">
                        <div className="text-muted">{isTr ? "BEK" : "EXP"}</div>
                        <div className="text-ink font-semibold">
                          {opp.factors.historical_expectancy_score.toFixed(0)}
                        </div>
                      </div>
                    </div>

                    <div className="text-xs text-muted truncate" title={opp.ai_catalyst}>
                      <span className="text-ink font-medium">{isTr ? "AI Katalizör:" : "AI Catalyst:"}</span>{" "}
                      {opp.ai_catalyst}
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
                                const txt = e.target.value.replace(",", ".");
                                setUsdDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                                const parsed = Number(txt);
                                if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                                  setSelectedUsd(opp.symbol, parsed);
                                }
                              }}
                              onBlur={() => {
                                const raw = usdDrafts[opp.symbol];
                                const parsed = Number(raw);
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
                              const txt = e.target.value.replace(",", ".");
                              setLotDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                              const parsed = Number(txt);
                              if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                                setSelectedLot(opp.symbol, parsed);
                              }
                            }}
                            onBlur={() => {
                              const raw = lotDrafts[opp.symbol];
                              const parsed = Number(raw);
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
                        onClick={() => void dispatchSignalWhatsApp(opp.signal_id)}
                        className="h-8 px-2 rounded bg-elevated hover:bg-gold/15 border border-hairline hover:border-gold/40 text-ink text-[11px] font-medium flex items-center justify-center gap-1"
                      >
                        <Send className="w-3.5 h-3.5 text-gold" />
                        <span>WhatsApp</span>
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
                            ? `${formatLotLabel(opp.symbol, resolveRowLot(opp.symbol))} ${opp.direction}`
                            : `${formatUsdAmount(resolveRowUsd(opp.symbol))} ${opp.direction}`}
                        </span>
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Live Ranked Opportunity Table */}
      <section className="rounded bg-panel border border-hairline overflow-hidden">
        <div className="px-4 py-2.5 border-b border-hairline flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-ink">
              {isTr
                ? `Canlı Sıralı Piyasa Matrisi (${alphaData?.total_monitored ?? 0} Parite)`
                : `Live Ranked Market Matrix (${alphaData?.total_monitored ?? 0} Monitored)`}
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
                ? isTr ? "Tüm Pariteler" : "Showing All Pairs"
                : isTr ? "Sadece Uygunlar" : "Qualifying Only"}
            </span>
          </button>
        </div>

        <div className="overflow-x-auto">
          <div className="md:hidden p-3 space-y-2.5">
            {sortedRows.map((opp) => {
              const isBuy = opp.direction === "BUY";
              const isSell = opp.direction === "SELL";
              return (
                <div
                  key={opp.symbol}
                  className={`p-3 rounded-xl bg-canvas border border-hairline space-y-2.5 ${
                    !opp.passes_filter ? "opacity-65" : ""
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="space-y-1 min-w-0">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="font-mono text-[11px] text-muted">#{opp.rank}</span>
                        <span className="font-mono text-sm font-bold text-ink">{opp.symbol}</span>
                        <span
                          className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-bold ${
                            isBuy
                              ? "bg-long/15 text-long"
                              : isSell
                                ? "bg-short/15 text-short"
                                : "bg-elevated text-muted"
                          }`}
                        >
                          {formatDirection(opp.direction, locale)}
                        </span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-elevated text-muted">
                          {formatAssetClass(opp.asset_class, locale)}
                        </span>
                      </div>
                      <div className="text-[10px] font-mono flex items-center gap-1.5 flex-wrap">
                        {opp.trend_lock_passed ? (
                          <span className="text-long inline-flex items-center gap-0.5">
                            <Lock className="w-2.5 h-2.5" /> {opp.trend_lock_label}
                          </span>
                        ) : (
                          <span className="text-short inline-flex items-center gap-0.5">
                            <ShieldAlert className="w-2.5 h-2.5" /> {opp.trend_lock_label}
                          </span>
                        )}
                        <span className="text-muted">· ADX {opp.adx}</span>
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

                  <div className="grid grid-cols-2 gap-1.5 p-2 rounded-lg bg-panel border border-hairline/70 text-[11px] font-mono tabular-nums">
                    <div>
                      <div className="text-[9px] text-muted font-sans">{isTr ? "Hedef & R:R" : "Target & R:R"}</div>
                      <div className="text-long font-semibold">
                        +%{opp.projected_profit_pct.toFixed(2)} · 1:{opp.rr_ratio}
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-[9px] text-muted font-sans">{isTr ? "WR / PF · Spread" : "WR / PF · Spread"}</div>
                      <div className="text-ink font-semibold">
                        %{opp.win_rate_pct} / {opp.profit_factor} ·{" "}
                        <span className={opp.spread_ok ? "text-long" : "text-short"}>{opp.spread_pips}p</span>
                      </div>
                    </div>
                  </div>

                  {opp.direction !== "NEUTRAL" && opp.liquidation_price && (
                    <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                      <LeverageBadge
                        leverage={opp.recommended_leverage}
                        brokerRatio={opp.broker_leverage_ratio}
                        prefix={isTr ? "Önerilen:" : "Rec:"}
                        locale={locale}
                      />
                      <span className="text-long font-semibold">ROE +{(opp.projected_roe_pct ?? 0).toFixed(1)}%</span>
                    </div>
                  )}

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
                            const txt = e.target.value.replace(",", ".");
                            setUsdDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                            const parsed = Number(txt);
                            if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                              setSelectedUsd(opp.symbol, parsed);
                            }
                          }}
                          onBlur={() => {
                            const raw = usdDrafts[opp.symbol];
                            const parsed = Number(raw);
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
                          const txt = e.target.value.replace(",", ".");
                          setLotDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                          const parsed = Number(txt);
                          if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                            setSelectedLot(opp.symbol, parsed);
                          }
                        }}
                        className="w-20 h-8 px-1.5 rounded-lg bg-panel border border-gold/45 font-mono text-xs text-gold font-bold text-center outline-none shrink-0"
                      />
                    )}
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
                        !opp.signal?.can_execute ||
                        opp.signal?.direction === "NEUTRAL" ||
                        opp.signal?.status === "BLOCKED" ||
                        opp.direction === "NEUTRAL"
                      }
                      className={`flex-1 h-8 px-2 rounded-lg border text-[11px] font-semibold flex items-center justify-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed ${
                        isSell
                          ? "bg-short/20 hover:bg-short/30 border-short/45 text-short"
                          : "bg-long/20 hover:bg-long/30 border-long/45 text-long"
                      }`}
                    >
                      <Play className="w-3 h-3 shrink-0" />
                      <span>
                        {isLotMode
                          ? `${formatLotLabel(opp.symbol, resolveRowLot(opp.symbol))} ${opp.direction === "SELL" ? "SELL" : "BUY"}`
                          : `${formatUsdAmount(resolveRowUsd(opp.symbol))} ${opp.direction === "SELL" ? "SELL" : "BUY"}`}
                      </span>
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          <table className="hidden md:table w-full text-left border-collapse text-xs">
            <thead className="bg-canvas text-muted border-b border-hairline">
              <tr>
                <th className="py-2 px-3 font-medium">
                  <button onClick={() => toggleSort("rank")} className="inline-flex items-center gap-1 hover:text-ink">
                    # <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-3 font-medium">
                  {isTr ? "Parite / Trend Kilidi" : "Pair / Trend-Lock"}
                </th>
                <th className="py-2 px-2 font-medium">{isTr ? "Yön" : "Side"}</th>
                <th className="py-2 px-2 font-medium text-right">
                  <button onClick={() => toggleSort("alpha_score")} className="inline-flex items-center gap-1 hover:text-ink">
                    {isTr ? "Skor" : "Alpha"} <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-2 font-medium text-right">
                  <button onClick={() => toggleSort("projected_profit_pct")} className="inline-flex items-center gap-1 hover:text-ink">
                    {isTr ? "Hedef %" : "Target %"} <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-2 font-medium text-right">
                  <button onClick={() => toggleSort("rr_ratio")} className="inline-flex items-center gap-1 hover:text-ink">
                    R:R <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-2 font-medium">{isTr ? "Kaldıraç / ROE" : "Leverage / ROE"}</th>
                <th className="py-2 px-2 font-medium">{isTr ? "Rejim & ADX" : "Regime & ADX"}</th>
                <th className="py-2 px-2 font-medium">{isTr ? "24 Mum Eğrisi" : "24-Bar Curve"}</th>
                <th className="py-2 px-2 font-medium text-right">
                  <button onClick={() => toggleSort("win_rate_pct")} className="inline-flex items-center gap-1 hover:text-ink">
                    WR / PF <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2 px-2 font-medium text-right">Spread</th>
                <th className="py-2 px-3 font-medium text-right">{isTr ? "İşlemler" : "Actions"}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/60">
              {sortedRows.map((opp) => (
                <tr
                  key={opp.symbol}
                  className={`hover:bg-elevated/40 ${!opp.passes_filter ? "opacity-60" : ""}`}
                >
                  <td className="py-2 px-3 font-mono text-muted tabular-nums">#{opp.rank}</td>
                  <td className="py-2 px-3">
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="font-mono font-semibold text-ink">{opp.symbol}</span>
                      <AlphaLivePriceBadge symbol={opp.symbol} decimals={decimalsBySym[opp.symbol] ?? 2} />
                      <span className="text-[10px] px-1 rounded bg-elevated text-muted">
                        {formatAssetClass(opp.asset_class, locale)}
                      </span>
                    </div>
                    <div className="text-[10px] font-mono mt-0.5 flex items-center gap-1">
                      {opp.trend_lock_passed ? (
                        <span className="text-long flex items-center gap-0.5">
                          <Lock className="w-2.5 h-2.5" /> {opp.trend_lock_label}
                        </span>
                      ) : (
                        <span className="text-short flex items-center gap-0.5">
                          <ShieldAlert className="w-2.5 h-2.5" /> {opp.trend_lock_label}
                        </span>
                      )}
                    </div>
                  </td>
                  <td
                    className={`py-2 px-2 font-mono font-semibold ${
                      opp.direction === "BUY"
                        ? "text-long"
                        : opp.direction === "SELL"
                          ? "text-short"
                          : "text-muted"
                    }`}
                  >
                    {formatDirection(opp.direction, locale)}
                  </td>
                  <td className="py-2 px-2 text-right font-mono font-bold tabular-nums">
                    <span
                      className={`px-1.5 py-0.5 rounded ${
                        opp.passes_filter
                          ? "bg-gold/15 text-gold"
                          : "bg-elevated text-muted"
                      }`}
                    >
                      %{opp.alpha_score}
                    </span>
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums text-long">
                    +%{opp.projected_profit_pct.toFixed(2)}
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums text-ink">
                    1:{opp.rr_ratio}
                  </td>
                  <td className="py-2 px-2 font-mono tabular-nums">
                    <div className="flex items-center gap-1.5">
                      {opp.direction === "NEUTRAL" || !opp.liquidation_price ? (
                        <span className="text-[11px] text-muted">—</span>
                      ) : (
                        <>
                          <LeverageBadge
                            leverage={opp.recommended_leverage}
                            brokerRatio={opp.broker_leverage_ratio}
                            locale={locale}
                          />
                          <span className="text-[11px] text-long font-semibold">
                            +{(opp.projected_roe_pct ?? 0).toFixed(1)}%
                          </span>
                        </>
                      )}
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
                      {formatTrendRegime(opp.trend_regime, locale)} · ADX {opp.adx}
                    </span>
                  </td>
                  <td className="py-2 px-2">
                    <MiniSparkline data={opp.sparkline} positive={opp.change_24h_pct >= 0} />
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums text-ink">
                    %{opp.win_rate_pct} / {opp.profit_factor}
                  </td>
                  <td
                    className={`py-2 px-2 text-right font-mono tabular-nums ${
                      opp.spread_ok ? "text-long" : "text-short"
                    }`}
                  >
                    {opp.spread_pips}p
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
                              const txt = e.target.value.replace(",", ".");
                              setUsdDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                              const parsed = Number(txt);
                              if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                                setSelectedUsd(opp.symbol, parsed);
                              }
                            }}
                            onBlur={() => {
                              const raw = usdDrafts[opp.symbol];
                              const parsed = Number(raw);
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
                            const txt = e.target.value.replace(",", ".");
                            setLotDrafts((p) => ({ ...p, [opp.symbol]: txt }));
                            const parsed = Number(txt);
                            if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                              setSelectedLot(opp.symbol, parsed);
                            }
                          }}
                          onBlur={() => {
                            const raw = lotDrafts[opp.symbol];
                            const parsed = Number(raw);
                            if (raw !== undefined && raw.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                              setSelectedLot(opp.symbol, parsed);
                            }
                            setLotDrafts((p) => {
                              const c = { ...p };
                              delete c[opp.symbol];
                              return c;
                            });
                          }}
                          title={`≈ $${lotToMarginUsd(opp.symbol, resolveRowLot(opp.symbol), opp.signal ? (opp.signal.entry_low + opp.signal.entry_high) / 2 : 1, opp.recommended_leverage || 3).toFixed(2)} teminat`}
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
                          !opp.signal?.can_execute ||
                          opp.signal?.direction === "NEUTRAL" ||
                          opp.signal?.status === "BLOCKED" ||
                          opp.direction === "NEUTRAL"
                        }
                        className={`px-2 py-1 rounded border font-mono text-[10px] font-semibold inline-flex items-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap ${
                          opp.direction === "SELL"
                            ? "bg-short/20 hover:bg-short/30 border-short/45 text-short"
                            : "bg-long/20 hover:bg-long/30 border-long/45 text-long"
                        }`}
                        title={isTr ? "İşleme Gir" : "Quick Execute"}
                      >
                        <Play className="w-3 h-3 shrink-0" />
                        <span>
                          {isLotMode
                            ? `${formatLotLabel(opp.symbol, resolveRowLot(opp.symbol))} ${opp.direction === "SELL" ? "SELL" : "BUY"}`
                            : `${formatUsdAmount(resolveRowUsd(opp.symbol))} ${opp.direction === "SELL" ? "SELL" : "BUY"}`}
                        </span>
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
