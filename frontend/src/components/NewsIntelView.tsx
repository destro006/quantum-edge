"use client";

import { useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  Calendar,
  ChevronDown,
  ChevronUp,
  Flame,
  FlaskConical,
  LineChart,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Target,
} from "lucide-react";
import {
  buildTestWorkspaceHref,
  saveSharedPairContext,
} from "@/components/WorkspaceSwitcher";
import { api } from "@/lib/api";
import type { NewsItem } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

type NewsFilterId = "ALL" | "X_TWEETS" | "SHOCKS" | "GOLD_FX" | "CRYPTO" | "CALENDAR";

const CRYPTO_SET = new Set([
  "BTC/USDT",
  "ETH/USDT",
  "SOL/USDT",
  "BNB/USDT",
  "XRP/USDT",
  "DOGE/USDT",
]);

function formatRelativeAgeTr(iso: string): string {
  try {
    const diffSec = Math.max(0, Math.floor((Date.now() - Date.parse(iso)) / 1000));
    if (diffSec < 60) return `${diffSec}sn önce`;
    const mins = Math.floor(diffSec / 60);
    if (mins < 60) return `${mins}dk önce`;
    const hrs = Math.floor(mins / 60);
    if (hrs < 24) return `${hrs}sa önce`;
    return `${Math.floor(hrs / 24)}g önce`;
  } catch {
    return "";
  }
}

export function NewsIntelView() {
  const router = useRouter();
  const {
    news,
    calendar,
    selectedSymbol,
    timeframe,
    locale,
    fetchNews,
    setSelectedSymbol,
    setActiveTab,
    showToast,
  } = useTerminalStore();
  const isTr = locale === "tr";

  const [activeFilter, setActiveFilter] = useState<NewsFilterId>("ALL");
  const [onlySelectedPair, setOnlySelectedPair] = useState<boolean>(false);
  const [expandedOrigIds, setExpandedOrigIds] = useState<Record<string, boolean>>({});
  const [brief, setBrief] = useState<{ symbol: string; provider: string; brief: string } | null>(null);
  const [loadingBrief, setLoadingBrief] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  const filteredNews = useMemo(() => {
    return news.filter((item) => {
      if (onlySelectedPair && !item.assets.includes(selectedSymbol)) {
        return false;
      }
      if (activeFilter === "X_TWEETS") {
        return item.source_type === "X_TWEET" || Boolean(item.source_handle) || item.source.includes("𝕏");
      }
      if (activeFilter === "SHOCKS") {
        return (item.urgency_score ?? 50) >= 80 || Boolean(item.shockwave_active) || item.impact === "HIGH";
      }
      if (activeFilter === "GOLD_FX") {
        return item.assets.some((a) => !CRYPTO_SET.has(a));
      }
      if (activeFilter === "CRYPTO") {
        return item.assets.some((a) => CRYPTO_SET.has(a));
      }
      return true;
    });
  }, [news, onlySelectedPair, selectedSymbol, activeFilter]);

  const avgSentiment = useMemo(() => {
    const src = filteredNews.length > 0 ? filteredNews : news;
    if (src.length === 0) return 0;
    return src.reduce((acc, n) => acc + n.sentiment_score, 0) / src.length;
  }, [filteredNews, news]);

  const activeShockCount = useMemo(
    () => news.filter((n) => Boolean(n.shockwave_active) || (n.urgency_score ?? 0) >= 85).length,
    [news]
  );

  const generateBrief = async () => {
    setLoadingBrief(true);
    try {
      const encoded = encodeURIComponent(selectedSymbol);
      const res = await api.post<{ symbol: string; provider: string; brief: string }>(
        `/api/ai/brief/${encoded}`
      );
      setBrief(res);
    } catch (err) {
      showToast((err as Error).message, "err");
    } finally {
      setLoadingBrief(false);
    }
  };

  const handleManualRefresh = async () => {
    setRefreshing(true);
    try {
      await fetchNews(true);
    } finally {
      setRefreshing(false);
    }
  };

  const handleGoToChart = (sym: string) => {
    setSelectedSymbol(sym);
    saveSharedPairContext(sym, timeframe);
    setActiveTab("terminal");
  };

  const handleOpenInTest = (item: NewsItem, sym: string) => {
    const symImp = item.symbol_impacts?.[sym] ?? item.sentiment_score;
    const dir: "BUY" | "SELL" = symImp < -0.05 ? "SELL" : "BUY";
    saveSharedPairContext(sym, timeframe);
    const url = buildTestWorkspaceHref({
      symbol: sym,
      timeframe,
      direction: dir,
      budget_usd: 25,
    });
    router.push(url);
  };

  const filterPills: { id: NewsFilterId; label: string }[] = [
    { id: "ALL", label: "Tümü" },
    { id: "X_TWEETS", label: "𝕏 Canlı Tweetler" },
    { id: "SHOCKS", label: "🔥 Son Dakika Şokları (80+)" },
    { id: "GOLD_FX", label: "🥇 Altın & Forex" },
    { id: "CRYPTO", label: "₿ Kripto" },
    { id: "CALENDAR", label: "📅 Ekonomik Takvim" },
  ];

  return (
    <div
      data-testid="news-intel-hub"
      className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 bg-canvas"
    >
      {/* Top Header & Action Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-base sm:text-lg font-semibold text-ink">
              {isTr
                ? "AI Haber, 𝕏 (Tweet) & Makro Nedensellik İstihbaratı"
                : "AI News, X (Twitter) & Macro Causality Intelligence"}
            </h1>
            <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/45 text-[10px] font-mono font-bold text-emerald-300 inline-flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
              <span>𝕏 + Makro Canlı</span>
            </span>
            {activeShockCount > 0 && (
              <span className="px-2 py-0.5 rounded-full bg-short/20 border border-short/60 text-[10px] font-mono font-bold text-short inline-flex items-center gap-1">
                <Flame className="w-3 h-3" />
                <span>{activeShockCount} Yüksek Etki</span>
              </span>
            )}
          </div>
          <p className="text-xs text-muted mt-0.5">
            {isTr
              ? "Gerçek zamanlı 𝕏 (Twitter) + Küresel Makro akışı, Groq & Gemini Türkçe nedensellik sentezi, Fiyatlandı (ATR) dedektörü ve kendi kendine öğrenen kaynak isabeti."
              : "Real-time X (Twitter) & global macro wire with Groq/Gemini Turkish causality, Priced-In ATR detector, and self-learning source accuracy."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void generateBrief()}
            disabled={loadingBrief}
            className="h-8 px-3 rounded-lg bg-gold/20 hover:bg-gold/30 border border-gold/40 text-gold text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>
              {loadingBrief
                ? "Sentezleniyor..."
                : `AI Masa Özeti (${selectedSymbol})`}
            </span>
          </button>
          <button
            type="button"
            data-testid="news-refresh-btn"
            onClick={() => void handleManualRefresh()}
            disabled={refreshing}
            className="h-8 px-3 rounded-lg bg-elevated hover:bg-hairline border border-hairline text-ink text-xs font-medium inline-flex items-center gap-1.5"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? "animate-spin text-gold" : ""}`} />
            <span>{isTr ? "Akışları Yenile" : "Refresh"}</span>
          </button>
        </div>
      </div>

      {/* Filter Bar + Active Pair Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-1">
        <div className="flex flex-wrap items-center gap-1.5">
          {filterPills.map((pill) => {
            const active = activeFilter === pill.id;
            return (
              <button
                key={pill.id}
                type="button"
                data-testid={`news-filter-${pill.id.toLowerCase()}`}
                onClick={() => setActiveFilter(pill.id)}
                className={`h-8 px-2.5 rounded-xl border text-xs font-semibold transition-colors whitespace-nowrap ${
                  active
                    ? "bg-[#151C28] border-gold/70 text-gold"
                    : "bg-panel border-hairline text-muted hover:text-ink"
                }`}
              >
                {pill.label}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          data-testid="news-only-selected-pair-toggle"
          onClick={() => setOnlySelectedPair((v) => !v)}
          className={`h-8 px-3 rounded-xl border text-xs font-mono font-semibold inline-flex items-center gap-1.5 transition-colors ${
            onlySelectedPair
              ? "bg-[#38BDF8]/18 border-[#38BDF8]/65 text-[#38BDF8]"
              : "bg-panel border-hairline text-muted hover:text-ink"
          }`}
        >
          <Target className="w-3.5 h-3.5" />
          <span>Sadece Seçili Parite ({selectedSymbol})</span>
        </button>
      </div>

      {brief && (
        <div className="p-4 rounded-xl bg-panel border border-gold/40 space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-gold">
              AI Parite Sentezi — {brief.symbol}
            </span>
            <span className="font-mono text-[11px] text-muted">{brief.provider}</span>
          </div>
          <p className="text-sm text-ink leading-relaxed">{brief.brief}</p>
        </div>
      )}

      {/* Main Content Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Clustered X & Macro Intelligence Cards */}
        {activeFilter !== "CALENDAR" && (
          <div className="lg:col-span-2 rounded-xl bg-panel border border-hairline overflow-hidden">
            <div className="px-4 py-2.5 border-b border-hairline flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-ink">
                Canlı Kümelenmiş 𝕏 (Tweet) &amp; Küresel Makro Akışı ({filteredNews.length})
              </span>
              <span
                className={`font-mono text-xs font-bold tabular-nums ${
                  avgSentiment > 0.05 ? "text-long" : avgSentiment < -0.05 ? "text-short" : "text-muted"
                }`}
              >
                Net Duygu: {avgSentiment > 0 ? "+" : ""}
                {avgSentiment.toFixed(2)}
              </span>
            </div>

            <div className="divide-y divide-hairline/60">
              {filteredNews.length === 0 ? (
                <div className="p-6 text-center text-xs text-muted">
                  Seçili filtreye uygun canlı 𝕏 tweeti veya makro haber bulunamadı. Filtreyi &ldquo;Tümü&rdquo; yapabilir veya akışları yenileyebilirsiniz.
                </div>
              ) : (
                filteredNews.map((item) => {
                  const isTweet =
                    item.source_type === "X_TWEET" ||
                    Boolean(item.source_handle) ||
                    item.source.includes("𝕏");
                  const isExchange = item.source_type === "EXCHANGE_ALERT";
                  const urgency = item.urgency_score ?? (item.impact === "HIGH" ? 80 : 52);
                  const relPct = item.reliability_pct ?? 78;
                  const corrCnt = item.corroboration_count ?? 1;
                  const titleTr = item.title_tr || item.title;
                  const origTitle = item.original_title || "";
                  const hasDistinctOrig =
                    Boolean(origTitle) && origTitle.trim().toLowerCase() !== titleTr.trim().toLowerCase();
                  const origOpen = Boolean(expandedOrigIds[item.id]);
                  const primaryAsset = item.assets.includes(selectedSymbol)
                    ? selectedSymbol
                    : item.assets[0] || selectedSymbol;

                  return (
                    <article
                      key={item.id}
                      data-testid="news-intel-card"
                      className={`p-3.5 space-y-2 transition-colors hover:bg-elevated/30 ${
                        item.shockwave_active ? "bg-short/5 border-l-2 border-l-short" : ""
                      }`}
                    >
                      {/* Top Meta Strip: Source Type + Handle + Reliability + Urgency + Sentiment */}
                      <div className="flex flex-wrap items-center justify-between gap-1.5 text-[10.5px] font-mono">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className={`px-1.5 py-0.5 rounded font-bold border ${
                              isTweet
                                ? "bg-[#141E30] border-[#38BDF8]/55 text-[#38BDF8]"
                                : isExchange
                                  ? "bg-amber-500/15 border-amber-400/50 text-amber-300"
                                  : "bg-elevated border-hairline text-gold"
                            }`}
                          >
                            {isTweet ? "𝕏 Tweet" : isExchange ? "⚡ Borsa" : "🌐 Makro"}
                          </span>

                          <span className="font-semibold text-ink">
                            {item.source_handle || item.source}
                          </span>

                          <span
                            className="px-1.5 py-0.5 rounded bg-emerald-500/12 border border-emerald-400/40 text-emerald-300"
                            title="Geçmiş +5dk / +15dk / +60dk fiyat hareketi doğrulama isabeti"
                          >
                            🎯 %{relPct} Etki İsabeti
                          </span>

                          {corrCnt >= 2 && (
                            <span className="px-1.5 py-0.5 rounded bg-indigo-500/15 border border-indigo-400/45 text-indigo-200">
                              ✓ {corrCnt}x Kaynak Teyitli
                            </span>
                          )}

                          <span className="text-muted font-sans">
                            {formatRelativeAgeTr(item.published_at)}
                          </span>
                        </div>

                        <div className="flex items-center gap-1.5">
                          {urgency >= 80 && (
                            <span className="px-1.5 py-0.5 rounded bg-short/15 border border-short/50 text-short font-bold">
                              🔥 {urgency}/100
                            </span>
                          )}
                          <span
                            className={`px-1.5 py-0.5 rounded font-bold tabular-nums ${
                              item.sentiment_score > 0.1
                                ? "bg-long/15 text-long border border-long/40"
                                : item.sentiment_score < -0.1
                                  ? "bg-short/15 text-short border border-short/40"
                                  : "bg-elevated text-muted border border-hairline"
                            }`}
                          >
                            {item.sentiment_score > 0 ? "+" : ""}
                            {item.sentiment_score.toFixed(2)}
                          </span>
                        </div>
                      </div>

                      {/* Turkish Headline */}
                      <div className="text-sm font-semibold text-ink leading-snug">{titleTr}</div>

                      {/* Causal Chain & Turkish Takeaway */}
                      {(item.causal_chain_tr || item.ai_summary) && (
                        <div className="px-2.5 py-1.5 rounded-lg bg-[#090D14] border border-[#1E2636] text-[11px] text-indigo-200 leading-snug">
                          <span className="text-gold font-semibold">Nedensellik: </span>
                          <span>{item.causal_chain_tr || item.ai_summary}</span>
                        </div>
                      )}

                      {/* Shockwave or Priced-In Alert Pills */}
                      {(item.shockwave_active || item.priced_in) && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          {item.shockwave_active && (
                            <span className="px-2 py-0.5 rounded-md bg-short/20 border border-short/60 text-[10.5px] font-semibold text-short inline-flex items-center gap-1">
                              <ShieldAlert className="w-3 h-3" />
                              <span>🚨 5dk Şok Dalgası — Yüksek Volatilite</span>
                            </span>
                          )}
                          {item.priced_in && (
                            <span
                              data-testid="news-priced-in-badge"
                              className="px-2 py-0.5 rounded-md bg-amber-500/15 border border-amber-400/55 text-[10.5px] font-semibold text-amber-200 inline-flex items-center gap-1"
                            >
                              <AlertTriangle className="w-3 h-3" />
                              <span>{item.priced_in_note_tr || "⚠️ Fiyatlandı (Geç Giriş Riskli)"}</span>
                            </span>
                          )}
                        </div>
                      )}

                      {/* Affected Symbols Impact Pills + 1-Tap Actions */}
                      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                        <div className="flex flex-wrap items-center gap-1">
                          {item.assets.map((sym) => {
                            const imp = item.symbol_impacts?.[sym] ?? item.sentiment_score;
                            const pct = Math.min(98, Math.max(52, Math.round(50 + Math.abs(imp) * 48)));
                            const arrow = imp > 0.08 ? "↑" : imp < -0.08 ? "↓" : "→";
                            const cls =
                              imp > 0.08
                                ? "bg-long/12 border-long/40 text-long"
                                : imp < -0.08
                                  ? "bg-short/12 border-short/40 text-short"
                                  : "bg-elevated border-hairline text-muted";
                            return (
                              <button
                                key={sym}
                                type="button"
                                onClick={() => handleGoToChart(sym)}
                                className={`px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold transition-opacity hover:opacity-85 ${cls}`}
                              >
                                {sym} {arrow} %{pct}
                              </button>
                            );
                          })}
                        </div>

                        <div className="flex items-center gap-1.5 ml-auto">
                          {hasDistinctOrig && (
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedOrigIds((prev) => ({ ...prev, [item.id]: !origOpen }))
                              }
                              className="h-7 px-2 rounded-lg bg-canvas border border-hairline text-[10.5px] text-muted hover:text-ink inline-flex items-center gap-1"
                            >
                              <span>Orijinal</span>
                              {origOpen ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                            </button>
                          )}

                          <button
                            type="button"
                            onClick={() => handleGoToChart(primaryAsset)}
                            className="h-7 px-2.5 rounded-lg bg-elevated hover:bg-hairline border border-hairline text-[10.5px] font-semibold text-ink inline-flex items-center gap-1"
                          >
                            <LineChart className="w-3 h-3 text-gold" />
                            <span>📈 Grafiğe Git</span>
                          </button>

                          <button
                            type="button"
                            onClick={() => handleOpenInTest(item, primaryAsset)}
                            className="h-7 px-2.5 rounded-lg bg-[#38BDF8]/15 hover:bg-[#38BDF8]/25 border border-[#38BDF8]/55 text-[10.5px] font-semibold text-[#38BDF8] inline-flex items-center gap-1"
                          >
                            <FlaskConical className="w-3 h-3" />
                            <span>🧪 Test İşlemi Aç</span>
                          </button>
                        </div>
                      </div>

                      {origOpen && hasDistinctOrig && (
                        <div className="p-2 rounded-lg bg-canvas border border-hairline text-[11px] font-mono text-muted">
                          {origTitle}
                        </div>
                      )}
                    </article>
                  );
                })
              )}
            </div>
          </div>
        )}

        {/* Economic Calendar Guard Column */}
        <div
          className={`rounded-xl bg-panel border border-hairline overflow-hidden h-fit ${
            activeFilter === "CALENDAR" ? "lg:col-span-3" : ""
          }`}
        >
          <div className="px-4 py-2.5 border-b border-hairline flex items-center justify-between">
            <span className="text-xs font-semibold text-ink inline-flex items-center gap-1.5">
              <Calendar className="w-3.5 h-3.5 text-gold" />
              <span>Ekonomik Takvim Kilidi</span>
            </span>
            <span className="text-[11px] font-mono text-muted">±15dk Tampon</span>
          </div>

          <div className="divide-y divide-hairline/60">
            {calendar.length === 0 ? (
              <div className="p-5 text-center text-xs text-muted">
                Bu hafta yaklaşan yüksek etkili ekonomik takvim verisi bulunmuyor veya takvim akışı sakin.
              </div>
            ) : (
              calendar.map((ev) => (
                <div key={ev.id} className="p-3 space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="font-mono text-xs font-bold text-gold shrink-0">{ev.currency}</span>
                      <span className="text-xs font-medium text-ink truncate">{ev.title}</span>
                    </div>
                    {ev.guard_active ? (
                      <span className="flex items-center gap-1 text-[10px] font-mono text-short shrink-0">
                        <ShieldAlert className="w-3 h-3" /> KİLİT AÇIK
                      </span>
                    ) : (
                      <span className="flex items-center gap-1 text-[10px] font-mono text-long shrink-0">
                        <ShieldCheck className="w-3 h-3" /> TEMİZ
                      </span>
                    )}
                  </div>
                  <div className="flex justify-between text-[11px] font-mono text-muted tabular-nums">
                    <span>{ev.minutes_until >= 0 ? `${ev.minutes_until}dk kaldı` : `${Math.abs(ev.minutes_until)}dk önce`}</span>
                    <span>
                      Beklenti: {ev.forecast} | Önceki: {ev.previous}
                    </span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
