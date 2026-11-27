"use client";

import { useState } from "react";
import { RefreshCw, Sparkles, ShieldAlert, ShieldCheck } from "lucide-react";
import { api } from "@/lib/api";
import { useTerminalStore } from "@/store/useTerminalStore";

export function NewsIntelView() {
  const { news, calendar, selectedSymbol, locale, fetchNews, showToast } = useTerminalStore();
  const isTr = locale === "tr";
  const [brief, setBrief] = useState<{ symbol: string; provider: string; brief: string } | null>(null);
  const [loadingBrief, setLoadingBrief] = useState(false);

  const avgSentiment =
    news.length > 0 ? news.reduce((acc, n) => acc + n.sentiment_score, 0) / news.length : 0;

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

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 sm:space-y-5 bg-canvas">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-ink">
            {isTr ? "AI Haber & Makro Duygu İstihbaratı" : "AI News & Macro Sentiment Intelligence"}
          </h1>
          <p className="text-xs text-muted">
            {isTr
              ? "Groq & Gemini canlı makro sentezi, otomatik sıfır-anahtar FinLexicon yedeği ve Yüksek Etkili USD Haber Kilidi."
              : "Sub-second Groq & Gemini synthesis with automatic Local-FinLexicon zero-key fallback and Red-Folder USD guard."}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => void generateBrief()}
            disabled={loadingBrief}
            className="h-8 px-3 rounded bg-gold/20 hover:bg-gold/30 border border-gold/40 text-gold text-xs font-semibold flex items-center gap-1.5"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>
              {loadingBrief
                ? isTr ? "Sentezleniyor..." : "Synthesizing..."
                : isTr ? `AI Masa Özeti (${selectedSymbol})` : `AI Desk Brief (${selectedSymbol})`}
            </span>
          </button>
          <button
            onClick={() => void fetchNews(true)}
            className="h-8 px-3 rounded bg-elevated hover:bg-hairline border border-hairline text-ink text-xs font-medium flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>{isTr ? "Akışları Yenile" : "Refresh Feeds"}</span>
          </button>
        </div>
      </div>

      {brief && (
        <div className="p-4 rounded bg-panel border border-gold/40 space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-gold">
              {isTr ? `AI Parite Sentezi — ${brief.symbol}` : `AI Pair Synthesis — ${brief.symbol}`}
            </span>
            <span className="font-mono text-[11px] text-muted">{brief.provider}</span>
          </div>
          <p className="text-sm text-ink leading-relaxed">{brief.brief}</p>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Headlines Column */}
        <div className="lg:col-span-2 rounded bg-panel border border-hairline overflow-hidden">
          <div className="px-4 py-2.5 border-b border-hairline flex items-center justify-between">
            <span className="text-xs font-semibold text-ink">
              {isTr ? "Canlı Makro & Kripto Haber Akışı" : "Live Macro & Crypto Wire"}
            </span>
            <span className={`font-mono text-xs tabular-nums ${avgSentiment >= 0 ? "text-long" : "text-short"}`}>
              {isTr ? "Toplam Duygu:" : "Aggregate Sentiment:"} {avgSentiment >= 0 ? "+" : ""}
              {avgSentiment.toFixed(2)}
            </span>
          </div>

          <div className="divide-y divide-hairline/60">
            {news.length === 0 ? (
              <div className="p-6 text-center text-xs text-muted">
                {isTr
                  ? "CoinDesk, Cointelegraph, FXStreet veya Yahoo RSS akışından henüz canlı başlık alınamadı."
                  : "No live headlines reachable from CoinDesk, Cointelegraph, FXStreet, or Yahoo RSS right now."}
              </div>
            ) : (
              news.map((item) => (
                <div key={item.id} className="p-3.5 space-y-1.5 hover:bg-elevated/30">
                  <div className="flex items-start justify-between gap-3">
                    <div className="text-sm font-medium text-ink">{item.title}</div>
                    <span
                      className={`font-mono text-xs font-bold tabular-nums px-1.5 py-0.5 rounded shrink-0 ${
                        item.sentiment_score > 0.1
                          ? "bg-long/15 text-long"
                          : item.sentiment_score < -0.1
                            ? "bg-short/15 text-short"
                            : "bg-elevated text-muted"
                      }`}
                    >
                      {item.sentiment_score > 0 ? "+" : ""}
                      {item.sentiment_score.toFixed(2)}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted">
                    <span className="font-semibold text-ink/80">{item.source}</span>
                    <span>•</span>
                    <span>{item.ai_summary}</span>
                    <span>•</span>
                    <span className="font-mono text-gold">{item.provider}</span>
                    <div className="flex gap-1 ml-auto">
                      {item.assets.map((a) => (
                        <span
                          key={a}
                          className="font-mono px-1.5 py-0.5 rounded bg-elevated border border-hairline text-[10px]"
                        >
                          {a}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Economic Calendar Guard */}
        <div className="rounded bg-panel border border-hairline overflow-hidden h-fit">
          <div className="px-4 py-2.5 border-b border-hairline flex items-center justify-between">
            <span className="text-xs font-semibold text-ink">
              {isTr ? "Ekonomik Takvim Kilidi" : "Economic Calendar Guard"}
            </span>
            <span className="text-[11px] font-mono text-muted">{isTr ? "15dk Tampon" : "15m Buffer"}</span>
          </div>

          <div className="divide-y divide-hairline/60">
            {calendar.length === 0 ? (
              <div className="p-5 text-center text-xs text-muted">
                {isTr
                  ? "Ekonomik takvim verisi alınamadı veya bu hafta yaklaşan yüksek etkili veri yok."
                  : "Economic calendar feed unavailable or no upcoming events this week."}
              </div>
            ) : (
              calendar.map((ev) => (
                <div key={ev.id} className="p-3 space-y-1">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-xs font-bold text-gold">{ev.currency}</span>
                      <span className="text-xs font-medium text-ink">{ev.title}</span>
                    </div>
                    {ev.guard_active ? (
                      <span className="flex items-center gap-1 text-[10px] font-mono text-short">
                        <ShieldAlert className="w-3 h-3" /> {isTr ? "KİLİT AÇIK" : "GUARD ON"}
                      </span>
                    ) : (
                      <span className="flex items-center gap-1 text-[10px] font-mono text-long">
                        <ShieldCheck className="w-3 h-3" /> {isTr ? "TEMİZ" : "CLEAR"}
                      </span>
                    )}
                  </div>
                  <div className="flex justify-between text-[11px] font-mono text-muted tabular-nums">
                    <span>{isTr ? `${ev.minutes_until}dk kaldı` : `In ${ev.minutes_until}m`}</span>
                    <span>
                      {isTr
                        ? `Beklenti: ${ev.forecast} | Önceki: ${ev.previous}`
                        : `Fcst: ${ev.forecast} | Prev: ${ev.previous}`}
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
