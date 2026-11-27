"use client";

import { useEffect, useMemo, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { motion } from "framer-motion";
import { Crown, Play, Send, ShieldAlert, Volume2, VolumeX } from "lucide-react";
import { LeverageBadge, LeverageSelector } from "@/components/LeverageBadge";
import { formatDirection } from "@/lib/i18n";
import type { SignalRecord, SignalStyle, TradingStyle } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

const METHOD_TABS: { id: TradingStyle; labelTr: string; labelEn: string; tfHint: string }[] = [
  { id: "ALL", labelTr: "Tümü", labelEn: "All", tfHint: "Tümü" },
  { id: "SCALP", labelTr: "Scalp", labelEn: "Scalp", tfHint: "5D" },
  { id: "INTRADAY", labelTr: "Gün İçi", labelEn: "Intraday", tfHint: "15D" },
  { id: "SWING", labelTr: "Swing", labelEn: "Swing", tfHint: "4S" },
];

const STYLE_LABELS_TR: Record<SignalStyle, string> = {
  SCALP: "Scalp 5D",
  INTRADAY: "Gün İçi 15D",
  SWING: "Swing 4S",
};

const STYLE_LABELS_EN: Record<SignalStyle, string> = {
  SCALP: "Scalp 5m",
  INTRADAY: "Intraday 15m",
  SWING: "Swing 4H",
};

function sortSignalsStrictDesc(list: SignalRecord[]): SignalRecord[] {
  return [...list].sort((a, b) => {
    if (b.confidence !== a.confidence) return b.confidence - a.confidence;
    if (b.rr_ratio !== a.rr_ratio) return b.rr_ratio - a.rr_ratio;
    return Date.parse(b.created_at) - Date.parse(a.created_at);
  });
}

export function ConfluencePanel({ className = "w-80" }: { className?: string }) {
  const {
    analysis,
    signals,
    styleSignals,
    styleCounts,
    activeSignalStyle,
    lastSignalHeartbeatMs,
    chimeEnabled,
    flashingSignals,
    execution,
    selectedLeverage,
    locale,
    setActiveSignalStyle,
    setSelectedLeverage,
    toggleChime,
    selectSignalCard,
    executeSignalOrder,
    dispatchSignalWhatsApp,
  } = useTerminalStore(
    useShallow((s) => ({
      analysis: s.analysis,
      signals: s.signals,
      styleSignals: s.styleSignals,
      styleCounts: s.styleCounts,
      activeSignalStyle: s.activeSignalStyle,
      lastSignalHeartbeatMs: s.lastSignalHeartbeatMs,
      chimeEnabled: s.chimeEnabled,
      flashingSignals: s.flashingSignals,
      execution: s.execution,
      selectedLeverage: s.selectedLeverage,
      locale: s.locale,
      setActiveSignalStyle: s.setActiveSignalStyle,
      setSelectedLeverage: s.setSelectedLeverage,
      toggleChime: s.toggleChime,
      selectSignalCard: s.selectSignalCard,
      executeSignalOrder: s.executeSignalOrder,
      dispatchSignalWhatsApp: s.dispatchSignalWhatsApp,
    }))
  );

  const [mounted, setMounted] = useState(false);
  const [nowMs, setNowMs] = useState<number>(0);
  useEffect(() => {
    setMounted(true);
    setNowMs(Date.now());
    const t = setInterval(() => setNowMs(Date.now()), 500);
    return () => clearInterval(t);
  }, []);

  const isTr = locale === "tr";
  const sig = analysis?.signal;
  const pillars = sig?.pillars;
  const sigStyle: SignalStyle = sig?.style ?? "INTRADAY";
  const styleLabels = isTr ? STYLE_LABELS_TR : STYLE_LABELS_EN;
  const ageSec = mounted && nowMs > 0 && lastSignalHeartbeatMs > 0 ? Math.max(0.1, (nowMs - lastSignalHeartbeatMs) / 1000) : 0.1;

  const pillarRows = pillars
    ? [
        { label: isTr ? "Teknik Yapı (%40)" : "Technical Structure (40%)", score: pillars.technical_score, note: "" },
        { label: isTr ? "Hacim / Momentum (%25)" : "Volume / Momentum (25%)", score: pillars.momentum_score, note: "" },
        {
          label: isTr ? "AI Haber Duygusu (%20)" : "AI News Sentiment (20%)",
          score: pillars.ai_sentiment_score,
          note: sig?.ai_news_has_data === false ? (isTr ? "Nötr · Veri Yok" : "Neutral · No Data") : "",
        },
        { label: isTr ? "Risk & Spread Onayı (%15)" : "Risk & Spread Gate (15%)", score: pillars.rr_spread_score, note: "" },
      ]
    : [];

  const rankedFeed = useMemo(() => {
    const base = styleSignals.length > 0 ? styleSignals : signals;
    return sortSignalsStrictDesc(base);
  }, [styleSignals, signals]);

  return (
    <aside className={`bg-panel border-l border-hairline flex flex-col shrink-0 min-h-0 ${className}`}>
      {/* 4-Pillar Confluence Section */}
      <div className="p-3 border-b border-hairline space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className="text-xs font-semibold text-ink">
                {isTr ? "4 Ayaklı Sinyal Onayı" : "4-Pillar Confluence"}
              </span>
              {sig && (
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-elevated border border-hairline text-gold">
                  {styleLabels[sigStyle]}
                </span>
              )}
            </div>
            <div className="text-[11px] text-muted break-words leading-snug">
              {sig?.htf_bias ?? (isTr ? "Değerlendiriliyor..." : "Evaluating...")}
            </div>
          </div>
          {sig && (
            <div className="flex items-center gap-1.5 shrink-0">
              <span
                className={`px-2 py-0.5 rounded text-[11px] font-mono font-bold ${
                  sig.direction === "BUY"
                    ? "bg-long/15 text-long border border-long/40"
                    : sig.direction === "SELL"
                      ? "bg-short/15 text-short border border-short/40"
                      : "bg-elevated text-muted border border-hairline"
                }`}
              >
                {formatDirection(sig.direction, locale)}
              </span>
              <span
                className={`px-2 py-0.5 rounded text-xs font-mono font-bold tabular-nums border ${
                  sig.status === "QUALIFIED"
                    ? "bg-gold/15 text-gold border-gold/40"
                    : sig.status === "BLOCKED"
                      ? "bg-short/15 text-short border-short/40"
                      : "bg-elevated text-muted border-hairline"
                }`}
              >
                %{sig.confidence}
              </span>
            </div>
          )}
        </div>

        {/* Pillar Progress Bars */}
        <div className="space-y-2">
          {pillarRows.map((p) => (
            <div key={p.label} className="space-y-1">
              <div className="flex justify-between gap-2 text-[11px]">
                <span className="text-muted">
                  {p.label}
                  {p.note && <span className="ml-1 text-[10px] font-mono text-muted/80">({p.note})</span>}
                </span>
                <span className="font-mono tabular-nums text-ink">{p.score.toFixed(0)}</span>
              </div>
              <div className="h-1.5 w-full rounded bg-canvas overflow-hidden">
                <div
                  className={`h-full rounded transition-all ${
                    p.score >= 75 ? "bg-long" : p.score >= 55 ? "bg-gold" : "bg-short"
                  }`}
                  style={{ width: `${Math.min(100, Math.max(0, p.score))}%` }}
                />
              </div>
            </div>
          ))}
        </div>

        {sig && (
          <>
            {sig.block_reason && (
              <div className="p-2 rounded bg-short/10 border border-short/30 text-[11px] text-short flex items-start gap-1.5">
                <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                <span>{sig.block_reason}</span>
              </div>
            )}

            <div className="p-2 rounded bg-elevated border border-hairline text-[11px] space-y-1 font-mono tabular-nums">
              <div className="flex justify-between">
                <span className="text-muted font-sans">{isTr ? "Giriş Bölgesi" : "Entry Zone"}</span>
                <span className="text-ink">
                  {sig.entry_low} – {sig.entry_high}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted font-sans">{isTr ? "Zarar Kes (SL)" : "Stop Loss"}</span>
                <span className="text-short">
                  {sig.stop_loss} (-%{sig.sl_pct})
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted font-sans">{isTr ? "Hedefler (TP)" : "Targets"}</span>
                <span className="text-long">
                  {sig.tp1} / {sig.tp2} / {sig.tp3}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted font-sans">{isTr ? "Risk / Ödül" : "Risk / Reward"}</span>
                <span className="text-gold">1 : {sig.rr_ratio}</span>
              </div>
              <div className="flex justify-between items-center gap-2">
                <span className="text-muted font-sans">{isTr ? "Kaldıraç & ROE" : "Leverage & ROE"}</span>
                {sig.direction === "NEUTRAL" || sig.status === "BLOCKED" ? (
                  <span className="text-muted text-[11px] font-sans">
                    — ({isTr ? "İşlem Onaysız" : "Not Approved"})
                  </span>
                ) : (
                  <div className="flex items-center gap-1.5">
                    <LeverageBadge
                      leverage={sig.recommended_leverage}
                      brokerRatio={sig.broker_leverage_ratio}
                      prefix={isTr ? "Önerilen:" : "Rec:"}
                      locale={locale}
                    />
                    <span className="text-long font-semibold">
                      +{(sig.projected_roe_pct ?? 0).toFixed(1)}%
                      {(sig.projected_roe_tp2_pct ?? 0) > (sig.projected_roe_pct ?? 0)
                        ? `–${(sig.projected_roe_tp2_pct ?? 0).toFixed(0)}%`
                        : ""}
                    </span>
                  </div>
                )}
              </div>
              <div className="flex justify-between">
                <span className="text-muted font-sans">{isTr ? "Likidasyon (Güvenli)" : "Liquidation (Safe)"}</span>
                {sig.direction === "NEUTRAL" || sig.status === "BLOCKED" || !sig.liquidation_price ? (
                  <span className="text-muted font-sans">— ({isTr ? "İşlem Onaysız" : "Not Approved"})</span>
                ) : (
                  <span className="text-ink/80">{sig.liquidation_price}</span>
                )}
              </div>
            </div>

            <div className="text-[11px] text-muted leading-relaxed">
              <span className="text-ink font-medium">{sig.pattern_name}.</span> {sig.ai_news_check}
            </div>

            <div data-ai-target="leverage-selector">
              <LeverageSelector
                value={selectedLeverage}
                onChange={setSelectedLeverage}
                maxLeverage={execution?.guardrails.max_leverage ?? 5}
                locale={locale}
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                data-ai-target="pro-confluence-execute"
                onClick={() => void executeSignalOrder(sig)}
                disabled={!sig.can_execute || sig.direction === "NEUTRAL" || sig.status === "BLOCKED"}
                className="h-8 rounded bg-long/20 hover:bg-long/30 border border-long/40 text-long text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                <Play className="w-3.5 h-3.5" />
                <span>{isTr ? "İşleme Gir" : "Execute"}</span>
              </button>
              <button
                onClick={() => void dispatchSignalWhatsApp(sig.id)}
                className="h-8 rounded bg-elevated hover:bg-hairline border border-hairline text-ink text-xs font-medium flex items-center justify-center gap-1.5 transition-colors"
              >
                <Send className="w-3.5 h-3.5 text-gold" />
                <span>{isTr ? "WhatsApp Gönder" : "Send WhatsApp"}</span>
              </button>
            </div>
          </>
        )}
      </div>

      {/* Live Autonomous Signal Stream Header + Method Tabs */}
      <div className="px-3 pt-2 pb-1.5 border-b border-hairline space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold text-ink truncate">
            {isTr ? "Otonom Sinyal Akışı" : "Autonomous Signal Stream"}
          </span>

          <div className="flex items-center gap-1.5 shrink-0">
            <span
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-long/10 border border-long/30 text-[10px] font-mono text-long tabular-nums"
              title={isTr ? "Sıfır-tık gerçek zamanlı akış kalp atışı" : "Zero-click live stream heartbeat"}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-long animate-pulse motion-reduce:animate-none" />
              <span>{ageSec.toFixed(1)}sn</span>
            </span>

            <button
              onClick={toggleChime}
              className={`p-1 rounded border transition-colors ${
                chimeEnabled
                  ? "bg-elevated border-gold/40 text-gold"
                  : "bg-canvas border-hairline text-muted hover:text-ink"
              }`}
              title={
                chimeEnabled
                  ? isTr ? "Sesli Uyarı: Açık" : "Audio Chime: On"
                  : isTr ? "Sesli Uyarı: Kapalı" : "Audio Chime: Muted"
              }
              aria-label="Sesli uyarıyı aç/kapat"
            >
              {chimeEnabled ? <Volume2 className="w-3 h-3" /> : <VolumeX className="w-3 h-3" />}
            </button>
          </div>
        </div>

        {/* Segmented Trading Method Tabs */}
        <div className="grid grid-cols-4 gap-1 bg-canvas p-0.5 rounded border border-hairline" role="tablist">
          {METHOD_TABS.map((tab) => {
            const active = activeSignalStyle === tab.id;
            const cnt = styleCounts[tab.id] ?? 0;
            return (
              <button
                key={tab.id}
                role="tab"
                aria-selected={active}
                onClick={() => setActiveSignalStyle(tab.id)}
                title={`${isTr ? tab.labelTr : tab.labelEn} (${tab.tfHint})`}
                className={`py-1 px-1 rounded text-[11px] font-medium transition-colors flex flex-col items-center leading-tight ${
                  active
                    ? "bg-elevated text-gold border border-gold/40 font-semibold"
                    : "text-muted hover:text-ink border border-transparent"
                }`}
              >
                <span>{isTr ? tab.labelTr : tab.labelEn}</span>
                <span className="text-[9px] font-mono opacity-75">{cnt}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Strictly Descending Ranked Signal Cards with Smooth Slide & 2s Flash */}
      <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
        {rankedFeed.length === 0 ? (
          <div className="p-4 text-center text-xs text-muted flex flex-col items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-long animate-pulse" />
            <span>
              {isTr
                ? "Canlı WebSocket akışı bağlanıyor..."
                : "Hydrating live signal stream..."}
            </span>
          </div>
        ) : (
          rankedFeed.slice(0, 24).map((item, idx) => {
            const isTop = idx === 0;
            const isBuy = item.direction === "BUY";
            const isSell = item.direction === "SELL";
            const itemStyle: SignalStyle = item.style ?? "INTRADAY";
            const key = `${item.symbol}:${itemStyle}`;
            const flashDir = flashingSignals[key];

            const flashCls = flashDir
              ? flashDir === "BUY"
                ? "ring-2 ring-long bg-long/15 border-long"
                : flashDir === "SELL"
                  ? "ring-2 ring-short bg-short/15 border-short"
                  : "ring-2 ring-gold bg-gold/15 border-gold"
              : isTop
                ? isBuy
                  ? "border-long/70 bg-long/5"
                  : isSell
                    ? "border-short/70 bg-short/5"
                    : "border-gold/60 bg-gold/5"
                : "border-hairline/70 bg-canvas/50 hover:bg-elevated/60";

            return (
              <motion.button
                key={key}
                layout
                transition={{ duration: 0.25, ease: "easeOut" }}
                onClick={() => void selectSignalCard(item)}
                className={`w-full px-2.5 py-2 rounded border text-left transition-colors space-y-1 ${flashCls}`}
              >
                {isTop && (
                  <div className="flex items-center justify-between gap-1 pb-0.5">
                    <span
                      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono font-bold ${
                        isBuy
                          ? "bg-long/20 text-long border border-long/40"
                          : isSell
                            ? "bg-short/20 text-short border border-short/40"
                            : "bg-gold/20 text-gold border border-gold/40"
                      }`}
                    >
                      <Crown className="w-2.5 h-2.5" />
                      <span>{isTr ? "#1 EN YÜKSEK" : "#1 TOP"}</span>
                    </span>
                    <span className="text-[10px] font-mono text-muted">
                      1:{item.rr_ratio} R:R · -%{item.sl_pct} SL
                    </span>
                  </div>
                )}

                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="font-mono text-xs font-semibold text-ink truncate">
                      {item.symbol}
                    </span>
                    <span
                      className={`text-[10px] font-mono px-1 rounded ${
                        isBuy
                          ? "bg-long/15 text-long"
                          : isSell
                            ? "bg-short/15 text-short"
                            : "bg-elevated text-muted"
                      }`}
                    >
                      {formatDirection(item.direction, locale)}
                    </span>
                    <span className="text-[9px] font-mono px-1 rounded bg-elevated border border-hairline text-muted">
                      {styleLabels[itemStyle]}
                    </span>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {flashDir && (
                      <span className="text-[9px] font-mono px-1 rounded bg-gold/20 text-gold font-bold">
                        {isTr ? "YENİ" : "NEW"}
                      </span>
                    )}
                    <span
                      className={`font-mono text-xs font-bold tabular-nums ${
                        item.status === "QUALIFIED"
                          ? "text-gold"
                          : item.status === "BLOCKED"
                            ? "text-short"
                            : "text-muted"
                      }`}
                    >
                      %{item.confidence}
                    </span>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2 text-[10px] text-muted">
                  <span className="truncate">{item.pattern_name}</span>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {item.ml_win_prob !== undefined && (
                      <span className="font-mono tabular-nums text-[9px] px-1 rounded bg-elevated text-gold">
                        ML %{Math.round(item.ml_win_prob)}
                      </span>
                    )}
                    {item.direction === "NEUTRAL" || item.status === "BLOCKED" ? (
                      <span className="font-mono text-muted">—</span>
                    ) : (
                      <>
                        <LeverageBadge
                          leverage={item.recommended_leverage}
                          locale={locale}
                        />
                        <span className="font-mono tabular-nums text-long">
                          +{(item.projected_roe_pct ?? 0).toFixed(0)}% ROE
                        </span>
                      </>
                    )}
                    {!isTop && (
                      <span className="font-mono tabular-nums text-ink/70">
                        1:{item.rr_ratio}
                      </span>
                    )}
                  </div>
                </div>
              </motion.button>
            );
          })
        )}
      </div>
    </aside>
  );
}
