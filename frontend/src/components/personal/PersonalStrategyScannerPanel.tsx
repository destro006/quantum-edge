"use client";

import { useState } from "react";
import {
  Activity,
  Brain,
  CheckCircle2,
  ExternalLink,
  Info,
  Sparkles,
  X,
} from "lucide-react";
import {
  chartDeepApi,
  type PersonalSynthesizedPairItem,
  type PersonalSynthesizeScanResponse,
} from "@/lib/chartDeepApi";
import { fmtFixed } from "@/lib/numFormat";
import { useEngineVersion } from "@/lib/version";

export function PersonalStrategyScannerPanel({
  timeframe,
  onSelectPairAndLevels,
  compactButton = false,
}: {
  timeframe: string;
  selectedSymbol: string;
  onSelectPairAndLevels: (
    symbol: string,
    levels?: { entry: number; sl: number; tp1: number; tp2: number }
  ) => void;
  compactButton?: boolean;
}) {
  const { version: engineVersion } = useEngineVersion();
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [scanData, setScanData] = useState<PersonalSynthesizeScanResponse | null>(null);
  const [hoveredItem, setHoveredItem] = useState<PersonalSynthesizedPairItem | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const runSynthesizeScan = async () => {
    setOpen(true);
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await chartDeepApi.synthesizePersonalScan(timeframe || "15m");
      const rankedItems = [...res.items].sort(
        (a, b) => b.score_pct - a.score_pct || a.symbol.localeCompare(b.symbol)
      );
      setScanData({ ...res, items: rankedItems });
      setHoveredItem(rankedItems[0] ?? null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Strateji sentezi tamamlanamadı");
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <button
        type="button"
        data-testid="personal-synthesize-scan-btn"
        onClick={() => void runSynthesizeScan()}
        title="Seçili indikatörlerinizden en uyumlu fonksiyonel strateji kombinasyonlarını kurup 17 pariteyi tarar"
        className={
          compactButton
            ? "h-8 px-2.5 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/60 text-[11px] font-bold text-emerald-300 inline-flex items-center gap-1.5 whitespace-nowrap shadow-[0_0_12px_rgba(16,185,129,0.18)] transition-all"
            : "w-full py-2 px-2.5 rounded-xl bg-gradient-to-r from-emerald-500/20 via-[#38BDF8]/15 to-emerald-500/20 hover:from-emerald-500/30 hover:to-[#38BDF8]/25 border border-emerald-400/60 text-[11px] font-bold text-emerald-200 flex items-center justify-center gap-1.5 shadow-[0_0_14px_rgba(16,185,129,0.15)] transition-all"
        }
      >
        <Brain className="w-3.5 h-3.5 text-emerald-300 shrink-0" />
        <span className="truncate">
          {compactButton
            ? "🧠 Akıllı Kombinasyon Tara"
            : "🧠 Seçili İndikatörlerle En İyi Stratejileri Kur & Tara"}
        </span>
      </button>

      {open && (
        <div
          onClick={() => setOpen(false)}
          className="fixed inset-0 z-[65] bg-black/70 backdrop-blur-[2px] flex items-center justify-center p-2.5 sm:p-4 pt-[calc(8px+var(--qe-safe-top))] pb-[calc(8px+var(--qe-safe-bottom))]"
        >
          <div
            data-testid="personal-synthesizer-modal"
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-5xl max-h-[88dvh] rounded-2xl bg-[#0B0F17] border border-[#263449] shadow-2xl flex flex-col overflow-hidden text-xs"
          >
            {/* Header */}
            <div className="px-4 py-3 bg-[#090D14] border-b border-[#1E2636] flex items-center justify-between gap-3 shrink-0">
              <div className="min-w-0">
                <div className="text-sm font-bold text-emerald-300 inline-flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-gold shrink-0" />
                  <span>🧠 Quant {engineVersion} Akıllı İndikatör Sentezleyici &amp; 17-Parite Strateji Tarayıcısı</span>
                </div>
                <p className="text-[11px] text-muted mt-0.5">
                  Seçtiğiniz indikatörler Quant {engineVersion} (Kapalı Mum + PDH/PDL Bölge Kilidi + CVD + Killzone) ile çelişmeyecek şekilde
                  eşleştirildi; paritelerin üzerine gelerek hangi kombinasyonun neden seçildiğini inceleyin.
                </p>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void runSynthesizeScan()}
                  className="h-8 px-3 rounded-lg bg-[#111824] hover:bg-[#172234] border border-[#38BDF8]/50 text-[#38BDF8] font-semibold inline-flex items-center gap-1.5"
                >
                  <Activity className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
                  <span>Yeniden Tara</span>
                </button>
                <button
                  type="button"
                  onClick={() => setOpen(false)}
                  className="h-8 w-8 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink inline-flex items-center justify-center"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            {loading ? (
              <div className="p-10 flex flex-col items-center justify-center gap-2.5 text-muted">
                <Activity className="w-6 h-6 animate-spin text-emerald-400" />
                <span>17 parite üzerinde 30 günlük nedensel (Zero-Lookahead) kombinasyon uyumu hesaplanıyor...</span>
              </div>
            ) : errorMsg ? (
              <div className="p-8 text-center text-short">{errorMsg}</div>
            ) : (
              scanData && (
                <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 overflow-hidden">
                  {/* LEFT: Ranked 17-Pair List */}
                  <div className="lg:col-span-7 overflow-y-auto divide-y divide-[#151D2B] border-b lg:border-b-0 lg:border-r border-[#1E2636]">
                    {scanData.items.map((item) => {
                      const isFocused = hoveredItem?.symbol === item.symbol;
                      const badgeCls =
                        item.signal_action === "BUY"
                          ? "bg-long/20 border-long/60 text-long"
                          : item.signal_action === "SELL"
                          ? "bg-short/20 border-short/60 text-short"
                          : "bg-amber-500/15 border-amber-400/45 text-amber-200";
                      return (
                        <div
                          key={item.symbol}
                          data-testid={`synth-pair-row-${item.symbol}`}
                          tabIndex={0}
                          onMouseEnter={() => setHoveredItem(item)}
                          onFocus={() => setHoveredItem(item)}
                          onClick={() => setHoveredItem(item)}
                          className={`px-3.5 py-2.5 flex items-center justify-between gap-2 cursor-pointer transition-colors ${
                            isFocused ? "bg-[#131D2E]" : "hover:bg-[#0E1522]"
                          }`}
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-2">
                              <span className="font-mono font-bold text-ink text-xs">{item.symbol}</span>
                              <span
                                className={`px-1.5 py-0.5 rounded border font-mono text-[10px] font-bold ${badgeCls}`}
                              >
                                {item.signal_action}
                              </span>
                              <span
                                className={`text-[10px] px-1.5 py-0.5 rounded-full font-mono ${
                                  item.market_open
                                    ? "bg-long/10 text-long border border-long/35"
                                    : "bg-indigo-500/15 text-indigo-200 border border-indigo-400/40"
                                }`}
                              >
                                {item.status_badge_tr}
                              </span>
                            </div>
                            <div className="text-[10.5px] text-muted truncate mt-0.5">
                              🧩 {item.combo_label_tr}
                            </div>
                          </div>

                          <div className="flex items-center gap-2.5 shrink-0 font-mono tabular-nums">
                            <div className="text-right">
                              <div className="text-ink font-bold">{fmtFixed(item.price, item.decimals)}</div>
                              <div className="text-[10px] text-emerald-300">
                                Skor %{fmtFixed(item.score_pct, 0, "0")} · 30G %{fmtFixed(item.win_rate_30d, 1, "0.0")}
                              </div>
                            </div>

                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setHoveredItem(item);
                              }}
                              title="Kombinasyon kanıtlarını gör"
                              className="lg:hidden h-7 w-7 rounded-lg bg-[#151F30] border border-[#2A3B55] text-[#38BDF8] inline-flex items-center justify-center"
                            >
                              <Info className="w-3.5 h-3.5" />
                            </button>

                            <button
                              type="button"
                              data-testid={`synth-jump-btn-${item.symbol}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                onSelectPairAndLevels(item.symbol, item.ai_levels);
                                setOpen(false);
                              }}
                              className="h-7 px-2.5 rounded-lg bg-[#38BDF8]/20 hover:bg-[#38BDF8]/30 border border-[#38BDF8]/60 text-[#38BDF8] font-sans text-[11px] font-semibold inline-flex items-center gap-1"
                            >
                              <span>Grafiğe Git</span>
                              <ExternalLink className="w-3 h-3" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {/* RIGHT: Rich Hover / Focus Dark-Glass Explanation Card (`Strateji & Kombinasyon Açıklama Kutucuğu`) */}
                  <div
                    data-testid="synth-hover-explanation-card"
                    className="lg:col-span-5 p-4 bg-[#080C13] overflow-y-auto space-y-3.5"
                  >
                    {hoveredItem ? (
                      <>
                        <div className="p-3 rounded-xl bg-[#0F1623] border border-emerald-400/40 space-y-1.5">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono text-sm font-bold text-ink">
                              {hoveredItem.symbol} — {hoveredItem.display_name}
                            </span>
                            <span className="font-mono text-xs font-bold text-gold">
                              Skor %{fmtFixed(hoveredItem.score_pct, 1, "0.0")}
                            </span>
                          </div>
                          <div className="text-[11px] text-emerald-300 font-semibold">
                            🧩 Aktif Kombinasyon: {hoveredItem.combo_label_tr}
                          </div>
                        </div>

                        <div className="space-y-1.5">
                          <div className="text-[11px] font-bold text-[#38BDF8]">
                            🔬 İndikatör Kanıtları (Canlı Sayısal Değerler):
                          </div>
                          <div className="space-y-1.5">
                            {hoveredItem.indicator_proofs.map((pr, idx) => (
                              <div
                                key={idx}
                                className="p-2 rounded-lg bg-[#0D131E] border border-[#1E293B] text-[11px] text-ink leading-snug"
                              >
                                {pr.text_tr}
                              </div>
                            ))}
                          </div>
                        </div>

                        <div className="p-3 rounded-xl bg-[#0D131E] border border-[#243248] space-y-2 font-mono text-[11px]">
                          <div className="font-sans font-bold text-gold">
                            📈 Bu Paritedeki 30 Günlük Geçmiş Performansı:
                          </div>
                          <div className="grid grid-cols-3 gap-2">
                            <div className="p-2 rounded bg-[#080B0F] border border-[#1A2434]">
                              <span className="text-[9.5px] text-muted block font-sans">30G İsabet</span>
                              <strong className="text-emerald-300">%{fmtFixed(hoveredItem.win_rate_30d, 1, "0.0")}</strong>
                            </div>
                            <div className="p-2 rounded bg-[#080B0F] border border-[#1A2434]">
                              <span className="text-[9.5px] text-muted block font-sans">Profit Factor</span>
                              <strong className="text-gold">{fmtFixed(hoveredItem.profit_factor_30d, 2, "0.00")}</strong>
                            </div>
                            <div className="p-2 rounded bg-[#080B0F] border border-[#1A2434]">
                              <span className="text-[9.5px] text-muted block font-sans">Hedef R:R</span>
                              <strong className="text-[#38BDF8]">1 : {fmtFixed(hoveredItem.rr_ratio, 2, "0.00")}</strong>
                            </div>
                          </div>

                          <div className="pt-1 text-[10.5px] text-muted flex flex-wrap items-center justify-between gap-1">
                            <span>
                              AI Giriş: <strong className="text-ink">{hoveredItem.ai_levels.entry}</strong>
                            </span>
                            <span>
                              SL: <strong className="text-short">{hoveredItem.ai_levels.sl}</strong>
                            </span>
                            <span>
                              TP1: <strong className="text-long">{hoveredItem.ai_levels.tp1}</strong>
                            </span>
                            <span>
                              TP2: <strong className="text-emerald-300">{hoveredItem.ai_levels.tp2}</strong>
                            </span>
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() => {
                            onSelectPairAndLevels(hoveredItem.symbol, hoveredItem.ai_levels);
                            setOpen(false);
                          }}
                          className="w-full h-9 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/65 text-emerald-200 font-bold inline-flex items-center justify-center gap-1.5"
                        >
                          <CheckCircle2 className="w-4 h-4" />
                          <span>
                            {hoveredItem.symbol} Grafiğine Geç &amp; AI TP/SL Seviyelerini Yükle
                          </span>
                        </button>
                      </>
                    ) : (
                      <div className="p-6 text-center text-muted">
                        Sol listeden bir paritenin üzerine gelin veya dokunun.
                      </div>
                    )}
                  </div>
                </div>
              )
            )}
          </div>
        </div>
      )}
    </>
  );
}
