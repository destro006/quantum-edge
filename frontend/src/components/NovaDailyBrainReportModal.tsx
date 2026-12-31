"use client";

import { useCallback, useEffect, useState } from "react";
import { useIsAdmin } from "@/components/auth/AuthProvider";
import {
  novaApi,
  type NovaBrainInterventionRow,
  type NovaDailyBrainReportResponse,
  type NovaMatrixTimeframeSummary,
} from "@/lib/novaApi";

const TF_ORDER: Array<{ id: string; labelTr: string }> = [
  { id: "1m", labelTr: "1dk" },
  { id: "5m", labelTr: "5dk" },
  { id: "10m", labelTr: "10dk" },
  { id: "15m", labelTr: "15dk" },
  { id: "30m", labelTr: "30dk" },
  { id: "1h", labelTr: "1sa" },
  { id: "4h", labelTr: "4sa" },
];

const OUTCOME_TIER_BADGE: Record<string, { labelTr: string; cls: string }> = {
  GRADUATED_60_PLUS: {
    labelTr: "🏆 %60+ Mezun",
    cls: "border-emerald-400/60 bg-emerald-500/15 text-emerald-200",
  },
  STEPPING_STONE_UPGRADE: {
    labelTr: "📈 Ara Sıçrama (%55+)",
    cls: "border-sky-400/60 bg-sky-500/15 text-sky-200",
  },
  DEFENSIVE_SELECTIVE_SHIELD: {
    labelTr: "🛡️ Seçici Kalkan",
    cls: "border-amber-400/60 bg-amber-500/15 text-amber-200",
  },
  KEEP_CURRENT: {
    labelTr: "⏳ İzleniyor",
    cls: "border-hairline bg-elevated text-muted",
  },
};

function safeNum(v: unknown, fallback = 0): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function fmtFixed(v: unknown, dec = 1, fallback = "0.0"): string {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(dec) : fallback;
}

function fmtUsd(v: unknown): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "$0.00";
  const sign = n > 0 ? "+" : n < 0 ? "-" : "";
  return `${sign}$${Math.abs(n).toFixed(2)}`;
}

function buildCopyableReportTr(rep: NovaDailyBrainReportResponse): string {
  const st = rep.trainer_live_status;
  const mx = rep.matrix_560_summary;
  const sm = rep.simulation_daily_digest;
  const lines: string[] = [
    "══════════════════════════════════════════════════",
    "QUANTUM EDGE — AI BEYİN GÜNLÜK ÖZ-EĞİTİM RAPORU",
    `Tarih (TSİ) : ${rep.report_date_tsi || "—"} | Nesil: #${safeNum(rep.brain_generation, 1)} | Sürüm: ${rep.release_sha || "live"}`,
    "──────────────────────────────────────────────────",
    "[1] YÖNETİCİ ÖZETİ",
    rep.executive_summary_tr || "Günlük öz-eğitim raporu hazır.",
    "──────────────────────────────────────────────────",
    "[2] CANLI ÖZ-EĞİTİM & 560 HÜCRE MATRİSİ",
    `• Öz-Eğitim Durumu   : ${st?.active ? "AKTİF (7/24)" : "HAZIR"} | Kuyruk: ${safeNum(st?.queue_depth)} Hücre${st?.current_cell ? ` | Şu An: ${st.current_cell}` : ""}`,
    `• Son 24s Eğitilen   : ${safeNum(st?.cells_trained_24h)} Hücre | Terfi: ${safeNum(st?.promotions_24h)} (%60+ Mezun: ${safeNum(st?.graduated_60_plus_24h)} · Ara Sıçrama: ${safeNum(st?.stepping_stones_24h)} · Kalkan: ${safeNum(st?.shields_activated_24h)})`,
    `• 560 Hücre Özeti    : Ölçülen ${safeNum(mx?.confident_cells)} / 560 | %60+ Başarılı: ${safeNum(mx?.ge_60_count)} (%70+ Üstün: ${safeNum(mx?.ge_70_count)}) | Ortalama İsabet: %${fmtFixed(mx?.avg_win_rate_pct, 1)}`,
    `• 24s Simülasyon     : Özsermaye $${fmtFixed(sm?.equity_usd, 2)} | 24s Net: ${fmtUsd(sm?.net_pnl_24h_usd)} (${safeNum(sm?.closed_24h)} kapanan · %${fmtFixed(sm?.win_rate_24h_pct, 1)} isabet · ${safeNum(sm?.open_positions_count)} açık)`,
  ];
  const ivs = Array.isArray(rep.today_interventions) ? rep.today_interventions.slice(0, 10) : [];
  if (ivs.length > 0) {
    lines.push("──────────────────────────────────────────────────");
    lines.push("[3] BUGÜNKÜ YANLIŞ SİNYAL DERSLERİ & ALGORİTMA TERFİLERİ");
    for (const iv of ivs) {
      lines.push(
        `• [${iv.time_tsi || "--:--"}] ${iv.symbol} (${iv.timeframe}) · %${fmtFixed(iv.before_wr_pct, 1)} → %${fmtFixed(iv.after_wr_pct, 1)} (PF ${fmtFixed(iv.after_pf, 2)}) · ${iv.action_taken_tr}`,
      );
    }
  }
  lines.push("══════════════════════════════════════════════════");
  return lines.join("\n");
}

export function NovaDailyBrainReportModal({
  open,
  onClose,
  initialReport,
}: {
  open: boolean;
  onClose: () => void;
  initialReport?: NovaDailyBrainReportResponse | null;
}) {
  const isAdmin = useIsAdmin();
  const [report, setReport] = useState<NovaDailyBrainReportResponse | null>(initialReport ?? null);
  const [loading, setLoading] = useState(false);
  const [retrainBusy, setRetrainBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const [noticeTr, setNoticeTr] = useState<string | null>(null);

  const refresh = useCallback(async (force = false) => {
    setLoading(true);
    try {
      const data = await novaApi.getDailyBrainReport({ days: 7, force });
      setReport(data);
    } catch {
      /* keep last good snapshot if transient fetch error occurs */
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    void refresh(true);
    const id = window.setInterval(() => void refresh(true), 25_000);
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, refresh, onClose]);

  if (!open) return null;

  const st = report?.trainer_live_status;
  const mx = report?.matrix_560_summary;
  const byTf = (mx?.by_timeframe ?? (mx as unknown as Record<string, NovaMatrixTimeframeSummary>)) || {};
  const interventions: NovaBrainInterventionRow[] = Array.isArray(report?.today_interventions)
    ? report!.today_interventions
    : [];
  const historyDays = Array.isArray(report?.history_days) ? report!.history_days : [];
  const sim = report?.simulation_daily_digest;

  const handleCopy = async () => {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(buildCopyableReportTr(report));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2200);
    } catch {
      setCopied(false);
    }
  };

  const handleAdminRetrain = async () => {
    if (!isAdmin || retrainBusy) return;
    setRetrainBusy(true);
    setNoticeTr(null);
    try {
      const res = await novaApi.triggerBrainRetrain();
      setNoticeTr(res.message_tr || `${safeNum(res.enqueued)} hücre öz-eğitim kuyruğuna alındı.`);
      await refresh(true);
    } catch {
      setNoticeTr("Öz-eğitim tetiklenemedi; bağlantı kontrol ediliyor.");
    } finally {
      setRetrainBusy(false);
    }
  };

  return (
    <div
      data-testid="nova-daily-brain-report-modal"
      role="dialog"
      aria-modal="true"
      aria-label="AI Beyin Günlük Öz-Eğitim Raporu"
      className="fixed inset-0 z-[320] flex items-start sm:items-center justify-center bg-black/75 backdrop-blur-sm p-2 sm:p-4 overflow-y-auto"
      onClick={(ev) => {
        if (ev.target === ev.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-5xl rounded-2xl border border-emerald-400/45 bg-panel shadow-2xl text-xs text-ink my-auto max-h-[92vh] flex flex-col overflow-hidden">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-elevated/60 px-3.5 py-2.5 shrink-0">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-extrabold text-emerald-300">
                🧠 Quantum AI Beyin · Günlük Öz-Eğitim &amp; Doğruluk Raporu
              </span>
              <span className="rounded-md border border-emerald-400/45 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-200">
                Nesil #{safeNum(report?.brain_generation, 1)} · {report?.report_date_tsi ?? "TSİ"}
              </span>
              {st?.active && (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/50 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold text-emerald-200">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                  <span>7/24 Aktif Öz-Eğitim</span>
                </span>
              )}
            </div>
            <div className="text-[10.5px] text-muted mt-0.5">
              80 Parite × 7 Zaman Dilimi (560 Bağımsız Hücre) · Sıfır İleriye Bakışlı (%70 Eğitim / %30 Kör Test) Rahatsızlık Refleksi
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {isAdmin && (
              <button
                type="button"
                data-testid="nova-brain-admin-retrain-btn"
                disabled={retrainBusy}
                onClick={() => void handleAdminRetrain()}
                className="rounded-lg border border-amber-400/60 bg-amber-500/15 hover:bg-amber-500/25 px-2.5 py-1 text-[10.5px] font-bold text-amber-200 disabled:opacity-50"
              >
                {retrainBusy ? "Kuyruğa Alınıyor..." : "⚡ 560 Hücreyi Tara & Eğit"}
              </button>
            )}
            <button
              type="button"
              data-testid="nova-brain-copy-report-btn"
              disabled={!report}
              onClick={() => void handleCopy()}
              className="rounded-lg border border-emerald-400/55 bg-emerald-500/15 hover:bg-emerald-500/25 px-2.5 py-1 text-[10.5px] font-bold text-emerald-200 disabled:opacity-50"
            >
              {copied ? "✓ Kopyalandı" : "📋 Raporu Kopyala"}
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => void refresh(true)}
              className="rounded-lg border border-hairline bg-canvas hover:bg-elevated px-2.5 py-1 text-[10.5px] font-semibold text-ink"
            >
              {loading ? "Yenileniyor..." : "↻ Yenile"}
            </button>
            <button
              type="button"
              data-testid="nova-brain-close-btn"
              onClick={onClose}
              className="rounded-lg border border-hairline bg-canvas hover:bg-short/20 hover:text-short px-2.5 py-1 text-[11px] font-extrabold text-muted"
            >
              ✕
            </button>
          </div>
        </div>

        {/* Scrollable Body */}
        <div className="p-3.5 space-y-3.5 overflow-y-auto">
          {noticeTr && (
            <div className="rounded-xl border border-amber-400/45 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200 font-semibold">
              {noticeTr}
            </div>
          )}

          {/* 1. Executive Summary */}
          <div
            data-testid="nova-brain-executive-summary"
            className="rounded-xl border border-emerald-400/35 bg-emerald-950/20 p-3 space-y-1.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-extrabold text-emerald-300 text-[12px]">📌 Günlük Yönetici Özeti</span>
              {report?.generated_at_tsi && (
                <span className="font-mono text-[10px] text-muted">Son Güncelleme: {report.generated_at_tsi}</span>
              )}
            </div>
            <p className="text-[11.5px] text-ink/95 leading-relaxed">
              {report?.executive_summary_tr ?? "AI Beyin günlük öz-eğitim verileri yükleniyor..."}
            </p>
          </div>

          {/* 2. Live Self-Training Status KPI Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
            <div className="rounded-xl border border-hairline bg-elevated/45 px-2.5 py-2">
              <div className="text-[10px] text-muted">Kuyruktaki Hücre</div>
              <div className="mt-0.5 text-sm font-extrabold font-mono text-ink">
                {safeNum(st?.queue_depth)}
              </div>
              <div className="text-[9.5px] text-emerald-300 truncate">
                {st?.current_cell ? `Eğitilen: ${st.current_cell}` : "Nöbette / Hazır"}
              </div>
            </div>

            <div className="rounded-xl border border-hairline bg-elevated/45 px-2.5 py-2">
              <div className="text-[10px] text-muted">Son 24s Eğitilen</div>
              <div className="mt-0.5 text-sm font-extrabold font-mono text-ink">
                {safeNum(st?.cells_trained_24h)} hücre
              </div>
              <div className="text-[9.5px] text-muted">Derin kör doğrulama</div>
            </div>

            <div className="rounded-xl border border-emerald-400/35 bg-emerald-500/10 px-2.5 py-2">
              <div className="text-[10px] text-emerald-200/90">%60+ Mezun Olan (24s)</div>
              <div className="mt-0.5 text-sm font-extrabold font-mono text-emerald-200">
                +{safeNum(st?.graduated_60_plus_24h)}
              </div>
              <div className="text-[9.5px] text-emerald-300/80">Toplam %60+: {safeNum(mx?.ge_60_count)}</div>
            </div>

            <div className="rounded-xl border border-sky-400/35 bg-sky-500/10 px-2.5 py-2">
              <div className="text-[10px] text-sky-200/90">Ara Sıçrama (24s)</div>
              <div className="mt-0.5 text-sm font-extrabold font-mono text-sky-200">
                +{safeNum(st?.stepping_stones_24h)}
              </div>
              <div className="text-[9.5px] text-sky-300/80">%55–59 kayıp kesici</div>
            </div>

            <div className="rounded-xl border border-amber-400/35 bg-amber-500/10 px-2.5 py-2">
              <div className="text-[10px] text-amber-200/90">Seçici Kalkan</div>
              <div className="mt-0.5 text-sm font-extrabold font-mono text-amber-200">
                {safeNum(mx?.shielded_count)} aktif
              </div>
              <div className="text-[9.5px] text-amber-300/80">24s yeni: +{safeNum(st?.shields_activated_24h)}</div>
            </div>

            <div className="rounded-xl border border-gold/40 bg-gold/10 px-2.5 py-2">
              <div className="text-[10px] text-gold">24s Simülasyon K/Z</div>
              <div
                className={`mt-0.5 text-sm font-extrabold font-mono ${
                  safeNum(sim?.net_pnl_24h_usd) > 0
                    ? "text-long"
                    : safeNum(sim?.net_pnl_24h_usd) < 0
                      ? "text-short"
                      : "text-ink"
                }`}
              >
                {fmtUsd(sim?.net_pnl_24h_usd)}
              </div>
              <div className="text-[9.5px] text-muted">
                Kasa: ${fmtFixed(sim?.equity_usd, 2)} · %{fmtFixed(sim?.win_rate_24h_pct, 0)} WR
              </div>
            </div>
          </div>

          {/* 3. 7 Timeframe x 80 Pair (560 Cell) Matrix */}
          <div className="rounded-xl border border-hairline bg-canvas/75 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <span className="font-extrabold text-ink text-[12px]">
                📊 7 Zaman Dilimi × 80 Parite (560 Hücre) Başarı Matrisi
              </span>
              <span className="font-mono text-[10.5px] text-emerald-300">
                Genel Ortalama İsabet: %{fmtFixed(mx?.avg_win_rate_pct, 1)} · %70+ Hücre: {safeNum(mx?.ge_70_count)} · %60+ Hücre: {safeNum(mx?.ge_60_count)}
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[11px]">
                <thead>
                  <tr className="border-b border-hairline text-muted text-[10px]">
                    <th className="py-1.5 pr-2">Periyot</th>
                    <th className="py-1.5 px-2 text-right">Ölçülen</th>
                    <th className="py-1.5 px-2 text-right text-emerald-300">%70+ Üstün</th>
                    <th className="py-1.5 px-2 text-right text-emerald-200">%60+ Başarılı</th>
                    <th className="py-1.5 px-2 text-right text-sky-300">Ara Sıçrama</th>
                    <th className="py-1.5 px-2 text-right text-amber-300">Eğitiliyor (&lt;%60)</th>
                    <th className="py-1.5 px-2 text-right text-gold">Kalkan</th>
                    <th className="py-1.5 px-2 text-right">Ort. İsabet</th>
                    <th className="py-1.5 pl-2">Öne Çıkan Lider Hücreler</th>
                  </tr>
                </thead>
                <tbody>
                  {TF_ORDER.map((tf) => {
                    const row = byTf[tf.id];
                    const tops = Array.isArray(row?.top_performers) ? row.top_performers.slice(0, 3) : [];
                    return (
                      <tr key={tf.id} className="border-b border-hairline/50 hover:bg-elevated/35">
                        <td className="py-1.5 pr-2 font-extrabold text-ink">{tf.labelTr}</td>
                        <td className="py-1.5 px-2 text-right font-mono text-muted">
                          {safeNum(row?.confident_cells)}/{safeNum(row?.total_cells, 80)}
                        </td>
                        <td className="py-1.5 px-2 text-right font-mono font-bold text-emerald-300">
                          {safeNum(row?.ge_70_count)}
                        </td>
                        <td className="py-1.5 px-2 text-right font-mono font-bold text-emerald-200">
                          {safeNum(row?.ge_60_count)}
                        </td>
                        <td className="py-1.5 px-2 text-right font-mono text-sky-300">
                          {safeNum(row?.stepping_stone_55_60_count)}
                        </td>
                        <td className="py-1.5 px-2 text-right font-mono text-amber-300">
                          {safeNum(row?.under_60_count)}
                        </td>
                        <td className="py-1.5 px-2 text-right font-mono text-gold">
                          {safeNum(row?.shielded_count)}
                        </td>
                        <td className="py-1.5 px-2 text-right font-mono font-semibold text-ink">
                          %{fmtFixed(row?.avg_win_rate_pct, 1)}
                        </td>
                        <td className="py-1.5 pl-2">
                          <div className="flex flex-wrap gap-1">
                            {tops.length > 0 ? (
                              tops.map((tp) => (
                                <span
                                  key={`${tp.symbol}-${tp.timeframe}`}
                                  className="rounded border border-emerald-400/35 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9.5px] text-emerald-200 whitespace-nowrap"
                                >
                                  {tp.symbol} %{fmtFixed(tp.win_rate_pct, 0)} (PF {fmtFixed(tp.profit_factor, 2)})
                                </span>
                              ))
                            ) : (
                              <span className="text-[10px] text-muted">Veri toplanıyor</span>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* 4. Today's Wrong-Signal Lessons & Algorithm Promotions Table */}
          <div className="rounded-xl border border-hairline bg-canvas/75 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <span className="font-extrabold text-ink text-[12px]">
                🧬 Bugünkü Yanlış Sinyal Dersleri &amp; Algoritma Terfileri ({interventions.length})
              </span>
              <span className="text-[10px] text-muted">
                Her terfi %70 eğitim + sızıntısız %30 kör test doğrulamasından geçer
              </span>
            </div>

            {interventions.length === 0 ? (
              <div className="rounded-lg border border-hairline bg-elevated/30 px-3 py-4 text-center text-[11px] text-muted">
                Arka plan öz-eğitim işçisi düşük isabetli hücreleri tarıyor; tamamlanan her hücre eğitimi ve yanlış sinyal dersi anlık olarak bu tabloya düşer.
              </div>
            ) : (
              <div className="overflow-x-auto max-h-72 overflow-y-auto">
                <table className="w-full text-left border-collapse text-[10.5px]">
                  <thead className="sticky top-0 bg-panel">
                    <tr className="border-b border-hairline text-muted text-[10px]">
                      <th className="py-1.5 pr-2">Saat</th>
                      <th className="py-1.5 px-2">Parite · Periyot</th>
                      <th className="py-1.5 px-2">Rahatsızlık Nedeni</th>
                      <th className="py-1.5 px-2">Öğrenilen Ders &amp; Alınan Aksiyon</th>
                      <th className="py-1.5 px-2 text-right">Eski → Yeni İsabet</th>
                      <th className="py-1.5 px-2 text-right">PF</th>
                      <th className="py-1.5 pl-2 text-right">Sonuç</th>
                    </tr>
                  </thead>
                  <tbody>
                    {interventions.map((iv, idx) => {
                      const badge = OUTCOME_TIER_BADGE[iv.outcome_tier] ?? OUTCOME_TIER_BADGE.KEEP_CURRENT;
                      const delta = safeNum(iv.delta_wr_pct);
                      return (
                        <tr key={`${iv.symbol}-${iv.timeframe}-${iv.ts}-${idx}`} className="border-b border-hairline/40 align-top">
                          <td className="py-1.5 pr-2 font-mono text-muted whitespace-nowrap">{iv.time_tsi || "—"}</td>
                          <td className="py-1.5 px-2 font-extrabold text-ink whitespace-nowrap">
                            {iv.symbol} · <span className="text-gold">{iv.timeframe}</span>
                          </td>
                          <td className="py-1.5 px-2 text-ink/90">
                            <div>{iv.trigger_tr}</div>
                            <div className="font-mono text-[9.5px] text-amber-300">
                              Aciliyet: {fmtFixed(iv.discomfort_score, 0)}/100
                            </div>
                          </td>
                          <td className="py-1.5 px-2 max-w-md">
                            <div className="text-ink/95">{iv.wrong_signal_lesson_tr}</div>
                            <div className="text-[10px] text-emerald-300/90 mt-0.5">{iv.action_taken_tr}</div>
                          </td>
                          <td className="py-1.5 px-2 text-right font-mono whitespace-nowrap">
                            <span className="text-muted">%{fmtFixed(iv.before_wr_pct, 1)}</span>
                            <span className="mx-1">→</span>
                            <span className="font-bold text-emerald-300">%{fmtFixed(iv.after_wr_pct, 1)}</span>
                            {delta !== 0 && (
                              <span className={`ml-1 text-[9.5px] ${delta > 0 ? "text-long" : "text-short"}`}>
                                ({delta > 0 ? "+" : ""}
                                {fmtFixed(delta, 1)})
                              </span>
                            )}
                          </td>
                          <td className="py-1.5 px-2 text-right font-mono whitespace-nowrap">
                            {fmtFixed(iv.after_pf, 2)}
                            {safeNum(iv.holdout_sample_n) > 0 ? (
                              <span className="text-muted text-[9.5px]"> [{safeNum(iv.holdout_sample_n)}]</span>
                            ) : null}
                          </td>
                          <td className="py-1.5 pl-2 text-right whitespace-nowrap">
                            <span className={`inline-block rounded-md border px-1.5 py-0.5 text-[9.5px] font-bold ${badge.cls}`}>
                              {badge.labelTr}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* 5. Last 7-Day Brain Evolution Trend */}
          {historyDays.length > 0 && (
            <div className="rounded-xl border border-hairline bg-canvas/75 p-3">
              <div className="font-extrabold text-ink text-[12px] mb-2">
                📅 Son 7 Günlük Beyin Gelişim Trendi (TSİ)
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-[10.5px]">
                  <thead>
                    <tr className="border-b border-hairline text-muted text-[10px]">
                      <th className="py-1 pr-2">Tarih (TSİ)</th>
                      <th className="py-1 px-2 text-right">%60+ Hücre</th>
                      <th className="py-1 px-2 text-right">Eğitilen Hücre</th>
                      <th className="py-1 px-2 text-right">Terfi Alan</th>
                      <th className="py-1 px-2 text-right">Ortalama İsabet</th>
                      <th className="py-1 pl-2 text-right">Simülasyon Net K/Z</th>
                    </tr>
                  </thead>
                  <tbody>
                    {historyDays.map((hd) => (
                      <tr key={hd.date_tsi} className="border-b border-hairline/40">
                        <td className="py-1 pr-2 font-mono font-bold text-ink">{hd.date_tsi}</td>
                        <td className="py-1 px-2 text-right font-mono text-emerald-300 font-bold">
                          {safeNum(hd.total_ge_60_cells)}
                        </td>
                        <td className="py-1 px-2 text-right font-mono text-ink">{safeNum(hd.cells_trained)}</td>
                        <td className="py-1 px-2 text-right font-mono text-sky-300">+{safeNum(hd.promotions)}</td>
                        <td className="py-1 px-2 text-right font-mono text-ink">%{fmtFixed(hd.avg_wr_pct, 1)}</td>
                        <td
                          className={`py-1 pl-2 text-right font-mono font-semibold ${
                            safeNum(hd.sim_net_pnl_usd) > 0
                              ? "text-long"
                              : safeNum(hd.sim_net_pnl_usd) < 0
                                ? "text-short"
                                : "text-muted"
                          }`}
                        >
                          {fmtUsd(hd.sim_net_pnl_usd)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function NovaDailyBrainReportButton({
  size = "sm",
  className = "",
}: {
  size?: "xs" | "sm" | "md";
  className?: string;
}) {
  const [open, setOpen] = useState(false);
  const [summarySnap, setSummarySnap] = useState<NovaDailyBrainReportResponse | null>(null);

  useEffect(() => {
    let alive = true;
    const loadLight = async () => {
      try {
        const rep = await novaApi.getDailyBrainReport({ days: 7 });
        if (alive) setSummarySnap(rep);
      } catch {
        /* ignore background badge poll error */
      }
    };
    const initTimer = window.setTimeout(() => void loadLight(), 1200);
    const intervalId = window.setInterval(() => void loadLight(), 45_000);
    return () => {
      alive = false;
      window.clearTimeout(initTimer);
      window.clearInterval(intervalId);
    };
  }, []);

  const st = summarySnap?.trainer_live_status;
  const proms24 = safeNum(st?.promotions_24h);
  const qDepth = safeNum(st?.queue_depth);
  const isTraining = Boolean(st?.active && (st?.current_cell || qDepth > 0));

  const szCls =
    size === "xs"
      ? "h-6 px-2 text-[10px]"
      : size === "md"
        ? "h-8 px-3 text-xs"
        : "py-0.5 px-2 text-[10px] sm:text-[11px]";

  return (
    <>
      <button
        type="button"
        data-testid="nova-daily-brain-report-btn"
        onClick={() => setOpen(true)}
        title="AI Beyin 7/24 Öz-Eğitim Durumunu, 560 Hücre Başarı Matrisini ve Bugünkü Yanlış Sinyal Derslerini Aç"
        className={`inline-flex items-center gap-1.5 rounded-lg border border-sky-400/55 bg-sky-500/15 hover:bg-sky-500/25 font-bold text-sky-200 whitespace-nowrap transition-colors shrink-0 ${szCls} ${className}`}
      >
        <span className="relative flex h-2 w-2 shrink-0">
          {isTraining && (
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
          )}
          <span
            className={`relative inline-flex rounded-full h-2 w-2 ${
              isTraining ? "bg-emerald-400" : "bg-sky-300"
            }`}
          />
        </span>
        <span>🧠 AI Beyin Raporu</span>
        {proms24 > 0 ? (
          <span className="rounded bg-emerald-500/25 border border-emerald-400/45 px-1 py-0.2 font-mono text-[9.5px] text-emerald-200">
            +{proms24}
          </span>
        ) : qDepth > 0 ? (
          <span className="rounded bg-sky-500/20 border border-sky-400/35 px-1 py-0.2 font-mono text-[9.5px] text-sky-200">
            {qDepth}
          </span>
        ) : null}
      </button>
      <NovaDailyBrainReportModal open={open} onClose={() => setOpen(false)} initialReport={summarySnap} />
    </>
  );
}
