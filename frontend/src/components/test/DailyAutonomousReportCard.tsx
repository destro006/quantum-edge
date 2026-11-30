"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  CalendarDays,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  Pause,
  Play,
  Zap,
} from "lucide-react";
import {
  oneClickHubApi,
  type DailyAutonomousReportsResponse,
  type DailyBlindReportItem,
} from "@/lib/oneClickHubApi";
import { hydrateEngineVersion, useEngineVersion } from "@/lib/version";

interface DailyAutonomousReportCardProps {
  onFlashToast?: (msg: string, tone?: "ok" | "err") => void;
}

async function copyDailyTextCrossPlatform(text: string): Promise<boolean> {
  if (!text) return false;
  let copied = false;

  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch {
      copied = false;
    }
  }

  if (!copied && typeof document !== "undefined") {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "true");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      ta.style.left = "-9999px";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      ta.setSelectionRange(0, text.length);
      copied = document.execCommand("copy");
      document.body.removeChild(ta);
    } catch {
      copied = false;
    }
  }

  return copied;
}

export function DailyAutonomousReportCard({ onFlashToast }: DailyAutonomousReportCardProps) {
  const { version, generation } = useEngineVersion();
  const [data, setData] = useState<DailyAutonomousReportsResponse | null>(null);
  const [selectedDayKey, setSelectedDayKey] = useState<string | null>(null);
  const [hourlyTableOpen, setHourlyTableOpen] = useState(false);
  const [busyToggle, setBusyToggle] = useState(false);
  const [busyRunNow, setBusyRunNow] = useState(false);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<number | null>(null);

  const loadReports = useCallback(async () => {
    try {
      const res = await oneClickHubApi.getDailyReports(14);
      hydrateEngineVersion(res);
      setData(res);
      setSelectedDayKey((prev) => prev || res.today_report?.day_key_tr || null);
      if (!res.scheduler_state.is_running) {
        setBusyRunNow(false);
      }
    } catch {
      // ignore transient poll hiccup
    }
  }, []);

  useEffect(() => {
    void loadReports();
    const pollId = window.setInterval(() => {
      void loadReports();
    }, 30_000);
    return () => {
      window.clearInterval(pollId);
      if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
    };
  }, [loadReports]);

  // Fast poll while an hourly run is actively executing
  useEffect(() => {
    if (!data?.scheduler_state.is_running && !busyRunNow) return;
    const fastId = window.setInterval(() => {
      void loadReports();
    }, 2500);
    return () => window.clearInterval(fastId);
  }, [busyRunNow, data?.scheduler_state.is_running, loadReports]);

  // Live WebSocket `hourly_blind_completed` listener
  useEffect(() => {
    const onHourlyWs = (ev: Event) => {
      const msg = (ev as CustomEvent<{ type: string; data?: Record<string, unknown> }>).detail;
      if (msg?.data) {
        hydrateEngineVersion(msg.data as { version?: string; generation?: number });
      }
      setBusyRunNow(false);
      void loadReports();
      onFlashToast?.("⏱️ Saatlik otonom kör test & AI öğrenme raporu güncellendi!", "ok");
    };
    window.addEventListener("qe:hourly-blind-ws", onHourlyWs);
    return () => window.removeEventListener("qe:hourly-blind-ws", onHourlyWs);
  }, [loadReports, onFlashToast]);

  const handleToggle = async () => {
    if (busyToggle) return;
    setBusyToggle(true);
    try {
      const nextEnabled = !(data?.scheduler_state.enabled ?? true);
      const res = await oneClickHubApi.toggleAutoHourly(nextEnabled);
      setData(res);
      onFlashToast?.(
        res.scheduler_state.enabled
          ? "🟢 Otonom Saatlik Kör Test & AI Öğrenme yeniden AKTİF"
          : "⏸ Otonom Saatlik Kör Test geçici olarak duraklatıldı",
        "ok"
      );
    } catch (err) {
      onFlashToast?.(err instanceof Error ? err.message : "Zamanlayıcı durumu değiştirilemedi", "err");
    } finally {
      setBusyToggle(false);
    }
  };

  const handleRunNow = async () => {
    if (busyRunNow || data?.scheduler_state.is_running) return;
    setBusyRunNow(true);
    try {
      const res = await oneClickHubApi.runAutoHourlyNow(false);
      setData(res);
      onFlashToast?.("⚡ Saatlik otonom kör test ve tekil ders taraması başlatıldı...", "ok");
    } catch (err) {
      setBusyRunNow(false);
      onFlashToast?.(err instanceof Error ? err.message : "Saatlik test başlatılamadı", "err");
    }
  };

  const activeDayReport: DailyBlindReportItem | null = useMemo(() => {
    if (!data) return null;
    if (selectedDayKey) {
      const found = data.history_days.find((d) => d.day_key_tr === selectedDayKey);
      if (found) return found;
    }
    return data.today_report;
  }, [data, selectedDayKey]);

  const sched = data?.scheduler_state;
  const isEnabled = sched?.enabled ?? true;
  const isRunning = Boolean(sched?.is_running || busyRunNow);
  const minsUntilNext =
    sched?.seconds_until_next_run != null ? Math.max(1, Math.ceil(sched.seconds_until_next_run / 60)) : 60;
  const lastTimeTr = sched?.last_run_time_tr || "Henüz Koşmadı";

  const runsCount = activeDayReport?.runs_completed ?? 0;
  const newLessons = activeDayReport?.total_new_lessons_today ?? 0;
  const firstPf = activeDayReport?.first_run_pf ?? 0;
  const lastPf = activeDayReport?.latest_run_pf ?? 0;
  const lastEq = activeDayReport?.latest_equity_usd ?? 100;
  const hourlyRuns = activeDayReport?.hourly_runs ?? [];

  const reportText =
    activeDayReport?.daily_copyable_report_text ||
    [
      "══════════════════════════════════════════════════",
      "QUANTUM EDGE — GÜNLÜK OTONOM KÖR TEST & AI RAPORU",
      `Tarih (TSİ)  : ${activeDayReport?.day_key_tr || "Bugün"} | Motor: ${version} | Tur: #${generation}`,
      "Otonom Döngü : AKTİF (Saatlik döngü hazırlanıyor...)",
      "══════════════════════════════════════════════════",
    ].join("\n");

  const handleCopyDaily = async () => {
    const ok = await copyDailyTextCrossPlatform(reportText);
    if (ok) {
      setCopied(true);
      onFlashToast?.("📋 Günlük otonom kör test raporu panoya kopyalandı!", "ok");
      if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 2500);
    } else {
      onFlashToast?.("Kopyalama başarısız — metni seçip kopyalayabilirsiniz", "err");
    }
  };

  return (
    <section
      data-testid="daily-autonomous-report-card"
      className="rounded-2xl bg-gradient-to-br from-[#09131C] via-[#0B1522] to-[#091219] border border-[#38BDF8]/45 p-3.5 sm:p-4 space-y-3.5 shadow-lg"
    >
      {/* 1. Always-On Autonomous Hourly Status Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-2.5">
        <div className="space-y-1 min-w-0">
          <div
            data-testid="auto-hourly-status-pill"
            className={`inline-flex flex-wrap items-center gap-1.5 px-2.5 py-1 rounded-xl border text-[11px] font-mono font-bold ${
              isEnabled
                ? "bg-emerald-500/15 border-emerald-400/55 text-emerald-200"
                : "bg-amber-500/15 border-amber-400/55 text-amber-200"
            }`}
          >
            <Clock className="w-3.5 h-3.5 shrink-0 text-emerald-300" />
            <span>
              ⏱️ Otonom Saatlik Kör Test &amp; Öğrenme:{" "}
              <strong className={isEnabled ? "text-emerald-300" : "text-amber-300"}>
                {isEnabled ? "AKTİF" : "DURAKLATILDI"}
              </strong>
            </span>
            <span>·</span>
            <span>Son Test: {lastTimeTr}</span>
            {isEnabled && (
              <>
                <span>·</span>
                <span className="text-[#38BDF8]">
                  {isRunning ? "🔄 Şu an çalışıyor..." : `Sonraki Otomatik Test: ${minsUntilNext} dk sonra`}
                </span>
              </>
            )}
          </div>
          <h3 className="text-xs sm:text-sm font-extrabold text-ink flex items-center gap-1.5">
            <CalendarDays className="w-4 h-4 text-[#38BDF8] shrink-0" />
            <span>📅 Günlük Otonom Kör Test &amp; AI Öğrenme Raporu (Motor: {version})</span>
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          <button
            type="button"
            data-testid="auto-hourly-toggle-btn"
            disabled={busyToggle}
            onClick={() => void handleToggle()}
            className="h-8 px-3 rounded-lg bg-[#0D1624] hover:bg-[#132033] border border-[#24344D] text-[11px] font-semibold text-ink inline-flex items-center gap-1.5 disabled:opacity-55"
          >
            {isEnabled ? (
              <>
                <Pause className="w-3 h-3 text-amber-300" />
                <span>⏸ Duraklat</span>
              </>
            ) : (
              <>
                <Play className="w-3 h-3 text-emerald-300" />
                <span>▶ Devam Et</span>
              </>
            )}
          </button>

          <button
            type="button"
            data-testid="auto-hourly-run-now-btn"
            disabled={isRunning}
            onClick={() => void handleRunNow()}
            className="h-8 px-3 rounded-lg bg-[#38BDF8]/20 hover:bg-[#38BDF8]/30 border border-[#38BDF8]/70 text-[11px] font-bold text-[#38BDF8] inline-flex items-center gap-1.5 disabled:opacity-55"
          >
            {isRunning ? (
              <>
                <Activity className="w-3.5 h-3.5 animate-spin" />
                <span>Saatlik Test Koşuyor...</span>
              </>
            ) : (
              <>
                <Zap className="w-3.5 h-3.5" />
                <span>⚡ Şimdi Koştur</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* 2. Today's Consolidated 4-Tile KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2 font-mono text-xs tabular-nums">
        <div className="p-2.5 rounded-xl bg-[#070B12] border border-[#1B273A]">
          <span className="text-[10px] text-muted block font-sans">Bugün Koşan Test</span>
          <strong className="text-sm text-[#38BDF8]">{runsCount} Saat</strong>
        </div>
        <div className="p-2.5 rounded-xl bg-[#070B12] border border-[#1B273A]">
          <span className="text-[10px] text-muted block font-sans">Bugün Öğrenilen</span>
          <strong className="text-sm text-emerald-300">+{newLessons} Ders</strong>
        </div>
        <div className="p-2.5 rounded-xl bg-[#070B12] border border-[#1B273A]">
          <span className="text-[10px] text-muted block font-sans">İlk ➔ Son PF</span>
          <strong className="text-sm text-gold">
            {firstPf.toFixed(2)} ➔ {lastPf.toFixed(2)}
          </strong>
        </div>
        <div className="p-2.5 rounded-xl bg-[#070B12] border border-[#1B273A]">
          <span className="text-[10px] text-muted block font-sans">Son Kör Kasa ($100)</span>
          <strong className={`text-sm ${lastEq >= 100 ? "text-emerald-300" : "text-short"}`}>
            ${lastEq.toFixed(2)} (PF {lastPf.toFixed(2)})
          </strong>
        </div>
      </div>

      {/* Date Archive Selector Pills */}
      {data && data.history_days.length > 0 && (
        <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-0.5">
          {data.history_days.slice(0, 7).map((d, idx) => {
            const isToday = d.day_key_tr === data.today_report.day_key_tr;
            const active = (selectedDayKey || data.today_report.day_key_tr) === d.day_key_tr;
            return (
              <button
                key={d.day_key_tr}
                type="button"
                data-testid={`daily-report-day-pill-${idx}`}
                onClick={() => setSelectedDayKey(d.day_key_tr)}
                className={`h-7 px-2.5 rounded-lg border font-mono text-[10.5px] font-semibold whitespace-nowrap shrink-0 transition-colors ${
                  active
                    ? "bg-[#38BDF8]/20 border-[#38BDF8] text-[#38BDF8]"
                    : "bg-[#070B12] border-[#1B2638] text-muted hover:text-ink"
                }`}
              >
                {isToday ? `Bugün (${d.day_key_tr})` : d.day_key_tr} · {d.runs_completed}s
              </button>
            );
          })}
        </div>
      )}

      {/* 3. High-Contrast Monospace Daily Report Box + Copy Button */}
      <div className="rounded-xl bg-[#05080D] border border-[#1E2B40] overflow-hidden">
        <div className="px-3 py-2 bg-[#0B111B] border-b border-[#1E2B40] flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-bold text-ink font-mono">
            📅 Günlük Rapor Özeti ({activeDayReport?.day_key_tr || "Bugün"} · Motor: {version})
          </span>
          <button
            type="button"
            data-testid="copy-daily-autonomous-report-btn"
            onClick={() => void handleCopyDaily()}
            className={`h-8 px-3.5 rounded-lg font-bold text-xs inline-flex items-center gap-1.5 transition-all ${
              copied
                ? "bg-emerald-500 text-[#04110B] border border-emerald-300"
                : "bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/70 text-emerald-300"
            }`}
          >
            {copied ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                <span>✅ Günlük Rapor Kopyalandı!</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5 shrink-0" />
                <span>📋 GÜNLÜK RAPORU KOPYALA</span>
              </>
            )}
          </button>
        </div>

        <pre
          data-testid="daily-autonomous-report-box"
          className="p-3 text-[11px] sm:text-xs leading-relaxed font-mono text-sky-100 whitespace-pre-wrap break-words overflow-x-auto select-all max-h-[340px] overflow-y-auto"
        >
          {reportText}
        </pre>
      </div>

      {/* 4. Collapsible Hourly Runs Breakdown Table */}
      <div className="rounded-xl bg-[#070B12] border border-[#1B2638] overflow-hidden">
        <button
          type="button"
          data-testid="toggle-hourly-runs-table-btn"
          onClick={() => setHourlyTableOpen((v) => !v)}
          className="w-full px-3 py-2 flex items-center justify-between gap-2 text-left text-[11px] font-semibold text-muted hover:text-ink"
        >
          <span>🕒 Saatlik Test Kayıtları ({hourlyRuns.length})</span>
          {hourlyTableOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>

        {hourlyTableOpen && (
          <div className="border-t border-[#1B2638] overflow-x-auto">
            {hourlyRuns.length === 0 ? (
              <div className="p-3 text-center text-[11px] text-muted font-mono">
                Seçili gün için henüz tamamlanmış saatlik otonom test kaydı yok.
              </div>
            ) : (
              <table className="w-full text-left font-mono text-[10.5px] tabular-nums">
                <thead className="bg-[#0B111B] text-muted border-b border-[#1B2638]">
                  <tr>
                    <th className="py-1.5 px-2.5">Saat</th>
                    <th className="py-1.5 px-2">Yeni Ders</th>
                    <th className="py-1.5 px-2">İşlem</th>
                    <th className="py-1.5 px-2">WR%</th>
                    <th className="py-1.5 px-2">R:R</th>
                    <th className="py-1.5 px-2">PF</th>
                    <th className="py-1.5 px-2">Net K/Z</th>
                    <th className="py-1.5 px-2.5 font-sans">AI Notu</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#131C2B]">
                  {hourlyRuns.map((hr) => (
                    <tr key={hr.run_id} className="hover:bg-[#0D1420]">
                      <td className="py-1.5 px-2.5 font-bold text-ink whitespace-nowrap">{hr.hour_label_tr}</td>
                      <td className="py-1.5 px-2 text-emerald-300">+{hr.new_lessons_learned}</td>
                      <td className="py-1.5 px-2 text-ink">{hr.trades_count}</td>
                      <td className="py-1.5 px-2 text-ink">%{hr.win_rate_pct.toFixed(1)}</td>
                      <td className="py-1.5 px-2 text-ink">1:{hr.rr_ratio.toFixed(2)}</td>
                      <td className={`py-1.5 px-2 font-bold ${hr.profit_factor >= 1.2 ? "text-emerald-300" : "text-gold"}`}>
                        {hr.profit_factor.toFixed(2)}
                      </td>
                      <td className={`py-1.5 px-2 font-bold ${hr.net_pnl_usd >= 0 ? "text-emerald-300" : "text-short"}`}>
                        {hr.net_pnl_usd >= 0 ? "+" : ""}${hr.net_pnl_usd.toFixed(2)}
                      </td>
                      <td className="py-1.5 px-2.5 font-sans text-muted max-w-xs truncate">{hr.ai_note_tr}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
