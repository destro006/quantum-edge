"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, CheckCircle2, Copy, Rocket, ShieldCheck } from "lucide-react";
import type { BlindScopePreset } from "@/lib/backtestApi";
import {
  oneClickHubApi,
  type OneClickPipelineProgress,
  type OneClickPipelineReport,
} from "@/lib/oneClickHubApi";
import { formatEngineCycleBadgeTr, hydrateEngineVersion, useEngineVersion } from "@/lib/version";

interface OneClickTestCommandCardProps {
  selectedSymbol?: string;
  scopePreset?: BlindScopePreset;
  timeframe?: "1m" | "5m" | "10m" | "15m" | "30m" | "1h" | "4h" | "1d";
  lookbackDays?: number;
  startingCapitalUsd?: number;
  onPipelineComplete?: (report: OneClickPipelineReport) => void;
  onFlashToast?: (msg: string, tone?: "ok" | "err") => void;
}

/**
 * Copies text reliably on both Desktop browsers AND Android WebView (`QuantumEdge-Android-Universal.apk`)
 * by combining `navigator.clipboard.writeText(text)` with a hidden `<textarea>` + `document.execCommand("copy")` fallback.
 */
async function copyTextCrossPlatform(text: string): Promise<boolean> {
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

export function OneClickTestCommandCard({
  selectedSymbol = "XAUUSD",
  scopePreset = "TOP_12_PROFITABLE_REGIME",
  timeframe = "15m",
  lookbackDays = 30,
  startingCapitalUsd = 100,
  onPipelineComplete,
  onFlashToast,
}: OneClickTestCommandCardProps) {
  const { version, generation } = useEngineVersion();
  const [report, setReport] = useState<OneClickPipelineReport | null>(null);
  const [running, setRunning] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [progress, setProgress] = useState<OneClickPipelineProgress | null>(null);
  const [copiedState, setCopiedState] = useState(false);
  const copyTimerRef = useRef<number | null>(null);

  const badgeText = formatEngineCycleBadgeTr(
    report?.engine_version || report?.version || version,
    report?.brain_generation ?? report?.generation ?? generation
  );

  // Hydrate persisted latest report on mount so mobile reloads immediately show the last status report
  useEffect(() => {
    let alive = true;
    void oneClickHubApi
      .getLatestReport()
      .then((rep) => {
        if (!alive) return;
        setReport(rep);
        const activeProg = rep.active_run || (rep.status === "RUNNING" ? rep.progress : null);
        if (activeProg && rep.job_id) {
          setRunning(true);
          setActiveJobId(rep.job_id);
          setProgress(activeProg);
        }
      })
      .catch(() => {
        // ignore offline initial mount
      });
    return () => {
      alive = false;
      if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const applyCompletedReport = useCallback(
    (rep: OneClickPipelineReport) => {
      hydrateEngineVersion(rep);
      setReport(rep);
      setRunning(false);
      setProgress(rep.progress ?? null);
      onPipelineComplete?.(rep);
      if (rep.summary) {
        const net = rep.summary.net_profit_usd;
        onFlashToast?.(
          `✅ Tek Tık Eğitim + Kör Test hazır: ${rep.summary.total_trades} işlem · Net ${
            net >= 0 ? "+" : ""
          }$${net.toFixed(2)} (PF ${rep.summary.profit_factor.toFixed(2)})`,
          "ok"
        );
      }
    },
    [onFlashToast, onPipelineComplete]
  );

  // Subscribe to WebSocket `one_click_progress` & `one_click_complete`
  useEffect(() => {
    const onWs = (ev: Event) => {
      const msg = (ev as CustomEvent<{ type: string; data?: Record<string, unknown> }>).detail;
      if (!msg?.data) return;
      const incomingJobId = String(msg.data.job_id || "");
      if (activeJobId && incomingJobId && incomingJobId !== activeJobId) return;

      if (msg.type === "one_click_progress") {
        const prog = msg.data as unknown as OneClickPipelineProgress;
        setProgress(prog);
        if (prog.status === "FAILED") {
          setRunning(false);
          onFlashToast?.(prog.detail_tr || "Tek tık işlem sırasında hata oluştu", "err");
        }
      } else if (msg.type === "one_click_complete" && incomingJobId) {
        void oneClickHubApi
          .getLatestReport()
          .then((rep) => applyCompletedReport(rep))
          .catch(() => setRunning(false));
      }
    };
    window.addEventListener("qe:one-click-ws", onWs);
    return () => window.removeEventListener("qe:one-click-ws", onWs);
  }, [activeJobId, applyCompletedReport, onFlashToast]);

  // Reliable fallback poller while `running` is true
  useEffect(() => {
    if (!running || !activeJobId) return;
    const timer = window.setInterval(() => {
      void oneClickHubApi
        .getJobStatus(activeJobId)
        .then((env) => {
          if (env.progress) setProgress(env.progress);
          if (env.status === "COMPLETED") {
            if (env.result) {
              applyCompletedReport(env.result);
            } else {
              void oneClickHubApi.getLatestReport().then(applyCompletedReport);
            }
          } else if (env.status === "FAILED") {
            setRunning(false);
            onFlashToast?.(env.error || "Tek tık eğitim/test tamamlanamadı", "err");
          }
        })
        .catch(() => {
          // ignore transient poll
        });
    }, 800);
    return () => window.clearInterval(timer);
  }, [running, activeJobId, applyCompletedReport, onFlashToast]);

  const handleStartOneClick = async () => {
    if (running) return;
    setRunning(true);
    setProgress({
      job_id: "starting",
      version,
      engine_version: version,
      status: "RUNNING",
      stage: 1,
      progress_pct: 4,
      stage_label_tr: "1. AI Eğitiliyor...",
      detail_tr: "Geçmiş mumlar yükleniyor ve Kurumsal Beyin eğitiliyor (0 mum sızıntı)...",
    });

    try {
      const started = await oneClickHubApi.startRun({
        scope_preset: scopePreset || "TOP_12_PROFITABLE_REGIME",
        selected_symbol: selectedSymbol || "XAUUSD",
        timeframe: timeframe || "15m",
        lookback_days: lookbackDays || 30,
        starting_capital_usd: startingCapitalUsd || 100,
      });
      setActiveJobId(started.job_id);
      if (started.progress) setProgress(started.progress);
      if (started.status === "COMPLETED") {
        const rep = await oneClickHubApi.getLatestReport();
        applyCompletedReport(rep);
      }
    } catch (err) {
      setRunning(false);
      onFlashToast?.(
        err instanceof Error ? err.message : "Tek tık eğitim ve kör test başlatılamadı",
        "err"
      );
    }
  };

  const reportText =
    report?.copyable_report_text ||
    [
      "══════════════════════════════════════════════",
      "QUANTUM EDGE — TEK TIK EĞİTİM & KÖR TEST RAPORU",
      `Motor Sürümü : ${version} | Eğitim Turu: #${generation}`,
      "Doğrulama    : %100 Kör (0 Mum Sızıntı · Gerçek Komisyon/Spread)",
      "──────────────────────────────────────────────",
      "Üstteki '🚀 TEK TIKLA EĞİT, KÖR TESTİ BAŞLAT & RAPORLA' butonuna dokunun.",
      "AI önce geçmiş veride eğitilir, ardından dokunulmamış gelecek mumlarda %100 kör test edilir.",
      "══════════════════════════════════════════════",
    ].join("\n");

  const handleCopyReport = async () => {
    const ok = await copyTextCrossPlatform(reportText);
    if (ok) {
      setCopiedState(true);
      onFlashToast?.("📋 Son durum raporu panoya kopyalandı!", "ok");
      if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopiedState(false), 2500);
    } else {
      onFlashToast?.("Kopyalama başarısız — metni basılı tutup seçebilirsiniz", "err");
    }
  };

  const currentStage: 0 | 1 | 2 | 3 = running
    ? (progress?.stage ?? 1)
    : report?.has_report
    ? 3
    : 0;
  const pct = running ? Math.max(4, Math.min(100, progress?.progress_pct ?? 5)) : report?.has_report ? 100 : 0;

  return (
    <section
      data-testid="one-click-command-card"
      className="rounded-2xl bg-gradient-to-br from-[#0A1618] via-[#0D1624] to-[#0B121D] border border-emerald-400/50 p-3.5 sm:p-4 space-y-3.5 shadow-xl shadow-emerald-950/20"
    >
      {/* Top Unified Header + 1-Click Master Button */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span
              data-testid="unified-engine-version-badge"
              className="px-2.5 py-0.5 rounded-full bg-emerald-500/20 border border-emerald-400/60 font-mono text-[11px] font-bold text-emerald-300"
            >
              {badgeText}
            </span>
            <span className="px-2 py-0.5 rounded-full bg-[#38BDF8]/15 border border-[#38BDF8]/40 text-[10.5px] font-semibold text-[#38BDF8] inline-flex items-center gap-1">
              <ShieldCheck className="w-3 h-3" />
              <span>%100 Kör (0 Mum Sızıntı)</span>
            </span>
          </div>
          <h2 className="text-sm sm:text-base font-extrabold text-ink">
            🚀 Tek Tıkla Eğit ➔ Kör Test Yap ➔ Kopyalanabilir Son Durum Raporu
          </h2>
          <p className="text-[11.5px] text-muted">
            Ayrı butonlara basmanıza gerek yok: AI önce geçmiş mumlarda eğitilir, ardından hiç görmediği yeni mumlarda{" "}
            <strong className="text-ink">gerçek spread + komisyonla</strong> sınanır ve tek dokunuşla kopyalanabilir özet çıkarır.
          </p>
        </div>

        <button
          type="button"
          data-testid="one-click-run-btn"
          disabled={running}
          onClick={() => void handleStartOneClick()}
          className="h-11 px-5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-[#04110B] font-extrabold text-xs sm:text-sm inline-flex items-center justify-center gap-2 shadow-lg shadow-emerald-500/25 transition-all disabled:opacity-60 shrink-0"
        >
          {running ? (
            <>
              <Activity className="w-4 h-4 animate-spin shrink-0" />
              <span>Çalışıyor (%{pct.toFixed(0)})...</span>
            </>
          ) : (
            <>
              <Rocket className="w-4 h-4 shrink-0" />
              <span>🚀 TEK TIKLA EĞİT, KÖR TESTİ BAŞLAT &amp; RAPORLA</span>
            </>
          )}
        </button>
      </div>

      {/* Live 3-Step Visual Stepper */}
      <div
        data-testid="one-click-stepper"
        className="p-2.5 rounded-xl bg-[#070B12] border border-[#1B273A] space-y-2"
      >
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5 text-[11px] font-semibold">
          <div
            className={`px-3 py-1.5 rounded-lg border flex items-center justify-between ${
              currentStage === 1
                ? "bg-emerald-500/20 border-emerald-400 text-emerald-200"
                : currentStage > 1
                ? "bg-emerald-500/10 border-emerald-500/35 text-emerald-300"
                : "bg-[#0B1018] border-[#1B2535] text-muted"
            }`}
          >
            <span>[ 1. AI Eğitiliyor... ]</span>
            {currentStage > 1 ? <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" /> : null}
          </div>
          <div
            className={`px-3 py-1.5 rounded-lg border flex items-center justify-between ${
              currentStage === 2
                ? "bg-[#38BDF8]/20 border-[#38BDF8] text-[#38BDF8]"
                : currentStage > 2
                ? "bg-emerald-500/10 border-emerald-500/35 text-emerald-300"
                : "bg-[#0B1018] border-[#1B2535] text-muted"
            }`}
          >
            <span>➔ [ 2. Kör Test Koşuyor... ]</span>
            {currentStage > 2 ? <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" /> : null}
          </div>
          <div
            className={`px-3 py-1.5 rounded-lg border flex items-center justify-between ${
              currentStage === 3 && !running
                ? "bg-gold/20 border-gold text-gold"
                : "bg-[#0B1018] border-[#1B2535] text-muted"
            }`}
          >
            <span>➔ [ 3. Rapor Hazır! ]</span>
            {currentStage === 3 && !running ? <CheckCircle2 className="w-3.5 h-3.5 text-gold" /> : null}
          </div>
        </div>

        {(running || pct > 0) && (
          <div className="space-y-1">
            <div className="flex items-center justify-between gap-2 text-[10.5px] font-mono">
              <span className="text-emerald-200 truncate">
                {running
                  ? progress?.detail_tr || "İşleniyor..."
                  : report?.completed_at_tr
                  ? `Son Doğrulanmış Rapor: ${report.completed_at_tr} TRT`
                  : "Hazır"}
              </span>
              <span className="text-ink font-bold shrink-0">%{pct.toFixed(0)}</span>
            </div>
            <div className="h-2 rounded-full bg-[#111927] overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-emerald-400 via-[#38BDF8] to-gold transition-all duration-300"
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>
        )}
      </div>

      {/* Instant Copyable Status Report Box */}
      <div className="rounded-xl bg-[#05080D] border border-[#1E2B40] overflow-hidden">
        <div className="px-3 py-2 bg-[#0B111B] border-b border-[#1E2B40] flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-bold text-ink font-mono">
            📋 KOPYALANABİLİR SON DURUM ÖZET RAPORU ({badgeText})
          </span>
          <button
            type="button"
            data-testid="copy-one-click-report-btn"
            onClick={() => void handleCopyReport()}
            className={`h-8 px-3.5 rounded-lg font-bold text-xs inline-flex items-center gap-1.5 transition-all ${
              copiedState
                ? "bg-emerald-500 text-[#04110B] border border-emerald-300"
                : "bg-[#38BDF8]/20 hover:bg-[#38BDF8]/30 border border-[#38BDF8]/70 text-[#38BDF8]"
            }`}
          >
            {copiedState ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                <span>✅ Rapor Kopyalandı!</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5 shrink-0" />
                <span>📋 SON DURUM RAPORUNU KOPYALA</span>
              </>
            )}
          </button>
        </div>

        <pre
          data-testid="one-click-report-box"
          className="p-3 text-[11px] sm:text-xs leading-relaxed font-mono text-emerald-100 whitespace-pre-wrap break-words overflow-x-auto select-all max-h-[340px] overflow-y-auto"
        >
          {reportText}
        </pre>
      </div>
    </section>
  );
}
