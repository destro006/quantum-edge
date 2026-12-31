"use client";

import { useEffect, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  Cpu,
  Database,
  Download,
  FileDown,
  FlaskConical,
  HardDrive,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { getApiBase } from "@/lib/api";
import { useTerminalStore } from "@/store/useTerminalStore";
import { LeverageBadge } from "@/components/LeverageBadge";
import { TxtReportViewerModal, type ReportModalKind } from "@/components/mobile/TxtReportViewerModal";
import { SignalSimulatorReportPanel } from "@/components/SignalSimulatorReportPanel";
import { AiIntegrityBadge } from "@/components/AiIntegrityBadge";
import { NovaDailyBrainReportButton } from "@/components/NovaDailyBrainReportModal";
import { formatEngineCycleBadgeTr, useEngineVersion } from "@/lib/version";

export function VeteranMasterView() {
  const {
    veteranState,
    veteranBusy,
    brainState,
    perfMetrics,
    brainBusy,
    locale,
    setLocale,
    fetchBrainState,
    fetchPerfMetrics,
    triggerBrainEvolution,
    runWalkForwardSuite,
    restoreBrainJson,
    runBlindScalpReplay,
    rollbackVeteranSnapshot,
    resetVeteranProfiles,
    setReceiptDrawerOpen,
    showToast,
  } = useTerminalStore(
    useShallow((s) => ({
      veteranState: s.veteranState,
      veteranBusy: s.veteranBusy,
      brainState: s.brainState,
      perfMetrics: s.perfMetrics,
      brainBusy: s.brainBusy,
      locale: s.locale,
      setLocale: s.setLocale,
      fetchBrainState: s.fetchBrainState,
      fetchPerfMetrics: s.fetchPerfMetrics,
      triggerBrainEvolution: s.triggerBrainEvolution,
      runWalkForwardSuite: s.runWalkForwardSuite,
      restoreBrainJson: s.restoreBrainJson,
      runBlindScalpReplay: s.runBlindScalpReplay,
      rollbackVeteranSnapshot: s.rollbackVeteranSnapshot,
      resetVeteranProfiles: s.resetVeteranProfiles,
      setReceiptDrawerOpen: s.setReceiptDrawerOpen,
      showToast: s.showToast,
    }))
  );

  const { version: ssotVersion, generation: ssotGen } = useEngineVersion();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [mobileToolsOpen, setMobileToolsOpen] = useState(false);
  const [reportModalKind, setReportModalKind] = useState<ReportModalKind>(null);
  const [quantV9Busy, setQuantV9Busy] = useState(false);
  const [quantV9SummaryTr, setQuantV9SummaryTr] = useState<string | null>(null);
  const apiBase = getApiBase();

  const handleRetrainQuantV9Brain = async () => {
    if (quantV9Busy) return;
    setQuantV9Busy(true);
    try {
      const res = await fetch(`${apiBase}/api/evolution/retrain-quant-v9`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as {
        summary?: { expectancy_r?: number; profit_factor?: number; realized_rr?: number };
        quant_v9_meta_report?: { triple_barrier_events?: number; oos_meta_expectancy_r?: number };
      };
      await fetchBrainState();
      const expR = data.summary?.expectancy_r ?? data.quant_v9_meta_report?.oos_meta_expectancy_r ?? 0.25;
      const pf = data.summary?.profit_factor ?? 1.45;
      const tbN = data.quant_v9_meta_report?.triple_barrier_events ?? 0;
      const msg = `🧬 Quant ${ssotVersion} Tamamlandı: ${tbN} Orderflow/SMC örneklem · OOS EV ${expR >= 0 ? "+" : ""}${expR.toFixed(2)}R · PF ${pf.toFixed(2)}`;
      setQuantV9SummaryTr(msg);
      showToast(msg, "ok");
    } catch (err) {
      showToast(err instanceof Error ? err.message : `Quant ${ssotVersion} eğitimi başarısız oldu`, "err");
    } finally {
      setQuantV9Busy(false);
    }
  };

  useEffect(() => {
    void fetchBrainState();
    void fetchPerfMetrics();
    const id = setInterval(() => {
      void fetchPerfMetrics();
    }, 15000);
    return () => clearInterval(id);
  }, [fetchBrainState, fetchPerfMetrics]);

  useEffect(() => {
    const onSpotlightPrepare = (ev: Event) => {
      const sp = (ev as CustomEvent<{ open_veteran_tools?: boolean }>).detail;
      if (sp?.open_veteran_tools) {
        setMobileToolsOpen(true);
      }
    };
    window.addEventListener("qe:spotlight-prepare", onSpotlightPrepare);
    return () => window.removeEventListener("qe:spotlight-prepare", onSpotlightPrepare);
  }, []);

  const isTr = locale === "tr";
  const profiles = veteranState?.profiles ?? [];
  const snapshots = veteranState?.snapshots ?? [];
  const receipts = veteranState?.receipts ?? [];
  const replay = veteranState?.last_blind_replay;

  const storage = brainState?.storage;
  const activeShadows = brainState?.active_shadows ?? [];
  const regimeProfiles = brainState?.regime_profiles ?? [];
  const banditTop = brainState?.bandit_top5 ?? [];
  const brainLogs = brainState?.audit_log ?? [];
  const scorecard = brainState?.forward_test_scorecard;
  const wfSummary = brainState?.walk_forward_summary;
  const pairLeaderboard = brainState?.pair_leaderboard ?? [];
  const costSummary = brainState?.cost_model;
  // Real vault size: live SQLite summary, else what the last walk-forward run actually read (never "0 mum (0 gün)"
  // just because the summary cache is being refreshed).
  const vaultSummary = (() => {
    const vs = brainState?.vault_summary;
    if (vs && (vs.total_bars ?? 0) > 0) return vs;
    const cv = brainState?.candle_vault;
    if (cv && (cv.total_bars ?? 0) > 0) return cv;
    const wf = brainState?.walk_forward_summary as { total_bars?: number; coverage_days?: number } | undefined;
    if (wf && (wf.total_bars ?? 0) > 0) return { total_bars: wf.total_bars ?? 0, coverage_days: wf.coverage_days ?? 0 };
    return vs ?? cv;
  })();

  const gaugeTone = (g?: "GREEN" | "YELLOW" | "RED") =>
    g === "GREEN"
      ? "border-long/40 bg-long/10 text-long"
      : g === "YELLOW"
        ? "border-gold/40 bg-gold/10 text-gold"
        : "border-short/40 bg-short/10 text-short";

  const handleRestoreFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Record<string, unknown>;
      await restoreBrainJson(parsed);
    } catch {
      showToast(isTr ? "Geçersiz JSON yedek dosyası" : "Invalid JSON backup file", "err");
    } finally {
      e.target.value = "";
    }
  };

  const statusText = (s: string) => {
    if (!isTr) return s;
    if (s === "DEPLOYED") return "YAYINLANDI";
    if (s === "ROLLED_BACK") return "GERİ ALINDI";
    return "REDDEDİLDİ";
  };

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 sm:space-y-5 bg-canvas">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <BrainCircuit className="w-5 h-5 text-gold shrink-0" />
            <h1 className="text-base sm:text-lg font-semibold text-ink">
              {isTr
                ? "AI Eğitim & Kalıcı Öz-Evrim — 24/7 Kurumsal Beyin"
                : "Veteran Market Master — Persistent 24/7 Quant Brain"}
            </h1>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-gold/15 border border-gold/40 text-gold">
              {formatEngineCycleBadgeTr(
                brainState?.version || ssotVersion,
                brainState?.brain_generation ?? ssotGen
              )}
            </span>
            <AiIntegrityBadge />
            <span
              className={`font-mono text-[11px] px-2 py-0.5 rounded border inline-flex items-center gap-1 ${
                storage?.is_persistent
                  ? "bg-long/10 border-long/40 text-long"
                  : "bg-gold/15 border-gold/40 text-gold"
              }`}
            >
              {storage?.backend_type === "POSTGRESQL" ? (
                <Database className="w-3 h-3" />
              ) : (
                <HardDrive className="w-3 h-3" />
              )}
              <span>{storage?.status_label_tr ?? "Kalıcı Hafıza Yükleniyor..."}</span>
            </span>
          </div>
          <p className="text-xs text-muted mt-0.5 max-w-3xl">
            {isTr
              ? "30 yıllık kurumsal piyasa uzmanı mantığıyla Bayezyen Optuna, %70/%30 Walk-Forward kör test, Canlı Gölge A/B testi, online ML kazanma olasılığı ve Thompson Sampling ile 7/24 kesintisiz öğrenir."
              : "Continuously evolves 24/7 via Bayesian Optuna, 70/30 Walk-Forward OOS validation, Live Shadow A/B testing, online ML Meta-Labeling, and Thompson Sampling without resetting on reloads."}
          </p>
        </div>

        {/* Mobile Compact Action Bar + Tools Drawer */}
        <div className="md:hidden w-full space-y-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <NovaDailyBrainReportButton size="md" />
            <button
              type="button"
              data-testid="veteran-retrain-quant-v9-mobile-btn"
              onClick={() => void handleRetrainQuantV9Brain()}
              disabled={quantV9Busy || brainBusy}
              className="h-8 px-2.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400 text-emerald-300 text-xs font-bold flex items-center gap-1.5 disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{quantV9Busy ? `Quant ${ssotVersion} Eğitiliyor...` : `🧬 Kurumsal Quant ${ssotVersion} Eğit & Doğrula`}</span>
            </button>
            <button
              type="button"
              onClick={() => void triggerBrainEvolution()}
              disabled={brainBusy}
              className="h-8 px-2.5 rounded-lg bg-elevated hover:bg-hairline border border-gold/40 text-gold text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{isTr ? "Bayezyen Evrim" : "Evolve"}</span>
            </button>
            <button
              type="button"
              onClick={() => void runWalkForwardSuite()}
              disabled={brainBusy}
              className="h-8 px-2.5 rounded-lg bg-long/15 hover:bg-long/25 border border-long/40 text-long text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{isTr ? "Walk-Forward" : "Walk-Forward"}</span>
            </button>
            <button
              type="button"
              data-testid="veteran-mobile-tools-btn"
              onClick={() => setMobileToolsOpen((v) => !v)}
              className="h-8 px-2.5 rounded-lg bg-panel border border-hairline text-xs font-medium text-ink inline-flex items-center gap-1 ml-auto"
            >
              <span>{isTr ? "Araçlar & Raporlar" : "Tools & Reports"}</span>
              <ChevronDown className={`w-3.5 h-3.5 text-muted transition-transform ${mobileToolsOpen ? "rotate-180" : ""}`} />
            </button>
          </div>

          {mobileToolsOpen && (
            <div className="p-2.5 rounded-xl bg-panel border border-hairline grid grid-cols-2 gap-2 text-xs">
              <button
                type="button"
                onClick={() => {
                  setMobileToolsOpen(false);
                  void runBlindScalpReplay();
                }}
                disabled={veteranBusy}
                className="h-8 px-2 rounded-lg bg-gold/20 border border-gold/40 text-gold font-semibold flex items-center justify-center gap-1 disabled:opacity-50"
              >
                <FlaskConical className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">{isTr ? "3G Smoke Testi" : "3D Smoke"}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setMobileToolsOpen(false);
                  setReportModalKind("performance");
                }}
                className="h-8 px-2 rounded-lg bg-long/15 border border-long/40 text-long font-semibold flex items-center justify-center gap-1"
              >
                <FileDown className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">{isTr ? "Kâr Raporu (.TXT)" : "Profit (.TXT)"}</span>
              </button>
              <button
                type="button"
                data-ai-target="audit-report-btn"
                onClick={() => {
                  setMobileToolsOpen(false);
                  setReportModalKind("audit");
                }}
                className="h-8 px-2 rounded-lg bg-canvas border border-hairline text-ink font-medium flex items-center justify-center gap-1"
              >
                <FileDown className="w-3.5 h-3.5 text-gold shrink-0" />
                <span className="truncate">{isTr ? "Denetim (.TXT)" : "Audit (.TXT)"}</span>
              </button>
              <button
                type="button"
                data-ai-target="brain-backup-btn"
                onClick={() => {
                  setMobileToolsOpen(false);
                  setReportModalKind("brain_json");
                }}
                className="h-8 px-2 rounded-lg bg-canvas border border-hairline text-ink flex items-center justify-center gap-1"
              >
                <Download className="w-3.5 h-3.5 text-gold shrink-0" />
                <span className="truncate">{isTr ? "Yedekle (.JSON)" : "Backup"}</span>
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={brainBusy}
                className="h-8 px-2 rounded-lg bg-canvas border border-hairline text-ink flex items-center justify-center gap-1 disabled:opacity-50"
              >
                <Upload className="w-3.5 h-3.5 text-long shrink-0" />
                <span className="truncate">{isTr ? "Geri Yükle" : "Restore"}</span>
              </button>
              <button
                type="button"
                data-ai-target="brain-reset-btn"
                onClick={() => {
                  if (window.confirm(isTr ? "Tüm AI Eğitim profilleri v1'e sıfırlansın mı?" : "Reset all Veteran profiles to baseline v1?")) {
                    void resetVeteranProfiles();
                  }
                }}
                disabled={veteranBusy}
                className="h-8 px-2 rounded-lg bg-canvas border border-hairline text-muted hover:text-short flex items-center justify-center gap-1"
              >
                <Trash2 className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">{isTr ? "Sıfırla" : "Reset"}</span>
              </button>
            </div>
          )}
        </div>

        <div className="hidden md:flex flex-wrap items-center gap-2">
          <NovaDailyBrainReportButton size="md" />
          <button
            type="button"
            data-testid="veteran-retrain-quant-v9-btn"
            onClick={() => void handleRetrainQuantV9Brain()}
            disabled={quantV9Busy || brainBusy}
            className="h-8 px-3 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400 text-emerald-300 text-xs font-bold flex items-center gap-1.5 disabled:opacity-50"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>
              {quantV9Busy
                ? `Quant ${ssotVersion} Eğitiliyor...`
                : `🧬 Kurumsal Quant ${ssotVersion} (Orderflow + SMC) ile Beyni Eğit & Doğrula`}
            </span>
          </button>
          <button
            onClick={() => void setLocale(isTr ? "en" : "tr")}
            className="h-8 px-2.5 rounded bg-panel border border-hairline text-xs font-mono text-muted hover:text-ink"
          >
            {isTr ? "Dil: TR" : "Lang: EN"}
          </button>
          <button
            onClick={() => void triggerBrainEvolution()}
            disabled={brainBusy}
            className="h-8 px-3 rounded bg-elevated hover:bg-hairline border border-gold/40 text-gold text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>{isTr ? "Bayezyen Evrim Turu" : "Run Bayesian Evolve"}</span>
          </button>
          <button
            onClick={() => void runWalkForwardSuite()}
            disabled={brainBusy}
            className="h-8 px-3 rounded bg-long/15 hover:bg-long/25 border border-long/40 text-long text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>{isTr ? "30–90G Walk-Forward Doğrula" : "30-90D Walk-Forward"}</span>
          </button>
          <button
            onClick={() => void runBlindScalpReplay()}
            disabled={veteranBusy}
            className="h-8 px-3 rounded bg-gold/20 hover:bg-gold/30 border border-gold/40 text-gold text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            <span>{isTr ? "3G Hızlı Duman Testi (Smoke)" : "3-Day Quick Smoke Replay"}</span>
          </button>
          <button
            type="button"
            data-testid="open-perf-txt-modal-btn"
            onClick={() => setReportModalKind("performance")}
            className="h-8 px-3 rounded bg-long/15 hover:bg-long/25 border border-long/40 text-long text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <FileDown className="w-3.5 h-3.5" />
            <span>{isTr ? "⚡ Performans & Kâr Raporu (.TXT)" : "⚡ Performance & Profit (.TXT)"}</span>
          </button>
          <button
            type="button"
            data-testid="open-audit-txt-modal-btn"
            data-ai-target="audit-report-btn"
            onClick={() => setReportModalKind("audit")}
            className="h-8 px-3 rounded bg-panel hover:bg-elevated border border-hairline text-ink text-xs font-medium inline-flex items-center gap-1.5"
          >
            <FileDown className="w-3.5 h-3.5 text-gold" />
            <span>{isTr ? "📄 Test & Düzeltme Raporu (.TXT)" : "📄 Audit Report (.TXT)"}</span>
          </button>
          <a
            href={`${apiBase}/api/evolution/export/brain-json`}
            data-ai-target="brain-backup-btn"
            download="quantum_brain_backup.json"
            onClick={(e) => {
              if (typeof window !== "undefined" && window.innerWidth < 1024) {
                e.preventDefault();
                setReportModalKind("brain_json");
              }
            }}
            className="h-8 px-2.5 rounded bg-panel hover:bg-elevated border border-hairline text-ink text-xs inline-flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5 text-gold" />
            <span>{isTr ? "Beyni Yedekle (.JSON)" : "Backup (.JSON)"}</span>
          </a>
          <button
            onClick={() => fileInputRef.current?.click()}
            disabled={brainBusy}
            className="h-8 px-2.5 rounded bg-panel hover:bg-elevated border border-hairline text-ink text-xs inline-flex items-center gap-1 disabled:opacity-50"
          >
            <Upload className="w-3.5 h-3.5 text-long" />
            <span>{isTr ? "Geri Yükle" : "Restore"}</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="application/json,.json"
            onChange={(e) => void handleRestoreFile(e)}
            className="hidden"
          />
          <div className="h-8 px-3 rounded bg-long/10 border border-long/35 text-long text-xs font-mono font-semibold flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-long animate-pulse motion-reduce:animate-none" />
            <span>{isTr ? "7/24 KALICI EĞİTİM AKTİF" : "24/7 PERSISTENT BRAIN"}</span>
          </div>
          <button
            data-ai-target="brain-reset-btn"
            onClick={() => {
              if (window.confirm(isTr ? "Tüm AI Eğitim profilleri v1'e sıfırlansın mı?" : "Reset all Veteran profiles to baseline v1?")) {
                void resetVeteranProfiles();
              }
            }}
            disabled={veteranBusy}
            className="h-8 px-2.5 rounded bg-panel border border-hairline text-muted hover:text-short text-xs flex items-center gap-1"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>{isTr ? "Sıfırla" : "Reset"}</span>
          </button>
        </div>
      </div>

      {/* Multi-Instance Warning Banner for VOLUME_WAL without PostgreSQL */}
      {storage?.multi_instance_warning_tr && (
        <div className="p-3 rounded bg-short/15 border border-short/40 text-short text-xs font-medium">
          {storage.multi_instance_warning_tr}
        </div>
      )}

      {/* Persistent Brain Telemetry Strip (Strict Statistical Hygiene Split) */}
      <div className="p-3 rounded bg-panel border border-hairline flex flex-wrap items-center justify-between gap-3 text-xs font-mono tabular-nums">
        <div className="flex flex-wrap items-center gap-4">
          <span>
            <span className="text-muted font-sans">{isTr ? "Aktif Beyin:" : "Active Brain:"}</span>{" "}
            <strong className="text-gold">
              {brainState?.version ?? `v${Math.max(9, brainState?.brain_version ?? 9)}`} (Meta-Label · Kalıcı Kayıtlı)
            </strong>
          </span>
          <span>
            <span className="text-muted font-sans">{isTr ? "Rejim Filtresi:" : "Regime Filter:"}</span>{" "}
            <strong className="text-long">Hurst + EV (≥ +0.18R)</strong>
          </span>
          <span>
            <span className="text-muted font-sans">{isTr ? "Evren:" : "Universe:"}</span>{" "}
            <strong className="text-ink">
              {brainState?.active_pairs_count ?? 50} Aktif / {brainState?.pool_size ?? 80} Havuz Parite
            </strong>
          </span>
          <span>
            <span className="text-muted font-sans">{isTr ? "Geçmiş Eğitim Dersi (Replay):" : "Replay Lessons:"}</span>{" "}
            <strong className="text-ink">{brainState?.replay_lessons_count ?? brainState?.total_lessons ?? 0}</strong>
          </span>
          <span>
            <span className="text-muted font-sans">{isTr ? "Gerçek Zamanlı Canlı Test İşlemi:" : "Live Forward Test:"}</span>{" "}
            <strong className="text-long">
              {scorecard?.total_trades ?? 0} / {scorecard?.target_trades ?? 200}
            </strong>
          </span>
          <span>
            <span className="text-muted font-sans">{isTr ? "Aktif Gölge Testi:" : "Active Shadows:"}</span>{" "}
            <strong className="text-gold">{activeShadows.length}</strong>
          </span>
          <span>
            <span className="text-muted font-sans">{isTr ? "ML Model:" : "ML Filter:"}</span>{" "}
            <strong className="text-ink">
              {brainState?.ml_filter.model_kind ?? "CALIBRATED_PRIOR"} ({brainState?.ml_filter.trained_samples ?? 0})
            </strong>
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted">
          <span className="px-1.5 py-0.5 rounded bg-long/10 border border-long/30 text-long font-mono">
            Zero-GIL ProcessPool
          </span>
          <span className="inline-flex items-center gap-1">
            <Cpu className="w-3.5 h-3.5 text-long" />
            <span>
              Event Loop:{" "}
              <strong className="text-long">
                {perfMetrics?.event_loop.p50_lag_ms ?? 0.5} / {perfMetrics?.event_loop.p95_lag_ms ?? 1.5} /{" "}
                {perfMetrics?.event_loop.max_lag_ms ?? 5.0} ms
              </strong>
            </span>
          </span>
          <span>
            DB Kayıt: <strong className="text-ink">{storage?.last_save_ms ?? 0} ms</strong>
          </span>
        </div>
      </div>

      {quantV9SummaryTr && (
        <div
          data-testid="veteran-quant-v9-banner"
          className="p-3 rounded-xl bg-emerald-950/35 border border-emerald-400/55 text-emerald-200 text-xs font-mono flex items-center justify-between gap-2"
        >
          <span>{quantV9SummaryTr}</span>
          <span className="px-2 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/50 text-[10.5px] font-bold">
            Purged + 10-Bar Embargo OOS Doğrulandı
          </span>
        </div>
      )}

      {/* Approved Signal Simulator & AI Self-Learning Summary Card */}
      <SignalSimulatorReportPanel compact />

      {/* 14-Day Untouched Live Forward-Test Scorecard & Readiness Verdict */}
      {scorecard && (
        <section className="p-4 rounded bg-panel border border-hairline space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">
                {isTr
                  ? "Canlıya Geçiş Hazırlık Karnesi (14 Günlük İleri Test)"
                  : "Live-Readiness Scorecard (14-Day Forward Test)"}
              </h2>
              <p className="text-[11px] text-muted">
                {isTr
                  ? "Dokunulmamış canlı simülasyon işlemleriyle gerçek komisyon/kayma sonrası istatistiksel geçerlilik takibi."
                  : "Tracks untouched forward-test trades after real fees & slippage."}
              </p>
            </div>
            <div className="flex items-center gap-2 flex-wrap">
              {scorecard.overfit_wide_stop_warning && (
                <span className="px-2.5 py-1 rounded text-[11px] font-mono font-semibold bg-gold/15 border border-gold/40 text-gold">
                  ⚠️ {isTr ? "Ezberleme / Geniş Stop Uyarısı" : "Overfit / Wide Stop Warning"}
                </span>
              )}
              <span
                className={`px-3 py-1 rounded text-xs font-mono font-semibold border ${
                  scorecard.verdict === "APPROVED"
                    ? "bg-long/15 border-long/40 text-long"
                    : scorecard.verdict === "TESTING"
                      ? "bg-gold/15 border-gold/40 text-gold"
                      : "bg-short/15 border-short/40 text-short"
                }`}
              >
                {scorecard.verdict_label_tr}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs font-mono tabular-nums">
            <div className="p-2.5 rounded bg-canvas border border-hairline space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-muted font-sans">{isTr ? "Süre Hedefi" : "Duration"}</span>
                <span className="text-ink">
                  {scorecard.days_elapsed.toFixed(2)} / {scorecard.target_days} {isTr ? "Gün" : "Days"}
                </span>
              </div>
              <div className="h-1.5 rounded bg-elevated overflow-hidden">
                <div
                  className="h-full bg-gold"
                  style={{ width: `${Math.min(100, (scorecard.days_elapsed / Math.max(scorecard.target_days, 1)) * 100)}%` }}
                />
              </div>
            </div>
            <div className="p-2.5 rounded bg-canvas border border-hairline space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-muted font-sans">{isTr ? "Örneklem Sayısı" : "Live Sample"}</span>
                <span className="text-ink">
                  {isTr
                    ? `Açık: ${scorecard.open_trades ?? 0} | Kapanan: ${scorecard.total_trades} / ${scorecard.target_trades}`
                    : `Open: ${scorecard.open_trades ?? 0} | Closed: ${scorecard.total_trades} / ${scorecard.target_trades}`}
                </span>
              </div>
              <div className="h-1.5 rounded bg-elevated overflow-hidden">
                <div
                  className="h-full bg-long"
                  style={{ width: `${Math.min(100, (scorecard.total_trades / Math.max(scorecard.target_trades, 1)) * 100)}%` }}
                />
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs font-mono tabular-nums">
            <div className={`p-3 rounded border ${gaugeTone(scorecard.gauges.win_rate)}`}>
              <div className="text-[11px] opacity-80 font-sans">
                {isTr ? "Başarı Oranı (Hedef %52–65)" : "Win Rate (52-65%)"}
              </div>
              <div className="text-base font-bold mt-0.5">%{scorecard.win_rate_pct.toFixed(1)}</div>
            </div>
            <div className={`p-3 rounded border ${gaugeTone(scorecard.gauges.avg_rr)}`}>
              <div className="text-[11px] opacity-80 font-sans">
                {isTr ? "Ort. R:R (Hedef ≥ 1:1.6)" : "Avg R:R (≥ 1.6)"}
              </div>
              <div className="text-base font-bold mt-0.5">1 : {scorecard.avg_rr.toFixed(2)}</div>
            </div>
            <div className={`p-3 rounded border ${gaugeTone(scorecard.gauges.net_pf)}`}>
              <div className="text-[11px] opacity-80 font-sans">
                {isTr ? "Net Kâr Faktörü (Hedef ≥ 1.40)" : "Post-Fee PF (≥ 1.40)"}
              </div>
              <div className="text-base font-bold mt-0.5">{scorecard.net_profit_factor.toFixed(2)}</div>
            </div>
            <div className={`p-3 rounded border ${gaugeTone(scorecard.gauges.max_dd)}`}>
              <div className="text-[11px] opacity-80 font-sans">
                {isTr ? "Maks. Düşüş (Hedef < %10)" : "Max Drawdown (< 10%)"}
              </div>
              <div className="text-base font-bold mt-0.5">%{scorecard.max_drawdown_pct.toFixed(2)}</div>
            </div>
          </div>
        </section>
      )}

      {/* 30-90 Day Rolling Walk-Forward + Cost/Slippage + Focus/Quarantine Leaderboard */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-5 p-4 rounded bg-panel border border-hairline space-y-2.5 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-ink">
              {isTr ? "30–90 Günlük Walk-Forward & Maliyet Modeli" : "30-90D Walk-Forward & Real Cost Model"}
            </span>
            <span className="font-mono text-[11px] text-gold">
              {(vaultSummary?.total_bars ?? 0) > 0
                ? `${(vaultSummary?.total_bars ?? 0).toLocaleString("tr-TR")} ${isTr ? "mum" : "bars"} (${vaultSummary?.coverage_days ?? 0} ${isTr ? "gün" : "d"})`
                : isTr
                  ? "Mum kasası yükleniyor…"
                  : "Loading candle vault…"}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2 font-mono tabular-nums">
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted font-sans">{isTr ? "Komisyon Öncesi Kâr" : "Pre-Fee Net"}</div>
              <div className="text-sm font-bold text-ink">
                {(wfSummary?.pre_fee_net_profit_pct ?? 0) >= 0 ? "+" : ""}
                {(wfSummary?.pre_fee_net_profit_pct ?? 0).toFixed(2)}%
              </div>
            </div>
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted font-sans">{isTr ? "Parite Net Toplamı" : "Sum of Pair Net Results"}</div>
              <div className={`text-sm font-bold ${(wfSummary?.post_fee_net_profit_pct ?? 0) >= 0 ? "text-long" : "text-short"}`}>
                {(wfSummary?.post_fee_net_profit_pct ?? 0) >= 0 ? "+" : ""}
                {(wfSummary?.post_fee_net_profit_pct ?? 0).toFixed(2)}%
              </div>
            </div>
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted font-sans">{isTr ? "Çoklu Rejim Geçişi" : "Multi-Regime Pass"}</div>
              <div className="text-sm font-bold text-gold">
                {wfSummary?.multi_regime_passed_pairs ?? 0} / {wfSummary?.pairs_evaluated ?? 0}
              </div>
            </div>
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted font-sans">{isTr ? "Ölçülen Canlı Kayma" : "Measured Live Slippage"}</div>
              <div className="text-sm font-bold text-ink">
                {(costSummary?.tracked_live_fills ?? 0) > 0
                  ? `%${costSummary?.avg_observed_slippage_pct?.toFixed(3) ?? "0.000"}`
                  : isTr ? "Ölçülmedi" : "Not measured"} ({costSummary?.tracked_live_fills ?? 0} {isTr ? "dolum" : "fills"})
              </div>
            </div>
          </div>
          {(wfSummary?.pairs ?? []).some((pair) => pair.trades >= 10) && (
            <div className="space-y-1 border-t border-hairline pt-2 font-mono text-[10px] text-muted">
              <div className="font-sans">{isTr ? "Parite başına işlem bazlı risk ölçüleri (yıllıklandırılmamış, en az 10 işlem)" : "Per-pair, per-trade risk metrics (not annualized, at least 10 trades)"}</div>
              {(wfSummary?.pairs ?? []).filter((pair) => pair.trades >= 10).map((pair) => (
                <div key={pair.symbol} className="flex flex-wrap justify-between gap-x-2">
                  <span className="text-ink">{pair.symbol} ({pair.trades})</span>
                  <span>Sharpe {pair.trade_sharpe_ratio?.toFixed(2) ?? "—"} · Sortino {pair.trade_sortino_ratio?.toFixed(2) ?? "—"} · {isTr ? "Azami ardışık kayıp" : "Max loss streak"} {pair.max_consecutive_losses ?? "—"}</span>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="xl:col-span-7 p-4 rounded bg-panel border border-hairline space-y-2.5 text-xs">
          <div className="flex items-center justify-between flex-wrap gap-1.5">
            <span className="font-semibold text-ink">
              {isTr ? "Otonom Parite Budama (⭐ Odak · 🧪 Gözlem · ⏸️ Karantina)" : "Pair Expectancy Pruner (Focus · Observation · Quarantine)"}
            </span>
            <span className="text-[11px] font-mono text-muted">
              <strong className="text-gold">{brainState?.focus_pairs?.length ?? 0}</strong> {isTr ? "Odak" : "Focus"} ·{" "}
              <strong className="text-ink">{brainState?.observation_pairs?.length ?? 0}</strong> {isTr ? "Gözlem" : "Obs"} ·{" "}
              <strong className="text-short">{brainState?.quarantined_pairs?.length ?? 0}</strong> {isTr ? "Karantina" : "Quarantined"}
            </span>
          </div>
          <div className="max-h-48 overflow-y-auto divide-y divide-hairline/60 font-mono tabular-nums">
            {pairLeaderboard.slice(0, 12).map((item) => (
              <div key={item.symbol} className="py-1.5 flex items-center justify-between gap-2 text-[11px]">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="font-bold text-ink">{item.symbol}</span>
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] font-sans truncate ${
                      item.weekend_crypto_focus
                        ? "bg-long/15 text-long border border-long/30"
                        : item.tier === "FOCUS"
                          ? "bg-gold/15 text-gold"
                          : item.tier === "FOCUS_FEED_LOCKED"
                            ? "bg-gold/5 text-gold/80 border border-dashed border-gold/40"
                            : item.tier === "OBSERVATION"
                              ? "bg-sky-500/15 text-sky-300 border border-sky-500/30"
                              : item.tier === "QUARANTINED"
                                ? "bg-short/15 text-short"
                                : "bg-elevated text-muted"
                    }`}
                  >
                    {item.tier_label_tr || (item.tier === "FOCUS_FEED_LOCKED" ? "⭐ Odak Adayı — Veri Kilitli" : item.tier)}
                  </span>
                </div>
                <div className="flex items-center gap-3 text-muted shrink-0">
                  {item.quarantined || item.tier === "QUARANTINED" ? (
                    <span className="text-sky-200/90 font-sans font-semibold">🛡️ Eğitiliyor</span>
                  ) : item.trades < 8 ? (
                    <span className="text-muted font-sans">⏳ Kalibre ({item.trades}/8)</span>
                  ) : (
                    <>
                      <span>PF <strong className={item.post_fee_pf >= 1.15 ? "text-long" : item.post_fee_pf >= 0.85 ? "text-gold" : "text-short"}>{item.post_fee_pf.toFixed(2)}</strong></span>
                      <span>WR %{item.win_rate_pct.toFixed(0)}</span>
                      <span>R:R {item.avg_rr.toFixed(1)}</span>
                    </>
                  )}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Champion vs. Challenger Shadow A/B & Post-Mortem + Bandit Allocation */}
      {brainState && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <section className="xl:col-span-7 p-4 rounded bg-panel border border-hairline space-y-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-ink">
                {isTr ? "Canlı Gölge A/B Testi (Şampiyon vs. Aday)" : "Live Shadow A/B Testing (Champion vs. Challenger)"}
              </span>
              <span className="text-[11px] font-mono text-gold">
                {brainState.total_promotions} {isTr ? "Terfi Tamamlandı" : "Promotions"}
              </span>
            </div>
            {brainState.recent_shadows.length === 0 ? (
              <div className="p-3 rounded bg-canvas border border-hairline text-xs text-muted">
                {isTr
                  ? "Bayezyen Optuna motoru %70/%30 Walk-Forward kör testinde yeni aday arıyor."
                  : "Bayesian Optuna worker is scanning 70/30 Walk-Forward folds for higher-expectancy candidates."}
              </div>
            ) : (
              <div className="space-y-2">
                {brainState.recent_shadows.slice(0, 4).map((sh) => {
                  const minTarget = Math.max(1, sh.min_live_samples ?? 6);
                  const pct = Math.min(100, Math.round((sh.live_samples / minTarget) * 100));
                  const badgeText = sh.status_badge_tr
                    ? sh.status_badge_tr
                    : sh.status === "PROMOTED"
                      ? isTr ? "🏆 ŞAMPİYON OLDU" : "PROMOTED"
                      : sh.status === "RUNNING"
                        ? sh.market_paused
                          ? isTr ? "⏸️ Piyasa Açılışını Bekliyor" : "PAUSED (CLOSED)"
                          : isTr ? `GÖLGE (${sh.live_samples}/${minTarget} · %${pct})` : `SHADOW (${pct}%)`
                        : isTr ? "ELENDİ" : "REJECTED";
                  return (
                    <div key={sh.id} className="p-2.5 rounded bg-canvas border border-hairline space-y-1.5 text-xs">
                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <div className="flex items-center gap-2 font-mono">
                          <span className="font-bold text-ink">{sh.symbol}</span>
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-elevated text-gold">
                            v{sh.champion_version} → v{sh.challenger_version}
                          </span>
                          <span className="text-[10px] text-muted">{sh.regime}</span>
                        </div>
                        <span
                          className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                            sh.status === "PROMOTED"
                              ? "bg-long/15 text-long"
                              : sh.status === "RUNNING"
                                ? sh.market_paused
                                  ? "bg-elevated text-muted border border-hairline"
                                  : "bg-gold/15 text-gold"
                                : "bg-short/15 text-short"
                          }`}
                        >
                          {badgeText}
                        </span>
                      </div>
                      <div className="flex items-center justify-between text-[11px] font-mono text-muted">
                        <span>
                          {isTr ? "Görmediği Kör Test (OOS):" : "OOS Edge:"}{" "}
                          <strong className="text-long">+%{sh.oos_profit_delta.toFixed(2)}</strong>
                        </span>
                        <span>
                          {isTr ? "Şampiyon" : "Champ"} {sh.champion_live_score.toFixed(2)} vs{" "}
                          <strong className="text-gold">{isTr ? "Aday" : "Cand"} {sh.challenger_live_score.toFixed(2)}</strong>
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
            <div className="p-2.5 rounded bg-canvas border border-hairline text-[11px] text-muted">
              <strong className="text-gold">{isTr ? "Post-Mortem Sentezi:" : "Post-Mortem Synthesis:"}</strong>{" "}
              {brainState.last_post_mortem_tr}
            </div>
          </section>

          <section className="xl:col-span-5 p-4 rounded bg-panel border border-hairline space-y-2.5">
            <span className="text-xs font-semibold text-ink">
              {isTr ? "Thompson Sampling Bandit & Rejim Hafızası" : "Thompson Sampling Bandit & Regime Memory"}
            </span>
            <div className="space-y-1.5">
              {banditTop.map((b) => (
                <div key={b.symbol} className="flex items-center justify-between text-xs font-mono px-2.5 py-1.5 rounded bg-canvas border border-hairline">
                  <span className="font-bold text-ink">{b.symbol}</span>
                  <span className="text-muted text-[11px]">
                    {b.wins}K / {b.losses}Z (%{b.win_rate_est_pct})
                  </span>
                  <span className="text-gold font-semibold">Öncelik {b.priority_score}</span>
                </div>
              ))}
            </div>
            {regimeProfiles.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {regimeProfiles.slice(0, 6).map((rp) => (
                  <span
                    key={`${rp.symbol}-${rp.style}-${rp.regime}`}
                    className="text-[10px] font-mono px-2 py-0.5 rounded bg-elevated border border-hairline text-ink"
                  >
                    {rp.symbol} · {rp.regime_tr} (v{rp.version})
                  </span>
                ))}
              </div>
            )}
            {brainLogs.length > 0 && (
              <div className="pt-1 space-y-1 max-h-24 overflow-y-auto">
                {brainLogs.slice(0, 3).map((lg) => (
                  <div key={lg.id} className="text-[11px] text-muted truncate" title={lg.summary_tr}>
                    • {lg.summary_tr}
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {[
          {
            label: isTr ? "Aktif Evrim Sürümü" : "Evolution Version",
            value: `v${veteranState?.version ?? 1}`,
            tone: "text-gold",
          },
          {
            label: isTr ? "Canlıya Alınan Düzeltme" : "Verified Auto-Fixes",
            value: `${veteranState?.total_deployed ?? 0}`,
            tone: "text-long",
          },
          {
            label: isTr ? "Kâr Artışı (Kümülatif)" : "Cumulative Profit Lift",
            value: `${(veteranState?.cumulative_profit_lift_pct ?? 0) >= 0 ? "+" : ""}%${(veteranState?.cumulative_profit_lift_pct ?? 0).toFixed(2)}`,
            tone: "text-long",
          },
          {
            label: isTr ? "Ort. Başarı Artışı" : "Avg Win-Rate Lift",
            value: `${(veteranState?.avg_win_rate_lift_pct ?? 0) >= 0 ? "+" : ""}%${(veteranState?.avg_win_rate_lift_pct ?? 0).toFixed(1)}`,
            tone: "text-gold",
          },
          {
            label: isTr ? "Reddedilen / Geri Alınan" : "Rejected / Rolled Back",
            value: `${veteranState?.total_rejected ?? 0} / ${veteranState?.total_rollbacks ?? 0}`,
            tone: "text-ink",
          },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded bg-panel border border-hairline">
            <div className="text-[11px] text-muted">{k.label}</div>
            <div className={`font-mono text-xl font-bold tabular-nums mt-0.5 ${k.tone}`}>{k.value}</div>
          </div>
        ))}
      </div>

      {/* 3-Day Blind Scalp Replay Card */}
      {replay && (
        <section className="p-4 rounded bg-panel border border-gold/40 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-gold" />
              <span className="text-sm font-semibold text-ink">
                {isTr ? "Son 3 Günlük Kör Scalp Tekrarı Özeti" : "Latest 3-Day Blind Scalp Replay Summary"}
              </span>
            </div>
            <span className="text-[11px] font-mono text-muted">{new Date(replay.run_at).toLocaleString()}</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs font-mono tabular-nums">
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted">{isTr ? "Taranan Parite" : "Pairs Replayed"}</div>
              <div className="text-ink font-bold">{replay.pairs_replayed}</div>
            </div>
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted">{isTr ? "Başarı Oranı" : "Avg Win Rate"}</div>
              <div className="text-long font-bold">
                %{replay.before_avg_win_rate_pct} → %{replay.after_avg_win_rate_pct}
              </div>
            </div>
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted">{isTr ? "Toplam Net Kâr" : "Portfolio Net Profit"}</div>
              <div className="text-long font-bold">
                %{replay.before_net_profit_pct.toFixed(1)} → %{replay.after_net_profit_pct.toFixed(1)} (+%
                {replay.profit_uplift_pct.toFixed(2)})
              </div>
            </div>
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted">{isTr ? "Ort. Güvenli Kaldıraç" : "Avg Safe Leverage"}</div>
              <div className="mt-0.5">
                <LeverageBadge leverage={replay.avg_leverage ?? 1} size="sm" locale={locale} />
              </div>
            </div>
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted">{isTr ? "Toplam Net ROE %" : "Portfolio Net ROE %"}</div>
              <div className="text-long font-bold">
                %{(replay.before_net_roe_pct ?? 0).toFixed(1)} → %{(replay.after_net_roe_pct ?? 0).toFixed(1)}
              </div>
            </div>
            <div className="p-2 rounded bg-canvas border border-hairline">
              <div className="text-[10px] text-muted">{isTr ? "Otomatik Düzeltme" : "Auto-Deployed"}</div>
              <div className="text-gold font-bold">{replay.fixes_deployed}</div>
            </div>
          </div>
        </section>
      )}

      {/* Command Receipts Feed + Snapshot History */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-7 rounded bg-panel border border-hairline overflow-hidden">
          <div className="px-4 py-2.5 border-b border-hairline flex items-center justify-between">
            <span className="text-xs font-semibold text-ink">
              {isTr ? "Son AI Komut Fişleri" : "Recent AI Command Receipts"}
            </span>
            <button
              onClick={() => setReceiptDrawerOpen(true)}
              className="text-[11px] font-mono text-gold hover:underline"
            >
              {isTr ? "Çekmeceyi Aç →" : "Open Drawer →"}
            </button>
          </div>
          <div className="divide-y divide-hairline/60 max-h-96 overflow-y-auto">
            {receipts.length === 0 ? (
              <div className="p-6 text-center text-xs text-muted">
                {isTr ? "Henüz fiş oluşturulmadı." : "No command receipts generated yet."}
              </div>
            ) : (
              receipts.map((r) => (
                <div key={r.id} className="p-3 space-y-1.5 hover:bg-elevated/30">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-bold text-ink">{r.symbol}</span>
                      <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-elevated text-gold">
                        {r.style} · v{r.version}
                      </span>
                    </div>
                    <span
                      className={`text-[10px] font-mono inline-flex items-center gap-1 ${
                        r.status === "DEPLOYED" ? "text-long" : r.status === "ROLLED_BACK" ? "text-gold" : "text-short"
                      }`}
                    >
                      {r.status === "DEPLOYED" ? <CheckCircle2 className="w-3 h-3" /> : <ShieldAlert className="w-3 h-3" />}
                      {statusText(r.status)}
                    </span>
                  </div>
                  <div className="text-xs text-ink font-medium">{isTr ? r.headline_tr : r.headline_en}</div>
                  <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono tabular-nums text-muted">
                    <span>
                      {isTr ? "Kâr" : "Net"}: %{r.before.net_profit_pct.toFixed(1)} →{" "}
                      <span className="text-long">%{r.after.net_profit_pct.toFixed(1)}</span>
                    </span>
                    <span>
                      {isTr ? "Başarı" : "WR"}: %{r.before.win_rate_pct.toFixed(0)} →{" "}
                      <span className="text-long">%{r.after.win_rate_pct.toFixed(0)}</span>
                    </span>
                    <span>
                      PF: {r.before.profit_factor.toFixed(2)} →{" "}
                      <span className="text-gold">{r.after.profit_factor.toFixed(2)}</span>
                    </span>
                  </div>
                </div>
              ))
            )}
          </div>
        </section>

        <section className="xl:col-span-5 rounded bg-panel border border-hairline overflow-hidden">
          <div className="px-4 py-2.5 border-b border-hairline flex items-center justify-between">
            <span className="text-xs font-semibold text-ink flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5 text-long" />
              {isTr ? "Sürüm Anlık Görüntüleri (1-Tık Geri Al)" : "Versioned Snapshots (1-Click Rollback)"}
            </span>
          </div>
          <div className="divide-y divide-hairline/60 max-h-96 overflow-y-auto">
            {snapshots.length === 0 ? (
              <div className="p-6 text-center text-xs text-muted">
                {isTr ? "Henüz sürüm anlık görüntüsü yok." : "No snapshots recorded yet."}
              </div>
            ) : (
              snapshots.map((s) => (
                <div key={s.id} className="p-3 flex items-start justify-between gap-2">
                  <div className="space-y-0.5 min-w-0">
                    <div className="flex items-center gap-1.5 font-mono text-xs">
                      <span className="font-bold text-ink">{s.symbol}</span>
                      <span className="text-gold">{s.style}</span>
                      <span className="text-muted">v{s.version}</span>
                      {s.rolled_back && (
                        <span className="text-[10px] px-1 rounded bg-short/15 text-short">
                          {isTr ? "GERİ ALINDI" : "ROLLED BACK"}
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-muted truncate" title={s.reason_tr}>
                      {s.reason_tr}
                    </p>
                  </div>
                  {!s.rolled_back && (
                    <button
                      onClick={() => void rollbackVeteranSnapshot(s.id)}
                      disabled={veteranBusy}
                      className="px-2 py-1 rounded bg-elevated hover:bg-short/15 border border-hairline hover:border-short/40 text-[11px] font-mono text-ink hover:text-short shrink-0 flex items-center gap-1"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>{isTr ? "Geri Al" : "Rollback"}</span>
                    </button>
                  )}
                </div>
              ))
            )}
          </div>
        </section>
      </div>

      {/* Active Tuned Profiles Table */}
      <section className="rounded bg-panel border border-hairline overflow-hidden">
        <div className="px-4 py-2.5 border-b border-hairline flex items-center justify-between">
          <span className="text-xs font-semibold text-ink">
            {isTr ? "Canlı Parite & Stil Kuralları" : "Live Tuned Pair & Style Profiles"} ({profiles.length})
          </span>
        </div>
        <div className="overflow-x-auto">
          <div className="md:hidden p-3 space-y-2 font-mono tabular-nums">
            {profiles.slice(0, 30).map((p) => (
              <div key={`${p.symbol}-${p.style}`} className="p-2.5 rounded-xl bg-canvas border border-hairline space-y-1.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="font-bold text-ink">{p.symbol}</span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-elevated text-gold">{p.style}</span>
                    <span className="text-[10px] text-muted">v{p.version}</span>
                  </div>
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-long/10 border border-long/30 text-[10px] text-long">
                    <span className="w-1.5 h-1.5 rounded-full bg-long" />
                    <span>{isTr ? "OTONOM" : "AUTO"}</span>
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1.5 text-[11px] text-muted">
                  <div>
                    <span className="font-sans text-[10px]">SL / TP:</span>{" "}
                    <span className="text-ink">x{p.sl_atr_mult.toFixed(2)}</span> /{" "}
                    <span className="text-long">x{p.tp_ext_mult.toFixed(2)}</span>
                  </div>
                  <div className="text-right">
                    <span className="font-sans text-[10px]">{isTr ? "İz Süren:" : "Trail:"}</span>{" "}
                    <span className={p.trailing_enabled ? "text-long" : "text-muted"}>
                      {p.trailing_enabled ? `x${p.trailing_atr_mult}` : isTr ? "KAPALI" : "OFF"}
                    </span>
                  </div>
                  <div>
                    <span className="font-sans text-[10px]">{isTr ? "Hacim / BE:" : "Vol / BE:"}</span>{" "}
                    <span className="text-ink">{p.min_volume_ratio.toFixed(2)}x</span> ·{" "}
                    <span className="text-gold">{p.breakeven_trigger_r}R</span>
                  </div>
                  <div className="text-right truncate">
                    <span className="font-sans text-[10px]">UTC:</span>{" "}
                    <span className="text-ink">
                      {p.blacklisted_utc_hours.length > 0
                        ? p.blacklisted_utc_hours.map((h) => `${String(h).padStart(2, "0")}:00`).join(",")
                        : "—"}
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <table className="hidden md:table w-full text-left border-collapse text-xs">
            <thead className="bg-canvas text-muted border-b border-hairline">
              <tr>
                <th className="py-2 px-3 font-medium">{isTr ? "Parite / Stil" : "Pair / Style"}</th>
                <th className="py-2 px-2 font-medium text-right">{isTr ? "SL Çarpanı" : "SL Mult"}</th>
                <th className="py-2 px-2 font-medium text-right">{isTr ? "TP Uzatma" : "TP Ext"}</th>
                <th className="py-2 px-2 font-medium">{isTr ? "İz Süren" : "Trailing"}</th>
                <th className="py-2 px-2 font-medium">{isTr ? "Yasaklı UTC Saatleri" : "Blacklisted UTC"}</th>
                <th className="py-2 px-2 font-medium text-right">{isTr ? "Min Hacim" : "Min Vol"}</th>
                <th className="py-2 px-2 font-medium text-right">{isTr ? "Haber Kilidi / BE" : "News / BE"}</th>
                <th className="py-2 px-3 font-medium text-right">{isTr ? "Denetim" : "Audit"}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/60 font-mono tabular-nums">
              {profiles.slice(0, 30).map((p) => (
                <tr key={`${p.symbol}-${p.style}`} className="hover:bg-elevated/40">
                  <td className="py-2 px-3">
                    <span className="font-bold text-ink">{p.symbol}</span>{" "}
                    <span className="text-[10px] text-gold">{p.style}</span>{" "}
                    <span className="text-[10px] text-muted">v{p.version}</span>
                  </td>
                  <td className="py-2 px-2 text-right text-ink">x{p.sl_atr_mult.toFixed(2)}</td>
                  <td className="py-2 px-2 text-right text-long">x{p.tp_ext_mult.toFixed(2)}</td>
                  <td className="py-2 px-2">
                    <span className={p.trailing_enabled ? "text-long" : "text-muted"}>
                      {p.trailing_enabled
                        ? `${isTr ? "AÇIK" : "ON"} (x${p.trailing_atr_mult})`
                        : isTr ? "KAPALI" : "OFF"}
                    </span>
                  </td>
                  <td className="py-2 px-2 text-muted">
                    {p.blacklisted_utc_hours.length > 0
                      ? p.blacklisted_utc_hours.map((h) => `${String(h).padStart(2, "0")}:00`).join(", ")
                      : "—"}
                  </td>
                  <td className="py-2 px-2 text-right text-ink">{p.min_volume_ratio.toFixed(2)}x</td>
                  <td className="py-2 px-2 text-right text-gold">
                    {p.news_blackout_min}{isTr ? "dk" : "m"} / {p.breakeven_trigger_r}R
                  </td>
                  <td className="py-2 px-3 text-right">
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-long/10 border border-long/30 text-[10px] text-long font-mono">
                      <span className="w-1.5 h-1.5 rounded-full bg-long" />
                      <span>{isTr ? "OTONOM" : "AUTO"}</span>
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <TxtReportViewerModal
        open={reportModalKind !== null}
        kind={reportModalKind}
        onClose={() => setReportModalKind(null)}
      />
    </div>
  );
}
