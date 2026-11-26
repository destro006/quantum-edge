"use client";

import { useEffect, useRef } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  BrainCircuit,
  CheckCircle2,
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
      restoreBrainJson: s.restoreBrainJson,
      runBlindScalpReplay: s.runBlindScalpReplay,
      rollbackVeteranSnapshot: s.rollbackVeteranSnapshot,
      resetVeteranProfiles: s.resetVeteranProfiles,
      setReceiptDrawerOpen: s.setReceiptDrawerOpen,
      showToast: s.showToast,
    }))
  );

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const apiBase = getApiBase();

  useEffect(() => {
    void fetchBrainState();
    void fetchPerfMetrics();
    const id = setInterval(() => {
      void fetchPerfMetrics();
    }, 15000);
    return () => clearInterval(id);
  }, [fetchBrainState, fetchPerfMetrics]);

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
    <div className="flex-1 overflow-y-auto p-5 space-y-5 bg-canvas">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <BrainCircuit className="w-5 h-5 text-gold" />
            <h1 className="text-lg font-semibold text-ink">
              {isTr
                ? "AI Eğitim & Kalıcı Öz-Evrim — 24/7 Kurumsal Beyin"
                : "Veteran Market Master — Persistent 24/7 Quant Brain"}
            </h1>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-gold/15 border border-gold/40 text-gold">
              Beyin v{brainState?.brain_version ?? veteranState?.version ?? 1}
            </span>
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

        <div className="flex flex-wrap items-center gap-2">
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
            onClick={() => void runBlindScalpReplay()}
            disabled={veteranBusy}
            className="h-8 px-3 rounded bg-gold/20 hover:bg-gold/30 border border-gold/40 text-gold text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            <span>{isTr ? "3 Günlük Kör Scalp Tekrarı" : "3-Day Blind Scalp Replay"}</span>
          </button>
          <a
            href={`${apiBase}/api/audit/performance-report.txt`}
            download="QUANTUM_EDGE_PERFORMANS_VE_KAR_RAPORU.txt"
            className="h-8 px-3 rounded bg-long/15 hover:bg-long/25 border border-long/40 text-long text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <FileDown className="w-3.5 h-3.5" />
            <span>{isTr ? "⚡ Performans & Kâr Raporu (.TXT İndir)" : "⚡ Performance & Profit (.TXT)"}</span>
          </a>
          <a
            href={`${apiBase}/api/audit/report.txt`}
            download="QUANTUM_EDGE_TEST_VE_DUZELTME_RAPORU.txt"
            className="h-8 px-3 rounded bg-panel hover:bg-elevated border border-hairline text-ink text-xs font-medium inline-flex items-center gap-1.5"
          >
            <FileDown className="w-3.5 h-3.5 text-gold" />
            <span>{isTr ? "📄 Test & Düzeltme Raporu (.TXT İndir)" : "📄 Audit Report (.TXT)"}</span>
          </a>
          <a
            href={`${apiBase}/api/brain/backup`}
            download="quantum_brain_backup.json"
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

      {/* Persistent Brain Telemetry Strip */}
      <div className="p-3 rounded bg-panel border border-hairline flex flex-wrap items-center justify-between gap-3 text-xs font-mono tabular-nums">
        <div className="flex flex-wrap items-center gap-4">
          <span>
            <span className="text-muted font-sans">{isTr ? "Aktif Beyin:" : "Active Brain:"}</span>{" "}
            <strong className="text-gold">v{brainState?.brain_version ?? 1} (Kalıcı Kayıtlı)</strong>
          </span>
          <span>
            <span className="text-muted font-sans">{isTr ? "Öğrenilen İşlem:" : "Lessons:"}</span>{" "}
            <strong className="text-ink">{brainState?.total_lessons ?? 0}</strong>
          </span>
          <span>
            <span className="text-muted font-sans">{isTr ? "Aktif Gölge Testi:" : "Active Shadows:"}</span>{" "}
            <strong className="text-long">{activeShadows.length}</strong>
          </span>
          <span>
            <span className="text-muted font-sans">{isTr ? "ML Model:" : "ML Filter:"}</span>{" "}
            <strong className="text-ink">
              {brainState?.ml_filter.model_kind ?? "CALIBRATED_PRIOR"} ({brainState?.ml_filter.trained_samples ?? 0})
            </strong>
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-4 text-[11px] text-muted">
          <span className="inline-flex items-center gap-1">
            <Cpu className="w-3.5 h-3.5 text-long" />
            <span>
              Event Loop: <strong className="text-long">{perfMetrics?.event_loop.p50_lag_ms ?? 0.5} ms</strong>
            </span>
          </span>
          <span>
            DB Kayıt: <strong className="text-ink">{storage?.last_save_ms ?? 0} ms</strong>
          </span>
        </div>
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
                  const pct = Math.min(100, Math.round((sh.live_samples / 3) * 100));
                  return (
                    <div key={sh.id} className="p-2.5 rounded bg-canvas border border-hairline space-y-1.5 text-xs">
                      <div className="flex items-center justify-between gap-2">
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
                                ? "bg-gold/15 text-gold"
                                : "bg-short/15 text-short"
                          }`}
                        >
                          {sh.status === "PROMOTED"
                            ? isTr ? "ŞAMPİYON OLDU" : "PROMOTED"
                            : sh.status === "RUNNING"
                              ? isTr ? `GÖLGE (%${pct})` : `SHADOW (${pct}%)`
                              : isTr ? "ELENDİ" : "REJECTED"}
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
          <table className="w-full text-left border-collapse text-xs">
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
    </div>
  );
}
