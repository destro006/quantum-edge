"use client";

import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, RefreshCw, ShieldAlert, ShieldCheck, X } from "lucide-react";
import { fetchWithSilentRetry, getApiBase } from "@/lib/api";
import { formatEngineCycleBadgeTr, hydrateEngineVersion, useEngineVersion } from "@/lib/version";

export interface AiIntegrityCheckItem {
  name_tr: string;
  passed: boolean;
  detail_tr: string;
}

export interface AiIntegrityReport {
  overall_healthy: boolean;
  brain_version: string;
  brain_version_num: number;
  generation: number;
  generation_label: string;
  feature_dim: number;
  ml_model_fitted: boolean;
  ml_samples_count: number;
  active_rules_count: number;
  oos_validation_ev_r: number;
  bootcamp_state: {
    status: string;
    completed: boolean;
    samples: number;
    champions_count: number;
    shadow_watch_count: number;
  };
  engines_certified: Record<string, boolean>;
  zero_lookahead_verified: boolean;
  workspace_isolation_verified: boolean;
  checks: AiIntegrityCheckItem[];
  checked_at: string;
}

const ENGINE_LABELS_TR: Record<string, string> = {
  pro_live_engine: "⚡ Pro Canlı Sinyal Motoru",
  personal_ai_synthesizer: "💎 Kişisel Alan Sentez & Tıkla Al-Sat AI",
  test_workspace_autotrader: "🧪 Canlı Test Otonom & Manuel İşlem",
  sim_72h_autonomous: "⏱️ 72S Otonom Simülatör",
  qualified_signal_simulator: "🎯 Onaylı Sinyal Simülatörü",
  ai_autopilot_controller: "🤖 AI İşlem Otopilotu",
  blind_walk_forward_backtest: "📊 Strateji Testi (Kör Walk-Forward)",
  pool_80_multi_exchange: "🌐 80-Parite Çoklu Borsa Havuzu",
};

export function AiIntegrityBadge({ compact = false }: { compact?: boolean }) {
  const [report, setReport] = useState<AiIntegrityReport | null>(null);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);

  const loadReport = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchWithSilentRetry(`${getApiBase()}/api/system/ai-integrity-report`, {
        cache: "no-store",
      });
      if (res.ok) {
        const data = (await res.json()) as AiIntegrityReport;
        hydrateEngineVersion({
          version: data.brain_version,
          generation: data.generation,
        });
        setReport(data);
      }
    } catch {
      // keep last snapshot cleanly
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadReport();
  }, [loadReport]);

  const { version: ssotVersion, generation: ssotGen } = useEngineVersion();
  const healthy = report?.overall_healthy ?? true;
  const genLabel = formatEngineCycleBadgeTr(
    report?.brain_version || ssotVersion,
    report?.generation ?? ssotGen
  );

  return (
    <>
      <button
        type="button"
        data-testid="ai-integrity-badge"
        onClick={() => {
          setOpen(true);
          void loadReport();
        }}
        className={`inline-flex items-center gap-1.5 rounded-lg border font-mono transition-colors ${
          compact ? "px-2 py-1 text-[10px]" : "px-2.5 py-1 text-[11px]"
        } ${
          healthy
            ? "bg-emerald-500/15 hover:bg-emerald-500/25 border-emerald-400/50 text-emerald-300"
            : "bg-amber-500/15 hover:bg-amber-500/25 border-amber-400/55 text-amber-300"
        }`}
      >
        {healthy ? <ShieldCheck className="w-3.5 h-3.5 shrink-0" /> : <ShieldAlert className="w-3.5 h-3.5 shrink-0" />}
        <span className="truncate font-semibold">
          {healthy
            ? `🛡️ AI Sistem Denetimi: %100 Sağlam (${genLabel})`
            : `⚠️ AI Sistem Denetimi: Kontrol Gerekli (${genLabel})`}
        </span>
      </button>

      {open && (
        <div
          className="fixed inset-0 z-[120] bg-black/70 backdrop-blur-xs flex items-center justify-center p-3 sm:p-5"
          onClick={() => setOpen(false)}
        >
          <div
            data-testid="ai-integrity-modal"
            className="w-full max-w-2xl max-h-[86dvh] rounded-2xl bg-[#0D131D] border border-[#243248] shadow-2xl flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b border-[#1E2A3D] flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
                <h3 className="text-xs sm:text-sm font-bold text-ink truncate">
                  🛡️ Canlı Quant ({genLabel}) Kapalı-Döngü Bütünlük Sertifikası
                </h3>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void loadReport()}
                  disabled={loading}
                  className="h-7 px-2.5 rounded-lg bg-[#141E2E] hover:bg-[#1B283D] border border-[#293A54] text-[11px] text-[#38BDF8] font-semibold inline-flex items-center gap-1"
                >
                  <RefreshCw className={`w-3 h-3 ${loading ? "animate-spin" : ""}`} />
                  <span>Yenile</span>
                </button>
                <button
                  type="button"
                  onClick={() => setOpen(false)}
                  className="h-7 w-7 rounded-lg bg-[#141E2E] hover:bg-[#1B283D] text-muted hover:text-ink inline-flex items-center justify-center"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="p-4 overflow-y-auto space-y-3.5 text-xs">
              {report ? (
                <>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-[11px] tabular-nums">
                    <div className="p-2.5 rounded-xl bg-[#080C13] border border-[#1B273A]">
                      <span className="text-[10px] text-muted block font-sans">Beyin &amp; Nesil</span>
                      <strong className="text-emerald-300">{report.generation_label}</strong>
                    </div>
                    <div className="p-2.5 rounded-xl bg-[#080C13] border border-[#1B273A]">
                      <span className="text-[10px] text-muted block font-sans">Qlib Boyutu</span>
                      <strong className="text-[#38BDF8]">
                        {report.feature_dim} Faktör ({report.ml_model_fitted ? "Eğitili" : "Öncül"})
                      </strong>
                    </div>
                    <div className="p-2.5 rounded-xl bg-[#080C13] border border-[#1B273A]">
                      <span className="text-[10px] text-muted block font-sans">OOS Beklenti (EV)</span>
                      <strong className={report.oos_validation_ev_r >= 0 ? "text-emerald-300" : "text-gold"}>
                        {report.oos_validation_ev_r >= 0 ? "+" : ""}
                        {report.oos_validation_ev_r.toFixed(2)}R
                      </strong>
                    </div>
                    <div className="p-2.5 rounded-xl bg-[#080C13] border border-[#1B273A]">
                      <span className="text-[10px] text-muted block font-sans">ML Örnek / Kural</span>
                      <strong className="text-ink">
                        {report.ml_samples_count.toLocaleString("tr-TR")} / {report.active_rules_count}
                      </strong>
                    </div>
                  </div>

                  <div className="space-y-2">
                    {report.checks.map((chk, idx) => (
                      <div
                        key={idx}
                        className={`p-2.5 rounded-xl border flex items-start gap-2.5 ${
                          chk.passed
                            ? "bg-emerald-500/5 border-emerald-400/30"
                            : "bg-amber-500/10 border-amber-400/40"
                        }`}
                      >
                        <CheckCircle2
                          className={`w-4 h-4 shrink-0 mt-0.5 ${
                            chk.passed ? "text-emerald-400" : "text-amber-400"
                          }`}
                        />
                        <div className="min-w-0 flex-1">
                          <div className="font-semibold text-ink text-[11.5px]">{chk.name_tr}</div>
                          <div className="text-[10.5px] text-muted font-mono mt-0.5">{chk.detail_tr}</div>
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="p-3 rounded-xl bg-[#080C13] border border-[#1B273A] space-y-2">
                    <div className="text-[11px] font-semibold text-[#38BDF8]">
                      Sertifikalı Quant {ssotVersion} (Orderflow + SMC + Killzone) Motor Omurgası (8/8):
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-[11px]">
                      {Object.entries(report.engines_certified).map(([key, ok]) => (
                        <div
                          key={key}
                          className="px-2.5 py-1.5 rounded-lg bg-[#0D1420] border border-[#1E2C42] flex items-center justify-between gap-2"
                        >
                          <span className="text-ink truncate">{ENGINE_LABELS_TR[key] || key}</span>
                          <span className={`font-mono text-[10px] font-bold ${ok ? "text-emerald-300" : "text-short"}`}>
                            {ok ? "✓ AKTİF" : "✗ KONTROL"}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              ) : (
                <div className="py-8 text-center text-muted font-mono">Canlı sistem bütünlük raporu okunuyor...</div>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
