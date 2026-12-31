"use client";

import { useCallback, useEffect, useState } from "react";
import { NovaDailyBrainReportButton } from "@/components/NovaDailyBrainReportModal";
import { novaApi, type NovaRuntimeConfig, type NovaStateResponse } from "@/lib/novaApi";

export function NovaTruthPanel({ onConfigChanged }: { onConfigChanged?: () => void }) {
  const [state, setState] = useState<NovaStateResponse | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await novaApi.getState();
      setState(res);
    } catch {
      /* ignore transient fetch errors */
    }
  }, []);

  useEffect(() => {
    void load();
    const t = window.setInterval(() => void load(), 60_000);
    return () => window.clearInterval(t);
  }, [load]);

  const patchCfg = async (patch: Partial<NovaRuntimeConfig>) => {
    if (!state || busy) return;
    setBusy(true);
    try {
      await novaApi.updateConfig(patch);
      await load();
      onConfigChanged?.();
    } finally {
      setBusy(false);
    }
  };

  if (!state) return null;
  const rs = state.research_summary;
  const cfg = state.config;
  const on = cfg.enabled;
  const pl = state.paper_learning;
  const fw = state.forward_stats;

  const v5Switches: Array<{ key: keyof NovaRuntimeConfig; label: string }> = [
    { key: "htf_filter_enabled", label: "Yapısal Rejim & Üst Dalga Onayı" },
    { key: "orderflow_filter_enabled", label: "Kripto Sektör & Taker CVD" },
    { key: "session_news_shield_enabled", label: "XAUUSD Likidite Seansı & Haber Kalkanı" },
    { key: "dynamic_exit_enabled", label: "AI Dinamik Kâr Kilidi Çıkışı" },
    { key: "adaptive_weights_enabled", label: "MAE/MFE Öz-Öğrenen Motor Rotasyonu" },
  ];

  const hasPairSlots = typeof rs.pair_slots_validated === "number" && Number.isFinite(rs.pair_slots_validated);
  const hasResearchTrades = typeof rs.total_oos_trades === "number" && rs.total_oos_trades > 0;
  const hasResearchWr =
    hasResearchTrades &&
    typeof rs.portfolio_oos_win_rate_pct === "number" &&
    Number.isFinite(rs.portfolio_oos_win_rate_pct);
  const hasForwardTrades = Boolean(fw && fw.count > 0);
  const hasPaperOutcomes = Boolean(pl && pl.total_paper_outcomes > 0);

  return (
    <section
      data-testid="nova-truth-panel"
      className="rounded-2xl border border-emerald-400/35 bg-panel p-4 text-xs shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-extrabold text-emerald-300">
              ✦ NOVA Bağımsız Çoklu Periyot &amp; Öz-Öğrenen Yapay Zekâ Konseyi (1dk · 5dk · 10dk · 15dk · 30dk · 1sa · 4sa)
            </h2>
            <span className="rounded-md border border-emerald-400/40 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-200">
              {state.engine_version || "Sürüm: Bilinmiyor"}
            </span>
          </div>
          <p className="mt-0.5 text-[11px] text-muted leading-relaxed">
            10dk kapılaması olmadan her periyodu kendi mikro-yapısıyla çalıştıran çift yönlü konsey (3 asil + 3 yedek
            motor/yön); XAUUSD likidite/iğne avı profili, İlk 10 Kripto sektör rejimi ve kapanan /test kağıt işlemlerinden
            nedensel öğrenen MAE/MFE yapay zekâ beyni içerir.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <NovaDailyBrainReportButton size="sm" />
          <button
            type="button"
            disabled={busy}
            onClick={() => void patchCfg({ aplus_only: !cfg.aplus_only })}
            className={`rounded-xl border px-2.5 py-1.5 text-[11px] font-bold transition-colors ${
              cfg.aplus_only
                ? "border-amber-400/70 bg-amber-500/20 text-amber-200"
                : "border-hairline bg-elevated text-muted hover:text-ink"
            }`}
          >
            {cfg.aplus_only ? "★ Yalnız A+ Konfluans" : "Tümü (A+ ve A)"}
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void patchCfg({ consensus_only: !cfg.consensus_only })}
            className={`rounded-xl border px-2.5 py-1.5 text-[11px] font-bold transition-colors ${
              cfg.consensus_only
                ? "border-sky-400/60 bg-sky-500/15 text-sky-200"
                : "border-hairline bg-elevated text-muted hover:text-ink"
            }`}
          >
            {cfg.consensus_only ? "★ Yalnız Çoklu Uzman" : "Standart Konsey"}
          </button>
          <button
            type="button"
            data-testid="nova-panel-master-switch"
            disabled={busy}
            onClick={() => void patchCfg({ enabled: !cfg.enabled })}
            className={`rounded-xl border px-3 py-1.5 text-[11px] font-extrabold transition-colors ${
              on
                ? "border-emerald-400/70 bg-emerald-500/20 text-emerald-200"
                : "border-hairline bg-elevated text-muted hover:text-ink"
            }`}
          >
            {on ? "✦ NOVA: AÇIK" : "✦ NOVA: KAPALI"}
          </button>
        </div>
      </div>

      <div className="flex flex-wrap gap-1.5 mb-3">
        {v5Switches.map((sw) => {
          const active = Boolean(cfg[sw.key]);
          return (
            <button
              key={sw.key}
              type="button"
              disabled={busy}
              onClick={() => void patchCfg({ [sw.key]: !active })}
              className={`rounded-lg border px-2.5 py-1 text-[10.5px] font-semibold transition-colors ${
                active
                  ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200"
                  : "border-hairline bg-canvas text-muted"
              }`}
            >
              {sw.label}: {active ? "AÇIK" : "KAPALI"}
            </button>
          );
        })}
      </div>

      {/* Zero static fallback numbers: every card displays measured data or explicit "Veri Yok" */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2 mb-3">
        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Kayıtlı Konsey Yuvası</div>
          <div className="mt-0.5 text-sm font-extrabold text-ink">
            {hasPairSlots ? `${rs.pair_slots_validated} parite×periyot` : "Veri Yok"}
          </div>
        </div>

        <div className="rounded-xl border border-emerald-400/30 bg-emerald-500/10 px-3 py-2">
          <div className="text-[10.5px] text-emerald-200/90">/test Kağıt İşlem Öğrenimi</div>
          <div className="mt-0.5 text-sm font-extrabold text-emerald-200">
            {hasPaperOutcomes && pl
              ? `${pl.total_paper_outcomes} işlem · ${pl.net_r >= 0 ? "+" : ""}${pl.net_r.toFixed(2)}R`
              : "Veri Yok (0 işlem)"}
          </div>
        </div>

        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Canlı İleriye Dönük Defter</div>
          <div className="mt-0.5 text-sm font-extrabold text-ink">
            {hasForwardTrades
              ? `${fw.count} işlem · %${fw.win_rate_pct.toFixed(1)}`
              : `Veri Yok (${fw?.open_count ?? 0} açık)`}
          </div>
        </div>

        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Adaptif Ağırlık Örneklemi</div>
          <div className="mt-0.5 text-sm font-extrabold text-ink">
            {state.adaptive_summary
              ? `${state.adaptive_summary.paper_outcomes_sampled ?? 0} kağıt + ${
                  state.adaptive_summary.ledger_outcomes_sampled ?? state.adaptive_summary.total_resolved_sampled ?? 0
                } sinyal`
              : "Veri Yok"}
          </div>
        </div>

        <div className="rounded-xl border border-amber-400/30 bg-amber-500/10 px-3 py-2">
          <div className="text-[10.5px] text-amber-200/90">Kayıtlı Araştırma Özeti (Geçmiş)</div>
          <div className="mt-0.5 text-sm font-extrabold text-amber-200">
            {hasResearchWr
              ? `%${rs.portfolio_oos_win_rate_pct!.toFixed(1)} (${rs.total_oos_trades} sinyal)`
              : "Veri Yok"}
          </div>
        </div>
      </div>

      {state.ai_postmortems && state.ai_postmortems.length > 0 && (
        <div className="mb-3 rounded-xl border border-sky-400/35 bg-sky-950/20 p-3 space-y-1.5">
          <div className="font-bold text-sky-300 text-[11.5px]">
            🧠 Son Yapay Zekâ Başarısız Sinyal Otopsileri &amp; Dinamik Çözümler (Teşhis Özeti)
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {state.ai_postmortems.slice(0, 4).map((pm) => (
              <div key={pm.slot_key} className="rounded-lg border border-hairline bg-canvas/75 p-2 text-[10.5px]">
                <div className="flex flex-wrap items-center justify-between gap-1 font-bold text-ink mb-0.5">
                  <span>
                    {pm.symbol} · {pm.timeframe}
                  </span>
                  <span className="text-sky-300">{pm.dominant_pathology_tr}</span>
                </div>
                <div className="text-muted leading-snug break-words">{pm.ai_diagnosis_tr}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
        {state.slots.map((sl) => (
          <div key={sl.slot_key} className="rounded-xl border border-hairline bg-canvas/70 px-3 py-2">
            <div className="flex flex-wrap items-center justify-between gap-1 mb-1">
              <span className="font-bold text-ink text-[11px] break-words">{sl.council_title_tr}</span>
              {sl.evidence?.oos && typeof sl.evidence.oos.pf === "number" ? (
                <span className="text-[10px] font-mono text-emerald-300 whitespace-nowrap">
                  PF {sl.evidence.oos.pf} · %{Math.round(sl.evidence.oos.wr)} ({sl.evidence.oos.n} işlem)
                </span>
              ) : (
                <span className="text-[10px] font-mono text-muted">Kanıt: Veri Yok</span>
              )}
            </div>
            <div className="flex flex-wrap gap-1 mt-1">
              {sl.specialists.map((s, idx) => (
                <span
                  key={`${sl.slot_key}-${s.family}-${idx}`}
                  className="inline-flex items-center rounded border border-hairline bg-elevated/60 px-1.5 py-0.5 text-[10px] text-muted break-words"
                >
                  {s.name_tr}
                  {typeof s.adaptive_weight === "number" ? ` (${s.adaptive_weight.toFixed(2)}x)` : ""}
                </span>
              ))}
            </div>
          </div>
        ))}
      </div>

      <p className="mt-2.5 text-[10.5px] text-muted leading-relaxed">
        Şeffaflık Notu: Araştırma özetleri geçmiş mum verisi üzerindeki sinyalleri yansıtır; canlı ileriye dönük sinyal
        defteri ve kapanan /test kağıt işlem sonuçları ayrı sayaçlarda izlenir. Geçmiş veya simüle metrikler gelecekteki
        kârlılık garantisi değildir.
      </p>
    </section>
  );
}
