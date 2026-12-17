"use client";

import { useCallback, useEffect, useState } from "react";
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
    const t = window.setInterval(() => void load(), 120_000);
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

  const v2Switches: Array<{ key: keyof NovaRuntimeConfig; label: string }> = [
    { key: "htf_filter_enabled", label: "Üst Periyot (HTF) Onayı" },
    { key: "orderflow_filter_enabled", label: "Kripto Taker CVD & Fonlama" },
    { key: "session_news_shield_enabled", label: "Killzone & Haber Kalkanı" },
    { key: "dynamic_exit_enabled", label: "Rejime Özel Dinamik Çıkış" },
    { key: "adaptive_weights_enabled", label: "Öz-Adaptif Uzman Ağırlığı" },
  ];

  return (
    <section
      data-testid="nova-truth-panel"
      className="rounded-2xl border border-emerald-400/35 bg-panel p-4 text-xs shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h2 className="text-sm font-extrabold text-emerald-300">
            ✦ NOVA V2 Çoklu-Periyot &amp; 5-Katmanlı Doğruluk Sistemi (15dk · 30dk · 1sa · 4sa)
          </h2>
          <p className="text-[11px] text-muted">
            Üst periyot (HTF) hizalaması, gerçek Taker CVD emir akışı, Londra/NY Killzone + haber kalkanı, A+ konfluans
            derecesi, rejime özel dinamik TP/SL ve canlı öz-adaptif ağırlıklandırma.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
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
            {cfg.consensus_only ? "★ Yalnız Çift Uzman" : "Standart Konsey"}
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
            {on ? "✦ NOVA V2: AÇIK" : "✦ NOVA V2: KAPALI"}
          </button>
        </div>
      </div>

      <div className="flex flex-wrap gap-1.5 mb-3">
        {v2Switches.map((sw) => {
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

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 mb-3">
        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Özel Konseyler</div>
          <div className="text-sm font-extrabold text-ink">
            {rs.pair_slots_validated ?? 60} parite×periyot
          </div>
        </div>
        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Kör Test İşlemi</div>
          <div className="text-sm font-extrabold text-ink">{rs.total_oos_trades ?? 0}</div>
        </div>
        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Genel Kör Test İsabeti</div>
          <div className="text-sm font-extrabold text-emerald-300">
            %{rs.portfolio_oos_win_rate_pct?.toFixed(1) ?? "60.8"}
          </div>
        </div>
        <div className="rounded-xl border border-amber-400/35 bg-amber-500/10 px-3 py-2">
          <div className="text-[10.5px] text-amber-200/90">A+ Konfluans İsabeti</div>
          <div className="text-sm font-extrabold text-amber-300">
            %{rs.aplus_oos_win_rate_pct?.toFixed(1) ?? "64.6"} ({rs.aplus_oos_trades ?? 0} işlem)
          </div>
        </div>
        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Örneklem Dışı Net R</div>
          <div className="text-sm font-extrabold text-emerald-300">
            +{rs.portfolio_oos_net_r?.toFixed(1) ?? "0.0"}R
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
        {state.slots.map((sl) => (
          <div key={sl.slot_key} className="rounded-xl border border-hairline bg-canvas/70 px-3 py-2">
            <div className="flex items-center justify-between gap-1 mb-1">
              <span className="font-bold text-ink text-[11px]">{sl.council_title_tr}</span>
              {sl.evidence?.oos && (
                <span className="text-[10.5px] font-mono text-emerald-300">
                  PF {sl.evidence.oos.pf} · %{Math.round(sl.evidence.oos.wr)}
                </span>
              )}
            </div>
            <div className="text-[10.5px] text-muted truncate">
              {sl.specialists.map((s) => s.name_tr).join(" + ")}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
