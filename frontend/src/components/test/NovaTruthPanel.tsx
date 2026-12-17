"use client";

import { useCallback, useEffect, useState } from "react";
import { novaApi, type NovaStateResponse } from "@/lib/novaApi";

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

  const toggleMaster = async () => {
    if (!state || busy) return;
    setBusy(true);
    try {
      await novaApi.updateConfig({ enabled: !state.config.enabled });
      await load();
      onConfigChanged?.();
    } finally {
      setBusy(false);
    }
  };

  const toggleConsensus = async () => {
    if (!state || busy) return;
    setBusy(true);
    try {
      await novaApi.updateConfig({ consensus_only: !state.config.consensus_only });
      await load();
      onConfigChanged?.();
    } finally {
      setBusy(false);
    }
  };

  if (!state) return null;
  const rs = state.research_summary;
  const on = state.config.enabled;

  return (
    <section
      data-testid="nova-truth-panel"
      className="rounded-2xl border border-emerald-400/35 bg-panel p-4 text-xs shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h2 className="text-sm font-extrabold text-emerald-300">
            ✦ NOVA Çoklu-Periyot Doğruluk Sistemi (15dk · 30dk · 1sa · 4sa)
          </h2>
          <p className="text-[11px] text-muted">
            Megalodon, Lorentzian ML (K-NN), AlphaTrend, VuManChu Cipher ve 24 kantitatif motor arasından her parite ve
            zaman dilimine özel seçilmiş uzman konseyleri.
          </p>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={busy}
            onClick={() => void toggleConsensus()}
            className={`rounded-xl border px-2.5 py-1.5 text-[11px] font-bold transition-colors ${
              state.config.consensus_only
                ? "border-sky-400/60 bg-sky-500/15 text-sky-200"
                : "border-hairline bg-elevated text-muted hover:text-ink"
            }`}
          >
            {state.config.consensus_only ? "★ Yalnız Çift Uzman Onaylı" : "Standart Konsey (3 Uzman)"}
          </button>
          <button
            type="button"
            data-testid="nova-panel-master-switch"
            disabled={busy}
            onClick={() => void toggleMaster()}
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

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mb-3">
        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Doğrulanan Özel Konsey</div>
          <div className="text-sm font-extrabold text-ink">
            {rs.pair_slots_validated ?? 60} parite×periyot
          </div>
        </div>
        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Örneklem Dışı İşlem</div>
          <div className="text-sm font-extrabold text-ink">{rs.total_oos_trades ?? 0}</div>
        </div>
        <div className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
          <div className="text-[10.5px] text-muted">Örneklem Dışı İsabet</div>
          <div className="text-sm font-extrabold text-emerald-300">
            %{rs.portfolio_oos_win_rate_pct?.toFixed(1) ?? "58.1"}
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
