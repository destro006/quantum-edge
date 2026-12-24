"use client";

import { useState } from "react";
import { novaApi, type NovaSelfHealSeries, type NovaSelfHealSnapshot } from "@/lib/novaApi";

const ENGINE_TR: Record<string, string> = {
  MOMENTUM_IMPULSE: "Momentum / İtki",
  LIQUIDITY_SWEEP_REVERSAL: "Likidite Süpürme Dönüşü",
  MICRO_BREAKOUT: "Mikro Yapı Kırılımı",
  MEAN_REVERSION_PULLBACK: "Ortalamaya Dönüş / Geri Çekilme",
};
const MODE_TR: Record<string, string> = {
  MARKET: "piyasa",
  WICK_RETEST: "fitil testi",
  BODY_CLOSE_CONFIRM: "kapanış onayı",
};
const FAST_TFS = ["1m", "5m", "10m", "15m", "30m"];
const TF_TR: Record<string, string> = { "1m": "1dk", "5m": "5dk", "10m": "10dk", "15m": "15dk", "30m": "30dk", "1h": "1sa", "4h": "4sa" };

function fmtTs(ts?: number | null): string {
  if (!ts) return "—";
  return new Date(ts * 1000).toLocaleString("tr-TR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
}

function WeightBars({ weights, modes }: { weights: Record<string, number>; modes: Record<string, string> }) {
  return (
    <div className="space-y-0.5">
      {Object.keys(ENGINE_TR).map((e) => {
        const w = Number(weights?.[e] ?? 0);
        return (
          <div key={e} className="flex items-center gap-1.5">
            <span className="w-[118px] shrink-0 truncate text-ink/85">{ENGINE_TR[e]}</span>
            <span className="relative h-1.5 flex-1 rounded bg-hairline/60">
              <span className="absolute inset-y-0 left-0 rounded bg-violet-400/80" style={{ width: `${Math.min(100, w * 100)}%` }} />
            </span>
            <span className="w-[30px] text-right font-mono">{Math.round(w * 100)}%</span>
            <span className="w-[62px] truncate text-[9.5px] text-muted">{MODE_TR[modes?.[e]] ?? modes?.[e] ?? ""}</span>
          </div>
        );
      })}
    </div>
  );
}

export function NovaSelfHealingCard({ series }: { series: NovaSelfHealSeries }) {
  const [snap, setSnap] = useState<NovaSelfHealSnapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const c = series.counters;
  const pm = series.last_postmortem;
  const val = series.last_validation;
  const brain = snap?.brains.find((b) => b.brain_key === series.brain_key);

  const loadAll = async () => {
    setBusy(true);
    setErr(null);
    try {
      setSnap(await novaApi.getSelfHealing(series.brain_key));
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Yüklenemedi");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div data-testid="nova-self-healing-card" className="mb-2 rounded-lg border border-violet-400/40 bg-violet-950/20 p-2.5 text-[10.5px] space-y-1.5">
      <div className="flex items-center justify-between gap-1.5">
        <span className="font-extrabold text-violet-300">🧬 Öz-İyileşen Parite Beyni</span>
        <span className="text-[9.5px] text-muted">{series.brain_label_tr}</span>
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-ink/90">
        <span>
          <span className="text-muted">Rejim:</span> <b>{series.regime_tr}</b>
        </span>
        <span>
          <span className="text-muted">Faz:</span> <b>{series.phase_tr}</b>
        </span>
        {c && (
          <span data-testid="nova-self-healing-counters">
            <span className="text-muted">Analiz:</span> {c.analyzed + c.no_fix} · <span className="text-emerald-300">terfi {c.promoted}</span> ·{" "}
            <span className="text-rose-300">ret {c.rejected}</span>
          </span>
        )}
      </div>
      <WeightBars weights={series.weights} modes={series.entry_modes} />
      <div className="pt-1 border-t border-hairline/70 space-y-0.5 text-[10px]">
        <div>
          <span className="font-semibold text-ink/85">Son kayıp kök nedeni:</span>{" "}
          {pm ? (
            <>
              {pm.root_cause_tr} · {pm.symbol} {pm.direction === "BUY" ? "AL" : "SAT"} · {fmtTs(pm.resolved_ts)}
              {pm.stage === "PROVISIONAL" ? " (ön analiz)" : ""}
            </>
          ) : (
            <span className="text-muted">henüz stop olmadı / ölçülüyor</span>
          )}
        </div>
        <div>
          <span className="font-semibold text-ink/85">Uygulanan düzeltme:</span>{" "}
          {series.last_fix ? (
            <>
              {series.last_fix.description_tr} <span className="text-muted">(#{series.last_fix.checkpoint_id} · {fmtTs(series.last_fix.ts)})</span>
            </>
          ) : (
            <span className="text-muted">kör testi geçen düzeltme yok</span>
          )}
        </div>
        <div data-testid="nova-self-healing-validation">
          <span className="font-semibold text-ink/85">Kör doğrulama:</span>{" "}
          {val ? (
            <>
              <span className={val.passed ? "text-emerald-300" : "text-rose-300"}>{val.passed ? "geçti" : "reddedildi"}</span>
              {val.baseline && val.candidate && (
                <span className="text-muted">
                  {" "}
                  · n {val.baseline.count}→{val.candidate.count} · net R {val.baseline.net_r}→{val.candidate.net_r}
                </span>
              )}
              {!val.passed && val.reasons_tr?.length ? <span className="text-muted"> · {val.reasons_tr[0]}</span> : null}
            </>
          ) : (
            <span className="text-muted">bekliyor</span>
          )}
        </div>
      </div>
      <button
        type="button"
        data-testid="nova-self-healing-all-tfs-btn"
        disabled={busy}
        onClick={() => void loadAll()}
        className="rounded border border-violet-400/45 bg-violet-500/15 px-2 py-0.5 text-[10px] font-bold text-violet-200 hover:bg-violet-500/30"
      >
        {busy ? "Yükleniyor..." : "1dk / 5dk / 10dk ağırlıklarını göster"}
      </button>
      {err && <div className="text-rose-300">{err}</div>}
      {brain && (
        <div className="space-y-1.5" data-testid="nova-self-healing-all-tfs">
          {FAST_TFS.filter((t) => brain.timeframes[t]).map((t) => {
            const v = brain.timeframes[t];
            return (
              <div key={t} className="rounded border border-hairline/70 p-1.5">
                <div className="mb-0.5 font-semibold text-ink/90">
                  {TF_TR[t]} · {v.regime_tr} · {v.phase_tr} · checkpoint {v.checkpoints}
                </div>
                <WeightBars weights={v.active_weights} modes={v.active_entry_modes} />
              </div>
            );
          })}
          {Object.keys(brain.root_cause_counts || {}).length > 0 && (
            <div className="text-[10px] text-muted">
              Kök neden dağılımı:{" "}
              {Object.entries(brain.root_cause_counts)
                .sort((x, y) => y[1] - x[1])
                .map(([k, n]) => `${k} ${n}`)
                .join(" · ")}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
