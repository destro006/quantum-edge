"use client";

import { useCallback, useEffect, useState } from "react";
import { chartDeepApi, type EvoTable, type EvolutionReport } from "@/lib/chartDeepApi";

/**
 * AI Strategy Evolution Center: the evidence behind the live strategy, kept apart by kind
 * (historical backtest, untouched holdout, paper trading, live money) plus the deterministic risk controls.
 * Every number comes from the audit file or the trade database; nothing is generated in the browser.
 */
const NAMES: Record<string, string> = {
  CHAMPION: "HARMAN 15 motor (denetimdeki şampiyon)",
  C1_HARMAN14: "HARMAN 14 motor → yeni şampiyon",
  C2_FIFO: "Tüm motorlar sırayla",
  C3_ST_ONLY: "Yalnız Supertrend 4s",
  C4_EQUAL_VOTE: "Eşit ağırlıklı oylama",
  C5_WALKFWD: "Yıllık yeniden ağırlıklandırma",
};
const VERDICT_TR: Record<string, string> = {
  PASS: "GEÇTİ",
  PARTIAL_PASS: "KISMEN GEÇTİ",
  FAIL: "KALDI",
  INSUFFICIENT_EVIDENCE: "KANIT YETERSİZ",
};

function Tag({ kind }: { kind: "HISTORICAL" | "HOLDOUT" | "PAPER" | "LIVE" }) {
  const m = {
    HISTORICAL: ["Geçmiş test", "bg-elevated text-muted"],
    HOLDOUT: ["Son test · 2021–23 dokunulmamış", "bg-sky-500/15 text-sky-300"],
    PAPER: ["Kağıt işlem · sanal para", "bg-amber-500/15 text-amber-300"],
    LIVE: ["Gerçek para", "bg-short/15 text-short"],
  }[kind];
  return <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${m[1]}`}>{m[0]}</span>;
}

function f(v: number | null | undefined, d = 2): string {
  return v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(d).replace(".", ",");
}

function Row({ name, t, best }: { name: string; t: EvoTable; best: boolean }) {
  const h = t.holdout;
  const r = t.recent;
  return (
    <tr className={`border-t border-hairline ${best ? "text-violet-200" : "text-ink"}`}>
      <td className="py-1 pr-2">{NAMES[name] ?? name}</td>
      <td className="py-1 text-right font-mono">{f(h.pf)}</td>
      <td className="py-1 text-right font-mono">{h.win != null ? `%${f(h.win, 0)}` : "—"}</td>
      <td className={`py-1 text-right font-mono ${(h.net_r ?? 0) >= 0 ? "text-long" : "text-short"}`}>{h.net_r != null ? `${h.net_r >= 0 ? "+" : ""}${f(h.net_r, 0)}R` : "—"}</td>
      <td className="py-1 text-right font-mono text-muted">{h.max_dd != null ? `${f(h.max_dd, 0)}R` : "—"}</td>
      <td className="py-1 text-right font-mono">{f(r.pf)}</td>
      <td className="py-1 text-right font-mono text-muted">{f(r.per_day, 1)}</td>
    </tr>
  );
}

export function EvolutionCenter({ busy, onPatch }: { busy: boolean; onPatch: (p: Record<string, unknown>) => void }) {
  const [rep, setRep] = useState<EvolutionReport | null>(null);
  const [err, setErr] = useState(false);
  const [confirm, setConfirm] = useState<null | "stop" | "reset">(null);

  const load = useCallback(async () => {
    try {
      setRep(await chartDeepApi.getEvolutionReport());
      setErr(false);
    } catch {
      setErr(true);
    }
  }, []);

  useEffect(() => {
    void load();
    const id = window.setInterval(() => void load(), 60_000);
    return () => window.clearInterval(id);
  }, [load]);

  if (err && !rep) {
    return (
      <section className="rounded-2xl border border-hairline bg-panel p-4 text-xs text-muted">AI Strategy Evolution Center: rapor alınamadı; yeniden denenecek.</section>
    );
  }
  if (!rep) return null;
  const a = rep.historical_and_holdout ?? {};
  const dec = a.decision;
  const core = a.core ?? {};
  const st = a.stats ?? {};
  const risk = rep.risk;
  const act = (kind: "stop" | "reset") => {
    if (confirm !== kind) {
      setConfirm(kind);
      return;
    }
    setConfirm(null);
    if (kind === "stop") onPatch({ risk_suspended: !risk.suspended });
    else onPatch({ risk_peak_reset_at: new Date().toISOString() });
    window.setTimeout(() => void load(), 1500);
  };

  return (
    <section data-testid="evolution-center" className="rounded-2xl border border-hairline bg-panel p-4 text-xs">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h2 className="text-sm font-semibold text-ink">AI Strategy Evolution Center</h2>
        {dec && (
          <span data-testid="evolution-verdict" className="rounded-full bg-violet-500/15 px-2 py-0.5 text-[10.5px] font-semibold text-violet-200">
            Karar: {VERDICT_TR[dec.verdict] ?? dec.verdict} · {dec.date}
          </span>
        )}
        <span className={`rounded-full px-2 py-0.5 text-[10.5px] font-semibold ${rep.live_money.enabled ? "bg-short/20 text-short" : "bg-long/10 text-long"}`}>
          Gerçek para: {rep.live_money.enabled ? "AÇIK" : "KAPALI"}
        </span>
      </div>
      <p className="mb-3 text-[11px] text-muted">
        Şampiyon: <b className="text-ink">{rep.champion.name} · {rep.champion.engines} motor</b>
        {dec ? ` (${dec.champion_before} → ${dec.champion_after})` : ""} · {rep.champion.extra_pairs} ek parite. Rakipler aynı veri, aynı maliyet ve
        aynı tek-pozisyon kuralıyla karşılaştırıldı; kabul eşikleri sonuçtan önce yazıldı.
      </p>

      {/* 1. Champion vs challengers */}
      <div className="mb-1 flex flex-wrap items-center gap-1.5">
        <span className="font-semibold text-ink">Şampiyon ve rakipler</span>
        <Tag kind="HOLDOUT" />
        <Tag kind="HISTORICAL" />
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[560px]">
          <thead>
            <tr className="text-muted">
              <th className="pb-1 text-left font-normal">9 ana parite</th>
              <th className="pb-1 text-right font-normal">PF 21–23</th>
              <th className="pb-1 text-right font-normal">İsabet</th>
              <th className="pb-1 text-right font-normal">Net</th>
              <th className="pb-1 text-right font-normal">Düşüş</th>
              <th className="pb-1 text-right font-normal">PF 24–26</th>
              <th className="pb-1 text-right font-normal">İşlem/gün</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(core).map(([k, t]) => (
              <Row key={k} name={k} t={t} best={k === "C1_HARMAN14"} />
            ))}
          </tbody>
        </table>
      </div>

      {/* 2. Statistics */}
      <div className="mt-3 grid gap-2 sm:grid-cols-2">
        <div className="rounded-xl bg-elevated/40 p-2">
          <div className="mb-1 font-semibold text-ink">İstatistiksel güven <Tag kind="HISTORICAL" /></div>
          <ul className="space-y-0.5 text-[11px] text-muted">
            <li>
              Deflated Sharpe ({(a.n_trials ?? 0).toLocaleString("tr-TR")} deneme düzeltmeli): <b className="text-ink">{f(st.dsr?.dsr)}</b> — eşik 0,95;{" "}
              {(st.dsr?.dsr ?? 0) >= 0.95 ? "anlamlı" : "istatistiksel olarak kanıtlanmadı"}
            </li>
            <li>
              Aşırı uyum olasılığı (PBO, harman tasarımları): <b className="text-ink">{f(st.pbo_designs?.pbo)}</b> — 0,5 altı iyi
            </li>
            <li>
              İşlem başı beklenen R, %95 aralık: son test {st.exp_r_ci_holdout ? `${f(st.exp_r_ci_holdout[0], 3)} … ${f(st.exp_r_ci_holdout[1], 3)}` : "—"}, 2024–26{" "}
              {st.exp_r_ci_recent ? `${f(st.exp_r_ci_recent[0], 3)} … ${f(st.exp_r_ci_recent[1], 3)}` : "—"}
            </li>
            <li>
              Monte Carlo düşüş (son test, işlem sırası karıştırıldı): medyan {f(st.mc_dd_holdout?.p50, 0)}R, %95 {f(st.mc_dd_holdout?.p95, 0)}R
            </li>
            <li>
              Maliyet stresi: 1,5× PF {f(st.cost_stress?.["1.5"]?.pf)} · 2× PF {f(st.cost_stress?.["2.0"]?.pf)}
            </li>
          </ul>
        </div>

        {/* 3. Paper + risk */}
        <div className="rounded-xl bg-elevated/40 p-2">
          <div className="mb-1 font-semibold text-ink">
            Otonom işlemci <Tag kind="PAPER" />
          </div>
          <ul className="space-y-0.5 text-[11px] text-muted">
            <li>
              Durum: <b className="text-ink">{rep.paper.running ? "çalışıyor" : "durdu"}</b> · motorlar {rep.paper.engine_setting} · açık pozisyon {rep.paper.open_positions}
            </li>
            <li>
              HARMAN kağıt işlemleri: {rep.paper.harman.count} işlem
              {rep.paper.harman.count > 0
                ? ` · %${f(rep.paper.harman.win_rate_pct, 0)} isabet · ${rep.paper.harman.net_usd >= 0 ? "+" : ""}${f(rep.paper.harman.net_usd)}$`
                : " (henüz kapanan yok)"}
            </li>
            <li>
              Fable: {rep.fable.mode} · {rep.fable.api_key_present ? "anahtar var" : "anahtar yok, HARMAN karar veriyor"}
            </li>
          </ul>
          <div className="mt-2 mb-1 font-semibold text-ink">Risk kalkanı (deterministik, yapay zekâ geçersiz kılamaz)</div>
          <ul className="space-y-0.5 text-[11px] text-muted" data-testid="risk-status">
            <li>
              Bugün: {f(risk.daily_realised_usd)}$ / sınır {f(risk.daily_limit_usd)}$ · düşüş {f(risk.drawdown_usd)}$ / sınır {f(risk.drawdown_limit_usd)}$
            </li>
            <li>
              Açık kripto: AL {risk.open_long_crypto} · SAT {risk.open_short_crypto} (aynı yönde en çok {risk.max_same_side_crypto})
            </li>
          </ul>
          <div className="mt-2 flex flex-wrap gap-1.5">
            <button
              type="button"
              data-testid="risk-kill-switch"
              disabled={busy}
              onClick={() => act("stop")}
              className={`rounded-lg px-2.5 py-1 font-semibold ${risk.suspended ? "bg-long/15 text-long" : "bg-short/15 text-short"}`}
            >
              {confirm === "stop" ? "Emin misin? Tekrar dokun" : risk.suspended ? "Otonom girişleri yeniden aç" : "Acil durdur (yeni giriş yok)"}
            </button>
            <button
              type="button"
              data-testid="risk-reset-drawdown"
              disabled={busy}
              onClick={() => act("reset")}
              className="rounded-lg bg-elevated px-2.5 py-1 text-muted hover:text-ink"
              title="Düşüş sayacını şimdiden başlatır; düşüş sınırı yüzünden duran girişleri açar."
            >
              {confirm === "reset" ? "Emin misin? Tekrar dokun" : "Düşüş sayacını sıfırla"}
            </button>
          </div>
          {risk.suspended && <p className="mt-1 text-[11px] text-short">Otonom girişler durduruldu. Açık pozisyonlar planlarına göre yönetilmeye devam eder.</p>}
        </div>
      </div>

      {/* 3b. NFI weighted-confluence challenger (forward, never trades) */}
      {rep.nfi_challenger?.verdict && (
        <div data-testid="nfi-challenger" className="mt-3 rounded-xl bg-elevated/40 p-2 text-[11px] text-muted">
          <div className="mb-1 flex flex-wrap items-center gap-1.5 font-semibold text-ink">
            NFI ağırlıklı puan rakibi <Tag kind="PAPER" />
            <span className={`rounded px-1.5 py-0.5 text-[10px] ${
              rep.nfi_challenger.verdict === "PROMOTE" ? "bg-long/15 text-long" : rep.nfi_challenger.verdict === "REJECT" ? "bg-short/15 text-short" : "bg-amber-500/15 text-amber-300"
            }`}>
              {rep.nfi_challenger.verdict === "PROMOTE" ? "Terfi önerilir" : rep.nfi_challenger.verdict === "REJECT" ? "Reddedildi" : `Ölçülüyor (${rep.nfi_challenger.extra_only?.count ?? 0}/${rep.nfi_challenger.min_extra ?? 100} ek aday · ${f(rep.nfi_challenger.days ?? 0, 0)}/${rep.nfi_challenger.min_days ?? 30} gün)`}
            </span>
          </div>
          <div>{rep.nfi_challenger.rule_tr}. İşlem açmaz; her NFI adayı canlıda kaydedilip sonucu ölçülür. {rep.nfi_challenger.evidence_tr}</div>
          <div>
            Mevcut sistem: {rep.nfi_challenger.current?.count ?? 0} aday · PF {f(rep.nfi_challenger.current?.pf ?? null)} · Rakip toplam: {rep.nfi_challenger.challenger?.count ?? 0} aday · PF {f(rep.nfi_challenger.challenger?.pf ?? null)} · yalnız rakibin açtıkları:{" "}
            {rep.nfi_challenger.extra_only?.count ?? 0} aday · isabet %{f(rep.nfi_challenger.extra_only?.win_rate_pct ?? null, 0)} · PF {f(rep.nfi_challenger.extra_only?.pf ?? null)}
          </div>
        </div>
      )}

      {/* 4. Decision log */}
      {dec && (
        <details className="mt-3" open>
          <summary className="cursor-pointer font-semibold text-ink">Karar kaydı: neyi aldık, neyi reddettik</summary>
          <div className="mt-1 grid gap-2 sm:grid-cols-3">
            <div>
              <div className="text-[11px] font-semibold text-long">Entegre edildi</div>
              <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-muted">{dec.integrated_tr.map((x) => <li key={x}>{x}</li>)}</ul>
            </div>
            <div>
              <div className="text-[11px] font-semibold text-short">Reddedildi</div>
              <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-muted">{dec.rejected_tr.map((x) => <li key={x}>{x}</li>)}</ul>
            </div>
            <div>
              <div className="text-[11px] font-semibold text-amber-300">Kanıt yetersiz, izleniyor</div>
              <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-muted">{dec.insufficient_tr.map((x) => <li key={x}>{x}</li>)}</ul>
            </div>
          </div>
        </details>
      )}
      <p className="mt-2 text-[10.5px] text-muted">
        Geçmiş test ve son test sonuçları backtesttir; kağıt işlemler canlı fiyatla ama sanal parayla yapılır. Gerçek para emirleri kapalıdır ve
        açılması sahibin açık onayını (ALLOW_LIVE_BROKER_ORDERS) gerektirir.
      </p>
    </section>
  );
}
