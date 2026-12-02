"use client";

import { useEffect, useState } from "react";
import { chartDeepApi, type MetaShadowReport, type ShadowStats } from "@/lib/chartDeepApi";

/**
 * Shadow engine report: every NFI candidate is scored by the meta-label model, but only recorded —
 * it never opens a trade. Compares the live guards, what the shadow model would take, and what the guards blocked.
 */
const GUARD_TR: Record<string, string> = {
  DUMP: "Dip satış kalkanı",
  PUMP: "Pump kalkanı",
  CHOP: "Ölü bant",
  FEE: "Komisyon",
  COOLDOWN: "Bekleme",
  RETIRED: "Emekli (L1)",
};

function Row({ label, s, tone }: { label: string; s?: ShadowStats; tone?: string }) {
  const net = s?.net_r ?? 0;
  return (
    <tr className="border-t border-hairline">
      <td className={`py-1 pr-2 ${tone ?? "text-ink"}`}>{label}</td>
      <td className="py-1 text-right font-mono text-ink">{s?.count ?? 0}</td>
      <td className="py-1 text-right font-mono text-ink">{s?.win_rate_pct != null ? `%${s.win_rate_pct.toFixed(0)}` : "—"}</td>
      <td className={`py-1 text-right font-mono ${net >= 0 ? "text-long" : "text-short"}`}>
        {s?.count ? `${net >= 0 ? "+" : ""}${net.toFixed(1)}R` : "—"}
      </td>
      <td className="py-1 text-right font-mono text-muted">{s?.pf != null ? s.pf.toFixed(2) : "—"}</td>
    </tr>
  );
}

export function MetaShadowPanel() {
  const [rep, setRep] = useState<MetaShadowReport | null>(null);
  const [xau, setXau] = useState<MetaShadowReport | null>(null);
  const [err, setErr] = useState(false);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const [a, b] = await Promise.all([chartDeepApi.getMetaShadowReport(), chartDeepApi.getMetaShadowReport("XAUUSD")]);
        if (!alive) return;
        setRep(a);
        setXau(b);
        setErr(false);
      } catch {
        if (alive) setErr(true);
      }
    };
    void load();
    const id = window.setInterval(() => void load(), 120_000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, []);

  const xauDump = xau?.eliminated_by_guard?.XAUUSD?.DUMP;
  const guards = rep ? Object.entries(rep.eliminated_by_guard ?? {}) : [];

  return (
    <section data-testid="meta-shadow-panel" className="rounded-2xl border border-hairline bg-panel p-4 text-xs">
      <h2 className="mb-1 text-sm font-semibold text-ink">Gölge model ve elenen sinyaller</h2>
      <p className="mb-2 text-[11px] text-muted">
        Her NFI adayı kaydedilir ve olasılık puanı alır; gölge model işlem açmaz. Sonuçlar gerçekleştikçe tablo dolar.
        {rep?.since ? ` Kayıt başlangıcı: ${new Date(rep.since).toLocaleString("tr-TR")}.` : ""}
      </p>
      {err && !rep ? (
        <p className="text-muted">Rapor alınamadı; yeniden denenecek.</p>
      ) : !rep ? (
        <p className="text-muted">Yükleniyor…</p>
      ) : (
        <>
          <p className="mb-2 text-[11px] text-muted">
            Kayıtlı aday {rep.recorded} · sonuçlanan {rep.resolved} · açık {rep.open}
            {rep.model?.version ? ` · model ${rep.model.version} (eşik ${rep.model.threshold})` : ""}
          </p>
          <table className="w-full">
            <thead>
              <tr className="text-muted">
                <th className="pb-1 text-left font-normal">Grup</th>
                <th className="pb-1 text-right font-normal">İşlem</th>
                <th className="pb-1 text-right font-normal">Kazanma</th>
                <th className="pb-1 text-right font-normal">Net</th>
                <th className="pb-1 text-right font-normal">PF</th>
              </tr>
            </thead>
            <tbody>
              <Row label="Mevcut sistem (kalkanlar)" s={rep.current_system} />
              <Row label="Gölge model alırdı" s={rep.shadow_model_would_take} tone="text-[#38BDF8]" />
              <Row label="Elenenler (alınsaydı)" s={rep.eliminated_all} tone="text-slate-300" />
              {(rep.by_probability ?? []).map((b) => (
                <Row key={b.range} label={`Olasılık ${b.range}`} s={b} tone="text-muted" />
              ))}
            </tbody>
          </table>
          <div className="mt-3 rounded-xl border border-hairline bg-canvas p-2">
            <div className="font-semibold text-ink">XAUUSD dip satış kalkanı izleme</div>
            <div className="text-[11px] text-muted">
              {xauDump && xauDump.count > 0
                ? `Elenen ${xauDump.count} sinyal · kazanma %${(xauDump.win_rate_pct ?? 0).toFixed(0)} · alınsaydı ${(xauDump.net_r ?? 0) >= 0 ? "+" : ""}${(xauDump.net_r ?? 0).toFixed(1)}R. ${
                    (xauDump.net_r ?? 0) > 0 ? "Kalkan şu an fırsat kaçırıyor." : "Kalkan zarardan koruyor."
                  }`
                : "Henüz sonuçlanmış XAUUSD dip satış elemesi yok."}
            </div>
          </div>
          {guards.length > 0 && (
            <details className="mt-2">
              <summary className="cursor-pointer text-muted">Parite ve kalkan bazında elemeler</summary>
              <ul className="mt-1 space-y-0.5">
                {guards.map(([sym, by]) =>
                  Object.entries(by).map(([g, s]) => (
                    <li key={`${sym}-${g}`} className="flex gap-2 text-[11px]">
                      <span className="w-20 font-semibold text-ink">{sym}</span>
                      <span className="w-28 text-muted">{GUARD_TR[g] ?? g}</span>
                      <span className="font-mono text-muted">{s.count} işlem</span>
                      <span className={`ml-auto font-mono ${(s.net_r ?? 0) >= 0 ? "text-long" : "text-short"}`}>
                        {(s.net_r ?? 0) >= 0 ? "+" : ""}
                        {(s.net_r ?? 0).toFixed(1)}R
                      </span>
                    </li>
                  )),
                )}
              </ul>
            </details>
          )}
        </>
      )}
    </section>
  );
}
