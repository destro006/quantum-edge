"use client";

import { useCallback, useEffect, useState } from "react";
import { chartDeepApi, type FableReport, type FableStats } from "@/lib/chartDeepApi";

/**
 * Fable decision layer: Claude Fable 5.2 takes or skips each HARMAN candidate and sizes it; stops and targets stay
 * the engine's tested plan. Fable cannot be backtested (it may know past prices), so its value is measured forward:
 * every candidate is recorded with Fable's verdict and later with the result HARMAN's trade had or would have had.
 */
const MODES: { id: "DECIDE" | "SHADOW" | "OFF"; label: string; hint: string }[] = [
  { id: "DECIDE", label: "Karar: Fable", hint: "Her HARMAN adayını Fable alır ya da atlar ve boyutunu (0,5–1,5×) belirler." },
  { id: "SHADOW", label: "Gölge", hint: "HARMAN karar verir; Fable'ın kararı yalnız kaydedilir ve karşılaştırılır." },
  { id: "OFF", label: "Kapalı", hint: "Fable'a sorulmaz; HARMAN tek başına çalışır." },
];

function Row({ label, s, tone }: { label: string; s?: FableStats; tone?: string }) {
  const net = s?.net_r ?? 0;
  return (
    <tr className="border-t border-hairline">
      <td className={`py-1 pr-2 ${tone ?? "text-ink"}`}>{label}</td>
      <td className="py-1 text-right font-mono text-ink">{s?.count ?? 0}</td>
      <td className="py-1 text-right font-mono text-ink">{s?.win_rate_pct != null ? `%${s.win_rate_pct.toFixed(0)}` : "—"}</td>
      <td className={`py-1 text-right font-mono ${net >= 0 ? "text-long" : "text-short"}`}>{s?.count ? `${net >= 0 ? "+" : ""}${net.toFixed(1)}R` : "—"}</td>
      <td className="py-1 text-right font-mono text-muted">{s?.pf != null ? s.pf.toFixed(2) : "—"}</td>
    </tr>
  );
}

export function FablePanel({ mode, busy, onMode }: { mode?: string; busy: boolean; onMode: (m: "DECIDE" | "SHADOW" | "OFF") => void }) {
  const [rep, setRep] = useState<FableReport | null>(null);
  const [err, setErr] = useState(false);
  const [ping, setPing] = useState<{ busy: boolean; text?: string; ok?: boolean }>({ busy: false });

  const runPing = async () => {
    setPing({ busy: true });
    try {
      const r = await chartDeepApi.pingFable();
      setPing({ busy: false, ok: r.ok, text: r.ok ? `Fable yanıt verdi (${r.verdict?.latency_s ?? "?"} sn).` : r.detail_tr ?? "Bağlantı kurulamadı." });
      void load();
    } catch {
      setPing({ busy: false, ok: false, text: "Sunucuya ulaşılamadı." });
    }
  };

  const load = useCallback(async () => {
    try {
      setRep(await chartDeepApi.getFableReport());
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

  const cur = (mode ?? rep?.mode ?? "DECIDE") as "DECIDE" | "SHADOW" | "OFF";
  const active = MODES.find((m) => m.id === cur);

  return (
    <section data-testid="fable-panel" className="rounded-2xl border border-violet-400/30 bg-panel p-4 text-xs">
      <div className="mb-1 flex flex-wrap items-center gap-2">
        <h2 className="text-sm font-semibold text-ink">✦ Karar mekanizması: Claude Fable</h2>
        {rep && (
          <span
            data-testid="fable-key-status"
            className={`rounded-full px-2 py-0.5 text-[10.5px] ${rep.api_key_present ? "bg-long/10 text-long" : "bg-amber-500/15 text-amber-300"}`}
          >
            {rep.api_key_present ? `${rep.model} · bağlı` : "API anahtarı yok: HARMAN kararı uygulanıyor"}
          </span>
        )}
      </div>
      {rep?.last_status?.ok === false && rep.last_status.detail_tr && (
        <p data-testid="fable-last-error" className="mb-2 rounded-lg bg-short/10 px-2 py-1 text-[11px] text-short">
          Son Fable hatası: {rep.last_status.detail_tr}
        </p>
      )}
      <div className="mb-2 flex flex-wrap gap-1.5">
        <button
          type="button"
          data-testid="fable-ping"
          disabled={ping.busy}
          onClick={() => void runPing()}
          title="Fable'a tek bir deneme isteği gönderir (birkaç sent); anahtar, model ve ayarların çalıştığını doğrular. İşlem açmaz."
          className="rounded-lg bg-elevated px-2.5 py-1 text-muted hover:text-ink"
        >
          {ping.busy ? "Deneniyor…" : "Bağlantıyı test et"}
        </button>
        {ping.text && <span className={`self-center text-[11px] ${ping.ok ? "text-long" : "text-short"}`}>{ping.text}</span>}
      </div>
      <div className="mb-2 flex flex-wrap gap-1.5">
        {MODES.map((m) => (
          <button
            key={m.id}
            type="button"
            data-testid={`fable-mode-${m.id}`}
            aria-pressed={cur === m.id}
            disabled={busy}
            onClick={() => onMode(m.id)}
            className={`rounded-lg px-2.5 py-1 ${cur === m.id ? "bg-violet-500/20 text-violet-200" : "bg-elevated text-muted hover:text-ink"}`}
          >
            {m.label}
          </button>
        ))}
      </div>
      <p className="mb-2 text-[11px] leading-relaxed text-muted">
        {active?.hint} Stop ve hedefler her zaman motorun test edilmiş planıdır; Fable onları değiştiremez. Fable geçmiş fiyatları
        eğitiminden biliyor olabileceği için geçmişe dönük test edilemez: değeri canlıda ölçülür. Aşağıdaki tablo aynı adaylarda
        &quot;HARMAN tek başına&quot; ile &quot;Fable&apos;ın onayladıkları&quot;nı karşılaştırır.
      </p>
      {err && !rep ? (
        <p className="text-muted">Rapor alınamadı; yeniden denenecek.</p>
      ) : !rep ? (
        <p className="text-muted">Yükleniyor…</p>
      ) : (
        <>
          <p className="mb-2 text-[11px] text-muted">
            Aday {rep.candidates} · Fable yanıtı {rep.fable_answers} · HARMAN&apos;a dönüş {rep.fallbacks} · sonuçlanan {rep.resolved}
            {rep.tokens.input + rep.tokens.output > 0 ? ` · ${(rep.tokens.input / 1000).toFixed(0)}k/${(rep.tokens.output / 1000).toFixed(0)}k jeton` : ""}
          </p>
          <table className="w-full">
            <thead>
              <tr className="text-muted">
                <th className="pb-1 text-left font-normal">Aynı adaylar</th>
                <th className="pb-1 text-right font-normal">İşlem</th>
                <th className="pb-1 text-right font-normal">İsabet</th>
                <th className="pb-1 text-right font-normal">Net</th>
                <th className="pb-1 text-right font-normal">PF</th>
              </tr>
            </thead>
            <tbody>
              <Row label="HARMAN tek başına (hepsi)" s={rep.harman_all} />
              <Row label="Fable onayladı" s={rep.fable_take} tone="text-violet-300" />
              <Row label="Fable atladı (alınsaydı)" s={rep.fable_skip} tone="text-muted" />
            </tbody>
          </table>
          {rep.fable_take.count > 0 && (
            <p className="mt-1 text-[11px] text-muted">Fable&apos;ın boyutlarıyla: {rep.fable_sized_r >= 0 ? "+" : ""}{rep.fable_sized_r.toFixed(1)}R</p>
          )}
          <div className="mt-3">
            <div className="mb-1 font-semibold text-ink">Son kararlar</div>
            {rep.recent.length === 0 ? (
              <p className="text-muted">Henüz HARMAN adayı yok. İlk aday geldiğinde Fable&apos;ın kararı ve gerekçesi burada görünür.</p>
            ) : (
              <ul className="max-h-64 space-y-1.5 overflow-y-auto">
                {rep.recent.map((d) => (
                  <li key={`${d.symbol}-${d.created_at}`} className="rounded-lg bg-elevated/40 px-2 py-1.5">
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                      <span className="font-mono text-muted">{new Date(d.created_at).toLocaleString("tr-TR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })}</span>
                      <span className="font-semibold text-ink">{d.symbol}</span>
                      <span className={d.direction === "BUY" ? "text-long" : "text-short"}>{d.direction === "BUY" ? "AL" : "SAT"}</span>
                      <span className={`rounded px-1.5 font-bold ${d.decision === "TAKE" ? "bg-long/15 text-long" : "bg-short/15 text-short"}`}>
                        {d.source === "FALLBACK" ? "HARMAN" : d.decision === "TAKE" ? `AL ×${(d.size_multiplier ?? 1).toFixed(2)}` : "ATLA"}
                      </span>
                      {d.confidence != null && <span className="text-muted">güven %{Math.round(d.confidence * 100)}</span>}
                      <span className="ml-auto font-mono">
                        {d.outcome ? (
                          <span className={(d.net_r ?? 0) >= 0 ? "text-long" : "text-short"}>
                            {d.outcome === "WIN" ? "✅" : "❌"} {(d.net_r ?? 0) >= 0 ? "+" : ""}
                            {(d.net_r ?? 0).toFixed(2)}R
                          </span>
                        ) : (
                          <span className="text-muted">⏳</span>
                        )}
                      </span>
                    </div>
                    {d.reason_tr && <div className="text-[11px] text-muted">{d.reason_tr}</div>}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </>
      )}
    </section>
  );
}
