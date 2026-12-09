"use client";

import { useCallback, useEffect, useState } from "react";
import { fetchWithSilentRetry, getApiBase } from "@/lib/api";

/** HARMAN vs HARMAN-FIX (engine failure fixes), measured forward; the trader switches only on PROMOTE. */
interface Side {
  count: number;
  win_rate_pct?: number;
  net_r: number;
  pf: number | null;
}
interface Report {
  measure_from: string;
  rule_tr: string;
  harman: Side;
  harman_fix: Side;
  verdict: "MEASURING" | "PROMOTE" | "REJECT";
  active: boolean;
  open: Record<string, number>;
  gold?: {
    rule_tr: string;
    filtered: Side;
    unfiltered: Side;
    verdict: "MEASURING" | "KEEP" | "REVERT";
    filter_on: boolean;
  };
}
const GOLD_TR = { MEASURING: "Ölçülüyor", KEEP: "Filtre kalıyor", REVERT: "Filtre kapandı" } as const;
const VERDICT_TR: Record<Report["verdict"], string> = { MEASURING: "Ölçülüyor", PROMOTE: "Rakip kazandı", REJECT: "Rakip kaybetti" };

function Cell({ s }: { s?: Side }) {
  return (
    <>
      <td className="py-1 text-right font-mono text-ink">{s?.count ?? 0}</td>
      <td className="py-1 text-right font-mono text-ink">{s?.win_rate_pct != null ? `%${s.win_rate_pct.toFixed(0)}` : "—"}</td>
      <td className={`py-1 text-right font-mono ${(s?.net_r ?? 0) >= 0 ? "text-long" : "text-short"}`}>
        {s?.count ? `${s.net_r >= 0 ? "+" : ""}${s.net_r.toFixed(1)}R` : "—"}
      </td>
      <td className="py-1 text-right font-mono text-muted">{s?.pf != null ? s.pf.toFixed(2) : "—"}</td>
    </>
  );
}

export function HarmanShadowPanel() {
  const [rep, setRep] = useState<Report | null>(null);
  const load = useCallback(async () => {
    try {
      const res = await fetchWithSilentRetry(`${getApiBase()}/api/signals/harman-shadow`, { cache: "no-store" });
      if (res.ok) setRep((await res.json()) as Report);
    } catch {
      /* keep the last report */
    }
  }, []);
  useEffect(() => {
    void load();
    const id = window.setInterval(() => void load(), 300_000);
    return () => window.clearInterval(id);
  }, [load]);
  if (!rep) return null;
  return (
    <section data-testid="harman-shadow-panel" className="rounded-2xl border border-hairline bg-panel p-4 text-xs">
      <div className="mb-1 flex flex-wrap items-center gap-2">
        <h2 className="text-sm font-semibold text-ink">HARMAN rakibi (düzeltilmiş motorlar)</h2>
        <span className={`rounded-full px-2 py-0.5 ${rep.active ? "bg-long/10 text-long" : "bg-elevated text-muted"}`}>
          {rep.active ? "İşlemci rakibi kullanıyor" : "İşlemci HARMAN'ı kullanıyor"}
        </span>
        <span className="ml-auto text-muted">Karar: {VERDICT_TR[rep.verdict]}</span>
      </div>
      <p className="text-[11px] text-muted">
        7 motorun sürekli kaybettiği koşullar (aşırı oynaklık, trende ters, trendsiz piyasa) ayıklanmış HARMAN, gerçek HARMAN&apos;la
        {" "}{new Date(rep.measure_from).toLocaleDateString("tr-TR")} tarihinden itibaren yan yana ölçülüyor.
      </p>
      <table className="mt-2 w-full">
        <thead>
          <tr className="text-[10.5px] text-muted">
            <th className="text-left font-normal">Sistem</th>
            <th className="text-right font-normal">Sonuçlanan</th>
            <th className="text-right font-normal">İsabet</th>
            <th className="text-right font-normal">Net</th>
            <th className="text-right font-normal">PF</th>
          </tr>
        </thead>
        <tbody>
          <tr className="border-t border-hairline">
            <td className="py-1 text-ink">HARMAN</td>
            <Cell s={rep.harman} />
          </tr>
          <tr className="border-t border-hairline">
            <td className="py-1 text-long">HARMAN-FIX</td>
            <Cell s={rep.harman_fix} />
          </tr>
        </tbody>
      </table>
      <p className="mt-2 text-[10.5px] text-muted">{rep.rule_tr}</p>
      {rep.gold && (
        <div data-testid="gold-session-shadow" className="mt-3 border-t border-hairline pt-2">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="font-semibold text-gold">XAUUSD seans filtresi</h3>
            <span className={`rounded-full px-2 py-0.5 ${rep.gold.filter_on ? "bg-long/10 text-long" : "bg-elevated text-muted"}`}>
              {rep.gold.filter_on ? "Açık: Asya seansı sinyalleri alınmıyor" : "Kapalı"}
            </span>
            <span className="ml-auto text-muted">Karar: {GOLD_TR[rep.gold.verdict]}</span>
          </div>
          <table className="mt-1 w-full">
            <tbody>
              <tr className="border-t border-hairline">
                <td className="py-1 text-gold">Seans filtreli</td>
                <Cell s={rep.gold.filtered} />
              </tr>
              <tr className="border-t border-hairline">
                <td className="py-1 text-ink">Filtresiz</td>
                <Cell s={rep.gold.unfiltered} />
              </tr>
            </tbody>
          </table>
          <p className="mt-1 text-[10.5px] text-muted">{rep.gold.rule_tr}</p>
        </div>
      )}
    </section>
  );
}
