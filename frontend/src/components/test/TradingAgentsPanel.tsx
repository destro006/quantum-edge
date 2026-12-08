"use client";

import { useCallback, useEffect, useState } from "react";
import { fetchWithSilentRetry, getApiBase } from "@/lib/api";

/**
 * TradingAgents shadow trainer: TradingAgents (multi-agent research) is asked about every HARMAN candidate and its
 * AGREE / DISAGREE is recorded next to the candidate's real result. It never trades; a pre-set rule decides
 * whether it may later join the decision.
 */
interface TaStats {
  count: number;
  win_rate_pct?: number;
  net_r?: number;
  pf: number | null;
}

interface TaReport {
  installed: boolean;
  key_present: boolean;
  ready: boolean;
  model: string;
  daily_cap: number;
  blocked_tr: string | null;
  rule_tr: string;
  asked: number;
  answered: number;
  resolved: number;
  asked_today: number;
  all: TaStats;
  agree: TaStats;
  disagree: TaStats;
  verdict: "MEASURING" | "PROMOTE" | "REJECT";
  recent: { symbol: string; direction: string; known: number; verdict: string | null; confidence: number | null; outcome: string | null; net_r: number | null; status: string }[];
}

const VERDICT_TR: Record<TaReport["verdict"], string> = {
  MEASURING: "Ölçülüyor",
  PROMOTE: "Terfi edebilir",
  REJECT: "Reddedildi",
};

function Row({ label, s, tone }: { label: string; s?: TaStats; tone?: string }) {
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

export function TradingAgentsPanel() {
  const [rep, setRep] = useState<TaReport | null>(null);
  const [err, setErr] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await fetchWithSilentRetry(`${getApiBase()}/api/signals/tradingagents`, { cache: "no-store" });
      if (!res.ok) throw new Error(String(res.status));
      setRep((await res.json()) as TaReport);
      setErr(false);
    } catch {
      setErr(true);
    }
  }, []);

  useEffect(() => {
    void load();
    const id = window.setInterval(() => void load(), 120_000);
    return () => window.clearInterval(id);
  }, [load]);

  return (
    <section data-testid="tradingagents-panel" className="rounded-2xl border border-hairline bg-panel p-4 text-xs">
      <div className="mb-1 flex flex-wrap items-center gap-2">
        <h2 className="text-sm font-semibold text-ink">TradingAgents gölge eğitici</h2>
        {rep && (
          <span className={`rounded-full px-2 py-0.5 ${rep.ready ? "bg-long/10 text-long" : "bg-elevated text-muted"}`}>
            {rep.ready ? `Çalışıyor · ${rep.model}` : "Beklemede"}
          </span>
        )}
        {rep && <span className="ml-auto text-muted">Karar: {VERDICT_TR[rep.verdict]}</span>}
      </div>
      <p className="text-[11px] text-muted">
        Her HARMAN adayı için çok ajanlı araştırma yapar ve &quot;katılıyorum / katılmıyorum&quot; der; cevabı gerçek sonuçla yan yana
        kaydedilir. İşlem açmaz.
      </p>
      {err && !rep && <p className="mt-2 text-amber-300">Rapor alınamadı.</p>}
      {rep?.blocked_tr && <p className="mt-2 text-amber-300">{rep.blocked_tr}</p>}
      {rep && (
        <>
          <p className="mt-1 text-[11px] text-muted">
            Sorulan {rep.asked} · cevaplanan {rep.answered} · sonuçlanan {rep.resolved} · bugün {rep.asked_today}/{rep.daily_cap}
          </p>
          <table className="mt-2 w-full">
            <thead>
              <tr className="text-[10.5px] text-muted">
                <th className="text-left font-normal">Grup</th>
                <th className="text-right font-normal">Adet</th>
                <th className="text-right font-normal">İsabet</th>
                <th className="text-right font-normal">Net</th>
                <th className="text-right font-normal">PF</th>
              </tr>
            </thead>
            <tbody>
              <Row label="Tüm adaylar" s={rep.all} />
              <Row label="Katıldıkları" s={rep.agree} tone="text-long" />
              <Row label="Katılmadıkları" s={rep.disagree} tone="text-short" />
            </tbody>
          </table>
          <p className="mt-2 text-[10.5px] text-muted">{rep.rule_tr}</p>
        </>
      )}
    </section>
  );
}
