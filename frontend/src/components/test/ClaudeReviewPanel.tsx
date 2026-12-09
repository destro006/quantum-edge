"use client";

import { useCallback, useEffect, useState } from "react";
import { fetchWithSilentRetry, getApiBase } from "@/lib/api";

/** The owner's Claude session reviews each new HARMAN candidate (no API key); measured forward, never trades. */
interface Stats {
  count: number;
  win_rate_pct?: number;
  net_r: number;
  pf: number | null;
}
interface Review {
  symbol: string;
  known: number;
  direction: string;
  verdict: "AGREE" | "DISAGREE";
  confidence: number | null;
  reason_tr: string | null;
  outcome: string | null;
  net_r: number | null;
}
interface Report {
  writes_enabled: boolean;
  rule_tr: string;
  reviewed: number;
  resolved: number;
  all: Stats;
  agree: Stats;
  disagree: Stats;
  verdict: "MEASURING" | "PROMOTE" | "REJECT";
  recent: Review[];
}
const VERDICT_TR = { MEASURING: "Ölçülüyor", PROMOTE: "Terfi edebilir", REJECT: "Reddedildi" } as const;

function Row({ label, s, tone }: { label: string; s?: Stats; tone?: string }) {
  return (
    <tr className="border-t border-hairline">
      <td className={`py-1 pr-2 ${tone ?? "text-ink"}`}>{label}</td>
      <td className="py-1 text-right font-mono text-ink">{s?.count ?? 0}</td>
      <td className="py-1 text-right font-mono text-ink">{s?.win_rate_pct != null ? `%${s.win_rate_pct.toFixed(0)}` : "—"}</td>
      <td className={`py-1 text-right font-mono ${(s?.net_r ?? 0) >= 0 ? "text-long" : "text-short"}`}>
        {s?.count ? `${s.net_r >= 0 ? "+" : ""}${s.net_r.toFixed(1)}R` : "—"}
      </td>
      <td className="py-1 text-right font-mono text-muted">{s?.pf != null ? s.pf.toFixed(2) : "—"}</td>
    </tr>
  );
}

export function ClaudeReviewPanel() {
  const [rep, setRep] = useState<Report | null>(null);
  const load = useCallback(async () => {
    try {
      const res = await fetchWithSilentRetry(`${getApiBase()}/api/signals/claude-review`, { cache: "no-store" });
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
    <section data-testid="claude-review-panel" className="rounded-2xl border border-hairline bg-panel p-4 text-xs">
      <div className="mb-1 flex flex-wrap items-center gap-2">
        <h2 className="text-sm font-semibold text-ink">Claude gözden geçirici</h2>
        <span className={`rounded-full px-2 py-0.5 ${rep.writes_enabled ? "bg-long/10 text-long" : "bg-elevated text-muted"}`}>
          {rep.writes_enabled ? "Açık · ücretsiz (abonelik)" : "Kapalı"}
        </span>
        <span className="ml-auto text-muted">Karar: {VERDICT_TR[rep.verdict]}</span>
      </div>
      <p className="text-[11px] text-muted">
        Her yeni HARMAN adayını, yalnızca giriş anına kadarki veriye bakarak inceler ve &quot;katılıyorum / katılmıyorum&quot; der.
        İşlem açmaz; kararları gerçek sonuçla yan yana ölçülür. İncelenen {rep.reviewed} · sonuçlanan {rep.resolved}.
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
          <Row label="Tüm incelenenler" s={rep.all} />
          <Row label="Katıldıklarım" s={rep.agree} tone="text-long" />
          <Row label="Katılmadıklarım" s={rep.disagree} tone="text-short" />
        </tbody>
      </table>
      {rep.recent.length > 0 && (
        <ul className="mt-2 space-y-1">
          {rep.recent.slice(0, 5).map((r) => (
            <li key={`${r.symbol}-${r.known}`} className="text-[11px]">
              <span className="font-semibold text-ink">{r.symbol}</span>{" "}
              <span className={r.direction === "BUY" ? "text-long" : "text-short"}>{r.direction}</span>{" "}
              <span className={r.verdict === "AGREE" ? "text-long" : "text-amber-300"}>
                {r.verdict === "AGREE" ? "katılıyorum" : "katılmıyorum"}
                {r.confidence != null ? ` (%${r.confidence})` : ""}
              </span>
              {r.outcome && <span className="text-muted"> · sonuç {r.outcome === "WIN" ? "✅" : "❌"} {r.net_r?.toFixed(2)}R</span>}
              {r.reason_tr && <div className="text-muted">{r.reason_tr}</div>}
            </li>
          ))}
        </ul>
      )}
      <p className="mt-2 text-[10.5px] text-muted">{rep.rule_tr}</p>
    </section>
  );
}
