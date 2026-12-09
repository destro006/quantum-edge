"use client";

import { useCallback, useEffect, useState } from "react";
import { fetchWithSilentRetry, getApiBase } from "@/lib/api";

/**
 * Agent desk: the TradingAgents team structure built into the app (technical, regime, engine council,
 * derivatives, news, bull/bear debate, risk manager). Runs on its own in the background on live data; the button
 * runs it now on one pair. No API key, no cost, never trades by itself.
 */
type Decision = "BUY" | "SELL" | "WAIT";
interface Point {
  side: number;
  text_tr: string;
}
interface Agent {
  id: string;
  name_tr: string;
  role_tr: string;
  score: number;
  stance: "BUY" | "SELL" | "NEUTRAL";
  data_ok: boolean;
  points: Point[];
}
interface Final {
  decision: Decision;
  score: number;
  confidence: number;
  agreement_pct: number;
  notes_tr: string[];
  plan: { entry: number; stop_loss: number; target: number; rr: number } | null;
}
interface Run {
  symbol: string;
  ran_at: string;
  price: number | null;
  agents: Agent[];
  debate: { bull_tr: string[]; bear_tr: string[] };
  final: Final;
  summary_tr: string;
  harman_latest: { direction: string; entry_ts: number; engine: string } | null;
  disclaimer_tr: string;
}
interface Stats {
  count: number;
  win_rate_pct?: number;
  net_r: number;
  pf: number | null;
  per_month?: number;
  per_month_all_pairs?: number;
}
interface DeskSignal {
  symbol: string;
  direction: "BUY" | "SELL";
  known: number;
  entry: number;
  stop_loss: number;
  target: number;
  confidence: number;
  outcome: string | null;
  net_r: number | null;
  exit_reason: string | null;
}
interface Report {
  rule_tr: string;
  forward: { all: Stats; agree: Stats; disagree: Stats; verdict: string; asked: number; resolved: number };
  active: boolean;
  history_check: {
    status: string;
    at: string | null;
    all?: Stats;
    agree?: Stats;
    disagree?: Stats;
    verdict?: string;
    signals?: number;
    span_days?: number;
    desk_signals?: Stats;
    error_tr?: string;
    gold?: {
      harman?: Stats;
      harman_verdicts?: { all: Stats; agree: Stats; disagree: Stats };
      desk_signals?: Stats;
      span_days?: number;
      source_tr?: string;
      error_tr?: string;
    };
  };
  desk_signals: { rule_tr: string; stats: Stats; verdict: string; open: DeskSignal[]; recent: DeskSignal[] };
  auto: { runs: number; signals: number; last_pass: number; pairs: string[]; last_error: string | null };
}

const PAIRS = ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT", "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT"];
const DEC_TR: Record<Decision, string> = { BUY: "AL", SELL: "SAT", WAIT: "BEKLE" };
const VERDICT_TR: Record<string, string> = { MEASURING: "Ölçülüyor", PROMOTE: "Terfi", REJECT: "Reddedildi" };
const tone = (v: number) => (v > 0.05 ? "text-long" : v < -0.05 ? "text-short" : "text-muted");
const decTone = (d: string) => (d === "BUY" ? "bg-long/15 text-long" : d === "SELL" ? "bg-short/15 text-short" : "bg-elevated text-muted");
const fmtPf = (s?: Stats) => (s?.pf != null ? s.pf.toFixed(2) : "—");
const fmtR = (s?: Stats) => (s?.count ? `${s.net_r >= 0 ? "+" : ""}${s.net_r.toFixed(1)}R` : "—");
const fmtWin = (s?: Stats) => (s?.win_rate_pct != null ? `%${s.win_rate_pct.toFixed(0)}` : "—");
const fmtTs = (t: number) =>
  new Date(t * 1000).toLocaleString("tr-TR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });

function StatRow({ label, s }: { label: string; s?: Stats }) {
  return (
    <tr className="border-t border-hairline">
      <td className="py-1 pr-2 text-ink">{label}</td>
      <td className="py-1 text-right font-mono text-ink">{s?.count ?? 0}</td>
      <td className="py-1 text-right font-mono text-ink">{fmtWin(s)}</td>
      <td className={`py-1 text-right font-mono ${(s?.net_r ?? 0) >= 0 ? "text-long" : "text-short"}`}>{fmtR(s)}</td>
      <td className="py-1 text-right font-mono text-muted">{fmtPf(s)}</td>
    </tr>
  );
}

export function AgentDeskPanel() {
  const [symbol, setSymbol] = useState("XAUUSD");
  const [run, setRun] = useState<Run | null>(null);
  const [rep, setRep] = useState<Report | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await fetchWithSilentRetry(`${getApiBase()}/api/signals/agent-desk`, { cache: "no-store" });
      if (res.ok) setRep((await res.json()) as Report);
    } catch {
      /* keep the last report */
    }
  }, []);

  useEffect(() => {
    void load();
    const id = window.setInterval(() => void load(), 120_000);
    return () => window.clearInterval(id);
  }, [load]);

  const start = useCallback(async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await fetch(`${getApiBase()}/api/signals/agent-desk/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symbol }),
      });
      if (res.status === 429) setErr("Ajan masası şu an başka bir analizi bitiriyor; birkaç saniye sonra tekrar deneyin.");
      else if (!res.ok) setErr(`Analiz yapılamadı (${res.status}).`);
      else setRun((await res.json()) as Run);
      void load();
    } catch {
      setErr("Sunucuya ulaşılamadı.");
    } finally {
      setBusy(false);
    }
  }, [symbol, load]);

  const hc = rep?.history_check;
  const ds = rep?.desk_signals;
  return (
    <section data-testid="agent-desk-panel" className="rounded-2xl border border-hairline bg-panel p-4 text-xs">
      <div className="mb-1 flex flex-wrap items-center gap-2">
        <h2 className="text-sm font-semibold text-ink">Ajan masası</h2>
        <span className="rounded-full bg-long/10 px-2 py-0.5 text-long">Arka planda sürekli · ücretsiz</span>
        {rep?.active && <span className="rounded-full bg-gold/15 px-2 py-0.5 text-gold">HARMAN filtresi açık</span>}
        {rep && (
          <span className="ml-auto text-muted">
            {rep.auto.pairs.length} parite · {rep.auto.runs} analiz · {rep.auto.signals} yeni sinyal (bu çalışma)
          </span>
        )}
      </div>
      <p className="text-[11px] text-muted">
        Teknik analist, rejim analisti, motor konseyi, türev ve haber analistleri ile boğa/ayı tartışması ve risk yöneticisi
        uygulamanın kendi canlı verisiyle çalışır. Her saat ve her 4 saatlik kapanışta tüm pariteleri kendiliğinden analiz eder;
        yeni AL/SAT kararları &quot;masa sinyali&quot; olarak kaydedilir ve gerçek sonucu ölçülür. API anahtarı veya açık bir oturum gerekmez.
      </p>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <select
          data-testid="agent-desk-symbol"
          value={symbol}
          onChange={(e) => setSymbol(e.target.value)}
          className="rounded-lg border border-hairline bg-elevated px-2 py-1.5 text-xs text-ink"
        >
          {PAIRS.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>
        <button
          type="button"
          data-testid="agent-desk-start"
          onClick={() => void start()}
          disabled={busy}
          className="rounded-lg bg-gold px-3 py-1.5 text-xs font-semibold text-black disabled:opacity-60"
        >
          {busy ? "Ajanlar analiz ediyor…" : "Ajan analizini başlat"}
        </button>
        {err && <span className="text-amber-300">{err}</span>}
      </div>

      {run && (
        <div data-testid="agent-desk-result" className="mt-3 rounded-xl border border-hairline bg-elevated/40 p-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-ink">{run.symbol}</span>
            {run.price != null && <span className="font-mono text-muted">{run.price}</span>}
            <span className={`rounded-full px-2 py-0.5 font-semibold ${decTone(run.final.decision)}`}>{DEC_TR[run.final.decision]}</span>
            <span className="text-muted">
              skor <span className={`font-mono ${tone(run.final.score)}`}>{run.final.score >= 0 ? "+" : ""}{run.final.score.toFixed(2)}</span> ·
              güven %{run.final.confidence} · ajan uyumu %{run.final.agreement_pct}
            </span>
          </div>
          <p className="mt-1 text-[11px] text-ink">{run.summary_tr}</p>
          {run.final.plan && (
            <p className="mt-1 font-mono text-[11px] text-muted">
              Plan (bilgi amaçlı): giriş {run.final.plan.entry} · stop {run.final.plan.stop_loss} · hedef {run.final.plan.target} ({run.final.plan.rr}R)
            </p>
          )}
          {run.final.notes_tr.map((n) => (
            <p key={n} className="text-[11px] text-amber-300">• {n}</p>
          ))}
          <div className="mt-2 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {run.agents.map((a) => (
              <div key={a.id} className="rounded-lg border border-hairline bg-panel p-2">
                <div className="flex items-center gap-2">
                  <span className="font-semibold text-ink">{a.name_tr}</span>
                  <span className={`ml-auto font-mono ${tone(a.score)}`}>{a.data_ok ? `${a.score >= 0 ? "+" : ""}${a.score.toFixed(2)}` : "veri yok"}</span>
                </div>
                <ul className="mt-1 space-y-0.5 text-[11px]">
                  {a.points.slice(0, 6).map((p, i) => (
                    <li key={i} className={p.side > 0 ? "text-long" : p.side < 0 ? "text-short" : "text-muted"}>
                      {p.side > 0 ? "▲ " : p.side < 0 ? "▼ " : "• "}
                      {p.text_tr}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
          <div className="mt-2 grid gap-2 sm:grid-cols-2">
            <div className="rounded-lg border border-long/30 p-2">
              <div className="font-semibold text-long">Boğa araştırmacısı ({run.debate.bull_tr.length})</div>
              <ul className="mt-1 space-y-0.5 text-[11px] text-ink">
                {run.debate.bull_tr.slice(0, 6).map((t, i) => (
                  <li key={i}>▲ {t}</li>
                ))}
              </ul>
            </div>
            <div className="rounded-lg border border-short/30 p-2">
              <div className="font-semibold text-short">Ayı araştırmacısı ({run.debate.bear_tr.length})</div>
              <ul className="mt-1 space-y-0.5 text-[11px] text-ink">
                {run.debate.bear_tr.slice(0, 6).map((t, i) => (
                  <li key={i}>▼ {t}</li>
                ))}
              </ul>
            </div>
          </div>
          <p className="mt-2 text-[10px] text-muted">{run.disclaimer_tr}</p>
        </div>
      )}

      {ds && (
        <div className="mt-3">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="font-semibold text-ink">Masa sinyalleri (canlı, ileriye dönük)</h3>
            <span className="ml-auto text-muted">Karar: {VERDICT_TR[ds.verdict] ?? ds.verdict}</span>
          </div>
          <p className="text-[11px] text-muted">{ds.rule_tr}</p>
          <p className="mt-1 font-mono text-[11px] text-ink">
            {ds.stats.count} sonuçlandı · isabet {fmtWin(ds.stats)} · {fmtR(ds.stats)} · PF {fmtPf(ds.stats)} · açık {ds.open.length}
          </p>
          {ds.recent.length > 0 && (
            <ul data-testid="agent-desk-signals" className="mt-1 space-y-0.5 text-[11px]">
              {ds.recent.slice(0, 10).map((s) => (
                <li key={`${s.symbol}-${s.known}`} className="flex flex-wrap gap-2">
                  <span className={s.direction === "BUY" ? "text-long" : "text-short"}>{s.direction === "BUY" ? "AL" : "SAT"}</span>
                  <span className="text-ink">{s.symbol}</span>
                  <span className="text-muted">{fmtTs(s.known)}</span>
                  <span className="font-mono text-muted">giriş {s.entry}</span>
                  <span className={s.outcome == null ? "text-muted" : (s.net_r ?? 0) > 0 ? "text-long" : "text-short"}>
                    {s.outcome == null ? "açık" : `${(s.net_r ?? 0) >= 0 ? "+" : ""}${(s.net_r ?? 0).toFixed(2)}R`}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {hc?.status === "DONE" && hc.gold && (
        <div data-testid="agent-desk-gold" className="mt-3 rounded-xl border border-gold/30 bg-gold/5 p-3">
          <h3 className="font-semibold text-gold">XAUUSD geçmiş testi</h3>
          {hc.gold.error_tr ? (
            <p className="text-[11px] text-muted">Hesaplanamadı: {hc.gold.error_tr}</p>
          ) : (
            <>
              <p className="text-[11px] text-muted">{hc.gold.span_days} gün · {hc.gold.source_tr}</p>
              <table className="mt-1 w-full">
                <thead>
                  <tr className="text-muted">
                    <th className="text-left font-normal">Sistem</th>
                    <th className="text-right font-normal">Adet</th>
                    <th className="text-right font-normal">İsabet</th>
                    <th className="text-right font-normal">Net</th>
                    <th className="text-right font-normal">PF</th>
                  </tr>
                </thead>
                <tbody>
                  <StatRow label="Altın HARMAN" s={hc.gold.harman} />
                  <StatRow label="HARMAN · masa katıldı" s={hc.gold.harman_verdicts?.agree} />
                  <StatRow label="HARMAN · masa katılmadı" s={hc.gold.harman_verdicts?.disagree} />
                  <StatRow label="Masanın kendi sinyalleri" s={hc.gold.desk_signals} />
                </tbody>
              </table>
              <p className="mt-1 text-[11px] text-muted">
                Ayda ~{hc.gold.harman?.per_month ?? "—"} HARMAN, ~{hc.gold.desk_signals?.per_month ?? "—"} masa sinyali.
              </p>
            </>
          )}
        </div>
      )}

      {hc && (
        <div className="mt-3">
          <h3 className="font-semibold text-ink">Geçmiş testi (yalnız geçmişte yeniden oynatılabilen ajanlar)</h3>
          {hc.status === "DONE" && hc.desk_signals ? (
            <>
              <p className="text-[11px] text-muted">
                {hc.span_days} gün · 9 kripto parite. Masa sinyalleri: {hc.desk_signals.count} sinyal (parite başına ayda ~
                {hc.desk_signals.per_month ?? "—"}, tüm paritelerde ayda ~{hc.desk_signals.per_month_all_pairs ?? "—"}) · isabet{" "}
                {fmtWin(hc.desk_signals)} · {fmtR(hc.desk_signals)} · PF {fmtPf(hc.desk_signals)}
              </p>
              <table className="mt-1 w-full">
                <thead>
                  <tr className="text-muted">
                    <th className="text-left font-normal">HARMAN adayları ({hc.signals})</th>
                    <th className="text-right font-normal">Adet</th>
                    <th className="text-right font-normal">İsabet</th>
                    <th className="text-right font-normal">Net</th>
                    <th className="text-right font-normal">PF</th>
                  </tr>
                </thead>
                <tbody>
                  <StatRow label="Tümü" s={hc.all} />
                  <StatRow label="Masa katıldı" s={hc.agree} />
                  <StatRow label="Masa katılmadı" s={hc.disagree} />
                </tbody>
              </table>
            </>
          ) : (
            <p className="text-[11px] text-muted">
              {hc.status === "ERROR" ? `Hesaplanamadı: ${hc.error_tr ?? ""}` : "Hesaplanıyor (birkaç dakika sürebilir)…"}
            </p>
          )}
        </div>
      )}

      {rep && (
        <div className="mt-3">
          <h3 className="font-semibold text-ink">HARMAN adaylarında masa (canlı)</h3>
          <p className="text-[11px] text-muted">{rep.rule_tr}</p>
          <table className="mt-1 w-full">
            <tbody>
              <StatRow label="Tümü" s={rep.forward.all} />
              <StatRow label="Masa katıldı" s={rep.forward.agree} />
              <StatRow label="Masa katılmadı" s={rep.forward.disagree} />
            </tbody>
          </table>
          <p className="mt-1 text-[11px] text-muted">
            Sorulan {rep.forward.asked} · sonuçlanan {rep.forward.resolved} · karar: {VERDICT_TR[rep.forward.verdict] ?? rep.forward.verdict}
          </p>
        </div>
      )}
    </section>
  );
}
