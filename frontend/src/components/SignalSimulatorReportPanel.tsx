"use client";

import { useEffect, useState } from "react";
import { BrainCircuit, RefreshCw, ShieldCheck, Sparkles, Target } from "lucide-react";
import { formatShortDirection } from "@/lib/i18n";
import { normalizeEngineVersion, useEngineVersion } from "@/lib/version";
import { useTerminalStore } from "@/store/useTerminalStore";

type SubTab = "breakdown" | "calibrations" | "trades" | "reviews";

function pnlTone(v: number): string {
  return v >= 0 ? "text-long" : "text-short";
}

function pathologyTone(code?: string | null): string {
  if (code === "CLEAN_TREND_CAPTURE") return "bg-long/15 border-long/40 text-long";
  if (code === "REVERSED_FROM_PROFIT") return "bg-gold/15 border-gold/40 text-gold";
  if (code === "FALSE_BREAKOUT_CHOP") return "bg-short/15 border-short/40 text-short";
  return "bg-elevated border-hairline text-muted";
}

export function SignalSimulatorReportPanel({ compact = false }: { compact?: boolean }) {
  const { signalSimReport, fetchSignalSimReport, setActiveTab, locale } = useTerminalStore();
  const [subTab, setSubTab] = useState<SubTab>("breakdown");
  const isTr = locale === "tr";

  useEffect(() => {
    void fetchSignalSimReport();
    const timer = setInterval(() => void fetchSignalSimReport(), 12000);
    return () => clearInterval(timer);
  }, [fetchSignalSimReport]);

  const rep = signalSimReport;
  const k = rep?.kpis;
  const ve = rep?.virtual_equity;
  const latestReview = rep?.ai_reviews?.[0];
  const aiLessons = rep?.ai_lessons ?? [];
  const totalLessonsBadge = rep?.total_lessons_count ?? k?.total_lessons_count ?? (rep?.ai_reviews.length ?? 0) + aiLessons.length;
  const { version: ssotVersion } = useEngineVersion();
  const activeCalibs = (rep?.active_calibrations ?? []).filter((c) => Math.abs(c.delta_score) >= 0.1);
  const activeRulesCount = k?.active_rules_count ?? activeCalibs.length;
  const brainVerLabel = normalizeEngineVersion(rep?.version || ssotVersion);
  const poolSize = rep?.pool_size ?? 80;
  const activePairsCount = rep?.active_pairs_count ?? rep?.by_pair.length ?? 50;
  const tp1Trig = rep?.exit_physics?.tp1_trigger_r ?? rep?.tp1_trigger_r ?? 1.4;
  const tp1Pct = rep?.exit_physics?.tp1_partial_pct ?? 30;
  const beLock = rep?.exit_physics?.be_lock_r ?? 0.2;
  const runnerPct = rep?.exit_physics?.runner_pct ?? 70;
  const atrTrail = rep?.exit_physics?.atr_trail_mult ?? rep?.atr_trail_mult ?? 2.8;
  const evMin = rep?.exit_physics?.ev_min_r ?? rep?.ev_min_r ?? 0.18;

  if (compact) {
    return (
      <section
        data-testid="signal-sim-brain-card"
        className="p-3.5 sm:p-4 rounded-xl bg-panel border border-gold/40 space-y-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <Target className="w-4 h-4 text-gold shrink-0" />
            <h2 className="text-xs sm:text-sm font-semibold text-ink truncate">
              {isTr
                ? `🎯 Onaylı Sinyal Simülatörü & Beyin ${brainVerLabel} (Triple-Barrier) Özeti`
                : `Approved Signal Simulator & Brain ${brainVerLabel} Summary`}
            </h2>
          </div>
          <button
            type="button"
            onClick={() => setActiveTab("simulation")}
            className="h-7 px-2.5 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/40 text-[11px] font-semibold text-gold whitespace-nowrap"
          >
            {isTr ? "Tam Raporu Aç →" : "Full Report →"}
          </button>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono tabular-nums">
          <div className="p-2 rounded-lg bg-canvas border border-hairline">
            <div className="text-[10px] text-muted font-sans">{isTr ? "Simüle Net Kâr" : "Sim Net PnL"}</div>
            <div className={`text-sm font-bold ${pnlTone(k?.net_pnl_usd ?? 0)}`}>
              {(k?.net_pnl_usd ?? 0) >= 0 ? "+" : ""}${(k?.net_pnl_usd ?? 0).toFixed(2)} ({(k?.net_r ?? 0) >= 0 ? "+" : ""}
              {(k?.net_r ?? 0).toFixed(2)}R)
            </div>
          </div>
          <div className="p-2 rounded-lg bg-canvas border border-hairline">
            <div className="text-[10px] text-muted font-sans">{isTr ? "Açık / Kapanan" : "Open / Closed"}</div>
            <div className="text-sm font-bold text-ink">
              {k?.open_count ?? 0} / {k?.closed_count ?? 0} · WR %{(k?.win_rate_pct ?? 0).toFixed(0)}
            </div>
          </div>
          <div className="p-2 rounded-lg bg-canvas border border-hairline">
            <div className="text-[10px] text-muted font-sans">{isTr ? "Aktif Kalibrasyon" : "Active Calib"}</div>
            <div className="text-sm font-bold text-long">
              {activeRulesCount} {isTr ? "kural" : "rules"}
            </div>
          </div>
          <div className="p-2 rounded-lg bg-canvas border border-hairline">
            <div className="text-[10px] text-muted font-sans">{isTr ? `Beyin ${brainVerLabel} Dersleri` : "Brain Lessons"}</div>
            <div className="text-sm font-bold text-gold">{totalLessonsBadge}</div>
          </div>
        </div>

        {latestReview && (
          <div className="p-2.5 rounded-lg bg-canvas border border-hairline text-[11px] text-ink leading-relaxed">
            <span className="font-semibold text-gold">
              🧠 AI Kök-Neden (#{latestReview.closed_milestone} · {latestReview.provider}):{" "}
            </span>
            <span className="text-muted">{latestReview.review_tr}</span>
          </div>
        )}
      </section>
    );
  }

  return (
    <section
      data-testid="signal-sim-report-panel"
      className="rounded-xl bg-panel border border-gold/40 overflow-hidden space-y-3 p-3.5 sm:p-4"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm sm:text-base font-semibold text-ink inline-flex items-center gap-1.5">
              <Target className="w-4 h-4 text-gold shrink-0" />
              <span>
                {isTr
                  ? `🎯 Onaylı Sinyal Simülatörü & Beyin ${brainVerLabel} (Triple-Barrier) Öğrenme Raporu`
                  : `Approved Signal Simulator & Brain ${brainVerLabel} (Triple-Barrier) Learning Report`}
              </span>
            </h2>
            <span className="px-2 py-0.5 rounded-full bg-long/10 border border-long/40 text-[10px] font-mono text-long inline-flex items-center gap-1">
              <ShieldCheck className="w-3 h-3" />
              <span>{isTr ? `7/24 Otomatik · Beyin ${brainVerLabel} Senkron · %100 İzole` : "24/7 Zero-Risk Isolated"}</span>
            </span>
          </div>
          <p className="text-[11px] text-muted">
            {isTr
              ? `Her ONAYLI (QUALIFIED) sinyali $100 sanal portföyde gerçek spread/komisyon, %${tp1Pct} TP1 (+${tp1Trig.toFixed(2)}R -> +${beLock.toFixed(2)}R Kilit) · %${runnerPct} ${atrTrail.toFixed(1)}x ATR Runner · EV >= +${evMin.toFixed(2)}R kurallarıyla simüle eder; Beyin ${brainVerLabel} hafızasıyla birleşik çalışır.`
              : `Auto-simulates every QUALIFIED signal on a $100 normalized portfolio with %${tp1Pct} TP1 (+${tp1Trig.toFixed(2)}R -> +${beLock.toFixed(2)}R lock), %${runnerPct} ${atrTrail.toFixed(1)}x ATR Runner & EV >= +${evMin.toFixed(2)}R.`}
          </p>
        </div>

        <button
          type="button"
          onClick={() => void fetchSignalSimReport()}
          className="h-8 px-2.5 rounded-lg bg-elevated hover:bg-hairline border border-hairline text-xs text-ink inline-flex items-center gap-1.5 shrink-0"
        >
          <RefreshCw className="w-3.5 h-3.5 text-gold" />
          <span>{isTr ? "Raporu Yenile" : "Refresh"}</span>
        </button>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-xs font-mono tabular-nums">
        <div className="p-2.5 rounded-lg bg-canvas border border-hairline">
          <div className="text-[10px] text-muted font-sans">{isTr ? "Sanal Portföy ($100 Baz)" : "Virtual Equity"}</div>
          <div className="text-sm font-bold text-ink">
            ${(ve?.current_equity ?? 100).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
          </div>
          <div className={`text-[10px] ${pnlTone(k?.net_pnl_pct ?? 0)}`}>
            {(k?.net_pnl_pct ?? 0) >= 0 ? "+" : ""}%{(k?.net_pnl_pct ?? 0).toFixed(2)}
          </div>
        </div>

        <div className="p-2.5 rounded-lg bg-canvas border border-hairline">
          <div className="text-[10px] text-muted font-sans">{isTr ? "Canlı Sim Net K/Z" : "Net PnL"}</div>
          <div className={`text-sm font-bold ${pnlTone(k?.net_pnl_usd ?? 0)}`}>
            {(k?.net_pnl_usd ?? 0) >= 0 ? "+" : ""}${(k?.net_pnl_usd ?? 0).toFixed(2)}
          </div>
          <div className={`text-[10px] ${pnlTone(k?.net_r ?? 0)}`}>
            {(k?.net_r ?? 0) >= 0 ? "+" : ""}{(k?.net_r ?? 0).toFixed(2)}R ({(k?.expectancy_r ?? 0) >= 0 ? "+" : ""}
            {(k?.expectancy_r ?? 0).toFixed(2)}R/işl)
          </div>
        </div>

        <div className="p-2.5 rounded-lg bg-canvas border border-hairline">
          <div className="text-[10px] text-muted font-sans">{isTr ? "Açık / Kapanan" : "Open / Closed"}</div>
          <div className="text-sm font-bold text-ink">
            {k?.open_count ?? 0} / {k?.closed_count ?? 0}
          </div>
          <div className="text-[10px] text-gold">
            WR %{(k?.win_rate_pct ?? 0).toFixed(1)} ({k?.wins ?? 0}K / {k?.losses ?? 0}Z)
          </div>
        </div>

        <div className="p-2.5 rounded-lg bg-canvas border border-hairline">
          <div className="text-[10px] text-muted font-sans">{isTr ? "Aktif Kalibrasyon" : "Active Rules"}</div>
          <div className="text-sm font-bold text-long">
            {activeRulesCount} {isTr ? "kural" : "rules"}
          </div>
          <div className="text-[10px] text-muted">Hurst + EV ≥ +{evMin.toFixed(2)}R</div>
        </div>

        <div className="p-2.5 rounded-lg bg-canvas border border-hairline">
          <div className="text-[10px] text-muted font-sans">{isTr ? `Beyin ${brainVerLabel} Hafızası` : "Brain Lessons"}</div>
          <div className="text-sm font-bold text-gold">{totalLessonsBadge} ders</div>
          <div className="text-[10px] text-muted">{activePairsCount} Aktif / {poolSize} Havuz Parite</div>
        </div>

        <div className="p-2.5 rounded-lg bg-canvas border border-hairline">
          <div className="text-[10px] text-muted font-sans">{isTr ? "Maliyet & AI Tur" : "Cost & AI Evo"}</div>
          <div className="text-sm font-bold text-ink">-${(k?.total_cost_usd ?? 0).toFixed(2)}</div>
          <div className="text-[10px] text-gold">
            {isTr ? `Sonraki AI: ${k?.next_review_in ?? 5} işl.` : `Next AI: ${k?.next_review_in ?? 5}`}
          </div>
        </div>
      </div>

      {/* Latest Turkish AI Review Banner */}
      <div className="p-3 rounded-xl bg-[#0B0F17] border border-[#1E2636] flex items-start gap-2.5 text-xs">
        <BrainCircuit className="w-4 h-4 text-gold shrink-0 mt-0.5" />
        <div className="space-y-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-gold">
              {latestReview
                ? `Son Türkçe AI Kök-Neden & Kural Ayarı (#${latestReview.closed_milestone} · ${latestReview.provider})`
                : `Beyin ${brainVerLabel} (Meta-Label) Öz-Öğrenme Aktif (${totalLessonsBadge} Kayıtlı İşlem Dersi · ${activeRulesCount} Aktif Kural)`}
            </span>
            {latestReview?.dominant_pathology_tr && (
              <span className={`px-1.5 py-0.5 rounded border text-[10px] font-mono ${pathologyTone(latestReview.dominant_pathology)}`}>
                {latestReview.dominant_pathology_tr}
              </span>
            )}
          </div>
          <p className="text-muted leading-relaxed">
            {latestReview
              ? latestReview.review_tr
              : aiLessons[0]
                ? `${aiLessons[0].lesson_tr} — ${aiLessons[0].applied_fix_tr}`
                : "Onaylı sinyaller canlı akışta açılıp kapandıkça 20 Qlib mikro-yapı özniteliği, Triple-Barrier MFE/MAE sapması ve patoloji sınıfı kaydedilir; her 5 kapanışta kök-neden teşhisi üretilip Purged Embargo evrimi tetiklenir."}
          </p>
        </div>
      </div>

      {/* Sub-Tab Selector */}
      <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar border-b border-hairline pb-2">
        {(
          [
            ["breakdown", `📊 Stil & Parite (${activePairsCount}/${poolSize} Havuz)`],
            ["calibrations", `⚖️ Kalibrasyon (${rep?.active_calibrations.length ?? 0})`],
            ["trades", `📈 İşlemler (${(k?.open_count ?? 0) + (rep?.recent_closed.length ?? 0)})`],
            ["reviews", `🧠 AI Dersleri (${totalLessonsBadge})`],
          ] as [SubTab, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`px-2.5 py-1 rounded-lg text-xs font-medium whitespace-nowrap border transition-colors ${
              subTab === id
                ? "bg-elevated border-gold/50 text-gold font-semibold"
                : "bg-canvas border-hairline text-muted hover:text-ink"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* SUB-TAB 1: Style & Pair Breakdown (All 17 Canonical Pairs + 3 Styles) */}
      {subTab === "breakdown" && (
        <div className="space-y-3">
          {/* Style Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
            {(rep?.by_style ?? []).map((st) => (
              <div key={st.style} className="p-3 rounded-xl bg-canvas border border-hairline space-y-1.5 font-mono text-xs tabular-nums">
                <div className="flex items-center justify-between">
                  <span className="font-sans font-semibold text-ink">{st.style_label_tr || st.style}</span>
                  <span className={`font-bold ${pnlTone(st.net_pnl_usd)}`}>
                    {st.net_pnl_usd >= 0 ? "+" : ""}${st.net_pnl_usd.toFixed(2)}
                  </span>
                </div>
                <div className="flex items-center justify-between text-[11px] text-muted">
                  <span>Canlı Sim: {st.open_count} Açık / {st.closed_count} Kap.</span>
                  <span>
                    {st.closed_count > 0
                      ? `WR %${st.win_rate_pct.toFixed(0)} · PF ${st.profit_factor.toFixed(2)}`
                      : "Canlı sinyal bekliyor"}
                  </span>
                </div>
                <div className="pt-1 border-t border-hairline/60 flex items-center justify-between text-[10px] text-gold/90">
                  <span>🧠 Geçmiş Eğitim ({st.baseline_trades ?? 0} ders)</span>
                  <span>
                    WR %{(st.baseline_win_rate_pct ?? 0).toFixed(0)} · PF {(st.baseline_profit_factor ?? 0).toFixed(2)}
                  </span>
                </div>
              </div>
            ))}
          </div>

          {/* Pair Breakdown: Mobile Cards + Desktop Table */}
          {(rep?.by_pair.length ?? 0) > 0 && (
            <>
              <div className="md:hidden space-y-2 max-h-80 overflow-y-auto">
                {rep!.by_pair.map((p) => (
                  <div key={p.symbol} className="p-2.5 rounded-xl bg-canvas border border-hairline font-mono text-xs tabular-nums space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <span className="font-bold text-ink">{p.symbol}</span>
                        <span className="text-[10px] font-sans text-muted">{p.tier_label_tr}</span>
                      </div>
                      <span className={`font-bold ${pnlTone(p.net_pnl_usd)}`}>
                        {p.has_live_sim
                          ? `${p.net_pnl_usd >= 0 ? "+" : ""}$${p.net_pnl_usd.toFixed(2)} (${p.net_r >= 0 ? "+" : ""}${p.net_r.toFixed(2)}R)`
                          : `WFO PF ${(p.wfo_profit_factor ?? 0).toFixed(2)}`}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[11px] text-muted">
                      <span>Sim: {p.open_count}A / {p.closed_count}K</span>
                      <span>
                        Eğitim Bazı: {p.wfo_trades ?? 0} işl · WR %{(p.wfo_win_rate_pct ?? 0).toFixed(0)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>

              <div className="hidden md:block overflow-x-auto rounded-lg border border-hairline max-h-80">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-canvas text-muted border-b border-hairline sticky top-0">
                    <tr>
                      <th className="py-2 px-3 font-medium">Parite ({activePairsCount} Aktif / {poolSize} Havuz)</th>
                      <th className="py-2 px-2 font-medium">Brain Katmanı</th>
                      <th className="py-2 px-2 font-medium text-right">Canlı (Açık/Kap.)</th>
                      <th className="py-2 px-2 font-medium text-right">Eğitim Bazı (WFO/Ders)</th>
                      <th className="py-2 px-2 font-medium text-right">Baz WR % · PF</th>
                      <th className="py-2 px-3 font-medium text-right">Canlı Sim Net ($ | R)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline/60 font-mono tabular-nums">
                    {rep!.by_pair.map((p) => (
                      <tr key={p.symbol} className="hover:bg-elevated/40">
                        <td className="py-1.5 px-3 font-bold text-ink">{p.symbol}</td>
                        <td className="py-1.5 px-2 font-sans text-[11px] text-muted">{p.tier_label_tr ?? "🟡 İzleme"}</td>
                        <td className="py-1.5 px-2 text-right text-ink">
                          <span className={p.open_count > 0 ? "text-gold font-bold" : ""}>{p.open_count}</span> / {p.closed_count}
                        </td>
                        <td className="py-1.5 px-2 text-right text-muted">{p.wfo_trades ?? 0} ders</td>
                        <td className="py-1.5 px-2 text-right text-gold">
                          %{(p.wfo_win_rate_pct ?? 0).toFixed(1)} · PF {(p.wfo_profit_factor ?? 0).toFixed(2)}
                        </td>
                        <td className={`py-1.5 px-3 text-right font-semibold ${p.has_live_sim ? pnlTone(p.net_pnl_usd) : "text-muted"}`}>
                          {p.has_live_sim
                            ? `${p.net_pnl_usd >= 0 ? "+" : ""}$${p.net_pnl_usd.toFixed(2)} (${p.net_r >= 0 ? "+" : ""}${p.net_r.toFixed(2)}R)`
                            : "Sinyal Bekliyor"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* SUB-TAB 2: Active Confluence Calibrations */}
      {subTab === "calibrations" && (
        <div className="space-y-2">
          {(rep?.active_calibrations.length ?? 0) === 0 ? (
            <div className="p-4 rounded-xl bg-canvas border border-hairline text-center text-xs text-muted">
              Parite/stil başına dersler tamamlandığında otomatik <strong className="text-long">+1.5..+5.0 Bonus</strong> veya{" "}
              <strong className="text-short">-10.0..-2.0 Ceza</strong> Confluence kalibrasyonu devreye girer.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {rep!.active_calibrations.slice(0, 14).map((c) => {
                const label =
                  c.scope_type === "SYMBOL_STYLE"
                    ? `${c.symbol} · ${c.style}`
                    : c.scope_type === "DEAD_HOUR_BLOCK"
                      ? `⏰ ${c.symbol} · ${c.style}`
                      : c.scope_type === "ADAPTIVE_MFE_LOCK"
                        ? `🛡️ ${c.symbol} · MFE Kalkanı`
                        : `${c.engine_key} · ${c.style} · ${c.regime}`;
                return (
                  <div key={c.calib_key} className="p-3 rounded-xl bg-canvas border border-hairline space-y-1 text-xs">
                    <div className="flex items-center justify-between gap-2 font-mono">
                      <span className="font-bold text-ink truncate">{label}</span>
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-bold border shrink-0 ${
                          c.delta_score > 0
                            ? "bg-long/15 border-long/40 text-long"
                            : c.delta_score < 0
                              ? "bg-short/15 border-short/40 text-short"
                              : "bg-elevated border-hairline text-muted"
                        }`}
                      >
                        {c.delta_score > 0 ? "+" : ""}
                        {c.delta_score.toFixed(1)}p
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[11px] font-mono text-muted">
                      <span>{c.closed_trades} örneklem · WR %{c.win_rate_pct.toFixed(0)} · PF {c.profit_factor.toFixed(2)}</span>
                      <span>Beklenti {c.expectancy_r >= 0 ? "+" : ""}{c.expectancy_r.toFixed(2)}R</span>
                    </div>
                    <div className="text-[11px] text-muted truncate">{c.reason_tr}</div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* SUB-TAB 3: Open & Recent Closed Simulated Signal Trades */}
      {subTab === "trades" && (
        <div className="space-y-2.5">
          {(rep?.open_trades.length ?? 0) === 0 && (rep?.recent_closed.length ?? 0) === 0 ? (
            <div className="p-4 rounded-xl bg-canvas border border-hairline text-center text-xs text-muted">
              Canlı tarayıcıda yeni bir <strong className="text-gold">ONAYLI (QUALIFIED)</strong> sinyal oluştuğunda otomatik $100 bazlı sanal pozisyon açılır.
            </div>
          ) : (
            <>
              <div className="md:hidden space-y-2">
                {[...(rep?.open_trades ?? []), ...(rep?.recent_closed ?? []).slice(0, 12)].map((t) => {
                  const pnlUsd = t.status === "OPEN" ? t.realized_pnl + t.unrealized_pnl : t.realized_pnl;
                  return (
                    <div key={t.id} className="p-2.5 rounded-xl bg-canvas border border-hairline space-y-1.5 font-mono text-xs tabular-nums">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5">
                          <span className="font-bold text-ink">{t.symbol}</span>
                          <span className={t.direction === "BUY" ? "text-long font-bold" : "text-short font-bold"}>
                            {formatShortDirection(t.direction, locale)}
                          </span>
                          <span className="text-[10px] px-1.5 py-0.2 rounded bg-elevated text-gold">{t.style}</span>
                        </div>
                        <span className={`font-bold ${pnlTone(pnlUsd)}`}>
                          {pnlUsd >= 0 ? "+" : ""}${pnlUsd.toFixed(2)} ({t.pnl_r >= 0 ? "+" : ""}{t.pnl_r.toFixed(2)}R)
                        </span>
                      </div>
                      <div className="flex items-center justify-between text-[10px] text-muted">
                        <span>Giriş {t.entry_price} → {t.current_price}</span>
                        <span>MFE +{t.mfe_r.toFixed(2)}R / MAE -{t.mae_r.toFixed(2)}R</span>
                      </div>
                      <div className="flex items-center justify-between gap-2 font-sans text-[10px]">
                        <span className="text-muted">
                          {t.status === "OPEN" ? "AÇIK (Canlı İzleniyor)" : t.exit_reason}
                        </span>
                        {t.pathology_label_tr && (
                          <span className={`px-1.5 py-0.5 rounded border ${pathologyTone(t.pathology)}`}>
                            {t.pathology_label_tr}
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="hidden md:block overflow-x-auto rounded-lg border border-hairline max-h-72">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-canvas text-muted border-b border-hairline sticky top-0">
                    <tr>
                      <th className="py-2 px-3 font-medium">Parite / Stil</th>
                      <th className="py-2 px-2 font-medium">Durum / Çıkış</th>
                      <th className="py-2 px-2 font-medium text-right">Giriş → Son</th>
                      <th className="py-2 px-2 font-medium text-right">MFE / MAE</th>
                      <th className="py-2 px-2 font-medium">Patoloji Teşhisi</th>
                      <th className="py-2 px-3 font-medium text-right">Net Kâr ($ | R)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline/60 font-mono tabular-nums">
                    {[...(rep?.open_trades ?? []), ...(rep?.recent_closed ?? []).slice(0, 20)].map((t) => {
                      const pnlUsd = t.status === "OPEN" ? t.realized_pnl + t.unrealized_pnl : t.realized_pnl;
                      return (
                        <tr key={t.id} className="hover:bg-elevated/40">
                          <td className="py-1.5 px-3">
                            <span className="font-bold text-ink">{t.symbol}</span>{" "}
                            <span className={t.direction === "BUY" ? "text-long" : "text-short"}>
                              {formatShortDirection(t.direction, locale)}
                            </span>{" "}
                            <span className="text-[10px] text-gold">{t.style}</span>
                          </td>
                          <td className="py-1.5 px-2 font-sans text-[11px] text-muted">
                            {t.status === "OPEN" ? (
                              <span className="text-long font-semibold">AÇIK {t.tp1_hit ? "(TP1 ✓)" : ""}</span>
                            ) : (
                              t.exit_reason
                            )}
                          </td>
                          <td className="py-1.5 px-2 text-right text-ink">
                            {t.entry_price} → {t.current_price}
                          </td>
                          <td className="py-1.5 px-2 text-right text-muted">
                            +{t.mfe_r.toFixed(2)}R / -{t.mae_r.toFixed(2)}R
                          </td>
                          <td className="py-1.5 px-2 font-sans">
                            {t.pathology_label_tr ? (
                              <span className={`px-1.5 py-0.5 rounded border text-[10px] ${pathologyTone(t.pathology)}`}>
                                {t.pathology_label_tr}
                              </span>
                            ) : (
                              <span className="text-muted text-[11px]">Canlı</span>
                            )}
                          </td>
                          <td className={`py-1.5 px-3 text-right font-semibold ${pnlTone(pnlUsd)}`}>
                            {pnlUsd >= 0 ? "+" : ""}${pnlUsd.toFixed(2)} ({t.pnl_r >= 0 ? "+" : ""}{t.pnl_r.toFixed(2)}R)
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* SUB-TAB 4: Unified Turkish AI Post-Mortem Reviews + Brain v9 Trade Lessons */}
      {subTab === "reviews" && (
        <div className="space-y-3 max-h-96 overflow-y-auto pr-1">
          {(rep?.ai_reviews.length ?? 0) > 0 && (
            <div className="space-y-2">
              {rep!.ai_reviews.map((rev) => (
                <div key={rev.id} className="p-3 rounded-xl bg-canvas border border-gold/40 space-y-1.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-gold inline-flex items-center gap-1.5">
                      <Sparkles className="w-3.5 h-3.5" />
                      <span>Kök-Neden Eşiği #{rev.closed_milestone} · {rev.provider}</span>
                    </span>
                    <span className="font-mono text-[11px] text-muted">
                      WR %{rev.win_rate_pct.toFixed(1)} · PF {rev.profit_factor.toFixed(2)} · {rev.net_r >= 0 ? "+" : ""}
                      {rev.net_r.toFixed(2)}R
                    </span>
                  </div>
                  <p className="text-ink/90 leading-relaxed">{rev.review_tr}</p>
                </div>
              ))}
            </div>
          )}

          {aiLessons.length > 0 ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {aiLessons.map((lsn) => (
                <div key={lsn.id} className="p-3 rounded-xl bg-canvas border border-hairline space-y-1.5 text-xs">
                  <div className="flex items-center justify-between gap-2 font-mono">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="font-bold text-ink">{lsn.symbol}</span>
                      <span className={lsn.direction === "BUY" ? "text-long font-semibold" : "text-short font-semibold"}>
                        {lsn.direction === "BUY" ? "AL" : "SAT"}
                      </span>
                      <span className="text-[10px] text-muted truncate">{lsn.style_label_tr}</span>
                    </div>
                    <span className={`font-bold shrink-0 ${pnlTone(lsn.pnl_r)}`}>
                      {lsn.pnl_r >= 0 ? "+" : ""}
                      {lsn.pnl_r.toFixed(2)}R
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2 text-[10px]">
                    <span className={`px-1.5 py-0.5 rounded border font-mono ${pathologyTone(lsn.pathology)}`}>
                      {lsn.pathology_label_tr}
                    </span>
                    <span className="font-mono text-muted">
                      MFE +{lsn.mfe_r.toFixed(2)}R / MAE -{lsn.mae_r.toFixed(2)}R
                    </span>
                  </div>
                  <p className="text-[11px] text-ink/90 leading-snug">{lsn.lesson_tr}</p>
                  <div className="text-[10px] text-gold/90">🛠️ {lsn.applied_fix_tr}</div>
                </div>
              ))}
            </div>
          ) : (
            (rep?.ai_reviews.length ?? 0) === 0 && (
              <div className="p-4 rounded-xl bg-canvas border border-hairline text-center text-xs text-muted">
                Beyin {brainVerLabel} (Triple-Barrier) ders hafızası ilk taramayla birlikte burada Türkçe kök-neden dersleri olarak listelenir.
              </div>
            )
          )}
        </div>
      )}
    </section>
  );
}
