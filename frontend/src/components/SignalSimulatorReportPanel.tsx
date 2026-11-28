"use client";

import { useEffect, useState } from "react";
import { BrainCircuit, RefreshCw, ShieldCheck, Sliders, Sparkles, Target, TrendingUp } from "lucide-react";
import { formatShortDirection } from "@/lib/i18n";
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
  const activeCalibs = (rep?.active_calibrations ?? []).filter((c) => Math.abs(c.delta_score) >= 0.1);
  const activeRulesCount = k?.active_rules_count ?? activeCalibs.length;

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
                ? "🎯 Onaylı Sinyal Simülatörü & AI Öz-Öğrenme Özeti"
                : "🎯 Approved Signal Simulator & AI Self-Learning"}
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
            <div className="text-[10px] text-muted font-sans">{isTr ? "Komisyon Sonrası PF" : "Post-Fee PF"}</div>
            <div className="text-sm font-bold text-gold">{(k?.profit_factor ?? 0).toFixed(2)}</div>
          </div>
          <div className="p-2 rounded-lg bg-canvas border border-hairline">
            <div className="text-[10px] text-muted font-sans">{isTr ? "Aktif Kalibrasyon" : "Active Calib"}</div>
            <div className="text-sm font-bold text-long">
              {activeRulesCount} {isTr ? "kural" : "rules"}
            </div>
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
            <Target className="w-4 h-4 text-gold shrink-0" />
            <h2 className="text-sm sm:text-base font-semibold text-ink">
              {isTr
                ? "🎯 Onaylı Sinyal Simülatörü & AI Öğrenme Raporu"
                : "🎯 Approved Signal Simulator & AI Learning Report"}
            </h2>
            <span className="px-2 py-0.5 rounded-full bg-long/10 border border-long/40 text-[10px] font-mono text-long inline-flex items-center gap-1">
              <ShieldCheck className="w-3 h-3" />
              <span>{isTr ? "7/24 Otomatik · Gerçek Borsadan %100 İzole" : "24/7 Zero-Risk Isolated"}</span>
            </span>
          </div>
          <p className="text-[11px] text-muted">
            {isTr
              ? "Borsa oto-işlem kapalı olsa bile her ONAYLI (QUALIFIED) sinyali gerçek komisyon/spread, %35 TP1 (+0.25R BE), %35 TP2 ve 2.2x ATR Chandelier iz süren stopla simüle eder; her kapanışta AI Beynini ve Confluence puanlarını kalibre eder."
              : "Auto-simulates every QUALIFIED signal with real spread/fees, 35% TP1 (+0.25R BE), 35% TP2, and 2.2x ATR Chandelier trailing, feeding closed lessons into AI calibration."}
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
          <div className="text-[10px] text-muted font-sans">{isTr ? "Sanal Portföy" : "Virtual Equity"}</div>
          <div className="text-sm font-bold text-ink">
            ${(ve?.current_equity ?? 100).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
          </div>
          <div className={`text-[10px] ${pnlTone(k?.net_pnl_pct ?? 0)}`}>
            {(k?.net_pnl_pct ?? 0) >= 0 ? "+" : ""}%{(k?.net_pnl_pct ?? 0).toFixed(2)}
          </div>
        </div>

        <div className="p-2.5 rounded-lg bg-canvas border border-hairline">
          <div className="text-[10px] text-muted font-sans">{isTr ? "Net Kâr / Zarar" : "Net PnL"}</div>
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
          <div className="text-[10px] text-muted font-sans">{isTr ? "Net Kâr Faktörü" : "Post-Fee PF"}</div>
          <div className={`text-sm font-bold ${(k?.profit_factor ?? 0) >= 1.2 ? "text-long" : "text-gold"}`}>
            {(k?.profit_factor ?? 0).toFixed(2)}
          </div>
          <div className="text-[10px] text-muted">
            +{k?.avg_win_r?.toFixed(2) ?? "0.00"}R / {k?.avg_loss_r?.toFixed(2) ?? "0.00"}R
          </div>
        </div>

        <div className="p-2.5 rounded-lg bg-canvas border border-hairline">
          <div className="text-[10px] text-muted font-sans">{isTr ? "Ort. MFE / MAE" : "Avg MFE / MAE"}</div>
          <div className="text-sm font-bold text-long">+{(k?.avg_mfe_r ?? 0).toFixed(2)}R</div>
          <div className="text-[10px] text-short">-{(k?.avg_mae_r ?? 0).toFixed(2)}R ters sapma</div>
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
                : "AI Öz-Öğrenme Kök-Neden Analizi (Her 5 Kapanan Sinyalde Otomatik)"}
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
              : "Onaylı sinyaller canlı akışta açılıp kapandıkça 13 ML özniteliği, MFE/MAE sapması ve patoloji sınıfı kaydedilir; her 5 kapanışta kök-neden teşhisi üretilip Bayezyen evrim tetiklenir."}
          </p>
        </div>
      </div>

      {/* Sub-Tab Selector */}
      <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar border-b border-hairline pb-2">
        {(
          [
            ["breakdown", `📊 Stil & Parite (${rep?.by_pair.length ?? 0})`],
            ["calibrations", `⚖️ Kalibrasyon (${rep?.active_calibrations.length ?? 0})`],
            ["trades", `📈 İşlemler (${(k?.open_count ?? 0) + (rep?.recent_closed.length ?? 0)})`],
            ["reviews", `🧠 AI Dersleri (${rep?.ai_reviews.length ?? 0})`],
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

      {/* SUB-TAB 1: Style & Pair Breakdown */}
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
                  <span>Açık {st.open_count} · Kapanan {st.closed_count}</span>
                  <span>WR %{st.win_rate_pct.toFixed(0)} · PF {st.profit_factor.toFixed(2)}</span>
                </div>
                <div className="flex items-center justify-between text-[10px] text-muted">
                  <span>Net {st.net_r >= 0 ? "+" : ""}{st.net_r.toFixed(2)}R</span>
                  <span>MFE +{st.avg_mfe_r.toFixed(2)}R / MAE -{st.avg_mae_r.toFixed(2)}R</span>
                </div>
              </div>
            ))}
          </div>

          {/* Pair Breakdown: Mobile Cards + Desktop Table */}
          {(rep?.by_pair.length ?? 0) > 0 && (
            <>
              <div className="md:hidden space-y-2">
                {rep!.by_pair.map((p) => (
                  <div key={p.symbol} className="p-2.5 rounded-xl bg-canvas border border-hairline font-mono text-xs tabular-nums space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-ink">{p.symbol}</span>
                      <span className={`font-bold ${pnlTone(p.net_pnl_usd)}`}>
                        {p.net_pnl_usd >= 0 ? "+" : ""}${p.net_pnl_usd.toFixed(2)} ({p.net_r >= 0 ? "+" : ""}{p.net_r.toFixed(2)}R)
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[11px] text-muted">
                      <span>Açık: {p.open_count} · Kapanan: {p.closed_count}</span>
                      <span>WR %{p.win_rate_pct.toFixed(0)} · PF {p.profit_factor.toFixed(2)}</span>
                    </div>
                  </div>
                ))}
              </div>

              <div className="hidden md:block overflow-x-auto rounded-lg border border-hairline">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-canvas text-muted border-b border-hairline">
                    <tr>
                      <th className="py-2 px-3 font-medium">Parite</th>
                      <th className="py-2 px-2 font-medium text-right">Açık</th>
                      <th className="py-2 px-2 font-medium text-right">Kapanan</th>
                      <th className="py-2 px-2 font-medium text-right">WR %</th>
                      <th className="py-2 px-2 font-medium text-right">PF</th>
                      <th className="py-2 px-2 font-medium text-right">MFE / MAE</th>
                      <th className="py-2 px-3 font-medium text-right">Net Kâr ($ | R)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline/60 font-mono tabular-nums">
                    {rep!.by_pair.map((p) => (
                      <tr key={p.symbol} className="hover:bg-elevated/40">
                        <td className="py-1.5 px-3 font-bold text-ink">{p.symbol}</td>
                        <td className="py-1.5 px-2 text-right text-gold">{p.open_count}</td>
                        <td className="py-1.5 px-2 text-right text-ink">{p.closed_count}</td>
                        <td className="py-1.5 px-2 text-right text-ink">%{p.win_rate_pct.toFixed(1)}</td>
                        <td className="py-1.5 px-2 text-right text-gold">{p.profit_factor.toFixed(2)}</td>
                        <td className="py-1.5 px-2 text-right text-muted">
                          +{p.avg_mfe_r.toFixed(2)}R / -{p.avg_mae_r.toFixed(2)}R
                        </td>
                        <td className={`py-1.5 px-3 text-right font-semibold ${pnlTone(p.net_pnl_usd)}`}>
                          {p.net_pnl_usd >= 0 ? "+" : ""}${p.net_pnl_usd.toFixed(2)} ({p.net_r >= 0 ? "+" : ""}{p.net_r.toFixed(2)}R)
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
              Parite/stil başına en az 5 kapanan onaylı sinyal tamamlandığında otomatik <strong className="text-long">+1.5..+5.0 Bonus</strong> veya{" "}
              <strong className="text-short">-10.0..-2.0 Ceza</strong> Confluence kalibrasyonu devreye girer.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {rep!.active_calibrations.slice(0, 12).map((c) => {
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
                      <span>{c.closed_trades} işl · WR %{c.win_rate_pct.toFixed(0)} · PF {c.profit_factor.toFixed(2)}</span>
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
              Canlı tarayıcıda yeni bir <strong className="text-gold">ONAYLI (QUALIFIED)</strong> sinyal oluştuğunda otomatik sanal pozisyon açılır.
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

      {/* SUB-TAB 4: Turkish AI Root-Cause Reviews */}
      {subTab === "reviews" && (
        <div className="space-y-2">
          {(rep?.ai_reviews.length ?? 0) === 0 ? (
            <div className="p-4 rounded-xl bg-canvas border border-hairline text-center text-xs text-muted">
              İlk 5 simüle sinyal işlemi kapandığında Türkçe AI Kök-Neden ve Kural Ayarı geçmişi burada listelenir.
            </div>
          ) : (
            rep!.ai_reviews.map((rev) => (
              <div key={rev.id} className="p-3 rounded-xl bg-canvas border border-hairline space-y-1.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-gold inline-flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>Eşik #{rev.closed_milestone} · {rev.provider}</span>
                  </span>
                  <span className="font-mono text-[11px] text-muted">
                    WR %{rev.win_rate_pct.toFixed(1)} · PF {rev.profit_factor.toFixed(2)} · {rev.net_r >= 0 ? "+" : ""}
                    {rev.net_r.toFixed(2)}R
                  </span>
                </div>
                <p className="text-ink/90 leading-relaxed">{rev.review_tr}</p>
              </div>
            ))
          )}
        </div>
      )}
    </section>
  );
}
