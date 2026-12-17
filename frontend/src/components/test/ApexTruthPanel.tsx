"use client";

import { useCallback, useEffect, useState } from "react";
import {
  apexApi,
  type ApexPairCard,
  type ApexRuntimeConfig,
  type ApexStateResponse,
} from "@/lib/apexApi";

function fmtSignedR(v: number | undefined | null, digits = 2): string {
  if (v === undefined || v === null || !Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}R`;
}

function fmtTsTr(ts: number | null | undefined): string {
  if (!ts || ts <= 0) return "—";
  try {
    return new Date(ts * 1000).toLocaleString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "—";
  }
}

export function ApexTruthPanel({ onConfigChanged }: { onConfigChanged?: () => void }) {
  const [state, setState] = useState<ApexStateResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [showDisabledPairs, setShowDisabledPairs] = useState(false);

  const load = useCallback(async () => {
    try {
      const next = await apexApi.getState();
      setState(next);
      setStatusMsg(null);
    } catch {
      setStatusMsg("APEX durumu şu an yenilenemedi; arka planda tekrar denenecek.");
    }
  }, []);

  useEffect(() => {
    void load();
    const id = window.setInterval(() => void load(), 15_000);
    return () => window.clearInterval(id);
  }, [load]);

  const patchConfig = async (patch: Partial<ApexRuntimeConfig>) => {
    setBusy(true);
    try {
      const next = await apexApi.updateConfig(patch);
      setState(next);
      setStatusMsg(null);
      onConfigChanged?.();
    } catch {
      setStatusMsg("APEX ayarı kaydedilemedi; lütfen tekrar deneyin.");
    } finally {
      setBusy(false);
    }
  };

  if (!state) {
    return (
      <section
        data-testid="apex-truth-panel"
        className="rounded-2xl border border-[#38BDF8]/35 bg-panel p-4 text-xs"
      >
        <div className="flex items-center justify-between">
          <span className="font-semibold text-[#38BDF8]">◈ APEX (APEX_TRUTH_V2) Sıfır-Halüsinasyon Motoru</span>
          <span className="text-muted">{statusMsg ?? "APEX motor verisi hazırlanıyor…"}</span>
        </div>
      </section>
    );
  }

  const { config: cfg, research_summary: rs, forward_scorecard: fwd, ledger_health: lh } = state;
  const activePairs = state.pairs.filter((p) => p.supported);
  const gatedPairs = state.pairs.filter((p) => !p.supported);
  const visiblePairs: ApexPairCard[] = showDisabledPairs ? state.pairs : activePairs;

  return (
    <section
      data-testid="apex-truth-panel"
      className="rounded-2xl border border-[#38BDF8]/40 bg-panel p-4 text-xs space-y-3"
    >
      {/* 1. Master ON/OFF, Alerts Gate & Strictness Header */}
      <div className="flex flex-wrap items-center gap-2.5">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-extrabold text-[#38BDF8]">
              ◈ APEX ({state.engine_version || "APEX_TRUTH_V2"}) — İzole Çift Yönlü (AL+SAT) Sıfır-Halüsinasyon Motoru
            </h2>
            <span
              className={`rounded-full px-2.5 py-0.5 font-semibold ${
                cfg.enabled
                  ? "bg-emerald-500/15 text-emerald-300 border border-emerald-400/40"
                  : "bg-elevated text-muted border border-hairline"
              }`}
            >
              {cfg.enabled ? "● Ana Şalter: Açık" : "○ Ana Şalter: Kapalı (Sıfır Tüketim)"}
            </span>
          </div>
          <p className="mt-0.5 text-[11px] text-muted">
            Yalnızca kapanmış mumlarda çift yönlü (AL+SAT) üç dikgen arketip (Sıkışma Kırılımı + Trend İçi Süpürme + Yapısal CHoCH Dönüşü)
            ve komisyon korumalı (+1.5R %50 / +3.0R) kötümser SL-öncelikli yürütme. Diğer motorlardan (%100) bağımsız çalışır.
          </p>
        </div>

        <button
          type="button"
          data-testid="apex-master-toggle"
          disabled={busy}
          aria-pressed={cfg.enabled}
          onClick={() => void patchConfig({ enabled: !cfg.enabled })}
          className={`rounded-xl px-4 py-2 text-xs font-extrabold transition disabled:opacity-50 ${
            cfg.enabled
              ? "bg-short/15 text-short border border-short/40 hover:bg-short/25"
              : "bg-[#38BDF8] text-[#04101C] hover:brightness-110"
          }`}
        >
          {cfg.enabled ? "■ APEX Kapat" : "▶ APEX Aç"}
        </button>
      </div>

      {/* Independent Switches Row */}
      <div className="flex flex-wrap items-center gap-2 border-t border-hairline pt-2.5 text-[11px]">
        <button
          type="button"
          data-testid="apex-alerts-toggle"
          disabled={busy || !cfg.enabled}
          aria-pressed={cfg.alerts_enabled}
          onClick={() => void patchConfig({ alerts_enabled: !cfg.alerts_enabled })}
          className={`rounded-lg border px-2.5 py-1 font-semibold transition disabled:opacity-45 ${
            cfg.alerts_enabled && cfg.enabled
              ? "border-emerald-400/60 bg-emerald-500/15 text-emerald-200"
              : "border-hairline bg-elevated text-muted hover:text-ink"
          }`}
        >
          {cfg.alerts_enabled ? "🔔 WhatsApp / Telefon Bildirimi: Açık" : "🔕 WhatsApp / Telefon Bildirimi: Kapalı"}
        </button>

        <button
          type="button"
          data-testid="apex-test-trader-toggle"
          disabled={busy || !cfg.enabled}
          aria-pressed={cfg.test_trader_enabled}
          onClick={() => void patchConfig({ test_trader_enabled: !cfg.test_trader_enabled })}
          className={`rounded-lg border px-2.5 py-1 font-semibold transition disabled:opacity-45 ${
            cfg.test_trader_enabled && cfg.enabled
              ? "border-[#38BDF8]/60 bg-[#38BDF8]/15 text-[#38BDF8]"
              : "border-hairline bg-elevated text-muted hover:text-ink"
          }`}
        >
          {cfg.test_trader_enabled ? "✓ $100 Simülasyon İşlemcisi: Açık" : "$100 Simülasyon İşlemcisi: Kapalı"}
        </button>

        <div className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-canvas p-0.5 ml-auto">
          <button
            type="button"
            data-testid="apex-mode-institutional"
            disabled={busy}
            onClick={() => void patchConfig({ strictness_mode: "INSTITUTIONAL" })}
            className={`rounded-md px-2 py-0.5 font-semibold transition ${
              cfg.strictness_mode === "INSTITUTIONAL"
                ? "bg-[#38BDF8]/20 text-[#38BDF8] border border-[#38BDF8]/40"
                : "text-muted hover:text-ink"
            }`}
          >
            Kurumsal (Sıkı)
          </button>
          <button
            type="button"
            data-testid="apex-mode-balanced"
            disabled={busy}
            onClick={() => void patchConfig({ strictness_mode: "BALANCED" })}
            className={`rounded-md px-2 py-0.5 font-semibold transition ${
              cfg.strictness_mode === "BALANCED"
                ? "bg-gold/20 text-gold border border-gold/40"
                : "text-muted hover:text-ink"
            }`}
          >
            Dengeli
          </button>
        </div>
      </div>

      {statusMsg && <div className="text-[11px] text-amber-300">{statusMsg}</div>}

      {/* 2. Walk-Forward Research Proof vs Live Forward-Only Scorecard */}
      <div className="grid gap-3 md:grid-cols-2">
        <div
          data-testid="apex-walk-forward-card"
          className="rounded-xl border border-hairline bg-elevated/35 p-3 space-y-1.5"
        >
          <div className="flex items-center justify-between">
            <span className="font-semibold text-ink">Araştırma Kanıtı (Walk-Forward 2024–2026)</span>
            <span className="rounded bg-[#38BDF8]/15 px-2 py-0.5 font-mono text-[10px] text-[#38BDF8]">
              1.5x Stresli Maliyet · SL-Öncelikli
            </span>
          </div>
          <p className="text-[10.5px] text-muted leading-snug">
            2021–2023 keşif penceresinde çift yönlü (AL+SAT) seçilip 31 gün embargo sonrası dokunulmamış 2024–2026 verisinde
            aktif kadans (1s/2s ≥30, 2026 ≥8, her iki yön ≥4), 1.5x stresli PF ≥ 1.25 (normal ≥ 1.35) ve E[R] &gt; +0.12R kapısını geçen pariteler aktifleşir.
          </p>
          <div className="grid grid-cols-4 gap-1.5 pt-1 font-mono">
            <div className="rounded-lg bg-canvas/80 px-2 py-1.5">
              <div className="text-[10px] font-sans text-muted">Aktif Parite</div>
              <div className="text-sm font-bold text-[#38BDF8]">
                {rs.supported_pairs_count}/{rs.tested_pairs_count}
              </div>
            </div>
            <div className="rounded-lg bg-canvas/80 px-2 py-1.5">
              <div className="text-[10px] font-sans text-muted">OOS İşlem</div>
              <div className="text-sm font-bold text-ink">{rs.portfolio_oos_trades_stressed}</div>
            </div>
            <div className="rounded-lg bg-canvas/80 px-2 py-1.5">
              <div className="text-[10px] font-sans text-muted">OOS İsabet</div>
              <div className="text-sm font-bold text-ink">%{rs.portfolio_oos_win_rate_pct.toFixed(1)}</div>
            </div>
            <div className="rounded-lg bg-canvas/80 px-2 py-1.5">
              <div className="text-[10px] font-sans text-muted">OOS Net / Beklenti</div>
              <div className="text-sm font-bold text-long">
                {fmtSignedR(rs.portfolio_oos_net_r_stressed, 1)} ({fmtSignedR(rs.portfolio_oos_expectancy_r_stressed, 2)})
              </div>
            </div>
          </div>
        </div>

        <div
          data-testid="apex-forward-scorecard"
          className="rounded-xl border border-hairline bg-elevated/35 p-3 space-y-1.5"
        >
          <div className="flex items-center justify-between">
            <span className="font-semibold text-ink">Canlı İleriye Dönük (Forward) Karne</span>
            <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
              Geçmişten Doldurma Yok
            </span>
          </div>
          <p className="text-[10.5px] text-muted leading-snug">
            Kayıt anından ({fmtTsTr(state.registered_forward_ts)}) sonra yalnızca canlı kapanan mumlarda üretilen
            değiştirilemez (append-only) sinyallerin net performansı. Stop olan sinyaller asla silinmez.
          </p>
          <div className="grid grid-cols-4 gap-1.5 pt-1 font-mono">
            <div className="rounded-lg bg-canvas/80 px-2 py-1.5">
              <div className="text-[10px] font-sans text-muted">Kapanan / Açık</div>
              <div className="text-sm font-bold text-ink">
                {fwd.count} / {fwd.open_count}
              </div>
            </div>
            <div className="rounded-lg bg-canvas/80 px-2 py-1.5">
              <div className="text-[10px] font-sans text-muted">İsabet / PF</div>
              <div className="text-sm font-bold text-ink">
                {fwd.count > 0 ? `%${fwd.win_rate_pct.toFixed(0)} · ${fwd.profit_factor.toFixed(2)}` : "Ölçülüyor"}
              </div>
            </div>
            <div className="rounded-lg bg-canvas/80 px-2 py-1.5">
              <div className="text-[10px] font-sans text-muted">Beklenti (Ort R)</div>
              <div className={`text-sm font-bold ${fwd.expectancy_r >= 0 ? "text-long" : "text-short"}`}>
                {fwd.count > 0 ? fmtSignedR(fwd.expectancy_r, 2) : "0.00R"}
              </div>
            </div>
            <div className="rounded-lg bg-canvas/80 px-2 py-1.5">
              <div className="text-[10px] font-sans text-muted">Net R / Maks DD</div>
              <div className={`text-sm font-bold ${fwd.net_r >= 0 ? "text-long" : "text-short"}`}>
                {fwd.count > 0 ? `${fmtSignedR(fwd.net_r, 1)} / ${fwd.max_dd_r.toFixed(1)}R` : "0.0R"}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 3. Per-Pair Regime & Veto X-Ray Table */}
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-ink">
            Canlı Parite Rejim &amp; Veto X-Ray Tablosu ({activePairs.length} aktif doğrulanan, {gatedPairs.length} dürüstlük kilidi)
          </h3>
          <button
            type="button"
            data-testid="apex-toggle-disabled-pairs"
            onClick={() => setShowDisabledPairs(!showDisabledPairs)}
            className="rounded-lg border border-hairline bg-elevated px-2.5 py-1 text-[11px] text-muted hover:text-ink"
          >
            {showDisabledPairs
              ? "Kilitli pariteleri gizle"
              : `Araştırma kapısını geçemeyen ${gatedPairs.length} pariteyi de göster`}
          </button>
        </div>

        <div className="overflow-x-auto rounded-xl border border-hairline">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-elevated/60 text-[10.5px] text-muted">
                <th className="px-2.5 py-1.5 font-medium">Parite</th>
                <th className="px-2.5 py-1.5 font-medium">Canlı Durum</th>
                <th className="px-2.5 py-1.5 font-medium">Rejim (ER / CHOP)</th>
                <th className="px-2.5 py-1.5 font-medium text-right">OOS PF / DSR</th>
                <th className="px-2.5 py-1.5 font-medium">Türkçe Nedensel Açıklama / Veto Nedeni</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline">
              {visiblePairs.map((p) => {
                const oos = p.research_oos;
                const xr = p.xray;
                return (
                  <tr key={p.symbol} className={p.supported ? "bg-canvas/40" : "bg-canvas/15 opacity-75"}>
                    <td className="px-2.5 py-2 font-mono font-semibold text-ink whitespace-nowrap">
                      {p.symbol}{" "}
                      <span className="text-[10px] text-muted font-normal">({p.timeframe})</span>
                      {p.supported && (
                        <span className="ml-1.5 rounded bg-[#38BDF8]/15 px-1 py-0 text-[9.5px] font-bold text-[#38BDF8]">
                          AL+SAT
                        </span>
                      )}
                    </td>
                    <td className="px-2.5 py-2 whitespace-nowrap">
                      <span
                        className={`rounded-md px-2 py-0.5 text-[10.5px] font-semibold ${
                          xr.status_code.startsWith("SIGNAL_BUY")
                            ? "bg-long/15 text-long"
                            : xr.status_code.startsWith("SIGNAL_SELL")
                              ? "bg-short/15 text-short"
                              : p.supported
                                ? "bg-amber-500/15 text-amber-200"
                                : "bg-elevated text-muted"
                        }`}
                      >
                        {xr.status_badge_tr}
                      </span>
                    </td>
                    <td className="px-2.5 py-2 font-mono text-[11px] text-ink/90 whitespace-nowrap">
                      {p.supported && xr.bar_ts > 0
                        ? `${xr.regime_label_tr} (${xr.er20.toFixed(2)} / ${xr.chop14.toFixed(0)})`
                        : xr.regime_label_tr}
                    </td>
                    <td className="px-2.5 py-2 text-right font-mono text-[11px] whitespace-nowrap">
                      <span className={p.supported ? "text-long font-semibold" : "text-muted"}>
                        PF {(oos.profit_factor ?? 0).toFixed(2)} · DSR {(oos.deflated_sharpe_ratio ?? 0).toFixed(2)}
                      </span>
                    </td>
                    <td className="px-2.5 py-2 text-[11px] text-muted leading-snug">
                      {xr.summary_tr || p.status_tr}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* 4. Recent Signals & Veto Telemetry Footer */}
      <div className="grid gap-3 md:grid-cols-2 pt-1">
        <div className="rounded-xl border border-hairline bg-canvas/50 p-2.5">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="font-semibold text-ink">Son Değiştirilemez APEX Sinyalleri</span>
            <span className="font-mono text-[10px] text-muted">
              Defter: {lh.signals_rows}/{lh.signals_cap}
            </span>
          </div>
          {state.recent_signals.length === 0 ? (
            <p className="text-[11px] text-muted">
              Henüz kayıtlı sinyal yok; aktif paritelerde ({state.supported_symbols.join(", ") || "doğrulanmış pariteler"}) kapanmış mum 3 sütun onayı bekleniyor.
            </p>
          ) : (
            <ul className="max-h-36 space-y-1 overflow-y-auto divide-y divide-hairline/60">
              {state.recent_signals.slice(0, 8).map((s) => (
                <li key={s.id} className="pt-1 first:pt-0 text-[11px] flex flex-wrap items-center gap-1.5">
                  <span
                    className={`rounded px-1.5 py-0.2 font-mono text-[10px] font-bold ${
                      s.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                    }`}
                  >
                    {s.direction === "BUY" ? "AL" : "SAT"}
                  </span>
                  <span className="font-semibold text-ink">
                    {s.symbol} ({s.timeframe})
                  </span>
                  <span className="font-mono text-muted">{fmtTsTr(s.entry_ts)}</span>
                  <span className="ml-auto font-mono font-semibold text-ink">{s.outcome_label_tr}</span>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="rounded-xl border border-hairline bg-canvas/50 p-2.5">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="font-semibold text-ink">Son Türkçe Veto Telemetrisi</span>
            <span className="font-mono text-[10px] text-muted">
              Kayıt: {lh.vetoes_rows}/{lh.vetoes_cap}
            </span>
          </div>
          {state.recent_vetoes.length === 0 ? (
            <p className="text-[11px] text-muted">
              Yeni kapanan mum veto günlükleri tarama tamamlandıkça burada listelenir.
            </p>
          ) : (
            <ul className="max-h-36 space-y-1 overflow-y-auto divide-y divide-hairline/60">
              {state.recent_vetoes.slice(0, 8).map((v) => (
                <li key={v.id} className="pt-1 first:pt-0 text-[11px]">
                  <span className="font-mono text-muted">{fmtTsTr(v.bar_ts)}</span>{" "}
                  <span className="font-semibold text-ink">{v.symbol}</span>:{" "}
                  <span className="text-ink/85">{v.veto_tr}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </section>
  );
}
