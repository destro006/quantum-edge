"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronUp, FlaskConical, RotateCcw, ShieldAlert, Trophy } from "lucide-react";
import { AiSimulationPerformanceCenter } from "@/components/simulation/AiSimulationPerformanceCenter";
import { NovaDailyBrainReportButton } from "@/components/NovaDailyBrainReportModal";
import {
  TEST_WORKSPACE_DELTA_EVENT,
  testWorkspaceApi,
  type TestWorkspaceConfig,
  type TestWorkspaceStateResponse,
  type TestWorkspaceTrade,
} from "@/lib/testWorkspaceApi";
import { NOVA_CONFIG_UPDATED_EVENT } from "@/lib/novaApi";

const CONFIGURABLE_TFS: { id: string; label: string }[] = [
  { id: "1m", label: "1dk" },
  { id: "5m", label: "5dk" },
  { id: "10m", label: "10dk" },
  { id: "15m", label: "15dk" },
  { id: "30m", label: "30dk" },
  { id: "1h", label: "1sa" },
  { id: "4h", label: "4sa" },
];

const STOP_REASON_LABELS_TR: Record<string, string> = {
  STOP_LOSS: "Zarar Kes (SL)",
  TRAILING_STOP: "İz Süren / Başabaş Kilidi",
  BREAKEVEN: "Başabaş Kilidi",
  TAKE_PROFIT: "Kâr Al (TP)",
  TAKE_PROFIT_2: "Ana Hedef (TP2)",
  TP2: "Ana Hedef (TP2)",
  TIME_STOP: "Süre Sınırı",
  VERTICAL_STAGNATION: "Yatay Sıkışma Çıkışı",
  AI_REVERSAL_EXIT: "Ters Yapı Erken Çıkış",
  MA5_EXIT: "5-SMA Dönüş Çıkışı",
  MANUAL: "Elle Kapatıldı",
  MANUAL_CLOSE: "Elle Kapatıldı",
  MANUAL_CLOSE_ALL: "Toplu Elle Kapatıldı",
};

interface IndependentHoldoutBenchmark {
  profile: string;
  samples: number;
  winRatePct: string;
  wilson95: string;
  netR: string;
  expR: string;
  maxDdR: string;
  noteTr: string;
}

/**
 * Verified 3-split untouched final holdout (last 30%, 14 deep multi-TF series in /tmp/qe_candles.db)
 * benchmark rows from tools/nova_independent_eval.py — shown strictly as historical reference alongside
 * live recorded /test paper outcomes, never as a guarantee.
 */
const HOLDOUT_PROFILE_BENCHMARKS: IndependentHoldoutBenchmark[] = [
  {
    profile: "NOVA V9 Standart (A + A+ · Tekil Parite Slotu)",
    samples: 280,
    winRatePct: "%55,4",
    wilson95: "%49,5–%61,1",
    netR: "+4,25R",
    expR: "+0,015R ±0,054",
    maxDdR: "19,35R",
    noteTr: "Standart komisyon + sonraki mum açılışı, parite başına tek açık işlem",
  },
  {
    profile: "NOVA V9 Stresli (1.5x Maliyet + Kayma + 1 Mum Gecikme)",
    samples: 270,
    winRatePct: "%54,4",
    wilson95: "%48,5–%60,3",
    netR: "−9,72R",
    expR: "−0,036R ±0,055",
    maxDdR: "22,02R",
    noteTr: "Kripto derin paritelerde +8,09R (PF 1,35); yüksek spreadli kısa periyotlarda aşınma",
  },
  {
    profile: "NOVA V9 Yalnız A+ Konfluans (Sinyal Bazlı)",
    samples: 699,
    winRatePct: "%56,4",
    wilson95: "%52,7–%60,0",
    netR: "+31,19R",
    expR: "+0,045R ±0,034",
    maxDdR: "42,87R",
    noteTr: "Daha seçici konfluans filtresi; sinyal sayısı Standart (812) göre daha düşüktür",
  },
  {
    profile: "NOVA V9 Yalnız Çoklu Uzman (2+ Dikgen Küme)",
    samples: 420,
    winRatePct: "%54,0",
    wilson95: "%49,3–%58,8",
    netR: "+2,15R",
    expR: "+0,005R ±0,046",
    maxDdR: "32,27R",
    noteTr: "En az iki bağımsız uzman kümesi şartı; tekil sinyalleri eler",
  },
  {
    profile: "Adil Referans: Supertrend Dönüş / EMA20-50 Geri Çekilme",
    samples: 501,
    winRatePct: "%52,9 / %57,4",
    wilson95: "%48,5–%60,5",
    netR: "−7,84R / +64,11R",
    expR: "−0,016R / +0,065R",
    maxDdR: "24,29R / 42,21R",
    noteTr: "Aynı SL-öncelikli simülatör ve komisyon oranlarıyla ölçülen baz modeller",
  },
];

function fmtUsd(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "Bilinmiyor";
  const sign = v > 0 ? "+" : v < 0 ? "−" : "";
  return `${sign}$${Math.abs(v).toFixed(2)}`;
}

function fmtPx(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v) || v <= 0) return "Bilinmiyor";
  return String(v);
}

function computeTradeR(t: TestWorkspaceTrade): number | null {
  const ctx = (t.entry_context ?? {}) as Record<string, unknown>;
  const riskUsd = Number(t.initial_risk_usd ?? ctx.initial_risk_usd);
  if (Number.isFinite(riskUsd) && riskUsd > 0) {
    const pnl =
      t.status === "CLOSED"
        ? Number(t.realized_pnl ?? 0)
        : Number(t.realized_pnl ?? 0) + Number(t.unrealized_pnl ?? 0);
    return pnl / riskUsd;
  }
  const sl0 = t.initial_stop_loss ?? t.stop_loss;
  const exitPx = t.exit_price ?? t.current_price;
  if (!Number.isFinite(sl0) || exitPx == null || !Number.isFinite(exitPx)) return null;
  const riskPx = Math.abs(t.entry_price - sl0);
  if (riskPx <= 0) return null;
  const d = t.direction === "BUY" ? 1 : -1;
  return ((exitPx - t.entry_price) * d) / riskPx;
}

function resolveEngineAndVersion(t: TestWorkspaceTrade): { engineLabel: string; versionLabel: string } {
  const ctx = (t.entry_context ?? {}) as Record<string, unknown>;
  const rawEng = typeof ctx.engine === "string" && ctx.engine.trim() ? ctx.engine.trim().toUpperCase() : "";
  const rawVer = typeof ctx.engine_version === "string" && ctx.engine_version.trim() ? ctx.engine_version.trim() : "";

  let engineLabel = "Bilinmiyor";
  if (rawEng === "NOVA") engineLabel = "✦ NOVA";
  else if (rawEng === "HARMAN") engineLabel = "◆ HARMAN";
  else if (rawEng === "APEX") engineLabel = "◈ APEX";
  else if (rawEng === "SUPERTREND_4H") engineLabel = "Supertrend 4s";
  else if (rawEng === "NFI_V12") engineLabel = "NFI v12";
  else if (t.strategy_source === "MANUAL") engineLabel = "Elle Açılan";
  else if (t.strategy_source === "AI_TRADER" || t.strategy_source === "AUTO_PRO") engineLabel = "NFI v12";

  return {
    engineLabel,
    versionLabel: rawVer || "Bilinmiyor",
  };
}

function resolveRecordedProfile(t: TestWorkspaceTrade): string {
  const ctx = (t.entry_context ?? {}) as Record<string, unknown>;
  const rec = (ctx.recorded_profile ?? null) as Record<string, unknown> | null;
  const parts: string[] = [];

  if (rec && typeof rec === "object") {
    if (typeof rec.effective_timeframe === "string" && rec.effective_timeframe) {
      parts.push(rec.effective_timeframe);
    }
    if (typeof rec.exit_profile_code === "string" && rec.exit_profile_code) {
      parts.push(rec.exit_profile_code);
    }
    if (rec.aplus_only === true) parts.push("Yalnız A+");
    if (rec.consensus_only === true) parts.push("Çoklu Uzman");
    if (typeof rec.autonomous_mode_preset === "string" && rec.autonomous_mode_preset) {
      parts.push(rec.autonomous_mode_preset);
    }
  } else {
    if (typeof ctx.timeframe === "string" && ctx.timeframe) parts.push(ctx.timeframe);
    if (typeof ctx.exit_profile_code === "string" && ctx.exit_profile_code) {
      parts.push(ctx.exit_profile_code);
    } else if (typeof ctx.exit_profile === "string" && ctx.exit_profile) {
      parts.push(ctx.exit_profile);
    }
    if (typeof ctx.trigger_engine === "string" && ctx.trigger_engine) {
      parts.push(`Tetik: ${ctx.trigger_engine}`);
    }
  }

  return parts.length > 0 ? parts.join(" · ") : "Bilinmiyor";
}

function resolveCloseOutcomeTr(t: TestWorkspaceTrade): string {
  const raw = typeof t.close_reason === "string" && t.close_reason.trim() ? t.close_reason.trim().toUpperCase() : "";
  if (!raw) return "Bilinmiyor";
  return STOP_REASON_LABELS_TR[raw] ?? raw;
}

export function ProChartSimulationStrip({
  selectedSymbol,
  chartTimeframe,
  liveBrokerOpenCount,
  onSelectSymbol,
  onSelectChartTimeframe,
}: {
  selectedSymbol: string;
  chartTimeframe: string;
  liveBrokerOpenCount: number;
  onSelectSymbol: (sym: string) => void;
  onSelectChartTimeframe: (tf: string) => void;
}) {
  const [state, setState] = useState<TestWorkspaceStateResponse | null>(null);
  const [expanded, setExpanded] = useState<boolean>(false);
  const [tab, setTab] = useState<"AI_CENTER" | "OPEN" | "HISTORY" | "PROFILES" | "CONSTRAINTS">("AI_CENTER");
  const [busyTf, setBusyTf] = useState<boolean>(false);
  const [resettingSim, setResettingSim] = useState<boolean>(false);
  const [resetNoticeTr, setResetNoticeTr] = useState<{ text: string; authNeeded?: boolean } | null>(null);
  const [loadErr, setLoadErr] = useState<boolean>(false);

  const refresh = useCallback(async () => {
    try {
      const res = await testWorkspaceApi.getState();
      setState(res);
      setLoadErr(false);
    } catch {
      setLoadErr(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const pollId = window.setInterval(() => void refresh(), 6000);
    const onDelta = () => void refresh();
    window.addEventListener(TEST_WORKSPACE_DELTA_EVENT, onDelta);
    window.addEventListener(NOVA_CONFIG_UPDATED_EVENT, onDelta);
    return () => {
      window.clearInterval(pollId);
      window.removeEventListener(TEST_WORKSPACE_DELTA_EVENT, onDelta);
      window.removeEventListener(NOVA_CONFIG_UPDATED_EVENT, onDelta);
    };
  }, [refresh]);

  const handleResetHundredUsd = async () => {
    if (resettingSim) return;
    setResettingSim(true);
    try {
      const fresh = await testWorkspaceApi.resetAccount(100);
      setState(fresh);
      setResetNoticeTr({ text: "✓ Sanal kasa $100.00 olarak sıfırlandı" });
      window.setTimeout(() => setResetNoticeTr(null), 3500);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "";
      if (msg.includes("401") || msg.toLowerCase().includes("üye") || msg.toLowerCase().includes("giriş")) {
        setResetNoticeTr({
          text: "Sanal $100 kasayı sıfırlamak için ücretsiz giriş yapın.",
          authNeeded: true,
        });
      } else {
        setResetNoticeTr({ text: "Sanal kasa sıfırlanamadı, lütfen tekrar deneyin." });
        window.setTimeout(() => setResetNoticeTr(null), 3500);
      }
    } finally {
      setResettingSim(false);
    }
  };

  const handleSelectTestTimeframe = async (tfId: string) => {
    onSelectChartTimeframe(tfId);
    if (!state || busyTf) return;
    setBusyTf(true);
    try {
      const updated = await testWorkspaceApi.updateConfig({ default_timeframe: tfId } as Partial<TestWorkspaceConfig>);
      setState(updated.state);
    } catch {
      /* keep chart timeframe selection even if test config save fails */
    } finally {
      setBusyTf(false);
    }
  };

  const openTrades = useMemo(() => state?.open_trades ?? [], [state]);
  const closedTrades = useMemo(() => state?.closed_trades ?? [], [state]);

  const stopOutcomeCounts = useMemo(() => {
    let hardSl = 0;
    let trailOrBe = 0;
    let tpHits = 0;
    let timeOrOther = 0;
    let tp1PartialCount = 0;
    for (const t of closedTrades) {
      if (t.tp1_hit) tp1PartialCount += 1;
      const rsn = String(t.close_reason ?? "").toUpperCase();
      if (rsn === "STOP_LOSS" || rsn === "SL") hardSl += 1;
      else if (rsn === "TRAILING_STOP" || rsn === "BREAKEVEN") trailOrBe += 1;
      else if (rsn.includes("TAKE_PROFIT") || rsn === "TP2" || rsn === "TP1") tpHits += 1;
      else timeOrOther += 1;
    }
    return { hardSl, trailOrBe, tpHits, timeOrOther, tp1PartialCount };
  }, [closedTrades]);

  const liveProfileRows = useMemo(() => {
    const groups = new Map<
      string,
      { label: string; n: number; wins: number; netUsd: number; sumR: number; rCount: number; maxDdUsd: number }
    >();
    const chronological = [...closedTrades].reverse();
    for (const t of chronological) {
      const { engineLabel, versionLabel } = resolveEngineAndVersion(t);
      const prof = resolveRecordedProfile(t);
      const key = `${engineLabel} (${versionLabel}) · ${prof}`;
      const cur = groups.get(key) ?? {
        label: key,
        n: 0,
        wins: 0,
        netUsd: 0,
        sumR: 0,
        rCount: 0,
        maxDdUsd: 0,
      };
      const pnl = Number(t.realized_pnl ?? 0);
      cur.n += 1;
      if (pnl > 0) cur.wins += 1;
      cur.netUsd += pnl;
      const rVal = computeTradeR(t);
      if (rVal !== null && Number.isFinite(rVal)) {
        cur.sumR += rVal;
        cur.rCount += 1;
      }
      groups.set(key, cur);
    }
    // Compute peak-to-trough realized USD drawdown per recorded profile
    for (const [key, g] of Array.from(groups.entries())) {
      let eq = 0;
      let peak = 0;
      let dd = 0;
      for (const t of chronological) {
        const { engineLabel, versionLabel } = resolveEngineAndVersion(t);
        const prof = resolveRecordedProfile(t);
        if (`${engineLabel} (${versionLabel}) · ${prof}` !== key) continue;
        eq += Number(t.realized_pnl ?? 0);
        if (eq > peak) peak = eq;
        if (peak - eq > dd) dd = peak - eq;
      }
      g.maxDdUsd = dd;
    }
    return Array.from(groups.values()).sort((a, b) => b.n - a.n);
  }, [closedTrades]);

  const sm = state?.summary;
  const cfg = state?.config;
  const activeTestTf = cfg?.default_timeframe || "Bilinmiyor";
  const netSimUsd = sm ? sm.equity_usd - sm.starting_balance_usd : null;

  return (
    <div
      data-testid="pro-chart-simulation-strip"
      className="border-b border-hairline bg-panel/95 px-2.5 py-1.5 text-[11px] shrink-0"
    >
      {/* Top Compact Bar: Simulated vs Live Distinction + Core Metrics + Configurable Timeframe Pills */}
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <div className="flex flex-wrap items-center gap-1.5 min-w-0">
          <span
            data-testid="pro-sim-mode-badge"
            className="inline-flex items-center gap-1 rounded-md border border-sky-400/50 bg-sky-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-sky-200 whitespace-nowrap"
            title="Bu şeritteki tüm işlemler /test sanal kağıt hesapta çalışır; gerçek aracı kuruma emir iletilmez."
          >
            <FlaskConical className="w-3 h-3 text-sky-300 shrink-0" />
            <span>SANAL TEST SİMÜLASYONU</span>
          </span>

          <span
            className="inline-flex items-center gap-1 rounded-md border border-hairline bg-canvas px-1.5 py-0.5 font-mono text-[10px] text-muted whitespace-nowrap"
            title="Pro canlı/kağıt emir defteri bu sanal test hesabından tamamen ayrıdır."
          >
            ⚡ Pro Defteri: {liveBrokerOpenCount} açık (ayrı)
          </span>

          {sm ? (
            <>
              <span className="font-mono text-[11px] text-ink whitespace-nowrap">
                Sanal Bakiye: <strong className="font-semibold">${sm.equity_usd.toFixed(2)}</strong>
              </span>
              <span
                className={`font-mono text-[11px] font-semibold whitespace-nowrap ${
                  (netSimUsd ?? 0) > 0 ? "text-long" : (netSimUsd ?? 0) < 0 ? "text-short" : "text-muted"
                }`}
              >
                ({fmtUsd(netSimUsd)})
              </span>
              <span
                data-testid="pro-sim-live-ai-pill"
                className="px-1.5 py-0.5 rounded border border-emerald-400/50 bg-emerald-500/15 font-sans text-[10px] font-bold text-emerald-200 whitespace-nowrap"
              >
                {openTrades.length > 0
                  ? `🟢 AI İşlemde: ${openTrades.length} Açık Pozisyon`
                  : cfg?.autonomous_enabled !== false
                    ? "🔍 AI 7 Zaman Dilimini Tarıyor"
                    : "⏸ AI Duraklatıldı"}
              </span>
              <span className="font-mono text-[10.5px] text-muted whitespace-nowrap">
                Açık: <strong className="text-ink">{openTrades.length}</strong> · Kapanan:{" "}
                <strong className="text-ink">{closedTrades.length}</strong> · İsabet:{" "}
                <strong className="text-emerald-300">%{(sm.win_rate_pct ?? 0).toFixed(1)}</strong>
              </span>
              {state?.ai_simulation_analytics?.highlights?.most_profitable_tf && (
                <span className="hidden md:inline-flex items-center gap-1 font-mono text-[10px] text-gold font-semibold whitespace-nowrap">
                  <Trophy className="w-3 h-3 shrink-0" />
                  <span>
                    En Kârlı Periyot:{" "}
                    {state.ai_simulation_analytics.highlights.most_profitable_tf.timeframe_label_tr} (
                    {fmtUsd(state.ai_simulation_analytics.highlights.most_profitable_tf.net_pnl_usd)})
                  </span>
                </span>
              )}
              <span className="hidden lg:inline font-mono text-[10px] text-muted whitespace-nowrap">
                Stop Özeti: <span className="text-short">{stopOutcomeCounts.hardSl} SL</span> ·{" "}
                <span className="text-gold">{stopOutcomeCounts.trailOrBe} İz/Başabaş</span> ·{" "}
                <span className="text-long">{stopOutcomeCounts.tpHits} TP</span>
              </span>
            </>
          ) : (
            <span className="text-[10.5px] text-muted">
              {loadErr ? "Test simülasyon verisi şu an okunamıyor (Bilinmiyor)" : "Test simülasyon durumu yükleniyor…"}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div
            data-testid="pro-sim-tf-selector"
            className="hidden sm:flex items-center gap-0.5 rounded-lg border border-hairline bg-canvas p-0.5 font-mono"
            title="NOVA (1dk–4sa) ve NFI test motoru için yapılandırılabilir zaman dilimi (15dk dahil)"
          >
            <span className="px-1 text-[9.5px] text-muted">Test Periyodu:</span>
            {CONFIGURABLE_TFS.map((tf) => {
              const isSelected = activeTestTf === tf.id;
              const isChart = chartTimeframe === tf.id;
              return (
                <button
                  key={tf.id}
                  type="button"
                  disabled={busyTf}
                  data-testid={`pro-sim-tf-${tf.id}`}
                  onClick={() => void handleSelectTestTimeframe(tf.id)}
                  className={`rounded px-1.5 py-0.5 text-[10px] transition-colors ${
                    isSelected
                      ? "bg-emerald-500/20 text-emerald-200 border border-emerald-400/50 font-bold"
                      : isChart
                        ? "bg-elevated text-gold"
                        : "text-muted hover:text-ink"
                  }`}
                >
                  {tf.label}
                </button>
              );
            })}
          </div>

          <NovaDailyBrainReportButton size="xs" />

          <button
            type="button"
            data-testid="pro-sim-reset-100-btn"
            disabled={resettingSim}
            onClick={() => void handleResetHundredUsd()}
            title="Sanal Test Simülasyonu bakiyesini ve geçmişini $100.00 başlangıç seviyesine sıfırlar (AI öğrenme hafızası korunur)"
            className="inline-flex items-center gap-1 rounded-lg border border-gold/45 bg-gold/10 hover:bg-gold/20 px-2 py-0.5 text-[10.5px] font-bold text-gold disabled:opacity-50 whitespace-nowrap transition-colors"
          >
            <RotateCcw className={`w-3 h-3 ${resettingSim ? "animate-spin" : ""}`} />
            <span>🔄 $100 Sıfırla</span>
          </button>

          <button
            type="button"
            data-testid="pro-sim-expand-btn"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-elevated px-2 py-0.5 text-[10.5px] font-semibold text-ink hover:border-gold/40"
          >
            <span>{expanded ? "Simülasyonu Daralt" : "Simülasyon Detayı"}</span>
            {expanded ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          </button>
        </div>
      </div>

      {resetNoticeTr && (
        <div
          data-testid="pro-sim-reset-notice"
          className={`mt-1.5 rounded-lg border px-2.5 py-1 text-[10.5px] flex items-center justify-between gap-2 ${
            resetNoticeTr.authNeeded
              ? "border-gold/50 bg-gold/10 text-gold"
              : "border-emerald-400/45 bg-emerald-500/10 text-emerald-200"
          }`}
        >
          <span>{resetNoticeTr.text}</span>
          {resetNoticeTr.authNeeded && (
            <a
              href="/giris"
              className="px-2 py-0.5 rounded bg-gold text-canvas font-bold hover:opacity-90 shrink-0"
            >
              Ücretsiz Giriş / Üyelik
            </a>
          )}
        </div>
      )}

      {/* Expandable Upper-Chart Simulation Drawer */}
      {expanded && (
        <div className="mt-2 rounded-xl border border-hairline bg-canvas/90 p-2.5 space-y-2 max-h-[420px] overflow-y-auto">
          <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-hairline pb-1.5">
            <div className="flex flex-wrap items-center gap-1">
              {(
                [
                  { id: "AI_CENTER", label: "🤖 AI İşlem & Periyot Analizi" },
                  { id: "OPEN", label: `Açık Simülasyonlar (${openTrades.length})` },
                  { id: "HISTORY", label: `Kapanan Geçmiş (${closedTrades.length})` },
                  { id: "PROFILES", label: "Profil Karşılaştırması" },
                  { id: "CONSTRAINTS", label: "100$ & Altın / 5 Parite Kısıtları" },
                ] as const
              ).map((tItem) => (
                <button
                  key={tItem.id}
                  type="button"
                  data-testid={`pro-sim-tab-${tItem.id.toLowerCase()}`}
                  onClick={() => setTab(tItem.id)}
                  className={`rounded-lg px-2 py-1 text-[10.5px] font-semibold transition-colors ${
                    tab === tItem.id
                      ? "bg-elevated text-gold border border-gold/40"
                      : "text-muted hover:text-ink border border-transparent"
                  }`}
                >
                  {tItem.label}
                </button>
              ))}
            </div>

            <div className="text-[10px] font-mono text-muted">
              Aktif Motor:{" "}
              <strong className="text-ink">{cfg?.autonomous_engine || "Bilinmiyor"}</strong> · Mod:{" "}
              <strong className="text-ink">{cfg?.autonomous_mode_preset || "Bilinmiyor"}</strong> · Kapsam:{" "}
              <strong className="text-ink">{cfg?.autonomous_scope || "Bilinmiyor"}</strong> · Periyot:{" "}
              <strong className="text-emerald-300">{activeTestTf}</strong>
            </div>
          </div>

          {tab === "AI_CENTER" && (
            <AiSimulationPerformanceCenter
              config={cfg}
              openTrades={openTrades}
              closedTrades={closedTrades}
              analytics={state?.ai_simulation_analytics}
              onJumpToChart={(sym, tf) => {
                onSelectSymbol(sym);
                onSelectChartTimeframe(tf);
              }}
              onUpdateConfig={async (patch) => {
                const updated = await testWorkspaceApi.updateConfig(patch);
                setState(updated.state);
              }}
              onResetAccount={async () => {
                const fresh = await testWorkspaceApi.resetAccount(100);
                setState(fresh);
              }}
            />
          )}

          {tab === "OPEN" && (
            <div>
              {openTrades.length === 0 ? (
                <div className="py-3 text-center text-[11px] text-muted">
                  Şu anda açık sanal simülasyon pozisyonu yok. (Seçili grafik paritesi: {selectedSymbol})
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-[10.5px] border-collapse">
                    <thead>
                      <tr className="border-b border-hairline text-muted">
                        <th className="py-1 pr-2">Varlık / Yön</th>
                        <th className="py-1 pr-2">Motor &amp; Sürüm</th>
                        <th className="py-1 pr-2">Kaydedilen Profil</th>
                        <th className="py-1 pr-2">Giriş / Güncel</th>
                        <th className="py-1 pr-2">SL / TP1 / TP2</th>
                        <th className="py-1 pr-2 text-right">Anlık Net K/Z</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-hairline/60">
                      {openTrades.map((t) => {
                        const { engineLabel, versionLabel } = resolveEngineAndVersion(t);
                        const prof = resolveRecordedProfile(t);
                        const rNow = computeTradeR(t);
                        const netNow = Number(t.realized_pnl ?? 0) + Number(t.unrealized_pnl ?? 0);
                        return (
                          <tr key={t.id} className="hover:bg-elevated/40">
                            <td className="py-1 pr-2 whitespace-nowrap">
                              <button
                                type="button"
                                onClick={() => onSelectSymbol(t.symbol)}
                                className="font-bold text-ink hover:text-gold underline-offset-2 hover:underline mr-1"
                              >
                                {t.symbol}
                              </button>
                              <span
                                className={`rounded px-1 py-0.5 text-[9.5px] font-bold ${
                                  t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                                }`}
                              >
                                {t.direction === "BUY" ? "AL" : "SAT"}
                              </span>
                            </td>
                            <td className="py-1 pr-2 whitespace-nowrap">
                              <span className="text-ink font-semibold">{engineLabel}</span>{" "}
                              <span className="text-[9.5px] text-muted">({versionLabel})</span>
                            </td>
                            <td className="py-1 pr-2 text-muted">{prof}</td>
                            <td className="py-1 pr-2 whitespace-nowrap text-ink">
                              {fmtPx(t.entry_price)} → {fmtPx(t.current_price)}
                            </td>
                            <td className="py-1 pr-2 whitespace-nowrap text-muted">
                              SL {fmtPx(t.stop_loss)} · TP1 {fmtPx(t.tp1)} · TP2 {fmtPx(t.tp2)}
                            </td>
                            <td
                              className={`py-1 pl-2 text-right font-semibold whitespace-nowrap ${
                                netNow >= 0 ? "text-long" : "text-short"
                              }`}
                            >
                              {fmtUsd(netNow)}
                              {rNow !== null ? ` (${rNow >= 0 ? "+" : ""}${rNow.toFixed(2)}R)` : " (R: Bilinmiyor)"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {tab === "HISTORY" && (
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center gap-2 rounded-lg border border-hairline bg-panel px-2.5 py-1 text-[10px] font-mono">
                <span className="text-ink font-semibold">Kapanış &amp; Stop Dağılımı:</span>
                <span className="text-short">Doğrudan SL: {stopOutcomeCounts.hardSl}</span>
                <span className="text-gold">İz Süren / Başabaş Stop: {stopOutcomeCounts.trailOrBe}</span>
                <span className="text-long">Tam Hedef (TP): {stopOutcomeCounts.tpHits}</span>
                <span className="text-sky-300">TP1 Kısmi Kâr Alınan: {stopOutcomeCounts.tp1PartialCount}</span>
                <span className="text-muted">Süre / Diğer: {stopOutcomeCounts.timeOrOther}</span>
              </div>

              {closedTrades.length === 0 ? (
                <div className="py-3 text-center text-[11px] text-muted">Henüz kapanmış sanal simülasyon işlemi yok.</div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-[10.5px] border-collapse">
                    <thead>
                      <tr className="border-b border-hairline text-muted">
                        <th className="py-1 pr-2">Varlık / Yön</th>
                        <th className="py-1 pr-2">Motor &amp; Sürüm</th>
                        <th className="py-1 pr-2">Kaydedilen Profil</th>
                        <th className="py-1 pr-2">Giriş / Çıkış</th>
                        <th className="py-1 pr-2">SL / TP2</th>
                        <th className="py-1 pr-2">Stop / Çıkış Sonucu</th>
                        <th className="py-1 pl-2 text-right">Gerçekleşen Net K/Z</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-hairline/60">
                      {closedTrades.slice(0, 20).map((t) => {
                        const { engineLabel, versionLabel } = resolveEngineAndVersion(t);
                        const prof = resolveRecordedProfile(t);
                        const rVal = computeTradeR(t);
                        const pnl = Number(t.realized_pnl ?? 0);
                        return (
                          <tr key={t.id} className="hover:bg-elevated/40">
                            <td className="py-1 pr-2 whitespace-nowrap">
                              <button
                                type="button"
                                onClick={() => onSelectSymbol(t.symbol)}
                                className="font-bold text-ink hover:text-gold mr-1"
                              >
                                {t.symbol}
                              </button>
                              <span
                                className={`rounded px-1 py-0.5 text-[9.5px] font-bold ${
                                  t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                                }`}
                              >
                                {t.direction === "BUY" ? "AL" : "SAT"}
                              </span>
                            </td>
                            <td className="py-1 pr-2 whitespace-nowrap">
                              <span className="text-ink font-semibold">{engineLabel}</span>{" "}
                              <span className="text-[9.5px] text-muted">({versionLabel})</span>
                            </td>
                            <td className="py-1 pr-2 text-muted">{prof}</td>
                            <td className="py-1 pr-2 whitespace-nowrap text-ink">
                              {fmtPx(t.entry_price)} → {fmtPx(t.exit_price ?? t.current_price)}
                            </td>
                            <td className="py-1 pr-2 whitespace-nowrap text-muted">
                              {fmtPx(t.initial_stop_loss ?? t.stop_loss)} / {fmtPx(t.tp2)}
                            </td>
                            <td className="py-1 pr-2 whitespace-nowrap text-ink">
                              {resolveCloseOutcomeTr(t)}
                              {t.tp1_hit ? " (TP1 ✓)" : ""}
                            </td>
                            <td
                              className={`py-1 pl-2 text-right font-semibold whitespace-nowrap ${
                                pnl >= 0 ? "text-long" : "text-short"
                              }`}
                            >
                              {fmtUsd(pnl)}
                              {rVal !== null ? ` (${rVal >= 0 ? "+" : ""}${rVal.toFixed(2)}R)` : " (R: Bilinmiyor)"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {tab === "PROFILES" && (
            <div className="space-y-2">
              <div className="text-[10.5px] font-semibold text-ink">
                1) Canlı Kaydedilen /test Kağıt İşlem Profilleri (Gerçekleşen Sanal Sonuçlar)
              </div>
              {liveProfileRows.length === 0 ? (
                <div className="rounded-lg border border-hairline bg-panel px-2.5 py-1.5 text-[10.5px] text-muted">
                  Henüz kaydedilmiş kapanan profil örneklemi yok (Veri Yok — 0 işlem).
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-[10.5px] border-collapse">
                    <thead>
                      <tr className="border-b border-hairline text-muted">
                        <th className="py-1 pr-2">Motor / Sürüm / Kaydedilen Profil</th>
                        <th className="py-1 pr-2">Örneklem</th>
                        <th className="py-1 pr-2">Kazanma</th>
                        <th className="py-1 pr-2">Ort. R</th>
                        <th className="py-1 pr-2">Maks Düşüş</th>
                        <th className="py-1 pl-2 text-right">Net K/Z</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-hairline/60">
                      {liveProfileRows.map((row) => {
                        const avgR = row.rCount > 0 ? row.sumR / row.rCount : null;
                        return (
                          <tr key={row.label}>
                            <td className="py-1 pr-2 text-ink">{row.label}</td>
                            <td className="py-1 pr-2 text-muted">{row.n} işlem</td>
                            <td className="py-1 pr-2 text-ink">%{Math.round((100 * row.wins) / row.n)}</td>
                            <td className="py-1 pr-2 text-ink">
                              {avgR !== null ? `${avgR >= 0 ? "+" : ""}${avgR.toFixed(2)}R` : "Bilinmiyor"}
                            </td>
                            <td className="py-1 pr-2 text-short">−${row.maxDdUsd.toFixed(2)}</td>
                            <td
                              className={`py-1 pl-2 text-right font-semibold ${
                                row.netUsd >= 0 ? "text-long" : "text-short"
                              }`}
                            >
                              {fmtUsd(row.netUsd)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="text-[10.5px] font-semibold text-ink pt-1">
                2) Bağımsız Kronolojik Kör Holdout (%30 Dokunulmamış Dilim · 14 Derin Seri) Referans Karşılaştırması
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-[10px] border-collapse">
                  <thead>
                    <tr className="border-b border-hairline text-muted">
                      <th className="py-1 pr-2">Profil / Baz Model</th>
                      <th className="py-1 pr-2">Örneklem</th>
                      <th className="py-1 pr-2">İsabet (%95 GA)</th>
                      <th className="py-1 pr-2">Net R / Beklenti</th>
                      <th className="py-1 pr-2">Maks DD</th>
                      <th className="py-1 pl-2">Kapsam Notu</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline/60">
                    {HOLDOUT_PROFILE_BENCHMARKS.map((b) => (
                      <tr key={b.profile}>
                        <td className="py-1 pr-2 text-ink font-semibold">{b.profile}</td>
                        <td className="py-1 pr-2 text-muted">{b.samples}</td>
                        <td className="py-1 pr-2 text-ink">
                          {b.winRatePct} <span className="text-muted">({b.wilson95})</span>
                        </td>
                        <td className="py-1 pr-2 text-ink">
                          {b.netR} · {b.expR}
                        </td>
                        <td className="py-1 pr-2 text-short">{b.maxDdR}</td>
                        <td className="py-1 pl-2 text-muted font-sans">{b.noteTr}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-[10px] text-amber-200/90 flex items-center gap-1">
                <ShieldAlert className="w-3.5 h-3.5 shrink-0 text-amber-300" />
                <span>
                  Uyarı: Geçmiş veya kağıt simülasyon metrikleri gelecekteki kârlılığı garanti etmez; küçük örneklem veya
                  tek bir skor kârlılık kanıtı değildir.
                </span>
              </p>
            </div>
          )}

          {tab === "CONSTRAINTS" && (
            <div className="space-y-1.5 text-[10.5px] leading-relaxed text-muted">
              <div className="font-semibold text-ink">
                Mevcut /test Ayarları ve 100$ / 5 Eşzamanlı Parite / Altın Ağırlıklı Senaryo Kısıt Raporu
              </div>
              <ul className="list-disc pl-4 space-y-1">
                <li>
                  <strong className="text-ink">Aktif Kayıtlı Ayarlar:</strong> Başlangıç Bakiyesi{" "}
                  <span className="font-mono text-ink">
                    {cfg ? `$${cfg.starting_balance_usd.toFixed(2)}` : "Bilinmiyor"}
                  </span>
                  , Emir Bütçe Tavanı{" "}
                  <span className="font-mono text-ink">
                    {cfg ? `$${cfg.order_budget_usd.toFixed(2)}` : "Bilinmiyor"}
                  </span>
                  , İşlem Başı Bütçe{" "}
                  <span className="font-mono text-ink">
                    {cfg?.autonomous_stake_usd != null ? `$${cfg.autonomous_stake_usd.toFixed(2)}` : "Bilinmiyor"}
                  </span>
                  , Maks Açık Pozisyon{" "}
                  <span className="font-mono text-ink">{cfg?.max_open_test_positions ?? "Bilinmiyor"}</span> (otonom döngüde{" "}
                  <span className="font-mono text-amber-300">min(4, max_open)</span> tavanı aktiftir), MT5 Kaldıracı{" "}
                  <span className="font-mono text-ink">1:{cfg?.mt5_margin_leverage ?? "Bilinmiyor"}</span>, Kripto Kaldıracı{" "}
                  <span className="font-mono text-ink">{cfg?.max_leverage ?? "Bilinmiyor"}x</span>.
                </li>
                <li>
                  <strong className="text-ink">5 Eşzamanlı Enstrüman Kısıtı:</strong> Mevcut{" "}
                  <span className="font-mono">$100</span> bütçede <span className="font-mono">%88 = $88,00</span>{" "}
                  kullanılabilir teminat koruma tavanı vardır. Varsayılan <span className="font-mono">$20</span> dilimle 4
                  pozisyon <span className="font-mono">$80</span> teminat kullanır; 5 eşzamanlı pozisyon için hem otonom{" "}
                  <span className="font-mono">min(4)</span> sınırının 5&apos;e açılması hem de dilim bütçesinin{" "}
                  <span className="font-mono">≤$17,60</span> olması gerekir.
                </li>
                <li>
                  <strong className="text-ink">XAUUSD (Altın) Ağırlıklı Tahsis &amp; Lot Matematiği:</strong>{" "}
                  Sanal saf-USD modunda <span className="font-mono">$20 × 3x = $60</span> büyüklük (
                  <span className="font-mono">~0,00023 lot = 0,023 oz</span>) mikro simülasyonla çalışır; ancak gerçek MT5{" "}
                  minimumu <span className="font-mono">0,01 Lot = 1 troy oz</span> (~$2.650 büyüklük,{" "}
                  <span className="font-mono">1:200</span> kaldıraçta <span className="font-mono">$13,25</span> teminat ve
                  $15/oz stop mesafesinde <span className="font-mono">$15 = %15</span> hesap riski) gerektirir. Ayrıca NOVA
                  parite başına tek açık pozisyon kuralı uygular.
                </li>
                <li>
                  <strong className="text-amber-200">Tahmin Edilmeyen / Uygulanmayan Belirsiz Parametreler:</strong>{" "}
                  $100 tutarının anlamı (toplam sermaye mi, toplam marjin mi, işlem başı bütçe mi), kesin altın yüzdesi,
                  5 enstrümanın tam listesi ve test süresi henüz belirtilmediğinden varsayım yapılmamış ve mevcut ayarlar
                  değiştirilmemiştir.
                </li>
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
