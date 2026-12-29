"use client";

import { useMemo, useState } from "react";
import { Brain, CheckSquare, ExternalLink, RotateCcw, Square, Target, Trophy } from "lucide-react";
import {
  testWorkspaceApi,
  type AiSimulationAnalytics,
  type TestWorkspaceConfig,
  type TestWorkspaceTrade,
} from "@/lib/testWorkspaceApi";

const ALL_NOVA_TFS: { id: string; label: string }[] = [
  { id: "1m", label: "1dk" },
  { id: "5m", label: "5dk" },
  { id: "10m", label: "10dk" },
  { id: "15m", label: "15dk" },
  { id: "30m", label: "30dk" },
  { id: "1h", label: "1sa" },
  { id: "4h", label: "4sa" },
];

function fmtSignedUsd(v: number | null | undefined): string {
  const n = Number(v ?? 0);
  if (!Number.isFinite(n)) return "$0.00";
  const sign = n > 0 ? "+" : n < 0 ? "−" : "";
  return `${sign}$${Math.abs(n).toFixed(2)}`;
}

function fmtSignedR(v: number | null | undefined): string {
  const n = Number(v ?? 0);
  if (!Number.isFinite(n)) return "0.00R";
  return `${n >= 0 ? "+" : "−"}${Math.abs(n).toFixed(2)}R`;
}

function fmtPrice(v: number | null | undefined): string {
  const n = Number(v);
  if (!Number.isFinite(n) || n <= 0) return "—";
  return String(n);
}

export function AiSimulationPerformanceCenter({
  config,
  openTrades,
  closedTrades,
  analytics,
  onJumpToChart,
  onUpdateConfig,
  onResetAccount,
}: {
  config?: TestWorkspaceConfig | null;
  openTrades: TestWorkspaceTrade[];
  closedTrades: TestWorkspaceTrade[];
  analytics?: AiSimulationAnalytics | null;
  onJumpToChart?: (symbol: string, timeframe: string) => void;
  onUpdateConfig?: (patch: Partial<TestWorkspaceConfig>) => Promise<void> | void;
  onResetAccount?: () => Promise<void> | void;
}) {
  const [tfFilter, setTfFilter] = useState<string>("ALL");
  const [statusFilter, setStatusFilter] = useState<"ALL" | "OPEN" | "CLOSED">("ALL");
  const [savingTf, setSavingTf] = useState<boolean>(false);
  const [resettingSim, setResettingSim] = useState<boolean>(false);
  const [guestPromptTr, setGuestPromptTr] = useState<string | null>(null);

  const activeNovaTfs = useMemo(() => {
    const raw = config?.nova_active_timeframes ?? analytics?.active_timeframes;
    if (Array.isArray(raw) && raw.length > 0) return raw;
    return ALL_NOVA_TFS.filter((t) => t.id !== "1m").map((t) => t.id);
  }, [config?.nova_active_timeframes, analytics?.active_timeframes]);

  const novaEngineActive = useMemo(() => {
    const eng = String(config?.autonomous_engine || "NOVA+HARMAN").toUpperCase();
    return eng.includes("NOVA");
  }, [config?.autonomous_engine]);

  const handleToggleNovaEngine = async () => {
    if (!onUpdateConfig || savingTf) return;
    setSavingTf(true);
    try {
      const curRaw = String(config?.autonomous_engine || "HARMAN").toUpperCase();
      const parts = curRaw
        .split("+")
        .map((s) => s.trim())
        .filter((s) => s && s !== "NONE");
      let nextParts: string[];
      if (parts.includes("NOVA")) {
        nextParts = parts.filter((p) => p !== "NOVA");
        if (nextParts.length === 0) nextParts = ["HARMAN"];
      } else {
        nextParts = ["NOVA", ...parts];
      }
      await onUpdateConfig({ autonomous_engine: nextParts.join("+") });
      setGuestPromptTr(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "";
      if (msg.includes("401") || msg.toLowerCase().includes("üye")) {
        setGuestPromptTr("Simülasyon ayarlarını değiştirmek için ücretsiz giriş yapın veya üye olun.");
      }
    } finally {
      setSavingTf(false);
    }
  };

  const handleResetHundredUsd = async () => {
    if (resettingSim) return;
    setResettingSim(true);
    try {
      if (onResetAccount) {
        await onResetAccount();
      } else {
        await testWorkspaceApi.resetAccount(100);
      }
      setGuestPromptTr(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "";
      if (msg.includes("401") || msg.toLowerCase().includes("üye") || msg.toLowerCase().includes("giriş")) {
        setGuestPromptTr("Sanal $100 kasayı sıfırlamak için ücretsiz giriş yapın veya üye olun.");
      }
    } finally {
      setResettingSim(false);
    }
  };

  const handleToggleScanTf = async (tfId: string) => {
    if (!onUpdateConfig || savingTf) return;
    const has = activeNovaTfs.includes(tfId);
    let next = has ? activeNovaTfs.filter((t) => t !== tfId) : [...activeNovaTfs, tfId];
    if (next.length === 0) next = [tfId];
    setSavingTf(true);
    try {
      await onUpdateConfig({ nova_active_timeframes: next });
      setGuestPromptTr(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "";
      if (msg.includes("401") || msg.toLowerCase().includes("üye")) {
        setGuestPromptTr("Simülasyon periyot seçimini değiştirmek için ücretsiz giriş yapın veya üye olun.");
      }
    } finally {
      setSavingTf(false);
    }
  };

  const allTrades = useMemo(() => {
    const openRows = openTrades.map((t) => ({ ...t, _isOpen: true }));
    const closedRows = closedTrades.map((t) => ({ ...t, _isOpen: false }));
    let merged =
      statusFilter === "OPEN" ? openRows : statusFilter === "CLOSED" ? closedRows : [...openRows, ...closedRows];
    if (tfFilter !== "ALL") {
      merged = merged.filter((t) => (t.timeframe || "15m") === tfFilter);
    }
    return merged;
  }, [openTrades, closedTrades, statusFilter, tfFilter]);

  const totals = analytics?.totals;
  const byTf = analytics?.by_timeframe ?? [];
  const highlights = analytics?.highlights;
  const coachInsights = analytics?.ai_coach_insights_tr ?? [];
  const isSimActive = Boolean(config?.autonomous_enabled ?? true);
  const openCountNow = totals?.open_count ?? openTrades.length;
  const liveStatusPillTr = !isSimActive
    ? "⏸ AI Simülasyon Duraklatıldı"
    : openCountNow > 0
      ? `🟢 AI İşlemde: ${openCountNow} Açık Pozisyon`
      : `🔍 AI ${activeNovaTfs.length} Zaman Dilimini Tarıyor`;

  return (
    <div data-testid="ai-simulation-performance-center" className="space-y-2.5 text-[11px]">
      {guestPromptTr && (
        <div
          data-testid="ai-sim-guest-auth-gate"
          className="rounded-lg border border-gold/50 bg-gold/10 px-3 py-1.5 flex items-center justify-between gap-2 text-[10.5px]"
        >
          <span className="text-gold font-medium">🔒 {guestPromptTr}</span>
          <a
            href="/giris"
            className="px-2.5 py-0.5 rounded bg-gold text-canvas font-bold hover:opacity-90 shrink-0"
          >
            Ücretsiz Giriş / Üyelik
          </a>
        </div>
      )}

      {/* 1. LIVE PULSE HEADER */}
      <div className="rounded-xl border border-emerald-400/35 bg-gradient-to-r from-[#08131E] via-[#0B131E] to-[#0A1520] px-3 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 font-mono">
          <span className="inline-flex items-center gap-1.5 font-sans font-bold text-emerald-300">
            <span
              className={`w-2 h-2 rounded-full ${
                isSimActive ? "bg-emerald-400 animate-pulse motion-reduce:animate-none" : "bg-amber-400"
              }`}
            />
            <span>🤖 Yapay Zekâ Canlı İşlem &amp; Zaman Dilimi Performans Merkezi</span>
          </span>
          <span
            data-testid="ai-sim-live-status-pill"
            className="px-2 py-0.5 rounded-md border border-emerald-400/50 bg-emerald-500/15 font-sans font-bold text-[10px] text-emerald-200"
          >
            {liveStatusPillTr}
          </span>
          <span className="text-muted">|</span>
          <span>
            Açık İşlem: <strong className="text-ink">{totals?.open_count ?? openTrades.length}</strong>
          </span>
          <span className="text-muted">|</span>
          <span>
            Kapanan İşlem: <strong className="text-ink">{totals?.closed_count ?? closedTrades.length}</strong>
          </span>
          <span className="text-muted">|</span>
          <span>
            Gerçekleşen İsabet:{" "}
            <strong className="text-emerald-300">%{(totals?.win_rate_pct ?? 0).toFixed(1)}</strong>
            {totals && totals.avg_ai_confidence_pct > 0 ? (
              <span className="text-muted"> (Ort. AI Güven %{totals.avg_ai_confidence_pct.toFixed(1)})</span>
            ) : null}
          </span>
          <span className="text-muted">|</span>
          <span>
            Toplam Net Kâr:{" "}
            <strong className={(totals?.net_pnl_usd ?? 0) >= 0 ? "text-long" : "text-short"}>
              {fmtSignedUsd(totals?.net_pnl_usd)} ({fmtSignedR(totals?.net_r)})
            </strong>
          </span>
          {highlights?.most_profitable_tf && (
            <>
              <span className="text-muted">|</span>
              <span className="inline-flex items-center gap-1 text-gold font-bold">
                <Trophy className="w-3 h-3 shrink-0" />
                <span>
                  En Kârlı Periyot: {highlights.most_profitable_tf.timeframe_label_tr} (
                  {fmtSignedUsd(highlights.most_profitable_tf.net_pnl_usd)})
                </span>
              </span>
            </>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1 font-mono text-[10px]">
          <button
            type="button"
            data-testid="ai-sim-reset-100-btn"
            disabled={resettingSim}
            onClick={() => void handleResetHundredUsd()}
            title="Sanal Test Simülasyonu bakiyesini $100.00 başlangıç seviyesine sıfırlar (AI Beyin öğrenme hafızası korunur)"
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-gold/50 bg-gold/10 hover:bg-gold/20 font-sans font-bold text-gold disabled:opacity-50 transition-colors"
          >
            <RotateCcw className={`w-2.5 h-2.5 ${resettingSim ? "animate-spin" : ""}`} />
            <span>🔄 $100 Sıfırla</span>
          </button>

          {onUpdateConfig && (
            <>
            <button
              type="button"
              data-testid="ai-sim-toggle-nova-btn"
              disabled={savingTf}
              onClick={() => void handleToggleNovaEngine()}
              className={`px-2 py-0.5 rounded border font-sans font-semibold transition-colors ${
                novaEngineActive
                  ? "bg-emerald-500/20 border-emerald-400/60 text-emerald-200"
                  : "bg-[#101723] border-[#243146] text-muted hover:text-ink"
              }`}
              title="NOVA AI çoklu zaman dilimi (1dk–4sa) otonom kağıt işlem takibini aç/kapat"
            >
              {novaEngineActive ? "✦ NOVA AI Çoklu Periyot: AÇIK" : "✦ NOVA AI Çoklu Periyot: KAPALI"}
            </button>
            {ALL_NOVA_TFS.map((tf) => {
              const checked = activeNovaTfs.includes(tf.id);
              return (
                <button
                  key={tf.id}
                  type="button"
                  disabled={savingTf}
                  data-testid={`ai-sim-active-tf-${tf.id}`}
                  onClick={() => void handleToggleScanTf(tf.id)}
                  className={`inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded border transition-colors ${
                    checked
                      ? "bg-[#142032] border-sky-400/55 text-sky-200 font-semibold"
                      : "bg-[#0A0F17] border-[#1D2738] text-muted hover:text-ink"
                  }`}
                  title={`${tf.label} NOVA AI taramasını ${checked ? "kapat" : "aç"}`}
                >
                  {checked ? <CheckSquare className="w-2.5 h-2.5" /> : <Square className="w-2.5 h-2.5" />}
                  <span>{tf.label}</span>
                </button>
              );
            })}
            </>
          )}
        </div>
      </div>

      {/* 2. HIGHLIGHT BADGES (MOST PROFITABLE TF / MOST ACCURATE TF / BEST COMBO / WEAKEST TF) */}
      {highlights && (highlights.most_profitable_tf || highlights.most_accurate_tf || highlights.best_combo) && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-1.5 font-mono text-[10px]">
          <div className="rounded-lg border border-gold/40 bg-gold/10 px-2.5 py-1.5">
            <span className="font-sans text-[9.5px] text-gold font-bold block">
              🏆 En Çok Para Kazandıran Periyot
            </span>
            {highlights.most_profitable_tf ? (
              <span className="text-ink font-semibold">
                {highlights.most_profitable_tf.timeframe_label_tr} ·{" "}
                <strong className={highlights.most_profitable_tf.net_pnl_usd >= 0 ? "text-long" : "text-short"}>
                  {fmtSignedUsd(highlights.most_profitable_tf.net_pnl_usd)}
                </strong>{" "}
                ({fmtSignedR(highlights.most_profitable_tf.net_r)})
              </span>
            ) : (
              <span className="text-muted">İlk kapanış bekleniyor</span>
            )}
          </div>

          <div className="rounded-lg border border-emerald-400/40 bg-emerald-500/10 px-2.5 py-1.5">
            <span className="font-sans text-[9.5px] text-emerald-300 font-bold block">
              🎯 En Yüksek İsabetli Zaman Dilimi
            </span>
            {highlights.most_accurate_tf ? (
              <span className="text-ink font-semibold">
                {highlights.most_accurate_tf.timeframe_label_tr} ·{" "}
                <strong className="text-emerald-300">%{highlights.most_accurate_tf.win_rate_pct.toFixed(1)}</strong>{" "}
                <span className="text-muted">({highlights.most_accurate_tf.source_tr})</span>
              </span>
            ) : (
              <span className="text-muted">Ölçülüyor</span>
            )}
          </div>

          <div className="rounded-lg border border-sky-400/40 bg-sky-500/10 px-2.5 py-1.5">
            <span className="font-sans text-[9.5px] text-sky-300 font-bold block">
              ⭐ En İyi Parite × Zaman Dilimi
            </span>
            {highlights.best_combo ? (
              <button
                type="button"
                onClick={() => onJumpToChart?.(highlights.best_combo!.symbol, highlights.best_combo!.timeframe)}
                className="text-ink font-semibold hover:text-gold text-left truncate max-w-full"
              >
                {highlights.best_combo.symbol} ({highlights.best_combo.timeframe_label_tr}) · %
                {highlights.best_combo.win_rate_pct.toFixed(1)} ·{" "}
                {fmtSignedUsd(highlights.best_combo.net_pnl_usd)}
              </button>
            ) : (
              <span className="text-muted">Ölçülüyor</span>
            )}
          </div>

          <div className="rounded-lg border border-[#243044] bg-[#0B1018] px-2.5 py-1.5">
            <span className="font-sans text-[9.5px] text-amber-300 font-bold block">
              ⚠️ En Zayıf / Dikkat Periyodu
            </span>
            {highlights.weakest_tf ? (
              <span className="text-ink font-semibold">
                {highlights.weakest_tf.timeframe_label_tr} ·{" "}
                <strong className={highlights.weakest_tf.net_pnl_usd >= 0 ? "text-ink" : "text-short"}>
                  {fmtSignedUsd(highlights.weakest_tf.net_pnl_usd)}
                </strong>{" "}
                (%{highlights.weakest_tf.win_rate_pct.toFixed(0)} isabet)
              </span>
            ) : (
              <span className="text-muted">Olumsuz ayrışan periyot yok</span>
            )}
          </div>
        </div>
      )}

      {/* 3. CLICKABLE PER-TIMEFRAME BREAKDOWN CARDS (`1dk · 5dk · 10dk · 15dk · 30dk · 1sa · 4sa`) */}
      <div className="space-y-1">
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <span className="text-[10.5px] font-semibold text-ink inline-flex items-center gap-1">
            <Target className="w-3.5 h-3.5 text-sky-300" />
            <span>Zaman Dilimi Bazlı Kâr &amp; Doğruluk Tablosu (Filtrelemek için periyoda tıklayın)</span>
          </span>
          {tfFilter !== "ALL" && (
            <button
              type="button"
              onClick={() => setTfFilter("ALL")}
              className="px-2 py-0.5 rounded bg-elevated border border-gold/40 text-[10px] font-semibold text-gold"
            >
              ✕ Filtreyi Kaldır (Tüm Periyotlar)
            </button>
          )}
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-1.5 font-mono tabular-nums">
          {byTf.map((row) => {
            const selected = tfFilter === row.timeframe;
            const totalCnt = row.open_count + row.closed_count;
            const displayAcc =
              row.closed_count > 0
                ? `%${row.win_rate_pct.toFixed(0)} İsabet`
                : row.oos_benchmark_accuracy_pct != null
                  ? `OOS %${row.oos_benchmark_accuracy_pct.toFixed(0)}`
                  : "0 işlem";
            return (
              <button
                key={row.timeframe}
                type="button"
                data-testid={`ai-sim-tf-card-${row.timeframe}`}
                onClick={() => setTfFilter((cur) => (cur === row.timeframe ? "ALL" : row.timeframe))}
                className={`p-2 rounded-xl border text-left transition-all ${
                  selected
                    ? "bg-[#152236] border-gold ring-1 ring-gold/50"
                    : totalCnt > 0
                      ? "bg-[#0B111B] border-[#223149] hover:border-sky-400/55"
                      : "bg-[#080C12] border-[#172131] opacity-85 hover:opacity-100"
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-bold text-ink">{row.timeframe_label_tr}</span>
                  <span className="text-[9.5px] text-muted">
                    {row.open_count > 0 ? `${row.open_count}A/` : ""}
                    {row.closed_count}K
                  </span>
                </div>
                <div
                  className={`text-[11px] font-bold mt-0.5 ${
                    row.net_pnl_usd > 0 ? "text-long" : row.net_pnl_usd < 0 ? "text-short" : "text-muted"
                  }`}
                >
                  {fmtSignedUsd(row.net_pnl_usd)} ({fmtSignedR(row.net_r)})
                </div>
                <div className="text-[9.5px] text-emerald-300/90 flex items-center justify-between gap-1 mt-0.5">
                  <span>{displayAcc}</span>
                  {row.best_pair && <span className="text-sky-300 truncate">{row.best_pair}</span>}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* 4. 🧠 AI ANALYST & STRATEGY COACH BOX (`ai_coach_insights_tr`) */}
      {coachInsights.length > 0 && (
        <div
          data-testid="ai-simulation-coach-box"
          className="rounded-xl border border-indigo-400/40 bg-[#09101D] p-2.5 space-y-1.5"
        >
          <div className="flex items-center gap-1.5 text-[11px] font-bold text-indigo-200">
            <Brain className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            <span>🧠 Quantum AI Analist Koçu (Canlı İşlem ve Zaman Dilimi Yorumu)</span>
          </div>
          <ul className="space-y-1 text-[10.5px] leading-snug text-ink/90">
            {coachInsights.map((line, idx) => (
              <li key={idx} className="flex items-start gap-1.5">
                <span className="text-emerald-400 font-bold shrink-0">•</span>
                <span>{line}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* 5. LIVE OPEN & CLOSED AI TRADES FEED */}
      <div className="rounded-xl border border-[#1E293B] bg-[#070B11] p-2 space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex items-center gap-1">
            {(
              [
                { id: "ALL", label: `Tüm AI İşlemleri (${openTrades.length + closedTrades.length})` },
                { id: "OPEN", label: `Canlı Açık (${openTrades.length})` },
                { id: "CLOSED", label: `Kapananlar (${closedTrades.length})` },
              ] as const
            ).map((st) => (
              <button
                key={st.id}
                type="button"
                data-testid={`ai-sim-feed-filter-${st.id.toLowerCase()}`}
                onClick={() => setStatusFilter(st.id)}
                className={`px-2 py-0.5 rounded-lg text-[10px] font-semibold border transition-colors ${
                  statusFilter === st.id
                    ? "bg-[#152033] border-sky-400/60 text-sky-200"
                    : "bg-[#0B1018] border-[#1B2536] text-muted hover:text-ink"
                }`}
              >
                {st.label}
              </button>
            ))}
          </div>
          <span className="text-[10px] font-mono text-muted">
            Gösterilen: <strong className="text-ink">{allTrades.length}</strong> işlem
            {tfFilter !== "ALL" ? ` (${ALL_NOVA_TFS.find((x) => x.id === tfFilter)?.label || tfFilter})` : ""}
          </span>
        </div>

        {allTrades.length === 0 ? (
          <div className="py-4 text-center text-[11px] text-muted">
            Seçili filtrede henüz kaydedilmiş AI simülasyon işlemi bulunmuyor. Yapay zekâ aktif periyotlarda kapanan
            mumları canlı taramaya devam ediyor.
          </div>
        ) : (
          <div className="overflow-x-auto max-h-56 overflow-y-auto">
            <table className="w-full text-left font-mono text-[10.5px] border-collapse tabular-nums">
              <thead>
                <tr className="border-b border-[#1D283A] text-muted text-[9.5px] font-sans">
                  <th className="py-1 pr-2">Durum</th>
                  <th className="py-1 pr-2">Parite</th>
                  <th className="py-1 pr-2">Periyot</th>
                  <th className="py-1 pr-2">Yön</th>
                  <th className="py-1 pr-2">AI Güven / OOS</th>
                  <th className="py-1 pr-2">Giriş → Çıkış/Güncel</th>
                  <th className="py-1 pr-2">SL / TP1 / TP2</th>
                  <th className="py-1 pr-2">Çıkış Nedeni &amp; Süre</th>
                  <th className="py-1 pr-2 text-right">Net K/Z ($ · R)</th>
                  <th className="py-1 pl-1 text-right">Grafik</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#141D2B]">
                {allTrades.slice(0, 40).map((t) => {
                  const isOpen = t.status === "OPEN";
                  const tfCode = t.timeframe || "15m";
                  const tfLbl = t.timeframe_label_tr || ALL_NOVA_TFS.find((x) => x.id === tfCode)?.label || tfCode;
                  const netUsd =
                    t.net_pnl_usd ??
                    (isOpen
                      ? Number(t.realized_pnl ?? 0) + Number(t.unrealized_pnl ?? 0)
                      : Number(t.realized_pnl ?? 0));
                  const netR = t.net_r ?? t.realized_r ?? 0;
                  const confPct = t.ai_confidence_pct ?? 68.0;
                  const curOrExit = t.current_or_exit_price ?? (isOpen ? t.current_price : t.exit_price ?? t.current_price);
                  return (
                    <tr key={t.id} className="hover:bg-[#0E1624]">
                      <td className="py-1 pr-2 whitespace-nowrap">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[9px] font-sans font-bold ${
                            isOpen
                              ? "bg-sky-500/20 border border-sky-400/50 text-sky-200"
                              : "bg-elevated border border-hairline text-muted"
                          }`}
                        >
                          {isOpen ? "GİRİŞ · AÇIK" : "ÇIKIŞ · KAPANDI"}
                        </span>
                      </td>
                      <td className="py-1 pr-2 whitespace-nowrap font-bold text-ink">{t.symbol}</td>
                      <td className="py-1 pr-2 whitespace-nowrap">
                        <span className="px-1.5 py-0.5 rounded bg-indigo-500/15 border border-indigo-400/45 text-[9.5px] font-bold text-indigo-200">
                          {tfLbl}
                        </span>
                      </td>
                      <td className="py-1 pr-2 whitespace-nowrap">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[9.5px] font-bold ${
                            t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                          }`}
                        >
                          {t.direction === "BUY" ? "AL" : "SAT"}
                        </span>
                      </td>
                      <td className="py-1 pr-2 whitespace-nowrap text-emerald-300">
                        %{confPct.toFixed(1)}
                        {t.slot_oos_accuracy_pct != null ? (
                          <span className="text-muted text-[9.5px]"> (OOS %{t.slot_oos_accuracy_pct.toFixed(0)})</span>
                        ) : null}
                      </td>
                      <td className="py-1 pr-2 whitespace-nowrap text-ink">
                        {fmtPrice(t.entry_price)} → <strong>{fmtPrice(curOrExit)}</strong>
                      </td>
                      <td className="py-1 pr-2 whitespace-nowrap text-muted text-[9.5px]">
                        SL {fmtPrice(t.sl_price ?? t.stop_loss)} · TP1 {fmtPrice(t.tp1_price ?? t.tp1)} · TP2{" "}
                        {fmtPrice(t.tp2_price ?? t.tp2)}
                      </td>
                      <td className="py-1 pr-2 whitespace-nowrap font-sans text-[10px] text-ink/90">
                        {t.close_reason_tr || (isOpen ? "Açık Takipte" : "Kapatıldı")}
                        {t.duration_tr ? <span className="text-muted"> · {t.duration_tr}</span> : null}
                      </td>
                      <td
                        className={`py-1 pr-2 text-right font-bold whitespace-nowrap ${
                          netUsd >= 0 ? "text-long" : "text-short"
                        }`}
                      >
                        {fmtSignedUsd(netUsd)} ({fmtSignedR(netR)})
                      </td>
                      <td className="py-1 pl-1 text-right whitespace-nowrap">
                        {onJumpToChart && (
                          <button
                            type="button"
                            onClick={() => onJumpToChart(t.symbol, tfCode)}
                            title={`${t.symbol} · ${tfLbl} grafiğine git`}
                            className="px-1.5 py-0.5 rounded bg-[#131D2E] hover:bg-[#1B2940] border border-[#2A3B56] text-sky-300 text-[9.5px] font-sans font-semibold inline-flex items-center gap-0.5"
                          >
                            <span>Grafik</span>
                            <ExternalLink className="w-2.5 h-2.5" />
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
