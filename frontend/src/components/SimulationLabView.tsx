"use client";

import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FlaskConical,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  Timer,
  X,
  XCircle,
  Zap,
} from "lucide-react";
import type { ElitePair, SimBookName, SimEvent, SimPosition, SimVerdict } from "@/lib/types";
import {
  fmtClock,
  fmtHold,
  fmtPx,
  fmtUsd,
  newsLabelText,
  newsToneClass,
} from "@/lib/format";
import { formatDirection } from "@/lib/i18n";
import { LeverageBadge } from "@/components/LeverageBadge";
import { useTerminalStore } from "@/store/useTerminalStore";
import { EquityCurveChart } from "@/components/sim/EquityCurveChart";
import { NewsImpactMeter } from "@/components/sim/NewsImpactMeter";
import { OpportunityQuickTrade } from "@/components/sim/OpportunityQuickTrade";
import { SignalSimulatorReportPanel } from "@/components/SignalSimulatorReportPanel";

const STAGE_TEXT_TR: Record<SimPosition["stage"], string> = {
  INITIAL: "İlk Giriş",
  TP1_SCALED: "TP1 ✓ · Başa Baş (BE)",
  TP2_TRAILING: "TP2 ✓ · İz Süren",
  EXTENDED: "TP3 ✓ · Uzatıldı",
};

const STAGE_TEXT_EN: Record<SimPosition["stage"], string> = {
  INITIAL: "Initial",
  TP1_SCALED: "TP1 ✓ · BE",
  TP2_TRAILING: "TP2 ✓ · Trailing",
  EXTENDED: "TP3 ✓ · Extended",
};

const VERDICT_STYLE: Record<SimVerdict, { tr: string; en: string; cls: string }> = {
  NOT_STARTED: { tr: "Başlamadı", en: "Not started", cls: "border-hairline text-muted" },
  IN_PROGRESS: { tr: "Devam Ediyor", en: "In progress", cls: "border-gold/40 text-gold" },
  READY_FOR_LIVE: { tr: "Canlıya Hazır", en: "Ready for live", cls: "border-long/60 text-long" },
  NOT_READY: { tr: "Hazır Değil", en: "Not ready", cls: "border-short/60 text-short" },
};

const EVENT_TONE: Record<string, string> = {
  ENTRY: "text-ink",
  SCALE_OUT: "text-long",
  BREAKEVEN: "text-long",
  TRAIL: "text-gold",
  NEWS_TIGHTEN: "text-gold",
  NEWS_BLOCK: "text-short",
  PRECISION_EXIT: "text-gold",
  STOP: "text-short",
  TARGET: "text-long",
  MANUAL_CLOSE: "text-muted",
  TRIAL: "text-muted",
};

function pnlClass(v: number): string {
  return v >= 0 ? "text-long" : "text-short";
}

function EliteSlot({
  pair,
  position,
  isTr,
}: {
  pair?: ElitePair;
  position?: SimPosition;
  isTr: boolean;
}) {
  if (!pair) {
    return (
      <div className="p-2.5 rounded border border-dashed border-hairline text-[11px] text-muted flex items-center justify-center min-h-[92px] text-center">
        {isTr ? "Boş slot — tüm kapıları geçen parite bekleniyor" : "Open slot — waiting for a qualifying pair"}
      </div>
    );
  }
  const isBuy = pair.direction === "BUY";
  return (
    <div className="p-2.5 rounded bg-canvas border border-hairline space-y-1.5 min-h-[92px]">
      <div className="flex items-center justify-between gap-1">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="font-mono text-[10px] text-muted">#{pair.rank}</span>
          <span className="font-mono text-xs font-bold text-ink truncate">{pair.symbol}</span>
        </div>
        <span className={`font-mono text-[10px] font-bold ${isBuy ? "text-long" : "text-short"}`}>
          {formatDirection(pair.direction, isTr ? "tr" : "en")}
        </span>
      </div>
      <div className="grid grid-cols-3 gap-1 text-[10px] font-mono tabular-nums text-muted">
        <span>
          α <span className="text-gold font-semibold">{pair.alpha_score}</span>
        </span>
        <span>
          ADX <span className="text-ink">{pair.adx.toFixed(0)}</span>
        </span>
        <span>
          CHOP <span className="text-ink">{pair.chop.toFixed(0)}</span>
        </span>
      </div>
      <div className="flex items-center justify-between gap-1">
        <span className={`px-1.5 rounded border text-[10px] ${newsToneClass(pair.news_label)}`}>
          {newsLabelText(pair.news_label, isTr ? "tr" : "en")}
        </span>
        {position ? (
          <span className={`font-mono text-[11px] font-semibold tabular-nums ${pnlClass(position.unrealized_pnl + position.realized_pnl)}`}>
            {fmtUsd(position.unrealized_pnl + position.realized_pnl, true)}
          </span>
        ) : (
          <span className="font-mono text-[10px] text-muted">1:{pair.rr_ratio.toFixed(1)}</span>
        )}
      </div>
    </div>
  );
}

function EventRow({ ev, isTr }: { ev: SimEvent; isTr: boolean }) {
  const time = new Date(ev.ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  return (
    <li className="px-3 py-1.5 text-[11px] flex items-start gap-2">
      <span className="font-mono text-muted tabular-nums shrink-0">{time}</span>
      <span className={`font-mono shrink-0 w-14 ${ev.book === "TRIAL" ? "text-gold" : "text-muted"}`}>
        {ev.book === "TRIAL" ? "72S" : isTr ? "Manuel" : "Manual"}
      </span>
      <span className="font-mono font-semibold text-ink shrink-0 w-20 truncate">{ev.symbol}</span>
      <span className={`flex-1 min-w-0 ${EVENT_TONE[ev.kind] ?? "text-ink"}`}>
        {ev.message}
        {ev.news_driven && (
          <span className="ml-1.5 px-1 rounded bg-gold/15 text-gold text-[10px] align-middle">
            {isTr ? "haber" : "news"}
          </span>
        )}
      </span>
    </li>
  );
}

export function SimulationLabView() {
  const {
    simState,
    simReceivedAt,
    simBusy,
    locale,
    fetchSimState,
    startTrial,
    pauseTrial,
    resetTrial,
    quickEnterSim,
    closeSimPosition,
    resetManualSim,
  } = useTerminalStore();

  const isTr = locale === "tr";
  const [nowMs, setNowMs] = useState<number>(0);
  const [curveBook, setCurveBook] = useState<SimBookName>("TRIAL");
  const [positionFilter, setPositionFilter] = useState<"ALL" | SimBookName>("ALL");

  useEffect(() => {
    setNowMs(Date.now());
    void fetchSimState();
    const poll = setInterval(() => void fetchSimState(), 10000);
    const clock = setInterval(() => setNowMs(Date.now()), 1000);
    return () => {
      clearInterval(poll);
      clearInterval(clock);
    };
  }, [fetchSimState]);

  const trial = simState?.trial;
  const elapsed = useMemo(() => {
    if (!trial) return 0;
    if (trial.status !== "RUNNING") return trial.elapsed_sec;
    const extra = nowMs > 0 && simReceivedAt > 0 ? Math.max(0, nowMs - simReceivedAt) / 1000 : 0;
    return Math.min(trial.duration_sec, trial.elapsed_sec + extra);
  }, [trial, nowMs, simReceivedAt]);

  const openPositions = simState?.open_positions ?? [];
  const manualOpenSymbols = useMemo(
    () => new Set(openPositions.filter((p) => p.book === "MANUAL").map((p) => p.symbol)),
    [openPositions]
  );
  const trialPosBySymbol = useMemo(() => {
    const m = new Map<string, SimPosition>();
    for (const p of openPositions) if (p.book === "TRIAL") m.set(p.symbol, p);
    return m;
  }, [openPositions]);

  if (!simState || !trial) {
    return (
      <div className="flex-1 flex items-center justify-center bg-canvas text-sm text-muted">
        {isTr ? "Simülasyon laboratuvarı yükleniyor…" : "Loading simulation lab…"}
      </div>
    );
  }

  const duration = trial.duration_sec;
  const remaining = Math.max(0, duration - elapsed);
  const progress = Math.min(100, (elapsed / duration) * 100);
  const trialBook = simState.books.TRIAL;
  const manualBook = simState.books.MANUAL;
  const curveSummary = curveBook === "TRIAL" ? trialBook : manualBook;
  const curvePoints = simState.equity_curves[curveBook] ?? [];
  const scorecard = simState.scorecard;
  const verdict = scorecard ? VERDICT_STYLE[scorecard.verdict] : VERDICT_STYLE.NOT_STARTED;
  const noLiveFeeds = (simState.data_mode?.live_symbols.length ?? 0) === 0;
  const stageText = isTr ? STAGE_TEXT_TR : STAGE_TEXT_EN;

  const filteredPositions = openPositions.filter((p) => positionFilter === "ALL" || p.book === positionFilter);
  const eliteSlots = Array.from({ length: 10 }, (_, i) => simState.elite_pairs[i]);

  const trialStatusLabel = (st: string) => {
    if (!isTr) return st.charAt(0) + st.slice(1).toLowerCase();
    if (st === "RUNNING") return "Çalışıyor";
    if (st === "PAUSED") return "Duraklatıldı";
    if (st === "COMPLETED") return "Tamamlandı";
    return "Beklemede";
  };

  const confirmReset = () => {
    const msg = isTr
      ? "72S deneme sıfırlansın mı? Deneme defteri, sermaye eğrisi ve skor kartı temizlenir."
      : "Reset the 72H trial? This clears the trial book, equity curve and scorecard.";
    if (window.confirm(msg)) {
      void resetTrial();
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 bg-canvas">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-base sm:text-lg font-semibold text-ink flex items-center gap-2">
            <FlaskConical className="w-5 h-5 text-gold shrink-0" />
            <span>{isTr ? "Simülasyon & 72S Otonom Laboratuvarı" : "Simulation Lab & 72H Autonomous Trial"}</span>
          </h1>
          <p className="text-xs text-muted max-w-2xl">
            {isTr
              ? "Gerçek canlı fiyat akışı üzerinde sıfır riskli işlem simülasyonu. Her giriş, tutma ve çıkış kararı teknik onay ve anlık haber analiziyle birleştirilir."
              : "Zero-risk trading on the live price stream. Every entry, hold and exit is fused with technical confluence and real-time news analysis."}
          </p>
        </div>
        {simState.data_mode && (
          <div
            className={`flex items-start gap-2 max-w-md px-3 py-2 rounded border text-[11px] ${
              noLiveFeeds ? "border-short/50 bg-short/10 text-short" : "border-hairline bg-panel text-muted"
            }`}
          >
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
            <span>{simState.data_mode.note}</span>
          </div>
        )}
      </div>

      {/* Always-On Approved Signal Simulator & AI Self-Learning Report */}
      <SignalSimulatorReportPanel />

      {/* Trial control + equity curve */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-5 p-4 rounded bg-panel border border-hairline space-y-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink flex items-center gap-1.5">
                <Timer className="w-4 h-4 text-gold" />
                {isTr ? "72 Saatlik Otonom Deneme" : "72-Hour Autonomous Trial"}
              </h2>
              <p className="text-[11px] text-muted">
                {isTr
                  ? "En iyi 10 elit pariteye kilitlenir ve $100,000 sanal sermayeyle işlem yapar."
                  : "Locks onto the Top 10 elite pairs and trades them on $100,000 simulated capital."}
              </p>
            </div>
            <span
              className={`px-2 py-0.5 rounded border font-mono text-[11px] ${
                trial.status === "RUNNING"
                  ? "border-long/50 text-long"
                  : trial.status === "PAUSED"
                    ? "border-gold/50 text-gold"
                    : trial.status === "COMPLETED"
                      ? "border-long/50 text-ink"
                      : "border-hairline text-muted"
              }`}
            >
              {trial.status === "RUNNING" && (
                <span className="inline-block w-1.5 h-1.5 rounded-full bg-long mr-1.5 align-middle animate-pulse motion-reduce:animate-none" />
              )}
              {trialStatusLabel(trial.status)}
            </span>
          </div>

          <div>
            <div className="flex items-end justify-between gap-2">
              <div>
                <div className="text-[11px] text-muted">{isTr ? "Kalan Süre" : "Time remaining"}</div>
                <div className="font-mono text-4xl font-bold tabular-nums text-ink leading-none tracking-tight">
                  {fmtClock(remaining)}
                </div>
              </div>
              <div className="text-right font-mono text-xs tabular-nums text-muted">
                {fmtClock(elapsed)} {isTr ? "geçen" : "elapsed"}
                <div className="text-ink">%{progress.toFixed(2)}</div>
              </div>
            </div>
            <div className="mt-2 h-1.5 rounded bg-canvas overflow-hidden">
              <div className="h-full bg-gold transition-all duration-700 motion-reduce:transition-none" style={{ width: `${progress}%` }} />
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {[
              { label: isTr ? "Deneme Varlığı" : "Trial equity", value: fmtUsd(trialBook.equity) },
              {
                label: isTr ? "Getiri" : "Return",
                value: `${trialBook.return_pct >= 0 ? "+" : ""}%${trialBook.return_pct.toFixed(2)}`,
                tone: pnlClass(trialBook.return_pct),
              },
              { label: isTr ? "Açık / Giriş" : "Open / entries", value: `${trialBook.open_positions} / ${trial.total_entries}` },
              { label: isTr ? "Maks. Düşüş" : "Max drawdown", value: `%${trialBook.max_drawdown_pct.toFixed(2)}` },
            ].map((m) => (
              <div key={m.label} className="p-2 rounded bg-canvas border border-hairline">
                <div className="text-[10px] text-muted">{m.label}</div>
                <div className={`font-mono text-sm font-semibold tabular-nums ${m.tone ?? "text-ink"}`}>{m.value}</div>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap gap-2">
            {trial.status !== "RUNNING" && (
              <button
                onClick={() => void startTrial()}
                disabled={simBusy === "trial"}
                className="h-9 px-4 rounded bg-long text-canvas text-xs font-semibold inline-flex items-center gap-1.5 hover:bg-long/90 disabled:opacity-50"
              >
                <Play className="w-3.5 h-3.5" />
                {trial.status === "PAUSED"
                  ? isTr ? "Denemeye Devam Et" : "Resume trial"
                  : trial.status === "COMPLETED"
                    ? isTr ? "Yeni 72S Deneme Başlat" : "Start new 72H trial"
                    : isTr ? "72S Denemeyi Başlat" : "Start 72H trial"}
              </button>
            )}
            {trial.status === "RUNNING" && (
              <button
                onClick={() => void pauseTrial()}
                disabled={simBusy === "trial"}
                className="h-9 px-4 rounded bg-elevated border border-hairline text-ink text-xs font-semibold inline-flex items-center gap-1.5 hover:bg-hairline disabled:opacity-50"
              >
                <Pause className="w-3.5 h-3.5" />
                {isTr ? "Denemeyi Duraklat" : "Pause trial"}
              </button>
            )}
            <button
              data-ai-target="sim-trial-reset-btn"
              onClick={confirmReset}
              disabled={simBusy === "trial" || trial.status === "IDLE"}
              className="h-9 px-3 rounded bg-canvas border border-hairline text-muted text-xs font-medium inline-flex items-center gap-1.5 hover:text-short hover:border-short/40 disabled:opacity-40"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              {isTr ? "Sıfırla" : "Reset"}
            </button>
          </div>
          <p className="text-[11px] text-muted leading-relaxed">
            {isTr
              ? "Duraklatma sayacı ve yeni girişleri durdurur. Açık pozisyonlarda stop, iz süren ve haber çıkışları aktif kalır."
              : "Pausing stops the clock and new entries. Open positions keep their stops, trailing and news exits."}
          </p>
        </section>

        <section className="xl:col-span-7 p-4 rounded bg-panel border border-hairline space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">
                {isTr ? "Canlı Sermaye Eğrisi" : "Live equity curve"}
              </h2>
              <p className="text-[11px] text-muted font-mono tabular-nums">
                {fmtUsd(curveSummary.equity)} ·{" "}
                <span className={pnlClass(curveSummary.return_pct)}>
                  {curveSummary.return_pct >= 0 ? "+" : ""}%{curveSummary.return_pct.toFixed(2)}
                </span>{" "}
                · {isTr ? "açık" : "unrealized"} {fmtUsd(curveSummary.unrealized_pnl, true)}
              </p>
            </div>
            <div className="flex bg-canvas rounded border border-hairline p-0.5" role="tablist">
              {(["TRIAL", "MANUAL"] as SimBookName[]).map((b) => (
                <button
                  key={b}
                  role="tab"
                  aria-selected={curveBook === b}
                  onClick={() => setCurveBook(b)}
                  className={`px-2.5 py-1 rounded text-[11px] ${
                    curveBook === b ? "bg-elevated text-gold font-semibold" : "text-muted hover:text-ink"
                  }`}
                >
                  {b === "TRIAL"
                    ? isTr ? "72S Deneme" : "72H trial"
                    : isTr ? "Manuel Sim" : "Manual sim"}
                </button>
              ))}
            </div>
          </div>
          <EquityCurveChart
            points={curvePoints}
            baseline={curveSummary.starting_equity}
            emptyText={
              curveBook === "TRIAL"
                ? isTr
                  ? "Deneme başlatıldığında dakikada bir nokta çizilir."
                  : "The curve plots one point per minute once the trial is running."
                : isTr
                  ? "Manuel sermaye eğrisi dakikada bir nokta çizer."
                  : "The manual curve plots one point per minute."
            }
          />
        </section>
      </div>

      {/* Elite pairs + news meter */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-8 p-4 rounded bg-panel border border-hairline space-y-3">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink flex items-center gap-1.5">
                <ShieldCheck className="w-4 h-4 text-long" />
                {isTr
                  ? `İlk 10 Elit Parite (${simState.elite_pairs.length}/10 Kilitli)`
                  : `Top 10 Elite Pairs (${simState.elite_pairs.length}/10 Locked)`}
              </h2>
              <p className="text-[11px] text-muted">
                {isTr
                  ? "Kapılar: Trend Kilidi · ADX > 22 · CHOP < 45 · Spread Limiti · R:R ≥ 1:2 · Haber Çelişkisi Yok"
                  : "Gates: Hard Trend-Lock · ADX > 22 · CHOP < 45 · Spread Limit · R:R ≥ 1:2 · Aligned News"}
              </p>
            </div>
            {trial.last_selection_at && (
              <span className="text-[11px] font-mono text-muted">
                {isTr ? "Yeniden Sıralandı:" : "Re-ranked"}{" "}
                {new Date(trial.last_selection_at).toLocaleTimeString()}
              </span>
            )}
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2">
            {eliteSlots.map((pair, i) => (
              <EliteSlot
                key={pair?.symbol ?? `slot-${i}`}
                pair={pair}
                position={pair ? trialPosBySymbol.get(pair.symbol) : undefined}
                isTr={isTr}
              />
            ))}
          </div>
          {simState.standby_pairs.length > 0 && (
            <details className="group">
              <summary className="cursor-pointer text-[11px] text-muted hover:text-ink select-none">
                {isTr
                  ? `Beklemede (${simState.standby_pairs.length}) — bu pariteler neden işleme girmiyor`
                  : `Standby (${simState.standby_pairs.length}) — why these pairs are not trading`}
              </summary>
              <ul className="mt-2 grid grid-cols-1 md:grid-cols-2 gap-x-4 gap-y-1">
                {simState.standby_pairs.map((p) => (
                  <li key={p.symbol} className="text-[11px] flex gap-2">
                    <span className="font-mono text-ink w-20 shrink-0">{p.symbol}</span>
                    <span className="text-muted">{p.reasons.join(" · ")}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </section>

        <div className="xl:col-span-4">
          <NewsImpactMeter meter={simState.news_meter} positions={openPositions} />
        </div>
      </div>

      {/* Live opportunities + open positions */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-5 rounded bg-panel border border-hairline overflow-hidden">
          <div className="px-4 py-2.5 border-b border-hairline flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink flex items-center gap-1.5">
                <Zap className="w-4 h-4 text-gold" />
                {isTr ? "Canlı Fırsat Pariteleri" : "Live Opportunity Pairs"}
              </h2>
              <p className="text-[11px] text-muted">
                {isTr
                  ? "Fırsat Tarayıcısı ile eşzamanlı. Hızlı işlem bileti için üzerine gelin."
                  : "Synced with Alpha Scanner. Hover a pair for the quick trade ticket."}
              </p>
            </div>
            <span className="font-mono text-[11px] text-muted shrink-0">
              {simState.opportunities.length} {isTr ? "kurulum" : "setups"}
            </span>
          </div>
          <OpportunityQuickTrade
            opportunities={simState.opportunities}
            openSymbols={manualOpenSymbols}
            busySymbol={simBusy}
            onQuickEnter={(s, lev) => void quickEnterSim(s, lev)}
          />
        </section>

        <section className="xl:col-span-7 rounded bg-panel border border-hairline overflow-hidden flex flex-col">
          <div className="px-4 py-2.5 border-b border-hairline flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">
                {isTr ? "Açık Simülasyon Pozisyonları" : "Open Simulated Positions"}
              </h2>
              <p className="text-[11px] text-muted font-mono tabular-nums">
                {isTr ? "Manuel Cüzdan" : "Manual wallet"} {fmtUsd(manualBook.equity)} (
                {manualBook.return_pct >= 0 ? "+" : ""}%{manualBook.return_pct.toFixed(2)})
              </p>
            </div>
            <div className="flex items-center gap-2">
              <div className="flex bg-canvas rounded border border-hairline p-0.5">
                {(["ALL", "TRIAL", "MANUAL"] as const).map((f) => (
                  <button
                    key={f}
                    onClick={() => setPositionFilter(f)}
                    className={`px-2 py-0.5 rounded text-[11px] ${
                      positionFilter === f ? "bg-elevated text-ink font-semibold" : "text-muted hover:text-ink"
                    }`}
                  >
                    {f === "ALL"
                      ? isTr ? "Tümü" : "All"
                      : f === "TRIAL"
                        ? "72S"
                        : isTr ? "Manuel" : "Manual"}
                  </button>
                ))}
              </div>
              <button
                onClick={() => {
                  const msg = isTr
                    ? "Manuel simülasyon cüzdanı $100,000'a sıfırlansın mı? Açık manuel pozisyonlar kapanır."
                    : "Reset the manual simulation wallet to $100,000? Open manual positions are discarded.";
                  if (window.confirm(msg)) {
                    void resetManualSim();
                  }
                }}
                className="h-7 px-2 rounded border border-hairline text-[11px] text-muted hover:text-ink"
              >
                {isTr ? "Cüzdanı Sıfırla" : "Reset wallet"}
              </button>
            </div>
          </div>
          <div className="overflow-x-auto flex-1">
            {filteredPositions.length === 0 ? (
              <div className="p-6 text-center text-xs text-muted">
                {isTr
                  ? "Açık simülasyon pozisyonu yok. 72S denemeyi başlatın veya bir fırsata hızlı giriş yapın."
                  : "No open simulated positions. Start the 72H trial or quick-enter a live opportunity."}
              </div>
            ) : (
              <>
                <div className="md:hidden p-3 space-y-2.5">
                  {filteredPositions.map((p) => {
                    const total = p.realized_pnl + p.unrealized_pnl;
                    const left = (p.remaining_qty / Math.max(p.initial_qty, 1e-12)) * 100;
                    const hold = (nowMs / 1000 - p.opened_ts) / 60;
                    const roe = p.roe_pct ?? 0;
                    return (
                      <div key={p.id} className="p-3 rounded-xl bg-canvas border border-hairline space-y-2 font-mono tabular-nums">
                        <div className="flex items-start justify-between gap-2">
                          <div className="space-y-1 min-w-0">
                            <div className="flex items-center gap-1.5 flex-wrap">
                              <span className="text-xs font-bold text-ink">{p.symbol}</span>
                              <span
                                className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                                  p.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                                }`}
                              >
                                {p.direction === "BUY" ? (isTr ? "AL" : "LONG") : isTr ? "SAT" : "SHORT"}
                              </span>
                              <LeverageBadge leverage={p.leverage} brokerRatio={p.broker_leverage_ratio} locale={locale} />
                            </div>
                            <div className="text-[10px] text-muted font-sans flex flex-wrap items-center gap-1.5">
                              <span>{p.book === "TRIAL" ? "72S" : isTr ? "Manuel" : "Manual"}</span>
                              <span>· {fmtHold(hold, locale)}</span>
                              <span className={`px-1.5 py-0.5 rounded ${p.stage === "INITIAL" ? "bg-elevated text-muted" : "bg-long/15 text-long"}`}>
                                {stageText[p.stage]}
                              </span>
                            </div>
                          </div>
                          <div className={`text-right ${pnlClass(total)}`}>
                            <div className="text-sm font-bold">{fmtUsd(total, true)}</div>
                            <div className="text-[10px]">
                              {roe >= 0 ? "+" : ""}%{roe.toFixed(1)} ROE · {p.r_multiple >= 0 ? "+" : ""}
                              {p.r_multiple.toFixed(2)}R
                            </div>
                          </div>
                        </div>

                        <div className="grid grid-cols-2 gap-1.5 p-2 rounded-lg bg-panel border border-hairline/70 text-[11px]">
                          <div>
                            <div className="text-[9px] text-muted font-sans">{isTr ? "Giriş → Güncel" : "Entry → Live"}</div>
                            <div className="text-ink font-semibold">
                              {fmtPx(p.entry_price, p.decimals)} → {fmtPx(p.current_price, p.decimals)}
                            </div>
                          </div>
                          <div className="text-right">
                            <div className="text-[9px] text-muted font-sans">{isTr ? "SL / Kalan" : "SL / Left"}</div>
                            <div className="text-ink font-semibold">
                              <span className={p.trailing_active ? "text-gold" : p.breakeven_active ? "text-long" : "text-short"}>
                                {fmtPx(p.stop_loss, p.decimals)}
                              </span>{" "}
                              · %{left.toFixed(0)}
                            </div>
                          </div>
                        </div>

                        <div className="flex items-center justify-between gap-2 pt-0.5">
                          <span className={`text-[10px] px-1.5 py-0.5 rounded border font-sans ${newsToneClass(p.news_label_current)}`}>
                            {newsLabelText(p.news_label_current, locale)}
                          </span>
                          <button
                            type="button"
                            onClick={() => void closeSimPosition(p.id)}
                            className="h-8 px-3 rounded-lg bg-elevated hover:bg-short/20 border border-hairline hover:border-short/40 text-[11px] font-sans font-semibold text-ink hover:text-short inline-flex items-center gap-1"
                          >
                            <X className="w-3.5 h-3.5" />
                            <span>{isTr ? "Pozisyonu Kapat" : "Close Position"}</span>
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
                <table className="hidden md:table w-full text-left border-collapse text-xs">
                <thead className="bg-canvas text-muted border-b border-hairline">
                  <tr>
                    <th className="py-2 px-3 font-medium">{isTr ? "Parite" : "Pair"}</th>
                    <th className="py-2 px-2 font-medium">{isTr ? "Kaldıraç" : "Leverage"}</th>
                    <th className="py-2 px-2 font-medium">{isTr ? "Aşama" : "Stage"}</th>
                    <th className="py-2 px-2 font-medium text-right">{isTr ? "Giriş → Güncel" : "Entry → live"}</th>
                    <th className="py-2 px-2 font-medium text-right">{isTr ? "SL / Likidasyon" : "SL / Liq."}</th>
                    <th className="py-2 px-2 font-medium text-right">{isTr ? "Kalan" : "Left"}</th>
                    <th className="py-2 px-2 font-medium text-right">{isTr ? "Kâr/Zarar ($ | % ROE)" : "PnL ($ | % ROE)"}</th>
                    <th className="py-2 px-2 font-medium">{isTr ? "Haber" : "News"}</th>
                    <th className="py-2 px-3 font-medium text-right">{isTr ? "Kapat" : "Close"}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline/60 font-mono tabular-nums">
                  {filteredPositions.map((p) => {
                    const total = p.realized_pnl + p.unrealized_pnl;
                    const left = (p.remaining_qty / Math.max(p.initial_qty, 1e-12)) * 100;
                    const hold = (nowMs / 1000 - p.opened_ts) / 60;
                    const roe = p.roe_pct ?? 0;
                    return (
                      <tr key={p.id} className="hover:bg-elevated/40">
                        <td className="py-2 px-3">
                          <div className="font-semibold text-ink">
                            {p.symbol}{" "}
                            <span className={p.direction === "BUY" ? "text-long" : "text-short"}>
                              {p.direction === "BUY" ? (isTr ? "AL" : "L") : isTr ? "SAT" : "S"}
                            </span>
                          </div>
                          <div className="text-[10px] text-muted font-sans">
                            {p.book === "TRIAL" ? "72S" : isTr ? "Manuel" : "Manual"} · {fmtHold(hold, locale)} · risk %{p.risk_pct}
                          </div>
                        </td>
                        <td className="py-2 px-2">
                          <LeverageBadge
                            leverage={p.leverage}
                            brokerRatio={p.broker_leverage_ratio}
                            locale={locale}
                          />
                          {p.margin_used ? (
                            <div className="text-[10px] text-muted mt-0.5">
                              {isTr ? "Teminat" : "Margin"} ${Math.round(p.margin_used).toLocaleString()}
                            </div>
                          ) : null}
                        </td>
                        <td className="py-2 px-2">
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded font-sans ${
                              p.stage === "INITIAL" ? "bg-elevated text-muted" : "bg-long/15 text-long"
                            }`}
                          >
                            {stageText[p.stage]}
                          </span>
                        </td>
                        <td className="py-2 px-2 text-right text-ink">
                          {fmtPx(p.entry_price, p.decimals)}
                          <div className="text-[10px] text-muted">{fmtPx(p.current_price, p.decimals)}</div>
                        </td>
                        <td className="py-2 px-2 text-right">
                          <span className={p.trailing_active ? "text-gold" : p.breakeven_active ? "text-long" : "text-short"}>
                            {fmtPx(p.stop_loss, p.decimals)}
                          </span>
                          <div className="text-[10px] text-muted font-sans">
                            {p.trailing_active
                              ? isTr ? "iz süren" : "trailing"
                              : p.news_tightened
                                ? isTr ? "haber-sıkı" : "news-tight"
                                : p.breakeven_active
                                  ? isTr ? "başa baş (BE)" : "breakeven"
                                  : isTr ? "başlangıç" : "initial"}
                            {p.liquidation_price ? ` · Liq ${fmtPx(p.liquidation_price, p.decimals)}` : ""}
                          </div>
                        </td>
                        <td className="py-2 px-2 text-right text-ink">%{left.toFixed(0)}</td>
                        <td className={`py-2 px-2 text-right font-semibold ${pnlClass(total)}`}>
                          {fmtUsd(total, true)}
                          <div className="text-[10px] font-normal">
                            <span className={roe >= 0 ? "text-long" : "text-short"}>
                              {roe >= 0 ? "+" : ""}%{roe.toFixed(1)} ROE
                            </span>{" "}
                            <span className="text-muted">· {p.r_multiple >= 0 ? "+" : ""}{p.r_multiple.toFixed(2)}R</span>
                          </div>
                        </td>
                        <td className="py-2 px-2">
                          <span className={`text-[10px] px-1.5 py-0.5 rounded border font-sans ${newsToneClass(p.news_label_current)}`}>
                            {newsLabelText(p.news_label_current, locale)}
                          </span>
                        </td>
                        <td className="py-2 px-3 text-right">
                          <button
                            onClick={() => void closeSimPosition(p.id)}
                            aria-label={`${p.symbol} pozisyonunu kapat`}
                            className="p-1.5 rounded border border-hairline text-muted hover:text-short hover:border-short/40"
                            title={isTr ? "Pozisyonu Kapat" : "Close position"}
                          >
                            <X className="w-3 h-3" />
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              </>
            )}
          </div>
        </section>
      </div>

      {/* Precision exit log */}
      <section className="rounded bg-panel border border-hairline overflow-hidden">
        <div className="px-4 py-2.5 border-b border-hairline">
          <h2 className="text-sm font-semibold text-ink">
            {isTr ? "İşlem & Hassas Çıkış Günlüğü" : "Execution & Precision Exit Log"}
          </h2>
          <p className="text-[11px] text-muted">
            {isTr
              ? "Kademeli kâr almalar, başa baş (BE) geçişleri, iz süren stop güncellemeleri ve haber odaklı ani çıkışlar."
              : "Scale-outs, breakeven moves, trailing updates, news-driven tightening and instant exits."}
          </p>
        </div>
        {simState.events.length === 0 ? (
          <div className="p-5 text-center text-xs text-muted">
            {isTr ? "Henüz işlem olayı gerçekleşmedi." : "Nothing has happened yet."}
          </div>
        ) : (
          <ul className="divide-y divide-hairline/50 max-h-72 overflow-y-auto">
            {simState.events.map((ev) => (
              <EventRow key={ev.id} ev={ev} isTr={isTr} />
            ))}
          </ul>
        )}
      </section>

      {/* 72H readiness scorecard */}
      {scorecard && (
        <section className="rounded bg-panel border border-hairline overflow-hidden">
          <div className="px-4 py-3 border-b border-hairline flex flex-wrap items-start justify-between gap-3">
            <div className="max-w-2xl">
              <h2 className="text-sm font-semibold text-ink">
                {isTr ? "72 Saatlik Canlıya Geçiş Hazırlık Karnesi" : "72-Hour Readiness Scorecard"}
              </h2>
              <p className="text-[11px] text-muted mt-0.5">{scorecard.verdict_note}</p>
            </div>
            <span className={`px-2.5 py-1 rounded border text-xs font-semibold ${verdict.cls}`}>
              {isTr ? verdict.tr : verdict.en}
            </span>
          </div>

          <div className="px-4 py-3 border-b border-hairline flex flex-wrap gap-2">
            {scorecard.checks.map((c) => (
              <span
                key={c.label}
                className={`inline-flex items-center gap-1.5 px-2 py-1 rounded border text-[11px] ${
                  c.passed ? "border-long/40 text-long" : "border-hairline text-muted"
                }`}
              >
                {c.passed ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                {c.label}
                <span className="font-mono text-ink">{c.value}</span>
              </span>
            ))}
          </div>

          <div className="overflow-x-auto">
            <div className="md:hidden p-3 space-y-2 font-mono tabular-nums">
              {scorecard.pairs.length === 0 ? (
                <div className="py-4 text-center text-xs text-muted font-sans">
                  {isTr
                    ? "Parite bazlı sonuçlar ilk deneme işlemleri açıldıktan sonra görünür."
                    : "Per-pair results appear after the first trial trades open."}
                </div>
              ) : (
                [...scorecard.pairs, scorecard.totals].map((ps, i) => {
                  const isTotal = i === scorecard.pairs.length;
                  return (
                    <div
                      key={ps.symbol}
                      className={`p-2.5 rounded-xl border space-y-1.5 text-xs ${
                        isTotal ? "bg-elevated/70 border-gold/40 font-semibold" : "bg-canvas border-hairline"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-bold text-ink">
                          {ps.symbol === "TOTAL" && isTr ? "TOPLAM" : ps.symbol}
                          {ps.open_positions > 0 && !isTotal && (
                            <span className="ml-1.5 text-[10px] font-sans text-gold">{isTr ? "açık" : "open"}</span>
                          )}
                        </span>
                        <span className={`font-bold ${pnlClass(ps.net_pnl)}`}>{fmtUsd(ps.net_pnl, true)}</span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5 text-[11px] text-muted">
                        <div>
                          <span className="font-sans text-[10px]">{isTr ? "İşlem/WR:" : "Tr/WR:"}</span>{" "}
                          <span className="text-ink">{ps.trades} · {ps.trades ? `%${ps.win_rate_pct.toFixed(0)}` : "—"}</span>
                        </div>
                        <div>
                          <span className="font-sans text-[10px]">PF:</span>{" "}
                          <span className="text-gold">{ps.trades ? (ps.profit_factor >= 99 ? "∞" : ps.profit_factor.toFixed(2)) : "—"}</span>
                        </div>
                        <div className="text-right">
                          <span className="font-sans text-[10px]">DD:</span>{" "}
                          <span className="text-short">{fmtUsd(ps.max_drawdown_usd)}</span>
                        </div>
                      </div>
                    </div>
                  );
                })
              )}
            </div>

            <table className="hidden md:table w-full text-left border-collapse text-xs">
              <thead className="bg-canvas text-muted border-b border-hairline">
                <tr>
                  <th className="py-2 px-3 font-medium">{isTr ? "Parite" : "Pair"}</th>
                  <th className="py-2 px-2 font-medium text-right">{isTr ? "İşlem" : "Trades"}</th>
                  <th className="py-2 px-2 font-medium text-right">{isTr ? "Başarı %" : "Win rate"}</th>
                  <th className="py-2 px-2 font-medium text-right">{isTr ? "Kâr Çarpanı" : "Profit factor"}</th>
                  <th className="py-2 px-2 font-medium text-right">{isTr ? "Net Kâr" : "Net PnL"}</th>
                  <th className="py-2 px-2 font-medium text-right">{isTr ? "Maks. Düşüş" : "Max DD"}</th>
                  <th className="py-2 px-2 font-medium text-right">{isTr ? "Ort. Süre" : "Avg hold"}</th>
                  <th className="py-2 px-3 font-medium text-right">{isTr ? "Haber Korumalı" : "News-protected"}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline/60 font-mono tabular-nums">
                {scorecard.pairs.length === 0 && (
                  <tr>
                    <td colSpan={8} className="py-5 text-center text-muted font-sans">
                      {isTr
                        ? "Parite bazlı sonuçlar ilk deneme işlemleri açıldıktan sonra görünür."
                        : "Per-pair results appear after the first trial trades open."}
                    </td>
                  </tr>
                )}
                {[...scorecard.pairs, scorecard.totals].map((ps, i) => {
                  const isTotal = i === scorecard.pairs.length;
                  if (isTotal && scorecard.pairs.length === 0) return null;
                  return (
                    <tr key={ps.symbol} className={isTotal ? "bg-elevated/60 font-semibold" : "hover:bg-elevated/40"}>
                      <td className="py-2 px-3 text-ink">
                        {ps.symbol === "TOTAL" && isTr ? "TOPLAM" : ps.symbol}
                        {ps.open_positions > 0 && !isTotal && (
                          <span className="ml-1.5 text-[10px] font-sans text-gold">
                            {isTr ? "açık" : "open"}
                          </span>
                        )}
                      </td>
                      <td className="py-2 px-2 text-right text-ink">{ps.trades}</td>
                      <td className="py-2 px-2 text-right text-ink">{ps.trades ? `%${ps.win_rate_pct.toFixed(1)}` : "—"}</td>
                      <td className="py-2 px-2 text-right text-ink">
                        {ps.trades ? (ps.profit_factor >= 99 ? "∞" : ps.profit_factor.toFixed(2)) : "—"}
                      </td>
                      <td className={`py-2 px-2 text-right ${pnlClass(ps.net_pnl)}`}>{fmtUsd(ps.net_pnl, true)}</td>
                      <td className="py-2 px-2 text-right text-short">{fmtUsd(ps.max_drawdown_usd)}</td>
                      <td className="py-2 px-2 text-right text-ink">{ps.trades ? fmtHold(ps.avg_hold_minutes, locale) : "—"}</td>
                      <td className="py-2 px-3 text-right text-gold">{fmtUsd(ps.news_protected_pnl)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
