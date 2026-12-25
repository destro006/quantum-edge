"use client";

import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart2,
  CheckCircle2,
  FlaskConical,
  Pause,
  Play,
  Radio,
  RotateCcw,
  ShieldCheck,
  Timer,
  X,
  XCircle,
  Zap,
} from "lucide-react";
import type {
  ElitePair,
  SimBookName,
  SimEvent,
  SimPosition,
  SimStateResponse,
  SimVerdict,
  TrialIntensityMode,
} from "@/lib/types";
import { api } from "@/lib/api";
import { parseLocaleNumber } from "@/lib/num";
import { normalizeEngineVersion } from "@/lib/version";
import { usdPerPriceUnitPerLot } from "@/lib/lots";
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

type CurveMode = "SIGNAL_SIM" | "TRIAL" | "MANUAL";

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

function EliteOrCandidateSlot({
  pair,
  position,
  manualOpen,
  busy,
  isTr,
  onQuickTest,
  onInspectChart,
}: {
  pair?: ElitePair;
  position?: SimPosition;
  manualOpen: boolean;
  busy: boolean;
  isTr: boolean;
  onQuickTest: (pair: ElitePair) => void;
  onInspectChart: (symbol: string) => void;
}) {
  if (!pair) {
    return (
      <div className="p-3 rounded-xl border border-dashed border-hairline text-[11px] text-muted flex items-center justify-center min-h-[132px] text-center">
        {isTr ? "Hafta sonu kapalı piyasa — açık pariteler üst sıralarda listeleniyor" : "Market closed slot"}
      </div>
    );
  }
  const isLocked = pair.eligible || pair.slot_type === "LOCKED_ELITE";
  const effDir = (pair.direction === "BUY" || pair.direction === "SELL" ? pair.direction : pair.nearest_direction || "BUY") as
    | "BUY"
    | "SELL";
  const isBuy = effDir === "BUY";
  const readiness = pair.readiness_pct ?? (isLocked ? 100 : 65);
  const checks = pair.gate_checks ?? [];

  return (
    <div
      className={`p-3 rounded-xl bg-canvas border space-y-2 flex flex-col justify-between min-h-[146px] ${
        isLocked ? "border-long/50" : "border-gold/35"
      }`}
    >
      <div className="space-y-1.5">
        <div className="flex items-center justify-between gap-1">
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="font-mono text-[10px] text-muted">#{pair.rank}</span>
            <span className="font-mono text-xs font-bold text-ink truncate">{pair.symbol}</span>
          </div>
          <span
            className={`px-1.5 py-0.5 rounded text-[9px] font-mono font-semibold border shrink-0 ${
              isLocked
                ? "bg-long/15 border-long/40 text-long"
                : "bg-gold/15 border-gold/40 text-gold"
            }`}
          >
            {isLocked ? "🔒 KİLİTLİ ELİT" : `📡 ADAY %${readiness}`}
          </span>
        </div>

        <div className="flex items-center justify-between gap-1 font-mono text-[11px] tabular-nums">
          <span className="text-ink font-semibold">
            {pair.price > 0 ? fmtPx(pair.price, pair.decimals) : "—"}
          </span>
          <span className={`font-bold ${isBuy ? "text-long" : "text-short"}`}>
            {formatDirection(effDir, isTr ? "tr" : "en")} · α{pair.alpha_score}
          </span>
        </div>

        {checks.length > 0 ? (
          <div className="flex flex-wrap gap-1">
            {checks.slice(0, 4).map((g) => (
              <span
                key={g.key}
                className={`px-1.5 py-0.5 rounded text-[9px] font-mono border ${
                  g.passed
                    ? "bg-long/10 border-long/35 text-long"
                    : "bg-elevated border-hairline text-muted"
                }`}
              >
                {g.passed ? "✅" : "⏳"} {g.label_tr}
              </span>
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-3 gap-1 text-[10px] font-mono tabular-nums text-muted">
            <span>{typeof pair.adx === "number" ? `ADX ${pair.adx.toFixed(0)}` : "Trend gücü ✓"}</span>
            <span>{typeof pair.chop === "number" ? `CHOP ${pair.chop.toFixed(0)}` : "Rejim ✓"}</span>
            <span>1:{pair.rr_ratio.toFixed(1)}</span>
          </div>
        )}

        {pair.trigger_note_tr && (
          <p className="text-[10px] text-muted leading-snug line-clamp-2">{pair.trigger_note_tr}</p>
        )}
      </div>

      <div className="pt-1 border-t border-hairline/60 flex items-center justify-between gap-1.5">
        {position ? (
          <span className={`font-mono text-[11px] font-semibold tabular-nums ${pnlClass(position.unrealized_pnl + position.realized_pnl)}`}>
            72S Açık: {fmtUsd(position.unrealized_pnl + position.realized_pnl, true)}
          </span>
        ) : (
          <button
            type="button"
            disabled={busy || manualOpen || pair.market_open === false}
            onClick={() => onQuickTest(pair)}
            className="flex-1 h-7 px-2 rounded bg-gold/15 hover:bg-gold/25 border border-gold/40 text-[10px] font-semibold text-gold disabled:opacity-45 truncate"
          >
            {manualOpen ? "Test Açık ✓" : busy ? "Açılıyor…" : "🧪 $25 Test Aç"}
          </button>
        )}
        <button
          type="button"
          onClick={() => onInspectChart(pair.symbol)}
          title="Grafikte İncele"
          className="h-7 px-2 rounded bg-elevated hover:bg-hairline border border-hairline text-[10px] text-ink inline-flex items-center gap-1 shrink-0"
        >
          <BarChart2 className="w-3 h-3 text-gold" />
          <span>Grafik</span>
        </button>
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
    signalSimReport,
    simReceivedAt,
    simBusy,
    wsConnected,
    locale,
    latestTicks,
    fetchSimState,
    fetchSignalSimReport,
    applySimUpdate,
    showToast,
    startTrial,
    pauseTrial,
    resetTrial,
    setSimCapital,
    quickEnterSim,
    closeSimPosition,
    resetManualSim,
    inspectOpportunity,
  } = useTerminalStore();

  const isTr = locale === "tr";
  const [nowMs, setNowMs] = useState<number>(0);
  const [curveMode, setCurveMode] = useState<CurveMode>("SIGNAL_SIM");
  const [capitalInput, setCapitalInput] = useState<string>("100");
  const [positionFilter, setPositionFilter] = useState<"ALL" | SimBookName>("ALL");
  const [evalNowBusy, setEvalNowBusy] = useState<boolean>(false);
  const [modeBusy, setModeBusy] = useState<boolean>(false);

  const handleSelectIntensityMode = async (nextMode: TrialIntensityMode) => {
    setModeBusy(true);
    try {
      const nextState = await api.post<SimStateResponse>("/api/sim/trial/mode", {
        intensity_mode: nextMode,
      });
      applySimUpdate(nextState);
      showToast("72S otonom yoğunluk modu güncellendi", "ok");
    } catch (err) {
      showToast((err as Error).message, "err");
    } finally {
      setModeBusy(false);
    }
  };

  const handleEvaluateNow = async () => {
    setEvalNowBusy(true);
    try {
      const nextState = await api.post<SimStateResponse>("/api/sim/trial/evaluate-now");
      applySimUpdate(nextState);
      showToast(
        `Canlı tarama tamamlandı — Açık / Giriş: ${nextState.books.TRIAL.open_positions} / ${nextState.trial.total_entries}`,
        "ok"
      );
    } catch (err) {
      showToast((err as Error).message, "err");
    } finally {
      setEvalNowBusy(false);
    }
  };

  useEffect(() => {
    setNowMs(Date.now());
    void fetchSimState();
    void fetchSignalSimReport();
    const poll = setInterval(() => void fetchSimState(), 12000);
    const clock = setInterval(() => setNowMs(Date.now()), 1000);
    return () => {
      clearInterval(poll);
      clearInterval(clock);
    };
  }, [fetchSimState, fetchSignalSimReport]);

  useEffect(() => {
    if (simState?.books?.TRIAL?.starting_equity) {
      setCapitalInput(String(simState.books.TRIAL.starting_equity));
    }
  }, [simState?.books?.TRIAL?.starting_equity]);

  useEffect(() => {
    if (simState?.trial?.status === "RUNNING") {
      setCurveMode("TRIAL");
    }
  }, [simState?.trial?.status]);

  const trial = simState?.trial;
  const elapsed = useMemo(() => {
    if (!trial) return 0;
    if (trial.status !== "RUNNING") return trial.elapsed_sec;
    const extra = nowMs > 0 && simReceivedAt > 0 ? Math.max(0, nowMs - simReceivedAt) / 1000 : 0;
    return Math.min(trial.duration_sec, trial.elapsed_sec + extra);
  }, [trial, nowMs, simReceivedAt]);

  // Sub-second 250ms live tick interpolation on open 72H & Manual Sim positions
  const openPositions: SimPosition[] = useMemo(() => {
    const raw = simState?.open_positions ?? [];
    return raw.map((p) => {
      const tk = latestTicks[p.symbol];
      if (!tk || tk.price <= 0 || tk.market_open === false || tk.status === "MARKET_CLOSED") {
        return p;
      }
      const markPx =
        (p.direction === "BUY" ? tk.bid || tk.price : tk.ask || tk.price) || tk.price;
      const unitVal = usdPerPriceUnitPerLot(p.symbol, markPx);
      const diff = p.direction === "BUY" ? markPx - p.entry_price : p.entry_price - markPx;
      const gross = diff * unitVal * p.remaining_qty;
      const feeRate = p.asset_class === "CRYPTO" ? 0.0008 : 0.00035;
      const remFrac = Math.min(1, p.remaining_qty / Math.max(p.initial_qty, 1e-12));
      const estFee = (p.notional_size || (p.margin_used ?? 20) * Math.max(1, p.leverage ?? 1)) * feeRate * remFrac;
      const netUnreal = Number((gross - estFee).toFixed(2));
      const totalPnl = p.realized_pnl + netUnreal;
      const roe = Number(((totalPnl / Math.max(p.margin_used || 1, 0.05)) * 100).toFixed(2));
      const rMult = Number((totalPnl / Math.max(p.initial_risk_usd || 0.05, 0.05)).toFixed(2));
      return {
        ...p,
        current_price: Number(markPx.toFixed(p.decimals)),
        unrealized_pnl: netUnreal,
        roe_pct: roe,
        r_multiple: rMult,
      };
    });
  }, [latestTicks, simState?.open_positions]);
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
  const rawTrialBook = simState.books.TRIAL;
  const rawManualBook = simState.books.MANUAL;

  // Live 250ms interpolated Deneme Varlığı ($100.xx), Getiri (%) & Maks. Düşüş (%)
  const liveTrialUnreal = openPositions
    .filter((p) => p.book === "TRIAL")
    .reduce((acc, p) => acc + p.unrealized_pnl, 0);
  const liveTrialEquity = Number((rawTrialBook.balance + liveTrialUnreal).toFixed(2));
  const liveTrialReturnPct = Number(
    (((liveTrialEquity - rawTrialBook.starting_equity) / Math.max(rawTrialBook.starting_equity, 1e-9)) * 100).toFixed(2)
  );
  const liveTrialDdPct = Math.max(
    rawTrialBook.max_drawdown_pct,
    liveTrialEquity < rawTrialBook.starting_equity
      ? Number(
          (
            ((rawTrialBook.starting_equity - liveTrialEquity) / Math.max(rawTrialBook.starting_equity, 1e-9)) *
            100
          ).toFixed(2)
        )
      : 0
  );
  const trialBook = {
    ...rawTrialBook,
    unrealized_pnl: Number(liveTrialUnreal.toFixed(2)),
    equity: liveTrialEquity,
    return_pct: liveTrialReturnPct,
    max_drawdown_pct: liveTrialDdPct,
  };

  const liveManualUnreal = openPositions
    .filter((p) => p.book === "MANUAL")
    .reduce((acc, p) => acc + p.unrealized_pnl, 0);
  const liveManualEquity = Number((rawManualBook.balance + liveManualUnreal).toFixed(2));
  const manualBook = {
    ...rawManualBook,
    unrealized_pnl: Number(liveManualUnreal.toFixed(2)),
    equity: liveManualEquity,
    return_pct: Number(
      (((liveManualEquity - rawManualBook.starting_equity) / Math.max(rawManualBook.starting_equity, 1e-9)) * 100).toFixed(2)
    ),
  };

  const activeIntensityMode: TrialIntensityMode = trial.intensity_mode || "ACTIVE_AI_TRAIN";
  const scanTel = simState.scan_telemetry;

  // 3-Mode Equity Curve Resolution
  const sigVe = signalSimReport?.virtual_equity;
  const sigKpis = signalSimReport?.kpis;
  const curveSummary =
    curveMode === "SIGNAL_SIM"
      ? {
          starting_equity: sigVe?.starting_equity ?? 100,
          equity: sigVe?.current_equity ?? 100,
          return_pct: sigKpis?.net_pnl_pct ?? 0,
          unrealized_pnl: sigVe?.unrealized_pnl_usd ?? 0,
        }
      : curveMode === "TRIAL"
        ? trialBook
        : manualBook;

  const curvePoints =
    curveMode === "SIGNAL_SIM"
      ? signalSimReport?.equity_curve ?? []
      : simState.equity_curves[curveMode] ?? [];

  const scorecard = simState.scorecard;
  const verdict = scorecard ? VERDICT_STYLE[scorecard.verdict] : VERDICT_STYLE.NOT_STARTED;
  const noLiveFeeds = (simState.data_mode?.live_symbols.length ?? 0) === 0;
  const stageText = isTr ? STAGE_TEXT_TR : STAGE_TEXT_EN;

  const filteredPositions = openPositions.filter((p) => positionFilter === "ALL" || p.book === positionFilter);

  // Fill Top-10 Grid: Locked Elites first, then Open-Market Near Candidates (zero dead empty slots!)
  const openCandidates = simState.standby_pairs.filter(
    (p) => p.market_open !== false && p.slot_type === "NEAR_CANDIDATE"
  );
  const openWaitingPairs = simState.standby_pairs.filter(
    (p) => p.market_open !== false && p.slot_type !== "NEAR_CANDIDATE"
  );
  const weekendClosedPairs = simState.standby_pairs.filter(
    (p) => p.market_open === false || p.slot_type === "MARKET_CLOSED"
  );
  const top10DisplayPairs: (ElitePair | undefined)[] = [
    ...simState.elite_pairs,
    ...openCandidates,
  ].slice(0, 10);
  const totalUniverseCount = simState.elite_pairs.length + simState.standby_pairs.length;

  const trialStatusLabel = (st: string) => {
    if (!isTr) return st.charAt(0) + st.slice(1).toLowerCase();
    if (st === "RUNNING") return "Çalışıyor";
    if (st === "PAUSED") return "Duraklatıldı";
    if (st === "COMPLETED") return "Tamamlandı";
    return "Beklemede";
  };

  const confirmReset = () => {
    const msg = isTr
      ? `72S deneme ${fmtUsd(trialBook.starting_equity)} başlangıç sermayesine sıfırlansın mı? Deneme defteri, sermaye eğrisi ve karne temizlenir.`
      : `Reset the 72H trial to ${fmtUsd(trialBook.starting_equity)}?`;
    if (window.confirm(msg)) {
      void resetTrial();
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 bg-canvas">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-base sm:text-lg font-semibold text-ink flex items-center gap-2">
              <FlaskConical className="w-5 h-5 text-gold shrink-0" />
              <span>{isTr ? "Simülasyon & 72S Otonom Laboratuvarı" : "Simulation Lab & 72H Autonomous Trial"}</span>
            </h1>
            <span
              className={`px-2 py-0.5 rounded-full border text-[10px] font-mono inline-flex items-center gap-1 ${
                wsConnected
                  ? "bg-long/10 border-long/40 text-long"
                  : "bg-elevated border-hairline text-muted"
              }`}
            >
              <Radio className="w-3 h-3" />
              <span>{wsConnected ? "🟢 Canlı WS Senkron" : "Yeniden Bağlanıyor…"}</span>
            </span>
          </div>
          <p className="text-xs text-muted max-w-2xl">
            {isTr
              ? "Gerçek canlı fiyat akışı üzerinde %100 izole test ve 72 saatlik otonom deneme. Pro ve Kişisel Alan gerçek hesaplarınıza hiçbir sanal işlem karışmaz."
              : "Zero-risk isolated simulation on the live price stream."}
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

      {/* Always-On Approved Signal Simulator & Brain v9 Learning Report */}
      <SignalSimulatorReportPanel />

      {/* Trial control + 3-Mode Live Equity Curve */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-5 p-4 rounded bg-panel border border-hairline space-y-3.5">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink flex items-center gap-1.5">
                <Timer className="w-4 h-4 text-gold" />
                {isTr ? "72 Saatlik Otonom Deneme" : "72-Hour Autonomous Trial"}
              </h2>
              <p className="text-[11px] text-muted">
                {isTr
                  ? "Açık piyasalarda $100.00 sanal sermayeyle 7/24 otonom işlem açar ve her işlemle AI Beynini canlı eğitir."
                  : "Trades 24/7 on open markets with $100.00 simulated capital and trains the AI Brain on every closed trade."}
              </p>
            </div>
            <span
              className={`px-2 py-0.5 rounded border font-mono text-[11px] shrink-0 ${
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

          {/* 3-Mode Dual-Regime Intensity Selector */}
          <div
            data-testid="sim-72h-mode-selector"
            className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-canvas border border-hairline text-[10px]"
          >
            {(
              [
                ["ACTIVE_AI_TRAIN", "⚡ Aktif AI Eğitim", "Trend + Yatay Scalp"],
                ["BALANCED", "⚖️ Dengeli", "Skor ≥62 · 1.55R"],
                ["SNIPER", "🎯 Keskin", "Elit Trend ≥70"],
              ] as [TrialIntensityMode, string, string][]
            ).map(([mId, mTitle, mSub]) => (
              <button
                key={mId}
                type="button"
                disabled={modeBusy}
                onClick={() => void handleSelectIntensityMode(mId)}
                className={`py-1.5 px-1.5 rounded flex flex-col items-center leading-tight border transition-colors ${
                  activeIntensityMode === mId
                    ? "bg-elevated border-gold/60 text-gold font-bold"
                    : "border-transparent text-muted hover:text-ink"
                }`}
              >
                <span className="truncate max-w-full">{mTitle}</span>
                <span className="text-[8.5px] font-mono opacity-80 truncate max-w-full">{mSub}</span>
              </button>
            ))}
          </div>

          <div>
            <div className="flex items-end justify-between gap-2">
              <div>
                <div className="text-[11px] text-muted">{isTr ? "Kalan Süre" : "Time remaining"}</div>
                <div className="font-mono text-3xl sm:text-4xl font-bold tabular-nums text-ink leading-none tracking-tight">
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

          {/* LIVE SCANNER HEARTBEAT BAR (`📡 Canlı Otonom Tarama Durumu`) */}
          <div
            data-testid="sim-72h-live-scan-bar"
            className="p-2.5 rounded-lg bg-canvas border border-long/35 space-y-1 text-[10.5px] font-mono"
          >
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="font-sans font-semibold text-long inline-flex items-center gap-1">
                <span className="w-1.5 h-1.5 rounded-full bg-long animate-pulse motion-reduce:animate-none" />
                <span>📡 Tarama #{scanTel?.scan_seq ?? trial.scan_seq ?? 0} (Canlı)</span>
              </span>
              <span className="text-ink">
                Açık Piyasa:{" "}
                <strong className="text-gold">
                  {scanTel?.open_markets_count ?? simState.data_mode?.live_symbols.length ?? 6}/
                  {scanTel?.total_markets_count ?? 17}
                </strong>
              </span>
              <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/40 text-emerald-300 font-sans font-semibold text-[9.5px]">
                🧬 Eğitilen AI Dersi: +{scanTel?.lessons_from_72h ?? trial.lessons_from_72h ?? 0}
              </span>
            </div>
            {scanTel?.top_symbol && (
              <div className="text-muted font-sans">
                En Güçlü Aday:{" "}
                <strong className="font-mono text-ink">
                  {scanTel.top_symbol} ({scanTel.top_direction} Skor %{scanTel.top_score} · R:R 1:
                  {scanTel.top_rr.toFixed(2)})
                </strong>
              </div>
            )}
            <div className="text-ink/90 font-sans truncate">
              Son Aksiyon: <span className="text-gold">{scanTel?.last_action_tr || trial.last_action_tr || "Açık piyasalar izleniyor"}</span>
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

          {/* Editable Starting Test Capital ($1 min, $100 default) */}
          <div className="p-2.5 rounded-lg bg-canvas border border-hairline flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] text-muted">
              {isTr ? "Test Başlangıç Sermayesi ($1 min):" : "Starting Sim Capital ($1 min):"}
            </span>
            <div className="flex items-center gap-1.5">
              <div className="relative">
                <span className="absolute left-2 top-1/2 -translate-y-1/2 text-xs font-mono text-muted">$</span>
                <input
                  type="text"
                  inputMode="decimal"
                  value={capitalInput}
                  onChange={(e) => setCapitalInput(e.target.value.replace(/[^0-9.,]/g, ""))}
                  className="w-24 h-7 pl-5 pr-2 rounded bg-panel border border-hairline font-mono text-xs text-ink"
                  aria-label="Test başlangıç sermayesi"
                />
              </div>
              <button
                type="button"
                disabled={simBusy === "capital"}
                onClick={() => void setSimCapital(Math.max(1, parseLocaleNumber(capitalInput, 100)), "ALL")}
                className="h-7 px-2.5 rounded bg-gold/15 hover:bg-gold/25 border border-gold/40 text-[11px] font-semibold text-gold disabled:opacity-50"
              >
                {isTr ? "Uygula" : "Set"}
              </button>
            </div>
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
              type="button"
              data-testid="sim-72h-evaluate-now-btn"
              onClick={() => void handleEvaluateNow()}
              disabled={evalNowBusy || simBusy === "trial"}
              className="h-9 px-3 rounded bg-gold/15 hover:bg-gold/25 border border-gold/50 text-gold text-xs font-semibold inline-flex items-center gap-1.5 disabled:opacity-50"
            >
              <Zap className="w-3.5 h-3.5" />
              <span>{evalNowBusy ? "Değerlendiriliyor…" : "⚡ Şimdi En Güçlü Adayı Değerlendir"}</span>
            </button>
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
        </section>

        <section className="xl:col-span-7 p-4 rounded bg-panel border border-hairline space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">
                {isTr ? "Canlı Sermaye Eğrisi (Anlık Mark-to-Market)" : "Live equity curve"}
              </h2>
              <p className="text-[11px] text-muted font-mono tabular-nums">
                {fmtUsd(curveSummary.equity)} ·{" "}
                <span className={pnlClass(curveSummary.return_pct)}>
                  {curveSummary.return_pct >= 0 ? "+" : ""}%{curveSummary.return_pct.toFixed(2)}
                </span>{" "}
                · {isTr ? "açık K/Z" : "unrealized"} {fmtUsd(curveSummary.unrealized_pnl, true)}
              </p>
            </div>
            <div className="flex bg-canvas rounded border border-hairline p-0.5" role="tablist">
              {(
                [
                  ["SIGNAL_SIM", isTr ? "Oto-Sinyal ($100)" : "Auto-Signal ($100)"],
                  ["TRIAL", isTr ? "72S Deneme" : "72H Trial"],
                  ["MANUAL", isTr ? "Manuel Test" : "Manual Test"],
                ] as [CurveMode, string][]
              ).map(([mKey, mLabel]) => (
                <button
                  key={mKey}
                  role="tab"
                  aria-selected={curveMode === mKey}
                  onClick={() => setCurveMode(mKey)}
                  className={`px-2.5 py-1 rounded text-[11px] whitespace-nowrap ${
                    curveMode === mKey ? "bg-elevated text-gold font-semibold" : "text-muted hover:text-ink"
                  }`}
                >
                  {mLabel}
                </button>
              ))}
            </div>
          </div>
          <EquityCurveChart
            points={curvePoints}
            baseline={curveSummary.starting_equity}
            emptyText={isTr ? "Canlı sermaye eğrisi hazırlanıyor…" : "Initializing live equity curve…"}
          />
        </section>
      </div>

      {/* Top 10 Elite + Active Near Candidates (Full 17-Pair Accounting) + News Meter */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-8 p-4 rounded bg-panel border border-hairline space-y-3">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink flex items-center gap-1.5 flex-wrap">
                <ShieldCheck className="w-4 h-4 text-long shrink-0" />
                <span>
                  {isTr
                    ? `İlk 10 Elit Parite & Yakın Adaylar (${simState.elite_pairs.length} Kilitli Elit · ${openCandidates.length} Yakın Aday)`
                    : `Top 10 Elite & Near Candidates (${simState.elite_pairs.length}/10 Locked)`}
                </span>
              </h2>
              <p className="text-[11px] text-muted">
                {isTr
                  ? "Kurumsal Kapılar: Açık Piyasa (CANLI) · Trend Uyumu · ADX ≥ 18 (veya Sıkışma) · CHOP ≤ 52 · R:R ≥ 1:1.60 · Spread · Haber > −0.25"
                  : "Institutional Gates: Live Market · Trend · ADX ≥ 18 · CHOP ≤ 52 · R:R ≥ 1:1.60 · Spread · News > −0.25"}
              </p>
            </div>
            <span className="px-2 py-0.5 rounded bg-canvas border border-hairline text-[10px] font-mono text-gold">
              {totalUniverseCount}/17 Evren Aktif
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2">
            {top10DisplayPairs.map((pair, i) => (
              <EliteOrCandidateSlot
                key={pair?.symbol ?? `slot-${i}`}
                pair={pair}
                position={pair ? trialPosBySymbol.get(pair.symbol) : undefined}
                manualOpen={pair ? manualOpenSymbols.has(pair.symbol) : false}
                busy={pair ? simBusy === pair.symbol : false}
                isTr={isTr}
                onQuickTest={(p) =>
                  void quickEnterSim(
                    p.symbol,
                    undefined,
                    25,
                    null,
                    p.direction === "BUY" || p.direction === "SELL"
                      ? p.direction
                      : (p.nearest_direction as "BUY" | "SELL") || "BUY"
                  )
                }
                onInspectChart={(sym) => void inspectOpportunity(sym, "15m")}
              />
            ))}
          </div>

          {/* Collapsible Open-Market Waiting vs Weekend Market Closed */}
          <div className="space-y-1.5 pt-1">
            {openWaitingPairs.length > 0 && (
              <details className="rounded-lg bg-canvas border border-hairline px-3 py-2">
                <summary className="cursor-pointer text-[11px] font-medium text-ink select-none">
                  ⏳ Açık Piyasa — Eşik Bekleyenler ({openWaitingPairs.length})
                </summary>
                <ul className="mt-2 grid grid-cols-1 md:grid-cols-2 gap-x-4 gap-y-1">
                  {openWaitingPairs.map((p) => (
                    <li key={p.symbol} className="text-[11px] flex items-center justify-between gap-2">
                      <span className="font-mono font-semibold text-ink shrink-0">{p.symbol}</span>
                      <span className="text-muted truncate">{(p.reasons_tr ?? p.reasons).join(" · ")}</span>
                    </li>
                  ))}
                </ul>
              </details>
            )}

            {weekendClosedPairs.length > 0 && (
              <details className="rounded-lg bg-canvas border border-hairline px-3 py-2">
                <summary className="cursor-pointer text-[11px] font-medium text-muted hover:text-ink select-none">
                  🌙 Hafta Sonu Piyasa Kapalı Pariteler ({weekendClosedPairs.length})
                </summary>
                <ul className="mt-2 grid grid-cols-1 md:grid-cols-2 gap-x-4 gap-y-1">
                  {weekendClosedPairs.map((p) => (
                    <li key={p.symbol} className="text-[11px] flex items-center justify-between gap-2">
                      <span className="font-mono text-ink shrink-0">{p.symbol}</span>
                      <span className="text-muted truncate">{p.trigger_note_tr || (p.reasons_tr ?? p.reasons).join(" · ")}</span>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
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
                  ? "Fırsat Tarayıcısı v2 ile eşzamanlı · 1-Tıkla Manuel Test Cüzdanında Aç."
                  : "Synced with Alpha Scanner v2."}
              </p>
            </div>
            <span className="font-mono text-[11px] text-gold shrink-0">
              {simState.opportunities.length} {isTr ? "canlı kurulum" : "setups"}
            </span>
          </div>
          <OpportunityQuickTrade
            opportunities={simState.opportunities}
            openSymbols={manualOpenSymbols}
            busySymbol={simBusy}
            onQuickEnter={(s, lev, usd, lot, dir) => void quickEnterSim(s, lev, usd, lot, dir)}
          />
        </section>

        <section className="xl:col-span-7 rounded bg-panel border border-hairline overflow-hidden flex flex-col">
          <div className="px-4 py-2.5 border-b border-hairline flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">
                {isTr ? "Açık Simülasyon Pozisyonları" : "Open Simulated Positions"}
              </h2>
              <p className="text-[11px] text-muted font-mono tabular-nums">
                {isTr ? "Manuel Test Cüzdanı" : "Manual wallet"} {fmtUsd(manualBook.equity)} (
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
                    ? `Manuel simülasyon cüzdanı ${fmtUsd(manualBook.starting_equity)} seviyesine sıfırlansın mı? Açık manuel pozisyonlar kapanır.`
                    : `Reset the manual simulation wallet to ${fmtUsd(manualBook.starting_equity)}?`;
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
                  ? "Açık simülasyon pozisyonu yok. Sol listeden '⚡ $25 Simülasyonda Aç' ile tek tıkla test işlemi açabilir veya 72S denemeyi başlatabilirsiniz."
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
                              <span
                                className={`px-1.5 py-0.5 rounded font-semibold ${
                                  p.book === "TRIAL"
                                    ? "bg-gold/15 border border-gold/45 text-gold"
                                    : "bg-elevated text-muted"
                                }`}
                              >
                                {p.book === "TRIAL" ? "⏱️ 72S Otonom" : isTr ? "👤 Manuel" : "Manual"}
                              </span>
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
                            <div className="text-[10px] text-muted font-sans flex flex-wrap items-center gap-1 mt-0.5">
                              <span
                                className={`px-1.5 py-0.2 rounded font-semibold ${
                                  p.book === "TRIAL"
                                    ? "bg-gold/15 border border-gold/45 text-gold"
                                    : "bg-elevated text-muted"
                                }`}
                              >
                                {p.book === "TRIAL" ? "⏱️ 72S Otonom" : isTr ? "👤 Manuel" : "Manual"}
                              </span>
                              <span>· {fmtHold(hold, locale)} · risk %{p.risk_pct}</span>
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
                                {isTr ? "Teminat" : "Margin"} ${p.margin_used.toFixed(2)}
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

      {/* Closed 72H & Sim Trades with Closed-Loop Brain v9 Lesson Badges */}
      {(simState.recent_closed?.length ?? 0) > 0 && (
        <section
          data-testid="sim-recent-closed-lessons"
          className="rounded bg-panel border border-hairline overflow-hidden"
        >
          <div className="px-4 py-2.5 border-b border-hairline flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">
                🧬 Kapanan 72S &amp; Simülasyon İşlemleri (Canlı AI Öz-Eğitim Kayıtları)
              </h2>
              <p className="text-[11px] text-muted">
                Kapanan her 72S otonom ve manuel test işlemi 20 Qlib faktörlü Triple-Barrier giriş vektörüyle doğrudan Kurumsal Beyin {normalizeEngineVersion(simState.version)}&apos;a işlenir.
              </p>
            </div>
            <span className="px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/45 text-[10.5px] font-mono text-emerald-300">
              {simState.recent_closed.length} Kapanan İşlem
            </span>
          </div>
          <div className="divide-y divide-hairline/50 max-h-72 overflow-y-auto p-3 space-y-2">
            {simState.recent_closed.slice(0, 15).map((cp) => (
              <div
                key={cp.id}
                className="p-2.5 rounded-lg bg-canvas border border-hairline/80 space-y-1 text-xs font-mono tabular-nums"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-bold text-ink">{cp.symbol}</span>
                    <span
                      className={`px-1.5 py-0.2 rounded text-[10px] font-sans font-semibold border ${
                        cp.book === "TRIAL"
                          ? "bg-gold/15 border-gold/45 text-gold"
                          : "bg-elevated border-hairline text-muted"
                      }`}
                    >
                      {cp.book === "TRIAL" ? "⏱️ 72S Otonom" : "👤 Manuel"}
                    </span>
                    <span className={cp.direction === "BUY" ? "text-long font-bold" : "text-short font-bold"}>
                      {cp.direction}
                    </span>
                    <span className="text-muted">
                      {fmtPx(cp.entry_price, cp.decimals)} → {fmtPx(cp.exit_price ?? cp.current_price, cp.decimals)}
                    </span>
                    <span className="px-1.5 py-0.2 rounded bg-emerald-500/15 border border-emerald-400/45 text-[9.5px] font-sans font-semibold text-emerald-300">
                      🧬 Beyne İşlendi
                    </span>
                  </div>
                  <span className={`font-bold ${pnlClass(cp.realized_pnl)}`}>
                    {fmtUsd(cp.realized_pnl, true)} ({cp.r_multiple >= 0 ? "+" : ""}
                    {cp.r_multiple.toFixed(2)}R)
                  </span>
                </div>
                {cp.ai_lesson_tr && (
                  <div className="font-sans text-[10.5px] text-emerald-200/95">{cp.ai_lesson_tr}</div>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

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
                          {(ps.symbol === "TOTAL" || ps.symbol === "ALL PAIRS") && isTr ? "TOPLAM" : ps.symbol}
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
                        {(ps.symbol === "TOTAL" || ps.symbol === "ALL PAIRS") && isTr ? "TOPLAM" : ps.symbol}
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
