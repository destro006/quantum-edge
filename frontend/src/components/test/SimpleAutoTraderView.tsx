"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import { WorkspaceSwitcher } from "@/components/WorkspaceSwitcher";
import { MetaShadowPanel } from "@/components/test/MetaShadowPanel";
import { FablePanel } from "@/components/test/FablePanel";
import { TradingAgentsPanel } from "@/components/test/TradingAgentsPanel";
import { HarmanShadowPanel } from "@/components/test/HarmanShadowPanel";
import { ClaudeReviewPanel } from "@/components/test/ClaudeReviewPanel";
import { AgentDeskPanel } from "@/components/test/AgentDeskPanel";
import { ApexTruthPanel } from "@/components/test/ApexTruthPanel";
import { NovaTruthPanel } from "@/components/test/NovaTruthPanel";
import { EvolutionCenter } from "@/components/test/EvolutionCenter";
import {
  TEST_WORKSPACE_DELTA_EVENT,
  testWorkspaceApi,
  type TestWorkspaceConfig,
  type TestWorkspaceStateResponse,
  type TestWorkspaceTrade,
} from "@/lib/testWorkspaceApi";

/**
 * Simple paper-trading cockpit: one switch for the autonomous AI trader, the numbers that matter,
 * open / closed trades with the reason and the lesson the AI drew from each one.
 * Everything is simulated ($100 virtual balance); no real-broker order is ever sent from here.
 */

const MODES: { id: NonNullable<TestWorkspaceConfig["autonomous_mode_preset"]>; label: string }[] = [
  { id: "SNIPER", label: "Temkinli" },
  { id: "BALANCED", label: "Dengeli" },
  { id: "ACTIVE", label: "Aktif" },
];
type SwitchKey = "nova" | "harman" | "apex" | "st" | "nfi";
const ENGINES: { key: SwitchKey; token: string; label: string }[] = [
  { key: "nova", token: "NOVA", label: "✦ NOVA (1dk–4sa)" },
  { key: "harman", token: "HARMAN", label: "◆ HARMAN" },
  { key: "apex", token: "APEX", label: "◈ Eski APEX" },
  { key: "st", token: "SUPERTREND_4H", label: "Supertrend 4s" },
  { key: "nfi", token: "NFI_V12", label: "NFI v12" },
];
const TEST_TIMEFRAMES: { id: string; label: string }[] = [
  { id: "1m", label: "1dk" },
  { id: "5m", label: "5dk" },
  { id: "10m", label: "10dk" },
  { id: "15m", label: "15dk" },
  { id: "30m", label: "30dk" },
  { id: "1h", label: "1sa" },
  { id: "4h", label: "4sa" },
];

/** Engines in the setting ("HARMAN+APEX", "APEX", "NONE", "BOTH" = Supertrend + NFI). */
function engineSet(cur: string | undefined): Set<string> {
  const raw = (cur ?? "HARMAN").trim().toUpperCase();
  if (raw === "NONE") return new Set();
  if (raw === "BOTH") return new Set(["SUPERTREND_4H", "NFI_V12"]);
  const s = new Set(raw.split("+").filter((t) => ENGINES.some((e) => e.token === t)));
  return s.size ? s : new Set(["HARMAN"]);
}

/** Any combination can run together (including APEX alone or turning all switches completely OFF). */
function toggleEngine(cur: string | undefined, key: SwitchKey): string {
  const s = engineSet(cur);
  const tok = ENGINES.find((e) => e.key === key)!.token;
  if (s.has(tok)) {
    s.delete(tok);
  } else {
    s.add(tok);
  }
  if (s.size === 0) return "NONE";
  return ENGINES.filter((e) => s.has(e.token)).map((e) => e.token).join("+");
}
const SCOPES: { id: TestWorkspaceConfig["autonomous_scope"]; label: string }[] = [
  { id: "ALL_LIVE", label: "Tüm pariteler" },
  { id: "FOCUS_PAIRS", label: "Odak pariteler" },
  { id: "ACTIVE_PAIR", label: "Sadece seçili parite" },
];
const CLOSE_REASON_TR: Record<string, string> = {
  STOP_LOSS: "Zarar kes (SL)",
  TAKE_PROFIT: "Kâr al",
  TAKE_PROFIT_2: "Ana hedef (TP2)",
  TP2: "Ana hedef (TP2)",
  TRAILING_STOP: "İz süren / kâr kilidi stop",
  BREAKEVEN: "Başa baş",
  MANUAL: "Elle kapatıldı",
  MANUAL_CLOSE: "Elle kapatıldı",
  MANUAL_CLOSE_ALL: "Toplu elle kapatıldı",
  TIME_STOP: "Süre doldu",
  VERTICAL_STAGNATION: "Yatay sıkışma çıkışı",
  AI_REVERSAL_EXIT: "Ters yapı erken çıkış",
  MA5_EXIT: "5-SMA dönüş çıkışı",
};

function usd(v: number): string {
  const sign = v > 0 ? "+" : v < 0 ? "−" : "";
  return `${sign}$${Math.abs(v).toFixed(2)}`;
}

/**
 * Result in R after costs: net P/L (partial TP1 exits and fees included) over the dollars risked at entry, so the
 * R and the $ figure of a trade always agree. Old trades without a recorded risk fall back to the price move.
 */
function tradeR(t: TestWorkspaceTrade): number | null {
  const riskUsd = Number(t.initial_risk_usd ?? (t.entry_context as Record<string, unknown> | undefined)?.initial_risk_usd);
  if (Number.isFinite(riskUsd) && riskUsd > 0) {
    const pnl = t.status === "CLOSED" ? Number(t.realized_pnl ?? 0) : Number(t.realized_pnl ?? 0) + Number(t.unrealized_pnl ?? 0);
    return pnl / riskUsd;
  }
  const sl0 = t.initial_stop_loss ?? t.stop_loss;
  const exit = t.exit_price ?? t.current_price;
  const risk = Math.abs(t.entry_price - sl0);
  if (!risk || exit == null) return null;
  const d = t.direction === "BUY" ? 1 : -1;
  return ((exit - t.entry_price) * d) / risk;
}

function tradeReasonTr(t: TestWorkspaceTrade): string {
  const c = (t.entry_context ?? {}) as Record<string, unknown>;
  if (typeof c.reason_tr === "string" && c.reason_tr) return c.reason_tr;
  const bits: string[] = [];
  const regime = String(c.regime ?? "");
  const regimeTr: Record<string, string> = {
    STRONG_TREND: "güçlü trend",
    TREND_EXPANSION: "trend kırılımı",
    MEAN_REVERSION_RANGE: "yatay bant dönüşü",
    HIGH_VOLATILITY: "yüksek volatilite",
  };
  if (regime) bits.push(regimeTr[regime] ?? regime.toLowerCase());
  if (typeof c.confluence_score === "number") bits.push(`skor ${Math.round(c.confluence_score)}`);
  if (typeof c.adx === "number") bits.push(`ADX ${Math.round(c.adx)}`);
  if (typeof c.rr_ratio === "number") bits.push(`R:R 1:${c.rr_ratio.toFixed(1)}`);
  if (typeof c.htf_alignment === "number") bits.push(c.htf_alignment > 0.5 ? "üst zaman dilimi uyumlu" : "üst zaman dilimi zayıf");
  if (c.timeframe) bits.push(String(c.timeframe));
  return bits.length ? bits.join(" · ") : "Motor sinyali";
}

type EngineKey = "NOVA" | "HARMAN" | "APEX" | "SUPERTREND_4H" | "NFI_V12" | "MANUAL";
const ENGINE_LABEL: Record<EngineKey, string> = {
  NOVA: "✦ NOVA",
  HARMAN: "◆ HARMAN",
  APEX: "◈ APEX",
  SUPERTREND_4H: "Supertrend 4s",
  NFI_V12: "NFI v12",
  MANUAL: "Elle açılan",
};

/** Which strategy opened a trade (NOVA / HARMAN / APEX / Supertrend trades carry their engine id in entry_context). */
function tradeEngine(t: TestWorkspaceTrade): EngineKey {
  const c = (t.entry_context ?? {}) as Record<string, unknown>;
  if (c.engine === "NOVA") return "NOVA";
  if (c.engine === "APEX") return "APEX";
  if (c.engine === "HARMAN") return "HARMAN";
  if (c.engine === "SUPERTREND_4H") return "SUPERTREND_4H";
  if (t.strategy_source === "MANUAL") return "MANUAL";
  return "NFI_V12";
}

function tradeEngineMetaTr(t: TestWorkspaceTrade): string {
  const c = (t.entry_context ?? {}) as Record<string, unknown>;
  const eng = ENGINE_LABEL[tradeEngine(t)];
  const ver = typeof c.engine_version === "string" && c.engine_version.trim() ? c.engine_version.trim() : "Sürüm: Bilinmiyor";
  const rec = (c.recorded_profile ?? null) as Record<string, unknown> | null;
  const prof =
    (rec && typeof rec.exit_profile_code === "string" && rec.exit_profile_code) ||
    (typeof c.exit_profile_code === "string" && c.exit_profile_code) ||
    (typeof c.exit_profile === "string" && c.exit_profile) ||
    "Profil: Bilinmiyor";
  const tf =
    (rec && typeof rec.effective_timeframe === "string" && rec.effective_timeframe) ||
    (typeof c.timeframe === "string" && c.timeframe) ||
    "Periyot: Bilinmiyor";
  return `${eng} · ${ver} · ${tf} · ${prof}`;
}

function fmtTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString("tr-TR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
  } catch {
    return iso;
  }
}

function EquityCurve({ trades, start }: { trades: TestWorkspaceTrade[]; start: number }) {
  const pts = useMemo(() => {
    const sorted = [...trades].filter((t) => t.closed_at).sort((a, b) => String(a.closed_at).localeCompare(String(b.closed_at)));
    let eq = start;
    const out = [start];
    for (const t of sorted) {
      eq += Number(t.realized_pnl ?? 0);
      out.push(eq);
    }
    return out;
  }, [trades, start]);
  if (pts.length < 2) {
    return <div className="flex h-28 items-center justify-center text-xs text-muted">Henüz kapanan işlem yok</div>;
  }
  const lo = Math.min(...pts);
  const hi = Math.max(...pts);
  const span = hi - lo || 1;
  const w = 600;
  const h = 110;
  const path = pts
    .map((v, i) => `${i === 0 ? "M" : "L"}${((i / (pts.length - 1)) * w).toFixed(1)},${(h - ((v - lo) / span) * (h - 8) - 4).toFixed(1)}`)
    .join(" ");
  const up = pts[pts.length - 1] >= pts[0];
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="h-28 w-full" preserveAspectRatio="none" aria-label="Sermaye eğrisi">
      <path d={path} fill="none" stroke={up ? "#00C896" : "#F2495C"} strokeWidth={2} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: "pos" | "neg" | "neutral" }) {
  const color = tone === "pos" ? "text-long" : tone === "neg" ? "text-short" : "text-ink";
  return (
    <div className="rounded-xl border border-hairline bg-panel px-3 py-2.5">
      <div className="text-[11px] text-muted">{label}</div>
      <div className={`mt-0.5 font-mono text-lg font-semibold tabular-nums ${color}`}>{value}</div>
    </div>
  );
}

/** Always-visible way out: this page used to have no navigation, so on the phone app it was a dead end. */
function ExitBar() {
  const router = useRouter();
  return (
    <div
      data-testid="auto-trader-exit-bar"
      className="sticky top-0 z-30 flex items-center gap-2 border-b border-hairline bg-canvas/95 px-3 pb-2 pt-[calc(8px+var(--qe-safe-top,0px))] backdrop-blur"
    >
      <button
        type="button"
        data-testid="auto-trader-exit"
        onClick={() => router.push("/ozel")}
        className="inline-flex h-9 shrink-0 items-center gap-1 rounded-lg border border-hairline bg-elevated px-3 text-sm font-semibold text-ink hover:bg-panel"
        aria-label="Test alanından çık"
      >
        ← Çıkış
      </button>
      <div className="min-w-0 flex-1 overflow-x-auto no-scrollbar">
        <WorkspaceSwitcher active="test" />
      </div>
    </div>
  );
}

export function SimpleAutoTraderView({ onOpenAdvanced }: { onOpenAdvanced: () => void }) {
  const [state, setState] = useState<TestWorkspaceStateResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      setState(await testWorkspaceApi.getState());
      setError(null);
    } catch {
      setError("Sunucuya ulaşılamadı; otomatik yeniden denenecek.");
    }
  }, []);

  useEffect(() => {
    void load();
    const id = window.setInterval(() => void load(), 5000);
    const onDelta = () => void load();
    window.addEventListener(TEST_WORKSPACE_DELTA_EVENT, onDelta);
    return () => {
      window.clearInterval(id);
      window.removeEventListener(TEST_WORKSPACE_DELTA_EVENT, onDelta);
    };
  }, [load]);

  const patch = async (p: Partial<TestWorkspaceConfig>) => {
    setBusy(true);
    try {
      const res = await testWorkspaceApi.updateConfig(p);
      setState(res.state);
    } catch {
      setError("Ayar kaydedilemedi.");
    } finally {
      setBusy(false);
    }
  };

  const closed = useMemo(() => state?.closed_trades ?? [], [state]);
  const byEngine = useMemo(() => {
    const out: { key: EngineKey; n: number; wins: number; net: number }[] = [];
    for (const key of ["NOVA", "HARMAN", "APEX", "SUPERTREND_4H", "NFI_V12", "MANUAL"] as EngineKey[]) {
      const ts = closed.filter((t) => tradeEngine(t) === key);
      if (key === "MANUAL" && ts.length === 0) continue;
      const pnls = ts.map((t) => Number(t.realized_pnl ?? 0));
      out.push({ key, n: ts.length, wins: pnls.filter((v) => v > 0).length, net: pnls.reduce((a, b) => a + b, 0) });
    }
    return out;
  }, [closed]);

  // Supertrend trades split by the news direction recorded at entry (measures whether news helps)
  const byNews = useMemo(() => {
    const st = closed.filter((t) => tradeEngine(t) === "SUPERTREND_4H");
    const groups: { key: "WITH" | "AGAINST" | "NEUTRAL"; label: string }[] = [
      { key: "WITH", label: "Haberle aynı yön" },
      { key: "AGAINST", label: "Habere ters" },
      { key: "NEUTRAL", label: "Haber nötr / yok" },
    ];
    return groups.map((g) => {
      const ts = st.filter((t) => {
        const a = String(((t.entry_context ?? {}) as Record<string, unknown>).news_alignment ?? "NEUTRAL");
        return a === g.key;
      });
      const pnls = ts.map((t) => Number(t.realized_pnl ?? 0));
      return { ...g, n: ts.length, wins: pnls.filter((v) => v > 0).length, net: pnls.reduce((a, b) => a + b, 0) };
    });
  }, [closed]);

  const stats = useMemo(() => {
    const pnls = closed.map((t) => Number(t.realized_pnl ?? 0));
    const gw = pnls.filter((v) => v > 0).reduce((a, b) => a + b, 0);
    const gl = -pnls.filter((v) => v < 0).reduce((a, b) => a + b, 0);
    const rs = closed.map(tradeR).filter((v): v is number => v !== null);
    return {
      pf: gl > 0 ? gw / gl : gw > 0 ? Infinity : 0,
      avgR: rs.length ? rs.reduce((a, b) => a + b, 0) / rs.length : 0,
      best: pnls.length ? Math.max(...pnls) : 0,
      worst: pnls.length ? Math.min(...pnls) : 0,
    };
  }, [closed]);

  if (!state) {
    return (
      <div>
        <ExitBar />
        <div className="mx-auto max-w-5xl px-4 py-10 text-center text-sm text-muted">
          {error ?? "Test hesabı yükleniyor…"}
        </div>
      </div>
    );
  }

  const { config: cfg, summary: sm } = state;
  const running = cfg.autonomous_enabled;
  const engine = cfg.autonomous_engine;
  const engSet = engineSet(engine);
  const novaOn = engSet.has("NOVA");
  const harmanOn = engSet.has("HARMAN");
  const apexOn = engSet.has("APEX");
  const stOn = engSet.has("SUPERTREND_4H");
  const nfiOn = engSet.has("NFI_V12");
  const net = sm.equity_usd - sm.starting_balance_usd;
  const tel = state.ai_training_telemetry;
  const daily = state.daily_report;

  return (
    <div>
    <ExitBar />
    <div className="mx-auto max-w-5xl space-y-4 px-4 py-4" data-testid="simple-auto-trader">
      {/* 1. Autonomous switch */}
      <section className="rounded-2xl border border-hairline bg-panel p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="min-w-0 flex-1">
            <h1 className="text-base font-semibold text-ink">Yapay Zekâ Otonom Test İşlemleri</h1>
            <p className="mt-0.5 text-xs text-muted">
              Sanal ${sm.starting_balance_usd.toFixed(0)} bakiye · gerçek borsaya emir gönderilmez · her işlem
              kapandığında yapay zekâ ondan ders çıkarır
            </p>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={() => void patch(running ? { autonomous_enabled: false } : { autonomous_enabled: true })}
            className={`rounded-xl px-5 py-2.5 text-sm font-semibold transition disabled:opacity-50 ${
              running ? "bg-short/15 text-short hover:bg-short/25" : "bg-long text-canvas hover:brightness-110"
            }`}
          >
            {running ? "■ Durdur" : "▶ Başlat"}
          </button>
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
          <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 ${running ? "bg-long/10 text-long" : "bg-elevated text-muted"}`}>
            <span className={`h-1.5 w-1.5 rounded-full ${running ? "animate-pulse bg-long" : "bg-muted"}`} />
            {running ? "Çalışıyor" : "Durduruldu"}
          </span>
          <span className="text-muted">Stratejiler:</span>
          {ENGINES.map((e) => {
            const on = engSet.has(e.token);
            const isApexBtn = e.key === "apex";
            return (
              <button
                key={e.key}
                type="button"
                data-testid={`engine-${e.key}`}
                aria-pressed={on}
                disabled={busy}
                onClick={() =>
                  void patch(
                    // Ticking HARMAN or APEX also starts the autonomous trader
                    (e.key === "nova" || e.key === "harman" || e.key === "apex") && !on
                      ? { autonomous_engine: toggleEngine(engine, e.key), autonomous_enabled: true }
                      : { autonomous_engine: toggleEngine(engine, e.key) },
                  )
                }
                className={`rounded-lg px-2.5 py-1 ${
                  on
                    ? e.key === "nova"
                      ? "bg-emerald-500/20 text-emerald-200 border border-emerald-400/60 font-extrabold"
                      : isApexBtn
                        ? "bg-[#38BDF8]/20 text-[#38BDF8] border border-[#38BDF8]/50 font-semibold"
                      : "bg-gold/20 text-gold"
                    : "bg-elevated text-muted hover:text-ink"
                }`}
              >
                {on ? "✓ " : ""}
                {e.label}
              </button>
            );
          })}
          {nfiOn && (
            <>
              <span className="ml-2 text-muted">Mod:</span>
              {MODES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  disabled={busy}
                  onClick={() => void patch({ autonomous_mode_preset: m.id })}
                  className={`rounded-lg px-2.5 py-1 ${cfg.autonomous_mode_preset === m.id ? "bg-gold/20 text-gold" : "bg-elevated text-muted hover:text-ink"}`}
                >
                  {m.label}
                </button>
              ))}
            </>
          )}
          <span className="ml-2 text-muted">Kapsam:</span>
          {SCOPES.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={busy}
              onClick={() => void patch({ autonomous_scope: s.id })}
              className={`rounded-lg px-2.5 py-1 ${cfg.autonomous_scope === s.id ? "bg-gold/20 text-gold" : "bg-elevated text-muted hover:text-ink"}`}
            >
              {s.label}
            </button>
          ))}
          {(novaOn || nfiOn) && (
            <>
              <span className="ml-2 text-muted">Periyot:</span>
              {TEST_TIMEFRAMES.map((tf) => (
                <button
                  key={tf.id}
                  type="button"
                  data-testid={`test-tf-${tf.id}`}
                  disabled={busy}
                  onClick={() => void patch({ default_timeframe: tf.id })}
                  className={`rounded-lg px-2 py-1 font-mono ${
                    cfg.default_timeframe === tf.id
                      ? "bg-emerald-500/20 text-emerald-200 border border-emerald-400/50 font-bold"
                      : "bg-elevated text-muted hover:text-ink"
                  }`}
                >
                  {tf.label}
                </button>
              ))}
            </>
          )}
        </div>
        {novaOn && (
          <p data-testid="nova-autotrader-note" className="mt-2 text-[11px] leading-relaxed text-emerald-200/90">
            ✦ NOVA (NOVA_UNIFIED_HORIZON_BRAIN_V9): Seçili periyotta ({cfg.default_timeframe || "1h"}) kapanmış gerçek mumlarla bağımsız
            12 uzman konseyini çalıştırır; sinyal kendi dinamik çıkış planıyla (TP1 kısmi kâr + sonraki mum kâr kilidi + ATR
            iz süren stop) açılır ve işlem kapandığında sonuç kimliğiyle tekrarlanmaz biçimde NOVA adaptif ağırlıklarına geri
            beslenir.
          </p>
        )}
        {harmanOn && (
          <p data-testid="harman-note" className="mt-2 text-[11px] leading-relaxed text-muted">
            ◆ HARMAN: 14 motor + Supertrend tek sistem. Kripto paritelerde saatte bir oylar okunur; son 48 saatteki ağırlıklı oy
            1,5 eşiğini geçince ve parite boştaysa işlem açılır. İşlem, tetikleyen motorun kendi planıyla yönetilir
            (kısmi kâr, girişe stop, iz süren stop, süre sınırı). 2024–2026 testinde her yıl %69–71 isabet, PF 1,27–1,44,
            günde ~1,6 işlem (9 kripto parite, paritede tek pozisyon).
          </p>
        )}
        {apexOn && (
          <p data-testid="apex-note" className="mt-2 text-[11px] leading-relaxed text-[#38BDF8]/90">
            ◈ APEX (APEX_TRUTH_V1): Yalnızca kapanmış mumlarda 4 durumlu rejim + 3 dikgen alfa sütunu + komisyon korumalı
            asimetrik çıkış (+1.5R&apos;de %50 kâr al ve sonraki mumda +0.15R kilit, +3.0R ana hedef). Purged Walk-Forward
            (2024–2026, 1.5x stresli maliyet) kapısını geçen paritelerde (SOL/USDT 2s, LINK/USDT 4s) işlem açar.
          </p>
        )}
        {stOn && (
          <p className="mt-2 text-[11px] leading-relaxed text-muted">
            Supertrend 4s: kripto pariteler, 4 saatlik mum kapanışında karar verir. Trend dönüşünde AL/SAT açar; stop 2×ATR, +0.5R&apos;de
            pozisyonun yarısı kâra alınır ve stop girişe çekilir. 2024–2026 testinde kazanma oranı %64–70 — canlıda
            sonuçları burada izleyin. Tüm kripto paritelerde haftada ortalama 6–7 işlem beklenir.
          </p>
        )}
        {error && <div className="mt-2 text-xs text-amber-300">{error}</div>}
      </section>

      {/* Isolated APEX_TRUTH_V1 control, Walk-Forward vs Forward scorecard & live Turkish Veto X-Ray */}
      <NovaTruthPanel onConfigChanged={() => void load()} />
      <ApexTruthPanel onConfigChanged={() => void load()} />

      {/* In-app agent desk: always on, in the background, no API key */}
      <AgentDeskPanel />

      {/* HARMAN's final decision: Claude Fable (or HARMAN alone) */}
      {harmanOn && <FablePanel mode={cfg.fable_mode} busy={busy} onMode={(m) => void patch({ fable_mode: m })} />}
      {harmanOn && <HarmanShadowPanel />}
      {harmanOn && <ClaudeReviewPanel />}
      {harmanOn && <TradingAgentsPanel />}

      {/* Evidence, champion vs challengers, risk gate and kill switch */}
      <EvolutionCenter busy={busy} onPatch={(p) => void patch(p as Partial<TestWorkspaceConfig>)} />

      {/* Per-strategy results: which engine is earning and which is losing */}
      <section data-testid="per-engine-results" className="rounded-2xl border border-hairline bg-panel p-4">
        <h2 className="mb-2 text-sm font-semibold text-ink">Strateji bazında sonuç</h2>
        <div className="grid gap-2 grid-cols-2 sm:grid-cols-4">
          {byEngine.map((e) => (
            <div key={e.key} className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
              <div className="text-xs font-semibold text-ink">{ENGINE_LABEL[e.key]}</div>
              {e.n === 0 ? (
                <div className="mt-1 text-[11px] text-muted">Henüz kapanan işlem yok</div>
              ) : (
                <div className="mt-1 flex items-baseline justify-between gap-2 font-mono text-[12px] tabular-nums">
                  <span className="text-muted">
                    {e.n} işlem · %{Math.round((100 * e.wins) / e.n)} kazanç
                  </span>
                  <span className={e.net > 0 ? "text-long" : e.net < 0 ? "text-short" : "text-ink"}>{usd(e.net)}</span>
                </div>
              )}
            </div>
          ))}
        </div>
        <p className="mt-2 text-[11px] leading-relaxed text-muted">
          Bir stratejiyi değerlendirmek için en az 20–30 kapanmış işlem gerekir; daha az işlemle sonuç şansa çok bağlıdır.
        </p>
      </section>

      {/* News: risk filter + measurement */}
      <section data-testid="news-alignment-results" className="rounded-2xl border border-hairline bg-panel p-4">
        <h2 className="mb-1 text-sm font-semibold text-ink">Haber etkisi (Supertrend 4s)</h2>
        <p className="mb-2 text-[11px] leading-relaxed text-muted">
          Haber kalkanı: yüksek etkili ABD verisinden (FOMC, CPI, NFP…) 60 dk önce ile 30 dk sonrası arasında ve sert son
          dakika haberlerinden sonraki 2 saatte yeni işlem açılmaz. Her işlemde o anki haber yönü kaydedilir; aşağıda
          haberle aynı yöndeki işlemlerin gerçekten daha iyi olup olmadığı ölçülür.
        </p>
        <div className="grid gap-2 sm:grid-cols-3">
          {byNews.map((g) => (
            <div key={g.key} className="rounded-xl border border-hairline bg-elevated/40 px-3 py-2">
              <div className="text-xs font-semibold text-ink">{g.label}</div>
              {g.n === 0 ? (
                <div className="mt-1 text-[11px] text-muted">Henüz kapanan işlem yok</div>
              ) : (
                <div className="mt-1 flex items-baseline justify-between gap-2 font-mono text-[12px] tabular-nums">
                  <span className="text-muted">
                    {g.n} işlem · %{Math.round((100 * g.wins) / g.n)} kazanç
                  </span>
                  <span className={g.net > 0 ? "text-long" : g.net < 0 ? "text-short" : "text-ink"}>{usd(g.net)}</span>
                </div>
              )}
            </div>
          ))}
        </div>
      </section>

      {/* 2. Results */}
      <section className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="Bakiye" value={`$${sm.equity_usd.toFixed(2)}`} />
        <Stat label="Toplam net K/Z" value={usd(net)} tone={net > 0 ? "pos" : net < 0 ? "neg" : "neutral"} />
        <Stat
          label="Bugün net K/Z"
          value={usd(daily?.net_pnl_usd ?? 0)}
          tone={(daily?.net_pnl_usd ?? 0) > 0 ? "pos" : (daily?.net_pnl_usd ?? 0) < 0 ? "neg" : "neutral"}
        />
        <Stat label="Kazanma oranı" value={`%${sm.win_rate_pct.toFixed(0)}`} />
        <Stat label="Kâr faktörü" value={Number.isFinite(stats.pf) ? stats.pf.toFixed(2) : "∞"} tone={stats.pf >= 1 ? "pos" : "neg"} />
        <Stat label="Ortalama R" value={`${stats.avgR >= 0 ? "+" : ""}${stats.avgR.toFixed(2)}R`} tone={stats.avgR >= 0 ? "pos" : "neg"} />
        <Stat label="İşlem (açık / kapanan)" value={`${sm.open_count} / ${sm.closed_count}`} />
        <Stat label="Ödenen komisyon" value={`$${sm.total_fees_usd.toFixed(2)}`} />
      </section>

      <section className="rounded-2xl border border-hairline bg-panel p-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <span className="font-semibold text-ink">Sermaye eğrisi</span>
          <span className="text-muted">
            En iyi {usd(stats.best)} · En kötü {usd(stats.worst)}
          </span>
        </div>
        <EquityCurve trades={closed} start={sm.starting_balance_usd} />
      </section>

      {/* 3. Open positions */}
      <section className="rounded-2xl border border-hairline bg-panel p-4">
        <h2 className="mb-2 text-sm font-semibold text-ink">Açık işlemler ({state.open_trades.length})</h2>
        {state.open_trades.length === 0 ? (
          <p className="text-xs text-muted">
            {running ? "Yapay zekâ uygun kurulum bekliyor." : "Otonom işlem durduruldu."}
          </p>
        ) : (
          <ul className="divide-y divide-hairline">
            {state.open_trades.map((t) => (
              <li key={t.id} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2 text-xs">
                <span className={`rounded px-1.5 py-0.5 font-mono font-bold ${t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"}`}>
                  {t.direction}
                </span>
                <span className="font-semibold text-ink">{t.symbol}</span>
                <span className="rounded border border-hairline bg-elevated/60 px-1.5 py-0.5 font-mono text-[10.5px] text-muted">
                  {tradeEngineMetaTr(t)}
                </span>
                <span className="font-mono text-muted">
                  Giriş {t.entry_price} · SL {t.stop_loss} · TP1 {t.tp1 ?? "Bilinmiyor"} · TP2 {t.tp2}
                </span>
                <span className={`ml-auto font-mono font-semibold ${t.unrealized_pnl >= 0 ? "text-long" : "text-short"}`}>
                  {usd(t.unrealized_pnl)}
                </span>
                <button
                  type="button"
                  onClick={() => void testWorkspaceApi.closePosition(t.id).then(load)}
                  className="rounded-lg bg-elevated px-2 py-1 text-muted hover:text-ink"
                >
                  Kapat
                </button>
                <div className="w-full text-[11px] text-muted">Neden açıldı: {tradeReasonTr(t)}</div>
              </li>
            ))}
          </ul>
        )}
      </section>

      {/* 4. Closed trades with the AI lesson */}
      <section className="rounded-2xl border border-hairline bg-panel p-4">
        <h2 className="mb-2 text-sm font-semibold text-ink">Kapanan işlemler ve yapay zekânın dersleri</h2>
        {closed.length === 0 ? (
          <p className="text-xs text-muted">Henüz kapanan işlem yok.</p>
        ) : (
          <ul className="divide-y divide-hairline">
            {closed.slice(0, 40).map((t) => {
              const r = tradeR(t);
              const pnl = Number(t.realized_pnl ?? 0);
              return (
                <li key={t.id} className="space-y-1 py-2 text-xs">
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                    <span className={`rounded px-1.5 py-0.5 font-mono font-bold ${t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"}`}>
                      {t.direction}
                    </span>
                    <span className="font-semibold text-ink">{t.symbol}</span>
                    <span className="rounded border border-hairline bg-elevated/60 px-1.5 py-0.5 font-mono text-[10.5px] text-muted">
                      {tradeEngineMetaTr(t)}
                    </span>
                    <span className="font-mono text-[11px] text-muted">
                      {t.entry_price} → {t.exit_price ?? t.current_price ?? "Bilinmiyor"}
                    </span>
                    <span className="text-muted">
                      {fmtTime(t.opened_at)} → {fmtTime(t.closed_at)}
                    </span>
                    <span className="text-muted">{CLOSE_REASON_TR[String(t.close_reason)] ?? t.close_reason}</span>
                    <span className={`ml-auto font-mono font-semibold ${pnl >= 0 ? "text-long" : "text-short"}`}>
                      {usd(pnl)}
                      {r !== null ? ` · ${r >= 0 ? "+" : ""}${r.toFixed(2)}R` : ""}
                    </span>
                  </div>
                  <div className="text-[11px] text-muted">Neden açıldı: {tradeReasonTr(t)}</div>
                  {t.ai_lesson_tr && <div className="text-[11px] text-[#38BDF8]">{t.ai_lesson_tr}</div>}
                </li>
              );
            })}
          </ul>
        )}
      </section>

      {/* 5. Learning status */}
      <section className="grid gap-3 sm:grid-cols-2">
        <div className="rounded-2xl border border-hairline bg-panel p-4 text-xs">
          <h2 className="mb-2 text-sm font-semibold text-ink">Yapay zekâ öğrenimi</h2>
          <dl className="grid grid-cols-2 gap-y-1.5">
            <dt className="text-muted">Beyin</dt>
            <dd className="text-right font-mono text-ink">{tel?.brain_generation_label ?? `v${tel?.brain_version ?? "—"}`}</dd>
            <dt className="text-muted">Toplam ders</dt>
            <dd className="text-right font-mono text-ink">{tel?.total_lessons ?? 0}</dd>
            <dt className="text-muted">ML örnek</dt>
            <dd className="text-right font-mono text-ink">{tel?.ml_samples ?? 0}</dd>
            <dt className="text-muted">Aktif kural</dt>
            <dd className="text-right font-mono text-ink">{tel?.active_rules_count ?? 0}</dd>
            <dt className="text-muted">Son eğitim</dt>
            <dd className="text-right font-mono text-ink">{fmtTime(tel?.last_trained_at)}</dd>
          </dl>
          {tel?.last_lesson_tr && <p className="mt-2 text-[11px] text-[#38BDF8]">{tel.last_lesson_tr}</p>}
        </div>
        <div className="rounded-2xl border border-hairline bg-panel p-4 text-xs">
          <h2 className="mb-2 text-sm font-semibold text-ink">Canlı karar akışı</h2>
          {(state.trader_activity_log ?? []).length === 0 ? (
            <p className="text-muted">Yeni karar yok.</p>
          ) : (
            <ul className="max-h-48 space-y-1 overflow-y-auto">
              {(state.trader_activity_log ?? []).slice(0, 30).map((a) => (
                <li key={a.id} className="text-[11px]">
                  <span className="font-mono text-muted">{fmtTime(a.ts)}</span>{" "}
                  <span className="font-semibold text-ink">{a.symbol}</span> <span className="text-ink/80">{a.message_tr}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>

      {/* 6. Shadow engine: what the guards blocked and what the meta model would have taken */}
      <MetaShadowPanel />

      <div className="flex justify-center pb-6">
        <button type="button" onClick={onOpenAdvanced} className="rounded-xl bg-elevated px-4 py-2 text-xs text-muted hover:text-ink">
          Gelişmiş ekranı aç (Arena, simülatör, strateji testi, 80 havuz)
        </button>
      </div>
    </div>
    </div>
  );
}
