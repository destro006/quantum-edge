"use client";

import { useIsAdmin } from "@/components/auth/AuthProvider";
import { useEffect, useRef, useState } from "react";
import type { ChartHistoryRangeKey, EliminatedSignalsResponse, SupertrendSignalsResponse } from "@/lib/chartDeepApi";
import { novaApi, type NovaSignalsResponse } from "@/lib/novaApi";
import { NovaDailyBrainReportButton } from "@/components/NovaDailyBrainReportModal";
import { NovaSelfHealingCard } from "@/components/NovaSelfHealingCard";
import { resolveClientEffectiveNovaTf } from "@/lib/useNovaSignals";
import type { SignalEngineLayer } from "@/lib/useSignalEngineLayer";

function pct(v: number | null | undefined): string {
  return v === null || v === undefined || !Number.isFinite(v) ? "—" : `%${Math.round(v)}`;
}

function fmtShortTsTr(ts: number | null | undefined): string {
  if (!ts || ts <= 0) return "";
  try {
    return new Date(ts * 1000).toLocaleString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

export interface NovaAndLegacyControlsProps {
  size?: "sm" | "xs";
  timeframe: string;
  rangeKey: ChartHistoryRangeKey;
  onSelectRange?: (r: ChartHistoryRangeKey) => void;
  /** CONTROL 1: Dedicated NOVA V9 independent multi-timeframe (1dk-4sa) signal control */
  novaOn: boolean;
  onToggleNova: () => void;
  novaPack: NovaSignalsResponse | null;
  /** CONTROL 2: Unified single control for all legacy/other signal layers */
  legacyMasterOn: boolean;
  onToggleLegacyMaster: () => void;
  showNfi: boolean;
  onToggleNfi: () => void;
  showSupertrend: boolean;
  onToggleSupertrend: () => void;
  stPack: SupertrendSignalsResponse | null;
  showEliminated: boolean;
  onToggleEliminated: () => void;
  elimPack: EliminatedSignalsResponse | null;
  engineLayer: SignalEngineLayer;
}

const TF_TR_SHORT: Record<string, string> = {
  "1m": "1dk",
  "3m": "5dk*",
  "5m": "5dk",
  "10m": "10dk",
  "15m": "15dk",
  "30m": "30dk",
  "1h": "1sa",
  "2h": "4sa*",
  "4h": "4sa",
  "1d": "4sa*",
};

/** Member view of the self-healing engine: status only, no internals (the server redacts them). */
function MemberAdaptiveBadge({ info }: { info: Record<string, unknown> }) {
  const status = typeof info.status_tr === "string" ? info.status_tr : "Yapay Zekâ Adaptif Koruma Aktif";
  const regime = typeof info.regime_tr === "string" ? info.regime_tr : null;
  const mode = typeof info.entry_mode_tr === "string" ? info.entry_mode_tr : null;
  return (
    <div
      data-testid="nova-member-adaptive-badge"
      className="mb-2 rounded-lg border border-emerald-400/35 bg-emerald-500/10 px-2.5 py-1.5 text-[10.5px] text-emerald-200 flex flex-wrap items-center gap-x-2 gap-y-0.5"
    >
      <span className="font-semibold">🛡️ AI Adaptif Motor: Aktif</span>
      <span>· {status}</span>
      {regime && <span>· Piyasa rejimi: {regime}</span>}
      {mode && <span>· Giriş planı: {mode}</span>}
    </div>
  );
}

export function NovaAndLegacyControls({
  size = "sm",
  timeframe,
  rangeKey,
  onSelectRange,
  novaOn,
  onToggleNova,
  novaPack,
  legacyMasterOn,
  onToggleLegacyMaster,
  showNfi,
  onToggleNfi,
  showSupertrend,
  onToggleSupertrend,
  stPack,
  showEliminated,
  onToggleEliminated,
  elimPack,
  engineLayer,
}: NovaAndLegacyControlsProps) {
  const isAdmin = useIsAdmin();
  const [novaOpen, setNovaOpen] = useState(false);
  const [legacyOpen, setLegacyOpen] = useState(false);
  const [aplusBusy, setAplusBusy] = useState(false);
  const [aiBusy, setAiBusy] = useState(false);
  const [novaPos, setNovaPos] = useState<{ top: number; left: number } | null>(null);
  const [legacyPos, setLegacyPos] = useState<{ top: number; left: number } | null>(null);

  const novaBtnRef = useRef<HTMLDivElement | null>(null);
  const novaPanelRef = useRef<HTMLDivElement | null>(null);
  const legacyBtnRef = useRef<HTMLDivElement | null>(null);
  const legacyPanelRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!novaOpen) return;
    const place = () => {
      const r = novaBtnRef.current?.getBoundingClientRect();
      if (!r) return;
      const w = Math.min(400, window.innerWidth - 16);
      setNovaPos({ top: r.bottom + 6, left: Math.max(8, Math.min(r.left, window.innerWidth - w - 8)) });
    };
    place();
    const onDown = (ev: MouseEvent) => {
      const t = ev.target as Node;
      if (!novaPanelRef.current?.contains(t) && !novaBtnRef.current?.contains(t)) setNovaOpen(false);
    };
    const onKey = (ev: KeyboardEvent) => ev.key === "Escape" && setNovaOpen(false);
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [novaOpen]);

  useEffect(() => {
    if (!legacyOpen) return;
    const place = () => {
      const r = legacyBtnRef.current?.getBoundingClientRect();
      if (!r) return;
      const w = Math.min(370, window.innerWidth - 16);
      setLegacyPos({ top: r.bottom + 6, left: Math.max(8, Math.min(r.left, window.innerWidth - w - 8)) });
    };
    place();
    const onDown = (ev: MouseEvent) => {
      const t = ev.target as Node;
      if (!legacyPanelRef.current?.contains(t) && !legacyBtnRef.current?.contains(t)) setLegacyOpen(false);
    };
    const onKey = (ev: KeyboardEvent) => ev.key === "Escape" && setLegacyOpen(false);
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [legacyOpen]);

  // Strict timeframe match guard: never display stale 15dk stats when user clicks 10dk, 5dk, or 1dk!
  const expectedEffTf = resolveClientEffectiveNovaTf(timeframe);
  const matchedPack =
    novaPack &&
    (novaPack.requested_timeframe === timeframe || novaPack.effective_timeframe === expectedEffTf)
      ? novaPack
      : null;

  const handleToggleAplusOnly = async () => {
    if (aplusBusy) return;
    setAplusBusy(true);
    try {
      await novaApi.updateConfig({ aplus_only: !Boolean(matchedPack?.aplus_only) });
    } catch {
      /* ignore transient network error */
    } finally {
      setAplusBusy(false);
    }
  };

  const handleRunAiDiagnose = async () => {
    if (aiBusy || !matchedPack?.symbol) return;
    setAiBusy(true);
    try {
      await novaApi.diagnoseFailures(matchedPack.symbol, timeframe, rangeKey);
    } catch {
      /* ignore transient network error */
    } finally {
      setAiBusy(false);
    }
  };

  const h = size === "xs" ? "h-6 text-[10.5px]" : "py-0.5 text-[10px] sm:text-[11px]";
  const tfChip = TF_TR_SHORT[timeframe] ?? matchedPack?.timeframe_label_tr ?? timeframe;
  const minDisplaySample =
    matchedPack?.min_display_sample ??
    ((matchedPack?.effective_timeframe ?? timeframe).trim().toLowerCase() === "4h" ? 6 : 8);
  const badgeSampleCount = Number(matchedPack?.resolved_count ?? 0);
  const isShieldedCell = Boolean(matchedPack?.shield_active || matchedPack?.precision_shield?.active);
  const rawWrVal: number | undefined =
    matchedPack?.accuracy_pct !== undefined &&
    matchedPack.accuracy_pct !== null &&
    Number.isFinite(Number(matchedPack.accuracy_pct))
      ? Number(matchedPack.accuracy_pct)
      : undefined;
  const isBelowMinDisplaySample = badgeSampleCount < minDisplaySample || rawWrVal === undefined;
  const wrVal: number | undefined = isBelowMinDisplaySample ? undefined : rawWrVal;
  const pfVal: number | undefined =
    wrVal !== undefined && matchedPack?.profit_factor !== undefined && matchedPack.profit_factor !== null
      ? Number(matchedPack.profit_factor)
      : undefined;
  const sigCountInRange = matchedPack?.signals?.length ?? 0;
  const resolvedCount = badgeSampleCount;
  const oosMeasuring = Boolean(matchedPack) && isBelowMinDisplaySample;
  const calibratingBadgeTr = isShieldedCell
    ? "🛡️ Eğitiliyor"
    : `⏳ Kalibre (${badgeSampleCount}/${minDisplaySample})`;
  const aplusOnly = Boolean(matchedPack?.aplus_only);
  const aiCortex = matchedPack?.ai_cortex;

  const visibleEngines = engineLayer.engines.filter(
    (e) => !engineLayer.packs[e.id] || engineLayer.packs[e.id].supported,
  );
  const legacySubCount =
    (showNfi ? 1 : 0) +
    (engineLayer.blendOn ? 1 : 0) +
    (engineLayer.apexOn ? 1 : 0) +
    (showSupertrend && stPack?.supported !== false ? 1 : 0) +
    (showEliminated ? 1 : 0) +
    visibleEngines.filter((e) => engineLayer.isOn(e.id)).length;

  const stUnsupported = stPack !== null && !stPack.supported;

  return (
    <>
      {/* =====================================================================
          CONTROL 1: DEDICATED NOVA V9 (1dk - 4sa BAĞIMSIZ MOTOR) SIGNAL SYSTEM
         ===================================================================== */}
      <div ref={novaBtnRef} className="inline-flex items-center shrink-0">
        <button
          type="button"
          data-testid="nova-master-toggle-btn"
          aria-pressed={novaOn}
          onClick={onToggleNova}
          title={
            matchedPack?.status_tr ??
            "✦ NOVA V9: 1dk–4sa için 4 ayrı ufuk motoru (çapalı likidite skalp, seans yer değiştirme, yapısal kırılım salınımı, makro rejim pozisyonu); her parite × periyot kendi konseyiyle çalışır, üst periyot makro itki kapısı ters trend işlemlerini engeller, kayan OOS karantinası ve ADWIN kayma dedektörü bozulan uzmanı devreden çıkarır."
          }
          className={`${h} px-2.5 rounded-l-lg border font-extrabold whitespace-nowrap inline-flex items-center gap-1 transition-colors ${
            novaOn
              ? "border-emerald-400/75 bg-emerald-500/15 text-emerald-200 shadow-[0_0_12px_rgba(16,185,129,0.18)]"
              : "border-hairline bg-canvas text-muted hover:text-ink"
          }`}
        >
          <span>
            ✦ NOVA{aplusOnly ? " A+" : ""} · {tfChip}: {novaOn ? "AÇIK" : "KAPALI"}
          </span>
          {novaOn && wrVal !== undefined && (
            <span data-testid="nova-accuracy-pill-metrics" className="text-emerald-300/95 font-mono">
              · {pct(wrVal)}
              {pfVal !== undefined && Number.isFinite(pfVal) && pfVal > 0 ? ` (PF ${Number(pfVal).toFixed(2)})` : ""}
              {badgeSampleCount > 0 ? ` [${badgeSampleCount}]` : ""}
            </span>
          )}
          {novaOn && oosMeasuring && (
            <span
              data-testid="nova-accuracy-pill-measuring"
              className={`font-mono ${isShieldedCell ? "text-sky-200/90" : "text-muted"}`}
            >
              · {calibratingBadgeTr}
            </span>
          )}
        </button>
        <button
          type="button"
          data-testid="nova-details-popover-btn"
          aria-expanded={novaOpen}
          onClick={() => {
            setLegacyOpen(false);
            setNovaOpen((v) => !v);
          }}
          title="NOVA V9 yapay zeka kayıp analizini, bağımsız uzman konseyini ve canlı röntgeni göster"
          className={`${h} px-1.5 rounded-r-lg border-y border-r font-bold transition-colors ${
            novaOn
              ? "border-emerald-400/75 bg-emerald-500/10 text-emerald-200 hover:bg-emerald-500/25"
              : "border-hairline bg-canvas text-muted hover:text-ink"
          }`}
        >
          {novaOpen ? "▴" : "▾"}
        </button>
      </div>

      {/* V13 Daily AI Brain Self-Training Report Modal Trigger */}
      <NovaDailyBrainReportButton size={size} />

      {/* Compact inline helper if NOVA is ON and 0 signals fell inside a narrow 1G zoom */}
      {novaOn && matchedPack?.enabled && sigCountInRange === 0 && matchedPack.total_signals_available > 0 && (
        <span
          data-testid="nova-range-hint"
          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/35 bg-emerald-950/30 px-2 py-0.5 text-[10px] text-emerald-100 shrink-0"
        >
          <span>
            {rangeKey} aralığında 0 sinyal
            {matchedPack.last_signal
              ? ` · Son: ${fmtShortTsTr(matchedPack.last_signal.bar_ts)} ${matchedPack.last_signal.direction === "BUY" ? "AL" : "SAT"} (${matchedPack.last_signal.quality_grade ?? "A"})`
              : ""}
          </span>
          {onSelectRange && rangeKey === "1G" && (
            <button
              type="button"
              onClick={() => onSelectRange("1H")}
              className="rounded bg-emerald-500/25 px-1.5 py-0.2 font-bold text-emerald-200 hover:bg-emerald-500/40"
            >
              1H göster
            </button>
          )}
          {onSelectRange && rangeKey === "1H" && (
            <button
              type="button"
              onClick={() => onSelectRange("1A")}
              className="rounded bg-emerald-500/25 px-1.5 py-0.2 font-bold text-emerald-200 hover:bg-emerald-500/40"
            >
              1A göster ({matchedPack.total_signals_available})
            </button>
          )}
        </span>
      )}

      {/* =====================================================================
          CONTROL 2: UNIFIED SINGLE CONTROL FOR ALL OTHER / LEGACY SIGNALS
         ===================================================================== */}
      <div ref={legacyBtnRef} className="inline-flex items-center shrink-0">
        <button
          type="button"
          data-testid="legacy-signals-master-toggle-btn"
          aria-pressed={legacyMasterOn}
          onClick={onToggleLegacyMaster}
          title="Sistemin diğer tüm sinyal katmanlarını (NFI, HARMAN, Supertrend, Eski APEX, Tekil Motorlar ve Elenenler) tek tıkla topluca açar veya kapatır."
          className={`${h} px-2.5 rounded-l-lg border font-bold whitespace-nowrap inline-flex items-center gap-1 transition-colors ${
            legacyMasterOn
              ? "border-amber-400/65 bg-amber-500/15 text-amber-200"
              : "border-hairline bg-canvas text-muted hover:text-ink"
          }`}
        >
          <span>Diğer Sinyaller: {legacyMasterOn ? `AÇIK (${legacySubCount})` : "KAPALI"}</span>
        </button>
        <button
          type="button"
          data-testid="legacy-signals-dropdown-btn"
          aria-expanded={legacyOpen}
          onClick={() => {
            setNovaOpen(false);
            setLegacyOpen((v) => !v);
          }}
          title="Diğer (eski) sinyal motorlarını ayrı ayrı seçmek için menüyü aç"
          className={`${h} px-1.5 rounded-r-lg border-y border-r font-bold transition-colors ${
            legacyMasterOn
              ? "border-amber-400/65 bg-amber-500/10 text-amber-200 hover:bg-amber-500/25"
              : "border-hairline bg-canvas text-muted hover:text-ink"
          }`}
        >
          {legacyOpen ? "▴" : "▾"}
        </button>
      </div>

      {/* NOVA V9 Popover Card */}
      {novaOpen && novaPos && (
        <div
          ref={novaPanelRef}
          data-testid="nova-details-popover"
          role="dialog"
          aria-label="NOVA V5 Bağımsız Çoklu Periyot Yapay Zeka Sinyal Konseyi"
          className="fixed z-[250] rounded-xl border border-emerald-400/45 bg-panel p-3.5 shadow-2xl text-xs max-h-[84vh] overflow-y-auto"
          style={{ top: novaPos.top, left: novaPos.left, width: Math.min(400, window.innerWidth - 16) }}
        >
          <div className="flex items-center justify-between gap-2 mb-2">
            <div>
              <div className="font-extrabold text-emerald-300 text-[12px]">
                ✦ {matchedPack?.council_title_tr ?? `NOVA V5 · ${tfChip} Bağımsız AI Konseyi`}
              </div>
              <div className="text-[10.5px] text-muted">
                10dk kapılamasız bağımsız motor · Çift Yönlü Uzman Konseyi · MAE/MFE AI Beyin
              </div>
            </div>
            <button
              type="button"
              onClick={onToggleNova}
              className={`rounded-lg px-2.5 py-1 text-[11px] font-bold border shrink-0 ${
                novaOn
                  ? "border-emerald-400/60 bg-emerald-500/20 text-emerald-200"
                  : "border-hairline bg-elevated text-muted"
              }`}
            >
              {novaOn ? "Açık" : "Kapalı"}
            </button>
          </div>

          <div className="mb-2 flex items-center justify-between gap-1.5 rounded-lg border border-hairline bg-elevated/45 px-2.5 py-1.5">
            <span className="text-[10.5px] text-ink/90 font-semibold">7/24 Öz-Eğitim Günlüğü:</span>
            <NovaDailyBrainReportButton size="xs" />
          </div>

          <div className="mb-2 flex items-center justify-between gap-1.5 rounded-lg border border-hairline bg-elevated/45 px-2.5 py-1.5">
            <span className="text-[10.5px] text-ink/90 font-semibold">Kalite Seviyesi Filtresi:</span>
            <button
              type="button"
              data-testid="nova-aplus-filter-btn"
              disabled={aplusBusy}
              onClick={() => void handleToggleAplusOnly()}
              className={`rounded-md border px-2 py-0.5 text-[10.5px] font-bold transition-colors ${
                aplusOnly
                  ? "border-amber-400/70 bg-amber-500/20 text-amber-200"
                  : "border-emerald-400/40 bg-emerald-500/10 text-emerald-200 hover:bg-emerald-500/20"
              }`}
            >
              {aplusOnly ? "★ Yalnız A+ Konfluans" : "Tümü (A+ ve A)"}
            </button>
          </div>

          {/* LIVE AI FAILURE ANALYSIS & DYNAMIC SOLUTION CARD */}
          {aiCortex &&
            typeof aiCortex.ai_diagnosis_tr === "string" &&
            aiCortex.ai_diagnosis_tr.length > 0 && (
            <div
              data-testid="nova-ai-cortex-card"
              className="mb-2 rounded-lg border border-sky-400/40 bg-sky-950/25 p-2.5 text-[10.5px] space-y-1.5"
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="font-extrabold text-sky-300">
                  🧠 Yapay Zeka Kayıp Analizi &amp; Dinamik Çözüm
                </span>
                <button
                  type="button"
                  data-testid="nova-ai-diagnose-btn"
                  disabled={aiBusy}
                  onClick={() => void handleRunAiDiagnose()}
                  className="rounded border border-sky-400/45 bg-sky-500/15 px-2 py-0.5 text-[10px] font-bold text-sky-200 hover:bg-sky-500/30"
                >
                  {aiBusy ? "İnceleniyor..." : "Yeniden Analiz"}
                </button>
              </div>
              <div className="text-ink/95 leading-snug">{aiCortex.ai_diagnosis_tr}</div>
              {typeof aiCortex.dominant_pathology_tr === "string" && aiCortex.dominant_pathology_tr.length > 0 && (
                <div className="pt-1 border-t border-hairline/70 text-[10px] text-muted space-y-0.5">
                  <div>
                    <span className="font-semibold text-ink/85">Baskın Kök Neden:</span>{" "}
                    {aiCortex.dominant_pathology_tr} ({aiCortex.losses_analyzed ?? 0} stop incelendi)
                  </div>
                  {aiCortex.active_archetype_boost_tr && (
                    <div>
                      <span className="font-semibold text-ink/85">Aktif AI Motor Önceliği:</span>{" "}
                      {aiCortex.active_archetype_boost_tr}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {matchedPack?.self_healing &&
            (isAdmin && "brain_key" in (matchedPack.self_healing as object) ? (
              <NovaSelfHealingCard series={matchedPack.self_healing} />
            ) : (
              <MemberAdaptiveBadge info={matchedPack.self_healing as unknown as Record<string, unknown>} />
            ))}

          {matchedPack?.is_projected && matchedPack.projection_note_tr && (
            <div className="mb-2 rounded-lg border border-sky-400/35 bg-sky-500/10 px-2.5 py-1.5 text-[10.5px] text-sky-200">
              {matchedPack.projection_note_tr}
            </div>
          )}

          {matchedPack?.specialists && matchedPack.specialists.length > 0 && (
            <div className="mb-2 rounded-lg border border-hairline bg-elevated/50 p-2">
              <div className="text-[10.5px] font-semibold text-ink mb-1">
                Aktif Çift Yönlü Uzman Havuzu ({tfChip}):
              </div>
              <div className="flex flex-wrap gap-1">
                {matchedPack.specialists.slice(0, 8).map((sp, idx) => (
                  <span
                    key={`${sp.family}-${idx}`}
                    className="rounded-md border border-emerald-400/35 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold text-emerald-200"
                  >
                    {sp.name_tr}
                    {sp.adaptive_weight && sp.adaptive_weight !== 1.0 ? ` · ${sp.adaptive_weight.toFixed(2)}x` : ""}
                  </span>
                ))}
              </div>
            </div>
          )}

          {matchedPack?.xray &&
            typeof matchedPack.xray.badge_tr === "string" &&
            matchedPack.xray.badge_tr.length > 0 && (
            <div className="mb-2 rounded-lg border border-hairline bg-canvas/80 p-2 text-[10.5px] space-y-1">
              <div className="flex items-center justify-between gap-1.5">
                <span className="font-semibold text-emerald-300">{matchedPack.xray.badge_tr}</span>
                {(matchedPack.xray.adx14 !== undefined || matchedPack.xray.rsi14 !== undefined) && (
                  <span className="text-muted font-mono">
                    {matchedPack.micro_profile ? `${matchedPack.micro_profile} · ` : ""}
                    {matchedPack.xray.adx14 !== undefined ? `ADX ${matchedPack.xray.adx14}` : ""}
                    {matchedPack.xray.rsi14 !== undefined ? ` · RSI ${matchedPack.xray.rsi14}` : ""}
                  </span>
                )}
              </div>
              {matchedPack.xray.last_decision_trace?.decision === "ABSTAIN" &&
                matchedPack.xray.last_decision_trace.veto_code && (
                  <div
                    data-testid="nova-last-bar-veto"
                    className="rounded border border-amber-400/35 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-100 leading-snug"
                  >
                    <span className="font-mono font-bold text-amber-300">
                      [{matchedPack.xray.last_decision_trace.veto_code}]
                    </span>{" "}
                    {matchedPack.xray.last_decision_trace.veto_reason_tr || matchedPack.xray.summary_tr}
                  </div>
                )}
              {matchedPack.xray.last_decision_trace?.decision !== "ABSTAIN" && (
                <div className="text-ink/90 leading-snug">{matchedPack.xray.summary_tr}</div>
              )}
              {(matchedPack.xray.htf_trend_tr || matchedPack.xray.flow_summary_tr) && (
                <div className="pt-1 border-t border-hairline/70 text-[10px] text-muted space-y-0.5">
                  {matchedPack.xray.htf_trend_tr && (
                    <div>
                      <span className="font-semibold text-ink/85">Yapısal Rejim:</span> {matchedPack.xray.htf_trend_tr}
                    </div>
                  )}
                  {matchedPack.xray.flow_summary_tr && (
                    <div>
                      <span className="font-semibold text-ink/85">Akış / Seans:</span> {matchedPack.xray.flow_summary_tr}
                    </div>
                  )}
                  {matchedPack.xray.news_shield_tr && (
                    <div>
                      <span className="font-semibold text-ink/85">Haber Kalkanı:</span> {matchedPack.xray.news_shield_tr}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <div className="grid grid-cols-3 gap-1.5 text-center text-[10.5px]">
            <div className="rounded-lg bg-elevated/60 p-1.5">
              <div className="text-muted">{tfChip} İsabet</div>
              <div className={`font-bold ${wrVal !== undefined ? "text-ink" : isShieldedCell ? "text-sky-200" : "text-muted"}`}>
                {wrVal !== undefined ? pct(wrVal) : calibratingBadgeTr}
              </div>
              {matchedPack?.accuracy_scope_tr && (
                <div className="text-[9.5px] text-muted">{matchedPack.accuracy_scope_tr}</div>
              )}
            </div>
            <div className="rounded-lg bg-elevated/60 p-1.5">
              <div className="text-muted">Kâr Faktörü</div>
              <div className="font-bold text-emerald-300">
                {pfVal !== undefined && Number.isFinite(pfVal) && pfVal > 0 ? Number(pfVal).toFixed(2) : "—"}
              </div>
            </div>
            <div className="rounded-lg bg-elevated/60 p-1.5">
              <div className="text-muted">Aralıktaki Sinyal</div>
              <div className="font-bold text-ink">
                {sigCountInRange} / {matchedPack?.total_signals_available ?? resolvedCount}
              </div>
            </div>
          </div>
          <div className="mt-2 text-[10px] text-muted leading-snug">{matchedPack?.exit_describe_tr}</div>
        </div>
      )}

      {/* Unified Legacy Signals Popover Card */}
      {legacyOpen && legacyPos && (
        <div
          ref={legacyPanelRef}
          data-testid="legacy-signals-popover"
          role="dialog"
          aria-label="Diğer (Eski) Sinyal Sistemleri"
          className="fixed z-[250] rounded-xl border border-hairline bg-panel p-3.5 shadow-2xl text-xs max-h-[80vh] overflow-y-auto"
          style={{ top: legacyPos.top, left: legacyPos.left, width: Math.min(370, window.innerWidth - 16) }}
        >
          <div className="flex items-center justify-between gap-2 pb-2 mb-2.5 border-b border-hairline">
            <div>
              <div className="font-bold text-ink text-[12px]">Diğer (Eski) Sinyal Katmanları</div>
              <div className="text-[10.5px] text-muted">
                Ana şalter kapalıyken hiçbir eski sinyal grafiği karıştırmaz.
              </div>
            </div>
            <button
              type="button"
              onClick={onToggleLegacyMaster}
              className={`rounded-lg px-2.5 py-1 text-[11px] font-bold border shrink-0 ${
                legacyMasterOn
                  ? "border-amber-400/60 bg-amber-500/20 text-amber-200"
                  : "border-hairline bg-elevated text-muted"
              }`}
            >
              {legacyMasterOn ? "Tümü Açık" : "Tümü Kapalı"}
            </button>
          </div>

          <div className={`space-y-2 ${!legacyMasterOn ? "opacity-60" : ""}`}>
            <div className="flex flex-wrap gap-1.5">
              <button
                type="button"
                data-testid="toggle-immutable-signals-btn"
                onClick={() => {
                  if (!legacyMasterOn) onToggleLegacyMaster();
                  onToggleNfi();
                }}
                className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold ${
                  legacyMasterOn && showNfi
                    ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-300"
                    : "border-hairline bg-canvas text-muted"
                }`}
              >
                NFI v12: {legacyMasterOn && showNfi ? "AÇIK" : "GİZLİ"}
              </button>

              <button
                type="button"
                data-testid="engine-toggle-HARMAN"
                onClick={() => {
                  if (!legacyMasterOn) onToggleLegacyMaster();
                  engineLayer.toggleBlend();
                }}
                className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold ${
                  legacyMasterOn && engineLayer.blendOn
                    ? "border-white/60 bg-white/10 text-white"
                    : "border-hairline bg-canvas text-muted"
                }`}
              >
                ◆ HARMAN: {legacyMasterOn && engineLayer.blendOn ? "AÇIK" : "GİZLİ"}
              </button>

              <button
                type="button"
                data-testid="engine-toggle-APEX"
                onClick={() => {
                  if (!legacyMasterOn) onToggleLegacyMaster();
                  engineLayer.toggleApex();
                }}
                className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold ${
                  legacyMasterOn && engineLayer.apexOn
                    ? "border-sky-400/60 bg-sky-500/15 text-sky-200"
                    : "border-hairline bg-canvas text-muted"
                }`}
              >
                ◈ Eski APEX: {legacyMasterOn && engineLayer.apexOn ? "AÇIK" : "GİZLİ"}
              </button>

              <button
                type="button"
                data-testid="toggle-supertrend-signals-btn"
                disabled={stUnsupported}
                onClick={() => {
                  if (stUnsupported) return;
                  if (!legacyMasterOn) onToggleLegacyMaster();
                  onToggleSupertrend();
                }}
                className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold ${
                  stUnsupported
                    ? "border-hairline bg-canvas text-muted opacity-50 cursor-not-allowed"
                    : legacyMasterOn && showSupertrend
                      ? "border-[#F5C542]/60 bg-[#1A160A] text-[#F5C542]"
                      : "border-hairline bg-canvas text-muted"
                }`}
              >
                {stUnsupported
                  ? "Supertrend: Yalnız Kripto"
                  : `Supertrend: ${legacyMasterOn && showSupertrend ? "AÇIK" : "GİZLİ"}`}
              </button>

              <button
                type="button"
                data-testid="toggle-eliminated-signals-btn"
                onClick={() => {
                  if (!legacyMasterOn) onToggleLegacyMaster();
                  onToggleEliminated();
                }}
                className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold ${
                  legacyMasterOn && showEliminated
                    ? "border-slate-400/50 bg-slate-500/15 text-slate-200"
                    : "border-hairline bg-canvas text-muted"
                }`}
              >
                Elenenler: {legacyMasterOn && showEliminated ? "AÇIK" : "GİZLİ"}
                {legacyMasterOn && showEliminated && elimPack?.stats && elimPack.stats.resolved > 0
                  ? ` (${elimPack.stats.would_have_won}/${elimPack.stats.resolved})`
                  : ""}
              </button>
            </div>

            {visibleEngines.length > 0 && (
              <div className="pt-2 border-t border-hairline">
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="text-[10.5px] font-semibold text-muted">
                    Tekil HARMAN Alt Motorları ({visibleEngines.filter((e) => engineLayer.isOn(e.id)).length}/
                    {visibleEngines.length})
                  </span>
                  <span className="flex gap-1">
                    <button
                      type="button"
                      className="rounded bg-elevated px-2 py-0.5 text-[10px] text-muted hover:text-ink"
                      onClick={() => {
                        if (!legacyMasterOn) onToggleLegacyMaster();
                        visibleEngines.forEach((e) => !engineLayer.isOn(e.id) && engineLayer.toggle(e.id));
                      }}
                    >
                      Tümünü aç
                    </button>
                    <button
                      type="button"
                      className="rounded bg-elevated px-2 py-0.5 text-[10px] text-muted hover:text-ink"
                      onClick={() => visibleEngines.forEach((e) => engineLayer.isOn(e.id) && engineLayer.toggle(e.id))}
                    >
                      Tümünü kapat
                    </button>
                  </span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {visibleEngines.map((e) => {
                    const on = legacyMasterOn && engineLayer.isOn(e.id);
                    return (
                      <button
                        key={e.id}
                        type="button"
                        onClick={() => {
                          if (!legacyMasterOn) onToggleLegacyMaster();
                          engineLayer.toggle(e.id);
                        }}
                        className={`rounded-md border px-2 py-0.5 text-[10px] font-semibold inline-flex items-center gap-1 ${
                          on ? "text-ink" : "border-hairline bg-canvas text-muted"
                        }`}
                        style={on ? { borderColor: `${e.color}99`, background: `${e.color}1f`, color: e.color } : undefined}
                      >
                        <span className="inline-block h-1.5 w-1.5 rounded-full" style={{ background: e.color }} />
                        {e.label} {e.timeframe}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
