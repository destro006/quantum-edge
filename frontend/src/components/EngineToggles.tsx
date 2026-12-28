"use client";

import { useEffect, useRef, useState } from "react";
import type { ChartHistoryRangeKey } from "@/lib/chartDeepApi";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";
import type { SignalEngineLayer } from "@/lib/useSignalEngineLayer";

function pct(v: number | null | undefined): string {
  return !isFiniteNum(v) ? "—" : `%${Math.round(v)}`;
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

/** One switch per validated extra engine, like the NFI / Supertrend switches. Shows the live hit rate on this pair. */
function blendTitle(layer: SignalEngineLayer): string {
  const b = layer.blend;
  const ev = b?.evidence ?? {};
  const years = Object.entries(ev)
    .filter(([, v]) => v && typeof v === "object")
    .map(
      ([y, v]) =>
        `${y}: ${pct(v.win)} isabet, PF ${fmtFixed(v.pf, 2)}, günde ${fmtFixed(v.per_day, 1)} işlem, en büyük düşüş ${fmtFixed(v.dd, 0)}R`
    )
    .join("\n");
  if (b && !b.enabled) return `HARMAN: ${b.note_tr ?? "bu varlıkta yok"}`;
  const live = b?.stats && b.stats.count > 0 ? `\nBu paritede: ${pct(b.stats.win_rate_pct)} isabet (${b.stats.count} işlem)` : "";
  return `HARMAN: bu piyasanın motorları tek sistemde (kriptoda 14 motor + Supertrend, altında altına özel motorlar). Her motorun oyu 2025 başarısıyla ağırlıklı; son ${b?.window_h ?? 48} saatteki oylar ${
    b?.threshold ?? ""
  } eşiğini geçince, parite boştaysa işlem. Her işlem tetikleyen motorun planıyla çıkar.\nTest (9 kripto parite, maliyet sonrası, paritede tek pozisyon):\n${years}${live}`;
}

function apexTitle(layer: SignalEngineLayer): string {
  const a = layer.apex;
  if (!layer.apexOn) {
    return "◈ APEX (APEX_TRUTH_V2): Sadece kapanmış mumda çalışan çift yönlü (AL+SAT) üç arketipli (Sıkışma Kırılımı + Trend İçi Süpürme + Yapısal CHoCH Dönüşü) sıfır halüsinasyon motoru. Tek tıkla grafikte aç.";
  }
  if (a && !a.enabled) {
    return "◈ APEX: Ana şalter kapalı (/test ekranındaki APEX panelinden açılabilir).";
  }
  if (a && !a.supported) {
    const activeList = a.supported_symbols?.length ? `\nAktif doğrulanmış pariteler: ${a.supported_symbols.join(", ")}` : "";
    return `◈ APEX (${a.symbol}): ${a.status_tr}${activeList}`;
  }
  const st = a?.stats;
  const liveLine =
    st && st.count > 0 && isFiniteNum(st.profit_factor) && isFiniteNum(st.net_r)
      ? `\nGeçmiş performans: ${pct(st.win_rate_pct)} isabet, PF ${st.profit_factor.toFixed(2)}, net ${st.net_r >= 0 ? "+" : ""}${st.net_r.toFixed(1)}R (${st.count} işlem)`
      : "";
  const lastSig = a?.last_signal
    ? `\nSon APEX sinyali: ${fmtShortTsTr(a.last_signal.entry_ts)} ${a.last_signal.direction === "BUY" ? "AL" : "SAT"} (${a.last_signal.outcome_label_tr})`
    : "";
  const hasXray = Boolean(
    a?.xray &&
      typeof a.xray.regime_label_tr === "string" &&
      a.xray.regime_label_tr.length > 0
  );
  const dualLine = hasXray && a?.xray
    ? `\nAL Defteri: ${a.xray.long_status_tr ?? (a.xray.long_ready ? "Hazır" : "Beklemede")}\nSAT Defteri: ${a.xray.short_status_tr ?? (a.xray.short_ready ? "Hazır" : "Beklemede")}`
    : "";
  const xr = hasXray && a?.xray ? `\nCanlı Rejim X-Ray: ${a.xray.regime_label_tr} — ${a.xray.summary_tr ?? ""}` : "";
  const projLine = a?.projection_note_tr ? `\n${a.projection_note_tr}` : "";
  return `◈ APEX (APEX_TRUTH_V2 · ${a?.timeframe ?? "1h"}): Çift Yönlü AL+SAT · Sıkışma Kırılımı + Trend İçi Süpürme + Yapısal CHoCH · Kötümser SL-öncelikli +1.5R (%50) / +3.0R çıkış.\n${a?.status_tr ?? "Purged Walk-Forward (1.5x stresli maliyet) doğrulamalı."}${liveLine}${lastSig}${dualLine}${xr}${projLine}`;
}

export function EngineToggles({
  layer,
  size = "sm",
  onSelectSymbol,
  onSelectRange,
}: {
  layer: SignalEngineLayer;
  size?: "sm" | "xs";
  onSelectSymbol?: (symbol: string) => void;
  onSelectRange?: (range: ChartHistoryRangeKey) => void;
}) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const place = () => {
      const r = btnRef.current?.getBoundingClientRect();
      if (!r) return;
      const w = Math.min(340, window.innerWidth - 16);
      setPos({ top: r.bottom + 6, left: Math.max(8, Math.min(r.left, window.innerWidth - w - 8)) });
    };
    place();
    const onDown = (ev: MouseEvent) => {
      const t = ev.target as Node;
      if (!panelRef.current?.contains(t) && !btnRef.current?.contains(t)) setOpen(false);
    };
    const onKey = (ev: KeyboardEvent) => ev.key === "Escape" && setOpen(false);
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
  }, [open]);

  const h = size === "xs" ? "h-6 px-2 text-[10.5px]" : "px-2 py-0.5 text-[10px] sm:text-[11px]";
  const a = layer.apex;
  const apexMasterOff = Boolean(layer.apexOn && a && !a.enabled);
  const apexUnsupported = Boolean(layer.apexOn && a && a.enabled && !a.supported);
  const apexUnlockedZeroInRange = Boolean(
    layer.apexOn && a && a.enabled && a.supported && (a.signals?.length ?? 0) === 0,
  );
  const apexLive =
    layer.apexOn && a?.enabled && a.supported && a.stats && a.stats.count > 0
      ? ` · ${a.timeframe} · ${pct(a.stats.win_rate_pct)}${a.signals.length > 0 ? ` (${a.signals.length})` : ""}`
      : layer.apexOn && a?.enabled && a.supported
        ? ` · ${a.timeframe}`
        : "";

  const activeUnlockedSymbols = a?.supported_symbols ?? [];
  const lastSig = a?.last_signal ?? null;
  const lastSigLabelTr = lastSig
    ? `Son sinyal: ${fmtShortTsTr(lastSig.entry_ts)} ${lastSig.direction === "BUY" ? "AL" : "SAT"} (${lastSig.outcome_label_tr})`
    : "Son 6 ayda kayıtlı sinyal yok";
  const liveVetoTr = a?.xray?.summary_tr || "Kapanmış mum 3 sütun onayı bekleniyor";
  const longReady = Boolean(a?.xray?.long_ready);
  const shortReady = Boolean(a?.xray?.short_ready);
  const longStatusTr = a?.xray?.long_status_tr || (longReady ? "AL: Hazır" : "AL: Beklemede");
  const shortStatusTr = a?.xray?.short_status_tr || (shortReady ? "SAT: Hazır" : "SAT: Beklemede");
  const windowSigCount = a?.signals?.length ?? 0;

  const dualReadinessPills = (
    <>
      <span
        data-testid="apex-long-readiness"
        title={longStatusTr}
        className={`rounded px-1.5 py-0 font-mono text-[9.5px] font-bold whitespace-nowrap ${
          longReady
            ? "border border-emerald-400/50 bg-emerald-500/15 text-emerald-300"
            : "border border-hairline bg-canvas/70 text-muted"
        }`}
      >
        AL: {longReady ? "Hazır" : "Bekle"}
      </span>
      <span
        data-testid="apex-short-readiness"
        title={shortStatusTr}
        className={`rounded px-1.5 py-0 font-mono text-[9.5px] font-bold whitespace-nowrap ${
          shortReady
            ? "border border-rose-400/50 bg-rose-500/15 text-rose-300"
            : "border border-hairline bg-canvas/70 text-muted"
        }`}
      >
        SAT: {shortReady ? "Hazır" : "Bekle"}
      </span>
    </>
  );

  const apexStatusBanner =
    layer.apexOn && a ? (
      apexMasterOff ? (
        <span
          data-testid="apex-chart-status-banner"
          title="APEX ana şalteri kapalı. /test ekranındaki APEX panelinden tekrar açabilirsiniz."
          className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-elevated/80 px-2 py-0.5 text-[10px] text-muted max-w-full"
        >
          ⏸ Ana şalter kapalı (/test panelinden açılır)
        </span>
      ) : apexUnsupported ? (
        <span
          data-testid="apex-chart-status-banner"
          title={`${a.symbol}: ${a.status_tr}${
            activeUnlockedSymbols.length ? `\nAktif pariteler: ${activeUnlockedSymbols.join(", ")}` : ""
          }`}
          className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-amber-400/40 bg-amber-500/10 px-2 py-0.5 text-[10px] text-amber-200 max-w-full"
        >
          <span className="font-semibold whitespace-nowrap">🔒 Bu paritede kilitli</span>
          {activeUnlockedSymbols.length > 0 && (
            <>
              <span className="text-amber-200/75 whitespace-nowrap">· Aktif pariteler:</span>
              {activeUnlockedSymbols.slice(0, 5).map((sym) =>
                onSelectSymbol ? (
                  <button
                    key={sym}
                    type="button"
                    data-testid={`apex-switch-pair-${sym}`}
                    onClick={() => onSelectSymbol(sym)}
                    title={`${sym} grafiğine geç`}
                    className="rounded border border-[#38BDF8]/50 bg-[#38BDF8]/15 px-1.5 py-0 font-mono text-[10px] font-bold text-[#38BDF8] hover:bg-[#38BDF8]/25 transition-colors"
                  >
                    {sym}
                  </button>
                ) : (
                  <span key={sym} className="font-mono font-semibold text-[#38BDF8]">
                    {sym}
                  </span>
                ),
              )}
              {activeUnlockedSymbols.length > 5 && (
                <span className="font-mono text-[10px] text-amber-200/80">
                  +{activeUnlockedSymbols.length - 5}
                </span>
              )}
            </>
          )}
        </span>
      ) : apexUnlockedZeroInRange ? (
        <span
          data-testid="apex-chart-status-banner"
          title={`${a.symbol} (${a.timeframe}) · ${layer.apexRangeKey} aralığında yeni APEX sinyali yok.\n${lastSigLabelTr}\n${longStatusTr}\n${shortStatusTr}\nCanlı Durum: ${liveVetoTr}`}
          className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-[#38BDF8]/35 bg-[#071322] px-2 py-0.5 text-[10px] text-sky-100 max-w-full"
        >
          <span className="font-semibold text-[#38BDF8] whitespace-nowrap">
            {layer.apexRangeKey}: 0 sinyal
          </span>
          {dualReadinessPills}
          <span className="text-sky-200/90 whitespace-nowrap">· {lastSigLabelTr}</span>
          {onSelectRange && (a.total_signals_available ?? 0) > 0 && layer.apexRangeKey !== "3A" && (
            <button
              type="button"
              data-testid="apex-expand-range-3a"
              onClick={() => onSelectRange("3A")}
              title="Tüm geçmiş APEX sinyallerini görmek için 3A penceresine geç"
              className="rounded border border-[#38BDF8]/50 bg-[#38BDF8]/15 px-1.5 py-0 font-mono text-[10px] font-bold text-[#38BDF8] hover:bg-[#38BDF8]/25 transition-colors"
            >
              3A göster ({a.total_signals_available})
            </button>
          )}
          <span className="max-w-[16rem] sm:max-w-[22rem] truncate text-muted">
            · {liveVetoTr}
          </span>
        </span>
      ) : (
        <span
          data-testid="apex-chart-status-banner"
          title={`${a.symbol} (${a.timeframe}) · ${layer.apexRangeKey} aralığında ${windowSigCount} APEX sinyali.\n${longStatusTr}\n${shortStatusTr}\n${a.projection_note_tr ?? ""}`}
          className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-[#38BDF8]/30 bg-[#071322]/90 px-2 py-0.5 text-[10px] text-sky-100 max-w-full"
        >
          <span className="font-semibold text-[#38BDF8] whitespace-nowrap">
            {layer.apexRangeKey}: {windowSigCount} sinyal
          </span>
          {dualReadinessPills}
        </span>
      )
    ) : null;

  const apexButton = (
    <>
      <button
        type="button"
        data-testid="engine-toggle-APEX"
        aria-pressed={layer.apexOn}
        onClick={layer.toggleApex}
        title={apexTitle(layer)}
        className={`${h} rounded-lg border font-extrabold whitespace-nowrap shrink-0 transition-colors inline-flex items-center gap-1 ${
          layer.apexOn
            ? "border-[#38BDF8]/80 bg-[#38BDF8]/15 text-[#38BDF8] shadow-[0_0_10px_rgba(56,189,248,0.18)]"
            : "border-hairline bg-canvas text-muted hover:text-ink"
        } ${apexMasterOff || apexUnsupported ? "opacity-75" : ""}`}
      >
        ◈ APEX
        {layer.apexOn ? (apexMasterOff ? " · kapalı" : apexUnsupported ? " · kilitli" : apexLive) : ""}
      </button>
      {apexStatusBanner}
    </>
  );

  if (layer.engines.length === 0) return apexButton;

  const anyOn = layer.engines.some((e) => layer.isOn(e.id));
  const hidden = layer.engines.filter((e) => layer.packs[e.id] && !layer.packs[e.id].supported);
  const visible = layer.engines.filter((e) => !hidden.includes(e));
  const onCount = visible.filter((e) => layer.isOn(e.id)).length;
  const all = Object.values(layer.packs).flatMap((p) => (p.supported ? p.signals : []));
  const done = all.filter((s) => s.outcome !== "OPEN");
  const conf = done.filter((s) => (s.confirmed_by?.length ?? 0) > 0);
  const rate = (xs: typeof done) => (xs.length ? (100 * xs.filter((s) => s.outcome === "WIN").length) / xs.length : null);
  const blendLive = layer.blendOn && layer.blend?.enabled && layer.blend.stats && layer.blend.stats.count > 0 ? ` · ${pct(layer.blend.stats.win_rate_pct)}` : "";
  const blendMissing = layer.blendOn && layer.blend && !layer.blend.enabled;
  return (
    <>
      <button
        type="button"
        data-testid="engine-toggle-HARMAN"
        aria-pressed={layer.blendOn}
        onClick={layer.toggleBlend}
        title={blendTitle(layer)}
        className={`${h} rounded-lg border font-extrabold whitespace-nowrap shrink-0 transition-colors inline-flex items-center gap-1 ${
          layer.blendOn ? "border-white/70 bg-white/10 text-white" : "border-hairline bg-canvas text-muted hover:text-ink"
        } ${blendMissing ? "opacity-50" : ""}`}
      >
        ◆ HARMAN{layer.blendOn ? (blendMissing ? " · yok" : blendLive) : ""}
      </button>
      {apexButton}
      {anyOn && layer.consensusWindowH !== null && (
        <button
          type="button"
          data-testid="engine-confirmed-only-toggle"
          aria-pressed={layer.confirmedOnly}
          onClick={() => layer.setConfirmedOnly(!layer.confirmedOnly)}
          title={`Teyitli sinyal: başka bir motor (Supertrend dahil) aynı paritede aynı yönü son ${layer.consensusWindowH ?? 96} saatte vermiş. 2024–2026 testinde teyitliler her yıl daha isabetli çıktı.\nBu paritede: teyitli ${pct(rate(conf))} (${conf.length}), tümü ${pct(rate(done))} (${done.length})`}
          className={`${h} rounded-lg border font-bold whitespace-nowrap shrink-0 transition-colors inline-flex items-center gap-1 ${
            layer.confirmedOnly ? "border-emerald-400/60 bg-emerald-500/10 text-emerald-300" : "border-hairline bg-canvas text-muted hover:text-ink"
          }`}
        >
          ✓ Yalnız teyitli{layer.confirmedOnly && conf.length > 0 ? ` · ${pct(rate(conf))}` : ""}
        </button>
      )}
      <button
        ref={btnRef}
        type="button"
        data-testid="engines-panel-btn"
        aria-expanded={open}
        aria-haspopup="true"
        onClick={() => setOpen(!open)}
        title="Tek tek motorlar (HARMAN'ı oluşturanlar): aç / kapat"
        className={`${h} rounded-lg border font-bold whitespace-nowrap shrink-0 transition-colors inline-flex items-center gap-1 ${
          onCount > 0 ? "border-sky-400/50 bg-sky-500/10 text-sky-200" : "border-hairline bg-canvas text-muted hover:text-ink"
        }`}
      >
        Motorlar {onCount}/{visible.length} {open ? "▴" : "▾"}
      </button>
      {open && pos && (
        <div
          ref={panelRef}
          data-testid="engines-panel"
          role="dialog"
          aria-label="Sinyal motorları"
          className="fixed z-[60] rounded-xl border border-hairline bg-panel p-3 shadow-2xl"
          style={{ top: pos.top, left: pos.left, width: Math.min(340, typeof window === "undefined" ? 340 : window.innerWidth - 16) }}
        >
          <div className="mb-2 flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-ink">Tek tek motorlar</span>
            <span className="flex gap-1">
              <button type="button" data-testid="engines-all-on" className="rounded-md bg-elevated px-2 py-0.5 text-[10.5px] text-muted hover:text-ink" onClick={() => visible.forEach((e) => !layer.isOn(e.id) && layer.toggle(e.id))}>
                Hepsini aç
              </button>
              <button type="button" data-testid="engines-all-off" className="rounded-md bg-elevated px-2 py-0.5 text-[10.5px] text-muted hover:text-ink" onClick={() => visible.forEach((e) => layer.isOn(e.id) && layer.toggle(e.id))}>
                Hepsini kapat
              </button>
            </span>
          </div>
          <p className="mb-2 text-[10.5px] leading-snug text-muted">
            HARMAN bu motorların ağırlıklı oyu. Burada açtıkların grafikte kendi rozetleriyle ayrıca görünür; HARMAN ve APEX bundan etkilenmez.
          </p>
          <div className="flex flex-wrap gap-1.5">
            {hidden.length > 0 && (
              <span
                className="text-[10px] text-muted whitespace-nowrap shrink-0"
                title={`Bu varlıkta testi geçmemiş motorlar gizlendi: ${hidden.map((e) => `${e.label} ${e.timeframe}`).join(", ")}`}
              >
                +{hidden.length} motor bu varlıkta testi geçmedi, gizli
              </span>
            )}
            {visible.map((e) => {
              const on = layer.isOn(e.id);
              const p = layer.packs[e.id];
              const ev = e.evidence ?? {};
              const years = [ev.y2024, ev.y2025, ev.y2026]
                .map((y, i) => (y ? `${2024 + i}: ${pct(y.win)} isabet, PF ${y.pf.toFixed(2)}` : null))
                .filter(Boolean)
                .join(" · ");
              const unsupported = on && p && !p.supported;
              const live = on && p?.supported && p.stats && p.stats.count > 0 ? ` · ${pct(p.stats.win_rate_pct)}` : "";
              return (
                <button
                  key={e.id}
                  type="button"
                  data-testid={`engine-toggle-${e.id}`}
                  aria-pressed={on}
                  onClick={() => layer.toggle(e.id)}
                  title={`${e.name_tr} · ${e.timeframe} · ${e.side === "BUY+SELL" ? "AL ve SAT" : e.side === "BUY" ? "yalnız AL" : "yalnız SAT"} · çıkış: ${e.exit_tr}\nTest (maliyet sonrası, 9 kripto parite): ${years}${
                    unsupported ? `\n${p?.note_tr ?? "Bu paritede yok"}` : p?.note_tr ? `\n${p.note_tr}` : ""
                  }\nBu paritedeki geçmiş isabet: ${on && p?.stats ? `${pct(p.stats.win_rate_pct)} (${p.stats.count} işlem)` : "—"}`}
                  className={`${h} rounded-lg border font-bold whitespace-nowrap shrink-0 transition-colors inline-flex items-center gap-1 ${
                    on && !unsupported ? "text-ink" : "border-hairline bg-canvas text-muted hover:text-ink"
                  } ${unsupported ? "opacity-50" : ""}`}
                  style={on && !unsupported ? { borderColor: `${e.color}99`, background: `${e.color}1f`, color: e.color } : undefined}
                >
                  <span className="inline-block h-2 w-2 rounded-full" style={{ background: e.color }} />
                  {e.label} {e.timeframe}
                  {on ? (unsupported ? " · yok" : live) : ""}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </>
  );
}
