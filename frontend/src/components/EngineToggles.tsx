"use client";

import { useEffect, useRef, useState } from "react";
import type { SignalEngineLayer } from "@/lib/useSignalEngineLayer";

function pct(v: number | null | undefined): string {
  return v === null || v === undefined ? "—" : `%${Math.round(v)}`;
}

/** One switch per validated extra engine, like the NFI / Supertrend switches. Shows the live hit rate on this pair. */
function blendTitle(layer: SignalEngineLayer): string {
  const b = layer.blend;
  const ev = b?.evidence ?? {};
  const years = Object.entries(ev)
    .map(([y, v]) => `${y}: ${pct(v.win)} isabet, PF ${v.pf.toFixed(2)}, günde ${v.per_day.toFixed(1)} işlem, en büyük düşüş ${v.dd.toFixed(0)}R`)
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
    return "◈ APEX (APEX_TRUTH_V1): Sadece kapanmış mumda çalışan 3 sütunlu (Rejim + Yapı/Hacim + Türev/Makro) sıfır halüsinasyon motoru. Tek tıkla grafikte aç.";
  }
  if (a && !a.enabled) {
    return "◈ APEX: Ana şalter kapalı (/test ekranındaki APEX panelinden açılabilir).";
  }
  if (a && !a.supported) {
    return `◈ APEX (${a.symbol}): ${a.status_tr}`;
  }
  const st = a?.stats;
  const liveLine =
    st && st.count > 0
      ? `\nBu pencerede: ${pct(st.win_rate_pct)} isabet, PF ${st.profit_factor.toFixed(2)}, net ${st.net_r >= 0 ? "+" : ""}${st.net_r.toFixed(1)}R (${st.count} işlem)`
      : "";
  const xr = a?.xray ? `\nCanlı Rejim X-Ray: ${a.xray.regime_label_tr} — ${a.xray.summary_tr}` : "";
  return `◈ APEX (APEX_TRUTH_V1 · ${a?.timeframe ?? "4h"}): Yalnızca kapanmış mumda 4 durumlu rejim + 3 dikgen alfa sütunu + kötümser SL-öncelikli +1.5R (%50) / +3.0R asimetrik çıkış.\n${a?.status_tr ?? "Purged Walk-Forward (1.5x stresli maliyet) doğrulamalı."}${liveLine}${xr}`;
}

export function EngineToggles({ layer, size = "sm" }: { layer: SignalEngineLayer; size?: "sm" | "xs" }) {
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
  const apexMasterOff = layer.apexOn && layer.apex && !layer.apex.enabled;
  const apexUnsupported = layer.apexOn && layer.apex && layer.apex.enabled && !layer.apex.supported;
  const apexLive =
    layer.apexOn && layer.apex?.enabled && layer.apex.supported && layer.apex.stats && layer.apex.stats.count > 0
      ? ` · ${pct(layer.apex.stats.win_rate_pct)}`
      : layer.apexOn && layer.apex?.enabled && layer.apex.supported
        ? ` · ${layer.apex.timeframe}`
        : "";

  const apexButton = (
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
      } ${apexMasterOff || apexUnsupported ? "opacity-65" : ""}`}
    >
      ◈ APEX
      {layer.apexOn ? (apexMasterOff ? " · kapalı" : apexUnsupported ? " · kilitli" : apexLive) : ""}
    </button>
  );

  if (layer.engines.length === 0) return apexButton;

  const anyOn = layer.engines.some((e) => layer.isOn(e.id));
  // Engines the research did not pass for this asset (e.g. most of them on gold) only add noise: hide them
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
