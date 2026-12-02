"use client";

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
  return `HARMAN: 14 motor + Supertrend tek sistem. Her motorun oyu 2025 başarısıyla ağırlıklı; son ${b?.window_h ?? 48} saatteki oylar ${
    b?.threshold ?? ""
  } eşiğini geçince, parite boştaysa işlem. Her işlem tetikleyen motorun planıyla çıkar.\nTest (9 kripto parite, maliyet sonrası, paritede tek pozisyon):\n${years}${live}`;
}

export function EngineToggles({ layer, size = "sm" }: { layer: SignalEngineLayer; size?: "sm" | "xs" }) {
  if (layer.engines.length === 0) return null;
  const h = size === "xs" ? "h-6 px-2 text-[10.5px]" : "px-2 py-0.5 text-[10px] sm:text-[11px]";
  const anyOn = layer.engines.some((e) => layer.isOn(e.id));
  // Engines the research did not pass for this asset (e.g. most of them on gold) only add noise: hide them
  const hidden = layer.engines.filter((e) => layer.packs[e.id] && !layer.packs[e.id].supported);
  const visible = layer.engines.filter((e) => !hidden.includes(e));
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
      {hidden.length > 0 && (
        <span
          className="text-[10px] text-muted whitespace-nowrap shrink-0"
          title={`Bu varlıkta testi geçmemiş motorlar gizlendi: ${hidden.map((e) => `${e.label} ${e.timeframe}`).join(", ")}`}
        >
          +{hidden.length} motor bu varlıkta yok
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
    </>
  );
}
