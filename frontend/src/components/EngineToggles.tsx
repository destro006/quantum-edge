"use client";

import type { SignalEngineLayer } from "@/lib/useSignalEngineLayer";

function pct(v: number | null | undefined): string {
  return v === null || v === undefined ? "—" : `%${Math.round(v)}`;
}

/** One switch per validated extra engine, like the NFI / Supertrend switches. Shows the live hit rate on this pair. */
export function EngineToggles({ layer, size = "sm" }: { layer: SignalEngineLayer; size?: "sm" | "xs" }) {
  if (layer.engines.length === 0) return null;
  const h = size === "xs" ? "h-6 px-2 text-[10.5px]" : "px-2 py-0.5 text-[10px] sm:text-[11px]";
  return (
    <>
      {layer.engines.map((e) => {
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
