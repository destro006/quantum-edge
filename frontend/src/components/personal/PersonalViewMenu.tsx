"use client";

import { useEffect, useRef, useState } from "react";
import { LayoutGrid } from "lucide-react";
import {
  PERSONAL_VIEW_LABELS,
  type PersonalViewKey,
  usePersonalViewPrefs,
} from "@/lib/personalViewPrefs";

/** One tap: Sade ↔ Tam. The menu lets each block of the Personal workspace be turned on or off. */
export function PersonalViewMenu({ landscapePhone = false }: { landscapePhone?: boolean }) {
  const { prefs, simple, setPref, applyPreset } = usePersonalViewPrefs();
  const [open, setOpen] = useState(false);
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", onDown);
    return () => window.removeEventListener("pointerdown", onDown);
  }, [open]);

  return (
    <div ref={boxRef} className="relative flex shrink-0 items-center gap-1">
      <button
        type="button"
        data-testid="personal-simple-toggle"
        onClick={() => applyPreset(simple ? "full" : "simple")}
        className={`h-8 rounded-lg border px-2.5 text-[11px] font-semibold whitespace-nowrap ${
          simple ? "border-gold/60 bg-gold/15 text-gold" : "border-[#243044] bg-[#111824] text-ink"
        }`}
        title={simple ? "Tüm araçları göster" : "Sade görünüme geç"}
      >
        {simple ? "Sade ✓" : "Sade"}
      </button>
      <button
        type="button"
        data-testid="personal-view-menu-btn"
        onClick={() => setOpen((v) => !v)}
        aria-label="Görünümü özelleştir"
        className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[#243044] bg-[#111824] text-muted hover:text-ink"
      >
        <LayoutGrid className="h-3.5 w-3.5" />
      </button>
      {open && (
        <div
          data-testid="personal-view-menu"
          className="absolute right-0 top-10 z-[80] w-64 rounded-xl border border-hairline bg-panel p-3 text-xs shadow-2xl"
        >
          <div className="mb-2 flex gap-1.5">
            <button
              type="button"
              onClick={() => applyPreset("simple")}
              className={`flex-1 rounded-lg py-1.5 font-semibold ${simple ? "bg-gold/20 text-gold" : "bg-elevated text-muted"}`}
            >
              Sade
            </button>
            <button
              type="button"
              onClick={() => applyPreset("full")}
              className={`flex-1 rounded-lg py-1.5 font-semibold ${!simple ? "bg-gold/20 text-gold" : "bg-elevated text-muted"}`}
            >
              Tam
            </button>
          </div>
          <div className="mb-1 text-[11px] text-muted">Göstermek istediklerini seç:</div>
          <ul className="space-y-1">
            {(Object.keys(PERSONAL_VIEW_LABELS) as PersonalViewKey[]).map((k) => (
              <li key={k}>
                <label className="flex cursor-pointer items-center gap-2 rounded-md px-1 py-1 hover:bg-elevated">
                  <input
                    type="checkbox"
                    checked={prefs[k]}
                    onChange={(e) => setPref(k, e.target.checked)}
                    className="h-3.5 w-3.5 accent-[#D4A84B]"
                  />
                  <span className="text-ink">{PERSONAL_VIEW_LABELS[k]}</span>
                </label>
              </li>
            ))}
          </ul>
          {landscapePhone && (
            <p className="mt-2 text-[10.5px] text-muted">
              Telefon yatayken grafiğe yer açmak için şeritler ve alt panel gizlenir; dikey konumda seçimin aynen geçerli.
            </p>
          )}
        </div>
      )}
    </div>
  );
}
