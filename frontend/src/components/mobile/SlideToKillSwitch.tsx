"use client";

import { useRef, useState } from "react";
import { ChevronsRight, ShieldAlert, ShieldCheck } from "lucide-react";
import { triggerAndroidHaptic } from "@/lib/assistantApi";
import { verifySecurityPinIfEnabled } from "@/components/mobile/MobileAppSettingsSheet";

export function SlideToKillSwitch({
  active,
  onConfirmToggle,
  compact = false,
}: {
  active: boolean;
  onConfirmToggle: () => void;
  compact?: boolean;
}) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [dragPct, setDragPct] = useState(0);
  const [dragging, setDragging] = useState(false);

  const commitToggle = () => {
    if (!verifySecurityPinIfEnabled("Acil Durdur (Kill Switch)")) {
      setDragPct(0);
      return;
    }
    triggerAndroidHaptic("spotlight");
    onConfirmToggle();
    setDragPct(0);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const track = trackRef.current;
    if (!track) return;
    setDragging(true);
    const rect = track.getBoundingClientRect();
    const maxTravel = Math.max(40, rect.width - 44);

    const onMove = (ev: PointerEvent) => {
      const dx = Math.max(0, Math.min(maxTravel, ev.clientX - rect.left - 22));
      setDragPct((dx / maxTravel) * 100);
    };

    const onUp = (ev: PointerEvent) => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      setDragging(false);
      const dx = Math.max(0, Math.min(maxTravel, ev.clientX - rect.left - 22));
      const ratio = dx / maxTravel;
      if (ratio >= 0.78) {
        commitToggle();
      } else {
        setDragPct(0);
      }
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };

  return (
    <div
      ref={trackRef}
      role="slider"
      tabIndex={0}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(dragPct)}
      aria-label={active ? "Acil Durdur Kilitli — Açmak için kaydırın" : "Acil Durdur — Kapatmak için kaydırın"}
      data-testid="slide-kill-switch"
      data-ai-target="kill-switch-control"
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          commitToggle();
        }
      }}
      className={`relative ${
        compact ? "h-10" : "h-11"
      } w-full rounded-xl border overflow-hidden select-none touch-none flex items-center px-1.5 transition-colors ${
        active
          ? "bg-short/20 border-short text-short"
          : "bg-[#090D14] border-[#243248] text-muted"
      }`}
    >
      {/* Progress Fill */}
      <div
        style={{ width: `${dragPct}%` }}
        className={`absolute inset-y-0 left-0 pointer-events-none ${
          active ? "bg-long/25" : "bg-short/25"
        }`}
      />

      {/* Label */}
      <div className="w-full text-center text-[11px] font-semibold pointer-events-none px-9 truncate">
        {active
          ? "🛡️ ACİL DURDUR AKTİF — Devre Dışı Bırakmak İçin Kaydırın →"
          : "🛡️ Acil Durdur (Cep Korumalı) — Kilitlemek İçin Sağa Kaydırın →"}
      </div>

      {/* Thumb */}
      <div
        onPointerDown={handlePointerDown}
        style={{
          left: `calc(${dragPct}% * (100% - 44px) / 100% + 4px)`,
        }}
        className={`absolute top-1 bottom-1 w-9 rounded-lg border flex items-center justify-center cursor-grab active:cursor-grabbing shadow-md ${
          dragging ? "" : "transition-all duration-150"
        } ${
          active
            ? "bg-short border-short text-white"
            : "bg-[#151E2E] border-gold/60 text-gold"
        }`}
      >
        {active ? (
          <ShieldAlert className="w-4 h-4" />
        ) : dragPct > 15 ? (
          <ShieldCheck className="w-4 h-4" />
        ) : (
          <ChevronsRight className="w-4 h-4" />
        )}
      </div>
    </div>
  );
}
