"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { MapPin, MessageSquare, Sparkles, X } from "lucide-react";
import {
  openQuantumSpecialist,
  PENDING_SPOTLIGHT_KEY,
  triggerAndroidHaptic,
  type VisualSpotlightDirective,
} from "@/lib/assistantApi";

interface RectBox {
  top: number;
  left: number;
  width: number;
  height: number;
}

export function SpotlightOverlay() {
  const router = useRouter();
  const pathname = usePathname();
  const [active, setActive] = useState<VisualSpotlightDirective | null>(null);
  const [rect, setRect] = useState<RectBox | null>(null);
  const [viewport, setViewport] = useState<{ w: number; h: number }>({ w: 1280, h: 800 });
  const rafRef = useRef<number | null>(null);

  const findVisibleTarget = useCallback((targetId: string): HTMLElement | null => {
    if (typeof document === "undefined") return null;
    const nodes = Array.from(
      document.querySelectorAll<HTMLElement>(`[data-ai-target="${targetId}"], [data-testid="${targetId}"]`)
    );
    for (const el of nodes) {
      const r = el.getBoundingClientRect();
      const style = window.getComputedStyle(el);
      if (r.width > 4 && r.height > 4 && style.display !== "none" && style.visibility !== "hidden") {
        return el;
      }
    }
    return nodes[0] ?? null;
  }, []);

  const activateOnCurrentPage = useCallback(
    (directive: VisualSpotlightDirective) => {
      // 1. Ask page & accordion components to open required tabs, drawers, sheets, and accordion groups
      if (directive.open_mobile_settings) {
        window.dispatchEvent(new CustomEvent("qe:open-mobile-settings"));
      }
      window.dispatchEvent(new CustomEvent("qe:spotlight-prepare", { detail: directive }));
      if (directive.accordion_group) {
        window.setTimeout(() => {
          window.dispatchEvent(
            new CustomEvent("qe:open-accordion-group", {
              detail: { group: directive.accordion_group },
            })
          );
        }, 120);
      }

      // 2. Poll layout frames until target element mounts and has non-zero geometry
      const startedAt = performance.now();
      let scrolledOnce = false;

      const tryLocate = () => {
        const el = findVisibleTarget(directive.target_id);
        if (el) {
          const r = el.getBoundingClientRect();
          if (r.width > 4 && r.height > 4) {
            if (!scrolledOnce) {
              scrolledOnce = true;
              try {
                el.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
              } catch {
                // ignore
              }
            }
            setActive(directive);
            triggerAndroidHaptic("spotlight");
            return;
          }
        }
        if (performance.now() - startedAt < 2400) {
          window.requestAnimationFrame(tryLocate);
        } else {
          // Even if off-screen or collapsed on a custom viewport, show the coachmark banner cleanly
          setRect(null);
          setActive(directive);
          triggerAndroidHaptic("spotlight");
        }
      };

      window.setTimeout(() => window.requestAnimationFrame(tryLocate), 90);
    },
    [findVisibleTarget]
  );

  const handleDirective = useCallback(
    (directive: VisualSpotlightDirective) => {
      const targetRoute = directive.route || "/";
      const curPath = pathname || "/";
      if (targetRoute !== curPath) {
        try {
          window.sessionStorage.setItem(PENDING_SPOTLIGHT_KEY, JSON.stringify(directive));
        } catch {
          // ignore
        }
        router.push(targetRoute);
        return;
      }
      activateOnCurrentPage(directive);
    },
    [activateOnCurrentPage, pathname, router]
  );

  // Listen for direct spotlight events
  useEffect(() => {
    const onTrigger = (ev: Event) => {
      const custom = ev as CustomEvent<VisualSpotlightDirective>;
      if (custom.detail) {
        handleDirective(custom.detail);
      }
    };
    window.addEventListener("qe:trigger-spotlight", onTrigger);
    return () => window.removeEventListener("qe:trigger-spotlight", onTrigger);
  }, [handleDirective]);

  // Resume pending cross-route spotlight after Next.js route transition
  useEffect(() => {
    try {
      const raw = window.sessionStorage.getItem(PENDING_SPOTLIGHT_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as VisualSpotlightDirective;
      if ((parsed.route || "/") === (pathname || "/")) {
        window.sessionStorage.removeItem(PENDING_SPOTLIGHT_KEY);
        activateOnCurrentPage(parsed);
      }
    } catch {
      // ignore
    }
  }, [activateOnCurrentPage, pathname]);

  // Continuous 60fps bounding-box tracker on scroll / resize / animation
  useEffect(() => {
    if (!active) {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      return;
    }

    const syncGeometry = () => {
      setViewport({ w: window.innerWidth, h: window.innerHeight });
      const el = findVisibleTarget(active.target_id);
      if (el) {
        const r = el.getBoundingClientRect();
        if (r.width > 4 && r.height > 4) {
          const pad = 6;
          setRect({
            top: Math.max(4, r.top - pad),
            left: Math.max(4, r.left - pad),
            width: Math.min(window.innerWidth - 8, r.width + pad * 2),
            height: Math.min(window.innerHeight - 8, r.height + pad * 2),
          });
        }
      }
      rafRef.current = window.requestAnimationFrame(syncGeometry);
    };

    rafRef.current = window.requestAnimationFrame(syncGeometry);
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable
      ) {
        return;
      }
      if (e.key === "Escape") setActive(null);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [active, findVisibleTarget]);

  if (!active) return null;

  const cardWidth = Math.min(360, viewport.w - 24);
  const placeBelow = rect ? rect.top + rect.height + 180 < viewport.h : false;
  const cardTop = rect
    ? placeBelow
      ? Math.min(viewport.h - 210, rect.top + rect.height + 14)
      : Math.max(44, rect.top - 148)
    : Math.max(64, viewport.h * 0.2);
  const cardLeft = rect
    ? Math.max(12, Math.min(viewport.w - cardWidth - 12, rect.left + rect.width / 2 - cardWidth / 2))
    : Math.max(12, (viewport.w - cardWidth) / 2);

  return (
    <div
      data-testid="visual-spotlight-overlay"
      data-spotlight-target={active.target_id}
      className="fixed inset-0 z-[90] pointer-events-none select-none"
    >
      {/* Dimmed SVG Backdrop with Rounded Cutout */}
      <svg className="fixed inset-0 w-full h-full pointer-events-none" aria-hidden="true">
        <defs>
          <mask id="qe-spotlight-cutout">
            <rect x="0" y="0" width="100%" height="100%" fill="white" />
            {rect && (
              <rect
                x={rect.left}
                y={rect.top}
                width={rect.width}
                height={rect.height}
                rx="12"
                ry="12"
                fill="black"
              />
            )}
          </mask>
        </defs>
        <rect
          x="0"
          y="0"
          width="100%"
          height="100%"
          fill="rgba(5, 8, 14, 0.72)"
          mask="url(#qe-spotlight-cutout)"
        />
      </svg>

      {/* Pulsing #D4A84B Gold Target Halo */}
      {rect && (
        <div
          data-testid="spotlight-halo-box"
          style={{
            top: `${rect.top}px`,
            left: `${rect.left}px`,
            width: `${rect.width}px`,
            height: `${rect.height}px`,
          }}
          className="fixed rounded-xl border-2 border-[#D4A84B] shadow-[0_0_0_4px_rgba(212,168,75,0.28),0_0_32px_rgba(212,168,75,0.65)] animate-pulse pointer-events-none transition-all duration-75"
        />
      )}

      {/* Floating Turkish Coachmark Callout Card */}
      <div
        data-testid="spotlight-coachmark-card"
        style={{
          top: `${cardTop}px`,
          left: `${cardLeft}px`,
          width: `${cardWidth}px`,
        }}
        className="fixed pointer-events-auto rounded-2xl bg-[#0F141C] border-2 border-[#D4A84B] shadow-[0_18px_48px_rgba(0,0,0,0.85)] p-3.5 space-y-2.5 text-xs"
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span className="w-6 h-6 rounded-lg bg-gold/20 border border-gold/50 flex items-center justify-center shrink-0">
              <MapPin className="w-3.5 h-3.5 text-gold" />
            </span>
            <div className="min-w-0">
              <div className="text-[10px] font-mono uppercase tracking-wider text-gold flex items-center gap-1">
                <Sparkles className="w-3 h-3" />
                <span>Quantum Uzman İşareti</span>
              </div>
              <div className="text-xs sm:text-sm font-bold text-ink truncate">{active.title_tr}</div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setActive(null)}
            className="p-1 rounded-lg hover:bg-[#182232] text-muted hover:text-ink shrink-0"
            aria-label="İşareti Kapat"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <p className="text-xs text-ink/90 leading-relaxed">{active.reason_tr}</p>

        <div className="flex items-center justify-between gap-2 pt-0.5">
          <button
            type="button"
            data-testid="spotlight-return-specialist-btn"
            onClick={() => {
              setActive(null);
              openQuantumSpecialist();
            }}
            className="h-8 px-3 rounded-xl bg-[#162030] hover:bg-[#1E2C42] border border-gold/45 text-gold text-xs font-semibold inline-flex items-center gap-1.5 shrink-0"
          >
            <MessageSquare className="w-3.5 h-3.5" />
            <span>💬 Uzmana Dön</span>
          </button>
          <button
            type="button"
            data-testid="spotlight-dismiss-btn"
            onClick={() => setActive(null)}
            className="h-8 px-3.5 rounded-xl bg-gold hover:bg-gold/90 text-canvas text-xs font-bold shrink-0"
          >
            Anladım
          </button>
        </div>
      </div>
    </div>
  );
}
