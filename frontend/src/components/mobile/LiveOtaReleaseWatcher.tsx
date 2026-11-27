"use client";

import { useEffect, useRef, useState } from "react";
import { Sparkles } from "lucide-react";
import { getApiBase } from "@/lib/api";

function isUserActivelyEditingModal(): boolean {
  if (typeof document === "undefined") return false;
  const active = document.activeElement;
  if (
    active instanceof HTMLInputElement ||
    active instanceof HTMLTextAreaElement ||
    active instanceof HTMLSelectElement
  ) {
    return true;
  }
  if (document.querySelector('[data-testid="personal-mobile-action-sheet"]')) {
    return true;
  }
  return false;
}

export function LiveOtaReleaseWatcher() {
  const baselineShaRef = useRef<string | null>(null);
  const refreshScheduledRef = useRef(false);
  const [bannerVisible, setBannerVisible] = useState(false);

  useEffect(() => {
    let alive = true;

    const checkRelease = async () => {
      if (!alive || refreshScheduledRef.current) return;
      try {
        const res = await fetch(`${getApiBase()}/api/health`, {
          method: "GET",
          cache: "no-store",
        });
        if (!res.ok) return;
        const body = (await res.json()) as {
          release_sha?: string;
          required_native_core_version?: number;
        };
        if (typeof body.required_native_core_version === "number") {
          window.dispatchEvent(
            new CustomEvent("qe:server-core-version", {
              detail: { requiredCoreVersion: body.required_native_core_version },
            })
          );
        }
        const sha = (body.release_sha || "").trim();
        if (!sha) return;

        if (!baselineShaRef.current) {
          baselineShaRef.current = sha;
          return;
        }

        if (sha !== baselineShaRef.current) {
          refreshScheduledRef.current = true;
          setBannerVisible(true);
          const attemptReload = () => {
            if (!alive) return;
            if (isUserActivelyEditingModal()) {
              window.setTimeout(attemptReload, 4000);
              return;
            }
            window.location.reload();
          };
          window.setTimeout(attemptReload, 2000);
        }
      } catch {
        // ignore transient offline state
      }
    };

    void checkRelease();
    const timer = window.setInterval(() => void checkRelease(), 25000);
    const onVisible = () => {
      if (document.visibilityState === "visible") {
        void checkRelease();
      }
    };
    document.addEventListener("visibilitychange", onVisible);

    return () => {
      alive = false;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, []);

  if (!bannerVisible) return null;

  return (
    <div
      data-testid="live-ota-update-pill"
      className="fixed top-3 left-1/2 -translate-x-1/2 z-[95] px-3.5 py-2 rounded-full bg-[#0D131F]/95 border border-gold/70 text-gold text-xs font-semibold shadow-[0_0_24px_rgba(212,168,75,0.35)] inline-flex items-center gap-1.5 whitespace-nowrap pointer-events-none"
    >
      <Sparkles className="w-3.5 h-3.5 animate-pulse" />
      <span>✨ Yeni güncelleme yüklendi — Arayüz yenileniyor</span>
    </div>
  );
}
