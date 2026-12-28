"use client";

import { useEffect } from "react";

const ROOT_CHUNK_RELOAD_GUARD_KEY = "qe:root-chunk-reload-ts";

function isDynamicChunkLoadError(err: Error & { digest?: string }): boolean {
  const name = String(err?.name || "");
  const msg = String(err?.message || "");
  return (
    name === "ChunkLoadError" ||
    msg.includes("Loading chunk") ||
    msg.includes("Failed to fetch dynamically imported module") ||
    msg.includes("Importing a module script failed")
  );
}

function clearCorruptedViewCaches(): void {
  if (typeof window === "undefined") return;
  try {
    const lsKeysToRemove: string[] = [];
    for (let i = 0; i < window.localStorage.length; i += 1) {
      const k = window.localStorage.key(i);
      if (!k) continue;
      // Preserve auth token & account credentials; clear only transient candle/chart view caches
      if (
        k.startsWith("qe_candles") ||
        k.startsWith("qe:candles") ||
        k.startsWith("qe:personal-last-view") ||
        k.startsWith("qe:personal-view-prefs") ||
        k.startsWith("qe:chart-")
      ) {
        lsKeysToRemove.push(k);
      }
    }
    for (const k of lsKeysToRemove) {
      window.localStorage.removeItem(k);
    }
  } catch {
    // ignore storage access errors
  }
}

export default function GlobalAppErrorBoundary({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    if (typeof window === "undefined") return;
    if (isDynamicChunkLoadError(error)) {
      try {
        const lastReload = Number(window.sessionStorage.getItem(ROOT_CHUNK_RELOAD_GUARD_KEY) || "0");
        const now = Date.now();
        if (!Number.isFinite(lastReload) || now - lastReload > 15_000) {
          window.sessionStorage.setItem(ROOT_CHUNK_RELOAD_GUARD_KEY, String(now));
          window.location.reload();
        }
      } catch {
        // ignore sessionStorage restrictions
      }
    }
  }, [error]);

  const handleRepairAndOpen = () => {
    clearCorruptedViewCaches();
    try {
      reset();
    } catch {
      if (typeof window !== "undefined") {
        window.location.reload();
      }
    }
  };

  return (
    <div
      data-testid="app-error-recovery-card"
      className="min-h-dvh w-full bg-[#080B0F] text-[#E6EDF3] flex items-center justify-center p-4"
    >
      <div className="w-full max-w-md rounded-2xl bg-[#0F141C] border border-[#D4A84B]/45 shadow-2xl p-6 space-y-4">
        <div className="flex items-center gap-2.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[#D4A84B] animate-pulse" />
          <h1 className="text-base font-bold text-[#D4A84B]">
            Kişisel Alan Görünümü Yenileniyor
          </h1>
        </div>
        <p className="text-xs text-[#8B98A9] leading-relaxed">
          Uygulama güncellemesi veya geçici görünüm önbelleği nedeniyle ekran yeniden yükleniyor.
          Hesap oturumunuz güvenle korunur.
        </p>
        <div className="flex flex-wrap items-center gap-2 pt-1">
          <button
            type="button"
            data-testid="app-repair-cache-btn"
            onClick={handleRepairAndOpen}
            className="flex-1 h-10 px-4 rounded-xl bg-[#D4A84B] hover:bg-[#D4A84B]/90 text-[#080B0F] text-xs font-extrabold transition-colors"
          >
            Önbelleği Onar ve Aç
          </button>
          <button
            type="button"
            onClick={() => {
              if (typeof window !== "undefined") window.location.reload();
            }}
            className="h-10 px-3.5 rounded-xl bg-[#141C28] hover:bg-[#1B2636] border border-[#253247] text-xs font-semibold text-[#E6EDF3]"
          >
            Sayfayı Yenile
          </button>
        </div>
      </div>
    </div>
  );
}
