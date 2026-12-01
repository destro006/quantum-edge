"use client";

import { useEffect, useState } from "react";
import { getApiBase } from "@/lib/api";

/**
 * Global warning strip shown while the backend runs in signal OBSERVATION MODE
 * (`signals_observation_mode` in `/api/health`): signals stay visible, but they have no proven
 * fee-aware edge and no automatic notification is sent.
 */
export function ObservationModeBanner() {
  const [warning, setWarning] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const res = await fetch(`${getApiBase()}/api/health`, { cache: "no-store" });
        if (!res.ok) return;
        const body = (await res.json()) as {
          signals_observation_mode?: boolean;
          signals_edge_warning_tr?: string | null;
        };
        if (!alive) return;
        setWarning(body.signals_observation_mode ? body.signals_edge_warning_tr || "⚠️ GÖZLEM MODU" : null);
      } catch {
        /* health unreachable: keep the last known state */
      }
    };
    void load();
    const id = window.setInterval(load, 5 * 60 * 1000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, []);

  if (!warning) return null;
  return (
    <div
      role="status"
      data-testid="observation-mode-banner"
      className="sticky top-0 z-[60] w-full border-b border-amber-500/40 bg-amber-950/90 px-4 py-1.5 text-center text-[11px] leading-snug text-amber-200 backdrop-blur"
    >
      {warning}
    </div>
  );
}
