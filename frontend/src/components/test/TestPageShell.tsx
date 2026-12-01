"use client";

import { useEffect, useState } from "react";
import { SimpleAutoTraderView } from "@/components/test/SimpleAutoTraderView";
import { TestSimulationWorkspaceView } from "@/components/test/TestSimulationWorkspaceView";

const KEY = "qe:test-view";

/** Test page opens on the simple autonomous-trader view; the full workspace stays one click away. */
export function TestPageShell() {
  const [advanced, setAdvanced] = useState(false);

  useEffect(() => {
    try {
      setAdvanced(window.localStorage.getItem(KEY) === "advanced");
    } catch {
      /* storage unavailable: default to the simple view */
    }
  }, []);

  const choose = (adv: boolean) => {
    setAdvanced(adv);
    try {
      window.localStorage.setItem(KEY, adv ? "advanced" : "simple");
    } catch {
      /* ignore */
    }
  };

  if (!advanced) return <SimpleAutoTraderView onOpenAdvanced={() => choose(true)} />;
  return (
    <div>
      <div className="flex justify-center border-b border-hairline bg-canvas py-1.5">
        <button type="button" onClick={() => choose(false)} className="rounded-lg px-3 py-1 text-xs text-gold hover:bg-elevated">
          ← Sade görünüme dön
        </button>
      </div>
      <TestSimulationWorkspaceView />
    </div>
  );
}
