"use client";

import { useEffect, useState } from "react";
import { QuantumSpecialistDock } from "@/components/assistant/QuantumSpecialistDock";
import { SpotlightOverlay } from "@/components/assistant/SpotlightOverlay";
import { AndroidSafeAreaGuard } from "@/components/mobile/AndroidSafeAreaGuard";
import { LiveOtaReleaseWatcher } from "@/components/mobile/LiveOtaReleaseWatcher";
import { MobileAppSettingsSheet } from "@/components/mobile/MobileAppSettingsSheet";
import { useTerminalStore } from "@/store/useTerminalStore";

export function GlobalSpecialistRoot() {
  const proSymbol = useTerminalStore((s) => s.selectedSymbol);
  const proTf = useTerminalStore((s) => s.timeframe);
  const proTab = useTerminalStore((s) => s.activeTab);

  const [personalCtx, setPersonalCtx] = useState<{ symbol: string; timeframe: string } | null>(null);

  useEffect(() => {
    const onPersonalCtx = (ev: Event) => {
      const custom = ev as CustomEvent<{ symbol: string; timeframe: string }>;
      if (custom.detail) setPersonalCtx(custom.detail);
    };
    window.addEventListener("qe:personal-context", onPersonalCtx);
    return () => window.removeEventListener("qe:personal-context", onPersonalCtx);
  }, []);

  const sym = personalCtx?.symbol || proSymbol || "XAUUSD";
  const tf = personalCtx?.timeframe || proTf || "15m";

  return (
    <>
      <AndroidSafeAreaGuard />
      <LiveOtaReleaseWatcher />
      <QuantumSpecialistDock activeSymbol={sym} activeTimeframe={tf} activeTab={proTab} />
      <MobileAppSettingsSheet />
      <SpotlightOverlay />
    </>
  );
}
