"use client";

import { useEffect, useState } from "react";
import { ShieldAlert, ShieldCheck, Wifi, WifiOff, Zap } from "lucide-react";
import { formatBroker, formatFeedBadge } from "@/lib/i18n";
import { useTerminalStore } from "@/store/useTerminalStore";

export function TopBar() {
  const {
    wsConnected,
    wsLatencyMs,
    feedStatus,
    execution,
    selectedSymbol,
    instruments,
    lastSignalHeartbeatMs,
    locale,
    setLocale,
    updateGuardrails,
    setActiveTab,
  } = useTerminalStore();

  const [nowMs, setNowMs] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNowMs(Date.now()), 500);
    return () => clearInterval(timer);
  }, []);

  const isTr = locale === "tr";
  const activeInst = instruments.find((i) => i.symbol === selectedSymbol);
  const groups = feedStatus?.groups ?? [];
  const equity = execution?.balance?.equity ?? 100000;
  const dailyPnl = execution?.balance?.daily_pnl ?? 0;
  const guardrails = execution?.guardrails;
  const killSwitch = guardrails?.kill_switch_active ?? false;
  const ageSec = Math.max(0.1, (nowMs - lastSignalHeartbeatMs) / 1000);

  const toggleKillSwitch = () => {
    if (!guardrails) return;
    void updateGuardrails({ ...guardrails, kill_switch_active: !killSwitch });
  };

  return (
    <header className="h-11 bg-panel border-b border-hairline px-3 flex items-center justify-between gap-4 select-none shrink-0">
      <div className="flex items-center gap-3 min-w-0">
        <div className="flex items-center gap-2">
          <div className="w-6 h-6 rounded bg-gold/15 border border-gold/40 flex items-center justify-center">
            <Zap className="w-3.5 h-3.5 text-gold" />
          </div>
          <span className="font-semibold tracking-tight text-sm text-ink">QUANTUM EDGE</span>
          <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-elevated border border-hairline text-muted">
            v1.0
          </span>
        </div>

        <div className="h-4 w-px bg-hairline hidden sm:block" />

        {activeInst && (
          <div className="hidden md:flex items-center gap-2.5 text-xs">
            <span className="font-mono font-semibold text-ink">{activeInst.symbol}</span>
            <span className="text-muted truncate max-w-[180px]">{activeInst.engine_label}</span>
            {activeInst.tick?.dxy_proxy != null && (
              <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-elevated border border-hairline text-muted tabular-nums">
                DXY {activeInst.tick.dxy_proxy.toFixed(2)}
              </span>
            )}
          </div>
        )}
      </div>

      <div className="flex items-center gap-2">
        {groups.length > 0 && (
          <div className="hidden xl:flex items-center gap-1.5">
            {groups.map((g) => (
              <span
                key={g.key}
                title={`${g.label}: ${g.live} canlı, ${g.delayed} gecikmeli, ${g.stale} kapalı, ${g.disconnected} bağlı değil`}
                className={`h-7 px-2 rounded border text-[10px] font-mono flex items-center gap-1.5 ${
                  g.state === "LIVE"
                    ? "bg-long/10 border-long/40 text-long"
                    : g.state === "DELAYED" || g.state === "STALE"
                      ? "bg-gold/10 border-gold/40 text-gold"
                      : "bg-short/15 border-short/40 text-short"
                }`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    g.state === "LIVE"
                      ? "bg-long"
                      : g.state === "DELAYED" || g.state === "STALE"
                        ? "bg-gold"
                        : "bg-short"
                  }`}
                />
                <span>{formatFeedBadge(g.badge, locale)}</span>
              </span>
            ))}
          </div>
        )}

        {/* Zero-Click Live Autonomous Scan Pulse Indicator */}
        <div
          className="h-7 px-2.5 rounded bg-long/10 border border-long/40 text-[11px] font-mono flex items-center gap-1.5 shadow-[0_0_16px_-6px_rgba(0,200,150,0.65)]"
          title={
            isTr
              ? "Otonom arka plan motoru 1.8 sn aralıklarla kesintisiz tarama yapar"
              : "Autonomous background engine continuously scans every 1.8s"
          }
        >
          <span className="w-2 h-2 rounded-full bg-long animate-pulse motion-reduce:animate-none" />
          <span className="text-long font-bold">
            {isTr ? "CANLI TARAMA AKTİF" : "LIVE AUTO-SCAN"}
          </span>
          <span className="hidden lg:inline text-muted tabular-nums">
            · {isTr ? `Son güncelleme: ${ageSec.toFixed(1)}sn` : `${ageSec.toFixed(1)}s ago`}
          </span>
        </div>

        <button
          onClick={() => setActiveTab("execution")}
          className="hidden sm:flex h-7 px-2.5 rounded bg-elevated border border-hairline items-center gap-2 text-xs hover:border-muted/50 transition-colors"
        >
          <span className="text-muted">{isTr ? "Varlık" : "Equity"}</span>
          <span className="font-mono font-semibold tabular-nums text-ink">
            ${equity.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
          </span>
          <span className={`font-mono tabular-nums ${dailyPnl >= 0 ? "text-long" : "text-short"}`}>
            {dailyPnl >= 0 ? "+" : ""}
            {dailyPnl.toFixed(2)}
          </span>
        </button>

        <div
          className="h-7 px-2 rounded bg-elevated border border-hairline flex items-center gap-1.5 text-[11px] font-mono tabular-nums"
          title={isTr ? "Canlı WebSocket akış durumu ve gecikme" : "Live WebSocket stream status & latency"}
        >
          {wsConnected ? (
            <>
              <Wifi className="w-3 h-3 text-long" />
              <span className="text-long">{isTr ? "Bağlı" : "Connected"}</span>
              <span className="text-muted">{wsLatencyMs}ms</span>
            </>
          ) : (
            <>
              <WifiOff className="w-3 h-3 text-short" />
              <span className="text-short">{isTr ? "Bağlı Değil" : "Disconnected"}</span>
            </>
          )}
        </div>

        <button
          onClick={() => void setLocale(isTr ? "en" : "tr")}
          className="h-7 px-2 rounded bg-elevated border border-hairline text-[11px] font-mono text-gold hover:bg-hairline/70"
          title={isTr ? "Dili değiştir (TR / EN)" : "Switch language (TR / EN)"}
        >
          {locale.toUpperCase()}
        </button>

        <button
          onClick={toggleKillSwitch}
          className={`h-7 px-2.5 rounded border text-xs font-medium flex items-center gap-1.5 transition-colors ${
            killSwitch
              ? "bg-short/20 border-short text-short"
              : "bg-elevated border-hairline text-muted hover:text-ink"
          }`}
          title={isTr ? "Acil Durdur (Master Kill Switch)" : "Emergency Master Kill Switch"}
        >
          {killSwitch ? (
            <>
              <ShieldAlert className="w-3.5 h-3.5" />
              <span>{isTr ? "ACİL DURDUR" : "KILLED"}</span>
            </>
          ) : (
            <>
              <ShieldCheck className="w-3.5 h-3.5 text-long" />
              <span className="hidden lg:inline">
                {isTr
                  ? `${formatBroker(guardrails?.active_broker ?? "PAPER", locale)} (Hazır)`
                  : `Armed (${guardrails?.active_broker ?? "PAPER"})`}
              </span>
            </>
          )}
        </button>
      </div>
    </header>
  );
}
