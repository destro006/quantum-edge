"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Gem, ShieldAlert, ShieldCheck, Wifi, WifiOff, Zap } from "lucide-react";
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

  const [mounted, setMounted] = useState(false);
  const [nowMs, setNowMs] = useState<number>(0);
  useEffect(() => {
    setMounted(true);
    setNowMs(Date.now());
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
  const ageSec = mounted && nowMs > 0 && lastSignalHeartbeatMs > 0 ? Math.max(0.1, (nowMs - lastSignalHeartbeatMs) / 1000) : 0.1;

  const toggleKillSwitch = () => {
    if (!guardrails) return;
    void updateGuardrails({ ...guardrails, kill_switch_active: !killSwitch });
  };

  return (
    <header className="h-11 bg-panel border-b border-hairline px-2 sm:px-3 flex flex-nowrap items-center justify-between gap-2 select-none shrink-0 overflow-hidden">
      <div className="flex flex-nowrap items-center gap-1.5 sm:gap-2 shrink-0 overflow-hidden">
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="w-6 h-6 rounded bg-gold/15 border border-gold/40 flex items-center justify-center shrink-0">
            <Zap className="w-3.5 h-3.5 text-gold" />
          </div>
          <span className="font-semibold tracking-tight text-[11px] sm:text-sm text-ink whitespace-nowrap">
            <span className="sm:hidden">QUANTUM</span>
            <span className="hidden sm:inline">QUANTUM EDGE</span>
          </span>
          <span className="hidden 2xl:inline text-[11px] font-mono px-1.5 py-0.5 rounded bg-elevated border border-hairline text-muted shrink-0">
            v1.0
          </span>
        </div>

        <div className="h-4 w-px bg-hairline hidden lg:block shrink-0" />

        {activeInst && (
          <div className="hidden lg:flex items-center gap-2 text-xs shrink-0">
            <span className="font-mono font-semibold text-ink whitespace-nowrap">{activeInst.symbol}</span>
            <span className="hidden 2xl:inline text-muted truncate max-w-[150px]">{activeInst.engine_label}</span>
            {activeInst.tick?.price !== undefined && (
              <span className="font-mono text-xs tabular-nums text-gold whitespace-nowrap">
                {activeInst.tick.price.toFixed(activeInst.decimals)}
              </span>
            )}
          </div>
        )}
      </div>

      <div className="flex flex-nowrap items-center justify-end gap-1 sm:gap-1.5 min-w-0 flex-1 overflow-hidden">
        {/* Pro vs Personal Workspace Switcher */}
        <nav
          aria-label={isTr ? "Çalışma Alanı Seçimi" : "Workspace Switcher"}
          className="h-7 p-0.5 rounded bg-canvas border border-hairline flex items-center gap-0.5 shrink-0 text-[10px] sm:text-[11px] font-medium"
        >
          <span className="px-1.5 sm:px-2 py-0.5 rounded bg-elevated border border-gold/40 text-gold inline-flex items-center gap-1 whitespace-nowrap">
            <Zap className="w-3 h-3 shrink-0" />
            <span className="sm:hidden">Pro</span>
            <span className="hidden sm:inline">{isTr ? "Pro Sistem" : "Pro"}</span>
          </span>
          <Link
            href="/ozel"
            className="px-1.5 sm:px-2 py-0.5 rounded text-muted hover:text-ink hover:bg-elevated/60 inline-flex items-center gap-1 whitespace-nowrap transition-colors"
          >
            <Gem className="w-3 h-3 text-long shrink-0" />
            <span className="sm:hidden">{isTr ? "Kişisel" : "Personal"}</span>
            <span className="hidden sm:inline">{isTr ? "Kişisel Alan" : "Personal"}</span>
          </Link>
        </nav>

        {groups.length > 0 && (
          <div className="hidden 2xl:flex items-center gap-1.5 shrink-0">
            {groups.map((g) => (
              <span
                key={g.key}
                title={`${g.label}: ${g.live} canlı, ${g.delayed} gecikmeli, ${g.stale} kapalı, ${g.disconnected} bağlı değil`}
                className={`h-7 px-2 rounded border text-[10px] font-mono flex items-center gap-1.5 whitespace-nowrap ${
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

        {/* Compact Non-Colliding Live Pulse */}
        <div
          className="h-7 px-2 rounded bg-long/10 border border-long/40 text-[10px] sm:text-[11px] font-mono flex items-center gap-1.5 shrink-0 whitespace-nowrap"
          title={
            isTr
              ? "Otonom arka plan motoru 1.8 sn aralıklarla kesintisiz tarama yapar"
              : "Autonomous background engine continuously scans every 1.8s"
          }
        >
          <span className="w-2 h-2 rounded-full bg-long animate-pulse motion-reduce:animate-none shrink-0" />
          <span className="text-long font-bold hidden xl:inline">
            {isTr ? "CANLI TARAMA AKTİF" : "LIVE AUTO-SCAN"}
          </span>
          <span className="text-long font-bold xl:hidden">{isTr ? "CANLI" : "LIVE"}</span>
          <span className="hidden xl:inline text-muted tabular-nums">
            · {isTr ? `Son: ${ageSec.toFixed(1)}sn` : `${ageSec.toFixed(1)}s`}
          </span>
          <span className="xl:hidden text-muted tabular-nums hidden sm:inline">• {wsLatencyMs}ms</span>
        </div>

        <button
          onClick={() => setActiveTab("execution")}
          className="hidden sm:flex h-7 px-2 rounded bg-elevated border border-hairline items-center gap-1.5 text-xs hover:border-muted/50 transition-colors shrink-0 whitespace-nowrap"
        >
          <span className="hidden xl:inline text-muted">{isTr ? "Varlık" : "Equity"}</span>
          <span className="font-mono font-semibold tabular-nums text-ink">
            ${equity.toLocaleString("en-US", { minimumFractionDigits: 0, maximumFractionDigits: 0 })}
          </span>
          <span className={`hidden lg:inline font-mono tabular-nums ${dailyPnl >= 0 ? "text-long" : "text-short"}`}>
            {dailyPnl >= 0 ? "+" : ""}
            {dailyPnl.toFixed(0)}
          </span>
        </button>

        <div
          className="hidden xl:flex h-7 px-2 rounded bg-elevated border border-hairline items-center gap-1.5 text-[11px] font-mono tabular-nums shrink-0 whitespace-nowrap"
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
          className="h-7 px-2 rounded bg-elevated border border-hairline text-[11px] font-mono text-gold hover:bg-hairline/70 shrink-0 whitespace-nowrap"
          title={isTr ? "Dili değiştir (TR / EN)" : "Switch language (TR / EN)"}
        >
          {locale.toUpperCase()}
        </button>

        <button
          onClick={toggleKillSwitch}
          className={`hidden sm:flex h-7 px-2 rounded border text-xs font-medium items-center gap-1 transition-colors shrink-0 whitespace-nowrap ${
            killSwitch
              ? "bg-short/20 border-short text-short"
              : "bg-elevated border-hairline text-muted hover:text-ink"
          }`}
          title={isTr ? "Acil Durdur (Master Kill Switch)" : "Emergency Master Kill Switch"}
        >
          {killSwitch ? (
            <>
              <ShieldAlert className="w-3.5 h-3.5" />
              <span className="hidden lg:inline">{isTr ? "ACİL DURDUR" : "KILLED"}</span>
            </>
          ) : (
            <>
              <ShieldCheck className="w-3.5 h-3.5 text-long" />
              <span className="hidden xl:inline">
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
