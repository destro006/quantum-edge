"use client";

import { AdminOnly, useAuth } from "@/components/auth/AuthProvider";
import { InlineAiAuthGate } from "@/components/auth/InlineAiAuthGate";
import { useState } from "react";
import { useRouter } from "next/navigation";
import {
  Activity,
  AlertTriangle,
  Bot,
  Brain,
  ChevronDown,
  ChevronUp,
  FlaskConical,
  Pause,
  Play,
  PlugZap,
  Power,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Zap,
} from "lucide-react";
import {
  autopilotApi,
  openRightSideAiAutopilotTab,
  useAutopilotState,
  type AIAutopilotConfig,
  type AutopilotPreset,
  type AutopilotScope,
  type AutopilotUniverseMode,
} from "@/lib/autopilotApi";
import { LocaleNumberInput } from "@/lib/num";
import { AiIntegrityBadge } from "@/components/AiIntegrityBadge";
import { useEngineVersion } from "@/lib/version";

const CANONICAL_17_SYMBOLS = [
  "BTC/USDT",
  "ETH/USDT",
  "SOL/USDT",
  "BNB/USDT",
  "XRP/USDT",
  "DOGE/USDT",
  "XAUUSD",
  "XAGUSD",
  "EURUSD",
  "GBPUSD",
  "USDJPY",
  "GBPJPY",
  "AUDUSD",
  "USDCAD",
  "EURJPY",
  "NAS100",
  "US30",
];

function fmtShortClock(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString("tr-TR", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return "";
  }
}

/* ========================================================================= */
/* 1. TOP-BAR MASTER `🤖 AI OTOPİLOT` QUICK PILL BUTTON                      */
/* ========================================================================= */

function MemberAutopilotMasterButton({
  scope,
  symbol = "XAUUSD",
  timeframe = "5m",
  compact = false,
  onOpenDock,
}: {
  scope: AutopilotScope;
  symbol?: string;
  timeframe?: string;
  compact?: boolean;
  onOpenDock?: () => void;
}) {
  const { version: engineVersion } = useEngineVersion();
  const { state, busy, toggleMaster } = useAutopilotState(scope);
  const isOn = Boolean(state?.config?.enabled && state?.status !== "NEEDS_BROKER");
  const openCnt = state?.runtime?.open_ai_count ?? 0;
  const maxPos = state?.config?.max_concurrent_positions ?? 3;
  const dailyPnl = state?.runtime?.daily_total_pnl_usd ?? 0;
  const pnlStr = `${dailyPnl >= 0 ? "+" : ""}$${dailyPnl.toFixed(2)}`;

  const handlePrimaryClick = () => {
    openRightSideAiAutopilotTab(scope);
    onOpenDock?.();
    if (!isOn && scope === "TEST" && !busy) {
      void toggleMaster(true);
    }
  };

  const handleQuickPower = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (busy) return;
    if (!isOn && scope !== "TEST" && !state?.broker_ready) {
      openRightSideAiAutopilotTab(scope);
      onOpenDock?.();
      void toggleMaster(true);
      return;
    }
    void toggleMaster(!isOn);
  };

  return (
    <div
      data-testid={`master-ai-autopilot-pill-${scope.toLowerCase()}`}
      onClick={handlePrimaryClick}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") handlePrimaryClick();
      }}
      title={
        isOn
          ? `🤖 AI Otopilot AKTİF (${openCnt}/${maxPos} açık · Günlük ${pnlStr}) — Ayarlar için tıklayın`
          : `🤖 AI Otopilot: Kurumsal Beyin ${engineVersion} (Orderflow + SMC + Meta-Label) ile tam otonom işlem & sağ kontrol panelini aç`
      }
      data-symbol={symbol}
      data-tf={timeframe}
      className={`h-8 px-2.5 py-1 rounded-lg border text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer select-none whitespace-nowrap transition-all shrink-0 ${
        isOn
          ? "bg-emerald-500/20 border-emerald-400/80 text-emerald-200 shadow-[0_0_12px_rgba(16,185,129,0.24)]"
          : "bg-[#111824] hover:bg-[#162032] border-[#38BDF8]/55 text-[#38BDF8]"
      }`}
    >
      {isOn ? (
        <>
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse motion-reduce:animate-none shrink-0" />
          <Bot className="w-3.5 h-3.5 text-emerald-300 shrink-0" />
          {compact ? (
            <span className="font-mono font-bold text-[11px] sm:text-xs">
              Otopilot AKTİF ({openCnt}/{maxPos})
            </span>
          ) : (
            <span className="font-mono font-bold text-[11px] sm:text-xs">
              Otopilot AKTİF ({openCnt}/{maxPos}
              <span className="hidden 2xl:inline">
                {" "}
                · <span className={dailyPnl >= 0 ? "text-emerald-300" : "text-short"}>{pnlStr}</span>
              </span>
              )
            </span>
          )}
        </>
      ) : (
        <>
          <Bot className="w-3.5 h-3.5 text-[#38BDF8] shrink-0" />
          <span className="text-[11px] sm:text-xs">
            {compact ? "AI Otopilot" : "AI Otopilot"}
          </span>
        </>
      )}

      <button
        type="button"
        data-testid={`master-ai-autopilot-power-${scope.toLowerCase()}`}
        onClick={handleQuickPower}
        title={isOn ? "AI Otopilotu Durdur" : "AI Otopilotu Hemen Başlat"}
        className={`ml-0.5 h-5 w-5 rounded flex items-center justify-center border transition-colors ${
          isOn
            ? "bg-emerald-400/25 border-emerald-300/60 text-emerald-100 hover:bg-short/30 hover:border-short"
            : "bg-[#38BDF8]/15 border-[#38BDF8]/45 text-[#38BDF8] hover:bg-emerald-500/25 hover:text-emerald-200"
        }`}
      >
        <Power className="w-3 h-3" />
      </button>
    </div>
  );
}

/* ========================================================================= */
/* 2. DEDICATED RIGHT-SIDE `🤖 AI İŞLEM` AUTONOMOUS CONTROL DOCK             */
/* ========================================================================= */

function MemberAIAutopilotDock({
  scope,
  symbol = "XAUUSD",
  timeframe = "5m",
  onConnectBroker,
  onToast,
}: {
  scope: AutopilotScope;
  symbol?: string;
  timeframe?: string;
  onConnectBroker?: () => void;
  onToast?: (msg: string, tone?: "ok" | "err") => void;
}) {
  const router = useRouter();
  const { version: engineVersion } = useEngineVersion();
  const { state, busy, toggleMaster, patchConfig, triggerPanicClose } = useAutopilotState(scope);
  const [confirmRealStart, setConfirmRealStart] = useState(false);
  const [needsBrokerBanner, setNeedsBrokerBanner] = useState<string | null>(null);
  const [openSec, setOpenSec] = useState<Record<string, boolean>>({
    intel: true,
    sizing: true,
    universe: false,
    exits: false,
  });

  const cfg = state?.config;
  const rt = state?.runtime;
  const br = state?.brain_summary;
  const isOn = Boolean(cfg?.enabled && state?.status !== "NEEDS_BROKER");

  const handleMasterToggleClick = async () => {
    if (!cfg) return;
    if (isOn) {
      setConfirmRealStart(false);
      const res = await toggleMaster(false);
      onToast?.(res.config.enabled ? "AI Otopilot aktif" : "⏸️ AI Otopilot durduruldu", "ok");
      return;
    }

    // Real-money confirmation or broker check on PRO & PERSONAL
    if (scope !== "TEST") {
      if (!state?.broker_ready) {
        const res = await toggleMaster(true);
        if (res.status === "NEEDS_BROKER") {
          setNeedsBrokerBanner(
            res.prompt_tr ||
              "🔌 Gerçek para AI Otopilotu için bağlı bir canlı borsa API'si gereklidir."
          );
        }
        return;
      }
      if (!confirmRealStart) {
        setConfirmRealStart(true);
        return;
      }
    }

    setConfirmRealStart(false);
    setNeedsBrokerBanner(null);
    const res = await toggleMaster(true);
    if (res.status === "NEEDS_BROKER") {
      setNeedsBrokerBanner(res.prompt_tr || "🔌 Gerçek borsa bağlantısı gerekli.");
    } else {
      onToast?.(`🟢 🤖 AI Otopilot AKTİF — Kurumsal Beyin ${engineVersion} (Orderflow + Meta-Label) devrede!`, "ok");
    }
  };

  const handleOneClickStartTestAutopilot = async () => {
    try {
      await autopilotApi.toggle("TEST", true);
      router.push(`/test?symbol=${encodeURIComponent(symbol)}&tf=${encodeURIComponent(timeframe)}&autopilot=1`);
    } catch {
      router.push(`/test?symbol=${encodeURIComponent(symbol)}&tf=${encodeURIComponent(timeframe)}&autopilot=1`);
    }
  };

  const handlePanic = async () => {
    const res = await triggerPanicClose();
    onToast?.(
      `🛑 Acil Kapat tamamlandı (${res.closed_count ?? 0} pozisyon kapatıldı, AI Otopilot durduruldu)`,
      "err"
    );
  };

  if (!cfg || !rt) {
    return (
      <div
        data-testid={`ai-autopilot-dock-${scope.toLowerCase()}`}
        className="flex-1 p-4 flex items-center justify-center text-xs text-muted gap-2"
      >
        <Activity className="w-4 h-4 animate-spin text-[#38BDF8]" />
        <span>Kurumsal Beyin {engineVersion} Otopilot yükleniyor...</span>
      </div>
    );
  }

  return (
    <div
      data-testid={`ai-autopilot-dock-${scope.toLowerCase()}`}
      className="flex-1 overflow-y-auto p-2.5 space-y-2.5 text-xs select-none"
    >
      {/* ================================================================= */}
      {/* MASTER CONTROL & TRAINED BRAIN v8 STATUS CARD                     */}
      {/* ================================================================= */}
      <section
        className={`rounded-xl border p-3 space-y-2.5 transition-colors ${
          isOn
            ? "bg-emerald-950/25 border-emerald-400/55"
            : "bg-[#0F141C] border-[#1E2636]"
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-xs font-bold text-ink inline-flex items-center gap-1.5">
              <Bot className={`w-4 h-4 ${isOn ? "text-emerald-400" : "text-[#38BDF8]"}`} />
              <span>🤖 AI İşlem Otopilotu ({scope === "TEST" ? "Test $100" : scope === "PERSONAL" ? "Kişisel" : "Pro"})</span>
            </div>
            <div className="text-[10.5px] text-muted truncate mt-0.5">{state?.broker_label}</div>
          </div>

          <span
            className={`px-2 py-0.5 rounded-full font-mono text-[10px] font-bold border ${
              isOn
                ? "bg-emerald-500/20 border-emerald-400/60 text-emerald-300"
                : state?.status === "NEEDS_BROKER"
                ? "bg-amber-500/15 border-amber-400/50 text-amber-300"
                : "bg-[#080B0F] border-[#243044] text-muted"
            }`}
          >
            {isOn
              ? cfg.pause_new_entries
                ? "YENİ GİRİŞ DURAKLATILDI"
                : "CANLI AKTİF"
              : state?.status === "NEEDS_BROKER"
              ? "BORSA GEREKLİ"
              : "KAPALI"}
          </span>
        </div>

        {/* Trained Brain v9 + Institutional Quant Strip */}
        <div className="pt-0.5">
          <AdminOnly><AiIntegrityBadge compact /></AdminOnly>
        </div>
        {br && (
          <div className="space-y-1.5">
            <div className="p-2 rounded-lg bg-[#080B0F] border border-[#1A2434] grid grid-cols-3 gap-1.5 font-mono text-[10.5px] tabular-nums">
              <div>
                <span className="text-[9.5px] text-muted block font-sans">Kurumsal Beyin</span>
                <strong className="text-[#38BDF8]">{br.brain_generation_label || `v${br.brain_version}`}</strong>{" "}
                <span className="text-emerald-300">({br.ml_samples} örn)</span>
              </div>
              <div>
                <span className="text-[9.5px] text-muted block font-sans">Açık AI Poz.</span>
                <strong className="text-ink">
                  {rt.open_ai_count} / {cfg.max_concurrent_positions}
                </strong>
              </div>
              <div>
                <span className="text-[9.5px] text-muted block font-sans">Günlük K/Z</span>
                <strong className={rt.daily_total_pnl_usd >= 0 ? "text-long" : "text-short"}>
                  {rt.daily_total_pnl_usd >= 0 ? "+" : ""}${rt.daily_total_pnl_usd.toFixed(2)}
                </strong>
              </div>
            </div>

            <div
              data-testid={`autopilot-quant-v9-strip-${scope.toLowerCase()}`}
              className="p-2 rounded-lg bg-[#09111C] border border-[#1E2E45] space-y-1 font-mono text-[10px] tabular-nums"
            >
              <div className="flex items-center justify-between gap-1">
                <span className="text-muted font-sans">📐 Aktif Rejim (Hurst H / ER):</span>
                <strong
                  className={
                    (br.quant_regime ?? rt.quant_v9?.quant_regime) === "NO_TRADE_NOISE_ZONE"
                      ? "text-short"
                      : (br.quant_regime ?? rt.quant_v9?.quant_regime) === "MEAN_REVERSION_RANGE"
                      ? "text-gold"
                      : "text-emerald-300"
                  }
                >
                  {br.quant_regime_tr ?? rt.quant_v9?.quant_regime_tr ?? "Ölçülüyor"}
                  {(() => {
                    const h = br.hurst_proxy ?? rt.quant_v9?.hurst_proxy;
                    const er = br.kaufman_er ?? rt.quant_v9?.kaufman_er;
                    return typeof h === "number" && typeof er === "number" ? ` (H:${h.toFixed(2)} / ER:${er.toFixed(2)})` : "";
                  })()}
                </strong>
              </div>
              <div className="flex items-center justify-between gap-1">
                <span className="text-muted font-sans">🎯 Meta-Label Onay Olasılığı:</span>
                <strong className="text-[#38BDF8]">
                  %{(br.meta_prob_pct ?? rt.quant_v9?.meta_prob_pct ?? 56).toFixed(1)}
                </strong>
              </div>
              <div className="flex items-center justify-between gap-1">
                <span className="text-muted font-sans">💰 Matematiksel Beklenti (EV):</span>
                <strong
                  className={
                    (br.expected_value_r ?? rt.quant_v9?.ev_r ?? 0.24) >= 0.18 ? "text-long" : "text-short"
                  }
                >
                  {(br.expected_value_r ?? rt.quant_v9?.ev_r ?? 0.24) >= 0 ? "+" : ""}
                  {(br.expected_value_r ?? rt.quant_v9?.ev_r ?? 0.24).toFixed(2)}R · Quarter-Kelly{" "}
                  {(br.kelly_mult ?? rt.quant_v9?.kelly_mult ?? 1.0).toFixed(2)}x
                </strong>
              </div>
            </div>
          </div>
        )}

        {/* Real-Money Confirmation Box */}
        {confirmRealStart && scope !== "TEST" && (
          <div className="p-2.5 rounded-lg bg-amber-500/15 border border-amber-400/55 text-amber-100 space-y-2 text-[11px]">
            <div className="font-semibold flex items-center gap-1.5 text-amber-300">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              <span>Gerçek Borsa Otopilot Onayı</span>
            </div>
            <p className="text-[10.5px] leading-snug">
              Bağlı canlı borsa hesabınızda işlem başına <strong>${cfg.stake_usd}</strong> ({cfg.leverage}x) ile otonom
              emir açılacaktır. Onaylıyor musunuz?
            </p>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => void handleMasterToggleClick()}
                className="h-8 rounded-lg bg-emerald-500/25 border border-emerald-400 text-emerald-200 font-bold"
              >
                ✓ Onayla &amp; Başlat
              </button>
              <button
                type="button"
                onClick={() => setConfirmRealStart(false)}
                className="h-8 rounded-lg bg-[#111824] border border-[#243044] text-muted"
              >
                Vazgeç
              </button>
            </div>
          </div>
        )}

        {/* NEEDS_BROKER Prompt on PRO / PERSONAL */}
        {(needsBrokerBanner || state?.status === "NEEDS_BROKER") && scope !== "TEST" && (
          <div
            data-testid="autopilot-needs-broker-prompt"
            className="p-2.5 rounded-xl bg-[#0A101A] border border-gold/55 space-y-2 text-[11px]"
          >
            <p className="text-amber-200 leading-snug">
              {needsBrokerBanner ||
                "🔌 Gerçek para AI Otopilotu için bağlı bir canlı borsa (Binance/Bybit/OKX veya XM MT5) gereklidir."}
            </p>
            <div className="grid grid-cols-1 gap-1.5">
              {onConnectBroker && (
                <button
                  type="button"
                  data-testid="autopilot-connect-broker-btn"
                  onClick={onConnectBroker}
                  className="h-8 px-2.5 rounded-lg bg-gold/20 hover:bg-gold/30 border border-gold/65 text-gold font-bold inline-flex items-center justify-center gap-1.5"
                >
                  <PlugZap className="w-3.5 h-3.5" />
                  <span>🔌 Gerçek Borsa Bağla</span>
                </button>
              )}
              <button
                type="button"
                data-testid="autopilot-start-test-handoff-btn"
                onClick={() => void handleOneClickStartTestAutopilot()}
                className="h-8 px-2.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/65 text-emerald-300 font-bold inline-flex items-center justify-center gap-1.5"
              >
                <FlaskConical className="w-3.5 h-3.5" />
                <span>🧪 Tek Tıkla Test Otopilotunu Başlat ($100)</span>
              </button>
            </div>
          </div>
        )}

        {/* Circuit Breaker Warning */}
        {rt.circuit_breaker_reason && (
          <div className="p-2 rounded-lg bg-short/15 border border-short/50 text-short text-[10.5px] font-medium">
            {rt.circuit_breaker_reason}
          </div>
        )}

        {/* Primary Action Buttons */}
        <button
          type="button"
          data-testid={`autopilot-dock-toggle-btn-${scope.toLowerCase()}`}
          disabled={busy}
          onClick={() => void handleMasterToggleClick()}
          className={`w-full h-10 rounded-xl border font-bold text-xs inline-flex items-center justify-center gap-2 transition-all disabled:opacity-55 ${
            isOn
              ? "bg-short/20 hover:bg-short/30 border-short/65 text-short"
              : "bg-emerald-500/25 hover:bg-emerald-500/35 border-emerald-400 text-emerald-200 shadow-lg shadow-emerald-500/10"
          }`}
        >
          {isOn ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
          <span>{isOn ? "⏸️ AI Otopilotu Durdur" : "🚀 AI Otopilotu Başlat (Beyin v10)"}</span>
        </button>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={busy || !isOn}
            onClick={() => void patchConfig({ pause_new_entries: !cfg.pause_new_entries })}
            className={`h-8 px-2 rounded-lg border text-[10.5px] font-semibold inline-flex items-center justify-center gap-1 disabled:opacity-45 ${
              cfg.pause_new_entries
                ? "bg-amber-500/20 border-amber-400/60 text-amber-200"
                : "bg-[#080B0F] border-[#1E2636] text-ink hover:border-[#2E3D56]"
            }`}
          >
            <ShieldCheck className="w-3.5 h-3.5 text-[#38BDF8]" />
            <span>{cfg.pause_new_entries ? "Girişleri Sürdür" : "Yeni Girişi Duraklat"}</span>
          </button>

          <button
            type="button"
            data-testid={`autopilot-panic-close-btn-${scope.toLowerCase()}`}
            disabled={busy}
            onClick={() => void handlePanic()}
            className="h-8 px-2 rounded-lg bg-short/15 hover:bg-short/25 border border-short/50 text-short text-[10.5px] font-bold inline-flex items-center justify-center gap-1 disabled:opacity-50"
          >
            <ShieldAlert className="w-3.5 h-3.5" />
            <span>🛑 Acil Kapat ({rt.open_ai_count})</span>
          </button>
        </div>
      </section>

      {/* ================================================================= */}
      {/* SECTION 1: ZEKÂ & BEYİN v10 SEÇİCİLİK EŞİKLERİ                    */}
      {/* ================================================================= */}
      <section className="rounded-xl bg-[#0F141C] border border-[#1E2636] overflow-hidden">
        <button
          type="button"
          onClick={() => setOpenSec((s) => ({ ...s, intel: !s.intel }))}
          className="w-full px-3 py-2 flex items-center justify-between font-semibold text-[#38BDF8] bg-[#0B1018]"
        >
          <span className="inline-flex items-center gap-1.5">
            <Brain className="w-3.5 h-3.5 text-emerald-400" />
            <span>1. Beyin {engineVersion} (Orderflow + Meta-Label) &amp; EV Eşikleri</span>
          </span>
          {openSec.intel ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>

        {openSec.intel && (
          <div className="p-2.5 space-y-2.5">
            <div className="grid grid-cols-2 gap-1.5">
              {(
                [
                  ["CONSERVATIVE", "🛡️ Muhafazakâr (72p)"],
                  ["BALANCED", `⚖️ Dengeli (Beyin ${engineVersion})`],
                  ["ACTIVE", "⚡ Aktif (58p)"],
                  ["CUSTOM", "🎛️ Özel Ayar"],
                ] as [AutopilotPreset, string][]
              ).map(([pKey, pLabel]) => (
                <button
                  key={pKey}
                  type="button"
                  onClick={() => void patchConfig({ intelligence_preset: pKey })}
                  className={`h-8 px-2 rounded-lg border text-[10.5px] font-semibold truncate ${
                    cfg.intelligence_preset === pKey
                      ? "bg-[#38BDF8]/20 border-[#38BDF8]/70 text-[#38BDF8]"
                      : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
                  }`}
                >
                  {pLabel}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              <label className="space-y-0.5">
                <span className="text-[10px] text-muted block">Min Skor</span>
                <LocaleNumberInput
                  value={cfg.min_confluence_score}
                  minVal={45}
                  maxVal={90}
                  decimals={0}
                  onValueChange={(v) =>
                    void patchConfig({ intelligence_preset: "CUSTOM", min_confluence_score: v })
                  }
                  className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                />
              </label>

              <label className="space-y-0.5">
                <span className="text-[10px] text-muted block">Min ML %</span>
                <LocaleNumberInput
                  value={cfg.min_ml_win_prob}
                  minVal={45}
                  maxVal={85}
                  decimals={0}
                  onValueChange={(v) =>
                    void patchConfig({ intelligence_preset: "CUSTOM", min_ml_win_prob: v })
                  }
                  className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-emerald-400/40 font-mono text-emerald-300 font-bold"
                />
              </label>

              <label className="space-y-0.5">
                <span className="text-[10px] text-muted block">Min R:R</span>
                <LocaleNumberInput
                  value={cfg.min_net_rr}
                  minVal={1.2}
                  maxVal={3.5}
                  decimals={2}
                  onValueChange={(v) =>
                    void patchConfig({ intelligence_preset: "CUSTOM", min_net_rr: v })
                  }
                  className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-gold"
                />
              </label>
            </div>

            <div className="space-y-1.5 pt-0.5">
              <label className="flex items-center justify-between text-[11px] text-ink cursor-pointer">
                <span>🧠 Öğrenilmiş Kalibrasyon Kalkanı</span>
                <input
                  type="checkbox"
                  checked={cfg.use_brain_calibration_rules}
                  onChange={(e) => void patchConfig({ use_brain_calibration_rules: e.target.checked })}
                />
              </label>
              <label className="flex items-center justify-between text-[11px] text-ink cursor-pointer">
                <span>📰 𝕏 / Makro Haber Şoku Kalkanı</span>
                <input
                  type="checkbox"
                  checked={cfg.use_x_news_shield}
                  onChange={(e) => void patchConfig({ use_x_news_shield: e.target.checked })}
                />
              </label>
            </div>
          </div>
        )}
      </section>

      {/* ================================================================= */}
      {/* SECTION 2: BÜTÇE ($ USD VARSAYILAN), KALDIRAÇ & POZİSYON LİMİTİ   */}
      {/* ================================================================= */}
      <section className="rounded-xl bg-[#0F141C] border border-[#1E2636] overflow-hidden">
        <button
          type="button"
          onClick={() => setOpenSec((s) => ({ ...s, sizing: !s.sizing }))}
          className="w-full px-3 py-2 flex items-center justify-between font-semibold text-gold bg-[#0B1018]"
        >
          <span className="inline-flex items-center gap-1.5">
            <Zap className="w-3.5 h-3.5" />
            <span>2. İşlem Tutarı ($ USD) &amp; Dinamik Kaldıraç</span>
          </span>
          {openSec.sizing ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>

        {openSec.sizing && (
          <div className="p-2.5 space-y-2.5">
            <div className="grid grid-cols-3 gap-1 p-0.5 rounded-lg bg-[#080B0F] border border-[#1E2636]">
              {(
                [
                  ["USD", "💵 $ USD"],
                  ["LOT", "📦 LOT"],
                  ["RISK_PCT", "% RİSK"],
                ] as const
              ).map(([uKey, uLbl]) => (
                <button
                  key={uKey}
                  type="button"
                  onClick={() => void patchConfig({ sizing_unit: uKey })}
                  className={`h-7 rounded-md font-mono text-[10.5px] font-bold ${
                    cfg.sizing_unit === uKey
                      ? "bg-[#151C28] text-gold border border-gold/50"
                      : "text-muted hover:text-ink"
                  }`}
                >
                  {uLbl}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-2 gap-2">
              {cfg.sizing_unit === "USD" ? (
                <>
                  <label className="space-y-0.5">
                    <span className="text-[10px] text-muted block">İşlem Tutarı ($1+)</span>
                    <div className="relative">
                      <span className="absolute left-2 top-1/2 -translate-y-1/2 font-mono text-gold font-bold">$</span>
                      <LocaleNumberInput
                        data-testid={`autopilot-stake-usd-${scope.toLowerCase()}`}
                        value={cfg.stake_usd}
                        minVal={1}
                        maxVal={100000}
                        decimals={2}
                        onValueChange={(v) => void patchConfig({ stake_usd: v })}
                        className="w-full h-8 pl-5 pr-2 rounded-lg bg-[#080B0F] border border-gold/45 font-mono text-gold font-bold"
                      />
                    </div>
                  </label>
                  <label className="space-y-0.5">
                    <span className="text-[10px] text-muted block">Maks AI Tutar ($)</span>
                    <LocaleNumberInput
                      value={cfg.max_stake_usd}
                      minVal={1}
                      maxVal={200000}
                      decimals={2}
                      onValueChange={(v) => void patchConfig({ max_stake_usd: v })}
                      className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                    />
                  </label>
                </>
              ) : cfg.sizing_unit === "LOT" ? (
                <label className="col-span-2 space-y-0.5">
                  <span className="text-[10px] text-muted block">Sabit Lot Miktarı (0,01+)</span>
                  <LocaleNumberInput
                    value={cfg.fixed_lot}
                    minVal={0.01}
                    maxVal={100}
                    decimals={2}
                    onValueChange={(v) => void patchConfig({ fixed_lot: v })}
                    className="w-full h-8 px-2.5 rounded-lg bg-[#080B0F] border border-[#38BDF8]/45 font-mono text-[#38BDF8] font-bold"
                  />
                </label>
              ) : (
                <label className="col-span-2 space-y-0.5">
                  <span className="text-[10px] text-muted block">Kasa Risk Yüzdesi (%0,1 – %25)</span>
                  <LocaleNumberInput
                    value={cfg.risk_pct}
                    minVal={0.1}
                    maxVal={25}
                    decimals={2}
                    onValueChange={(v) => void patchConfig({ risk_pct: v })}
                    className="w-full h-8 px-2.5 rounded-lg bg-[#080B0F] border border-[#38BDF8]/45 font-mono text-[#38BDF8] font-bold"
                  />
                </label>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-0.5">
                <span className="text-[10px] text-muted block">Tavan Kaldıraç (1x–20x)</span>
                <LocaleNumberInput
                  value={cfg.leverage}
                  minVal={1}
                  maxVal={20}
                  decimals={0}
                  onValueChange={(v) => void patchConfig({ leverage: Math.round(v) })}
                  className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                />
              </label>

              <label className="space-y-0.5">
                <span className="text-[10px] text-muted block">Maks Eşzamanlı İşlem</span>
                <LocaleNumberInput
                  value={cfg.max_concurrent_positions}
                  minVal={1}
                  maxVal={10}
                  decimals={0}
                  onValueChange={(v) => void patchConfig({ max_concurrent_positions: Math.round(v) })}
                  className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                />
              </label>
            </div>

            <div className="space-y-1.5">
              <label className="flex items-center justify-between text-[11px] text-ink cursor-pointer">
                <span>🧬 Beyin Avantajına Göre Dinamik Tutar (0.75x–1.25x)</span>
                <input
                  type="checkbox"
                  checked={cfg.ai_dynamic_sizing}
                  onChange={(e) => void patchConfig({ ai_dynamic_sizing: e.target.checked })}
                />
              </label>
              <label className="flex items-center justify-between text-[11px] text-ink cursor-pointer">
                <span>⚡ ATR Volatiliteye Göre Oto-Kaldıraç (1x–5x)</span>
                <input
                  type="checkbox"
                  checked={cfg.ai_auto_leverage}
                  onChange={(e) => void patchConfig({ ai_auto_leverage: e.target.checked })}
                />
              </label>
            </div>
          </div>
        )}
      </section>

      {/* ================================================================= */}
      {/* SECTION 3: EVREN, STİLLER & YÖN İZNİ                              */}
      {/* ================================================================= */}
      <section className="rounded-xl bg-[#0F141C] border border-[#1E2636] overflow-hidden">
        <button
          type="button"
          onClick={() => setOpenSec((s) => ({ ...s, universe: !s.universe }))}
          className="w-full px-3 py-2 flex items-center justify-between font-semibold text-ink bg-[#0B1018]"
        >
          <span className="inline-flex items-center gap-1.5">
            <Sliders className="w-3.5 h-3.5 text-[#38BDF8]" />
            <span>3. Parite Evreni, Stiller &amp; Yön</span>
          </span>
          {openSec.universe ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>

        {openSec.universe && (
          <div className="p-2.5 space-y-2.5">
            <label className="space-y-1 block">
              <span className="text-[10px] text-muted block">Parite Evreni</span>
              <select
                value={cfg.universe_mode}
                onChange={(e) =>
                  void patchConfig({ universe_mode: e.target.value as AutopilotUniverseMode })
                }
                className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] text-ink"
              >
                <option value="ALL_OPEN">🌍 Tüm Açık Piyasalar (7/24 Kripto + Seans İçi FX/Altın)</option>
                <option value="BRAIN_FOCUS">⭐ Beyin Odak Pariteler (En Yüksek Edge)</option>
                <option value="CRYPTO_ONLY">🔥 Sadece Kriptolar (6 Parite)</option>
                <option value="FX_METALS_ONLY">🥇 Sadece Altın &amp; Forex (9 Parite)</option>
                <option value="CUSTOM_LIST">🎯 Özel Seçili Pariteler</option>
              </select>
            </label>

            {cfg.universe_mode === "CUSTOM_LIST" && (
              <div className="flex flex-wrap gap-1">
                {CANONICAL_17_SYMBOLS.map((sym) => {
                  const active = cfg.allowed_symbols.includes(sym);
                  return (
                    <button
                      key={sym}
                      type="button"
                      onClick={() => {
                        const next = active
                          ? cfg.allowed_symbols.filter((x) => x !== sym)
                          : [...cfg.allowed_symbols, sym];
                        void patchConfig({ allowed_symbols: next.length > 0 ? next : [sym] });
                      }}
                      className={`px-2 py-0.5 rounded font-mono text-[10px] border ${
                        active
                          ? "bg-[#38BDF8]/20 border-[#38BDF8] text-[#38BDF8] font-bold"
                          : "bg-[#080B0F] border-[#1E2636] text-muted"
                      }`}
                    >
                      {sym}
                    </button>
                  );
                })}
              </div>
            )}

            <div className="grid grid-cols-3 gap-1">
              {(
                [
                  ["SCALP", "⚡ Scalp"],
                  ["INTRADAY", "📊 Gün İçi"],
                  ["SWING", "🌊 Swing"],
                ] as const
              ).map(([stKey, stLbl]) => {
                const on = cfg.allowed_styles.includes(stKey);
                return (
                  <button
                    key={stKey}
                    type="button"
                    onClick={() => {
                      const next = on
                        ? cfg.allowed_styles.filter((sItem) => sItem !== stKey)
                        : [...cfg.allowed_styles, stKey];
                      void patchConfig({ allowed_styles: next.length > 0 ? next : [stKey] });
                    }}
                    className={`h-7 rounded-lg border text-[10.5px] font-semibold ${
                      on
                        ? "bg-emerald-500/15 border-emerald-400/60 text-emerald-300"
                        : "bg-[#080B0F] border-[#1E2636] text-muted"
                    }`}
                  >
                    {stLbl}
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-3 gap-1">
              {(
                [
                  ["BOTH", "BUY + SELL"],
                  ["BUY_ONLY", "Sadece BUY"],
                  ["SELL_ONLY", "Sadece SELL"],
                ] as const
              ).map(([dKey, dLbl]) => (
                <button
                  key={dKey}
                  type="button"
                  onClick={() => void patchConfig({ direction_mode: dKey })}
                  className={`h-7 rounded-lg border text-[10.5px] font-semibold ${
                    cfg.direction_mode === dKey
                      ? "bg-[#38BDF8]/20 border-[#38BDF8]/65 text-[#38BDF8]"
                      : "bg-[#080B0F] border-[#1E2636] text-muted"
                  }`}
                >
                  {dLbl}
                </button>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* ================================================================= */}
      {/* SECTION 4: OTONOM KÂR KORUMA & GÜNLÜK SİGORTALAR                  */}
      {/* ================================================================= */}
      <section className="rounded-xl bg-[#0F141C] border border-[#1E2636] overflow-hidden">
        <button
          type="button"
          onClick={() => setOpenSec((s) => ({ ...s, exits: !s.exits }))}
          className="w-full px-3 py-2 flex items-center justify-between font-semibold text-emerald-300 bg-[#0B1018]"
        >
          <span className="inline-flex items-center gap-1.5">
            <ShieldCheck className="w-3.5 h-3.5" />
            <span>4. Otonom Çıkış &amp; Günlük Sigortalar</span>
          </span>
          {openSec.exits ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>

        {openSec.exits && (
          <div className="p-2.5 space-y-2">
            <label className="flex items-center justify-between text-[11px] text-ink cursor-pointer">
              <span>🛡️ Erken Daraltma Kapalı (+1.40R Öncesi %0 Choke)</span>
              <input
                type="checkbox"
                checked={cfg.half_risk_at_055r}
                onChange={(e) => void patchConfig({ half_risk_at_055r: e.target.checked })}
              />
            </label>
            <label className="flex items-center justify-between text-[11px] text-ink cursor-pointer">
              <span>✅ +1.40R TP1 Kısmi Kâr (%{cfg.tp1_close_pct}) + +0.20R Kilit</span>
              <input
                type="checkbox"
                checked={cfg.breakeven_and_tp1_at_085r}
                onChange={(e) => void patchConfig({ breakeven_and_tp1_at_085r: e.target.checked })}
              />
            </label>
            <label className="flex items-center justify-between text-[11px] text-ink cursor-pointer">
              <span>📈 Chandelier ATR Runner Stop ({cfg.atr_mult}x)</span>
              <input
                type="checkbox"
                checked={cfg.chandelier_atr_trail}
                onChange={(e) => void patchConfig({ chandelier_atr_trail: e.target.checked })}
              />
            </label>
            <label className="flex items-center justify-between text-[11px] text-ink cursor-pointer">
              <span>🚨 Ters 𝕏/Makro Haber Şokunda Hemen Çık</span>
              <input
                type="checkbox"
                checked={cfg.exit_on_opposing_shockwave}
                onChange={(e) => void patchConfig({ exit_on_opposing_shockwave: e.target.checked })}
              />
            </label>

            <div className="grid grid-cols-2 gap-2 pt-1">
              <label className="space-y-0.5">
                <span className="text-[10px] text-muted block">Günlük Maks Zarar ($)</span>
                <LocaleNumberInput
                  value={cfg.daily_max_loss_usd}
                  minVal={1}
                  maxVal={1000000}
                  decimals={2}
                  onValueChange={(v) => void patchConfig({ daily_max_loss_usd: v })}
                  className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-short/45 font-mono text-short font-bold"
                />
              </label>

              <label className="space-y-0.5">
                <span className="text-[10px] text-muted block">Ardışık Zarar Mola</span>
                <LocaleNumberInput
                  value={cfg.cooldown_after_consecutive_losses}
                  minVal={1}
                  maxVal={10}
                  decimals={0}
                  onValueChange={(v) =>
                    void patchConfig({ cooldown_after_consecutive_losses: Math.round(v) })
                  }
                  className="w-full h-8 px-2 rounded-lg bg-[#080B0F] border border-[#1E2636] font-mono text-ink"
                />
              </label>
            </div>
          </div>
        )}
      </section>

      {/* ================================================================= */}
      {/* SECTION 5: CANLI BEYİN v8 KARAR AKIŞI (`decision_feed`)           */}
      {/* ================================================================= */}
      <section className="rounded-xl bg-[#0F141C] border border-[#1E2636] overflow-hidden">
        <div className="px-3 py-2 bg-[#0B1018] border-b border-[#1E2636] flex items-center justify-between">
          <span className="font-semibold text-ink text-[11px]">
            📡 Canlı AI Otopilot Karar Akışı ({state?.decision_feed?.length ?? 0})
          </span>
          <span className="text-[10px] font-mono text-muted">1sn Döngü</span>
        </div>

        <div className="max-h-48 overflow-y-auto divide-y divide-[#151D2B] text-[10.5px]">
          {!state?.decision_feed || state.decision_feed.length === 0 ? (
            <div className="p-3 text-center text-muted">
              Otopilot başlatıldığında Beyin {engineVersion} (Orderflow + SMC + Meta-Label) giriş, %25 TP1 (+0.25R kilit), 3.0x ATR Runner ve eleme kararları anlık burada akar.
            </div>
          ) : (
            state.decision_feed.map((d) => (
              <div key={d.id} className="px-2.5 py-1.5 space-y-0.5">
                <div className="flex items-center justify-between text-[9.5px] font-mono text-muted">
                  <span
                    className={
                      d.kind === "ENTRY"
                        ? "text-emerald-300 font-bold"
                        : d.kind === "EXIT" || d.kind === "CIRCUIT"
                        ? "text-short font-bold"
                        : "text-[#38BDF8]"
                    }
                  >
                    {d.symbol}
                  </span>
                  <span>{fmtShortClock(d.ts)}</span>
                </div>
                <div className="text-ink leading-snug">{d.message_tr}</div>
              </div>
            ))
          )}
        </div>
      </section>
    </div>
  );
}

type MasterButtonProps = Parameters<typeof MemberAutopilotMasterButton>[0];
type DockProps = Parameters<typeof MemberAIAutopilotDock>[0];

/** Guests see the same 🤖 AI Otopilot entry point; a click opens the AI panel with its embedded membership form. */
export function AIAutopilotMasterButton(props: MasterButtonProps) {
  const { user, openAuth } = useAuth();
  if (user) return <MemberAutopilotMasterButton {...props} />;
  const onClick = () => {
    openRightSideAiAutopilotTab(props.scope);
    props.onOpenDock?.();
    window.setTimeout(() => {
      // no AI panel on this screen: offer membership in the top popup instead
      if (!document.querySelector('[data-testid="ai-auth-gate"]')) {
        openAuth("register", "🤖 AI Otopilot üyelere açık · Ücretsiz kayıt olun");
      }
    }, 350);
  };
  return (
    <button
      type="button"
      data-testid={`master-ai-autopilot-pill-${props.scope.toLowerCase()}`}
      data-guest="1"
      onClick={onClick}
      title="🤖 AI Otopilot: ücretsiz üye olun, 7/24 AI Bot sizin için çalışsın"
      className="h-8 px-2.5 py-1 rounded-lg border text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 bg-[#111824] hover:bg-[#162032] border-[#38BDF8]/55 text-[#38BDF8]"
    >
      <Bot className="w-3.5 h-3.5 text-[#38BDF8] shrink-0" />
      <span className="text-[11px] sm:text-xs">AI Otopilot</span>
    </button>
  );
}

export function AIAutopilotDock(props: DockProps) {
  return (
    <InlineAiAuthGate title="🤖 AI Otopilot üyelere açık">
      <MemberAIAutopilotDock {...props} />
    </InlineAiAuthGate>
  );
}
