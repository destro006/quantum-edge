"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bell,
  Brain,
  Check,
  Copy,
  ExternalLink,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldCheck,
  Smartphone,
  TrendingUp,
  Trophy,
  Zap,
} from "lucide-react";
import {
  closeArenaPosition,
  ensureArenaServiceWorkerRegistered,
  getArenaDailyHistory,
  getArenaState,
  maybeShowNativeArenaNotification,
  openArenaManualTest,
  resetArenaMode,
  runArenaFast24hBackfill,
  sendArenaTestNotification,
  updateArenaPushSettings,
  type ArenaDailyHistoryItem,
  type ArenaDeliveryReceipt,
  type ArenaModeCardSummary,
  type ArenaModeId,
  type ArenaStateResponse,
} from "@/lib/arenaApi";
import { formatEngineCycleBadgeTr } from "@/lib/version";

interface LiveThreeModeArenaViewProps {
  selectedSymbol: string;
  onInspectSymbol: (symbol: string) => void;
  onFlashToast?: (msg: string, tone?: "ok" | "err") => void;
}

const MODE_ORDER: ArenaModeId[] = ["SNIPER", "BALANCED", "ACTIVE"];

function copyTextCrossPlatform(text: string): Promise<boolean> {
  return new Promise((resolve) => {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      navigator.clipboard
        .writeText(text)
        .then(() => resolve(true))
        .catch(() => resolve(fallbackTextareaCopy(text)));
      return;
    }
    resolve(fallbackTextareaCopy(text));
  });
}

function fallbackTextareaCopy(text: string): boolean {
  if (typeof document === "undefined") return false;
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "true");
    ta.style.position = "fixed";
    ta.style.top = "-9999px";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

function fmtSignedUsd(val: number): string {
  const n = Number(val || 0);
  const sign = n >= 0 ? "+" : "-";
  return `${sign}$${Math.abs(n).toFixed(2)}`;
}

function fmtShortTrTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleTimeString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return "—";
  }
}

function closeReasonBadge(reason: string): { label: string; cls: string } {
  const r = String(reason || "").toUpperCase();
  if (r.includes("TAKE_PROFIT_2")) {
    return { label: "TP2 Ana Hedef (Mod Hedefi)", cls: "bg-long/15 border-long/50 text-long" };
  }
  if (r.includes("TRAILING")) {
    return { label: "TP1 + İz Süren Kâr Kilidi", cls: "bg-emerald-500/15 border-emerald-400/50 text-emerald-300" };
  }
  if (r.includes("STAGNATION")) {
    return { label: "Zaman/İvme Koruması", cls: "bg-gold/15 border-gold/50 text-gold" };
  }
  if (r.includes("STOP_LOSS")) {
    return { label: "SL Zarar Kes", cls: "bg-short/15 border-short/50 text-short" };
  }
  return { label: "1-Tık Piyasa Çıkışı", cls: "bg-[#141D2B] border-[#38BDF8]/45 text-[#38BDF8]" };
}

function readinessSealClasses(status: "READY" | "VERIFYING" | "RISKY"): string {
  if (status === "READY") {
    return "bg-emerald-500/15 border-emerald-400/60 text-emerald-200";
  }
  if (status === "RISKY") {
    return "bg-short/15 border-short/55 text-short";
  }
  return "bg-amber-500/15 border-amber-400/55 text-amber-200";
}

export function LiveThreeModeArenaView({
  selectedSymbol,
  onInspectSymbol,
  onFlashToast,
}: LiveThreeModeArenaViewProps) {
  const [arena, setArena] = useState<ArenaStateResponse | null>(null);
  const [historyDays, setHistoryDays] = useState<ArenaDailyHistoryItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [modeFilter, setModeFilter] = useState<"ALL" | ArenaModeId>("ALL");
  const [feedTab, setFeedTab] = useState<"open" | "closed" | "daily">("open");
  const [copiedReport, setCopiedReport] = useState<boolean>(false);
  const [copiedTopic, setCopiedTopic] = useState<boolean>(false);
  const [nowEpochSec, setNowEpochSec] = useState<number>(() => Math.floor(Date.now() / 1000));

  // Mobile Push Setup Drawer/Panel State
  const [pushOpen, setPushOpen] = useState<boolean>(false);
  const [pushEnabled, setPushEnabled] = useState<boolean>(true);
  const [pushTimeTr, setPushTimeTr] = useState<string>("23:55");
  const [ntfyEnabled, setNtfyEnabled] = useState<boolean>(true);
  const [tgEnabled, setTgEnabled] = useState<boolean>(false);
  const [tgTokenDraft, setTgTokenDraft] = useState<string>("");
  const [tgChatIdDraft, setTgChatIdDraft] = useState<string>("");
  const [browserPerm, setBrowserPerm] = useState<string>("default");
  const [lastReceipt, setLastReceipt] = useState<ArenaDeliveryReceipt | null>(null);

  const hydratePushForm = useCallback((st: ArenaStateResponse) => {
    const ps = st.push_settings;
    if (!ps) return;
    setPushEnabled(ps.enabled);
    setPushTimeTr(ps.daily_push_time_tr || "23:55");
    setNtfyEnabled(ps.ntfy_enabled);
    setTgEnabled(ps.telegram_enabled);
    setTgChatIdDraft(ps.telegram_chat_id || "");
    if (ps.last_delivery_receipt) {
      setLastReceipt(ps.last_delivery_receipt);
    }
  }, []);

  const refreshAll = useCallback(
    async (hydrateForm = false) => {
      try {
        const [st, hist] = await Promise.all([getArenaState(), getArenaDailyHistory(30)]);
        setArena(st);
        setHistoryDays(hist);
        if (hydrateForm) {
          hydratePushForm(st);
        }
      } catch (err) {
        if (onFlashToast) {
          onFlashToast(err instanceof Error ? err.message : "Arena verisi alınamadı", "err");
        }
      } finally {
        setLoading(false);
      }
    },
    [hydratePushForm, onFlashToast]
  );

  useEffect(() => {
    void ensureArenaServiceWorkerRegistered();
    if (typeof window !== "undefined" && "Notification" in window) {
      setBrowserPerm(Notification.permission);
    }
    void refreshAll(true);
    const poll = window.setInterval(() => {
      void refreshAll(false);
    }, 5000);
    const clk = window.setInterval(() => {
      setNowEpochSec(Math.floor(Date.now() / 1000));
    }, 1000);
    return () => {
      window.clearInterval(poll);
      window.clearInterval(clk);
    };
  }, [refreshAll]);

  useEffect(() => {
    const onArenaWs = (ev: Event) => {
      const custom = ev as CustomEvent<{ type?: string; data?: unknown }>;
      const detail = custom.detail;
      if (!detail) return;
      if (detail.type === "arena_delta" && detail.data) {
        setArena(detail.data as ArenaStateResponse);
      } else if (detail.type === "arena_daily_push" && detail.data) {
        void maybeShowNativeArenaNotification(
          detail.data as ArenaStateResponse["push_settings"]["latest_browser_notification"],
          false
        );
        void refreshAll(false);
      }
    };
    window.addEventListener("qe:arena-ws", onArenaWs);
    return () => window.removeEventListener("qe:arena-ws", onArenaWs);
  }, [refreshAll]);

  const handleCopyDailyReport = async () => {
    const txt = arena?.copyable_daily_report_text || "";
    if (!txt) return;
    const ok = await copyTextCrossPlatform(txt);
    if (ok) {
      setCopiedReport(true);
      onFlashToast?.("✅ 3-Mod Günlük Rapor panoya kopyalandı!", "ok");
      window.setTimeout(() => setCopiedReport(false), 2400);
    }
  };

  const handleManualOpen = async (modeId: ArenaModeId | "ALL_3", direction: "BUY" | "SELL") => {
    const key = `open-${modeId}-${direction}`;
    setBusyAction(key);
    try {
      const res = await openArenaManualTest({
        mode_id: modeId,
        symbol: selectedSymbol,
        direction,
        timeframe: "15m",
      });
      setArena(res.state);
      setFeedTab("open");
      onFlashToast?.(
        `⚡ ${selectedSymbol} ${direction} canlı makas + komisyon ile Arena'da açıldı (${res.opened_count} pozisyon)`,
        "ok"
      );
    } catch (err) {
      onFlashToast?.(err instanceof Error ? err.message : "Anlık emir açılamadı", "err");
    } finally {
      setBusyAction(null);
    }
  };

  const handleClosePos = async (positionId: string) => {
    setBusyAction(`close-${positionId}`);
    try {
      const res = await closeArenaPosition({ position_id: positionId });
      setArena(res.state);
      onFlashToast?.("✅ Pozisyon anlık canlı Bid/Ask fiyatından kapatıldı ve AI Beyne aktarıldı.", "ok");
    } catch (err) {
      onFlashToast?.(err instanceof Error ? err.message : "Pozisyon kapatılamadı", "err");
    } finally {
      setBusyAction(null);
    }
  };

  const handleResetMode = async (modeId: ArenaModeId | "ALL") => {
    setBusyAction(`reset-${modeId}`);
    try {
      const res = await resetArenaMode(modeId);
      setArena(res.state);
      onFlashToast?.("↺ Seçili Arena kasası $100.00 başlangıç değerine sıfırlandı.", "ok");
    } catch (err) {
      onFlashToast?.(err instanceof Error ? err.message : "Sıfırlama başarısız", "err");
    } finally {
      setBusyAction(null);
    }
  };

  const handleFast24hBackfill = async () => {
    setBusyAction("fast-24h");
    try {
      const res = await runArenaFast24hBackfill();
      setArena(res.state);
      setFeedTab("closed");
      onFlashToast?.(
        `⚡ Son 24 saat gerçek verisiyle 3 mod sınandı (${res.pairs_scanned ?? 0} parite · ${res.bars_replayed ?? 0} mum)!`,
        "ok"
      );
    } catch (err) {
      onFlashToast?.(err instanceof Error ? err.message : "Son 24 saat sınaması başarısız", "err");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRequestBrowserPermission = async () => {
    if (typeof window === "undefined" || !("Notification" in window)) {
      onFlashToast?.("Bu tarayıcı Web Bildirim API desteklemiyor; ntfy Android bağlantısını kullanın.", "err");
      return;
    }
    try {
      await ensureArenaServiceWorkerRegistered();
      const perm = await Notification.requestPermission();
      setBrowserPerm(perm);
      if (perm === "granted") {
        onFlashToast?.("🔔 Tarayıcı / PWA kilit ekranı bildirim izni aktif!", "ok");
      } else {
        onFlashToast?.("Bildirim izni reddedildi; 1-tık ntfy Android kanalını kullanabilirsiniz.", "err");
      }
    } catch {
      onFlashToast?.("Bildirim izni alınamadı.", "err");
    }
  };

  const handleSavePushSettings = async () => {
    setBusyAction("save-push");
    try {
      const updated = await updateArenaPushSettings({
        enabled: pushEnabled,
        daily_push_time_tr: pushTimeTr,
        ntfy_enabled: ntfyEnabled,
        telegram_enabled: tgEnabled,
        telegram_bot_token: tgTokenDraft.trim() ? tgTokenDraft.trim() : undefined,
        telegram_chat_id: tgChatIdDraft.trim(),
      });
      setArena((prev) => (prev ? { ...prev, push_settings: updated } : prev));
      setTgTokenDraft("");
      onFlashToast?.(`💾 Günlük mobil bildirim ayarları kaydedildi (${updated.daily_push_time_tr} TSİ)`, "ok");
    } catch (err) {
      onFlashToast?.(err instanceof Error ? err.message : "Ayarlar kaydedilemedi", "err");
    } finally {
      setBusyAction(null);
    }
  };

  const handleSendTestPush = async () => {
    setBusyAction("test-push");
    try {
      const res = await sendArenaTestNotification();
      setLastReceipt(res.receipt);
      setArena((prev) => (prev ? { ...prev, push_settings: res.push_settings } : prev));
      onFlashToast?.(
        `📲 3-Mod Test Bildirimi gönderildi (${res.receipt.delivered_count} aktif kanal iletildi)!`,
        "ok"
      );
    } catch (err) {
      onFlashToast?.(err instanceof Error ? err.message : "Test bildirimi gönderilemedi", "err");
    } finally {
      setBusyAction(null);
    }
  };

  const filteredOpen = useMemo(() => {
    const list = arena?.open_positions ?? [];
    return modeFilter === "ALL" ? list : list.filter((p) => p.mode_id === modeFilter);
  }, [arena?.open_positions, modeFilter]);

  const filteredClosed = useMemo(() => {
    const list = arena?.recent_closed_trades ?? [];
    return modeFilter === "ALL" ? list : list.filter((t) => t.mode_id === modeFilter);
  }, [arena?.recent_closed_trades, modeFilter]);

  if (loading && !arena) {
    return (
      <div className="flex-1 flex items-center justify-center p-6 text-xs font-mono text-muted">
        🏟️ 3-Mod Canlı Borsa İkizi Arenası yükleniyor...
      </div>
    );
  }

  const pushCfg = arena?.push_settings;
  const aiRec = arena?.ai_mode_recommendation;

  const renderModeCard = (mId: ArenaModeId) => {
    const m: ArenaModeCardSummary | undefined = arena?.modes?.[mId];
    if (!m) return null;
    const isAiRecommended = aiRec?.recommended_mode === mId;
    const isTodayLeader = arena?.today_leader_mode === mId;
    const v = m.readiness_verdict;

    const accentBorder =
      mId === "SNIPER"
        ? "border-emerald-400/45"
        : mId === "BALANCED"
          ? "border-[#38BDF8]/45"
          : "border-gold/45";

    return (
      <section
        key={mId}
        data-testid={`arena-mode-card-${mId}`}
        className={`rounded-2xl bg-[#0B1018] border ${accentBorder} p-3 sm:p-3.5 flex flex-col justify-between gap-2.5 shadow-lg`}
      >
        <div className="space-y-2">
          {/* Header + Readiness Seal */}
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-1.5">
                <h3 className="text-sm font-bold text-ink">{m.label_tr}</h3>
                {isTodayLeader && (
                  <span className="px-1.5 py-0.5 rounded bg-gold/20 border border-gold/60 text-[9.5px] font-bold text-gold">
                    🏆 Günün Lideri
                  </span>
                )}
                {isAiRecommended && (
                  <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/60 text-[9.5px] font-bold text-emerald-300">
                    🧠 AI Önerisi
                  </span>
                )}
              </div>
              <p className="text-[10px] font-mono text-muted mt-0.5">{m.subtitle_tr}</p>
            </div>

            <span
              data-testid={`arena-readiness-badge-${mId}`}
              className={`px-2 py-0.5 rounded-lg border text-[9.5px] font-bold whitespace-nowrap shrink-0 ${readinessSealClasses(
                v.status
              )}`}
            >
              {v.short_tr}
            </span>
          </div>

          {/* Today (00:00 TSİ) vs Cumulative ($100 Base) Hero Boxes */}
          <div className="grid grid-cols-2 gap-2 font-mono tabular-nums">
            <div className="p-2 rounded-xl bg-[#070B11] border border-[#1B2536]">
              <span className="text-[9.5px] font-sans text-muted block">Bugün Net K/Z (TSİ)</span>
              <div
                className={`text-sm sm:text-base font-bold ${
                  m.today.net_pnl_usd >= 0 ? "text-long" : "text-short"
                }`}
              >
                {fmtSignedUsd(m.today.net_pnl_usd)}
              </div>
              <span
                className={`text-[10px] ${
                  m.today.net_pnl_pct >= 0 ? "text-long/90" : "text-short/90"
                }`}
              >
                Toplam {m.today.net_pnl_pct >= 0 ? "+" : ""}
                {m.today.net_pnl_pct.toFixed(2)}%
              </span>
              <div className="mt-1 space-y-0.5 text-[9.5px] leading-tight">
                <div className={(m.today.realized_pnl_usd ?? 0) >= 0 ? "text-long/90" : "text-short/90"}>
                  Kapanan: {fmtSignedUsd(m.today.realized_pnl_usd ?? 0)} [{m.today.closed_trades} İşl · %
                  {m.today.win_rate_pct.toFixed(0)} WR · PF {m.today.profit_factor.toFixed(2)}]
                </div>
                <div className={(m.today.unrealized_pnl_usd ?? 0) >= 0 ? "text-[#38BDF8]" : "text-short/90"}>
                  Açık: {fmtSignedUsd(m.today.unrealized_pnl_usd ?? 0)} [{m.open_count} Poz]
                </div>
              </div>
            </div>

            <div className="p-2 rounded-xl bg-[#070B11] border border-[#1B2536]">
              <span className="text-[9.5px] font-sans text-muted block">Kümülatif Kasa ($100)</span>
              <div className="text-sm sm:text-base font-bold text-ink">
                ${m.cumulative.live_equity_usd.toFixed(2)}
              </div>
              <span className="text-[10px] text-[#38BDF8]">
                Kârlı Gün: {m.cumulative.profitable_days}/{Math.max(1, m.cumulative.total_active_days)}
              </span>
            </div>
          </div>

          {/* KPI Metrics Grid */}
          <div className="grid grid-cols-3 gap-1.5 font-mono text-[10px] tabular-nums bg-[#070A10] rounded-xl p-2 border border-[#172030]">
            <div>
              <span className="text-muted font-sans text-[9px] block">Başarı (WR)</span>
              <span className="text-ink font-bold">%{m.cumulative.win_rate_pct.toFixed(1)}</span>
            </div>
            <div>
              <span className="text-muted font-sans text-[9px] block">Net PF · R:R</span>
              <span className="text-emerald-300 font-bold">
                {m.cumulative.profit_factor.toFixed(2)} · 1:{m.cumulative.realized_rr.toFixed(2)}
              </span>
            </div>
            <div>
              <span className="text-muted font-sans text-[9px] block">Max DD</span>
              <span className="text-amber-300 font-bold">%{m.cumulative.max_dd_pct.toFixed(1)}</span>
            </div>
            <div>
              <span className="text-muted font-sans text-[9px] block">Komisyon/Makas</span>
              <span className="text-short font-semibold">
                -${(m.cumulative.fees_usd + m.cumulative.slippage_usd).toFixed(2)}
              </span>
            </div>
            <div>
              <span className="text-muted font-sans text-[9px] block">Açık / Toplam</span>
              <span className="text-[#38BDF8] font-bold">
                {m.open_count}/{m.thresholds.max_open} · {m.cumulative.closed_trades} İşl
              </span>
            </div>
            <div>
              <span className="text-muted font-sans text-[9px] block">Etkin Eşik</span>
              <span className="text-gold font-bold">
                ≥{m.thresholds.effective_min_score.toFixed(0)}
                {m.thresholds.bandit_score_bonus > 0
                  ? ` (+${m.thresholds.bandit_score_bonus.toFixed(1)})`
                  : ""}
              </span>
            </div>
          </div>

          {/* Visual 25-Trade Validation Progress Bar + Honest Broker Readiness Verdict */}
          <div className={`px-2.5 py-2 rounded-xl border text-[10px] leading-snug space-y-1.5 ${readinessSealClasses(v.status)}`}>
            <div className="flex items-center justify-between gap-2 font-mono">
              <span className="font-sans font-bold">{v.badge_tr}</span>
              <span>
                Açık İşlem: <strong>{m.open_count}</strong> · Tamamlanan:{" "}
                <strong>{m.cumulative.closed_trades} / 25</strong>
              </span>
            </div>
            <div className="w-full h-1.5 rounded-full bg-[#06090F]/80 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-500 ${
                  v.status === "READY"
                    ? "bg-emerald-400"
                    : v.status === "RISKY"
                      ? "bg-short"
                      : "bg-[#38BDF8]"
                }`}
                style={{
                  width: `${Math.min(100, Math.max(m.open_count > 0 ? 8 : 2, Math.round((m.cumulative.closed_trades / 25) * 100)))}%`,
                }}
              />
            </div>
            <div className="opacity-90">{v.reason_tr}</div>
          </div>
        </div>

        {/* Instant Live-Tick Test Execution Controls per Mode */}
        <div className="pt-1.5 border-t border-[#182232] flex items-center justify-between gap-1.5">
          <button
            type="button"
            data-testid={`arena-instant-buy-${mId}`}
            disabled={busyAction !== null}
            onClick={() => void handleManualOpen(mId, "BUY")}
            className="flex-1 h-7 rounded-lg bg-long/15 hover:bg-long/25 border border-long/50 text-long text-[10px] font-bold transition-colors disabled:opacity-50"
          >
            🟢 Anlık AL ({selectedSymbol})
          </button>
          <button
            type="button"
            data-testid={`arena-instant-sell-${mId}`}
            disabled={busyAction !== null}
            onClick={() => void handleManualOpen(mId, "SELL")}
            className="flex-1 h-7 rounded-lg bg-short/15 hover:bg-short/25 border border-short/50 text-short text-[10px] font-bold transition-colors disabled:opacity-50"
          >
            🔴 Anlık SAT ({selectedSymbol})
          </button>
          <button
            type="button"
            title={`${m.short_tr} kasasını $100'a sıfırla`}
            disabled={busyAction !== null}
            onClick={() => void handleResetMode(mId)}
            className="h-7 w-7 rounded-lg bg-[#111926] hover:bg-[#192436] border border-[#26344B] text-muted hover:text-ink inline-flex items-center justify-center shrink-0"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        </div>
      </section>
    );
  };

  return (
    <div
      data-testid="live-three-mode-arena-view"
      className="flex-1 overflow-y-auto px-2.5 sm:px-4 py-3 pb-[calc(18px+var(--qe-safe-bottom))] space-y-3"
    >
      {/* 1. TOP BROKER-SAFETY VERDICT & MOBILE NOTIFICATION COMMAND BAR */}
      <section className="rounded-2xl bg-gradient-to-r from-[#0C1422] via-[#0B121D] to-[#0D1624] border border-[#38BDF8]/40 p-3 sm:p-4 space-y-2.5 shadow-lg">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-2.5">
          <div className="space-y-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 text-sm sm:text-base font-bold text-ink">
                <Trophy className="w-4 h-4 text-gold shrink-0" />
                <span>🏟️ 3-Mod Canlı Borsa İkizi Arenası</span>
              </span>
              <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/50 text-[10.5px] font-mono font-bold text-emerald-300">
                {formatEngineCycleBadgeTr(arena?.engine_version || arena?.version, arena?.generation)}
              </span>
              <span className="px-2 py-0.5 rounded-full bg-[#38BDF8]/15 border border-[#38BDF8]/45 text-[10px] font-mono text-[#38BDF8]">
                Gerçek Bid/Ask + Taker Komisyon + Anlık SL/TP
              </span>
            </div>
            <p className="text-[11px] text-ink/90 leading-snug">{arena?.overall_readiness_banner_tr}</p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 shrink-0">
            <button
              type="button"
              data-testid="arena-fast-24h-btn"
              disabled={busyAction !== null}
              onClick={() => void handleFast24hBackfill()}
              className="h-8 px-3 rounded-xl bg-gold/20 hover:bg-gold/30 border border-gold/65 text-gold text-xs font-bold inline-flex items-center gap-1.5 disabled:opacity-50"
            >
              <Zap className="w-3.5 h-3.5" />
              <span>
                {busyAction === "fast-24h"
                  ? "⚡ Son 24S Sınanıyor..."
                  : "⚡ Son 24 Saat Verisiyle 3 Modu Hemen Sına"}
              </span>
            </button>

            <button
              type="button"
              data-testid="arena-toggle-push-panel-btn"
              onClick={() => setPushOpen((v) => !v)}
              className="h-8 px-3 rounded-xl bg-indigo-500/20 hover:bg-indigo-500/30 border border-indigo-400/65 text-indigo-200 text-xs font-bold inline-flex items-center gap-1.5"
            >
              <Bell className="w-3.5 h-3.5 text-gold" />
              <span>🔔 Günlük Mobil Bildirim ({pushCfg?.daily_push_time_tr || "23:55"} TSİ)</span>
            </button>

            <button
              type="button"
              data-testid="arena-copy-daily-report-btn"
              onClick={() => void handleCopyDailyReport()}
              className="h-8 px-3 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/65 text-emerald-200 text-xs font-bold inline-flex items-center gap-1.5"
            >
              {copiedReport ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedReport ? "✅ Kopyalandı!" : "📋 3-Mod Günlük Raporu Kopyala"}</span>
            </button>

            <button
              type="button"
              onClick={() => void refreshAll(false)}
              title="Arena durumunu yenile"
              className="h-8 w-8 rounded-xl bg-[#101826] hover:bg-[#172336] border border-[#26344B] text-muted hover:text-ink inline-flex items-center justify-center"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* LIVE ARENA HEARTBEAT & TOP-3 RADAR STRIP */}
        {(() => {
          const tel = arena?.scanner_telemetry;
          const hyd = tel?.hydration;
          const lastTs = Number(arena?.last_scan_ts ?? tel?.last_scan_ts ?? 0);
          const secAgo = lastTs > 0 ? Math.max(0, nowEpochSec - Math.floor(lastTs)) : 0;
          const rem5m = 300 - (nowEpochSec % 300);
          const mm5 = String(Math.floor(rem5m / 60)).padStart(2, "0");
          const ss5 = String(rem5m % 60).padStart(2, "0");
          const scannedCnt = arena?.scanned_open_pairs ?? tel?.scanned_open_pairs ?? 0;
          const radars = arena?.radar_candidates ?? [];

          return (
            <div
              data-testid="arena-live-heartbeat-radar"
              className="rounded-xl bg-[#070B12] border border-emerald-400/35 px-3 py-2 space-y-2 text-[11px]"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono tabular-nums">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 font-sans font-bold text-emerald-300">
                    <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping motion-reduce:animate-none" />
                    <span>🟢 CANLI TARAYICI ÇALIŞIYOR</span>
                  </span>
                  <span className="text-muted">·</span>
                  <span>
                    Taranan Açık Parite: <strong className="text-ink">{scannedCnt > 0 ? scannedCnt : 25}</strong>
                  </span>
                  <span className="text-muted">·</span>
                  <span>
                    Son Kontrol:{" "}
                    <strong className="text-[#38BDF8]">
                      {lastTs > 0 ? `${secAgo} sn önce` : "İlk tarama hazırlanıyor"}
                    </strong>
                  </span>
                  <span className="text-muted">·</span>
                  <span>
                    Sonraki 5dk Kapanış: <strong className="text-gold">{mm5}:{ss5}</strong>
                  </span>
                </div>

                {(hyd?.running || hyd?.restore_running) && (
                  <div className="flex items-center gap-2 min-w-[210px]">
                    <span className="text-[10px] text-amber-300 whitespace-nowrap">
                      🔄 /tmp Mum &amp; AI Isıtma %{(hyd?.progress_pct ?? 0).toFixed(0)}
                    </span>
                    <div className="w-20 h-1.5 rounded-full bg-[#131C2B] overflow-hidden">
                      <div
                        className="h-full bg-emerald-400 transition-all"
                        style={{ width: `${Math.min(100, Math.max(8, hyd?.progress_pct ?? 15))}%` }}
                      />
                    </div>
                  </div>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                <span className="text-[10.5px] font-bold text-[#38BDF8] shrink-0">
                  🔎 Şu An Eşiğe En Yakın 3 Canlı Aday:
                </span>
                {radars.length === 0 ? (
                  <span className="text-[10.5px] font-mono text-muted">
                    25 likit paritede 5dk/15dk/1sa kapalı mum adayları hesaplanıyor...
                  </span>
                ) : (
                  radars.map((rc) => (
                    <button
                      key={`${rc.symbol}-${rc.timeframe}`}
                      type="button"
                      onClick={() => onInspectSymbol(rc.symbol)}
                      className={`px-2 py-0.5 rounded-lg border font-mono text-[10px] transition-colors ${
                        rc.eligible_mode
                          ? "bg-emerald-500/15 border-emerald-400/55 text-emerald-200 font-bold"
                          : "bg-[#0D1420] border-[#223149] text-ink/90 hover:border-[#38BDF8]/55"
                      }`}
                    >
                      {rc.badge_tr}
                    </button>
                  ))
                )}
              </div>
            </div>
          );
        })()}

        {/* Summary Telemetry Strip */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-2 pt-1 text-[11px] font-mono">
          <div className="px-2.5 py-1.5 rounded-xl bg-[#070B12] border border-[#1B2638] flex items-center justify-between gap-2">
            <span className="font-sans text-muted">🏆 Bugünün Lideri:</span>
            <strong className="text-gold truncate">{arena?.today_leader_label_tr || "🎯 Keskin Nişancı"}</strong>
          </div>
          <div className="px-2.5 py-1.5 rounded-xl bg-[#070B12] border border-[#1B2638] flex items-center justify-between gap-2">
            <span className="font-sans text-muted">🧠 AI Önerilen Mod:</span>
            <strong className="text-emerald-300 truncate">{aiRec?.recommended_label_tr || "🎯 Keskin Nişancı"}</strong>
          </div>
          <div className="px-2.5 py-1.5 rounded-xl bg-[#070B12] border border-[#1B2638] flex items-center justify-between gap-2">
            <span className="font-sans text-muted">🧬 Bugün Eklenen Ders:</span>
            <strong
              className="text-[#38BDF8] truncate"
              title={`Arena: +${arena?.arena_lessons_today ?? 0} · Saatlik Kör Eğitim: +${arena?.hourly_lessons_today ?? 0}`}
            >
              +{arena?.total_daily_lessons ?? arena?.unique_lessons_today ?? 0} (Arena +
              {arena?.arena_lessons_today ?? 0} · Saatlik +{arena?.hourly_lessons_today ?? 0})
            </strong>
          </div>
          <div className="px-2.5 py-1.5 rounded-xl bg-[#070B12] border border-[#1B2638] flex items-center justify-between gap-2">
            <span className="font-sans text-muted">⚡ 3-Mod Ortak Test:</span>
            <div className="inline-flex items-center gap-1">
              <button
                type="button"
                data-testid="arena-open-all3-buy-btn"
                disabled={busyAction !== null}
                onClick={() => void handleManualOpen("ALL_3", "BUY")}
                className="px-1.5 py-0.5 rounded bg-long/20 hover:bg-long/30 border border-long/55 text-long text-[10px] font-bold"
              >
                3x AL
              </button>
              <button
                type="button"
                data-testid="arena-open-all3-sell-btn"
                disabled={busyAction !== null}
                onClick={() => void handleManualOpen("ALL_3", "SELL")}
                className="px-1.5 py-0.5 rounded bg-short/20 hover:bg-short/30 border border-short/55 text-short text-[10px] font-bold"
              >
                3x SAT
              </button>
            </div>
          </div>
        </div>

        {aiRec?.reason_tr && (
          <div className="px-2.5 py-1.5 rounded-xl bg-emerald-500/10 border border-emerald-400/30 text-[10.5px] text-emerald-200 flex items-center gap-1.5">
            <Brain className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            <span>
              <strong>AI Mod Öğrenici ({aiRec.current_regime}):</strong> {aiRec.reason_tr}
            </span>
          </div>
        )}

        {/* COLLAPSIBLE MOBILE PUSH NOTIFICATION PANEL */}
        {pushOpen && pushCfg && (
          <div
            data-testid="arena-mobile-push-panel"
            className="mt-2 rounded-2xl bg-[#080C14] border border-indigo-400/45 p-3 space-y-3 text-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#192334] pb-2">
              <div className="flex items-center gap-2">
                <Smartphone className="w-4 h-4 text-gold" />
                <span className="font-bold text-ink">
                  📲 Günlük 3-Mod Kâr/Zarar Mobil Bildirim Merkezi (Android / PWA / Telegram)
                </span>
              </div>
              <button
                type="button"
                data-testid="arena-send-test-push-btn"
                disabled={busyAction === "test-push"}
                onClick={() => void handleSendTestPush()}
                className="h-8 px-3 rounded-xl bg-gold/20 hover:bg-gold/30 border border-gold/65 text-gold font-bold text-[11px] inline-flex items-center gap-1.5 disabled:opacity-50"
              >
                <Send className="w-3.5 h-3.5" />
                <span>
                  {busyAction === "test-push"
                    ? "Gönderiliyor..."
                    : "🚀 Şimdi Telefona Test Bildirimi Gönder"}
                </span>
              </button>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-2.5">
              {/* Channel B: 1-Tap Native Android ntfy.sh */}
              <div className="p-2.5 rounded-xl bg-[#0C121E] border border-emerald-400/40 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-emerald-300 text-[11px]">
                    1️⃣ Android Kilit Ekranı (ntfy — Ücretsiz &amp; Şifresiz)
                  </span>
                  <input
                    type="checkbox"
                    checked={ntfyEnabled}
                    onChange={(e) => setNtfyEnabled(e.target.checked)}
                    className="accent-emerald-400"
                  />
                </div>
                <p className="text-[10px] text-muted leading-snug">
                  Tarayıcı kapalıyken bile her gece <strong>{pushTimeTr} TSİ</strong>&apos;de telefonunuza
                  bildirim düşer. Play Store&apos;dan ücretsiz <strong>ntfy</strong> uygulamasını kurup aşağıdaki
                  butona dokunmanız yeterlidir:
                </p>
                <div className="flex items-center gap-1.5 font-mono text-[10.5px] bg-[#06090F] px-2 py-1.5 rounded-lg border border-[#1B2638]">
                  <span className="text-ink truncate flex-1">{pushCfg.ntfy_topic}</span>
                  <button
                    type="button"
                    onClick={() => {
                      void copyTextCrossPlatform(pushCfg.ntfy_topic).then((ok) => {
                        if (ok) {
                          setCopiedTopic(true);
                          window.setTimeout(() => setCopiedTopic(false), 2000);
                        }
                      });
                    }}
                    className="px-2 py-0.5 rounded bg-[#141E2E] text-[#38BDF8] text-[9.5px] font-bold"
                  >
                    {copiedTopic ? "Kopyalandı" : "Kodu Kopyala"}
                  </button>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <a
                    href={pushCfg.ntfy_android_deep_link}
                    data-testid="arena-ntfy-deeplink-btn"
                    className="flex-1 h-7 px-2 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/60 text-emerald-200 font-bold text-[10px] inline-flex items-center justify-center gap-1"
                  >
                    <Smartphone className="w-3 h-3" />
                    <span>📲 Android Telefona Tek Tıkla Bağla</span>
                  </a>
                  <a
                    href={pushCfg.ntfy_subscribe_url}
                    target="_blank"
                    rel="noreferrer"
                    className="h-7 px-2 rounded-lg bg-[#121A28] border border-[#26344B] text-muted hover:text-ink text-[10px] inline-flex items-center gap-1"
                  >
                    <ExternalLink className="w-3 h-3" />
                    <span>Web</span>
                  </a>
                </div>
              </div>

              {/* Channel A: PWA / Browser Service Worker */}
              <div className="p-2.5 rounded-xl bg-[#0C121E] border border-[#38BDF8]/35 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-[#38BDF8] text-[11px]">
                    2️⃣ Tarayıcı / PWA Bildirimi (Service Worker)
                  </span>
                  <span className="text-[10px] font-mono text-muted">Durum: {browserPerm}</span>
                </div>
                <p className="text-[10px] text-muted leading-snug">
                  Chrome veya Ana Ekrana Ekli PWA üzerinden anlık ve kaçırılan günlük 3-Mod karnesini sistem
                  bildirimi olarak gösterir.
                </p>
                <button
                  type="button"
                  onClick={() => void handleRequestBrowserPermission()}
                  className="w-full h-7 rounded-lg bg-[#38BDF8]/20 hover:bg-[#38BDF8]/30 border border-[#38BDF8]/55 text-[#38BDF8] font-bold text-[10.5px]"
                >
                  {browserPerm === "granted"
                    ? "✅ Tarayıcı Bildirim İzni Aktif"
                    : "🔔 Tarayıcı Bildirim İznini Etkinleştir"}
                </button>

                <div className="pt-1 flex items-center justify-between gap-2">
                  <label className="text-[10px] text-muted">Otomatik Günlük Saat (TSİ):</label>
                  <input
                    type="time"
                    value={pushTimeTr}
                    onChange={(e) => setPushTimeTr(e.target.value || "23:55")}
                    className="h-7 px-2 rounded bg-[#06090F] border border-[#243248] font-mono text-xs text-ink"
                  />
                </div>
              </div>

              {/* Channel C: Optional Telegram Bot */}
              <div className="p-2.5 rounded-xl bg-[#0C121E] border border-[#26344B] space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-ink text-[11px]">3️⃣ Opsiyonel Telegram Bot</span>
                  <input
                    type="checkbox"
                    checked={tgEnabled}
                    onChange={(e) => setTgEnabled(e.target.checked)}
                    className="accent-[#38BDF8]"
                  />
                </div>
                <input
                  type="password"
                  value={tgTokenDraft}
                  onChange={(e) => setTgTokenDraft(e.target.value)}
                  placeholder={
                    pushCfg.telegram_bot_token_masked
                      ? `Kayıtlı Token: ${pushCfg.telegram_bot_token_masked}`
                      : "Bot Token (123456:ABC...)"
                  }
                  className="w-full h-7 px-2 rounded bg-[#06090F] border border-[#1E2A3D] font-mono text-[10.5px] text-ink outline-none focus:border-[#38BDF8]"
                />
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={tgChatIdDraft}
                    onChange={(e) => setTgChatIdDraft(e.target.value)}
                    placeholder="Chat ID (örn. 987654321)"
                    className="flex-1 h-7 px-2 rounded bg-[#06090F] border border-[#1E2A3D] font-mono text-[10.5px] text-ink outline-none focus:border-[#38BDF8]"
                  />
                  <button
                    type="button"
                    disabled={busyAction === "save-push"}
                    onClick={() => void handleSavePushSettings()}
                    className="h-7 px-3 rounded-lg bg-[#38BDF8]/20 hover:bg-[#38BDF8]/30 border border-[#38BDF8]/60 text-[#38BDF8] font-bold text-[10.5px] whitespace-nowrap"
                  >
                    💾 Kaydet
                  </button>
                </div>
              </div>
            </div>

            {lastReceipt && (
              <div className="p-2 rounded-xl bg-[#06090F] border border-[#1C283B] font-mono text-[10px] text-muted flex flex-wrap items-center justify-between gap-2">
                <span>
                  Son Bildirim ({fmtShortTrTime(lastReceipt.sent_at)}):{" "}
                  <strong className="text-emerald-300">
                    {lastReceipt.delivered_count} kanal iletildi ({lastReceipt.delivered_channels.join(", ") || "yerel kuyruk"})
                  </strong>
                </span>
                <span>Otomatik Gönderilen Son Gün: {pushCfg.last_daily_sent_day_tr || "Henüz bekleniyor"}</span>
              </div>
            )}
          </div>
        )}
      </section>

      {/* 2. SIDE-BY-SIDE 3-MODE PORTFOLIO CARDS */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-3">
        {MODE_ORDER.map((mId) => renderModeCard(mId))}
      </div>

      {/* 3. LIVE REAL-TIME TRADE FEED & DAILY HISTORY ARCHIVE */}
      <section className="rounded-2xl bg-[#0B1018] border border-[#1E2636] p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          {/* Feed View Tabs */}
          <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar">
            <button
              type="button"
              data-testid="arena-feed-tab-open"
              onClick={() => setFeedTab("open")}
              className={`h-7 px-2.5 rounded-lg text-xs font-bold whitespace-nowrap border ${
                feedTab === "open"
                  ? "bg-[#151E2E] border-[#38BDF8]/60 text-[#38BDF8]"
                  : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
              }`}
            >
              ⚡ Canlı Açık İşlemler ({filteredOpen.length})
            </button>
            <button
              type="button"
              data-testid="arena-feed-tab-closed"
              onClick={() => setFeedTab("closed")}
              className={`h-7 px-2.5 rounded-lg text-xs font-bold whitespace-nowrap border ${
                feedTab === "closed"
                  ? "bg-[#151E2E] border-emerald-400/60 text-emerald-300"
                  : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
              }`}
            >
              🧬 Kapanan &amp; AI Dersleri ({filteredClosed.length})
            </button>
            <button
              type="button"
              data-testid="arena-feed-tab-daily"
              onClick={() => setFeedTab("daily")}
              className={`h-7 px-2.5 rounded-lg text-xs font-bold whitespace-nowrap border ${
                feedTab === "daily"
                  ? "bg-[#151E2E] border-gold/60 text-gold"
                  : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
              }`}
            >
              📅 Geçmiş Günler Karşılaştırması ({historyDays.length})
            </button>
          </div>

          {/* Mode Filter Pills */}
          {feedTab !== "daily" && (
            <div className="flex items-center gap-1 overflow-x-auto no-scrollbar">
              {(
                [
                  ["ALL", "Tümü"],
                  ["SNIPER", "🎯 Keskin"],
                  ["BALANCED", "⚖️ Dengeli"],
                  ["ACTIVE", "⚡ Aktif"],
                ] as ["ALL" | ArenaModeId, string][]
              ).map(([fid, flabel]) => (
                <button
                  key={fid}
                  type="button"
                  onClick={() => setModeFilter(fid)}
                  className={`h-7 px-2.5 rounded-lg text-[11px] font-semibold whitespace-nowrap border ${
                    modeFilter === fid
                      ? "bg-[#38BDF8]/15 border-[#38BDF8]/60 text-[#38BDF8]"
                      : "bg-[#080B0F] border-[#1E2636] text-muted hover:text-ink"
                  }`}
                >
                  {flabel}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* TAB 1: LIVE OPEN POSITIONS */}
        {feedTab === "open" && (
          <div className="space-y-1.5">
            {filteredOpen.length === 0 ? (
              <div className="py-6 px-3 text-center text-xs text-muted bg-[#080B10] rounded-xl border border-[#161F2E]">
                Açık piyasalarda (`market_open == True`) kapanmış mum `Quant {arena?.version || ""}` sinyalleri 3 modun
                eşiklerine göre canlı taranıyor. İsterseniz üstteki <strong>Anlık AL / SAT</strong> butonlarıyla canlı
                makas ve komisyon dolumunu hemen test edebilirsiniz.
              </div>
            ) : (
              filteredOpen.map((pos) => (
                <div
                  key={pos.id}
                  data-testid={`arena-open-pos-${pos.id}`}
                  className="p-2.5 rounded-xl bg-[#080C13] border border-[#1B2638] flex flex-col sm:flex-row sm:items-center justify-between gap-2 font-mono text-[11px] tabular-nums"
                >
                  <div className="space-y-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="px-1.5 py-0.5 rounded bg-[#131C2B] border border-[#2A3952] text-[10px] font-sans font-bold text-ink">
                        {pos.mode_label_tr}
                      </span>
                      <span className="font-bold text-ink">{pos.symbol}</span>
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                          pos.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                        }`}
                      >
                        {pos.direction}
                      </span>
                      <span className="text-[10px] text-muted">{pos.timeframe}</span>
                      {pos.nfi_tag_label_tr && (
                        <span className="px-1.5 py-0.5 rounded bg-[#141D2B] border border-[#38BDF8]/40 text-[9.5px] font-sans font-bold text-[#38BDF8]">
                          {pos.nfi_tag_label_tr}
                        </span>
                      )}
                      {pos.tp1_hit && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/50 text-[9.5px] font-sans font-bold text-emerald-300">
                          <ShieldCheck className="w-3 h-3 inline mr-0.5" />
                          {pos.mode_id === "ACTIVE"
                            ? "TP1 %50 Alındı · SL +0.15R Kilitli"
                            : pos.mode_id === "BALANCED"
                              ? "TP1 %35 Alındı · SL +0.20R Kilitli"
                              : "TP1 %35 Alındı · SL Kâr Kilitli"}
                        </span>
                      )}
                    </div>
                    <div className="text-[10px] text-muted flex flex-wrap items-center gap-x-2.5 gap-y-0.5">
                      <span>
                        Dolum: <strong className="text-ink">{pos.entry_price}</strong> ➔ Canlı:{" "}
                        <strong className="text-[#38BDF8]">{pos.current_price}</strong> (Bid {pos.live_bid} / Ask{" "}
                        {pos.live_ask})
                      </span>
                      <span>
                        SL <strong className="text-short">{pos.stop_loss}</strong> · TP1 {pos.tp1} · TP2{" "}
                        <strong className="text-long">{pos.tp2}</strong>
                      </span>
                      <span>
                        Hacim ${pos.notional_usd.toFixed(1)} · Giriş Kom -${pos.entry_fee_usd.toFixed(3)}
                      </span>
                    </div>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <div className="text-right">
                      <div className={`font-bold ${pos.unrealized_pnl_usd >= 0 ? "text-long" : "text-short"}`}>
                        {fmtSignedUsd(pos.unrealized_pnl_usd)} ({pos.unrealized_r >= 0 ? "+" : ""}
                        {pos.unrealized_r.toFixed(2)}R)
                      </div>
                      <div className="text-[9.5px] text-muted">
                        MFE +{pos.mfe_r.toFixed(2)}R · MAE -{pos.mae_r.toFixed(2)}R
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={() => onInspectSymbol(pos.symbol)}
                      className="h-7 px-2 rounded-lg bg-[#131C2B] hover:bg-[#1B273B] border border-[#2B3B55] text-[#38BDF8] font-sans text-[10px] font-semibold inline-flex items-center gap-1"
                    >
                      <TrendingUp className="w-3 h-3" />
                      <span>Grafik</span>
                    </button>

                    <button
                      type="button"
                      data-testid={`arena-close-pos-${pos.id}`}
                      disabled={busyAction === `close-${pos.id}`}
                      onClick={() => void handleClosePos(pos.id)}
                      className="h-7 px-2.5 rounded-lg bg-short/15 hover:bg-short/25 border border-short/55 text-short font-sans text-[10px] font-bold inline-flex items-center gap-1"
                    >
                      <Zap className="w-3 h-3" />
                      <span>Anlık Kapat</span>
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        )}

        {/* TAB 2: CLOSED TRADES & AI LESSONS */}
        {feedTab === "closed" && (
          <div className="space-y-1.5">
            {filteredClosed.length === 0 ? (
              <div className="py-6 px-3 text-center text-xs text-muted bg-[#080B10] rounded-xl border border-[#161F2E]">
                Henüz bu filtrede kapanan Arena işlemi yok. Kapanan her işlem komisyon/slipaj kanıtıyla burada listelenir
                ve tekil kurulum olarak Beyin {arena?.version || ""} içine işlenir.
              </div>
            ) : (
              filteredClosed.map((tr) => {
                const badge = closeReasonBadge(tr.close_reason);
                return (
                  <div
                    key={tr.id}
                    data-testid={`arena-closed-trade-${tr.id}`}
                    className="p-2.5 rounded-xl bg-[#080C13] border border-[#1B2638] space-y-1 font-mono text-[11px] tabular-nums"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="px-1.5 py-0.5 rounded bg-[#131C2B] border border-[#2A3952] text-[10px] font-sans font-bold text-ink">
                          {tr.mode_label_tr}
                        </span>
                        <span className="font-bold text-ink">{tr.symbol}</span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                            tr.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                          }`}
                        >
                          {tr.direction}
                        </span>
                        <span className={`px-1.5 py-0.5 rounded border text-[9.5px] font-sans font-bold ${badge.cls}`}>
                          {badge.label}
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/45 text-[9.5px] font-sans font-semibold text-emerald-300">
                          {tr.brain_unique_ingested ? "🧬 +1 Tekil Ders İşlendi" : "🔁 Mod Öğrenici Güncellendi"}
                        </span>
                      </div>

                      <div className="text-right">
                        <span className={`font-bold ${tr.net_pnl_usd >= 0 ? "text-long" : "text-short"}`}>
                          {fmtSignedUsd(tr.net_pnl_usd)} ({tr.realized_r >= 0 ? "+" : ""}
                          {tr.realized_r.toFixed(2)}R)
                        </span>
                      </div>
                    </div>

                    <div className="text-[10px] text-muted flex flex-wrap items-center justify-between gap-2">
                      <span>
                        Fiyat: <strong className="text-ink">{tr.entry_price} ➔ {tr.exit_price}</strong> · Brüt{" "}
                        {fmtSignedUsd(tr.gross_pnl_usd)} · Komisyon <strong className="text-short">-${tr.fee_usd.toFixed(3)}</strong>{" "}
                        · Makas/Slip -${tr.slippage_usd.toFixed(3)} · MFE +{tr.mfe_r.toFixed(2)}R
                      </span>
                      <span>{fmtShortTrTime(tr.closed_at)}</span>
                    </div>

                    {tr.ai_lesson_tr && (
                      <div className="px-2 py-1 rounded-lg bg-emerald-500/10 border border-emerald-400/25 font-sans text-[10px] text-emerald-200">
                        {tr.ai_lesson_tr}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        )}

        {/* TAB 3: PAST DAYS 3-MODE COMPARISON TABLE */}
        {feedTab === "daily" && (
          <div className="overflow-x-auto">
            {historyDays.length === 0 ? (
              <div className="py-6 px-3 text-center text-xs text-muted bg-[#080B10] rounded-xl border border-[#161F2E]">
                İlk Arena işlemi kapandığında veya 23:55 TSİ günlük özeti çalıştığında geçmiş günler karşılaştırma
                tablosu burada arşivlenir (maks. 90 gün).
              </div>
            ) : (
              <table className="w-full text-left border-collapse font-mono text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-[#1E293B] text-[10px] font-sans text-muted">
                    <th className="py-2 px-2">Tarih (TSİ)</th>
                    <th className="py-2 px-2">🎯 Keskin Nişancı</th>
                    <th className="py-2 px-2">⚖️ Dengeli</th>
                    <th className="py-2 px-2">⚡ Aktif</th>
                    <th className="py-2 px-2">🏆 Günün Lideri</th>
                    <th className="py-2 px-2">🧬 Yeni Ders</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#141D2B]">
                  {historyDays.map((d) => {
                    const s = d.modes?.SNIPER;
                    const b = d.modes?.BALANCED;
                    const a = d.modes?.ACTIVE;
                    return (
                      <tr key={d.day_key_tr} className="hover:bg-[#0F1724]">
                        <td className="py-2 px-2 font-bold text-ink">{d.day_key_tr}</td>
                        <td className={`py-2 px-2 ${(s?.net_pnl_usd ?? 0) >= 0 ? "text-long" : "text-short"}`}>
                          {fmtSignedUsd(s?.net_pnl_usd ?? 0)} ({s?.closed_trades ?? 0} İşl · PF{" "}
                          {(s?.profit_factor ?? 0).toFixed(2)})
                        </td>
                        <td className={`py-2 px-2 ${(b?.net_pnl_usd ?? 0) >= 0 ? "text-long" : "text-short"}`}>
                          {fmtSignedUsd(b?.net_pnl_usd ?? 0)} ({b?.closed_trades ?? 0} İşl · PF{" "}
                          {(b?.profit_factor ?? 0).toFixed(2)})
                        </td>
                        <td className={`py-2 px-2 ${(a?.net_pnl_usd ?? 0) >= 0 ? "text-long" : "text-short"}`}>
                          {fmtSignedUsd(a?.net_pnl_usd ?? 0)} ({a?.closed_trades ?? 0} İşl · PF{" "}
                          {(a?.profit_factor ?? 0).toFixed(2)})
                        </td>
                        <td className="py-2 px-2 font-sans font-bold text-gold">{d.leader_label_tr}</td>
                        <td className="py-2 px-2 text-emerald-300">+{d.unique_lessons_today}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
