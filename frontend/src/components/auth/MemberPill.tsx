"use client";

import { useEffect, useRef, useState } from "react";
import { useAuth } from "@/components/auth/AuthProvider";
import { AdminPanel } from "@/components/auth/AdminPanel";
import { WORKSPACE_SAVED_EVENT, resetWorkspace, subscribeUsage, type UsageStats } from "@/lib/workspaceSync";
import { useTerminalStore } from "@/store/useTerminalStore";
import { useMemberPrefs, type BudgetMode } from "@/lib/memberPrefs";
import { useCandleStyle } from "@/lib/chartStylePrefs";

const BUDGETS: [BudgetMode, string][] = [["25", "$25"], ["50", "$50"], ["100", "$100"], ["CUSTOM", "Özel"], ["LOT", "Lot"]];

const TF_TR: Record<string, string> = { "1m": "1dk", "5m": "5dk", "10m": "10dk", "15m": "15dk", "30m": "30dk", "1h": "1sa", "4h": "4sa", "1d": "1g" };

function top(stats: UsageStats, kind: string, n: number): string[] {
  return Object.entries(stats[kind] || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, n)
    .map(([k]) => k);
}

/** Avatar / username / plan badge, "Düzen Kaydedildi ✓", favourites quick bar, reset and logout. */
export function MemberPill() {
  const { user, logout, authRequired, status, openAuth } = useAuth();
  const [open, setOpen] = useState(false);
  const [savedAt, setSavedAt] = useState<number | null>(null);
  const [usage, setUsage] = useState<UsageStats>({});
  const [adminTab, setAdminTab] = useState<"members" | "accuracy" | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  const setSymbol = useTerminalStore((s) => s.setSelectedSymbol);
  const setTimeframe = useTerminalStore((s) => s.setTimeframe);
  const [prefs, setPrefs] = useMemberPrefs();
  const [candleStyle, setCandleStyle] = useCandleStyle();

  useEffect(() => {
    const onSaved = () => setSavedAt(Date.now());
    window.addEventListener(WORKSPACE_SAVED_EVENT, onSaved);
    const unsub = subscribeUsage(setUsage);
    return () => {
      window.removeEventListener(WORKSPACE_SAVED_EVENT, onSaved);
      unsub();
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);

  if (!user) {
    if (status === "loading") return <span className="w-[150px] shrink-0" aria-hidden />;
    return (
      <div className="flex items-center gap-1.5 shrink-0" data-testid="guest-auth-buttons">
        <button
          type="button"
          data-testid="topbar-login"
          onClick={() => openAuth("login")}
          className="h-8 px-2.5 rounded-lg border border-[#243044] bg-[#0B0F17] text-[11px] font-semibold text-ink hover:border-gold whitespace-nowrap"
        >
          <span className="hidden 2xl:inline">Giriş Yap</span>
          <span className="2xl:hidden">Giriş</span>
        </button>
        <button
          type="button"
          data-testid="topbar-signup"
          title="Ücretsiz Kayıt Ol"
          onClick={() => openAuth("register")}
          className="h-8 px-2.5 rounded-lg bg-gold text-[#080B0F] text-[11px] font-bold whitespace-nowrap shadow-[0_0_16px_rgba(212,175,55,0.55)] animate-[pulse_2.4s_ease-in-out_infinite] hover:animate-none"
        >
          <span className="hidden 2xl:inline">Ücretsiz Kayıt Ol</span>
          <span className="2xl:hidden">Kayıt Ol</span>
        </button>
      </div>
    );
  }
  if (!authRequired) return null;
  const pairs = top(usage, "pair", 5);
  const tfs = top(usage, "tf", 3);
  const recentlySaved = savedAt != null && Date.now() - savedAt < 4000;

  return (
    <div className="relative shrink-0" ref={ref}>
      <button
        type="button"
        data-testid="member-pill"
        onClick={() => setOpen((v) => !v)}
        className="h-8 pl-1 pr-2 rounded-full border border-[#243044] bg-[#0B0F17] inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink hover:border-gold"
        title={user.plan_label_tr}
      >
        <span className="w-6 h-6 rounded-full bg-gold/20 text-gold inline-flex items-center justify-center text-[10px] font-bold">
          {user.initials}
        </span>
        <span className="hidden sm:inline max-w-[90px] truncate">{user.display_name || user.username}</span>
        <span
          data-testid="member-badge"
          className={`hidden md:inline px-1.5 py-0.5 rounded-full text-[9px] ${user.is_admin ? "bg-[#38BDF8]/15 text-[#38BDF8]" : "bg-long/15 text-long"}`}
        >
          {user.badge_tr}
        </span>
        <span
          data-testid="member-sync-badge"
          className="hidden xl:inline px-1.5 py-0.5 rounded-full text-[9px] bg-[#38BDF8]/10 text-[#38BDF8]"
          title="Tercihleriniz, favorileriniz ve son paritenizle zaman diliminiz hesabınıza kaydedilir"
        >
          Kişisel Kokpit Senkron ✓
        </span>
        {recentlySaved && (
          <span className="text-long text-[10px]" data-testid="member-saved">
            ✓
          </span>
        )}
      </button>
      {open && (
        <div
          data-testid="member-menu"
          className="absolute right-0 mt-1 w-64 rounded-xl border border-[#243044] bg-panel shadow-2xl p-3 space-y-3 z-50 text-xs"
        >
          <div>
            <div className="font-semibold text-ink">{user.display_name || user.username}</div>
            <div className="text-muted">@{user.username}</div>
            <div className="mt-1 inline-flex px-2 py-0.5 rounded-full bg-long/15 text-long text-[10px]">{user.plan_label_tr}</div>
          </div>
          <div className="text-long text-[11px]" data-testid="member-saved-status">
            {savedAt ? "Kişisel Kokpit Senkron ✓ · Düzen Kaydedildi" : "Kişisel Kokpit Senkron ✓ · otomatik kaydedilir"}
          </div>
          <div className="space-y-2" data-testid="member-quick-prefs">
            <div className="text-[10px] uppercase tracking-wide text-muted">Hızlı Tercihler</div>
            <button
              type="button"
              data-testid="member-pref-sound"
              aria-pressed={prefs.soundAlerts}
              onClick={() => setPrefs({ soundAlerts: !prefs.soundAlerts })}
              className="w-full h-8 px-2 rounded-lg border border-[#243044] bg-[#0B0F17] flex items-center justify-between text-ink hover:border-gold"
            >
              <span>🔔 Sesli Bildirim</span>
              <span className={prefs.soundAlerts ? "text-long font-bold" : "text-muted"}>{prefs.soundAlerts ? "Açık" : "Kapalı"}</span>
            </button>
            <div>
              <div className="text-muted mb-1">Varsayılan Tutar</div>
              <div className="grid grid-cols-5 gap-1">
                {BUDGETS.map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    data-testid={`member-pref-budget-${id}`}
                    aria-pressed={prefs.budget === id}
                    onClick={() => setPrefs({ budget: id })}
                    className={`h-7 rounded-md border text-[10px] font-semibold ${
                      prefs.budget === id ? "border-gold text-gold bg-gold/10" : "border-[#243044] text-muted hover:text-ink"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {prefs.budget === "CUSTOM" && (
                <input
                  type="number"
                  min={1}
                  data-testid="member-pref-budget-custom"
                  value={prefs.customBudgetUsd}
                  onChange={(e) => setPrefs({ customBudgetUsd: Math.max(1, Number(e.target.value) || 1) })}
                  className="mt-1 w-full h-7 px-2 rounded-md bg-[#0B0F17] border border-[#243044] text-ink text-[11px]"
                  aria-label="Özel tutar (USD)"
                />
              )}
            </div>
            <div className="grid grid-cols-2 gap-1">
              {(["CANDLE", "HEIKIN_ASHI"] as const).map((cs) => (
                <button
                  key={cs}
                  type="button"
                  data-testid={`member-pref-chart-${cs}`}
                  aria-pressed={candleStyle === cs}
                  onClick={() => setCandleStyle(cs)}
                  className={`h-7 rounded-md border text-[10px] font-semibold ${
                    candleStyle === cs ? "border-long text-long bg-long/10" : "border-[#243044] text-muted hover:text-ink"
                  }`}
                >
                  {cs === "CANDLE" ? "Mum" : "Heikin Ashi"}
                </button>
              ))}
            </div>
          </div>
          {(pairs.length > 0 || tfs.length > 0) && (
            <div className="space-y-1.5" data-testid="member-quickbar">
              <div className="text-[10px] uppercase tracking-wide text-muted">Sık Kullandıklarım / Kişisel Düzenim</div>
              <div className="flex flex-wrap gap-1">
                {pairs.map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => { setSymbol(p); setOpen(false); }}
                    className="px-2 py-1 rounded-md bg-[#0B0F17] border border-[#243044] hover:border-gold text-ink"
                  >
                    {p}
                  </button>
                ))}
                {tfs.map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => { setTimeframe(t); setOpen(false); }}
                    className="px-2 py-1 rounded-md bg-[#0B0F17] border border-[#243044] hover:border-[#38BDF8] text-[#38BDF8]"
                  >
                    {TF_TR[t] || t}
                  </button>
                ))}
              </div>
            </div>
          )}
          {user.is_admin && (
            <div className="grid grid-cols-2 gap-1.5" data-testid="member-admin-tools">
              <button
                type="button"
                data-testid="member-admin-users"
                onClick={() => { setAdminTab("members"); setOpen(false); }}
                className="h-8 rounded-lg border border-[#38BDF8]/50 text-[#38BDF8] hover:bg-[#38BDF8]/10"
              >
                Üye Yönetimi
              </button>
              <button
                type="button"
                data-testid="member-admin-accuracy"
                onClick={() => { setAdminTab("accuracy"); setOpen(false); }}
                className="h-8 rounded-lg border border-gold/50 text-gold hover:bg-gold/10"
              >
                Günlük İsabet
              </button>
            </div>
          )}
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              data-testid="member-reset"
              onClick={() => {
                if (window.confirm("Kayıtlı düzeniniz sıfırlansın mı?")) void resetWorkspace();
              }}
              className="h-8 rounded-lg border border-[#243044] text-muted hover:text-ink"
            >
              Düzeni Sıfırla
            </button>
            <button
              type="button"
              data-testid="member-logout"
              onClick={() => void logout()}
              className="h-8 rounded-lg border border-short/50 text-short hover:bg-short/10"
            >
              Çıkış Yap
            </button>
          </div>
        </div>
      )}
      {adminTab && user.is_admin && <AdminPanel initialTab={adminTab} onClose={() => setAdminTab(null)} />}
    </div>
  );
}
