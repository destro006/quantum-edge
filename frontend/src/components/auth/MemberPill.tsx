"use client";

import { useEffect, useRef, useState } from "react";
import { useAuth } from "@/components/auth/AuthProvider";
import { AdminPanel } from "@/components/auth/AdminPanel";
import { WORKSPACE_SAVED_EVENT, resetWorkspace, subscribeUsage, type UsageStats } from "@/lib/workspaceSync";
import { useTerminalStore } from "@/store/useTerminalStore";

const TF_TR: Record<string, string> = { "1m": "1dk", "5m": "5dk", "10m": "10dk", "15m": "15dk", "30m": "30dk", "1h": "1sa", "4h": "4sa", "1d": "1g" };

function top(stats: UsageStats, kind: string, n: number): string[] {
  return Object.entries(stats[kind] || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, n)
    .map(([k]) => k);
}

/** Avatar / username / plan badge, "Düzen Kaydedildi ✓", favourites quick bar, reset and logout. */
export function MemberPill() {
  const { user, logout, authRequired } = useAuth();
  const [open, setOpen] = useState(false);
  const [savedAt, setSavedAt] = useState<number | null>(null);
  const [usage, setUsage] = useState<UsageStats>({});
  const [adminTab, setAdminTab] = useState<"members" | "accuracy" | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  const setSymbol = useTerminalStore((s) => s.setSelectedSymbol);
  const setTimeframe = useTerminalStore((s) => s.setTimeframe);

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

  if (!user || !authRequired) return null;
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
            {savedAt ? "Düzen Kaydedildi ✓" : "Düzeniniz otomatik kaydedilir"}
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
