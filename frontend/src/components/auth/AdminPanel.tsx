"use client";

import { useCallback, useEffect, useState } from "react";
import { authApi, type AdminMember, type DailyAccuracyCell, type DailyAccuracyReport, type DailyWindowStats } from "@/lib/auth";

const TF_TR: Record<string, string> = { "1m": "1dk", "5m": "5dk", "10m": "10dk", "15m": "15dk", "30m": "30dk", "1h": "1sa", "4h": "4sa" };
const TF_ORDER = ["1m", "5m", "10m", "15m", "30m", "1h", "4h"];
const STATUS_STYLE: Record<string, string> = {
  "ACİL_İYİLEŞTİRME": "bg-short/15 text-short",
  HEDEF_70: "bg-[#FBBF24]/15 text-[#FBBF24]",
  HEDEF_TUTTU: "bg-long/15 text-long",
  "YETERSİZ_VERİ": "bg-[#243044] text-muted",
  "VERİ_YOK": "bg-[#243044] text-muted",
};
const STATUS_SHORT: Record<string, string> = {
  "ACİL_İYİLEŞTİRME": "Acil",
  HEDEF_70: "Hedef %70",
  HEDEF_TUTTU: "Hedefte",
  "YETERSİZ_VERİ": "Az veri",
  "VERİ_YOK": "Veri yok",
};

function fmtTs(ts: number | null | undefined): string {
  if (!ts) return "—";
  return new Date(ts * 1000).toLocaleString("tr-TR", { timeZone: "Europe/Istanbul", dateStyle: "short", timeStyle: "short" });
}

function MembersTab() {
  const [users, setUsers] = useState<AdminMember[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    const { status, data } = await authApi.adminUsers();
    if (status === 200 && data.ok) setUsers(data.users || []);
    else setMsg(data.message_tr || "Üye listesi alınamadı.");
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const act = async (fn: () => Promise<{ status: number; data: { ok: boolean; message_tr?: string } }>) => {
    setBusy(true);
    try {
      const { data } = await fn();
      setMsg(data.message_tr || (data.ok ? "İşlem tamam." : "İşlem yapılamadı."));
      await load();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-2" data-testid="admin-members">
      <div className="flex items-center justify-between text-[11px] text-muted">
        <span>
          {users.length} üye · {users.filter((u) => u.is_active).length} aktif · {users.filter((u) => u.role === "admin").length} yönetici
        </span>
        <button type="button" onClick={() => void load()} className="px-2 py-1 rounded border border-[#243044] hover:text-ink">
          Yenile
        </button>
      </div>
      {msg && <div className="text-[11px] text-[#38BDF8]" data-testid="admin-msg">{msg}</div>}
      <div className="max-h-[55vh] overflow-auto rounded-lg border border-[#243044]">
        <table className="w-full text-[11px]">
          <thead className="bg-[#0B0F17] text-muted sticky top-0">
            <tr>
              <th className="text-left px-2 py-1.5">Üye</th>
              <th className="text-left px-2 py-1.5">Rol / Plan</th>
              <th className="text-left px-2 py-1.5">Son giriş</th>
              <th className="text-right px-2 py-1.5">İşlem</th>
            </tr>
          </thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.id} className="border-t border-[#243044]" data-testid="admin-member-row">
                <td className="px-2 py-1.5">
                  <div className="font-semibold text-ink">@{u.username}</div>
                  <div className="text-muted truncate max-w-[160px]">{u.email || "e-posta yok"}{u.providers.includes("google") ? " · Google" : ""}</div>
                </td>
                <td className="px-2 py-1.5">
                  <span className={`px-1.5 py-0.5 rounded-full ${u.role === "admin" ? "bg-[#38BDF8]/15 text-[#38BDF8]" : "bg-long/15 text-long"}`}>
                    {u.role === "admin" ? "Yönetici" : "Üye"}
                  </span>{" "}
                  <span className="text-muted">{u.plan_tier}</span>
                  {!u.is_active && <span className="ml-1 text-short">· Pasif</span>}
                </td>
                <td className="px-2 py-1.5 text-muted">{fmtTs(u.last_login_at || u.created_at)}</td>
                <td className="px-2 py-1.5 text-right whitespace-nowrap">
                  <button
                    type="button"
                    disabled={busy}
                    data-testid="admin-toggle-active"
                    onClick={() => void act(() => authApi.adminPatchUser(u.id, { is_active: !u.is_active }))}
                    className="px-2 py-1 rounded border border-[#243044] hover:text-ink mr-1"
                  >
                    {u.is_active ? "Pasifleştir" : "Aktifleştir"}
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    data-testid="admin-delete"
                    onClick={() => {
                      if (window.confirm(`@${u.username} kalıcı olarak silinsin mi?`)) void act(() => authApi.adminDeleteUser(u.id));
                    }}
                    className="px-2 py-1 rounded border border-short/50 text-short hover:bg-short/10"
                  >
                    Sil
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function cellText(st: DailyWindowStats | undefined): string {
  if (!st || !st.count) return "—";
  return `%${st.win_rate_pct} · ${st.count}`;
}

function AccuracyTab() {
  const [rep, setRep] = useState<DailyAccuracyReport | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    const { status, data } = await authApi.dailyAccuracy();
    if (status === 200 && data.ok) setRep(data);
    else setMsg(data.message_tr || "Rapor alınamadı.");
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const cells = rep?.cells || [];
  const symbols = Array.from(new Set(cells.map((c) => c.symbol)));
  const byKey = new Map<string, DailyAccuracyCell>(cells.map((c) => [`${c.symbol}|${c.timeframe}`, c]));
  const counts = rep?.summary?.status_counts || {};
  const engines = rep?.summary?.engine_counts || {};
  const coreCells = (engines.UNIFIED_AI_CORE || 0) + (engines.UNIFIED_AI_CORE_OVERRIDE || 0);

  return (
    <div className="space-y-2" data-testid="admin-accuracy">
      <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted">
        <span>
          Son ölçüm: {rep?.run ? `${rep.run.day_tsi} (TSİ) · ${fmtTs(rep.run.finished_ts)}` : "henüz yok"} · Sonraki: {fmtTs(rep?.next_run_ts)}
        </span>
        {Object.entries(counts).map(([k, v]) => (
          <span key={k} className={`px-1.5 py-0.5 rounded-full ${STATUS_STYLE[k] || ""}`}>
            {STATUS_SHORT[k] || k}: {v}
          </span>
        ))}
        {Object.keys(engines).length > 0 && (
          <span data-testid="admin-accuracy-core-count" className="px-1.5 py-0.5 rounded-full bg-[#38BDF8]/10 text-[#38BDF8]">
            Birleşik AI Çekirdeği: {coreCells}/{rep?.summary?.cells ?? 0}
          </span>
        )}
        <button
          type="button"
          data-testid="admin-accuracy-run"
          disabled={!!rep?.running}
          onClick={async () => {
            const { data } = await authApi.dailyAccuracyRun();
            setMsg(data.message_tr || null);
            setTimeout(() => void load(), 4000);
          }}
          className="ml-auto px-2 py-1 rounded border border-gold/60 text-gold hover:bg-gold/10 disabled:opacity-50"
        >
          {rep?.running ? "Ölçüm sürüyor…" : "Şimdi Ölç"}
        </button>
        <button type="button" onClick={() => void load()} className="px-2 py-1 rounded border border-[#243044] hover:text-ink">
          Yenile
        </button>
      </div>
      {msg && <div className="text-[11px] text-[#38BDF8]">{msg}</div>}
      <div className="text-[10px] text-muted">
        Hücre: aktif slotun 30 günlük OOS isabet % · sonuçlanmış sinyal sayısı (yetersizse aktif slotun tüm OOS penceresi). ◆ = Birleşik AI
        Çekirdeği. Kırmızı hücreler ve %60–69.9 hücreleri her gün AI beynine beslenir; yalnızca kör testi geçen iyileştirmeler devreye alınır.
      </div>
      <div className="max-h-[55vh] overflow-auto rounded-lg border border-[#243044]">
        <table className="w-full text-[11px]">
          <thead className="bg-[#0B0F17] text-muted sticky top-0">
            <tr>
              <th className="text-left px-2 py-1.5">Parite</th>
              {TF_ORDER.map((t) => (
                <th key={t} className="px-1 py-1.5 text-center">
                  {TF_TR[t]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {symbols.map((sym) => (
              <tr key={sym} className="border-t border-[#243044]">
                <td className="px-2 py-1 font-semibold text-ink whitespace-nowrap">{sym}</td>
                {TF_ORDER.map((t) => {
                  const c = byKey.get(`${sym}|${t}`);
                  const basis = (c?.stats.status_basis || "30g") as "30g" | "oos_tum";
                  const st = c?.stats[basis];
                  return (
                    <td
                      key={t}
                      className="px-1 py-1 text-center"
                      title={[c?.stats.status_tr, c?.stats.active_engine_tr].filter(Boolean).join(" · ")}
                    >
                      <span className={`inline-block min-w-[64px] px-1 py-0.5 rounded ${STATUS_STYLE[c?.status || "VERİ_YOK"] || ""}`}>
                        {c?.stats.active_engine?.startsWith("UNIFIED_AI_CORE") ? "◆ " : ""}
                        {cellText(st)}
                        {c?.fed ? " ⟳" : ""}
                      </span>
                    </td>
                  );
                })}
              </tr>
            ))}
            {symbols.length === 0 && (
              <tr>
                <td colSpan={8} className="px-2 py-4 text-center text-muted">
                  Henüz günlük ölçüm yok. “Şimdi Ölç” ile başlatabilirsiniz.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** Admin-only drawer: member management and the daily all-pairs accuracy table (backend answers 403 to members). */
export function AdminPanel({ initialTab, onClose }: { initialTab: "members" | "accuracy"; onClose: () => void }) {
  const [tab, setTab] = useState(initialTab);
  return (
    <div className="fixed inset-0 z-[200] bg-black/60 flex items-start justify-center p-3 sm:p-8" onMouseDown={onClose}>
      <div
        className="w-full max-w-3xl rounded-2xl border border-[#243044] bg-panel shadow-2xl p-4 space-y-3"
        onMouseDown={(e) => e.stopPropagation()}
        data-testid="admin-panel"
      >
        <div className="flex items-center gap-2">
          <div className="text-sm font-bold text-gold">Yönetici Paneli</div>
          <div className="ml-3 inline-flex p-0.5 rounded-lg bg-[#080B0F] border border-[#243044] text-xs font-semibold">
            <button
              type="button"
              data-testid="admin-tab-members"
              onClick={() => setTab("members")}
              className={`px-3 h-7 rounded-md ${tab === "members" ? "bg-[#151C26] text-gold" : "text-muted"}`}
            >
              Üye Yönetimi
            </button>
            <button
              type="button"
              data-testid="admin-tab-accuracy"
              onClick={() => setTab("accuracy")}
              className={`px-3 h-7 rounded-md ${tab === "accuracy" ? "bg-[#151C26] text-gold" : "text-muted"}`}
            >
              Günlük İsabet Raporu
            </button>
          </div>
          <button type="button" onClick={onClose} className="ml-auto text-muted hover:text-ink text-sm" data-testid="admin-close">
            Kapat ✕
          </button>
        </div>
        {tab === "members" ? <MembersTab /> : <AccuracyTab />}
      </div>
    </div>
  );
}
