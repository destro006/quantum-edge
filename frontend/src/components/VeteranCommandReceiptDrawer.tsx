"use client";

import { CheckCircle2, FileCheck2, RotateCcw, ShieldAlert, X } from "lucide-react";
import type { VeteranCommandReceipt } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

const STATUS_STYLE: Record<
  VeteranCommandReceipt["status"],
  { labelTr: string; labelEn: string; cls: string }
> = {
  DEPLOYED: {
    labelTr: "DOĞRULANDI & CANLIYA ALINDI",
    labelEn: "VERIFIED & DEPLOYED",
    cls: "bg-long/15 border-long/40 text-long",
  },
  REJECTED_NO_EDGE: {
    labelTr: "REDDEDİLDİ (SIFIR-REGRESYON)",
    labelEn: "REJECTED (ZERO-REGRESSION)",
    cls: "bg-short/15 border-short/40 text-short",
  },
  ROLLED_BACK: {
    labelTr: "GERİ ALINDI",
    labelEn: "ROLLED BACK",
    cls: "bg-gold/15 border-gold/40 text-gold",
  },
};

export function VeteranCommandReceiptDrawer() {
  const {
    veteranState,
    locale,
    veteranBusy,
    receiptDrawerOpen,
    setReceiptDrawerOpen,
    rollbackVeteranSnapshot,
  } = useTerminalStore();

  if (!receiptDrawerOpen) return null;

  const isTr = locale === "tr";
  const receipts = veteranState?.receipts ?? [];
  const snapshots = new Map((veteranState?.snapshots ?? []).map((s) => [s.id, s]));

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/75">
      <div className="w-full max-w-lg bg-panel border-l border-hairline h-full flex flex-col shadow-2xl">
        <div className="px-4 py-3 border-b border-hairline flex items-center justify-between">
          <div className="flex items-center gap-2">
            <FileCheck2 className="w-4 h-4 text-gold" />
            <div>
              <h2 className="text-sm font-semibold text-ink">
                {isTr ? "AI Komut Fişi — Otonom İyileştirme Kayıtları" : "AI Command Receipt — Verified Auto-Fixes"}
              </h2>
              <p className="text-[11px] text-muted">
                {isTr
                  ? "Her düzeltme vektörlü tekrarda kâr artışı kanıtlandıktan sonra canlıya alınır."
                  : "Every fix is deployed only after proving higher profit / lower risk in vectorized replay."}
              </p>
            </div>
          </div>
          <button
            onClick={() => setReceiptDrawerOpen(false)}
            className="p-1.5 rounded bg-elevated border border-hairline text-muted hover:text-ink"
            aria-label={isTr ? "Çekmeceyi kapat" : "Close receipt drawer"}
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-3">
          {receipts.length === 0 ? (
            <div className="p-6 rounded bg-canvas border border-hairline text-center text-xs text-muted">
              {isTr
                ? "Henüz otonom düzeltme fişi yok. Otonom denetim motoru arka planda sürekli çalışmaktadır."
                : "No AI command receipts yet. Autonomous audit runs continuously in the background."}
            </div>
          ) : (
            receipts.map((r) => {
              const st = STATUS_STYLE[r.status];
              const snap = r.snapshot_id ? snapshots.get(r.snapshot_id) : undefined;
              const canRollback = r.status === "DEPLOYED" && snap && !snap.rolled_back;
              const styleTr = r.style === "SCALP" ? "Scalp" : r.style === "SWING" ? "Swing" : "Gün İçi";

              return (
                <div key={r.id} className="p-3.5 rounded bg-canvas border border-hairline space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-xs font-bold text-ink">{r.symbol}</span>
                      <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-elevated text-gold">
                        {isTr ? styleTr : r.style} · v{r.version}
                      </span>
                    </div>
                    <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded border inline-flex items-center gap-1 ${st.cls}`}>
                      {r.status === "DEPLOYED" ? <CheckCircle2 className="w-3 h-3" /> : <ShieldAlert className="w-3 h-3" />}
                      <span>{isTr ? st.labelTr : st.labelEn}</span>
                    </span>
                  </div>

                  <div className="text-xs font-semibold text-ink leading-snug">
                    {isTr ? r.headline_tr : r.headline_en}
                  </div>
                  <p className="text-[11px] text-muted leading-relaxed">
                    {isTr ? r.detail_tr : r.detail_en}
                  </p>

                  {/* Before vs After Scorecard */}
                  <div className="grid grid-cols-4 gap-1.5 text-[10px] font-mono tabular-nums">
                    <div className="p-1.5 rounded bg-panel border border-hairline">
                      <div className="text-muted">{isTr ? "Net Kâr" : "Net Profit"}</div>
                      <div className="text-ink">
                        %{r.before.net_profit_pct.toFixed(1)} →{" "}
                        <span className={r.profit_delta_pct >= 0 ? "text-long font-bold" : "text-short"}>
                          %{r.after.net_profit_pct.toFixed(1)}
                        </span>
                      </div>
                    </div>
                    <div className="p-1.5 rounded bg-panel border border-hairline">
                      <div className="text-muted">{isTr ? "Başarı %" : "Win Rate"}</div>
                      <div className="text-ink">
                        %{r.before.win_rate_pct.toFixed(0)} →{" "}
                        <span className={r.win_rate_delta_pct >= 0 ? "text-long font-bold" : "text-short"}>
                          %{r.after.win_rate_pct.toFixed(0)}
                        </span>
                      </div>
                    </div>
                    <div className="p-1.5 rounded bg-panel border border-hairline">
                      <div className="text-muted">PF</div>
                      <div className="text-ink">
                        {r.before.profit_factor.toFixed(2)} →{" "}
                        <span className={r.pf_delta >= 0 ? "text-long font-bold" : "text-short"}>
                          {r.after.profit_factor.toFixed(2)}
                        </span>
                      </div>
                    </div>
                    <div className="p-1.5 rounded bg-panel border border-hairline">
                      <div className="text-muted">{isTr ? "Maks DD" : "Max DD"}</div>
                      <div className="text-ink">
                        %{r.before.max_drawdown_pct.toFixed(1)} →{" "}
                        <span className={r.dd_delta_pct <= 0 ? "text-long font-bold" : "text-short"}>
                          %{r.after.max_drawdown_pct.toFixed(1)}
                        </span>
                      </div>
                    </div>
                  </div>

                  {Object.keys(r.parameter_diff).length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {Object.entries(r.parameter_diff).map(([k, v]) => (
                        <span key={k} className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-elevated text-muted">
                          {k}: {JSON.stringify(v.from)} → <span className="text-gold">{JSON.stringify(v.to)}</span>
                        </span>
                      ))}
                    </div>
                  )}

                  <div className="flex items-center justify-between pt-1 text-[10px] text-muted font-mono">
                    <span>
                      {new Date(r.created_at).toLocaleString()} · {r.trigger}
                    </span>
                    {canRollback && r.snapshot_id && (
                      <button
                        onClick={() => void rollbackVeteranSnapshot(r.snapshot_id!)}
                        disabled={veteranBusy}
                        className="px-2 py-1 rounded bg-elevated hover:bg-short/15 border border-hairline hover:border-short/40 text-ink hover:text-short flex items-center gap-1 disabled:opacity-40"
                      >
                        <RotateCcw className="w-3 h-3" />
                        <span>{isTr ? "1-Tık Geri Al" : "1-Click Rollback"}</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
