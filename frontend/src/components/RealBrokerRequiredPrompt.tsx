"use client";

import { useRouter } from "next/navigation";
import { FlaskConical, PlugZap, ShieldAlert, X } from "lucide-react";
import {
  buildTestWorkspaceHref,
  saveSharedPairContext,
  type TestOrderDraftHandoff,
} from "@/components/WorkspaceSwitcher";
import { formatLotLabel, formatUsdAmount } from "@/lib/lots";

export function RealBrokerRequiredPrompt({
  open,
  workspaceLabel,
  messageTr,
  draft,
  onClose,
  onConnectBroker,
}: {
  open: boolean;
  workspaceLabel: "Pro" | "Kişisel Alan";
  messageTr?: string;
  draft: TestOrderDraftHandoff | null;
  onClose: () => void;
  onConnectBroker: () => void;
}) {
  const router = useRouter();
  if (!open || !draft) return null;

  const side = draft.direction ?? "BUY";
  const lotText =
    draft.lot_size && draft.lot_size > 0
      ? formatLotLabel(draft.symbol, draft.lot_size)
      : draft.budget_usd && draft.budget_usd > 0
        ? formatUsdAmount(draft.budget_usd)
        : "";

  const openInTestWorkspace = () => {
    saveSharedPairContext(draft.symbol, draft.timeframe || "5m");
    const targetUrl = buildTestWorkspaceHref(draft);
    onClose();
    router.push(targetUrl);
  };

  return (
    <div
      data-testid="real-broker-required-modal"
      onClick={onClose}
      className="fixed inset-0 z-[80] bg-black/70 backdrop-blur-[2px] flex items-center justify-center p-3 pt-[calc(12px+var(--qe-safe-top))] pb-[calc(12px+var(--qe-safe-bottom))]"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-md rounded-2xl bg-[#0F141C] border border-[#26344B] shadow-2xl p-4 sm:p-5 space-y-3.5 text-xs"
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-xl bg-amber-500/15 border border-amber-400/50 flex items-center justify-center shrink-0">
              <ShieldAlert className="w-4 h-4 text-amber-300" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-ink">
                {workspaceLabel} Yalnızca Gerçek Borsa Emirleri İçindir
              </h3>
              <p className="text-[11px] text-muted">
                Test / sanal işlemler {workspaceLabel} geçmişine kaydedilmez.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Kapat"
            className="p-1.5 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <p className="text-muted leading-relaxed">
          {messageTr ||
            `${workspaceLabel} alanında aktif ve doğrulanmış bir gerçek borsa API bağlantısı (Binance, Bybit, OKX veya XM MT5) bulunamadı. Gizli simülasyon emri açmak yerine nasıl devam etmek istersiniz?`}
        </p>

        {/* Order Draft Preview */}
        <div className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] tabular-nums">
          <div className="flex items-center gap-1.5">
            <span className="font-bold text-ink">{draft.symbol}</span>
            <span
              className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                side === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
              }`}
            >
              {side}
            </span>
            {lotText && <span className="text-gold font-semibold">{lotText}</span>}
          </div>
          <div className="text-[10px] text-muted">
            {draft.stop_loss ? `SL ${draft.stop_loss}` : ""}
            {draft.tp2 ? ` · TP ${draft.tp2}` : ""}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-2 pt-0.5">
          <button
            type="button"
            data-testid="open-in-test-workspace-btn"
            onClick={openInTestWorkspace}
            className="min-h-[42px] px-3.5 py-2 rounded-xl bg-[#38BDF8]/18 hover:bg-[#38BDF8]/28 border border-[#38BDF8]/65 text-[#38BDF8] font-semibold text-xs inline-flex items-center justify-center gap-2 transition-colors"
          >
            <FlaskConical className="w-4 h-4 shrink-0" />
            <span>🧪 Bu İşlemi Test &amp; Simülasyon&apos;da Aç</span>
          </button>

          <button
            type="button"
            data-testid="connect-real-broker-btn"
            onClick={() => {
              onClose();
              onConnectBroker();
            }}
            className="min-h-[40px] px-3.5 py-2 rounded-xl bg-[#141C28] hover:bg-[#1B2638] border border-gold/50 text-gold font-semibold text-xs inline-flex items-center justify-center gap-2 transition-colors"
          >
            <PlugZap className="w-4 h-4 shrink-0" />
            <span>🔌 Gerçek Borsa API Bağla</span>
          </button>
        </div>
      </div>
    </div>
  );
}
