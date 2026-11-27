"use client";

import { useEffect, useState } from "react";
import { Cpu, Play, Send } from "lucide-react";
import { api } from "@/lib/api";
import { formatDirection, formatSignalStatus } from "@/lib/i18n";
import { formatLotLabel, getLotSpec } from "@/lib/lots";
import { useTerminalStore } from "@/store/useTerminalStore";

interface EngineSpec {
  key: string;
  name: string;
  description: string;
}

export function EnginesView() {
  const {
    signals,
    locale,
    selectedLotBySymbol,
    setSelectedLot,
    setSelectedSymbol,
    setActiveTab,
    executeSignalOrder,
    dispatchSignalWhatsApp,
  } = useTerminalStore();
  const isTr = locale === "tr";
  const [engines, setEngines] = useState<EngineSpec[]>([]);
  const [statusFilter, setStatusFilter] = useState<string>("ALL");

  useEffect(() => {
    void api.get<EngineSpec[]>("/api/engines").then(setEngines).catch(() => {});
  }, [locale]);

  const filtered = signals.filter(
    (s) => statusFilter === "ALL" || s.status === statusFilter
  );

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 sm:space-y-5 bg-canvas">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-ink">
            {isTr ? "Pariteye Özel Strateji Motorları" : "Pair-Specific Strategy Registry"}
          </h1>
          <p className="text-xs text-muted">
            {isTr
              ? "Kripto hacim/sıkışma, Altın SMC/ICT killzone ve Forex ORB/ADX yapısına göre ayarlanmış algoritmik motorlar."
              : "Dedicated algorithmic engines tuned to Crypto orderflow, Gold SMC/ICT killzones, and Forex ORB/ADX structure."}
          </p>
        </div>
        <div className="h-8 px-3 rounded bg-long/10 border border-long/35 text-long text-xs font-mono font-semibold flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-long animate-pulse motion-reduce:animate-none" />
          <span>{isTr ? "OTONOM TARAMA AKTİF" : "AUTO-SCAN ACTIVE"}</span>
        </div>
      </div>

      {/* 3 Strategy Engine Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {engines.map((eng) => {
          const engSignals = signals.filter((s) => s.engine_key === eng.key);
          const qual = engSignals.filter((s) => s.status === "QUALIFIED").length;
          return (
            <div
              key={eng.key}
              className="p-4 rounded bg-panel border border-hairline space-y-2"
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Cpu className="w-4 h-4 text-gold" />
                  <span className="text-sm font-semibold text-ink">{eng.name}</span>
                </div>
                <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-elevated border border-hairline text-long">
                  {qual} {isTr ? "Onaylı" : "Qualified"}
                </span>
              </div>
              <p className="text-xs text-muted leading-relaxed">{eng.description}</p>
            </div>
          );
        })}
      </div>

      {/* Signal Table */}
      <div className="rounded bg-panel border border-hairline overflow-hidden">
        <div className="px-4 py-2.5 border-b border-hairline flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-ink">
            {isTr ? "Değerlendirilen Sinyaller" : "Evaluated Signals"}
          </span>
          <div className="flex items-center gap-1.5">
            {[
              { id: "ALL", tr: "Tümü", en: "ALL" },
              { id: "QUALIFIED", tr: "ONAYLI", en: "QUALIFIED" },
              { id: "MONITORING", tr: "İZLENİYOR", en: "MONITORING" },
              { id: "BLOCKED", tr: "ENGELLENDİ", en: "BLOCKED" },
            ].map((st) => (
              <button
                key={st.id}
                onClick={() => setStatusFilter(st.id)}
                className={`px-2 py-0.5 rounded text-[11px] font-mono ${
                  statusFilter === st.id
                    ? "bg-elevated text-ink border border-hairline"
                    : "text-muted hover:text-ink"
                }`}
              >
                {isTr ? st.tr : st.en}
              </button>
            ))}
          </div>
        </div>

        {/* Mobile Signal Cards (< md) */}
        <div className="md:hidden p-3 space-y-2">
          {filtered.map((sig) => (
            <div key={sig.id} className="p-3 rounded-xl bg-canvas border border-hairline space-y-2 text-xs">
              <div className="flex items-center justify-between gap-2">
                <button
                  onClick={() => {
                    setSelectedSymbol(sig.symbol);
                    setActiveTab("terminal");
                  }}
                  className="font-mono font-bold text-ink hover:text-gold"
                >
                  {sig.symbol}
                </button>
                <div className="flex items-center gap-1.5 font-mono">
                  <span
                    className={
                      sig.direction === "BUY"
                        ? "text-long font-bold"
                        : sig.direction === "SELL"
                          ? "text-short font-bold"
                          : "text-muted"
                    }
                  >
                    {formatDirection(sig.direction, locale)}
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] ${
                      sig.status === "QUALIFIED"
                        ? "bg-long/15 text-long"
                        : sig.status === "BLOCKED"
                          ? "bg-short/15 text-short"
                          : "bg-elevated text-muted"
                    }`}
                  >
                    {formatSignalStatus(sig.status, locale)}
                  </span>
                </div>
              </div>
              <div className="flex items-center justify-between text-[11px] font-mono text-muted">
                <span>{sig.engine_key} · 1:{sig.rr_ratio} R:R</span>
                <span className="text-gold font-bold">%{sig.confidence}</span>
              </div>
              <div className="text-[11px] text-muted line-clamp-2">
                {sig.pattern_name} — {sig.block_reason || sig.ai_news_check}
              </div>
              <div className="grid grid-cols-2 gap-1.5 pt-0.5">
                <button
                  onClick={() => void executeSignalOrder(sig)}
                  disabled={!sig.can_execute || sig.direction === "NEUTRAL" || sig.status === "BLOCKED"}
                  className="h-8 rounded-lg bg-long/15 hover:bg-long/25 border border-long/40 text-long text-[11px] font-semibold inline-flex items-center justify-center gap-1 disabled:opacity-40"
                >
                  <Play className="w-3 h-3" />
                  <span>{isTr ? "İşleme Gir" : "Execute"}</span>
                </button>
                <button
                  onClick={() => void dispatchSignalWhatsApp(sig.id)}
                  className="h-8 rounded-lg bg-elevated border border-hairline text-gold text-[11px] font-medium inline-flex items-center justify-center gap-1"
                >
                  <Send className="w-3 h-3" />
                  <span>WhatsApp</span>
                </button>
              </div>
            </div>
          ))}
        </div>

        <div className="hidden md:block overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-canvas text-muted border-b border-hairline">
              <tr>
                <th className="py-2 px-3 font-medium">{isTr ? "Parite" : "Pair"}</th>
                <th className="py-2 px-2 font-medium">{isTr ? "Motor" : "Engine"}</th>
                <th className="py-2 px-2 font-medium">{isTr ? "Yön" : "Side"}</th>
                <th className="py-2 px-2 font-medium">{isTr ? "Durum" : "Status"}</th>
                <th className="py-2 px-2 font-medium text-right">{isTr ? "Skor" : "Score"}</th>
                <th className="py-2 px-2 font-medium text-right">R:R</th>
                <th className="py-2 px-3 font-medium">{isTr ? "Formasyon & AI Onayı" : "Pattern & Confluence"}</th>
                <th className="py-2 px-3 font-medium text-right">{isTr ? "İşlemler" : "Actions"}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/60">
              {filtered.map((sig) => (
                <tr key={sig.id} className="hover:bg-elevated/40">
                  <td className="py-2 px-3 font-mono font-semibold text-ink">
                    <button
                      onClick={() => {
                        setSelectedSymbol(sig.symbol);
                        setActiveTab("terminal");
                      }}
                      className="hover:text-gold underline-offset-2 hover:underline"
                    >
                      {sig.symbol}
                    </button>
                  </td>
                  <td className="py-2 px-2 text-muted">{sig.engine_key}</td>
                  <td
                    className={`py-2 px-2 font-mono font-semibold ${
                      sig.direction === "BUY"
                        ? "text-long"
                        : sig.direction === "SELL"
                          ? "text-short"
                          : "text-muted"
                    }`}
                  >
                    {formatDirection(sig.direction, locale)}
                  </td>
                  <td className="py-2 px-2 font-mono">
                    <span
                      className={`px-1.5 py-0.5 rounded text-[10px] ${
                        sig.status === "QUALIFIED"
                          ? "bg-long/15 text-long"
                          : sig.status === "BLOCKED"
                            ? "bg-short/15 text-short"
                            : "bg-elevated text-muted"
                      }`}
                    >
                      {formatSignalStatus(sig.status, locale)}
                    </span>
                  </td>
                  <td className="py-2 px-2 text-right font-mono font-bold tabular-nums text-ink">
                    %{sig.confidence}
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums text-gold">
                    1:{sig.rr_ratio}
                  </td>
                  <td className="py-2 px-3 text-muted max-w-md truncate">
                    {sig.pattern_name} — {sig.block_reason || sig.ai_news_check}
                  </td>
                  <td className="py-2 px-3 text-right">
                    <div className="inline-flex items-center gap-1.5">
                      <input
                        type="number"
                        step={getLotSpec(sig.symbol).microStep}
                        min={getLotSpec(sig.symbol).microMinLot}
                        value={selectedLotBySymbol[sig.symbol] ?? getLotSpec(sig.symbol).minLot}
                        onChange={(e) =>
                          setSelectedLot(sig.symbol, Number(e.target.value) || getLotSpec(sig.symbol).minLot)
                        }
                        aria-label={`${sig.symbol} MT5 Lot`}
                        className="w-16 h-7 px-1 rounded bg-canvas border border-gold/45 font-mono text-[11px] text-gold font-bold text-center"
                      />
                      <button
                        onClick={() =>
                          void executeSignalOrder(
                            sig,
                            undefined,
                            selectedLotBySymbol[sig.symbol] ?? getLotSpec(sig.symbol).minLot
                          )
                        }
                        disabled={!sig.can_execute || sig.direction === "NEUTRAL" || sig.status === "BLOCKED"}
                        className="px-2 py-1 rounded bg-elevated hover:bg-long/20 border border-hairline text-long font-mono text-[10px] font-semibold inline-flex items-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed"
                        title={isTr ? "İşleme Gir" : "Execute Order"}
                      >
                        <Play className="w-3 h-3" />
                        <span>{formatLotLabel(sig.symbol, selectedLotBySymbol[sig.symbol] ?? getLotSpec(sig.symbol).minLot)}</span>
                      </button>
                      <button
                        onClick={() => void dispatchSignalWhatsApp(sig.id)}
                        className="p-1.5 rounded bg-elevated hover:bg-gold/20 border border-hairline text-gold"
                        title={isTr ? "WhatsApp Gönder" : "Send WhatsApp Alert"}
                      >
                        <Send className="w-3 h-3" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
