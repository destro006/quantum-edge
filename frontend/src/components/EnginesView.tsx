"use client";

import { useEffect, useState } from "react";
import { Cpu, Play, Send } from "lucide-react";
import { SizeDisplayToggle, useSizeDisplayMode } from "@/components/MT5LotPicker";
import { api } from "@/lib/api";
import { formatDirection, formatSignalStatus } from "@/lib/i18n";
import {
  DEFAULT_TRADE_USD,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
  lotToMarginUsd,
} from "@/lib/lots";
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
    selectedUsdBySymbol,
    setSelectedLot,
    setSelectedUsd,
    setSelectedSymbol,
    setActiveTab,
    executeSignalOrder,
    dispatchSignalWhatsApp,
  } = useTerminalStore();
  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";
  const isTr = locale === "tr";
  const [engines, setEngines] = useState<EngineSpec[]>([]);
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const [usdDrafts, setUsdDrafts] = useState<Record<string, string>>({});
  const [lotDrafts, setLotDrafts] = useState<Record<string, string>>({});

  const resolveRowUsd = (sym: string) => selectedUsdBySymbol[sym] ?? DEFAULT_TRADE_USD;
  const resolveRowLot = (sym: string) => selectedLotBySymbol[sym] ?? getLotSpec(sym).minLot;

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
        <div className="flex flex-wrap items-center gap-2">
          <SizeDisplayToggle />
          <div className="h-8 px-3 rounded bg-long/10 border border-long/35 text-long text-xs font-mono font-semibold flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-long animate-pulse motion-reduce:animate-none" />
            <span>{isTr ? "OTONOM TARAMA AKTİF" : "AUTO-SCAN ACTIVE"}</span>
          </div>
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
              <div className="flex items-center gap-1.5 pt-0.5">
                {!isLotMode ? (
                  <div className="relative w-20 shrink-0">
                    <span className="absolute left-2 top-1/2 -translate-y-1/2 font-mono text-[11px] text-gold font-bold pointer-events-none">
                      $
                    </span>
                    <input
                      type="text"
                      inputMode="decimal"
                      data-testid={`engine-mob-usd-input-${sig.symbol}`}
                      value={usdDrafts[sig.symbol] ?? String(resolveRowUsd(sig.symbol))}
                      onChange={(e) => {
                        const txt = e.target.value.replace(",", ".");
                        setUsdDrafts((p) => ({ ...p, [sig.symbol]: txt }));
                        const parsed = Number(txt);
                        if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                          setSelectedUsd(sig.symbol, parsed);
                        }
                      }}
                      onBlur={() => {
                        const raw = usdDrafts[sig.symbol];
                        const parsed = Number(raw);
                        const clean =
                          raw !== undefined && raw.trim() !== "" && Number.isFinite(parsed)
                            ? Math.max(1, Number(parsed.toFixed(2)))
                            : resolveRowUsd(sig.symbol);
                        setSelectedUsd(sig.symbol, clean);
                        setUsdDrafts((p) => ({ ...p, [sig.symbol]: String(clean) }));
                      }}
                      className="w-full h-8 pl-5 pr-1.5 rounded-lg bg-panel border border-gold/45 font-mono text-xs text-gold font-bold text-center outline-none"
                    />
                  </div>
                ) : (
                  <input
                    type="text"
                    inputMode="decimal"
                    value={lotDrafts[sig.symbol] ?? String(resolveRowLot(sig.symbol))}
                    onChange={(e) => {
                      const txt = e.target.value.replace(",", ".");
                      setLotDrafts((p) => ({ ...p, [sig.symbol]: txt }));
                      const parsed = Number(txt);
                      if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                        setSelectedLot(sig.symbol, parsed);
                      }
                    }}
                    className="w-20 h-8 px-1.5 rounded-lg bg-panel border border-gold/45 font-mono text-xs text-gold font-bold text-center outline-none shrink-0"
                  />
                )}
                <button
                  onClick={() =>
                    void executeSignalOrder(
                      sig,
                      undefined,
                      isLotMode ? resolveRowLot(sig.symbol) : undefined,
                      isLotMode ? undefined : resolveRowUsd(sig.symbol)
                    )
                  }
                  disabled={!sig.can_execute || sig.direction === "NEUTRAL" || sig.status === "BLOCKED"}
                  className={`flex-1 h-8 px-2 rounded-lg border text-[11px] font-semibold inline-flex items-center justify-center gap-1 disabled:opacity-40 ${
                    sig.direction === "SELL"
                      ? "bg-short/20 hover:bg-short/30 border-short/45 text-short"
                      : "bg-long/20 hover:bg-long/30 border-long/45 text-long"
                  }`}
                >
                  <Play className="w-3 h-3 shrink-0" />
                  <span>
                    {isLotMode
                      ? `${formatLotLabel(sig.symbol, resolveRowLot(sig.symbol))} ${sig.direction === "SELL" ? "SELL" : "BUY"}`
                      : `${formatUsdAmount(resolveRowUsd(sig.symbol))} ${sig.direction === "SELL" ? "SELL" : "BUY"}`}
                  </span>
                </button>
                <button
                  onClick={() => void dispatchSignalWhatsApp(sig.id)}
                  className="h-8 px-2.5 rounded-lg bg-elevated border border-hairline text-gold text-[11px] font-medium inline-flex items-center justify-center gap-1 shrink-0"
                >
                  <Send className="w-3 h-3" />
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
                      {!isLotMode ? (
                        <div className="relative">
                          <span className="absolute left-1.5 top-1/2 -translate-y-1/2 font-mono text-[10px] text-gold font-bold pointer-events-none">
                            $
                          </span>
                          <input
                            type="text"
                            inputMode="decimal"
                            data-testid={`engine-usd-input-${sig.symbol}`}
                            aria-label={`${sig.symbol} Dolar Tutarı`}
                            value={usdDrafts[sig.symbol] ?? String(resolveRowUsd(sig.symbol))}
                            onChange={(e) => {
                              const txt = e.target.value.replace(",", ".");
                              setUsdDrafts((p) => ({ ...p, [sig.symbol]: txt }));
                              const parsed = Number(txt);
                              if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                                setSelectedUsd(sig.symbol, parsed);
                              }
                            }}
                            onBlur={() => {
                              const raw = usdDrafts[sig.symbol];
                              const parsed = Number(raw);
                              const clean =
                                raw !== undefined && raw.trim() !== "" && Number.isFinite(parsed)
                                  ? Math.max(1, Number(parsed.toFixed(2)))
                                  : resolveRowUsd(sig.symbol);
                              setSelectedUsd(sig.symbol, clean);
                              setUsdDrafts((p) => ({ ...p, [sig.symbol]: String(clean) }));
                            }}
                            className="w-16 h-7 pl-4 pr-1 rounded bg-canvas border border-gold/45 font-mono text-[11px] text-gold font-bold text-center outline-none"
                          />
                        </div>
                      ) : (
                        <input
                          type="text"
                          inputMode="decimal"
                          data-testid={`engine-lot-input-${sig.symbol}`}
                          aria-label={`${sig.symbol} MT5 Lot`}
                          value={lotDrafts[sig.symbol] ?? String(resolveRowLot(sig.symbol))}
                          onChange={(e) => {
                            const txt = e.target.value.replace(",", ".");
                            setLotDrafts((p) => ({ ...p, [sig.symbol]: txt }));
                            const parsed = Number(txt);
                            if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                              setSelectedLot(sig.symbol, parsed);
                            }
                          }}
                          onBlur={() => {
                            const raw = lotDrafts[sig.symbol];
                            const parsed = Number(raw);
                            if (raw !== undefined && raw.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                              setSelectedLot(sig.symbol, parsed);
                            }
                            setLotDrafts((p) => {
                              const c = { ...p };
                              delete c[sig.symbol];
                              return c;
                            });
                          }}
                          title={`≈ $${lotToMarginUsd(sig.symbol, resolveRowLot(sig.symbol), (sig.entry_low + sig.entry_high) / 2, sig.recommended_leverage || 3).toFixed(2)} teminat`}
                          className="w-16 h-7 px-1 rounded bg-canvas border border-gold/45 font-mono text-[11px] text-gold font-bold text-center outline-none"
                        />
                      )}
                      <button
                        data-testid={`engine-exec-btn-${sig.id}`}
                        onClick={() =>
                          void executeSignalOrder(
                            sig,
                            undefined,
                            isLotMode ? resolveRowLot(sig.symbol) : undefined,
                            isLotMode ? undefined : resolveRowUsd(sig.symbol)
                          )
                        }
                        disabled={!sig.can_execute || sig.direction === "NEUTRAL" || sig.status === "BLOCKED"}
                        className={`px-2 py-1 rounded border font-mono text-[10px] font-semibold inline-flex items-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap ${
                          sig.direction === "SELL"
                            ? "bg-short/20 hover:bg-short/30 border-short/45 text-short"
                            : "bg-long/20 hover:bg-long/30 border-long/45 text-long"
                        }`}
                        title={isTr ? "İşleme Gir" : "Execute Order"}
                      >
                        <Play className="w-3 h-3 shrink-0" />
                        <span>
                          {isLotMode
                            ? `${formatLotLabel(sig.symbol, resolveRowLot(sig.symbol))} ${sig.direction === "SELL" ? "SELL" : "BUY"}`
                            : `${formatUsdAmount(resolveRowUsd(sig.symbol))} ${sig.direction === "SELL" ? "SELL" : "BUY"}`}
                        </span>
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
