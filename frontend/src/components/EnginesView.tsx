"use client";

import { memo, useEffect, useMemo, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { ChevronDown, ChevronUp, Cpu, Flame, Play, Send, Zap } from "lucide-react";
import { SizeDisplayToggle, useSizeDisplayMode } from "@/components/MT5LotPicker";
import { api } from "@/lib/api";
import { formatDirection, formatSignalStatus, type Locale } from "@/lib/i18n";
import {
  DEFAULT_TRADE_USD,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
  lotToMarginUsd,
} from "@/lib/lots";
import { normalizeDecimalDraft, parseLocaleNumber } from "@/lib/num";
import type { SignalRecord, SignalStyle } from "@/lib/types";
import { useEngineVersion } from "@/lib/version";
import { useTerminalStore } from "@/store/useTerminalStore";

interface EngineSpec {
  key: string;
  name: string;
  description: string;
}

type EngineFilterMode = "ACTIVE_LIVE" | "QUALIFIED" | "ALL";

function getStyleMeta(style: SignalStyle | undefined, isTr: boolean): {
  label: string;
  cls: string;
} {
  const st = (style || "INTRADAY").toUpperCase();
  if (st === "SCALP") {
    return {
      label: isTr ? "⚡ Scalp (5D)" : "⚡ Scalp (5m)",
      cls: "bg-sky-500/12 border-sky-400/40 text-sky-300",
    };
  }
  if (st === "SWING") {
    return {
      label: "🌊 Swing (4S)",
      cls: "bg-purple-500/12 border-purple-400/40 text-purple-300",
    };
  }
  return {
    label: isTr ? "⏱ Gün İçi (15D)" : "⏱ Intraday (15m)",
    cls: "bg-gold/12 border-gold/40 text-gold",
  };
}

const LivePriceCell = memo(function LivePriceCell({
  symbol,
  styleKey,
  decimals,
  fallbackPrice,
}: {
  symbol: string;
  styleKey: string;
  decimals: number;
  fallbackPrice: number;
}) {
  const tick = useTerminalStore((s) => s.latestTicks[symbol]);
  const prevPriceRef = useRef<number | null>(null);
  const [flashTone, setFlashTone] = useState<"up" | "down" | null>(null);

  const price = tick?.price ?? fallbackPrice;
  const chg = tick?.change_24h_pct ?? 0;
  const isClosed = tick?.status === "MARKET_CLOSED" || tick?.market_open === false;

  useEffect(() => {
    if (!price || price <= 0) return;
    const prev = prevPriceRef.current;
    prevPriceRef.current = price;
    if (prev !== null && prev !== price) {
      setFlashTone(price > prev ? "up" : "down");
      const timer = window.setTimeout(() => setFlashTone(null), 300);
      return () => window.clearTimeout(timer);
    }
  }, [price]);

  const flashCls =
    flashTone === "up"
      ? "bg-long/20 text-long"
      : flashTone === "down"
        ? "bg-short/20 text-short"
        : "text-ink";

  return (
    <div
      data-testid={`engine-live-price-${symbol}-${styleKey}`}
      className={`inline-flex flex-col items-end font-mono tabular-nums px-1.5 py-0.5 rounded transition-colors duration-200 ${flashCls}`}
    >
      <span className="text-xs font-semibold">
        {price > 0 ? price.toFixed(decimals) : "—"}
      </span>
      <span className="text-[10px] leading-tight flex items-center gap-1">
        {isClosed ? (
          <span className="text-indigo-300">🌙 Kapalı</span>
        ) : (
          <span className={chg >= 0 ? "text-long" : "text-short"}>
            {chg >= 0 ? "+" : ""}
            {chg.toFixed(2)}%
          </span>
        )}
      </span>
    </div>
  );
});

const EngineDesktopRow = memo(function EngineDesktopRow({
  sig,
  decimals,
  locale,
  isTr,
  isLotMode,
  rowUsd,
  rowLot,
  onSelectCard,
  onUsdCommit,
  onLotCommit,
  onExecute,
  onWhatsApp,
}: {
  sig: SignalRecord;
  decimals: number;
  locale: Locale;
  isTr: boolean;
  isLotMode: boolean;
  rowUsd: number;
  rowLot: number;
  onSelectCard: (s: SignalRecord) => void;
  onUsdCommit: (sym: string, usd: number) => void;
  onLotCommit: (sym: string, lot: number) => void;
  onExecute: (s: SignalRecord, lot?: number, usd?: number) => void;
  onWhatsApp: (id: string) => void;
}) {
  const [usdDraft, setUsdDraft] = useState<string>(() => String(rowUsd));
  const [lotDraft, setLotDraft] = useState<string>(() => String(rowLot));

  useEffect(() => {
    setUsdDraft(String(rowUsd));
  }, [rowUsd]);

  useEffect(() => {
    setLotDraft(String(rowLot));
  }, [rowLot]);

  const styleKey = sig.style || "INTRADAY";
  const styleMeta = getStyleMeta(sig.style, isTr);
  const entryMid = (sig.entry_low + sig.entry_high) / 2;

  return (
    <tr className="hover:bg-elevated/40">
      <td className="py-2 px-3 font-mono font-semibold text-ink whitespace-nowrap">
        <button
          type="button"
          onClick={() => onSelectCard(sig)}
          className="hover:text-gold underline-offset-2 hover:underline"
        >
          {sig.symbol}
        </button>
      </td>
      <td className="py-2 px-2 whitespace-nowrap">
        <span
          data-testid={`engine-style-badge-${sig.symbol}-${styleKey}`}
          className={`inline-flex items-center px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold ${styleMeta.cls}`}
        >
          {styleMeta.label}
        </span>
      </td>
      <td className="py-2 px-2 text-right whitespace-nowrap">
        <LivePriceCell
          symbol={sig.symbol}
          styleKey={styleKey}
          decimals={decimals}
          fallbackPrice={entryMid}
        />
      </td>
      <td className="py-2 px-2 text-muted whitespace-nowrap">{sig.engine_key}</td>
      <td
        className={`py-2 px-2 font-mono font-semibold whitespace-nowrap ${
          sig.direction === "BUY"
            ? "text-long"
            : sig.direction === "SELL"
              ? "text-short"
              : "text-muted"
        }`}
      >
        {formatDirection(sig.direction, locale)}
      </td>
      <td className="py-2 px-2 font-mono whitespace-nowrap">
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
      <td className="py-2 px-3 text-muted max-w-xs xl:max-w-md truncate">
        {sig.pattern_name} — {sig.block_reason || sig.ai_news_check}
      </td>
      <td className="py-2 px-3 text-right whitespace-nowrap">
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
                value={usdDraft}
                onChange={(e) => {
                  const txt = normalizeDecimalDraft(e.target.value);
                  setUsdDraft(txt);
                  if (txt.endsWith(".")) return;
                  const parsed = parseLocaleNumber(txt);
                  if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                    onUsdCommit(sig.symbol, parsed);
                  }
                }}
                onBlur={() => {
                  const parsed = parseLocaleNumber(usdDraft);
                  const clean =
                    usdDraft.trim() !== "" && Number.isFinite(parsed)
                      ? Math.max(1, Number(parsed.toFixed(2)))
                      : rowUsd;
                  onUsdCommit(sig.symbol, clean);
                  setUsdDraft(String(clean));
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
              value={lotDraft}
              onChange={(e) => {
                const txt = normalizeDecimalDraft(e.target.value);
                setLotDraft(txt);
                if (txt.endsWith(".")) return;
                const parsed = parseLocaleNumber(txt);
                if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                  onLotCommit(sig.symbol, parsed);
                }
              }}
              onBlur={() => {
                const parsed = parseLocaleNumber(lotDraft);
                if (lotDraft.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                  onLotCommit(sig.symbol, parsed);
                } else {
                  setLotDraft(String(rowLot));
                }
              }}
              title={`≈ $${lotToMarginUsd(sig.symbol, rowLot, entryMid || 1, sig.recommended_leverage || 3).toFixed(2)} teminat`}
              className="w-16 h-7 px-1 rounded bg-canvas border border-gold/45 font-mono text-[11px] text-gold font-bold text-center outline-none"
            />
          )}
          <button
            type="button"
            data-testid={`engine-exec-btn-${sig.id}`}
            onClick={() =>
              onExecute(
                sig,
                isLotMode ? rowLot : undefined,
                isLotMode ? undefined : rowUsd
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
                ? `${formatLotLabel(sig.symbol, rowLot)} ${sig.direction === "SELL" ? "SELL" : "BUY"}`
                : `${formatUsdAmount(rowUsd)} ${sig.direction === "SELL" ? "SELL" : "BUY"}`}
            </span>
          </button>
          <button
            type="button"
            onClick={() => onWhatsApp(sig.id)}
            className="p-1.5 rounded bg-elevated hover:bg-gold/20 border border-hairline text-gold"
            title={isTr ? "WhatsApp Gönder" : "Send WhatsApp Alert"}
          >
            <Send className="w-3 h-3" />
          </button>
        </div>
      </td>
    </tr>
  );
});

const EngineMobileCard = memo(function EngineMobileCard({
  sig,
  decimals,
  locale,
  isTr,
  isLotMode,
  rowUsd,
  rowLot,
  onSelectCard,
  onUsdCommit,
  onLotCommit,
  onExecute,
  onWhatsApp,
}: {
  sig: SignalRecord;
  decimals: number;
  locale: Locale;
  isTr: boolean;
  isLotMode: boolean;
  rowUsd: number;
  rowLot: number;
  onSelectCard: (s: SignalRecord) => void;
  onUsdCommit: (sym: string, usd: number) => void;
  onLotCommit: (sym: string, lot: number) => void;
  onExecute: (s: SignalRecord, lot?: number, usd?: number) => void;
  onWhatsApp: (id: string) => void;
}) {
  const [usdDraft, setUsdDraft] = useState<string>(() => String(rowUsd));
  const [lotDraft, setLotDraft] = useState<string>(() => String(rowLot));

  useEffect(() => {
    setUsdDraft(String(rowUsd));
  }, [rowUsd]);

  useEffect(() => {
    setLotDraft(String(rowLot));
  }, [rowLot]);

  const styleKey = sig.style || "INTRADAY";
  const styleMeta = getStyleMeta(sig.style, isTr);
  const entryMid = (sig.entry_low + sig.entry_high) / 2;

  return (
    <div className="p-3 rounded-xl bg-canvas border border-hairline space-y-2 text-xs">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
          <button
            type="button"
            onClick={() => onSelectCard(sig)}
            className="font-mono font-bold text-ink hover:text-gold"
          >
            {sig.symbol}
          </button>
          <span
            className={`px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold ${styleMeta.cls}`}
          >
            {styleMeta.label}
          </span>
        </div>
        <LivePriceCell
          symbol={sig.symbol}
          styleKey={`mob-${styleKey}`}
          decimals={decimals}
          fallbackPrice={entryMid}
        />
      </div>

      <div className="flex items-center justify-between text-[11px] font-mono text-muted">
        <div className="flex items-center gap-1.5">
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
          <span>· 1:{sig.rr_ratio} R:R</span>
        </div>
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
              value={usdDraft}
              onChange={(e) => {
                const txt = normalizeDecimalDraft(e.target.value);
                setUsdDraft(txt);
                if (txt.endsWith(".")) return;
                const parsed = parseLocaleNumber(txt);
                if (txt.trim() !== "" && Number.isFinite(parsed) && parsed >= 1) {
                  onUsdCommit(sig.symbol, parsed);
                }
              }}
              onBlur={() => {
                const parsed = parseLocaleNumber(usdDraft);
                const clean =
                  usdDraft.trim() !== "" && Number.isFinite(parsed)
                    ? Math.max(1, Number(parsed.toFixed(2)))
                    : rowUsd;
                onUsdCommit(sig.symbol, clean);
                setUsdDraft(String(clean));
              }}
              className="w-full h-8 pl-5 pr-1.5 rounded-lg bg-panel border border-gold/45 font-mono text-xs text-gold font-bold text-center outline-none"
            />
          </div>
        ) : (
          <input
            type="text"
            inputMode="decimal"
            value={lotDraft}
            onChange={(e) => {
              const txt = normalizeDecimalDraft(e.target.value);
              setLotDraft(txt);
              if (txt.endsWith(".")) return;
              const parsed = parseLocaleNumber(txt);
              if (txt.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                onLotCommit(sig.symbol, parsed);
              }
            }}
            className="w-20 h-8 px-1.5 rounded-lg bg-panel border border-gold/45 font-mono text-xs text-gold font-bold text-center outline-none shrink-0"
          />
        )}
        <button
          type="button"
          onClick={() =>
            onExecute(
              sig,
              isLotMode ? rowLot : undefined,
              isLotMode ? undefined : rowUsd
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
              ? `${formatLotLabel(sig.symbol, rowLot)} ${sig.direction === "SELL" ? "SELL" : "BUY"}`
              : `${formatUsdAmount(rowUsd)} ${sig.direction === "SELL" ? "SELL" : "BUY"}`}
          </span>
        </button>
        <button
          type="button"
          onClick={() => onWhatsApp(sig.id)}
          className="h-8 px-2.5 rounded-lg bg-elevated border border-hairline text-gold text-[11px] font-medium inline-flex items-center justify-center gap-1 shrink-0"
        >
          <Send className="w-3 h-3" />
        </button>
      </div>
    </div>
  );
});

export function EnginesView() {
  const {
    signals,
    styleSignals,
    signalsByStyle,
    instruments,
    locale,
    wsConnected,
    lastSignalCycleMs,
    perfCycleMs,
    selectedLotBySymbol,
    selectedUsdBySymbol,
    setSelectedLot,
    setSelectedUsd,
    selectSignalCard,
    executeSignalOrder,
    dispatchSignalWhatsApp,
  } = useTerminalStore(
    useShallow((s) => ({
      signals: s.signals,
      styleSignals: s.styleSignals,
      signalsByStyle: s.signalsByStyle,
      instruments: s.instruments,
      locale: s.locale,
      wsConnected: s.wsConnected,
      lastSignalCycleMs: s.lastSignalCycleMs,
      perfCycleMs: s.perfMetrics?.stream?.cycle_ms,
      selectedLotBySymbol: s.selectedLotBySymbol,
      selectedUsdBySymbol: s.selectedUsdBySymbol,
      setSelectedLot: s.setSelectedLot,
      setSelectedUsd: s.setSelectedUsd,
      selectSignalCard: s.selectSignalCard,
      executeSignalOrder: s.executeSignalOrder,
      dispatchSignalWhatsApp: s.dispatchSignalWhatsApp,
    }))
  );

  // Primitive string selector — only changes when a market actually opens/closes (never on 250ms price ticks!)
  const closedSymbolsKey = useTerminalStore((s) =>
    Object.values(s.latestTicks)
      .filter((t) => t.status === "MARKET_CLOSED" || t.market_open === false)
      .map((t) => t.symbol)
      .sort()
      .join(",")
  );

  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";
  const isTr = locale === "tr";
  const [engines, setEngines] = useState<EngineSpec[]>([]);
  const [filterMode, setFilterMode] = useState<EngineFilterMode>("ACTIVE_LIVE");
  const [showCollapsedInactive, setShowCollapsedInactive] = useState(false);

  useEffect(() => {
    void api.get<EngineSpec[]>("/api/engines").then(setEngines).catch(() => {});
  }, [locale]);

  const decimalsBySym = useMemo(() => {
    const map: Record<string, number> = {};
    for (const inst of instruments) {
      map[inst.symbol] = inst.decimals;
    }
    return map;
  }, [instruments]);

  const closedSet = useMemo(
    () => new Set(closedSymbolsKey ? closedSymbolsKey.split(",") : []),
    [closedSymbolsKey]
  );

  const dedupedSignals = useMemo(() => {
    const raw =
      signalsByStyle.ALL && signalsByStyle.ALL.length > 0
        ? signalsByStyle.ALL
        : styleSignals.length > 0
          ? styleSignals
          : signals;
    const seen = new Map<string, SignalRecord>();
    for (const sig of raw) {
      const k = `${sig.symbol}:${sig.style || "INTRADAY"}`;
      if (!seen.has(k)) seen.set(k, sig);
    }
    return Array.from(seen.values());
  }, [signalsByStyle.ALL, styleSignals, signals]);

  const { visibleRows, collapsedRows, qualifiedCount } = useMemo(() => {
    const sortSmart = (arr: SignalRecord[]) =>
      [...arr].sort((a, b) => {
        const aQual = a.status === "QUALIFIED" ? 1 : 0;
        const bQual = b.status === "QUALIFIED" ? 1 : 0;
        if (bQual !== aQual) return bQual - aQual;
        const aOpen = closedSet.has(a.symbol) ? 0 : 1;
        const bOpen = closedSet.has(b.symbol) ? 0 : 1;
        if (bOpen !== aOpen) return bOpen - aOpen;
        if (b.confidence !== a.confidence) return b.confidence - a.confidence;
        return b.rr_ratio - a.rr_ratio;
      });

    const qualCnt = dedupedSignals.filter((s) => s.status === "QUALIFIED").length;

    if (filterMode === "QUALIFIED") {
      return {
        visibleRows: sortSmart(dedupedSignals.filter((s) => s.status === "QUALIFIED")),
        collapsedRows: [] as SignalRecord[],
        qualifiedCount: qualCnt,
      };
    }

    if (filterMode === "ALL") {
      return {
        visibleRows: sortSmart(dedupedSignals),
        collapsedRows: [] as SignalRecord[],
        qualifiedCount: qualCnt,
      };
    }

    // Default `ACTIVE_LIVE`: Qualified + Open/Active markets at top; Closed & Quarantined/Blocked collapsed below
    const active: SignalRecord[] = [];
    const inactive: SignalRecord[] = [];
    for (const sig of dedupedSignals) {
      const isClosed = closedSet.has(sig.symbol);
      const isBlockedOrQuarantined =
        sig.status === "BLOCKED" ||
        String(sig.block_reason || "").toLowerCase().includes("karantina") ||
        String(sig.block_reason || "").toLowerCase().includes("piyasa kapalı");
      if (!isClosed && !isBlockedOrQuarantined) {
        active.push(sig);
      } else {
        inactive.push(sig);
      }
    }

    if (active.length === 0) {
      return {
        visibleRows: sortSmart(dedupedSignals),
        collapsedRows: [] as SignalRecord[],
        qualifiedCount: qualCnt,
      };
    }

    return {
      visibleRows: sortSmart(active),
      collapsedRows: sortSmart(inactive),
      qualifiedCount: qualCnt,
    };
  }, [dedupedSignals, closedSet, filterMode]);

  const { version: engineVersion } = useEngineVersion();
  const cycleMs = Number(perfCycleMs || lastSignalCycleMs || 4.2);

  const resolveRowUsd = (sym: string) => selectedUsdBySymbol[sym] ?? DEFAULT_TRADE_USD;
  const resolveRowLot = (sym: string) => selectedLotBySymbol[sym] ?? getLotSpec(sym).minLot;

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 sm:space-y-5 bg-canvas">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-ink">
            {isTr ? "Pariteye Özel Strateji Motorları" : "Pair-Specific Strategy Registry"}
          </h1>
          <p className="text-xs text-muted">
            {isTr
              ? `80-parite çoklu borsa havuzu + 17 çekirdek akış × 3 stil (Scalp 5D · Gün İçi 15D · Swing 4S) Quant ${engineVersion} (Orderflow + SMC + Meta-Label) onayı.`
              : `80-pair multi-exchange universe + 17 core streams × 3 styles (Scalp 5m · Intraday 15m · Swing 4H) with Quant ${engineVersion} (Orderflow + SMC + Meta-Label).`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <SizeDisplayToggle />
          <div
            data-testid="engine-speed-badge"
            className="h-8 px-3 rounded bg-long/10 border border-long/35 text-long text-xs font-mono font-semibold flex items-center gap-1.5"
          >
            <Zap className="w-3.5 h-3.5 text-gold shrink-0" />
            <span>
              {isTr
                ? `⚡ Motor Hızı: ${cycleMs.toFixed(1)}ms · ${wsConnected ? "Canlı WS" : "Aktif"}`
                : `⚡ Engine: ${cycleMs.toFixed(1)}ms · ${wsConnected ? "Live WS" : "Active"}`}
            </span>
          </div>
        </div>
      </div>

      {/* 3 Strategy Engine Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {engines.map((eng) => {
          const engSignals = dedupedSignals.filter((s) => s.engine_key === eng.key);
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
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-ink">
              {isTr ? "Canlı Değerlendirilen Sinyaller" : "Live Evaluated Signals"}
            </span>
            <span className="text-[11px] font-mono text-muted">
              ({visibleRows.length} {isTr ? "aktif gösteriliyor" : "shown"})
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="engine-filter-active"
              onClick={() => setFilterMode("ACTIVE_LIVE")}
              className={`px-2.5 py-1 rounded text-[11px] font-mono inline-flex items-center gap-1 border transition-colors ${
                filterMode === "ACTIVE_LIVE"
                  ? "bg-gold/15 border-gold/50 text-gold font-semibold"
                  : "bg-canvas border-hairline text-muted hover:text-ink"
              }`}
            >
              <Flame className="w-3 h-3 text-gold" />
              <span>{isTr ? "🔥 Canlı & Aktif" : "🔥 Live & Active"}</span>
            </button>
            <button
              type="button"
              data-testid="engine-filter-qualified"
              onClick={() => setFilterMode("QUALIFIED")}
              className={`px-2.5 py-1 rounded text-[11px] font-mono border transition-colors ${
                filterMode === "QUALIFIED"
                  ? "bg-long/15 border-long/50 text-long font-semibold"
                  : "bg-canvas border-hairline text-muted hover:text-ink"
              }`}
            >
              {isTr ? `✅ Onaylılar (${qualifiedCount})` : `✅ Qualified (${qualifiedCount})`}
            </button>
            <button
              type="button"
              data-testid="engine-filter-all"
              onClick={() => setFilterMode("ALL")}
              className={`px-2.5 py-1 rounded text-[11px] font-mono border transition-colors ${
                filterMode === "ALL"
                  ? "bg-elevated border-hairline text-ink font-semibold"
                  : "bg-canvas border-hairline text-muted hover:text-ink"
              }`}
            >
              {isTr ? `Tümü (${dedupedSignals.length})` : `All (${dedupedSignals.length})`}
            </button>
          </div>
        </div>

        {/* Mobile Signal Cards (< md) */}
        <div className="md:hidden p-3 space-y-2">
          {visibleRows.map((sig) => (
            <EngineMobileCard
              key={`${sig.symbol}:${sig.style || "INTRADAY"}`}
              sig={sig}
              decimals={decimalsBySym[sig.symbol] ?? 2}
              locale={locale}
              isTr={isTr}
              isLotMode={isLotMode}
              rowUsd={resolveRowUsd(sig.symbol)}
              rowLot={resolveRowLot(sig.symbol)}
              onSelectCard={(s) => void selectSignalCard(s)}
              onUsdCommit={setSelectedUsd}
              onLotCommit={setSelectedLot}
              onExecute={(s, lot, usd) => void executeSignalOrder(s, undefined, lot, usd)}
              onWhatsApp={(id) => void dispatchSignalWhatsApp(id)}
            />
          ))}
        </div>

        {/* Desktop Table (md+) */}
        <div className="hidden md:block overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-canvas text-muted border-b border-hairline">
              <tr>
                <th className="py-2 px-3 font-medium">{isTr ? "Parite" : "Pair"}</th>
                <th className="py-2 px-2 font-medium">{isTr ? "Stil" : "Style"}</th>
                <th className="py-2 px-2 font-medium text-right">{isTr ? "Canlı Fiyat" : "Live Price"}</th>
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
              {visibleRows.map((sig) => (
                <EngineDesktopRow
                  key={`${sig.symbol}:${sig.style || "INTRADAY"}`}
                  sig={sig}
                  decimals={decimalsBySym[sig.symbol] ?? 2}
                  locale={locale}
                  isTr={isTr}
                  isLotMode={isLotMode}
                  rowUsd={resolveRowUsd(sig.symbol)}
                  rowLot={resolveRowLot(sig.symbol)}
                  onSelectCard={(s) => void selectSignalCard(s)}
                  onUsdCommit={setSelectedUsd}
                  onLotCommit={setSelectedLot}
                  onExecute={(s, lot, usd) => void executeSignalOrder(s, undefined, lot, usd)}
                  onWhatsApp={(id) => void dispatchSignalWhatsApp(id)}
                />
              ))}
            </tbody>
          </table>
        </div>

        {/* Collapsible Closed-Market & Quarantined Section */}
        {collapsedRows.length > 0 && (
          <div className="border-t border-hairline bg-canvas/60">
            <button
              type="button"
              data-testid="engine-collapsed-inactive-toggle"
              onClick={() => setShowCollapsedInactive((v) => !v)}
              className="w-full px-4 py-2.5 flex items-center justify-between text-xs font-mono text-muted hover:text-ink transition-colors"
            >
              <span>
                {isTr
                  ? `🌙 Kapalı & Karantinadaki Satırlar (${collapsedRows.length})`
                  : `🌙 Closed Market & Quarantined Rows (${collapsedRows.length})`}
              </span>
              {showCollapsedInactive ? (
                <ChevronUp className="w-4 h-4 text-gold" />
              ) : (
                <ChevronDown className="w-4 h-4 text-muted" />
              )}
            </button>

            {showCollapsedInactive && (
              <>
                <div className="md:hidden p-3 pt-0 space-y-2 opacity-80">
                  {collapsedRows.map((sig) => (
                    <EngineMobileCard
                      key={`col-mob-${sig.symbol}:${sig.style || "INTRADAY"}`}
                      sig={sig}
                      decimals={decimalsBySym[sig.symbol] ?? 2}
                      locale={locale}
                      isTr={isTr}
                      isLotMode={isLotMode}
                      rowUsd={resolveRowUsd(sig.symbol)}
                      rowLot={resolveRowLot(sig.symbol)}
                      onSelectCard={(s) => void selectSignalCard(s)}
                      onUsdCommit={setSelectedUsd}
                      onLotCommit={setSelectedLot}
                      onExecute={(s, lot, usd) => void executeSignalOrder(s, undefined, lot, usd)}
                      onWhatsApp={(id) => void dispatchSignalWhatsApp(id)}
                    />
                  ))}
                </div>
                <div className="hidden md:block overflow-x-auto opacity-80 border-t border-hairline/50">
                  <table className="w-full text-left border-collapse text-xs">
                    <tbody className="divide-y divide-hairline/50">
                      {collapsedRows.map((sig) => (
                        <EngineDesktopRow
                          key={`col-desk-${sig.symbol}:${sig.style || "INTRADAY"}`}
                          sig={sig}
                          decimals={decimalsBySym[sig.symbol] ?? 2}
                          locale={locale}
                          isTr={isTr}
                          isLotMode={isLotMode}
                          rowUsd={resolveRowUsd(sig.symbol)}
                          rowLot={resolveRowLot(sig.symbol)}
                          onSelectCard={(s) => void selectSignalCard(s)}
                          onUsdCommit={setSelectedUsd}
                          onLotCommit={setSelectedLot}
                          onExecute={(s, lot, usd) => void executeSignalOrder(s, undefined, lot, usd)}
                          onWhatsApp={(id) => void dispatchSignalWhatsApp(id)}
                        />
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
