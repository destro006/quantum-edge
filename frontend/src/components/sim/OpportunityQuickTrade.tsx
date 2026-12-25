"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { LocaleNumberInput } from "@/lib/num";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { ArrowDownRight, ArrowUpRight, Zap } from "lucide-react";
import type { SimOpportunity } from "@/lib/types";
import { fmtPx, newsLabelText, newsToneClass, sideLabel } from "@/lib/format";
import { formatDirection, type Locale } from "@/lib/i18n";
import { useSizeDisplayMode } from "@/components/MT5LotPicker";
import {
  DEFAULT_TRADE_USD,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
} from "@/lib/lots";
import { LeverageBadge, LeverageSelector, type LeverageChoice } from "@/components/LeverageBadge";
import { useCanHover } from "@/components/sim/useCanHover";
import { useTerminalStore } from "@/store/useTerminalStore";
import { useBudgetPrefill } from "@/lib/memberPrefs";

interface QuickTradeProps {
  opportunities: SimOpportunity[];
  openSymbols: Set<string>;
  busySymbol: string | null;
  onQuickEnter: (
    symbol: string,
    leverage?: LeverageChoice,
    budgetUsd?: number | null,
    lotSize?: number | null,
    direction?: "BUY" | "SELL" | null
  ) => void;
}

const USD_PRESETS = [10, 25, 50, 100];

function slPct(o: SimOpportunity): number {
  const mid = (o.entry_low + o.entry_high) / 2;
  return (Math.abs(mid - o.stop_loss) / Math.max(mid, 1e-9)) * 100;
}

function DirectionBadge({ direction, locale }: { direction: string; locale: Locale }) {
  const isBuy = direction === "BUY";
  return (
    <span
      className={`inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded font-mono text-[10px] font-bold ${
        isBuy ? "bg-long/15 text-long" : "bg-short/15 text-short"
      }`}
    >
      {isBuy ? <ArrowUpRight className="w-3 h-3" /> : <ArrowDownRight className="w-3 h-3" />}
      {formatDirection(direction, locale)}
    </span>
  );
}

function QuickEnterButton({
  opp,
  busy,
  alreadyOpen,
  onTrigger,
  locale,
  sizeBadge,
  compact = false,
}: {
  opp: SimOpportunity;
  busy: boolean;
  alreadyOpen: boolean;
  onTrigger: () => void;
  locale: Locale;
  sizeBadge: string;
  compact?: boolean;
}) {
  const isTr = locale === "tr";
  const disabled = busy || alreadyOpen || opp.news_label === "CONTRADICTION";
  const label = alreadyOpen
    ? isTr ? "Pozisyon Açık" : "Position open"
    : opp.news_label === "CONTRADICTION"
      ? isTr ? "Haberle Engellendi" : "Blocked by news"
      : busy
        ? isTr ? "İşleme Giriliyor…" : "Entering…"
        : isTr ? `${sizeBadge} Simülasyonda Aç` : `Open ${sizeBadge} Sim`;
  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        onTrigger();
      }}
      disabled={disabled}
      aria-label={`${label}: ${sideLabel(opp.direction, locale)} ${opp.symbol}`}
      className={`w-full inline-flex items-center justify-center gap-1.5 rounded font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-gold ${
        compact ? "min-h-[38px] text-xs px-2.5" : "h-9 text-xs px-3"
      } ${
        opp.direction === "BUY"
          ? "bg-long text-canvas hover:bg-long/90"
          : "bg-short text-white hover:bg-short/90"
      }`}
    >
      <Zap className="w-3.5 h-3.5 shrink-0" />
      <span>{label}</span>
    </button>
  );
}

function FloatingTradePopover({
  opp,
  anchor,
  busy,
  alreadyOpen,
  locale,
  maxLeverage,
  leverageChoice,
  sizeBadge,
  onChangeLeverage,
  onTrigger,
  onPointerEnter,
  onPointerLeave,
}: {
  opp: SimOpportunity;
  anchor: DOMRect;
  busy: boolean;
  alreadyOpen: boolean;
  locale: Locale;
  maxLeverage: number;
  leverageChoice: LeverageChoice;
  sizeBadge: string;
  onChangeLeverage: (c: LeverageChoice) => void;
  onTrigger: () => void;
  onPointerEnter: () => void;
  onPointerLeave: () => void;
}) {
  const isTr = locale === "tr";
  const ref = useRef<HTMLDivElement | null>(null);
  const reduceMotion = useReducedMotion();
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const w = el.offsetWidth;
    const h = el.offsetHeight;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const margin = 8;
    const gap = 10;

    let left = anchor.right + gap;
    let top = anchor.top;
    if (left + w > vw - margin) {
      left = anchor.left - gap - w;
    }
    if (left < margin) {
      left = Math.min(Math.max(anchor.left, margin), vw - w - margin);
      top = anchor.bottom + gap;
      if (top + h > vh - margin) top = anchor.top - gap - h;
    }
    top = Math.min(Math.max(top, margin), Math.max(margin, vh - h - margin));
    left = Math.min(Math.max(left, margin), Math.max(margin, vw - w - margin));
    setPos({ top, left });
  }, [anchor, opp.symbol]);

  const d = opp.decimals;
  const mid = (opp.entry_low + opp.entry_high) / 2;

  return (
    <motion.div
      ref={ref}
      role="dialog"
      aria-label={`${opp.symbol} hızlı işlem`}
      onMouseEnter={onPointerEnter}
      onMouseLeave={onPointerLeave}
      initial={reduceMotion ? false : { opacity: 0, scale: 0.97, y: 4 }}
      animate={{ opacity: 1, scale: 1, y: 0 }}
      exit={reduceMotion ? { opacity: 0 } : { opacity: 0, scale: 0.97, y: 4 }}
      transition={{ duration: 0.14, ease: "easeOut" }}
      style={{
        position: "fixed",
        top: pos?.top ?? -9999,
        left: pos?.left ?? -9999,
        visibility: pos ? "visible" : "hidden",
      }}
      className={`z-50 w-[305px] rounded-md bg-elevated border shadow-[0_18px_48px_-12px_rgba(0,0,0,0.7)] p-3.5 space-y-2.5 ${
        opp.direction === "BUY" ? "border-long/50" : "border-short/50"
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-1.5">
            <span className="font-mono text-sm font-bold text-ink">{opp.symbol}</span>
            <DirectionBadge direction={opp.direction} locale={locale} />
          </div>
          <div className="text-[11px] text-muted mt-0.5">
            {opp.display_name} · {isTr ? "canlı" : "live"} {fmtPx(opp.price, d)}
          </div>
        </div>
        <div className="text-right">
          <div className="font-mono text-lg font-bold text-gold leading-none tabular-nums">%{opp.alpha_score}</div>
          <div className="text-[10px] text-muted">{opp.is_near_breakout ? "Yakın Kırılım" : "Fırsat"}</div>
        </div>
      </div>

      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs font-mono tabular-nums">
        <dt className="text-muted font-sans">{isTr ? "Giriş Bölgesi" : "Entry zone"}</dt>
        <dd className="text-ink text-right">
          {fmtPx(opp.entry_low, d)} – {fmtPx(opp.entry_high, d)}
        </dd>
        <dt className="text-muted font-sans">{isTr ? "Zarar Kes (SL)" : "Stop-loss"}</dt>
        <dd className="text-short text-right">
          {fmtPx(opp.stop_loss, d)} (−%{slPct(opp).toFixed(2)})
        </dd>
        <dt className="text-muted font-sans">TP1</dt>
        <dd className="text-long text-right">{fmtPx(opp.tp1, d)}</dd>
        <dt className="text-muted font-sans">TP2</dt>
        <dd className="text-long text-right">{fmtPx(opp.tp2, d)}</dd>
        <dt className="text-muted font-sans">TP3</dt>
        <dd className="text-gold text-right">{fmtPx(opp.tp3, d)}</dd>
        <dt className="text-muted font-sans">{isTr ? "Tahmini" : "Projected"}</dt>
        <dd className="text-ink text-right">
          +%{opp.projected_profit_pct.toFixed(2)} · 1 : {opp.rr_ratio.toFixed(1)}
        </dd>
      </dl>

      <div className="p-2 rounded bg-canvas border border-hairline space-y-1">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] text-muted">{isTr ? "AI Haber" : "AI news"}</span>
          <span className={`px-1.5 py-0.5 rounded border text-[10px] font-medium ${newsToneClass(opp.news_label)}`}>
            {newsLabelText(opp.news_label, locale)} {opp.news_weight >= 0 ? "+" : ""}
            {opp.news_weight.toFixed(2)}
          </span>
        </div>
        <p className="text-[11px] text-ink/80 leading-snug line-clamp-2">{opp.news_headline}</p>
      </div>

      <LeverageSelector
        value={leverageChoice}
        onChange={onChangeLeverage}
        maxLeverage={maxLeverage}
        locale={locale}
      />

      <QuickEnterButton
        opp={opp}
        busy={busy}
        alreadyOpen={alreadyOpen}
        locale={locale}
        sizeBadge={sizeBadge}
        onTrigger={onTrigger}
      />
      <p className="text-[10px] text-muted leading-snug">
        {isTr
          ? `Manuel test cüzdanında canlı fiyattan açılır; SL ve TP mesafeleri (${fmtPx(mid, d)}) korunur. Gerçek borsaya emir gitmez.`
          : `Fills at live price inside the isolated Manual Sim book (${fmtPx(mid, d)}).`}
      </p>
    </motion.div>
  );
}

export function OpportunityQuickTrade({ opportunities, openSymbols, busySymbol, onQuickEnter }: QuickTradeProps) {
  const { locale, selectedLeverage, setSelectedLeverage, selectedLotBySymbol, selectedUsdBySymbol, setSelectedUsd, setSelectedLot, execution } =
    useTerminalStore();
  const [sizeMode, setSizeMode] = useSizeDisplayMode();
  const [simUsd, setSimUsd] = useState<number>(DEFAULT_TRADE_USD);
  useBudgetPrefill(setSimUsd); // pre-filled with the member's default budget
  const isTr = locale === "tr";
  const maxLev = execution?.guardrails.max_leverage ?? 20;
  const canHover = useCanHover();
  const [hover, setHover] = useState<{ symbol: string; rect: DOMRect } | null>(null);
  const closeTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const cancelClose = useCallback(() => {
    if (closeTimer.current) {
      clearTimeout(closeTimer.current);
      closeTimer.current = null;
    }
  }, []);

  const scheduleClose = useCallback(() => {
    cancelClose();
    closeTimer.current = setTimeout(() => setHover(null), 140);
  }, [cancelClose]);

  const openFor = useCallback(
    (symbol: string, el: HTMLElement) => {
      if (!canHover) return;
      cancelClose();
      setHover({ symbol, rect: el.getBoundingClientRect() });
    },
    [canHover, cancelClose]
  );

  useEffect(() => {
    if (!hover) return;
    const close = () => setHover(null);
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [hover]);

  useEffect(() => () => cancelClose(), [cancelClose]);

  const hoveredOpp = hover ? opportunities.find((o) => o.symbol === hover.symbol) ?? null : null;

  const triggerOpp = (opp: SimOpportunity) => {
    if (sizeMode === "LOT") {
      const lotVal = selectedLotBySymbol[opp.symbol] ?? getLotSpec(opp.symbol).minLot;
      onQuickEnter(opp.symbol, selectedLeverage, null, lotVal, opp.direction);
    } else {
      const usdVal = Math.max(1, selectedUsdBySymbol[opp.symbol] ?? simUsd);
      onQuickEnter(opp.symbol, selectedLeverage, usdVal, null, opp.direction);
    }
  };

  if (opportunities.length === 0) {
    return (
      <div className="p-6 text-center text-xs text-muted">
        {isTr
          ? "Açık piyasalarda canlı kurulum taranıyor — birkaç saniye içinde güncellenir."
          : "Scanning open markets for live setups…"}
      </div>
    );
  }

  return (
    <>
      {/* Unit Mode Toggle [ 💵 USD | 📦 LOT ] + Quick Dollar Chips */}
      <div className="px-3 py-2 border-b border-hairline bg-canvas/70 flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-lg border border-hairline bg-panel p-0.5 text-[11px] font-semibold">
          <button
            type="button"
            onClick={() => setSizeMode("USD")}
            className={`px-2 py-0.5 rounded ${
              sizeMode === "USD" ? "bg-gold/20 text-gold" : "text-muted hover:text-ink"
            }`}
          >
            💵 USD
          </button>
          <button
            type="button"
            onClick={() => setSizeMode("LOT")}
            className={`px-2 py-0.5 rounded ${
              sizeMode === "LOT" ? "bg-gold/20 text-gold" : "text-muted hover:text-ink"
            }`}
          >
            📦 LOT
          </button>
        </div>

        {sizeMode === "USD" ? (
          <div className="flex items-center gap-1 font-mono text-[11px]">
            {USD_PRESETS.map((amt) => (
              <button
                key={amt}
                type="button"
                onClick={() => {
                  setSimUsd(amt);
                  for (const o of opportunities) setSelectedUsd(o.symbol, amt);
                }}
                className={`px-1.5 py-0.5 rounded border ${
                  simUsd === amt
                    ? "border-gold/60 bg-gold/15 text-gold font-bold"
                    : "border-hairline bg-panel text-muted hover:text-ink"
                }`}
              >
                ${amt}
              </button>
            ))}
          </div>
        ) : (
          <span className="text-[10px] font-mono text-muted">MT5 / Kontrat Lot Modu</span>
        )}
      </div>

      <ul className="divide-y divide-hairline/60 max-h-[540px] overflow-y-auto">
        {opportunities.map((opp) => {
          const d = opp.decimals;
          const alreadyOpen = openSymbols.has(opp.symbol);
          const busy = busySymbol === opp.symbol;
          const effUsd = Math.max(1, selectedUsdBySymbol[opp.symbol] ?? simUsd);
          const effLot = selectedLotBySymbol[opp.symbol] ?? getLotSpec(opp.symbol).minLot;
          const sizeBadge = sizeMode === "LOT" ? formatLotLabel(opp.symbol, effLot) : formatUsdAmount(effUsd);

          return (
            <li key={opp.symbol}>
              <div
                tabIndex={0}
                onMouseEnter={(e) => openFor(opp.symbol, e.currentTarget)}
                onMouseLeave={scheduleClose}
                onFocus={(e) => openFor(opp.symbol, e.currentTarget)}
                onBlur={scheduleClose}
                className={`px-3 py-2.5 outline-none transition-colors focus-visible:bg-elevated/70 can-hover:hover:bg-elevated/60 ${
                  hover?.symbol === opp.symbol ? "bg-elevated/60" : ""
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
                    <span className="font-mono text-xs font-bold text-ink">{opp.symbol}</span>
                    <DirectionBadge direction={opp.direction} locale={locale} />
                    {opp.is_near_breakout ? (
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-elevated border border-gold/30 text-gold">
                        📡 Kırılıma Yakın
                      </span>
                    ) : (
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-long/15 border border-long/35 text-long">
                        ✅ Onaylı
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <LeverageBadge leverage={opp.recommended_leverage} locale={locale} />
                    <span className="font-mono text-xs font-bold tabular-nums text-gold">%{opp.alpha_score}</span>
                  </div>
                </div>

                <div className="mt-1 flex items-center justify-between gap-2 text-[11px]">
                  <span className="text-muted truncate font-mono tabular-nums">
                    {fmtPx(opp.price, d)} · SL {fmtPx(opp.stop_loss, d)} · TP1 {fmtPx(opp.tp1, d)}
                  </span>
                  <span className={`shrink-0 px-1.5 rounded border text-[10px] ${newsToneClass(opp.news_label)}`}>
                    {isTr ? "Haber" : "News"} {opp.news_weight >= 0 ? "+" : ""}
                    {opp.news_weight.toFixed(2)}
                  </span>
                </div>

                {opp.missing_for_trigger_tr && (
                  <div className="mt-1 text-[10px] text-muted truncate">{opp.missing_for_trigger_tr}</div>
                )}

                <div className="mt-2 flex items-center gap-2">
                  {sizeMode === "LOT" && (
                    <LocaleNumberInput
                      value={effLot}
                      onValueChange={(v) => setSelectedLot(opp.symbol, Math.max(0.001, v || 0.01))}
                      minVal={0}
                      fallbackOnBlur={getLotSpec(opp.symbol).minLot}
                      className="w-20 h-8 px-2 rounded bg-canvas border border-hairline font-mono text-xs text-ink"
                      aria-label={`${opp.symbol} lot`}
                    />
                  )}
                  <div className="flex-1">
                    <QuickEnterButton
                      opp={opp}
                      busy={busy}
                      alreadyOpen={alreadyOpen}
                      locale={locale}
                      sizeBadge={sizeBadge}
                      compact
                      onTrigger={() => triggerOpp(opp)}
                    />
                  </div>
                </div>
              </div>
            </li>
          );
        })}
      </ul>

      <AnimatePresence>
        {hoveredOpp && hover && (
          <FloatingTradePopover
            key={hoveredOpp.symbol}
            opp={hoveredOpp}
            anchor={hover.rect}
            busy={busySymbol === hoveredOpp.symbol}
            alreadyOpen={openSymbols.has(hoveredOpp.symbol)}
            locale={locale}
            maxLeverage={maxLev}
            leverageChoice={selectedLeverage}
            sizeBadge={
              sizeMode === "LOT"
                ? formatLotLabel(hoveredOpp.symbol, selectedLotBySymbol[hoveredOpp.symbol] ?? getLotSpec(hoveredOpp.symbol).minLot)
                : formatUsdAmount(Math.max(1, selectedUsdBySymbol[hoveredOpp.symbol] ?? simUsd))
            }
            onChangeLeverage={setSelectedLeverage}
            onTrigger={() => triggerOpp(hoveredOpp)}
            onPointerEnter={cancelClose}
            onPointerLeave={scheduleClose}
          />
        )}
      </AnimatePresence>
    </>
  );
}
