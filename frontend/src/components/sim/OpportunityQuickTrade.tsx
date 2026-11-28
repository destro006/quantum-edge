"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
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

interface QuickTradeProps {
  opportunities: SimOpportunity[];
  openSymbols: Set<string>;
  busySymbol: string | null;
  onQuickEnter: (symbol: string, leverage?: LeverageChoice) => void;
}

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
  onQuickEnter,
  locale,
  compact = false,
  leverageChoice,
}: {
  opp: SimOpportunity;
  busy: boolean;
  alreadyOpen: boolean;
  onQuickEnter: (symbol: string, leverage?: LeverageChoice) => void;
  locale: Locale;
  compact?: boolean;
  leverageChoice?: LeverageChoice;
}) {
  const isTr = locale === "tr";
  const disabled = busy || alreadyOpen || opp.news_label === "CONTRADICTION";
  const label = alreadyOpen
    ? isTr ? "Pozisyon Açık" : "Position open"
    : opp.news_label === "CONTRADICTION"
      ? isTr ? "Haberle Engellendi" : "Blocked by news"
      : busy
        ? isTr ? "İşleme Giriliyor…" : "Entering…"
        : isTr ? "Hızlı İşleme Gir" : "Quick enter trade";
  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        onQuickEnter(opp.symbol, leverageChoice);
      }}
      disabled={disabled}
      aria-label={`${label}: ${sideLabel(opp.direction, locale)} ${opp.symbol}`}
      className={`w-full inline-flex items-center justify-center gap-1.5 rounded font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-gold ${
        compact ? "min-h-[40px] text-xs" : "h-9 text-xs"
      } ${
        opp.direction === "BUY"
          ? "bg-long text-canvas hover:bg-long/90"
          : "bg-short text-white hover:bg-short/90"
      }`}
    >
      <Zap className="w-3.5 h-3.5" />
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
  onChangeLeverage,
  onQuickEnter,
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
  onChangeLeverage: (c: LeverageChoice) => void;
  onQuickEnter: (symbol: string, leverage?: LeverageChoice) => void;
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
      className={`z-50 w-[300px] rounded-md bg-elevated border shadow-[0_18px_48px_-12px_rgba(0,0,0,0.7)] p-3.5 space-y-2.5 ${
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
          <div className="text-[10px] text-muted">{isTr ? "Fırsat" : "Alpha"}</div>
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
        <dt className="text-muted font-sans">{isTr ? "Önerilen & ROE" : "Leverage & ROE"}</dt>
        <dd className="text-right flex items-center justify-end gap-1.5">
          <LeverageBadge
            leverage={opp.recommended_leverage}
            brokerRatio={opp.broker_leverage_ratio}
            locale={locale}
          />
          <span className="text-long font-semibold">
            +{(opp.projected_roe_pct ?? 0).toFixed(1)}%
          </span>
        </dd>
        {opp.liquidation_price ? (
          <>
            <dt className="text-muted font-sans">{isTr ? "Likidasyon" : "Liquidation"}</dt>
            <dd className="text-ink/80 text-right">{fmtPx(opp.liquidation_price, d)}</dd>
          </>
        ) : null}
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
        leverageChoice={leverageChoice}
        onQuickEnter={onQuickEnter}
      />
      <p className="text-[10px] text-muted leading-snug">
        {isTr
          ? `Canlı fiyattan girer; SL ve TP mesafeleri giriş ortalamasına (${fmtPx(mid, d)}) göre korunur.`
          : `Fills at live price; stop and targets keep distances from mid (${fmtPx(mid, d)}).`}
      </p>
    </motion.div>
  );
}

export function OpportunityQuickTrade({ opportunities, openSymbols, busySymbol, onQuickEnter }: QuickTradeProps) {
  const { locale, selectedLeverage, setSelectedLeverage, selectedLotBySymbol, selectedUsdBySymbol, execution } = useTerminalStore();
  const [sizeMode] = useSizeDisplayMode();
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
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable
      ) {
        return;
      }
      if (e.key === "Escape") close();
    };
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
      window.removeEventListener("keydown", onKey);
    };
  }, [hover]);

  useEffect(() => () => cancelClose(), [cancelClose]);

  const hoveredOpp = hover ? opportunities.find((o) => o.symbol === hover.symbol) ?? null : null;

  if (opportunities.length === 0) {
    return (
      <div className="p-6 text-center text-xs text-muted">
        {isTr
          ? "Şu anda trend kilitli kurulum yok. Tarayıcı 18 saniyede bir güncellenir."
          : "No trend-locked setups right now. The scanner refreshes every 18 seconds."}
      </div>
    );
  }

  return (
    <>
      <ul className="divide-y divide-hairline/60">
        {opportunities.map((opp) => {
          const d = opp.decimals;
          const alreadyOpen = openSymbols.has(opp.symbol);
          const busy = busySymbol === opp.symbol;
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
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="font-mono text-xs font-bold text-ink">{opp.symbol}</span>
                    <DirectionBadge direction={opp.direction} locale={locale} />
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[#141C28] border border-gold/40 text-gold font-semibold">
                      {sizeMode === "LOT"
                        ? formatLotLabel(opp.symbol, selectedLotBySymbol[opp.symbol] ?? getLotSpec(opp.symbol).minLot)
                        : formatUsdAmount(selectedUsdBySymbol[opp.symbol] ?? DEFAULT_TRADE_USD)}
                    </span>
                    {opp.passes_filter && (
                      <span className="hidden sm:inline text-[10px] px-1 rounded bg-gold/15 text-gold">
                        {isTr ? "Onaylı" : "Alpha pass"}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <LeverageBadge
                      leverage={opp.recommended_leverage}
                      locale={locale}
                    />
                    <span className="font-mono text-xs tabular-nums text-long">+%{(opp.projected_roe_pct ?? opp.projected_profit_pct).toFixed(1)} ROE</span>
                    <span className="font-mono text-xs font-bold tabular-nums text-gold">%{opp.alpha_score}</span>
                    <button
                      type="button"
                      onClick={() => onQuickEnter(opp.symbol, selectedLeverage)}
                      disabled={busy || alreadyOpen || opp.news_label === "CONTRADICTION"}
                      aria-label={`${isTr ? "Hızlı işlem" : "Quick enter"} ${sideLabel(opp.direction, locale)} ${opp.symbol}`}
                      title={isTr ? "Hızlı İşleme Gir" : "Quick enter trade"}
                      className="hidden can-hover:inline-flex items-center justify-center w-7 h-7 rounded border border-hairline bg-canvas text-gold hover:border-gold/60 disabled:opacity-40 focus-visible:outline focus-visible:outline-2 focus-visible:outline-gold"
                    >
                      <Zap className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                <div className="mt-1 flex items-center justify-between gap-2 text-[11px]">
                  <span className="text-muted truncate">
                    {opp.display_name} · {fmtPx(opp.price, d)}
                  </span>
                  <span className={`shrink-0 px-1.5 rounded border text-[10px] ${newsToneClass(opp.news_label)}`}>
                    {isTr ? "Haber" : "News"} {opp.news_weight >= 0 ? "+" : ""}
                    {opp.news_weight.toFixed(2)}
                  </span>
                </div>

                <div className="can-hover:hidden mt-2 space-y-2">
                  <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono tabular-nums">
                    <span className="px-1.5 py-1 rounded bg-canvas border border-hairline text-ink">
                      {isTr ? "Giriş" : "Entry"} {fmtPx(opp.entry_low, d)}–{fmtPx(opp.entry_high, d)}
                    </span>
                    <span className="px-1.5 py-1 rounded bg-canvas border border-hairline text-short">
                      SL {fmtPx(opp.stop_loss, d)}
                    </span>
                    <span className="px-1.5 py-1 rounded bg-canvas border border-hairline text-long col-span-2">
                      TP {fmtPx(opp.tp1, d)} / {fmtPx(opp.tp2, d)} / {fmtPx(opp.tp3, d)}
                    </span>
                    <span className="px-1.5 py-1 rounded bg-canvas border border-hairline text-ink">
                      R:R 1:{opp.rr_ratio.toFixed(1)}
                    </span>
                    <span className={`px-1.5 py-1 rounded border ${newsToneClass(opp.news_label)}`}>
                      {newsLabelText(opp.news_label, locale)}
                    </span>
                  </div>
                  <QuickEnterButton
                    opp={opp}
                    busy={busy}
                    alreadyOpen={alreadyOpen}
                    locale={locale}
                    onQuickEnter={onQuickEnter}
                    compact
                  />
                </div>
              </div>
            </li>
          );
        })}
      </ul>

      <AnimatePresence>
        {canHover && hover && hoveredOpp && (
          <FloatingTradePopover
            key={hoveredOpp.symbol}
            opp={hoveredOpp}
            anchor={hover.rect}
            busy={busySymbol === hoveredOpp.symbol}
            alreadyOpen={openSymbols.has(hoveredOpp.symbol)}
            locale={locale}
            maxLeverage={maxLev}
            leverageChoice={selectedLeverage}
            onChangeLeverage={setSelectedLeverage}
            onQuickEnter={onQuickEnter}
            onPointerEnter={cancelClose}
            onPointerLeave={scheduleClose}
          />
        )}
      </AnimatePresence>
    </>
  );
}
