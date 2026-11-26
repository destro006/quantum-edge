"use client";

import type { Locale } from "@/lib/i18n";

export type LeverageChoice = "AUTO" | 3 | 5 | 10 | 20;

export const LEVERAGE_CHOICES: LeverageChoice[] = ["AUTO", 3, 5, 10, 20];

export function LeverageBadge({
  leverage = 1,
  brokerRatio,
  prefix,
  size = "xs",
  locale = "tr",
}: {
  leverage?: number;
  brokerRatio?: string;
  prefix?: string;
  size?: "xs" | "sm";
  locale?: Locale;
}) {
  const lev = Math.max(1, Number(leverage || 1));
  const levLabel = Number.isInteger(lev) ? `${lev}x` : `${lev.toFixed(1)}x`;
  const isTr = locale === "tr";

  const toneCls =
    lev <= 5
      ? "bg-long/15 border-long/40 text-long"
      : lev <= 15
        ? "bg-gold/15 border-gold/40 text-gold"
        : "bg-short/15 border-short/40 text-short";

  const tooltip =
    lev <= 5
      ? isTr
        ? "Düşük Riskli Kaldıraç"
        : "Low Risk Leverage"
      : lev <= 15
        ? isTr
          ? "Orta Riskli Kaldıraç"
          : "Medium Risk Leverage"
        : isTr
          ? "Yüksek Kaldıraç Uyarısı"
          : "High Leverage Warning";

  const sizeCls = size === "sm" ? "px-2 py-0.5 text-[11px]" : "px-1.5 py-0.5 text-[10px]";

  return (
    <span
      title={tooltip}
      className={`inline-flex items-center gap-1 rounded border font-mono font-bold tabular-nums shrink-0 ${sizeCls} ${toneCls}`}
    >
      {prefix ? <span className="font-sans font-medium opacity-85">{prefix}</span> : null}
      <span>{levLabel}</span>
      {brokerRatio ? (
        <span className="font-normal opacity-75 text-[9px]">({brokerRatio})</span>
      ) : null}
    </span>
  );
}

export function LeverageSelector({
  value,
  onChange,
  maxLeverage = 20,
  locale = "tr",
}: {
  value: LeverageChoice;
  onChange: (choice: LeverageChoice) => void;
  maxLeverage?: number;
  locale?: Locale;
}) {
  const isTr = locale === "tr";

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[10px] text-muted">
        <span>{isTr ? "Kaldıraç Seçici" : "Leverage Selector"}</span>
        <span className="font-mono tabular-nums">
          {isTr ? `Maks: ${maxLeverage}x` : `Cap: ${maxLeverage}x`}
        </span>
      </div>
      <div className="grid grid-cols-5 gap-1 bg-canvas p-0.5 rounded border border-hairline">
        {LEVERAGE_CHOICES.map((c) => {
          const disabled = typeof c === "number" && c > maxLeverage;
          const active = value === c;
          const label =
            c === "AUTO" ? (isTr ? "Oto" : "Auto") : `${c}x`;
          return (
            <button
              key={String(c)}
              type="button"
              disabled={disabled}
              onClick={() => onChange(c)}
              title={
                c === "AUTO"
                  ? isTr
                    ? "Stop-Loss mesafesine göre otomatik güvenli kaldıraç"
                    : "Auto-Safe leverage from Stop-Loss buffer"
                  : `${c}x`
              }
              className={`py-1 rounded font-mono text-[10px] font-semibold transition-colors disabled:opacity-30 disabled:cursor-not-allowed ${
                active
                  ? "bg-elevated text-gold border border-gold/50"
                  : "text-muted hover:text-ink border border-transparent"
              }`}
            >
              {label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
