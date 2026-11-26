import type { Locale } from "@/lib/i18n";
import type { NewsLabel } from "@/lib/types";

export function fmtUsd(value: number, withSign = false): string {
  const abs = Math.abs(value).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (withSign) return `${value >= 0 ? "+" : "−"}$${abs}`;
  return `${value < 0 ? "−" : ""}$${abs}`;
}

export function fmtPx(value: number, decimals: number): string {
  return Number.isFinite(value) ? value.toFixed(decimals) : "—";
}

export function fmtClock(totalSec: number): string {
  const s = Math.max(0, Math.floor(totalSec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
}

export function fmtHold(minutes: number, locale: Locale = "tr"): string {
  if (locale === "en") {
    if (minutes < 60) return `${Math.max(0, Math.round(minutes))}m`;
    return `${Math.floor(minutes / 60)}h ${Math.round(minutes % 60)}m`;
  }
  if (minutes < 60) return `${Math.max(0, Math.round(minutes))}dk`;
  return `${Math.floor(minutes / 60)}sa ${Math.round(minutes % 60)}dk`;
}

const NEWS_LABEL_TR: Record<NewsLabel, string> = {
  STRONG_TAILWIND: "Güçlü Destek",
  TAILWIND: "Olumlu",
  NEUTRAL: "Nötr",
  UNCERTAIN: "Belirsiz",
  CONTRADICTION: "Çelişkili",
};

const NEWS_LABEL_EN: Record<NewsLabel, string> = {
  STRONG_TAILWIND: "Strong tailwind",
  TAILWIND: "Tailwind",
  NEUTRAL: "Neutral",
  UNCERTAIN: "Uncertain",
  CONTRADICTION: "Contradiction",
};

export function newsLabelText(label: string, locale: Locale = "tr"): string {
  const dict = locale === "en" ? NEWS_LABEL_EN : NEWS_LABEL_TR;
  return dict[label as NewsLabel] ?? label;
}

export function newsToneClass(label: string): string {
  switch (label) {
    case "STRONG_TAILWIND":
      return "bg-long/20 text-long border-long/50";
    case "TAILWIND":
      return "bg-long/10 text-long border-long/30";
    case "UNCERTAIN":
      return "bg-gold/15 text-gold border-gold/40";
    case "CONTRADICTION":
      return "bg-short/15 text-short border-short/50";
    default:
      return "bg-elevated text-muted border-hairline";
  }
}

export function sideLabel(direction: string, locale: Locale = "tr"): string {
  if (locale === "en") {
    return direction === "BUY" ? "Long" : direction === "SELL" ? "Short" : "Neutral";
  }
  return direction === "BUY" ? "AL (LONG)" : direction === "SELL" ? "SAT (SHORT)" : "NÖTR";
}
