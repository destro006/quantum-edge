/**
 * Canonical Liquidity, Market-Cap & Live 24h USD Volume Watchlist Ordering
 * + Smart Statistical Timeframe Signal Accuracy (%) Ranking (`WatchlistPanel` & `PersonalWatchlistRail`).
 */

import type { NovaLeaderboardItem } from "@/lib/novaApi";
import { isFiniteNum } from "@/lib/numFormat";

export type WatchlistSortMode = "VOLUME" | "ACCURACY" | "CUSTOM";

export const CRYPTO_CANONICAL_ORDER: readonly string[] = [
  "BTC/USDT",
  "ETH/USDT",
  "SOL/USDT",
  "BNB/USDT",
  "XRP/USDT",
  "DOGE/USDT",
  "ADA/USDT",
  "TRX/USDT",
  "AVAX/USDT",
  "TON/USDT",
  "LINK/USDT",
  "SUI/USDT",
  "DOT/USDT",
  "NEAR/USDT",
  "LTC/USDT",
  "APT/USDT",
  "UNI/USDT",
  "ICP/USDT",
  "PEPE/USDT",
  "FET/USDT",
  "RENDER/USDT",
  "ARB/USDT",
  "OP/USDT",
  "INJ/USDT",
  "TIA/USDT",
  "SEI/USDT",
  "HBAR/USDT",
  "FIL/USDT",
  "ATOM/USDT",
  "STX/USDT",
  "IMX/USDT",
  "AAVE/USDT",
  "MKR/USDT",
  "WIF/USDT",
  "BONK/USDT",
  "FLOKI/USDT",
  "AR/USDT",
  "GRT/USDT",
  "THETA/USDT",
  "RUNE/USDT",
  "PENDLE/USDT",
  "JUP/USDT",
  "ONDO/USDT",
  "ENA/USDT",
  "WLD/USDT",
  "PYTH/USDT",
  "JTO/USDT",
  "GALA/USDT",
  "SAND/USDT",
  "ALGO/USDT",
];

export const COMMODITIES_CANONICAL_ORDER: readonly string[] = [
  "XAUUSD",
  "XAGUSD",
  "XPTUSD",
  "XPDUSD",
  "WTI",
  "BRENT",
  "NATGAS",
  "COPPER",
  "CORN",
  "WHEAT",
];

export const FOREX_CANONICAL_ORDER: readonly string[] = [
  "EURUSD",
  "GBPUSD",
  "USDJPY",
  "USDCHF",
  "AUDUSD",
  "USDCAD",
  "NZDUSD",
  "GBPJPY",
  "EURJPY",
  "EURGBP",
];

export const INDICES_CANONICAL_ORDER: readonly string[] = [
  "NAS100",
  "SPX500",
  "US30",
  "DE40",
  "UK100",
  "JP225",
  "NVDA",
  "AAPL",
  "TSLA",
  "MSFT",
];

const CRYPTO_BLUECHIP_SET = new Set<string>([
  "BTC/USDT",
  "ETH/USDT",
  "SOL/USDT",
  "BNB/USDT",
  "XRP/USDT",
  "DOGE/USDT",
  "ADA/USDT",
  "TRX/USDT",
  "AVAX/USDT",
  "TON/USDT",
  "LINK/USDT",
  "SUI/USDT",
  "DOT/USDT",
  "NEAR/USDT",
  "LTC/USDT",
]);

const CRYPTO_RANK_MAP = new Map<string, number>(CRYPTO_CANONICAL_ORDER.map((s, i) => [s, i]));
const COMMODITIES_RANK_MAP = new Map<string, number>(COMMODITIES_CANONICAL_ORDER.map((s, i) => [s, i]));
const FOREX_RANK_MAP = new Map<string, number>(FOREX_CANONICAL_ORDER.map((s, i) => [s, i]));
const INDICES_RANK_MAP = new Map<string, number>(INDICES_CANONICAL_ORDER.map((s, i) => [s, i]));

const MIXED_SHOWCASE_ANCHORS = new Map<string, number>([
  ["BTC/USDT", 0],
  ["ETH/USDT", 1],
  ["XAUUSD", 2],
]);

const MIXED_TIER1_BENCHMARKS = new Map<string, number>([
  ["SOL/USDT", 0],
  ["BNB/USDT", 1],
  ["XRP/USDT", 2],
  ["EURUSD", 3],
  ["NAS100", 4],
  ["XAGUSD", 5],
  ["GBPUSD", 6],
  ["USDJPY", 7],
  ["SPX500", 8],
  ["US30", 9],
  ["DOGE/USDT", 10],
  ["ADA/USDT", 11],
  ["TRX/USDT", 12],
  ["AVAX/USDT", 13],
  ["TON/USDT", 14],
  ["LINK/USDT", 15],
]);

export type WatchlistOrderScope = "MIXED" | "CRYPTO" | "COMMODITIES" | "FOREX" | "INDICES";

export interface WatchlistSortableMeta {
  symbol: string;
  assetClass?: string | null;
  volume24hUsd?: number | null;
}

const TF_LABEL_TR_MAP: Record<string, string> = {
  "1m": "1dk",
  "5m": "5dk",
  "10m": "10dk",
  "15m": "15dk",
  "30m": "30dk",
  "1h": "1sa",
  "4h": "4sa",
  "1d": "4sa",
};

export function formatNovaTfLabelTr(timeframe?: string | null): string {
  const clean = String(timeframe || "15m").trim().toLowerCase();
  return TF_LABEL_TR_MAP[clean] || clean;
}

function canonicalGlobalIndex(sym: string, assetClass?: string | null): number {
  if (CRYPTO_RANK_MAP.has(sym)) return CRYPTO_RANK_MAP.get(sym)!;
  if (COMMODITIES_RANK_MAP.has(sym)) return 100 + COMMODITIES_RANK_MAP.get(sym)!;
  if (FOREX_RANK_MAP.has(sym)) return 200 + FOREX_RANK_MAP.get(sym)!;
  if (INDICES_RANK_MAP.has(sym)) return 300 + INDICES_RANK_MAP.get(sym)!;
  const cls = String(assetClass || "").toUpperCase();
  if (cls === "CRYPTO") return 99;
  if (cls === "COMMODITIES" || cls === "COMMODITY" || cls === "METAL" || cls === "METALS") return 199;
  if (cls === "FOREX") return 299;
  return 399;
}

export function compareMarketSizeAndVolume(
  a: WatchlistSortableMeta,
  b: WatchlistSortableMeta,
  scope: WatchlistOrderScope = "MIXED",
): number {
  const symA = String(a.symbol || "").trim().toUpperCase();
  const symB = String(b.symbol || "").trim().toUpperCase();
  if (symA === symB) return 0;

  const volA = Number.isFinite(Number(a.volume24hUsd)) ? Math.max(0, Number(a.volume24hUsd)) : 0;
  const volB = Number.isFinite(Number(b.volume24hUsd)) ? Math.max(0, Number(b.volume24hUsd)) : 0;
  const clsA = String(a.assetClass || (CRYPTO_RANK_MAP.has(symA) ? "CRYPTO" : "")).toUpperCase();
  const clsB = String(b.assetClass || (CRYPTO_RANK_MAP.has(symB) ? "CRYPTO" : "")).toUpperCase();

  if (scope === "CRYPTO") {
    if (symA === "BTC/USDT") return -1;
    if (symB === "BTC/USDT") return 1;
    if (symA === "ETH/USDT") return -1;
    if (symB === "ETH/USDT") return 1;

    const tierA = CRYPTO_BLUECHIP_SET.has(symA) ? 1 : 2;
    const tierB = CRYPTO_BLUECHIP_SET.has(symB) ? 1 : 2;
    if (tierA !== tierB) return tierA - tierB;

    if (volA > 0 && volB > 0 && volA !== volB) return volB - volA;
    if (volA > 0 && volB <= 0) return -1;
    if (volB > 0 && volA <= 0) return 1;

    const rA = CRYPTO_RANK_MAP.get(symA) ?? 999;
    const rB = CRYPTO_RANK_MAP.get(symB) ?? 999;
    if (rA !== rB) return rA - rB;
    return symA.localeCompare(symB);
  }

  if (scope === "COMMODITIES") {
    const rA = COMMODITIES_RANK_MAP.get(symA) ?? 999;
    const rB = COMMODITIES_RANK_MAP.get(symB) ?? 999;
    if (rA !== rB) return rA - rB;
    if (volA !== volB) return volB - volA;
    return symA.localeCompare(symB);
  }

  if (scope === "FOREX") {
    const rA = FOREX_RANK_MAP.get(symA) ?? 999;
    const rB = FOREX_RANK_MAP.get(symB) ?? 999;
    if (rA !== rB) return rA - rB;
    return symA.localeCompare(symB);
  }

  if (scope === "INDICES") {
    const rA = INDICES_RANK_MAP.get(symA) ?? 999;
    const rB = INDICES_RANK_MAP.get(symB) ?? 999;
    if (rA !== rB) return rA - rB;
    return symA.localeCompare(symB);
  }

  // MIXED (`SHOWCASE`, `POOL_80`, `Personal` mixed rail)
  const ancA = MIXED_SHOWCASE_ANCHORS.get(symA);
  const ancB = MIXED_SHOWCASE_ANCHORS.get(symB);
  if (ancA !== undefined || ancB !== undefined) {
    if (ancA !== undefined && ancB !== undefined) return ancA - ancB;
    return ancA !== undefined ? -1 : 1;
  }

  const benchA = MIXED_TIER1_BENCHMARKS.get(symA);
  const benchB = MIXED_TIER1_BENCHMARKS.get(symB);
  if (benchA !== undefined || benchB !== undefined) {
    if (benchA !== undefined && benchB !== undefined) {
      if (clsA === "CRYPTO" && clsB === "CRYPTO" && volA > 0 && volB > 0 && volA !== volB) {
        return volB - volA;
      }
      return benchA - benchB;
    }
    return benchA !== undefined ? -1 : 1;
  }

  if (clsA === "CRYPTO" && clsB === "CRYPTO" && volA > 0 && volB > 0 && volA !== volB) {
    return volB - volA;
  }
  const gA = canonicalGlobalIndex(symA, clsA);
  const gB = canonicalGlobalIndex(symB, clsB);
  if (gA !== gB) return gA - gB;
  return symA.localeCompare(symB);
}

export function sortByMarketSizeAndVolume<T>(
  items: readonly T[],
  getMeta: (item: T) => WatchlistSortableMeta,
  scope: WatchlistOrderScope = "MIXED",
): T[] {
  return [...items].sort((a, b) => compareMarketSizeAndVolume(getMeta(a), getMeta(b), scope));
}

export function minDisplaySampleForTf(tf?: string | null, itemMin?: number | null): number {
  if (typeof itemMin === "number" && Number.isFinite(itemMin) && itemMin > 0) {
    return itemMin;
  }
  return String(tf || "").trim().toLowerCase() === "4h" ? 6 : 8;
}

export function sortByTimeframeSignalAccuracy<T>(
  items: readonly T[],
  getMeta: (item: T) => WatchlistSortableMeta,
  leaderboardBySymbol: ReadonlyMap<string, NovaLeaderboardItem>,
  includeLowSampleInTop = false,
  fallbackScope: WatchlistOrderScope = "MIXED",
): T[] {
  const bucketFor = (sym: string): { tier: number; acc: number; pf: number; n: number } => {
    const row = leaderboardBySymbol.get(sym);
    const n = row ? Number(row.resolved_count || 0) : 0;
    const minN = minDisplaySampleForTf(row?.timeframe, row?.min_display_sample);
    const acc = row && row.accuracy_pct !== null && Number.isFinite(Number(row.accuracy_pct)) ? Number(row.accuracy_pct) : null;
    const rawAcc =
      row && row.raw_sample_accuracy_pct != null && Number.isFinite(Number(row.raw_sample_accuracy_pct))
        ? Number(row.raw_sample_accuracy_pct)
        : null;
    const pf = row && row.profit_factor !== null && Number.isFinite(Number(row.profit_factor)) ? Number(row.profit_factor) : 0;

    if (row?.shield_active && (acc === null || n < minN)) {
      return { tier: 2, acc: -1, pf: 0, n: 0 };
    }
    if (acc !== null && n >= minN) {
      return { tier: 0, acc, pf, n };
    }
    if (includeLowSampleInTop && !row?.shield_active && rawAcc !== null && n >= 1) {
      return { tier: 1, acc: rawAcc, pf, n };
    }
    return { tier: 2, acc: -1, pf: 0, n: 0 };
  };

  return [...items].sort((a, b) => {
    const metaA = getMeta(a);
    const metaB = getMeta(b);
    const symA = String(metaA.symbol || "").trim().toUpperCase();
    const symB = String(metaB.symbol || "").trim().toUpperCase();
    const bA = bucketFor(symA);
    const bB = bucketFor(symB);

    if (bA.tier !== bB.tier) return bA.tier - bB.tier;
    if (bA.tier < 2) {
      if (bA.acc !== bB.acc) return bB.acc - bA.acc;
      if (bA.pf !== bB.pf) return bB.pf - bA.pf;
      if (bA.n !== bB.n) return bB.n - bA.n;
    }
    return compareMarketSizeAndVolume(metaA, metaB, fallbackScope);
  });
}

export function formatCompactUsdVolumeTr(volumeUsd?: number | null): string | null {
  const v = Number(volumeUsd);
  if (!Number.isFinite(v) || v <= 0) return null;
  if (v >= 1_000_000_000) return `$${(v / 1_000_000_000).toFixed(1)}B`;
  if (v >= 1_000_000) return `$${(v / 1_000_000).toFixed(v >= 100_000_000 ? 0 : 1)}M`;
  if (v >= 1_000) return `$${(v / 1_000).toFixed(0)}K`;
  return `$${v.toFixed(0)}`;
}

export function formatAccuracyBadgeLabelTr(
  accItem: NovaLeaderboardItem,
  fallbackTfLabelTr: string,
): string {
  const minN = minDisplaySampleForTf(accItem.timeframe, accItem.min_display_sample);
  const n = Number(accItem.resolved_count || 0);
  if (accItem.shield_active && (!isFiniteNum(accItem.accuracy_pct) || n < minN)) {
    return "🛡️ Eğitiliyor";
  }
  if (accItem.low_sample || !isFiniteNum(accItem.accuracy_pct) || n < minN) {
    return n > 0 ? `⏳ Kalibre (${n}/${minN})` : "⏳ Ölçülüyor";
  }
  const accStr = `%${accItem.accuracy_pct.toFixed(1)}`;
  const tfStr = accItem.timeframe_label_tr || fallbackTfLabelTr;
  const pfPart = isFiniteNum(accItem.profit_factor) ? ` · PF ${accItem.profit_factor.toFixed(2)}` : "";
  return `🎯 ${accStr}${pfPart} (${tfStr})`;
}

export function accuracyBadgeToneClass(
  accuracyPct: number | null | undefined,
  lowSample?: boolean,
  shieldActive?: boolean,
): string {
  if (shieldActive && (!isFiniteNum(accuracyPct) || lowSample)) {
    return "bg-sky-500/10 border-sky-400/35 text-sky-200/90";
  }
  if (lowSample || !isFiniteNum(accuracyPct)) {
    return "bg-elevated/70 border-hairline text-muted";
  }
  if (accuracyPct >= 60) {
    return "bg-emerald-500/15 border-emerald-400/45 text-emerald-300";
  }
  if (accuracyPct >= 50) {
    return "bg-amber-500/15 border-amber-400/45 text-amber-300";
  }
  return "bg-short/15 border-short/40 text-short";
}
