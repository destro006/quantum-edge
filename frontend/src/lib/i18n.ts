export type Locale = "tr" | "en";
export const DEFAULT_LOCALE: Locale = "tr";

export function formatDirection(direction: string, locale: Locale = "tr"): string {
  if (locale === "en") {
    return direction === "BUY" ? "BUY" : direction === "SELL" ? "SELL" : "NEUTRAL";
  }
  return direction === "BUY" ? "AL (LONG)" : direction === "SELL" ? "SAT (SHORT)" : "NÖTR";
}

export function formatShortDirection(direction: string, locale: Locale = "tr"): string {
  if (locale === "en") {
    return direction === "BUY" ? "BUY" : direction === "SELL" ? "SELL" : "NEUTRAL";
  }
  return direction === "BUY" ? "AL" : direction === "SELL" ? "SAT" : "NÖTR";
}

export function formatSignalStatus(status: string, locale: Locale = "tr"): string {
  if (locale === "en") return status;
  const map: Record<string, string> = {
    QUALIFIED: "ONAYLI",
    MONITORING: "İZLENİYOR",
    BLOCKED: "ENGELLENDİ",
    EXPIRED: "SÜRESİ DOLDU",
  };
  return map[status] ?? status;
}

export function formatBroker(broker: string, locale: Locale = "tr"): string {
  if (locale === "en") return broker;
  const map: Record<string, string> = {
    PAPER: "Test Simülasyon",
    TEST_PAPER: "Test Simülasyon",
    CCXT: "Borsa (CCXT)",
    XM_MT5: "XM MT5 (Canlı)",
  };
  return map[broker] ?? broker;
}

export function formatAssetClass(ac: string, locale: Locale = "tr"): string {
  if (locale === "en") return ac;
  const map: Record<string, string> = {
    ALL: "Tümü",
    CRYPTO: "Kripto",
    COMMODITIES: "Altın / Emtia",
    FOREX: "Forex",
    INDICES: "Endeks",
  };
  return map[ac] ?? ac;
}

export function formatFeedState(state: string, locale: Locale = "tr"): string {
  if (locale === "en") return state;
  const map: Record<string, string> = {
    LIVE: "CANLI",
    MARKET_CLOSED: "🌙 Piyasa Kapalı",
    DELAYED: "⚠️ Yedek Akış",
    STALE: "🌙 Piyasa Kapalı",
    DISCONNECTED: "BAĞLI DEĞİL",
  };
  return map[state] ?? state;
}

export function formatFeedBadge(badge: string, locale: Locale = "tr"): string {
  if (locale === "en") return badge;
  return badge
    .replace(/^LIVE:/i, "CANLI:")
    .replace(/^DELAYED:/i, "⚠️ YEDEK AKIŞ:")
    .replace(/^MARKET CLOSED:/i, "🌙 PİYASA KAPALI:")
    .replace(/^FEED DISCONNECTED$/i, "BAĞLI DEĞİL");
}

export function formatTrendLock(direction: string, htfBias: string | undefined, locale: Locale = "tr"): string {
  const bias = (htfBias || "").toLowerCase();
  if (locale === "en") {
    if (direction === "BUY" || bias.includes("bull") || bias.includes("yükseliş")) return "Trend Lock: LONG ONLY";
    if (direction === "SELL" || bias.includes("bear") || bias.includes("düşüş")) return "Trend Lock: SHORT ONLY";
    return "Trend Lock: LOCKED";
  }
  if (direction === "BUY" || bias.includes("bull") || bias.includes("yükseliş")) {
    return "Trend Kilidi: SADECE ALIM";
  }
  if (direction === "SELL" || bias.includes("bear") || bias.includes("düşüş")) {
    return "Trend Kilidi: SADECE SATIM";
  }
  return "Trend Kilidi: KİLİTLİ";
}

export function formatTrendRegime(regime: string, locale: Locale = "tr"): string {
  if (locale === "en") return regime.replace("_", " ");
  const map: Record<string, string> = {
    STRONG_TREND: "GÜÇLÜ TREND",
    MODERATE_TREND: "ORTA TREND",
    RANGING_CHOP: "YATAY / TESTERE",
  };
  return map[regime] ?? regime;
}
