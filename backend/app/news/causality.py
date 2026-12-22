"""Cross-Asset Macro Causality Matrix, Event Clustering, Turkish Financial Translator & Priced-In/Shockwave Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import math
import re
import time
from typing import Any, Literal

SourceType = Literal["X_TWEET", "MACRO_WIRE", "EXCHANGE_ALERT", "ECONOMIC_CALENDAR"]
CredibilityTier = Literal["TIER_1_OFFICIAL_WIRE", "TIER_2_VERIFIED_DESK", "TIER_3_SOCIAL_UNVERIFIED"]

CREDIBILITY_MULTIPLIERS: dict[CredibilityTier, float] = {
    "TIER_1_OFFICIAL_WIRE": 1.00,
    "TIER_2_VERIFIED_DESK": 0.80,
    "TIER_3_SOCIAL_UNVERIFIED": 0.40,
}

HALF_LIFE_MINUTES_BY_STYLE: dict[str, float] = {
    "SCALP": 25.0,
    "INTRADAY": 120.0,
    "SWING": 720.0,
}

ALL_CRYPTO_SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "DOGE/USDT",
]

TIER_1_HANDLES_AND_SOURCES = {
    "tier10k",
    "walterbloomberg",
    "deitaone",
    "federalreserve",
    "secgov",
    "whitehouse",
    "ecb",
    "bankofengland",
    "boj_en",
    "bls_gov",
    "binance",
    "coinbase",
    "forexlive",
    "fxstreet",
    "bloomberg",
    "reuters",
    "treeofalpha",
}

TIER_2_HANDLES_AND_SOURCES = {
    "watcherguru",
    "wublockchain",
    "whale_alert",
    "coindesk",
    "cointelegraph",
    "investing",
    "investing.com",
    "yahoo finance",
    "erikvoorhees",
    "elerianm",
    "nicktimiraos",
    "zerohedge",
    "kobeissiletter",
    "unusual_whales",
}

_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was",
    "were", "be", "been", "with", "at", "by", "from", "as", "that", "this", "it", "its",
    "after", "over", "into", "amid", "says", "said", "report", "reports", "breaking",
    "just", "in", "update", "alert", "news", "rt", "via", "new", "now",
}


def normalize_tokens_for_jaccard(text: str) -> set[str]:
    """Normalize headline/tweet tokens for anti-spam/retweet Jaccard deduplication."""
    low = text.lower()
    low = re.sub(r"https?://\S+", " ", low)
    low = re.sub(r"^rt\s+@\w+:?", " ", low)
    low = re.sub(r"[@#$]", "", low)
    raw_tokens = re.findall(r"[a-z0-9]{2,}", low)
    return {t for t in raw_tokens if t not in _STOPWORDS}


def jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a.intersection(tokens_b))
    union = len(tokens_a.union(tokens_b))
    return inter / union if union > 0 else 0.0


def classify_credibility_tier(source_name: str, source_handle: str = "") -> tuple[CredibilityTier, float]:
    """Assign institutional source credibility tier and base reliability multiplier."""
    s_low = (source_name or "").strip().lower()
    h_low = (source_handle or "").strip().lstrip("@").lower()
    combined = f"{s_low} {h_low}"

    if any(k in combined for k in TIER_1_HANDLES_AND_SOURCES):
        return "TIER_1_OFFICIAL_WIRE", CREDIBILITY_MULTIPLIERS["TIER_1_OFFICIAL_WIRE"]
    if any(k in combined for k in TIER_2_HANDLES_AND_SOURCES):
        return "TIER_2_VERIFIED_DESK", CREDIBILITY_MULTIPLIERS["TIER_2_VERIFIED_DESK"]
    return "TIER_3_SOCIAL_UNVERIFIED", CREDIBILITY_MULTIPLIERS["TIER_3_SOCIAL_UNVERIFIED"]


def compute_decayed_weight(published_ts: float, now_ts: float | None = None, style: str = "INTRADAY") -> float:
    """Apply exponential half-life decay (25m Scalp, 120m Intraday, 720m Swing); reject undated or future timestamps."""
    now = now_ts if now_ts is not None else time.time()
    pub = float(published_ts or 0.0)
    if pub <= 0.0 or pub > now + 60.0:
        return 0.0
    age_min = max(0.0, (now - pub) / 60.0)
    half_life = HALF_LIFE_MINUTES_BY_STYLE.get(str(style or "INTRADAY").upper(), 120.0)
    return round(math.pow(0.5, age_min / max(half_life, 1.0)), 4)


# ---------------------------------------------------------------------------
# Deterministic EN -> TR Financial / Macro / X Tweet Translator (Zero-Key Ready)
# ---------------------------------------------------------------------------

_EN_TR_PHRASES: list[tuple[str, str]] = [
    ("just in:", "SON DAKİKA:"),
    ("breaking:", "SON DAKİKA:"),
    ("breaking news:", "SON DAKİKA:"),
    ("alert:", "UYARI:"),
    ("federal reserve", "ABD Merkez Bankası (Fed)"),
    ("fed chair powell", "Fed Başkanı Powell"),
    ("jerome powell", "Fed Başkanı Powell"),
    ("interest rate cut", "faiz indirimi"),
    ("rate cuts", "faiz indirimleri"),
    ("rate cut", "faiz indirimi"),
    ("rate hike", "faiz artırımı"),
    ("rate hikes", "faiz artırımları"),
    ("higher for longer", "uzun süre yüksek faiz"),
    ("nonfarm payrolls", "Tarım Dışı İstihdam (NFP)"),
    ("non-farm payrolls", "Tarım Dışı İstihdam (NFP)"),
    ("consumer price index", "Tüketici Fiyat Endeksi (TÜFE/CPI)"),
    ("core cpi", "Çekirdek TÜFE (CPI)"),
    ("cpi", "ABD TÜFE (CPI)"),
    ("ppi", "ÜFE (PPI)"),
    ("jobless claims", "işsizlik maaşı başvuruları"),
    ("treasury yields", "ABD Hazine tahvil faizleri"),
    ("us yields", "ABD tahvil getirileri"),
    ("10-year yield", "ABD 10 yıllık tahvil faizi"),
    ("spot bitcoin etf", "Spot Bitcoin ETF"),
    ("spot eth etf", "Spot Ethereum ETF"),
    ("spot ethereum etf", "Spot Ethereum ETF"),
    ("net inflows", "net kurumsal para girişi"),
    ("net inflow", "net para girişi"),
    ("net outflows", "net para çıkışı"),
    ("net outflow", "net para çıkışı"),
    ("inflows", "para girişleri"),
    ("outflows", "para çıkışları"),
    ("central bank gold buying", "merkez bankası altın alımları"),
    ("central banks", "merkez bankaları"),
    ("safe-haven demand", "güvenli liman talebi"),
    ("safe haven", "güvenli liman"),
    ("geopolitical tensions", "jeopolitik gerilimler"),
    ("geopolitical escalation", "jeopolitik tırmanma"),
    ("middle east", "Orta Doğu"),
    ("ceasefire", "ateşkes"),
    ("tariffs", "gümrük tarifeleri"),
    ("tariff", "gümrük tarifesi"),
    ("sanctions", "yaptırımlar"),
    ("all-time high", "tüm zamanların zirvesi (ATH)"),
    ("record high", "rekor zirve"),
    ("hits record", "rekor seviyeye ulaştı"),
    ("surges past", "seviyesini sert yukarı kırdı"),
    ("breaks above", "üzerine kırılım yaptı"),
    ("falls below", "altına geriledi"),
    ("drops below", "altına sarktı"),
    ("better than expected", "beklentilerin üzerinde güçlü"),
    ("hotter than expected", "beklentiden yüksek (şahin)"),
    ("cooler than expected", "beklentiden düşük (ılımlı)"),
    ("worse than expected", "beklentilerin altında zayıf"),
    ("hawkish", "şahin"),
    ("dovish", "güvercin"),
    ("bullish", "yükseliş yönlü"),
    ("bearish", "düşüş yönlü"),
    ("gold prices", "Altın (XAUUSD) fiyatları"),
    ("gold price", "Altın (XAUUSD) fiyatı"),
    ("spot gold", "Spot Altın (XAUUSD)"),
    ("silver", "Gümüş (XAGUSD)"),
    ("us dollar", "ABD Doları (DXY)"),
    ("dollar index", "Dolar Endeksi (DXY)"),
    ("japanese yen", "Japon Yeni (JPY)"),
    ("eurozone", "Euro Bölgesi"),
    ("bank of japan", "Japonya Merkez Bankası (BOJ)"),
    ("bank of england", "İngiltere Merkez Bankası (BOE)"),
    ("european central bank", "Avrupa Merkez Bankası (ECB)"),
    ("liquidations", "kaldıraçlı likidasyonlar"),
    ("liquidation", "likidasyon"),
    ("short squeeze", "short sıkışması (sert yükseliş)"),
    ("long squeeze", "long tasfiyesi (sert düşüş)"),
    ("sec lawsuit", "SEC davası"),
    ("approves", "onayladı"),
    ("approval", "onayı"),
    ("delists", "delist ediyor"),
    ("delisting", "delist"),
    ("lists ", "listeliyor "),
    ("hack", "siber saldırı / hack"),
    ("exploit", "güvenlik açığı istismarı"),
    ("banking stress", "bankacılık stresi"),
    ("recession fears", "resesyon endişeleri"),
]

_WORD_MAP_TR: dict[str, str] = {
    "gold": "Altın",
    "bitcoin": "Bitcoin",
    "ethereum": "Ethereum",
    "solana": "Solana",
    "crypto": "kripto",
    "surges": "sert yükseldi",
    "surge": "yükseliş",
    "soars": "sıçradı",
    "jumps": "yükseldi",
    "rallies": "ralli yaptı",
    "rally": "yükseliş dalgası",
    "gains": "kazançlarını artırdı",
    "rises": "yükseliyor",
    "climbs": "tırmanıyor",
    "rebounds": "tepki yükselişi yaptı",
    "plunges": "sert çakıldı",
    "crashes": "çöktü",
    "tumbles": "sert geriledi",
    "slides": "geriliyor",
    "drops": "düştü",
    "falls": "düşüyor",
    "slips": "zayıfladı",
    "softens": "yumuşadı",
    "weakens": "zayıflıyor",
    "inflation": "enflasyon",
    "unemployment": "işsizlik",
    "stocks": "hisse endeksleri",
    "equities": "borsalar",
    "markets": "piyasalar",
    "traders": "yatırımcılar",
    "investors": "kurumsal yatırımcılar",
    "whale": "balina",
    "whales": "balinalar",
    "buys": "satın aldı",
    "bought": "alım yaptı",
    "sells": "sattı",
    "sold": "satış yaptı",
    "warns": "uyardı",
    "signals": "sinyali verdi",
    "pauses": "durdurdu",
    "holds": "sabit tuttu",
}


def deterministic_translate_to_tr(
    title_en: str,
    sentiment: float,
    affected_symbols: list[str],
    causal_chain_tr: str,
    source_type: SourceType = "MACRO_WIRE",
) -> tuple[str, str]:
    """
    Convert English X tweets & macro wires into clean, natural financial Turkish
    when cloud LLM keys are absent or rate-limited, ensuring zero raw untranslated jargon.
    """
    raw = (title_en or "").strip()
    if not raw:
        return "Piyasa Akışı Güncellemesi", causal_chain_tr or "Kritik haber çakışması tespit edilmedi."

    # If text already contains strong Turkish characters/words, preserve it cleanly
    if any(ch in raw for ch in "ğüşöçıİĞÜŞÖÇ"):
        return raw, causal_chain_tr or "Canlı piyasa akışı izleniyor."

    work = re.sub(r"^RT\s+@\w+:\s*", "", raw, flags=re.IGNORECASE)
    work = re.sub(r"https?://\S+", "", work).strip()

    low_check = work.lower()
    for en_p, tr_p in _EN_TR_PHRASES:
        if en_p in low_check:
            work = re.sub(re.escape(en_p), tr_p, work, flags=re.IGNORECASE)
            low_check = work.lower()

    tokens = re.split(r"(\W+)", work)
    translated_parts: list[str] = []
    for tok in tokens:
        t_low = tok.lower()
        if t_low in _WORD_MAP_TR:
            translated_parts.append(_WORD_MAP_TR[t_low])
        else:
            translated_parts.append(tok)
    tr_headline = re.sub(r"\s+", " ", "".join(translated_parts)).strip(" -–—:")

    # Ensure crisp Turkish framing if headline remained mostly English proper nouns/numbers
    has_tr_signal = any(ch in tr_headline for ch in "ğüşöçıİĞÜŞÖÇ") or any(
        w in tr_headline.lower()
        for w in ("altın", "faiz", "enflasyon", "yüksel", "düş", "kırılım", "giriş", "çıkış", "onay", "son dakika")
    )
    sym_badge = ", ".join(affected_symbols[:3]) if affected_symbols else "Küresel Piyasa"
    tone_lbl = (
        "Pozitif Katalizör"
        if sentiment >= 0.18
        else ("Negatif Baskı" if sentiment <= -0.18 else "Piyasa Gelişmesi")
    )
    prefix = "𝕏 Son Dakika" if source_type == "X_TWEET" else "Makro Akış"
    if not has_tr_signal:
        tr_headline = f"{prefix} ({sym_badge} · {tone_lbl}): {tr_headline}"

    summary_tr = causal_chain_tr or (
        f"{sym_badge} üzerinde {tone_lbl.lower()} yönlü fiyatlama etkisi izleniyor."
    )
    return tr_headline[:220], summary_tr[:260]


# ---------------------------------------------------------------------------
# Cross-Asset Macro Causality Matrix
# ---------------------------------------------------------------------------


@dataclass
class CausalityResult:
    source_type: SourceType
    urgency_score: int
    sentiment: float
    affected_symbols: list[str]
    symbol_impacts: dict[str, float]
    causal_chain_tr: str


def evaluate_cross_asset_causality(
    text: str,
    source_name: str = "",
    source_handle: str = "",
    hinted_symbols: list[str] | None = None,
    custom_watchlist: list[str] | None = None,
) -> CausalityResult:
    """
    Map direct & indirect macro/X catalysts across all 17 QUANTUM EDGE instruments
    with directional spillover weights (-1.0 .. +1.0), urgency score (0..100), and Turkish causal chain.
    """
    low = (text or "").lower()
    src_low = f"{source_name} {source_handle}".lower()

    # Determine source_type
    if any(k in src_low for k in ("@", "twitter", "x.com", "treeofalpha", "tier10k", "walterbloomberg", "watcherguru", "deitaone", "whale_alert", "kobeissi")):
        if any(k in low for k in ("binance", "coinbase", "bybit", "okx")) and any(w in low for w in ("list", "delist", "perp", "futures", "launch", "suspend")):
            source_type: SourceType = "EXCHANGE_ALERT"
        else:
            source_type = "X_TWEET"
    elif any(k in low for k in ("binance", "coinbase", "bybit", "okx")) and any(w in low for w in ("list", "delist", "suspend", "hack")):
        source_type = "EXCHANGE_ALERT"
    else:
        source_type = "MACRO_WIRE"

    impacts: dict[str, float] = {}
    chains: list[str] = []
    urgency = 48

    def _add_impact(sym: str, delta: float) -> None:
        cur = impacts.get(sym, 0.0)
        impacts[sym] = max(-0.98, min(0.98, round(cur + delta, 3)))

    # --- REGIME 1: Hawkish Fed / Hot US CPI-NFP / Rising Yields / Strong USD ---
    is_us_macro = any(
        k in low
        for k in (
            "fed", "fomc", "powell", "cpi", "ppi", "nfp", "payrolls", "inflation",
            "treasury", "yield", "yields", "dxy", "dollar", "rate cut", "rate hike", "jobless",
        )
    )
    hawkish_cues = any(
        k in low
        for k in (
            "hawkish", "hotter", "higher than expected", "beats", "above forecast",
            "rate hike", "no rate cut", "delay cut", "fewer cuts", "yields surge",
            "yields jump", "yield rises", "strong dollar", "dxy surges", "dxy rises",
            "inflation rises", "inflation spike", "sticky inflation", "higher for longer",
        )
    )
    dovish_cues = any(
        k in low
        for k in (
            "dovish", "cooler", "lower than expected", "misses", "below forecast",
            "rate cut", "cuts rates", "powell signals cut", "yields drop", "yields fall",
            "weak dollar", "dollar softens", "dollar drops", "dxy drops", "dxy falls",
            "inflation cools", "inflation slows", "disinflation", "unemployment rises",
        )
    )

    if is_us_macro and hawkish_cues and not dovish_cues:
        urgency = max(urgency, 84)
        for s, w in (
            ("XAUUSD", -0.82),
            ("XAGUSD", -0.78),
            ("EURUSD", -0.75),
            ("GBPUSD", -0.72),
            ("AUDUSD", -0.74),
            ("NAS100", -0.70),
            ("US30", -0.56),
            ("BTC/USDT", -0.48),
            ("USDJPY", +0.78),
            ("USDCAD", +0.68),
        ):
            _add_impact(s, w)
        chains.append("Şahin Fed / Güçlü ABD Verisi → ABD Tahvil Faizi & DXY ↑ → XAUUSD, EURUSD & NAS100 Baskı Altında ↓ · USDJPY ↑")

    elif is_us_macro and dovish_cues:
        urgency = max(urgency, 84)
        for s, w in (
            ("XAUUSD", +0.85),
            ("XAGUSD", +0.80),
            ("EURUSD", +0.74),
            ("GBPUSD", +0.70),
            ("AUDUSD", +0.72),
            ("NAS100", +0.75),
            ("US30", +0.60),
            ("BTC/USDT", +0.65),
            ("USDJPY", -0.75),
            ("USDCAD", -0.65),
        ):
            _add_impact(s, w)
        chains.append("Güvercin Fed / Yumuşayan ABD Verisi → DXY & Reel Faiz ↓ → XAUUSD, EURUSD, NAS100 & BTC Güçleniyor ↑")

    # --- REGIME 2: Geopolitical Escalation / Safe-Haven / Central Bank Gold Buying / Banking Stress ---
    geopol_escalation = any(
        k in low
        for k in (
            "missile", "airstrike", "attack", "war", "invasion", "military", "escalation",
            "retaliation", "nuclear", "sanctions", "central bank gold", "central banks buy gold",
            "gold reserve", "banking crisis", "bank failure", "safe-haven", "safe haven",
            "tariff", "trade war",
        )
    )
    deescalation = any(k in low for k in ("ceasefire", "peace deal", "truce", "de-escalation", "talks succeed"))

    if geopol_escalation and not deescalation:
        urgency = max(urgency, 88)
        _add_impact("XAUUSD", +0.88)
        _add_impact("XAGUSD", +0.78)
        _add_impact("EURUSD", +0.22)
        _add_impact("BTC/USDT", +0.35)
        _add_impact("NAS100", -0.58)
        _add_impact("US30", -0.52)
        chains.append("Jeopolitik Risk / Güvenli Liman Talebi → Riskten Kaçış → Altın (XAUUSD) & Gümüş (XAGUSD) Güçlü Alım ↑")
    elif deescalation:
        urgency = max(urgency, 76)
        _add_impact("XAUUSD", -0.55)
        _add_impact("XAGUSD", -0.48)
        _add_impact("NAS100", +0.58)
        _add_impact("US30", +0.52)
        chains.append("Jeopolitik Yumuşama / Ateşkes → Güvenli Liman Çözülmesi → XAUUSD Düzeltme ↓ · Endeksler ↑")

    # --- REGIME 3: Crypto Institutional / ETF / Adoption vs Hack / Suit / Delist ---
    crypto_mentioned = any(
        k in low
        for k in (
            "bitcoin", "btc", "ethereum", "eth", "solana", "sol", "bnb", "xrp", "ripple",
            "doge", "crypto", "etf", "blackrock", "ibb", "ibit", "microstrategy", "saylor",
            "sec", "binance", "coinbase", "bybit", "whale", "stablecoin", "tether",
        )
    )
    crypto_bull = any(
        k in low
        for k in (
            "inflow", "inflows", "approves", "approved", "approval", "strategic reserve",
            "bitcoin reserve", "buys", "bought", "accumulates", "accumulation", "adoption",
            "lists", "listing", "filing", "etf launch", "all-time high", "record inflow",
            "drops lawsuit", "dismisses case", "bullish", "breakout", "surges", "soars",
        )
    )
    crypto_bear = any(
        k in low
        for k in (
            "hack", "hacked", "exploit", "stolen", "outflow", "outflows", "delist", "delisting",
            "sues", "lawsuit", "charges", "ban", "bans", "suspend", "halts withdrawals",
            "insolvency", "bankrupt", "liquidation", "liquidated", "plunges", "crashes", "dumps",
        )
    )

    if crypto_mentioned and crypto_bull and not crypto_bear:
        urgency = max(urgency, 82 if ("etf" in low or "sec" in low or "reserve" in low or "list" in low) else 70)
        spill = {
            "BTC/USDT": +0.85,
            "ETH/USDT": +0.74,
            "SOL/USDT": +0.72,
            "BNB/USDT": +0.60,
            "XRP/USDT": +0.64,
            "DOGE/USDT": +0.58,
        }
        if "eth" in low or "ethereum" in low:
            spill["ETH/USDT"] = +0.90
        if "sol" in low or "solana" in low:
            spill["SOL/USDT"] = +0.90
        if "xrp" in low or "ripple" in low:
            spill["XRP/USDT"] = +0.92
        if "doge" in low:
            spill["DOGE/USDT"] = +0.90
        if "bnb" in low:
            spill["BNB/USDT"] = +0.88
        for sym, w in spill.items():
            _add_impact(sym, w)
        chains.append("Kurumsal Kripto / ETF Katalizörü → Likidite Girişi → BTC & Majör Altcoinlerde Alım İvmesi ↑")

    elif crypto_mentioned and crypto_bear:
        urgency = max(urgency, 88 if any(k in low for k in ("hack", "exploit", "sues", "halts", "delist", "ban")) else 74)
        spill = {
            "BTC/USDT": -0.82,
            "ETH/USDT": -0.78,
            "SOL/USDT": -0.80,
            "BNB/USDT": -0.72,
            "XRP/USDT": -0.74,
            "DOGE/USDT": -0.76,
        }
        if "eth" in low or "ethereum" in low:
            spill["ETH/USDT"] = -0.90
        if "sol" in low or "solana" in low:
            spill["SOL/USDT"] = -0.92
        if "xrp" in low or "ripple" in low:
            spill["XRP/USDT"] = -0.92
        if "bnb" in low or "binance" in low:
            spill["BNB/USDT"] = -0.88
        for sym, w in spill.items():
            _add_impact(sym, w)
        chains.append("Borsa / Regülasyon Şoku veya Likidasyon Baskısı → Riskten Kaçış → Kripto Piyasası Baskı Altında ↓")

    # --- REGIME 4: G10 Central Banks (ECB, BOE, BOJ, RBA, BOC) & Direct Asset Mentions ---
    if any(k in low for k in ("boj", "bank of japan", "ueda", "yen intervention")):
        urgency = max(urgency, 78)
        if any(k in low for k in ("hike", "hawkish", "intervention", "tighten")):
            _add_impact("USDJPY", -0.82)
            _add_impact("GBPJPY", -0.76)
            _add_impact("EURJPY", -0.76)
            chains.append("Şahin BOJ / Yen Müdahalesi → JPY Güçleniyor ↑ → USDJPY, EURJPY & GBPJPY Düşüş Eğiliminde ↓")
        elif any(k in low for k in ("dovish", "easy", "ultra-loose", "unchanged")):
            _add_impact("USDJPY", +0.72)
            _add_impact("GBPJPY", +0.68)
            _add_impact("EURJPY", +0.68)
            chains.append("Güvercin BOJ Duruşu → JPY Zayıflığı → USDJPY & Yen Çaprazları Yukarı ↑")

    if any(k in low for k in ("ecb", "lagarde", "eurozone")):
        urgency = max(urgency, 72)
        if any(k in low for k in ("cut", "dovish", "weak", "recession")):
            _add_impact("EURUSD", -0.68)
            _add_impact("EURJPY", -0.58)
            chains.append("Güvercin ECB / Zayıf Euro Bölgesi Verisi → EUR Baskı Altında ↓")
        elif any(k in low for k in ("hawkish", "hot", "hike", "beats")):
            _add_impact("EURUSD", +0.68)
            _add_impact("EURJPY", +0.58)
            chains.append("Şahin ECB / Güçlü Euro Verisi → EURUSD Destekleniyor ↑")

    # Direct lexical fallback if no macro regime fired yet
    if not impacts:
        pos_words = ("surge", "surges", "rally", "rallies", "jumps", "soars", "gains", "bullish", "breakout", "record high", "rebounds", "rises")
        neg_words = ("drops", "falls", "slides", "plunges", "crashes", "bearish", "selloff", "sell-off", "tumbles", "slips", "downgrade")
        p_cnt = sum(1 for w in pos_words if w in low)
        n_cnt = sum(1 for w in neg_words if w in low)
        raw_s = max(-0.75, min(0.75, (p_cnt - n_cnt) * 0.28))

        direct_syms: list[str] = []
        if any(k in low for k in ("gold", "xau", "bullion")):
            direct_syms.append("XAUUSD")
        if any(k in low for k in ("silver", "xag")):
            direct_syms.append("XAGUSD")
        if any(k in low for k in ("btc", "bitcoin")):
            direct_syms.append("BTC/USDT")
        if any(k in low for k in ("eth", "ethereum")):
            direct_syms.append("ETH/USDT")
        if any(k in low for k in ("sol", "solana")):
            direct_syms.append("SOL/USDT")
        if any(k in low for k in ("xrp", "ripple")):
            direct_syms.append("XRP/USDT")
        if "doge" in low:
            direct_syms.append("DOGE/USDT")
        if "bnb" in low:
            direct_syms.append("BNB/USDT")
        if any(k in low for k in ("eurusd", "euro")):
            direct_syms.append("EURUSD")
        if any(k in low for k in ("gbpusd", "sterling", "pound")):
            direct_syms.append("GBPUSD")
        if any(k in low for k in ("usdjpy", "yen")):
            direct_syms.append("USDJPY")
        if any(k in low for k in ("nasdaq", "nas100", "tech stocks", "nvidia", "ai stocks")):
            direct_syms.append("NAS100")
        if any(k in low for k in ("dow", "us30", "wall street")):
            direct_syms.append("US30")

        target_list = direct_syms or list(hinted_symbols or []) or ["XAUUSD", "BTC/USDT"]
        for sym in dict.fromkeys(target_list):
            impacts[sym] = round(raw_s, 3)

    # Breaking keywords urgency boost
    if any(k in low for k in ("breaking", "just in", "urgent", "emergency", "flash")):
        urgency = min(98, urgency + 10)

    # Custom user X watchlist boost
    if custom_watchlist:
        for token in custom_watchlist:
            clean_tok = token.strip().lstrip("@$").lower()
            if len(clean_tok) >= 3 and (clean_tok in low or clean_tok in src_low):
                urgency = min(98, urgency + 6)
                break

    # Order affected symbols by absolute impact strength
    ordered_syms = [
        sym for sym, _ in sorted(impacts.items(), key=lambda kv: abs(kv[1]), reverse=True)
    ]
    if hinted_symbols:
        for hs in hinted_symbols:
            if hs not in ordered_syms:
                ordered_syms.append(hs)
                impacts.setdefault(hs, 0.0)

    non_zero = [v for v in impacts.values() if abs(v) > 0.01]
    headline_sentiment = (
        round(sum(non_zero[:3]) / len(non_zero[:3]), 2)
        if non_zero
        else 0.0
    )
    headline_sentiment = max(-0.98, min(0.98, headline_sentiment))

    if not chains:
        top_s = ", ".join(ordered_syms[:3])
        if headline_sentiment >= 0.15:
            chains.append(f"Pozitif Akış → {top_s} Üzerinde Alım Yönlü Momentum Desteği ↑")
        elif headline_sentiment <= -0.15:
            chains.append(f"Negatif Akış → {top_s} Üzerinde Satış Yönlü Baskı ↓")
        else:
            chains.append(f"Dengeli / Nötr Akış → {top_s} İçin Kritik Haber Çelişkisi Yok")

    return CausalityResult(
        source_type=source_type,
        urgency_score=int(max(20, min(99, urgency))),
        sentiment=headline_sentiment,
        affected_symbols=ordered_syms[:8],
        symbol_impacts=impacts,
        causal_chain_tr=" · ".join(chains[:2]),
    )


# ---------------------------------------------------------------------------
# "Already Priced-In" (`Fiyatlandı`) Exhaustion & 5-Min Shockwave Breaker
# ---------------------------------------------------------------------------


def evaluate_priced_in_and_shockwave(
    *,
    sentiment_for_symbol: float,
    urgency_score: int,
    credibility_tier: str,
    corroboration_count: int,
    published_ts: float,
    now_ts: float | None = None,
    price_now: float | None = None,
    price_at_event: float | None = None,
    atr_val: float | None = None,
    rsi_val: float | None = None,
    title_tr: str = "",
    has_published_ts: bool = True,
    available_ts: float | None = None,
) -> dict[str, Any]:
    """
    1. Priced-In Detector:
       If sentiment > +0.55 AND (price surged >= 1.8 * ATR since event OR RSI >= 73) -> priced_in = True.
       Mirror for sentiment < -0.55 AND (price plunged <= -1.8 * ATR OR RSI <= 27).
    2. Shockwave Breaker:
       If urgency_score >= 85 within 5 minutes (300s) AND (Tier 1/2 OR Tier 3 with corroboration >= 2)
       -> shockwave_active = True.
    """
    now = now_ts if now_ts is not None else time.time()
    pub = float(published_ts or 0.0)
    valid_ts = bool(
        has_published_ts
        and pub > 0.0
        and pub <= now + 60.0
        and (available_ts is None or float(available_ts) <= 0.0 or float(available_ts) <= now + 1.0)
    )
    age_sec = max(0.0, now - pub) if valid_ts else 1e9

    priced_in = False
    priced_in_note_tr = ""
    atr_move = 0.0

    if (
        price_now is not None
        and price_at_event is not None
        and price_now > 0
        and price_at_event > 0
        and atr_val is not None
        and atr_val > 0
    ):
        atr_move = (float(price_now) - float(price_at_event)) / float(atr_val)

    if sentiment_for_symbol > 0.55:
        over_atr = atr_move >= 1.8
        over_rsi = rsi_val is not None and float(rsi_val) >= 73.0
        if over_atr or over_rsi:
            priced_in = True
            if over_atr:
                priced_in_note_tr = f"⚠️ Haber zaten fiyatlandı (+{atr_move:.1f} ATR sıçrama) — tepeden geç BUY girişi riskli"
            else:
                priced_in_note_tr = f"⚠️ Haber zaten fiyatlandı (RSI {float(rsi_val):.0f} aşırı alım) — tepeden geç BUY girişi riskli"
    elif sentiment_for_symbol < -0.55:
        under_atr = atr_move <= -1.8
        under_rsi = rsi_val is not None and float(rsi_val) <= 27.0
        if under_atr or under_rsi:
            priced_in = True
            if under_atr:
                priced_in_note_tr = f"⚠️ Düşüş haberi zaten fiyatlandı ({atr_move:.1f} ATR sert düşüş) — dipten geç SELL girişi riskli"
            else:
                priced_in_note_tr = f"⚠️ Düşüş haberi zaten fiyatlandı (RSI {float(rsi_val):.0f} aşırı satım) — dipten geç SELL girişi riskli"

    corroborated_ok = (
        credibility_tier != "TIER_3_SOCIAL_UNVERIFIED" or int(corroboration_count) >= 2
    )
    shockwave_active = bool(
        valid_ts and int(urgency_score) >= 85 and age_sec <= 300.0 and corroborated_ok
    )
    shockwave_dir = (
        "BUY" if sentiment_for_symbol >= 0.15 else ("SELL" if sentiment_for_symbol <= -0.15 else "NEUTRAL")
    )
    shockwave_note_tr = (
        f"🚨 Son Dakika X/Makro Şoku: {title_tr[:110]} — Açık pozisyonunuz için SL/Başabaş korumasını kontrol edin!"
        if shockwave_active
        else ""
    )

    return {
        "priced_in": priced_in,
        "priced_in_note_tr": priced_in_note_tr,
        "atr_move": round(atr_move, 2),
        "shockwave_active": shockwave_active,
        "shockwave_direction": shockwave_dir,
        "shockwave_note_tr": shockwave_note_tr,
    }


@dataclass
class NewsEventCluster:
    id: str
    source_type: SourceType
    source_name: str
    source_handle: str
    credibility_tier: CredibilityTier
    corroboration_count: int
    corroborating_sources: list[str]
    urgency_score: int
    sentiment: float
    title_en: str
    title_tr: str
    summary_tr: str
    causal_chain_tr: str
    affected_symbols: list[str]
    symbol_impacts: dict[str, float]
    published_at: str
    published_ts: float
    tokens: set[str] = field(default_factory=set)
    price_snapshot: dict[str, float] = field(default_factory=dict)
    provider: str = "Quant-Macro-NLP"
    url: str = ""
    llm_enriched: bool = False
    available_ts: float = 0.0
    has_published_ts: bool = True


def merge_or_insert_cluster(
    clusters: list[NewsEventCluster],
    candidate: NewsEventCluster,
    *,
    dedup_window_sec: float = 1800.0,
    jaccard_threshold: float = 0.65,
) -> tuple[NewsEventCluster, bool]:
    """
    Deduplicate retweets & syndicated wire copies:
    If normalized token Jaccard similarity >= 0.65 within 30 minutes, merge into existing cluster
    and increment `corroboration_count`. Returns `(cluster, is_new_cluster)`.
    """
    cand_tokens = candidate.tokens or normalize_tokens_for_jaccard(candidate.title_en)
    candidate.tokens = cand_tokens

    tier_rank = {
        "TIER_1_OFFICIAL_WIRE": 3,
        "TIER_2_VERIFIED_DESK": 2,
        "TIER_3_SOCIAL_UNVERIFIED": 1,
    }

    cand_ref_ts = candidate.published_ts if candidate.published_ts > 0.0 else candidate.available_ts
    for existing in clusters:
        ex_ref_ts = existing.published_ts if existing.published_ts > 0.0 else existing.available_ts
        if cand_ref_ts > 0.0 and ex_ref_ts > 0.0 and abs(cand_ref_ts - ex_ref_ts) > dedup_window_sec:
            continue
        if existing.id == candidate.id:
            return existing, False
        ex_tokens = existing.tokens or normalize_tokens_for_jaccard(existing.title_en)
        existing.tokens = ex_tokens
        sim = jaccard_similarity(cand_tokens, ex_tokens)
        if sim >= jaccard_threshold:
            src_label = candidate.source_handle or candidate.source_name
            if src_label and src_label not in existing.corroborating_sources:
                existing.corroborating_sources.append(src_label)
                existing.corroboration_count += 1
            elif candidate.title_en.strip() != existing.title_en.strip():
                existing.corroboration_count += 1

            # Upgrade credibility tier if a higher-tier wire corroborates an earlier social post
            if tier_rank.get(candidate.credibility_tier, 1) > tier_rank.get(existing.credibility_tier, 1):
                existing.credibility_tier = candidate.credibility_tier
                existing.source_name = candidate.source_name
                if candidate.source_handle:
                    existing.source_handle = candidate.source_handle

            existing.urgency_score = min(99, max(existing.urgency_score, candidate.urgency_score) + 3)
            for sym, imp in candidate.symbol_impacts.items():
                if sym not in existing.symbol_impacts:
                    existing.symbol_impacts[sym] = imp
                    if sym not in existing.affected_symbols:
                        existing.affected_symbols.append(sym)
            return existing, False

    if not candidate.corroborating_sources:
        candidate.corroborating_sources = [candidate.source_handle or candidate.source_name]
    clusters.insert(0, candidate)
    return candidate, True


def make_cluster_id(source: str, title: str) -> str:
    norm = re.sub(r"\s+", " ", (title or "").strip().lower())
    return hashlib.md5(f"{source}:{norm}".encode("utf-8")).hexdigest()[:14]
