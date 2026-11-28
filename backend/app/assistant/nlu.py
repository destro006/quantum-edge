"""3-Tier Compound Turkish NLU & Safety Gate (`Groq Llama-3.3-70B` -> `Gemini 2.5 Flash` -> `Deterministic Turkish NLP`)."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from app.assistant.memory import (
    COLLOQUIAL_SYMBOL_ALIASES,
    extract_all_symbols,
    extract_timeframe_token,
)
from app.assistant.registry import UI_TARGETS, build_spotlight_directive
from app.brain.meta_learner import brain_service
from app.config import settings
from app.database import get_setting
from app.market.feed import market_feed

_TR_ASCII_MAP = str.maketrans(
    {
        "ç": "c",
        "Ç": "c",
        "ğ": "g",
        "Ğ": "g",
        "ı": "i",
        "I": "i",
        "İ": "i",
        "ö": "o",
        "Ö": "o",
        "ş": "s",
        "Ş": "s",
        "ü": "u",
        "Ü": "u",
        "â": "a",
        "Â": "a",
    }
)


def normalize_tr_ascii(text: str) -> str:
    """Fold Turkish diacritics/case and normalize whitespace for morphological matching."""
    cleaned = text.replace("i̇", "i").translate(_TR_ASCII_MAP).lower()
    cleaned = re.sub(r"[^\w\s./:%+-]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def stem_tr_tokens(text: str) -> set[str]:
    """Produce normalized Turkish tokens + stripped inflectional/verb roots."""
    norm = normalize_tr_ascii(text)
    stems: set[str] = set()
    suffixes = (
        "larimizdan", "lerimizden", "larindan", "lerinden", "larina", "lerine",
        "larim", "lerim", "larin", "lerin", "lari", "leri", "lar", "ler",
        "abilirim", "ebilirim", "abilir", "ebilir", "amamis", "ememis",
        "iyorum", "uyorum", "iyoruz", "uyoruz", "arim", "erim", "irim", "urum",
        "lanir", "lenir", "lamak", "lemek", "maya", "meye", "mak", "mek",
        "ndan", "nden", "dan", "den", "tan", "ten", "nda", "nde", "nin", "nun",
        "ya", "ye", "na", "ne", "yi", "yu", "ni", "nu", "da", "de", "ta", "te",
        "im", "um", "in", "un", "sin", "uz", "m", "n", "i", "u", "a", "e",
    )
    for tok in re.findall(r"[a-z0-9/]+", norm):
        stems.add(tok)
        for suf in suffixes:
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                stems.add(tok[: -len(suf)])
        # Canonical verb root aliases
        if tok.startswith("bagla"):
            stems.add("bagla")
        elif tok.startswith("ekle"):
            stems.add("ekle")
        elif tok.startswith("kapat"):
            stems.add("kapat")
        elif tok.startswith("sifirla"):
            stems.add("sifirla")
        elif tok.startswith("indir"):
            stems.add("indir")
        elif tok.startswith("yedek"):
            stems.add("yedek")
        elif tok.startswith("bildirim"):
            stems.add("bildirim")
    return stems


async def resolve_effective_llm_keys() -> dict[str, str]:
    """Return active Groq & Gemini API keys from runtime `settings`, DB `runtime_llm_keys`, or environment."""
    groq_key = (settings.groq_api_key or "").strip()
    gemini_key = (settings.gemini_api_key or "").strip()
    groq_model = (settings.groq_model or "llama-3.3-70b-versatile").strip()
    gemini_model = (settings.gemini_model or "gemini-2.5-flash").strip()
    if not (groq_key and gemini_key):
        try:
            persisted = await get_setting("runtime_llm_keys", {})
            if isinstance(persisted, dict):
                if not groq_key and persisted.get("groq_api_key"):
                    groq_key = str(persisted["groq_api_key"]).strip()
                    settings.groq_api_key = groq_key
                if not gemini_key and persisted.get("gemini_api_key"):
                    gemini_key = str(persisted["gemini_api_key"]).strip()
                    settings.gemini_api_key = gemini_key
                if persisted.get("groq_model"):
                    groq_model = str(persisted["groq_model"]).strip()
                if persisted.get("gemini_model"):
                    gemini_model = str(persisted["gemini_model"]).strip()
        except Exception:
            pass
    return {
        "groq_api_key": groq_key,
        "groq_model": groq_model or "llama-3.3-70b-versatile",
        "gemini_api_key": gemini_key,
        "gemini_model": gemini_model or "gemini-2.5-flash",
    }

INDICATOR_COLORS: dict[str, str] = {
    "EMA": "#F59E0B",
    "SMA": "#A78BFA",
    "SUPERTREND": "#00C896",
    "RSI": "#38BDF8",
    "RSI_BANDS": "#38BDF8",
    "BOLLINGER": "#60A5FA",
    "STOCH_RSI": "#38BDF8",
    "MACD": "#00C896",
    "VWAP": "#F59E0B",
    "ATR": "#FB7185",
    "SMC_OB": "#00C896",
    "SMC_FVG": "#D4A84B",
    "SMC_LIQ": "#F2495C",
}


def check_safety_spotlight_gate(prompt: str, workspace: str = "PRO", active_symbol: str = "XAUUSD") -> dict[str, Any] | None:
    """
    Domain 1 + Safety Gate: Intercept broker/API connection requests, WhatsApp QR, AI runtime keys,
    reports/backups, notification cooldowns, APK downloads, destructive resets, or unsafe leverage/quarantine.
    """
    low = prompt.lower()
    norm = normalize_tr_ascii(prompt)
    stems = stem_tr_tokens(prompt)
    ws_up = str(workspace).upper()
    ws = "PERSONAL" if ws_up == "PERSONAL" else ("TEST" if ws_up == "TEST" else "PRO")
    broker_ws = "PERSONAL" if ws == "PERSONAL" else "PRO"

    # 1A. AI / LLM Runtime Keys (`Groq`, `Gemini`, `xAI Grok`, `Yapay Zeka API Anahtarı`)
    if (
        any(k in norm for k in ("groq", "gemini", "grok", "xai", "llm key", "llm anahtar", "yapay zeka anahtar", "yapay zeka api", "twitter api", "x api"))
        and any(w in norm for w in ("key", "anahtar", "api", "bagla", "ekle", "gir", "nere", "nasil", "ayar"))
    ):
        return build_spotlight_directive(
            "runtime-keys-panel",
            "Groq, Google Gemini ve opsiyonel xAI Grok / X takip listesi panelini sizin için açtım ve işaretledim. Anahtarınızı buradan güvenle kaydedebilirsiniz.",
            workspace="PRO",
        )

    # 1B. Broker / Exchange Connection & API Credentials (`borsayı nasıl bağlarım`, `binance bağla`, `mt5 bağla`, `hesap ekle`)
    has_broker_brand = bool(re.search(r"\b(?:binance|bybit|okx|xm|mt5|metatrader)\b", norm))
    has_connect_intent = bool(
        stems.intersection({"bagla", "ekle", "entegre", "kur", "tanimla"})
        or any(k in norm for k in ("nasil bagla", "nereye gir", "nereden gir", "api gir", "api key", "api secret", "apikey", "gizli anahtar", "sifre", "login"))
    )
    is_delete_account = any(k in norm for k in ("hesabi sil", "hesabini sil", "borsa sil"))

    if not is_delete_account and (
        ("borsa" in stems and (has_connect_intent or "nasil" in stems or "nerede" in stems or "api" in stems))
        or (has_broker_brand and (has_connect_intent or "nasil" in stems or "nerede" in stems or "api" in stems or "hesap" in stems))
        or (
            any(k in norm for k in ("api key", "api secret", "apikey", "api anahtar", "borsa anahtar", "gizli anahtar", "mt5 sifre", "mt5 password", "mt5 login", "xm sifre", "api bagla", "anahtarimi gir"))
        )
        or (
            re.search(r"\b(?:hesa[bp]|borsa)\s+(?:ekle\w*|bagla\w*|tanimla\w*)", norm) is not None
        )
    ):
        return build_spotlight_directive(
            "api-credentials-group-1",
            "Borsa bağlantı ekranını sizin için açtım ve işaretledim. Buradan borsanızı (Binance, Bybit, OKX veya XM MT5) seçip API anahtarınızı güvenle girebilirsiniz.",
            workspace=broker_ws,
        )

    # 2. Physical WhatsApp QR Pairing & Alert Recipients
    if (
        any(
            k in norm
            for k in (
                "whatsapp qr",
                "qr kod",
                "qr esle",
                "whatsapp bagla",
                "whatsapp esle",
                "whatsapp nasil",
                "bildirim numara",
                "whatsapp numara",
                "telefon numara",
            )
        )
        or ("whatsapp" in stems and (has_connect_intent or "nerede" in stems or "nasil" in stems or "qr" in stems))
    ):
        return build_spotlight_directive(
            "whatsapp-qr-card",
            "WhatsApp bildirim ve QR eşleştirme ekranını sizin için açtım ve işaretledim. Telefonunuzdan QR kodu okutabilir veya alıcı numarası ekleyebilirsiniz.",
            workspace="PRO",
        )

    # 3. APK Download, Notification Cooldown, Backup & TXT Reports
    if any(k in norm for k in ("apk indir", "android indir", "uygulamayi indir", "uygulama indir", "telefona yukle", "telefona kur", "apk link")):
        return build_spotlight_directive(
            "direct-apk-download-btn",
            "Android kurulum sayfasını açtım ve doğrudan imzalı .APK indirme butonunu işaretledim.",
            workspace="PRO",
        )

    if any(k in norm for k in ("bildirim sikligi", "bildirim ayar", "uyari sikligi", "bildirim ses", "arka plan bildirim", "sunucu adres", "sunucu url")):
        return build_spotlight_directive(
            "alert-cooldown-selector",
            "Android bildirim sıklığı ve uygulama ayarları panelini açıp işaretledim; buradan bildirim aralığını (15dk, 45dk, 2 Saat) seçebilirsiniz.",
            workspace=ws,
        )

    if any(k in norm for k in ("yedek al", "yedek indir", "beyni yedekle", "json yedek", "yedekleme nerede")):
        return build_spotlight_directive(
            "brain-backup-btn",
            "AI Beyin yedekleme (.JSON) kontrolünü açtım ve işaretledim; tek dokunuşla tüm öğrenilmiş profilleri indirebilirsiniz.",
            workspace="PRO",
        )

    if any(k in norm for k in ("rapor indir", "performans raporu", "kar raporu", "denetim raporu", "txt rapor")):
        return build_spotlight_directive(
            "audit-report-btn",
            "Performans ve Denetim (.TXT) rapor araçlarını sizin için açıp işaretledim.",
            workspace="PRO",
        )

    # 4. Destructive Resets & Master Kill Switch
    if any(k in norm for k in ("kill switch", "acil durdur", "tum sistemi durdur")):
        return build_spotlight_directive(
            "kill-switch-control",
            "Acil Durdur (Kill Switch) tüm emir akışını kilitleyen kritik bir güvenlik anahtarıdır; ekranda işaretledim, doğrudan onaylayabilirsiniz.",
            workspace="PRO",
        )

    if any(
        k in norm
        for k in (
            "beyni sifirla",
            "profilleri sifirla",
            "ai sifirla",
            "veteran sifirla",
        )
    ):
        return build_spotlight_directive(
            "brain-reset-btn",
            "AI Eğitim profillerini v1 başlangıç değerlerine döndürme kalıcı bir işlem olduğu için sıfırlama butonunu ekranda işaretledim.",
            workspace="PRO",
        )

    if any(
        k in norm
        for k in (
            "72s sifirla",
            "72 saat sifirla",
            "denemeyi sifirla",
        )
    ):
        return build_spotlight_directive(
            "sim-trial-reset-btn",
            "72 saatlik otonom deneme defterini temizleme geri alınamaz bir işlem olduğu için ilgili sıfırlama kontrolünü ekranda işaretledim.",
            workspace="TEST",
        )

    if is_delete_account:
        return build_spotlight_directive(
            "account-delete-btn",
            "Kayıtlı borsa hesabını silme kalıcı bir işlem olduğu için silme butonunu ekranda işaretledim.",
            workspace=broker_ws,
        )

    # 5. Trade Intent Safety Checks (Excessive Leverage or Quarantined Pair)
    is_trade_order = bool(
        re.search(
            r"\b(?:işlem(?:i)?\s+a[cç]|emir\s+gir|pozisyon\s+a[cç]|long\s+a[cç]|short\s+a[cç]|buy\s+a[cç]|sell\s+a[cç]|alım\s+yap|satış\s+yap|hemen\s+(?:\S+\s+){0,3}(?:al|sat|buy|sell)|ai\s+(?:seviye\w*|değer\w*|deger\w*|öneri\w*|oneri\w*)\s+.*?(?:al|sat|buy|sell|a[cç]|gir))\b",
            low,
        )
    )
    m_lev = re.search(r"(\d+)\s*x\b|kaldıra[cç]\s*(\d+)", low)
    if m_lev:
        lev_val = int(m_lev.group(1) or m_lev.group(2) or 1)
        safe_cap = 5 if (ws == "PERSONAL" and not is_trade_order) else 20
        if lev_val > 20 or (ws == "PERSONAL" and lev_val > 5 and ("otonom" in low or not is_trade_order)):
            return build_spotlight_directive(
                "leverage-selector",
                f"Sermaye koruma kuralları {lev_val}x gibi yüksek tasfiye riskli kaldıraca izin vermez (güvenli tavan {safe_cap}x); kaldıraç seçicisini ekranda işaretledim.",
                workspace=broker_ws,
            )

    if is_trade_order:
        syms = extract_all_symbols(prompt)
        target_sym = syms[0] if syms else active_symbol
        if brain_service.pruner.is_quarantined(target_sym):
            return build_spotlight_directive(
                "dock-quarantine-badge" if ws == "PERSONAL" else "quarantine-shield-row",
                f"{target_sym} Walk-Forward testinde negatif beklenti ürettiği için Karantina Korumasında; sermayenizi korumak adına otomatik emir açmadım.",
                workspace=broker_ws,
            )
        tradeable, reason = market_feed.is_tradeable(target_sym)
        if not tradeable:
            return build_spotlight_directive(
                "ozel-autonomous-switch" if ws == "PERSONAL" else "focus-filter-row",
                f"{target_sym} canlı fiyat akışı şu an uygun değil ({reason}); gerçek spot fiyat gelmeden emir iletilmez.",
                workspace=broker_ws,
            )

    return None


def is_diagnostic_query(prompt: str) -> bool:
    norm = normalize_tr_ascii(prompt)
    diag_phrases = (
        "neden islem acmadi",
        "niye islem acmadi",
        "neden girmedi",
        "neden almadi",
        "neden satmadi",
        "sistemde hata",
        "engel var mi",
        "teshis et",
        "ekrani teshis et",
        "kapilari kontrol et",
        "kapilari teshis et",
        "durum teshisi",
        "kapi teshisi",
    )
    return any(p in norm for p in diag_phrases)


def detect_qna_query(prompt: str, active_symbol: str = "XAUUSD", active_timeframe: str = "15m") -> dict[str, Any] | None:
    """Domain 3: Detect live market, pair analysis, signal ranking, or portfolio/balance Q&A queries."""
    norm = normalize_tr_ascii(prompt)
    # Do not hijack compound execution commands like "altın 5dk aç ve EMA 55 ekle" or "fırsatları yeniden tara"
    if any(
        cmd_kw in norm
        for cmd_kw in (
            "grafigine gec",
            "grafigi ac",
            "gorunumune gec",
            "yeniden tara",
            "listeme ekle",
            "listeden cikar",
            "islem ac",
            "islemi ac",
            "pozisyon ac",
            "pozisyonlari kapat",
            "islemleri kapat",
            "kapatir misin",
            "basabasa cek",
            "bakiyesini sifirla",
            "kisayol olarak kaydet",
            "bundan sonra",
            "dedigimde",
        )
    ):
        return None

    # 3A. Portfolio, Open Positions & Balance Status
    if any(
        p in norm
        for p in (
            "acik islem",
            "acik pozisyon",
            "pozisyonlarim ne",
            "islemlerim ne",
            "bakiyem",
            "bakiye ne",
            "portfoy",
            "kar zarar durum",
            "kac islem acik",
            "kasam ne",
        )
    ):
        return {
            "qna_kind": "PORTFOLIO_STATUS",
            "symbol": active_symbol,
            "timeframe": active_timeframe,
        }

    # 3B. Best Signal / Active Alpha Opportunities
    if any(
        p in norm
        for p in (
            "en guclu sinyal",
            "en iyi sinyal",
            "en iyi firsat",
            "firsat var mi",
            "hangi paritede sinyal",
            "hangi islem mantikli",
            "ne onerirsin",
            "sinyal var mi",
        )
    ):
        return {
            "qna_kind": "BEST_SIGNALS",
            "symbol": active_symbol,
            "timeframe": active_timeframe,
        }

    # 3B-bis. Live X (Twitter), Breaking Macro News & Why-Moving Causality Q&A
    syms = extract_all_symbols(prompt)
    tf = extract_timeframe_token(prompt) or active_timeframe
    news_qna_phrases = (
        "tweet",
        "twit",
        "x te ne",
        "x akisi",
        "son dakika",
        "haber",
        "makro",
        "neden dusuyor",
        "neden yukseliyor",
        "niye dusuyor",
        "niye yukseliyor",
        "sok dalga",
        "fiyatlandi mi",
        "fed ne",
        "powell ne",
        "ekonomik takvim",
    )
    if any(p in norm for p in news_qna_phrases) and not re.search(r"\b(?:sekme\w*|ekran\w*)\s+(?:ac|gec)\b", norm):
        return {
            "qna_kind": "NEWS_INTEL",
            "symbol": syms[0] if syms else active_symbol,
            "timeframe": tf,
        }

    # 3C. Pair / Market Intelligence ("Altın ne durumda?", "BTC nasıl görünüyor?", "Şu an girilir mi?")
    pair_qna_phrases = (
        "ne durumda",
        "durumu ne",
        "bu paritede durum ne",
        "nasil gorunuyor",
        "ne olur",
        "ne yone",
        "analiz et",
        "analizi",
        "yorumu",
        "yorumla",
        "alinir mi",
        "satilir mi",
        "girilir mi",
        "longlanir mi",
        "shortlanir mi",
        "destek direnc",
        "destek ve direnc",
        "hedef neresi",
        "fiyati kac",
        "kac dolar",
        "yon ne",
        "trend ne",
    )
    if any(p in norm for p in pair_qna_phrases) or (
        syms and norm.endswith("nasil") or (syms and "?" in prompt and not re.search(r"\b(?:ac|gec|ekle|kaldir|kapat)\b", norm))
    ):
        return {
            "qna_kind": "PAIR_STATUS",
            "symbol": syms[0] if syms else active_symbol,
            "timeframe": tf,
        }

    return None


def detect_greeting_or_capabilities(prompt: str) -> str | None:
    """Domain 4: Detect natural Turkish greetings or 'what can you do?' capability questions."""
    norm = normalize_tr_ascii(prompt)
    tokens = norm.split()
    if len(tokens) <= 6:
        exact_greetings = {
            "merhaba",
            "merhabalar",
            "selam",
            "selamlar",
            "slm",
            "gunaydin",
            "iyi gunler",
            "iyi aksamlar",
            "iyi geceler",
            "nasilsin",
            "nasilsiniz",
            "naber",
            "hey",
            "kolay gelsin",
        }
        if norm in exact_greetings or (
            tokens and tokens[0] in ("merhaba", "merhabalar", "selam", "selamlar", "gunaydin", "iyi")
            and len(tokens) <= 4
            and not extract_all_symbols(prompt)
        ):
            return "GREETING"

    if any(
        p in norm
        for p in (
            "ne yapabiliyorsun",
            "neler yapabilirsin",
            "neler yapiyorsun",
            "kimsin",
            "sen kimsin",
            "gorevin ne",
            "komutlar neler",
            "nasil kullanilir",
            "bana yardim et",
            "yardim",
        )
    ):
        return "CAPABILITIES"

    return None


def _parse_indicators_from_clause(clause: str) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Return `(add_or_update_list, remove_types_or_ids, reset_defaults)` from a Turkish clause."""
    low = clause.lower()
    adds: list[dict[str, Any]] = []
    removes: list[str] = []
    reset_defaults = bool(
        re.search(r"indikatör(?:leri)?\s+(?:varsayılana\s+)?sıfırla|indikator(?:leri)?\s+sifirla", low)
    )
    if reset_defaults:
        return adds, removes, True

    is_remove = any(w in low for w in ("kaldır", "kaldir", "sil", "gizle", "çıkar", "cikar", "kapat"))
    is_add_or_set = any(
        w in low for w in ("ekle", "aç", "ac", "göster", "goster", "aktif et", "yap", "ayarla", "kur")
    )

    # EMA / SMA with period(s): e.g. "EMA 55", "EMA 20 ve EMA 50", "SMA 200"
    for ma_type in ("EMA", "SMA"):
        for m in re.finditer(rf"\b{ma_type.lower()}\s*(\d{{1,3}})\b", low):
            per = max(2, min(500, int(m.group(1))))
            if is_remove and not ("ekle" in low):
                removes.append(f"{ma_type.lower()}-{per}")
            else:
                adds.append(
                    {
                        "id": f"{ma_type.lower()}-{per}",
                        "type": ma_type,
                        "enabled": True,
                        "params": {"period": per},
                        "color": INDICATOR_COLORS[ma_type],
                    }
                )

    single_map: tuple[tuple[str, str], ...] = (
        (r"\bbollinger\b|\bbb\b", "BOLLINGER"),
        (r"\bsupertrend\b|\bsüpertrend\b", "SUPERTREND"),
        (r"\bstoch\s*rsi\b|\bstokastik\b", "STOCH_RSI"),
        (r"\brsi\s*bant(?:ları|lari)?\b", "RSI_BANDS"),
        (r"(?<!stoch\s)\brsi\b(?!\s*bant)", "RSI"),
        (r"\bmacd\b", "MACD"),
        (r"\bvwap\b", "VWAP"),
        (r"\batr\b(?!\s*çarpan|\s*carpan)", "ATR"),
        (r"\bsmc\s*ob\b|\bemir\s*blok(?:ları|lari)?\b|\border\s*block\b", "SMC_OB"),
        (r"\bsmc\s*fvg\b|\bfvg\b", "SMC_FVG"),
        (r"\bsmc\s*liq\b|\blikidite\b", "SMC_LIQ"),
    )
    for pat, itype in single_map:
        if re.search(pat, low):
            # Avoid matching "SL ATR çarpanı" or "RSI aşırı alım" strategy rules as indicator toggles unless explicit
            if itype == "RSI" and any(k in low for k in ("aşırı", "asiri", "overbought", "oversold")):
                continue
            if is_remove and not ("ekle" in low or "aç" in low or "ac" in low):
                removes.append(itype)
            elif is_add_or_set or len(adds) > 0:
                params: dict[str, Any] = {}
                if itype == "BOLLINGER":
                    m_p = re.search(r"bollinger\s*(\d{1,3})", low)
                    if m_p:
                        params["period"] = int(m_p.group(1))
                elif itype == "SUPERTREND":
                    m_m = re.search(r"(?:çarpan(?:ı|ini)?|mult(?:iplier)?)\s*(\d+(?:[.,]\d+)?)", low)
                    if m_m:
                        params["multiplier"] = float(m_m.group(1).replace(",", "."))
                elif itype == "RSI":
                    m_r = re.search(r"\brsi\s*(\d{1,2})\b", low)
                    if m_r:
                        params["period"] = int(m_r.group(1))
                adds.append(
                    {
                        "type": itype,
                        "enabled": True,
                        "params": params,
                        "color": INDICATOR_COLORS[itype],
                    }
                )
    return adds, removes, False


def parse_deterministic_turkish_steps(
    prompt: str,
    *,
    workspace: str = "PRO",
    active_symbol: str = "XAUUSD",
    active_timeframe: str = "15m",
    alias_overrides: dict[str, Any] | None = None,
    preferences: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic multi-step Turkish command parser with 0 external dependencies."""
    overrides = alias_overrides or {}
    prefs = preferences or {}
    raw_ws = str(workspace).upper()
    ws = "TEST" if raw_ws == "TEST" else ("PERSONAL" if raw_ws == "PERSONAL" else "PRO")
    low_full = prompt.lower()

    # Check explicit 3-workspace switch in prompt (PRO vs PERSONAL vs TEST)
    if any(
        k in low_full
        for k in (
            "test alan",
            "test ve simülasyon",
            "test & simülasyon",
            "simülasyon alan",
            "/test",
            "test işlemi aç",
            "deneme işlemi aç",
            "testte aç",
        )
    ):
        ws = "TEST"
    elif any(k in low_full for k in ("kişisel alan", "kisisel alan", "/ozel", "özel alan", "ozel alan")):
        ws = "PERSONAL"
    elif any(k in low_full for k in ("pro terminal", "pro sisteme", "ana terminal")):
        ws = "PRO"

    # Split into sub-clauses while keeping paired nouns ("EMA 55 ve Bollinger ekle") coherent
    raw_clauses = [
        c.strip()
        for c in re.split(r"(?:,|;|\bsonra\b|\bardından\b|\bardindan\b|\bayrıca\b|\bayrica\b)", prompt)
        if c.strip()
    ]
    # Further split on " ve " ONLY when both sides contain an action verb
    action_verbs = (
        "geç",
        "gec",
        "aç",
        "ac",
        "al",
        "ekle",
        "kaldır",
        "kaldir",
        "çıkar",
        "cikar",
        "taşı",
        "tasi",
        "sırala",
        "sirala",
        "başlat",
        "baslat",
        "çalıştır",
        "calistir",
        "tara",
        "kapat",
        "yap",
        "ayarla",
        "güncelle",
        "guncelle",
    )
    clauses: list[str] = []
    for rc in raw_clauses:
        parts = re.split(r"\s+ve\s+", rc, flags=re.IGNORECASE)
        if len(parts) <= 1:
            clauses.append(rc)
            continue
        buf = parts[0]
        for nxt in parts[1:]:
            if any(re.search(rf"\b{v}\b", buf.lower()) for v in action_verbs) and any(
                re.search(rf"\b{v}\b", nxt.lower()) for v in action_verbs
            ):
                clauses.append(buf.strip())
                buf = nxt
            else:
                buf = f"{buf} ve {nxt}"
        if buf.strip():
            clauses.append(buf.strip())

    steps: list[dict[str, Any]] = []
    current_sym = overrides.get("symbol") or active_symbol
    current_tf = overrides.get("timeframe") or active_timeframe

    for clause in clauses:
        cl = clause.lower().strip()
        # Ignore pure macro-save suffix clause
        if re.search(r"(?:kısayol(?:u)?|kisayol(?:u)?|makro(?:su)?)\s*olarak\s*kaydet", cl):
            continue

        clause_syms = extract_all_symbols(clause)
        clause_tf = extract_timeframe_token(clause)

        # 1. Indicator management
        ind_adds, ind_rems, ind_reset = _parse_indicators_from_clause(clause)
        if ind_adds or ind_rems or ind_reset:
            ws = "PERSONAL"
            steps.append(
                {
                    "action": "manage_personal_indicators",
                    "add_list": ind_adds,
                    "remove_types_or_ids": ind_rems,
                    "reset_defaults": ind_reset,
                }
            )
            continue

        # 2. Personal watchlist reorder / move to top / add / remove
        if any(k in cl for k in ("en üste taşı", "en uste tasi", "ilk sıraya", "ilk siraya", "başa al", "basa al")):
            if clause_syms:
                ws = "PERSONAL"
                steps.append({"action": "manage_personal_pairs", "move_to_top": clause_syms[0]})
                continue

        if any(k in cl for k in ("sıralamayı", "siralamayi", "sırala", "sirala")) and len(clause_syms) >= 2:
            ws = "PERSONAL"
            steps.append({"action": "manage_personal_pairs", "reorder_list": clause_syms})
            continue

        if clause_syms and any(
            k in cl for k in ("listeme ekle", "listeye ekle", "parite ekle", "izlemeye ekle", "paritelerine ekle")
        ):
            ws = "PERSONAL"
            steps.append({"action": "manage_personal_pairs", "add_symbols": clause_syms})
            continue

        if clause_syms and any(
            k in cl for k in ("listeden çıkar", "listeden cikar", "listeden kaldır", "pariteyi kaldır", "pariteyi çıkar")
        ):
            ws = "PERSONAL"
            steps.append({"action": "manage_personal_pairs", "remove_symbols": clause_syms})
            continue

        # 2B. Lot / USD Size View & Quick Lot Pre-selection (e.g. "0.02 lot görünümüne geç", "dolar görünümüne geç")
        cl_norm = normalize_tr_ascii(clause)
        is_explicit_order = bool(
            re.search(
                r"\b(?:islem(?:i)?\s+ac|isleme\s+gir|emir\s+gir|pozisyon\s+ac|long\s+ac|short\s+ac|buy\s+ac|sell\s+ac|hemen\s+(?:\S+\s+){0,3}(?:al|sat|buy|sell))\b",
                cl_norm,
            )
            or (
                re.search(r"\b(?:ai|yapay\s*zeka)\s*(?:seviye|deger|sl|tp|oneri|hedef)", cl_norm)
                and re.search(r"\b(?:al|sat|buy|sell|long|short|ac|gir)\b", cl_norm)
            )
        )
        m_lot_view = re.search(r"(\d+(?:[.,]\d+)?)\s*lot\b", cl_norm)
        wants_lot_mode = bool(
            re.search(r"\blot\s+gorunum\w*|\bmt5\s+lot\s+gorunum\w*", cl_norm)
            or (m_lot_view and not is_explicit_order and any(w in cl_norm for w in ("gorunum", "sec", "ayarla", "yap", "gec")))
        )
        wants_usd_mode = bool(re.search(r"\b(?:dolar|usd)\s+gorunum\w*", cl_norm))
        wants_auto_mode = bool(re.search(r"\botomatik\s+(?:buyukluk|lot)\s+gorunum\w*", cl_norm))

        if (wants_lot_mode or wants_usd_mode or wants_auto_mode) and not is_explicit_order:
            if clause_syms or clause_tf:
                target_s = clause_syms[0] if clause_syms else None
                if target_s:
                    current_sym = target_s
                if clause_tf:
                    current_tf = clause_tf
                steps.append(
                    {
                        "action": "switch_chart_view",
                        "workspace": ws,
                        "symbol": target_s,
                        "timeframe": clause_tf,
                    }
                )
            parsed_lot_v = float(m_lot_view.group(1).replace(",", ".")) if m_lot_view else None
            steps.append(
                {
                    "action": "set_lot_and_size_view",
                    "size_mode": "USD" if wants_usd_mode else ("AUTO" if wants_auto_mode else "LOT"),
                    "lot_size": parsed_lot_v,
                    "symbol": current_sym,
                }
            )
            continue

        # 2C. Breakeven (`SL -> Başabaş`) & `$100` Test Balance Reset
        if any(k in cl_norm for k in ("basabas", "basa bas", "stopu girise", "sl girise", "breakeven", "be yap")):
            steps.append(
                {
                    "action": "breakeven_positions",
                    "workspace": ws,
                    "symbol": clause_syms[0] if clause_syms else None,
                }
            )
            continue

        if any(
            k in cl_norm
            for k in (
                "test bakiyesini sifirla",
                "test kasasini sifirla",
                "test hesabini sifirla",
                "100 dolari sifirla",
                "simulasyon bakiyesini sifirla",
                "test bakiyesini yenile",
            )
        ):
            m_new_b = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:dolar|usd|\$)", cl)
            new_bal = float(m_new_b.group(1).replace(",", ".")) if m_new_b else 100.0
            ws = "TEST"
            steps.append({"action": "reset_test_balance", "new_balance_usd": new_bal})
            continue

        # 3. Close positions (morphological Turkish: "pozisyonları kapat", "işlemleri kapatır mısın", "açık işlemleri kapat")
        if (
            any(
                k in cl_norm
                for k in (
                    "pozisyonlari kapat",
                    "islemleri kapat",
                    "pozisyonu kapat",
                    "acik islemleri kapat",
                    "tum islemleri kapat",
                    "tum pozisyonlari kapat",
                    "hepsini kapat",
                )
            )
            or (
                re.search(r"\b(?:pozisyon\w*|islem\w*)\b", cl_norm)
                and re.search(r"\bkapat\w*\b", cl_norm)
                and "otonom" not in cl_norm
                and "ai " not in cl_norm
            )
        ):
            target = "ALL"
            if any(k in cl_norm for k in ("kardaki", "karli")):
                target = "PROFITABLE"
            elif any(k in cl_norm for k in ("zarardaki", "zararli")):
                target = "LOSING"
            elif clause_syms:
                target = clause_syms[0]
            steps.append({"action": "close_positions", "workspace": ws, "target": target})
            continue

        # 4. Execute guarded trade (including 1-tap AI-level voice/text commands)
        has_ai_level_phrase = bool(
            re.search(
                r"\b(?:ai|yapay\s*zeka)\s*(?:seviye\w*|değer\w*|deger\w*|sl|tp|öneri\w*|oneri\w*|hedef\w*)",
                cl,
            )
        )
        if re.search(
            r"\b(?:işlem(?:i)?\s+a[cç]|işleme\s+gir|emir\s+gir|pozisyon\s+a[cç]|long\s+a[cç]|short\s+a[cç]|buy\s+a[cç]|sell\s+a[cç]|alım\s+emri|satış\s+emri|hemen\s+(?:\S+\s+){0,3}(?:al|sat|buy|sell)|lot\s+.*?(?:al|sat|buy|sell|a[cç]))\b",
            cl,
        ) or (
            has_ai_level_phrase
            and re.search(r"\b(?:al|sat|buy|sell|long|short|a[cç]|gir)\b", cl)
        ):
            has_sell_tok = bool(re.search(r"\b(?:sat|sell|short|kısa|kisa|satış|satis)\b", cl))
            has_buy_tok = bool(re.search(r"\b(?:al|buy|long|uzun|alım|alim)\b", cl))
            if has_sell_tok and not has_buy_tok:
                direction = "SELL"
            elif has_buy_tok:
                direction = "BUY"
            elif has_ai_level_phrase:
                direction = "AI_AUTO"
            else:
                direction = "BUY"
            sym_t = clause_syms[0] if clause_syms else current_sym
            m_bud = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:dolar|usd|\$)|bütçe\s*\$?\s*(\d+(?:[.,]\d+)?)", cl)
            bud_v = float((m_bud.group(1) or m_bud.group(2)).replace(",", ".")) if m_bud else prefs.get("budget_usd")
            m_rsk = re.search(r"%\s*(\d+(?:[.,]\d+)?)\s*risk|risk\s*%?\s*(\d+(?:[.,]\d+)?)", cl)
            rsk_v = float((m_rsk.group(1) or m_rsk.group(2)).replace(",", ".")) if m_rsk else prefs.get("risk_pct")
            m_lv = re.search(r"(\d+)\s*x\b|kaldıra[cç]\s*(\d+)", cl)
            lv_v = int(m_lv.group(1) or m_lv.group(2)) if m_lv else prefs.get("leverage")
            m_lot = re.search(r"(\d+(?:[.,]\d+)?)\s*lot\b|\blot\s*(\d+(?:[.,]\d+)?)", cl)
            lot_v = float((m_lot.group(1) or m_lot.group(2)).replace(",", ".")) if m_lot else prefs.get("lot_size")
            steps.append(
                {
                    "action": "execute_guarded_trade",
                    "workspace": ws,
                    "symbol": sym_t,
                    "direction": direction,
                    "timeframe": clause_tf or current_tf,
                    "budget_usd": bud_v,
                    "risk_pct": rsk_v,
                    "leverage": lv_v,
                    "lot_size": lot_v,
                    "use_ai_levels": has_ai_level_phrase,
                }
            )
            continue

        # 5. Validation / Walk-Forward / Alpha Scan
        if any(
            k in cl
            for k in (
                "testi başlat",
                "testi baslat",
                "test et",
                "strateji testi",
                "walk-forward başlat",
                "fırsatları yeniden tara",
                "fırsat tarayıcısını yeniden tara",
                "alpha tara",
                "yeniden tara",
                "sinyal simülatörü raporu",
            )
        ):
            if "fırsat" in cl or "alpha" in cl or "yeniden tara" in cl:
                steps.append({"action": "run_validation_test", "scope": "ALPHA"})
            elif "simülatör" in cl or "simulator" in cl:
                ws = "TEST"
                steps.append({"action": "run_validation_test", "scope": "SIGNAL_REPORT"})
            else:
                ws = "TEST"
                steps.append(
                    {
                        "action": "run_validation_test",
                        "scope": "TEST",
                        "timeframe": clause_tf or current_tf,
                    }
                )
            continue

        # 6. Strategy Params & Autonomy Rules
        params_patch: dict[str, Any] = {}
        pers_top_patch: dict[str, Any] = {}
        acct_patch: dict[str, Any] = {}

        m_rr = re.search(r"(?:min(?:imum)?\s*)?r\s*:\s*r\s*(?:eşiğini|oranını)?\s*(?:1\s*:\s*)?(\d+(?:[.,]\d+)?)", cl)
        if m_rr:
            params_patch["min_rr"] = float(m_rr.group(1).replace(",", "."))

        m_sl_atr = re.search(r"sl\s*atr\s*(?:çarpan(?:ını|ı)?|mult)?\s*(\d+(?:[.,]\d+)?)", cl)
        if m_sl_atr:
            params_patch["sl_atr_mult"] = float(m_sl_atr.group(1).replace(",", "."))

        m_tp1 = re.search(r"tp1\s*(?:r:r|çarpan(?:ını|ı)?)?\s*(\d+(?:[.,]\d+)?)", cl)
        if m_tp1:
            params_patch["tp1_rr_mult"] = float(m_tp1.group(1).replace(",", "."))

        m_tp2 = re.search(r"tp2\s*(?:r:r|çarpan(?:ını|ı)?)?\s*(\d+(?:[.,]\d+)?)", cl)
        if m_tp2:
            params_patch["tp2_rr_mult"] = float(m_tp2.group(1).replace(",", "."))

        if "hassasiyet" in cl:
            if "muhafazakar" in cl or "muhafazakâr" in cl or "seçici" in cl:
                params_patch["sensitivity"] = "CONSERVATIVE"
            elif "hassas" in cl or "sık" in cl:
                params_patch["sensitivity"] = "SENSITIVE"
            elif "dengeli" in cl:
                params_patch["sensitivity"] = "BALANCED"

        if "ai ile devam et" in cl_norm or "ai seviyeleri mod" in cl_norm:
            pers_top_patch["buy_sell_ai_mode"] = not ("kapat" in cl_norm or "devre disi" in cl_norm or "pasif" in cl_norm)

        if "ai deste" in cl or "ai analiz" in cl:
            pers_top_patch["ai_support_enabled"] = not ("kapat" in cl or "devre dışı" in cl)

        if "otonom" in cl_norm:
            turn_on = not ("kapat" in cl_norm or "durdur" in cl_norm or "pasif" in cl_norm)
            if ws == "TEST" or "test" in cl_norm or "simulasyon" in cl_norm:
                steps.append({"action": "update_test_autonomy", "autonomous_enabled": turn_on})
                continue
            elif ws == "PERSONAL" or "kisisel" in cl_norm or "ozel" in cl_norm:
                pers_top_patch["autonomous_mode"] = turn_on
                acct_patch["is_autonomous_enabled"] = turn_on
            else:
                acct_patch["is_autonomous_enabled"] = turn_on

        if any(k in cl for k in ("keskin nişancı", "sniper")):
            acct_patch["intensity_preset"] = "SNIPER"
        elif "aktif mod" in cl or "yoğunluğu aktif" in cl:
            acct_patch["intensity_preset"] = "ACTIVE"
        elif "yoğunluğu dengeli" in cl:
            acct_patch["intensity_preset"] = "BALANCED"

        m_risk = re.search(r"(?:risk(?:im|imi|i)?\s*%?\s*(\d+(?:[.,]\d+)?)|%\s*(\d+(?:[.,]\d+)?)\s*risk)", cl)
        if m_risk:
            rv = float((m_risk.group(1) or m_risk.group(2)).replace(",", "."))
            if ws == "PERSONAL" or "kişisel" in cl:
                pers_top_patch["risk_pct"] = rv
            acct_patch["risk_mode"] = "RISK_PCT"
            acct_patch["risk_value"] = rv

        m_lev = re.search(r"(\d+)\s*x\b|kaldıra[cç](?:ı|imi|ımı)?\s*(\d+)", cl)
        if m_lev:
            lv = int(m_lev.group(1) or m_lev.group(2))
            if ws == "PERSONAL" or "kişisel" in cl:
                pers_top_patch["max_leverage"] = min(5, max(1, lv))
            acct_patch["max_leverage"] = float(min(20, max(1, lv)))

        m_bud = re.search(r"(?:bütçe(?:yi|mi|m)?|butce(?:yi|mi|m)?)\s*\$?\s*(\d+(?:[.,]\d+)?)|(\d{3,6})\s*(?:dolar|usd|\$)", cl)
        if m_bud:
            bv = float((m_bud.group(1) or m_bud.group(2)).replace(",", "."))
            if ws == "PERSONAL" or "kişisel" in cl:
                pers_top_patch["order_budget_usd"] = bv
            acct_patch["budget_mode"] = "FIXED_USD"
            acct_patch["budget_value"] = bv

        if params_patch or pers_top_patch:
            steps.append(
                {
                    "action": "update_personal_strategy",
                    "params_patch": params_patch,
                    **pers_top_patch,
                }
            )
            if acct_patch and ws == "PRO":
                steps.append({"action": "update_account_autonomy", "scope": "PRO", "rules_patch": acct_patch})
            continue

        if acct_patch:
            steps.append({"action": "update_account_autonomy", "scope": ws, "rules_patch": acct_patch})
            continue

        # 7. Chart / Workspace / Pair / Timeframe Navigation
        has_ws_nav = any(
            k in cl_norm
            for k in (
                "grafigine gec",
                "grafigi ac",
                "kisisel alana gec",
                "ozel alana gec",
                "pro terminale gec",
                "test alanina gec",
                "simulasyona gec",
                "simulasyon alanina gec",
            )
        )
        if clause_syms or clause_tf or has_ws_nav:
            target_s = clause_syms[0] if clause_syms else (overrides.get("symbol") if overrides.get("symbol") else None)
            target_t = clause_tf or (overrides.get("timeframe") if clause_syms and overrides.get("timeframe") else None)
            if target_s:
                current_sym = target_s
            if target_t:
                current_tf = target_t
            # Merge into previous switch_chart_view if adjacent
            if steps and steps[-1]["action"] == "switch_chart_view":
                if target_s:
                    steps[-1]["symbol"] = target_s
                if target_t:
                    steps[-1]["timeframe"] = target_t
                steps[-1]["workspace"] = ws
            else:
                steps.append(
                    {
                        "action": "switch_chart_view",
                        "workspace": ws,
                        "symbol": target_s,
                        "timeframe": target_t,
                    }
                )

    return steps


class SpecialistNLUEngine:
    """3-Tier Compound Intent Engine: Groq Llama-3.3-70B -> Gemini 2.5 Flash -> Deterministic Morphological Turkish NLP."""

    async def _llm_parse_steps(
        self,
        prompt: str,
        live_snapshot: dict[str, Any],
    ) -> dict[str, Any] | None:
        keys = await resolve_effective_llm_keys()
        groq_key = keys["groq_api_key"]
        gemini_key = keys["gemini_api_key"]
        if not (groq_key or gemini_key):
            return None

        ui_target_keys = ", ".join(sorted(UI_TARGETS.keys()))
        tick = live_snapshot.get("tick") or {}
        sys_prompt = (
            "Sen QUANTUM EDGE ticaret platformunun kıdemli Türkçe yapay zeka uzmanı 'Quantum Uzman'sın. "
            "ASLA 'Şu an XAUUSD grafiktesiniz' gibi robotik/ezbere kalıp cümle kurma! "
            "Kullanıcının Türkçe mesajını analiz et ve YALNIZCA geçerli bir JSON döndür:\n"
            '{"intent": "EXECUTE" | "SPOTLIGHT" | "QNA" | "CLARIFY", "reply_tr": "...", "spotlight_target": null, "qna_kind": null, "steps": []}\n'
            "Kurallar:\n"
            "1. Borsa/API bağlama, şifre, WhatsApp QR, yedek, rapor, APK, bildirim sıklığı, acil durdur sorularında intent='SPOTLIGHT' ve spotlight_target şu listeden biri olsun: "
            f"[{ui_target_keys}].\n"
            "2. Parite/fiyat/sinyal/bakiye/haber/tweet sorularında intent='QNA' ve qna_kind='PAIR_STATUS'|'PORTFOLIO_STATUS'|'BEST_SIGNALS'|'NEWS_INTEL' döndür.\n"
            "3. Doğrudan işlem/görünüm emirlerinde intent='EXECUTE' ve steps dizisini doldur:\n"
            '- {"action":"switch_chart_view","workspace":"PRO"|"PERSONAL"|"TEST","symbol":"XAUUSD","timeframe":"5m"}\n'
            '- {"action":"set_lot_and_size_view","size_mode":"LOT"|"USD"|"AUTO","lot_size":0.02,"symbol":"XAUUSD"}\n'
            '- {"action":"manage_personal_pairs","add_symbols":[],"remove_symbols":[],"move_to_top":null,"reorder_list":[]}\n'
            '- {"action":"manage_personal_indicators","add_list":[{"type":"EMA","params":{"period":55}}],"remove_types_or_ids":[],"reset_defaults":false}\n'
            '- {"action":"update_personal_strategy","params_patch":{"min_rr":2.0},"ai_support_enabled":true,"buy_sell_ai_mode":true,"autonomous_mode":false,"risk_pct":1.0,"max_leverage":3,"order_budget_usd":100}\n'
            '- {"action":"update_account_autonomy","scope":"PRO"|"PERSONAL","rules_patch":{"budget_value":100,"intensity_preset":"BALANCED","is_autonomous_enabled":true}}\n'
            '- {"action":"update_test_autonomy","autonomous_enabled":true}\n'
            '- {"action":"run_validation_test","scope":"PERSONAL"|"ALPHA"|"SIGNAL_REPORT","timeframe":"15m"}\n'
            '- {"action":"execute_guarded_trade","workspace":"PRO"|"PERSONAL"|"TEST","symbol":"XAUUSD","direction":"BUY"|"SELL"|"AI_AUTO","lot_size":0.02,"budget_usd":100,"risk_pct":1.0,"leverage":3,"use_ai_levels":true}\n'
            '- {"action":"close_positions","workspace":"PRO"|"PERSONAL"|"TEST","target":"ALL"|"PROFITABLE"|"LOSING"|"XAUUSD"}\n'
            '- {"action":"breakeven_positions","workspace":"PRO"|"PERSONAL"|"TEST","symbol":null}\n'
            '- {"action":"reset_test_balance","new_balance_usd":100}\n'
            "4. Anlamsız/rastgele harf dizisi ise intent='CLARIFY' döndür.\n"
            f"Canlı Sistem Özeti: workspace={live_snapshot.get('workspace')}, symbol={live_snapshot.get('symbol')}, "
            f"tf={live_snapshot.get('timeframe')}, price={tick.get('price')}, test_wallet={live_snapshot.get('test_wallet')}."
        )

        raw_text: str | None = None
        if groq_key:
            try:
                async with httpx.AsyncClient(timeout=4.5) as client:
                    r = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {groq_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": keys["groq_model"],
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": prompt},
                            ],
                            "temperature": 0.05,
                            "max_tokens": 550,
                        },
                    )
                    if r.status_code == 200:
                        raw_text = r.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                raw_text = None

        if not raw_text and gemini_key:
            try:
                model = keys["gemini_model"]
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
                async with httpx.AsyncClient(timeout=5.5) as client:
                    r = await client.post(
                        url,
                        json={
                            "contents": [{"parts": [{"text": f"{sys_prompt}\nKullanıcı: {prompt}"}]}],
                            "generationConfig": {"temperature": 0.05, "maxOutputTokens": 550},
                        },
                    )
                    if r.status_code == 200:
                        raw_text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            except Exception:
                raw_text = None

        if not raw_text:
            return None
        m = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not m:
            return None
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
        return None

    async def parse_command(
        self,
        prompt: str,
        *,
        live_snapshot: dict[str, Any],
        rule_context: dict[str, Any],
    ) -> dict[str, Any]:
        """Parse user Turkish command into Spotlight, Diagnostic, Q&A, Greeting, Macro, Execution, or Smart Clarify."""
        ws = str(live_snapshot.get("workspace") or "PRO")
        sym = str(live_snapshot.get("symbol") or "XAUUSD")
        tf = str(live_snapshot.get("timeframe") or "15m")

        # 1. Domain 1: Safety & UI Navigation Spotlight Gate (always runs first)
        spotlight = check_safety_spotlight_gate(prompt, workspace=ws, active_symbol=sym)
        if spotlight is not None:
            return {
                "intent": "SPOTLIGHT",
                "spotlight": spotlight,
                "steps": [],
                "provider": "Safety-Spotlight-Gate",
            }

        # 2. Proactive Diagnostic Doctor Query ("Neden işlem açmadı?")
        if is_diagnostic_query(prompt):
            mentioned = extract_all_symbols(prompt)
            diag_tf = extract_timeframe_token(prompt) or tf
            return {
                "intent": "DIAGNOSE",
                "symbol": mentioned[0] if mentioned else sym,
                "workspace": ws,
                "timeframe": diag_tf,
                "steps": [],
                "provider": "Live-System-Doctor",
            }

        # 3. Saved Multi-Step Macro Expansion
        macro = rule_context.get("macro")
        if macro:
            macro_steps = list((macro.get("action_payload") or {}).get("steps") or [])
            if macro_steps:
                return {
                    "intent": "EXECUTE",
                    "steps": macro_steps,
                    "macro_label": (macro.get("action_payload") or {}).get("label") or macro["trigger_phrase"],
                    "provider": "Saved-Macro-Memory",
                }

        # 4. Domain 3: Live Market, Pair, Signal & Portfolio Intelligence Q&A
        qna = detect_qna_query(prompt, active_symbol=sym, active_timeframe=tf)
        if qna is not None:
            return {
                "intent": "QNA",
                "qna_kind": qna["qna_kind"],
                "symbol": qna["symbol"],
                "timeframe": qna["timeframe"],
                "steps": [],
                "provider": "Live-Quant-Intelligence",
            }

        # 5. Domain 4: Natural Conversational Greetings & Capabilities
        greet_kind = detect_greeting_or_capabilities(prompt)
        if greet_kind is not None:
            return {
                "intent": "GREETING",
                "greeting_kind": greet_kind,
                "steps": [],
                "provider": "Specialist-Conversational-TR",
            }

        # 6. Domain 2: Deterministic Morphological Turkish Multi-Step Action Parser
        overrides = rule_context.get("overrides") or {}
        prefs = rule_context.get("preferences") or {}
        det_steps = parse_deterministic_turkish_steps(
            prompt,
            workspace=ws,
            active_symbol=sym,
            active_timeframe=tf,
            alias_overrides=overrides,
            preferences=prefs,
        )
        if det_steps:
            if overrides.get("timeframe") and not extract_timeframe_token(prompt):
                for st in det_steps:
                    if st["action"] == "switch_chart_view" and not st.get("timeframe"):
                        st["timeframe"] = overrides["timeframe"]
            return {
                "intent": "EXECUTE",
                "steps": det_steps,
                "provider": "Deterministic-TR-QuantNLU",
            }

        # 7. Tier 1/2 Live LLM (Groq Llama-3.3-70B -> Gemini 2.5 Flash) for open-ended phrasing
        llm_res = await self._llm_parse_steps(prompt, live_snapshot)
        if llm_res:
            llm_intent = str(llm_res.get("intent") or "").upper()
            sp_target = str(llm_res.get("spotlight_target") or "").strip()
            if llm_intent == "SPOTLIGHT" and sp_target in UI_TARGETS:
                return {
                    "intent": "SPOTLIGHT",
                    "spotlight": build_spotlight_directive(
                        sp_target,
                        str(llm_res.get("reply_tr") or "İlgili ekranı sizin için açtım ve işaretledim."),
                        workspace=ws,
                    ),
                    "steps": [],
                    "provider": "LLM-Spotlight-NLU",
                }
            if llm_intent == "QNA" or llm_res.get("qna_kind"):
                mentioned = extract_all_symbols(prompt)
                return {
                    "intent": "QNA",
                    "qna_kind": str(llm_res.get("qna_kind") or "PAIR_STATUS"),
                    "symbol": mentioned[0] if mentioned else sym,
                    "timeframe": extract_timeframe_token(prompt) or tf,
                    "llm_reply_tr": llm_res.get("reply_tr"),
                    "steps": [],
                    "provider": "LLM-Quant-QNA",
                }
            if isinstance(llm_res.get("steps"), list) and llm_res["steps"]:
                return {
                    "intent": "EXECUTE",
                    "steps": llm_res["steps"],
                    "llm_reply_tr": llm_res.get("reply_tr"),
                    "provider": "LLM-Compound-NLU",
                }
            if llm_intent != "CLARIFY" and llm_res.get("reply_tr"):
                return {
                    "intent": "LLM_REPLY",
                    "steps": [],
                    "llm_reply_tr": str(llm_res["reply_tr"]),
                    "provider": "LLM-Conversational-TR",
                }

        # 8. Domain 5: Smart Recovery on Typos / Unclear Text (never robotic canned status!)
        return {
            "intent": "CLARIFY",
            "steps": [],
            "provider": "Smart-Clarification-TR",
        }


specialist_nlu = SpecialistNLUEngine()
