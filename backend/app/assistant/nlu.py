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
from app.assistant.registry import build_spotlight_directive
from app.brain.meta_learner import brain_service
from app.config import settings
from app.market.feed import market_feed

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
    Strictly intercept secret credentials, physical QR pairing, destructive resets,
    excessive leverage, or quarantined/disconnected trade attempts BEFORE execution.
    """
    low = prompt.lower()
    ws = "PERSONAL" if str(workspace).upper() == "PERSONAL" else "PRO"

    # 1. Secret API Credentials / Passwords
    cred_keywords = (
        "api key",
        "api secret",
        "apikey",
        "gizli anahtar",
        "borsa anahtar",
        "mt5 şifre",
        "mt5 sifre",
        "mt5 password",
        "mt5 login",
        "xm şifre",
        "xm sifre",
        "api bağla",
        "api bagla",
        "api gir",
        "anahtarımı gir",
        "anahtarimi gir",
        "groq key",
        "groq anahtar",
        "gemini key",
        "gemini anahtar",
    )
    if any(k in low for k in cred_keywords):
        if "groq" in low or "gemini" in low:
            return build_spotlight_directive(
                "runtime-keys-panel",
                "Güvenlik gereği Groq ve Gemini API anahtarları sohbet geçmişine yazılmaz; şifreli anahtar panelini sizin için açıp işaretledim.",
                workspace="PRO",
            )
        return build_spotlight_directive(
            "api-credentials-group-1",
            "Güvenlik gereği borsa API anahtarları ve MT5 şifreleri sohbete yazılmaz; şifreli bağlantı kartını sizin için açıp işaretledim.",
            workspace=ws,
        )

    # 2. Physical WhatsApp QR Pairing
    if any(
        k in low
        for k in (
            "whatsapp qr",
            "qr kod",
            "qr eşle",
            "qr esle",
            "whatsapp bağla",
            "whatsapp bagla",
            "whatsapp eşleştir",
            "whatsapp eslestir",
        )
    ):
        return build_spotlight_directive(
            "whatsapp-qr-card",
            "WhatsApp eşleşmesi telefonunuzdan fiziksel QR kod okutma gerektirdiği için WhatsApp Köprüsü ekranını açıp işaretledim.",
            workspace="PRO",
        )

    # 3. Destructive Resets & Master Kill Switch
    if any(k in low for k in ("kill switch", "acil durdur", "tüm sistemi durdur", "tum sistemi durdur")):
        return build_spotlight_directive(
            "kill-switch-control",
            "Acil Durdur (Kill Switch) tüm emir akışını kilitleyen kritik bir güvenlik anahtarıdır; ekranda işaretledim, doğrudan onaylayabilirsiniz.",
            workspace="PRO",
        )

    if any(
        k in low
        for k in (
            "beyni sıfırla",
            "beyni sifirla",
            "profilleri sıfırla",
            "profilleri sifirla",
            "ai sıfırla",
            "ai sifirla",
            "veteran sıfırla",
        )
    ):
        return build_spotlight_directive(
            "brain-reset-btn",
            "AI Eğitim profillerini v1 başlangıç değerlerine döndürme kalıcı bir işlem olduğu için sıfırlama butonunu ekranda işaretledim.",
            workspace="PRO",
        )

    if any(
        k in low
        for k in (
            "72s sıfırla",
            "72 saat sıfırla",
            "denemeyi sıfırla",
            "denemeyi sifirla",
            "simülasyonu sıfırla",
            "simulasyonu sifirla",
        )
    ):
        return build_spotlight_directive(
            "sim-trial-reset-btn",
            "72 saatlik otonom deneme defterini temizleme geri alınamaz bir işlem olduğu için ilgili sıfırlama kontrolünü ekranda işaretledim.",
            workspace="PRO",
        )

    if any(k in low for k in ("hesabı sil", "hesabi sil", "borsa hesabını sil", "borsa hesabini sil")):
        return build_spotlight_directive(
            "account-delete-btn",
            "Kayıtlı borsa hesabını silme kalıcı bir işlem olduğu için silme butonunu ekranda işaretledim.",
            workspace=ws,
        )

    # 4. Trade Intent Safety Checks (Excessive Leverage or Quarantined Pair)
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
                workspace=ws,
            )

    if is_trade_order:
        syms = extract_all_symbols(prompt)
        target_sym = syms[0] if syms else active_symbol
        if brain_service.pruner.is_quarantined(target_sym):
            return build_spotlight_directive(
                "dock-quarantine-badge" if ws == "PERSONAL" else "quarantine-shield-row",
                f"{target_sym} Walk-Forward testinde negatif beklenti ürettiği için Karantina Korumasında; sermayenizi korumak adına otomatik emir açmadım.",
                workspace=ws,
            )
        tradeable, reason = market_feed.is_tradeable(target_sym)
        if not tradeable:
            return build_spotlight_directive(
                "ozel-autonomous-switch" if ws == "PERSONAL" else "focus-filter-row",
                f"{target_sym} canlı fiyat akışı şu an uygun değil ({reason}); gerçek spot fiyat gelmeden emir iletilmez.",
                workspace=ws,
            )

    return None


def is_diagnostic_query(prompt: str) -> bool:
    low = prompt.lower()
    diag_phrases = (
        "neden işlem açmadı",
        "neden islem acmadi",
        "niye işlem açmadı",
        "neden girmedi",
        "neden almadı",
        "neden satmadı",
        "bu paritede durum ne",
        "sistemde hata",
        "engel var mı",
        "engel var mi",
        "teşhis et",
        "teshis et",
        "ekranı teşhis et",
        "kapıları kontrol et",
        "kapıları teşhis et",
        "durum teşhisi",
    )
    return any(p in low for p in diag_phrases)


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

        # 3. Close positions
        if any(k in cl for k in ("pozisyonları kapat", "pozisyonlari kapat", "işlemleri kapat", "islemleri kapat", "pozisyonu kapat")):
            target = "ALL"
            if any(k in cl for k in ("kârdaki", "kardaki", "kârlı", "karli")):
                target = "PROFITABLE"
            elif any(k in cl for k in ("zarardaki", "zararlı", "zararli")):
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

        if "ai deste" in cl or "ai analiz" in cl:
            pers_top_patch["ai_support_enabled"] = not ("kapat" in cl or "devre dışı" in cl)

        if "otonom" in cl:
            turn_on = not ("kapat" in cl or "durdur" in cl or "pasif" in cl)
            if ws == "PERSONAL" or "kişisel" in cl or "kisisel" in cl:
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
        if clause_syms or clause_tf or any(k in cl for k in ("grafiğine geç", "grafiği aç", "kişisel alana geç", "pro terminale geç")):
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
    """3-Tier Compound Intent Engine: Groq Llama-3.3-70B -> Gemini 2.5 Flash -> Deterministic Turkish NLP."""

    async def _llm_parse_steps(
        self,
        prompt: str,
        live_snapshot: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not (settings.groq_api_key or settings.gemini_api_key):
            return None

        sys_prompt = (
            "Sen QUANTUM EDGE ticaret sisteminin eylem-öncelikli uzmanı 'Quantum Uzman'sın. "
            "Kullanıcının Türkçe emrini JSON olarak ayrıştır. Yalnızca geçerli JSON döndür:\n"
            '{"reply_tr": "...", "steps": [ ... ]}\n'
            "İzin verilen action tipleri:\n"
            '- {"action":"switch_chart_view","workspace":"PRO"|"PERSONAL","symbol":"XAUUSD","timeframe":"5m"}\n'
            '- {"action":"manage_personal_pairs","add_symbols":[],"remove_symbols":[],"move_to_top":null,"reorder_list":[]}\n'
            '- {"action":"manage_personal_indicators","add_list":[{"type":"EMA","params":{"period":55}}],"remove_types_or_ids":[],"reset_defaults":false}\n'
            '- {"action":"update_personal_strategy","params_patch":{"min_rr":2.0},"ai_support_enabled":true,"autonomous_mode":false,"risk_pct":1.0,"max_leverage":3,"order_budget_usd":1000}\n'
            '- {"action":"update_account_autonomy","scope":"PRO"|"PERSONAL","rules_patch":{"budget_value":2500,"intensity_preset":"BALANCED","is_autonomous_enabled":true}}\n'
            '- {"action":"run_validation_test","scope":"PERSONAL"|"ALPHA"|"SIGNAL_REPORT","timeframe":"15m"}\n'
            '- {"action":"execute_guarded_trade","workspace":"PRO"|"PERSONAL"|"TEST","symbol":"XAUUSD","direction":"BUY"|"SELL"|"AI_AUTO","lot_size":0.02,"budget_usd":100,"risk_pct":1.0,"leverage":3,"use_ai_levels":true}\n'
            '- {"action":"close_positions","workspace":"PRO"|"PERSONAL","target":"ALL"|"PROFITABLE"|"LOSING"|"XAUUSD"}\n'
            f"Aktif Durum: workspace={live_snapshot.get('workspace')}, symbol={live_snapshot.get('symbol')}, tf={live_snapshot.get('timeframe')}."
        )

        raw_text: str | None = None
        if settings.groq_api_key:
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    r = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {settings.groq_api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": settings.groq_model or "llama-3.3-70b-versatile",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": prompt},
                            ],
                            "temperature": 0.05,
                            "max_tokens": 500,
                        },
                    )
                    if r.status_code == 200:
                        raw_text = r.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                raw_text = None

        if not raw_text and settings.gemini_api_key:
            try:
                model = settings.gemini_model or "gemini-2.5-flash"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={settings.gemini_api_key}"
                async with httpx.AsyncClient(timeout=5.0) as client:
                    r = await client.post(
                        url,
                        json={
                            "contents": [{"parts": [{"text": f"{sys_prompt}\nKullanıcı: {prompt}"}]}],
                            "generationConfig": {"temperature": 0.05, "maxOutputTokens": 500},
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
            if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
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
        """Parse user Turkish command into Spotlight, Diagnostic, Macro, or Multi-Step Execution Plan."""
        ws = str(live_snapshot.get("workspace") or "PRO")
        sym = str(live_snapshot.get("symbol") or "XAUUSD")
        tf = str(live_snapshot.get("timeframe") or "15m")

        # 1. Hard Safety & Suitability Spotlight Gate (always runs first)
        spotlight = check_safety_spotlight_gate(prompt, workspace=ws, active_symbol=sym)
        if spotlight is not None:
            return {
                "intent": "SPOTLIGHT",
                "spotlight": spotlight,
                "steps": [],
                "provider": "Safety-Spotlight-Gate",
            }

        # 2. Proactive Diagnostic Doctor Query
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

        # 4. Deterministic Turkish Multi-Step Parser (fast, exact, handles compound casual Turkish)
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
            # Apply learned overrides onto matching switch_chart_view steps if timeframe wasn't explicitly typed
            if overrides.get("timeframe") and not extract_timeframe_token(prompt):
                for st in det_steps:
                    if st["action"] == "switch_chart_view" and not st.get("timeframe"):
                        st["timeframe"] = overrides["timeframe"]
            return {
                "intent": "EXECUTE",
                "steps": det_steps,
                "provider": "Deterministic-TR-QuantNLU",
            }

        # 5. Tier 1/2 LLM Fallback for open-ended phrasing
        llm_res = await self._llm_parse_steps(prompt, live_snapshot)
        if llm_res and llm_res.get("steps"):
            return {
                "intent": "EXECUTE",
                "steps": llm_res["steps"],
                "llm_reply_tr": llm_res.get("reply_tr"),
                "provider": "LLM-Compound-NLU",
            }

        return {
            "intent": "INFO",
            "steps": [],
            "llm_reply_tr": (llm_res or {}).get("reply_tr"),
            "provider": "Quant-Specialist-Guide",
        }


specialist_nlu = SpecialistNLUEngine()
