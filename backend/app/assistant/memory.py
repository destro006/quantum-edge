"""Persistent 3-Way Continuous Learning Memory for `Quantum Uzman` Specialist."""

from __future__ import annotations

import re
import time
from typing import Any
import uuid

from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.market.instruments import INSTRUMENTS

COLLOQUIAL_SYMBOL_ALIASES: dict[str, str] = {
    "altın": "XAUUSD",
    "altin": "XAUUSD",
    "altına": "XAUUSD",
    "altina": "XAUUSD",
    "altını": "XAUUSD",
    "altini": "XAUUSD",
    "ons": "XAUUSD",
    "gold": "XAUUSD",
    "xau": "XAUUSD",
    "xauusd": "XAUUSD",
    "gümüş": "XAGUSD",
    "gumus": "XAGUSD",
    "gümüşe": "XAGUSD",
    "silver": "XAGUSD",
    "xag": "XAGUSD",
    "xagusd": "XAGUSD",
    "btc": "BTC/USDT",
    "bitcoin": "BTC/USDT",
    "bitcoine": "BTC/USDT",
    "btcusdt": "BTC/USDT",
    "eth": "ETH/USDT",
    "ether": "ETH/USDT",
    "ethereum": "ETH/USDT",
    "ethereuma": "ETH/USDT",
    "ethusdt": "ETH/USDT",
    "sol": "SOL/USDT",
    "solana": "SOL/USDT",
    "solusdt": "SOL/USDT",
    "bnb": "BNB/USDT",
    "bnbusdt": "BNB/USDT",
    "xrp": "XRP/USDT",
    "ripple": "XRP/USDT",
    "xrpusdt": "XRP/USDT",
    "doge": "DOGE/USDT",
    "dogecoin": "DOGE/USDT",
    "dogeusdt": "DOGE/USDT",
    "euro": "EURUSD",
    "parite": "EURUSD",
    "eurusd": "EURUSD",
    "sterlin": "GBPUSD",
    "pound": "GBPUSD",
    "gbpusd": "GBPUSD",
    "yen": "USDJPY",
    "usdjpy": "USDJPY",
    "gbpjpy": "GBPJPY",
    "audusd": "AUDUSD",
    "avustralya": "AUDUSD",
    "usdcad": "USDCAD",
    "usdchf": "USDCHF",
    "frank": "USDCHF",
    "nzdusd": "NZDUSD",
    "kiwi": "NZDUSD",
    "eurjpy": "EURJPY",
    "nazdak": "NAS100",
    "nasdaq": "NAS100",
    "nas100": "NAS100",
    "dow": "US30",
    "dowjones": "US30",
    "us30": "US30",
}

TIMEFRAME_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b1\s*(?:dk|dakika|dakikalık|dakikalığa|dakikalik|dakikaliga|m)\b", "1m"),
    (r"\b5\s*(?:dk|dakika|dakikalık|dakikalığa|dakikalik|dakikaliga|m)\b", "5m"),
    (r"\b15\s*(?:dk|dakika|dakikalık|dakikalığa|dakikalik|dakikaliga|m)\b", "15m"),
    (r"\b(?:1\s*(?:saat|saatlik|saatliğe|saatlige|s|h)|saatlik)\b", "1h"),
    (r"\b4\s*(?:saat|saatlik|saatliğe|saatlige|s|h)\b", "4h"),
    (r"\b(?:1\s*(?:gün|gun|günlük|gunluk|g|d)|günlük|gunluk)\b", "1d"),
)


def extract_timeframe_token(text: str) -> str | None:
    low = text.lower()
    for pat, tf in TIMEFRAME_PATTERNS:
        if re.search(pat, low):
            return tf
    return None


def extract_all_symbols(text: str) -> list[str]:
    """Extract canonical instrument symbols in order of appearance (with Turkish suffix stripping)."""
    low = text.lower().replace("i̇", "i")
    found: list[tuple[int, str]] = []
    # Direct canonical symbols first
    for sym in INSTRUMENTS:
        idx = low.find(sym.lower())
        if idx >= 0:
            found.append((idx, sym))
        compact = sym.replace("/", "").lower()
        idx2 = low.find(compact)
        if idx2 >= 0:
            found.append((idx2, sym))
    # Turkish colloquial tokens + agglutinative suffixes
    tr_suffixes = (
        "'nda", "'nde", "'dan", "'den", "'tan", "'ten", "'nın", "'nin", "'nun", "'nün",
        "'da", "'de", "'ta", "'te", "'ya", "'ye", "'na", "'ne", "'yı", "'yi", "'yu", "'yü",
        "'ın", "'in", "'un", "'ün", "'u", "'ü", "'ı", "'i", "'a", "'e",
        "ndan", "nden", "dan", "den", "tan", "ten", "nda", "nde", "nin", "nın", "nun", "nün",
        "da", "de", "ta", "te", "ya", "ye", "yı", "yi", "yu", "yü", "ın", "in", "un", "ün",
        "u", "ü", "ı", "i", "a", "e",
    )
    for m in re.finditer(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9/']+", low):
        tok = m.group(0).strip("/")
        candidates = [tok]
        for suf in tr_suffixes:
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                candidates.append(tok[: -len(suf)])
        for cand in candidates:
            if cand in COLLOQUIAL_SYMBOL_ALIASES:
                found.append((m.start(), COLLOQUIAL_SYMBOL_ALIASES[cand]))
                break
    found.sort(key=lambda x: x[0])
    ordered: list[str] = []
    for _, s in found:
        if s not in ordered:
            ordered.append(s)
    return ordered


def _extract_preference_payload(text: str) -> dict[str, Any]:
    low = text.lower()
    payload: dict[str, Any] = {}
    syms = extract_all_symbols(text)
    if syms:
        payload["symbol"] = syms[0]
    tf = extract_timeframe_token(text)
    if tf:
        payload["timeframe"] = tf
    m_risk = re.search(r"(?:risk(?:im|i)?\s*%?\s*(\d+(?:[.,]\d+)?)|%\s*(\d+(?:[.,]\d+)?)\s*risk)", low)
    if m_risk:
        raw_r = (m_risk.group(1) or m_risk.group(2) or "1.0").replace(",", ".")
        payload["risk_pct"] = max(0.1, min(5.0, float(raw_r)))
    m_lev = re.search(r"(\d+)\s*x\b|kaldıra[cç](?:ım|im)?\s*(\d+)", low)
    if m_lev:
        raw_l = m_lev.group(1) or m_lev.group(2) or "3"
        payload["leverage"] = max(1, min(20, int(raw_l)))
    m_bud = re.search(r"(?:bütçe(?:m|yi)?|butce(?:m|yi)?)\s*\$?\s*(\d+(?:[.,]\d+)?)|(\d{1,6})\s*(?:dolar|usd|\$)", low)
    if m_bud:
        raw_b = (m_bud.group(1) or m_bud.group(2) or "100").replace(",", ".")
        payload["budget_usd"] = max(1.0, float(raw_b))
    return payload


class SpecialistMemoryEngine:
    """Manages explicit rules/aliases, post-Undo 90s implicit learning, and saved multi-step macros."""

    POST_UNDO_WINDOW_SEC = 90.0

    def __init__(self, storage: BrainStorage | None = None) -> None:
        self._explicit_storage = storage
        self._last_undo_context: dict[str, Any] | None = None
        self._last_executed_record: dict[str, Any] | None = None

    def _storage(self) -> BrainStorage:
        if self._explicit_storage is not None:
            return self._explicit_storage
        return brain_service.storage

    async def list_rules(self, active_only: bool = True) -> list[dict[str, Any]]:
        return await self._storage().list_assistant_rules(active_only=active_only)

    async def save_rule(
        self,
        *,
        rule_type: str,
        trigger_phrase: str,
        action_payload: dict[str, Any],
        scope: str = "GLOBAL",
        rule_id: str | None = None,
    ) -> dict[str, Any]:
        clean_trigger = trigger_phrase.strip().lower()
        existing = await self.list_rules(active_only=False)
        matched_id = rule_id
        hit_count = 0
        if not matched_id:
            for r in existing:
                if r["rule_type"] == rule_type.upper() and r["trigger_phrase"].strip().lower() == clean_trigger:
                    matched_id = r["id"]
                    hit_count = int(r.get("hit_count", 0))
                    break
        return await self._storage().upsert_assistant_rule(
            {
                "id": matched_id or f"arule-{uuid.uuid4().hex[:10]}",
                "rule_type": rule_type.upper(),
                "trigger_phrase": clean_trigger,
                "action_payload": action_payload,
                "scope": scope.upper(),
                "hit_count": hit_count,
                "active": True,
            }
        )

    async def delete_rule(self, rule_id: str) -> bool:
        return await self._storage().delete_assistant_rule(rule_id)

    async def detect_explicit_learning(
        self,
        prompt: str,
        workspace: str = "GLOBAL",
        recent_actions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        """Detect explicit standing Turkish rules, aliases, or macro shortcut saves."""
        text = prompt.strip()
        low = text.lower()

        # 1. Macro Shortcut Save: "Bu işlemleri 'Sabah Kurulumum' kısayolu olarak kaydet"
        m_macro = re.search(
            r"['\"“”]([^'\"“”]{2,50})['\"“”]\s*(?:kısayol(?:u)?|kisayol(?:u)?|makro(?:su)?|komut(?:u)?)\s*olarak\s*kaydet",
            text,
            flags=re.IGNORECASE,
        )
        if not m_macro and ("kısayol olarak kaydet" in low or "kısayolu olarak kaydet" in low or "makro olarak kaydet" in low):
            m_macro = re.search(r"(?:olarak\s+kaydet\s*[:\-]?\s*)([a-zA-ZçğıöşüÇĞİÖŞÜ0-9 _-]{2,40})$", text, flags=re.IGNORECASE)
        if m_macro:
            macro_label = m_macro.group(1).strip()
            steps_to_save = list(recent_actions or [])
            if not steps_to_save and self._last_executed_record:
                steps_to_save = list(self._last_executed_record.get("raw_steps") or [])
            if steps_to_save:
                saved = await self.save_rule(
                    rule_type="MACRO",
                    trigger_phrase=macro_label.lower(),
                    action_payload={
                        "label": macro_label,
                        "steps": steps_to_save,
                        "description_tr": f"{len(steps_to_save)} adımlı kayıtlı kısayol",
                    },
                    scope=workspace,
                )
                return saved

        # 2. Alias / Trigger Rule: "... X dediğimde Y ..."
        m_alias = re.search(
            r"(?:bundan\s+sonra\s+|her\s+zaman\s+)?([a-zA-ZçğıöşüÇĞİÖŞÜ0-9/ ]{2,35}?)\s+dedi[ğg]imde\s+(.+)",
            text,
            flags=re.IGNORECASE,
        )
        if m_alias:
            trig = m_alias.group(1).strip().strip("'\"“”").lower()
            rhs = m_alias.group(2).strip()
            payload = _extract_preference_payload(rhs)
            if not payload:
                payload = _extract_preference_payload(text)
            if payload:
                payload["raw_instruction"] = rhs
                return await self.save_rule(
                    rule_type="ALIAS",
                    trigger_phrase=trig,
                    action_payload=payload,
                    scope=workspace,
                )

        # 3. Standing Preference / Explicit Correction
        is_standing = any(
            kw in low
            for kw in (
                "bundan sonra",
                "her zaman",
                "varsayılan",
                "varsayilan",
                "unutma",
                "aklında tut",
                "aklinda tut",
            )
        )
        is_correction = any(
            kw in low
            for kw in (
                "hayır öyle değil",
                "hayir oyle degil",
                "yanlış anladın",
                "yanlis anladin",
                "öyle yapma",
            )
        )
        if is_standing or is_correction:
            payload = _extract_preference_payload(text)
            if payload:
                trig_key = payload.get("symbol", "genel_tercih").lower()
                return await self.save_rule(
                    rule_type="CORRECTION" if is_correction else "PREFERENCE",
                    trigger_phrase=trig_key,
                    action_payload={**payload, "note_tr": text[:160]},
                    scope=workspace,
                )
        return None

    def record_execution_for_learning(self, prompt: str, raw_steps: list[dict[str, Any]], undo_id: str | None) -> None:
        self._last_executed_record = {
            "prompt": prompt,
            "raw_steps": raw_steps,
            "undo_id": undo_id,
            "ts": time.time(),
        }

    def record_undo_triggered(self, undo_id: str, summary_tr: str, prior_prompt: str | None = None) -> None:
        orig_prompt = prior_prompt
        if not orig_prompt and self._last_executed_record and self._last_executed_record.get("undo_id") == undo_id:
            orig_prompt = str(self._last_executed_record.get("prompt") or "")
        self._last_undo_context = {
            "undo_id": undo_id,
            "summary_tr": summary_tr,
            "original_prompt": (orig_prompt or summary_tr).strip(),
            "ts": time.time(),
        }

    async def maybe_learn_post_undo_correction(
        self,
        corrective_prompt: str,
        executed_steps: list[dict[str, Any]],
        workspace: str = "GLOBAL",
    ) -> dict[str, Any] | None:
        """If the user clicked Undo and issued a corrective command within 90s, link & persist the lesson."""
        ctx = self._last_undo_context
        if not ctx or not executed_steps:
            return None
        elapsed = time.time() - float(ctx.get("ts", 0.0))
        self._last_undo_context = None
        if elapsed > self.POST_UNDO_WINDOW_SEC:
            return None

        orig = str(ctx.get("original_prompt") or "").strip().lower()
        if not orig:
            return None

        # Extract the key entity/trigger from the original undone prompt (e.g. "altın", "btc", or full short phrase)
        orig_syms = extract_all_symbols(orig)
        trigger = orig
        for tok, sym in COLLOQUIAL_SYMBOL_ALIASES.items():
            if re.search(rf"\b{re.escape(tok)}\b", orig):
                trigger = tok
                break
        else:
            if orig_syms:
                trigger = orig_syms[0].lower()
            else:
                trigger = orig[:60]

        merged_params: dict[str, Any] = _extract_preference_payload(corrective_prompt)
        for st in executed_steps:
            if st.get("action") == "switch_chart_view":
                if st.get("symbol"):
                    merged_params["symbol"] = st["symbol"]
                if st.get("timeframe"):
                    merged_params["timeframe"] = st["timeframe"]
            elif st.get("action") == "update_personal_strategy":
                if st.get("params_patch"):
                    merged_params["strategy_params"] = st["params_patch"]
            elif st.get("action") == "update_account_autonomy":
                if st.get("rules_patch"):
                    merged_params["rules_patch"] = st["rules_patch"]

        if not merged_params:
            merged_params = {"steps": executed_steps}

        merged_params["learned_from_undo_id"] = ctx.get("undo_id")
        merged_params["corrective_prompt"] = corrective_prompt[:160]
        return await self.save_rule(
            rule_type="CORRECTION",
            trigger_phrase=trigger,
            action_payload=merged_params,
            scope=workspace,
        )

    async def match_rules_for_prompt(self, prompt: str, workspace: str = "GLOBAL") -> dict[str, Any]:
        """Return matching MACRO steps, ALIAS/CORRECTION overrides, and global PREFERENCE defaults."""
        rules = await self.list_rules(active_only=True)
        low = prompt.strip().lower()
        ws = workspace.upper()

        matched_macro: dict[str, Any] | None = None
        alias_overrides: dict[str, Any] = {}
        default_prefs: dict[str, Any] = {}
        matched_rule_ids: list[str] = []

        for r in rules:
            r_scope = str(r.get("scope") or "GLOBAL").upper()
            if r_scope not in ("GLOBAL", ws):
                continue
            trig = str(r.get("trigger_phrase") or "").strip().lower()
            if not trig:
                continue
            rtype = r["rule_type"]
            payload = r.get("action_payload") or {}

            if rtype == "MACRO" and trig in low and "kaydet" not in low:
                matched_macro = r
                matched_rule_ids.append(r["id"])
                break

            if rtype in ("ALIAS", "CORRECTION"):
                # Match trigger phrase (including Turkish suffixes) or canonical symbol equivalence
                prompt_syms = [s.lower() for s in extract_all_symbols(prompt)]
                trig_syms = [s.lower() for s in extract_all_symbols(trig)]
                if (
                    re.search(rf"\b{re.escape(trig)}[a-zçğıöşü']*\b", low)
                    or trig in prompt_syms
                    or any(ts in prompt_syms for ts in trig_syms)
                ):
                    alias_overrides.update(payload)
                    matched_rule_ids.append(r["id"])
            elif rtype == "PREFERENCE":
                for k, v in payload.items():
                    if k not in default_prefs:
                        default_prefs[k] = v
                if trig == "genel_tercih" or trig in low:
                    matched_rule_ids.append(r["id"])

        for rid in matched_rule_ids:
            try:
                await self._storage().increment_assistant_rule_hit(rid)
            except Exception:
                pass

        return {
            "macro": matched_macro,
            "overrides": alias_overrides,
            "preferences": default_prefs,
            "matched_rule_ids": matched_rule_ids,
        }

    async def build_smart_chips(
        self,
        workspace: str = "PRO",
        symbol: str = "XAUUSD",
        timeframe: str = "15m",
    ) -> list[dict[str, str]]:
        """Build personalized quick-action chips ordered by saved macros, habits, and screen context."""
        rules = await self.list_rules(active_only=True)
        chips: list[dict[str, str]] = []

        # 1. User's saved macros first
        for r in rules:
            if r["rule_type"] == "MACRO":
                lbl = str((r.get("action_payload") or {}).get("label") or r["trigger_phrase"]).strip()
                chips.append(
                    {
                        "label": f"⭐ {lbl}",
                        "prompt": r["trigger_phrase"],
                        "kind": "macro",
                    }
                )

        # 2. Always include 1-tap Doctor chip
        chips.append(
            {
                "label": f"🔍 {symbol} Neden İşlem Açmadı?",
                "prompt": f"{symbol} neden işlem açmadı, tüm kapıları teşhis et",
                "kind": "diagnose",
            }
        )

        # 3. Context-specific high-value compound action chips
        if str(workspace).upper() == "PERSONAL":
            chips.extend(
                [
                    {
                        "label": "⚡ Altın 5D + EMA 55 & Bollinger",
                        "prompt": "Altına geç, 5 dakikalığa al, EMA 55 ve Bollinger ekle",
                        "kind": "action",
                    },
                    {
                        "label": "📊 Seçili Paritelerimi Test Et",
                        "prompt": f"Kişisel paritelerimde {timeframe} strateji testini başlat",
                        "kind": "action",
                    },
                    {
                        "label": "🔑 Borsa API Anahtarı Nereden Girilir?",
                        "prompt": "Borsa API key ve secret anahtarımı nereden girebilirim?",
                        "kind": "spotlight",
                    },
                    {
                        "label": "🛡️ Risk %1 & Kaldıraç 3x Yap",
                        "prompt": "Kişisel riskimi %1 ve maksimum kaldıracı 3x olarak ayarla",
                        "kind": "action",
                    },
                ]
            )
        else:
            chips.extend(
                [
                    {
                        "label": "⚡ Altın 5D Grafiğine Geç",
                        "prompt": "Altına geç ve 5 dakikalık grafiği aç",
                        "kind": "action",
                    },
                    {
                        "label": "🎯 Fırsatları Yeniden Tara",
                        "prompt": "Fırsat tarayıcısını yeniden tara ve en iyi kurulumları getir",
                        "kind": "action",
                    },
                    {
                        "label": "📱 WhatsApp QR Eşleştir",
                        "prompt": "WhatsApp QR kodunu nasıl eşleştiririm?",
                        "kind": "spotlight",
                    },
                    {
                        "label": "🔑 Binance / MT5 API Bağla",
                        "prompt": "Borsa API anahtarımı bağlamak istiyorum",
                        "kind": "spotlight",
                    },
                ]
            )
        return chips[:8]


specialist_memory = SpecialistMemoryEngine()
