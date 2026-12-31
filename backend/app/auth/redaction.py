"""
Server-side intellectual-property redaction for non-admin members.

The AI brain keeps running at full power for everyone; only the *description* of how it decides is removed before
serialisation: specialist / family / indicator names, parameters, weights, DNA features, slot evidence internals,
X-ray and cortex codes, self-healing internals. Containers keep their JSON type (list -> [], dict -> {}) so clients
never crash on a missing field. Any remaining string that mentions an internal family code or name is rewritten.
"""

from __future__ import annotations

import re
import zlib
from typing import Any, Optional

COUNCIL_TITLE_TR = "Quantum AI · Adaptif Sinyal Motoru"
ENGINE_LABEL_TR = "Quantum AI Adaptif Motor"
SELF_HEAL_STATUS_TR = "Yapay Zekâ Adaptif Koruma Aktif"
PRECISION_SHIELD_STATUS_TR = "Yapay Zekâ Keskin Nişancı Koruması (Yüksek Seçicilik Aktif)"
ENTRY_MODE_TR = {
    "MARKET": "Piyasa girişi",
    "LIMIT_PULLBACK": "Limit geri çekilme girişi",
    "LIMIT_PULLBACK_STRICT": "Kesin limit geri çekilme girişi",
    "WICK_RETEST": "Limit geri çekilme girişi",
    "BODY_CLOSE_CONFIRM": "Gövde kapanışı onaylı giriş",
    "BODY_CLOSE_STRICT": "Kesin gövde kapanışı onaylı giriş",
}

# keys whose whole value is internal
_DROP_KEYS = frozenset({
    "specialists", "specialists_meta", "confirmed_specialists", "confirmed_family_codes", "family", "families",
    "family_code", "family_codes", "family_label_tr", "fam", "params", "param_grid", "default_params", "weights",
    "weight", "adaptive_weight", "dna_features", "dna_cell", "dna", "decision_features", "decision_trace",
    "contributions", "xray", "ai_cortex", "sim_ctx", "long_book", "short_book", "starters", "reserves", "bench",
    "micro_profile", "slot_evidence", "evidence", "self_heal_plan", "entry_plan", "regime_metrics", "counters",
    "last_postmortem", "last_fix", "last_validation", "brain_key", "brain_label_tr", "exit_profile", "pathology",
    "feature_importance", "features", "feature_names", "engine_votes", "votes", "voters", "council", "council_members",
    "team", "winning_team", "indicator", "indicators", "indicator_values", "strategy_params", "recipe",
    "specialist_weights", "engine_weights", "sub_engine", "sub_engines", "entry_modes", "context_id", "meta_gate", "meta_p",
    "min_confluence", "entry_policy",
    "scale_mode", "entry_frac",
    # V12 dedicated-engine calibration (gold displacement / crypto taker, wick and BTC-leader confirmations)
    "gold_displacement", "gold_v12", "crypto_v12", "taker_min", "wick_body_min", "btc_align", "learning_namespace",
    "active_engine", "active_engine_tr",
})
# V11.2: raw entry feature vectors and named regime statistics: even the key spells out an indicator, so the key is
# removed (clients treat a missing field as "not measured")
_REMOVE_KEYS = frozenset({
    "entry_snapshot_json", "entry_snapshot", "feature_vector", "hurst_proxy", "kaufman_er", "avg_kaufman_er",
    "avg_hurst", "avg_hurst_proxy", "adx", "chop", "rsi4", "vwap_dev", "vwap_zscore", "squeeze_zscore",
    # (the member's own oscillators are passed through before recursion, so these never touch their chart panes)
    "rsi", "macd", "live_features", "delta_zscore", "taker_cvd_zscore", "cvd_zscore",
})
# enum codes that spell an indicator ("RSI_EXHAUSTION", gate key "ADX") become a neutral code
_CODE_KEYS = frozenset({"veto_type", "veto_code", "gate_code", "filter_code"})
_CODE_INDICATOR_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:EMA|SMA|WMA|HMA|RSI|STOCH(?:RSI)?|MACD|ADX|DMI|ATR|CCI|MFI|OBV|PSAR|VWAP|AVWAP|BB|BOLLINGER|"
    r"KELTNER|DONCHIAN|ICHIMOKU|SUPERTREND|HALFTREND|VORTEX|FIB(?:ONACCI)?|HURST|KAUFMAN|KALMAN|ZSCORE|CHOP|CHANDELIER)(?![A-Za-z])",
    re.IGNORECASE,
)
# filter / veto explanations carry the rule itself ("HTF uyumu -0.77 < +0.20 veya EMA100 eğimi ters"): only the label
# before ":" / "(" is public ("Üst Zaman Dilimi Uyumsuz")
_RULE_TEXT_KEYS = frozenset({"htf_bias", "block_reason", "block_reason_tr", "veto_reason", "veto_reason_tr", "veto_tr"})
_RENAME_KEYS = {
    "council_title_tr": COUNCIL_TITLE_TR,
    "specialist_label_tr": ENGINE_LABEL_TR,
    "specialist": "QUANTUM_AI",
    "engine_label_tr": ENGINE_LABEL_TR,
    "strategy_label_tr": ENGINE_LABEL_TR,
}
# V11.2: free-text fields of legacy setups name their indicators ("EMA50 vs EMA200, ADX 28.9", "EMA 50/200 + Fib 0.618")
_TEXT_KEYS = frozenset({"reasoning", "reasoning_tr", "rationale", "rationale_tr", "pattern_name", "setup_name", "pattern_tr"})
_CHEAP_MARKERS = tuple(sorted(
    _DROP_KEYS
    | _REMOVE_KEYS
    | set(_RENAME_KEYS)
    | _TEXT_KEYS
    | _RULE_TEXT_KEYS
    | {"self_healing", "precision_shield", "reason_tr", "status_tr"}
))
_INDICATOR_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:EMA|SMA|WMA|HMA|DEMA|TEMA|VWAP|AVWAP|RSI|StochRSI|Stoch(?:astic)?|MACD|ADX|DMI|ATR|CCI|MFI|OBV|"
    r"PSAR|BB|Bollinger|Keltner|Donchian|Ichimoku|Kijun|Tenkan|Senkou|Supertrend|HalfTrend|Vortex|Fib(?:onacci)?|Hurst|Kaufman|Kalman|Z-?score|"
    r"Chandelier|Heikin[- ]?Ashi|Williams\s*%R)(?![A-Za-z_])[\s\d.,/:+\-–%=]*",
    re.IGNORECASE,
)
# third-party news text is shown verbatim (titles, links, sources); every other free-text string loses indicator names
_VERBATIM_KEYS = frozenset({"title", "title_tr", "url", "link", "source", "source_name", "author", "symbol", "display_name"})
_WORD_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]{3,}")
_PAREN_RE = re.compile(r"\s*[(\[][^)\]]*[)\]]")

_name_re: Optional[re.Pattern[str]] = None


def _internal_name_regex() -> re.Pattern[str]:
    global _name_re
    if _name_re is None:
        names: set[str] = set()
        try:
            from app.nova.premier_engines import PREMIER_PROJECTS

            for code, spec in PREMIER_PROJECTS.items():
                names.add(code)
                if isinstance(spec, tuple) and spec and isinstance(spec[0], str):
                    names.add(spec[0])
        except Exception:
            pass
        try:
            from app.quant.engine_lab import FAMILIES

            for code, spec in FAMILIES.items():
                names.add(code)
                if isinstance(spec, tuple) and spec and isinstance(spec[0], str):
                    names.add(spec[0])
        except Exception:
            pass
        try:
            from app.nova.self_healing import SUB_ENGINES

            names.update(SUB_ENGINES)
        except Exception:
            pass
        names.update(
            {
                "ANTI_GRAVITY_V6",
                "ANTI_GRAVITY_V6_1d31f59",
                "GoldProEngine",
                "GoldCellTrainer",
                "V12_3_GOLD_PRO",
                "V13_GOLD_CELL_CORE",
                "UNIFIED_AI_CORE",
                "UNIFIED_AI_CORE_V11",
                "UNIFIED_AI_CORE_OVERRIDE",
                "ReactiveBrainTrainer",
                "PerCellTrainer",
                "NOVA_V11_2_DAILY_CORE_OVERRIDE",
                "NOVA_V13_PER_CELL_BRAIN",
            }
        )
        toks = sorted((n for n in names if len(n) >= 5 and not n.isdigit()), key=len, reverse=True)
        body = "|".join(re.escape(t) for t in toks)
        _name_re = re.compile(rf"(?<![A-Za-z0-9_])(?:{body})(?![A-Za-z0-9_])") if toks else re.compile(r"(?!x)x")
    return _name_re


def scrub_text(s: str) -> str:
    if not s:
        return s
    return _internal_name_regex().sub("Quantum AI", s)


def _self_heal_public(v: Any) -> dict[str, Any]:
    regime_tr = "Ölçülüyor"
    mode_tr = ENTRY_MODE_TR["MARKET"]
    if isinstance(v, dict):
        regime_tr = str(v.get("regime_tr") or regime_tr)
        modes = v.get("entry_modes")
        if isinstance(modes, dict) and modes:
            vals = [str(m) for m in modes.values()]
            top = max(set(vals), key=vals.count)
            mode_tr = ENTRY_MODE_TR.get(top, mode_tr)
    return {"active": True, "status_tr": SELF_HEAL_STATUS_TR, "regime_tr": regime_tr, "entry_mode_tr": mode_tr}


def _precision_shield_public(v: Any) -> Optional[dict[str, Any]]:
    if not v:
        return None
    if isinstance(v, dict) and not bool(v.get("active", True)):
        return {"active": False, "status_tr": ""}
    return {"active": True, "status_tr": PRECISION_SHIELD_STATUS_TR}


def _signal_reason(d: dict[str, Any]) -> str:
    dir_tr = {"BUY": "AL", "SELL": "SAT"}.get(str(d.get("direction") or ""), "BEKLE")
    parts = ["✦ Quantum AI", dir_tr]
    if d.get("timeframe_label_tr"):
        parts.insert(1, str(d["timeframe_label_tr"]))
    if d.get("quality_grade"):
        parts.append(f"Güven {d['quality_grade']}")
    try:
        parts.append(f"Hedef +{float(d['tp1_r']):.2f}R / +{float(d['tp2_r']):.2f}R")
    except Exception:
        pass
    return " · ".join(parts)


def scrub_indicators(s: str) -> str:
    """Drops indicator names (and the numbers that follow them) from a free-text label."""
    if not s:
        return s
    out = _PAREN_RE.sub(lambda m: "" if _INDICATOR_RE.search(m.group(0)) else m.group(0), s)
    out = _INDICATOR_RE.sub(" ", out)
    out = re.sub(r"\s*[+,/&·-]\s*(?=[+,/&·)]|$)", "", out)
    out = re.sub(r"\s{2,}", " ", out).strip(" ,;+/&·-")
    return scrub_text(out)


_NOVA_STATUS_ACC_RE = re.compile(r"(İsabet %|Kalibrasyon Sonrası|OOS Ölçülüyor|Geçmiş tekrar)")


def public_status(s: str) -> str:
    """Public NOVA status line: the council / specialist list (internal formation and indicator names) is replaced by the
    neutral council title; the verified accuracy part (win rate, PF, OOS scope, sample size) is kept verbatim."""
    if not s:
        return s
    if s.lstrip().startswith("✦ NOVA"):
        m = _NOVA_STATUS_ACC_RE.search(s)
        tail = s[m.start():] if m else ""
        return f"✦ NOVA · {COUNCIL_TITLE_TR}" + (f" · {tail}" if tail else "")
    return scrub_text(scrub_indicators(s) if _INDICATOR_RE.search(s) else s)


def rule_label(s: str) -> str:
    """Public label of a filter / veto explanation: the text before its rule details, without indicator names."""
    if not s:
        return s
    head = re.split(r"[:(\[]", _PAREN_RE.sub("", s), maxsplit=1)[0]
    return scrub_indicators(head) or "Quantum AI filtresi"


def _neutral_code(code: str) -> str:
    if not code or not _CODE_INDICATOR_RE.search(code):
        return code
    return "QAI_FILTER_" + format(zlib.crc32(code.encode()) & 0xFFFF, "04X")


def _signal_reasoning(d: dict[str, Any]) -> str:
    parts = ["Quantum AI çoklu zaman dilimi yapı ve momentum onayı"]
    try:
        rr = float(d.get("rr_ratio"))
        if rr > 0:
            parts.append(f"Risk/Ödül 1:{rr:.1f}")
    except Exception:
        pass
    return " · ".join(parts)


def _empty_like(v: Any) -> Any:
    if isinstance(v, list):
        return []
    if isinstance(v, dict):
        return {}
    if isinstance(v, str):
        return ""
    return None


def redact(obj: Any, _depth: int = 0) -> Any:
    if _depth > 40:
        return None
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        is_signal = "direction" in obj and any(k in obj for k in ("sl_price", "entry_price", "stop_loss", "entry_low"))
        is_gate = "passed" in obj and isinstance(obj.get("key"), str)
        is_personal_cfg = "enabled_pairs" in obj or "indicators_config" in obj
        for k, v in obj.items():
            if k in _REMOVE_KEYS:
                continue
            if k == "indicators" and isinstance(v, dict) and "ema20" in v:
                out[k] = v  # public chart plotting series (EMA ribbon / VWAP line the member sees on the chart)
            elif k in ("custom_lines", "oscillators", "indicators_config", "buy_sell_settings") or (
                k == "strategy_params" and is_personal_cfg
            ):
                out[k] = v  # the member's own chart tools & personal workspace strategy_params
            elif k in _DROP_KEYS:
                out[k] = _empty_like(v)
            elif k in _RENAME_KEYS:
                out[k] = _RENAME_KEYS[k] if v not in (None, "") else v
            elif k == "self_healing":
                out[k] = _self_heal_public(v) if v else v
            elif k == "precision_shield":
                out[k] = _precision_shield_public(v) if v else v
            elif k == "reason_tr" and is_signal:
                out[k] = _signal_reason(obj)
            elif k in ("reasoning", "reasoning_tr", "rationale", "rationale_tr") and is_signal and isinstance(v, str) and v:
                out[k] = _signal_reasoning(obj)
            elif isinstance(v, str) and (k in _CODE_KEYS or (is_gate and k == "key")):
                out[k] = _neutral_code(v)
            elif is_gate and k in ("label_tr", "detail_tr", "label") and isinstance(v, str):
                lab = scrub_indicators(v) if _INDICATOR_RE.search(v) else scrub_text(v)
                if not _WORD_RE.search(lab or ""):
                    lab = ""  # only an operator / threshold was left ("ADX > 20" -> "> 20")
                out[k] = lab or ("Quantum AI filtresi" if k != "detail_tr" else "")
            elif k == "status_tr" and isinstance(v, str):
                out[k] = public_status(v)
            elif k in _RULE_TEXT_KEYS and isinstance(v, str):
                out[k] = rule_label(v)
            elif k in _TEXT_KEYS and isinstance(v, str):
                out[k] = scrub_indicators(v) or ("Quantum AI Kurulumu" if v else v)
            elif k == "entry_fill" and isinstance(v, str):
                out[k] = v
            elif k in _VERBATIM_KEYS and isinstance(v, str):
                out[k] = scrub_text(v)
            else:
                out[k] = redact(v, _depth + 1)
        if is_signal and isinstance(obj.get("entry_plan"), dict):
            out["entry_mode_tr"] = ENTRY_MODE_TR.get(str(obj["entry_plan"].get("mode") or "MARKET"), ENTRY_MODE_TR["MARKET"])
        return out
    if isinstance(obj, list):
        return [redact(v, _depth + 1) for v in obj]
    if isinstance(obj, str):
        if " " in obj and _INDICATOR_RE.search(obj):
            return scrub_indicators(obj)
        if re.search(r"(?:halftrend|vortex)", obj, re.IGNORECASE):
            return scrub_indicators(obj) or "Quantum AI"
        return scrub_text(obj)
    return obj


def needs_redaction(raw: str) -> bool:
    """Cheap pre-check so plain tick frames skip JSON parsing."""
    if any(f'"{m}"' in raw for m in _CHEAP_MARKERS):
        return True
    return bool(_internal_name_regex().search(raw) or _INDICATOR_RE.search(raw))


def sanitize_daily_brain_report_for_public(payload: dict[str, Any]) -> dict[str, Any]:
    """Guarantees zero proprietary indicator names, internal engine class names, raw weights, or formula numbers in the public Daily Brain Report."""
    cleaned = redact(payload)
    if not isinstance(cleaned, dict):
        return {}
    return cleaned
