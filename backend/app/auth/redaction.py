"""
Server-side intellectual-property redaction for non-admin members.

The AI brain keeps running at full power for everyone; only the *description* of how it decides is removed before
serialisation: specialist / family / indicator names, parameters, weights, DNA features, slot evidence internals,
X-ray and cortex codes, self-healing internals. Containers keep their JSON type (list -> [], dict -> {}) so clients
never crash on a missing field. Any remaining string that mentions an internal family code or name is rewritten.
"""

from __future__ import annotations

import re
from typing import Any, Optional

COUNCIL_TITLE_TR = "Quantum AI · Adaptif Sinyal Motoru"
ENGINE_LABEL_TR = "Quantum AI Adaptif Motor"
SELF_HEAL_STATUS_TR = "Yapay Zekâ Adaptif Koruma Aktif"
ENTRY_MODE_TR = {
    "MARKET": "Piyasa girişi",
    "LIMIT_PULLBACK": "Limit geri çekilme girişi",
    "WICK_RETEST": "Limit geri çekilme girişi",
    "BODY_CLOSE_CONFIRM": "Gövde kapanışı onaylı giriş",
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
})
_RENAME_KEYS = {
    "council_title_tr": COUNCIL_TITLE_TR,
    "specialist_label_tr": ENGINE_LABEL_TR,
    "specialist": "QUANTUM_AI",
    "engine_label_tr": ENGINE_LABEL_TR,
    "strategy_label_tr": ENGINE_LABEL_TR,
}
_CHEAP_MARKERS = tuple(sorted(_DROP_KEYS | set(_RENAME_KEYS) | {"self_healing", "reason_tr"}))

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
        is_signal = "direction" in obj and ("sl_price" in obj or "entry_price" in obj)
        for k, v in obj.items():
            if k in _DROP_KEYS:
                out[k] = _empty_like(v)
            elif k in _RENAME_KEYS:
                out[k] = _RENAME_KEYS[k] if v not in (None, "") else v
            elif k == "self_healing":
                out[k] = _self_heal_public(v) if v else v
            elif k == "reason_tr" and is_signal:
                out[k] = _signal_reason(obj)
            elif k == "entry_fill" and isinstance(v, str):
                out[k] = v
            else:
                out[k] = redact(v, _depth + 1)
        if is_signal and isinstance(obj.get("entry_plan"), dict):
            out["entry_mode_tr"] = ENTRY_MODE_TR.get(str(obj["entry_plan"].get("mode") or "MARKET"), ENTRY_MODE_TR["MARKET"])
        return out
    if isinstance(obj, list):
        return [redact(v, _depth + 1) for v in obj]
    if isinstance(obj, str):
        return scrub_text(obj)
    return obj


def needs_redaction(raw: str) -> bool:
    """Cheap pre-check so plain tick frames skip JSON parsing."""
    if any(f'"{m}"' in raw for m in _CHEAP_MARKERS):
        return True
    return bool(_internal_name_regex().search(raw))
