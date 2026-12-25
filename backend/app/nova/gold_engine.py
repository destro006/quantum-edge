"""
NOVA V12 — GoldDedicatedEngine (XAUUSD only).

Gold never shares a rule, an adaptive weight, an rvol gate or an exit multiplier with crypto:

* `ANTI_GRAVITY_V6` slots run the frozen Anti-Gravity V6 engine (`app/nova/gold_v6`, verbatim code of commit
  1d31f59 with its own V6 XAUUSD registry), fed only with `gold_xauusd_brain` learning data and the realistic
  gold spread (`cost_mult` scales V6's 0.00045 round trip to the live 0.00012).
* every other XAUUSD slot (V12 per-TF gold strategies on the Unified AI Core) gets the gold physics below:
  gold structural ATR scale, no tick-volume gates (zero-volume feed -> range / displacement proxy), and the crypto
  trend / exit chokes (`v9_macro_gate`, `v9_magnet_exit`, early break-even scratch) are banned.
"""

from __future__ import annotations

import inspect
from typing import Any, Optional, Sequence

from app.nova.domain_isolation import GOLD_NAMESPACE, GOLD_SYMBOL

ANTI_GRAVITY_V6 = "ANTI_GRAVITY_V6_1d31f59"
V6_COST_RATE = 0.00045  # round trip the V6 simulator charges on XAUUSD
GOLD_STRUCTURAL_ATR_SCALE: dict[str, float] = {
    "1m": 2.20, "5m": 1.75, "10m": 1.50, "15m": 1.30, "30m": 1.15, "1h": 1.05, "4h": 1.00,
}
GOLD_BANNED_FLAGS = ("v9_macro_gate", "v9_magnet_exit", "dna_early_be", "early_be", "be_scratch")
# London 07:00-10:30 UTC and New York 12:30-16:30 UTC: the only windows a 1m gold scalp may open in
GOLD_1M_WINDOWS_UTC: tuple[tuple[int, int], ...] = ((7 * 60, 10 * 60 + 30), (12 * 60 + 30, 16 * 60 + 30))

ENGINE_LABEL_TR = {
    ANTI_GRAVITY_V6: "Altın · Anti-Gravity V6 (doğrulanmış geri dönüş)",
    "V12_GOLD": "Altın · V12 Zaman Dilimine Özel Strateji",
}


def is_gold(symbol: str) -> bool:
    return str(symbol or "").upper() == GOLD_SYMBOL


def is_v6_slot(slot: Optional[dict[str, Any]]) -> bool:
    return bool(slot) and str(slot.get("engine") or "") == ANTI_GRAVITY_V6


def gold_cost_rate() -> float:
    from app.nova.simulator import cost_rate_for_asset

    return float(cost_rate_for_asset(GOLD_SYMBOL, "COMMODITIES"))


def gold_only_weights_pack_v6(pack: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The V12 namespaced adaptive weights, restricted to `gold_xauusd_brain` and re-keyed to V6's lookup format."""
    if not pack:
        return None
    pref = GOLD_NAMESPACE + "|"
    return {
        **{k: v for k, v in pack.items() if k not in ("by_pair_tf_spec", "by_tf_spec", "by_spec")},
        "by_pair_tf_spec": {k: v for k, v in (pack.get("by_pair_tf_spec") or {}).items() if k.startswith(GOLD_SYMBOL + "|")},
        "by_tf_spec": {k[len(pref):]: v for k, v in (pack.get("by_tf_spec") or {}).items() if k.startswith(pref)},
        "by_spec": {k[len(pref):]: v for k, v in (pack.get("by_spec") or {}).items() if k.startswith(pref)},
    }


def _v6_engine() -> Any:
    from app.nova.gold_v6 import engine as v6

    return v6


def v6_slot_for(nova_tf: str) -> dict[str, Any]:
    """The exact Anti-Gravity V6 XAUUSD slot of `nova_tf` (from the frozen V6 registry)."""
    v6 = _v6_engine()
    return v6.get_slot_config(GOLD_SYMBOL, "GOLD_METALS", nova_tf)


def evaluate_v6_sync(
    closed_bars: Sequence[dict[str, Any]], *, nova_tf: str, cost_parity: bool = True, **kwargs: Any
) -> dict[str, Any]:
    """Runs the frozen V6 engine on XAUUSD. Only arguments V6 knows are forwarded; learning data is gold-only."""
    v6 = _v6_engine()
    accepted = set(inspect.signature(v6.evaluate_nova_series_sync).parameters)
    fwd = {k: v for k, v in kwargs.items() if k in accepted and k not in ("symbol", "nova_tf", "closed_bars")}
    fwd["adaptive_weights_pack"] = gold_only_weights_pack_v6(kwargs.get("adaptive_weights_pack"))
    # gold-only paper outcomes, re-stamped with the version V6 filters on (it only learns from "its own" trades)
    gold_po = [p for p in (kwargs.get("paper_outcomes") or []) if is_gold(str(p.get("symbol") or GOLD_SYMBOL))]
    fwd["paper_outcomes"] = [{**p, "engine_version": v6.NOVA_ENGINE_VERSION} for p in gold_po] or None
    fwd["btc_leader_timeline"] = None  # gold never reads the crypto leader
    fwd["crypto_sector_timeline"] = None
    base_mult = float(fwd.get("cost_mult", 1.0) or 1.0)
    if cost_parity:
        fwd["cost_mult"] = base_mult * gold_cost_rate() / V6_COST_RATE
    fwd.setdefault("asset_class", "COMMODITIES")
    res = v6.evaluate_nova_series_sync(closed_bars, symbol=GOLD_SYMBOL, nova_tf=nova_tf, **fwd)
    # the platform ledger / paper-learning keys stay on the live engine id + version (V6 is the decision logic only)
    from app.nova import NOVA_ENGINE_ID, NOVA_ENGINE_VERSION

    res["engine_id"], res["engine_version"] = NOVA_ENGINE_ID, NOVA_ENGINE_VERSION
    for tr in [s.get("decision_trace") for s in res.get("signals") or []] + [(res.get("xray") or {}).get("last_decision_trace")]:
        if isinstance(tr, dict):
            tr["engine_version"] = NOVA_ENGINE_VERSION
            tr["active_engine"] = ANTI_GRAVITY_V6
    for s in res.get("signals") or []:
        if "engine_version" in s:
            s["engine_version"] = NOVA_ENGINE_VERSION
        if "engine_id" in s:
            s["engine_id"] = NOVA_ENGINE_ID
    res["active_engine"] = ANTI_GRAVITY_V6
    res["active_engine_tr"] = ENGINE_LABEL_TR[ANTI_GRAVITY_V6]
    res["learning_namespace"] = GOLD_NAMESPACE
    for s in res.get("signals") or []:
        s.setdefault("bars_held", 0)
        s.setdefault("mfe_before_sl_r", 0.0)
    return res


def gold_physics_slot(slot: dict[str, Any]) -> dict[str, Any]:
    """V12 gold slot: drop crypto trend / exit chokes; core slots use the gold structural ATR scale."""
    out = {k: v for k, v in slot.items() if k not in GOLD_BANNED_FLAGS}
    omni = dict(out.get("omni_overrides") or {})
    for f in GOLD_BANNED_FLAGS:
        omni[f] = False
    out["omni_overrides"] = omni
    return out


def in_gold_1m_window(bar_ts: int) -> bool:
    m = (int(bar_ts) // 60) % 1440
    return any(a <= m < b for a, b in GOLD_1M_WINDOWS_UTC)
