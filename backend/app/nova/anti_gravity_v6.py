"""
NOVA V12.1 — Anti-Gravity V6 (commit 1d31f59) as a per-cell engine for EVERY asset (crypto, gold, FX, indices).

A slot whose `engine` is `ANTI_GRAVITY_V6_1d31f59` runs the frozen V6 decision logic (`app/nova/gold_v6`, verbatim
1d31f59 code + the full 1d31f59 registry) on that cell, with strict per-domain isolation:

* adaptive specialist weights come only from the cell's own learning namespace (`gold_xauusd_brain`,
  `crypto_<cluster>_brain`, `forex_*`, `index_*`, …) and are re-keyed to V6's lookup format;
* paper outcomes are the cell's own symbol only; the BTC-leader / sector timelines reach crypto cells only;
* V6's round-trip cost is scaled to the live cost of that asset (`cost_mult = live / V6`), so V6 is measured and
  run under exactly the same spread / fee physics as every other contender.

Output keys stay on the live engine id / version (the platform ledger and paper learning key on them); the cell
reports `active_engine = ANTI_GRAVITY_V6_1d31f59` and its learning namespace.
"""

from __future__ import annotations

import inspect
from typing import Any, Optional, Sequence

from app.nova.domain_isolation import learning_namespace

ANTI_GRAVITY_V6 = "ANTI_GRAVITY_V6_1d31f59"
ENGINE_LABEL_TR = "Anti-Gravity V6 (1d31f59) parça motoru"
_CRYPTO_ONLY_KWARGS = ("btc_leader_timeline", "crypto_sector_timeline")


def is_v6_slot(slot: Optional[dict[str, Any]]) -> bool:
    return bool(slot) and str(slot.get("engine") or "") == ANTI_GRAVITY_V6


def _v6() -> Any:
    from app.nova.gold_v6 import engine as v6

    return v6


def v6_group(symbol: str, asset_class: str) -> str:
    return str(_v6().resolve_asset_group(symbol, asset_class))


def v6_slot(symbol: str, asset_class: str, nova_tf: str) -> dict[str, Any]:
    """The exact Anti-Gravity V6 slot of a cell (V6 pair slot, else its V6 group slot), from the frozen registry."""
    return dict(_v6().get_slot_config(symbol, v6_group(symbol, asset_class), nova_tf) or {})


def v6_cost_mult(symbol: str, asset_class: str) -> float:
    """Scales V6's round-trip cost of the asset to the live cost model (gold 0.00045 -> 0.00012, crypto 0.00100 ->
    0.00080 for majors, …)."""
    from app.nova.gold_v6.simulator import cost_rate_for_asset as v6_cost
    from app.nova.simulator import cost_rate_for_asset as live_cost

    base = float(v6_cost(symbol, asset_class) or 0.0)
    return float(live_cost(symbol, asset_class)) / base if base > 0 else 1.0


def namespace_weights_pack_v6(pack: Optional[dict[str, Any]], symbol: str, namespace: str) -> Optional[dict[str, Any]]:
    """The live namespaced adaptive weights, restricted to `namespace` and re-keyed to V6's format."""
    if not pack:
        return None
    pref = namespace + "|"
    sym_pref = str(symbol).upper() + "|"
    return {
        **{k: v for k, v in pack.items() if k not in ("by_pair_tf_spec", "by_tf_spec", "by_spec")},
        "by_pair_tf_spec": {k: v for k, v in (pack.get("by_pair_tf_spec") or {}).items() if k.upper().startswith(sym_pref)},
        "by_tf_spec": {k[len(pref):]: v for k, v in (pack.get("by_tf_spec") or {}).items() if k.startswith(pref)},
        "by_spec": {k[len(pref):]: v for k, v in (pack.get("by_spec") or {}).items() if k.startswith(pref)},
    }


def evaluate_v6_cell_sync(
    closed_bars: Sequence[dict[str, Any]],
    *,
    symbol: str,
    asset_class: str,
    nova_tf: str,
    cost_parity: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Runs the frozen V6 engine on one (symbol, timeframe) cell. Only arguments V6 knows are forwarded."""
    from app.nova import NOVA_ENGINE_ID, NOVA_ENGINE_VERSION

    v6 = _v6()
    ns = learning_namespace(symbol)
    sym_u = str(symbol).upper()
    is_crypto = v6_group(symbol, asset_class) == "CRYPTO"
    if sym_u == "XAUUSD":
        from app.nova.gold_engine import (
            GOLD_10M_15M_POST_SL_COOLDOWN_BARS,
            GOLD_INTRADAY_ONE_OPEN_TFS,
            GOLD_OWN_ATR_CLAMP_TFS,
            gold_own_atr_sl_bounds_for,
        )

        if nova_tf in GOLD_INTRADAY_ONE_OPEN_TFS:
            kwargs = {**kwargs, "one_open_per_side": bool(kwargs.get("one_open_per_side", True))}
        if nova_tf in GOLD_OWN_ATR_CLAMP_TFS:
            bnds = gold_own_atr_sl_bounds_for(nova_tf)
            kwargs = {
                **kwargs,
                "post_sl_cooldown_bars": int(kwargs.get("post_sl_cooldown_bars", GOLD_10M_15M_POST_SL_COOLDOWN_BARS)),
                **({"own_atr_sl_bounds": kwargs.get("own_atr_sl_bounds", bnds)} if bnds is not None else {}),
            }
    else:
        from app.nova.fx_index_fast_gate import (
            FX_INDEX_POST_SL_COOLDOWN,
            classify_tradfi_fast_domain,
            is_fx_index_silver_fast_protected_cell,
        )

        if is_fx_index_silver_fast_protected_cell(symbol, asset_class, nova_tf):
            kwargs = {
                **kwargs,
                "one_open_per_side": True,
                "post_sl_cooldown_bars": max(
                    int(kwargs.get("post_sl_cooldown_bars", 0) or 0),
                    int(FX_INDEX_POST_SL_COOLDOWN.get(nova_tf, 0)),
                ),
                "tradfi_fast_domain": classify_tradfi_fast_domain(symbol, asset_class),
            }
    p_shield = kwargs.get("precision_shield")
    shield_enforced = bool(
        isinstance(p_shield, dict)
        and bool(p_shield.get("active", True))
        and f"{sym_u}|{nova_tf}" not in ("XAUUSD|5m", "XAUUSD|10m")
    )
    if shield_enforced:
        kwargs = {
            **kwargs,
            "consensus_only": True,
            "aplus_only": True,
            "one_open_per_side": True,
        }
    accepted = set(inspect.signature(v6.evaluate_nova_series_sync).parameters)
    fwd = {k: v for k, v in kwargs.items() if k in accepted and k not in ("symbol", "nova_tf", "closed_bars", "asset_class")}
    fwd["adaptive_weights_pack"] = namespace_weights_pack_v6(kwargs.get("adaptive_weights_pack"), symbol, ns)
    # the cell's own paper outcomes, re-stamped with the version V6 filters on (it only learns from "its own" trades)
    own = [p for p in (kwargs.get("paper_outcomes") or []) if str(p.get("symbol") or sym_u).upper() == sym_u]
    fwd["paper_outcomes"] = [{**p, "engine_version": v6.NOVA_ENGINE_VERSION} for p in own] or None
    if not is_crypto:
        for k in _CRYPTO_ONLY_KWARGS:
            if k in accepted:
                fwd[k] = None  # gold / FX / indices never read the crypto leader or sector timelines
    if cost_parity:
        fwd["cost_mult"] = float(fwd.get("cost_mult", 1.0) or 1.0) * v6_cost_mult(symbol, asset_class)
    res = v6.evaluate_nova_series_sync(closed_bars, symbol=symbol, asset_class=asset_class, nova_tf=nova_tf, **fwd)
    res["engine_id"], res["engine_version"] = NOVA_ENGINE_ID, NOVA_ENGINE_VERSION
    traces = [s.get("decision_trace") for s in res.get("signals") or []] + [(res.get("xray") or {}).get("last_decision_trace")]
    for tr in traces:
        if isinstance(tr, dict):
            tr["engine_version"] = NOVA_ENGINE_VERSION
            tr["active_engine"] = ANTI_GRAVITY_V6
    for s in res.get("signals") or []:
        if "engine_version" in s:
            s["engine_version"] = NOVA_ENGINE_VERSION
        if "engine_id" in s:
            s["engine_id"] = NOVA_ENGINE_ID
        s.setdefault("bars_held", 0)
        s.setdefault("mfe_before_sl_r", 0.0)
    if shield_enforced:
        p_min_v6 = float((p_shield or {}).get("p_min") or 0.64)
        min_conf_v6 = max(2, int((p_shield or {}).get("min_confluence") or 2))
        filtered_v6 = [
            s
            for s in (res.get("signals") or [])
            if str(s.get("quality_grade") or "A") == "A+"
            and (
                bool(s.get("is_consensus"))
                or len(s.get("confirmed_specialists") or ()) >= min_conf_v6
            )
            and (s.get("p_edge") is None or float(s.get("p_edge") or 0.0) >= p_min_v6)
        ]
        res["signals"] = filtered_v6
        res["precision_shield"] = p_shield
    res["active_engine"] = ANTI_GRAVITY_V6
    res["active_engine_tr"] = ENGINE_LABEL_TR
    res["learning_namespace"] = ns
    return res
