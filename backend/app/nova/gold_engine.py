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


GOLD_INTRADAY_ONE_OPEN_TFS: frozenset[str] = frozenset({"10m", "15m"})
GOLD_OWN_ATR_CLAMP_TFS: frozenset[str] = frozenset({"10m", "15m"})
GOLD_10M_15M_OWN_ATR_SL_BOUNDS: tuple[float, float] = (0.80, 2.20)
GOLD_OWN_ATR_SL_BOUNDS_BY_TF: dict[str, tuple[float, float]] = {
    "10m": (1.15, 2.60),
    "15m": (0.80, 2.20),
}
GOLD_10M_15M_POST_SL_COOLDOWN_BARS: int = 2


def gold_own_atr_sl_bounds_for(nova_tf: str) -> Optional[tuple[float, float]]:
    return GOLD_OWN_ATR_SL_BOUNDS_BY_TF.get(nova_tf)


def evaluate_v6_sync(
    closed_bars: Sequence[dict[str, Any]], *, nova_tf: str, cost_parity: bool = True, **kwargs: Any
) -> dict[str, Any]:
    """Runs the frozen V6 engine on XAUUSD (V12.1: through the generic per-cell V6 runner, identical inputs for gold:
    gold-only weights and paper outcomes, no crypto timelines, V6 0.00045 -> live 0.00012 cost).
    V12.6: `1m` and `30m` run pure unrestricted Anti-Gravity V6 (`~72.7%` & `~55.6%` OOS WR restored);
    `10m` and `15m` enforce causal `one_open_per_side=True`, 2-bar post-SL cooldown, and per-TF own-ATR stop bounds."""
    from app.nova.anti_gravity_v6 import evaluate_v6_cell_sync

    asset_class = str(kwargs.pop("asset_class", None) or "COMMODITIES")
    kwargs.pop("symbol", None)
    if nova_tf in GOLD_INTRADAY_ONE_OPEN_TFS:
        kwargs.setdefault("one_open_per_side", True)
    if nova_tf in GOLD_OWN_ATR_CLAMP_TFS:
        kwargs.setdefault("post_sl_cooldown_bars", GOLD_10M_15M_POST_SL_COOLDOWN_BARS)
        bounds = gold_own_atr_sl_bounds_for(nova_tf)
        if bounds is not None:
            kwargs.setdefault("own_atr_sl_bounds", bounds)
    res = evaluate_v6_cell_sync(closed_bars, symbol=GOLD_SYMBOL, asset_class=asset_class, nova_tf=nova_tf,
                                cost_parity=cost_parity, **kwargs)
    res["active_engine_tr"] = ENGINE_LABEL_TR[ANTI_GRAVITY_V6]
    res["learning_namespace"] = GOLD_NAMESPACE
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


# ── V12.3 GoldProEngine ────────────────────────────────────────────────────────────────────────────────────────────
GOLD_PRO_ENGINE = "V12_3_GOLD_PRO"
ENGINE_LABEL_TR[GOLD_PRO_ENGINE] = "Altın · Pro Motor (makro trend + likidite seansı + hasat çıkışı)"


class GoldProEngine:
    """XAUUSD-only Unified AI Core profile (lookahead = 0, every rule reads bars <= i):

    - macro trend alignment: longs only above EMA200 with EMA50 >= EMA200 * 0.9995 (shorts mirrored);
    - macro trend alignment, except a sweep-reclaim reversal at an extreme (VWAP -/+ 2.2 sigma or the previous day's
      low / high) with a strong rejection close (CLV >= 0.72 long / <= 0.28 short), so V-bottoms / tops are taken;
    - 1m..15m entries only inside the active London + New York liquidity window (06:30 - 17:30 UTC), 30m 06:00 - 19:00;
    - climax chase guard: a breakout on a > 2.2 ATR shock bar needs a 0.25 R pullback limit or is skipped;
    - one open trade per direction plus a same-direction cooldown after a losing exit (6 / 3 / 2 bars);
    - Gold Structural ATR scale, a 1.55 ATR stop, the GOLD_PRO first-passage harvest exit (TP1 65 %, fee-covered
      lock from be_trigger_r, runner to 2.3R) and an intraday max hold so trades never rot overnight.
    The core dict below is what a registry slot stores; `unified_ai_core.build_candidates` / `decide` apply it."""

    @staticmethod
    def pool() -> tuple[tuple[str, str], ...]:
        from app.nova.unified_ai_core import GOLD_PRO_POOL

        return GOLD_PRO_POOL

    @staticmethod
    def core(books: dict[str, Any], *, min_agree: int = 1, agree_window: int = 0, p_min: float = 0.0,
             entry: str = "MARKET") -> dict[str, Any]:
        from app.nova.unified_ai_core import CORE_ID, GOLD_PRO_SL_ATR

        return {"id": CORE_ID, "books": books, "min_agree": int(min_agree), "agree_window": int(agree_window),
                "session_gate": True, "rvol_min": 0.0, "p_min": float(p_min), "exit": "", "entry": entry,
                "scale_mode": "GOLD_STRUCTURAL", "gold_displacement": 0.0, "gold_v12": True, "gold_pro": True,
                "sl_atr_mult": GOLD_PRO_SL_ATR, "climax_guard": True, "sweep_reversal": True, "engine": GOLD_PRO_ENGINE, "learning_namespace": "gold_xauusd_brain",
                "prior_strength": 16}


def is_gold_pro_slot(slot: Optional[dict[str, Any]]) -> bool:
    return bool(isinstance(slot, dict) and isinstance(slot.get("core"), dict) and slot["core"].get("gold_pro"))
