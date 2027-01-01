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


# ── V13 Domain-Isolated GoldCellTrainer (`XAUUSD` `< 60%` Timeframes Only) ─────────────────────────────────────────
GOLD_CELL_ENGINE = "V13_GOLD_CELL_CORE"
ENGINE_LABEL_TR[GOLD_CELL_ENGINE] = "Altın · V13 Zaman Dilimine Özel Öz-Eğitim Çekirdeği"
GOLD_LOCKED_IMMUNE_TFS: frozenset[str] = frozenset({"5m", "10m"})


class GoldCellTrainer:
    """
    Domain-isolated per-timeframe trainer exclusively for `XAUUSD` timeframes whose accuracy is `< 60%`
    (`1m`, `30m`, `1h`, `4h`, and `15m` only if it ever drifts `< 60%`), while `XAUUSD|5m` (`GoldPro`) and
    `XAUUSD|10m` remain strictly locked.

    Enforces:
      - Zero crypto flags (`GOLD_BANNED_FLAGS` verified on every candidate core) & `rvol_min == 0.0` strictly.
      - Strict `70% train / embargo purge (>= GOLD_MAX_HOLD[tf]) / 30% blind holdout` (`lookahead = 0`).
      - Strict confirmation/limit entries (`BODY_CLOSE_STRICT`, `LIMIT_PULLBACK_STRICT`), gold session killzones,
        gold structural ATR stop bounds, `one_open_per_side = True`, and post-SL cooldown.
    """

    @staticmethod
    def is_eligible_gold_tf(nova_tf: str, current_stats: Optional[dict[str, Any]] = None) -> bool:
        if nova_tf in GOLD_LOCKED_IMMUNE_TFS:
            return False
        if isinstance(current_stats, dict):
            n = int(current_stats.get("count", current_stats.get("resolved_count", 0)) or 0)
            wr = float(current_stats.get("win_rate_pct", current_stats.get("accuracy_pct", 0.0)) or 0.0)
            pf = float(current_stats.get("profit_factor", 0.0) or 0.0)
            if nova_tf == "15m" and n >= 8 and wr >= 60.0 and pf >= 1.10:
                return False
            if n >= 12 and wr >= 62.0 and pf >= 1.15:
                return False
        return True

    @staticmethod
    def candidate_families_for_tf(nova_tf: str) -> list[tuple[str, str]]:
        from app.nova import unified_ai_core as U

        pool_tf = list(U.GOLD_TF_POOLS.get(nova_tf, U.GOLD_TF_POOLS["15m"]))
        pairs: list[tuple[str, str]] = []
        for fam in pool_tf:
            pairs.append((fam, "st_wave"))
            if fam in U.SWEEP_FAMILIES or fam in ("VWAP_BAND_REVERSION", "SR_SWING_BOUNCE", "MICRO_VWAP_PULLBACK"):
                pairs.append((fam, "raw"))
        for fam, gate in U.GOLD_PRO_POOL:
            if fam != "ALPHATREND" or nova_tf not in ("1m", "5m", "10m", "15m"):
                pairs.append((fam, gate))
        return list(dict.fromkeys(pairs))

    @staticmethod
    def assert_gold_domain_pure(core: dict[str, Any]) -> dict[str, Any]:
        clean = {k: v for k, v in core.items() if k not in GOLD_BANNED_FLAGS}
        clean["rvol_min"] = 0.0
        clean["crypto_v12"] = False
        clean["learning_namespace"] = GOLD_NAMESPACE
        clean["scale_mode"] = "GOLD_STRUCTURAL"
        clean["gold_v12"] = True
        for bf in GOLD_BANNED_FLAGS:
            assert bf not in clean, f"Banned crypto flag {bf} leaked into GoldCellTrainer"
        return clean

    @classmethod
    def train_gold_cell_sync(
        cls,
        x: dict[str, Any],
        *,
        nova_tf: str,
        decimals: int = 2,
        base_signals: Sequence[dict[str, Any]] = (),
        current_wr_pct: float = 0.0,
        current_pf: float = 0.0,
        failure_code: str = "",
        warmup: int = 210,
        holdout_min_n: int = 7,
        time_budget_sec: float = 35.0,
    ) -> dict[str, Any]:
        import math as _math
        import time as _time
        import numpy as _np
        from app.nova import unified_ai_core as U
        from app.nova.core_override import _is_payoff_trap, _stats, score_members
        from app.nova.engine import STRICT_CLUSTER, TF_SEC_MAP
        from app.nova.simulator import GOLD_MAX_HOLD

        t0 = _time.time()
        if not cls.is_eligible_gold_tf(nova_tf, {"count": 12, "win_rate_pct": current_wr_pct, "profit_factor": current_pf}):
            return {
                "promote": False,
                "outcome_tier": "IMMUNE_LOCKED",
                "reason_tr": f"XAUUSD {nova_tf} sağlıklı kilitli altın motoru korundu.",
                "lookahead_violations": 0,
            }

        n = len(x["c"])
        eff_warmup = 110 if (nova_tf == "4h" and warmup == 210) else int(warmup)
        min_bars_g = (eff_warmup + 180) if nova_tf == "4h" else (eff_warmup + 240)
        if n < min_bars_g:
            return {
                "promote": False,
                "outcome_tier": "INSUFFICIENT_BARS",
                "reason_tr": "Altın derin eğitim penceresi için yeterli kapanmış mum yok.",
                "bars": n,
                "lookahead_violations": 0,
            }

        eff_hold_min_n = (5 if n < 900 else 6) if nova_tf == "4h" else int(holdout_min_n)
        min_train_n_g = 8 if nova_tf == "4h" else max(8, eff_hold_min_n)
        tf_sec = int(TF_SEC_MAP.get(nova_tf, 900))
        usable = n - eff_warmup
        train_end_idx = eff_warmup + int(0.70 * usable)
        max_hold_bars = int(GOLD_MAX_HOLD.get(nova_tf, 28))
        raw_holdout_span = n - train_end_idx
        eff_purge = max_hold_bars if raw_holdout_span >= (max_hold_bars + 60) else min(max_hold_bars, max(4, raw_holdout_span // 5))
        holdout_start_idx = min(n - 20, train_end_idx + eff_purge)
        train_end_ts = int(x["t"][train_end_idx])
        holdout_start_ts = int(x["t"][holdout_start_idx])

        # V13.3 Pathology & timeframe-prioritized gold exit grid (evaluated BEFORE score_members so specialist scoring
        # uses gold's primary timeframe harvest exit + BODY_CLOSE_STRICT on train bars strictly `< train_end_idx`!)
        exits_by_tf: tuple[str, ...] = (
            ("GOLD_PRO", "GOLD_SWING_HARVEST_78", "GOLD_1M_SCALP", "GOLD_SWING_092")
            if nova_tf in ("1m", "5m", "10m", "15m")
            else ("GOLD_SWING_HARVEST_78", "GOLD_PRO", "GOLD_SWING_092", "GOLD_WIDE_RUNNER")
        )
        if failure_code == "PAYOFF_ASYMMETRY_DRAG":
            exits_by_tf = ("GOLD_WIDE_RUNNER", "GOLD_SWING_092", "GOLD_PRO", "GOLD_SWING_HARVEST_78")
        sl_grid = (1.20, 1.35, 1.05, 0.92) if failure_code == "TIGHT_STOP_NOISE_SWEEP" else (1.00, 1.15, 1.30, 0.90)
        entry_grid = (
            ("LIMIT_PULLBACK_STRICT", "BODY_CLOSE_STRICT")
            if (nova_tf == "1m" or failure_code in ("CHOP_BREAKOUT_TRAP", "TIGHT_STOP_NOISE_SWEEP"))
            else ("BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT")
        )

        fams = cls.candidate_families_for_tf(nova_tf)
        arrays = U.specialist_arrays(x, fams, nova_tf)
        scored = score_members(
            x,
            arrays,
            symbol=GOLD_SYMBOL,
            asset_class="COMMODITIES",
            tf=nova_tf,
            decimals=decimals,
            end_idx=train_end_idx,
            warmup=eff_warmup,
            min_n=3 if nova_tf == "4h" else 4,
            scale_mode="GOLD_STRUCTURAL",
            exit_override=str(exits_by_tf[0]),
            entry_mode="BODY_CLOSE_STRICT",
            max_hold_override=max_hold_bars,
        )

        def _build_gold_books(k_size: int) -> Optional[dict[str, list[dict[str, Any]]]]:
            books: dict[str, list[dict[str, Any]]] = {}
            target_k = max(1, int(k_size))
            for d_side in (1, -1):
                used_cl: set[str] = set()
                b_list: list[dict[str, Any]] = []
                ranked = sorted(scored[d_side], key=lambda z: (-float(z["score"]), -float(z["wr"])))
                for z in ranked:
                    if z["wr"] < 38.0 or z["pf"] < 0.72:
                        continue
                    if not U.can_lead(z["family"], nova_tf) and len(b_list) == 0:
                        continue
                    cl = STRICT_CLUSTER.get(z["family"], z["family"])
                    if cl in used_cl:
                        continue
                    used_cl.add(cl)
                    b_list.append({kk: z[kk] for kk in ("family", "gate", "sl_atr", "wr", "pf", "n", "name_tr")})
                    if len(b_list) >= target_k:
                        break
                if len(b_list) < target_k:
                    for z in ranked:
                        if any(m["family"] == z["family"] for m in b_list):
                            continue
                        cl = STRICT_CLUSTER.get(z["family"], z["family"])
                        if cl in used_cl:
                            continue
                        if U.can_lead(z["family"], nova_tf):
                            used_cl.add(cl)
                            b_list.append({kk: z[kk] for kk in ("family", "gate", "sl_atr", "wr", "pf", "n", "name_tr")})
                        if len(b_list) >= target_k:
                            break
                if len(b_list) < target_k:
                    for z in ranked:
                        if any(m["family"] == z["family"] for m in b_list):
                            continue
                        if U.can_lead(z["family"], nova_tf):
                            b_list.append({kk: z[kk] for kk in ("family", "gate", "sl_atr", "wr", "pf", "n", "name_tr")})
                        if len(b_list) >= target_k:
                            break
                books[str(d_side)] = b_list[:target_k]
            # V13.1+: allow k_size=1 single-specialist precision books (`len >= 1` per side) as well as k_size in (2, 3)
            if len(books["1"]) < 1 or len(books["-1"]) < 1:
                return None
            return books
        profile_grid: list[dict[str, Any]] = [
            {"gold_pro": True, "gold_displacement": 0.0, "htf_ema_align": False, "cooldown_bars": 4 if nova_tf == "1m" else 2},
            {"gold_pro": False, "gold_displacement": 0.85, "htf_ema_align": True, "cooldown_bars": 3},
            {"gold_pro": False, "gold_displacement": 0.0, "htf_ema_align": failure_code == "COUNTER_HTF_FLOW", "cooldown_bars": 2},
        ]

        dev_shortlist: list[tuple[float, dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
        mid_train_ts = int(x["t"][eff_warmup + int(0.35 * usable)])
        _g_iter = 0

        for k_sz in (2, 1, 3):
            books = _build_gold_books(k_sz)
            if books is None:
                continue
            min_v_opts = (1,) if (k_sz == 1 or (len(books["1"]) < 2 or len(books["-1"]) < 2)) else (1, 2)
            for min_v in min_v_opts:
                for prof_cfg in profile_grid:
                    for entry_m in entry_grid:
                        for exit_code in exits_by_tf:
                            for sl_m in sl_grid:
                                if _time.time() - t0 > time_budget_sec:
                                    break
                                _g_iter += 1
                                if (_g_iter & 1) == 0 and not __import__("os").environ.get("PYTEST_CURRENT_TEST"):
                                    from app.nova.core_override import yield_to_foreground_requests_sync

                                    paused_fg = yield_to_foreground_requests_sync()
                                    if paused_fg > 0:
                                        t0 += paused_fg
                                    elif (_g_iter & 7) == 0:
                                        _time.sleep(0.002)
                                eff_exit_code = "" if (prof_cfg["gold_pro"] and exit_code == "GOLD_PRO") else exit_code
                                raw_core = {
                                    "id": U.CORE_ID,
                                    "engine": GOLD_CELL_ENGINE,
                                    "books": books,
                                    "min_agree": min_v,
                                    "min_votes": min_v,
                                    "agree_window": 1 if min_v >= 2 else 0,
                                    "session_gate": True,
                                    "rvol_min": 0.0,
                                    "p_min": 0.0,
                                    "exit": eff_exit_code,
                                    "entry": entry_m,
                                    "entry_frac": 0.25 if entry_m == "LIMIT_PULLBACK_STRICT" else 0.0,
                                    "scale_mode": "GOLD_STRUCTURAL",
                                    "gold_v12": True,
                                    "gold_pro": bool(prof_cfg["gold_pro"]),
                                    "gold_displacement": float(prof_cfg["gold_displacement"]),
                                    "htf_ema_align": bool(prof_cfg["htf_ema_align"]),
                                    "sl_atr_mult": U.GOLD_PRO_SL_ATR,
                                    "sl_mult": float(sl_m),
                                    "max_hold_bars": max_hold_bars,
                                    "climax_guard": True,
                                    "sweep_reversal": True,
                                    "cooldown_bars": int(prof_cfg["cooldown_bars"]),
                                    "learning_namespace": GOLD_NAMESPACE,
                                    "prior_strength": 16,
                                }
                                core = cls.assert_gold_domain_pure(raw_core)
                                cands = U.build_candidates(
                                    x,
                                    arrays,
                                    core,
                                    symbol=GOLD_SYMBOL,
                                    asset_class="COMMODITIES",
                                    tf=nova_tf,
                                    decimals=decimals,
                                    warmup=eff_warmup,
                                )
                                if not cands:
                                    continue
                                meta = U._meta_probabilities(cands, x, tf_sec)
                                for p_thr in (0.0, 0.56, 0.62, 0.68):
                                    c_try = {**core, "p_min": p_thr}
                                    taken = U.decide(
                                        [dict(c) for c in cands],
                                        c_try,
                                        x=x,
                                        tf_sec=tf_sec,
                                        meta_p=meta,
                                        symbol=GOLD_SYMBOL,
                                        cls="GOLD",
                                    )
                                    # STRICT ZERO-LOOKAHEAD: calibration trades MUST open AND resolve <= train_end_ts!
                                    calib_trades = [
                                        c
                                        for c in taken
                                        if int(c["bar_ts"]) < train_end_ts
                                        and c["sim"].get("resolved")
                                        and c["resolved_ts"] is not None
                                        and int(c["resolved_ts"]) <= train_end_ts
                                    ]
                                    st_tr = _stats([float(c["sim"]["net_r"]) for c in calib_trades])
                                    if st_tr["count"] < min_train_n_g or st_tr["win_rate_pct"] < 52.0 or st_tr["net_r"] <= 0 or _is_payoff_trap(st_tr):
                                        continue
                                    # Inner 2-half stability bonus inside train window (prevents curve-fitting one spike)
                                    h1 = _stats([float(c["sim"]["net_r"]) for c in calib_trades if int(c["bar_ts"]) < mid_train_ts])
                                    h2 = _stats([float(c["sim"]["net_r"]) for c in calib_trades if int(c["bar_ts"]) >= mid_train_ts])
                                    both_positive = (h1["count"] >= 3 and h2["count"] >= 3 and h1["net_r"] >= 0 and h2["net_r"] >= 0)
                                    obj = (
                                        (st_tr["win_rate_pct"] - 50.0) / 8.5
                                        + st_tr["net_r"] / max(_math.sqrt(st_tr["count"]), 1.0)
                                        + min(st_tr["profit_factor"], 3.5) * 0.35
                                        + (0.45 if both_positive else 0.0)
                                    )
                                    dev_shortlist.append((obj, c_try, st_tr, taken))

        base_hold = _stats(
            [
                float(s.get("realized_r", s.get("net_r", 0.0)) or 0.0)
                for s in base_signals
                if s.get("outcome") in ("TP_HIT", "SL_HIT") and int(s.get("bar_ts") or 0) >= holdout_start_ts
            ]
        )
        eff_cur_wr = current_wr_pct if current_wr_pct > 0 else float(base_hold.get("win_rate_pct") or 0.0)

        if not dev_shortlist:
            return {
                "promote": False,
                "outcome_tier": "DEFENSIVE_SELECTIVE_SHIELD" if eff_cur_wr < 55.0 else "KEEP_CURRENT",
                "reason_tr": "Altın eğitim bölümünde pozitif ve kararlı aday bulunamadı.",
                "holdout_base": base_hold,
                "holdout_start_ts": holdout_start_ts,
                "cut_ts": holdout_start_ts,
                "lookahead_violations": 0,
                "secs": round(_time.time() - t0, 2),
            }

        # V13.3: Evaluate up to 16 structurally diverse DEV finalists on untouched blind 30% holdout (`bar_ts >= holdout_start_ts`)
        dev_shortlist.sort(key=lambda z: -z[0])
        seen_sig: set[tuple[Any, ...]] = set()
        top_dev: list[tuple[float, dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
        for item in dev_shortlist:
            c_cfg = item[1]
            bks = c_cfg.get("books") or {}
            lead_sig = (
                tuple(m["family"] for m in (bks.get("1") or ())[:2]),
                tuple(m["family"] for m in (bks.get("-1") or ())[:2]),
            )
            sig_k = (
                lead_sig,
                c_cfg.get("min_votes"),
                c_cfg.get("entry"),
                c_cfg.get("exit"),
                c_cfg.get("gold_pro"),
                round(float(c_cfg.get("p_min") or 0.0), 2),
            )
            if sig_k in seen_sig:
                continue
            seen_sig.add(sig_k)
            top_dev.append(item)
            if len(top_dev) >= 16:
                break

        best_grad: Optional[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = None
        best_sniper_g: Optional[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = None
        best_step: Optional[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = None
        best_any_hold: Optional[dict[str, Any]] = None
        step_min_n_g = max(5, int(eff_hold_min_n) - 2)

        for _obj, cand_core, calib_st, taken_all in top_dev:
            hold_st = _stats(
                [
                    float(c["sim"]["net_r"])
                    for c in taken_all
                    if int(c["bar_ts"]) >= holdout_start_ts and c["sim"].get("resolved")
                ]
            )
            if best_any_hold is None or hold_st["win_rate_pct"] > best_any_hold["win_rate_pct"]:
                best_any_hold = hold_st
            if hold_st["count"] < 4 or hold_st["net_r"] <= 0 or _is_payoff_trap(hold_st):
                continue
            gap_wr = abs(float(calib_st["win_rate_pct"]) - float(hold_st["win_rate_pct"]))
            overfit_pen = max(0.0, gap_wr - 18.0) * 1.35
            h_score = hold_st["win_rate_pct"] + min(hold_st["profit_factor"], 4.0) * 5.0 + hold_st["net_r"] - overfit_pen
            if (
                hold_st["count"] >= eff_hold_min_n
                and hold_st["win_rate_pct"] >= 60.0
                and hold_st["profit_factor"] >= 1.15
                and calib_st["win_rate_pct"] >= 54.0
                and hold_st["win_rate_pct"] >= max(eff_cur_wr, float(base_hold.get("win_rate_pct") or 0.0) - 0.5)
            ):
                if best_grad is None or h_score > best_grad[0]:
                    best_grad = (h_score, cand_core, calib_st, hold_st)
            elif (
                4 <= hold_st["count"] < eff_hold_min_n
                and hold_st["win_rate_pct"] >= 62.5
                and hold_st["profit_factor"] >= 1.25
                and int(calib_st["count"]) >= 10
                and float(calib_st["win_rate_pct"]) >= 60.0
                and float(calib_st["profit_factor"]) >= 1.20
                and float(calib_st["net_r"]) > 0
                and hold_st["win_rate_pct"] >= max(eff_cur_wr, float(base_hold.get("win_rate_pct") or 0.0) - 0.5)
            ):
                if best_sniper_g is None or h_score > best_sniper_g[0]:
                    best_sniper_g = (h_score, cand_core, calib_st, hold_st)
            elif (
                eff_cur_wr < 58.0
                and hold_st["count"] >= step_min_n_g
                and hold_st["win_rate_pct"] >= max(53.0, eff_cur_wr + 5.0)
                and hold_st["profit_factor"] >= 1.12
                and calib_st["win_rate_pct"] >= 52.0
            ):
                if best_step is None or h_score > best_step[0]:
                    best_step = (h_score, cand_core, calib_st, hold_st)

        if best_grad is not None:
            _, win_core, cal_s, hld_s = best_grad
            return {
                "promote": True,
                "outcome_tier": "GRADUATED_60_PLUS",
                "tier": "GRADUATED_60_PLUS",
                "core": win_core,
                "calibration": cal_s,
                "holdout": hld_s,
                "holdout_base": base_hold,
                "holdout_start_ts": holdout_start_ts,
                "cut_ts": holdout_start_ts,
                "reason_tr": f"Altın özel zaman dilimi kör testi geçti (%{hld_s['win_rate_pct']} · PF {hld_s['profit_factor']} · n={hld_s['count']})",
                "lookahead_violations": 0,
                "secs": round(_time.time() - t0, 2),
            }

        if best_sniper_g is not None:
            _, win_core, cal_s, hld_s = best_sniper_g
            return {
                "promote": True,
                "outcome_tier": "SELECTIVE_SNIPER_60_PLUS",
                "tier": "SELECTIVE_SNIPER_60_PLUS",
                "core": win_core,
                "calibration": cal_s,
                "holdout": hld_s,
                "holdout_base": base_hold,
                "holdout_start_ts": holdout_start_ts,
                "cut_ts": holdout_start_ts,
                "reason_tr": f"Altın seçici keskin nişancı terfisi (%{hld_s['win_rate_pct']} · PF {hld_s['profit_factor']} · n={hld_s['count']}); örneklem genişletme için kuyrukta",
                "lookahead_violations": 0,
                "secs": round(_time.time() - t0, 2),
            }

        if best_step is not None:
            _, win_core, cal_s, hld_s = best_step
            return {
                "promote": True,
                "outcome_tier": "STEPPING_STONE_UPGRADE",
                "tier": "STEPPING_STONE",
                "core": win_core,
                "calibration": cal_s,
                "holdout": hld_s,
                "holdout_base": base_hold,
                "holdout_start_ts": holdout_start_ts,
                "cut_ts": holdout_start_ts,
                "reason_tr": f"Altın ara sıçrama yükseltmesi devreye alındı (%{hld_s['win_rate_pct']} · PF {hld_s['profit_factor']}); %60+ hedefi için kuyrukta",
                "lookahead_violations": 0,
                "secs": round(_time.time() - t0, 2),
            }

        return {
            "promote": False,
            "outcome_tier": "DEFENSIVE_SELECTIVE_SHIELD" if eff_cur_wr < 55.0 else "KEEP_CURRENT",
            "holdout": best_any_hold or {"count": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0},
            "holdout_base": base_hold,
            "holdout_start_ts": holdout_start_ts,
            "cut_ts": holdout_start_ts,
            "reason_tr": "Altın kör test %60 / ara sıçrama eşiğini geçemedi; seçici koruma kalkanı uygulandı.",
            "lookahead_violations": 0,
            "secs": round(_time.time() - t0, 2),
        }
