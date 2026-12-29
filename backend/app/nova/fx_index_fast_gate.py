"""
NOVA V12.6 — Domain-Isolated Fast-Timeframe (`1m / 5m / 10m`) Session & Chop Brake for FOREX, INDICES & XAGUSD.

Strict Domain Isolation:
  - NEVER touches `XAUUSD` (which runs its own isolated `gold_engine.py`) or `CRYPTO` (`crypto_engine.py`).
  - Applies strictly to non-gold `FOREX`, `INDICES`, and Silver (`XAGUSD`) on `1m, 5m, 10m` when not effectively locked.
  - Strict Causality (`lookahead = 0`): every indicator, session window, and range-box metric at index `i` reads
    closed bars `0..i` ONLY.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FX_INDEX_FAST_TFS: frozenset[str] = frozenset({"1m", "5m", "10m"})
FX_INDEX_POST_SL_COOLDOWN: dict[str, int] = {"1m": 4, "5m": 3, "10m": 2}

_SILVER_SYMBOLS: frozenset[str] = frozenset({"XAGUSD", "XAG/USD", "SILVER"})
_GOLD_SYMBOLS: frozenset[str] = frozenset({"XAUUSD", "XAU/USD", "GOLD"})
_INDEX_SYMBOLS: frozenset[str] = frozenset(
    {
        "NAS100",
        "US30",
        "SPX500",
        "DE40",
        "UK100",
        "JP225",
        "NVDA",
        "AAPL",
        "TSLA",
        "MSFT",
    }
)
_ASIA_ACTIVE_FX_CCYS: tuple[str, ...] = ("JPY", "AUD", "NZD")


def classify_tradfi_fast_domain(symbol: str, asset_group_or_class: str) -> str:
    """Returns `'FOREX'`, `'INDICES'`, `'SILVER'`, or `''` (never matches `XAUUSD` or `CRYPTO`)."""
    sym_u = str(symbol or "").strip().upper()
    if not sym_u or sym_u in _GOLD_SYMBOLS or sym_u.endswith("/USDT"):
        return ""
    ac_u = str(asset_group_or_class or "").strip().upper()
    if ac_u == "CRYPTO":
        return ""
    if sym_u in _SILVER_SYMBOLS:
        return "SILVER"
    if sym_u in _INDEX_SYMBOLS or ac_u in ("INDICES", "INDEX", "US_EQUITY_INDEX", "STOCKS", "EQUITIES"):
        return "INDICES"
    if ac_u in ("FOREX", "FX", "FX_MAJORS", "FX_CROSSES", "FX_EURO_NY", "FX_TOKYO_COMMODITY"):
        return "FOREX"
    clean = sym_u.replace("/", "")
    if len(clean) == 6 and clean.isalpha() and not clean.startswith("XAU") and not clean.startswith("XAG"):
        return "FOREX"
    return ""


def is_fx_index_silver_fast_protected_cell(symbol: str, asset_group_or_class: str, tf: str) -> bool:
    """True strictly for non-locked (or broken-lock) FOREX / INDICES / XAGUSD cells on 1m, 5m, 10m."""
    tf_s = str(tf or "").strip()
    if tf_s not in FX_INDEX_FAST_TFS:
        return False
    dom = classify_tradfi_fast_domain(symbol, asset_group_or_class)
    if not dom:
        return False
    sym_u = str(symbol or "").strip().upper()
    cell = f"{sym_u}|{tf_s}"
    try:
        from app.nova.core_override import is_override_locked

        if is_override_locked(cell):
            return False
    except Exception:
        from app.nova.evolution_v10 import is_cell_effectively_locked

        if is_cell_effectively_locked(cell):
            return False
    return True


def compute_causal_tradfi_fast_arrays(x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Strictly causal (`lookahead = 0`) arrays for `Kaufman ER(20)`, 12-bar range-box position,
    directional rejection-wick ratios, and 20-bar rolling range displacement.
    """
    o = np.asarray(x["o"], dtype=np.float64)
    h = np.asarray(x["h"], dtype=np.float64)
    lo = np.asarray(x["lo"], dtype=np.float64)
    c = np.asarray(x["c"], dtype=np.float64)
    adx = np.nan_to_num(np.asarray(x.get("adx", np.full(len(c), 20.0)), dtype=np.float64), nan=20.0)
    n = len(c)

    er20 = np.full(n, 0.35, dtype=np.float64)
    box_pos12 = np.full(n, 0.5, dtype=np.float64)
    bull_rej_wick = np.zeros(n, dtype=np.float64)
    bear_rej_wick = np.zeros(n, dtype=np.float64)
    disp_ratio20 = np.ones(n, dtype=np.float64)
    is_range_chop = np.zeros(n, dtype=bool)

    if n < 22:
        return {
            "er20": er20,
            "box_pos12": box_pos12,
            "bull_rej_wick": bull_rej_wick,
            "bear_rej_wick": bear_rej_wick,
            "disp_ratio20": disp_ratio20,
            "is_range_chop": is_range_chop,
        }

    abs_dc = np.abs(np.diff(c, prepend=c[0]))
    csum_abs_dc = np.concatenate([[0.0], np.cumsum(abs_dc)])
    bar_rng = np.maximum(h - lo, 0.0)
    csum_rng = np.concatenate([[0.0], np.cumsum(bar_rng)])

    for i in range(n):
        rng_i = float(bar_rng[i])
        if rng_i > 1e-12:
            bull_rej_wick[i] = max(0.0, min(float(o[i]), float(c[i])) - float(lo[i])) / rng_i
            bear_rej_wick[i] = max(0.0, float(h[i]) - max(float(o[i]), float(c[i]))) / rng_i
        if i >= 20:
            path = csum_abs_dc[i + 1] - csum_abs_dc[i - 19]
            er = abs(float(c[i] - c[i - 20])) / path if path > 1e-12 else 0.0
            er20[i] = er

            prev20_rng = (csum_rng[i] - csum_rng[i - 20]) / 20.0
            disp_ratio20[i] = rng_i / prev20_rng if prev20_rng > 1e-12 else 1.0

            s12 = max(0, i - 11)
            hi12 = float(np.max(h[s12 : i + 1]))
            lo12 = float(np.min(lo[s12 : i + 1]))
            span12 = hi12 - lo12
            box_pos12[i] = (float(c[i]) - lo12) / span12 if span12 > 1e-12 else 0.5

            if er < 0.25 or float(adx[i]) < 18.0:
                is_range_chop[i] = True

    return {
        "er20": er20,
        "box_pos12": box_pos12,
        "bull_rej_wick": bull_rej_wick,
        "bear_rej_wick": bear_rej_wick,
        "disp_ratio20": disp_ratio20,
        "is_range_chop": is_range_chop,
    }


def upgrade_tradfi_entry_to_strict(plan: dict[str, Any], *, source: str = "TRADFI_FAST_CHOP_BRAKE") -> dict[str, Any]:
    """Upgrades MARKET / non-strict entries to strict causal confirmation or strict pullback (zero late market chase)."""
    out = dict(plan)
    mode = str(out.get("mode") or "MARKET").upper()
    if mode in ("LIMIT_PULLBACK", "WICK_RETEST", "LIMIT_PULLBACK_STRICT"):
        out["mode"] = "LIMIT_PULLBACK_STRICT"
        out["frac"] = max(0.25, float(out.get("frac") or 0.25))
        out["wait"] = min(3, max(2, int(out.get("wait") or 3)))
    else:
        out["mode"] = "BODY_CLOSE_STRICT"
        out["wait"] = 2
    out["source"] = source
    return out


def is_eu_na_non_asia_fx_pair(symbol: str) -> bool:
    clean = str(symbol or "").strip().upper().replace("/", "")
    return not any(ccy in clean for ccy in _ASIA_ACTIVE_FX_CCYS)


def evaluate_tradfi_fast_session_and_chop_gate(
    tradfi_pack: dict[str, np.ndarray],
    *,
    symbol: str,
    domain: str,
    nova_tf: str,
    bar_ts: int,
    i: int,
    dir_int: int,
    fam_key: str,
    is_consensus: bool,
    e_plan: dict[str, Any],
) -> tuple[bool, str, str, dict[str, Any]]:
    """
    Causal Dead-Liquidity UTC Session Gate + `RANGE_CHOP` Brake for `FOREX`, `INDICES`, and `XAGUSD` (`1m/5m/10m`):
      1. `FOREX` (`1m, 5m`):
         - Block NY rollover spread-widening (`21:00–22:59 UTC`).
         - For European/North-American non-JPY/AUD/NZD pairs (`EURUSD`, `GBPUSD`, `USDCAD`, `USDCHF`, `EURGBP`),
           block dead Asian drift (`00:00–05:30 UTC`) unless `>= 2` specialist consensus + rejection wick `>= 0.35`.
      2. `INDICES` (`1m, 5m`):
         - Block overnight illiquid hours (`21:15–06:30 UTC`) unless `>= 2` specialist consensus + displacement `> 1.3x`.
      3. `RANGE_CHOP` (`Kaufman ER(20) < 0.25` or `ADX(14) < 18` on `1m, 5m, 10m`):
         - Block pure breakout/momentum `MARKET` chases at 12-bar box extremes and upgrade entries to
           `BODY_CLOSE_STRICT` / `LIMIT_PULLBACK_STRICT`.
    """
    utc_min = (int(bar_ts) // 60) % 1440
    wick_ratio = float(tradfi_pack["bull_rej_wick"][i] if dir_int == 1 else tradfi_pack["bear_rej_wick"][i])
    disp_ratio = float(tradfi_pack["disp_ratio20"][i])

    # 1. Causal Dead-Liquidity UTC Session Gate on 1m & 5m
    if nova_tf in ("1m", "5m"):
        if domain == "FOREX":
            if 1260 <= utc_min < 1380:  # 21:00 - 22:59 UTC NY rollover spread widening
                return (
                    False,
                    "FX_ROLLOVER_SPREAD_VETO",
                    "Günlük NY seans devri (spread genişleme penceresi) — likidite dengelenmesi bekleniyor",
                    e_plan,
                )
            if is_eu_na_non_asia_fx_pair(symbol) and 0 <= utc_min < 330:  # 00:00 - 05:30 UTC dead Asian drift
                if not (is_consensus and wick_ratio >= 0.35):
                    return (
                        False,
                        "FX_DEAD_ASIA_DRIFT_VETO",
                        "Düşük likiditeli Asya seansı — çoklu uzman konfluansı ve likidite süpürme reddi bekleniyor",
                        e_plan,
                    )
        elif domain == "INDICES":
            if utc_min >= 1275 or utc_min < 390:  # 21:15 - 06:30 UTC dead overnight index futures
                if not (is_consensus and disp_ratio > 1.30):
                    return (
                        False,
                        "INDEX_OVERNIGHT_ILLIQUID_VETO",
                        "Endeks gece düşük likidite penceresi — çoklu uzman onayı ve güçlü mum genliği bekleniyor",
                        e_plan,
                    )

    # 2. Causal RANGE_CHOP Brake on 1m / 5m / 10m
    if not bool(tradfi_pack["is_range_chop"][i]):
        return True, "", "", e_plan

    from app.nova.crypto_engine import WICK_FAMILIES
    from app.nova.self_healing import sub_engine_for
    from app.nova.simulator import MEAN_REV_FAMILIES

    fam_u = str(fam_key or "").strip().upper()
    sub_eng = sub_engine_for(fam_u)
    has_sweep_or_mr = (
        fam_u in WICK_FAMILIES
        or fam_u in MEAN_REV_FAMILIES
        or sub_eng in ("LIQUIDITY_SWEEP_REVERSAL", "MEAN_REVERSION_PULLBACK")
        or wick_ratio >= 0.35
    )
    box_pos = float(tradfi_pack["box_pos12"][i])
    at_extreme = (dir_int == 1 and box_pos >= 0.80) or (dir_int == -1 and box_pos <= 0.20)
    cur_mode = str(e_plan.get("mode") or "MARKET").upper()

    if not has_sweep_or_mr and sub_eng in ("MICRO_BREAKOUT", "MOMENTUM_IMPULSE"):
        if cur_mode == "MARKET" and at_extreme and disp_ratio < 1.35:
            return (
                False,
                "TRADFI_FAST_CHOP_EXTREME_VETO",
                "Yatay/testere kutusu sınırında piyasa kırılım kovalaması engellendi — onaylı geri çekilme bekleniyor",
                e_plan,
            )

    return True, "", "", upgrade_tradfi_entry_to_strict(e_plan)
