"""
NOVA V12 — CryptoDedicatedEngine (USDT pairs only; never shares a pool, weight, gate or exit with XAUUSD).

Crypto microstructure confirmations of the Unified AI Core (all causal: arrays at bar i only read bars <= i):

* taker buy / sell imbalance (Binance `taker_buy_vol`) with an RVOL surge: a long needs buyers to dominate the
  signal bar, a short sellers; bars without taker data fall back to the RVOL surge alone;
* liquidation-wick / stop-raid absorption: sweep and dip-absorption leads need a rejection wick >= `wick_body_min`
  x the candle body (SFP_LIQUIDITY_RAID, LIQUIDITY_SWEEP_RECLAIM, NFI_DIP_ABSORPTION, SMC_LIQ_SWEEP);
* BTC leader alignment: an altcoin never opens a solo counter-shock trade against a causal BTC impulse
  (`align_btc_leader_to_altcoin`, BTC bars closed at or before the alt bar).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from app.nova.domain_isolation import learning_namespace

CRYPTO_TF_POOLS: dict[str, tuple[str, ...]] = {
    "1m": ("LIQUIDITY_SWEEP_RECLAIM", "SFP_LIQUIDITY_RAID", "MICRO_VWAP_PULLBACK", "NFI_DIP_ABSORPTION",
           "VWAP_BAND_REVERSION", "HZ1_ANCHORED_LIQUIDITY_SCALP", "SMC_LIQ_SWEEP"),
    "5m": ("SFP_LIQUIDITY_RAID", "LIQUIDITY_SWEEP_RECLAIM", "NFI_DIP_ABSORPTION", "SQUEEZE_RVOL_IMPULSE",
           "CRYPTO_SQUEEZE_EXPANSION", "COMPRESSION_RVOL_IMPULSE", "MICRO_VWAP_PULLBACK", "OB_MITIGATION"),
    "10m": ("HZ2_SESSION_DISPLACEMENT_COIL", "BOS_RETEST", "OB_MITIGATION", "SQUEEZE_RVOL_IMPULSE", "WAVE_PULLBACK",
            "LIQUIDITY_SWEEP_RECLAIM", "SFP_LIQUIDITY_RAID"),
    "15m": ("BOS_RETEST", "WAVE_PULLBACK", "SQUEEZE_RVOL_IMPULSE", "CRYPTO_SQUEEZE_EXPANSION", "OB_MITIGATION",
            "ICHIMOKU_P", "LIQUIDITY_SWEEP_RECLAIM", "MICRO_VWAP_PULLBACK"),
    "30m": ("BOS_RETEST", "WAVE_PULLBACK", "ICHIMOKU_P", "KELTNER_P", "CHANDELIER", "SQUEEZE_RVOL_IMPULSE",
            "SMC_LIQ_SWEEP", "OB_MITIGATION"),
    "1h": ("WAVE_PULLBACK", "BOS_RETEST", "ICHIMOKU_P", "CHANDELIER", "DONCHIAN_N", "KELTNER_P", "SMC_LIQ_SWEEP",
           "MEGALODON"),
    "4h": ("WAVE_PULLBACK", "BOS_RETEST", "CHANDELIER", "ICHIMOKU_P", "DONCHIAN_N", "SMC_LIQ_SWEEP",
           "MACRO_RSI_PULLBACK", "MEGALODON"),
}
WICK_FAMILIES = frozenset({"SFP_LIQUIDITY_RAID", "LIQUIDITY_SWEEP_RECLAIM", "NFI_DIP_ABSORPTION", "SMC_LIQ_SWEEP"})
CRYPTO_ENTRY_FRACS = (0.20, 0.30)
CRYPTO_FAST_CHOP_BRAKE_TFS: frozenset[str] = frozenset({"1m", "5m", "10m"})
CRYPTO_POST_SL_COOLDOWN: dict[str, int] = {"1m": 4, "5m": 3, "10m": 2}
PROTECTED_CRYPTO_WINNERS: frozenset[str] = frozenset({
    "BTC/USDT|30m", "BTC/USDT|1h",
    "XRP/USDT|15m", "XRP/USDT|30m", "XRP/USDT|1h",
    "DOGE/USDT|30m", "DOGE/USDT|4h",
    "SOL/USDT|15m", "SOL/USDT|1h",
    "ETH/USDT|10m", "ETH/USDT|30m", "ETH/USDT|1h",
})


def is_crypto_fast_chop_protected_cell(symbol: str, asset_group_or_class: str, tf: str) -> bool:
    """True strictly for non-locked (or broken-lock) CRYPTO 1m/5m/10m cells (never touches XAUUSD or healthy locked winners)."""
    from app.nova.evolution_v10 import LOCKED_CELLS, is_cell_effectively_locked

    sym_u = str(symbol or "").strip().upper()
    if not sym_u or sym_u == "XAUUSD":
        return False
    ac_u = str(asset_group_or_class or "").strip().upper()
    if ac_u != "CRYPTO" and not sym_u.endswith("/USDT"):
        return False
    tf_s = str(tf or "").strip()
    if tf_s not in CRYPTO_FAST_CHOP_BRAKE_TFS:
        return False
    cell = f"{sym_u}|{tf_s}"
    if is_cell_effectively_locked(cell):
        return False
    if cell in PROTECTED_CRYPTO_WINNERS and cell not in LOCKED_CELLS:
        return False
    return True


def compute_causal_crypto_chop_arrays(x: dict[str, np.ndarray], tf: str) -> dict[str, np.ndarray]:
    """
    Strictly causal (`lookahead = 0`) own-timeframe RANGE_CHOP, range-box extreme, and liquidity-raid arrays.
    Every value at index `i` reads closed bars `0..i` ONLY.
    """
    o = np.asarray(x["o"], dtype=np.float64)
    h = np.asarray(x["h"], dtype=np.float64)
    lo = np.asarray(x["lo"], dtype=np.float64)
    c = np.asarray(x["c"], dtype=np.float64)
    v = np.nan_to_num(np.asarray(x.get("v", np.zeros(len(c))), dtype=np.float64), nan=0.0)
    adx = np.nan_to_num(np.asarray(x.get("adx", np.full(len(c), 20.0)), dtype=np.float64), nan=20.0)
    n = len(c)

    er20 = np.ones(n, dtype=np.float64) * 0.35
    atr_pct = np.full(n, 0.5, dtype=np.float64)
    rvol20 = np.ones(n, dtype=np.float64)
    box_pos12 = np.full(n, 0.5, dtype=np.float64)
    raid_bull = np.zeros(n, dtype=bool)
    raid_bear = np.zeros(n, dtype=bool)
    is_range_chop = np.zeros(n, dtype=bool)

    if n < 25:
        return {
            "er20": er20,
            "atr_pct": atr_pct,
            "rvol20": rvol20,
            "box_pos12": box_pos12,
            "raid_bull": raid_bull,
            "raid_bear": raid_bear,
            "is_range_chop": is_range_chop,
        }

    abs_dc = np.abs(np.diff(c, prepend=c[0]))
    csum_abs_dc = np.concatenate([[0.0], np.cumsum(abs_dc)])
    csum_vol = np.concatenate([[0.0], np.cumsum(v)])
    bar_rng = np.maximum(h - lo, 0.0)
    csum_rng = np.concatenate([[0.0], np.cumsum(bar_rng)])

    roll14 = np.zeros(n, dtype=np.float64)
    for i in range(n):
        s14 = max(0, i - 13)
        cnt14 = i - s14 + 1
        roll14[i] = (csum_rng[i + 1] - csum_rng[s14]) / max(cnt14, 1)

    er_floor = 0.28 if tf == "1m" else (0.26 if tf == "5m" else 0.23)

    for i in range(20, n):
        path = csum_abs_dc[i + 1] - csum_abs_dc[i - 19]
        er = abs(float(c[i] - c[i - 20])) / path if path > 1e-12 else 0.0
        er20[i] = er

        mv = (csum_vol[i + 1] - csum_vol[i - 19]) / 20.0
        rv = float(v[i]) / mv if mv > 1e-12 else 1.0
        rvol20[i] = rv

        s12 = max(0, i - 11)
        hi12 = float(np.max(h[s12 : i + 1]))
        lo12 = float(np.min(lo[s12 : i + 1]))
        span12 = hi12 - lo12
        box_pos12[i] = (float(c[i]) - lo12) / span12 if span12 > 1e-12 else 0.5

        prev_hi = float(np.max(h[max(0, i - 12) : i]))
        prev_lo = float(np.min(lo[max(0, i - 12) : i]))
        rng_i = max(float(h[i] - lo[i]), 1e-12)
        lower_wick = min(float(o[i]), float(c[i])) - float(lo[i])
        upper_wick = float(h[i]) - max(float(o[i]), float(c[i]))
        raid_bull[i] = bool(float(lo[i]) < prev_lo and float(c[i]) > prev_lo and lower_wick >= 0.30 * rng_i)
        raid_bear[i] = bool(float(h[i]) > prev_hi and float(c[i]) < prev_hi and upper_wick >= 0.30 * rng_i)

        if i >= 40:
            w_start = max(13, i - 285)
            win_r = roll14[w_start : i + 1]
            ap = float(np.mean(win_r <= roll14[i])) if len(win_r) else 0.5
            atr_pct[i] = ap
            adx_i = float(adx[i])
            if ap < 0.90 and (
                er < er_floor
                or (adx_i < 19.0 and er < 0.32)
                or (rv < 0.72 and er < 0.34)
            ):
                is_range_chop[i] = True

    return {
        "er20": er20,
        "atr_pct": atr_pct,
        "rvol20": rvol20,
        "box_pos12": box_pos12,
        "raid_bull": raid_bull,
        "raid_bear": raid_bear,
        "is_range_chop": is_range_chop,
    }


def upgrade_entry_plan_to_strict_in_chop(plan: dict[str, Any], *, force_strict_for_market: bool = False) -> dict[str, Any]:
    """Upgrades non-strict entry modes in RANGE_CHOP so unconfirmed triggers expire instead of late market chasing."""
    out = dict(plan)
    mode = str(out.get("mode") or "MARKET").upper()
    if mode in ("LIMIT_PULLBACK", "WICK_RETEST", "LIMIT_PULLBACK_STRICT"):
        out["mode"] = "LIMIT_PULLBACK_STRICT"
        out["frac"] = max(0.25, float(out.get("frac") or 0.25))
        out["wait"] = int(out.get("wait") or 3)
        out["source"] = "CRYPTO_CHOP_BRAKE"
    elif mode in ("BODY_CLOSE_CONFIRM", "BODY_CLOSE_STRICT") or (force_strict_for_market and mode == "MARKET"):
        out["mode"] = "BODY_CLOSE_STRICT"
        out["wait"] = int(out.get("wait") or 3)
        out["source"] = "CRYPTO_CHOP_BRAKE"
    return out


def evaluate_crypto_fast_chop_gate(
    chop_pack: dict[str, np.ndarray],
    *,
    i: int,
    dir_int: int,
    nova_tf: str,
    fam_key: str,
    is_consensus: bool,
    p_edge: float,
    e_plan: dict[str, Any],
    sweep_score: float = 0.0,
    p_min_override: float = 0.0,
) -> tuple[bool, str, str, dict[str, Any]]:
    """
    Causal Fast-TF (`1m/5m/10m`) Crypto RANGE_CHOP brake:
      - Healthy trend / high-vol expansion (`is_range_chop[i] == False`) passes untouched.
      - Inside RANGE_CHOP:
        1. Requires multi-specialist confluence (`>= 2`) OR calibrated posterior `p_edge >= p_floor`.
        2. Blocks pure market-entry breakout / momentum chases at 12-bar box extremes without strong RVOL expansion.
        3. Requires verified liquidity-sweep / mean-reversion pullback OR upgrades entry to strict confirmation /
           strict limit pullback (`BODY_CLOSE_STRICT` / `LIMIT_PULLBACK_STRICT` — zero late WAIT_BARS market fallback).
    """
    if not bool(chop_pack["is_range_chop"][i]):
        return True, "", "", e_plan

    from app.nova.self_healing import sub_engine_for
    from app.nova.simulator import MEAN_REV_FAMILIES

    fam_u = str(fam_key or "").strip().upper()
    sub_eng = sub_engine_for(fam_u)
    raid_ok = bool(chop_pack["raid_bull"][i]) if dir_int == 1 else bool(chop_pack["raid_bear"][i])
    has_sweep_or_mr = (
        fam_u in WICK_FAMILIES
        or fam_u in MEAN_REV_FAMILIES
        or sub_eng in ("LIQUIDITY_SWEEP_REVERSAL", "MEAN_REVERSION_PULLBACK")
        or float(sweep_score) >= 0.75
        or raid_ok
    )

    p_floor = max(
        float(p_min_override or 0.0),
        0.61 if nova_tf == "1m" else (0.58 if nova_tf == "5m" else 0.56),
    )
    if not is_consensus and float(p_edge) < p_floor:
        return (
            False,
            "CRYPTO_FAST_CHOP_CONFLUENCE_VETO",
            "Kripto yatay/testere freni aktif — çift uzman konfluansı veya yüksek AI olasılığı bekleniyor",
            e_plan,
        )

    box_pos = float(chop_pack["box_pos12"][i])
    rv_i = float(chop_pack["rvol20"][i])
    at_extreme = (dir_int == 1 and box_pos >= 0.80) or (dir_int == -1 and box_pos <= 0.20)

    if not has_sweep_or_mr and sub_eng in ("MICRO_BREAKOUT", "MOMENTUM_IMPULSE"):
        if nova_tf in ("1m", "5m") and at_extreme and rv_i < 1.55:
            return (
                False,
                "CRYPTO_FAST_CHOP_EXTREME_VETO",
                "Yatay/testere kutusu sınırında kırılım kovalaması engellendi — geri çekilme veya likidite süpürmesi bekleniyor",
                e_plan,
            )
        return True, "", "", upgrade_entry_plan_to_strict_in_chop(e_plan, force_strict_for_market=True)

    return True, "", "", upgrade_entry_plan_to_strict_in_chop(e_plan, force_strict_for_market=False)


def is_alt(symbol: str) -> bool:
    s = str(symbol or "").upper()
    return s.endswith("/USDT") and s != "BTC/USDT"


def attach_crypto_flow(
    x: dict[str, np.ndarray],
    bars: Sequence[dict[str, Any]],
    *,
    symbol: str,
    tf_sec: int,
    btc_leader_timeline: Optional[dict[str, np.ndarray]] = None,
) -> dict[str, np.ndarray]:
    """Adds causal `taker_imb`, `rvol20`, `btc_veto_buy` / `btc_veto_sell` arrays to the indicator dict `x`."""
    n = len(x["c"])
    vol = np.asarray([float(b.get("volume") or 0.0) for b in bars[-n:]], dtype=np.float64) if len(bars) >= n else np.zeros(n)
    tbv = np.asarray([float(b["taker_buy_vol"]) if b.get("taker_buy_vol") is not None else np.nan for b in bars[-n:]],
                     dtype=np.float64) if len(bars) >= n else np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        x["taker_imb"] = np.where(vol > 0, tbv / np.maximum(vol, 1e-12), np.nan)
    csum = np.concatenate([[0.0], np.cumsum(vol)])
    rv = np.ones(n)
    for i in range(20, n):
        m = (csum[i + 1] - csum[i - 19]) / 20.0
        rv[i] = vol[i] / m if m > 1e-12 else 1.0
    x["rvol20"] = rv
    x["btc_veto_buy"] = np.zeros(n, dtype=bool)
    x["btc_veto_sell"] = np.zeros(n, dtype=bool)
    if is_alt(symbol) and btc_leader_timeline is not None:
        try:
            from app.nova.crypto_microstructure import align_btc_leader_to_altcoin

            al = align_btc_leader_to_altcoin(
                symbol=symbol, alt_times=np.asarray(x["t"]), alt_highs=np.asarray(x["h"]), alt_lows=np.asarray(x["lo"]),
                alt_cvd_z=np.zeros(n), tf_sec=int(tf_sec), btc_timeline=btc_leader_timeline,
            )
            x["btc_veto_buy"] = np.asarray(al["alt_btc_veto_buy"], dtype=bool)
            x["btc_veto_sell"] = np.asarray(al["alt_btc_veto_sell"], dtype=bool)
        except Exception:
            pass
    return x


def crypto_confirm_ok(x: dict[str, np.ndarray], i: int, d: int, core: dict[str, Any], members: Sequence[str]) -> bool:
    """V12 crypto confirmations at bar i (each switched on per cell by the calibrated core)."""
    if core.get("btc_align") and ((d == 1 and bool(x.get("btc_veto_buy", np.zeros(i + 1))[i]))
                                  or (d == -1 and bool(x.get("btc_veto_sell", np.zeros(i + 1))[i]))):
        return False
    wick_min = float(core.get("wick_body_min") or 0.0)
    if wick_min > 0 and any(m in WICK_FAMILIES for m in members):
        o, h, lo, c = float(x["o"][i]), float(x["h"][i]), float(x["lo"][i]), float(x["c"][i])
        body = max(abs(c - o), 1e-12 * max(abs(c), 1.0))
        wick = (min(o, c) - lo) if d == 1 else (h - max(o, c))
        if wick / body < wick_min:
            return False
    taker_min = float(core.get("taker_min") or 0.0)
    if taker_min > 0:
        imb = float(x["taker_imb"][i]) if "taker_imb" in x else float("nan")
        rv = float(x["rvol20"][i]) if "rvol20" in x else 1.0
        if np.isfinite(imb):
            if (d == 1 and imb < taker_min) or (d == -1 and imb > 1.0 - taker_min):
                return False
        elif rv < 1.2:
            return False
    return True


def crypto_namespace(symbol: str) -> str:
    return learning_namespace(symbol, "CRYPTO")
