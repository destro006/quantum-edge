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
