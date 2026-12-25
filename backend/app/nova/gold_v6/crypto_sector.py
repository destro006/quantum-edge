# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6) for the XAUUSD fallback engine; only import paths
# were rewritten to this package. DO NOT EDIT: the V12 Gold tournament proves this code reproduces V6.
"""
Top 10 Cryptocurrency Sector-Wide Dynamic Regime & Volatility Clustering Framework (`backend/app/nova/crypto_sector.py`).

Instead of overfitting each cryptocurrency in isolation with brittle static rules, tracks the real-time causal
(`0..t` closed candles only, `lookahead = 0`) cross-sectional microstructure of the Top 10 Crypto sector:
  1. Aggregate Market Volume Impulse (`sector_rvol`): trimmed cross-sectional relative volume surge.
  2. Sector ATR Expansion (`sector_atr_exp`): cross-sectional volatility expansion vs 48-bar baseline.
  3. Volatility Clustering Persistence (`sector_vol_cluster`): GARCH-style fast/slow EWMA squared True Range ratio.
  4. Sector Directional Breadth (`sector_breadth` in `[-1.0, +1.0]`): fraction of Top 10 coins in synchronized bullish
     vs bearish wave alignment.

Classifies every closed timestamp into dynamic sector regimes (`SECTOR_SYNC_BULL`, `SECTOR_SYNC_BEAR`,
`SECTOR_CLUSTER_WHIPSAW`, `SECTOR_COIL_COMPRESSION`, `SECTOR_BALANCED_FLOW`) that dynamically modulate archetype
priorities, continuation spacing, and stop/target geometry while pairing with lightweight per-pair AI bandit weights.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from app.nova.gold_v6 import engine_lab as E
from app.nova.gold_v6.nfi_freqcore_v12 import _ema, _rolling_mean

TOP_10_CRYPTO_SYMBOLS: tuple[str, ...] = (
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "DOGE/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "TRX/USDT",
    "TON/USDT",
)

SECTOR_REGIME_LABELS_TR: dict[int, str] = {
    2: "Kripto Sektör Senkron Boğa Genişlemesi",
    -2: "Kripto Sektör Senkron Ayı Genişlemesi",
    3: "Kripto Sektör Volatilite Kümelenmesi (İğne/Dönüş Modu)",
    1: "Kripto Sektör Sıkışma & Yay Kurulumu",
    0: "Kripto Sektör Dengeli Akış",
}


def _ewma_1d(arr: np.ndarray, span: int) -> np.ndarray:
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = float(arr[0])
    for i in range(1, n):
        v = float(arr[i]) if math.isfinite(float(arr[i])) else out[i - 1]
        out[i] = alpha * v + (1.0 - alpha) * out[i - 1]
    return out


def compute_single_coin_regime_features(closed_bars: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Computes strictly causal (`0..i`) volume impulse, ATR expansion, vol clustering, and wave state for 1 coin."""
    n = len(closed_bars)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {"t": empty, "rvol": empty, "atr_exp": empty, "vol_cluster": empty, "wave": empty}

    x = E.indicators(closed_bars)
    t_arr, h, lo, c, vol, atr = x["t"], x["h"], x["lo"], x["c"], x["v"], x["atr"]
    atr_s = np.maximum(np.nan_to_num(atr, nan=1e-6), 1e-9)
    vol_s = np.maximum(np.nan_to_num(vol, nan=0.0), 0.0)

    vol_ma24 = np.maximum(_rolling_mean(vol_s, 24), 1e-9)
    rvol = np.clip(vol_s / vol_ma24, 0.2, 4.0)

    atr_ma48 = np.maximum(_rolling_mean(atr_s, 48), 1e-9)
    atr_exp = np.clip(atr_s / atr_ma48, 0.35, 3.5)

    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = c[0]
    if n > 1:
        prev_c[1:] = c[:-1]
    tr = np.maximum(h - lo, np.maximum(np.abs(h - prev_c), np.abs(lo - prev_c)))
    tr_norm2 = np.square(tr / np.maximum(c, 1e-9) * 100.0)
    ew_fast = _ewma_1d(tr_norm2, 8)
    ew_slow = np.maximum(_ewma_1d(tr_norm2, 48), 1e-12)
    vol_cluster = np.clip(np.sqrt(ew_fast / ew_slow), 0.4, 3.2)

    e20 = _ema(c, 20)
    e50 = x["ema50"]
    wave = np.where((c > e20) & (e20 >= e50 * 0.999), 1.0, np.where((c < e20) & (e20 <= e50 * 1.001), -1.0, 0.0))

    return {
        "t": t_arr.astype(np.int64),
        "rvol": rvol,
        "atr_exp": atr_exp,
        "vol_cluster": vol_cluster,
        "wave": wave,
    }


def build_causal_crypto_sector_timeline(
    basket_bars_by_symbol: Mapping[str, Sequence[dict[str, Any]]],
    tf_sec: int,
) -> dict[str, np.ndarray]:
    """
    Aggregates closed-candle series across the Top 10 Crypto basket by exact closed bar timestamp
    (`close_ts = open_ts + tf_sec`). Every timestamp entry uses ONLY bars already closed at `close_ts` (`lookahead = 0`).
    """
    per_sym: list[dict[str, np.ndarray]] = []
    all_ts_set: set[int] = set()
    for _sym, bars in basket_bars_by_symbol.items():
        if not bars or len(bars) < 30:
            continue
        f = compute_single_coin_regime_features(bars)
        per_sym.append(f)
        all_ts_set.update(int(t) for t in f["t"])

    if not per_sym or not all_ts_set:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "close_ts": np.zeros(0, dtype=np.int64),
            "sector_rvol": empty,
            "sector_atr_exp": empty,
            "sector_vol_cluster": empty,
            "sector_breadth": empty,
        }

    sorted_open_ts = np.array(sorted(all_ts_set), dtype=np.int64)
    m = len(sorted_open_ts)
    sum_rvol = np.zeros(m, dtype=np.float64)
    sum_atr = np.zeros(m, dtype=np.float64)
    sum_clust = np.zeros(m, dtype=np.float64)
    sum_wave = np.zeros(m, dtype=np.float64)
    counts = np.zeros(m, dtype=np.float64)

    for f in per_sym:
        t_c = f["t"]
        pos = np.searchsorted(sorted_open_ts, t_c)
        valid = (pos < m) & (sorted_open_ts[np.minimum(pos, m - 1)] == t_c)
        idx = pos[valid]
        sum_rvol[idx] += f["rvol"][valid]
        sum_atr[idx] += f["atr_exp"][valid]
        sum_clust[idx] += f["vol_cluster"][valid]
        sum_wave[idx] += f["wave"][valid]
        counts[idx] += 1.0

    denom = np.maximum(counts, 1.0)
    return {
        "close_ts": sorted_open_ts + int(tf_sec),
        "sector_rvol": sum_rvol / denom,
        "sector_atr_exp": sum_atr / denom,
        "sector_vol_cluster": sum_clust / denom,
        "sector_breadth": sum_wave / denom,
    }


def align_crypto_sector_to_bars(
    closed_bars: Sequence[dict[str, Any]],
    tf_sec: int,
    sector_timeline: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """
    Maps causal Top 10 Crypto sector regime arrays onto a coin's `closed_bars` (`0..n-1`) strictly via
    `sector_close_ts <= bar_open_ts + tf_sec` (`lookahead = 0`).
    Falls back seamlessly to the coin's own causal volatility/clustering features when run standalone.
    """
    n = len(closed_bars)
    regime_code = np.zeros(n, dtype=np.int8)
    wave_mult_buy = np.ones(n, dtype=np.float64)
    wave_mult_sell = np.ones(n, dtype=np.float64)
    mr_mult = np.ones(n, dtype=np.float64)
    sl_cluster_buf = np.ones(n, dtype=np.float64)
    freq_boost = np.zeros(n, dtype=bool)
    breadth_arr = np.zeros(n, dtype=np.float64)
    atr_exp_arr = np.ones(n, dtype=np.float64)
    vol_clust_arr = np.ones(n, dtype=np.float64)

    if n == 0:
        return {
            "regime_code": regime_code,
            "wave_mult_buy": wave_mult_buy,
            "wave_mult_sell": wave_mult_sell,
            "mr_mult": mr_mult,
            "sl_cluster_buf": sl_cluster_buf,
            "freq_boost": freq_boost,
            "sector_breadth": breadth_arr,
            "sector_atr_exp": atr_exp_arr,
            "sector_vol_cluster": vol_clust_arr,
        }

    own = compute_single_coin_regime_features(closed_bars)
    has_sector = sector_timeline is not None and len(sector_timeline.get("close_ts", ())) > 0
    s_cts = sector_timeline["close_ts"] if has_sector else np.zeros(0, dtype=np.int64)

    for i in range(n):
        bar_close_ts = int(closed_bars[i]["time"]) + int(tf_sec)
        if has_sector:
            s_idx = int(np.searchsorted(s_cts, bar_close_ts, side="right")) - 1
            if s_idx >= 0:
                # Blend 70% cross-sectional Top 10 sector + 30% coin-specific causal telemetry
                rv = 0.70 * float(sector_timeline["sector_rvol"][s_idx]) + 0.30 * float(own["rvol"][i])
                ae = 0.70 * float(sector_timeline["sector_atr_exp"][s_idx]) + 0.30 * float(own["atr_exp"][i])
                vc = 0.70 * float(sector_timeline["sector_vol_cluster"][s_idx]) + 0.30 * float(own["vol_cluster"][i])
                br = float(sector_timeline["sector_breadth"][s_idx])
            else:
                rv, ae, vc, br = float(own["rvol"][i]), float(own["atr_exp"][i]), float(own["vol_cluster"][i]), float(own["wave"][i])
        else:
            rv, ae, vc, br = float(own["rvol"][i]), float(own["atr_exp"][i]), float(own["vol_cluster"][i]), float(own["wave"][i])

        breadth_arr[i] = br
        atr_exp_arr[i] = ae
        vol_clust_arr[i] = vc

        if ae >= 1.06 and br >= 0.32 and rv >= 0.92:
            # Synchronized Crypto Sector Bull Expansion
            regime_code[i] = 2
            wave_mult_buy[i] = 1.26
            wave_mult_sell[i] = 0.84
            mr_mult[i] = 1.04
            freq_boost[i] = True
        elif ae >= 1.06 and br <= -0.32 and rv >= 0.92:
            # Synchronized Crypto Sector Bear Expansion
            regime_code[i] = -2
            wave_mult_sell[i] = 1.26
            wave_mult_buy[i] = 0.84
            mr_mult[i] = 1.04
            freq_boost[i] = True
        elif vc >= 1.28 and abs(br) < 0.32:
            # High Volatility Clustering with Split Sector Breadth -> Liquidity-Sweep / Mean-Rev Dominance
            regime_code[i] = 3
            mr_mult[i] = 1.28
            wave_mult_buy[i] = 0.88
            wave_mult_sell[i] = 0.88
            sl_cluster_buf[i] = min(1.18, 1.0 + 0.12 * (vc - 1.15))
        elif ae < 0.86:
            # Sector Volatility Compression Coil -> Fast Harvest + Coil Release
            regime_code[i] = 1
            mr_mult[i] = 1.14
            wave_mult_buy[i] = 1.05
            wave_mult_sell[i] = 1.05
        else:
            regime_code[i] = 0
            freq_boost[i] = rv >= 1.10

        if vc >= 1.38:
            sl_cluster_buf[i] = max(sl_cluster_buf[i], min(1.20, 1.0 + 0.11 * (vc - 1.20)))

    return {
        "regime_code": regime_code,
        "wave_mult_buy": wave_mult_buy,
        "wave_mult_sell": wave_mult_sell,
        "mr_mult": mr_mult,
        "sl_cluster_buf": sl_cluster_buf,
        "freq_boost": freq_boost,
        "sector_breadth": breadth_arr,
        "sector_atr_exp": atr_exp_arr,
        "sector_vol_cluster": vol_clust_arr,
    }
