"""
NOVA V13 — True Per-(Pair × Timeframe) Independent Algorithm Synthesis (`560` = `80 × 7` Cells).

Architectural Guarantees:
  1. Strict Zero-Lookahead (`lookahead = 0`):
     - Candidate books, topologies, entry modes, exit profiles, stop multipliers, and regime filters are scored and
       selected strictly on `train` bars (`first 70%`) requiring `int(resolved_ts) <= train_end_ts`.
     - An explicit embargo/purge gap (`>= max_hold_bars` on deep series) separates `train_end_idx` from
       `holdout_start_idx`, and untouched blind `holdout` (`last ~30%`, `bar_ts >= holdout_start_ts`) gates promotion
       with realistic venue spread/fee costs inside barriers and pessimistic stop-first intrabar tie-breaking.
  2. 100% Domain Isolation & Healthy Winner Immunity:
     - `XAUUSD` routes exclusively through `GoldCellTrainer` (`gold_engine.py`, `GOLD_BANNED_FLAGS` enforced,
       `XAUUSD|5m` and `XAUUSD|10m` strictly locked).
     - Healthy cells (`n >= 12`, `WR >= 62.0%`, `PF >= 1.15` and not failing live-forward breakdown) are 100% immune.
  3. Three-Tier Outcome Ladder:
     - `GRADUATED_60_PLUS`: blind holdout `WR >= 60.0%`, `PF >= 1.15`, `net_r > 0`, `n >= holdout_min_n`, `train_wr >= 56.0%`.
     - `STEPPING_STONE_UPGRADE`: for `< 54%` cells when no `>= 60%` candidate exists yet; blind holdout
       `WR >= max(55.0%, current_wr + 6.0%)`, `PF >= 1.22`, `net_r > 0`, `n >= holdout_min_n`, `train_wr >= 54.0%`
       (stops bleeding immediately while keeping the cell active in the background retraining queue toward `60%+`).
     - `DEFENSIVE_SELECTIVE_SHIELD`: for `< 55%` noisy regimes without a valid upgrade; enables adaptive precision
       shield (`aplus_only = True`, strict confluence + post-SL cooldown, excluded from autonomous Test Simulation
       auto-entries) and re-tests automatically every 6 hours as new closed bars arrive.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger("quantum_edge.nova.per_cell_trainer")

SOURCE_V13 = "NOVA_V13_PER_CELL_BRAIN"

HOLDOUT_MIN_N_BY_TF: dict[str, int] = {
    "1m": 8,
    "5m": 8,
    "10m": 8,
    "15m": 8,
    "30m": 7,
    "1h": 7,
    "4h": 6,
}

# Deep training loader windows targeting 1800–3000 native uncoarsened closed bars per timeframe
DEEP_TRAINING_LOADER_SPEC: dict[str, tuple[str, int, int, int]] = {
    # tf -> (range_key, max_bars_fetch, min_target_bars, eval_cap_bars)
    "1m": ("4G", 6000, 1800, 3000),
    "5m": ("20G", 6500, 2000, 3000),
    "10m": ("40G", 6500, 2000, 3000),
    "15m": ("2A", 6500, 1800, 3000),
    "30m": ("3A", 5000, 1600, 2600),
    "1h": ("8A", 6000, 1600, 2600),
    "4h": ("2Y", 5000, 1200, 2400),
}

# Public IP-safe Turkish wrong-signal pathology lessons (ZERO indicator/parameter/formula tokens!)
FAILURE_LESSONS_TR: dict[str, str] = {
    "CHOP_BREAKOUT_TRAP": (
        "Yatay testere bölgesinde kırılım tuzağına yakalanma tespit edildi; geri çekilme ve sıkışma filtresi devreye alındı."
    ),
    "TIGHT_STOP_NOISE_SWEEP": (
        "Volatilite sıçramasında dar stop-loss likidite süpürmesi tespit edildi; nefes payı ve bariyer oranı genişletildi."
    ),
    "COUNTER_HTF_FLOW": (
        "Üst zaman dilimi ana akışına ters erken giriş tespit edildi; çoklu zaman dilimi yön uyumu zorunlu kılındı."
    ),
    "PAYOFF_ASYMMETRY_DRAG": (
        "Kâr al / zarar kes asimetrisi zayıflığı tespit edildi; çıkış ve kâr kilitleme profili yenilendi."
    ),
    "OVERTRADING_CLUSTERING": (
        "Ardışık sık sinyal yorgunluğu tespit edildi; stop sonrası soğuma ve tek-yön tek-işlem kuralı sıkılaştırıldı."
    ),
}

ACTION_TAKEN_TR: dict[str, dict[str, str]] = {
    "GRADUATED_60_PLUS": {
        "CHOP_BREAKOUT_TRAP": "Yatay Piyasa Kırılım Filtresi Sıkılaştırıldı ve Hücreye Özel Yeni Algoritma Terfi Ettirildi",
        "TIGHT_STOP_NOISE_SWEEP": "Likidite Süpürme Nefes Payı Genişletildi ve Doğrulanmış Hücre Algoritması Devreye Alındı",
        "COUNTER_HTF_FLOW": "Çoklu Katman Yön Uyumu Zorunlu Kılındı ve Hücreye Özel Algoritma Mezun Edildi",
        "PAYOFF_ASYMMETRY_DRAG": "Çoklu Katman Teyit ve Risk/Ödül Dengesi Yeniden Kalibre Edildi",
        "OVERTRADING_CLUSTERING": "Çift Uzman Uzlaşısı ve Stop Sonrası Soğuma Kuralı ile Yeni Hücre Modeli Terfi Ettirildi",
        "DEFAULT": "Hücreye Özel Bağımsız Sinyal ve Çıkış Algoritması Kör Testi Geçerek Devreye Alındı",
    },
    "STEPPING_STONE_UPGRADE": {
        "DEFAULT": "Kayıp Durdurucu Ara Sıçrama Algoritması Devreye Alındı (%60+ Hedefi İçin Öz-Eğitim Sürüyor)",
    },
    "DEFENSIVE_SELECTIVE_SHIELD": {
        "DEFAULT": "Gürültülü Rejim Nedeniyle Yüksek Seçici Keskin Nişancı Kalkanı Aktif Edildi (6 Saatte Bir Yeniden Test)",
    },
    "KEEP_CURRENT": {
        "DEFAULT": "Mevcut Hücre Modeli Kör Testte Adaylardan Daha Dayanıklı Bulundu; Yeni Mumlarla İzleniyor",
    },
    "IMMUNE_LOCKED": {
        "DEFAULT": "Yüksek İsabetli Sağlıklı Kazanan Hücre Dokunulmadan Korundu",
    },
}


def holdout_min_n_for_tf(nova_tf: str) -> int:
    return int(HOLDOUT_MIN_N_BY_TF.get(nova_tf, 8))


def public_action_taken_tr(outcome_tier: str, failure_code: str = "") -> str:
    tier_map = ACTION_TAKEN_TR.get(outcome_tier) or ACTION_TAKEN_TR["KEEP_CURRENT"]
    return tier_map.get(failure_code) or tier_map["DEFAULT"]


def diagnose_wrong_signals_pathology(
    signals: Sequence[dict[str, Any]],
    x: Optional[dict[str, np.ndarray]] = None,
    *,
    nova_tf: str = "15m",
) -> dict[str, Any]:
    """
    Analyzes recent resolved `SL_HIT` / `TP_HIT` signals of a discomforted cell and classifies the primary
    wrong-signal failure pathology (`failure_code` + IP-safe Turkish `lesson_tr`).
    """
    from app.nova.engine import TF_SEC_MAP

    resolved = [s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT")]
    recent = resolved[-24:] if len(resolved) > 24 else list(resolved)
    losses = [s for s in recent if s.get("outcome") == "SL_HIT" or float(s.get("realized_r", 0.0) or 0.0) <= 0]
    wins = [s for s in recent if s.get("outcome") == "TP_HIT" and float(s.get("realized_r", 0.0) or 0.0) > 0]

    if not losses:
        return {
            "failure_code": "CHOP_BREAKOUT_TRAP",
            "lesson_tr": FAILURE_LESSONS_TR["CHOP_BREAKOUT_TRAP"],
            "losses_analyzed": 0,
        }

    tf_sec = max(60, int(TF_SEC_MAP.get(nova_tf, 900)))
    votes: dict[str, float] = {
        "CHOP_BREAKOUT_TRAP": 0.5,
        "TIGHT_STOP_NOISE_SWEEP": 0.0,
        "COUNTER_HTF_FLOW": 0.0,
        "PAYOFF_ASYMMETRY_DRAG": 0.0,
        "OVERTRADING_CLUSTERING": 0.0,
    }

    # 1. Payoff asymmetry check: average win much smaller than average loss magnitude
    if wins and losses:
        avg_w = sum(float(s.get("realized_r", 0.0) or 0.0) for s in wins) / len(wins)
        avg_l = sum(abs(float(s.get("realized_r", -1.0) or -1.0)) for s in losses) / len(losses)
        if avg_l > 1e-6 and (avg_w / avg_l) < 0.72:
            votes["PAYOFF_ASYMMETRY_DRAG"] += 3.5

    # 2. Overtrading / rapid loss clustering check
    sorted_l = sorted(losses, key=lambda s: int(s.get("bar_ts") or 0))
    rapid_clusters = 0
    for idx in range(1, len(sorted_l)):
        dt_bars = (int(sorted_l[idx].get("bar_ts") or 0) - int(sorted_l[idx - 1].get("bar_ts") or 0)) / tf_sec
        if 0 <= dt_bars <= 4:
            rapid_clusters += 1
    if rapid_clusters >= max(2, len(losses) // 3):
        votes["OVERTRADING_CLUSTERING"] += 3.0

    # 3. Tight stop / wick sweep before stop-out (`mfe_before_sl_r >= 0.35` or `bars_held <= 2`)
    quick_sweeps = sum(
        1
        for s in losses
        if float(s.get("mfe_before_sl_r", s.get("mfe_r", 0.0)) or 0.0) >= 0.35
        or (0 < int(s.get("bars_held") or 0) <= 2)
    )
    if quick_sweeps >= max(2, int(0.38 * len(losses))):
        votes["TIGHT_STOP_NOISE_SWEEP"] += 3.2

    # 4. Counter-HTF flow & Chop breakout inspection at causal signal bar `bar_ts`
    ts_to_idx: dict[int, int] = {}
    if isinstance(x, dict) and "t" in x and "c" in x:
        t_arr = x["t"]
        ts_to_idx = {int(t_arr[i]): i for i in range(len(t_arr))}

    counter_htf_hits = 0
    chop_hits = 0
    for s in losses:
        b_ts = int(s.get("bar_ts") or 0)
        d_int = 1 if str(s.get("direction") or "BUY").upper() == "BUY" else -1
        if s.get("htf_aligned") is False:
            counter_htf_hits += 0.5
        bi = ts_to_idx.get(b_ts)
        if bi is not None and bi >= 25 and isinstance(x, dict):
            c_i = float(x["c"][bi])
            e200_i = float(x["ema200"][bi]) if "ema200" in x else c_i
            adx_i = float(np.nan_to_num(x["adx"][bi], nan=20.0)) if "adx" in x else 20.0
            if math.isfinite(e200_i) and ((d_int == 1 and c_i < e200_i) or (d_int == -1 and c_i > e200_i)):
                counter_htf_hits += 1.0
            c_win = np.asarray(x["c"][bi - 20 : bi + 1], dtype=np.float64)
            path = float(np.sum(np.abs(np.diff(c_win))))
            er = abs(float(c_win[-1] - c_win[0])) / max(path, 1e-12)
            if er < 0.24 or adx_i < 19.0:
                chop_hits += 1

    if counter_htf_hits >= max(2.0, 0.42 * len(losses)):
        votes["COUNTER_HTF_FLOW"] += 3.1
    if chop_hits >= max(2, int(0.40 * len(losses))):
        votes["CHOP_BREAKOUT_TRAP"] += 3.3

    best_code = max(votes.items(), key=lambda kv: kv[1])[0]
    return {
        "failure_code": best_code,
        "lesson_tr": FAILURE_LESSONS_TR[best_code],
        "losses_analyzed": len(losses),
    }


async def load_training_bars_for_cell(
    spec: Any,
    nova_tf: str,
    *,
    allow_network: bool = True,
    now_ts: Optional[float] = None,
) -> list[dict[str, Any]]:
    """
    Dedicated deep training loader (`1800` to `3000` native closed bars) for `(spec.symbol, nova_tf)`.
    Reads local cache first (`allow_network=False`), yields to foreground requests before any network fetch,
    and filters out unclosed or synthetic bars.
    """
    from app.market.history import load_deep_chart_history
    from app.nova.engine import NOVA_WARMUP_BARS, filter_strictly_closed_bars

    now = float(now_ts or time.time())
    range_key, max_fetch, min_target, eval_cap = DEEP_TRAINING_LOADER_SPEC.get(
        nova_tf, ("2A", 6000, 1800, 3000)
    )
    if str(spec.symbol).upper() == "XAUUSD" and nova_tf in ("1m", "5m", "10m", "15m"):
        range_key = "1H" if nova_tf == "1m" else "2A"
        max_fetch = 18000 if nova_tf in ("5m", "10m") else 8000

    local_closed: list[dict[str, Any]] = []
    try:
        hist_loc = await load_deep_chart_history(
            spec.symbol,
            timeframe=nova_tf,
            range_key=range_key,
            allow_network=False,
            include_warmup_bars=NOVA_WARMUP_BARS + 80,
            max_bars=max_fetch,
        )
        if hist_loc.get("effective_timeframe") in (None, nova_tf):
            raw_loc = hist_loc.get("_all_with_warmup") or (
                (hist_loc.get("warmup_candles") or []) + (hist_loc.get("candles") or [])
            )
            local_closed = [b for b in filter_strictly_closed_bars(raw_loc, nova_tf, now_ts=now) if not b.get("synthetic")]
    except Exception as exc:
        logger.debug("[V13-TRAINER] local bar load %s|%s: %s", spec.symbol, nova_tf, exc)

    if len(local_closed) >= min_target or not allow_network:
        return local_closed[-eval_cap:] if len(local_closed) > eval_cap else local_closed

    try:
        from app.nova.router import wait_for_foreground_idle

        await wait_for_foreground_idle()
    except Exception:
        pass

    try:
        hist_net = await load_deep_chart_history(
            spec.symbol,
            timeframe=nova_tf,
            range_key=range_key,
            allow_network=True,
            include_warmup_bars=NOVA_WARMUP_BARS + 80,
            max_bars=max_fetch,
        )
        if hist_net.get("effective_timeframe") in (None, nova_tf):
            raw_net = hist_net.get("_all_with_warmup") or (
                (hist_net.get("warmup_candles") or []) + (hist_net.get("candles") or [])
            )
            net_closed = [b for b in filter_strictly_closed_bars(raw_net, nova_tf, now_ts=now) if not b.get("synthetic")]
            if len(net_closed) > len(local_closed):
                return net_closed[-eval_cap:] if len(net_closed) > eval_cap else net_closed
    except Exception as exc:
        logger.debug("[V13-TRAINER] network bar load %s|%s: %s", spec.symbol, nova_tf, exc)

    return local_closed[-eval_cap:] if len(local_closed) > eval_cap else local_closed


def _candidate_families_for_non_gold(symbol: str, asset_class: str, nova_tf: str) -> list[tuple[str, str]]:
    from app.nova import unified_ai_core as U
    from app.nova.core_override import gate_modes

    cls = U.asset_class_of(symbol, asset_class)
    base_fams = list(U.CORE_POOLS.get(cls, U.CORE_POOLS["FOREX"]))
    if cls == "CRYPTO":
        try:
            from app.nova.crypto_engine import CRYPTO_TF_POOLS

            base_fams = list(dict.fromkeys(list(CRYPTO_TF_POOLS.get(nova_tf, ())) + base_fams))
        except Exception:
            pass
    pairs: list[tuple[str, str]] = []
    for fam in base_fams:
        for g in gate_modes(fam):
            pairs.append((fam, g))
    return list(dict.fromkeys(pairs))


def _build_topology_books(
    scored: dict[int, list[dict[str, Any]]],
    k_per_side: int,
    nova_tf: str,
) -> Optional[dict[str, list[dict[str, Any]]]]:
    """Builds orthogonal cluster-diversified books (`k_per_side` in `{1, 2, 3, 4}`, padded to >=2 leaders for bidirectional integrity when k>=2)."""
    from app.nova import unified_ai_core as U
    from app.nova.engine import STRICT_CLUSTER

    books: dict[str, list[dict[str, Any]]] = {}
    target_k = max(2, int(k_per_side))
    for d in (1, -1):
        used_clusters: set[str] = set()
        book: list[dict[str, Any]] = []
        ranked = sorted(scored.get(d, []), key=lambda z: (-float(z["score"]), -float(z["wr"])))
        for z in ranked:
            if z["wr"] < 46.0 or z["pf"] < 0.92:
                continue
            cl = STRICT_CLUSTER.get(z["family"], z["family"])
            if cl in used_clusters:
                continue
            used_clusters.add(cl)
            book.append({kk: z[kk] for kk in ("family", "gate", "sl_atr", "wr", "pf", "n", "name_tr")})
            if len(book) >= target_k:
                break
        if len(book) < 2:
            for z in ranked:
                if any(m["family"] == z["family"] for m in book):
                    continue
                if U.can_lead(z["family"], nova_tf):
                    book.append({kk: z[kk] for kk in ("family", "gate", "sl_atr", "wr", "pf", "n", "name_tr")})
                if len(book) >= 2:
                    break
        books[str(d)] = book
    if not books["1"] or not books["-1"]:
        return None
    if k_per_side == 1:
        # Single-specialist lead topology: keep top-1 lead active while retaining bidirectional book validity
        return {"1": books["1"][:1], "-1": books["-1"][:1]}
    return books


def train_cell_sync(
    bars: Sequence[dict[str, Any]],
    *,
    symbol: str,
    asset_class: str,
    nova_tf: str,
    decimals: int = 4,
    base_signals: Sequence[dict[str, Any]] = (),
    current_stats: Optional[dict[str, Any]] = None,
    failure_code: str = "",
    warmup: int = 210,
    time_budget_sec: float = 35.0,
) -> dict[str, Any]:
    """
    Causal Per-Cell Algorithm Synthesis (`70% train / embargo purge / 30% blind holdout`, `lookahead = 0`).
    Routes `XAUUSD` exclusively to `GoldCellTrainer` and synthesizes independent per-cell algorithms for all
    non-Gold cells (`Crypto`, `Forex`, `Indices`, `Commodities`, `Equities`, `XAGUSD`).
    """
    from app.nova import unified_ai_core as U
    from app.nova.core_override import _is_payoff_trap, _stats, is_healthy_winner_immune, score_members
    from app.nova.engine import TF_SEC_MAP
    from app.nova.gold_engine import GoldCellTrainer, is_gold
    from app.nova.self_healing import classify_regime
    from app.nova.simulator import TIMEFRAME_MAX_HOLD
    from app.quant import engine_lab as E

    t0 = time.time()
    clean_bars = [b for b in bars if isinstance(b, dict) and not b.get("synthetic")]
    cur_n = int((current_stats or {}).get("count", (current_stats or {}).get("resolved_count", 0)) or 0)
    cur_wr = float((current_stats or {}).get("win_rate_pct", (current_stats or {}).get("accuracy_pct", 0.0)) or 0.0)
    cur_pf = float((current_stats or {}).get("profit_factor", 0.0) or 0.0)

    # 1. Healthy Winner Immunity Check (`n >= 12, WR >= 62%, PF >= 1.15` or locked winners)
    if is_healthy_winner_immune(symbol, nova_tf, stats=current_stats):
        return {
            "promote": False,
            "outcome_tier": "IMMUNE_LOCKED",
            "failure_code": failure_code or "NONE",
            "wrong_signal_lesson_tr": "Sağlıklı yüksek isabetli hücre koruma altında tutuldu.",
            "action_taken_tr": public_action_taken_tr("IMMUNE_LOCKED"),
            "before_wr_pct": cur_wr,
            "after_wr_pct": cur_wr,
            "before_pf": cur_pf,
            "after_pf": cur_pf,
            "holdout_sample_n": cur_n,
            "lookahead_violations": 0,
            "reason_tr": f"{symbol} {nova_tf} sağlıklı kazanan hücre korundu.",
        }

    holdout_min_n = holdout_min_n_for_tf(nova_tf)
    if len(clean_bars) < warmup + 260:
        return {
            "promote": False,
            "outcome_tier": "INSUFFICIENT_BARS",
            "bars": len(clean_bars),
            "failure_code": failure_code or "CHOP_BREAKOUT_TRAP",
            "wrong_signal_lesson_tr": FAILURE_LESSONS_TR.get(failure_code, FAILURE_LESSONS_TR["CHOP_BREAKOUT_TRAP"]),
            "action_taken_tr": public_action_taken_tr("KEEP_CURRENT"),
            "before_wr_pct": cur_wr,
            "after_wr_pct": cur_wr,
            "before_pf": cur_pf,
            "after_pf": cur_pf,
            "holdout_sample_n": 0,
            "lookahead_violations": 0,
            "reason_tr": f"Eğitim için yeterli kapanmış mum yok ({len(clean_bars)}).",
        }

    x = E.indicators(clean_bars)
    diag = diagnose_wrong_signals_pathology(base_signals, x, nova_tf=nova_tf)
    eff_failure = failure_code or str(diag["failure_code"])
    lesson_tr = FAILURE_LESSONS_TR.get(eff_failure, str(diag["lesson_tr"]))

    # 2. Strict Domain Isolation: `XAUUSD` routes ONLY through `GoldCellTrainer`
    if is_gold(symbol):
        gold_res = GoldCellTrainer.train_gold_cell_sync(
            x,
            nova_tf=nova_tf,
            decimals=decimals,
            base_signals=base_signals,
            current_wr_pct=cur_wr,
            current_pf=cur_pf,
            failure_code=eff_failure,
            warmup=warmup,
            holdout_min_n=holdout_min_n,
            time_budget_sec=time_budget_sec,
        )
        h_st = gold_res.get("holdout") or {}
        tier_g = str(gold_res.get("outcome_tier") or "KEEP_CURRENT")
        after_wr_g = float(h_st.get("win_rate_pct") or cur_wr) if gold_res.get("promote") else cur_wr
        after_pf_g = float(h_st.get("profit_factor") or cur_pf) if gold_res.get("promote") else cur_pf
        return {
            **gold_res,
            "failure_code": eff_failure,
            "wrong_signal_lesson_tr": lesson_tr,
            "action_taken_tr": public_action_taken_tr(tier_g, eff_failure),
            "before_wr_pct": round(cur_wr, 1),
            "after_wr_pct": round(after_wr_g, 1),
            "delta_wr_pct": round(after_wr_g - cur_wr, 1),
            "before_pf": round(cur_pf, 2),
            "after_pf": round(after_pf_g, 2),
            "holdout_sample_n": int(h_st.get("count") or 0),
        }

    # 3. Non-Gold Per-Cell Synthesis (`Crypto`, `Forex`, `Indices`, `Commodities`, `Equities`, `XAGUSD`)
    n = len(x["c"])
    tf_sec = int(TF_SEC_MAP.get(nova_tf, 900))
    cls = U.asset_class_of(symbol, asset_class)
    if cls == "CRYPTO":
        try:
            from app.nova.crypto_engine import attach_crypto_flow

            attach_crypto_flow(x, clean_bars, symbol=symbol, tf_sec=tf_sec, btc_leader_timeline=None)
        except Exception:
            pass

    usable = n - warmup
    train_end_idx = warmup + int(0.70 * usable)
    max_hold_bars = int(TIMEFRAME_MAX_HOLD.get(nova_tf, 44))
    raw_holdout_span = n - train_end_idx
    # Enforce >= max_hold_bars embargo whenever deep series permits; bound cleanly on compact unit-test series
    eff_purge = max_hold_bars if raw_holdout_span >= (max_hold_bars + 60) else min(max_hold_bars, max(12, raw_holdout_span // 4))
    holdout_start_idx = min(n - 20, train_end_idx + eff_purge)
    train_end_ts = int(x["t"][train_end_idx])
    holdout_start_ts = int(x["t"][holdout_start_idx])
    mid_train_ts = int(x["t"][warmup + int(0.35 * usable)])

    # Detect regime strictly on TRAIN slice (`<= train_end_idx`, zero lookahead!)
    detected_regime = classify_regime(
        {"c": x["c"][:train_end_idx], "h": x["h"][:train_end_idx], "l": x["lo"][:train_end_idx]},
        train_end_idx,
    )[0]

    fams = _candidate_families_for_non_gold(symbol, asset_class, nova_tf)
    arrays = U.specialist_arrays(x, fams, nova_tf)

    base_hold = _stats(
        [
            float(s.get("realized_r", s.get("net_r", 0.0)) or 0.0)
            for s in base_signals
            if s.get("outcome") in ("TP_HIT", "SL_HIT") and int(s.get("bar_ts") or 0) >= holdout_start_ts
        ]
    )
    eff_cur_wr = cur_wr if cur_wr > 0 else float(base_hold.get("win_rate_pct") or 0.0)
    eff_cur_pf = cur_pf if cur_pf > 0 else float(base_hold.get("profit_factor") or 0.0)

    # Tailored search grids ordered by `(nova_tf, detected_regime, eff_failure)`
    if nova_tf in ("1m", "5m", "10m"):
        exit_grid = ("PRECISION_65_SCALP", "MEAN_REV_HARVEST", "PRECISION_BALANCED", "STRUCTURAL_RUNNER")
    elif nova_tf in ("15m", "30m"):
        exit_grid = ("PRECISION_BALANCED", "STRUCTURAL_RUNNER", "MEAN_REV_HARVEST", "PRECISION_65_SCALP")
    else:
        exit_grid = ("STRUCTURAL_RUNNER", "PRECISION_BALANCED", "MEAN_REV_HARVEST")

    if eff_failure == "PAYOFF_ASYMMETRY_DRAG":
        exit_grid = ("STRUCTURAL_RUNNER", "PRECISION_BALANCED") + tuple(
            e for e in exit_grid if e not in ("STRUCTURAL_RUNNER", "PRECISION_BALANCED")
        )
    elif detected_regime == "RANGE_CHOP":
        exit_grid = ("MEAN_REV_HARVEST", "PRECISION_65_SCALP") + tuple(
            e for e in exit_grid if e not in ("MEAN_REV_HARVEST", "PRECISION_65_SCALP")
        )

    entry_grid = (
        ("LIMIT_PULLBACK_STRICT", "BODY_CLOSE_STRICT")
        if (eff_failure in ("CHOP_BREAKOUT_TRAP", "TIGHT_STOP_NOISE_SWEEP") or detected_regime == "RANGE_CHOP")
        else ("BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT")
    )
    sl_mult_grid = (
        (1.20, 1.35, 1.05, 0.90)
        if eff_failure == "TIGHT_STOP_NOISE_SWEEP"
        else (1.05, 1.20, 0.90, 1.35)
    )

    # Council topologies: (k_book, min_votes, agree_window)
    # Single specialist (1,1,0), dual-confirm (2,2,1) / (3,2,1), and 3-specialist consensus (4,2,2) / (3,3,2)
    topology_grid: tuple[tuple[int, int, int], ...] = (
        ((3, 2, 1), (2, 2, 1), (4, 3, 2), (2, 1, 0), (1, 1, 0))
        if eff_failure in ("OVERTRADING_CLUSTERING", "CHOP_BREAKOUT_TRAP")
        else ((3, 1, 0), (3, 2, 1), (2, 2, 1), (1, 1, 0), (4, 3, 2))
    )

    filter_packs: list[dict[str, Any]] = [
        {
            "chop_er_min": 0.24 if (eff_failure == "CHOP_BREAKOUT_TRAP" or detected_regime == "RANGE_CHOP") else 0.0,
            "htf_ema_align": eff_failure == "COUNTER_HTF_FLOW",
            "rvol_min": 1.05 if cls == "CRYPTO" and nova_tf in ("1m", "5m", "10m") else 0.0,
            "cooldown_bars": 4 if nova_tf in ("1m", "5m") else 2,
        },
        {
            "chop_er_min": 0.22,
            "htf_ema_align": True,
            "rvol_min": 0.0,
            "cooldown_bars": 3,
        },
        {
            "chop_er_min": 0.0,
            "htf_ema_align": False,
            "rvol_min": 0.0,
            "cooldown_bars": 2,
        },
    ]

    scale_modes = ("NATURAL_STRUCTURAL", "LEGACY") if nova_tf in ("1m", "5m", "10m", "15m") else ("NATURAL_STRUCTURAL",)
    dev_shortlist: list[tuple[float, dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []

    for scale_m in scale_modes:
        if time.time() - t0 > time_budget_sec:
            break
        scored = score_members(
            x,
            arrays,
            symbol=symbol,
            asset_class=asset_class,
            tf=nova_tf,
            decimals=decimals,
            end_idx=train_end_idx,
            warmup=warmup,
            min_n=4,
            scale_mode=scale_m,
        )
        books_cache: dict[int, Optional[dict[str, list[dict[str, Any]]]]] = {
            k_sz: _build_topology_books(scored, k_sz, nova_tf) for k_sz in {t[0] for t in topology_grid}
        }
        for k_sz, min_v, ag_win in topology_grid:
            books = books_cache.get(k_sz)
            if books is None:
                continue
            for entry_m in entry_grid:
                for exit_ov in exit_grid[:3]:
                    for sl_m in sl_mult_grid[:3]:
                        for flt in filter_packs[:2]:
                            if time.time() - t0 > time_budget_sec:
                                break
                            if not os.environ.get("PYTEST_CURRENT_TEST"):
                                try:
                                    from app.nova.router import active_foreground_requests

                                    time.sleep(0.015 if active_foreground_requests() > 0 else 0.0015)
                                except Exception:
                                    time.sleep(0.0015)
                            core_base = {
                                "id": U.CORE_ID,
                                "books": books,
                                "min_agree": min_v,
                                "min_votes": min_v,
                                "agree_window": ag_win,
                                "session_gate": True,
                                "rvol_min": float(flt["rvol_min"]),
                                "chop_er_min": float(flt["chop_er_min"]),
                                "htf_ema_align": bool(flt["htf_ema_align"]),
                                "cooldown_bars": int(flt["cooldown_bars"]),
                                "p_min": 0.0,
                                "exit": exit_ov,
                                "entry": entry_m,
                                "entry_frac": 0.25 if entry_m == "LIMIT_PULLBACK_STRICT" else 0.0,
                                "sl_mult": float(sl_m),
                                "scale_mode": scale_m,
                                "one_open_per_side": True,
                                "prior_strength": 16,
                            }
                            cands = U.build_candidates(
                                x,
                                arrays,
                                core_base,
                                symbol=symbol,
                                asset_class=asset_class,
                                tf=nova_tf,
                                decimals=decimals,
                                warmup=warmup,
                            )
                            if not cands:
                                continue
                            meta = U._meta_probabilities(cands, x, tf_sec)
                            for p_thr in (0.0, 0.55, 0.60):
                                c_try = {**core_base, "p_min": p_thr}
                                taken = U.decide(
                                    [dict(c) for c in cands],
                                    c_try,
                                    x=x,
                                    tf_sec=tf_sec,
                                    meta_p=meta,
                                    symbol=symbol,
                                    cls=cls,
                                )
                                # STRICT ZERO-LOOKAHEAD: calibration trades MUST open AND resolve <= train_end_ts!
                                calib = [
                                    c
                                    for c in taken
                                    if int(c["bar_ts"]) < train_end_ts
                                    and c["sim"].get("resolved")
                                    and c["resolved_ts"] is not None
                                    and int(c["resolved_ts"]) <= train_end_ts
                                ]
                                st_tr = _stats([float(c["sim"]["net_r"]) for c in calib])
                                if (
                                    st_tr["count"] < max(10, holdout_min_n)
                                    or st_tr["win_rate_pct"] < 54.0
                                    or st_tr["net_r"] <= 0
                                    or _is_payoff_trap(st_tr)
                                ):
                                    continue

                                h1 = _stats([float(c["sim"]["net_r"]) for c in calib if int(c["bar_ts"]) < mid_train_ts])
                                h2 = _stats([float(c["sim"]["net_r"]) for c in calib if int(c["bar_ts"]) >= mid_train_ts])
                                both_halves_ok = h1["count"] >= 3 and h2["count"] >= 3 and h1["net_r"] >= 0 and h2["net_r"] >= 0
                                obj = (
                                    (st_tr["win_rate_pct"] - 50.0) / 8.0
                                    + st_tr["net_r"] / max(math.sqrt(st_tr["count"]), 1.0)
                                    + min(st_tr["profit_factor"], 3.5) * 0.35
                                    + (0.50 if both_halves_ok else 0.0)
                                )
                                dev_shortlist.append((obj, c_try, st_tr, taken))

                                # Directional Asymmetry Trial (train-only discovery, validated on blind holdout without sample starvation)
                                for side_only in (1, -1):
                                    side_calib = [c for c in calib if int(c["d"]) == side_only]
                                    if len(side_calib) < max(10, holdout_min_n + 2):
                                        continue
                                    st_side = _stats([float(c["sim"]["net_r"]) for c in side_calib])
                                    if (
                                        st_side["win_rate_pct"] >= st_tr["win_rate_pct"] + 5.0
                                        and st_side["win_rate_pct"] >= 58.0
                                        and st_side["net_r"] > 0
                                        and not _is_payoff_trap(st_side)
                                    ):
                                        c_asym = {**c_try, "allowed_sides": [side_only]}
                                        taken_side = [c for c in taken if int(c["d"]) == side_only]
                                        obj_s = (
                                            (st_side["win_rate_pct"] - 50.0) / 8.0
                                            + st_side["net_r"] / max(math.sqrt(st_side["count"]), 1.0)
                                            + min(st_side["profit_factor"], 3.5) * 0.30
                                        )
                                        dev_shortlist.append((obj_s, c_asym, st_side, taken_side))

    if not dev_shortlist:
        tier_none = "DEFENSIVE_SELECTIVE_SHIELD" if eff_cur_wr < 55.0 else "KEEP_CURRENT"
        return {
            "promote": False,
            "outcome_tier": tier_none,
            "failure_code": eff_failure,
            "wrong_signal_lesson_tr": lesson_tr,
            "action_taken_tr": public_action_taken_tr(tier_none, eff_failure),
            "before_wr_pct": round(eff_cur_wr, 1),
            "after_wr_pct": round(eff_cur_wr, 1),
            "delta_wr_pct": 0.0,
            "before_pf": round(eff_cur_pf, 2),
            "after_pf": round(eff_cur_pf, 2),
            "holdout_sample_n": int(base_hold.get("count") or 0),
            "holdout": {"count": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0},
            "holdout_base": base_hold,
            "holdout_start_ts": holdout_start_ts,
            "cut_ts": holdout_start_ts,
            "reason_tr": "Eğitim bölümünde pozitif ve kararlı aday bulunamadı.",
            "lookahead_violations": 0,
            "secs": round(time.time() - t0, 2),
        }

    # Evaluate ONLY top 4 structurally distinct DEV champions on untouched blind 30% holdout (`bar_ts >= holdout_start_ts`)
    dev_shortlist.sort(key=lambda z: -z[0])
    seen_topologies: set[tuple[Any, ...]] = set()
    top_dev: list[tuple[float, dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
    for item in dev_shortlist:
        c_cfg = item[1]
        sig_key = (
            c_cfg.get("min_votes"),
            c_cfg.get("entry"),
            c_cfg.get("exit"),
            tuple(c_cfg.get("allowed_sides") or (1, -1)),
            bool(c_cfg.get("htf_ema_align")),
        )
        if sig_key in seen_topologies:
            continue
        seen_topologies.add(sig_key)
        top_dev.append(item)
        if len(top_dev) >= 4:
            break

    best_graduated: Optional[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = None
    best_stepping: Optional[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = None
    best_any_hold: Optional[dict[str, Any]] = None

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
        if hold_st["count"] < holdout_min_n or hold_st["net_r"] <= 0 or _is_payoff_trap(hold_st):
            continue
        rank_val = hold_st["win_rate_pct"] + min(hold_st["profit_factor"], 4.0) * 5.0 + hold_st["net_r"]

        # Tier 1: GRADUATED_60_PLUS (`hold_wr >= 60.0%`, `PF >= 1.15`, `net_r > 0`, `n >= holdout_min_n`, `train_wr >= 56.0%`)
        if (
            hold_st["win_rate_pct"] >= 60.0
            and hold_st["profit_factor"] >= 1.15
            and calib_st["win_rate_pct"] >= 56.0
            and hold_st["win_rate_pct"] >= max(eff_cur_wr, float(base_hold.get("win_rate_pct") or 0.0) - 0.5)
        ):
            if best_graduated is None or rank_val > best_graduated[0]:
                best_graduated = (rank_val, cand_core, calib_st, hold_st)
        # Tier 2: STEPPING_STONE_UPGRADE (`current_wr < 54%`, `hold_wr >= max(55%, current_wr + 6%)`, `PF >= 1.22`, `train_wr >= 54%`)
        elif (
            eff_cur_wr < 54.0
            and hold_st["win_rate_pct"] >= max(55.0, eff_cur_wr + 6.0)
            and hold_st["profit_factor"] >= 1.22
            and calib_st["win_rate_pct"] >= 54.0
        ):
            if best_stepping is None or rank_val > best_stepping[0]:
                best_stepping = (rank_val, cand_core, calib_st, hold_st)

    if best_graduated is not None:
        _, win_core, cal_s, hld_s = best_graduated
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
            "detected_regime": detected_regime,
            "failure_code": eff_failure,
            "wrong_signal_lesson_tr": lesson_tr,
            "action_taken_tr": public_action_taken_tr("GRADUATED_60_PLUS", eff_failure),
            "before_wr_pct": round(eff_cur_wr, 1),
            "after_wr_pct": round(float(hld_s["win_rate_pct"]), 1),
            "delta_wr_pct": round(float(hld_s["win_rate_pct"]) - eff_cur_wr, 1),
            "before_pf": round(eff_cur_pf, 2),
            "after_pf": round(float(hld_s["profit_factor"]), 2),
            "holdout_sample_n": int(hld_s["count"]),
            "reason_tr": f"Kör test mezuniyeti (%{hld_s['win_rate_pct']} · PF {hld_s['profit_factor']} · net {hld_s['net_r']:+.2f}R · n={hld_s['count']})",
            "lookahead_violations": 0,
            "secs": round(time.time() - t0, 2),
        }

    if best_stepping is not None:
        _, win_core, cal_s, hld_s = best_stepping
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
            "detected_regime": detected_regime,
            "failure_code": eff_failure,
            "wrong_signal_lesson_tr": lesson_tr,
            "action_taken_tr": public_action_taken_tr("STEPPING_STONE_UPGRADE", eff_failure),
            "before_wr_pct": round(eff_cur_wr, 1),
            "after_wr_pct": round(float(hld_s["win_rate_pct"]), 1),
            "delta_wr_pct": round(float(hld_s["win_rate_pct"]) - eff_cur_wr, 1),
            "before_pf": round(eff_cur_pf, 2),
            "after_pf": round(float(hld_s["profit_factor"]), 2),
            "holdout_sample_n": int(hld_s["count"]),
            "reason_tr": f"Ara sıçrama terfisi (%{hld_s['win_rate_pct']} · PF {hld_s['profit_factor']} · n={hld_s['count']}); %60+ hedefi için kuyrukta",
            "lookahead_violations": 0,
            "secs": round(time.time() - t0, 2),
        }

    tier_out = "DEFENSIVE_SELECTIVE_SHIELD" if eff_cur_wr < 55.0 else "KEEP_CURRENT"
    h_fallback = best_any_hold or {"count": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0}
    return {
        "promote": False,
        "outcome_tier": tier_out,
        "detected_regime": detected_regime,
        "failure_code": eff_failure,
        "wrong_signal_lesson_tr": lesson_tr,
        "action_taken_tr": public_action_taken_tr(tier_out, eff_failure),
        "before_wr_pct": round(eff_cur_wr, 1),
        "after_wr_pct": round(eff_cur_wr, 1),
        "delta_wr_pct": 0.0,
        "before_pf": round(eff_cur_pf, 2),
        "after_pf": round(eff_cur_pf, 2),
        "holdout_sample_n": int(h_fallback.get("count") or 0),
        "holdout": h_fallback,
        "holdout_base": base_hold,
        "holdout_start_ts": holdout_start_ts,
        "cut_ts": holdout_start_ts,
        "reason_tr": "Kör test eşiği sağlanamadı; gürültü koruma kalkanı devrede.",
        "lookahead_violations": 0,
        "secs": round(time.time() - t0, 2),
    }


def apply_training_outcome_sync(
    symbol: str,
    nova_tf: str,
    train_res: dict[str, Any],
    *,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    """
    Persists the outcome of `train_cell_sync`:
      - `GRADUATED_60_PLUS` / `STEPPING_STONE_UPGRADE` -> activates per-cell override in `CoreOverrideStore`
        with `holdout_start_ts` (`calibration_cutoff_ts`) and fresh `override_fp`, and releases any shield.
      - `DEFENSIVE_SELECTIVE_SHIELD` -> activates adaptive precision shield (`aplus_only=True`,
        `exclude_from_sim=True`, `retest_after_ts = now + 6h`) in `GovernorStore`.
    """
    from app.nova.core_override import get_core_override_store
    from app.nova.daily_accuracy_governor import get_governor_store

    ts_int = int(now_ts or time.time())
    cell = f"{symbol}|{nova_tf}"
    tier = str(train_res.get("outcome_tier") or "KEEP_CURRENT")

    if train_res.get("promote") and isinstance(train_res.get("core"), dict):
        evidence = {
            "source": SOURCE_V13,
            "tier": "STEPPING_STONE" if tier == "STEPPING_STONE_UPGRADE" else "GRADUATED_60_PLUS",
            "outcome_tier": tier,
            "holdout_start_ts": int(train_res.get("holdout_start_ts") or train_res.get("cut_ts") or 0),
            "cut_ts": int(train_res.get("holdout_start_ts") or train_res.get("cut_ts") or 0),
            "calibration": train_res.get("calibration") or {},
            "holdout": train_res.get("holdout") or {},
            "holdout_base": train_res.get("holdout_base") or {},
            "failure_code": train_res.get("failure_code") or "",
            "trained_ts": ts_int,
        }
        act_meta = get_core_override_store().activate(cell, train_res["core"], evidence, ts=ts_int)
        get_governor_store().deactivate_precision_shield(cell)
        return {"applied": "CORE_OVERRIDE", **act_meta, "outcome_tier": tier}

    if tier == "DEFENSIVE_SELECTIVE_SHIELD":
        sh = get_governor_store().activate_precision_shield(
            cell,
            {
                "before_wr_pct": train_res.get("before_wr_pct", 0.0),
                "before_pf": train_res.get("before_pf", 0.0),
                "aplus_only": True,
                "exclude_from_sim": True,
                "retest_after_ts": ts_int + 6 * 3600,
            },
            ts=ts_int,
        )
        return {"applied": "DEFENSIVE_SELECTIVE_SHIELD", "tier": tier, "shield": sh}

    return {"applied": "NONE", "tier": tier}
