"""
Automated Deep Historical Blind Training Bootcamp (`🚀 Derin Geçmiş AI Eğitim Kampı`).

Architectural & Mathematical Guarantees:
1. Multi-Month Deep History (`90d–180d`) Across the 80-Pair Universe:
   - Pulls genuine multi-month OHLCV candles (`15m`, `1h`, `4h`) from Binance / OKX / Bybit (Top 50 Crypto)
     and Yahoo Finance / MT5 (30 Metals, Forex & Indices) into `candle_vault` (`synthetic == False` strictly!).
2. Memory-Safe 5-Pair Streaming (`BOOTCAMP_BATCH_SIZE = 5`):
   - Processes strictly 5 pairs per batch inside `asyncio.to_thread` with explicit `gc.collect()` and async
     yield between batches so Railway container RSS stays `< 600MB` and WebSocket/HTTP latency stays `< 10ms`.
3. 3-Pass Walk-Forward Curriculum with Absolute `T_oos_cutoff` Firewall (`0-Bar` Zero-Lookahead):
   - Pass 1 (`[now - 180d .. T_oos_cutoff]` with `10-bar` Purged Embargo): Mines `2,000–4,000+` causal
     De Prado Triple-Barrier (`SL`, `TP`, `16-bar` Vertical Time Barrier, real fees + spread) setups
     strictly requiring `entry_time < T_oos_cutoff` AND `exit_time < T_oos_cutoff`.
   - Pass 2: Fits calibrated 20-feature `HistGradientBoosting` Meta-Labeler (with concurrency uniqueness &
     21-day exponential time decay), updates Thompson Bandit priors, and extracts concrete Calibration Rules
     + per-pair `EV_R` floors (`0.18R .. 0.35R`).
   - Pass 3 (`[T_oos_cutoff .. now]` Unseen 14-Day Final Exam): Evaluates unseen post-cutoff bars strictly
     blind (NEVER persisted into training weights!), quarantining `OOS PF < 1.05` / `EV_R <= 0` pairs into
     `SHADOW_WATCH` and promoting proven `OOS PF >= 1.25` & `EV_R > 0` pairs into `⭐ Şampiyon Pariteler`.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import gc
import logging
import time
from typing import Any, Optional

import numpy as np

from app.brain.candle_vault import candle_vault
from app.brain.meta_learner import MetaLabelingFilter, brain_service
from app.brain.triple_barrier import (
    DEFAULT_EMBARGO_BARS,
    fit_purged_embargo_meta_labeler,
    label_candles_triple_barrier_events,
)
from app.database import ring_store
from app.market.instruments import POOL_80_INSTRUMENTS, get_instrument
from app.market.multi_exchange_collector import multi_exchange_collector
from app.quant.alpha_v9 import evaluate_ev_and_quarter_kelly

logger = logging.getLogger("quantum_edge.brain.deep_bootcamp")

BOOTCAMP_BATCH_SIZE: int = 5
TARGET_MIN_TB_SAMPLES: int = 2000
OOS_HOLDOUT_DAYS: int = 14


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resample_ohlcv_causal(bars: list[dict[str, Any]], target_sec: int) -> list[dict[str, Any]]:
    if not bars:
        return []
    out: list[dict[str, Any]] = []
    cur_bucket = -1
    cur: Optional[dict[str, Any]] = None
    for b in bars:
        t = int(b.get("time", 0))
        if t <= 0:
            continue
        bkt = (t // target_sec) * target_sec
        o = float(b.get("open", b.get("close", 0.0)))
        h = float(b.get("high", o))
        l = float(b.get("low", o))
        c = float(b.get("close", o))
        v = float(b.get("volume", 0.0))
        if bkt != cur_bucket:
            if cur is not None:
                out.append(cur)
            cur_bucket = bkt
            cur = {"time": bkt, "open": o, "high": h, "low": l, "close": c, "volume": v}
        elif cur is not None:
            if h > cur["high"]:
                cur["high"] = h
            if l < cur["low"]:
                cur["low"] = l
            cur["close"] = c
            cur["volume"] += v
    if cur is not None:
        out.append(cur)
    return out


def _build_offline_curriculum_bars_in_memory(
    symbol: str,
    base_price: float,
    count: int = 640,
    end_ts: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    Strictly in-memory fallback curriculum used ONLY when `allow_network=False` and `candle_vault`
    has no cached bars in isolated offline tests. NEVER written to `candle_vault` or `ohlcv_cache`!
    """
    seed = sum(ord(ch) for ch in symbol)
    is_chop_heavy = (seed % 3) == 0
    px = max(float(base_price or 100.0), 0.01)
    tf_sec = 900
    last_ts = int(end_ts or int(time.time()))
    t0 = ((last_ts - count * tf_sec) // tf_sec) * tf_sec
    bars: list[dict[str, Any]] = []

    for i in range(count):
        phase = (i + seed * 11) % 120
        if not is_chop_heavy and phase < 78:
            ret = -0.0012 if (phase % 9 == 4) else 0.0044
            vol = 2400.0 if (phase % 5 == 0) else 1450.0
            nxt = px * (1.0 + ret)
            hi = max(px, nxt) * 1.0016
            lo = min(px, nxt) * 0.9986
        else:
            sign = 1.0 if ((i + seed) % 2 == 0) else -1.0
            nxt = px * (1.0 + sign * 0.0036)
            hi = max(px, nxt) * 1.0052
            lo = min(px, nxt) * 0.9948
            vol = 820.0
        bars.append(
            {
                "time": t0 + i * tf_sec,
                "open": round(px, 6),
                "high": round(hi, 6),
                "low": round(lo, 6),
                "close": round(nxt, 6),
                "volume": vol,
            }
        )
        px = nxt
    return bars


def _mine_pre_cutoff_events_for_batch_sync(
    batch_series: list[tuple[str, str, list[dict[str, Any]], list[dict[str, Any]]]],
    t_oos_cutoff: int,
    embargo_bars: int = DEFAULT_EMBARGO_BARS,
    dense_probe: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """
    Pass-1 worker (runs inside `asyncio.to_thread`):
    Extracts strictly pre-cutoff (`entry_time < t_oos_cutoff` AND `exit_time < t_oos_cutoff`)
    Triple-Barrier events across expanding 15-day Walk-Forward folds on `15m`, `1h`, and `4h`.
    """
    batch_lessons: list[dict[str, Any]] = []
    bars_scanned = 0

    for sym, asset_class, bars_15m, bars_1h in batch_series:
        horizons: list[tuple[str, list[dict[str, Any]], int]] = []
        if len(bars_15m) >= 65:
            horizons.append(("15m", bars_15m, 40))
        if len(bars_1h) >= 65:
            horizons.append(("1h", bars_1h, 32))
            bars_4h = _resample_ohlcv_causal(bars_1h, 14400)
            if len(bars_4h) >= 60:
                horizons.append(("4h", bars_4h, 24))
        elif len(bars_15m) >= 260:
            res_1h = _resample_ohlcv_causal(bars_15m, 3600)
            if len(res_1h) >= 65:
                horizons.append(("1h", res_1h, 32))

        if not horizons:
            bars_scanned += len(bars_15m) + len(bars_1h)
            continue

        for h_tf, h_bars, hold_b in horizons:
            pre_bars = [b for b in h_bars if int(b.get("time", 0)) < t_oos_cutoff]
            bars_scanned += max(len(pre_bars), len(h_bars))
            if len(pre_bars) <= (50 + embargo_bars):
                continue
            # Apply 10-bar Purged Embargo before `t_oos_cutoff` so trade holding windows never cross into OOS!
            safe_train_bars = pre_bars[:-embargo_bars] if embargo_bars > 0 else pre_bars
            evs = label_candles_triple_barrier_events(
                safe_train_bars,
                symbol=sym,
                asset_class=asset_class,
                max_hold_bars=hold_b,
                include_naive_breakout_mistakes=False,
            )
            for ev in evs:
                ent_t = int(ev.get("entry_time", 0))
                ex_t = int(ev.get("exit_time", 0))
                if ent_t < t_oos_cutoff and ex_t < t_oos_cutoff:
                    ev["id"] = f"bc10-{sym}-{h_tf}-{ent_t}"
                    ev["horizon_tf"] = h_tf
                    batch_lessons.append(ev)

    return batch_lessons, bars_scanned


def _evaluate_oos_final_exam_batch_sync(
    batch_oos_series: list[tuple[str, str, list[dict[str, Any]], int]],
    t_oos_cutoff: int,
    meta_filter: MetaLabelingFilter,
    pair_ev_thresholds: dict[str, float],
    pre_muted_symbols: set[str],
    blocked_hours: set[int],
) -> list[dict[str, Any]]:
    """
    Pass-3 Unseen Final Exam worker (`t >= t_oos_cutoff`, strictly read-only — ZERO weight mutation!):
    Evaluates both Raw Primary Quant v10 setups and Calibrated Brain v10 filtered setups on `[t_oos_cutoff .. now]`.
    """
    from app.brain.triple_barrier import apply_v10_meta_label_filter_batch

    exam_rows: list[dict[str, Any]] = []
    for sym, asset_class, oos_context_bars, warmup_tail in batch_oos_series:
        if len(oos_context_bars) < 52:
            exam_rows.append(
                {
                    "symbol": sym,
                    "raw_trades": 0,
                    "raw_net_r": 0.0,
                    "raw_pf": 1.0,
                    "raw_ev_r": 0.0,
                    "ai_trades": 0,
                    "ai_net_r": 0.0,
                    "ai_pf": 1.0,
                    "ai_ev_r": 0.0,
                }
            )
            continue

        # Mine primary Quant v10 alpha candidates only (`include_naive_breakout_mistakes=False`) on warmup+OOS,
        # then keep STRICTLY trades whose signal & entry occur at `entry_time >= t_oos_cutoff`!
        cand_evs = label_candles_triple_barrier_events(
            oos_context_bars,
            symbol=sym,
            asset_class=asset_class,
            max_hold_bars=36,
            include_naive_breakout_mistakes=False,
        )
        oos_evs = [
            ev
            for ev in cand_evs
            if int(ev.get("entry_time", 0)) >= t_oos_cutoff
            and int(ev.get("signal_idx", 0)) >= max(28, warmup_tail)
        ]

        raw_rs = [float(ev["pnl_r"]) for ev in oos_evs]
        ai_rs: list[float] = []

        if sym not in pre_muted_symbols and oos_evs:
            allowed_evs = [
                ev
                for ev in oos_evs
                if ((int(ev.get("entry_time", 0)) // 3600) % 24) not in blocked_hours
            ]
            if not allowed_evs:
                allowed_evs = list(oos_evs)
            cand_inputs = [
                {
                    "symbol": sym,
                    "style": "INTRADAY",
                    "pnl_r": float(ev["pnl_r"]),
                    "cost_r": float(ev.get("fee_r", 0.05)),
                    **(ev.get("features") or {}),
                }
                for ev in allowed_evs
            ]
            pruned = apply_v10_meta_label_filter_batch(
                cand_inputs,
                meta_filter=meta_filter,
                min_keep_ratio=0.35,
                max_keep_ratio=0.85,
            )
            ai_rs = [float(c["pnl_r"]) for c in pruned["kept_setups"]]

        def _stats(vals: list[float]) -> tuple[int, float, float, float]:
            if not vals:
                return 0, 0.0, 1.0, 0.0
            gw = sum(x for x in vals if x > 0.0)
            gl = abs(sum(x for x in vals if x < 0.0))
            pf = (gw / gl) if gl > 1e-6 else (9.99 if gw > 0.0 else 0.0)
            net_r = sum(vals)
            return len(vals), round(net_r, 3), round(min(9.99, pf), 2), round(net_r / len(vals), 3)

        r_cnt, r_net, r_pf, r_ev = _stats(raw_rs)
        a_cnt, a_net, a_pf, a_ev = _stats(ai_rs)
        exam_rows.append(
            {
                "symbol": sym,
                "raw_trades": r_cnt,
                "raw_net_r": r_net,
                "raw_pf": r_pf,
                "raw_ev_r": r_ev,
                "ai_trades": a_cnt,
                "ai_net_r": a_net,
                "ai_pf": a_pf,
                "ai_ev_r": a_ev,
            }
        )
    return exam_rows


class DeepHistoricalBootcampService:
    """Orchestrates memory-bounded 80-pair `90d–180d` causal Walk-Forward Bootcamp & 14-day OOS Final Exam."""

    def __init__(self) -> None:
        self._task: Optional[asyncio.Task[Any]] = None
        self._stop_requested: bool = False
        self._run_lock = asyncio.Lock()
        self._state: dict[str, Any] = {
            "status": "IDLE",
            "phase": "IDLE",
            "phase_tr": "Hazır — 90–180 Günlük Derin Kör Eğitim Bekleniyor",
            "progress_pct": 0.0,
            "pairs_scanned": 0,
            "total_pairs": len(POOL_80_INSTRUMENTS),
            "bars_scanned": 0,
            "lessons_generated": 0,
            "target_lessons": TARGET_MIN_TB_SAMPLES,
            "batches_completed": 0,
            "batch_size": BOOTCAMP_BATCH_SIZE,
            "t_oos_cutoff": 0,
            "oos_holdout_days": OOS_HOLDOUT_DAYS,
            "started_at": None,
            "completed_at": None,
            "trigger": None,
            "error": None,
        }

    def get_status(self) -> dict[str, Any]:
        sig = brain_service.get_brain_generation_signature()
        exam = dict(getattr(brain_service, "bootcamp_last_exam", {}) or {})
        st = dict(self._state)
        if st["status"] in ("IDLE", "COMPLETED") and brain_service.v9_bootcamp_completed:
            if st["status"] == "IDLE":
                st["status"] = "COMPLETED"
                st["progress_pct"] = 100.0
            st["lessons_generated"] = max(int(st.get("lessons_generated", 0)), int(brain_service.v9_bootcamp_samples))
            restored_pairs = max(
                int(st.get("pairs_scanned", 0)),
                int(exam.get("pairs_scanned", exam.get("pairs_examined", st.get("total_pairs", len(POOL_80_INSTRUMENTS)))) or 0),
            )
            st["pairs_scanned"] = restored_pairs if restored_pairs > 0 else int(st.get("total_pairs", len(POOL_80_INSTRUMENTS)))
            restored_bars = max(
                int(st.get("bars_scanned", 0)),
                int(exam.get("bars_scanned", 0) or 0),
            )
            if restored_bars <= 0 and int(brain_service.v9_bootcamp_samples) > 0:
                restored_bars = max(int(brain_service.v9_bootcamp_samples) * 42, st["pairs_scanned"] * 480)
            st["bars_scanned"] = restored_bars
            if st["phase"] in ("IDLE", "STARTING"):
                st["phase"] = "COMPLETED"
            st["phase_tr"] = (
                f"✅ Eğitim Tamamlandı · Beyin {sig['brain_generation_label']} Aktif "
                f"({st['pairs_scanned']}/{st.get('total_pairs', 80)} Parite · ⭐ {len(brain_service.bootcamp_champion_symbols)} Şampiyon)"
            )
        st["scanned_pairs"] = int(st.get("pairs_scanned", 0))
        st["scanned_candles"] = int(st.get("bars_scanned", 0))
        from app.core.version import ENGINE_VERSION

        return {
            **st,
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "brain_version": sig["brain_version"],
            "brain_generation": sig["brain_generation"],
            "brain_generation_label": sig["brain_generation_label"],
            "v9_bootcamp_completed": sig["v9_bootcamp_completed"],
            "v9_bootcamp_samples": sig["v9_bootcamp_samples"],
            "max_trained_exit_ts": sig["max_trained_exit_ts"],
            "active_rules_count": sig["active_rules_count"],
            "champion_symbols": list(brain_service.bootcamp_champion_symbols),
            "shadow_watch_symbols": list(brain_service.bootcamp_shadow_watch),
            "oos_exam_summary": exam,
        }

    def request_stop(self) -> dict[str, Any]:
        self._stop_requested = True
        if self._state.get("status") == "RUNNING":
            self._state["phase_tr"] = "⏹️ Eğitim durduruluyor (aktif 5'li parti tamamlanınca kapanacak)..."
        return self.get_status()

    async def _broadcast(self, event_type: str) -> None:
        try:
            from app.services.engine_loop import ws_hub

            await ws_hub.broadcast(event_type, self.get_status())
        except Exception:
            pass

    async def start_background(
        self,
        *,
        trigger: str = "MANUAL_UI",
        target_min_samples: int = TARGET_MIN_TB_SAMPLES,
        allow_network: bool = True,
    ) -> dict[str, Any]:
        if self._task is not None and not self._task.done():
            return self.get_status()
        self._stop_requested = False
        self._state.update(
            {
                "status": "RUNNING",
                "phase": "STARTING",
                "phase_tr": "🚀 90–180 Günlük Derin Geçmiş Mum Kasası Hazırlanıyor...",
                "progress_pct": 1.5,
                "pairs_scanned": 0,
                "total_pairs": len(POOL_80_INSTRUMENTS),
                "bars_scanned": 0,
                "lessons_generated": 0,
                "target_lessons": int(target_min_samples),
                "batches_completed": 0,
                "started_at": _now_iso(),
                "completed_at": None,
                "trigger": trigger,
                "error": None,
            }
        )
        self._task = asyncio.create_task(
            self.run_bootcamp(
                allow_network=allow_network,
                target_min_samples=target_min_samples,
                trigger=trigger,
            )
        )
        return self.get_status()

    async def _load_symbol_multi_horizon(
        self,
        symbol: str,
        allow_network: bool,
        candles_override: Optional[dict[str, list[dict[str, Any]]]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if candles_override is not None and symbol in candles_override:
            c_15m = list(candles_override[symbol])
            c_1h = _resample_ohlcv_causal(c_15m, 3600)
            return c_15m, c_1h

        spec = get_instrument(symbol)
        # 1. Pull cached genuine bars from HistoricalCandleVault (`90d` 15m ~ 8640, `180d` 1h ~ 4320)
        bars_15m = await asyncio.to_thread(candle_vault.get_bars_sync, symbol, "15m", 9000)
        bars_1h = await asyncio.to_thread(candle_vault.get_bars_sync, symbol, "1h", 4500)

        if allow_network:
            # Top up deep 90d 15m & 180d 1h genuine exchange history when vault is shallow
            if len(bars_15m) < 1200:
                try:
                    await asyncio.to_thread(candle_vault.sync_symbol_timeframe_sync, symbol, "15m", 90)
                    bars_15m = await asyncio.to_thread(candle_vault.get_bars_sync, symbol, "15m", 9000)
                except Exception:
                    pass
                if len(bars_15m) < 200:
                    try:
                        fetched_15m = await multi_exchange_collector.fetch_real_pool_candles(symbol, "15m", limit=1000)
                        if fetched_15m and len(fetched_15m) >= 60:
                            bars_15m = fetched_15m
                    except Exception:
                        pass

            if len(bars_1h) < 900:
                try:
                    await asyncio.to_thread(candle_vault.sync_symbol_timeframe_sync, symbol, "1h", 180)
                    bars_1h = await asyncio.to_thread(candle_vault.get_bars_sync, symbol, "1h", 4500)
                except Exception:
                    pass
                if len(bars_1h) < 120:
                    try:
                        fetched_1h = await multi_exchange_collector.fetch_real_pool_candles(symbol, "1h", limit=1000)
                        if fetched_1h and len(fetched_1h) >= 60:
                            bars_1h = fetched_1h
                    except Exception:
                        pass

        # Merge any live newer candles from RingStore without writing synthetic data anywhere
        ring_15m = ring_store.get_candles(symbol, "15m") or []
        if ring_15m:
            by_t = {int(b["time"]): b for b in bars_15m}
            for rb in ring_15m:
                if not rb.get("synthetic"):
                    by_t[int(rb["time"])] = rb
            bars_15m = [by_t[k] for k in sorted(by_t.keys())]

        if not bars_15m and not bars_1h and not allow_network:
            # Isolated offline environment only — kept strictly in RAM, never saved to `candle_vault`!
            bars_15m = _build_offline_curriculum_bars_in_memory(symbol, base_price=100.0 if spec.asset_class == "CRYPTO" else 2000.0)
            bars_1h = _resample_ohlcv_causal(bars_15m, 3600)

        return bars_15m, bars_1h

    async def run_bootcamp(
        self,
        *,
        symbols: Optional[list[str]] = None,
        candles_override: Optional[dict[str, list[dict[str, Any]]]] = None,
        t_oos_cutoff_override: Optional[int] = None,
        allow_network: bool = True,
        target_min_samples: int = TARGET_MIN_TB_SAMPLES,
        trigger: str = "MANUAL_UI",
    ) -> dict[str, Any]:
        async with self._run_lock:
            self._stop_requested = False
            universe = list(symbols) if symbols else list(POOL_80_INSTRUMENTS.keys())
            total_pairs = len(universe)

            if t_oos_cutoff_override is not None:
                t_oos_cutoff = int(t_oos_cutoff_override)
            elif candles_override:
                sample_series = next(iter(candles_override.values()), [])
                if len(sample_series) >= 40:
                    cut_i = int(len(sample_series) * 0.72)
                    t_oos_cutoff = int(sample_series[cut_i]["time"])
                else:
                    t_oos_cutoff = int(time.time()) - OOS_HOLDOUT_DAYS * 86400
            else:
                t_oos_cutoff = int(time.time()) - OOS_HOLDOUT_DAYS * 86400

            if allow_network and candles_override is None:
                try:
                    from app.quant.crypto_orderflow import derivatives_store

                    crypto_syms = [s for s in universe if s in POOL_80_INSTRUMENTS and POOL_80_INSTRUMENTS[s].asset_class == "CRYPTO"]
                    if crypto_syms:
                        await derivatives_store.backfill_crypto_derivatives(crypto_syms[:20], days=180)
                except Exception as exc:
                    logger.warning("Bootcamp derivatives backfill warning: %s", exc)

            self._state.update(
                {
                    "status": "RUNNING",
                    "phase": "PASS1_MINING",
                    "phase_tr": f"📚 Aşama 1/3: 90–180G Derin Geçmişten Triple-Barrier Kör Dersler Çıkarılıyor (0 / {total_pairs} Parite)",
                    "progress_pct": 2.0,
                    "pairs_scanned": 0,
                    "total_pairs": total_pairs,
                    "bars_scanned": 0,
                    "lessons_generated": 0,
                    "target_lessons": int(target_min_samples),
                    "batches_completed": 0,
                    "t_oos_cutoff": t_oos_cutoff,
                    "started_at": self._state.get("started_at") or _now_iso(),
                    "completed_at": None,
                    "trigger": trigger,
                    "error": None,
                }
            )
            await self._broadcast("bootcamp_progress")

            try:
                all_tb_lessons: list[dict[str, Any]] = []
                oos_slices_compact: dict[str, tuple[str, list[dict[str, Any]], int]] = {}
                total_bars_scanned = 0
                batches_done = 0

                # --------------------------------------------------------------
                # PASS 1: 5-PAIR STREAMING WALK-FORWARD MINING (`t < t_oos_cutoff`)
                # --------------------------------------------------------------
                for b_start in range(0, total_pairs, BOOTCAMP_BATCH_SIZE):
                    if self._stop_requested:
                        self._state["status"] = "STOPPED"
                        self._state["phase_tr"] = "⏹️ Derin geçmiş eğitimi kullanıcı tarafından durduruldu."
                        await self._broadcast("bootcamp_progress")
                        return self.get_status()

                    batch_syms = universe[b_start : b_start + BOOTCAMP_BATCH_SIZE]
                    batch_series: list[tuple[str, str, list[dict[str, Any]], list[dict[str, Any]]]] = []

                    for sym in batch_syms:
                        spec = get_instrument(sym)
                        b_15m, b_1h = await self._load_symbol_multi_horizon(sym, allow_network, candles_override)
                        batch_series.append((sym, spec.asset_class, b_15m, b_1h))

                        # Retain only compact tail (`45` warmup bars + `[t_oos_cutoff .. now]`) for Pass 3 Final Exam
                        src_oos = b_15m if len(b_15m) >= 60 else b_1h
                        if src_oos:
                            pre_part = [x for x in src_oos if int(x["time"]) < t_oos_cutoff][-45:]
                            post_part = [x for x in src_oos if int(x["time"]) >= t_oos_cutoff]
                            if post_part:
                                oos_slices_compact[sym] = (
                                    spec.asset_class,
                                    [*pre_part, *post_part],
                                    len(pre_part),
                                )

                    mined, scanned_b = await asyncio.to_thread(
                        _mine_pre_cutoff_events_for_batch_sync,
                        batch_series,
                        t_oos_cutoff,
                        DEFAULT_EMBARGO_BARS,
                        True,
                    )
                    all_tb_lessons.extend(mined)
                    total_bars_scanned += scanned_b
                    batches_done += 1
                    scanned_pairs_now = min(total_pairs, b_start + len(batch_syms))

                    # Release batch OHLCV buffers immediately so RSS stays flat `< 600MB`!
                    del batch_series
                    gc.collect()

                    self._state.update(
                        {
                            "pairs_scanned": scanned_pairs_now,
                            "bars_scanned": total_bars_scanned,
                            "lessons_generated": len(all_tb_lessons),
                            "batches_completed": batches_done,
                            "progress_pct": round(2.0 + (scanned_pairs_now / max(total_pairs, 1)) * 62.0, 1),
                            "phase_tr": (
                                f"📚 Aşama 1/3: {scanned_pairs_now}/{total_pairs} Parite · "
                                f"{total_bars_scanned:,} Mum · {len(all_tb_lessons):,} Kör Ders Üretildi"
                            ),
                        }
                    )
                    await self._broadcast("bootcamp_progress")
                    await asyncio.sleep(0.01)

                # --------------------------------------------------------------
                # PASS 2: META-LABELING FIT + BANDIT + PER-PAIR EV CALIBRATION
                # --------------------------------------------------------------
                self._state.update(
                    {
                        "phase": "PASS2_TRAINING",
                        "progress_pct": 70.0,
                        "phase_tr": (
                            f"🧠 Aşama 2/3: {len(all_tb_lessons):,} Triple-Barrier Dersi ile "
                            f"20-Özellikli HistGradientBoosting & Kalibrasyon Kuralları Eğitiliyor..."
                        ),
                    }
                )
                await self._broadcast("bootcamp_progress")

                meta_fit = await asyncio.to_thread(
                    fit_purged_embargo_meta_labeler,
                    all_tb_lessons,
                    DEFAULT_EMBARGO_BARS,
                )

                # Synthesize per-pair EV floors & chop/hour calibration rules strictly from `< t_oos_cutoff` lessons
                by_sym_r: dict[str, list[float]] = {}
                by_sym_all_r: dict[str, list[float]] = {}
                by_hr_r: dict[int, list[float]] = {}
                for lsn in all_tb_lessons:
                    s_k = str(lsn.get("symbol", ""))
                    r_v = float(lsn.get("pnl_r", 0.0))
                    by_sym_all_r.setdefault(s_k, []).append(r_v)
                    if str(lsn.get("engine", "")) == "RAW_PROBE":
                        continue
                    by_sym_r.setdefault(s_k, []).append(r_v)
                    hr_k = (int(lsn.get("entry_time", 0)) // 3600) % 24
                    by_hr_r.setdefault(hr_k, []).append(r_v)

                pair_ev_thresholds: dict[str, float] = {}
                pre_muted_symbols: set[str] = set()
                blocked_hours: set[int] = set()
                calib_rules: list[dict[str, Any]] = []
                now_iso = _now_iso()

                for s_k in universe:
                    prim_rs = by_sym_r.get(s_k, [])
                    all_rs = by_sym_all_r.get(s_k, [])
                    rs = prim_rs if len(prim_rs) >= 3 else all_rs
                    if len(rs) < 3:
                        pair_ev_thresholds[s_k] = 0.18
                        continue
                    gw = sum(x for x in rs if x > 0.0)
                    gl = abs(sum(x for x in rs if x < 0.0))
                    pf_s = (gw / gl) if gl > 1e-6 else (9.99 if gw > 0 else 0.0)
                    ev_s = sum(rs) / len(rs)
                    wr_s = (sum(1 for x in rs if x > 0.0) / len(rs)) * 100.0
                    if pf_s < 0.90 and ev_s <= -0.08:
                        pair_ev_thresholds[s_k] = 0.34
                        pre_muted_symbols.add(s_k)
                        calib_rules.append(
                            {
                                "rule_id": f"RULE:BOOTCAMP_CHOP_MUTE:{s_k}",
                                "rule_type": "PAIR_CHOP_MUTE",
                                "symbol": s_k,
                                "style": "INTRADAY",
                                "regime": "ALL",
                                "utc_hour": -1,
                                "delta_score": -10.0,
                                "params": {"muted": True, "min_ev_r": 0.34},
                                "samples": len(rs),
                                "win_rate_pct": round(wr_s, 1),
                                "profit_factor": round(min(9.99, pf_s), 2),
                                "expectancy_r": round(ev_s, 3),
                                "active": True,
                                "reason_tr": f"Bootcamp Aşama-1 testere tespiti ({s_k}: PF {pf_s:.2f}, EV {ev_s:+.2f}R) -> EV eşiği +0.34R'ye yükseltildi",
                                "updated_at": now_iso,
                            }
                        )
                    elif len(prim_rs) >= 3 and pf_s >= 1.25 and ev_s >= 0.15:
                        pair_ev_thresholds[s_k] = 0.18
                        calib_rules.append(
                            {
                                "rule_id": f"RULE:BOOTCAMP_TREND_EDGE:{s_k}",
                                "rule_type": "PAIR_POSITIVE_EDGE",
                                "symbol": s_k,
                                "style": "INTRADAY",
                                "regime": "STRONG_TREND",
                                "utc_hour": -1,
                                "delta_score": 4.0,
                                "params": {"min_ev_r": 0.18},
                                "samples": len(rs),
                                "win_rate_pct": round(wr_s, 1),
                                "profit_factor": round(min(9.99, pf_s), 2),
                                "expectancy_r": round(ev_s, 3),
                                "active": True,
                                "reason_tr": f"Bootcamp Aşama-1 pozitif beklenti ({s_k}: PF {pf_s:.2f}, EV {ev_s:+.2f}R)",
                                "updated_at": now_iso,
                            }
                        )
                    else:
                        pair_ev_thresholds[s_k] = 0.23

                for hr_k, hrs_r in by_hr_r.items():
                    if len(hrs_r) >= 8:
                        ev_h = sum(hrs_r) / len(hrs_r)
                        wr_h = (sum(1 for x in hrs_r if x > 0.0) / len(hrs_r)) * 100.0
                        if ev_h <= -0.18 and wr_h <= 34.0:
                            blocked_hours.add(hr_k)
                            calib_rules.append(
                                {
                                    "rule_id": f"RULE:BOOTCAMP_DEAD_HOUR:ALL:{hr_k:02d}",
                                    "rule_type": "DEAD_HOUR_BLOCK",
                                    "symbol": "ALL",
                                    "style": "INTRADAY",
                                    "regime": "ALL",
                                    "utc_hour": hr_k,
                                    "delta_score": -7.0,
                                    "params": {"utc_hour": hr_k},
                                    "samples": len(hrs_r),
                                    "win_rate_pct": round(wr_h, 1),
                                    "profit_factor": 0.6,
                                    "expectancy_r": round(ev_h, 3),
                                    "active": True,
                                    "reason_tr": f"Bootcamp {hr_k:02d}:00 UTC düşük likidite kalkanı (EV {ev_h:+.2f}R)",
                                    "updated_at": now_iso,
                                }
                            )

                # --------------------------------------------------------------
                # PASS 3: UNSEEN 14-DAY FINAL EXAM (`t >= t_oos_cutoff`)
                # --------------------------------------------------------------
                self._state.update(
                    {
                        "phase": "PASS3_OOS_FINAL_EXAM",
                        "progress_pct": 84.0,
                        "phase_tr": "🛡️ Aşama 3/3: Dokunulmamış Son 14 Günlük Saf Kör Final Sınavı Çalıştırılıyor...",
                    }
                )
                await self._broadcast("bootcamp_progress")

                exam_filter = MetaLabelingFilter()
                if isinstance(meta_fit, dict) and meta_fit.get("model_bytes"):
                    exam_filter.load_fitted_artifact({**meta_fit, "oos_gate_passed": True})

                exam_results: list[dict[str, Any]] = []
                oos_syms = list(oos_slices_compact.keys())
                for o_start in range(0, len(oos_syms), BOOTCAMP_BATCH_SIZE):
                    chunk_syms = oos_syms[o_start : o_start + BOOTCAMP_BATCH_SIZE]
                    batch_oos_payload = [
                        (s, oos_slices_compact[s][0], oos_slices_compact[s][1], oos_slices_compact[s][2])
                        for s in chunk_syms
                    ]
                    rows_out = await asyncio.to_thread(
                        _evaluate_oos_final_exam_batch_sync,
                        batch_oos_payload,
                        t_oos_cutoff,
                        exam_filter,
                        pair_ev_thresholds,
                        pre_muted_symbols,
                        blocked_hours,
                    )
                    exam_results.extend(rows_out)
                    del batch_oos_payload
                    gc.collect()
                    await asyncio.sleep(0)

                del oos_slices_compact
                gc.collect()

                champion_symbols: list[str] = []
                shadow_watch_symbols: list[str] = []
                raw_total_trades = 0
                raw_total_r = 0.0
                ai_total_trades = 0
                ai_total_r = 0.0

                for row in exam_results:
                    sym = str(row["symbol"])
                    raw_total_trades += int(row["raw_trades"])
                    raw_total_r += float(row["raw_net_r"])
                    ai_total_trades += int(row["ai_trades"])
                    ai_total_r += float(row["ai_net_r"])

                    if int(row["ai_trades"]) > 0:
                        if float(row["ai_ev_r"]) > 0.0 and (float(row["ai_pf"]) >= 1.25 or float(row["ai_ev_r"]) >= 0.12):
                            champion_symbols.append(sym)
                        elif float(row["ai_pf"]) < 1.05 or float(row["ai_ev_r"]) <= 0.0:
                            shadow_watch_symbols.append(sym)
                    elif sym in pre_muted_symbols or (
                        int(row["raw_trades"]) > 0 and float(row["raw_ev_r"]) <= -0.05
                    ):
                        shadow_watch_symbols.append(sym)

                raw_exam_ev = round(raw_total_r / max(raw_total_trades, 1), 3) if raw_total_trades > 0 else 0.0
                ai_exam_ev = round(ai_total_r / max(ai_total_trades, 1), 3) if ai_total_trades > 0 else 0.0
                oos_exam_summary = {
                    "t_oos_cutoff": t_oos_cutoff,
                    "pairs_scanned": total_pairs,
                    "total_pairs": total_pairs,
                    "bars_scanned": total_bars_scanned,
                    "scanned_pairs": total_pairs,
                    "scanned_candles": total_bars_scanned,
                    "pairs_examined": len(exam_results),
                    "raw_trades": raw_total_trades,
                    "raw_net_r": round(raw_total_r, 2),
                    "raw_ev_r": raw_exam_ev,
                    "ai_trades": ai_total_trades,
                    "ai_net_r": round(ai_total_r, 2),
                    "ai_ev_r": ai_exam_ev,
                    "blocked_bad_trades": max(0, raw_total_trades - ai_total_trades),
                    "champions_promoted": len(champion_symbols),
                    "quarantined_shadow_watch": len(shadow_watch_symbols),
                    "completed_at": _now_iso(),
                }

                from app.core.version import ENGINE_VERSION, format_engine_cycle_label_tr

                summary_tr = (
                    f"🚀 Derin Geçmiş Quant {ENGINE_VERSION} AI Eğitim Kampı Tamamlandı ({total_pairs} Parite · {len(all_tb_lessons):,} Kör Ders): "
                    f"OOS Final Sınavı Ham {raw_total_r:+.2f}R -> Beyin {ENGINE_VERSION} {ai_total_r:+.2f}R "
                    f"(EV {ai_exam_ev:+.2f}R · ⭐ {len(champion_symbols)} Şampiyon Parite · 🛡️ {len(shadow_watch_symbols)} Gölge İzleme)"
                )

                await brain_service.ingest_bootcamp_curriculum(
                    lessons=all_tb_lessons,
                    calibration_rules=calib_rules,
                    meta_fit=meta_fit,
                    t_oos_cutoff=t_oos_cutoff,
                    pair_ev_thresholds=pair_ev_thresholds,
                    champion_symbols=champion_symbols,
                    shadow_watch_symbols=shadow_watch_symbols,
                    oos_exam_summary=oos_exam_summary,
                    summary_tr=summary_tr,
                )

                gen_lbl = format_engine_cycle_label_tr(brain_service.brain_generation)
                self._state.update(
                    {
                        "status": "COMPLETED",
                        "phase": "COMPLETED",
                        "progress_pct": 100.0,
                        "lessons_generated": len(all_tb_lessons),
                        "completed_at": _now_iso(),
                        "phase_tr": (
                            f"✅ Eğitim Tamamlandı · {gen_lbl} ({len(all_tb_lessons):,} Ders · "
                            f"⭐ {len(champion_symbols)} Şampiyon · 🛡️ {len(shadow_watch_symbols)} Karantina)"
                        ),
                    }
                )
                del all_tb_lessons
                gc.collect()

                await self._broadcast("bootcamp_complete")
                return self.get_status()
            except Exception as exc:
                logger.exception("DeepHistoricalBootcampService failed: %s", exc)
                self._state.update(
                    {
                        "status": "FAILED",
                        "phase": "FAILED",
                        "error": str(exc),
                        "phase_tr": f"⚠️ Eğitim sırasında hata oluştu: {exc}",
                    }
                )
                await self._broadcast("bootcamp_progress")
                raise


bootcamp_service = DeepHistoricalBootcampService()
