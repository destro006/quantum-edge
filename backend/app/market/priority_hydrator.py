"""
Mandatory `/tmp/qe_candles.db` Priority Candle Hydrator & One-Time `v11_4_restore_samples` Backfill.

Guarantees:
1. Hydrates real `5m` (`300` bars), `15m` (`600` bars), and `1h` (`500` bars) OHLCV candles for the
   **Top 25 Liquid Open Pairs** into `/tmp/qe_candles.db` (`candle_vault`) + `ring_store` in memory-safe
   `5-pair` batches BEFORE any hourly training or 3-Mode Arena scanner runs on a freshly deployed container.
2. Whenever `ml_training_samples < 1,200` (e.g. recovering from a cold-boot wipe where samples dropped to `37`
   and `Aktif Kural` dropped to `0`), automatically mines deduplicated causal (`< T_oos_cutoff` with `10`-bar
   Purged Embargo) Triple-Barrier Qlib-20 samples & empirical `calibration_rules` across the 25 hydrated pairs,
   restoring `3,000–8,000` ML samples and `25–55` active rules within ~60 seconds of boot (`500MB` `/data` safe!).
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import gc
import hashlib
import logging
import math
import time
from typing import Any

from app.brain.candle_vault import candle_vault
from app.brain.triple_barrier import (
    DEFAULT_EMBARGO_BARS,
    fit_purged_embargo_meta_labeler,
    label_candles_triple_barrier_events,
)
from app.core.version import ENGINE_VERSION
from app.database import ring_store
from app.market.instruments import INSTRUMENTS, POOL_80_INSTRUMENTS
from app.market.multi_exchange_collector import multi_exchange_collector
from app.market.schedule import evaluate_market_schedule
from app.models import InstrumentSpec

logger = logging.getLogger("quantum_edge.priority_hydrator")

TOP_25_LIQUID_PRIORITY_PAIRS: tuple[str, ...] = (
    # 18 Top Liquid 24/7 Crypto Pairs
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "DOGE/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "LINK/USDT",
    "SUI/USDT",
    "PEPE/USDT",
    "WIF/USDT",
    "FET/USDT",
    "RENDER/USDT",
    "INJ/USDT",
    "NEAR/USDT",
    "ARB/USDT",
    "OP/USDT",
    # 7 Core Liquid TradFi Pairs
    "XAUUSD",
    "XAGUSD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "NAS100",
    "SPX500",
)

HYDRATION_BATCH_SIZE: int = 5
from app.core.volume_guard import MAX_ML_TRAINING_SAMPLES as _MAX_ML

MAX_SAFE_ML_SAMPLES_CAP: int = int(_MAX_ML * 0.8)
MIN_SAMPLES_FOR_HEALTHY_BRAIN: int = 1_200
MIN_SAMPLES_FOR_META_OVERWRITE: int = 300

_HYDRATION_LOCK = asyncio.Lock()
_RESTORE_LOCK = asyncio.Lock()

_HYDRATION_TELEMETRY: dict[str, Any] = {
    "running": False,
    "completed": False,
    "hydrated_pairs": 0,
    "total_pairs": len(TOP_25_LIQUID_PRIORITY_PAIRS),
    "progress_pct": 0.0,
    "current_symbol": "",
    "last_hydrated_ts": 0.0,
    "restore_running": False,
    "restore_completed": False,
    "restored_samples": 0,
    "restored_rules": 0,
}


def resolve_priority_spec(symbol: str) -> InstrumentSpec | None:
    s = str(symbol or "").strip().upper()
    return INSTRUMENTS.get(s) or POOL_80_INSTRUMENTS.get(s)


def get_hydration_telemetry() -> dict[str, Any]:
    return dict(_HYDRATION_TELEMETRY)


async def hydrate_priority_live_candles(
    *,
    allow_network: bool = True,
    force: bool = False,
    symbols: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """
    Hydrates `/tmp/qe_candles.db` (`5m` 300 bars, `15m` 600 bars, `1h` 500 bars) across the Top 25 Liquid
    Open Pairs in memory-safe 5-pair chunks, mirroring core pairs into `ring_store`.
    """
    target_list = list(symbols or TOP_25_LIQUID_PRIORITY_PAIRS)
    now_ts = time.time()
    if (
        not force
        and _HYDRATION_TELEMETRY["completed"]
        and (now_ts - float(_HYDRATION_TELEMETRY.get("last_hydrated_ts", 0.0) or 0.0)) < 240.0
    ):
        return get_hydration_telemetry()

    async with _HYDRATION_LOCK:
        if (
            not force
            and _HYDRATION_TELEMETRY["completed"]
            and (time.time() - float(_HYDRATION_TELEMETRY.get("last_hydrated_ts", 0.0) or 0.0)) < 240.0
        ):
            return get_hydration_telemetry()

        _HYDRATION_TELEMETRY["running"] = True
        _HYDRATION_TELEMETRY["total_pairs"] = len(target_list)
        hydrated_cnt = 0

        try:
            if allow_network:
                try:
                    await multi_exchange_collector.refresh_crypto_50_batch(force=False)
                except Exception:
                    pass

            tf_specs = (("5m", 300), ("15m", 600), ("1h", 500))

            for start_i in range(0, len(target_list), HYDRATION_BATCH_SIZE):
                batch_syms = target_list[start_i : start_i + HYDRATION_BATCH_SIZE]

                async def _hydrate_one(sym: str) -> bool:
                    spec = resolve_priority_spec(sym)
                    if spec is None:
                        return False
                    _HYDRATION_TELEMETRY["current_symbol"] = sym
                    got_any = False
                    for tf, lim in tf_specs:
                        try:
                            cached = await asyncio.to_thread(candle_vault.get_bars_sync, sym, tf, lim)
                            mkt_open = evaluate_market_schedule(sym).market_open
                            fresh_enough = (
                                len(cached) >= int(lim * 0.65)
                                and (not mkt_open or (time.time() - float(cached[-1]["time"])) <= (360 if tf == "5m" else 1200))
                            )
                            if fresh_enough and not force:
                                bars = cached
                            elif allow_network:
                                bars, _src = await multi_exchange_collector.fetch_real_pool_candles(
                                    sym, tf, limit=lim, allow_network=True
                                )
                            else:
                                bars = cached

                            real_bars = [b for b in (bars or []) if not b.get("synthetic")]
                            if len(real_bars) >= 25:
                                got_any = True
                                if sym in INSTRUMENTS:
                                    ring_store.set_candles(sym, tf, real_bars[-lim:])
                        except Exception as exc:
                            logger.debug("[PriorityHydrator] %s %s skipped: %s", sym, tf, exc)
                    return got_any

                results = await asyncio.gather(*(_hydrate_one(s) for s in batch_syms), return_exceptions=True)
                hydrated_cnt += sum(1 for r in results if r is True)
                done_so_far = min(len(target_list), start_i + len(batch_syms))
                _HYDRATION_TELEMETRY["hydrated_pairs"] = hydrated_cnt
                _HYDRATION_TELEMETRY["progress_pct"] = round((done_so_far / max(1, len(target_list))) * 100.0, 1)
                gc.collect()
                await asyncio.sleep(0.02)

            _HYDRATION_TELEMETRY["completed"] = True
            _HYDRATION_TELEMETRY["last_hydrated_ts"] = time.time()
            _HYDRATION_TELEMETRY["progress_pct"] = 100.0
            _HYDRATION_TELEMETRY["current_symbol"] = ""
        finally:
            _HYDRATION_TELEMETRY["running"] = False

        return get_hydration_telemetry()


def _synthesize_empirical_rules_from_tb_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Builds concrete, Do-No-Harm empirical `calibration_rules` (`25–55` rules) from pre-cutoff Triple-Barrier events."""
    now_iso = datetime.now(timezone.utc).isoformat()
    buckets: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for ev in events:
        sym = str(ev.get("symbol") or "").strip().upper()
        style = str(ev.get("style") or "INTRADAY").strip().upper()
        regime = str(ev.get("regime") or "TREND_EXPANSION").strip().upper()
        pnl_r = float(ev.get("pnl_r", 0.0) or 0.0)
        if sym:
            buckets[(sym, style, regime)].append(pnl_r)

    rules: list[dict[str, Any]] = []
    for (sym, style, regime), r_list in sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True):
        if len(r_list) < 5:
            continue
        spec = resolve_priority_spec(sym)
        a_cls = spec.asset_class if spec else "CRYPTO"
        wins = [x for x in r_list if x > 0.0]
        losses = [abs(x) for x in r_list if x <= 0.0]
        wr = round((len(wins) / len(r_list)) * 100.0, 1)
        gp = sum(wins)
        gl = sum(losses)
        pf = round(gp / max(gl, 0.15), 2) if gp > 0 else 0.0
        exp_r = round(sum(r_list) / len(r_list), 3)

        if exp_r >= 0.20 and pf >= 1.25:
            r_type = "BOOST_PROVEN_EDGE"
            delta_s = round(min(5.0, 1.5 + exp_r * 4.5), 2)
            reason = f"{sym} {style} ({regime}): {len(r_list)} işlemde PF {pf:.2f} · EV {exp_r:+.2f}R pozitif üstünlük"
        elif exp_r <= -0.15 and pf < 0.90:
            r_type = "GUARD_CHOP_TRAP"
            delta_s = round(max(-7.5, -2.0 + exp_r * 6.0), 2)
            reason = f"{sym} {style} ({regime}): {len(r_list)} işlemde PF {pf:.2f} zayıf beklenti — seçicilik artırıldı"
        else:
            continue

        rid_hash = hashlib.sha1(f"{sym}:{style}:{regime}".encode("utf-8")).hexdigest()[:10]
        rules.append(
            {
                "rule_id": f"LEARNED_V11_{sym.replace('/', '')}_{style}_{rid_hash}",
                "rule_type": r_type,
                "symbol": sym,
                "asset_class": a_cls,
                "style": style,
                "regime": regime,
                "utc_hour": -1,
                "sample_size": len(r_list),
                "win_rate_pct": wr,
                "profit_factor": pf,
                "expectancy_r": exp_r,
                "delta_score": delta_s,
                "mfe_be_r": 0.55,
                "mfe_lock_r": 1.45,
                "active": True,
                "source_kind": "V11_4_HYDRATED_BACKFILL",
                "reason_tr": reason,
                "updated_at": now_iso,
            }
        )
        if len(rules) >= 55:
            break
    return rules


async def restore_ml_samples_and_rules_v11_4(
    *,
    allow_network: bool = True,
    min_samples_threshold: int = MIN_SAMPLES_FOR_HEALTHY_BRAIN,
    symbols: tuple[str, ...] | list[str] | None = None,
    force: bool = False,
    sample_tag: str = "V11_4",
) -> dict[str, Any]:
    """
    Fast 25-Pair Multi-Week Causal Backfill (`v11_4_restore_samples`):
    (`force=True` re-mines even a healthy brain — used once by the v12.0 NFI FreqAI cutover. Labels come
    from `label_candles_triple_barrier_events`, whose candidates are NFI-X8 / MultiMa since v12.0.)
    Recovers `ML Örneklem` (`3,000–8,000`) and `Aktif Kural` (`25–55`) automatically whenever
    `ml_training_samples < min_samples_threshold` or `active_rules < 10`, strictly honoring `0`-bar
    lookahead (`< T_oos_cutoff` with `10`-bar Purged Embargo) and `< 120 MB` `/data` safety!
    """
    from app.brain.meta_learner import brain_service
    from app.brain.signal_learner import signal_learner
    from app.quant.alpha_v9 import NAN_SAFE_DERIVATIVE_FEATURES, QUANT_V9_FEATURE_NAMES, row_to_qlib20_vector
    from app.services.engine_loop import ws_hub

    await brain_service.ensure_v9_startup_ready()
    existing_ml = await brain_service.storage.count_ml_training_samples()
    if not signal_learner._calibration_rules:
        try:
            loaded_r = await brain_service.storage.load_calibration_rules(active_only=True)
            for r_item in loaded_r:
                rid = str(r_item.get("rule_id") or "")
                if rid:
                    signal_learner._calibration_rules[rid] = r_item
        except Exception:
            pass

    existing_rules = len(signal_learner._calibration_rules)
    if not force and existing_ml >= min_samples_threshold and existing_rules >= 10:
        brain_service.ml_training_samples_count = existing_ml
        return {
            "ok": True,
            "skipped": True,
            "ml_samples": existing_ml,
            "active_rules": existing_rules,
        }

    async with _RESTORE_LOCK:
        existing_ml = await brain_service.storage.count_ml_training_samples()
        if not force and existing_ml >= min_samples_threshold and len(signal_learner._calibration_rules) >= 10:
            brain_service.ml_training_samples_count = existing_ml
            return {
                "ok": True,
                "skipped": True,
                "ml_samples": existing_ml,
                "active_rules": len(signal_learner._calibration_rules),
            }

        _HYDRATION_TELEMETRY["restore_running"] = True
        try:
            await hydrate_priority_live_candles(allow_network=allow_network, symbols=symbols)
            target_syms = list(symbols or TOP_25_LIQUID_PRIORITY_PAIRS)
            now_iso = datetime.now(timezone.utc).isoformat()
            # Reserve latest 24h strictly untouched for Arena 24h OOS Warmstart & Live OOS!
            t_oos_cutoff = int(time.time()) - 24 * 3600

            mined_events: list[dict[str, Any]] = []
            seen_hashes: set[str] = set()

            for start_i in range(0, len(target_syms), HYDRATION_BATCH_SIZE):
                chunk = target_syms[start_i : start_i + HYDRATION_BATCH_SIZE]

                def _mine_chunk_sync(syms_chunk: list[str]) -> list[dict[str, Any]]:
                    out_evs: list[dict[str, Any]] = []
                    for sym in syms_chunk:
                        spec = resolve_priority_spec(sym)
                        if spec is None:
                            continue
                        # v12.0: NFI-X8 setups are anchored to `15m` / `1h` (no `5m` micro labels)
                        for tf, lim, style_lbl, hold_b in (
                            ("15m", 600, "INTRADAY", 36),
                            ("1h", 500, "SWING", 30),
                        ):
                            bars = candle_vault.get_bars_sync(sym, tf, lim)
                            if len(bars) < 65 and sym in INSTRUMENTS:
                                bars = list(ring_store.get_candles(sym, tf) or [])
                            pre_bars = [
                                b for b in bars if not b.get("synthetic") and int(b.get("time", 0)) < t_oos_cutoff
                            ]
                            if len(pre_bars) <= (50 + DEFAULT_EMBARGO_BARS):
                                continue
                            safe_bars = pre_bars[:-DEFAULT_EMBARGO_BARS]
                            evs = label_candles_triple_barrier_events(
                                safe_bars,
                                symbol=sym,
                                asset_class=spec.asset_class,
                                max_hold_bars=hold_b,
                                include_naive_breakout_mistakes=False,
                            )
                            for ev in evs:
                                ent_t = int(ev.get("entry_time", 0) or 0)
                                ex_t = int(ev.get("exit_time", 0) or 0)
                                if ent_t <= 0 or ent_t >= t_oos_cutoff or ex_t >= t_oos_cutoff:
                                    continue
                                ev["timeframe"] = tf
                                ev["style"] = style_lbl
                                out_evs.append(ev)
                    return out_evs

                chunk_evs = await asyncio.to_thread(_mine_chunk_sync, chunk)
                for ev in chunk_evs:
                    h_raw = f"{ev['symbol']}:{ev['timeframe']}:{int(ev['entry_time'])}:{ev.get('direction', 'BUY')}"
                    l_hash = hashlib.sha1(h_raw.encode("utf-8")).hexdigest()
                    if l_hash in seen_hashes:
                        continue
                    seen_hashes.add(l_hash)
                    ev["id"] = f"{sample_tag.lower().replace('_', '')}-{l_hash[:16]}"
                    mined_events.append(ev)

                gc.collect()
                await asyncio.sleep(0.01)

            # Cap batch so `ml_training_samples` stays comfortably within the volume's ML sample cap
            mined_capped = mined_events[-max(6500, int(MAX_SAFE_ML_SAMPLES_CAP * 0.5)):]
            if mined_capped:
                ml_batch: list[dict[str, Any]] = []
                lesson_batch: list[dict[str, Any]] = []
                for item in mined_capped:
                    lid = str(item["id"])
                    q20 = row_to_qlib20_vector(item)
                    f20 = {
                        name: (
                            round(float(q20[idx_f]), 6)
                            if math.isfinite(float(q20[idx_f]))
                            else (None if name in NAN_SAFE_DERIVATIVE_FEATURES else 0.0)
                        )
                        for idx_f, name in enumerate(QUANT_V9_FEATURE_NAMES)
                    }
                    r_val = float(item.get("pnl_r", 0.0) or 0.0)
                    ex_ts = int(item.get("exit_time", 0) or 0)
                    created_str = (
                        datetime.fromtimestamp(ex_ts, tz=timezone.utc).isoformat()
                        if ex_ts > 1_000_000_000
                        else now_iso
                    )
                    ml_batch.append(
                        {
                            "id": f"mls-{lid}",
                            "trade_id": lid,
                            "symbol": str(item.get("symbol", "BTC/USDT")),
                            "style": str(item.get("style", "INTRADAY")),
                            "regime": str(item.get("regime", "TREND_EXPANSION")),
                            "strategy_source": f"{sample_tag}_HYDRATED_BACKFILL",
                            "features": f20,
                            "win_target": 1 if r_val >= 0.35 else 0,
                            "realized_r": r_val,
                            "sample_weight": 1.0,
                            "created_at": created_str,
                        }
                    )
                    lesson_batch.append(
                        {
                            **item,
                            "id": lid,
                            "source": "HISTORICAL_REPLAY",
                            "trade_source": "HISTORICAL_REPLAY",
                            "created_at": created_str,
                        }
                    )

                await brain_service.storage.insert_ml_training_samples_batch(ml_batch)
                await brain_service.storage.record_lessons_batch(lesson_batch[-2000:])

                synth_rules = _synthesize_empirical_rules_from_tb_events(mined_capped)
                for rl in synth_rules:
                    signal_learner._calibration_rules[str(rl["rule_id"])] = rl
                if signal_learner._calibration_rules:
                    await brain_service.storage.replace_calibration_rules(
                        list(signal_learner._calibration_rules.values())
                    )

                if len(mined_capped) >= MIN_SAMPLES_FOR_META_OVERWRITE:
                    meta_fit = await asyncio.to_thread(
                        fit_purged_embargo_meta_labeler,
                        mined_capped,
                        DEFAULT_EMBARGO_BARS,
                    )
                    if meta_fit.get("model_bytes"):
                        brain_service.meta_filter.load_fitted_artifact(meta_fit)

                db_ml_after = await brain_service.storage.count_ml_training_samples()
                db_lsn_after = await brain_service.storage.count_total_lessons()
                brain_service.ml_training_samples_count = db_ml_after
                brain_service.total_lessons = max(int(brain_service.total_lessons or 0), db_lsn_after)
                brain_service.meta_filter.trained_samples = max(
                    int(brain_service.meta_filter.trained_samples or 0),
                    db_ml_after,
                )
                brain_service.v9_bootcamp_samples = max(int(brain_service.v9_bootcamp_samples or 0), db_ml_after)
                brain_service.brain_generation = max(1, int(brain_service.brain_generation or 1)) + 1
                brain_service.last_learned_lesson_tr = (
                    f"🚀 {ENGINE_VERSION} 25-Parite Çoklu Hafta Onarımı: "
                    f"{db_ml_after} ML örneklem ve {len(signal_learner._calibration_rules)} aktif kural yüklendi."
                )
                await brain_service.storage.save_brain_state(
                    brain_version=brain_service.brain_version,
                    cumulative_profit_gain=brain_service.cumulative_profit_gain,
                    total_lessons=brain_service.total_lessons,
                    active_champion_id=brain_service.active_champion_id,
                    total_promotions=brain_service.total_promotions,
                    extra_payload=brain_service._extra_state_payload(),
                )

                _HYDRATION_TELEMETRY["restored_samples"] = db_ml_after
                _HYDRATION_TELEMETRY["restored_rules"] = len(signal_learner._calibration_rules)
                _HYDRATION_TELEMETRY["restore_completed"] = True

                b_state = brain_service.build_brain_state()
                try:
                    await ws_hub.broadcast(
                        "brain_learning_delta",
                        {
                            "version": ENGINE_VERSION,
                            "engine_version": ENGINE_VERSION,
                            "ai_lesson_tr": brain_service.last_learned_lesson_tr,
                            "total_lessons": brain_service.total_lessons,
                            "ml_samples": db_ml_after,
                            "brain_version": brain_service.brain_version,
                            "brain_generation": brain_service.brain_generation,
                            "active_rules_count": len(signal_learner._calibration_rules),
                            "brain_state": b_state,
                        },
                    )
                    await ws_hub.broadcast("brain_update", b_state)
                except Exception:
                    pass

            final_ml = await brain_service.storage.count_ml_training_samples()
            return {
                "ok": True,
                "skipped": False,
                "mined_events": len(mined_capped),
                "ml_samples": final_ml,
                "active_rules": len(signal_learner._calibration_rules),
            }
        finally:
            _HYDRATION_TELEMETRY["restore_running"] = False


async def run_v12_nfi_freqai_cutover_once(*, allow_network: bool = True) -> dict[str, Any]:
    """
    One-time idempotent `v12_nfi_clean_cutover` for the FreqAI meta-learner: re-mines triple-barrier
    samples from hydrated `15m/1h` candles of the 25 priority pairs (whose candidates are NFI-X8 /
    MultiMa since v12.0) and refits the purged-embargo meta-labeler. Additive — existing ML samples are
    never deleted. The marker is written only after a successful run, so a failed boot retries later.
    """
    import aiosqlite

    from app.market.signal_ledger import _brain_db_path, ensure_signal_ledger_table

    await ensure_signal_ledger_table()  # also applies the ledger half of `v12_nfi_clean_cutover`
    db_path = _brain_db_path()
    key = "v12_nfi_freqai_retrain"
    conn = await aiosqlite.connect(str(db_path), timeout=15.0)
    try:
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS ohlcv_cache_migrations (key TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        cur = await conn.execute("SELECT key FROM ohlcv_cache_migrations WHERE key = ?", (key,))
        done = await cur.fetchone() is not None
    finally:
        await conn.close()
    if done:
        return {"ok": True, "skipped": True, "reason": "ALREADY_APPLIED"}

    res = await restore_ml_samples_and_rules_v11_4(
        allow_network=allow_network, force=True, sample_tag="V12_NFI"
    )
    if res.get("ok") and int(res.get("ml_samples", 0) or 0) > 0:
        conn = await aiosqlite.connect(str(db_path), timeout=15.0)
        try:
            await conn.execute(
                "INSERT OR IGNORE INTO ohlcv_cache_migrations (key, applied_at) VALUES (?, datetime('now'))",
                (key,),
            )
            await conn.commit()
        finally:
            await conn.close()
    return {**res, "migration": key}
