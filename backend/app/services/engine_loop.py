"""Async background orchestrator: 1s ticks, strategy scanner, AI news loop, and WebSocket broadcast."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import time
from typing import Any

from fastapi import WebSocket

from app.ai.intelligence import ai_intelligence
from app.alerts.dispatcher import dispatch_signal_to_recipients, is_actionable_for_auto_whatsapp
from app.brain.meta_learner import brain_service
from app.database import get_db, get_setting, ring_store, set_setting
from app.execution.paper_broker import paper_broker
from app.market.feed import market_feed
from app.market.indicators import build_indicator_series, candles_to_df
from app.market.instruments import INSTRUMENTS, get_instrument
from app.utils.fast_json import dumps_str as fast_dumps_str
from app.models import (
    AlphaFilterConfig,
    AlphaOpportunity,
    AlphaScannerResponse,
    ManualOrderRequest,
    PairAnalysisResponse,
    SignalRecord,
    StyleSignalsResponse,
)
from app.services.perf_monitor import event_loop_monitor
from app.strategies.alpha_scorer import alpha_scorer, apply_preset_defaults
from app.strategies.confluence import _enforce_monotonic_levels, confluence_scorer
from app.strategies.registry import strategy_registry
from app.strategies.style_analyzers import (
    STYLE_TIMEFRAMES,
    intraday_analyzer,
    scalp_analyzer,
    sort_signals_strict,
    swing_analyzer,
)
from app.veteran.service import veteran_service

logger = logging.getLogger("quantum_edge.engine_loop")


def _apply_veteran_levels(spec: Any, strat: Any, eff_profile: Any) -> None:
    """Scale SL/TP by Veteran profile while preserving strict positive monotonic geometry."""
    if strat.direction in ("BUY", "SELL") and (eff_profile.sl_atr_mult != 1.0 or eff_profile.tp_ext_mult != 1.0):
        entry_mid = round((strat.entry_low + strat.entry_high) / 2.0, spec.decimals)
        base_risk = max(abs(entry_mid - strat.stop_loss), spec.pip_size)
        adj_risk = base_risk * eff_profile.sl_atr_mult
        tp1_dist = max(abs(strat.tp1 - entry_mid), adj_risk * 1.1)
        tp2_dist = max(abs(strat.tp2 - entry_mid) * eff_profile.tp_ext_mult, tp1_dist + spec.pip_size * 2)
        tp3_dist = max(abs(strat.tp3 - entry_mid) * eff_profile.tp_ext_mult, tp2_dist + spec.pip_size * 2)
        if strat.direction == "BUY":
            raw_sl = entry_mid - adj_risk
            raw_tp1 = entry_mid + tp1_dist
            raw_tp2 = entry_mid + tp2_dist
            raw_tp3 = entry_mid + tp3_dist
        else:
            raw_sl = entry_mid + adj_risk
            raw_tp1 = entry_mid - tp1_dist
            raw_tp2 = entry_mid - tp2_dist
            raw_tp3 = entry_mid - tp3_dist
        sl, tp1, tp2, tp3 = _enforce_monotonic_levels(
            spec, strat.direction, entry_mid, raw_sl, raw_tp1, raw_tp2, raw_tp3
        )
        strat.stop_loss = sl
        strat.tp1 = tp1
        strat.tp2 = tp2
        strat.tp3 = tp3
        strat.rr_ratio = round(abs(tp2 - entry_mid) / max(abs(entry_mid - sl), 1e-9), 2)


class WebSocketHub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def broadcast(self, event_type: str, data: Any) -> None:
        if not self.clients:
            return
        payload = fast_dumps_str(
            {
                "type": event_type,
                "server_ts_ms": int(time.time() * 1000),
                "data": data,
            }
        )
        clients = list(self.clients)
        results = await asyncio.gather(
            *(ws.send_text(payload) for ws in clients),
            return_exceptions=True,
        )
        for ws, res in zip(clients, results):
            if isinstance(res, BaseException):
                self.disconnect(ws)


ws_hub = WebSocketHub()


def _resolve_df_for_bars(symbol: str, tf: str, bars: list[dict[str, Any]]) -> Any:
    """Use O(1) cached DataFrame when `bars` matches `ring_store`, else convert mocked `bars` cleanly."""
    buf = ring_store.candles.get((symbol, tf))
    if (
        buf
        and len(buf) == len(bars)
        and bars
        and int(buf[-1]["time"]) == int(bars[-1]["time"])
        and float(buf[-1]["close"]) == float(bars[-1]["close"])
        and int(buf[0]["time"]) == int(bars[0]["time"])
    ):
        return ring_store.get_cached_df(symbol, tf)
    return candles_to_df(bars)


async def analyze_pair(
    symbol: str,
    timeframe: str = "15m",
    persist_if_qualified: bool = False,
    style: str | None = None,
    include_chart_data: bool = True,
) -> PairAnalysisResponse:
    from app.market.providers.base import normalize_timeframe

    spec = get_instrument(symbol)
    style_norm = style.upper() if style else None
    if style_norm not in ("SCALP", "INTRADAY", "SWING"):
        style_norm = None

    effective_tf = STYLE_TIMEFRAMES[style_norm] if style_norm else normalize_timeframe(timeframe, default="15m")
    tick = await market_feed.get_latest_tick(spec.symbol)
    from app.news.service import news_intel_service

    eff_style_for_news = (
        style_norm
        or (
            "SCALP"
            if effective_tf.lower() in ("1m", "5m", "10m")
            else ("SWING" if effective_tf.lower() in ("4h", "1d") else "INTRADAY")
        )
    )
    pair_news_intel = news_intel_service.get_cached_pair_intel_sync(
        spec.symbol,
        style=eff_style_for_news,
        live_price=tick.price,
    )
    ai_sent = float(pair_news_intel["sentiment"])
    ai_summary = str(pair_news_intel["summary_tr"])
    ai_provider = str(pair_news_intel["provider"])
    news_guard_active = bool(pair_news_intel["news_guard_active"])

    if style_norm == "SCALP":
        bars_5m, bars_15m, bars_1h = await asyncio.gather(
            market_feed.ensure_candles(spec.symbol, "5m"),
            market_feed.ensure_candles(spec.symbol, "15m"),
            market_feed.ensure_candles(spec.symbol, "1h"),
        )
        effective_tf = "5m"
        raw_bars: tuple[Any, ...] = ("SCALP", bars_5m, bars_15m, bars_1h)
    elif style_norm == "SWING":
        bars_4h = await market_feed.ensure_candles(spec.symbol, "4h")
        effective_tf = "4h"
        raw_bars = ("SWING", bars_4h)
    else:
        ltf_bars, htf_bars = await asyncio.gather(
            market_feed.ensure_candles(spec.symbol, effective_tf),
            market_feed.ensure_candles(spec.symbol, "4h"),
        )
        raw_bars = ("INTRADAY", ltf_bars, htf_bars)

    def _compute_sync() -> tuple[Any, SignalRecord, dict[str, Any]]:
        from app.quant.alpha_v9 import evaluate_quant_v9_entry
        from app.quant.crypto_orderflow import (
            build_forming_bar_candidate_preview,
            split_closed_vs_forming_candles,
        )

        if raw_bars[0] == "SCALP":
            closed_ltf_bars, forming_ltf_bar, sec_rem = split_closed_vs_forming_candles(raw_bars[1], "5m")
            eff_ltf_bars = closed_ltf_bars if len(closed_ltf_bars) >= 20 else raw_bars[1]
            df_ltf = _resolve_df_for_bars(spec.symbol, "5m", eff_ltf_bars)
            df_15m = _resolve_df_for_bars(spec.symbol, "15m", raw_bars[2])
            df_1h = _resolve_df_for_bars(spec.symbol, "1h", raw_bars[3])
            strat = scalp_analyzer.analyze(
                spec=spec,
                df_5m=df_ltf,
                df_15m=df_15m,
                df_1h=df_1h,
                tick=tick,
                news_guard_active=news_guard_active,
            )
            df_chart_full = _resolve_df_for_bars(spec.symbol, "5m", raw_bars[1])
        elif raw_bars[0] == "SWING":
            closed_ltf_bars, forming_ltf_bar, sec_rem = split_closed_vs_forming_candles(raw_bars[1], "4h")
            eff_ltf_bars = closed_ltf_bars if len(closed_ltf_bars) >= 20 else raw_bars[1]
            df_ltf = _resolve_df_for_bars(spec.symbol, "4h", eff_ltf_bars)
            strat = swing_analyzer.analyze(
                spec=spec,
                df_4h=df_ltf,
                tick=tick,
                ai_sentiment=ai_sent,
                news_guard_active=news_guard_active,
            )
            df_chart_full = _resolve_df_for_bars(spec.symbol, "4h", raw_bars[1])
        else:
            closed_ltf_bars, forming_ltf_bar, sec_rem = split_closed_vs_forming_candles(raw_bars[1], effective_tf)
            eff_ltf_bars = closed_ltf_bars if len(closed_ltf_bars) >= 20 else raw_bars[1]
            df_ltf = _resolve_df_for_bars(spec.symbol, effective_tf.lower(), eff_ltf_bars)
            df_htf = _resolve_df_for_bars(spec.symbol, "4h", raw_bars[2])
            strat = intraday_analyzer.analyze(
                spec=spec,
                df_15m=df_ltf,
                df_4h=df_htf,
                tick=tick,
                timeframe=effective_tf,
                news_guard_active=news_guard_active,
            )
            inferred_style = (
                style_norm
                or (
                    "SCALP"
                    if effective_tf.lower() in ("1m", "5m", "10m")
                    else ("SWING" if effective_tf.lower() in ("4h", "1d") else "INTRADAY")
                )
            )
            strat.style = inferred_style
            df_chart_full = _resolve_df_for_bars(spec.symbol, effective_tf.lower(), raw_bars[1])

        cand_preview = build_forming_bar_candidate_preview(
            forming_ltf_bar, closed_ltf_bars, spec, effective_tf, sec_rem
        )

        htf_aligned = "COUNTER" not in strat.htf_bias.upper() and strat.direction != "NEUTRAL"
        live_feats, active_regime = brain_service.extract_live_features(
            spec=spec,
            style=strat.style,
            df_ltf=df_ltf,
            tick=tick,
            ai_sentiment=ai_sent,
            htf_aligned=htf_aligned,
            direction=strat.direction,
        )
        ml_prob = brain_service.meta_filter.predict_prob(live_feats)
        vet_profile = veteran_service.get_profile(spec.symbol, strat.style)
        has_champ = brain_service.has_regime_champion(spec.symbol, strat.style, active_regime)
        regime_profile = brain_service.get_regime_profile(spec.symbol, strat.style, active_regime)
        # Shadow-promoted Regime Champion ALWAYS overrides short-term Veteran profile
        eff_profile = regime_profile if has_champ else vet_profile
        _apply_veteran_levels(spec, strat, eff_profile)

        strat.engine_metrics = {
            **strat.engine_metrics,
            "veteran_version": eff_profile.version,
            "veteran_sl_mult": eff_profile.sl_atr_mult,
            "veteran_tp_ext_mult": eff_profile.tp_ext_mult,
            "veteran_trailing": eff_profile.trailing_enabled,
            "veteran_blacklisted_hours": eff_profile.blacklisted_utc_hours,
            "ml_win_prob": ml_prob,
            "active_regime": active_regime,
            "live_features": {**live_feats, "active_regime": active_regime},
        }

        signal = confluence_scorer.evaluate(
            spec=spec,
            strategy=strat,
            tick=tick,
            ai_sentiment=ai_sent,
            ai_summary=ai_summary,
            ai_provider=ai_provider,
            news_guard_active=news_guard_active,
            veteran_profile=eff_profile,
            ml_win_prob=ml_prob,
            active_regime=active_regime,
            pair_tier=brain_service.pruner.tier_for(spec.symbol),
        )
        top_cat = pair_news_intel.get("top_catalyst") or {}
        q9_check = evaluate_quant_v9_entry(
            spec=spec,
            live_price=float(tick.price),
            spread_pips=float(tick.spread_pips),
            bars=raw_bars[1],
            base_signal=signal if signal.direction in ("BUY", "SELL") else None,
            style=strat.style,
            timeframe=effective_tf,
            allow_cold_bars_signal=True,
        )
        from app.core.version import ENGINE_VERSION

        if signal.direction in ("BUY", "SELL") and len(closed_ltf_bars) >= 24 and not q9_check.get("approved"):
            veto_txt = str(q9_check.get("skip_reason_tr") or f"Quant {ENGINE_VERSION} Orderflow/SMC filtresi aktif")
            signal = signal.model_copy(
                update={
                    "direction": "NEUTRAL",
                    "status": "MONITORING",
                    "can_execute": False,
                    "block_reason": veto_txt,
                    "reasoning": veto_txt,
                }
            )
        elif q9_check.get("approved") and len(closed_ltf_bars) >= 24 and signal.direction == "NEUTRAL":
            q_dir = str(q9_check.get("direction", "NEUTRAL")).upper()
            if q_dir in ("BUY", "SELL"):
                entry_q = float(q9_check.get("entry_price", tick.price))
                half_band = max(float(q9_check.get("atr_val", entry_q * 0.001)) * 0.08, spec.pip_size)
                signal = signal.model_copy(
                    update={
                        "direction": q_dir,
                        "status": "QUALIFIED",
                        "can_execute": True,
                        "confidence": int(round(float(q9_check.get("confluence_score", 72.0)))),
                        "entry_low": round(entry_q - half_band, spec.decimals),
                        "entry_high": round(entry_q + half_band, spec.decimals),
                        "stop_loss": float(q9_check.get("stop_loss", signal.stop_loss)),
                        "tp1": float(q9_check.get("tp1", signal.tp1)),
                        "tp2": float(q9_check.get("tp2", signal.tp2)),
                        "rr_ratio": float(q9_check.get("net_rr", signal.rr_ratio)),
                        "expected_value_r": float(q9_check.get("expected_value_r", 0.24)),
                        "kelly_mult": float(q9_check.get("kelly_mult", 1.0)),
                        "quant_regime": str(q9_check.get("quant_regime", signal.quant_regime)),
                        "quant_regime_tr": str(q9_check.get("quant_regime_tr", signal.quant_regime_tr)),
                        "hurst_proxy": float(q9_check.get("hurst_proxy", signal.hurst_proxy)),
                        "kaufman_er": float(q9_check.get("kaufman_er", signal.kaufman_er)),
                        "meta_prob_pct": float(q9_check.get("ml_prob_pct", signal.meta_prob_pct)),
                        "block_reason": None,
                        "reasoning": str(q9_check.get("expert_commentary_tr") or signal.reasoning),
                    }
                )
        elif q9_check.get("approved") and signal.direction in ("BUY", "SELL"):
            signal = signal.model_copy(
                update={
                    "expected_value_r": float(q9_check.get("expected_value_r", 0.22)),
                    "kelly_mult": float(q9_check.get("kelly_mult", 1.0)),
                    "quant_regime": str(q9_check.get("quant_regime", signal.quant_regime)),
                    "quant_regime_tr": str(q9_check.get("quant_regime_tr", signal.quant_regime_tr)),
                    "hurst_proxy": float(q9_check.get("hurst_proxy", signal.hurst_proxy)),
                    "kaufman_er": float(q9_check.get("kaufman_er", signal.kaufman_er)),
                    "meta_prob_pct": float(q9_check.get("ml_prob_pct", signal.meta_prob_pct)),
                }
            )

        if signal.direction in ("BUY", "SELL") and signal.status == "QUALIFIED":
            exp_comm = {
                "verdict": "ONAYLI_AL" if signal.direction == "BUY" else "ONAYLI_SAT",
                "badge_tr": "🟢 ONAYLI AL" if signal.direction == "BUY" else "🔴 ONAYLI SAT",
                "reason_tr": str(q9_check.get("expert_commentary_tr") or signal.reasoning),
            }
        elif cand_preview is not None:
            exp_comm = {
                "verdict": "PUSUDA_BEKLE",
                "badge_tr": "⏳ PUSUDA BEKLE — Mum Kapanışı Bekleniyor",
                "reason_tr": str(cand_preview["reason_tr"]),
            }
        else:
            exp_comm = {
                "verdict": "PUSUDA_BEKLE",
                "badge_tr": "⏳ PUSUDA BEKLE — Orta Bant / Teyit Bekleniyor",
                "reason_tr": str(q9_check.get("skip_reason_tr") or signal.block_reason or signal.reasoning),
            }

        strat.engine_metrics = {
            **strat.engine_metrics,
            "engine_version": ENGINE_VERSION,
            "candidate_preview": cand_preview,
            "expert_commentary": exp_comm,
            "closed_bar_ts": int(closed_ltf_bars[-1]["time"]) if closed_ltf_bars else 0,
        }

        signal = signal.model_copy(
            update={
                "shockwave_active": bool(pair_news_intel.get("shockwave_active", False)),
                "shockwave_note_tr": str(pair_news_intel.get("shockwave_note_tr") or ""),
                "priced_in_warning": bool(pair_news_intel.get("priced_in", False)),
                "priced_in_note_tr": str(pair_news_intel.get("priced_in_note_tr") or ""),
                "top_news_catalyst_tr": str(top_cat.get("title_tr") or ""),
                "causal_chain_tr": str(pair_news_intel.get("causal_chain_tr") or ""),
                "news_source_type": str(pair_news_intel.get("source_type") or ""),
            }
        )
        indicators = build_indicator_series(df_chart_full, spec.decimals) if include_chart_data else {}
        return strat, signal, indicators

    strat, signal, indicators = await asyncio.to_thread(_compute_sync)

    if persist_if_qualified:
        await save_signal(signal)

    candles = await market_feed.get_candles(spec.symbol, effective_tf) if include_chart_data else []

    return PairAnalysisResponse(
        symbol=spec.symbol,
        timeframe=effective_tf,
        tick=tick,
        candles=candles,
        indicators=indicators,
        zones=strat.zones,
        price_lines=strat.price_lines,
        markers=strat.markers,
        signal=signal,
        engine_metrics=strat.engine_metrics,
    )


_ORIGINAL_ANALYZE_PAIR = analyze_pair

# (symbol, style) -> (state_fingerprint_tuple, PairAnalysisResponse)
_fast_batch_eval_cache: dict[tuple[str, str], tuple[tuple[Any, ...], PairAnalysisResponse]] = {}
# (symbol, style) -> (closed_bar_sig, cached_strat_and_feats_dict)
_incremental_style_cache: dict[tuple[str, str], tuple[tuple[Any, ...], dict[str, Any]]] = {}


def clear_fast_signal_caches() -> None:
    _fast_batch_eval_cache.clear()
    _incremental_style_cache.clear()


def evaluate_styles_batch_sync(
    styles: tuple[str, ...],
) -> dict[tuple[str, str], PairAnalysisResponse | BaseException]:
    """
    Ultra-low-latency synchronous batch evaluator for up to 51 `(symbol, style)` signals:
      - Strictly 0 network calls, 0 LLM calls, and 0 SQLite queries (100% pure RAM)
      - Reuses shared `ring_store.get_cached_df(sym, tf)` across SCALP / INTRADAY / SWING
      - Incremental intra-bar updates when historical closed bars `[:-1]` are unchanged
      - Executes `brain_service.meta_filter.predict_prob_batch(...)` in ONE contiguous float32 batch!
    """
    from app.market.providers.base import MIN_HISTORY_BARS
    from app.news.service import news_intel_service

    now_utc_hour = datetime.now(timezone.utc).hour
    news_ver = news_intel_service.intel_version
    brain_ver = brain_service.brain_version

    # 1. Pre-load shared DataFrames & ticks once per symbol
    ticks_by_sym: dict[str, Any] = {}
    dfs_by_key: dict[tuple[str, str], Any] = {}
    needed_tfs: set[str] = set()
    if "SCALP" in styles:
        needed_tfs.update(("5m", "15m", "1h"))
    if "INTRADAY" in styles:
        needed_tfs.update(("15m", "4h"))
    if "SWING" in styles:
        needed_tfs.add("4h")

    for sym in INSTRUMENTS:
        try:
            ticks_by_sym[sym] = market_feed._tick(sym)
        except Exception as exc:
            ticks_by_sym[sym] = exc
            continue
        for tf in needed_tfs:
            buf = ring_store.candles.get((sym, tf))
            if buf and len(buf) >= MIN_HISTORY_BARS:
                dfs_by_key[(sym, tf)] = ring_store.get_cached_df(sym, tf)

    out: dict[tuple[str, str], PairAnalysisResponse | BaseException] = {}
    pending_items: list[dict[str, Any]] = []
    batch_features: list[dict[str, Any]] = []
    batch_bar_ts: list[int] = []

    for st in styles:
        eff_tf = STYLE_TIMEFRAMES[st]
        for sym, spec in INSTRUMENTS.items():
            key = (sym, st)
            tk_or_err = ticks_by_sym.get(sym)
            if isinstance(tk_or_err, BaseException) or tk_or_err is None:
                out[key] = tk_or_err or RuntimeError(f"No tick for {sym}")
                continue
            tick = tk_or_err

            if st == "SCALP":
                df_5m = dfs_by_key.get((sym, "5m"))
                df_15m = dfs_by_key.get((sym, "15m"))
                df_1h = dfs_by_key.get((sym, "1h"))
                if df_5m is None or df_15m is None or df_1h is None:
                    out[key] = RuntimeError(f"Missing scalp history for {sym}")
                    continue
                df_ltf = df_5m
                closed_ver = (
                    ring_store.closed_bar_version.get((sym, "5m"), 0),
                    ring_store.closed_bar_version.get((sym, "15m"), 0),
                    ring_store.closed_bar_version.get((sym, "1h"), 0),
                )
            elif st == "SWING":
                df_4h = dfs_by_key.get((sym, "4h"))
                if df_4h is None:
                    out[key] = RuntimeError(f"Missing swing history for {sym}")
                    continue
                df_ltf = df_4h
                closed_ver = (ring_store.closed_bar_version.get((sym, "4h"), 0),)
            else:
                df_15m = dfs_by_key.get((sym, "15m"))
                df_4h = dfs_by_key.get((sym, "4h"))
                if df_15m is None or df_4h is None:
                    out[key] = RuntimeError(f"Missing intraday history for {sym}")
                    continue
                df_ltf = df_15m
                closed_ver = (
                    ring_store.closed_bar_version.get((sym, "15m"), 0),
                    ring_store.closed_bar_version.get((sym, "4h"), 0),
                )

            vet_prof = veteran_service.get_profile(sym, st)
            tier_str = brain_service.pruner.tier_for(sym)
            qcols_ltf = df_ltf.__dict__.get("_qe_cols")
            if qcols_ltf is not None:
                last_bar_ts = int(qcols_ltf[0][-1])
                last_bar_h = float(qcols_ltf[2][-1])
                last_bar_l = float(qcols_ltf[3][-1])
                last_bar_c = float(qcols_ltf[4][-1])
            else:
                last_bar_ts = int(df_ltf["time"].iat[-1])
                last_bar_h = float(df_ltf["high"].iat[-1])
                last_bar_l = float(df_ltf["low"].iat[-1])
                last_bar_c = float(df_ltf["close"].iat[-1])

            exact_fp = (
                closed_ver,
                last_bar_ts,
                round(last_bar_h, spec.decimals),
                round(last_bar_l, spec.decimals),
                round(last_bar_c, spec.decimals),
                round(tick.price, spec.decimals),
                round(tick.spread_pips, 2),
                tick.status,
                news_ver,
                brain_ver,
                vet_prof.version,
                tier_str,
                now_utc_hour,
            )
            cached_exact = _fast_batch_eval_cache.get(key)
            if cached_exact is not None and cached_exact[0] == exact_fp:
                # Update tick snapshot reference (fresh quote_age_sec / tick_age_ms) in O(1)
                out[key] = cached_exact[1].model_copy(update={"tick": tick})
                continue

            pair_news_intel = news_intel_service.get_cached_pair_intel_sync(
                sym,
                style=st,
                live_price=tick.price,
            )
            ai_sent = float(pair_news_intel["sentiment"])
            news_guard_active = bool(pair_news_intel["news_guard_active"])

            if st == "SCALP":
                strat = scalp_analyzer.analyze(
                    spec=spec,
                    df_5m=df_ltf,
                    df_15m=dfs_by_key[(sym, "15m")],
                    df_1h=dfs_by_key[(sym, "1h")],
                    tick=tick,
                    news_guard_active=news_guard_active,
                )
            elif st == "SWING":
                strat = swing_analyzer.analyze(
                    spec=spec,
                    df_4h=df_ltf,
                    tick=tick,
                    ai_sentiment=ai_sent,
                    news_guard_active=news_guard_active,
                )
            else:
                strat = intraday_analyzer.analyze(
                    spec=spec,
                    df_15m=df_ltf,
                    df_4h=dfs_by_key[(sym, "4h")],
                    tick=tick,
                    timeframe=eff_tf,
                    news_guard_active=news_guard_active,
                )
                strat.style = "INTRADAY"

            htf_aligned = "COUNTER" not in strat.htf_bias.upper() and strat.direction != "NEUTRAL"
            live_feats, active_regime = brain_service.extract_live_features(
                spec=spec,
                style=st,
                df_ltf=df_ltf,
                tick=tick,
                ai_sentiment=ai_sent,
                htf_aligned=htf_aligned,
                direction=strat.direction,
            )

            pending_items.append(
                {
                    "key": key,
                    "spec": spec,
                    "style": st,
                    "eff_tf": eff_tf,
                    "tick": tick,
                    "strat": strat,
                    "live_feats": live_feats,
                    "active_regime": active_regime,
                    "vet_prof": vet_prof,
                    "tier_str": tier_str,
                    "pair_news_intel": pair_news_intel,
                    "exact_fp": exact_fp,
                }
            )
            batch_features.append(live_feats)
            batch_bar_ts.append(last_bar_ts)

    # 2. Single contiguous vectorized ML prediction across ALL cache-missed `(symbol, style)` rows!
    ml_probs = brain_service.meta_filter.predict_prob_batch(batch_features, bar_timestamps=batch_bar_ts)

    for idx_item, p_item in enumerate(pending_items):
        key = p_item["key"]
        spec = p_item["spec"]
        st = p_item["style"]
        tick = p_item["tick"]
        strat = p_item["strat"]
        live_feats = p_item["live_feats"]
        active_regime = p_item["active_regime"]
        pair_news_intel = p_item["pair_news_intel"]
        ml_prob = ml_probs[idx_item]

        has_champ = brain_service.has_regime_champion(spec.symbol, st, active_regime)
        regime_profile = brain_service.get_regime_profile(spec.symbol, st, active_regime)
        eff_profile = regime_profile if has_champ else p_item["vet_prof"]
        _apply_veteran_levels(spec, strat, eff_profile)

        strat.engine_metrics = {
            **strat.engine_metrics,
            "veteran_version": eff_profile.version,
            "veteran_sl_mult": eff_profile.sl_atr_mult,
            "veteran_tp_ext_mult": eff_profile.tp_ext_mult,
            "veteran_trailing": eff_profile.trailing_enabled,
            "veteran_blacklisted_hours": eff_profile.blacklisted_utc_hours,
            "ml_win_prob": ml_prob,
            "active_regime": active_regime,
            "live_features": {**live_feats, "active_regime": active_regime},
        }

        signal = confluence_scorer.evaluate(
            spec=spec,
            strategy=strat,
            tick=tick,
            ai_sentiment=float(pair_news_intel["sentiment"]),
            ai_summary=str(pair_news_intel["summary_tr"]),
            ai_provider=str(pair_news_intel["provider"]),
            news_guard_active=bool(pair_news_intel["news_guard_active"]),
            veteran_profile=eff_profile,
            ml_win_prob=ml_prob,
            active_regime=active_regime,
            pair_tier=p_item["tier_str"],
        )
        top_cat = pair_news_intel.get("top_catalyst") or {}
        signal = signal.model_copy(
            update={
                "shockwave_active": bool(pair_news_intel.get("shockwave_active", False)),
                "shockwave_note_tr": str(pair_news_intel.get("shockwave_note_tr") or ""),
                "priced_in_warning": bool(pair_news_intel.get("priced_in", False)),
                "priced_in_note_tr": str(pair_news_intel.get("priced_in_note_tr") or ""),
                "top_news_catalyst_tr": str(top_cat.get("title_tr") or ""),
                "causal_chain_tr": str(pair_news_intel.get("causal_chain_tr") or ""),
                "news_source_type": str(pair_news_intel.get("source_type") or ""),
            }
        )
        resp = PairAnalysisResponse(
            symbol=spec.symbol,
            timeframe=p_item["eff_tf"],
            tick=tick,
            candles=[],
            indicators={},
            zones=strat.zones,
            price_lines=strat.price_lines,
            markers=strat.markers,
            signal=signal,
            engine_metrics=strat.engine_metrics,
        )
        _fast_batch_eval_cache[key] = (p_item["exact_fp"], resp)
        out[key] = resp

    return out


_pending_signal_writes: dict[str, SignalRecord] = {}
_signal_flush_lock = asyncio.Lock()


def enqueue_signals_write(signals: list[SignalRecord]) -> None:
    """Enqueue non-critical signal persistence in O(1) RAM (0ms hot-path disk block)."""
    for sig in signals:
        _pending_signal_writes[sig.id] = sig


async def flush_signal_write_queue() -> int:
    if not _pending_signal_writes:
        return 0
    async with _signal_flush_lock:
        if not _pending_signal_writes:
            return 0
        batch = list(_pending_signal_writes.values())
        _pending_signal_writes.clear()
    await save_signals_batch(batch)
    return len(batch)


async def background_signal_writer_loop() -> None:
    """Async write-behind flusher committing queued signal batches to SQLite WAL every 1.5s."""
    while True:
        try:
            if _pending_signal_writes:
                await flush_signal_write_queue()
        except asyncio.CancelledError:
            break
        except Exception:
            logger.debug("Write-behind signal flush warning", exc_info=True)
        await asyncio.sleep(1.5)


async def save_signal(signal: SignalRecord) -> None:
    await save_signals_batch([signal])


async def save_signals_batch(signals: list[SignalRecord]) -> None:
    if not signals:
        return
    rows = [
        (
            sig.id,
            sig.symbol,
            sig.timeframe,
            sig.direction,
            sig.status,
            sig.confidence,
            sig.model_dump_json(),
            sig.created_at,
        )
        for sig in signals
    ]
    conn = await get_db()
    try:
        await conn.executemany(
            """
            INSERT OR REPLACE INTO signals (id, symbol, timeframe, direction, status, confidence, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        await conn.commit()
    finally:
        await conn.close()


async def list_signals(limit: int = 40) -> list[SignalRecord]:
    if _pending_signal_writes:
        await flush_signal_write_queue()
    conn = await get_db()
    try:
        cur = await conn.execute(
            "SELECT payload_json FROM signals ORDER BY created_at DESC LIMIT ?",
            (max(limit * 3, 120),),
        )
        rows = await cur.fetchall()
        dedup: dict[tuple[str, str], SignalRecord] = {}
        for r in rows:
            sig = SignalRecord.model_validate_json(r["payload_json"])
            key = (sig.symbol, sig.style)
            if key not in dedup:
                dedup[key] = sig
        return sort_signals_strict(list(dedup.values()))[:limit]
    finally:
        await conn.close()


_style_signal_cache: dict[str, list[SignalRecord]] = {
    "SCALP": [],
    "INTRADAY": [],
    "SWING": [],
    "ALL": [],
}
_style_unavailable: list[str] = []
_style_cache_updated_at: float = 0.0
_style_signal_by_id: dict[str, SignalRecord] = {}


async def _analyze_symbol_style(symbol: str, style: str) -> SignalRecord:
    res = await analyze_pair(
        symbol,
        timeframe=STYLE_TIMEFRAMES[style],
        persist_if_qualified=False,
        style=style,
        include_chart_data=False,
    )
    return res.signal


async def refresh_style_signals_cache() -> dict[str, list[SignalRecord]]:
    global _style_cache_updated_at, _style_unavailable
    styles = ("SCALP", "INTRADAY", "SWING")
    prev_by_key: dict[tuple[str, str], SignalRecord] = {
        (s.symbol, st): s
        for st in styles
        for s in _style_signal_cache.get(st, [])
    }

    if analyze_pair is _ORIGINAL_ANALYZE_PAIR:
        batch_map = await asyncio.to_thread(evaluate_styles_batch_sync, styles)
        raw = [batch_map.get((sym, st), RuntimeError("missing")) for st in styles for sym in INSTRUMENTS]
    else:
        async def _bounded_style(sym: str, st: str) -> SignalRecord:
            async with event_loop_monitor.cpu_semaphore:
                return await _analyze_symbol_style(sym, st)

        tasks = [_bounded_style(sym, st) for st in styles for sym in INSTRUMENTS]
        raw = await asyncio.gather(*tasks, return_exceptions=True)

    buckets: dict[str, list[SignalRecord]] = {st: [] for st in styles}
    to_persist: list[SignalRecord] = []
    unavail: set[str] = set()
    idx = 0
    for st in styles:
        for sym in INSTRUMENTS:
            raw_entry = raw[idx]
            idx += 1
            if isinstance(raw_entry, BaseException):
                unavail.add(sym)
            else:
                item = raw_entry.signal if isinstance(raw_entry, PairAnalysisResponse) else raw_entry
                prev = prev_by_key.get((sym, st))
                if prev is not None and prev.direction == item.direction and item.direction in ("BUY", "SELL"):
                    prev_mid = (prev.entry_low + prev.entry_high) / 2.0
                    new_mid = (item.entry_low + item.entry_high) / 2.0
                    ref_atr = max(abs(prev_mid - prev.stop_loss) / 1.35, 1e-6)
                    newly_upgraded = prev.status in ("NEUTRAL", "BLOCKED") and item.status == "QUALIFIED"
                    if not newly_upgraded and abs(new_mid - prev_mid) <= (1.5 * ref_atr):
                        item = item.model_copy(update={"id": prev.id, "created_at": prev.created_at})
                buckets[st].append(item)
                _style_signal_by_id[item.id] = item
                if item.status == "QUALIFIED" and (prev is None or prev.status != "QUALIFIED" or item.id != prev.id):
                    to_persist.append(item)
                if (
                    isinstance(raw_entry, PairAnalysisResponse)
                    and item.status == "QUALIFIED"
                    and (item.can_execute or item.pair_tier == "OBSERVATION")
                    and raw_entry.tick.status == "LIVE"
                    and getattr(raw_entry.tick, "market_open", True)
                ):
                    try:
                        from app.brain.signal_learner import signal_learner

                        await signal_learner.on_qualified_signal(
                            sig=item,
                            tick=raw_entry.tick,
                            live_features=(raw_entry.engine_metrics or {}).get("live_features"),
                            persist_in_bg=False,
                            mode="CALIBRATION" if item.pair_tier == "OBSERVATION" else "LIVE_FORWARD",
                        )
                    except Exception:
                        logger.debug("refresh_style_signals_cache simulator ingest warning", exc_info=True)

    if to_persist:
        enqueue_signals_write(to_persist)

    for st in styles:
        _style_signal_cache[st] = sort_signals_strict(buckets[st])
    _style_signal_cache["ALL"] = sort_signals_strict(
        buckets["SCALP"] + buckets["INTRADAY"] + buckets["SWING"]
    )
    _style_unavailable = sorted(unavail)
    _style_cache_updated_at = time.time()

    # Keep lookup map bounded to most recent 400 generated records
    if len(_style_signal_by_id) > 400:
        keep_ids = {s.id for s in _style_signal_cache["ALL"]}
        for k in list(_style_signal_by_id.keys()):
            if k not in keep_ids:
                _style_signal_by_id.pop(k, None)

    return _style_signal_cache


async def get_signals_by_style(style: str = "ALL", force_refresh: bool = False) -> StyleSignalsResponse:
    style_norm = style.upper() if style else "ALL"
    if style_norm not in ("ALL", "SCALP", "INTRADAY", "SWING"):
        style_norm = "ALL"
    if force_refresh or not _style_signal_cache["ALL"] or (time.time() - _style_cache_updated_at) > 20.0:
        await refresh_style_signals_cache()

    return StyleSignalsResponse(
        style=style_norm,  # type: ignore[arg-type]
        signals=_style_signal_cache.get(style_norm, []),
        counts={k: len(v) for k, v in _style_signal_cache.items()},
        unavailable=_style_unavailable,
        updated_at=datetime.now(timezone.utc).isoformat(),
    )


async def find_signal_by_id(signal_id: str) -> SignalRecord | None:
    if signal_id in _style_signal_by_id:
        return _style_signal_by_id[signal_id]
    sigs = await list_signals(limit=200)
    return next((s for s in sigs if s.id == signal_id), None)


_last_alerted: dict[str, tuple[str, float]] = {}


async def run_full_scan(timeframe: str = "15m", dispatch_alerts: bool = True) -> list[SignalRecord]:
    async def _bounded_analyze(sym: str) -> PairAnalysisResponse:
        async with event_loop_monitor.cpu_semaphore:
            return await analyze_pair(sym, timeframe, persist_if_qualified=False, include_chart_data=False)

    raw = await asyncio.gather(
        *(_bounded_analyze(sym) for sym in INSTRUMENTS), return_exceptions=True
    )
    # Symbols without real market data are skipped — never scored on fabricated prices
    analyses = [a for a in raw if not isinstance(a, BaseException)]
    results: list[SignalRecord] = []
    now = time.time()

    for item in analyses:
        sig = item.signal
        results.append(sig)

        # Alerts and auto-execution only fire on genuinely live, actionable signals (zero NEUTRAL/veto spam)
        if is_actionable_for_auto_whatsapp(sig) and dispatch_alerts and item.tick.status == "LIVE":
            prev = _last_alerted.get(sig.symbol)
            # Cooldown 2700s (45m) per symbol+direction to prevent duplicate spam during periodic scans
            if not prev or prev[0] != sig.direction or (now - prev[1]) > 2700:
                _last_alerted[sig.symbol] = (sig.direction, now)
                deliveries = await dispatch_signal_to_recipients(sig)
                await ws_hub.broadcast(
                    "signal_alert",
                    {"signal": sig.model_dump(), "deliveries_count": len(deliveries)},
                )
                # Guarded Auto-Execution unified with account_autonomy_service & feed parity guard
                try:
                    from app.execution.account_autonomy import (
                        account_autonomy_service,
                        evaluate_signal_for_account,
                        live_orders_enabled,
                    )

                    pro_accounts = await account_autonomy_service.list_accounts(
                        scope="PRO", ensure_default=False
                    )
                    enabled_accounts = [
                        a
                        for a in pro_accounts
                        if a.get("is_autonomous_enabled") and str(a.get("exchange") or "").upper() != "PAPER"
                    ]
                    is_quar = brain_service.pruner.is_autonomous_blocked(sig.symbol)
                    is_focus = brain_service.pruner.is_focus(sig.symbol)
                    parity_ok, _ = market_feed.can_autonomous_execute(sig.symbol)

                    if enabled_accounts and live_orders_enabled() and sig.direction in ("BUY", "SELL"):
                        if (not is_quar) and parity_ok:
                            open_pos_all = await paper_broker.list_positions("OPEN", scope="PRO")
                            entry_mid = (sig.entry_low + sig.entry_high) / 2.0
                            for acct in enabled_accounts:
                                acct_id = str(acct["account_id"])
                                acct_open = [
                                    p for p in open_pos_all if (p.account_id == acct_id or p.account_id is None)
                                ]
                                daily_pnl_usd = sum(float(p.unrealized_pnl) for p in acct_open)
                                dec = evaluate_signal_for_account(
                                    account=acct,
                                    symbol=sig.symbol,
                                    style=sig.style,
                                    direction=sig.direction,
                                    confidence=sig.confidence,
                                    rr_ratio=sig.rr_ratio,
                                    entry_price=entry_mid,
                                    stop_loss=sig.stop_loss,
                                    tp2=sig.tp2,
                                    open_positions=acct_open,
                                    daily_pnl_usd=daily_pnl_usd,
                                    now_ts=now,
                                    last_entry_ts=account_autonomy_service.get_last_entry_ts(acct_id, sig.symbol),
                                    is_quarantined=is_quar,
                                    is_focus=is_focus,
                                    news_guard_active=sig.news_guard_active,
                                )
                                if not dec.allowed or dec.quantity <= 0 or dec.broker_type == "PAPER":
                                    continue
                                try:
                                    pos = await paper_broker.open_order(
                                        ManualOrderRequest(
                                            symbol=sig.symbol,
                                            direction=sig.direction,
                                            broker=dec.broker_type,  # type: ignore[arg-type]
                                            entry_price=entry_mid,
                                            stop_loss=sig.stop_loss,
                                            tp1=sig.tp1,
                                            tp2=sig.tp2,
                                            tp3=sig.tp3,
                                            signal_id=sig.id,
                                            leverage=max(1, int(round(dec.effective_leverage))),
                                            account_id=acct_id,
                                            quantity_override=dec.quantity,
                                            bypass_legacy_auto_toggle=True,
                                        ),
                                        live_price=item.tick.price,
                                        news_guard_active=sig.news_guard_active,
                                        confidence=sig.confidence,
                                        is_auto=True,
                                    )
                                    account_autonomy_service.mark_entry_ts(acct_id, sig.symbol, now)
                                    open_pos_all.append(pos)
                                    await ws_hub.broadcast("execution_update", pos.model_dump())
                                except Exception:
                                    logger.exception(
                                        "run_full_scan Pro autonomous order failed for account %s on %s",
                                        acct_id,
                                        sig.symbol,
                                    )
                except Exception:
                    logger.exception("run_full_scan auto-execution failed for %s", sig.symbol)

    if results:
        await save_signals_batch(results)
    return results


_last_pushed_tick_state: dict[str, tuple[float, float, float, str]] = {}


async def background_fast_tick_delta_loop() -> None:
    """Coalesced 250ms WebSocket `ticks_delta` stream pushing ONLY changed instrument ticks."""
    while True:
        try:
            if ws_hub.clients:
                ticks = market_feed.latest_ticks()
                changed: list[dict[str, Any]] = []
                for tk in ticks:
                    fp = (tk.price, tk.bid, tk.ask, tk.status)
                    if _last_pushed_tick_state.get(tk.symbol) != fp:
                        _last_pushed_tick_state[tk.symbol] = fp
                        changed.append(tk.model_dump())
                if changed:
                    await ws_hub.broadcast(
                        "ticks_delta",
                        {
                            "ticks": changed,
                            "ts_ms": int(time.time() * 1000),
                        },
                    )
        except asyncio.CancelledError:
            break
        except Exception:
            pass
        await asyncio.sleep(0.25)


async def background_tick_loop() -> None:
    """Tier-1/2 non-blocking real quote stream + MTM + live shadow A/B evaluation."""
    cycle = 0
    while True:
        try:
            from app.brain.signal_learner import signal_learner
            from app.execution.paper_broker import is_simulated_broker_name

            ticks = market_feed.latest_ticks()
            price_map = {t.symbol: t.price for t in ticks if t.status in ("LIVE", "DELAYED", "MARKET_CLOSED")}
            live_open_prices = {
                t.symbol: t.price
                for t in ticks
                if t.status == "LIVE" and getattr(t, "market_open", True)
            }
            open_positions = await paper_broker.mark_to_market(price_map)
            pro_live_open = [p for p in open_positions if not is_simulated_broker_name(p.broker)]
            if live_open_prices:
                await signal_learner.on_ticks(live_open_prices)
            try:
                from app.alerts.triggers import trigger_alert_service

                alpha_scores_map = (
                    {o.symbol: int(o.alpha_score) for o in _latest_alpha_snapshot.opportunities}
                    if _latest_alpha_snapshot is not None
                    else None
                )
                await trigger_alert_service.evaluate_tick(price_map, alpha_scores_map, ws_hub=ws_hub)
            except Exception:
                pass
            if cycle % 5 == 0:
                await brain_service.evaluate_shadow_on_ticks(live_open_prices)
            if signal_learner.dirty_ws or (cycle % 5 == 0 and signal_learner._open_by_key):
                signal_learner.dirty_ws = False
                if ws_hub.clients:
                    await ws_hub.broadcast("signal_sim_update", signal_learner.build_report())
            real_daily_pnl = round(sum(float(p.unrealized_pnl) for p in pro_live_open), 2)
            balance = {"equity": 0.0, "starting_equity": 0.0, "daily_pnl": real_daily_pnl}
            await ws_hub.broadcast(
                "tick_batch",
                {
                    "ticks": [t.model_dump() for t in ticks],
                    "open_positions": [p.model_dump() for p in pro_live_open],
                    "balance": balance,
                    "feeds": market_feed.feed_status(),
                    "ts": datetime.now(timezone.utc).isoformat(),
                },
            )
            cycle += 1
        except asyncio.CancelledError:
            break
        except Exception:
            pass
        await asyncio.sleep(1.0)


TIMEFRAME_SCOPE_MAP: dict[str, str] = {
    "SCALP": "5m",
    "INTRADAY": "15m",
    "SWING": "4h",
}

_alpha_cooldowns: dict[str, float] = {}
_latest_alpha_snapshot: AlphaScannerResponse | None = None


def get_latest_alpha_snapshot() -> AlphaScannerResponse | None:
    return _latest_alpha_snapshot


async def get_alpha_filter_config() -> AlphaFilterConfig:
    raw = await get_setting("alpha_filter", {})
    cfg = AlphaFilterConfig(**raw) if raw else AlphaFilterConfig()
    return apply_preset_defaults(cfg)


async def save_alpha_filter_config(cfg: AlphaFilterConfig) -> AlphaFilterConfig:
    normalized = apply_preset_defaults(cfg)
    await set_setting("alpha_filter", normalized.model_dump())
    return normalized


async def _score_single_alpha(
    symbol: str,
    timeframe: str,
    cfg: AlphaFilterConfig,
    now_ts: float,
    persist: bool = True,
) -> AlphaOpportunity:
    spec = get_instrument(symbol)
    bars_ltf, bars_1h, bars_4h = await asyncio.gather(
        market_feed.ensure_candles(spec.symbol, timeframe),
        market_feed.ensure_candles(spec.symbol, "1h"),
        market_feed.ensure_candles(spec.symbol, "4h"),
    )
    tick = await market_feed.get_latest_tick(spec.symbol)
    from app.news.service import news_intel_service

    pair_news_intel = news_intel_service.get_cached_pair_intel_sync(
        spec.symbol,
        style=str(cfg.timeframe_scope or "INTRADAY"),
        live_price=tick.price,
    )
    ai_sent = float(pair_news_intel["sentiment"])
    ai_summary = str(pair_news_intel["summary_tr"])
    ai_provider = str(pair_news_intel["provider"])
    news_guard_active = bool(pair_news_intel["news_guard_active"])
    last_sent = _alpha_cooldowns.get(spec.symbol, 0.0)
    cooldown_sec = cfg.cooldown_minutes * 60
    remaining = max(0, int(cooldown_sec - (now_ts - last_sent))) if last_sent > 0 else 0

    def _compute_alpha_sync() -> tuple[SignalRecord, AlphaOpportunity]:
        df_ltf = _resolve_df_for_bars(spec.symbol, timeframe.lower(), bars_ltf)
        df_1h = _resolve_df_for_bars(spec.symbol, "1h", bars_1h)
        df_4h = _resolve_df_for_bars(spec.symbol, "4h", bars_4h)

        engine = strategy_registry.get_engine(spec)
        strat = engine.analyze(
            spec=spec,
            df_ltf=df_ltf,
            df_htf=df_4h,
            tick=tick,
            timeframe=timeframe,
            news_guard_active=news_guard_active,
        )
        live_feats, active_regime = brain_service.extract_live_features(
            spec=spec,
            style=strat.style,
            df_ltf=df_ltf,
            tick=tick,
            ai_sentiment=ai_sent,
            htf_aligned=strat.direction != "NEUTRAL",
            direction=strat.direction,
        )
        ml_prob = brain_service.meta_filter.predict_prob(live_feats)
        vet_profile = veteran_service.get_profile(spec.symbol, strat.style)
        has_champ = brain_service.has_regime_champion(spec.symbol, strat.style, active_regime)
        regime_profile = brain_service.get_regime_profile(spec.symbol, strat.style, active_regime)
        # Shadow-promoted Regime Champion ALWAYS overrides short-term Veteran profile
        eff_profile = regime_profile if has_champ else vet_profile
        _apply_veteran_levels(spec, strat, eff_profile)

        strat.engine_metrics = {
            **strat.engine_metrics,
            "veteran_version": eff_profile.version,
            "veteran_sl_mult": eff_profile.sl_atr_mult,
            "veteran_tp_ext_mult": eff_profile.tp_ext_mult,
            "veteran_trailing": eff_profile.trailing_enabled,
            "veteran_blacklisted_hours": eff_profile.blacklisted_utc_hours,
            "ml_win_prob": ml_prob,
            "active_regime": active_regime,
            "live_features": {**live_feats, "active_regime": active_regime},
        }

        signal = confluence_scorer.evaluate(
            spec=spec,
            strategy=strat,
            tick=tick,
            ai_sentiment=ai_sent,
            ai_summary=ai_summary,
            ai_provider=ai_provider,
            news_guard_active=news_guard_active,
            veteran_profile=eff_profile,
            ml_win_prob=ml_prob,
            active_regime=active_regime,
            pair_tier=brain_service.pruner.tier_for(spec.symbol),
        )
        top_cat = pair_news_intel.get("top_catalyst") or {}
        signal = signal.model_copy(
            update={
                "shockwave_active": bool(pair_news_intel.get("shockwave_active", False)),
                "shockwave_note_tr": str(pair_news_intel.get("shockwave_note_tr") or ""),
                "priced_in_warning": bool(pair_news_intel.get("priced_in", False)),
                "priced_in_note_tr": str(pair_news_intel.get("priced_in_note_tr") or ""),
                "top_news_catalyst_tr": str(top_cat.get("title_tr") or ""),
                "causal_chain_tr": str(pair_news_intel.get("causal_chain_tr") or ""),
                "news_source_type": str(pair_news_intel.get("source_type") or ""),
            }
        )
        opp = alpha_scorer.score_opportunity(
            spec=spec,
            strategy=strat,
            signal=signal,
            tick=tick,
            df_ltf=df_ltf,
            df_1h=df_1h,
            df_4h=df_4h,
            ai_sentiment=ai_sent,
            filter_cfg=cfg,
            cooldown_remaining_sec=remaining,
            bandit_priority=brain_service.bandit.priority_for(spec.symbol),
        )
        return signal, opp

    signal, opp = await asyncio.to_thread(_compute_alpha_sync)
    if persist:
        await save_signal(signal)
    return opp


async def compute_alpha_opportunities(
    cfg_override: AlphaFilterConfig | None = None,
    trigger_auto_forward: bool = False,
) -> AlphaScannerResponse:
    global _latest_alpha_snapshot
    cfg = apply_preset_defaults(cfg_override) if cfg_override else await get_alpha_filter_config()
    timeframe = TIMEFRAME_SCOPE_MAP.get(cfg.timeframe_scope, "15m")
    now_ts = time.time()

    async def _bounded_alpha(sym: str) -> AlphaOpportunity:
        async with event_loop_monitor.cpu_semaphore:
            return await _score_single_alpha(sym, timeframe, cfg, now_ts, persist=False)

    raw_results = await asyncio.gather(
        *(_bounded_alpha(sym) for sym in INSTRUMENTS), return_exceptions=True
    )
    unavailable = [sym for sym, r in zip(INSTRUMENTS, raw_results) if isinstance(r, BaseException)]
    raw_opps = [r for r in raw_results if not isinstance(r, BaseException)]
    enqueue_signals_write([opp.signal for opp in raw_opps])

    def _alpha_priority_sort_key(o: AlphaOpportunity) -> tuple[Any, ...]:
        # Strict Live-Market Priority Ranking (Step 2):
        #   Group 3 (top): market_open & LIVE & FOCUS/ACTIVE
        #   Group 2      : market_open & LIVE & CALIBRATION (🧪 Gözlem & Kalibrasyon)
        #   Group 1      : market_open & (DELAYED or QUARANTINE)
        #   Group 0 (bot): market_open == False (🌙 Piyasa Kapalı ALWAYS at the bottom!)
        if not o.market_open or o.feed_status == "MARKET_CLOSED":
            market_group = 0
        elif o.feed_status != "LIVE" or o.tier_status == "QUARANTINE":
            market_group = 1
        elif o.tier_status == "CALIBRATION":
            market_group = 2
        else:
            market_group = 3

        is_qualified = 1 if (o.signal.status == "QUALIFIED" and o.direction in ("BUY", "SELL")) else 0
        near_score = round(float(o.signal.confidence) - min(float(o.trigger_distance_pct), 5.0) * 3.5, 3)
        primary_rank_metric = float(o.alpha_edge_score) if is_qualified else near_score
        return (
            market_group,
            is_qualified,
            primary_rank_metric,
            o.alpha_score,
            -float(o.trigger_distance_pct),
            o.rr_ratio,
            o.signal.created_at,
        )

    sorted_opps = sorted(raw_opps, key=_alpha_priority_sort_key, reverse=True)

    ranked: list[AlphaOpportunity] = []
    for idx, opp in enumerate(sorted_opps, start=1):
        ranked.append(opp.model_copy(update={"rank": idx}))

    asset_scoped = [
        o for o in ranked if cfg.asset_class == "ALL" or o.asset_class == cfg.asset_class
    ]
    passing = [o for o in asset_scoped if o.passes_filter]
    top3 = passing[:3]

    # Top-3 Breakout Radar: qualified setups first, then top open-market Near-Breakout candidates
    radar_top3: list[AlphaOpportunity] = [o.model_copy(update={"radar_mode": "QUALIFIED"}) for o in top3]
    if len(radar_top3) < 3:
        used_syms = {o.symbol for o in radar_top3}
        watch_pool = [
            o
            for o in asset_scoped
            if o.symbol not in used_syms and o.market_open and o.feed_status != "MARKET_CLOSED" and o.tier_status != "QUARANTINE"
        ]
        if not watch_pool:
            watch_pool = [o for o in asset_scoped if o.symbol not in used_syms]
        for w in watch_pool[: max(0, 3 - len(radar_top3))]:
            mode_val = "QUALIFIED" if (w.signal.status == "QUALIFIED" and w.direction in ("BUY", "SELL")) else "NEAR_BREAKOUT"
            radar_top3.append(w.model_copy(update={"radar_mode": mode_val}))

    trend_locked_count = sum(1 for o in asset_scoped if o.trend_lock_passed)

    if trigger_auto_forward and cfg.whatsapp_auto_forward_top3 and top3:
        cooldown_sec = cfg.cooldown_minutes * 60
        for opp in top3:
            if not is_actionable_for_auto_whatsapp(opp.signal):
                continue
            last_ts = _alpha_cooldowns.get(opp.symbol, 0.0)
            if (now_ts - last_ts) >= cooldown_sec:
                _alpha_cooldowns[opp.symbol] = now_ts
                await dispatch_signal_to_recipients(opp.signal)

    snapshot = AlphaScannerResponse(
        filter=cfg,
        total_monitored=len(asset_scoped),
        trend_locked_count=trend_locked_count,
        passing_count=len(passing),
        filtered_out_count=max(0, len(asset_scoped) - len(passing)),
        top3=top3,
        radar_top3=radar_top3,
        opportunities=ranked,
        unavailable=unavailable,
        updated_at=datetime.now(timezone.utc).isoformat(),
    )
    _latest_alpha_snapshot = snapshot
    from app.i18n import localize_alpha_response

    dumped = localize_alpha_response(snapshot, "tr").model_dump()
    await ws_hub.broadcast("alpha_update", dumped)
    await ws_hub.broadcast("alpha_delta", dumped)
    return snapshot


async def background_scanner_loop() -> None:
    await asyncio.sleep(2.0)
    while True:
        try:
            await run_full_scan(timeframe="15m", dispatch_alerts=True)
            await refresh_style_signals_cache()
            await compute_alpha_opportunities(trigger_auto_forward=True)
        except asyncio.CancelledError:
            break
        except Exception:
            pass
        await asyncio.sleep(18.0)


async def background_news_loop() -> None:
    from app.ai.news_feed import refresh_calendar

    while True:
        try:
            await ai_intelligence.refresh_news()
            await refresh_calendar()
        except asyncio.CancelledError:
            break
        except Exception:
            pass
        await asyncio.sleep(60.0)
