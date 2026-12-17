"""FastAPI router and supervised background refresher for NOVA V4 (`NOVA_CORTEX_V4` · `15m · 30m · 1h · 4h`)."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Literal, Optional

from fastapi import APIRouter, Body, Query

from app.config import settings
from app.market.history import RANGE_DAYS_MAP, load_deep_chart_history
from app.market.instruments import get_instrument
from app.nova import NOVA_ENGINE_ID, NOVA_ENGINE_VERSION
from app.nova.adaptive_weights import compute_adaptive_specialist_weights_sync, resolve_specialist_weight
from app.nova.ai_postmortem import (
    get_or_persist_ai_postmortem_sync,
    list_recent_ai_postmortems_sync,
    summarize_signals_pathology,
    upgrade_postmortem_with_llm_async,
)
from app.nova.config_state import get_nova_config, update_nova_config
from app.nova.engine import (
    NOVA_SUPPORTED_TFS,
    NOVA_WARMUP_BARS,
    PARENT_HTF_MAP,
    TF_LABELS_TR,
    evaluate_nova_series_sync,
    filter_strictly_closed_bars,
    load_nova_registry,
    resolve_nova_timeframe,
)
from app.nova.ledger import forward_ledger_summary_sync, sync_and_read_nova_ledger
from app.nova.simulator import describe_v2_exit_matrix_tr, summarize_nova_signals

logger = logging.getLogger("quantum_edge.nova")

router = APIRouter(prefix="/api/nova", tags=["nova-signals"])
_BG_AI_TASKS: set[asyncio.Task[Any]] = set()

NATIVE_LOADER_RANGE_FOR_TF: dict[str, str] = {
    "15m": "1A",
    "30m": "3A",
    "1h": "6A",
    "4h": "6A",
}

WATCH_SYMBOLS: tuple[str, ...] = (
    "XAUUSD",
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "EURUSD",
    "XAGUSD",
)


async def load_native_closed_bars_for_nova(symbol: str, nova_tf: str, now_ts: float) -> list[dict[str, Any]]:
    """Loads strictly native, uncoarsened closed bars for `nova_tf` (`15m`, `30m`, `1h`, `4h`), preserving `taker_buy_vol`."""
    loader_range = NATIVE_LOADER_RANGE_FOR_TF.get(nova_tf, "3A")
    try:
        hist = await load_deep_chart_history(
            symbol,
            timeframe=nova_tf,
            range_key=loader_range,
            include_warmup_bars=NOVA_WARMUP_BARS + 60,
        )
        raw = hist.get("_all_with_warmup") or ((hist.get("warmup_candles") or []) + (hist.get("candles") or []))
    except Exception as exc:
        logger.debug("[NOVA] History load warning for %s %s: %s", symbol, nova_tf, exc)
        raw = []
    return filter_strictly_closed_bars(raw, nova_tf, now_ts=now_ts)


async def _load_bars_and_parent_htf(symbol: str, nova_tf: str, now_ts: float) -> tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]]]:
    parent_tf = PARENT_HTF_MAP.get(nova_tf, "4h")
    if parent_tf != nova_tf:
        bars, htf_bars = await asyncio.gather(
            load_native_closed_bars_for_nova(symbol, nova_tf, now_ts),
            load_native_closed_bars_for_nova(symbol, parent_tf, now_ts),
        )
        return bars, htf_bars
    bars = await load_native_closed_bars_for_nova(symbol, nova_tf) if False else await load_native_closed_bars_for_nova(symbol, nova_tf, now_ts)
    return bars, None


@router.get("/state")
async def get_nova_state() -> dict[str, Any]:
    cfg = await get_nova_config()
    reg = load_nova_registry()
    ledger_rep, weights_pack, recent_ai = await asyncio.gather(
        asyncio.to_thread(forward_ledger_summary_sync),
        asyncio.to_thread(compute_adaptive_specialist_weights_sync),
        asyncio.to_thread(list_recent_ai_postmortems_sync, 12),
    )
    slots_out = []
    for slot_key, slot in sorted((reg.get("slots") or {}).items()):
        tf_s = str(slot.get("timeframe"))
        slots_out.append(
            {
                "slot_key": slot_key,
                "asset_group": slot.get("asset_group"),
                "timeframe": tf_s,
                "timeframe_label_tr": TF_LABELS_TR.get(tf_s, tf_s),
                "council_title_tr": slot.get("council_title_tr"),
                "specialists": [
                    {
                        "family": sp.get("family"),
                        "name_tr": sp.get("name_tr"),
                        "ema200_gate": bool(sp.get("ema200_gate") or sp.get("gate") == "ema200"),
                        "oos": sp.get("oos"),
                        "disc": sp.get("disc"),
                        "adaptive_weight": resolve_specialist_weight(weights_pack, "", tf_s, str(sp.get("family")))[0],
                        "adaptive_status_tr": resolve_specialist_weight(weights_pack, "", tf_s, str(sp.get("family")))[1],
                    }
                    for sp in (slot.get("specialists") or [])
                ],
                "evidence": slot.get("evidence") or {},
            }
        )
    return {
        "engine_id": NOVA_ENGINE_ID,
        "engine_version": NOVA_ENGINE_VERSION,
        "config": cfg,
        "supported_timeframes": list(NOVA_SUPPORTED_TFS),
        "exit_describe_tr": describe_v2_exit_matrix_tr(),
        "registered_forward_ts": int(reg.get("registered_forward_ts") or 0),
        "research_summary": reg.get("summary") or {},
        "adaptive_summary": {
            "window_trades": weights_pack.get("window_trades", 48),
            "total_resolved_sampled": weights_pack.get("total_resolved_sampled", 0),
            "specialists": weights_pack.get("by_spec") or {},
        },
        "ai_postmortems": recent_ai,
        "slots": slots_out,
        **ledger_rep,
    }


@router.post("/config")
async def post_nova_config(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    cfg = await update_nova_config(body or {})
    return {"ok": True, "config": cfg}


@router.get("/signals")
async def get_nova_signals(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("1h"),
    range_key: Literal["1G", "1H", "1A", "3A"] = Query("1H", alias="range"),
) -> dict[str, Any]:
    """Timeframe-native non-blocking NOVA V4 signal pack + live AI failure-pathology cortex."""
    spec = get_instrument(symbol)
    cfg = await get_nova_config()
    now_ts = time.time()
    nova_tf, is_projected, projection_note_tr = resolve_nova_timeframe(timeframe)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    days = RANGE_DAYS_MAP.get(range_key, 7)
    window_start_ts = int(now_ts - days * 86400)

    if not cfg.get("enabled", True):
        return {
            "enabled": False,
            "engine_id": NOVA_ENGINE_ID,
            "engine_version": NOVA_ENGINE_VERSION,
            "symbol": spec.symbol,
            "requested_timeframe": timeframe,
            "effective_timeframe": nova_tf,
            "timeframe_label_tr": tf_tr,
            "is_projected": is_projected,
            "projection_note_tr": projection_note_tr,
            "range_key": range_key,
            "supported": True,
            "aplus_only": bool(cfg.get("aplus_only", False)),
            "council_title_tr": f"{tf_tr} Uzman Konseyi",
            "exit_describe_tr": describe_v2_exit_matrix_tr(),
            "status_tr": "NOVA ana şalteri kapalı",
            "ai_cortex": None,
            "xray": {
                "bar_ts": 0,
                "status_code": "DISABLED",
                "badge_tr": "⏸ NOVA Kapalı",
                "trend_tr": "Pasif",
                "htf_trend_tr": "Pasif",
                "flow_summary_tr": "Pasif",
                "news_shield_tr": "Pasif",
                "adx14": 0.0,
                "rsi14": 50.0,
                "specialists_tr": "",
                "summary_tr": "NOVA sinyal sistemi şu an kapalı; tek tıkla tekrar açabilirsiniz.",
            },
            "stats": summarize_nova_signals([]),
            "stats_full_window": summarize_nova_signals([]),
            "total_signals_available": 0,
            "last_signal": None,
            "signals": [],
        }

    (bars, htf_bars), weights_pack = await asyncio.gather(
        _load_bars_and_parent_htf(spec.symbol, nova_tf, now_ts),
        asyncio.to_thread(compute_adaptive_specialist_weights_sync, ref_ts=int(now_ts)),
    )
    if not cfg.get("adaptive_weights_enabled", True):
        weights_pack = None

    aplus_only = bool(cfg.get("aplus_only", False))
    res = await asyncio.to_thread(
        evaluate_nova_series_sync,
        bars,
        symbol=spec.symbol,
        asset_class=spec.asset_class,
        nova_tf=nova_tf,
        decimals=spec.decimals,
        consensus_only=bool(cfg.get("consensus_only", False)),
        aplus_only=False,
        htf_closed_bars=htf_bars,
        htf_filter_enabled=bool(cfg.get("htf_filter_enabled", True)),
        orderflow_filter_enabled=bool(cfg.get("orderflow_filter_enabled", True)),
        session_news_shield_enabled=bool(cfg.get("session_news_shield_enabled", True)),
        dynamic_exit_enabled=bool(cfg.get("dynamic_exit_enabled", True)),
        adaptive_weights_pack=weights_pack,
        use_stored_derivatives=True,
        live_news_check=True,
        now_ts=now_ts,
    )

    reg = load_nova_registry()
    reg_ts = int(reg.get("registered_forward_ts") or 0)
    all_sigs = res.get("signals") or []
    persisted_in_range = await sync_and_read_nova_ledger(
        spec.symbol,
        nova_tf,
        all_sigs,
        registered_forward_ts=reg_ts,
        window_start_ts=window_start_ts,
        aplus_only=aplus_only,
    )

    visible_all_sigs = [s for s in all_sigs if s.get("quality_grade") == "A+"] if aplus_only else all_sigs
    full_stats = summarize_nova_signals(visible_all_sigs)
    range_stats = summarize_nova_signals(persisted_in_range)
    last_sig = visible_all_sigs[-1] if visible_all_sigs else None

    raw_cortex = res.get("ai_cortex") or {}
    scope_sigs = persisted_in_range if range_stats["count"] > 0 else visible_all_sigs
    scoped_cortex = summarize_signals_pathology(
        spec.symbol,
        tf_tr,
        scope_sigs,
        benched_engines=raw_cortex.get("benched_engines") or [],
        promoted_engines=raw_cortex.get("promoted_engines") or [],
        fast_harvest_active=bool(raw_cortex.get("fast_harvest_active", False)),
        sl_buffer_mult=float(raw_cortex.get("sl_buffer_mult", 1.0)),
        active_archetype_boost_tr=str(raw_cortex.get("active_archetype_boost_tr") or "Çift Yönlü Dengeli Konsey"),
    )
    ai_cortex = await asyncio.to_thread(
        get_or_persist_ai_postmortem_sync,
        spec.symbol,
        nova_tf,
        scoped_cortex,
    )
    if (
        int(ai_cortex.get("losses_analyzed", 0)) > 0
        and (settings.groq_api_key or settings.gemini_api_key)
        and not str(ai_cortex.get("provider", "")).startswith(("Groq", "Gemini"))
    ):
        task = asyncio.create_task(upgrade_postmortem_with_llm_async(spec.symbol, nova_tf, tf_tr, scoped_cortex))
        _BG_AI_TASKS.add(task)
        task.add_done_callback(_BG_AI_TASKS.discard)

    ev = res.get("slot_evidence") or {}
    oos_ev = ev.get("oos") or {}
    status_tr = (
        f"✦ NOVA V4 {tf_tr} AI Konseyi ({res.get('xray', {}).get('specialists_tr', '')}) · "
        f"Örneklem Dışı PF {oos_ev.get('pf', full_stats.get('profit_factor', 0.0))} · "
        f"Açık İşlem Beklemesiz + Yapay Zeka Kayıp Analizi Aktif"
    )

    return {
        "enabled": True,
        "engine_id": NOVA_ENGINE_ID,
        "engine_version": NOVA_ENGINE_VERSION,
        "symbol": spec.symbol,
        "asset_group": res.get("asset_group"),
        "requested_timeframe": timeframe,
        "effective_timeframe": nova_tf,
        "timeframe_label_tr": tf_tr,
        "is_projected": is_projected,
        "projection_note_tr": projection_note_tr,
        "range_key": range_key,
        "supported": True,
        "aplus_only": aplus_only,
        "council_title_tr": res.get("council_title_tr"),
        "specialists": res.get("specialists_meta") or [],
        "slot_evidence": ev,
        "exit_describe_tr": res.get("exit_describe_tr") or describe_v2_exit_matrix_tr(),
        "status_tr": status_tr,
        "ai_cortex": ai_cortex,
        "xray": res.get("xray"),
        "stats": range_stats if range_stats["count"] > 0 else full_stats,
        "stats_range": range_stats,
        "stats_full_window": full_stats,
        "total_signals_available": len(visible_all_sigs),
        "last_signal": last_sig,
        "signals": persisted_in_range,
    }


@router.post("/ai-diagnose")
async def post_nova_ai_diagnose(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("15m"),
    range_key: Literal["1G", "1H", "1A", "3A"] = Query("1H", alias="range"),
) -> dict[str, Any]:
    """On-demand AI failure root-cause analysis & dynamic density-preserving adaptation synthesis."""
    spec = get_instrument(symbol)
    now_ts = time.time()
    nova_tf, _, _ = resolve_nova_timeframe(timeframe)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    days = RANGE_DAYS_MAP.get(range_key, 7)
    window_start_ts = int(now_ts - days * 86400)

    (bars, htf_bars), weights_pack = await asyncio.gather(
        _load_bars_and_parent_htf(spec.symbol, nova_tf, now_ts),
        asyncio.to_thread(compute_adaptive_specialist_weights_sync, ref_ts=int(now_ts)),
    )
    res = await asyncio.to_thread(
        evaluate_nova_series_sync,
        bars,
        symbol=spec.symbol,
        asset_class=spec.asset_class,
        nova_tf=nova_tf,
        decimals=spec.decimals,
        htf_closed_bars=htf_bars,
        adaptive_weights_pack=weights_pack,
        use_stored_derivatives=True,
        live_news_check=True,
        now_ts=now_ts,
    )
    all_sigs = res.get("signals") or []
    reg_ts = int(load_nova_registry().get("registered_forward_ts") or 0)
    in_range = await sync_and_read_nova_ledger(
        spec.symbol,
        nova_tf,
        all_sigs,
        registered_forward_ts=reg_ts,
        window_start_ts=window_start_ts,
    )
    raw_cortex = res.get("ai_cortex") or {}
    scope_sigs = in_range if any(s.get("outcome") in ("TP_HIT", "SL_HIT") for s in in_range) else all_sigs
    scoped_cortex = summarize_signals_pathology(
        spec.symbol,
        tf_tr,
        scope_sigs,
        benched_engines=raw_cortex.get("benched_engines") or [],
        promoted_engines=raw_cortex.get("promoted_engines") or [],
        fast_harvest_active=bool(raw_cortex.get("fast_harvest_active", False)),
        sl_buffer_mult=float(raw_cortex.get("sl_buffer_mult", 1.0)),
        active_archetype_boost_tr=str(raw_cortex.get("active_archetype_boost_tr") or "Çift Yönlü Dengeli Konsey"),
    )
    upgraded = await upgrade_postmortem_with_llm_async(spec.symbol, nova_tf, tf_tr, scoped_cortex)
    return {"ok": True, "symbol": spec.symbol, "timeframe": nova_tf, "ai_cortex": upgraded}


async def evaluate_latest_nova_for_autotrader(symbol: str, timeframe: str = "1h") -> Optional[dict[str, Any]]:
    """Used by `/test` paper autotrader when `NOVA` switch is toggled ON."""
    cfg = await get_nova_config()
    if not cfg.get("enabled", True):
        return None
    spec = get_instrument(symbol)
    now_ts = time.time()
    nova_tf, _, _ = resolve_nova_timeframe(timeframe)
    (bars, htf_bars), weights_pack = await asyncio.gather(
        _load_bars_and_parent_htf(spec.symbol, nova_tf, now_ts),
        asyncio.to_thread(compute_adaptive_specialist_weights_sync, ref_ts=int(now_ts)),
    )
    if len(bars) < NOVA_WARMUP_BARS + 2:
        return None
    if not cfg.get("adaptive_weights_enabled", True):
        weights_pack = None

    res = await asyncio.to_thread(
        evaluate_nova_series_sync,
        bars,
        symbol=spec.symbol,
        asset_class=spec.asset_class,
        nova_tf=nova_tf,
        decimals=spec.decimals,
        consensus_only=bool(cfg.get("consensus_only", False)),
        aplus_only=bool(cfg.get("aplus_only", False)),
        htf_closed_bars=htf_bars,
        htf_filter_enabled=bool(cfg.get("htf_filter_enabled", True)),
        orderflow_filter_enabled=bool(cfg.get("orderflow_filter_enabled", True)),
        session_news_shield_enabled=bool(cfg.get("session_news_shield_enabled", True)),
        dynamic_exit_enabled=bool(cfg.get("dynamic_exit_enabled", True)),
        adaptive_weights_pack=weights_pack,
        use_stored_derivatives=True,
        live_news_check=True,
        now_ts=now_ts,
    )
    sigs = res.get("signals") or []
    if not sigs:
        return None
    last = sigs[-1]
    from app.nova.engine import TF_SEC_MAP

    max_age = TF_SEC_MAP.get(nova_tf, 3600) * 2
    if now_ts - int(last["bar_ts"]) <= max_age:
        return last
    return None


async def background_nova_loop() -> None:
    """Periodic background refresher keeping core pairs' NOVA V4 forward ledger & AI post-mortems up to date."""
    await asyncio.sleep(45.0)
    while True:
        try:
            cfg = await get_nova_config()
            if cfg.get("enabled", True):
                now_ts = time.time()
                reg = load_nova_registry()
                reg_ts = int(reg.get("registered_forward_ts") or 0)
                weights_pack = (
                    await asyncio.to_thread(compute_adaptive_specialist_weights_sync, ref_ts=int(now_ts))
                    if cfg.get("adaptive_weights_enabled", True)
                    else None
                )
                for sym in WATCH_SYMBOLS:
                    spec = get_instrument(sym)
                    bars_4h = await load_native_closed_bars_for_nova(spec.symbol, "4h", now_ts)
                    bars_1h = await load_native_closed_bars_for_nova(spec.symbol, "1h", now_ts)
                    bars_15m = await load_native_closed_bars_for_nova(spec.symbol, "15m", now_ts)
                    for tf, bars, htf_b in (
                        ("15m", bars_15m, bars_1h),
                        ("1h", bars_1h, bars_4h),
                        ("4h", bars_4h, None),
                    ):
                        if len(bars) >= NOVA_WARMUP_BARS + 2:
                            res = await asyncio.to_thread(
                                evaluate_nova_series_sync,
                                bars,
                                symbol=spec.symbol,
                                asset_class=spec.asset_class,
                                nova_tf=tf,
                                decimals=spec.decimals,
                                htf_closed_bars=htf_b,
                                adaptive_weights_pack=weights_pack,
                                use_stored_derivatives=True,
                                live_news_check=True,
                                now_ts=now_ts,
                            )
                            in_w = await sync_and_read_nova_ledger(
                                spec.symbol,
                                tf,
                                res.get("signals") or [],
                                registered_forward_ts=reg_ts,
                                window_start_ts=int(now_ts - 7 * 86400),
                            )
                            raw_c = res.get("ai_cortex") or {}
                            tf_tr = TF_LABELS_TR.get(tf, tf)
                            sc_c = summarize_signals_pathology(
                                spec.symbol,
                                tf_tr,
                                in_w or (res.get("signals") or []),
                                benched_engines=raw_c.get("benched_engines") or [],
                                promoted_engines=raw_c.get("promoted_engines") or [],
                                fast_harvest_active=bool(raw_c.get("fast_harvest_active", False)),
                                sl_buffer_mult=float(raw_c.get("sl_buffer_mult", 1.0)),
                                active_archetype_boost_tr=str(raw_c.get("active_archetype_boost_tr") or ""),
                            )
                            await upgrade_postmortem_with_llm_async(spec.symbol, tf, tf_tr, sc_c)
                        await asyncio.sleep(0.25)
        except Exception as exc:
            logger.warning("[NOVA] background loop warning: %s", exc)
        await asyncio.sleep(300.0)
