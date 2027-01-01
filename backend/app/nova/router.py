"""FastAPI router and supervised background refresher for NOVA V5 (`NOVA_CORTEX_V5` · `1m · 5m · 10m · 15m · 30m · 1h · 4h`)."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import contextvars
import inspect
import logging
import time
from typing import Any, Literal, Optional

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from app.config import settings
from app.market.history import RANGE_DAYS_MAP, load_deep_chart_history
from app.market.instruments import InstrumentSpec, get_instrument, resolve_any_80_instrument
from app.nova.evolution_v10 import combined_live_timeline, schedule_evolution as schedule_v10_evolution
from app.nova.daily_accuracy_governor import get_governor, get_governor_store, live_meta_gate_for, next_run_ts
from app.nova.simulator import cost_rate_for_asset as _v10_cost_rate
from app.nova import NOVA_ENGINE_ID, NOVA_ENGINE_VERSION
from app.nova.adaptive_weights import compute_adaptive_specialist_weights_sync, resolve_specialist_weight
from app.nova.domain_isolation import namespace_for_asset_group
from app.nova.ai_postmortem import (
    get_or_persist_ai_postmortem_sync,
    list_recent_ai_postmortems_sync,
    summarize_signals_pathology,
    upgrade_postmortem_with_llm_async,
)
from app.nova.config_state import get_nova_config, update_nova_config
from app.nova.crypto_sector import TOP_10_CRYPTO_SYMBOLS, build_causal_crypto_sector_timeline
from app.nova.crypto_microstructure import build_causal_btc_leader_timeline
from app.nova.engine import (
    NOVA_SUPPORTED_TFS,
    NOVA_WARMUP_BARS,
    PARENT_HTF_MAP,
    TF_LABELS_TR,
    TF_SEC_MAP,
    _resample_completed_htf_bars,
    evaluate_nova_series_sync,
    filter_strictly_closed_bars,
    get_slot_config,
    load_nova_registry,
    resolve_asset_group,
    resolve_nova_timeframe,
)
from app.nova.signal_snapshot import in_boot_window, load_snapshot_sync, save_snapshot_sync
from app.nova.ledger import (
    active_slot_fingerprint,
    forward_ledger_summary_sync,
    forward_start_ts_sync,
    split_active_slot_rows,
    sync_and_read_nova_ledger,
)
from app.nova.paper_learning import (
    backfill_verified_nova_paper_trades_sync,
    load_causal_paper_outcomes_sync,
    paper_learning_summary_sync,
)
from app.nova.simulator import describe_v2_exit_matrix_tr, summarize_nova_signals
from app.nova.self_healing import (
    annotate_signals as annotate_self_healing,
    get_router as get_self_healing_router,
    schedule_observation as schedule_self_healing,
    series_telemetry_sync as self_healing_series_telemetry,
)

logger = logging.getLogger("quantum_edge.nova")

router = APIRouter(prefix="/api/nova", tags=["nova-signals"])
_BG_AI_TASKS: set[asyncio.Task[Any]] = set()
_BG_WARM_TASKS: dict[str, asyncio.Task[Any]] = {}
_BG_HIST_REFRESH_TASKS: dict[tuple[str, str], asyncio.Task[Any]] = {}

# Timeframe-calibrated loader ranges keeping bar count <= MAX_CANDLES_CAP (6000) so 1m/5m/10m NEVER silently coarsen!
SECTOR_LOADER_RANGE_FOR_TF: dict[str, str] = {"1m": "1G", "5m": "4G", "10m": "1H", "15m": "1H", "30m": "20G", "1h": "1A", "4h": "3A"}

NATIVE_LOADER_RANGE_FOR_TF: dict[str, str] = {
    "1m": "4G",
    "5m": "20G",
    "10m": "1A",
    "15m": "1A",
    "30m": "3A",
    "1h": "6A",
    "4h": "1Y",
}

# V11.2: spot FX / metals / indices load deeper native windows (Yahoo 60-day intraday, 730-day 60m -> 4h) so their
# walk-forward and live accuracy windows are statistically sound; every window stays under the 6,000-bar cap
MACRO_NATIVE_LOADER_RANGE_FOR_TF: dict[str, str] = {
    "1m": "4G",
    "5m": "20G",
    "10m": "40G",
    "15m": "2A",
    "30m": "2A",
    "1h": "8A",
    "4h": "2Y",
}
# V12.3 GoldPro: XAUUSD 5m / 10m evaluate the full 60-day native window (up to 12,000 bars, research depth) so the
# 70 % train / 30 % blind OOS split spans ~42 + ~18 days instead of 2.5 days of 20-day history
# (the history resolver compares calendar bars with the cap: 60 d of 5m = 17,280 calendar bars, so the research cap is
# passed to stay native, and the evaluation keeps the newest GOLD_DEEP_MAX_EVAL_BARS real bars)
GOLD_DEEP_LOADER: dict[str, tuple[str, int]] = {"5m": ("2A", 18000), "10m": ("2A", 18000)}
GOLD_DEEP_MAX_EVAL_BARS = 12000
_BG_DEEPEN_LAST: dict[tuple[str, str], float] = {}
BG_DEEPEN_MIN_INTERVAL_SEC = 3600.0
MIN_DISPLAY_ACCURACY_SAMPLE = 8
COLD_SIGNAL_NETWORK_TIMEOUT_SEC = 3.5
COLD_FG_LOADER_RANGE_FOR_TF: dict[str, str] = {
    "1m": "1G",
    "5m": "4G",
    "10m": "1H",
    "15m": "20G",
    "30m": "1A",
    "1h": "3A",
    "4h": "6A",
}


def resolve_nova_instrument_or_404(symbol: str) -> InstrumentSpec:
    try:
        return resolve_any_80_instrument(symbol)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Bilinmeyen parite: {symbol}")


async def _invoke_deep_chart_history(
    symbol: str,
    *,
    timeframe: str,
    range_key: str,
    allow_network: bool,
    include_warmup_bars: int,
    max_bars: int = 0,
    skip_synthetic_prefix: bool = True,
    defer_cache_write: bool = False,
    max_binance_pages: int = 6,
) -> dict[str, Any]:
    fn = load_deep_chart_history
    try:
        params = inspect.signature(fn).parameters
        has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        has_skip = has_kw or "skip_synthetic_prefix" in params
        has_defer = has_kw or "defer_cache_write" in params
        has_pages = has_kw or "max_binance_pages" in params
    except Exception:
        has_skip = has_defer = has_pages = False
    kwargs: dict[str, Any] = {
        "timeframe": timeframe,
        "range_key": range_key,
        "allow_network": allow_network,
        "include_warmup_bars": include_warmup_bars,
        "max_bars": max_bars,
    }
    if has_skip:
        kwargs["skip_synthetic_prefix"] = skip_synthetic_prefix
    if has_defer:
        kwargs["defer_cache_write"] = defer_cache_write
    if has_pages:
        kwargs["max_binance_pages"] = max_binance_pages
    return await fn(symbol, **kwargs)


def min_display_accuracy_sample(nova_tf: str) -> int:
    return 6 if str(nova_tf or "").strip().lower() == "4h" else MIN_DISPLAY_ACCURACY_SAMPLE


def _core_prewarm_symbols() -> list[str]:
    """17 core `INSTRUMENTS` + `WATCH_SYMBOLS` + `US30` + `NAS100` + `SPX500` + `DE40` + `UK100` for sub-0.6s latency."""
    from app.market.instruments import INSTRUMENTS

    return list(
        dict.fromkeys(list(WATCH_SYMBOLS) + list(INSTRUMENTS.keys()) + ["US30", "NAS100", "SPX500", "DE40", "UK100"])
    )


def gold_deep_loader(symbol: str, nova_tf: str) -> tuple[str, int] | None:
    return GOLD_DEEP_LOADER.get(nova_tf) if str(symbol or "").upper() == "XAUUSD" else None


def native_loader_range(symbol: str, nova_tf: str) -> str:
    deep = gold_deep_loader(symbol, nova_tf)
    if deep is not None:
        return deep[0]
    try:
        is_crypto = resolve_any_80_instrument(symbol).asset_class == "CRYPTO"
    except Exception:
        is_crypto = True
    table = NATIVE_LOADER_RANGE_FOR_TF if is_crypto else MACRO_NATIVE_LOADER_RANGE_FOR_TF
    return table.get(nova_tf, "3A")


WATCH_SYMBOLS: tuple[str, ...] = (
    "XAUUSD",
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "DOGE/USDT",
    "EURUSD",
    "XAGUSD",
)

# Closed-candle bucket caches for sub-2ms timeframe switching
_CRYPTO_SECTOR_CACHE: dict[str, tuple[int, float, Optional[dict[str, Any]]]] = {}
_BTC_LEADER_CACHE: dict[str, tuple[int, float, Optional[dict[str, Any]]]] = {}
_LAST_DERIV_WARM_TS: float = 0.0
DERIV_WARM_SYMBOLS: tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT")
_ADAPTIVE_WEIGHTS_CACHE: tuple[float, Optional[dict[str, Any]]] = (0.0, None)
_NOVA_EVAL_CACHE: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
_INFLIGHT_SLOT_FUTURES: dict[tuple[str, str], asyncio.Task[dict[str, Any]]] = {}
_NOVA_INFLIGHT_EVALS = _INFLIGHT_SLOT_FUTURES
_ACTIVE_FOREGROUND_REQUESTS: int = 0
_FOREGROUND_SIGNAL_EXECUTOR: Optional[Any] = None
_MAX_NOVA_EVAL_CACHE = 224
_LAST_PAPER_BACKFILL_TS: float = 0.0
_PAPER_CACHE_EPOCH: int = 0


def active_foreground_requests() -> int:
    return max(0, int(_ACTIVE_FOREGROUND_REQUESTS))


def _get_foreground_signal_executor() -> Any:
    global _FOREGROUND_SIGNAL_EXECUTOR
    if _FOREGROUND_SIGNAL_EXECUTOR is None:
        import concurrent.futures as _cf_fg

        _FOREGROUND_SIGNAL_EXECUTOR = _cf_fg.ThreadPoolExecutor(max_workers=4, thread_name_prefix="nova_fg")
    return _FOREGROUND_SIGNAL_EXECUTOR


class _ForegroundRequestScope:
    async def __aenter__(self) -> "_ForegroundRequestScope":
        global _ACTIVE_FOREGROUND_REQUESTS
        _ACTIVE_FOREGROUND_REQUESTS += 1
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        global _ACTIVE_FOREGROUND_REQUESTS
        _ACTIVE_FOREGROUND_REQUESTS = max(0, _ACTIVE_FOREGROUND_REQUESTS - 1)


_FG_SLOT_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar("nova_fg_slot_ctx", default=False)


def _foreground_request_scope() -> _ForegroundRequestScope:
    return _ForegroundRequestScope()


async def wait_for_foreground_idle(pause_sec: float = 0.25, max_wait_sec: float = 3.0) -> None:
    """Background loops yield briefly while foreground HTTP `/api/nova/signals*` requests are active."""
    waited = 0.0
    while _ACTIVE_FOREGROUND_REQUESTS > 0 and waited < max_wait_sec:
        await asyncio.sleep(pause_sec)
        waited += pause_sec


def invalidate_nova_eval_cache() -> None:
    """Clears memoized closed-bar evaluations immediately when config or paper outcomes mutate."""
    _NOVA_EVAL_CACHE.clear()
    _LEADERBOARD_CACHE.clear()


def _config_eval_signature(cfg: dict[str, Any]) -> str:
    return (
        f"{int(bool(cfg.get('consensus_only', False)))}"
        f"{int(bool(cfg.get('htf_filter_enabled', True)))}"
        f"{int(bool(cfg.get('orderflow_filter_enabled', True)))}"
        f"{int(bool(cfg.get('session_news_shield_enabled', True)))}"
        f"{int(bool(cfg.get('dynamic_exit_enabled', True)))}"
        f"{int(bool(cfg.get('adaptive_weights_enabled', True)))}"
        f":{_PAPER_CACHE_EPOCH}"
    )


async def _ensure_verified_paper_backfill(now_ts: float) -> Optional[dict[str, Any]]:
    global _LAST_PAPER_BACKFILL_TS, _PAPER_CACHE_EPOCH
    if (now_ts - _LAST_PAPER_BACKFILL_TS) < 60.0:
        return None
    _LAST_PAPER_BACKFILL_TS = now_ts
    try:
        from app.simulation.test_workspace import test_workspace_service

        closed_trades = await test_workspace_service._storage().load_test_workspace_trades(status="CLOSED", limit=400)
        rep = await asyncio.to_thread(backfill_verified_nova_paper_trades_sync, closed_trades)
        if isinstance(rep, dict) and int(rep.get("inserted", 0) or 0) > 0:
            _PAPER_CACHE_EPOCH += 1
            invalidate_nova_eval_cache()
        return rep
    except Exception:
        return None


_BACKFILL_TASK: Optional[asyncio.Task[Optional[dict[str, Any]]]] = None
_LAST_BACKFILL_REPORT: Optional[dict[str, Any]] = None
MIN_FORWARD_RESOLVED = 3  # below this many resolved OOS signals the badge says "measuring" (no percentage)
FORWARD_PRIMARY_MIN = 20  # live-forward alone becomes the badge only once it has this many resolved signals
OOS_CONFIDENT_MIN = 10  # below this the percentage carries a low-sample marker
MIN_VISIBLE_BARS = 160  # signal display / range stats always cover at least this many bars of the timeframe
# V9.1: a 1h / 4h / 30m chart with 35-42 resolved signals must not show only 3-6 markers. The window is extended back
# until it holds the most recent MIN_VISIBLE_SIGNALS signals, capped at MAX_VISIBLE_LOOKBACK_BARS bars of the timeframe
# (all of them are signals the engine computed causally on the already-loaded series; nothing new is fetched).
MIN_VISIBLE_SIGNALS = 30
MAX_VISIBLE_LOOKBACK_BARS = 1500


def _schedule_paper_backfill(now_ts: float) -> Optional[dict[str, Any]]:
    """Runs the paper-trade backfill in the background (never blocks a request); returns the last finished report."""
    global _BACKFILL_TASK

    if _BACKFILL_TASK is None or _BACKFILL_TASK.done():
        async def _run() -> Optional[dict[str, Any]]:
            global _LAST_BACKFILL_REPORT
            rep = await _ensure_verified_paper_backfill(now_ts)
            if rep is not None:
                _LAST_BACKFILL_REPORT = rep
            return rep

        _BACKFILL_TASK = asyncio.create_task(_run())
        _BG_AI_TASKS.add(_BACKFILL_TASK)
        _BACKFILL_TASK.add_done_callback(_BG_AI_TASKS.discard)
    return _LAST_BACKFILL_REPORT


async def _get_cached_adaptive_weights(now_ts: float) -> dict[str, Any]:
    global _ADAPTIVE_WEIGHTS_CACHE
    ts_cached, pack = _ADAPTIVE_WEIGHTS_CACHE
    if pack is not None and (now_ts - ts_cached) <= 25.0:
        return pack
    try:
        cutoff = int(load_nova_registry().get("calibration_cutoff_ts") or 0)
    except Exception:
        cutoff = 0
    fresh = await asyncio.to_thread(
        compute_adaptive_specialist_weights_sync, ref_ts=int(now_ts), calibration_cutoff_ts=cutoff
    )
    _ADAPTIVE_WEIGHTS_CACHE = (now_ts, fresh)
    return fresh


def _loader_max_bars(symbol: str, nova_tf: str, loader_range: str) -> int:
    deep = gold_deep_loader(symbol, nova_tf)
    return int(deep[1]) if deep is not None and deep[0] == loader_range else 0


def _schedule_bg_network_history_refresh(symbol: str, nova_tf: str, loader_range: str) -> None:
    key = (symbol, nova_tf)
    cur = _BG_HIST_REFRESH_TASKS.get(key)
    if cur is not None and not cur.done():
        return

    async def _refresh() -> None:
        try:
            await _invoke_deep_chart_history(
                symbol,
                timeframe=nova_tf,
                range_key=loader_range,
                allow_network=True,
                include_warmup_bars=NOVA_WARMUP_BARS + 60,
                max_bars=_loader_max_bars(symbol, nova_tf, loader_range),
                skip_synthetic_prefix=True,
            )
        except Exception:
            pass
        finally:
            _BG_HIST_REFRESH_TASKS.pop(key, None)

    _BG_HIST_REFRESH_TASKS[key] = asyncio.create_task(_refresh())


def _needs_head_deepen(bars: list[dict[str, Any]], loader_range: str, now_ts: float) -> bool:
    from app.market.history import RANGE_DAYS_MAP

    days = RANGE_DAYS_MAP.get(str(loader_range).upper(), 0)
    if not bars or days <= 0:
        return False
    span = now_ts - float(bars[0]["time"])
    return span < 0.60 * days * 86400  # spot FX trades ~71 % of calendar days; below 60 % the head is missing


async def load_native_closed_bars_for_nova(
    symbol: str,
    nova_tf: str,
    now_ts: float,
    *,
    allow_blocking_network_fallback: bool = True,
    range_override: Optional[str] = None,
    foreground_priority: bool = False,
    network_timeout_sec: float = COLD_SIGNAL_NETWORK_TIMEOUT_SEC,
) -> list[dict[str, Any]]:
    """
    Loads strictly native, uncoarsened closed bars for `nova_tf` (`1m..4h`) from local `ring_store` + `ohlcv_cache`
    FIRST (`allow_network=False`, ~10ms, zero HTTP stall!):
      - For foreground HTTP requests, if local cache already holds `>= NOVA_WARMUP_BARS + 60` closed bars whose tail is
        fresh (`<= 3 * tf_sec` old, or market closed), serves immediately in `< 0.5s` and schedules any deeper refresh
        in the background.
      - When a live network fetch IS required on a cold symbol, wraps the provider call in a strict `6.5s` timeout
        falling back cleanly to local/vault bars so `/api/nova/signals` NEVER hangs for 18–22s!
    """
    from app.market.history import evaluate_market_schedule

    loader_range = range_override or native_loader_range(symbol, nova_tf)
    raw: list[dict[str, Any]] = []
    try:
        hist = await _invoke_deep_chart_history(
            symbol,
            timeframe=nova_tf,
            range_key=loader_range,
            allow_network=False,
            include_warmup_bars=NOVA_WARMUP_BARS + 60,
            max_bars=_loader_max_bars(symbol, nova_tf, loader_range),
            skip_synthetic_prefix=True,
        )
        raw = hist.get("_all_with_warmup") or ((hist.get("warmup_candles") or []) + (hist.get("candles") or []))
    except Exception as exc:
        logger.debug("[NOVA] Local history load warning for %s %s: %s", symbol, nova_tf, exc)
        raw = []

    closed_local = filter_strictly_closed_bars(raw, nova_tf, now_ts=now_ts)
    if gold_deep_loader(symbol, nova_tf) is not None and len(closed_local) > GOLD_DEEP_MAX_EVAL_BARS:
        closed_local = closed_local[-GOLD_DEEP_MAX_EVAL_BARS:]
    tf_sec = TF_SEC_MAP.get(nova_tf, 900)
    is_fg = bool(foreground_priority or _FG_SLOT_CTX.get() or active_foreground_requests() > 0)

    if is_fg and len(closed_local) >= NOVA_WARMUP_BARS + 10:
        tail_age = now_ts - float(closed_local[-1]["time"] + tf_sec)
        try:
            mkt_open = bool(evaluate_market_schedule(symbol).market_open)
        except Exception:
            mkt_open = True
        if (not mkt_open) or tail_age <= (tf_sec * 3):
            if mkt_open and tail_age > tf_sec:
                _schedule_bg_network_history_refresh(symbol, nova_tf, loader_range)
            elif range_override is None and _needs_head_deepen(closed_local, loader_range, now_ts):
                key = (symbol, nova_tf)
                if now_ts - _BG_DEEPEN_LAST.get(key, 0.0) >= BG_DEEPEN_MIN_INTERVAL_SEC:
                    _BG_DEEPEN_LAST[key] = now_ts
                    _schedule_bg_network_history_refresh(symbol, nova_tf, loader_range)
            return closed_local

    if len(closed_local) >= NOVA_WARMUP_BARS + 10:
        if (now_ts - float(closed_local[-1]["time"] + tf_sec)) > (tf_sec * 2):
            _schedule_bg_network_history_refresh(symbol, nova_tf, loader_range)
        elif range_override is None and _needs_head_deepen(closed_local, loader_range, now_ts):
            key = (symbol, nova_tf)
            if now_ts - _BG_DEEPEN_LAST.get(key, 0.0) >= BG_DEEPEN_MIN_INTERVAL_SEC:
                _BG_DEEPEN_LAST[key] = now_ts
                _schedule_bg_network_history_refresh(symbol, nova_tf, loader_range)
        return closed_local

    if not allow_blocking_network_fallback:
        return closed_local

    fetch_range = (
        COLD_FG_LOADER_RANGE_FOR_TF.get(nova_tf, loader_range)
        if (is_fg and range_override is None and gold_deep_loader(symbol, nova_tf) is None)
        else loader_range
    )
    raw_timeout = float(network_timeout_sec or COLD_SIGNAL_NETWORK_TIMEOUT_SEC)
    eff_timeout = max(0.3, min(raw_timeout, 3.5)) if is_fg else max(1.0, raw_timeout)
    try:
        hist_net = await asyncio.wait_for(
            _invoke_deep_chart_history(
                symbol,
                timeframe=nova_tf,
                range_key=fetch_range,
                allow_network=True,
                include_warmup_bars=NOVA_WARMUP_BARS + 60,
                max_bars=_loader_max_bars(symbol, nova_tf, fetch_range),
                skip_synthetic_prefix=True,
                defer_cache_write=is_fg,
                max_binance_pages=2 if is_fg else 6,
            ),
            timeout=eff_timeout,
        )
        raw_net = hist_net.get("_all_with_warmup") or (
            (hist_net.get("warmup_candles") or []) + (hist_net.get("candles") or [])
        )
        closed_net = filter_strictly_closed_bars(raw_net, nova_tf, now_ts=now_ts)
        if fetch_range != loader_range:
            _schedule_bg_network_history_refresh(symbol, nova_tf, loader_range)
        return closed_net if closed_net else closed_local
    except (asyncio.TimeoutError, Exception) as exc:
        logger.debug("[NOVA] Cold network load capped at %.1fs for %s %s (%s); falling back to local cache", eff_timeout, symbol, nova_tf, type(exc).__name__)
        _schedule_bg_network_history_refresh(symbol, nova_tf, loader_range)
        if closed_local:
            return closed_local
        try:
            hist_fb = await _invoke_deep_chart_history(
                symbol,
                timeframe=nova_tf,
                range_key="1H",
                allow_network=False,
                include_warmup_bars=NOVA_WARMUP_BARS + 20,
                skip_synthetic_prefix=True,
            )
            raw_fb = hist_fb.get("_all_with_warmup") or ((hist_fb.get("warmup_candles") or []) + (hist_fb.get("candles") or []))
            return filter_strictly_closed_bars(raw_fb, nova_tf, now_ts=now_ts)
        except Exception:
            return closed_local


async def get_live_crypto_sector_timeline_async(nova_tf: str, now_ts: float) -> Optional[dict[str, Any]]:
    """
    Computes and bucket-caches the causal Top 10 Crypto sector regime timeline (`sector_rvol`, `sector_atr_exp`,
    `sector_vol_cluster`, `sector_breadth`) from local cached bars without blocking the user click on external HTTP.
    """
    tf_sec = TF_SEC_MAP.get(nova_tf, 900)
    bucket_id = int(now_ts) // tf_sec
    cached = _CRYPTO_SECTOR_CACHE.get(nova_tf)
    if cached is not None and (cached[0] == bucket_id or (now_ts - cached[1]) <= max(60.0, tf_sec * 0.9)):
        return cached[2]

    try:
        loaded_lists = await asyncio.gather(
            *(
                load_native_closed_bars_for_nova(sym, nova_tf, now_ts, allow_blocking_network_fallback=False, range_override=SECTOR_LOADER_RANGE_FOR_TF.get(nova_tf, "1H"))
                for sym in TOP_10_CRYPTO_SYMBOLS
            ),
            return_exceptions=True,
        )
        basket: dict[str, list[dict[str, Any]]] = {}
        for sym, res in zip(TOP_10_CRYPTO_SYMBOLS, loaded_lists):
            if isinstance(res, list) and len(res) >= 30:
                basket[sym] = res
        btc_bars = basket.get("BTC/USDT")
        if btc_bars:
            try:
                btc_tl = await asyncio.to_thread(build_causal_btc_leader_timeline, btc_bars, tf_sec)
                _BTC_LEADER_CACHE[nova_tf] = (bucket_id, now_ts, btc_tl)
            except Exception:
                _BTC_LEADER_CACHE[nova_tf] = (bucket_id, now_ts, None)
        if len(basket) < 2:
            _CRYPTO_SECTOR_CACHE[nova_tf] = (bucket_id, now_ts, None)
            return None
        timeline = await asyncio.to_thread(build_causal_crypto_sector_timeline, basket, tf_sec)
        _CRYPTO_SECTOR_CACHE[nova_tf] = (bucket_id, now_ts, timeline)
        return timeline
    except Exception as exc:
        logger.debug("[NOVA] Crypto sector timeline load warning for %s: %s", nova_tf, exc)
        return None


async def get_live_btc_leader_timeline_async(nova_tf: str, now_ts: float) -> Optional[dict[str, Any]]:
    """Causal BTC/USDT leader timeline built from the same already-loaded sector basket (zero extra network I/O)."""
    tf_sec = TF_SEC_MAP.get(nova_tf, 900)
    bucket_id = int(now_ts) // tf_sec
    cached = _BTC_LEADER_CACHE.get(nova_tf)
    if cached is not None and (cached[0] == bucket_id or (now_ts - cached[1]) <= max(60.0, tf_sec * 0.9)):
        return cached[2]
    await get_live_crypto_sector_timeline_async(nova_tf, now_ts)
    cached = _BTC_LEADER_CACHE.get(nova_tf)
    return cached[2] if cached is not None else None


async def warm_crypto_derivatives_store(now_ts: float, *, min_interval_sec: float = 900.0, timeout_sec: float = 20.0) -> int:
    """Non-blocking OI + Funding backfill for core crypto pairs (bounded timeout; failures leave NaN, never 0.0)."""
    global _LAST_DERIV_WARM_TS
    if (now_ts - _LAST_DERIV_WARM_TS) < min_interval_sec:
        return 0
    _LAST_DERIV_WARM_TS = now_ts
    try:
        from app.quant.crypto_orderflow import derivatives_store

        return int(
            await asyncio.wait_for(
                derivatives_store.backfill_crypto_derivatives(list(DERIV_WARM_SYMBOLS), days=30), timeout=timeout_sec
            )
        )
    except Exception as exc:
        logger.debug("[NOVA] derivatives warm skipped: %s", exc)
        return 0


async def _load_bars_and_parent_htf(
    symbol: str,
    nova_tf: str,
    now_ts: float,
    *,
    foreground_priority: Optional[bool] = None,
) -> tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]]]:
    fg = bool(_FG_SLOT_CTX.get() or active_foreground_requests() > 0) if foreground_priority is None else bool(foreground_priority)
    # Note: PARENT_HTF_MAP maps 1m->1m, 5m->5m, 10m->10m so 10m NEVER gates 1m or 5m!
    parent_tf = PARENT_HTF_MAP.get(nova_tf, nova_tf)
    bars = await load_native_closed_bars_for_nova(
        symbol,
        nova_tf,
        now_ts,
        foreground_priority=fg,
        network_timeout_sec=3.5 if fg else COLD_SIGNAL_NETWORK_TIMEOUT_SEC,
    )
    if parent_tf == nova_tf:
        return bars, None
    htf_bars = await load_native_closed_bars_for_nova(
        symbol,
        parent_tf,
        now_ts,
        allow_blocking_network_fallback=False,
        foreground_priority=fg,
    )
    htf_sec = TF_SEC_MAP.get(parent_tf, 3600)
    ltf_sec = TF_SEC_MAP.get(nova_tf, 900)
    htf_stale = bool(bars and (not htf_bars or (int(bars[-1]["time"]) - int(htf_bars[-1]["time"])) > 2 * htf_sec))
    if len(htf_bars) < 60 or htf_stale:
        if bars:
            resampled = _resample_completed_htf_bars(bars, ltf_sec, htf_sec)
            if resampled and (htf_stale or len(resampled) > len(htf_bars) or not htf_bars):
                htf_bars = resampled
        _schedule_bg_network_history_refresh(symbol, parent_tf, native_loader_range(symbol, parent_tf))
    return bars, (htf_bars or None)


async def _compute_full_nova_slot_async(
    spec: InstrumentSpec,
    nova_tf: str,
    cfg: dict[str, Any],
    now_ts: float,
    *,
    allow_stale_while_revalidate: bool = True,
    foreground_priority: bool = False,
) -> dict[str, Any]:
    tf_sec = TF_SEC_MAP.get(nova_tf, 900)
    bucket_id = int(now_ts) // tf_sec
    cfg_sig = _config_eval_signature(cfg)
    cache_key = (spec.symbol, nova_tf)
    hit = _NOVA_EVAL_CACHE.get(cache_key)
    if hit is not None and hit.get("cfg_sig") == cfg_sig:
        age = now_ts - float(hit.get("cached_at", 0.0))
        if hit.get("bucket_id") == bucket_id and age <= max(55.0, float(tf_sec)):
            _NOVA_EVAL_CACHE.move_to_end(cache_key)
            return hit
        # Stale-while-revalidate across candle rollover: serve instant <1ms cached pack while refreshing new candle!
        if allow_stale_while_revalidate and age <= max(420.0, float(tf_sec) * 2.5):
            if cache_key not in _INFLIGHT_SLOT_FUTURES:
                asyncio.create_task(
                    _compute_full_nova_slot_async(
                        spec, nova_tf, cfg, now_ts, allow_stale_while_revalidate=False, foreground_priority=False
                    )
                )
            _NOVA_EVAL_CACHE.move_to_end(cache_key)
            return hit

    existing_task = _INFLIGHT_SLOT_FUTURES.get(cache_key)
    if existing_task is not None and not existing_task.done():
        return await asyncio.shield(existing_task)

    use_fg_pool = bool(foreground_priority or _ACTIVE_FOREGROUND_REQUESTS > 0)

    async def _run_cpu(fn: Any, *args: Any, **kwargs: Any) -> Any:
        if use_fg_pool:
            loop_fg = asyncio.get_running_loop()
            return await loop_fg.run_in_executor(_get_foreground_signal_executor(), lambda: fn(*args, **kwargs))
        return await asyncio.to_thread(fn, *args, **kwargs)

    async def _run_eval() -> dict[str, Any]:
        _schedule_paper_backfill(now_ts)
        adaptive_on = bool(cfg.get("adaptive_weights_enabled", True))
        sector_coro = (
            get_live_crypto_sector_timeline_async(nova_tf, now_ts)
            if spec.asset_class == "CRYPTO"
            else asyncio.sleep(0.0, result=None)
        )
        weights_coro = (
            _get_cached_adaptive_weights(now_ts)
            if adaptive_on
            else asyncio.sleep(0.0, result=None)
        )
        paper_coro = (
            _run_cpu(
                load_causal_paper_outcomes_sync,
                symbol=spec.symbol,
                timeframe=nova_tf,
                ref_ts=int(now_ts),
            )
            if adaptive_on
            else asyncio.sleep(0.0, result=[])
        )
        fg_tok = _FG_SLOT_CTX.set(bool(use_fg_pool))
        try:
            (bars, htf_bars), weights_pack, paper_rows, sector_tl = await asyncio.gather(
                _load_bars_and_parent_htf(spec.symbol, nova_tf, now_ts),
                weights_coro,
                paper_coro,
                sector_coro,
            )
        finally:
            _FG_SLOT_CTX.reset(fg_tok)
        btc_tl = await get_live_btc_leader_timeline_async(nova_tf, now_ts) if spec.asset_class == "CRYPTO" else None
        try:
            entry_tl = await _run_cpu(combined_live_timeline, spec.symbol, spec.asset_class, nova_tf)
        except Exception:
            entry_tl = []
        try:
            live_mg = await _run_cpu(live_meta_gate_for, spec.symbol, nova_tf)
        except Exception:
            live_mg = None
        try:
            from app.nova.daily_accuracy_governor import live_precision_shield_for

            live_ps = await _run_cpu(live_precision_shield_for, spec.symbol, nova_tf)
        except Exception:
            live_ps = None

        res = await _run_cpu(
            evaluate_nova_series_sync,
            bars,
            symbol=spec.symbol,
            asset_class=spec.asset_class,
            nova_tf=nova_tf,
            decimals=spec.decimals,
            consensus_only=bool(cfg.get("consensus_only", False)),
            aplus_only=False,
            htf_closed_bars=htf_bars,
            crypto_sector_timeline=sector_tl,
            htf_filter_enabled=bool(cfg.get("htf_filter_enabled", True)),
            orderflow_filter_enabled=bool(cfg.get("orderflow_filter_enabled", True)),
            session_news_shield_enabled=bool(cfg.get("session_news_shield_enabled", True)),
            dynamic_exit_enabled=bool(cfg.get("dynamic_exit_enabled", True)),
            adaptive_weights_pack=weights_pack,
            paper_outcomes=paper_rows,
            use_stored_derivatives=True,
            live_news_check=True,
            now_ts=now_ts,
            btc_leader_timeline=btc_tl,
            self_heal_timeline=entry_tl or None,
            live_meta_gate=live_mg,
            precision_shield=live_ps,
        )

        reg = load_nova_registry()
        reg_ts = int(reg.get("registered_forward_ts") or 0)
        forward_start_ts = await _run_cpu(forward_start_ts_sync, reg_ts)
        from app.nova.core_override import apply_core_override
        from app.nova.ledger import _augment_runtime_gold_slot

        base_slot = get_slot_config(spec.symbol, resolve_asset_group(spec.symbol, spec.asset_class), nova_tf)
        run_slot = _augment_runtime_gold_slot(
            spec.symbol, nova_tf, apply_core_override(base_slot, spec.symbol, nova_tf)
        )
        ov_meta = run_slot.get("core_override") if isinstance(run_slot.get("core_override"), dict) else None
        ov_cut = int((ov_meta or {}).get("holdout_start_ts") or 0)
        if ov_cut > 0:
            calibration_cutoff_ts = ov_cut
        else:
            calibration_cutoff_ts = max(
                int(reg.get("calibration_cutoff_ts") or reg_ts or 0),
                int(run_slot.get("calibration_cutoff_ts") or 0),
            )
        all_sigs = res.get("signals") or []
        active_fp = await _run_cpu(active_slot_fingerprint, spec.symbol, spec.asset_class, nova_tf)
        from app.nova.ledger import sync_and_read_nova_ledger_sync

        persisted_all = await _run_cpu(
            sync_and_read_nova_ledger_sync,
            spec.symbol,
            nova_tf,
            all_sigs,
            registered_forward_ts=reg_ts,
            window_start_ts=0,
            aplus_only=False,
            closed_bars=bars,
            slot_fp=active_fp,
        )
        # V12.1 + V12.5: the chart / badge view of the ledger belongs to the ACTIVE slot only (superseded live rows are kept
        # as learning memory in persisted_all, never mixed into the current slot's accuracy, and one_open_per_side cells never stack)
        from app.nova.crypto_engine import is_crypto_fast_chop_protected_cell
        from app.nova.fx_index_fast_gate import is_fx_index_silver_fast_protected_cell
        from app.nova.unified_ai_core import is_core_slot

        asset_grp = resolve_asset_group(spec.symbol, spec.asset_class)
        cell_one_open = (
            bool(run_slot.get("one_open_per_side"))
            or is_core_slot(run_slot)
            or (spec.symbol == "XAUUSD" and nova_tf in ("5m", "10m", "15m"))
            or is_crypto_fast_chop_protected_cell(spec.symbol, asset_grp, nova_tf)
            or is_fx_index_silver_fast_protected_cell(spec.symbol, spec.asset_class, nova_tf)
        )
        persisted_active, superseded_live = split_active_slot_rows(
            persisted_all,
            all_sigs,
            active_fp,
            enforce_one_open_per_side=cell_one_open,
        )

        # V13 Discomfort / Pain Reflex hook: immediately enqueue on SL_HIT pain or < 60% accuracy gap
        try:
            from app.nova.reactive_brain import get_reactive_brain_trainer

            get_reactive_brain_trainer().notify_signals_evaluated(spec.symbol, nova_tf, persisted_active, now_ts=now_ts)
        except Exception as exc:
            logger.debug("[V13-REACTIVE] notify %s %s: %s", spec.symbol, nova_tf, exc)

        # Self-healing parity brain: instant post-mortem + blind-gated remediation, fire-and-forget (never awaited).
        try:
            schedule_self_healing(spec.symbol, spec.asset_class, nova_tf, bars, all_sigs)
        except Exception as exc:  # pragma: no cover - telemetry must never break signal serving
            logger.warning("[SELF-HEAL] schedule %s %s: %s", spec.symbol, nova_tf, exc)
        # V10 online evolution (ADWIN / payoff trap / Thompson-ranked Tier-1 mutations, blind gate v2), rate limited
        try:
            schedule_v10_evolution(spec.symbol, nova_tf, res.get("signals") or [], bars, tf_sec=TF_SEC_MAP.get(nova_tf, 900),
                                   cost_rate=_v10_cost_rate(spec.symbol, spec.asset_class), decimals=spec.decimals)
        except Exception as exc:  # pragma: no cover
            logger.warning("[V10-EVO] schedule %s %s: %s", spec.symbol, nova_tf, exc)

        tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
        raw_cortex = res.get("ai_cortex") or {}
        scoped_cortex = summarize_signals_pathology(
            spec.symbol,
            tf_tr,
            persisted_all or all_sigs,
            benched_engines=raw_cortex.get("benched_engines") or [],
            promoted_engines=raw_cortex.get("promoted_engines") or [],
            fast_harvest_active=bool(raw_cortex.get("fast_harvest_active", False)),
            sl_buffer_mult=float(raw_cortex.get("sl_buffer_mult", 1.0)),
            active_archetype_boost_tr=str(raw_cortex.get("active_archetype_boost_tr") or "Çift Yönlü Dengeli Konsey"),
        )
        ai_cortex = await _run_cpu(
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
            task_ai = asyncio.create_task(upgrade_postmortem_with_llm_async(spec.symbol, nova_tf, tf_tr, scoped_cortex))
            _BG_AI_TASKS.add(task_ai)
            task_ai.add_done_callback(_BG_AI_TASKS.discard)

        entry = {
            "bucket_id": bucket_id,
            "cfg_sig": cfg_sig,
            "cached_at": time.time(),
            "res": res,
            "bars_tail": list(bars[-96:]) if bars else [],
            "all_sigs": all_sigs,
            "persisted_all": persisted_all,
            "persisted_active": persisted_active,
            "superseded_live_rows": superseded_live,
            "slot_fp": active_fp,
            "precision_shield": live_ps,
            "ai_cortex": ai_cortex,
            "paper_outcomes_applied": len(paper_rows),
            "forward_start_ts": forward_start_ts,
            "calibration_cutoff_ts": calibration_cutoff_ts,
        }
        _NOVA_EVAL_CACHE[cache_key] = entry
        _NOVA_EVAL_CACHE.move_to_end(cache_key)
        while len(_NOVA_EVAL_CACHE) > _MAX_NOVA_EVAL_CACHE:
            _NOVA_EVAL_CACHE.popitem(last=False)
        for ck_lb in list(_LEADERBOARD_CACHE.keys()):
            if ck_lb == nova_tf or (isinstance(ck_lb, tuple) and ck_lb and ck_lb[0] == nova_tf):
                _LEADERBOARD_CACHE.pop(ck_lb, None)
        return entry

    task = asyncio.create_task(_run_eval())
    _INFLIGHT_SLOT_FUTURES[cache_key] = task
    try:
        return await asyncio.shield(task)
    finally:
        if _INFLIGHT_SLOT_FUTURES.get(cache_key) is task:
            _INFLIGHT_SLOT_FUTURES.pop(cache_key, None)


# V12.1: background warms (sibling timeframes of every opened symbol) run at most two evaluations at a time, so a burst
# of chart opens right after a deploy never starves the foreground requests of CPU (cold p90 was 18 s, worst 40 s).
_BG_WARM_SEM: Optional[asyncio.Semaphore] = None


def _bg_warm_semaphore() -> asyncio.Semaphore:
    global _BG_WARM_SEM
    if _BG_WARM_SEM is None:
        _BG_WARM_SEM = asyncio.Semaphore(1)
    return _BG_WARM_SEM


def _schedule_sibling_timeframes_warm(spec: InstrumentSpec, active_nova_tf: str, cfg: dict[str, Any]) -> None:
    """Pre-warms sibling timeframes for `spec.symbol` in the background so clicking 1m/5m/10m/15m/30m/1h/4h is <1ms."""
    existing = _BG_WARM_TASKS.get(spec.symbol)
    if existing is not None and not existing.done():
        return
    now_ts = time.time()
    cfg_sig = _config_eval_signature(cfg)
    missing_tfs = [
        tf
        for tf in NOVA_SUPPORTED_TFS
        if tf != active_nova_tf
        and (
            (spec.symbol, tf) not in _NOVA_EVAL_CACHE
            or _NOVA_EVAL_CACHE[(spec.symbol, tf)].get("cfg_sig") != cfg_sig
        )
    ]
    if not missing_tfs:
        return

    async def _warm() -> None:
        try:
            priority = sorted(
                missing_tfs,
                key=lambda t: ("15m", "10m", "5m", "1m", "30m", "1h", "4h").index(t)
                if t in ("15m", "10m", "5m", "1m", "30m", "1h", "4h")
                else 99,
            )
            for tf_w in priority:
                await wait_for_foreground_idle()
                async with _bg_warm_semaphore():
                    await _compute_full_nova_slot_async(
                        spec, tf_w, cfg, time.time(), allow_stale_while_revalidate=False
                    )
                await asyncio.sleep(0.005)
        except Exception as exc:
            logger.debug("[NOVA] Sibling warm warning for %s: %s", spec.symbol, exc)
        finally:
            _BG_WARM_TASKS.pop(spec.symbol, None)

    _BG_WARM_TASKS[spec.symbol] = asyncio.create_task(_warm())


_SUB55_QUARANTINE_INFLIGHT: set[str] = set()


def _schedule_sub55_auto_quarantine(symbol: str, nova_tf: str, wr: float, pf: float, n: int) -> None:
    """Non-blocking background quarantine for any unshielded `< 55.0%` cell (including drifted overrides)."""
    import os as _os

    from app.nova.core_override import GOLD_PROTECTED_LOCKED_CELLS

    cell = f"{symbol}|{nova_tf}"
    if cell in GOLD_PROTECTED_LOCKED_CELLS or cell in _SUB55_QUARANTINE_INFLIGHT or _os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    _SUB55_QUARANTINE_INFLIGHT.add(cell)

    def _apply() -> None:
        try:
            from app.nova.core_override import get_core_override_store, live_core_override_for
            from app.nova.daily_accuracy_governor import get_governor_store
            from app.nova.reactive_brain import (
                SUPER_PRIORITY_SYMBOLS,
                compute_discomfort_score,
                get_reactive_brain_trainer,
                invalidate_daily_report_cache,
            )

            ts_now = time.time()
            ts_int = int(ts_now)
            if live_core_override_for(symbol, nova_tf) is not None:
                get_core_override_store().deactivate(cell)
            get_governor_store().activate_precision_shield(
                cell,
                {
                    "before_wr_pct": round(float(wr), 1),
                    "before_pf": round(float(pf), 2),
                    "sample_n": int(n),
                    "aplus_only": True,
                    "exclude_from_sim": True,
                    "full_window_quarantine": True,
                    "sub55_immediate_quarantine": True,
                    "retest_after_ts": ts_int + 6 * 3600,
                },
                ts=ts_int,
            )
            base_sc = compute_discomfort_score(float(wr), float(pf), 0)
            eff_sc = min(100.0, base_sc + (20.0 if symbol.strip().upper() in SUPER_PRIORITY_SYMBOLS else 0.0))
            tr = get_reactive_brain_trainer()
            tr.store.enqueue_cell(
                symbol,
                nova_tf,
                trigger_code="SUB_55_IMMEDIATE_QUARANTINE",
                discomfort_score=eff_sc,
                now_ts=ts_now,
                force_bypass_cooldown=True,
                tf_sec=int(TF_SEC_MAP.get(nova_tf, 900)),
                priority_tier_override=-1,
            )
            _NOVA_EVAL_CACHE.pop((symbol, nova_tf), None)
            _FAST_FP_CACHE.pop((symbol, nova_tf), None)
            _LEADERBOARD_CACHE.clear()
            invalidate_daily_report_cache(clear_warm_snapshot=False)
        except Exception as exc:
            logger.debug("[SUB55-GUARD] %s failed: %s", cell, exc)
        finally:
            _SUB55_QUARANTINE_INFLIGHT.discard(cell)

    try:
        loop.run_in_executor(None, _apply)
    except Exception:
        _SUB55_QUARANTINE_INFLIGHT.discard(cell)


def _chain_one_open_per_side_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pure causal `one_open_per_side` chaining matching `ledger.split_active_slot_rows`."""
    ordered = sorted(rows, key=lambda row: int(row.get("bar_ts") or 0))
    out: list[dict[str, Any]] = []
    side_busy_until: dict[str, int] = {"BUY": -1, "SELL": -1}
    side_has_open: dict[str, bool] = {"BUY": False, "SELL": False}
    for row in ordered:
        d_side = "SELL" if str(row.get("direction") or "BUY").upper() == "SELL" else "BUY"
        b_ts = int(row.get("bar_ts") or 0)
        if side_has_open[d_side] or (side_busy_until[d_side] > 0 and b_ts < side_busy_until[d_side]):
            continue
        out.append(row)
        res_ts = row.get("resolved_ts")
        if str(row.get("outcome") or "").upper() == "OPEN" or not res_ts:
            side_has_open[d_side] = True
        else:
            side_busy_until[d_side] = int(res_ts)
    return out


def _format_nova_signals_payload(
    *,
    spec: InstrumentSpec,
    requested_timeframe: str,
    nova_tf: str,
    is_projected: bool,
    projection_note_tr: Optional[str],
    range_key: str,
    window_start_ts: int,
    cfg: dict[str, Any],
    eval_pack: dict[str, Any],
) -> dict[str, Any]:
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    aplus_only = bool(cfg.get("aplus_only", False))
    res = eval_pack["res"]
    # 1G on a 1h/4h chart used to keep only 2-4 signals: always show at least MIN_VISIBLE_BARS bars of history.
    window_start_ts = min(int(window_start_ts), int(time.time()) - MIN_VISIBLE_BARS * TF_SEC_MAP.get(nova_tf, 900))
    all_sigs = eval_pack["all_sigs"]
    persisted_all = eval_pack.get("persisted_active", eval_pack["persisted_all"])

    visible_all_sigs = [s for s in all_sigs if s.get("quality_grade") == "A+"] if aplus_only else all_sigs
    persisted_filtered = (
        [s for s in persisted_all if s.get("quality_grade") == "A+"] if aplus_only else persisted_all
    )
    tf_sec_v = TF_SEC_MAP.get(nova_tf, 900)
    if len(persisted_filtered) > 0 and tf_sec_v >= 1800:  # 30m / 1h / 4h: sparse by nature; fast TFs keep the range
        floor_ts = int(time.time()) - MAX_VISIBLE_LOOKBACK_BARS * tf_sec_v
        k = min(MIN_VISIBLE_SIGNALS, len(persisted_filtered))
        kth_ts = int(sorted(int(z["bar_ts"]) for z in persisted_filtered)[-k])
        marker_start_ts = min(int(window_start_ts), max(kth_ts, floor_ts))
    else:
        marker_start_ts = int(window_start_ts)
    # markers use the signal-count window; range statistics keep the requested range
    persisted_in_range = [s for s in persisted_filtered if int(s["bar_ts"]) >= marker_start_ts]

    # Honest accuracy: only signals recorded live (OPEN, right after their bar closed, after the engine version went
    # live) count. Replayed history overlaps the calibration period: shown apart, labelled in-sample, never as the
    # badge. The registry's own blind-test evidence is never presented as this chart's accuracy.
    cutoff_ts = int(eval_pack.get("calibration_cutoff_ts") or 0)
    for sg in persisted_filtered:
        sg["is_oos"] = bool(sg.get("is_live_forward")) or (cutoff_ts > 0 and int(sg["bar_ts"]) >= cutoff_ts)
    forward_all = [s for s in persisted_filtered if s.get("is_live_forward")]
    forward_in_range = [s for s in forward_all if int(s["bar_ts"]) >= window_start_ts]
    oos_replay = [s for s in persisted_filtered if s["is_oos"] and not s.get("is_live_forward")]
    in_sample = [s for s in persisted_filtered if not s["is_oos"]]
    fwd_stats = summarize_nova_signals(forward_all)
    range_stats = summarize_nova_signals(forward_in_range)
    oos_replay_stats = summarize_nova_signals(oos_replay)
    oos_all_stats = summarize_nova_signals(forward_all + oos_replay)
    in_sample_stats = summarize_nova_signals(in_sample)
    last_sig = (persisted_filtered or visible_all_sigs)[-1] if (persisted_filtered or visible_all_sigs) else None

    self_heal: Optional[dict[str, Any]] = None
    try:
        atr_by_id = {str(z.get("id")): z.get("structural_atr_px") for z in all_sigs}
        for z in persisted_in_range:
            if not z.get("structural_atr_px") and atr_by_id.get(str(z.get("id"))):
                z["structural_atr_px"] = atr_by_id[str(z.get("id"))]
        annotate_self_healing(spec.symbol, spec.asset_class, nova_tf, persisted_in_range)
        self_heal = self_healing_series_telemetry(spec.symbol, spec.asset_class, nova_tf)
    except Exception as exc:  # pragma: no cover
        logger.warning("[SELF-HEAL] telemetry %s %s: %s", spec.symbol, nova_tf, exc)

    ev = res.get("slot_evidence") or {}
    from app.nova.core_override import blend_override_holdout_with_live_stats, live_core_override_for
    from app.nova.daily_accuracy_governor import live_precision_shield_for

    min_disp_n = min_display_accuracy_sample(nova_tf)
    live_ov_row = live_core_override_for(spec.symbol, nova_tf)
    act_fp_cur = str(eval_pack.get("slot_fp") or "")
    ps_obj = (
        res.get("precision_shield")
        or eval_pack.get("precision_shield")
        or (live_precision_shield_for(spec.symbol, nova_tf) if act_fp_cur else None)
    )
    is_shielded_sig = bool(isinstance(ps_obj, dict) and bool(ps_obj.get("active", True)) and live_ov_row is None)

    if (is_shielded_sig or live_ov_row is not None) and act_fp_cur:
        forward_all = [s for s in forward_all if str(s.get("slot_fp") or "") == act_fp_cur]
        forward_in_range = [s for s in forward_all if int(s["bar_ts"]) >= window_start_ts]
        oos_replay = [
            s
            for s in oos_replay
            if str(s.get("slot_fp") or "") == act_fp_cur
        ]
        fwd_stats = summarize_nova_signals(forward_all)
        range_stats = summarize_nova_signals(forward_in_range)
        oos_replay_stats = summarize_nova_signals(oos_replay)
        oos_all_stats = summarize_nova_signals(forward_all + oos_replay)

    ov_blended: Optional[dict[str, Any]] = None
    if live_ov_row is not None and int(oos_all_stats.get("count") or 0) < max(OOS_CONFIDENT_MIN, min_disp_n):
        ov_act_ts = int(live_ov_row.get("activated_ts") or 0)
        post_promo_rs = [
            float(s.get("realized_r", s.get("net_r", 0.0)) or 0.0)
            for s in forward_all
            if s.get("outcome") in ("TP_HIT", "SL_HIT")
            and ((not act_fp_cur) or str(s.get("slot_fp") or "") == act_fp_cur)
            and (ov_act_ts <= 0 or int(s.get("bar_ts") or 0) >= ov_act_ts)
        ]
        ov_blended = blend_override_holdout_with_live_stats(post_promo_rs, live_ov_row)

    display_stats: Optional[dict[str, Any]]
    # Badge: live-forward alone only once it is statistically meaningful (>= FORWARD_PRIMARY_MIN); until then the
    # pooled post-cutoff sample (live-forward + post-cutoff replay) so 3 fresh live trades never hide 20-45 OOS
    # results (the old "0% [3]" distortion). For newly promoted per-cell overrides with < min_disp_n post-promotion ledger
    # rows so far, blend post-promotion live-forward rows with the override's untouched blind holdout OOS stats.
    # Standing Phase-2A honesty invariant: NEVER fall back to static `nova_registry.json` calibration evidence on `/api/nova/signals`.
    if range_stats["count"] >= FORWARD_PRIMARY_MIN:
        display_stats = range_stats
        accuracy_scope_tr = f"Canlı İleri Test · {range_key}"
    elif fwd_stats["count"] >= FORWARD_PRIMARY_MIN:
        display_stats = fwd_stats
        accuracy_scope_tr = "Canlı İleri Test · Tümü"
    elif ov_blended is not None and int(ov_blended["count"]) >= max(int(oos_all_stats.get("count") or 0), MIN_FORWARD_RESOLVED):
        display_stats = ov_blended
        accuracy_scope_tr = (
            f"Doğrulanmış Kör Test + Canlı (canlı {ov_blended['live_count']} + kör test {ov_blended['holdout_count']})"
        )
    elif oos_all_stats["count"] >= MIN_FORWARD_RESOLVED:
        display_stats = oos_all_stats
        accuracy_scope_tr = (
            f"Kalibrasyon Sonrası (OOS · canlı {fwd_stats['count']} + tekrar {oos_replay_stats['count']})"
        )
    else:
        display_stats = None
        accuracy_scope_tr = f"OOS Ölçülüyor ({oos_all_stats['count']}/{min_disp_n} sonuç)"

    raw_sample_accuracy_pct: Optional[float] = float(display_stats["win_rate_pct"]) if display_stats else None
    resolved_count = int(display_stats["count"]) if display_stats else int(oos_all_stats.get("count") or 0)
    low_sample = bool(resolved_count < OOS_CONFIDENT_MIN)
    if display_stats is not None and low_sample and "düşük örneklem" not in accuracy_scope_tr:
        accuracy_scope_tr += " · düşük örneklem"

    from app.nova.core_override import GOLD_PROTECTED_LOCKED_CELLS

    if (
        not is_shielded_sig
        and f"{spec.symbol}|{nova_tf}" not in GOLD_PROTECTED_LOCKED_CELLS
        and resolved_count >= min_disp_n
        and raw_sample_accuracy_pct is not None
        and float(raw_sample_accuracy_pct) < 55.0
    ):
        _schedule_sub55_auto_quarantine(
            spec.symbol,
            nova_tf,
            float(raw_sample_accuracy_pct),
            float((display_stats or {}).get("profit_factor") or 0.0),
            int(resolved_count),
        )
        is_shielded_sig = True
        accuracy_pct: Optional[float] = None
        raw_sample_accuracy_pct = None
        profit_factor: Optional[float] = None
        low_sample = True
        display_badge_tr = "🛡️ Eğitiliyor"
        accuracy_scope_tr = "Kalkan · Yeniden Eğitiliyor"
    elif is_shielded_sig and (
        resolved_count < min_disp_n or (raw_sample_accuracy_pct is not None and raw_sample_accuracy_pct < 58.0)
    ):
        accuracy_pct = None
        raw_sample_accuracy_pct = None
        profit_factor = None
        low_sample = True
        display_badge_tr = "🛡️ Eğitiliyor"
        accuracy_scope_tr = "Kalkan · Yeniden Eğitiliyor"
    elif resolved_count < min_disp_n:
        accuracy_pct = None
        profit_factor = None
        low_sample = True
        display_badge_tr = f"⏳ Kalibre ({resolved_count}/{min_disp_n})" if resolved_count >= 1 else "⏳ Ölçülüyor"
    else:
        accuracy_pct = float(display_stats["win_rate_pct"]) if display_stats else None
        profit_factor = float(display_stats["profit_factor"]) if display_stats else None
        display_badge_tr = (
            f"%{round(accuracy_pct)} · PF {profit_factor:.2f}"
            if (accuracy_pct is not None and profit_factor is not None)
            else (f"%{round(accuracy_pct)}" if accuracy_pct is not None else "⏳ Ölçülüyor")
        )
    try:
        from app.nova.reactive_brain import get_reactive_brain_store

        cur_brain_gen = int(get_reactive_brain_store().brain_generation())
    except Exception:
        cur_brain_gen = 1
    try:
        from app.nova.daily_accuracy_governor import (
            INTRADAY_BLEED_MAX_PF,
            INTRADAY_BLEED_MAX_WR,
            INTRADAY_FWD_MIN_TRADES,
        )

        if (
            int(fwd_stats.get("count") or 0) >= INTRADAY_FWD_MIN_TRADES
            and float(fwd_stats.get("win_rate_pct") or 100.0) < INTRADAY_BLEED_MAX_WR
            and float(fwd_stats.get("profit_factor") or 99.0) < INTRADAY_BLEED_MAX_PF
        ):
            _schedule_intraday_bleeding_cell_heal(spec, nova_tf)
    except Exception:
        pass
    acc_txt = (
        f"İsabet %{round(accuracy_pct)} (PF {profit_factor:.2f}, {accuracy_scope_tr} n={display_stats['count']})"
        if display_stats is not None and accuracy_pct is not None and profit_factor is not None
        else accuracy_scope_tr
    )

    status_tr = (
        f"✦ NOVA V8 · {res.get('council_title_tr') or (tf_tr + ' Bağımsız AI Konseyi')} ({res.get('xray', {}).get('specialists_tr', '')}) · {acc_txt} · "
        f"Geçmiş tekrar (örneklem-içi) n={in_sample_stats['count']}"
    )

    return {
        "enabled": True,
        "engine_id": NOVA_ENGINE_ID,
        "engine_version": NOVA_ENGINE_VERSION,
        "symbol": spec.symbol,
        "asset_group": res.get("asset_group"),
        "micro_profile": res.get("micro_profile"),
        "requested_timeframe": requested_timeframe,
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
        "ai_cortex": eval_pack["ai_cortex"],
        "xray": res.get("xray"),
        "paper_outcomes_applied": eval_pack["paper_outcomes_applied"],
        "accuracy_pct": accuracy_pct,
        "raw_sample_accuracy_pct": raw_sample_accuracy_pct,
        "profit_factor": profit_factor,
        "resolved_count": resolved_count,
        "min_display_sample": min_disp_n,
        "low_sample": low_sample,
        "shield_active": is_shielded_sig,
        "display_badge_tr": display_badge_tr,
        "brain_generation": cur_brain_gen,
        "visible_window_start_ts": marker_start_ts,
        "range_window_start_ts": window_start_ts,
        "accuracy_scope_tr": accuracy_scope_tr,
        "stats": display_stats if display_stats is not None else oos_all_stats,
        "stats_range": range_stats,
        "stats_full_window": oos_all_stats,
        "stats_live_forward": fwd_stats,
        "stats_oos_replay": oos_replay_stats,
        "stats_in_sample": in_sample_stats,
        "in_sample_note_tr": "Kalibrasyon dönemindeki geçmiş tekrar örneklem-içidir: isabet olarak sayılmaz.",
        "forward_start_ts": int(eval_pack.get("forward_start_ts") or 0),
        "calibration_cutoff_ts": cutoff_ts,
        "superseded_live_rows": int(eval_pack.get("superseded_live_rows") or 0),
        "superseded_note_tr": (
            "Önceki (değiştirilmiş) yapılandırmaların canlı kayıtları öğrenme hafızasında saklanır; aktif slotun isabetine katılmaz."
        ),
        "total_signals_available": len(persisted_filtered or visible_all_sigs),
        "last_signal": last_sig,
        "signals": persisted_in_range,
        "self_healing": self_heal,
        "precision_shield": ps_obj,
    }


def _build_disabled_payload(
    spec: InstrumentSpec,
    timeframe: str,
    nova_tf: str,
    tf_tr: str,
    is_projected: bool,
    projection_note_tr: Optional[str],
    range_key: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    empty_st = summarize_nova_signals([])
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
        "accuracy_pct": 0.0,
        "profit_factor": 0.0,
        "resolved_count": 0,
        "accuracy_scope_tr": "Pasif",
        "stats": empty_st,
        "stats_range": empty_st,
        "stats_full_window": empty_st,
        "total_signals_available": 0,
        "last_signal": None,
        "signals": [],
    }


# `/state` aggregates (whole-ledger summary, adaptive weights, post-mortems, paper learning) are computed in the
# background and served from this snapshot, so the endpoint never queues behind engine evaluations in the
# thread pool. A cold start waits at most STATE_COLD_WAIT_SEC, then answers with `state_parts_pending: true`.
STATE_PARTS_TTL_SEC = 20.0
STATE_COLD_WAIT_SEC = 0.10
_STATE_PARTS: dict[str, Any] = {"ts": 0.0, "ledger": None, "weights": None, "ai": None, "paper": None}
_STATE_PARTS_TASK: Optional[asyncio.Task[None]] = None


async def _refresh_state_parts(now_ts: float) -> None:
    ledger_rep, weights_pack, recent_ai, paper_rep = await asyncio.gather(
        asyncio.to_thread(forward_ledger_summary_sync),
        _get_cached_adaptive_weights(now_ts),
        asyncio.to_thread(list_recent_ai_postmortems_sync, 12),
        asyncio.to_thread(paper_learning_summary_sync),
    )
    _STATE_PARTS.update({"ts": time.time(), "ledger": ledger_rep, "weights": weights_pack, "ai": recent_ai, "paper": paper_rep})


def _schedule_state_parts_refresh(now_ts: float) -> Optional[asyncio.Task[None]]:
    global _STATE_PARTS_TASK
    if _STATE_PARTS_TASK is not None and not _STATE_PARTS_TASK.done():
        return _STATE_PARTS_TASK
    if _STATE_PARTS["ledger"] is not None and (now_ts - float(_STATE_PARTS["ts"])) <= STATE_PARTS_TTL_SEC:
        return None
    _STATE_PARTS_TASK = asyncio.create_task(_refresh_state_parts(now_ts))
    _BG_AI_TASKS.add(_STATE_PARTS_TASK)
    _STATE_PARTS_TASK.add_done_callback(_BG_AI_TASKS.discard)
    return _STATE_PARTS_TASK


@router.get("/state")
async def get_nova_state() -> dict[str, Any]:
    cfg = await get_nova_config()
    reg = load_nova_registry()
    now_ts = time.time()
    backfill_rep = _schedule_paper_backfill(now_ts)
    task = _schedule_state_parts_refresh(now_ts)
    if _STATE_PARTS["ledger"] is None and task is not None:
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=STATE_COLD_WAIT_SEC)
        except (asyncio.TimeoutError, Exception):
            pass
    parts_pending = _STATE_PARTS["ledger"] is None
    ledger_rep = _STATE_PARTS["ledger"] or {"forward_stats": summarize_nova_signals([]), "all_recorded_stats": summarize_nova_signals([]), "recent_signals": []}
    weights_pack = _STATE_PARTS["weights"] or {}
    recent_ai = _STATE_PARTS["ai"] or []
    paper_rep = _STATE_PARTS["paper"] or {"engine_version": NOVA_ENGINE_VERSION, "total_paper_outcomes": 0, "recent_outcomes": []}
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
                        "adaptive_weight": resolve_specialist_weight(weights_pack, "", tf_s, str(sp.get("family")), namespace_for_asset_group(str(slot.get("asset_group") or "")))[0],
                        "adaptive_status_tr": resolve_specialist_weight(weights_pack, "", tf_s, str(sp.get("family")), namespace_for_asset_group(str(slot.get("asset_group") or "")))[1],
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
            "paper_outcomes_sampled": weights_pack.get("paper_outcomes_sampled", 0),
            "ledger_outcomes_sampled": weights_pack.get("ledger_outcomes_sampled", 0),
            "total_resolved_sampled": weights_pack.get("total_resolved_sampled", 0),
            "specialists": weights_pack.get("by_spec") or {},
        },
        "paper_learning": {**paper_rep, "last_backfill": backfill_rep},
        "ai_postmortems": recent_ai,
        "slots": slots_out,
        "state_parts_pending": parts_pending,
        "state_parts_age_sec": None if parts_pending else round(max(0.0, now_ts - float(_STATE_PARTS["ts"])), 1),
        **ledger_rep,
    }


@router.post("/config")
async def post_nova_config(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    cfg = await update_nova_config(body or {})
    invalidate_nova_eval_cache()
    return {"ok": True, "config": cfg}


import concurrent.futures as _cf

_LEADERBOARD_CACHE: dict[Any, tuple[float, int, dict[str, Any]]] = {}
_LEADERBOARD_TTL_SEC = 20.0
_LEADERBOARD_STALE_MAX_SEC = 86400.0
_LEADERBOARD_WARM_RUNNING: set[str] = set()
_LEADERBOARD_REFRESHING_KEYS: set[Any] = set()
_LEADERBOARD_EXECUTOR = _cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="nova_lb")
_FAST_FP_CACHE: dict[tuple[str, str], tuple[float, str]] = {}


def _fast_active_slot_fp(sym: str, asset_class: str, nova_tf: str) -> str:
    now = time.time()
    hit = _FAST_FP_CACHE.get((sym, nova_tf))
    if hit is not None and (now - hit[0]) < 30.0:
        return hit[1]
    fp = active_slot_fingerprint(sym, asset_class, nova_tf)
    _FAST_FP_CACHE[(sym, nova_tf)] = (now, fp)
    return fp


def _query_fast_leaderboard_sources_sync(
    nova_tf: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Fast (<12ms) non-blocking read-only query of `nova_signal_ledger`, latest per-symbol `v101_daily_accuracy`,
    and `v126_precision_shield` / `nova_daily_brain_events` baseline stats for `nova_tf`.
    Returns `(ledger_rows_by_symbol, governor_stats_by_symbol, shield_baseline_by_symbol)`.
    """
    import json as _json
    from pathlib import Path as _Path
    from app.nova.config_state import nova_db_path, open_ro_conn_sync
    from app.nova.core_override import _resolve_active_override_db_path

    db_file = _resolve_active_override_db_path() or nova_db_path()
    ledger_by_sym: dict[str, list[dict[str, Any]]] = {}
    gov_by_sym: dict[str, dict[str, Any]] = {}
    shield_by_sym: dict[str, dict[str, Any]] = {}
    conn = open_ro_conn_sync(_Path(db_file))
    if conn is None:
        return ledger_by_sym, gov_by_sym, shield_by_sym

    try:
        try:
            rows = conn.execute(
                """
                SELECT symbol, bar_ts, direction, outcome, realized_r, resolved_ts, is_live_forward, slot_fp
                FROM nova_signal_ledger
                WHERE timeframe = ?
                """,
                (nova_tf,),
            ).fetchall()
            for r in rows:
                s_k = str(r["symbol"] or "").strip().upper()
                if s_k:
                    ledger_by_sym.setdefault(s_k, []).append(dict(r))
            for s_rows in ledger_by_sym.values():
                s_rows.sort(key=lambda z: int(z.get("bar_ts") or 0))
        except Exception:
            pass

        try:
            # Query latest finished governor measurement PER SYMBOL so a partial run never hides GBPJPY or core pairs
            g_rows = conn.execute(
                """
                SELECT da.symbol, da.stats_json
                FROM v101_daily_accuracy da
                JOIN v101_daily_runs dr ON dr.run_id = da.run_id
                WHERE dr.finished_ts IS NOT NULL AND da.timeframe = ?
                ORDER BY da.run_id ASC
                """,
                (nova_tf,),
            ).fetchall()
            for gr in g_rows:
                s_k = str(gr["symbol"] or "").strip().upper()
                try:
                    parsed = _json.loads(str(gr["stats_json"] or "{}"))
                    if isinstance(parsed, dict) and parsed:
                        gov_by_sym[s_k] = parsed
                except Exception:
                    pass
        except Exception:
            pass

        try:
            suffix = f"|{nova_tf}"
            sh_rows = conn.execute(
                "SELECT cell, activated_ts, stats_json FROM v126_precision_shield WHERE active = 1 AND cell LIKE ?",
                (f"%{suffix}",),
            ).fetchall()
            for sr in sh_rows:
                ck = str(sr["cell"] or "")
                if ck.endswith(suffix):
                    s_k = ck[: -len(suffix)].strip().upper()
                    try:
                        st_p = _json.loads(str(sr["stats_json"] or "{}"))
                    except Exception:
                        st_p = {}
                    shield_by_sym[s_k] = {
                        "active": True,
                        "activated_ts": int(sr["activated_ts"] or 0),
                        **(st_p if isinstance(st_p, dict) else {}),
                    }
        except Exception:
            pass
    finally:
        conn.close()
    return ledger_by_sym, gov_by_sym, shield_by_sym


def _schedule_leaderboard_bg_warm(nova_tf: str, cfg: dict[str, Any]) -> None:
    """Lazily warms core instruments missing from `_NOVA_EVAL_CACHE` for `nova_tf` without blocking HTTP response."""
    if nova_tf in _LEADERBOARD_WARM_RUNNING:
        return
    cfg_sig = _config_eval_signature(cfg)
    missing = [
        sym
        for sym in _core_prewarm_symbols()
        if (sym, nova_tf) not in _NOVA_EVAL_CACHE
        or _NOVA_EVAL_CACHE[(sym, nova_tf)].get("cfg_sig") != cfg_sig
    ]
    if not missing:
        return
    _LEADERBOARD_WARM_RUNNING.add(nova_tf)

    async def _warm_tf() -> None:
        try:
            for sym in missing:
                try:
                    await wait_for_foreground_idle()
                    spec = resolve_any_80_instrument(sym)
                    async with _bg_warm_semaphore():
                        await _compute_full_nova_slot_async(
                            spec, nova_tf, cfg, time.time(), allow_stale_while_revalidate=True
                        )
                    await asyncio.sleep(0.01)
                except Exception:
                    pass
        finally:
            _LEADERBOARD_WARM_RUNNING.discard(nova_tf)
            for ck in list(_LEADERBOARD_CACHE.keys()):
                if ck == nova_tf or (isinstance(ck, tuple) and ck[0] == nova_tf):
                    _LEADERBOARD_CACHE.pop(ck, None)

    t = asyncio.create_task(_warm_tf())
    _BG_AI_TASKS.add(t)
    t.add_done_callback(_BG_AI_TASKS.discard)


def _confidence_tier_tr_for(
    resolved_cnt: int,
    acc_pct: Optional[float],
    *,
    min_n: int = MIN_DISPLAY_ACCURACY_SAMPLE,
    shield_active: bool = False,
) -> str:
    if shield_active and (acc_pct is None or resolved_cnt < min_n):
        return "Kalkan · Yeniden Eğitiliyor"
    if acc_pct is None or resolved_cnt < min_n:
        return "Kalibre Ediliyor" if resolved_cnt >= 1 else "Ölçülüyor"
    if resolved_cnt >= 20:
        return "Yüksek Güven"
    return "Doğrulanmış"


def _build_timeframe_leaderboard_sync(
    requested_timeframe: str,
    nova_tf: str,
    cfg: dict[str, Any],
    *,
    is_projected: bool = False,
    projection_note_tr: Optional[str] = None,
    range_key: str = "1H",
    ram_only: bool = False,
) -> dict[str, Any]:
    from app.market.feed import market_feed
    from app.market.instruments import (
        INSTRUMENTS,
        POOL_80_INSTRUMENTS,
        canonical_market_rank_key,
        market_cap_rank_for,
    )
    from app.market.multi_exchange_collector import multi_exchange_collector

    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    aplus_only = bool(cfg.get("aplus_only", False))
    cfg_sig = _config_eval_signature(cfg)
    reg = load_nova_registry() or {}
    reg_cutoff = int(reg.get("calibration_cutoff_ts") or 0)
    pair_slots = reg.get("pair_slots") or {}
    days = RANGE_DAYS_MAP.get(range_key, 7)
    window_start_ts = int(time.time() - days * 86400)

    if ram_only:
        ledger_by_sym, gov_by_sym, shield_by_sym = {}, {}, {}
        try:
            from app.nova.daily_accuracy_governor import get_governor_store

            suffix = f"|{nova_tf}"
            for ck_m, (_ts_m, sh_m) in list(get_governor_store()._shield_cache.items()):
                if ck_m.endswith(suffix) and isinstance(sh_m, dict) and bool(sh_m.get("active", True)):
                    shield_by_sym[ck_m[: -len(suffix)].strip().upper()] = dict(sh_m)
        except Exception:
            pass
    else:
        ledger_by_sym, gov_by_sym, shield_by_sym = _query_fast_leaderboard_sources_sync(nova_tf)
    core_ticks = {t.symbol: t for t in market_feed.latest_ticks()}

    all_specs: list[InstrumentSpec] = list(INSTRUMENTS.values()) + [
        sp for sym, sp in POOL_80_INSTRUMENTS.items() if sym not in INSTRUMENTS
    ]

    from app.nova.core_override import (
        all_live_overrides_map,
        apply_core_override,
        blend_override_holdout_with_live_stats,
    )
    from app.nova.ledger import _augment_runtime_gold_slot, _merge_override_dict_pure

    min_n = min_display_accuracy_sample(nova_tf)
    live_ov_map_lb = all_live_overrides_map()
    try:
        from app.nova.reactive_brain import get_reactive_brain_store

        cur_brain_gen = int(get_reactive_brain_store().brain_generation())
    except Exception:
        cur_brain_gen = 1

    items: list[dict[str, Any]] = []
    for spec in all_specs:
        sym = spec.symbol
        sym_u = sym.strip().upper()
        acc_pct: Optional[float] = None
        pf_val: Optional[float] = None
        net_r_val: Optional[float] = None
        resolved_cnt: int = 0
        open_cnt: int = 0
        last_dir: Optional[str] = None
        last_sig_ts: Optional[int] = None

        c_tk = core_ticks.get(sym)
        p_tk = multi_exchange_collector.tickers.get(sym)
        vol_24h_usd = float(
            (c_tk.volume_24h if c_tk and float(c_tk.volume_24h or 0.0) > 0 else 0.0)
            or (p_tk.volume_24h_usd if p_tk and float(p_tk.volume_24h_usd or 0.0) > 0 else 0.0)
        )
        mcap_rank = market_cap_rank_for(sym, spec.asset_class)

        ov_row_lb = live_ov_map_lb.get(f"{sym}|{nova_tf}")
        sh_meta_lb = shield_by_sym.get(sym_u)
        is_shielded = bool((sh_meta_lb is not None) and (ov_row_lb is None))
        active_fp = (
            _fast_active_slot_fp(sym, spec.asset_class, nova_tf)
            if (is_shielded or ov_row_lb is not None or sym_u in ledger_by_sym or (sym, nova_tf) in _NOVA_EVAL_CACHE)
            else ""
        )

        raw_p_slot = pair_slots.get(f"{sym}|{nova_tf}") if isinstance(pair_slots, dict) else None
        base_p_slot = raw_p_slot if isinstance(raw_p_slot, dict) else get_slot_config(sym, resolve_asset_group(sym, spec.asset_class), nova_tf)
        p_slot = _augment_runtime_gold_slot(sym, nova_tf, _merge_override_dict_pure(base_p_slot, sym, ov_row_lb) if ov_row_lb is not None else apply_core_override(base_p_slot, sym, nova_tf))
        ov_meta_lb = p_slot.get("core_override") if isinstance(p_slot.get("core_override"), dict) else None
        ov_cut_lb = int((ov_meta_lb or {}).get("holdout_start_ts") or 0)
        slot_cutoff = ov_cut_lb if ov_cut_lb > 0 else int((p_slot or {}).get("calibration_cutoff_ts") or reg_cutoff or 0)

        # 1. In-memory `_NOVA_EVAL_CACHE` (sub-millisecond, exact chart badge parity; skip stale slot_fp cache!)
        mem_hit = _NOVA_EVAL_CACHE.get((sym, nova_tf))
        has_mem_fp = isinstance(mem_hit, dict) and ("slot_fp" in mem_hit)
        mem_fp = str((mem_hit or {}).get("slot_fp") or "")
        mem_fp_ok = (not has_mem_fp and not is_shielded and ov_row_lb is None) or (not active_fp) or (mem_fp == active_fp)
        if mem_hit is not None and mem_hit.get("cfg_sig") == cfg_sig and mem_fp_ok:
            p_rows = mem_hit.get("persisted_active") or mem_hit.get("persisted_all") or mem_hit.get("all_sigs") or []
            if aplus_only:
                p_rows = [s for s in p_rows if s.get("quality_grade") == "A+"]
            if (is_shielded or ov_row_lb is not None) and active_fp:
                p_rows = [
                    s
                    for s in p_rows
                    if str(s.get("slot_fp") or "") == active_fp
                ]
            eff_cut = int(mem_hit.get("calibration_cutoff_ts") or slot_cutoff or 0)
            open_cnt = sum(1 for s in p_rows if str(s.get("outcome") or "OPEN") == "OPEN")
            fwd = [s for s in p_rows if s.get("is_live_forward")]
            fwd_rng = [s for s in fwd if int(s.get("bar_ts") or 0) >= window_start_ts]
            oos_rep = [
                s
                for s in p_rows
                if not s.get("is_live_forward") and (eff_cut <= 0 or int(s.get("bar_ts") or 0) >= eff_cut)
            ]
            rng_st = summarize_nova_signals(fwd_rng)
            fwd_st = summarize_nova_signals(fwd)
            oos_st = summarize_nova_signals(fwd + oos_rep)
            if int(rng_st.get("count") or 0) >= FORWARD_PRIMARY_MIN:
                chosen = rng_st
            elif int(fwd_st.get("count") or 0) >= FORWARD_PRIMARY_MIN:
                chosen = fwd_st
            else:
                chosen = oos_st
            resolved_cnt = int(chosen.get("count") or 0)
            if resolved_cnt >= 1:
                acc_pct = round(float(chosen.get("win_rate_pct") or 0.0), 1)
                pf_val = round(float(chosen.get("profit_factor") or 0.0), 2)
                net_r_val = round(float(chosen.get("net_r") or 0.0), 2)
            if p_rows:
                d_last = str(p_rows[-1].get("direction") or "").upper()
                if d_last in ("BUY", "SELL"):
                    last_dir = d_last
                b_last = int(p_rows[-1].get("bar_ts") or 0)
                if b_last > 0:
                    last_sig_ts = b_last

        # 2. Active-slot `nova_signal_ledger` OOS rows (`slot_fp`-matched)
        if acc_pct is None and sym_u in ledger_by_sym:
            l_rows = ledger_by_sym[sym_u]
            valid_oos: list[dict[str, Any]] = []
            for lr in l_rows:
                is_fwd = bool(lr.get("is_live_forward"))
                r_fp = str(lr.get("slot_fp") or "")
                b_ts = int(lr.get("bar_ts") or 0)
                if is_shielded or ov_row_lb is not None:
                    if active_fp and r_fp != active_fp:
                        continue
                else:
                    if active_fp and r_fp and r_fp != active_fp:
                        continue
                if is_fwd or slot_cutoff <= 0 or b_ts >= slot_cutoff:
                    valid_oos.append(lr)
            from app.nova.crypto_engine import is_crypto_fast_chop_protected_cell
            from app.nova.fx_index_fast_gate import is_fx_index_silver_fast_protected_cell
            from app.nova.unified_ai_core import is_core_slot

            cell_one_open_lb = (
                bool((p_slot or {}).get("one_open_per_side"))
                or is_core_slot(p_slot or {})
                or (sym == "XAUUSD" and nova_tf in ("5m", "10m", "15m"))
                or is_crypto_fast_chop_protected_cell(sym, resolve_asset_group(sym, spec.asset_class), nova_tf)
                or is_fx_index_silver_fast_protected_cell(sym, spec.asset_class, nova_tf)
            )
            if cell_one_open_lb and len(valid_oos) > 1:
                valid_oos = _chain_one_open_per_side_rows(valid_oos)
            open_cnt = sum(1 for r in valid_oos if str(r.get("outcome") or "OPEN") == "OPEN")
            if l_rows and last_dir is None:
                d_last = str(l_rows[-1].get("direction") or "").upper()
                if d_last in ("BUY", "SELL"):
                    last_dir = d_last
                b_last = int(l_rows[-1].get("bar_ts") or 0)
                if b_last > 0:
                    last_sig_ts = b_last
            resolved_oos = [r for r in valid_oos if str(r.get("outcome") or "") in ("TP_HIT", "SL_HIT")]
            if resolved_oos:
                st_l = summarize_nova_signals(resolved_oos)
                resolved_cnt = int(st_l.get("count") or 0)
                if resolved_cnt >= 1:
                    acc_pct = round(float(st_l.get("win_rate_pct") or 0.0), 1)
                    pf_val = round(float(st_l.get("profit_factor") or 0.0), 2)
                    net_r_val = round(float(st_l.get("net_r") or 0.0), 2)

        # 2b. Promoted per-cell `core_override` with < min_n post-promotion ledger rows:
        #     blend post-promotion live-forward rows with untouched blind `evidence["holdout"]` immediately!
        if ov_row_lb is not None and resolved_cnt < max(OOS_CONFIDENT_MIN, min_n):
            ov_act_ts = int(ov_row_lb.get("activated_ts") or 0)
            l_rows_ov = ledger_by_sym.get(sym_u, [])
            post_promo_rs = [
                float(lr.get("realized_r") or 0.0)
                for lr in l_rows_ov
                if bool(lr.get("is_live_forward"))
                and str(lr.get("outcome") or "") in ("TP_HIT", "SL_HIT")
                and ((not active_fp) or str(lr.get("slot_fp") or "") == active_fp)
                and (ov_act_ts <= 0 or int(lr.get("bar_ts") or 0) >= ov_act_ts)
            ]
            blended_lb = blend_override_holdout_with_live_stats(post_promo_rs, ov_row_lb)
            if blended_lb is not None and int(blended_lb.get("count") or 0) >= max(int(resolved_cnt), MIN_FORWARD_RESOLVED):
                resolved_cnt = int(blended_lb["count"])
                acc_pct = float(blended_lb["win_rate_pct"])
                pf_val = float(blended_lb["profit_factor"])
                net_r_val = float(blended_lb["net_r"])

        # 3 & 4. Validated pair_slots OOS + governor OOS blending/fallback when live sample is `0 <= resolved_cnt < min_n`
        #        (STRICTLY SKIPPED when `is_shielded` is True so dead pre-shield `20%–34%` numbers NEVER appear!)
        if not is_shielded and ov_row_lb is None and resolved_cnt < min_n:
            if isinstance(p_slot, dict) and isinstance(raw_p_slot, dict):
                ev_dict = p_slot.get("evidence") if isinstance(p_slot.get("evidence"), dict) else {}
                ev_oos = (
                    ev_dict.get("oos")
                    or ev_dict.get("oos_15pct")
                    or ev_dict.get("oos_30pct")
                    or ev_dict.get("dev_validation")
                    or (p_slot.get("oos") if isinstance(p_slot.get("oos"), dict) else None)
                )
                if isinstance(ev_oos, dict):
                    n_ev = int(ev_oos.get("n") or ev_oos.get("count") or 0)
                    wr_raw = ev_oos.get("wr", ev_oos.get("win_rate_pct"))
                    if n_ev >= min_n and wr_raw is not None:
                        wr_f = float(wr_raw)
                        if 0.0 < wr_f <= 1.0:
                            wr_f *= 100.0
                        pf_ev = float(ev_oos.get("pf", ev_oos.get("profit_factor", 1.0)) or 1.0)
                        net_ev = float(ev_oos.get("net_r", 0.0) or 0.0)
                        if 1 <= resolved_cnt < min_n and acc_pct is not None:
                            tot_n = n_ev + resolved_cnt
                            wins_tot = n_ev * (wr_f / 100.0) + resolved_cnt * (float(acc_pct) / 100.0)
                            acc_pct = round(100.0 * wins_tot / tot_n, 1)
                            pf_val = round((pf_ev * n_ev + float(pf_val or pf_ev) * resolved_cnt) / tot_n, 2)
                            net_r_val = round(net_ev + float(net_r_val or 0.0), 2)
                            resolved_cnt = tot_n
                        else:
                            resolved_cnt = n_ev
                            acc_pct = round(wr_f, 1)
                            pf_val = round(pf_ev, 2)
                            net_r_val = round(net_ev, 2)

            if resolved_cnt < min_n and sym_u in gov_by_sym:
                g_pack = gov_by_sym[sym_u]
                g_30 = g_pack.get("30g") if isinstance(g_pack.get("30g"), dict) else {}
                g_all = g_pack.get("oos_tum") if isinstance(g_pack.get("oos_tum"), dict) else {}
                g_pick = g_30 if int(g_30.get("count") or 0) >= min_n else g_all
                n_g = int((g_pick or {}).get("count") or 0)
                if n_g >= min_n:
                    wr_g = float(g_pick.get("win_rate_pct") or 0.0)
                    pf_g = float(g_pick.get("profit_factor") or 0.0)
                    net_g = float(g_pick.get("net_r") or 0.0)
                    if 1 <= resolved_cnt < min_n and acc_pct is not None:
                        tot_n = n_g + resolved_cnt
                        wins_tot = n_g * (wr_g / 100.0) + resolved_cnt * (float(acc_pct) / 100.0)
                        acc_pct = round(100.0 * wins_tot / tot_n, 1)
                        pf_val = round((pf_g * n_g + float(pf_val or pf_g) * resolved_cnt) / tot_n, 2)
                        net_r_val = round(net_g + float(net_r_val or 0.0), 2)
                        resolved_cnt = tot_n
                    else:
                        resolved_cnt = n_g
                        acc_pct = round(wr_g, 1)
                        pf_val = round(pf_g, 2)
                        net_r_val = round(net_g, 2)

        # V13.3 Sample Hygiene & Shield Quarantine Gate:
        # NEVER emit `before_wr_pct` (`20%`, `30%`) for shielded cells, and NEVER emit `0%`/`100%` on `n < min_n` flukes!
        from app.nova.core_override import GOLD_PROTECTED_LOCKED_CELLS

        raw_sample_acc: Optional[float] = acc_pct
        if (
            not is_shielded
            and f"{sym}|{nova_tf}" not in GOLD_PROTECTED_LOCKED_CELLS
            and int(resolved_cnt) >= min_n
            and acc_pct is not None
            and float(acc_pct) < 55.0
        ):
            _schedule_sub55_auto_quarantine(
                sym,
                nova_tf,
                float(acc_pct),
                float(pf_val or 0.0),
                int(resolved_cnt),
            )
            is_shielded = True
            acc_pct = None
            raw_sample_acc = None
            pf_val = None
            net_r_val = None
            low_s = True
            badge_tr = "🛡️ Eğitiliyor"
        elif is_shielded and (int(resolved_cnt) < min_n or (acc_pct is not None and float(acc_pct) < 58.0)):
            acc_pct = None
            raw_sample_acc = None
            pf_val = None
            net_r_val = None
            low_s = True
            badge_tr = "🛡️ Eğitiliyor"
        elif int(resolved_cnt) < min_n:
            acc_pct = None
            pf_val = None
            net_r_val = None
            low_s = True
            badge_tr = f"⏳ Kalibre ({int(resolved_cnt)}/{min_n})" if int(resolved_cnt) >= 1 else "⏳ Ölçülüyor"
        else:
            low_s = False
            badge_tr = (
                f"%{round(acc_pct)} · PF {float(pf_val):.2f}"
                if (acc_pct is not None and pf_val is not None and float(pf_val) > 0)
                else (f"%{round(acc_pct)}" if acc_pct is not None else "⏳ Ölçülüyor")
            )

        items.append(
            {
                "symbol": sym,
                "asset_class": spec.asset_class,
                "timeframe": nova_tf,
                "timeframe_label_tr": tf_tr,
                "is_projected": bool(is_projected),
                "accuracy_pct": acc_pct,
                "raw_sample_accuracy_pct": raw_sample_acc,
                "profit_factor": pf_val,
                "net_r": net_r_val,
                "resolved_count": int(resolved_cnt),
                "min_display_sample": min_n,
                "open_count": int(open_cnt),
                "low_sample": low_s,
                "shield_active": is_shielded,
                "display_badge_tr": badge_tr,
                "confidence_tier_tr": _confidence_tier_tr_for(
                    int(resolved_cnt), acc_pct, min_n=min_n, shield_active=is_shielded
                ),
                "last_signal_direction": last_dir,
                "last_direction": last_dir,
                "last_signal_ts": last_sig_ts,
                "market_cap_rank": mcap_rank,
                "volume_24h_usd": round(vol_24h_usd, 2),
            }
        )

    # Smart Statistical Ranking:
    # Tier A (0) = Confident (`resolved_count >= min_n`, `accuracy_pct != None`) -> accuracy_pct DESC, profit_factor DESC, resolved_count DESC, volume_24h_usd DESC
    # Tier C (2) = Calibrating / Shielded / Unmeasured (`accuracy_pct == None` or `resolved_count < min_n`) -> canonical Market-Cap & Liquidity rank
    def _rank_key(it: dict[str, Any]) -> tuple[Any, ...]:
        acc = it["accuracy_pct"]
        n_c = int(it["resolved_count"] or 0)
        pf_c = float(it["profit_factor"] or 0.0)
        vol_c = float(it.get("volume_24h_usd") or 0.0)
        m_key = canonical_market_rank_key(str(it["symbol"]), str(it.get("asset_class") or ""), vol_c, scope="MIXED")
        if acc is not None and n_c >= min_n:
            return (0, -float(acc), -pf_c, -n_c, -vol_c, m_key)
        return (2, 0.0, 0.0, 0, 0.0, m_key)

    items.sort(key=_rank_key)
    return {
        "ok": True,
        "timeframe": nova_tf,
        "requested_timeframe": requested_timeframe,
        "timeframe_label_tr": tf_tr,
        "is_projected": bool(is_projected),
        "projection_note_tr": projection_note_tr,
        "range_key": range_key,
        "confident_min_samples": min_n,
        "brain_generation": cur_brain_gen,
        "count": len(items),
        "items": items,
    }


@router.get("/leaderboard")
async def get_nova_timeframe_leaderboard(
    timeframe: str = Query("15m"),
    range_key: Literal["1G", "4G", "1H", "20G", "1A", "3A"] = Query("1H", alias="range"),
) -> dict[str, Any]:
    """
    Fast (<50ms) IP-safe NOVA Timeframe Signal Accuracy Leaderboard open to guests & members.
    Uses dedicated read-only threadpool + stale-while-revalidate so heavy background training/governor
    sweeps NEVER delay watchlist accuracy sorting.
    """
    cfg = await get_nova_config()
    nova_tf, is_projected, projection_note_tr = resolve_nova_timeframe(timeframe)
    now_ts = time.time()
    cache_key = (nova_tf, range_key, bool(is_projected))
    cache_hit = _LEADERBOARD_CACHE.get(cache_key)
    mem_len = len(_NOVA_EVAL_CACHE)
    if cache_hit is not None:
        age = now_ts - cache_hit[0]
        if age <= _LEADERBOARD_TTL_SEC:
            return cache_hit[2]
        if age <= _LEADERBOARD_STALE_MAX_SEC:
            if cache_key not in _LEADERBOARD_REFRESHING_KEYS:
                _LEADERBOARD_REFRESHING_KEYS.add(cache_key)

                async def _bg_refresh() -> None:
                    try:
                        loop = asyncio.get_running_loop()
                        fresh = await loop.run_in_executor(
                            _LEADERBOARD_EXECUTOR,
                            lambda: _build_timeframe_leaderboard_sync(
                                timeframe,
                                nova_tf,
                                cfg,
                                is_projected=is_projected,
                                projection_note_tr=projection_note_tr,
                                range_key=range_key,
                            ),
                        )
                        _LEADERBOARD_CACHE[cache_key] = (time.time(), len(_NOVA_EVAL_CACHE), fresh)
                    finally:
                        _LEADERBOARD_REFRESHING_KEYS.discard(cache_key)

                t_ref = asyncio.create_task(_bg_refresh())
                _BG_AI_TASKS.add(t_ref)
                t_ref.add_done_callback(_BG_AI_TASKS.discard)
            return cache_hit[2]

    async with _foreground_request_scope():
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()

        def _schedule_full_refresh() -> None:
            if cache_key in _LEADERBOARD_REFRESHING_KEYS:
                return
            _LEADERBOARD_REFRESHING_KEYS.add(cache_key)

            async def _full_bg() -> None:
                try:
                    t_bg = time.perf_counter()
                    fresh = await loop.run_in_executor(
                        _LEADERBOARD_EXECUTOR,
                        lambda: _build_timeframe_leaderboard_sync(
                            timeframe,
                            nova_tf,
                            cfg,
                            is_projected=is_projected,
                            projection_note_tr=projection_note_tr,
                            range_key=range_key,
                            ram_only=False,
                        ),
                    )
                    fresh["compute_ms"] = round((time.perf_counter() - t_bg) * 1000.0, 2)
                    _LEADERBOARD_CACHE[cache_key] = (time.time(), len(_NOVA_EVAL_CACHE), fresh)
                finally:
                    _LEADERBOARD_REFRESHING_KEYS.discard(cache_key)

            t_task = asyncio.create_task(_full_bg())
            _BG_AI_TASKS.add(t_task)
            t_task.add_done_callback(_BG_AI_TASKS.discard)

        try:
            payload = await asyncio.wait_for(
                loop.run_in_executor(
                    _LEADERBOARD_EXECUTOR,
                    lambda: _build_timeframe_leaderboard_sync(
                        timeframe,
                        nova_tf,
                        cfg,
                        is_projected=is_projected,
                        projection_note_tr=projection_note_tr,
                        range_key=range_key,
                        ram_only=False,
                    ),
                ),
                timeout=0.25,
            )
            payload["compute_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            _LEADERBOARD_CACHE[cache_key] = (now_ts, mem_len, payload)
        except asyncio.TimeoutError:
            t_ram = time.perf_counter()
            payload = _build_timeframe_leaderboard_sync(
                timeframe,
                nova_tf,
                cfg,
                is_projected=is_projected,
                projection_note_tr=projection_note_tr,
                range_key=range_key,
                ram_only=True,
            )
            payload["compute_ms"] = round((time.perf_counter() - t_ram) * 1000.0, 2)
            _LEADERBOARD_CACHE[cache_key] = (now_ts - _LEADERBOARD_TTL_SEC + 2.0, mem_len, payload)
            _schedule_full_refresh()

    if cfg.get("enabled", True):
        _schedule_leaderboard_bg_warm(nova_tf, cfg)
    return payload


@router.get("/signals")
async def get_nova_signals(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("1h"),
    range_key: Literal["1G", "4G", "1H", "20G", "1A", "3A"] = Query("1H", alias="range"),
) -> dict[str, Any]:
    """Sub-2ms cached / timeframe-native non-blocking NOVA V5 signal pack + verified accuracy stats."""
    spec = resolve_nova_instrument_or_404(symbol)
    cfg = await get_nova_config()
    now_ts = time.time()
    nova_tf, is_projected, projection_note_tr = resolve_nova_timeframe(timeframe)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    days = RANGE_DAYS_MAP.get(range_key, 7)
    window_start_ts = int(now_ts - days * 86400)

    if not cfg.get("enabled", True):
        return _build_disabled_payload(
            spec, timeframe, nova_tf, tf_tr, is_projected, projection_note_tr, range_key, cfg
        )

    # V12.2 cold start: while the process warms up and this cell has no in-memory evaluation yet, answer at once from
    # the persisted snapshot of the SAME active slot (stale-while-revalidate); the fresh evaluation runs behind it.
    hit = _NOVA_EVAL_CACHE.get((spec.symbol, nova_tf))
    if (hit is None or hit.get("cfg_sig") != _config_eval_signature(cfg)) and in_boot_window(now_ts):
        try:
            active_fp = await asyncio.to_thread(active_slot_fingerprint, spec.symbol, spec.asset_class, nova_tf)
            snap = await asyncio.to_thread(load_snapshot_sync, spec.symbol, timeframe, range_key, active_fp)
        except Exception as exc:  # pragma: no cover - the live path below always works
            logger.warning("[NOVA-SNAPSHOT] load %s %s: %s", spec.symbol, nova_tf, exc)
            snap = None
        if snap is not None:
            _schedule_snapshot_refresh(spec, nova_tf, cfg, now_ts)
            return snap

    async with _foreground_request_scope():
        eval_pack = await _compute_full_nova_slot_async(spec, nova_tf, cfg, now_ts, foreground_priority=True)
    _schedule_sibling_timeframes_warm(spec, nova_tf, cfg)

    payload = _format_nova_signals_payload(
        spec=spec,
        requested_timeframe=timeframe,
        nova_tf=nova_tf,
        is_projected=is_projected,
        projection_note_tr=projection_note_tr,
        range_key=range_key,
        window_start_ts=window_start_ts,
        cfg=cfg,
        eval_pack=eval_pack,
    )
    if eval_pack.get("slot_fp"):
        _schedule_snapshot_save(spec.symbol, timeframe, range_key, str(eval_pack["slot_fp"]), payload)
    return payload


_SNAPSHOT_TASKS: set[asyncio.Task[Any]] = set()


def _schedule_snapshot_save(symbol: str, tf: str, range_key: str, slot_fp: str, payload: dict[str, Any]) -> None:
    async def _save() -> None:
        try:
            await asyncio.to_thread(save_snapshot_sync, symbol, tf, range_key, slot_fp, payload)
        except Exception as exc:  # pragma: no cover
            logger.warning("[NOVA-SNAPSHOT] save %s %s: %s", symbol, tf, exc)

    task = asyncio.create_task(_save())
    _SNAPSHOT_TASKS.add(task)
    task.add_done_callback(_SNAPSHOT_TASKS.discard)


def _schedule_snapshot_refresh(spec: InstrumentSpec, tf: str, cfg: dict[str, Any], now_ts: float) -> None:
    key = ("refresh", spec.symbol, tf)
    if any(getattr(t, "qe_key", None) == key and not t.done() for t in _SNAPSHOT_TASKS):
        return

    async def _refresh() -> None:
        try:
            await wait_for_foreground_idle()
            async with _bg_warm_semaphore():
                await _compute_full_nova_slot_async(spec, tf, cfg, now_ts)
        except Exception as exc:  # pragma: no cover
            logger.warning("[NOVA-SNAPSHOT] refresh %s %s: %s", spec.symbol, tf, exc)

    task = asyncio.create_task(_refresh())
    task.qe_key = key  # type: ignore[attr-defined]
    _SNAPSHOT_TASKS.add(task)
    task.add_done_callback(_SNAPSHOT_TASKS.discard)


async def _governor_eval(spec: InstrumentSpec, tf: str) -> Optional[dict[str, Any]]:
    cfg = await get_nova_config()
    entry = await _compute_full_nova_slot_async(spec, tf, cfg, time.time(), allow_stale_while_revalidate=True)
    return {"signals": entry.get("all_sigs") or [], "calibration_cutoff_ts": int(entry.get("calibration_cutoff_ts") or 0)}


async def _governor_load_x(spec: InstrumentSpec, tf: str) -> Optional[dict[str, Any]]:
    from app.nova.per_cell_trainer import load_training_bars_for_cell
    from app.nova.self_healing import classify_regime
    from app.quant import engine_lab as _E

    bars = await load_training_bars_for_cell(spec, tf, allow_network=True, now_ts=time.time())
    if len(bars) < 300:
        return None
    x = await asyncio.to_thread(_E.indicators, bars)
    regime = classify_regime({"c": x["c"], "h": x["h"], "l": x["lo"]}, len(x["c"]))[0]
    return {"x": x, "bars": bars, "tf_sec": TF_SEC_MAP.get(tf, 900), "cost_rate": _v10_cost_rate(spec.symbol, spec.asset_class),
            "decimals": spec.decimals, "regime": regime}


async def run_daily_accuracy(trigger: str = "schedule", symbols: Optional[list[str]] = None) -> dict[str, Any]:
    from app.nova.daily_accuracy_governor import resolve_any_80_instrument

    specs = [resolve_any_80_instrument(s) for s in symbols] if symbols else None
    return await get_governor().run_once(_governor_eval, specs=specs, trigger=trigger, load_x=_governor_load_x)


GOVERNOR_BOOT_DELAY_SEC = 600.0
_INTRADAY_HEAL_INFLIGHT: set[str] = set()


def _schedule_intraday_bleeding_cell_heal(spec: InstrumentSpec, tf: str) -> None:
    """Non-blocking background trigger for intraday bleeding cells (`n>=12, WR<48%, PF<0.85`)."""
    from app.nova.core_override import is_override_locked

    cell = f"{spec.symbol}|{tf}"
    if spec.symbol.upper() == "XAUUSD" or is_override_locked(cell) or cell in _INTRADAY_HEAL_INFLIGHT:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    _INTRADAY_HEAL_INFLIGHT.add(cell)

    async def _heal() -> None:
        try:
            res = await get_governor().heal_bleeding_cell_intraday(spec, tf, _governor_eval, _governor_load_x)
            if res.get("promoted"):
                _NOVA_EVAL_CACHE.pop((spec.symbol, tf), None)
                _LEADERBOARD_CACHE.clear()
        except Exception as exc:
            logger.warning("[GOVERNOR-INTRADAY] live trigger %s failed: %s", cell, exc)
        finally:
            _INTRADAY_HEAL_INFLIGHT.discard(cell)

    task = loop.create_task(_heal())
    _BG_AI_TASKS.add(task)
    task.add_done_callback(_BG_AI_TASKS.discard)


async def background_daily_accuracy_loop() -> None:
    """Daily 03:15 TSİ sweep of every pair x 7 NOVA timeframes + 4-hour intraday bleeding-cell self-correction."""
    from app.nova.daily_accuracy_governor import INTRADAY_INTERVAL_SEC, registry_fingerprint

    await asyncio.sleep(GOVERNOR_BOOT_DELAY_SEC)
    try:
        store = get_governor_store()
        last = await asyncio.to_thread(store.last_finished_ts)
        last_fp = ((await asyncio.to_thread(store.latest_report)).get("summary") or {}).get("registry_fp")
        if time.time() - last > 26 * 3600:
            await run_daily_accuracy("catch_up")
        elif last_fp != await asyncio.to_thread(registry_fingerprint):
            # V11.2: a walk-forward rewrote the slots -> re-measure at once so the report shows the active slots
            await run_daily_accuracy("registry_update")
    except Exception as exc:
        logger.warning("[GOVERNOR] catch-up run: %s", exc)
    last_intraday_ts = time.time()
    while True:
        now_t = time.time()
        until_daily = max(30.0, next_run_ts(now_t) - now_t)
        until_intraday = max(30.0, (last_intraday_ts + INTRADAY_INTERVAL_SEC) - now_t)
        await asyncio.sleep(min(until_daily, until_intraday))
        now_after = time.time()
        if now_after >= next_run_ts(now_t) - 5.0:
            try:
                await run_daily_accuracy("schedule")
                _LEADERBOARD_CACHE.clear()
            except Exception as exc:
                logger.warning("[GOVERNOR] daily run: %s", exc)
            last_intraday_ts = time.time()
        elif now_after - last_intraday_ts >= INTRADAY_INTERVAL_SEC - 5.0:
            last_intraday_ts = now_after
            try:
                sw = await get_governor().run_intraday_bleeding_sweep(_governor_eval, _governor_load_x)
                if any(r.get("promoted") for r in (sw.get("results") or [])):
                    _NOVA_EVAL_CACHE.clear()
                    _LEADERBOARD_CACHE.clear()
            except Exception as exc:
                logger.warning("[GOVERNOR] intraday sweep: %s", exc)


def _admin_denied(request: Request) -> Optional[JSONResponse]:
    from app.auth.guard import auth_required, request_user

    u = request_user(request)
    if (u and u.get("role") == "admin") or not auth_required():
        return None
    return JSONResponse({"ok": False, "error": "forbidden", "message_tr": "Bu bölüm yalnızca yöneticilere açıktır."}, 403)


@router.get("/daily-brain-report")
async def nova_daily_brain_report(
    request: Request,
    date: Optional[str] = Query(None, description="TSİ tarih (YYYY-MM-DD); boşsa bugün"),
    days: int = Query(7, ge=1, le=30, description="Geçmiş günlük trend penceresi (1-30 gün)"),
) -> dict[str, Any]:
    """
    Open, IP-redacted Daily AI Brain Self-Training Report (`200 OK` for guests, members, and external AI assistants).
    Zero proprietary indicator names, raw parameter numbers, weights, or internal engine class names are ever exposed.
    """
    from app.nova.reactive_brain import build_daily_brain_report_async

    # Always emit the strictly redacted public schema (safe for guest, member, and external assistant ingestion)
    return await build_daily_brain_report_async(date_tsi=date, days=days, is_admin=False)


@router.post("/brain-retrain-run")
async def nova_brain_retrain_run(
    request: Request,
    body: Optional[dict[str, Any]] = Body(None),
) -> Any:
    """Admin-only (`403` for guests/members): triggers immediate V13 Discomfort Reflex Queue seeding & retraining."""
    if (den := _admin_denied(request)) is not None:
        return den
    from app.nova.reactive_brain import get_reactive_brain_trainer

    trainer = get_reactive_brain_trainer()
    symbols = (body or {}).get("symbols") if isinstance((body or {}).get("symbols"), list) else None
    rep = await asyncio.to_thread(
        trainer.seed_560_discomfort_queue_sync,
        trigger_code="ADMIN_MANUAL",
        symbols_filter=symbols,
        force=True,
    )
    return {
        "ok": True,
        "message_tr": f"AI Beyin öz-eğitim kuyruğu tetiklendi ({rep['enqueued']} hücre sıraya alındı).",
        **rep,
    }


async def background_reactive_brain_loop() -> None:
    """24/7 cooperative V13 Discomfort Reflex per-cell self-training worker."""
    from app.nova.reactive_brain import get_reactive_brain_trainer

    await get_reactive_brain_trainer().run_forever()


@router.get("/daily-accuracy-report")
async def nova_daily_accuracy_report(request: Request) -> Any:
    if (den := _admin_denied(request)) is not None:
        return den
    rep = await asyncio.to_thread(get_governor_store().latest_report)
    return {"ok": True, "running": get_governor().running, "next_run_ts": int(next_run_ts(time.time())), **rep}


@router.post("/daily-accuracy-run")
async def nova_daily_accuracy_run(request: Request) -> Any:
    if (den := _admin_denied(request)) is not None:
        return den
    gov = get_governor()
    if gov.running:
        return {"ok": False, "running": True, "message_tr": "Günlük isabet ölçümü zaten çalışıyor."}
    task = asyncio.create_task(run_daily_accuracy("admin_manual"))
    _BG_AI_TASKS.add(task)
    task.add_done_callback(_BG_AI_TASKS.discard)
    return {"ok": True, "running": True, "message_tr": "Günlük isabet ölçümü başlatıldı (tüm pariteler × 7 zaman dilimi)."}


@router.get("/evolution-log")
async def nova_v10_evolution_log(symbol: Optional[str] = None, timeframe: Optional[str] = None, limit: int = 30) -> dict[str, Any]:
    """Admin: every PROMOTED / REJECTED V10 online mutation with its blind holdout numbers."""
    from app.nova.evolution_v10 import LOCKED_CELLS, get_store

    cell = f"{symbol}|{timeframe}" if symbol and timeframe else None
    rows = await asyncio.to_thread(get_store().recent_log, cell, max(1, min(int(limit), 200)))
    return {"entries": rows, "locked_cells": sorted(LOCKED_CELLS), "count": len(rows)}


@router.get("/self-healing")
async def get_nova_self_healing(brain: Optional[str] = None, timeframe: Optional[str] = None) -> dict[str, Any]:
    """Per-parity self-healing telemetry: regime, sub-engine weights per timeframe, last root cause, fix, blind gate."""
    return await asyncio.to_thread(get_self_healing_router().snapshot, brain, timeframe)


@router.get("/self-healing/series")
async def get_nova_self_healing_series(symbol: str = "XAUUSD", timeframe: str = "5m") -> dict[str, Any]:
    spec = resolve_nova_instrument_or_404(symbol)
    nova_tf, _, _ = resolve_nova_timeframe(timeframe)
    return await asyncio.to_thread(self_healing_series_telemetry, spec.symbol, spec.asset_class, nova_tf)


@router.get("/multi-tf")
@router.get("/signals/bundle")
async def get_nova_signals_bundle(
    symbol: str = Query("XAUUSD"),
    range_key: Literal["1G", "4G", "1H", "20G", "1A", "3A"] = Query("1H", alias="range"),
) -> dict[str, Any]:
    """Returns all chart timeframes (`1m, 5m, 10m, 15m, 30m, 1h, 4h, 1d`) in one fast pre-warm bundle."""
    spec = resolve_nova_instrument_or_404(symbol)
    cfg = await get_nova_config()
    now_ts = time.time()
    days = RANGE_DAYS_MAP.get(range_key, 7)
    window_start_ts = int(now_ts - days * 86400)

    chart_tfs = ("1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d")
    if not cfg.get("enabled", True):
        packs = {}
        for req_tf in chart_tfs:
            n_tf, is_proj, proj_note = resolve_nova_timeframe(req_tf)
            packs[req_tf] = _build_disabled_payload(
                spec, req_tf, n_tf, TF_LABELS_TR.get(n_tf, n_tf), is_proj, proj_note, range_key, cfg
            )
        return {"enabled": False, "symbol": spec.symbol, "range_key": range_key, "packs": packs}

    # In parallel (at most 3 evaluations at once, each runs in a worker thread): a cold bundle used to cost the sum
    # of all 7 timeframes.
    sem = asyncio.Semaphore(3)

    async def _one(n_tf: str) -> tuple[str, dict[str, Any]]:
        async with sem:
            return n_tf, await _compute_full_nova_slot_async(spec, n_tf, cfg, time.time(), foreground_priority=True)

    async with _foreground_request_scope():
        eval_by_tf: dict[str, dict[str, Any]] = dict(
            await asyncio.gather(*(_one(t) for t in ("15m", "10m", "5m", "1m", "30m", "1h", "4h")))
        )

    packs_out: dict[str, dict[str, Any]] = {}
    for req_tf in chart_tfs:
        n_tf, is_proj, proj_note = resolve_nova_timeframe(req_tf)
        packs_out[req_tf] = _format_nova_signals_payload(
            spec=spec,
            requested_timeframe=req_tf,
            nova_tf=n_tf,
            is_projected=is_proj,
            projection_note_tr=proj_note,
            range_key=range_key,
            window_start_ts=window_start_ts,
            cfg=cfg,
            eval_pack=eval_by_tf[n_tf],
        )

    return {
        "enabled": True,
        "symbol": spec.symbol,
        "range_key": range_key,
        "packs": packs_out,
    }


@router.post("/ai-diagnose")
async def post_nova_ai_diagnose(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("15m"),
    range_key: Literal["1G", "4G", "1H", "20G", "1A", "3A"] = Query("1H", alias="range"),
) -> dict[str, Any]:
    """On-demand AI failure root-cause analysis & dynamic density-preserving adaptation synthesis."""
    spec = resolve_nova_instrument_or_404(symbol)
    cfg = await get_nova_config()
    now_ts = time.time()
    nova_tf, _, _ = resolve_nova_timeframe(timeframe)
    tf_tr = TF_LABELS_TR.get(nova_tf, nova_tf)
    days = RANGE_DAYS_MAP.get(range_key, 7)
    window_start_ts = int(now_ts - days * 86400)

    eval_pack = await _compute_full_nova_slot_async(spec, nova_tf, cfg, now_ts)
    all_sigs = eval_pack["all_sigs"]
    persisted_all = eval_pack["persisted_all"]
    in_range = [s for s in persisted_all if int(s["bar_ts"]) >= window_start_ts]
    raw_cortex = eval_pack["res"].get("ai_cortex") or {}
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
    eval_pack["ai_cortex"] = upgraded
    return {"ok": True, "symbol": spec.symbol, "timeframe": nova_tf, "ai_cortex": upgraded}


async def evaluate_latest_nova_for_autotrader(symbol: str, timeframe: str = "1h") -> Optional[dict[str, Any]]:
    """Used by `/test` paper autotrader when `NOVA` switch is toggled ON; persists forward signals to `nova_signal_ledger`."""
    cfg = await get_nova_config()
    if not cfg.get("enabled", True):
        return None
    spec = resolve_any_80_instrument(symbol)
    now_ts = time.time()
    nova_tf, _, _ = resolve_nova_timeframe(timeframe)
    eval_pack = await _compute_full_nova_slot_async(
        spec, nova_tf, cfg, now_ts, allow_stale_while_revalidate=False
    )
    sigs = eval_pack["all_sigs"]
    if bool(cfg.get("aplus_only", False)):
        sigs = [s for s in sigs if s.get("quality_grade") == "A+"]
    if not sigs:
        return None
    last = dict(sigs[-1])
    max_age = TF_SEC_MAP.get(nova_tf, 3600) * 2
    if now_ts - int(last["bar_ts"]) <= max_age:
        try:
            p_rows = eval_pack.get("persisted_active") or eval_pack.get("persisted_all") or sigs
            cut = int(eval_pack.get("calibration_cutoff_ts") or 0)
            fwd = [s for s in p_rows if s.get("is_live_forward")]
            oos = [s for s in p_rows if not s.get("is_live_forward") and (cut <= 0 or int(s.get("bar_ts") or 0) >= cut)]
            st_f = summarize_nova_signals(fwd)
            st_o = summarize_nova_signals(fwd + oos)
            pick = st_f if int(st_f.get("count") or 0) >= FORWARD_PRIMARY_MIN else st_o
            p_cnt = int(pick.get("count") or 0)
            last["slot_oos_count"] = p_cnt
            if p_cnt >= 1:
                last["slot_oos_accuracy_pct"] = round(float(pick.get("win_rate_pct") or 0.0), 1)
                last["slot_oos_pf"] = round(float(pick.get("profit_factor") or 0.0), 2)
            else:
                last["slot_oos_accuracy_pct"] = None
                last["slot_oos_pf"] = 0.0
        except Exception:
            last.setdefault("slot_oos_count", 0)
            last.setdefault("slot_oos_accuracy_pct", None)
            last.setdefault("slot_oos_pf", 0.0)
        try:
            from app.nova import self_healing as _sh

            tail_bars = eval_pack.get("bars_tail") or []
            sig_ts = int(last.get("bar_ts") or 0)
            causal_bars = [b for b in tail_bars if int(b.get("time") or 0) <= sig_ts]
            if len(causal_bars) >= 30:
                reg_code, _, _ = _sh.classify_regime(_sh._arrays(causal_bars), len(causal_bars))
                last["causal_regime"] = str(reg_code)
        except Exception:
            pass
        return last
    return None


async def background_nova_loop() -> None:
    """Periodic background refresher keeping core pairs' NOVA V5 cache, forward ledger & AI post-mortems hot."""
    await asyncio.sleep(2.5)
    try:
        cfg0 = await get_nova_config()
        loop0 = asyncio.get_running_loop()
        for req_tf in ("1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"):
            n_tf0, is_p0, note_p0 = resolve_nova_timeframe(req_tf)
            ck0 = (n_tf0, "1H", bool(is_p0))
            if ck0 not in _LEADERBOARD_CACHE:
                t_s = time.perf_counter()
                p0 = await loop0.run_in_executor(
                    _LEADERBOARD_EXECUTOR,
                    lambda rt=req_tf, nt=n_tf0, ip=is_p0, np_=note_p0: _build_timeframe_leaderboard_sync(
                        rt, nt, cfg0, is_projected=ip, projection_note_tr=np_, range_key="1H", ram_only=False
                    ),
                )
                p0["compute_ms"] = round((time.perf_counter() - t_s) * 1000.0, 2)
                _LEADERBOARD_CACHE[ck0] = (time.time(), len(_NOVA_EVAL_CACHE), p0)
    except Exception:
        pass
    await asyncio.sleep(25.0)
    while True:
        try:
            deriv_task = asyncio.create_task(warm_crypto_derivatives_store(time.time()))
            _BG_AI_TASKS.add(deriv_task)
            deriv_task.add_done_callback(_BG_AI_TASKS.discard)
        except Exception:
            pass
        try:
            cfg = await get_nova_config()
            if cfg.get("enabled", True):
                prewarm_tfs = ("15m", "5m", "30m", "10m", "1h", "4h", "1m")
                for sym in _core_prewarm_symbols():
                    try:
                        from app.nova.daily_accuracy_governor import resolve_any_80_instrument

                        spec = resolve_any_80_instrument(sym)
                    except Exception:
                        continue
                    for tf in prewarm_tfs:
                        await wait_for_foreground_idle()
                        async with _bg_warm_semaphore():
                            await _compute_full_nova_slot_async(
                                spec, tf, cfg, time.time(), allow_stale_while_revalidate=True, foreground_priority=False
                            )
                        await asyncio.sleep(0.30)
        except Exception as exc:
            logger.warning("[NOVA] background loop warning: %s", exc)
        await asyncio.sleep(90.0)
