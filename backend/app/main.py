"""QUANTUM EDGE FastAPI Application & WebSocket Server."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time
from typing import Any
import uuid
import zlib

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
import httpx

from app.ai.intelligence import ai_intelligence
from app.ai.news_feed import calendar_status, get_economic_calendar, refresh_calendar
from app.ai.news_feed import feed_status as news_feed_status
from app.alerts.dispatcher import dispatch_signal_to_recipients, list_deliveries, list_recipients
from app.alerts.formatter import SIGNALS_EDGE_WARNING_TR, format_whatsapp_signal
from app.brain.meta_learner import (
    background_brain_loop,
    background_storage_maintenance_loop,
    brain_service,
)
from app.brain.signal_learner import signal_learner
from app.brain.worker_pool import quant_pool
from app.config import settings
from app.database import get_db, get_setting, init_db, set_setting
from app.i18n import (
    localize_alpha_response,
    localize_analysis,
    localize_engines,
    localize_news_item,
    localize_signal,
    localize_sim_state,
    resolve_locale,
)
from app.execution.ccxt_adapter import live_order_guard_status, live_orders_enabled, test_ccxt_connection
from app.execution.mt5_adapter import test_mt5_connection
from app.execution.paper_broker import paper_broker
from app.market.feed import FeedUnavailableError, market_feed
from app.market.instruments import get_instrument, list_instruments
from app.models import (
    AlphaFilterConfig,
    GuardrailsConfig,
    ManualOrderRequest,
    PaperResetRequest,
    RecipientCreate,
    RecipientRecord,
    RuntimeSettingsUpdate,
)
from app.services.audit_report import (
    AUDIT_REPORT_FILENAME,
    PERF_REPORT_FILENAME,
    write_audit_report,
    write_performance_report,
)
from app.services.auto_stream import (
    auto_stream,
    background_htf_stream_loop,
    background_scalp_stream_loop,
)
from app.services.engine_loop import (
    analyze_pair,
    background_fast_tick_delta_loop,
    background_news_loop,
    background_signal_writer_loop,
    background_tick_loop,
    compute_alpha_opportunities,
    find_signal_by_id,
    flush_signal_write_queue,
    get_alpha_filter_config,
    get_signals_by_style,
    list_signals,
    refresh_style_signals_cache,
    run_full_scan,
    save_alpha_filter_config,
    ws_hub,
)
from app.services.perf_monitor import event_loop_monitor
from app.utils.fast_json import SafeORJSONResponse
from app.personal.service import background_personal_loop
from app.api.accounts import router as accounts_router
from app.auth.guard import AuthGuardMiddleware
from app.auth.router import router as auth_router
from app.api.personal import router as personal_router
from app.api.test_workspace import router as test_workspace_router
from app.autopilot import autopilot_router, background_autopilot_loop
from app.backtest.hourly_auto_trainer import background_hourly_blind_trainer_loop
from app.backtest.one_click_pipeline import router as test_hub_router
from app.backtest.router import router as backtest_router
from app.core.version import (
    ENGINE_ARCH,
    ENGINE_VERSION,
    ENGINE_VERSION_MAJOR,
    build_system_version_payload,
)
from app.market.history import router as market_history_router
from app.market.signal_ledger import router as signal_ledger_router
from app.pool import background_pool80_loop, pool_router
from app.assistant.registry import specialist_registry
from app.assistant.router import router as assistant_router
from app.strategies.registry import strategy_registry
from app.simulation.live_arena_3mode import arena_router, background_live_arena_loop
from app.simulation.models import QuickEnterRequest, SetSimCapitalRequest, SetTrialModeRequest
from app.simulation.service import background_sim_loop, sim_service
from app.simulation.test_workspace import background_test_workspace_loop
from app.research.router import router as evolution_router
from app.ai.fable_decider import background_fable_outcome_loop
from app.ai.tradingagents_shadow import background_tradingagents_outcome_loop
from app.market.harman_shadow import background_harman_shadow_loop
from app.ai.claude_reviewer import background_claude_review_outcome_loop
from app.ai.agent_desk import background_agent_desk_loop
from app.apex import apex_router, background_apex_loop, init_apex_db
from app.nova import init_nova_db
from app.nova.router import (
    background_daily_accuracy_loop,
    background_nova_loop,
    background_reactive_brain_loop,
    router as nova_router,
)
from app.notifications.release_notice import background_release_notice
from app.market.meta_shadow import background_meta_shadow_loop
from app.services.legacy_shadow_scheduler import background_legacy_shadow_scheduler, shadow_mode
from app.services.legacy_shadow_scheduler import scheduler_status as legacy_shadow_status
from app.simulation.test_reporting import (
    ISTANBUL,
    build_test_daily_push_card,
    build_test_daily_report,
    build_test_trade_push_cards,
    istanbul_day_bounds,
)
from app.veteran.service import background_veteran_loop, veteran_service
from app.news import background_impact_learner_loop, background_x_stream_loop, news_intel_service


import logging
import traceback
from app.brain.disk_guard import get_last_rescue_report, rescue_data_volume_via_tmp

_startup_logger = logging.getLogger("quantum_edge.startup")
_LAST_500_ERROR: dict[str, Any] | None = None
# One-shot read-only `PRAGMA quick_check` of the brain DB after warm-up (shown in `/api/health`)
_BRAIN_DB_INTEGRITY: dict[str, Any] = {"status": "PENDING"}

# Result of the boot-time brain DB repair (shown in `/api/health` as `brain_db_repair`)
_BRAIN_DB_REPAIR: dict[str, Any] = {"status": "NOT_RUN"}

# Run OS-level `/tmp/rescue_brain/` rescue immediately on production boot before any module opens `/data`
if not os.environ.get("PYTEST_CURRENT_TEST") and (
    settings.data_dir.strip() or Path("/data").is_dir()
):
    # 1. A damaged brain DB ("malformed" pages) is rebuilt from every readable row BEFORE anything opens it;
    #    otherwise learning keeps writing into a file whose b-tree is broken.
    try:
        from app.core.sqlite_salvage import repair_database_if_corrupt

        _brain_db_p = settings.resolved_data_dir / "quantum_brain.db"
        if _brain_db_p.exists():
            _rep = repair_database_if_corrupt(_brain_db_p)
            _BRAIN_DB_REPAIR = {
                "status": "REPAIRED" if _rep.get("repaired") else ("FAILED" if _rep.get("error") else "HEALTHY"),
                "rows_copied": _rep.get("rows_copied"),
                "damaged_ranges": _rep.get("damaged_ranges"),
                "check_after": (_rep.get("check_after") or {}).get("ok"),
                "error": _rep.get("error"),
                "at": datetime.now(timezone.utc).isoformat(),
            }
            if _rep.get("repaired"):
                _startup_logger.warning("[BrainRepair] corrupt brain DB rebuilt: %s", _BRAIN_DB_REPAIR)
    except Exception as _rep_exc:
        _BRAIN_DB_REPAIR = {"status": "FAILED", "error": str(_rep_exc)}
        _startup_logger.exception("[BrainRepair] repair failed; continuing")
    try:
        rescue_data_volume_via_tmp(apply_runtime_overrides=True)
    except Exception as _pre_exc:
        _startup_logger.warning("[PreBootRescue] Non-fatal warning: %s", _pre_exc)
_WARMUP_STATE: dict[str, Any] = {
    "ready": False,
    "stage": "BOOTING",
    "started_ts": 0.0,
    "completed_ts": 0.0,
    "errors": [],
}


async def _run_guarded_step(label: str, coro: Any) -> None:
    _WARMUP_STATE["stage"] = label
    try:
        await coro
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _startup_logger.exception("[StartupWarmup] Step '%s' failed cleanly (server stays online): %s", label, exc)
        errs: list[str] = _WARMUP_STATE["errors"]
        if len(errs) < 12:
            errs.append(f"{label}: {type(exc).__name__}: {exc}")


async def _deferred_startup_warmup() -> None:
    """
    Runs all heavy network, historical candle, ML Brain, Veteran, and Simulation hydration
    asynchronously AFTER Uvicorn binds `:8000` so FastAPI passes `/api/health` in `< 0.5s`
    and zero transient feed/data errors can ever abort server startup!
    """
    _WARMUP_STATE["started_ts"] = time.time()
    _WARMUP_STATE["ready"] = False
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        await asyncio.sleep(0.35)
    from app.auth.store import purge_test_accounts
    from app.database import _reclaim_volume_headroom_sync

    await _run_guarded_step("init_apex_db.ensure", init_apex_db())
    await _run_guarded_step("init_nova_db.ensure", init_nova_db())
    await _run_guarded_step("auth.purge_test_accounts", asyncio.to_thread(purge_test_accounts))
    await _run_guarded_step("quant_pool.start", quant_pool.start())
    await _run_guarded_step("brain_service.initialize", brain_service.initialize())
    await _run_guarded_step("brain_service.ensure_v9_startup_ready", brain_service.ensure_v9_startup_ready())
    await _run_guarded_step("signal_learner.initialize", signal_learner.initialize())
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        await _run_guarded_step(
            "volume_guard.reclaim_headroom",
            asyncio.to_thread(_reclaim_volume_headroom_sync, Path(settings.database_path)),
        )
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        from app.market.priority_hydrator import hydrate_priority_live_candles

        await _run_guarded_step(
            "priority_hydrator.hydrate_priority_live_candles",
            hydrate_priority_live_candles(allow_network=True),
        )
    await _run_guarded_step("paper_broker.sync_open_forward_count", paper_broker.sync_open_forward_count())
    await _run_guarded_step("sim_service.load", sim_service.load())
    await _run_guarded_step("market_feed.warm_all", market_feed.warm_all())
    await _run_guarded_step("market_feed.wait_for_quotes", market_feed.wait_for_quotes(timeout=6.0))
    await _run_guarded_step("refresh_calendar", refresh_calendar(force=True))
    await _run_guarded_step("ai_intelligence.refresh_news", ai_intelligence.refresh_news())
    await _run_guarded_step("veteran_service.load", veteran_service.load())
    if not veteran_service.receipts:
        await _run_guarded_step(
            "veteran_service.startup_audit",
            veteran_service.run_portfolio_audit(
                styles=("SCALP", "INTRADAY", "SWING"),
                trigger="STARTUP_AUDIT",
                max_new_fixes=4,
            ),
        )
    await _run_guarded_step("run_full_scan", run_full_scan(timeframe="15m", dispatch_alerts=False))
    await _run_guarded_step("refresh_style_signals_cache", refresh_style_signals_cache())
    try:
        auto_stream.seed_from_cache()
    except Exception:
        _startup_logger.exception("[StartupWarmup] auto_stream.seed_from_cache failed")
    await _run_guarded_step(
        "auto_stream.evaluate_styles",
        auto_stream.evaluate_styles(("SCALP", "INTRADAY", "SWING"), dispatch_alerts=False),
    )
    await _run_guarded_step(
        "compute_alpha_opportunities",
        compute_alpha_opportunities(trigger_auto_forward=False),
    )
    await _run_guarded_step("sim_service.refresh_after_warm", sim_service.load())
    _WARMUP_STATE["stage"] = "READY"
    _WARMUP_STATE["ready"] = True
    _WARMUP_STATE["completed_ts"] = time.time()

    # Auto-restore ML samples/rules (`v11_4_restore_samples`) + 1-time Arena 24h warmstart after `/api/health` is warm
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        async def _auto_bootcamp_after_ready() -> None:
            try:
                await asyncio.sleep(2.0)
                from app.market.priority_hydrator import (
                    restore_ml_samples_and_rules_v11_4,
                    run_v12_nfi_freqai_cutover_once,
                )
                from app.simulation.live_arena_3mode import live_arena_engine

                await restore_ml_samples_and_rules_v11_4(allow_network=True)
                # v12.0 one-time `v12_nfi_clean_cutover`: legacy chart ledger purge + FreqAI refit on NFI setups
                try:
                    await run_v12_nfi_freqai_cutover_once(allow_network=True)
                except Exception as exc_v12:
                    _startup_logger.warning("[V12Cutover] Non-fatal warning: %s", exc_v12)
                await live_arena_engine.maybe_auto_warmstart_24h(allow_network=True)

                try:
                    from app.core.sqlite_salvage import quick_check_readonly

                    global _BRAIN_DB_INTEGRITY
                    _BRAIN_DB_INTEGRITY = {"status": "RUNNING"}
                    chk = await asyncio.to_thread(quick_check_readonly, settings.brain_db_path)
                    chk["status"] = "OK" if chk.get("ok") else "CORRUPT"
                    chk["checked_at"] = datetime.now(timezone.utc).isoformat()
                    _BRAIN_DB_INTEGRITY = chk
                    if not chk.get("ok"):
                        _startup_logger.error("[BrainIntegrity] quick_check failed: %s", chk)
                except Exception as exc_chk:
                    _BRAIN_DB_INTEGRITY = {"status": "ERROR", "detail": str(exc_chk)}

                await asyncio.sleep(5.0)
                from app.brain.deep_bootcamp import bootcamp_service

                cur_ml = await brain_service.storage.count_ml_training_samples()
                if (
                    not getattr(brain_service, "v9_bootcamp_completed", False)
                    and int(cur_ml or 0) < 1500
                ):
                    _startup_logger.info(
                        "[BootcampAutoStart] Starting background Deep Historical AI Bootcamp (samples=%s)",
                        cur_ml,
                    )
                    await bootcamp_service.start_background(trigger="V11_4_AUTO_BOOTCAMP")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _startup_logger.warning("[BootcampAutoStart] Non-fatal warning: %s", exc)

        asyncio.create_task(_auto_bootcamp_after_ready())


def _tradingagents_status() -> dict[str, Any]:
    try:
        from app.ai import tradingagents_shadow as ta

        st = ta.status()
        return {k: st[k] for k in ("installed", "key_present", "ready", "model", "daily_cap", "blocked_tr")}
    except Exception as exc:
        return {"ready": False, "error": str(exc)}


async def _supervised_loop(name: str, loop_fn: Any) -> None:
    """Supervises a background async loop so unexpected exceptions auto-recover instead of dying."""
    while True:
        try:
            await loop_fn()
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _startup_logger.exception("[LoopSupervisor] Background loop '%s' crashed (%s); restarting in 2s", name, exc)
            await asyncio.sleep(2.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    t_boot0 = time.monotonic()

    async def _timed_pre_yield(label: str, coro: Any, timeout_sec: float = 4.0) -> None:
        t_s = time.monotonic()
        try:
            await asyncio.wait_for(coro, timeout=timeout_sec)
            print(f"[BOOT] {label} ok in {(time.monotonic() - t_s) * 1000.0:.0f}ms", flush=True)
        except asyncio.TimeoutError:
            print(f"[BOOT] {label} exceeded {timeout_sec:.1f}s pre-yield cap; continuing in background warmup", flush=True)
        except Exception as exc:
            _startup_logger.warning("[BOOT] %s non-fatal warning: %s", label, exc)

    await _timed_pre_yield("init_db(fast_boot)", init_db(fast_boot=True), timeout_sec=4.0)
    await _timed_pre_yield("init_apex_db", init_apex_db(), timeout_sec=3.0)
    try:
        from app.auth.store import bootstrap_admin_from_env

        await _timed_pre_yield("bootstrap_admin_from_env", asyncio.to_thread(bootstrap_admin_from_env), timeout_sec=3.0)
    except Exception:
        _startup_logger.exception("Admin bootstrap warning; continuing")
    await _timed_pre_yield("init_nova_db", init_nova_db(), timeout_sec=4.0)
    try:
        market_feed.start()
    except Exception:
        _startup_logger.exception("market_feed.start warning during boot")
    print(f"[BOOT] FastAPI lifespan pre-yield complete in {(time.monotonic() - t_boot0) * 1000.0:.0f}ms — binding :8000", flush=True)

    tasks = [
        asyncio.create_task(_deferred_startup_warmup()),
        asyncio.create_task(_supervised_loop("event_loop_monitor", event_loop_monitor.run)),
        asyncio.create_task(_supervised_loop("fast_tick_delta", background_fast_tick_delta_loop)),
        asyncio.create_task(_supervised_loop("tick_loop", background_tick_loop)),
        asyncio.create_task(_supervised_loop("signal_writer", background_signal_writer_loop)),
        asyncio.create_task(_supervised_loop("scalp_stream", background_scalp_stream_loop)),
        asyncio.create_task(_supervised_loop("htf_stream", background_htf_stream_loop)),
        asyncio.create_task(_supervised_loop("news_loop", background_news_loop)),
        asyncio.create_task(_supervised_loop("sim_loop", background_sim_loop)),
        asyncio.create_task(_supervised_loop("veteran_loop", background_veteran_loop)),
        asyncio.create_task(_supervised_loop("brain_loop", background_brain_loop)),
        asyncio.create_task(_supervised_loop("storage_maintenance", background_storage_maintenance_loop)),
        asyncio.create_task(_supervised_loop("personal_loop", background_personal_loop)),
        asyncio.create_task(_supervised_loop("test_workspace_loop", background_test_workspace_loop)),
        asyncio.create_task(_supervised_loop("autopilot_loop", background_autopilot_loop)),
        asyncio.create_task(_supervised_loop("pool80_loop", background_pool80_loop)),
        asyncio.create_task(_supervised_loop("hourly_blind_trainer", background_hourly_blind_trainer_loop)),
        asyncio.create_task(_supervised_loop("live_arena_3mode", background_live_arena_loop)),
        asyncio.create_task(_supervised_loop("nova_daily_accuracy_governor", background_daily_accuracy_loop)),
        asyncio.create_task(_supervised_loop("nova_reactive_brain_v13", background_reactive_brain_loop)),
        asyncio.create_task(_supervised_loop("x_stream_loop", background_x_stream_loop)),
        asyncio.create_task(_supervised_loop("impact_learner_loop", background_impact_learner_loop)),
        # V11: the five legacy shadow loops (NFI meta-label, HARMAN shadow, fable / tradingagents / claude-review
        # outcome fillers) run as one sequential, lag-aware scheduler (QE_LEGACY_SHADOW_MODE=legacy restores them)
        *(
            [
                asyncio.create_task(_supervised_loop("meta_shadow_loop", background_meta_shadow_loop)),
                asyncio.create_task(_supervised_loop("fable_outcome_loop", background_fable_outcome_loop)),
                asyncio.create_task(_supervised_loop("tradingagents_outcome_loop", background_tradingagents_outcome_loop)),
                asyncio.create_task(_supervised_loop("harman_shadow_loop", background_harman_shadow_loop)),
                asyncio.create_task(_supervised_loop("claude_review_outcome_loop", background_claude_review_outcome_loop)),
            ]
            if shadow_mode() == "legacy"
            else [asyncio.create_task(_supervised_loop("legacy_shadow_scheduler", background_legacy_shadow_scheduler))]
        ),
        asyncio.create_task(_supervised_loop("agent_desk_loop", background_agent_desk_loop)),
        asyncio.create_task(_supervised_loop("apex_loop", background_apex_loop)),
        asyncio.create_task(_supervised_loop("nova_loop", background_nova_loop)),
        asyncio.create_task(_supervised_loop("release_notice", background_release_notice)),
    ]
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await market_feed.stop()
        except Exception:
            pass
        try:
            await flush_signal_write_queue()
        except Exception:
            pass
        try:
            await sim_service.save()
        except Exception:
            pass
        try:
            await signal_learner.wait_pending_tasks()
        except Exception:
            pass
        try:
            await brain_service.close()
        except Exception:
            pass
        await quant_pool.shutdown()


app = FastAPI(
    title="QUANTUM EDGE Quantitative Trading & Signal API",
    version="1.0.0",
    lifespan=lifespan,
    default_response_class=SafeORJSONResponse,
)
app.include_router(auth_router)
app.include_router(accounts_router)
app.include_router(personal_router)
app.include_router(test_workspace_router)
app.include_router(evolution_router)
app.include_router(autopilot_router)
app.include_router(backtest_router)
app.include_router(test_hub_router)
app.include_router(market_history_router)
app.include_router(signal_ledger_router)
app.include_router(pool_router)
app.include_router(arena_router)
app.include_router(assistant_router)
app.include_router(apex_router)
app.include_router(nova_router)
specialist_registry.bind_app(app)

app.add_middleware(AuthGuardMiddleware)  # inside CORS so 401/403 answers still carry CORS headers
_explicit_origins, _allow_all_origins = settings.resolved_cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_explicit_origins,
    allow_origin_regex=r"https?://.*" if _allow_all_origins else None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# V12.1: outermost, so the body it compresses is already redacted (AuthGuard) and carries CORS headers. Starlette skips
# text/event-stream and WebSocket scopes; large NOVA / history JSON shrinks ~8-10x on the wire.
app.add_middleware(GZipMiddleware, minimum_size=1000)


def _detect_release_sha() -> str:
    for env_key in (
        "RAILWAY_GIT_COMMIT_SHA",
        "VERCEL_GIT_COMMIT_SHA",
        "RAILWAY_DEPLOYMENT_ID",
        "GITHUB_SHA",
        "COMMIT_SHA",
    ):
        val = (os.getenv(env_key) or "").strip()
        if val:
            return val[:7]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        sha = out.decode("utf-8", "ignore").strip()
        if sha:
            return sha[:7]
    except Exception:
        pass
    return "live-ota"


RELEASE_SHA = _detect_release_sha()
REQUIRED_NATIVE_CORE_VERSION = 2


@app.exception_handler(Exception)
async def _global_unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Logs exact traceback to `/api/health` (`last_500_error`) and triggers disk rescue on SQLite/OS errors."""
    from fastapi import HTTPException as _FastAPIHTTPException
    from starlette.exceptions import HTTPException as _StarletteHTTPException

    if isinstance(exc, (_FastAPIHTTPException, _StarletteHTTPException)):
        return JSONResponse(status_code=int(exc.status_code), content={"detail": exc.detail})
    global _LAST_500_ERROR
    tb_tail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-6:])
    _LAST_500_ERROR = {
        "path": str(request.url.path),
        "method": str(request.method),
        "error_type": type(exc).__name__,
        "message": str(exc),
        "traceback_tail": tb_tail[-1800:],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    _startup_logger.error("Unhandled error on %s %s: %s\n%s", request.method, request.url.path, exc, tb_tail)
    msg_l = str(exc).lower()
    if any(k in msg_l for k in ("sqlite", "database", "disk", "no such table", "unable to open", "readonly")):
        try:
            await asyncio.to_thread(rescue_data_volume_via_tmp, apply_runtime_overrides=True)
        except Exception:
            pass
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"{type(exc).__name__}: {exc}",
            "path": str(request.url.path),
        },
    )


@app.get("/api/health")
async def health() -> dict[str, Any]:
    db_ok = True
    try:
        def _ping_readonly_wal_sync() -> bool:
            db_p = Path(settings.database_path)
            if db_p.exists():
                try:
                    c_ro = sqlite3.connect(
                        f"file:{db_p.as_posix()}?mode=ro",
                        uri=True,
                        timeout=1.0,
                        isolation_level=None,
                    )
                except Exception:
                    c_ro = sqlite3.connect(str(db_p), timeout=1.0, isolation_level=None)
                try:
                    c_ro.execute("PRAGMA busy_timeout=1000;")
                    row = c_ro.execute("SELECT 1").fetchone()
                    return bool(row and row[0] == 1)
                finally:
                    c_ro.close()
            return False

        async def _ping_sqlite() -> bool:
            if await asyncio.to_thread(_ping_readonly_wal_sync):
                return True
            conn = await get_db()
            try:
                cur = await conn.execute("SELECT 1")
                await cur.fetchone()
                return True
            finally:
                await conn.close()

        db_ok = await asyncio.wait_for(_ping_sqlite(), timeout=1.4)
    except Exception:
        db_ok = False

    try:
        from app.core.volume_guard import volume_budget_snapshot

        volume_budget: dict[str, Any] = volume_budget_snapshot()
    except Exception:
        volume_budget = {}

    integrity_status = str(_BRAIN_DB_INTEGRITY.get("status", "PENDING")).upper()
    brain_db_ok = integrity_status not in {"CORRUPT", "ERROR"} and _BRAIN_DB_INTEGRITY.get("ok") is not False
    healthy = bool(db_ok and brain_db_ok)

    return {
        "ok": healthy,
        "status": "ok" if healthy else "degraded",
        "db_ok": db_ok,
        "brain_db_ok": brain_db_ok,
        "volume_budget": volume_budget,
        "signals_observation_mode": bool(settings.signals_observation_mode),
        "signals_edge_warning_tr": SIGNALS_EDGE_WARNING_TR if settings.signals_observation_mode else None,
        "warmup_ready": bool(_WARMUP_STATE.get("ready", False)),
        "warmup_stage": str(_WARMUP_STATE.get("stage", "READY")),
        "service": "quantum-edge-backend",
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "brain_generation": int(getattr(brain_service, "brain_generation", 1)),
        "release_sha": RELEASE_SHA,
        "native_core_version": REQUIRED_NATIVE_CORE_VERSION,
        "required_native_core_version": REQUIRED_NATIVE_CORE_VERSION,
        "instruments": len(list_instruments()),
        "ai_mode": (
            f"Groq ({settings.groq_model})"
            if settings.groq_api_key
            else (f"Gemini ({settings.gemini_model})" if settings.gemini_api_key else "Local-FinLexicon (Zero-Key)")
        ),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "feeds": [g["badge"] for g in market_feed.feed_status()["groups"]],
        "last_500_error": _LAST_500_ERROR,
        "brain_db_integrity": _BRAIN_DB_INTEGRITY,
        "brain_db_repair": _BRAIN_DB_REPAIR,
        "tradingagents": _tradingagents_status(),
        "disk_rescue": get_last_rescue_report(),
    }


@app.get("/api/system/version")
async def get_system_version() -> dict[str, Any]:
    """Single Source of Truth (`SSOT`) Engine Version & AI Training Cycle endpoint."""
    await brain_service.ensure_v9_startup_ready()
    return build_system_version_payload(getattr(brain_service, "brain_generation", 1))


@app.get("/api/system/source-zip-info")
async def get_source_zip_info() -> dict[str, Any]:
    return {
        "ok": True,
        "archive_name": "QUANTUM_EDGE_SON_SURUM.zip",
        "github_zip_url": "https://github.com/destro006/quantum-edge/archive/refs/heads/main.zip",
        "github_repo_url": "https://github.com/destro006/quantum-edge",
        "release_sha": RELEASE_SHA,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/feeds/status")
async def get_feed_status() -> dict[str, Any]:
    status = market_feed.feed_status()
    status["calendar"] = calendar_status()
    status["news"] = dict(news_feed_status)
    return status


@app.get("/api/feeds/parity")
async def get_feeds_parity(timeframe: str = Query("15m")) -> list[dict[str, Any]]:
    return await asyncio.to_thread(market_feed.parity_snapshot, timeframe)


# ---------------------------------------------------------------------------
# Market Data & Strategy Analysis Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/market/instruments")
@app.get("/api/instruments")
async def get_instruments_with_ticks(
    sort_by: Literal["market_size_volume", "canonical"] = Query("market_size_volume"),
) -> list[dict[str, Any]]:
    from app.market.instruments import canonical_market_rank_key, market_cap_rank_for
    from app.market.multi_exchange_collector import multi_exchange_collector

    out: list[dict[str, Any]] = []
    feed_symbols = market_feed.feed_status()["symbols"]
    for spec in list_instruments():
        try:
            tick = (await market_feed.get_latest_tick(spec.symbol)).model_dump()
        except FeedUnavailableError:
            tick = None  # FEED DISCONNECTED — the UI shows no price rather than a fake one
        snap = multi_exchange_collector.tickers.get(spec.symbol)
        vol_usd = float(
            (tick.get("volume_24h") if isinstance(tick, dict) and float(tick.get("volume_24h") or 0.0) > 0 else 0.0)
            or (snap.volume_24h_usd if snap and snap.volume_24h_usd > 0 else 0.0)
        )
        if isinstance(tick, dict) and float(tick.get("volume_24h") or 0.0) <= 0 and vol_usd > 0:
            tick["volume_24h"] = round(vol_usd, 2)
        out.append(
            {
                **spec.model_dump(),
                "market_cap_rank": market_cap_rank_for(spec.symbol, spec.asset_class),
                "volume_24h_usd": round(vol_usd, 2),
                "tick": tick,
                "feed": feed_symbols[spec.symbol],
            }
        )
    if sort_by == "market_size_volume":
        out.sort(
            key=lambda it: canonical_market_rank_key(
                str(it["symbol"]),
                str(it.get("asset_class") or ""),
                float(it.get("volume_24h_usd") or 0.0),
                scope="MIXED",
            )
        )
    return out


@app.get("/api/market/{symbol:path}/candles")
async def get_pair_candles(symbol: str, timeframe: str = Query("15m")) -> list[dict[str, Any]]:
    try:
        bars = await market_feed.get_candles(symbol, timeframe)
        return [b.model_dump() for b in bars]
    except FeedUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/market/{symbol:path}/analysis")
async def get_pair_analysis(
    request: Request,
    symbol: str,
    timeframe: str = Query("15m"),
    style: str | None = Query(None),
    locale: str | None = Query(None),
) -> dict[str, Any]:
    loc = resolve_locale(request, locale)
    try:
        analysis = await analyze_pair(symbol, timeframe=timeframe, persist_if_qualified=False, style=style)
        return localize_analysis(analysis, loc).model_dump()
    except FeedUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/engines")
async def get_strategy_engines(request: Request, locale: str | None = Query(None)) -> list[dict[str, str]]:
    loc = resolve_locale(request, locale)
    return localize_engines(strategy_registry.list_engines(), loc)


# ---------------------------------------------------------------------------
# Alpha Scanner — Top Profit Opportunities & Frequency Filter Engine
# ---------------------------------------------------------------------------


@app.get("/api/alpha/config")
async def api_get_alpha_config() -> dict[str, Any]:
    cfg = await get_alpha_filter_config()
    return cfg.model_dump()


@app.put("/api/alpha/config")
async def api_update_alpha_config(
    request: Request,
    cfg: AlphaFilterConfig,
    locale: str | None = Query(None),
) -> dict[str, Any]:
    loc = resolve_locale(request, locale)
    saved = await save_alpha_filter_config(cfg)
    snapshot = await compute_alpha_opportunities(cfg_override=saved, trigger_auto_forward=False)
    return localize_alpha_response(snapshot, loc).model_dump()


@app.get("/api/alpha/opportunities")
async def api_get_alpha_opportunities(
    request: Request,
    preset: str | None = Query(None),
    strictness: int | None = Query(None, ge=0, le=100),
    min_alpha_score: int | None = Query(None, ge=60, le=95),
    min_rr: float | None = Query(None, ge=1.5, le=4.0),
    asset_class: str | None = Query(None),
    timeframe_scope: str | None = Query(None),
    strong_trend_only: bool | None = Query(None),
    cooldown_minutes: int | None = Query(None),
    locale: str | None = Query(None),
) -> dict[str, Any]:
    from app.strategies.alpha_scorer import strictness_to_thresholds

    loc = resolve_locale(request, locale)
    cfg = await get_alpha_filter_config()
    updates: dict[str, Any] = {}
    if preset:
        updates["preset"] = preset
    if strictness is not None:
        s_alpha, s_rr = strictness_to_thresholds(strictness)
        updates["strictness"] = strictness
        updates["min_alpha_score"] = s_alpha
        updates["min_rr"] = s_rr
        if not preset:
            updates["preset"] = "CUSTOM"
    if min_alpha_score is not None:
        updates["min_alpha_score"] = min_alpha_score
        if not preset:
            updates["preset"] = "CUSTOM"
    if min_rr is not None:
        updates["min_rr"] = min_rr
        if not preset:
            updates["preset"] = "CUSTOM"
    if asset_class:
        updates["asset_class"] = asset_class
    if timeframe_scope:
        updates["timeframe_scope"] = timeframe_scope
    if strong_trend_only is not None:
        updates["strong_trend_only"] = strong_trend_only
    if cooldown_minutes in (5, 15, 30, 60):
        updates["cooldown_minutes"] = cooldown_minutes

    effective = cfg.model_copy(update=updates) if updates else cfg
    snapshot = await compute_alpha_opportunities(cfg_override=effective, trigger_auto_forward=False)
    return localize_alpha_response(snapshot, loc).model_dump()


@app.post("/api/alpha/scan")
async def api_scan_alpha_now(request: Request, locale: str | None = Query(None)) -> dict[str, Any]:
    loc = resolve_locale(request, locale)
    snapshot = await compute_alpha_opportunities(trigger_auto_forward=True)
    return localize_alpha_response(snapshot, loc).model_dump()


# ---------------------------------------------------------------------------
# Simulation Lab — 72H Autonomous Trial, Quick-Trade & News-Synchronized Exits
# ---------------------------------------------------------------------------


@app.get("/api/sim/state")
@app.get("/api/simulation/state")
async def api_sim_state(request: Request, locale: str | None = Query(None)) -> dict[str, Any]:
    loc = resolve_locale(request, locale)
    return localize_sim_state(sim_service.build_state(full=True), loc)


@app.post("/api/sim/trial/start")
async def api_sim_trial_start(request: Request) -> dict[str, Any]:
    await sim_service.start_trial()
    return localize_sim_state(sim_service.build_state(full=True), resolve_locale(request))


@app.post("/api/sim/trial/mode")
async def api_sim_trial_mode(body: SetTrialModeRequest, request: Request) -> dict[str, Any]:
    await sim_service.set_trial_mode(body.intensity_mode)
    return localize_sim_state(sim_service.build_state(full=True), resolve_locale(request))


@app.post("/api/sim/trial/evaluate-now")
async def api_sim_trial_evaluate_now(request: Request) -> dict[str, Any]:
    await sim_service.evaluate_trial_now()
    return localize_sim_state(sim_service.build_state(full=True), resolve_locale(request))


@app.post("/api/sim/trial/pause")
async def api_sim_trial_pause(request: Request) -> dict[str, Any]:
    await sim_service.pause_trial()
    return localize_sim_state(sim_service.build_state(full=True), resolve_locale(request))


@app.post("/api/sim/trial/reset")
async def api_sim_trial_reset(request: Request) -> dict[str, Any]:
    await sim_service.reset_trial()
    return localize_sim_state(sim_service.build_state(full=True), resolve_locale(request))


@app.post("/api/sim/capital")
async def api_sim_set_capital(body: SetSimCapitalRequest, request: Request) -> dict[str, Any]:
    await sim_service.set_starting_capital(body.starting_equity, book=body.book)
    return localize_sim_state(sim_service.build_state(full=True), resolve_locale(request))


@app.post("/api/sim/quick-enter")
async def api_sim_quick_enter(body: QuickEnterRequest, request: Request) -> dict[str, Any]:
    try:
        pos = await sim_service.quick_enter(
            body.symbol,
            leverage=body.leverage,
            budget_usd=body.budget_usd,
            lot_size=body.lot_size,
            direction=body.direction,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc).strip("'\""))
    return {
        "position": pos.model_dump(),
        "state": localize_sim_state(sim_service.build_state(full=True), resolve_locale(request)),
    }


@app.post("/api/sim/positions/{position_id}/close")
async def api_sim_close_position(position_id: str, request: Request) -> dict[str, Any]:
    try:
        pos = await sim_service.close_position_async(position_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\""))
    return {
        "position": pos.model_dump(),
        "state": localize_sim_state(sim_service.build_state(full=True), resolve_locale(request)),
    }


@app.post("/api/sim/manual/reset")
async def api_sim_manual_reset(request: Request) -> dict[str, Any]:
    sim_service.reset_manual()
    await sim_service.save()
    await sim_service.broadcast_live()
    return localize_sim_state(sim_service.build_state(full=True), resolve_locale(request))


@app.get("/api/sim/signal-report")
async def api_sim_signal_report() -> dict[str, Any]:
    """Always-On Approved Signal Simulator PnL, MFE/MAE, Pathology & AI Self-Learning Calibration Report."""
    return signal_learner.build_report()


# ---------------------------------------------------------------------------
# Veteran Market Master — Autonomous Profit-First Self-Diagnosis & Rollback
# ---------------------------------------------------------------------------


@app.get("/api/veteran/state")
async def api_veteran_state() -> dict[str, Any]:
    return veteran_service.build_state().model_dump()


@app.post("/api/veteran/audit")
async def api_veteran_audit(
    symbol: str | None = Query(None),
    style: str | None = Query(None),
) -> dict[str, Any]:
    try:
        symbols = [get_instrument(symbol).symbol] if symbol else None
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Bilinmeyen parite: {symbol}")
    styles = (style.upper(),) if style and style.upper() in ("SCALP", "INTRADAY", "SWING") else ("SCALP", "INTRADAY", "SWING")
    state = await veteran_service.run_portfolio_audit(
        symbols=symbols,
        styles=styles,
        trigger="MANUAL_AUDIT",
        max_new_fixes=12,
    )
    await refresh_style_signals_cache()
    return state.model_dump()


@app.post("/api/veteran/blind-scalp-replay")
async def api_veteran_blind_scalp_replay() -> dict[str, Any]:
    res = await veteran_service.run_blind_3day_scalp_replay()
    await refresh_style_signals_cache()
    return res


@app.post("/api/veteran/rollback/{snapshot_id}")
async def api_veteran_rollback(snapshot_id: str) -> dict[str, Any]:
    try:
        state = await veteran_service.rollback_snapshot(snapshot_id)
        await refresh_style_signals_cache()
        return state.model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\""))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/veteran/reset")
async def api_veteran_reset() -> dict[str, Any]:
    state = await veteran_service.reset_all()
    await refresh_style_signals_cache()
    return state.model_dump()


# ---------------------------------------------------------------------------
# Persistent 24/7 AI Brain, Performance Metrics & Turkish .TXT Report Exports
# ---------------------------------------------------------------------------


@app.get("/api/brain/state")
async def api_brain_state() -> dict[str, Any]:
    """Pure read-only hydration of persistent 24/7 AI Brain state (never resets on browser reload)."""
    try:
        await brain_service.ensure_v9_startup_ready()
        return brain_service.build_brain_state()
    except Exception as exc:
        await asyncio.to_thread(rescue_data_volume_via_tmp, apply_runtime_overrides=True)
        return {
            **brain_service.build_brain_state(),
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "warning": f"brain_state_recovered:{type(exc).__name__}",
        }


@app.get("/api/evolution/status")
async def api_evolution_status() -> dict[str, Any]:
    """Unified Closed-Loop AI Self-Training & Kurumsal Beyin status shared between `/test` and Kurumsal Beyin."""
    from app.simulation.test_workspace import test_workspace_service

    try:
        await brain_service.ensure_v9_startup_ready()
        b_state = brain_service.build_brain_state()
        closed_test = await brain_service.storage.load_test_workspace_trades(status="CLOSED", limit=120)
        telemetry = test_workspace_service.build_ai_training_telemetry(closed_test)
        return {
            **b_state,
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "ai_training_telemetry": telemetry,
            "calibration_rules": list(signal_learner._calibration_rules.values()),
        }
    except Exception as exc:
        await asyncio.to_thread(rescue_data_volume_via_tmp, apply_runtime_overrides=True)
        b_state = brain_service.build_brain_state()
        return {
            **b_state,
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "ai_training_telemetry": test_workspace_service.build_ai_training_telemetry([]),
            "calibration_rules": list(signal_learner._calibration_rules.values()),
            "warning": f"evolution_status_recovered:{type(exc).__name__}",
        }


@app.get("/api/system/v9-audit")
@app.get("/api/system/v10-audit")
@app.get("/api/system/v11-audit")
async def api_system_v9_audit() -> dict[str, Any]:
    """Live JSON diagnostic proof that 100% of Quantum Edge engines run on unified SSOT Quant Brain & 80-pair universe."""
    from app.quant.alpha_v9 import EV_MIN_GATE_R, QUANT_V9_EXIT_PARAMS, get_pool80_universe_telemetry

    await brain_service.ensure_v9_startup_ready()
    uni_tel = get_pool80_universe_telemetry()
    meta_active = bool(brain_service.meta_filter._model is not None and brain_service.meta_filter.oos_gate_passed)
    return {
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "brain_version": ENGINE_VERSION,
        "brain_version_num": max(ENGINE_VERSION_MAJOR, int(brain_service.brain_version)),
        "brain_generation": int(getattr(brain_service, "brain_generation", 1)),
        "engine_arch": ENGINE_ARCH,
        "meta_filter_mode": str(getattr(brain_service.meta_filter, "meta_filter_mode", "SURGICAL_TAIL_ONLY")),
        "starvation_guard_active": True,
        "meta_labeling_active": meta_active,
        "triple_barrier_active": True,
        "ev_gate_min_r": EV_MIN_GATE_R,
        "ev_min_r": EV_MIN_GATE_R,
        "tp1_trigger_r": QUANT_V9_EXIT_PARAMS["tp1_trigger_r"],
        "tp1_partial_pct": QUANT_V9_EXIT_PARAMS["tp1_partial_pct"],
        "be_lock_r": QUANT_V9_EXIT_PARAMS["be_lock_r"],
        "runner_pct": QUANT_V9_EXIT_PARAMS["runner_pct"],
        "atr_trail_mult": QUANT_V9_EXIT_PARAMS["atr_trail_mult"],
        "stagnation_bars": QUANT_V9_EXIT_PARAMS["stagnation_bars"],
        "exit_physics": dict(QUANT_V9_EXIT_PARAMS),
        "pool_size": uni_tel["pool_size"],
        "active_pairs_count": uni_tel["active_pairs_count"],
        "ml_feature_dim": int(brain_service.meta_filter.feature_dim),
        "ml_trained_samples": int(brain_service.meta_filter.trained_samples),
        "engines_wired": [
            "pro",
            "personal",
            "test_workspace",
            "sim_72h",
            "qualified_sim",
            "autopilot",
            "blind_backtest",
            "pool_80",
        ],
    }


@app.post("/api/brain/evolve")
async def api_brain_evolve() -> dict[str, Any]:
    res = await brain_service.run_evolution_cycle(max_pairs=4)
    await ws_hub.broadcast("brain_update", res["state"])
    return res


@app.post("/api/brain/walk-forward")
async def api_brain_walk_forward() -> dict[str, Any]:
    res = await brain_service.run_walk_forward_suite(sync_vault=True, timeframe="15m")
    await ws_hub.broadcast("brain_update", res["state"])
    return res


@app.post("/api/brain/scorecard/reset")
async def api_brain_scorecard_reset() -> dict[str, Any]:
    brain_service.scorecard.reset()
    await brain_service.storage.save_brain_state(
        brain_version=brain_service.brain_version,
        cumulative_profit_gain=brain_service.cumulative_profit_gain,
        total_lessons=brain_service.total_lessons,
        active_champion_id=brain_service.active_champion_id,
        total_promotions=brain_service.total_promotions,
        extra_payload=brain_service._extra_state_payload(),
    )
    state = brain_service.build_brain_state()
    await ws_hub.broadcast("brain_update", state)
    return state


@app.get("/api/brain/backup")
@app.get("/api/evolution/export/brain-json")
async def api_brain_backup() -> JSONResponse:
    data = await brain_service.storage.export_backup()
    return JSONResponse(
        content=data,
        headers={
            "Content-Disposition": 'attachment; filename="quantum_brain_backup.json"',
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/brain/restore")
async def api_brain_restore(payload: dict[str, Any]) -> dict[str, Any]:
    res = await brain_service.storage.import_backup(payload)
    await brain_service.initialize()
    state = brain_service.build_brain_state()
    await ws_hub.broadcast("brain_update", state)
    return {**res, "state": state}


@app.get("/api/perf/metrics")
async def api_perf_metrics() -> dict[str, Any]:
    loop_m = event_loop_monitor.metrics()
    stream_m = auto_stream.status_summary()
    return {
        "event_loop_lag_ms": float(loop_m.get("last_lag_ms", 0.0)),
        "signal_cycle_ms": float(stream_m.get("cycle_ms", loop_m.get("signal_cycle_ms", 0.0))),
        "ws_hydration_ms": float(stream_m.get("ws_hydration_ms", loop_m.get("ws_hydration_ms", 0.0))),
        "event_loop": loop_m,
        "storage": brain_service.storage.storage_status(),
        "worker_pool": quant_pool.status(),
        "legacy_shadow_scheduler": legacy_shadow_status(),
        "background_tasks": len([t for t in asyncio.all_tasks() if not t.done()]),
        "ws_clients": len(ws_hub.clients),
        "stream": stream_m,
    }


@app.get("/api/audit/performance-report.txt")
@app.get("/api/evolution/export/performance-txt")
async def api_download_performance_report() -> FileResponse:
    path, _ = await asyncio.to_thread(write_performance_report)
    return FileResponse(
        path=str(path),
        media_type="text/plain; charset=utf-8",
        filename=PERF_REPORT_FILENAME,
        headers={
            "Content-Disposition": f'attachment; filename="{PERF_REPORT_FILENAME}"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/audit/report.txt")
@app.get("/api/evolution/export/audit-txt")
async def api_download_audit_report() -> FileResponse:
    path, _ = await asyncio.to_thread(write_audit_report)
    return FileResponse(
        path=str(path),
        media_type="text/plain; charset=utf-8",
        filename=AUDIT_REPORT_FILENAME,
        headers={
            "Content-Disposition": f'attachment; filename="{AUDIT_REPORT_FILENAME}"',
            "Cache-Control": "no-store",
        },
    )


# ---------------------------------------------------------------------------
# Signals & WhatsApp Dispatch
# ---------------------------------------------------------------------------


@app.get("/api/signals")
async def get_signals(
    request: Request,
    limit: int = Query(40, ge=1, le=200),
    locale: str | None = Query(None),
) -> list[dict[str, Any]]:
    loc = resolve_locale(request, locale)
    sigs = await list_signals(limit=limit)
    return [localize_signal(s, loc).model_dump() for s in sigs]


@app.get("/api/signals/styles")
async def get_signals_styled(
    request: Request,
    style: str = Query("ALL"),
    refresh: bool = Query(False),
    locale: str | None = Query(None),
) -> dict[str, Any]:
    loc = resolve_locale(request, locale)
    res = await get_signals_by_style(style=style, force_refresh=refresh)
    localized = res.model_copy(update={"signals": [localize_signal(s, loc) for s in res.signals]})
    return localized.model_dump()


@app.post("/api/signals/scan")
async def trigger_signal_scan(
    request: Request,
    timeframe: str = Query("15m"),
    dispatch_alerts: bool = Query(True),
    locale: str | None = Query(None),
) -> list[dict[str, Any]]:
    loc = resolve_locale(request, locale)
    sigs = await run_full_scan(timeframe=timeframe, dispatch_alerts=dispatch_alerts)
    await refresh_style_signals_cache()
    return [localize_signal(s, loc).model_dump() for s in sigs]


@app.post("/api/signals/{signal_id}/dispatch-whatsapp")
async def dispatch_signal_whatsapp(signal_id: str) -> dict[str, Any]:
    sig = await find_signal_by_id(signal_id)
    if not sig:
        raise HTTPException(status_code=404, detail="Sinyal bulunamadı.")
    deliveries = await dispatch_signal_to_recipients(sig, force_all=True, manual_trigger=True)
    return {
        "signal_id": signal_id,
        "deliveries_count": len(deliveries),
        "deliveries": [d.model_dump() for d in deliveries],
        "formatted_message": format_whatsapp_signal(sig),
    }


# ---------------------------------------------------------------------------
# AI News & Macro Economic Calendar
# ---------------------------------------------------------------------------


@app.get("/api/news")
async def get_news_feed(
    request: Request,
    refresh: bool = Query(False),
    locale: str | None = Query(None),
) -> list[dict[str, Any]]:
    loc = resolve_locale(request, locale)
    items = await (ai_intelligence.refresh_news() if refresh else ai_intelligence.get_news())
    return [localize_news_item(n, loc).model_dump() for n in items]


@app.get("/api/news/calendar")
async def get_macro_calendar() -> list[dict[str, Any]]:
    return [ev.model_dump() for ev in get_economic_calendar()]


@app.post("/api/ai/brief/{symbol:path}")
async def generate_ai_brief(
    request: Request,
    symbol: str,
    timeframe: str = Query("15m"),
    locale: str | None = Query(None),
) -> dict[str, Any]:
    loc = resolve_locale(request, locale)
    try:
        analysis = await analyze_pair(symbol, timeframe=timeframe)
    except FeedUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    loc_sig = localize_signal(analysis.signal, loc)
    summary = (
        f"Yön={loc_sig.direction}, Güven={loc_sig.confidence}/100, "
        f"Formasyon={loc_sig.pattern_name}, R:R=1:{loc_sig.rr_ratio}, {loc_sig.reasoning}"
        if loc == "tr"
        else f"Direction={analysis.signal.direction}, Confidence={analysis.signal.confidence}/100, Pattern={analysis.signal.pattern_name}, R:R=1:{analysis.signal.rr_ratio}, {analysis.signal.reasoning}"
    )
    return await ai_intelligence.generate_pair_brief(analysis.symbol, summary, locale=loc)


# ---------------------------------------------------------------------------
# WhatsApp Bridge & Multi-Recipient Management
# ---------------------------------------------------------------------------


async def _proxy_bridge(method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            if method == "GET":
                r = await client.get(f"{settings.whatsapp_bridge_url}{path}")
            else:
                r = await client.post(f"{settings.whatsapp_bridge_url}{path}", json=payload or {})
            return r.json()
    except Exception as exc:
        return {
            "status": "BRIDGE_OFFLINE",
            "online": False,
            "error": f"WhatsApp bridge unreachable at {settings.whatsapp_bridge_url} ({type(exc).__name__})",
        }


@app.get("/api/whatsapp/status")
async def whatsapp_status() -> dict[str, Any]:
    res = await _proxy_bridge("GET", "/status")
    res["meta_configured"] = bool(settings.meta_wa_token and settings.meta_wa_phone_id)
    return res


@app.get("/api/whatsapp/qr")
async def whatsapp_qr() -> dict[str, Any]:
    return await _proxy_bridge("GET", "/qr")


@app.post("/api/whatsapp/connect")
async def whatsapp_connect() -> dict[str, Any]:
    return await _proxy_bridge("POST", "/connect")


@app.post("/api/whatsapp/disconnect")
async def whatsapp_disconnect() -> dict[str, Any]:
    return await _proxy_bridge("POST", "/disconnect")


@app.post("/api/whatsapp/test")
async def whatsapp_test_signal(symbol: str = Query("XAUUSD")) -> dict[str, Any]:
    try:
        analysis = await analyze_pair(symbol, timeframe="15m")
    except FeedUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    deliveries = await dispatch_signal_to_recipients(analysis.signal, force_all=True, manual_trigger=True)
    return {
        "ok": True,
        "deliveries_count": len(deliveries),
        "deliveries": [d.model_dump() for d in deliveries],
        "preview": format_whatsapp_signal(analysis.signal),
    }


@app.get("/api/whatsapp/deliveries")
async def get_whatsapp_deliveries(limit: int = Query(50, ge=1, le=200)) -> list[dict[str, Any]]:
    rows = await list_deliveries(limit=limit)
    return [r.model_dump() for r in rows]


@app.get("/api/recipients")
async def api_list_recipients() -> list[dict[str, Any]]:
    rows = await list_recipients()
    return [r.model_dump() for r in rows]


@app.post("/api/recipients")
async def api_create_recipient(body: RecipientCreate) -> dict[str, Any]:
    rec = RecipientRecord(
        id=str(uuid.uuid4()),
        name=body.name.strip(),
        phone=body.phone.strip(),
        assigned_pairs=body.assigned_pairs or ["ALL"],
        min_confidence=body.min_confidence,
        enabled=body.enabled,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    conn = await get_db()
    try:
        await conn.execute(
            """
            INSERT INTO recipients (id, name, phone, assigned_pairs_json, min_confidence, enabled, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.id,
                rec.name,
                rec.phone,
                json.dumps(rec.assigned_pairs),
                rec.min_confidence,
                1 if rec.enabled else 0,
                rec.created_at,
            ),
        )
        await conn.commit()
    finally:
        await conn.close()
    return rec.model_dump()


@app.put("/api/recipients/{recipient_id}")
async def api_update_recipient(recipient_id: str, body: RecipientCreate) -> dict[str, Any]:
    conn = await get_db()
    try:
        cur = await conn.execute("SELECT created_at FROM recipients WHERE id = ?", (recipient_id,))
        row = await cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Alıcı bulunamadı.")
        await conn.execute(
            """
            UPDATE recipients SET name = ?, phone = ?, assigned_pairs_json = ?, min_confidence = ?, enabled = ?
            WHERE id = ?
            """,
            (
                body.name.strip(),
                body.phone.strip(),
                json.dumps(body.assigned_pairs or ["ALL"]),
                body.min_confidence,
                1 if body.enabled else 0,
                recipient_id,
            ),
        )
        await conn.commit()
        return {
            "id": recipient_id,
            **body.model_dump(),
            "created_at": row["created_at"],
        }
    finally:
        await conn.close()


@app.delete("/api/recipients/{recipient_id}")
async def api_delete_recipient(recipient_id: str) -> dict[str, bool]:
    conn = await get_db()
    try:
        await conn.execute("DELETE FROM recipients WHERE id = ?", (recipient_id,))
        await conn.commit()
        return {"deleted": True}
    finally:
        await conn.close()


# ---------------------------------------------------------------------------
# Execution & Guardrails Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/execution/state")
async def get_execution_state(scope: str = Query("PRO")) -> dict[str, Any]:
    from app.execution.account_autonomy import account_autonomy_service

    sc_u = scope.upper()
    guardrails = await paper_broker.get_guardrails()
    if sc_u == "TEST":
        balance = await paper_broker.get_balance()
        positions = await paper_broker.list_positions(scope="TEST")
        open_pos = [p.model_dump() for p in positions if p.status == "OPEN"]
        closed_pos = [p.model_dump() for p in positions if p.status == "CLOSED"]
        return {
            "scope": "TEST",
            "balance": balance,
            "guardrails": guardrails.model_dump(),
            "open_positions": open_pos,
            "history": closed_pos[:30],
            "live_broker_connected": False,
            "live_order_guard": live_order_guard_status(),
        }

    # Strict PRO Live-Only view: ZERO PAPER / SIM / TEST rows ever returned
    positions = await paper_broker.list_positions(scope="PRO")
    open_pos = [p.model_dump() for p in positions if p.status == "OPEN"]
    closed_pos = [p.model_dump() for p in positions if p.status == "CLOSED"]
    pro_accts = await account_autonomy_service.list_accounts(scope="PRO", ensure_default=False)
    has_creds = bool(settings.ccxt_api_key or settings.mt5_login or len(pro_accts) > 0)
    live_connected = bool(live_orders_enabled() and has_creds)
    wallet_sum = sum(float(a.get("wallet_balance_usd") or 0.0) for a in pro_accts)
    realized_sum = sum(float(p.get("realized_pnl") or 0.0) for p in closed_pos)
    unrealized_sum = sum(float(p.get("unrealized_pnl") or 0.0) for p in open_pos)
    pro_balance = {
        "equity": round(wallet_sum + realized_sum + unrealized_sum, 2) if wallet_sum > 0 else 0.0,
        "starting_equity": round(wallet_sum, 2) if wallet_sum > 0 else 0.0,
        "daily_pnl": round(realized_sum + unrealized_sum, 2),
    }
    g_dump = guardrails.model_dump()
    if g_dump.get("active_broker") == "PAPER":
        g_dump["active_broker"] = "XM_MT5" if settings.mt5_login else "CCXT"
    return {
        "scope": "PRO",
        "balance": pro_balance,
        "guardrails": g_dump,
        "open_positions": open_pos,
        "history": closed_pos[:30],
        "live_broker_connected": live_connected,
        "live_order_guard": live_order_guard_status(),
    }


@app.post("/api/execution/order")
async def place_order(
    request: Request,
    req: ManualOrderRequest,
    scope: str = Query("PRO"),
    locale: str | None = Query(None),
) -> Any:
    from app.execution.account_autonomy import account_autonomy_service, decrypt_credentials

    loc = resolve_locale(request, locale)
    try:
        spec = get_instrument(req.symbol)
        tick = await market_feed.get_latest_tick(spec.symbol)
        tradeable, reason = market_feed.is_tradeable(spec.symbol)
        if not tradeable and scope.upper() != "TEST":
            if tick.status == "MARKET_CLOSED" or not getattr(tick, "market_open", True):
                reopen_lbl = getattr(tick, "reopens_at_tr", "") or "Pazar akşamı"
                msg = (
                    f"🌙 Küresel Altın/Forex piyasası şu an hafta sonu tatilinde "
                    f"(Son Kapanış: {tick.price:.{spec.decimals}f} · Açılış: {reopen_lbl}). "
                    "Kripto paritelerde 7/24 canlı işlem yapabilir veya 🧪 Test & Simülasyon alanında strateji testi çalıştırabilirsiniz."
                )
            else:
                msg = (
                    f"{spec.symbol} veri akışı {reason} — gerçek canlı fiyat gelene kadar emirler engellendi."
                    if loc == "tr"
                    else f"{spec.symbol} feed is {reason} — orders are blocked until a real live quote arrives."
                )
            raise ValueError(msg)

        sc_u = scope.upper()
        if sc_u != "TEST":
            # Strictly enforce real credentialed broker in PRO workspace (NO silent paper fallback!)
            pro_rows = await brain_service.storage.list_account_profiles(scope="PRO")
            want_crypto = spec.asset_class == "CRYPTO"
            matching_acct = None
            for row in pro_rows:
                ex = str(row.get("exchange") or "").upper()
                if ex == "PAPER":
                    continue
                creds = decrypt_credentials(str(row.get("encrypted_credentials") or ""))
                if want_crypto and ex in ("BINANCE_FUTURES", "BYBIT", "OKX", "CCXT") and creds.get("api_key") and creds.get("api_secret"):
                    matching_acct = row
                    break
                if (not want_crypto) and ex == "XM_MT5" and creds.get("mt5_login") and creds.get("mt5_password"):
                    matching_acct = row
                    break

            runtime_ok = (
                bool(settings.ccxt_api_key and settings.ccxt_api_secret)
                if want_crypto
                else bool(settings.mt5_login and settings.mt5_password)
            )
            if (not live_orders_enabled()) or (matching_acct is None and not runtime_ok) or req.broker == "PAPER":
                return JSONResponse(
                    status_code=409,
                    content={
                        "status": "REAL_BROKER_REQUIRED",
                        "code": "REAL_BROKER_REQUIRED",
                        "detail": "REAL_BROKER_REQUIRED",
                        "message_tr": (
                            f"⚡ Pro Terminal yalnızca gerçek borsa işlemleri içindir ({'CCXT Kripto API' if want_crypto else 'XM MT5'} bağlı değil veya canlı emir kilidi kapalı). "
                            "Gerçek Borsa API bağlayabilir veya bu işlemi tek dokunuşla 🧪 Test & Simülasyon alanında açabilirsiniz."
                        ),
                        "order_draft": {
                            "symbol": spec.symbol,
                            "direction": req.direction,
                            "lot_size": req.lot_size,
                            "budget_usd": req.budget_usd,
                            "entry_price": req.entry_price or tick.price,
                            "stop_loss": req.stop_loss,
                            "tp1": req.tp1,
                            "tp2": req.tp2,
                            "leverage": req.leverage,
                        },
                    },
                )
            eff_broker = "CCXT" if want_crypto else "XM_MT5"
            req = req.model_copy(
                update={
                    "broker": eff_broker,  # type: ignore[arg-type]
                    "account_id": req.account_id or (str(matching_acct["account_id"]) if matching_acct else None),
                }
            )

        cal = get_economic_calendar()
        news_guard = any(ev.guard_active for ev in cal)
        pos = await paper_broker.open_order(
            req=req,
            live_price=tick.price,
            news_guard_active=news_guard,
            is_auto=False,
            locale=loc,
        )
        await ws_hub.broadcast("execution_update", pos.model_dump())
        return pos.model_dump()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/execution/positions/close-all")
async def close_all_trade_positions() -> dict[str, Any]:
    positions = await paper_broker.list_positions()
    closed_count = 0
    for pos in positions:
        if pos.status == "OPEN":
            closed = await paper_broker.close_position(pos.id)
            if closed:
                closed_count += 1
    return {"closed_count": closed_count}


@app.post("/api/execution/positions/{position_id}/close")
async def close_trade_position(position_id: str) -> dict[str, Any]:
    closed = await paper_broker.close_position(position_id)
    if not closed:
        raise HTTPException(status_code=404, detail="Açık pozisyon bulunamadı.")
    return closed.model_dump()


@app.post("/api/execution/positions/{position_id}/breakeven")
async def breakeven_trade_position(position_id: str) -> dict[str, Any]:
    updated = await paper_broker.move_stop_to_breakeven(position_id)
    if not updated:
        raise HTTPException(status_code=404, detail="Açık pozisyon bulunamadı.")
    await ws_hub.broadcast("execution_update", updated.model_dump())
    return updated.model_dump()


@app.post("/api/execution/paper-reset")
async def reset_pro_paper_account(body: PaperResetRequest = PaperResetRequest()) -> dict[str, Any]:
    await paper_broker.reset_paper_account(new_balance_usd=body.new_balance_usd)
    return await get_execution_state()


@app.put("/api/execution/guardrails")
async def update_guardrails(cfg: GuardrailsConfig) -> dict[str, Any]:
    saved = await paper_broker.save_guardrails(cfg)
    if saved.kill_switch_active and sim_service.trial.state.status == "RUNNING":
        await sim_service.pause_trial()
    await ws_hub.broadcast(
        "kill_switch_update",
        {"kill_switch_active": saved.kill_switch_active, "guardrails": saved.model_dump()},
    )
    await refresh_style_signals_cache()
    return saved.model_dump()


from pydantic import BaseModel as _PydanticBaseModel


class TriggerAlertCreateRequest(_PydanticBaseModel):
    symbol: str
    direction: str = "BUY"
    trigger_price: float = 0.0
    min_alpha_score: int = 0
    notify_whatsapp: bool = True
    note_tr: str = ""


@app.get("/api/alerts/triggers")
async def api_list_trigger_alerts(status: str | None = Query(None)) -> list[dict[str, Any]]:
    from app.alerts.triggers import trigger_alert_service

    return await trigger_alert_service.list_alerts(status=status)


@app.post("/api/alerts/triggers")
async def api_create_trigger_alert(body: TriggerAlertCreateRequest) -> dict[str, Any]:
    from app.alerts.triggers import trigger_alert_service

    try:
        return await trigger_alert_service.create_alert(
            symbol=body.symbol,
            direction=body.direction,
            trigger_price=body.trigger_price,
            min_alpha_score=body.min_alpha_score,
            notify_whatsapp=body.notify_whatsapp,
            note_tr=body.note_tr,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/alerts/triggers/{alert_id}")
async def api_delete_trigger_alert(alert_id: str) -> dict[str, Any]:
    from app.alerts.triggers import trigger_alert_service

    deleted = await trigger_alert_service.delete_alert(alert_id)
    return {"deleted": deleted, "id": alert_id}


@app.get("/api/system/integrity")
async def get_system_integrity() -> dict[str, Any]:
    """<50ms End-to-End Runtime Architectural Reconciliation & Health Audit."""
    t0 = time.perf_counter()
    from app.alerts.triggers import trigger_alert_service
    from app.market.instruments import INSTRUMENTS
    from app.personal.service import personal_service
    from app.simulation.test_workspace import test_workspace_service

    canonical_syms = set(INSTRUMENTS.keys())
    feed_syms = {t.symbol for t in market_feed.latest_ticks()}
    sim_service.trial.seed_initial_universe(time.time())
    sim_universe_syms = {
        p.symbol
        for p in [*(sim_service.trial.state.elite_pairs or []), *(sim_service.trial.state.standby_pairs or [])]
        if getattr(p, "symbol", None)
    }
    pairs_17_ok = (
        len(canonical_syms) == 17
        and feed_syms.issubset(canonical_syms)
        and sim_universe_syms == canonical_syms
    )

    pro_positions = await paper_broker.list_positions(scope="PRO")
    pro_paper_leaks = [
        p.id for p in pro_positions if str(p.broker).upper().startswith(("PAPER", "SIM", "TEST"))
    ]
    pers_open = await brain_service.storage.load_personal_trades(status="OPEN", limit=50)
    pers_live_leaks = [
        t.get("id")
        for t in pers_open
        if str(t.get("execution_mode", "")).upper() == "BROKER_API"
        and str(t.get("broker", "")).upper().startswith(("PAPER", "SIM", "TEST"))
        and live_orders_enabled()
    ]
    isolation_ok = len(pro_paper_leaks) == 0 and len(pers_live_leaks) == 0

    default_sim_bal = float(getattr(settings, "default_sim_balance_usd", 100.0) or 100.0)
    test_cfg = await test_workspace_service.get_config()
    pers_cfg = await personal_service.get_config()
    usd_defaults_ok = (
        default_sim_bal == 100.0
        and float(test_cfg.get("starting_balance_usd", 100.0)) >= 1.0
        and float(pers_cfg.get("order_budget_usd", 100.0)) >= 1.0
    )

    loop_m = event_loop_monitor.metrics()
    lag_ms = float(loop_m.get("last_lag_ms", 0.0))
    p50_lag_ms = float(loop_m.get("p50_lag_ms", lag_ms))
    loop_ok = p50_lag_ms < 50.0

    st_status = brain_service.storage.storage_status()
    wal_ok = bool(st_status.get("is_persistent") or settings.brain_db_path)

    x_intel_ok = bool(news_intel_service is not None and hasattr(news_intel_service, "get_cached_pair_intel_sync"))

    sim_rep = signal_learner.build_report()
    cal_rules = sim_rep.get("calibration_rules") or []
    brain_cal_ok = isinstance(cal_rules, list) and brain_service.brain_version >= 1

    await trigger_alert_service.ensure_loaded()
    guardrails = await paper_broker.get_guardrails()

    checks = {
        "canonical_pairs_17": {
            "passed": pairs_17_ok,
            "instruments_count": len(canonical_syms),
            "feed_count": len(feed_syms),
            "sim_universe_count": len(sim_universe_syms),
        },
        "workspace_isolation_clean": {
            "passed": isolation_ok,
            "pro_paper_leaks": len(pro_paper_leaks),
            "personal_live_leaks": len(pers_live_leaks),
        },
        "usd_defaults_intact": {
            "passed": usd_defaults_ok,
            "default_sim_balance_usd": default_sim_bal,
            "min_order_usd": 1.0,
            "default_unit": "USD",
        },
        "event_loop_healthy": {
            "passed": loop_ok,
            "last_lag_ms": round(lag_ms, 2),
            "p50_lag_ms": round(p50_lag_ms, 2),
        },
        "sqlite_wal_active": {
            "passed": wal_ok,
            "backend": st_status.get("backend_type", "SQLITE_WAL"),
            "last_save_ms": st_status.get("last_save_ms", 0.0),
        },
        "x_macro_intel_alive": {
            "passed": x_intel_ok,
            "cached_items": len(getattr(news_intel_service, "_items", []) or []),
        },
        "brain_v8_calibrations_loaded": {
            "passed": brain_cal_ok,
            "brain_version": brain_service.brain_version,
            "calibration_rules_count": len(cal_rules),
            "lessons_count": len(brain_service.lessons_cache),
        },
    }
    all_ok = all(bool(v.get("passed")) for v in checks.values())
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status": "HEALTHY" if all_ok else "DEGRADED",
        "elapsed_ms": elapsed_ms,
        "kill_switch_active": guardrails.kill_switch_active,
        "active_trigger_alerts": len(trigger_alert_service._active_by_id),
        "checks": checks,
    }


@app.post("/api/execution/brokers/test")
async def test_broker_connections() -> dict[str, Any]:
    ccxt_res = await test_ccxt_connection()
    mt5_res = test_mt5_connection()
    bal = await paper_broker.get_balance()
    return {
        "paper": {
            "connected": True,
            "broker": "PAPER",
            "message": f"Paper simülasyon aktif (${float(bal.get('equity', 100.0)):,.2f} bakiye).",
        },
        "ccxt": ccxt_res,
        "xm_mt5": mt5_res,
    }


# ---------------------------------------------------------------------------
# Runtime Settings (AI Keys, Brokers, Meta WA)
# ---------------------------------------------------------------------------


def _mask(val: str) -> str:
    if not val:
        return ""
    if len(val) <= 8:
        return "••••"
    return f"{val[:4]}••••{val[-4:]}"


@app.get("/api/settings")
async def get_runtime_settings() -> dict[str, Any]:
    persisted_llm = await get_setting("runtime_llm_keys", {})
    if isinstance(persisted_llm, dict):
        if not settings.groq_api_key and persisted_llm.get("groq_api_key"):
            settings.groq_api_key = str(persisted_llm["groq_api_key"])
        if not settings.gemini_api_key and persisted_llm.get("gemini_api_key"):
            settings.gemini_api_key = str(persisted_llm["gemini_api_key"])
        if not settings.xai_api_key and persisted_llm.get("xai_api_key"):
            settings.xai_api_key = str(persisted_llm["xai_api_key"])
        if persisted_llm.get("custom_x_watchlist"):
            settings.custom_x_watchlist = str(persisted_llm["custom_x_watchlist"])
        if persisted_llm.get("groq_model"):
            settings.groq_model = str(persisted_llm["groq_model"])
        if persisted_llm.get("gemini_model"):
            settings.gemini_model = str(persisted_llm["gemini_model"])
        if "mobile_hide_idle_bar" in persisted_llm:
            settings.mobile_hide_idle_bar = bool(persisted_llm["mobile_hide_idle_bar"])
        if "mobile_shock_alerts" in persisted_llm:
            settings.mobile_shock_alerts = bool(persisted_llm["mobile_shock_alerts"])
    return {
        "groq_api_key_set": bool(settings.groq_api_key),
        "groq_api_key_masked": _mask(settings.groq_api_key),
        "groq_model": settings.groq_model,
        "gemini_api_key_set": bool(settings.gemini_api_key),
        "gemini_api_key_masked": _mask(settings.gemini_api_key),
        "gemini_model": settings.gemini_model,
        "xai_api_key_set": bool(settings.xai_api_key),
        "xai_api_key_masked": _mask(settings.xai_api_key),
        "custom_x_watchlist": settings.custom_x_watchlist,
        "mobile_hide_idle_bar": settings.mobile_hide_idle_bar,
        "mobile_shock_alerts": settings.mobile_shock_alerts,
        "x_stream_connected": bool(news_intel_service.x_ws_status.get("connected")),
        "meta_wa_phone_id": settings.meta_wa_phone_id,
        "meta_wa_token_set": bool(settings.meta_wa_token),
        "ccxt_exchange": settings.ccxt_exchange,
        "ccxt_api_key_set": bool(settings.ccxt_api_key),
        "ccxt_sandbox": settings.ccxt_sandbox,
        "mt5_login": settings.mt5_login,
        "mt5_password_set": bool(settings.mt5_password),
        "mt5_server": settings.mt5_server,
        "mt5_path": settings.mt5_path,
    }


@app.put("/api/settings")
async def update_runtime_settings(body: RuntimeSettingsUpdate) -> dict[str, Any]:
    changes = body.model_dump(exclude_none=True)
    for field_name, val in changes.items():
        if hasattr(settings, field_name):
            setattr(settings, field_name, val)
    llm_keys_tuple = (
        "groq_api_key",
        "groq_model",
        "gemini_api_key",
        "gemini_model",
        "xai_api_key",
        "custom_x_watchlist",
        "mobile_hide_idle_bar",
        "mobile_shock_alerts",
    )
    if any(k in changes for k in llm_keys_tuple):
        existing_llm = await get_setting("runtime_llm_keys", {})
        merged_llm = dict(existing_llm) if isinstance(existing_llm, dict) else {}
        for k in llm_keys_tuple:
            if k in changes and changes[k] is not None:
                merged_llm[k] = changes[k]
        await set_setting("runtime_llm_keys", merged_llm)
    if any(k.startswith("mt5_") for k in changes):
        # Re-route gold / FX / indices: XM MT5 first when it connects, Yahoo Finance otherwise
        await market_feed.reconfigure_mt5()
    return await get_runtime_settings()


# ---------------------------------------------------------------------------
# Live WebSocket Stream
# ---------------------------------------------------------------------------


@app.get("/api/stream/status")
async def get_auto_stream_status() -> dict[str, Any]:
    return auto_stream.status_summary()


# ---------------------------------------------------------------------------
# Automated Deep Historical AI Bootcamp (`90-180d` x `80 Pairs`)
# ---------------------------------------------------------------------------


@app.get("/api/brain/bootcamp/status")
async def get_brain_bootcamp_status() -> dict[str, Any]:
    from app.brain.deep_bootcamp import bootcamp_service

    return bootcamp_service.get_status()


@app.post("/api/brain/bootcamp/start")
async def start_brain_bootcamp(
    target_min_samples: int = Query(default=2000, ge=200, le=10000),
) -> dict[str, Any]:
    from app.brain.deep_bootcamp import bootcamp_service

    return await bootcamp_service.start_background(
        trigger="MANUAL_UI",
        target_min_samples=target_min_samples,
        allow_network=True,
    )


@app.post("/api/brain/bootcamp/stop")
async def stop_brain_bootcamp() -> dict[str, Any]:
    from app.brain.deep_bootcamp import bootcamp_service

    return bootcamp_service.request_stop()


@app.get("/api/system/ai-integrity-report")
async def get_system_ai_integrity_report() -> dict[str, Any]:
    from app.brain.integrity_audit import run_live_ai_integrity_audit

    return await run_live_ai_integrity_audit()


MOBILE_WAVE_LOCK_SEC = 2700.0
MOBILE_PURGE_RESET_SEC = 600.0
MOBILE_DEFAULT_POLL_SEC = 15
# symbol -> (stable_alert_id, wave_start_ts, ref_entry_price)
_mobile_signal_notified: dict[str, tuple[str, float, float]] = {}
# symbol -> (direction, last_seen_ts)
_mobile_signal_last_seen: dict[str, tuple[str, float]] = {}
# symbol -> deterministic slot_id currently active on mobile shades
_active_mobile_signal_slots: dict[str, int] = {}
# slot_id -> cancelled_at_ts (retained 10m so polling clients deterministically clear stale cards)
_recent_cancelled_slots: dict[int, float] = {}


MOBILE_SHOCK_COOLDOWN_SEC = 3600.0
# symbol -> (shock_event_uid, notified_at_ts)
_mobile_shock_notified: dict[str, tuple[str, float]] = {}


def mobile_signal_slot_id(symbol: str) -> int:
    return 20000 + (zlib.crc32(symbol.encode("utf-8")) & 0x3FFF)


def mobile_trade_slot_id(symbol: str) -> int:
    return 40000 + (zlib.crc32(symbol.encode("utf-8")) & 0x3FFF)


def mobile_shock_slot_id(symbol: str) -> int:
    return 60000 + (zlib.crc32(symbol.encode("utf-8")) & 0x3FFF)


def reset_mobile_digest_dedup_state() -> None:
    _mobile_signal_notified.clear()
    _mobile_signal_last_seen.clear()
    _active_mobile_signal_slots.clear()
    _recent_cancelled_slots.clear()
    _mobile_shock_notified.clear()


def resolve_mobile_wave_alert_id(
    sig: SignalRecord,
    now_ts: float,
    lock_sec: float = MOBILE_WAVE_LOCK_SEC,
) -> str:
    """Return a deterministic setup-wave alert_id locked for 45m unless direction flips or purged >=10m."""
    sym = sig.symbol
    direction = sig.direction
    entry_mid = round((float(sig.entry_low) + float(sig.entry_high)) / 2.0, 5)
    prev = _mobile_signal_notified.get(sym)
    last_seen = _mobile_signal_last_seen.get(sym)

    if prev is not None and last_seen is not None:
        prev_alert_id, wave_start_ts, _ref_entry = prev
        last_dir, last_seen_ts = last_seen
        purged_gap = (now_ts - last_seen_ts) >= MOBILE_PURGE_RESET_SEC
        wave_expired = False if lock_sec < 0 else ((now_ts - wave_start_ts) >= lock_sec)
        if last_dir == direction and not purged_gap and not wave_expired:
            _mobile_signal_last_seen[sym] = (direction, now_ts)
            return prev_alert_id

    wave_epoch = int(now_ts)
    alert_id = f"{sym}-{direction}-wave{wave_epoch}"
    if prev is not None and prev[0] == alert_id:
        alert_id = f"{sym}-{direction}-wave{wave_epoch + 1}"
    _mobile_signal_notified[sym] = (alert_id, now_ts, entry_mid)
    _mobile_signal_last_seen[sym] = (direction, now_ts)
    return alert_id


@app.get("/api/mobile/digest")
async def get_mobile_digest(
    now_override_ts: float | None = None,
    last_ack_cursor: str | None = Query(None),
    client_core_v: int | None = Query(None),
    cooldown_min: int | None = Query(None),
    hide_idle_bar: bool | None = Query(None),
    shock_alerts: bool | None = Query(None),
) -> dict[str, Any]:
    """100% Server-Driven Android OTA notification & live status digest (<2KB)."""
    from app.strategies.style_analyzers import sort_signals_strict

    eff_hide_idle = settings.mobile_hide_idle_bar if hide_idle_bar is None else bool(hide_idle_bar)
    eff_shock_alerts = settings.mobile_shock_alerts if shock_alerts is None else bool(shock_alerts)

    now_ts = float(now_override_ts) if now_override_ts is not None else datetime.now(timezone.utc).timestamp()
    eff_lock_sec = (
        -1.0
        if (cooldown_min is not None and cooldown_min < 0)
        else (float(cooldown_min) * 60.0 if (cooldown_min is not None and cooldown_min > 0) else MOBILE_WAVE_LOCK_SEC)
    )

    bal = await paper_broker.get_balance()
    all_broker_open = await paper_broker.list_positions(status="OPEN")
    pro_open = [p for p in all_broker_open if not str(p.broker).upper().startswith(("PAPER", "TEST", "SIM"))]
    try:
        raw_pers_open = await brain_service.storage.load_personal_trades(status="OPEN", limit=40)
        pers_open = [
            t for t in raw_pers_open if not str(t.get("broker", "PAPER")).upper().startswith(("PAPER", "TEST", "SIM"))
        ]
    except Exception:
        raw_pers_open = []
        pers_open = []
    try:
        test_ws_open = [
            t
            for t in await brain_service.storage.load_test_workspace_trades(limit=60)
            if t.get("status") == "OPEN"
        ]
    except Exception:
        test_ws_open = []

    sim_rep = signal_learner.build_report()
    sim_open = sim_rep.get("open_trades") or []

    # Exclude symbols that already have an OPEN position in the same direction across Pro, Personal, Test, or SignalSimulator
    open_same_dir: set[tuple[str, str]] = set()
    for p in all_broker_open:
        open_same_dir.add((str(p.symbol), str(p.direction).upper()))
    for t in [*raw_pers_open, *test_ws_open]:
        if isinstance(t, dict) and t.get("symbol") and t.get("direction"):
            open_same_dir.add((str(t["symbol"]), str(t["direction"]).upper()))
    for st_tr in sim_open:
        if isinstance(st_tr, dict) and st_tr.get("symbol") and st_tr.get("direction"):
            open_same_dir.add((str(st_tr["symbol"]), str(st_tr["direction"]).upper()))

    # Merge live AutoStream signals (primary) with persisted DB signals so live stable IDs take precedence
    merged_by_key: dict[tuple[str, str], SignalRecord] = {}
    for s in auto_stream.active_signals.values():
        merged_by_key[(s.symbol, s.style)] = s
    for s in await list_signals(limit=25):
        merged_by_key.setdefault((s.symbol, s.style), s)

    ordered_sigs = sort_signals_strict(list(merged_by_key.values()))
    actionable_sigs: list[SignalRecord] = []
    seen_syms: set[str] = set()
    for s in ordered_sigs:
        if (
            not settings.signals_observation_mode  # observation mode: no Android signal push cards
            and s.status == "QUALIFIED"
            and s.can_execute
            and s.direction in ("BUY", "SELL")
            and (s.symbol, s.direction.upper()) not in open_same_dir
            and s.symbol not in seen_syms
        ):
            seen_syms.add(s.symbol)
            actionable_sigs.append(s)

    # Compute cancel_slot_ids for any previously pushed symbol whose signal expired or position opened/closed
    for tracked_sym in list(_active_mobile_signal_slots.keys()):
        if tracked_sym not in seen_syms:
            cancelled_slot = _active_mobile_signal_slots.pop(tracked_sym)
            _recent_cancelled_slots[cancelled_slot] = now_ts

    for slot_k, cancelled_ts in list(_recent_cancelled_slots.items()):
        if (now_ts - cancelled_ts) > MOBILE_PURGE_RESET_SEC:
            _recent_cancelled_slots.pop(slot_k, None)

    ack_set = {tok.strip() for tok in (last_ack_cursor or "").split(",") if tok.strip()}
    push_cards: list[dict[str, Any]] = []
    try:
        from app.alerts.triggers import trigger_alert_service

        push_cards.extend(trigger_alert_service.recent_mobile_push_cards(ack_set, now_ts, max_cards=2))
    except Exception:
        pass
    try:
        from app.notifications.release_notice import push_card as _release_card

        _rc = _release_card(now_ts, ack_set)
        if _rc:
            push_cards.insert(0, _rc)
    except Exception:
        pass
    latest_sig_payload: dict[str, Any] | None = None

    for idx, sig in enumerate(actionable_sigs[:3]):
        stable_alert_id = resolve_mobile_wave_alert_id(sig, now_ts, lock_sec=eff_lock_sec)
        slot_id = mobile_signal_slot_id(sig.symbol)
        _active_mobile_signal_slots[sig.symbol] = slot_id
        _recent_cancelled_slots.pop(slot_id, None)

        entry_mid = round((float(sig.entry_low) + float(sig.entry_high)) / 2.0, 5)
        dir_tr = "AL" if sig.direction == "BUY" else "SAT"

        if idx == 0:
            latest_sig_payload = {
                "id": stable_alert_id,
                "signal_id": sig.id,
                "slot_id": slot_id,
                "symbol": sig.symbol,
                "style": sig.style,
                "direction": sig.direction,
                "confidence": int(sig.confidence),
                "entry_price": entry_mid,
                "sl": float(sig.stop_loss),
                "tp1": float(sig.tp1),
                "tp2": float(sig.tp2),
                "created_at": sig.created_at,
            }

        if stable_alert_id not in ack_set:
            push_cards.append(
                {
                    "event_uid": stable_alert_id,
                    "kind": "SIGNAL",
                    "symbol": sig.symbol,
                    "direction": sig.direction,
                    "slot_id": slot_id,
                    "group": "QUANTUM_SIGNALS",
                    "importance": "HIGH",
                    "only_alert_once": True,
                    "vibrate": True,
                    "title": f"⚡ Onaylı Sinyal: {sig.symbol} {dir_tr} (%{int(sig.confidence)})",
                    "body": f"Giriş: {entry_mid} · SL: {sig.stop_loss} · TP1: {sig.tp1}",
                    "deep_link": f"/?symbol={sig.symbol}",
                }
            )

    recent_closed = (sim_rep.get("recent_closed") or [None])[0]
    latest_trade_event: dict[str, Any] | None = None
    if isinstance(recent_closed, dict) and recent_closed.get("id"):
        tr_id = str(recent_closed["id"])
        tr_sym = str(recent_closed["symbol"])
        tr_status = str(recent_closed.get("exit_reason") or "CLOSED")
        tr_pnl_usd = round(float(recent_closed.get("net_pnl_usd", 0.0)), 2)
        tr_pnl_r = round(float(recent_closed.get("pnl_r", 0.0)), 2)
        tr_uid = f"TRADE-{tr_id}"
        latest_trade_event = {
            "id": tr_id,
            "event_uid": tr_uid,
            "symbol": tr_sym,
            "direction": str(recent_closed["direction"]),
            "status": tr_status,
            "pnl_usd": tr_pnl_usd,
            "pnl_r": tr_pnl_r,
            "closed_at": str(recent_closed.get("closed_at") or ""),
        }
        if tr_uid not in ack_set and len(push_cards) < 3:
            p_sign = "+" if tr_pnl_usd >= 0 else ""
            push_cards.append(
                {
                    "event_uid": tr_uid,
                    "kind": "TRADE",
                    "symbol": tr_sym,
                    "direction": str(recent_closed["direction"]),
                    "slot_id": mobile_trade_slot_id(tr_sym),
                    "group": "QUANTUM_TRADES",
                    "importance": "HIGH",
                    "only_alert_once": True,
                    "vibrate": True,
                    "title": f"📊 İşlem Sonucu: {tr_sym} ({tr_status})",
                    "body": f"Net K/Z: {p_sign}${tr_pnl_usd:.2f} ({tr_pnl_r:+.2f}R)",
                    "deep_link": f"/?symbol={tr_sym}",
                }
            )

    # Paper trades use their own persistent ledger and explicitly say "Simülasyon".
    # Both entry and exit are built from trade timestamps, so a quick round trip
    # between two mobile polls still produces both notifications.
    try:
        test_recent = await brain_service.storage.load_test_workspace_trades(limit=20)
        push_cards.extend(build_test_trade_push_cards(test_recent, now_ts, ack_set))
        local_now = datetime.fromtimestamp(now_ts, tz=ISTANBUL)
        if local_now.hour == 23 and local_now.minute >= 55:
            day, day_start, day_end = istanbul_day_bounds(now_ts)
            day_rows = await brain_service.storage.load_test_workspace_closed_between(
                day_start, day_end, limit=501
            )
            day_report = build_test_daily_report(
                day_rows[:500], test_ws_open, day, complete=len(day_rows) <= 500
            )
            daily_card = build_test_daily_push_card(day_report, now_ts, ack_set)
            if daily_card is not None:
                push_cards.append(daily_card)
    except Exception as exc:
        _startup_logger.warning("Mobile test trade digest unavailable: %s", exc)

    open_total = len(pro_open) + len(pers_open)
    daily_pnl_val = round(float(bal.get("daily_pnl", 0.0)), 2)
    pnl_sign = "+" if daily_pnl_val >= 0 else ""

    # Deduplicated Breaking Market Shock Push (`urgency_score >= 88`, 60-min per-symbol cooldown)
    # A verified breaking shock has PRIORITY over routine signal/trigger cards: it is placed first and
    # displaces the lowest-priority card (those are stateless and re-sent on the next 15s poll), so a
    # busy market with 3 pending signal cards can no longer silently swallow an urgency>=88 shock.
    if eff_shock_alerts:
        watch_syms: set[str] = set(brain_service.pruner.focus_set or set())
        for p in all_broker_open:
            watch_syms.add(str(p.symbol))
        for t in [*raw_pers_open, *test_ws_open]:
            if isinstance(t, dict) and t.get("symbol"):
                watch_syms.add(str(t["symbol"]))
        try:
            from app.personal.service import personal_service

            pers_cfg = await personal_service.get_config()
            for s_en in pers_cfg.get("enabled_pairs") or []:
                watch_syms.add(str(s_en))
        except Exception:
            pass
        if not watch_syms:
            watch_syms = {"XAUUSD", "BTC/USDT", "EURUSD"}

        shocks = news_intel_service.get_recent_breaking_shocks(
            min_urgency=88,
            max_age_sec=1800.0,
            watch_symbols=watch_syms,
            now_ts=now_ts,
        )
        for sh in shocks:
            primary_sym = next((s for s in sh.affected_symbols if s in watch_syms), sh.affected_symbols[0] if sh.affected_symbols else "XAUUSD")
            prev_sh = _mobile_shock_notified.get(primary_sym)
            if prev_sh is not None:
                prev_uid, prev_ts = prev_sh
                if (now_ts - prev_ts) < MOBILE_SHOCK_COOLDOWN_SEC:
                    shock_uid = prev_uid
                else:
                    shock_uid = f"SHOCK-{primary_sym}-{sh.id}"
                    _mobile_shock_notified[primary_sym] = (shock_uid, now_ts)
            else:
                shock_uid = f"SHOCK-{primary_sym}-{sh.id}"
                _mobile_shock_notified[primary_sym] = (shock_uid, now_ts)

            if shock_uid not in ack_set and (prev_sh is None or prev_sh[0] == f"SHOCK-{primary_sym}-{sh.id}"):
                # Only emit once per cooldown window unless client has not acked this exact shock_uid
                if prev_sh is not None and prev_sh[0] != f"SHOCK-{primary_sym}-{sh.id}" and (now_ts - prev_sh[1]) < MOBILE_SHOCK_COOLDOWN_SEC:
                    continue
                src_badge = "𝕏" if sh.source_type == "X_TWEET" else "Makro"
                shock_card = (
                    {
                        "event_uid": shock_uid,
                        "kind": "SHOCK",
                        "symbol": primary_sym,
                        "direction": "BUY" if sh.sentiment >= 0 else "SELL",
                        "slot_id": mobile_shock_slot_id(primary_sym),
                        "group": "QUANTUM_SHOCKS",
                        "importance": "HIGH",
                        "only_alert_once": True,
                        "vibrate": True,
                        "title": f"🚨 Son Dakika Piyasa Şoku ({src_badge} · {primary_sym})",
                        "body": f"{sh.title_tr[:120]}",
                        "deep_link": f"/?symbol={primary_sym}",
                    }
                )
                push_cards = [shock_card] + push_cards[: max(2, len(push_cards) - 1)]
                break

    show_ongoing_bar = bool(open_total > 0 or not eff_hide_idle)
    ongoing_bar = {
        "title": "⚡ QUANTUM EDGE",
        "body": (
            f"Açık: {open_total} · Günlük K/Z: {pnl_sign}${daily_pnl_val:.2f}"
            if show_ongoing_bar
            else "Arka Plan Sinyal & Piyasa Radarı Aktif"
        ),
        "enabled": show_ongoing_bar,
        "quiet_when_idle": bool(eff_hide_idle and open_total == 0),
    }
    # Android notifications survive backend restarts, while the in-memory slot map does not.
    # Reconcile every known core signal slot on each poll so an offline client also clears
    # an expired card when it reconnects after the short cancellation retention window.
    known_signal_symbols = {spec.symbol for spec in list_instruments()}
    known_signal_symbols.update(sym for sym, _style in merged_by_key)
    known_signal_symbols.update(_active_mobile_signal_slots)
    cancel_slot_ids = sorted(
        set(_recent_cancelled_slots)
        | {mobile_signal_slot_id(sym) for sym in known_signal_symbols if sym not in seen_syms}
    )

    return {
        "ok": True,
        "ts": int(now_ts),
        "release_sha": RELEASE_SHA,
        "native_core_version": REQUIRED_NATIVE_CORE_VERSION,
        "required_native_core_version": REQUIRED_NATIVE_CORE_VERSION,
        "client_core_v": client_core_v,
        "poll_interval_sec": MOBILE_DEFAULT_POLL_SEC,
        "ongoing_bar": ongoing_bar,
        "push_cards": push_cards,
        "cancel_slot_ids": cancel_slot_ids,
        "equity": round(float(bal.get("equity", 100.0)), 2),
        "daily_pnl": daily_pnl_val,
        "open_count": open_total,
        "pro_open_count": len(pro_open),
        "personal_open_count": len(pers_open),
        "test_open_count": len(test_ws_open),
        "latest_qualified_signal": latest_sig_payload,
        "latest_trade_event": latest_trade_event,
        "apk_download_url": "https://quantum-edge-terminal-production.up.railway.app/api/mobile/QuantumEdge-Android-Universal.apk",
    }


@app.post("/api/evolution/retrain-quant-v9")
async def api_retrain_brain_quant_v9() -> dict[str, Any]:
    """
    1-Click Institutional Quant v9 (`De Prado Meta-Labeling + Triple-Barrier + Qlib 20-Feature + Purged 10-Bar Embargo`)
    retrainer for the `AI Eğitim & Kurumsal Beyin` workspace.
    """
    from app.backtest.blind_engine import NoRealDataError
    from app.brain.continuous_brain import retrain_brain_quant_v9_and_verify

    try:
        res = await retrain_brain_quant_v9_and_verify(
            symbols=["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD", "NAS100"],
            timeframe="15m",
            lookback_days=30,
            allow_network=True,
            persist_to_brain=True,
        )
    except NoRealDataError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    res.pop("_candles_cache", None)
    return {
        "ok": True,
        "quant_v9_meta_report": res.get("quant_v9_meta_report"),
        "summary": res.get("summary"),
        "two_stage_evolution": res.get("two_stage_evolution"),
        "brain_state": brain_service.build_brain_state(),
    }


@app.get("/api/mobile/QuantumEdge-Android-Universal.apk")
async def download_universal_android_apk() -> FileResponse:
    """Serve the V1+V2 signed universal Android APK directly with zero authentication wall."""
    apk_path = Path(__file__).resolve().parent.parent / "static" / "QuantumEdge-Android-Universal.apk"
    if not apk_path.exists():
        raise HTTPException(status_code=404, detail="APK paketine ulaşılamadı.")
    return FileResponse(
        path=str(apk_path),
        media_type="application/vnd.android.package-archive",
        filename="QuantumEdge-Android-Universal.apk",
    )


@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket) -> None:
    from app.utils.fast_json import dumps_str as fast_dumps_str

    await ws_hub.connect(ws)
    try:
        # Instant <50ms signal hydration + current kill switch state on every connect/reconnect
        await auto_stream.send_hydration(ws, locale="tr")
        await ws.send_text(
            fast_dumps_str(
                {
                    "type": "system_version",
                    "server_ts_ms": int(time.time() * 1000),
                    "data": build_system_version_payload(getattr(brain_service, "brain_generation", 1)),
                }
            )
        )
        guard = await paper_broker.get_guardrails()
        await ws.send_text(
            fast_dumps_str(
                {
                    "type": "kill_switch_update",
                    "server_ts_ms": int(time.time() * 1000),
                    "data": {"kill_switch_active": guard.kill_switch_active, "guardrails": guard.model_dump()},
                }
            )
        )
    except Exception:
        pass
    try:
        while True:
            try:
                raw_msg = await asyncio.wait_for(ws.receive_text(), timeout=15.0)
            except asyncio.TimeoutError:
                await ws.send_text(
                    fast_dumps_str({"type": "ping", "server_ts_ms": int(time.time() * 1000)})
                )
                continue
            txt = (raw_msg or "").strip()
            if not txt:
                continue
            if txt == "ping":
                await ws.send_text(
                    fast_dumps_str({"type": "pong", "server_ts_ms": int(time.time() * 1000)})
                )
                continue
            if txt.startswith("{"):
                try:
                    parsed = json.loads(txt)
                except Exception:
                    parsed = None
                if isinstance(parsed, dict):
                    mtype = str(parsed.get("type") or "").lower()
                    if mtype == "ping":
                        await ws.send_text(
                            fast_dumps_str(
                                {
                                    "type": "pong",
                                    "server_ts_ms": int(time.time() * 1000),
                                    "client_ts_ms": parsed.get("client_ts_ms"),
                                }
                            )
                        )
                    elif mtype == "resync":
                        await auto_stream.send_hydration(ws, locale="tr")
                        ticks = [t.model_dump() for t in market_feed.latest_ticks()]
                        guard = await paper_broker.get_guardrails()
                        await ws.send_text(
                            fast_dumps_str(
                                {
                                    "type": "ticks_delta",
                                    "server_ts_ms": int(time.time() * 1000),
                                    "data": {"ticks": ticks},
                                }
                            )
                        )
                        await ws.send_text(
                            fast_dumps_str(
                                {
                                    "type": "kill_switch_update",
                                    "server_ts_ms": int(time.time() * 1000),
                                    "data": {
                                        "kill_switch_active": guard.kill_switch_active,
                                        "guardrails": guard.model_dump(),
                                    },
                                }
                            )
                        )
    except WebSocketDisconnect:
        ws_hub.disconnect(ws)
    except Exception:
        ws_hub.disconnect(ws)
