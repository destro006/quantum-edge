"""FastAPI Async Job Runner, WebSocket Streamer & CSV/TXT Exporter for Blind Backtest Studio v3."""

from __future__ import annotations

import asyncio
import csv
from datetime import datetime, timezone
import io
import time
from typing import Any
import uuid

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from app.backtest.blind_engine import (
    BlindBacktestConfig,
    run_blind_portfolio_backtest,
    train_and_verify_blind_mistakes,
)

router = APIRouter(prefix="/api/backtest", tags=["blind-backtest"])

# Bounded in-memory job & replay store (`MAX_JOBS = 12`)
MAX_JOBS = 12
_jobs: dict[str, dict[str, Any]] = {}
_replay_store: dict[str, dict[str, dict[str, Any]]] = {}
_latest_completed_job_id: str | None = None
_cold_init_lock = asyncio.Lock()


def _prune_old_jobs() -> None:
    while len(_jobs) > MAX_JOBS:
        oldest_key = next(iter(_jobs.keys()))
        _jobs.pop(oldest_key, None)
        _replay_store.pop(oldest_key, None)


async def _broadcast_ws(event_type: str, payload: dict[str, Any]) -> None:
    try:
        from app.services.engine_loop import ws_hub

        await ws_hub.broadcast(event_type, payload)
    except Exception:
        pass


async def _execute_job(job_id: str, cfg: BlindBacktestConfig, allow_network: bool = True) -> dict[str, Any]:
    global _latest_completed_job_id
    job = _jobs[job_id]
    job["status"] = "RUNNING"

    async def _on_progress(prog: dict[str, Any]) -> None:
        job["progress"] = prog
        await _broadcast_ws("backtest_progress", {"job_id": job_id, **prog})

    try:
        raw_res = await run_blind_portfolio_backtest(
            cfg=cfg,
            progress_cb=_on_progress,
            allow_network=allow_network,
        )
        candles_cache = raw_res.pop("_candles_cache", {})
        _replay_store[job_id] = candles_cache

        result_payload = {
            "job_id": job_id,
            "status": "COMPLETED",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            **raw_res,
        }
        job["status"] = "COMPLETED"
        job["progress"] = {
            "progress_pct": 100.0,
            "current_symbol": "TAMAMLANDI",
            "completed_pairs": int(raw_res["summary"]["pairs_evaluated"]),
            "total_pairs": int(raw_res["summary"]["pairs_evaluated"]),
            "bars_scanned": int(raw_res["summary"]["bars_scanned_total"]),
            "trades_found": int(raw_res["summary"]["total_trades"]),
            "elapsed_ms": float(raw_res["elapsed_ms"]),
            "status": "COMPLETED",
        }
        job["result"] = result_payload
        _latest_completed_job_id = job_id

        await _broadcast_ws(
            "backtest_complete",
            {
                "job_id": job_id,
                "status": "COMPLETED",
                "summary": raw_res["summary"],
                "elapsed_ms": raw_res["elapsed_ms"],
            },
        )
        return result_payload
    except Exception as exc:
        job["status"] = "FAILED"
        job["error"] = str(exc)
        await _broadcast_ws("backtest_progress", {"job_id": job_id, "status": "FAILED", "error": str(exc)})
        raise


@router.post("/run")
async def start_blind_backtest(
    body: BlindBacktestConfig = BlindBacktestConfig(),
    wait: bool = Query(default=False),
) -> dict[str, Any]:
    if body.ml_blind_mode in (
        "EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
        "EXPANDING_WALK_FORWARD",
        "TRAIN_AND_VERIFY_2STAGE",
    ):
        body = body.model_copy(update={"persist_lessons_to_brain": True})
    from app.core.version import ENGINE_VERSION, make_backtest_job_id

    job_id = make_backtest_job_id(uuid.uuid4().hex[:8])
    _prune_old_jobs()
    _jobs[job_id] = {
        "job_id": job_id,
        "created_at": time.time(),
        "status": "QUEUED",
        "progress": {
            "progress_pct": 0.0,
            "current_symbol": "",
            "completed_pairs": 0,
            "total_pairs": 1,
            "bars_scanned": 0,
            "trades_found": 0,
            "elapsed_ms": 0.0,
            "status": "QUEUED",
        },
        "result": None,
        "error": None,
    }

    if wait or body.wait_for_completion:
        res = await _execute_job(job_id, body, allow_network=True)
        return {
            "job_id": job_id,
            "status": "COMPLETED",
            "progress": _jobs[job_id]["progress"],
            "result": res,
        }

    asyncio.create_task(_execute_job(job_id, body, allow_network=True))
    return {
        "job_id": job_id,
        "status": "RUNNING",
        "progress": _jobs[job_id]["progress"],
    }


@router.post("/train-and-verify")
async def start_two_stage_blind_evolution(
    body: BlindBacktestConfig = BlindBacktestConfig(),
    wait: bool = Query(default=False),
) -> dict[str, Any]:
    """
    1-Click `🧬 Kör Hatalardan Beyni Eğit & Doğrula (2-Aşamalı Evrim)` endpoint:
    Splits history into 60% Stage-1 Error Diagnosis & Brain Training + 40% Unseen Out-of-Sample Proof.
    """
    evo_cfg = body.model_copy(
        update={
            "ml_blind_mode": "TRAIN_AND_VERIFY_2STAGE",
            "persist_lessons_to_brain": True,
        }
    )
    return await start_blind_backtest(body=evo_cfg, wait=wait)


@router.post("/retrain-quant-v9")
async def start_quant_v9_retrain_and_verify(
    body: BlindBacktestConfig = BlindBacktestConfig(),
    wait: bool = Query(default=False),
) -> dict[str, Any]:
    """
    1-Click `🧬 Kurumsal Quant v9 (Meta-Label + Triple-Barrier) ile Beyni Yeniden Eğit & Doğrula` endpoint:
    Purges legacy negative-R habits, trains Brain v9 on Qlib 20-Feature Triple-Barrier events with
    Purged + 10-Bar Embargo validation, and proves positive out-of-sample expectancy (`EV > 0`, `PF > 1.25`).
    """
    from app.backtest.blind_engine import resolve_target_symbols
    from app.brain.continuous_brain import retrain_brain_quant_v9_and_verify

    from app.core.version import ENGINE_VERSION, make_backtest_job_id

    job_id = make_backtest_job_id(uuid.uuid4().hex[:8])
    _prune_old_jobs()
    syms = resolve_target_symbols(body)
    _jobs[job_id] = {
        "job_id": job_id,
        "created_at": time.time(),
        "status": "RUNNING",
        "progress": {
            "progress_pct": 2.0,
            "current_symbol": f"Quant {ENGINE_VERSION} Orderflow + SMC Başlatılıyor...",
            "completed_pairs": 0,
            "total_pairs": len(syms),
            "bars_scanned": 0,
            "trades_found": 0,
            "elapsed_ms": 0.0,
            "status": "RUNNING",
        },
        "result": None,
        "error": None,
    }

    async def _run_v9_job(allow_net: bool = True) -> dict[str, Any]:
        global _latest_completed_job_id
        job = _jobs[job_id]

        async def _on_prog(prog: dict[str, Any]) -> None:
            job["progress"] = prog
            await _broadcast_ws("backtest_progress", {"job_id": job_id, **prog})

        try:
            raw_res = await retrain_brain_quant_v9_and_verify(
                symbols=syms,
                timeframe=body.timeframe,
                lookback_days=body.lookback_days,
                starting_capital_usd=body.starting_capital_usd,
                stake_usd=body.stake_usd,
                leverage=body.leverage,
                allow_network=allow_net,
                persist_to_brain=True,
                progress_cb=_on_prog,
            )
            candles_cache = raw_res.pop("_candles_cache", {})
            _replay_store[job_id] = candles_cache
            result_payload = {
                "job_id": job_id,
                "status": "COMPLETED",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                **raw_res,
            }
            job["status"] = "COMPLETED"
            job["progress"] = {
                "progress_pct": 100.0,
                "current_symbol": "TAMAMLANDI",
                "completed_pairs": int(raw_res["summary"]["pairs_evaluated"]),
                "total_pairs": int(raw_res["summary"]["pairs_evaluated"]),
                "bars_scanned": int(raw_res["summary"]["bars_scanned_total"]),
                "trades_found": int(raw_res["summary"]["total_trades"]),
                "elapsed_ms": float(raw_res["elapsed_ms"]),
                "status": "COMPLETED",
            }
            job["result"] = result_payload
            _latest_completed_job_id = job_id
            await _broadcast_ws(
                "backtest_complete",
                {
                    "job_id": job_id,
                    "status": "COMPLETED",
                    "summary": raw_res["summary"],
                    "elapsed_ms": raw_res["elapsed_ms"],
                },
            )
            return result_payload
        except Exception as exc:
            job["status"] = "FAILED"
            job["error"] = str(exc)
            await _broadcast_ws("backtest_progress", {"job_id": job_id, "status": "FAILED", "error": str(exc)})
            raise

    if wait or body.wait_for_completion:
        res = await _run_v9_job(allow_net=True)
        return {
            "job_id": job_id,
            "status": "COMPLETED",
            "progress": _jobs[job_id]["progress"],
            "result": res,
        }

    asyncio.create_task(_run_v9_job(allow_net=True))
    return {
        "job_id": job_id,
        "status": "RUNNING",
        "progress": _jobs[job_id]["progress"],
    }


@router.get("/result/{job_id}")
async def get_blind_backtest_result(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Kör test kaydı bulunamadı.")
    return {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "error": job["error"],
        "result": job["result"],
    }


def _is_job_signature_fresh(job: dict[str, Any]) -> bool:
    """Invalidates cached `/latest` result whenever `brain_generation`, Bootcamp state, or rules evolve."""
    res = job.get("result")
    if not isinstance(res, dict):
        return False
    # Expire cached `/latest` snapshot after 180s so newly closed live candles are evaluated
    if (time.time() - float(job.get("created_at", 0.0) or 0.0)) > 180.0:
        return False
    try:
        from app.brain.meta_learner import brain_service

        cur_sig = brain_service.get_brain_generation_signature()
        prev_sig = res.get("brain_signature") or {}
        if int(prev_sig.get("brain_generation", -1)) != int(cur_sig["brain_generation"]):
            return False
        if bool(prev_sig.get("v9_bootcamp_completed", False)) != bool(cur_sig["v9_bootcamp_completed"]):
            return False
        if int(prev_sig.get("active_rules_count", -1)) != int(cur_sig["active_rules_count"]):
            return False
    except Exception:
        return True
    return True


@router.get("/latest")
async def get_latest_blind_backtest(
    symbol: str = Query(default="XAUUSD"),
) -> dict[str, Any]:
    """
    Returns the latest completed blind Walk-Forward run ONLY if its `brain_signature` matches the
    current `Beyin v9.{gen}` state; otherwise synthesizes a fresh zero-lookahead OOS proof run!
    """
    if _latest_completed_job_id and _latest_completed_job_id in _jobs:
        latest_job = _jobs[_latest_completed_job_id]
        if latest_job.get("result") is not None and _is_job_signature_fresh(latest_job):
            return {
                "job_id": _latest_completed_job_id,
                "status": "COMPLETED",
                "progress": latest_job["progress"],
                "result": latest_job["result"],
            }

    async with _cold_init_lock:
        if _latest_completed_job_id and _latest_completed_job_id in _jobs:
            latest_job = _jobs[_latest_completed_job_id]
            if latest_job.get("result") is not None and _is_job_signature_fresh(latest_job):
                return {
                    "job_id": _latest_completed_job_id,
                    "status": "COMPLETED",
                    "progress": latest_job["progress"],
                    "result": latest_job["result"],
                }

        seed_syms = ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD", "NAS100"]
        clean_sym = (symbol or "XAUUSD").strip().upper()
        if clean_sym and clean_sym not in seed_syms:
            seed_syms = [clean_sym, *seed_syms[:5]]

        baseline_cfg = BlindBacktestConfig(
            mode_ui="EASY",
            scope_preset="CUSTOM",
            selected_symbol=clean_sym or "XAUUSD",
            symbols=seed_syms,
            strategy_source="AB_COMPARE",
            compare_ab=True,
            timeframe="15m",
            lookback_days=30,
            ml_blind_mode="EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
            starting_capital_usd=100.0,
            stake_usd=25.0,
            leverage=3,
            persist_lessons_to_brain=False,
        )
        job_id = f"bt-init-{uuid.uuid4().hex[:8]}"
        _prune_old_jobs()
        _jobs[job_id] = {
            "job_id": job_id,
            "created_at": time.time(),
            "status": "RUNNING",
            "progress": {},
            "result": None,
            "error": None,
        }
        res = await _execute_job(job_id, baseline_cfg, allow_network=False)
        return {
            "job_id": job_id,
            "status": "COMPLETED",
            "progress": _jobs[job_id]["progress"],
            "result": res,
        }


@router.get("/replay-candles")
async def get_replay_candles(
    job_id: str = Query(...),
    symbol: str = Query(...),
) -> dict[str, Any]:
    sym_u = symbol.strip().upper()
    pack = _replay_store.get(job_id, {}).get(sym_u)
    if not pack:
        raise HTTPException(status_code=404, detail="Seçili parite için Replay mum verisi bulunamadı.")
    job = _jobs.get(job_id)
    trades_for_sym: list[dict[str, Any]] = []
    if job and job.get("result"):
        trades_for_sym = [t for t in job["result"].get("trades", []) if t.get("symbol") == sym_u]
    return {
        **pack,
        "trades": trades_for_sym,
    }


def _format_ts_iso(ts: int) -> str:
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return str(ts)


@router.get("/export/{job_spec}")
async def export_blind_backtest_report(job_spec: str) -> Response:
    """
    Server-driven report download (`/api/backtest/export/{job_id}.csv` or `{job_id}.txt`)
    with `Content-Disposition: attachment` for Desktop + Android WebView compatibility.
    """
    if "." in job_spec:
        job_id, ext = job_spec.rsplit(".", 1)
        fmt = ext.lower()
    else:
        job_id = job_spec
        fmt = "csv"

    job = _jobs.get(job_id)
    if not job or not job.get("result"):
        raise HTTPException(status_code=404, detail="İndirilecek kör test sonucu bulunamadı.")

    res = job["result"]
    s = res["summary"]
    trades = res.get("trades", [])

    if fmt == "txt":
        lines = [
            "======================================================================",
            "QUANTUM EDGE — %100 KOR (ZERO-LOOKAHEAD) STRATEJI & DOGRULUK RAPORU",
            "======================================================================",
            f"Rapor ID          : {job_id}",
            f"Tarih (UTC)       : {res.get('completed_at', '')}",
            f"Zaman Dilimi      : {s['timeframe']} ({s['lookback_days']} Gun)",
            f"Korluk Modu       : {s['ml_blind_mode']}",
            f"Maliyet Profili   : {s['cost_profile']} | Mum Ici Kural: {s['intrabar_tie_breaker']}",
            "----------------------------------------------------------------------",
            f"Baslangic Kasasi  : ${s['starting_capital_usd']:.2f}",
            f"Bitis Kasasi      : ${s['ending_equity_usd']:.2f}",
            f"Komisyon Sonrasi  : {s['net_profit_usd']:+.2f} USD ({s['net_profit_pct']:+.2f}% | {s['net_profit_r']:+.2f}R)",
            f"Toplam Komisyon   : ${s['total_fees_usd']:.2f} (Brut: ${s['gross_before_fees_usd']:.2f})",
            f"Toplam Islem      : {s['total_trades']} ({s['wins']} Kazanc / {s['losses']} Kayip)",
            f"Kazanma Orani WR  : %{s['win_rate_pct']:.1f} | Gerceklesen R:R: 1:{s['realized_rr']:.2f}",
            f"Net Kar Faktoru   : {s['profit_factor']:.2f} | Islem Basi Beklenti: {s['expectancy_r']:+.3f}R",
            f"Maksimum Dusus    : %{s['max_drawdown_pct']:.2f} (${s['max_drawdown_usd']:.2f})",
            f"Coklu Rejim Gecen : {s['multi_regime_passed_pairs']} / {s['pairs_evaluated']} Parite",
            "----------------------------------------------------------------------",
            "SON ISLEMLER (DENETLENEBILIR DEFTER):",
        ]
        for tr in trades[-120:]:
            lines.append(
                f"#{tr['seq']:03d} | {_format_ts_iso(tr['entry_time'])} -> {_format_ts_iso(tr['exit_time'])} | "
                f"{tr['symbol']} {tr['direction']} ({tr['engine']} Skor:{tr['confluence_score']:.0f} ML:%{tr['ml_prob_pct']:.0f}) | "
                f"Giris:{tr['entry_price']} -> Cikis:{tr['exit_price']} | "
                f"MFE:+{tr['mfe_r']:.2f}R MAE:-{tr['mae_r']:.2f}R | "
                f"Kom:${tr['fee_usd']:.2f} | Net:{tr['pnl_usd']:+.2f}$ ({tr['pnl_r']:+.2f}R) | {tr['close_reason_tr']}"
            )
        body_bytes = "\n".join(lines).encode("utf-8")
        return Response(
            content=body_bytes,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="quantum_kor_test_{job_id}.txt"'},
        )

    buf = io.StringIO()
    buf.write("\ufeff")  # UTF-8 BOM for clean Excel opening
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Sira",
            "Giris_UTC",
            "Cikis_UTC",
            "Parite",
            "Yon",
            "Motor",
            "Konfluens_Skor",
            "AI_Olasilik_Pct",
            "Rejim",
            "Seans",
            "Giris_Fiyati",
            "Cikis_Fiyati",
            "SL",
            "TP1",
            "TP2",
            "MFE_R",
            "MAE_R",
            "Komisyon_USD",
            "Net_KZ_USD",
            "Net_R",
            "Kasa_Sonrasi_USD",
            "Kapanis_Nedeni",
        ]
    )
    for tr in trades:
        writer.writerow(
            [
                tr["seq"],
                _format_ts_iso(tr["entry_time"]),
                _format_ts_iso(tr["exit_time"]),
                tr["symbol"],
                tr["direction"],
                tr["engine"],
                tr["confluence_score"],
                tr["ml_prob_pct"],
                tr["regime"],
                tr["session"],
                tr["entry_price"],
                tr["exit_price"],
                tr["stop_loss"],
                tr["tp1"],
                tr["tp2"],
                tr["mfe_r"],
                tr["mae_r"],
                tr["fee_usd"],
                tr["pnl_usd"],
                tr["pnl_r"],
                tr["equity_after_usd"],
                tr["close_reason_tr"],
            ]
        )
    csv_bytes = buf.getvalue().encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="quantum_kor_test_{job_id}.csv"'},
    )
