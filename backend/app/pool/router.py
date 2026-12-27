"""FastAPI Router for the 80-Pair Multi-Exchange Pool & Automated Blind Trade Report (`/api/pool/*`)."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from app.pool.scanner import pool_engine

router = APIRouter(prefix="/api/pool", tags=["pool-80"])


class PinShowcaseRequest(BaseModel):
    symbol: str
    pinned: bool | None = None


class ScanPoolRequest(BaseModel):
    symbols: list[str] | None = None
    timeframe: str = "15m"
    wait: bool = False


@router.get("/overview")
@router.get("/scan")
async def get_pool_overview(
    sort_by: Literal["market_size_volume", "strategy_score"] = Query(default="market_size_volume"),
) -> dict[str, Any]:
    return await pool_engine.get_overview(sort_by=sort_by)


@router.get("/trades")
async def get_pool_blind_trades(
    symbol: str | None = Query(default=None),
    origin: str = Query(default="ALL"),
    status: str = Query(default="ALL"),
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, Any]:
    return await pool_engine.get_blind_trades(
        symbol=symbol,
        origin=origin,
        status_filter=status,
        limit=limit,
    )


@router.post("/scan-now")
async def trigger_pool_scan_now(
    body: ScanPoolRequest | None = None,
    wait: bool = Query(default=False),
) -> dict[str, Any]:
    req_wait = bool(wait or (body.wait if body else False))
    req_syms = body.symbols if body else None
    req_tf = body.timeframe if body else "15m"
    if req_wait:
        return await pool_engine.run_batched_pool_sweep(
            symbols=req_syms,
            timeframe=req_tf,
            allow_network=True,
            inter_batch_sleep_sec=0.25,
        )
    if not pool_engine.scan_in_progress:
        asyncio.create_task(
            pool_engine.run_batched_pool_sweep(
                symbols=req_syms,
                timeframe=req_tf,
                allow_network=True,
                inter_batch_sleep_sec=1.0,
            )
        )
    overview = await pool_engine.get_overview()
    overview["summary"]["scan_in_progress"] = True
    return overview


@router.post("/pin-showcase")
async def pin_pool_pair_to_showcase(body: PinShowcaseRequest) -> dict[str, Any]:
    try:
        return await pool_engine.toggle_pin_showcase(body.symbol, body.pinned)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/export-report")
async def export_pool_blind_report(
    format: Literal["txt", "csv"] = Query(default="txt"),
) -> Response:
    content, media_type, filename = await pool_engine.build_export_report(fmt=format)
    return Response(
        content=content.encode("utf-8"),
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )
