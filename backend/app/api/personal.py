"""Isolated Personal Client Workspace API routes (`/api/personal/*`)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.personal.service import personal_service

router = APIRouter(prefix="/api/personal", tags=["personal"])


class PersonalConfigUpdate(BaseModel):
    enabled_pairs: Optional[list[str]] = None
    default_symbol: Optional[str] = None
    default_timeframe: Optional[str] = None
    autonomous_mode: Optional[bool] = None
    execution_mode: Optional[str] = None
    risk_pct: Optional[float] = None
    max_leverage: Optional[int] = None
    show_tp_sl_lines: Optional[bool] = None
    show_past_markers: Optional[bool] = None
    show_supertrend: Optional[bool] = None
    show_rsi_bands: Optional[bool] = None
    show_stoch_rsi: Optional[bool] = None


class PersonalOrderRequest(BaseModel):
    symbol: str
    direction: str
    timeframe: str = "5m"
    stop_loss: Optional[float] = None
    tp1: Optional[float] = None
    tp2: Optional[float] = None


class PersonalTestRequest(BaseModel):
    timeframe: str = "15m"


@router.get("/state")
async def get_personal_state() -> dict[str, Any]:
    return await personal_service.get_state()


@router.put("/config")
async def update_personal_config(body: PersonalConfigUpdate) -> dict[str, Any]:
    return await personal_service.update_config(body.model_dump(exclude_none=True))


@router.get("/signals")
async def get_personal_signals(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("5m"),
) -> dict[str, Any]:
    try:
        return await personal_service.get_chart_signals(symbol=symbol, timeframe=timeframe)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/order")
async def place_personal_order(body: PersonalOrderRequest) -> dict[str, Any]:
    try:
        return await personal_service.place_order(
            symbol=body.symbol,
            direction=body.direction,
            timeframe=body.timeframe,
            stop_loss=body.stop_loss,
            tp1=body.tp1,
            tp2=body.tp2,
            is_auto=False,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/positions/{trade_id}/close")
async def close_personal_position(trade_id: str) -> dict[str, Any]:
    closed = await personal_service.close_order(trade_id)
    if not closed:
        raise HTTPException(status_code=404, detail="Open personal trade not found")
    return closed


@router.post("/run-test")
async def run_personal_scoped_test(body: PersonalTestRequest = PersonalTestRequest()) -> dict[str, Any]:
    return await personal_service.run_scoped_test(timeframe=body.timeframe)
