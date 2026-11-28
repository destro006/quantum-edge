"""API routes for `/test` (`🧪 Test & Simülasyon`) Live Pair Test-Trading & Strategy Lab."""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.brain.meta_learner import brain_service
from app.personal.service import personal_service
from app.simulation.test_workspace import test_workspace_service

router = APIRouter(prefix="/api/test-workspace", tags=["test-workspace"])


class TestWorkspaceConfigUpdate(BaseModel):
    starting_balance_usd: Optional[float] = Field(default=None, ge=1.0, le=1_000_000.0)
    order_budget_usd: Optional[float] = Field(default=None, ge=1.0, le=1_000_000.0)
    risk_pct: Optional[float] = Field(default=None, ge=0.1, le=25.0)
    max_leverage: Optional[int] = Field(default=None, ge=1, le=20)
    mt5_margin_leverage: Optional[int] = None
    default_symbol: Optional[str] = None
    default_timeframe: Optional[str] = None
    autonomous_enabled: Optional[bool] = None
    autonomous_strategy: Optional[Literal["PRO", "PERSONAL"]] = None
    autonomous_scope: Optional[Literal["ACTIVE_PAIR", "FOCUS_PAIRS"]] = None
    buy_sell_ai_mode: Optional[bool] = None
    max_open_test_positions: Optional[int] = Field(default=None, ge=1, le=50)


class TestWorkspaceOrderRequest(BaseModel):
    symbol: str
    direction: str
    timeframe: str = "5m"
    stop_loss: Optional[float] = None
    tp1: Optional[float] = None
    tp2: Optional[float] = None
    entry_price: Optional[float] = None
    lot_size: Optional[float] = None
    budget_usd: Optional[float] = Field(default=None, ge=1.0, le=1_000_000.0)
    risk_pct: Optional[float] = Field(default=None, ge=0.1, le=25.0)
    leverage: Optional[int] = Field(default=None, ge=1, le=500)
    mt5_margin_leverage: Optional[int] = None


class TestWorkspaceResetRequest(BaseModel):
    new_balance_usd: Optional[float] = Field(default=None, ge=1.0, le=1_000_000.0)


class TestWorkspaceBacktestRequest(BaseModel):
    mode: Literal["PERSONAL", "WALK_FORWARD"] = "PERSONAL"
    timeframe: str = "15m"


@router.get("/state")
async def get_test_workspace_state() -> dict[str, Any]:
    return await test_workspace_service.get_state()


@router.put("/config")
async def update_test_workspace_config(body: TestWorkspaceConfigUpdate) -> dict[str, Any]:
    cfg = await test_workspace_service.update_config(body.model_dump(exclude_none=True))
    return {"config": cfg, "state": await test_workspace_service.get_state()}


@router.get("/signals")
async def get_test_workspace_signals(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("5m"),
) -> dict[str, Any]:
    try:
        return await test_workspace_service.get_signals(symbol=symbol, timeframe=timeframe)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/order")
@router.post("/orders")
async def place_test_workspace_order(body: TestWorkspaceOrderRequest) -> dict[str, Any]:
    try:
        trade = await test_workspace_service.place_order(
            symbol=body.symbol,
            direction=body.direction,
            timeframe=body.timeframe,
            stop_loss=body.stop_loss,
            tp1=body.tp1,
            tp2=body.tp2,
            entry_price_override=body.entry_price,
            lot_size=body.lot_size,
            budget_usd=body.budget_usd,
            risk_pct_override=body.risk_pct,
            leverage_override=body.leverage,
            mt5_margin_leverage=body.mt5_margin_leverage,
            strategy_source="MANUAL",
        )
        return trade
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/positions/{trade_id}/close")
async def close_test_workspace_position(trade_id: str) -> dict[str, Any]:
    closed = await test_workspace_service.close_order(trade_id)
    if not closed:
        raise HTTPException(status_code=404, detail="Open test position not found")
    return closed


@router.post("/positions/{trade_id}/breakeven")
async def breakeven_test_workspace_position(trade_id: str) -> dict[str, Any]:
    updated = await test_workspace_service.move_stop_to_breakeven(trade_id)
    if not updated:
        raise HTTPException(status_code=404, detail="Open test position not found")
    return updated


@router.post("/positions/close-all")
async def close_all_test_workspace_positions() -> dict[str, Any]:
    closed_count = await test_workspace_service.close_all_orders()
    return {"closed_count": closed_count, "state": await test_workspace_service.get_state()}


@router.post("/reset")
async def reset_test_workspace_account(
    body: TestWorkspaceResetRequest = TestWorkspaceResetRequest(),
) -> dict[str, Any]:
    return await test_workspace_service.reset_account(new_balance_usd=body.new_balance_usd)


@router.post("/backtest")
async def run_test_workspace_backtest(
    body: TestWorkspaceBacktestRequest = TestWorkspaceBacktestRequest(),
) -> dict[str, Any]:
    tf = "5m" if body.timeframe == "1m" else body.timeframe
    if body.mode == "WALK_FORWARD":
        wf_res = await brain_service.run_walk_forward_suite(sync_vault=True, timeframe=tf)
        return {"mode": "WALK_FORWARD", "result": wf_res}
    pers_res = await personal_service.run_scoped_test(timeframe=tf)
    return {"mode": "PERSONAL", "result": pers_res}
