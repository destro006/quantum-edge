"""Isolated Personal Client Workspace API routes (`/api/personal/*`)."""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.personal.click_trade_ai import compute_clicked_chart_ai_levels
from app.personal.combo_synthesizer import run_personal_combo_synthesizer_scan
from app.personal.service import RealBrokerRequiredError, personal_service

router = APIRouter(prefix="/api/personal", tags=["personal"])


class PersonalConfigUpdate(BaseModel):
    enabled_pairs: Optional[list[str]] = None
    default_symbol: Optional[str] = None
    default_timeframe: Optional[str] = None
    autonomous_mode: Optional[bool] = None
    execution_mode: Optional[str] = None
    risk_pct: Optional[float] = Field(default=None, ge=0.1, le=25.0)
    max_leverage: Optional[int] = Field(default=None, ge=1, le=20)
    order_budget_usd: Optional[float] = Field(default=None, ge=1.0, le=1000000.0)
    paper_starting_balance_usd: Optional[float] = Field(default=None, ge=1.0, le=1000000.0)
    ai_support_enabled: Optional[bool] = None
    ai_filter_in_autonomous: Optional[bool] = None
    show_tp_sl_lines: Optional[bool] = None
    show_past_markers: Optional[bool] = None
    show_buy_sell_signals: Optional[bool] = None
    buy_sell_ai_mode: Optional[bool] = None
    buy_sell_settings: Optional[dict[str, Any]] = None
    show_supertrend: Optional[bool] = None
    show_rsi_bands: Optional[bool] = None
    show_stoch_rsi: Optional[bool] = None
    indicators_config: Optional[list[dict[str, Any]]] = None
    strategy_params: Optional[dict[str, Any]] = None


class PersonalPaperResetRequest(BaseModel):
    new_balance_usd: Optional[float] = Field(default=None, ge=1.0, le=1000000.0)


class PersonalOrderRequest(BaseModel):
    symbol: str
    direction: str
    timeframe: str = "5m"
    stop_loss: Optional[float] = None
    tp1: Optional[float] = None
    tp2: Optional[float] = None
    entry_price: Optional[float] = None
    budget_usd: Optional[float] = Field(default=None, ge=1.0, le=1000000.0)
    risk_pct: Optional[float] = None
    leverage: Optional[int] = None
    lot_size: Optional[float] = None
    mt5_margin_leverage: Optional[int] = None


class PersonalTestRequest(BaseModel):
    timeframe: str = "15m"


@router.get("/state")
async def get_personal_state() -> dict[str, Any]:
    return await personal_service.get_state(live_only=True)


@router.put("/config")
async def update_personal_config(body: PersonalConfigUpdate) -> dict[str, Any]:
    return await personal_service.update_config(body.model_dump(exclude_none=True))


@router.get("/signals")
async def get_personal_signals(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("5m"),
    include_ai: Optional[bool] = Query(None),
) -> dict[str, Any]:
    try:
        return await personal_service.get_chart_signals(
            symbol=symbol,
            timeframe=timeframe,
            include_ai=include_ai,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/order")
@router.post("/orders")
async def place_personal_order(body: PersonalOrderRequest) -> Any:
    try:
        return await personal_service.place_order(
            symbol=body.symbol,
            direction=body.direction,
            timeframe=body.timeframe,
            stop_loss=body.stop_loss,
            tp1=body.tp1,
            tp2=body.tp2,
            is_auto=False,
            entry_price_override=body.entry_price,
            budget_usd=body.budget_usd,
            risk_pct_override=body.risk_pct,
            leverage_override=body.leverage,
            lot_size=body.lot_size,
            mt5_margin_leverage=body.mt5_margin_leverage,
            require_real_broker=True,
        )
    except RealBrokerRequiredError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "status": "REAL_BROKER_REQUIRED",
                "code": "REAL_BROKER_REQUIRED",
                "detail": "REAL_BROKER_REQUIRED",
                "message_tr": exc.message_tr,
                "order_draft": exc.order_draft,
            },
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/positions/{trade_id}/close")
async def close_personal_position(trade_id: str) -> dict[str, Any]:
    closed = await personal_service.close_order(trade_id)
    if not closed:
        raise HTTPException(status_code=404, detail="Açık kişisel işlem bulunamadı.")
    return closed


@router.post("/positions/{trade_id}/breakeven")
async def breakeven_personal_position(trade_id: str) -> dict[str, Any]:
    updated = await personal_service.move_stop_to_breakeven(trade_id)
    if not updated:
        raise HTTPException(status_code=404, detail="Açık kişisel işlem bulunamadı.")
    return updated


@router.post("/run-test")
async def run_personal_scoped_test(body: PersonalTestRequest = PersonalTestRequest()) -> dict[str, Any]:
    return await personal_service.run_scoped_test(timeframe=body.timeframe)


@router.post("/paper-reset")
async def reset_personal_paper(body: PersonalPaperResetRequest = PersonalPaperResetRequest()) -> dict[str, Any]:
    return await personal_service.reset_paper_account(new_balance_usd=body.new_balance_usd)


class PersonalSynthesizeScanRequest(BaseModel):
    timeframe: str = "15m"
    personal_config_override: Optional[dict[str, Any]] = None


class PersonalClickedAiLevelsRequest(BaseModel):
    symbol: str = "XAUUSD"
    timeframe: str = "5m"
    clicked_entry_price: float = Field(..., gt=0.0)
    preferred_direction: Optional[Literal["BUY", "SELL"]] = None
    stake_usd: float = Field(default=25.0, ge=1.0, le=1_000_000.0)
    leverage: int = Field(default=3, ge=1, le=20)


@router.post("/synthesize-scan")
async def synthesize_and_scan_personal_combos(
    body: PersonalSynthesizeScanRequest = PersonalSynthesizeScanRequest(),
) -> dict[str, Any]:
    return await run_personal_combo_synthesizer_scan(
        timeframe=body.timeframe,
        personal_config_override=body.personal_config_override,
    )


@router.post("/ai-levels")
async def get_clicked_chart_ai_levels(body: PersonalClickedAiLevelsRequest) -> dict[str, Any]:
    try:
        return await compute_clicked_chart_ai_levels(
            symbol=body.symbol,
            clicked_entry_price=body.clicked_entry_price,
            timeframe=body.timeframe,
            preferred_direction=body.preferred_direction,
            stake_usd=body.stake_usd,
            leverage=body.leverage,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
