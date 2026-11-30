"""REST API routes for Master `🤖 AI Otopilot` & Right-Side `🤖 AI İşlem` Control Dock."""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.autopilot.service import AutopilotScope, autopilot_controller

router = APIRouter(prefix="/api/autopilot", tags=["ai-autopilot"])


class AutopilotConfigUpdateRequest(BaseModel):
    scope: AutopilotScope = "TEST"
    enabled: Optional[bool] = None
    pause_new_entries: Optional[bool] = None
    intelligence_preset: Optional[Literal["CONSERVATIVE", "BALANCED", "ACTIVE", "CUSTOM"]] = None
    min_confluence_score: Optional[float] = None
    min_ml_win_prob: Optional[float] = None
    min_net_rr: Optional[float] = None
    use_brain_calibration_rules: Optional[bool] = None
    use_x_news_shield: Optional[bool] = None
    sizing_unit: Optional[Literal["USD", "LOT", "RISK_PCT"]] = None
    stake_usd: Optional[float] = None
    max_stake_usd: Optional[float] = None
    fixed_lot: Optional[float] = None
    risk_pct: Optional[float] = None
    ai_dynamic_sizing: Optional[bool] = None
    leverage: Optional[int] = None
    ai_auto_leverage: Optional[bool] = None
    max_concurrent_positions: Optional[int] = None
    max_per_symbol: Optional[int] = None
    universe_mode: Optional[
        Literal["BRAIN_FOCUS", "ALL_OPEN", "CRYPTO_ONLY", "FX_METALS_ONLY", "CUSTOM_LIST"]
    ] = None
    allowed_symbols: Optional[list[str]] = None
    allowed_styles: Optional[list[Literal["SCALP", "INTRADAY", "SWING"]]] = None
    direction_mode: Optional[Literal["BOTH", "BUY_ONLY", "SELL_ONLY"]] = None
    half_risk_at_055r: Optional[bool] = None
    breakeven_and_tp1_at_085r: Optional[bool] = None
    tp1_close_pct: Optional[int] = None
    chandelier_atr_trail: Optional[bool] = None
    atr_mult: Optional[float] = None
    exit_on_opposing_shockwave: Optional[bool] = None
    daily_max_loss_usd: Optional[float] = None
    daily_profit_target_usd: Optional[float] = None
    clear_daily_profit_target: bool = False
    cooldown_after_consecutive_losses: Optional[int] = None


class AutopilotToggleRequest(BaseModel):
    scope: AutopilotScope = "TEST"
    enabled: bool
    pause_new_entries: Optional[bool] = None


class AutopilotPanicCloseRequest(BaseModel):
    scope: AutopilotScope = "TEST"
    disable_autopilot: bool = True


@router.get("/config")
@router.get("/state")
async def get_autopilot_config(scope: AutopilotScope = Query(default="TEST")) -> dict[str, Any]:
    return await autopilot_controller.get_state(scope)


@router.put("/config")
async def update_autopilot_config(body: AutopilotConfigUpdateRequest) -> dict[str, Any]:
    patch = body.model_dump(exclude_none=True)
    sc: AutopilotScope = patch.pop("scope", "TEST")
    clear_target = bool(patch.pop("clear_daily_profit_target", False))
    if clear_target:
        patch["daily_profit_target_usd"] = None
    return await autopilot_controller.update_config(sc, patch)


@router.post("/toggle")
async def toggle_autopilot(body: AutopilotToggleRequest) -> dict[str, Any]:
    return await autopilot_controller.toggle(
        scope=body.scope,
        enabled=body.enabled,
        pause_new_entries=body.pause_new_entries,
    )


@router.post("/panic-close")
async def panic_close_autopilot(body: AutopilotPanicCloseRequest) -> dict[str, Any]:
    return await autopilot_controller.panic_close(
        scope=body.scope,
        disable_autopilot=body.disable_autopilot,
    )
