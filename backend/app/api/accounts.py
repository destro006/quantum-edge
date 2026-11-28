"""CRUD, Connection Test & Autonomy Toggle API for Unified Broker Accounts."""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.execution.account_autonomy import (
    EXCHANGE_OPTIONS,
    INTENSITY_PRESETS,
    LIVE_EXCHANGE_OPTIONS,
    account_autonomy_service,
)
from app.execution.ccxt_adapter import live_order_guard_status
from app.market.instruments import INSTRUMENTS

router = APIRouter(prefix="/api/accounts", tags=["accounts"])


class CredentialsInput(BaseModel):
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    mt5_login: Optional[str] = None
    mt5_password: Optional[str] = None
    mt5_server: Optional[str] = None
    sandbox: Optional[bool] = None
    wallet_balance_usd: Optional[float] = Field(default=None, ge=1.0)


class AccountUpsertPayload(BaseModel):
    scope: Literal["PRO", "PERSONAL", "TEST"] = "PRO"
    label: str = Field(..., min_length=1, max_length=64)
    exchange: str = "BINANCE_FUTURES"
    credentials: CredentialsInput = Field(default_factory=CredentialsInput)
    is_autonomous_enabled: bool = False
    intensity_preset: Literal["SNIPER", "BALANCED", "ACTIVE"] = "BALANCED"
    allowed_styles: list[Literal["SCALP", "INTRADAY", "SWING"]] = Field(
        default_factory=lambda: ["SCALP", "INTRADAY"]
    )
    market_scope: Literal["ALL", "CRYPTO", "METALS", "FOREX", "INDICES", "CUSTOM"] = "ALL"
    custom_symbols: list[str] = Field(default_factory=list)
    focus_pairs_only: bool = True
    budget_mode: Literal["FIXED_USD", "BALANCE_PCT"] = "FIXED_USD"
    budget_value: float = Field(default=100.0, ge=1.0)
    risk_mode: Literal["RISK_PCT", "FIXED_MARGIN_USD"] = "RISK_PCT"
    risk_value: float = Field(default=1.0, ge=0.1)
    max_leverage: Optional[float] = Field(default=None, ge=1.0, le=20.0)
    position_limit_mode: Literal["GLOBAL", "PER_PAIR"] = "GLOBAL"
    position_limit_count: Optional[int] = Field(default=5, ge=1, le=500)
    global_safety_cap: Optional[int] = Field(default=None, ge=1, le=500)
    daily_loss_limit_pct: Optional[float] = Field(default=5.0, ge=0.5, le=50.0)
    block_same_direction_duplicate: bool = True
    block_quarantined_pairs: bool = True
    news_shield_enabled: bool = True
    wallet_balance_usd: Optional[float] = Field(default=None, ge=1.0)


class ToggleAutonomyPayload(BaseModel):
    enabled: bool


class TestPreviewPayload(BaseModel):
    exchange: str = "PAPER"
    credentials: CredentialsInput = Field(default_factory=CredentialsInput)


@router.get("")
async def list_accounts(scope: str = Query("PRO")) -> dict[str, Any]:
    sc_u = scope.upper()
    accounts = await account_autonomy_service.list_accounts(scope=sc_u, ensure_default=(sc_u == "TEST"))
    symbols = [
        {
            "symbol": s.symbol,
            "display_name": s.display_name,
            "asset_class": s.asset_class,
        }
        for s in INSTRUMENTS.values()
    ]
    exchanges = ["PAPER"] if sc_u == "TEST" else list(LIVE_EXCHANGE_OPTIONS)
    return {
        "scope": sc_u,
        "accounts": accounts,
        "presets": INTENSITY_PRESETS,
        "exchanges": exchanges,
        "symbols": symbols,
        "live_order_guard": live_order_guard_status(),
    }


@router.post("")
async def create_account(body: AccountUpsertPayload) -> dict[str, Any]:
    try:
        acct = await account_autonomy_service.create_account(body.model_dump(exclude_none=True))
        return {"account": acct}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.put("/{account_id}")
async def update_account(account_id: str, body: AccountUpsertPayload) -> dict[str, Any]:
    try:
        acct = await account_autonomy_service.update_account(account_id, body.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not acct:
        raise HTTPException(status_code=404, detail="Hesap bulunamadı.")
    return {"account": acct}


@router.delete("/{account_id}")
async def delete_account(account_id: str) -> dict[str, Any]:
    deleted = await account_autonomy_service.delete_account(account_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Hesap bulunamadı.")
    return {"deleted": True, "account_id": account_id}


@router.post("/test-preview")
async def test_credentials_preview(body: TestPreviewPayload) -> dict[str, Any]:
    return await account_autonomy_service.test_credentials_preview(
        exchange=body.exchange,
        creds=body.credentials.model_dump(exclude_none=True),
    )


@router.post("/{account_id}/test")
async def test_saved_account(account_id: str) -> dict[str, Any]:
    res = await account_autonomy_service.test_account_connection(account_id)
    if not res:
        raise HTTPException(status_code=404, detail="Hesap bulunamadı.")
    return {"account": res, "test_result": res.get("test_result", {})}


@router.patch("/{account_id}/toggle-autonomy")
async def toggle_account_autonomy(account_id: str, body: ToggleAutonomyPayload) -> dict[str, Any]:
    acct = await account_autonomy_service.toggle_autonomy(account_id, body.enabled)
    if not acct:
        raise HTTPException(status_code=404, detail="Hesap bulunamadı.")
    return {"account": acct}
