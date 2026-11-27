"""Dynamic Safe-Leverage Engine (`LeverageRiskEngine`) & Margin / Liquidation / ROE Telemetry."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel

from app.models import InstrumentSpec

# Live policy cache synced from GuardrailsConfig so synchronous signal/replay callers respect user caps.
_POLICY_MAX_LEVERAGE: int = 5
_POLICY_MT5_ACCOUNT_LEVERAGE: int = 500


def get_leverage_policy() -> tuple[int, int]:
    """Return `(max_leverage, mt5_account_leverage)` currently active."""
    return _POLICY_MAX_LEVERAGE, _POLICY_MT5_ACCOUNT_LEVERAGE


def set_leverage_policy(max_leverage: int, mt5_account_leverage: int = 500) -> None:
    """Update the module-level policy cache cleanly."""
    global _POLICY_MAX_LEVERAGE, _POLICY_MT5_ACCOUNT_LEVERAGE
    _POLICY_MAX_LEVERAGE = max(1, min(50, int(max_leverage)))
    if int(mt5_account_leverage) in (100, 200, 500):
        _POLICY_MT5_ACCOUNT_LEVERAGE = int(mt5_account_leverage)


class LeveragePlan(BaseModel):
    leverage: int
    effective_leverage: float
    broker_leverage_ratio: str
    liquidation_price: float
    safety_buffer_ratio: float
    liquidation_safe: bool
    projected_roe_pct: float
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]


class PositionLeverageTelemetry(BaseModel):
    leverage: float
    effective_leverage: float
    broker_leverage_ratio: str
    notional_size: float
    margin_used: float
    liquidation_price: float
    roe_pct: float
    safety_buffer_ratio: float
    liquidation_safe: bool


def compute_roe_pct(pnl: float, margin_used: float) -> float:
    """Compute Return on Margin / Equity (%) cleanly."""
    return round((float(pnl) / max(float(margin_used), 0.05)) * 100.0, 2)


def compute_notional_usd(spec: InstrumentSpec, qty: float, entry_price: float) -> float:
    """Estimate USD notional position size across Crypto Futures, Forex, Gold, and Indices."""
    from app.market.lots import lot_to_notional_usd

    return lot_to_notional_usd(spec.symbol, max(float(qty), 0.0), max(float(entry_price), 1e-9))


def _risk_tier(leverage: float) -> Literal["LOW", "MEDIUM", "HIGH"]:
    if leverage <= 5:
        return "LOW"
    if leverage <= 15:
        return "MEDIUM"
    return "HIGH"


def compute_safe_leverage(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    stop_loss: float,
    tp2: float,
    max_leverage: int | None = None,
    requested_leverage: int | None = None,
    broker_account_leverage: int | None = None,
    enforce_safe_buffer: bool = True,
) -> LeveragePlan:
    """
    Calculate risk-safe leverage ensuring Liquidation Price remains safely beyond SL
    by at least a 1.5x buffer (`abs(entry - liq) >= 1.5 * sl_dist`) when `enforce_safe_buffer=True`,
    and never exceeding `max_leverage`.
    """
    policy_max, policy_mt5 = get_leverage_policy()
    cap = max(1, min(50, int(max_leverage if max_leverage is not None else policy_max)))
    broker_lev = int(broker_account_leverage if broker_account_leverage is not None else policy_mt5)

    entry = max(float(entry_price), spec.pip_size)
    if direction not in ("BUY", "SELL"):
        broker_ratio = "" if spec.asset_class == "CRYPTO" else f"1:{broker_lev}"
        return LeveragePlan(
            leverage=1,
            effective_leverage=1.0,
            broker_leverage_ratio=broker_ratio,
            liquidation_price=0.0,
            safety_buffer_ratio=0.0,
            liquidation_safe=False,
            projected_roe_pct=0.0,
            risk_tier="LOW",
        )

    sl_dist = max(abs(entry - float(stop_loss)), spec.pip_size)
    sl_pct = sl_dist / max(entry, 1e-9)

    mmr = 0.005 if spec.asset_class == "CRYPTO" else 0.004
    safety_buffer = 1.5
    max_safe = max(1, int(math.floor(1.0 / max(safety_buffer * sl_pct + mmr, 1e-6))))

    if requested_leverage is None:
        lev = max(1, min(cap, max_safe))
    else:
        lev = max(1, min(cap, int(requested_leverage)))
        if enforce_safe_buffer:
            lev = min(lev, max_safe)

    def _calc_liq(cur_lev: int) -> float:
        # Strict directional liquidation formulas:
        # LONG:  entry * (1 - 1/lev + mmr) -> strictly < SL < entry
        # SHORT: entry * (1 + 1/lev - mmr) -> strictly entry < SL < liq
        if direction == "SELL":
            raw = entry * (1.0 + (1.0 / max(cur_lev, 1)) - mmr)
            return round(max(raw, float(stop_loss) + spec.pip_size), spec.decimals) if not enforce_safe_buffer else round(raw, spec.decimals)
        raw = entry * (1.0 - (1.0 / max(cur_lev, 1)) + mmr)
        return round(max(spec.pip_size, raw), spec.decimals)

    liq_px = _calc_liq(lev)
    actual_buffer = round(abs(entry - liq_px) / max(sl_dist, 1e-9), 2)
    sl_wrong_side = (direction == "BUY" and liq_px >= float(stop_loss)) or (
        direction == "SELL" and liq_px <= float(stop_loss)
    )
    if enforce_safe_buffer and lev > 1 and (actual_buffer < safety_buffer or sl_wrong_side):
        while lev > 1 and (actual_buffer < safety_buffer or sl_wrong_side):
            lev -= 1
            liq_px = _calc_liq(lev)
            actual_buffer = round(abs(entry - liq_px) / max(sl_dist, 1e-9), 2)
            sl_wrong_side = (direction == "BUY" and liq_px >= float(stop_loss)) or (
                direction == "SELL" and liq_px <= float(stop_loss)
            )

    projected_roe = round(max(0.1, (abs(float(tp2) - entry) / max(entry, 1e-9)) * lev * 100.0), 1)
    broker_ratio = "" if spec.asset_class == "CRYPTO" else f"1:{broker_lev}"

    return LeveragePlan(
        leverage=lev,
        effective_leverage=float(lev),
        broker_leverage_ratio=broker_ratio,
        liquidation_price=liq_px,
        safety_buffer_ratio=actual_buffer,
        liquidation_safe=(not sl_wrong_side) and actual_buffer >= safety_buffer,
        projected_roe_pct=projected_roe,
        risk_tier=_risk_tier(lev),
    )


def compute_position_telemetry(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    stop_loss: float,
    tp2: float,
    qty: float,
    pnl: float = 0.0,
    max_leverage: int | None = None,
    requested_leverage: int | None = None,
    broker_account_leverage: int | None = None,
    enforce_safe_buffer: bool = False,
    use_mt5_margin_leverage: bool = False,
    account_equity_usd: float | None = None,
) -> PositionLeverageTelemetry:
    """Compute full notional size, margin used, liquidation price, effective leverage & ROE %."""
    req_safe_lev = requested_leverage if (requested_leverage is None or requested_leverage <= 50) else None
    eff_mt5_acct = (
        int(requested_leverage)
        if (requested_leverage is not None and requested_leverage >= 50 and spec.asset_class != "CRYPTO")
        else broker_account_leverage
    )
    plan = compute_safe_leverage(
        spec=spec,
        direction=direction,
        entry_price=entry_price,
        stop_loss=stop_loss,
        tp2=tp2,
        max_leverage=max_leverage,
        requested_leverage=req_safe_lev,
        broker_account_leverage=eff_mt5_acct,
        enforce_safe_buffer=enforce_safe_buffer,
    )
    notional = round(compute_notional_usd(spec, qty, entry_price), 2)

    if use_mt5_margin_leverage and spec.asset_class != "CRYPTO":
        from app.market.lots import (
            DEFAULT_MT5_MARGIN_LEVERAGE,
            compute_margin_liquidation_price,
            margin_required_usd,
        )

        mt5_lev = int(eff_mt5_acct if eff_mt5_acct in (100, 200, 500) else DEFAULT_MT5_MARGIN_LEVERAGE)
        margin_used = margin_required_usd(
            spec.symbol,
            qty,
            entry_price,
            mt5_account_leverage=mt5_lev,
        )
        effective_lev = round(notional / max(margin_used, 0.05), 1) if margin_used > 0 else float(mt5_lev)
        liq_px = compute_margin_liquidation_price(
            spec.symbol,
            direction,
            entry_price,
            qty,
            margin_used,
            account_equity_usd=account_equity_usd,
        )
        sl_dist = max(abs(float(entry_price) - float(stop_loss)), spec.pip_size)
        buf_ratio = round(abs(float(entry_price) - liq_px) / max(sl_dist, 1e-9), 2)
        sl_wrong = (direction == "BUY" and liq_px >= float(stop_loss)) or (
            direction == "SELL" and liq_px <= float(stop_loss)
        )
        roe_pct = compute_roe_pct(pnl, margin_used)
        return PositionLeverageTelemetry(
            leverage=float(plan.leverage),
            effective_leverage=effective_lev,
            broker_leverage_ratio=f"1:{mt5_lev}",
            notional_size=notional,
            margin_used=margin_used,
            liquidation_price=liq_px,
            roe_pct=roe_pct,
            safety_buffer_ratio=buf_ratio,
            liquidation_safe=(not sl_wrong) and buf_ratio >= 1.2,
        )

    min_margin_floor = 0.05 if use_mt5_margin_leverage else 1.0
    margin_used = round(max(min_margin_floor, notional / max(plan.leverage, 1)), 2)
    effective_lev = round(notional / margin_used, 1) if margin_used > 0 else float(plan.leverage)
    roe_pct = compute_roe_pct(pnl, margin_used)

    return PositionLeverageTelemetry(
        leverage=float(plan.leverage),
        effective_leverage=effective_lev,
        broker_leverage_ratio=plan.broker_leverage_ratio,
        notional_size=notional,
        margin_used=margin_used,
        liquidation_price=plan.liquidation_price,
        roe_pct=roe_pct,
        safety_buffer_ratio=plan.safety_buffer_ratio,
        liquidation_safe=plan.liquidation_safe,
    )
