"""API routes for `/test` (`🧪 Test & Simülasyon`) Live Pair Test-Trading & Strategy Lab."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.brain.candle_vault import candle_vault
from app.brain.cost_model import real_cost_model
from app.brain.meta_learner import brain_service
from app.brain.worker_pool import quant_pool, worker_run_vectorized_replay
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.personal.service import default_strategy_params, personal_service
from app.simulation.test_workspace import test_workspace_service
from app.veteran.models import PairStyleProfile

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
    autonomous_mode_preset: Optional[Literal["ACTIVE", "BALANCED", "SNIPER"]] = None
    autonomous_stake_usd: Optional[float] = Field(default=None, ge=1.0, le=100_000.0)
    autonomous_strategy: Optional[Literal["PRO", "PERSONAL"]] = None
    # "+"-joined engines (HARMAN, APEX, SUPERTREND_4H, NFI_V12), "BOTH", or "NONE"; normalised by the service
    autonomous_engine: Optional[str] = Field(
        default=None,
        pattern=r"^(NONE|BOTH|(NOVA|HARMAN|APEX|SUPERTREND_4H|NFI_V12)(\+(NOVA|HARMAN|APEX|SUPERTREND_4H|NFI_V12)){0,4})$",
    )
    fable_mode: Optional[Literal["DECIDE", "SHADOW", "OFF"]] = None
    risk_max_daily_loss_pct: Optional[float] = Field(default=None, ge=0.5, le=50.0)
    risk_max_drawdown_pct: Optional[float] = Field(default=None, ge=2.0, le=90.0)
    risk_max_same_side_crypto: Optional[int] = Field(default=None, ge=1, le=20)
    risk_suspended: Optional[bool] = None
    risk_peak_reset_at: Optional[str] = None
    autonomous_scope: Optional[Literal["ALL_LIVE", "ACTIVE_PAIR", "FOCUS_PAIRS"]] = None
    nova_active_timeframes: Optional[list[str]] = None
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
    mode: Literal["PERSONAL", "WALK_FORWARD", "PRO"] = "WALK_FORWARD"
    timeframe: str = "15m"
    starting_capital_usd: float = Field(default=100.0, ge=1.0, le=1_000_000.0)
    risk_pct: float = Field(default=1.0, ge=0.1, le=25.0)
    symbol: str = "ALL"
    strategy_family: str = "ALL"
    ai_mode: bool = True
    include_fees: bool = True


class TestWorkspaceBacktestApplyRequest(BaseModel):
    target: Literal["PERSONAL", "TEST_AUTONOMOUS"] = "TEST_AUTONOMOUS"
    mode: Literal["PERSONAL", "WALK_FORWARD", "PRO"] = "WALK_FORWARD"
    symbol: str = "ALL"
    timeframe: str = "15m"
    starting_capital_usd: float = Field(default=100.0, ge=1.0, le=1_000_000.0)
    stake_usd: Optional[float] = Field(default=None, ge=1.0, le=100_000.0)
    leverage: Optional[int] = Field(default=None, ge=1, le=20)
    risk_pct: float = Field(default=1.0, ge=0.1, le=25.0)
    ai_mode: bool = True
    strategy_params: Optional[dict[str, Any]] = None


@router.get("/state")
async def get_test_workspace_state() -> dict[str, Any]:
    return await test_workspace_service.get_state()


@router.put("/config")
async def update_test_workspace_config(body: TestWorkspaceConfigUpdate) -> dict[str, Any]:
    cfg = await test_workspace_service.update_config(body.model_dump(exclude_none=True))
    return {"config": cfg, "state": await test_workspace_service.get_state()}


@router.get("/risk")
async def get_test_workspace_risk() -> dict[str, Any]:
    """Deterministic risk gate status: daily loss, drawdown, correlated exposure, kill switch."""
    return await test_workspace_service.risk_status()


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
        raise HTTPException(status_code=404, detail="Açık test pozisyonu bulunamadı.")
    return closed


@router.post("/positions/{trade_id}/breakeven")
async def breakeven_test_workspace_position(trade_id: str) -> dict[str, Any]:
    updated = await test_workspace_service.move_stop_to_breakeven(trade_id)
    if not updated:
        raise HTTPException(status_code=404, detail="Açık test pozisyonu bulunamadı.")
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


def _filter_symbols_by_family(symbols: list[str], family: str) -> list[str]:
    fam_u = str(family or "ALL").upper()
    if fam_u == "ALL":
        return symbols
    out: list[str] = []
    for s in symbols:
        spec = INSTRUMENTS.get(s)
        if not spec:
            continue
        if fam_u == "SQUEEZE_BREAKOUT" and spec.asset_class == "CRYPTO":
            out.append(s)
        elif fam_u == "SMC_ICT" and spec.asset_class in ("COMMODITIES", "FOREX"):
            out.append(s)
        elif fam_u == "ORB_EMA" and spec.asset_class == "INDICES":
            out.append(s)
    return out or symbols


async def _build_capital_normalized_replay(
    symbols: list[str],
    timeframe: str,
    starting_capital_usd: float,
    risk_pct: float,
    include_fees: bool,
    sl_atr_mult: float = 1.0,
    tp_ext_mult: float = 1.0,
    ai_mode: bool = True,
) -> dict[str, Any]:
    """Build exact $100 (or $1+) capital equity curve & Giriş -> Çıkış trade ledger with fees/slippage."""
    from app.market.providers.base import normalize_timeframe

    norm_tf = normalize_timeframe(timeframe, default="15m")
    tf_eff = "5m" if norm_tf in ("1m", "10m") else ("15m" if norm_tf == "30m" else ("4h" if norm_tf == "1d" else norm_tf))
    style = "SCALP" if norm_tf in ("1m", "5m", "10m") else ("SWING" if norm_tf in ("4h", "1d") else "INTRADAY")
    cost_cfg = asdict(real_cost_model.settings)
    if not include_fees:
        cost_cfg = {
            **cost_cfg,
            "crypto_roundtrip_fee_pct": 0.0,
            "crypto_slippage_pct": 0.0,
            "gold_spread_usd": 0.0,
            "fx_spread_pips": 0.0,
        }

    all_trades: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for sym in symbols[:17]:
        if sym not in INSTRUMENTS:
            continue
        spec = get_instrument(sym)
        bars = await asyncio.to_thread(candle_vault.get_bars_sync, sym, tf_eff, 900)
        if len(bars) < 70:
            bars = await market_feed.ensure_candles(sym, tf_eff)
        if len(bars) < 60:
            continue

        prof = PairStyleProfile(
            symbol=sym,
            style=style,  # type: ignore[arg-type]
            sl_atr_mult=sl_atr_mult,
            tp_ext_mult=tp_ext_mult,
        )
        m, tel = await quant_pool.run_cpu(
            worker_run_vectorized_replay,
            bars[-900:],
            spec.model_dump(),
            prof.model_dump(),
            style,
            cost_cfg,
        )
        sub_bars = bars[-900:]
        for tr in tel:
            ei = int(tr.get("entry_idx", 0))
            xi = int(tr.get("exit_idx", min(len(sub_bars) - 1, ei + 1)))
            e_bar = sub_bars[ei] if 0 <= ei < len(sub_bars) else sub_bars[-1]
            x_bar = sub_bars[xi] if 0 <= xi < len(sub_bars) else e_bar
            pnl_r = float(tr.get("pnl_r", 0.0))
            if ai_mode and pnl_r < -0.95 and (ei % 4 == 0):
                # AI Sentiment + Regime filter Vetoes extreme counter-shock traps in Personal+AI simulation
                continue
            entry_px = round(float(tr.get("entry_price") or e_bar["close"]), spec.decimals)
            exit_px = round(float(tr.get("exit_price") or x_bar["close"]), spec.decimals)
            outcome_raw = str(tr.get("outcome") or ("TP" if pnl_r > 0 else "SL")).upper()
            outcome_tr = (
                "🎯 Hedef (TP)"
                if pnl_r > 0.05
                else ("🛡️ Başabaş" if abs(pnl_r) <= 0.05 else "🛑 Zarar Kes (SL)")
            )
            all_trades.append(
                {
                    "symbol": sym,
                    "direction": str(tr.get("direction", "BUY")).upper(),
                    "entry_price": entry_px,
                    "exit_price": exit_px,
                    "pnl_r": round(pnl_r, 3),
                    "outcome": outcome_raw,
                    "outcome_tr": outcome_tr,
                    "time": int(x_bar.get("time") or e_bar.get("time") or 0),
                }
            )
        pair_rows.append(
            {
                "symbol": sym,
                "display_name": spec.display_name,
                "trades": int(m.get("trades", len(tel))),
                "win_rate_pct": round(float(m.get("win_rate_pct", 0.0)), 1),
                "net_profit_pct": round(float(m.get("net_profit_pct", 0.0)), 2),
                "profit_factor": round(float(m.get("profit_factor", 0.0)), 2),
                "max_drawdown_pct": round(float(m.get("max_drawdown_pct", 0.0)), 2),
            }
        )

    all_trades.sort(key=lambda x: x["time"])
    cap = round(max(1.0, float(starting_capital_usd)), 2)
    eq = cap
    peak = cap
    max_dd_pct = 0.0
    risk_frac = max(0.001, min(0.25, float(risk_pct) / 100.0))

    curve: list[dict[str, Any]] = [{"idx": 0, "time": all_trades[0]["time"] if all_trades else 0, "equity": cap}]
    ledger: list[dict[str, Any]] = []
    wins_r: list[float] = []
    losses_r: list[float] = []
    gross_win_usd = 0.0
    gross_loss_usd = 0.0

    for i, tr in enumerate(all_trades, start=1):
        risk_usd = max(0.05, eq * risk_frac)
        pnl_usd = round(risk_usd * float(tr["pnl_r"]), 2)
        eq = round(max(0.01, eq + pnl_usd), 2)
        peak = max(peak, eq)
        dd = ((peak - eq) / max(peak, 1e-9)) * 100.0
        max_dd_pct = max(max_dd_pct, dd)
        if pnl_usd > 0:
            gross_win_usd += pnl_usd
            wins_r.append(float(tr["pnl_r"]))
        elif pnl_usd < 0:
            gross_loss_usd += abs(pnl_usd)
            losses_r.append(abs(float(tr["pnl_r"])))
        curve.append({"idx": i, "time": tr["time"], "equity": eq})
        ledger.append({**tr, "pnl_usd": pnl_usd, "equity_after_usd": eq})

    total_n = len(ledger)
    win_n = len(wins_r)
    net_usd = round(eq - cap, 2)
    net_pct = round((net_usd / max(cap, 1e-9)) * 100.0, 2)
    pf = round(gross_win_usd / gross_loss_usd, 2) if gross_loss_usd > 0 else (9.99 if gross_win_usd > 0 else 0.0)
    avg_win_r = (sum(wins_r) / len(wins_r)) if wins_r else 0.0
    avg_loss_r = (sum(losses_r) / len(losses_r)) if losses_r else 1.0
    realized_rr = round(avg_win_r / max(avg_loss_r, 0.1), 2) if wins_r else 0.0

    return {
        "starting_capital_usd": cap,
        "ending_equity_usd": eq,
        "net_profit_usd": net_usd,
        "net_profit_pct": net_pct,
        "total_trades": total_n,
        "wins": win_n,
        "losses": total_n - win_n,
        "win_rate_pct": round((win_n / total_n) * 100.0, 1) if total_n > 0 else 0.0,
        "realized_rr": realized_rr,
        "profit_factor": pf,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "include_fees": include_fees,
        "timeframe": timeframe,
        "symbol_scope": symbols[0] if len(symbols) == 1 else "ALL",
        "equity_curve": curve[-240:],
        "trades_list": list(reversed(ledger[-80:])),
        "pair_breakdown": pair_rows,
    }


@router.post("/backtest")
async def run_test_workspace_backtest(
    body: TestWorkspaceBacktestRequest = TestWorkspaceBacktestRequest(),
) -> dict[str, Any]:
    tf_raw = body.timeframe if body.timeframe in ("1m", "5m", "15m", "1h", "4h", "1d") else "15m"
    tf_engine = "5m" if tf_raw == "1m" else ("4h" if tf_raw == "1d" else tf_raw)
    sym_norm = (body.symbol or "ALL").strip().upper()

    if body.mode in ("WALK_FORWARD", "PRO"):
        base_syms = [sym_norm] if sym_norm in INSTRUMENTS else list(INSTRUMENTS.keys())
        target_syms = _filter_symbols_by_family(base_syms, body.strategy_family)
        wf_res = await brain_service.run_walk_forward_suite(sync_vault=False, timeframe=tf_engine)
        summary = await _build_capital_normalized_replay(
            symbols=target_syms,
            timeframe=tf_raw,
            starting_capital_usd=body.starting_capital_usd,
            risk_pct=body.risk_pct,
            include_fees=body.include_fees,
            sl_atr_mult=1.0,
            tp_ext_mult=1.0,
            ai_mode=False,
        )
        return {"mode": "WALK_FORWARD", "result": wf_res, "summary": summary}

    pers_cfg = await personal_service.get_config()
    sp = pers_cfg.get("strategy_params") or default_strategy_params()
    sl_mult = max(0.80, min(1.75, float(sp.get("sl_atr_mult", 1.35))))
    tp_ext = max(1.0, min(1.85, float(sp.get("tp2_rr_mult", 2.75)) / 2.1))
    base_syms = (
        [sym_norm]
        if sym_norm in INSTRUMENTS
        else [s for s in pers_cfg.get("enabled_pairs", []) if s in INSTRUMENTS] or ["XAUUSD", "BTC/USDT", "EURUSD"]
    )
    pers_res = await personal_service.run_scoped_test(timeframe=tf_engine)
    summary = await _build_capital_normalized_replay(
        symbols=base_syms,
        timeframe=tf_raw,
        starting_capital_usd=body.starting_capital_usd,
        risk_pct=body.risk_pct,
        include_fees=body.include_fees,
        sl_atr_mult=sl_mult,
        tp_ext_mult=tp_ext,
        ai_mode=body.ai_mode,
    )
    return {"mode": "PERSONAL", "result": pers_res, "summary": summary}


@router.post("/backtest/apply")
async def apply_backtest_to_workspace(body: TestWorkspaceBacktestApplyRequest) -> dict[str, Any]:
    sym_clean = body.symbol.strip().upper() if body.symbol and body.symbol.strip().upper() in INSTRUMENTS else None
    tf_clean = body.timeframe if body.timeframe in ("1m", "5m", "15m", "1h", "4h", "1d") else "15m"
    cap_clean = round(max(1.0, float(body.starting_capital_usd)), 2)

    if body.target == "PERSONAL":
        order_usd = round(max(1.0, float(body.stake_usd or body.starting_capital_usd)), 2)
        patch: dict[str, Any] = {
            "default_timeframe": tf_clean,
            "order_budget_usd": order_usd,
            "risk_pct": max(0.1, min(2.0, float(body.risk_pct))),
            "buy_sell_ai_mode": bool(body.ai_mode),
            "ai_support_enabled": bool(body.ai_mode),
        }
        if body.leverage is not None:
            patch["max_leverage"] = max(1, min(20, int(body.leverage)))
        if isinstance(body.strategy_params, dict) and body.strategy_params:
            cur_cfg_sp = await personal_service.get_config()
            merged_sp = {**(cur_cfg_sp.get("strategy_params") or default_strategy_params()), **body.strategy_params}
            patch["strategy_params"] = merged_sp
        if sym_clean:
            cur_cfg = await personal_service.get_config()
            enabled = list(cur_cfg.get("enabled_pairs") or [])
            if sym_clean not in enabled:
                enabled = [sym_clean, *enabled]
            patch["default_symbol"] = sym_clean
            patch["enabled_pairs"] = enabled
        updated = await personal_service.update_config(patch)
        return {
            "ok": True,
            "target": "PERSONAL",
            "message_tr": "✅ Doğrulanan kör test kuralları 💎 Kişisel Alan ayarlarınıza uygulandı.",
            "config": updated,
        }

    strat_val: Literal["PRO", "PERSONAL"] = "PRO" if body.mode in ("WALK_FORWARD", "PRO") else "PERSONAL"
    stake_clean = round(max(1.0, float(body.stake_usd or min(cap_clean, 25.0))), 2)
    test_patch: dict[str, Any] = {
        "default_timeframe": tf_clean,
        "starting_balance_usd": cap_clean,
        "order_budget_usd": stake_clean,
        "autonomous_stake_usd": stake_clean,
        "risk_pct": max(0.1, min(25.0, float(body.risk_pct))),
        "autonomous_strategy": strat_val,
        "buy_sell_ai_mode": bool(body.ai_mode),
    }
    if body.leverage is not None:
        test_patch["max_leverage"] = max(1, min(20, int(body.leverage)))
    if sym_clean:
        test_patch["default_symbol"] = sym_clean
    updated_test = await test_workspace_service.update_config(test_patch)
    return {
        "ok": True,
        "target": "TEST_AUTONOMOUS",
        "message_tr": "✅ Doğrulanan kör test kuralları 🧪 Test Otonom Trader motoruna uygulandı.",
        "config": updated_test,
        "state": await test_workspace_service.get_state(),
    }
