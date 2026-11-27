"""Guarded CCXT Crypto Exchange Adapter (Binance, Bybit, OKX).

Live order routing (`place_ccxt_order` / `close_ccxt_order`) is HARD-LOCKED behind
`settings.allow_live_broker_orders` (env `ALLOW_LIVE_BROKER_ORDERS`, default False). While the lock
is closed both functions return a structured refusal and never import ccxt or touch the network.
"""

from __future__ import annotations

from typing import Any

from app.config import settings

LIVE_ORDER_LOCK_BADGE_TR = "Simülasyon Koruması Aktif — Gerçek Emir Kilidi Kapalı"
LIVE_ORDER_ARMED_BADGE_TR = "Gerçek Emir Yönlendirme AKTİF — Canlı Broker Emirleri Açık"


def live_orders_enabled() -> bool:
    return bool(getattr(settings, "allow_live_broker_orders", False))


def live_order_guard_status() -> dict[str, Any]:
    """Single source of truth for the Sim-vs-Live execution safety badge (API + UI)."""
    enabled = live_orders_enabled()
    return {
        "live_orders_enabled": enabled,
        "simulation_guard_active": not enabled,
        "mode": "LIVE_ROUTING" if enabled else "SIMULATION",
        "badge_tr": LIVE_ORDER_ARMED_BADGE_TR if enabled else LIVE_ORDER_LOCK_BADGE_TR,
        "env_flag": "ALLOW_LIVE_BROKER_ORDERS",
    }


def blocked_live_order(broker: str, action: str) -> dict[str, Any]:
    return {
        "ok": False,
        "blocked": True,
        "broker": broker,
        "action": action,
        "reason": f"{LIVE_ORDER_LOCK_BADGE_TR} (ALLOW_LIVE_BROKER_ORDERS=false)",
        "badge_tr": LIVE_ORDER_LOCK_BADGE_TR,
    }


def _load_ccxt_async() -> Any:
    """Indirection so tests can inject a fully mocked ccxt module (never real network)."""
    import ccxt.async_support as ccxt  # type: ignore

    return ccxt


def _resolve_ccxt_credentials(
    encrypted_credentials: str | None,
    credentials: dict[str, Any] | None,
    exchange: str | None,
    sandbox: bool | None,
) -> tuple[str, str, str, bool]:
    creds: dict[str, Any] = dict(credentials or {})
    if encrypted_credentials:
        from app.execution.account_autonomy import decrypt_credentials  # lazy: avoid import cycle

        creds = {**decrypt_credentials(encrypted_credentials), **creds}
    raw_ex = str(exchange or creds.get("exchange") or settings.ccxt_exchange or "binance").lower()
    key = str(creds.get("api_key") or settings.ccxt_api_key or "")
    secret = str(creds.get("api_secret") or settings.ccxt_api_secret or "")
    if sandbox is not None:
        eff_sandbox = bool(sandbox)
    elif "sandbox" in creds:
        eff_sandbox = bool(creds.get("sandbox"))
    else:
        eff_sandbox = bool(settings.ccxt_sandbox)
    return raw_ex, key, secret, eff_sandbox


def _build_exchange(ccxt_mod: Any, raw_ex: str, key: str, secret: str, sandbox: bool) -> Any:
    is_futures = "futures" in raw_ex or raw_ex in ("binance_futures", "binanceusdm")
    eff_ex = "binance" if raw_ex in ("binance_futures", "binanceusdm") else raw_ex
    exchange_cls = getattr(ccxt_mod, eff_ex, None)
    if not exchange_cls:
        raise ValueError(f"Unsupported exchange: {raw_ex}")
    opts: dict[str, Any] = {"apiKey": key, "secret": secret, "enableRateLimit": True}
    if is_futures:
        opts["options"] = {"defaultType": "future"}
    ex = exchange_cls(opts)
    if sandbox:
        ex.set_sandbox_mode(True)
    return ex


async def place_ccxt_order(
    symbol: str,
    direction: str,
    quantity: float,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    leverage: float | None = None,
    encrypted_credentials: str | None = None,
    credentials: dict[str, Any] | None = None,
    exchange: str | None = None,
    sandbox: bool | None = None,
) -> dict[str, Any]:
    """Set leverage + market entry + reduce-only SL/TP orders. Hard-refuses while the live lock is closed."""
    if not live_orders_enabled():
        return blocked_live_order("CCXT", "PLACE")
    side = "buy" if str(direction).upper() == "BUY" else "sell"
    exit_side = "sell" if side == "buy" else "buy"
    qty = float(quantity)
    if qty <= 0:
        return {"ok": False, "blocked": False, "broker": "CCXT", "reason": "Geçersiz miktar (quantity <= 0)."}
    raw_ex, key, secret, eff_sandbox = _resolve_ccxt_credentials(encrypted_credentials, credentials, exchange, sandbox)
    if not key or not secret:
        return {"ok": False, "blocked": False, "broker": "CCXT", "reason": "API anahtarları tanımlı değil."}
    try:
        ccxt_mod = _load_ccxt_async()
    except ImportError:
        return {"ok": False, "blocked": False, "broker": "CCXT", "reason": "Optional package `ccxt` not installed."}

    try:
        ex = _build_exchange(ccxt_mod, raw_ex, key, secret, eff_sandbox)
    except Exception as exc:
        return {"ok": False, "blocked": False, "broker": "CCXT", "reason": str(exc)}
    out: dict[str, Any] = {"ok": False, "blocked": False, "broker": "CCXT", "exchange": raw_ex, "sandbox": eff_sandbox}
    try:
        if leverage is not None and hasattr(ex, "set_leverage"):
            try:
                await ex.set_leverage(int(max(1, round(float(leverage)))), symbol)
                out["leverage_set"] = int(max(1, round(float(leverage))))
            except Exception as lev_exc:  # leverage endpoint optional (spot / unsupported)
                out["leverage_warning"] = str(lev_exc)
        entry = await ex.create_order(symbol, "market", side, qty)
        out["order_id"] = str((entry or {}).get("id") or "")
        out["entry_order"] = entry
        if stop_loss is not None and float(stop_loss) > 0:
            sl_ord = await ex.create_order(
                symbol, "STOP_MARKET", exit_side, qty, None,
                {"stopPrice": float(stop_loss), "reduceOnly": True},
            )
            out["sl_order_id"] = str((sl_ord or {}).get("id") or "")
        if take_profit is not None and float(take_profit) > 0:
            tp_ord = await ex.create_order(
                symbol, "TAKE_PROFIT_MARKET", exit_side, qty, None,
                {"stopPrice": float(take_profit), "reduceOnly": True},
            )
            out["tp_order_id"] = str((tp_ord or {}).get("id") or "")
        out["ok"] = True
        return out
    except Exception as exc:
        out["reason"] = str(exc)
        return out
    finally:
        try:
            await ex.close()
        except Exception:
            pass


async def close_ccxt_order(
    symbol: str,
    direction: str,
    quantity: float,
    encrypted_credentials: str | None = None,
    credentials: dict[str, Any] | None = None,
    exchange: str | None = None,
    sandbox: bool | None = None,
    cancel_open_orders: bool = True,
) -> dict[str, Any]:
    """Reduce-only market close of `quantity` (partial or full). Hard-refuses while the live lock is closed."""
    if not live_orders_enabled():
        return blocked_live_order("CCXT", "CLOSE")
    exit_side = "sell" if str(direction).upper() == "BUY" else "buy"
    qty = float(quantity)
    if qty <= 0:
        return {"ok": False, "blocked": False, "broker": "CCXT", "reason": "Geçersiz miktar (quantity <= 0)."}
    raw_ex, key, secret, eff_sandbox = _resolve_ccxt_credentials(encrypted_credentials, credentials, exchange, sandbox)
    if not key or not secret:
        return {"ok": False, "blocked": False, "broker": "CCXT", "reason": "API anahtarları tanımlı değil."}
    try:
        ccxt_mod = _load_ccxt_async()
    except ImportError:
        return {"ok": False, "blocked": False, "broker": "CCXT", "reason": "Optional package `ccxt` not installed."}
    try:
        ex = _build_exchange(ccxt_mod, raw_ex, key, secret, eff_sandbox)
    except Exception as exc:
        return {"ok": False, "blocked": False, "broker": "CCXT", "reason": str(exc)}
    out: dict[str, Any] = {"ok": False, "blocked": False, "broker": "CCXT", "exchange": raw_ex}
    try:
        res = await ex.create_order(symbol, "market", exit_side, qty, None, {"reduceOnly": True})
        out["order_id"] = str((res or {}).get("id") or "")
        if cancel_open_orders and hasattr(ex, "cancel_all_orders"):
            try:
                await ex.cancel_all_orders(symbol)
            except Exception as c_exc:
                out["cancel_warning"] = str(c_exc)
        out["ok"] = True
        return out
    except Exception as exc:
        out["reason"] = str(exc)
        return out
    finally:
        try:
            await ex.close()
        except Exception:
            pass


async def test_ccxt_connection(
    exchange: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
    sandbox: bool | None = None,
) -> dict[str, Any]:
    raw_ex = (exchange or settings.ccxt_exchange or "binance").lower()
    is_futures = "futures" in raw_ex or raw_ex == "binance_futures"
    eff_ex = "binance" if raw_ex in ("binance_futures", "binanceusdm") else raw_ex
    eff_key = api_key if api_key is not None else settings.ccxt_api_key
    eff_secret = api_secret if api_secret is not None else settings.ccxt_api_secret
    eff_sandbox = settings.ccxt_sandbox if sandbox is None else sandbox

    if not eff_key or not eff_secret:
        return {
            "connected": False,
            "broker": "CCXT",
            "exchange": raw_ex,
            "sandbox": eff_sandbox,
            "message": "API anahtarları tanımlı değil. Test (Paper) modunda güvenli çalışıyor.",
        }
    try:
        import ccxt.async_support as ccxt  # type: ignore
    except ImportError:
        return {
            "connected": False,
            "broker": "CCXT",
            "exchange": raw_ex,
            "message": "Optional package `ccxt` not installed. Run `pip install -r requirements-optional.txt`.",
        }

    exchange_cls = getattr(ccxt, eff_ex, None)
    if not exchange_cls:
        return {"connected": False, "broker": "CCXT", "message": f"Unsupported exchange: {raw_ex}"}

    opts: dict[str, Any] = {
        "apiKey": eff_key,
        "secret": eff_secret,
        "enableRateLimit": True,
    }
    if is_futures:
        opts["options"] = {"defaultType": "future"}
    ex = exchange_cls(opts)
    if eff_sandbox:
        ex.set_sandbox_mode(True)
    try:
        bal = await ex.fetch_balance()
        usdt = float(bal.get("total", {}).get("USDT", 0.0) or 0.0)
        return {
            "connected": True,
            "broker": "CCXT",
            "exchange": raw_ex,
            "sandbox": eff_sandbox,
            "usdt_balance": usdt,
            "balance_usd": usdt,
            "message": f"Bağlı ({raw_ex.upper()} {'Testnet' if eff_sandbox else 'Canlı'} · Bakiye: ${usdt:,.2f})",
        }
    except Exception as exc:
        return {"connected": False, "broker": "CCXT", "exchange": raw_ex, "message": str(exc)}
    finally:
        await ex.close()
