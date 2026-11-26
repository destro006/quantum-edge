"""Guarded CCXT Crypto Exchange Adapter (Binance, Bybit, OKX)."""

from __future__ import annotations

from typing import Any

from app.config import settings


async def test_ccxt_connection() -> dict[str, Any]:
    if not settings.ccxt_api_key or not settings.ccxt_api_secret:
        return {
            "connected": False,
            "broker": "CCXT",
            "exchange": settings.ccxt_exchange,
            "sandbox": settings.ccxt_sandbox,
            "message": "API keys not configured. Running safely in Paper mode (add keys in Settings to arm CCXT).",
        }
    try:
        import ccxt.async_support as ccxt  # type: ignore
    except ImportError:
        return {
            "connected": False,
            "broker": "CCXT",
            "exchange": settings.ccxt_exchange,
            "message": "Optional package `ccxt` not installed. Run `pip install -r requirements-optional.txt`.",
        }

    exchange_cls = getattr(ccxt, settings.ccxt_exchange.lower(), None)
    if not exchange_cls:
        return {"connected": False, "broker": "CCXT", "message": f"Unsupported exchange: {settings.ccxt_exchange}"}

    ex = exchange_cls({"apiKey": settings.ccxt_api_key, "secret": settings.ccxt_api_secret, "enableRateLimit": True})
    if settings.ccxt_sandbox:
        ex.set_sandbox_mode(True)
    try:
        bal = await ex.fetch_balance()
        usdt = bal.get("total", {}).get("USDT", 0.0)
        return {
            "connected": True,
            "broker": "CCXT",
            "exchange": settings.ccxt_exchange,
            "sandbox": settings.ccxt_sandbox,
            "usdt_balance": usdt,
            "message": f"Connected to {settings.ccxt_exchange} ({'Testnet' if settings.ccxt_sandbox else 'Live'}).",
        }
    except Exception as exc:
        return {"connected": False, "broker": "CCXT", "message": str(exc)}
    finally:
        await ex.close()
