"""Guarded CCXT Crypto Exchange Adapter (Binance, Bybit, OKX)."""

from __future__ import annotations

from typing import Any

from app.config import settings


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
