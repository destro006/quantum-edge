"""Guarded XM / MetaTrader 5 Python Bridge Adapter."""

from __future__ import annotations

from typing import Any

from app.config import settings


def test_mt5_connection() -> dict[str, Any]:
    if not settings.mt5_login or not settings.mt5_password:
        return {
            "connected": False,
            "broker": "XM_MT5",
            "server": settings.mt5_server,
            "message": "XM MT5 credentials not configured. Enter Login, Password & XM Server (e.g. XMGlobal-MT5 2) in Settings.",
        }
    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError:
        return {
            "connected": False,
            "broker": "XM_MT5",
            "server": settings.mt5_server,
            "message": "Optional package `MetaTrader5` not installed. Run `pip install -r requirements-optional.txt` on Windows with MT5 terminal.",
        }

    init_kwargs: dict[str, Any] = {
        "login": int(settings.mt5_login),
        "password": settings.mt5_password,
        "server": settings.mt5_server,
    }
    if settings.mt5_path:
        init_kwargs["path"] = settings.mt5_path

    if not mt5.initialize(**init_kwargs):
        err = mt5.last_error()
        return {"connected": False, "broker": "XM_MT5", "server": settings.mt5_server, "message": f"MT5 init failed: {err}"}

    acct = mt5.account_info()
    mt5.shutdown()
    if not acct:
        return {"connected": False, "broker": "XM_MT5", "message": "Connected to terminal, unable to read account_info."}

    return {
        "connected": True,
        "broker": "XM_MT5",
        "server": settings.mt5_server,
        "login": acct.login,
        "equity": acct.equity,
        "balance": acct.balance,
        "message": f"XM MT5 Connected ({acct.server} | Equity: ${acct.equity:,.2f}).",
    }
