"""Guarded XM / MetaTrader 5 Python Bridge Adapter."""

from __future__ import annotations

from typing import Any

from app.config import settings


def test_mt5_connection(
    login: str | None = None,
    password: str | None = None,
    server: str | None = None,
) -> dict[str, Any]:
    eff_login = login if login is not None else settings.mt5_login
    eff_password = password if password is not None else settings.mt5_password
    eff_server = server or settings.mt5_server or "XMGlobal-MT5 2"

    if not eff_login or not eff_password:
        return {
            "connected": False,
            "broker": "XM_MT5",
            "server": eff_server,
            "message": "XM MT5 kimlik bilgileri girilmemiş (Login, Şifre ve Sunucu).",
        }
    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError:
        return {
            "connected": False,
            "broker": "XM_MT5",
            "server": eff_server,
            "message": "Optional package `MetaTrader5` not installed. Run `pip install -r requirements-optional.txt` on Windows with MT5 terminal.",
        }

    init_kwargs: dict[str, Any] = {
        "login": int(eff_login),
        "password": eff_password,
        "server": eff_server,
    }
    if settings.mt5_path:
        init_kwargs["path"] = settings.mt5_path

    if not mt5.initialize(**init_kwargs):
        err = mt5.last_error()
        return {"connected": False, "broker": "XM_MT5", "server": eff_server, "message": f"MT5 init failed: {err}"}

    acct = mt5.account_info()
    mt5.shutdown()
    if not acct:
        return {"connected": False, "broker": "XM_MT5", "message": "Connected to terminal, unable to read account_info."}

    return {
        "connected": True,
        "broker": "XM_MT5",
        "server": eff_server,
        "login": acct.login,
        "equity": acct.equity,
        "balance": acct.balance,
        "balance_usd": acct.equity,
        "message": f"XM MT5 Bağlı ({acct.server} | Bakiye: ${acct.equity:,.2f}).",
    }
