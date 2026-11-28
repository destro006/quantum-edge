"""Guarded XM / MetaTrader 5 Python Bridge Adapter.

Live order routing (`place_mt5_order` / `close_mt5_order`) is HARD-LOCKED behind
`settings.allow_live_broker_orders` (env `ALLOW_LIVE_BROKER_ORDERS`, default False). While the lock
is closed both functions return a structured refusal and never import MetaTrader5 or touch a terminal.
The `MetaTrader5` package is Windows-only/optional, so its import is always guarded.
"""

from __future__ import annotations

from typing import Any

from app.config import settings
from app.execution.ccxt_adapter import blocked_live_order, live_orders_enabled

MT5_MAGIC = 770077
MT5_COMMENT = "QuantumEdge"


def _load_mt5() -> Any:
    """Indirection so tests can inject a fully mocked MetaTrader5 module (never a real terminal)."""
    import MetaTrader5 as mt5  # type: ignore

    return mt5


def _resolve_mt5_credentials(
    encrypted_credentials: str | None,
    credentials: dict[str, Any] | None,
) -> tuple[str, str, str]:
    creds: dict[str, Any] = dict(credentials or {})
    if encrypted_credentials:
        from app.execution.account_autonomy import decrypt_credentials  # lazy: avoid import cycle

        creds = {**decrypt_credentials(encrypted_credentials), **creds}
    login = str(creds.get("mt5_login") or settings.mt5_login or "")
    password = str(creds.get("mt5_password") or settings.mt5_password or "")
    server = str(creds.get("mt5_server") or settings.mt5_server or "XMGlobal-MT5 2")
    return login, password, server


def _mt5_init(mt5: Any, login: str, password: str, server: str) -> tuple[bool, str]:
    init_kwargs: dict[str, Any] = {"login": int(login), "password": password, "server": server}
    if settings.mt5_path:
        init_kwargs["path"] = settings.mt5_path
    if not mt5.initialize(**init_kwargs):
        return False, f"MT5 init failed: {mt5.last_error()}"
    return True, ""


def _normalize_mt5_volume(mt5: Any, symbol: str, vol: float) -> float:
    v_min, v_step, v_max = 0.01, 0.01, 100.0
    if hasattr(mt5, "symbol_info"):
        try:
            info = mt5.symbol_info(symbol)
            if info is not None:
                v_min = float(getattr(info, "volume_min", 0.01) or 0.01)
                v_step = float(getattr(info, "volume_step", 0.01) or 0.01)
                v_max = float(getattr(info, "volume_max", 100.0) or 100.0)
        except Exception:
            pass
    clamped = max(v_min, min(v_max, float(vol)))
    steps = round(clamped / max(v_step, 1e-6))
    return round(max(v_min, steps * v_step), 2)


def _result_dict(result: Any) -> dict[str, Any]:
    if result is None:
        return {}
    if hasattr(result, "_asdict"):
        try:
            return dict(result._asdict())
        except Exception:
            pass
    return {k: getattr(result, k) for k in ("retcode", "order", "deal", "volume", "price", "comment") if hasattr(result, k)}


def place_mt5_order(
    symbol: str,
    direction: str,
    volume: float,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    encrypted_credentials: str | None = None,
    credentials: dict[str, Any] | None = None,
    deviation: int = 20,
) -> dict[str, Any]:
    """Market DEAL with attached SL/TP via `mt5.order_send`. Hard-refuses while the live lock is closed."""
    if not live_orders_enabled():
        return blocked_live_order("XM_MT5", "PLACE")
    vol = float(volume)
    if vol <= 0:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": "Geçersiz lot (volume <= 0)."}
    login, password, server = _resolve_mt5_credentials(encrypted_credentials, credentials)
    if not login or not password:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": "XM MT5 kimlik bilgileri girilmemiş."}
    try:
        mt5 = _load_mt5()
    except ImportError:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": "Optional package `MetaTrader5` not installed."}

    ok, err = _mt5_init(mt5, login, password, server)
    if not ok:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": err}
    try:
        mt5.symbol_select(symbol, True)
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": f"{symbol} için fiyat alınamadı."}
        is_buy = str(direction).upper() == "BUY"
        norm_vol = _normalize_mt5_volume(mt5, symbol, vol)
        request: dict[str, Any] = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": norm_vol,
            "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
            "price": float(tick.ask if is_buy else tick.bid),
            "deviation": int(deviation),
            "magic": MT5_MAGIC,
            "comment": MT5_COMMENT,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        if stop_loss is not None and float(stop_loss) > 0:
            request["sl"] = float(stop_loss)
        if take_profit is not None and float(take_profit) > 0:
            request["tp"] = float(take_profit)
        result = mt5.order_send(request)
        res = _result_dict(result)
        done = res.get("retcode") == getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        return {
            "ok": bool(done),
            "blocked": False,
            "broker": "XM_MT5",
            "order_id": str(res.get("order") or ""),
            "ticket": res.get("order"),
            "result": res,
            "request": request,
            **({} if done else {"reason": f"MT5 order_send retcode={res.get('retcode')} {res.get('comment', '')}".strip()}),
        }
    except Exception as exc:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": str(exc)}
    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass


def close_mt5_order(
    symbol: str,
    direction: str,
    volume: float,
    ticket: int | None = None,
    encrypted_credentials: str | None = None,
    credentials: dict[str, Any] | None = None,
    deviation: int = 20,
) -> dict[str, Any]:
    """Opposite DEAL against an open position (partial or full). Hard-refuses while the live lock is closed."""
    if not live_orders_enabled():
        return blocked_live_order("XM_MT5", "CLOSE")
    vol = float(volume)
    if vol <= 0:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": "Geçersiz lot (volume <= 0)."}
    login, password, server = _resolve_mt5_credentials(encrypted_credentials, credentials)
    if not login or not password:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": "XM MT5 kimlik bilgileri girilmemiş."}
    try:
        mt5 = _load_mt5()
    except ImportError:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": "Optional package `MetaTrader5` not installed."}

    ok, err = _mt5_init(mt5, login, password, server)
    if not ok:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": err}
    try:
        is_buy = str(direction).upper() == "BUY"
        pos_ticket = ticket
        if pos_ticket is None:
            positions = mt5.positions_get(symbol=symbol) or []
            want_type = getattr(mt5, "POSITION_TYPE_BUY", 0) if is_buy else getattr(mt5, "POSITION_TYPE_SELL", 1)
            match = next(
                (p for p in positions if getattr(p, "type", None) == want_type and getattr(p, "magic", MT5_MAGIC) == MT5_MAGIC),
                None,
            )
            if match is None:
                return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": f"{symbol} için açık MT5 pozisyonu bulunamadı."}
            pos_ticket = int(getattr(match, "ticket"))
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": f"{symbol} için fiyat alınamadı."}
        norm_vol = _normalize_mt5_volume(mt5, symbol, vol)
        request: dict[str, Any] = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": norm_vol,
            "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
            "position": int(pos_ticket),
            "price": float(tick.bid if is_buy else tick.ask),
            "deviation": int(deviation),
            "magic": MT5_MAGIC,
            "comment": f"{MT5_COMMENT} close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        res = _result_dict(result)
        done = res.get("retcode") == getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        return {
            "ok": bool(done),
            "blocked": False,
            "broker": "XM_MT5",
            "ticket": pos_ticket,
            "result": res,
            "request": request,
            **({} if done else {"reason": f"MT5 order_send retcode={res.get('retcode')} {res.get('comment', '')}".strip()}),
        }
    except Exception as exc:
        return {"ok": False, "blocked": False, "broker": "XM_MT5", "reason": str(exc)}
    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass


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
        return {
            "connected": False,
            "broker": "XM_MT5",
            "server": eff_server,
            "message": f"❌ XM MT5 bağlantısı başarısız ({eff_server}): Login/Şifre veya sunucu adını kontrol edin ({err}).",
        }

    acct = mt5.account_info()
    mt5.shutdown()
    if not acct:
        return {"connected": False, "broker": "XM_MT5", "message": "❌ MT5 terminaline bağlanıldı fakat hesap bilgisi okunamadı."}

    return {
        "connected": True,
        "broker": "XM_MT5",
        "server": eff_server,
        "login": acct.login,
        "equity": acct.equity,
        "balance": acct.balance,
        "balance_usd": acct.equity,
        "message": f"✅ Bağlantı Başarılı (XM MT5 · {acct.server} · Cüzdan Bakiyesi: ${acct.equity:,.2f})",
    }
