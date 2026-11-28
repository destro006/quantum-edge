"""Guarded CCXT Crypto Exchange Adapter (Binance, Bybit, OKX).

Live order routing (`place_ccxt_order` / `close_ccxt_order`) is HARD-LOCKED behind
`settings.allow_live_broker_orders` (env `ALLOW_LIVE_BROKER_ORDERS`, default False). While the lock
is closed both functions return a structured refusal and never import ccxt or touch the network.
"""

from __future__ import annotations

import math
from typing import Any

from app.config import settings

CCXT_MIN_NOTIONAL_USD = 5.0
MT5_MIN_LOT = 0.01


def evaluate_partial_tp1_guard(
    symbol: str,
    current_qty: float,
    desired_fraction: float,
    live_price: float,
    broker: str | None,
    min_notional_usd: float = CCXT_MIN_NOTIONAL_USD,
    min_lot: float = MT5_MIN_LOT,
) -> dict[str, Any]:
    """Prevent live exchange `MIN_NOTIONAL` ($5) or MT5 `0.01 Lot` rejections on partial TP1 scale-outs.

    Rules:
      - Simulated/Paper/Test books always allow exact fractional partial scale-out.
      - Live MT5 (`XM_MT5`): requires >= 0.01 Lot on BOTH closed and remaining legs.
        If 35% fails but 50% satisfies both legs (e.g. 0.02 Lot -> 0.01 + 0.01), scales out 50%.
        Otherwise (e.g. 0.01 Lot), skips exchange partial close, locks SL at BE+fee, and trails 100%.
      - Live CCXT (`BINANCE`/`BYBIT`/`OKX`): requires >= $5.00 notional on BOTH closed and remaining legs.
        If 35% fails but 50% satisfies both legs (e.g. $12 -> $6 + $6), scales out 50% (`reduceOnly=True`).
        Otherwise (e.g. $5-$9 micro position), skips partial close without error, locks SL at BE+fee, and trails 100%.
    """
    qty = max(0.0, float(current_qty or 0.0))
    frac = max(0.05, min(0.95, float(desired_fraction or 0.35)))
    b_norm = str(broker or "PAPER").strip().upper()
    is_sim = b_norm.startswith(("PAPER", "SIM", "TEST")) or not live_orders_enabled()

    if qty <= 0:
        return {
            "execute_partial": False,
            "close_qty": 0.0,
            "remaining_qty": 0.0,
            "effective_fraction": 0.0,
            "skipped_min_notional": False,
            "adjusted_to_half": False,
            "lock_breakeven_plus_fee": True,
            "reason_tr": "Miktar sıfır.",
        }

    if is_sim:
        c_qty = min(round(qty * frac, 8), qty)
        r_qty = max(0.0, round(qty - c_qty, 8))
        return {
            "execute_partial": c_qty > 0,
            "close_qty": c_qty,
            "remaining_qty": r_qty,
            "effective_fraction": frac,
            "skipped_min_notional": False,
            "adjusted_to_half": False,
            "lock_breakeven_plus_fee": True,
            "reason_tr": "",
        }

    if "MT5" in b_norm:
        raw_close = math.floor((qty * frac) * 100.0 + 1e-9) / 100.0
        raw_rem = round(qty - raw_close, 2)
        if raw_close >= min_lot - 1e-9 and raw_rem >= min_lot - 1e-9:
            return {
                "execute_partial": True,
                "close_qty": round(raw_close, 2),
                "remaining_qty": raw_rem,
                "effective_fraction": round(raw_close / qty, 4),
                "skipped_min_notional": False,
                "adjusted_to_half": False,
                "lock_breakeven_plus_fee": True,
                "reason_tr": "",
            }
        half_close = math.floor((qty * 0.5) * 100.0 + 1e-9) / 100.0
        half_rem = round(qty - half_close, 2)
        if half_close >= min_lot - 1e-9 and half_rem >= min_lot - 1e-9:
            return {
                "execute_partial": True,
                "close_qty": round(half_close, 2),
                "remaining_qty": half_rem,
                "effective_fraction": round(half_close / qty, 4),
                "skipped_min_notional": False,
                "adjusted_to_half": True,
                "lock_breakeven_plus_fee": True,
                "reason_tr": "XM MT5 0.01 minimum lot kuralı için kısmi TP1 %50 olarak optimize edildi.",
            }
        return {
            "execute_partial": False,
            "close_qty": 0.0,
            "remaining_qty": qty,
            "effective_fraction": 0.0,
            "skipped_min_notional": True,
            "adjusted_to_half": False,
            "lock_breakeven_plus_fee": True,
            "reason_tr": "Mikro lot (0.01) bölünemediği için kısmi kapatma atlandı; SL Başabaş+Komisyon kilitlendi ve %100 iz süren stop aktif.",
        }

    px = max(float(live_price or 0.0), 1e-9)
    raw_close = round(qty * frac, 8)
    raw_rem = round(qty - raw_close, 8)
    if (raw_close * px) >= (min_notional_usd - 1e-6) and (raw_rem * px) >= (min_notional_usd - 1e-6):
        return {
            "execute_partial": True,
            "close_qty": raw_close,
            "remaining_qty": raw_rem,
            "effective_fraction": frac,
            "skipped_min_notional": False,
            "adjusted_to_half": False,
            "lock_breakeven_plus_fee": True,
            "reason_tr": "",
        }
    half_close = round(qty * 0.5, 8)
    half_rem = round(qty - half_close, 8)
    if (half_close * px) >= (min_notional_usd - 1e-6) and (half_rem * px) >= (min_notional_usd - 1e-6):
        return {
            "execute_partial": True,
            "close_qty": half_close,
            "remaining_qty": half_rem,
            "effective_fraction": 0.5,
            "skipped_min_notional": False,
            "adjusted_to_half": True,
            "lock_breakeven_plus_fee": True,
            "reason_tr": "Borsa $5 min_notional kuralı için kısmi TP1 %50 (reduceOnly) olarak optimize edildi.",
        }
    return {
        "execute_partial": False,
        "close_qty": 0.0,
        "remaining_qty": qty,
        "effective_fraction": 0.0,
        "skipped_min_notional": True,
        "adjusted_to_half": False,
        "lock_breakeven_plus_fee": True,
        "reason_tr": "Mikro pozisyon (<$10) borsa $5 min_notional limitine takılmaması için bölünmedi; SL Başabaş+Komisyon kilitlendi ve %100 Chandelier takipte.",
    }


def _normalize_ccxt_qty(ex: Any, symbol: str, qty: float) -> float:
    if hasattr(ex, "amount_to_precision"):
        try:
            prec = float(ex.amount_to_precision(symbol, float(qty)))
            if prec > 0:
                return prec
        except Exception:
            pass
    return round(float(qty), 8)


def _normalize_ccxt_price(ex: Any, symbol: str, price: float) -> float:
    if hasattr(ex, "price_to_precision"):
        try:
            prec = float(ex.price_to_precision(symbol, float(price)))
            if prec > 0:
                return prec
        except Exception:
            pass
    return float(price)


def _friendly_ccxt_error_tr(raw_ex: str, err: str) -> str:
    low = err.lower()
    ex_u = raw_ex.upper()
    if "invalid api-key" in low or "apikey" in low or "authentication" in low or "-2015" in low or "-2014" in low:
        return f"❌ {ex_u} API anahtarı veya Secret hatalı / IP kısıtlaması engelledi. Vadeli (Futures) işlem iznini ve sunucu IP beyaz listesini kontrol edin."
    if "permission" in low or "not authorized" in low:
        return f"❌ {ex_u} API anahtarında 'Futures / Vadeli İşlem' yetkisi kapalı. Borsa panelinden yetkiyi açın."
    if "timestamp" in low or "-1021" in low:
        return f"⚠️ {ex_u} zaman senkronizasyonu (recvWindow) uyarısı: {err[:120]}"
    if "min_notional" in low or "minimum amount" in low or "-4164" in low:
        return f"⚠️ {ex_u} minimum emir büyüklüğü ($5 USDT) sınırının altında: {err[:120]}"
    return f"❌ {ex_u} bağlantı hatası: {err[:160]}"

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
        if hasattr(ex, "load_markets"):
            try:
                await ex.load_markets()
            except Exception:
                pass
        qty = _normalize_ccxt_qty(ex, symbol, qty)
        if leverage is not None and hasattr(ex, "set_leverage"):
            try:
                await ex.set_leverage(int(max(1, round(float(leverage)))), symbol)
                out["leverage_set"] = int(max(1, round(float(leverage))))
            except Exception as lev_exc:  # leverage endpoint optional (spot / unsupported)
                out["leverage_warning"] = str(lev_exc)
        entry = await ex.create_order(symbol, "market", side, qty)
        out["order_id"] = str((entry or {}).get("id") or "")
        out["entry_order"] = entry
        out["normalized_qty"] = qty
        if stop_loss is not None and float(stop_loss) > 0:
            sl_px = _normalize_ccxt_price(ex, symbol, float(stop_loss))
            sl_ord = await ex.create_order(
                symbol, "STOP_MARKET", exit_side, qty, None,
                {"stopPrice": sl_px, "reduceOnly": True},
            )
            out["sl_order_id"] = str((sl_ord or {}).get("id") or "")
        if take_profit is not None and float(take_profit) > 0:
            tp_px = _normalize_ccxt_price(ex, symbol, float(take_profit))
            tp_ord = await ex.create_order(
                symbol, "TAKE_PROFIT_MARKET", exit_side, qty, None,
                {"stopPrice": tp_px, "reduceOnly": True},
            )
            out["tp_order_id"] = str((tp_ord or {}).get("id") or "")
        out["ok"] = True
        return out
    except Exception as exc:
        out["reason"] = _friendly_ccxt_error_tr(raw_ex, str(exc))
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
        if hasattr(ex, "load_markets"):
            try:
                await ex.load_markets()
            except Exception:
                pass
        qty = _normalize_ccxt_qty(ex, symbol, qty)
        res = await ex.create_order(symbol, "market", exit_side, qty, None, {"reduceOnly": True})
        out["order_id"] = str((res or {}).get("id") or "")
        out["normalized_qty"] = qty
        if cancel_open_orders and hasattr(ex, "cancel_all_orders"):
            try:
                await ex.cancel_all_orders(symbol)
            except Exception as c_exc:
                out["cancel_warning"] = str(c_exc)
        out["ok"] = True
        return out
    except Exception as exc:
        err_s = str(exc)
        if "min_notional" in err_s.lower() or "-4164" in err_s.lower() or "minimum amount" in err_s.lower():
            out["min_notional_blocked"] = True
        out["reason"] = _friendly_ccxt_error_tr(raw_ex, err_s)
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
            "message": f"✅ Bağlantı Başarılı ({raw_ex.upper()} {'Testnet' if eff_sandbox else 'Canlı'} · Cüzdan Bakiyesi: ${usdt:,.2f})",
        }
    except Exception as exc:
        return {
            "connected": False,
            "broker": "CCXT",
            "exchange": raw_ex,
            "message": _friendly_ccxt_error_tr(raw_ex, str(exc)),
        }
    finally:
        await ex.close()
