"""Canonical MetaTrader 5 (MT5) & Exchange Lot / Contract / Margin Math.

Single source of truth for lot <-> quantity <-> USD notional <-> margin <-> PnL conversions
across Pro (`PaperBroker`, `SimulationEngine`, `SignalSimulatorService`), `/ozel`
(`PersonalWorkspaceService`), and `Quantum Uzman` AI commands.

Exact 1.00 Lot Contract Sizes:
  - Forex (`EURUSD`, `GBPUSD`, `USDJPY`, `USDCAD`, `AUDUSD`, `GBPJPY`, `EURJPY`, ...):
      1.00 Lot = 100,000 base units (min_lot = 0.01, step = 0.01)
  - Gold (`XAUUSD`):
      1.00 Lot = 100 troy oz (0.01 Lot = 1 oz, min_lot = 0.01, step = 0.01)
  - Silver (`XAGUSD`):
      1.00 Lot = 5,000 troy oz (0.01 Lot = 50 oz, step = 0.01; 0.001 micro-sim lot supported)
  - Indices (`NAS100`, `US30`):
      1.00 Lot = 1 index CFD contract (min_lot = 0.01, step = 0.01)
  - Crypto (`BTC/USDT`, `ETH/USDT`, `SOL/USDT`, `BNB/USDT`, `XRP/USDT`, `DOGE/USDT`):
      1.00 Lot = 1 coin (BTC 0.001 step, ETH/BNB/SOL 0.01 step, XRP/DOGE 1.0 step; micro-sim supported)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from app.market.instruments import InstrumentSpec, get_instrument

DEFAULT_SIM_STARTING_BALANCE_USD: float = 100.0
DEFAULT_MT5_MARGIN_LEVERAGE: int = 200
ALLOWED_MT5_MARGIN_LEVERAGES: tuple[int, ...] = (100, 200, 500)
DEFAULT_CRYPTO_MARGIN_LEVERAGE: int = 3


@dataclass(frozen=True)
class LotMeta:
    symbol: str
    asset_class: str
    contract_size: float
    min_lot: float
    lot_step: float
    micro_min_lot: float
    micro_step: float
    max_lot: float
    lot_decimals: int
    unit_label_tr: str
    default_margin_leverage: int


def get_lot_meta(symbol: str) -> LotMeta:
    spec = get_instrument(symbol)
    sym = spec.symbol.upper()

    if sym == "XAUUSD":
        return LotMeta(
            symbol=spec.symbol,
            asset_class=spec.asset_class,
            contract_size=100.0,
            min_lot=0.01,
            lot_step=0.01,
            micro_min_lot=0.001,
            micro_step=0.001,
            max_lot=50.0,
            lot_decimals=2,
            unit_label_tr="100 oz / Lot",
            default_margin_leverage=DEFAULT_MT5_MARGIN_LEVERAGE,
        )

    if sym == "XAGUSD":
        return LotMeta(
            symbol=spec.symbol,
            asset_class=spec.asset_class,
            contract_size=5000.0,
            min_lot=0.01,
            lot_step=0.01,
            micro_min_lot=0.001,
            micro_step=0.001,
            max_lot=50.0,
            lot_decimals=3,
            unit_label_tr="5,000 oz / Lot",
            default_margin_leverage=DEFAULT_MT5_MARGIN_LEVERAGE,
        )

    if spec.asset_class == "FOREX":
        base_ccy = sym[:3]
        return LotMeta(
            symbol=spec.symbol,
            asset_class="FOREX",
            contract_size=100000.0,
            min_lot=0.01,
            lot_step=0.01,
            micro_min_lot=0.001,
            micro_step=0.001,
            max_lot=100.0,
            lot_decimals=2,
            unit_label_tr=f"100,000 {base_ccy} / Lot",
            default_margin_leverage=DEFAULT_MT5_MARGIN_LEVERAGE,
        )

    if spec.asset_class == "INDICES" or sym in ("NAS100", "US30"):
        return LotMeta(
            symbol=spec.symbol,
            asset_class="INDICES",
            contract_size=1.0,
            min_lot=0.01,
            lot_step=0.01,
            micro_min_lot=0.001,
            micro_step=0.001,
            max_lot=100.0,
            lot_decimals=2,
            unit_label_tr="1 Kontrat / Lot",
            default_margin_leverage=DEFAULT_MT5_MARGIN_LEVERAGE,
        )

    # CRYPTO (`1.00 Lot = 1 coin`)
    base_coin = sym.split("/")[0]
    if base_coin == "BTC":
        return LotMeta(
            symbol=spec.symbol,
            asset_class="CRYPTO",
            contract_size=1.0,
            min_lot=0.001,
            lot_step=0.001,
            micro_min_lot=0.00001,
            micro_step=0.00001,
            max_lot=50.0,
            lot_decimals=4,
            unit_label_tr="1 BTC / Lot",
            default_margin_leverage=DEFAULT_CRYPTO_MARGIN_LEVERAGE,
        )
    if base_coin in ("ETH", "BNB"):
        return LotMeta(
            symbol=spec.symbol,
            asset_class="CRYPTO",
            contract_size=1.0,
            min_lot=0.01,
            lot_step=0.01,
            micro_min_lot=0.0001,
            micro_step=0.0001,
            max_lot=500.0,
            lot_decimals=3,
            unit_label_tr=f"1 {base_coin} / Lot",
            default_margin_leverage=DEFAULT_CRYPTO_MARGIN_LEVERAGE,
        )
    if base_coin == "SOL":
        return LotMeta(
            symbol=spec.symbol,
            asset_class="CRYPTO",
            contract_size=1.0,
            min_lot=0.01,
            lot_step=0.01,
            micro_min_lot=0.001,
            micro_step=0.001,
            max_lot=5000.0,
            lot_decimals=2,
            unit_label_tr="1 SOL / Lot",
            default_margin_leverage=DEFAULT_CRYPTO_MARGIN_LEVERAGE,
        )
    return LotMeta(
        symbol=spec.symbol,
        asset_class="CRYPTO",
        contract_size=1.0,
        min_lot=1.0,
        lot_step=1.0,
        micro_min_lot=0.1,
        micro_step=0.1,
        max_lot=500000.0,
        lot_decimals=0,
        unit_label_tr=f"1 {base_coin} / Lot",
        default_margin_leverage=DEFAULT_CRYPTO_MARGIN_LEVERAGE,
    )


def _resolve_usdjpy_rate(fallback: float = 152.5) -> float:
    try:
        from app.market.feed import market_feed

        q = market_feed.quotes.get("USDJPY")
        if q and float(q.price) > 50.0:
            return float(q.price)
    except Exception:
        pass
    return fallback


def _resolve_usdcad_rate(fallback: float = 1.38) -> float:
    try:
        from app.market.feed import market_feed

        q = market_feed.quotes.get("USDCAD")
        if q and float(q.price) > 0.5:
            return float(q.price)
    except Exception:
        pass
    return fallback


def normalize_lot(symbol: str, raw_lot: float, *, allow_micro_sim: bool = True) -> float:
    """Snap a requested lot size cleanly to valid MT5 / exchange step bounds."""
    meta = get_lot_meta(symbol)
    min_l = meta.micro_min_lot if allow_micro_sim else meta.min_lot
    step = meta.micro_step if allow_micro_sim else meta.lot_step
    if not math.isfinite(raw_lot) or raw_lot <= 0:
        return min_l
    clamped = max(min_l, min(meta.max_lot, float(raw_lot)))
    steps = round(clamped / step)
    snapped = max(min_l, steps * step)
    dec = max(
        meta.lot_decimals,
        5 if step < 0.0001 else (4 if step < 0.001 else (3 if step < 0.01 else (2 if step < 1.0 else (1 if step < 1.0 else 0)))),
    )
    if step == 0.1:
        dec = max(dec, 1)
    return round(snapped, dec)


def resolve_margin_leverage(
    spec_or_symbol: InstrumentSpec | str,
    requested_leverage: float | int | None = None,
    mt5_account_leverage: int | None = None,
) -> float:
    """Resolve effective margin leverage: 1x-10x on Crypto, 1:100/1:200/1:500 on FX/Metals/Indices."""
    spec = spec_or_symbol if isinstance(spec_or_symbol, InstrumentSpec) else get_instrument(spec_or_symbol)
    if spec.asset_class == "CRYPTO":
        if requested_leverage is not None and float(requested_leverage) >= 1.0:
            return float(max(1.0, min(20.0, float(requested_leverage))))
        return float(DEFAULT_CRYPTO_MARGIN_LEVERAGE)

    # FX / Metals / Indices use MT5 margin leverage (1:200 default; 1:100 / 1:200 / 1:500)
    if requested_leverage is not None and float(requested_leverage) >= 25.0:
        return float(min(500.0, max(25.0, float(requested_leverage))))
    if mt5_account_leverage is not None and int(mt5_account_leverage) >= 25:
        return float(min(500, max(25, int(mt5_account_leverage))))
    return float(DEFAULT_MT5_MARGIN_LEVERAGE)


def lot_to_notional_usd(
    symbol: str,
    lot_size: float,
    price: float,
    *,
    usdjpy_rate: float | None = None,
) -> float:
    """Compute exact USD notional exposure for `lot_size` at `price`."""
    meta = get_lot_meta(symbol)
    sym = meta.symbol.upper()
    lots = max(0.0, float(lot_size))
    px = max(float(price), 1e-9)
    if lots <= 0.0:
        return 0.0

    if meta.asset_class == "CRYPTO":
        return round(lots * meta.contract_size * px, 2)

    if meta.asset_class in ("COMMODITIES", "INDICES"):
        # Gold: lots * 100 * px; Silver: lots * 5000 * px; NAS100/US30: lots * 1 * px
        return round(lots * meta.contract_size * px, 2)

    # FOREX (1.00 Lot = 100,000 base units)
    if sym.startswith("USD"):
        # USDJPY, USDCAD, USDCHF -> base currency IS USD! 1.00 lot = $100,000 USD notional
        return round(lots * meta.contract_size, 2)
    if sym.endswith("USD"):
        # EURUSD, GBPUSD, AUDUSD -> quote currency is USD
        return round(lots * meta.contract_size * px, 2)
    if sym.endswith("JPY"):
        # EURJPY, GBPJPY -> quote is JPY; convert JPY value to USD via USDJPY
        uj = float(usdjpy_rate) if (usdjpy_rate and usdjpy_rate > 50.0) else _resolve_usdjpy_rate()
        return round((lots * meta.contract_size * px) / max(uj, 50.0), 2)
    if sym.endswith("CAD"):
        uc = _resolve_usdcad_rate()
        return round((lots * meta.contract_size * px) / max(uc, 0.5), 2)
    return round(lots * meta.contract_size * px, 2)


def usd_per_price_unit_per_lot(
    symbol: str,
    price: float,
    *,
    usdjpy_rate: float | None = None,
) -> float:
    """USD PnL change for a $1.00 (1.0 quote-unit) move on 1.00 Lot."""
    meta = get_lot_meta(symbol)
    sym = meta.symbol.upper()
    px = max(float(price), 1e-9)

    if meta.asset_class in ("CRYPTO", "COMMODITIES", "INDICES"):
        return meta.contract_size

    # FOREX
    if sym.endswith("USD"):
        return meta.contract_size
    if sym == "USDJPY":
        return meta.contract_size / max(px, 50.0)
    if sym.endswith("JPY"):
        uj = float(usdjpy_rate) if (usdjpy_rate and usdjpy_rate > 50.0) else _resolve_usdjpy_rate()
        return meta.contract_size / max(uj, 50.0)
    if sym.startswith("USD"):
        return meta.contract_size / max(px, 0.1)
    return meta.contract_size


def compute_lot_pnl_usd(
    symbol: str,
    direction: str,
    lot_size: float,
    entry_price: float,
    exit_price: float,
    *,
    usdjpy_rate: float | None = None,
) -> float:
    """Exact realized/unrealized gross PnL in USD for `lot_size`."""
    lots = max(0.0, float(lot_size))
    if lots <= 0.0:
        return 0.0
    diff = (float(exit_price) - float(entry_price)) if direction.upper() == "BUY" else (float(entry_price) - float(exit_price))
    unit_val = usd_per_price_unit_per_lot(symbol, float(exit_price), usdjpy_rate=usdjpy_rate)
    return round(diff * unit_val * lots, 2)


def margin_required_usd(
    symbol: str,
    lot_size: float,
    entry_price: float,
    *,
    margin_leverage: float | int | None = None,
    mt5_account_leverage: int | None = None,
    usdjpy_rate: float | None = None,
) -> float:
    """Compute required margin in USD (`notional_usd / eff_margin_leverage`), supporting sub-$1 micro-lots."""
    notional = lot_to_notional_usd(symbol, lot_size, entry_price, usdjpy_rate=usdjpy_rate)
    if notional <= 0.0:
        return 0.0
    eff_lev = resolve_margin_leverage(
        symbol,
        requested_leverage=margin_leverage,
        mt5_account_leverage=mt5_account_leverage,
    )
    return round(max(0.05, notional / max(eff_lev, 1.0)), 2)


def compute_margin_liquidation_price(
    symbol: str,
    direction: Literal["BUY", "SELL"] | str,
    entry_price: float,
    lot_size: float,
    margin_used: float,
    *,
    account_equity_usd: float | None = None,
    usdjpy_rate: float | None = None,
) -> float:
    """Estimate realistic stop-out / liquidation price for `lot_size`."""
    spec = get_instrument(symbol)
    ep = max(float(entry_price), 1e-9)
    lots = max(float(lot_size), 1e-9)
    unit_val = max(usd_per_price_unit_per_lot(spec.symbol, ep, usdjpy_rate=usdjpy_rate), 1e-9)

    # Stop-out buffer: isolated margin 85% loss, or account equity down to 50% margin call if smaller
    iso_loss_cap = max(0.05, float(margin_used) * 0.85)
    if account_equity_usd is not None and account_equity_usd > 0:
        acct_loss_cap = max(0.05, float(account_equity_usd) - float(margin_used) * 0.50)
        max_loss_usd = min(iso_loss_cap if spec.asset_class == "CRYPTO" else max(iso_loss_cap, acct_loss_cap), float(account_equity_usd) * 0.92)
    else:
        max_loss_usd = iso_loss_cap

    px_move = max_loss_usd / (unit_val * lots)
    if direction.upper() == "SELL":
        return round(ep + px_move, spec.decimals)
    return round(max(spec.pip_size, ep - px_move), spec.decimals)


def risk_usd_to_lot(
    symbol: str,
    risk_usd: float,
    entry_price: float,
    stop_loss: float,
    *,
    equity_usd: float | None = None,
    margin_leverage: float | int | None = None,
    mt5_account_leverage: int | None = None,
    max_margin_utilization: float = 0.80,
    allow_micro_sim: bool = True,
) -> float:
    """Calculate MT5/exchange lot size from dollar risk & stop distance, capped safely by available margin."""
    meta = get_lot_meta(symbol)
    spec = get_instrument(symbol)
    ep = max(float(entry_price), 1e-9)
    sl_dist = abs(ep - float(stop_loss))
    min_l = meta.micro_min_lot if allow_micro_sim else meta.min_lot
    if sl_dist <= 0 or risk_usd <= 0:
        return min_l

    unit_val = max(usd_per_price_unit_per_lot(spec.symbol, ep), 1e-9)
    risk_per_one_lot = sl_dist * unit_val
    raw_lot = float(risk_usd) / max(risk_per_one_lot, 1e-9)

    # Cap lot by usable account margin when equity_usd is supplied (prevents margin call on $100 accounts)
    if equity_usd is not None and equity_usd > 0:
        one_lot_margin = margin_required_usd(
            spec.symbol,
            1.0,
            ep,
            margin_leverage=margin_leverage,
            mt5_account_leverage=mt5_account_leverage,
        )
        if one_lot_margin > 0:
            max_affordable_lot = (float(equity_usd) * max_margin_utilization) / one_lot_margin
            raw_lot = min(raw_lot, max(min_l, max_affordable_lot))

    return normalizeLot_res if False else normalize_lot(spec.symbol, raw_lot, allow_micro_sim=allow_micro_sim)


def usd_budget_to_lots_and_units(
    symbol: str,
    budget_usd: float,
    entry_price: float,
    *,
    leverage: float | int | None = 3.0,
    for_live_mt5: bool = False,
) -> dict[str, float]:
    """
    Pure-USD Order Sizing (`budget_usd >= $1.0` with `lot_size = None`):
      - `notional_usd = budget_usd * leverage`
      - `base_units = notional_usd / entry_price`
      - `lot_size = notional_usd / one_lot_notional_usd`
    Never blocks `$1`, `$5`, `$10`, `$25` Dollar trades on `0.01 Lot` minimums in Simulation/Test mode;
    rounds cleanly to standard MT5 lots (`>= 0.01`) only when dispatching to live `XM_MT5`.
    """
    meta = get_lot_meta(symbol)
    clean_budget = max(1.0, float(budget_usd or 1.0))
    eff_lev = float(max(1.0, min(500.0, float(leverage if (leverage and float(leverage) >= 1.0) else 3.0))))
    px = max(float(entry_price), 1e-9)
    notional_usd = round(clean_budget * eff_lev, 2)
    one_lot_notional = max(lot_to_notional_usd(meta.symbol, 1.0, px), 1e-9)
    raw_lots = notional_usd / one_lot_notional

    if for_live_mt5 and meta.asset_class != "CRYPTO":
        lots = normalize_lot(meta.symbol, raw_lots, allow_micro_sim=False)
        eff_notional = lot_to_notional_usd(meta.symbol, lots, px)
        eff_margin = round(max(0.05, eff_notional / eff_lev), 2)
    else:
        lots = round(max(1e-6, raw_lots), 6)
        eff_notional = notional_usd
        eff_margin = round(clean_budget, 2)

    base_units = round(eff_notional / px, 6)
    return {
        "lot_size": lots,
        "quantity": lots,
        "base_units": base_units,
        "notional_usd": eff_notional,
        "margin_usd": eff_margin,
        "leverage": eff_lev,
    }
