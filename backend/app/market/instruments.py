"""Canonical multi-asset instrument specifications."""

from __future__ import annotations

from app.models import InstrumentSpec


INSTRUMENTS: dict[str, InstrumentSpec] = {
    # --- Crypto ---
    "BTC/USDT": InstrumentSpec(
        symbol="BTC/USDT",
        display_name="Bitcoin / Tether",
        asset_class="CRYPTO",
        engine_key="crypto",
        engine_label="Freqtrade Squeeze + Orderflow",
        decimals=2,
        pip_size=1.0,
        contract_size=1.0,
        max_spread_pips=18.0,
    ),
    "ETH/USDT": InstrumentSpec(
        symbol="ETH/USDT",
        display_name="Ethereum / Tether",
        asset_class="CRYPTO",
        engine_key="crypto",
        engine_label="Freqtrade Squeeze + Orderflow",
        decimals=2,
        pip_size=0.1,
        contract_size=1.0,
        max_spread_pips=15.0,
    ),
    "SOL/USDT": InstrumentSpec(
        symbol="SOL/USDT",
        display_name="Solana / Tether",
        asset_class="CRYPTO",
        engine_key="crypto",
        engine_label="Freqtrade Squeeze + Orderflow",
        decimals=2,
        pip_size=0.01,
        contract_size=1.0,
        max_spread_pips=14.0,
    ),
    "BNB/USDT": InstrumentSpec(
        symbol="BNB/USDT",
        display_name="BNB / Tether",
        asset_class="CRYPTO",
        engine_key="crypto",
        engine_label="Freqtrade Squeeze + Orderflow",
        decimals=2,
        pip_size=0.1,
        contract_size=1.0,
        max_spread_pips=12.0,
    ),
    "XRP/USDT": InstrumentSpec(
        symbol="XRP/USDT",
        display_name="XRP / Tether",
        asset_class="CRYPTO",
        engine_key="crypto",
        engine_label="Freqtrade Squeeze + Orderflow",
        decimals=4,
        pip_size=0.0001,
        contract_size=1.0,
        max_spread_pips=15.0,
    ),
    "DOGE/USDT": InstrumentSpec(
        symbol="DOGE/USDT",
        display_name="Dogecoin / Tether",
        asset_class="CRYPTO",
        engine_key="crypto",
        engine_label="Freqtrade Squeeze + Orderflow",
        decimals=5,
        pip_size=0.00001,
        contract_size=1.0,
        max_spread_pips=15.0,
    ),
    # --- Gold & Commodities ---
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD",
        display_name="Gold Spot / USD",
        asset_class="COMMODITIES",
        engine_key="gold_smc",
        engine_label="Institutional SMC / ICT + Macro",
        decimals=2,
        pip_size=0.10,
        contract_size=100.0,
        max_spread_pips=4.5,
    ),
    "XAGUSD": InstrumentSpec(
        symbol="XAGUSD",
        display_name="Silver Spot / USD",
        asset_class="COMMODITIES",
        engine_key="gold_smc",
        engine_label="Institutional SMC / ICT + Macro",
        decimals=3,
        pip_size=0.01,
        contract_size=5000.0,
        max_spread_pips=4.0,
    ),
    # --- Forex Majors ---
    "EURUSD": InstrumentSpec(
        symbol="EURUSD",
        display_name="Euro / US Dollar",
        asset_class="FOREX",
        engine_key="forex_majors",
        engine_label="ORB + EMA Ribbon + ADX",
        decimals=5,
        pip_size=0.0001,
        contract_size=100000.0,
        max_spread_pips=1.8,
    ),
    "GBPUSD": InstrumentSpec(
        symbol="GBPUSD",
        display_name="British Pound / US Dollar",
        asset_class="FOREX",
        engine_key="forex_majors",
        engine_label="ORB + EMA Ribbon + ADX",
        decimals=5,
        pip_size=0.0001,
        contract_size=100000.0,
        max_spread_pips=2.2,
    ),
    "USDJPY": InstrumentSpec(
        symbol="USDJPY",
        display_name="US Dollar / Japanese Yen",
        asset_class="FOREX",
        engine_key="forex_majors",
        engine_label="ORB + EMA Ribbon + ADX",
        decimals=3,
        pip_size=0.01,
        contract_size=100000.0,
        max_spread_pips=2.0,
    ),
    "GBPJPY": InstrumentSpec(
        symbol="GBPJPY",
        display_name="British Pound / Japanese Yen",
        asset_class="FOREX",
        engine_key="forex_majors",
        engine_label="ORB + EMA Ribbon + ADX",
        decimals=3,
        pip_size=0.01,
        contract_size=100000.0,
        max_spread_pips=3.0,
    ),
    "AUDUSD": InstrumentSpec(
        symbol="AUDUSD",
        display_name="Australian Dollar / US Dollar",
        asset_class="FOREX",
        engine_key="forex_majors",
        engine_label="ORB + EMA Ribbon + ADX",
        decimals=5,
        pip_size=0.0001,
        contract_size=100000.0,
        max_spread_pips=1.8,
    ),
    "USDCAD": InstrumentSpec(
        symbol="USDCAD",
        display_name="US Dollar / Canadian Dollar",
        asset_class="FOREX",
        engine_key="forex_majors",
        engine_label="ORB + EMA Ribbon + ADX",
        decimals=5,
        pip_size=0.0001,
        contract_size=100000.0,
        max_spread_pips=2.0,
    ),
    "EURJPY": InstrumentSpec(
        symbol="EURJPY",
        display_name="Euro / Japanese Yen",
        asset_class="FOREX",
        engine_key="forex_majors",
        engine_label="ORB + EMA Ribbon + ADX",
        decimals=3,
        pip_size=0.01,
        contract_size=100000.0,
        max_spread_pips=2.4,
    ),
    # --- Indices (Canonical MT5 CFD 1.00 Lot = 1 contract, min_lot = 0.01, step = 0.01) ---
    "NAS100": InstrumentSpec(
        symbol="NAS100",
        display_name="Nasdaq 100 E-Mini",
        asset_class="INDICES",
        engine_key="gold_smc",
        engine_label="Institutional SMC / ICT + Macro",
        decimals=2,
        pip_size=1.0,
        contract_size=1.0,
        max_spread_pips=3.5,
    ),
    "US30": InstrumentSpec(
        symbol="US30",
        display_name="Dow Jones 30 Index",
        asset_class="INDICES",
        engine_key="gold_smc",
        engine_label="Institutional SMC / ICT + Macro",
        decimals=2,
        pip_size=1.0,
        contract_size=1.0,
        max_spread_pips=4.5,
    ),
}


TV_REFERENCE_MAP: dict[str, str] = {
    "BTC/USDT": "BINANCE:BTCUSDT",
    "ETH/USDT": "BINANCE:ETHUSDT",
    "SOL/USDT": "BINANCE:SOLUSDT",
    "BNB/USDT": "BINANCE:BNBUSDT",
    "XRP/USDT": "BINANCE:XRPUSDT",
    "DOGE/USDT": "BINANCE:DOGEUSDT",
    "XAUUSD": "OANDA:XAUUSD",
    "XAGUSD": "OANDA:XAGUSD",
    "EURUSD": "OANDA:EURUSD",
    "GBPUSD": "OANDA:GBPUSD",
    "USDJPY": "OANDA:USDJPY",
    "GBPJPY": "OANDA:GBPJPY",
    "AUDUSD": "OANDA:AUDUSD",
    "USDCAD": "OANDA:USDCAD",
    "EURJPY": "OANDA:EURJPY",
    "NAS100": "OANDA:NAS100USD",
    "US30": "OANDA:US30USD",
}


def get_instrument(symbol: str) -> InstrumentSpec:
    normalized = symbol.upper().replace("-", "/")
    if normalized in INSTRUMENTS:
        return INSTRUMENTS[normalized]
    # Support URL-friendly symbol like BTCUSDT
    for key, spec in INSTRUMENTS.items():
        if key.replace("/", "") == normalized:
            return spec
    raise KeyError(f"Unknown instrument: {symbol}")


for _sym, _spec in INSTRUMENTS.items():
    if not _spec.tv_symbol:
        _spec.tv_symbol = TV_REFERENCE_MAP.get(_sym, _sym)


def list_instruments() -> list[InstrumentSpec]:
    return list(INSTRUMENTS.values())
