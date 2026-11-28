"""Canonical multi-asset instrument specifications (17-Pair Core + 80-Pair Multi-Exchange Pool)."""

from __future__ import annotations

from typing import Any

from app.models import AssetClass, InstrumentSpec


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


# ============================================================================
# 80-PAIR MULTI-EXCHANGE UNIVERSE (`POOL_80_INSTRUMENTS` & ROUTING)
#   Group A: 50 Liquid Crypto (`BINANCE` + `OKX` + `BYBIT`)
#   Group B: 10 Commodities & Energy (`TRADFI` / `CFD`)
#   Group C: 10 Forex Majors & Liquid Crosses (`TRADFI` / `CFD`)
#   Group D: 10 Global Indices & Mega-Cap Equities (`TRADFI` / `CFD`)
# ============================================================================

_CRYPTO_50_DEFS: list[tuple[str, str, int, float]] = [
    ("BTC/USDT", "Bitcoin / Tether", 2, 1.0),
    ("ETH/USDT", "Ethereum / Tether", 2, 0.1),
    ("SOL/USDT", "Solana / Tether", 2, 0.01),
    ("BNB/USDT", "BNB / Tether", 2, 0.1),
    ("XRP/USDT", "XRP / Tether", 4, 0.0001),
    ("DOGE/USDT", "Dogecoin / Tether", 5, 0.00001),
    ("ADA/USDT", "Cardano / Tether", 4, 0.0001),
    ("AVAX/USDT", "Avalanche / Tether", 3, 0.01),
    ("TRX/USDT", "TRON / Tether", 5, 0.0001),
    ("TON/USDT", "Toncoin / Tether", 4, 0.001),
    ("LINK/USDT", "Chainlink / Tether", 3, 0.01),
    ("SUI/USDT", "Sui / Tether", 4, 0.0001),
    ("DOT/USDT", "Polkadot / Tether", 3, 0.001),
    ("NEAR/USDT", "NEAR Protocol / Tether", 3, 0.001),
    ("LTC/USDT", "Litecoin / Tether", 2, 0.01),
    ("APT/USDT", "Aptos / Tether", 3, 0.001),
    ("UNI/USDT", "Uniswap / Tether", 3, 0.001),
    ("ICP/USDT", "Internet Computer / Tether", 3, 0.001),
    ("PEPE/USDT", "Pepe / Tether", 8, 0.00000001),
    ("FET/USDT", "Artificial Superintelligence / Tether", 4, 0.0001),
    ("RENDER/USDT", "Render / Tether", 3, 0.001),
    ("ARB/USDT", "Arbitrum / Tether", 4, 0.0001),
    ("OP/USDT", "Optimism / Tether", 4, 0.0001),
    ("INJ/USDT", "Injective / Tether", 3, 0.001),
    ("TIA/USDT", "Celestia / Tether", 3, 0.001),
    ("SEI/USDT", "Sei / Tether", 4, 0.0001),
    ("HBAR/USDT", "Hedera / Tether", 5, 0.00001),
    ("FIL/USDT", "Filecoin / Tether", 3, 0.001),
    ("ATOM/USDT", "Cosmos / Tether", 3, 0.001),
    ("STX/USDT", "Stacks / Tether", 4, 0.0001),
    ("IMX/USDT", "Immutable / Tether", 4, 0.0001),
    ("AAVE/USDT", "Aave / Tether", 2, 0.01),
    ("MKR/USDT", "Maker / Tether", 2, 0.1),
    ("WIF/USDT", "dogwifhat / Tether", 4, 0.0001),
    ("BONK/USDT", "Bonk / Tether", 8, 0.00000001),
    ("FLOKI/USDT", "FLOKI / Tether", 7, 0.0000001),
    ("AR/USDT", "Arweave / Tether", 3, 0.001),
    ("GRT/USDT", "The Graph / Tether", 5, 0.00001),
    ("THETA/USDT", "Theta Network / Tether", 4, 0.0001),
    ("RUNE/USDT", "THORChain / Tether", 3, 0.001),
    ("PENDLE/USDT", "Pendle / Tether", 4, 0.0001),
    ("JUP/USDT", "Jupiter / Tether", 4, 0.0001),
    ("ONDO/USDT", "Ondo / Tether", 4, 0.0001),
    ("ENA/USDT", "Ethena / Tether", 4, 0.0001),
    ("WLD/USDT", "Worldcoin / Tether", 4, 0.0001),
    ("PYTH/USDT", "Pyth Network / Tether", 4, 0.0001),
    ("JTO/USDT", "Jito / Tether", 4, 0.0001),
    ("GALA/USDT", "GALA / Tether", 5, 0.00001),
    ("SAND/USDT", "The Sandbox / Tether", 4, 0.0001),
    ("ALGO/USDT", "Algorand / Tether", 4, 0.0001),
]

_COMMODITIES_10_DEFS: list[tuple[str, str, int, float, float, float, str, str]] = [
    ("XAUUSD", "Altın Spot / USD", 2, 0.10, 100.0, 4.5, "GC=F", "OANDA:XAUUSD"),
    ("XAGUSD", "Gümüş Spot / USD", 3, 0.01, 5000.0, 4.0, "SI=F", "OANDA:XAGUSD"),
    ("XPTUSD", "Platin Spot / USD", 2, 0.10, 50.0, 5.5, "PL=F", "OANDA:XPTUSD"),
    ("XPDUSD", "Paladyum Spot / USD", 2, 0.10, 100.0, 8.0, "PA=F", "OANDA:XPDUSD"),
    ("WTI", "ABD Ham Petrol (WTI)", 2, 0.01, 1000.0, 4.0, "CL=F", "TVC:USOIL"),
    ("BRENT", "Brent Ham Petrol", 2, 0.01, 1000.0, 4.0, "BZ=F", "TVC:UKOIL"),
    ("NATGAS", "Doğalgaz (Henry Hub)", 3, 0.001, 10000.0, 6.0, "NG=F", "TVC:NG1!"),
    ("COPPER", "Bakır Vadeli / USD", 4, 0.0005, 25000.0, 5.0, "HG=F", "COMEX:HG1!"),
    ("CORN", "Mısır Vadeli", 2, 0.25, 50.0, 4.5, "ZC=F", "CBOT:ZC1!"),
    ("WHEAT", "Buğday Vadeli", 2, 0.25, 50.0, 4.5, "ZW=F", "CBOT:ZW1!"),
]

_FOREX_10_DEFS: list[tuple[str, str, int, float, float, str]] = [
    ("EURUSD", "Euro / ABD Doları", 5, 0.0001, 1.8, "EURUSD=X"),
    ("GBPUSD", "İngiliz Sterlini / ABD Doları", 5, 0.0001, 2.2, "GBPUSD=X"),
    ("USDJPY", "ABD Doları / Japon Yeni", 3, 0.01, 2.0, "JPY=X"),
    ("USDCHF", "ABD Doları / İsviçre Frangı", 5, 0.0001, 2.0, "CHF=X"),
    ("AUDUSD", "Avustralya Doları / ABD Doları", 5, 0.0001, 1.8, "AUDUSD=X"),
    ("USDCAD", "ABD Doları / Kanada Doları", 5, 0.0001, 2.0, "CAD=X"),
    ("NZDUSD", "Yeni Zelanda Doları / ABD Doları", 5, 0.0001, 2.2, "NZDUSD=X"),
    ("GBPJPY", "İngiliz Sterlini / Japon Yeni", 3, 0.01, 3.0, "GBPJPY=X"),
    ("EURJPY", "Euro / Japon Yeni", 3, 0.01, 2.4, "EURJPY=X"),
    ("EURGBP", "Euro / İngiliz Sterlini", 5, 0.0001, 2.0, "EURGBP=X"),
]

_INDICES_EQUITIES_10_DEFS: list[tuple[str, str, int, float, float, str, str, str]] = [
    ("NAS100", "Nasdaq 100 E-Mini", 2, 1.0, 3.5, "^NDX", "OANDA:NAS100USD", "INDEX"),
    ("SPX500", "S&P 500 Endeksi", 2, 0.25, 2.5, "^GSPC", "OANDA:SPX500USD", "INDEX"),
    ("US30", "Dow Jones 30 Endeksi", 2, 1.0, 4.5, "^DJI", "OANDA:US30USD", "INDEX"),
    ("DE40", "Almanya DAX 40 Endeksi", 2, 1.0, 3.5, "^GDAXI", "OANDA:DE30EUR", "INDEX"),
    ("UK100", "İngiltere FTSE 100 Endeksi", 2, 1.0, 3.5, "^FTSE", "OANDA:UK100GBP", "INDEX"),
    ("JP225", "Japonya Nikkei 225 Endeksi", 2, 5.0, 8.0, "^N225", "OANDA:JP225USD", "INDEX"),
    ("NVDA", "NVIDIA Corp. (NASDAQ)", 2, 0.01, 3.0, "NVDA", "NASDAQ:NVDA", "EQUITY"),
    ("AAPL", "Apple Inc. (NASDAQ)", 2, 0.01, 2.5, "AAPL", "NASDAQ:AAPL", "EQUITY"),
    ("TSLA", "Tesla Inc. (NASDAQ)", 2, 0.01, 3.5, "TSLA", "NASDAQ:TSLA", "EQUITY"),
    ("MSFT", "Microsoft Corp. (NASDAQ)", 2, 0.01, 2.5, "MSFT", "NASDAQ:MSFT", "EQUITY"),
]

# Bybit linear perpetuals quote meme micro-tokens with 1000x contract multiplier
_BYBIT_LINEAR_OVERRIDES: dict[str, tuple[str, float]] = {
    "PEPE/USDT": ("1000PEPEUSDT", 1000.0),
    "BONK/USDT": ("1000BONKUSDT", 1000.0),
    "FLOKI/USDT": ("1000FLOKIUSDT", 1000.0),
}

POOL_80_INSTRUMENTS: dict[str, InstrumentSpec] = {}
POOL_80_EXCHANGE_ROUTING: dict[str, dict[str, Any]] = {}

for _sym, _name, _dec, _pip in _CRYPTO_50_DEFS:
    _base = _sym.split("/")[0]
    _bin_sym = f"{_base}USDT"
    _byb_sym, _byb_mult = _BYBIT_LINEAR_OVERRIDES.get(_sym, (_bin_sym, 1.0))
    _spec = INSTRUMENTS.get(_sym) or InstrumentSpec(
        symbol=_sym,
        display_name=_name,
        asset_class="CRYPTO",
        engine_key="crypto",
        engine_label="Freqtrade Squeeze + Orderflow",
        decimals=_dec,
        pip_size=_pip,
        contract_size=1.0,
        max_spread_pips=18.0,
        tv_symbol=f"BINANCE:{_bin_sym}",
    )
    if not _spec.tv_symbol:
        _spec.tv_symbol = f"BINANCE:{_bin_sym}"
    POOL_80_INSTRUMENTS[_sym] = _spec
    POOL_80_EXCHANGE_ROUTING[_sym] = {
        "symbol": _sym,
        "pool_group": "CRYPTO_50",
        "sub_class": "CRYPTO",
        "venues": ["BINANCE", "OKX", "BYBIT"],
        "binance_symbol": _bin_sym,
        "okx_inst_id": f"{_base}-USDT-SWAP",
        "okx_spot_id": f"{_base}-USDT",
        "bybit_symbol": _byb_sym,
        "bybit_divisor": _byb_mult,
        "yahoo_symbol": f"{_base}-USD",
        "tv_symbol": f"BINANCE:{_bin_sym}",
    }

for _sym, _name, _dec, _pip, _csize, _mspread, _yahoo, _tv in _COMMODITIES_10_DEFS:
    _spec = INSTRUMENTS.get(_sym) or InstrumentSpec(
        symbol=_sym,
        display_name=_name,
        asset_class="COMMODITIES",
        engine_key="gold_smc",
        engine_label="Institutional SMC / ICT + Macro",
        decimals=_dec,
        pip_size=_pip,
        contract_size=_csize,
        max_spread_pips=_mspread,
        tv_symbol=_tv,
    )
    if not _spec.tv_symbol:
        _spec.tv_symbol = _tv
    POOL_80_INSTRUMENTS[_sym] = _spec
    POOL_80_EXCHANGE_ROUTING[_sym] = {
        "symbol": _sym,
        "pool_group": "COMMODITIES_10",
        "sub_class": "COMMODITIES",
        "venues": ["TRADFI"],
        "yahoo_symbol": _yahoo,
        "tv_symbol": _tv,
    }

for _sym, _name, _dec, _pip, _mspread, _yahoo in _FOREX_10_DEFS:
    _tv = f"OANDA:{_sym}"
    _spec = INSTRUMENTS.get(_sym) or InstrumentSpec(
        symbol=_sym,
        display_name=_name,
        asset_class="FOREX",
        engine_key="forex_majors",
        engine_label="ORB + EMA Ribbon + ADX",
        decimals=_dec,
        pip_size=_pip,
        contract_size=100000.0,
        max_spread_pips=_mspread,
        tv_symbol=_tv,
    )
    if not _spec.tv_symbol:
        _spec.tv_symbol = _tv
    POOL_80_INSTRUMENTS[_sym] = _spec
    POOL_80_EXCHANGE_ROUTING[_sym] = {
        "symbol": _sym,
        "pool_group": "FOREX_10",
        "sub_class": "FOREX",
        "venues": ["TRADFI"],
        "yahoo_symbol": _yahoo,
        "tv_symbol": _tv,
    }

for _sym, _name, _dec, _pip, _mspread, _yahoo, _tv, _sub in _INDICES_EQUITIES_10_DEFS:
    _spec = INSTRUMENTS.get(_sym) or InstrumentSpec(
        symbol=_sym,
        display_name=_name,
        asset_class="INDICES",
        engine_key="gold_smc",
        engine_label="Institutional SMC / ICT + Macro",
        decimals=_dec,
        pip_size=_pip,
        contract_size=1.0,
        max_spread_pips=_mspread,
        tv_symbol=_tv,
    )
    if not _spec.tv_symbol:
        _spec.tv_symbol = _tv
    POOL_80_INSTRUMENTS[_sym] = _spec
    POOL_80_EXCHANGE_ROUTING[_sym] = {
        "symbol": _sym,
        "pool_group": "INDICES_EQUITIES_10",
        "sub_class": _sub,
        "venues": ["TRADFI"],
        "yahoo_symbol": _yahoo,
        "tv_symbol": _tv,
    }

for _sym, _spec in INSTRUMENTS.items():
    if not _spec.tv_symbol:
        _spec.tv_symbol = TV_REFERENCE_MAP.get(_sym, _sym)


def get_instrument(symbol: str) -> InstrumentSpec:
    normalized = (symbol or "").strip().upper().replace("-", "/")
    if normalized in INSTRUMENTS:
        return INSTRUMENTS[normalized]
    if normalized in POOL_80_INSTRUMENTS:
        return POOL_80_INSTRUMENTS[normalized]
    for key, spec in INSTRUMENTS.items():
        if key.replace("/", "") == normalized:
            return spec
    for key, spec in POOL_80_INSTRUMENTS.items():
        if key.replace("/", "") == normalized:
            return spec
    raise KeyError(f"Bilinmeyen parite: {symbol}")


def get_pool_routing(symbol: str) -> dict[str, Any]:
    spec = get_instrument(symbol)
    return dict(
        POOL_80_EXCHANGE_ROUTING.get(
            spec.symbol,
            {
                "symbol": spec.symbol,
                "pool_group": "CRYPTO_50" if spec.asset_class == "CRYPTO" else "TRADFI",
                "sub_class": spec.asset_class,
                "venues": ["BINANCE", "OKX", "BYBIT"] if spec.asset_class == "CRYPTO" else ["TRADFI"],
                "tv_symbol": spec.tv_symbol or spec.symbol,
            },
        )
    )


def list_instruments() -> list[InstrumentSpec]:
    return list(INSTRUMENTS.values())


def list_pool_80_instruments() -> list[InstrumentSpec]:
    return list(POOL_80_INSTRUMENTS.values())
