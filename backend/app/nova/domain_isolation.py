"""
NOVA V12 — strict domain isolation between Gold (XAUUSD) and Crypto.

Gold and crypto have different market physics (volume feeds, liquidity schedule, spread, wick behaviour), so every
learning store, every timeframe-wide adaptive weight and every calibration pool is keyed by a *learning namespace*:

    XAUUSD               -> gold_xauusd_brain        (GoldDedicatedEngine)
    BTC/USDT             -> crypto_btc_leader_brain  (CryptoDedicatedEngine)
    ETH, SOL, BNB, ...   -> crypto_major_l1_brain
    XRP, DOGE            -> crypto_high_beta_brain
    XAGUSD               -> metals_xagusd_brain
    FX / indices         -> forex_<pair>_brain / index_<symbol>_brain

A trade of one namespace never updates a weight, a gate or a brain of another one.
"""

from __future__ import annotations

GOLD_SYMBOL = "XAUUSD"
GOLD_NAMESPACE = "gold_xauusd_brain"
GOLD_ENGINE = "GoldDedicatedEngine"
CRYPTO_ENGINE = "CryptoDedicatedEngine"
MACRO_ENGINE = "MacroDedicatedEngine"
INDEX_SYMBOLS = frozenset({"NAS100", "US30", "SPX500", "US500", "GER40", "DE40", "UK100", "JP225"})

DOMAIN_LABEL_TR = {
    "GOLD": "Altın (XAUUSD) Özel Motoru",
    "CRYPTO": "Kripto Özel Motoru",
    "METAL": "Gümüş Özel Motoru",
    "FOREX": "Forex Özel Motoru",
    "INDEX": "Endeks Özel Motoru",
}


def _crypto_cluster(sym: str) -> str:
    from app.nova.self_healing import CRYPTO_CLUSTERS

    for key, members in CRYPTO_CLUSTERS.items():
        if sym in members:
            return key
    return "CRYPTO_HIGH_BETA"


def is_crypto_symbol(symbol: str, asset_class: str = "") -> bool:
    sym = str(symbol or "").upper()
    return str(asset_class or "").upper() == "CRYPTO" or sym.endswith(("/USDT", "/USDC"))


def asset_domain(symbol: str, asset_class: str = "") -> str:
    sym = str(symbol or "").upper()
    if sym == GOLD_SYMBOL:
        return "GOLD"
    if is_crypto_symbol(sym, asset_class):
        return "CRYPTO"
    if sym == "XAGUSD":
        return "METAL"
    if sym in INDEX_SYMBOLS or str(asset_class or "").upper() in ("INDEX", "INDICES"):
        return "INDEX"
    return "FOREX"


def domain_engine(symbol: str, asset_class: str = "") -> str:
    d = asset_domain(symbol, asset_class)
    return GOLD_ENGINE if d == "GOLD" else CRYPTO_ENGINE if d == "CRYPTO" else MACRO_ENGINE


def learning_namespace(symbol: str, asset_class: str = "") -> str:
    sym = str(symbol or "").upper()
    d = asset_domain(sym, asset_class)
    if d == "GOLD":
        return GOLD_NAMESPACE
    if d == "CRYPTO":
        return f"crypto_{_crypto_cluster(sym).removeprefix('CRYPTO_').lower()}_brain"
    slug = "".join(ch for ch in sym.lower() if ch.isalnum()) or "unknown"
    return {"METAL": f"metals_{slug}_brain", "INDEX": f"index_{slug}_brain"}.get(d, f"forex_{slug}_brain")


def namespace_for_asset_group(asset_group: str) -> str:
    """Legacy asset-group slots (`GOLD_METALS|5m`, `CRYPTO|1h`, ...) map to the namespace of their lead market."""
    g = str(asset_group or "").upper()
    if g == "GOLD_METALS":
        return GOLD_NAMESPACE
    if g == "CRYPTO":
        return learning_namespace("BTC/USDT", "CRYPTO")
    return learning_namespace("EURUSD", "FOREX")
