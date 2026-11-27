"""Pre-trade execution risk guardrails and position sizing calculator."""

from __future__ import annotations

from typing import Any

from app.market.instruments import get_instrument
from app.models import GuardrailsConfig, TradePosition

# --- Upgrade 6: Currency-cluster & crypto-beta correlation exposure shield ---
CORRELATION_SHIELD_REASON_TR = "Korelasyon Kalkanı: Aynı yönde maks. 2 ilişkili USD/Kripto pozisyonu açık"
CORRELATION_SHIELD_REASON_EN = "Correlation Shield: max. 2 correlated same-side USD/Crypto positions already open"

_CRYPTO_BASES = ("BTC", "ETH", "SOL", "BNB", "XRP", "DOGE")
_SYMBOL_SEPARATORS = ("/", "-", "_", " ", ".")


def _pos_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _norm_direction(direction: Any) -> str | None:
    raw = getattr(direction, "value", direction)
    if raw is None:
        return None
    d = str(raw).strip().upper()
    if d in ("BUY", "LONG"):
        return "BUY"
    if d in ("SELL", "SHORT"):
        return "SELL"
    return None


def _compact_symbol(symbol: Any) -> str:
    s = str(symbol or "").strip().upper()
    for sep in _SYMBOL_SEPARATORS:
        s = s.replace(sep, "")
    return s


def _classify_symbol(symbol: Any) -> tuple[str | None, str]:
    """Return (asset_class, compact_symbol) using the instrument registry with a robust fallback."""
    compact = _compact_symbol(symbol)
    if not compact:
        return None, compact
    for candidate in (str(symbol or "").strip(), compact):
        try:
            spec = get_instrument(candidate)
            return spec.asset_class, spec.symbol.replace("/", "")
        except (KeyError, AttributeError):
            continue
    if compact.startswith(_CRYPTO_BASES):
        return "CRYPTO", compact
    if compact.startswith(("XAU", "XAG")):
        return "COMMODITIES", compact
    if len(compact) == 6 and compact.isalpha():
        return "FOREX", compact
    return None, compact


def usd_exposure_sign(symbol: Any, direction: Any) -> int:
    """Net USD directional exposure of an FX/metal trade: +1 long USD, -1 short USD, 0 none.

    For BASE/QUOTE, BUY = long BASE / short QUOTE.
    """
    d = _norm_direction(direction)
    if d is None:
        return 0
    asset_class, compact = _classify_symbol(symbol)
    if asset_class not in ("FOREX", "COMMODITIES") or len(compact) < 6:
        return 0
    base, quote = compact[:3], compact[3:6]
    if base == "USD" and quote != "USD":
        sign = 1
    elif quote == "USD" and base != "USD":
        sign = -1
    else:
        return 0
    return sign if d == "BUY" else -sign


def _is_open(pos: Any) -> bool:
    status = _pos_attr(pos, "status", None)
    status = getattr(status, "value", status)
    return status is None or str(status).strip().upper() == "OPEN"


def check_correlation_cluster_guard(
    symbol: Any,
    direction: Any,
    open_positions: list[Any] | None,
    max_cluster_exposure: int = 2,
) -> tuple[bool, str | None]:
    """Block a new trade that would stack > max_cluster_exposure correlated positions per account.

    - FX & Metals: same net USD sign (+1 long USD / -1 short USD).
    - Crypto beta (any CRYPTO asset class): same direction.
    - Indices / non-USD crosses: never blocked here.
    """
    if max_cluster_exposure is None or int(max_cluster_exposure) <= 0:
        return True, None
    cap = int(max_cluster_exposure)
    d = _norm_direction(direction)
    if d is None:
        return True, None
    asset_class, _ = _classify_symbol(symbol)
    positions = [p for p in (open_positions or []) if _is_open(p)]

    if asset_class == "CRYPTO":
        same_side = 0
        for p in positions:
            p_class, _ = _classify_symbol(_pos_attr(p, "symbol"))
            if p_class == "CRYPTO" and _norm_direction(_pos_attr(p, "direction")) == d:
                same_side += 1
        if same_side >= cap:
            return False, CORRELATION_SHIELD_REASON_TR
        return True, None

    new_sign = usd_exposure_sign(symbol, d)
    if new_sign == 0:
        return True, None
    same_sign = sum(
        1
        for p in positions
        if usd_exposure_sign(_pos_attr(p, "symbol"), _pos_attr(p, "direction")) == new_sign
    )
    if same_sign >= cap:
        return False, CORRELATION_SHIELD_REASON_TR
    return True, None


def check_pretrade_guardrails(
    guardrails: GuardrailsConfig,
    open_positions: list[TradePosition],
    equity: float,
    starting_equity: float,
    daily_pnl: float,
    news_guard_active: bool,
    confidence: int | None = None,
    is_auto: bool = False,
    locale: str = "tr",
    symbol: str | None = None,
    direction: str | None = None,
    max_cluster_exposure: int = 2,
) -> tuple[bool, str | None]:
    is_tr = (locale or "tr").lower().startswith("tr")
    if guardrails.kill_switch_active:
        return (
            False,
            "Acil Durdur (Kill Switch) AKTİF — tüm emirler durduruldu."
            if is_tr
            else "Master Kill Switch is ACTIVE — all executions halted.",
        )

    if is_auto and not guardrails.auto_execute_enabled:
        return (
            False,
            "Oto-İşlem şu anda kapalı." if is_tr else "Auto-execution is currently disabled.",
        )

    if is_auto and confidence is not None and confidence < guardrails.min_confidence_exec:
        return (
            False,
            (
                f"Güven skoru (%{confidence}) minimum işlem eşiğinin (%{guardrails.min_confidence_exec}) altında."
                if is_tr
                else f"Confidence {confidence}% below execution threshold {guardrails.min_confidence_exec}%."
            ),
        )

    # Unlimited by default (None or <= 0); enforce only if user explicitly sets a positive custom cap
    custom_cap = guardrails.max_open_positions
    if custom_cap is not None and custom_cap > 0 and len(open_positions) >= custom_cap:
        return (
            False,
            (
                f"Özel açık pozisyon sınırı ({custom_cap}) doldu."
                if is_tr
                else f"Custom open positions cap ({custom_cap}) reached."
            ),
        )

    drawdown_pct = max(0.0, -daily_pnl / max(starting_equity, 1.0) * 100.0)
    if drawdown_pct >= guardrails.max_daily_drawdown_pct:
        return (
            False,
            (
                f"Günlük düşüş (%{drawdown_pct:.2f}) maksimum limite (%{guardrails.max_daily_drawdown_pct:.2f}) ulaştı — işlemler kilitlendi."
                if is_tr
                else f"Daily drawdown {drawdown_pct:.2f}% hit max cap {guardrails.max_daily_drawdown_pct:.2f}%."
            ),
        )

    if guardrails.news_guard_block and news_guard_active:
        return (
            False,
            "Yüksek Etkili Haber Kalkanı aktif — yeni işlem engellendi."
            if is_tr
            else "High-Impact Red-Folder News Guard is active.",
        )

    if equity <= 0:
        return (
            False,
            "Hesap bakiyesi yetersiz." if is_tr else "Account equity depleted.",
        )

    if symbol and direction:
        corr_ok, _corr_reason = check_correlation_cluster_guard(
            symbol, direction, open_positions, max_cluster_exposure=max_cluster_exposure
        )
        if not corr_ok:
            return False, (CORRELATION_SHIELD_REASON_TR if is_tr else CORRELATION_SHIELD_REASON_EN)

    return True, None


def calculate_position_size(
    symbol: str,
    equity: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
) -> float:
    """Compute risk-calibrated units/lots from account equity and SL distance."""
    spec = get_instrument(symbol)
    risk_usd = equity * (risk_pct / 100.0)
    sl_dist = max(abs(entry_price - stop_loss), spec.pip_size)

    if spec.asset_class == "CRYPTO":
        qty = risk_usd / sl_dist
        return round(max(0.001, qty), 4)

    # Forex / Metals: convert to standard lots cleanly
    if spec.symbol.endswith("JPY"):
        pip_value_per_lot = (spec.pip_size / max(entry_price, 1.0)) * spec.contract_size
    else:
        pip_value_per_lot = spec.pip_size * spec.contract_size

    sl_pips = max(1.0, sl_dist / spec.pip_size)
    lots = risk_usd / max(sl_pips * pip_value_per_lot, 1e-6)
    return round(max(0.01, min(10.0, lots)), 2)
