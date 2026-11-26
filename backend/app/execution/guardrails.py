"""Pre-trade execution risk guardrails and position sizing calculator."""

from __future__ import annotations

from app.market.instruments import get_instrument
from app.models import GuardrailsConfig, TradePosition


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
