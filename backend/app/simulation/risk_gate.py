"""
Deterministic risk gate for the autonomous test trader. It runs before every automatic entry (HARMAN, Supertrend)
and nothing else can override it: not the vote, not Fable, not a research agent. Pure function, so every rule is
unit-tested.

Rules (limits come from the test-workspace config; defaults in DEFAULTS):
  1. manual suspension         - `risk_suspended` set by the owner (kill switch) blocks every new entry
  2. daily loss limit          - realised loss of automatic trades closed today (UTC) >= X % of the starting balance
  3. drawdown suspension       - realised equity is >= Y % below its peak: entries stop until the owner resets
                                 (`risk_peak_reset_at`), so a bad streak cannot dig the hole deeper on its own
  4. correlated exposure       - at most N open crypto positions in the same direction (crypto moves together)
  5. duplicate signal          - the same signal (pair + signal time) is never opened twice, also after a restart
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Optional

DEFAULTS = {"risk_max_daily_loss_pct": 5.0, "risk_max_drawdown_pct": 25.0, "risk_max_same_side_crypto": 3}
AUTO_SOURCES = ("AI_TRADER", "AUTO_PRO", "AUTO_PERSONAL")


def _ts(iso: Any) -> Optional[float]:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def realised_drawdown(closed: Iterable[dict[str, Any]], reset_at: Optional[float] = None) -> tuple[float, float]:
    """(drawdown from the realised-PnL peak, current realised PnL) over automatic trades closed after reset_at."""
    rows = sorted(
        ((t, _ts(t.get("closed_at")) or 0.0) for t in closed if str(t.get("strategy_source") or "") in AUTO_SOURCES),
        key=lambda z: z[1],
    )
    cum = peak = 0.0
    for t, ts in rows:
        if reset_at and ts < reset_at:
            continue
        cum += float(t.get("realized_pnl") or 0.0)
        peak = max(peak, cum)
    return peak - cum, cum


def daily_realised(closed: Iterable[dict[str, Any]], now_ts: float) -> float:
    day0 = (int(now_ts) // 86400) * 86400
    return sum(
        float(t.get("realized_pnl") or 0.0)
        for t in closed
        if str(t.get("strategy_source") or "") in AUTO_SOURCES and (_ts(t.get("closed_at")) or 0.0) >= day0
    )


def check(
    cfg: dict[str, Any],
    *,
    symbol: str,
    direction: str,
    asset_class: str,
    signal_known_ts: Optional[int],
    open_trades: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    now_ts: float,
) -> tuple[bool, str]:
    """(allowed, reason_tr). reason_tr names the rule that blocked the entry."""
    lim = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    start = max(1.0, float(cfg.get("starting_balance_usd") or 100.0))
    if cfg.get("risk_suspended"):
        return False, "Risk kalkanı: otonom girişler sahibi tarafından askıya alındı (acil durdurma)."
    day = daily_realised(closed_trades, now_ts)
    if day <= -float(lim["risk_max_daily_loss_pct"]) / 100.0 * start:
        return False, f"Risk kalkanı: bugünkü kayıp {day:.2f}$ günlük sınıra (%{float(lim['risk_max_daily_loss_pct']):.0f}) ulaştı; yarın yeniden açılır."
    dd, _ = realised_drawdown(closed_trades, _ts(cfg.get("risk_peak_reset_at")))
    if dd >= float(lim["risk_max_drawdown_pct"]) / 100.0 * start:
        return False, (f"Risk kalkanı: gerçekleşen düşüş {dd:.2f}$ (%{100 * dd / start:.0f}) sınırı aştı; "
                       "otonom girişler sahibi sıfırlayana kadar durdu.")
    if asset_class == "CRYPTO":
        same = sum(1 for t in open_trades if str(t.get("direction")) == direction and "/USDT" in str(t.get("symbol")))
        if same >= int(lim["risk_max_same_side_crypto"]):
            return False, f"Risk kalkanı: aynı yönde {same} kripto pozisyonu açık (sınır {int(lim['risk_max_same_side_crypto'])}); kriptolar birlikte hareket eder."
    if signal_known_ts is not None:
        for t in list(open_trades) + list(closed_trades):
            ctx = t.get("entry_context") if isinstance(t.get("entry_context"), dict) else {}
            if str(t.get("symbol")) == symbol and int(ctx.get("signal_known_ts") or -1) == int(signal_known_ts):
                return False, "Risk kalkanı: bu sinyal daha önce açıldı (tekrar engellendi)."
    return True, ""


def status(cfg: dict[str, Any], open_trades: list[dict[str, Any]], closed_trades: list[dict[str, Any]], now_ts: float) -> dict[str, Any]:
    """Current state of every limit, for the dashboard."""
    start = max(1.0, float(cfg.get("starting_balance_usd") or 100.0))
    dd, cum = realised_drawdown(closed_trades, _ts(cfg.get("risk_peak_reset_at")))
    lim = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    return {
        "suspended": bool(cfg.get("risk_suspended")),
        "daily_realised_usd": round(daily_realised(closed_trades, now_ts), 2),
        "daily_limit_usd": round(-float(lim["risk_max_daily_loss_pct"]) / 100.0 * start, 2),
        "drawdown_usd": round(dd, 2),
        "drawdown_limit_usd": round(float(lim["risk_max_drawdown_pct"]) / 100.0 * start, 2),
        "realised_since_reset_usd": round(cum, 2),
        "open_long_crypto": sum(1 for t in open_trades if t.get("direction") == "BUY" and "/USDT" in str(t.get("symbol"))),
        "open_short_crypto": sum(1 for t in open_trades if t.get("direction") == "SELL" and "/USDT" in str(t.get("symbol"))),
        "max_same_side_crypto": int(lim["risk_max_same_side_crypto"]),
    }
