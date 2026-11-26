"""Shared primitives for real market-data providers."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Optional


class FeedUnavailableError(ValueError):
    """Raised when no real market data exists for a symbol. Callers must never substitute fake data."""


TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}
MIN_HISTORY_BARS = 60


@dataclass
class Quote:
    symbol: str
    price: float
    bid: Optional[float]
    ask: Optional[float]
    change_pct: Optional[float]
    volume_24h: Optional[float]
    quote_ts: float  # exchange timestamp of the price (seconds)
    received_ts: float  # local receive time
    provider: str  # "binance" | "mt5" | "spot" | "yahoo"
    provider_label: str  # e.g. "BINANCE WS", "SWISSQUOTE SPOT", "XM MT5", "YFINANCE"
    provider_symbol: str
    spread_estimated: bool = False
    is_fallback: bool = False
    is_spot: bool = True


@dataclass
class ProviderHealth:
    key: str
    label: str
    enabled: bool = True
    connected: bool = False
    last_ok_ts: float = 0.0
    last_error: str = ""
    detail: str = ""

    def mark_ok(self, detail: str | None = None) -> None:
        self.connected = True
        self.last_ok_ts = time.time()
        if detail is not None:
            self.detail = detail

    def mark_error(self, error: str) -> None:
        self.last_error = error[:240]

    def mark_down(self, error: str) -> None:
        self.connected = False
        self.mark_error(error)

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "enabled": self.enabled,
            "connected": self.connected,
            "last_ok_age_sec": round(time.time() - self.last_ok_ts, 1) if self.last_ok_ts else None,
            "last_error": self.last_error,
            "detail": self.detail,
        }


def aggregate_bars(bars: list[dict[str, Any]], step_sec: int) -> list[dict[str, Any]]:
    """Aggregate real lower-timeframe OHLCV bars into UTC-aligned higher-timeframe bars."""
    out: list[dict[str, Any]] = []
    for b in bars:
        bucket = (int(b["time"]) // step_sec) * step_sec
        if out and out[-1]["time"] == bucket:
            cur = out[-1]
            cur["high"] = max(cur["high"], b["high"])
            cur["low"] = min(cur["low"], b["low"])
            cur["close"] = b["close"]
            cur["volume"] = cur["volume"] + b["volume"]
        else:
            out.append(
                {
                    "time": bucket,
                    "open": b["open"],
                    "high": b["high"],
                    "low": b["low"],
                    "close": b["close"],
                    "volume": b["volume"],
                }
            )
    return out
