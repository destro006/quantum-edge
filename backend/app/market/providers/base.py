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

CANONICAL_TIMEFRAMES: tuple[str, ...] = ("1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d")

ALL_TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "10m": 600,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}

TIMEFRAME_ALIASES: dict[str, str] = {
    "1m": "1m",
    "1dk": "1m",
    "5m": "5m",
    "5dk": "5m",
    "10m": "10m",
    "10dk": "10m",
    "15m": "15m",
    "15dk": "15m",
    "30m": "30m",
    "30dk": "30m",
    "1h": "1h",
    "1sa": "1h",
    "1s": "1h",
    "60m": "1h",
    "4h": "4h",
    "4sa": "4h",
    "4s": "4h",
    "240m": "4h",
    "1d": "1d",
    "1gün": "1d",
    "1gun": "1d",
    "1g": "1d",
    "24h": "1d",
}

MIN_HISTORY_BARS = 60


def normalize_timeframe(tf: str | None, default: str = "15m") -> str:
    """Normalize canonical (`1m..1d`) and Turkish (`1dk..1gün`) timeframe strings."""
    if not tf:
        return default
    key = str(tf).strip().lower()
    if key in CANONICAL_TIMEFRAMES:
        return key
    return TIMEFRAME_ALIASES.get(key, default)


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
    if not bars or step_sec <= 0:
        return []
    dedup: dict[int, dict[str, Any]] = {}
    for b in bars:
        ts = int(b["time"])
        dedup[ts] = b
    out: list[dict[str, Any]] = []
    for ts in sorted(dedup):
        b = dedup[ts]
        bucket = (ts // step_sec) * step_sec
        is_synth = bool(b.get("synthetic"))
        tb_val = b.get("taker_buy_vol")
        if out and out[-1]["time"] == bucket:
            cur = out[-1]
            cur["high"] = max(float(cur["high"]), float(b["high"]))
            cur["low"] = min(float(cur["low"]), float(b["low"]))
            cur["close"] = float(b["close"])
            cur["volume"] = float(cur["volume"]) + float(b.get("volume", 0.0) or 0.0)
            if tb_val is not None and cur.get("taker_buy_vol") is not None:
                cur["taker_buy_vol"] = float(cur["taker_buy_vol"]) + float(tb_val)
            if is_synth:
                cur["synthetic"] = True
        else:
            item: dict[str, Any] = {
                "time": bucket,
                "open": float(b["open"]),
                "high": float(b["high"]),
                "low": float(b["low"]),
                "close": float(b["close"]),
                "volume": float(b.get("volume", 0.0) or 0.0),
            }
            if tb_val is not None:
                item["taker_buy_vol"] = float(tb_val)
            if is_synth:
                item["synthetic"] = True
            out.append(item)
    return out


def resample_5m_to_10m(bars_5m: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically resample real `5m` OHLCV candles into strict 600s UTC `10m` buckets (`synthetic=False`)."""
    return aggregate_bars(bars_5m, 600)
