"""Realistic Exchange Cost, Spread, Slippage, Killzone & Live Slippage Auditor."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any

from app.models import InstrumentSpec


@dataclass
class CostModelSettings:
    crypto_roundtrip_fee_pct: float = 0.08
    crypto_slippage_pct: float = 0.025
    gold_spread_usd: float = 0.35
    fx_spread_pips: float = 1.1
    funding_rate_8h_pct: float = 0.01
    fee_erosion_max_ratio: float = 0.15


@dataclass
class CostBreakdown:
    fee_px: float
    spread_px: float
    slippage_px: float
    funding_px: float
    total_cost_px: float
    total_cost_pct: float
    tp1_dist_px: float
    cost_to_tp1_ratio: float
    cost_in_r: float
    veto_fee_erosion: bool


@dataclass
class KillzoneInfo:
    zone_key: str
    label_tr: str
    label_en: str
    score_boost: float
    threshold_delta: int
    pause_micro_scalp: bool


class RealCostModel:
    """
    Computes exact post-fee, spread, session-adjusted, volatility-scaled slippage, and funding costs.
    Also provides institutional Killzone scoring and Expected-vs-Actual live slippage self-calibration.
    """

    def __init__(self) -> None:
        self.settings = CostModelSettings()
        # Live EMA slippage calibration per symbol (ratio of entry price)
        self.live_slippage_pct: dict[str, float] = {}
        self.live_latency_ms: dict[str, float] = {}
        self.live_slippage_logs: list[dict[str, Any]] = []

    def configure(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if hasattr(self.settings, k) and v is not None:
                setattr(self.settings, k, float(v))

    def load_calibration(self, payload: dict[str, Any] | None) -> None:
        if not isinstance(payload, dict):
            return
        slip = payload.get("live_slippage_pct")
        lat = payload.get("live_latency_ms")
        logs = payload.get("live_slippage_logs")
        if isinstance(slip, dict):
            self.live_slippage_pct = {str(k): float(v) for k, v in slip.items()}
        if isinstance(lat, dict):
            self.live_latency_ms = {str(k): float(v) for k, v in lat.items()}
        if isinstance(logs, list):
            self.live_slippage_logs = logs[:40]

    def export_calibration(self) -> dict[str, Any]:
        return {
            "settings": asdict(self.settings),
            "live_slippage_pct": dict(self.live_slippage_pct),
            "live_latency_ms": dict(self.live_latency_ms),
            "live_slippage_logs": self.live_slippage_logs[:25],
        }

    def evaluate_killzone(
        self,
        spec: InstrumentSpec,
        utc_hour: int,
        volatility_breakout: bool = False,
    ) -> KillzoneInfo:
        hr = int(utc_hour) % 24
        if spec.asset_class == "CRYPTO":
            if 13 <= hr <= 20:
                return KillzoneInfo("NY_CRYPTO", "NY Yüksek Hacim Penceresi", "NY Crypto Impulse", 3.5, 0, False)
            if 7 <= hr <= 10:
                return KillzoneInfo("LONDON_CRYPTO", "Londra Açılış İvmesi", "London Crypto Open", 2.5, 0, False)
            if 2 <= hr <= 5:
                return KillzoneInfo(
                    "DEAD_CHOP",
                    "Düşük Hacimli Yatay Saat (Sıkı Filtre)",
                    "Low-Liquidity Chop (+8 Gate)",
                    -4.0,
                    8,
                    not volatility_breakout,
                )
            return KillzoneInfo("STANDARD", "Standart Kripto Seansı", "Standard Crypto Session", 0.0, 0, False)

        # Gold / Silver / Forex / Indices institutional killzones
        if 12 <= hr <= 16:
            return KillzoneInfo("LDN_NY_OVERLAP", "Londra / NY Örtüşmesi (Killzone)", "London/NY Overlap Killzone", 6.0, 0, False)
        if 7 <= hr <= 10:
            return KillzoneInfo("LONDON_OPEN", "Londra Açılışı (Killzone)", "London Open Killzone", 4.0, 0, False)
        if hr >= 21 or hr <= 4:
            return KillzoneInfo(
                "ASIAN_ROLLOVER",
                "Asya / Rollover Ölü Saat (+10 Kapı)",
                "Asian/Rollover Chop (+10 Gate)",
                -6.0,
                10,
                not volatility_breakout,
            )
        return KillzoneInfo("STANDARD", "Normal Seans", "Standard Session", 0.0, 0, False)

    def evaluate_trade_cost(
        self,
        spec: InstrumentSpec,
        entry_price: float,
        stop_loss: float,
        tp1_price: float,
        utc_hour: int = 12,
        atr_val: float | None = None,
        hold_hours: float = 1.0,
        atr_ratio: float = 1.0,
        live_spread_pips: float | None = None,
    ) -> CostBreakdown:
        px = max(float(entry_price), 1e-9)
        risk_px = max(abs(px - float(stop_loss)), spec.pip_size * 2.0, px * 0.0002)
        tp1_dist = max(abs(float(tp1_price) - px), 1e-9)
        hr = int(utc_hour) % 24
        is_rollover = hr >= 21 or hr <= 4
        is_killzone = (7 <= hr <= 10) or (12 <= hr <= 16)
        vol_scale = max(0.8, min(2.0, float(atr_ratio)))

        fee_px = 0.0
        funding_px = 0.0

        if spec.asset_class == "CRYPTO":
            fee_px = px * (self.settings.crypto_roundtrip_fee_pct / 100.0)
            base_slip_pct = self.live_slippage_pct.get(spec.symbol, self.settings.crypto_slippage_pct)
            slippage_px = px * (base_slip_pct / 100.0) * vol_scale
            spread_px = (live_spread_pips * spec.pip_size) if (live_spread_pips and live_spread_pips > 0) else (px * 0.00012)
            if hold_hours >= 4.0:
                funding_px = px * (self.settings.funding_rate_8h_pct / 100.0) * (hold_hours / 8.0)
        elif spec.symbol == "XAUUSD":
            base_spread = self.settings.gold_spread_usd
            if is_killzone:
                base_spread = min(base_spread, 0.28)
            elif is_rollover:
                base_spread = max(base_spread * 1.35, 0.45)
            spread_px = max(base_spread, (live_spread_pips * spec.pip_size) if live_spread_pips else base_spread)
            slip_pct = self.live_slippage_pct.get(spec.symbol, 0.004)
            slippage_px = max(0.08, px * (slip_pct / 100.0) * vol_scale)
        elif spec.asset_class == "COMMODITIES":
            spread_px = spec.pip_size * (1.8 if is_rollover else 1.2)
            slippage_px = max(spec.pip_size * 0.4, px * 0.00008 * vol_scale)
        elif spec.asset_class == "INDICES":
            pts = 2.4 if spec.symbol == "NAS100" else 3.8
            if is_rollover:
                pts *= 1.4
            spread_px = pts * spec.pip_size
            slippage_px = pts * 0.35 * spec.pip_size * vol_scale
        else:
            # FOREX majors/crosses: 0.8–1.6 pips widened in rollover
            base_pips = self.settings.fx_spread_pips
            if spec.symbol in ("GBPJPY", "EURJPY"):
                base_pips = max(base_pips, 1.5)
            elif spec.symbol == "EURUSD":
                base_pips = min(base_pips, 0.9)
            eff_pips = base_pips * (1.45 if is_rollover else (0.90 if is_killzone else 1.0))
            if live_spread_pips and live_spread_pips > 0:
                eff_pips = max(eff_pips * 0.8, live_spread_pips)
            spread_px = eff_pips * spec.pip_size
            slip_pips = 0.25 * vol_scale
            if spec.symbol in self.live_slippage_pct:
                slippage_px = max(spread_px * 0.15, px * (self.live_slippage_pct[spec.symbol] / 100.0))
            else:
                slippage_px = slip_pips * spec.pip_size

        total_cost_px = fee_px + spread_px + slippage_px + funding_px
        cost_to_tp1_ratio = total_cost_px / tp1_dist
        cost_in_r = total_cost_px / risk_px
        veto = bool(cost_to_tp1_ratio > self.settings.fee_erosion_max_ratio)

        return CostBreakdown(
            fee_px=round(fee_px, spec.decimals + 2),
            spread_px=round(spread_px, spec.decimals + 2),
            slippage_px=round(slippage_px, spec.decimals + 2),
            funding_px=round(funding_px, spec.decimals + 2),
            total_cost_px=round(total_cost_px, spec.decimals + 2),
            total_cost_pct=round(total_cost_px / px * 100.0, 4),
            tp1_dist_px=round(tp1_dist, spec.decimals + 2),
            cost_to_tp1_ratio=round(cost_to_tp1_ratio, 4),
            cost_in_r=round(cost_in_r, 4),
            veto_fee_erosion=veto,
        )

    def sanitize_calibration(self, blocked_symbols: set[str] | None = None) -> dict[str, int]:
        """Purge synthetic 42.0ms/85.0ms latency stubs and quarantined/frozen symbol entries."""
        blocked = {str(s) for s in (blocked_symbols or set())}
        before_logs = len(self.live_slippage_logs)
        self.live_slippage_logs = [
            row
            for row in self.live_slippage_logs
            if str(row.get("symbol", "")) not in blocked
            and round(float(row.get("latency_ms", 0.0)), 1) not in (42.0, 85.0)
            and float(row.get("latency_ms", 0.0)) > 0.0
        ]
        valid_syms = {str(row.get("symbol", "")) for row in self.live_slippage_logs if row.get("symbol")}
        before_lat = len(self.live_latency_ms)
        self.live_latency_ms = {
            sym: val
            for sym, val in self.live_latency_ms.items()
            if sym not in blocked
            and round(float(val), 1) not in (42.0, 85.0)
            and float(val) > 0.0
            and sym in valid_syms
        }
        before_slip = len(self.live_slippage_pct)
        self.live_slippage_pct = {
            sym: val
            for sym, val in self.live_slippage_pct.items()
            if sym not in blocked and sym in valid_syms
        }
        return {
            "logs_removed": max(0, before_logs - len(self.live_slippage_logs)),
            "lat_removed": max(0, before_lat - len(self.live_latency_ms)),
            "slip_removed": max(0, before_slip - len(self.live_slippage_pct)),
        }

    def record_live_slippage(
        self,
        symbol: str,
        signal_entry: float,
        actual_fill: float,
        latency_ms: float,
        spec: InstrumentSpec,
    ) -> dict[str, Any]:
        if float(latency_ms) <= 0.0 or round(float(latency_ms), 1) in (42.0, 85.0):
            return {}
        slip_px = abs(float(actual_fill) - float(signal_entry))
        slip_pct = slip_px / max(float(signal_entry), 1e-9) * 100.0
        slip_pips = slip_px / max(spec.pip_size, 1e-9)
        prev = self.live_slippage_pct.get(symbol, slip_pct)
        self.live_slippage_pct[symbol] = round(0.75 * prev + 0.25 * slip_pct, 5)
        prev_lat = self.live_latency_ms.get(symbol, float(latency_ms))
        self.live_latency_ms[symbol] = round(0.75 * prev_lat + 0.25 * float(latency_ms), 1)
        rec = {
            "symbol": symbol,
            "signal_entry": round(signal_entry, spec.decimals),
            "actual_fill": round(actual_fill, spec.decimals),
            "slippage_pct": round(slip_pct, 4),
            "slippage_pips": round(slip_pips, 2),
            "latency_ms": round(float(latency_ms), 1),
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        self.live_slippage_logs.insert(0, rec)
        self.live_slippage_logs = self.live_slippage_logs[:40]
        return rec

    def summary(self) -> dict[str, Any]:
        avg_slip = (
            round(sum(self.live_slippage_pct.values()) / len(self.live_slippage_pct), 4)
            if self.live_slippage_pct
            else round(self.settings.crypto_slippage_pct, 4)
        )
        avg_lat = (
            round(sum(self.live_latency_ms.values()) / len(self.live_latency_ms), 1)
            if self.live_latency_ms
            else 0.0
        )
        return {
            "settings": asdict(self.settings),
            "tracked_live_fills": len(self.live_slippage_logs),
            "avg_observed_slippage_pct": avg_slip,
            "avg_fill_latency_ms": avg_lat,
            "recent_fills": self.live_slippage_logs[:6],
        }


real_cost_model = RealCostModel()
