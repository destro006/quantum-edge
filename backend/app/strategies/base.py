"""Base data contracts and abstract interface for pair-specific quant strategy engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from app.models import (
    ChartMarker,
    ChartPriceLine,
    ChartZoneOverlay,
    Direction,
    InstrumentSpec,
    TickSnapshot,
)


@dataclass
class StrategyResult:
    direction: Direction
    technical_score: float
    momentum_score: float
    entry_low: float
    entry_high: float
    stop_loss: float
    tp1: float
    tp2: float
    tp3: float
    rr_ratio: float
    pattern_name: str
    timeframe: str
    htf_bias: str
    reasoning: str
    style: str = "INTRADAY"
    zones: list[ChartZoneOverlay] = field(default_factory=list)
    price_lines: list[ChartPriceLine] = field(default_factory=list)
    markers: list[ChartMarker] = field(default_factory=list)
    engine_metrics: dict[str, Any] = field(default_factory=dict)


class StrategyEngine(ABC):
    key: str
    name: str
    description: str

    @abstractmethod
    def analyze(
        self,
        spec: InstrumentSpec,
        df_ltf: pd.DataFrame,
        df_htf: pd.DataFrame,
        tick: TickSnapshot,
        timeframe: str,
        news_guard_active: bool = False,
    ) -> StrategyResult:
        raise NotImplementedError
