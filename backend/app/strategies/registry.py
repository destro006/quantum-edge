"""Pluggable Strategy Registry mapping each instrument to its dedicated engine."""

from __future__ import annotations

from app.models import InstrumentSpec
from app.strategies.base import StrategyEngine
from app.strategies.crypto_engine import CryptoEngine
from app.strategies.forex_engine import ForexMajorsEngine
from app.strategies.gold_smc_engine import GoldSMCEngine


class StrategyRegistry:
    def __init__(self) -> None:
        self._engines: dict[str, StrategyEngine] = {
            "crypto": CryptoEngine(),
            "gold_smc": GoldSMCEngine(),
            "forex_majors": ForexMajorsEngine(),
        }

    def get_engine(self, spec: InstrumentSpec) -> StrategyEngine:
        return self._engines[spec.engine_key]

    def list_engines(self) -> list[dict[str, str]]:
        return [
            {
                "key": eng.key,
                "name": eng.name,
                "description": eng.description,
            }
            for eng in self._engines.values()
        ]


strategy_registry = StrategyRegistry()
