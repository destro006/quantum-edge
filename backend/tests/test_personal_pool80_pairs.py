"""The Personal workspace can pick any of the 80-pair pool; first start is XAUUSD on daily candles."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.brain.storage import BrainStorage
from app.market.instruments import INSTRUMENTS, POOL_80_INSTRUMENTS
from app.personal.service import PersonalWorkspaceService


@pytest.mark.asyncio
async def test_pool_pairs_are_accepted_and_defaults_are_xauusd_daily(tmp_path: Path) -> None:
    st = BrainStorage(db_path=str(tmp_path / "p.db"), database_url="")
    await st.init()
    svc = PersonalWorkspaceService(storage=st)
    cfg = await svc.get_config()
    assert cfg["default_symbol"] == "XAUUSD" and cfg["default_timeframe"] == "1d"

    pool_only = [s for s in POOL_80_INSTRUMENTS if s not in INSTRUMENTS][:3]
    assert pool_only
    upd = await svc.update_config({"enabled_pairs": ["XAUUSD", *pool_only], "default_symbol": pool_only[0]})
    assert upd["enabled_pairs"] == ["XAUUSD", *pool_only]
    assert upd["default_symbol"] == pool_only[0]
    # unknown symbols are still rejected
    upd2 = await svc.update_config({"enabled_pairs": ["XAUUSD", "NOT/REAL"]})
    assert upd2["enabled_pairs"] == ["XAUUSD"]


@pytest.mark.asyncio
async def test_pool_pairs_show_in_the_watchlist(tmp_path: Path) -> None:
    st = BrainStorage(db_path=str(tmp_path / "p2.db"), database_url="")
    await st.init()
    svc = PersonalWorkspaceService(storage=st)
    pool_only = [s for s in POOL_80_INSTRUMENTS if s not in INSTRUMENTS][:2]
    await svc.update_config({"enabled_pairs": ["XAUUSD", *pool_only]})
    state = await svc.get_state()
    assert [i["symbol"] for i in state["instruments"]] == ["XAUUSD", *pool_only]
    assert len(state["all_pairs"]) == 80
