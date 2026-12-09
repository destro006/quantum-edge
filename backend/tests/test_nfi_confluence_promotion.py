"""NFI weighted-confluence rule: soft guards lower a score instead of blocking; hard guards still block."""

from __future__ import annotations

import numpy as np
import pytest

from app.quant import nfi_confluence as nc
from app.quant.nfi_freqcore_v12 import VETO_CHOP, VETO_COOLDOWN, VETO_DUMP, VETO_FEE, VETO_PUMP, compute_nfi_from_candles
from tests.nfi_fixtures import nfi_candles


@pytest.fixture(autouse=True)
def _switch_off():
    nc.set_active(False)
    yield
    nc.set_active(False)


def test_guard_scoring_rule():
    assert nc.guards_from_mask(VETO_CHOP | VETO_COOLDOWN) == ["CHOP", "COOLDOWN"]
    assert nc.takes(["CHOP"]) and nc.takes(["FEE"]) and nc.takes(["CHOP", "COOLDOWN"])
    assert not nc.takes(["CHOP", "FEE"])  # 45 < 55
    assert not nc.takes(["PUMP"]) and not nc.takes(["DUMP"])


def _emitted(a):
    return set(np.nonzero(a["nfi_signal_dir"])[0].tolist())


def test_confluence_adds_only_soft_guarded_signals():
    bars = nfi_candles(92000.0, seed=0)
    base = compute_nfi_from_candles(bars, timeframe="15m", roundtrip_cost_px=92000.0 * 0.001, confluence=False)
    conf = compute_nfi_from_candles(bars, timeframe="15m", roundtrip_cost_px=92000.0 * 0.001, confluence=True)
    added = _emitted(conf) - _emitted(base)
    assert added, "fixture should contain soft-guarded candidates"
    for t in added:
        mask = int(conf["nfi_veto_mask"][t])
        assert mask and not (mask & (VETO_PUMP | VETO_DUMP))
        assert conf["nfi_conf_score"][t] >= nc.TAKE_AT
    # nothing a hard guard blocked is ever emitted
    for t in _emitted(conf):
        assert not (int(conf["nfi_veto_mask"][t]) & (VETO_PUMP | VETO_DUMP))
    assert float(np.sum(base["nfi_conf_score"])) == 0.0


def test_runtime_switch_follows_verdict():
    bars = nfi_candles(92000.0, seed=0)
    off = compute_nfi_from_candles(bars, timeframe="15m", roundtrip_cost_px=92.0)
    nc.set_active(True)
    on = compute_nfi_from_candles(bars, timeframe="15m", roundtrip_cost_px=92.0)
    pinned = compute_nfi_from_candles(bars, timeframe="15m", roundtrip_cost_px=92.0, confluence=False)
    assert _emitted(on) >= _emitted(off)
    assert _emitted(pinned) == _emitted(off)  # the shadow ledger pins the all-guards rule


@pytest.mark.parametrize("verdict,expected", [("PROMOTE", True), ("REJECT", False), ("MEASURING", False)])
def test_shadow_verdict_drives_the_switch(monkeypatch: pytest.MonkeyPatch, verdict: str, expected: bool):
    import asyncio

    from app.market import meta_shadow

    nc.set_active(not expected)
    monkeypatch.setattr(meta_shadow, "report_sync", lambda *a, **k: {"nfi_confluence_challenger": {"verdict": verdict}})
    assert asyncio.run(meta_shadow.refresh_confluence_switch()) == verdict
    assert nc.is_active() is expected


def test_verdict_read_failure_keeps_all_guards(monkeypatch: pytest.MonkeyPatch):
    import asyncio

    from app.market import meta_shadow

    nc.set_active(True)

    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(meta_shadow, "report_sync", boom)
    asyncio.run(meta_shadow.refresh_confluence_switch())
    assert nc.is_active() is False
