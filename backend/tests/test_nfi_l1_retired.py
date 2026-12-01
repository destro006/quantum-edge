"""Production retires the dip-reclaim BUY (NFI_L1_DIP_RECLAIM): it lost money in every window measured.
The core must not emit it, and old ones in the immutable ledger are no longer shown or counted."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import Settings, settings
from app.market.signal_ledger import _ledger_rows_to_dicts
from app.quant.nfi_freqcore_v12 import NFI_TAG_LABELS_TR, TAG_L1, TAG_S1, compute_nfi_from_candles
from tests.nfi_fixtures import nfi_candles


def test_production_default_retires_the_dip_reclaim_buy() -> None:
    assert Settings.model_fields["nfi_retired_tags"].default == "NFI_L1_DIP_RECLAIM"


def test_core_emits_no_dip_reclaim_buy_when_retired(monkeypatch: pytest.MonkeyPatch) -> None:
    bars = nfi_candles(100.0, seed=3, count=600, end_ts=1_795_996_800)
    monkeypatch.setattr(settings, "nfi_retired_tags", "")
    emitted = compute_nfi_from_candles(bars, timeframe="15m")["nfi_signal_tag"]
    assert np.count_nonzero(emitted == TAG_L1) > 0  # the fixture does produce dip-reclaim BUYs

    monkeypatch.setattr(settings, "nfi_retired_tags", "NFI_L1_DIP_RECLAIM")
    retired = compute_nfi_from_candles(bars, timeframe="15m")["nfi_signal_tag"]
    assert np.count_nonzero(retired == TAG_L1) == 0


def _row(label: str, outcome: str) -> dict:
    return {
        "id": label, "symbol": "BTC/USDT", "timeframe": "30m", "mode": "PERSONAL", "bar_ts": 1, "direction": "BUY",
        "entry_price": 1.0, "sl_price": 0.9, "tp1_price": 1.1, "tp2_price": 1.2, "score": 70.0,
        "combo_label_tr": label, "outcome": outcome, "realized_r": -1.0, "resolved_ts": None,
    }


def test_ledger_hides_retired_signals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "nfi_retired_tags", "NFI_L1_DIP_RECLAIM")
    l1 = f"{NFI_TAG_LABELS_TR['NFI_L1_DIP_RECLAIM']} · dip"
    s1 = f"{NFI_TAG_LABELS_TR['NFI_S1_RALLY_REJECT']} · rally"
    shown = _ledger_rows_to_dicts([_row(l1, "SL_HIT"), _row(s1, "TP_HIT")])
    assert [r["combo_label_tr"] for r in shown] == [s1]
    assert TAG_S1 != TAG_L1
