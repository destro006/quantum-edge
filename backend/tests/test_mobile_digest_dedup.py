from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
import uuid

from httpx import ASGITransport, AsyncClient
import pytest

from app import config
from app.brain.meta_learner import brain_service
from app.brain.signal_learner import signal_learner
from app.brain.storage import BrainStorage
from app.database import init_db
from app.execution.paper_broker import paper_broker
from app.main import app, reset_mobile_digest_dedup_state
from app.market.instruments import get_instrument
from app.models import (
    ManualOrderRequest,
    PairAnalysisResponse,
    PillarBreakdown,
    SignalRecord,
    TickSnapshot,
)
from app.services import engine_loop
from app.services.auto_stream import AutoStreamEngine, auto_stream


REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_signal(
    symbol: str = "XAGUSD",
    direction: str = "SELL",
    mid_price: float = 43.645,
    status: str = "QUALIFIED",
    confidence: int = 86,
    style: str = "INTRADAY",
) -> SignalRecord:
    spec = get_instrument(symbol)
    half_zone = 0.015 if symbol == "XAGUSD" else mid_price * 0.0005
    risk = 0.35 if symbol == "XAGUSD" else mid_price * 0.004
    if direction == "SELL":
        sl = round(mid_price + risk, spec.decimals)
        tp1 = round(mid_price - risk * 1.65, spec.decimals)
        tp2 = round(mid_price - risk * 2.6, spec.decimals)
        tp3 = round(mid_price - risk * 3.5, spec.decimals)
    else:
        sl = round(mid_price - risk, spec.decimals)
        tp1 = round(mid_price + risk * 1.65, spec.decimals)
        tp2 = round(mid_price + risk * 2.6, spec.decimals)
        tp3 = round(mid_price + risk * 3.5, spec.decimals)

    return SignalRecord(
        id=str(uuid.uuid4()),
        symbol=spec.symbol,
        display_name=spec.display_name,
        asset_class=spec.asset_class,
        engine_key=spec.engine_key,
        timeframe="15m",
        style=style,  # type: ignore[arg-type]
        htf_bias="BEARISH" if direction == "SELL" else "BULLISH",
        direction=direction,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        confidence=confidence,
        pillars=PillarBreakdown(
            technical_score=88.0,
            momentum_score=84.0,
            ai_sentiment_score=82.0,
            rr_spread_score=90.0,
            weighted_total=float(confidence),
        ),
        entry_low=round(mid_price - half_zone, spec.decimals),
        entry_high=round(mid_price + half_zone, spec.decimals),
        stop_loss=sl,
        sl_pct=0.8,
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        rr_ratio=2.6,
        spread_pips=1.2,
        pattern_name="SMC_FVG_SWEEP",
        ai_news_check="CLEAR",
        ai_provider="FALLBACK",
        reasoning="Test setup",
        can_execute=(status == "QUALIFIED" and direction in ("BUY", "SELL")),
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _make_analysis(sig: SignalRecord, live_price: float) -> PairAnalysisResponse:
    tick = TickSnapshot(
        symbol=sig.symbol,
        price=live_price,
        bid=live_price - 0.005,
        ask=live_price + 0.005,
        spread_pips=1.0,
        change_24h_pct=-0.45,
        volume_24h=12000.0,
        timestamp=int(time.time() * 1000),
        status="DELAYED",  # keep SignalSimulator from auto-opening during pure signal ID test
    )
    return PairAnalysisResponse(
        symbol=sig.symbol,
        timeframe="15m",
        tick=tick,
        candles=[],
        indicators={},
        zones=[],
        price_lines=[],
        markers=[],
        signal=sig,
        engine_metrics={},
    )


@pytest.mark.asyncio
async def test_micro_tick_jitter_locks_signal_id_and_mobile_digest_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "dedup_paper.db"))
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "database_url", "")
    await init_db()
    paper_broker._invalidate_caches()
    reset_mobile_digest_dedup_state()

    st = BrainStorage(db_path=str(tmp_path / "dedup_brain.db"), database_url="")
    await st.init()
    old_storage = brain_service.storage
    old_active = dict(auto_stream.active_signals)
    brain_service.storage = st
    auto_stream.active_signals.clear()
    monkeypatch.setattr(signal_learner, "build_report", lambda: {"open_trades": [], "recent_closed": []})
    monkeypatch.setattr("app.services.auto_stream.SignalValidityGuard.is_valid", staticmethod(lambda *a, **k: (True, None)))

    micro_ticks = [43.645, 43.647, 43.645]
    tick_cursor = {"idx": 0}

    async def _fake_analyze_pair(symbol: str, timeframe: str = "15m", **kwargs):
        px = micro_ticks[tick_cursor["idx"]]
        if symbol == "XAGUSD":
            sig = _make_signal("XAGUSD", "SELL", mid_price=px, status="QUALIFIED", confidence=86 + tick_cursor["idx"])
            return _make_analysis(sig, px)
        neutral = _make_signal(symbol, "BUY", mid_price=100.0, status="MONITORING", confidence=45)
        neutral = neutral.model_copy(update={"direction": "NEUTRAL", "can_execute": False})
        return _make_analysis(neutral, 100.0)

    monkeypatch.setattr(engine_loop, "analyze_pair", _fake_analyze_pair)

    try:
        base_ts = 1_795_800_000.0
        seen_signal_ids: list[str] = []
        seen_created_ats: list[str] = []
        seen_digest_ids: list[str] = []

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            for i in range(len(micro_ticks)):
                tick_cursor["idx"] = i
                await auto_stream.evaluate_styles(("INTRADAY",), dispatch_alerts=False)
                cur_sig = auto_stream.active_signals[("XAGUSD", "INTRADAY")]
                seen_signal_ids.append(cur_sig.id)
                seen_created_ats.append(cur_sig.created_at)

                res = await client.get(f"/api/mobile/digest?now_override_ts={base_ts + i * 15}")
                assert res.status_code == 200
                payload = res.json()["latest_qualified_signal"]
                assert payload is not None
                assert payload["symbol"] == "XAGUSD"
                assert payload["direction"] == "SELL"
                seen_digest_ids.append(payload["id"])

        # All 3 micro-ticks (43.645 -> 43.647 -> 43.645) MUST preserve exact same SignalRecord.id, created_at & digest alert_id
        assert len(set(seen_signal_ids)) == 1, f"SignalRecord.id churned on micro-ticks: {seen_signal_ids}"
        assert len(set(seen_created_ats)) == 1, f"created_at churned on micro-ticks: {seen_created_ats}"
        assert len(set(seen_digest_ids)) == 1, f"Digest alert_id churned on micro-ticks: {seen_digest_ids}"
    finally:
        auto_stream.active_signals.clear()
        auto_stream.active_signals.update(old_active)
        brain_service.storage = old_storage
        reset_mobile_digest_dedup_state()
        await st.close()


@pytest.mark.asyncio
async def test_open_same_direction_trade_excluded_and_reversal_issues_fresh_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "rev_paper.db"))
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "database_url", "")
    await init_db()
    paper_broker._invalidate_caches()
    reset_mobile_digest_dedup_state()

    st = BrainStorage(db_path=str(tmp_path / "rev_brain.db"), database_url="")
    await st.init()
    old_storage = brain_service.storage
    old_active = dict(auto_stream.active_signals)
    brain_service.storage = st
    monkeypatch.setattr(brain_service.pruner, "is_quarantined", lambda _sym: False)
    monkeypatch.setattr(signal_learner, "build_report", lambda: {"open_trades": [], "recent_closed": []})
    monkeypatch.setattr("app.services.auto_stream.SignalValidityGuard.is_valid", staticmethod(lambda *a, **k: (True, None)))
    auto_stream.active_signals.clear()

    try:
        t0 = 1_795_810_000.0
        sell_sig = _make_signal("XAGUSD", "SELL", mid_price=43.645, status="QUALIFIED", confidence=88)
        auto_stream.active_signals[("XAGUSD", "INTRADAY")] = sell_sig

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Initial SELL setup produces deterministic wave ID
            r1 = await client.get(f"/api/mobile/digest?now_override_ts={t0}")
            sig1 = r1.json()["latest_qualified_signal"]
            assert sig1 is not None
            sell_wave_id = sig1["id"]
            assert sell_wave_id.startswith("XAGUSD-SELL-")

            # 2. Open a same-direction SELL position in PaperBroker -> XAGUSD SELL must be excluded from new entry alerts
            pos = await paper_broker.open_order(
                ManualOrderRequest(
                    symbol="XAGUSD",
                    direction="SELL",
                    broker="PAPER",
                    entry_price=43.645,
                    stop_loss=44.00,
                    tp1=43.05,
                    tp2=42.70,
                    tp3=42.30,
                    quantity_override=10.0,
                ),
                live_price=43.645,
            )
            r_open = await client.get(f"/api/mobile/digest?now_override_ts={t0 + 20}")
            assert r_open.json()["latest_qualified_signal"] is None

            # Close the SELL position, then flip signal direction SELL -> BUY
            await paper_broker.close_position(pos.id)

            buy_sig = _make_signal("XAGUSD", "BUY", mid_price=43.700, status="QUALIFIED", confidence=90)
            # Also verify AutoStreamEngine replaces ID when direction flips SELL -> BUY
            test_engine = AutoStreamEngine()
            test_engine.active_signals[("XAGUSD", "INTRADAY")] = sell_sig

            async def _flip_analyze(symbol: str, timeframe: str = "15m", **kwargs):
                if symbol == "XAGUSD":
                    return _make_analysis(buy_sig, 43.700)
                neutral = _make_signal(symbol, "BUY", mid_price=100.0, status="MONITORING", confidence=40)
                neutral = neutral.model_copy(update={"direction": "NEUTRAL", "can_execute": False})
                return _make_analysis(neutral, 100.0)

            monkeypatch.setattr(engine_loop, "analyze_pair", _flip_analyze)
            await test_engine.evaluate_styles(("INTRADAY",), dispatch_alerts=False)
            flipped = test_engine.active_signals[("XAGUSD", "INTRADAY")]
            assert flipped.id != sell_sig.id
            assert flipped.direction == "BUY"

            auto_stream.active_signals[("XAGUSD", "INTRADAY")] = flipped
            r_flip = await client.get(f"/api/mobile/digest?now_override_ts={t0 + 35}")
            sig_flip = r_flip.json()["latest_qualified_signal"]
            assert sig_flip is not None
            assert sig_flip["direction"] == "BUY"
            assert sig_flip["id"] != sell_wave_id
            assert sig_flip["id"].startswith("XAGUSD-BUY-")
    finally:
        auto_stream.active_signals.clear()
        auto_stream.active_signals.update(old_active)
        brain_service.storage = old_storage
        reset_mobile_digest_dedup_state()
        await st.close()


def test_kotlin_singleton_poll_persistent_cooldown_and_slot_replacement_invariants() -> None:
    svc_kt = (
        REPO_ROOT
        / "mobile-android"
        / "app"
        / "src"
        / "main"
        / "java"
        / "com"
        / "quantumedge"
        / "terminal"
        / "QuantumMonitorService.kt"
    ).read_text(encoding="utf-8")
    bridge_kt = (
        REPO_ROOT
        / "mobile-android"
        / "app"
        / "src"
        / "main"
        / "java"
        / "com"
        / "quantumedge"
        / "terminal"
        / "QuantumNativeBridge.kt"
    ).read_text(encoding="utf-8")
    sheet_tsx = (
        REPO_ROOT
        / "frontend"
        / "src"
        / "components"
        / "mobile"
        / "MobileAppSettingsSheet.tsx"
    ).read_text(encoding="utf-8")

    # 1. Singleton poll loop + AtomicBoolean non-reentrant guard
    assert "AtomicBoolean" in svc_kt
    assert "isPolling.compareAndSet(false, true)" in svc_kt
    assert "ensureSinglePollingLoop()" in svc_kt

    # 2. Persistent (symbol, direction) cooldown in SharedPreferences
    assert "last_alert_dir_" in svc_kt
    assert "last_alert_ts_" in svc_kt
    assert "DEFAULT_COOLDOWN_MINUTES = 45" in bridge_kt
    assert "setAlertCooldownMinutes" in bridge_kt
    assert "clearActiveNotifications" in bridge_kt

    # 3. Deterministic per-symbol Android notification ID & single-card group replacement
    assert "20000 + (symbol.hashCode() and 0x7FFF)" in svc_kt
    assert 'GROUP_SIGNALS = "QUANTUM_SIGNALS"' in svc_kt
    assert ".setOnlyAlertOnce(alreadyVisible)" in svc_kt

    # 4. Mobile UI settings controls
    assert "Sinyal Bildirim Sıklığı" in sheet_tsx
    assert "Mevcut Bildirimleri Temizle" in sheet_tsx
