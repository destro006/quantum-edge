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
from app.main import app, mobile_signal_slot_id, reset_mobile_digest_dedup_state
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
        status="DELAYED",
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
async def test_micro_tick_jitter_locks_signal_id_slot_id_and_push_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "signals_observation_mode", False)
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
        seen_event_uids: list[str] = []
        seen_slot_ids: list[int] = []

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Verify /api/health exposes release_sha and native_core_version=2
            h_res = await client.get("/api/health")
            assert h_res.status_code == 200
            h_body = h_res.json()
            assert isinstance(h_body.get("release_sha"), str) and len(h_body["release_sha"]) >= 4
            assert h_body.get("native_core_version") == 2
            assert h_body.get("required_native_core_version") == 2

            for i in range(len(micro_ticks)):
                tick_cursor["idx"] = i
                await auto_stream.evaluate_styles(("INTRADAY",), dispatch_alerts=False)
                cur_sig = auto_stream.active_signals[("XAGUSD", "INTRADAY")]
                seen_signal_ids.append(cur_sig.id)
                seen_created_ats.append(cur_sig.created_at)

                res = await client.get(f"/api/mobile/digest?now_override_ts={base_ts + i * 15}&client_core_v=2")
                assert res.status_code == 200
                data = res.json()
                assert data["release_sha"] == h_body["release_sha"]
                assert data["poll_interval_sec"] == 15
                assert data["ongoing_bar"]["enabled"] is True
                assert "Açık:" in data["ongoing_bar"]["body"]

                cards = data["push_cards"]
                assert len(cards) == 1
                card = cards[0]
                assert card["symbol"] == "XAGUSD"
                assert card["group"] == "QUANTUM_SIGNALS"
                assert card["only_alert_once"] is True
                assert card["deep_link"] == "/?symbol=XAGUSD"
                seen_event_uids.append(card["event_uid"])
                seen_slot_ids.append(card["slot_id"])

            # Passing last_ack_cursor suppresses already-acknowledged push_cards!
            ack_uid = seen_event_uids[0]
            res_acked = await client.get(
                f"/api/mobile/digest?now_override_ts={base_ts + 60}&last_ack_cursor={ack_uid}&client_core_v=2"
            )
            assert res_acked.status_code == 200
            assert res_acked.json()["push_cards"] == []

        assert len(set(seen_signal_ids)) == 1
        assert len(set(seen_created_ats)) == 1
        assert len(set(seen_event_uids)) == 1
        assert len(set(seen_slot_ids)) == 1
        assert seen_slot_ids[0] == mobile_signal_slot_id("XAGUSD")
    finally:
        auto_stream.active_signals.clear()
        auto_stream.active_signals.update(old_active)
        brain_service.storage = old_storage
        reset_mobile_digest_dedup_state()
        await st.close()


@pytest.mark.asyncio
async def test_open_trade_emits_cancel_slot_id_and_reversal_issues_fresh_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "signals_observation_mode", False)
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
        expected_slot = mobile_signal_slot_id("XAGUSD")

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.get(f"/api/mobile/digest?now_override_ts={t0}")
            d1 = r1.json()
            assert len(d1["push_cards"]) == 1
            sell_wave_uid = d1["push_cards"][0]["event_uid"]
            assert sell_wave_uid.startswith("XAGUSD-SELL-wave")
            assert d1["push_cards"][0]["slot_id"] == expected_slot

            # Open same-direction SELL position -> suppressed from push_cards AND slot added to cancel_slot_ids!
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
            d_open = r_open.json()
            assert d_open["latest_qualified_signal"] is None
            assert d_open["push_cards"] == []
            assert expected_slot in d_open["cancel_slot_ids"]

            # Close position & flip signal direction SELL -> BUY -> fresh wave UID on same deterministic slot_id
            await paper_broker.close_position(pos.id)
            buy_sig = _make_signal("XAGUSD", "BUY", mid_price=43.700, status="QUALIFIED", confidence=90)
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

            auto_stream.active_signals[("XAGUSD", "INTRADAY")] = flipped
            r_flip = await client.get(f"/api/mobile/digest?now_override_ts={t0 + 35}")
            d_flip = r_flip.json()
            assert len(d_flip["push_cards"]) == 1
            flip_card = d_flip["push_cards"][0]
            assert flip_card["direction"] == "BUY"
            assert flip_card["event_uid"] != sell_wave_uid
            assert flip_card["event_uid"].startswith("XAGUSD-BUY-wave")
            assert flip_card["slot_id"] == expected_slot
            assert expected_slot not in d_flip["cancel_slot_ids"]
    finally:
        auto_stream.active_signals.clear()
        auto_stream.active_signals.update(old_active)
        brain_service.storage = old_storage
        reset_mobile_digest_dedup_state()
        await st.close()


@pytest.mark.asyncio
async def test_digest_clears_stale_signal_after_server_state_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "stale_paper.db"))
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "database_url", "")
    monkeypatch.setattr(config.settings, "signals_observation_mode", True)
    await init_db()
    paper_broker._invalidate_caches()
    reset_mobile_digest_dedup_state()

    st = BrainStorage(db_path=str(tmp_path / "stale_brain.db"), database_url="")
    await st.init()
    old_storage = brain_service.storage
    old_active = dict(auto_stream.active_signals)
    brain_service.storage = st
    auto_stream.active_signals.clear()
    monkeypatch.setattr(signal_learner, "build_report", lambda: {"open_trades": [], "recent_closed": []})
    monkeypatch.setattr(
        "app.alerts.triggers.trigger_alert_service.recent_mobile_push_cards",
        lambda *_args, **_kwargs: [],
    )

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            digest = (await client.get("/api/mobile/digest")).json()
        assert digest["latest_qualified_signal"] is None
        assert not any(card.get("kind") == "SIGNAL" for card in digest["push_cards"])
        assert mobile_signal_slot_id("XAGUSD") in digest["cancel_slot_ids"]
    finally:
        auto_stream.active_signals.clear()
        auto_stream.active_signals.update(old_active)
        brain_service.storage = old_storage
        reset_mobile_digest_dedup_state()
        await st.close()


def test_live_ota_offline_shield_fileprovider_and_self_updater_invariants() -> None:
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
    main_kt = (
        REPO_ROOT
        / "mobile-android"
        / "app"
        / "src"
        / "main"
        / "java"
        / "com"
        / "quantumedge"
        / "terminal"
        / "MainActivity.kt"
    ).read_text(encoding="utf-8")
    offline_html = (
        REPO_ROOT / "mobile-android" / "app" / "src" / "main" / "assets" / "offline_shell.html"
    ).read_text(encoding="utf-8")
    manifest_xml = (
        REPO_ROOT / "mobile-android" / "app" / "src" / "main" / "AndroidManifest.xml"
    ).read_text(encoding="utf-8")
    file_paths_xml = (
        REPO_ROOT / "mobile-android" / "app" / "src" / "main" / "res" / "xml" / "file_paths.xml"
    ).read_text(encoding="utf-8")
    cap_json = (REPO_ROOT / "mobile-android" / "capacitor.config.json").read_text(encoding="utf-8")
    watcher_tsx = (
        REPO_ROOT / "frontend" / "src" / "components" / "mobile" / "LiveOtaReleaseWatcher.tsx"
    ).read_text(encoding="utf-8")

    # Step 1: Live OTA + Offline Shield + Watcher
    assert '"url": "https://quantum-edge-terminal-production.up.railway.app"' in cap_json
    assert "WebSettings.LOAD_DEFAULT" in main_kt
    assert "file:///android_asset/offline_shell.html" in main_kt
    assert "Bağlantı Bekleniyor — Otomatik Yeniden Bağlanıyor" in offline_html
    assert "Yeni güncelleme yüklendi — Arayüz yenileniyor" in watcher_tsx

    # Step 2: Generic Server-Driven Push Executor
    assert "AtomicBoolean" in svc_kt
    assert "ack_event_uids_v2" in svc_kt
    assert "cancel_slot_ids" in svc_kt
    assert "push_cards" in svc_kt

    # Step 3: FileProvider + REQUEST_INSTALL_PACKAGES + 1-Tap Self-Updater
    assert "REQUEST_INSTALL_PACKAGES" in manifest_xml
    assert "androidx.core.content.FileProvider" in manifest_xml
    assert "apk_updates" in file_paths_xml
    assert "installCoreUpdate" in bridge_kt
    assert "getCoreVersion" in bridge_kt
