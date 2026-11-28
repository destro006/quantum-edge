"""Comprehensive tests for `Quantum Uzman` Overhaul:
- Zero canned `"Şu an XAUUSD..."` fallbacks
- Morphological Turkish Spotlights (`borsayı nasıl bağlarım`, `bybit bağla`, `whatsapp bağla`, `apk indir`, `bildirim sıklığı`)
- Compound Chart + Lot View Execution (`altın 5dk aç ve 0.02 lot görünümüne geç`)
- Live Market, Pair & Portfolio Intelligence Q&A (`altın ne durumda`, `açık işlemlerim ve bakiyem ne durumda`, `en güçlü sinyal hangisi`)
- Natural Greetings (`Merhaba`) & Smart Typo Clarification (`sensndç`)
- Chat History Clear (`DELETE /api/assistant/history`) & Runtime LLM Key Persistence
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import AsyncIterator

from httpx import ASGITransport, AsyncClient
import pytest

from app import config
from app.assistant.memory import specialist_memory
from app.assistant.nlu import resolve_effective_llm_keys
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.database import init_db
from app.execution.paper_broker import paper_broker
from app.main import app
from app.market.feed import market_feed
from app.market.providers.base import Quote
from app.personal.service import personal_service
from app.simulation.test_workspace import test_workspace_service


@asynccontextmanager
async def _isolated_brain_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[BrainStorage]:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "uzman_paper.db"))
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "database_url", "")
    monkeypatch.setattr(config.settings, "groq_api_key", "")
    monkeypatch.setattr(config.settings, "gemini_api_key", "")
    await init_db()
    paper_broker._invalidate_caches()

    st = BrainStorage(db_path=str(tmp_path / "uzman_brain.db"), database_url="")
    await st.init()
    old_storage = brain_service.storage
    brain_service.storage = st
    personal_service._config_cache = None
    test_workspace_service._config_cache = None
    specialist_memory._last_undo_context = None
    specialist_memory._last_executed_record = None

    now_ts = float(time.time())
    for sym, px in (
        ("XAUUSD", 2664.50),
        ("XAGUSD", 31.45),
        ("BTC/USDT", 67400.0),
        ("ETH/USDT", 3320.0),
        ("EURUSD", 1.0845),
    ):
        market_feed.quotes[sym] = Quote(
            symbol=sym,
            price=px,
            bid=px * 0.9999,
            ask=px * 1.0001,
            change_pct=1.25,
            volume_24h=85000.0,
            quote_ts=now_ts,
            received_ts=now_ts,
            provider="binance",
            provider_label="LIVE WS",
            provider_symbol=sym,
        )

    try:
        yield st
    finally:
        brain_service.storage = old_storage
        personal_service._config_cache = None
        test_workspace_service._config_cache = None
        await st.close()


@pytest.mark.asyncio
async def test_specialist_greeting_spotlight_lot_view_qna_and_typo_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _isolated_brain_env(tmp_path, monkeypatch):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. "Merhaba" -> warm conversational Turkish greeting with live context (zero canned fallback)
            r_greet = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "Merhaba",
                    "ui_context": {"route": "/", "workspace": "PRO", "symbol": "XAUUSD", "timeframe": "15m"},
                },
            )
            assert r_greet.status_code == 200
            b_greet = r_greet.json()
            assert b_greet["mode"] == "INFO"
            assert "Merhaba! Ben **Quantum Uzman**" in b_greet["reply_tr"]
            assert "XAUUSD" in b_greet["reply_tr"]
            assert "grafiktesiniz (Katman:" not in b_greet["reply_tr"]
            assert len(b_greet["smart_chips"]) >= 3

            # 2. "borsayı nasıl bağlarım" -> SPOTLIGHT targeting `api-credentials-group-1`
            for broker_prompt in (
                "borsayı nasıl bağlarım",
                "bybit bağla",
                "xm mt5 bağlamak istiyorum",
                "api anahtarı nereye girilir",
                "hesap ekle",
            ):
                r_sp = await client.post(
                    "/api/assistant/command",
                    json={
                        "prompt": broker_prompt,
                        "ui_context": {"route": "/ozel", "workspace": "PERSONAL", "symbol": "XAUUSD", "timeframe": "5m"},
                    },
                )
                assert r_sp.status_code == 200
                b_sp = r_sp.json()
                assert b_sp["mode"] == "SPOTLIGHT", f"Failed for {broker_prompt}: {b_sp}"
                assert b_sp["spotlight"]["target_id"] == "api-credentials-group-1"
                assert b_sp["spotlight"]["accordion_group"] == 1
                assert "grafiktesiniz (Katman:" not in b_sp["reply_tr"]

            # Additional UI Spotlights: APK download, Notification Cooldown, AI Runtime Keys, Backup & Reports
            spotlight_matrix = [
                ("whatsapp bağla", "whatsapp-qr-card"),
                ("groq anahtarı ekle", "runtime-keys-panel"),
                ("bildirim sıklığı nerede", "alert-cooldown-selector"),
                ("apk indir", "direct-apk-download-btn"),
                ("yedek al", "brain-backup-btn"),
                ("rapor indir", "audit-report-btn"),
            ]
            for p_txt, expected_target in spotlight_matrix:
                r_m = await client.post(
                    "/api/assistant/command",
                    json={"prompt": p_txt, "ui_context": {"route": "/", "workspace": "PRO"}},
                )
                assert r_m.status_code == 200
                bm = r_m.json()
                assert bm["mode"] == "SPOTLIGHT", f"Expected SPOTLIGHT for {p_txt!r}, got {bm}"
                assert bm["spotlight"]["target_id"] == expected_target

            # 3. "altın 5dk aç ve 0.02 lot görünümüne geç" -> switches XAUUSD + 5m + LOT view + 0.02 lot + auto_collapse_dock
            r_exec = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "altın 5dk aç ve 0.02 lot görünümüne geç",
                    "ui_context": {"route": "/test", "workspace": "TEST", "symbol": "EURUSD", "timeframe": "15m"},
                },
            )
            assert r_exec.status_code == 200
            b_exec = r_exec.json()
            assert b_exec["mode"] == "EXECUTED"
            eff = b_exec["client_effects"]
            assert eff["select_symbol"] == "XAUUSD"
            assert eff["select_timeframe"] == "5m"
            assert eff["set_size_mode"] == "LOT"
            assert eff["set_lot_size"] == pytest.approx(0.02, abs=1e-4)
            assert eff["auto_collapse_dock"] is True

            # 4. "altın ne durumda" -> Live Market & AI Q&A with live price, Support/Resistance & SL/TP1/TP2
            r_qna = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "altın ne durumda",
                    "ui_context": {"route": "/", "workspace": "PRO", "symbol": "XAUUSD", "timeframe": "15m"},
                },
            )
            assert r_qna.status_code == 200
            b_qna = r_qna.json()
            assert b_qna["mode"] == "INFO"
            assert "2664.50" in b_qna["reply_tr"]
            assert "Yakın Destek" in b_qna["reply_tr"]
            assert "AI İşlem Seviyeleri" in b_qna["reply_tr"]
            assert "SL" in b_qna["reply_tr"] and "TP1" in b_qna["reply_tr"] and "TP2" in b_qna["reply_tr"]
            assert "grafiktesiniz (Katman:" not in b_qna["reply_tr"]

            # Portfolio & Balance Q&A ("açık işlemlerim ve bakiyem ne durumda")
            r_port = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "açık işlemlerim ve bakiyem ne durumda?",
                    "ui_context": {"route": "/test", "workspace": "TEST"},
                },
            )
            assert r_port.status_code == 200
            assert "$100.00" in r_port.json()["reply_tr"]

            # 5. "sensndç" -> Smart Clarification Recovery with interactive chips (NEVER canned robotic text)
            r_typo = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "sensndç",
                    "ui_context": {"route": "/", "workspace": "PRO", "symbol": "XAUUSD", "timeframe": "15m"},
                },
            )
            assert r_typo.status_code == 200
            b_typo = r_typo.json()
            assert b_typo["mode"] == "INFO"
            assert "Bu ifadeyi tam çözemedim" in b_typo["reply_tr"]
            assert "grafiktesiniz (Katman:" not in b_typo["reply_tr"]
            chip_labels = [c["label"] for c in b_typo["smart_chips"]]
            assert "🔌 Borsa Bağla" in chip_labels
            assert any("Analiz Et" in lbl for lbl in chip_labels)

            # 6. Clear History (`DELETE /api/assistant/history`)
            st_before = (await client.get("/api/assistant/state?route=/")).json()
            assert len(st_before["history"]) > 0
            r_del = await client.delete("/api/assistant/history")
            assert r_del.status_code == 200
            assert r_del.json()["cleared"] is True
            st_after = (await client.get("/api/assistant/state?route=/")).json()
            assert st_after["history"] == []


@pytest.mark.asyncio
async def test_runtime_llm_keys_persisted_and_wired_to_specialist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _isolated_brain_env(tmp_path, monkeypatch):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r_put = await client.put(
                "/api/settings",
                json={"groq_api_key": "gsk_test_runtime_key_123456", "groq_model": "llama-3.3-70b-versatile"},
            )
            assert r_put.status_code == 200
            assert r_put.json()["groq_api_key_set"] is True

            # Simulate fresh in-memory empty settings and verify DB runtime fallback restores it
            monkeypatch.setattr(config.settings, "groq_api_key", "")
            resolved = await resolve_effective_llm_keys()
            assert resolved["groq_api_key"] == "gsk_test_runtime_key_123456"
            assert resolved["groq_model"] == "llama-3.3-70b-versatile"
