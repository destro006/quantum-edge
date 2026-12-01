"""Automated tests for `Quantum Uzman` v2 Omniscient Specialist (`backend/app/assistant/`)."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import AsyncIterator

from httpx import ASGITransport, AsyncClient
import pytest

from app import config
from app.assistant.memory import specialist_memory
from app.assistant.registry import specialist_registry
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.database import init_db
from app.execution.paper_broker import paper_broker
from app.main import app
from app.market.feed import market_feed
from app.market.providers.base import Quote
from app.personal.service import personal_service


@asynccontextmanager
async def _isolated_specialist_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[BrainStorage]:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "spec_paper.db"))
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "database_url", "")
    monkeypatch.setattr(config.settings, "groq_api_key", "")
    monkeypatch.setattr(config.settings, "gemini_api_key", "")
    await init_db()
    paper_broker._invalidate_caches()

    st = BrainStorage(db_path=str(tmp_path / "spec_brain.db"), database_url="")
    await st.init()
    old_storage = brain_service.storage
    brain_service.storage = st
    personal_service._config_cache = None
    specialist_memory._last_undo_context = None
    specialist_memory._last_executed_record = None

    now_ts = float(time.time())
    for sym, px in (("XAUUSD", 2655.0), ("BTC/USDT", 65000.0), ("ETH/USDT", 3200.0), ("SOL/USDT", 155.0), ("DOGE/USDT", 0.16)):
        market_feed.quotes[sym] = Quote(
            symbol=sym,
            price=px,
            bid=px * 0.9999,
            ask=px * 1.0001,
            change_pct=0.8,
            volume_24h=50000.0,
            quote_ts=now_ts,
            received_ts=now_ts,
            provider="binance",
            provider_label="BINANCE WS",
            provider_symbol=sym,
        )

    try:
        yield st
    finally:
        brain_service.storage = old_storage
        personal_service._config_cache = None
        await st.close()


@pytest.mark.asyncio
async def test_multi_step_chained_execution_and_atomic_undo_redo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _isolated_specialist_env(tmp_path, monkeypatch):
        before_cfg = await personal_service.get_config()
        assert before_cfg["default_timeframe"] == "1d"  # Personal default: daily candles
        assert "SOL/USDT" not in before_cfg["enabled_pairs"]

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Compound casual Turkish command: pair + timeframe + multi-indicator add + pair reorder + strategy param update
            res = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": (
                        "Kişisel alanda altına geç, 15 dakikalığa al, EMA 55 ve Bollinger ekle, "
                        "SOL'u en üste taşı ve minimum R:R eşiğini 2.10 yap"
                    ),
                    "ui_context": {
                        "route": "/ozel",
                        "workspace": "PERSONAL",
                        "symbol": "ETH/USDT",
                        "timeframe": "5m",
                    },
                },
            )
            assert res.status_code == 200
            body = res.json()
            assert body["mode"] == "EXECUTED"
            assert body["undo_id"]
            assert len(body["actions"]) >= 4

            mid_cfg = await personal_service.get_config()
            assert mid_cfg["default_timeframe"] == "15m"
            assert mid_cfg["enabled_pairs"][0] == "SOL/USDT"
            assert "XAUUSD" in mid_cfg["enabled_pairs"]
            assert mid_cfg["strategy_params"]["min_rr"] == pytest.approx(2.10, abs=1e-2)
            active_types = {
                (i["type"], i.get("params", {}).get("period"))
                for i in mid_cfg["indicators_config"]
                if i["enabled"]
            }
            assert ("EMA", 55) in active_types
            assert any(t == "BOLLINGER" for t, _ in active_types)

            # 2. Atomic Undo restores exact prior state
            undo_id = body["undo_id"]
            u_res = await client.post(f"/api/assistant/undo/{undo_id}")
            assert u_res.status_code == 200
            assert u_res.json()["undone"] is True

            restored_cfg = await personal_service.get_config()
            assert restored_cfg["default_timeframe"] == before_cfg["default_timeframe"]
            assert restored_cfg["enabled_pairs"] == before_cfg["enabled_pairs"]
            assert restored_cfg["strategy_params"]["min_rr"] == pytest.approx(
                before_cfg["strategy_params"]["min_rr"], abs=1e-2
            )

            # 3. Atomic Redo re-applies exact post state
            r_res = await client.post(f"/api/assistant/redo/{undo_id}")
            assert r_res.status_code == 200
            assert r_res.json()["undone"] is False

            redone_cfg = await personal_service.get_config()
            assert redone_cfg["default_timeframe"] == "15m"
            assert redone_cfg["enabled_pairs"][0] == "SOL/USDT"
            assert redone_cfg["strategy_params"]["min_rr"] == pytest.approx(2.10, abs=1e-2)


@pytest.mark.asyncio
async def test_safety_spotlight_gates_never_execute_blindly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _isolated_specialist_env(tmp_path, monkeypatch):
        # Mark DOGE/USDT as Quarantined in PairExpectancyPruner
        old_quar = set(brain_service.pruner.quarantined_set)
        brain_service.pruner.quarantined_set.add("DOGE/USDT")
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. API Secret Entry -> Spotlight `api-credentials-group-1`
                r_api = await client.post(
                    "/api/assistant/command",
                    json={
                        "prompt": "Binance API key ve api secret anahtarımı girmek istiyorum",
                        "ui_context": {"route": "/ozel", "workspace": "PERSONAL"},
                    },
                )
                assert r_api.status_code == 200
                b_api = r_api.json()
                assert b_api["mode"] == "SPOTLIGHT"
                assert b_api["spotlight"]["target_id"] == "api-credentials-group-1"
                assert b_api["spotlight"]["route"] == "/ozel"
                assert b_api["spotlight"]["drawer"] == "trades"
                assert b_api["spotlight"]["accordion_group"] == 1

                # 2. WhatsApp QR -> Spotlight `whatsapp-qr-card`
                r_qr = await client.post(
                    "/api/assistant/command",
                    json={
                        "prompt": "WhatsApp QR kodunu nasıl eşleştiririm?",
                        "ui_context": {"route": "/ozel", "workspace": "PERSONAL"},
                    },
                )
                assert r_qr.status_code == 200
                b_qr = r_qr.json()
                assert b_qr["mode"] == "SPOTLIGHT"
                assert b_qr["spotlight"]["target_id"] == "whatsapp-qr-card"
                assert b_qr["spotlight"]["route"] == "/"
                assert b_qr["spotlight"]["tab"] == "whatsapp"

                # 3. Quarantined Pair Trade -> Never opens position; emits Spotlight
                r_quar = await client.post(
                    "/api/assistant/command",
                    json={
                        "prompt": "DOGE/USDT hemen al işlemi aç",
                        "ui_context": {"route": "/ozel", "workspace": "PERSONAL", "symbol": "DOGE/USDT"},
                    },
                )
                assert r_quar.status_code == 200
                b_quar = r_quar.json()
                assert b_quar["mode"] == "SPOTLIGHT"
                assert b_quar["spotlight"]["target_id"] == "dock-quarantine-badge"
                open_pers = await personal_service._storage().load_personal_trades(status="OPEN")
                assert len(open_pers) == 0

                # 4. Kill Switch -> Spotlight `kill-switch-control` without toggling guardrails
                before_g = await paper_broker.get_guardrails()
                r_ks = await client.post(
                    "/api/assistant/command",
                    json={
                        "prompt": "Acil durdur kill switch aktif et",
                        "ui_context": {"route": "/", "workspace": "PRO"},
                    },
                )
                assert r_ks.status_code == 200
                b_ks = r_ks.json()
                assert b_ks["mode"] == "SPOTLIGHT"
                assert b_ks["spotlight"]["target_id"] == "kill-switch-control"
                after_g = await paper_broker.get_guardrails()
                assert after_g.kill_switch_active == before_g.kill_switch_active
        finally:
            brain_service.pruner.quarantined_set = old_quar


@pytest.mark.asyncio
async def test_persistent_rules_macros_and_post_undo_learning_across_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _isolated_specialist_env(tmp_path, monkeypatch) as st:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Explicit Alias Rule: "Bundan sonra altın dediğimde 5dk aç"
            r1 = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "Bundan sonra altın dediğimde 5dk aç",
                    "ui_context": {"route": "/ozel", "workspace": "PERSONAL"},
                },
            )
            assert r1.status_code == 200
            assert r1.json()["mode"] == "LEARNED"

            # Simulate restart by re-initializing a second BrainStorage pointing to the same SQLite DB
            await st.close()
            st2 = BrainStorage(db_path=str(tmp_path / "spec_brain.db"), database_url="")
            await st2.init()
            brain_service.storage = st2

            mem_res = await client.get("/api/assistant/memory")
            assert mem_res.status_code == 200
            rules = mem_res.json()["rules"]
            assert any(r["rule_type"] == "ALIAS" and r["trigger_phrase"] == "altın" for r in rules)

            # Now say "Altına geç" without specifying timeframe -> learned rule automatically applies 5m!
            await personal_service.update_config({"default_timeframe": "1h"})
            r_apply = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "Altına geç",
                    "ui_context": {"route": "/ozel", "workspace": "PERSONAL", "symbol": "BTC/USDT", "timeframe": "1h"},
                },
            )
            assert r_apply.status_code == 200
            assert r_apply.json()["client_effects"]["select_symbol"] == "XAUUSD"
            assert r_apply.json()["client_effects"]["select_timeframe"] == "5m"

            # 2. Save Macro Shortcut & Trigger It
            r_steps = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "ETH'ye geç, 15 dakikalığa al ve VWAP ekle",
                    "ui_context": {"route": "/ozel", "workspace": "PERSONAL"},
                },
            )
            assert r_steps.json()["mode"] == "EXECUTED"
            undo_eth = r_steps.json()["undo_id"]

            r_macro = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "Bu işlemleri 'Sabah Kurulumum' kısayolu olarak kaydet",
                    "ui_context": {"route": "/ozel", "workspace": "PERSONAL"},
                },
            )
            assert r_macro.status_code == 200
            assert r_macro.json()["learned_rule"]["rule_type"] == "MACRO"

            # Undo ETH setup, then trigger 'Sabah Kurulumum' macro in 1 phrase
            await client.post(f"/api/assistant/undo/{undo_eth}")
            # Wait: doing a corrective action right after Undo ALSO tests 90s post-Undo implicit learning!
            r_corr = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "ETH'ye 4 saatlikte geç",
                    "ui_context": {"route": "/ozel", "workspace": "PERSONAL"},
                },
            )
            assert r_corr.status_code == 200
            assert r_corr.json()["learned_rule"] is not None
            assert r_corr.json()["learned_rule"]["rule_type"] == "CORRECTION"

            # Trigger saved macro 'Sabah Kurulumum'
            r_run_macro = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "Sabah Kurulumum çalıştır",
                    "ui_context": {"route": "/ozel", "workspace": "PERSONAL"},
                },
            )
            assert r_run_macro.status_code == 200
            assert r_run_macro.json()["mode"] == "EXECUTED"
            assert r_run_macro.json()["client_effects"]["select_symbol"] == "ETH/USDT"


@pytest.mark.asyncio
async def test_proactive_doctor_diagnostics_and_zero_multipart_transcribe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _isolated_specialist_env(tmp_path, monkeypatch):
        caps = specialist_registry.get_capabilities()
        assert len(caps["instruments"]) == 17
        assert "EMA" in caps["allowed_indicators"]
        assert caps["api_route_count"] >= 20

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. "Neden işlem açmadı?" -> returns real-time Turkish diagnostic report
            r_diag = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "XAUUSD neden işlem açmadı?",
                    "ui_context": {"route": "/ozel", "workspace": "PERSONAL", "symbol": "XAUUSD", "timeframe": "5m"},
                },
            )
            assert r_diag.status_code == 200
            b_diag = r_diag.json()
            assert b_diag["mode"] == "DIAGNOSIS"
            diag = b_diag["diagnosis"]
            assert diag["symbol"] == "XAUUSD"
            assert len(diag["gates"]) >= 4
            assert any(g["id"] == "feed" for g in diag["gates"])
            assert any(g["id"] == "autonomy" for g in diag["gates"])

            # 2. Pure JSON base64 voice transcription endpoint works without python-multipart
            dummy_webm = base64.b64encode(b"\x1a\x45\xdf\xa3" + b"\x00" * 64).decode("ascii")
            r_stt = await client.post(
                "/api/assistant/transcribe",
                json={
                    "audio_base64": f"data:audio/webm;base64,{dummy_webm}",
                    "mime_type": "audio/webm",
                    "locale": "tr",
                },
            )
            assert r_stt.status_code == 200
            stt_body = r_stt.json()
            assert "status" in stt_body
            assert stt_body["status"] in ("NO_CLOUD_STT_KEY", "TRANSCRIBED")
