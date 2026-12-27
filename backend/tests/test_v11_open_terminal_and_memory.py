"""V11: open (freemium) terminal for guests with server-side redaction, member-only AI / workspace areas,
admin-only internals, and an AI ledger memory that survives engine version bumps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from app.auth import guard, router as auth_router, store
from app.auth.redaction import COUNCIL_TITLE_TR
from app.nova import compatible_versions
from app.nova import ledger as L
from app.nova.premier_engines import PREMIER_PROJECTS
from tests.test_auth_workspace_and_ip_guard import _internal_payload

LEAK_CODES = [c for c in PREMIER_PROJECTS if len(c) >= 5]
LEAK_NAMES = [spec[0] for spec in PREMIER_PROJECTS.values()]
ADMIN_PATHS = ("/api/admin/users", "/api/brain/state", "/api/nova/daily-accuracy-report", "/api/nova/self-healing",
               "/api/nova/evolution-log", "/api/system/ai-integrity-report", "/api/research/x", "/api/backtest/runs",
               "/api/test-workspace/backtest", "/api/veteran/x")
MEMBER_PATHS = ("/api/autopilot/state", "/api/assistant/state", "/api/alerts/triggers", "/api/workspace")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("QE_AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("QE_AUTH_REQUIRED", "1")
    monkeypatch.setenv("SESSION_SECRET", "test-secret-0123456789abcdef")
    for k in ("ADMIN_USERNAME", "ADMIN_PASSWORD", "ADMIN_EMAIL", "GOOGLE_CLIENT_ID"):
        monkeypatch.delenv(k, raising=False)
    store.reset_for_tests()
    guard.clear_cache()
    auth_router.reset_rate_limits()
    yield
    store.reset_for_tests()
    guard.clear_cache()


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(auth_router.router)
    app.add_middleware(guard.AuthGuardMiddleware)

    for p in ("/api/nova/signals", "/api/nova/signals/bundle", "/api/nova/state"):
        app.add_api_route(p, lambda: _internal_payload(), methods=["GET"])
    app.add_api_route("/api/test-workspace/state", lambda: _internal_payload(), methods=["GET", "POST"])
    app.add_api_route("/api/market/candles", lambda: {"candles": [{"time": 1, "close": 1.0}]}, methods=["GET"])
    app.add_api_route("/api/market/instruments", lambda: {"instruments": ["BTC/USDT"]}, methods=["GET"])
    for p in MEMBER_PATHS:
        if p != "/api/workspace":
            app.add_api_route(p, lambda: {"ok": True}, methods=["GET", "POST"])
    for p in ADMIN_PATHS:
        app.add_api_route(p, lambda: {"internal": True}, methods=["GET"])

    @app.websocket("/ws/stream")
    async def ws(w: WebSocket) -> None:
        await w.accept()
        await w.send_text(json.dumps({"type": "nova_update", "data": _internal_payload()}))
        await w.close()

    return app


def _no_leak(raw: str) -> None:
    for code in LEAK_CODES:
        assert code not in raw, code
    for name in LEAK_NAMES:
        assert name not in raw, name
    # weights, rules, indicator inputs, exit / entry recipes and cell DNA of the internal payload never leave
    for k in ('"w": 0.4', "sl_atr_mult", "MOMENTUM_IMPULSE", "WICK_RETEST", "LIMIT_PULLBACK", "CRYPTO_BTC_LEADER",
              "V9_1_WIDE_RUNNER", '"len": 14', '"rsi"', '"adx"', "0.41", "BTC/USDT|15m|CRYPTO_MAJOR"):
        assert k not in raw, k


def test_guest_reads_redacted_signals_and_market_feeds(env):
    c = TestClient(_app())
    for p in ("/api/nova/signals", "/api/nova/signals/bundle", "/api/nova/state"):
        r = c.get(p)
        assert r.status_code == 200, p
        _no_leak(r.text)
        assert r.json()["council_title_tr"] == COUNCIL_TITLE_TR
        s = r.json()["signals"][0]
        assert (s["direction"], s["sl_price"], s["tp1_price"]) == ("BUY", 99.0, 101.0)  # the trade plan stays visible
    assert c.get("/api/market/candles").status_code == 200 and c.get("/api/market/instruments").status_code == 200
    with c.websocket_connect("/ws/stream") as w:
        first = w.receive_text()
    _no_leak(first)


def test_guest_gets_401_on_member_areas_and_members_get_200(env):
    guest = TestClient(_app())
    for p in MEMBER_PATHS:
        r = guest.get(p)
        assert r.status_code == 401, p
        assert r.json()["auth_required"] is True and "message_tr" in r.json()
    assert guest.post("/api/nova/signals").status_code == 401  # guests are read-only
    guest_tw = guest.get("/api/test-workspace/state")
    assert guest_tw.status_code == 200  # guests view live simulation proof, strictly redacted
    _no_leak(guest_tw.text)
    assert guest.post("/api/test-workspace/state").status_code == 401  # guest simulation writes require free membership
    member = TestClient(_app())
    assert member.post("/api/auth/register", json={"username": "uye_v11", "password": "GucluSifre123"}).status_code == 200
    for p in MEMBER_PATHS:
        assert member.get(p).status_code == 200, p
    assert member.get("/api/test-workspace/state").status_code == 200
    assert member.post("/api/test-workspace/state").status_code == 200
    _no_leak(member.get("/api/nova/signals").text)  # members get the same redaction


def test_admin_internals_are_403_for_guests_and_members(env):
    guest = TestClient(_app())
    member = TestClient(_app())
    assert member.post("/api/auth/register", json={"username": "uye_v11b", "password": "GucluSifre123"}).status_code == 200
    for p in ADMIN_PATHS:
        for c in (guest, member):
            r = c.get(p)
            assert r.status_code == 403, p
            assert "yöneticilere" in r.json()["message_tr"]


def test_production_app_opens_for_guests(env):
    from app.main import app

    c = TestClient(app)
    assert c.get("/api/brain/state").status_code == 403
    assert c.get("/api/workspace").status_code == 401
    assert c.get("/api/autopilot/state").status_code == 401


def _row(conn, rid: str, ver: str, bar_ts: int, fwd: int) -> None:
    conn.execute(
        "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction, entry_price,"
        " sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome, outcome_label_tr, realized_r,"
        " exit_reason, reason_tr, is_live_forward, created_at) VALUES"
        " (?, ?, 'BTC/USDT', '5m', ?, ?, 'BUY', 1, 0.9, 1.1, 1.2, 80, 'X', 'X', 'TP_HIT', 'K', 1.1, 'TP2', 'x', ?, 't')",
        (rid, ver, bar_ts, bar_ts + 300, fwd),
    )


def test_ledger_memory_does_not_wipe_to_zero_on_reboot_or_version_bump(tmp_path: Path):
    from app.nova import NOVA_ENGINE_VERSION

    db = tmp_path / "ledger.db"
    conn = L._connect_ledger_sync(db)
    for i in range(5):
        _row(conn, f"fwd{i}", NOVA_ENGINE_VERSION, 1000 + i * 300, 1)
        _row(conn, f"rep{i}", NOVA_ENGINE_VERSION, 9000 + i * 300, 0)
    _row(conn, "older-fwd", "NOVA_STRUCTURAL_ALPHA_V8", 500, 1)
    conn.commit()
    conn.close()
    for _ in range(3):  # three boots
        L._SCHEMA_VERIFIED_PATHS.discard(str(db))
        conn = L._connect_ledger_sync(db)
        fwd = conn.execute("SELECT COUNT(*) FROM nova_signal_ledger WHERE is_live_forward = 1").fetchone()[0]
        rep = conn.execute("SELECT COUNT(*) FROM nova_signal_ledger WHERE is_live_forward = 0").fetchone()[0]
        conn.close()
        assert fwd == 6  # every forward row of the lineage survives, the V8 one included
        assert rep == 5  # unchanged cells keep their replay rows (no boot-time wipe)
    assert "NOVA_STRUCTURAL_ALPHA_V8" in compatible_versions(NOVA_ENGINE_VERSION)


def test_v11_1_e2e_accounts_are_purged_and_members_can_delete_themselves(env):
    for u in ("qe_canli_dogrulama", "qe_e2e_45072", "v11_e2e_my2df60z", "v11_e2e_abc123", "qe_e2e_99"):
        store.create_user(u, "GucluSifre123")
    keep = store.create_user("gercek_uye", "GucluSifre123")
    lookalike = store.create_user("v11xe2e_uye", "GucluSifre123")  # "_" is literal in the prefix, never a wildcard
    assert store.purge_test_accounts() == 5
    assert sorted(u["username"] for u in store.list_users()) == ["gercek_uye", "v11xe2e_uye"] and keep["id"] and lookalike["id"]
    assert store.purge_test_accounts() == 0

    c = TestClient(_app())
    assert c.post("/api/auth/register", json={"username": "v11_e2e_selfclean", "password": "GucluSifre123"}).status_code == 200
    assert c.request("DELETE", "/api/auth/me", json={"password": "yanlis"}).status_code == 401
    r = c.request("DELETE", "/api/auth/me", json={"password": "GucluSifre123"})
    assert r.status_code == 200 and "message_tr" in r.json()
    assert c.get("/api/auth/me").status_code == 401
    assert "v11_e2e_selfclean" not in {u["username"] for u in store.list_users()}
    assert TestClient(_app()).request("DELETE", "/api/auth/me", json={"password": "x"}).status_code == 401  # guests
