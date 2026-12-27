"""Membership, Google OAuth CSRF state, per-user workspace isolation and server-side IP redaction (V10)."""

from __future__ import annotations

import json
import time
from urllib.parse import parse_qs, urlparse

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
import pytest

from app.auth import guard, router as auth_router, store
from app.auth.redaction import COUNCIL_TITLE_TR, SELF_HEAL_STATUS_TR, redact
from app.nova.premier_engines import PREMIER_PROJECTS


@pytest.fixture()
def auth_env(tmp_path, monkeypatch):
    monkeypatch.setenv("QE_AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("QE_AUTH_REQUIRED", "1")
    monkeypatch.setenv("SESSION_SECRET", "test-secret-0123456789abcdef")
    for k in ("ADMIN_USERNAME", "ADMIN_PASSWORD", "ADMIN_EMAIL", "GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "OAUTH_REDIRECT_BASE"):
        monkeypatch.delenv(k, raising=False)
    store.reset_for_tests()
    guard.clear_cache()
    auth_router.reset_rate_limits()
    yield
    store.reset_for_tests()
    guard.clear_cache()


def _internal_payload() -> dict:
    fams = list(PREMIER_PROJECTS)[:6]
    sig = {
        "id": "nova5-BTC/USDT-15m-1", "direction": "BUY", "entry_price": 100.0, "sl_price": 99.0, "tp1_price": 101.0,
        "tp2_price": 103.0, "tp1_r": 0.8, "tp2_r": 2.5, "quality_grade": "A", "timeframe_label_tr": "15dk",
        "specialist": fams[0], "specialist_label_tr": PREMIER_PROJECTS[fams[0]][0], "confirmed_specialists": fams[:3],
        "confirmed_family_codes": fams[:3], "decision_features": ["rsi", "adx"], "decision_trace": {"w": 0.4},
        "contributions": [{"family": fams[1], "weight": 0.3}], "dna_cell": "BTC/USDT|15m|CRYPTO_MAJOR",
        "adaptive_weight": 0.41, "sim_ctx": {"sl_atr_mult": 1.4}, "exit_profile": "V9_1_WIDE_RUNNER",
        "reason_tr": f"✦ NOVA A · {PREMIER_PROJECTS[fams[2]][0]} · {fams[2]} tetiklendi", "outcome": "TP_HIT", "realized_r": 0.8,
        "self_heal_plan": {"mode": "WICK_RETEST"}, "entry_plan": {"mode": "LIMIT_PULLBACK", "frac": 0.3},
    }
    return {
        "symbol": "BTC/USDT", "council_title_tr": "BTC/USDT · 15dk V10 Evrim Konseyi (Formasyon Değişimi)",
        "specialists": [{"family": f, "label_tr": PREMIER_PROJECTS[f][0], "params": {"len": 14}} for f in fams],
        "slot_evidence": {"oos_15pct": {"win_rate_pct": 70}}, "xray": {"codes": ["X1"]}, "ai_cortex": {"codes": ["C1"]},
        "accuracy_pct": 66.7, "profit_factor": 1.6, "resolved_count": 42,
        "self_healing": {"brain_key": "CRYPTO_BTC_LEADER", "regime_tr": "Trend", "weights": {"MOMENTUM_IMPULSE": 0.3},
                         "entry_modes": {"MOMENTUM_IMPULSE": "MARKET", "MICRO_BREAKOUT": "BODY_CLOSE_CONFIRM",
                                         "MEAN_REVERSION_PULLBACK": "BODY_CLOSE_CONFIRM"}},
        "signals": [sig], "last_signal": sig,
    }


def _mini_app() -> FastAPI:
    app = FastAPI()
    app.include_router(auth_router.router)
    app.add_middleware(guard.AuthGuardMiddleware)

    @app.get("/api/nova/signals")
    async def nova() -> dict:
        return _internal_payload()

    @app.get("/api/brain/state")
    async def brain() -> dict:
        return {"scorecard": {"n": 1}}

    @app.get("/api/system/ai-integrity-report")
    async def integ() -> dict:
        return {"passed": 5}

    @app.get("/api/health")
    async def health() -> dict:
        return {"ok": True}

    @app.websocket("/ws/stream")
    async def ws(w: WebSocket) -> None:
        await w.accept()
        await w.send_text(json.dumps({"type": "nova_update", "data": _internal_payload()}))
        await w.send_text(json.dumps({"type": "tick", "price": 1.0}))
        await w.close()

    return app


def _register(c: TestClient, username: str, password: str = "GucluSifre123", email: str | None = None) -> dict:
    r = c.post("/api/auth/register", json={"username": username, "password": password, "email": email})
    assert r.status_code == 200, r.text
    return r.json()


def test_register_login_username_and_email_logout(auth_env):
    c = TestClient(_mini_app())
    out = _register(c, "Ayse.Trader", email="ayse@example.com")
    assert out["user"]["username"] == "ayse.trader" and out["user"]["plan_tier"] == "free" and out["user"]["role"] == "user"
    row = store._db().execute("SELECT password_hash FROM users WHERE username = 'ayse.trader'").fetchone()
    assert row["password_hash"].startswith("$argon2id$") and "GucluSifre123" not in row["password_hash"]
    tok_row = store._db().execute("SELECT token_hash FROM user_sessions").fetchone()
    assert tok_row["token_hash"] == store.hash_token(out["token"])  # only the SHA-256 is stored
    me = c.get("/api/auth/me").json()
    assert me["user"]["plan_label_tr"] == "Ücretsiz · Sınırsız Üyelik"
    c2 = TestClient(_mini_app())
    assert c2.post("/api/auth/login", json={"identifier": "AYSE.TRADER", "password": "GucluSifre123"}).status_code == 200
    c3 = TestClient(_mini_app())
    r = c3.post("/api/auth/login", json={"identifier": "ayse@example.com", "password": "GucluSifre123"})
    assert r.status_code == 200
    bearer = r.json()["token"]
    assert TestClient(_mini_app()).get("/api/nova/signals", headers={"Authorization": f"Bearer {bearer}"}).status_code == 200
    assert c3.post("/api/auth/logout").status_code == 200
    guard.clear_cache()
    # after logout the old token is only a guest: member areas close, the redacted terminal stays open
    assert TestClient(_mini_app()).get("/api/workspace", headers={"Authorization": f"Bearer {bearer}"}).status_code == 401
    assert TestClient(_mini_app()).get("/api/nova/signals", headers={"Authorization": f"Bearer {bearer}"}).json()["specialists"] == []
    assert c.post("/api/auth/register", json={"username": "ayse.trader", "password": "GucluSifre123"}).status_code == 409
    assert c.post("/api/auth/register", json={"username": "x", "password": "GucluSifre123"}).status_code == 400
    assert c.post("/api/auth/register", json={"username": "kisa", "password": "123"}).status_code == 400


def test_login_brute_force_rate_limit(auth_env):
    c = TestClient(_mini_app())
    _register(c, "mehmet")
    for _ in range(5):
        assert c.post("/api/auth/login", json={"identifier": "mehmet", "password": "yanlis-sifre"}).status_code == 401
    r = c.post("/api/auth/login", json={"identifier": "mehmet", "password": "GucluSifre123"})
    assert r.status_code == 429 and "15 dakika" in r.json()["message_tr"]


def test_session_expiry_and_unauthenticated_access(auth_env):
    c = TestClient(_mini_app())
    assert c.get("/api/health").status_code == 200  # public
    r = c.get("/api/nova/signals")  # V11: guests open the terminal, redacted exactly like members
    assert r.status_code == 200 and r.json()["specialists"] == [] and r.json()["council_title_tr"] == COUNCIL_TITLE_TR
    r = c.get("/api/workspace")
    assert r.status_code == 401 and r.json()["auth_required"] is True and "ücretsiz" in r.json()["message_tr"]
    assert c.post("/api/nova/signals").status_code == 401  # guests are read-only
    u = store.create_user("zeynep", "GucluSifre123")
    tok, _ = store.create_session(u["id"], ttl_sec=1)
    h = {"Authorization": f"Bearer {tok}"}
    assert TestClient(_mini_app()).get("/api/workspace", headers=h).status_code == 200
    guard.clear_cache()
    time.sleep(1.2)
    assert TestClient(_mini_app()).get("/api/workspace", headers=h).status_code == 401


def test_strict_redaction_for_members_and_403s(auth_env):
    c = TestClient(_mini_app())
    _register(c, "uye1")
    body = c.get("/api/nova/signals").json()
    raw = json.dumps(body, ensure_ascii=False)
    for code, spec in PREMIER_PROJECTS.items():
        if len(code) >= 5:
            assert code not in raw, code
        assert spec[0] not in raw, spec[0]
    assert body["council_title_tr"] == COUNCIL_TITLE_TR
    assert body["specialists"] == [] and body["slot_evidence"] == {} and body["xray"] == {} and body["ai_cortex"] == {}
    assert body["self_healing"] == {"active": True, "status_tr": SELF_HEAL_STATUS_TR, "regime_tr": "Trend",
                                    "entry_mode_tr": "Gövde kapanışı onaylı giriş"}
    s = body["signals"][0]
    assert s["confirmed_specialists"] == [] and s["decision_features"] == [] and s["sim_ctx"] == {} and s["dna_cell"] == ""
    assert s["specialist"] == "QUANTUM_AI" and s["reason_tr"].startswith("✦ Quantum AI") and s["entry_mode_tr"] == "Limit geri çekilme girişi"
    assert (s["direction"], s["sl_price"], s["tp1_price"], s["tp2_price"]) == ("BUY", 99.0, 101.0, 103.0)
    assert body["accuracy_pct"] == 66.7 and body["profit_factor"] == 1.6 and body["resolved_count"] == 42
    for p in ("/api/brain/state", "/api/system/ai-integrity-report"):
        r = c.get(p)
        assert r.status_code == 403 and "yöneticilere" in r.json()["message_tr"]
    with c.websocket_connect("/ws/stream") as w:
        first = w.receive_text()
        tick = json.loads(w.receive_text())
    assert all(code not in first for code in PREMIER_PROJECTS if len(code) >= 5)
    assert json.loads(first)["data"]["council_title_tr"] == COUNCIL_TITLE_TR and tick == {"type": "tick", "price": 1.0}


def test_admin_bootstrap_full_access(auth_env, monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", "yonetici")
    monkeypatch.setenv("ADMIN_PASSWORD", "Admin-Sifre-987")
    assert store.bootstrap_admin_from_env() == "created"
    assert store.bootstrap_admin_from_env() == "updated"
    c = TestClient(_mini_app())
    r = c.post("/api/auth/login", json={"identifier": "yonetici", "password": "Admin-Sifre-987"})
    assert r.status_code == 200 and r.json()["user"]["role"] == "admin" and r.json()["user"]["badge_tr"] == "Yönetici"
    body = c.get("/api/nova/signals").json()
    assert body == _internal_payload()  # admins see everything
    assert c.get("/api/brain/state").status_code == 200 and c.get("/api/system/ai-integrity-report").status_code == 200
    guest_ws = TestClient(_mini_app())  # V11: guests stream the live chart, every frame redacted
    with guest_ws.websocket_connect("/ws/stream") as w:
        first = w.receive_text()
    assert all(code not in first for code in PREMIER_PROJECTS if len(code) >= 5)
    assert json.loads(first)["data"]["council_title_tr"] == COUNCIL_TITLE_TR
    assert guest_ws.get("/api/brain/state").status_code == 403


def test_google_oauth_start_callback_and_csrf(auth_env, monkeypatch):
    c = TestClient(_mini_app())
    prov = c.get("/api/auth/oauth/providers").json()["providers"][0]
    assert prov["available"] is False and "yapılandırılmadı" in prov["notice_tr"]
    r = c.get("/api/auth/oauth/google/start", follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == "/?auth_notice=google_unavailable"

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("OAUTH_REDIRECT_BASE", "https://qe.example")
    r = c.get("/api/auth/oauth/google/start", follow_redirects=False)
    assert r.status_code == 302
    loc = urlparse(r.headers["location"])
    q = parse_qs(loc.query)
    assert loc.netloc == "accounts.google.com" and q["redirect_uri"] == ["https://qe.example/api/auth/oauth/google/callback"]
    state = q["state"][0]

    async def fake_exchange(code, redirect_uri, cfg):
        assert code == "abc" and cfg["client_id"].startswith("cid")
        return {"sub": "g-123", "email": "Gmail.User@gmail.com", "email_verified": True, "name": "Gmail User"}

    monkeypatch.setattr(auth_router, "_google_exchange", fake_exchange)
    bad = TestClient(_mini_app()).get(f"/api/auth/oauth/google/callback?code=abc&state={state}", follow_redirects=False)
    assert bad.headers["location"] == "/?auth_notice=oauth_state_invalid"  # no CSRF cookie in that browser
    forged = c.get("/api/auth/oauth/google/callback?code=abc&state=" + state[:-3] + "AAA", follow_redirects=False)
    assert forged.headers["location"] == "/?auth_notice=oauth_state_invalid"
    ok = c.get(f"/api/auth/oauth/google/callback?code=abc&state={state}", follow_redirects=False)
    assert ok.status_code == 302 and ok.headers["location"] == "/?auth_notice=oauth_ok"
    me = c.get("/api/auth/me").json()["user"]
    assert me["email"] == "gmail.user@gmail.com" and me["username"] == "gmail.user"
    # same Google account again -> same member, no duplicate
    assert store.upsert_oauth_user("google", "g-123", "gmail.user@gmail.com", "x")["id"] == me["id"]


def test_workspace_isolation_and_usage_affinity(auth_env):
    a, b = TestClient(_mini_app()), TestClient(_mini_app())
    _register(a, "kullanici_a")
    _register(b, "kullanici_b")
    r = a.put("/api/workspace", json={"workspace": {"overlay_toggles": {"nova": True}, "heikin_ashi": True},
                                      "usage_events": [{"kind": "pair", "key": "XAUUSD"}, {"kind": "pair", "key": "XAUUSD"}, {"kind": "tf", "key": "15m"}]})
    assert r.status_code == 200 and r.json()["saved_tr"] == "Düzen Kaydedildi ✓"
    assert a.get("/api/workspace").json()["workspace"] == {"overlay_toggles": {"nova": True}, "heikin_ashi": True}
    assert a.get("/api/workspace").json()["usage_stats"]["pair"]["XAUUSD"] == 2
    assert b.get("/api/workspace").json()["workspace"] == {}  # isolated per member
    a.put("/api/workspace", json={"workspace": {"lot_mode": "USD"}})
    assert a.get("/api/workspace").json()["workspace"]["heikin_ashi"] is True  # partial merge
    assert a.delete("/api/workspace").json()["workspace"] == {}
    assert TestClient(_mini_app()).get("/api/workspace").status_code == 401


def test_redaction_keeps_container_types():
    out = redact({"specialists": [{"a": 1}], "dna_features": {"x": True}, "weights": {"a": 0.2}, "plain": [1, 2], "n": 3})
    assert out == {"specialists": [], "dna_features": {}, "weights": {}, "plain": [1, 2], "n": 3}


def test_production_app_is_guarded(auth_env):
    from app.main import app

    c = TestClient(app)
    for p in ("/api/workspace", "/api/autopilot/state", "/api/alerts/triggers", "/api/assistant/x", "/api/execution/state"):
        assert c.get(p).status_code == 401, p  # member areas need a (free) account
    assert c.get("/api/test-workspace/state").status_code == 200  # guests view live simulation proof (redacted)
    for p in ("/api/personal/trades", "/api/sim/quick-enter", "/api/simulation/x", "/api/test-workspace/config"):
        assert c.post(p, json={}).status_code == 401, p  # guests cannot trade, mutate sim config, or run bots
    assert c.get("/api/brain/state").status_code == 403
    u = store.create_user("uye_prod", "GucluSifre123")
    tok, _ = store.create_session(u["id"])
    h = {"Authorization": f"Bearer {tok}"}
    for p in ("/api/brain/state", "/api/system/ai-integrity-report", "/api/nova/self-healing", "/api/backtest/runs",
              "/api/research/x", "/api/test-workspace/backtest", "/api/veteran/x", "/api/nova/ai-diagnose",
              "/api/nova/evolution-log", "/api/nova/self-healing/series"):
        assert c.get(p, headers=h).status_code == 403, p
    assert c.get("/api/auth/oauth/providers").status_code == 200
