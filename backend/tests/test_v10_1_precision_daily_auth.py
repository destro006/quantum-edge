"""NOVA V10.1: strict entry plans, precision exits, causal meta gate (lookahead = 0), daily accuracy governor,
Google Identity Services credential login, ADMIN_EMAIL auto-admin, admin member management and its 403 guard."""

from __future__ import annotations

import asyncio
import copy
import time
import zlib
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

import numpy as np
import pytest

from app.auth import guard, router as auth_router, store
from app.auth.redaction import redact
from app.nova import daily_accuracy_governor as gov
from app.nova.precision_meta_gate import apply_meta_gate, score_candidates
from app.nova.simulator import (
    DEFAULT_NOVA_EXIT,
    PRECISION_65_SCALP_EXIT,
    PRECISION_BALANCED_EXIT,
    apply_exit_override,
    exit_override_sl_floor,
    simulate_nova_candidate_at,
)

T0 = 1_700_000_000


# ----------------------------------------------------------------------------------------------------------------
# simulator: strict entry plans
# ----------------------------------------------------------------------------------------------------------------
def _x(o, h, l, c, step=300):
    n = len(c)
    return {"t": np.array([T0 + step * i for i in range(n)], dtype=np.int64), "o": np.asarray(o, float), "h": np.asarray(h, float),
            "lo": np.asarray(l, float), "c": np.asarray(c, float), "atr": np.full(n, 1.0), "v": np.full(n, 100.0), "adx": np.full(n, 25.0)}


def _flat(n=40, px=100.0):
    return [px] * n, [px + 0.2] * n, [px - 0.2] * n, [px] * n


def _sim(x, idx, d, mode, **kw):
    return simulate_nova_candidate_at(idx, d, 0.5, x, timeframe="5m", cost_rate=0.0, decimals=4, exit_plan=DEFAULT_NOVA_EXIT,
                                      warmup_bars=5, entry_mode=mode, **kw)


def test_body_close_strict_confirms_cancels_and_stays_pending():
    o, h, l, c = _flat()
    idx = 10
    # bar 11 closes below the signal close, bar 12 closes above -> fill at open of bar 13
    c[11], c[12] = 99.9, 100.4
    h[12] = 100.5
    o[13] = 100.45
    x = _x(o, h, l, c)
    s = _sim(x, idx, 1, "BODY_CLOSE_STRICT", entry_wait_bars=3)
    assert s is not None and s["entry_fill"] == "CONFIRM" and s["entry_price"] == pytest.approx(100.45)

    # the stop trades before any confirmation -> cancelled, nothing booked
    o, h, l, c = _flat()
    risk_px = 0.5 * 4.2  # sl_atr_mult x ATR x 5m structural scale -> far below; force a deep wick
    l[11] = 100.0 - risk_px - 1.0
    c[12] = 100.8
    x = _x(o, h, l, c)
    assert _sim(x, idx, 1, "BODY_CLOSE_STRICT", entry_wait_bars=3) is None

    # no confirmation inside the window -> cancelled (never a late market fill)
    o, h, l, c = _flat()
    x = _x(o, h, l, c)
    assert _sim(x, idx, 1, "BODY_CLOSE_STRICT", entry_wait_bars=3) is None
    legacy = _sim(x, idx, 1, "BODY_CLOSE_CONFIRM", entry_wait_bars=3)
    assert legacy is not None and legacy["entry_fill"] == "FALLBACK_MARKET"  # the old behaviour, kept for old slots

    # window still open on the newest bars -> pending order, OPEN signal
    o, h, l, c = _flat(12)
    x = _x(o, h, l, c)
    s = _sim(x, 10, 1, "BODY_CLOSE_STRICT", entry_wait_bars=3)
    assert s is not None and s["outcome"] == "OPEN" and s["entry_fill"] == "PENDING"


def test_limit_pullback_strict_fills_expires_and_books_same_bar_stop():
    o, h, l, c = _flat()
    idx = 10
    x = _x(o, h, l, c)
    assert _sim(x, idx, 1, "LIMIT_PULLBACK_STRICT", entry_frac=0.3, entry_wait_bars=3) is None  # never touched -> expired
    assert _sim(x, idx, 1, "LIMIT_PULLBACK", entry_frac=0.3, entry_wait_bars=3)["entry_fill"] == "FALLBACK_MARKET"

    risk = 0.5 * 1.0 * 4.2
    limit = 100.0 - 0.3 * risk
    o, h, l, c = _flat()
    l[12] = limit - 0.01
    x = _x(o, h, l, c)
    s = _sim(x, idx, 1, "LIMIT_PULLBACK_STRICT", entry_frac=0.3, entry_wait_bars=3)
    assert s is not None and s["entry_fill"] == "LIMIT" and s["entry_price"] == pytest.approx(limit, abs=1e-3)

    o, h, l, c = _flat()
    l[12] = 100.0 - risk - 0.5  # the same bar touches the limit AND the stop -> filled, then stopped (stop first)
    x = _x(o, h, l, c)
    s = _sim(x, idx, 1, "LIMIT_PULLBACK_STRICT", entry_frac=0.3, entry_wait_bars=3)
    assert s is not None and s["outcome"] == "SL_HIT" and s["net_r"] == pytest.approx(-1.0, abs=1e-6)


def test_precision_exit_profiles_and_scalp_stop_floor():
    bal = apply_exit_override(DEFAULT_NOVA_EXIT, "PRECISION_BALANCED")
    assert bal is PRECISION_BALANCED_EXIT and (bal.tp1_r, bal.tp1_part, bal.lock_cost_plus_r, bal.tp2_r, bal.be_trigger_r) == (0.95, 0.60, 0.20, 2.20, 0.75)
    sc = apply_exit_override(DEFAULT_NOVA_EXIT, "PRECISION_65_SCALP")
    assert sc is PRECISION_65_SCALP_EXIT and (sc.tp1_r, sc.tp1_part, sc.lock_cost_plus_r, sc.tp2_r, sc.be_trigger_r) == (0.85, 0.70, 0.25, 1.90, 0.70)
    assert exit_override_sl_floor("PRECISION_65_SCALP", "5m") == 1.35 and exit_override_sl_floor("PRECISION_65_SCALP", "1h") == 0.0
    assert apply_exit_override(DEFAULT_NOVA_EXIT, None) is DEFAULT_NOVA_EXIT


# ----------------------------------------------------------------------------------------------------------------
# precision meta gate: lookahead = 0
# ----------------------------------------------------------------------------------------------------------------
def _synthetic(n_bars=3000, n_sig=160, seed=7):
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, 0.3, n_bars))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.random(n_bars) * 0.3
    l = np.minimum(o, c) - rng.random(n_bars) * 0.3
    x = {"t": np.array([T0 + 300 * i for i in range(n_bars)], dtype=np.int64), "o": o, "h": h, "lo": l, "c": c,
         "v": 100 + rng.random(n_bars) * 50, "adx": 15 + rng.random(n_bars) * 30}
    idxs = sorted(rng.choice(np.arange(100, n_bars - 40), n_sig, replace=False))
    sigs = []
    fams = ["WAVE_PULLBACK", "SMC_LIQ_SWEEP", "SQUEEZE"]
    for i in idxs:
        hold = int(rng.integers(2, 30))
        win = bool(rng.random() < (0.65 if x["adx"][i] > 30 else 0.4))
        sigs.append({"bar_ts": int(x["t"][i]), "direction": "BUY" if rng.random() < 0.5 else "SELL", "specialist": fams[i % 3],
                     "confirmed_family_codes": fams[: 1 + i % 2], "htf_aligned": bool(i % 2), "tp1_r": 0.9, "cost_r": 0.05,
                     "outcome": "TP_HIT" if win else "SL_HIT", "realized_r": 0.8 if win else -1.0,
                     "resolved_ts": int(x["t"][i] + 300 * (hold + 1)), "sim_ctx": {"bar_idx": int(i)}})
    return x, sigs


def test_meta_gate_is_causal_prefix_invariant():
    x, sigs = _synthetic()
    full = score_candidates(sigs, x, tf_sec=300)
    assert sum(p is not None for p in full) > 50
    cut_ts = sigs[120]["bar_ts"]
    n_cut = int(np.searchsorted(x["t"], cut_ts))
    x_pre = {k: v[:n_cut] for k, v in x.items()}
    prefix = []
    for s in sigs:
        if s["bar_ts"] >= cut_ts:
            continue
        s2 = copy.deepcopy(s)
        if s2["resolved_ts"] > cut_ts:  # not resolved yet at the cut: the world only knows it is open
            s2.update({"outcome": "OPEN", "realized_r": 0.0, "resolved_ts": None})
        prefix.append(s2)
    pre = score_candidates(prefix, x_pre, tf_sec=300)
    for k, s in enumerate(prefix):
        # every decision made before the cut is identical whether or not the future exists
        assert pre[k] == full[k], (k, pre[k], full[k])
    kept, info = apply_meta_gate(sigs, x, tf_sec=300, p_min=0.55)
    assert info["active"] and info["filtered"] + info["kept"] == len(sigs)
    kept_live, info_live = apply_meta_gate(copy.deepcopy(sigs), x, tf_sec=300, p_min=0.55, active_from_ts=cut_ts)
    assert all(s["bar_ts"] >= cut_ts or "x" for s in kept_live)
    assert sum(1 for s in kept_live if s["bar_ts"] < cut_ts) == sum(1 for s in sigs if s["bar_ts"] < cut_ts)  # history unchanged


# ----------------------------------------------------------------------------------------------------------------
# daily accuracy governor
# ----------------------------------------------------------------------------------------------------------------
def _sig(ts, win, cut):
    return {"bar_ts": ts, "direction": "BUY", "outcome": "TP_HIT" if win else "SL_HIT", "realized_r": 0.9 if win else -1.0,
            "resolved_ts": ts + 600}


def test_daily_governor_measures_classifies_feeds_and_dedupes(tmp_path):
    now = time.time()
    cut = int(now - 40 * 86400)
    store_ = gov.GovernorStore(tmp_path / "nova.db")
    g = gov.DailyNovaAccuracyGovernor(store_)
    specs = [SimpleNamespace(symbol="AAA/USDT"), SimpleNamespace(symbol="BBB/USDT")]

    def series(sym, tf):
        wr = {"AAA/USDT": 0.45, "BBB/USDT": 0.75}[sym]
        rng = np.random.default_rng(zlib.crc32(f"{sym}|{tf}".encode()))  # deterministic (hash() is salted per process)
        return [_sig(int(now - 25 * 86400 + 3600 * k), bool(rng.random() < wr), cut) for k in range(60)] + [
            _sig(int(cut - 86400 * 3), True, cut)]  # pre-cutoff signal: in-sample, never counted

    calls = {"feed": 0}

    async def evaluate(spec, tf):
        if tf == "4h" and spec.symbol == "BBB/USDT":
            return None
        return {"signals": series(spec.symbol, tf), "calibration_cutoff_ts": cut}

    async def load_x(spec, tf):
        calls["feed"] += 1
        return None  # no market context in the unit test: only the measurement + dedupe path

    out = asyncio.run(g.run_once(evaluate, specs=specs, trigger="test", load_x=load_x, now=now))
    assert out["ok"] and out["cells"] == 14 and out["status_counts"].get("VERİ_YOK") == 1
    rep = store_.latest_report()
    a1 = next(c for c in rep["cells"] if c["cell"] == "AAA/USDT|1m")
    assert a1["status"] == "ACİL_İYİLEŞTİRME" and a1["fed"] and a1["stats"]["30g"]["count"] == 60  # cutoff respected
    b1 = next(c for c in rep["cells"] if c["cell"] == "BBB/USDT|1m")
    assert b1["status"] in ("HEDEF_TUTTU", "HEDEF_70")
    fed_first = calls["feed"]
    assert fed_first >= 7
    out2 = asyncio.run(g.run_once(evaluate, specs=specs, trigger="test", load_x=load_x, now=now))
    assert calls["feed"] == fed_first  # SHA-1 digest unchanged -> not fed again
    assert gov.classify({"count": 5, "win_rate_pct": 90}) == "YETERSİZ_VERİ"
    assert gov.classify({"count": 20, "win_rate_pct": 65}) == "HEDEF_70"
    nr = gov.next_run_ts(now)
    assert 0 < nr - now <= 86400 and time.gmtime(nr).tm_hour == 0 and time.gmtime(nr).tm_min == 15
    store_.prune(now + 400 * 86400)
    assert store_.latest_report()["cells"] == []
    assert out2["ok"]


def test_governor_meta_gate_trial_needs_evidence():
    x, sigs = _synthetic(n_sig=30)
    r = gov.meta_gate_trial(sigs, x, tf_sec=300)
    assert r["promote"] is False


# ----------------------------------------------------------------------------------------------------------------
# auth: Google Identity Services, ADMIN_EMAIL, admin member management, 403 guard
# ----------------------------------------------------------------------------------------------------------------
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


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(auth_router.router)
    app.add_middleware(guard.AuthGuardMiddleware)

    @app.get("/api/nova/daily-accuracy-report")
    async def rep() -> dict:
        return {"ok": True, "cells": []}

    @app.get("/api/nova/signals")
    async def nova() -> dict:
        return {"meta_gate": {"p_min": 0.58}, "signals": [{"meta_p": 0.61, "direction": "BUY", "reason_tr": "x"}],
                "min_confluence": 2, "entry_policy": {"mode": "BODY_CLOSE_STRICT"}}

    return app


def _gis(monkeypatch, info):
    async def fake(credential, client_id):
        assert credential == "header.payload.signature-xxxxxxxxxxxx"
        return dict(info)

    monkeypatch.setattr(auth_router, "_google_verify_id_token", fake)


def test_google_identity_services_credential_with_client_id_only(auth_env, monkeypatch):
    c = TestClient(_app())
    p = c.get("/api/auth/oauth/providers").json()["providers"][0]
    assert p["available"] is False and p["gis_available"] is False
    assert c.post("/api/auth/oauth/google/credential", json={"credential": "header.payload.signature-xxxxxxxxxxxx"}).status_code == 503
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid-1.apps.googleusercontent.com")  # no secret at all
    p = c.get("/api/auth/oauth/providers").json()["providers"][0]
    assert p["available"] and p["gis_available"] and not p["redirect_available"] and p["client_id"].startswith("cid-1")
    good = {"aud": "cid-1.apps.googleusercontent.com", "iss": "https://accounts.google.com", "exp": str(int(time.time()) + 600),
            "sub": "g-77", "email": "Uye.Bir@gmail.com", "email_verified": "true", "name": "Üye Bir"}
    _gis(monkeypatch, {**good, "aud": "someone-else"})
    r = c.post("/api/auth/oauth/google/credential", json={"credential": "header.payload.signature-xxxxxxxxxxxx"})
    assert r.status_code == 401 and r.json()["error"] == "oauth_audience_mismatch"
    _gis(monkeypatch, {**good, "email_verified": "false"})
    assert c.post("/api/auth/oauth/google/credential", json={"credential": "header.payload.signature-xxxxxxxxxxxx"}).status_code == 401
    _gis(monkeypatch, {**good, "exp": str(int(time.time()) - 5)})
    assert c.post("/api/auth/oauth/google/credential", json={"credential": "header.payload.signature-xxxxxxxxxxxx"}).json()["error"] == "oauth_token_expired"
    _gis(monkeypatch, good)
    r = c.post("/api/auth/oauth/google/credential", json={"credential": "header.payload.signature-xxxxxxxxxxxx"})
    assert r.status_code == 200 and r.json()["ok"] and r.json()["token"] and r.json()["user"]["role"] == "user"
    assert "qe_session" in r.cookies
    assert c.get("/api/auth/me").json()["user"]["email"] == "uye.bir@gmail.com"


def test_admin_email_google_account_becomes_admin(auth_env, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid-2")
    monkeypatch.setenv("ADMIN_EMAIL", "Patron@Gmail.com")
    _gis(monkeypatch, {"aud": "cid-2", "iss": "accounts.google.com", "exp": str(int(time.time()) + 600), "sub": "g-admin",
                       "email": "patron@gmail.com", "email_verified": True})
    c = TestClient(_app())
    r = c.post("/api/auth/oauth/google/credential", json={"credential": "header.payload.signature-xxxxxxxxxxxx"})
    assert r.status_code == 200 and r.json()["user"]["role"] == "admin" and r.json()["user"]["badge_tr"] == "Yönetici"
    assert c.get("/api/admin/users").status_code == 200
    assert c.get("/api/nova/daily-accuracy-report").status_code == 200


def test_admin_user_management_and_member_403(auth_env, monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", "yonetici")
    monkeypatch.setenv("ADMIN_PASSWORD", "Admin-Sifre-987")
    store.bootstrap_admin_from_env()
    member = TestClient(_app())
    m = member.post("/api/auth/register", json={"username": "uye_bir", "password": "GucluSifre123"}).json()["user"]
    for path in ("/api/admin/users", "/api/nova/daily-accuracy-report"):
        assert member.get(path).status_code == 403
    assert member.delete(f"/api/admin/users/{m['id']}").status_code == 403
    assert member.patch(f"/api/admin/users/{m['id']}", json={"role": "admin"}).status_code == 403
    # members still get the redacted signal payload (no meta gate internals)
    body = member.get("/api/nova/signals").json()
    assert "0.58" not in str(body) and "0.61" not in str(body) and "BODY_CLOSE_STRICT" not in str(body)
    assert body["meta_gate"] == {} and body["signals"][0]["meta_p"] is None and body["signals"][0]["direction"] == "BUY"

    admin = TestClient(_app())
    a = admin.post("/api/auth/login", json={"identifier": "yonetici", "password": "Admin-Sifre-987"}).json()["user"]
    users = admin.get("/api/admin/users").json()["users"]
    assert {u["username"] for u in users} == {"yonetici", "uye_bir"}
    assert admin.patch(f"/api/admin/users/{a['id']}", json={"is_active": False}).status_code == 400  # no self lock-out
    assert admin.delete(f"/api/admin/users/{a['id']}").status_code == 400
    r = admin.patch(f"/api/admin/users/{m['id']}", json={"is_active": False, "plan_tier": "vip"})
    assert r.status_code == 200 and r.json()["user"]["is_active"] is False
    assert member.get("/api/auth/me").status_code == 401  # deactivation revokes the sessions at once
    assert admin.patch(f"/api/admin/users/{m['id']}", json={"role": "root"}).status_code == 400
    assert admin.delete(f"/api/admin/users/{m['id']}").status_code == 200
    assert [u["username"] for u in admin.get("/api/admin/users").json()["users"]] == ["yonetici"]


def test_purge_test_accounts_and_proxy_headers(auth_env):
    store.create_user("qe_canli_dogrulama", "GucluSifre123")
    store.create_user("qe_e2e_45072", "GucluSifre123")
    keep = store.create_user("gercek_uye", "GucluSifre123")
    assert store.purge_test_accounts() == 2
    assert [u["username"] for u in store.list_users()] == ["gercek_uye"] and keep["id"]
    assert store.purge_test_accounts() == 0

    app = FastAPI()

    @app.get("/probe")
    async def probe(request: auth_router.Request) -> dict:
        return {"https": auth_router._is_https(request), "base": auth_router._redirect_base(request), "ip": auth_router._client_ip(request)}

    r = TestClient(app).get("/probe", headers={"x-forwarded-proto": "https, http", "x-forwarded-host": "qe.example, internal:8000",
                                               "x-forwarded-for": "9.9.9.9, 10.0.0.2"}).json()
    assert r == {"https": True, "base": "https://qe.example", "ip": "9.9.9.9"}


def test_redaction_strips_v10_1_internals():
    out = redact({"meta_gate": {"p_min": 0.6}, "min_confluence": 2, "entry_policy": {"mode": "LIMIT_PULLBACK_STRICT"},
                  "signals": [{"meta_p": 0.7, "direction": "SELL"}]})
    s = str(out)
    assert "0.6" not in s and "0.7" not in s and "LIMIT_PULLBACK_STRICT" not in s and "SELL" in s


def test_registry_v10_1_promotions_pass_the_precision_gate_out_of_sample():
    from app.nova.engine import load_nova_registry
    from app.nova.evolution_v10 import LOCKED_CELLS

    reg = load_nova_registry()
    summ = (reg.get("summary") or {}).get("v10_1_precision60")
    if not summ:
        return  # registry not regenerated in this checkout
    assert set(summ["locked_winners"]) == set(LOCKED_CELLS)
    for cell in summ["promoted"]:
        assert cell not in LOCKED_CELLS
        slot = reg["pair_slots"][cell]
        ev = slot["evidence"]
        if str(ev["source"]).startswith("NOVA_V11"):
            continue  # replaced later by the V11 unified core (checked in test_v11_unified_core)
        assert ev["source"] == summ["protocol"] and slot["calibration_cutoff_ts"] == ev["cut_ts"] < ev["last_ts"]
        c, b = ev["oos_15pct"], ev["oos_15pct_baseline"]
        assert c["net_r"] > 0 and c["profit_factor"] >= 1.20 and c["count"] >= max(8, int(0.4 * b["count"]))
        assert c["win_rate_pct"] >= 60.0 or (c["win_rate_pct"] >= b["win_rate_pct"] + 4 and c["net_r"] > b["net_r"])
        if slot.get("meta_gate"):
            assert 0.5 <= slot["meta_gate"]["p_min"] <= 0.62
