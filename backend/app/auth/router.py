"""Membership API: register, login (username or e-mail), logout, me, Google OAuth (OIDC), workspace sync."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import os
import secrets
import time
from typing import Any, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse
import httpx
from pydantic import BaseModel, Field

from app.auth import store
from app.auth.guard import SESSION_COOKIE, auth_required, clear_cache, request_user, token_from_scope, user_from_token

router = APIRouter(tags=["auth"])

FREE_NOTE_TR = "Şu anda tüm üyelik özellikleri ücretsiz ve sınırsızdır."
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
OAUTH_STATE_COOKIE = "qe_oauth_state"
OAUTH_STATE_TTL = 600

_fail_lock = asyncio.Lock()
_failures: dict[str, list[float]] = {}
FAIL_WINDOW_SEC = 900
FAIL_MAX_PER_IDENT = 5
FAIL_MAX_PER_IP = 25
_ephemeral_secret = secrets.token_bytes(32)


class RegisterIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)
    email: Optional[str] = Field(default=None, max_length=254)
    display_name: Optional[str] = Field(default=None, max_length=64)


class LoginIn(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=256)


class WorkspaceIn(BaseModel):
    workspace: Optional[dict[str, Any]] = None
    usage_events: Optional[list[dict[str, Any]]] = None


def _secret() -> bytes:
    s = os.getenv("SESSION_SECRET") or ""
    return s.encode("utf-8") if len(s) >= 16 else _ephemeral_secret


def _first_hdr(request: Request, name: str) -> str:
    """First hop of a (possibly comma-separated) proxy header: 'https, http' -> 'https'."""
    return (request.headers.get(name) or "").split(",")[0].strip()


def _client_ip(request: Request) -> str:
    xff = _first_hdr(request, "x-forwarded-for")
    if xff:
        return xff[:64]
    return (request.headers.get("x-real-ip") or (request.client.host if request.client else "") or "")[:64]


def _proto(request: Request) -> str:
    return (_first_hdr(request, "x-forwarded-proto") or request.url.scheme or "http").lower()


def _is_https(request: Request) -> bool:
    return _proto(request) == "https"


def _set_session_cookie(resp: Any, request: Request, token: str, exp: int) -> None:
    resp.set_cookie(SESSION_COOKIE, token, max_age=max(0, exp - int(time.time())), httponly=True, secure=_is_https(request),
                    samesite="lax", path="/")


def _err(e: store.AuthError) -> JSONResponse:
    return JSONResponse({"ok": False, "error": e.code, "message_tr": e.message_tr}, status_code=e.status)


async def _rate_limited(keys: list[tuple[str, int]]) -> bool:
    now = time.time()
    async with _fail_lock:
        for k, cap in keys:
            hist = [t for t in _failures.get(k, []) if now - t < FAIL_WINDOW_SEC]
            _failures[k] = hist
            if len(hist) >= cap:
                return True
    return False


async def _record_failure(keys: list[str]) -> None:
    now = time.time()
    async with _fail_lock:
        for k in keys:
            _failures.setdefault(k, []).append(now)
        if len(_failures) > 20000:
            _failures.clear()


async def _clear_failures(key: str) -> None:
    async with _fail_lock:
        _failures.pop(key, None)


def reset_rate_limits() -> None:
    _failures.clear()


def _session_payload(user: dict[str, Any], token: str, exp: int) -> dict[str, Any]:
    return {"ok": True, "user": user, "token": token, "expires_at": exp, "free_note_tr": FREE_NOTE_TR}


@router.post("/api/auth/register")
async def register(body: RegisterIn, request: Request) -> Any:
    ip = _client_ip(request)
    if await _rate_limited([(f"reg:{ip}", 20)]):
        return JSONResponse({"ok": False, "error": "rate_limited", "message_tr": "Çok fazla deneme yapıldı. Lütfen biraz sonra tekrar deneyin."}, 429)
    try:
        user = await asyncio.to_thread(store.create_user, body.username, body.password, email=body.email, display_name=body.display_name)
    except store.AuthError as e:
        await _record_failure([f"reg:{ip}"])
        return _err(e)
    token, exp = await asyncio.to_thread(store.create_session, user["id"], ip_hint=ip, user_agent=request.headers.get("user-agent", ""))
    resp = JSONResponse(_session_payload(user, token, exp))
    _set_session_cookie(resp, request, token, exp)
    return resp


@router.post("/api/auth/login")
async def login(body: LoginIn, request: Request) -> Any:
    ip = _client_ip(request)
    ident = body.identifier.strip().lower()
    k_id, k_ip = f"id:{ident}", f"ip:{ip}"
    if await _rate_limited([(k_id, FAIL_MAX_PER_IDENT), (k_ip, FAIL_MAX_PER_IP)]):
        return JSONResponse({"ok": False, "error": "rate_limited",
                             "message_tr": "Çok fazla hatalı giriş denemesi. Güvenliğiniz için 15 dakika sonra tekrar deneyin."}, 429)
    try:
        user = await asyncio.to_thread(store.authenticate, ident, body.password)
    except store.AuthError as e:
        await _record_failure([k_id, k_ip])
        return _err(e)
    await _clear_failures(k_id)
    token, exp = await asyncio.to_thread(store.create_session, user["id"], ip_hint=ip, user_agent=request.headers.get("user-agent", ""))
    resp = JSONResponse(_session_payload(user, token, exp))
    _set_session_cookie(resp, request, token, exp)
    return resp


@router.post("/api/auth/logout")
async def logout(request: Request) -> Any:
    tok = token_from_scope(request.scope)
    if tok:
        await asyncio.to_thread(store.revoke_session, tok)
        clear_cache()
    resp = JSONResponse({"ok": True, "message_tr": "Çıkış yapıldı."})
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp


class DeleteAccountBody(BaseModel):
    password: str = ""


@router.delete("/api/auth/me")
async def delete_me(body: DeleteAccountBody, request: Request) -> Any:
    """Account deletion by the member (also used by the live checks to leave no test account behind)."""
    tok = token_from_scope(request.scope)
    user = await user_from_token(tok)
    if user is None:
        return JSONResponse({"ok": False, "auth_required": True, "message_tr": "Oturum açık değil."}, 401)
    try:
        await asyncio.to_thread(store.delete_own_account, str(user["id"]), body.password)
    except store.AuthError as e:
        return _err(e)
    clear_cache()
    resp = JSONResponse({"ok": True, "message_tr": "Hesabınız ve kayıtlı düzeniniz silindi."})
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp


@router.get("/api/auth/me")
async def me(request: Request) -> Any:
    if not auth_required():
        return {"ok": True, "auth_required": False, "free_note_tr": FREE_NOTE_TR,
                "user": {"id": "local", "username": "yerel", "display_name": "Yerel Yönetici", "role": "admin", "is_admin": True,
                         "plan_tier": "free", "plan_label_tr": "Yönetici · Tam Erişim", "badge_tr": "Yönetici", "initials": "YY"}}
    user = await user_from_token(token_from_scope(request.scope))
    if user is None:
        return JSONResponse({"ok": False, "auth_required": True, "message_tr": "Oturum açık değil."}, 401)
    return {"ok": True, "auth_required": True, "user": user, "free_note_tr": FREE_NOTE_TR}


GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
GOOGLE_ISSUERS = ("accounts.google.com", "https://accounts.google.com")
GOOGLE_UNAVAILABLE_TR = "Google ile giriş henüz yapılandırılmadı. Şimdilik kullanıcı adı ve şifre ile hızlıca üye olabilirsiniz."


def _google_client_id() -> str:
    return (os.getenv("GOOGLE_CLIENT_ID") or "").strip()


def _google_cfg() -> Optional[dict[str, str]]:
    """Redirect (authorization-code) flow: needs the client id AND secret."""
    cid = _google_client_id()
    sec = (os.getenv("GOOGLE_CLIENT_SECRET") or "").strip()
    if not cid or not sec:
        return None
    return {"client_id": cid, "client_secret": sec}


def _redirect_base(request: Request) -> str:
    base = (os.getenv("OAUTH_REDIRECT_BASE") or "").strip().rstrip("/")
    if base:
        return base
    host = _first_hdr(request, "x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{_proto(request)}://{host}"


@router.get("/api/auth/oauth/providers")
async def oauth_providers() -> Any:
    cid = _google_client_id()
    redirect_ok = _google_cfg() is not None
    gis_ok = bool(cid)
    return {"providers": [{"id": "google", "label_tr": "Google (Gmail) ile Hızlı Giriş / Kayıt", "available": redirect_ok or gis_ok,
                           "redirect_available": redirect_ok, "gis_available": gis_ok, "client_id": cid or None,
                           "notice_tr": None if (redirect_ok or gis_ok) else GOOGLE_UNAVAILABLE_TR}],
            "free_note_tr": FREE_NOTE_TR}


class GoogleCredentialIn(BaseModel):
    credential: str = Field(min_length=20, max_length=4096)


async def _google_verify_id_token(credential: str, client_id: str) -> dict[str, Any]:
    """Google Identity Services ID token check via Google's tokeninfo endpoint (signature verified by Google)."""
    async with httpx.AsyncClient(timeout=10.0) as cli:
        r = await cli.get(GOOGLE_TOKENINFO_URL, params={"id_token": credential})
        r.raise_for_status()
        return r.json()


def check_google_claims(info: dict[str, Any], client_id: str, now: Optional[float] = None) -> Optional[str]:
    """Returns an error code, or None when the claims are acceptable."""
    if str(info.get("aud") or "") != client_id:
        return "oauth_audience_mismatch"
    if str(info.get("iss") or "") not in GOOGLE_ISSUERS:
        return "oauth_issuer_invalid"
    try:
        exp = int(info.get("exp") or 0)
    except (TypeError, ValueError):
        exp = 0
    if exp <= int(now if now is not None else time.time()):
        return "oauth_token_expired"
    if not info.get("sub") or not info.get("email"):
        return "oauth_failed"
    if str(info.get("email_verified", "")).lower() not in ("true", "1"):
        return "oauth_email_unverified"
    return None


@router.post("/api/auth/oauth/google/credential")
async def google_credential(body: GoogleCredentialIn, request: Request) -> Any:
    cid = _google_client_id()
    if not cid:
        return JSONResponse({"ok": False, "error": "google_unavailable", "message_tr": GOOGLE_UNAVAILABLE_TR}, 503)
    ip = _client_ip(request)
    if await _rate_limited([(f"gis:{ip}", 30)]):
        return JSONResponse({"ok": False, "error": "rate_limited", "message_tr": "Çok fazla deneme yapıldı. Lütfen biraz sonra tekrar deneyin."}, 429)
    try:
        info = await _google_verify_id_token(body.credential, cid)
    except Exception:
        await _record_failure([f"gis:{ip}"])
        return JSONResponse({"ok": False, "error": "oauth_failed", "message_tr": "Google oturumu doğrulanamadı. Lütfen tekrar deneyin."}, 401)
    bad = check_google_claims(info, cid)
    if bad:
        await _record_failure([f"gis:{ip}"])
        msg = "Google e-posta adresi doğrulanmamış." if bad == "oauth_email_unverified" else "Google oturumu doğrulanamadı. Lütfen tekrar deneyin."
        return JSONResponse({"ok": False, "error": bad, "message_tr": msg}, 401)
    try:
        user = await asyncio.to_thread(store.upsert_oauth_user, "google", str(info["sub"]), str(info["email"]), info.get("name"))
    except store.AuthError as e:
        return _err(e)
    token, exp = await asyncio.to_thread(store.create_session, user["id"], ip_hint=ip, user_agent=request.headers.get("user-agent", ""))
    resp = JSONResponse(_session_payload(user, token, exp))
    _set_session_cookie(resp, request, token, exp)
    return resp


def sign_state(nonce: str, ts: int) -> str:
    msg = f"{nonce}.{ts}".encode()
    sig = base64.urlsafe_b64encode(hmac.new(_secret(), msg, hashlib.sha256).digest()).decode().rstrip("=")
    return f"{nonce}.{ts}.{sig}"


def verify_state(state: str, cookie_nonce: str) -> bool:
    try:
        nonce, ts_s, sig = state.split(".")
        ts = int(ts_s)
    except Exception:
        return False
    if not cookie_nonce or not hmac.compare_digest(nonce, cookie_nonce):
        return False
    if time.time() - ts > OAUTH_STATE_TTL or ts > time.time() + 60:
        return False
    return hmac.compare_digest(sign_state(nonce, ts), state)


def _notice_redirect(code: str) -> RedirectResponse:
    return RedirectResponse(f"/?auth_notice={code}", status_code=302)


@router.get("/api/auth/oauth/{provider}/start")
async def oauth_start(provider: str, request: Request) -> Any:
    cfg = _google_cfg() if provider == "google" else None
    if cfg is None:
        return _notice_redirect("google_unavailable" if provider == "google" else "provider_unknown")
    nonce = secrets.token_urlsafe(24)
    state = sign_state(nonce, int(time.time()))
    q = urlencode({"client_id": cfg["client_id"], "redirect_uri": f"{_redirect_base(request)}/api/auth/oauth/google/callback",
                   "response_type": "code", "scope": "openid email profile", "state": state, "prompt": "select_account",
                   "access_type": "online"})
    resp = RedirectResponse(f"{GOOGLE_AUTH_URL}?{q}", status_code=302)
    resp.set_cookie(OAUTH_STATE_COOKIE, nonce, max_age=OAUTH_STATE_TTL, httponly=True, secure=_is_https(request), samesite="lax", path="/")
    return resp


async def _google_exchange(code: str, redirect_uri: str, cfg: dict[str, str]) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=15.0) as cli:
        tr = await cli.post(GOOGLE_TOKEN_URL, data={"code": code, "client_id": cfg["client_id"], "client_secret": cfg["client_secret"],
                                                    "redirect_uri": redirect_uri, "grant_type": "authorization_code"})
        tr.raise_for_status()
        access = tr.json().get("access_token")
        if not access:
            raise ValueError("no access token")
        ur = await cli.get(GOOGLE_USERINFO_URL, headers={"Authorization": f"Bearer {access}"})
        ur.raise_for_status()
        return ur.json()


@router.get("/api/auth/oauth/{provider}/callback")
async def oauth_callback(provider: str, request: Request, code: str = "", state: str = "", error: str = "") -> Any:
    cfg = _google_cfg() if provider == "google" else None
    if cfg is None:
        return _notice_redirect("google_unavailable")
    if error:
        return _notice_redirect("oauth_cancelled")
    if not verify_state(state, request.cookies.get(OAUTH_STATE_COOKIE, "")):
        return _notice_redirect("oauth_state_invalid")
    try:
        info = await _google_exchange(code, f"{_redirect_base(request)}/api/auth/oauth/google/callback", cfg)
    except Exception:
        return _notice_redirect("oauth_failed")
    sub = str(info.get("sub") or "")
    email = info.get("email")
    if not sub or not email or not info.get("email_verified", False):
        return _notice_redirect("oauth_email_unverified")
    try:
        user = await asyncio.to_thread(store.upsert_oauth_user, "google", sub, email, info.get("name"))
    except store.AuthError:
        return _notice_redirect("oauth_inactive")
    token, exp = await asyncio.to_thread(store.create_session, user["id"], ip_hint=_client_ip(request), user_agent=request.headers.get("user-agent", ""))
    resp = RedirectResponse("/?auth_notice=oauth_ok", status_code=302)
    _set_session_cookie(resp, request, token, exp)
    resp.delete_cookie(OAUTH_STATE_COOKIE, path="/")
    return resp


def _uid(request: Request) -> Optional[str]:
    u = request_user(request)
    if u:
        return str(u["id"])
    if not auth_required():
        return "local"
    return None


async def _ensure_local_user(uid: str) -> None:
    if uid != "local":
        return
    def _mk() -> None:
        with store._lock:
            c = store._db()
            if not c.execute("SELECT 1 FROM users WHERE id = 'local'").fetchone():
                c.execute("INSERT INTO users (id, username, display_name, role, plan_tier, is_active, created_at) "
                          "VALUES ('local', 'yerel', 'Yerel Yönetici', 'admin', 'free', 1, ?)", (int(time.time()),))
    await asyncio.to_thread(_mk)


@router.get("/api/workspace")
async def workspace_get(request: Request) -> Any:
    uid = _uid(request)
    if uid is None:
        return JSONResponse({"ok": False, "message_tr": "Oturum açık değil."}, 401)
    await _ensure_local_user(uid)
    return {"ok": True, **(await asyncio.to_thread(store.get_workspace, uid))}


@router.put("/api/workspace")
async def workspace_put(body: WorkspaceIn, request: Request) -> Any:
    uid = _uid(request)
    if uid is None:
        return JSONResponse({"ok": False, "message_tr": "Oturum açık değil."}, 401)
    await _ensure_local_user(uid)
    try:
        out = await asyncio.to_thread(store.put_workspace, uid, body.workspace, body.usage_events)
    except store.AuthError as e:
        return _err(e)
    return {"ok": True, "saved_tr": "Düzen Kaydedildi ✓", **out}


@router.delete("/api/workspace")
async def workspace_reset(request: Request) -> Any:
    uid = _uid(request)
    if uid is None:
        return JSONResponse({"ok": False, "message_tr": "Oturum açık değil."}, 401)
    await _ensure_local_user(uid)
    return {"ok": True, "message_tr": "Düzen sıfırlandı.", **(await asyncio.to_thread(store.reset_workspace, uid))}


# ----------------------------------------------------------------------------------------------------------------
# Üye Yönetimi (admin only: the guard answers 403 for members on /api/admin/*, re-checked here)
# ----------------------------------------------------------------------------------------------------------------
class AdminUserPatch(BaseModel):
    is_active: Optional[bool] = None
    role: Optional[str] = Field(default=None, max_length=16)
    plan_tier: Optional[str] = Field(default=None, max_length=16)


def _admin_or_403(request: Request) -> Optional[dict[str, Any]]:
    u = request_user(request)
    if u and u.get("role") == "admin":
        return u
    if not auth_required():
        return {"id": "local", "role": "admin"}
    return None


_FORBIDDEN = {"ok": False, "error": "forbidden", "message_tr": "Bu bölüm yalnızca yöneticilere açıktır."}


@router.get("/api/admin/users")
async def admin_users(request: Request) -> Any:
    if _admin_or_403(request) is None:
        return JSONResponse(_FORBIDDEN, 403)
    users = await asyncio.to_thread(store.list_users)
    return {"ok": True, "users": users, "count": len(users), "active": sum(1 for u in users if u["is_active"]),
            "admins": sum(1 for u in users if u["role"] == "admin")}


@router.patch("/api/admin/users/{user_id}")
async def admin_user_patch(user_id: str, body: AdminUserPatch, request: Request) -> Any:
    actor = _admin_or_403(request)
    if actor is None:
        return JSONResponse(_FORBIDDEN, 403)
    try:
        u = await asyncio.to_thread(store.update_user, str(actor["id"]), user_id, is_active=body.is_active, role=body.role,
                                    plan_tier=body.plan_tier)
    except store.AuthError as e:
        return _err(e)
    clear_cache()
    return {"ok": True, "user": u, "message_tr": "Üye güncellendi."}


@router.delete("/api/admin/users/{user_id}")
async def admin_user_delete(user_id: str, request: Request) -> Any:
    actor = _admin_or_403(request)
    if actor is None:
        return JSONResponse(_FORBIDDEN, 403)
    try:
        await asyncio.to_thread(store.delete_user, str(actor["id"]), user_id)
    except store.AuthError as e:
        return _err(e)
    clear_cache()
    return {"ok": True, "message_tr": "Üye silindi."}
