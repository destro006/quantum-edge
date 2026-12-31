"""
ASGI membership guard (V11 open terminal, freemium).

* Guests (no session) enter the live terminal: read-only (GET / HEAD) `/api/*` and the `/ws/*` streams, with the
  SAME server-side redaction as members (no formulas, weights, indicator names or rules leave the process).
  Any write by a guest answers 401 with a Turkish `message_tr`.
* Member-only areas answer 401 to guests whatever the method: AI bot / autopilot / assistant, personal trading,
  simulation actions, alerts, notifications, broker execution and the personal workspace cloud sync.
* Admin-only research / brain internals answer 403 to guests and members alike.
* For non-admins NOVA / Apex / Personal JSON responses and every WebSocket frame are redacted (`app.auth.redaction`).
* Container-internal calls (loopback without proxy headers, e.g. Next.js server rendering) pass as service calls.
Toggle: `QE_AUTH_REQUIRED` (default on). With the guard off, everyone is treated as admin (local development).
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Optional
from urllib.parse import parse_qs

import orjson

from app.auth import store
from app.auth.redaction import needs_redaction, redact

SESSION_COOKIE = "qe_session"
PUBLIC_PREFIXES = (
    "/api/health", "/health", "/api/auth/", "/api/mobile/", "/api/system/version", "/indir", "/docs", "/openapi.json",
)
ADMIN_PREFIXES = (
    "/api/system/ai-integrity-report", "/api/brain", "/api/nova/self-healing", "/api/nova/evolution-log", "/api/nova/ai-diagnose", "/api/research",
    "/api/backtest", "/api/test-workspace/backtest", "/api/veteran", "/api/admin", "/api/nova/daily-accuracy-report",
    "/api/nova/daily-accuracy-run", "/api/nova/brain-retrain-run",
)
# member-only whatever the method (AI bot, personal workspace sync, alerts, broker / notification settings, Pro simulation strip);
# `/api/personal/*` and `/api/sim*` are read-only for guests (their trade / bot actions are writes -> 401)
MEMBER_PREFIXES = (
    "/api/autopilot", "/api/assistant", "/api/alerts", "/api/workspace", "/api/execution", "/api/whatsapp",
    "/api/recipients", "/api/accounts", "/api/settings", "/api/ai",
)
# V11.2: every API JSON response is redacted for non-admins (legacy /api/signals, scanners, sims carried indicator
# rules); only auth / health / version and raw market data (candles, quotes: no strategy internals) are passed through
REDACT_PREFIXES = ("/api/",)
NO_REDACT_PREFIXES = ("/api/auth/", "/api/health", "/api/system/version", "/api/mobile/", "/api/market", "/api/stream")
GUEST_METHODS = ("GET", "HEAD")
GUEST_USER: dict[str, Any] = {"role": "guest", "is_guest": True}
_CACHE_TTL = 20.0
_cache: dict[str, tuple[float, Optional[dict[str, Any]]]] = {}


def needs_http_redaction(path: str) -> bool:
    """Non-admin JSON responses that may carry engine internals (the chart analysis route carries the live signal)."""
    if not _starts(path, REDACT_PREFIXES):
        return False
    if path.startswith("/api/market") and path.rstrip("/").endswith("/analysis"):
        return True
    return not _starts(path, NO_REDACT_PREFIXES)


def auth_required() -> bool:
    return str(os.getenv("QE_AUTH_REQUIRED", "1")).strip().lower() not in ("0", "false", "no", "off")


def clear_cache() -> None:
    _cache.clear()


def _headers(scope: dict[str, Any]) -> dict[str, str]:
    return {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}


def token_from_scope(scope: dict[str, Any]) -> str:
    h = _headers(scope)
    auth = h.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    for part in h.get("cookie", "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == SESSION_COOKIE and v:
            return v.strip()
    if scope.get("type") == "websocket":
        qs = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
        if qs.get("token"):
            return qs["token"][0]
    return ""


async def user_from_token(token: str) -> Optional[dict[str, Any]]:
    if not token:
        return None
    now = time.monotonic()
    hit = _cache.get(token)
    if hit and hit[0] > now:
        u = hit[1]
        if u is None or int(u.get("session_expires_at") or 0) > time.time():
            return u
    u = await asyncio.to_thread(store.user_for_token, token)
    if len(_cache) > 5000:
        _cache.clear()
    _cache[token] = (now + _CACHE_TTL, u)
    return u


def _is_internal(scope: dict[str, Any]) -> bool:
    client = scope.get("client") or ("", 0)
    if client[0] not in ("127.0.0.1", "::1"):
        return False
    h = _headers(scope)
    return "x-forwarded-for" not in h and "x-real-ip" not in h


def _starts(path: str, prefixes: tuple[str, ...]) -> bool:
    for p in prefixes:
        base = p.rstrip("/")
        if path == base or path.startswith(base + "/"):
            return True
    return False


def is_public(path: str) -> bool:
    return _starts(path, PUBLIC_PREFIXES) or not (path.startswith("/api") or path.startswith("/ws"))


def is_admin_only(path: str) -> bool:
    return _starts(path, ADMIN_PREFIXES)


def is_member_only(path: str) -> bool:
    return _starts(path, MEMBER_PREFIXES)


async def _json(send: Any, status: int, body: dict[str, Any]) -> None:
    raw = orjson.dumps(body)
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())]})
    await send({"type": "http.response.body", "body": raw})


class AuthGuardMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:  # noqa: C901
        typ = scope.get("type")
        if typ not in ("http", "websocket") or not auth_required():
            await self.app(scope, receive, send)
            return
        path = scope.get("path") or ""
        if is_public(path) or (typ == "http" and scope.get("method") == "OPTIONS"):
            await self.app(scope, receive, send)
            return
        tok = token_from_scope(scope)
        if not tok and _is_internal(scope):  # container-internal service call (no member credentials presented)
            await self.app(scope, receive, send)
            return
        user = await user_from_token(tok)
        if user is None:
            # guest: admin areas stay closed, member areas and any write need a free membership
            if is_admin_only(path):
                if typ == "websocket":
                    await send({"type": "websocket.close", "code": 4403})
                    return
                await _json(send, 403, {"detail": "admin_only", "message_tr": "Bu bölüm yalnızca yöneticilere açıktır."})
                return
            if is_member_only(path) or (typ == "http" and str(scope.get("method") or "GET").upper() not in GUEST_METHODS):
                if typ == "websocket":
                    await send({"type": "websocket.close", "code": 4401})
                    return
                await _json(send, 401, {"detail": "auth_required", "auth_required": True, "guest": True,
                                        "message_tr": "Bu özellik üyelere açık: ücretsiz üye olun veya giriş yapın."})
                return
            scope.setdefault("state", {})["qe_role"] = "guest"
            user = GUEST_USER
        else:
            scope.setdefault("state", {})["qe_user"] = user
        is_admin = user.get("role") == "admin"
        if not is_admin and is_admin_only(path):
            if typ == "websocket":
                await send({"type": "websocket.close", "code": 4403})
                return
            await _json(send, 403, {"detail": "admin_only", "message_tr": "Bu bölüm yalnızca yöneticilere açıktır."})
            return
        if is_admin:
            await self.app(scope, receive, send)
            return
        if typ == "websocket":
            async def ws_send(msg: dict[str, Any]) -> None:
                if msg.get("type") == "websocket.send":
                    txt = msg.get("text")
                    if txt is None and msg.get("bytes") is not None:
                        try:
                            txt = msg["bytes"].decode("utf-8")
                            msg = {"type": "websocket.send", "text": txt}
                        except Exception:
                            txt = None
                    if txt and needs_redaction(txt):
                        try:
                            msg = {"type": "websocket.send", "text": orjson.dumps(redact(orjson.loads(txt))).decode()}
                        except Exception:
                            pass
                await send(msg)

            await self.app(scope, receive, ws_send)
            return
        if not needs_http_redaction(path):
            await self.app(scope, receive, send)
            return
        start: dict[str, Any] = {}
        chunks: list[bytes] = []

        async def http_send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                start.update(msg)
                return
            if msg["type"] != "http.response.body":
                await send(msg)
                return
            chunks.append(msg.get("body", b""))
            if msg.get("more_body"):
                return
            body = b"".join(chunks)
            headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
            ctype = next((v for k, v in headers if k.lower() == b"content-type"), b"")
            enc = next((v for k, v in headers if k.lower() == b"content-encoding"), b"")
            if b"json" in ctype and not enc and body:
                try:
                    txt = body.decode("utf-8")
                    if needs_redaction(txt):
                        body = orjson.dumps(redact(orjson.loads(txt)))
                except Exception:
                    pass
            headers.append((b"content-length", str(len(body)).encode()))
            await send({"type": "http.response.start", "status": start.get("status", 200), "headers": headers})
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, http_send)


def request_user(request: Any) -> Optional[dict[str, Any]]:
    try:
        return request.scope.get("state", {}).get("qe_user")
    except Exception:
        return None
