"""
Membership store (`qe_auth.db` on the persistent data volume, WAL).

Tables: users, oauth_accounts, user_sessions (token stored only as SHA-256), user_workspaces.
Passwords: Argon2id (argon2-cffi). Nothing secret is ever stored in plaintext; session tokens are 256-bit random.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Optional
import uuid

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.config import settings

SESSION_TTL_SEC = 30 * 86400
USERNAME_RE = re.compile(r"^[a-z0-9_.\-]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[a-z]{2,24}$")
MAX_WORKSPACE_BYTES = 256 * 1024
PLAN_LABEL_TR = {"free": "Ücretsiz · Sınırsız Üyelik", "pro": "Pro Üyelik", "vip": "VIP Üyelik"}

_hasher = PasswordHasher()  # Argon2id defaults (RFC 9106 low-memory profile)
_lock = threading.RLock()
_conn: Optional[sqlite3.Connection] = None
_conn_path = ""

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    email TEXT UNIQUE,
    password_hash TEXT,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    plan_tier TEXT NOT NULL DEFAULT 'free' CHECK (plan_tier IN ('free', 'pro', 'vip')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL,
    last_login_at INTEGER
);
CREATE TABLE IF NOT EXISTS oauth_accounts (
    provider TEXT NOT NULL,
    subject TEXT NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    email TEXT,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (provider, subject)
);
CREATE TABLE IF NOT EXISTS user_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    ip_hint TEXT,
    user_agent TEXT
);
CREATE INDEX IF NOT EXISTS idx_user_sessions_user ON user_sessions(user_id);
CREATE TABLE IF NOT EXISTS user_workspaces (
    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    workspace_json TEXT NOT NULL DEFAULT '{}',
    usage_stats_json TEXT NOT NULL DEFAULT '{}',
    updated_at INTEGER NOT NULL
);
"""


class AuthError(Exception):
    def __init__(self, code: str, message_tr: str, status: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.message_tr = message_tr
        self.status = status


def db_path() -> str:
    override = (os.getenv("QE_AUTH_DB_PATH") or "").strip()
    return override or str(settings.resolved_data_dir / "qe_auth.db")


def _db() -> sqlite3.Connection:
    global _conn, _conn_path
    p = db_path()
    if _conn is None or _conn_path != p:
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        c = sqlite3.connect(p, check_same_thread=False, isolation_level=None, timeout=10.0)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        c.execute("PRAGMA foreign_keys=ON")
        c.executescript(SCHEMA)
        _conn, _conn_path = c, p
    return _conn


def reset_for_tests() -> None:
    global _conn, _conn_path
    with _lock:
        if _conn is not None:
            try:
                _conn.close()
            except Exception:
                pass
        _conn, _conn_path = None, ""


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def normalize_username(raw: str) -> str:
    return str(raw or "").strip().lower()


def normalize_email(raw: Optional[str]) -> Optional[str]:
    e = str(raw or "").strip().lower()
    return e or None


def public_user(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    role = d.get("role") or "user"
    tier = d.get("plan_tier") or "free"
    name = d.get("display_name") or d.get("username") or ""
    initials = "".join(p[0] for p in re.split(r"[\s._\-]+", name) if p)[:2].upper() or name[:2].upper()
    return {
        "id": d["id"],
        "username": d["username"],
        "display_name": name,
        "email": d.get("email"),
        "role": role,
        "is_admin": role == "admin",
        "plan_tier": tier,
        "plan_label_tr": "Yönetici · Tam Erişim" if role == "admin" else PLAN_LABEL_TR.get(tier, PLAN_LABEL_TR["free"]),
        "badge_tr": "Yönetici" if role == "admin" else "Ücretsiz · Sınırsız",
        "initials": initials,
        "created_at": d.get("created_at"),
        "last_login_at": d.get("last_login_at"),
    }


def _validate_password(pw: str) -> None:
    if len(pw or "") < 8:
        raise AuthError("weak_password", "Şifre en az 8 karakter olmalıdır.")
    if len(pw) > 256:
        raise AuthError("weak_password", "Şifre çok uzun.")


def create_user(username: str, password: Optional[str], *, email: Optional[str] = None, display_name: Optional[str] = None,
                role: str = "user") -> dict[str, Any]:
    u = normalize_username(username)
    if not USERNAME_RE.match(u):
        raise AuthError("bad_username", "Kullanıcı adı 3–32 karakter olmalı; yalnızca harf, rakam, nokta, tire ve alt çizgi içerebilir.")
    em = normalize_email(email)
    if em is not None and not EMAIL_RE.match(em):
        raise AuthError("bad_email", "Geçerli bir e-posta adresi girin.")
    pw_hash = None
    if password is not None:
        _validate_password(password)
        pw_hash = _hasher.hash(password)
    now = int(time.time())
    uid = str(uuid.uuid4())
    with _lock:
        c = _db()
        if c.execute("SELECT 1 FROM users WHERE username = ?", (u,)).fetchone():
            raise AuthError("username_taken", "Bu kullanıcı adı zaten kullanılıyor.", 409)
        if em and c.execute("SELECT 1 FROM users WHERE email = ?", (em,)).fetchone():
            raise AuthError("email_taken", "Bu e-posta adresi ile kayıtlı bir üyelik zaten var.", 409)
        c.execute(
            "INSERT INTO users (id, username, display_name, email, password_hash, role, plan_tier, is_active, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'free', 1, ?)",
            (uid, u, (display_name or "").strip()[:64] or u, em, pw_hash, role, now),
        )
        c.execute("INSERT INTO user_workspaces (user_id, updated_at) VALUES (?, ?)", (uid, now))
        return public_user(c.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone())


def get_user(user_id: str) -> Optional[dict[str, Any]]:
    with _lock:
        r = _db().execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return public_user(r) if r else None


def authenticate(identifier: str, password: str) -> dict[str, Any]:
    ident = str(identifier or "").strip().lower()
    with _lock:
        c = _db()
        col = "email" if "@" in ident else "username"
        r = c.execute(f"SELECT * FROM users WHERE {col} = ?", (ident,)).fetchone()
    ok = False
    if r is not None and r["password_hash"]:
        try:
            ok = _hasher.verify(r["password_hash"], password or "")
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            ok = False
    else:
        try:  # equalise timing for unknown users
            _hasher.verify("$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHRzb21lc2FsdA$Zm9vYmFyZm9vYmFyZm9vYmFyZm9vYmFyZm9vYmFy", password or "")
        except Exception:
            pass
    if not ok or r is None:
        raise AuthError("bad_credentials", "Kullanıcı adı / e-posta veya şifre hatalı.", 401)
    if not r["is_active"]:
        raise AuthError("inactive", "Bu üyelik devre dışı bırakılmış.", 403)
    with _lock:
        c = _db()
        if _hasher.check_needs_rehash(r["password_hash"]):
            c.execute("UPDATE users SET password_hash = ? WHERE id = ?", (_hasher.hash(password), r["id"]))
        c.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (int(time.time()), r["id"]))
        return public_user(c.execute("SELECT * FROM users WHERE id = ?", (r["id"],)).fetchone())


def create_session(user_id: str, *, ip_hint: str = "", user_agent: str = "", ttl_sec: int = SESSION_TTL_SEC) -> tuple[str, int]:
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    exp = now + int(ttl_sec)
    with _lock:
        c = _db()
        c.execute(
            "INSERT INTO user_sessions (token_hash, user_id, created_at, expires_at, ip_hint, user_agent) VALUES (?, ?, ?, ?, ?, ?)",
            (hash_token(token), user_id, now, exp, (ip_hint or "")[:64], (user_agent or "")[:200]),
        )
        c.execute("DELETE FROM user_sessions WHERE expires_at < ?", (now,))
    return token, exp


def user_for_token(token: str) -> Optional[dict[str, Any]]:
    if not token or len(token) > 200:
        return None
    now = int(time.time())
    with _lock:
        r = _db().execute(
            "SELECT u.*, s.expires_at AS s_exp FROM user_sessions s JOIN users u ON u.id = s.user_id WHERE s.token_hash = ?",
            (hash_token(token),),
        ).fetchone()
    if r is None or int(r["s_exp"]) <= now or not r["is_active"]:
        return None
    out = public_user(r)
    out["session_expires_at"] = int(r["s_exp"])
    return out


def revoke_session(token: str) -> None:
    with _lock:
        _db().execute("DELETE FROM user_sessions WHERE token_hash = ?", (hash_token(token),))


def bootstrap_admin_from_env() -> Optional[str]:
    """Create / promote the admin from ADMIN_USERNAME + ADMIN_PASSWORD (+ ADMIN_EMAIL). Values are never logged."""
    uname = normalize_username(os.getenv("ADMIN_USERNAME") or "")
    pw = os.getenv("ADMIN_PASSWORD") or ""
    if not uname or not pw:
        return None
    em = normalize_email(os.getenv("ADMIN_EMAIL"))
    with _lock:
        c = _db()
        r = c.execute("SELECT * FROM users WHERE username = ?", (uname,)).fetchone()
        if r is None:
            if em and c.execute("SELECT 1 FROM users WHERE email = ?", (em,)).fetchone():
                em = None
            create_user(uname, pw, email=em, display_name=uname, role="admin")
            return "created"
        same = False
        try:
            same = bool(r["password_hash"]) and _hasher.verify(r["password_hash"], pw)
        except Exception:
            same = False
        c.execute("UPDATE users SET role = 'admin', is_active = 1 WHERE id = ?", (r["id"],))
        if not same:
            c.execute("UPDATE users SET password_hash = ? WHERE id = ?", (_hasher.hash(pw), r["id"]))
        if em and not r["email"] and not c.execute("SELECT 1 FROM users WHERE email = ?", (em,)).fetchone():
            c.execute("UPDATE users SET email = ? WHERE id = ?", (em, r["id"]))
        return "updated"


def _unique_username(base: str) -> str:
    b = re.sub(r"[^a-z0-9_.\-]", "", base.lower())[:24] or "uye"
    if len(b) < 3:
        b = (b + "uye")[:24]
    cand = b
    with _lock:
        c = _db()
        k = 1
        while c.execute("SELECT 1 FROM users WHERE username = ?", (cand,)).fetchone():
            k += 1
            cand = f"{b}{k}"
    return cand


def upsert_oauth_user(provider: str, subject: str, email: Optional[str], name: Optional[str]) -> dict[str, Any]:
    em = normalize_email(email)
    now = int(time.time())
    with _lock:
        c = _db()
        link = c.execute("SELECT user_id FROM oauth_accounts WHERE provider = ? AND subject = ?", (provider, subject)).fetchone()
        if link:
            uid = link["user_id"]
        else:
            r = c.execute("SELECT id FROM users WHERE email = ?", (em,)).fetchone() if em else None
            if r:
                uid = r["id"]
            else:
                uid = create_user(_unique_username((em or "uye").split("@")[0]), None, email=em, display_name=(name or "")[:64] or None)["id"]
            c.execute("INSERT OR IGNORE INTO oauth_accounts (provider, subject, user_id, email, created_at) VALUES (?, ?, ?, ?, ?)",
                      (provider, subject, uid, em, now))
        c.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now, uid))
        admin_em = normalize_email(os.getenv("ADMIN_EMAIL"))
        if em and admin_em and em == admin_em:
            # the verified Google account of ADMIN_EMAIL is the administrator
            c.execute("UPDATE users SET role = 'admin' WHERE id = ?", (uid,))
        r = c.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    if not r["is_active"]:
        raise AuthError("inactive", "Bu üyelik devre dışı bırakılmış.", 403)
    return public_user(r)


def get_workspace(user_id: str) -> dict[str, Any]:
    with _lock:
        r = _db().execute("SELECT * FROM user_workspaces WHERE user_id = ?", (user_id,)).fetchone()
    if r is None:
        return {"workspace": {}, "usage_stats": {}, "updated_at": None}
    return {"workspace": json.loads(r["workspace_json"] or "{}"), "usage_stats": json.loads(r["usage_stats_json"] or "{}"),
            "updated_at": int(r["updated_at"])}


def _merge_usage(stats: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    out = {k: dict(v) for k, v in stats.items() if isinstance(v, dict)}
    for ev in events[:50]:
        kind = str(ev.get("kind") or "")[:24]
        key = str(ev.get("key") or "")[:64]
        if not kind or not key:
            continue
        bucket = out.setdefault(kind, {})
        bucket[key] = int(bucket.get(key, 0)) + max(1, min(int(ev.get("n") or 1), 20))
        if len(bucket) > 60:  # keep the 60 most used keys per kind
            for k, _ in sorted(bucket.items(), key=lambda z: z[1])[: len(bucket) - 60]:
                bucket.pop(k, None)
    return out


def put_workspace(user_id: str, workspace: Optional[dict[str, Any]], usage_events: Optional[list[dict[str, Any]]]) -> dict[str, Any]:
    now = int(time.time())
    cur = get_workspace(user_id)
    ws = cur["workspace"]
    if isinstance(workspace, dict):
        ws = {**ws, **workspace}
    blob = json.dumps(ws, ensure_ascii=False, separators=(",", ":"))
    if len(blob.encode("utf-8")) > MAX_WORKSPACE_BYTES:
        raise AuthError("workspace_too_large", "Kişisel düzen verisi çok büyük (en fazla 256 KB).", 413)
    usage = _merge_usage(cur["usage_stats"], usage_events or [])
    with _lock:
        _db().execute(
            "INSERT INTO user_workspaces (user_id, workspace_json, usage_stats_json, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET workspace_json = excluded.workspace_json, usage_stats_json = excluded.usage_stats_json, "
            "updated_at = excluded.updated_at",
            (user_id, blob, json.dumps(usage, separators=(",", ":")), now),
        )
    return {"workspace": ws, "usage_stats": usage, "updated_at": now}


def reset_workspace(user_id: str) -> dict[str, Any]:
    now = int(time.time())
    with _lock:
        _db().execute("UPDATE user_workspaces SET workspace_json = '{}', updated_at = ? WHERE user_id = ?", (now, user_id))
    return get_workspace(user_id)


# ----------------------------------------------------------------------------------------------------------------
# Administration (admin role only; enforced by the guard and by the router)
# ----------------------------------------------------------------------------------------------------------------
PURGED_TEST_USERNAMES: tuple[str, ...] = ("qe_canli_dogrulama", "qe_e2e_45072", "v11_e2e_my2df60z")
# usernames reserved for automated live checks: any non-admin account with these prefixes is removed at boot
PURGED_TEST_PREFIXES: tuple[str, ...] = ("qe_e2e_", "v11_e2e_")
_ROLES = ("user", "admin")
_PLANS = ("free", "pro", "vip")


def _delete_user_rows(c: sqlite3.Connection, uid: str) -> None:
    c.execute("DELETE FROM user_sessions WHERE user_id = ?", (uid,))
    c.execute("DELETE FROM user_workspaces WHERE user_id = ?", (uid,))
    c.execute("DELETE FROM oauth_accounts WHERE user_id = ?", (uid,))
    c.execute("DELETE FROM users WHERE id = ?", (uid,))


def purge_test_accounts(usernames: tuple[str, ...] = PURGED_TEST_USERNAMES,
                        prefixes: tuple[str, ...] = PURGED_TEST_PREFIXES) -> int:
    """Boot migration: removes the verification accounts of the live checks (exact names + reserved e2e prefixes),
    never an admin."""
    n = 0
    with _lock:
        c = _db()
        ids: dict[str, str] = {}
        for u in usernames:
            r = c.execute("SELECT id, role FROM users WHERE username = ?", (normalize_username(u),)).fetchone()
            if r is not None and r["role"] != "admin":
                ids[r["id"]] = u
        for pre in prefixes:
            like = pre.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            for r in c.execute("SELECT id, role FROM users WHERE username LIKE ? ESCAPE '\\'", (like,)).fetchall():
                if r["role"] != "admin":
                    ids[r["id"]] = pre
        for uid in ids:
            _delete_user_rows(c, uid)
            n += 1
    return n


def delete_own_account(user_id: str, password: str) -> None:
    """A member deletes their own account (password accounts confirm with the password). Admins cannot."""
    with _lock:
        c = _db()
        r = c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if r is None or user_id == "local":
            raise AuthError("not_found", "Üye bulunamadı.", 404)
        if r["role"] == "admin":
            raise AuthError("admin_self_delete", "Yönetici hesabı buradan silinemez.", 400)
        if r["password_hash"]:
            try:
                ok = _hasher.verify(r["password_hash"], password or "")
            except (VerifyMismatchError, VerificationError, InvalidHashError):
                ok = False
            if not ok:
                raise AuthError("bad_credentials", "Şifre hatalı.", 401)
        _delete_user_rows(c, user_id)


def _admin_row(c: sqlite3.Connection, r: sqlite3.Row) -> dict[str, Any]:
    pub = public_user(r)
    now = int(time.time())
    sess = c.execute("SELECT COUNT(*) FROM user_sessions WHERE user_id = ? AND expires_at > ?", (r["id"], now)).fetchone()[0]
    prov = [x["provider"] for x in c.execute("SELECT provider FROM oauth_accounts WHERE user_id = ?", (r["id"],)).fetchall()]
    return {**pub, "email": r["email"], "is_active": bool(r["is_active"]), "created_at": int(r["created_at"]),
            "last_login_at": int(r["last_login_at"]) if r["last_login_at"] else None, "active_sessions": int(sess),
            "providers": prov, "has_password": bool(r["password_hash"])}


def list_users(limit: int = 500) -> list[dict[str, Any]]:
    with _lock:
        c = _db()
        rows = c.execute("SELECT * FROM users WHERE id != 'local' ORDER BY created_at DESC LIMIT ?", (max(1, min(int(limit), 2000)),)).fetchall()
        return [_admin_row(c, r) for r in rows]


def _active_admins(c: sqlite3.Connection) -> int:
    return int(c.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1 AND id != 'local'").fetchone()[0])


def update_user(actor_id: str, user_id: str, *, is_active: Optional[bool] = None, role: Optional[str] = None,
                plan_tier: Optional[str] = None) -> dict[str, Any]:
    with _lock:
        c = _db()
        r = c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if r is None or user_id == "local":
            raise AuthError("not_found", "Üye bulunamadı.", 404)
        if role is not None and role not in _ROLES:
            raise AuthError("bad_role", "Geçersiz rol.", 400)
        if plan_tier is not None and plan_tier not in _PLANS:
            raise AuthError("bad_plan", "Geçersiz üyelik planı.", 400)
        losing_admin = r["role"] == "admin" and bool(r["is_active"]) and (role == "user" or is_active is False)
        if losing_admin and user_id == actor_id:
            raise AuthError("self_lockout", "Kendi yönetici yetkinizi kaldıramaz veya hesabınızı kapatamazsınız.", 400)
        if losing_admin and _active_admins(c) <= 1:
            raise AuthError("last_admin", "Son aktif yönetici kaldırılamaz.", 400)
        if is_active is not None:
            c.execute("UPDATE users SET is_active = ? WHERE id = ?", (1 if is_active else 0, user_id))
            if not is_active:
                c.execute("DELETE FROM user_sessions WHERE user_id = ?", (user_id,))
        if role is not None:
            c.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
        if plan_tier is not None:
            c.execute("UPDATE users SET plan_tier = ? WHERE id = ?", (plan_tier, user_id))
        return _admin_row(c, c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


def delete_user(actor_id: str, user_id: str) -> None:
    with _lock:
        c = _db()
        r = c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if r is None or user_id == "local":
            raise AuthError("not_found", "Üye bulunamadı.", 404)
        if user_id == actor_id:
            raise AuthError("self_delete", "Kendi hesabınızı silemezsiniz.", 400)
        if r["role"] == "admin" and bool(r["is_active"]) and _active_admins(c) <= 1:
            raise AuthError("last_admin", "Son aktif yönetici silinemez.", 400)
        _delete_user_rows(c, user_id)
