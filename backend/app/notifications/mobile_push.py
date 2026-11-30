"""
Multi-Channel Daily 3-Mode P&L Mobile Push Notification Service (`v11.3`, `500MB`-Safe, Zero Fragile Pip Deps).

Channels Supported Out-of-the-Box (Pure `httpx` + Python stdlib):
  1. Channel A — PWA / Browser Service Worker (`frontend/public/sw.js` + WebSocket `arena_daily_push` +
     missed-report wake queue) so Chrome / PWA / Android WebView triggers native OS notifications.
  2. Channel B — 1-Tap Native Android Background Lock-Screen Push via `ntfy.sh` (`100%` Free, Zero Account /
     Zero API Key): Auto-generates an unguessable private topic (`qe-v11-<12hex>`) persisted in
     `quantum_brain.db` and sends UTF-8 HTTP POST messages to `https://ntfy.sh/<topic>`.
  3. Channel C — Optional Telegram Bot (`api.telegram.org/bot<token>/sendMessage`) for 24/7 instant delivery.

Automatic Daily Schedule:
  - Evaluates `Europe/Istanbul` (`UTC+3`) wall clock and dispatches once per `day_key_tr` at the user's
    configured `daily_push_time_tr` (default `"23:55"`), strictly deduplicated by `last_daily_sent_day_tr`.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import re
import secrets
import time
from typing import Any, Optional

import aiosqlite
import httpx

from app.brain.disk_guard import apply_volume_safe_pragmas_async, rescue_data_volume_via_tmp
from app.config import settings
from app.core.version import ENGINE_VERSION
from app.core.volume_guard import resolve_tmp_fallback_db_path

logger = logging.getLogger("quantum_edge.mobile_push")

_TR_TZ = timezone(timedelta(hours=3))

PUSH_SETTINGS_DDL: str = """
CREATE TABLE IF NOT EXISTS arena_push_settings (
    id INTEGER PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT ''
);
"""


def _fmt_signed_usd(val: float) -> str:
    v = float(val or 0.0)
    sign = "+" if v >= 0.0 else "-"
    return f"{sign}${abs(v):.2f}"


def _normalize_hhmm(raw: str | None, default: str = "23:55") -> str:
    s = str(raw or "").strip()
    m = re.match(r"^(\d{1,2}):(\d{2})$", s)
    if not m:
        return default
    hh = max(0, min(23, int(m.group(1))))
    mm = max(0, min(59, int(m.group(2))))
    return f"{hh:02d}:{mm:02d}"


def format_daily_3mode_push_text(
    arena_snapshot: dict[str, Any],
    day_key_tr: Optional[str] = None,
) -> dict[str, str]:
    """
    Formats the exact Turkish Daily 3-Mode P&L Mobile Notification payload from an Arena state snapshot.
    """
    day_str = str(day_key_tr or arena_snapshot.get("day_key_tr") or datetime.now(_TR_TZ).strftime("%Y-%m-%d"))
    modes = arena_snapshot.get("modes") or {}

    def _m_line(mode_key: str, icon_title: str) -> str:
        # v11.5: Total = Closed (realized, incl. TP1 partials) + Open (floating). Never print
        # a floating `+$1.01` next to `0 İşl` without saying it is an open position.
        m_data = modes.get(mode_key) or {}
        daily = m_data.get("today") or {}
        tot_val = float(daily.get("net_pnl_usd", 0.0) or 0.0)
        real_val = float(daily.get("realized_pnl_usd", tot_val) or 0.0)
        open_val = float(daily.get("unrealized_pnl_usd", tot_val - real_val) or 0.0)
        wr = float(daily.get("win_rate_pct", 0.0) or 0.0)
        pf = float(daily.get("profit_factor", 0.0) or 0.0)
        n_closed = int(daily.get("closed_trades", 0) or 0)
        n_open = int(m_data.get("open_count", 0) or 0)
        return (
            f"{icon_title}: Toplam {_fmt_signed_usd(tot_val)} "
            f"(Kapanan: {_fmt_signed_usd(real_val)} [{n_closed} İşl · %{wr:.0f} WR · PF {pf:.2f}] | "
            f"Açık: {_fmt_signed_usd(open_val)} [{n_open} Poz])"
        )

    sniper_line = _m_line("SNIPER", "🎯 Keskin Nişancı")
    bal_line = _m_line("BALANCED", "⚖️ Dengeli")
    act_line = _m_line("ACTIVE", "⚡ Aktif")

    best_mode_tr = str(
        arena_snapshot.get("today_leader_label_tr")
        or (arena_snapshot.get("ai_mode_recommendation") or {}).get("recommended_label_tr")
        or "🎯 Keskin Nişancı"
    )
    max_closed = int(
        arena_snapshot.get("max_closed_trades")
        or max(
            (int(((modes.get(k) or {}).get("cumulative") or {}).get("closed_trades", 0) or 0) for k in modes),
            default=0,
        )
    )
    total_open = int(
        arena_snapshot.get("total_open_positions")
        or sum(int((modes.get(k) or {}).get("open_count", 0) or 0) for k in modes)
    )
    arena_lessons = int(
        arena_snapshot.get("arena_lessons_today", arena_snapshot.get("unique_lessons_today", 0)) or 0
    )
    hourly_lessons = int(arena_snapshot.get("hourly_lessons_today", 0) or 0)
    total_lessons = int(arena_snapshot.get("total_daily_lessons", arena_lessons + hourly_lessons) or 0)

    header = f"📊 Quantum Edge Günlük 3-Mod Karne ({day_str})"
    body_lines = [
        sniper_line,
        bal_line,
        act_line,
        f"🏆 Lider: {best_mode_tr} | 🛡️ Doğrulama: {max_closed}/25 Kapanan ({total_open} Canlı Açık)",
        f"🧬 Bugün AI Beyne Eklenen Ders: +{total_lessons} (Arena: +{arena_lessons} · Saatlik Kör Eğitim: +{hourly_lessons})",
    ]
    body_tr = "\n".join(body_lines)
    full_text = f"{header}\n{body_tr}"

    # ASCII-safe HTTP header title for RFC-strict gateways like `ntfy.sh`
    ascii_title = f"Quantum Edge Gunluk 3-Mod Karne ({day_str}) [{ENGINE_VERSION}]"

    return {
        "day_key_tr": day_str,
        "title_tr": header,
        "ascii_header_title": ascii_title,
        "body_tr": body_tr,
        "full_text": full_text,
    }


class MobilePushService:
    """Persistent Multi-Channel Mobile Notification Manager (`SW/PWA` + `ntfy.sh` + `Telegram`)."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._explicit_db_path = db_path
        self._tmp_fallback_path: Optional[Path] = None
        self._ready_db_path: Optional[Path] = None
        self._lock = asyncio.Lock()
        self._loaded = False
        self._state: dict[str, Any] = self._default_state()

    @staticmethod
    def _default_state() -> dict[str, Any]:
        return {
            "enabled": True,
            "daily_push_time_tr": "23:55",
            "browser_push_enabled": True,
            "ntfy_enabled": True,
            "ntfy_server_url": "https://ntfy.sh",
            "ntfy_topic": f"qe-v11-{secrets.token_hex(6)}",
            "telegram_enabled": False,
            "telegram_bot_token": "",
            "telegram_chat_id": "",
            "web_push_subscriptions": [],
            "last_daily_sent_day_tr": "",
            "latest_browser_notification": None,
            "last_delivery_receipt": None,
        }

    def _db_path(self) -> Path:
        if self._tmp_fallback_path is not None:
            return self._tmp_fallback_path
        p = Path(self._explicit_db_path) if self._explicit_db_path else Path(settings.brain_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    async def _connect(self) -> aiosqlite.Connection:
        db_p = self._db_path()
        try:
            conn = await aiosqlite.connect(str(db_p), timeout=15.0)
            conn.row_factory = aiosqlite.Row
            await apply_volume_safe_pragmas_async(conn, db_p, is_tmp=bool(self._tmp_fallback_path))
            if self._ready_db_path != db_p:
                await conn.executescript(PUSH_SETTINGS_DDL)
                await conn.commit()
                self._ready_db_path = db_p
            return conn
        except Exception as exc:
            logger.warning("[MobilePush] Primary DB open failed on %s (%s); using /tmp fallback", db_p, exc)
            await asyncio.to_thread(rescue_data_volume_via_tmp, db_p.parent, brain_db_path=db_p)
            self._tmp_fallback_path = resolve_tmp_fallback_db_path("qe_arena_push_fallback.db")
            self._ready_db_path = None
            conn2 = await aiosqlite.connect(str(self._tmp_fallback_path), timeout=15.0)
            conn2.row_factory = aiosqlite.Row
            await apply_volume_safe_pragmas_async(conn2, self._tmp_fallback_path, is_tmp=True)
            await conn2.executescript(PUSH_SETTINGS_DDL)
            await conn2.commit()
            self._ready_db_path = self._tmp_fallback_path
            return conn2

    async def ensure_loaded(self) -> None:
        if self._loaded:
            return
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT payload_json FROM arena_push_settings WHERE id = 1")
            row = await cur.fetchone()
            if row and row["payload_json"]:
                try:
                    saved = json.loads(str(row["payload_json"]))
                    if isinstance(saved, dict):
                        base = self._default_state()
                        base.update(saved)
                        if not str(base.get("ntfy_topic") or "").strip():
                            base["ntfy_topic"] = f"qe-v11-{secrets.token_hex(6)}"
                        base["daily_push_time_tr"] = _normalize_hhmm(base.get("daily_push_time_tr"))
                        self._state = base
                except Exception:
                    pass
            else:
                await self._save_unlocked(conn)
            self._loaded = True
        finally:
            await conn.close()

    async def _save_unlocked(self, conn: Optional[aiosqlite.Connection] = None) -> None:
        own_conn = conn is None
        c = conn or await self._connect()
        try:
            now_iso = datetime.now(timezone.utc).isoformat()
            await c.execute(
                """
                INSERT INTO arena_push_settings (id, payload_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (json.dumps(self._state, ensure_ascii=False), now_iso),
            )
            await c.commit()
        finally:
            if own_conn:
                await c.close()

    def public_settings(self) -> dict[str, Any]:
        topic = str(self._state.get("ntfy_topic") or "").strip()
        srv = str(self._state.get("ntfy_server_url") or "https://ntfy.sh").rstrip("/")
        host_clean = srv.replace("https://", "").replace("http://", "")
        tok = str(self._state.get("telegram_bot_token") or "").strip()
        masked_tok = f"{tok[:6]}...{tok[-4:]}" if len(tok) > 12 else ("***" if tok else "")
        return {
            "version": ENGINE_VERSION,
            "enabled": bool(self._state.get("enabled", True)),
            "daily_push_time_tr": _normalize_hhmm(self._state.get("daily_push_time_tr")),
            "browser_push_enabled": bool(self._state.get("browser_push_enabled", True)),
            "ntfy_enabled": bool(self._state.get("ntfy_enabled", True)),
            "ntfy_server_url": srv,
            "ntfy_topic": topic,
            "ntfy_subscribe_url": f"{srv}/{topic}" if topic else "",
            "ntfy_android_deep_link": f"ntfy://{host_clean}/{topic}" if topic else "",
            "telegram_enabled": bool(self._state.get("telegram_enabled", False)),
            "telegram_configured": bool(tok and str(self._state.get("telegram_chat_id") or "").strip()),
            "telegram_bot_token_masked": masked_tok,
            "telegram_chat_id": str(self._state.get("telegram_chat_id") or ""),
            "web_push_subscription_count": len(self._state.get("web_push_subscriptions") or []),
            "last_daily_sent_day_tr": str(self._state.get("last_daily_sent_day_tr") or ""),
            "latest_browser_notification": self._state.get("latest_browser_notification"),
            "last_delivery_receipt": self._state.get("last_delivery_receipt"),
        }

    async def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        await self.ensure_loaded()
        async with self._lock:
            if "enabled" in patch and patch["enabled"] is not None:
                self._state["enabled"] = bool(patch["enabled"])
            if "daily_push_time_tr" in patch and patch["daily_push_time_tr"] is not None:
                self._state["daily_push_time_tr"] = _normalize_hhmm(str(patch["daily_push_time_tr"]))
            if "browser_push_enabled" in patch and patch["browser_push_enabled"] is not None:
                self._state["browser_push_enabled"] = bool(patch["browser_push_enabled"])
            if "ntfy_enabled" in patch and patch["ntfy_enabled"] is not None:
                self._state["ntfy_enabled"] = bool(patch["ntfy_enabled"])
            if "ntfy_server_url" in patch and str(patch["ntfy_server_url"] or "").strip():
                self._state["ntfy_server_url"] = str(patch["ntfy_server_url"]).strip().rstrip("/")
            if patch.get("regenerate_ntfy_topic"):
                self._state["ntfy_topic"] = f"qe-v11-{secrets.token_hex(6)}"
            elif "ntfy_topic" in patch and str(patch["ntfy_topic"] or "").strip():
                clean_t = re.sub(r"[^a-zA-Z0-9_-]", "", str(patch["ntfy_topic"]).strip())
                if len(clean_t) >= 6:
                    self._state["ntfy_topic"] = clean_t[:64]

            if "telegram_enabled" in patch and patch["telegram_enabled"] is not None:
                self._state["telegram_enabled"] = bool(patch["telegram_enabled"])
            if "telegram_bot_token" in patch and patch["telegram_bot_token"] is not None:
                raw_tok = str(patch["telegram_bot_token"]).strip()
                if "..." not in raw_tok and raw_tok != "***":
                    self._state["telegram_bot_token"] = raw_tok
            if "telegram_chat_id" in patch and patch["telegram_chat_id"] is not None:
                self._state["telegram_chat_id"] = str(patch["telegram_chat_id"]).strip()

            sub = patch.get("web_push_subscription")
            if isinstance(sub, dict) and sub.get("endpoint"):
                subs = [
                    s for s in (self._state.get("web_push_subscriptions") or [])
                    if isinstance(s, dict) and s.get("endpoint") != sub.get("endpoint")
                ]
                subs.insert(0, sub)
                self._state["web_push_subscriptions"] = subs[:5]

            await self._save_unlocked()
            return self.public_settings()

    async def check_and_dispatch_scheduled_daily(
        self,
        arena_snapshot: dict[str, Any],
        *,
        now_ts: Optional[float] = None,
        custom_transport: Any = None,
    ) -> Optional[dict[str, Any]]:
        """
        Checks `TSİ` (`UTC+3`) clock against `daily_push_time_tr` (default `23:55`) and dispatches
        the Daily 3-Mode P&L Notification at most once per `day_key_tr`.
        """
        await self.ensure_loaded()
        if not bool(self._state.get("enabled", True)):
            return None

        ts = float(now_ts if now_ts is not None else time.time())
        dt_tr = datetime.fromtimestamp(ts, tz=_TR_TZ)
        today_key = dt_tr.strftime("%Y-%m-%d")
        if str(self._state.get("last_daily_sent_day_tr") or "") == today_key:
            return None

        target_hhmm = _normalize_hhmm(self._state.get("daily_push_time_tr"), "23:55")
        cur_hhmm = dt_tr.strftime("%H:%M")
        if cur_hhmm < target_hhmm:
            return None

        return await self.dispatch_notification(
            arena_snapshot,
            is_test=False,
            day_key_override=today_key,
            custom_transport=custom_transport,
        )

    async def dispatch_notification(
        self,
        arena_snapshot: dict[str, Any],
        *,
        is_test: bool = False,
        day_key_override: Optional[str] = None,
        custom_transport: Any = None,
    ) -> dict[str, Any]:
        """
        Sends the 3-Mode P&L summary across all enabled channels (`Browser SW/WS`, `ntfy.sh`, `Telegram`),
        fault-isolated so offline/unreachable external servers NEVER raise an exception.
        """
        await self.ensure_loaded()
        formatted = format_daily_3mode_push_text(arena_snapshot, day_key_tr=day_key_override)
        now_ts = time.time()
        now_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()
        notif_id = f"push-{int(now_ts * 1000)}-{secrets.token_hex(3)}"

        title_tr = (
            f"🔔 [TEST] {formatted['title_tr']}"
            if is_test
            else formatted["title_tr"]
        )
        full_text = f"{title_tr}\n{formatted['body_tr']}"

        channel_results: dict[str, dict[str, Any]] = {}
        delivered_channels: list[str] = []

        # 1. Channel A: Browser Service Worker / PWA + Live WebSocket Push
        if bool(self._state.get("browser_push_enabled", True)):
            browser_payload = {
                "id": notif_id,
                "kind": "TEST" if is_test else "DAILY_REPORT",
                "version": ENGINE_VERSION,
                "day_key_tr": formatted["day_key_tr"],
                "title_tr": title_tr,
                "body_tr": formatted["body_tr"],
                "full_text": full_text,
                "click_url": "/test?tab=arena",
                "created_ts": now_ts,
                "created_at": now_iso,
            }
            self._state["latest_browser_notification"] = browser_payload
            try:
                from app.services.engine_loop import ws_hub

                await ws_hub.broadcast("arena_daily_push", browser_payload)
            except Exception:
                pass
            channel_results["browser_pwa"] = {
                "attempted": True,
                "ok": True,
                "detail": "PWA Service Worker & Canlı WebSocket bildirimi kuyruğa alındı",
            }
            delivered_channels.append("browser_pwa")
        else:
            channel_results["browser_pwa"] = {"attempted": False, "ok": False, "detail": "Kapalı"}

        # 2. Channel B: 1-Tap Native Android Lock-Screen Push via `ntfy.sh`
        topic = str(self._state.get("ntfy_topic") or "").strip()
        srv = str(self._state.get("ntfy_server_url") or "https://ntfy.sh").rstrip("/")
        if bool(self._state.get("ntfy_enabled", True)) and topic:
            ntfy_url = f"{srv}/{topic}"
            headers = {
                "Title": (
                    f"[TEST] {formatted['ascii_header_title']}"
                    if is_test
                    else formatted["ascii_header_title"]
                ),
                "Priority": "high",
                "Tags": "chart_with_upwards_trend,robot",
            }
            try:
                async with httpx.AsyncClient(timeout=6.0, transport=custom_transport) as client:
                    resp = await client.post(
                        ntfy_url,
                        content=full_text.encode("utf-8"),
                        headers=headers,
                    )
                is_ok = 200 <= int(resp.status_code) < 300
                channel_results["ntfy_android"] = {
                    "attempted": True,
                    "ok": is_ok,
                    "status_code": int(resp.status_code),
                    "topic": topic,
                    "detail": "ntfy.sh üzerinden Android bildirim iletildi" if is_ok else f"HTTP {resp.status_code}",
                }
                if is_ok:
                    delivered_channels.append("ntfy_android")
            except Exception as exc:
                logger.info("[MobilePush] ntfy delivery offline/skipped (%s)", exc)
                channel_results["ntfy_android"] = {
                    "attempted": True,
                    "ok": False,
                    "topic": topic,
                    "detail": f"Ağ erişimi yok / çevrimdışı ({type(exc).__name__})",
                }
        else:
            channel_results["ntfy_android"] = {"attempted": False, "ok": False, "detail": "Kapalı"}

        # 3. Channel C: Optional Telegram Bot Push
        tg_tok = str(self._state.get("telegram_bot_token") or "").strip()
        tg_chat = str(self._state.get("telegram_chat_id") or "").strip()
        if bool(self._state.get("telegram_enabled", False)) and tg_tok and tg_chat:
            tg_url = f"https://api.telegram.org/bot{tg_tok}/sendMessage"
            try:
                async with httpx.AsyncClient(timeout=6.0, transport=custom_transport) as client:
                    resp_tg = await client.post(
                        tg_url,
                        json={
                            "chat_id": tg_chat,
                            "text": full_text,
                            "disable_web_page_preview": True,
                        },
                    )
                tg_ok = 200 <= int(resp_tg.status_code) < 300
                channel_results["telegram"] = {
                    "attempted": True,
                    "ok": tg_ok,
                    "status_code": int(resp_tg.status_code),
                    "detail": "Telegram mesajı iletildi" if tg_ok else f"HTTP {resp_tg.status_code}",
                }
                if tg_ok:
                    delivered_channels.append("telegram")
            except Exception as exc:
                channel_results["telegram"] = {
                    "attempted": True,
                    "ok": False,
                    "detail": f"Telegram erişilemedi ({type(exc).__name__})",
                }
        else:
            channel_results["telegram"] = {"attempted": False, "ok": False, "detail": "Yapılandırılmadı"}

        receipt = {
            "ok": True,
            "id": notif_id,
            "is_test": is_test,
            "version": ENGINE_VERSION,
            "sent_at": now_iso,
            "day_key_tr": formatted["day_key_tr"],
            "title_tr": title_tr,
            "body_tr": formatted["body_tr"],
            "full_text": full_text,
            "delivered_channels": delivered_channels,
            "delivered_count": len(delivered_channels),
            "channels": channel_results,
            "ntfy_subscribe_url": f"{srv}/{topic}" if topic else "",
        }

        async with self._lock:
            self._state["last_delivery_receipt"] = receipt
            if not is_test:
                self._state["last_daily_sent_day_tr"] = formatted["day_key_tr"]
            await self._save_unlocked()

        return receipt


mobile_push_service = MobilePushService()
