"""
"Yeni güncelleme" phone notice (owner's request, 2026-12-09): every new release that goes live is announced once
on the phone.

  * Android app: a push card in /api/mobile/digest (event_uid `release-<release id>`) for RELEASE_CARD_TTL_S after
    the release started; the app's own 200-UID ring shows it once.
  * ntfy (when enabled in the push settings): one message per release id, remembered in the data dir so a restart
    of the same release does not send it again.

The text comes from app/release_notes.json, updated with each release.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

NOTES_PATH = Path(__file__).resolve().parents[1] / "release_notes.json"
RELEASE_CARD_TTL_S = 48 * 3600
SLOT_ID = 20777
_STARTED_TS = time.time()


def release_id() -> str:
    for key in ("RAILWAY_DEPLOYMENT_ID", "RAILWAY_GIT_COMMIT_SHA", "GITHUB_SHA", "COMMIT_SHA"):
        val = (os.getenv(key) or "").strip()
        if val:
            return val[:12]
    return ""


def notes(path: Optional[Path] = None) -> dict[str, Any]:
    try:
        d = json.loads((path or NOTES_PATH).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def push_card(now_ts: float, ack_set: set[str], rid: Optional[str] = None, started_ts: Optional[float] = None,
              path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    rid = release_id() if rid is None else rid
    if not rid:
        return None  # local / test runs have no release id
    started = _STARTED_TS if started_ts is None else started_ts
    uid = f"release-{rid}"
    if uid in ack_set or now_ts - started > RELEASE_CARD_TTL_S:
        return None
    n = notes(path)
    return {
        "event_uid": uid,
        "kind": "RELEASE",
        "slot_id": SLOT_ID,
        "group": "QUANTUM_TRADES",
        "importance": "HIGH",
        "only_alert_once": True,
        "vibrate": True,
        "title": f"🆕 Yeni güncelleme: {n.get('title_tr') or 'Quantum Edge güncellendi'}",
        "body": str(n.get("body_tr") or "Uygulamanın yeni sürümü yayında.")[:300],
        "deep_link": str(n.get("deep_link") or "/"),
    }


def _marker_path() -> Path:
    from app.config import settings

    return Path(settings.resolved_data_dir) / "last_release_notice.txt"


async def announce_once(marker: Optional[Path] = None) -> bool:
    """Send the release notice over ntfy once per release id. Never raises."""
    rid = release_id()
    if not rid:
        return False
    p = marker or _marker_path()
    try:
        if p.exists() and p.read_text(encoding="utf-8").strip() == rid:
            return False
    except Exception:
        pass
    card = push_card(time.time(), set(), rid=rid, started_ts=time.time())
    if card is None:
        return False
    sent = False
    try:
        import httpx

        from app.notifications.mobile_push import mobile_push_service

        await mobile_push_service.ensure_loaded()
        st = mobile_push_service._state
        topic = str(st.get("ntfy_topic") or "").strip()
        srv = str(st.get("ntfy_server_url") or "https://ntfy.sh").rstrip("/")
        if st.get("enabled", True) and st.get("ntfy_enabled", True) and topic:
            async with httpx.AsyncClient(timeout=6.0) as client:
                r = await client.post(f"{srv}/{topic}", content=card["body"].encode("utf-8"),
                                      headers={"Title": "Quantum Edge: yeni guncelleme", "Priority": "default", "Tags": "new"})
            sent = 200 <= r.status_code < 300
    except Exception as exc:
        logger.info("Release notice over ntfy skipped: %s", exc)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rid, encoding="utf-8")
    except Exception:
        pass
    return sent


async def background_release_notice() -> None:
    await asyncio.sleep(90)
    await announce_once()
