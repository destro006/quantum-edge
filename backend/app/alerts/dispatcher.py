"""Concurrent Sub-Second WhatsApp Multi-Recipient Dispatcher."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import time
import uuid

import httpx

from app.alerts.formatter import format_whatsapp_signal
from app.config import settings
from app.database import get_db
from app.models import RecipientRecord, SignalRecord, WhatsAppDeliveryRecord


async def list_recipients() -> list[RecipientRecord]:
    conn = await get_db()
    try:
        cur = await conn.execute("SELECT * FROM recipients ORDER BY created_at DESC")
        rows = await cur.fetchall()
        return [
            RecipientRecord(
                id=r["id"],
                name=r["name"],
                phone=r["phone"],
                assigned_pairs=json.loads(r["assigned_pairs_json"]),
                min_confidence=int(r["min_confidence"]),
                enabled=bool(r["enabled"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]
    finally:
        await conn.close()


async def list_deliveries(limit: int = 50) -> list[WhatsAppDeliveryRecord]:
    conn = await get_db()
    try:
        cur = await conn.execute(
            "SELECT * FROM whatsapp_deliveries ORDER BY sent_at DESC LIMIT ?", (limit,)
        )
        rows = await cur.fetchall()
        return [
            WhatsAppDeliveryRecord(
                id=r["id"],
                signal_id=r["signal_id"],
                symbol=r["symbol"],
                recipient_id=r["recipient_id"],
                recipient_name=r["recipient_name"],
                recipient_phone=r["recipient_phone"],
                status=r["status"],
                mode=r["mode"],
                latency_ms=int(r["latency_ms"]),
                message_preview=r["message_preview"],
                error=r["error"],
                sent_at=r["sent_at"],
            )
            for r in rows
        ]
    finally:
        await conn.close()


async def _send_to_recipient(
    client: httpx.AsyncClient,
    recipient: RecipientRecord,
    signal: SignalRecord,
    message: str,
) -> WhatsAppDeliveryRecord:
    started = time.perf_counter()
    status = "DEMO_PREVIEW"
    mode = "demo_preview"
    error: str | None = None
    latency_ms = 12

    try:
        resp = await client.post(
            f"{settings.whatsapp_bridge_url}/send",
            json={
                "phone": recipient.phone,
                "message": message,
                "metaToken": settings.meta_wa_token or None,
                "metaPhoneId": settings.meta_wa_phone_id or None,
            },
        )
        elapsed_ms = max(1, int((time.perf_counter() - started) * 1000))
        if resp.status_code == 200:
            data = resp.json()
            mode = str(data.get("mode", "demo_preview"))
            latency_ms = int(data.get("latency_ms", elapsed_ms))
            status = "DEMO_PREVIEW" if mode == "demo_preview" else "DELIVERED"
        else:
            status = "FAILED"
            latency_ms = elapsed_ms
            error = resp.text[:160]
    except Exception as exc:
        # Clean offline fallback if whatsapp-bridge isn't started separately
        latency_ms = max(4, int((time.perf_counter() - started) * 1000))
        status = "DEMO_PREVIEW"
        mode = "local_preview"
        error = f"Bridge offline ({type(exc).__name__}); logged preview"

    return WhatsAppDeliveryRecord(
        id=str(uuid.uuid4()),
        signal_id=signal.id,
        symbol=signal.symbol,
        recipient_id=recipient.id,
        recipient_name=recipient.name,
        recipient_phone=recipient.phone,
        status=status,  # type: ignore[arg-type]
        mode=mode,
        latency_ms=latency_ms,
        message_preview=message,
        error=error,
        sent_at=datetime.now(timezone.utc).isoformat(),
    )


AUTO_WA_DEDUP_SEC = 2700.0
_auto_wa_dedup: dict[tuple[str, str], float] = {}


def reset_whatsapp_dedup_state() -> None:
    _auto_wa_dedup.clear()


def is_actionable_for_auto_whatsapp(signal: SignalRecord) -> bool:
    """Automatic live alerts fire ONLY for open-market actionable BUY/SELL signals with zero vetoes/quarantine."""
    if not (
        signal.can_execute
        and signal.status == "QUALIFIED"
        and signal.direction in ("BUY", "SELL")
        and signal.block_reason is None
        and signal.pair_tier != "QUARANTINED"
    ):
        return False
    try:
        from app.market.feed import market_feed

        if not market_feed.is_market_open(signal.symbol):
            return False
        if market_feed.quote_status(signal.symbol)[0] == "MARKET_CLOSED":
            return False
    except Exception:
        pass
    return True


async def dispatch_signal_to_recipients(
    signal: SignalRecord,
    force_all: bool = False,
    manual_trigger: bool = False,
    now_override_ts: float | None = None,
) -> list[WhatsAppDeliveryRecord]:
    if not manual_trigger and not force_all and not is_actionable_for_auto_whatsapp(signal):
        return []
    if settings.signals_observation_mode and not manual_trigger:
        return []  # observation mode: signals are shown on screen only, never auto-notified

    now_ts = float(now_override_ts) if now_override_ts is not None else time.time()
    if not manual_trigger and not force_all:
        dedup_key = (str(signal.symbol).upper(), str(signal.direction).upper())
        last_sent = _auto_wa_dedup.get(dedup_key)
        if last_sent is not None and (now_ts - last_sent) < AUTO_WA_DEDUP_SEC:
            return []

    recipients = await list_recipients()
    matching = [
        r
        for r in recipients
        if r.enabled
        and (force_all or "ALL" in r.assigned_pairs or signal.symbol in r.assigned_pairs)
        and (force_all or signal.confidence >= r.min_confidence)
    ]
    if not matching:
        return []

    message = format_whatsapp_signal(signal)
    async with httpx.AsyncClient(timeout=2.5) as client:
        deliveries = await asyncio.gather(
            *(_send_to_recipient(client, r, signal, message) for r in matching)
        )

    conn = await get_db()
    try:
        await conn.executemany(
            """
            INSERT INTO whatsapp_deliveries (
                id, signal_id, symbol, recipient_id, recipient_name, recipient_phone,
                status, mode, latency_ms, message_preview, error, sent_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    d.id,
                    d.signal_id,
                    d.symbol,
                    d.recipient_id,
                    d.recipient_name,
                    d.recipient_phone,
                    d.status,
                    d.mode,
                    d.latency_ms,
                    d.message_preview,
                    d.error,
                    d.sent_at,
                )
                for d in deliveries
            ],
        )
        await conn.commit()
    finally:
        await conn.close()

    if deliveries and not manual_trigger and not force_all:
        _auto_wa_dedup[(str(signal.symbol).upper(), str(signal.direction).upper())] = now_ts

    return list(deliveries)


async def dispatch_lifecycle_message_to_recipients(
    symbol: str,
    message: str,
    event_id: str | None = None,
) -> list[WhatsAppDeliveryRecord]:
    """Dispatch Turkish trade lifecycle alerts (Open, TP1/BE/Trailing, Close, Daily PnL)."""
    recipients = await list_recipients()
    matching = [
        r
        for r in recipients
        if r.enabled and ("ALL" in r.assigned_pairs or symbol in r.assigned_pairs)
    ]
    if not matching:
        return []

    stub_id = event_id or f"lifecycle-{uuid.uuid4().hex[:12]}"

    async def _send_raw(client: httpx.AsyncClient, recipient: RecipientRecord) -> WhatsAppDeliveryRecord:
        started = time.perf_counter()
        status = "DEMO_PREVIEW"
        mode = "demo_preview"
        error: str | None = None
        latency_ms = 12
        try:
            resp = await client.post(
                f"{settings.whatsapp_bridge_url}/send",
                json={
                    "phone": recipient.phone,
                    "message": message,
                    "metaToken": settings.meta_wa_token or None,
                    "metaPhoneId": settings.meta_wa_phone_id or None,
                },
            )
            elapsed_ms = max(1, int((time.perf_counter() - started) * 1000))
            if resp.status_code == 200:
                data = resp.json()
                mode = str(data.get("mode", "demo_preview"))
                latency_ms = int(data.get("latency_ms", elapsed_ms))
                status = "DEMO_PREVIEW" if mode == "demo_preview" else "DELIVERED"
            else:
                status = "FAILED"
                latency_ms = elapsed_ms
                error = resp.text[:160]
        except Exception as exc:
            latency_ms = max(4, int((time.perf_counter() - started) * 1000))
            status = "DEMO_PREVIEW"
            mode = "local_preview"
            error = f"Bridge offline ({type(exc).__name__}); logged preview"
        return WhatsAppDeliveryRecord(
            id=str(uuid.uuid4()),
            signal_id=stub_id,
            symbol=symbol,
            recipient_id=recipient.id,
            recipient_name=recipient.name,
            recipient_phone=recipient.phone,
            status=status,  # type: ignore[arg-type]
            mode=mode,
            latency_ms=latency_ms,
            message_preview=message,
            error=error,
            sent_at=datetime.now(timezone.utc).isoformat(),
        )

    async with httpx.AsyncClient(timeout=2.5) as client:
        deliveries = await asyncio.gather(*(_send_raw(client, r) for r in matching))

    conn = await get_db()
    try:
        await conn.executemany(
            """
            INSERT INTO whatsapp_deliveries (
                id, signal_id, symbol, recipient_id, recipient_name, recipient_phone,
                status, mode, latency_ms, message_preview, error, sent_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    d.id, d.signal_id, d.symbol, d.recipient_id, d.recipient_name, d.recipient_phone,
                    d.status, d.mode, d.latency_ms, d.message_preview, d.error, d.sent_at,
                )
                for d in deliveries
            ],
        )
        await conn.commit()
    finally:
        await conn.close()
    return list(deliveries)
