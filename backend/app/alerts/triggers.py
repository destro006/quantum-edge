"""Persistent Price & Alpha-Score Trigger Alarms (`🔔 Tetikte Bildir` / `Kırılımda Bildir`).

Persists user-configured breakout/trigger alarms in `quantum_brain.db` (SQLite WAL),
evaluates them in O(N) (<0.05ms) on every 1s market tick, and dispatches:
  1. WebSocket `trigger_alert_fired` event -> instant In-App Toast across `/`, `/ozel`, `/test`
  2. Server-Driven Android Push card in `/api/mobile/digest`
  3. Optional Turkish `BUY / SELL` WhatsApp notification via `dispatch_lifecycle_message_to_recipients`
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import sqlite3
import time
import uuid
from typing import Any

from app.config import settings
from app.market.feed import market_feed
from app.market.instruments import get_instrument

logger = logging.getLogger("quantum_edge.trigger_alerts")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TriggerAlertService:
    def __init__(self) -> None:
        self._loaded_db: str = ""
        self._active_by_id: dict[str, dict[str, Any]] = {}
        self._recent_fired: list[dict[str, Any]] = []
        self._lock = asyncio.Lock()

    def _db_path(self) -> str:
        return str(settings.brain_db_path)

    def _init_table_sync(self, db_path: str) -> list[dict[str, Any]]:
        conn = sqlite3.connect(db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trigger_alerts (
                    id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    trigger_price REAL NOT NULL DEFAULT 0,
                    min_alpha_score INTEGER NOT NULL DEFAULT 0,
                    notify_whatsapp INTEGER NOT NULL DEFAULT 1,
                    note_tr TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    created_at TEXT NOT NULL,
                    triggered_at TEXT,
                    triggered_price REAL
                )
                """
            )
            conn.commit()
            cur = conn.execute(
                "SELECT * FROM trigger_alerts WHERE status = 'ACTIVE' ORDER BY created_at DESC"
            )
            return [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()

    async def ensure_loaded(self) -> None:
        db_path = self._db_path()
        if self._loaded_db == db_path:
            return
        async with self._lock:
            if self._loaded_db == db_path:
                return
            rows = await asyncio.to_thread(self._init_table_sync, db_path)
            self._active_by_id = {
                str(r["id"]): {
                    **r,
                    "trigger_price": float(r.get("trigger_price") or 0.0),
                    "min_alpha_score": int(r.get("min_alpha_score") or 0),
                    "notify_whatsapp": bool(r.get("notify_whatsapp", 1)),
                }
                for r in rows
            }
            self._loaded_db = db_path

    async def list_alerts(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        await self.ensure_loaded()
        db_path = self._db_path()

        def _query() -> list[dict[str, Any]]:
            conn = sqlite3.connect(db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            try:
                if status:
                    cur = conn.execute(
                        "SELECT * FROM trigger_alerts WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                        (status.upper(), int(limit)),
                    )
                else:
                    cur = conn.execute(
                        "SELECT * FROM trigger_alerts ORDER BY created_at DESC LIMIT ?",
                        (int(limit),),
                    )
                return [
                    {
                        **dict(r),
                        "trigger_price": float(r["trigger_price"] or 0.0),
                        "min_alpha_score": int(r["min_alpha_score"] or 0),
                        "notify_whatsapp": bool(r["notify_whatsapp"]),
                    }
                    for r in cur.fetchall()
                ]
            finally:
                conn.close()

        return await asyncio.to_thread(_query)

    async def create_alert(
        self,
        symbol: str,
        direction: str,
        trigger_price: float = 0.0,
        min_alpha_score: int = 0,
        notify_whatsapp: bool = True,
        note_tr: str = "",
    ) -> dict[str, Any]:
        await self.ensure_loaded()
        spec = get_instrument(symbol)
        dir_u = str(direction or "BUY").upper()
        if dir_u not in ("BUY", "SELL"):
            dir_u = "BUY"
        trig_px = round(max(0.0, float(trigger_price or 0.0)), spec.decimals)
        min_sc = max(0, min(100, int(min_alpha_score or 0)))
        if trig_px <= 0 and min_sc <= 0:
            raise ValueError("Tetik fiyatı veya minimum Alfa skoru belirtilmelidir.")

        # Deduplicate identical active alert on same symbol + direction
        for existing in list(self._active_by_id.values()):
            if existing["symbol"] == spec.symbol and existing["direction"] == dir_u:
                await self.delete_alert(str(existing["id"]))

        alert_id = f"trg-{uuid.uuid4().hex[:10]}"
        created = _now_iso()
        record: dict[str, Any] = {
            "id": alert_id,
            "symbol": spec.symbol,
            "direction": dir_u,
            "trigger_price": trig_px,
            "min_alpha_score": min_sc,
            "notify_whatsapp": bool(notify_whatsapp),
            "note_tr": str(note_tr or "").strip(),
            "status": "ACTIVE",
            "created_at": created,
            "triggered_at": None,
            "triggered_price": None,
        }
        db_path = self._db_path()

        def _insert() -> None:
            conn = sqlite3.connect(db_path, timeout=10.0)
            try:
                conn.execute(
                    """
                    INSERT INTO trigger_alerts (
                        id, symbol, direction, trigger_price, min_alpha_score,
                        notify_whatsapp, note_tr, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
                    """,
                    (
                        alert_id,
                        spec.symbol,
                        dir_u,
                        trig_px,
                        min_sc,
                        1 if notify_whatsapp else 0,
                        record["note_tr"],
                        created,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

        await asyncio.to_thread(_insert)
        self._active_by_id[alert_id] = record
        return dict(record)

    async def delete_alert(self, alert_id: str) -> bool:
        await self.ensure_loaded()
        existed = self._active_by_id.pop(alert_id, None) is not None
        db_path = self._db_path()

        def _cancel() -> int:
            conn = sqlite3.connect(db_path, timeout=10.0)
            try:
                cur = conn.execute(
                    "UPDATE trigger_alerts SET status = 'CANCELLED' WHERE id = ? AND status = 'ACTIVE'",
                    (alert_id,),
                )
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()

        changed = await asyncio.to_thread(_cancel)
        return bool(existed or changed > 0)

    def recent_mobile_push_cards(self, ack_set: set[str], now_ts: float, max_cards: int = 2) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        # Retain recent fired events up to 30 minutes for mobile digest polling
        self._recent_fired = [
            ev for ev in self._recent_fired if (now_ts - float(ev.get("fired_ts", 0.0))) <= 1800.0
        ]
        for ev in reversed(self._recent_fired):
            if len(cards) >= max_cards:
                break
            uid = f"TRIGGER-{ev['id']}"
            if uid in ack_set:
                continue
            sym = str(ev["symbol"])
            d_u = str(ev["direction"])
            side_tr = "BUY (AL)" if d_u == "BUY" else "SELL (SAT)"
            cards.append(
                {
                    "event_uid": uid,
                    "kind": "TRIGGER",
                    "symbol": sym,
                    "direction": d_u,
                    "slot_id": 52000 + (hash(sym) & 0x1FFF),
                    "group": "QUANTUM_TRIGGERS",
                    "importance": "HIGH",
                    "only_alert_once": True,
                    "vibrate": True,
                    "title": f"🔔 Kırılım Tetiklendi: {sym} {side_tr}",
                    "body": str(ev.get("message_tr") or f"Güncel Fiyat: {ev.get('triggered_price')}"),
                    "deep_link": f"/?symbol={sym}",
                }
            )
        return cards

    async def evaluate_tick(
        self,
        price_map: dict[str, float],
        alpha_scores: dict[str, int] | None = None,
        ws_hub: Any | None = None,
    ) -> list[dict[str, Any]]:
        await self.ensure_loaded()
        if not self._active_by_id:
            return []

        fired_list: list[dict[str, Any]] = []
        now_iso = _now_iso()
        now_ts = time.time()
        scores = alpha_scores or {}

        for alert_id, al in list(self._active_by_id.items()):
            sym = str(al["symbol"])
            if not market_feed.is_market_open(sym):
                continue
            px = float(price_map.get(sym) or 0.0)
            if px <= 0:
                continue
            d_u = str(al["direction"]).upper()
            trig_px = float(al.get("trigger_price") or 0.0)
            min_sc = int(al.get("min_alpha_score") or 0)
            cur_sc = int(scores.get(sym, 0))

            price_ok = True
            if trig_px > 0:
                price_ok = (px >= trig_px) if d_u == "BUY" else (px <= trig_px)
            score_ok = True
            if min_sc > 0:
                score_ok = cur_sc >= min_sc

            if price_ok and score_ok:
                self._active_by_id.pop(alert_id, None)
                spec = get_instrument(sym)
                side_tr = "BUY (AL)" if d_u == "BUY" else "SELL (SAT)"
                msg_tr = (
                    f"🔔 {sym} {side_tr} tetik seviyesi kırıldı! "
                    f"Tetik: {trig_px:.{spec.decimals}f} → Anlık: {px:.{spec.decimals}f}"
                    if trig_px > 0
                    else f"🔔 {sym} {side_tr} Alfa skoru hedefe ulaştı (%{cur_sc} ≥ %{min_sc}) · Anlık: {px:.{spec.decimals}f}"
                )
                fired_rec = {
                    **al,
                    "status": "TRIGGERED",
                    "triggered_at": now_iso,
                    "triggered_price": round(px, spec.decimals),
                    "fired_ts": now_ts,
                    "message_tr": msg_tr,
                }
                fired_list.append(fired_rec)
                self._recent_fired.append(fired_rec)

        if not fired_list:
            return []

        db_path = self._db_path()

        def _mark_fired_sync() -> None:
            conn = sqlite3.connect(db_path, timeout=10.0)
            try:
                conn.executemany(
                    """
                    UPDATE trigger_alerts
                    SET status = 'TRIGGERED', triggered_at = ?, triggered_price = ?
                    WHERE id = ?
                    """,
                    [(f["triggered_at"], f["triggered_price"], f["id"]) for f in fired_list],
                )
                conn.commit()
            finally:
                conn.close()

        await asyncio.to_thread(_mark_fired_sync)

        for f in fired_list:
            if ws_hub is not None:
                try:
                    await ws_hub.broadcast("trigger_alert_fired", f)
                except Exception:
                    pass
            if f.get("notify_whatsapp"):
                try:
                    from app.alerts.dispatcher import dispatch_lifecycle_message_to_recipients

                    spec = get_instrument(str(f["symbol"]))
                    d_lbl = "🟢 İŞLEM YÖNÜ: BUY (AL)" if f["direction"] == "BUY" else "🔴 İŞLEM YÖNÜ: SELL (SAT)"
                    wa_msg = (
                        f"🔔 QUANTUM EDGE KIRILIM ALARMI | {f['symbol']}\n"
                        f"{d_lbl}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"🎯 Tetik Seviyesi: {float(f['trigger_price']):.{spec.decimals}f}\n"
                        f"⚡ Anlık Fiyat: {float(f['triggered_price']):.{spec.decimals}f}\n"
                        f"📌 Not: {f['message_tr']}"
                    )
                    await dispatch_lifecycle_message_to_recipients(
                        str(f["symbol"]), wa_msg, event_id=f"trig-{f['id']}"
                    )
                except Exception:
                    logger.debug("Trigger alert WhatsApp dispatch failed for %s", f["symbol"], exc_info=True)

        return fired_list


trigger_alert_service = TriggerAlertService()
