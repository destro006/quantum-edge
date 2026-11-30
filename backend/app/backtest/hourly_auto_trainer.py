"""
24/7 Autonomous Hourly Blind-Test & Causal Self-Learning Daemon (`HourlyAutonomousBlindTrainer`).

Capabilities & Mathematical Guarantees:
1. Enabled by Default (`enabled = True`), Persisted in `quantum_brain.db`:
   - Runs a lightweight warm check `90s` after boot (if last run was `> 55m` ago) and triggers
     automatically every `60` minutes aligned right after hourly candle close (`:02` past the hour).
   - Evaluates pairs in `5-pair` memory-safe chunks inside `asyncio.to_thread` so live WebSocket ticks
     and UI rendering never stutter.
2. Strict Zero-Duplicate Overfitting (`lesson_hash` SHA-1 Deduplication) & Zero-Lookahead (`0-Bar` Leakage):
   - Stage A mines newly closed real candles (`15m`, `30m`, `1h`, `synthetic == False`) strictly prior to
     `T_oos_cutoff` (with `10`-bar Purged Embargo), computing `sha1(f"{symbol}:{tf}:{entry_ts}:{side}")`
     against `hourly_lesson_dedup` so the AI NEVER trains twice on the same candle/setup!
   - `Eğitim Turu (#generation)` increments ONLY when `new_unique_lessons >= 1`.
   - Stage B immediately runs a strict Zero-Lookahead Blind Exam on untouched Out-of-Sample bars
     (`t >= T_oos_cutoff`) with real spread + fees + `1%` (`$1.00`) stop-distance risk sizing, promoting
     ML weights to live `AI Otopilot` & `Pro` ONLY if `Do-No-Harm` passes (`oos_pf >= raw_pf` or `oos_ev_r > 0`).
3. `500 MB`-Safe Bounded SQLite Retention & `TSİ` (`UTC+3`) Daily Consolidated Report:
   - `hourly_blind_runs` capped at latest `168` rows (7 days),
   - `daily_blind_reports` capped at latest `90` days,
   - `hourly_lesson_dedup` capped at latest `12,000` hashes,
   - Followed by `PRAGMA wal_checkpoint(PASSIVE)` (and `/tmp` fallback if `/data` ever hits `SQLITE_FULL`).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Optional
import uuid

import aiosqlite
from pydantic import BaseModel

from app.backtest.blind_engine import (
    BlindBacktestConfig,
    _aggregate_portfolio_ledger,
    _build_legacy_uncalibrated_cfg,
    _capture_brain_causal_snapshot,
    _synthesize_learned_rules_and_lessons,
    _train_prior_on_pre_split_bars,
    compute_causal_features_matrix,
    load_historical_candles_for_backtest,
    resolve_target_symbols,
    run_blind_backtest_pair,
)
from app.brain.disk_guard import apply_volume_safe_pragmas_async, rescue_data_volume_via_tmp
from app.brain.triple_barrier import (
    DEFAULT_EMBARGO_BARS,
    fit_purged_embargo_meta_labeler,
    label_candles_triple_barrier_events,
)
from app.config import settings
from app.core.version import (
    ENGINE_CODENAME,
    ENGINE_VERSION,
    format_engine_cycle_label_tr,
    make_backtest_job_id,
)
from app.core.volume_guard import resolve_tmp_fallback_db_path
from app.market.instruments import INSTRUMENTS, POOL_80_INSTRUMENTS, get_instrument
from app.market.schedule import evaluate_market_schedule
from app.models import InstrumentSpec

logger = logging.getLogger("quantum_edge.hourly_auto_trainer")

_TR_TZ = timezone(timedelta(hours=3))

from app.core.volume_guard import row_cap as _row_cap

MAX_HOURLY_RUNS_ROWS: int = _row_cap(168)         # 7 days * 24 h (x10 on a large volume)
MAX_DAILY_REPORTS_ROWS: int = _row_cap(90)        # 90 days of daily summaries (x10 on a large volume)
MAX_LESSON_DEDUP_HASHES: int = _row_cap(12_000)   # ~1.2 MB index footprint per 12k hashes
PAIR_CHUNK_SIZE: int = 5                # Memory-safe 5-pair chunks
BOOT_WARM_DELAY_SEC: float = 90.0       # Initial check 90s after FastAPI boot
MIN_GAP_FOR_WARM_RUN_SEC: float = 55 * 60.0

HOURLY_TRAINER_DDL: str = """
CREATE TABLE IF NOT EXISTS hourly_trainer_state (
    id INTEGER PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_run_ts REAL NOT NULL DEFAULT 0.0,
    last_run_iso TEXT NOT NULL DEFAULT '',
    next_run_ts REAL NOT NULL DEFAULT 0.0,
    rotation_cursor INTEGER NOT NULL DEFAULT 0,
    total_runs_all_time INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS hourly_lesson_dedup (
    lesson_hash TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    entry_ts INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hourly_blind_runs (
    run_id TEXT PRIMARY KEY,
    run_ts_utc REAL NOT NULL,
    run_iso_utc TEXT NOT NULL,
    hour_label_tr TEXT NOT NULL,
    day_key_tr TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    generation INTEGER NOT NULL,
    new_lessons_learned INTEGER NOT NULL DEFAULT 0,
    rules_updated INTEGER NOT NULL DEFAULT 0,
    trades_count INTEGER NOT NULL DEFAULT 0,
    wins_count INTEGER NOT NULL DEFAULT 0,
    losses_count INTEGER NOT NULL DEFAULT 0,
    win_rate_pct REAL NOT NULL DEFAULT 0.0,
    rr_ratio REAL NOT NULL DEFAULT 0.0,
    profit_factor REAL NOT NULL DEFAULT 0.0,
    net_pnl_usd REAL NOT NULL DEFAULT 0.0,
    ending_equity_usd REAL NOT NULL DEFAULT 100.0,
    ev_r REAL NOT NULL DEFAULT 0.0,
    max_dd_pct REAL NOT NULL DEFAULT 0.0,
    passing_pairs_str TEXT NOT NULL DEFAULT '0/0',
    promoted_weights INTEGER NOT NULL DEFAULT 1,
    top_pairs_json TEXT NOT NULL DEFAULT '[]',
    muted_pairs_json TEXT NOT NULL DEFAULT '[]',
    ai_note_tr TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_hourly_runs_day_ts ON hourly_blind_runs(day_key_tr, run_ts_utc DESC);

CREATE TABLE IF NOT EXISTS daily_blind_reports (
    day_key_tr TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    generation INTEGER NOT NULL,
    runs_completed INTEGER NOT NULL DEFAULT 0,
    first_run_pf REAL NOT NULL DEFAULT 0.0,
    first_run_pnl_usd REAL NOT NULL DEFAULT 0.0,
    latest_run_pf REAL NOT NULL DEFAULT 0.0,
    latest_run_pnl_usd REAL NOT NULL DEFAULT 0.0,
    latest_equity_usd REAL NOT NULL DEFAULT 100.0,
    best_run_pnl_usd REAL NOT NULL DEFAULT 0.0,
    avg_pf REAL NOT NULL DEFAULT 0.0,
    avg_ev_r REAL NOT NULL DEFAULT 0.0,
    total_new_lessons_today INTEGER NOT NULL DEFAULT 0,
    promoted_pairs_json TEXT NOT NULL DEFAULT '[]',
    muted_chop_pairs_json TEXT NOT NULL DEFAULT '[]',
    daily_copyable_report_text TEXT NOT NULL DEFAULT ''
);
"""


class AutoHourlyToggleRequest(BaseModel):
    enabled: Optional[bool] = None


def compute_lesson_dedup_hash(symbol: str, timeframe: str, entry_ts: int, side: str) -> str:
    raw = f"{symbol.strip().upper()}:{timeframe.strip().lower()}:{int(entry_ts)}:{side.strip().upper()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _now_utc_ts() -> float:
    return time.time()


def _ts_to_tr_dt(ts_utc: float) -> datetime:
    return datetime.fromtimestamp(ts_utc, tz=_TR_TZ)


def _day_key_tr(ts_utc: Optional[float] = None) -> str:
    return _ts_to_tr_dt(ts_utc if ts_utc is not None else _now_utc_ts()).strftime("%Y-%m-%d")


def _hour_label_tr(ts_utc: Optional[float] = None) -> str:
    return _ts_to_tr_dt(ts_utc if ts_utc is not None else _now_utc_ts()).strftime("%H:%M TSİ")


def _fmt_signed_usd(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.2f}"


def compute_next_hourly_slot_ts(now_ts: Optional[float] = None) -> float:
    """Next `:02` minute mark past the upcoming hour so hourly candles have cleanly closed."""
    now = float(now_ts if now_ts is not None else _now_utc_ts())
    base_hour = int(now // 3600) * 3600
    candidate = float(base_hour + 120)  # HH:02:00
    if candidate <= now + 30.0:
        candidate = float(base_hour + 3600 + 120)
    return candidate


def format_daily_autonomous_report_text(
    *,
    day_key_tr: str,
    enabled: bool,
    generation: int,
    total_samples: int,
    active_rules: int,
    hourly_runs_asc: list[dict[str, Any]],
) -> str:
    runs_count = len(hourly_runs_asc)
    status_str = "AKTİF" if enabled else "DURAKLATILDI"

    if runs_count == 0:
        return "\n".join(
            [
                "══════════════════════════════════════════════════",
                "QUANTUM EDGE — GÜNLÜK OTONOM KÖR TEST & AI RAPORU",
                f"Tarih (TSİ)  : {day_key_tr} | Motor: {ENGINE_VERSION} | Tur: #{generation}",
                f"Otonom Döngü : {status_str} (Bugün 0 Saatlik Kör Test Koştu)",
                "──────────────────────────────────────────────────",
                "[1] BUGÜNKÜ AI ÖĞRENME ÖZETİ",
                f"• Yeni Öğrenilen Tekil Ders : +0 Ders (Toplam: {total_samples})",
                "• Günün İlk Testi -> Son Testi: İlk saatlik döngü bekleniyor...",
                f"• Aktif Kural / Susturulan  : {active_rules} Kural · 0 Testere Parite",
                "──────────────────────────────────────────────────",
                "[2] SON SAATLİK KÖR TEST DURUMU (Bekleniyor)",
                "• Sistem her saat başı (:02) yeni kapanan mumlarda otomatik eğitilir,",
                "  dokunulmamış gelecek pencerede %100 kör test yapar ve bu raporu günceller.",
                "• Dilerseniz üstteki '⚡ Şimdi Koştur' butonuyla ilk saatlik testi hemen tetikleyebilirsiniz.",
                "══════════════════════════════════════════════════",
            ]
        )

    first_r = hourly_runs_asc[0]
    last_r = hourly_runs_asc[-1]
    new_lessons_today = sum(int(r.get("new_lessons_learned", 0)) for r in hourly_runs_asc)

    first_pf = float(first_r.get("profit_factor", 0.0))
    first_pnl = _fmt_signed_usd(float(first_r.get("net_pnl_usd", 0.0)))
    last_pf = float(last_r.get("profit_factor", 0.0))
    last_pnl_val = float(last_r.get("net_pnl_usd", 0.0))
    last_pnl = _fmt_signed_usd(last_pnl_val)
    last_eq = float(last_r.get("ending_equity_usd", 100.0 + last_pnl_val))

    trades = int(last_r.get("trades_count", 0))
    wr = float(last_r.get("win_rate_pct", 0.0))
    rr = float(last_r.get("rr_ratio", 0.0))
    dd = float(last_r.get("max_dd_pct", 0.0))
    ev_r = float(last_r.get("ev_r", 0.0))
    ev_str = f"{'+' if ev_r >= 0 else ''}{ev_r:.2f}"
    pass_pairs = str(last_r.get("passing_pairs_str") or "0/0")
    last_hour_tr = str(last_r.get("hour_label_tr") or "Son Saat")

    all_muted: set[str] = set()
    pair_agg_pnl: dict[str, float] = {}
    for r in hourly_runs_asc:
        for mp in r.get("muted_pairs") or []:
            if mp:
                all_muted.add(str(mp))
        for tp in r.get("top_pairs") or []:
            if isinstance(tp, dict) and tp.get("symbol"):
                s_k = str(tp["symbol"])
                pair_agg_pnl[s_k] = pair_agg_pnl.get(s_k, 0.0) + float(tp.get("net_pnl_usd", 0.0))

    top_sorted = sorted(pair_agg_pnl.items(), key=lambda kv: kv[1], reverse=True)
    top_pairs_tr = (
        ", ".join(f"{sym} ({_fmt_signed_usd(pnl)})" for sym, pnl in top_sorted[:3] if pnl > 0)
        if any(p > 0 for _, p in top_sorted)
        else "Pozitif ayrışan parite taranıyor"
    )

    timeline_lines: list[str] = []
    for hr in hourly_runs_asc[-6:]:
        h_lbl = str(hr.get("hour_label_tr") or "--:--")
        h_lsn = int(hr.get("new_lessons_learned", 0))
        h_trd = int(hr.get("trades_count", 0))
        h_pf = float(hr.get("profit_factor", 0.0))
        h_pnl = _fmt_signed_usd(float(hr.get("net_pnl_usd", 0.0)))
        timeline_lines.append(
            f"  • {h_lbl:<9s} | +{h_lsn:<2d} Ders | {h_trd:<2d} İşl | PF {h_pf:4.2f} | {h_pnl}"
        )
    compact_hourly_lines = "\n".join(timeline_lines)

    if last_pf >= 1.30 and last_pnl_val > 0:
        daily_verdict_tr = "Pozitif OOS beklenti doğrulandı; canlı AI ağırlıkları aktif korundu."
    elif last_pf >= first_pf and runs_count > 1:
        daily_verdict_tr = "Saatlik öz-öğrenme PF ivmesini iyileştirdi; seçici filtre devrede."
    else:
        daily_verdict_tr = "Do-No-Harm kalkanı aktif; düşük beklentili testere kurulumları susturuldu."

    return "\n".join(
        [
            "══════════════════════════════════════════════════",
            "QUANTUM EDGE — GÜNLÜK OTONOM KÖR TEST & AI RAPORU",
            f"Tarih (TSİ)  : {day_key_tr} | Motor: {ENGINE_VERSION} | Tur: #{generation}",
            f"Otonom Döngü : {status_str} (Bugün {runs_count} Saatlik Kör Test Koştu)",
            "──────────────────────────────────────────────────",
            "[1] BUGÜNKÜ AI ÖĞRENME ÖZETİ",
            f"• Yeni Öğrenilen Tekil Ders : +{new_lessons_today} Ders (Toplam: {total_samples})",
            f"• Günün İlk Testi -> Son Testi: PF {first_pf:.2f} ({first_pnl}) ➔ PF {last_pf:.2f} ({last_pnl})",
            f"• Aktif Kural / Susturulan  : {active_rules} Kural · {len(all_muted)} Testere Parite",
            "──────────────────────────────────────────────────",
            f"[2] SON SAATLİK KÖR TEST DURUMU ({last_hour_tr})",
            f"• Kasa ($100 Baz): $100.00 -> ${last_eq:.2f} ({last_pnl} | PF: {last_pf:.2f})",
            f"• İşlem & Oranlar: {trades} İşl. (WR %{wr:.1f} · R:R 1:{rr:.2f} · DD %{dd:.1f})",
            f"• Beklenti (EV)  : {ev_str}R / işlem | Geçen Parite: {pass_pairs}",
            "──────────────────────────────────────────────────",
            "[3] SAATLİK ZAMAN ÇİZELGESİ & ÖNE ÇIKAN PARİTELER",
            compact_hourly_lines,
            f"• Günün Şampiyonları: {top_pairs_tr}",
            f"• AI Gün Sonu Notu  : {daily_verdict_tr}",
            "══════════════════════════════════════════════════",
        ]
    )


class HourlyAutonomousBlindTrainer:
    """24/7 Autonomous Hourly Blind-Test & Deduplicated Self-Learning Orchestrator."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._explicit_db_path = db_path
        self._tmp_fallback_path: Optional[Path] = None
        self._ready_db_path: Optional[Path] = None
        self._run_lock = asyncio.Lock()
        self.enabled: bool = True
        self.is_running: bool = False
        self.last_run_ts: float = 0.0
        self.last_run_iso: str = ""
        self.next_run_ts: float = compute_next_hourly_slot_ts()
        self.rotation_cursor: int = 0
        self.total_runs_all_time: int = 0
        self._today_lessons_cache: dict[str, int] = {}
        self._state_loaded: bool = False

    def get_today_lessons_cached(self, day_key_tr: str) -> int:
        return int(self._today_lessons_cache.get(str(day_key_tr), 0) or 0)

    def _db_path(self) -> Path:
        if self._tmp_fallback_path is not None:
            return self._tmp_fallback_path
        if self._explicit_db_path:
            p = Path(self._explicit_db_path)
        else:
            p = Path(settings.brain_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    async def _connect(self) -> aiosqlite.Connection:
        db_p = self._db_path()
        try:
            conn = await aiosqlite.connect(str(db_p), timeout=15.0)
            conn.row_factory = aiosqlite.Row
            await apply_volume_safe_pragmas_async(conn, db_p, is_tmp=bool(self._tmp_fallback_path))
            if self._ready_db_path != db_p:
                await conn.executescript(HOURLY_TRAINER_DDL)
                await conn.commit()
                self._ready_db_path = db_p
            return conn
        except Exception as exc:
            logger.warning("[HourlyAutoTrainer] DB open failed on %s (%s); switching to /tmp fallback", db_p, exc)
            await asyncio.to_thread(rescue_data_volume_via_tmp, db_p.parent, brain_db_path=db_p)
            self._tmp_fallback_path = resolve_tmp_fallback_db_path("qe_hourly_trainer_fallback.db")
            self._ready_db_path = None
            conn2 = await aiosqlite.connect(str(self._tmp_fallback_path), timeout=15.0)
            conn2.row_factory = aiosqlite.Row
            await apply_volume_safe_pragmas_async(conn2, self._tmp_fallback_path, is_tmp=True)
            await conn2.executescript(HOURLY_TRAINER_DDL)
            await conn2.commit()
            self._ready_db_path = self._tmp_fallback_path
            return conn2

    async def ensure_initialized(self) -> None:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM hourly_trainer_state WHERE id = 1")
            row = await cur.fetchone()
            now_ts = _now_utc_ts()
            if row is None:
                self.enabled = True
                self.last_run_ts = 0.0
                self.last_run_iso = ""
                self.next_run_ts = now_ts + BOOT_WARM_DELAY_SEC
                self.rotation_cursor = 0
                self.total_runs_all_time = 0
                await conn.execute(
                    """
                    INSERT INTO hourly_trainer_state
                        (id, enabled, last_run_ts, last_run_iso, next_run_ts, rotation_cursor, total_runs_all_time, updated_at)
                    VALUES (1, 1, 0.0, '', ?, 0, 0, ?)
                    """,
                    (self.next_run_ts, datetime.now(timezone.utc).isoformat()),
                )
                await conn.commit()
            else:
                self.enabled = bool(int(row["enabled"]))
                self.last_run_ts = float(row["last_run_ts"] or 0.0)
                self.last_run_iso = str(row["last_run_iso"] or "")
                self.rotation_cursor = int(row["rotation_cursor"] or 0)
                self.total_runs_all_time = int(row["total_runs_all_time"] or 0)
                saved_next = float(row["next_run_ts"] or 0.0)
                if (now_ts - self.last_run_ts) >= MIN_GAP_FOR_WARM_RUN_SEC:
                    self.next_run_ts = now_ts + BOOT_WARM_DELAY_SEC
                elif saved_next > now_ts:
                    self.next_run_ts = saved_next
                else:
                    self.next_run_ts = compute_next_hourly_slot_ts(now_ts)
            try:
                cur_dl = await conn.execute(
                    "SELECT day_key_tr, total_new_lessons_today FROM daily_blind_reports ORDER BY day_key_tr DESC LIMIT 5"
                )
                for r_dl in await cur_dl.fetchall():
                    self._today_lessons_cache[str(r_dl["day_key_tr"])] = int(r_dl["total_new_lessons_today"] or 0)
            except Exception:
                pass
            self._state_loaded = True
        finally:
            await conn.close()

    async def _save_trainer_state(self) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT INTO hourly_trainer_state
                    (id, enabled, last_run_ts, last_run_iso, next_run_ts, rotation_cursor, total_runs_all_time, updated_at)
                VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    enabled = excluded.enabled,
                    last_run_ts = excluded.last_run_ts,
                    last_run_iso = excluded.last_run_iso,
                    next_run_ts = excluded.next_run_ts,
                    rotation_cursor = excluded.rotation_cursor,
                    total_runs_all_time = excluded.total_runs_all_time,
                    updated_at = excluded.updated_at
                """,
                (
                    1 if self.enabled else 0,
                    float(self.last_run_ts),
                    self.last_run_iso,
                    float(self.next_run_ts),
                    int(self.rotation_cursor),
                    int(self.total_runs_all_time),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def set_enabled(self, enabled: Optional[bool] = None) -> dict[str, Any]:
        if not self._state_loaded:
            await self.ensure_initialized()
        self.enabled = (not self.enabled) if enabled is None else bool(enabled)
        if self.enabled:
            now_ts = _now_utc_ts()
            if (now_ts - self.last_run_ts) >= MIN_GAP_FOR_WARM_RUN_SEC:
                self.next_run_ts = now_ts + 15.0
            else:
                self.next_run_ts = compute_next_hourly_slot_ts(now_ts)
        await self._save_trainer_state()
        return await self.get_daily_reports(days=14)

    def _select_rotating_symbols(self, count: int = 10) -> list[str]:
        """Picks open core instruments + rotating slice of the 80-pair universe in 5-pair chunks."""
        core_open = [
            s for s in INSTRUMENTS if evaluate_market_schedule(s).market_open
        ]
        pool_open = [
            s for s in POOL_80_INSTRUMENTS if s not in core_open and evaluate_market_schedule(s).market_open
        ]
        if not core_open and not pool_open:
            # Weekend fallback: crypto pairs are 24/7 open
            core_open = [s for s, sp in INSTRUMENTS.items() if sp.asset_class == "CRYPTO"]

        base = core_open[:6]
        rem_needed = max(0, count - len(base))
        if pool_open and rem_needed > 0:
            start = self.rotation_cursor % len(pool_open)
            rotated = (pool_open[start:] + pool_open[:start])[:rem_needed]
            self.rotation_cursor = (start + rem_needed) % max(1, len(pool_open))
            chosen = base + rotated
        else:
            chosen = (core_open + pool_open)[:count]
        return chosen or ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XAUUSD"]

    async def _filter_unseen_lessons(self, candidate_lessons: list[dict[str, Any]], timeframe: str) -> list[dict[str, Any]]:
        """Filters out any setup whose `lesson_hash` already exists in `hourly_lesson_dedup`."""
        if not candidate_lessons:
            return []

        enriched: list[tuple[str, dict[str, Any]]] = []
        seen_in_batch: set[str] = set()
        for lsn in candidate_lessons:
            sym = str(lsn.get("symbol") or "XAUUSD")
            tf = str(lsn.get("timeframe") or timeframe or "15m")
            ent_ts = int(lsn.get("entry_time") or 0)
            side = str(lsn.get("direction") or "BUY")
            if ent_ts <= 0:
                continue
            l_hash = compute_lesson_dedup_hash(sym, tf, ent_ts, side)
            if l_hash in seen_in_batch:
                continue
            seen_in_batch.add(l_hash)
            enriched.append((l_hash, {**lsn, "id": f"hr-{l_hash[:16]}", "lesson_hash": l_hash}))

        if not enriched:
            return []

        conn = await self._connect()
        try:
            hashes = [h for h, _ in enriched]
            existing: set[str] = set()
            for i in range(0, len(hashes), 200):
                chunk = hashes[i : i + 200]
                q_marks = ",".join("?" for _ in chunk)
                cur = await conn.execute(
                    f"SELECT lesson_hash FROM hourly_lesson_dedup WHERE lesson_hash IN ({q_marks})",
                    tuple(chunk),
                )
                for r in await cur.fetchall():
                    existing.add(str(r[0]))
        finally:
            await conn.close()

        return [item for h, item in enriched if h not in existing]

    async def _commit_lesson_hashes(self, unique_lessons: list[dict[str, Any]], timeframe: str) -> None:
        if not unique_lessons:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                str(lsn["lesson_hash"]),
                str(lsn.get("symbol") or "XAUUSD"),
                str(lsn.get("timeframe") or timeframe or "15m"),
                int(lsn.get("entry_time") or 0),
                now_iso,
            )
            for lsn in unique_lessons
            if lsn.get("lesson_hash")
        ]
        if not rows:
            return
        conn = await self._connect()
        try:
            await conn.executemany(
                """
                INSERT OR IGNORE INTO hourly_lesson_dedup (lesson_hash, symbol, timeframe, entry_ts, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            await conn.execute(
                f"""
                DELETE FROM hourly_lesson_dedup
                WHERE lesson_hash NOT IN (
                    SELECT lesson_hash FROM hourly_lesson_dedup
                    ORDER BY entry_ts DESC
                    LIMIT {MAX_LESSON_DEDUP_HASHES}
                )
                """
            )
            await conn.commit()
        finally:
            await conn.close()

    async def run_hourly_cycle(
        self,
        *,
        symbols_override: Optional[list[str]] = None,
        candles_override: Optional[dict[str, list[dict[str, Any]]]] = None,
        timeframe: str = "15m",
        lookback_days: int = 21,
        allow_network: bool = True,
        trigger_source: str = "AUTO_HOURLY",
    ) -> dict[str, Any]:
        """Executes one complete leak-free, deduplicated Hourly Learn + Blind OOS Exam + Daily Report Update."""
        from app.brain.meta_learner import brain_service
        from app.brain.signal_learner import signal_learner

        if not self._state_loaded:
            await self.ensure_initialized()

        async with self._run_lock:
            self.is_running = True
            try:
                if allow_network and candles_override is None:
                    try:
                        from app.market.priority_hydrator import hydrate_priority_live_candles

                        await hydrate_priority_live_candles(allow_network=True)
                    except Exception as hyd_exc:
                        logger.warning("[HourlyAutoTrainer] Pre-cycle candle hydration warning: %s", hyd_exc)

                await brain_service.ensure_v9_startup_ready()
                run_ts = _now_utc_ts()
                run_iso = datetime.fromtimestamp(run_ts, tz=timezone.utc).isoformat()
                day_tr = _day_key_tr(run_ts)
                hour_tr = _hour_label_tr(run_ts)
                run_id = make_backtest_job_id(f"hr-{uuid.uuid4().hex[:6]}")

                symbols = list(symbols_override) if symbols_override else self._select_rotating_symbols(count=10)
                bt_cfg = BlindBacktestConfig(
                    mode_ui="EASY",
                    scope_preset="CUSTOM",
                    selected_symbol=symbols[0],
                    symbols=symbols,
                    strategy_source="PRO_BRAIN",
                    compare_ab=True,
                    timeframe=timeframe,  # type: ignore[arg-type]
                    lookback_days=lookback_days,
                    ml_blind_mode="EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
                    starting_capital_usd=100.0,
                    risk_pct=1.0,
                    tp1_rr=1.45,
                    tp1_partial_pct=25.0,
                    breakeven_trigger_r=1.45,
                    tp2_rr=3.20,
                    trailing_atr_mult=3.0,
                    max_concurrent_trades=3,
                    enable_pair_circuit_breaker=True,
                    persist_lessons_to_brain=True,
                )
                raw_cfg = _build_legacy_uncalibrated_cfg(bt_cfg)

                # =============================================================
                # STAGE A: 5-Pair Chunked Real-Candle Mining (`t < T_oos_cutoff`)
                # =============================================================
                loaded: list[tuple[InstrumentSpec, list[dict[str, Any]], str, int, int, int]] = []
                candidate_tb_events: list[dict[str, Any]] = []
                pre_stage1_outputs: list[dict[str, Any]] = []

                for c_start in range(0, len(symbols), PAIR_CHUNK_SIZE):
                    chunk_syms = symbols[c_start : c_start + PAIR_CHUNK_SIZE]
                    for sym in chunk_syms:
                        try:
                            spec = get_instrument(sym)
                        except KeyError:
                            spec = POOL_80_INSTRUMENTS.get(sym) or get_instrument("BTC/USDT")

                        if candles_override is not None and sym in candles_override:
                            raw_bars, src = list(candles_override[sym]), "CANDLES_OVERRIDE"
                        else:
                            raw_bars, src = await load_historical_candles_for_backtest(
                                symbol=sym,
                                timeframe=timeframe,
                                lookback_days=lookback_days,
                                allow_network=allow_network,
                            )

                        # Strictly drop any display-only synthetic continuity bars (`synthetic == False`)
                        real_bars = [b for b in raw_bars if not b.get("synthetic")]
                        if len(real_bars) < 55:
                            continue

                        n = len(real_bars)
                        oos_idx = max(40, min(n - 12, int(n * 0.68)))
                        embargo_idx = max(28, oos_idx - DEFAULT_EMBARGO_BARS)
                        t_oos_cut = int(real_bars[oos_idx]["time"])
                        loaded.append((spec, real_bars, src, oos_idx, embargo_idx, t_oos_cut))

                        train_slice = real_bars[:embargo_idx]
                        if len(train_slice) >= 48:
                            evs = await asyncio.to_thread(
                                label_candles_triple_barrier_events,
                                train_slice,
                                sym,
                                spec.asset_class,
                                36,
                                False,
                            )
                            for ev in evs:
                                if int(ev.get("entry_time", 0)) < t_oos_cut and int(ev.get("exit_time", 0)) < t_oos_cut:
                                    ev["timeframe"] = timeframe
                                    candidate_tb_events.append(ev)

                            s1_start = max(25, int(len(train_slice) * 0.25))
                            po_s1 = await asyncio.to_thread(run_blind_backtest_pair, train_slice, spec, raw_cfg, s1_start)
                            pre_stage1_outputs.append({k: v for k, v in po_s1.items() if k != "step_decisions"})

                    gc.collect()
                    await asyncio.sleep(0.02)

                min_t_oos_cutoff = min((row[5] for row in loaded if row[5] > 0), default=0)

                s1_agg = _aggregate_portfolio_ledger(pre_stage1_outputs, raw_cfg) if pre_stage1_outputs else {"trades": []}
                _, pre_calib_rules, s1_lessons, _ = _synthesize_learned_rules_and_lessons(
                    trades_analyzed=s1_agg["trades"],
                    pair_outputs=pre_stage1_outputs,
                    cfg=bt_cfg,
                )
                for l_s1 in s1_lessons:
                    l_s1.setdefault("timeframe", timeframe)

                all_pre_candidates = [
                    lsn
                    for lsn in [*candidate_tb_events[-180:], *s1_lessons]
                    if min_t_oos_cutoff <= 0 or int(lsn.get("exit_time", 0) or 0) < min_t_oos_cutoff
                ]
                unique_new_lessons = await self._filter_unseen_lessons(all_pre_candidates, timeframe)

                # Fit candidate Purged-Embargo Meta-Labeler strictly on `< T_oos_cutoff`
                meta_fit: dict[str, Any] = {"oos_gate_passed": False, "ml_veto_enabled": False}
                if len(candidate_tb_events) >= 24:
                    meta_fit = await asyncio.to_thread(
                        fit_purged_embargo_meta_labeler,
                        candidate_tb_events,
                        DEFAULT_EMBARGO_BARS,
                    )

                # =============================================================
                # STAGE B: Hourly Zero-Lookahead Blind Exam (`t >= T_oos_cutoff`)
                # =============================================================
                brain_snap = _capture_brain_causal_snapshot()
                if min_t_oos_cutoff > 0:
                    brain_snap["max_trained_exit_ts"] = min_t_oos_cutoff - 1

                ai_pair_outputs: list[dict[str, Any]] = []
                raw_pair_outputs: list[dict[str, Any]] = []
                single_pair = len(loaded) == 1

                for c_start in range(0, len(loaded), PAIR_CHUNK_SIZE):
                    chunk_loaded = loaded[c_start : c_start + PAIR_CHUNK_SIZE]
                    for spec, real_bars, src, oos_idx, embargo_idx, _t_cut in chunk_loaded:
                        feat_full = await asyncio.to_thread(compute_causal_features_matrix, real_bars, spec, bt_cfg)
                        oos_ml = await asyncio.to_thread(
                            _train_prior_on_pre_split_bars,
                            feat_full,
                            spec,
                            bt_cfg,
                            embargo_idx,
                            brain_snap,
                            single_pair,
                        )
                        oos_ml.mode = "STRICT_FROZEN_PRIOR"

                        po_ai = await asyncio.to_thread(run_blind_backtest_pair, real_bars, spec, bt_cfg, oos_idx, oos_ml)
                        po_raw = await asyncio.to_thread(run_blind_backtest_pair, real_bars, spec, raw_cfg, oos_idx)

                        po_ai_clean = {k: v for k, v in po_ai.items() if k != "step_decisions"}
                        po_ai_clean["data_source"] = src
                        ai_pair_outputs.append(po_ai_clean)

                        po_raw_clean = {k: v for k, v in po_raw.items() if k != "step_decisions"}
                        po_raw_clean["data_source"] = src
                        raw_pair_outputs.append(po_raw_clean)

                    gc.collect()
                    await asyncio.sleep(0.02)

                ai_agg = _aggregate_portfolio_ledger(ai_pair_outputs, bt_cfg) if ai_pair_outputs else {
                    "summary": {},
                    "by_pair": [],
                    "trades": [],
                }
                raw_agg = _aggregate_portfolio_ledger(raw_pair_outputs, raw_cfg) if raw_pair_outputs else {
                    "summary": {},
                }
                ai_s = ai_agg.get("summary") or {}
                raw_s = raw_agg.get("summary") or {}

                # Strict Zero-Lookahead Assertion: 0 OOS trades before `min_t_oos_cutoff`
                for tr_row in ai_agg.get("trades") or []:
                    if min_t_oos_cutoff > 0:
                        assert int(tr_row["entry_time"]) >= min_t_oos_cutoff

                oos_pf = float(ai_s.get("profit_factor", 0.0))
                raw_pf = float(raw_s.get("profit_factor", 0.0))
                oos_ev_r = float(ai_s.get("expectancy_r", 0.0))
                do_no_harm_passed = bool(oos_pf >= raw_pf or oos_ev_r > 0.0)

                # Ingest ONLY unique unseen lessons (`generation += 1` ONLY when `len(unique_new_lessons) >= 1`!)
                rules_applied_cnt = 0
                if len(unique_new_lessons) >= 1:
                    await self._commit_lesson_hashes(unique_new_lessons, timeframe)
                    rules_to_ingest = pre_calib_rules if do_no_harm_passed else []
                    rules_applied_cnt = len(rules_to_ingest)
                    await brain_service.ingest_blind_backtest_lessons(
                        lessons=unique_new_lessons,
                        calibration_rules=rules_to_ingest,
                        summary_tr=(
                            f"⏱️ Saatlik Otonom Kör Eğitim ({ENGINE_VERSION} · {hour_tr}): "
                            f"+{len(unique_new_lessons)} yeni tekil ders · OOS PF {oos_pf:.2f}"
                        ),
                    )
                    # Anti-Wipe Guard: NEVER overwrite OnlineMetaLearner unless candidate dataset has >= 300 samples!
                    existing_samples = max(
                        int(getattr(brain_service, "ml_training_samples_count", 0)),
                        int(getattr(brain_service.meta_filter, "trained_samples", 0) or 0),
                    )
                    if (
                        do_no_harm_passed
                        and meta_fit.get("oos_gate_passed")
                        and (len(candidate_tb_events) >= 300 or existing_samples < 300)
                    ):
                        brain_service.meta_filter.load_fitted_artifact(meta_fit)
                        brain_service.meta_filter.trained_samples = max(
                            int(brain_service.meta_filter.trained_samples or 0),
                            existing_samples,
                        )
                    elif not do_no_harm_passed:
                        brain_service.meta_filter.ml_veto_enabled = False
                        brain_service.meta_filter.meta_filter_mode = "SURGICAL_TAIL_ONLY"

                    if min_t_oos_cutoff > 0:
                        brain_service.max_trained_exit_ts = min_t_oos_cutoff - 1
                    await brain_service.storage.flush_pending_brain_state()

                db_ml_cnt = await brain_service.storage.count_ml_training_samples()
                brain_service.ml_training_samples_count = max(
                    int(getattr(brain_service, "ml_training_samples_count", 0)),
                    int(db_ml_cnt),
                )
                sig = brain_service.get_brain_generation_signature()
                gen_num = int(sig["brain_generation"])
                total_samples = max(int(db_ml_cnt), int(sig["ml_samples"]), int(sig["total_lessons"]))
                active_rules = len(getattr(signal_learner, "_calibration_rules", {}))

                by_pair = ai_agg.get("by_pair") or []
                top_pairs = [
                    {"symbol": str(r.get("key") or r.get("symbol")), "net_pnl_usd": round(float(r.get("net_pnl_usd", 0.0)), 2)}
                    for r in sorted(by_pair, key=lambda x: float(x.get("net_pnl_usd", 0.0)), reverse=True)
                    if float(r.get("net_pnl_usd", 0.0)) > 0
                ][:4]
                muted_pairs = [
                    str(r.get("key") or r.get("symbol"))
                    for r in by_pair
                    if int(r.get("trades", 0)) >= 2 and float(r.get("net_pnl_usd", 0.0)) < 0
                ]
                passing_cnt = sum(
                    1 for r in by_pair if int(r.get("trades", 0)) > 0 and float(r.get("net_pnl_usd", 0.0)) > 0
                )
                passing_str = f"{passing_cnt}/{max(1, len(by_pair))}"

                net_pnl = round(float(ai_s.get("net_profit_usd", 0.0)), 2)
                end_eq = round(float(ai_s.get("ending_equity_usd", 100.0 + net_pnl)), 2)
                trades_cnt = int(ai_s.get("total_trades", 0))
                wins_cnt = int(ai_s.get("wins", 0))
                losses_cnt = int(ai_s.get("losses", 0))
                wr_pct = round(float(ai_s.get("win_rate_pct", 0.0)), 1)
                rr_val = round(float(ai_s.get("realized_rr", 0.0)), 2)
                dd_pct = round(float(ai_s.get("max_drawdown_pct", 0.0)), 1)

                if len(unique_new_lessons) == 0:
                    ai_note_tr = "Yeni kapanan benzersiz ders yok (0 tekrar ezberleme); kör OOS denetimi güncellendi."
                elif do_no_harm_passed:
                    ai_note_tr = f"+{len(unique_new_lessons)} yeni ders doğrulandı (PF {oos_pf:.2f}) ve canlı AI motoruna aktarıldı."
                else:
                    ai_note_tr = f"+{len(unique_new_lessons)} ders kaydedildi; Do-No-Harm kalkanı zayıf ağırlık terfisini engelledi."

                run_record = {
                    "run_id": run_id,
                    "run_ts_utc": run_ts,
                    "run_iso_utc": run_iso,
                    "hour_label_tr": hour_tr,
                    "day_key_tr": day_tr,
                    "engine_version": ENGINE_VERSION,
                    "generation": gen_num,
                    "new_lessons_learned": len(unique_new_lessons),
                    "rules_updated": rules_applied_cnt,
                    "trades_count": trades_cnt,
                    "wins_count": wins_cnt,
                    "losses_count": losses_cnt,
                    "win_rate_pct": wr_pct,
                    "rr_ratio": rr_val,
                    "profit_factor": round(oos_pf, 2),
                    "net_pnl_usd": net_pnl,
                    "ending_equity_usd": end_eq,
                    "ev_r": round(oos_ev_r, 3),
                    "max_dd_pct": dd_pct,
                    "passing_pairs_str": passing_str,
                    "promoted_weights": 1 if do_no_harm_passed else 0,
                    "top_pairs": top_pairs,
                    "muted_pairs": muted_pairs,
                    "ai_note_tr": ai_note_tr,
                }

                self.last_run_ts = run_ts
                self.last_run_iso = run_iso
                self.next_run_ts = compute_next_hourly_slot_ts(run_ts)
                self.total_runs_all_time += 1

                daily_row = await self._persist_run_and_upsert_daily(
                    run_record=run_record,
                    total_samples=total_samples,
                    active_rules=active_rules,
                )
                await self._save_trainer_state()

                await self._broadcast_ws(
                    {
                        "run_id": run_id,
                        "trigger": trigger_source,
                        "version": ENGINE_VERSION,
                        "engine_version": ENGINE_VERSION,
                        "generation": gen_num,
                        "day_key_tr": day_tr,
                        "hour_label_tr": hour_tr,
                        "new_lessons_learned": len(unique_new_lessons),
                        "profit_factor": round(oos_pf, 2),
                        "net_pnl_usd": net_pnl,
                        "today_report": daily_row,
                    }
                )
                return {
                    "ok": True,
                    "version": ENGINE_VERSION,
                    "engine_version": ENGINE_VERSION,
                    "generation": gen_num,
                    "zero_lookahead_verified": True,
                    "t_oos_cutoff": min_t_oos_cutoff,
                    "run": run_record,
                    "today_report": daily_row,
                }
            finally:
                self.is_running = False

    async def _persist_run_and_upsert_daily(
        self,
        *,
        run_record: dict[str, Any],
        total_samples: int,
        active_rules: int,
    ) -> dict[str, Any]:
        day_tr = str(run_record["day_key_tr"])
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT OR REPLACE INTO hourly_blind_runs (
                    run_id, run_ts_utc, run_iso_utc, hour_label_tr, day_key_tr,
                    engine_version, generation, new_lessons_learned, rules_updated,
                    trades_count, wins_count, losses_count, win_rate_pct, rr_ratio,
                    profit_factor, net_pnl_usd, ending_equity_usd, ev_r, max_dd_pct,
                    passing_pairs_str, promoted_weights, top_pairs_json, muted_pairs_json, ai_note_tr
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_record["run_id"],
                    run_record["run_ts_utc"],
                    run_record["run_iso_utc"],
                    run_record["hour_label_tr"],
                    day_tr,
                    ENGINE_VERSION,
                    run_record["generation"],
                    run_record["new_lessons_learned"],
                    run_record["rules_updated"],
                    run_record["trades_count"],
                    run_record["wins_count"],
                    run_record["losses_count"],
                    run_record["win_rate_pct"],
                    run_record["rr_ratio"],
                    run_record["profit_factor"],
                    run_record["net_pnl_usd"],
                    run_record["ending_equity_usd"],
                    run_record["ev_r"],
                    run_record["max_dd_pct"],
                    run_record["passing_pairs_str"],
                    run_record["promoted_weights"],
                    json.dumps(run_record["top_pairs"], ensure_ascii=False),
                    json.dumps(run_record["muted_pairs"], ensure_ascii=False),
                    run_record["ai_note_tr"],
                ),
            )

            # Enforce strict 168-row (7-day) cap on `hourly_blind_runs`
            await conn.execute(
                f"""
                DELETE FROM hourly_blind_runs
                WHERE run_id NOT IN (
                    SELECT run_id FROM hourly_blind_runs
                    ORDER BY run_ts_utc DESC
                    LIMIT {MAX_HOURLY_RUNS_ROWS}
                )
                """
            )

            # Load all hourly runs for `day_tr` in chronological order
            cur = await conn.execute(
                "SELECT * FROM hourly_blind_runs WHERE day_key_tr = ? ORDER BY run_ts_utc ASC",
                (day_tr,),
            )
            day_rows_raw = await cur.fetchall()
            day_runs = [self._deserialize_hourly_row(r) for r in day_rows_raw]

            first_pf = float(day_runs[0]["profit_factor"]) if day_runs else 0.0
            first_pnl = float(day_runs[0]["net_pnl_usd"]) if day_runs else 0.0
            latest_pf = float(day_runs[-1]["profit_factor"]) if day_runs else 0.0
            latest_pnl = float(day_runs[-1]["net_pnl_usd"]) if day_runs else 0.0
            latest_eq = float(day_runs[-1]["ending_equity_usd"]) if day_runs else 100.0
            best_pnl = max((float(x["net_pnl_usd"]) for x in day_runs), default=0.0)
            avg_pf = round(sum(float(x["profit_factor"]) for x in day_runs) / max(1, len(day_runs)), 2)
            avg_ev = round(sum(float(x["ev_r"]) for x in day_runs) / max(1, len(day_runs)), 3)
            new_today = sum(int(x["new_lessons_learned"]) for x in day_runs)
            self._today_lessons_cache[day_tr] = int(new_today)

            promo_syms: list[str] = []
            muted_syms: list[str] = []
            for dr in day_runs:
                for tp in dr.get("top_pairs") or []:
                    s_name = str(tp.get("symbol") or "")
                    if s_name and s_name not in promo_syms:
                        promo_syms.append(s_name)
                for mp in dr.get("muted_pairs") or []:
                    if mp and mp not in muted_syms:
                        muted_syms.append(str(mp))

            report_txt = format_daily_autonomous_report_text(
                day_key_tr=day_tr,
                enabled=self.enabled,
                generation=int(run_record["generation"]),
                total_samples=total_samples,
                active_rules=active_rules,
                hourly_runs_asc=day_runs,
            )
            now_iso = datetime.now(timezone.utc).isoformat()

            await conn.execute(
                """
                INSERT OR REPLACE INTO daily_blind_reports (
                    day_key_tr, updated_at, engine_version, generation, runs_completed,
                    first_run_pf, first_run_pnl_usd, latest_run_pf, latest_run_pnl_usd,
                    latest_equity_usd, best_run_pnl_usd, avg_pf, avg_ev_r,
                    total_new_lessons_today, promoted_pairs_json, muted_chop_pairs_json,
                    daily_copyable_report_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    day_tr,
                    now_iso,
                    ENGINE_VERSION,
                    int(run_record["generation"]),
                    len(day_runs),
                    first_pf,
                    first_pnl,
                    latest_pf,
                    latest_pnl,
                    latest_eq,
                    best_pnl,
                    avg_pf,
                    avg_ev,
                    new_today,
                    json.dumps(promo_syms[:8], ensure_ascii=False),
                    json.dumps(muted_syms[:12], ensure_ascii=False),
                    report_txt,
                ),
            )

            # Enforce strict 90-day cap on `daily_blind_reports`
            await conn.execute(
                f"""
                DELETE FROM daily_blind_reports
                WHERE day_key_tr NOT IN (
                    SELECT day_key_tr FROM daily_blind_reports
                    ORDER BY day_key_tr DESC
                    LIMIT {MAX_DAILY_REPORTS_ROWS}
                )
                """
            )
            await conn.commit()
            try:
                await conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except Exception:
                pass

            return {
                "day_key_tr": day_tr,
                "updated_at": now_iso,
                "version": ENGINE_VERSION,
                "engine_version": ENGINE_VERSION,
                "generation": int(run_record["generation"]),
                "runs_completed": len(day_runs),
                "first_run_pf": first_pf,
                "first_run_pnl_usd": first_pnl,
                "latest_run_pf": latest_pf,
                "latest_run_pnl_usd": latest_pnl,
                "latest_equity_usd": latest_eq,
                "best_run_pnl_usd": best_pnl,
                "avg_pf": avg_pf,
                "avg_ev_r": avg_ev,
                "total_new_lessons_today": new_today,
                "promoted_pairs": promo_syms[:8],
                "muted_chop_pairs": muted_syms[:12],
                "daily_copyable_report_text": report_txt,
                "hourly_runs": list(reversed(day_runs)),
            }
        finally:
            await conn.close()

    @staticmethod
    def _deserialize_hourly_row(r: Any) -> dict[str, Any]:
        try:
            top_p = json.loads(str(r["top_pairs_json"] or "[]"))
        except Exception:
            top_p = []
        try:
            muted_p = json.loads(str(r["muted_pairs_json"] or "[]"))
        except Exception:
            muted_p = []
        return {
            "run_id": str(r["run_id"]),
            "run_ts_utc": float(r["run_ts_utc"]),
            "run_iso_utc": str(r["run_iso_utc"]),
            "hour_label_tr": str(r["hour_label_tr"]),
            "day_key_tr": str(r["day_key_tr"]),
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "generation": int(r["generation"]),
            "new_lessons_learned": int(r["new_lessons_learned"]),
            "rules_updated": int(r["rules_updated"]),
            "trades_count": int(r["trades_count"]),
            "wins_count": int(r["wins_count"]),
            "losses_count": int(r["losses_count"]),
            "win_rate_pct": float(r["win_rate_pct"]),
            "rr_ratio": float(r["rr_ratio"]),
            "profit_factor": float(r["profit_factor"]),
            "net_pnl_usd": float(r["net_pnl_usd"]),
            "ending_equity_usd": float(r["ending_equity_usd"]),
            "ev_r": float(r["ev_r"]),
            "max_dd_pct": float(r["max_dd_pct"]),
            "passing_pairs_str": str(r["passing_pairs_str"]),
            "promoted_weights": bool(r["promoted_weights"]),
            "top_pairs": top_p,
            "muted_pairs": muted_p,
            "ai_note_tr": str(r["ai_note_tr"]),
        }

    @staticmethod
    def _deserialize_daily_row(r: Any, hourly_runs_for_day: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            promo = json.loads(str(r["promoted_pairs_json"] or "[]"))
        except Exception:
            promo = []
        try:
            muted = json.loads(str(r["muted_chop_pairs_json"] or "[]"))
        except Exception:
            muted = []
        return {
            "day_key_tr": str(r["day_key_tr"]),
            "updated_at": str(r["updated_at"]),
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "generation": int(r["generation"]),
            "runs_completed": int(r["runs_completed"]),
            "first_run_pf": float(r["first_run_pf"]),
            "first_run_pnl_usd": float(r["first_run_pnl_usd"]),
            "latest_run_pf": float(r["latest_run_pf"]),
            "latest_run_pnl_usd": float(r["latest_run_pnl_usd"]),
            "latest_equity_usd": float(r["latest_equity_usd"]),
            "best_run_pnl_usd": float(r["best_run_pnl_usd"]),
            "avg_pf": float(r["avg_pf"]),
            "avg_ev_r": float(r["avg_ev_r"]),
            "total_new_lessons_today": int(r["total_new_lessons_today"]),
            "promoted_pairs": promo,
            "muted_chop_pairs": muted,
            "daily_copyable_report_text": str(r["daily_copyable_report_text"]),
            "hourly_runs": hourly_runs_for_day,
        }

    async def get_daily_reports(self, days: int = 14) -> dict[str, Any]:
        from app.brain.meta_learner import brain_service
        from app.brain.signal_learner import signal_learner

        if not self._state_loaded:
            await self.ensure_initialized()

        await brain_service.ensure_v9_startup_ready()
        sig = brain_service.get_brain_generation_signature()
        gen_num = int(sig["brain_generation"])
        total_samples = max(int(sig["ml_samples"]), int(sig["total_lessons"]))
        active_rules = len(getattr(signal_learner, "_calibration_rules", {}))

        now_ts = _now_utc_ts()
        today_key = _day_key_tr(now_ts)

        conn = await self._connect()
        try:
            cur_d = await conn.execute(
                "SELECT * FROM daily_blind_reports ORDER BY day_key_tr DESC LIMIT ?",
                (max(1, min(90, int(days))),),
            )
            d_rows = await cur_d.fetchall()

            cur_h = await conn.execute(
                "SELECT * FROM hourly_blind_runs ORDER BY run_ts_utc DESC LIMIT ?",
                (MAX_HOURLY_RUNS_ROWS,),
            )
            h_rows = await cur_h.fetchall()
        finally:
            await conn.close()

        runs_by_day: dict[str, list[dict[str, Any]]] = {}
        for hr in h_rows:
            item = self._deserialize_hourly_row(hr)
            runs_by_day.setdefault(item["day_key_tr"], []).append(item)

        history_days: list[dict[str, Any]] = []
        today_report: Optional[dict[str, Any]] = None

        for dr in d_rows:
            dk = str(dr["day_key_tr"])
            day_item = self._deserialize_daily_row(dr, runs_by_day.get(dk, []))
            # Refresh version string dynamically from SSOT `ENGINE_VERSION`
            if dk == today_key:
                day_item["generation"] = max(gen_num, int(day_item["generation"]))
                day_item["daily_copyable_report_text"] = format_daily_autonomous_report_text(
                    day_key_tr=dk,
                    enabled=self.enabled,
                    generation=day_item["generation"],
                    total_samples=total_samples,
                    active_rules=active_rules,
                    hourly_runs_asc=list(reversed(day_item["hourly_runs"])),
                )
                today_report = day_item
            history_days.append(day_item)

        if today_report is None:
            idle_txt = format_daily_autonomous_report_text(
                day_key_tr=today_key,
                enabled=self.enabled,
                generation=gen_num,
                total_samples=total_samples,
                active_rules=active_rules,
                hourly_runs_asc=[],
            )
            today_report = {
                "day_key_tr": today_key,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "version": ENGINE_VERSION,
                "engine_version": ENGINE_VERSION,
                "generation": gen_num,
                "runs_completed": 0,
                "first_run_pf": 0.0,
                "first_run_pnl_usd": 0.0,
                "latest_run_pf": 0.0,
                "latest_run_pnl_usd": 0.0,
                "latest_equity_usd": 100.0,
                "best_run_pnl_usd": 0.0,
                "avg_pf": 0.0,
                "avg_ev_r": 0.0,
                "total_new_lessons_today": 0,
                "promoted_pairs": [],
                "muted_chop_pairs": [],
                "daily_copyable_report_text": idle_txt,
                "hourly_runs": [],
            }
            history_days.insert(0, today_report)

        sec_until = max(0, int(round(self.next_run_ts - now_ts))) if self.enabled else None
        last_time_tr = _hour_label_tr(self.last_run_ts) if self.last_run_ts > 0 else "Henüz Koşmadı"
        next_run_iso = (
            datetime.fromtimestamp(self.next_run_ts, tz=timezone.utc).isoformat()
            if self.enabled and self.next_run_ts > 0
            else None
        )

        return {
            "ok": True,
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "codename": ENGINE_CODENAME,
            "generation": gen_num,
            "display_badge_tr": format_engine_cycle_label_tr(gen_num),
            "scheduler_state": {
                "enabled": self.enabled,
                "is_running": self.is_running,
                "last_run_at": self.last_run_iso or None,
                "last_run_time_tr": last_time_tr,
                "next_run_at": next_run_iso,
                "seconds_until_next_run": sec_until,
                "total_runs_all_time": self.total_runs_all_time,
            },
            "today_report": today_report,
            "history_days": history_days,
        }

    async def _broadcast_ws(self, payload: dict[str, Any]) -> None:
        try:
            from app.services.engine_loop import ws_hub

            await ws_hub.broadcast("hourly_blind_completed", payload)
        except Exception:
            pass


hourly_auto_trainer = HourlyAutonomousBlindTrainer()


async def background_hourly_blind_trainer_loop() -> None:
    """
    Supervised 24/7 background loop started in FastAPI lifespan:
    1. Waits `90s` after boot and runs an initial warm hourly test if last run was `> 55m` ago.
    2. Automatically triggers every `60` minutes right after each hourly candle closes (`:02`).
    """
    await hourly_auto_trainer.ensure_initialized()
    await asyncio.sleep(BOOT_WARM_DELAY_SEC)

    while True:
        try:
            now_ts = _now_utc_ts()
            if hourly_auto_trainer.enabled and not hourly_auto_trainer.is_running:
                due_warm = (now_ts - hourly_auto_trainer.last_run_ts) >= MIN_GAP_FOR_WARM_RUN_SEC
                due_slot = hourly_auto_trainer.next_run_ts > 0 and now_ts >= hourly_auto_trainer.next_run_ts
                if due_warm or due_slot:
                    await hourly_auto_trainer.run_hourly_cycle(
                        allow_network=True,
                        trigger_source="AUTO_HOURLY_DAEMON",
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("[HourlyAutoTrainer] Loop warning (will retry next tick): %s", exc)
            hourly_auto_trainer.next_run_ts = _now_utc_ts() + 300.0

        await asyncio.sleep(20.0)
