"""
NOVA V13 — Event-Driven Discomfort / Pain Reflex (`ReactiveBrainTrainer`) & Daily AI Brain Self-Training Report.

Replaces passive 16-cell/day & SHA-1 digest freezes with a continuous, cooperative 24/7 self-training loop across all
`80 pairs × 7 timeframes = 560 cells`:

  1. Immediate Discomfort Triggers ("Hızlı Rahatsızlık Refleksi"):
     - `SL_HIT_PAIN`: Fires immediately when a signal resolves as `SL_HIT` and the cell has `>= 2` consecutive losses,
       rolling last-10 accuracy `< 60.0%`, or active-slot accuracy (`n >= 6`) `< 60.0%`.
     - `SUB_60_ACCURACY_GAP`: Any cell in the 560-cell matrix whose confident accuracy (`n >= 8`) is `< 60.0%` or
       lacks a dedicated per-cell validated slot.
     - `STEPPING_STONE_HUNGER`: Any cell on `STEPPING_STONE` (`55%–59.9%`) once `>= 20` new closed bars arrive.
     - `SHIELD_RETEST_6H`: Automatic 6-hour re-evaluation of cells protected by `DEFENSIVE_SELECTIVE_SHIELD`.

  2. Cooperative Low-Overhead Execution:
     - Single low-priority background thread (`ThreadPoolExecutor(max_workers=1)`) yielding immediately via
       `wait_for_foreground_idle()` whenever foreground `/api/nova/*` HTTP requests arrive.
     - Short WAL SQLite transactions (`busy_timeout=15000`), bounded retention (`<= 4,000` events, `<= 90` daily
       snapshots) keeping `/data` lean well under the 500 MB volume cap.

  3. Publicly Readable, 100% IP-Redacted Daily AI Brain Report (`build_daily_brain_report_async`):
     - Zero proprietary indicator names, parameter numbers, weights, or internal engine class names.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Optional, Sequence

from app.nova.config_state import (
    _INITIALIZED_WAL_PATHS,
    ensure_wal_once_sync,
    open_ro_conn_sync,
)

logger = logging.getLogger("quantum_edge.nova.reactive_brain")

TSI_TZ = timezone(timedelta(hours=3))
NOVA_TFS: tuple[str, ...] = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
TRAINER_ALGO_EPOCH = "V13_5_1"
BOOT_SEED_DELAY_SEC = 40.0
SNAPSHOT_UPSERT_INTERVAL_SEC = 300.0
NO_CANDIDATE_RETRY_COOLDOWN_SEC = 2 * 3600  # 2 hours if same bar head; bypassed immediately on new SL_HIT or >=12 bars
SHIELD_RETEST_COOLDOWN_SEC = 6 * 3600  # 6 hours automatic re-test for DEFENSIVE_SELECTIVE_SHIELD
MAX_BRAIN_EVENTS_ROWS = 4000
MAX_DAILY_SNAPSHOT_DAYS = 90

PRIORITY_CORE_SYMBOLS: frozenset[str] = frozenset(
    {
        "XAUUSD",
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "XRP/USDT",
        "BNB/USDT",
        "DOGE/USDT",
        "EURUSD",
        "GBPUSD",
        "GBPJPY",
        "USDJPY",
        "NAS100",
        "US30",
        "XAGUSD",
        "USDCAD",
        "AUDUSD",
    }
)
SUPER_PRIORITY_SYMBOLS: frozenset[str] = PRIORITY_CORE_SYMBOLS | frozenset({"SPX500", "DE40", "GER40", "UK100"})

TRIGGER_LABELS_TR: dict[str, str] = {
    "SL_HIT_PAIN": "Zarar Kes (SL) Rahatsızlık Refleksi",
    "SUB_60_ACCURACY_GAP": "%60 Altı İsabet / Özel Hücre Algoritması İhtiyacı",
    "STEPPING_STONE_HUNGER": "Ara Sıçrama (%55–59) Hücresini %60+ Hedefine Yükseltme",
    "SHIELD_RETEST_6H": "Seçici Kalkan Hücresinin Yeni Mumlarla 6 Saatlik Yeniden Testi",
    "ADMIN_MANUAL": "Yönetici Tetikli Anlık Öz-Eğitim Taraması",
}

REACTIVE_SCHEMA = """
CREATE TABLE IF NOT EXISTS nova_brain_meta (
    key TEXT PRIMARY KEY,
    val_text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS nova_brain_queue_state (
    cell TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    trigger_code TEXT NOT NULL,
    trigger_tr TEXT NOT NULL,
    discomfort_score REAL NOT NULL,
    priority_tier INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'QUEUED',
    retry_after_ts INTEGER NOT NULL DEFAULT 0,
    last_trained_ts INTEGER NOT NULL DEFAULT 0,
    last_trained_bar_ts INTEGER NOT NULL DEFAULT 0,
    last_pain_sl_bar_ts INTEGER NOT NULL DEFAULT 0,
    current_tier TEXT NOT NULL DEFAULT '',
    updated_ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_nova_brain_q_status ON nova_brain_queue_state(status, retry_after_ts, priority_tier, discomfort_score DESC);

CREATE TABLE IF NOT EXISTS nova_daily_brain_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    day_tsi TEXT NOT NULL,
    time_tsi TEXT NOT NULL,
    cell TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    trigger_code TEXT NOT NULL,
    trigger_tr TEXT NOT NULL,
    discomfort_score REAL NOT NULL,
    failure_code TEXT NOT NULL,
    wrong_signal_lesson_tr TEXT NOT NULL,
    action_taken_tr TEXT NOT NULL,
    outcome_tier TEXT NOT NULL,
    before_wr_pct REAL NOT NULL,
    after_wr_pct REAL NOT NULL,
    delta_wr_pct REAL NOT NULL,
    before_pf REAL NOT NULL,
    after_pf REAL NOT NULL,
    holdout_sample_n INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_nova_daily_events_day ON nova_daily_brain_events(day_tsi, ts DESC);

CREATE TABLE IF NOT EXISTS nova_daily_brain_snapshots (
    day_tsi TEXT PRIMARY KEY,
    updated_ts INTEGER NOT NULL,
    total_ge_60_cells INTEGER NOT NULL,
    total_ge_70_cells INTEGER NOT NULL,
    cells_trained INTEGER NOT NULL,
    promotions INTEGER NOT NULL,
    avg_wr_pct REAL NOT NULL,
    sim_net_pnl_usd REAL NOT NULL,
    matrix_json TEXT NOT NULL
);
"""


def format_tsi_date(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(float(ts if ts is not None else time.time()), tz=TSI_TZ)
    return dt.strftime("%Y-%m-%d")


def format_tsi_time(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(float(ts if ts is not None else time.time()), tz=TSI_TZ)
    return dt.strftime("%H:%M:%S")


def format_tsi_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(float(ts if ts is not None else time.time()), tz=TSI_TZ)
    return dt.isoformat(timespec="seconds")


def compute_discomfort_score(wr_pct: float, pf: float, consecutive_losses: int = 0) -> float:
    raw = max(0.0, 60.0 - float(wr_pct)) * 1.5 + int(consecutive_losses) * 12.0 + max(0.0, 1.0 - float(pf)) * 20.0
    return round(min(100.0, max(5.0, raw)), 1)


def evaluate_sl_hit_discomfort(signals: Sequence[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """
    Evaluates Trigger A (`SL_HIT_PAIN`) on a cell's ordered active-slot signals.
    Returns `{trigger_code, discomfort_score, consecutive_losses, last10_wr, overall_wr, overall_pf, count}`
    when the most recent resolved signal is `SL_HIT` and ANY pain criterion holds:
      (i) >= 2 consecutive `SL_HIT` outcomes,
      (ii) rolling last-10 resolved accuracy < 60.0% (with >= 4 resolved),
      (iii) overall active-slot accuracy (n >= 6) < 60.0%.
    """
    resolved = sorted(
        [s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT")],
        key=lambda s: int(s.get("bar_ts") or 0),
    )
    if not resolved:
        return None
    last = resolved[-1]
    if str(last.get("outcome")) != "SL_HIT" and float(last.get("realized_r", 0.0) or 0.0) > 0:
        return None

    consec_sl = 0
    for s in reversed(resolved):
        if str(s.get("outcome")) == "SL_HIT" or float(s.get("realized_r", 0.0) or 0.0) <= 0:
            consec_sl += 1
        else:
            break
    if consec_sl == 0:
        return None

    n_all = len(resolved)
    wins_all = sum(1 for s in resolved if float(s.get("realized_r", 0.0) or 0.0) > 0)
    wr_all = 100.0 * wins_all / n_all
    gw = sum(float(s.get("realized_r", 0.0) or 0.0) for s in resolved if float(s.get("realized_r", 0.0) or 0.0) > 0)
    gl = sum(abs(float(s.get("realized_r", 0.0) or 0.0)) for s in resolved if float(s.get("realized_r", 0.0) or 0.0) <= 0)
    pf_all = round(gw / gl, 2) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)

    tail10 = resolved[-10:]
    wr_10 = 100.0 * sum(1 for s in tail10 if float(s.get("realized_r", 0.0) or 0.0) > 0) / len(tail10)

    pain = (consec_sl >= 2) or (len(tail10) >= 4 and wr_10 < 60.0) or (n_all >= 6 and wr_all < 60.0)
    if not pain:
        return None

    eff_wr = min(wr_all, wr_10) if len(tail10) >= 4 else wr_all
    latest_sl_signal_bar_ts = max(
        (
            int(s.get("bar_ts") or 0)
            for s in resolved
            if str(s.get("outcome")) == "SL_HIT" or float(s.get("realized_r", 0.0) or 0.0) <= 0
        ),
        default=int(last.get("bar_ts") or 0),
    )
    return {
        "trigger_code": "SL_HIT_PAIN",
        "discomfort_score": compute_discomfort_score(eff_wr, pf_all, consec_sl),
        "consecutive_losses": consec_sl,
        "last10_wr": round(wr_10, 1),
        "overall_wr": round(wr_all, 1),
        "overall_pf": pf_all,
        "count": n_all,
        "last_sl_bar_ts": int(latest_sl_signal_bar_ts),
    }


class ReactiveBrainStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._ready_path: Optional[str] = None

    def _resolve_path(self) -> Path:
        if self._db_path is not None:
            return Path(self._db_path)
        from app.nova.config_state import nova_db_path

        return nova_db_path()

    def _ro_conn(self) -> Optional[sqlite3.Connection]:
        return open_ro_conn_sync(self._resolve_path())

    def _conn(self) -> sqlite3.Connection:
        p = self._resolve_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(str(p), timeout=15.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA busy_timeout=15000;")
        c.execute("PRAGMA synchronous=NORMAL;")
        c.execute("PRAGMA temp_store=MEMORY;")
        ensure_wal_once_sync(c, p)
        p_str = str(p)
        if self._ready_path != p_str:
            has_ev = c.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nova_daily_brain_events'"
            ).fetchone()
            if not has_ev:
                c.executescript(REACTIVE_SCHEMA)
            q_cols = {
                str(r["name"] if isinstance(r, sqlite3.Row) else r[1])
                for r in c.execute("PRAGMA table_info(nova_brain_queue_state)").fetchall()
            }
            if q_cols and "last_pain_sl_bar_ts" not in q_cols:
                c.execute(
                    "ALTER TABLE nova_brain_queue_state ADD COLUMN last_pain_sl_bar_ts INTEGER NOT NULL DEFAULT 0"
                )
            self._ready_path = p_str
        return c

    def brain_generation(self, fallback: int = 1) -> int:
        ro = self._ro_conn()
        if ro is None:
            return fallback
        try:
            r = ro.execute("SELECT val_text FROM nova_brain_meta WHERE key = 'brain_generation'").fetchone()
            if r is not None and r["val_text"] is not None:
                return max(fallback, int(r["val_text"]))
        except Exception:
            return fallback
        finally:
            ro.close()
        return fallback

    def bump_brain_generation(self, floor: int = 1) -> int:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT val_text FROM nova_brain_meta WHERE key = 'brain_generation'").fetchone()
            cur = max(floor, int(r["val_text"])) if r is not None else floor
            nxt = cur + 1
            c.execute("INSERT OR REPLACE INTO nova_brain_meta (key, val_text) VALUES ('brain_generation', ?)", (str(nxt),))
            return nxt

    def enqueue_cell(
        self,
        symbol: str,
        timeframe: str,
        *,
        trigger_code: str,
        discomfort_score: float,
        now_ts: Optional[float] = None,
        force_bypass_cooldown: bool = False,
        latest_bar_ts: int = 0,
        last_sl_bar_ts: int = 0,
        tf_sec: int = 900,
        priority_tier_override: Optional[int] = None,
    ) -> bool:
        """
        Enqueues `(symbol, timeframe)` into the Discomfort Reflex Queue unless immune or inside retry cooldown.
        V13.2 Deduplication: `SL_HIT_PAIN` sets effective `force_bypass_cooldown = True` ONLY when
        `last_sl_bar_ts > row["last_pain_sl_bar_ts"]` (a genuinely NEW `SL_HIT` after the last training),
        preventing infinite re-queueing on the same historical `SL_HIT` bar and letting all 376+ queued cells drain!
        V13.4 Super-Priority: `priority_tier_override = -1` places visible unshielded `< 60%` cells at the head of
        the queue ahead of all `priority_tier >= 0` already-shielded 6h retest cells.
        """
        from app.nova.core_override import is_override_locked

        sym_u = str(symbol or "").strip().upper()
        cell = f"{sym_u}|{timeframe}"
        if not sym_u or is_override_locked(cell):
            return False

        ts_now = int(now_ts if now_ts is not None else time.time())
        prio = int(priority_tier_override) if priority_tier_override is not None else (0 if sym_u in SUPER_PRIORITY_SYMBOLS else 1)
        trig_tr = TRIGGER_LABELS_TR.get(trigger_code, TRIGGER_LABELS_TR["SUB_60_ACCURACY_GAP"])
        score = round(min(100.0, max(5.0, float(discomfort_score))), 1)
        sl_ts_in = max(0, int(last_sl_bar_ts or 0))

        with self._lock, self._conn() as c:
            row = c.execute(
                """
                SELECT status, retry_after_ts, last_trained_bar_ts, last_pain_sl_bar_ts, discomfort_score, current_tier, priority_tier
                FROM nova_brain_queue_state
                WHERE cell = ?
                """,
                (cell,),
            ).fetchone()
            eff_force_bypass = bool(force_bypass_cooldown)
            if row is not None:
                st_cur = str(row["status"] or "")
                retry_at = int(row["retry_after_ts"] or 0)
                last_bar = int(row["last_trained_bar_ts"] or 0)
                prev_pain_sl_ts = int(row["last_pain_sl_bar_ts"] or 0)
                cur_tier = str(row["current_tier"] or "")
                prev_prio = int(row["priority_tier"] if row["priority_tier"] is not None else 1)

                if trigger_code == "SL_HIT_PAIN":
                    # Bypass cooldown ONLY if a genuinely NEW SL_HIT occurred after the last recorded pain SL bar!
                    eff_force_bypass = bool(force_bypass_cooldown and sl_ts_in > 0 and sl_ts_in > prev_pain_sl_ts)

                if st_cur == "RUNNING":
                    return False

                if st_cur == "QUEUED" and retry_at <= ts_now:
                    # Already ready in queue (`retry_after_ts <= now`): upgrade priority_tier / score / new SL timestamp if needed
                    if (
                        prio < prev_prio
                        or score > float(row["discomfort_score"] or 0.0)
                        or eff_force_bypass
                        or sl_ts_in > prev_pain_sl_ts
                    ):
                        c.execute(
                            """
                            UPDATE nova_brain_queue_state
                            SET trigger_code = ?,
                                trigger_tr = ?,
                                discomfort_score = ?,
                                priority_tier = MIN(priority_tier, ?),
                                last_pain_sl_bar_ts = MAX(last_pain_sl_bar_ts, ?),
                                retry_after_ts = 0,
                                updated_ts = ?
                            WHERE cell = ?
                            """,
                            (
                                trigger_code,
                                trig_tr,
                                max(score, float(row["discomfort_score"] or 0.0)),
                                prio,
                                sl_ts_in,
                                ts_now,
                                cell,
                            ),
                        )
                    return True

                bars_advanced = ((latest_bar_ts - last_bar) // max(60, tf_sec)) if (latest_bar_ts > 0 and last_bar > 0) else 0
                if not eff_force_bypass:
                    if cur_tier == "GRADUATED_60_PLUS" and trigger_code != "ADMIN_MANUAL":
                        if retry_at > ts_now:
                            return False
                    if cur_tier == "STEPPING_STONE":
                        if ts_now < retry_at and (last_bar <= 0 or latest_bar_ts <= 0 or bars_advanced < 20):
                            return False
                    elif ts_now < retry_at and bars_advanced < 15:
                        return False

            c.execute(
                """
                INSERT INTO nova_brain_queue_state (
                    cell, symbol, timeframe, trigger_code, trigger_tr, discomfort_score,
                    priority_tier, status, retry_after_ts, last_pain_sl_bar_ts, updated_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'QUEUED', 0, ?, ?)
                ON CONFLICT(cell) DO UPDATE SET
                    trigger_code = excluded.trigger_code,
                    trigger_tr = excluded.trigger_tr,
                    discomfort_score = MAX(nova_brain_queue_state.discomfort_score, excluded.discomfort_score),
                    priority_tier = excluded.priority_tier,
                    status = 'QUEUED',
                    retry_after_ts = 0,
                    last_pain_sl_bar_ts = MAX(nova_brain_queue_state.last_pain_sl_bar_ts, excluded.last_pain_sl_bar_ts),
                    updated_ts = excluded.updated_ts
                """,
                (cell, sym_u, timeframe, trigger_code, trig_tr, score, prio, sl_ts_in, ts_now),
            )
            return True

    def pop_next_queued(self, now_ts: Optional[float] = None) -> Optional[dict[str, Any]]:
        ts_now = int(now_ts if now_ts is not None else time.time())
        with self._lock, self._conn() as c:
            r = c.execute(
                """
                SELECT * FROM nova_brain_queue_state
                WHERE status = 'QUEUED' AND retry_after_ts <= ?
                ORDER BY priority_tier ASC, discomfort_score DESC, updated_ts ASC
                LIMIT 1
                """,
                (ts_now,),
            ).fetchone()
            if r is None:
                return None
            c.execute(
                "UPDATE nova_brain_queue_state SET status = 'RUNNING', updated_ts = ? WHERE cell = ?",
                (ts_now, str(r["cell"])),
            )
            return dict(r)

    def complete_cell_training(
        self,
        item: dict[str, Any],
        train_res: dict[str, Any],
        *,
        latest_bar_ts: int,
        tf_sec: int,
        last_sl_bar_ts: int = 0,
        now_ts: Optional[float] = None,
    ) -> int:
        ts_now = int(now_ts if now_ts is not None else time.time())
        cell = str(item["cell"])
        recorded_sl_ts = max(int(item.get("last_pain_sl_bar_ts") or 0), int(last_sl_bar_ts or 0))
        outcome_tier = str(train_res.get("outcome_tier") or "KEEP_CURRENT")
        if outcome_tier == "GRADUATED_60_PLUS":
            next_status = "GRADUATED"
            retry_after = ts_now + 12 * 3600
            cur_tier = "GRADUATED_60_PLUS"
        elif outcome_tier == "SELECTIVE_SNIPER_60_PLUS":
            # Promoted >=62.5% selective sniper override: keep eligible after ~20 new closed bars to expand holdout n >= 8!
            next_status = "QUEUED"
            retry_after = ts_now + max(300, 20 * max(60, int(tf_sec)))
            cur_tier = "SELECTIVE_SNIPER_60_PLUS"
        elif outcome_tier == "STEPPING_STONE_UPGRADE":
            # Keep eligible in queue after ~20 new closed bars to push toward >= 60%!
            next_status = "QUEUED"
            retry_after = ts_now + max(300, 20 * max(60, int(tf_sec)))
            cur_tier = "STEPPING_STONE"
        elif outcome_tier == "DEFENSIVE_SELECTIVE_SHIELD":
            # Automatically re-test every 6 hours as new bars arrive!
            next_status = "QUEUED"
            retry_after = ts_now + SHIELD_RETEST_COOLDOWN_SEC
            cur_tier = "DEFENSIVE_SELECTIVE_SHIELD"
        elif outcome_tier == "IMMUNE_LOCKED":
            next_status = "IMMUNE"
            retry_after = ts_now + 24 * 3600
            cur_tier = "IMMUNE_LOCKED"
        else:
            next_status = "COOLDOWN"
            retry_after = ts_now + NO_CANDIDATE_RETRY_COOLDOWN_SEC
            cur_tier = "KEEP_CURRENT"

        day_str = format_tsi_date(ts_now)
        time_str = format_tsi_time(ts_now)
        event_tier = (
            outcome_tier
            if outcome_tier in (
                "GRADUATED_60_PLUS",
                "SELECTIVE_SNIPER_60_PLUS",
                "STEPPING_STONE_UPGRADE",
                "DEFENSIVE_SELECTIVE_SHIELD",
            )
            else "KEEP_CURRENT"
        )

        with self._lock, self._conn() as c:
            c.execute(
                """
                UPDATE nova_brain_queue_state
                SET status = ?,
                    retry_after_ts = ?,
                    last_trained_ts = ?,
                    last_trained_bar_ts = ?,
                    last_pain_sl_bar_ts = MAX(last_pain_sl_bar_ts, ?),
                    current_tier = ?,
                    trigger_code = CASE WHEN ? IN ('STEPPING_STONE', 'SELECTIVE_SNIPER_60_PLUS') THEN 'STEPPING_STONE_HUNGER'
                                        WHEN ? = 'DEFENSIVE_SELECTIVE_SHIELD' THEN 'SHIELD_RETEST_6H'
                                        ELSE trigger_code END,
                    trigger_tr = CASE WHEN ? IN ('STEPPING_STONE', 'SELECTIVE_SNIPER_60_PLUS') THEN ?
                                      WHEN ? = 'DEFENSIVE_SELECTIVE_SHIELD' THEN ?
                                      ELSE trigger_tr END,
                    updated_ts = ?
                WHERE cell = ?
                """,
                (
                    next_status,
                    retry_after,
                    ts_now,
                    int(latest_bar_ts),
                    int(recorded_sl_ts),
                    cur_tier,
                    cur_tier,
                    cur_tier,
                    cur_tier,
                    TRIGGER_LABELS_TR["STEPPING_STONE_HUNGER"],
                    cur_tier,
                    TRIGGER_LABELS_TR["SHIELD_RETEST_6H"],
                    ts_now,
                    cell,
                ),
            )
            event_id = 0
            if outcome_tier != "IMMUNE_LOCKED":
                cur_ins = c.execute(
                    """
                    INSERT INTO nova_daily_brain_events (
                        ts, day_tsi, time_tsi, cell, symbol, timeframe, trigger_code, trigger_tr,
                        discomfort_score, failure_code, wrong_signal_lesson_tr, action_taken_tr,
                        outcome_tier, before_wr_pct, after_wr_pct, delta_wr_pct, before_pf, after_pf, holdout_sample_n
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts_now,
                        day_str,
                        time_str,
                        cell,
                        str(item["symbol"]),
                        str(item["timeframe"]),
                        str(item.get("trigger_code") or "SUB_60_ACCURACY_GAP"),
                        str(item.get("trigger_tr") or TRIGGER_LABELS_TR["SUB_60_ACCURACY_GAP"]),
                        round(float(item.get("discomfort_score") or 25.0), 1),
                        str(train_res.get("failure_code") or "CHOP_BREAKOUT_TRAP"),
                        str(train_res.get("wrong_signal_lesson_tr") or ""),
                        str(train_res.get("action_taken_tr") or ""),
                        event_tier,
                        round(float(train_res.get("before_wr_pct") or 0.0), 1),
                        round(float(train_res.get("after_wr_pct") or 0.0), 1),
                        round(float(train_res.get("delta_wr_pct") or 0.0), 1),
                        round(float(train_res.get("before_pf") or 0.0), 2),
                        round(float(train_res.get("after_pf") or 0.0), 2),
                        int(train_res.get("holdout_sample_n") or 0),
                    ),
                )
                event_id = int(cur_ins.lastrowid or 0)
                # Bounded retention for 500 MB /data volume safety
                cnt = int(c.execute("SELECT COUNT(*) FROM nova_daily_brain_events").fetchone()[0])
                if cnt > MAX_BRAIN_EVENTS_ROWS + 100:
                    c.execute(
                        """
                        DELETE FROM nova_daily_brain_events
                        WHERE event_id NOT IN (
                            SELECT event_id FROM nova_daily_brain_events ORDER BY event_id DESC LIMIT ?
                        )
                        """,
                        (MAX_BRAIN_EVENTS_ROWS,),
                    )
            return event_id

    def queue_depth(self, now_ts: Optional[float] = None) -> int:
        ts_now = int(now_ts if now_ts is not None else time.time())
        ro = self._ro_conn()
        if ro is None:
            return 0
        try:
            r = ro.execute(
                "SELECT COUNT(*) FROM nova_brain_queue_state WHERE status = 'QUEUED' AND retry_after_ts <= ?",
                (ts_now,),
            ).fetchone()
            return int(r[0]) if r else 0
        except sqlite3.Error:
            return 0
        finally:
            ro.close()

    def total_queued_including_scheduled(self) -> int:
        ro = self._ro_conn()
        if ro is None:
            return 0
        try:
            r = ro.execute("SELECT COUNT(*) FROM nova_brain_queue_state WHERE status = 'QUEUED'").fetchone()
            return int(r[0]) if r else 0
        except sqlite3.Error:
            return 0
        finally:
            ro.close()

    def apply_algo_epoch_reset_if_needed_sync(self, now_ts: Optional[float] = None) -> dict[str, Any]:
        """
        One-time algorithm epoch reset (`TRAINER_ALGO_EPOCH = 'V13_3'`):
        Automatically resets `retry_after_ts = 0` and `status = 'QUEUED'` for all cells currently in
        `DEFENSIVE_SELECTIVE_SHIELD`, `COOLDOWN`, `STEPPING_STONE`, or `< 60%` so `ReactiveBrainTrainer`
        immediately re-trains them with the fixed V13.3 archetype `score_members` engine without waiting 6 hours!
        """
        ts_now = int(now_ts if now_ts is not None else time.time())
        with self._lock, self._conn() as c:
            row = c.execute("SELECT val_text FROM nova_brain_meta WHERE key = 'trainer_algo_epoch'").fetchone()
            cur_ep = str(row["val_text"]) if row else ""
            if cur_ep == TRAINER_ALGO_EPOCH:
                return {"epoch": TRAINER_ALGO_EPOCH, "reset": False, "rows_reset": 0}
            cur_upd = c.execute(
                """
                UPDATE nova_brain_queue_state
                SET retry_after_ts = 0,
                    status = 'QUEUED',
                    updated_ts = ?
                WHERE status NOT IN ('IMMUNE', 'GRADUATED')
                   OR current_tier IN ('DEFENSIVE_SELECTIVE_SHIELD', 'STEPPING_STONE', 'KEEP_CURRENT', '')
                """,
                (ts_now,),
            )
            c.execute(
                """
                INSERT INTO nova_brain_meta (key, val_text) VALUES ('trainer_algo_epoch', ?)
                ON CONFLICT(key) DO UPDATE SET val_text = excluded.val_text
                """,
                (TRAINER_ALGO_EPOCH,),
            )
            return {
                "epoch": TRAINER_ALGO_EPOCH,
                "previous_epoch": cur_ep,
                "reset": True,
                "rows_reset": int(cur_upd.rowcount or 0),
            }

    def stats_24h(self, now_ts: Optional[float] = None) -> dict[str, int]:
        cut = int((now_ts if now_ts is not None else time.time()) - 86400)
        default_out = {
            "cells_trained_24h": 0,
            "promotions_24h": 0,
            "graduated_60_plus_24h": 0,
            "stepping_stones_24h": 0,
            "shields_activated_24h": 0,
        }
        ro = self._ro_conn()
        if ro is None:
            return default_out
        try:
            rows = ro.execute(
                "SELECT outcome_tier, COUNT(*) AS cnt FROM nova_daily_brain_events WHERE ts >= ? GROUP BY outcome_tier",
                (cut,),
            ).fetchall()
        except sqlite3.Error:
            return default_out
        finally:
            ro.close()
        by_t = {str(r["outcome_tier"]): int(r["cnt"]) for r in rows}
        grad = by_t.get("GRADUATED_60_PLUS", 0) + by_t.get("SELECTIVE_SNIPER_60_PLUS", 0)
        step = by_t.get("STEPPING_STONE_UPGRADE", 0)
        sh = by_t.get("DEFENSIVE_SELECTIVE_SHIELD", 0)
        tot = sum(by_t.values())
        return {
            "cells_trained_24h": tot,
            "promotions_24h": grad + step,
            "graduated_60_plus_24h": grad,
            "stepping_stones_24h": step,
            "shields_activated_24h": sh,
        }

    def events_for_date(self, day_tsi: str, limit: int = 60) -> list[dict[str, Any]]:
        ro = self._ro_conn()
        if ro is None:
            return []
        try:
            rows = ro.execute(
                """
                SELECT ts, time_tsi, symbol, timeframe, trigger_tr, discomfort_score,
                       wrong_signal_lesson_tr, action_taken_tr, outcome_tier,
                       before_wr_pct, after_wr_pct, delta_wr_pct, before_pf, after_pf, holdout_sample_n
                FROM nova_daily_brain_events
                WHERE day_tsi = ?
                ORDER BY ts DESC, event_id DESC
                LIMIT ?
                """,
                (day_tsi, int(limit)),
            ).fetchall()
            if not rows:
                rows = ro.execute(
                    """
                    SELECT ts, time_tsi, symbol, timeframe, trigger_tr, discomfort_score,
                           wrong_signal_lesson_tr, action_taken_tr, outcome_tier,
                           before_wr_pct, after_wr_pct, delta_wr_pct, before_pf, after_pf, holdout_sample_n
                    FROM nova_daily_brain_events
                    WHERE ts >= ?
                    ORDER BY ts DESC, event_id DESC
                    LIMIT ?
                    """,
                    (int(time.time() - 86400), int(limit)),
                ).fetchall()
        except sqlite3.Error:
            return []
        finally:
            ro.close()
        return [dict(r) for r in rows]

    def upsert_daily_snapshot(
        self,
        day_tsi: str,
        *,
        total_ge_60_cells: int,
        total_ge_70_cells: int,
        avg_wr_pct: float,
        sim_net_pnl_usd: float,
        matrix_summary: dict[str, Any],
        now_ts: Optional[float] = None,
    ) -> None:
        ts_now = int(now_ts if now_ts is not None else time.time())
        with self._lock, self._conn() as c:
            ev_r = c.execute(
                """
                SELECT COUNT(*) AS trained,
                       SUM(CASE WHEN outcome_tier IN ('GRADUATED_60_PLUS', 'SELECTIVE_SNIPER_60_PLUS', 'STEPPING_STONE_UPGRADE') THEN 1 ELSE 0 END) AS proms
                FROM nova_daily_brain_events
                WHERE day_tsi = ?
                """,
                (day_tsi,),
            ).fetchone()
            trained_n = int((ev_r["trained"] if ev_r else 0) or 0)
            proms_n = int((ev_r["proms"] if ev_r else 0) or 0)
            c.execute(
                """
                INSERT INTO nova_daily_brain_snapshots (
                    day_tsi, updated_ts, total_ge_60_cells, total_ge_70_cells,
                    cells_trained, promotions, avg_wr_pct, sim_net_pnl_usd, matrix_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(day_tsi) DO UPDATE SET
                    updated_ts = excluded.updated_ts,
                    total_ge_60_cells = excluded.total_ge_60_cells,
                    total_ge_70_cells = excluded.total_ge_70_cells,
                    cells_trained = excluded.cells_trained,
                    promotions = excluded.promotions,
                    avg_wr_pct = excluded.avg_wr_pct,
                    sim_net_pnl_usd = excluded.sim_net_pnl_usd,
                    matrix_json = excluded.matrix_json
                """,
                (
                    day_tsi,
                    ts_now,
                    int(total_ge_60_cells),
                    int(total_ge_70_cells),
                    trained_n,
                    proms_n,
                    round(float(avg_wr_pct), 1),
                    round(float(sim_net_pnl_usd), 2),
                    json.dumps(matrix_summary, ensure_ascii=False, default=str),
                ),
            )
            cnt = int(c.execute("SELECT COUNT(*) FROM nova_daily_brain_snapshots").fetchone()[0])
            if cnt > MAX_DAILY_SNAPSHOT_DAYS + 10:
                c.execute(
                    """
                    DELETE FROM nova_daily_brain_snapshots
                    WHERE day_tsi NOT IN (
                        SELECT day_tsi FROM nova_daily_brain_snapshots ORDER BY day_tsi DESC LIMIT ?
                    )
                    """,
                    (MAX_DAILY_SNAPSHOT_DAYS,),
                )

    def history_days(self, days: int = 7) -> list[dict[str, Any]]:
        lim = max(1, min(30, int(days)))
        ro = self._ro_conn()
        if ro is None:
            return []
        try:
            rows = ro.execute(
                """
                SELECT day_tsi AS date_tsi, total_ge_60_cells, cells_trained, promotions, avg_wr_pct, sim_net_pnl_usd
                FROM nova_daily_brain_snapshots
                ORDER BY day_tsi DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
        except sqlite3.Error:
            return []
        finally:
            ro.close()
        return [dict(r) for r in rows]


_REACTIVE_STORE: Optional[ReactiveBrainStore] = None
_REACTIVE_STORE_LOCK = threading.RLock()
_DAILY_REPORT_MEM_CACHE: dict[tuple[str, int, bool], tuple[float, dict[str, Any]]] = {}
_LATEST_DAILY_REPORT_SNAPSHOT: dict[tuple[str, bool], tuple[float, dict[str, Any]]] = {}
_LAST_GOOD_REPORT_SNAPSHOT: dict[bool, dict[str, Any]] = {}
_MATRIX_560_CACHE: Optional[tuple[float, dict[str, Any]]] = None
_LAST_SNAPSHOT_UPSERT_TS: dict[str, float] = {}
_DAILY_REPORT_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="nova_daily_rep")


def invalidate_daily_report_cache(*, clear_warm_snapshot: bool = False) -> None:
    global _MATRIX_560_CACHE
    _DAILY_REPORT_MEM_CACHE.clear()
    _MATRIX_560_CACHE = None
    if clear_warm_snapshot:
        _LATEST_DAILY_REPORT_SNAPSHOT.clear()
        _LAST_GOOD_REPORT_SNAPSHOT.clear()


def get_reactive_brain_store() -> ReactiveBrainStore:
    global _REACTIVE_STORE
    with _REACTIVE_STORE_LOCK:
        if _REACTIVE_STORE is None:
            _REACTIVE_STORE = ReactiveBrainStore()
        return _REACTIVE_STORE


def reset_reactive_brain_for_tests(db_path: Optional[Path] = None) -> "ReactiveBrainTrainer":
    global _REACTIVE_STORE, _REACTIVE_TRAINER
    with _REACTIVE_STORE_LOCK:
        invalidate_daily_report_cache(clear_warm_snapshot=True)
        _LAST_SNAPSHOT_UPSERT_TS.clear()
        _REACTIVE_STORE = ReactiveBrainStore(db_path)
        _REACTIVE_TRAINER = ReactiveBrainTrainer(store=_REACTIVE_STORE)
        return _REACTIVE_TRAINER


def _read_all_tfs_matrix_sources_readonly_sync(live_ov_keys: set[str]) -> tuple[
    dict[tuple[str, str], list[tuple[int, str, float, int, str]]],
    dict[tuple[str, str], dict[str, Any]],
    set[str],
    dict[str, tuple[int, float, float]],
]:
    """Single-pass (<20ms) read-only WAL scan of `nova_signal_ledger`, `v101_daily_accuracy`, and `v126_precision_shield`."""
    ledger_map: dict[tuple[str, str], list[tuple[int, str, float, int, str]]] = {}
    gov_map: dict[tuple[str, str], dict[str, Any]] = {}
    shielded_set: set[str] = set()
    lf_health_by_cell: dict[str, tuple[int, float, float]] = {}

    db_file = get_reactive_brain_store()._resolve_path()
    conn = open_ro_conn_sync(db_file)
    if conn is None:
        return ledger_map, gov_map, shielded_set, lf_health_by_cell
    try:
        try:
            rows = conn.execute(
                "SELECT symbol, timeframe, bar_ts, outcome, realized_r, is_live_forward, slot_fp "
                "FROM nova_signal_ledger WHERE outcome IN ('TP_HIT', 'SL_HIT')"
            ).fetchall()
            for sym_r, tf_r, b_ts, out_c, r_val, is_lf, s_fp in rows:
                s_u = str(sym_r or "").strip().upper()
                tf_s = str(tf_r or "")
                if s_u and tf_s:
                    ledger_map.setdefault((s_u, tf_s), []).append(
                        (int(b_ts or 0), str(out_c or ""), float(r_val or 0.0), int(is_lf or 0), str(s_fp or ""))
                    )
        except Exception:
            pass
        try:
            g_rows = conn.execute(
                """
                SELECT da.symbol, da.timeframe, da.stats_json
                FROM v101_daily_accuracy da
                JOIN v101_daily_runs dr ON dr.run_id = da.run_id
                WHERE dr.finished_ts IS NOT NULL
                ORDER BY da.run_id ASC
                """
            ).fetchall()
            for sym_g, tf_g, st_j in g_rows:
                s_u = str(sym_g or "").strip().upper()
                tf_s = str(tf_g or "")
                if s_u and tf_s and st_j:
                    try:
                        parsed = json.loads(str(st_j))
                        if isinstance(parsed, dict):
                            gov_map[(s_u, tf_s)] = parsed
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            from app.nova.core_override import GOLD_PROTECTED_LOCKED_CELLS

            s_rows = conn.execute("SELECT cell FROM v126_precision_shield WHERE active = 1").fetchall()
            shielded_set = {
                str(r[0])
                for r in s_rows
                if str(r[0]) not in live_ov_keys and str(r[0]) not in GOLD_PROTECTED_LOCKED_CELLS
            }
        except Exception:
            shielded_set = set()
    finally:
        conn.close()
    return ledger_map, gov_map, shielded_set, lf_health_by_cell


def _fast_stats_from_tuples(tuples_list: list[tuple[int, str, float, int, str]]) -> tuple[int, float, float]:
    n = len(tuples_list)
    if n == 0:
        return 0, 0.0, 0.0
    wins = 0
    gw = 0.0
    gl = 0.0
    for _bts, out_c, r_v, _lf, _fp in tuples_list:
        if out_c == "TP_HIT" or r_v > 0:
            wins += 1
        if r_v > 0:
            gw += r_v
        elif r_v < 0:
            gl += -r_v
    wr = round(100.0 * wins / n, 1)
    pf = round(gw / gl, 2) if gl > 1e-9 else (round(gw, 2) if gw > 0 else 0.0)
    return n, wr, pf


def collect_560_matrix_cell_states_sync(*, use_cache: bool = True) -> dict[str, Any]:
    """
    Fast (<45ms cold, <0.1ms cached) single-pass read-only aggregation across all `80 pairs × 7 timeframes = 560 cells`.
    """
    global _MATRIX_560_CACHE
    now_m = time.time()
    if use_cache and _MATRIX_560_CACHE is not None and (now_m - _MATRIX_560_CACHE[0]) < 60.0:
        return _MATRIX_560_CACHE[1]

    from app.nova.core_override import GOLD_PROTECTED_LOCKED_CELLS, all_live_overrides_map, static_locked_cells
    from app.nova.daily_accuracy_governor import all_80_governor_instruments
    from app.nova.engine import TF_LABELS_TR, get_slot_config, load_nova_registry, resolve_asset_group
    from app.nova.ledger import _augment_runtime_gold_slot, _merge_override_dict_pure, slot_fingerprint
    from app.nova.router import _NOVA_EVAL_CACHE
    from app.nova.simulator import summarize_nova_signals

    reg = load_nova_registry() or {}
    reg_cutoff = int(reg.get("calibration_cutoff_ts") or 0)
    pair_slots = reg.get("pair_slots") or {}
    group_slots = reg.get("slots") or {}
    raw_ov_map = all_live_overrides_map()
    all_specs = all_80_governor_instruments()
    grp_by_sym = {sp.symbol: resolve_asset_group(sp.symbol, sp.asset_class) for sp in all_specs}

    ledger_map, gov_map, shielded_set, _ = _read_all_tfs_matrix_sources_readonly_sync(set(raw_ov_map.keys()))

    cells_by_tf: dict[str, list[dict[str, Any]]] = {tf: [] for tf in NOVA_TFS}
    all_cells: list[dict[str, Any]] = []

    for tf in NOVA_TFS:
        for spec in all_specs:
            sym = spec.symbol
            sym_u = sym.strip().upper()
            cell = f"{sym}|{tf}"
            has_pair_slot = cell in pair_slots
            ov_row = None if cell in GOLD_PROTECTED_LOCKED_CELLS else raw_ov_map.get(cell)
            ov_ev = (ov_row or {}).get("evidence") if isinstance((ov_row or {}).get("evidence"), dict) else {}
            ov_tier = str((ov_ev or {}).get("tier") or "")

            if has_pair_slot and isinstance(pair_slots[cell], dict):
                base_slot = get_slot_config(sym, grp_by_sym[sym], tf)
            else:
                grp_s = grp_by_sym[sym]
                base_slot = group_slots.get(f"{grp_s}|{tf}") or get_slot_config(sym, grp_s, tf)
            eff_slot = _augment_runtime_gold_slot(sym, tf, _merge_override_dict_pure(base_slot, sym, ov_row))
            ov_meta = eff_slot.get("core_override") if isinstance(eff_slot.get("core_override"), dict) else None
            ov_cut = int((ov_meta or {}).get("holdout_start_ts") or 0)
            slot_cutoff = ov_cut if ov_cut > 0 else int((eff_slot or {}).get("calibration_cutoff_ts") or reg_cutoff or 0)

            min_n_tf = 6 if tf == "4h" else 8
            is_shielded = bool((cell in shielded_set) and (ov_row is None))
            wr_pct: Optional[float] = None
            pf_val: float = 0.0
            n_cnt: int = 0

            tup_rows = ledger_map.get((sym_u, tf))
            if is_shielded or ov_row is not None or tup_rows:
                if is_shielded:
                    from app.nova.ledger import active_slot_fingerprint as _act_fp_fn

                    act_fp = _act_fp_fn(sym, spec.asset_class, tf)
                else:
                    act_fp = slot_fingerprint(eff_slot)
            else:
                act_fp = ""

            mem_hit = _NOVA_EVAL_CACHE.get((sym, tf))
            has_mem_fp = isinstance(mem_hit, dict) and ("slot_fp" in mem_hit)
            mem_fp = str((mem_hit or {}).get("slot_fp") or "")
            mem_fp_ok = (not has_mem_fp and not is_shielded and ov_row is None) or (not act_fp) or (mem_fp == act_fp)
            if mem_hit is not None and mem_fp_ok:
                p_rows = mem_hit.get("persisted_active") or mem_hit.get("persisted_all") or mem_hit.get("all_sigs") or []
                if (is_shielded or ov_row is not None) and act_fp:
                    p_rows = [s for s in p_rows if str(s.get("slot_fp") or "") == act_fp]
                eff_cut = int(mem_hit.get("calibration_cutoff_ts") or slot_cutoff or 0)
                fwd = [s for s in p_rows if s.get("is_live_forward")]
                oos_rep = [s for s in p_rows if not s.get("is_live_forward") and (eff_cut <= 0 or int(s.get("bar_ts") or 0) >= eff_cut)]
                st_m = summarize_nova_signals(fwd) if len([s for s in fwd if s.get("outcome") in ("TP_HIT", "SL_HIT")]) >= 20 else summarize_nova_signals(fwd + oos_rep)
                if int(st_m.get("count") or 0) >= 1:
                    n_cnt = int(st_m["count"])
                    wr_pct = round(float(st_m["win_rate_pct"]), 1)
                    pf_val = round(float(st_m["profit_factor"]), 2)

            if wr_pct is None and tup_rows:
                valid_tups = [
                    tr
                    for tr in tup_rows
                    if (
                        tr[3] == 1
                        and (
                            not act_fp
                            or (tr[4] == act_fp if (is_shielded or ov_row is not None) else tr[4] in ("", act_fp))
                        )
                    )
                    or (
                        tr[3] == 0
                        and (slot_cutoff <= 0 or tr[0] >= slot_cutoff)
                        and (
                            not act_fp
                            or (tr[4] == act_fp if (is_shielded or ov_row is not None) else tr[4] in ("", act_fp))
                        )
                    )
                ]
                if valid_tups:
                    n_l, wr_l, pf_l = _fast_stats_from_tuples(valid_tups)
                    if n_l >= 1:
                        n_cnt = n_l
                        wr_pct = wr_l
                        pf_val = pf_l

            if ov_row is not None and n_cnt < max(10, min_n_tf):
                from app.nova.core_override import blend_override_holdout_with_live_stats

                act_ts_ov = int(ov_row.get("activated_ts") or 0)
                post_promo_rs = [
                    tr[2]
                    for tr in (tup_rows or [])
                    if tr[3] == 1
                    and (not act_fp or tr[4] == act_fp)
                    and (act_ts_ov <= 0 or tr[0] >= act_ts_ov)
                ]
                blended = blend_override_holdout_with_live_stats(post_promo_rs, ov_row)
                if blended is not None and int(blended.get("count") or 0) >= max(n_cnt, 3):
                    n_cnt = int(blended["count"])
                    wr_pct = float(blended["win_rate_pct"])
                    pf_val = float(blended["profit_factor"])

            # V13.3: NEVER fall back to dead pre-shield `20%–34%` governor/registry stats when a cell is quarantined under precision_shield!
            if not is_shielded:
                g_pack = gov_map.get((sym_u, tf))
                if wr_pct is None and ov_row is None and g_pack is not None:
                    g_30 = g_pack.get("30g") if isinstance(g_pack.get("30g"), dict) else {}
                    g_all = g_pack.get("oos_tum") if isinstance(g_pack.get("oos_tum"), dict) else {}
                    g_pick = g_30 if int(g_30.get("count") or 0) >= min_n_tf else g_all
                    if int((g_pick or {}).get("count") or 0) >= min_n_tf:
                        n_cnt = int(g_pick["count"])
                        wr_pct = round(float(g_pick.get("win_rate_pct") or 0.0), 1)
                        pf_val = round(float(g_pick.get("profit_factor") or 0.0), 2)

                if n_cnt < min_n_tf and ov_row is None and has_pair_slot and isinstance(pair_slots[cell], dict):
                    p_sl = pair_slots[cell]
                    ev_oos = ((p_sl.get("evidence") or {}).get("oos")) if isinstance(p_sl.get("evidence"), dict) else p_sl.get("oos")
                    if isinstance(ev_oos, dict):
                        n_ev = int(ev_oos.get("n") or ev_oos.get("count") or 0)
                        wr_raw = ev_oos.get("wr", ev_oos.get("win_rate_pct"))
                        if n_ev >= min_n_tf and wr_raw is not None:
                            wr_f = float(wr_raw)
                            if 0.0 < wr_f <= 1.0:
                                wr_f *= 100.0
                            pf_ev = float(ev_oos.get("pf", ev_oos.get("profit_factor", 1.0)) or 1.0)
                            if 1 <= n_cnt < min_n_tf and wr_pct is not None:
                                tot_n = n_ev + n_cnt
                                wins_tot = n_ev * (wr_f / 100.0) + n_cnt * (float(wr_pct) / 100.0)
                                wr_pct = round(100.0 * wins_tot / tot_n, 1)
                                pf_val = round((pf_ev * n_ev + pf_val * n_cnt) / tot_n, 2)
                                n_cnt = tot_n
                            else:
                                n_cnt = n_ev
                                wr_pct = round(wr_f, 1)
                                pf_val = round(pf_ev, 2)

            if n_cnt < min_n_tf or (is_shielded and wr_pct is not None and float(wr_pct) < 58.0):
                wr_pct = None
                pf_val = 0.0

            row_info = {
                "cell": cell,
                "symbol": sym,
                "asset_class": spec.asset_class,
                "timeframe": tf,
                "timeframe_label_tr": TF_LABELS_TR.get(tf, tf),
                "win_rate_pct": wr_pct,
                "profit_factor": pf_val,
                "sample_size": n_cnt,
                "has_dedicated_slot": bool(has_pair_slot or ov_row is not None),
                "override_tier": ov_tier,
                "shielded": is_shielded,
            }
            cells_by_tf[tf].append(row_info)
            all_cells.append(row_info)

    def _summarize_bucket(rows: list[dict[str, Any]], total_expected: int) -> dict[str, Any]:
        confident = [
            r
            for r in rows
            if r["win_rate_pct"] is not None
            and int(r["sample_size"]) >= (6 if r.get("timeframe") == "4h" else 8)
        ]
        ge_70 = [r for r in confident if float(r["win_rate_pct"]) >= 70.0]
        ge_60 = [r for r in confident if float(r["win_rate_pct"]) >= 60.0]
        stepping = [
            r
            for r in confident
            if 55.0 <= float(r["win_rate_pct"]) < 60.0 or r.get("override_tier") == "STEPPING_STONE"
        ]
        under_60 = [r for r in confident if float(r["win_rate_pct"]) < 60.0]
        shielded_cnt = sum(1 for r in rows if r.get("shielded"))
        avg_wr = round(sum(float(r["win_rate_pct"]) for r in confident) / len(confident), 1) if confident else 0.0
        top_perf = sorted(
            confident,
            key=lambda r: (-float(r["win_rate_pct"]), -float(r["profit_factor"]), -int(r["sample_size"])),
        )[:5]
        return {
            "total_cells": total_expected,
            "confident_cells": len(confident),
            "ge_70_count": len(ge_70),
            "ge_60_count": len(ge_60),
            "stepping_stone_55_60_count": len(stepping),
            "under_60_count": len(under_60),
            "shielded_count": shielded_cnt,
            "avg_win_rate_pct": avg_wr,
            "top_performers": [
                {
                    "symbol": str(r["symbol"]),
                    "timeframe": str(r["timeframe"]),
                    "win_rate_pct": round(float(r["win_rate_pct"]), 1),
                    "profit_factor": round(float(r["profit_factor"]), 2),
                    "sample_size": int(r["sample_size"]),
                }
                for r in top_perf
            ],
        }

    by_tf_summary = {tf: _summarize_bucket(cells_by_tf[tf], 80) for tf in NOVA_TFS}
    overall = _summarize_bucket(all_cells, 560)
    res_pack = {
        "matrix_560_summary": {
            **overall,
            "by_timeframe": by_tf_summary,
            **by_tf_summary,
        },
        "all_cells": all_cells,
    }
    _MATRIX_560_CACHE = (now_m, res_pack)
    return res_pack


class ReactiveBrainTrainer:
    """
    24/7 Cooperative Discomfort-Driven Self-Training Brain across all 560 (`80 × 7`) cells.
    """

    def __init__(self, store: Optional[ReactiveBrainStore] = None) -> None:
        self.store = store or get_reactive_brain_store()
        self.active: bool = False
        self.current_cell: Optional[str] = None
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="nova_v13_trainer")
        self._wake_event: Optional[asyncio.Event] = None

    def _notify_wake(self) -> None:
        ev = self._wake_event
        if ev is not None:
            try:
                ev.set()
            except Exception:
                pass

    def notify_signals_evaluated(
        self,
        symbol: str,
        timeframe: str,
        signals: Sequence[dict[str, Any]],
        *,
        now_ts: Optional[float] = None,
    ) -> bool:
        """
        Event hook called on signal resolution / evaluation:
          - Trigger A (`SL_HIT_PAIN`): immediate enqueue on `SL_HIT` discomfort.
          - Trigger B (`SUB_60_ACCURACY_GAP`): enqueue when confident accuracy (`n >= 8`) is `< 60%`.
        """
        from app.nova.core_override import is_healthy_winner_immune
        from app.nova.engine import TF_SEC_MAP
        from app.nova.simulator import summarize_nova_signals

        st = summarize_nova_signals(signals)
        if is_healthy_winner_immune(symbol, timeframe, stats=st):
            return False

        tf_sec = int(TF_SEC_MAP.get(timeframe, 900))
        last_bar_ts = max((int(s.get("bar_ts") or 0) for s in signals), default=0)

        pain = evaluate_sl_hit_discomfort(signals)
        if pain is not None:
            ok = self.store.enqueue_cell(
                symbol,
                timeframe,
                trigger_code="SL_HIT_PAIN",
                discomfort_score=float(pain["discomfort_score"]),
                now_ts=now_ts,
                force_bypass_cooldown=True,
                latest_bar_ts=last_bar_ts,
                last_sl_bar_ts=int(pain.get("last_sl_bar_ts") or 0),
                tf_sec=tf_sec,
            )
            if ok:
                self._notify_wake()
            return ok

        n_res = int(st.get("count") or 0)
        wr_res = float(st.get("win_rate_pct") or 0.0)
        pf_res = float(st.get("profit_factor") or 0.0)
        min_n_eval = 6 if timeframe == "4h" else 8
        if n_res >= min_n_eval and wr_res < 60.0:
            from app.nova.core_override import GOLD_PROTECTED_LOCKED_CELLS, get_core_override_store, live_core_override_for
            from app.nova.daily_accuracy_governor import get_governor_store, live_precision_shield_for

            sym_up = str(symbol or "").strip().upper()
            cell_k = f"{sym_up}|{timeframe}"
            has_sh = live_precision_shield_for(symbol, timeframe) is not None
            has_ov = live_core_override_for(symbol, timeframe) is not None
            is_unshielded_visible = (not has_sh) and (not has_ov)
            force_sub55_quarantine = (not has_sh) and wr_res < 55.0 and cell_k not in GOLD_PROTECTED_LOCKED_CELLS
            if force_sub55_quarantine:
                ts_q = int(now_ts if now_ts is not None else time.time())
                try:
                    if has_ov:
                        get_core_override_store().deactivate(f"{symbol}|{timeframe}")
                    get_governor_store().activate_precision_shield(
                        cell_k,
                        {
                            "before_wr_pct": round(wr_res, 1),
                            "before_pf": round(pf_res, 2),
                            "sample_n": n_res,
                            "aplus_only": True,
                            "exclude_from_sim": True,
                            "full_window_quarantine": True,
                            "sub55_immediate_quarantine": True,
                            "retest_after_ts": ts_q + 6 * 3600,
                        },
                        ts=ts_q,
                    )
                except Exception:
                    pass
            base_sc = compute_discomfort_score(wr_res, pf_res, 0)
            eff_sc = min(100.0, base_sc + (20.0 if ((is_unshielded_visible or force_sub55_quarantine) and sym_up in SUPER_PRIORITY_SYMBOLS) else 0.0))
            ok = self.store.enqueue_cell(
                symbol,
                timeframe,
                trigger_code="SUB_55_IMMEDIATE_QUARANTINE" if force_sub55_quarantine else "SUB_60_ACCURACY_GAP",
                discomfort_score=eff_sc,
                now_ts=now_ts,
                force_bypass_cooldown=bool(force_sub55_quarantine),
                latest_bar_ts=last_bar_ts,
                tf_sec=tf_sec,
                priority_tier_override=-1 if (is_unshielded_visible or force_sub55_quarantine) else None,
            )
            if ok:
                self._notify_wake()
            return ok
        return False

    def quarantine_ungraduated_sub55_cells_sync(
        self,
        *,
        snap: Optional[dict[str, Any]] = None,
        now_ts: Optional[float] = None,
    ) -> list[str]:
        """
        Immediately places `full_window_quarantine` shields on any non-immune, un-overridden, unshielded cell
        whose confident accuracy (`n >= 6` on `4h`, `n >= 8` otherwise) is `< 55.0%` and queues it at
        `priority_tier = -1` so zero `< 55%` legacy cells emit unfiltered losing signals while awaiting graduation.
        """
        from app.nova.core_override import GOLD_PROTECTED_LOCKED_CELLS, get_core_override_store, is_healthy_winner_immune
        from app.nova.daily_accuracy_governor import get_governor_store
        from app.nova.engine import TF_SEC_MAP

        eff_snap = snap if snap is not None else collect_560_matrix_cell_states_sync(use_cache=False)
        ts_now = float(now_ts if now_ts is not None else time.time())
        ts_int = int(ts_now)
        gov_store = get_governor_store()
        ov_store = get_core_override_store()
        quarantined: list[str] = []

        for row in eff_snap.get("all_cells") or ():
            sym = str(row["symbol"])
            tf = str(row["timeframe"])
            sym_up = sym.strip().upper()
            cell = f"{sym}|{tf}"
            if cell in GOLD_PROTECTED_LOCKED_CELLS:
                continue
            if bool(row.get("shielded")):
                continue
            n_c = int(row.get("sample_size") or 0)
            wr_c = row.get("win_rate_pct")
            pf_c = float(row.get("profit_factor") or 0.0)
            min_n_row = 6 if tf == "4h" else 8
            if wr_c is None or n_c < min_n_row or float(wr_c) >= 55.0:
                continue
            st_obj = {"count": n_c, "win_rate_pct": float(wr_c), "profit_factor": pf_c}
            if is_healthy_winner_immune(sym, tf, stats=st_obj):
                continue
            try:
                if row.get("override_tier"):
                    ov_store.deactivate(cell)
                gov_store.activate_precision_shield(
                    cell,
                    {
                        "before_wr_pct": round(float(wr_c), 1),
                        "before_pf": round(pf_c, 2),
                        "sample_n": n_c,
                        "aplus_only": True,
                        "exclude_from_sim": True,
                        "full_window_quarantine": True,
                        "sub55_immediate_quarantine": True,
                        "retest_after_ts": ts_int + 6 * 3600,
                    },
                    ts=ts_int,
                )
            except Exception:
                continue
            base_sc = compute_discomfort_score(float(wr_c), pf_c, 0)
            eff_sc = min(100.0, base_sc + (20.0 if sym_up in SUPER_PRIORITY_SYMBOLS else 0.0))
            self.store.enqueue_cell(
                sym,
                tf,
                trigger_code="SUB_55_IMMEDIATE_QUARANTINE",
                discomfort_score=eff_sc,
                now_ts=ts_now,
                force_bypass_cooldown=True,
                tf_sec=int(TF_SEC_MAP.get(tf, 900)),
                priority_tier_override=-1,
            )
            quarantined.append(cell)

        if quarantined:
            try:
                from app.nova.router import _FAST_FP_CACHE, _LEADERBOARD_CACHE, _NOVA_EVAL_CACHE

                for q_cell in quarantined:
                    qs, qt = q_cell.split("|", 1)
                    _NOVA_EVAL_CACHE.pop((qs, qt), None)
                    _FAST_FP_CACHE.pop((qs, qt), None)
                _LEADERBOARD_CACHE.clear()
            except Exception:
                pass
            invalidate_daily_report_cache(clear_warm_snapshot=False)
            self._notify_wake()
        return quarantined

    def seed_560_discomfort_queue_sync(
        self,
        *,
        trigger_code: str = "SUB_60_ACCURACY_GAP",
        symbols_filter: Optional[Sequence[str]] = None,
        force: bool = False,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """
        Scans all `80 × 7 = 560` cells (core watchlist first, then full `POOL_80`), immediately quarantines
        any ungraduated `< 55.0%` legacy cell under `full_window_quarantine`, and enqueues:
          - Every cell with confident accuracy (`n >= 8`) `< 60.0%` (`priority_tier = -1`),
          - Every cell on `STEPPING_STONE` (`55%–59.9%`),
          - Every cell lacking a dedicated per-cell validated slot (`not has_dedicated_slot`).
        Healthy immune cells (`n >= 12, WR >= 62%, PF >= 1.15` or locked winners) are skipped untouched.
        """
        from app.nova.core_override import is_healthy_winner_immune
        from app.nova.engine import TF_SEC_MAP

        ts_now = float(now_ts if now_ts is not None else time.time())
        snap = collect_560_matrix_cell_states_sync(use_cache=False)
        quarantined_sub55 = self.quarantine_ungraduated_sub55_cells_sync(snap=snap, now_ts=ts_now)
        if quarantined_sub55:
            q_set = set(quarantined_sub55)
            for r_q in snap.get("all_cells") or ():
                if r_q.get("cell") in q_set:
                    r_q["shielded"] = True
        sym_allow = {str(s).strip().upper() for s in symbols_filter} if symbols_filter else None
        enqueued = len(quarantined_sub55)
        skipped_immune = 0

        for row in snap["all_cells"]:
            sym = str(row["symbol"])
            tf = str(row["timeframe"])
            if sym_allow is not None and sym.upper() not in sym_allow:
                continue
            if str(row.get("cell") or "") in quarantined_sub55:
                continue
            n_c = int(row.get("sample_size") or 0)
            wr_c = row.get("win_rate_pct")
            pf_c = float(row.get("profit_factor") or 0.0)
            st_obj = {"count": n_c, "win_rate_pct": float(wr_c or 0.0), "profit_factor": pf_c}
            if is_healthy_winner_immune(sym, tf, stats=st_obj):
                skipped_immune += 1
                continue

            need_train = False
            eff_trig = trigger_code
            score = 22.0
            prio_override: Optional[int] = None
            min_n_row = 6 if tf == "4h" else 8
            sym_up = sym.strip().upper()
            is_unshielded_sub60 = (
                not bool(row.get("shielded"))
                and not row.get("override_tier")
                and wr_c is not None
                and n_c >= min_n_row
                and float(wr_c) < 60.0
            )
            if is_unshielded_sub60:
                need_train = True
                prio_override = -1
                base_sc = compute_discomfort_score(float(wr_c), pf_c, 0)
                score = min(100.0, base_sc + (20.0 if sym_up in SUPER_PRIORITY_SYMBOLS else 0.0))
            elif row.get("override_tier") in ("STEPPING_STONE", "SELECTIVE_SNIPER_60_PLUS"):
                need_train = True
                eff_trig = "STEPPING_STONE_HUNGER"
                score = compute_discomfort_score(float(wr_c or 56.0), pf_c, 0)
            elif wr_c is not None and n_c >= min_n_row and float(wr_c) < 60.0 and not bool(row.get("shielded")):
                need_train = True
                prio_override = -1
                base_sc = compute_discomfort_score(float(wr_c), pf_c, 0)
                score = min(100.0, base_sc + (20.0 if sym_up in SUPER_PRIORITY_SYMBOLS else 0.0))
            elif bool(row.get("shielded")):
                need_train = True
                eff_trig = "SHIELD_RETEST_6H"
                prio_override = 1 if sym_up in SUPER_PRIORITY_SYMBOLS else 2
                score = 38.0 if sym_up in SUPER_PRIORITY_SYMBOLS else 28.0
            elif not bool(row.get("has_dedicated_slot")):
                need_train = True
                score = 26.0 if sym_up in SUPER_PRIORITY_SYMBOLS else 18.0
            elif force and (wr_c is None or float(wr_c) < 62.0):
                need_train = True
                score = compute_discomfort_score(float(wr_c or 52.0), pf_c, 0)

            if need_train:
                if self.store.enqueue_cell(
                    sym,
                    tf,
                    trigger_code=eff_trig,
                    discomfort_score=score,
                    now_ts=ts_now,
                    force_bypass_cooldown=bool(force or is_unshielded_sub60),
                    tf_sec=int(TF_SEC_MAP.get(tf, 900)),
                    priority_tier_override=prio_override,
                ):
                    enqueued += 1

        if enqueued > 0:
            invalidate_daily_report_cache()
            self._notify_wake()
        return {
            "enqueued": enqueued,
            "quarantined_sub55": len(quarantined_sub55),
            "skipped_immune": skipped_immune,
            "queue_depth": self.store.queue_depth(ts_now),
        }

    async def train_one_queued_cell_async(self, *, allow_network: bool = True, time_budget_sec: float = 24.0) -> Optional[dict[str, Any]]:
        """Pops and trains the highest-priority discomforted cell cooperatively (yielding to foreground HTTP traffic)."""
        from app.nova.daily_accuracy_governor import measure_cell, resolve_any_80_instrument
        from app.nova.engine import TF_SEC_MAP, evaluate_nova_series_sync
        from app.nova.ledger import active_slot_fingerprint
        from app.nova.per_cell_trainer import apply_training_outcome_sync, load_training_bars_for_cell, train_cell_sync
        from app.nova.router import (
            _FAST_FP_CACHE,
            _LEADERBOARD_CACHE,
            _NOVA_EVAL_CACHE,
            active_foreground_requests,
            wait_for_foreground_idle,
        )
        from app.nova.simulator import summarize_nova_signals

        await wait_for_foreground_idle()
        item = await asyncio.to_thread(self.store.pop_next_queued)
        if item is None:
            return None

        sym = str(item["symbol"])
        tf = str(item["timeframe"])
        cell = f"{sym}|{tf}"
        tf_sec = int(TF_SEC_MAP.get(tf, 900))
        self.current_cell = cell

        try:
            spec = resolve_any_80_instrument(sym)
            bars = await load_training_bars_for_cell(spec, tf, allow_network=allow_network)
            await wait_for_foreground_idle()

            loop = asyncio.get_running_loop()

            def _load_known_baseline_fast_sync(now_w: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                mem_hit = _NOVA_EVAL_CACHE.get((spec.symbol, tf))
                if mem_hit is not None:
                    sigs_m = list(mem_hit.get("persisted_active") or mem_hit.get("persisted_all") or mem_hit.get("all_sigs") or [])
                    if sigs_m:
                        eff_c = int(mem_hit.get("calibration_cutoff_ts") or 0)
                        m_st = measure_cell(sigs_m, eff_c, now_w)
                        return sigs_m, (m_st.get(str(m_st.get("status_basis") or "oos_tum")) or {})

                ro = self.store._ro_conn()
                if ro is not None:
                    try:
                        act_fp = active_slot_fingerprint(spec.symbol, spec.asset_class, tf)
                        rows = ro.execute(
                            """
                            SELECT bar_ts, direction, outcome, realized_r, resolved_ts, is_live_forward, slot_fp,
                                   htf_aligned, mfe_r, mfe_before_sl_r, bars_held
                            FROM nova_signal_ledger
                            WHERE symbol = ? AND timeframe = ? AND outcome IN ('TP_HIT', 'SL_HIT')
                            ORDER BY bar_ts ASC
                            """,
                            (spec.symbol, tf),
                        ).fetchall()
                        scoped = [
                            dict(r)
                            for r in rows
                            if (not act_fp) or (str(r["slot_fp"] or "") == act_fp)
                        ]
                        if scoped:
                            st_sc = summarize_nova_signals(scoped)
                            return scoped, {
                                "count": int(st_sc.get("count") or 0),
                                "win_rate_pct": float(st_sc.get("win_rate_pct") or 0.0),
                                "profit_factor": float(st_sc.get("profit_factor") or 0.0),
                            }
                    except Exception:
                        pass
                    finally:
                        ro.close()

                if _MATRIX_560_CACHE is not None:
                    for c_row in _MATRIX_560_CACHE[1].get("all_cells", ()):
                        if c_row.get("cell") == cell and c_row.get("win_rate_pct") is not None:
                            return [], {
                                "count": int(c_row.get("sample_size") or 0),
                                "win_rate_pct": float(c_row["win_rate_pct"]),
                                "profit_factor": float(c_row.get("profit_factor") or 0.0),
                            }
                return [], {}

            def _eval_and_train_worker() -> tuple[dict[str, Any], int]:
                now_w = time.time()
                latest_b_ts = int(bars[-1]["time"]) if bars else 0
                if active_foreground_requests() > 0:
                    time.sleep(0.05)

                base_sigs, basis_st = _load_known_baseline_fast_sync(now_w)
                # V13.1 Zero-GIL-Starvation: NEVER evaluate 2400+ bars before training when baseline is already known;
                # only run baseline scan when base_signals are strictly absent AND cap strictly to the latest 650 bars!
                if not base_sigs and len(bars) >= 240:
                    if active_foreground_requests() > 0:
                        time.sleep(0.05)
                    scan_bars = bars[-650:] if len(bars) > 650 else bars
                    base_ev = evaluate_nova_series_sync(
                        scan_bars,
                        symbol=spec.symbol,
                        asset_class=spec.asset_class,
                        nova_tf=tf,
                        decimals=spec.decimals,
                        now_ts=now_w,
                    )
                    base_sigs = list(base_ev.get("signals") or [])
                    if not basis_st and base_sigs:
                        m_stats = measure_cell(base_sigs, 0, now_w)
                        basis_st = m_stats.get(str(m_stats.get("status_basis") or "oos_tum")) or {}

                latest_sl_ts = max(
                    (
                        int(s.get("bar_ts") or 0)
                        for s in base_sigs
                        if str(s.get("outcome")) == "SL_HIT" or float(s.get("realized_r", 0.0) or 0.0) <= 0
                    ),
                    default=0,
                )
                res_tr = train_cell_sync(
                    bars,
                    symbol=spec.symbol,
                    asset_class=spec.asset_class,
                    nova_tf=tf,
                    decimals=spec.decimals,
                    base_signals=base_sigs,
                    current_stats=basis_st,
                    time_budget_sec=time_budget_sec,
                )
                apply_training_outcome_sync(spec.symbol, tf, res_tr, now_ts=now_w)
                return res_tr, latest_b_ts, latest_sl_ts

            train_res, latest_bar_ts, trained_sl_ts = await loop.run_in_executor(self._executor, _eval_and_train_worker)
            await wait_for_foreground_idle()
            await asyncio.to_thread(
                self.store.complete_cell_training,
                item,
                train_res,
                latest_bar_ts=latest_bar_ts,
                last_sl_bar_ts=trained_sl_ts,
                tf_sec=tf_sec,
            )
            invalidate_daily_report_cache(clear_warm_snapshot=False)

            tier = str(train_res.get("outcome_tier") or "")
            if tier in (
                "GRADUATED_60_PLUS",
                "SELECTIVE_SNIPER_60_PLUS",
                "STEPPING_STONE_UPGRADE",
                "DEFENSIVE_SELECTIVE_SHIELD",
            ):
                from app.nova.evolution_v10 import clear_effective_lock_cache

                clear_effective_lock_cache()
                _NOVA_EVAL_CACHE.pop((spec.symbol, tf), None)
                _FAST_FP_CACHE.pop((spec.symbol, tf), None)
                _LEADERBOARD_CACHE.clear()
                new_gen = await asyncio.to_thread(self.store.bump_brain_generation, 1)
                try:
                    from app.brain.meta_learner import brain_service

                    if int(getattr(brain_service, "brain_generation", 1)) < new_gen:
                        brain_service.brain_generation = new_gen
                except Exception:
                    pass
            # Refresh warm in-memory daily report snapshot in the background so GET /api/nova/daily-brain-report stays < 5ms
            await asyncio.to_thread(_refresh_warm_daily_report_snapshot_sync, self, persist_db=False)
            return {"cell": cell, **train_res}
        except Exception as exc:
            logger.warning("[V13-REACTIVE] cell %s training error: %s", cell, exc)
            await asyncio.to_thread(
                self.store.complete_cell_training,
                item,
                {
                    "outcome_tier": "KEEP_CURRENT",
                    "failure_code": "CHOP_BREAKOUT_TRAP",
                    "wrong_signal_lesson_tr": "Veri akışı geçici gecikmesi nedeniyle mevcut model korundu.",
                    "action_taken_tr": "Mevcut Hücre Modeli Korundu; Otomatik Yeniden Denenecek",
                    "before_wr_pct": 0.0,
                    "after_wr_pct": 0.0,
                    "delta_wr_pct": 0.0,
                    "before_pf": 0.0,
                    "after_pf": 0.0,
                    "holdout_sample_n": 0,
                },
                latest_bar_ts=0,
                tf_sec=tf_sec,
            )
            return None
        finally:
            self.current_cell = None

    async def run_forever(self) -> None:
        """Supervised 24/7 background loop started in FastAPI lifespan."""
        self.active = True
        self._wake_event = asyncio.Event()
        try:
            from app.nova.daily_accuracy_governor import get_governor_store

            await asyncio.to_thread(get_governor_store()._ensure_v134_shield_migrated_once)
        except Exception:
            pass
        # V13.5.1: quarantine remaining `< 55%` legacy/drifted cells at T + 0.8s BEFORE leaderboard warms at T + 2.5s!
        await asyncio.sleep(0.8)
        try:
            ep_rep = await asyncio.to_thread(self.store.apply_algo_epoch_reset_if_needed_sync)
            logger.info("[V13-REACTIVE] Algo epoch check: %s", ep_rep)
            seed_rep = await asyncio.to_thread(self.seed_560_discomfort_queue_sync, force=bool(ep_rep.get("reset")))
            logger.info("[V13-REACTIVE] Initial 560-cell discomfort seed: %s", seed_rep)
            await asyncio.to_thread(_refresh_warm_daily_report_snapshot_sync, self, persist_db=True)
        except Exception as exc:
            logger.warning("[V13-REACTIVE] Boot seed warning: %s", exc)
        await asyncio.sleep(max(1.0, BOOT_SEED_DELAY_SEC - 0.8))

        last_reseed_ts = time.time()
        last_snapshot_db_ts = time.time()
        while True:
            self.active = True
            try:
                res = await self.train_one_queued_cell_async(allow_network=True)
                now_loop = time.time()
                if now_loop - last_snapshot_db_ts >= SNAPSHOT_UPSERT_INTERVAL_SEC:
                    last_snapshot_db_ts = now_loop
                    await asyncio.to_thread(_refresh_warm_daily_report_snapshot_sync, self, persist_db=True)
                if res is not None:
                    await asyncio.sleep(0.25)
                    continue
                if now_loop - last_reseed_ts >= 1800.0:
                    last_reseed_ts = now_loop
                    await asyncio.to_thread(self.seed_560_discomfort_queue_sync)
                    await asyncio.to_thread(_refresh_warm_daily_report_snapshot_sync, self, persist_db=True)
                self._wake_event.clear()
                try:
                    await asyncio.wait_for(self._wake_event.wait(), timeout=20.0)
                except asyncio.TimeoutError:
                    pass
            except asyncio.CancelledError:
                self.active = False
                raise
            except Exception as exc:
                logger.warning("[V13-REACTIVE] Worker loop warning: %s", exc)
                await asyncio.sleep(2.0)


_REACTIVE_TRAINER: Optional[ReactiveBrainTrainer] = None


def get_reactive_brain_trainer() -> ReactiveBrainTrainer:
    global _REACTIVE_STORE, _REACTIVE_TRAINER
    with _REACTIVE_STORE_LOCK:
        if _REACTIVE_STORE is None:
            _REACTIVE_STORE = ReactiveBrainStore()
        if _REACTIVE_TRAINER is None:
            _REACTIVE_TRAINER = ReactiveBrainTrainer(store=_REACTIVE_STORE)
        return _REACTIVE_TRAINER


def _collect_simulation_daily_digest_readonly_sync(now_ts: float) -> dict[str, Any]:
    """Fast (<5ms) read-only WAL query on `quantum_brain.db` bypassing aiosqlite & default thread-pool queues."""
    fallback = {
        "balance_usd": 100.0,
        "equity_usd": 100.0,
        "net_pnl_24h_usd": 0.0,
        "closed_24h": 0,
        "wins_24h": 0,
        "win_rate_24h_pct": 0.0,
        "open_positions_count": 0,
    }
    try:
        from app.config import settings

        db_p = Path(settings.brain_db_path)
        if not db_p.exists():
            return fallback
        try:
            c = sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True, timeout=1.2, isolation_level=None)
        except Exception:
            c = sqlite3.connect(str(db_p), timeout=1.2, isolation_level=None)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA busy_timeout=1200;")
            has_tbl = c.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='test_workspace_trades'"
            ).fetchone()
            if not has_tbl:
                return fallback
            start_bal = 100.0
            try:
                has_cfg = c.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='test_workspace_config'"
                ).fetchone()
                if has_cfg:
                    r_cfg = c.execute("SELECT payload_json FROM test_workspace_config LIMIT 1").fetchone()
                    if r_cfg and r_cfg[0]:
                        start_bal = float((json.loads(r_cfg[0]) or {}).get("starting_balance_usd") or 100.0)
            except Exception:
                start_bal = 100.0

            closed_rows = c.execute(
                "SELECT realized_pnl, closed_at FROM test_workspace_trades WHERE status = 'CLOSED' ORDER BY closed_at DESC LIMIT 600"
            ).fetchall()
            open_rows = c.execute(
                "SELECT realized_pnl, unrealized_pnl FROM test_workspace_trades WHERE status = 'OPEN' LIMIT 100"
            ).fetchall()
        finally:
            c.close()

        realized_all = sum(float(r["realized_pnl"] or 0.0) for r in closed_rows) + sum(
            float(r["realized_pnl"] or 0.0) for r in open_rows
        )
        unreal_open = sum(float(r["unrealized_pnl"] or 0.0) for r in open_rows)
        balance_usd = round(start_bal + realized_all, 2)
        equity_usd = round(balance_usd + unreal_open, 2)

        cut_24h = now_ts - 86400.0
        closed_24h_pnls: list[float] = []
        for r in closed_rows:
            c_iso = str(r["closed_at"] or "")
            if not c_iso:
                continue
            try:
                c_ts = datetime.fromisoformat(c_iso.replace("Z", "+00:00")).timestamp()
            except Exception:
                c_ts = 0.0
            if c_ts >= cut_24h:
                closed_24h_pnls.append(float(r["realized_pnl"] or 0.0))

        net_24h = round(sum(closed_24h_pnls), 2)
        wins_24h = sum(1 for p in closed_24h_pnls if p > 0)
        n_24h = len(closed_24h_pnls)
        wr_24h = round(100.0 * wins_24h / n_24h, 1) if n_24h > 0 else 0.0
        return {
            "balance_usd": balance_usd,
            "equity_usd": equity_usd,
            "net_pnl_24h_usd": net_24h,
            "closed_24h": n_24h,
            "wins_24h": wins_24h,
            "win_rate_24h_pct": wr_24h,
            "open_positions_count": len(open_rows),
        }
    except Exception:
        return fallback


def _build_executive_summary_tr(
    *,
    report_date_tsi: str,
    trainer_status: dict[str, Any],
    matrix_summary: dict[str, Any],
    interventions: Sequence[dict[str, Any]],
    sim_digest: dict[str, Any],
) -> str:
    ge60 = int(matrix_summary.get("ge_60_count") or 0)
    ge70 = int(matrix_summary.get("ge_70_count") or 0)
    conf_n = int(matrix_summary.get("confident_cells") or 0)
    avg_wr = float(matrix_summary.get("avg_win_rate_pct") or 0.0)
    trained_24 = int(trainer_status.get("cells_trained_24h") or 0)
    prom_24 = int(trainer_status.get("promotions_24h") or 0)
    grad_24 = int(trainer_status.get("graduated_60_plus_24h") or 0)
    step_24 = int(trainer_status.get("stepping_stones_24h") or 0)
    sh_24 = int(trainer_status.get("shields_activated_24h") or 0)
    q_depth = int(trainer_status.get("queue_depth") or 0)

    s1 = (
        f"{report_date_tsi} (TSİ) itibarıyla 80 parite × 7 zaman dilimi (560 hücre) matrisinde yeterli örnekleme ulaşan "
        f"{conf_n} hücrenin {ge60} tanesi %60+ hedef bandında ({ge70} hücre %70+ üstün isabet), genel ortalama doğruluk ise %{avg_wr:.1f} seviyesindedir."
    )
    s2 = (
        f"Son 24 saatte Quantum AI Öz-Eğitim Beyni rahatsızlık duyduğu {trained_24} hücreyi derin geçmiş ve sıfır-sızıntılı kör testle yeniden eğitti; "
        f"toplam {prom_24} yeni algoritma terfisi ({grad_24} doğrudan %60+ mezuniyet, {step_24} kayıp durdurucu ara sıçrama) ve {sh_24} seçici koruma kalkanı devreye alındı."
    )

    best_jumps = [
        iv
        for iv in interventions
        if str(iv.get("outcome_tier")) in ("GRADUATED_60_PLUS", "SELECTIVE_SNIPER_60_PLUS", "STEPPING_STONE_UPGRADE")
        and float(iv.get("delta_wr_pct") or 0.0) > 0
    ]
    best_jumps.sort(key=lambda iv: -float(iv.get("delta_wr_pct") or 0.0))
    if best_jumps:
        top_j = best_jumps[0]
        s3 = (
            f"Günün en yüksek doğruluk sıçraması {top_j['symbol']} ({top_j['timeframe']}) hücresinde gerçekleşerek "
            f"%{float(top_j['before_wr_pct']):.1f} seviyesinden %{float(top_j['after_wr_pct']):.1f} (PF {float(top_j['after_pf']):.2f}) düzeyine ulaştı."
        )
    else:
        s3 = "Sağlıklı kazanan hücreler koruma kilidi altında tutulurken, düşük isabetli hücrelerde yüksek seçicilik filtreleri aktif olarak nöbettedir."

    if interventions:
        lessons = [str(iv.get("wrong_signal_lesson_tr") or "") for iv in interventions if iv.get("wrong_signal_lesson_tr")]
        top_lesson = max(set(lessons), key=lessons.count) if lessons else ""
        s4 = f"En sık düzeltilen yanlış sinyal davranışı: {top_lesson}" if top_lesson else ""
    else:
        s4 = ""

    pnl_24 = float(sim_digest.get("net_pnl_24h_usd") or 0.0)
    cl_24 = int(sim_digest.get("closed_24h") or 0)
    wr_sim = float(sim_digest.get("win_rate_24h_pct") or 0.0)
    eq_sim = float(sim_digest.get("equity_usd") or 100.0)
    pnl_sign = "+" if pnl_24 > 0 else ""
    s5 = (
        f"Şu anda arka plan öz-eğitim kuyruğunda {q_depth} hücre sırada beklemekte olup, canlı kağıt simülasyon kasası "
        f"${eq_sim:.2f} özsermaye (son 24 saat: {pnl_sign}${pnl_24:.2f}, {cl_24} kapanan işlem, %{wr_sim:.1f} isabet) ile çalışmaktadır."
    )
    return " ".join(part for part in (s1, s2, s3, s4, s5) if part)


def _assemble_daily_brain_report_readonly_sync(
    trainer: ReactiveBrainTrainer,
    *,
    rep_date: str,
    clamped_days: int,
    now_ts: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    100% read-only assembly of `(admin_payload, public_redacted_payload)` using zero-lock `_ro_conn()` calls ONLY.
    Never performs any SQLite write (`0` `upsert_daily_snapshot`, `0` `PRAGMA journal_mode=WAL`, `0` `self._lock`).
    """
    from app.auth.redaction import sanitize_daily_brain_report_for_public

    import os as _os
    import sys as _sys

    store = trainer.store
    ml_mod = _sys.modules.get("app.brain.meta_learner")
    bs_obj = getattr(ml_mod, "brain_service", None) if ml_mod is not None else None
    base_gen = int(getattr(bs_obj, "brain_generation", 1)) if bs_obj is not None else 1
    main_mod = _sys.modules.get("app.main")
    rel_sha = str(
        getattr(main_mod, "RELEASE_SHA", None)
        or (_os.getenv("RAILWAY_GIT_COMMIT_SHA") or _os.getenv("GIT_COMMIT_SHA") or "live")[:7]
    )

    brain_gen = max(base_gen, store.brain_generation(base_gen))
    q_depth = store.total_queued_including_scheduled()
    st_24 = store.stats_24h(now_ts)
    interventions = store.events_for_date(rep_date, limit=60)
    hist_days = store.history_days(clamped_days)
    matrix_pack = collect_560_matrix_cell_states_sync()
    sim_digest = _collect_simulation_daily_digest_readonly_sync(now_ts)
    matrix_summary = matrix_pack["matrix_560_summary"]

    t_tsi = format_tsi_date(now_ts)
    if not hist_days and rep_date == t_tsi:
        hist_days = [
            {
                "date_tsi": t_tsi,
                "total_ge_60_cells": int(matrix_summary.get("ge_60_count") or 0),
                "cells_trained": int(st_24.get("cells_trained_24h") or 0),
                "promotions": int(st_24.get("promotions_24h") or 0),
                "avg_wr_pct": round(float(matrix_summary.get("avg_win_rate_pct") or 0.0), 1),
                "sim_net_pnl_usd": round(float(sim_digest.get("net_pnl_24h_usd") or 0.0), 2),
            }
        ]

    trainer_live_status = {
        "active": bool(trainer.active),
        "queue_depth": int(q_depth),
        "current_cell": trainer.current_cell,
        **st_24,
    }
    exec_summary = _build_executive_summary_tr(
        report_date_tsi=rep_date,
        trainer_status=trainer_live_status,
        matrix_summary=matrix_summary,
        interventions=interventions,
        sim_digest=sim_digest,
    )

    admin_payload: dict[str, Any] = {
        "ok": True,
        "generated_at_tsi": format_tsi_iso(now_ts),
        "report_date_tsi": rep_date,
        "release_sha": rel_sha,
        "brain_generation": int(brain_gen),
        "trainer_live_status": trainer_live_status,
        "matrix_560_summary": matrix_summary,
        "today_interventions": interventions,
        "simulation_daily_digest": sim_digest,
        "executive_summary_tr": exec_summary,
        "history_days": hist_days,
    }
    public_payload = sanitize_daily_brain_report_for_public(admin_payload)
    return admin_payload, public_payload


def _refresh_warm_daily_report_snapshot_sync(
    trainer: Optional[ReactiveBrainTrainer] = None,
    *,
    persist_db: bool = False,
) -> None:
    """
    Background helper invoked by `ReactiveBrainTrainer` after cell training and every 5 minutes:
      1. Rebuilds the warm `_LATEST_DAILY_REPORT_SNAPSHOT` in memory so `GET /api/nova/daily-brain-report` serves in < 1ms.
      2. When `persist_db=True` (background worker ONLY, never inside `GET`!), upserts today's row into `nova_daily_brain_snapshots`.
    """
    tr = trainer or get_reactive_brain_trainer()
    now_ts = time.time()
    today_tsi = format_tsi_date(now_ts)
    if persist_db:
        try:
            mp = collect_560_matrix_cell_states_sync(use_cache=False)
            ms = mp["matrix_560_summary"]
            sd = _collect_simulation_daily_digest_readonly_sync(now_ts)
            tr.store.upsert_daily_snapshot(
                today_tsi,
                total_ge_60_cells=int(ms.get("ge_60_count") or 0),
                total_ge_70_cells=int(ms.get("ge_70_count") or 0),
                avg_wr_pct=float(ms.get("avg_win_rate_pct") or 0.0),
                sim_net_pnl_usd=float(sd.get("net_pnl_24h_usd") or 0.0),
                matrix_summary=ms,
                now_ts=now_ts,
            )
        except Exception as exc:
            logger.debug("[V13-REACTIVE] background snapshot upsert warning: %s", exc)

    admin_p, pub_p = _assemble_daily_brain_report_readonly_sync(
        tr, rep_date=today_tsi, clamped_days=30, now_ts=now_ts
    )
    _LATEST_DAILY_REPORT_SNAPSHOT[(today_tsi, True)] = (now_ts, admin_p)
    _LATEST_DAILY_REPORT_SNAPSHOT[(today_tsi, False)] = (now_ts, pub_p)
    _LAST_GOOD_REPORT_SNAPSHOT[True] = admin_p
    _LAST_GOOD_REPORT_SNAPSHOT[False] = pub_p


def _decorate_live_report_copy(base_payload: dict[str, Any], trainer: ReactiveBrainTrainer, clamped_days: int, now_ts: float) -> dict[str, Any]:
    out = dict(base_payload)
    out["generated_at_tsi"] = format_tsi_iso(now_ts)
    st_live = dict(out.get("trainer_live_status") or {})
    st_live["active"] = bool(trainer.active)
    st_live["current_cell"] = trainer.current_cell
    out["trainer_live_status"] = st_live
    hd = list(out.get("history_days") or [])
    if len(hd) > clamped_days:
        out["history_days"] = hd[:clamped_days]
    return out


async def build_daily_brain_report_async(
    *,
    date_tsi: Optional[str] = None,
    days: int = 7,
    is_admin: bool = False,
) -> dict[str, Any]:
    """
    100% read-only, `< 25ms` `GET /api/nova/daily-brain-report` builder (accessible to guests, members, and AI
    assistants without 403). Uses `_LATEST_DAILY_REPORT_SNAPSHOT` when warm and zero-lock `_ro_conn()` on cold reads.
    """
    now_ts = time.time()
    rep_date = str(date_tsi).strip() if (date_tsi and len(str(date_tsi).strip()) == 10) else format_tsi_date(now_ts)
    clamped_days = max(1, min(30, int(days or 7)))

    trainer = get_reactive_brain_trainer()
    warm_hit = _LATEST_DAILY_REPORT_SNAPSHOT.get((rep_date, bool(is_admin)))
    if warm_hit is not None:
        snap_ts, snap_payload = warm_hit
        if (now_ts - snap_ts) > 15.0:
            try:
                _DAILY_REPORT_EXECUTOR.submit(_refresh_warm_daily_report_snapshot_sync, trainer)
            except Exception:
                pass
        if (now_ts - snap_ts) < 600.0:
            return _decorate_live_report_copy(snap_payload, trainer, clamped_days, now_ts)

    last_good = _LAST_GOOD_REPORT_SNAPSHOT.get(bool(is_admin))
    if last_good is not None and rep_date == format_tsi_date(now_ts):
        try:
            _DAILY_REPORT_EXECUTOR.submit(_refresh_warm_daily_report_snapshot_sync, trainer)
        except Exception:
            pass
        return _decorate_live_report_copy(last_good, trainer, clamped_days, now_ts)

    cache_key = (rep_date, clamped_days, bool(is_admin))
    hit = _DAILY_REPORT_MEM_CACHE.get(cache_key)
    if hit is not None and (now_ts - hit[0]) < 15.0:
        return _decorate_live_report_copy(hit[1], trainer, clamped_days, now_ts)

    import app.nova.router as _nova_rt

    _nova_rt._ACTIVE_FOREGROUND_REQUESTS += 1
    try:
        loop = asyncio.get_running_loop()
        admin_p, pub_p = await loop.run_in_executor(
            _DAILY_REPORT_EXECUTOR,
            lambda: _assemble_daily_brain_report_readonly_sync(
                trainer, rep_date=rep_date, clamped_days=max(clamped_days, 14), now_ts=now_ts
            ),
        )
    finally:
        _nova_rt._ACTIVE_FOREGROUND_REQUESTS = max(0, _nova_rt._ACTIVE_FOREGROUND_REQUESTS - 1)

    if rep_date == format_tsi_date(now_ts):
        _LATEST_DAILY_REPORT_SNAPSHOT[(rep_date, True)] = (now_ts, admin_p)
        _LATEST_DAILY_REPORT_SNAPSHOT[(rep_date, False)] = (now_ts, pub_p)
    _LAST_GOOD_REPORT_SNAPSHOT[True] = admin_p
    _LAST_GOOD_REPORT_SNAPSHOT[False] = pub_p

    chosen = admin_p if is_admin else pub_p
    if len(_DAILY_REPORT_MEM_CACHE) > 24:
        _DAILY_REPORT_MEM_CACHE.clear()
    _DAILY_REPORT_MEM_CACHE[cache_key] = (now_ts, chosen)
    return _decorate_live_report_copy(chosen, trainer, clamped_days, now_ts)
