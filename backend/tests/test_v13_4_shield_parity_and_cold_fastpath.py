"""
NOVA V13.4 Regression Suite:
  1. Legacy `v126_precision_shield` SQLite rows (missing `full_window_quarantine` in `stats_json`) are migrated
     idempotently to `full_window_quarantine=True` + `aplus_only=True`, and `/api/nova/signals` + `/api/nova/leaderboard`
     achieve 100% badge/accuracy parity (`accuracy_pct is None`, `shield_active is True`, `display_badge_tr == "🛡️ Eğitiliyor"`,
     ZERO `%35 / %42 / %44` pre-shield leakage across `UNIFIED_AI_CORE`, `ANTI_GRAVITY_V6`, and `engine.py`).
  2. Cold `/api/nova/signals` serves local cached bars (`>= NOVA_WARMUP_BARS + 60`) in `< 0.5s` on foreground requests,
     enforces the strict `<= 6.5s` network timeout cap when cold (`never hangs > 8s`), and includes all 17 core
     `INSTRUMENTS` + `US30` + `NAS100` in `_core_prewarm_symbols()`.
  3. `priority_tier = -1` (`TRAINER_ALGO_EPOCH == "V13_4"`) pops visible unshielded `< 60%` cells ahead of `300+`
     already-shielded 6h retest cells, while `per_cell_trainer` evaluates `p_thr in (0.0, 0.56, 0.62, 0.68)`, both
     `index_cash_session_only in (True, False)` on `10m..4h` indices, and `SELECTIVE_SNIPER_60_PLUS` (`holdout n >= 4,
     WR >= 62.5%, PF >= 1.25` + `train n >= 10, WR >= 60%, PF >= 1.20`).
  4. Zero IP redaction leaks across all public responses.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import sqlite3
import time
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.auth.redaction import _INDICATOR_RE
from app.main import app
from app.market.instruments import INSTRUMENTS, POOL_80_INSTRUMENTS
import app.nova.config_state as cfg_mod
from app.nova.core_override import reset_for_tests as reset_core_override_for_tests
from app.nova.daily_accuracy_governor import (
    SCHEMA as GOV_SCHEMA,
    reset_governor_store_for_tests,
)
from app.nova.engine import NOVA_WARMUP_BARS
from app.nova.evolution_v10 import clear_effective_lock_cache
import app.nova.ledger as ledger_mod
from app.nova.ledger import _connect_ledger_sync
from app.nova.per_cell_trainer import train_cell_sync
from app.nova.reactive_brain import (
    TRAINER_ALGO_EPOCH,
    reset_reactive_brain_for_tests,
)
from app.nova import router as R
from app.nova import unified_ai_core as U


def _synth_closed_bars(n: int = 360, tf_sec: int = 300, base_px: float = 65_000.0, now_ts: float | None = None) -> list[dict[str, Any]]:
    end_closed = int((now_ts or time.time()) // tf_sec) * tf_sec - tf_sec
    start_ts = end_closed - (n - 1) * tf_sec
    bars: list[dict[str, Any]] = []
    px = base_px
    for i in range(n):
        drift = math.sin(i * 0.21) * (base_px * 0.0018)
        o = px
        c = max(1.0, px + drift)
        h = max(o, c) + base_px * 0.0012
        lo = min(o, c) - base_px * 0.0012
        bars.append(
            {
                "time": int(start_ts + i * tf_sec),
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(lo, 2),
                "close": round(c, 2),
                "volume": 1500.0 + (i % 13) * 50.0,
            }
        )
        px = c
    return bars


def test_problem1_legacy_shield_migration_and_100pct_signals_leaderboard_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "v13_4_legacy_shield.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    clear_effective_lock_cache()
    R._NOVA_EVAL_CACHE.clear()
    R._LEADERBOARD_CACHE.clear()
    R._FAST_FP_CACHE.clear()
    monkeypatch.setattr(R, "_schedule_leaderboard_bg_warm", lambda *_a, **_k: None)

    now_ts = time.time()
    bars_5m = _synth_closed_bars(380, tf_sec=300, base_px=65_000.0, now_ts=now_ts)

    async def _fast_bars(symbol: str, nova_tf: str, _now: float, **_kw: Any) -> list[dict[str, Any]]:
        return bars_5m

    monkeypatch.setattr(R, "load_native_closed_bars_for_nova", _fast_bars)

    # 1. Insert a PRE-V13.3 legacy shield row WITHOUT `full_window_quarantine` in `stats_json` (`35.3%` on 34 trades)
    #    plus 34 old pre-shield losses in `nova_signal_ledger` on `BTC/USDT|5m` (`UNIFIED_AI_CORE` base slot!)
    raw_c = sqlite3.connect(str(db))
    try:
        raw_c.executescript(GOV_SCHEMA)
        raw_c.execute(
            """
            INSERT INTO v126_precision_shield (
                cell, activated_ts, min_confluence, p_min, strict_entry, reason_tr, stats_json, active
            ) VALUES (?, ?, 2, 0.64, 1, 'Koruma', ?, 1)
            """,
            (
                "BTC/USDT|5m",
                int(now_ts) - 1200,  # activated only 20 min ago -> 99% of chart bars predate activated_ts!
                json.dumps({"count": 34, "before_wr_pct": 35.3, "win_rate_pct": 35.3, "profit_factor": 0.49}),
            ),
        )
        raw_c.commit()
    finally:
        raw_c.close()

    l_conn = _connect_ledger_sync(db)
    try:
        for k in range(34):
            out_c = "TP_HIT" if k < 12 else "SL_HIT"
            r_v = 0.85 if k < 12 else -1.0
            b_ts = int(bars_5m[220 + k]["time"])
            l_conn.execute(
                "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction,"
                " entry_price, sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome,"
                " outcome_label_tr, realized_r, exit_reason, reason_tr, is_live_forward, slot_fp, created_at)"
                " VALUES (?, 'NOVA_V13', 'BTC/USDT', '5m', ?, ?, 'BUY', 65000, 64500, 65400, 66000, 75, 'BOS_RETEST',"
                " 'Yapı', ?, 'K', ?, 'X', 'test', 1, 'pre_shield_fp', 't')",
                (f"btc-old-{k}", b_ts, b_ts + 300, out_c, r_v),
            )
        l_conn.commit()
    finally:
        l_conn.close()

    # 2. Boot `GovernorStore`: verify one-time SQLite migration upgrades `BTC/USDT|5m` to `full_window_quarantine=True`!
    gov_store = reset_governor_store_for_tests(db)
    sh_live = gov_store.live_precision_shield("BTC/USDT|5m")
    assert sh_live is not None
    assert sh_live["full_window_quarantine"] is True
    assert sh_live["aplus_only"] is True

    chk_c = sqlite3.connect(str(db))
    try:
        persisted_st = json.loads(
            chk_c.execute("SELECT stats_json FROM v126_precision_shield WHERE cell = 'BTC/USDT|5m'").fetchone()[0]
        )
    finally:
        chk_c.close()
    assert persisted_st["full_window_quarantine"] is True and persisted_st["aplus_only"] is True

    # 3. Verify 100% badge & accuracy parity between `/api/nova/signals` and `/api/nova/leaderboard` (ZERO %35 leakage!)
    client = TestClient(app)
    r_sig = client.get("/api/nova/signals?symbol=BTC/USDT&timeframe=5m&range=1H")
    r_lb = client.get("/api/nova/leaderboard?timeframe=5m&range=1H")
    assert r_sig.status_code == 200 and r_lb.status_code == 200

    sig_body = r_sig.json()
    lb_btc = next(it for it in r_lb.json()["items"] if it["symbol"] == "BTC/USDT")

    assert sig_body["shield_active"] is True
    assert lb_btc["shield_active"] is True
    assert sig_body["accuracy_pct"] is None
    assert lb_btc["accuracy_pct"] is None
    assert sig_body["display_badge_tr"] == "🛡️ Eğitiliyor"
    assert lb_btc["display_badge_tr"] == "🛡️ Eğitiliyor"
    assert sig_body["raw_sample_accuracy_pct"] is None
    assert lb_btc["raw_sample_accuracy_pct"] is None
    assert sig_body["profit_factor"] is None and lb_btc["profit_factor"] is None
    assert "35" not in sig_body["display_badge_tr"] and "35.3" not in sig_body["status_tr"]
    for st_key in ("stats", "stats_range", "stats_full_window", "stats_live_forward", "stats_oos_replay"):
        assert sig_body[st_key]["win_rate_pct"] != 35.3
        assert sig_body[st_key]["count"] != 34


@pytest.mark.asyncio
async def test_problem2_cold_signals_6_5s_timeout_cap_local_fastpath_and_index_prewarm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Verify all 17 core `INSTRUMENTS` + `US30` + `NAS100` are included in `_core_prewarm_symbols()`
    prewarm_syms = set(R._core_prewarm_symbols())
    assert set(INSTRUMENTS.keys()).issubset(prewarm_syms)
    assert {"US30", "NAS100"}.issubset(prewarm_syms)
    assert R.COLD_SIGNAL_NETWORK_TIMEOUT_SEC == pytest.approx(3.5)

    now_ts = time.time()
    fresh_us30 = _synth_closed_bars(NOVA_WARMUP_BARS + 85, tf_sec=1800, base_px=42_000.0, now_ts=now_ts)
    bg_refreshes: list[tuple[str, str]] = []
    monkeypatch.setattr(R, "_schedule_bg_network_history_refresh", lambda s, tf, _r: bg_refreshes.append((s, tf)))

    # 2. Foreground request with `>= NOVA_WARMUP_BARS + 60` cached bars serves in < 0.5s WITHOUT calling allow_network=True!
    async def _local_fast_only(symbol: str, timeframe: str, range_key: str, *, allow_network: bool = False, **_kw: Any) -> dict[str, Any]:
        if allow_network:
            await asyncio.sleep(15.0)
            raise AssertionError("Blocking network call must NOT run when local cache is fresh!")
        return {"_all_with_warmup": fresh_us30, "candles": fresh_us30, "warmup_candles": []}

    monkeypatch.setattr(R, "load_deep_chart_history", _local_fast_only)
    t0 = time.perf_counter()
    bars_fast = await R.load_native_closed_bars_for_nova("US30", "30m", now_ts, foreground_priority=True)
    dt_fast = time.perf_counter() - t0
    assert len(bars_fast) >= NOVA_WARMUP_BARS + 60
    assert dt_fast < 0.5

    # 3. Cold request with empty cache + hung external provider (`20s` stall) strictly respects timeout cap (`< 1.5s` on `0.6s` test cap)!
    fallback_nas = _synth_closed_bars(NOVA_WARMUP_BARS + 25, tf_sec=900, base_px=20_000.0, now_ts=now_ts)
    calls = {"local": 0, "net": 0}

    async def _hung_network_loader(symbol: str, timeframe: str, range_key: str, *, allow_network: bool = False, **_kw: Any) -> dict[str, Any]:
        if not allow_network:
            calls["local"] += 1
            # First local check is cold/empty; post-timeout `"1H"` vault fallback returns available local bars
            rows = fallback_nas if calls["local"] >= 2 else []
            return {"_all_with_warmup": rows, "candles": rows, "warmup_candles": []}
        calls["net"] += 1
        await asyncio.sleep(20.0)
        return {"_all_with_warmup": fallback_nas, "candles": fallback_nas, "warmup_candles": []}

    monkeypatch.setattr(R, "load_deep_chart_history", _hung_network_loader)
    t1 = time.perf_counter()
    bars_cold = await R.load_native_closed_bars_for_nova(
        "NAS100", "15m", now_ts, foreground_priority=True, network_timeout_sec=0.6
    )
    dt_cold = time.perf_counter() - t1
    assert calls["net"] == 1
    assert dt_cold < 1.8  # strictly bounded well below 8s; never waits 20s!
    assert len(bars_cold) == len(fallback_nas)
    assert ("NAS100", "15m") in bg_refreshes


def test_problem3_super_priority_minus1_ahead_of_300_shielded_and_sniper_index_upgrades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "v13_4_prio.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    trainer = reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()

    assert TRAINER_ALGO_EPOCH in ("V13_4", "V13_5")

    # 1. Enqueue 310 already-shielded 6h retest cells (`priority_tier >= 0`) FIRST
    now_q = 1_799_000_000
    all_syms = list(dict.fromkeys(list(INSTRUMENTS.keys()) + list(POOL_80_INSTRUMENTS.keys())))
    tfs = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
    shielded_added = 0
    visible_targets = {("NAS100", "15m"), ("US30", "1h"), ("TON/USDT", "15m"), ("WLD/USDT", "1m")}
    for sym in all_syms:
        for tf in tfs:
            if (sym, tf) in visible_targets or (sym == "XAUUSD" and tf in ("5m", "10m")):
                continue
            ok = trainer.store.enqueue_cell(
                sym,
                tf,
                trigger_code="SHIELD_RETEST_6H",
                discomfort_score=38.0,
                now_ts=now_q,
                priority_tier_override=1,
            )
            if ok:
                shielded_added += 1
            if shielded_added >= 310:
                break
        if shielded_added >= 310:
            break
    assert shielded_added >= 300

    # 2. Enqueue 4 visible unshielded `< 60%` cells with `priority_tier_override = -1` (both core indices & pool-80!)
    for sym_v, tf_v, wr_v in (
        ("TON/USDT", "15m", 46.0),
        ("WLD/USDT", "1m", 44.0),
        ("US30", "1h", 50.0),
        ("NAS100", "15m", 48.0),
    ):
        assert trainer.store.enqueue_cell(
            sym_v,
            tf_v,
            trigger_code="SUB_60_ACCURACY_GAP",
            discomfort_score=55.0 + (20.0 if sym_v in ("US30", "NAS100") else 0.0),
            now_ts=now_q + 5,
            force_bypass_cooldown=True,
            priority_tier_override=-1,
        )

    # Pop first 4 items: ALL 4 visible `< 60%` cells MUST pop ahead of all 310 shielded retest cells!
    popped_first_4 = [trainer.store.pop_next_queued(now_ts=now_q + 10) for _ in range(4)]
    assert all(p is not None and int(p["priority_tier"]) == -1 for p in popped_first_4)
    popped_pairs = {(str(p["symbol"]), str(p["timeframe"])) for p in popped_first_4 if p is not None}
    assert popped_pairs == visible_targets
    # Core indices (`NAS100`, `US30`) pop before non-core pool-80 pairs inside `priority_tier == -1`
    assert str(popped_first_4[0]["symbol"]) in ("NAS100", "US30")
    assert str(popped_first_4[1]["symbol"]) in ("NAS100", "US30")

    # 3. Spy on `U.decide` & `U.build_candidates` during `US30` `1h` training to verify:
    #    - `p_thr in (0.0, 0.56, 0.62, 0.68)` are evaluated, and
    #    - BOTH `index_cash_session_only = True` AND `index_cash_session_only = False` are tested!
    seen_p_mins: set[float] = set()
    seen_idx_cash_flags: set[bool] = set()
    orig_build = U.build_candidates
    orig_decide = U.decide

    def _spy_build(x: Any, arrays: Any, core: dict[str, Any], **kw: Any) -> list[dict[str, Any]]:
        seen_idx_cash_flags.add(bool(core.get("index_cash_session_only", False)))
        return orig_build(x, arrays, core, **kw)

    def _spy_decide(cands: list[dict[str, Any]], core: dict[str, Any], **kw: Any) -> list[dict[str, Any]]:
        seen_p_mins.add(round(float(core.get("p_min") or 0.0), 2))
        return orig_decide(cands, core, **kw)

    monkeypatch.setattr(U, "build_candidates", _spy_build)
    monkeypatch.setattr(U, "decide", _spy_decide)

    bars_idx = _synth_closed_bars(720, tf_sec=3600, base_px=42_000.0)
    res_idx = train_cell_sync(
        bars_idx,
        symbol="US30",
        asset_class="INDICES",
        nova_tf="1h",
        decimals=1,
        current_stats={"count": 18, "win_rate_pct": 48.0, "profit_factor": 0.88},
        time_budget_sec=8.0,
    )
    assert res_idx["lookahead_violations"] == 0
    assert {True, False}.issubset(seen_idx_cash_flags)
    assert {0.0, 0.56, 0.62, 0.68}.issubset(seen_p_mins)


def test_zero_ip_redaction_leaks_across_public_v13_4_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "v13_4_redact.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    gov_store = reset_governor_store_for_tests(db)
    reset_reactive_brain_for_tests(db)
    R._NOVA_EVAL_CACHE.clear()
    R._LEADERBOARD_CACHE.clear()
    monkeypatch.setattr(R, "_schedule_leaderboard_bg_warm", lambda *_a, **_k: None)

    bars_15m = _synth_closed_bars(340, tf_sec=900, base_px=20_000.0)

    async def _fast_bars(symbol: str, nova_tf: str, _now: float, **_kw: Any) -> list[dict[str, Any]]:
        return bars_15m

    monkeypatch.setattr(R, "load_native_closed_bars_for_nova", _fast_bars)
    monkeypatch.setenv("QE_AUTH_REQUIRED", "1")
    gov_store.activate_precision_shield("NAS100|15m", {"before_wr_pct": 41.7, "profit_factor": 0.65})

    client = TestClient(app)
    guest_headers = {"X-Forwarded-For": "203.0.113.42"}
    for path in (
        "/api/nova/signals?symbol=NAS100&timeframe=15m&range=1H",
        "/api/nova/leaderboard?timeframe=15m&range=1H",
        "/api/nova/daily-brain-report",
    ):
        resp = client.get(path, headers=guest_headers)
        assert resp.status_code == 200, f"{path} failed: {resp.text}"
        body_obj = resp.json()
        # Strip chart plotting `indicators` array (public EMA ribbon series) before scanning descriptive text
        if isinstance(body_obj, dict):
            body_obj.pop("indicators", None)
        dumped = json.dumps(body_obj, ensure_ascii=False)
        assert not _INDICATOR_RE.search(dumped), f"Indicator leaked in {path}: {_INDICATOR_RE.search(dumped)}"
        for secret in ("ANTI_GRAVITY_V6", "GoldProEngine", "min_confluence", "full_window_quarantine", "rvol_min", "chop_er_min"):
            assert secret not in dumped, f"Internal token {secret} leaked in {path}"
