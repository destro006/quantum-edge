"""
NOVA V13.5 Regression Suite:
  1. `POOL_80_INSTRUMENTS` + `SYMBOL_ALIASES` resolution (`GER40 -> DE40`, `US500 -> SPX500`, `FTSE -> UK100`,
     `PEPE/USDT`, `WTI`, etc.) across `/api/nova/signals`, `/api/nova/signals/bundle`, `/api/nova/multi-tf`,
     `/api/nova/self-healing/series`, and `/api/market/history`; unknown symbols return `404` (never `500 KeyError`)
     and leave `/api/health` `last_500_error is None`.
  2. Cold `/api/nova/signals` returns in `< 4.5s` (`3.5s` primary fetch cap), derives `htf_bars` causally via
     `_resample_completed_htf_bars` (`0` second network round-trip for `parent_tf`), and skips synthetic prefix
     generation (`skip_synthetic_prefix=True`).
  3. `DOGE/USDT|4h` anti-relock + strict `active_fp` filtering across BOTH `is_live_forward == 1` and
     `is_live_forward == 0` ghost replay rows (0 `0.0%` leakage; chart & leaderboard match `66.7%`!), plus immediate
     `full_window_quarantine` shield + `priority_tier = -1` queuing for remaining unshielded `< 55.0%` legacy cells.
  4. Permanent Multi-Agent architecture files exist and all public endpoints under `QE_AUTH_REQUIRED=1` leak `0` IP tokens.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.auth.redaction import _INDICATOR_RE
from app.main import app
import app.main as main_mod
from app.market.instruments import resolve_any_80_instrument
import app.nova.config_state as cfg_mod
from app.nova.core_override import (
    apply_core_override,
    is_override_locked,
    reset_for_tests as reset_core_override_for_tests,
)
from app.nova.daily_accuracy_governor import reset_governor_store_for_tests
from app.nova.engine import NOVA_WARMUP_BARS
from app.nova.evolution_v10 import clear_effective_lock_cache
import app.nova.ledger as ledger_mod
from app.nova.ledger import _connect_ledger_sync, active_slot_fingerprint
from app.nova.reactive_brain import TRAINER_ALGO_EPOCH, reset_reactive_brain_for_tests
from app.nova import router as R


def _synth_closed_bars(
    n: int = 380, tf_sec: int = 900, base_px: float = 18_500.0, now_ts: float | None = None
) -> list[dict[str, Any]]:
    end_closed = int((now_ts or time.time()) // tf_sec) * tf_sec - tf_sec
    start_ts = end_closed - (n - 1) * tf_sec
    bars: list[dict[str, Any]] = []
    px = base_px
    for i in range(n):
        drift = math.sin(i * 0.21) * (base_px * 0.0022)
        o = px
        c = max(0.00001, px + drift)
        h = max(o, c) + base_px * 0.0014
        lo = min(o, c) - base_px * 0.0014
        bars.append(
            {
                "time": int(start_ts + i * tf_sec),
                "open": round(o, 6),
                "high": round(h, 6),
                "low": round(lo, 6),
                "close": round(c, 6),
                "volume": 1200.0 + (i % 11) * 40.0,
            }
        )
        px = c
    return bars


def test_1_pool80_alias_resolution_zero_500_keyerror_and_clean_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "v13_5_pool80.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    clear_effective_lock_cache()
    R._NOVA_EVAL_CACHE.clear()
    R._LEADERBOARD_CACHE.clear()
    monkeypatch.setattr(R, "_schedule_leaderboard_bg_warm", lambda *_a, **_k: None)
    monkeypatch.setattr(R, "_schedule_sibling_timeframes_warm", lambda *_a, **_k: None)
    monkeypatch.setattr(main_mod, "_LAST_500_ERROR", None)

    assert resolve_any_80_instrument("GER40").symbol == "DE40"
    assert resolve_any_80_instrument("US500").symbol == "SPX500"
    assert resolve_any_80_instrument("FTSE").symbol == "UK100"
    assert resolve_any_80_instrument("1000PEPEUSDT").symbol == "PEPE/USDT"
    assert resolve_any_80_instrument("USOIL").symbol == "WTI"

    now_ts = time.time()
    async def _mock_bars(symbol: str, nova_tf: str, _now: float, **_kw: Any) -> list[dict[str, Any]]:
        tf_s = {"1m": 60, "5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}.get(nova_tf, 900)
        return _synth_closed_bars(320, tf_sec=tf_s, base_px=18_000.0 if symbol == "DE40" else 1.0, now_ts=now_ts)

    monkeypatch.setattr(R, "load_native_closed_bars_for_nova", _mock_bars)

    client = TestClient(app)
    for sym, tf in (("GER40", "15m"), ("DE40", "15m"), ("SPX500", "30m"), ("UK100", "1h"), ("PEPE/USDT", "15m"), ("WTI", "1h")):
        r = client.get(f"/api/nova/signals?symbol={sym}&timeframe={tf}&range=1H")
        assert r.status_code == 200, f"{sym}|{tf} failed: {r.text}"
        r_sh = client.get(f"/api/nova/self-healing/series?symbol={sym}&timeframe={tf}")
        assert r_sh.status_code == 200, f"self-healing {sym}|{tf} failed: {r_sh.text}"

    r_mtf = client.get("/api/nova/multi-tf?symbol=GER40&range=1H")
    assert r_mtf.status_code == 200 and r_mtf.json()["symbol"] == "DE40"
    r_bun = client.get("/api/nova/signals/bundle?symbol=GER40&range=1H")
    assert r_bun.status_code == 200 and r_bun.json()["symbol"] == "DE40"

    # Unknown symbol MUST return 404 (NOT 500) across all symbol endpoints and leave last_500_error == None!
    for bad_path in (
        "/api/nova/signals?symbol=INVALID_NO_SUCH_PAIR_999&timeframe=15m",
        "/api/nova/multi-tf?symbol=INVALID_NO_SUCH_PAIR_999&range=1H",
        "/api/nova/signals/bundle?symbol=INVALID_NO_SUCH_PAIR_999&range=1H",
        "/api/nova/self-healing/series?symbol=INVALID_NO_SUCH_PAIR_999&timeframe=15m",
        "/api/market/history?symbol=INVALID_NO_SUCH_PAIR_999&timeframe=15m",
    ):
        r_bad = client.get(bad_path)
        assert r_bad.status_code == 404, f"{bad_path} returned {r_bad.status_code}: {r_bad.text}"

    assert main_mod._LAST_500_ERROR is None


@pytest.mark.asyncio
async def test_2_cold_signals_single_fetch_causal_htf_resample_and_skip_synthetic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ts = time.time()
    bars_15m = _synth_closed_bars(360, tf_sec=900, base_px=18_500.0, now_ts=now_ts)
    net_calls: list[tuple[str, str, bool, bool, int]] = []
    bg_refreshes: list[tuple[str, str]] = []
    monkeypatch.setattr(R, "_schedule_bg_network_history_refresh", lambda s, tf, _r: bg_refreshes.append((s, tf)))

    async def _stub_deep_history(
        symbol: str,
        timeframe: str = "15m",
        range_key: str = "1H",
        allow_network: bool = True,
        include_warmup_bars: int = 45,
        max_bars: int = 0,
        skip_synthetic_prefix: bool = False,
        defer_cache_write: bool = False,
        max_binance_pages: int = 6,
    ) -> dict[str, Any]:
        net_calls.append((symbol, timeframe, allow_network, skip_synthetic_prefix, max_binance_pages))
        if timeframe == "1h":
            if allow_network:
                raise AssertionError("parent HTF must NEVER trigger a blocking network fetch on foreground!")
            return {"_all_with_warmup": [], "candles": [], "warmup_candles": []}
        if not allow_network:
            return {"_all_with_warmup": [], "candles": [], "warmup_candles": []}
        return {"_all_with_warmup": bars_15m, "candles": bars_15m, "warmup_candles": []}

    monkeypatch.setattr(R, "load_deep_chart_history", _stub_deep_history)

    t0 = time.perf_counter()
    bars, htf_bars = await R._load_bars_and_parent_htf("DE40", "15m", now_ts, foreground_priority=True)
    dt = time.perf_counter() - t0

    assert dt < 4.5
    assert len(bars) >= NOVA_WARMUP_BARS
    # `htf_bars` (`1h`) derived causally from `bars` (`15m`) with zero second network round-trip!
    assert htf_bars is not None and len(htf_bars) >= 60
    assert all(item[3] is True for item in net_calls)  # skip_synthetic_prefix=True on every call!
    assert [c for c in net_calls if c[2] is True] == [("DE40", "15m", True, True, 2)]
    assert ("DE40", "1h") in bg_refreshes


def test_3_doge4h_anti_relock_ghost_replay_parity_and_sub55_immediate_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "v13_5_parity.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    co_store = reset_core_override_for_tests(db)
    gov_store = reset_governor_store_for_tests(db)
    trainer = reset_reactive_brain_for_tests(db)
    clear_effective_lock_cache()
    R._NOVA_EVAL_CACHE.clear()
    R._LEADERBOARD_CACHE.clear()
    R._FAST_FP_CACHE.clear()
    monkeypatch.setattr(R, "_schedule_leaderboard_bg_warm", lambda *_a, **_k: None)

    assert TRAINER_ALGO_EPOCH.startswith("V13_")

    now_ts = time.time()
    hold_cut_ts = int(now_ts) - 10 * 14400
    bars_4h = _synth_closed_bars(320, tf_sec=14400, base_px=0.32, now_ts=now_ts)

    async def _fast_bars(symbol: str, nova_tf: str, _now: float, **_kw: Any) -> list[dict[str, Any]]:
        return bars_4h

    monkeypatch.setattr(R, "load_native_closed_bars_for_nova", _fast_bars)

    # 1. Promote `DOGE/USDT|4h` (which is in `LOCKED_CELLS`!) with a 66.7% (PF 1.93, n=9) V13 override
    ov_core = {
        "id": "UNIFIED_AI_CORE_V11",
        "books": {"1": [], "-1": []},
        "min_agree": 1,
        "p_min": 0.56,
        "entry": "BODY_CLOSE_STRICT",
        "one_open_per_side": True,
    }
    co_store.activate(
        "DOGE/USDT|4h",
        ov_core,
        {
            "source": "V13_PER_CELL_TRAINER",
            "tier": "GRADUATED_60_PLUS",
            "holdout_start_ts": hold_cut_ts,
            "holdout": {"count": 9, "win_rate_pct": 66.7, "profit_factor": 1.93, "net_r": 4.8},
        },
        ts=int(now_ts) - 600,
    )
    clear_effective_lock_cache()
    # Reboot anti-relock invariant: DOGE/USDT|4h must NOT silently re-lock over its active V13 override!
    assert is_override_locked("DOGE/USDT|4h", db_path=db) is False
    eff_slot = apply_core_override({"symbol": "DOGE/USDT", "timeframe": "4h"}, "DOGE/USDT", "4h")
    assert "core_override" in eff_slot and int(eff_slot["calibration_cutoff_ts"]) == hold_cut_ts

    # 2. Insert 7 OLD `is_live_forward = 0` ghost replay rows (0.0% WR, `SL_HIT`, `slot_fp = ""` or `"old_base_fp"`)
    #    with `bar_ts >= hold_cut_ts` into `nova_signal_ledger`!
    l_conn = _connect_ledger_sync(db)
    try:
        for k in range(7):
            b_ts = hold_cut_ts + k * 14400
            l_conn.execute(
                "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction,"
                " entry_price, sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome,"
                " outcome_label_tr, realized_r, exit_reason, reason_tr, is_live_forward, slot_fp, created_at)"
                " VALUES (?, 'NOVA_V13', 'DOGE/USDT', '4h', ?, ?, 'BUY', 0.32, 0.30, 0.34, 0.38, 70, 'OLD',"
                " 'Eski', 'SL_HIT', 'Stop', -1.0, 'SL', 'ghost', 0, ?, 't')",
                (f"doge-ghost-{k}", b_ts, b_ts + 14400, "" if k < 4 else "old_base_fp"),
            )
        l_conn.commit()
    finally:
        l_conn.close()

    # 3. Verify BOTH `/api/nova/leaderboard?timeframe=4h` AND `/api/nova/signals?symbol=DOGE/USDT&timeframe=4h`
    #    show `66.7%` (PF `1.93`, n=`9`) with ZERO `0.0%` ghost replay contamination!
    client = TestClient(app)
    r_lb = client.get("/api/nova/leaderboard?timeframe=4h&range=1A")
    assert r_lb.status_code == 200
    doge_lb = next(it for it in r_lb.json()["items"] if it["symbol"] == "DOGE/USDT")
    assert doge_lb["accuracy_pct"] == pytest.approx(66.7)
    assert doge_lb["profit_factor"] == pytest.approx(1.93)
    assert doge_lb["resolved_count"] == 9
    assert doge_lb["accuracy_pct"] != 0.0

    r_sig = client.get("/api/nova/signals?symbol=DOGE/USDT&timeframe=4h&range=1A")
    assert r_sig.status_code == 200
    sig_d = r_sig.json()
    assert sig_d["accuracy_pct"] == pytest.approx(66.7)
    assert sig_d["resolved_count"] == 9

    # 4. Seed 560-cell matrix: remaining unshielded `< 55%` legacy cells (`TON/USDT|15m`, `TON/USDT|30m`, `US30|1h`,
    #    `NAS100|1h`, `NAS100|4h`) MUST immediately receive `full_window_quarantine` shield + `priority_tier = -1`!
    seed_rep = trainer.seed_560_discomfort_queue_sync(now_ts=now_ts)
    assert seed_rep["quarantined_sub55"] >= 1
    for leg_cell in ("TON/USDT|15m", "TON/USDT|30m", "US30|1h", "NAS100|1h", "NAS100|4h"):
        sh = gov_store.live_precision_shield(leg_cell)
        assert sh is not None and sh["full_window_quarantine"] is True and sh["aplus_only"] is True, f"{leg_cell} not shielded"
    assert gov_store.live_precision_shield("XAUUSD|5m") is None
    assert gov_store.live_precision_shield("XAUUSD|10m") is None
    assert active_slot_fingerprint("DOGE/USDT", "CRYPTO", "4h") != ""

    popped = trainer.store.pop_next_queued(now_ts=now_ts + 1.0)
    assert popped is not None and int(popped["priority_tier"]) == -1

    # 5. Verify `< 55.0%` drifted STEPPING_STONE override (`LINK/USDT|5m`, 53.3%, n=15) is deactivated & quarantined!
    co_store.activate(
        "LINK/USDT|5m",
        ov_core,
        {
            "source": "V13_PER_CELL_TRAINER",
            "tier": "STEPPING_STONE",
            "holdout_start_ts": hold_cut_ts,
            "holdout": {"count": 15, "win_rate_pct": 53.3, "profit_factor": 0.94, "net_r": -0.6},
        },
        ts=int(now_ts) - 500,
    )
    clear_effective_lock_cache()
    q_res = trainer.quarantine_ungraduated_sub55_cells_sync(now_ts=now_ts + 10.0)
    assert "LINK/USDT|5m" in q_res
    assert co_store.live("LINK/USDT|5m") is None
    sh_link = gov_store.live_precision_shield("LINK/USDT|5m")
    assert sh_link is not None and sh_link["full_window_quarantine"] is True and sh_link["aplus_only"] is True

    # 6. Verify `_chain_one_open_per_side_rows` causal non-overlapping parity for cold leaderboard
    t_b = int(now_ts) - 3600
    raw_rows = [
        {"bar_ts": t_b, "direction": "BUY", "outcome": "TP_HIT", "realized_r": 1.0, "resolved_ts": t_b + 1800},
        {"bar_ts": t_b + 600, "direction": "BUY", "outcome": "SL_HIT", "realized_r": -1.0, "resolved_ts": t_b + 1200},
        {"bar_ts": t_b + 1800, "direction": "BUY", "outcome": "TP_HIT", "realized_r": 1.0, "resolved_ts": t_b + 2400},
        {"bar_ts": t_b + 600, "direction": "SELL", "outcome": "TP_HIT", "realized_r": 1.0, "resolved_ts": t_b + 1200},
    ]
    chained = R._chain_one_open_per_side_rows(raw_rows)
    assert len(chained) == 3  # overlapping BUY at t_b+600 dropped; SELL allowed; non-overlapping BUY at t_b+1800 kept!


def test_4_multi_agent_files_exist_and_zero_ip_redaction_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        ".agents/agents/preflight-conflict-auditor.md",
        ".agents/agents/quant-and-backend-challenger.md",
        ".agents/agents/live-production-verifier.md",
        ".agents/rules/multi-agent-protocol.md",
        "AGENTS.md",
        "backend/scripts/verify_live_production.py",
    ):
        fp = repo_root / rel
        assert fp.exists() and fp.stat().st_size > 400, f"Missing or empty multi-agent file: {rel}"

    db = tmp_path / "v13_5_redact.db"
    monkeypatch.setattr(cfg_mod, "nova_db_path", lambda: db)
    monkeypatch.setattr(ledger_mod, "nova_db_path", lambda: db)
    reset_core_override_for_tests(db)
    reset_governor_store_for_tests(db)
    reset_reactive_brain_for_tests(db)
    R._NOVA_EVAL_CACHE.clear()
    R._LEADERBOARD_CACHE.clear()
    monkeypatch.setattr(R, "_schedule_leaderboard_bg_warm", lambda *_a, **_k: None)
    monkeypatch.setenv("QE_AUTH_REQUIRED", "1")

    bars_15m = _synth_closed_bars(320, tf_sec=900, base_px=18_500.0)

    async def _fast_bars(symbol: str, nova_tf: str, _now: float, **_kw: Any) -> list[dict[str, Any]]:
        return bars_15m

    monkeypatch.setattr(R, "load_native_closed_bars_for_nova", _fast_bars)
    client = TestClient(app)
    headers = {"X-Forwarded-For": "203.0.113.55"}
    for path in (
        "/api/nova/signals?symbol=GER40&timeframe=15m&range=1H",
        "/api/nova/leaderboard?timeframe=15m&range=1H",
        "/api/nova/daily-brain-report",
    ):
        resp = client.get(path, headers=headers)
        assert resp.status_code == 200, f"{path}: {resp.text}"
        body = resp.json()
        if isinstance(body, dict):
            body.pop("indicators", None)
        dumped = json.dumps(body, ensure_ascii=False)
        assert not _INDICATOR_RE.search(dumped), f"IP indicator leak in {path}: {_INDICATOR_RE.search(dumped)}"
        for secret in ("ANTI_GRAVITY_V6", "GoldProEngine", "min_confluence", "full_window_quarantine", "rvol_min", "chop_er_min"):
            assert secret not in dumped, f"Secret {secret} leaked in {path}"
