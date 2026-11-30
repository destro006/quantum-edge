"""
Targeted `< 15s` suite for `v11.5` Arena fixes:
1. `ENGINE_VERSION == "v11.5"` SSOT across backend & frontend.
2. Strict superset routing (`ACTIVE ⊇ BALANCED ⊇ SNIPER`): every signal SNIPER accepts is accepted by
   BALANCED and ACTIVE, and live entry counts satisfy `active >= balanced >= sniper`.
3. Mode-specific profit locks: `+1.00R` locks `SL > Entry` on SNIPER & BALANCED; ACTIVE banks 50% at `+0.85R`.
4. Daily report separates `Kapanan` (closed) from `Açık` (open) P&L — no more `+$1.01 (0 İşl)`.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pytest

from app.brain.continuous_brain import ModeRegimeBandit
from app.core.version import ENGINE_VERSION
from app.notifications.mobile_push import MobilePushService, format_daily_3mode_push_text
from app.simulation.live_arena_3mode import ARENA_MODE_SPECS, LiveThreeModeArenaEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"


def _cand(sym: str, score: float, ev_r: float, *, flags: tuple[bool, bool, bool] = (True, True, True), **kw: Any) -> dict[str, Any]:
    htf, sfp, cvd = flags
    base = {
        "symbol": sym,
        "direction": "BUY",
        "timeframe": "15m",
        "signal_bar_ts": 1_764_600_000,
        "score": score,
        "meta_prob": 0.41,
        "ev_r": ev_r,
        "ml_sample_count": 37,
        "meta_is_warm": False,
        "htf_aligned": htf,
        "sfp_or_ob_aligned": sfp,
        "taker_cvd_aligned": cvd,
    }
    base.update(kw)
    return base


async def _make_arena(tmp_path: Path) -> LiveThreeModeArenaEngine:
    db_file = tmp_path / "arena_v11_5.db"
    arena = LiveThreeModeArenaEngine(
        db_path=str(db_file), bandit=ModeRegimeBandit(), push_svc=MobilePushService(db_path=str(db_file))
    )
    await arena.ensure_initialized()
    return arena


def test_ssot_v11_5() -> None:
    # v11.5 behaviour must persist in later engine versions; backend & frontend SSOT must always match.
    major, minor = (int(x) for x in ENGINE_VERSION.lstrip("v").split(".")[:2])
    assert (major, minor) >= (11, 5)
    fe_ver = (FRONTEND_DIR / "src" / "lib" / "version.ts").read_text(encoding="utf-8")
    assert f'FALLBACK_ENGINE_VERSION = "{ENGINE_VERSION}"' in fe_ver


@pytest.mark.asyncio
async def test_superset_signal_criteria_and_entry_counts(tmp_path: Path) -> None:
    arena = await _make_arena(tmp_path)

    # 1. Exhaustive grid: SNIPER-ok => BALANCED-ok => ACTIVE-ok (signal criteria level)
    syms = ("BTC/USDT", "PEPE/USDT", "XAUUSD")
    for sym, score, ev, flags, tf in itertools.product(
        syms,
        (50.0, 55.0, 60.0, 67.0, 72.0, 79.0, 90.0),
        (0.0, 0.10, 0.20, 0.30, 0.50),
        list(itertools.product((True, False), repeat=3)),
        ("5m", "15m", "1h"),
    ):
        c = _cand(sym, score, ev, flags=flags, timeframe=tf)
        ok_s, _, _ = arena.meets_superset_signal_criteria("SNIPER", c)
        ok_b, _, _ = arena.meets_superset_signal_criteria("BALANCED", c)
        ok_a, _, _ = arena.meets_superset_signal_criteria("ACTIVE", c)
        if ok_s:
            assert ok_b and ok_a, (sym, score, ev, flags, tf)
        if ok_b:
            assert ok_a, (sym, score, ev, flags, tf)

    # 2. Live entry counts across a stream of real-shaped candidates: active >= balanced >= sniper
    stream = [
        _cand("BTC/USDT", 82.0, 0.35),  # all 3
        _cand("ETH/USDT", 70.0, 0.22),  # balanced + active
        _cand("SOL/USDT", 58.0, 0.12, flags=(False, False, True)),  # active only
        _cand("XAUUSD", 85.0, 0.40),  # all 3
        _cand("LINK/USDT", 68.0, 0.20),  # balanced + active
    ]
    counts = {"SNIPER": 0, "BALANCED": 0, "ACTIVE": 0}
    for i, c in enumerate(stream):
        c["signal_bar_ts"] = 1_764_600_000 + i * 900
        res = await arena.evaluate_signal_across_modes(
            c, bid=99.95, ask=100.05, mid=100.0, ignore_schedule_for_test=True
        )
        for m in res["opened_by_mode"]:
            counts[m] += 1
        # Per-candidate superset: if a higher mode opened, every lower mode opened as well
        opened = set(res["opened_by_mode"])
        if "SNIPER" in opened:
            assert {"BALANCED", "ACTIVE"} <= opened
        if "BALANCED" in opened:
            assert "ACTIVE" in opened

    assert counts["SNIPER"] >= 1
    assert counts["ACTIVE"] >= counts["BALANCED"] >= counts["SNIPER"]
    assert counts["ACTIVE"] > counts["SNIPER"]


@pytest.mark.asyncio
async def test_profit_locks_per_mode(tmp_path: Path) -> None:
    arena = await _make_arena(tmp_path)
    res = await arena.evaluate_signal_across_modes(
        _cand("BTC/USDT", 84.0, 0.40, stop_loss=98_000.0, entry_price=100_000.0, atr=800.0),
        bid=99_995.0,
        ask=100_005.0,
        mid=100_000.0,
        ignore_schedule_for_test=True,
    )
    assert set(res["opened_by_mode"]) == {"SNIPER", "BALANCED", "ACTIVE"}

    by_mode = {p["mode_id"]: p for p in arena.open_positions.values()}
    entries = {m: float(by_mode[m]["entry_price"]) for m in by_mode}
    risk = float(by_mode["SNIPER"]["risk_dist_px"])
    assert ARENA_MODE_SPECS["ACTIVE"].tp1_trigger_r == 0.85 and ARENA_MODE_SPECS["ACTIVE"].tp1_partial_pct == 0.50
    hi_entry = max(entries.values())

    # Tick 1: +0.90R -> ACTIVE banks 50% (TP1 @ +0.85R) & locks SL above entry; SNIPER still unlocked
    px_090 = hi_entry + 0.90 * risk
    await arena.process_live_tick(
        "BTC/USDT", px_090, bid=px_090, ask=px_090 + 1.0, atr=800.0, ignore_schedule_for_test=True
    )
    act = next(p for p in arena.open_positions.values() if p["mode_id"] == "ACTIVE")
    assert act["tp1_hit"] is True
    assert float(act["remaining_qty"]) == pytest.approx(float(act["initial_qty"]) * 0.50, rel=1e-3)
    assert float(act["stop_loss"]) > entries["ACTIVE"]
    assert float(arena.portfolios["ACTIVE"]["today_net_pnl_usd"]) > 0.0  # partial realized immediately
    snp = next(p for p in arena.open_positions.values() if p["mode_id"] == "SNIPER")
    assert float(snp["stop_loss"]) < entries["SNIPER"]  # not yet at +1.0R

    # Tick 2: +1.05R -> SNIPER & BALANCED both lock SL > Entry (the open `+$1.01` can no longer turn into a loss)
    px_105 = hi_entry + 1.05 * risk
    await arena.process_live_tick(
        "BTC/USDT", px_105, bid=px_105, ask=px_105 + 1.0, atr=800.0, ignore_schedule_for_test=True
    )
    for m in ("SNIPER", "BALANCED"):
        p = next(x for x in arena.open_positions.values() if x["mode_id"] == m)
        assert float(p["stop_loss"]) > entries[m], m
        assert p["be_locked"] is True
    bal = next(x for x in arena.open_positions.values() if x["mode_id"] == "BALANCED")
    assert bal["tp1_hit"] is True  # BALANCED banks 35% at +1.00R
    snp = next(x for x in arena.open_positions.values() if x["mode_id"] == "SNIPER")
    assert snp["tp1_hit"] is False  # SNIPER banks at +1.30R, only the lock applies at +1.0R


def test_daily_report_separates_closed_and_open() -> None:
    def _mode(net: float, real: float, unrl: float, closed: int, open_n: int) -> dict[str, Any]:
        return {
            "open_count": open_n,
            "today": {
                "net_pnl_usd": net,
                "realized_pnl_usd": real,
                "unrealized_pnl_usd": unrl,
                "closed_trades": closed,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
            },
            "cumulative": {"closed_trades": closed},
        }

    snap = {
        "day_key_tr": "2026-11-30",
        "today_leader_label_tr": "🎯 Keskin Nişancı",
        "modes": {
            "SNIPER": _mode(1.01, 0.0, 1.01, 0, 1),
            "BALANCED": _mode(1.01, 0.0, 1.01, 0, 1),
            "ACTIVE": _mode(0.0, 0.0, 0.0, 0, 0),
        },
        "max_closed_trades": 0,
        "total_open_positions": 2,
        "arena_lessons_today": 0,
        "hourly_lessons_today": 7,
        "total_daily_lessons": 7,
    }
    out = format_daily_3mode_push_text(snap)["full_text"]
    assert "📊 Quantum Edge Günlük 3-Mod Karne (2026-11-30)" in out
    assert (
        "🎯 Keskin Nişancı: Toplam +$1.01 (Kapanan: +$0.00 [0 İşl · %0 WR · PF 0.00] | Açık: +$1.01 [1 Poz])"
        in out
    )
    assert "⚡ Aktif: Toplam +$0.00 (Kapanan: +$0.00 [0 İşl · %0 WR · PF 0.00] | Açık: +$0.00 [0 Poz])" in out
    assert "🛡️ Doğrulama: 0/25 Kapanan (2 Canlı Açık)" in out
    assert "🧬 Bugün AI Beyne Eklenen Ders: +7 (Arena: +0 · Saatlik Kör Eğitim: +7)" in out
    # The old misleading shape must be gone
    assert "+$1.01 (%0 WR" not in out


@pytest.mark.asyncio
async def test_state_snapshot_report_uses_new_format(tmp_path: Path) -> None:
    arena = await _make_arena(tmp_path)
    st = await arena.get_state()
    txt = st["copyable_daily_report_text"]
    assert "Kapanan:" in txt and "Açık:" in txt and "/25 Kapanan" in txt
    assert st["total_daily_lessons"] == st["arena_lessons_today"] + st["hourly_lessons_today"]
