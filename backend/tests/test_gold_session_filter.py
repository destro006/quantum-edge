"""Gold HARMAN session filter (tools/gold_accuracy_study.py) and its forward check (app/market/harman_shadow.py)."""

from app.market import harman_shadow as hs
from app.quant import signal_engines as se

DAY = 1796774400  # 2026-12-09 00:00 UTC
CFG = {"weights": {"A": 1.0, "B": 1.0}, "window_h": 48, "threshold": 1.5, "skip_hours_utc": [22, 23, 0, 1, 2, 3, 4, 5]}


def _packs(known_hour: int) -> list[dict]:
    first = DAY + 6 * 3600 - 7200
    sig = lambda ts: {"direction": "BUY", "entry_ts": ts, "exit_ts": ts + 3600}
    return [{"engine": "A", "supported": True, "signals": [sig(first)]},
            {"engine": "B", "supported": True, "signals": [sig(DAY + known_hour * 3600)]}]


def test_session_ok_reads_the_utc_hour():
    assert not se.session_ok(CFG, DAY + 2 * 3600)
    assert not se.session_ok(CFG, DAY + 23 * 3600)
    assert se.session_ok(CFG, DAY + 6 * 3600)
    assert se.session_ok({"skip_hours_utc": []}, DAY + 2 * 3600)


def test_asian_signal_is_skipped_unless_ignored():
    # B at 12:00 is confirmed by A (04:00 vote) and taken; A alone never reaches 1.5
    assert [s["engine"] for s in se.blend_from_packs(_packs(12), CFG)] == ["B"]
    # B known 05:00 UTC (Asian session) is skipped; with the filter ignored it is taken
    assert se.blend_from_packs(_packs(5), CFG) == []
    assert [s["engine"] for s in se.blend_from_packs(_packs(5), CFG, ignore_session=True)] == ["B"]


def test_gold_registry_ships_the_filter():
    se.registry.cache_clear()
    cfg = se.blend_config("GOLD")
    assert cfg and sorted(cfg["skip_hours_utc"]) == [0, 1, 2, 3, 4, 5, 22, 23]


def test_gold_forward_rule_and_report(tmp_path):
    p = tmp_path / "s.db"
    win = lambda ts, r: {"entry_ts": ts, "direction": "BUY", "outcome": "WIN" if r > 0 else "LOSS", "net_r": r}
    hs.store_sync("GOLD_HARMAN", "XAUUSD", [win(DAY + i * 3600, 1.0 if i % 3 else -1.0) for i in range(30)], path=p)
    hs.store_sync("GOLD_ALL", "XAUUSD", [win(DAY + i * 3600, 1.0 if i % 2 else -1.0) for i in range(40)], path=p)
    g = hs.report_sync(path=p)["gold"]
    assert g["filtered"]["count"] == 30 and g["verdict"] == "KEEP"
    assert hs.gold_verdict_rule({"count": 30, "pf": 0.9}, {"count": 40, "pf": 1.1}) == "REVERT"
    assert hs.gold_verdict_rule({"count": 10, "pf": 0.1}, {"count": 40, "pf": 1.1}) == "MEASURING"
    assert hs.report_sync(path=p)["harman"]["count"] == 0
