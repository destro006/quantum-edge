"""
Volume budget scales with the real Railway volume (`QE_VOLUME_SIZE_MB` override used here):
  * 500 MB volume keeps the legacy small profile byte-for-byte (120 MB /data, /tmp candles, 4 MB WAL).
  * 5 GB volume: 3.5 GB /data cap, persistent /data candles vault, 64 MB WAL, 10x row caps, and the
    boot-time /tmp rescue is skipped while the volume is healthy. Always >= 30% headroom is kept.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from app.core import volume_guard as vg
from app.brain import disk_guard as dg
from app.simulation import live_arena_3mode as arena
out = vg.volume_budget_snapshot()
out["candles_path"] = str(vg.resolve_ephemeral_candles_db_path())
out["arena_closed_cap"] = arena.MAX_ARENA_CLOSED_TRADES
out["rescue_floor_mb"] = round(dg.LARGE_VOLUME_RESCUE_FREE_FLOOR_BYTES / 1048576, 1)
out["prune_has_scaled_limit"] = any("LIMIT 4000)" in q for q in vg.BRAIN_DB_PRUNE_SQL)
print(json.dumps(out))
"""


def _probe(volume_mb: int, data_dir: Path) -> dict:
    env = dict(os.environ)
    env["QE_VOLUME_SIZE_MB"] = str(volume_mb)
    env["DATA_DIR"] = str(data_dir)
    env.pop("QE_CANDLES_DB_PATH", None)
    res = subprocess.run(
        [sys.executable, "-c", _PROBE, str(BACKEND_DIR)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        cwd=str(BACKEND_DIR),
    )
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_small_500mb_profile_unchanged(tmp_path: Path) -> None:
    b = _probe(500, tmp_path)
    assert b["profile"] == "SMALL_500MB"
    assert b["data_cap_mb"] == 120.0 and b["candles_cap_mb"] == 250.0 and b["wal_journal_limit_mb"] == 4.0
    assert b["max_ml_training_samples"] == 10_000 and b["max_trade_lessons"] == 3_000
    assert b["candles_persistent"] is False
    assert not b["candles_path"].startswith(str(tmp_path))
    assert b["arena_closed_cap"] == 2_500


def test_large_5gb_profile_scales_with_headroom(tmp_path: Path) -> None:
    b = _probe(5120, tmp_path)
    assert b["profile"] == "LARGE"
    assert b["data_cap_mb"] == 3584.0  # 70% of 5 GB -> 30% always free
    assert b["brain_compact_trigger_mb"] == 1536.0
    assert b["candles_cap_mb"] == 1280.0
    assert b["candles_persistent"] is True
    assert Path(b["candles_path"]) == tmp_path / "qe_candles.db"  # survives redeploys
    assert b["wal_journal_limit_mb"] == 64.0
    assert b["max_ml_training_samples"] == 50_000
    assert b["max_trade_lessons"] == 30_000 and b["max_signal_history_ledger"] == 50_000
    assert b["arena_closed_cap"] == 25_000
    assert b["rescue_floor_mb"] == 512.0
    # Worst-case on-disk sum (brain trigger + candles cap + edge + 7 daily backups) still fits inside 5 GB
    worst = b["brain_compact_trigger_mb"] + b["candles_cap_mb"] + 300 + 7 * 0.03 * b["data_cap_mb"]
    assert worst < 5120 * 0.85
