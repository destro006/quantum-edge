"""Two concurrent rescues of the same brain DB used to copy/unlink/replace the file at the same time,
which showed up as `sqlite3.OperationalError: disk I/O error` for every other connection."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

import pytest

import app.brain.disk_guard as dg


def test_concurrent_rescues_of_one_db_never_overlap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(dg, "IS_LARGE_VOLUME", False)
    active = {"now": 0, "max": 0, "calls": 0}
    guard = threading.Lock()

    def slow_rescue(src_db: Path, **_: Any) -> dict[str, Any]:
        with guard:
            active["now"] += 1
            active["calls"] += 1
            active["max"] = max(active["max"], active["now"])
        time.sleep(0.2)
        with guard:
            active["now"] -= 1
        return {"source": str(src_db), "active_path": str(src_db), "rescued": True, "used_tmp_fallback": False}

    monkeypatch.setattr(dg, "_rescue_single_db_file_via_tmp", slow_rescue)
    brain = tmp_path / "quantum_brain.db"
    brain.write_bytes(b"")

    threads = [
        threading.Thread(target=dg.rescue_data_volume_via_tmp, args=(tmp_path,), kwargs={"brain_db_path": brain, "edge_db_path": brain})
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert active["max"] == 1
    # Callers reacting to the same failure reuse the rescue that just finished instead of repeating it
    assert active["calls"] == 1
