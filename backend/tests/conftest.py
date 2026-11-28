"""Shared pytest isolation for the QUANTUM EDGE backend suite.

* Every test session runs on a throw-away DATA_DIR, so `pytest` never writes into
  `backend/data/` (the real `quantum_edge.db` / `quantum_brain.db`) and a fresh checkout
  behaves exactly like CI (no hidden dependency on a pre-existing database).
* Process-global in-memory feeds that leak between tests (fired trigger-alert cards used by
  the mobile digest) are reset before each test.
* The TXT report generators write into the throw-away DATA_DIR instead of overwriting the real
  project-root `QUANTUM_EDGE_*_RAPORU.txt` files with test data.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

_SESSION_DATA_DIR = Path(tempfile.mkdtemp(prefix="qe_pytest_data_"))
os.environ.setdefault("DATA_DIR", str(_SESSION_DATA_DIR))
os.environ.setdefault("DATABASE_PATH", str(_SESSION_DATA_DIR / "quantum_edge.db"))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_process_global_feeds(monkeypatch: pytest.MonkeyPatch):
    try:
        from app.services import audit_report

        monkeypatch.setattr(audit_report, "PROJECT_ROOT", _SESSION_DATA_DIR)
    except Exception:
        pass
    try:
        from app.alerts.triggers import trigger_alert_service

        trigger_alert_service._recent_fired.clear()
    except Exception:
        pass
    yield
