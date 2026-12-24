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
# Legacy suites exercise the notification plumbing itself; observation mode has its own dedicated test.
os.environ.setdefault("SIGNALS_OBSERVATION_MODE", "false")
# Legacy suites build uptrend-with-dips fixtures whose signals are dip-reclaim BUYs; they test mechanics (no
# lookahead, learning, retention), not that signal type's edge. Its production retirement has its own test.
os.environ.setdefault("NFI_RETIRED_TAGS", "")
# The membership guard has its own suite (test_auth_workspace_and_ip_guard.py); legacy suites test the APIs themselves.
os.environ.setdefault("QE_AUTH_REQUIRED", "0")

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_tmp_rescue_and_brain_path(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory):
    """
    `rescue_data_volume_via_tmp` writes `/tmp/rescue_brain/clean.db` and may redirect the process-global
    brain DB path to it. Without isolation that redirect (and the shared `clean.db`) leaks into every
    later test (`no such table ...`, `VACUUM INTO: output file already exists`). Each test gets its own
    `QE_TMP_DIR`, and the brain-path override / edge DB path are restored afterwards.
    """
    from app.config import get_runtime_brain_db_override, set_runtime_brain_db_override, settings

    monkeypatch.setenv("QE_TMP_DIR", str(tmp_path_factory.mktemp("qe_tmp")))
    prev_override = get_runtime_brain_db_override()
    prev_db_path = settings.database_path
    set_runtime_brain_db_override("")
    yield
    set_runtime_brain_db_override(prev_override if prev_override and "rescue_brain" not in prev_override else "")
    settings.database_path = prev_db_path
    # A disk-full test legitimately moves the signal ledger to a /tmp DB; later tests must see the real brain DB
    try:
        from app.market import signal_ledger

        signal_ledger._ledger_tmp_fallback_path = None
        signal_ledger._ledger_ready_path = None
    except Exception:
        pass
    # Simulated trades opened by one test must not feed another test's pruner / rolling pair stats
    try:
        from app.brain.signal_learner import signal_learner

        signal_learner.reset_memory()
    except Exception:
        pass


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
