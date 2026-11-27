from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from httpx import ASGITransport, AsyncClient
import pytest

from app import config
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.database import init_db
from app.execution.paper_broker import paper_broker
from app.main import app


REPO_ROOT = Path(__file__).resolve().parents[2]
ANDROID_DIR = REPO_ROOT / "mobile-android"


@pytest.mark.asyncio
async def test_mobile_digest_endpoint_lightweight_and_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "digest_paper.db"))
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "database_url", "")
    await init_db()
    paper_broker._invalidate_caches()

    st = BrainStorage(db_path=str(tmp_path / "digest_brain.db"), database_url="")
    await st.init()
    old_storage = brain_service.storage
    brain_service.storage = st
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.get("/api/mobile/digest")
            assert res.status_code == 200
            raw_bytes = res.content
            assert len(raw_bytes) < 2048, f"Expected < 2KB digest payload, got {len(raw_bytes)} bytes"

            data = res.json()
            assert data["ok"] is True
            assert isinstance(data["ts"], int)
            assert isinstance(data["equity"], (int, float))
            assert isinstance(data["daily_pnl"], (int, float))
            assert isinstance(data["open_count"], int)
            assert isinstance(data["pro_open_count"], int)
            assert isinstance(data["personal_open_count"], int)
            assert "latest_qualified_signal" in data
            assert "latest_trade_event" in data
            assert data["apk_download_url"].endswith("QuantumEdge-Android-Universal.apk")

            apk_res = await client.get("/api/mobile/QuantumEdge-Android-Universal.apk")
            assert apk_res.status_code == 200
            assert apk_res.headers.get("content-type") == "application/vnd.android.package-archive"
            assert apk_res.content[:4] == b"PK\x03\x04"
            assert len(apk_res.content) > 1_000_000
    finally:
        brain_service.storage = old_storage
        await st.close()


def test_android_project_manifest_gradle_and_workflow_integrity() -> None:
    manifest_path = ANDROID_DIR / "app" / "src" / "main" / "AndroidManifest.xml"
    build_gradle_path = ANDROID_DIR / "app" / "build.gradle"
    vars_gradle_path = ANDROID_DIR / "variables.gradle"
    cap_cfg_path = ANDROID_DIR / "capacitor.config.json"
    monitor_kt_path = (
        ANDROID_DIR
        / "app"
        / "src"
        / "main"
        / "java"
        / "com"
        / "quantumedge"
        / "terminal"
        / "QuantumMonitorService.kt"
    )
    bridge_kt_path = (
        ANDROID_DIR
        / "app"
        / "src"
        / "main"
        / "java"
        / "com"
        / "quantumedge"
        / "terminal"
        / "QuantumNativeBridge.kt"
    )
    workflow_path = REPO_ROOT / ".github" / "workflows" / "android-apk.yml"

    assert manifest_path.exists()
    assert build_gradle_path.exists()
    assert vars_gradle_path.exists()
    assert cap_cfg_path.exists()
    assert monitor_kt_path.exists()
    assert bridge_kt_path.exists()
    assert workflow_path.exists()

    tree = ET.parse(manifest_path)
    root = tree.getroot()
    ns = {"android": "http://schemas.android.com/apk/res/android"}
    perms = {
        el.attrib.get(f"{{{ns['android']}}}name")
        for el in root.findall("uses-permission")
    }
    required_perms = {
        "android.permission.INTERNET",
        "android.permission.POST_NOTIFICATIONS",
        "android.permission.FOREGROUND_SERVICE",
        "android.permission.FOREGROUND_SERVICE_DATA_SYNC",
        "android.permission.VIBRATE",
        "android.permission.WAKE_LOCK",
        "android.permission.RECORD_AUDIO",
    }
    assert required_perms.issubset(perms)

    app_el = root.find("application")
    assert app_el is not None
    assert app_el.attrib.get(f"{{{ns['android']}}}usesCleartextTraffic") == "true"

    act_el = app_el.find("activity")
    assert act_el is not None
    assert act_el.attrib.get(f"{{{ns['android']}}}resizeableActivity") == "true"

    svc_el = app_el.find("service")
    assert svc_el is not None
    assert svc_el.attrib.get(f"{{{ns['android']}}}foregroundServiceType") == "dataSync"

    vars_txt = vars_gradle_path.read_text(encoding="utf-8")
    assert "minSdkVersion = 26" in vars_txt
    assert "compileSdkVersion = 35" in vars_txt
    assert "targetSdkVersion = 35" in vars_txt

    gradle_txt = build_gradle_path.read_text(encoding="utf-8")
    assert 'applicationId "com.quantumedge.terminal"' in gradle_txt
    assert "enableV1Signing true" in gradle_txt
    assert "enableV2Signing true" in gradle_txt
    assert "QuantumEdge-Android-Universal.apk" in gradle_txt

    cap_cfg = json.loads(cap_cfg_path.read_text(encoding="utf-8"))
    assert cap_cfg["appId"] == "com.quantumedge.terminal"
    assert cap_cfg["webDir"] == "../frontend/out"

    monitor_txt = monitor_kt_path.read_text(encoding="utf-8")
    assert "FOREGROUND_SERVICE_TYPE_DATA_SYNC" in monitor_txt
    assert "/api/mobile/digest" in monitor_txt

    workflow_txt = workflow_path.read_text(encoding="utf-8")
    assert "CAPACITOR_BUILD" in workflow_txt
    assert "./gradlew assembleRelease" in workflow_txt
    assert "latest-apk" in workflow_txt
