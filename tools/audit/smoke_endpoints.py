"""Boot real uvicorn on a temp DATA_DIR, time /api/health, then GET every parameter-free endpoint.

Usage: python smoke_endpoints.py <backend_dir> <port>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error

BACK = sys.argv[1]
PORT = int(sys.argv[2])
VENV_PY = sys.executable
data = tempfile.mkdtemp(prefix="qe_smoke_")
env = {**os.environ, "DATA_DIR": data, "DATABASE_PATH": f"{data}/quantum_edge.db", "PYTHONDONTWRITEBYTECODE": "1"}
log = open(f"{data}/uvicorn.log", "w")
t0 = time.time()
proc = subprocess.Popen(
    [VENV_PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT), "--app-dir", BACK],
    cwd=data, env=env, stdout=log, stderr=subprocess.STDOUT,
)
base = f"http://127.0.0.1:{PORT}"


def get(path: str, timeout: float = 25.0):
    req = urllib.request.Request(base + path, headers={"X-Locale": "tr"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, body, time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, e.read(), time.time() - t
    except Exception as e:  # timeout / reset
        return -1, repr(e).encode(), time.time() - t


ready_s = None
for _ in range(240):
    st, body, _ = get("/api/health", 2.0)
    if st == 200:
        ready_s = time.time() - t0
        break
    time.sleep(0.25)
result = {"health_ready_seconds": ready_s, "data_dir": data}
if ready_s is None:
    proc.terminate()
    log.flush()
    print(json.dumps(result))
    print(open(f"{data}/uvicorn.log").read()[-4000:])
    sys.exit(1)
result["health_body"] = json.loads(body)

spec = json.loads(get("/openapi.json")[1])
DEFAULTS = {"symbol": "XAUUSD", "timeframe": "15m", "tf": "15m", "range": "1G", "scope": "TEST", "mode": "SCALP",
            "style": "INTRADAY", "limit": "20", "locale": "tr"}
rows = []
time.sleep(6.0)  # let background loops start (realistic concurrent load)
for path, ops in sorted(spec["paths"].items()):
    if "get" not in ops or "{" in path or path in ("/api/health",):
        continue
    params = []
    for prm in ops["get"].get("parameters", []):
        if prm.get("in") == "query" and prm.get("required"):
            params.append(f"{prm['name']}={DEFAULTS.get(prm['name'], 'XAUUSD')}")
    url = path + ("?" + "&".join(params) if params else "")
    st, body, dt = get(url)
    txt = body[:240].decode("utf-8", "replace")
    nan = b"NaN" in body or b"Infinity" in body
    rows.append({"url": url, "status": st, "sec": round(dt, 2), "nan": nan, "head": txt if st >= 400 or st < 0 else ""})

# health latency under load
lat = []
for _ in range(10):
    lat.append(get("/api/health", 5.0)[2])
result["health_latency_under_load_ms_max"] = round(max(lat) * 1000, 1)
result["endpoints"] = rows
result["errors_5xx"] = [r for r in rows if r["status"] >= 500 or r["status"] < 0]
result["slow_over_5s"] = [r for r in rows if r["sec"] > 5]
result["nan_json"] = [r["url"] for r in rows if r["nan"]]
proc.terminate()
try:
    proc.wait(15)
except Exception:
    proc.kill()
log.close()
logtxt = open(f"{data}/uvicorn.log").read()
result["log_tracebacks"] = logtxt.count("Traceback")
result["log_tail_errors"] = [ln for ln in logtxt.splitlines() if "Error" in ln or "ERROR" in ln][-40:]
print(json.dumps(result, ensure_ascii=False, indent=1))
