"""Backend <-> Frontend JSON contract check.

1. Parse every `interface X { ... }` in frontend/src (top-level fields + optional marker).
2. Find typed GET calls: api.get<T>("/api/..."), reqJson<T>("/api/..."), reqTestJson<T>(...).
3. Boot uvicorn (temp DATA_DIR), GET each URL, compare required TS fields vs real JSON keys.
Usage: python contract_check.py <project_root> <port>
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(sys.argv[1])
PORT = int(sys.argv[2])
FRONT = ROOT / "frontend" / "src"

# ---- 1. interfaces
iface_re = re.compile(r"export\s+interface\s+(\w+)(?:<[^>]*>)?(?:\s+extends\s+([\w<>, ]+))?\s*\{", re.M)
interfaces: dict[str, dict[str, bool]] = {}
extends: dict[str, list[str]] = {}
for p in FRONT.rglob("*.ts*"):
    txt = p.read_text(encoding="utf-8")
    for m in iface_re.finditer(txt):
        name = m.group(1)
        i = m.end()
        depth = 1
        j = i
        while j < len(txt) and depth:
            if txt[j] == "{":
                depth += 1
            elif txt[j] == "}":
                depth -= 1
            j += 1
        body = txt[i : j - 1]
        # only depth-0 fields
        fields: dict[str, bool] = {}
        d = 0
        buf = ""
        for ch in body:
            if ch in "{([":
                d += 1
            elif ch in "})]":
                d -= 1
            if d == 0 and ch in ";\n":
                fm = re.match(r"\s*(?:readonly\s+)?([A-Za-z_]\w*)(\?)?\s*:", buf)
                if fm:
                    fields[fm.group(1)] = fm.group(2) is None
                buf = ""
            else:
                buf += ch
        interfaces[name] = fields
        if m.group(2):
            extends[name] = [e.strip().split("<")[0] for e in m.group(2).split(",")]


def all_fields(name: str, seen=None) -> dict[str, bool]:
    seen = seen or set()
    if name in seen or name not in interfaces:
        return {}
    seen.add(name)
    out = {}
    for parent in extends.get(name, []):
        out.update(all_fields(parent, seen))
    out.update(interfaces[name])
    return out


# ---- 2. typed GET calls
call_re = re.compile(r"""(?:api\.get|reqJson|reqTestJson|getJson)\s*<\s*([A-Za-z_]\w*)\s*>\s*\(\s*[`"'](/api/[^`"'$?]*)(?:\?[^`"']*)?[`"']\s*\)""", re.S)
calls = []
for p in FRONT.rglob("*.ts*"):
    txt = p.read_text(encoding="utf-8")
    for m in call_re.finditer(txt):
        calls.append((m.group(1), m.group(2), str(p.relative_to(ROOT))))

# ---- 3. boot server
data = tempfile.mkdtemp(prefix="qe_contract_")
env = {**os.environ, "DATA_DIR": data, "DATABASE_PATH": f"{data}/quantum_edge.db"}
proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT), "--app-dir", str(ROOT / "backend")],
    cwd=data, env=env, stdout=open(f"{data}/log.txt", "w"), stderr=subprocess.STDOUT,
)
base = f"http://127.0.0.1:{PORT}"


def get(path):
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, headers={"X-Locale": "tr"}), timeout=25) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return -1, None


for _ in range(200):
    if get("/api/health")[0] == 200:
        break
    time.sleep(0.25)
time.sleep(5)
report = []
for tname, url, src in sorted(set(calls)):
    st, body = get(url)
    fields = all_fields(tname)
    if st != 200 or not isinstance(body, dict) or not fields:
        report.append({"type": tname, "url": url, "src": src, "status": st, "note": "skipped (non-200/non-object/unknown type)"})
        continue
    missing = sorted(k for k, req in fields.items() if req and k not in body)
    nulls = sorted(k for k, req in fields.items() if req and k in body and body[k] is None)
    extra_camel = sorted(k for k in body if re.search(r"[a-z][A-Z]", k) and k not in fields)
    report.append({"type": tname, "url": url, "src": src, "status": st, "missing_required": missing, "null_required": nulls, "unknown_camel": extra_camel})
proc.terminate()
print(json.dumps(report, ensure_ascii=False, indent=1))
