"""QUANTUM EDGE uçtan uca statik + çalışma zamanı denetim betiği.

Kullanım: python qe_audit.py <proje_kökü> <çıktı.json>
Bölümler:
  1. py_compile (tüm .py)
  2. async def içinde event-loop kilitleyen senkron çağrılar (AST)
  3. Korumasız opsiyonel import'lar (ccxt / MetaTrader5 vb.)
  4. SQL literal doğrulaması (taze init_db + brain init şeması üzerinde EXPLAIN)
  5. FastAPI rotaları <-> frontend fetch('/api/...') eşleştirmesi
  6. Frontend: WS mesaj tipleri, boş onClick, İngilizce hata metinleri
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import py_compile
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
BACK = ROOT / "backend"
FRONT = ROOT / "frontend" / "src"
report: dict = {}


def py_files():
    for p in sorted(BACK.rglob("*.py")):
        if "__pycache__" in p.parts or ".venv" in p.parts:
            continue
        yield p


# 1. compile ---------------------------------------------------------------
errs = []
for p in py_files():
    try:
        py_compile.compile(str(p), doraise=True, cfile=str(Path(tempfile.gettempdir()) / "qe_pyc.tmp"))
    except py_compile.PyCompileError as e:
        errs.append(f"{p.relative_to(ROOT)}: {e.msg}")
report["compile_errors"] = errs

# 2. blocking calls inside async def --------------------------------------
BLOCKING_ATTR = {
    ("time", "sleep"), ("requests", "get"), ("requests", "post"), ("requests", "request"),
    ("sqlite3", "connect"), ("subprocess", "run"), ("subprocess", "check_output"),
    ("urllib.request", "urlopen"), ("shutil", "copyfile"), ("shutil", "copy2"),
}
BLOCKING_NAMES = {"urlopen"}
SYNC_HEAVY_METHODS = {"fit", "partial_fit", "optimize", "VACUUM"}


def dotted(n):
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        b = dotted(n.value)
        return f"{b}.{n.attr}" if b else n.attr
    return ""


class AsyncBlockVisitor(ast.NodeVisitor):
    def __init__(self, path):
        self.path = path
        self.stack: list[ast.AST] = []
        self.hits = []

    def visit_AsyncFunctionDef(self, node):
        self.stack.append(node)
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node):  # nested sync def resets context
        self.stack.append(node)
        self.generic_visit(node)
        self.stack.pop()

    def visit_Lambda(self, node):
        self.stack.append(node)
        self.generic_visit(node)
        self.stack.pop()

    def visit_Call(self, node):
        if self.stack and isinstance(self.stack[-1], ast.AsyncFunctionDef):
            d = dotted(node.func)
            parts = d.rsplit(".", 1)
            key = (parts[0], parts[1]) if len(parts) == 2 else ("", d)
            hit = None
            if key in BLOCKING_ATTR or d in BLOCKING_NAMES:
                hit = d
            elif isinstance(node.func, ast.Attribute) and node.func.attr in SYNC_HEAVY_METHODS:
                hit = d
            if hit:
                self.hits.append({"file": str(self.path.relative_to(ROOT)), "line": node.lineno,
                                  "func": self.stack[-1].name, "call": hit})
        self.generic_visit(node)


blocking = []
for p in py_files():
    if "/tests/" in str(p):
        continue
    try:
        tree = ast.parse(p.read_text(encoding="utf-8-sig"))
    except SyntaxError:
        continue
    v = AsyncBlockVisitor(p)
    v.visit(tree)
    blocking.extend(v.hits)
report["async_blocking_calls"] = blocking

# 3. unguarded optional imports ------------------------------------------
OPTIONAL = {"ccxt", "MetaTrader5", "optuna", "asyncpg", "orjson", "h2", "feedparser", "sklearn"}
unguarded = []
for p in py_files():
    if "/tests/" in str(p):
        continue
    tree = ast.parse(p.read_text(encoding="utf-8-sig"))
    for node in tree.body:  # module top-level only
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module.split(".")[0]]
        for m in mods:
            if m in OPTIONAL:
                unguarded.append(f"{p.relative_to(ROOT)}:{node.lineno} import {m}")
report["top_level_optional_imports"] = unguarded

# 4. SQL literal validation ----------------------------------------------
SQL_RE = re.compile(r"^\s*(SELECT|INSERT|UPDATE|DELETE|REPLACE|WITH)\b", re.I | re.S)


class _Missing(dict):
    def __missing__(self, k):
        return None


def collect_sql():
    out = []
    for p in py_files():
        if "/tests/" in str(p):
            continue
        tree = ast.parse(p.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            s = None
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value
            elif isinstance(node, ast.JoinedStr):
                # f-string: substitute placeholders with a neutral token we can try
                parts = []
                for v in node.values:
                    if isinstance(v, ast.Constant):
                        parts.append(str(v.value))
                    else:
                        parts.append("\x00")
                s = "".join(parts)
            if s and SQL_RE.match(s) and (" FROM " in s.upper() or "INTO " in s.upper() or "UPDATE " in s.upper()):
                out.append((str(p.relative_to(ROOT)), node.lineno, s))
    return out


async def build_schema(tmpdir: str):
    os.environ["DATABASE_PATH"] = str(Path(tmpdir) / "quantum_edge.db")
    os.environ["DATA_DIR"] = tmpdir
    sys.path.insert(0, str(BACK))
    from app.main import app as _app  # noqa
    # run the real lifespan (init_db + deferred warmup + all module schemas)
    async with _app.router.lifespan_context(_app):
        await asyncio.sleep(12.0)


sql_issues = []
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    try:
        asyncio.run(build_schema(td))
    except Exception as e:
        import traceback; traceback.print_exc()
        sql_issues.append({"file": "<schema>", "line": 0, "error": f"init failed: {e!r}"})
    conns = {}
    for p in sorted(Path(td).rglob('*.db')):
        conns[p.name] = sqlite3.connect(str(p))
    tables = {n: {r[0] for r in c.execute("select name from sqlite_master where type in ('table','view')")}
              for n, c in conns.items()}
    report["schema_tables"] = {k: sorted(v) for k, v in tables.items()}
    for f, line, sql in collect_sql():
        if "\x00" in sql:
            continue  # dynamic f-string; validated at runtime by tests
        errors = []
        ok = False
        for n, c in conns.items():
            try:
                if ":" in sql and re.search(r":[a-zA-Z_]\w*", sql):
                    c.execute("EXPLAIN " + sql, _Missing())
                else:
                    c.execute("EXPLAIN " + sql, [None] * sql.count("?"))
                ok = True
                break
            except Exception as e:
                errors.append(f"{n}: {e}")
        if not ok and conns:
            # ignore if no db even has the table referenced (e.g. postgres-only paths)
            msg = "; ".join(errors)
            sql_issues.append({"file": f, "line": line, "sql": " ".join(sql.split())[:160], "error": msg[:300]})
report["sql_issues"] = sql_issues

# 5. routes vs frontend ---------------------------------------------------
routes = []
try:
    from app.main import app  # type: ignore  # noqa
    for path, ops in app.openapi()["paths"].items():
        routes.append((path, sorted(m.upper() for m in ops)))
    import re as _re
    for f in sorted(BACK.rglob("*.py")):
        for m in _re.finditer(r"@(?:app|router)\.websocket\(\s*[\"']([^\"']+)", f.read_text(encoding="utf-8-sig")):
            routes.append((m.group(1), ["WS"]))
except Exception as e:
    report["route_import_error"] = repr(e)
report["route_count"] = len(routes)


def route_regex(path: str):
    return re.compile("^" + re.sub(r"\{[^}]+\}", r"[^/]+", path) + "$")


route_res = [(route_regex(p), p, m) for p, m in routes]

FETCH_RE = re.compile(r"""(?:fetch|apiFetch|api\w*|getJSON|postJSON|request\w*|http\w*)\s*\(\s*(?:`([^`]*)`|"([^"]*)"|'([^']*)')""")
URL_LIT_RE = re.compile(r"""[`"'](/api/[^`"'\s]*)[`"']""")
fe_calls = []
for p in sorted(FRONT.rglob("*.ts*")):
    txt = p.read_text(encoding="utf-8-sig")
    for i, line in enumerate(txt.splitlines(), 1):
        for m in URL_LIT_RE.finditer(line):
            raw = m.group(1)
            norm = re.sub(r"\$\{[^}]*\}", "X", raw).split("?")[0].rstrip("/") or "/"
            window = " ".join(txt.splitlines()[i - 1:i + 8])
            meth = "GET"
            hm = re.search(r"\b(post|put|patch|del|delete)\w*\s*(?:<[^>]*>)?\s*\(\s*[`\"']" + re.escape(raw[:20]), line, re.I)
            if hm:
                meth = {"post": "POST", "put": "PUT", "patch": "PATCH", "del": "DELETE", "delete": "DELETE"}[hm.group(1).lower()]
            m2 = re.search(r"method\s*:\s*[\"'](GET|POST|PUT|PATCH|DELETE)", window)
            if m2:
                meth = m2.group(1)
            fe_calls.append({"file": str(p.relative_to(ROOT)), "line": i, "url": raw, "norm": norm, "method": meth})

unmatched = []
method_mismatch = []
for c in fe_calls:
    if c["norm"].endswith("X") and not any(rx.match(c["norm"]) for rx, _, _ in route_res):
        # template prefix e.g. `/api/foo/${x}` -> treat X as one segment already
        pass
    hits = [(p, m) for rx, p, m in route_res if rx.match(c["norm"])]
    if not hits:
        # tolerate a dynamic trailing segment built from a variable
        prefix = c["norm"].rsplit("/X", 1)[0] if "X" in c["norm"] else None
        if prefix and any(p.startswith(prefix) for _, p, _ in route_res):
            continue
        unmatched.append(c)
    else:
        allm = set(sum((m for _, m in hits), []))
        if c["method"] not in allm and "WS" not in allm:
            method_mismatch.append({**c, "backend_methods": sorted(allm)})
report["frontend_api_calls"] = len(fe_calls)
report["frontend_unmatched_api"] = unmatched
report["frontend_method_mismatch"] = method_mismatch

# 6. WS message types ------------------------------------------------------
be_types = set()
for p in py_files():
    if "/tests/" in str(p):
        continue
    for m in re.finditer(r"broadcast\(\s*[\"']([a-z0-9_]+)[\"']", p.read_text(encoding="utf-8-sig")):
        be_types.add(m.group(1))
fe_types = set()
for p in sorted(FRONT.rglob("*.ts*")):
    txt = p.read_text(encoding="utf-8-sig")
    for m in re.finditer(r"""(?:type|msg\.type|data\.type|message\.type|evt\.type|payload\.type)\s*===?\s*["']([a-z0-9_]+)["']""", txt):
        fe_types.add(m.group(1))
    for m in re.finditer(r"""case\s+["']([a-z0-9_]+)["']\s*:""", txt):
        fe_types.add(m.group(1))
report["ws_backend_types"] = sorted(be_types)
report["ws_backend_types_not_handled_in_fe"] = sorted(be_types - fe_types)
report["ws_fe_types_never_sent"] = sorted(t for t in fe_types - be_types if "_" in t)

# 7. frontend dead buttons / english error strings ------------------------
dead = []
eng = []
ENG_RE = re.compile(r"""["'`](?:Error|Failed|failed to|Something went wrong|Unknown error|Network error|Loading\.\.\.|No data|Request failed)[^"'`]*["'`]""")
for p in sorted(FRONT.rglob("*.tsx")):
    for i, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
        if re.search(r"onClick=\{\s*\(\)\s*=>\s*\{\s*\}\s*\}", line) or re.search(r"onClick=\{\s*undefined\s*\}", line):
            dead.append(f"{p.relative_to(ROOT)}:{i}")
        for m in ENG_RE.finditer(line):
            eng.append(f"{p.relative_to(ROOT)}:{i}: {m.group(0)[:80]}")
for p in sorted(FRONT.rglob("*.ts")):
    for i, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
        for m in ENG_RE.finditer(line):
            eng.append(f"{p.relative_to(ROOT)}:{i}: {m.group(0)[:80]}")
report["dead_onclick"] = dead
report["english_ui_strings"] = eng

OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
summary = {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in report.items()}
print(json.dumps(summary, ensure_ascii=False, indent=1))
