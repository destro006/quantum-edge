#!/usr/bin/env python3
"""
Standalone Live Production QA & Parity Verifier for Quantum Edge (`verify_live_production.py`).

Certifies against live Railway (or staging):
  1. `/api/health`: 200 OK, `db_ok == True`, `brain_db_ok == True`, `last_500_error is None`, optional `release_sha` match.
  2. `/` and `/ozel`: 200 OK within `--max-cold-sec`.
  3. `/api/nova/daily-brain-report`: 200 OK within `--max-cold-sec`, 0 IP redaction leaks.
  4. `/api/nova/leaderboard` (`1m, 5m, 10m, 15m, 30m, 1h, 4h`): 200 OK, >= 80 items, 0 IP leaks,
     0 `0.0%` ghost rows, 0 `< 58.0%` shielded leaks, 0 unshielded `< 55.0%` rows, and `DOGE/USDT|4h` parity check.
  5. `/api/nova/signals` across core + `POOL_80` + alias pairs:
     `XAUUSD|5m`, `BTC/USDT|15m`, `GER40|15m`, `DE40|15m`, `SPX500|30m`, `US30|30m`, `NAS100|1h`, `UK100|1h`,
     `DOGE/USDT|4h`, `PEPE/USDT|15m` — all 200 OK in `<= --max-cold-sec`, 0 IP leaks, leaderboard parity.
  6. Unknown symbol check (`INVALID_NO_SUCH_PAIR_999`): 404 (never 500), `/api/health` `last_500_error` stays `None`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

INDICATOR_LEAK_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:EMA|SMA|WMA|HMA|DEMA|TEMA|VWAP|AVWAP|RSI|StochRSI|Stoch(?:astic)?|MACD|ADX|DMI|ATR|CCI|MFI|"
    r"OBV|PSAR|BB|Bollinger|Keltner|Donchian|Ichimoku|Kijun|Tenkan|Senkou|Supertrend|HalfTrend|Vortex|Alligator|"
    r"WaveTrend|AlphaTrend|Megalodon|Lorentzian|Nadaraya|Fisher|Connors|ZScore|Z-Skor)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
INTERNAL_SECRET_TOKENS: tuple[str, ...] = (
    "ANTI_GRAVITY_V6",
    "GoldProEngine",
    "min_confluence",
    "full_window_quarantine",
    "rvol_min",
    "chop_er_min",
)
SIGNAL_PROBES: tuple[tuple[str, str], ...] = (
    ("XAUUSD", "5m"),
    ("BTC/USDT", "15m"),
    ("GER40", "15m"),
    ("DE40", "15m"),
    ("SPX500", "30m"),
    ("US30", "30m"),
    ("NAS100", "1h"),
    ("UK100", "1h"),
    ("DOGE/USDT", "4h"),
    ("PEPE/USDT", "15m"),
)
LEADERBOARD_TFS: tuple[str, ...] = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")


def _http_get(base_url: str, path: str, timeout: float = 12.0) -> tuple[int, float, bytes]:
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "QuantumEdge-LiveVerifier/1.0",
            "X-Forwarded-For": "203.0.113.199",
            "Accept": "application/json, text/html",
        },
        method="GET",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            return int(resp.status), time.perf_counter() - t0, data
    except urllib.error.HTTPError as exc:
        return int(exc.code), time.perf_counter() - t0, exc.read()
    except Exception as exc:
        return -1, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}".encode("utf-8", "replace")


def _find_ip_leaks(obj: Any) -> list[str]:
    clean = obj
    if isinstance(obj, dict):
        clean = {k: v for k, v in obj.items() if k != "indicators"}
    dumped = json.dumps(clean, ensure_ascii=False)
    leaks: list[str] = []
    m = INDICATOR_LEAK_RE.search(dumped)
    if m:
        leaks.append(f"indicator:{m.group(0)}")
    for tok in INTERNAL_SECRET_TOKENS:
        if tok in dumped:
            leaks.append(f"secret:{tok}")
    return leaks


def _wait_for_release_sha(base_url: str, expected_sha: str, wait_sec: int) -> tuple[bool, Optional[dict[str, Any]]]:
    want = expected_sha.strip().lower()[:7]
    deadline = time.time() + max(0, wait_sec)
    last_body: Optional[dict[str, Any]] = None
    attempt = 0
    sha_matched_at: Optional[float] = None
    while True:
        attempt += 1
        st, dt, raw = _http_get(base_url, "/api/health", timeout=10.0)
        if st == 200:
            try:
                last_body = json.loads(raw.decode("utf-8"))
                cur_sha = str(last_body.get("release_sha") or "").strip().lower()
                warm_ok = bool(last_body.get("warmup_ready"))
                print(
                    f"[WAIT {attempt}] /api/health {st} ({dt:.2f}s) release_sha={cur_sha} "
                    f"db_ok={last_body.get('db_ok')} warmup={warm_ok}"
                )
                if cur_sha.startswith(want):
                    if sha_matched_at is None:
                        sha_matched_at = time.time()
                    if warm_ok or (time.time() - sha_matched_at) >= 75.0:
                        return True, last_body
            except Exception as exc:
                print(f"[WAIT {attempt}] /api/health JSON parse error: {exc}")
        else:
            print(f"[WAIT {attempt}] /api/health status={st} ({dt:.2f}s)")
        if time.time() >= deadline:
            return (sha_matched_at is not None), last_body
        time.sleep(8.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantum Edge Live Production Verifier")
    parser.add_argument("--base-url", default="https://quantum-edge-terminal-production.up.railway.app")
    parser.add_argument("--expected-sha", default="")
    parser.add_argument("--wait-deploy-sec", type=int, default=420)
    parser.add_argument("--max-cold-sec", type=float, default=4.5)
    args = parser.parse_args()

    failures: list[str] = []
    results: list[tuple[str, str, str, str]] = []

    def record(check: str, ok: bool, latency: str, detail: str) -> None:
        status = "PASS" if ok else "FAIL"
        results.append((status, check, latency, detail))
        if not ok:
            failures.append(f"{check}: {detail}")

    # 1. Health & optional deploy SHA wait
    health_obj: Optional[dict[str, Any]] = None
    if args.expected_sha:
        matched, health_obj = _wait_for_release_sha(args.base_url, args.expected_sha, args.wait_deploy_sec)
        cur_sha = str((health_obj or {}).get("release_sha") or "")
        record(
            "deploy_sha_match",
            matched,
            "-",
            f"expected={args.expected_sha[:7]} actual={cur_sha}",
        )
        if matched:
            time.sleep(8.0)  # allow T+1.5s startup sub-55% quarantine pass to complete

    st_h, dt_h, raw_h = _http_get(args.base_url, "/api/health", timeout=10.0)
    try:
        health_obj = json.loads(raw_h.decode("utf-8")) if st_h == 200 else None
    except Exception:
        health_obj = None
    h_ok = bool(
        st_h == 200
        and isinstance(health_obj, dict)
        and health_obj.get("db_ok") is True
        and health_obj.get("brain_db_ok") is True
        and health_obj.get("last_500_error") is None
    )
    record(
        "GET /api/health",
        h_ok,
        f"{dt_h:.2f}s",
        f"http={st_h} db_ok={health_obj.get('db_ok') if health_obj else None} "
        f"brain_db_ok={health_obj.get('brain_db_ok') if health_obj else None} "
        f"last_500={health_obj.get('last_500_error') if health_obj else 'err'}",
    )

    # 2. Frontend pages `/` and `/ozel`
    for page in ("/", "/ozel"):
        st_p, dt_p, _raw_p = _http_get(args.base_url, page, timeout=max(8.0, args.max_cold_sec + 3.0))
        record(
            f"GET {page}",
            st_p == 200 and dt_p <= args.max_cold_sec,
            f"{dt_p:.2f}s",
            f"http={st_p} limit={args.max_cold_sec:.1f}s",
        )

    # 3. Daily brain report
    st_r, dt_r, raw_r = _http_get(args.base_url, "/api/nova/daily-brain-report", timeout=10.0)
    leaks_r: list[str] = []
    if st_r == 200:
        try:
            leaks_r = _find_ip_leaks(json.loads(raw_r.decode("utf-8")))
        except Exception as exc:
            leaks_r = [f"json_err:{exc}"]
    record(
        "GET /api/nova/daily-brain-report",
        st_r == 200 and dt_r <= args.max_cold_sec and not leaks_r,
        f"{dt_r:.2f}s",
        f"http={st_r} leaks={leaks_r}",
    )

    # 4. Signal probes FIRST so freshly evaluated candles populate cache before leaderboard parity compare
    probed_signals: list[tuple[str, str, float, dict[str, Any] | None, int, str]] = []
    for sym, tf in SIGNAL_PROBES:
        q_sym = urllib.parse.quote(sym, safe="")
        st_s, dt_s, raw_s = _http_get(
            args.base_url,
            f"/api/nova/signals?symbol={q_sym}&timeframe={tf}&range=1A",
            timeout=max(10.0, args.max_cold_sec + 4.0),
        )
        body_s: Optional[dict[str, Any]] = None
        err_s = ""
        if st_s == 200:
            try:
                body_s = json.loads(raw_s.decode("utf-8"))
            except Exception as exc:
                err_s = f"json_err={exc}"
        else:
            err_s = f"http={st_s} body={raw_s[:160].decode('utf-8', 'replace')}"
        probed_signals.append((sym, tf, dt_s, body_s, st_s, err_s))

    # 5. All 7 leaderboards (`1m..4h`)
    lb_by_tf: dict[str, dict[str, dict[str, Any]]] = {}
    for tf in LEADERBOARD_TFS:
        st_l, dt_l, raw_l = _http_get(
            args.base_url, f"/api/nova/leaderboard?timeframe={tf}&range=1A", timeout=max(10.0, args.max_cold_sec + 4.0)
        )
        detail = f"http={st_l}"
        ok_l = False
        if st_l == 200:
            try:
                body_l = json.loads(raw_l.decode("utf-8"))
            except Exception as exc:
                record(f"GET /api/nova/leaderboard?tf={tf}", False, f"{dt_l:.2f}s", f"json_err={exc}")
                continue
            items = body_l.get("items") or []
            leaks_l = _find_ip_leaks(body_l)
            ghost_zero = [it["symbol"] for it in items if it.get("accuracy_pct") == 0.0 and not it.get("shield_active")]
            shield_leaks = [
                (it["symbol"], it.get("accuracy_pct"))
                for it in items
                if it.get("shield_active") and it.get("accuracy_pct") is not None and float(it["accuracy_pct"]) < 58.0
            ]
            unshielded_sub55 = [
                (it["symbol"], it.get("accuracy_pct"), it.get("resolved_count"))
                for it in items
                if (not it.get("shield_active"))
                and it.get("accuracy_pct") is not None
                and float(it["accuracy_pct"]) < 55.0
            ]
            lb_by_tf[tf] = {str(it["symbol"]).upper(): it for it in items}
            doge_note = ""
            doge_ok = True
            if tf == "4h":
                doge_it = lb_by_tf[tf].get("DOGE/USDT")
                if doge_it is not None:
                    d_acc = doge_it.get("accuracy_pct")
                    d_sh = bool(doge_it.get("shield_active"))
                    doge_note = f" doge4h=({d_acc}, shield={d_sh})"
                    if d_acc == 0.0 or (not d_sh and d_acc is not None and float(d_acc) < 60.0):
                        doge_ok = False
            ok_l = (
                len(items) >= 80
                and dt_l <= args.max_cold_sec
                and not leaks_l
                and not ghost_zero
                and not shield_leaks
                and not unshielded_sub55
                and doge_ok
            )
            detail = (
                f"n={len(items)} leaks={leaks_l} zero_ghost={ghost_zero} "
                f"shield_leak={shield_leaks} sub55_unsh={unshielded_sub55}{doge_note}"
            )
        record(f"GET /api/nova/leaderboard?tf={tf}", ok_l, f"{dt_l:.2f}s", detail)

    # Evaluate signal probes & chart-vs-leaderboard parity
    for sym, tf, dt_s, body_s, st_s, err_s in probed_signals:
        if body_s is None:
            record(f"GET /api/nova/signals {sym}|{tf}", False, f"{dt_s:.2f}s", err_s)
            continue
        leaks_s = _find_ip_leaks(body_s)
        acc_s = body_s.get("accuracy_pct")
        sh_s = bool(body_s.get("shield_active"))
        badge_s = str(body_s.get("display_badge_tr") or "")
        canon_sym = str(body_s.get("symbol") or sym).upper()
        sh_leak = sh_s and acc_s is not None and float(acc_s) < 58.0
        unsh_sub55 = (not sh_s) and acc_s is not None and float(acc_s) < 55.0
        lb_row = lb_by_tf.get(tf, {}).get(canon_sym)
        parity_ok = True
        parity_note = ""
        if lb_row is not None:
            if sh_s != bool(lb_row.get("shield_active")):
                parity_ok = False
                parity_note += f" parity_shield(sig={sh_s}, lb={lb_row.get('shield_active')})"
            if acc_s != lb_row.get("accuracy_pct"):
                parity_ok = False
                parity_note += f" parity_acc(sig={acc_s}, lb={lb_row.get('accuracy_pct')})"
        if sym == "DOGE/USDT" and tf == "4h" and acc_s == 0.0:
            parity_ok = False
            parity_note += " doge_zero_ghost"
        if sym == "DOGE/USDT" and tf == "4h" and not sh_s and acc_s is not None and float(acc_s) < 60.0:
            parity_ok = False
            parity_note += f" doge_below_60({acc_s})"
        ok_s = (
            st_s == 200
            and dt_s <= args.max_cold_sec
            and not leaks_s
            and not sh_leak
            and not unsh_sub55
            and parity_ok
        )
        detail = f"sym={canon_sym} badge='{badge_s}' acc={acc_s} sh={sh_s} unsh_sub55={unsh_sub55} leaks={leaks_s}{parity_note}"
        record(f"GET /api/nova/signals {sym}|{tf}", ok_s, f"{dt_s:.2f}s", detail)

    # 6. Unknown symbol must return 404 (NOT 500) and leave `/api/health` `last_500_error == None`
    st_u, dt_u, _raw_u = _http_get(
        args.base_url, "/api/nova/signals?symbol=INVALID_NO_SUCH_PAIR_999&timeframe=15m", timeout=8.0
    )
    record("GET unknown symbol -> 404", st_u == 404, f"{dt_u:.2f}s", f"http={st_u}")

    st_h2, dt_h2, raw_h2 = _http_get(args.base_url, "/api/health", timeout=8.0)
    last_err2 = None
    if st_h2 == 200:
        try:
            last_err2 = json.loads(raw_h2.decode("utf-8")).get("last_500_error")
        except Exception:
            last_err2 = "parse_error"
    record(
        "POST-PROBE /api/health last_500_error==null",
        st_h2 == 200 and last_err2 is None,
        f"{dt_h2:.2f}s",
        f"http={st_h2} last_500_error={last_err2}",
    )

    print("\n=== QUANTUM EDGE LIVE PRODUCTION VERIFICATION ===")
    for status, check, lat, detail in results:
        print(f"[{status}] {check:<42} {lat:>7}  {detail}")
    print(f"=== SUMMARY: {len(results) - len(failures)}/{len(results)} PASSED, {len(failures)} FAILED ===")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
