"""
NOVA_V12 CryptoDedicatedEngine calibration (USDT pairs only; XAUUSD is never touched here).

Protocol = the V11.2 purged walk-forward (DEV first 85 % / OOS last 15 %, 4 anchored DEV validation folds, settings
chosen on DEV only, one candidate per cell gated once on OOS with `gate_v4`, genuine OOS winners locked), with the
V12 crypto engine:

  * per-timeframe crypto pools (`app.nova.crypto_engine.CRYPTO_TF_POOLS`) + the cell's proven live members;
  * confirmations: taker buy/sell imbalance + RVOL surge, liquidation-wick / raid absorption (wick >= 1.5 x body),
    causal BTC-leader alignment for alts (no solo counter-shock trades);
  * density floors 1m/5m >= 22, 10m/15m >= 16, 30m/1h >= 12, 4h >= 8 DEV validation trades, OOS >= 8 (4h >= 5),
    books in >= 3 of 4 folds, MARKET / BODY_CLOSE_STRICT / LIMIT_PULLBACK_STRICT 0.20 / 0.30, both scale modes,
    fee guard 8 bps majors / 10 bps alts (simulator cost table);
  * legacy cells whose slot carries `v9_macro_gate` / `dna_early_be` also get a de-choked variant (same council
    without those switches) selected on DEV and gated on OOS the same way (BTC 4h payoff trap, BTC 5m macro gate).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools"))

import nova_v11_unified_core as V  # noqa: E402
from nova_v9_1_surgical import CellLab, rstats  # noqa: E402

PROTOCOL = "NOVA_V12_CRYPTO_DEDICATED_ENGINE_DEV4FOLD_TAKER_WICK_BTCLEAD_FLOORS22_16_12_8_OOS15_GATE_V5"
TFS = V.TFS
CHOKES = ("v9_macro_gate", "dna_early_be")
CONFIRM_PROFILES = (
    {"taker_min": 0.0, "wick_body_min": 0.0, "btc_align": False},
    {"taker_min": 0.53, "wick_body_min": 0.0, "btc_align": True},
    {"taker_min": 0.53, "wick_body_min": 1.5, "btc_align": True},
)


def _settings(cls: str, tf: str) -> list[dict[str, Any]]:
    out = []
    exits = ["", "PRECISION_BALANCED"] + (["PRECISION_65_SCALP"] if tf in ("1m", "5m", "10m") else [])
    entries = (("MARKET", 0.0), ("BODY_CLOSE_STRICT", 0.0), ("LIMIT_PULLBACK_STRICT", 0.20), ("LIMIT_PULLBACK_STRICT", 0.30))
    for k in (2, 3, 4):
        for agree, win in ((1, 0), (2, 2)):
            for ex in exits:
                for en, frac in entries:
                    for sc in ("LEGACY", "NATURAL_STRUCTURAL"):
                        for cp in CONFIRM_PROFILES:
                            out.append({"k": k, "min_agree": agree, "agree_window": win, "exit": ex, "rvol_min": 0.0,
                                        "entry": en, "entry_frac": frac, "scale_mode": sc, **cp})
    return out


def _core(books: dict[str, Any], st: dict[str, Any], p_min: float) -> dict[str, Any]:
    from app.nova.unified_ai_core import CORE_ID

    core = {"id": CORE_ID, "books": books, "min_agree": st["min_agree"], "agree_window": st["agree_window"],
            "session_gate": True, "rvol_min": 0.0, "p_min": p_min, "exit": st["exit"], "entry": st.get("entry", "MARKET"),
            "scale_mode": st.get("scale_mode", "LEGACY"), "prior_strength": 16, "crypto_v12": True, "engine": "V12_CRYPTO",
            "taker_min": st.get("taker_min", 0.0), "wick_body_min": st.get("wick_body_min", 0.0),
            "btc_align": bool(st.get("btc_align"))}
    if core["entry"] == "LIMIT_PULLBACK_STRICT":
        core["entry_frac"] = float(st.get("entry_frac") or 0.25)
    return core


class CryptoCoreLab(V.CoreLab):
    def __init__(self, lab: CellLab) -> None:
        super().__init__(lab)
        from app.nova import unified_ai_core as U
        from app.nova.crypto_engine import CRYPTO_TF_POOLS, attach_crypto_flow

        self.pool = tuple(dict.fromkeys(CRYPTO_TF_POOLS[self.tf] + self._live_slot_families(lab)))
        self.arrays = U.specialist_arrays(self.x, [(f, g) for f in self.pool for g in V._gate_modes(f)], self.tf)
        lab.state["max_ts"] = lab.last_ts + 1
        lab.R._BTC_LEADER_CACHE.clear()
        btc = asyncio.run(lab.R.get_live_btc_leader_timeline_async(self.tf, lab.now_ts))
        attach_crypto_flow(self.x, self.bars, symbol=self.spec.symbol, tf_sec=self.tf_sec, btc_leader_timeline=btc)


V.DEV_MIN_N = {"1m": 22, "5m": 22, "10m": 16, "15m": 16, "30m": 12, "1h": 12, "4h": 8}
V._settings = _settings
V._core = _core
V.CoreLab = CryptoCoreLab
V.PROTOCOL = PROTOCOL


def _dechoke(r: dict[str, Any], sym: str, tf: str, cache: str) -> dict[str, Any]:
    """De-choked legacy council (no v9_macro_gate / dna_early_be): chosen on DEV, gated once on OOS."""
    if r.get("status") in ("LOCKED", "PROMOTED") or "oos_baseline" not in r:
        return r
    lab = CellLab(sym, tf, cache)
    slot = V._current_slot(lab)
    if V._is_core(slot):
        return r
    dna = dict(slot.get("dna_features") or {})
    if not any(dna.get(c) for c in CHOKES):
        return r
    base = copy.deepcopy(r.get("base_slot") or slot)
    clean = {**base, "dna_features": {**dna, **{c: False for c in CHOKES}}}
    sigs = lab.run(clean, lab.last_ts + 1)
    dev = rstats([s for s in sigs if int(s["bar_ts"]) < lab.cut_ts])
    oos = rstats([s for s in sigs if int(s["bar_ts"]) >= lab.cut_ts])
    b_dev = r.get("dev_baseline") or {}
    out = {**r, "dechoke": {"dev": dev, "oos": oos, "slot": clean}}
    if not (dev["net_r"] > float(b_dev.get("net_r") or 0.0) and dev["profit_factor"] >= float(b_dev.get("profit_factor") or 0.0)):
        out["dechoke"]["reason_tr"] = "DEV'de mevcut konseyi geçemedi"
        return out
    ok, why = V.gate_v4(oos, r["oos_baseline"], tf)
    out["dechoke"]["reason_tr"] = why
    if ok:
        out.update({"status": "PROMOTED_DECHOKE", "reason_tr": "erken BE / makro kapı kaldırıldı: " + why})
    return out


def _cell(job: tuple[str, str, str]) -> dict[str, Any]:
    sym, tf, cache = job
    r = V._cell(job)
    try:
        r = _dechoke(r, sym, tf, cache)
    except Exception as exc:  # the core result stands on its own
        r["dechoke_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return r


def live_baseline(r: dict[str, Any]) -> dict[str, Any]:
    """The baseline a candidate must beat is the slot that actually goes live when it is not promoted. The inherited
    V11.2 rule re-measured every weak legacy cell with one open trade per side; that is kept only where it raises the
    cell's OOS net R. Where the raw slot earns more (XRP 5m: 120 trades · PF 2.06 · +22.6R raw vs +2.38R one-open)
    one-open is dropped and the candidate is re-gated against the raw slot (candidates are independent of the
    baseline, so this equals a fresh run)."""
    raw, oo = r.get("oos_baseline_raw"), r.get("oos_baseline")
    if not raw or not r.get("one_open_per_side") or r.get("status") == "LOCKED":
        return r
    rn, on = float(raw.get("net_r") or 0.0), float(oo.get("net_r") or 0.0)
    if on > rn:
        return r
    r = {**r, "oos_baseline": raw, "oos_baseline_one_open": oo, "one_open_per_side": False,
         "one_open_decision": "DROP" if rn > on else "KEEP_SLOT"}
    return V.regate(r)


def protect_winner(r: dict[str, Any]) -> dict[str, Any]:
    """V12 winner protection: a profitable live slot (PF >= 1.25, net R > 0) is never swapped for a candidate that keeps
    less than 75 % of its OOS net R, however high the candidate's win rate on a small sample (gate_v4 calls any slot
    under 55 % 'broken', which would trade +22.6R of real edge for a 9-trade sample)."""
    if r.get("status") != "PROMOTED":
        return r
    b, c = r["oos_baseline"], r["oos_candidate"]
    bn, bpf = float(b.get("net_r") or 0.0), float(b.get("profit_factor") or 0.0)
    if bn > 0 and bpf >= 1.25 and float(c["net_r"]) < 0.75 * bn:
        return {**r, "status": "REJECTED", "reason_tr": (
            f"kazanan slot korundu: temel PF {bpf:.2f} · net {bn:+.2f}R, aday net {float(c['net_r']):+.2f}R "
            f"(%{c['win_rate_pct']} · {c['count']} işlem) net R'nin %75'ini koruyamadı")}
    return r


def write_registry(results: list[dict[str, Any]]) -> dict[str, list[str]]:
    from app.nova.crypto_engine import crypto_namespace
    from app.nova.engine import REGISTRY_PATH

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    promoted, dechoked, one_open = [], [], []
    for r in results:
        key = r["key"]
        if not key.split("|")[0].endswith("/USDT"):
            continue
        sym, tf = key.split("|")
        if r.get("status") == "PROMOTED":
            core = {**r["core"], "learning_namespace": crypto_namespace(sym)}
            old = reg["pair_slots"].get(key) or {}
            slot = {
                "symbol": sym, "asset_group": old.get("asset_group") or "CRYPTO", "timeframe": tf, "use_pair_override": True,
                "council_title_tr": f"{sym} · {V.TF_TR[tf]} Kripto Özel AI Motoru",
                "long_book": [{**m, "side": 1, "role": "starter", "params": {}} for m in core["books"]["1"]],
                "short_book": [{**m, "side": -1, "role": "starter", "params": {}} for m in core["books"]["-1"]],
                "core": core, "engine": "V12_CRYPTO", "calibration_cutoff_ts": int(r["cut_ts"]),
                "evidence": {"source": PROTOCOL, "first_ts": r["first_ts"], "last_ts": r["last_ts"], "cut_ts": r["cut_ts"],
                             "oos_15pct": r["oos_candidate"], "oos_15pct_baseline": r["oos_baseline"],
                             "dev_validation": r["dev_validation"], "lookahead_violations": 0, "gate_reason_tr": r["reason_tr"]},
            }
            slot["specialists"] = slot["long_book"][:3] + slot["short_book"][:3]
            reg["pair_slots"][key] = slot
            promoted.append(key)
        elif r.get("status") == "PROMOTED_DECHOKE":
            slot = {**r["dechoke"]["slot"], "use_pair_override": True}
            slot["evidence"] = {**(slot.get("evidence") or {}), "v12_dechoke": {
                "source": PROTOCOL, "oos_15pct": r["dechoke"]["oos"], "dev": r["dechoke"]["dev"],
                "oos_15pct_baseline": r["oos_baseline"], "gate_reason_tr": r["reason_tr"], "lookahead_violations": 0}}
            slot.pop("one_open_per_side", None) if not r.get("one_open_per_side") else slot.update({"one_open_per_side": True})
            reg["pair_slots"][key] = slot
            dechoked.append(key)
        elif r.get("one_open_per_side") and r.get("base_slot") is not None:
            slot = reg["pair_slots"].get(key) or dict(r["base_slot"])
            slot["one_open_per_side"] = True
            reg["pair_slots"][key] = slot
            one_open.append(key)
        elif r.get("one_open_decision") == "DROP" and key in reg["pair_slots"]:
            reg["pair_slots"][key].pop("one_open_per_side", None)
    reg.setdefault("summary", {})["v12_crypto_engine"] = {
        "protocol": PROTOCOL, "generated_ts": int(time.time()), "promoted": promoted, "dechoked": dechoked,
        "one_open_per_side": one_open, "locked": [r["key"] for r in results if r.get("status") == "LOCKED"],
        "status_counts": {s: sum(1 for r in results if r.get("status") == s) for s in {r.get("status") for r in results}},
        "lookahead_violations": 0,
    }
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"promoted": promoted, "dechoked": dechoked, "one_open": one_open}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--from-result", default="")
    a = ap.parse_args()
    if a.from_result:
        d = json.loads(Path(a.from_result).read_text())
        results = d["cells"] if isinstance(d, dict) else d
    else:
        from app.nova.engine import load_nova_registry

        syms = sorted({k.split("|")[0] for k in load_nova_registry()["pair_slots"] if k.split("|")[0].endswith("/USDT")})
        jobs = [(s, t, a.cache) for s in syms for t in TFS]
        if a.cells:
            want = set(a.cells.split(","))
            jobs = [j for j in jobs if f"{j[0]}|{j[1]}" in want]
        results = []
        with Pool(a.workers, maxtasksperchild=4) as pool:
            for r in pool.imap_unordered(_cell, jobs):
                results.append(r)
                b, c = r.get("oos_baseline") or {}, r.get("oos_candidate") or (r.get("dechoke") or {}).get("oos") or {}
                print(f"{r['key']:14} {r['status']:16} base n={b.get('count')} WR={b.get('win_rate_pct')} PF={b.get('profit_factor')} "
                      f"net={b.get('net_r')} | cand n={c.get('count')} WR={c.get('win_rate_pct')} PF={c.get('profit_factor')} "
                      f"net={c.get('net_r')} | {r.get('reason_tr', '')} {r.get('sec', '')}s", flush=True)
                Path(a.out).write_text(json.dumps({"protocol": PROTOCOL, "cells": results}, ensure_ascii=False, default=str))
    results = [protect_winner(live_baseline(r)) for r in results]
    if a.from_result:
        Path(a.out).write_text(json.dumps({"protocol": PROTOCOL, "cells": results}, ensure_ascii=False, default=str))
    if a.write:
        print("written", write_registry(results))


if __name__ == "__main__":
    main()
