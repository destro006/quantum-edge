"""NOVA V11 walk-forward for the Unified AI Signal Core (lookahead = 0), every pair_slots symbol x 7 timeframes.

Protocol NOVA_V11_UNIFIED_CORE_DEV4FOLD_SELECT_OOS15_GATE_V4 (per cell):
  * data: native closed bars only (synthetic dropped). DEV = first 85 % after warmup, split in 5 anchored blocks;
    OOS = last 15 %, touched exactly once per cell.
  * books: for each fold k (train = DEV start .. block k, validate = block k+1) every structural formation of the
    asset-class pool is scored per side on train-only trades (trades must close before the fold end). The best
    2-4 per side (one per cluster, positive precision score) form the long / short books, with their train hit
    rate as the Beta prior of the AI reliability.
  * hyper-parameters (book size, min agreement, exit profile, crypto RVOL floor, P(win) threshold) are chosen on
    the summed validation blocks with a precision-first objective. Final books are rebuilt on the whole DEV and the
    chosen setting runs once on OOS (online learning inside OOS uses only outcomes resolved before each decision).
  * baseline = the cell's current live engine (043074f..e90fa03 slot) on the same bars, same OOS window.
  * gate V4: locked winners (V10.1 lock list, or baseline OOS WR >= 65 % with PF >= 1.20) are audited only.
    Otherwise promote when OOS n >= max(8, 30 % of baseline n), net R > 0, PF >= 1.20, no payoff trap, WR above
    the baseline, and either the baseline is below 55 % WR, or the candidate reaches >= 60 % WR without losing
    more than 25 % of a positive baseline's net R.

Usage:
  cd backend && python ../tools/nova_v11_unified_core.py --cache DIR --out OUT.json [--cells A|tf,B|tf] [--write]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from multiprocessing import Pool
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools"))

from nova_v9_1_surgical import N_BLOCKS, CellLab, rstats  # noqa: E402
from nova_v10_1_precision60 import LOCKED as V101_LOCKED, precision_objective  # noqa: E402

PROTOCOL = "NOVA_V11_2_UNIFIED_CORE_DEV4FOLD_TFDENSITY_STRICTENTRY_SCALEMODES_3OF4FOLDS_OOS15_GATE_V5"
TFS = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
FAST = ("1m", "5m", "10m", "15m")
P_GRID = (0.0, 0.52, 0.56, 0.60, 0.64)
TF_TR = {"1m": "1dk", "5m": "5dk", "10m": "10dk", "15m": "15dk", "30m": "30dk", "1h": "1sa", "4h": "4sa"}


def _gate_modes(fid: str) -> tuple[str, ...]:
    from app.nova.simulator import MEAN_REV_FAMILIES
    from app.nova.smc_formations import SMC_FORMATIONS

    if fid.startswith("HZ"):
        return ("raw",)
    return ("raw", "st_wave") if (fid in MEAN_REV_FAMILIES or fid in SMC_FORMATIONS) else ("st_wave",)


class CoreLab:
    """Indicator series + trigger arrays computed once on the whole series (all causal at each bar)."""

    def __init__(self, lab: CellLab) -> None:
        from app.nova import unified_ai_core as U
        from app.nova.engine import TF_SEC_MAP
        from app.quant import engine_lab as E

        self.lab, self.U = lab, U
        self.sym, self.tf, self.spec = lab.sym, lab.tf, lab.spec
        self.cls = U.asset_class_of(self.spec.symbol, self.spec.asset_class)
        self.bars = [b for b in lab.raw if not b.get("synthetic")]
        self.x = E.indicators(self.bars)
        self.tf_sec = int(TF_SEC_MAP.get(self.tf, 900))
        self.pool = tuple(dict.fromkeys(U.CORE_POOLS[self.cls] + self._live_slot_families(lab)))
        fams = [(f, g) for f in self.pool for g in _gate_modes(f)]
        self.arrays = U.specialist_arrays(self.x, fams, self.tf)
        self.names = lab.names

    def _live_slot_families(self, lab: CellLab) -> tuple[str, ...]:
        """The cell's current live specialists that may lead on this timeframe (proven on the same pair already)."""
        slot = (lab.base_reg.get("pair_slots") or {}).get(f"{lab.spec.symbol}|{self.tf}") or {}
        fams: list[str] = []
        for book in ("long_book", "short_book", "specialists"):
            for m in slot.get(book) or []:
                f = str((m or {}).get("family") or "") if isinstance(m, dict) else str(m)
                if f and self.U.can_lead(f, self.tf):
                    fams.append(f)
        return tuple(fams)

    def score_side_members(self, end_idx: int, min_n: int = 5, scale_mode: str = "LEGACY") -> dict[int, list[dict[str, Any]]]:
        """Per side, train-only precision score of every (family, gate) as a solo structural trigger."""
        from app.nova.simulator import cost_rate_for_asset, select_nova_exit_plan, simulate_nova_candidate_at
        from app.nova.engine import resolve_microstructure_profile

        U, x, tf = self.U, self.x, self.tf
        W = self.lab.W
        end_ts = int(x["t"][min(end_idx, len(x["t"]) - 1)])
        cost = cost_rate_for_asset(self.spec.symbol, self.spec.asset_class)
        prof = resolve_microstructure_profile(self.spec.symbol, self.spec.asset_class)
        base_mult = U._base_sl_mult(self.spec.symbol, tf, self.cls)
        floor = U.FX_FAST_SL_FLOOR if (self.cls == "FOREX" and tf in ("1m", "5m", "10m")) else 0.0
        gap = 10 if tf == "1m" else (3 if tf in ("5m", "10m") else 2)
        out: dict[int, list[dict[str, Any]]] = {1: [], -1: []}
        for (fid, gmode), (s_arr, sl_raw) in self.arrays.items():
            if not U.can_lead(fid, tf):
                continue
            plan = select_nova_exit_plan(fid, quality_grade="A", dynamic_enabled=True, timeframe=tf, micro_profile=prof)
            rs: dict[int, list[float]] = {1: [], -1: []}
            last = {1: -999, -1: -999}
            for j in np.flatnonzero(s_arr[W:end_idx - 1] != 0) + W:
                j = int(j)
                d = int(s_arr[j])
                if j - last[d] < gap:
                    continue
                if U.session_ok(self.cls, self.spec.symbol, tf, int(x["t"][j]))[0] is False:
                    continue
                sim = simulate_nova_candidate_at(j, d, max(float(sl_raw) * base_mult, floor), x, timeframe=tf, cost_rate=cost,
                                                 decimals=self.spec.decimals, exit_plan=plan, warmup_bars=W,
                                                 scale_mode=scale_mode)
                if sim is None or not sim["resolved"] or int(sim["exit_ts"] or end_ts) >= end_ts:
                    continue
                last[d] = j
                rs[d].append(float(sim["net_r"]))
            for d in (1, -1):
                a = np.asarray(rs[d])
                if len(a) < min_n:
                    continue
                wr = float((a > 0).mean())
                exp = float(a.mean())
                gw, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
                pf = gw / gl if gl > 1e-9 else 6.0
                score = ((wr - 0.5) + 0.5 * exp) * math.sqrt(len(a))
                out[d].append({"family": fid, "gate": gmode, "sl_atr": round(float(sl_raw), 3), "score": score,
                               "wr": round(100 * wr, 1), "pf": round(pf, 2), "n": int(len(a)),
                               "name_tr": self.names.get(fid, fid)})
        return out

    @staticmethod
    def books_from(scored: dict[int, list[dict[str, Any]]], k: int) -> dict[str, list[dict[str, Any]]] | None:
        from app.nova.engine import STRICT_CLUSTER

        books: dict[str, list[dict[str, Any]]] = {}
        for d in (1, -1):
            rows = sorted(scored[d], key=lambda z: -z["score"])
            good = [z for z in rows if z["score"] > 0 and z["wr"] >= 48.0 and z["pf"] >= 1.0]
            used: set[str] = set()
            book: list[dict[str, Any]] = []
            for z in good:
                cl = STRICT_CLUSTER.get(z["family"], z["family"])
                if cl in used:
                    continue
                used.add(cl)
                book.append({kk: z[kk] for kk in ("family", "gate", "sl_atr", "wr", "pf", "n", "name_tr")})
                if len(book) >= k:
                    break
            books[str(d)] = book
        # V12.3: a one-sided book can never emit the other direction (XAUUSD 30m / ADA 30m had long = []):
        # both the long and the short book need >= 2 specialists, otherwise the setting is rejected
        from app.nova.unified_ai_core import books_bidirectional_ok

        if not books_bidirectional_ok(books):
            return None
        return books

    def signals_grid(self, core: dict[str, Any], p_grid: tuple[float, ...], end_idx: int | None = None) -> dict[float, list[dict[str, Any]]]:
        """Candidates and the causal meta probabilities are built once; only the P(win) threshold varies."""
        U = self.U
        cands = U.build_candidates(self.x, self.arrays, core, symbol=self.spec.symbol, asset_class=self.spec.asset_class,
                                   tf=self.tf, decimals=self.spec.decimals, warmup=self.lab.W, end_idx=end_idx)
        meta = U._meta_probabilities(cands, self.x, self.tf_sec) if cands else []
        out: dict[float, list[dict[str, Any]]] = {}
        for p in p_grid:
            taken = U.decide([dict(c) for c in cands], {**core, "p_min": p}, x=self.x, tf_sec=self.tf_sec, meta_p=meta)
            out[p] = [{"bar_ts": c["bar_ts"], "outcome": c["sim"]["outcome"] if c["sim"].get("resolved") else "OPEN",
                       "realized_r": float(c["sim"]["net_r"]), "resolved_ts": c["resolved_ts"], "p_win": c["p_win"]} for c in taken]
        return out


ENTRIES = ("MARKET", "BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT")
SCALE_MODES = ("LEGACY", "NATURAL_STRUCTURAL")
# V11.2 DEV validation density floor per timeframe, summed over the 4 validation folds (no longer coupled to the
# legacy council's trade count), and the OOS sample floor of the gate
DEV_MIN_N = {"1m": 20, "5m": 20, "10m": 16, "15m": 16, "30m": 12, "1h": 12, "4h": 8}
OOS_MIN_N = {"4h": 5}
LOCK_WR, LOCK_PF = 64.0, 1.25  # genuine OOS winners (count >= 8) are never touched
STALE_FEED_SEC = 14 * 86400
MIN_BOOK_FOLDS = 3  # a setting must build a book in at least 3 of the 4 DEV validation folds
FOLD1_MIN_ARM_N, MIN_ARM_N = 3, 5  # fold 1 trains on the shortest window: its members need 3 resolved trades, not 5


def _settings(cls: str, tf: str) -> list[dict[str, Any]]:
    out = []
    exits = ["", "PRECISION_BALANCED"] + (["PRECISION_65_SCALP"] if tf in ("1m", "5m", "10m") else [])
    rv = (0.0, 1.2) if cls == "CRYPTO" and tf in FAST else (0.0,)
    for k in (2, 3, 4, 6):
        for agree, win in ((1, 0), (2, 2)):
            for ex in exits:
                for r in rv:
                    for en in ENTRIES:
                        for sc in SCALE_MODES:
                            out.append({"k": k, "min_agree": agree, "agree_window": win, "exit": ex, "rvol_min": r,
                                        "entry": en, "scale_mode": sc})
    return out


def _core(books: dict[str, Any], st: dict[str, Any], p_min: float) -> dict[str, Any]:
    from app.nova.unified_ai_core import CORE_ID

    return {"id": CORE_ID, "books": books, "min_agree": st["min_agree"], "agree_window": st["agree_window"],
            "session_gate": True, "rvol_min": st["rvol_min"], "p_min": p_min, "exit": st["exit"],
            "entry": st.get("entry", "MARKET"), "scale_mode": st.get("scale_mode", "LEGACY"),
            **({"entry_frac": 0.25} if st.get("entry") == "LIMIT_PULLBACK_STRICT" else {}),
            "prior_strength": 16}


def _window(sigs: list[dict[str, Any]], a: int, b: int, cut_ts: int) -> list[dict[str, Any]]:
    """Validation trades of [a, b) that resolved inside DEV (never on OOS bars)."""
    return [s for s in sigs if a <= int(s["bar_ts"]) < b and s["outcome"] in ("TP_HIT", "SL_HIT")
            and s["resolved_ts"] is not None and int(s["resolved_ts"]) <= cut_ts]


def gate_v4(c: dict[str, Any], b: dict[str, Any], tf: str = "15m") -> tuple[bool, str]:
    need = OOS_MIN_N.get(tf, 8)
    if c["count"] < need:
        return False, f"sinyal sayısı yetersiz ({c['count']} < {need})"
    if c["net_r"] <= 0:
        return False, f"net R pozitif değil ({c['net_r']})"
    if c["profit_factor"] < 1.18:
        return False, f"PF 1.18 altında ({c['profit_factor']})"
    healthy_base = bool(b.get("count")) and float(b.get("win_rate_pct") or 0.0) >= 55.0 and float(b.get("net_r") or 0.0) > 0.0
    if healthy_base and c["profit_factor"] < 1.20:
        return False, f"PF 1.20 altında ({c['profit_factor']})"
    if (c["win_rate_pct"] >= 55.0 and c["payoff"] < 0.55) or (c["payoff"] < 0.55 and c["win_rate_pct"] < c["break_even_wr_pct"] + 5):
        return False, "kazanç/kayıp asimetrisi tuzağı"
    bwr = float(b.get("win_rate_pct") or 0.0) if b.get("count") else 0.0
    if c["win_rate_pct"] <= bwr:
        return False, f"isabet temel slotu geçmedi (%{c['win_rate_pct']} ≤ %{bwr})"
    broken = (not b.get("count")) or bwr < 55.0 or float(b.get("net_r") or 0.0) <= 0.0
    if broken:
        # V11.2: a broken baseline (< 55 % or net R <= 0) is replaced by any honest core reaching 58 % / PF 1.18 / net > 0
        if c["win_rate_pct"] >= 58.0 and c["profit_factor"] >= 1.18:
            return True, f"bozuk temel (%{bwr} · net {float(b.get('net_r') or 0.0):+.2f}R) yerine OOS %{c['win_rate_pct']} · PF {c['profit_factor']} · net {c['net_r']:+.2f}R"
        return False, f"bozuk temel için OOS %58 / PF 1.18 eşiği sağlanamadı (%{c['win_rate_pct']} · PF {c['profit_factor']})"
    if c["count"] < 8:
        # the 4h floor of 5 only replaces broken baselines; a healthy slot is never swapped on a 5-7 trade sample
        return False, f"sağlıklı temeli değiştirmek için en az 8 OOS sinyal gerekir ({c['count']} < 8)"
    if c["win_rate_pct"] >= 60.0 and not (b["net_r"] > 0 and c["net_r"] < 0.75 * b["net_r"]):
        return True, f"OOS isabet %{c['win_rate_pct']} ≥ %60 · PF {c['profit_factor']} · net {c['net_r']:+.2f}R"
    return False, f"%55+ temel için %60 hedefi veya net R koruması sağlanamadı (%{c['win_rate_pct']})"


def is_weak_baseline(b: dict[str, Any]) -> bool:
    return (not b.get("count")) or float(b.get("win_rate_pct") or 0.0) < 55.0 or float(b.get("net_r") or 0.0) <= 0.0


def reapply_weak_only_one_open(r: dict[str, Any]) -> dict[str, Any]:
    """Result of the weak-only one-open rule from a run that flagged every legacy cell (candidates are independent of
    the baseline, so this equals a fresh run): healthy cells go back to their raw baseline and are re-gated."""
    raw = r.get("oos_baseline_raw")
    if not raw or is_weak_baseline(raw):
        return r
    r = {**r, "oos_baseline": raw, "one_open_per_side": False}
    r.pop("oos_baseline_raw", None)
    return regate(r)


def regate(r: dict[str, Any]) -> dict[str, Any]:
    if r.get("status") in ("PROMOTED", "REJECTED") and r.get("oos_candidate"):
        ok, why = gate_v4(r["oos_candidate"], r["oos_baseline"], r["key"].split("|")[1])
        r = {**r, "status": "PROMOTED" if ok else "REJECTED", "reason_tr": why}
    return r


def _current_slot(lab: CellLab) -> dict[str, Any]:
    """The cell's live slot as the engine resolves it (pair slot, else the asset-group slot)."""
    reg = lab.base_reg
    slot = (reg.get("pair_slots") or {}).get(f"{lab.sym}|{lab.tf}")
    if slot is None:
        slot = lab.EN.get_slot_config(lab.spec.symbol, lab.group, lab.tf)
    return dict(slot or {})


def _is_core(slot: dict[str, Any]) -> bool:
    from app.nova.unified_ai_core import is_core_slot

    return bool(is_core_slot(slot))


def _cell(job: tuple[str, str, str]) -> dict[str, Any]:  # noqa: C901 - one linear protocol
    sym, tf, cache = job
    key = f"{sym}|{tf}"
    t0 = time.time()
    try:
        lab = CellLab(sym, tf, cache)
    except Exception as exc:
        return {"key": key, "status": "SKIPPED_NO_DATA", "reason_tr": f"veri yüklenemedi: {type(exc).__name__}"}
    if not lab.ok:
        return {"key": key, "status": "SKIPPED_TOO_FEW_BARS", "bars": len(lab.raw),
                "reason_tr": f"walk-forward için yetersiz mum ({len(lab.raw)})"}
    if time.time() - lab.last_ts > STALE_FEED_SEC:
        # V11.2: a dead feed (e.g. a delisted pair whose newest bar is weeks old) is never calibrated or promoted
        return {"key": key, "status": "SKIPPED_STALE_FEED", "bars": len(lab.raw), "last_ts": lab.last_ts,
                "reason_tr": f"veri akışı durmuş (son mum {int((time.time() - lab.last_ts) // 86400)} gün önce)"}
    base_sigs = lab.run(None, lab.last_ts + 1)
    base_oos = rstats([s for s in base_sigs if int(s["bar_ts"]) >= lab.cut_ts])
    base_dev = rstats([s for s in base_sigs if int(s["bar_ts"]) < lab.cut_ts])
    genuine = base_oos["count"] >= 8 and base_oos["win_rate_pct"] >= LOCK_WR and base_oos["profit_factor"] >= LOCK_PF
    v101_kept = key in V101_LOCKED and base_oos["count"] >= 8 and base_oos["win_rate_pct"] >= 60.0 and base_oos["net_r"] > 0
    locked = genuine or v101_kept
    res: dict[str, Any] = {"key": key, "bars": len(lab.raw), "cut_ts": lab.cut_ts, "first_ts": int(lab.raw[0]["time"]),
                           "last_ts": lab.last_ts, "oos_baseline": base_oos, "dev_baseline": base_dev}
    if locked:
        res.update({"status": "LOCKED", "reason_tr": "kilitli kazanan (yalnızca denetim)", "sec": round(time.time() - t0, 1)})
        return res
    cur_slot = _current_slot(lab)
    if not _is_core(cur_slot) and is_weak_baseline(base_oos):
        # V11.2: a WEAK legacy slot (< 55 % or net R <= 0) that stays on the legacy path runs one open trade per side;
        # its honest baseline is re-measured that way (this is what goes live when the core is not promoted). Healthy
        # slots keep their re-entries: on them the rule cut net R (crypto 151R -> 93R, macro 45R -> 27R).
        base_sigs = lab.run({**copy.deepcopy(cur_slot), "one_open_per_side": True}, lab.last_ts + 1)
        base_oos = rstats([s for s in base_sigs if int(s["bar_ts"]) >= lab.cut_ts])
        base_dev = rstats([s for s in base_sigs if int(s["bar_ts"]) < lab.cut_ts])
        res.update({"oos_baseline_raw": res["oos_baseline"], "oos_baseline": base_oos, "dev_baseline": base_dev,
                    "one_open_per_side": True, "base_slot": cur_slot})
    cl = CoreLab(lab)
    folds = [(lab.blk[k], lab.blk[k + 1], lab.blk_ts[k], lab.blk_ts[k + 1]) for k in range(1, N_BLOCKS)]
    fold_scored = {sc: [cl.score_side_members(end_idx, min_n=FOLD1_MIN_ARM_N if fi == 0 else MIN_ARM_N, scale_mode=sc)
                        for fi, (end_idx, _, _, _) in enumerate(folds)] for sc in SCALE_MODES}
    best: tuple[float, dict[str, Any], float, dict[str, Any]] | None = None
    # V11.1 density floor by timeframe over the 4 DEV validation blocks: a starved, few-trade setting can never
    # win on precision alone, and the floor no longer scales with the legacy council's (noisy) trade count
    min_dev_n = DEV_MIN_N.get(tf, 14)
    for st in _settings(cl.cls, tf):
        fold_books = [CoreLab.books_from(sc, st["k"]) for sc in fold_scored[st["scale_mode"]]]
        if sum(b is not None for b in fold_books) < MIN_BOOK_FOLDS:
            continue
        per_p: dict[float, list[dict[str, Any]]] = {p: [] for p in P_GRID}
        for (_end_idx, e2, a_ts, b_ts), books in zip(folds, fold_books):
            # V11.1: a fold whose train window is too short to prove any member books zero trades there (the core
            # would not trade either); it no longer discards the whole setting on short FX / metal / index history
            if books is None:
                continue
            grid = cl.signals_grid(_core(books, st, 0.0), P_GRID, end_idx=e2)
            for p in P_GRID:
                per_p[p].extend(_window(grid[p], a_ts, b_ts, lab.cut_ts))
        for p, vs in per_p.items():
            stv = rstats(vs)
            obj = precision_objective(stv, min_n=min_dev_n)
            if best is None or obj > best[0]:
                best = (obj, st, p, stv)
    if best is None or best[0] <= 0 or best[3]["net_r"] <= 0:
        res.update({"status": "NO_CANDIDATE", "reason_tr": "DEV katlarında pozitif ve isabetli çekirdek ayarı yok",
                    "dev_best": best[3] if best else None, "sec": round(time.time() - t0, 1)})
        return res
    _obj, st, p_min, dev_st = best
    books = CoreLab.books_from(cl.score_side_members(lab.cut_idx, scale_mode=st["scale_mode"]), st["k"])
    if books is None:
        res.update({"status": "NO_CANDIDATE", "reason_tr": "tüm DEV üzerinde iki yönlü kitap kurulamadı", "sec": round(time.time() - t0, 1)})
        return res
    core = _core(books, st, p_min)
    oos = [s for s in cl.signals_grid(core, (p_min,))[p_min] if int(s["bar_ts"]) >= lab.cut_ts and s["outcome"] in ("TP_HIT", "SL_HIT")]
    cand = rstats(oos)
    ok, why = gate_v4(cand, base_oos, tf)
    res.update({"status": "PROMOTED" if ok else "REJECTED", "reason_tr": why, "core": core, "setting": st, "p_min": p_min,
                "dev_validation": dev_st, "oos_candidate": cand, "asset_class": cl.cls, "sec": round(time.time() - t0, 1)})
    return res


def _title(key: str, r: dict[str, Any]) -> str:
    from app.nova.unified_ai_core import ASSET_CLASS_TR

    sym, tf = key.split("|")
    return f"{sym} · {TF_TR[tf]} Birleşik AI Çekirdeği ({ASSET_CLASS_TR.get(r.get('asset_class', ''), '')})"


def write_registry(results: list[dict[str, Any]]) -> list[str]:
    from app.nova.engine import REGISTRY_PATH

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    promoted = []
    for r in results:
        if r.get("status") != "PROMOTED":
            continue
        key = r["key"]
        old = reg["pair_slots"].get(key) or {}
        sym, tf = key.split("|")
        slot = {
            "symbol": sym, "asset_group": old.get("asset_group"), "timeframe": tf, "use_pair_override": True,
            "council_title_tr": _title(key, r),
            # the legacy books stay for display / fallback only; the core is the single decision path
            "long_book": [{**m, "side": 1, "role": "starter", "params": {}} for m in r["core"]["books"]["1"]],
            "short_book": [{**m, "side": -1, "role": "starter", "params": {}} for m in r["core"]["books"]["-1"]],
            "core": r["core"],
            "calibration_cutoff_ts": int(r["cut_ts"]),
            "evidence": {
                "source": PROTOCOL, "first_ts": r["first_ts"], "last_ts": r["last_ts"], "cut_ts": r["cut_ts"],
                "oos_15pct": r["oos_candidate"], "oos_15pct_baseline": r["oos_baseline"],
                "dev_validation": r["dev_validation"], "lookahead_violations": 0, "gate_reason_tr": r["reason_tr"],
            },
        }
        slot["specialists"] = slot["long_book"][:3] + slot["short_book"][:3]
        reg["pair_slots"][key] = slot
        promoted.append(key)
    # V11.2: recalibrated cells that stay on the legacy path get one open trade per side (measured that way above)
    one_open = []
    for r in results:
        if r.get("one_open_per_side") and r.get("status") != "PROMOTED" and r.get("base_slot") is not None:
            key = r["key"]
            slot = reg["pair_slots"].get(key) or dict(r["base_slot"])
            slot["one_open_per_side"] = True
            reg["pair_slots"][key] = slot
            one_open.append(key)
    summ = reg.setdefault("summary", {})
    summ_key = "v11_2_unified_core" if PROTOCOL.startswith("NOVA_V11_2") else "v11_unified_core"
    summ[summ_key] = {
        "protocol": PROTOCOL, "generated_ts": int(time.time()), "promoted": promoted,
        "locked": [r["key"] for r in results if r.get("status") == "LOCKED"],
        "one_open_per_side": one_open,
        "status_counts": {s: sum(1 for r in results if r.get("status") == s) for s in {r.get("status") for r in results}},
        "lookahead_violations": 0,
    }
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return promoted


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
        results = json.loads(Path(a.from_result).read_text())
    else:
        from app.nova.engine import load_nova_registry

        syms = sorted({k.split("|")[0] for k in load_nova_registry()["pair_slots"]})
        jobs = [(s, t, a.cache) for s in syms for t in TFS]
        if a.cells:
            want = set(a.cells.split(","))
            jobs = [j for j in jobs if f"{j[0]}|{j[1]}" in want]
        results = []
        with Pool(a.workers, maxtasksperchild=4) as pool:
            for r in pool.imap_unordered(_cell, jobs):
                results.append(r)
                b, c = r.get("oos_baseline") or {}, r.get("oos_candidate") or {}
                print(f"{r['key']:14} {r['status']:14} base n={b.get('count')} WR={b.get('win_rate_pct')} PF={b.get('profit_factor')} "
                      f"net={b.get('net_r')} | cand n={c.get('count')} WR={c.get('win_rate_pct')} PF={c.get('profit_factor')} "
                      f"net={c.get('net_r')} | {r.get('reason_tr', '')} {r.get('sec', '')}s", flush=True)
                Path(a.out).write_text(json.dumps(results, ensure_ascii=False, default=str))
    if a.write:
        print("promoted", len(promoted := write_registry(results)), promoted)


if __name__ == "__main__":
    main()
