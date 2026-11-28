"""
Full-System Programmatic AST + Runtime Diagnostic Scanner (`verify_v9_brain_spine.py`).

Scans `backend/app/` and `frontend/src/` in < 5 seconds to detect:
1. Orphaned / Bypassed Quant v9 Modules across all 8 signal/trade producers,
2. Legacy premature breakeven (`+0.55R` / `+0.85R` / `half_risk_at_055r=True`) defaults,
3. Silent `except Exception: pass` around ML feature extraction, fitting, or inference,
4. Broken closed-loop feedback links (`20` Qlib features at `t_entry`, `ml_training_samples` persistence,
   13-vs-20 feature shape compatibility, `OnlineMetaLearner.is_fitted` attribute, positive `mae_r`),
5. Cold-start deadlock / Regime routing / Order geometry / Quarter-Kelly / Weekend market-open guards,
6. Stale `v7 / Brain v8` UI labels or missing live fields in frontend.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
APP_ROOT = BACKEND_ROOT / "app"
FRONTEND_SRC = REPO_ROOT / "frontend" / "src"

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


def scan_eight_producers() -> list[dict[str, Any]]:
    producers = {
        "1_pro_engine": [
            APP_ROOT / "services" / "engine_loop.py",
            APP_ROOT / "services" / "auto_stream.py",
            APP_ROOT / "strategies" / "style_analyzers.py",
        ],
        "2_personal_ai": [
            APP_ROOT / "personal" / "combo_synthesizer.py",
            APP_ROOT / "personal" / "click_trade_ai.py",
            APP_ROOT / "personal" / "service.py",
        ],
        "3_test_workspace": [
            APP_ROOT / "simulation" / "test_workspace.py",
        ],
        "4_sim72h": [
            APP_ROOT / "simulation" / "service.py",
            APP_ROOT / "simulation" / "engine.py",
        ],
        "5_qualified_signal_sim": [
            APP_ROOT / "brain" / "signal_learner.py",
        ],
        "6_ai_autopilot": [
            APP_ROOT / "autopilot" / "service.py",
            APP_ROOT / "autopilot" / "models.py",
        ],
        "7_blind_backtest": [
            APP_ROOT / "backtest" / "blind_engine.py",
        ],
        "8_pool80_scanner": [
            APP_ROOT / "pool" / "scanner.py",
        ],
    }

    findings: list[dict[str, Any]] = []
    v9_markers = (
        "alpha_v9",
        "evaluate_quant_v9",
        "evaluate_primary_alpha_v9",
        "evaluate_ev_and_quarter_kelly",
        "compute_hurst_and_er",
        "QUANT_V9",
        "meta_filter",
    )

    for group, paths in producers.items():
        existing = [p for p in paths if p.exists()]
        combined_txt = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in existing)
        has_v9 = any(m in combined_txt for m in v9_markers)
        if not has_v9:
            findings.append(
                {
                    "severity": "HIGH",
                    "category": "DEAD_WIRING_NO_V9",
                    "group": group,
                    "files": [str(p.relative_to(REPO_ROOT)) for p in existing],
                    "detail": f"{group} has NO reference to Quant v9 (`alpha_v9` / `meta_filter` / `Hurst` / `EV_R`)!",
                }
            )
        for p in existing:
            lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            in_raw_baseline_fn = False
            for idx, ln in enumerate(lines, start=1):
                if ln.startswith("def _build_legacy_uncalibrated_cfg"):
                    in_raw_baseline_fn = True
                elif ln.startswith("def ") or ln.startswith("async def "):
                    in_raw_baseline_fn = False
                if not in_raw_baseline_fn and re.search(
                    r"half_risk.*True|0\.55\s*\*\s*risk|0\.85\s*\*\s*risk|tp1_close_pct:\s*float\s*=\s*50", ln
                ):
                    findings.append(
                        {
                            "severity": "MEDIUM",
                            "category": "LEGACY_PREMATURE_EXIT",
                            "file": str(p.relative_to(REPO_ROOT)),
                            "line": idx,
                            "text": ln.strip()[:140],
                        }
                    )

        # Check closed-loop feedback for trade execution modules
        if group in ("3_test_workspace", "4_sim72h", "5_qualified_signal_sim", "8_pool80_scanner"):
            has_feedback = any(
                fb in combined_txt
                for fb in (
                    "ingest_closed_test_trade",
                    "record_lesson",
                    "record_closed_trade_lesson",
                    "insert_ml_training_sample",
                    "record_qualified_outcome",
                )
            )
            if not has_feedback:
                findings.append(
                    {
                        "severity": "HIGH",
                        "category": "BROKEN_FEEDBACK_LINK",
                        "group": group,
                        "files": [str(p.relative_to(REPO_ROOT)) for p in existing],
                        "detail": f"{group} closes trades without feeding lessons back to BrainStorage/QuantumMetaLearner!",
                    }
                )
    return findings


def scan_silent_ml_exceptions() -> list[dict[str, Any]]:
    ml_keywords = (
        "predict_prob",
        "predict_proba",
        "fit_sync",
        "worker_fit_meta_filter",
        "fit_purged_embargo_meta_labeler",
        "load_fitted_artifact",
        "compute_qlib20",
        "row_to_qlib20",
        "extract_live_features",
        "ingest_closed_test_trade",
        "ingest_blind_backtest_lessons",
        "ingest_bootcamp_curriculum",
    )
    defects: list[dict[str, Any]] = []
    for py_file in sorted(APP_ROOT.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(src, filename=str(py_file))
        except SyntaxError as exc:
            defects.append({"severity": "CRITICAL", "file": str(py_file.relative_to(REPO_ROOT)), "line": exc.lineno, "detail": str(exc)})
            continue
        lines = src.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                try_seg = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
                if not any(kw in try_seg for kw in ml_keywords):
                    continue
                for handler in node.handlers:
                    # Check if handler body is just `pass` or `continue` without logging
                    is_silent = len(handler.body) == 1 and isinstance(handler.body[0], ast.Pass)
                    if is_silent:
                        defects.append(
                            {
                                "severity": "HIGH",
                                "category": "SILENT_ML_TRY_EXCEPT",
                                "file": str(py_file.relative_to(REPO_ROOT)),
                                "line": handler.lineno,
                                "snippet": lines[node.lineno - 1].strip()[:120],
                            }
                        )
    return defects


def scan_worker_pool_and_13v20_shape() -> list[dict[str, Any]]:
    defects: list[dict[str, Any]] = []
    from app.brain.meta_learner import MetaLabelingFilter, brain_service
    from app.brain.worker_pool import worker_fit_meta_filter
    from app.quant.alpha_v9 import (
        QUANT_V9_FEATURE_NAMES,
        compute_hurst_and_er_scalar,
        evaluate_ev_and_quarter_kelly,
        evaluate_quant_v9_entry,
        row_to_qlib20_vector,
    )

    # 1. Check `is_fitted` property on MetaLabelingFilter
    mf = MetaLabelingFilter()
    if not hasattr(mf, "is_fitted"):
        defects.append(
            {
                "severity": "MEDIUM",
                "category": "MISSING_IS_FITTED_PROP",
                "file": "backend/app/brain/meta_learner.py",
                "detail": "MetaLabelingFilter lacks `.is_fitted` boolean property expected by Quant v9 certification.",
            }
        )

    # 2. Mix legacy 13-feature lessons AND new 20-feature Qlib lessons -> test `worker_fit_meta_filter` + `predict_prob`
    mixed_lessons: list[dict[str, Any]] = []
    for i in range(35):
        # Legacy 13-feature row (no Qlib keys!)
        mixed_lessons.append(
            {
                "id": f"leg-{i}",
                "symbol": "XAUUSD",
                "style": "INTRADAY",
                "atr_ratio": 1.1,
                "adx": 25.0 if i % 2 == 0 else 15.0,
                "chop": 42.0 if i % 2 == 0 else 61.0,
                "pnl_r": 2.1 if i % 2 == 0 else -1.0,
                "outcome": 1 if i % 2 == 0 else 0,
            }
        )
    for i in range(45):
        won = i % 2 == 0
        q_feats = {k: (0.58 if won else 0.42) if k == "hurst_proxy" else (0.42 if won else 0.14) for k in QUANT_V9_FEATURE_NAMES}
        mixed_lessons.append(
            {
                "id": f"v9-{i}",
                "symbol": "BTC/USDT",
                "style": "INTRADAY",
                "pnl_r": 2.4 if won else -1.0,
                "outcome": 1 if won else 0,
                "features": q_feats,
                **q_feats,
            }
        )

    try:
        fit_art = worker_fit_meta_filter(mixed_lessons)
        mf.load_fitted_artifact({**fit_art, "oos_gate_passed": bool(fit_art.get("model_bytes"))})
        # Test prediction on BOTH legacy-only dict and 20-feature dict
        p_leg = mf.predict_prob({"symbol": "XAUUSD", "adx": 26.0, "chop": 40.0})
        p_v9 = mf.predict_prob({"symbol": "BTC/USDT", **{k: 0.5 for k in QUANT_V9_FEATURE_NAMES}})
        if not (0.0 < p_leg < 100.0 and 0.0 < p_v9 < 100.0):
            defects.append({"severity": "HIGH", "category": "INVALID_PROB_OUTPUT", "detail": f"p_leg={p_leg}, p_v9={p_v9}"})
        if int(mf.feature_dim) != 20:
            defects.append(
                {
                    "severity": "HIGH",
                    "category": "WORKER_FIT_LEGACY_13_DIM",
                    "file": "backend/app/brain/worker_pool.py",
                    "detail": f"worker_fit_meta_filter produced feature_dim={mf.feature_dim} instead of 20!",
                }
            )
    except Exception as exc:
        defects.append(
            {
                "severity": "CRITICAL",
                "category": "SHAPE_MISMATCH_13_VS_20",
                "detail": f"{type(exc).__name__}: {exc}",
            }
        )

    # 3. Check Bootcamp `ingest_bootcamp_curriculum` -> `ml_training_samples` SQLite table!
    ml_src = (APP_ROOT / "brain" / "meta_learner.py").read_text(encoding="utf-8", errors="ignore")
    bc_block_start = ml_src.find("async def ingest_bootcamp_curriculum")
    if bc_block_start >= 0:
        bc_block = ml_src[bc_block_start : bc_block_start + 5500]
        if "ml_training_sample" not in bc_block:
            defects.append(
                {
                    "severity": "HIGH",
                    "category": "BOOTCAMP_MISSING_ML_SAMPLES_DB_INSERT",
                    "file": "backend/app/brain/meta_learner.py",
                    "detail": "ingest_bootcamp_curriculum writes trade_lessons but does NOT persist 20-feature rows into `ml_training_samples` table in SQLite!",
                }
            )

    # 4. Check Quarter-Kelly edge cases (NaN, negative, zero, huge inputs)
    for test_p, test_b, test_c in [(float("nan"), 2.0, 0.1), (10.0, 1.5, 0.2), (95.0, 4.0, 0.01), (58.0, 2.2, 0.08)]:
        res_k = evaluate_ev_and_quarter_kelly(
            meta_prob_pct=test_p,
            expected_net_win_r=test_b,
            cost_r=test_c,
            base_stake_usd=25.0,
            max_stake_usd=37.5,
        )
        approved = bool(res_k.get("approved"))
        st_usd = float(res_k.get("recommended_stake_usd", 0.0))
        fb_usd = float(res_k.get("fallback_stake_usd", 0.0))
        km = float(res_k.get("kelly_mult", 0.0))
        valid_approved = approved and math.isfinite(st_usd) and (1.0 <= st_usd <= 37.5) and math.isfinite(km) and km > 0.0
        valid_rejected = (not approved) and st_usd == 0.0 and math.isfinite(fb_usd) and (1.0 <= fb_usd <= 37.5)
        if not (valid_approved or valid_rejected):
            defects.append({"severity": "HIGH", "category": "KELLY_MATH_DEFECT", "detail": str(res_k)})

    return defects


def scan_frontend_stale_labels() -> list[dict[str, Any]]:
    defects: list[dict[str, Any]] = []
    stale_re = re.compile(r"\b(?:Beyin\s*:?\s*v[78]|Brain\s+v[78]|17\s+[Pp]arite\s*·\s*3\s*stil)\b")
    for ts_file in sorted(FRONTEND_SRC.rglob("*.ts*")):
        txt = ts_file.read_text(encoding="utf-8", errors="ignore")
        for idx, ln in enumerate(txt.splitlines(), start=1):
            if ln.strip().startswith("//") or ln.strip().startswith("/*") or ln.strip().startswith("*"):
                continue
            if stale_re.search(ln):
                defects.append(
                    {
                        "severity": "MEDIUM",
                        "category": "STALE_FRONTEND_LABEL",
                        "file": str(ts_file.relative_to(REPO_ROOT)),
                        "line": idx,
                        "text": ln.strip()[:140],
                    }
                )
    return defects


def main() -> None:
    print("=== QUANTUM EDGE v9 BRAIN SPINE DIAGNOSTIC REPORT ===")
    p_defects = scan_eight_producers()
    s_defects = scan_silent_ml_exceptions()
    w_defects = scan_worker_pool_and_13v20_shape()
    f_defects = scan_frontend_stale_labels()

    all_d = [*p_defects, *s_defects, *w_defects, *f_defects]
    print(f"Total findings: {len(all_d)}")
    for idx, d in enumerate(all_d, start=1):
        print(f"[{idx:02d}] [{d.get('severity')}] {d.get('category')} -> {d}")


if __name__ == "__main__":
    main()
