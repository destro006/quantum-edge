"""
Write backend/app/quant/signal_engines.json from the two searches:

  * tools/engine_search_result.json  - textbook families ("chosen" engines)
  * tools/project_search_result.json - open-source projects with tuned settings ("chosen", plateau-tested)

Rules applied here (fixed in the search files' docstrings):
  * The Supertrend family on 4h is skipped: that is the live Supertrend 4h engine, already on the chart.
  * Textbook families need at least 2 variants that passed the full gate (stability; a lone pass is luck).
  * Projects already passed the plateau test (a neighbouring setting passes too).
  * A tuned grid of a live engine (DONCHIAN_N, ICHIMOKU_P, KELTNER_P, SQUEEZE_P, RSI2_P) replaces that engine
    only if, on 2025 and at the same timeframe, it beats it on BOTH win rate and PF; otherwise it is dropped.
    A tuned pick that trades another side (e.g. BUY-only vs the live SELL-only) is a different engine: it is
    added on its own (it passed the same gate and plateau test).

Usage:  python tools/build_engine_registry.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.quant.engine_lab import family_name  # noqa: E402

SRC_CLASSIC = REPO / "tools" / "engine_search_result.json"
SRC_PROJECTS = REPO / "tools" / "project_search_result.json"
DST = REPO / "backend" / "app" / "quant" / "signal_engines.json"
LABELS = {
    "RSI2_PB": "RSI2", "CONNORS": "CRSI", "DONCHIAN": "DC20", "TURTLE55": "T55", "SUPERTREND": "STx", "BB_RANGE": "BB",
    "BINHV45": "BHV", "CLUCMAY": "CLUC", "ROUTER": "RJM", "EMA_CROSS": "EMA", "MACD": "MACD", "STOCHRSI": "SRSI",
    "KELTNER": "KC", "SQUEEZE": "SQZ", "ICHIMOKU": "ICHI", "WILLR": "W%R", "HEIKIN": "HA", "DMI": "DMI", "THREE_BAR": "3M",
    "UTBOT": "UT", "RANGEF": "RF", "SSL": "SSL", "QQE": "QQE", "WAVETREND": "WT", "CHANDELIER": "CE", "HULL": "HULL",
    "HALFTREND": "HT", "PSAR": "SAR", "VORTEX": "VTX", "AROON": "AR", "CCI": "CCI", "ALLIGATOR": "ALG", "ELLIOT": "EWO",
    "TSMOM": "TSM", "VOLBREAK": "VB", "ZSCORE": "Z",
    "DONCHIAN_N": "DC", "ICHIMOKU_P": "ICHI", "KELTNER_P": "KC", "SQUEEZE_P": "SQZ", "RSI2_P": "RSI2",
}
# Engines a champion-challenger audit removed; the search may still pick them, the registry will not.
RETIRED = {
    "VOLBREAK_4H": "tools/evolution_audit.py 2026-12-05: the 14-engine HARMAN beat the 15-engine one on the untouched "
                   "2021-2023 holdout (PF 1.17 vs 1.14, max drawdown 25R vs 36R) and on 2024-2026 (PF 1.41 vs 1.34).",
}
TUNED_OF = {"DONCHIAN_N": "DONCHIAN", "ICHIMOKU_P": "ICHIMOKU", "KELTNER_P": "KELTNER", "SQUEEZE_P": "SQUEEZE", "RSI2_P": "RSI2_PB"}
COLORS = ["#38BDF8", "#A78BFA", "#F472B6", "#FB923C", "#22D3EE", "#A3E635", "#818CF8", "#E2E8F0", "#FDA4AF", "#5EEAD4",
          "#FCD34D", "#C084FC", "#67E8F9", "#BEF264", "#FCA5A5", "#93C5FD"]
RULE_TR = (
    "Klasik aileler (2.394 varyant) ve açık kaynak projeler (19 proje, 215 ayar, ~18.000 varyant) aynı kuralla: "
    "2025'te seçim (en az 60 işlem, isabet ≥ %60, PF ≥ 1,15, iki yarıyılda da kâr); 2024 ve 2026 geçti/kaldı kapısı "
    "(her yıl isabet ≥ %57, PF ≥ 1,05, 9 paritenin en az 6'sında kâr). Projelerde komşu ayar da geçmeli (plato). "
    "Maliyet sonrası, Binance spot."
)


def _entry(r: dict[str, Any], source: str, family: str | None = None, params: dict[str, Any] | None = None) -> dict[str, Any]:
    fam = family or r["family"]
    return {
        "id": f"{fam}_{r['tf']}".upper(),
        "family": r["family"],
        "name_tr": family_name(r["family"]),
        "label": LABELS.get(r["family"], r["family"][:4]),
        "timeframe": r["tf"],
        "exit": r["exit"],
        "side": r["side"],
        "params": params if params is not None else r.get("params", {}),
        "source": source,
        "gold_ok": bool(r.get("gold_ok")),
        "evidence": {"y2024": r["y2024"], "y2025": r["dev"], "y2026": r["y2026"], "pairs_profitable": r["pairs_profitable"],
                     **({"neighbours_passing": r["neighbours_passing"], "neighbours_total": r["neighbours_total"]} if "neighbours_passing" in r else {})},
    }


ST_VOTER = {"id": "ST4H", "family": "ST_LIVE", "name_tr": "Supertrend 4s", "label": "ST", "color": "#F5C542", "timeframe": "4h", "exit": "HALF_BE",
            "side": "BUY+SELL", "params": {"mult": 2.5}, "source": "live", "gold_ok": False, "blend_only": True, "evidence": {}}


def blend_section(choice: str | None) -> dict[str, Any] | None:
    path = REPO / "tools" / "blend_result.json"
    if not path.exists():
        return None
    res = json.loads(path.read_text(encoding="utf-8"))
    design, note = res.get("shipped"), "tools/blend_study.py kuralının seçimi"
    if design is None and choice:
        row = res["designs"].get(choice)
        if not row or not (row["dev_ok"] and row["gate_ok"]):
            raise SystemExit(f"--blend {choice}: the design must pass both the 2025 bar and the 2024/2026 gate")
        design = choice
        note = (f"Kuralın 2025 seçimi {res['dev_pick']} 2024'te yalnız işlem sıklığı eşiğinde kaldı; 2025 sıralamasında "
                f"bir sonraki ve tüm kapıları geçen {choice} seçildi.")
    if design is None or not design.startswith("SCORE_"):
        return None
    row = res["designs"][design]
    return {"design": design, "threshold": float(design.split("_")[1]), "window_h": 48, "weights": res["weights"],
            "selection_tr": note, "evidence": {y: row[y] for y in ("2024", "2025", "2026")},
            "baseline_fifo": {y: res["designs"]["FIFO"][y] for y in ("2024", "2025", "2026")}}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", default=None, help="blend design to ship when the rule's own pick failed the gate")
    ap.add_argument("--extra-pairs-by-owner", action="store_true",
                    help="the owner chose to trade the extra pool pairs although the universe check was below its bar")
    args = ap.parse_args()
    classic = json.loads(SRC_CLASSIC.read_text(encoding="utf-8"))
    engines: list[dict[str, Any]] = []
    passing: dict[str, int] = {}
    for r in classic["stage2_all"]:
        passing[r["family"]] = passing.get(r["family"], 0) + 1
    for r in classic["chosen"]:
        if r["family"] == "SUPERTREND" and r["tf"] == "4h":
            continue
        if passing.get(r["family"], 0) < 2:
            print(f"  skipped {r['family']} {r['tf']}: only one passing variant (stability rule)")
            continue
        e = _entry(r, "classic")
        e["evidence"]["variants_passing"] = passing[r["family"]]
        engines.append(e)

    proj_chosen: list[dict[str, Any]] = []
    for src in (SRC_PROJECTS, REPO / "tools" / "model_zoo_result.json"):  # round 4 families: model_zoo_result.json
        if src.exists():
            proj_chosen += json.loads(src.read_text(encoding="utf-8"))["chosen"]
    if proj_chosen:
        for r in proj_chosen:
            base = TUNED_OF.get(r["family"])
            eid = f"{r['family']}_{r['tf']}".upper()
            if eid in RETIRED:
                print(f"  retired {eid}: {RETIRED[eid][:70]}...")
                continue
            if base is None:
                engines.append(_entry(r, "project"))
                continue
            live = next((e for e in engines if e["family"] == base and e["timeframe"] == r["tf"]), None)
            if live is not None and live["side"] != r["side"]:
                # a different trade direction is a different engine, not a re-tuning of the live one
                print(f"  added tuned {r['family']} {r['tf']} {r['side']} as its own engine (live {live['id']} trades {live['side']})")
                engines.append(_entry(r, "tuned"))
                continue
            if live is None:
                print(f"  dropped tuned {r['family']} {r['tf']}: no live {base} engine on that timeframe")
                continue
            lv = live["evidence"]["y2025"]
            if r["dev"]["win"] > lv["win"] and r["dev"]["pf"] > lv["pf"]:
                print(f"  {live['id']} replaced by tuned {r['family']} {r['params']} ({r['dev']['win']}%/{r['dev']['pf']} vs {lv['win']}%/{lv['pf']})")
                new = _entry(r, "tuned")
                new["id"] = live["id"]  # keep the user's on/off switch
                new["label"] = live["label"]
                engines[engines.index(live)] = new
            else:
                print(f"  kept {live['id']} textbook settings (tuned {r['params']}: {r['dev']['win']}%/{r['dev']['pf']} vs {lv['win']}%/{lv['pf']})")

    for i, e in enumerate(engines):
        e["color"] = COLORS[i % len(COLORS)]
    conf_path = REPO / "tools" / "confluence_result.json"
    window = json.loads(conf_path.read_text(encoding="utf-8")).get("ship_window_h") if conf_path.exists() else None
    print(f"  consensus window: {window} h" if window else "  consensus: study did not pass -> no confirmation marks")
    uni_path = REPO / "tools" / "universe_result.json"
    extra: list[str] = []
    if uni_path.exists():
        uni = json.loads(uni_path.read_text(encoding="utf-8"))
        if uni.get("passes") or args.extra_pairs_by_owner:
            # every extra pool pair with enough history (a data check, not a performance pick)
            extra = sorted(sym for sym, v in uni["per_pair"].items() if v["n"] >= 20)
    print(f"  extra crypto pairs for HARMAN: {len(extra)}")
    blend = blend_section(args.blend)
    print(f"  blend: {blend['design'] if blend else 'none'}")
    out = {"generated_at": datetime.now(timezone.utc).isoformat(), "source": "tools/engine_search.py + tools/project_search.py",
           "rule_tr": RULE_TR, "consensus_window_h": window, "blend": blend, "extra_crypto_pairs": extra,
           "extra_crypto_pairs_note_tr": (None if not extra else
               "Ek pariteler sahibin kararıyla açıldı: testte her yıl kârlı (%68-69 isabet, PF 1,11/1,15/1,13), "
               "önceden konan PF ≥ 1,15 eşiğinin biraz altında." if args.extra_pairs_by_owner else "Evren testi geçti."), "engines": engines + [ST_VOTER]}
    DST.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(engines)} engines -> {DST}")
    for e in engines:
        ev = e["evidence"]
        if not ev:
            continue
        print(f"  {e['id']:14s} {e['source']:8s} {e['exit']:8s} {e['side']:8s} {json.dumps(e['params'])} "
              f"24 {ev['y2024']['win']}/{ev['y2024']['pf']} 25 {ev['y2025']['win']}/{ev['y2025']['pf']} 26 {ev['y2026']['win']}/{ev['y2026']['pf']}")


if __name__ == "__main__":
    main()
