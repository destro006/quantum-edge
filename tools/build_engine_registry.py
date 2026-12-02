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
    "DONCHIAN_N": "DC", "ICHIMOKU_P": "ICHI", "KELTNER_P": "KC", "SQUEEZE_P": "SQZ", "RSI2_P": "RSI2",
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


def main() -> None:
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

    if SRC_PROJECTS.exists():
        proj = json.loads(SRC_PROJECTS.read_text(encoding="utf-8"))
        for r in proj["chosen"]:
            base = TUNED_OF.get(r["family"])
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
    out = {"generated_at": datetime.now(timezone.utc).isoformat(), "source": "tools/engine_search.py + tools/project_search.py",
           "rule_tr": RULE_TR, "consensus_window_h": window, "engines": engines}
    DST.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(engines)} engines -> {DST}")
    for e in engines:
        ev = e["evidence"]
        print(f"  {e['id']:14s} {e['source']:8s} {e['exit']:8s} {e['side']:8s} {json.dumps(e['params'])} "
              f"24 {ev['y2024']['win']}/{ev['y2024']['pf']} 25 {ev['y2025']['win']}/{ev['y2025']['pf']} 26 {ev['y2026']['win']}/{ev['y2026']['pf']}")


if __name__ == "__main__":
    main()
