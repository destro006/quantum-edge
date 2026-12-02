"""
Write backend/app/quant/signal_engines.json from tools/engine_search_result.json (its "chosen" engines only).

The Supertrend family on 4h is skipped: that is the live Supertrend 4h engine, already on the chart.
Stability rule (can only remove): a family needs at least 2 variants that passed the full gate; a single
passing variant whose neighbours (other exits / sides / timeframes) all fail is treated as luck.
Usage:  python tools/build_engine_registry.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.quant.engine_lab import FAMILIES  # noqa: E402

SRC = REPO / "tools" / "engine_search_result.json"
DST = REPO / "backend" / "app" / "quant" / "signal_engines.json"
LABELS = {
    "RSI2_PB": "RSI2", "CONNORS": "CRSI", "DONCHIAN": "DC20", "TURTLE55": "T55", "SUPERTREND": "STx", "BB_RANGE": "BB",
    "BINHV45": "BHV", "CLUCMAY": "CLUC", "ROUTER": "RJM", "EMA_CROSS": "EMA", "MACD": "MACD", "STOCHRSI": "SRSI",
    "KELTNER": "KC", "SQUEEZE": "SQZ", "ICHIMOKU": "ICHI", "WILLR": "W%R", "HEIKIN": "HA", "DMI": "DMI", "THREE_BAR": "3M",
}
COLORS = ["#38BDF8", "#A78BFA", "#F472B6", "#FB923C", "#22D3EE", "#A3E635", "#818CF8", "#E2E8F0", "#FDA4AF", "#5EEAD4"]
RULE_TR = (
    "19 aile x 7 çıkış x 3 yön x 6 zaman dilimi = 2.394 varyant. 2025 verisinde seçildi (en az 60 işlem, isabet ≥ %60, PF ≥ 1,15, iki yarıyılda da kâr); 2024 ve 2026'da "
    "geçti/kaldı kapısı (her yıl isabet ≥ %57, PF ≥ 1,05, 9 paritenin en az 6'sında kâr); ailede en az 2 varyant geçmeli. Maliyet sonrası, Binance spot."
)


def main() -> None:
    res = json.loads(SRC.read_text(encoding="utf-8"))
    engines = []
    passing_per_family: dict[str, int] = {}
    for r in res["stage2_all"]:
        passing_per_family[r["family"]] = passing_per_family.get(r["family"], 0) + 1
    for r in res["chosen"]:
        if r["family"] == "SUPERTREND" and r["tf"] == "4h":
            continue
        if passing_per_family.get(r["family"], 0) < 2:
            print(f"  skipped {r['family']} {r['tf']}: only one passing variant (stability rule)")
            continue
        engines.append({
            "id": f"{r['family']}_{r['tf']}".upper(),
            "family": r["family"],
            "name_tr": FAMILIES[r["family"]][0],
            "label": LABELS[r["family"]],
            "color": COLORS[len(engines) % len(COLORS)],
            "timeframe": r["tf"],
            "exit": r["exit"],
            "side": r["side"],
            "gold_ok": bool(r.get("gold_ok")),
            "evidence": {"y2024": r["y2024"], "y2025": r["dev"], "y2026": r["y2026"], "pairs_profitable": r["pairs_profitable"],
                         "variants_passing": passing_per_family[r["family"]]},
        })
    out = {"generated_at": datetime.now(timezone.utc).isoformat(), "source": "tools/engine_search.py", "rule_tr": RULE_TR, "engines": engines}
    DST.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(engines)} engines -> {DST}")
    for e in engines:
        print(" ", e["id"], e["exit"], e["side"], e["evidence"])


if __name__ == "__main__":
    main()
