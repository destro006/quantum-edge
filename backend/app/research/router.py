"""
AI Strategy Evolution Center API: one report that keeps four kinds of evidence apart.

  * HISTORICAL  - backtests on data the research used (2024-2026: selection and gates)
  * HOLDOUT     - backtest on 2021-2023, data no research step had seen (consumed once by tools/evolution_audit.py)
  * PAPER       - the autonomous test trader's actual paper trades (simulated money, live prices)
  * LIVE        - real-money trading: disabled unless ALLOW_LIVE_BROKER_ORDERS is set; never inferred

Numbers come from files the research wrote and from the trade database; nothing is generated here.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

router = APIRouter(prefix="/api/evolution", tags=["evolution"])
AUDIT_PATH = Path(__file__).with_name("evolution_audit.json")


def _audit() -> dict[str, Any]:
    if not AUDIT_PATH.exists():
        return {}
    return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))


def _paper_stats(closed: list[dict[str, Any]], engine: str) -> dict[str, Any]:
    rows = [t for t in closed if (t.get("entry_context") or {}).get("engine") == engine]
    pnl = [float(t.get("realized_pnl") or 0.0) for t in rows]
    rr = []
    for t in rows:
        risk = float(t.get("initial_risk_usd") or 0.0)
        if risk > 0:
            rr.append(float(t.get("realized_pnl") or 0.0) / risk)
    wins = [p for p in pnl if p > 0]
    gl = -sum(p for p in pnl if p < 0)
    return {
        "count": len(rows),
        "win_rate_pct": round(100.0 * len(wins) / len(pnl), 1) if pnl else None,
        "net_usd": round(sum(pnl), 2),
        "pf": round(sum(wins) / gl, 2) if gl > 0 else None,
        "net_r": round(sum(rr), 2) if rr else None,
    }


def _nfi_challenger() -> dict[str, Any]:
    """NFI weighted-confluence challenger, measured forward on the meta-shadow ledger (never trades)."""
    try:
        from app.market.meta_shadow import report_sync

        return report_sync().get("nfi_confluence_challenger") or {}
    except Exception:
        return {}


# Read-only Binance public-kline relay for the offline research tools (tools/strategy_lab.py `QE_KLINES_URL`):
# the research machine cannot reach the exchanges, the server can. Public market data only, fixed pairs and
# intervals, one page (<= 1000 bars) per call, same JSON shape as Binance /api/v3/klines.
RESEARCH_KLINE_SYMBOLS = frozenset({"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT",
                                    "PAXGUSDT"})  # PAXG: the gold proxy every gold engine is researched on
RESEARCH_KLINE_INTERVALS = frozenset({"1h", "2h", "4h", "1d"})


@router.get("/klines")
async def research_klines(symbol: str, interval: str, startTime: int, endTime: int, limit: int = 1000) -> Any:  # noqa: N803
    import httpx
    from fastapi import HTTPException

    sym = symbol.upper()
    if sym not in RESEARCH_KLINE_SYMBOLS or interval not in RESEARCH_KLINE_INTERVALS:
        raise HTTPException(status_code=400, detail="symbol / interval not allowed")
    params = {"symbol": sym, "interval": interval, "startTime": int(startTime), "endTime": int(endTime),
              "limit": max(1, min(1000, int(limit)))}
    async with httpx.AsyncClient(timeout=30.0) as client:
        for base in ("https://data-api.binance.vision", "https://api.binance.com"):
            try:
                r = await client.get(f"{base}/api/v3/klines", params=params)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                continue
    raise HTTPException(status_code=502, detail="exchange unreachable")


@router.get("/report")
async def evolution_report() -> dict[str, Any]:
    from app.ai import fable_decider as fd
    from app.config import settings
    from app.quant import signal_engines as se
    from app.simulation.test_workspace import test_workspace_service

    audit = await asyncio.to_thread(_audit)
    st = test_workspace_service._storage()
    closed = await st.load_test_workspace_trades(status="CLOSED", limit=1000)
    open_t = await st.load_test_workspace_trades(status="OPEN", limit=200)
    cfg = await test_workspace_service.get_config()
    reg = se.registry()
    return {
        "champion": {
            "name": "HARMAN",
            "engines": len(se.engines()),
            "design": (reg.get("blend") or {}).get("design"),
            "registry_generated_at": reg.get("generated_at"),
            "extra_pairs": len(se.extra_crypto_pairs()),
        },
        "historical_and_holdout": audit,  # tools/evolution_audit.py output (backtests; see its docstring)
        "paper": {
            "harman": _paper_stats(closed, "HARMAN"),
            "supertrend": _paper_stats(closed, "SUPERTREND_4H"),
            "open_positions": len(open_t),
            "engine_setting": cfg.get("autonomous_engine"),
            "running": bool(cfg.get("autonomous_enabled")),
        },
        "risk": await test_workspace_service.risk_status(),
        "nfi_challenger": await asyncio.to_thread(_nfi_challenger),
        "fable": {"mode": cfg.get("fable_mode"), "api_key_present": fd.api_key_present(), "last_status": dict(fd.LAST_STATUS)},
        "live_money": {"enabled": bool(getattr(settings, "allow_live_broker_orders", False))},
    }
