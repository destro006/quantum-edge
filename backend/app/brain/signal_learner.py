"""Always-On Approved Signal Simulator & AI Self-Learning Calibration Engine.

Strictly isolated from live CCXT / XM_MT5 execution:
  - Auto-opens a zero-risk simulated trade on every QUALIFIED + can_execute + LIVE signal
    across SCALP, INTRADAY, and SWING (max 1 open per (symbol, style), 15m same-dir cooldown).
  - Applies RealCostModel half-spread + slippage + roundtrip fees, 35% TP1 (+0.25R fee-plus BE),
    35% TP2 scale-out, and 2.2x ATR Chandelier trailing stop on the 30% runner.
  - Captures exact 13-feature live ML snapshot + 4-pillar scores at entry and tracks tick-by-tick
    MFE/MAE in R.
  - Feeds closed trades into QuantumMetaLearner as PAPER_LIVE_FORWARD (2.0x ML weight),
    classifies pathology, dynamically calibrates ConfluenceScorer technical_score within
    [-10.0, -2.0] / [+1.5, +5.0], and runs a 100% Turkish AI Post-Mortem + Bayesian evolution
    every 5 closed simulated signals.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import math
import time
from typing import Any
import uuid

from app.ai.intelligence import ai_intelligence
from app.brain.cost_model import real_cost_model
from app.database import ring_store
from app.execution.guardrails import calculate_position_size
from app.execution.leverage import compute_position_telemetry, compute_roe_pct
from app.execution.paper_broker import (
    breakeven_lock_price,
    chandelier_stop,
    compute_pnl_raw,
    ratchet_stop,
    resolve_live_atr,
    tp1_touched,
    update_best_price,
)
from app.market.indicators import candles_to_df
from app.market.instruments import get_instrument
from app.models import InstrumentSpec, SignalRecord, TickSnapshot
from app.utils.fast_json import dumps_str as fast_dumps_str

logger = logging.getLogger("quantum_edge.brain.signal_learner")

VIRTUAL_STARTING_EQUITY = 100.0
SIM_RISK_PCT = 1.00
SIM_MAX_LEVERAGE = 5
REENTRY_COOLDOWN_SEC = 900.0
TP1_FRACTION = 0.25
TP2_FRACTION = 0.0
TP1_TRIGGER_R = 1.45
BE_LOCK_R = 0.25
RUNNER_TRAIL_ATR = 3.0
STAGNATION_BARS = 18
CALIB_MIN_TRADES = 5
AI_REVIEW_EVERY_N = 5
MFE_SOFT_TRIGGER_R = 1.45
MFE_SOFT_STOP_R = 0.25
MFE_LOCK_TRIGGER_R = 1.45
MFE_LOCK_BE_R = 0.25

STYLE_LABELS_TR: dict[str, str] = {
    "SCALP": "Scalp (5D/1D)",
    "INTRADAY": "Gün İçi (15D)",
    "SWING": "Swing (4S)",
}

PATHOLOGY_LABELS_TR: dict[str, str] = {
    "CLEAN_TREND_CAPTURE": "Temiz Trend Yakalama",
    "REVERSED_FROM_PROFIT": "Kârdan Dönüş (+0.85R Sonrası)",
    "FALSE_BREAKOUT_CHOP": "Sahte Kırılım / Testere",
    "STANDARD_RISK_STOP": "Standart Risk Stopu",
}

ML_FEATURE_DEFAULTS: dict[str, Any] = {
    "atr_ratio": 1.0,
    "adx": 22.0,
    "chop": 48.0,
    "ewo": 0.0,
    "rsi4": 50.0,
    "vwap_dist": 0.0,
    "relative_vol": 1.0,
    "spread_ratio": 0.4,
    "news_sentiment": 0.0,
    "utc_hour": 12,
    "htf_alignment": 1.0,
}


def _now_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).isoformat()


def _enforce_fill_geometry(
    spec: InstrumentSpec,
    direction: str,
    fill_entry: float,
    stop_loss: float,
    tp1: float,
    tp2: float,
    tp3: float,
) -> tuple[float, float, float, float]:
    """Ensure half-spread entry fill remains strictly inside stop_loss < fill_entry < tp1 < tp2 < tp3."""
    dec = spec.decimals
    step = max(spec.pip_size, 10 ** (-dec))
    if direction == "SELL":
        sl = round(max(stop_loss, fill_entry + step * 2), dec)
        risk = max(sl - fill_entry, step * 2)
        t1 = round(min(tp1, fill_entry - step * 2), dec)
        if t1 >= fill_entry or t1 <= 0:
            t1 = round(max(step * 3, fill_entry - risk * 1.5), dec)
        t2 = round(max(step * 2, min(tp2, t1 - step)), dec)
        t3 = round(max(step, min(tp3, t2 - step)), dec)
        return sl, t1, t2, t3

    sl = round(max(step, min(stop_loss, fill_entry - step * 2)), dec)
    risk = max(fill_entry - sl, step * 2)
    t1 = round(max(tp1, fill_entry + step * 2), dec)
    if t1 <= fill_entry:
        t1 = round(fill_entry + risk * 1.5, dec)
    t2 = round(max(tp2, t1 + step), dec)
    t3 = round(max(tp3, t2 + step), dec)
    return sl, t1, t2, t3


def capture_entry_snapshot(
    symbol: str,
    style: str = "INTRADAY",
    direction: str = "BUY",
    signal: SignalRecord | None = None,
    tick: TickSnapshot | None = None,
    live_features: dict[str, Any] | None = None,
    ai_sentiment: float = 0.0,
    confidence: int | None = None,
    signal_id: str | None = None,
    engine_key: str | None = None,
    pattern_name: str | None = None,
    active_regime: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Build exact 13-feature ML snapshot + signal metadata & 4-pillar scores at position open."""
    spec = get_instrument(symbol)
    eff_style = (signal.style if signal else style or "INTRADAY").upper()
    if eff_style not in ("SCALP", "INTRADAY", "SWING"):
        eff_style = "INTRADAY"

    feats: dict[str, Any] = {}
    regime_val = active_regime or (signal.active_regime if signal else None) or "LOW_VOL"

    if isinstance(live_features, dict) and live_features.get("symbol"):
        feats = dict(live_features)
        regime_val = str(live_features.get("active_regime") or regime_val)
    else:
        try:
            from app.brain.meta_learner import brain_service
            from app.market.feed import market_feed

            regime_val = active_regime or (
                signal.active_regime if signal else brain_service.active_pair_regimes.get(spec.symbol, "LOW_VOL")
            )
            eff_tick = tick
            if eff_tick is None:
                q = market_feed.quotes.get(spec.symbol)
                px = float(q.price) if q else 1.0
                spr = float(q.spread_pips) if q else spec.max_spread_pips * 0.4
                eff_tick = TickSnapshot(
                    symbol=spec.symbol,
                    price=px,
                    bid=px,
                    ask=px,
                    spread_pips=spr,
                    change_24h_pct=0.0,
                    volume_24h=0.0,
                    timestamp=int(time.time() * 1000),
                )
            tf_try = ("5m", "15m", "1h") if eff_style == "SCALP" else (
                ("4h", "1h", "15m") if eff_style == "SWING" else ("15m", "5m", "1h")
            )
            bars: list[dict[str, Any]] = []
            for tf in tf_try:
                cand = ring_store.get_candles(spec.symbol, tf)
                if len(cand) >= 25:
                    bars = cand
                    break
            if len(bars) >= 25:
                df_ltf = candles_to_df(bars)
                htf_ok = True if signal is None else ("COUNTER" not in signal.htf_bias.upper())
                feats, comp_reg = brain_service.extract_live_features(
                    spec=spec,
                    style=eff_style,
                    df_ltf=df_ltf,
                    tick=eff_tick,
                    ai_sentiment=ai_sentiment,
                    htf_aligned=htf_ok,
                    direction=direction,
                )
                if not active_regime and signal is None:
                    regime_val = comp_reg
            else:
                spr_ratio = round(eff_tick.spread_pips / max(spec.max_spread_pips, 1e-6), 3)
                feats = {
                    "symbol": spec.symbol,
                    "style": eff_style,
                    **ML_FEATURE_DEFAULTS,
                    "spread_ratio": spr_ratio,
                    "news_sentiment": round(float(ai_sentiment), 3),
                    "utc_hour": datetime.now(timezone.utc).hour,
                    "htf_alignment": 1.0 if direction in ("BUY", "SELL") else 0.0,
                }
        except Exception as exc:
            logger.warning("capture_entry_snapshot feature extraction fallback (%s): %s", spec.symbol, exc)
            feats = {
                "symbol": spec.symbol,
                "style": eff_style,
                **ML_FEATURE_DEFAULTS,
                "news_sentiment": round(float(ai_sentiment), 3),
                "utc_hour": datetime.now(timezone.utc).hour,
            }

    from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES

    pillars = signal.pillars if signal is not None else None
    eff_conf = int(signal.confidence) if signal is not None else (int(confidence) if confidence is not None else 75)
    qlib_extra = {k: float(feats[k]) for k in QUANT_V9_FEATURE_NAMES if k in feats and isinstance(feats[k], (int, float))}
    snap: dict[str, Any] = {
        "symbol": spec.symbol,
        "style": str(feats.get("style") or eff_style),
        "active_regime": str(regime_val or "LOW_VOL"),
        "quant_regime": str(feats.get("quant_regime") or getattr(signal, "quant_regime", "TREND_EXPANSION") or "TREND_EXPANSION"),
        "atr_ratio": float(feats.get("atr_ratio", 1.0)),
        "adx": float(feats.get("adx", 22.0)),
        "chop": float(feats.get("chop", 48.0)),
        "ewo": float(feats.get("ewo", 0.0)),
        "rsi4": float(feats.get("rsi4", 50.0)),
        "vwap_dist": float(feats.get("vwap_dist", 0.0)),
        "relative_vol": float(feats.get("relative_vol", 1.0)),
        "spread_ratio": float(feats.get("spread_ratio", 0.4)),
        "news_sentiment": float(feats.get("news_sentiment", ai_sentiment)),
        "utc_hour": int(feats.get("utc_hour", datetime.now(timezone.utc).hour)),
        "htf_alignment": float(feats.get("htf_alignment", 1.0)),
        **qlib_extra,
        "signal_id": str(signal.id if signal is not None else (signal_id or "")),
        "engine_key": str(signal.engine_key if signal is not None else (engine_key or spec.engine_key)),
        "pattern_name": str(signal.pattern_name if signal is not None else (pattern_name or "MANUAL_SETUP")),
        "confidence": eff_conf,
        "technical_score": float(pillars.technical_score) if pillars is not None else float(eff_conf),
        "momentum_score": float(pillars.momentum_score) if pillars is not None else float(eff_conf),
        "ai_sentiment_score": float(pillars.ai_sentiment_score) if pillars is not None else 50.0,
        "rr_spread_score": float(pillars.rr_spread_score) if pillars is not None else float(eff_conf),
    }
    return snap, fast_dumps_str(snap)


def unpack_entry_snapshot(
    raw_snapshot: str | dict[str, Any] | None,
    fallback_symbol: str,
    fallback_style: str = "INTRADAY",
    fallback_regime: str = "LOW_VOL",
) -> dict[str, Any]:
    from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES

    data: dict[str, Any] = {}
    if isinstance(raw_snapshot, dict):
        data = dict(raw_snapshot)
    elif isinstance(raw_snapshot, str) and raw_snapshot.strip():
        try:
            parsed = json.loads(raw_snapshot)
            if isinstance(parsed, dict):
                data = parsed
        except Exception:
            data = {}
    qlib_out = {k: float(data[k]) for k in QUANT_V9_FEATURE_NAMES if k in data and isinstance(data[k], (int, float))}
    return {
        "symbol": str(data.get("symbol") or fallback_symbol),
        "style": str(data.get("style") or fallback_style),
        "regime": str(data.get("active_regime") or data.get("regime") or fallback_regime),
        "quant_regime": str(data.get("quant_regime") or "TREND_EXPANSION"),
        "atr_ratio": float(data.get("atr_ratio", 1.0)),
        "adx": float(data.get("adx", 22.0)),
        "chop": float(data.get("chop", 48.0)),
        "ewo": float(data.get("ewo", 0.0)),
        "rsi4": float(data.get("rsi4", 50.0)),
        "vwap_dist": float(data.get("vwap_dist", 0.0)),
        "relative_vol": float(data.get("relative_vol", 1.0)),
        "spread_ratio": float(data.get("spread_ratio", 0.4)),
        "news_sentiment": float(data.get("news_sentiment", 0.0)),
        "utc_hour": int(data.get("utc_hour", datetime.now(timezone.utc).hour)),
        "htf_alignment": float(data.get("htf_alignment", 1.0)),
        **qlib_out,
        "signal_id": str(data.get("signal_id") or ""),
        "engine_key": str(data.get("engine_key") or ""),
        "pattern_name": str(data.get("pattern_name") or ""),
        "confidence": int(data.get("confidence", 75)),
        "technical_score": float(data.get("technical_score", 75.0)),
        "momentum_score": float(data.get("momentum_score", 75.0)),
        "ai_sentiment_score": float(data.get("ai_sentiment_score", 50.0)),
        "rr_spread_score": float(data.get("rr_spread_score", 75.0)),
    }


def classify_trade_pathology(
    pnl_r: float,
    mfe_r: float,
    chop: float = 48.0,
    relative_vol: float = 1.0,
) -> str:
    """Classify post-close trade root-cause pathology."""
    if pnl_r > 0.0:
        return "CLEAN_TREND_CAPTURE"
    if mfe_r >= 0.85:
        return "REVERSED_FROM_PROFIT"
    if mfe_r < 0.25 and (chop >= 48.0 or relative_vol < 1.05):
        return "FALSE_BREAKOUT_CHOP"
    if mfe_r < 0.25:
        return "FALSE_BREAKOUT_CHOP"
    return "STANDARD_RISK_STOP"


def compute_bucket_calibration_delta(
    closed_trades: int,
    win_rate_pct: float,
    profit_factor: float,
    net_r: float,
    expectancy_r: float,
) -> tuple[float, str]:
    """Compute bounded [-10.0, -2.0] penalty or [+1.5, +5.0] boost after >= 5 closed signals."""
    if closed_trades < CALIB_MIN_TRADES:
        return 0.0, f"Örneklem toplanıyor ({closed_trades}/{CALIB_MIN_TRADES} işlem)"

    if profit_factor < 0.90 or (win_rate_pct < 35.0 and net_r < 0.0):
        raw_pen = -2.0 - max(0.0, (0.90 - profit_factor) * 6.5) - max(0.0, -expectancy_r * 4.5)
        if win_rate_pct < 35.0 and net_r < 0.0:
            raw_pen -= min(2.5, (35.0 - win_rate_pct) * 0.12)
        delta = round(max(-10.0, min(-2.0, raw_pen)), 2)
        return delta, f"Düşük performans cezası ({delta:+.1f}p · PF {profit_factor:.2f}, WR %{win_rate_pct:.0f})"

    if profit_factor >= 1.40 and expectancy_r >= 0.25:
        raw_boost = 1.5 + min(2.0, (profit_factor - 1.40) * 1.4) + min(1.5, (expectancy_r - 0.25) * 2.5)
        delta = round(max(1.5, min(5.0, raw_boost)), 2)
        return delta, f"Yüksek beklenti bonusu ({delta:+.1f}p · PF {profit_factor:.2f}, +{expectancy_r:.2f}R/işlem)"

    return 0.0, f"Nötr kalibrasyon (PF {profit_factor:.2f}, Beklenti {expectancy_r:+.2f}R)"


class SignalSelfLearningEngine:
    """Persistent Always-On Approved Signal Simulator + Confluence Self-Calibration Engine."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._open_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        self._closed_trades: list[dict[str, Any]] = []
        self._cooldowns: dict[tuple[str, str, str], float] = {}
        self._calibrations: dict[str, dict[str, Any]] = {}
        self._calibration_rules: dict[str, dict[str, Any]] = {}
        self._ai_reviews: list[dict[str, Any]] = []
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._last_mtm_persist_ts: float = 0.0
        self.evolution_triggers_count: int = 0
        self.dirty_ws: bool = False
        self._initialized: bool = False

    def reset_memory(self) -> None:
        self._open_by_key.clear()
        self._closed_trades.clear()
        self._cooldowns.clear()
        self._calibrations.clear()
        self._calibration_rules.clear()
        self._ai_reviews.clear()
        self.evolution_triggers_count = 0
        self.dirty_ws = False
        self._initialized = False

    async def initialize(self) -> None:
        from app.brain.meta_learner import brain_service

        self.reset_memory()
        open_rows = await brain_service.storage.load_simulated_signal_trades(status="OPEN", limit=200)
        closed_rows = await brain_service.storage.load_simulated_signal_trades(status="CLOSED", limit=1000)
        calib_rows = await brain_service.storage.load_signal_calibrations()
        rule_rows = await brain_service.storage.load_calibration_rules(active_only=True)
        review_rows = await brain_service.storage.load_signal_ai_reviews(limit=25)

        for r in open_rows:
            self._open_by_key[(str(r["symbol"]), str(r["style"]))] = r

        closed_rows.sort(key=lambda x: float(x.get("closed_ts") or x.get("opened_ts") or 0.0), reverse=True)
        self._closed_trades = closed_rows
        for r in closed_rows:
            ckey = (str(r["symbol"]), str(r["style"]), str(r["direction"]))
            cts = float(r.get("closed_ts") or 0.0)
            if cts > self._cooldowns.get(ckey, 0.0):
                self._cooldowns[ckey] = cts

        for c in calib_rows:
            self._calibrations[str(c["calib_key"])] = c
        for rl in rule_rows:
            self._calibration_rules[str(rl["rule_id"])] = rl

        self._ai_reviews = review_rows
        if self._closed_trades and not self._calibrations:
            await self._rebuild_and_persist_calibrations()
        if len(brain_service.lessons_cache) >= 30:
            await self.synthesize_calibration_rules(brain_service.lessons_cache)
        self._initialized = True

    def rolling_pair_stats(self, window: int = 8) -> dict[str, dict[str, Any]]:
        """Rolling last-N simulated signal stats per symbol (used to graduate OBSERVATION -> ACTIVE)."""
        by_sym: dict[str, list[dict[str, Any]]] = {}
        for tr in self._closed_trades:
            sym = str(tr.get("symbol") or "")
            if not sym:
                continue
            lst = by_sym.setdefault(sym, [])
            if len(lst) < window:
                lst.append(tr)
        out: dict[str, dict[str, Any]] = {}
        for sym, rows in by_sym.items():
            rs = [float(x.get("pnl_r") or 0.0) for x in rows]
            gw = sum(r for r in rs if r > 0)
            gl = abs(sum(r for r in rs if r < 0))
            pf = round(gw / gl, 2) if gl > 1e-6 else (9.99 if gw > 0 else 0.0)
            wins = sum(1 for r in rs if r > 0)
            out[sym] = {
                "trades": len(rows),
                "profit_factor": pf,
                "win_rate_pct": round((wins / len(rows)) * 100.0, 1) if rows else 0.0,
                "net_r": round(sum(rs), 3),
            }
        return out

    def _mine_calibration_rules_sync(self, src_lessons: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from app.market.instruments import INSTRUMENTS

        if len(src_lessons) < 15 and len(self._closed_trades) < 5:
            return []

        now_iso = _now_iso()
        synthesized: list[dict[str, Any]] = []

        # 1. Dead-Hour Guard mining
        hour_buckets: dict[tuple[str, int], list[float]] = {}
        sym_style_buckets: dict[tuple[str, str], list[float]] = {}
        ac_losses: dict[str, list[float]] = {}

        for lsn in src_lessons:
            sym = str(lsn.get("symbol") or "")
            if sym not in INSTRUMENTS:
                continue
            st = str(lsn.get("style") or "INTRADAY").upper()
            h = int(lsn.get("utc_hour", 12)) % 24
            pr = float(lsn.get("pnl_r", 0.0))
            mfe = float(lsn.get("mfe_r", 0.0))
            hour_buckets.setdefault((sym, h), []).append(pr)
            sym_style_buckets.setdefault((sym, st), []).append(pr)
            if pr < 0:
                ac = INSTRUMENTS[sym].asset_class
                ac_losses.setdefault(ac, []).append(mfe)

        dead_candidates: list[tuple[float, dict[str, Any]]] = []
        for (sym, h), rs in hour_buckets.items():
            cnt = len(rs)
            if cnt < 8:
                continue
            wins = sum(1 for r in rs if r > 0)
            wr = round((wins / cnt) * 100.0, 1)
            net_r = round(sum(rs), 3)
            exp_r = round(net_r / cnt, 3)
            gw = sum(r for r in rs if r > 0)
            gl = abs(sum(r for r in rs if r < 0))
            pf = round(gw / gl, 2) if gl > 1e-6 else 0.0
            if wr < 32.0 and exp_r < -0.10:
                pen = round(max(-6.5, min(-3.0, -3.0 + exp_r * 3.0)), 2)
                rid = f"RULE:DEAD_HOUR:{sym}:{h:02d}"
                dead_candidates.append(
                    (
                        exp_r,
                        {
                            "rule_id": rid,
                            "rule_type": "DEAD_HOUR_BLOCK",
                            "symbol": sym,
                            "style": "ALL",
                            "regime": "ALL",
                            "utc_hour": h,
                            "delta_score": pen,
                            "params": {"utc_hour": h, "hard_block_observation": True},
                            "samples": cnt,
                            "win_rate_pct": wr,
                            "profit_factor": pf,
                            "expectancy_r": exp_r,
                            "active": True,
                            "reason_tr": f"{sym} {h:02d}:00 UTC ölü seans kalkanı (WR %{wr:.0f}, {exp_r:+.2f}R/işl)",
                            "updated_at": now_iso,
                        },
                    )
                )
        dead_candidates.sort(key=lambda kv: kv[0])
        synthesized.extend(r for _, r in dead_candidates[:8])

        # 2. Confluence Shift per (symbol, style)
        shift_candidates: list[tuple[float, dict[str, Any]]] = []
        for (sym, st), rs in sym_style_buckets.items():
            cnt = len(rs)
            if cnt < 10:
                continue
            wins = sum(1 for r in rs if r > 0)
            wr = round((wins / cnt) * 100.0, 1)
            net_r = round(sum(rs), 3)
            exp_r = round(net_r / cnt, 3)
            gw = sum(r for r in rs if r > 0)
            gl = abs(sum(r for r in rs if r < 0))
            pf = round(gw / gl, 2) if gl > 1e-6 else (9.99 if gw > 0 else 0.0)

            if pf < 0.90 or (wr < 36.0 and exp_r < -0.05):
                delta = round(max(-6.0, min(-3.0, -3.0 - max(0.0, (0.90 - pf) * 4.5))), 2)
                reason_tr = f"Dinamik Eşik Kalkanı ({delta:+.1f}p · {cnt} ders, PF {pf:.2f}, WR %{wr:.0f})"
            elif pf >= 1.75 and exp_r >= 0.35:
                delta = 2.0
                reason_tr = f"Yüksek Beklenti İvmesi (+2.0p · {cnt} ders, PF {pf:.2f}, +{exp_r:.2f}R/işl)"
            else:
                continue

            rid = f"RULE:SHIFT:{sym}:{st}"
            shift_candidates.append(
                (
                    abs(delta) * math.log1p(cnt),
                    {
                        "rule_id": rid,
                        "rule_type": "CONFLUENCE_SHIFT",
                        "symbol": sym,
                        "style": st,
                        "regime": "ALL",
                        "utc_hour": -1,
                        "delta_score": delta,
                        "params": {"threshold_shift": -delta},
                        "samples": cnt,
                        "win_rate_pct": wr,
                        "profit_factor": pf,
                        "expectancy_r": exp_r,
                        "active": True,
                        "reason_tr": reason_tr,
                        "updated_at": now_iso,
                    },
                )
            )
        shift_candidates.sort(key=lambda kv: kv[0], reverse=True)
        synthesized.extend(r for _, r in shift_candidates[:10])

        # 3. Adaptive MFE Giveback Protection per asset class
        for ac, mfes in ac_losses.items():
            if len(mfes) < 6:
                continue
            givebacks = sum(1 for m in mfes if m >= 0.60)
            ratio = givebacks / len(mfes)
            if ratio >= 0.18:
                rid = f"RULE:MFE_LOCK:{ac}"
                synthesized.append(
                    {
                        "rule_id": rid,
                        "rule_type": "ADAPTIVE_MFE_LOCK",
                        "symbol": ac,
                        "style": "ALL",
                        "regime": "ALL",
                        "utc_hour": -1,
                        "delta_score": 1.5,
                        "params": {"soft_r": 0.50, "lock_r": 0.78, "be_r": 0.22},
                        "samples": len(mfes),
                        "win_rate_pct": round((1.0 - ratio) * 100.0, 1),
                        "profit_factor": 1.35,
                        "expectancy_r": 0.22,
                        "active": True,
                        "reason_tr": f"{ac} Kârdan Dönüş Kalkanı (%{ratio * 100:.0f} geri verme -> +0.50R daraltma / +0.78R BE kilidi)",
                        "updated_at": now_iso,
                    }
                )
        return synthesized

    async def synthesize_calibration_rules(self, lessons: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """
        CalibrationRuleEngine: Mine replay + live/simulated lessons to synthesize active guard rules:
          1. DEAD_HOUR_BLOCK: (symbol, utc_hour) with >= 8 samples, WR < 32%, expectancy_r < -0.10
          2. CONFLUENCE_SHIFT: (symbol, style) threshold shift (-6.0..-2.5p penalty or +2.0p boost)
          3. ADAPTIVE_MFE_LOCK: Asset-class profit-giveback shield (+0.50R tighten / +0.78R BE lock)
        """
        from app.brain.meta_learner import brain_service

        src_lessons = lessons if lessons is not None else brain_service.lessons_cache
        preserved_test_rules = {
            k: v for k, v in self._calibration_rules.items() if str(k).startswith("RULE:TEST_")
        }
        synthesized = self._mine_calibration_rules_sync(src_lessons)
        if not synthesized and not preserved_test_rules and len(src_lessons) < 15 and len(self._closed_trades) < 5:
            return []
        merged = {**{r["rule_id"]: r for r in synthesized}, **preserved_test_rules}
        self._calibration_rules = merged
        merged_list = list(merged.values())
        if brain_service.storage._pool is not None or bool(brain_service.storage._sqlite_path):
            await brain_service.storage.replace_calibration_rules(merged_list)
        return merged_list

    async def record_test_trade_calibration(
        self,
        lesson: dict[str, Any],
        pathology: str,
        entry_ctx: dict[str, Any] | None = None,
        sample_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Immediately synthesize/update an active CalibrationRuleEngine rule from every closed `/test` trade."""
        from app.brain.meta_learner import brain_service
        from app.market.instruments import INSTRUMENTS

        ctx = entry_ctx or {}
        sym = str(lesson.get("symbol") or "XAUUSD")
        st = str(lesson.get("style") or ctx.get("style") or "SCALP").upper()
        reg = str(lesson.get("regime") or ctx.get("regime") or "LOW_VOL")
        pnl_r = float(lesson.get("pnl_r") or 0.0)
        mfe_r = float(lesson.get("mfe_r") or 0.0)
        adx_val = float(lesson.get("adx") or ctx.get("adx") or 20.0)
        conf_sc = float(ctx.get("confluence_score") or 60.0)
        ac = INSTRUMENTS[sym].asset_class if sym in INSTRUMENTS else "CRYPTO"
        now_iso = _now_iso()

        if pathology == "STOP_TOO_TIGHT_WICKED":
            rid = f"RULE:TEST_STOP_BUFFER:{sym}:{reg}"
            rule = {
                "rule_id": rid,
                "rule_type": "STOP_BUFFER_WIDEN",
                "symbol": sym,
                "style": st,
                "regime": reg,
                "utc_hour": -1,
                "delta_score": -1.5,
                "params": {"sl_atr_bonus": 0.20, "regime": reg},
                "samples": int((self._calibration_rules.get(rid) or {}).get("samples", 0)) + 1,
                "win_rate_pct": 0.0,
                "profit_factor": 0.85,
                "expectancy_r": round(pnl_r, 3),
                "active": True,
                "reason_tr": f"{sym} [{reg}] stop sonrası hedefe ulaştı (iğne avı) -> ATR stop tamponu +0.20x genişletildi",
                "updated_at": now_iso,
            }
        elif sample_weight <= 0.55 and pnl_r <= 0.0:
            rid = f"RULE:TEST_LOW_CONF:{sym}:{st}"
            rule = {
                "rule_id": rid,
                "rule_type": "LOW_CONFLUENCE_SHIELD",
                "symbol": sym,
                "style": st,
                "regime": reg,
                "utc_hour": -1,
                "delta_score": -2.5,
                "params": {"min_confluence_guard": 48},
                "samples": int((self._calibration_rules.get(rid) or {}).get("samples", 0)) + 1,
                "win_rate_pct": 0.0,
                "profit_factor": 0.70,
                "expectancy_r": round(pnl_r, 3),
                "active": True,
                "reason_tr": f"{sym} düşük teyit (Skor {conf_sc:.0f}) ters işlem kaybı -> Düşük teyit filtresi güçlendirildi",
                "updated_at": now_iso,
            }
        elif pnl_r < 0.0 and (pathology == "REVERSED_FROM_PROFIT" or mfe_r >= 0.40):
            rid = f"RULE:TEST_MFE_LOCK:{ac}"
            rule = {
                "rule_id": rid,
                "rule_type": "ADAPTIVE_MFE_LOCK",
                "symbol": ac,
                "style": "ALL",
                "regime": "ALL",
                "utc_hour": -1,
                "delta_score": 1.5,
                "params": {"soft_r": 0.48, "lock_r": 0.72, "be_r": 0.15},
                "samples": int((self._calibration_rules.get(rid) or {}).get("samples", 0)) + 1,
                "win_rate_pct": 45.0,
                "profit_factor": 1.25,
                "expectancy_r": round(pnl_r, 3),
                "active": True,
                "reason_tr": f"{ac} MFE +{mfe_r:.2f}R kârdan dönüş -> +0.48R erken SL daraltma kalkanı aktif",
                "updated_at": now_iso,
            }
            self._calibration_rules[f"RULE:MFE_LOCK:{ac}"] = {**rule, "rule_id": f"RULE:MFE_LOCK:{ac}"}
        elif pnl_r > 0.0:
            rid = f"RULE:TEST_SHIFT:{sym}:{st}"
            boost = 2.0 if pnl_r >= 0.65 else 1.5
            rule = {
                "rule_id": rid,
                "rule_type": "CONFLUENCE_SHIFT",
                "symbol": sym,
                "style": st,
                "regime": reg,
                "utc_hour": -1,
                "delta_score": boost,
                "params": {"threshold_shift": -boost},
                "samples": int((self._calibration_rules.get(rid) or {}).get("samples", 0)) + 1,
                "win_rate_pct": 100.0,
                "profit_factor": 2.10,
                "expectancy_r": round(pnl_r, 3),
                "active": True,
                "reason_tr": f"{sym} {st} [{reg}] {pnl_r:+.2f}R net kâr -> Kurulum önceliği +{boost:.1f}p artırıldı",
                "updated_at": now_iso,
            }
        else:
            rid = f"RULE:TEST_SHIFT:{sym}:{st}"
            pen = -3.0 if (adx_val < 20.0 or pathology in ("FALSE_BREAKOUT_CHOP", "WRONG_DIRECTION_OR_CHOP")) else -2.0
            rule = {
                "rule_id": rid,
                "rule_type": "CONFLUENCE_SHIFT",
                "symbol": sym,
                "style": st,
                "regime": reg,
                "utc_hour": -1,
                "delta_score": pen,
                "params": {"threshold_shift": abs(pen)},
                "samples": int((self._calibration_rules.get(rid) or {}).get("samples", 0)) + 1,
                "win_rate_pct": 0.0,
                "profit_factor": 0.75,
                "expectancy_r": round(pnl_r, 3),
                "active": True,
                "reason_tr": f"{sym} {st} [{reg}] ADX {adx_val:.0f} ({pnl_r:+.2f}R) -> Min. skor eşiği +{abs(pen):.1f}p artırıldı",
                "updated_at": now_iso,
            }

        self._calibration_rules[rule["rule_id"]] = rule
        if brain_service.storage._pool is not None or bool(brain_service.storage._sqlite_path):
            await brain_service.storage.replace_calibration_rules(list(self._calibration_rules.values()))
        return rule

    def get_mfe_lock_thresholds(self, asset_class: str) -> tuple[float, float, float]:
        """Return (soft_trigger_r, lock_trigger_r, lock_be_r) with CalibrationRuleEngine override."""
        rl = self._calibration_rules.get(f"RULE:MFE_LOCK:{asset_class}")
        if rl and rl.get("active", True):
            p = rl.get("params") or {}
            return (
                float(p.get("soft_r", MFE_SOFT_TRIGGER_R)),
                float(p.get("lock_r", MFE_LOCK_TRIGGER_R)),
                float(p.get("be_r", MFE_LOCK_BE_R)),
            )
        return MFE_SOFT_TRIGGER_R, MFE_LOCK_TRIGGER_R, MFE_LOCK_BE_R

    def current_virtual_equity(self) -> float:
        realized = sum(float(t.get("realized_pnl", 0.0)) for t in self._closed_trades) + sum(
            float(t.get("realized_pnl", 0.0)) for t in self._open_by_key.values()
        )
        unrealized = sum(float(t.get("unrealized_pnl", 0.0)) for t in self._open_by_key.values())
        return round(max(1.0, VIRTUAL_STARTING_EQUITY + realized + unrealized), 2)

    def get_calibration_adjustment(
        self,
        engine_key: str,
        symbol: str,
        style: str,
        regime: str,
        utc_hour: int | None = None,
    ) -> tuple[float, str]:
        """Fast synchronous lookup used directly inside ConfluenceScorer.evaluate()."""
        st = (style or "INTRADAY").upper()
        reg = regime or "LOW_VOL"
        sym_row = self._calibrations.get(f"SYM:{symbol}:{st}")
        eng_row = self._calibrations.get(f"ENG:{engine_key}:{st}:{reg}")

        d_sym = float(sym_row["delta_score"]) if sym_row else 0.0
        d_eng = float(eng_row["delta_score"]) if eng_row else 0.0

        # Fall back to synthesized CalibrationRuleEngine rules when empirical live bucket has < 5 trades
        if abs(d_sym) < 1e-6 and abs(d_eng) < 1e-6 and self._calibration_rules:
            rule_delta = 0.0
            rule_reasons: list[str] = []
            shift_rl = self._calibration_rules.get(f"RULE:TEST_SHIFT:{symbol}:{st}") or self._calibration_rules.get(
                f"RULE:SHIFT:{symbol}:{st}"
            )
            if shift_rl and shift_rl.get("active", True):
                rule_delta += float(shift_rl.get("delta_score", 0.0))
                rule_reasons.append(str(shift_rl.get("reason_tr") or ""))
            sb_rl = self._calibration_rules.get(f"RULE:TEST_STOP_BUFFER:{symbol}:{reg}")
            if sb_rl and sb_rl.get("active", True):
                rule_delta += float(sb_rl.get("delta_score", 0.0))
                rule_reasons.append(str(sb_rl.get("reason_tr") or ""))
            if utc_hour is not None:
                dh_rl = self._calibration_rules.get(f"RULE:DEAD_HOUR:{symbol}:{int(utc_hour) % 24:02d}")
                if dh_rl and dh_rl.get("active", True):
                    rule_delta += float(dh_rl.get("delta_score", 0.0))
                    rule_reasons.append(str(dh_rl.get("reason_tr") or ""))
            if abs(rule_delta) >= 0.1:
                clamped = round(max(-10.0, min(5.0, rule_delta)), 2)
                if -2.0 < clamped < 0.0:
                    clamped = -2.0
                elif 0.0 < clamped < 1.5:
                    clamped = 1.5
                return clamped, " · ".join(r for r in rule_reasons if r)
            return 0.0, ""

        if abs(d_sym) < 1e-6 and abs(d_eng) < 1e-6:
            return 0.0, ""
        if abs(d_sym) >= 1e-6 and abs(d_eng) < 1e-6:
            return d_sym, str(sym_row["reason_tr"]) if sym_row else ""
        if abs(d_eng) >= 1e-6 and abs(d_sym) < 1e-6:
            return d_eng, str(eng_row["reason_tr"]) if eng_row else ""

        # Combine pair-specific (65%) and engine-regime (35%) evidence within exact [-10, -2] / [+1.5, +5] bounds
        if d_sym < 0 and d_eng < 0:
            comb = round(max(-10.0, min(-2.0, d_sym * 0.65 + d_eng * 0.55)), 2)
            return comb, f"{symbol}/{st} + {engine_key} ortak ceza ({comb:+.1f}p)"
        if d_sym > 0 and d_eng > 0:
            comb = round(max(1.5, min(5.0, d_sym * 0.65 + d_eng * 0.55)), 2)
            return comb, f"{symbol}/{st} + {engine_key} ortak bonus ({comb:+.1f}p)"

        # Pair-level evidence overrides conflicting engine average
        net = round(max(-10.0, min(5.0, d_sym + d_eng * 0.35)), 2)
        if -2.0 < net < 0.0:
            net = -2.0 if d_sym <= -2.0 else 0.0
        elif 0.0 < net < 1.5:
            net = 1.5 if d_sym >= 1.5 else 0.0
        return net, str((sym_row or eng_row or {}).get("reason_tr") or "")

    async def on_qualified_signal(
        self,
        sig: SignalRecord,
        tick: TickSnapshot,
        live_features: dict[str, Any] | None = None,
        now_ts: float | None = None,
        persist_in_bg: bool = False,
        mode: str | None = None,
    ) -> dict[str, Any] | None:
        """Auto-open a persistent simulated position on any QUALIFIED (LIVE_FORWARD or OBSERVATION CALIBRATION) signal."""
        is_obs_calib = sig.pair_tier == "OBSERVATION" or mode == "CALIBRATION"
        if sig.status != "QUALIFIED" or (not sig.can_execute and not is_obs_calib):
            return None
        if sig.direction not in ("BUY", "SELL"):
            return None
        if str(getattr(tick, "status", "")) != "LIVE" or not getattr(tick, "market_open", True) or tick.price <= 0:
            return None
        eff_mode = "CALIBRATION" if is_obs_calib else "LIVE_FORWARD"

        now = now_ts if now_ts is not None else time.time()
        style = (sig.style or "INTRADAY").upper()
        key = (sig.symbol, style)

        async with self._lock:
            if key in self._open_by_key:
                return None
            last_close = self._cooldowns.get((sig.symbol, style, sig.direction), 0.0)
            if last_close > 0 and (now - last_close) < REENTRY_COOLDOWN_SEC:
                return None

            spec = get_instrument(sig.symbol)
            live_px = float(tick.price)
            atr_live = resolve_live_atr(spec.symbol)
            raw_risk_px = max(abs(((sig.entry_low + sig.entry_high) * 0.5) - sig.stop_loss), spec.pip_size * 3.0)
            eff_atr = atr_live if (atr_live and atr_live > 0) else raw_risk_px

            utc_hour = datetime.fromtimestamp(now, tz=timezone.utc).hour
            from app.quant.alpha_v9 import EV_MIN_GATE_R, evaluate_quant_v9_entry

            bars_q9 = (
                ring_store.get_candles(spec.symbol, sig.timeframe or "15m")
                or ring_store.get_candles(spec.symbol, "15m")
                or ring_store.get_candles(spec.symbol, "5m")
                or []
            )
            q9_eval = evaluate_quant_v9_entry(
                spec=spec,
                live_price=live_px,
                spread_pips=float(getattr(tick, "spread_pips", 0.5) or 0.5),
                bars=bars_q9,
                base_signal=sig,
                style=style,
                base_stake_usd=25.0,
                max_stake_usd=50.0,
                min_confluence_score=58.0,
                min_ml_win_prob=50.0,
                min_net_rr=1.55 if style == "SCALP" else 1.75,
                min_ev_r=EV_MIN_GATE_R,
                utc_hour=utc_hour,
                allow_cold_bars_signal=True,
            )
            if not q9_eval.get("approved") and not is_obs_calib:
                return None

            cost_bd = real_cost_model.evaluate_trade_cost(
                spec=spec,
                entry_price=live_px,
                stop_loss=sig.stop_loss,
                tp1_price=sig.tp1,
                utc_hour=utc_hour,
                live_spread_pips=tick.spread_pips,
                atr_val=eff_atr,
            )
            entry_slip_px = cost_bd.spread_px * 0.5 + cost_bd.slippage_px * 0.5
            if sig.direction == "BUY":
                fill_entry = round(live_px + entry_slip_px, spec.decimals)
            else:
                fill_entry = round(max(spec.pip_size, live_px - entry_slip_px), spec.decimals)

            # Enforce Quant v9 Asymmetric Triple-Barrier Geometry (TP1 >= 1.40R, Runner TP2/TP3 >= 3.2R-3.5R)
            sl_px, tp1_px, tp2_px, tp3_px = _enforce_fill_geometry(
                spec, sig.direction, fill_entry, sig.stop_loss, sig.tp1, sig.tp2, sig.tp3
            )
            risk_px = max(abs(fill_entry - sl_px), spec.pip_size * 2.0, 1e-9)
            d_sign = 1.0 if sig.direction == "BUY" else -1.0
            if abs(tp1_px - fill_entry) < 1.40 * risk_px:
                tp1_px = round(max(spec.pip_size, fill_entry + d_sign * (1.45 * risk_px)), spec.decimals)
            if abs(tp2_px - fill_entry) < 2.80 * risk_px:
                tp2_px = round(max(spec.pip_size, fill_entry + d_sign * (3.20 * risk_px)), spec.decimals)
            if abs(tp3_px - fill_entry) < 3.40 * risk_px:
                tp3_px = round(max(spec.pip_size, fill_entry + d_sign * (3.50 * risk_px)), spec.decimals)

            kelly_m = float(q9_eval.get("kelly_mult") or 1.0) if q9_eval.get("approved") else 0.85
            eff_risk_pct = round(max(0.60, min(1.40, SIM_RISK_PCT * kelly_m)), 3)
            equity = self.current_virtual_equity()
            qty = calculate_position_size(
                symbol=spec.symbol,
                equity=equity,
                risk_pct=eff_risk_pct,
                entry_price=fill_entry,
                stop_loss=sl_px,
            )
            if qty <= 0:
                return None

            tel = compute_position_telemetry(
                spec=spec,
                direction=sig.direction,
                entry_price=fill_entry,
                stop_loss=sl_px,
                tp2=tp2_px,
                qty=qty,
                pnl=0.0,
                max_leverage=SIM_MAX_LEVERAGE,
                requested_leverage=min(SIM_MAX_LEVERAGE, max(1, int(sig.recommended_leverage or 1))),
                enforce_safe_buffer=True,
                use_mt5_margin_leverage=True,
                account_equity_usd=equity,
            )
            risk_usd = max(abs(compute_pnl_raw(spec.symbol, sig.direction, qty, fill_entry, sl_px)), 0.10)
            entry_cost_usd = abs(compute_pnl_raw(spec.symbol, sig.direction, qty, live_px, fill_entry))

            merged_live_feats = dict(q9_eval.get("features") or {})
            if isinstance(live_features, dict):
                merged_live_feats.update(live_features)

            snap_dict, snap_json = capture_entry_snapshot(
                symbol=spec.symbol,
                style=style,
                direction=sig.direction,
                signal=sig,
                tick=tick,
                live_features=merged_live_feats if merged_live_feats else live_features,
                ai_sentiment=float((merged_live_feats or {}).get("news_sentiment", 0.0)),
                active_regime=sig.active_regime,
            )

            trade_row: dict[str, Any] = {
                "id": uuid.uuid4().hex[:14],
                "signal_id": sig.id,
                "symbol": spec.symbol,
                "display_name": spec.display_name,
                "asset_class": spec.asset_class,
                "style": style,
                "timeframe": sig.timeframe,
                "engine_key": sig.engine_key or spec.engine_key,
                "pattern_name": sig.pattern_name,
                "regime": str(snap_dict.get("active_regime") or sig.active_regime or "LOW_VOL"),
                "direction": sig.direction,
                "confidence": int(sig.confidence),
                "entry_price": fill_entry,
                "current_price": live_px,
                "initial_stop_loss": sl_px,
                "stop_loss": sl_px,
                "tp1": tp1_px,
                "tp2": tp2_px,
                "tp3": tp3_px,
                "initial_quantity": qty,
                "quantity": qty,
                "leverage": float(tel.leverage),
                "margin_used": float(tel.margin_used),
                "risk_usd": round(risk_usd, 2),
                "risk_px": risk_px,
                "atr_val": float(eff_atr),
                "tp1_hit": False,
                "tp2_hit": False,
                "breakeven_armed": False,
                "trailing_active": False,
                "best_price": fill_entry,
                "mfe_r": 0.0,
                "mae_r": 0.0,
                "realized_pnl": 0.0,
                "unrealized_pnl": round(compute_pnl_raw(spec.symbol, sig.direction, qty, fill_entry, live_px), 2),
                "total_cost_usd": round(entry_cost_usd, 4),
                "pnl_r": 0.0,
                "pnl_pct": 0.0,
                "roe_pct": 0.0,
                "status": "OPEN",
                "mode": eff_mode,
                "exit_reason": None,
                "pathology": None,
                "entry_snapshot_json": snap_json,
                "opened_at": _now_iso(now),
                "opened_ts": now,
                "closed_at": None,
                "closed_ts": None,
            }

            from app.brain.meta_learner import brain_service

            self._open_by_key[key] = trade_row
            if brain_service.storage._pool is not None or bool(brain_service.storage._sqlite_path):
                if persist_in_bg:
                    bg_t = asyncio.create_task(
                        brain_service.storage.upsert_simulated_signal_trade(dict(trade_row))
                    )
                    self._bg_tasks.add(bg_t)
                    bg_t.add_done_callback(self._bg_tasks.discard)
                else:
                    await brain_service.storage.upsert_simulated_signal_trade(trade_row)
            self.dirty_ws = True
            return dict(trade_row)

    def _slice_exit_cost_usd(
        self,
        spec: InstrumentSpec,
        direction: str,
        entry_price: float,
        initial_sl: float,
        tp1: float,
        slice_qty: float,
        now_ts: float,
    ) -> float:
        utc_h = datetime.fromtimestamp(now_ts, tz=timezone.utc).hour
        cost_bd = real_cost_model.evaluate_trade_cost(
            spec=spec,
            entry_price=entry_price,
            stop_loss=initial_sl,
            tp1_price=tp1,
            utc_hour=utc_h,
        )
        # Entry already absorbed 0.5*spread + 0.5*slippage via fill_entry; deduct remaining exit half + roundtrip fee
        rem_cost_px = cost_bd.fee_px + cost_bd.spread_px * 0.5 + cost_bd.slippage_px * 0.5 + cost_bd.funding_px
        return abs(compute_pnl_raw(spec.symbol, direction, slice_qty, entry_price, entry_price + rem_cost_px))

    async def on_ticks(
        self,
        prices: dict[str, float],
        now_ts: float | None = None,
        await_background: bool = False,
    ) -> list[dict[str, Any]]:
        """Evaluate all open simulated signal positions tick-by-tick (MFE/MAE, TP1, TP2, Chandelier, SL)."""
        if not self._open_by_key or not prices:
            return []

        now = now_ts if now_ts is not None else time.time()
        closed_now: list[dict[str, Any]] = []
        state_mutated: list[dict[str, Any]] = []
        mtm_rows: list[dict[str, Any]] = []

        async with self._lock:
            for key, tr in list(self._open_by_key.items()):
                sym = str(tr["symbol"])
                px_raw = prices.get(sym)
                if px_raw is None or px_raw <= 0:
                    continue

                px = float(px_raw)
                spec = get_instrument(sym)
                direction = str(tr["direction"])
                is_buy = direction == "BUY"
                d = 1.0 if is_buy else -1.0
                entry = float(tr["entry_price"])
                init_sl = float(tr["initial_stop_loss"] or tr["stop_loss"])
                risk_px = max(float(tr.get("risk_px") or 0.0), abs(entry - init_sl), spec.pip_size * 2.0, 1e-9)
                init_qty = max(float(tr.get("initial_quantity") or tr["quantity"]), 1e-9)
                risk_usd = max(float(tr.get("risk_usd") or 0.0), abs(compute_pnl_raw(sym, direction, init_qty, entry, init_sl)), 1e-6)

                from app.quant.alpha_v9 import manage_quant_v9_open_position

                snap_meta = unpack_entry_snapshot(
                    tr.get("entry_snapshot_json"),
                    fallback_symbol=sym,
                    fallback_style=str(tr.get("style") or "INTRADAY"),
                    fallback_regime=str(tr.get("regime") or "LOW_VOL"),
                )
                q_reg = str(snap_meta.get("quant_regime") or "TREND_EXPANSION")
                er_val = float(snap_meta.get("kaufman_er_20", 0.35) or 0.35)
                tf_sec = 300.0 if str(tr.get("timeframe") or "15m") == "5m" else (14400.0 if str(tr.get("timeframe")) == "4h" else 900.0)
                hold_bars = max(0.0, (now - float(tr.get("opened_ts") or now)) / tf_sec)
                live_atr = resolve_live_atr(sym) or float(tr.get("atr_val") or (risk_px / 1.35))
                tr["atr_val"] = float(live_atr)
                tr["current_price"] = px

                step_out = manage_quant_v9_open_position(
                    direction=direction,
                    entry_price=entry,
                    current_price=px,
                    initial_stop_loss=init_sl,
                    current_stop_loss=float(tr["stop_loss"]),
                    tp1_price=float(tr["tp1"]),
                    tp2_price=float(tr["tp2"]),
                    tp3_price=float(tr["tp3"]),
                    best_price=float(tr.get("best_price") or entry),
                    mfe_r=float(tr.get("mfe_r") or 0.0),
                    mae_r=float(tr.get("mae_r") or 0.0),
                    tp1_hit=bool(tr.get("tp1_hit")),
                    tp2_hit=bool(tr.get("tp2_hit")),
                    breakeven_armed=bool(tr.get("breakeven_armed")),
                    trailing_active=bool(tr.get("trailing_active")),
                    atr_val=float(live_atr),
                    decimals=spec.decimals,
                    pip_size=spec.pip_size,
                    quant_regime=q_reg,
                    hold_bars=hold_bars,
                    kaufman_er=er_val,
                )

                tr["best_price"] = step_out["best_price"]
                tr["mfe_r"] = step_out["mfe_r"]
                tr["mae_r"] = step_out["mae_r"]
                tr["stop_loss"] = step_out["stop_loss"]
                tr["tp1_hit"] = step_out["tp1_hit"]
                tr["tp2_hit"] = step_out["tp2_hit"]
                tr["breakeven_armed"] = step_out["breakeven_armed"]
                tr["trailing_active"] = step_out["trailing_active"]
                stage_changed = bool(step_out["stage_changed"])

                # Apply 30% TP1 partial (60% in MR) when +1.40R reached
                if step_out["scale_tp1"]:
                    part_frac = float(step_out["scale_tp1_fraction"] or TP1_FRACTION)
                    c_qty = min(round(init_qty * part_frac, 8), float(tr["quantity"]))
                    if c_qty > 0:
                        gross_part = compute_pnl_raw(sym, direction, c_qty, entry, px)
                        cost_part = self._slice_exit_cost_usd(spec, direction, entry, init_sl, float(tr["tp1"]), c_qty, now)
                        net_part = gross_part - cost_part
                        tr["quantity"] = max(0.0, round(float(tr["quantity"]) - c_qty, 8))
                        tr["realized_pnl"] = round(float(tr.get("realized_pnl") or 0.0) + net_part, 2)
                        tr["total_cost_usd"] = round(float(tr.get("total_cost_usd") or 0.0) + cost_part, 4)

                if step_out["action"] == "CLOSE" or float(tr["quantity"]) <= 1e-10:
                    reason_close = str(step_out["exit_reason"] or "TAKE_PROFIT_3")
                    close_px = float(step_out["exit_price"] or px)
                    self._finalize_close_in_memory(tr, spec, close_px, reason_close, now, risk_usd)
                    self._open_by_key.pop(key, None)
                    closed_now.append(tr)
                    continue

                rem_qty = float(tr["quantity"])
                est_rem_cost = self._slice_exit_cost_usd(spec, direction, entry, init_sl, float(tr["tp1"]), rem_qty, now)
                unreal = round(compute_pnl_raw(sym, direction, rem_qty, entry, px) - est_rem_cost, 2)
                tot_pnl = float(tr.get("realized_pnl") or 0.0) + unreal
                tr["unrealized_pnl"] = unreal
                tr["pnl_r"] = round(tot_pnl / risk_usd, 3)
                tr["pnl_pct"] = round((tot_pnl / VIRTUAL_STARTING_EQUITY) * 100.0, 3)
                tr["roe_pct"] = compute_roe_pct(tot_pnl, float(tr.get("margin_used") or 0.0))

                if stage_changed:
                    state_mutated.append(dict(tr))
                else:
                    mtm_rows.append(dict(tr))

            from app.brain.meta_learner import brain_service

            to_save = list(closed_now) + state_mutated
            if mtm_rows and (now - self._last_mtm_persist_ts) >= 5.0:
                self._last_mtm_persist_ts = now
                to_save.extend(mtm_rows)
            if to_save and (brain_service.storage._pool is not None or bool(brain_service.storage._sqlite_path)):
                await brain_service.storage.upsert_simulated_signal_trades_batch(to_save)

        for closed_tr in closed_now:
            await self._process_closed_trade_learning(closed_tr, now, await_background=await_background)

        if closed_now or state_mutated:
            self.dirty_ws = True
        return [dict(c) for c in closed_now]

    def _finalize_close_in_memory(
        self,
        tr: dict[str, Any],
        spec: InstrumentSpec,
        close_px: float,
        reason: str,
        now_ts: float,
        risk_usd: float,
    ) -> None:
        sym = str(tr["symbol"])
        direction = str(tr["direction"])
        entry = float(tr["entry_price"])
        init_sl = float(tr["initial_stop_loss"] or tr["stop_loss"])
        rem_qty = float(tr.get("quantity") or 0.0)
        if rem_qty > 0:
            gross_rem = compute_pnl_raw(sym, direction, rem_qty, entry, close_px)
            cost_rem = self._slice_exit_cost_usd(spec, direction, entry, init_sl, float(tr["tp1"]), rem_qty, now_ts)
            net_rem = gross_rem - cost_rem
            tr["realized_pnl"] = round(float(tr.get("realized_pnl") or 0.0) + net_rem, 2)
            tr["total_cost_usd"] = round(float(tr.get("total_cost_usd") or 0.0) + cost_rem, 4)
        tr["quantity"] = 0.0
        tr["unrealized_pnl"] = 0.0
        tr["current_price"] = close_px
        tr["status"] = "CLOSED"
        tr["exit_reason"] = reason
        tr["closed_at"] = _now_iso(now_ts)
        tr["closed_ts"] = now_ts

        net_pnl = float(tr.get("realized_pnl") or 0.0)
        pnl_r = round(net_pnl / max(risk_usd, 1e-6), 3)
        tr["pnl_r"] = pnl_r
        tr["pnl_pct"] = round((net_pnl / VIRTUAL_STARTING_EQUITY) * 100.0, 3)
        tr["roe_pct"] = compute_roe_pct(net_pnl, float(tr.get("margin_used") or 0.0))

        snap = unpack_entry_snapshot(
            tr.get("entry_snapshot_json"),
            fallback_symbol=sym,
            fallback_style=str(tr.get("style") or "INTRADAY"),
            fallback_regime=str(tr.get("regime") or "LOW_VOL"),
        )
        tr["pathology"] = classify_trade_pathology(
            pnl_r=pnl_r,
            mfe_r=float(tr.get("mfe_r") or 0.0),
            chop=float(snap["chop"]),
            relative_vol=float(snap["relative_vol"]),
        )

    async def _process_closed_trade_learning(
        self,
        tr: dict[str, Any],
        now_ts: float,
        await_background: bool = False,
    ) -> None:
        from app.brain.meta_learner import brain_service

        sym = str(tr["symbol"])
        style = str(tr["style"])
        direction = str(tr["direction"])
        self._cooldowns[(sym, style, direction)] = now_ts
        self._closed_trades.insert(0, dict(tr))
        self._closed_trades = self._closed_trades[:1000]

        snap = unpack_entry_snapshot(
            tr.get("entry_snapshot_json"),
            fallback_symbol=sym,
            fallback_style=style,
            fallback_regime=str(tr.get("regime") or "LOW_VOL"),
        )
        from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES, row_to_qlib20_vector

        is_calib_mode = str(tr.get("mode") or "LIVE_FORWARD").upper() == "CALIBRATION"
        pnl_r = float(tr.get("pnl_r") or 0.0)
        q20_snap = row_to_qlib20_vector(snap)
        q20_dict = {
            name: round(float(q20_snap[i]) if math.isfinite(float(q20_snap[i])) else 0.0, 6)
            for i, name in enumerate(QUANT_V9_FEATURE_NAMES)
        }
        tb_outcome = 1 if pnl_r >= 0.35 else 0
        lesson = {
            "id": f"sigsim-{tr['id']}",
            "symbol": sym,
            "style": style,
            "regime": snap["regime"],
            "direction": direction,
            "leverage": float(tr.get("leverage") or 1.0),
            "pnl_r": pnl_r,
            "pnl_pct": float(tr.get("pnl_pct") or round(pnl_r * SIM_RISK_PCT, 3)),
            "roe_pct": float(tr.get("roe_pct") or 0.0),
            "mfe_r": max(0.0, float(tr.get("mfe_r") or 0.0)),
            "mae_r": abs(float(tr.get("mae_r") or 0.0)),
            "atr_ratio": float(snap["atr_ratio"]),
            "adx": float(snap["adx"]),
            "chop": float(snap["chop"]),
            "ewo": float(snap["ewo"]),
            "rsi4": float(snap["rsi4"]),
            "vwap_dist": float(snap["vwap_dist"]),
            "relative_vol": float(snap["relative_vol"]),
            "spread_ratio": float(snap["spread_ratio"]),
            "news_sentiment": float(snap["news_sentiment"]),
            "utc_hour": int(snap["utc_hour"]),
            "htf_alignment": float(snap["htf_alignment"]),
            **q20_dict,
            "features": q20_dict,
            "close_reason": str(tr.get("exit_reason") or "CLOSED"),
            "pathology": str(tr.get("pathology") or "STANDARD_RISK_STOP"),
            "outcome": tb_outcome,
            "source": "SIGNAL_SIM_CALIB" if is_calib_mode else "SIGNAL_SIM",
            "trade_source": "SHADOW_LIVE" if is_calib_mode else "PAPER_LIVE_FORWARD",
            "created_at": str(tr.get("closed_at") or _now_iso(now_ts)),
        }
        await brain_service.record_closed_trade_lesson(lesson, untouched_forward=not is_calib_mode)
        await self._rebuild_and_persist_calibrations()

        total_closed = len(self._closed_trades)
        if total_closed >= AI_REVIEW_EVERY_N and (total_closed % AI_REVIEW_EVERY_N == 0):
            if len(brain_service.lessons_cache) >= 15:
                await self.synthesize_calibration_rules(brain_service.lessons_cache)
            already = any(int(r.get("closed_milestone", 0)) == total_closed for r in self._ai_reviews)
            if not already:
                await self._generate_milestone_review_and_evolve(
                    milestone=total_closed,
                    await_evolution=await_background,
                )

    async def _rebuild_and_persist_calibrations(self) -> None:
        from app.brain.meta_learner import brain_service

        eng_buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        sym_buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for t in self._closed_trades:
            ek = str(t.get("engine_key") or get_instrument(str(t["symbol"])).engine_key)
            st = str(t.get("style") or "INTRADAY").upper()
            reg = str(t.get("regime") or "LOW_VOL")
            sym = str(t["symbol"])
            eng_buckets.setdefault((ek, st, reg), []).append(t)
            sym_buckets.setdefault((sym, st), []).append(t)

        now_iso = _now_iso()
        rows: list[dict[str, Any]] = []

        for (ek, st, reg), items in eng_buckets.items():
            row = self._summarize_calib_bucket(
                calib_key=f"ENG:{ek}:{st}:{reg}",
                scope_type="ENGINE_STYLE_REGIME",
                engine_key=ek,
                symbol="",
                style=st,
                regime=reg,
                items=items,
                now_iso=now_iso,
            )
            rows.append(row)

        for (sym, st), items in sym_buckets.items():
            row = self._summarize_calib_bucket(
                calib_key=f"SYM:{sym}:{st}",
                scope_type="SYMBOL_STYLE",
                engine_key=get_instrument(sym).engine_key,
                symbol=sym,
                style=st,
                regime="ALL",
                items=items,
                now_iso=now_iso,
            )
            rows.append(row)

        self._calibrations = {r["calib_key"]: r for r in rows}
        if rows:
            await brain_service.storage.upsert_signal_calibrations(rows)

    @staticmethod
    def _summarize_calib_bucket(
        calib_key: str,
        scope_type: str,
        engine_key: str,
        symbol: str,
        style: str,
        regime: str,
        items: list[dict[str, Any]],
        now_iso: str,
    ) -> dict[str, Any]:
        cnt = len(items)
        rs = [float(x.get("pnl_r") or 0.0) for x in items]
        wins = sum(1 for r in rs if r > 0)
        losses = cnt - wins
        wr = round((wins / cnt) * 100.0, 1) if cnt else 0.0
        gross_win = sum(r for r in rs if r > 0)
        gross_loss = abs(sum(r for r in rs if r < 0))
        pf = round(gross_win / gross_loss, 2) if gross_loss > 1e-6 else (9.99 if gross_win > 0 else 0.0)
        net_r = round(sum(rs), 3)
        exp_r = round(net_r / cnt, 3) if cnt else 0.0
        delta, reason_tr = compute_bucket_calibration_delta(cnt, wr, pf, net_r, exp_r)
        return {
            "calib_key": calib_key,
            "scope_type": scope_type,
            "engine_key": engine_key,
            "symbol": symbol,
            "style": style,
            "regime": regime,
            "closed_trades": cnt,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": wr,
            "profit_factor": pf,
            "net_r": net_r,
            "expectancy_r": exp_r,
            "delta_score": delta,
            "reason_tr": reason_tr,
            "updated_at": now_iso,
        }

    async def _generate_milestone_review_and_evolve(
        self,
        milestone: int,
        await_evolution: bool = False,
    ) -> dict[str, Any]:
        from app.brain.meta_learner import brain_service

        window = self._closed_trades[: min(20, len(self._closed_trades))]
        rs = [float(x.get("pnl_r") or 0.0) for x in window]
        wins = sum(1 for r in rs if r > 0)
        wr = round((wins / len(window)) * 100.0, 1) if window else 0.0
        gw = sum(r for r in rs if r > 0)
        gl = abs(sum(r for r in rs if r < 0))
        pf = round(gw / gl, 2) if gl > 1e-6 else (9.99 if gw > 0 else 0.0)
        net_r = round(sum(rs), 2)
        avg_mfe = round(sum(float(x.get("mfe_r") or 0.0) for x in window) / max(len(window), 1), 2)
        avg_mae = round(sum(float(x.get("mae_r") or 0.0) for x in window) / max(len(window), 1), 2)

        path_counts: dict[str, int] = {}
        pair_net: dict[str, float] = {}
        for x in window:
            p = str(x.get("pathology") or "STANDARD_RISK_STOP")
            path_counts[p] = path_counts.get(p, 0) + 1
            sym = str(x["symbol"])
            pair_net[sym] = pair_net.get(sym, 0.0) + float(x.get("pnl_r") or 0.0)

        dom_code = max(path_counts.items(), key=lambda kv: kv[1])[0] if path_counts else "STANDARD_RISK_STOP"
        dom_tr = PATHOLOGY_LABELS_TR.get(dom_code, dom_code)

        sorted_pairs = sorted(pair_net.items(), key=lambda kv: kv[1], reverse=True)
        best_pair_sum = f"{sorted_pairs[0][0]} ({sorted_pairs[0][1]:+.2f}R)" if sorted_pairs else "—"
        worst_pair_sum = f"{sorted_pairs[-1][0]} ({sorted_pairs[-1][1]:+.2f}R)" if sorted_pairs else "—"

        active_calibs = [c for c in self._calibrations.values() if abs(float(c.get("delta_score", 0.0))) >= 0.1]
        active_calibs.sort(key=lambda c: abs(float(c.get("delta_score", 0.0))), reverse=True)
        adjustments = [
            f"{c['symbol'] or c['engine_key']} ({c['style']}): {float(c['delta_score']):+.1f}p"
            for c in active_calibs[:4]
        ]
        calib_sum_tr = ", ".join(adjustments) if adjustments else "Confluence puanlarında ek ceza/bonus eşiği tetiklenmedi"

        ai_res = await ai_intelligence.generate_signal_learning_review(
            {
                "closed_milestone": milestone,
                "trades_analyzed": len(window),
                "win_rate_pct": wr,
                "profit_factor": pf,
                "net_r": net_r,
                "avg_mfe_r": avg_mfe,
                "avg_mae_r": avg_mae,
                "dominant_pathology_tr": dom_tr,
                "best_pair_summary": best_pair_sum,
                "worst_pair_summary": worst_pair_sum,
                "calibration_summary_tr": calib_sum_tr,
            }
        )

        review_row: dict[str, Any] = {
            "id": f"sigrev-{milestone}-{uuid.uuid4().hex[:6]}",
            "closed_milestone": milestone,
            "trades_analyzed": len(window),
            "win_rate_pct": wr,
            "profit_factor": pf,
            "net_r": net_r,
            "dominant_pathology": dom_code,
            "dominant_pathology_tr": dom_tr,
            "provider": ai_res["provider"],
            "review_tr": ai_res["review_tr"],
            "adjustments": adjustments,
            "adjustments_json": fast_dumps_str(adjustments),
            "created_at": _now_iso(),
        }
        self._ai_reviews.insert(0, review_row)
        self._ai_reviews = self._ai_reviews[:25]
        brain_service.last_post_mortem_tr = review_row["review_tr"]
        await brain_service.storage.save_signal_ai_review(review_row)

        active_symbols = list(dict.fromkeys(str(x["symbol"]) for x in window))[:4]
        self.evolution_triggers_count += 1

        async def _run_evo() -> None:
            try:
                await brain_service.run_evolution_cycle(symbols=active_symbols, max_pairs=2)
            except Exception:
                logger.warning("Milestone evolution cycle warning", exc_info=True)

        if await_evolution:
            await _run_evo()
        else:
            task = asyncio.create_task(_run_evo())
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

        return review_row

    async def wait_pending_tasks(self) -> None:
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)

    @staticmethod
    def _group_metrics(closed: list[dict[str, Any]], open_rows: list[dict[str, Any]]) -> dict[str, Any]:
        cnt = len(closed)
        rs = [float(x.get("pnl_r") or 0.0) for x in closed]
        pnls = [float(x.get("realized_pnl") or 0.0) for x in closed]
        wins_r = [r for r in rs if r > 0]
        loss_r = [r for r in rs if r <= 0]
        wins = len(wins_r)
        losses = cnt - wins
        wr = round((wins / cnt) * 100.0, 1) if cnt else 0.0
        gw_usd = sum(p for p in pnls if p > 0)
        gl_usd = abs(sum(p for p in pnls if p < 0))
        if gl_usd > 1e-6:
            pf = round(gw_usd / gl_usd, 2)
        else:
            gw_r = sum(wins_r)
            gl_r = abs(sum(r for r in rs if r < 0))
            pf = round(gw_r / gl_r, 2) if gl_r > 1e-6 else (9.99 if gw_r > 0 else 0.0)

        realized_closed = round(sum(pnls), 2)
        realized_open = round(sum(float(x.get("realized_pnl") or 0.0) for x in open_rows), 2)
        unrealized = round(sum(float(x.get("unrealized_pnl") or 0.0) for x in open_rows), 2)
        net_usd = round(realized_closed + realized_open + unrealized, 2)
        net_r = round(sum(rs), 2)
        avg_mfe = round(sum(float(x.get("mfe_r") or 0.0) for x in closed) / cnt, 2) if cnt else 0.0
        avg_mae = round(sum(float(x.get("mae_r") or 0.0) for x in closed) / cnt, 2) if cnt else 0.0
        avg_win_r = round(sum(wins_r) / len(wins_r), 2) if wins_r else 0.0
        avg_loss_r = round(sum(loss_r) / len(loss_r), 2) if loss_r else 0.0
        cost_usd = round(
            sum(float(x.get("total_cost_usd") or 0.0) for x in closed)
            + sum(float(x.get("total_cost_usd") or 0.0) for x in open_rows),
            2,
        )
        return {
            "open_count": len(open_rows),
            "closed_count": cnt,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": wr,
            "realized_pnl_usd": round(realized_closed + realized_open, 2),
            "unrealized_pnl_usd": unrealized,
            "net_pnl_usd": net_usd,
            "net_pnl_pct": round((net_usd / VIRTUAL_STARTING_EQUITY) * 100.0, 3),
            "net_r": net_r,
            "expectancy_r": round(net_r / cnt, 3) if cnt else 0.0,
            "profit_factor": pf,
            "avg_win_r": avg_win_r,
            "avg_loss_r": avg_loss_r,
            "avg_mfe_r": avg_mfe,
            "avg_mae_r": avg_mae,
            "total_cost_usd": cost_usd,
        }

    @staticmethod
    def _format_brain_lesson_tr(lsn: dict[str, Any]) -> dict[str, Any]:
        sym = str(lsn.get("symbol") or "—")
        st = str(lsn.get("style") or "INTRADAY").upper()
        reg = str(lsn.get("regime") or "LOW_VOL")
        direction = str(lsn.get("direction") or "BUY")
        side_tr = "AL" if direction == "BUY" else "SAT"
        pnl_r = round(float(lsn.get("pnl_r") or 0.0), 2)
        mfe_r = round(float(lsn.get("mfe_r") or 0.0), 2)
        mae_r = round(float(lsn.get("mae_r") or 0.0), 2)
        chop = round(float(lsn.get("chop") or 48.0), 1)
        adx = round(float(lsn.get("adx") or 22.0), 1)
        utc_h = int(lsn.get("utc_hour", 12)) % 24
        raw_path = str(lsn.get("pathology") or "")
        code = raw_path if raw_path in PATHOLOGY_LABELS_TR else classify_trade_pathology(
            pnl_r=pnl_r,
            mfe_r=mfe_r,
            chop=chop,
            relative_vol=float(lsn.get("relative_vol", 1.0)),
        )
        label_tr = PATHOLOGY_LABELS_TR.get(code, code)

        if code == "CLEAN_TREND_CAPTURE":
            insight_tr = (
                f"{sym} ({STYLE_LABELS_TR.get(st, st)}) {side_tr} işlemi ADX {adx:.0f} / CHOP {chop:.0f} rejiminde "
                f"+{mfe_r:.2f}R MFE üretip {pnl_r:+.2f}R net kârla kapandı."
            )
            fix_tr = "Yüksek beklenti deseni onaylandı; Confluence ve ML ağırlığı pozitif pekiştirildi."
        elif code == "REVERSED_FROM_PROFIT":
            insight_tr = (
                f"{sym} {side_tr} işlemi +{mfe_r:.2f}R kâra ulaştıktan sonra ivme kaybıyla dönüp {pnl_r:+.2f}R kapandı."
            )
            fix_tr = "Adaptif MFE Kalkanı (+0.50R stop daraltma / +0.78R başa baş kilidi) devreye alındı."
        elif code == "FALSE_BREAKOUT_CHOP":
            insight_tr = (
                f"{sym} {utc_h:02d}:00 UTC seansında CHOP {chop:.0f} yatay testerede sahte kırılıma yakalandı ({pnl_r:+.2f}R, MFE +{mfe_r:.2f}R)."
            )
            fix_tr = "Yatay/ölü seans Confluence eşiği yükseltildi; düşük hacimli kırılımlara negatif kalibrasyon uygulandı."
        else:
            insight_tr = (
                f"{sym} ({STYLE_LABELS_TR.get(st, st)}) {side_tr} kurulumu ters yönlü akışla standart risk stopuna ulaştı ({pnl_r:+.2f}R, MAE -{mae_r:.2f}R)."
            )
            fix_tr = "13 öznitelikli ML modeli ve parite ATR stop profili bu örneklemle güncellendi."

        return {
            "id": str(lsn.get("id") or f"lsn-{sym}-{st}-{utc_h}"),
            "symbol": sym,
            "style": st,
            "style_label_tr": STYLE_LABELS_TR.get(st, st),
            "regime": reg,
            "direction": direction,
            "pnl_r": pnl_r,
            "mfe_r": mfe_r,
            "mae_r": mae_r,
            "adx": adx,
            "chop": chop,
            "utc_hour": utc_h,
            "pathology": code,
            "pathology_label_tr": label_tr,
            "lesson_tr": insight_tr,
            "applied_fix_tr": fix_tr,
            "source": str(lsn.get("trade_source") or lsn.get("source") or "BRAIN_V8"),
            "created_at": str(lsn.get("created_at") or _now_iso()),
        }

    def build_report(self) -> dict[str, Any]:
        from app.brain.meta_learner import brain_service
        from app.market.instruments import INSTRUMENTS

        now_ts = time.time()
        open_list = sorted(
            [dict(v) for v in self._open_by_key.values()],
            key=lambda x: float(x.get("opened_ts") or 0.0),
            reverse=True,
        )
        closed_list = [dict(v) for v in self._closed_trades]
        kpis = self._group_metrics(closed_list, open_list)
        kpis["evolution_triggers"] = self.evolution_triggers_count
        kpis["next_review_in"] = AI_REVIEW_EVERY_N - (len(closed_list) % AI_REVIEW_EVERY_N)

        # Ensure calibration rules are populated in memory if Brain v8 already has lessons
        lessons_src = list(getattr(brain_service, "lessons_cache", []) or [])
        if not self._calibration_rules and len(lessons_src) >= 15:
            mined = self._mine_calibration_rules_sync(lessons_src)
            if mined:
                self._calibration_rules = {r["rule_id"]: r for r in mined}

        lessons_by_sym: dict[str, list[dict[str, Any]]] = {}
        lessons_by_style: dict[str, list[dict[str, Any]]] = {}
        for lsn in lessons_src:
            ls_sym = str(lsn.get("symbol") or "")
            ls_st = str(lsn.get("style") or "INTRADAY").upper()
            if ls_sym:
                lessons_by_sym.setdefault(ls_sym, []).append(lsn)
            lessons_by_style.setdefault(ls_st, []).append(lsn)

        wf_map: dict[str, Any] = getattr(brain_service, "wf_pair_metrics", {}) or {}
        TIER_LABELS_TR = {"ACTIVE": "🟢 Odak", "OBSERVATION": "🟡 İzleme", "QUARANTINE": "🔴 Karantina"}

        def _lesson_baseline(rows: list[dict[str, Any]]) -> tuple[int, float, float, float]:
            if not rows:
                return 0, 0.0, 0.0, 0.0
            rs = [float(x.get("pnl_r") or 0.0) for x in rows]
            cnt_b = len(rs)
            wins_b = sum(1 for r in rs if r > 0)
            wr_b = round((wins_b / cnt_b) * 100.0, 1)
            gw_b = sum(r for r in rs if r > 0)
            gl_b = abs(sum(r for r in rs if r < 0))
            pf_b = round(gw_b / gl_b, 2) if gl_b > 1e-6 else (9.99 if gw_b > 0 else 0.0)
            return cnt_b, wr_b, pf_b, round(sum(rs), 2)

        # Breakdown by ALL 17 Canonical Pairs (Live Sim + Brain v8 Empirical Baseline)
        by_pair: list[dict[str, Any]] = []
        for sym, spec in INSTRUMENTS.items():
            p_closed = [x for x in closed_list if x["symbol"] == sym]
            p_open = [x for x in open_list if x["symbol"] == sym]
            m = self._group_metrics(p_closed, p_open)
            has_live = (m["open_count"] + m["closed_count"]) > 0

            wf_entry = wf_map.get(sym)
            ls_cnt, ls_wr, ls_pf, ls_net_r = _lesson_baseline(lessons_by_sym.get(sym, []))
            if isinstance(wf_entry, dict) and int(wf_entry.get("oos_trades", wf_entry.get("trades", 0)) or 0) > 0:
                wfo_trades = int(wf_entry.get("oos_trades", wf_entry.get("trades", ls_cnt)) or ls_cnt)
                wfo_wr = round(float(wf_entry.get("win_rate_pct", ls_wr) or ls_wr), 1)
                wfo_pf = round(float(wf_entry.get("profit_factor", ls_pf) or ls_pf), 2)
                wfo_net_r = round(float(wf_entry.get("net_r", ls_net_r) or ls_net_r), 2)
            else:
                wfo_trades, wfo_wr, wfo_pf, wfo_net_r = ls_cnt, ls_wr, ls_pf, ls_net_r

            try:
                tier = brain_service.pruner.get_tier(sym)
            except Exception:
                tier = "OBSERVATION"

            by_pair.append(
                {
                    "symbol": sym,
                    "display_name": spec.display_name,
                    "asset_class": spec.asset_class,
                    "has_live_sim": has_live,
                    "tier": tier,
                    "tier_label_tr": TIER_LABELS_TR.get(tier, "🟡 İzleme"),
                    "wfo_trades": wfo_trades,
                    "wfo_win_rate_pct": wfo_wr,
                    "wfo_profit_factor": wfo_pf,
                    "wfo_net_r": wfo_net_r,
                    **m,
                }
            )
        tier_rank = {"ACTIVE": 2, "OBSERVATION": 1, "QUARANTINE": 0}
        by_pair.sort(
            key=lambda r: (
                1 if r["has_live_sim"] else 0,
                r["open_count"],
                r["net_pnl_usd"],
                tier_rank.get(str(r.get("tier")), 1),
                r["wfo_profit_factor"],
            ),
            reverse=True,
        )

        # Breakdown by Style (always include SCALP, INTRADAY, SWING + Brain v8 baseline)
        by_style: list[dict[str, Any]] = []
        for st in ("SCALP", "INTRADAY", "SWING"):
            s_closed = [x for x in closed_list if str(x.get("style")).upper() == st]
            s_open = [x for x in open_list if str(x.get("style")).upper() == st]
            m = self._group_metrics(s_closed, s_open)
            b_cnt, b_wr, b_pf, b_net_r = _lesson_baseline(lessons_by_style.get(st, []))
            by_style.append(
                {
                    "style": st,
                    "style_label_tr": STYLE_LABELS_TR.get(st, st),
                    "has_live_sim": (m["open_count"] + m["closed_count"]) > 0,
                    "baseline_trades": b_cnt,
                    "baseline_win_rate_pct": b_wr,
                    "baseline_profit_factor": b_pf,
                    "baseline_net_r": b_net_r,
                    **m,
                }
            )

        # Breakdown by Engine / Pattern
        eng_keys = sorted(
            {
                (str(x.get("engine_key") or ""), str(x.get("pattern_name") or ""), str(x.get("style") or "INTRADAY"))
                for x in (closed_list + open_list)
            }
        )
        by_engine: list[dict[str, Any]] = []
        for ek, pat, st in eng_keys:
            e_closed = [
                x
                for x in closed_list
                if str(x.get("engine_key") or "") == ek
                and str(x.get("pattern_name") or "") == pat
                and str(x.get("style") or "INTRADAY") == st
            ]
            e_open = [
                x
                for x in open_list
                if str(x.get("engine_key") or "") == ek
                and str(x.get("pattern_name") or "") == pat
                and str(x.get("style") or "INTRADAY") == st
            ]
            m = self._group_metrics(e_closed, e_open)
            by_engine.append({"engine_key": ek, "pattern_name": pat, "style": st, **m})
        by_engine.sort(key=lambda r: (r["closed_count"], r["net_r"]), reverse=True)

        # Pathology Breakdown (live closed if present, else Brain v8 lesson pathologies)
        pathology_src = closed_list if closed_list else lessons_src
        pathology_breakdown: list[dict[str, Any]] = []
        for code, label_tr in PATHOLOGY_LABELS_TR.items():
            subset = [
                x
                for x in pathology_src
                if (
                    str(x.get("pathology") or "") == code
                    or (
                        not x.get("pathology")
                        and classify_trade_pathology(
                            float(x.get("pnl_r") or 0.0),
                            float(x.get("mfe_r") or 0.0),
                            float(x.get("chop") or 48.0),
                            float(x.get("relative_vol") or 1.0),
                        )
                        == code
                    )
                )
            ]
            if not subset and pathology_src:
                continue
            pathology_breakdown.append(
                {
                    "pathology": code,
                    "label_tr": label_tr,
                    "count": len(subset),
                    "share_pct": round((len(subset) / len(pathology_src)) * 100.0, 1) if pathology_src else 0.0,
                    "net_r": round(sum(float(x.get("pnl_r") or 0.0) for x in subset), 2),
                }
            )

        empirical_calibs = [dict(c) for c in self._calibrations.values()]
        seen_sym_styles = {
            (str(c.get("symbol")), str(c.get("style")))
            for c in empirical_calibs
            if abs(float(c.get("delta_score", 0.0))) >= 0.1
        }
        rule_calibs: list[dict[str, Any]] = []
        for rl in self._calibration_rules.values():
            if not rl.get("active", True):
                continue
            rt = str(rl.get("rule_type") or "")
            sym_r = str(rl.get("symbol") or "")
            st_r = str(rl.get("style") or "ALL")
            if rt == "CONFLUENCE_SHIFT" and (sym_r, st_r) in seen_sym_styles:
                continue
            samples_n = int(rl.get("samples", 0))
            wr_r = float(rl.get("win_rate_pct", 0.0))
            wins_n = int(round(samples_n * wr_r / 100.0))
            rule_calibs.append(
                {
                    "calib_key": str(rl["rule_id"]),
                    "scope_type": rt if rt in ("DEAD_HOUR_BLOCK", "ADAPTIVE_MFE_LOCK") else "SYMBOL_STYLE",
                    "engine_key": rt,
                    "symbol": sym_r,
                    "style": st_r if st_r != "ALL" else (f"{int(rl.get('utc_hour', 0)):02d}:00 UTC" if rt == "DEAD_HOUR_BLOCK" else "7/24"),
                    "regime": str(rl.get("regime") or "ALL"),
                    "closed_trades": samples_n,
                    "wins": wins_n,
                    "losses": max(0, samples_n - wins_n),
                    "win_rate_pct": wr_r,
                    "profit_factor": float(rl.get("profit_factor", 0.0)),
                    "net_r": round(float(rl.get("expectancy_r", 0.0)) * samples_n, 2),
                    "expectancy_r": float(rl.get("expectancy_r", 0.0)),
                    "delta_score": float(rl.get("delta_score", 0.0)),
                    "reason_tr": str(rl.get("reason_tr") or ""),
                    "updated_at": str(rl.get("updated_at") or _now_iso()),
                }
            )

        active_calibs = sorted(
            empirical_calibs + rule_calibs,
            key=lambda c: (abs(float(c.get("delta_score", 0.0))), int(c.get("closed_trades", 0))),
            reverse=True,
        )
        kpis["active_rules_count"] = sum(
            1 for c in active_calibs if abs(float(c.get("delta_score", 0.0))) >= 0.1
        )

        recent_closed_out: list[dict[str, Any]] = []
        for c in closed_list[:40]:
            code = str(c.get("pathology") or "STANDARD_RISK_STOP")
            recent_closed_out.append(
                {
                    **c,
                    "pathology": code,
                    "pathology_label_tr": PATHOLOGY_LABELS_TR.get(code, code),
                }
            )

        reviews_out: list[dict[str, Any]] = []
        for rev in self._ai_reviews[:15]:
            code = str(rev.get("dominant_pathology") or "")
            reviews_out.append(
                {
                    **rev,
                    "dominant_pathology_tr": rev.get("dominant_pathology_tr") or PATHOLOGY_LABELS_TR.get(code, code),
                }
            )

        # Structured Turkish AI lessons directly from Brain v8 memory
        sorted_lessons = sorted(
            lessons_src,
            key=lambda x: str(x.get("created_at") or ""),
            reverse=True,
        )
        ai_lessons_out = [self._format_brain_lesson_tr(lsn) for lsn in sorted_lessons[:30]]
        total_lessons_count = max(
            int(getattr(brain_service, "total_lessons", 0) or 0),
            len(lessons_src),
            len(closed_list),
        )
        kpis["total_lessons_count"] = total_lessons_count

        # Build $100-normalized live equity curve for Oto-Sinyal ($100) mode
        eq_curve: list[dict[str, Any]] = []
        chron_closed = sorted(
            closed_list,
            key=lambda x: float(x.get("closed_ts") or x.get("opened_ts") or 0.0),
        )
        first_ts = (
            int(float(chron_closed[0].get("opened_ts") or chron_closed[0].get("closed_ts") or (now_ts - 60))) - 60
            if chron_closed
            else int(now_ts) - 60
        )
        running_eq = VIRTUAL_STARTING_EQUITY
        eq_curve.append({"t": first_ts, "equity": round(running_eq, 2)})
        for c_tr in chron_closed:
            running_eq += float(c_tr.get("realized_pnl") or 0.0)
            c_ts = int(float(c_tr.get("closed_ts") or c_tr.get("opened_ts") or now_ts))
            eq_curve.append({"t": max(first_ts + 1, c_ts), "equity": round(max(1.0, running_eq), 2)})
        current_eq = round(max(1.0, VIRTUAL_STARTING_EQUITY + kpis["net_pnl_usd"]), 2)
        eq_curve.append({"t": max(eq_curve[-1]["t"] + 1, int(now_ts)), "equity": current_eq})

        from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR
        from app.quant.alpha_v9 import QUANT_V9_EXIT_PARAMS, get_pool80_universe_telemetry

        uni_tel = get_pool80_universe_telemetry()
        return {
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "brain_version": max(ENGINE_VERSION_MAJOR, int(getattr(brain_service, "brain_version", ENGINE_VERSION_MAJOR) or ENGINE_VERSION_MAJOR)),
            "engine_arch": ENGINE_ARCH,
            "pool_size": uni_tel["pool_size"],
            "active_pairs_count": uni_tel["active_pairs_count"],
            "exit_physics": dict(QUANT_V9_EXIT_PARAMS),
            "tp1_trigger_r": QUANT_V9_EXIT_PARAMS["tp1_trigger_r"],
            "atr_trail_mult": QUANT_V9_EXIT_PARAMS["atr_trail_mult"],
            "ev_min_r": QUANT_V9_EXIT_PARAMS["ev_min_r"],
            "updated_at": _now_iso(),
            "virtual_equity": {
                "starting_equity": VIRTUAL_STARTING_EQUITY,
                "current_equity": current_eq,
                "realized_pnl_usd": kpis["realized_pnl_usd"],
                "unrealized_pnl_usd": kpis["unrealized_pnl_usd"],
            },
            "equity_curve": eq_curve[-600:],
            "kpis": kpis,
            "by_pair": by_pair,
            "by_style": by_style,
            "by_engine": by_engine[:20],
            "pathology_breakdown": pathology_breakdown,
            "active_calibrations": active_calibs,
            "calibration_rules": list(self._calibration_rules.values()),
            "open_trades": open_list,
            "recent_closed": recent_closed_out,
            "ai_reviews": reviews_out,
            "ai_lessons": ai_lessons_out,
            "total_lessons_count": total_lessons_count,
        }


signal_learner = SignalSelfLearningEngine()
signal_simulator_service = signal_learner
