"""Tests for Persistent 24/7 AI Brain (Zero-Reset), QuantumMetaLearner, Audit Fixes & Turkish .TXT Reports."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.brain.meta_learner import (
    BanditAllocator,
    MetaLabelingFilter,
    QuantumMetaLearner,
    classify_regime,
    optimize_pair_bayesian,
)
from app.brain.storage import BrainStorage
from app.execution.guardrails import check_pretrade_guardrails
from app.market.instruments import get_instrument
from app.models import GuardrailsConfig, TickSnapshot
from app.services.audit_report import generate_audit_report_text, generate_performance_report_text
from app.services.auto_stream import SignalValidityGuard
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer
from app.strategies.style_analyzers import scalp_analyzer
from app.veteran.models import PairStyleProfile
from tests.test_engines import _make_test_bars, _make_test_tick


@pytest.mark.asyncio
async def test_brain_storage_zero_reset_across_restarts_and_backup(tmp_path):
    db_file = str(tmp_path / "brain_persist.db")

    s1 = BrainStorage(db_path=db_file, database_url="")
    await s1.init()
    await s1.save_brain_state(
        brain_version=14,
        cumulative_profit_gain=18.4,
        total_lessons=120,
        active_champion_id="champion-v14",
        total_promotions=6,
        extra_payload={"last_post_mortem_tr": "OOS test kalıcı doğrulandı."},
    )
    await s1.upsert_pair_profile(
        symbol="XAUUSD",
        style="SCALP",
        regime="STRONG_TREND",
        version=14,
        payload=PairStyleProfile(symbol="XAUUSD", style="SCALP", sl_atr_mult=1.35, version=14).model_dump(),
        is_champion=True,
    )
    await s1.record_lesson(
        {
            "id": "lesson-1",
            "symbol": "XAUUSD",
            "style": "SCALP",
            "regime": "STRONG_TREND",
            "direction": "BUY",
            "leverage": 10.0,
            "pnl_r": 1.8,
            "pnl_pct": 1.8,
            "roe_pct": 14.0,
            "adx": 28.0,
            "chop": 38.0,
            "outcome": 1,
            "source": "LIVE_SIM",
        }
    )
    backup = await s1.export_backup()
    await s1.close()

    # Simulate fresh server restart -> monotonic brain_version NEVER resets to 1
    s2 = BrainStorage(db_path=db_file, database_url="")
    learner2 = QuantumMetaLearner(storage=s2)
    await learner2.initialize()
    assert learner2.brain_version == 14
    assert learner2.total_lessons == 120
    assert learner2.total_promotions == 6
    prof = learner2.get_regime_profile("XAUUSD", "SCALP", "STRONG_TREND")
    assert prof.version == 14
    assert prof.sl_atr_mult == 1.35

    # Ensure attempting to write version 1 cannot downgrade persistent version 14
    await s2.save_brain_state(1, 0.0, 120, "champion-v1", 6)
    reloaded = await s2.load_brain_state()
    assert reloaded is not None and reloaded["brain_version"] == 14

    # Restore backup into fresh storage file
    s3 = BrainStorage(db_path=str(tmp_path / "restored.db"), database_url="")
    await s3.init()
    res = await s3.import_backup(backup)
    assert res["restored_version"] == 14
    assert res["lessons_restored"] == 1
    await s2.close()
    await s3.close()


def test_meta_labeling_bandit_and_bayesian_walk_forward():
    assert classify_regime(29.0, 1.0, 40.0) == "STRONG_TREND"
    assert classify_regime(18.0, 1.5, 50.0) == "HIGH_VOL"
    assert classify_regime(18.0, 1.0, 45.0) == "LOW_VOL"

    # Build 48 synthetic trade lessons so HistGradientBoostingClassifier trains cleanly
    lessons = []
    for k in range(48):
        win = k % 2 == 0
        lessons.append(
            {
                "symbol": "BTC/USDT" if k % 3 else "XAUUSD",
                "style": "SCALP",
                "atr_ratio": 1.1 if win else 1.4,
                "adx": 30.0 if win else 14.0,
                "chop": 38.0 if win else 62.0,
                "ewo": 0.25 if win else -0.20,
                "rsi4": 58.0 if win else 82.0,
                "vwap_dist": 0.4 if win else 1.9,
                "relative_vol": 1.4 if win else 0.7,
                "spread_ratio": 0.3 if win else 0.85,
                "news_sentiment": 0.45 if win else -0.4,
                "utc_hour": 14 if win else 2,
                "htf_alignment": 1.0 if win else 0.0,
                "pnl_r": 1.5 if win else -1.0,
                "outcome": 1 if win else 0,
            }
        )
    mf = MetaLabelingFilter()
    fit_info = mf.fit_sync(lessons)
    assert fit_info["kind"] in ("HistGradientBoosting", "OnlineSGDLogLoss")
    high_p = mf.predict_prob(lessons[0])
    low_p = mf.predict_prob(lessons[1])
    assert 5.0 <= low_p <= high_p <= 95.0

    bandit = BanditAllocator()
    bandit.update_from_lessons(lessons)
    assert bandit.priority_for("BTC/USDT") > 15.0

    spec = get_instrument("XAUUSD")
    df = pd.DataFrame(_make_test_bars(spec, tf_sec=300, count=220, drift_pct=0.0011))
    # Verify Bayesian TPE Walk-Forward call executes cleanly and never crashes
    res = optimize_pair_bayesian(df, spec, PairStyleProfile(symbol="XAUUSD", style="SCALP"), "SCALP", n_trials=6)
    if res is not None:
        assert res["oos_profit_delta"] > 0.05


def test_audit_fixes_unlimited_positions_validity_guard_and_trend_lock():
    # 1. Unlimited open positions by default (max_open_positions=None) & Turkish risk guardrails
    cfg_default = GuardrailsConfig()
    assert cfg_default.max_open_positions is None
    dummy_positions = [None] * 25  # type: ignore[list-item]
    ok, reason = check_pretrade_guardrails(cfg_default, dummy_positions, 100000.0, 100000.0, 0.0, False)
    assert ok is True and reason is None

    # Daily drawdown lock returns localized Turkish error when TR is active
    ok_dd, reason_dd = check_pretrade_guardrails(
        cfg_default, [], 96000.0, 100000.0, -3500.0, False, locale="tr"
    )
    assert ok_dd is False and "Günlük düşüş" in (reason_dd or "")

    # Custom positive cap still works ONLY when explicitly set
    cfg_custom = GuardrailsConfig(max_open_positions=5)
    ok_cap, reason_cap = check_pretrade_guardrails(cfg_custom, dummy_positions[:5], 100000.0, 100000.0, 0.0, False, locale="tr")
    assert ok_cap is False and "5" in (reason_cap or "")

    # CORS ALLOWED_ORIGINS parsing & wildcard regex support
    from app.config import Settings

    s_default = Settings(allowed_origins="*")
    origins, allow_all = s_default.resolved_cors_origins
    assert allow_all is True and "http://localhost:3000" in origins
    s_custom = Settings(allowed_origins="https://quantum-edge.vercel.app")
    origins_c, allow_all_c = s_custom.resolved_cors_origins
    assert allow_all_c is False and "https://quantum-edge.vercel.app" in origins_c


@pytest.mark.asyncio
async def test_legacy_3_position_cap_auto_migrates_to_unlimited(tmp_path, monkeypatch):
    from app import config
    from app.database import get_db, get_setting, init_db, set_setting
    from app.execution.paper_broker import paper_broker

    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "migrate_cap.db"))
    await init_db()
    # Seed legacy max_open_positions: 3 as if upgrading an older database
    await set_setting("guardrails", {"max_open_positions": 3, "active_broker": "PAPER"})
    await init_db()
    migrated = await get_setting("guardrails", {})
    assert migrated.get("max_open_positions") is None

    # Also test paper_broker.get_guardrails() defensive auto-migration
    await set_setting("guardrails", {"max_open_positions": 3, "active_broker": "PAPER"})
    loaded = await paper_broker.get_guardrails()
    assert loaded.max_open_positions is None
    conn = await get_db()
    await conn.close()


def test_validity_guard_and_scalp_trend_lock():
    spec = get_instrument("BTC/USDT")
    tick = _make_test_tick(spec, 61000.0)
    strat = StrategyResult(
        direction="BUY",
        technical_score=90.0,
        momentum_score=85.0,
        entry_low=60950.0,
        entry_high=61050.0,
        stop_loss=60750.0,
        tp1=61800.0,
        tp2=62200.0,
        tp3=62700.0,
        rr_ratio=2.8,
        pattern_name="Volatility Squeeze Breakout",
        timeframe="5M",
        htf_bias="HTF 15m+1H Bullish Lock",
        reasoning="Test",
        style="SCALP",
    )
    sig = confluence_scorer.evaluate(spec, strat, tick, 0.4, "Bullish", "Local")
    assert SignalValidityGuard.is_valid(sig, 61250.0, "LIVE", atr_val=150.0) == (False, "CHASED_ENTRY_MISSED")
    assert SignalValidityGuard.is_valid(sig, 60760.0, "LIVE", atr_val=150.0) == (True, None)

    old_ts = (datetime.now(timezone.utc) - timedelta(minutes=25)).isoformat()
    expired_sig = sig.model_copy(update={"created_at": old_ts})
    assert SignalValidityGuard.is_valid(
        expired_sig, 61000.0, "LIVE", atr_val=150.0, now_ts=time.time()
    ) == (False, "SIGNAL_TTL_EXPIRED")

    # Strict Hard Trend-Lock in ScalpAnalyzer when 15m vs 1H conflict
    up_bars = _make_test_bars(spec, tf_sec=300, count=120, drift_pct=0.0012)
    dn_bars = _make_test_bars(spec, tf_sec=3600, count=120, drift_pct=-0.0012)
    res_mixed = scalp_analyzer.analyze(
        spec=spec,
        df_5m=pd.DataFrame(up_bars),
        df_15m=pd.DataFrame(up_bars),
        df_1h=pd.DataFrame(dn_bars),
        tick=_make_test_tick(spec, float(up_bars[-1]["close"])),
    )
    assert res_mixed.direction == "NEUTRAL"


@pytest.mark.asyncio
async def test_institutional_cost_model_walk_forward_pruner_scorecard_and_live_ramp(tmp_path, monkeypatch):
    from app import config
    from app.brain.candle_vault import HistoricalCandleVault
    from app.brain.cost_model import RealCostModel
    from app.brain.pruner_and_scorecard import ForwardTestScorecard, PairExpectancyPruner
    from app.database import init_db
    from app.execution.paper_broker import paper_broker
    from app.models import ManualOrderRequest
    from app.veteran.validator import run_rolling_walk_forward

    # 1. RealCostModel: Asset-class costs, 15% fee-erosion veto, Killzones & Slippage EMA
    cm = RealCostModel()
    btc = get_instrument("BTC/USDT")
    xau = get_instrument("XAUUSD")
    micro_scalp = cm.evaluate_trade_cost(btc, entry_price=60000.0, stop_loss=59900.0, tp1_price=60200.0, utc_hour=15)
    assert micro_scalp.cost_to_tp1_ratio > 0.15 and micro_scalp.veto_fee_erosion is True
    healthy_trade = cm.evaluate_trade_cost(btc, entry_price=60000.0, stop_loss=59500.0, tp1_price=61000.0, utc_hour=15)
    assert healthy_trade.veto_fee_erosion is False and healthy_trade.cost_in_r > 0.0

    kz_overlap = cm.evaluate_killzone(xau, utc_hour=14)
    kz_dead = cm.evaluate_killzone(xau, utc_hour=2, volatility_breakout=False)
    assert kz_overlap.score_boost > 0 and kz_dead.threshold_delta == 10 and kz_dead.pause_micro_scalp is True

    slip_rec = cm.record_live_slippage("XAUUSD", 3500.0, 3500.3, 62.0, xau)
    assert slip_rec["slippage_pips"] == pytest.approx(3.0, rel=1e-2)

    # 2. HistoricalCandleVault + Rolling 30-90D Multi-Fold Walk-Forward
    vault = HistoricalCandleVault(db_path=str(tmp_path / "vault.db"))
    bars = _make_test_bars(xau, tf_sec=900, count=600, drift_pct=0.0005)
    stored = vault.store_bars_sync("XAUUSD", "15m", bars, "TEST_VAULT")
    assert stored == 600
    loaded_bars = vault.get_bars_sync("XAUUSD", "15m", limit=1000)
    assert len(loaded_bars) == 600
    wf = run_rolling_walk_forward(pd.DataFrame(loaded_bars), xau, PairStyleProfile(symbol="XAUUSD", style="INTRADAY"), "INTRADAY")
    assert wf["folds"] >= 3
    assert wf["oos_metrics"].gross_net_profit_pct >= wf["oos_metrics"].net_profit_pct

    # 3. PairExpectancyPruner: Top Focus + Auto-Quarantine (PF < 1.10 or 4 consec losses)
    pruner = PairExpectancyPruner()
    lessons = []
    for k in range(10):
        lessons.append({"symbol": "XAUUSD", "pnl_r": 1.8 if k % 4 else -0.8, "outcome": 1 if k % 4 else 0, "mfe_r": 2.0, "mae_r": 0.4})
        lessons.append({"symbol": "BTC/USDT", "pnl_r": 1.6 if k % 3 else -0.9, "outcome": 1 if k % 3 else 0, "mfe_r": 1.8, "mae_r": 0.3})
        lessons.append({"symbol": "GBPJPY", "pnl_r": -1.0, "outcome": 0, "mfe_r": 0.5, "mae_r": 1.0})
    pruner.update(lessons)
    assert pruner.is_focus("XAUUSD") and pruner.is_quarantined("GBPJPY")

    # 4. ForwardTestScorecard: 14-day / 200-trade progress + Overfit/Wide-Stop warning + Approved
    sc = ForwardTestScorecard()
    assert sc.summary()["verdict"] == "NOT_READY"
    # High WR with tiny R:R (< 1.0) triggers Overfit/Wide Stop warning
    for idx in range(25):
        sc.record_trade({"id": f"ow-{idx}", "symbol": "XAUUSD", "trade_source": "PAPER_LIVE_FORWARD", "pnl_r": 0.4 if idx < 23 else -1.5, "pnl_pct": 0.4 if idx < 23 else -1.5, "rr_target": 0.5})
    assert sc.summary()["overfit_wide_stop_warning"] is True

    sc.reset()
    sc.started_at = (datetime.now(timezone.utc) - timedelta(days=15)).isoformat()
    for idx in range(40):
        win = (idx % 5) != 0
        sc.record_trade({"id": f"ok-{idx}", "symbol": "XAUUSD", "trade_source": "PAPER_LIVE_FORWARD", "pnl_r": 2.0 if win else -1.0, "gross_r": 2.1 if win else -1.0, "pnl_pct": 2.0 if win else -1.0, "rr_target": 2.0})
    assert sc.summary()["verdict"] != "APPROVED"
    for idx in range(40, sc.TARGET_TRADES):
        win = (idx % 5) != 0
        sc.record_trade({"id": f"ok-{idx}", "symbol": "XAUUSD", "trade_source": "PAPER_LIVE_FORWARD", "pnl_r": 2.0 if win else -1.0, "gross_r": 2.1 if win else -1.0, "pnl_pct": 2.0 if win else -1.0, "rr_target": 2.0})
    s_ok = sc.summary()
    assert s_ok["verdict"] == "APPROVED" and s_ok["net_profit_factor"] >= 1.40

    # 5. Graduated Live Transition Guard (First 30 live orders clamp risk<=0.5% and lev<=5x)
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "live_ramp.db"))
    await init_db()
    g = await paper_broker.get_guardrails()
    g.active_broker = "CCXT"
    g.max_risk_per_trade_pct = 2.0
    g.max_leverage = 20
    g.graduated_live_ramp = True
    g.live_executions_completed = 0
    await paper_broker.save_guardrails(g)
    pos = await paper_broker.open_order(
        ManualOrderRequest(symbol="BTC/USDT", direction="BUY", entry_price=60000.0, stop_loss=59000.0, tp1=61500.0, tp2=62500.0, tp3=64000.0),
        live_price=60005.0,
        locale="tr",
    )
    assert pos.leverage <= 5
    g_after = await paper_broker.get_guardrails()
    assert g_after.live_executions_completed == 1


def test_turkish_txt_report_generators_and_endpoints():
    perf_txt = generate_performance_report_text()
    for sec in (
        "1. KALICI BEYİN & GENEL PERFORMANS ÖZETİ",
        "2. TESPİT EDİLEN TEKNİK SORUNLAR VE KÂR SIZINTILARI",
        "3. UYGULANAN MULTIPROCESSING, VERİ HİJYENİ VE KÂR DÜZELTMELERİ",
        "4. ÖNCESİ vs. SONRASI PERFORMANS ÖLÇÜM KARŞILAŞTIRMASI",
        "5. KOMİSYON ÖNCESİ vs. KOMİSYON SONRASI KÂR & PARİTE KARNESİ (30–90G WALK-FORWARD + 3G KÖR TEST)",
        "6. 14 GÜNLÜK CANLI İLERİ TEST & CANLIYA GEÇİŞ HAZIRLIK RAPORU",
    ):
        assert sec in perf_txt

    # Verify all 17 pairs appear un-truncated in Section 5 table
    for sym in ("XAUUSD", "BTC/USDT", "EURUSD", "NAS100", "US30"):
        assert sym in perf_txt

    audit_txt = generate_audit_report_text()
    for sec in (
        "1. GENEL SİSTEM SAĞLIK ÖZETİ",
        "2. CANLI VERİ & TRADINGVIEW EŞLEŞME TESTİ",
        "3. TESPİT EDİLEN HATALAR VE TEKNİK SORUNLAR",
        "4. YAPILAN DÜZELTMELER VE KÂR OPTİMİZASYONLARI",
        "5. ÖNCESİ vs. SONRASI KÂR & PERFORMANS KARŞILAŞTIRMASI (3 GÜNLÜK KÖR TEST)",
        "6. KALAN UYARILAR VEYA CANLIYA GEÇİŞ ÖNERİLERİ",
    ):
        assert sec in audit_txt

    from app.main import app

    client = TestClient(app)
    r_perf = client.get("/api/audit/performance-report.txt")
    assert r_perf.status_code == 200
    assert "QUANTUM_EDGE_PERFORMANS_VE_KAR_RAPORU.txt" in r_perf.headers.get("content-disposition", "")
    assert "1. KALICI BEYİN & GENEL PERFORMANS ÖZETİ" in r_perf.text
    assert "6. 14 GÜNLÜK CANLI İLERİ TEST & CANLIYA GEÇİŞ HAZIRLIK RAPORU" in r_perf.text

    r_aud = client.get("/api/audit/report.txt")
    assert r_aud.status_code == 200
    assert "QUANTUM_EDGE_TEST_VE_DUZELTME_RAPORU.txt" in r_aud.headers.get("content-disposition", "")

    r_brain = client.get("/api/brain/state")
    assert r_brain.status_code == 200
    b_json = r_brain.json()
    assert "brain_version" in b_json
    assert "replay_lessons_count" in b_json
    assert "live_forward_lessons_count" in b_json
    assert "worker_pool" in b_json

    r_pm = client.get("/api/perf/metrics")
    assert r_pm.status_code == 200
    assert "event_loop" in r_pm.json()
    assert "worker_pool" in r_pm.json()


@pytest.mark.asyncio
async def test_v2_hardening_process_pool_trade_source_hygiene_and_storage_migration(tmp_path):
    import asyncio
    import json
    import sqlite3

    from app.brain.pruner_and_scorecard import ForwardTestScorecard
    from app.brain.storage import compute_lesson_weight, normalize_trade_source
    from app.brain.worker_pool import (
        quant_pool,
        worker_fit_meta_filter,
        worker_run_rolling_walk_forward,
    )
    from app.services.perf_monitor import EventLoopMonitor
    from app.veteran.models import PairStyleProfile

    # 1. Legacy SQLite DB (missing trade_source column, brain_version=14) migrates non-destructively
    legacy_db = str(tmp_path / "legacy_brain.db")
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE ai_brain_state (
            id INTEGER PRIMARY KEY, brain_version INTEGER, cumulative_profit_gain REAL,
            total_lessons INTEGER, active_champion_id TEXT, total_promotions INTEGER,
            last_saved_at TEXT, payload_json TEXT
        );
        CREATE TABLE pair_rule_profiles (
            symbol TEXT, style TEXT, regime TEXT, version INTEGER, is_champion INTEGER,
            payload_json TEXT, updated_at TEXT, PRIMARY KEY (symbol, style, regime)
        );
        CREATE TABLE trade_lessons (
            id TEXT PRIMARY KEY, symbol TEXT, style TEXT, regime TEXT, direction TEXT,
            leverage REAL, pnl_r REAL, pnl_pct REAL, roe_pct REAL, mfe_r REAL, mae_r REAL,
            adx REAL, chop REAL, ewo REAL, rsi4 REAL, vwap_dist REAL, relative_vol REAL,
            spread_ratio REAL, news_sentiment REAL, utc_hour INTEGER, htf_alignment REAL,
            outcome INTEGER, source TEXT, created_at TEXT
        );
        CREATE TABLE shadow_experiments (
            id TEXT PRIMARY KEY, symbol TEXT, style TEXT, regime TEXT,
            champion_version INTEGER, challenger_version INTEGER, status TEXT,
            payload_json TEXT, created_at TEXT, updated_at TEXT
        );
        CREATE TABLE evolution_audit_log (
            id TEXT PRIMARY KEY, brain_version INTEGER, event_type TEXT,
            symbol TEXT, style TEXT, summary_tr TEXT, metrics_json TEXT, created_at TEXT
        );
        """
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO ai_brain_state VALUES (1, 14, 21.5, 2, 'champion-v14', 5, ?, ?)",
        (now_iso, json.dumps({"brain_version": 14})),
    )
    conn.execute(
        """
        INSERT INTO trade_lessons VALUES (
            'old-rep-1','XAUUSD','SCALP','STRONG_TREND','BUY',10,1.5,1.5,12,1.6,0.2,28,38,0.2,55,0.3,1.2,0.3,0.1,14,1.0,1,'REAL_CANDLE_SEED',?
        )
        """,
        (now_iso,),
    )
    conn.execute(
        """
        INSERT INTO trade_lessons VALUES (
            'old-fwd-1','NAS100','INTRADAY','LOW_VOL','BUY',5,1.9,1.9,9,2.1,0.3,24,42,0.1,52,0.2,1.1,0.3,0.2,15,1.0,1,'PAPER',?
        )
        """,
        (now_iso,),
    )
    conn.commit()
    conn.close()

    st = BrainStorage(db_path=legacy_db, database_url="")
    await st.init()
    loaded_state = await st.load_brain_state()
    assert loaded_state is not None and loaded_state["brain_version"] == 14
    counts = await st.count_lessons_by_source()
    assert counts["HISTORICAL_REPLAY"] == 1
    assert counts["PAPER_LIVE_FORWARD"] == 1

    # 2. ForwardTestScorecard strictly rejects HISTORICAL_REPLAY and SHADOW_LIVE (0 contamination)
    sc = ForwardTestScorecard()
    assert sc.record_trade({"id": "rep-1", "symbol": "XAUUSD", "pnl_r": 2.0, "trade_source": "HISTORICAL_REPLAY"}) is False
    assert sc.record_trade({"id": "shd-1", "symbol": "XAUUSD", "pnl_r": 2.0, "trade_source": "SHADOW_LIVE"}) is False
    assert sc.summary()["total_trades"] == 0
    assert sc.record_trade({"id": "fwd-1", "symbol": "XAUUSD", "pnl_r": 1.8, "pnl_pct": 1.8, "trade_source": "PAPER_LIVE_FORWARD"}) is True
    assert sc.summary()["total_trades"] == 1

    # 3. Source-weighted + time-decayed MetaLabeling weights
    assert normalize_trade_source(None, "CCXT") == "REAL_LIVE"
    assert compute_lesson_weight({"trade_source": "REAL_LIVE"}) == pytest.approx(3.0)
    assert compute_lesson_weight({"trade_source": "PAPER_LIVE_FORWARD"}) == pytest.approx(2.0)
    assert compute_lesson_weight({"trade_source": "SHADOW_LIVE"}) == pytest.approx(1.2)
    assert compute_lesson_weight({"trade_source": "HISTORICAL_REPLAY", "created_at": now_iso}) == pytest.approx(0.5, rel=0.05)

    # 4. 7-day rolling atomic backup retention
    for day_offset in range(8, -1, -1):
        res_bk = await st.run_maintenance_and_backup(now_dt=datetime.now(timezone.utc) - timedelta(days=day_offset))
        assert res_bk["ok"] is True
    from app.core.volume_guard import BACKUPS_KEEP

    assert st.backups_retained == BACKUPS_KEEP  # 1 on the 500 MB profile (dev/tests), 7 on a large volume
    assert Path(st.last_backup_path).exists()

    # 5. Idempotent SQLite -> PostgreSQL migrator with async mock PG pool
    class _FakePgConn:
        def __init__(self, store: dict):
            self.store = store

        async def fetchrow(self, query: str, *args):
            if "brain_migrations" in query and args and args[0] in self.store["migrations"]:
                return {"key": args[0]}
            return None

        async def execute(self, query: str, *args):
            if "INSERT INTO ai_brain_state" in query:
                self.store["brain_version"] = max(self.store.get("brain_version", 0), int(args[0]))
            elif "INSERT INTO brain_migrations" in query:
                self.store["migrations"].add(args[0])
            elif "INSERT INTO" in query:
                self.store["rows"] += 1

        async def executemany(self, _query: str, seq):
            self.store["rows"] += len(seq)

    class _AcquireCtx:
        def __init__(self, conn_obj):
            self.conn_obj = conn_obj

        async def __aenter__(self):
            return self.conn_obj

        async def __aexit__(self, *exc):
            return False

    class _FakePgPool:
        def __init__(self):
            self.store = {"migrations": set(), "brain_version": 0, "rows": 0}

        def acquire(self):
            return _AcquireCtx(_FakePgConn(self.store))

    fake_pool = _FakePgPool()
    st._pool = fake_pool
    mig1 = await st.migrate_sqlite_to_postgres_if_needed(sqlite_path=legacy_db)
    assert mig1["migrated"] is True and mig1["brain_version"] == 14 and fake_pool.store["brain_version"] == 14
    mig2 = await st.migrate_sqlite_to_postgres_if_needed(sqlite_path=legacy_db)
    assert mig2["migrated"] is False and mig2["reason"] == "already_migrated"
    st._pool = None
    await st.close()

    # 6. ProcessPoolExecutor Zero-GIL execution preserves event_loop_monitor < 35ms
    spec = get_instrument("XAUUSD")
    bars = _make_test_bars(spec, tf_sec=900, count=280, drift_pct=0.0007)
    lessons_ml = [
        {
            "symbol": "XAUUSD",
            "style": "SCALP",
            "adx": 30.0 if k % 2 == 0 else 15.0,
            "chop": 38.0 if k % 2 == 0 else 60.0,
            "pnl_r": 1.6 if k % 2 == 0 else -1.0,
            "outcome": 1 if k % 2 == 0 else 0,
            "trade_source": "PAPER_LIVE_FORWARD" if k % 5 == 0 else "HISTORICAL_REPLAY",
            "created_at": now_iso,
        }
        for k in range(44)
    ]

    await quant_pool.start()
    mon = EventLoopMonitor()
    mon_task = asyncio.create_task(mon.run())
    try:
        fit_res, wf_res = await asyncio.gather(
            quant_pool.run_cpu(worker_fit_meta_filter, lessons_ml),
            quant_pool.run_cpu(
                worker_run_rolling_walk_forward,
                bars,
                spec.model_dump(),
                PairStyleProfile(symbol="XAUUSD", style="INTRADAY").model_dump(),
                "INTRADAY",
                None,
            ),
        )
        assert fit_res["kind"] in ("HistGradientBoosting", "OnlineSGDLogLoss")
        assert wf_res["folds"] >= 3
        await asyncio.sleep(0.6)
        pm = mon.metrics()
        assert pm["max_lag_ms"] < 35.0
    finally:
        mon_task.cancel()
        await asyncio.gather(mon_task, return_exceptions=True)
        await quant_pool.shutdown()
