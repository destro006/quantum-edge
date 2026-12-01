"""Dual-Backend Persistent Storage for 24/7 AI Brain (PostgreSQL Priority 1 + WAL SQLite Fallback)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sqlite3
import time
from typing import Any
import uuid

import aiosqlite

from app.config import settings
from app.core.volume_guard import (
    MAX_ML_TRAINING_SAMPLES,
    MAX_TRADE_LESSONS,
    WAL_JOURNAL_SIZE_LIMIT_BYTES,
    clone_essential_brain_to_tmp_fallback_sync,
    enforce_data_volume_cap_sync,
    is_sqlite_disk_full_error,
)
from app.utils.fast_json import dumps_str as fast_dumps_str

try:
    import asyncpg  # type: ignore
except ImportError:
    asyncpg = None

logger = logging.getLogger("quantum_edge.brain.storage")

# DB paths whose boot-time `rescue_data_volume_via_tmp` already ran in this process
_BOOT_RESCUED_DB_PATHS: set[str] = set()

TRADE_SOURCES = ("HISTORICAL_REPLAY", "SHADOW_LIVE", "PAPER_LIVE_FORWARD", "REAL_LIVE")
LIVE_FORWARD_SOURCES = ("PAPER_LIVE_FORWARD", "REAL_LIVE")
TRADE_SOURCE_WEIGHTS: dict[str, float] = {
    "REAL_LIVE": 3.0,
    "PAPER_LIVE_FORWARD": 2.0,
    "SHADOW_LIVE": 1.2,
    "HISTORICAL_REPLAY": 0.5,
}


def normalize_trade_source(raw_trade_source: str | None = None, raw_source: str | None = None) -> str:
    """Map legacy or broker-specific source strings into strict 4-way TradeSource enum."""
    src = (raw_source or "").strip().upper()
    if src in ("SHADOW", "SHADOW_LIVE", "SHADOW_AB", "SIM_MANUAL", "SIM_TRIAL", "TRIAL"):
        return "SHADOW_LIVE"
    if src in (
        "SIGNAL_SIM",
        "AI_TRADER",
        "TEST_AI_TRADER",
        "TEST_MANUAL",
        "TEST_AUTO_PRO",
        "TEST_AUTO_PERSONAL",
        "AUTO_PRO",
        "AUTO_PERSONAL",
        "TEST_WORKSPACE",
        "TEST_SIM",
    ) or src.startswith("TEST_"):
        return "PAPER_LIVE_FORWARD"
    ts = (raw_trade_source or "").strip().upper()
    if ts in TRADE_SOURCES:
        return ts
    if src in TRADE_SOURCES:
        return src
    if src in ("CCXT", "XM_MT5", "MT5", "LIVE", "BINANCE", "REAL", "REAL_LIVE"):
        return "REAL_LIVE"
    if src in ("PAPER", "LIVE_SIM", "MANUAL", "SIGNAL_SIM", "PAPER_LIVE_FORWARD"):
        return "PAPER_LIVE_FORWARD"
    return "HISTORICAL_REPLAY"


def compute_lesson_weight(lesson: dict[str, Any], now_ts: float | None = None) -> float:
    """Compute ML sample weight by source priority + anti-noise sample_weight + exponential decay on replay."""
    ts = normalize_trade_source(lesson.get("trade_source"), lesson.get("source"))
    base_w = TRADE_SOURCE_WEIGHTS.get(ts, 0.5)
    raw_sw = lesson.get("sample_weight")
    if raw_sw is not None:
        try:
            sw = max(0.1, min(2.0, float(raw_sw)))
            base_w = round(base_w * sw, 4)
        except (TypeError, ValueError):
            pass
    if ts != "HISTORICAL_REPLAY":
        return base_w
    now = now_ts if now_ts is not None else time.time()
    created_raw = lesson.get("created_at")
    if isinstance(created_raw, str) and created_raw:
        try:
            dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
            age_days = max(0.0, (now - dt.timestamp()) / 86400.0)
            return max(0.15, round(base_w * math.exp(-age_days / 30.0), 4))
        except Exception:
            pass
    return base_w


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


PG_DDL = """
CREATE TABLE IF NOT EXISTS ai_brain_state (
    id INTEGER PRIMARY KEY,
    brain_version INTEGER NOT NULL DEFAULT 1,
    cumulative_profit_gain DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    total_lessons INTEGER NOT NULL DEFAULT 0,
    active_champion_id TEXT NOT NULL DEFAULT 'champion-v1',
    total_promotions INTEGER NOT NULL DEFAULT 0,
    last_saved_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pair_rule_profiles (
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    is_champion INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, style, regime)
);

CREATE TABLE IF NOT EXISTS trade_lessons (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    direction TEXT NOT NULL,
    leverage DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    pnl_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pnl_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    roe_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mfe_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mae_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    atr_ratio DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    adx DOUBLE PRECISION NOT NULL DEFAULT 20.0,
    chop DOUBLE PRECISION NOT NULL DEFAULT 50.0,
    ewo DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rsi4 DOUBLE PRECISION NOT NULL DEFAULT 50.0,
    vwap_dist DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    relative_vol DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    spread_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.4,
    news_sentiment DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    utc_hour INTEGER NOT NULL DEFAULT 12,
    htf_alignment DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    outcome INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'REPLAY',
    trade_source TEXT NOT NULL DEFAULT 'HISTORICAL_REPLAY',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_experiments (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    champion_version INTEGER NOT NULL DEFAULT 1,
    challenger_version INTEGER NOT NULL DEFAULT 2,
    status TEXT NOT NULL DEFAULT 'RUNNING',
    trade_source TEXT NOT NULL DEFAULT 'SHADOW_LIVE',
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evolution_audit_log (
    id TEXT PRIMARY KEY,
    brain_version INTEGER NOT NULL DEFAULT 1,
    event_type TEXT NOT NULL,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    summary_tr TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS brain_migrations (
    key TEXT PRIMARY KEY,
    completed_at TEXT NOT NULL,
    details_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_workspace_config (
    id INTEGER PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_chart_signals (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    direction TEXT NOT NULL,
    trigger_time BIGINT NOT NULL,
    entry_price DOUBLE PRECISION NOT NULL,
    sl_price DOUBLE PRECISION NOT NULL,
    tp1_price DOUBLE PRECISION NOT NULL,
    tp2_price DOUBLE PRECISION NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    outcome_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    source TEXT NOT NULL DEFAULT 'LIVE',
    confidence_pct INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(symbol, timeframe, trigger_time, direction)
);

CREATE TABLE IF NOT EXISTS personal_test_runs (
    id TEXT PRIMARY KEY,
    symbols_json TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_trades (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    broker TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    quantity DOUBLE PRECISION NOT NULL,
    entry_price DOUBLE PRECISION NOT NULL,
    current_price DOUBLE PRECISION NOT NULL,
    stop_loss DOUBLE PRECISION NOT NULL,
    tp1 DOUBLE PRECISION NOT NULL,
    tp2 DOUBLE PRECISION NOT NULL,
    leverage DOUBLE PRECISION NOT NULL DEFAULT 3.0,
    margin_used DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    unrealized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    realized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    roe_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'OPEN',
    close_reason TEXT,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    initial_quantity DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    initial_stop_loss DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    breakeven_armed INTEGER NOT NULL DEFAULT 0,
    best_price DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    notional_size DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    fee_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    lot_size DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    contract_size DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    liquidation_price DOUBLE PRECISION NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS account_autonomy_profiles (
    account_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL DEFAULT 'PRO',
    label TEXT NOT NULL,
    exchange TEXT NOT NULL,
    encrypted_credentials TEXT NOT NULL DEFAULT '',
    is_autonomous_enabled INTEGER NOT NULL DEFAULT 0,
    intensity_preset TEXT NOT NULL DEFAULT 'BALANCED',
    allowed_styles_json TEXT NOT NULL DEFAULT '["SCALP","INTRADAY"]',
    market_scope TEXT NOT NULL DEFAULT 'ALL',
    custom_symbols_json TEXT NOT NULL DEFAULT '[]',
    focus_pairs_only INTEGER NOT NULL DEFAULT 1,
    budget_mode TEXT NOT NULL DEFAULT 'FIXED_USD',
    budget_value DOUBLE PRECISION NOT NULL DEFAULT 100.0,
    risk_mode TEXT NOT NULL DEFAULT 'RISK_PCT',
    risk_value DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    max_leverage DOUBLE PRECISION,
    position_limit_mode TEXT NOT NULL DEFAULT 'GLOBAL',
    position_limit_count INTEGER,
    global_safety_cap INTEGER,
    daily_loss_limit_pct DOUBLE PRECISION DEFAULT 5.0,
    block_same_direction_duplicate INTEGER NOT NULL DEFAULT 1,
    block_quarantined_pairs INTEGER NOT NULL DEFAULT 1,
    news_shield_enabled INTEGER NOT NULL DEFAULT 1,
    wallet_balance_usd DOUBLE PRECISION NOT NULL DEFAULT 100.0,
    connection_status TEXT NOT NULL DEFAULT 'UNVERIFIED',
    connection_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS simulated_signal_trades (
    id TEXT PRIMARY KEY,
    signal_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    display_name TEXT NOT NULL,
    asset_class TEXT NOT NULL,
    style TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    engine_key TEXT NOT NULL,
    pattern_name TEXT NOT NULL,
    regime TEXT NOT NULL,
    direction TEXT NOT NULL,
    confidence INTEGER NOT NULL DEFAULT 75,
    entry_price DOUBLE PRECISION NOT NULL,
    current_price DOUBLE PRECISION NOT NULL,
    initial_stop_loss DOUBLE PRECISION NOT NULL,
    stop_loss DOUBLE PRECISION NOT NULL,
    tp1 DOUBLE PRECISION NOT NULL,
    tp2 DOUBLE PRECISION NOT NULL,
    tp3 DOUBLE PRECISION NOT NULL,
    initial_quantity DOUBLE PRECISION NOT NULL,
    quantity DOUBLE PRECISION NOT NULL,
    leverage DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    margin_used DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    risk_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    risk_px DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    atr_val DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    tp2_hit INTEGER NOT NULL DEFAULT 0,
    breakeven_armed INTEGER NOT NULL DEFAULT 0,
    trailing_active INTEGER NOT NULL DEFAULT 0,
    best_price DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mfe_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mae_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    realized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    unrealized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    total_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pnl_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pnl_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    roe_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'OPEN',
    exit_reason TEXT,
    pathology TEXT,
    entry_snapshot_json TEXT NOT NULL DEFAULT '{}',
    opened_at TEXT NOT NULL,
    opened_ts DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    closed_at TEXT,
    closed_ts DOUBLE PRECISION,
    mode TEXT NOT NULL DEFAULT 'LIVE_FORWARD'
);

CREATE TABLE IF NOT EXISTS calibration_rules (
    rule_id TEXT PRIMARY KEY,
    rule_type TEXT NOT NULL,
    symbol TEXT NOT NULL DEFAULT '',
    asset_class TEXT NOT NULL DEFAULT '',
    style TEXT NOT NULL DEFAULT 'ALL',
    regime TEXT NOT NULL DEFAULT 'ALL',
    utc_hour INTEGER NOT NULL DEFAULT -1,
    sample_size INTEGER NOT NULL DEFAULT 0,
    win_rate_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    profit_factor DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    expectancy_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    delta_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mfe_be_r DOUBLE PRECISION NOT NULL DEFAULT 0.55,
    mfe_lock_r DOUBLE PRECISION NOT NULL DEFAULT 0.85,
    active INTEGER NOT NULL DEFAULT 1,
    source_kind TEXT NOT NULL DEFAULT 'HYBRID_LESSONS',
    reason_tr TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signal_calibration_memory (
    calib_key TEXT PRIMARY KEY,
    scope_type TEXT NOT NULL,
    engine_key TEXT NOT NULL DEFAULT '',
    symbol TEXT NOT NULL DEFAULT '',
    style TEXT NOT NULL,
    regime TEXT NOT NULL DEFAULT '',
    closed_trades INTEGER NOT NULL DEFAULT 0,
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    win_rate_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    profit_factor DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    net_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    expectancy_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    delta_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    reason_tr TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signal_ai_reviews (
    id TEXT PRIMARY KEY,
    closed_milestone INTEGER NOT NULL DEFAULT 0,
    trades_analyzed INTEGER NOT NULL DEFAULT 0,
    win_rate_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    profit_factor DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    net_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    dominant_pathology TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT '',
    review_tr TEXT NOT NULL,
    adjustments_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assistant_learned_rules (
    id TEXT PRIMARY KEY,
    rule_type TEXT NOT NULL,
    trigger_phrase TEXT NOT NULL,
    action_payload_json TEXT NOT NULL DEFAULT '{}',
    scope TEXT NOT NULL DEFAULT 'GLOBAL',
    hit_count INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assistant_undo_snapshots (
    id TEXT PRIMARY KEY,
    summary_tr TEXT NOT NULL,
    restore_type TEXT NOT NULL,
    prior_state_json TEXT NOT NULL DEFAULT '{}',
    post_state_json TEXT NOT NULL DEFAULT '{}',
    undone INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assistant_history (
    id TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    actions_json TEXT NOT NULL DEFAULT '[]',
    spotlight_json TEXT NOT NULL DEFAULT 'null',
    diagnosis_json TEXT NOT NULL DEFAULT 'null',
    undo_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS test_workspace_config (
    id INTEGER PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS test_workspace_trades (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    broker TEXT NOT NULL DEFAULT 'TEST_SIM',
    execution_mode TEXT NOT NULL DEFAULT 'TEST',
    strategy_source TEXT NOT NULL DEFAULT 'MANUAL',
    quantity DOUBLE PRECISION NOT NULL,
    entry_price DOUBLE PRECISION NOT NULL,
    current_price DOUBLE PRECISION NOT NULL,
    stop_loss DOUBLE PRECISION NOT NULL,
    tp1 DOUBLE PRECISION NOT NULL,
    tp2 DOUBLE PRECISION NOT NULL,
    leverage DOUBLE PRECISION NOT NULL DEFAULT 3.0,
    broker_leverage_ratio TEXT NOT NULL DEFAULT '',
    margin_used DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    unrealized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    realized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    roe_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'OPEN',
    close_reason TEXT,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    initial_quantity DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    initial_stop_loss DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    breakeven_armed INTEGER NOT NULL DEFAULT 0,
    best_price DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    notional_size DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    fee_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    lot_size DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    contract_size DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    liquidation_price DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    entry_context_json TEXT NOT NULL DEFAULT '{}',
    initial_risk_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mfe_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mae_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    giveback_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    hold_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    brain_trained INTEGER NOT NULL DEFAULT 0,
    ai_lesson_tr TEXT NOT NULL DEFAULT '',
    pathology TEXT NOT NULL DEFAULT '',
    lesson_id TEXT NOT NULL DEFAULT '',
    sl_tightened_half INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ml_training_samples (
    id TEXT PRIMARY KEY,
    trade_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    strategy_source TEXT NOT NULL DEFAULT 'MANUAL',
    features_json TEXT NOT NULL DEFAULT '{}',
    win_target INTEGER NOT NULL DEFAULT 0,
    realized_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    sample_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    created_at TEXT NOT NULL
);
"""


SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS ai_brain_state (
    id INTEGER PRIMARY KEY,
    brain_version INTEGER NOT NULL DEFAULT 1,
    cumulative_profit_gain REAL NOT NULL DEFAULT 0.0,
    total_lessons INTEGER NOT NULL DEFAULT 0,
    active_champion_id TEXT NOT NULL DEFAULT 'champion-v1',
    total_promotions INTEGER NOT NULL DEFAULT 0,
    last_saved_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pair_rule_profiles (
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    is_champion INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, style, regime)
);

CREATE TABLE IF NOT EXISTS trade_lessons (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    direction TEXT NOT NULL,
    leverage REAL NOT NULL DEFAULT 1.0,
    pnl_r REAL NOT NULL DEFAULT 0.0,
    pnl_pct REAL NOT NULL DEFAULT 0.0,
    roe_pct REAL NOT NULL DEFAULT 0.0,
    mfe_r REAL NOT NULL DEFAULT 0.0,
    mae_r REAL NOT NULL DEFAULT 0.0,
    atr_ratio REAL NOT NULL DEFAULT 1.0,
    adx REAL NOT NULL DEFAULT 20.0,
    chop REAL NOT NULL DEFAULT 50.0,
    ewo REAL NOT NULL DEFAULT 0.0,
    rsi4 REAL NOT NULL DEFAULT 50.0,
    vwap_dist REAL NOT NULL DEFAULT 0.0,
    relative_vol REAL NOT NULL DEFAULT 1.0,
    spread_ratio REAL NOT NULL DEFAULT 0.4,
    news_sentiment REAL NOT NULL DEFAULT 0.0,
    utc_hour INTEGER NOT NULL DEFAULT 12,
    htf_alignment REAL NOT NULL DEFAULT 1.0,
    outcome INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'REPLAY',
    trade_source TEXT NOT NULL DEFAULT 'HISTORICAL_REPLAY',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_experiments (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    champion_version INTEGER NOT NULL DEFAULT 1,
    challenger_version INTEGER NOT NULL DEFAULT 2,
    status TEXT NOT NULL DEFAULT 'RUNNING',
    trade_source TEXT NOT NULL DEFAULT 'SHADOW_LIVE',
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evolution_audit_log (
    id TEXT PRIMARY KEY,
    brain_version INTEGER NOT NULL DEFAULT 1,
    event_type TEXT NOT NULL,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    summary_tr TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS brain_migrations (
    key TEXT PRIMARY KEY,
    completed_at TEXT NOT NULL,
    details_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_workspace_config (
    id INTEGER PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_chart_signals (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    direction TEXT NOT NULL,
    trigger_time INTEGER NOT NULL,
    entry_price REAL NOT NULL,
    sl_price REAL NOT NULL,
    tp1_price REAL NOT NULL,
    tp2_price REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    outcome_r REAL NOT NULL DEFAULT 0.0,
    source TEXT NOT NULL DEFAULT 'LIVE',
    confidence_pct INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(symbol, timeframe, trigger_time, direction)
);

CREATE TABLE IF NOT EXISTS personal_test_runs (
    id TEXT PRIMARY KEY,
    symbols_json TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_trades (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    broker TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    quantity REAL NOT NULL,
    entry_price REAL NOT NULL,
    current_price REAL NOT NULL,
    stop_loss REAL NOT NULL,
    tp1 REAL NOT NULL,
    tp2 REAL NOT NULL,
    leverage REAL NOT NULL DEFAULT 3.0,
    margin_used REAL NOT NULL DEFAULT 0.0,
    unrealized_pnl REAL NOT NULL DEFAULT 0.0,
    realized_pnl REAL NOT NULL DEFAULT 0.0,
    roe_pct REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'OPEN',
    close_reason TEXT,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    initial_quantity REAL NOT NULL DEFAULT 0.0,
    initial_stop_loss REAL NOT NULL DEFAULT 0.0,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    breakeven_armed INTEGER NOT NULL DEFAULT 0,
    best_price REAL NOT NULL DEFAULT 0.0,
    notional_size REAL NOT NULL DEFAULT 0.0,
    fee_usd REAL NOT NULL DEFAULT 0.0,
    lot_size REAL NOT NULL DEFAULT 0.0,
    contract_size REAL NOT NULL DEFAULT 1.0,
    liquidation_price REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS account_autonomy_profiles (
    account_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL DEFAULT 'PRO',
    label TEXT NOT NULL,
    exchange TEXT NOT NULL,
    encrypted_credentials TEXT NOT NULL DEFAULT '',
    is_autonomous_enabled INTEGER NOT NULL DEFAULT 0,
    intensity_preset TEXT NOT NULL DEFAULT 'BALANCED',
    allowed_styles_json TEXT NOT NULL DEFAULT '["SCALP","INTRADAY"]',
    market_scope TEXT NOT NULL DEFAULT 'ALL',
    custom_symbols_json TEXT NOT NULL DEFAULT '[]',
    focus_pairs_only INTEGER NOT NULL DEFAULT 1,
    budget_mode TEXT NOT NULL DEFAULT 'FIXED_USD',
    budget_value DOUBLE PRECISION NOT NULL DEFAULT 100.0,
    risk_mode TEXT NOT NULL DEFAULT 'RISK_PCT',
    risk_value DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    max_leverage DOUBLE PRECISION,
    position_limit_mode TEXT NOT NULL DEFAULT 'GLOBAL',
    position_limit_count INTEGER,
    global_safety_cap INTEGER,
    daily_loss_limit_pct DOUBLE PRECISION DEFAULT 5.0,
    block_same_direction_duplicate INTEGER NOT NULL DEFAULT 1,
    block_quarantined_pairs INTEGER NOT NULL DEFAULT 1,
    news_shield_enabled INTEGER NOT NULL DEFAULT 1,
    wallet_balance_usd DOUBLE PRECISION NOT NULL DEFAULT 100.0,
    connection_status TEXT NOT NULL DEFAULT 'UNVERIFIED',
    connection_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS simulated_signal_trades (
    id TEXT PRIMARY KEY,
    signal_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    display_name TEXT NOT NULL,
    asset_class TEXT NOT NULL,
    style TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    engine_key TEXT NOT NULL,
    pattern_name TEXT NOT NULL,
    regime TEXT NOT NULL,
    direction TEXT NOT NULL,
    confidence INTEGER NOT NULL DEFAULT 75,
    entry_price DOUBLE PRECISION NOT NULL,
    current_price DOUBLE PRECISION NOT NULL,
    initial_stop_loss DOUBLE PRECISION NOT NULL,
    stop_loss DOUBLE PRECISION NOT NULL,
    tp1 DOUBLE PRECISION NOT NULL,
    tp2 DOUBLE PRECISION NOT NULL,
    tp3 DOUBLE PRECISION NOT NULL,
    initial_quantity DOUBLE PRECISION NOT NULL,
    quantity DOUBLE PRECISION NOT NULL,
    leverage DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    margin_used DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    risk_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    risk_px DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    atr_val DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    tp2_hit INTEGER NOT NULL DEFAULT 0,
    breakeven_armed INTEGER NOT NULL DEFAULT 0,
    trailing_active INTEGER NOT NULL DEFAULT 0,
    best_price DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mfe_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mae_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    realized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    unrealized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    total_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pnl_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pnl_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    roe_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'OPEN',
    exit_reason TEXT,
    pathology TEXT,
    entry_snapshot_json TEXT NOT NULL DEFAULT '{}',
    opened_at TEXT NOT NULL,
    opened_ts DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    closed_at TEXT,
    closed_ts DOUBLE PRECISION,
    mode TEXT NOT NULL DEFAULT 'LIVE_FORWARD'
);

CREATE TABLE IF NOT EXISTS calibration_rules (
    rule_id TEXT PRIMARY KEY,
    rule_type TEXT NOT NULL,
    symbol TEXT NOT NULL DEFAULT '',
    asset_class TEXT NOT NULL DEFAULT '',
    style TEXT NOT NULL DEFAULT 'ALL',
    regime TEXT NOT NULL DEFAULT 'ALL',
    utc_hour INTEGER NOT NULL DEFAULT -1,
    sample_size INTEGER NOT NULL DEFAULT 0,
    win_rate_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    profit_factor DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    expectancy_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    delta_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mfe_be_r DOUBLE PRECISION NOT NULL DEFAULT 0.55,
    mfe_lock_r DOUBLE PRECISION NOT NULL DEFAULT 0.85,
    active INTEGER NOT NULL DEFAULT 1,
    source_kind TEXT NOT NULL DEFAULT 'HYBRID_LESSONS',
    reason_tr TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signal_calibration_memory (
    calib_key TEXT PRIMARY KEY,
    scope_type TEXT NOT NULL,
    engine_key TEXT NOT NULL DEFAULT '',
    symbol TEXT NOT NULL DEFAULT '',
    style TEXT NOT NULL,
    regime TEXT NOT NULL DEFAULT '',
    closed_trades INTEGER NOT NULL DEFAULT 0,
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    win_rate_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    profit_factor DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    net_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    expectancy_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    delta_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    reason_tr TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signal_ai_reviews (
    id TEXT PRIMARY KEY,
    closed_milestone INTEGER NOT NULL DEFAULT 0,
    trades_analyzed INTEGER NOT NULL DEFAULT 0,
    win_rate_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    profit_factor DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    net_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    dominant_pathology TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT '',
    review_tr TEXT NOT NULL,
    adjustments_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assistant_learned_rules (
    id TEXT PRIMARY KEY,
    rule_type TEXT NOT NULL,
    trigger_phrase TEXT NOT NULL,
    action_payload_json TEXT NOT NULL DEFAULT '{}',
    scope TEXT NOT NULL DEFAULT 'GLOBAL',
    hit_count INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assistant_undo_snapshots (
    id TEXT PRIMARY KEY,
    summary_tr TEXT NOT NULL,
    restore_type TEXT NOT NULL,
    prior_state_json TEXT NOT NULL DEFAULT '{}',
    post_state_json TEXT NOT NULL DEFAULT '{}',
    undone INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assistant_history (
    id TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    actions_json TEXT NOT NULL DEFAULT '[]',
    spotlight_json TEXT NOT NULL DEFAULT 'null',
    diagnosis_json TEXT NOT NULL DEFAULT 'null',
    undo_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS test_workspace_config (
    id INTEGER PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS test_workspace_trades (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    broker TEXT NOT NULL DEFAULT 'TEST_SIM',
    execution_mode TEXT NOT NULL DEFAULT 'TEST',
    strategy_source TEXT NOT NULL DEFAULT 'MANUAL',
    quantity REAL NOT NULL,
    entry_price REAL NOT NULL,
    current_price REAL NOT NULL,
    stop_loss REAL NOT NULL,
    tp1 REAL NOT NULL,
    tp2 REAL NOT NULL,
    leverage REAL NOT NULL DEFAULT 3.0,
    broker_leverage_ratio TEXT NOT NULL DEFAULT '',
    margin_used REAL NOT NULL DEFAULT 0.0,
    unrealized_pnl REAL NOT NULL DEFAULT 0.0,
    realized_pnl REAL NOT NULL DEFAULT 0.0,
    roe_pct REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'OPEN',
    close_reason TEXT,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    initial_quantity REAL NOT NULL DEFAULT 0.0,
    initial_stop_loss REAL NOT NULL DEFAULT 0.0,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    breakeven_armed INTEGER NOT NULL DEFAULT 0,
    best_price REAL NOT NULL DEFAULT 0.0,
    notional_size REAL NOT NULL DEFAULT 0.0,
    fee_usd REAL NOT NULL DEFAULT 0.0,
    lot_size REAL NOT NULL DEFAULT 0.0,
    contract_size REAL NOT NULL DEFAULT 1.0,
    liquidation_price REAL NOT NULL DEFAULT 0.0,
    entry_context_json TEXT NOT NULL DEFAULT '{}',
    initial_risk_usd REAL NOT NULL DEFAULT 0.0,
    mfe_r REAL NOT NULL DEFAULT 0.0,
    mae_r REAL NOT NULL DEFAULT 0.0,
    giveback_r REAL NOT NULL DEFAULT 0.0,
    hold_seconds REAL NOT NULL DEFAULT 0.0,
    brain_trained INTEGER NOT NULL DEFAULT 0,
    ai_lesson_tr TEXT NOT NULL DEFAULT '',
    pathology TEXT NOT NULL DEFAULT '',
    lesson_id TEXT NOT NULL DEFAULT '',
    sl_tightened_half INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ml_training_samples (
    id TEXT PRIMARY KEY,
    trade_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    strategy_source TEXT NOT NULL DEFAULT 'MANUAL',
    features_json TEXT NOT NULL DEFAULT '{}',
    win_target INTEGER NOT NULL DEFAULT 0,
    realized_r REAL NOT NULL DEFAULT 0.0,
    sample_weight REAL NOT NULL DEFAULT 1.0,
    created_at TEXT NOT NULL
);
"""

TEST_WORKSPACE_EXTRA_COLUMNS_SQLITE: dict[str, str] = {
    "entry_context_json": "TEXT NOT NULL DEFAULT '{}'",
    "initial_risk_usd": "REAL NOT NULL DEFAULT 0.0",
    "mfe_r": "REAL NOT NULL DEFAULT 0.0",
    "mae_r": "REAL NOT NULL DEFAULT 0.0",
    "giveback_r": "REAL NOT NULL DEFAULT 0.0",
    "hold_seconds": "REAL NOT NULL DEFAULT 0.0",
    "brain_trained": "INTEGER NOT NULL DEFAULT 0",
    "ai_lesson_tr": "TEXT NOT NULL DEFAULT ''",
    "pathology": "TEXT NOT NULL DEFAULT ''",
    "lesson_id": "TEXT NOT NULL DEFAULT ''",
    "sl_tightened_half": "INTEGER NOT NULL DEFAULT 0",
}
TEST_WORKSPACE_EXTRA_COLUMNS_PG: dict[str, str] = {
    "entry_context_json": "TEXT NOT NULL DEFAULT '{}'",
    "initial_risk_usd": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "mfe_r": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "mae_r": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "giveback_r": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "hold_seconds": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "brain_trained": "INTEGER NOT NULL DEFAULT 0",
    "ai_lesson_tr": "TEXT NOT NULL DEFAULT ''",
    "pathology": "TEXT NOT NULL DEFAULT ''",
    "lesson_id": "TEXT NOT NULL DEFAULT ''",
    "sl_tightened_half": "INTEGER NOT NULL DEFAULT 0",
}


PERSONAL_TRADE_EXIT_COLUMNS_SQLITE: dict[str, str] = {
    "initial_quantity": "REAL NOT NULL DEFAULT 0.0",
    "initial_stop_loss": "REAL NOT NULL DEFAULT 0.0",
    "tp1_hit": "INTEGER NOT NULL DEFAULT 0",
    "breakeven_armed": "INTEGER NOT NULL DEFAULT 0",
    "best_price": "REAL NOT NULL DEFAULT 0.0",
    "notional_size": "REAL NOT NULL DEFAULT 0.0",
    "fee_usd": "REAL NOT NULL DEFAULT 0.0",
    "lot_size": "REAL NOT NULL DEFAULT 0.0",
    "contract_size": "REAL NOT NULL DEFAULT 1.0",
    "liquidation_price": "REAL NOT NULL DEFAULT 0.0",
}
PERSONAL_TRADE_EXIT_COLUMNS_PG: dict[str, str] = {
    "initial_quantity": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "initial_stop_loss": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "tp1_hit": "INTEGER NOT NULL DEFAULT 0",
    "breakeven_armed": "INTEGER NOT NULL DEFAULT 0",
    "best_price": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "notional_size": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "fee_usd": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "lot_size": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "contract_size": "DOUBLE PRECISION NOT NULL DEFAULT 1.0",
    "liquidation_price": "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
}
# Idempotent backfill: initial_quantity <- quantity, initial_stop_loss <- stop_loss, best_price <- entry, lot_size <- quantity
PERSONAL_TRADE_EXIT_BACKFILL_SQL: tuple[str, ...] = (
    "UPDATE personal_trades SET initial_quantity = quantity WHERE initial_quantity IS NULL OR initial_quantity <= 0;",
    "UPDATE personal_trades SET initial_stop_loss = stop_loss WHERE initial_stop_loss IS NULL OR initial_stop_loss <= 0;",
    "UPDATE personal_trades SET best_price = entry_price WHERE best_price IS NULL OR best_price <= 0;",
    "UPDATE personal_trades SET lot_size = quantity WHERE lot_size IS NULL OR lot_size <= 0;",
)


def _stop_aiosqlite_quietly(raw: aiosqlite.Connection) -> None:
    """Stop an aiosqlite worker thread cleanly without binding a Future to a closing event loop."""
    try:
        from aiosqlite.core import _STOP_RUNNING_SENTINEL  # type: ignore[attr-defined]

        raw._running = False

        def _close_and_stop() -> Any:
            if getattr(raw, "_connection", None) is not None:
                raw._connection.close()
                raw._connection = None
            return _STOP_RUNNING_SENTINEL

        raw._tx.put_nowait((None, _close_and_stop))
    except Exception:
        try:
            raw.stop()
        except Exception:
            pass


class _PooledSqliteConn:
    """
    Zero-spike reusable WAL SQLite connection wrapper with automatic `SQLITE_FULL` recovery & `/tmp` fallback;
    `close()` releases the async lock instead of tearing down worker threads.
    """

    def __init__(self, raw: aiosqlite.Connection, lock: Any, storage: "BrainStorage | None" = None) -> None:
        self._raw = raw
        self._lock = lock
        self._storage = storage
        self._released = False

    async def _call_with_disk_full_guard(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        fn = getattr(self._raw, method_name)
        try:
            return await fn(*args, **kwargs)
        except BaseException as exc:
            if self._storage is None or not is_sqlite_disk_full_error(exc):
                raise
            logger.warning("[VolumeGuard] SQLITE_FULL on `%s` (%s) â€” trimming /data & retrying...", method_name, exc)
            await self._storage._handle_sqlite_full_locked(force_tmp_fallback=False)
            self._raw = self._storage._shared_conn  # type: ignore[assignment]
            try:
                return await getattr(self._raw, method_name)(*args, **kwargs)
            except BaseException as exc2:
                if not is_sqlite_disk_full_error(exc2):
                    raise
                logger.warning(
                    "[VolumeGuard] /data still full after trim (%s) â€” activating /tmp fallback DB!",
                    exc2,
                )
                await self._storage._handle_sqlite_full_locked(force_tmp_fallback=True)
                self._raw = self._storage._shared_conn  # type: ignore[assignment]
                return await getattr(self._raw, method_name)(*args, **kwargs)

    async def execute(self, sql: str, parameters: Any = None) -> Any:
        if parameters is None:
            return await self._call_with_disk_full_guard("execute", sql)
        return await self._call_with_disk_full_guard("execute", sql, parameters)

    async def executemany(self, sql: str, parameters: Any) -> Any:
        return await self._call_with_disk_full_guard("executemany", sql, parameters)

    async def executescript(self, sql_script: str) -> Any:
        return await self._call_with_disk_full_guard("executescript", sql_script)

    async def commit(self) -> Any:
        return await self._call_with_disk_full_guard("commit")

    def __getattr__(self, item: str) -> Any:
        return getattr(self._raw, item)

    async def close(self) -> None:
        if not self._released:
            self._released = True
            if self._lock.locked():
                self._lock.release()


class BrainStorage:
    """
    Zero-reset persistent storage for AI Brain state, regime profiles, trade lessons,
    Champion vs Challenger shadow experiments, and evolution audit logs.
    Supports PostgreSQL (via `DATABASE_URL` + `asyncpg`) and hardened SQLite WAL (`quantum_brain.db`).
    """

    def __init__(self, db_path: str | None = None, database_url: str | None = None) -> None:
        import asyncio

        self._explicit_db_path = db_path
        self._explicit_db_url = database_url
        self._pool: Any = None
        self._sqlite_path: str = ""
        self._shared_conn: aiosqlite.Connection | None = None
        self._shared_conn_loop: Any = None
        self._shared_conn_path: str = ""
        self._sqlite_lock: asyncio.Lock | None = None
        self._sqlite_lock_loop: Any = None
        self._max_brain_version_seen: int = 1
        self._pending_state_args: dict[str, Any] | None = None
        self._bg_flush_task: Any = None
        self.backend_type: str = "LOCAL_WAL"
        self.is_persistent: bool = True
        self.status_label_tr: str = "Kalıcı Hafıza: Yerel SQLite (WAL)"
        self.last_save_ms: float = 0.0
        self.last_error: str = ""
        self.last_backup_at: str | None = None
        self.last_backup_path: str = ""
        self.backups_retained: int = 0
        self.multi_instance_warning_tr: str = ""

    def _effective_url(self) -> str:
        if self._explicit_db_url is not None:
            return self._explicit_db_url.strip()
        return (settings.database_url or os.environ.get("DATABASE_URL", "")).strip()

    def _effective_sqlite_path(self) -> str:
        if self._explicit_db_path:
            return self._explicit_db_path
        return settings.brain_db_path

    def _backup_dir(self) -> Path:
        if self._explicit_db_path:
            return Path(self._explicit_db_path).parent / "backups"
        if self._sqlite_path:
            return Path(self._sqlite_path).parent / "backups"
        return settings.resolved_data_dir / "backups"

    @staticmethod
    def _detect_multi_instance() -> int:
        highest = 1
        for key in (
            "RAILWAY_REPLICA_COUNT",
            "FLY_MACHINES_COUNT",
            "WEB_CONCURRENCY",
            "UVICORN_WORKERS",
            "REPLICA_COUNT",
        ):
            raw = os.environ.get(key, "").strip()
            if not raw:
                continue
            try:
                highest = max(highest, int(raw))
            except ValueError:
                pass
        return highest

    async def _run_pg_migrations(self) -> None:
        if self._pool is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(PG_DDL)
            await conn.execute(
                "ALTER TABLE pair_rule_profiles ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'ACTIVE';"
            )
            await conn.execute(
                "ALTER TABLE trade_lessons ADD COLUMN IF NOT EXISTS atr_ratio DOUBLE PRECISION NOT NULL DEFAULT 1.0;"
            )
            await conn.execute(
                "ALTER TABLE trade_lessons ADD COLUMN IF NOT EXISTS trade_source TEXT NOT NULL DEFAULT 'HISTORICAL_REPLAY';"
            )
            await conn.execute(
                "ALTER TABLE shadow_experiments ADD COLUMN IF NOT EXISTS trade_source TEXT NOT NULL DEFAULT 'SHADOW_LIVE';"
            )
            await conn.execute(
                "ALTER TABLE simulated_signal_trades ADD COLUMN IF NOT EXISTS mode TEXT NOT NULL DEFAULT 'LIVE_FORWARD';"
            )
            # Live TP1 scale-out / fee-plus BE / Chandelier trailing state on /ozel personal trades
            for col_name, col_def in PERSONAL_TRADE_EXIT_COLUMNS_PG.items():
                await conn.execute(
                    f"ALTER TABLE personal_trades ADD COLUMN IF NOT EXISTS {col_name} {col_def};"
                )
            for col_name, col_def in TEST_WORKSPACE_EXTRA_COLUMNS_PG.items():
                await conn.execute(
                    f"ALTER TABLE test_workspace_trades ADD COLUMN IF NOT EXISTS {col_name} {col_def};"
                )
            await conn.execute(
                "ALTER TABLE personal_chart_signals ADD COLUMN IF NOT EXISTS confidence_pct INTEGER NOT NULL DEFAULT 0;"
            )
            for stmt in PERSONAL_TRADE_EXIT_BACKFILL_SQL:
                await conn.execute(stmt)
            await conn.execute(
                """
                UPDATE trade_lessons
                SET trade_source = CASE
                    WHEN UPPER(source) IN ('CCXT', 'XM_MT5', 'MT5', 'LIVE', 'REAL_LIVE') THEN 'REAL_LIVE'
                    WHEN UPPER(source) IN ('PAPER', 'LIVE_SIM', 'MANUAL', 'SIGNAL_SIM', 'PAPER_LIVE_FORWARD') THEN 'PAPER_LIVE_FORWARD'
                    WHEN UPPER(source) IN ('SHADOW', 'SHADOW_LIVE', 'SIM_MANUAL', 'SIM_TRIAL', 'TRIAL') THEN 'SHADOW_LIVE'
                    ELSE 'HISTORICAL_REPLAY'
                END
                WHERE trade_source IS NULL OR trade_source = ''
                OR UPPER(source) IN ('SIM_MANUAL', 'SIM_TRIAL', 'TRIAL')
                OR (
                    trade_source = 'HISTORICAL_REPLAY'
                    AND UPPER(source) NOT IN ('', 'REPLAY', 'REAL_CANDLE_SEED', 'CLEAN_WF_REPLAY', 'HISTORICAL_REPLAY', 'WALK_FORWARD', 'BLIND_3D_SCALP')
                )
                """
            )

    async def _run_sqlite_migrations(self, conn: aiosqlite.Connection) -> None:
        cur_p = await conn.execute("PRAGMA table_info(pair_rule_profiles);")
        p_cols = {str(r[1]) for r in await cur_p.fetchall()}
        if "status" not in p_cols:
            await conn.execute(
                "ALTER TABLE pair_rule_profiles ADD COLUMN status TEXT NOT NULL DEFAULT 'ACTIVE';"
            )
        cur = await conn.execute("PRAGMA table_info(trade_lessons);")
        cols = {str(r[1]) for r in await cur.fetchall()}
        if "atr_ratio" not in cols:
            await conn.execute(
                "ALTER TABLE trade_lessons ADD COLUMN atr_ratio REAL NOT NULL DEFAULT 1.0;"
            )
        if "trade_source" not in cols:
            await conn.execute(
                "ALTER TABLE trade_lessons ADD COLUMN trade_source TEXT NOT NULL DEFAULT 'HISTORICAL_REPLAY';"
            )
        await conn.execute(
            """
            UPDATE trade_lessons
            SET trade_source = CASE
                WHEN UPPER(source) IN ('CCXT', 'XM_MT5', 'MT5', 'LIVE', 'REAL_LIVE') THEN 'REAL_LIVE'
                WHEN UPPER(source) IN ('PAPER', 'LIVE_SIM', 'MANUAL', 'SIGNAL_SIM', 'PAPER_LIVE_FORWARD') THEN 'PAPER_LIVE_FORWARD'
                WHEN UPPER(source) IN ('SHADOW', 'SHADOW_LIVE', 'SIM_MANUAL', 'SIM_TRIAL', 'TRIAL') THEN 'SHADOW_LIVE'
                ELSE 'HISTORICAL_REPLAY'
            END
            WHERE trade_source IS NULL OR trade_source = ''
            OR UPPER(source) IN ('SIM_MANUAL', 'SIM_TRIAL', 'TRIAL')
            OR (
                trade_source = 'HISTORICAL_REPLAY'
                AND UPPER(source) NOT IN ('', 'REPLAY', 'REAL_CANDLE_SEED', 'CLEAN_WF_REPLAY', 'HISTORICAL_REPLAY', 'WALK_FORWARD', 'BLIND_3D_SCALP')
            )
            """
        )

        cur_s = await conn.execute("PRAGMA table_info(shadow_experiments);")
        s_cols = {str(r[1]) for r in await cur_s.fetchall()}
        if "trade_source" not in s_cols:
            await conn.execute(
                "ALTER TABLE shadow_experiments ADD COLUMN trade_source TEXT NOT NULL DEFAULT 'SHADOW_LIVE';"
            )

        cur_pt = await conn.execute("PRAGMA table_info(personal_trades);")
        pt_cols = {str(r[1]) for r in await cur_pt.fetchall()}
        for col_name, col_def in PERSONAL_TRADE_EXIT_COLUMNS_SQLITE.items():
            if col_name not in pt_cols:
                await conn.execute(f"ALTER TABLE personal_trades ADD COLUMN {col_name} {col_def};")
        for stmt in PERSONAL_TRADE_EXIT_BACKFILL_SQL:
            await conn.execute(stmt)

        cur_pcs = await conn.execute("PRAGMA table_info(personal_chart_signals);")
        pcs_cols = {str(r[1]) for r in await cur_pcs.fetchall()}
        if "confidence_pct" not in pcs_cols:
            await conn.execute(
                "ALTER TABLE personal_chart_signals ADD COLUMN confidence_pct INTEGER NOT NULL DEFAULT 0;"
            )

        cur_sst = await conn.execute("PRAGMA table_info(simulated_signal_trades);")
        sst_cols = {str(r[1]) for r in await cur_sst.fetchall()}
        if "mode" not in sst_cols:
            await conn.execute(
                "ALTER TABLE simulated_signal_trades ADD COLUMN mode TEXT NOT NULL DEFAULT 'LIVE_FORWARD';"
            )

        cur_twt = await conn.execute("PRAGMA table_info(test_workspace_trades);")
        twt_cols = {str(r[1]) for r in await cur_twt.fetchall()}
        for col_name, col_def in TEST_WORKSPACE_EXTRA_COLUMNS_SQLITE.items():
            if col_name not in twt_cols:
                await conn.execute(f"ALTER TABLE test_workspace_trades ADD COLUMN {col_name} {col_def};")

    async def init(self) -> None:
        db_url = self._effective_url()
        self.multi_instance_warning_tr = ""
        if db_url.startswith("postgres") and asyncpg is not None:
            try:
                self._pool = await asyncpg.create_pool(db_url, min_size=1, max_size=6, timeout=8.0)
                await self._run_pg_migrations()
                self.backend_type = "POSTGRESQL"
                self.is_persistent = True
                self.status_label_tr = "Kalıcı Hafıza: PostgreSQL Bağlı"
                self.last_error = ""
                await self.migrate_sqlite_to_postgres_if_needed()
                await self.ensure_sim_balance_100_migration()
                await self.ensure_strict_test_isolation_migration()
                await self.sync_active_engine_version()
                self._refresh_backup_metadata_sync()
                return
            except Exception as exc:
                self.last_error = f"PostgreSQL init fallback: {exc}"
                logger.warning("PostgreSQL unavailable (%s); falling back to SQLite WAL", exc)
                self._pool = None

        from app.brain.disk_guard import (
            COMPATIBILITY_EMPTY_TABLES_DDL,
            apply_volume_safe_pragmas_async,
            rescue_data_volume_via_tmp,
        )

        self._sqlite_path = self._effective_sqlite_path()
        Path(self._sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        # Boot-time rescue runs once per DB path per process: re-initializing an already-open DB would copy,
        # VACUUM and replace a file that live connections still hold (Windows refuses -> silent /tmp fallback).
        rescue_key = str(Path(self._sqlite_path).resolve())
        if rescue_key in _BOOT_RESCUED_DB_PATHS:
            rescue_res = {"brain": {"used_tmp_fallback": False}, "skipped": "ALREADY_RESCUED_THIS_PROCESS"}
        else:
            rescue_res = rescue_data_volume_via_tmp(
                Path(self._sqlite_path).parent,
                brain_db_path=Path(self._sqlite_path),
                apply_runtime_overrides=not bool(self._explicit_db_path),
            )
            _BOOT_RESCUED_DB_PATHS.add(rescue_key)
        if rescue_res.get("brain", {}).get("used_tmp_fallback"):
            self._sqlite_path = str(rescue_res["brain"]["active_path"])
        else:
            self._ensure_volume_headroom_sync()
        try:
            async with aiosqlite.connect(self._sqlite_path) as conn:
                await apply_volume_safe_pragmas_async(conn, Path(self._sqlite_path), is_tmp=False)
                await conn.execute("PRAGMA cache_size=-32000;")
                await conn.execute("PRAGMA foreign_keys=ON;")
                await conn.executescript(SQLITE_DDL)
                await conn.executescript(COMPATIBILITY_EMPTY_TABLES_DDL)
                await self._run_sqlite_migrations(conn)
                await conn.commit()
        except BaseException as exc:
            if not is_sqlite_disk_full_error(exc):
                raise
            fallback_p = clone_essential_brain_to_tmp_fallback_sync(Path(self._sqlite_path))
            self._sqlite_path = str(fallback_p)
            async with aiosqlite.connect(self._sqlite_path) as conn:
                await apply_volume_safe_pragmas_async(conn, Path(self._sqlite_path), is_tmp=True)
                await conn.executescript(SQLITE_DDL)
                await conn.executescript(COMPATIBILITY_EMPTY_TABLES_DDL)
                await self._run_sqlite_migrations(conn)
                await conn.commit()

        await self.ensure_sim_balance_100_migration()
        await self.ensure_strict_test_isolation_migration()
        await self.sync_active_engine_version()

        has_data_dir = bool((settings.data_dir or os.environ.get("DATA_DIR", "")).strip())
        on_railway = bool(os.environ.get("RAILWAY_ENVIRONMENT"))
        if has_data_dir:
            self.backend_type = "VOLUME_WAL"
            self.is_persistent = True
            self.status_label_tr = "Kalıcı Hafıza: Kalıcı Disk (/data WAL)"
        elif on_railway:
            self.backend_type = "EPHEMERAL_SQLITE"
            self.is_persistent = False
            self.status_label_tr = "Uyarı: Geçici Disk (PostgreSQL veya /data Volume Ekleyin)"
        else:
            self.backend_type = "LOCAL_WAL"
            self.is_persistent = True
            self.status_label_tr = "Kalıcı Hafıza: Yerel SQLite (WAL)"

        replicas = self._detect_multi_instance()
        if replicas > 1:
            self.multi_instance_warning_tr = (
                f"⚠️ Çoklu Örnek Uyarısı ({replicas} işçi/kopya algılandı): Tekil SQLite (/data WAL) üzerinde "
                "yarış durumunu önlemek için PostgreSQL (DATABASE_URL) ekleyin veya örnek sayısını 1'de tutun."
            )
            logger.warning(self.multi_instance_warning_tr)
        self._refresh_backup_metadata_sync()

    def _ensure_volume_headroom_sync(self, force_compact: bool = False) -> None:
        """Guarantee `/data` stays strictly `< 120 MB` (`500 MB` Railway volume safe) and free of WAL/OHLCV bloat."""
        try:
            target = Path(self._sqlite_path or self._effective_sqlite_path())
            data_dir = target.parent
            if not data_dir.exists():
                return
            enforce_data_volume_cap_sync(
                data_dir,
                brain_db=target,
                edge_db=data_dir / "quantum_edge.db",
                force_compact=force_compact,
            )
        except Exception as exc:
            logger.warning("Volume headroom check skipped: %s", exc)

    def _refresh_backup_metadata_sync(self) -> None:
        try:
            bdir = self._backup_dir()
            if not bdir.exists():
                self.backups_retained = 0
                return
            existing = sorted(bdir.glob("brain_backup_*.json"), key=lambda p: p.name)
            self.backups_retained = len(existing)
            if existing:
                newest = existing[-1]
                self.last_backup_path = str(newest)
                if not self.last_backup_at:
                    mtime_dt = datetime.fromtimestamp(newest.stat().st_mtime, tz=timezone.utc)
                    self.last_backup_at = mtime_dt.isoformat()
        except Exception:
            pass

    async def _close_shared_sqlite(self) -> None:
        import asyncio

        if self._shared_conn is not None:
            raw = self._shared_conn
            conn_loop = self._shared_conn_loop
            self._shared_conn = None
            self._shared_conn_loop = None
            self._shared_conn_path = ""
            try:
                cur_loop = asyncio.get_running_loop()
            except RuntimeError:
                cur_loop = None
            if conn_loop is not None and conn_loop is cur_loop and not cur_loop.is_closed():
                try:
                    await raw.close()
                except Exception:
                    _stop_aiosqlite_quietly(raw)
            else:
                _stop_aiosqlite_quietly(raw)

    async def close(self) -> None:
        await self.flush_pending_brain_state()
        await self._close_shared_sqlite()
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def _open_fresh_shared_conn_locked(self, target: str) -> aiosqlite.Connection:
        import asyncio
        from app.brain.disk_guard import COMPATIBILITY_EMPTY_TABLES_DDL, apply_volume_safe_pragmas_async

        loop = asyncio.get_running_loop()
        raw_conn = aiosqlite.connect(target)
        if hasattr(raw_conn, "_thread"):
            raw_conn._thread.daemon = True
        conn = await raw_conn
        conn.row_factory = aiosqlite.Row
        await apply_volume_safe_pragmas_async(conn, Path(target), is_tmp=False)
        await conn.execute("PRAGMA cache_size=-32000;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        try:
            cur_chk = await conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='ai_brain_state'"
            )
            if await cur_chk.fetchone() is None:
                await conn.executescript(SQLITE_DDL)
                await conn.executescript(COMPATIBILITY_EMPTY_TABLES_DDL)
                await self._run_sqlite_migrations(conn)
                await conn.commit()
                logger.warning("Brain SQLite schema self-healed on %s", target)
            else:
                await conn.executescript(COMPATIBILITY_EMPTY_TABLES_DDL)
                await conn.commit()
        except Exception as exc:  # pragma: no cover - logged, never fatal
            logger.warning("Brain SQLite schema self-heal failed on %s: %s", target, exc)
        self._shared_conn = conn
        self._shared_conn_loop = loop
        self._shared_conn_path = target
        return conn

    async def _handle_sqlite_full_locked(self, *, force_tmp_fallback: bool = False) -> None:
        """
        Called while `self._sqlite_lock` is already held when a write hits `SQLITE_FULL`:
        1. Closes the shared handle so WAL truncate & `/tmp` `VACUUM INTO` can reclaim 100% of `/data` bloat.
        2. If `force_tmp_fallback=True` (or `/data` remains physically full), clones essential Brain state
           into `/tmp/qe_brain_fallback_<id>.db` and seamlessly switches active writes to `/tmp`.
        """
        import asyncio
        import hashlib

        await self._close_shared_sqlite()
        cur_target = Path(self._sqlite_path or self._effective_sqlite_path())
        if not force_tmp_fallback:
            await asyncio.to_thread(
                enforce_data_volume_cap_sync,
                cur_target.parent,
                brain_db=cur_target,
                edge_db=cur_target.parent / "quantum_edge.db",
                force_compact=True,
            )
            try:
                await self._open_fresh_shared_conn_locked(str(cur_target))
                return
            except BaseException as exc:
                if not is_sqlite_disk_full_error(exc):
                    raise

        # Activate `/tmp` write-through fallback DB (`0` crash guarantee)
        short_hash = hashlib.sha1(str(cur_target).encode("utf-8")).hexdigest()[:8]
        from app.core.volume_guard import resolve_tmp_fallback_db_path

        dst_tmp = resolve_tmp_fallback_db_path(f"qe_brain_fallback_{short_hash}.db")
        fallback_path = await asyncio.to_thread(clone_essential_brain_to_tmp_fallback_sync, cur_target, dst_tmp)
        self._sqlite_path = str(fallback_path)
        self._explicit_db_path = str(fallback_path)
        self.backend_type = "EPHEMERAL_SQLITE"
        self.status_label_tr = "Kalıcı Hafıza: /tmp Acil Yedek Önbellek (Disk Dolu Koruması)"
        self.last_error = "SQLITE_FULL_TMP_FALLBACK_ACTIVE"
        await self._open_fresh_shared_conn_locked(str(fallback_path))

    async def _sqlite_conn(self) -> Any:
        import asyncio

        loop = asyncio.get_running_loop()
        target = self._sqlite_path or self._effective_sqlite_path()
        if self._sqlite_lock is None or self._sqlite_lock_loop is not loop:
            self._sqlite_lock = asyncio.Lock()
            self._sqlite_lock_loop = loop

        await self._sqlite_lock.acquire()
        try:
            needs_new = (
                self._shared_conn is None
                or self._shared_conn_loop is not loop
                or self._shared_conn_path != target
                or not getattr(self._shared_conn, "_running", False)
            )
            if needs_new:
                if self._shared_conn is not None:
                    old_raw = self._shared_conn
                    old_loop = self._shared_conn_loop
                    self._shared_conn = None
                    self._shared_conn_loop = None
                    self._shared_conn_path = ""
                    if old_loop is loop and not loop.is_closed():
                        try:
                            await old_raw.close()
                        except Exception:
                            _stop_aiosqlite_quietly(old_raw)
                    else:
                        _stop_aiosqlite_quietly(old_raw)
                try:
                    await self._open_fresh_shared_conn_locked(target)
                except BaseException as exc:
                    if not is_sqlite_disk_full_error(exc):
                        raise
                    await self._handle_sqlite_full_locked(force_tmp_fallback=True)
            return _PooledSqliteConn(self._shared_conn, self._sqlite_lock, self)  # type: ignore[arg-type]
        except BaseException:
            if self._sqlite_lock.locked():
                self._sqlite_lock.release()
            raise

    def storage_status(self) -> dict[str, Any]:
        return {
            "backend_type": self.backend_type,
            "is_persistent": self.is_persistent,
            "status_label_tr": self.status_label_tr,
            "db_target": "PostgreSQL (DATABASE_URL)" if self._pool is not None else (self._sqlite_path or self._effective_sqlite_path()),
            "last_save_ms": round(self.last_save_ms, 2),
            "last_error": self.last_error,
            "last_backup_at": self.last_backup_at,
            "backups_retained": self.backups_retained,
            "multi_instance_warning_tr": self.multi_instance_warning_tr,
        }

    # ------------------------------------------------------------------ Brain State (monotonic version)
    @staticmethod
    def _parse_brain_version_int(val: Any, fallback: int = 1) -> int:
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            return max(1, int(val))
        s = str(val or "").strip().lower().lstrip("v")
        # "v12.0" -> 12 (major only). Concatenating every digit turned "v12.0" into 120 and "v11.5" into 115.
        head = s.split(".", 1)[0]
        digits = "".join(ch for ch in head if ch.isdigit())
        return max(1, int(digits)) if digits else fallback

    async def load_brain_state(self) -> dict[str, Any] | None:
        from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow("SELECT * FROM ai_brain_state WHERE id = 1")
                if not row:
                    return None
                payload = json.loads(row["payload_json"])
                row_ver = self._parse_brain_version_int(row["brain_version"], 1)
                pay_ver = self._parse_brain_version_int(payload.get("brain_version") or payload.get("version"), row_ver)
                payload["brain_version"] = max(ENGINE_VERSION_MAJOR, row_ver, pay_ver)
                payload["version"] = ENGINE_VERSION
                payload["engine_version"] = ENGINE_VERSION
                payload["engine_arch"] = ENGINE_ARCH
                self._max_brain_version_seen = max(self._max_brain_version_seen, payload["brain_version"])
                payload["cumulative_profit_gain"] = float(row["cumulative_profit_gain"])
                payload["total_lessons"] = int(row["total_lessons"])
                payload["active_champion_id"] = str(row["active_champion_id"])
                payload["total_promotions"] = int(row["total_promotions"])
                payload["last_saved_at"] = str(row["last_saved_at"])
                return payload

        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT * FROM ai_brain_state WHERE id = 1")
            row = await cur.fetchone()
            if not row:
                return None
            payload = json.loads(row["payload_json"])
            row_ver = self._parse_brain_version_int(row["brain_version"], 1)
            pay_ver = self._parse_brain_version_int(payload.get("brain_version") or payload.get("version"), row_ver)
            payload["brain_version"] = max(ENGINE_VERSION_MAJOR, row_ver, pay_ver)
            payload["version"] = ENGINE_VERSION
            payload["engine_version"] = ENGINE_VERSION
            payload["engine_arch"] = ENGINE_ARCH
            self._max_brain_version_seen = max(self._max_brain_version_seen, payload["brain_version"])
            payload["cumulative_profit_gain"] = float(row["cumulative_profit_gain"])
            payload["total_lessons"] = int(row["total_lessons"])
            payload["active_champion_id"] = str(row["active_champion_id"])
            payload["total_promotions"] = int(row["total_promotions"])
            payload["last_saved_at"] = str(row["last_saved_at"])
            return payload
        finally:
            await conn.close()

    def schedule_save_brain_state(
        self,
        brain_version: int,
        cumulative_profit_gain: float,
        total_lessons: int,
        active_champion_id: str,
        total_promotions: int,
        extra_payload: dict[str, Any] | None = None,
    ) -> str:
        """Non-blocking O(1) RAM enqueue for hot-path callers; flushes asynchronously in background."""
        import asyncio

        now_iso = _now_iso()
        self._pending_state_args = {
            "brain_version": brain_version,
            "cumulative_profit_gain": cumulative_profit_gain,
            "total_lessons": total_lessons,
            "active_champion_id": active_champion_id,
            "total_promotions": total_promotions,
            "extra_payload": extra_payload,
        }
        try:
            loop = asyncio.get_running_loop()
            if self._bg_flush_task is None or self._bg_flush_task.done():
                self._bg_flush_task = loop.create_task(self.flush_pending_brain_state())
        except RuntimeError:
            pass
        return now_iso

    async def flush_pending_brain_state(self) -> None:
        if self._pending_state_args is None:
            return
        args = self._pending_state_args
        self._pending_state_args = None
        await self.save_brain_state(**args)

    async def save_brain_state(
        self,
        brain_version: int,
        cumulative_profit_gain: float,
        total_lessons: int,
        active_champion_id: str,
        total_promotions: int,
        extra_payload: dict[str, Any] | None = None,
    ) -> str:
        from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR

        t0 = time.perf_counter()
        if self._max_brain_version_seen <= 1:
            existing = await self.load_brain_state()
            if existing:
                self._max_brain_version_seen = max(self._max_brain_version_seen, int(existing.get("brain_version", 1)))
        safe_version = max(ENGINE_VERSION_MAJOR, int(brain_version), self._max_brain_version_seen)
        self._max_brain_version_seen = safe_version
        now_iso = _now_iso()
        payload = {
            **(extra_payload or {}),
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "engine_arch": ENGINE_ARCH,
            "brain_version": safe_version,
            "cumulative_profit_gain": round(float(cumulative_profit_gain), 3),
            "total_lessons": int(total_lessons),
            "active_champion_id": active_champion_id,
            "total_promotions": int(total_promotions),
            "last_saved_at": now_iso,
        }
        p_json = fast_dumps_str(payload)

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO ai_brain_state
                        (id, brain_version, cumulative_profit_gain, total_lessons, active_champion_id, total_promotions, last_saved_at, payload_json)
                    VALUES (1, $1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (id) DO UPDATE SET
                        brain_version = GREATEST(ai_brain_state.brain_version, EXCLUDED.brain_version),
                        cumulative_profit_gain = EXCLUDED.cumulative_profit_gain,
                        total_lessons = EXCLUDED.total_lessons,
                        active_champion_id = EXCLUDED.active_champion_id,
                        total_promotions = EXCLUDED.total_promotions,
                        last_saved_at = EXCLUDED.last_saved_at,
                        payload_json = EXCLUDED.payload_json
                    """,
                    safe_version,
                    float(cumulative_profit_gain),
                    int(total_lessons),
                    active_champion_id,
                    int(total_promotions),
                    now_iso,
                    p_json,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT INTO ai_brain_state
                        (id, brain_version, cumulative_profit_gain, total_lessons, active_champion_id, total_promotions, last_saved_at, payload_json)
                    VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        brain_version = MAX(ai_brain_state.brain_version, excluded.brain_version),
                        cumulative_profit_gain = excluded.cumulative_profit_gain,
                        total_lessons = excluded.total_lessons,
                        active_champion_id = excluded.active_champion_id,
                        total_promotions = excluded.total_promotions,
                        last_saved_at = excluded.last_saved_at,
                        payload_json = excluded.payload_json
                    """,
                    (
                        safe_version,
                        float(cumulative_profit_gain),
                        int(total_lessons),
                        active_champion_id,
                        int(total_promotions),
                        now_iso,
                        p_json,
                    ),
                )
                await conn.commit()
            finally:
                await conn.close()

        self.last_save_ms = (time.perf_counter() - t0) * 1000.0
        return now_iso

    # ------------------------------------------------------------------ Pair Regime Profiles
    async def upsert_pair_profile(
        self,
        symbol: str,
        style: str,
        regime: str,
        version: int,
        payload: dict[str, Any],
        is_champion: bool = True,
        status: str = "ACTIVE",
    ) -> None:
        t0 = time.perf_counter()
        now_iso = _now_iso()
        p_json = fast_dumps_str(payload)
        champ_int = 1 if is_champion else 0
        eff_status = str(status or ("ACTIVE" if is_champion else "ARCHIVED_INVALID"))
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO pair_rule_profiles (symbol, style, regime, version, is_champion, status, payload_json, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    ON CONFLICT (symbol, style, regime) DO UPDATE SET
                        version = EXCLUDED.version,
                        is_champion = EXCLUDED.is_champion,
                        status = EXCLUDED.status,
                        payload_json = EXCLUDED.payload_json,
                        updated_at = EXCLUDED.updated_at
                    """,
                    symbol,
                    style,
                    regime,
                    int(version),
                    champ_int,
                    eff_status,
                    p_json,
                    now_iso,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT INTO pair_rule_profiles (symbol, style, regime, version, is_champion, status, payload_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, style, regime) DO UPDATE SET
                        version = excluded.version,
                        is_champion = excluded.is_champion,
                        status = excluded.status,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (symbol, style, regime, int(version), champ_int, eff_status, p_json, now_iso),
                )
                await conn.commit()
            finally:
                await conn.close()
        self.last_save_ms = (time.perf_counter() - t0) * 1000.0

    async def demote_pair_profile(
        self,
        symbol: str,
        style: str | None = None,
        regime: str | None = None,
        status: str = "ARCHIVED_INVALID",
    ) -> int:
        now_iso = _now_iso()
        clauses = ["symbol = ?"]
        params: list[Any] = [status, now_iso, symbol]
        if style is not None:
            clauses.append("style = ?")
            params.append(style)
        if regime is not None:
            clauses.append("regime = ?")
            params.append(regime)
        where_sql = " AND ".join(clauses)

        if self._pool is not None:
            pg_clauses = ["symbol = $3"]
            pg_params: list[Any] = [status, now_iso, symbol]
            idx = 4
            if style is not None:
                pg_clauses.append(f"style = ${idx}")
                pg_params.append(style)
                idx += 1
            if regime is not None:
                pg_clauses.append(f"regime = ${idx}")
                pg_params.append(regime)
            pg_where = " AND ".join(pg_clauses)
            async with self._pool.acquire() as conn:
                res = await conn.execute(
                    f"UPDATE pair_rule_profiles SET is_champion = 0, status = $1, updated_at = $2 WHERE {pg_where}",
                    *pg_params,
                )
                try:
                    return int(str(res).split()[-1])
                except Exception:
                    return 0

        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                f"UPDATE pair_rule_profiles SET is_champion = 0, status = ?, updated_at = ? WHERE {where_sql}",
                tuple(params),
            )
            await conn.commit()
            return max(0, int(cur.rowcount or 0))
        finally:
            await conn.close()

    async def load_pair_profiles(self) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch("SELECT * FROM pair_rule_profiles ORDER BY updated_at DESC")
                return [
                    {
                        "symbol": r["symbol"],
                        "style": r["style"],
                        "regime": r["regime"],
                        "version": int(r["version"]),
                        "is_champion": bool(r["is_champion"]),
                        "status": str(r.get("status") or ("ACTIVE" if r["is_champion"] else "ARCHIVED_INVALID")),
                        "updated_at": str(r["updated_at"]),
                        "profile": json.loads(r["payload_json"]),
                    }
                    for r in rows
                ]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT * FROM pair_rule_profiles ORDER BY updated_at DESC")
            rows = await cur.fetchall()
            out = []
            for r in rows:
                keys = set(r.keys())
                st_val = str(r["status"]) if "status" in keys and r["status"] else ("ACTIVE" if r["is_champion"] else "ARCHIVED_INVALID")
                out.append(
                    {
                        "symbol": r["symbol"],
                        "style": r["style"],
                        "regime": r["regime"],
                        "version": int(r["version"]),
                        "is_champion": bool(r["is_champion"]),
                        "status": st_val,
                        "updated_at": str(r["updated_at"]),
                        "profile": json.loads(r["payload_json"]),
                    }
                )
            return out
        finally:
            await conn.close()

    # ------------------------------------------------------------------ Trade Lessons (ML Memory + Source Hygiene)
    async def record_lessons_batch(self, lessons: list[dict[str, Any]]) -> int:
        if not lessons:
            return 0
        t0 = time.perf_counter()
        tuples = []
        for lsn in lessons:
            src_str = str(lsn.get("source", "REPLAY"))
            t_source = normalize_trade_source(lsn.get("trade_source"), src_str)
            tuples.append(
                (
                    str(lsn.get("id") or uuid.uuid4()),
                    str(lsn["symbol"]),
                    str(lsn.get("style", "INTRADAY")),
                    str(lsn.get("regime", "LOW_VOL")),
                    str(lsn.get("direction", "BUY")),
                    float(lsn.get("leverage", 1.0)),
                    float(lsn.get("pnl_r", 0.0)),
                    float(lsn.get("pnl_pct", 0.0)),
                    float(lsn.get("roe_pct", 0.0)),
                    float(lsn.get("mfe_r", 0.0)),
                    float(lsn.get("mae_r", 0.0)),
                    float(lsn.get("atr_ratio", 1.0)),
                    float(lsn.get("adx", 20.0)),
                    float(lsn.get("chop", 50.0)),
                    float(lsn.get("ewo", 0.0)),
                    float(lsn.get("rsi4", 50.0)),
                    float(lsn.get("vwap_dist", 0.0)),
                    float(lsn.get("relative_vol", 1.0)),
                    float(lsn.get("spread_ratio", 0.4)),
                    float(lsn.get("news_sentiment", 0.0)),
                    int(lsn.get("utc_hour", 12)),
                    float(lsn.get("htf_alignment", 1.0)),
                    int(lsn.get("outcome", 1 if float(lsn.get("pnl_r", 0.0)) > 0 else 0)),
                    src_str,
                    t_source,
                    str(lsn.get("created_at") or _now_iso()),
                )
            )

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO trade_lessons (
                        id, symbol, style, regime, direction, leverage, pnl_r, pnl_pct, roe_pct,
                        mfe_r, mae_r, atr_ratio, adx, chop, ewo, rsi4, vwap_dist, relative_vol, spread_ratio,
                        news_sentiment, utc_hour, htf_alignment, outcome, source, trade_source, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,$26)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    tuples,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.executemany(
                    """
                    INSERT OR IGNORE INTO trade_lessons (
                        id, symbol, style, regime, direction, leverage, pnl_r, pnl_pct, roe_pct,
                        mfe_r, mae_r, atr_ratio, adx, chop, ewo, rsi4, vwap_dist, relative_vol, spread_ratio,
                        news_sentiment, utc_hour, htf_alignment, outcome, source, trade_source, created_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    tuples,
                )
                await conn.execute(
                    f"""
                    DELETE FROM trade_lessons
                    WHERE id NOT IN (
                        SELECT id FROM trade_lessons
                        ORDER BY CASE WHEN trade_source IN ('REAL_LIVE', 'PAPER_LIVE_FORWARD') THEN 0 ELSE 1 END,
                                 created_at DESC
                        LIMIT {MAX_TRADE_LESSONS}
                    )
                    """
                )
                await conn.commit()
            finally:
                await conn.close()
        self.last_save_ms = (time.perf_counter() - t0) * 1000.0
        return len(tuples)

    async def record_lesson(self, lesson: dict[str, Any]) -> None:
        await self.record_lessons_batch([lesson])

    async def load_lessons(self, limit: int = 2000) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM trade_lessons ORDER BY created_at DESC LIMIT $1",
                    int(limit),
                )
                out = []
                for r in rows:
                    d = dict(r)
                    d["trade_source"] = normalize_trade_source(d.get("trade_source"), d.get("source"))
                    out.append(d)
                return out
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT * FROM trade_lessons ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            )
            rows = await cur.fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["trade_source"] = normalize_trade_source(d.get("trade_source"), d.get("source"))
                out.append(d)
            return out
        finally:
            await conn.close()

    async def count_total_lessons(self) -> int:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                val = await conn.fetchval("SELECT COUNT(*) FROM trade_lessons")
                return int(val or 0)
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT COUNT(*) FROM trade_lessons")
            row = await cur.fetchone()
            return int(row[0] or 0) if row else 0
        finally:
            await conn.close()

    async def count_lessons_by_source(self) -> dict[str, int]:
        counts: dict[str, int] = {k: 0 for k in TRADE_SOURCES}
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT trade_source, COUNT(*) AS cnt FROM trade_lessons GROUP BY trade_source"
                )
                for r in rows:
                    key = normalize_trade_source(str(r["trade_source"]))
                    counts[key] = counts.get(key, 0) + int(r["cnt"])
                return counts

        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT trade_source, COUNT(*) AS cnt FROM trade_lessons GROUP BY trade_source"
            )
            rows = await cur.fetchall()
            for r in rows:
                key = normalize_trade_source(str(r["trade_source"]))
                counts[key] = counts.get(key, 0) + int(r["cnt"])
            return counts
        finally:
            await conn.close()

    # ------------------------------------------------------------------ Shadow A/B Experiments
    async def upsert_shadow_experiment(self, exp: dict[str, Any]) -> None:
        await self.upsert_shadow_experiments_batch([exp])

    async def upsert_shadow_experiments_batch(self, exps: list[dict[str, Any]]) -> None:
        if not exps:
            return
        t0 = time.perf_counter()
        now_iso = _now_iso()
        pg_tuples = []
        sq_tuples = []
        for exp in exps:
            t_source = normalize_trade_source(exp.get("trade_source"), "SHADOW_LIVE")
            p_json = fast_dumps_str({**exp, "trade_source": t_source})
            row = (
                str(exp["id"]),
                str(exp["symbol"]),
                str(exp["style"]),
                str(exp["regime"]),
                int(exp["champion_version"]),
                int(exp["challenger_version"]),
                str(exp["status"]),
                t_source,
                p_json,
                str(exp.get("created_at") or now_iso),
                str(exp.get("updated_at") or now_iso),
            )
            pg_tuples.append(row)
            sq_tuples.append(row)

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO shadow_experiments
                        (id, symbol, style, regime, champion_version, challenger_version, status, trade_source, payload_json, created_at, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                    ON CONFLICT (id) DO UPDATE SET
                        champion_version = EXCLUDED.champion_version,
                        challenger_version = EXCLUDED.challenger_version,
                        status = EXCLUDED.status,
                        trade_source = EXCLUDED.trade_source,
                        payload_json = EXCLUDED.payload_json,
                        updated_at = EXCLUDED.updated_at
                    """,
                    pg_tuples,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.executemany(
                    """
                    INSERT INTO shadow_experiments
                        (id, symbol, style, regime, champion_version, challenger_version, status, trade_source, payload_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        champion_version = excluded.champion_version,
                        challenger_version = excluded.challenger_version,
                        status = excluded.status,
                        trade_source = excluded.trade_source,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    sq_tuples,
                )
                await conn.commit()
            finally:
                await conn.close()
        self.last_save_ms = (time.perf_counter() - t0) * 1000.0

    async def delete_shadow_experiments_by_ids(self, exp_ids: list[str]) -> None:
        if not exp_ids:
            return
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute("DELETE FROM shadow_experiments WHERE id = ANY($1::text[])", [str(x) for x in exp_ids])
            return
        conn = await self._sqlite_conn()
        try:
            placeholders = ",".join("?" for _ in exp_ids)
            await conn.execute(f"DELETE FROM shadow_experiments WHERE id IN ({placeholders})", tuple(str(x) for x in exp_ids))
            await conn.commit()
        finally:
            await conn.close()

    async def load_shadow_experiments(self, limit: int = 50) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT payload_json FROM shadow_experiments ORDER BY updated_at DESC LIMIT $1",
                    int(limit),
                )
                return [json.loads(r["payload_json"]) for r in rows]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT payload_json FROM shadow_experiments ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            )
            rows = await cur.fetchall()
            return [json.loads(r["payload_json"]) for r in rows]
        finally:
            await conn.close()

    # ------------------------------------------------------------------ Evolution Audit Log
    async def append_audit_log(
        self,
        brain_version: int,
        event_type: str,
        symbol: str,
        style: str,
        summary_tr: str,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "id": str(uuid.uuid4()),
            "brain_version": int(brain_version),
            "event_type": event_type,
            "symbol": symbol,
            "style": style,
            "summary_tr": summary_tr,
            "metrics": metrics or {},
            "created_at": _now_iso(),
        }
        m_json = fast_dumps_str(entry["metrics"])
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO evolution_audit_log (id, brain_version, event_type, symbol, style, summary_tr, metrics_json, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    """,
                    entry["id"],
                    entry["brain_version"],
                    entry["event_type"],
                    entry["symbol"],
                    entry["style"],
                    entry["summary_tr"],
                    m_json,
                    entry["created_at"],
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT INTO evolution_audit_log (id, brain_version, event_type, symbol, style, summary_tr, metrics_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry["id"],
                        entry["brain_version"],
                        entry["event_type"],
                        entry["symbol"],
                        entry["style"],
                        entry["summary_tr"],
                        m_json,
                        entry["created_at"],
                    ),
                )
                await conn.commit()
            finally:
                await conn.close()
        return entry

    async def load_audit_log(self, limit: int = 80) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM evolution_audit_log ORDER BY created_at DESC LIMIT $1",
                    int(limit),
                )
                return [
                    {
                        "id": r["id"],
                        "brain_version": int(r["brain_version"]),
                        "event_type": r["event_type"],
                        "symbol": r["symbol"],
                        "style": r["style"],
                        "summary_tr": r["summary_tr"],
                        "metrics": json.loads(r["metrics_json"]),
                        "created_at": str(r["created_at"]),
                    }
                    for r in rows
                ]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT * FROM evolution_audit_log ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            )
            rows = await cur.fetchall()
            return [
                {
                    "id": r["id"],
                    "brain_version": int(r["brain_version"]),
                    "event_type": r["event_type"],
                    "symbol": r["symbol"],
                    "style": r["style"],
                    "summary_tr": r["summary_tr"],
                    "metrics": json.loads(r["metrics_json"]),
                    "created_at": str(r["created_at"]),
                }
                for r in rows
            ]
        finally:
            await conn.close()

    # ------------------------------------------------------------------ Backup, Restore & Hardening Maintenance
    async def export_backup(self) -> dict[str, Any]:
        return {
            "exported_at": _now_iso(),
            "schema": "quantum-brain-v2",
            "brain_state": await self.load_brain_state(),
            "pair_rule_profiles": await self.load_pair_profiles(),
            "trade_lessons": await self.load_lessons(limit=500),
            "shadow_experiments": await self.load_shadow_experiments(limit=40),
            "evolution_audit_log": await self.load_audit_log(limit=60),
        }

    async def import_backup(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = payload.get("brain_state") or {}
        if state:
            await self.save_brain_state(
                brain_version=int(state.get("brain_version", 1)),
                cumulative_profit_gain=float(state.get("cumulative_profit_gain", 0.0)),
                total_lessons=int(state.get("total_lessons", 0)),
                active_champion_id=str(state.get("active_champion_id", "champion-v1")),
                total_promotions=int(state.get("total_promotions", 0)),
                extra_payload=state,
            )
        profiles_count = 0
        for p in payload.get("pair_rule_profiles", []):
            await self.upsert_pair_profile(
                symbol=str(p["symbol"]),
                style=str(p["style"]),
                regime=str(p["regime"]),
                version=int(p.get("version", 1)),
                payload=p.get("profile") or p,
                is_champion=bool(p.get("is_champion", True)),
                status=str(p.get("status", "ACTIVE" if p.get("is_champion", True) else "ARCHIVED_INVALID")),
            )
            profiles_count += 1
        lessons = payload.get("trade_lessons", [])
        imported_lessons = await self.record_lessons_batch(lessons)
        for exp in payload.get("shadow_experiments", []):
            await self.upsert_shadow_experiment(exp)
        return {
            "ok": True,
            "restored_version": max(1, int(state.get("brain_version", 1))),
            "profiles_restored": profiles_count,
            "lessons_restored": imported_lessons,
        }

    async def restore_latest_backup_if_available(self) -> dict[str, Any] | None:
        """If ai_brain_state is empty on startup, auto-recover from newest valid brain_backup_*.json."""
        import asyncio

        bdir = self._backup_dir()
        if not bdir.exists():
            return None

        def _find_latest_valid_sync() -> tuple[str, dict[str, Any]] | None:
            candidates = sorted(bdir.glob("brain_backup_*.json"), key=lambda p: p.name, reverse=True)
            for cand in candidates:
                try:
                    raw = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and isinstance(raw.get("brain_state"), dict) and raw["brain_state"]:
                        return str(cand), raw
                except Exception as exc:
                    logger.warning("Skipping unreadable brain backup %s: %s", cand, exc)
            return None

        found = await asyncio.to_thread(_find_latest_valid_sync)
        if not found:
            return None
        cand_path, payload = found
        res = await self.import_backup(payload)
        logger.info(
            "Auto-recovered AI Brain v%s from backup snapshot %s (%s profiles, %s lessons)",
            res.get("restored_version"),
            cand_path,
            res.get("profiles_restored"),
            res.get("lessons_restored"),
        )
        self._refresh_backup_metadata_sync()
        return await self.load_brain_state()

    async def run_maintenance_and_backup(self, now_dt: datetime | None = None) -> dict[str, Any]:
        """Run WAL checkpoint (TRUNCATE) + atomic daily rolling JSON snapshot off-loop keeping last 7 days."""
        import asyncio
        from app.utils.fast_json import dumps_bytes as fast_dumps_bytes

        sqlite_target = self._sqlite_path if (self._pool is None and self._sqlite_path) else ""
        if sqlite_target:
            await self.flush_pending_brain_state()
            await self._close_shared_sqlite()

            def _wal_ckpt_sync() -> None:
                t_path = Path(sqlite_target)
                enforce_data_volume_cap_sync(
                    t_path.parent,
                    brain_db=t_path,
                    edge_db=t_path.parent / "quantum_edge.db",
                )

            await asyncio.to_thread(_wal_ckpt_sync)

        snap = await self.export_backup()
        bdir = self._backup_dir()
        day_str = (now_dt or datetime.now(timezone.utc)).strftime("%Y%m%d")

        def _write_and_prune_sync() -> tuple[str, int]:
            bdir.mkdir(parents=True, exist_ok=True)
            target = bdir / f"brain_backup_{day_str}.json"
            tmp = bdir / f".tmp_{os.getpid()}_{uuid.uuid4().hex[:6]}_{day_str}.json"
            tmp.write_bytes(fast_dumps_bytes(snap))
            os.replace(tmp, target)
            existing = sorted(bdir.glob("brain_backup_*.json"), key=lambda p: p.name)
            # Small 500 MB volume: keep 1 compact backup; large volume: true 7-day rolling retention
            from app.core.volume_guard import BACKUPS_KEEP

            while len(existing) > BACKUPS_KEEP:
                oldest = existing.pop(0)
                try:
                    oldest.unlink(missing_ok=True)
                except Exception:
                    pass
            return str(target), len(existing)

        target_str, retained = await asyncio.to_thread(_write_and_prune_sync)
        self.last_backup_at = _now_iso()
        self.last_backup_path = target_str
        self.backups_retained = retained
        return {
            "ok": True,
            "backup_path": target_str,
            "backups_retained": self.backups_retained,
            "last_backup_at": self.last_backup_at,
        }

    async def migrate_sqlite_to_postgres_if_needed(self, sqlite_path: str | None = None) -> dict[str, Any]:
        """Idempotent zero-loss migration hook from local/volume SQLite WAL into PostgreSQL."""
        import asyncio

        if self._pool is None:
            return {"migrated": False, "reason": "no_postgres_pool"}

        src_path = Path(sqlite_path or self._effective_sqlite_path())
        if not src_path.exists():
            return {"migrated": False, "reason": "no_sqlite_file"}

        migration_key = f"sqlite_to_postgres_v1:{src_path.name}"
        async with self._pool.acquire() as pg:
            done = await pg.fetchrow("SELECT key FROM brain_migrations WHERE key = $1", migration_key)
            if done:
                return {"migrated": False, "reason": "already_migrated"}

        def _read_sqlite_migration_sync() -> dict[str, Any]:
            sconn = sqlite3.connect(str(src_path), timeout=10.0)
            sconn.row_factory = sqlite3.Row
            try:
                return {
                    "state_row": dict(sconn.execute("SELECT * FROM ai_brain_state WHERE id = 1").fetchone() or {}),
                    "prof_rows": [dict(r) for r in sconn.execute("SELECT * FROM pair_rule_profiles").fetchall()],
                    "lesson_rows": [dict(r) for r in sconn.execute("SELECT * FROM trade_lessons").fetchall()],
                    "shadow_rows": [dict(r) for r in sconn.execute("SELECT * FROM shadow_experiments").fetchall()],
                    "audit_rows": [dict(r) for r in sconn.execute("SELECT * FROM evolution_audit_log").fetchall()],
                }
            finally:
                sconn.close()

        try:
            dump = await asyncio.to_thread(_read_sqlite_migration_sync)
        except Exception as exc:
            return {"migrated": False, "reason": f"sqlite_read_error:{exc}"}

        state_row = dump["state_row"] or None
        prof_rows = dump["prof_rows"]
        lesson_rows = dump["lesson_rows"]
        shadow_rows = dump["shadow_rows"]
        audit_rows = dump["audit_rows"]

        async with self._pool.acquire() as pg:
            if state_row:
                await pg.execute(
                    """
                    INSERT INTO ai_brain_state
                        (id, brain_version, cumulative_profit_gain, total_lessons, active_champion_id, total_promotions, last_saved_at, payload_json)
                    VALUES (1, $1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (id) DO UPDATE SET
                        brain_version = GREATEST(ai_brain_state.brain_version, EXCLUDED.brain_version),
                        cumulative_profit_gain = GREATEST(ai_brain_state.cumulative_profit_gain, EXCLUDED.cumulative_profit_gain),
                        total_lessons = GREATEST(ai_brain_state.total_lessons, EXCLUDED.total_lessons),
                        active_champion_id = CASE
                            WHEN EXCLUDED.brain_version >= ai_brain_state.brain_version THEN EXCLUDED.active_champion_id
                            ELSE ai_brain_state.active_champion_id
                        END,
                        total_promotions = GREATEST(ai_brain_state.total_promotions, EXCLUDED.total_promotions),
                        last_saved_at = EXCLUDED.last_saved_at,
                        payload_json = CASE
                            WHEN EXCLUDED.brain_version >= ai_brain_state.brain_version THEN EXCLUDED.payload_json
                            ELSE ai_brain_state.payload_json
                        END
                    """,
                    int(state_row["brain_version"]),
                    float(state_row["cumulative_profit_gain"]),
                    int(state_row["total_lessons"]),
                    str(state_row["active_champion_id"]),
                    int(state_row["total_promotions"]),
                    str(state_row["last_saved_at"]),
                    str(state_row["payload_json"]),
                )

            for r in prof_rows:
                keys = set(r.keys())
                st_val = str(r["status"]) if "status" in keys and r["status"] else ("ACTIVE" if r["is_champion"] else "ARCHIVED_INVALID")
                await pg.execute(
                    """
                    INSERT INTO pair_rule_profiles (symbol, style, regime, version, is_champion, status, payload_json, updated_at)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                    ON CONFLICT (symbol, style, regime) DO UPDATE SET
                        version = GREATEST(pair_rule_profiles.version, EXCLUDED.version),
                        is_champion = EXCLUDED.is_champion,
                        status = EXCLUDED.status,
                        payload_json = EXCLUDED.payload_json,
                        updated_at = EXCLUDED.updated_at
                    """,
                    str(r["symbol"]),
                    str(r["style"]),
                    str(r["regime"]),
                    int(r["version"]),
                    int(r["is_champion"]),
                    st_val,
                    str(r["payload_json"]),
                    str(r["updated_at"]),
                )

            if lesson_rows:
                tuples = []
                for r in lesson_rows:
                    keys = set(r.keys())
                    raw_src = str(r["source"])
                    raw_ts = str(r["trade_source"]) if "trade_source" in keys else None
                    tuples.append(
                        (
                            str(r["id"]),
                            str(r["symbol"]),
                            str(r["style"]),
                            str(r["regime"]),
                            str(r["direction"]),
                            float(r["leverage"]),
                            float(r["pnl_r"]),
                            float(r["pnl_pct"]),
                            float(r["roe_pct"]),
                            float(r["mfe_r"]),
                            float(r["mae_r"]),
                            float(r["atr_ratio"]) if "atr_ratio" in keys and r["atr_ratio"] is not None else 1.0,
                            float(r["adx"]),
                            float(r["chop"]),
                            float(r["ewo"]),
                            float(r["rsi4"]),
                            float(r["vwap_dist"]),
                            float(r["relative_vol"]),
                            float(r["spread_ratio"]),
                            float(r["news_sentiment"]),
                            int(r["utc_hour"]),
                            float(r["htf_alignment"]),
                            int(r["outcome"]),
                            raw_src,
                            normalize_trade_source(raw_ts, raw_src),
                            str(r["created_at"]),
                        )
                    )
                await pg.executemany(
                    """
                    INSERT INTO trade_lessons (
                        id, symbol, style, regime, direction, leverage, pnl_r, pnl_pct, roe_pct,
                        mfe_r, mae_r, atr_ratio, adx, chop, ewo, rsi4, vwap_dist, relative_vol, spread_ratio,
                        news_sentiment, utc_hour, htf_alignment, outcome, source, trade_source, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,$26)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    tuples,
                )

            for r in shadow_rows:
                keys = set(r.keys())
                raw_ts = str(r["trade_source"]) if "trade_source" in keys else "SHADOW_LIVE"
                await pg.execute(
                    """
                    INSERT INTO shadow_experiments
                        (id, symbol, style, regime, champion_version, challenger_version, status, trade_source, payload_json, created_at, updated_at)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    str(r["id"]),
                    str(r["symbol"]),
                    str(r["style"]),
                    str(r["regime"]),
                    int(r["champion_version"]),
                    int(r["challenger_version"]),
                    str(r["status"]),
                    normalize_trade_source(raw_ts, "SHADOW_LIVE"),
                    str(r["payload_json"]),
                    str(r["created_at"]),
                    str(r["updated_at"]),
                )

            for r in audit_rows:
                await pg.execute(
                    """
                    INSERT INTO evolution_audit_log (id, brain_version, event_type, symbol, style, summary_tr, metrics_json, created_at)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    str(r["id"]),
                    int(r["brain_version"]),
                    str(r["event_type"]),
                    str(r["symbol"]),
                    str(r["style"]),
                    str(r["summary_tr"]),
                    str(r["metrics_json"]),
                    str(r["created_at"]),
                )

            details = {
                "brain_version": int(state_row["brain_version"]) if state_row else 1,
                "profiles": len(prof_rows),
                "lessons": len(lesson_rows),
                "shadows": len(shadow_rows),
                "audit_logs": len(audit_rows),
            }
            await pg.execute(
                """
                INSERT INTO brain_migrations (key, completed_at, details_json)
                VALUES ($1, $2, $3)
                ON CONFLICT (key) DO NOTHING
                """,
                migration_key,
                _now_iso(),
                fast_dumps_str(details),
            )
            return {"migrated": True, **details}

    # ------------------------------------------------------------------ Schema Migrations & Clean Re-Seed
    async def has_migration(self, key: str) -> bool:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow("SELECT key FROM brain_migrations WHERE key = $1", key)
                return row is not None
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT key FROM brain_migrations WHERE key = ?", (key,))
            return (await cur.fetchone()) is not None
        finally:
            await conn.close()

    async def mark_migration(self, key: str, details: dict[str, Any]) -> None:
        now_iso = _now_iso()
        d_json = fast_dumps_str(details)
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO brain_migrations (key, completed_at, details_json) VALUES ($1,$2,$3) ON CONFLICT (key) DO NOTHING",
                    key,
                    now_iso,
                    d_json,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                "INSERT OR IGNORE INTO brain_migrations (key, completed_at, details_json) VALUES (?, ?, ?)",
                (key, now_iso, d_json),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def ensure_sim_balance_100_migration(self) -> dict[str, Any]:
        """Idempotent one-time $100.00 simulation capital migration (`sim_balance_100_migrated_v1`).

        Purges legacy $100k/$1k PAPER/SIM demo rows and resets default paper balances to $100.00
        without touching real CCXT/XM_MT5 trades or Walk-Forward ML `trade_lessons`.
        """
        mig_key = "sim_balance_100_migrated_v1"
        if await self.has_migration(mig_key):
            return {"migrated": False, "reason": "already_migrated"}

        target_bal = float(getattr(settings, "default_sim_balance_usd", 100.0) or 100.0)
        purged_personal = 0
        purged_sim_signals = 0
        updated_accounts = 0

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                r_pt = await conn.execute("DELETE FROM personal_trades WHERE UPPER(broker) LIKE 'PAPER%'")
                r_ss = await conn.execute("DELETE FROM simulated_signal_trades")
                r_ac = await conn.execute(
                    """
                    UPDATE account_autonomy_profiles
                    SET budget_value = $1,
                        wallet_balance_usd = $1,
                        connection_message = 'Bağlı · Test Bakiye: $100.00'
                    WHERE UPPER(exchange) = 'PAPER'
                      AND (budget_value >= 1000.0 OR wallet_balance_usd >= 1000.0)
                    """,
                    target_bal,
                )
                try:
                    purged_personal = int(str(r_pt).split()[-1])
                except Exception:
                    purged_personal = 0
                try:
                    purged_sim_signals = int(str(r_ss).split()[-1])
                except Exception:
                    purged_sim_signals = 0
                try:
                    updated_accounts = int(str(r_ac).split()[-1])
                except Exception:
                    updated_accounts = 0
        else:
            conn = await self._sqlite_conn()
            try:
                c_pt = await conn.execute("DELETE FROM personal_trades WHERE UPPER(broker) LIKE 'PAPER%'")
                c_ss = await conn.execute("DELETE FROM simulated_signal_trades")
                c_ac = await conn.execute(
                    """
                    UPDATE account_autonomy_profiles
                    SET budget_value = ?,
                        wallet_balance_usd = ?,
                        connection_message = 'Bağlı · Test Bakiye: $100.00'
                    WHERE UPPER(exchange) = 'PAPER'
                      AND (budget_value >= 1000.0 OR wallet_balance_usd >= 1000.0)
                    """,
                    (target_bal, target_bal),
                )
                await conn.commit()
                purged_personal = max(0, int(c_pt.rowcount or 0))
                purged_sim_signals = max(0, int(c_ss.rowcount or 0))
                updated_accounts = max(0, int(c_ac.rowcount or 0))
            finally:
                await conn.close()

        saved_cfg = await self.load_personal_config()
        updated_personal_cfg = False
        if isinstance(saved_cfg, dict):
            old_b = float(saved_cfg.get("order_budget_usd") or 0.0)
            old_p = float(saved_cfg.get("paper_starting_balance_usd") or 0.0)
            if old_b in (0.0, 1000.0, 1500.0, 10000.0, 100000.0) or old_p in (0.0, 1000.0, 1500.0, 10000.0, 100000.0):
                saved_cfg["order_budget_usd"] = target_bal
                saved_cfg["paper_starting_balance_usd"] = target_bal
                await self.save_personal_config(saved_cfg)
                updated_personal_cfg = True

        details = {
            "target_balance_usd": target_bal,
            "purged_personal_paper_trades": purged_personal,
            "purged_simulated_signal_trades": purged_sim_signals,
            "updated_paper_accounts": updated_accounts,
            "updated_personal_config": updated_personal_cfg,
        }
        await self.mark_migration(mig_key, details)
        return {"migrated": True, **details}

    async def ensure_strict_test_isolation_migration(self) -> dict[str, Any]:
        """Idempotent 3-Workspace Isolation migration (`strict_test_isolation_v1`).

        Moves all `PAPER` / `SIM` accounts out of `PRO` & `PERSONAL` into `scope = 'TEST'`,
        and moves all `PAPER` / `SIM` rows out of `personal_trades` into `test_workspace_trades`
        without touching real `CCXT` / `XM_MT5` broker records.
        """
        mig_key = "strict_test_isolation_v1"
        if await self.has_migration(mig_key):
            return {"migrated": False, "reason": "already_migrated"}

        moved_accounts = 0
        moved_personal_paper = 0

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                r_acc = await conn.execute(
                    """
                    UPDATE account_autonomy_profiles
                    SET scope = 'TEST'
                    WHERE UPPER(exchange) = 'PAPER' AND scope IN ('PRO', 'PERSONAL')
                    """
                )
                await conn.execute(
                    """
                    INSERT INTO test_workspace_trades (
                        id, symbol, direction, broker, execution_mode, strategy_source,
                        quantity, entry_price, current_price, stop_loss, tp1, tp2,
                        leverage, margin_used, unrealized_pnl, realized_pnl, roe_pct,
                        status, close_reason, opened_at, closed_at,
                        initial_quantity, initial_stop_loss, tp1_hit, breakeven_armed,
                        best_price, notional_size, fee_usd, lot_size, contract_size, liquidation_price
                    )
                    SELECT
                        id, symbol, direction, 'TEST_SIM', 'TEST', 'MIGRATED_PERSONAL',
                        quantity, entry_price, current_price, stop_loss, tp1, tp2,
                        leverage, margin_used, unrealized_pnl, realized_pnl, roe_pct,
                        status, close_reason, opened_at, closed_at,
                        initial_quantity, initial_stop_loss, tp1_hit, breakeven_armed,
                        best_price, notional_size, fee_usd, lot_size, contract_size, liquidation_price
                    FROM personal_trades
                    WHERE UPPER(broker) LIKE 'PAPER%' OR UPPER(broker) LIKE 'SIM%' OR UPPER(execution_mode) = 'PAPER'
                    ON CONFLICT (id) DO NOTHING
                    """
                )
                r_del = await conn.execute(
                    "DELETE FROM personal_trades WHERE UPPER(broker) LIKE 'PAPER%' OR UPPER(broker) LIKE 'SIM%' OR UPPER(execution_mode) = 'PAPER'"
                )
                try:
                    moved_accounts = int(str(r_acc).split()[-1])
                    moved_personal_paper = int(str(r_del).split()[-1])
                except Exception:
                    pass
        else:
            conn = await self._sqlite_conn()
            try:
                c_acc = await conn.execute(
                    """
                    UPDATE account_autonomy_profiles
                    SET scope = 'TEST'
                    WHERE UPPER(exchange) = 'PAPER' AND scope IN ('PRO', 'PERSONAL')
                    """
                )
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO test_workspace_trades (
                        id, symbol, direction, broker, execution_mode, strategy_source,
                        quantity, entry_price, current_price, stop_loss, tp1, tp2,
                        leverage, margin_used, unrealized_pnl, realized_pnl, roe_pct,
                        status, close_reason, opened_at, closed_at,
                        initial_quantity, initial_stop_loss, tp1_hit, breakeven_armed,
                        best_price, notional_size, fee_usd, lot_size, contract_size, liquidation_price
                    )
                    SELECT
                        id, symbol, direction, 'TEST_SIM', 'TEST', 'MIGRATED_PERSONAL',
                        quantity, entry_price, current_price, stop_loss, tp1, tp2,
                        leverage, margin_used, unrealized_pnl, realized_pnl, roe_pct,
                        status, close_reason, opened_at, closed_at,
                        initial_quantity, initial_stop_loss, tp1_hit, breakeven_armed,
                        best_price, notional_size, fee_usd, lot_size, contract_size, liquidation_price
                    FROM personal_trades
                    WHERE UPPER(broker) LIKE 'PAPER%' OR UPPER(broker) LIKE 'SIM%' OR UPPER(execution_mode) = 'PAPER'
                    """
                )
                c_del = await conn.execute(
                    "DELETE FROM personal_trades WHERE UPPER(broker) LIKE 'PAPER%' OR UPPER(broker) LIKE 'SIM%' OR UPPER(execution_mode) = 'PAPER'"
                )
                await conn.commit()
                moved_accounts = max(0, int(c_acc.rowcount or 0))
                moved_personal_paper = max(0, int(c_del.rowcount or 0))
            finally:
                await conn.close()

        details = {
            "moved_paper_accounts_to_test": moved_accounts,
            "moved_personal_paper_trades_to_test": moved_personal_paper,
        }
        await self.mark_migration(mig_key, details)
        return {"migrated": True, **details}

    async def purge_legacy_corrupt_seeds(self) -> int:
        """Delete ALL legacy REAL_CANDLE_SEED and corrupt HISTORICAL_REPLAY rows without touching PAPER_LIVE_FORWARD or REAL_LIVE."""
        cond = (
            "trade_source = 'HISTORICAL_REPLAY' AND ("
            "UPPER(source) = 'REAL_CANDLE_SEED' "
            "OR leverage > 5.0 "
            "OR ABS(spread_ratio - 0.35) < 1e-6 "
            "OR (ABS(pnl_r - pnl_pct) < 1e-6 AND ABS(pnl_r) > 1e-6) "
            "OR (UPPER(direction) = 'BUY' AND rsi4 > 78.0) "
            "OR (UPPER(direction) = 'SELL' AND rsi4 < 22.0))"
        )
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                res = await conn.execute(f"DELETE FROM trade_lessons WHERE {cond}")
                try:
                    return int(str(res).split()[-1])
                except Exception:
                    return 0
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(f"DELETE FROM trade_lessons WHERE {cond}")
            await conn.commit()
            return max(0, int(cur.rowcount or 0))
        finally:
            await conn.close()

    async def sanitize_forward_and_outlier_lessons(self) -> dict[str, int]:
        """Retag SIM_* sandbox lessons as SHADOW_LIVE and purge physically impossible pnl_r/roe_pct outliers."""
        retag_sql = (
            "UPDATE trade_lessons SET trade_source = 'SHADOW_LIVE' "
            "WHERE (UPPER(source) IN ('SIM_TRIAL', 'SIM_MANUAL', 'TRIAL') OR id LIKE 'sim-%') "
            "AND trade_source != 'SHADOW_LIVE'"
        )
        outlier_sql = "DELETE FROM trade_lessons WHERE ABS(pnl_r) > 10.0 OR ABS(roe_pct) > 500.0"
        retagged = 0
        deleted = 0
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                r1 = await conn.execute(retag_sql)
                r2 = await conn.execute(outlier_sql)
                try:
                    retagged = int(str(r1).split()[-1])
                except Exception:
                    retagged = 0
                try:
                    deleted = int(str(r2).split()[-1])
                except Exception:
                    deleted = 0
            return {"retagged_sim": max(0, retagged), "deleted_outliers": max(0, deleted)}

        conn = await self._sqlite_conn()
        try:
            c1 = await conn.execute(retag_sql)
            c2 = await conn.execute(outlier_sql)
            await conn.commit()
            retagged = max(0, int(c1.rowcount or 0))
            deleted = max(0, int(c2.rowcount or 0))
        finally:
            await conn.close()
        return {"retagged_sim": retagged, "deleted_outliers": deleted}

    async def purge_pre_schema_shadow_experiments(self) -> int:
        """Delete stale pre-schema shadow tests (candidate trailing_atr_mult < 2.0)."""
        rows = await self.load_shadow_experiments(limit=200)
        stale_ids: list[str] = []
        for exp in rows:
            cand = exp.get("candidate_profile") or {}
            try:
                t_mult = float(cand.get("trailing_atr_mult", 2.2))
            except (TypeError, ValueError):
                t_mult = 2.2
            if t_mult < 2.0:
                stale_ids.append(str(exp["id"]))
        if not stale_ids:
            return 0
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute("DELETE FROM shadow_experiments WHERE id = ANY($1::text[])", stale_ids)
            return len(stale_ids)
        conn = await self._sqlite_conn()
        try:
            placeholders = ",".join("?" for _ in stale_ids)
            await conn.execute(f"DELETE FROM shadow_experiments WHERE id IN ({placeholders})", tuple(stale_ids))
            await conn.commit()
        finally:
            await conn.close()
        return len(stale_ids)

    async def get_clean_wf_style_stats(self) -> tuple[int, int]:
        sql = "SELECT COUNT(*) AS cnt, COUNT(DISTINCT style) AS styles FROM trade_lessons WHERE source = 'CLEAN_WF_REPLAY'"
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow(sql)
                return (int(row["cnt"] or 0), int(row["styles"] or 0)) if row else (0, 0)
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(sql)
            row = await cur.fetchone()
            return (int(row["cnt"] or 0), int(row["styles"] or 0)) if row else (0, 0)
        finally:
            await conn.close()

    async def delete_clean_wf_replay_seeds(self) -> int:
        sql = "DELETE FROM trade_lessons WHERE source = 'CLEAN_WF_REPLAY'"
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                res = await conn.execute(sql)
                try:
                    return int(str(res).split()[-1])
                except Exception:
                    return 0
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(sql)
            await conn.commit()
            return max(0, int(cur.rowcount or 0))
        finally:
            await conn.close()

    # ------------------------------------------------------------------ Isolated Personal Workspace (/ozel)
    async def load_personal_config(self) -> dict[str, Any] | None:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow("SELECT payload_json FROM personal_workspace_config WHERE id = 1")
                return json.loads(row["payload_json"]) if row else None
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT payload_json FROM personal_workspace_config WHERE id = 1")
            row = await cur.fetchone()
            return json.loads(row["payload_json"]) if row else None
        finally:
            await conn.close()

    async def save_personal_config(self, cfg: dict[str, Any]) -> None:
        now_iso = _now_iso()
        p_json = fast_dumps_str(cfg)
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO personal_workspace_config (id, payload_json, updated_at)
                    VALUES (1, $1, $2)
                    ON CONFLICT (id) DO UPDATE SET payload_json = EXCLUDED.payload_json, updated_at = EXCLUDED.updated_at
                    """,
                    p_json,
                    now_iso,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                INSERT INTO personal_workspace_config (id, payload_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET payload_json = excluded.payload_json, updated_at = excluded.updated_at
                """,
                (p_json, now_iso),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def upsert_personal_chart_signals(self, rows: list[dict[str, Any]]) -> None:
        """Persist permanent chart Buy/Sell markers (INSERT OR IGNORE â€” never purges past signals)."""
        if not rows:
            return
        now_iso = _now_iso()
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO personal_chart_signals
                        (id, symbol, timeframe, direction, trigger_time, entry_price, sl_price, tp1_price, tp2_price, status, outcome_r, source, confidence_pct, created_at)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                    ON CONFLICT (symbol, timeframe, trigger_time, direction) DO NOTHING
                    """,
                    [
                        (
                            str(r["id"]),
                            str(r["symbol"]),
                            str(r["timeframe"]),
                            str(r["direction"]),
                            int(r["trigger_time"]),
                            float(r["entry_price"]),
                            float(r["sl_price"]),
                            float(r["tp1_price"]),
                            float(r["tp2_price"]),
                            str(r.get("status", "ACTIVE")),
                            float(r.get("outcome_r", 0.0)),
                            str(r.get("source", "LIVE")),
                            int(r.get("confidence_pct", 0) or 0),
                            str(r.get("created_at") or now_iso),
                        )
                        for r in rows
                    ],
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.executemany(
                """
                INSERT OR IGNORE INTO personal_chart_signals
                    (id, symbol, timeframe, direction, trigger_time, entry_price, sl_price, tp1_price, tp2_price, status, outcome_r, source, confidence_pct, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(r["id"]),
                        str(r["symbol"]),
                        str(r["timeframe"]),
                        str(r["direction"]),
                        int(r["trigger_time"]),
                        float(r["entry_price"]),
                        float(r["sl_price"]),
                        float(r["tp1_price"]),
                        float(r["tp2_price"]),
                        str(r.get("status", "ACTIVE")),
                        float(r.get("outcome_r", 0.0)),
                        str(r.get("source", "LIVE")),
                        int(r.get("confidence_pct", 0) or 0),
                        str(r.get("created_at") or now_iso),
                    )
                    for r in rows
                ],
            )
            await conn.commit()
        finally:
            await conn.close()

    async def delete_personal_chart_signals_by_ids(self, sig_ids: list[str]) -> int:
        if not sig_ids:
            return 0
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute("DELETE FROM personal_chart_signals WHERE id = ANY($1::text[])", sig_ids)
                return len(sig_ids)
        conn = await self._sqlite_conn()
        try:
            placeholders = ",".join("?" for _ in sig_ids)
            cur = await conn.execute(
                f"DELETE FROM personal_chart_signals WHERE id IN ({placeholders})",
                tuple(sig_ids),
            )
            await conn.commit()
            return max(0, int(cur.rowcount or 0))
        finally:
            await conn.close()

    async def update_personal_signal_outcome(self, sig_id: str, status: str, outcome_r: float) -> None:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    "UPDATE personal_chart_signals SET status = $1, outcome_r = $2 WHERE id = $3",
                    str(status),
                    float(outcome_r),
                    str(sig_id),
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                "UPDATE personal_chart_signals SET status = ?, outcome_r = ? WHERE id = ?",
                (str(status), float(outcome_r), str(sig_id)),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def load_personal_chart_signals(self, symbol: str, timeframe: str, limit: int = 500) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT * FROM personal_chart_signals
                    WHERE symbol = $1 AND timeframe = $2
                    ORDER BY trigger_time ASC LIMIT $3
                    """,
                    symbol,
                    timeframe,
                    int(limit),
                )
                return [dict(r) for r in rows]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                """
                SELECT * FROM personal_chart_signals
                WHERE symbol = ? AND timeframe = ?
                ORDER BY trigger_time ASC LIMIT ?
                """,
                (symbol, timeframe, int(limit)),
            )
            rows = await cur.fetchall()
            return [dict(r) for r in rows]
        finally:
            await conn.close()

    async def save_personal_test_run(self, run: dict[str, Any]) -> None:
        rid = str(run["id"])
        syms_json = fast_dumps_str(run.get("symbols", []))
        tf = str(run.get("timeframe", "15m"))
        p_json = fast_dumps_str(run)
        created = str(run.get("created_at") or _now_iso())
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO personal_test_runs (id, symbols_json, timeframe, payload_json, created_at)
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (id) DO UPDATE SET payload_json = EXCLUDED.payload_json
                    """,
                    rid,
                    syms_json,
                    tf,
                    p_json,
                    created,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                INSERT OR REPLACE INTO personal_test_runs (id, symbols_json, timeframe, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (rid, syms_json, tf, p_json, created),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def load_latest_personal_test_run(self) -> dict[str, Any] | None:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow("SELECT payload_json FROM personal_test_runs ORDER BY created_at DESC LIMIT 1")
                return json.loads(row["payload_json"]) if row else None
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT payload_json FROM personal_test_runs ORDER BY created_at DESC LIMIT 1")
            row = await cur.fetchone()
            return json.loads(row["payload_json"]) if row else None
        finally:
            await conn.close()

    async def insert_personal_trade(self, t: dict[str, Any]) -> None:
        vals = (
            str(t["id"]),
            str(t["symbol"]),
            str(t["direction"]),
            str(t["broker"]),
            str(t["execution_mode"]),
            float(t["quantity"]),
            float(t["entry_price"]),
            float(t["current_price"]),
            float(t["stop_loss"]),
            float(t["tp1"]),
            float(t["tp2"]),
            float(t.get("leverage", 3.0)),
            float(t.get("margin_used", 0.0)),
            float(t.get("unrealized_pnl", 0.0)),
            float(t.get("realized_pnl", 0.0)),
            float(t.get("roe_pct", 0.0)),
            str(t.get("status", "OPEN")),
            t.get("close_reason"),
            str(t.get("opened_at") or _now_iso()),
            t.get("closed_at"),
            float(t.get("initial_quantity") or t["quantity"]),
            float(t.get("initial_stop_loss") or t["stop_loss"]),
            1 if t.get("tp1_hit") else 0,
            1 if t.get("breakeven_armed") else 0,
            float(t.get("best_price") or t["entry_price"]),
            float(t.get("notional_size", 0.0) or 0.0),
            float(t.get("fee_usd", 0.0) or 0.0),
            float(t.get("lot_size") or t["quantity"]),
            float(t.get("contract_size") or 1.0),
            float(t.get("liquidation_price") or 0.0),
        )
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO personal_trades
                        (id, symbol, direction, broker, execution_mode, quantity, entry_price, current_price,
                         stop_loss, tp1, tp2, leverage, margin_used, unrealized_pnl, realized_pnl, roe_pct,
                         status, close_reason, opened_at, closed_at,
                         initial_quantity, initial_stop_loss, tp1_hit, breakeven_armed, best_price,
                         notional_size, fee_usd, lot_size, contract_size, liquidation_price)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,$26,$27,$28,$29,$30)
                    """,
                    *vals,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                INSERT INTO personal_trades
                    (id, symbol, direction, broker, execution_mode, quantity, entry_price, current_price,
                     stop_loss, tp1, tp2, leverage, margin_used, unrealized_pnl, realized_pnl, roe_pct,
                     status, close_reason, opened_at, closed_at,
                     initial_quantity, initial_stop_loss, tp1_hit, breakeven_armed, best_price,
                     notional_size, fee_usd, lot_size, contract_size, liquidation_price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                vals,
            )
            await conn.commit()
        finally:
            await conn.close()

    @staticmethod
    def _personal_trade_update_vals(t: dict[str, Any]) -> tuple[Any, ...]:
        return (
            float(t["current_price"]),
            float(t["unrealized_pnl"]),
            float(t["realized_pnl"]),
            float(t["roe_pct"]),
            str(t["status"]),
            t.get("close_reason"),
            t.get("closed_at"),
            float(t["quantity"]),
            float(t["stop_loss"]),
            float(t.get("initial_quantity") or t["quantity"]),
            float(t.get("initial_stop_loss") or t["stop_loss"]),
            1 if t.get("tp1_hit") else 0,
            1 if t.get("breakeven_armed") else 0,
            float(t.get("best_price") or t.get("entry_price") or t["current_price"]),
            float(t.get("notional_size", 0.0) or 0.0),
            float(t.get("fee_usd", 0.0) or 0.0),
            float(t.get("margin_used", 0.0) or 0.0),
            str(t["id"]),
        )

    async def update_personal_trade(self, t: dict[str, Any]) -> None:
        vals = self._personal_trade_update_vals(t)
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE personal_trades
                    SET current_price=$1, unrealized_pnl=$2, realized_pnl=$3, roe_pct=$4,
                        status=$5, close_reason=$6, closed_at=$7, quantity=$8, stop_loss=$9,
                        initial_quantity=$10, initial_stop_loss=$11, tp1_hit=$12, breakeven_armed=$13,
                        best_price=$14, notional_size=$15, fee_usd=$16, margin_used=$17
                    WHERE id=$18
                    """,
                    *vals,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                UPDATE personal_trades
                SET current_price=?, unrealized_pnl=?, realized_pnl=?, roe_pct=?,
                    status=?, close_reason=?, closed_at=?, quantity=?, stop_loss=?,
                    initial_quantity=?, initial_stop_loss=?, tp1_hit=?, breakeven_armed=?,
                    best_price=?, notional_size=?, fee_usd=?, margin_used=?
                WHERE id=?
                """,
                vals,
            )
            await conn.commit()
        finally:
            await conn.close()

    async def reset_personal_paper_trades(self) -> int:
        sql = "DELETE FROM personal_trades WHERE UPPER(broker) LIKE 'PAPER%' OR UPPER(execution_mode) = 'PAPER'"
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                res = await conn.execute(sql)
                try:
                    return int(str(res).split()[-1])
                except Exception:
                    return 0
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(sql)
            await conn.commit()
            return max(0, int(cur.rowcount or 0))
        finally:
            await conn.close()

    @staticmethod
    def _normalize_personal_trade_row(row: dict[str, Any]) -> dict[str, Any]:
        qty = float(row.get("quantity") or 0.0)
        init_qty = float(row.get("initial_quantity") or 0.0) or qty
        entry = float(row.get("entry_price") or 0.0)
        cur_px = float(row.get("current_price") or entry)
        lev = max(1.0, float(row.get("leverage") or 1.0))
        notional = float(row.get("notional_size") or 0.0)
        margin = float(row.get("margin_used") or 0.0)
        if notional <= 0.0 and margin > 0.0:
            notional = round(margin * lev, 2)
        if margin <= 0.0 and notional > 0.0:
            margin = round(notional / lev, 2)
        pnl_ref = float(row.get("realized_pnl") or 0.0) if row.get("status") == "CLOSED" else float(row.get("unrealized_pnl") or 0.0)
        if margin > 0.0:
            row["roe_pct"] = round((pnl_ref / margin) * 100.0, 2)
        row["initial_quantity"] = init_qty
        row["initial_stop_loss"] = float(row.get("initial_stop_loss") or 0.0) or float(row.get("stop_loss") or 0.0)
        row["best_price"] = float(row.get("best_price") or 0.0) or entry
        row["notional_size"] = round(notional, 2)
        row["margin_used"] = round(margin, 2)
        row["fee_usd"] = round(float(row.get("fee_usd") or 0.0), 2)
        row["exit_price"] = cur_px if row.get("status") == "CLOSED" else None
        row["tp1_hit"] = bool(row.get("tp1_hit") or False)
        row["breakeven_armed"] = bool(row.get("breakeven_armed") or False)
        if "entry_context_json" in row:
            raw_ec = row.get("entry_context_json") or "{}"
            try:
                row["entry_context"] = json.loads(raw_ec) if isinstance(raw_ec, str) else dict(raw_ec)
            except Exception:
                row["entry_context"] = {}
            row["initial_risk_usd"] = round(float(row.get("initial_risk_usd") or 0.0), 4)
            row["mfe_r"] = round(float(row.get("mfe_r") or 0.0), 4)
            row["mae_r"] = round(float(row.get("mae_r") or 0.0), 4)
            row["giveback_r"] = round(float(row.get("giveback_r") or 0.0), 4)
            row["hold_seconds"] = round(float(row.get("hold_seconds") or 0.0), 1)
            row["brain_trained"] = bool(row.get("brain_trained") or False)
            row["ai_lesson_tr"] = str(row.get("ai_lesson_tr") or "")
            row["pathology"] = str(row.get("pathology") or "")
            row["lesson_id"] = str(row.get("lesson_id") or "")
            row["sl_tightened_half"] = bool(row.get("sl_tightened_half") or False)
        return row

    async def load_personal_trades(self, status: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                if status:
                    rows = await conn.fetch(
                        "SELECT * FROM personal_trades WHERE status=$1 ORDER BY opened_at DESC LIMIT $2",
                        status,
                        int(limit),
                    )
                else:
                    rows = await conn.fetch("SELECT * FROM personal_trades ORDER BY opened_at DESC LIMIT $1", int(limit))
                return [self._normalize_personal_trade_row(dict(r)) for r in rows]
        conn = await self._sqlite_conn()
        try:
            if status:
                cur = await conn.execute(
                    "SELECT * FROM personal_trades WHERE status=? ORDER BY opened_at DESC LIMIT ?",
                    (status, int(limit)),
                )
            else:
                cur = await conn.execute("SELECT * FROM personal_trades ORDER BY opened_at DESC LIMIT ?", (int(limit),))
            rows = await cur.fetchall()
            return [self._normalize_personal_trade_row(dict(r)) for r in rows]
        finally:
            await conn.close()

    # ------------------------------------------------------------------
    # Isolated Test & Simulation Workspace (`/test`) Persistence
    # ------------------------------------------------------------------
    async def load_test_workspace_config(self) -> dict[str, Any] | None:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow("SELECT payload_json FROM test_workspace_config WHERE id = 1")
                return json.loads(row["payload_json"]) if row else None
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT payload_json FROM test_workspace_config WHERE id = 1")
            row = await cur.fetchone()
            return json.loads(row["payload_json"]) if row else None
        finally:
            await conn.close()

    async def save_test_workspace_config(self, cfg: dict[str, Any]) -> None:
        now_iso = _now_iso()
        p_json = fast_dumps_str(cfg)
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO test_workspace_config (id, payload_json, updated_at)
                    VALUES (1, $1, $2)
                    ON CONFLICT (id) DO UPDATE SET payload_json = EXCLUDED.payload_json, updated_at = EXCLUDED.updated_at
                    """,
                    p_json,
                    now_iso,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                INSERT INTO test_workspace_config (id, payload_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET payload_json = excluded.payload_json, updated_at = excluded.updated_at
                """,
                (p_json, now_iso),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def insert_test_workspace_trade(self, t: dict[str, Any]) -> None:
        ec_raw = t.get("entry_context_json")
        if ec_raw is None and isinstance(t.get("entry_context"), dict):
            ec_raw = fast_dumps_str(t["entry_context"])
        ec_str = str(ec_raw or "{}")
        vals = (
            str(t["id"]),
            str(t["symbol"]),
            str(t["direction"]),
            str(t.get("broker", "TEST_SIM")),
            str(t.get("execution_mode", "TEST")),
            str(t.get("strategy_source", "MANUAL")),
            float(t["quantity"]),
            float(t["entry_price"]),
            float(t["current_price"]),
            float(t["stop_loss"]),
            float(t["tp1"]),
            float(t["tp2"]),
            float(t.get("leverage", 3.0)),
            str(t.get("broker_leverage_ratio", "")),
            float(t.get("margin_used", 0.0)),
            float(t.get("unrealized_pnl", 0.0)),
            float(t.get("realized_pnl", 0.0)),
            float(t.get("roe_pct", 0.0)),
            str(t.get("status", "OPEN")),
            t.get("close_reason"),
            str(t.get("opened_at") or _now_iso()),
            t.get("closed_at"),
            float(t.get("initial_quantity") or t["quantity"]),
            float(t.get("initial_stop_loss") or t["stop_loss"]),
            1 if t.get("tp1_hit") else 0,
            1 if t.get("breakeven_armed") else 0,
            float(t.get("best_price") or t["entry_price"]),
            float(t.get("notional_size", 0.0) or 0.0),
            float(t.get("fee_usd", 0.0) or 0.0),
            float(t.get("lot_size") or t["quantity"]),
            float(t.get("contract_size") or 1.0),
            float(t.get("liquidation_price") or 0.0),
            ec_str,
            float(t.get("initial_risk_usd") or 0.0),
            float(t.get("mfe_r") or 0.0),
            float(t.get("mae_r") or 0.0),
            float(t.get("giveback_r") or 0.0),
            float(t.get("hold_seconds") or 0.0),
            1 if t.get("brain_trained") else 0,
            str(t.get("ai_lesson_tr") or ""),
            str(t.get("pathology") or ""),
            str(t.get("lesson_id") or ""),
            1 if t.get("sl_tightened_half") else 0,
        )
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO test_workspace_trades
                        (id, symbol, direction, broker, execution_mode, strategy_source, quantity, entry_price, current_price,
                         stop_loss, tp1, tp2, leverage, broker_leverage_ratio, margin_used, unrealized_pnl, realized_pnl, roe_pct,
                         status, close_reason, opened_at, closed_at,
                         initial_quantity, initial_stop_loss, tp1_hit, breakeven_armed, best_price,
                         notional_size, fee_usd, lot_size, contract_size, liquidation_price,
                         entry_context_json, initial_risk_usd, mfe_r, mae_r, giveback_r, hold_seconds,
                         brain_trained, ai_lesson_tr, pathology, lesson_id, sl_tightened_half)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,$26,$27,$28,$29,$30,$31,$32,$33,$34,$35,$36,$37,$38,$39,$40,$41,$42,$43)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    *vals,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                INSERT OR IGNORE INTO test_workspace_trades
                    (id, symbol, direction, broker, execution_mode, strategy_source, quantity, entry_price, current_price,
                     stop_loss, tp1, tp2, leverage, broker_leverage_ratio, margin_used, unrealized_pnl, realized_pnl, roe_pct,
                     status, close_reason, opened_at, closed_at,
                     initial_quantity, initial_stop_loss, tp1_hit, breakeven_armed, best_price,
                     notional_size, fee_usd, lot_size, contract_size, liquidation_price,
                     entry_context_json, initial_risk_usd, mfe_r, mae_r, giveback_r, hold_seconds,
                     brain_trained, ai_lesson_tr, pathology, lesson_id, sl_tightened_half)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                vals,
            )
            await conn.commit()
        finally:
            await conn.close()

    async def update_test_workspace_trade(self, t: dict[str, Any]) -> None:
        base_vals = self._personal_trade_update_vals(t)
        extra_vals = (
            float(t.get("mfe_r") or 0.0),
            float(t.get("mae_r") or 0.0),
            float(t.get("giveback_r") or 0.0),
            float(t.get("hold_seconds") or 0.0),
            1 if t.get("brain_trained") else 0,
            str(t.get("ai_lesson_tr") or ""),
            str(t.get("pathology") or ""),
            str(t.get("lesson_id") or ""),
            1 if t.get("sl_tightened_half") else 0,
        )
        # base_vals has id as element 17 (last element); put extra_vals before id
        vals = (*base_vals[:-1], *extra_vals, base_vals[-1])
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE test_workspace_trades
                    SET current_price=$1, unrealized_pnl=$2, realized_pnl=$3, roe_pct=$4,
                        status=$5, close_reason=$6, closed_at=$7, quantity=$8, stop_loss=$9,
                        initial_quantity=$10, initial_stop_loss=$11, tp1_hit=$12, breakeven_armed=$13,
                        best_price=$14, notional_size=$15, fee_usd=$16, margin_used=$17,
                        mfe_r=$18, mae_r=$19, giveback_r=$20, hold_seconds=$21,
                        brain_trained=$22, ai_lesson_tr=$23, pathology=$24, lesson_id=$25, sl_tightened_half=$26
                    WHERE id=$27
                    """,
                    *vals,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                UPDATE test_workspace_trades
                SET current_price=?, unrealized_pnl=?, realized_pnl=?, roe_pct=?,
                    status=?, close_reason=?, closed_at=?, quantity=?, stop_loss=?,
                    initial_quantity=?, initial_stop_loss=?, tp1_hit=?, breakeven_armed=?,
                    best_price=?, notional_size=?, fee_usd=?, margin_used=?,
                    mfe_r=?, mae_r=?, giveback_r=?, hold_seconds=?,
                    brain_trained=?, ai_lesson_tr=?, pathology=?, lesson_id=?, sl_tightened_half=?
                WHERE id=?
                """,
                vals,
            )
            await conn.commit()
        finally:
            await conn.close()

    async def insert_ml_training_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        sid = str(sample.get("id") or f"mls-{uuid.uuid4().hex[:12]}")
        trade_id = str(sample.get("trade_id") or "")
        sym = str(sample.get("symbol") or "")
        st = str(sample.get("style") or "INTRADAY").upper()
        reg = str(sample.get("regime") or "LOW_VOL")
        src = str(sample.get("strategy_source") or "MANUAL")
        raw_feats = sample.get("features") if isinstance(sample.get("features"), dict) else {}
        nan_deriv_keys = {"oi_delta_pct", "funding_crowding_z"}
        feats = {
            str(k): (
                round(float(v), 6)
                if isinstance(v, (int, float)) and math.isfinite(float(v))
                else (None if str(k) in nan_deriv_keys else (v if isinstance(v, str) else 0.0))
            )
            for k, v in raw_feats.items()
        }
        feats_json = str(sample.get("features_json") or fast_dumps_str(feats))
        win_target = 1 if int(sample.get("win_target", 0)) > 0 else 0
        realized_r = round(float(sample.get("realized_r") or 0.0), 4)
        sample_weight = round(max(0.1, min(2.0, float(sample.get("sample_weight") or 1.0))), 4)
        created_at = str(sample.get("created_at") or _now_iso())

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO ml_training_samples (
                        id, trade_id, symbol, style, regime, strategy_source,
                        features_json, win_target, realized_r, sample_weight, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                    ON CONFLICT (id) DO UPDATE SET
                        realized_r=EXCLUDED.realized_r,
                        sample_weight=EXCLUDED.sample_weight,
                        features_json=EXCLUDED.features_json
                    """,
                    sid,
                    trade_id,
                    sym,
                    st,
                    reg,
                    src,
                    feats_json,
                    win_target,
                    realized_r,
                    sample_weight,
                    created_at,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO ml_training_samples (
                        id, trade_id, symbol, style, regime, strategy_source,
                        features_json, win_target, realized_r, sample_weight, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sid, trade_id, sym, st, reg, src, feats_json, win_target, realized_r, sample_weight, created_at),
                )
                await conn.commit()
            finally:
                await conn.close()
        return {
            "id": sid,
            "trade_id": trade_id,
            "symbol": sym,
            "style": st,
            "regime": reg,
            "strategy_source": src,
            "features": feats or json.loads(feats_json),
            "win_target": win_target,
            "realized_r": realized_r,
            "sample_weight": sample_weight,
            "created_at": created_at,
        }

    async def insert_ml_training_samples_batch(self, samples: list[dict[str, Any]]) -> int:
        if not samples:
            return 0
        now = _now_iso()
        tuples: list[tuple[Any, ...]] = []
        for sample in samples:
            sid = str(sample.get("id") or f"mls-{uuid.uuid4().hex[:12]}")
            trade_id = str(sample.get("trade_id") or sid)
            sym = str(sample.get("symbol") or "XAUUSD")
            st = str(sample.get("style") or "INTRADAY").upper()
            reg = str(sample.get("regime") or "LOW_VOL")
            src = str(sample.get("strategy_source") or "HISTORICAL_REPLAY")
            feats = sample.get("features") if isinstance(sample.get("features"), dict) else {}
            nan_deriv_keys = {"oi_delta_pct", "funding_crowding_z"}
            clean_feats = {
                str(k): (
                    round(float(v), 6)
                    if isinstance(v, (int, float)) and math.isfinite(float(v))
                    else (None if str(k) in nan_deriv_keys else (v if isinstance(v, str) else 0.0))
                )
                for k, v in feats.items()
            }
            feats_json = str(sample.get("features_json") or fast_dumps_str(clean_feats))
            win_target = 1 if int(sample.get("win_target", 0)) > 0 else 0
            real_r_raw = float(sample.get("realized_r") or 0.0)
            realized_r = round(real_r_raw if math.isfinite(real_r_raw) else 0.0, 4)
            sw_raw = float(sample.get("sample_weight") or 1.0)
            sample_weight = round(max(0.05, min(2.0, sw_raw if math.isfinite(sw_raw) else 1.0)), 4)
            created_at = str(sample.get("created_at") or now)
            tuples.append(
                (sid, trade_id, sym, st, reg, src, feats_json, win_target, realized_r, sample_weight, created_at)
            )

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO ml_training_samples (
                        id, trade_id, symbol, style, regime, strategy_source,
                        features_json, win_target, realized_r, sample_weight, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                    ON CONFLICT (id) DO UPDATE SET
                        realized_r=EXCLUDED.realized_r,
                        sample_weight=EXCLUDED.sample_weight,
                        features_json=EXCLUDED.features_json
                    """,
                    tuples,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.executemany(
                    """
                    INSERT OR REPLACE INTO ml_training_samples (
                        id, trade_id, symbol, style, regime, strategy_source,
                        features_json, win_target, realized_r, sample_weight, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    tuples,
                )
                await conn.execute(
                    f"""
                    DELETE FROM ml_training_samples
                    WHERE id NOT IN (
                        SELECT id FROM ml_training_samples
                        ORDER BY created_at DESC
                        LIMIT {MAX_ML_TRAINING_SAMPLES}
                    )
                    """
                )
                await conn.commit()
            finally:
                await conn.close()
        return len(tuples)

    async def count_ml_training_samples(self) -> int:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                val = await conn.fetchval("SELECT COUNT(*) FROM ml_training_samples")
                return int(val or 0)
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT COUNT(*) FROM ml_training_samples")
            row = await cur.fetchone()
            return int(row[0] or 0) if row else 0
        finally:
            await conn.close()

    async def load_ml_training_samples(self, limit: int = 2000) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM ml_training_samples ORDER BY created_at DESC LIMIT $1",
                    int(limit),
                )
                raw = [dict(r) for r in rows]
        else:
            conn = await self._sqlite_conn()
            try:
                cur = await conn.execute(
                    "SELECT * FROM ml_training_samples ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                )
                raw = [dict(r) for r in await cur.fetchall()]
            finally:
                await conn.close()
        out: list[dict[str, Any]] = []
        for r in raw:
            try:
                f_obj = json.loads(r.get("features_json") or "{}")
            except Exception:
                f_obj = {}
            out.append(
                {
                    "id": str(r["id"]),
                    "trade_id": str(r.get("trade_id") or ""),
                    "symbol": str(r["symbol"]),
                    "style": str(r.get("style") or "INTRADAY"),
                    "regime": str(r.get("regime") or "LOW_VOL"),
                    "strategy_source": str(r.get("strategy_source") or "MANUAL"),
                    "features": f_obj if isinstance(f_obj, dict) else {},
                    "win_target": int(r.get("win_target") or 0),
                    "realized_r": float(r.get("realized_r") or 0.0),
                    "sample_weight": float(r.get("sample_weight") or 1.0),
                    "created_at": str(r.get("created_at") or ""),
                }
            )
        return out

    async def load_test_workspace_trades(self, status: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                if status:
                    rows = await conn.fetch(
                        "SELECT * FROM test_workspace_trades WHERE status=$1 ORDER BY opened_at DESC LIMIT $2",
                        status,
                        int(limit),
                    )
                else:
                    rows = await conn.fetch(
                        "SELECT * FROM test_workspace_trades ORDER BY opened_at DESC LIMIT $1",
                        int(limit),
                    )
                return [self._normalize_personal_trade_row(dict(r)) for r in rows]
        conn = await self._sqlite_conn()
        try:
            if status:
                cur = await conn.execute(
                    "SELECT * FROM test_workspace_trades WHERE status=? ORDER BY opened_at DESC LIMIT ?",
                    (status, int(limit)),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM test_workspace_trades ORDER BY opened_at DESC LIMIT ?",
                    (int(limit),),
                )
            rows = await cur.fetchall()
            return [self._normalize_personal_trade_row(dict(r)) for r in rows]
        finally:
            await conn.close()

    async def load_test_workspace_closed_between(
        self, start_utc: str, end_utc: str, limit: int = 500
    ) -> list[dict[str, Any]]:
        """Load the current local day's closed paper trades for a truthful net P/L report."""
        bounded_limit = max(1, min(int(limit), 5000))
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM test_workspace_trades WHERE status='CLOSED' "
                    "AND closed_at >= $1 AND closed_at < $2 ORDER BY closed_at DESC LIMIT $3",
                    start_utc, end_utc, bounded_limit,
                )
                return [self._normalize_personal_trade_row(dict(r)) for r in rows]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT * FROM test_workspace_trades WHERE status='CLOSED' "
                "AND closed_at >= ? AND closed_at < ? ORDER BY closed_at DESC LIMIT ?",
                (start_utc, end_utc, bounded_limit),
            )
            rows = await cur.fetchall()
            return [self._normalize_personal_trade_row(dict(r)) for r in rows]
        finally:
            await conn.close()

    async def reset_test_workspace_trades(self) -> int:
        sql = "DELETE FROM test_workspace_trades"
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                res = await conn.execute(sql)
                try:
                    return int(str(res).split()[-1])
                except Exception:
                    return 0
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(sql)
            await conn.commit()
            return max(0, int(cur.rowcount or 0))
        finally:
            await conn.close()

    # ------------------------------------------------------------------
    # Unified Per-Account Broker API & Autonomous Rules Storage
    # ------------------------------------------------------------------
    async def list_account_profiles(self, scope: str | None = None) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                if scope:
                    rows = await conn.fetch(
                        "SELECT * FROM account_autonomy_profiles WHERE scope=$1 ORDER BY created_at ASC",
                        str(scope),
                    )
                else:
                    rows = await conn.fetch("SELECT * FROM account_autonomy_profiles ORDER BY created_at ASC")
                return [dict(r) for r in rows]
        conn = await self._sqlite_conn()
        try:
            if scope:
                cur = await conn.execute(
                    "SELECT * FROM account_autonomy_profiles WHERE scope=? ORDER BY created_at ASC",
                    (str(scope),),
                )
            else:
                cur = await conn.execute("SELECT * FROM account_autonomy_profiles ORDER BY created_at ASC")
            rows = await cur.fetchall()
            return [dict(r) for r in rows]
        finally:
            await conn.close()

    async def get_account_profile(self, account_id: str) -> dict[str, Any] | None:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM account_autonomy_profiles WHERE account_id=$1",
                    str(account_id),
                )
                return dict(row) if row else None
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT * FROM account_autonomy_profiles WHERE account_id=?",
                (str(account_id),),
            )
            row = await cur.fetchone()
            return dict(row) if row else None
        finally:
            await conn.close()

    async def upsert_account_profile(self, row: dict[str, Any]) -> None:
        now = str(row.get("updated_at") or _now_iso())
        created = str(row.get("created_at") or now)
        vals = (
            str(row["account_id"]),
            str(row.get("scope", "PRO")),
            str(row["label"]),
            str(row["exchange"]),
            str(row.get("encrypted_credentials", "")),
            1 if row.get("is_autonomous_enabled") else 0,
            str(row.get("intensity_preset", "BALANCED")),
            str(row.get("allowed_styles_json") or json.dumps(row.get("allowed_styles", ["SCALP", "INTRADAY"]))),
            str(row.get("market_scope", "ALL")),
            str(row.get("custom_symbols_json") or json.dumps(row.get("custom_symbols", []))),
            1 if row.get("focus_pairs_only", True) else 0,
            str(row.get("budget_mode", "FIXED_USD")),
            float(row.get("budget_value", 100.0)),
            str(row.get("risk_mode", "RISK_PCT")),
            float(row.get("risk_value", 1.0)),
            float(row["max_leverage"]) if row.get("max_leverage") is not None else None,
            str(row.get("position_limit_mode", "GLOBAL")),
            int(row["position_limit_count"]) if row.get("position_limit_count") is not None else None,
            int(row["global_safety_cap"]) if row.get("global_safety_cap") is not None else None,
            float(row["daily_loss_limit_pct"]) if row.get("daily_loss_limit_pct") is not None else None,
            1 if row.get("block_same_direction_duplicate", True) else 0,
            1 if row.get("block_quarantined_pairs", True) else 0,
            1 if row.get("news_shield_enabled", True) else 0,
            float(row.get("wallet_balance_usd", 100.0)),
            str(row.get("connection_status", "UNVERIFIED")),
            str(row.get("connection_message", "")),
            created,
            now,
        )
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO account_autonomy_profiles (
                        account_id, scope, label, exchange, encrypted_credentials,
                        is_autonomous_enabled, intensity_preset, allowed_styles_json,
                        market_scope, custom_symbols_json, focus_pairs_only,
                        budget_mode, budget_value, risk_mode, risk_value, max_leverage,
                        position_limit_mode, position_limit_count, global_safety_cap,
                        daily_loss_limit_pct, block_same_direction_duplicate,
                        block_quarantined_pairs, news_shield_enabled, wallet_balance_usd,
                        connection_status, connection_message, created_at, updated_at
                    ) VALUES (
                        $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,$26,$27,$28
                    )
                    ON CONFLICT (account_id) DO UPDATE SET
                        scope=EXCLUDED.scope, label=EXCLUDED.label, exchange=EXCLUDED.exchange,
                        encrypted_credentials=EXCLUDED.encrypted_credentials,
                        is_autonomous_enabled=EXCLUDED.is_autonomous_enabled,
                        intensity_preset=EXCLUDED.intensity_preset,
                        allowed_styles_json=EXCLUDED.allowed_styles_json,
                        market_scope=EXCLUDED.market_scope,
                        custom_symbols_json=EXCLUDED.custom_symbols_json,
                        focus_pairs_only=EXCLUDED.focus_pairs_only,
                        budget_mode=EXCLUDED.budget_mode, budget_value=EXCLUDED.budget_value,
                        risk_mode=EXCLUDED.risk_mode, risk_value=EXCLUDED.risk_value,
                        max_leverage=EXCLUDED.max_leverage,
                        position_limit_mode=EXCLUDED.position_limit_mode,
                        position_limit_count=EXCLUDED.position_limit_count,
                        global_safety_cap=EXCLUDED.global_safety_cap,
                        daily_loss_limit_pct=EXCLUDED.daily_loss_limit_pct,
                        block_same_direction_duplicate=EXCLUDED.block_same_direction_duplicate,
                        block_quarantined_pairs=EXCLUDED.block_quarantined_pairs,
                        news_shield_enabled=EXCLUDED.news_shield_enabled,
                        wallet_balance_usd=EXCLUDED.wallet_balance_usd,
                        connection_status=EXCLUDED.connection_status,
                        connection_message=EXCLUDED.connection_message,
                        updated_at=EXCLUDED.updated_at
                    """,
                    *vals,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                INSERT INTO account_autonomy_profiles (
                    account_id, scope, label, exchange, encrypted_credentials,
                    is_autonomous_enabled, intensity_preset, allowed_styles_json,
                    market_scope, custom_symbols_json, focus_pairs_only,
                    budget_mode, budget_value, risk_mode, risk_value, max_leverage,
                    position_limit_mode, position_limit_count, global_safety_cap,
                    daily_loss_limit_pct, block_same_direction_duplicate,
                    block_quarantined_pairs, news_shield_enabled, wallet_balance_usd,
                    connection_status, connection_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    scope=excluded.scope, label=excluded.label, exchange=excluded.exchange,
                    encrypted_credentials=excluded.encrypted_credentials,
                    is_autonomous_enabled=excluded.is_autonomous_enabled,
                    intensity_preset=excluded.intensity_preset,
                    allowed_styles_json=excluded.allowed_styles_json,
                    market_scope=excluded.market_scope,
                    custom_symbols_json=excluded.custom_symbols_json,
                    focus_pairs_only=excluded.focus_pairs_only,
                    budget_mode=excluded.budget_mode, budget_value=excluded.budget_value,
                    risk_mode=excluded.risk_mode, risk_value=excluded.risk_value,
                    max_leverage=excluded.max_leverage,
                    position_limit_mode=excluded.position_limit_mode,
                    position_limit_count=excluded.position_limit_count,
                    global_safety_cap=excluded.global_safety_cap,
                    daily_loss_limit_pct=excluded.daily_loss_limit_pct,
                    block_same_direction_duplicate=excluded.block_same_direction_duplicate,
                    block_quarantined_pairs=excluded.block_quarantined_pairs,
                    news_shield_enabled=excluded.news_shield_enabled,
                    wallet_balance_usd=excluded.wallet_balance_usd,
                    connection_status=excluded.connection_status,
                    connection_message=excluded.connection_message,
                    updated_at=excluded.updated_at
                """,
                vals,
            )
            await conn.commit()
        finally:
            await conn.close()

    async def delete_account_profile(self, account_id: str) -> bool:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                res = await conn.execute(
                    "DELETE FROM account_autonomy_profiles WHERE account_id=$1",
                    str(account_id),
                )
                return str(res).endswith("1")
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "DELETE FROM account_autonomy_profiles WHERE account_id=?",
                (str(account_id),),
            )
            await conn.commit()
            return cur.rowcount > 0
        finally:
            await conn.close()

    async def set_account_autonomy(self, account_id: str, enabled: bool) -> dict[str, Any] | None:
        now = _now_iso()
        flag = 1 if enabled else 0
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    "UPDATE account_autonomy_profiles SET is_autonomous_enabled=$1, updated_at=$2 WHERE account_id=$3",
                    flag,
                    now,
                    str(account_id),
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    "UPDATE account_autonomy_profiles SET is_autonomous_enabled=?, updated_at=? WHERE account_id=?",
                    (flag, now, str(account_id)),
                )
                await conn.commit()
            finally:
                await conn.close()
        return await self.get_account_profile(account_id)

    # ------------------------------------------------------------------ Approved Signal Simulator & Self-Learning Persistence
    async def upsert_simulated_signal_trade(self, row: dict[str, Any]) -> None:
        await self.upsert_simulated_signal_trades_batch([row])

    async def upsert_simulated_signal_trades_batch(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        tuples = [
            (
                str(r["id"]),
                str(r.get("signal_id") or ""),
                str(r["symbol"]),
                str(r.get("display_name") or r["symbol"]),
                str(r.get("asset_class") or "CRYPTO"),
                str(r.get("style") or "INTRADAY"),
                str(r.get("timeframe") or "15m"),
                str(r.get("engine_key") or "crypto"),
                str(r.get("pattern_name") or ""),
                str(r.get("regime") or "LOW_VOL"),
                str(r["direction"]),
                int(r.get("confidence", 75)),
                float(r["entry_price"]),
                float(r.get("current_price", r["entry_price"])),
                float(r.get("initial_stop_loss", r["stop_loss"])),
                float(r["stop_loss"]),
                float(r["tp1"]),
                float(r["tp2"]),
                float(r["tp3"]),
                float(r.get("initial_quantity", r["quantity"])),
                float(r["quantity"]),
                float(r.get("leverage", 1.0)),
                float(r.get("margin_used", 0.0)),
                float(r.get("risk_usd", 0.0)),
                float(r.get("risk_px", 0.0)),
                float(r.get("atr_val", 0.0)),
                1 if r.get("tp1_hit") else 0,
                1 if r.get("tp2_hit") else 0,
                1 if r.get("breakeven_armed") else 0,
                1 if r.get("trailing_active") else 0,
                float(r.get("best_price", r["entry_price"])),
                float(r.get("mfe_r", 0.0)),
                float(r.get("mae_r", 0.0)),
                float(r.get("realized_pnl", 0.0)),
                float(r.get("unrealized_pnl", 0.0)),
                float(r.get("total_cost_usd", 0.0)),
                float(r.get("pnl_r", 0.0)),
                float(r.get("pnl_pct", 0.0)),
                float(r.get("roe_pct", 0.0)),
                str(r.get("status") or "OPEN"),
                str(r["exit_reason"]) if r.get("exit_reason") is not None else None,
                str(r["pathology"]) if r.get("pathology") is not None else None,
                str(r.get("entry_snapshot_json") or "{}"),
                str(r.get("opened_at") or _now_iso()),
                float(r.get("opened_ts", time.time())),
                str(r["closed_at"]) if r.get("closed_at") is not None else None,
                float(r["closed_ts"]) if r.get("closed_ts") is not None else None,
                str(r.get("mode") or "LIVE_FORWARD"),
            )
            for r in rows
        ]
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO simulated_signal_trades (
                        id, signal_id, symbol, display_name, asset_class, style, timeframe,
                        engine_key, pattern_name, regime, direction, confidence,
                        entry_price, current_price, initial_stop_loss, stop_loss, tp1, tp2, tp3,
                        initial_quantity, quantity, leverage, margin_used, risk_usd, risk_px, atr_val,
                        tp1_hit, tp2_hit, breakeven_armed, trailing_active, best_price,
                        mfe_r, mae_r, realized_pnl, unrealized_pnl, total_cost_usd,
                        pnl_r, pnl_pct, roe_pct, status, exit_reason, pathology,
                        entry_snapshot_json, opened_at, opened_ts, closed_at, closed_ts, mode
                    ) VALUES (
                        $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,
                        $20,$21,$22,$23,$24,$25,$26,$27,$28,$29,$30,$31,$32,$33,$34,$35,$36,
                        $37,$38,$39,$40,$41,$42,$43,$44,$45,$46,$47,$48
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        current_price=EXCLUDED.current_price, stop_loss=EXCLUDED.stop_loss,
                        quantity=EXCLUDED.quantity, tp1_hit=EXCLUDED.tp1_hit, tp2_hit=EXCLUDED.tp2_hit,
                        breakeven_armed=EXCLUDED.breakeven_armed, trailing_active=EXCLUDED.trailing_active,
                        best_price=EXCLUDED.best_price, mfe_r=EXCLUDED.mfe_r, mae_r=EXCLUDED.mae_r,
                        realized_pnl=EXCLUDED.realized_pnl, unrealized_pnl=EXCLUDED.unrealized_pnl,
                        total_cost_usd=EXCLUDED.total_cost_usd, pnl_r=EXCLUDED.pnl_r,
                        pnl_pct=EXCLUDED.pnl_pct, roe_pct=EXCLUDED.roe_pct,
                        status=EXCLUDED.status, exit_reason=EXCLUDED.exit_reason,
                        pathology=EXCLUDED.pathology, closed_at=EXCLUDED.closed_at,
                        closed_ts=EXCLUDED.closed_ts, mode=EXCLUDED.mode
                    """,
                    tuples,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.executemany(
                """
                INSERT INTO simulated_signal_trades (
                    id, signal_id, symbol, display_name, asset_class, style, timeframe,
                    engine_key, pattern_name, regime, direction, confidence,
                    entry_price, current_price, initial_stop_loss, stop_loss, tp1, tp2, tp3,
                    initial_quantity, quantity, leverage, margin_used, risk_usd, risk_px, atr_val,
                    tp1_hit, tp2_hit, breakeven_armed, trailing_active, best_price,
                    mfe_r, mae_r, realized_pnl, unrealized_pnl, total_cost_usd,
                    pnl_r, pnl_pct, roe_pct, status, exit_reason, pathology,
                    entry_snapshot_json, opened_at, opened_ts, closed_at, closed_ts, mode
                ) VALUES (
                    ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
                    ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
                    ?,?,?,?,?,?,?,?,?,?,?,?
                )
                ON CONFLICT(id) DO UPDATE SET
                    current_price=excluded.current_price, stop_loss=excluded.stop_loss,
                    quantity=excluded.quantity, tp1_hit=excluded.tp1_hit, tp2_hit=excluded.tp2_hit,
                    breakeven_armed=excluded.breakeven_armed, trailing_active=excluded.trailing_active,
                    best_price=excluded.best_price, mfe_r=excluded.mfe_r, mae_r=excluded.mae_r,
                    realized_pnl=excluded.realized_pnl, unrealized_pnl=excluded.unrealized_pnl,
                    total_cost_usd=excluded.total_cost_usd, pnl_r=excluded.pnl_r,
                    pnl_pct=excluded.pnl_pct, roe_pct=excluded.roe_pct,
                    status=excluded.status, exit_reason=excluded.exit_reason,
                    pathology=excluded.pathology, closed_at=excluded.closed_at,
                    closed_ts=excluded.closed_ts, mode=excluded.mode
                """,
                tuples,
            )
            await conn.commit()
        finally:
            await conn.close()

    async def load_simulated_signal_trades(
        self,
        status: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                if status:
                    rows = await conn.fetch(
                        "SELECT * FROM simulated_signal_trades WHERE status = $1 ORDER BY COALESCE(closed_ts, opened_ts) DESC LIMIT $2",
                        str(status),
                        int(limit),
                    )
                else:
                    rows = await conn.fetch(
                        "SELECT * FROM simulated_signal_trades ORDER BY COALESCE(closed_ts, opened_ts) DESC LIMIT $1",
                        int(limit),
                    )
                out = [dict(r) for r in rows]
        else:
            conn = await self._sqlite_conn()
            try:
                if status:
                    cur = await conn.execute(
                        "SELECT * FROM simulated_signal_trades WHERE status = ? ORDER BY COALESCE(closed_ts, opened_ts) DESC LIMIT ?",
                        (str(status), int(limit)),
                    )
                else:
                    cur = await conn.execute(
                        "SELECT * FROM simulated_signal_trades ORDER BY COALESCE(closed_ts, opened_ts) DESC LIMIT ?",
                        (int(limit),),
                    )
                out = [dict(r) for r in await cur.fetchall()]
            finally:
                await conn.close()
        for item in out:
            item["tp1_hit"] = bool(item.get("tp1_hit"))
            item["tp2_hit"] = bool(item.get("tp2_hit"))
            item["breakeven_armed"] = bool(item.get("breakeven_armed"))
            item["trailing_active"] = bool(item.get("trailing_active"))
        return out

    async def upsert_signal_calibrations(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = _now_iso()
        tuples = [
            (
                str(r["calib_key"]),
                str(r["scope_type"]),
                str(r.get("engine_key") or ""),
                str(r.get("symbol") or ""),
                str(r["style"]),
                str(r.get("regime") or ""),
                int(r.get("closed_trades", 0)),
                int(r.get("wins", 0)),
                int(r.get("losses", 0)),
                float(r.get("win_rate_pct", 0.0)),
                float(r.get("profit_factor", 0.0)),
                float(r.get("net_r", 0.0)),
                float(r.get("expectancy_r", 0.0)),
                float(r.get("delta_score", 0.0)),
                str(r.get("reason_tr") or ""),
                str(r.get("updated_at") or now),
            )
            for r in rows
        ]
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO signal_calibration_memory (
                        calib_key, scope_type, engine_key, symbol, style, regime,
                        closed_trades, wins, losses, win_rate_pct, profit_factor,
                        net_r, expectancy_r, delta_score, reason_tr, updated_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16)
                    ON CONFLICT (calib_key) DO UPDATE SET
                        closed_trades=EXCLUDED.closed_trades, wins=EXCLUDED.wins, losses=EXCLUDED.losses,
                        win_rate_pct=EXCLUDED.win_rate_pct, profit_factor=EXCLUDED.profit_factor,
                        net_r=EXCLUDED.net_r, expectancy_r=EXCLUDED.expectancy_r,
                        delta_score=EXCLUDED.delta_score, reason_tr=EXCLUDED.reason_tr,
                        updated_at=EXCLUDED.updated_at
                    """,
                    tuples,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.executemany(
                """
                INSERT INTO signal_calibration_memory (
                    calib_key, scope_type, engine_key, symbol, style, regime,
                    closed_trades, wins, losses, win_rate_pct, profit_factor,
                    net_r, expectancy_r, delta_score, reason_tr, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(calib_key) DO UPDATE SET
                    closed_trades=excluded.closed_trades, wins=excluded.wins, losses=excluded.losses,
                    win_rate_pct=excluded.win_rate_pct, profit_factor=excluded.profit_factor,
                    net_r=excluded.net_r, expectancy_r=excluded.expectancy_r,
                    delta_score=excluded.delta_score, reason_tr=excluded.reason_tr,
                    updated_at=excluded.updated_at
                """,
                tuples,
            )
            await conn.commit()
        finally:
            await conn.close()

    async def load_signal_calibrations(self) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM signal_calibration_memory ORDER BY ABS(delta_score) DESC, closed_trades DESC"
                )
                return [dict(r) for r in rows]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT * FROM signal_calibration_memory ORDER BY ABS(delta_score) DESC, closed_trades DESC"
            )
            return [dict(r) for r in await cur.fetchall()]
        finally:
            await conn.close()

    async def replace_calibration_rules(self, rows: list[dict[str, Any]]) -> None:
        t0 = time.perf_counter()
        now = _now_iso()
        tuples = [
            (
                str(r["rule_id"]),
                str(r["rule_type"]),
                str(r.get("symbol") or ""),
                str(r.get("asset_class") or ""),
                str(r.get("style") or "ALL"),
                str(r.get("regime") or "ALL"),
                int(r.get("utc_hour", -1)),
                int(r.get("sample_size", 0)),
                float(r.get("win_rate_pct", 0.0)),
                float(r.get("profit_factor", 0.0)),
                float(r.get("expectancy_r", 0.0)),
                float(r.get("delta_score", 0.0)),
                float(r.get("mfe_be_r", 0.55)),
                float(r.get("mfe_lock_r", 0.85)),
                1 if bool(r.get("active", True)) else 0,
                str(r.get("source_kind") or "HYBRID_LESSONS"),
                str(r.get("reason_tr") or ""),
                str(r.get("updated_at") or now),
            )
            for r in rows
        ]
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                if tuples:
                    await conn.executemany(
                        """
                        INSERT INTO calibration_rules (
                            rule_id, rule_type, symbol, asset_class, style, regime, utc_hour,
                            sample_size, win_rate_pct, profit_factor, expectancy_r, delta_score,
                            mfe_be_r, mfe_lock_r, active, source_kind, reason_tr, updated_at
                        ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)
                        ON CONFLICT (rule_id) DO UPDATE SET
                            sample_size=EXCLUDED.sample_size, win_rate_pct=EXCLUDED.win_rate_pct,
                            profit_factor=EXCLUDED.profit_factor, expectancy_r=EXCLUDED.expectancy_r,
                            delta_score=EXCLUDED.delta_score, mfe_be_r=EXCLUDED.mfe_be_r,
                            mfe_lock_r=EXCLUDED.mfe_lock_r, active=EXCLUDED.active,
                            source_kind=EXCLUDED.source_kind, reason_tr=EXCLUDED.reason_tr,
                            updated_at=EXCLUDED.updated_at
                        """,
                        tuples,
                    )
                    await conn.execute(
                        """
                        DELETE FROM calibration_rules
                        WHERE rule_id NOT IN (
                            SELECT rule_id FROM calibration_rules
                            ORDER BY updated_at DESC
                            LIMIT 250
                        )
                        """
                    )
        else:
            conn = await self._sqlite_conn()
            try:
                if tuples:
                    await conn.executemany(
                        """
                        INSERT OR REPLACE INTO calibration_rules (
                            rule_id, rule_type, symbol, asset_class, style, regime, utc_hour,
                            sample_size, win_rate_pct, profit_factor, expectancy_r, delta_score,
                            mfe_be_r, mfe_lock_r, active, source_kind, reason_tr, updated_at
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        tuples,
                    )
                    await conn.execute(
                        """
                        DELETE FROM calibration_rules
                        WHERE rule_id NOT IN (
                            SELECT rule_id FROM calibration_rules
                            ORDER BY updated_at DESC
                            LIMIT 250
                        )
                        """
                    )
                    await conn.commit()
            finally:
                await conn.close()
        self.last_save_ms = (time.perf_counter() - t0) * 1000.0

    async def load_calibration_rules(self, active_only: bool = True) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                if active_only:
                    rows = await conn.fetch(
                        "SELECT * FROM calibration_rules WHERE active = 1 ORDER BY ABS(delta_score) DESC, sample_size DESC"
                    )
                else:
                    rows = await conn.fetch(
                        "SELECT * FROM calibration_rules ORDER BY ABS(delta_score) DESC, sample_size DESC"
                    )
                out = [dict(r) for r in rows]
        else:
            conn = await self._sqlite_conn()
            try:
                if active_only:
                    cur = await conn.execute(
                        "SELECT * FROM calibration_rules WHERE active = 1 ORDER BY ABS(delta_score) DESC, sample_size DESC"
                    )
                else:
                    cur = await conn.execute(
                        "SELECT * FROM calibration_rules ORDER BY ABS(delta_score) DESC, sample_size DESC"
                    )
                out = [dict(r) for r in await cur.fetchall()]
            finally:
                await conn.close()
        for item in out:
            item["active"] = bool(item.get("active", 1))
        return out

    async def save_signal_ai_review(self, row: dict[str, Any]) -> None:
        now = _now_iso()
        vals = (
            str(row.get("id") or uuid.uuid4().hex[:12]),
            int(row.get("closed_milestone", 0)),
            int(row.get("trades_analyzed", 0)),
            float(row.get("win_rate_pct", 0.0)),
            float(row.get("profit_factor", 0.0)),
            float(row.get("net_r", 0.0)),
            str(row.get("dominant_pathology") or ""),
            str(row.get("provider") or "Local-Quant-PostMortem"),
            str(row.get("review_tr") or ""),
            str(row.get("adjustments_json") or fast_dumps_str(row.get("adjustments", []))),
            str(row.get("created_at") or now),
        )
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO signal_ai_reviews (
                        id, closed_milestone, trades_analyzed, win_rate_pct, profit_factor,
                        net_r, dominant_pathology, provider, review_tr, adjustments_json, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                    ON CONFLICT (id) DO UPDATE SET
                        review_tr=EXCLUDED.review_tr, adjustments_json=EXCLUDED.adjustments_json
                    """,
                    *vals,
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                INSERT OR REPLACE INTO signal_ai_reviews (
                    id, closed_milestone, trades_analyzed, win_rate_pct, profit_factor,
                    net_r, dominant_pathology, provider, review_tr, adjustments_json, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                vals,
            )
            await conn.commit()
        finally:
            await conn.close()

    async def load_signal_ai_reviews(self, limit: int = 25) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM signal_ai_reviews ORDER BY closed_milestone DESC, created_at DESC LIMIT $1",
                    int(limit),
                )
                out = [dict(r) for r in rows]
        else:
            conn = await self._sqlite_conn()
            try:
                cur = await conn.execute(
                    "SELECT * FROM signal_ai_reviews ORDER BY closed_milestone DESC, created_at DESC LIMIT ?",
                    (int(limit),),
                )
                out = [dict(r) for r in await cur.fetchall()]
            finally:
                await conn.close()
        for item in out:
            try:
                item["adjustments"] = json.loads(item.get("adjustments_json") or "[]")
            except Exception:
                item["adjustments"] = []
        return out

    # ------------------------------------------------------------------ Quantum Uzman Specialist Memory & Undo
    async def upsert_assistant_rule(self, row: dict[str, Any]) -> dict[str, Any]:
        now = _now_iso()
        rule_id = str(row.get("id") or f"arule-{uuid.uuid4().hex[:10]}")
        rule_type = str(row.get("rule_type") or "PREFERENCE").upper()
        trigger_phrase = str(row.get("trigger_phrase") or "").strip()[:240]
        payload = row.get("action_payload")
        if payload is None and isinstance(row.get("action_payload_json"), str):
            try:
                payload = json.loads(row["action_payload_json"])
            except Exception:
                payload = {}
        payload_dict = payload if isinstance(payload, dict) else {}
        payload_json = fast_dumps_str(payload_dict)
        scope = str(row.get("scope") or "GLOBAL").upper()
        hit_count = int(row.get("hit_count", 0))
        active = 1 if bool(row.get("active", True)) else 0
        updated_at = str(row.get("updated_at") or now)

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO assistant_learned_rules (
                        id, rule_type, trigger_phrase, action_payload_json, scope, hit_count, active, updated_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                    ON CONFLICT (id) DO UPDATE SET
                        rule_type=EXCLUDED.rule_type,
                        trigger_phrase=EXCLUDED.trigger_phrase,
                        action_payload_json=EXCLUDED.action_payload_json,
                        scope=EXCLUDED.scope,
                        hit_count=EXCLUDED.hit_count,
                        active=EXCLUDED.active,
                        updated_at=EXCLUDED.updated_at
                    """,
                    rule_id,
                    rule_type,
                    trigger_phrase,
                    payload_json,
                    scope,
                    hit_count,
                    active,
                    updated_at,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT INTO assistant_learned_rules (
                        id, rule_type, trigger_phrase, action_payload_json, scope, hit_count, active, updated_at
                    ) VALUES (?,?,?,?,?,?,?,?)
                    ON CONFLICT(id) DO UPDATE SET
                        rule_type=excluded.rule_type,
                        trigger_phrase=excluded.trigger_phrase,
                        action_payload_json=excluded.action_payload_json,
                        scope=excluded.scope,
                        hit_count=excluded.hit_count,
                        active=excluded.active,
                        updated_at=excluded.updated_at
                    """,
                    (rule_id, rule_type, trigger_phrase, payload_json, scope, hit_count, active, updated_at),
                )
                await conn.commit()
            finally:
                await conn.close()
        return {
            "id": rule_id,
            "rule_type": rule_type,
            "trigger_phrase": trigger_phrase,
            "action_payload": payload_dict,
            "scope": scope,
            "hit_count": hit_count,
            "active": bool(active),
            "updated_at": updated_at,
        }

    async def list_assistant_rules(self, active_only: bool = True, limit: int = 200) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                if active_only:
                    rows = await conn.fetch(
                        "SELECT * FROM assistant_learned_rules WHERE active = 1 ORDER BY hit_count DESC, updated_at DESC LIMIT $1",
                        int(limit),
                    )
                else:
                    rows = await conn.fetch(
                        "SELECT * FROM assistant_learned_rules ORDER BY hit_count DESC, updated_at DESC LIMIT $1",
                        int(limit),
                    )
                raw = [dict(r) for r in rows]
        else:
            conn = await self._sqlite_conn()
            try:
                if active_only:
                    cur = await conn.execute(
                        "SELECT * FROM assistant_learned_rules WHERE active = 1 ORDER BY hit_count DESC, updated_at DESC LIMIT ?",
                        (int(limit),),
                    )
                else:
                    cur = await conn.execute(
                        "SELECT * FROM assistant_learned_rules ORDER BY hit_count DESC, updated_at DESC LIMIT ?",
                        (int(limit),),
                    )
                raw = [dict(r) for r in await cur.fetchall()]
            finally:
                await conn.close()
        out: list[dict[str, Any]] = []
        for r in raw:
            try:
                payload = json.loads(r.get("action_payload_json") or "{}")
            except Exception:
                payload = {}
            out.append(
                {
                    "id": str(r["id"]),
                    "rule_type": str(r["rule_type"]),
                    "trigger_phrase": str(r["trigger_phrase"]),
                    "action_payload": payload if isinstance(payload, dict) else {},
                    "scope": str(r.get("scope") or "GLOBAL"),
                    "hit_count": int(r.get("hit_count", 0)),
                    "active": bool(r.get("active", 1)),
                    "updated_at": str(r.get("updated_at") or ""),
                }
            )
        return out

    async def increment_assistant_rule_hit(self, rule_id: str) -> None:
        now = _now_iso()
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    "UPDATE assistant_learned_rules SET hit_count = hit_count + 1, updated_at = $1 WHERE id = $2",
                    now,
                    str(rule_id),
                )
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                "UPDATE assistant_learned_rules SET hit_count = hit_count + 1, updated_at = ? WHERE id = ?",
                (now, str(rule_id)),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def delete_assistant_rule(self, rule_id: str) -> bool:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                res = await conn.execute("DELETE FROM assistant_learned_rules WHERE id = $1", str(rule_id))
                return not str(res).endswith(" 0")
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("DELETE FROM assistant_learned_rules WHERE id = ?", (str(rule_id),))
            await conn.commit()
            return bool(cur.rowcount and cur.rowcount > 0)
        finally:
            await conn.close()

    async def save_assistant_undo_snapshot(self, row: dict[str, Any]) -> dict[str, Any]:
        now = _now_iso()
        uid = str(row.get("id") or f"undo-{uuid.uuid4().hex[:10]}")
        summary_tr = str(row.get("summary_tr") or "Asistan iÅŸlemi")
        restore_type = str(row.get("restore_type") or "MULTI_ACTION")
        prior_state = row.get("prior_state") if isinstance(row.get("prior_state"), dict) else {}
        post_state = row.get("post_state") if isinstance(row.get("post_state"), dict) else {}
        prior_json = str(row.get("prior_state_json") or fast_dumps_str(prior_state))
        post_json = str(row.get("post_state_json") or fast_dumps_str(post_state))
        undone = 1 if bool(row.get("undone", False)) else 0
        created_at = str(row.get("created_at") or now)

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO assistant_undo_snapshots (
                        id, summary_tr, restore_type, prior_state_json, post_state_json, undone, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7)
                    ON CONFLICT (id) DO UPDATE SET
                        summary_tr=EXCLUDED.summary_tr,
                        prior_state_json=EXCLUDED.prior_state_json,
                        post_state_json=EXCLUDED.post_state_json,
                        undone=EXCLUDED.undone
                    """,
                    uid,
                    summary_tr,
                    restore_type,
                    prior_json,
                    post_json,
                    undone,
                    created_at,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO assistant_undo_snapshots (
                        id, summary_tr, restore_type, prior_state_json, post_state_json, undone, created_at
                    ) VALUES (?,?,?,?,?,?,?)
                    """,
                    (uid, summary_tr, restore_type, prior_json, post_json, undone, created_at),
                )
                await conn.commit()
            finally:
                await conn.close()
        return {
            "id": uid,
            "summary_tr": summary_tr,
            "restore_type": restore_type,
            "prior_state": prior_state or json.loads(prior_json),
            "post_state": post_state or json.loads(post_json),
            "undone": bool(undone),
            "created_at": created_at,
        }

    async def get_assistant_undo_snapshot(self, undo_id: str) -> dict[str, Any] | None:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                r = await conn.fetchrow("SELECT * FROM assistant_undo_snapshots WHERE id = $1", str(undo_id))
                row = dict(r) if r else None
        else:
            conn = await self._sqlite_conn()
            try:
                cur = await conn.execute("SELECT * FROM assistant_undo_snapshots WHERE id = ?", (str(undo_id),))
                fetched = await cur.fetchone()
                row = dict(fetched) if fetched else None
            finally:
                await conn.close()
        if not row:
            return None
        return {
            "id": str(row["id"]),
            "summary_tr": str(row["summary_tr"]),
            "restore_type": str(row["restore_type"]),
            "prior_state": json.loads(row.get("prior_state_json") or "{}"),
            "post_state": json.loads(row.get("post_state_json") or "{}"),
            "undone": bool(row.get("undone", 0)),
            "created_at": str(row.get("created_at") or ""),
        }

    async def set_assistant_undo_state(self, undo_id: str, undone: bool) -> dict[str, Any] | None:
        val = 1 if undone else 0
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    "UPDATE assistant_undo_snapshots SET undone = $1 WHERE id = $2",
                    val,
                    str(undo_id),
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    "UPDATE assistant_undo_snapshots SET undone = ? WHERE id = ?",
                    (val, str(undo_id)),
                )
                await conn.commit()
            finally:
                await conn.close()
        return await self.get_assistant_undo_snapshot(undo_id)

    async def list_assistant_undo_snapshots(self, limit: int = 30) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM assistant_undo_snapshots ORDER BY created_at DESC LIMIT $1",
                    int(limit),
                )
                raw = [dict(r) for r in rows]
        else:
            conn = await self._sqlite_conn()
            try:
                cur = await conn.execute(
                    "SELECT * FROM assistant_undo_snapshots ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                )
                raw = [dict(r) for r in await cur.fetchall()]
            finally:
                await conn.close()
        return [
            {
                "id": str(r["id"]),
                "summary_tr": str(r["summary_tr"]),
                "restore_type": str(r["restore_type"]),
                "undone": bool(r.get("undone", 0)),
                "created_at": str(r.get("created_at") or ""),
            }
            for r in raw
        ]

    async def append_assistant_history(self, row: dict[str, Any]) -> dict[str, Any]:
        now = _now_iso()
        hid = str(row.get("id") or f"ahist-{uuid.uuid4().hex[:10]}")
        role = str(row.get("role") or "assistant")
        content = str(row.get("content") or "")
        actions = row.get("actions") if isinstance(row.get("actions"), list) else []
        spotlight = row.get("spotlight") if isinstance(row.get("spotlight"), dict) else None
        diagnosis = row.get("diagnosis") if isinstance(row.get("diagnosis"), dict) else None
        undo_id = str(row["undo_id"]) if row.get("undo_id") else None
        created_at = str(row.get("created_at") or now)

        actions_json = fast_dumps_str(actions)
        spotlight_json = fast_dumps_str(spotlight)
        diagnosis_json = fast_dumps_str(diagnosis)

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO assistant_history (
                        id, role, content, actions_json, spotlight_json, diagnosis_json, undo_id, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    hid,
                    role,
                    content,
                    actions_json,
                    spotlight_json,
                    diagnosis_json,
                    undo_id,
                    created_at,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO assistant_history (
                        id, role, content, actions_json, spotlight_json, diagnosis_json, undo_id, created_at
                    ) VALUES (?,?,?,?,?,?,?,?)
                    """,
                    (hid, role, content, actions_json, spotlight_json, diagnosis_json, undo_id, created_at),
                )
                await conn.commit()
            finally:
                await conn.close()
        return {
            "id": hid,
            "role": role,
            "content": content,
            "actions": actions,
            "spotlight": spotlight,
            "diagnosis": diagnosis,
            "undo_id": undo_id,
            "created_at": created_at,
        }

    async def list_assistant_history(self, limit: int = 60) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM assistant_history ORDER BY created_at DESC LIMIT $1",
                    int(limit),
                )
                raw = [dict(r) for r in rows]
        else:
            conn = await self._sqlite_conn()
            try:
                cur = await conn.execute(
                    "SELECT * FROM assistant_history ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                )
                raw = [dict(r) for r in await cur.fetchall()]
            finally:
                await conn.close()
        out: list[dict[str, Any]] = []
        for r in reversed(raw):
            try:
                actions = json.loads(r.get("actions_json") or "[]")
            except Exception:
                actions = []
            try:
                spotlight = json.loads(r.get("spotlight_json") or "null")
            except Exception:
                spotlight = None
            try:
                diagnosis = json.loads(r.get("diagnosis_json") or "null")
            except Exception:
                diagnosis = None
            out.append(
                {
                    "id": str(r["id"]),
                    "role": str(r["role"]),
                    "content": str(r["content"]),
                    "actions": actions if isinstance(actions, list) else [],
                    "spotlight": spotlight if isinstance(spotlight, dict) else None,
                    "diagnosis": diagnosis if isinstance(diagnosis, dict) else None,
                    "undo_id": str(r["undo_id"]) if r.get("undo_id") else None,
                    "created_at": str(r.get("created_at") or ""),
                }
            )
        return out

    async def clear_assistant_history(self) -> None:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute("DELETE FROM assistant_history")
            return
        conn = await self._sqlite_conn()
        try:
            await conn.execute("DELETE FROM assistant_history")
            await conn.commit()
        finally:
            await conn.close()

    async def purge_legacy_v9_samples_for_v10(self) -> dict[str, Any]:
        """
        Non-destructive version transition guard (`v10_clean_slate_v1`):
        NEVER deletes `ml_training_samples` or `calibration_rules` on restart/migration!
        Simply syncs active `ENGINE_VERSION` metadata and marks the migration key idempotently.
        """
        from app.core.version import ENGINE_VERSION

        mig_key = "v10_clean_slate_v1"
        await self.sync_active_engine_version()
        if not await self.has_migration(mig_key):
            await self.mark_migration(
                mig_key,
                {
                    "migrated": False,
                    "preserved_existing_samples": True,
                    "version": ENGINE_VERSION,
                    "completed_at": _now_iso(),
                },
            )
        return {"migrated": False, "already_migrated": True, "version": ENGINE_VERSION, "migration_key": mig_key}

    async def sync_active_engine_version(self) -> dict[str, Any]:
        """Auto-syncs persisted `ai_brain_state` to `ENGINE_VERSION` on boot so stale SQLite rows never override active code."""
        from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR

        now_iso = _now_iso()
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow("SELECT brain_version, payload_json FROM ai_brain_state WHERE id = 1")
                if row:
                    try:
                        payload = json.loads(row["payload_json"] or "{}")
                    except Exception:
                        payload = {}
                    cur_bv = max(ENGINE_VERSION_MAJOR, int(row["brain_version"] or ENGINE_VERSION_MAJOR))
                    if payload.get("version") != ENGINE_VERSION or int(row["brain_version"] or 0) < ENGINE_VERSION_MAJOR:
                        payload["version"] = ENGINE_VERSION
                        payload["engine_version"] = ENGINE_VERSION
                        payload["engine_arch"] = ENGINE_ARCH
                        payload["brain_version"] = cur_bv
                        await conn.execute(
                            "UPDATE ai_brain_state SET brain_version = $1, last_saved_at = $2, payload_json = $3 WHERE id = 1",
                            cur_bv,
                            now_iso,
                            fast_dumps_str(payload),
                        )
            return {"version": ENGINE_VERSION, "synced": True}

        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT brain_version, payload_json FROM ai_brain_state WHERE id = 1")
            row = await cur.fetchone()
            if row:
                try:
                    payload = json.loads(row[1] or "{}")
                except Exception:
                    payload = {}
                cur_bv = max(ENGINE_VERSION_MAJOR, int(row[0] or ENGINE_VERSION_MAJOR))
                if payload.get("version") != ENGINE_VERSION or int(row[0] or 0) < ENGINE_VERSION_MAJOR:
                    payload["version"] = ENGINE_VERSION
                    payload["engine_version"] = ENGINE_VERSION
                    payload["engine_arch"] = ENGINE_ARCH
                    payload["brain_version"] = cur_bv
                    await conn.execute(
                        "UPDATE ai_brain_state SET brain_version = ?, last_saved_at = ?, payload_json = ? WHERE id = 1",
                        (cur_bv, now_iso, fast_dumps_str(payload)),
                    )
                    await conn.commit()
            return {"version": ENGINE_VERSION, "synced": True}
        finally:
            await conn.close()

    async def save_latest_one_click_report(self, report: dict[str, Any]) -> None:
        """Persists the latest 1-Click Train + Blind Test report in SQLite/PG so mobile reloads retain it."""
        now_iso = _now_iso()
        raw_json = fast_dumps_str(report)
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS one_click_reports (
                        id INTEGER PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                await conn.execute(
                    """
                    INSERT INTO one_click_reports (id, payload_json, updated_at)
                    VALUES (1, $1, $2)
                    ON CONFLICT (id) DO UPDATE SET payload_json = $1, updated_at = $2
                    """,
                    raw_json,
                    now_iso,
                )
            return

        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS one_click_reports (
                    id INTEGER PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            await conn.execute(
                "INSERT OR REPLACE INTO one_click_reports (id, payload_json, updated_at) VALUES (1, ?, ?)",
                (raw_json, now_iso),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def load_latest_one_click_report(self) -> dict[str, Any] | None:
        """Loads the persisted 1-Click Train + Blind Test report, automatically stamping active `ENGINE_VERSION`."""
        from app.core.version import ENGINE_VERSION

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                try:
                    row = await conn.fetchrow("SELECT payload_json FROM one_click_reports WHERE id = 1")
                except Exception:
                    row = None
                if not row:
                    return None
                data = json.loads(row["payload_json"])
                data["version"] = ENGINE_VERSION
                data["engine_version"] = ENGINE_VERSION
                return data

        conn = await self._sqlite_conn()
        try:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS one_click_reports (
                    id INTEGER PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur = await conn.execute("SELECT payload_json FROM one_click_reports WHERE id = 1")
            row = await cur.fetchone()
            if not row:
                return None
            data = json.loads(row[0])
            data["version"] = ENGINE_VERSION
            data["engine_version"] = ENGINE_VERSION
            return data
        finally:
            await conn.close()
