"""Comprehensive unit & API tests for Unified Broker Accounts & Autonomous Rules."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.brain.storage import BrainStorage
from app.execution.account_autonomy import (
    AccountAutonomyService,
    compute_allocated_budget,
    decrypt_credentials,
    evaluate_signal_for_account,
)
from app.main import app


def _pos(symbol: str, direction: str = "BUY", margin_used: float = 150.0) -> SimpleNamespace:
    return SimpleNamespace(symbol=symbol, direction=direction, margin_used=margin_used)


def test_global_vs_per_pair_limits_and_safety_cap() -> None:
    # 1. GLOBAL mode max 2 blocks 3rd trade across different pairs
    global_acct = {
        "account_id": "acct-g",
        "exchange": "BINANCE_FUTURES",
        "is_autonomous_enabled": True,
        "intensity_preset": "ACTIVE",
        "allowed_styles": ["SCALP", "INTRADAY"],
        "market_scope": "ALL",
        "focus_pairs_only": False,
        "budget_mode": "FIXED_USD",
        "budget_value": 5000.0,
        "wallet_balance_usd": 10000.0,
        "risk_mode": "RISK_PCT",
        "risk_value": 1.0,
        "max_leverage": 5.0,
        "position_limit_mode": "GLOBAL",
        "position_limit_count": 2,
        "block_same_direction_duplicate": False,
        "block_quarantined_pairs": True,
        "news_shield_enabled": True,
    }
    open_pos = [_pos("XAUUSD", "BUY", 200.0), _pos("BTC/USDT", "BUY", 200.0)]
    dec_blocked = evaluate_signal_for_account(
        account=global_acct,
        symbol="ETH/USDT",
        style="INTRADAY",
        direction="BUY",
        confidence=85,
        rr_ratio=2.4,
        entry_price=3000.0,
        stop_loss=2940.0,
        tp2=3144.0,
        open_positions=open_pos,
    )
    assert not dec_blocked.allowed
    assert "Toplu" in (dec_blocked.reason or "")

    # 2. PER_PAIR mode max 2 allows 2 on XAUUSD + 2 on BTC/USDT simultaneously (up to global_safety_cap=4)
    per_pair_acct = {
        **global_acct,
        "position_limit_mode": "PER_PAIR",
        "position_limit_count": 2,
        "global_safety_cap": 4,
    }
    open_two_xau_one_btc = [
        _pos("XAUUSD", "BUY", 100.0),
        _pos("XAUUSD", "BUY", 100.0),
        _pos("BTC/USDT", "BUY", 100.0),
    ]
    # 3rd on XAUUSD must be blocked
    xau_3rd = evaluate_signal_for_account(
        account=per_pair_acct,
        symbol="XAUUSD",
        style="INTRADAY",
        direction="BUY",
        confidence=85,
        rr_ratio=2.4,
        entry_price=2700.0,
        stop_loss=2680.0,
        tp2=2748.0,
        open_positions=open_two_xau_one_btc,
    )
    assert not xau_3rd.allowed
    assert "parite başı" in (xau_3rd.reason or "")

    # 2nd on BTC/USDT is ALLOWED while XAUUSD already holds 2
    btc_2nd = evaluate_signal_for_account(
        account=per_pair_acct,
        symbol="BTC/USDT",
        style="INTRADAY",
        direction="BUY",
        confidence=85,
        rr_ratio=2.4,
        entry_price=90000.0,
        stop_loss=88500.0,
        tp2=93600.0,
        open_positions=open_two_xau_one_btc,
    )
    assert btc_2nd.allowed

    # 5th total across ETH/USDT hits global_safety_cap=4
    four_open = open_two_xau_one_btc + [_pos("BTC/USDT", "BUY", 100.0)]
    cap_hit = evaluate_signal_for_account(
        account=per_pair_acct,
        symbol="ETH/USDT",
        style="INTRADAY",
        direction="BUY",
        confidence=85,
        rr_ratio=2.4,
        entry_price=3000.0,
        stop_loss=2940.0,
        tp2=3144.0,
        open_positions=four_open,
    )
    assert not cap_hit.allowed
    assert "tavan" in (cap_hit.reason or "").lower()


def test_budget_allocation_strict_ceiling_fixed_and_pct() -> None:
    fixed_acct = {
        "exchange": "BINANCE_FUTURES",
        "is_autonomous_enabled": True,
        "intensity_preset": "ACTIVE",
        "allowed_styles": ["INTRADAY"],
        "market_scope": "ALL",
        "focus_pairs_only": False,
        "budget_mode": "FIXED_USD",
        "budget_value": 1000.0,
        "wallet_balance_usd": 10000.0,
        "risk_mode": "FIXED_MARGIN_USD",
        "risk_value": 2500.0,  # tries to request > $1,000 budget; must be strictly capped
        "max_leverage": 5.0,
        "position_limit_mode": "GLOBAL",
        "position_limit_count": 5,
    }
    assert compute_allocated_budget(fixed_acct) == 1000.0

    dec = evaluate_signal_for_account(
        account=fixed_acct,
        symbol="BTC/USDT",
        style="INTRADAY",
        direction="BUY",
        confidence=80,
        rr_ratio=2.0,
        entry_price=80000.0,
        stop_loss=78800.0,
        tp2=82400.0,
        open_positions=[_pos("ETH/USDT", "BUY", 700.0)],  # $300 remaining out of $1,000
    )
    assert dec.allowed
    assert dec.allocated_budget_usd == 1000.0
    assert dec.margin_used <= 300.05

    # When entire $1,000 budget is occupied, a new trade is strictly blocked despite $10,000 wallet balance
    exhausted = evaluate_signal_for_account(
        account=fixed_acct,
        symbol="SOL/USDT",
        style="INTRADAY",
        direction="BUY",
        confidence=85,
        rr_ratio=2.5,
        entry_price=180.0,
        stop_loss=175.0,
        tp2=192.5,
        open_positions=[_pos("ETH/USDT", "BUY", 1000.0)],
    )
    assert not exhausted.allowed

    pct_acct = {**fixed_acct, "budget_mode": "BALANCE_PCT", "budget_value": 25.0}
    assert compute_allocated_budget(pct_acct) == 2500.0


def test_intensity_presets_style_market_and_shields() -> None:
    base = {
        "exchange": "BINANCE_FUTURES",
        "is_autonomous_enabled": True,
        "intensity_preset": "SNIPER",
        "allowed_styles": ["SCALP"],
        "market_scope": "METALS",
        "focus_pairs_only": True,
        "budget_mode": "FIXED_USD",
        "budget_value": 2000.0,
        "wallet_balance_usd": 10000.0,
        "risk_mode": "RISK_PCT",
        "risk_value": 1.0,
        "max_leverage": 5.0,
        "position_limit_mode": "GLOBAL",
        "position_limit_count": 5,
        "daily_loss_limit_pct": 5.0,
        "block_same_direction_duplicate": True,
        "block_quarantined_pairs": True,
        "news_shield_enabled": True,
    }
    # Market scope mismatch (BTC vs METALS)
    assert not evaluate_signal_for_account(
        account=base,
        symbol="BTC/USDT",
        style="SCALP",
        direction="BUY",
        confidence=92,
        rr_ratio=3.5,
        entry_price=90000.0,
        stop_loss=88500.0,
        tp2=95250.0,
        open_positions=[],
    ).allowed

    # SNIPER rejects score 84 (< 88) & R:R 2.5 (< 3.0) & cooldown < 30m
    assert not evaluate_signal_for_account(
        account=base,
        symbol="XAUUSD",
        style="SCALP",
        direction="BUY",
        confidence=84,
        rr_ratio=3.2,
        entry_price=2700.0,
        stop_loss=2685.0,
        tp2=2748.0,
        open_positions=[],
    ).allowed
    assert not evaluate_signal_for_account(
        account=base,
        symbol="XAUUSD",
        style="SCALP",
        direction="BUY",
        confidence=90,
        rr_ratio=2.6,
        entry_price=2700.0,
        stop_loss=2685.0,
        tp2=2739.0,
        open_positions=[],
    ).allowed
    assert not evaluate_signal_for_account(
        account=base,
        symbol="XAUUSD",
        style="SCALP",
        direction="BUY",
        confidence=90,
        rr_ratio=3.2,
        entry_price=2700.0,
        stop_loss=2685.0,
        tp2=2748.0,
        open_positions=[],
        now_ts=10000.0,
        last_entry_ts=9200.0,  # 800s < 1800s (30m)
    ).allowed

    # SNIPER passes when >= 88, >= 3.0 R:R, cooldown >= 30m, SCALP, METALS
    ok_sniper = evaluate_signal_for_account(
        account=base,
        symbol="XAUUSD",
        style="SCALP",
        direction="BUY",
        confidence=90,
        rr_ratio=3.2,
        entry_price=2700.0,
        stop_loss=2685.0,
        tp2=2748.0,
        open_positions=[],
        now_ts=10000.0,
        last_entry_ts=7000.0,
    )
    assert ok_sniper.allowed

    # BALANCED allows score 79 & RR 2.25; ACTIVE allows score 69 & RR 1.65
    assert evaluate_signal_for_account(
        account={**base, "intensity_preset": "BALANCED"},
        symbol="XAUUSD",
        style="SCALP",
        direction="BUY",
        confidence=79,
        rr_ratio=2.25,
        entry_price=2700.0,
        stop_loss=2685.0,
        tp2=2734.0,
        open_positions=[],
    ).allowed
    assert evaluate_signal_for_account(
        account={**base, "intensity_preset": "ACTIVE"},
        symbol="XAUUSD",
        style="SCALP",
        direction="BUY",
        confidence=69,
        rr_ratio=1.65,
        entry_price=2700.0,
        stop_loss=2685.0,
        tp2=2725.0,
        open_positions=[],
    ).allowed

    # Quarantine & News Shield & Daily Loss Lock
    assert not evaluate_signal_for_account(
        account=base,
        symbol="XAUUSD",
        style="SCALP",
        direction="BUY",
        confidence=92,
        rr_ratio=3.4,
        entry_price=2700.0,
        stop_loss=2685.0,
        tp2=2750.0,
        open_positions=[],
        is_quarantined=True,
    ).allowed
    assert not evaluate_signal_for_account(
        account=base,
        symbol="XAUUSD",
        style="SCALP",
        direction="BUY",
        confidence=92,
        rr_ratio=3.4,
        entry_price=2700.0,
        stop_loss=2685.0,
        tp2=2750.0,
        open_positions=[],
        news_guard_active=True,
    ).allowed
    assert not evaluate_signal_for_account(
        account=base,
        symbol="XAUUSD",
        style="SCALP",
        direction="BUY",
        confidence=92,
        rr_ratio=3.4,
        entry_price=2700.0,
        stop_loss=2685.0,
        tp2=2750.0,
        open_positions=[],
        daily_pnl_usd=-120.0,  # > 5% of $2,000 ($100)
    ).allowed


@pytest.mark.asyncio
async def test_account_persistence_encryption_and_crud_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = BrainStorage(db_path=str(tmp_path / "accounts_test.db"), database_url="")
    await storage.init()
    try:
        svc = AccountAutonomyService(storage=storage)
        created = await svc.create_account(
            {
                "scope": "PRO",
                "label": "Binance Main",
                "exchange": "BINANCE_FUTURES",
                "credentials": {"api_key": "bn_live_key_12345678", "api_secret": "bn_secret_abcdef"},
                "is_autonomous_enabled": True,
                "intensity_preset": "SNIPER",
                "allowed_styles": ["INTRADAY", "SWING"],
                "market_scope": "CRYPTO",
                "budget_mode": "FIXED_USD",
                "budget_value": 1500.0,
                "position_limit_mode": "PER_PAIR",
                "position_limit_count": 2,
                "global_safety_cap": 6,
            }
        )
        assert created["credentials_masked"]["has_api_key"] is True
        assert created["credentials_masked"]["api_key_masked"].startswith("bn_l")
        assert "12345678" not in str(created)

        raw_row = await storage.get_account_profile(created["account_id"])
        assert raw_row is not None
        assert "bn_secret_abcdef" not in raw_row["encrypted_credentials"]
        assert decrypt_credentials(raw_row["encrypted_credentials"])["api_secret"] == "bn_secret_abcdef"

        # Update without re-entering secrets preserves encrypted secrets
        updated = await svc.update_account(
            created["account_id"],
            {"label": "Binance Main v2", "credentials": {"api_key": "", "api_secret": ""}},
        )
        assert updated is not None
        assert updated["label"] == "Binance Main v2"
        raw_after = await storage.get_account_profile(created["account_id"])
        assert decrypt_credentials(raw_after["encrypted_credentials"])["api_secret"] == "bn_secret_abcdef"

        # Scope isolation between PRO and PERSONAL
        assert len(await svc.list_accounts("PERSONAL", ensure_default=False)) == 0
        assert len(await svc.list_accounts("PRO", ensure_default=False)) == 1

        # HTTP API CRUD + Toggle roundtrip via FastAPI TestClient
        import app.api.accounts as accounts_api_mod

        monkeypatch.setattr(accounts_api_mod, "account_autonomy_service", svc)
        client = TestClient(app)

        g = client.get("/api/accounts?scope=PRO")
        assert g.status_code == 200
        assert len(g.json()["accounts"]) == 1

        p = client.patch(
            f"/api/accounts/{created['account_id']}/toggle-autonomy",
            json={"enabled": False},
        )
        assert p.status_code == 200
        assert p.json()["account"]["is_autonomous_enabled"] is False

        t = client.post(
            "/api/accounts/test-preview",
            json={"exchange": "PAPER", "credentials": {"wallet_balance_usd": 4250.0}},
        )
        assert t.status_code == 200
        assert t.json()["connected"] is True
        assert t.json()["balance_usd"] == 4250.0
    finally:
        await storage.close()
