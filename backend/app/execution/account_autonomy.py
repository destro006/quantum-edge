"""Unified Per-Account Broker API & Autonomous Rules Service + Enforcement Engine."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from typing import Any
import uuid

from app.brain.storage import BrainStorage
from app.config import settings
from app.execution.ccxt_adapter import test_ccxt_connection
from app.execution.guardrails import calculate_position_size, check_correlation_cluster_guard
from app.execution.leverage import compute_position_telemetry
from app.execution.mt5_adapter import test_mt5_connection
from app.market.instruments import get_instrument

LIVE_EXCHANGE_OPTIONS = ("XM_MT5", "BINANCE_FUTURES", "BYBIT", "OKX")
EXCHANGE_OPTIONS = ("XM_MT5", "BINANCE_FUTURES", "BYBIT", "OKX", "PAPER")

INTENSITY_PRESETS: dict[str, dict[str, Any]] = {
    "SNIPER": {"min_score": 88, "min_rr": 3.0, "cooldown_minutes": 30},
    "BALANCED": {"min_score": 78, "min_rr": 2.2, "cooldown_minutes": 15},
    "ACTIVE": {"min_score": 68, "min_rr": 1.6, "cooldown_minutes": 5},
}

VALID_STYLES = ("SCALP", "INTRADAY", "SWING")
VALID_MARKET_SCOPES = ("ALL", "CRYPTO", "METALS", "FOREX", "INDICES", "CUSTOM")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _vault_secret() -> bytes:
    raw = os.environ.get("QUANTUM_CREDENTIAL_SECRET") or settings.database_path or "quantum-edge-local-vault-v1"
    return hashlib.sha256(raw.encode("utf-8")).digest()


def _keystream(secret: bytes, length: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < length:
        out.extend(hashlib.sha256(secret + ctr.to_bytes(4, "big")).digest())
        ctr += 1
    return bytes(out[:length])


def encrypt_credentials(creds: dict[str, Any]) -> str:
    payload = json.dumps(creds, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    stream = _keystream(_vault_secret(), len(payload))
    cipher = bytes(a ^ b for a, b in zip(payload, stream))
    return "v1:" + base64.urlsafe_b64encode(cipher).decode("ascii")


def decrypt_credentials(blob: str | None) -> dict[str, Any]:
    if not blob:
        return {}
    try:
        token = blob[3:] if blob.startswith("v1:") else blob
        cipher = base64.urlsafe_b64decode(token.encode("ascii"))
        stream = _keystream(_vault_secret(), len(cipher))
        raw = bytes(a ^ b for a, b in zip(cipher, stream)).decode("utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _mask_secret_value(val: str) -> str:
    s = (val or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "•" * max(4, len(s))
    return f"{s[:4]}••••{s[-4:]}"


def mask_credentials(creds: dict[str, Any]) -> dict[str, Any]:
    api_key = str(creds.get("api_key") or "")
    api_secret = str(creds.get("api_secret") or "")
    mt5_login = str(creds.get("mt5_login") or "")
    mt5_password = str(creds.get("mt5_password") or "")
    mt5_server = str(creds.get("mt5_server") or "XMGlobal-MT5 2")
    return {
        "has_api_key": bool(api_key),
        "api_key_masked": _mask_secret_value(api_key),
        "has_api_secret": bool(api_secret),
        "mt5_login": mt5_login,
        "mt5_server": mt5_server,
        "has_mt5_password": bool(mt5_password),
        "sandbox": bool(creds.get("sandbox", False)),
    }


def compute_allocated_budget(account: dict[str, Any]) -> float:
    wallet = max(0.0, float(account.get("wallet_balance_usd", 0.0) or 0.0))
    mode = str(account.get("budget_mode", "FIXED_USD"))
    val = max(0.0, float(account.get("budget_value", 0.0) or 0.0))
    if mode == "BALANCE_PCT":
        pct = min(100.0, val)
        return round(wallet * (pct / 100.0), 2)
    return round(min(val, wallet) if wallet > 0 else 0.0, 2)


def exchange_to_broker_type(exchange: str) -> str:
    ex = str(exchange or "PAPER").upper()
    if ex == "XM_MT5":
        return "XM_MT5"
    if ex in ("BINANCE_FUTURES", "BYBIT", "OKX", "CCXT"):
        return "CCXT"
    return "PAPER"


@dataclass
class AccountExecutionDecision:
    allowed: bool
    reason: str | None = None
    quantity: float = 0.0
    effective_leverage: float = 5.0
    margin_used: float = 0.0
    allocated_budget_usd: float = 0.0
    remaining_budget_usd: float = 0.0
    broker_type: str = "PAPER"


def _extract_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def evaluate_signal_for_account(
    *,
    account: dict[str, Any],
    symbol: str,
    style: str,
    direction: str,
    confidence: int,
    rr_ratio: float,
    entry_price: float,
    stop_loss: float,
    tp2: float,
    open_positions: list[Any],
    daily_pnl_usd: float = 0.0,
    now_ts: float | None = None,
    last_entry_ts: float = 0.0,
    is_quarantined: bool = False,
    is_focus: bool = True,
    news_guard_active: bool = False,
) -> AccountExecutionDecision:
    """Strictly enforce every per-account budget, style, market, preset & concurrency rule."""
    broker_type = exchange_to_broker_type(str(account.get("exchange", "PAPER")))
    allocated = compute_allocated_budget(account)

    if not account.get("is_autonomous_enabled"):
        return AccountExecutionDecision(False, "Otonom Al-Sat bu hesapta kapalı.", broker_type=broker_type, allocated_budget_usd=allocated)

    daily_limit_pct = account.get("daily_loss_limit_pct")
    if daily_limit_pct is not None and float(daily_limit_pct) > 0 and allocated > 0:
        loss_cap_usd = allocated * (float(daily_limit_pct) / 100.0)
        if (-daily_pnl_usd) >= loss_cap_usd:
            return AccountExecutionDecision(
                False,
                f"Günlük maks. zarar kilidi (%{float(daily_limit_pct):.1f}) doldu.",
                allocated_budget_usd=allocated,
                broker_type=broker_type,
            )

    if account.get("news_shield_enabled", True) and news_guard_active:
        return AccountExecutionDecision(False, "Haber Kalkanı (15dk) aktif.", allocated_budget_usd=allocated, broker_type=broker_type)

    if account.get("block_quarantined_pairs", True) and is_quarantined:
        return AccountExecutionDecision(False, f"{symbol} karantinada olduğu için engellendi.", allocated_budget_usd=allocated, broker_type=broker_type)

    if account.get("focus_pairs_only", True) and not is_focus:
        return AccountExecutionDecision(False, f"{symbol} kanıtlı odak pariteler arasında değil.", allocated_budget_usd=allocated, broker_type=broker_type)

    spec = get_instrument(symbol)
    m_scope = str(account.get("market_scope", "ALL")).upper()
    if m_scope == "CRYPTO" and spec.asset_class != "CRYPTO":
        return AccountExecutionDecision(False, f"{symbol} Kripto kapsamı dışında.", allocated_budget_usd=allocated, broker_type=broker_type)
    if m_scope == "METALS" and spec.asset_class != "COMMODITIES":
        return AccountExecutionDecision(False, f"{symbol} Altın / Emtia kapsamı dışında.", allocated_budget_usd=allocated, broker_type=broker_type)
    if m_scope == "FOREX" and spec.asset_class != "FOREX":
        return AccountExecutionDecision(False, f"{symbol} Forex Majörler kapsamı dışında.", allocated_budget_usd=allocated, broker_type=broker_type)
    if m_scope == "INDICES" and spec.asset_class != "INDICES":
        return AccountExecutionDecision(False, f"{symbol} Endeksler kapsamı dışında.", allocated_budget_usd=allocated, broker_type=broker_type)
    if m_scope == "CUSTOM":
        allowed_syms = set(account.get("custom_symbols") or [])
        if spec.symbol not in allowed_syms:
            return AccountExecutionDecision(False, f"{symbol} özel parite listesinde değil.", allocated_budget_usd=allocated, broker_type=broker_type)

    allowed_styles = set(account.get("allowed_styles") or ["SCALP", "INTRADAY"])
    if str(style).upper() not in allowed_styles:
        return AccountExecutionDecision(False, f"{style} stili bu hesapta kapalı.", allocated_budget_usd=allocated, broker_type=broker_type)

    preset_id = str(account.get("intensity_preset", "BALANCED")).upper()
    preset = INTENSITY_PRESETS.get(preset_id, INTENSITY_PRESETS["BALANCED"])
    if int(confidence) < int(preset["min_score"]):
        return AccountExecutionDecision(
            False,
            f"{preset_id} minimum skoru ({preset['min_score']}) altında ({confidence}).",
            allocated_budget_usd=allocated,
            broker_type=broker_type,
        )
    if float(rr_ratio) + 1e-6 < float(preset["min_rr"]):
        return AccountExecutionDecision(
            False,
            f"{preset_id} minimum R:R (1:{preset['min_rr']:.1f}) altında (1:{rr_ratio:.1f}).",
            allocated_budget_usd=allocated,
            broker_type=broker_type,
        )
    if now_ts is not None and last_entry_ts > 0:
        cooldown_sec = int(preset["cooldown_minutes"]) * 60
        if (now_ts - last_entry_ts) < cooldown_sec:
            return AccountExecutionDecision(
                False,
                f"{preset_id} bekleme süresi ({preset['cooldown_minutes']}dk) dolmadı.",
                allocated_budget_usd=allocated,
                broker_type=broker_type,
            )

    if account.get("block_same_direction_duplicate", True):
        for p in open_positions:
            if _extract_attr(p, "symbol") == spec.symbol and _extract_attr(p, "direction") == direction:
                return AccountExecutionDecision(
                    False,
                    f"{spec.symbol} için aynı yönde ({direction}) açık pozisyon zaten var.",
                    allocated_budget_usd=allocated,
                    broker_type=broker_type,
                )


    limit_mode = str(account.get("position_limit_mode", "GLOBAL")).upper()
    limit_count = account.get("position_limit_count")
    safety_cap = account.get("global_safety_cap")
    total_open = len(open_positions)
    pair_open = sum(1 for p in open_positions if _extract_attr(p, "symbol") == spec.symbol)

    if limit_mode == "GLOBAL":
        if limit_count is not None and int(limit_count) > 0 and total_open >= int(limit_count):
            return AccountExecutionDecision(
                False,
                f"Toplu açık işlem limiti ({int(limit_count)}) doldu.",
                allocated_budget_usd=allocated,
                broker_type=broker_type,
            )
    else:  # PER_PAIR
        if limit_count is not None and int(limit_count) > 0 and pair_open >= int(limit_count):
            return AccountExecutionDecision(
                False,
                f"{spec.symbol} için parite başı limit ({int(limit_count)}) doldu.",
                allocated_budget_usd=allocated,
                broker_type=broker_type,
            )
        if safety_cap is not None and int(safety_cap) > 0 and total_open >= int(safety_cap):
            return AccountExecutionDecision(
                False,
                f"Genel güvenlik tavanı ({int(safety_cap)}) doldu.",
                allocated_budget_usd=allocated,
                broker_type=broker_type,
            )

    # Upgrade 6: Currency-cluster (net USD sign) & crypto-beta correlation exposure shield.
    # Runs after user-configured duplicate / global / per-pair / safety-cap limits so those
    # explicit messages keep precedence, but before any budget or sizing math.
    corr_ok, corr_reason = check_correlation_cluster_guard(spec.symbol, direction, open_positions, max_cluster_exposure=2)
    if not corr_ok:
        return AccountExecutionDecision(False, corr_reason, allocated_budget_usd=allocated, broker_type=broker_type)

    used_margin = sum(max(0.0, float(_extract_attr(p, "margin_used", 0.0) or 0.0)) for p in open_positions)
    remaining = max(0.0, allocated - used_margin)
    if allocated <= 0 or remaining < 5.0:
        return AccountExecutionDecision(
            False,
            f"Ayrılan otonom bütçe (${allocated:,.0f}) dolu.",
            allocated_budget_usd=allocated,
            remaining_budget_usd=round(remaining, 2),
            broker_type=broker_type,
        )

    req_max_lev = account.get("max_leverage")
    cap_lev = int(round(float(req_max_lev))) if req_max_lev is not None else 5
    cap_lev = max(1, min(20, cap_lev))

    risk_mode = str(account.get("risk_mode", "RISK_PCT")).upper()
    risk_val = max(0.1, float(account.get("risk_value", 1.0) or 1.0))

    if risk_mode == "FIXED_MARGIN_USD":
        target_margin = max(0.10, min(risk_val, remaining))
        eff_margin_lev = float(cap_lev) if spec.asset_class == "CRYPTO" else 200.0
        target_notional = target_margin * eff_margin_lev
        if spec.asset_class == "CRYPTO":
            qty = round(max(0.0001, target_notional / max(entry_price, 1e-6)), 5)
        elif spec.symbol.startswith("USD"):
            qty = round(max(0.001, target_notional / max(spec.contract_size, 1.0)), 3)
        else:
            qty = round(max(0.001, target_notional / max(spec.contract_size * entry_price, 1.0)), 3)
    else:
        qty = calculate_position_size(
            symbol=spec.symbol,
            equity=allocated,
            risk_pct=min(5.0, risk_val),
            entry_price=entry_price,
            stop_loss=stop_loss,
        )

    tel = compute_position_telemetry(
        spec=spec,
        direction=direction,
        entry_price=entry_price,
        stop_loss=stop_loss,
        tp2=tp2,
        qty=qty,
        pnl=0.0,
        max_leverage=cap_lev,
        requested_leverage=None if req_max_lev is None else cap_lev,
        enforce_safe_buffer=(req_max_lev is None),
        use_mt5_margin_leverage=True,
        account_equity_usd=allocated,
    )

    if tel.margin_used > remaining:
        from app.market.lots import get_lot_meta, normalize_lot

        meta = get_lot_meta(spec.symbol)
        scale = (remaining * 0.97) / max(tel.margin_used, 1e-9)
        min_qty = meta.micro_min_lot
        scaled_raw = qty * scale
        if scaled_raw < min_qty:
            return AccountExecutionDecision(
                False,
                f"Kalan bütçe (${remaining:.2f}) minimum pozisyon teminatı için yetersiz.",
                allocated_budget_usd=allocated,
                remaining_budget_usd=round(remaining, 2),
                broker_type=broker_type,
            )
        qty = normalize_lot(spec.symbol, scaled_raw, allow_micro_sim=True)
        tel = compute_position_telemetry(
            spec=spec,
            direction=direction,
            entry_price=entry_price,
            stop_loss=stop_loss,
            tp2=tp2,
            qty=qty,
            pnl=0.0,
            max_leverage=cap_lev,
            requested_leverage=None if req_max_lev is None else cap_lev,
            enforce_safe_buffer=(req_max_lev is None),
            use_mt5_margin_leverage=True,
            account_equity_usd=allocated,
        )
        if tel.margin_used > remaining + 0.05:
            return AccountExecutionDecision(
                False,
                f"Kalan bütçe (${remaining:.2f}) aşıldı.",
                allocated_budget_usd=allocated,
                remaining_budget_usd=round(remaining, 2),
                broker_type=broker_type,
            )

    return AccountExecutionDecision(
        allowed=True,
        reason=None,
        quantity=qty,
        effective_leverage=float(tel.leverage),
        margin_used=float(tel.margin_used),
        allocated_budget_usd=allocated,
        remaining_budget_usd=round(max(0.0, remaining - tel.margin_used), 2),
        broker_type=broker_type,
    )


class AccountAutonomyService:
    """Persistent multi-account API & autonomous rules manager shared across Pro and /ozel."""

    def __init__(self, storage: BrainStorage | None = None) -> None:
        self._explicit_storage = storage
        self._cooldowns: dict[tuple[str, str], float] = {}

    def _storage(self) -> BrainStorage:
        if self._explicit_storage is not None:
            return self._explicit_storage
        from app.brain.meta_learner import brain_service
        return brain_service.storage

    @staticmethod
    def _serialize(row: dict[str, Any]) -> dict[str, Any]:
        creds = decrypt_credentials(str(row.get("encrypted_credentials") or ""))
        allowed_styles = json.loads(row.get("allowed_styles_json") or '["SCALP","INTRADAY"]')
        custom_symbols = json.loads(row.get("custom_symbols_json") or "[]")
        out = {
            "account_id": str(row["account_id"]),
            "scope": str(row.get("scope", "PRO")),
            "label": str(row["label"]),
            "exchange": str(row["exchange"]),
            "is_autonomous_enabled": bool(row.get("is_autonomous_enabled")),
            "intensity_preset": str(row.get("intensity_preset", "BALANCED")),
            "allowed_styles": allowed_styles if isinstance(allowed_styles, list) else ["SCALP", "INTRADAY"],
            "market_scope": str(row.get("market_scope", "ALL")),
            "custom_symbols": custom_symbols if isinstance(custom_symbols, list) else [],
            "focus_pairs_only": bool(row.get("focus_pairs_only", 1)),
            "budget_mode": str(row.get("budget_mode", "FIXED_USD")),
            "budget_value": float(row.get("budget_value", 100.0)),
            "risk_mode": str(row.get("risk_mode", "RISK_PCT")),
            "risk_value": float(row.get("risk_value", 1.0)),
            "max_leverage": float(row["max_leverage"]) if row.get("max_leverage") is not None else None,
            "position_limit_mode": str(row.get("position_limit_mode", "GLOBAL")),
            "position_limit_count": int(row["position_limit_count"]) if row.get("position_limit_count") is not None else None,
            "global_safety_cap": int(row["global_safety_cap"]) if row.get("global_safety_cap") is not None else None,
            "daily_loss_limit_pct": float(row["daily_loss_limit_pct"]) if row.get("daily_loss_limit_pct") is not None else None,
            "block_same_direction_duplicate": bool(row.get("block_same_direction_duplicate", 1)),
            "block_quarantined_pairs": bool(row.get("block_quarantined_pairs", 1)),
            "news_shield_enabled": bool(row.get("news_shield_enabled", 1)),
            "wallet_balance_usd": float(row.get("wallet_balance_usd", 100.0)),
            "allocated_budget_usd": compute_allocated_budget(row),
            "connection_status": str(row.get("connection_status", "UNVERIFIED")),
            "connection_message": str(row.get("connection_message", "")),
            "credentials_masked": mask_credentials(creds),
            "created_at": str(row.get("created_at") or _now_iso()),
            "updated_at": str(row.get("updated_at") or _now_iso()),
        }
        return out

    @staticmethod
    def _normalize_row(
        payload: dict[str, Any],
        existing: dict[str, Any] | None = None,
        account_id: str | None = None,
    ) -> dict[str, Any]:
        now = _now_iso()
        prev_creds = decrypt_credentials(str(existing.get("encrypted_credentials") or "")) if existing else {}
        in_creds = payload.get("credentials") if isinstance(payload.get("credentials"), dict) else {}

        merged_creds = dict(prev_creds)
        for k in ("api_key", "api_secret", "mt5_login", "mt5_password", "mt5_server", "sandbox"):
            if k in in_creds and in_creds[k] is not None:
                val = in_creds[k]
                if isinstance(val, str) and not val.strip() and k in ("api_key", "api_secret", "mt5_password"):
                    continue
                merged_creds[k] = val

        scope = str(payload.get("scope") or (existing["scope"] if existing else "PRO")).upper()
        if scope not in ("PRO", "PERSONAL", "TEST"):
            scope = "PRO"

        default_ex = "PAPER" if scope == "TEST" else "BINANCE_FUTURES"
        exchange = str(payload.get("exchange") or (existing["exchange"] if existing else default_ex)).upper()
        if exchange not in EXCHANGE_OPTIONS:
            exchange = default_ex
        if scope in ("PRO", "PERSONAL") and exchange == "PAPER":
            raise ValueError(
                "REAL_BROKER_ONLY: PAPER simülasyon hesapları yalnızca Test & Simülasyon (/test) alanında oluşturulabilir."
            )

        preset = str(payload.get("intensity_preset") or (existing["intensity_preset"] if existing else "BALANCED")).upper()
        if preset not in INTENSITY_PRESETS:
            preset = "BALANCED"

        styles_raw = payload.get("allowed_styles")
        if styles_raw is None and existing:
            styles_raw = json.loads(existing.get("allowed_styles_json") or '["SCALP","INTRADAY"]')
        styles = [s for s in (styles_raw or ["SCALP", "INTRADAY"]) if s in VALID_STYLES] or ["INTRADAY"]

        market_scope = str(payload.get("market_scope") or (existing["market_scope"] if existing else "ALL")).upper()
        if market_scope not in VALID_MARKET_SCOPES:
            market_scope = "ALL"

        custom_syms = payload.get("custom_symbols")
        if custom_syms is None and existing:
            custom_syms = json.loads(existing.get("custom_symbols_json") or "[]")
        custom_syms_list = [str(s) for s in (custom_syms or [])]

        budget_mode = str(payload.get("budget_mode") or (existing["budget_mode"] if existing else "FIXED_USD")).upper()
        if budget_mode not in ("FIXED_USD", "BALANCE_PCT"):
            budget_mode = "FIXED_USD"

        risk_mode = str(payload.get("risk_mode") or (existing["risk_mode"] if existing else "RISK_PCT")).upper()
        if risk_mode not in ("RISK_PCT", "FIXED_MARGIN_USD"):
            risk_mode = "RISK_PCT"

        pos_mode = str(payload.get("position_limit_mode") or (existing["position_limit_mode"] if existing else "GLOBAL")).upper()
        if pos_mode not in ("GLOBAL", "PER_PAIR"):
            pos_mode = "GLOBAL"

        pos_count = payload.get("position_limit_count", existing.get("position_limit_count") if existing else 5)
        pos_count_val = int(pos_count) if (pos_count is not None and int(pos_count) > 0) else None

        safety_cap = payload.get("global_safety_cap", existing.get("global_safety_cap") if existing else None)
        safety_cap_val = int(safety_cap) if (safety_cap is not None and int(safety_cap) > 0) else None

        max_lev = payload.get("max_leverage", existing.get("max_leverage") if existing else None)
        max_lev_val = max(1.0, min(20.0, float(max_lev))) if max_lev is not None else None

        daily_loss = payload.get("daily_loss_limit_pct", existing.get("daily_loss_limit_pct") if existing else 5.0)
        daily_loss_val = max(0.5, min(50.0, float(daily_loss))) if daily_loss is not None else None

        wallet_bal = payload.get("wallet_balance_usd")
        if wallet_bal is None:
            wallet_bal = existing["wallet_balance_usd"] if existing else 100.0

        return {
            "account_id": account_id or (existing["account_id"] if existing else f"acct-{uuid.uuid4().hex[:10]}"),
            "scope": scope,
            "label": str(payload.get("label") or (existing["label"] if existing else "Ana Hesap")).strip()[:64] or "Ana Hesap",
            "exchange": exchange,
            "encrypted_credentials": encrypt_credentials(merged_creds),
            "is_autonomous_enabled": bool(
                payload["is_autonomous_enabled"]
                if "is_autonomous_enabled" in payload
                else (existing["is_autonomous_enabled"] if existing else False)
            ),
            "intensity_preset": preset,
            "allowed_styles_json": json.dumps(styles),
            "market_scope": market_scope,
            "custom_symbols_json": json.dumps(custom_syms_list),
            "focus_pairs_only": bool(
                payload["focus_pairs_only"] if "focus_pairs_only" in payload else (existing.get("focus_pairs_only", 1) if existing else True)
            ),
            "budget_mode": budget_mode,
            "budget_value": max(1.0, float(payload.get("budget_value", existing["budget_value"] if existing else 100.0))),
            "risk_mode": risk_mode,
            "risk_value": max(0.1, float(payload.get("risk_value", existing["risk_value"] if existing else 1.0))),
            "max_leverage": max_lev_val,
            "position_limit_mode": pos_mode,
            "position_limit_count": pos_count_val,
            "global_safety_cap": safety_cap_val,
            "daily_loss_limit_pct": daily_loss_val,
            "block_same_direction_duplicate": bool(
                payload["block_same_direction_duplicate"]
                if "block_same_direction_duplicate" in payload
                else (existing.get("block_same_direction_duplicate", 1) if existing else True)
            ),
            "block_quarantined_pairs": bool(
                payload["block_quarantined_pairs"]
                if "block_quarantined_pairs" in payload
                else (existing.get("block_quarantined_pairs", 1) if existing else True)
            ),
            "news_shield_enabled": bool(
                payload["news_shield_enabled"]
                if "news_shield_enabled" in payload
                else (existing.get("news_shield_enabled", 1) if existing else True)
            ),
            "wallet_balance_usd": max(0.0, float(wallet_bal)),
            "connection_status": str(
                payload.get("connection_status")
                or (existing.get("connection_status") if existing else ("CONNECTED" if exchange == "PAPER" else "UNVERIFIED"))
            ),
            "connection_message": str(
                payload.get("connection_message")
                or (existing.get("connection_message") if existing else ("Bağlı · Test Bakiye: $100.00" if exchange == "PAPER" else "Bağlantı henüz test edilmedi."))
            ),
            "created_at": str(existing["created_at"]) if existing else now,
            "updated_at": now,
        }

    async def _sync_personal_config_switch(self) -> None:
        from app.personal.service import default_personal_config, personal_service

        st = self._storage()
        cfg = await st.load_personal_config()
        rows = await st.list_account_profiles(scope="PERSONAL")
        any_enabled = any(bool(r.get("is_autonomous_enabled")) for r in rows)
        if cfg is None:
            cfg = default_personal_config()
            cfg["autonomous_mode"] = any_enabled
            await st.save_personal_config(cfg)
        elif bool(cfg.get("autonomous_mode")) != any_enabled:
            cfg["autonomous_mode"] = any_enabled
            await st.save_personal_config(cfg)
        # Invalidate global personal service cache when running on shared storage
        if self._explicit_storage is None or self._explicit_storage is personal_service._storage():
            personal_service._config_cache = None

    async def list_accounts(self, scope: str = "PRO", ensure_default: bool = True) -> list[dict[str, Any]]:
        st = self._storage()
        sc_u = scope.upper()
        rows = await st.list_account_profiles(scope=sc_u)
        if sc_u in ("PRO", "PERSONAL"):
            # Strictly exclude PAPER accounts from real PRO & PERSONAL workspaces
            real_rows = [r for r in rows if str(r.get("exchange", "")).upper() != "PAPER"]
            return [self._serialize(r) for r in real_rows]
        if not rows and ensure_default and sc_u == "TEST":
            seed = self._normalize_row(
                {
                    "scope": "TEST",
                    "label": "Test & Simülasyon Kasası ($100)",
                    "exchange": "PAPER",
                    "is_autonomous_enabled": False,
                    "intensity_preset": "BALANCED",
                    "allowed_styles": ["SCALP", "INTRADAY"],
                    "market_scope": "ALL",
                    "custom_symbols": [],
                    "focus_pairs_only": True,
                    "block_quarantined_pairs": True,
                    "budget_mode": "FIXED_USD",
                    "budget_value": 100.0,
                    "risk_mode": "RISK_PCT",
                    "risk_value": 1.0,
                    "max_leverage": 5.0,
                    "position_limit_mode": "GLOBAL",
                    "position_limit_count": 5,
                    "wallet_balance_usd": 100.0,
                }
            )
            await st.upsert_account_profile(seed)
            rows = await st.list_account_profiles(scope="TEST")
        return [self._serialize(r) for r in rows]

    async def get_account(self, account_id: str) -> dict[str, Any] | None:
        row = await self._storage().get_account_profile(account_id)
        return self._serialize(row) if row else None

    async def create_account(self, payload: dict[str, Any]) -> dict[str, Any]:
        row = self._normalize_row(payload)
        await self._storage().upsert_account_profile(row)
        if row.get("scope") == "PERSONAL":
            await self._sync_personal_config_switch()
        return self._serialize(row)

    async def update_account(self, account_id: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        st = self._storage()
        existing = await st.get_account_profile(account_id)
        if not existing:
            return None
        row = self._normalize_row(payload, existing=existing, account_id=account_id)
        await st.upsert_account_profile(row)
        if row.get("scope") == "PERSONAL" or existing.get("scope") == "PERSONAL":
            await self._sync_personal_config_switch()
        return self._serialize(row)

    async def delete_account(self, account_id: str) -> bool:
        st = self._storage()
        existing = await st.get_account_profile(account_id)
        deleted = await st.delete_account_profile(account_id)
        if deleted and existing and existing.get("scope") == "PERSONAL":
            await self._sync_personal_config_switch()
        return deleted

    async def toggle_autonomy(self, account_id: str, enabled: bool) -> dict[str, Any] | None:
        row = await self._storage().set_account_autonomy(account_id, enabled)
        if row and row.get("scope") == "PERSONAL":
            await self._sync_personal_config_switch()
        return self._serialize(row) if row else None

    async def test_credentials_preview(self, exchange: str, creds: dict[str, Any]) -> dict[str, Any]:
        ex = str(exchange or "PAPER").upper()
        if ex == "PAPER":
            bal = float(creds.get("wallet_balance_usd") or 100.0)
            return {
                "connected": True,
                "exchange": "PAPER",
                "balance_usd": bal,
                "message": f"Bağlı · Test Bakiye: ${bal:,.2f}",
            }
        if ex == "XM_MT5":
            res = await asyncio.to_thread(
                test_mt5_connection,
                str(creds.get("mt5_login") or ""),
                str(creds.get("mt5_password") or ""),
                str(creds.get("mt5_server") or "XMGlobal-MT5 2"),
            )
            bal = float(res.get("balance_usd") or res.get("equity") or 0.0)
            return {
                "connected": bool(res.get("connected")),
                "exchange": "XM_MT5",
                "balance_usd": bal,
                "message": str(res.get("message") or ""),
            }
        ccxt_res = await test_ccxt_connection(
            exchange=ex.lower(),
            api_key=str(creds.get("api_key") or ""),
            api_secret=str(creds.get("api_secret") or ""),
            sandbox=bool(creds.get("sandbox", False)),
        )
        bal = float(ccxt_res.get("balance_usd") or ccxt_res.get("usdt_balance") or 0.0)
        return {
            "connected": bool(ccxt_res.get("connected")),
            "exchange": ex,
            "balance_usd": bal,
            "message": str(ccxt_res.get("message") or ""),
        }

    async def test_account_connection(self, account_id: str) -> dict[str, Any] | None:
        st = self._storage()
        row = await st.get_account_profile(account_id)
        if not row:
            return None
        creds = decrypt_credentials(str(row.get("encrypted_credentials") or ""))
        creds["wallet_balance_usd"] = row.get("wallet_balance_usd", 100.0)
        res = await self.test_credentials_preview(str(row["exchange"]), creds)
        row["connection_status"] = "CONNECTED" if res["connected"] else "FAILED"
        row["connection_message"] = res["message"]
        if res["connected"] and res["balance_usd"] > 0:
            row["wallet_balance_usd"] = float(res["balance_usd"])
        row["updated_at"] = _now_iso()
        await st.upsert_account_profile(row)
        out = self._serialize(row)
        out["test_result"] = res
        return out

    def get_last_entry_ts(self, account_id: str, symbol: str) -> float:
        return self._cooldowns.get((account_id, symbol), 0.0)

    def mark_entry_ts(self, account_id: str, symbol: str, ts: float) -> None:
        self._cooldowns[(account_id, symbol)] = ts


account_autonomy_service = AccountAutonomyService()
