"""Self-Updating Capability Introspector, Canonical UI Spotlight Map & Proactive System Doctor."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import time
from typing import Any

from fastapi import FastAPI
from fastapi.routing import APIRoute

from app.ai.intelligence import ai_intelligence
from app.ai.news_feed import get_economic_calendar
from app.brain.cost_model import real_cost_model
from app.brain.meta_learner import brain_service
from app.execution.account_autonomy import (
    EXCHANGE_OPTIONS,
    INTENSITY_PRESETS,
    account_autonomy_service,
    compute_allocated_budget,
)
from app.execution.ccxt_adapter import live_order_guard_status
from app.execution.guardrails import check_correlation_cluster_guard
from app.execution.paper_broker import paper_broker
from app.market.feed import FeedUnavailableError, market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.personal.service import (
    ALLOWED_INDICATOR_TYPES,
    ALLOWED_TIMEFRAMES,
    SENSITIVITY_CHOICES,
    default_strategy_params,
    personal_service,
)
from app.services.engine_loop import analyze_pair
from app.services.perf_monitor import event_loop_monitor

# Canonical cross-route UI spotlight registry (`[data-ai-target="..."]`)
UI_TARGETS: dict[str, dict[str, Any]] = {
    "api-credentials-group-1": {
        "pro": {
            "route": "/",
            "tab": "execution",
            "accordion_group": 1,
            "target_id": "api-credentials-group-1",
            "title_tr": "Borsa & API Anahtar Girişi",
        },
        "personal": {
            "route": "/ozel",
            "drawer": "trades",
            "drawer_subtab": "accounts",
            "accordion_group": 1,
            "target_id": "api-credentials-group-1",
            "title_tr": "Kişisel Borsa & API Anahtar Girişi",
        },
    },
    "runtime-keys-panel": {
        "pro": {
            "route": "/",
            "tab": "execution",
            "expand_advanced_legacy": True,
            "target_id": "runtime-keys-panel",
            "title_tr": "Groq / Gemini & Küresel API Anahtarları",
        },
    },
    "whatsapp-qr-card": {
        "pro": {
            "route": "/",
            "tab": "whatsapp",
            "target_id": "whatsapp-qr-card",
            "title_tr": "WhatsApp QR Eşleştirme Köprüsü",
        },
    },
    "kill-switch-control": {
        "pro": {
            "route": "/",
            "tab": "execution",
            "expand_advanced_legacy": True,
            "target_id": "kill-switch-control",
            "title_tr": "Acil Durdur (Master Kill Switch)",
        },
    },
    "brain-reset-btn": {
        "pro": {
            "route": "/",
            "tab": "veteran",
            "open_veteran_tools": True,
            "target_id": "brain-reset-btn",
            "title_tr": "AI Eğitim Profillerini Sıfırla",
        },
    },
    "sim-trial-reset-btn": {
        "pro": {
            "route": "/test",
            "tab": "simulation",
            "target_id": "sim-trial-reset-btn",
            "title_tr": "72 Saatlik Denemeyi Sıfırla",
        },
        "test": {
            "route": "/test",
            "target_id": "sim-trial-reset-btn",
            "title_tr": "72 Saatlik Denemeyi Sıfırla",
        },
    },
    "account-delete-btn": {
        "pro": {
            "route": "/",
            "tab": "execution",
            "accordion_group": 1,
            "target_id": "account-delete-btn",
            "title_tr": "Borsa Hesabını Sil",
        },
        "personal": {
            "route": "/ozel",
            "drawer": "trades",
            "drawer_subtab": "accounts",
            "accordion_group": 1,
            "target_id": "account-delete-btn",
            "title_tr": "Kişisel Borsa Hesabını Sil",
        },
    },
    "focus-filter-row": {
        "pro": {
            "route": "/",
            "tab": "execution",
            "accordion_group": 3,
            "target_id": "focus-filter-row",
            "title_tr": "Kanıtlı Odak Parite Filtresi",
        },
        "personal": {
            "route": "/ozel",
            "drawer": "trades",
            "drawer_subtab": "accounts",
            "accordion_group": 3,
            "target_id": "focus-filter-row",
            "title_tr": "Kanıtlı Odak Parite Filtresi",
        },
    },
    "quarantine-shield-row": {
        "pro": {
            "route": "/",
            "tab": "execution",
            "accordion_group": 5,
            "target_id": "quarantine-shield-row",
            "title_tr": "Karantina Kalkanı",
        },
        "personal": {
            "route": "/ozel",
            "drawer": "trades",
            "drawer_subtab": "accounts",
            "accordion_group": 5,
            "target_id": "quarantine-shield-row",
            "title_tr": "Karantina Kalkanı",
        },
    },
    "dock-quarantine-badge": {
        "personal": {
            "route": "/ozel",
            "mobile_sheet": "personal_action",
            "target_id": "dock-quarantine-badge",
            "title_tr": "Karantina Koruması Uyarısı",
        },
    },
    "leverage-selector": {
        "pro": {
            "route": "/",
            "tab": "terminal",
            "mobile_sheet": "confluence",
            "target_id": "leverage-selector",
            "title_tr": "Güvenli Kaldıraç Seçici",
        },
        "personal": {
            "route": "/ozel",
            "mobile_sheet": "personal_action",
            "target_id": "leverage-selector",
            "title_tr": "Kişisel Kaldıraç Seçici",
        },
    },
    "autonomy-preset-group-2": {
        "pro": {
            "route": "/",
            "tab": "execution",
            "accordion_group": 2,
            "target_id": "autonomy-preset-group-2",
            "title_tr": "Strateji Yoğunluğu & İşlem Stili",
        },
        "personal": {
            "route": "/ozel",
            "drawer": "trades",
            "drawer_subtab": "accounts",
            "accordion_group": 2,
            "target_id": "autonomy-preset-group-2",
            "title_tr": "Strateji Yoğunluğu & İşlem Stili",
        },
    },
    "autonomy-budget-group-4": {
        "pro": {
            "route": "/",
            "tab": "execution",
            "accordion_group": 4,
            "target_id": "autonomy-budget-group-4",
            "title_tr": "Otonom Bütçe, Risk & Kaldıraç",
        },
        "personal": {
            "route": "/ozel",
            "drawer": "trades",
            "drawer_subtab": "accounts",
            "accordion_group": 4,
            "target_id": "autonomy-budget-group-4",
            "title_tr": "Otonom Bütçe, Risk & Kaldıraç",
        },
    },
    "ozel-autonomous-switch": {
        "personal": {
            "route": "/ozel",
            "target_id": "ozel-autonomous-switch",
            "title_tr": "Manuel / Otonom Mod Anahtarı",
        },
    },
    "ozel-param-btn": {
        "personal": {
            "route": "/ozel",
            "target_id": "ozel-param-btn",
            "title_tr": "Parametre & İndikatör Oluşturucu",
        },
    },
    "ozel-strategy-test-btn": {
        "personal": {
            "route": "/ozel",
            "drawer": "strategy",
            "target_id": "ozel-strategy-test-btn",
            "title_tr": "Kişisel Walk-Forward Strateji Testi",
        },
    },
    "brain-backup-btn": {
        "pro": {
            "route": "/",
            "tab": "veteran",
            "open_veteran_tools": True,
            "target_id": "brain-backup-btn",
            "title_tr": "AI Beyin Yedekleme (.JSON)",
        },
    },
    "audit-report-btn": {
        "pro": {
            "route": "/",
            "tab": "veteran",
            "open_veteran_tools": True,
            "target_id": "audit-report-btn",
            "title_tr": "Performans & Denetim Raporu (.TXT)",
        },
    },
    "alert-cooldown-selector": {
        "pro": {
            "route": "/",
            "open_mobile_settings": True,
            "target_id": "alert-cooldown-selector",
            "title_tr": "Bildirim Sıklığı & Android Uyarı Ayarları",
        },
        "personal": {
            "route": "/ozel",
            "open_mobile_settings": True,
            "target_id": "alert-cooldown-selector",
            "title_tr": "Bildirim Sıklığı & Android Uyarı Ayarları",
        },
        "test": {
            "route": "/test",
            "open_mobile_settings": True,
            "target_id": "alert-cooldown-selector",
            "title_tr": "Bildirim Sıklığı & Android Uyarı Ayarları",
        },
    },
    "direct-apk-download-btn": {
        "pro": {
            "route": "/indir",
            "target_id": "direct-apk-download-btn",
            "title_tr": "Doğrudan Android .APK İndir & QR",
        },
    },
}

INDICATOR_CAPABILITY_BOUNDS: dict[str, dict[str, Any]] = {
    "EMA": {"label_tr": "Üssel Hareketli Ortalama (EMA)", "multi_instance": True, "params": {"period": [2, 500, 20]}},
    "SMA": {"label_tr": "Basit Hareketli Ortalama (SMA)", "multi_instance": True, "params": {"period": [2, 500, 50]}},
    "SUPERTREND": {"label_tr": "Supertrend", "multi_instance": False, "params": {"period": [3, 50, 10], "multiplier": [0.5, 8.0, 3.0]}},
    "RSI": {"label_tr": "RSI Osilatörü", "multi_instance": False, "params": {"period": [2, 50, 14], "upper": [55, 95, 70], "lower": [5, 45, 30]}},
    "RSI_BANDS": {"label_tr": "RSI Bantları", "multi_instance": False, "params": {"period": [2, 50, 14], "upper": [55, 95, 70], "lower": [5, 45, 30]}},
    "BOLLINGER": {"label_tr": "Bollinger Bantları", "multi_instance": False, "params": {"period": [5, 100, 20], "std": [0.5, 4.5, 2.0]}},
    "STOCH_RSI": {"label_tr": "Stoch RSI", "multi_instance": False, "params": {"rsi_period": [5, 50, 14], "k_period": [1, 20, 3], "d_period": [1, 20, 3]}},
    "MACD": {"label_tr": "MACD", "multi_instance": False, "params": {"fast": [2, 50, 12], "slow": [4, 100, 26], "signal": [2, 30, 9]}},
    "VWAP": {"label_tr": "VWAP", "multi_instance": False, "params": {}},
    "ATR": {"label_tr": "ATR Volatilite", "multi_instance": False, "params": {"period": [2, 100, 14]}},
    "SMC_OB": {"label_tr": "Kurumsal Emir Blokları (OB)", "multi_instance": False, "params": {}},
    "SMC_FVG": {"label_tr": "Adil Değer Boşlukları (FVG)", "multi_instance": False, "params": {}},
    "SMC_LIQ": {"label_tr": "Seans Likidite Seviyeleri", "multi_instance": False, "params": {}},
}


def build_spotlight_directive(
    target_key: str,
    reason_tr: str,
    workspace: str = "PRO",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve a canonical `VisualSpotlightDirective` tailored to the user's current or target workspace."""
    entry = UI_TARGETS.get(target_key) or {}
    ws_up = str(workspace).upper()
    ws_key = "test" if ws_up == "TEST" else ("personal" if ws_up == "PERSONAL" else "pro")
    template = dict(
        entry.get(ws_key)
        or entry.get("pro")
        or entry.get("personal")
        or entry.get("test")
        or {
            "route": "/test" if ws_key == "test" else ("/ozel" if ws_key == "personal" else "/"),
            "target_id": target_key,
            "title_tr": "İlgili Kontrol Alanı",
        }
    )
    directive: dict[str, Any] = {
        "route": template.get("route", "/"),
        "tab": template.get("tab"),
        "mobile_sheet": template.get("mobile_sheet"),
        "drawer": template.get("drawer"),
        "drawer_subtab": template.get("drawer_subtab"),
        "accordion_group": template.get("accordion_group"),
        "expand_advanced_legacy": bool(template.get("expand_advanced_legacy", False)),
        "open_veteran_tools": bool(template.get("open_veteran_tools", False)),
        "open_mobile_settings": bool(template.get("open_mobile_settings", False)),
        "target_id": template.get("target_id", target_key),
        "title_tr": template.get("title_tr", "Kontrol Noktası"),
        "reason_tr": reason_tr,
    }
    if overrides:
        directive.update({k: v for k, v in overrides.items() if v is not None})
    return directive


class CapabilityIntrospector:
    """Runtime self-updating capability & OpenAPI schema introspector + live system doctor."""

    def __init__(self) -> None:
        self._app: FastAPI | None = None
        self._cached_routes: list[dict[str, Any]] = []
        self._introspected_at: str = ""

    def bind_app(self, app: FastAPI) -> None:
        self._app = app
        self.refresh_openapi_catalog()

    def refresh_openapi_catalog(self) -> list[dict[str, Any]]:
        if self._app is None:
            return self._cached_routes
        routes: list[dict[str, Any]] = []
        for route in self._app.routes:
            if not isinstance(route, APIRoute):
                continue
            methods = sorted(m for m in (route.methods or set()) if m not in ("HEAD", "OPTIONS"))
            body_fields: list[str] = []
            if route.body_field is not None:
                model_cls = getattr(route.body_field, "type_", None)
                if hasattr(model_cls, "model_fields"):
                    body_fields = list(model_cls.model_fields.keys())
            routes.append(
                {
                    "path": route.path,
                    "methods": methods,
                    "name": route.name,
                    "tags": list(route.tags or []),
                    "body_fields": body_fields,
                }
            )
        self._cached_routes = routes
        self._introspected_at = datetime.now(timezone.utc).isoformat()
        return routes

    def get_capabilities(self) -> dict[str, Any]:
        if self._app is not None and not self._cached_routes:
            self.refresh_openapi_catalog()
        return {
            "introspected_at": self._introspected_at or datetime.now(timezone.utc).isoformat(),
            "instruments": [
                {
                    "symbol": spec.symbol,
                    "display_name": spec.display_name,
                    "asset_class": spec.asset_class,
                    "engine_key": spec.engine_key,
                    "decimals": spec.decimals,
                    "max_spread_pips": spec.max_spread_pips,
                }
                for spec in INSTRUMENTS.values()
            ],
            "allowed_timeframes": list(ALLOWED_TIMEFRAMES),
            "allowed_indicators": {
                itype: INDICATOR_CAPABILITY_BOUNDS.get(itype, {"label_tr": itype, "params": {}})
                for itype in sorted(ALLOWED_INDICATOR_TYPES)
            },
            "sensitivity_choices": sorted(SENSITIVITY_CHOICES),
            "strategy_param_defaults": default_strategy_params(),
            "intensity_presets": dict(INTENSITY_PRESETS),
            "exchanges": list(EXCHANGE_OPTIONS),
            "ui_targets": list(UI_TARGETS.keys()),
            "api_route_count": len(self._cached_routes),
            "api_routes": self._cached_routes,
        }

    async def assemble_live_snapshot(
        self,
        ui_context: dict[str, Any] | None = None,
        learned_rules: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        from app.simulation.test_workspace import test_workspace_service

        ctx = ui_context or {}
        route = str(ctx.get("route") or "/")
        raw_ws = str(ctx.get("workspace") or "").upper()
        if "/test" in route or raw_ws == "TEST":
            workspace = "TEST"
        elif "/ozel" in route or raw_ws == "PERSONAL":
            workspace = "PERSONAL"
        else:
            workspace = "PRO"

        pers_cfg = await personal_service.get_config()
        test_state = await test_workspace_service.get_state()
        test_cfg = test_state.get("config") or {}
        test_summary = test_state.get("summary") or {}
        default_sym = (
            test_cfg.get("default_symbol", "XAUUSD")
            if workspace == "TEST"
            else (pers_cfg.get("default_symbol", "XAUUSD") if workspace == "PERSONAL" else "XAUUSD")
        )
        raw_sym = str(ctx.get("symbol") or default_sym)
        try:
            spec = get_instrument(raw_sym)
        except KeyError:
            spec = get_instrument("XAUUSD")

        tf = str(
            ctx.get("timeframe")
            or (
                test_cfg.get("default_timeframe", "5m")
                if workspace == "TEST"
                else (pers_cfg.get("default_timeframe", "5m") if workspace == "PERSONAL" else "15m")
            )
        )
        if tf not in ALLOWED_TIMEFRAMES:
            tf = "15m"

        tick_dict: dict[str, Any] | None = None
        try:
            tick_dict = (await market_feed.get_latest_tick(spec.symbol)).model_dump()
        except FeedUnavailableError:
            tick_dict = None
        tradeable, feed_reason = market_feed.is_tradeable(spec.symbol)

        pro_open = [p.model_dump() for p in await paper_broker.list_positions(status="OPEN")]
        guardrails = (await paper_broker.get_guardrails()).model_dump()
        pers_open = await personal_service._storage().load_personal_trades(status="OPEN", limit=40)
        test_open = list(test_state.get("open_trades") or [])
        pro_accts = await account_autonomy_service.list_accounts(scope="PRO", ensure_default=True)
        pers_accts = await account_autonomy_service.list_accounts(scope="PERSONAL", ensure_default=True)

        active_inds = [
            {
                "id": i["id"],
                "type": i["type"],
                "params": i.get("params", {}),
            }
            for i in (pers_cfg.get("indicators_config") or [])
            if i.get("enabled")
        ]

        brain_state = brain_service.build_brain_state()
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "workspace": workspace,
            "route": route,
            "active_tab": ctx.get("active_tab", "terminal"),
            "symbol": spec.symbol,
            "display_name": spec.display_name,
            "timeframe": tf,
            "tick": tick_dict,
            "feed_tradeable": tradeable,
            "feed_reason": feed_reason,
            "pair_tier": str(brain_service.pruner.tier_for(spec.symbol)),
            "is_quarantined": bool(brain_service.pruner.is_quarantined(spec.symbol)),
            "is_focus": bool(brain_service.pruner.is_focus(spec.symbol)),
            "focus_pairs": brain_state.get("focus_pairs", []),
            "quarantined_pairs": brain_state.get("quarantined_pairs", []),
            "scorecard": brain_state.get("forward_test_scorecard", {}),
            "personal_config": {
                "enabled_pairs": pers_cfg.get("enabled_pairs", []),
                "autonomous_mode": bool(pers_cfg.get("autonomous_mode", False)),
                "execution_mode": pers_cfg.get("execution_mode", "PAPER"),
                "risk_pct": pers_cfg.get("risk_pct", 0.5),
                "max_leverage": pers_cfg.get("max_leverage", 3),
                "order_budget_usd": pers_cfg.get("order_budget_usd", 100.0),
                "ai_support_enabled": bool(pers_cfg.get("ai_support_enabled", False)),
                "ai_filter_in_autonomous": bool(pers_cfg.get("ai_filter_in_autonomous", False)),
                "active_indicators": active_inds,
                "strategy_params": pers_cfg.get("strategy_params", {}),
            },
            "open_positions": {
                "pro_count": len(pro_open),
                "pro_symbols": [p["symbol"] for p in pro_open],
                "personal_count": len(pers_open),
                "personal_symbols": [p["symbol"] for p in pers_open],
                "test_count": len(test_open),
                "test_symbols": [p["symbol"] for p in test_open],
            },
            "test_wallet": {
                "equity_usd": float(test_summary.get("equity_usd", 100.0)),
                "current_balance_usd": float(test_summary.get("current_balance_usd", 100.0)),
                "unrealized_pnl_usd": float(test_summary.get("unrealized_pnl_usd", 0.0)),
                "autonomous_enabled": bool(test_cfg.get("autonomous_enabled", False)),
            },
            "guardrails": {
                "kill_switch_active": bool(guardrails.get("kill_switch_active", False)),
                "auto_execute_enabled": bool(guardrails.get("auto_execute_enabled", False)),
                "max_leverage": guardrails.get("max_leverage", 5),
            },
            "accounts": {
                "PRO": [
                    {
                        "account_id": a["account_id"],
                        "label": a["label"],
                        "exchange": a["exchange"],
                        "is_autonomous_enabled": a["is_autonomous_enabled"],
                        "intensity_preset": a["intensity_preset"],
                        "allocated_budget_usd": a["allocated_budget_usd"],
                        "focus_pairs_only": a["focus_pairs_only"],
                        "block_quarantined_pairs": a["block_quarantined_pairs"],
                    }
                    for a in pro_accts
                ],
                "PERSONAL": [
                    {
                        "account_id": a["account_id"],
                        "label": a["label"],
                        "exchange": a["exchange"],
                        "is_autonomous_enabled": a["is_autonomous_enabled"],
                        "intensity_preset": a["intensity_preset"],
                        "allocated_budget_usd": a["allocated_budget_usd"],
                        "focus_pairs_only": a["focus_pairs_only"],
                        "block_quarantined_pairs": a["block_quarantined_pairs"],
                    }
                    for a in pers_accts
                ],
            },
            "live_order_guard": live_order_guard_status(),
            "event_loop": event_loop_monitor.metrics(),
            "learned_rules_count": len(learned_rules or []),
        }

    async def diagnose_system_or_pair(
        self,
        symbol: str | None = None,
        workspace: str = "PRO",
        timeframe: str | None = None,
    ) -> dict[str, Any]:
        """Proactive real-time gate-by-gate diagnostic doctor ('Neden işlem açmadı?')."""
        ws = "PERSONAL" if str(workspace).upper() == "PERSONAL" else "PRO"
        pers_cfg = await personal_service.get_config()
        target_sym = symbol or (pers_cfg.get("default_symbol", "XAUUSD") if ws == "PERSONAL" else "XAUUSD")
        try:
            spec = get_instrument(target_sym)
        except KeyError:
            spec = get_instrument("XAUUSD")

        tf = timeframe or (pers_cfg.get("default_timeframe", "5m") if ws == "PERSONAL" else "15m")
        if tf not in ALLOWED_TIMEFRAMES:
            tf = "15m"
        style = "SCALP" if tf in ("1m", "5m") else ("SWING" if tf in ("4h", "1d") else "INTRADAY")

        gates: list[dict[str, Any]] = []
        quick_fixes: list[dict[str, Any]] = []
        blocking_reasons: list[str] = []

        # 1. Feed & Spread Gate
        tick = None
        try:
            tick = await market_feed.get_latest_tick(spec.symbol)
        except FeedUnavailableError:
            tick = None
        tradeable, feed_reason = market_feed.is_tradeable(spec.symbol)
        auto_feed_ok, auto_feed_reason = market_feed.can_autonomous_execute(spec.symbol)
        if tick is not None and (tick.status == "MARKET_CLOSED" or not getattr(tick, "market_open", True)):
            reopen_lbl = getattr(tick, "reopens_at_tr", "") or "Pazar akşamı"
            weekend_msg = (
                f"🌙 Küresel Altın/Forex piyasası şu an hafta sonu tatilinde "
                f"(Son Kapanış: {tick.price:.{spec.decimals}f} · Açılış: {reopen_lbl}). "
                "Kripto paritelerde 7/24 canlı işlem yapabilir veya 🧪 Test & Simülasyon alanında strateji testi çalıştırabilirsiniz."
            )
            gates.append(
                {
                    "id": "feed",
                    "label_tr": "Piyasa Seans Durumu (Hafta Sonu)",
                    "status": "BLOCKED",
                    "detail_tr": weekend_msg,
                }
            )
            blocking_reasons.append(weekend_msg)
        elif not tradeable or tick is None:
            gates.append(
                {
                    "id": "feed",
                    "label_tr": "Canlı Fiyat & Veri Akışı",
                    "status": "BLOCKED",
                    "detail_tr": f"{spec.symbol} veri akışı şu an uygun değil ({feed_reason or 'DISCONNECTED'}).",
                }
            )
            blocking_reasons.append(f"{spec.symbol} canlı veri akışı bağlı değil ({feed_reason or 'DISCONNECTED'}).")
        else:
            spread_ok = float(tick.spread_pips) <= float(spec.max_spread_pips) * 1.25
            st_code = "PASS" if (auto_feed_ok and spread_ok) else "WARN"
            gates.append(
                {
                    "id": "feed",
                    "label_tr": "Canlı Fiyat & Spread Kapısı",
                    "status": st_code,
                    "detail_tr": (
                        f"Durum: {tick.status} ({tick.source}) · Fiyat: {tick.price:.{spec.decimals}f} · "
                        f"Spread: {tick.spread_pips:.1f}p / Maks {spec.max_spread_pips:.1f}p"
                    ),
                }
            )
            if not auto_feed_ok:
                blocking_reasons.append(f"Otonom emir için gerçek zamanlı spot akış gerekli ({auto_feed_reason}).")

        # 2. Quarantine & Focus Tier Gate
        tier = str(brain_service.pruner.tier_for(spec.symbol))
        is_quar = bool(brain_service.pruner.is_quarantined(spec.symbol))
        is_focus = bool(brain_service.pruner.is_focus(spec.symbol))
        if is_quar:
            gates.append(
                {
                    "id": "tier",
                    "label_tr": "Walk-Forward Kalite & Karantina",
                    "status": "BLOCKED",
                    "detail_tr": f"{spec.symbol} negatif Walk-Forward beklentisi nedeniyle KARANTİNA (⏸️) korumasında.",
                }
            )
            blocking_reasons.append(f"{spec.symbol} karantina listesinde olduğu için otonom girişler kilitli.")
            quick_fixes.append(
                {
                    "label_tr": "Odak Pariteye Geç (XAUUSD)",
                    "kind": "command",
                    "command": "XAUUSD grafiğine geç",
                }
            )
            quick_fixes.append(
                {
                    "label_tr": "Karantina Kalkanını Göster",
                    "kind": "spotlight",
                    "spotlight": build_spotlight_directive(
                        "quarantine-shield-row",
                        f"{spec.symbol} Walk-Forward testinde negatif beklenti ürettiği için Karantina Kalkanı devrede.",
                        workspace=ws,
                    ),
                }
            )
        else:
            gates.append(
                {
                    "id": "tier",
                    "label_tr": "Walk-Forward Kalite Katmanı",
                    "status": "PASS" if is_focus else "WARN",
                    "detail_tr": f"Katman: {tier} ({'⭐ Kanıtlı Odak Parite' if is_focus else 'Standart İzleme'}).",
                }
            )

        # 3. Account Autonomy, Budget & Cooldown Gate
        accts = await account_autonomy_service.list_accounts(scope=ws, ensure_default=True)
        primary_acct = accts[0] if accts else None
        open_positions = (
            await personal_service._storage().load_personal_trades(status="OPEN", limit=40)
            if ws == "PERSONAL"
            else [p.model_dump() for p in await paper_broker.list_positions(status="OPEN")]
        )
        used_margin = sum(max(0.0, float(p.get("margin_used", 0.0) or 0.0)) for p in open_positions)
        if primary_acct:
            alloc = float(primary_acct.get("allocated_budget_usd") or compute_allocated_budget(primary_acct))
            rem = max(0.0, alloc - used_margin)
            preset_id = str(primary_acct.get("intensity_preset", "BALANCED")).upper()
            preset = INTENSITY_PRESETS.get(preset_id, INTENSITY_PRESETS["BALANCED"])
            last_ts = account_autonomy_service.get_last_entry_ts(str(primary_acct["account_id"]), spec.symbol)
            cd_rem = max(0, int(preset["cooldown_minutes"] * 60 - (time.time() - last_ts))) if last_ts > 0 else 0
            auto_on = (
                bool(pers_cfg.get("autonomous_mode")) and bool(primary_acct.get("is_autonomous_enabled", True))
                if ws == "PERSONAL"
                else bool(primary_acct.get("is_autonomous_enabled"))
            )
            if not auto_on:
                gates.append(
                    {
                        "id": "autonomy",
                        "label_tr": "Otonom İşlem Anahtarı & Bütçe",
                        "status": "WARN",
                        "detail_tr": f"Otonom mod KAPALI · Kalan Bütçe: ${rem:,.0f} / ${alloc:,.0f} · Mod: {preset_id}",
                    }
                )
                blocking_reasons.append("Otonom işlem anahtarı kapalı olduğu için sistem yalnızca sinyal üretiyor.")
                quick_fixes.append(
                    {
                        "label_tr": "Otonom Modu Aç",
                        "kind": "command",
                        "command": "Kişisel otonom modu aç" if ws == "PERSONAL" else "Pro hesapta otonom al-satı aç",
                    }
                )
            elif cd_rem > 0:
                gates.append(
                    {
                        "id": "autonomy",
                        "label_tr": "Bekleme Süresi (Cooldown)",
                        "status": "BLOCKED",
                        "detail_tr": f"{preset_id} bekleme kilidi aktif: {cd_rem // 60}dk {cd_rem % 60}sn kaldı.",
                    }
                )
                blocking_reasons.append(f"{spec.symbol} için {cd_rem // 60}dk {cd_rem % 60}sn bekleme süresi devam ediyor.")
            elif primary_acct.get("focus_pairs_only") and not is_focus:
                gates.append(
                    {
                        "id": "autonomy",
                        "label_tr": "Sadece Odak Pariteler Kuralı",
                        "status": "BLOCKED",
                        "detail_tr": f"Hesapta 'Sadece Kanıtlı Odak Pariteler' açık fakat {spec.symbol} odak listesinde değil.",
                    }
                )
                blocking_reasons.append(f"'Sadece Kanıtlı Odak Pariteler' filtresi {spec.symbol} girişini engelliyor.")
                quick_fixes.append(
                    {
                        "label_tr": "Odak Filtresini Göster",
                        "kind": "spotlight",
                        "spotlight": build_spotlight_directive(
                            "focus-filter-row",
                            f"{spec.symbol} odak parite olmadığı için bu filtre açıkken otonom işlem açılmaz.",
                            workspace=ws,
                        ),
                    }
                )
            else:
                gates.append(
                    {
                        "id": "autonomy",
                        "label_tr": "Otonom Hesap & Bütçe Kapısı",
                        "status": "PASS" if rem >= 15.0 else "BLOCKED",
                        "detail_tr": f"Otonom AÇIK ({preset_id}) · Kalan Bütçe: ${rem:,.0f} / ${alloc:,.0f}",
                    }
                )
                if rem < 15.0:
                    blocking_reasons.append(f"Ayrılan otonom bütçe doldu (Kalan: ${rem:.2f}).")
        else:
            gates.append(
                {
                    "id": "autonomy",
                    "label_tr": "Otonom İşlem & Gerçek Borsa Bağlantısı",
                    "status": "WARN",
                    "detail_tr": "Henüz gerçek borsa API hesabı bağlı değil. Otonom gerçek emir için Borsa API bağlayın veya Test & Simülasyon (/test) alanını kullanın.",
                }
            )
            blocking_reasons.append(
                "Gerçek borsa API hesabı bağlı olmadığı için Pro / Kişisel Alan'da otomatik emir açılmaz."
            )
            quick_fixes.append(
                {
                    "label_tr": "Gerçek Borsa API Bağla",
                    "kind": "spotlight",
                    "spotlight": build_spotlight_directive(
                        "api-credentials-group-1",
                        "Otonom gerçek işlem için şifreli Borsa API / XM MT5 bağlantı kartını açıp işaretledim.",
                        workspace=ws,
                    ),
                }
            )

        # 4. Signal, Confluence, R:R & 15% Fee Erosion Gate
        signal_direction = "NEUTRAL"
        if ws == "PERSONAL":
            try:
                sig_resp = await personal_service.get_chart_signals(spec.symbol, tf, include_ai=True)
            except Exception:
                sig_resp = {}
            act_sig = sig_resp.get("active_signal")
            ai_ins = sig_resp.get("ai_insight") or {}
            sp = pers_cfg.get("strategy_params") or default_strategy_params()
            min_rr = float(sp.get("min_rr", 1.65))
            erosion = float(ai_ins.get("cost_erosion_pct", 0.0) or 0.0)
            max_erosion = float(sp.get("max_fee_erosion_pct", 15.0))
            if act_sig and act_sig.get("status") == "ACTIVE":
                signal_direction = str(act_sig.get("direction", "NEUTRAL"))
                ep = float(act_sig["entry_price"])
                sl = float(act_sig["sl_price"])
                tp2 = float(act_sig["tp2_price"])
                rr = abs(tp2 - ep) / max(abs(ep - sl), 1e-9)
                rr_ok = rr + 1e-6 >= min_rr
                fee_ok = erosion <= max_erosion
                gates.append(
                    {
                        "id": "signal",
                        "label_tr": "Kişisel Kurulum, R:R & Komisyon Erozyonu",
                        "status": "PASS" if (rr_ok and fee_ok) else "BLOCKED",
                        "detail_tr": (
                            f"Aktif Sinyal: {signal_direction} @ {ep:.{spec.decimals}f} · "
                            f"R:R 1:{rr:.2f} (Min 1:{min_rr:.2f}) · Komisyon Erozyonu %{erosion:.1f} (Maks %{max_erosion:.0f})"
                        ),
                    }
                )
                if not rr_ok:
                    blocking_reasons.append(f"Kurulum R:R oranı (1:{rr:.2f}) minimum 1:{min_rr:.2f} eşiğinin altında.")
                if not fee_ok:
                    blocking_reasons.append(
                        f"Komisyon/spread erozyonu (%{erosion:.1f}) maksimum %{max_erosion:.0f} sınırını aştığı için veto edildi."
                    )
            else:
                gates.append(
                    {
                        "id": "signal",
                        "label_tr": "Kişisel Strateji Kurulumu",
                        "status": "WARN",
                        "detail_tr": f"{spec.symbol} ({tf}) üzerinde henüz taze Supertrend + EMA + RSI kırılım onayı oluşmadı.",
                    }
                )
                blocking_reasons.append(f"{spec.symbol} ({tf}) grafiğinde henüz aktif AL/SAT tetiklenmedi (beklemede).")
        else:
            try:
                analysis = await analyze_pair(spec.symbol, timeframe=tf, persist_if_qualified=False, style=style)
                sig = analysis.signal
                signal_direction = sig.direction
                preset_id = str((primary_acct or {}).get("intensity_preset", "BALANCED")).upper()
                min_score = int(INTENSITY_PRESETS.get(preset_id, INTENSITY_PRESETS["BALANCED"])["min_score"])
                min_rr = float(INTENSITY_PRESETS.get(preset_id, INTENSITY_PRESETS["BALANCED"])["min_rr"])
                sl_dist = abs(float(sig.entry_mid) - float(sig.stop_loss))
                rt_cost_pct = real_cost_model.roundtrip_cost_pct(spec)
                tp1_pct = max(abs(float(sig.tp1) - float(sig.entry_mid)) / max(float(sig.entry_mid), 1e-9) * 100.0, 1e-6)
                erosion_pct = round((rt_cost_pct / tp1_pct) * 100.0, 1) if sl_dist > 0 else 0.0
                sig_ok = (
                    sig.status == "QUALIFIED"
                    and sig.can_execute
                    and sig.confidence >= min_score
                    and sig.rr_ratio + 1e-6 >= min_rr
                )
                gates.append(
                    {
                        "id": "signal",
                        "label_tr": "4-Ayaklı Confluence, R:R & Maliyet Kapısı",
                        "status": "PASS" if sig_ok else ("BLOCKED" if sig.status == "BLOCKED" else "WARN"),
                        "detail_tr": (
                            f"Yön: {sig.direction} · Skor: %{sig.confidence} (Eşik ≥%{min_score}) · "
                            f"R:R 1:{sig.rr_ratio:.2f} (Min 1:{min_rr:.1f}) · Maliyet Erozyonu ~%{erosion_pct:.1f}"
                            + (f" · Engel: {sig.block_reason}" if sig.block_reason else "")
                        ),
                    }
                )
                if not sig_ok:
                    if sig.block_reason:
                        blocking_reasons.append(sig.block_reason)
                    elif sig.confidence < min_score:
                        blocking_reasons.append(
                            f"Confluence skoru (%{sig.confidence}) {preset_id} eşiğinin (%{min_score}) altında."
                        )
                    elif sig.rr_ratio + 1e-6 < min_rr:
                        blocking_reasons.append(f"R:R oranı (1:{sig.rr_ratio:.2f}) minimum 1:{min_rr:.1f} altında.")
                    else:
                        blocking_reasons.append(f"{spec.symbol} şu an NÖTR/İZLEME durumunda.")
            except Exception as exc:
                gates.append(
                    {
                        "id": "signal",
                        "label_tr": "4-Ayaklı Confluence Analizi",
                        "status": "BLOCKED",
                        "detail_tr": f"Analiz hesaplanamadı: {exc}",
                    }
                )
                blocking_reasons.append(f"Analiz verisi hazır değil ({exc}).")

        # 5. Correlation Cluster, Kill Switch & News Shield Gate
        guardrails = await paper_broker.get_guardrails()
        cal = get_economic_calendar()
        news_guard = any(ev.guard_active for ev in cal)
        corr_dir = signal_direction if signal_direction in ("BUY", "SELL") else "BUY"
        corr_ok, corr_reason = check_correlation_cluster_guard(spec.symbol, corr_dir, open_positions, max_cluster_exposure=2)

        if guardrails.kill_switch_active:
            gates.append(
                {
                    "id": "shields",
                    "label_tr": "Acil Durdur (Kill Switch) & Kalkanlar",
                    "status": "BLOCKED",
                    "detail_tr": "ACİL DURDUR (Kill Switch) AKTİF — tüm yeni emirler güvenlik kilidinde.",
                }
            )
            blocking_reasons.append("Acil Durdur (Kill Switch) aktif olduğu için tüm emirler durduruldu.")
            quick_fixes.append(
                {
                    "label_tr": "Kill Switch Anahtarını Göster",
                    "kind": "spotlight",
                    "spotlight": build_spotlight_directive(
                        "kill-switch-control",
                        "Acil Durdur (Kill Switch) açık; kapatmak için işaretli anahtarı onaylayın.",
                        workspace="PRO",
                    ),
                }
            )
        elif news_guard:
            gates.append(
                {
                    "id": "shields",
                    "label_tr": "Haber & Korelasyon Kalkanı",
                    "status": "BLOCKED",
                    "detail_tr": "Yüksek etkili makro veri (±15dk Haber Kalkanı) aktif.",
                }
            )
            blocking_reasons.append("Kritik makroekonomik veri takvimi nedeniyle 15dk Haber Kalkanı devrede.")
        elif not corr_ok:
            gates.append(
                {
                    "id": "shields",
                    "label_tr": "Korelasyon Kümesi Kalkanı",
                    "status": "BLOCKED",
                    "detail_tr": corr_reason or "Aynı korelasyon kümesinde maksimum pozisyon sınırına ulaşıldı.",
                }
            )
            blocking_reasons.append(corr_reason or "Korelasyon kümesi limiti dolu.")
        else:
            ev_lag = event_loop_monitor.metrics()
            gates.append(
                {
                    "id": "shields",
                    "label_tr": "Risk, Korelasyon & Sistem Sağlığı",
                    "status": "PASS",
                    "detail_tr": (
                        f"Kill Switch: Hazır · Haber Kalkanı: Temiz · Korelasyon: Uygun · "
                        f"Event Loop p95: {ev_lag.get('p95_lag_ms', 1.0)}ms"
                    ),
                }
            )

        has_hard_block = any(g["status"] == "BLOCKED" for g in gates)
        has_warn = any(g["status"] == "WARN" for g in gates)
        overall = "BLOCKED" if has_hard_block else ("WAITING_SIGNAL" if has_warn else "READY")

        if overall == "READY":
            headline_tr = f"✅ {spec.symbol} ({tf}) Tüm Kapılardan Geçti — İşleme Hazır"
            summary_tr = (
                f"{spec.symbol} için canlı veri akışı, kalite katmanı ({tier}), R:R ve risk kalkanları tamamen açık."
            )
        elif blocking_reasons:
            headline_tr = f"🔍 {spec.symbol} ({tf}) Teşhis Sonucu: {len(blocking_reasons)} Neden Tespit Edildi"
            summary_tr = " ".join(blocking_reasons[:2])
        else:
            headline_tr = f"⏳ {spec.symbol} ({tf}) Kurulum Bekleniyor"
            summary_tr = f"{spec.symbol} üzerinde sistem sağlıklı; onaylı kurulum tetiklendiğinde devreye girecek."

        return {
            "symbol": spec.symbol,
            "workspace": ws,
            "timeframe": tf,
            "overall_status": overall,
            "headline_tr": headline_tr,
            "summary_tr": summary_tr,
            "gates": gates,
            "quick_fixes": quick_fixes,
            "diagnosed_at": datetime.now(timezone.utc).isoformat(),
        }

    async def answer_live_market_or_portfolio_qna(
        self,
        qna_kind: str,
        *,
        symbol: str = "XAUUSD",
        timeframe: str = "15m",
        workspace: str = "PRO",
    ) -> dict[str, Any]:
        """Real-time, data-backed Turkish Market, Pair, Signal & Portfolio Intelligence Engine."""
        from app.services.engine_loop import compute_alpha_opportunities
        from app.simulation.test_workspace import test_workspace_service

        ws = str(workspace or "PRO").upper()
        try:
            spec = get_instrument(symbol)
        except KeyError:
            spec = get_instrument("XAUUSD")
        tf = timeframe if timeframe in ALLOWED_TIMEFRAMES else "15m"

        if qna_kind == "PORTFOLIO_STATUS":
            pro_open = await paper_broker.list_positions(status="OPEN")
            pers_open = await personal_service._storage().load_personal_trades(status="OPEN", limit=50)
            test_state = await test_workspace_service.get_state()
            t_sum = test_state.get("summary") or {}
            t_open = list(test_state.get("open_trades") or [])
            pro_accts = await account_autonomy_service.list_accounts(scope="PRO", ensure_default=False)
            pers_accts = await account_autonomy_service.list_accounts(scope="PERSONAL", ensure_default=False)

            pro_pnl = sum(float(p.unrealized_pnl or 0.0) for p in pro_open)
            pers_pnl = sum(float(t.get("unrealized_pnl") or 0.0) for t in pers_open)
            test_eq = float(t_sum.get("equity_usd", 100.0))
            test_unr = float(t_sum.get("unrealized_pnl_usd", 0.0))
            test_real = float(t_sum.get("realized_pnl_usd", 0.0))

            lines = [
                "📊 **Canlı Portföy, Bakiye & Açık İşlem Özeti:**",
                f"• **⚡ Pro Terminal:** {len(pro_open)} açık işlem (Anlık K/Z: ${pro_pnl:+.2f}) · Bağlı Borsa API: {len(pro_accts)} hesap",
                f"• **💎 Kişisel Alan:** {len(pers_open)} açık işlem (Anlık K/Z: ${pers_pnl:+.2f}) · Bağlı Borsa API: {len(pers_accts)} hesap",
                f"• **🧪 Test & Simülasyon:** Varlık **${test_eq:.2f}** (Net Gerçekleşen: ${test_real:+.2f} · Açık K/Z: ${test_unr:+.2f} · {len(t_open)} açık işlem)",
            ]
            if t_open:
                sample = ", ".join(
                    f"{t['symbol']} {t['direction']} ({t.get('lot_size', t['quantity'])} Lot: ${float(t.get('unrealized_pnl', 0.0)):+.2f})"
                    for t in t_open[:3]
                )
                lines.append(f"• **Aktif Test Pozisyonları:** {sample}")
            reply_tr = "\n".join(lines)
            chips = [
                {"label": "🛡️ Stopu Başabaşa Çek", "prompt": "Açık işlemleri başabaşa çek", "kind": "action"},
                {"label": "🧪 Test Alanına Geç", "prompt": "Test alanına geç", "kind": "action"},
                {"label": "🔌 Borsa API Bağla", "prompt": "Borsayı nasıl bağlarım?", "kind": "spotlight"},
                {"label": f"📊 {spec.symbol} Analiz Et", "prompt": f"{spec.symbol} ne durumda?", "kind": "qna"},
            ]
            return {
                "reply_tr": reply_tr,
                "spoken_reply_tr": f"Test varlığınız {test_eq:.2f} dolar, toplam {len(pro_open) + len(pers_open) + len(t_open)} açık işleminiz bulunuyor.",
                "smart_chips": chips,
            }

        if qna_kind == "NEWS_INTEL":
            from app.news.service import news_intel_service

            pair_intel = await news_intel_service.get_pair_intelligence(spec.symbol, style="INTRADAY")
            all_items = await news_intel_service.get_news_items(limit=20)
            sym_items = [it for it in all_items if spec.symbol in it.assets][:3]
            top_feed = sym_items or all_items[:3]

            lines = [f"𝕏 **Canlı X (Twitter) & Küresel Makro İstihbarat Özeti ({spec.symbol}):**"]
            if pair_intel.get("shockwave_active"):
                lines.append(f"• {pair_intel['shockwave_note_tr']}")
            if pair_intel.get("priced_in"):
                lines.append(f"• {pair_intel['priced_in_note_tr']}")
            if pair_intel.get("causal_chain_tr"):
                lines.append(f"• **Nedensellik Zinciri:** {pair_intel['causal_chain_tr']}")

            if top_feed:
                for idx, n_it in enumerate(top_feed, start=1):
                    src_tag = "𝕏 Tweet" if n_it.source_type == "X_TWEET" else "Makro"
                    s_lbl = "Pozitif ↑" if n_it.sentiment_score >= 0.12 else ("Negatif ↓" if n_it.sentiment_score <= -0.12 else "Nötr")
                    pi_tag = " · ⚠️ Fiyatlandı" if n_it.priced_in else ""
                    lines.append(
                        f"{idx}. **[{src_tag} · {n_it.source_handle or n_it.source} · 🎯 %{n_it.reliability_pct} İsabet]** "
                        f"{n_it.title_tr or n_it.title} (*{s_lbl}, Aciliyet {n_it.urgency_score}/100*{pi_tag})"
                    )
            else:
                lines.append("• Şu an canlı X ve makro akışta sert yönlü çelişki yaratan bir son dakika haberi bulunmuyor.")

            reply_tr = "\n".join(lines)
            chips = [
                {"label": f"📊 {spec.symbol} Teknik & AI Analizi", "prompt": f"{spec.symbol} ne durumda?", "kind": "qna"},
                {"label": f"📈 {spec.symbol} Grafiğine Geç", "prompt": f"{spec.symbol} {tf} grafiğine geç", "kind": "action"},
                {"label": "🎯 En Güçlü Sinyaller", "prompt": "En güçlü sinyal hangisi?", "kind": "qna"},
                {"label": "🛡️ Açık İşlemleri Başabaşa Çek", "prompt": "Açık işlemleri başabaşa çek", "kind": "action"},
            ]
            return {
                "reply_tr": reply_tr,
                "spoken_reply_tr": f"{spec.symbol} için canlı X ve makro akış analiz edildi.",
                "smart_chips": chips,
            }

        if qna_kind == "BEST_SIGNALS":
            snap = await compute_alpha_opportunities(trigger_auto_forward=False)
            opps = list(snap.opportunities or [])
            passing = [o for o in opps if o.passes_filter]
            top_list = (passing or opps)[:3]
            if not top_list:
                reply_tr = (
                    f"📡 Şu an izlenen {snap.total_monitored} paritede yüksek eşikli taze kırılım bekleniyor. "
                    f"Aktif {spec.symbol} ({tf}) grafiğini inceleyebilir veya Fırsat Tarayıcısını yeniden taratabilirsiniz."
                )
                top_sym = spec.symbol
                top_dir = "AL"
            else:
                top_sym = top_list[0].symbol
                top_dir = "AL" if str(top_list[0].direction).upper() == "BUY" else "SAT"
                rows = [
                    f"🎯 **Canlı Fırsat Tarayıcısı — En Güçlü Kurulumlar ({snap.passing_count}/{snap.total_monitored} Onaylı):**"
                ]
                for idx, item in enumerate(top_list, start=1):
                    d_tr = "AL (Long)" if str(item.direction).upper() == "BUY" else ("SAT (Short)" if str(item.direction).upper() == "SELL" else "İZLE")
                    rows.append(
                        f"{idx}. **{item.symbol}** ({item.timeframe}) — **{d_tr}** · Skor: **%{item.confidence}** · R:R **1:{item.rr_ratio:.2f}** · Giriş {item.entry_price}"
                    )
                reply_tr = "\n".join(rows)

            chips = [
                {"label": f"📈 {top_sym} Grafiğine Geç", "prompt": f"{top_sym} 15dk grafiğine geç", "kind": "action"},
                {"label": f"🧪 {top_sym} Testte 0.01 Lot {top_dir}", "prompt": f"Test alanında {top_sym} 0.01 lot AI seviyeleriyle {top_dir.lower()}", "kind": "action"},
                {"label": "🔄 Fırsatları Yeniden Tara", "prompt": "Fırsatları yeniden tara", "kind": "action"},
                {"label": f"🔍 {top_sym} Kapı Teşhisi", "prompt": f"{top_sym} neden işlem açmadı?", "kind": "diagnose"},
            ]
            return {
                "reply_tr": reply_tr,
                "spoken_reply_tr": f"En güçlü sinyal {top_sym} paritesinde görünüyor.",
                "smart_chips": chips,
            }

        # Default Q&A: Rich Live Pair & Market Analysis (`PAIR_STATUS`)
        tick = None
        try:
            tick = await market_feed.get_latest_tick(spec.symbol)
        except Exception:
            tick = None

        chart_pack: dict[str, Any] = {}
        try:
            chart_pack = await personal_service.get_chart_signals(spec.symbol, tf, include_ai=True)
        except Exception:
            chart_pack = {}

        pro_sig = None
        pro_candles: list[Any] = []
        try:
            style = "SCALP" if tf in ("1m", "5m") else ("SWING" if tf in ("4h", "1d") else "INTRADAY")
            pa = await analyze_pair(spec.symbol, timeframe=tf, persist_if_qualified=False, style=style)
            pro_sig = pa.signal
            pro_candles = list(pa.candles or [])
        except Exception:
            pro_sig = None

        dec = spec.decimals
        px = float(tick.price) if tick and tick.price else float((chart_pack.get("ai_insight") or {}).get("recommended_entry") or 0.0)
        chg_24h = float(tick.change_24h_pct) if tick and tick.change_24h_pct is not None else 0.0
        spread_p = float(tick.spread_pips) if tick and tick.spread_pips is not None else 0.0

        ai_ins = chart_pack.get("ai_insight") or {}
        overlays = chart_pack.get("overlays") or {}
        rsi_val = overlays.get("latest_rsi")
        if rsi_val is None and pro_sig is not None:
            rsi_val = getattr(pro_sig, "rsi", None)
        atr_val = float(overlays.get("latest_atr") or (px * 0.0022 if px > 0 else 1.0))

        # Local Support & Resistance from recent candles or ATR structure
        if len(pro_candles) >= 12:
            recent = pro_candles[-24:]
            support_px = round(min(float(c.low) for c in recent), dec)
            resist_px = round(max(float(c.high) for c in recent), dec)
        elif px > 0:
            support_px = round(px - atr_val * 1.8, dec)
            resist_px = round(px + atr_val * 1.8, dec)
        else:
            support_px = 0.0
            resist_px = 0.0

        ai_bias = str(ai_ins.get("bias") or (pro_sig.direction if pro_sig else "NEUTRAL")).upper()
        ai_conf = int(ai_ins.get("confidence") or (pro_sig.confidence if pro_sig else 55))
        pro_score = int(pro_sig.confidence) if pro_sig else ai_conf
        pro_dir = str(pro_sig.direction) if pro_sig else ai_bias

        eff_dir = "SELL" if ai_bias in ("SELL", "SAT", "BEARISH") else ("BUY" if ai_bias in ("BUY", "AL", "BULLISH") else ("SELL" if chg_24h < 0 else "BUY"))
        dir_label_tr = "YÜKSELİŞ / AL (Long)" if eff_dir == "BUY" else "DÜŞÜŞ / SAT (Short)"
        verb_tr = "al" if eff_dir == "BUY" else "sat"

        from app.assistant.executor import compute_directional_ai_levels

        lv = compute_directional_ai_levels(
            direction=eff_dir,
            live_entry=px if px > 0 else 1.0,
            ai_sl=float(ai_ins.get("recommended_sl") or (pro_sig.stop_loss if pro_sig else 0.0) or 0.0),
            ai_tp1=float(ai_ins.get("recommended_tp1") or (pro_sig.tp1 if pro_sig else 0.0) or 0.0),
            ai_tp2=float(ai_ins.get("recommended_tp2") or (pro_sig.tp2 if pro_sig else 0.0) or 0.0),
            decimals=dec,
            ai_ref_entry=float(ai_ins.get("recommended_entry") or px or 1.0),
            atr_hint=atr_val,
        )

        rsi_str = f"RSI(14): **{float(rsi_val):.1f}** · " if isinstance(rsi_val, (int, float)) else ""
        is_mkt_closed = bool(tick and (tick.status == "MARKET_CLOSED" or not getattr(tick, "market_open", True)))
        reopen_lbl_qna = (getattr(tick, "reopens_at_tr", "") if tick else "") or "Pazar akşamı"
        if is_mkt_closed:
            verdict_tr = (
                f"🌙 Küresel Altın/Forex piyasası şu an hafta sonu tatilinde "
                f"(Son Kapanış: {px:.{dec}f} · Açılış: {reopen_lbl_qna}). "
                "Kripto paritelerde 7/24 canlı işlem yapabilir veya 🧪 Test & Simülasyon alanında strateji testi çalıştırabilirsiniz."
            )
        else:
            verdict_tr = (
                "Kurulum güçlü, kademeli/kontrollü girişe uygun."
                if max(ai_conf, pro_score) >= 68
                else "Momentum henüz teyit aşamasında; sıkı SL veya Test Alanı ile izlenmesi daha güvenli."
            )

        news_line_tr = ""
        if ai_ins.get("news_catalyst"):
            nc = ai_ins["news_catalyst"]
            nc_tag = "𝕏" if nc.get("source_type") == "X_TWEET" else "Makro"
            pi_str = f" · {ai_ins['priced_in_note_tr']}" if ai_ins.get("priced_in") else ""
            news_line_tr = (
                f"• **Canlı {nc_tag} Katalizörü ({nc.get('source_handle') or nc.get('source_name')} · 🎯 %{nc.get('reliability_pct', 78)}):** "
                f"{nc.get('title_tr')}{pi_str}\n"
            )

        reply_tr = (
            f"📊 **{spec.symbol} ({spec.display_name} · {tf.upper()}) Canlı Piyasa & AI Analizi**\n"
            f"• **Anlık Fiyat:** `{px:.{dec}f}` (24s Değişim: **{chg_24h:+.2f}%** · Spread: {spread_p:.1f}p)\n"
            f"• **Yön & Güç:** **{dir_label_tr}** · 4-Ayaklı Skor: **%{pro_score}** ({pro_dir}) · AI Güven: **%{ai_conf}**\n"
            f"{news_line_tr}"
            f"• **Teknik Yapı:** {rsi_str}Yakın Destek: `{support_px:.{dec}f}` · Yakın Direnç: `{resist_px:.{dec}f}`\n"
            f"• **AI İşlem Seviyeleri ({eff_dir}):** Giriş `{lv['entry']:.{dec}f}` · SL `{lv['sl']:.{dec}f}` · TP1 `{lv['tp1']:.{dec}f}` · TP2 `{lv['tp2']:.{dec}f}`\n"
            f"• **Uzman Notu:** {verdict_tr}"
        )

        chips = [
            {
                "label": f"⚡ AI Seviyeleriyle {eff_dir} (Test 0.01 Lot)",
                "prompt": f"Test alanında {spec.symbol} 0.01 lot AI seviyeleriyle {verb_tr}",
                "kind": "action",
            },
            {
                "label": f"📈 {spec.symbol} {tf.upper()} Grafiğine Geç",
                "prompt": f"{spec.symbol} {tf} grafiğine geç",
                "kind": "action",
            },
            {
                "label": f"🔍 {spec.symbol} Neden İşlem Açmadı?",
                "prompt": f"{spec.symbol} neden işlem açmadı?",
                "kind": "diagnose",
            },
            {
                "label": "🎯 En Güçlü Sinyalleri Göster",
                "prompt": "En güçlü sinyal hangisi?",
                "kind": "qna",
            },
        ]
        return {
            "reply_tr": reply_tr,
            "spoken_reply_tr": f"{spec.symbol} anlık fiyatı {px:.{dec}f}, yapay zeka yönü {dir_label_tr}, güven skoru yüzde {max(ai_conf, pro_score)}.",
            "smart_chips": chips,
        }


specialist_registry = CapabilityIntrospector()
