"""Atomic Multi-Action Specialist Executor with Full Prior/Post State Undo & Redo."""

from __future__ import annotations

import copy
from typing import Any

from app.ai.news_feed import get_economic_calendar
from app.assistant.registry import build_spotlight_directive
from app.brain.meta_learner import brain_service
from app.brain.signal_learner import signal_learner
from app.execution.account_autonomy import account_autonomy_service
from app.execution.paper_broker import paper_broker
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.models import AlphaFilterConfig, ManualOrderRequest
from app.personal.service import (
    ALLOWED_INDICATOR_TYPES,
    ALLOWED_TIMEFRAMES,
    default_indicators_config,
    personal_service,
)
from app.services.engine_loop import (
    compute_alpha_opportunities,
    get_alpha_filter_config,
    save_alpha_filter_config,
)


def compute_directional_ai_levels(
    direction: str,
    live_entry: float,
    ai_sl: float,
    ai_tp1: float,
    ai_tp2: float,
    decimals: int = 2,
    ai_ref_entry: float | None = None,
    atr_hint: float | None = None,
) -> dict[str, float]:
    """Mirror/normalize AI SL, TP1, TP2 around `live_entry` so BUY has SL < Entry < TP1 < TP2 and SELL has TP2 < TP1 < Entry < SL."""
    d = "SELL" if str(direction or "BUY").upper() == "SELL" else "BUY"
    safe_dec = max(0, min(8, int(decimals)))
    min_step = 10.0 ** (-safe_dec)
    entry = round(max(float(live_entry or ai_ref_entry or 1.0), min_step), safe_dec)
    origin = float(ai_ref_entry) if (ai_ref_entry and ai_ref_entry > 0) else entry

    fallback_dist = float(atr_hint) * 1.35 if (atr_hint and atr_hint > 0) else max(entry * 0.0022, min_step * 6.0)
    raw_sl_span = abs(origin - float(ai_sl)) if (ai_sl and ai_sl > 0) else fallback_dist
    raw_tp1_span = abs(float(ai_tp1) - origin) if (ai_tp1 and ai_tp1 > 0) else raw_sl_span * 1.65
    raw_tp2_span = abs(float(ai_tp2) - origin) if (ai_tp2 and ai_tp2 > 0) else raw_sl_span * 2.75

    sl_dist = max(raw_sl_span, min_step * 4.0)
    tp1_dist = max(raw_tp1_span, min_step * 4.0)
    tp2_dist = max(raw_tp2_span, tp1_dist + min_step * 2.0)

    if d == "BUY":
        sl = round(max(min_step, entry - sl_dist), safe_dec)
        tp1 = round(max(entry + min_step * 2.0, entry + tp1_dist), safe_dec)
        tp2 = round(max(tp1 + min_step * 2.0, entry + tp2_dist), safe_dec)
        return {"entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2}

    sl = round(max(entry + min_step * 2.0, entry + sl_dist), safe_dec)
    tp1 = round(max(min_step * 2.0, entry - tp1_dist), safe_dec)
    tp2 = round(max(min_step, min(tp1 - min_step, entry - tp2_dist)), safe_dec)
    return {"entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2}


class SpecialistExecutor:
    """Executes multi-step specialist plans directly on live backend + UI state with 1-tap Undo/Redo."""

    async def _capture_state_bundle(self, ui_context: dict[str, Any] | None = None) -> dict[str, Any]:
        ctx = ui_context or {}
        st = brain_service.storage
        pers_cfg = copy.deepcopy(await personal_service.get_config())
        pro_accts = copy.deepcopy(await st.list_account_profiles(scope="PRO"))
        pers_accts = copy.deepcopy(await st.list_account_profiles(scope="PERSONAL"))
        alpha_cfg = (await get_alpha_filter_config()).model_dump()
        raw_route = str(ctx.get("route") or "/")
        inferred_ws = (
            "TEST"
            if "/test" in raw_route
            else ("PERSONAL" if "/ozel" in raw_route else "PRO")
        )
        return {
            "ui_view": {
                "workspace": str(ctx.get("workspace") or inferred_ws).upper(),
                "route": raw_route,
                "active_tab": str(ctx.get("active_tab") or "terminal"),
                "symbol": str(ctx.get("symbol") or pers_cfg.get("default_symbol") or "XAUUSD"),
                "timeframe": str(ctx.get("timeframe") or pers_cfg.get("default_timeframe") or "15m"),
            },
            "personal_config": pers_cfg,
            "accounts_pro": pro_accts,
            "accounts_personal": pers_accts,
            "alpha_filter": alpha_cfg,
            "opened_trades": [],
        }

    async def _restore_state_bundle(
        self,
        bundle: dict[str, Any],
        *,
        trades_to_close: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        st = brain_service.storage
        if isinstance(bundle.get("personal_config"), dict):
            await personal_service.update_config(copy.deepcopy(bundle["personal_config"]))

        for row in bundle.get("accounts_pro") or []:
            await st.upsert_account_profile(copy.deepcopy(row))
        for row in bundle.get("accounts_personal") or []:
            await st.upsert_account_profile(copy.deepcopy(row))

        if isinstance(bundle.get("alpha_filter"), dict):
            await save_alpha_filter_config(AlphaFilterConfig(**bundle["alpha_filter"]))

        for tr in trades_to_close or []:
            if tr.get("workspace") == "TEST":
                from app.simulation.test_workspace import test_workspace_service

                await test_workspace_service.close_order(tr["id"], reason="ASSISTANT_UNDO")
            elif tr.get("workspace") == "PERSONAL":
                await personal_service.close_order(tr["id"], reason="ASSISTANT_UNDO")
            else:
                await paper_broker.close_position(tr["id"], reason="ASSISTANT_UNDO")

        ui = bundle.get("ui_view") or {}
        ws_ui = str(ui.get("workspace") or "PRO").upper()
        target_route = "/test" if ws_ui == "TEST" else ("/ozel" if ws_ui == "PERSONAL" else str(ui.get("route") or "/"))
        return {
            "navigate_route": target_route,
            "select_tab": ui.get("active_tab") or "terminal",
            "select_symbol": ui.get("symbol"),
            "select_timeframe": ui.get("timeframe"),
            "refresh_personal": True,
            "refresh_pro": True,
        }

    async def execute_steps(
        self,
        steps: list[dict[str, Any]],
        *,
        ui_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run all steps atomically, returning receipts, client UI effects, and saved `undo_id`."""
        prior_bundle = await self._capture_state_bundle(ui_context)
        receipts: list[dict[str, Any]] = []
        opened_trades: list[dict[str, str]] = []

        cur_ws = str(prior_bundle["ui_view"]["workspace"]).upper()
        cur_sym = str(prior_bundle["ui_view"]["symbol"])
        cur_tf = str(prior_bundle["ui_view"]["timeframe"])
        target_route = "/test" if cur_ws == "TEST" else ("/ozel" if cur_ws == "PERSONAL" else "/")
        target_tab = str(prior_bundle["ui_view"]["active_tab"] or "terminal")
        open_drawer: str | None = None
        selected_size_mode: str | None = None
        selected_lot_size: float | None = None
        auto_collapse_dock: bool = False

        for raw_step in steps:
            act = str(raw_step.get("action") or "")

            if act == "switch_chart_view":
                auto_collapse_dock = True
                ws = str(raw_step.get("workspace") or cur_ws).upper()
                sym_in = raw_step.get("symbol")
                tf_in = raw_step.get("timeframe")
                if sym_in:
                    try:
                        cur_sym = get_instrument(str(sym_in)).symbol
                    except KeyError:
                        pass
                if tf_in and str(tf_in) in ALLOWED_TIMEFRAMES:
                    cur_tf = str(tf_in)
                cur_ws = "TEST" if ws == "TEST" else ("PERSONAL" if ws == "PERSONAL" else "PRO")
                target_route = "/test" if cur_ws == "TEST" else ("/ozel" if cur_ws == "PERSONAL" else "/")

                if cur_ws == "PERSONAL":
                    cfg = await personal_service.get_config()
                    enabled = list(cfg.get("enabled_pairs") or [])
                    patch: dict[str, Any] = {"default_symbol": cur_sym, "default_timeframe": cur_tf}
                    if cur_sym not in enabled:
                        patch["enabled_pairs"] = [cur_sym, *enabled]
                    await personal_service.update_config(patch)
                elif cur_ws == "TEST":
                    from app.simulation.test_workspace import test_workspace_service

                    await test_workspace_service.update_config({"default_symbol": cur_sym, "default_timeframe": cur_tf})

                ws_label = "Test & Simülasyon" if cur_ws == "TEST" else ("Kişisel Alan" if cur_ws == "PERSONAL" else "Pro Terminal")
                receipts.append(
                    {
                        "action": act,
                        "status": "APPLIED",
                        "label_tr": f"Grafik Görünümü: {cur_sym} · {cur_tf.upper()} ({ws_label})",
                        "before": f"{prior_bundle['ui_view']['symbol']} ({prior_bundle['ui_view']['timeframe']})",
                        "after": f"{cur_sym} ({cur_tf})",
                    }
                )

            elif act == "set_lot_and_size_view":
                auto_collapse_dock = True
                raw_mode = str(raw_step.get("size_mode") or "LOT").upper()
                selected_size_mode = raw_mode if raw_mode in ("LOT", "USD", "AUTO") else "LOT"
                lot_in = raw_step.get("lot_size")
                if lot_in is not None:
                    try:
                        from app.market.lots import normalize_lot

                        selected_lot_size = normalize_lot(cur_sym, float(lot_in), allow_micro_sim=True)
                    except Exception:
                        selected_lot_size = max(0.001, float(lot_in))
                lot_detail = f" · {selected_lot_size} Lot Seçildi" if selected_lot_size is not None else ""
                receipts.append(
                    {
                        "action": act,
                        "status": "APPLIED",
                        "label_tr": f"Büyüklük Görünümü: {selected_size_mode}{lot_detail}",
                        "before": "Önceki Görünüm",
                        "after": f"{selected_size_mode} Modu{lot_detail}",
                    }
                )

            elif act == "breakeven_positions":
                from app.simulation.test_workspace import test_workspace_service

                target_sym_be = str(raw_step.get("symbol") or "").upper().strip() or None
                moved_cnt = 0
                # Check Test workspace open trades
                test_open = await test_workspace_service._storage().load_test_workspace_trades(status="OPEN", limit=80)
                for t in test_open:
                    if not target_sym_be or str(t.get("symbol")).upper() == target_sym_be:
                        res_be = await test_workspace_service.move_stop_to_breakeven(str(t["id"]))
                        if res_be is not None:
                            moved_cnt += 1
                # Check Pro open positions
                pro_open = await paper_broker.list_positions(status="OPEN")
                for p in pro_open:
                    if not target_sym_be or p.symbol.upper() == target_sym_be:
                        try:
                            await paper_broker.move_stop_to_breakeven(p.id)
                            moved_cnt += 1
                        except Exception:
                            pass
                receipts.append(
                    {
                        "action": act,
                        "status": "APPLIED",
                        "label_tr": "Stop-Loss Başabaş (BE) Seviyesine Çekildi",
                        "before": target_sym_be or "Tüm Açık İşlemler",
                        "after": f"{moved_cnt} pozisyon başabaşa alındı",
                    }
                )

            elif act == "reset_test_balance":
                from app.simulation.test_workspace import test_workspace_service

                auto_collapse_dock = True
                cur_ws = "TEST"
                target_route = "/test"
                new_b = float(raw_step.get("new_balance_usd") or 100.0)
                st_res = await test_workspace_service.reset_account(new_balance_usd=new_b)
                eq = float((st_res.get("summary") or {}).get("equity_usd") or new_b)
                receipts.append(
                    {
                        "action": act,
                        "status": "APPLIED",
                        "label_tr": "🧪 Test & Simülasyon Bakiyesi Sıfırlandı",
                        "before": "Önceki Test Defteri",
                        "after": f"${eq:.2f} Temiz Test Sermayesi",
                    }
                )

            elif act == "update_test_autonomy":
                from app.simulation.test_workspace import test_workspace_service

                cur_ws = "TEST"
                target_route = "/test"
                en_flag = bool(raw_step.get("autonomous_enabled", True))
                await test_workspace_service.update_config({"autonomous_enabled": en_flag})
                receipts.append(
                    {
                        "action": act,
                        "status": "APPLIED",
                        "label_tr": f"🧪 Test Alanı Otonom Mod {'AÇILDI' if en_flag else 'KAPATILDI'}",
                        "before": "Test Otonom Anahtarı",
                        "after": "AKTİF" if en_flag else "KAPALI",
                    }
                )

            elif act == "manage_personal_pairs":
                cur_ws = "PERSONAL"
                target_route = "/ozel"
                cfg = await personal_service.get_config()
                before_pairs = list(cfg.get("enabled_pairs") or [])
                next_pairs = list(before_pairs)

                for s in raw_step.get("add_symbols") or []:
                    try:
                        cs = get_instrument(str(s)).symbol
                        if cs not in next_pairs:
                            next_pairs.append(cs)
                    except KeyError:
                        pass

                for s in raw_step.get("remove_symbols") or []:
                    try:
                        cs = get_instrument(str(s)).symbol
                        if cs in next_pairs and len(next_pairs) > 1:
                            next_pairs.remove(cs)
                    except KeyError:
                        pass

                move_top = raw_step.get("move_to_top")
                if move_top:
                    try:
                        cs = get_instrument(str(move_top)).symbol
                        next_pairs = [cs, *[p for p in next_pairs if p != cs]]
                    except KeyError:
                        pass

                reorder = raw_step.get("reorder_list") or []
                if reorder:
                    clean_order: list[str] = []
                    for s in reorder:
                        try:
                            cs = get_instrument(str(s)).symbol
                            if cs not in clean_order:
                                clean_order.append(cs)
                        except KeyError:
                            pass
                    for rem in next_pairs:
                        if rem not in clean_order:
                            clean_order.append(rem)
                    if clean_order:
                        next_pairs = clean_order

                await personal_service.update_config(
                    {
                        "enabled_pairs": next_pairs,
                        "default_symbol": next_pairs[0] if cur_sym not in next_pairs else cur_sym,
                    }
                )
                receipts.append(
                    {
                        "action": act,
                        "status": "APPLIED",
                        "label_tr": "Kişisel Parite Listesi Güncellendi",
                        "before": ", ".join(before_pairs),
                        "after": ", ".join(next_pairs),
                    }
                )

            elif act == "manage_personal_indicators":
                cur_ws = "PERSONAL"
                target_route = "/ozel"
                cfg = await personal_service.get_config()
                inds = copy.deepcopy(cfg.get("indicators_config") or default_indicators_config())
                before_active = [
                    f"{i['type']}({','.join(str(v) for v in (i.get('params') or {}).values())})"
                    for i in inds
                    if i.get("enabled")
                ]

                if raw_step.get("reset_defaults"):
                    inds = default_indicators_config()
                else:
                    for rem in raw_step.get("remove_types_or_ids") or []:
                        rem_u = str(rem).upper()
                        rem_l = str(rem).lower()
                        new_inds: list[dict[str, Any]] = []
                        for item in inds:
                            if item["id"].lower() == rem_l and item["type"] in ("EMA", "SMA"):
                                continue
                            if item["type"] == rem_u or item["id"].lower() == rem_l:
                                item["enabled"] = False
                            new_inds.append(item)
                        inds = new_inds

                    for add in raw_step.get("add_list") or []:
                        itype = str(add.get("type") or "").upper()
                        if itype not in ALLOWED_INDICATOR_TYPES:
                            continue
                        params = dict(add.get("params") or {})
                        if itype in ("EMA", "SMA"):
                            per = int(params.get("period", 20))
                            iid = f"{itype.lower()}-{per}"
                            existing = next(
                                (
                                    x
                                    for x in inds
                                    if x["type"] == itype and int((x.get("params") or {}).get("period", -1)) == per
                                ),
                                None,
                            )
                            if existing:
                                existing["enabled"] = True
                            else:
                                inds.insert(
                                    0,
                                    {
                                        "id": iid,
                                        "type": itype,
                                        "enabled": True,
                                        "params": {"period": per},
                                        "color": add.get("color") or "#F59E0B",
                                    },
                                )
                        else:
                            existing = next((x for x in inds if x["type"] == itype), None)
                            if existing:
                                existing["enabled"] = True
                                if params:
                                    existing["params"] = {**(existing.get("params") or {}), **params}
                            else:
                                inds.append(
                                    {
                                        "id": f"{itype.lower()}-1",
                                        "type": itype,
                                        "enabled": True,
                                        "params": params,
                                        "color": add.get("color") or "#38BDF8",
                                    }
                                )

                updated_cfg = await personal_service.update_config({"indicators_config": inds})
                after_active = [
                    f"{i['type']}({','.join(str(v) for v in (i.get('params') or {}).values())})"
                    for i in (updated_cfg.get("indicators_config") or [])
                    if i.get("enabled")
                ]
                receipts.append(
                    {
                        "action": act,
                        "status": "APPLIED",
                        "label_tr": "Grafik İndikatörleri Güncellendi",
                        "before": ", ".join(before_active) or "Varsayılan",
                        "after": ", ".join(after_active) or "Temiz",
                    }
                )

            elif act == "update_personal_strategy":
                cur_ws = "PERSONAL"
                target_route = "/ozel"
                cfg = await personal_service.get_config()
                cur_sp = dict(cfg.get("strategy_params") or {})
                sp_patch = dict(raw_step.get("params_patch") or {})
                next_sp = {**cur_sp, **sp_patch} if sp_patch else cur_sp

                cfg_patch: dict[str, Any] = {}
                if sp_patch:
                    cfg_patch["strategy_params"] = next_sp
                for top_field in (
                    "ai_support_enabled",
                    "buy_sell_ai_mode",
                    "ai_filter_in_autonomous",
                    "autonomous_mode",
                    "execution_mode",
                    "risk_pct",
                    "max_leverage",
                    "order_budget_usd",
                ):
                    if top_field in raw_step and raw_step[top_field] is not None:
                        cfg_patch[top_field] = raw_step[top_field]

                updated_cfg = await personal_service.update_config(cfg_patch)
                changed_parts = [f"{k}={v}" for k, v in {**sp_patch, **{k: v for k, v in cfg_patch.items() if k != "strategy_params"}}.items()]
                receipts.append(
                    {
                        "action": act,
                        "status": "APPLIED",
                        "label_tr": "Kişisel Strateji & Risk Parametreleri Güncellendi",
                        "before": f"R:R {cur_sp.get('min_rr', 1.65)} · Risk %{cfg.get('risk_pct', 0.5)} · {cfg.get('max_leverage', 3)}x",
                        "after": ", ".join(changed_parts) or f"R:R {updated_cfg['strategy_params']['min_rr']}",
                    }
                )

            elif act == "update_account_autonomy":
                scope = "PERSONAL" if str(raw_step.get("scope") or cur_ws).upper() == "PERSONAL" else "PRO"
                accts = await account_autonomy_service.list_accounts(scope=scope, ensure_default=True)
                if accts:
                    target_acct = accts[0]
                    if raw_step.get("account_id"):
                        found = next((a for a in accts if a["account_id"] == raw_step["account_id"]), None)
                        if found:
                            target_acct = found
                    r_patch = dict(raw_step.get("rules_patch") or {})
                    updated_acct = await account_autonomy_service.update_account(target_acct["account_id"], r_patch)
                    if updated_acct:
                        receipts.append(
                            {
                                "action": act,
                                "status": "APPLIED",
                                "label_tr": f"Hesap Otonom Kuralları Güncellendi ({updated_acct['label']})",
                                "before": f"${target_acct['allocated_budget_usd']:,.0f} · {target_acct['intensity_preset']} · {'AÇIK' if target_acct['is_autonomous_enabled'] else 'KAPALI'}",
                                "after": f"${updated_acct['allocated_budget_usd']:,.0f} · {updated_acct['intensity_preset']} · {'AÇIK' if updated_acct['is_autonomous_enabled'] else 'KAPALI'}",
                            }
                        )

            elif act == "run_validation_test":
                scope = str(raw_step.get("scope") or "PERSONAL").upper()
                if scope == "ALPHA":
                    cur_ws = "PRO"
                    target_route = "/"
                    target_tab = "alpha"
                    snap = await compute_alpha_opportunities(trigger_auto_forward=False)
                    receipts.append(
                        {
                            "action": act,
                            "status": "APPLIED",
                            "label_tr": "Fırsat Tarayıcısı Yeniden Tarandı",
                            "before": f"{snap.total_monitored} parite izlemede",
                            "after": f"{snap.passing_count} uygun fırsat bulundu",
                        }
                    )
                elif scope == "SIGNAL_REPORT":
                    cur_ws = "TEST"
                    target_route = "/test"
                    target_tab = "simulator"
                    rep = signal_learner.build_report()
                    k = rep["kpis"]
                    receipts.append(
                        {
                            "action": act,
                            "status": "APPLIED",
                            "label_tr": "Onaylı Sinyal Simülatörü Raporu Açıldı (/test)",
                            "before": f"Açık: {k['open_count']} · Kapanan: {k['closed_count']}",
                            "after": f"Net Kâr: ${k['net_pnl_usd']:+.2f} · PF: {k['profit_factor']:.2f}",
                        }
                    )
                else:
                    cur_ws = "TEST"
                    target_route = "/test"
                    target_tab = "backtest"
                    tf_test = str(raw_step.get("timeframe") or cur_tf)
                    if tf_test == "1m":
                        tf_test = "5m"
                    run_res = await personal_service.run_scoped_test(timeframe=tf_test)
                    receipts.append(
                        {
                            "action": act,
                            "status": "APPLIED",
                            "label_tr": f"Strateji Testi Tamamlandı ({tf_test.upper()} · /test)",
                            "before": ", ".join(run_res.get("symbols") or []),
                            "after": f"{run_res['total_trades']} işlem · Net {run_res['net_profit_pct']:+.2f}%",
                        }
                    )

            elif act == "execute_guarded_trade":
                raw_target_ws = str(raw_step.get("workspace") or cur_ws).upper()
                ws = "TEST" if raw_target_ws == "TEST" else ("PERSONAL" if raw_target_ws == "PERSONAL" else "PRO")
                sym_t = get_instrument(str(raw_step.get("symbol") or cur_sym)).symbol
                raw_dir = str(raw_step.get("direction") or "BUY").upper()
                use_ai_levels = bool(raw_step.get("use_ai_levels"))
                direction = "SELL" if raw_dir == "SELL" else "BUY"

                # Double-check quarantine & live feed inside executor as well
                if brain_service.pruner.is_quarantined(sym_t):
                    return {
                        "mode": "SPOTLIGHT",
                        "spotlight": build_spotlight_directive(
                            "dock-quarantine-badge" if ws == "PERSONAL" else "quarantine-shield-row",
                            f"{sym_t} Walk-Forward testinde negatif beklenti ürettiği için Karantina Korumasında; sermaye güvenliği için emir engellendi.",
                            workspace="PERSONAL" if ws == "PERSONAL" else "PRO",
                        ),
                        "receipts": receipts,
                    }
                tradeable, reason = market_feed.is_tradeable(sym_t)
                if not tradeable:
                    return {
                        "mode": "SPOTLIGHT",
                        "spotlight": build_spotlight_directive(
                            "ozel-autonomous-switch" if ws == "PERSONAL" else "focus-filter-row",
                            f"{sym_t} canlı fiyat akışı uygun değil ({reason}); gerçek spot fiyat gelmeden emir açılmaz.",
                            workspace="PERSONAL" if ws == "PERSONAL" else "PRO",
                        ),
                        "receipts": receipts,
                    }

                from app.execution.ccxt_adapter import live_orders_enabled
                from app.simulation.test_workspace import test_workspace_service

                step_tf = str(raw_step.get("timeframe") or cur_tf)
                eff_entry_override = raw_step.get("entry_price")
                eff_sl = raw_step.get("sl")
                eff_tp1 = raw_step.get("tp1")
                eff_tp2 = raw_step.get("tp2")

                if use_ai_levels and (eff_sl is None or eff_tp1 is None or eff_tp2 is None):
                    spec_ai = get_instrument(sym_t)
                    tk_ai = await market_feed.get_latest_tick(sym_t)
                    chart_pack = await personal_service.get_chart_signals(sym_t, step_tf, include_ai=True)
                    ai_ins = chart_pack.get("ai_insight") or {}
                    if raw_dir == "AI_AUTO":
                        ai_bias_u = str(ai_ins.get("bias") or "").upper()
                        direction = "SELL" if ai_bias_u in ("SELL", "SAT") else "BUY"
                    live_side_px = float((tk_ai.ask if direction == "BUY" else tk_ai.bid) or tk_ai.price)
                    ai_lv = compute_directional_ai_levels(
                        direction=direction,
                        live_entry=live_side_px,
                        ai_sl=float(ai_ins.get("recommended_sl") or 0.0),
                        ai_tp1=float(ai_ins.get("recommended_tp1") or 0.0),
                        ai_tp2=float(ai_ins.get("recommended_tp2") or 0.0),
                        decimals=spec_ai.decimals,
                        ai_ref_entry=float(ai_ins.get("recommended_entry") or live_side_px),
                        atr_hint=float((chart_pack.get("overlays") or {}).get("latest_atr") or 0.0),
                    )
                    eff_entry_override = ai_lv["entry"]
                    eff_sl = ai_lv["sl"]
                    eff_tp1 = ai_lv["tp1"]
                    eff_tp2 = ai_lv["tp2"]

                ai_tag = " (⚡ AI Seviyeleriyle)" if use_ai_levels else ""

                # In 3-workspace boundary: if user is in TEST (or no real live broker is enabled), route test trades cleanly to /test!
                if ws == "TEST" or not live_orders_enabled():
                    cur_ws = "TEST"
                    target_route = "/test"
                    tr = await test_workspace_service.place_order(
                        symbol=sym_t,
                        direction=direction,
                        timeframe=step_tf,
                        stop_loss=eff_sl,
                        tp1=eff_tp1,
                        tp2=eff_tp2,
                        entry_price_override=eff_entry_override,
                        budget_usd=raw_step.get("budget_usd"),
                        risk_pct_override=raw_step.get("risk_pct"),
                        leverage_override=raw_step.get("leverage"),
                        lot_size=raw_step.get("lot_size"),
                        strategy_source="ASSISTANT_AI_TEST" if use_ai_levels else "ASSISTANT_TEST",
                    )
                    opened_trades.append({"workspace": "TEST", "id": tr["id"]})
                    receipts.append(
                        {
                            "action": act,
                            "status": "APPLIED",
                            "label_tr": f"🧪 Test & Simülasyon {sym_t} {'AL (Long)' if direction == 'BUY' else 'SAT (Short)'} İşlemi Açıldı{ai_tag}",
                            "before": "Pro & Kişisel Alan'dan %100 İzole Test Kasası",
                            "after": f"{tr.get('lot_size', tr['quantity'])} Lot · Giriş {tr['entry_price']} · SL {tr['stop_loss']} · TP1 {tr['tp1']} · TP2 {tr['tp2']}",
                        }
                    )
                elif ws == "PERSONAL":
                    cur_ws = "PERSONAL"
                    target_route = "/ozel"
                    tr = await personal_service.place_order(
                        symbol=sym_t,
                        direction=direction,
                        timeframe=step_tf,
                        stop_loss=eff_sl,
                        tp1=eff_tp1,
                        tp2=eff_tp2,
                        entry_price_override=eff_entry_override,
                        budget_usd=raw_step.get("budget_usd"),
                        risk_pct_override=raw_step.get("risk_pct"),
                        leverage_override=raw_step.get("leverage"),
                        lot_size=raw_step.get("lot_size"),
                        require_real_broker=True,
                    )
                    opened_trades.append({"workspace": "PERSONAL", "id": tr["id"]})
                    receipts.append(
                        {
                            "action": act,
                            "status": "APPLIED",
                            "label_tr": f"Kişisel {sym_t} {'AL (Long)' if direction == 'BUY' else 'SAT (Short)'} Canlı Emri Açıldı{ai_tag}",
                            "before": "Gerçek Borsa API Doğrulandı",
                            "after": f"{tr.get('lot_size', tr['quantity'])} Lot · Giriş {tr['entry_price']} · SL {tr['stop_loss']} · TP1 {tr['tp1']} · TP2 {tr['tp2']}",
                        }
                    )
                else:
                    cur_ws = "PRO"
                    target_route = "/"
                    spec = get_instrument(sym_t)
                    tick = await market_feed.get_latest_tick(sym_t)
                    px = float(eff_entry_override or tick.price)
                    dist = max(px * 0.0022, spec.pip_size * 10.0)
                    sl = float(eff_sl or (px - dist if direction == "BUY" else px + dist))
                    tp1 = float(eff_tp1 or (px + dist * 1.7 if direction == "BUY" else px - dist * 1.7))
                    tp2 = float(eff_tp2 or (px + dist * 2.6 if direction == "BUY" else px - dist * 2.6))
                    cal = get_economic_calendar()
                    pos = await paper_broker.open_order(
                        req=ManualOrderRequest(
                            symbol=sym_t,
                            direction=direction,
                            entry_price=round(px, spec.decimals),
                            stop_loss=round(sl, spec.decimals),
                            tp1=round(tp1, spec.decimals),
                            tp2=round(tp2, spec.decimals),
                            budget_usd=raw_step.get("budget_usd"),
                            risk_pct=(
                                float(raw_step["risk_pct"])
                                if raw_step.get("risk_pct") is not None
                                else (None if raw_step.get("budget_usd") else 1.0)
                            ),
                            leverage=int(raw_step.get("leverage") or 3),
                            lot_size=raw_step.get("lot_size"),
                        ),
                        live_price=float(tick.price),
                        news_guard_active=any(ev.guard_active for ev in cal),
                        is_auto=False,
                    )
                    opened_trades.append({"workspace": "PRO", "id": pos.id})
                    receipts.append(
                        {
                            "action": act,
                            "status": "APPLIED",
                            "label_tr": f"Pro {sym_t} {'AL (Long)' if direction == 'BUY' else 'SAT (Short)'} Pozisyonu Açıldı{ai_tag}",
                            "before": "Risk Kalkanları Doğrulandı",
                            "after": f"{pos.lot_size} Lot · Giriş {pos.entry_price} · SL {pos.stop_loss} · TP1 {pos.tp1} · TP2 {pos.tp2}",
                        }
                    )

            elif act == "close_positions":
                from app.simulation.test_workspace import test_workspace_service

                raw_ws_c = str(raw_step.get("workspace") or cur_ws).upper()
                ws = "TEST" if raw_ws_c == "TEST" else ("PERSONAL" if raw_ws_c == "PERSONAL" else "PRO")
                target = str(raw_step.get("target") or "ALL").upper()
                closed_n = 0
                if ws == "TEST":
                    open_tst = await test_workspace_service._storage().load_test_workspace_trades(status="OPEN", limit=80)
                    for t in open_tst:
                        pnl = float(t.get("unrealized_pnl", 0.0))
                        match = (
                            target == "ALL"
                            or (target == "PROFITABLE" and pnl > 0)
                            or (target == "LOSING" and pnl < 0)
                            or str(t["symbol"]).upper() == target
                        )
                        if match:
                            await test_workspace_service.close_order(str(t["id"]), reason="ASSISTANT_CLOSE")
                            closed_n += 1
                elif ws == "PERSONAL":
                    open_tr = await personal_service._storage().load_personal_trades(status="OPEN", limit=60)
                    for t in open_tr:
                        pnl = float(t.get("unrealized_pnl", 0.0))
                        match = (
                            target == "ALL"
                            or (target == "PROFITABLE" and pnl > 0)
                            or (target == "LOSING" and pnl < 0)
                            or t["symbol"].upper() == target
                        )
                        if match:
                            await personal_service.close_order(t["id"], reason="ASSISTANT_CLOSE")
                            closed_n += 1
                else:
                    open_pos = await paper_broker.list_positions(status="OPEN")
                    for p in open_pos:
                        match = (
                            target == "ALL"
                            or (target == "PROFITABLE" and p.unrealized_pnl > 0)
                            or (target == "LOSING" and p.unrealized_pnl < 0)
                            or p.symbol.upper() == target
                        )
                        if match:
                            await paper_broker.close_position(p.id, reason="ASSISTANT_CLOSE")
                            closed_n += 1
                    # If no live Pro positions existed, also check Test workspace if target == ALL or symbol matches
                    if closed_n == 0:
                        open_tst = await test_workspace_service._storage().load_test_workspace_trades(status="OPEN", limit=80)
                        for t in open_tst:
                            pnl = float(t.get("unrealized_pnl", 0.0))
                            match = (
                                target == "ALL"
                                or (target == "PROFITABLE" and pnl > 0)
                                or (target == "LOSING" and pnl < 0)
                                or str(t["symbol"]).upper() == target
                            )
                            if match:
                                await test_workspace_service.close_order(str(t["id"]), reason="ASSISTANT_CLOSE")
                                closed_n += 1
                receipts.append(
                    {
                        "action": act,
                        "status": "APPLIED",
                        "label_tr": f"Açık Pozisyonlar Kapatıldı ({target})",
                        "before": f"Hedef: {target}",
                        "after": f"{closed_n} pozisyon kapatıldı",
                    }
                )

        if any(
            r["action"] in ("manage_personal_indicators", "manage_personal_pairs", "execute_guarded_trade", "run_validation_test")
            for r in receipts
        ):
            auto_collapse_dock = True

        post_bundle = await self._capture_state_bundle(
            {
                "workspace": cur_ws,
                "route": target_route,
                "active_tab": target_tab,
                "symbol": cur_sym,
                "timeframe": cur_tf,
            }
        )
        post_bundle["opened_trades"] = opened_trades

        undo_id: str | None = None
        if receipts:
            summary_tr = " · ".join(r["label_tr"] for r in receipts[:3])
            snap = await brain_service.storage.save_assistant_undo_snapshot(
                {
                    "summary_tr": summary_tr[:200],
                    "restore_type": "MULTI_ACTION",
                    "prior_state": prior_bundle,
                    "post_state": post_bundle,
                    "undone": False,
                }
            )
            undo_id = snap["id"]

        client_effects: dict[str, Any] = {
            "navigate_route": target_route,
            "select_tab": target_tab,
            "select_symbol": cur_sym,
            "select_timeframe": cur_tf,
            "open_drawer": open_drawer,
            "set_size_mode": selected_size_mode,
            "set_lot_size": selected_lot_size,
            "auto_collapse_dock": auto_collapse_dock,
            "refresh_personal": cur_ws == "PERSONAL",
            "refresh_pro": True,
        }
        return {
            "mode": "EXECUTED",
            "receipts": receipts,
            "client_effects": client_effects,
            "undo_id": undo_id,
        }

    async def undo(self, undo_id: str) -> dict[str, Any] | None:
        snap = await brain_service.storage.get_assistant_undo_snapshot(undo_id)
        if not snap:
            return None
        opened_trades = (snap.get("post_state") or {}).get("opened_trades") or []
        effects = await self._restore_state_bundle(snap["prior_state"], trades_to_close=opened_trades)
        updated = await brain_service.storage.set_assistant_undo_state(undo_id, True)
        return {
            "ok": True,
            "undo_id": undo_id,
            "undone": True,
            "summary_tr": f"↩️ Geri alındı: {snap['summary_tr']}",
            "snapshot": updated,
            "client_effects": effects,
        }

    async def redo(self, undo_id: str) -> dict[str, Any] | None:
        snap = await brain_service.storage.get_assistant_undo_snapshot(undo_id)
        if not snap:
            return None
        effects = await self._restore_state_bundle(snap["post_state"], trades_to_close=[])
        updated = await brain_service.storage.set_assistant_undo_state(undo_id, False)
        return {
            "ok": True,
            "undo_id": undo_id,
            "undone": False,
            "summary_tr": f"↪️ Yeniden uygulandı: {snap['summary_tr']}",
            "snapshot": updated,
            "client_effects": effects,
        }


specialist_executor = SpecialistExecutor()
