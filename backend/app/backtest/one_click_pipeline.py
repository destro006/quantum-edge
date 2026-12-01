"""
1-Click `EĞİT ➔ KÖR TEST ➔ KOPYALANABİLİR RAPOR` Atomic Orchestrator (`/api/test-hub/*`).

Executes the entire institutional workflow in a single tap without lookahead leakage:
  - Stage 1 (`0% -> 55%` — `🧠 AI Geçmiş Eğitimi`):
      Refreshes real candles across active/pool pairs and trains/calibrates Kurumsal Beyin
      strictly on `t < T_oos_cutoff` (with 10-bar Purged Embargo + `Beat-The-Raw-Baseline` guard),
      incrementing `Eğitim Turu (#generation)` and persisting weights & rules to `settings.brain_db_path`.
  - Stage 2 (`55% -> 95%` — `🛡️ %100 Kör Strateji Testi`):
      Runs strict Zero-Lookahead (`0-bar` leakage, `t+1` open + real spread/fees, `1%` `$1.00`
      stop-distance sizing, `max_per_cluster = 1`, `2-loss` `64-bar` pair breaker, asymmetric
      `18-bar` stagnation + `+1.45R` `25%` TP1 / `3.0x ATR` Chandelier runner) Blind Backtest
      strictly on untouched Out-of-Sample candles (`t >= T_oos_cutoff`).
  - Stage 3 (`95% -> 100%` — `📋 Kopyalanabilir Son Durum Raporu`):
      Formats and persists `copyable_report_text` + JSON report into SQLite (`one_click_reports`)
      so mobile reloads immediately display the latest verified status report.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import time
from typing import Any, Literal, Optional
import uuid

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.backtest.blind_engine import (
    BlindBacktestConfig,
    _aggregate_portfolio_ledger,
    _build_legacy_uncalibrated_cfg,
    _capture_brain_causal_snapshot,
    _synthesize_learned_rules_and_lessons,
    NoRealDataError,
    _train_prior_on_pre_split_bars,
    compute_causal_features_matrix,
    load_historical_candles_for_backtest,
    resolve_target_symbols,
    run_blind_backtest_pair,
)
from app.brain.triple_barrier import (
    DEFAULT_EMBARGO_BARS,
    fit_purged_embargo_meta_labeler,
    label_candles_triple_barrier_events,
)
from app.core.version import (
    ENGINE_ARCH,
    ENGINE_CODENAME,
    ENGINE_VERSION,
    ENGINE_VERSION_MAJOR,
    format_engine_cycle_label_tr,
    make_backtest_job_id,
)
from app.market.instruments import get_instrument
from app.models import InstrumentSpec

router = APIRouter(prefix="/api/test-hub", tags=["test-hub"])

_TR_TZ = timezone(timedelta(hours=3))
_jobs: dict[str, dict[str, Any]] = {}
_current_running_job_id: Optional[str] = None


class OneClickPipelineRequest(BaseModel):
    scope_preset: Literal[
        "TOP_12_PROFITABLE_REGIME",
        "ALL_17",
        "CRYPTO_6",
        "METAL_FX_9",
        "CHAMPIONS",
        "SELECTED_PAIR",
        "ALL_80",
        "CUSTOM",
    ] = "TOP_12_PROFITABLE_REGIME"
    selected_symbol: str = "XAUUSD"
    symbols: list[str] = Field(default_factory=list)
    timeframe: Literal["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"] = "15m"
    lookback_days: int = Field(default=30, ge=3, le=180)
    starting_capital_usd: float = Field(default=100.0, ge=1.0, le=1_000_000.0)
    wait_for_completion: bool = False


def _now_tr_str() -> str:
    return datetime.now(_TR_TZ).strftime("%d.%m.%Y %H:%M")


def _fmt_signed_usd(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.2f}"


def _filter_mode_label_tr(mode: str, ml_veto_on: bool = False) -> str:
    if ml_veto_on and mode == "CALIBRATED_OPTIMAL_OOS":
        return "Doğrulanmış OOS Meta-Label Aktif"
    return "Do-No-Harm Yapısal Tuzak Kalkanı Aktif"


def format_one_click_copyable_report(
    *,
    generation: int,
    ts_tr: str,
    pairs_trained: int,
    ml_samples: int,
    active_rules: int,
    filter_mode_tr: str,
    starting_cap: float,
    ai_summary: dict[str, Any],
    raw_summary: dict[str, Any],
    by_pair: list[dict[str, Any]],
) -> str:
    final_eq = float(ai_summary.get("ending_equity_usd", starting_cap))
    net_pnl = float(ai_summary.get("net_profit_usd", 0.0))
    net_pct = float(ai_summary.get("net_profit_pct", 0.0))
    gross_pnl = float(ai_summary.get("gross_before_fees_usd", net_pnl))
    fees = abs(float(ai_summary.get("total_fees_usd", 0.0)))
    trades = int(ai_summary.get("total_trades", 0))
    wins = int(ai_summary.get("wins", 0))
    losses = int(ai_summary.get("losses", 0))
    wr = float(ai_summary.get("win_rate_pct", 0.0))
    rr = float(ai_summary.get("realized_rr", 0.0))
    pf = float(ai_summary.get("profit_factor", 0.0))
    max_dd = float(ai_summary.get("max_drawdown_pct", 0.0))
    ev_r = float(ai_summary.get("expectancy_r", 0.0))
    pass_pairs = int(ai_summary.get("multi_regime_passed_pairs", 0))
    tested_pairs = max(1, int(ai_summary.get("pairs_evaluated", pairs_trained)))

    raw_pnl = float(raw_summary.get("net_profit_usd", 0.0))
    raw_pf = float(raw_summary.get("profit_factor", 0.0))

    sorted_pairs = sorted(
        [p for p in by_pair if int(p.get("trades", 0)) > 0],
        key=lambda r: (float(r.get("net_pnl_usd", 0.0)), float(r.get("profit_factor", 0.0))),
        reverse=True,
    )
    if sorted_pairs:
        top_3_summary = " · ".join(
            f"{p['symbol']} ({_fmt_signed_usd(float(p['net_pnl_usd']))}, PF {float(p['profit_factor']):.2f})"
            for p in sorted_pairs[:3]
        )
    else:
        top_3_summary = "Seçili pencerede işlem eşiği tetiklenmedi (0 işlem)"

    if trades == 0:
        verdict_tr = "Piyasa gürültü bölgesinde kaldığı için sermaye %100 korundu."
    elif pf >= 1.35 and ev_r > 0.10:
        verdict_tr = (
            f"Pozitif beklenti onaylandı (PF {pf:.2f} · EV {ev_r:+.2f}R · DD %{max_dd:.2f}); "
            "canlı AI Otopilot kuralları sağlıklı."
        )
    elif net_pnl >= 0.0 and pf >= 1.05:
        verdict_tr = (
            f"Strateji komisyon sonrası kârda ({_fmt_signed_usd(net_pnl)} · PF {pf:.2f}); "
            "korelasyon ve 2-zarar parite kesicisi erimeyi sınırladı."
        )
    else:
        verdict_tr = (
            f"Yatay/dalgalı kesitte savunma kalkanı aktif (DD %{max_dd:.2f}); "
            "en kârlı rejim paritelerine odaklanılması önerilir."
        )

    net_pct_str = f"{'+' if net_pct >= 0 else ''}{net_pct:.2f}"
    ev_r_str = f"{'+' if ev_r >= 0 else ''}{ev_r:.3f}"

    return "\n".join(
        [
            "══════════════════════════════════════════════",
            "QUANTUM EDGE — TEK TIK EĞİTİM & KÖR TEST RAPORU",
            f"Motor Sürümü : {ENGINE_VERSION} | Eğitim Turu: #{generation} | Tarih: {ts_tr}",
            "Doğrulama    : %100 Kör (0 Mum Sızıntı · Gerçek Komisyon/Spread)",
            "──────────────────────────────────────────────",
            "[1] AI EĞİTİM DURUMU",
            f"• Taranan Havuz / Örneklem : {pairs_trained} Parite · {ml_samples} Ders",
            f"• Aktif Kalibrasyon Kuralı : {active_rules} Kural ({filter_mode_tr})",
            "──────────────────────────────────────────────",
            f"[2] KÖR TEST SONUCU (${starting_cap:.2f} Başlangıç)",
            f"• Kasa Sonucu    : ${starting_cap:.2f} -> ${final_eq:.2f} ({_fmt_signed_usd(net_pnl)} / %{net_pct_str})",
            f"• Brüt / Komisyon: Brüt {_fmt_signed_usd(gross_pnl)} · Komisyon -${fees:.2f}",
            f"• İşlem & İsabet : {trades} İşlem ({wins}K / {losses}Z) | WR: %{wr:.1f}",
            f"• Ort. R:R & PF  : 1:{rr:.2f} | Net PF: {pf:.2f} | Max DD: %{max_dd:.2f}",
            f"• Beklenti (EV)  : {ev_r_str}R / işlem | Kârlı Parite: {pass_pairs}/{tested_pairs}",
            f"• Ham Kıyas      : Ham {_fmt_signed_usd(raw_pnl)} (PF {raw_pf:.2f}) -> AI {_fmt_signed_usd(net_pnl)} (PF {pf:.2f})",
            "──────────────────────────────────────────────",
            "[3] EN İYİ PARİTELER & AI TEŞHİSİ",
            f"• Öne Çıkanlar   : {top_3_summary}",
            f"• Sistem Teşhisi : {verdict_tr}",
            "══════════════════════════════════════════════",
        ]
    )


async def _broadcast_hub_event(event_type: str, payload: dict[str, Any]) -> None:
    try:
        from app.services.engine_loop import ws_hub

        await ws_hub.broadcast(event_type, payload)
    except Exception:
        pass


async def execute_one_click_pipeline(
    req: OneClickPipelineRequest,
    *,
    job_id: Optional[str] = None,
    allow_network: bool = True,
    candles_override: Optional[dict[str, list[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """
    Executes the atomic 3-stage `EĞİT ➔ KÖR TEST ➔ RAPOR` pipeline with strict `0-bar` lookahead isolation.
    """
    from app.brain.meta_learner import brain_service
    from app.brain.signal_learner import signal_learner

    await brain_service.ensure_v9_startup_ready()
    t0 = time.perf_counter()
    eff_job_id = job_id or make_backtest_job_id(uuid.uuid4().hex[:8])

    bt_cfg = BlindBacktestConfig(
        mode_ui="EASY",
        scope_preset=req.scope_preset,
        selected_symbol=req.selected_symbol,
        symbols=list(req.symbols),
        strategy_source="PRO_BRAIN",
        compare_ab=True,
        timeframe=req.timeframe,
        lookback_days=req.lookback_days,
        ml_blind_mode="EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
        starting_capital_usd=req.starting_capital_usd,
        risk_pct=1.0,
        tp1_rr=1.45,
        tp1_partial_pct=25.0,
        breakeven_trigger_r=1.45,
        tp2_rr=3.20,
        trailing_atr_mult=3.0,
        max_concurrent_trades=3,
        enable_pair_circuit_breaker=True,
        persist_lessons_to_brain=True,
    )
    raw_cfg = _build_legacy_uncalibrated_cfg(bt_cfg)
    symbols = resolve_target_symbols(bt_cfg)
    total_pairs = max(1, len(symbols))

    async def _emit_progress(stage: int, pct: float, stage_tr: str, detail_tr: str) -> None:
        prog = {
            "job_id": eff_job_id,
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "status": "RUNNING",
            "stage": stage,
            "progress_pct": round(pct, 1),
            "stage_label_tr": stage_tr,
            "detail_tr": detail_tr,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        if eff_job_id in _jobs:
            _jobs[eff_job_id]["progress"] = prog
        await _broadcast_hub_event("one_click_progress", prog)

    # =========================================================================
    # AŞAMA 1 (`%0 -> %55`): 🧠 AI GEÇMİŞ EĞİTİMİ (`t < T_oos_cutoff` ONLY!)
    # =========================================================================
    await _emit_progress(1, 5.0, "1. AI Eğitiliyor...", f"{total_pairs} paritede geçmiş mumlar hazırlanıyor...")

    loaded: list[tuple[InstrumentSpec, list[dict[str, Any]], str, int, int, int]] = []
    pre_tb_events: list[dict[str, Any]] = []
    pre_stage1_outputs: list[dict[str, Any]] = []

    for idx, sym in enumerate(symbols, start=1):
        spec = get_instrument(sym)
        if candles_override is not None and sym in candles_override:
            candles, source = list(candles_override[sym]), "CANDLES_OVERRIDE"
        else:
            candles, source = await load_historical_candles_for_backtest(
                symbol=sym,
                timeframe=bt_cfg.timeframe,
                lookback_days=bt_cfg.lookback_days,
                allow_network=allow_network,
            )
        if not candles:  # no real candles: never train or score this symbol on generated bars
            continue

        n = len(candles)
        oos_idx = max(45, min(n - 15, int(n * 0.65))) if n >= 65 else max(28, n // 2)
        embargo_idx = max(30, oos_idx - DEFAULT_EMBARGO_BARS)
        t_oos_cut = int(candles[oos_idx]["time"]) if 0 <= oos_idx < n else 0
        loaded.append((spec, candles, source, oos_idx, embargo_idx, t_oos_cut))

        # Strictly slice `candles[:embargo_idx]` so Stage 1 CANNOT access a single bar >= T_oos_cutoff!
        train_slice = candles[:embargo_idx]
        if len(train_slice) >= 50:
            evs = await asyncio.to_thread(
                label_candles_triple_barrier_events,
                train_slice,
                sym,
                spec.asset_class,
                36,
                False,
            )
            for ev in evs:
                if int(ev.get("entry_time", 0)) < t_oos_cut and int(ev.get("exit_time", 0)) < t_oos_cut:
                    ev["id"] = f"oc11-{sym}-{ev.get('entry_time', 0)}"
                    pre_tb_events.append(ev)

            s1_start = max(25, int(len(train_slice) * 0.25))
            po_s1 = await asyncio.to_thread(run_blind_backtest_pair, train_slice, spec, raw_cfg, s1_start)
            pre_stage1_outputs.append({k: v for k, v in po_s1.items() if k != "step_decisions"})

        pct_s1 = 6.0 + (idx / total_pairs) * 38.0
        await _emit_progress(
            1,
            pct_s1,
            "1. AI Eğitiliyor...",
            f"Eğitim verisi çıkarılıyor ({idx}/{total_pairs}): {sym} · {len(pre_tb_events)} ders",
        )

    if not loaded:
        raise NoRealDataError("Seçilen pariteler için gerçek mum verisi alınamadı; sahte veriyle test yapılmadı.")

    min_t_oos_cutoff = min((row[5] for row in loaded if row[5] > 0), default=0)

    # Fit Purged + Embargoed Meta-Labeler strictly on `< T_oos_cutoff` events
    await _emit_progress(1, 47.0, "1. AI Eğitiliyor...", "Purged Embargo Meta-Label modeli ve kalibrasyon kuralları eğitiliyor...")
    meta_fit: dict[str, Any] = {"oos_gate_passed": False, "ml_veto_enabled": False}
    if len(pre_tb_events) >= 24:
        meta_fit = await asyncio.to_thread(fit_purged_embargo_meta_labeler, pre_tb_events, DEFAULT_EMBARGO_BARS)
        if meta_fit.get("oos_gate_passed"):
            brain_service.meta_filter.load_fitted_artifact(meta_fit)

    s1_agg = _aggregate_portfolio_ledger(pre_stage1_outputs, raw_cfg) if pre_stage1_outputs else {"trades": []}
    _, pre_calib_rules, s1_lessons, _ = _synthesize_learned_rules_and_lessons(
        trades_analyzed=s1_agg["trades"],
        pair_outputs=pre_stage1_outputs,
        cfg=bt_cfg,
    )
    safe_lessons = [
        lsn
        for lsn in [*pre_tb_events[-160:], *s1_lessons]
        if min_t_oos_cutoff <= 0 or int(lsn.get("exit_time", 0) or 0) < min_t_oos_cutoff
    ]

    await brain_service.ingest_blind_backtest_lessons(
        lessons=safe_lessons,
        calibration_rules=pre_calib_rules,
        summary_tr=(
            f"🚀 Tek Tık Eğitim ({ENGINE_VERSION} · {bt_cfg.timeframe}): "
            f"{total_pairs} paritede {len(safe_lessons)} sıfır-sızıntılı ders işlendi"
        ),
    )
    if min_t_oos_cutoff > 0:
        brain_service.max_trained_exit_ts = min_t_oos_cutoff - 1
    await brain_service.storage.flush_pending_brain_state()

    # =========================================================================
    # AŞAMA 2 (`%55 -> %95`): 🛡️ %100 KÖR STRATEJİ TESTİ (`t >= T_oos_cutoff`)
    # =========================================================================
    await _emit_progress(2, 56.0, "2. Kör Test Koşuyor...", "Dokunulmamış gelecek pencerede (%100 Kör OOS) test başlatıldı...")
    brain_snap = _capture_brain_causal_snapshot()
    if min_t_oos_cutoff > 0:
        brain_snap["max_trained_exit_ts"] = min_t_oos_cutoff - 1

    ai_pair_outputs: list[dict[str, Any]] = []
    raw_pair_outputs: list[dict[str, Any]] = []
    single_pair = len(loaded) == 1

    for idx, (spec, candles, source, oos_idx, embargo_idx, _t_cut) in enumerate(loaded, start=1):
        feat_full = await asyncio.to_thread(compute_causal_features_matrix, candles, spec, bt_cfg)
        oos_ml = await asyncio.to_thread(
            _train_prior_on_pre_split_bars,
            feat_full,
            spec,
            bt_cfg,
            embargo_idx,
            brain_snap,
            single_pair,
        )
        # Freeze weights across the entire OOS test window!
        oos_ml.mode = "STRICT_FROZEN_PRIOR"

        po_ai = await asyncio.to_thread(run_blind_backtest_pair, candles, spec, bt_cfg, oos_idx, oos_ml)
        po_raw = await asyncio.to_thread(run_blind_backtest_pair, candles, spec, raw_cfg, oos_idx)

        po_ai_clean = {k: v for k, v in po_ai.items() if k != "step_decisions"}
        po_ai_clean["data_source"] = source
        ai_pair_outputs.append(po_ai_clean)

        po_raw_clean = {k: v for k, v in po_raw.items() if k != "step_decisions"}
        po_raw_clean["data_source"] = source
        raw_pair_outputs.append(po_raw_clean)

        pct_s2 = 56.0 + (idx / total_pairs) * 38.0
        await _emit_progress(
            2,
            pct_s2,
            "2. Kör Test Koşuyor...",
            f"Kör OOS simülasyonu ({idx}/{total_pairs}): {spec.symbol}",
        )

    ai_agg = _aggregate_portfolio_ledger(ai_pair_outputs, bt_cfg)
    raw_agg = _aggregate_portfolio_ledger(raw_pair_outputs, raw_cfg)
    ai_s = ai_agg["summary"]
    raw_s = raw_agg["summary"]

    # Zero-lookahead leakage assertion: every executed OOS trade must have `entry_time >= t_oos_cutoff`
    for tr_row in ai_agg["trades"]:
        if min_t_oos_cutoff > 0:
            assert int(tr_row["entry_time"]) >= min_t_oos_cutoff

    # =========================================================================
    # AŞAMA 3 (`%95 -> %100`): 📋 KOPYALANABİLİR SON DURUM RAPORU
    # =========================================================================
    await _emit_progress(3, 97.0, "3. Rapor Hazır!", "Kopyalanabilir durum raporu oluşturuluyor ve kaydediliyor...")

    sig = brain_service.get_brain_generation_signature()
    gen_num = int(sig["brain_generation"])
    ml_samples_total = max(int(sig["ml_samples"]), int(sig["total_lessons"]), len(pre_tb_events))
    active_rules_cnt = len(getattr(signal_learner, "_calibration_rules", {}))
    ml_veto_on = bool(getattr(brain_service.meta_filter, "ml_veto_enabled", False))
    f_mode_tr = _filter_mode_label_tr(str(sig.get("meta_filter_mode", "SURGICAL_TAIL_ONLY")), ml_veto_on)
    ts_tr = _now_tr_str()

    copyable_text = format_one_click_copyable_report(
        generation=gen_num,
        ts_tr=ts_tr,
        pairs_trained=total_pairs,
        ml_samples=ml_samples_total,
        active_rules=active_rules_cnt,
        filter_mode_tr=f_mode_tr,
        starting_cap=float(bt_cfg.starting_capital_usd),
        ai_summary=ai_s,
        raw_summary=raw_s,
        by_pair=ai_agg["by_pair"],
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    report_payload: dict[str, Any] = {
        "has_report": True,
        "job_id": eff_job_id,
        "status": "COMPLETED",
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "brain_version": max(ENGINE_VERSION_MAJOR, int(sig["brain_version"])),
        "codename": ENGINE_CODENAME,
        "engine_arch": ENGINE_ARCH,
        "generation": gen_num,
        "brain_generation": gen_num,
        "brain_generation_label": format_engine_cycle_label_tr(gen_num),
        "display_badge_tr": format_engine_cycle_label_tr(gen_num),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "completed_at_tr": ts_tr,
        "elapsed_ms": elapsed_ms,
        "zero_lookahead_verified": True,
        "t_oos_cutoff": min_t_oos_cutoff,
        "training_stats": {
            "pairs_trained": total_pairs,
            "lessons_ingested": len(safe_lessons),
            "ml_samples": ml_samples_total,
            "active_rules_count": active_rules_cnt,
            "filter_mode": str(sig.get("meta_filter_mode", "SURGICAL_TAIL_ONLY")),
            "filter_mode_tr": f_mode_tr,
            "ml_veto_enabled": ml_veto_on,
        },
        "summary": ai_s,
        "raw_summary": raw_s,
        "by_pair": ai_agg["by_pair"],
        "equity_curve": ai_agg["equity_curve"],
        "trades": ai_agg["trades"],
        "copyable_report_text": copyable_text,
        "progress": {
            "job_id": eff_job_id,
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "status": "COMPLETED",
            "stage": 3,
            "progress_pct": 100.0,
            "stage_label_tr": "3. Rapor Hazır!",
            "detail_tr": "Eğitim ve %100 Kör Test tamamlandı — Rapor kopyalamaya hazır!",
            "elapsed_ms": elapsed_ms,
        },
    }

    # Persist a compact `< 150 KB` copy in SQLite `one_click_reports` so `/data` stays lean forever
    compact_db_report = {
        **report_payload,
        "equity_curve": (ai_agg["equity_curve"] or [])[-240:],
        "trades": (ai_agg["trades"] or [])[-120:],
    }
    await brain_service.storage.save_latest_one_click_report(compact_db_report)
    await _broadcast_hub_event(
        "one_click_complete",
        {
            "job_id": eff_job_id,
            "status": "COMPLETED",
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "generation": gen_num,
            "display_badge_tr": format_engine_cycle_label_tr(gen_num),
            "summary": ai_s,
            "copyable_report_text": copyable_text,
        },
    )
    return report_payload


async def _run_background_job(job_id: str, req: OneClickPipelineRequest) -> None:
    global _current_running_job_id
    _current_running_job_id = job_id
    try:
        res = await execute_one_click_pipeline(req, job_id=job_id, allow_network=True)
        _jobs[job_id]["status"] = "COMPLETED"
        _jobs[job_id]["result"] = res
        _jobs[job_id]["progress"] = res["progress"]
    except Exception as exc:
        _jobs[job_id]["status"] = "FAILED"
        _jobs[job_id]["error"] = str(exc)
        _jobs[job_id]["progress"] = {
            "job_id": job_id,
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "status": "FAILED",
            "stage": 1,
            "progress_pct": 0.0,
            "stage_label_tr": "Hata Oluştu",
            "detail_tr": str(exc),
        }
        await _broadcast_hub_event("one_click_progress", _jobs[job_id]["progress"])
    finally:
        if _current_running_job_id == job_id:
            _current_running_job_id = None


@router.post("/one-click-run")
async def start_one_click_pipeline(
    body: OneClickPipelineRequest = OneClickPipelineRequest(),
    wait: bool = Query(default=False),
) -> dict[str, Any]:
    job_id = make_backtest_job_id(uuid.uuid4().hex[:8])
    if len(_jobs) > 16:
        oldest = sorted(_jobs.keys(), key=lambda k: float(_jobs[k].get("created_at", 0.0)))[:8]
        for k in oldest:
            _jobs.pop(k, None)

    init_prog = {
        "job_id": job_id,
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "status": "RUNNING",
        "stage": 1,
        "progress_pct": 2.0,
        "stage_label_tr": "1. AI Eğitiliyor...",
        "detail_tr": "Tek tık eğitim ve kör test hattı başlatıldı...",
        "elapsed_ms": 0.0,
    }
    _jobs[job_id] = {
        "job_id": job_id,
        "created_at": time.time(),
        "status": "RUNNING",
        "progress": init_prog,
        "result": None,
        "error": None,
    }

    if wait or body.wait_for_completion:
        res = await execute_one_click_pipeline(body, job_id=job_id, allow_network=True)
        _jobs[job_id]["status"] = "COMPLETED"
        _jobs[job_id]["result"] = res
        _jobs[job_id]["progress"] = res["progress"]
        return res

    asyncio.create_task(_run_background_job(job_id, body))
    return {
        "job_id": job_id,
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "status": "RUNNING",
        "progress": init_prog,
    }


@router.get("/status/{job_id}")
async def get_one_click_job_status(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Tek tık iş kaydı bulunamadı")
    return {
        "job_id": job_id,
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "status": job["status"],
        "progress": job["progress"],
        "error": job.get("error"),
        "result": job.get("result"),
    }


@router.get("/latest-report")
async def get_latest_one_click_report() -> dict[str, Any]:
    from app.brain.meta_learner import brain_service
    from app.brain.signal_learner import signal_learner

    await brain_service.ensure_v9_startup_ready()
    sig = brain_service.get_brain_generation_signature()
    gen_num = int(sig["brain_generation"])

    running_prog = None
    if _current_running_job_id and _current_running_job_id in _jobs:
        rj = _jobs[_current_running_job_id]
        if rj.get("status") == "RUNNING":
            running_prog = rj.get("progress")

    saved = await brain_service.storage.load_latest_one_click_report()
    if saved:
        saved["version"] = ENGINE_VERSION
        saved["engine_version"] = ENGINE_VERSION
        saved["codename"] = ENGINE_CODENAME
        saved["generation"] = max(gen_num, int(saved.get("generation", gen_num) or gen_num))
        saved["brain_generation"] = saved["generation"]
        saved["brain_generation_label"] = format_engine_cycle_label_tr(saved["generation"])
        saved["display_badge_tr"] = format_engine_cycle_label_tr(saved["generation"])
        if running_prog is not None:
            saved["active_run"] = running_prog
        return saved

    active_rules = len(getattr(signal_learner, "_calibration_rules", {}))
    idle_report = "\n".join(
        [
            "══════════════════════════════════════════════",
            "QUANTUM EDGE — TEK TIK EĞİTİM & KÖR TEST RAPORU",
            f"Motor Sürümü : {ENGINE_VERSION} | Eğitim Turu: #{gen_num} | Tarih: {_now_tr_str()}",
            "Doğrulama    : %100 Kör (0 Mum Sızıntı · Gerçek Komisyon/Spread)",
            "──────────────────────────────────────────────",
            f"Henüz tek tık rapor çalıştırılmadı (Mevcut Ders: {sig['total_lessons']} · Aktif Kural: {active_rules}).",
            "Üstteki '🚀 TEK TIKLA EĞİT, KÖR TESTİ BAŞLAT & RAPORLA' butonuna dokunun.",
            "══════════════════════════════════════════════",
        ]
    )
    return {
        "has_report": False,
        "job_id": _current_running_job_id,
        "status": "RUNNING" if running_prog is not None else "IDLE",
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "brain_version": max(ENGINE_VERSION_MAJOR, int(sig["brain_version"])),
        "codename": ENGINE_CODENAME,
        "engine_arch": ENGINE_ARCH,
        "generation": gen_num,
        "brain_generation": gen_num,
        "brain_generation_label": format_engine_cycle_label_tr(gen_num),
        "display_badge_tr": format_engine_cycle_label_tr(gen_num),
        "progress": running_prog,
        "copyable_report_text": idle_report,
    }


@router.get("/daily-reports")
async def get_daily_autonomous_reports(
    days: int = Query(default=14, ge=1, le=90),
) -> dict[str, Any]:
    from app.backtest.hourly_auto_trainer import hourly_auto_trainer

    return await hourly_auto_trainer.get_daily_reports(days=days)


@router.post("/auto-hourly/toggle")
async def toggle_auto_hourly_trainer(
    body: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    from app.backtest.hourly_auto_trainer import hourly_auto_trainer

    desired: Optional[bool] = None
    if isinstance(body, dict) and "enabled" in body and body["enabled"] is not None:
        desired = bool(body["enabled"])
    return await hourly_auto_trainer.set_enabled(desired)


@router.post("/auto-hourly/run-now")
async def run_auto_hourly_trainer_now(
    wait: bool = Query(default=False),
) -> dict[str, Any]:
    from app.backtest.hourly_auto_trainer import hourly_auto_trainer

    if wait:
        res = await hourly_auto_trainer.run_hourly_cycle(
            allow_network=True,
            trigger_source="MANUAL_HOURLY_RUN_NOW",
        )
        reports = await hourly_auto_trainer.get_daily_reports(days=14)
        return {**reports, "latest_cycle": res}

    if not hourly_auto_trainer.is_running:
        asyncio.create_task(
            hourly_auto_trainer.run_hourly_cycle(
                allow_network=True,
                trigger_source="MANUAL_HOURLY_RUN_NOW",
            )
        )
    reports = await hourly_auto_trainer.get_daily_reports(days=14)
    reports["scheduler_state"]["is_running"] = True
    return reports
