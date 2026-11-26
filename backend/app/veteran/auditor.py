"""MarketVeteranAuditor — 30-Year Institutional Quant Self-Diagnosis & Auto-Fix Engine."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any
import uuid

import pandas as pd

from app.models import InstrumentSpec
from app.veteran.models import (
    LeakDiagnosis,
    LeakType,
    PairStyleProfile,
    ReplayMetrics,
    VeteranCommandReceipt,
    VeteranSnapshot,
)
from app.veteran.validator import run_vectorized_replay


ASSET_TR_MAP: dict[str, str] = {
    "XAUUSD": "Altında",
    "XAGUSD": "Gümüşte",
    "BTC/USDT": "BTC'de",
    "ETH/USDT": "ETH'de",
    "SOL/USDT": "SOL'da",
    "BNB/USDT": "BNB'de",
    "XRP/USDT": "XRP'de",
    "DOGE/USDT": "DOGE'da",
    "EURUSD": "EUR/USD'de",
    "GBPUSD": "GBP/USD'de",
    "USDJPY": "USD/JPY'de",
    "GBPJPY": "GBP/JPY'de",
    "AUDUSD": "AUD/USD'da",
    "USDCAD": "USD/CAD'de",
    "EURJPY": "EUR/JPY'de",
    "NAS100": "NAS100'de",
    "US30": "US30'da",
}

STYLE_TR_MAP: dict[str, str] = {
    "SCALP": "Scalp",
    "INTRADAY": "Gün İçi",
    "SWING": "Swing",
}


class MarketVeteranAuditor:
    """
    Audits market replays and live/simulated closed trades for 5 institutional profit leaks,
    validates candidate rules via vectorized replay, and deploys ONLY verified edge gains.
    """

    def diagnose_leaks(
        self,
        spec: InstrumentSpec,
        style: str,
        profile: PairStyleProfile,
        telemetry: list[dict[str, Any]],
        closed_live_trades: list[dict[str, Any]] | None = None,
    ) -> list[LeakDiagnosis]:
        diagnoses: list[LeakDiagnosis] = []
        extra_stops = [t for t in (closed_live_trades or []) if t.get("symbol") == spec.symbol and t.get("pnl", 0) < 0]

        # 1. Stop-Hunt / Premature Stop-Out Detection
        wick_hits = [t for t in telemetry if t.get("wick_stop_then_tp")]
        sl_losses = [t for t in telemetry if t.get("outcome") == "SL"]
        if (len(wick_hits) >= 1 and profile.sl_atr_mult < 1.60) or (
            len(sl_losses) >= 3 and len(wick_hits) / max(len(sl_losses), 1) >= 0.25 and profile.sl_atr_mult < 1.60
        ):
            next_sl = min(1.65, round(profile.sl_atr_mult + 0.25, 2))
            diagnoses.append(
                LeakDiagnosis(
                    leak_type="STOP_HUNT_WICK",
                    severity="HIGH" if len(wick_hits) >= 2 else "MEDIUM",
                    affected_count=len(wick_hits) + len(extra_stops),
                    evidence_tr=f"{len(wick_hits)} işlem likidite fitiliyle stop olduktan sonra hedefe yöneldi.",
                    evidence_en=f"{len(wick_hits)} trade(s) wicked out before reaching TP direction.",
                    proposed_changes={"sl_atr_mult": next_sl},
                )
            )

        # 2. Early Exit Leak (Profit Left on the Table)
        early_wins = [t for t in telemetry if t.get("pnl_r", 0) > 0 and t.get("post_exit_extra_r", 0) >= 0.70]
        if len(early_wins) >= 2 and (not profile.trailing_enabled or profile.tp_ext_mult < 1.50):
            next_tp = min(1.55, round(profile.tp_ext_mult + 0.22, 2))
            diagnoses.append(
                LeakDiagnosis(
                    leak_type="EARLY_EXIT_LEAK",
                    severity="HIGH",
                    affected_count=len(early_wins),
                    evidence_tr=f"{len(early_wins)} kârlı işlem güçlü trendde çıkış sonrası ortalama +{sum(t['post_exit_extra_r'] for t in early_wins) / len(early_wins):.1f}R daha ilerledi.",
                    evidence_en=f"{len(early_wins)} winning trades continued strongly after exit.",
                    proposed_changes={
                        "trailing_enabled": True,
                        "trailing_atr_mult": 1.25,
                        "tp_ext_mult": next_tp,
                    },
                )
            )

        # 3. Toxic Session / Choppy Hour Losses
        by_hour: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for t in telemetry:
            by_hour[int(t["entry_utc_hour"])].append(t)
        toxic_hours: list[tuple[int, float]] = []
        for hr, rows in by_hour.items():
            if hr in profile.blacklisted_utc_hours or len(rows) < 2:
                continue
            wr = sum(1 for r in rows if r["pnl_r"] > 0) / len(rows)
            net_r = sum(r["pnl_r"] for r in rows)
            if wr < 0.42 and net_r < -0.25:
                toxic_hours.append((hr, net_r))
        toxic_hours.sort(key=lambda x: x[1])
        if toxic_hours and len(profile.blacklisted_utc_hours) < 8:
            add_hours = [h for h, _ in toxic_hours[:3]]
            merged = sorted(set(profile.blacklisted_utc_hours) | set(add_hours))[:8]
            diagnoses.append(
                LeakDiagnosis(
                    leak_type="TOXIC_SESSION_HOURS",
                    severity="MEDIUM",
                    affected_count=sum(len(by_hour[h]) for h in add_hours),
                    evidence_tr=f"{', '.join(f'{h:02d}:00' for h in add_hours)} UTC yatay saatlerinde net negatif R performansı tespit edildi.",
                    evidence_en=f"Negative expectancy concentrated in {', '.join(f'{h:02d}:00' for h in add_hours)} UTC.",
                    proposed_changes={"blacklisted_utc_hours": merged},
                )
            )

        # 4. False Breakout & Spread Erosion
        weak_vol_losses = [
            t
            for t in telemetry
            if t["pnl_r"] < 0 and t.get("volume_ratio", 1.0) < max(1.12, profile.min_volume_ratio + 0.15)
        ]
        if len(weak_vol_losses) >= 2 and (profile.min_volume_ratio < 1.35 or profile.max_spread_mult > 0.70):
            next_vol = min(1.40, round(max(profile.min_volume_ratio, 0.90) + 0.20, 2))
            next_spread = max(0.70, round(profile.max_spread_mult - 0.15, 2))
            diagnoses.append(
                LeakDiagnosis(
                    leak_type="FALSE_BREAKOUT_SPREAD",
                    severity="MEDIUM",
                    affected_count=len(weak_vol_losses),
                    evidence_tr=f"{len(weak_vol_losses)} zararlı işlem düşük hacim onayı (<{next_vol}x) ve spread aşınması nedeniyle oluştu.",
                    evidence_en=f"{len(weak_vol_losses)} losing entries lacked volume expansion confirmation.",
                    proposed_changes={
                        "min_volume_ratio": next_vol,
                        "max_spread_mult": next_spread,
                    },
                )
            )

        # 5. News Shock / Volatility Spike Vulnerability
        shock_losses = [
            t
            for t in telemetry
            if t["pnl_r"] < 0 and (t.get("bar_volatility_spike") or t.get("max_favorable_r", 0) >= 0.45)
        ]
        if len(shock_losses) >= 2 and (profile.news_blackout_min < 30 or profile.breakeven_trigger_r > 0.65):
            next_blackout = min(35, profile.news_blackout_min + 10)
            next_be = max(0.55, round(min(profile.breakeven_trigger_r, 0.95) - 0.25, 2))
            diagnoses.append(
                LeakDiagnosis(
                    leak_type="NEWS_SHOCK_VULNERABILITY",
                    severity="MEDIUM",
                    affected_count=len(shock_losses),
                    evidence_tr=f"{len(shock_losses)} işlem kâra geçtikten sonra ani volatilite/haber şokuyla başa dönüp stop oldu.",
                    evidence_en=f"{len(shock_losses)} trades reversed sharply from unrealized gains during volatility spikes.",
                    proposed_changes={
                        "news_blackout_min": next_blackout,
                        "breakeven_trigger_r": next_be,
                    },
                )
            )

        return diagnoses

    def passes_profit_proof(self, before: ReplayMetrics, after: ReplayMetrics) -> bool:
        """
        Strict Zero-Regression Guard:
        Deploy ONLY if sample size remains meaningful and profit, PF, or drawdown improves without regression.
        """
        if after.trades < max(2, int(before.trades * 0.40)):
            return False

        improved = (
            (after.net_profit_pct > before.net_profit_pct + 0.05)
            or (after.profit_factor > before.profit_factor + 0.05)
            or (after.max_drawdown_pct < before.max_drawdown_pct - 0.15)
        )
        no_regression = (
            after.net_profit_pct >= before.net_profit_pct - 0.05
            and after.max_drawdown_pct <= before.max_drawdown_pct + 0.30
        )
        return bool(improved and no_regression)

    def format_receipt_copy(
        self,
        spec: InstrumentSpec,
        style: str,
        leak: LeakType,
        deployed_profile: PairStyleProfile,
        before: ReplayMetrics,
        after: ReplayMetrics,
        rejected: bool = False,
    ) -> tuple[str, str, str, str]:
        asset_tr = ASSET_TR_MAP.get(spec.symbol, f"{spec.symbol}'de")
        style_tr = STYLE_TR_MAP.get(style.upper(), style)
        p_delta = round(after.net_profit_pct - before.net_profit_pct, 2)
        p_sign = "+" if p_delta >= 0 else ""

        if rejected:
            h_tr = f"{asset_tr} ({style_tr}) iyileştirme adayı reddedildi — Kâr artışı kanıtlanamadı."
            h_en = f"{spec.symbol} ({style}) candidate rejected — No verified profit/risk improvement."
            d_tr = f"Sıfır-Regresyon Kalkanı devreye girdi (Önce: {before.net_profit_pct:+.2f}%, Sonra: {after.net_profit_pct:+.2f}%). Mevcut v{deployed_profile.version} kuralları korundu."
            d_en = f"Zero-Regression Guard preserved v{deployed_profile.version} (Before: {before.net_profit_pct:+.2f}%, Candidate: {after.net_profit_pct:+.2f}%)."
            return h_tr, h_en, d_tr, d_en

        if leak == "STOP_HUNT_WICK":
            h_tr = f"{asset_tr} ({style_tr}) erken stop sorunu tespit edildi -> Stop likidite dışına alındı, kâr {p_sign}%{p_delta:.2f} arttı."
            h_en = f"{spec.symbol} ({style}) wick stop-outs fixed -> SL moved outside liquidity (x{deployed_profile.sl_atr_mult}), profit {p_sign}{p_delta:.2f}%."
            d_tr = f"Stop katsayısı x{deployed_profile.sl_atr_mult} olarak güncellendi; lot büyüklüğü otomatik küçültülerek işlem başı risk sabit tutuldu. PF {before.profit_factor:.2f} -> {after.profit_factor:.2f}."
            d_en = f"SL multiplier updated to x{deployed_profile.sl_atr_mult} with fixed risk sizing. PF {before.profit_factor:.2f} -> {after.profit_factor:.2f}."
        elif leak == "EARLY_EXIT_LEAK":
            h_tr = f"{asset_tr} ({style_tr}) güçlü trendde erken çıkış düzeltildi -> İz süren kâr al aktif edildi, net kâr {p_sign}%{p_delta:.2f} arttı."
            h_en = f"{spec.symbol} ({style}) early exit leak fixed -> ATR trailing & TP extension enabled, profit {p_sign}{p_delta:.2f}%."
            d_tr = f"ATR iz süren stop (x{deployed_profile.trailing_atr_mult}) ve TP uzatma (x{deployed_profile.tp_ext_mult}) açıldı. Net kâr: {before.net_profit_pct:+.2f}% -> {after.net_profit_pct:+.2f}%."
            d_en = f"Enabled ATR trailing stop (x{deployed_profile.trailing_atr_mult}) and TP extension (x{deployed_profile.tp_ext_mult}). Net: {before.net_profit_pct:+.2f}% -> {after.net_profit_pct:+.2f}%."
        elif leak == "TOXIC_SESSION_HOURS":
            hrs = ", ".join(f"{h:02d}:00" for h in deployed_profile.blacklisted_utc_hours[-3:])
            h_tr = f"{asset_tr} ({style_tr}) {hrs} UTC yatay saat kayıpları temizlendi -> Başarı oranı %{before.win_rate_pct:.0f}'ten %{after.win_rate_pct:.0f}'e çıktı."
            h_en = f"{spec.symbol} ({style}) choppy hours ({hrs} UTC) blacklisted -> Win rate {before.win_rate_pct:.0f}% -> {after.win_rate_pct:.0f}%."
            d_tr = f"Zarar üreten UTC saatleri kara listeye alındı. Maks. düşüş: %{before.max_drawdown_pct:.2f} -> %{after.max_drawdown_pct:.2f}, Net kâr {p_sign}%{p_delta:.2f}."
            d_en = f"Blacklisted low-expectancy UTC windows. Max DD: {before.max_drawdown_pct:.2f}% -> {after.max_drawdown_pct:.2f}%."
        elif leak == "FALSE_BREAKOUT_SPREAD":
            h_tr = f"{asset_tr} ({style_tr}) sahte kırılım kaybı engellendi -> Hacim/spread kapısı sıkılaştırıldı, PF {before.profit_factor:.2f} -> {after.profit_factor:.2f}."
            h_en = f"{spec.symbol} ({style}) false breakouts filtered -> Tightened volume ({deployed_profile.min_volume_ratio}x) & spread gates."
            d_tr = f"Min. hacim oranı {deployed_profile.min_volume_ratio}x ve spread çarpanı x{deployed_profile.max_spread_mult} yapıldı. Net kâr {p_sign}%{p_delta:.2f}."
            d_en = f"Volume threshold raised to {deployed_profile.min_volume_ratio}x and spread factor to x{deployed_profile.max_spread_mult}."
        else:
            h_tr = f"{asset_tr} ({style_tr}) haber şoku düzeltildi -> Haber kilidi {deployed_profile.news_blackout_min}dk, hızlı başabaş ({deployed_profile.breakeven_trigger_r}R) aktif."
            h_en = f"{spec.symbol} ({style}) news shock hardened -> {deployed_profile.news_blackout_min}m blackout & {deployed_profile.breakeven_trigger_r}R breakeven."
            d_tr = f"Yüksek volatilite/haber şoklarında kârı korumak için başabaş tetikleyicisi {deployed_profile.breakeven_trigger_r}R seviyesine çekildi. Düşüş: %{before.max_drawdown_pct:.2f} -> %{after.max_drawdown_pct:.2f}."
            d_en = f"Accelerated breakeven to {deployed_profile.breakeven_trigger_r}R and blackout to {deployed_profile.news_blackout_min}m."

        return h_tr, h_en, d_tr, d_en

    def audit_pair_style(
        self,
        spec: InstrumentSpec,
        style: str,
        profile: PairStyleProfile,
        df: pd.DataFrame,
        closed_live_trades: list[dict[str, Any]] | None = None,
        trigger: str = "AUTO_AUDIT",
    ) -> tuple[PairStyleProfile, VeteranSnapshot | None, VeteranCommandReceipt | None, ReplayMetrics]:
        """
        Audit one (symbol, style) slice against real OHLCV history, generate candidates,
        prove profit/risk improvement, and emit a verified Command Receipt + rollback snapshot.
        """
        before_metrics, telemetry = run_vectorized_replay(df, spec, profile, style)
        if before_metrics.trades < 3:
            return profile, None, None, before_metrics

        diagnoses = self.diagnose_leaks(spec, style, profile, telemetry, closed_live_trades)
        if not diagnoses:
            return profile, None, None, before_metrics

        best_candidate: tuple[
            LeakDiagnosis,
            PairStyleProfile,
            ReplayMetrics,
            float,
        ] | None = None
        fallback_attempt: tuple[LeakDiagnosis, PairStyleProfile, ReplayMetrics] | None = None

        for diag in diagnoses:
            cand_profile = profile.model_copy(
                update={
                    **diag.proposed_changes,
                    "version": profile.version + 1,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            after_metrics, _ = run_vectorized_replay(df, spec, cand_profile, style)
            fallback_attempt = fallback_attempt or (diag, cand_profile, after_metrics)
            if self.passes_profit_proof(before_metrics, after_metrics):
                edge_score = (
                    (after_metrics.net_profit_pct - before_metrics.net_profit_pct) * 2.0
                    + (after_metrics.profit_factor - before_metrics.profit_factor) * 1.5
                    + (before_metrics.max_drawdown_pct - after_metrics.max_drawdown_pct) * 1.2
                )
                if best_candidate is None or edge_score > best_candidate[3]:
                    best_candidate = (diag, cand_profile, after_metrics, edge_score)

        # Also test a merged top-2 multi-leak optimization candidate under Zero-Regression Guard
        if len(diagnoses) >= 2:
            merged_updates: dict[str, Any] = {}
            for d in diagnoses[:2]:
                merged_updates.update(d.proposed_changes)
            cand_merged = profile.model_copy(
                update={
                    **merged_updates,
                    "version": profile.version + 1,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            after_merged, _ = run_vectorized_replay(df, spec, cand_merged, style)
            if self.passes_profit_proof(before_metrics, after_merged):
                edge_score = (
                    (after_merged.net_profit_pct - before_metrics.net_profit_pct) * 2.0
                    + (after_merged.profit_factor - before_metrics.profit_factor) * 1.5
                    + (before_metrics.max_drawdown_pct - after_merged.max_drawdown_pct) * 1.2
                )
                if best_candidate is None or edge_score > best_candidate[3]:
                    best_candidate = (diagnoses[0], cand_merged, after_merged, edge_score)

        if best_candidate is not None:
            diag, deployed_profile, after_metrics, _ = best_candidate
            h_tr, h_en, d_tr, d_en = self.format_receipt_copy(
                spec, style, diag.leak_type, deployed_profile, before_metrics, after_metrics, rejected=False
            )
            snap_id = str(uuid.uuid4())
            diff = {
                k: {"from": getattr(profile, k), "to": getattr(deployed_profile, k)}
                for k in diag.proposed_changes
            }
            snapshot = VeteranSnapshot(
                id=snap_id,
                version=deployed_profile.version,
                symbol=spec.symbol,
                style=style,
                created_at=deployed_profile.updated_at,
                reason_tr=h_tr,
                prior_profile=profile,
                deployed_profile=deployed_profile,
                rolled_back=False,
            )
            receipt = VeteranCommandReceipt(
                id=str(uuid.uuid4()),
                snapshot_id=snap_id,
                version=deployed_profile.version,
                symbol=spec.symbol,
                display_name=spec.display_name,
                style=style,
                leak_type=diag.leak_type,
                status="DEPLOYED",
                headline_tr=h_tr,
                headline_en=h_en,
                detail_tr=d_tr,
                detail_en=d_en,
                before=before_metrics,
                after=after_metrics,
                profit_delta_pct=round(after_metrics.net_profit_pct - before_metrics.net_profit_pct, 2),
                win_rate_delta_pct=round(after_metrics.win_rate_pct - before_metrics.win_rate_pct, 1),
                pf_delta=round(after_metrics.profit_factor - before_metrics.profit_factor, 2),
                dd_delta_pct=round(after_metrics.max_drawdown_pct - before_metrics.max_drawdown_pct, 2),
                parameter_diff=diff,
                trigger=trigger,
                created_at=deployed_profile.updated_at,
            )
            return deployed_profile, snapshot, receipt, after_metrics

        # All candidates failed Zero-Regression Guard -> record transparent rejection once per trigger
        if trigger in ("MANUAL_AUDIT", "BLIND_3D_SCALP") and fallback_attempt is not None:
            diag, _, after_metrics = fallback_attempt
            h_tr, h_en, d_tr, d_en = self.format_receipt_copy(
                spec, style, diag.leak_type, profile, before_metrics, after_metrics, rejected=True
            )
            receipt = VeteranCommandReceipt(
                id=str(uuid.uuid4()),
                snapshot_id=None,
                version=profile.version,
                symbol=spec.symbol,
                display_name=spec.display_name,
                style=style,
                leak_type=diag.leak_type,
                status="REJECTED_NO_EDGE",
                headline_tr=h_tr,
                headline_en=h_en,
                detail_tr=d_tr,
                detail_en=d_en,
                before=before_metrics,
                after=after_metrics,
                profit_delta_pct=round(after_metrics.net_profit_pct - before_metrics.net_profit_pct, 2),
                win_rate_delta_pct=round(after_metrics.win_rate_pct - before_metrics.win_rate_pct, 1),
                pf_delta=round(after_metrics.profit_factor - before_metrics.profit_factor, 2),
                dd_delta_pct=round(after_metrics.max_drawdown_pct - before_metrics.max_drawdown_pct, 2),
                parameter_diff={},
                trigger=trigger,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            return profile, None, receipt, before_metrics

        return profile, None, None, before_metrics


veteran_auditor = MarketVeteranAuditor()
