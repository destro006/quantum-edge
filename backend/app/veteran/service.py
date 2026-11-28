"""VeteranMarketMaster service: persistence, portfolio audit, 3-day blind scalp replay & 1-click rollback."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import time
from typing import Any
import uuid

from dataclasses import asdict

from app.brain.cost_model import real_cost_model
from app.brain.worker_pool import quant_pool, worker_audit_pair_style, worker_run_vectorized_replay
from app.database import get_setting, ring_store, set_setting
from app.market.instruments import INSTRUMENTS, get_instrument
from app.veteran.models import (
    PairStyleProfile,
    ReplayMetrics,
    StyleType,
    VeteranCommandReceipt,
    VeteranSnapshot,
    VeteranStateResponse,
)

logger = logging.getLogger("quantum_edge.veteran")

VETERAN_SETTINGS_KEY = "veteran_state"
STYLE_TF_MAP: dict[str, str] = {
    "SCALP": "5m",
    "INTRADAY": "15m",
    "SWING": "4h",
}


class VeteranMasterService:
    def __init__(self) -> None:
        self.version: int = 1
        self.auto_audit_enabled: bool = True
        self.total_audits: int = 0
        self.total_deployed: int = 0
        self.total_rejected: int = 0
        self.total_rollbacks: int = 0
        self.last_audit_at: str | None = None
        self.profiles: dict[tuple[str, str], PairStyleProfile] = {}
        self.receipts: list[VeteranCommandReceipt] = []
        self.snapshots: list[VeteranSnapshot] = []
        self.last_blind_replay: dict[str, Any] | None = None

    def get_profile(self, symbol: str, style: str = "INTRADAY") -> PairStyleProfile:
        st: StyleType = style.upper() if style.upper() in ("SCALP", "INTRADAY", "SWING") else "INTRADAY"  # type: ignore[assignment]
        key = (symbol, st)
        if key not in self.profiles:
            self.profiles[key] = PairStyleProfile(symbol=symbol, style=st)
        return self.profiles[key]

    async def load(self) -> None:
        raw = await get_setting(VETERAN_SETTINGS_KEY)
        if not raw:
            return
        try:
            self.version = int(raw.get("version", 1))
            self.auto_audit_enabled = bool(raw.get("auto_audit_enabled", True))
            self.total_audits = int(raw.get("total_audits", 0))
            self.total_deployed = int(raw.get("total_deployed", 0))
            self.total_rejected = int(raw.get("total_rejected", 0))
            self.total_rollbacks = int(raw.get("total_rollbacks", 0))
            self.last_audit_at = raw.get("last_audit_at")
            cached_blind = raw.get("last_blind_replay")
            if (
                isinstance(cached_blind, dict)
                and cached_blind.get("engine_schema") == "v5_cost_veto15_safe5x"
                and float(cached_blind.get("avg_leverage", 0.0)) <= 5.0
            ):
                self.last_blind_replay = cached_blind
            else:
                self.last_blind_replay = None
            for p_raw in raw.get("profiles", []):
                p = PairStyleProfile.model_validate(p_raw)
                if p.version == 1 and abs(p.sl_atr_mult - 1.40) < 1e-6 and abs(p.tp_ext_mult - 1.30) < 1e-6:
                    p = PairStyleProfile(symbol=p.symbol, style=p.style)
                self.profiles[(p.symbol, p.style)] = p
            self.receipts = [VeteranCommandReceipt.model_validate(r) for r in raw.get("receipts", [])][:80]
            self.snapshots = [VeteranSnapshot.model_validate(s) for s in raw.get("snapshots", [])][:60]
        except Exception:
            logger.exception("Failed to load veteran state; starting with baseline v1 profiles")

    async def save(self) -> None:
        payload = {
            "version": self.version,
            "auto_audit_enabled": self.auto_audit_enabled,
            "total_audits": self.total_audits,
            "total_deployed": self.total_deployed,
            "total_rejected": self.total_rejected,
            "total_rollbacks": self.total_rollbacks,
            "last_audit_at": self.last_audit_at,
            "last_blind_replay": self.last_blind_replay,
            "profiles": [p.model_dump() for p in self.profiles.values()],
            "receipts": [r.model_dump() for r in self.receipts[:80]],
            "snapshots": [s.model_dump() for s in self.snapshots[:60]],
        }
        await set_setting(VETERAN_SETTINGS_KEY, payload)

    def build_state(self) -> VeteranStateResponse:
        deployed = [r for r in self.receipts if r.status == "DEPLOYED"]
        cum_profit = round(sum(r.profit_delta_pct for r in deployed), 2)
        avg_wr = round(sum(r.win_rate_delta_pct for r in deployed) / len(deployed), 1) if deployed else 0.0
        # Return all modified profiles first, then baseline active profiles sorted cleanly
        ordered_profiles = sorted(
            self.profiles.values(),
            key=lambda p: (p.version > 1, p.symbol, p.style),
            reverse=True,
        )
        return VeteranStateResponse(
            version=self.version,
            auto_audit_enabled=self.auto_audit_enabled,
            total_audits=self.total_audits,
            total_deployed=self.total_deployed,
            total_rejected=self.total_rejected,
            total_rollbacks=self.total_rollbacks,
            cumulative_profit_lift_pct=cum_profit,
            avg_win_rate_lift_pct=avg_wr,
            last_audit_at=self.last_audit_at,
            latest_receipt=self.receipts[0] if self.receipts else None,
            receipts=self.receipts[:50],
            snapshots=self.snapshots[:40],
            profiles=ordered_profiles,
            last_blind_replay=self.last_blind_replay,
        )

    def _collect_closed_trades(self) -> list[dict[str, Any]]:
        try:
            from app.simulation.service import sim_service

            out = []
            for book in sim_service.sim.books.values():
                for p in book.closed:
                    out.append(
                        {
                            "symbol": p.symbol,
                            "pnl": p.realized_pnl,
                            "exit_reason": p.exit_reason,
                        }
                    )
            return out
        except Exception:
            return []

    async def _broadcast_update(self) -> None:
        try:
            from app.services.engine_loop import ws_hub

            await ws_hub.broadcast("veteran_update", self.build_state().model_dump())
        except Exception:
            pass

    async def run_portfolio_audit(
        self,
        symbols: list[str] | None = None,
        styles: tuple[str, ...] = ("SCALP", "INTRADAY", "SWING"),
        trigger: str = "AUTO_AUDIT",
        max_new_fixes: int = 8,
    ) -> VeteranStateResponse:
        target_symbols = symbols or list(INSTRUMENTS.keys())
        closed_live = self._collect_closed_trades()
        deployed_this_run = 0
        self.total_audits += 1
        self.last_audit_at = datetime.now(timezone.utc).isoformat()

        cost_cfg = asdict(real_cost_model.settings)
        for sym in target_symbols:
            spec = get_instrument(sym)
            for st in styles:
                if deployed_this_run >= max_new_fixes:
                    break
                tf = STYLE_TF_MAP.get(st.upper(), "15m")
                bars = ring_store.get_candles(spec.symbol, tf)
                if len(bars) < 60:
                    continue
                current = self.get_profile(spec.symbol, st)
                out = await quant_pool.run_cpu(
                    worker_audit_pair_style,
                    bars,
                    spec.model_dump(),
                    st.upper(),
                    current.model_dump(),
                    closed_live,
                    trigger,
                    cost_cfg,
                )
                next_profile = PairStyleProfile.model_validate(out["next_profile"])
                snap = VeteranSnapshot.model_validate(out["snapshot"]) if out.get("snapshot") else None
                receipt = VeteranCommandReceipt.model_validate(out["receipt"]) if out.get("receipt") else None
                if receipt is not None:
                    self.receipts.insert(0, receipt)
                    self.receipts = self.receipts[:80]
                    if receipt.status == "DEPLOYED" and snap is not None:
                        self.profiles[(spec.symbol, next_profile.style)] = next_profile
                        self.snapshots.insert(0, snap)
                        self.snapshots = self.snapshots[:60]
                        self.version += 1
                        self.total_deployed += 1
                        deployed_this_run += 1
                    elif receipt.status == "REJECTED_NO_EDGE":
                        self.total_rejected += 1

        await self.save()
        try:
            from app.services.audit_report import write_all_reports

            await asyncio.to_thread(write_all_reports)
        except Exception:
            pass
        await self._broadcast_update()
        return self.build_state()

    async def run_blind_3day_scalp_replay(self) -> dict[str, Any]:
        """
        Execute a fast blind 3-day (5m) scalp replay across every pair with real 5m history,
        audit every leak, auto-deploy proven fixes, and measure portfolio before/after uplift.
        """
        closed_live = self._collect_closed_trades()
        self.total_audits += 1
        self.last_audit_at = datetime.now(timezone.utc).isoformat()
        cost_cfg = asdict(real_cost_model.settings)

        replayed_pairs: list[dict[str, Any]] = []
        new_receipts: list[VeteranCommandReceipt] = []
        before_wr_sum = 0.0
        after_wr_sum = 0.0
        before_profit_sum = 0.0
        after_profit_sum = 0.0
        before_roe_sum = 0.0
        after_roe_sum = 0.0
        lev_sum = 0.0
        fixes_deployed = 0

        for sym, spec in INSTRUMENTS.items():
            bars_5m = ring_store.get_candles(sym, "5m")
            if len(bars_5m) < 60:
                continue
            base_prof = self.get_profile(sym, "SCALP")
            before_raw, _ = await quant_pool.run_cpu(
                worker_run_vectorized_replay,
                bars_5m,
                spec.model_dump(),
                base_prof.model_dump(),
                "SCALP",
                cost_cfg,
            )
            before_m = ReplayMetrics.model_validate(before_raw)

            out = await quant_pool.run_cpu(
                worker_audit_pair_style,
                bars_5m,
                spec.model_dump(),
                "SCALP",
                base_prof.model_dump(),
                closed_live,
                "BLIND_3D_SCALP",
                cost_cfg,
            )
            next_prof = PairStyleProfile.model_validate(out["next_profile"])
            snap = VeteranSnapshot.model_validate(out["snapshot"]) if out.get("snapshot") else None
            receipt = VeteranCommandReceipt.model_validate(out["receipt"]) if out.get("receipt") else None
            after_m = ReplayMetrics.model_validate(out["after_metrics"])
            if receipt is not None:
                self.receipts.insert(0, receipt)
                self.receipts = self.receipts[:80]
                new_receipts.append(receipt)
                if receipt.status == "DEPLOYED" and snap is not None:
                    self.profiles[(sym, "SCALP")] = next_prof
                    self.snapshots.insert(0, snap)
                    self.snapshots = self.snapshots[:60]
                    self.version += 1
                    self.total_deployed += 1
                    fixes_deployed += 1
                elif receipt.status == "REJECTED_NO_EDGE":
                    self.total_rejected += 1

            before_wr_sum += before_m.win_rate_pct
            after_wr_sum += after_m.win_rate_pct
            before_profit_sum += before_m.net_profit_pct
            after_profit_sum += after_m.net_profit_pct
            before_roe_sum += before_m.net_roe_pct
            after_roe_sum += after_m.net_roe_pct
            lev_sum += after_m.avg_leverage
            replayed_pairs.append(
                {
                    "symbol": sym,
                    "bars": len(bars_5m),
                    "before": before_m.model_dump(),
                    "after": after_m.model_dump(),
                    "fixed": bool(snap is not None),
                }
            )

        count = max(len(replayed_pairs), 1)
        summary = {
            "engine_schema": "v5_cost_veto15_safe5x",
            "run_at": datetime.now(timezone.utc).isoformat(),
            "pairs_replayed": len(replayed_pairs),
            "fixes_deployed": fixes_deployed,
            "before_avg_win_rate_pct": round(before_wr_sum / count, 1) if replayed_pairs else 0.0,
            "after_avg_win_rate_pct": round(after_wr_sum / count, 1) if replayed_pairs else 0.0,
            "before_net_profit_pct": round(before_profit_sum, 2),
            "after_net_profit_pct": round(after_profit_sum, 2),
            "profit_uplift_pct": round(after_profit_sum - before_profit_sum, 2),
            "avg_leverage": round(lev_sum / count, 1) if replayed_pairs else 1.0,
            "before_net_roe_pct": round(before_roe_sum, 1),
            "after_net_roe_pct": round(after_roe_sum, 1),
            "roe_uplift_pct": round(after_roe_sum - before_roe_sum, 1),
            "pairs": replayed_pairs,
            "receipts": [r.model_dump() for r in new_receipts],
        }
        self.last_blind_replay = summary
        await self.save()
        try:
            from app.services.audit_report import write_all_reports

            await asyncio.to_thread(write_all_reports)
        except Exception:
            pass
        await self._broadcast_update()
        return {"replay": summary, "state": self.build_state().model_dump()}

    async def rollback_snapshot(self, snapshot_id: str) -> VeteranStateResponse:
        snap = next((s for s in self.snapshots if s.id == snapshot_id), None)
        if not snap:
            raise KeyError("Snapshot not found")
        if snap.rolled_back:
            raise ValueError("Bu anlık görüntü zaten geri alındı.")

        restored = snap.prior_profile.model_copy(
            update={"updated_at": datetime.now(timezone.utc).isoformat()}
        )
        self.profiles[(snap.symbol, restored.style)] = restored
        snap.rolled_back = True
        self.version += 1
        self.total_rollbacks += 1

        spec = get_instrument(snap.symbol)
        zero = VeteranCommandReceipt(
            id=str(uuid.uuid4()),
            snapshot_id=None,
            version=self.version,
            symbol=snap.symbol,
            display_name=spec.display_name,
            style=snap.style,
            leak_type="STOP_HUNT_WICK",
            status="ROLLED_BACK",
            headline_tr=f"{snap.symbol} ({snap.style}) v{snap.version} ayarı geri alındı -> v{restored.version} sürümüne dönüldü.",
            headline_en=f"{snap.symbol} ({snap.style}) v{snap.version} rolled back to v{restored.version}.",
            detail_tr=f"Kullanıcı komutuyla anlık geri alma çalıştırıldı: '{snap.reason_tr}' iptal edildi.",
            detail_en=f"Manual 1-click rollback restored prior profile for {snap.symbol}.",
            before=next((r.after for r in self.receipts if r.snapshot_id == snapshot_id), self._empty_metrics()),
            after=next((r.before for r in self.receipts if r.snapshot_id == snapshot_id), self._empty_metrics()),
            profit_delta_pct=0.0,
            win_rate_delta_pct=0.0,
            pf_delta=0.0,
            dd_delta_pct=0.0,
            parameter_diff={},
            trigger="ROLLBACK",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.receipts.insert(0, zero)
        self.receipts = self.receipts[:80]
        await self.save()
        try:
            from app.services.audit_report import write_all_reports

            await asyncio.to_thread(write_all_reports)
        except Exception:
            pass
        await self._broadcast_update()
        return self.build_state()

    @staticmethod
    def _empty_metrics():
        from app.veteran.models import ReplayMetrics

        return ReplayMetrics()

    async def reset_all(self) -> VeteranStateResponse:
        self.version = 1
        self.total_deployed = 0
        self.total_rejected = 0
        self.total_rollbacks = 0
        self.profiles = {}
        self.receipts = []
        self.snapshots = []
        self.last_blind_replay = None
        await self.save()
        try:
            from app.services.audit_report import write_all_reports

            await asyncio.to_thread(write_all_reports)
        except Exception:
            pass
        await self._broadcast_update()
        return self.build_state()


veteran_service = VeteranMasterService()


async def background_veteran_loop() -> None:
    """Event-driven + rolling Veteran loop: triggers immediately on closed trades and every 90s."""
    await asyncio.sleep(10.0)
    last_closed_count = 0
    last_rolling_audit = time.time()
    while True:
        try:
            if veteran_service.auto_audit_enabled:
                from app.simulation.service import sim_service

                now = time.time()
                closed_cnt = sum(len(b.closed) for b in sim_service.sim.books.values())
                if closed_cnt > last_closed_count:
                    last_closed_count = closed_cnt
                    last_rolling_audit = now
                    await veteran_service.run_portfolio_audit(
                        styles=("SCALP", "INTRADAY", "SWING"),
                        trigger="CLOSED_TRADE_AUDIT",
                        max_new_fixes=3,
                    )
                elif (now - last_rolling_audit) >= 90.0:
                    last_rolling_audit = now
                    await veteran_service.run_portfolio_audit(
                        styles=("SCALP", "INTRADAY", "SWING"),
                        trigger="AUTO_AUDIT",
                        max_new_fixes=2,
                    )
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Veteran background audit loop failed")
        await asyncio.sleep(15.0)
