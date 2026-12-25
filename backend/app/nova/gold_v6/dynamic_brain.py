# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6) for the XAUUSD fallback engine; only import paths
# were rewritten to this package. DO NOT EDIT: the V12 Gold tournament proves this code reproduces V6.
"""
Self-Learning Online Contextual Bandit & `MAE_R / MFE_R` Dynamic Brain (`backend/app/nova/dynamic_brain.py`).

Strictly causal (`0..i` closed real candles `synthetic: false`, `lookahead = 0`) online AI learning core:
  1. Positive `mae_r` (`>= 0.0` adverse R magnitude) & `mfe_r` (`>= 0.0` favorable R magnitude) Feedback Loop:
     - Updates strictly at `exit_bar_idx <= i` (or `paper_outcome.closed_ts <= bar_close_ts`) — zero peek into open trades.
     - Adapts SL wick cushion (`sl_mult`) and runner extension (`runner_boost`) from realized `mae_r` & `mfe_r`.
  2. Excursion-Aware Contextual Bandit + Underused Specialist Recovery + Uncertainty Quantification:
     - Evaluates every specialist across 3 microstructure contexts (`WAVE_TREND`, `VOL_SWEEP`, `COIL_PULLBACK`).
     - Replaces blind `2-loss` pruning with excursion-aware eligibility (`mfe_r >= 0.52R` retention) AND
       **time-decay cooling recovery** (`maybe_recover_cooled_arms`), allowing underused/cooled specialists to recover
       and be re-evaluated when a chop episode passes or a paper trade wins.
     - Computes posterior Beta uncertainty (`specialist_uncertainty`) and logistic sample uncertainty
       (`predict_edge_with_uncertainty`) so low-sample arms never dominate with unwarranted confidence.
  3. Idempotent Realized Paper-Trade Ingestion (`ingest_verified_paper_outcome`):
     - Consumes durable `nova_paper_trade_outcomes` rows by stable `trade_id` (deduplicated via `ingested_paper_ids`)
       to update both specialist bandit posteriors and the 7-feature L2-regularized SGD logistic scorer.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def _sigmoid(z: float) -> float:
    z_c = max(-18.0, min(18.0, z))
    return 1.0 / (1.0 + math.exp(-z_c))


class CausalDynamicBrain:
    """
    Per-series online self-learning contextual bandit + `mae_r`/`mfe_r` excursion optimizer + SGD probability scorer.
    100% deterministic, idempotent per `trade_id`, and strictly causal (`lookahead = 0`).
    """

    def __init__(self, num_specialists: int, prior_wrs: np.ndarray | None = None) -> None:
        self.m = max(1, int(num_specialists))
        # 3 contexts: 0 = WAVE_TREND, 1 = VOL_SWEEP, 2 = COIL_PULLBACK
        self.alpha = np.full((self.m, 3), 3.4, dtype=np.float64)
        self.beta = np.full((self.m, 3), 1.6, dtype=np.float64)
        if prior_wrs is not None and len(prior_wrs) == self.m:
            for s_idx in range(self.m):
                p = max(0.50, min(0.82, float(prior_wrs[s_idx])))
                self.alpha[s_idx, :] = 5.0 * p
                self.beta[s_idx, :] = 5.0 * (1.0 - p)

        self.arm_mfe = np.full(self.m, 1.18, dtype=np.float64)
        self.arm_mae = np.full(self.m, 0.54, dtype=np.float64)  # Strictly positive R magnitude!
        self.last_loss_mfe = np.zeros(self.m, dtype=np.float64)
        self.arm_counts = np.zeros(self.m, dtype=np.int32)
        self.streak_losses = np.zeros(self.m, dtype=np.int32)
        self.last_loss_bar_idx = np.full(self.m, -9999, dtype=np.int32)

        # Portfolio-level rolling excursion & edge trackers (`mae_r` ALWAYS positive magnitude >= 0.0)
        self.ewma_win_mae_r: float = 0.40
        self.ewma_loss_mae_r: float = 1.05
        self.ewma_mfe_r: float = 1.20
        self.ewma_net_r: float = 0.18
        self.closed_trades: int = 0
        self.paper_trades_ingested: int = 0
        self.ingested_paper_ids: set[str] = set()
        self.wick_hunt_heat: float = 0.0
        self.giveback_heat: float = 0.0

        # Online SGD 7-feature logistic meta-model
        # Features: [bias=1.0, wave_aligned, clv_signed, pullback_quality, flow_aligned, macro_aligned, adx_norm]
        self.weights = np.array([0.08, 0.50, 0.44, 0.34, 0.32, 0.34, 0.18], dtype=np.float64)
        self.lr = 0.080
        self.l2 = 0.005

    @staticmethod
    def context_id(adx_val: float, atr_exp: float, is_sweep_regime: bool) -> int:
        if is_sweep_regime:
            return 1
        if adx_val >= 21.0 and atr_exp >= 0.95:
            return 0
        return 2

    def build_feature_vector(
        self,
        *,
        wave_aligned: bool,
        clv_signed: float,
        pullback_quality: float,
        flow_aligned: bool,
        macro_aligned: bool,
        adx_val: float,
    ) -> np.ndarray:
        return np.array(
            [
                1.0,
                1.0 if wave_aligned else -0.65,
                max(-1.0, min(1.0, float(clv_signed))),
                max(-1.0, min(1.2, float(pullback_quality))),
                0.85 if flow_aligned else 0.0,
                0.85 if macro_aligned else -0.25,
                max(-0.5, min(1.2, (float(adx_val) - 18.0) / 22.0)),
            ],
            dtype=np.float64,
        )

    def predict_edge_prob(self, feat: np.ndarray) -> float:
        return _sigmoid(float(np.dot(self.weights, feat)))

    def predict_edge_with_uncertainty(self, feat: np.ndarray) -> tuple[float, float]:
        """
        Returns `(p_edge, uncertainty_std)` where uncertainty reflects effective sample count (`prior=8` + observed).
        """
        p = self.predict_edge_prob(feat)
        eff_n = 8.0 + float(self.closed_trades) + 1.5 * float(self.paper_trades_ingested)
        unc = math.sqrt(max(1e-6, p * (1.0 - p)) / eff_n)
        return p, round(unc, 4)

    def specialist_uncertainty(self, spec_idx: int, ctx: int) -> float:
        """Posterior Beta standard deviation in `[0.0, 0.25]` for `(spec_idx, ctx)`."""
        a = max(0.5, float(self.alpha[spec_idx, ctx]))
        b = max(0.5, float(self.beta[spec_idx, ctx]))
        s = a + b
        var = (a * b) / (s * s * (s + 1.0))
        return round(math.sqrt(max(0.0, var)), 4)

    def maybe_recover_cooled_arms(self, current_bar_idx: int, recovery_bars: int = 36) -> None:
        """
        Allows underused / cooled specialists (`streak_losses >= 2`) to gradually recover after `recovery_bars`
        without a fresh loss so no specialist is permanently locked out after a transient regime shock.
        """
        rec = max(12, int(recovery_bars))
        for s_idx in range(self.m):
            sl = int(self.streak_losses[s_idx])
            if sl >= 2 and int(self.last_loss_bar_idx[s_idx]) >= 0:
                if (current_bar_idx - int(self.last_loss_bar_idx[s_idx])) >= rec:
                    self.streak_losses[s_idx] = sl - 1
                    self.last_loss_bar_idx[s_idx] = int(current_bar_idx)

    def is_specialist_eligible(
        self,
        spec_idx: int,
        *,
        wave_aligned: bool,
        has_confluence: bool,
    ) -> bool:
        """
        Excursion-aware eligibility replacing blind `streak_l >= 2` hard pruning:
          - `0` or `1` consecutive loss: always active.
          - `2` consecutive losses: stays active if realized `arm_mfe >= 0.60` / `last_loss_mfe >= 0.52`
            OR `(wave_aligned and has_confluence)`.
          - `>= 3` consecutive losses: cooled until either a paper-trade win resets `streak_losses = 0`
            or `maybe_recover_cooled_arms` decays the cooldown for re-evaluation.
        """
        sl = int(self.streak_losses[spec_idx])
        if sl <= 1:
            return True
        if sl == 2:
            exc_ratio = float(self.arm_mfe[spec_idx]) / max(float(self.arm_mae[spec_idx]), 0.35)
            return bool(
                ((self.last_loss_mfe[spec_idx] >= 0.52 or exc_ratio >= 1.55) and (wave_aligned or has_confluence))
                or (wave_aligned and has_confluence)
            )
        return False

    def specialist_bandit_multiplier(self, spec_idx: int, ctx: int) -> float:
        """
        Smooth contextual Thompson/UCB bandit weight in `[0.62, 1.42]`, rewarding high `mfe_r / mae_r` efficiency
        while accounting for posterior uncertainty.
        """
        a = float(self.alpha[spec_idx, ctx])
        b = float(self.beta[spec_idx, ctx])
        post_wr = a / max(a + b, 1e-6)
        ucb = 0.040 / math.sqrt(max(1.0, a + b - 3.5))
        exc_ratio = float(self.arm_mfe[spec_idx]) / max(float(self.arm_mae[spec_idx]), 0.32)
        exc_bonus = max(-0.14, min(0.20, (exc_ratio - 1.65) * 0.12))
        sl = int(self.streak_losses[spec_idx])
        streak_damp = 0.78 if sl >= 3 else (0.88 if sl == 2 else 1.0)
        raw = (0.58 + 0.88 * post_wr + ucb + exc_bonus) * streak_damp
        return max(0.62, min(1.42, raw))

    def update_specialist_paper_close(
        self,
        spec_idx: int,
        ctx: int,
        net_r: float,
        mae_r: float,
        mfe_r: float,
        *,
        bar_idx: int = -1,
        obs_weight: float = 1.0,
    ) -> None:
        """Updates specialist arm statistics causally when a specialist paper trade resolves at `exit_bar_idx == i`."""
        pos_mae = abs(float(mae_r))  # Strictly positive R magnitude
        pos_mfe = max(0.0, float(mfe_r))
        w = max(0.25, min(2.0, float(obs_weight)))
        decay = 1.0 - 0.11 * min(1.25, w)
        self.alpha[spec_idx, ctx] *= decay
        self.beta[spec_idx, ctx] *= decay
        if net_r > 0.0:
            clean_bonus = 0.22 if pos_mae <= 0.42 else 0.0
            self.alpha[spec_idx, ctx] += w * (1.0 + clean_bonus)
            self.streak_losses[spec_idx] = 0
            self.last_loss_mfe[spec_idx] = 0.0
        else:
            pen = 0.62 if pos_mfe >= 0.58 else 1.0
            self.beta[spec_idx, ctx] += w * pen
            self.streak_losses[spec_idx] += 1
            self.last_loss_mfe[spec_idx] = pos_mfe
            if bar_idx >= 0:
                self.last_loss_bar_idx[spec_idx] = int(bar_idx)

        blend = min(0.28, 0.14 * w)
        self.arm_mae[spec_idx] = (1.0 - blend) * self.arm_mae[spec_idx] + blend * pos_mae
        self.arm_mfe[spec_idx] = (1.0 - blend) * self.arm_mfe[spec_idx] + blend * pos_mfe
        self.arm_counts[spec_idx] += 1

    def update_council_trade_close(
        self,
        *,
        net_r: float,
        mae_r: float,
        mfe_r: float,
        mfe_before_sl_r: float,
        feat_at_entry: np.ndarray,
        obs_weight: float = 1.0,
    ) -> None:
        """
        Updates portfolio excursion geometry & online SGD logistic scorer strictly at trade resolution.
        Enforces `mae_r >= 0.0` as positive adverse excursion magnitude.
        """
        pos_mae = abs(float(mae_r))
        pos_mfe = max(0.0, float(mfe_r))
        w = max(0.4, min(1.8, float(obs_weight)))
        self.closed_trades += 1

        blend = min(0.24, 0.12 * w)
        self.ewma_mfe_r = (1.0 - blend) * self.ewma_mfe_r + blend * pos_mfe
        self.ewma_net_r = (1.0 - blend) * self.ewma_net_r + blend * float(net_r)
        self.wick_hunt_heat *= 0.86
        self.giveback_heat *= 0.86

        if net_r > 0.0:
            self.ewma_win_mae_r = (1.0 - blend) * self.ewma_win_mae_r + blend * pos_mae
        else:
            self.ewma_loss_mae_r = (1.0 - blend) * self.ewma_loss_mae_r + blend * pos_mae
            if mfe_before_sl_r >= 0.55:
                self.giveback_heat = min(2.5, self.giveback_heat + 1.05 * w)
            elif 0.95 <= pos_mae <= 1.30 and pos_mfe >= 0.35:
                self.wick_hunt_heat = min(2.5, self.wick_hunt_heat + 0.95 * w)

        if len(feat_at_entry) == len(self.weights):
            y = 1.0 if net_r > 0.0 else 0.0
            p = self.predict_edge_prob(feat_at_entry)
            err = y - p
            sample_w = min(1.85, (0.75 + 0.25 * abs(float(net_r)) + 0.12 * max(0.0, pos_mfe - pos_mae)) * w)
            grad = sample_w * err * feat_at_entry - self.l2 * self.weights
            self.weights += self.lr * grad
            self.weights = np.clip(self.weights, -2.5, 2.5)

    def ingest_verified_paper_outcome(
        self,
        outcome: Mapping[str, Any],
        *,
        spec_indices_by_family_side: Mapping[tuple[str, int], Sequence[int]],
        bar_idx: int = -1,
    ) -> bool:
        """
        Causally ingests one durable `/test` closed NOVA paper trade (`nova_paper_trade_outcomes`).
        Idempotent by `trade_id`: returns `False` if already applied in this brain instance.
        """
        tid = str(outcome.get("trade_id") or "").strip()
        if not tid or tid in self.ingested_paper_ids:
            return False
        self.ingested_paper_ids.add(tid)
        self.paper_trades_ingested += 1

        side = 1 if str(outcome.get("direction") or "BUY").upper() == "BUY" else -1
        net_r = float(outcome.get("realized_r") or 0.0)
        mae_r = abs(float(outcome.get("mae_r") or 0.0))
        mfe_r = max(0.0, float(outcome.get("mfe_r") or 0.0))
        ctx = int(outcome.get("context_id") or 0)
        if ctx not in (0, 1, 2):
            ctx = 0

        lead_fam = str(outcome.get("specialist") or "").strip().upper()
        conf_list = [str(x).strip().upper() for x in (outcome.get("confirmed_specialists") or []) if str(x).strip()]
        if lead_fam and lead_fam not in conf_list:
            conf_list.insert(0, lead_fam)

        for rank, fam in enumerate(conf_list):
            obs_w = 1.35 if rank == 0 else 0.85
            for s_idx in spec_indices_by_family_side.get((fam, side), ()):
                self.update_specialist_paper_close(
                    s_idx,
                    ctx,
                    net_r=net_r,
                    mae_r=mae_r,
                    mfe_r=mfe_r,
                    bar_idx=bar_idx,
                    obs_weight=obs_w,
                )

        raw_feats = outcome.get("decision_features")
        if isinstance(raw_feats, (list, tuple)) and len(raw_feats) == 7:
            feat_vec = np.array([float(v) for v in raw_feats], dtype=np.float64)
        else:
            feat_vec = np.array([1.0, 1.0, 0.25, 0.5, 0.85, 0.85, 0.2], dtype=np.float64)

        mfe_bsl = mfe_r if net_r <= 0.0 else 0.0
        self.update_council_trade_close(
            net_r=net_r,
            mae_r=mae_r,
            mfe_r=mfe_r,
            mfe_before_sl_r=mfe_bsl,
            feat_at_entry=feat_vec,
            obs_weight=1.35,
        )
        return True

    def dynamic_geometry_and_discovery_state(self) -> dict[str, Any]:
        """Returns current strictly causal SL buffer, runner extension, and reserve-promotion threshold."""
        if self.wick_hunt_heat >= 0.85:
            sl_mult = 1.14
        elif self.closed_trades >= 8 and self.ewma_win_mae_r <= 0.34 and self.wick_hunt_heat < 0.30:
            sl_mult = 0.96
        else:
            sl_mult = 1.00

        fast_harvest = self.giveback_heat >= 1.10
        runner_boost = 0.22 if (self.ewma_mfe_r >= 1.48 and self.ewma_win_mae_r <= 0.44 and not fast_harvest) else 0.0

        excursion_edge = self.ewma_mfe_r / max(self.ewma_win_mae_r + 0.25, 0.45)
        if self.ewma_net_r >= 0.16 and excursion_edge >= 1.60:
            reserve_promo_prob = 0.62
            expand_frequency = True
        elif self.ewma_net_r >= 0.04:
            reserve_promo_prob = 0.66
            expand_frequency = True
        else:
            reserve_promo_prob = 0.72
            expand_frequency = False

        return {
            "sl_mult": sl_mult,
            "fast_harvest": fast_harvest,
            "runner_boost": runner_boost,
            "reserve_promo_prob": reserve_promo_prob,
            "expand_frequency": expand_frequency,
            "ewma_win_mae_r": round(self.ewma_win_mae_r, 3),
            "ewma_mfe_r": round(self.ewma_mfe_r, 3),
            "ewma_net_r": round(self.ewma_net_r, 3),
            "closed_trades": self.closed_trades,
            "paper_trades_ingested": self.paper_trades_ingested,
        }
