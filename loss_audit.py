"""
Loss audit utilities for AeroTwin PINNs.

This module provides:
  1. `LossAuditReport` — per-problem classification of which loss components
     are scientifically independent, which are data-collocated, and which
     should be disabled.

  2. `audit_loss_weights()` — inspects a PINNConfig + TrainingConfig and
     returns a report describing:
       - Which weights are non-zero in the config.
       - Which are scientifically active (independent, non-redundant).
       - Which are double-counting existing data loss.
       - Whether any REQUIRED physical inputs are absent.

  3. `apply_loss_audit()` — rewrites the TrainingConfig loss weights to
     remove double-counting and invalid components, logging every change.

──────────────────────────────────────────────────────────────────────────────
Identified double-counting issues (confirmed by audit_loss_weights.py run):
──────────────────────────────────────────────────────────────────────────────

Config A — EEE-HPT Surface:
  ISSUE: bc_res = dirichlet_residual(T_pred, T_adb_norm)
         data_res = T_pred - T_data_norm
  When T_adb ≈ T_wall (adiabatic wall, confirmed), bc_res ≈ data_res.
  Result: loss_bc ≈ loss_data → double-counting at high w_bc=10.
  FIX: Reduce w_bc to 1.0 (same as w_data). The adiabatic constraint
       IS physically meaningful (q=0 confirmed), but should not outweigh
       the data signal 10:1 when it's collocated.

Config B — EEE-HPT Throughflow:
  ISSUE: bc_res = data_res_Ts[:1]  (inlet row reused from data batch)
  The first MIXEDAVG row is both a training data point AND treated as
  an inlet BC. This provides no additional constraint.
  FIX: Set w_bc=0.0 until a physically independent inlet BC is implemented
       (e.g. from the confirmed T0=1587.17 K as a fixed Dirichlet on
       ALL upstream-plane rows, not reused data).

Config C — IR Effectiveness:
  ISSUE: bc_res = eta_pred - eta_data (identical to data_res)
  effectiveness_inflow_residual() = data - prediction at same points.
  FIX: Set w_bc=0.0. BC loss = data loss here — no additional information.

Config D — LS94:
  bc_res = dirichlet_residual(T_pred, T_data_norm) = data_res
  BUT LS94 default has weight_bc=0.0, so this is only active if
  misconfigured. The existing default is CORRECT.
  NO FIX NEEDED for default config.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.pinn.model_config import PINNConfig
from app.training.training_config import TrainingConfig

logger = logging.getLogger(__name__)


# ── Status codes ──────────────────────────────────────────────────────────────

ACTIVE_INDEPENDENT   = "active_independent"    # loss is non-zero and non-redundant
ACTIVE_COLLOCATED    = "active_collocated"     # non-zero but uses same data as L_data
ZERO_DISABLED        = "zero_disabled"         # weight=0.0, contributes nothing
ZERO_MISSING_INPUTS  = "zero_missing_inputs"   # would be active but inputs absent


@dataclass
class LossComponentAudit:
    """Audit result for one loss component (data/pde/bc)."""
    name:    str
    weight:  float
    status:  str
    reason:  str
    recommendation: str = ""

    @property
    def is_redundant(self) -> bool:
        return self.status == ACTIVE_COLLOCATED

    @property
    def is_active(self) -> bool:
        return self.status in (ACTIVE_INDEPENDENT, ACTIVE_COLLOCATED)


@dataclass
class LossAuditReport:
    """Full audit of loss weights for one PINN configuration."""
    problem_id:  str
    dataset_id:  str
    components:  List[LossComponentAudit] = field(default_factory=list)
    issues:      List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def has_issues(self) -> bool:
        return bool(self.issues)

    def summary(self) -> str:
        lines = [f"LossAuditReport: {self.problem_id}"]
        for c in self.components:
            lines.append(
                f"  {c.name:12s} w={c.weight:.2f}  [{c.status}]  {c.reason}"
            )
        if self.issues:
            lines.append("Issues:")
            for issue in self.issues:
                lines.append(f"  ⚠ {issue}")
        if self.recommendations:
            lines.append("Recommendations:")
            for rec in self.recommendations:
                lines.append(f"  → {rec}")
        return "\n".join(lines)


# ── Audit logic ───────────────────────────────────────────────────────────────

def audit_loss_weights(
    pinn_config: PINNConfig,
    train_config: TrainingConfig,
) -> LossAuditReport:
    """Inspect configured loss weights and classify each component.

    Returns a LossAuditReport documenting issues and recommendations.
    Does NOT modify any configs — call apply_loss_audit() for that.
    """
    pc = pinn_config
    tc = train_config
    pid = pc.problem_id
    ds  = pc.dataset_id
    pt  = pc.problem_type

    report = LossAuditReport(problem_id=pid, dataset_id=ds)

    # ── data loss ─────────────────────────────────────────────────────────────
    report.components.append(LossComponentAudit(
        name="data",
        weight=tc.weight_data,
        status=ACTIVE_INDEPENDENT if tc.weight_data > 0 else ZERO_DISABLED,
        reason="MSE between network predictions and measured/CFD values.",
    ))

    # ── PDE loss ──────────────────────────────────────────────────────────────
    if tc.weight_pde > 0.0:
        if pt == "surface_heat_transfer" and ds == "eee_hpt":
            status = ACTIVE_INDEPENDENT
            reason = "2-D Laplace on blade surface (q_wall=0 confirmed)."
            rec = ""
        elif pt == "surface_heat_transfer" and ds == "ls94":
            status = ACTIVE_INDEPENDENT
            reason = "1-D Laplace d²T/dS²=0. No material properties needed."
            rec = ""
        elif pt == "throughflow" and ds == "eee_hpt":
            status = ACTIVE_INDEPENDENT  # Laplace fallback or enthalpy
            reason = (
                "Laplace fallback or enthalpy conservation. "
                "CAUTION: rho_Cx/rho_Cw not supplied → Laplace only."
            )
            rec = "Supply rho_Cx/rho_Cw from MIXEDAVG for full enthalpy PDE."
            report.issues.append(
                f"[{pid}] PDE active but rho_Cx/rho_Cw interpolation at "
                "collocation points not yet verified."
            )
            report.recommendations.append(rec)
        elif pt == "film_cooling_effectiveness":
            status = ACTIVE_INDEPENDENT
            reason = "Advection-diffusion regulariser — D_eff unconfirmed."
            rec = "Validate D_eff before enabling PDE for IR."
            report.issues.append(
                f"[{pid}] PDE active but D_eff (effective diffusivity) "
                "is an unconfirmed hyperparameter."
            )
            report.recommendations.append(rec)
        else:
            status = ACTIVE_INDEPENDENT
            reason = "PDE active."
    else:
        status = ZERO_DISABLED
        reason = "weight_pde=0.0 — PDE not evaluated."
        rec    = ""

    report.components.append(LossComponentAudit(
        name="pde", weight=tc.weight_pde, status=status, reason=reason
    ))

    # ── BC loss ───────────────────────────────────────────────────────────────
    if tc.weight_bc > 0.0:
        if pt == "surface_heat_transfer" and ds == "eee_hpt":
            # bc_res = dirichlet_residual(T_pred, T_adb_norm)
            # T_adb ≈ T_wall → collocated with data_res when network trained
            status = ACTIVE_COLLOCATED
            reason = (
                "Dirichlet T=T_adb at same data points as L_data. "
                "When T_adb ≈ T_wall (adiabatic), BC ≈ data → double-counting."
            )
            report.issues.append(
                f"[{pid}] BC loss is collocated with data loss. "
                f"w_bc={tc.weight_bc:.1f} amplifies data MSE by {1+tc.weight_bc:.0f}×. "
                "Recommend reducing w_bc to 1.0."
            )
            report.recommendations.append(
                f"[{pid}] Set weight_bc=1.0 (not 10.0). "
                "The adiabatic constraint is valid but collocated."
            )
        elif pt == "throughflow" and ds == "eee_hpt":
            # bc_res = data_res_Ts[:1] — first data row reused as BC
            status = ACTIVE_COLLOCATED
            reason = (
                "BC uses data_res_Ts[:1] (inlet row reused from training batch). "
                "Provides no independent constraint — doubles the inlet row's weight."
            )
            report.issues.append(
                f"[{pid}] Throughflow inlet BC reuses a training data point. "
                "Set weight_bc=0.0 until an independent inlet BC is implemented."
            )
            report.recommendations.append(
                f"[{pid}] Set weight_bc=0.0. "
                "Implement inlet BC as a fixed Dirichlet on all Xav=X_min rows."
            )
        elif pt == "film_cooling_effectiveness":
            # bc_res = eta_pred - eta_data = identical to data_res
            status = ACTIVE_COLLOCATED
            reason = (
                "effectiveness_inflow_residual() = eta_pred - eta_data "
                "= identical to data residual at same measurement points."
            )
            report.issues.append(
                f"[{pid}] BC loss = data loss (same residual, same points). "
                "Set weight_bc=0.0 to avoid double-counting."
            )
            report.recommendations.append(
                f"[{pid}] Set weight_bc=0.0. BC constraint is redundant."
            )
        elif pt == "surface_heat_transfer" and ds == "ls94":
            if tc.weight_bc > 0.0:
                # bc_res = dirichlet_residual(T_pred, T_data_norm) = data_res
                status = ACTIVE_COLLOCATED
                reason = (
                    "LS94 BC = Dirichlet T=T_measured = same as data loss. "
                    "Robin BC (needing blade k) is correctly disabled. "
                    "Dirichlet BC on data points is redundant."
                )
                report.issues.append(
                    f"[{pid}] weight_bc={tc.weight_bc:.1f} but LS94 BC is "
                    "identical to data loss. Default config has weight_bc=0.0."
                )
            else:
                status = ZERO_DISABLED
                reason = "weight_bc=0.0 — correct. Robin BC needs blade k."
        else:
            status = ACTIVE_INDEPENDENT
            reason = "BC active."
    else:
        status = ZERO_DISABLED
        reason = "weight_bc=0.0 — BC not evaluated."

    report.components.append(LossComponentAudit(
        name="bc", weight=tc.weight_bc, status=status, reason=reason
    ))

    return report


def apply_loss_audit(
    pinn_config: PINNConfig,
    train_config: TrainingConfig,
    fix_double_counting: bool = True,
) -> Tuple[TrainingConfig, LossAuditReport]:
    """Return a corrected TrainingConfig with redundant losses zeroed.

    Args:
        pinn_config:          Source PINNConfig.
        train_config:         Source TrainingConfig (not mutated).
        fix_double_counting:  If True, set collocated BC weights to 0.0
                              and log the reason.

    Returns:
        (corrected_TrainingConfig, LossAuditReport)
    """
    import dataclasses
    report = audit_loss_weights(pinn_config, train_config)

    if not fix_double_counting:
        return train_config, report

    new_weight_bc  = train_config.weight_bc
    new_weight_pde = train_config.weight_pde

    for comp in report.components:
        if comp.name == "bc" and comp.is_redundant:
            pid = pinn_config.problem_id
            pt  = pinn_config.problem_type
            ds  = pinn_config.dataset_id
            if pt == "surface_heat_transfer" and ds == "eee_hpt":
                new_weight_bc = 1.0   # reduce, not zero — constraint is valid
                logger.warning(
                    "[%s] Reducing weight_bc from %.1f to 1.0 — "
                    "BC is collocated with data loss (adiabatic wall constraint).",
                    pid, train_config.weight_bc,
                )
            else:
                new_weight_bc = 0.0
                logger.warning(
                    "[%s] Setting weight_bc=0.0 — BC loss is redundant "
                    "(identical residual to data loss at same points).",
                    pid,
                )

    corrected = dataclasses.replace(
        train_config,
        weight_bc=new_weight_bc,
        weight_pde=new_weight_pde,
    )
    return corrected, report


def get_active_loss_description(
    pinn_config: PINNConfig,
    train_config: TrainingConfig,
) -> Dict[str, str]:
    """Return a human-readable dict describing which losses are active.

    Suitable for logging before training starts.
    """
    report = audit_loss_weights(pinn_config, train_config)
    result = {}
    for comp in report.components:
        if comp.weight > 0.0:
            result[comp.name] = f"w={comp.weight:.2f} [{comp.status}] {comp.reason}"
        else:
            result[comp.name] = f"w=0.0 [{ZERO_DISABLED}]"
    return result
