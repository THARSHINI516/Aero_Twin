"""
Initial condition module for AeroTwin PINNs.

STATUS: No initial conditions are needed for the current dataset configurations.

──────────────────────────────────────────────────────────────────────────────
Physical justification:
──────────────────────────────────────────────────────────────────────────────
All four confirmed PINN problems (EEE-HPT surface, EEE-HPT throughflow,
IR_data effectiveness, LS94 heat transfer) are STEADY-STATE problems:

  - EEE-HPT LOAD files: CFD run to convergence at 30,000 iterations.
    The MEANVALUE/OVERALL files confirm this is a converged steady-state
    solution.  No time-series data exists.

  - EEE-HPT MIXEDAVG: Pitch-averaged steady flow field.  No unsteady data.

  - LS94: Steady cascade experiment.  No time stamps in any data file.

  - IR_data: Steady-state IR thermography.  SOLUTIONTIME=0 in DAT headers
    confirms no time dimension.

Therefore the IC loss weight in PINNConfig is set to 0.0 by default and
this module contains only placeholder functions to maintain the module
interface described in the task specification.

If transient data becomes available in the future (e.g. from time-resolved
PIV or unsteady URANS), enable this module by:
  1. Confirming that the dataset includes time-resolved data.
  2. Setting weight_ic > 0.0 in PINNConfig.
  3. Implementing ic_residual() with the appropriate initial T field.
──────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import numpy as np

logger = logging.getLogger(__name__)


def ic_residual_steady(
    T_pred: "object",  # torch.Tensor when PyTorch is available
    T_initial: "object",
) -> "object":
    """Placeholder IC residual for future transient PINN formulations.

    This function is intentionally a stub.  Calling it raises a clear error
    to prevent accidental use on steady-state problems.

    Args:
        T_pred:    Predicted temperature tensor at t=0.
        T_initial: Known initial temperature distribution.

    Raises:
        NotImplementedError: Always — no transient data confirmed in datasets.
    """
    raise NotImplementedError(
        "Initial condition residual is not implemented because no transient "
        "data was confirmed in any of the four datasets (LS94, IR_data, "
        "EEE-HPT, EEE_Files). Set weight_ic=0.0 in PINNConfig for all "
        "current problem configurations."
    )


def verify_no_time_dimension(columns: list) -> bool:
    """Check that a dataset's column list contains no time variable.

    Returns True if no time column is present (steady-state confirmed).
    Returns False if a time column is found (unexpected; warrants investigation).

    Args:
        columns: List of column name strings from a DatasetRecord.

    Returns:
        True if no time dimension found.
    """
    time_indicators = {"t", "time", "t_s", "t_ms", "tau", "solutiontime"}
    found = [c for c in columns if c.lower() in time_indicators]
    if found:
        logger.warning(
            "Possible time dimension detected in columns: %s. "
            "If this is transient data, implement ic_residual() and set weight_ic > 0.",
            found,
        )
        return False
    return True
