"""Shared SIP sample thresholds and chase-penalized Optuna objective (ADR-0056)."""

from __future__ import annotations

import math
import numbers
from decimal import Decimal
from typing import Any, Final

MIN_MATURE_ALERTS_PER_TRACK: Final[int] = 30
MIN_NYSE_SESSIONS_PER_TRACK: Final[int] = 20
MIN_COVERAGE_RATIO_PER_TRACK: Final[float] = 0.60
MAX_CPCV_PBO_EXCLUSIVE: Final[float] = 0.50
_CHASE_TRAP_FLOOR_PENALTY_BPS: Final[float] = 50.0


def _coerce_non_bool_finite_float(value: Any) -> float | None:
    """Return finite float for non-bool real/Decimal numbers, else None (fail closed)."""
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (numbers.Real, Decimal)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


def compute_monotonic_optuna_objective_bps(
    mean_net_bps: float,
    chase_trap_rate: float,
    *,
    floor_penalty_bps: float = _CHASE_TRAP_FLOOR_PENALTY_BPS,
) -> float:
    """Compute chase-trap-penalized objective strictly monotonic across negative/zero/positive edge.

    Uses ``mean_net_bps - 0.5 * max(|mean_net_bps|, floor_penalty_bps) * chase_trap_rate``:
      - Strictly increasing in ``mean_net_bps`` on all of ``(-inf, +inf)`` for every ``trap_rate``
        in ``[0, 1]``.
      - Strictly decreasing in ``chase_trap_rate`` on ``[0, 1]`` for every ``mean_net_bps``
        (negative, zero, or positive), eliminating sign inversion when ``mean_net_bps <= 0``.
      - Reduces to exact ``mean_net_bps`` when ``chase_trap_rate == 0``.
    """
    mean_val = _coerce_non_bool_finite_float(mean_net_bps)
    if mean_val is None:
        raise ValueError(f"mean_net_bps must be a finite non-bool number, got {mean_net_bps!r}")
    trap_val = _coerce_non_bool_finite_float(chase_trap_rate)
    if trap_val is None or not (0.0 <= trap_val <= 1.0):
        raise ValueError(
            f"chase_trap_rate must be finite non-bool in [0.0, 1.0], got {chase_trap_rate!r}"
        )
    floor_val = _coerce_non_bool_finite_float(floor_penalty_bps)
    if floor_val is None or floor_val <= 0.0:
        raise ValueError(
            f"floor_penalty_bps must be positive finite non-bool, got {floor_penalty_bps!r}"
        )
    penalty_scale = max(abs(mean_val), floor_val)
    return round(mean_val - 0.5 * penalty_scale * trap_val, 4)
