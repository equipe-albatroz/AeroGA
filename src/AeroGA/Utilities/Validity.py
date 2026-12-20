"""Validation helpers for AeroGA bounds and parameters."""

from __future__ import annotations

from .. import settings


def check_bounds(max_values: list | None = None, min_values: list | None = None) -> None:
    """Validate that lower and upper bounds are well-formed and consistent."""
    if not min_values or not max_values:
        msg = "Bounds inconsistency: min_values and max_values must be non-empty lists."
        settings.log.critical(msg)
        raise ValueError(msg)

    if len(max_values) != len(min_values):
        msg = (
            f"Bounds inconsistency: len(min_values)={len(min_values)} "
            f"!= len(max_values)={len(max_values)}."
        )
        settings.log.critical(msg)
        raise ValueError(msg)

    for i, (lb, ub) in enumerate(zip(min_values, max_values)):
        if ub < lb:
            msg = (
                f"Bounds inconsistency at variable {i}: "
                f"upper bound ({ub}) is lower than lower bound ({lb})."
            )
            settings.log.critical(msg)
            raise ValueError(msg)
