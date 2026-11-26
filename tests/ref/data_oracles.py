"""Independent Golden Ruler oracle for periodic year-wrap data lookup & interpolation.

Imports ZERO modules from BOPTEST.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SECONDS_PER_YEAR = 31_536_000.0


def periodic_lookup_ref(
    grid_t: Sequence[float] | np.ndarray,
    grid_vals: Sequence[float] | np.ndarray,
    query_t: Sequence[float] | np.ndarray,
    *,
    mode: str = "linear",
    year_s: float = SECONDS_PER_YEAR,
) -> np.ndarray:
    """Evaluate periodic [0, year_s] series at arbitrary query timestamps.

    Parameters
    ----------
    mode : {"linear", "ffill"}
        Linear interpolation (weather) or right-continuous step forward-fill (schedules/prices).
    """
    gt = np.asarray(grid_t, dtype=np.float64)
    gv = np.asarray(grid_vals, dtype=np.float64)
    qt = np.asarray(query_t, dtype=np.float64)
    if gt.size < 2 or gt.shape != gv.shape:
        raise ValueError("grid_t and grid_vals must have equal length >= 2")
    if mode not in ("linear", "ffill"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    # Wrap every query timestamp into [0, year_s) cleanly (keeping exact year_s when on endpoint).
    wrapped = np.mod(qt, year_s)
    if mode == "linear":
        return np.interp(wrapped, gt, gv)

    # Forward-fill: for each q, find largest grid_t <= q (clamped to index 0).
    idx = np.searchsorted(gt, wrapped, side="right") - 1
    idx = np.clip(idx, 0, gt.size - 1)
    return gv[idx].astype(np.float64)
