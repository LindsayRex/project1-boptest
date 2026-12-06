"""Derived numerical tolerance table for BOPTEST verification tests."""

from __future__ import annotations

# Exact float64 algebraic identities (trapezoid, total variation, periodic lookup)
EXACT_RTOL = 1e-12
EXACT_ATOL = 1e-12

# Legacy BOPTEST factor 2.77778e-7 vs exact 1/3.6e6 differs by 8e-7 relative
LEGACY_FACTOR_RTOL = 2e-6

# Compiled FMU CVODE solver parity (default Modelica tolerance = 1e-6)
FMU_BASELINE_RTOL = 1e-4
FMU_BASELINE_ATOL = 1e-5
FMU_REPLAY_RTOL = 1e-3
FMU_REPLAY_ATOL = 1e-3
