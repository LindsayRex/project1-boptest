# `tests/static_invariants/` — Zero-Runtime Static FMI & Code Invariants

## Purpose & Rationale

Many severe benchmark bugs live in the **wiring** of compiled FMUs (`modelDescription.xml`) or in static Python defects (missing imports, `is` literal comparisons, removed NumPy 2 APIs) and can be detected deterministically in `< 5 seconds` with zero simulation cost.

## What This Suite Verifies

1. **[`test_fmi_overwrite_graph.py`](test_fmi_overwrite_graph.py):**
   Parses `modelDescription.xml` inside every compiled `testcases/*/models/wrapped.fmu`. In FMI 2.0, every pair of connected Modelica signals shares an identical `valueReference`. For every `SignalExchange.Overwrite` block `B`, this test proves:
   * **No pre-overwrite consumer bypass:** No downstream controller, mode switch, hysteresis, or actuator reads `valueReference(B.u)` (the baseline internal signal) when it should read `valueReference(B.y)` (the overwritten output). *This invariant caught `bestest_air`'s `Thermostat_T.mo:109` split-brain bug (`vr 3070` vs `vr 3064`) statically!*
   * **No dead overwrites:** `valueReference(B.y)` is connected to at least one real downstream model variable (not an orphan block).
2. **[`test_fmi_bounds_and_kpis.py`](test_fmi_bounds_and_kpis.py):**
   Verifies every top-level `_u` input has finite `min < max`, every `_u` has a paired `_activate` boolean input and `_y` readback output, and every signal referenced in `resources/kpis.json` exists in `modelDescription.xml`.
3. **[`test_legacy_suite_audit.py`](test_legacy_suite_audit.py):**
   Reproducible AST vacuousness census of legacy `testing/test_*.py` — documenting how many testcase suites never activate (`activate=1`) supervisory control overrides and how many tests rely exclusively on self-generated snapshots.

## How to Run

```bash
pytest tests/static_invariants -v
```
