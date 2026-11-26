# Layer 1: Static Structural Invariants (`tests/static_invariants/`)

## Plain-Language Rationale
Compiled FMI 2.0 `wrapped.fmu` binaries embed their complete flattened signal graph (`modelDescription.xml`), input bounds, and `resources/kpis.json`. Static structural invariants inspect all 12 compiled FMUs in **under 1 second** with **zero PyFMI / Modelica runtime required** — catching wiring defects at the seam between Modelica and BOPTEST before a single simulation runs.

- `test_fmi_overwrite_graph.py`: builds the FMI `valueReference` equivalence graph for every `SignalExchange.Overwrite` block across all 12 compiled FMUs, catching dead overwrite blocks and un-overridable pre-overwrite control bypasses (including `bestest_air`'s `BOP-FMU-01` in `Thermostat_T.mo:109`) while distinguishing audited multi-override cascades (`KNOWN_MULTI_OVERRIDE_CASCADES`).
- `test_fmi_bounds_and_kpis.py`: verifies every `_u` input has finite `min < max`, a paired `_activate` input, a `_y` readback output, and every `kpis.json` signal resolves to an FMU output.
- `test_legacy_suite_audit.py`: reproducible AST census confirming legacy `testing/` remains untouched while documenting its structural override-activation blind spots.

## Markers & Commands

```bash
pytest -m static_invariant
pytest -m "static_invariant and regression"
```
