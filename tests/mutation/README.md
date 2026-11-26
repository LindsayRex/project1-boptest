# `tests/mutation/` — Full-Repo Mutation Testing (`pytestmut`) & Survivor Audit

## Purpose & Rationale

Code coverage only measures which lines were *executed* — a test with zero meaningful assertions can hit 100% line coverage while missing every bug. **Mutation testing** plants controlled single-line defects (flipping `<` to `<=`, `+` to `-`, `1` to `0`, deleting branches) into BOPTEST's Python codebase and verifies that our test suite actually **fails** (kills the mutant).

We run this suite in two comparative modes to quantify test effectiveness objectively:
1. **Baseline (Legacy `testing/` alone):** Measures how many planted defects in `kpis/`, `forecast/`, `data/`, `parsing/`, `testcase.py`, `service/`, and `bacnet/` slip past BOPTEST's legacy snapshot tests.
2. **After (New `tests/` pyramid):** Runs the exact same mutant pool against `tests/static_invariants/`, `tests/property_based/`, and `tests/state_machine/` — proving the kill-rate jump and documenting every remaining survivor in [`SURVIVOR_TRIAGE.md`](SURVIVOR_TRIAGE.md).

## How to Run

On a multi-core CPU host (e.g., 32–64 vCPU RunPod worker):

```bash
python tests/mutation/run_mutation_suite.py --workers 16 --output mutation_report.json
```

Targeted single-module run (fast local feedback wiggle):

```bash
python tests/mutation/run_mutation_suite.py --paths kpis/kpi_calculator.py --tests tests/property_based/test_kpi_properties.py tests/state_machine/test_kpi_incremental_fsm.py --workers 4
```
